// Native SM120 fused Hyper-Connections prefill (FP32 residual, FP16 weights/activations, FP32 MMA acc).
// Stage A: streaming FP32 combine + grouped RMSNorm -> L2-resident FP16 norm + fused 4-stream inject dot.
// Stage B: cuBLASLt FP16xFP16->FP16 (FP32 acc) low-rank down projection (N=256) + vectorized SiLU(x/4).
// Stage C: warp-specialized SM120 TMA fused up projection + sigmoid + 4-stream mix (zero [T, 8192] materialization).
#include "devices/cuda/qwen4-hc-prefill-sm120.h"
#include "utils.h"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <algorithm>
#include <atomic>
#include <type_traits>
#include <cmath>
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

// Scales for the fixed HC matrices fit in the kernel parameter bank. Keeping the
// table with the launch also avoids a device-side cache keyed by a weight address.
struct HcBlockScales {
    float v[128];
};
struct NoHcScales {};
template<bool Fp8> using HcScales = std::conditional_t<Fp8, HcBlockScales, NoHcScales>;

__device__ __forceinline__ uint32_t HcHalf2Bits(half2 pair) { return *reinterpret_cast<const uint32_t *>(&pair); }

__device__ __forceinline__ half2 E4m3Pair(unsigned short codes) {
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(codes));
    return *reinterpret_cast<const half2 *>(&pair);
}

template <typename Kernel, typename... Args>
static inline void LaunchHcPdl(Kernel fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
#if CUDART_VERSION >= 12000
    if (pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#else
    (void)pdl;
#endif
    fn<<<grid, block, smem, stream>>>(args...);
}

// Stage A: 1 CTA = 1 token, 4 streams x 128 threads = 512 threads.
// Each thread processes 2 x 8 = 16 elements (4 float4 of R = 2 uint4 of half).
template <bool HasBlock, bool BlockIsFp32, bool ComputeInject, bool Fp8 = false>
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
    int rows, float eps, const __grid_constant__ HcScales<Fp8> scales = {},
    bool waitPrevForNormH = false)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    // When overlapping with the previous tile HcUpMixTma epilogue, rIn/block/rOut are
    // disjoint; wait for HcUpMixTma to finish reading the shared normH tile before writing it.
    if (waitPrevForNormH) {
        cudaGridDependencySynchronize();
        asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    cudaTriggerProgrammaticLaunchCompletion();
#else
    (void)waitPrevForNormH;
#endif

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
                if constexpr (Fp8) {
                    const uint2 iw = __ldg(reinterpret_cast<const uint2 *>(injectW)
                            + size_t(g) * (D / 8) + wBaseU4 + uIdx);
                    float2 v = __ffma2_rn(f0, __half22float2(E4m3Pair(iw.x)), {0.f, 0.f});
                    v = __ffma2_rn(f1, __half22float2(E4m3Pair(iw.x >> 16)), v);
                    v = __ffma2_rn(f2, __half22float2(E4m3Pair(iw.y)), v);
                    v = __ffma2_rn(f3, __half22float2(E4m3Pair(iw.y >> 16)), v);
                    dot[g] = fmaf(v.x + v.y, scales.v[(wBaseU4 + uIdx) / 16], dot[g]);
                } else {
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
}

// Small-batch FP8 Stage A: 1 CTA = 1 (row, stream) = 256 threads (8 elems/thread).
// Uses normal cached loads/stores so small residuals stay hot in L2, triggers PDL
// immediately so DownThin streams weights concurrently, and emits per-stream
// injection partials reduced by HcFp8DownSiluThin.
template <bool HasBlock, bool BlockIsFp32, bool ComputeInject>
__global__ __launch_bounds__(256, 2)
void HcCombineNormInjectSmallKernel(
    const float4 *__restrict__ rIn,
    const void *__restrict__ block,
    const float *__restrict__ prevInj,
    const float4 *__restrict__ normW,
    const uint4 *__restrict__ injectW,
    float4 *__restrict__ rOut,
    uint4 *__restrict__ normH,
    float *__restrict__ injPart,
    int rows, float eps, const __grid_constant__ HcBlockScales scales)
{
    constexpr int F4_PER_STREAM = N / 4; // 512
    constexpr int U4_PER_STREAM = N / 8; // 256
    const int row = blockIdx.x / HC;
    const int stream = blockIdx.x % HC;
    if (row >= rows) return;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;

    const size_t rBase = (size_t(row) * HC + stream) * F4_PER_STREAM;
    const int fIdx0 = tid * 2;
    const int fIdx1 = fIdx0 + 1;
    // Prefetch read-only norm weights and residual cachelines before waiting on upstream linear.
    asm volatile("prefetch.global.L1 [%0];" :: "l"(normW + fIdx0));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(rIn + rBase + fIdx0));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    const float gate = HasBlock ? prevInj[size_t(row) * HC + stream] : 0.0f;

    float4 v0 = rIn[rBase + fIdx0];
    float4 v1 = rIn[rBase + fIdx1];
    if constexpr (HasBlock) {
        if constexpr (BlockIsFp32) {
            const size_t bBaseF4 = size_t(row) * F4_PER_STREAM;
            const float4 b0 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx0);
            const float4 b1 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx1);
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        } else {
            const size_t bBaseU4 = size_t(row) * U4_PER_STREAM;
            const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBaseU4 + tid);
            const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
            const float2 b3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
            v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
            v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
        }
        rOut[rBase + fIdx0] = v0;
        rOut[rBase + fIdx1] = v1;
    }

    float sum = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f))));
    sum = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum))));
    __shared__ float sWarp[8], sScale, sDot[4][8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        const float tot = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                          ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]));
        sScale = rsqrtf(tot * (1.0f / float(N)) + eps);
    }
    __syncthreads();

    const float sc = sScale;
    const int wBaseF4 = stream * F4_PER_STREAM;
    const int wBaseU4 = stream * U4_PER_STREAM;
    const float4 nw0 = __ldg(normW + wBaseF4 + fIdx0);
    const float4 nw1 = __ldg(normW + wBaseF4 + fIdx1);
    const half2 h0 = __floats2half2_rn(v0.x * sc * nw0.x, v0.y * sc * nw0.y);
    const half2 h1 = __floats2half2_rn(v0.z * sc * nw0.z, v0.w * sc * nw0.w);
    const half2 h2 = __floats2half2_rn(v1.x * sc * nw1.x, v1.y * sc * nw1.y);
    const half2 h3 = __floats2half2_rn(v1.z * sc * nw1.z, v1.w * sc * nw1.w);
    uint4 packed{
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1),
        *reinterpret_cast<const uint32_t *>(&h2),
        *reinterpret_cast<const uint32_t *>(&h3)
    };
    const size_t nhBase = (size_t(row) * HC + stream) * U4_PER_STREAM;
    normH[nhBase + tid] = packed;

    if constexpr (ComputeInject) {
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        const float injScale = scales.v[(wBaseU4 + tid) / 16];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint2 iw = __ldg(reinterpret_cast<const uint2 *>(injectW)
                    + size_t(g) * (D / 8) + wBaseU4 + tid);
            float2 v = __ffma2_rn(f0, __half22float2(E4m3Pair(iw.x)), {0.f, 0.f});
            v = __ffma2_rn(f1, __half22float2(E4m3Pair(iw.x >> 16)), v);
            v = __ffma2_rn(f2, __half22float2(E4m3Pair(iw.y)), v);
            v = __ffma2_rn(f3, __half22float2(E4m3Pair(iw.y >> 16)), v);
            float d = (v.x + v.y) * injScale;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) sDot[g][warp] = d;
        }
        __syncthreads();
        if (tid < 4) {
            const float d = ((sDot[tid][0] + sDot[tid][1]) + (sDot[tid][2] + sDot[tid][3])) +
                            ((sDot[tid][4] + sDot[tid][5]) + (sDot[tid][6] + sDot[tid][7]));
            injPart[(size_t(row) * HC + tid) * HC + stream] = d;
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

template<bool Fp8 = false, bool FloatOutput = false>
__global__ __launch_bounds__(288, 2)
void HcUpMixTmaFp32AccKernel(
    const __grid_constant__ CUtensorMap mapL,
    const __grid_constant__ CUtensorMap mapW,
    const __grid_constant__ CUtensorMap mapN,
    void *__restrict__ mixedOut, int T, const __grid_constant__ HcScales<Fp8> scales = {},
    half *__restrict__ mixedHalfOut = nullptr)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            cudaGridDependencySynchronize();
        asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
            constexpr int txBytes = BM * BK * 2 + BN * BK * (Fp8 ? 1 : 2);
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
                if constexpr (Fp8) {
                    const uint8_t *codes = reinterpret_cast<const uint8_t *>(bTile + s * BD * BK);
                    // The TMA box holds 32 bytes per output row, with no swizzle.
                    const int col = wd * 16 + (lane >> 2), k = kk * 16 + (lane & 3) * 2;

                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        #pragma unroll
                        for (int part = 0; part < 2; ++part) {
                            bF[n * 2 + part] = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(
                                    codes + (col + n * 8) * BK + k + part * 8)));
                        }
                    }
                } else {
                    ldsm4(bF, bTile + swz64B(s * BD + wd * 16 + bRowLane, kk * 2 + bChBase));
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_f32(acc[m][s][0], aF[m], bF[0], bF[1]);
                    mma_f32(acc[m][s][1], aF[m], bF[2], bF[3]);
                }
            }
        }
        if constexpr (Fp8) {
            if (kt == 3 || kt == 7) {
                #pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const int b = ((s * N + d0) / 128) * 2;
                    const float f = scales.v[b + (kt == 7)];
                    #pragma unroll
                    for (int m = 0; m < 2; ++m)
                        #pragma unroll
                        for (int n = 0; n < 2; ++n)
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) acc[m][s][n][e] *= f;
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
    }

    mbar_wait(&sm.epiBar, 0);
    // Ensure all 8 consumer warps finished reading sm.A[1] (kt=7) before reusing it as outSmem.
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    // All reads of lowRank/normH are complete; allow the next tile HcCombineNormInjectKernel to
    // launch and compute rOut/RMSNorm while this CTA finishes epilogue stores.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    const half *nPtr[HC] = {sm.A[0], sm.A[2], sm.B[0], sm.B[2]};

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
            if constexpr (FloatOutput) {
                float *fSmem0 = reinterpret_cast<float *>(sm.A[1]);
                float *fSmem1 = reinterpret_cast<float *>(sm.B[1]);
                float *p0 = (lr0 < 64) ? (fSmem0 + lr0 * 32 + ld) : (fSmem1 + (lr0 - 64) * 32 + ld);
                float *p1 = (lr1 < 64) ? (fSmem0 + lr1 * 32 + ld) : (fSmem1 + (lr1 - 64) * 32 + ld);
                *reinterpret_cast<float2 *>(p0) = {s0 * 0.25f, s1 * 0.25f};
                *reinterpret_cast<float2 *>(p1) = {s2 * 0.25f, s3 * 0.25f};
            } else {
                half *outSmem = sm.A[1];
                *reinterpret_cast<half2 *>(outSmem + lr0 * 32 + ld) = __floats2half2_rn(s0 * 0.25f, s1 * 0.25f);
                *reinterpret_cast<half2 *>(outSmem + lr1 * 32 + ld) = __floats2half2_rn(s2 * 0.25f, s3 * 0.25f);
            }
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if constexpr (FloatOutput) {
        float *fSmem0 = reinterpret_cast<float *>(sm.A[1]);
        float *fSmem1 = reinterpret_cast<float *>(sm.B[1]);
        for (int id = tid; id < BM * 4; id += 256) {
            const int row = id >> 2, ch = id & 3;
            if (t0 + row < T) {
                const float *src = (row < 64) ? (fSmem0 + row * 32) : (fSmem1 + (row - 64) * 32);
                const float4 f0 = reinterpret_cast<const float4 *>(src)[ch * 2 + 0];
                const float4 f1 = reinterpret_cast<const float4 *>(src)[ch * 2 + 1];
                float4 *dstF = reinterpret_cast<float4 *>(static_cast<float *>(mixedOut) + size_t(t0 + row) * N + d0);
                if (mixedHalfOut) {
                    st_cs_f4(dstF + ch * 2 + 0, f0);
                    st_cs_f4(dstF + ch * 2 + 1, f1);
                    const half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f0.z, f0.w);
                    const half2 h2 = __floats2half2_rn(f1.x, f1.y), h3 = __floats2half2_rn(f1.z, f1.w);
                    const uint4 u{HcHalf2Bits(h0), HcHalf2Bits(h1), HcHalf2Bits(h2), HcHalf2Bits(h3)};
                    st_wb_u4(reinterpret_cast<uint4 *>(mixedHalfOut + size_t(t0 + row) * N + d0) + ch, u);
                } else {
                    dstF[ch * 2 + 0] = f0;
                    dstF[ch * 2 + 1] = f1;
                }
            }
        }
    } else {
        half *outSmem = sm.A[1];
        for (int id = tid; id < BM * 4; id += 256) {
            const int row = id >> 2, ch = id & 3;
            if (t0 + row < T) {
                reinterpret_cast<uint4 *>(static_cast<half *>(mixedOut) + size_t(t0 + row) * N + d0)[ch] =
                    reinterpret_cast<const uint4 *>(outSmem + row * 32)[ch];
            }
        }
    }
}

struct TmaUpOptSmem {
    alignas(128) half A[2][64][64];
    alignas(128) uint8_t B[2][HC][32][64];
    alignas(8) uint64_t full[2], empty[2], epiBar;
};

template<bool FloatOutput = false>
__global__ __launch_bounds__(160, 3)
void HcUpMixTmaFp8OptKernel(
    const __grid_constant__ CUtensorMap mapL,
    const __grid_constant__ CUtensorMap mapW,
    const __grid_constant__ CUtensorMap mapN,
    void *__restrict__ mixedOut, int T, const __grid_constant__ HcBlockScales scales,
    half *__restrict__ mixedHalfOut = nullptr)
{
    constexpr int BM = 64, BD = 32, BK = 64, AM = 4, KT = 4, ST = 2, CW = 4;
    extern __shared__ __align__(128) unsigned char rawSmem[];
    auto &sm = *reinterpret_cast<TmaUpOptSmem *>(rawSmem);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) { mbar_init(&sm.full[s], 1); mbar_init(&sm.empty[s], CW); }
        mbar_init(&sm.epiBar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (warp == CW) {
        if (lane == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            cudaGridDependencySynchronize();
            asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
            constexpr int txBytes = BM * BK * 2 + HC * BD * BK;
            for (int kt = 0; kt < KT; ++kt) {
                const int st = kt % ST;
                if (kt >= ST) mbar_wait(&sm.empty[st], ((kt / ST) - 1) & 1);
                mbar_expect(&sm.full[st], txBytes);
                tma_2d(sm.A[st], &mapL, kt * BK, t0, &sm.full[st]);
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    tma_2d(sm.B[st][s], &mapW, kt * BK, s * N + d0, &sm.full[st]);
            }
            mbar_wait(&sm.empty[0], 1);
            mbar_expect(&sm.epiBar, HC * BM * BD * 2);
            tma_2d(sm.A[0], &mapN, 0 * N + d0, t0, &sm.epiBar);
            tma_2d(&sm.A[0][0][0] + BM * BD, &mapN, 1 * N + d0, t0, &sm.epiBar);
            tma_2d(sm.B[0], &mapN, 2 * N + d0, t0, &sm.epiBar);
            tma_2d(reinterpret_cast<half *>(sm.B[0]) + BM * BD, &mapN, 3 * N + d0, t0, &sm.epiBar);
        }
        return;
    }

    const int wd = warp;
    float acc[AM][HC][4]{};

#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int st = kt % ST;
        mbar_wait(&sm.full[st], (kt / ST) & 1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t aF[AM][4];
#pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = m * 16 + (lane & 15);
                const int ch = (kk / 8 + (lane >> 4)) ^ ((row / (64 / BK)) & (BK / 8 - 1));
                ldsm4(aF[m], sm.A[st][row] + ch * 8);
            }
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const int col = wd * 8 + (lane >> 2);
                const int chunk = (kk / 16) ^ ((col / (128 / BK)) & (BK / 16 - 1));
                const uint8_t *w = sm.B[st][s][col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t b0 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w)));
                const uint32_t b1 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w + 8)));
#pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(acc[m][s], aF[m], b0, b1);
            }
        }
        if ((kt + 1) % 2 == 0) {
            const int blk = kt / 2;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float f = scales.v[((s * N + d0) / 128) * 2 + blk];
#pragma unroll
                for (int m = 0; m < AM; ++m)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[m][s][e] *= f;
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
    }

    mbar_wait(&sm.epiBar, 0);
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    const half *nPtr[HC] = {
        &sm.A[0][0][0], &sm.A[0][0][0] + BM * BD,
        reinterpret_cast<const half *>(sm.B[0]), reinterpret_cast<const half *>(sm.B[0]) + BM * BD
    };

    const int g = lane >> 2, t = lane & 3;
    const int ld = wd * 8 + t * 2;
    const int ch8 = ld >> 3, off8 = ld & 7;
#pragma unroll
    for (int m = 0; m < AM; ++m) {
        const int lr0 = m * 16 + g, lr1 = lr0 + 8;
        const int idx0 = swz64B(lr0, ch8) + off8;
        const int idx1 = swz64B(lr1, ch8) + off8;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float2 xf0 = __half22float2(*reinterpret_cast<const half2 *>(nPtr[s] + idx0));
            const float2 xf1 = __half22float2(*reinterpret_cast<const half2 *>(nPtr[s] + idx1));
            s0 = fmaf(xf0.x, sigmoid_tanh(acc[m][s][0]), s0);
            s1 = fmaf(xf0.y, sigmoid_tanh(acc[m][s][1]), s1);
            s2 = fmaf(xf1.x, sigmoid_tanh(acc[m][s][2]), s2);
            s3 = fmaf(xf1.y, sigmoid_tanh(acc[m][s][3]), s3);
        }
        if constexpr (FloatOutput) {
            float *fSmem = reinterpret_cast<float *>(sm.A[1]);
            *reinterpret_cast<float2 *>(fSmem + lr0 * BD + ld) = {s0 * 0.25f, s1 * 0.25f};
            *reinterpret_cast<float2 *>(fSmem + lr1 * BD + ld) = {s2 * 0.25f, s3 * 0.25f};
        } else {
            half *outSmem = &sm.A[1][0][0];
            *reinterpret_cast<half2 *>(outSmem + lr0 * BD + ld) = __floats2half2_rn(s0 * 0.25f, s1 * 0.25f);
            *reinterpret_cast<half2 *>(outSmem + lr1 * BD + ld) = __floats2half2_rn(s2 * 0.25f, s3 * 0.25f);
        }
    }
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    if constexpr (FloatOutput) {
        const float *fSmem = reinterpret_cast<const float *>(sm.A[1]);
        for (int id = tid; id < BM * 4; id += 128) {
            const int row = id >> 2, ch = id & 3;
            if (t0 + row < T) {
                const float *src = fSmem + row * BD;
                const float4 f0 = reinterpret_cast<const float4 *>(src)[ch * 2 + 0];
                const float4 f1 = reinterpret_cast<const float4 *>(src)[ch * 2 + 1];
                float4 *dstF = reinterpret_cast<float4 *>(static_cast<float *>(mixedOut) + size_t(t0 + row) * N + d0);
                if (mixedHalfOut) {
                    st_cs_f4(dstF + ch * 2 + 0, f0);
                    st_cs_f4(dstF + ch * 2 + 1, f1);
                    const half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f0.z, f0.w);
                    const half2 h2 = __floats2half2_rn(f1.x, f1.y), h3 = __floats2half2_rn(f1.z, f1.w);
                    const uint4 u{HcHalf2Bits(h0), HcHalf2Bits(h1), HcHalf2Bits(h2), HcHalf2Bits(h3)};
                    st_wb_u4(reinterpret_cast<uint4 *>(mixedHalfOut + size_t(t0 + row) * N + d0) + ch, u);
                } else {
                    dstF[ch * 2 + 0] = f0;
                    dstF[ch * 2 + 1] = f1;
                }
            }
        }
    } else {
        const half *outSmem = &sm.A[1][0][0];
        for (int id = tid; id < BM * 4; id += 128) {
            const int row = id >> 2, ch = id & 3;
            if (t0 + row < T) {
                reinterpret_cast<uint4 *>(static_cast<half *>(mixedOut) + size_t(t0 + row) * N + d0)[ch] =
                    reinterpret_cast<const uint4 *>(outSmem + row * BD)[ch];
            }
        }
    }
}

#include "qwen4-hc-prefill-fp8.cuh"

struct DownLtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct DeviceHcState {
    cublasLtHandle_t lt = nullptr;
    bool smemConfigured[3] = {};
    bool optSmemConfigured[3] = {};
    std::map<int, DownLtPlan> plans;
    std::map<std::pair<const void *, int>, CUtensorMap> mapWCache;
    std::map<const void *, CUtensorMap> mapWOptCache;
    std::map<const void *, CUtensorMap> downBCache;
    std::map<const void *, CUtensorMap> downB128Cache;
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

bool EncodeHcTma(CUtensorMap &map, const void *ptr, uint64_t cols, uint64_t rows,
                   uint32_t boxCols, uint32_t boxRows, bool fp8 = false,
                 CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_64B) {
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols * (fp8 ? 1u : 2u)};
    uint32_t box[2] = {boxCols, boxRows};
    uint32_t elemStride[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                  const_cast<void *>(ptr), dims, strides, box, elemStride,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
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
    if (rows < 128 || fullWidth != D || hcCount != HC || device < 0 || device >= 64) return false;
    std::vector<int> devs{device};
    CudaDeviceScope scope(devs);
    return FastllmCudaRuntimeArch() == 120 && !FastllmCudaGraphIsCapturingFast();
}

static bool RunSm120HcPrefill(const Data &residualIn, const Data *block, const Data *prevInjection,
                       const Data *normWeight, const Data &downWeight,
                       const Data &upWeight, const Data *injectWeight,
                       int hcCount, float eps, Data &residualOut,
                       Data &mixedOut, Data *injectionOut, Data *mixedHalfOut = nullptr) {
    if (residualIn.dataDevice != CUDA || residualIn.dataDeviceIds.size() != 1 ||
        residualIn.dataType != FLOAT32 || residualIn.dims.empty() ||
        residualIn.dims.back() != D || hcCount != HC ||
        !std::isfinite(eps) || eps < 0.0f) return false;
    const auto rowCount = residualIn.Count(0) / D;
    if (!rowCount || rowCount > INT_MAX) return false;
    const int rows = static_cast<int>(rowCount);
    const int device = residualIn.dataDeviceIds[0];
    CudaDeviceScope scope(residualIn.dataDeviceIds);
    const bool fp8 = downWeight.dataType == FP8_E4M3;
    if (device < 0 || device >= 64 || FastllmCudaRuntimeArch() != 120 ||
        (!fp8 && (residualIn.dims.size() != 3 || residualIn.dims.front() != 1 ||
                  !CanUseSm120HcPrefill(rows, D, hcCount, device)))) return false;

    const bool hasBlock = (block != nullptr && prevInjection != nullptr);
    if (bool(block) != bool(prevInjection)) return false;
    const bool computeInject = (injectWeight != nullptr && injectionOut != nullptr);
    if (bool(injectWeight) != bool(injectionOut)) return false;

    const auto &devs = residualIn.dataDeviceIds;
    const auto wtype = fp8 ? FP8_E4M3 : FLOAT16;
    HcBlockScales downScales{}, upScales{}, injectScales{};
    auto readScales = [](const Data &w, int out, int inner, HcBlockScales &table) {
        const size_t count = size_t((out + 127) / 128) * (inner / 128);
        if (w.blockM != 128 || w.blockK < std::min(128, out) ||
            (out > 128 && w.blockK != 128) || w.IsRepacked || FastllmCudaHasFp8MarlinLayout(w) ||
            w.scales.size() != count || count > 128) return false;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(w.scales[i]) || w.scales[i] < 0.f) return false;
            table.v[i] = w.scales[i];
        }
        return true;
    };
    if (fp8 && (!readScales(downWeight, LR, D, downScales) || !readScales(upWeight, D, LR, upScales) ||
                (computeInject && !readScales(*injectWeight, HC, D, injectScales)))) return false;
    constexpr int registerTileMaxRows = 64;
    const bool needsTma = !fp8 || rows > registerTileMaxRows;
    if (fp8 && needsTma) {
        // Rescale the first K-block into the second block's units so that the
        // second MMA can reuse the same FP32 accumulator registers.
        for (int i = 0; i < D / 128 * 2; i += 2) {
            if (upScales.v[i + 1] == 0.f) return false;
            const float ratio = upScales.v[i] / upScales.v[i + 1];
            if (!std::isfinite(ratio) || ratio > 0x1p48f || (upScales.v[i] && ratio < 0x1p-48f)) return false;
            upScales.v[i] = ratio;
        }
    }
    if (!IsDenseCuda(residualIn, FLOAT32, devs, size_t(rows) * D) ||
        (normWeight && !IsDenseCuda(*normWeight, FLOAT32, devs, D)) ||
        !IsDenseCuda(downWeight, wtype, devs, size_t(LR) * D) ||
        !IsDenseCuda(upWeight, wtype, devs, size_t(D) * LR) ||
        downWeight.dims != std::vector<int>({LR, D}) ||
        upWeight.dims != std::vector<int>({D, LR})) return false;
    if (computeInject && (!IsDenseCuda(*injectWeight, wtype, devs, size_t(HC) * D) ||
                          injectWeight->dims != std::vector<int>({HC, D}))) return false;
    if (hasBlock) {
        if ((block->dataType != FLOAT16 && block->dataType != FLOAT32) ||
            !IsDenseCuda(*block, block->dataType, devs, size_t(rows) * N) ||
            !IsDenseCuda(*prevInjection, FLOAT32, devs, size_t(rows) * HC)) return false;
    }
    const bool floatOutput = fp8 && mixedOut.dataType == FLOAT32;
    if ((!floatOutput && mixedOut.dataType != FLOAT16) || !IsDenseCuda(mixedOut, mixedOut.dataType, devs, size_t(rows) * N)) return false;
    if (mixedHalfOut && (!floatOutput || !IsDenseCuda(*mixedHalfOut, FLOAT16, devs, size_t(rows) * N))) return false;
    if (hasBlock && !IsDenseCuda(residualOut, FLOAT32, devs, size_t(rows) * D)) return false;
    if (computeInject && !IsDenseCuda(*injectionOut, FLOAT32, devs, size_t(rows) * HC)) return false;

    // Alignment checks (16-byte aligned for float4/uint4/TMA)
    auto aligned16 = [](const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!aligned16(residualIn.cudaData) || (normWeight && !aligned16(normWeight->cudaData)) ||
        !aligned16(downWeight.cudaData) || !aligned16(upWeight.cudaData) ||
        !aligned16(mixedOut.cudaData)) return false;
    if (mixedHalfOut && !aligned16(mixedHalfOut->cudaData)) return false;
    if (hasBlock && (!aligned16(block->cudaData) || !aligned16(residualOut.cudaData))) return false;
    if (computeInject && !aligned16(injectWeight->cudaData)) return false;

    bool useFp8Opt = fp8 && needsTma;
    if (needsTma) {
        std::lock_guard<std::mutex> lock(gHcStateMutex);
        auto &st = gHcStates[device];
        const int upIdx = floatOutput ? 2 : 1;
        // Reuse the FP8 kernels configured during warmup so replay keeps
        // the same projection arithmetic without changing attributes in capture.
        if (useFp8Opt && FastllmCudaGraphIsCapturingFast())
            useFp8Opt = st.optSmemConfigured[0] && st.optSmemConfigured[upIdx];
        if (useFp8Opt) {
            if (!st.optSmemConfigured[0]) {
                if (cudaFuncSetAttribute(HcFp8DownPartialWs<64, 128, 64, 1, 8, kHcDownWsSplits, 3, 2>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kHcDownWsSmemBytes) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                st.optSmemConfigured[0] = true;
            }
            if (!st.optSmemConfigured[upIdx]) {
                const auto status = floatOutput
                    ? cudaFuncSetAttribute(HcUpMixTmaFp8OptKernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TmaUpOptSmem))
                    : cudaFuncSetAttribute(HcUpMixTmaFp8OptKernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TmaUpOptSmem));
                if (status != cudaSuccess) { cudaGetLastError(); return false; }
                st.optSmemConfigured[upIdx] = true;
            }
        } else {
            const int kernelKind = fp8 + floatOutput;
            if (!st.smemConfigured[kernelKind]) {
                if (FastllmCudaGraphIsCapturingFast()) return false;
                auto configure = [](auto kernel) {
                    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TmaUpSmem));
                };
                const auto status = floatOutput ? configure(HcUpMixTmaFp32AccKernel<true, true>)
                                  : fp8 ? configure(HcUpMixTmaFp32AccKernel<true>)
                                        : configure(HcUpMixTmaFp32AccKernel<false>);
                if (status != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                st.smemConfigured[kernelKind] = true;
            }
        }
    }

    constexpr int prefillTileLimit = 1280;
    const int regularTile = std::min(rows, fp8 ? 1024 : prefillTileLimit);
    const int tail = rows % regularTile;
    // A short remainder can share the preceding tile's launches. Leave every
    // earlier tile unchanged, including the aligned 8K prefill schedule.
    const int finalTile = tail == 0 ? regularTile
        : fp8 && tail + regularTile <= prefillTileLimit ? tail + regularTile : tail;
    const int maxTile = std::max(regularTile, finalTile);
    const size_t normBytes = ((size_t(maxTile) * D * sizeof(half) + 255) & ~size_t(255));
    const size_t lrBytes = ((size_t(maxTile) * LR * sizeof(half) + 255) & ~size_t(255));
    constexpr size_t ltWsBytes = 8 * 1024 * 1024;

    struct Scratch {
        void *ptr = nullptr;
        ~Scratch() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    auto partialBytes = [](int n) {
        return size_t(n) * LR * HcFp8DownSplits(n) * sizeof(float);
    };
    const size_t downBytes = fp8 ? std::max(rows != finalTile ? partialBytes(regularTile) : size_t(0),
                                             partialBytes(finalTile)) : ltWsBytes;
    const size_t downBytesAligned = ((downBytes + 255) & ~size_t(255));
    const size_t injPartBytes = (!needsTma && normWeight && computeInject)
        ? ((size_t(maxTile) * HC * HC * sizeof(float) + 255) & ~size_t(255)) : 0;
    if (FastllmCudaTryMalloc(&scratch.ptr, normBytes + lrBytes + downBytesAligned + injPartBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;

    half *normH = static_cast<half *>(scratch.ptr);
    half *lowRank = reinterpret_cast<half *>(static_cast<uint8_t *>(scratch.ptr) + normBytes);
    void *ltWs = static_cast<uint8_t *>(scratch.ptr) + normBytes + lrBytes;
    float *injPart = injPartBytes
        ? reinterpret_cast<float *>(static_cast<uint8_t *>(scratch.ptr) + normBytes + lrBytes + downBytesAligned)
        : nullptr;

    cudaStream_t stream = cudaStreamPerThread;
    CUtensorMap mapW{}, mapWOpt{}, downB{}, downB128{};
    if (needsTma) {
        std::lock_guard<std::mutex> lock(gHcStateMutex);
        auto &st = gHcStates[device];
        if (useFp8Opt) {
            auto oit = st.mapWOptCache.find(upWeight.cudaData);
            if (oit != st.mapWOptCache.end()) {
                mapWOpt = oit->second;
            } else {
                if (!EncodeHcTma(mapWOpt, upWeight.cudaData, LR, D, 64, 32, true, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
                st.mapWOptCache.emplace(upWeight.cudaData, mapWOpt);
            }
            auto d128 = st.downB128Cache.find(downWeight.cudaData);
            if (d128 != st.downB128Cache.end()) {
                downB128 = d128->second;
            } else {
                if (!EncodeHcTma(downB128, downWeight.cudaData, D, LR, 64, 128, true, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
                st.downB128Cache.emplace(downWeight.cudaData, downB128);
            }
        } else {
            const auto wKey = std::make_pair(upWeight.cudaData, fp8 ? 1 : 0);
            auto it = st.mapWCache.find(wKey);
            if (it != st.mapWCache.end()) {
                mapW = it->second;
            } else {
                if (!EncodeHcTma(mapW, upWeight.cudaData, LR, D, 32, 32, fp8, fp8 ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_64B)) return false;
                st.mapWCache.emplace(wKey, mapW);
            }
        }
        if (fp8) {
            auto dit = st.downBCache.find(downWeight.cudaData);
            if (dit != st.downBCache.end()) {
                downB = dit->second;
            } else {
                if (!EncodeHcTma(downB, downWeight.cudaData, D, LR, 64, 64, true)) return false;
                st.downBCache.emplace(downWeight.cudaData, downB);
            }
        }
    }

    const float4 *rInPtr = static_cast<const float4 *>(residualIn.cudaData);
    float4 *rOutPtr = hasBlock ? static_cast<float4 *>(residualOut.cudaData) : nullptr;
    const float4 *normWPtr = normWeight ? static_cast<const float4 *>(normWeight->cudaData) : nullptr;
    const uint4 *injWPtr = computeInject ? static_cast<const uint4 *>(injectWeight->cudaData) : nullptr;
    const half *downWPtr = static_cast<const half *>(downWeight.cudaData);
    half *mixedPtr = static_cast<half *>(mixedOut.cudaData);
    half *mixedHalfPtr = mixedHalfOut ? static_cast<half *>(mixedHalfOut->cudaData) : nullptr;
    float *nextInjPtr = computeInject ? static_cast<float *>(injectionOut->cudaData) : nullptr;
    const float *prevInjPtr = hasBlock ? static_cast<const float *>(prevInjection->cudaData) : nullptr;
    const bool blockFp32 = hasBlock && (block->dataType == FLOAT32);

    // Plan all descriptors before any in-place residual update, including a
    // short final tile. Every full tile then reuses the same scratch maps.
    struct TileMaps { CUtensorMap low, normalized, downInput; };
    TileMaps maps[2]{};
    for (int i = 0; needsTma && i < 1 + int(finalTile != regularTile); ++i) {
        const int count = i ? finalTile : regularTile;
        if (useFp8Opt) {
            if (!EncodeHcTma(maps[i].low, lowRank, LR, count, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B) ||
                !EncodeHcTma(maps[i].normalized, normH, D, count, 32, 64, false, CU_TENSOR_MAP_SWIZZLE_64B) ||
                !EncodeHcTma(maps[i].downInput, normH, D, count, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B))
                return false;
        } else {
            if (!EncodeHcTma(maps[i].low, lowRank, LR, count, 32, 128) ||
                !EncodeHcTma(maps[i].normalized, normH, D, count, 32, 128) ||
                (fp8 && !EncodeHcTma(maps[i].downInput, normH, D, count, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B)))
                return false;
        }
    }
    for (int first = 0; first < rows; ) {
        const int cnt = rows - first == finalTile ? finalTile : regularTile;
        const auto &tile = maps[cnt != regularTile];

        const float4 *rInTile = rInPtr + size_t(first) * (D / 4);
        float4 *rOutTile = hasBlock ? (rOutPtr + size_t(first) * (D / 4)) : nullptr;
        const void *blkTile = hasBlock
            ? (blockFp32
                ? static_cast<const void *>(static_cast<const float *>(block->cudaData) + size_t(first) * N)
                : static_cast<const void *>(static_cast<const half *>(block->cudaData) + size_t(first) * N))
            : nullptr;
        const float *prevInjTile = hasBlock ? (prevInjPtr + size_t(first) * HC) : nullptr;
        float *nextInjTile = computeInject ? (nextInjPtr + size_t(first) * HC) : nullptr;

        if (!normWeight) {
            const int vectors = cnt * (D / 4);
            HcPackNormalized<<<(vectors + 255) / 256, 256, 0, stream>>>(
                rInTile, reinterpret_cast<uint2 *>(normH), vectors);
        } else if (!needsTma) {
            auto launchSmall = [&](auto has, auto isFloat, auto doInj) {
                LaunchHcPdl(
                    HcCombineNormInjectSmallKernel<decltype(has)::value, decltype(isFloat)::value, decltype(doInj)::value>,
                    dim3(cnt * HC), dim3(256), 0, stream, true,
                    rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                    reinterpret_cast<uint4 *>(normH), injPart, cnt, eps, injectScales);
            };
            if (!hasBlock) {
                if (computeInject) launchSmall(std::false_type{}, std::false_type{}, std::true_type{});
                else launchSmall(std::false_type{}, std::false_type{}, std::false_type{});
            } else if (blockFp32) {
                if (computeInject) launchSmall(std::true_type{}, std::true_type{}, std::true_type{});
                else launchSmall(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                if (computeInject) launchSmall(std::true_type{}, std::false_type{}, std::true_type{});
                else launchSmall(std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else if (fp8 && computeInject) {
            const bool overlapPrev = (first > 0);
            auto launch = [&](auto has, auto isFloat) {
                LaunchHcPdl(HcCombineNormInjectKernel<decltype(has)::value, decltype(isFloat)::value, true, true>,
                    dim3(cnt), dim3(512), 0, stream, overlapPrev,
                    rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                    reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps, injectScales, overlapPrev);
            };
            if (!hasBlock) launch(std::false_type{}, std::false_type{});
            else if (blockFp32) launch(std::true_type{}, std::true_type{});
            else launch(std::true_type{}, std::false_type{});
        } else if (hasBlock) {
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

        if (!needsTma) {
            constexpr int splits = HcFp8DownSplits(registerTileMaxRows);
            auto launchThin = [&](auto mtTag) {
                constexpr int MT = decltype(mtTag)::value;
                const int mBlocks = (cnt + MT * 8 - 1) / (MT * 8);
                int *counter = FastllmCudaSplitKGraphCounters::Scope::Take(mBlocks * (LR/16));
                LaunchHcPdl(HcFp8DownThin<splits, MT>, dim3(LR / 16, mBlocks, splits), dim3(128), 0, stream, true,
                    normH, static_cast<const uint8_t *>(downWeight.cudaData), downScales,
                    static_cast<float *>(ltWs), cnt, counter, lowRank, injPart,
                    injPart ? nextInjTile : static_cast<float *>(nullptr));
                if (!counter) {
                    const int pairs = cnt * LR / 2;
                    LaunchHcPdl(HcFp8DownSiluThin<splits>, dim3((pairs + 255) / 256), dim3(256), 0, stream, true,
                        static_cast<const float2 *>(ltWs), reinterpret_cast<half2 *>(lowRank), pairs,
                        injPart, injPart ? nextInjTile : static_cast<float *>(nullptr), cnt);
                }
                auto finish = [&](auto *out) {
                    using Out = std::remove_pointer_t<decltype(out)>;
                    LaunchHcPdl(HcFp8UpMixThin<Out, MT>, dim3(N / 16, mBlocks), dim3(128), 0, stream, true,
                        lowRank, static_cast<const uint8_t *>(upWeight.cudaData), normH,
                        out + size_t(first) * N, upScales, cnt,
                        mixedHalfPtr ? mixedHalfPtr + size_t(first) * N : nullptr);
                };
                if (floatOutput) finish(static_cast<float *>(mixedOut.cudaData));
                else finish(mixedPtr);
            };
            if (cnt <= 8) launchThin(std::integral_constant<int, 1>{});
            else if (cnt <= 16) launchThin(std::integral_constant<int, 2>{});
            else launchThin(std::integral_constant<int, 4>{});
            first += cnt;
            continue;
        }
        // Preserve the reference split-K grouping before SiLU and FP16 rounding.
        if (useFp8Opt && cnt >= 512 && HcFp8DownSplits(cnt) == kHcDownWsSplits) {
            LaunchHcFp8DownWs(tile.downInput, downB128, downScales,
                static_cast<float *>(ltWs), lowRank, cnt, stream);
        } else if (fp8) {
            auto launch = [&](auto partitions) {
                LaunchHcFp8Down<decltype(partitions)::value>(tile.downInput, downB, downScales,
                    static_cast<float *>(ltWs), lowRank, cnt, stream);
            };
            switch (HcFp8DownSplits(cnt)) {
                case 4: launch(std::integral_constant<int, 4>{}); break;
                case 16: launch(std::integral_constant<int, 16>{}); break;
                default: launch(std::integral_constant<int, 8>{}); break;
            }
        } else if (!RunDownLt(device, cnt, downWPtr, normH, lowRank, ltWs, ltWsBytes, stream)) {
            AssertInFastLLM(first == 0, "SM120 HC down cuBLASLt failed mid-sequence.");
            return false;
        }
        const int count2 = cnt * (LR / 2);
        if (!fp8) SiluDiv4HalfInplaceKernel<<<(count2 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<half2 *>(lowRank), count2);

        if (useFp8Opt) {
            dim3 grid(N / 32, (cnt + 63) / 64);
            if (floatOutput) LaunchHcPdl(HcUpMixTmaFp8OptKernel<true>, grid, dim3(160), sizeof(TmaUpOptSmem), stream, true,
                tile.low, mapWOpt, tile.normalized, static_cast<void *>(static_cast<float *>(mixedOut.cudaData) + size_t(first) * N),
                cnt, upScales, mixedHalfPtr ? (mixedHalfPtr + size_t(first) * N) : nullptr);
            else LaunchHcPdl(HcUpMixTmaFp8OptKernel<false>, grid, dim3(160), sizeof(TmaUpOptSmem), stream, true,
                tile.low, mapWOpt, tile.normalized, static_cast<void *>(mixedPtr + size_t(first) * N),
                cnt, upScales, static_cast<half *>(nullptr));
        } else {
            dim3 grid(N / 32, (cnt + 127) / 128);
            if (floatOutput) LaunchHcPdl(HcUpMixTmaFp32AccKernel<true, true>, grid, dim3(288), sizeof(TmaUpSmem), stream, true,
                tile.low, mapW, tile.normalized, static_cast<void *>(static_cast<float *>(mixedOut.cudaData) + size_t(first) * N),
                cnt, upScales, mixedHalfPtr ? (mixedHalfPtr + size_t(first) * N) : nullptr);
            else if (fp8) LaunchHcPdl(HcUpMixTmaFp32AccKernel<true, false>, grid, dim3(288), sizeof(TmaUpSmem), stream, true,
                tile.low, mapW, tile.normalized, static_cast<void *>(mixedPtr + size_t(first) * N),
                cnt, upScales, static_cast<half *>(nullptr));
            else LaunchHcPdl(HcUpMixTmaFp32AccKernel<false, false>, grid, dim3(288), sizeof(TmaUpSmem), stream, true,
                tile.low, mapW, tile.normalized, static_cast<void *>(mixedPtr + size_t(first) * N),
                cnt, NoHcScales{}, static_cast<half *>(nullptr));
        }

        first += cnt;
    }
    const cudaError_t status = cudaGetLastError();
    if (fp8) AssertInFastLLM(status == cudaSuccess, "SM120 FP8 HC kernel launch failed.");
    return status == cudaSuccess;
}

bool TrySm120HcPrefill(const Data &input, const Data *block, const Data *previous,
                       const Data &norm, const Data &down, const Data &up, const Data *inject,
                       int groups, float eps, Data &residual, Data &mixed, Data *injection,
                       Data *mixedHalfOut) {
    return RunSm120HcPrefill(input, block, previous, &norm, down, up, inject,
                             groups, eps, residual, mixed, injection, mixedHalfOut);
}

bool TrySm120HcNormalizedMix(const Data &input, const Data &down, const Data &up, int groups, Data &mixed) {
    return down.dataType == FP8_E4M3 && RunSm120HcPrefill(input, nullptr, nullptr, nullptr, down, up,
                                                         nullptr, groups, 0.f, mixed, mixed, nullptr);
}

} // namespace fastllm
