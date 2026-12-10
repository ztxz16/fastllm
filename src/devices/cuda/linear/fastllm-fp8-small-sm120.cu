#include "devices/cuda/fastllm-fp8-small-sm120.h"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "../low_latency/data_layout.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace fastllm {
namespace {

static bool Aligned16(const void *ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static bool ValidBlock128Fp8Weight(const Data &w, int device, int m, int k) {
    if (w.dataType != DataType::FP8_E4M3 || w.dims.size() != 2 ||
        w.dims[0] != k || w.dims[1] != m || w.IsRepacked ||
        FastllmCudaHasFp8MarlinLayout(w) ||
        !cuda::low_latency::DenseData(w, device) || !Aligned16(w.cudaData)) {
        return false;
    }
    if (w.blockM != 128 || w.blockK <= 0) return false;
    if (w.blockK != 128 && !(k < 128 && w.blockK >= k)) return false;
    const size_t expectedScales = size_t((k + w.blockK - 1) / w.blockK) * size_t(m / 128);
    return w.scales.size() == expectedScales;
}

__device__ __forceinline__ uint32_t E4m3PairU32(unsigned short codes) {
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(codes));
    return pair;
}

__device__ __forceinline__ void MmaF16F32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename InT>
__device__ __forceinline__ uint4 LoadAct8AsHalf(const InT *ptr);

template <>
__device__ __forceinline__ uint4 LoadAct8AsHalf<half>(const half *ptr) {
    return *reinterpret_cast<const uint4 *>(ptr);
}

template <>
__device__ __forceinline__ uint4 LoadAct8AsHalf<float>(const float *ptr) {
    const float4 v0 = *reinterpret_cast<const float4 *>(ptr);
    const float4 v1 = *reinterpret_cast<const float4 *>(ptr + 4);
    const half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const half2 h3 = __floats2half2_rn(v1.z, v1.w);
    return {
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1),
        *reinterpret_cast<const uint32_t *>(&h2),
        *reinterpret_cast<const uint32_t *>(&h3)
    };
}

template <typename OutT>
__device__ __forceinline__ OutT CastFromFloat(float v);

template <>
__device__ __forceinline__ half CastFromFloat<half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ float CastFromFloat<float>(float v) {
    return v;
}

__device__ __forceinline__ void PrefetchW128(const uint8_t *w0, const uint8_t *w1, int offset) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + 64 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + 64 + offset));
}

__device__ __forceinline__ void PrefetchW128L2(const uint8_t *w0, const uint8_t *w1, int offset) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + offset));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w1 + offset));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + 64 + offset));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w1 + 64 + offset));
}

template <typename InT, int MTiles>
__device__ __forceinline__ void DotBlock128(
    const uint8_t *w0, const uint8_t *w1, const InT *xBase,
    const int (&tok)[MTiles], int m, int kBlockOff, int offset,
    float (&acc)[MTiles][4])
{
    const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(w0 + offset));
    const uint4 b0 = __ldg(reinterpret_cast<const uint4 *>(w1 + offset));
    const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(w0 + 64 + offset));
    const uint4 b1 = __ldg(reinterpret_cast<const uint4 *>(w1 + 64 + offset));
    const uint4 aw[2] = {a0, a1};
    const uint4 bw[2] = {b0, b1};

    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int kBase = kBlockOff + ki * 64 + offset;
        const uint32_t wr0[4] = {aw[ki].x, aw[ki].y, aw[ki].z, aw[ki].w};
        const uint32_t wr1[4] = {bw[ki].x, bw[ki].y, bw[ki].z, bw[ki].w};
        #pragma unroll
        for (int halfK = 0; halfK < 2; ++halfK) {
            uint4 xv[MTiles];
            #pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                xv[mt] = LoadAct8AsHalf<InT>(xBase + size_t(tok[mt]) * m + kBase + halfK * 8);
            }
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = halfK * 2 + q;
                const uint32_t wf[4] = {
                    E4m3PairU32(wr0[p]),
                    E4m3PairU32(wr1[p]),
                    E4m3PairU32(wr0[p] >> 16),
                    E4m3PairU32(wr1[p] >> 16)
                };
                #pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const uint32_t x0 = (q == 0) ? xv[mt].x : xv[mt].z;
                    const uint32_t x1 = (q == 0) ? xv[mt].y : xv[mt].w;
                    MmaF16F32(acc[mt], wf, x0, x1);
                }
            }
        }
    }
}

template <typename Kernel, typename... Args>
static bool LaunchPdl(Kernel fn, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const cudaError_t status = cudaLaunchKernelEx(&config, fn, args...);
    if (status == cudaSuccess) return true;
    if (status != cudaErrorNotSupported && status != cudaErrorInvalidValue) return false;
    cudaGetLastError();
    fn<<<grid, block, 0, stream>>>(args...);
    return cudaGetLastError() == cudaSuccess;
}

// Scalar-output projections use a warp reduction with FP32 accumulation.
template <typename InT, typename OutT>
__global__ __launch_bounds__(256)
void Sm120Fp8Block128GemvN1Kernel(
    const InT *__restrict__ x, const uint8_t *__restrict__ w,
    const float *__restrict__ scales, const float *__restrict__ bias,
    OutT *__restrict__ out, int n, int m)
{
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int numKBlocks = m >> 7;
    const InT *xRow = x + size_t(row) * m;

    float acc = 0.0f;
    for (int idx = tid * 8; idx < m; idx += 256 * 8) {
        const uint2 wv = __ldg(reinterpret_cast<const uint2 *>(w + idx));
        const float sc = __ldg(scales + (idx >> 7));
        const uint32_t u0 = E4m3PairU32(wv.x);
        const uint32_t u1 = E4m3PairU32(wv.x >> 16);
        const uint32_t u2 = E4m3PairU32(wv.y);
        const uint32_t u3 = E4m3PairU32(wv.y >> 16);
        const half2 h0 = *reinterpret_cast<const half2 *>(&u0);
        const half2 h1 = *reinterpret_cast<const half2 *>(&u1);
        const half2 h2 = *reinterpret_cast<const half2 *>(&u2);
        const half2 h3 = *reinterpret_cast<const half2 *>(&u3);
        float2 d{0.f, 0.f};
        if constexpr (std::is_same_v<InT, float>) {
            const float4 xv0 = *reinterpret_cast<const float4 *>(xRow + idx);
            const float4 xv1 = *reinterpret_cast<const float4 *>(xRow + idx + 4);
            d = __ffma2_rn({xv0.x, xv0.y}, __half22float2(h0), d);
            d = __ffma2_rn({xv0.z, xv0.w}, __half22float2(h1), d);
            d = __ffma2_rn({xv1.x, xv1.y}, __half22float2(h2), d);
            d = __ffma2_rn({xv1.z, xv1.w}, __half22float2(h3), d);
        } else {
            const uint4 xv = *reinterpret_cast<const uint4 *>(xRow + idx);
            const half2 *xh = reinterpret_cast<const half2 *>(&xv);
            d = __ffma2_rn(__half22float2(xh[0]), __half22float2(h0), d);
            d = __ffma2_rn(__half22float2(xh[1]), __half22float2(h1), d);
            d = __ffma2_rn(__half22float2(xh[2]), __half22float2(h2), d);
            d = __ffma2_rn(__half22float2(xh[3]), __half22float2(h3), d);
        }
        acc = fmaf(d.x + d.y, sc, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                    ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]));
        if (bias) tot += bias[0];
        out[row] = CastFromFloat<OutT>(tot);
    }
    (void)numKBlocks;
}

// 2. Single-weight small-M block-128 FP8 W8A16 Sliced-K MMA kernel.
template <typename InT, typename OutT, int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Sm120Fp8Block128W8A16LinearKernel(
    const InT *__restrict__ x, const uint8_t *__restrict__ weight,
    const float *__restrict__ scales, const float *__restrict__ bias,
    OutT *__restrict__ output, int n, int m, int k, int blockK)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int baseRow = blockIdx.x * 16;
    const int feat0 = baseRow + (lane >> 2);
    const int rowBase = blockIdx.y * (MTiles * 8);
    const int offset = (lane & 3) * 16;
    const int numKBlocks = m >> 7;
    const int scaleRowOff = (baseRow / blockK) * numKBlocks;

    const uint8_t *wRow0 = weight + size_t(feat0) * m;
    const uint8_t *wRow1 = wRow0 + size_t(8) * m;

    if (warp < numKBlocks) {
        PrefetchW128(wRow0 + warp * 128, wRow1 + warp * 128, offset);
        if (warp + KW < numKBlocks) {
            PrefetchW128L2(wRow0 + (warp + KW) * 128, wRow1 + (warp + KW) * 128, offset);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif

    int tok[MTiles];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + (lane >> 2), n - 1);
    }

    float sum[MTiles][4]{};
    for (int kb = warp; kb < numKBlocks; kb += KW) {
        if (kb + KW < numKBlocks) {
            PrefetchW128(wRow0 + (kb + KW) * 128, wRow1 + (kb + KW) * 128, offset);
        }
        const float sc = __ldg(scales + scaleRowOff + kb);
        float acc[MTiles][4]{};
        DotBlock128<InT, MTiles>(wRow0 + kb * 128, wRow1 + kb * 128, x, tok, m, kb * 128, offset, acc);
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
        }
    }

    __shared__ float4 scratch[MTiles][KW][32];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (warp < MTiles) {
        float4 v = scratch[warp][0][lane];
        #pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 t = scratch[warp][w][lane];
            v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
        }
        if (bias) {
            const float b0 = bias[feat0];
            const float b1 = bias[feat0 + 8];
            v.x += b0; v.y += b0; v.z += b1; v.w += b1;
        }
        const int token0 = rowBase + warp * 8 + (lane & 3) * 2;
        if (token0 < n) {
            output[size_t(token0) * k + feat0] = CastFromFloat<OutT>(v.x);
            output[size_t(token0) * k + feat0 + 8] = CastFromFloat<OutT>(v.z);
        }
        if (token0 + 1 < n) {
            output[size_t(token0 + 1) * k + feat0] = CastFromFloat<OutT>(v.y);
            output[size_t(token0 + 1) * k + feat0 + 8] = CastFromFloat<OutT>(v.w);
        }
    }
}

struct Sm120Fp8MultiSpec {
    int count;
    const uint8_t *w[4];
    const float *scales[4];
    half *out[4];
    int k[4];
    int blockK[4];
    int tileOff[5];
};

// 3. Multi-weight FP8 block-128 W8A16 Sliced-K MMA kernel sharing one FP16 input.
template <int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Sm120Fp8Block128MultiLinearKernel(
    const half *__restrict__ x, Sm120Fp8MultiSpec spec, int n, int m)
{
    const int tileId = blockIdx.x;
    int job = 0;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    }
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const uint8_t *weight = spec.w[job];
    const float *scales = spec.scales[job];
    half *output = spec.out[job];
    const int k = spec.k[job];
    const int blockK = spec.blockK[job];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int feat0 = baseRow + (lane >> 2);
    const int rowBase = blockIdx.y * (MTiles * 8);
    const int offset = (lane & 3) * 16;
    const int numKBlocks = m >> 7;
    const int scaleRowOff = (baseRow / blockK) * numKBlocks;

    const uint8_t *wRow0 = weight + size_t(feat0) * m;
    const uint8_t *wRow1 = wRow0 + size_t(8) * m;

    if (warp < numKBlocks) {
        PrefetchW128(wRow0 + warp * 128, wRow1 + warp * 128, offset);
        if (warp + KW < numKBlocks) {
            PrefetchW128L2(wRow0 + (warp + KW) * 128, wRow1 + (warp + KW) * 128, offset);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif

    int tok[MTiles];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + (lane >> 2), n - 1);
    }

    float sum[MTiles][4]{};
    for (int kb = warp; kb < numKBlocks; kb += KW) {
        if (kb + KW < numKBlocks) {
            PrefetchW128(wRow0 + (kb + KW) * 128, wRow1 + (kb + KW) * 128, offset);
        }
        const float sc = __ldg(scales + scaleRowOff + kb);
        float acc[MTiles][4]{};
        DotBlock128<half, MTiles>(wRow0 + kb * 128, wRow1 + kb * 128, x, tok, m, kb * 128, offset, acc);
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
        }
    }

    __shared__ float4 scratch[MTiles][KW][32];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
    }
    __syncthreads();

    if (warp < MTiles) {
        float4 v = scratch[warp][0][lane];
        #pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 t = scratch[warp][w][lane];
            v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
        }
        const int token0 = rowBase + warp * 8 + (lane & 3) * 2;
        if (token0 < n) {
            output[size_t(token0) * k + feat0] = __float2half_rn(v.x);
            output[size_t(token0) * k + feat0 + 8] = __float2half_rn(v.z);
        }
        if (token0 + 1 < n) {
            output[size_t(token0 + 1) * k + feat0] = __float2half_rn(v.y);
            output[size_t(token0 + 1) * k + feat0 + 8] = __float2half_rn(v.w);
        }
    }
}

struct Sm120GdnSeqConvSpecVal {
    static constexpr int MAX_REQS = 32;
    FastllmCudaGdnSeqConvItem items[MAX_REQS];
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ FastllmCudaGdnSeqConvItem Item(int i) const { return items[i]; }
};

struct Sm120GdnSeqConvSpecPtr {
    const FastllmCudaGdnSeqConvItem *items;
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ FastllmCudaGdnSeqConvItem Item(int i) const { return items[i]; }
};

// 4. Fused GDN QKV+Z+beta+alpha FP8 block-128 projection + 4-tap causal conv1d + SiLU + history/capture.
template <int KW, int MTiles, typename ConvSpecArg>
__global__ __launch_bounds__(KW * 32, 2)
void Sm120Fp8Block128GdnFusedConvSeqKernel(
    const half *__restrict__ x, Sm120Fp8MultiSpec spec,
    const float *__restrict__ convWeight, ConvSpecArg convSpec,
    float *__restrict__ convOut, int n, int m)
{
    const int tileId = blockIdx.x;
    int job = 0;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    }
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const uint8_t *weight = spec.w[job];
    const float *scales = spec.scales[job];
    half *output = spec.out[job];
    const int k = spec.k[job];
    const int blockK = spec.blockK[job];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int feat0 = baseRow + (lane >> 2);
    const int offset = (lane & 3) * 16;
    const int numKBlocks = m >> 7;
    const int scaleRowOff = (baseRow / blockK) * numKBlocks;

    const uint8_t *wRow0 = weight + size_t(feat0) * m;
    const uint8_t *wRow1 = wRow0 + size_t(8) * m;

    if (warp < numKBlocks) {
        PrefetchW128(wRow0 + warp * 128, wRow1 + warp * 128, offset);
        if (warp + KW < numKBlocks) {
            PrefetchW128L2(wRow0 + (warp + KW) * 128, wRow1 + (warp + KW) * 128, offset);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif

    int tok[MTiles];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(mt * 8 + (lane >> 2), n - 1);
    }

    float sum[MTiles][4]{};
    for (int kb = warp; kb < numKBlocks; kb += KW) {
        if (kb + KW < numKBlocks) {
            PrefetchW128(wRow0 + (kb + KW) * 128, wRow1 + (kb + KW) * 128, offset);
        }
        const float sc = __ldg(scales + scaleRowOff + kb);
        float acc[MTiles][4]{};
        DotBlock128<half, MTiles>(wRow0 + kb * 128, wRow1 + kb * 128, x, tok, m, kb * 128, offset, acc);
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
        }
    }

    __shared__ float4 scratch[MTiles][KW][32];
    __shared__ half sQkv[MTiles * 8][16];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    // All weight HBM reads are complete; allow PDL-enabled Qwen4GatedDeltaRuleSequenceRegBatchKernel
    // to launch and prefetch recurrent headState while epilogue/conv1d finishes.
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (job == 0) {
        if (warp < MTiles) {
            float4 v = scratch[warp][0][lane];
            #pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 t = scratch[warp][w][lane];
                v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
            }
            const int r0 = warp * 8 + (lane & 3) * 2;
            const int c0 = lane >> 2;
            if (r0 < n) {
                sQkv[r0][c0] = __float2half_rn(v.x);
                sQkv[r0][c0 + 8] = __float2half_rn(v.z);
            }
            if (r0 + 1 < n) {
                sQkv[r0 + 1][c0] = __float2half_rn(v.y);
                sQkv[r0 + 1][c0 + 8] = __float2half_rn(v.w);
            }
        }
        __syncthreads();
        const int reqCount = convSpec.Count();
        const int totalWork = reqCount * 16;
        for (int work = threadIdx.x; work < totalWork; work += KW * 32) {
            const int req = work >> 4;
            const int localCh = work & 15;
            const int ch = baseRow + localCh;
            const FastllmCudaGdnSeqConvItem it = convSpec.Item(req);
            const int seqLen = it.seqLen;
            if (seqLen <= 0) continue;
            const int rowBase = it.startRow;
            const float4 wv = reinterpret_cast<const float4 *>(convWeight)[ch];
            float4 *hPtr = reinterpret_cast<float4 *>(it.state) + ch;
            const float4 hv = *hPtr;
            float s0 = hv.x, s1 = hv.y, s2 = hv.z, s3 = hv.w;
            half *capBase = static_cast<half *>(it.captureOut);
            half *cap = capBase ? (capBase + ch) : nullptr;
            float *outBase = convOut + size_t(rowBase) * k + ch;
            for (int t = 0; t < seqLen; ++t) {
                const half raw = sQkv[rowBase + t][localCh];
                if (cap) cap[size_t(t) * k] = raw;
                const float d = __half2float(raw);
                float value = fastllm::cuda_conv::Accumulate<half, false>(0.f, s1, wv.x);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, s2, wv.y);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, s3, wv.z);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, d, wv.w);
                outBase[size_t(t) * k] = fastllm::cuda_conv::SiluPromoted(value);
                s0 = s1; s1 = s2; s2 = s3; s3 = d;
            }
            *hPtr = make_float4(s0, s1, s2, s3);
        }
    } else {
        if (warp < MTiles) {
            float4 v = scratch[warp][0][lane];
            #pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 t = scratch[warp][w][lane];
                v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
            }
            const int token0 = warp * 8 + (lane & 3) * 2;
            if (token0 < n) {
                output[size_t(token0) * k + feat0] = __float2half_rn(v.x);
                output[size_t(token0) * k + feat0 + 8] = __float2half_rn(v.z);
            }
            if (token0 + 1 < n) {
                output[size_t(token0 + 1) * k + feat0] = __float2half_rn(v.y);
                output[size_t(token0 + 1) * k + feat0 + 8] = __float2half_rn(v.w);
            }
        }
    }
}

} // namespace

bool TryFastllmCudaSm120SmallFp8Linear(const Data &input, Data &weight, const Data &bias,
                                       Data &output, int n, int m, int k) {
    if (FastllmCudaRuntimeArch() != 120) return false;
    if (n <= 0 || m < 256 || (m % 128) != 0 || k <= 0 || k > 32768) return false;
    // Sub-block output widths cannot use the blockwise CUTLASS GEMM. During
    // capture, tile additional rows here instead of staging weights for cuBLAS.
    if (n > 64 && (input.dataType != FLOAT16 || k < 16 || k >= 128 ||
                   (n - 1) / 16 >= 65535 || !FastllmCudaGraphIsCapturingFast())) return false;
    if (k != 1 && (k < 16 || (k % 16) != 0)) return false;
    if ((input.dataType != DataType::FLOAT16 && input.dataType != DataType::FLOAT32) ||
        output.dataType != input.dataType) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    if (!cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(output, device) ||
        !ValidBlock128Fp8Weight(weight, device, m, k) ||
        !Aligned16(input.cudaData) ||
        cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, weight)) {
        return false;
    }
    if (input.Count(0) != uint64_t(n) * m || output.Count(0) != uint64_t(n) * k) return false;

    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || !cuda::low_latency::DenseData(bias, device) ||
            bias.Count(0) != uint64_t(k)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }

    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    cudaStream_t stream = cudaStreamPerThread;
    if (k == 1) {
        if (input.dataType == DataType::FLOAT16) {
            Sm120Fp8Block128GemvN1Kernel<half, half><<<dim3(n), dim3(256), 0, stream>>>(
                static_cast<const half *>(input.cudaData),
                static_cast<const uint8_t *>(weight.cudaData),
                scales, biasPtr, static_cast<half *>(output.cudaData), n, m);
        } else {
            Sm120Fp8Block128GemvN1Kernel<float, float><<<dim3(n), dim3(256), 0, stream>>>(
                static_cast<const float *>(input.cudaData),
                static_cast<const uint8_t *>(weight.cudaData),
                scales, biasPtr, static_cast<float *>(output.cudaData), n, m);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Choose KW purely from (dtype, k, m) (independent of n) so row batching is bit-exact across n.
    // More than 16 input rows use additional CTAs to limit register pressure.
    const bool useKw8 = (input.dataType == DataType::FLOAT16 && m >= 1024 && k <= 1024);
    auto dispatch = [&](auto typeTag, auto kwTag, auto mtTag) -> bool {
        using T = typename decltype(typeTag)::type;
        constexpr int KW = decltype(kwTag)::value;
        constexpr int MT = decltype(mtTag)::value;
        const dim3 grid(k / 16, (n + MT * 8 - 1) / (MT * 8));
        return LaunchPdl(Sm120Fp8Block128W8A16LinearKernel<T, T, KW, MT>,
                         grid, dim3(KW * 32), stream,
                         static_cast<const T *>(input.cudaData),
                         static_cast<const uint8_t *>(weight.cudaData),
                         scales, biasPtr, static_cast<T *>(output.cudaData),
                         n, m, k, weight.blockK);
    };
    auto dispatchMt = [&](auto typeTag, auto kwTag) -> bool {
        if (n <= 8) return dispatch(typeTag, kwTag, std::integral_constant<int, 1>{});
        return dispatch(typeTag, kwTag, std::integral_constant<int, 2>{});
    };
    auto dispatchKw = [&](auto typeTag) -> bool {
        if (useKw8) return dispatchMt(typeTag, std::integral_constant<int, 8>{});
        return dispatchMt(typeTag, std::integral_constant<int, 4>{});
    };
    if (input.dataType == DataType::FLOAT16) return dispatchKw(std::common_type<half>{});
    return dispatchKw(std::common_type<float>{});
}

bool TryFastllmCudaSm120SmallFp8MultiLinear(const Data &input, Data *const *weights,
                                            Data *const *outputs, int count) {
    if (FastllmCudaRuntimeArch() != 120) return false;
    if (!weights || !outputs || count < 2 || count > 4 ||
        input.dataType != DataType::FLOAT16 || input.dims.empty()) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    const int m = input.dims.back();
    if (m < 256 || (m % 128) != 0 || !cuda::low_latency::DenseData(input, device) ||
        !Aligned16(input.cudaData)) {
        return false;
    }
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > 64) return false;
    const int n = static_cast<int>(n64);

    Sm120Fp8MultiSpec spec{};
    spec.count = count;
    spec.tileOff[0] = 0;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || weights[i]->dims.size() != 2) return false;
        const int k = weights[i]->dims[0];
        if (k < 16 || (k % 16) != 0 || k > 32768 || !ValidBlock128Fp8Weight(*weights[i], device, m, k)) {
            return false;
        }
        if (outputs[i]->dataType != DataType::FLOAT16 ||
            !cuda::low_latency::DenseData(*outputs[i], device) ||
            outputs[i]->Count(0) != uint64_t(n) * k ||
            cuda::low_latency::DataOverlap(*outputs[i], input) ||
            cuda::low_latency::DataOverlap(*outputs[i], *weights[i])) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (cuda::low_latency::DataOverlap(*outputs[i], *outputs[j])) return false;
        }
        const float *sc = FastllmCudaBlockFp8Scales(*weights[i]);
        if (!sc) return false;
        spec.w[i] = static_cast<const uint8_t *>(weights[i]->cudaData);
        spec.scales[i] = sc;
        spec.out[i] = static_cast<half *>(outputs[i]->cudaData);
        spec.k[i] = k;
        spec.blockK[i] = weights[i]->blockK;
        spec.tileOff[i + 1] = spec.tileOff[i] + k / 16;
    }

    cudaStream_t stream = cudaStreamPerThread;
    auto launch = [&](auto mtTag) -> bool {
        constexpr int MT = decltype(mtTag)::value;
        const dim3 grid(spec.tileOff[count], (n + MT * 8 - 1) / (MT * 8));
        return LaunchPdl(Sm120Fp8Block128MultiLinearKernel<4, MT>,
                         grid, dim3(128), stream,
                         static_cast<const half *>(input.cudaData), spec, n, m);
    };
    if (n <= 8) return launch(std::integral_constant<int, 1>{});
    if (n <= 16) return launch(std::integral_constant<int, 2>{});
    return launch(std::integral_constant<int, 4>{});
}

bool TryFastllmCudaSm120SmallFp8GdnFusedConvSeq(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
    Data &convOutput, const void *indirectSpec, int indirectCount)
{
    if (FastllmCudaRuntimeArch() != 120) return false;
    if (count != 4 || !weights || !outputs || input.dataType != DataType::FLOAT16 ||
        input.dims.size() != 3 || input.dims[0] != 1) {
        return false;
    }
    const int n = input.dims[1];
    const int m = input.dims[2];
    if (n < 1 || n > 32 || m < 256 || (m % 128) != 0) return false;
    const int reqCount = indirectSpec ? indirectCount : int(items.size());
    if (reqCount < 1 || reqCount > Sm120GdnSeqConvSpecVal::MAX_REQS) return false;

    const int device = FastllmCudaGetDevice();
    if (!cuda::low_latency::DenseData(input, device) || !Aligned16(input.cudaData)) return false;

    Sm120Fp8MultiSpec spec{};
    spec.count = 4;
    spec.tileOff[0] = 0;
    for (int i = 0; i < 4; ++i) {
        if (!weights[i] || weights[i]->dims.size() != 2) return false;
        const int k = weights[i]->dims[0];
        if (k < 16 || (k % 16) != 0 || k > 32768 || !ValidBlock128Fp8Weight(*weights[i], device, m, k)) {
            return false;
        }
        const float *sc = FastllmCudaBlockFp8Scales(*weights[i]);
        if (!sc) return false;
        spec.w[i] = static_cast<const uint8_t *>(weights[i]->cudaData);
        spec.scales[i] = sc;
        spec.k[i] = k;
        spec.blockK[i] = weights[i]->blockK;
        spec.tileOff[i + 1] = spec.tileOff[i] + k / 16;
        if (i > 0) {
            if (!outputs[i] || outputs[i]->dataType != DataType::FLOAT16 ||
                !cuda::low_latency::DenseData(*outputs[i], device) ||
                outputs[i]->Count(0) != uint64_t(n) * k ||
                cuda::low_latency::DataOverlap(*outputs[i], input) ||
                cuda::low_latency::DataOverlap(*outputs[i], *weights[i])) {
                return false;
            }
            spec.out[i] = static_cast<half *>(outputs[i]->cudaData);
        } else {
            spec.out[0] = nullptr;
        }
    }

    const int channels = spec.k[0];
    if (convWeight.dataType != DataType::FLOAT32 || !cuda::low_latency::DenseData(convWeight, device) ||
        convWeight.Count(0) != uint64_t(channels) * 4 || !Aligned16(convWeight.cudaData) ||
        convOutput.dataType != DataType::FLOAT32 || !cuda::low_latency::DenseData(convOutput, device) ||
        convOutput.Count(0) != uint64_t(n) * channels ||
        cuda::low_latency::DataOverlap(convOutput, input)) {
        return false;
    }

    Sm120GdnSeqConvSpecVal directSpec{};
    if (!indirectSpec) {
        directSpec.count = reqCount;
        for (int i = 0; i < reqCount; ++i) {
            const auto &it = items[i];
            if (!it.state || !Aligned16(it.state) || it.seqLen <= 0 ||
                it.startRow < 0 || it.startRow + it.seqLen > n) {
                return false;
            }
            for (int j = 0; j < i; ++j) if (it.state == items[j].state) return false;
            directSpec.items[i] = it;
        }
    }

    cudaStream_t stream = cudaStreamPerThread;
    auto launchSpec = [&](auto convArg) -> bool {
        using CArg = decltype(convArg);
        auto launchMt = [&](auto mtTag) -> bool {
            constexpr int MT = decltype(mtTag)::value;
            return LaunchPdl(Sm120Fp8Block128GdnFusedConvSeqKernel<4, MT, CArg>,
                             dim3(spec.tileOff[4]), dim3(128), stream,
                             static_cast<const half *>(input.cudaData), spec,
                             static_cast<const float *>(convWeight.cudaData), convArg,
                             static_cast<float *>(convOutput.cudaData), n, m);
        };
        if (n <= 8) return launchMt(std::integral_constant<int, 1>{});
        if (n <= 16) return launchMt(std::integral_constant<int, 2>{});
        return launchMt(std::integral_constant<int, 4>{});
    };

    if (indirectSpec) {
        return launchSpec(Sm120GdnSeqConvSpecPtr{
            static_cast<const FastllmCudaGdnSeqConvItem *>(indirectSpec), reqCount});
    }
    return launchSpec(directSpec);
}

} // namespace fastllm
