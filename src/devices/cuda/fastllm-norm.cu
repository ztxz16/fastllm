#include "devices/cuda/fastllm-cuda-norm.h"
#include "devices/cuda/fastllm-cuda-norm.cuh"
#include "fastllm-split-workspace.cuh"

namespace {
using namespace fastllm::cuda_norm;
using fastllm::cuda_launch::Launch;
cudaStream_t Stream(void *stream) { return stream ? (cudaStream_t)stream : cudaStreamPerThread; }

template<typename T>
bool FastllmCudaRMSNormImpl(const void *input, const float *weight, const void *gate, void *output, int rows,
                           int width, float eps, bool zeroCentered, void *stream) {
    if (!input || !weight || !output || rows < 1 || width < 1 || eps <= 0.f)
        return false;
    if (width == 2048 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(gate)) & 3) == 0) {
        return Launch<HiddenRMSNorm<T, false>>(rows, 128, 0, Stream(stream),
            (const T *)input, (T *)nullptr, weight,
            (const T *)gate, (T *)output, eps, zeroCentered);
    }
    if (rows >= 1024 && width == 128)
        return Launch<WarpRMSNorm<T, 128>>((rows + 3) / 4, 128, 0, Stream(stream),
            (const T *)input, weight, (const T *)gate, (T *)output, rows, eps, zeroCentered);
    if (rows >= 1024 && width == 256)
        return Launch<WarpRMSNorm<T, 256>>((rows + 3) / 4, 128, 0, Stream(stream),
            (const T *)input, weight, (const T *)gate, (T *)output, rows, eps, zeroCentered);
    return Launch<RMSNorm<T, true>>(rows, 256, 0, Stream(stream),
        (const T *)input, weight, (T *)output, width, eps, (const T *)gate, zeroCentered);
}
template<typename T>
bool FastllmCudaAddRMSNormImpl(void *residual, const void *input, const float *weight, void *output, int rows,
                              int width, float eps, bool zeroCentered, void *stream) {
    if (!residual || !input || !weight || !output || output == residual || output == input || rows < 1 ||
        width < 1 || eps <= 0.f)
        return false;
    if (width == 2048 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(residual)) & 3) == 0) {
        return Launch<HiddenRMSNorm<T, true>>(rows, 128, 0, Stream(stream),
            (const T *)input, (T *)residual, weight,
            (const T *)nullptr, (T *)output, eps, zeroCentered);
    }
    if (width == 2048)
        return Launch<AddRMSNorm<T, 2048>>(rows, 256, 0, Stream(stream),
            (T *)residual, (const T *)input, weight, (T *)output, width, eps, zeroCentered);
    return Launch<AddRMSNorm<T, 0>>(rows, 256, 0, Stream(stream),
        (T *)residual, (const T *)input, weight, (T *)output, width, eps, zeroCentered);
}
} // namespace

bool FastllmCudaRMSNorm(const void *input, const float *weight, const void *gate, void *output, int rows,
                           int width, float eps, bool zeroCentered, void *stream, bool fp16) {
    return fp16 ? FastllmCudaRMSNormImpl<__half>(input, weight, gate, output, rows, width, eps, zeroCentered, stream)
                : FastllmCudaRMSNormImpl<__nv_bfloat16>(input, weight, gate, output, rows, width, eps, zeroCentered, stream);
}

bool FastllmCudaAddRMSNorm(void *residual, const void *input, const float *weight, void *output, int rows,
                              int width, float eps, bool zeroCentered, void *stream, bool fp16) {
    return fp16 ? FastllmCudaAddRMSNormImpl<__half>(residual, input, weight, output, rows, width, eps, zeroCentered, stream)
                : FastllmCudaAddRMSNormImpl<__nv_bfloat16>(residual, input, weight, output, rows, width, eps, zeroCentered, stream);
}

// Match the paired BF16 loads and 1024-lane reduction of RMSNormKernelInner1.
// Keep both BF16 roundings before the next RMSNorm, including across layers.
namespace {
using MusePair = __nv_bfloat162;

__device__ __forceinline__ float MuseRmsScale(float sum, float eps, float *warpSums) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) warpSums[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = warpSums[lane];
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    return rsqrtf(__fdiv_rn(__shfl_sync(0xffffffff, sum, 0), 6656.f) + eps);
}

__global__ __launch_bounds__(1024) void MusePostNormResidualKernel(
        const MusePair *projected, MusePair *hidden, const float2 *postWeight, const float2 *nextWeight,
        MusePair *normalized, float postEps, float nextEps) {
    constexpr int pairs = 6656 / 2;
    int offset = blockIdx.x * pairs;
    __shared__ float partial[2][32];
    MusePair values[4], residual[4];
    float2 postScale[4], nextScale[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            values[j] = projected[offset + i];
            residual[j] = hidden[offset + i];
            postScale[j] = postWeight[i];
            float2 v = __bfloat1622float2(values[j]);
            sum += v.x * v.x + v.y * v.y;
        }
    }
    float scale = MuseRmsScale(sum, postEps, partial[0]);
    sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]), w = postScale[j];
            MusePair post = __floats2bfloat162_rn(v.x * scale * w.x, v.y * scale * w.y);
            float2 a = __bfloat1622float2(residual[j]), b = __bfloat1622float2(post);
            values[j] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            hidden[offset + i] = values[j];
            float2 y = __bfloat1622float2(values[j]);
            sum += y.x * y.x + y.y * y.y;
            if (nextWeight) nextScale[j] = nextWeight[i];
        }
    }
    if (!nextWeight) return;
    scale = MuseRmsScale(sum, nextEps, partial[1]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 1024;
        if (i < pairs) {
            float2 v = __bfloat1622float2(values[j]), w = nextScale[j];
            normalized[offset + i] = __floats2bfloat162_rn(v.x * scale * w.x, v.y * scale * w.y);
        }
    }
}
__device__ __forceinline__ uint32_t MusePackFp8x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
    return 0;
#endif
}

template<bool FUSE_FP8>
__global__ __launch_bounds__(512) void MusePostNormResidual512Kernel(
        const MusePair *__restrict__ projected, MusePair *__restrict__ hidden,
        const float2 *__restrict__ postWeight, const float2 *__restrict__ nextWeight,
        MusePair *__restrict__ normalized, uint8_t *__restrict__ outFp8, float *__restrict__ outScales,
        int rows, float postEps, float nextEps) {
    constexpr int pairs = 6656 / 2;
    const int row = blockIdx.x;
    const size_t offset = size_t(row) * pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float warpSums[32];
    __shared__ float scaleShared;
    alignas(16) __shared__ MusePair sHidden[FUSE_FP8 ? pairs : 1];

    auto exactRmsScale = [&](float s0, float s1, float eps) {
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, d);
            s1 += __shfl_down_sync(0xffffffffu, s1, d);
        }
        if (lane == 0) {
            warpSums[warp] = s0;
            warpSums[warp + 16] = s1;
        }
        __syncthreads();
        if (warp == 0) {
            float v = warpSums[lane];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) scaleShared = rsqrtf(__fdiv_rn(v, 6656.f) + eps);
        }
        __syncthreads();
        return scaleShared;
    };

    MusePair v0[4], v1[3];
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v0[j] = projected[offset + tid + j * 1024];
        float2 f0 = __bfloat1622float2(v0[j]);
        s0 += f0.x * f0.x + f0.y * f0.y;
        v1[j] = projected[offset + tid + 512 + j * 1024];
        float2 f1 = __bfloat1622float2(v1[j]);
        s1 += f1.x * f1.x + f1.y * f1.y;
    }
    if (tid < 256) {
        v0[3] = projected[offset + tid + 3072];
        float2 f0 = __bfloat1622float2(v0[3]);
        s0 += f0.x * f0.x + f0.y * f0.y;
    }

    float scale = exactRmsScale(s0, s1, postEps);
    s0 = 0.f; s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i0 = tid + j * 1024;
        float2 f0 = __bfloat1622float2(v0[j]), w0 = __ldg(postWeight + i0);
        MusePair p0 = __floats2bfloat162_rn(f0.x * scale * w0.x, f0.y * scale * w0.y);
        float2 a0 = __bfloat1622float2(hidden[offset + i0]), b0 = __bfloat1622float2(p0);
        v0[j] = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y);
        hidden[offset + i0] = v0[j];
        if constexpr (FUSE_FP8) sHidden[i0] = v0[j];
        float2 y0 = __bfloat1622float2(v0[j]);
        s0 += y0.x * y0.x + y0.y * y0.y;

        int i1 = i0 + 512;
        float2 f1 = __bfloat1622float2(v1[j]), w1 = __ldg(postWeight + i1);
        MusePair p1 = __floats2bfloat162_rn(f1.x * scale * w1.x, f1.y * scale * w1.y);
        float2 a1 = __bfloat1622float2(hidden[offset + i1]), b1 = __bfloat1622float2(p1);
        v1[j] = __floats2bfloat162_rn(a1.x + b1.x, a1.y + b1.y);
        hidden[offset + i1] = v1[j];
        if constexpr (FUSE_FP8) sHidden[i1] = v1[j];
        float2 y1 = __bfloat1622float2(v1[j]);
        s1 += y1.x * y1.x + y1.y * y1.y;
    }
    if (tid < 256) {
        int i0 = tid + 3072;
        float2 f0 = __bfloat1622float2(v0[3]), w0 = __ldg(postWeight + i0);
        MusePair p0 = __floats2bfloat162_rn(f0.x * scale * w0.x, f0.y * scale * w0.y);
        float2 a0 = __bfloat1622float2(hidden[offset + i0]), b0 = __bfloat1622float2(p0);
        v0[3] = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y);
        hidden[offset + i0] = v0[3];
        if constexpr (FUSE_FP8) sHidden[i0] = v0[3];
        float2 y0 = __bfloat1622float2(v0[3]);
        s0 += y0.x * y0.x + y0.y * y0.y;
    }

    if (!nextWeight) return;
    scale = exactRmsScale(s0, s1, nextEps);

    if constexpr (FUSE_FP8) {
        const float *nw = reinterpret_cast<const float *>(nextWeight);
        const __nv_bfloat16 *sh = reinterpret_cast<const __nv_bfloat16 *>(sHidden);
        for (int g = warp; g < 52; g += 16) {
            int col = g * 128 + lane * 4;
            uint2 hp = *reinterpret_cast<const uint2 *>(sh + col);
            float4 wv = __ldg(reinterpret_cast<const float4 *>(nw + col));
            float2 h01 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.x));
            float2 h23 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.y));
            MusePair r01 = __floats2bfloat162_rn(h01.x * scale * wv.x, h01.y * scale * wv.y);
            MusePair r23 = __floats2bfloat162_rn(h23.x * scale * wv.z, h23.y * scale * wv.w);
            float2 f01 = __bfloat1622float2(r01), f23 = __bfloat1622float2(r23);
            float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
            m = __shfl_sync(0xffffffffu, m, 0);
            float qScale = fmaxf(m, 1.0e-10f) * (1.0f / 448.0f);
            if (lane == 0) outScales[size_t(g) * rows + row] = qScale;
            float inv = 1.0f / qScale;
            reinterpret_cast<uint32_t *>(outFp8 + size_t(row) * 6656 + g * 128)[lane] =
                MusePackFp8x4(f01.x * inv, f01.y * inv, f23.x * inv, f23.y * inv);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int i0 = tid + j * 1024;
            float2 f0 = __bfloat1622float2(v0[j]), w0 = __ldg(nextWeight + i0);
            normalized[offset + i0] = __floats2bfloat162_rn(f0.x * scale * w0.x, f0.y * scale * w0.y);
            int i1 = i0 + 512;
            float2 f1 = __bfloat1622float2(v1[j]), w1 = __ldg(nextWeight + i1);
            normalized[offset + i1] = __floats2bfloat162_rn(f1.x * scale * w1.x, f1.y * scale * w1.y);
        }
        if (tid < 256) {
            int i0 = tid + 3072;
            float2 f0 = __bfloat1622float2(v0[3]), w0 = __ldg(nextWeight + i0);
            normalized[offset + i0] = __floats2bfloat162_rn(f0.x * scale * w0.x, f0.y * scale * w0.y);
        }
    }
}

__global__ __launch_bounds__(256) void MusePostNormResidual256Fp8Kernel(
        const MusePair *__restrict__ projected, MusePair *__restrict__ hidden,
        const float2 *__restrict__ postWeight, const float2 *__restrict__ nextWeight,
        uint8_t *__restrict__ outFp8, float *__restrict__ outScales,
        int rows, float postEps, float nextEps) {
    constexpr int pairs = 6656 / 2;
    const int row = blockIdx.x;
    const size_t offset = size_t(row) * pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float warpSums[32];
    __shared__ float scaleShared;
    alignas(16) __shared__ MusePair sHidden[pairs];

    auto exactRmsScale = [&](float s[4], float eps) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int d = 16; d; d >>= 1) s[k] += __shfl_down_sync(0xffffffffu, s[k], d);
            if (lane == 0) warpSums[k * 8 + warp] = s[k];
        }
        __syncthreads();
        if (warp == 0) {
            float v = warpSums[lane];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) scaleShared = rsqrtf(__fdiv_rn(v, 6656.f) + eps);
        }
        __syncthreads();
        return scaleShared;
    };

    MusePair v[13];
    float s[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            MusePair p = projected[offset + k * 256 + tid + j * 1024];
            v[k * 3 + j] = p;
            float2 f = __bfloat1622float2(p);
            s[k] += f.x * f.x + f.y * f.y;
        }
    }
    v[12] = projected[offset + tid + 3072];
    { float2 f = __bfloat1622float2(v[12]); s[0] += f.x * f.x + f.y * f.y; }

    float scale = exactRmsScale(s, postEps);
    s[0] = s[1] = s[2] = s[3] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int i = k * 256 + tid + j * 1024;
            float2 f = __bfloat1622float2(v[k * 3 + j]), w = __ldg(postWeight + i);
            MusePair p = __floats2bfloat162_rn(f.x * scale * w.x, f.y * scale * w.y);
            float2 a = __bfloat1622float2(hidden[offset + i]), b = __bfloat1622float2(p);
            MusePair h = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            v[k * 3 + j] = h;
            hidden[offset + i] = h;
            sHidden[i] = h;
            float2 y = __bfloat1622float2(h);
            s[k] += y.x * y.x + y.y * y.y;
        }
    }
    {
        int i = tid + 3072;
        float2 f = __bfloat1622float2(v[12]), w = __ldg(postWeight + i);
        MusePair p = __floats2bfloat162_rn(f.x * scale * w.x, f.y * scale * w.y);
        float2 a = __bfloat1622float2(hidden[offset + i]), b = __bfloat1622float2(p);
        MusePair h = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        v[12] = h;
        hidden[offset + i] = h;
        sHidden[i] = h;
        float2 y = __bfloat1622float2(h);
        s[0] += y.x * y.x + y.y * y.y;
    }

    scale = exactRmsScale(s, nextEps);
    const float *nw = reinterpret_cast<const float *>(nextWeight);
    const __nv_bfloat16 *sh = reinterpret_cast<const __nv_bfloat16 *>(sHidden);
    for (int g = warp; g < 52; g += 8) {
        int col = g * 128 + lane * 4;
        uint2 hp = *reinterpret_cast<const uint2 *>(sh + col);
        float4 wv = __ldg(reinterpret_cast<const float4 *>(nw + col));
        float2 h01 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.x));
        float2 h23 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.y));
        MusePair r01 = __floats2bfloat162_rn(h01.x * scale * wv.x, h01.y * scale * wv.y);
        MusePair r23 = __floats2bfloat162_rn(h23.x * scale * wv.z, h23.y * scale * wv.w);
        float2 f01 = __bfloat1622float2(r01), f23 = __bfloat1622float2(r23);
        float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        m = __shfl_sync(0xffffffffu, m, 0);
        float qScale = fmaxf(m, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) outScales[size_t(g) * rows + row] = qScale;
        float inv = 1.0f / qScale;
        reinterpret_cast<uint32_t *>(outFp8 + size_t(row) * 6656 + g * 128)[lane] =
            MusePackFp8x4(f01.x * inv, f01.y * inv, f23.x * inv, f23.y * inv);
    }
}

__global__ __launch_bounds__(512) void MuseRMSNorm6656ToFp8Kernel(
        const MusePair *__restrict__ input, const float *__restrict__ weight,
        uint8_t *__restrict__ outFp8, float *__restrict__ outScales, int rows, float eps) {
    constexpr int pairs = 6656 / 2;
    const int row = blockIdx.x;
    const size_t offset = size_t(row) * pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float warpSums[32];
    __shared__ float scaleShared;
    alignas(16) __shared__ MusePair sIn[pairs];

    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i0 = tid + j * 1024;
        MusePair p0 = input[offset + i0];
        sIn[i0] = p0;
        float2 f0 = __bfloat1622float2(p0);
        s0 += f0.x * f0.x + f0.y * f0.y;
        int i1 = i0 + 512;
        MusePair p1 = input[offset + i1];
        sIn[i1] = p1;
        float2 f1 = __bfloat1622float2(p1);
        s1 += f1.x * f1.x + f1.y * f1.y;
    }
    if (tid < 256) {
        int i0 = tid + 3072;
        MusePair p0 = input[offset + i0];
        sIn[i0] = p0;
        float2 f0 = __bfloat1622float2(p0);
        s0 += f0.x * f0.x + f0.y * f0.y;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, d);
        s1 += __shfl_down_sync(0xffffffffu, s1, d);
    }
    if (lane == 0) {
        warpSums[warp] = s0;
        warpSums[warp + 16] = s1;
    }
    __syncthreads();
    if (warp == 0) {
        float v = warpSums[lane];
#pragma unroll
        for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) scaleShared = rsqrtf(__fdiv_rn(v, 6656.f) + eps);
    }
    __syncthreads();

    const float scale = scaleShared;
    const __nv_bfloat16 *sh = reinterpret_cast<const __nv_bfloat16 *>(sIn);
    for (int g = warp; g < 52; g += 16) {
        int col = g * 128 + lane * 4;
        uint2 hp = *reinterpret_cast<const uint2 *>(sh + col);
        float4 wv = __ldg(reinterpret_cast<const float4 *>(weight + col));
        float2 h01 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.x));
        float2 h23 = __bfloat1622float2(*reinterpret_cast<const MusePair *>(&hp.y));
        MusePair r01 = __floats2bfloat162_rn(h01.x * scale * wv.x, h01.y * scale * wv.y);
        MusePair r23 = __floats2bfloat162_rn(h23.x * scale * wv.z, h23.y * scale * wv.w);
        float2 f01 = __bfloat1622float2(r01), f23 = __bfloat1622float2(r23);
        float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        m = __shfl_sync(0xffffffffu, m, 0);
        float qScale = fmaxf(m, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) outScales[size_t(g) * rows + row] = qScale;
        float inv = 1.0f / qScale;
        reinterpret_cast<uint32_t *>(outFp8 + size_t(row) * 6656 + g * 128)[lane] =
            MusePackFp8x4(f01.x * inv, f01.y * inv, f23.x * inv, f23.y * inv);
    }
}

__global__ void MuseSigmoidMulToStridedKernel(
        __nv_bfloat16 *__restrict__ input, const __nv_bfloat16 *__restrict__ gate,
        int rows, int cols, int gateStride, int gateOffset) {
    const size_t total = size_t(rows) * cols;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = int(idx / cols);
    const int c = int(idx - size_t(r) * cols);
    const float g = __bfloat162float(gate[size_t(r) * gateStride + gateOffset + c]);
    const float p = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-g))));
    const float x = __bfloat162float(input[idx]);
    input[idx] = __float2bfloat16_rn(x * p);
}
}

void FastllmCudaMusePostNormResidual(const void *projected, void *hidden, const void *postWeight,
        const void *nextWeight, void *normalized, int rows, float postEps, float nextEps) {
    // For decode, issue independent loads before the two row reductions.
    // Both variants retain the same 1024-lane reduction and BF16 rounding.
    if (rows > 16 && rows <= 2048) {
        MusePostNormResidual512Kernel<false><<<rows, 512>>>((const MusePair *)projected, (MusePair *)hidden,
            (const float2 *)postWeight, (const float2 *)nextWeight, (MusePair *)normalized,
            nullptr, nullptr, rows, postEps, nextEps);
    } else {
        MusePostNormResidualKernel<<<rows, 1024>>>((const MusePair *)projected, (MusePair *)hidden,
            (const float2 *)postWeight, (const float2 *)nextWeight, (MusePair *)normalized, postEps, nextEps);
    }
}

void FastllmCudaMusePostNormResidualToFp8(const void *projected, void *hidden, const void *postWeight,
        const void *nextWeight, void *quantOut, float *scalesOut, int rows, float postEps, float nextEps) {
    if (rows > 16 && rows < 2048) {
        MusePostNormResidual256Fp8Kernel<<<rows, 256>>>((const MusePair *)projected, (MusePair *)hidden,
            (const float2 *)postWeight, (const float2 *)nextWeight,
            (uint8_t *)quantOut, scalesOut, rows, postEps, nextEps);
    } else {
        MusePostNormResidual512Kernel<true><<<rows, 512>>>((const MusePair *)projected, (MusePair *)hidden,
            (const float2 *)postWeight, (const float2 *)nextWeight, nullptr,
            (uint8_t *)quantOut, scalesOut, rows, postEps, nextEps);
    }
}

void FastllmCudaMuseRMSNorm6656ToFp8(const void *input, const void *weight,
        void *quantOut, float *scalesOut, int rows, float eps) {
    MuseRMSNorm6656ToFp8Kernel<<<rows, 512>>>((const MusePair *)input, (const float *)weight,
        (uint8_t *)quantOut, scalesOut, rows, eps);
}

void FastllmCudaMuseSigmoidMulToStrided(void *input, const void *gate,
        int rows, int cols, int gateStride, int gateOffset) {
    const size_t total = size_t(rows) * cols;
    if (total == 0) return;
    MuseSigmoidMulToStridedKernel<<<(total + 255) / 256, 256>>>(
        (__nv_bfloat16 *)input, (const __nv_bfloat16 *)gate, rows, cols, gateStride, gateOffset);
}

// A warp handles one head. Each half keeps its own 32 paired partials,
// reproducing the two-warp RMSNorm reduction before the BF16 RoPE boundary.
namespace {
// Muse 1.5 fractional_q4 was trained with group-32 affine fake quantization
// on global K (after normalization) and V. Keep the cache itself in BF16.
__device__ __forceinline__ MusePair MuseFractionalPair(MusePair x) {
    float2 p = __bfloat1622float2(x);
    float low = fminf(p.x, p.y), high = fmaxf(p.x, p.y);
#pragma unroll
    for (int i = 8; i; i >>= 1) {
        low = fminf(low, __shfl_xor_sync(0xffffffff, low, i));
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, i));
    }
    const float span = high > low ? high - low : fabsf(high);
    const float scale = __half2float(__float2half_rn(fmaxf(__fdiv_rn(span, 15.f), 0x1p-24f)));
    const float offset = __half2float(__float2half_rn(__fdiv_rn(low, scale)));
    auto restore = [&](float v) {
        float code = fminf(15.f, fmaxf(0.f, rintf(__fdiv_rn(v, scale) - offset)));
        return (code + offset) * scale;
    };
    return __floats2bfloat162_rn(restore(p.x), restore(p.y));
}

__global__ void MuseFractionalKVKernel(MusePair *k, MusePair *v, int heads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * 64) return;
    k[i] = MuseFractionalPair(k[i]);
    v[i] = MuseFractionalPair(v[i]);
}

template<bool Fractional>
__global__ void MusePrefillQkvKernel(const MusePair *packed, const float *positions,
        const float2 *qNorm, const float2 *kNorm, MusePair *q, MusePair *k, MusePair *v,
        int tokens, int heads, int kvHeads, int rotaryDim, float eps, float theta, float ropeScale,
        const FastllmMusePageMap pages, int packedPairStride, const int *physicalSlots,
        FastllmMuseDecodeSlots decode) {
    const int lane = threadIdx.x % 32;
    const int item = blockIdx.x * 4 + threadIdx.x / 32;
    const int stride = heads + 2 * kvHeads;
    const int token = item / stride, head = item % stride;
    if (token >= tokens) return;
    const int dstHead = head < heads ? head : (head - heads) % kvHeads;
    size_t dst = (size_t(dstHead) * tokens + token) * 64 + lane;
    if (head >= heads && physicalSlots) {
        // Speculative verification changes the write locations on every replay.
        int slot = physicalSlots[token];
        if (decode.offsets) {
            const int pos = decode.offsets[token];
            if (slot < 0 || slot >= decode.pages || pos < 0 || pos >= decode.pageLen) return;
            slot = slot * decode.pageLen + pos;
        }
        dst = (size_t(slot) * kvHeads + dstHead) * 64 + lane;
    } else if (head >= heads && pages.count) {
        // The search is warp-uniform and only runs for KV heads.
        int lo = 0, hi = pages.count - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (token < pages.spans[mid].end) hi = mid;
            else lo = mid + 1;
        }
        const int base = head < heads + kvHeads ? pages.spans[lo].keyBase : pages.spans[lo].valueBase;
        dst = (size_t(base + token) * kvHeads + dstHead) * 64 + lane;
    }
    const MusePair *src = packed + size_t(token) * packedPairStride + head * 64 + lane;
    if (head >= heads + kvHeads) {
        v[dst] = Fractional ? MuseFractionalPair(src[0]) : src[0];
        v[dst + 32] = Fractional ? MuseFractionalPair(src[32]) : src[32];
        return;
    }
    const float2 *weight = head < heads ? qNorm : kNorm;
    float2 a = __bfloat1622float2(src[0]), b = __bfloat1622float2(src[32]);
    float l = a.x * a.x + a.y * a.y;
    float h = b.x * b.x + b.y * b.y;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        l += __shfl_down_sync(0xffffffff, l, d);
        h += __shfl_down_sync(0xffffffff, h, d);
    }
    const float scale = rsqrtf(__shfl_sync(0xffffffff, l + h, 0) / 128.f + eps);
    const float2 wl = weight[lane], wh = weight[lane + 32];
    MusePair left = __floats2bfloat162_rn(a.x * scale * wl.x, a.y * scale * wl.y);
    MusePair right = __floats2bfloat162_rn(b.x * scale * wh.x, b.y * scale * wh.y);
    if (rotaryDim) {
        float pos = float(int(positions[token])) / ropeScale;
        const float x = pos / powf(theta, float(2 * lane) / 64);
        const float y = pos / powf(theta, float(2 * lane + 1) / 64);
        // Match the standalone RoPE kernel's FMA order. Without the explicit
        // product the compiler can instead fuse b*cos, changing BF16 roundoff.
        auto rotate = [](__nv_bfloat16 &lo, __nv_bfloat16 &hi, float angle) {
            const float a = float(lo), b = float(hi), c = cosf(angle), s = sinf(angle);
            lo = __float2bfloat16_rn(a * c - b * s);
            hi = __float2bfloat16_rn(__fmaf_rn(a, s, __fmul_rn(b, c)));
        };
        rotate(left.x, right.x, x);
        rotate(left.y, right.y, y);
    }
    if (Fractional && head >= heads) {
        left = MuseFractionalPair(left);
        right = MuseFractionalPair(right);
    }
    MusePair *out = head < heads ? q : k;
    out[dst] = left;
    out[dst + 32] = right;
}
}

void FastllmCudaMuseFractionalKV(void *key, void *value, int heads) {
    MuseFractionalKVKernel<<<(heads + 3) / 4, 256>>>((MusePair *)key, (MusePair *)value, heads);
}

void FastllmCudaMusePrefillQkv(const void *packed, const void *positions, const void *qNorm, const void *kNorm,
        void *q, void *k, void *v, int tokens, int heads, int kvHeads, int rotaryDim,
        float eps, float theta, float ropeScale, const FastllmMusePageMap *pages, int packedStride, const int *physicalSlots,
        bool fractionalKV, FastllmMuseDecodeSlots decode) {
    int items = tokens * (heads + 2 * kvHeads);
    int packedPairStride = (packedStride > 0 ? packedStride : (heads + 2 * kvHeads) * 128) / 2;
    auto kernel = fractionalKV ? MusePrefillQkvKernel<true> : MusePrefillQkvKernel<false>;
    kernel<<<(items + 3) / 4, 128>>>((const MusePair *)packed, (const float *)positions,
        (const float2 *)qNorm, (const float2 *)kNorm, (MusePair *)q, (MusePair *)k, (MusePair *)v,
        tokens, heads, kvHeads, rotaryDim, eps, theta, ropeScale, pages ? *pages : FastllmMusePageMap{},
        packedPairStride, physicalSlots, decode);
}

namespace {
__device__ __forceinline__ uint4 MuseAttnLdCsU4(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4 *>(p);
#endif
}

__device__ __forceinline__ void MuseAttnMmaBf16F32(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t MuseAttnPackBf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

template<bool FUSE_FP8_QUANT, int numSplits>
__global__ __launch_bounds__(128, 2)
void MusePagedDecodeAttnTreeKernel(
        const __nv_bfloat16 *__restrict__ normalizedQ, int qTokens,
        const int32_t *__restrict__ qSizes, int requests,
        const __nv_bfloat16 *__restrict__ qkv,
        const __nv_bfloat16 *__restrict__ pagedK,
        const __nv_bfloat16 *__restrict__ pagedV,
        const int32_t *__restrict__ pageSizes,
        const int32_t *__restrict__ pageIndexs,
        const int32_t *__restrict__ lastPageLens,
        __nv_bfloat16 *__restrict__ outBf16,
        uint8_t *__restrict__ outFp8,
        float *__restrict__ outScales,
        float *__restrict__ partialO,
        float2 *__restrict__ partialML,
        int *__restrict__ doneCnt,
        int batch, int kvHeads, int qkvStride, int gateOffset,
        int windowLeft, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int pairIdx = blockIdx.x;
    const int splitIdx = blockIdx.y;
    const int b = pairIdx / kvHeads;
    const int kvh = pairIdx % kvHeads;
    const int qHeadBase = kvh * 16;
    const int qHeads = kvHeads * 16;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Tentative K/V rows for the whole draft have already been appended.
    // Hide later queries from this row before clipping to the sliding window.
    int request = b, future = 0;
    if (qSizes) {
        int lo = 0, hi = requests - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (b < qSizes[mid + 1]) hi = mid;
            else lo = mid + 1;
        }
        request = lo;
        future = qSizes[request + 1] - b - 1;
    }
    const int pageStart = pageSizes[request];
    const int numPages = pageSizes[request + 1] - pageStart;
    const int lastLen = lastPageLens[request];
    const int kvLen = numPages > 0 ? (numPages - 1) * 128 + lastLen - future : 0;
    const int kvStart = (windowLeft >= 0) ? max(0, kvLen - 1 - windowLeft) : 0;
    const int totalValid = max(0, kvLen - kvStart);

    const int totalTiles = (totalValid + 15) >> 4;
    const int tileStart = (totalTiles * splitIdx) / numSplits;
    const int tileEnd = (totalTiles * (splitIdx + 1)) / numSplits;

    __shared__ union {
        __nv_bfloat16 vTile[4][16][136];
        struct {
            float o[2][16][128];
            float m[4][16];
            float l[4][16];
        } red;
    } smem;

    const float scaleLog2 = scale * 1.4426950408889634f;
    const size_t pageElemStride = size_t(128) * kvHeads * 128;
    const size_t tokElemStride = size_t(kvHeads) * 128;
    const size_t kvhOff = size_t(kvh) * 128;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float oAcc[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) oAcc[d][0] = oAcc[d][1] = oAcc[d][2] = oAcc[d][3] = 0.0f;

    if (tileStart + warp < tileEnd) {
        // Q is [batch, heads, tokens, 128]. The packed projection may
        // still hold the unnormalized Q when the KV path is out of place.
        const int row = qTokens == 1 ? b * qHeads : b;
        const auto *qRow0 = normalizedQ + (row + (qHeadBase + g) * qTokens) * 128;
        const auto *qRow1 = qRow0 + 8 * qTokens * 128;
        uint32_t qReg[8][4];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kOff = kh * 64 + t * 16;
            uint4 q0a = *reinterpret_cast<const uint4 *>(qRow0 + kOff);
            uint4 q0b = *reinterpret_cast<const uint4 *>(qRow0 + kOff + 8);
            uint4 q1a = *reinterpret_cast<const uint4 *>(qRow1 + kOff);
            uint4 q1b = *reinterpret_cast<const uint4 *>(qRow1 + kOff + 8);
            int idx = kh * 4;
            qReg[idx + 0][0] = q0a.x; qReg[idx + 0][1] = q1a.x; qReg[idx + 0][2] = q0a.y; qReg[idx + 0][3] = q1a.y;
            qReg[idx + 1][0] = q0a.z; qReg[idx + 1][1] = q1a.z; qReg[idx + 1][2] = q0a.w; qReg[idx + 1][3] = q1a.w;
            qReg[idx + 2][0] = q0b.x; qReg[idx + 2][1] = q1b.x; qReg[idx + 2][2] = q0b.y; qReg[idx + 2][3] = q1b.y;
            qReg[idx + 3][0] = q0b.z; qReg[idx + 3][1] = q1b.z; qReg[idx + 3][2] = q0b.w; qReg[idx + 3][3] = q1b.w;
        }
        auto getKvOffset = [&](int tok) -> size_t {
            int pIdx = pageIndexs[pageStart + (tok >> 7)];
            int pOff = tok & 127;
            return size_t(pIdx) * pageElemStride + size_t(pOff) * tokElemStride + kvhOff;
        };
        const int vRow = lane & 15;
        for (int tile = tileStart + warp; tile < tileEnd; tile += 4) {
            const int baseTok = kvStart + tile * 16;
            float sA[4] = {}, sB[4] = {};
            int tokA = baseTok + g, tokB = baseTok + 8 + g;
            size_t offA = (tokA < kvLen) ? getKvOffset(tokA) : 0;
            size_t offB = (tokB < kvLen) ? getKvOffset(tokB) : 0;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int kOff = kh * 64 + t * 16;
                uint4 k0a = (tokA < kvLen) ? MuseAttnLdCsU4(pagedK + offA + kOff) : make_uint4(0,0,0,0);
                uint4 k0b = (tokA < kvLen) ? MuseAttnLdCsU4(pagedK + offA + kOff + 8) : make_uint4(0,0,0,0);
                int idx = kh * 4;
                MuseAttnMmaBf16F32(sA, qReg[idx + 0], k0a.x, k0a.y);
                MuseAttnMmaBf16F32(sA, qReg[idx + 1], k0a.z, k0a.w);
                MuseAttnMmaBf16F32(sA, qReg[idx + 2], k0b.x, k0b.y);
                MuseAttnMmaBf16F32(sA, qReg[idx + 3], k0b.z, k0b.w);
                uint4 k1a = (tokB < kvLen) ? MuseAttnLdCsU4(pagedK + offB + kOff) : make_uint4(0,0,0,0);
                uint4 k1b = (tokB < kvLen) ? MuseAttnLdCsU4(pagedK + offB + kOff + 8) : make_uint4(0,0,0,0);
                MuseAttnMmaBf16F32(sB, qReg[idx + 0], k1a.x, k1a.y);
                MuseAttnMmaBf16F32(sB, qReg[idx + 1], k1a.z, k1a.w);
                MuseAttnMmaBf16F32(sB, qReg[idx + 2], k1b.x, k1b.y);
                MuseAttnMmaBf16F32(sB, qReg[idx + 3], k1b.z, k1b.w);
            }
            if (baseTok + 2 * t >= kvLen)     { sA[0] = -INFINITY; sA[2] = -INFINITY; }
            if (baseTok + 2 * t + 1 >= kvLen) { sA[1] = -INFINITY; sA[3] = -INFINITY; }
            if (baseTok + 8 + 2 * t >= kvLen)     { sB[0] = -INFINITY; sB[2] = -INFINITY; }
            if (baseTok + 8 + 2 * t + 1 >= kvLen) { sB[1] = -INFINITY; sB[3] = -INFINITY; }
            float rMax0 = fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sB[0], sB[1]));
            float rMax1 = fmaxf(fmaxf(sA[2], sA[3]), fmaxf(sB[2], sB[3]));
            rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 1));
            rMax0 = fmaxf(rMax0, __shfl_xor_sync(0xffffffffu, rMax0, 2));
            rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 1));
            rMax1 = fmaxf(rMax1, __shfl_xor_sync(0xffffffffu, rMax1, 2));
            float newM0 = fmaxf(m0, rMax0 * scaleLog2);
            float newM1 = fmaxf(m1, rMax1 * scaleLog2);
            float alpha0 = isinf(m0) ? 0.0f : exp2f(m0 - newM0);
            float alpha1 = isinf(m1) ? 0.0f : exp2f(m1 - newM1);
            float pA0 = isinf(sA[0]) ? 0.0f : exp2f(sA[0] * scaleLog2 - newM0);
            float pA1 = isinf(sA[1]) ? 0.0f : exp2f(sA[1] * scaleLog2 - newM0);
            float pB0 = isinf(sB[0]) ? 0.0f : exp2f(sB[0] * scaleLog2 - newM0);
            float pB1 = isinf(sB[1]) ? 0.0f : exp2f(sB[1] * scaleLog2 - newM0);
            float pA2 = isinf(sA[2]) ? 0.0f : exp2f(sA[2] * scaleLog2 - newM1);
            float pA3 = isinf(sA[3]) ? 0.0f : exp2f(sA[3] * scaleLog2 - newM1);
            float pB2 = isinf(sB[2]) ? 0.0f : exp2f(sB[2] * scaleLog2 - newM1);
            float pB3 = isinf(sB[3]) ? 0.0f : exp2f(sB[3] * scaleLog2 - newM1);
            float rowL0 = (pA0 + pA1) + (pB0 + pB1);
            float rowL1 = (pA2 + pA3) + (pB2 + pB3);
            rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 1); rowL0 += __shfl_xor_sync(0xffffffffu, rowL0, 2);
            rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 1); rowL1 += __shfl_xor_sync(0xffffffffu, rowL1, 2);
            l0 = l0 * alpha0 + rowL0; l1 = l1 * alpha1 + rowL1;
            m0 = newM0; m1 = newM1;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                oAcc[d][0] *= alpha0; oAcc[d][1] *= alpha0;
                oAcc[d][2] *= alpha1; oAcc[d][3] *= alpha1;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int col = t * 32 + c * 8;
                *reinterpret_cast<uint4 *>(&smem.vTile[warp][g][col])     = (tokA < kvLen) ? MuseAttnLdCsU4(pagedV + offA + col) : make_uint4(0,0,0,0);
                *reinterpret_cast<uint4 *>(&smem.vTile[warp][g + 8][col]) = (tokB < kvLen) ? MuseAttnLdCsU4(pagedV + offB + col) : make_uint4(0,0,0,0);
            }
            __syncwarp();
            uint32_t pFrag[4] = {
                MuseAttnPackBf16x2(pA0, pA1), MuseAttnPackBf16x2(pA2, pA3),
                MuseAttnPackBf16x2(pB0, pB1), MuseAttnPackBf16x2(pB2, pB3)
            };
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                uint32_t sAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.vTile[warp][vRow][d * 8]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(sAddr));
                MuseAttnMmaBf16F32(oAcc[d], pFrag, b0, b1);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (t == 0) {
        smem.red.m[warp][g] = m0; smem.red.m[warp][g + 8] = m1;
        smem.red.l[warp][g] = l0; smem.red.l[warp][g + 8] = l1;
    }
    if (warp >= 2) {
        int slot = warp - 2;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * t;
            smem.red.o[slot][g][col]     = oAcc[d][0]; smem.red.o[slot][g][col + 1]     = oAcc[d][1];
            smem.red.o[slot][g + 8][col] = oAcc[d][2]; smem.red.o[slot][g + 8][col + 1] = oAcc[d][3];
        }
    }
    __syncthreads();
    if (warp < 2) {
        int partner = warp + 2;
        float mp0 = smem.red.m[partner][g], mp1 = smem.red.m[partner][g + 8];
        float lp0 = smem.red.l[partner][g], lp1 = smem.red.l[partner][g + 8];
        float nm0 = fmaxf(m0, mp0), nm1 = fmaxf(m1, mp1);
        float a0 = isinf(m0) ? 0.f : exp2f(m0 - nm0), b0 = isinf(mp0) ? 0.f : exp2f(mp0 - nm0);
        float a1 = isinf(m1) ? 0.f : exp2f(m1 - nm1), b1 = isinf(mp1) ? 0.f : exp2f(mp1 - nm1);
        m0 = nm0; l0 = l0 * a0 + lp0 * b0;
        m1 = nm1; l1 = l1 * a1 + lp1 * b1;
        if (t == 0) {
            smem.red.m[warp][g] = m0; smem.red.m[warp][g + 8] = m1;
            smem.red.l[warp][g] = l0; smem.red.l[warp][g + 8] = l1;
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + 2 * t;
            smem.red.o[warp][g][col]         = oAcc[d][0] * a0 + smem.red.o[warp][g][col] * b0;
            smem.red.o[warp][g][col + 1]     = oAcc[d][1] * a0 + smem.red.o[warp][g][col + 1] * b0;
            smem.red.o[warp][g + 8][col]     = oAcc[d][2] * a1 + smem.red.o[warp][g + 8][col] * b1;
            smem.red.o[warp][g + 8][col + 1] = oAcc[d][3] * a1 + smem.red.o[warp][g + 8][col + 1] * b1;
        }
    }
    __syncthreads();

    const size_t pairSplitBase = size_t(pairIdx) * numSplits + splitIdx;
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        float mw0 = smem.red.m[0][h], mw1 = smem.red.m[1][h];
        float mMax = fmaxf(mw0, mw1);
        float e0 = isinf(mw0) ? 0.f : exp2f(mw0 - mMax);
        float e1 = isinf(mw1) ? 0.f : exp2f(mw1 - mMax);
        float lSum = smem.red.l[0][h] * e0 + smem.red.l[1][h] * e1;
        float4 v0 = *reinterpret_cast<const float4 *>(&smem.red.o[0][h][lane * 4]);
        float4 v1 = *reinterpret_cast<const float4 *>(&smem.red.o[1][h][lane * 4]);
        float4 ov = {v0.x * e0 + v1.x * e1, v0.y * e0 + v1.y * e1, v0.z * e0 + v1.z * e1, v0.w * e0 + v1.w * e1};

        if (lane == 0) partialML[pairSplitBase * 16 + h] = {mMax, lSum};
        *reinterpret_cast<float4 *>(partialO + (pairSplitBase * 16 + h) * 128 + lane * 4) = ov;
    }

    __threadfence();
    __syncthreads();
    __shared__ bool isLast;
    if (threadIdx.x == 0) {
        int prev = atomicAdd(&doneCnt[pairIdx], 1);
        isLast = (prev == numSplits - 1);
        if (isLast) doneCnt[pairIdx] = 0;
    }
    __syncthreads();
    if (!isLast) return;

    // Each warp pulls the statistics of four heads at once. Broadcast
    // the split weights in order to retain the original FP32 accumulation.
    const size_t pairBase = size_t(pairIdx) * numSplits;
    const int sh = lane % numSplits;
    const int head = warp * 4 + ((lane / numSplits) & 3);
    const float2 stat = partialML[(pairBase + sh) * 16 + head];
    float peak = stat.x;
#pragma unroll
    for (int d = numSplits / 2; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float partWeight = (isinf(stat.x) || stat.y == 0.f) ? 0.f : exp2f(stat.x - peak);
#pragma unroll 4
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        float lTot = 0.0f;
        float4 oTot = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < numSplits; ++s) {
            float w = __shfl_sync(0xffffffffu, partWeight, hi * numSplits + s);
            float l = __shfl_sync(0xffffffffu, stat.y, hi * numSplits + s);
            lTot += l * w;
            float4 os = *reinterpret_cast<const float4 *>(partialO + ((pairBase + s) * 16 + h) * 128 + lane * 4);
            oTot.x = fmaf(os.x, w, oTot.x); oTot.y = fmaf(os.y, w, oTot.y);
            oTot.z = fmaf(os.z, w, oTot.z); oTot.w = fmaf(os.w, w, oTot.w);
        }
        float invL = (lTot > 0.f) ? (1.f / lTot) : 0.f;
        const __nv_bfloat16 *gPtr = qkv + size_t(b) * qkvStride + gateOffset + size_t(qHeadBase + h) * 128 + lane * 4;
        uint2 gRaw = *reinterpret_cast<const uint2 *>(gPtr);
        float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.x));
        float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gRaw.y));
        float oArr[4] = {oTot.x * invL, oTot.y * invL, oTot.z * invL, oTot.w * invL};
        float gArr[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
        float vals[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float ob = __bfloat162float(__float2bfloat16_rn(oArr[i]));
            float gp = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-gArr[i]))));
            vals[i] = __bfloat162float(__float2bfloat16_rn(ob * gp));
        }
        if constexpr (FUSE_FP8_QUANT) {
            float mx = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
            mx = __shfl_sync(0xffffffffu, mx, 0);
            float qScale = fmaxf(mx, 1.0e-10f) * (1.0f / 448.0f);
            if (lane == 0) outScales[size_t(qHeadBase + h) * batch + b] = qScale;
            float invS = 1.0f / qScale;
            reinterpret_cast<uint32_t *>(outFp8 + size_t(b) * qHeads * 128 + size_t(qHeadBase + h) * 128)[lane] =
                MusePackFp8x4(vals[0] * invS, vals[1] * invS, vals[2] * invS, vals[3] * invS);
        } else {
            uint2 packed;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(vals[0], vals[1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(vals[2], vals[3]);
            packed.x = *reinterpret_cast<const uint32_t *>(&p0);
            packed.y = *reinterpret_cast<const uint32_t *>(&p1);
            *reinterpret_cast<uint2 *>(outBf16 + size_t(b) * qHeads * 128 + size_t(qHeadBase + h) * 128 + lane * 4) = packed;
        }
    }
#else
    (void)qSizes; (void)requests; (void)normalizedQ; (void)qTokens; (void)qkv; (void)pagedK; (void)pagedV; (void)pageSizes; (void)pageIndexs; (void)lastPageLens;
    (void)outBf16; (void)outFp8; (void)outScales; (void)partialO; (void)partialML; (void)doneCnt;
    (void)batch; (void)kvHeads; (void)qkvStride; (void)gateOffset; (void)windowLeft; (void)scale; (void)numSplits;
#endif
}

} // namespace

bool FastllmCudaMusePagedAttentionGated(
        fastllm::Data &workspace,
        const void *normalizedQ, int qTokens, const int32_t *qSizes, int requests,
        const void *qkv, const void *pagedK, const void *pagedV,
        const int32_t *pageSizes, const int32_t *pageIndexs, const int32_t *lastPageLens,
        void *outBf16, void *outFp8, float *outScales,
        int batch, int kvHeads, int qkvStride, int gateOffset,
        int pageLen, int windowLeft, float scale, bool fuseFp8Quant) {
    if (!normalizedQ || (reinterpret_cast<uintptr_t>(normalizedQ) & 15) ||
        (qTokens != 1 && qTokens != batch) || requests <= 0 || requests > batch ||
        (!qSizes && requests != batch)) return false;
    if (!qkv || !pagedK || !pagedV || !pageSizes || !pageIndexs || !lastPageLens) return false;
    if (fuseFp8Quant ? (!outFp8 || !outScales) : !outBf16) return false;
    if (batch <= 0 || batch > 32 || kvHeads <= 0 || pageLen != 128) return false;
    if ((qkvStride & 7) != 0 || (gateOffset & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(pagedK) |
         reinterpret_cast<uintptr_t>(pagedV)) & 15) return false;
    const int pairs = batch * kvHeads;
    // Match ordinary decode for the same active requests. Counting the
    // uncommitted draft rows here would change the reduction order with k.
    const int streams = requests * kvHeads;
    const int numSplits = (streams <= 8) ? 8 : (streams <= 32 ? 4 : 2);
    const size_t heads = size_t(pairs) * numSplits * 16;
    int *done;
    if (!fastllm::PrepareSplitWorkspace(workspace, heads * (128 * sizeof(float) + sizeof(float2)), pairs, done))
        return false;
    auto *partialO = static_cast<float *>(workspace.cudaData);
    auto *partialML = reinterpret_cast<float2 *>(partialO + heads * 128);
    // Specialize the small split reduction. A warp can prefetch all K/V
    // contributions without serializing the per-split address calculation.
    auto launch = [&](auto count) {
        constexpr int splits = decltype(count)::value;
        auto kernel = fuseFp8Quant ? MusePagedDecodeAttnTreeKernel<true, splits>
                                  : MusePagedDecodeAttnTreeKernel<false, splits>;
        kernel<<<dim3(pairs, splits), 128>>>(
            static_cast<const __nv_bfloat16 *>(normalizedQ), qTokens, qSizes, requests,
            static_cast<const __nv_bfloat16 *>(qkv),
            static_cast<const __nv_bfloat16 *>(pagedK),
            static_cast<const __nv_bfloat16 *>(pagedV),
            pageSizes, pageIndexs, lastPageLens,
            static_cast<__nv_bfloat16 *>(outBf16), static_cast<uint8_t *>(outFp8), outScales,
            partialO, partialML, done,
            batch, kvHeads, qkvStride, gateOffset, windowLeft, scale);
    };
    if (numSplits == 8) launch(std::integral_constant<int, 8>{});
    else if (numSplits == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 2>{});
    return cudaGetLastError() == cudaSuccess;
}
