#pragma once

#include "kernels.cuh"
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace fastllm::mistral5 {

__device__ inline BF clampRelu2(float x) {
    float y = 16.f * tanhf(fmaxf(0.f, rounded(x)) * (1.f / 16.f));
    return BF(y * y);
}

// The packed expert format is E2M1 (even column in the low nibble), with a
// separate E8M0 scale per 32 columns. Convert to an exact multiple of 0.5.
__device__ inline float e2m1(unsigned x) {
    int v = x & 7;
    int twice = v < 4 ? v : (2 + (v & 1)) << ((v >> 1) - 1);
    return (x & 8) ? -.5f * twice : .5f * twice;
}

// Reuse unpacked weights across token rows while preserving the exact
// single-token FMA chain, per-eight scaling and final warp reduction.
template<int Dim, int Rows>
__device__ inline void expertRows(const unsigned char *weight, const unsigned char *scale,
                                  const BF *const (&input)[Rows], int row, float (&sum)[Rows]) {
    int lane = threadIdx.x & 31;
    #pragma unroll 2
    for (int i = lane * 8; i < Dim; i += 256) {
        unsigned packed = *reinterpret_cast<const unsigned *>(weight + (row * Dim + i) / 2);
        float factor = __uint_as_float(unsigned(scale[(row * Dim + i) / 32]) << 23);
        Vec8 x[Rows];
        float part[Rows] = {};
        #pragma unroll
        for (int t = 0; t < Rows; ++t) x[t] = *reinterpret_cast<const Vec8 *>(input[t] + i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
#if CUDART_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            __half2 pair = __nv_cvt_fp4x2_to_halfraw2(packed >> (8 * j), __NV_E2M1);
            float2 v = __half22float2(pair);
#else
            float2 v = make_float2(e2m1(packed >> (8 * j)), e2m1(packed >> (8 * j + 4)));
#endif
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                part[t] = fmaf(float(x[t].a[j * 2]), v.x, part[t]);
                part[t] = fmaf(float(x[t].a[j * 2 + 1]), v.y, part[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < Rows; ++t) sum[t] = fmaf(part[t], factor, sum[t]);
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) sum[t] = warpSum(sum[t]);
}

template<int Dim>
__device__ inline float expertDot(const unsigned char *weight, const unsigned char *scale,
                                  const BF *input, int row) {
    const BF *inputs[] = {input};
    float sum[1] = {};
    expertRows<Dim>(weight, scale, inputs, row, sum);
    return sum[0];
}

// Route from the original shortcut concurrently with the final mixer projection.
// The top-10 rows directly address the packed experts; no token sort or padding.
template<int Dim>
__global__ void OutputAndExperts(Work batch, Layer l) {
    const Work w = batch.row(blockIdx.z);
    int row = rowId();
    if (row < Hidden) {
        float x = dot<Dim>(l.output + row * Dim, w.mix);
        if (!(threadIdx.x & 31)) w.update[row] = BF(x);
    } else {
        row -= Hidden;
        int e = w.routes[row / ExpertDim];
        const auto &rec = l.expert(e);
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent, row % ExpertDim);
        if (!(threadIdx.x & 31)) w.expertUp[row] = clampRelu2(x);
    }
}

template<int Dim>
__global__ void SharedAndDown(Work batch, Layer l) {
    const Work w = batch.row(blockIdx.z);
    int row = rowId();
    if (row < Dim) {
        float x = dot<Hidden>(l.up + row * Hidden, w.input);
        if (!(threadIdx.x & 31)) w.sharedUp[row] = clampRelu2(x);
    } else {
        row -= Dim;
        int k = row / Latent;
        const auto &rec = l.expert(w.routes[k]);
        float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + k * ExpertDim, row % Latent);
        if (!(threadIdx.x & 31)) w.expertDown[row] = BF(x);
    }
}

template<bool Activate = false>
__global__ void PrepareDown(Work batch, const BF *norm) {
    const Work w = batch.row(blockIdx.z);
    if (blockIdx.x || !norm) {
        int i = (blockIdx.x - int(norm != nullptr)) * blockDim.x + threadIdx.x;
        float x = float(w.sharedUp[i]);
        if constexpr (Activate) x = float(clampRelu2(x));
        w.sharedUp[i] = activation8(x);
        return;
    }
    float value[3], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = threadIdx.x + 256 * j;
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < Selected; ++k) sum += w.weights[k] * float(w.expertDown[k * Latent + i]);
        value[j] = rounded(sum);
        ss += value[j] * value[j];
    }
    float inv = rsqrtf(blockSum(ss) / Latent + Eps);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = threadIdx.x + 256 * j;
        w.latent[i] = BF(value[j] * inv * float(norm[i]));
    }
}

template<int Dim>
__global__ void FinishFFN(Work batch, Layer l) {
    const Work w = batch.row(blockIdx.z);
    int r = rowId();
    if (r < Hidden) {
        float x = dot<Dim>(l.down + r * Dim, w.sharedUp);
        if (!(threadIdx.x & 31)) w.update[r] = BF(x);
    } else {
        r -= Hidden;
        float x = dot<Latent>(l.raise + r * Latent, w.latent);
        if (!(threadIdx.x & 31)) w.extra[r] = BF(x);
    }
}

} // namespace fastllm::mistral5
