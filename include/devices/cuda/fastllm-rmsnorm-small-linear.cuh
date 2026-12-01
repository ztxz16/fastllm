#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace fastllm {
namespace rmssmall {
// RMSNorm followed by a small dense projection. Normalized values are also
// published for consumers such as a second, larger projection. No model layout
// or gating convention is embedded in this kernel.
template <class T, int D, int B = 256, int R = 2>
__global__ __launch_bounds__(B) void Kernel(const T *input, const float *norm, const T *weight,
                                            const float *bias, T *normalized, T *output, int N, float eps) {
    constexpr int P = D / (B * 2), W = B / 32;
    static_assert(__is_same(T, half) || __is_same(T, __nv_bfloat16));
    static_assert(B >= 32 && B <= 1024 && B % 32 == 0);
    static_assert(D > 0 && D % (B * 2) == 0 && R > 0 && R <= B);
    int tid = threadIdx.x, lane = tid % 32, row = blockIdx.x * R;
    input += size_t(blockIdx.y) * D;
    normalized += size_t(blockIdx.y) * D;
    output += size_t(blockIdx.y) * N;
    float2 x[P], g[P], w[R][P];
    float sq = 0, dot[R] = {};
#pragma unroll
    for (int j = 0; j < P; ++j) {
        int pair = tid + j * B;
        uint32_t bits = reinterpret_cast<const uint32_t *>(input)[pair];
        if constexpr (__is_same(T, half))
            x[j] = __half22float2(*reinterpret_cast<half2 *>(&bits));
        else
            x[j] = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&bits));
        g[j] = reinterpret_cast<const float2 *>(norm)[pair];
        sq = fmaf(x[j].x, x[j].x, sq);
        sq = fmaf(x[j].y, x[j].y, sq);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t wb =
                row + r < N ? reinterpret_cast<const uint32_t *>(weight + size_t(row + r) * D)[pair] : 0;
            if constexpr (__is_same(T, half))
                w[r][j] = __half22float2(*reinterpret_cast<half2 *>(&wb));
            else
                w[r][j] = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&wb));
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sq += __shfl_down_sync(0xffffffff, sq, d);
    __shared__ float partial[R + 1][W];
    if (lane == 0)
        partial[0][tid / 32] = sq;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int i = 0; i < W; ++i)
        total += partial[0][i];
    float inv = rsqrtf(total / D + eps);
#pragma unroll
    for (int j = 0; j < P; ++j) {
        int pair = tid + j * B;
        T a = T((x[j].x * inv) * g[j].x), b = T((x[j].y * inv) * g[j].y);
        if (pair % gridDim.x == blockIdx.x) {
            normalized[pair * 2] = a;
            normalized[pair * 2 + 1] = b;
        }
        {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                dot[r] = fmaf(float(a), w[r][j].x, dot[r]);
                dot[r] = fmaf(float(b), w[r][j].y, dot[r]);
            }
        }
    }
    {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int d = 16; d; d >>= 1)
                dot[r] += __shfl_down_sync(0xffffffff, dot[r], d);
            if (lane == 0)
                partial[r + 1][tid / 32] = dot[r];
        }
        __syncthreads();
    }
    if (tid < R && row + tid < N) {
        float v = 0;
#pragma unroll
        for (int i = 0; i < W; ++i)
            v += partial[tid + 1][i];
        output[row + tid] = T(v + (bias ? bias[row + tid] : 0.f));
    }
}
// A CTA reuses four output vectors across two input rows. Keep the original
// inputs in registers until the RMS is known, then round each normalized
// activation to FP16 before using it for either output.
template<int Width>
__global__ __launch_bounds__(256) void BatchedRows(const half *input, const float *norm, const half *weights,
        const float *bias, half *normalized, half *output, int channels, int rows, float eps) {
    constexpr int threads = 256, warps = threads / 32, tokens = 2, outputs = 4;
    constexpr int values = sizeof(uint4) / sizeof(half), packs = Width / values;
    constexpr int stripes = (packs + threads - 1) / threads;
    static_assert(Width % values == 0);
    const int tid = threadIdx.x, lane = tid % 32;
    const int firstRow = blockIdx.y * tokens, firstChannel = blockIdx.x * outputs;
    __shared__ float partial[tokens][warps * outputs];
    uint4 cached[stripes][tokens];
    float square[tokens]{};
    #pragma unroll
    for (int stripe = 0; stripe < stripes; ++stripe) {
        int index = tid + stripe * threads;
        #pragma unroll
        for (int t = 0; t < tokens; ++t) {
            uint4 v{};
            if (index < packs && firstRow + t < rows)
                v = reinterpret_cast<const uint4 *>(input + size_t(firstRow + t) * Width)[index];
            cached[stripe][t] = v;
            #pragma unroll
            for (int pair = 0; pair < values / 2; ++pair) {
                float2 x = __half22float2(reinterpret_cast<const half2 *>(&v)[pair]);
                square[t] += x.x * x.x + x.y * x.y;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < tokens; ++t) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) square[t] += __shfl_down_sync(0xffffffff, square[t], d);
        if (!lane) partial[t][tid / 32] = square[t];
    }
    __syncthreads();
    float scale[tokens];
    #pragma unroll
    for (int t = 0; t < tokens; ++t) {
        float total = lane < warps ? partial[t][lane] : 0.f;
        #pragma unroll
        for (int d = 16; d; d >>= 1) total += __shfl_down_sync(0xffffffff, total, d);
        scale[t] = rsqrtf(__shfl_sync(0xffffffff, total, 0) / float(Width) + eps);
    }
    __syncthreads();
    float dot[tokens][outputs]{};
    #pragma unroll
    for (int stripe = 0; stripe < stripes; ++stripe) {
        const int index = tid + stripe * threads;
        if (index >= packs) continue;
        float2 gamma[values / 2];
        #pragma unroll
        for (int p = 0; p < values / 2; ++p)
            gamma[p] = reinterpret_cast<const float2 *>(norm)[index * (values / 2) + p];
        uint4 w[outputs];
        #pragma unroll
        for (int c = 0; c < outputs; ++c)
            w[c] = firstChannel + c < channels ?
                reinterpret_cast<const uint4 *>(weights + size_t(firstChannel + c) * Width)[index] : uint4{};
        #pragma unroll
        for (int t = 0; t < tokens; ++t) {
            if (firstRow + t >= rows) continue;
            uint4 v = cached[stripe][t];
            #pragma unroll
            for (int p = 0; p < values / 2; ++p) {
                float2 x = __half22float2(reinterpret_cast<half2 *>(&v)[p]);
                half2 h = __floats2half2_rn((x.x * scale[t]) * gamma[p].x, (x.y * scale[t]) * gamma[p].y);
                reinterpret_cast<half2 *>(&v)[p] = h;
                x = __half22float2(h);
                #pragma unroll
                for (int c = 0; c < outputs; ++c) {
                    float2 g = __half22float2(reinterpret_cast<const half2 *>(&w[c])[p]);
                    dot[t][c] = fmaf(x.x, g.x, dot[t][c]);
                    dot[t][c] = fmaf(x.y, g.y, dot[t][c]);
                }
            }
            // Exactly one channel group publishes each stripe.
            if (blockIdx.x == stripe % gridDim.x)
                reinterpret_cast<uint4 *>(normalized + size_t(firstRow + t) * Width)[index] = v;
        }
    }
    #pragma unroll
    for (int t = 0; t < tokens; ++t) {
        #pragma unroll
        for (int c = 0; c < outputs; ++c) {
            #pragma unroll
            for (int d = 16; d; d >>= 1) dot[t][c] += __shfl_down_sync(0xffffffff, dot[t][c], d);
            if (!lane) partial[t][c * warps + tid / 32] = dot[t][c];
        }
    }
    __syncthreads();
    const int row = firstRow + tid / outputs, channel = firstChannel + tid % outputs;
    if (tid < tokens * outputs && row < rows && channel < channels) {
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) sum += partial[tid / outputs][(tid % outputs) * warps + w];
        output[size_t(row) * channels + channel] = __float2half_rn(sum + (bias ? bias[channel] : 0.f));
    }
}
} // namespace rmssmall
} // namespace fastllm
