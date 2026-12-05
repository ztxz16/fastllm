#pragma once
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>
#include <stdint.h>
#include "fastllm-fp8-staged-mma.cuh"
namespace fastllm {
namespace fp8small {
// Check the selected specialization, including 512-thread variants, instead of
// assuming support from a different kernel or a device architecture whitelist.
template <auto Function, int Threads, int MinArch = 0> inline bool KernelAvailable(int device) {
    static thread_local std::map<int, bool> available;
    auto found = available.find(device);
    if (found == available.end()) {
        cudaFuncAttributes attributes{};
        auto status = cudaFuncGetAttributes(&attributes, Function);
        if (status != cudaSuccess)
            cudaGetLastError();
        found = available.emplace(device, status == cudaSuccess &&
                                  attributes.maxThreadsPerBlock >= Threads && attributes.ptxVersion >= MinArch).first;
    }
    return found->second;
}

// Cache the architecture query used to select the small MMA specialization.
inline bool IsSm120(int device) {
    static thread_local std::map<int, bool> supported;
    auto found = supported.find(device);
    if (found == supported.end()) {
        int major = 0, minor = 0;
        bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess;
        if (!ok) cudaGetLastError();
        found = supported.emplace(device, ok && major == 12 && minor == 0).first;
    }
    return found->second;
}

// Callers validate dense row-scaled FP8, small batches, K divisible by 256,
// and non-overlapping input/output buffers before dispatch. No global workspace
// or reordered weight copy is allocated by these kernels.
// Reuse each decoded weight across a compile-time token tile. Accumulate
// independently in FP32; round the projection before optional residual
// addition.
template <class T, int Tokens, int Warps = 4, int Rows = 2, int Values = 8, bool Add = false, class BiasT = T>
__device__ __forceinline__ void SimtBody(const T *__restrict__ x, const uint8_t *__restrict__ w,
                                         const float *__restrict__ scales, const BiasT *__restrict__ bias,
                                         T *__restrict__ y, int K, int N) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    static_assert(Rows == 1 || Rows % 2 == 0);
    static_assert(Values == 8 || Values == 16);
    const int lane = threadIdx.x % 32, row = (blockIdx.x * Warps + threadIdx.x / 32) * Rows;
    constexpr int Chains = Add ? 1 : 2;
    float acc[Tokens][Rows][Chains] = {};
#pragma unroll(Tokens <= 5 || Add ? 2 : 1)
    for (int base = lane * Values; base < K; base += 32 * Values) {
        uint32_t codes[Rows][Values / 4];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (Values == 16) {
                uint4 p = {};
                if (row + r < N)
                    p = (Tokens >= 6 && !Add
                             ? *reinterpret_cast<const uint4 *>(w + size_t(row + r) * K + base)
                             : __ldcs(reinterpret_cast<const uint4 *>(w + size_t(row + r) * K + base)));
                codes[r][0] = p.x;
                codes[r][1] = p.y;
                codes[r][2] = p.z;
                codes[r][3] = p.w;
            } else if constexpr (Values == 8) {
                uint2 p = {};
                if (row + r < N)
                    p = (Tokens >= 6 && !Add
                             ? *reinterpret_cast<const uint2 *>(w + size_t(row + r) * K + base)
                             : __ldcs(reinterpret_cast<const uint2 *>(w + size_t(row + r) * K + base)));
                codes[r][0] = p.x;
                codes[r][1] = p.y;
            }
        }
#pragma unroll
        for (int pair = 0; pair < Values / 2; ++pair) {
            float2 weight[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                __nv_fp8x2_e4m3 c;
                c.__x = uint16_t(codes[r][pair / 2] >> ((pair % 2) * 16));
                weight[r] = static_cast<float2>(c);
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                uint32_t bits =
                    __ldg(reinterpret_cast<const uint32_t *>(x + size_t(t) * K + base + pair * 2));
                float2 a;
                if constexpr (__is_same(T, half))
                    a = __half22float2(*reinterpret_cast<half2 *>(&bits));
                else
                    a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&bits));
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    acc[t][r][0] = fmaf(a.x, weight[r].x, acc[t][r][0]);
                    acc[t][r][Chains - 1] = fmaf(a.y, weight[r].y, acc[t][r][Chains - 1]);
                }
            }
        }
    }
    if constexpr (!Add) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float v = acc[t][r][0] + acc[t][r][1];
#pragma unroll
                for (int d = 16; d; d /= 2)
                    v += __shfl_down_sync(0xffffffff, v, d);
                if (lane == 0 && row + r < N)
                    y[size_t(t) * N + row + r] = T(v * scales[row + r] + (bias ? float(bias[row + r]) : 0.f));
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float v = acc[t][r][0];
#pragma unroll
                for (int d = 16; d; d /= 2)
                    v += __shfl_down_sync(0xffffffff, v, d);
                acc[t][r][0] = v;
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
#pragma unroll
                for (int r = 0; r < Rows; r += 2) {
                    if (row + r >= N)
                        continue;
                    T p0 = T(acc[t][r][0] * scales[row + r] + (bias ? float(bias[row + r]) : 0.f));
                    if constexpr (Rows % 2 == 0) {
                        if (N % 2 == 0 && reinterpret_cast<uintptr_t>(y) % 4 == 0 && row + r + 1 < N) {
                            T p1 = T(acc[t][r + 1][0] * scales[row + r + 1] +
                                     (bias ? float(bias[row + r + 1]) : 0.f));
                            uint32_t bits;
                            if constexpr (__is_same(T, half)) {
                                half2 p = __halves2half2(p0, p1);
                                if constexpr (Add)
                                    p = __hadd2(
                                        p, *reinterpret_cast<const half2 *>(y + size_t(t) * N + row + r));
                                bits = *reinterpret_cast<uint32_t *>(&p);
                            } else {
                                __nv_bfloat162 p = __halves2bfloat162(p0, p1);
                                if constexpr (Add)
                                    p = __hadd2(p, *reinterpret_cast<const __nv_bfloat162 *>(
                                                       y + size_t(t) * N + row + r));
                                bits = *reinterpret_cast<uint32_t *>(&p);
                            }
                            *reinterpret_cast<uint32_t *>(y + size_t(t) * N + row + r) = bits;
                            continue;
                        }
                    }
                    if constexpr (Add)
                        y[size_t(t) * N + row + r] = T(float(y[size_t(t) * N + row + r]) + float(p0));
                    else
                        y[size_t(t) * N + row + r] = p0;
                    if constexpr (Rows % 2 == 0)
                        if (row + r + 1 < N) {
                            T p1 = T(acc[t][r + 1][0] * scales[row + r + 1] +
                                     (bias ? float(bias[row + r + 1]) : 0.f));
                            if constexpr (Add)
                                y[size_t(t) * N + row + r + 1] =
                                    T(float(y[size_t(t) * N + row + r + 1]) + float(p1));
                            else
                                y[size_t(t) * N + row + r + 1] = p1;
                        }
                }
            }
        }
    }
}
template <class T, int Tokens, int Warps = 4, int Rows = 2, int Values = 8, bool Add = false, class BiasT = T>
__global__ __launch_bounds__(Warps * 32, 2) void Kernel(const T *x, const uint8_t *w, const float *scales,
                                                        const BiasT *bias, T *y, int K, int N) {
    SimtBody<T, Tokens, Warps, Rows, Values, Add, BiasT>(x, w, scales, bias, y, K, N);
}
// E4M3 -> FP16 is exact, including subnormals and signed zero. Decode two
// lanes together without the software float conversion used by pre-SM89 FP8.
__device__ __forceinline__ uint32_t DecodeHalf2(uint16_t codes) {
    uint32_t bytes = __byte_perm(uint32_t(codes), 0u, 0x4140);
    uint32_t bits = ((bytes << 8) & 0x80008000u) | ((bytes << 7) & 0x3f803f80u);
    half2 scaled = __hmul2(*reinterpret_cast<half2 *>(&bits), __float2half2_rn(256.0f));
    bits = *reinterpret_cast<uint32_t *>(&scaled);
    if ((codes & 0x7fu) == 0x7fu) bits = (bits & 0xffff0000u) | 0x7fffu;
    if ((codes & 0x7f00u) == 0x7f00u) bits = (bits & 0x0000ffffu) | 0x7fff0000u;
    return bits;
}

// A 16-output-row tile uses K-split warps and tensor operations.
// FP8 conversion is exact in FP16/BF16; no activation quantization or packed
// weight cache is required. SM75 uses paired FP16 m16n8k8 instructions;
// SM80+ also supports BF16 MMA. Older targets retain SIMT.
template <class T, int Tokens, int Warps, bool Add = false, class BiasT = T, bool Tiled = false>
__global__ __launch_bounds__(Warps * 32, 2) void MmaKernel(const T *__restrict__ x,
                                                           const uint8_t *__restrict__ w,
                                                           const float *__restrict__ scales,
                                                           const BiasT *__restrict__ bias, T *__restrict__ y,
                                                           int K, int N, int totalRows = Tokens) {
#if __CUDA_ARCH__ >= 800 || (__CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE))
#if __CUDA_ARCH__ == 750
    if constexpr (!__is_same(T, half)) {
        SimtBody<T, Tokens, Warps, 16 / Warps, 8, Add, BiasT>(x, w, scales, bias, y, K, N);
        return;
    }
#endif
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, part = lane % 4;
    const int row = blockIdx.x * 16 + group;
    const int tokenBase = Tiled ? int(blockIdx.y) * Tokens : 0;
    x += size_t(tokenBase) * K;
    y += size_t(tokenBase) * N;
    constexpr int fragments = (Tokens + 7) / 8;
    float accum[fragments][4] = {};
    for (int base = warp * 64; base < K; base += Warps * 64) {
        uint4 a = {};
        uint4 b = {};
        if (row < N)
            a = *reinterpret_cast<const uint4 *>(w + size_t(row) * K + base + part * 16);
        if (row + 8 < N)
            b = *reinterpret_cast<const uint4 *>(w + size_t(row + 8) * K + base + part * 16);
        // All lanes must select the same source register before the shuffle.
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            uint32_t ax = __shfl_sync(0xffffffff, a.x, group * 4 + step),
                     ay = __shfl_sync(0xffffffff, a.y, group * 4 + step);
            uint32_t az = __shfl_sync(0xffffffff, a.z, group * 4 + step),
                     aw = __shfl_sync(0xffffffff, a.w, group * 4 + step);
            uint32_t bx = __shfl_sync(0xffffffff, b.x, group * 4 + step),
                     by = __shfl_sync(0xffffffff, b.y, group * 4 + step);
            uint32_t bz = __shfl_sync(0xffffffff, b.z, group * 4 + step),
                     bw = __shfl_sync(0xffffffff, b.w, group * 4 + step);
            uint32_t words[4] = {part < 2 ? ax : ay, part < 2 ? bx : by, part < 2 ? az : aw,
                                 part < 2 ? bz : bw};
            uint32_t av[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if __CUDA_ARCH__ == 750
                av[j] = DecodeHalf2(uint16_t(words[j] >> ((part % 2) * 16)));
#else
                __nv_fp8x2_e4m3 q;
                q.__x = uint16_t(words[j] >> ((part % 2) * 16));
                __half2 h = static_cast<__half2>(q);
                if constexpr (__is_same(T, half))
                    av[j] = *reinterpret_cast<uint32_t *>(&h);
                else {
                    float2 f = __half22float2(h);
                    __nv_bfloat162 z = __floats2bfloat162_rn(f.x, f.y);
                    av[j] = *reinterpret_cast<uint32_t *>(&z);
                }
#endif
            }
            // Both token fragments use the same decoded weight registers.
#pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int token = f * 8 + group;
                uint32_t v0 = 0, v1 = 0;
                if (token < Tokens && (!Tiled || tokenBase + token < totalRows)) {
                    v0 = __ldg(
                        reinterpret_cast<const uint32_t *>(x + size_t(token) * K + base + step * 16 + part * 2));
                    v1 = __ldg(reinterpret_cast<const uint32_t *>(x + size_t(token) * K + base + step * 16 +
                                                                  part * 2 + 8));
                }
#if __CUDA_ARCH__ == 750
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(accum[f][0]), "+f"(accum[f][1]), "+f"(accum[f][2]), "+f"(accum[f][3])
                             : "r"(av[0]), "r"(av[1]), "r"(v0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(accum[f][0]), "+f"(accum[f][1]), "+f"(accum[f][2]), "+f"(accum[f][3])
                             : "r"(av[2]), "r"(av[3]), "r"(v1));
#else
                if constexpr (__is_same(T, half))
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(accum[f][0]), "+f"(accum[f][1]), "+f"(accum[f][2]), "+f"(accum[f][3])
                                 : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(v0), "r"(v1));
                else
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(accum[f][0]), "+f"(accum[f][1]), "+f"(accum[f][2]), "+f"(accum[f][3])
                                 : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(v0), "r"(v1));
#endif
            }
        }
    }
    __shared__ float partial[Warps][fragments][128];
#pragma unroll
    for (int f = 0; f < fragments; ++f) {
        partial[warp][f][group * 8 + part * 2] = accum[f][0];
        partial[warp][f][group * 8 + part * 2 + 1] = accum[f][1];
        partial[warp][f][(group + 8) * 8 + part * 2] = accum[f][2];
        partial[warp][f][(group + 8) * 8 + part * 2 + 1] = accum[f][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * Tokens; i += Warps * 32) {
        int r = i % 16, t = i / 16;
        float v = 0;
#pragma unroll
        for (int widx = 0; widx < Warps; ++widx)
            v += partial[widx][t / 8][r * 8 + t % 8];
        int n = blockIdx.x * 16 + r;
        if (n < N && (!Tiled || tokenBase + t < totalRows)) {
            T p = T(v * scales[n] + (bias ? float(bias[n]) : 0.f));
            if constexpr (Add)
                y[size_t(t) * N + n] = T(float(y[size_t(t) * N + n]) + float(p));
            else
                y[size_t(t) * N + n] = p;
        }
    }
#else
    if constexpr (!Tiled)
        SimtBody<T, Tokens, Warps, 16 / Warps, 8, Add, BiasT>(x, w, scales, bias, y, K, N);
#endif
}

inline bool UseSm75Mma(int device) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    static thread_local std::map<int, bool> supported;
    auto found = supported.find(device);
    if (found == supported.end()) {
        int major = 0, minor = 0;
        bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
                  major == 7 && minor == 5;
        if (ok) {
            cudaFuncAttributes attributes{};
            auto status = cudaFuncGetAttributes(&attributes, MmaKernel<half, 1, 8>);
            ok = status == cudaSuccess && attributes.ptxVersion >= 75 && attributes.binaryVersion >= 75;
            if (status != cudaSuccess) cudaGetLastError();
        }
        found = supported.emplace(device, ok).first;
    }
    return found->second;
#endif
}
template <class T, int Tokens, bool Add = false, class BiasT = T, bool CheckOnly = false>
inline bool Launch(const T *x, const uint8_t *w, const float *scales, const BiasT *bias, T *y, int K, int N,
                   cudaStream_t stream, int device = 0) {
    // Capability queries and launches use exactly the same shape dispatch.
#define FASTLLM_FP8_SMALL_LAUNCH(Blocks, Threads, ...)                                    \
    do {                                                                                \
        if constexpr (CheckOnly)                                                        \
            return KernelAvailable<__VA_ARGS__, Threads>(device);                        \
        else {                                                                          \
            __VA_ARGS__<<<Blocks, Threads, 0, stream>>>(x, w, scales, bias, y, K, N);       \
            return true;                                                                \
        }                                                                               \
    } while (false)
    if constexpr (__is_same(T, half)) {
        if (UseSm75Mma(device)) {
            if (K >= 4096)
                FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 512, MmaKernel<T, Tokens, 16, Add, BiasT>);
            FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 256, MmaKernel<T, Tokens, 8, Add, BiasT>);
        }
    }
    if constexpr (Tokens >= 5) {
        if (N < 16384 || Tokens == 8) {
            if ((N > 8192 && N < 16384) || (N <= 8192 && Tokens == 8) ||
                (Tokens == 8 && N >= 16384 && N <= 65536 && K >= 4096 && K <= 32768 &&
                 IsSm120(device)))
                FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 512, MmaKernel<T, Tokens, 16, Add, BiasT>);
            else
                FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 256, MmaKernel<T, Tokens, 8, Add, BiasT>);
        }
        if constexpr (Tokens == 5)
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 128, Kernel<T, Tokens, 4, 2, 8, Add, BiasT>);
        else
            FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 128, Kernel<T, Tokens, 4, 4, 8, Add, BiasT>);
    } else if constexpr (Tokens <= 2) {
        if ((N <= 8192 || N >= 16384) && K % 512 == 0)
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 128, Kernel<T, Tokens, 4, 2, 16, Add, BiasT>);
        else
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 256, Kernel<T, Tokens, 8, 1, 8, Add, BiasT>);
    } else if constexpr (Tokens == 3) {
        if (N <= 8192)
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 256, Kernel<T, Tokens, 8, 1, 8, Add, BiasT>);
        else if (N >= 16384)
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 128, Kernel<T, Tokens, 4, 2, 8, Add, BiasT>);
        else if (K % 512 == 0)
            FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 128, Kernel<T, Tokens, 4, 4, 16, Add, BiasT>);
        else
            FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 128, Kernel<T, Tokens, 4, 2, 8, Add, BiasT>);
    } else {
        if (N >= 16384) {
            FASTLLM_FP8_SMALL_LAUNCH((N + 15) / 16, 128, Kernel<T, Tokens, 4, 4, 8, Add, BiasT>);
        }
        FASTLLM_FP8_SMALL_LAUNCH((N + 7) / 8, 128, Kernel<T, Tokens, 4, 2, 8, Add, BiasT>);
    }
#undef FASTLLM_FP8_SMALL_LAUNCH
}
// A tile owns one or two eight-token fragments and sixteen output channels. The last tile masks
// both reads and writes so ragged batches do not require padding or scratch.
template <int Warps, class T, bool Add, class BiasT, bool CheckOnly, int Tokens = 8>
inline bool LaunchTiled(const T *x, const uint8_t *w, const float *scales, const BiasT *bias, T *y,
                        int K, int N, int tokens, cudaStream_t stream, int device) {
    // Only an MMA image implements token tiling. Older PTX can also JIT on a newer GPU.
#ifdef CUDA_NO_TENSOR_CORE
    constexpr int minMmaArch = 80;
#else
    constexpr int minMmaArch = 75;
#endif
    if (!KernelAvailable<MmaKernel<T, Tokens, Warps, Add, BiasT, true>, Warps * 32, minMmaArch>(device))
        return false;
    if constexpr (!CheckOnly) {
        MmaKernel<T, Tokens, Warps, Add, BiasT, true>
            <<<dim3((N + 15) / 16, (tokens + Tokens - 1) / Tokens), Warps * 32, 0, stream>>>(x, w, scales, bias, y, K, N, tokens);
    }
    return true;
}
template <int Fragments, int Warps, bool CheckOnly, bool Add, class BiasT>
inline bool LaunchStaged(const half *x, const uint8_t *w, const float *scales, const BiasT *bias,
                         half *y, int k, int n, int tokens, cudaStream_t stream, int device) {
    if (!KernelAvailable<StagedMma16<BiasT, Add, Fragments, Warps>, Warps * 32, 120>(device)) return false;
    if constexpr (!CheckOnly) {
        constexpr int tileRows = 8 * Fragments;
        StagedMma16<BiasT, Add, Fragments, Warps>
            <<<dim3((n + 15) / 16, (tokens + tileRows - 1) / tileRows), Warps * 32, 0, stream>>>(
                x, w, scales, bias, y, k, n, tokens);
    }
    return true;
}
template <class T, bool Add = false, class BiasT = T, bool CheckOnly = false>
inline bool Dispatch(const T *x, const uint8_t *w, const float *scales, const BiasT *bias, T *y, int K, int N,
                     int tokens, cudaStream_t stream, int device = -1) {
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) return false;
    // Keep larger batches on the existing GEMM path. Tile the remaining
    // small batches uniformly; the last token tile is guarded in the kernel.
    if constexpr (__is_same(T, half)) {
        if (tokens > 8 && tokens <= 32) {
            if (IsSm120(device)) {
                // Staging pays for large projections and long reductions with
                // residual output. Smaller weights fit the register path better.
                const bool stageWeights = Add ? (N >= 4096 && (tokens > 16 ? K >= 4096 : K >= 16384 && K / 2 >= N))
                                              : (N >= 8192 && K >= 4096);
                if (stageWeights && K % 16 == 0 &&
                    (CheckOnly || ((uintptr_t(x) | uintptr_t(w)) & 15u) == 0)) {
                    const bool staged = tokens <= 16
                        ? LaunchStaged<2, 8, CheckOnly, Add>(x, w, scales, bias, y, K, N, tokens, stream, device)
                        : tokens <= 24
                            ? LaunchStaged<3, 4, CheckOnly, Add>(x, w, scales, bias, y, K, N, tokens, stream, device)
                            : LaunchStaged<4, 4, CheckOnly, Add>(x, w, scales, bias, y, K, N, tokens, stream, device);
                    if (staged) return true;
                }
                return LaunchTiled<8, T, Add, BiasT, CheckOnly, 16>(x, w, scales, bias, y, K, N, tokens, stream, device);
            } else if (!UseSm75Mma(device)) {
                return false;
            }
            return LaunchTiled<16, T, Add, BiasT, CheckOnly>(x, w, scales, bias, y, K, N, tokens, stream, device);
        }
    }
#define FASTLLM_FP8_SMALL_CASE(M)                                                                            \
    case M:                                                                                                  \
        return Launch<T, M, Add, BiasT, CheckOnly>(x, w, scales, bias, y, K, N, stream, device);
    switch (tokens) {
        FASTLLM_FP8_SMALL_CASE(1)
        FASTLLM_FP8_SMALL_CASE(2)
        FASTLLM_FP8_SMALL_CASE(3) FASTLLM_FP8_SMALL_CASE(4) FASTLLM_FP8_SMALL_CASE(5)
            FASTLLM_FP8_SMALL_CASE(6) FASTLLM_FP8_SMALL_CASE(7) FASTLLM_FP8_SMALL_CASE(8)
    }
#undef FASTLLM_FP8_SMALL_CASE
    return false;
}
template <class T, bool Add = false, class BiasT = T>
inline bool CanRun(int device, int K, int N, int tokens) {
    const char *flag = std::getenv("FASTLLM_CUDA_FP8_SMALL_T");
    if (flag && (!std::strcmp(flag, "0") || !std::strcmp(flag, "false")))
        return false;
    return Dispatch<T, Add, BiasT, true>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                       K, N, tokens, nullptr, device);
}
} // namespace fp8small
} // namespace fastllm
