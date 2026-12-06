#pragma once

// General single-token fused HC up-projection + 4-group weighted mix.
// Each warp computes all 4 group logits for 1 output channel using 128-bit weight
// loads and warp-shuffle reductions (zero shared memory, zero block barriers).
template <int WARPS_PER_BLOCK, typename OutT = float, bool PDL = false>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmQwen4HyperMixGeneralDecodeKernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const half * __restrict__ weight, OutT * __restrict__ output,
        int rank, int channels) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ch = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (ch >= channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const half * __restrict__ w0 = weight + (size_t)ch * rank;
    const half * __restrict__ w1 = weight + (size_t)(channels + ch) * rank;
    const half * __restrict__ w2 = weight + (size_t)(2 * channels + ch) * rank;
    const half * __restrict__ w3 = weight + (size_t)(3 * channels + ch) * rank;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        if ((lane & 7) == 0) {
            for (int i = lane * 8; i < rank; i += 256) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + i));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w1 + i));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w2 + i));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w3 + i));
            }
        }
        cudaGridDependencySynchronize();
    }
#endif

    for (int i = lane * 8; i < rank; i += 256) {
        if (((uintptr_t(lowRank) | uintptr_t(weight)) & 15) != 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x = lowRank[i + j];
                sum0 = fmaf(x, __half2float(w0[i+j]), sum0);
                sum1 = fmaf(x, __half2float(w1[i+j]), sum1);
                sum2 = fmaf(x, __half2float(w2[i+j]), sum2);
                sum3 = fmaf(x, __half2float(w3[i+j]), sum3);
            }
            continue;
        }
        const float4 a0 = *reinterpret_cast<const float4 *>(lowRank + i);
        const float4 a1 = *reinterpret_cast<const float4 *>(lowRank + i + 4);
        auto dot8 = [&](const half * __restrict__ wp, float acc) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(wp + i));
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
            const float2 b0 = __half22float2(h2[0]);
            const float2 b1 = __half22float2(h2[1]);
            const float2 b2 = __half22float2(h2[2]);
            const float2 b3 = __half22float2(h2[3]);
            acc = fmaf(a0.x, b0.x, acc);
            acc = fmaf(a0.y, b0.y, acc);
            acc = fmaf(a0.z, b1.x, acc);
            acc = fmaf(a0.w, b1.y, acc);
            acc = fmaf(a1.x, b2.x, acc);
            acc = fmaf(a1.y, b2.y, acc);
            acc = fmaf(a1.z, b3.x, acc);
            acc = fmaf(a1.w, b3.y, acc);
            return acc;
        };
        sum0 = dot8(w0, sum0);
        sum1 = dot8(w1, sum1);
        sum2 = dot8(w2, sum2);
        sum3 = dot8(w3, sum3);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, s);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, s);
        sum2 += __shfl_down_sync(0xffffffffu, sum2, s);
        sum3 += __shfl_down_sync(0xffffffffu, sum3, s);
    }
    if (lane == 0) {
        const float g0 = 1.0f / (1.0f + expf(-sum0));
        const float g1 = 1.0f / (1.0f + expf(-sum1));
        const float g2 = 1.0f / (1.0f + expf(-sum2));
        const float g3 = 1.0f / (1.0f + expf(-sum3));
        float mixed = normalized[ch] * g0;
        mixed = fmaf(normalized[(size_t)channels + ch], g1, mixed);
        mixed = fmaf(normalized[(size_t)2 * channels + ch], g2, mixed);
        mixed = fmaf(normalized[(size_t)3 * channels + ch], g3, mixed);
        const float outVal = mixed * 0.25f;
        if constexpr (std::is_same_v<OutT, half>) {
            output[ch] = __float2half_rz(outVal);
        } else {
            output[ch] = outVal;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Single-row vectorized FP32xFP16 HC down+injection projection with optional
// SM90+ Programmatic Dependent Launch (PDL). Pre-stages FP16 weights via
// cp.async into shared memory BEFORE cudaGridDependencySynchronize() so weight
// DRAM fetches overlap with the preceding combine_norm / grouped_rmsnorm kernel.
template <bool PDL>
__global__ __launch_bounds__(256)
void FastllmGemvFp32Fp16HyperProjectCpAsyncKernel(
        float * A, const half * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated, float * __restrict__ injection,
        const float * __restrict__ downBias, const float * __restrict__ injectionBias,
        int m, int downRows, int injectionRows, int groups) {
    constexpr int THREADS = 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 smemW[4 * THREADS]; // Covers up to 8192 FP16 weights.
#endif
    const int combinedRow = blockIdx.x;
    const bool isInjection = combinedRow >= downRows;
    const int row = isInjection ? combinedRow - downRows : combinedRow;
    if (row >= (isInjection ? injectionRows : downRows)) return;

    const half * __restrict__ baseWeight = isInjection
        ? injectionWeight + (size_t)row * m
        : downWeight + (size_t)row * m;

    if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = (it * THREADS + threadIdx.x) * 8;
            if (i < m) {
                const uint32_t saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smemW[it * THREADS + threadIdx.x]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(saddr), "l"(baseWeight + i) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    }

    float sum = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = (it * THREADS + threadIdx.x) * 8;
        if (i < m) {
            float4 a0, a1;
            if constexpr (PDL) {
                asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                             : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w)
                             : "l"(A + i) : "memory");
                asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                             : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w)
                             : "l"(A + i + 4) : "memory");
            } else {
                a0 = *reinterpret_cast<const float4 *>(A + i);
                a1 = *reinterpret_cast<const float4 *>(A + i + 4);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 raw = PDL ? smemW[it * THREADS + threadIdx.x]
                                  : __ldg(reinterpret_cast<const uint4 *>(baseWeight + i));
#else
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseWeight + i));
#endif
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
            const float2 b0 = __half22float2(h2[0]);
            const float2 b1 = __half22float2(h2[1]);
            const float2 b2 = __half22float2(h2[2]);
            const float2 b3 = __half22float2(h2[3]);
            sum = fmaf(a0.x, b0.x, sum);
            sum = fmaf(a0.y, b0.y, sum);
            sum = fmaf(a0.z, b1.x, sum);
            sum = fmaf(a0.w, b1.y, sum);
            sum = fmaf(a1.x, b2.x, sum);
            sum = fmaf(a1.y, b2.y, sum);
            sum = fmaf(a1.z, b3.x, sum);
            sum = fmaf(a1.w, b3.y, sum);
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, s);
    }
    __shared__ float warpSums[THREADS / 32];
    if (lane == 0) warpSums[warp] = sum;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (warp == 0) {
        float total = (lane < THREADS / 32) ? warpSums[lane] : 0.0f;
#pragma unroll
        for (int s = (THREADS / 32) / 2; s > 0; s >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, s);
        }
        if (lane == 0) {
            const float biasValue = isInjection
                ? (injectionBias == nullptr ? 0.0f : __ldg(injectionBias + row))
                : (downBias == nullptr ? 0.0f : __ldg(downBias + row));
            const float scaled = (total + biasValue) / (float)groups;
            const float gate = 1.0f / (1.0f + expf(-scaled));
            if (isInjection) {
                injection[row] = gate * 2.0f;
            } else {
                activated[row] = scaled * gate;
            }
        }
    }
}


// General small-batch (2..8 rows) fused HC up-projection + 4-group weighted mix.
// Streams FP16 weights once from global memory across all rows while staging
// lowRank in shared memory with bank-conflict-free [row][lane_sub][lane] layout.
template <int WARPS_PER_BLOCK, int STATIC_ROWS, typename OutT = float>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmQwen4HyperMixMultiRowKernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const half * __restrict__ weight, OutT * __restrict__ output,
        int n, int rank, int channels) {
    constexpr int CAP = STATIC_ROWS > 0 ? STATIC_ROWS : 8;
    const int rows = STATIC_ROWS > 0 ? STATIC_ROWS : n;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ch = blockIdx.x * WARPS_PER_BLOCK + warp;

    // Bank-conflict-free layout: lane l reads sLowRank[r][j][l] across 32 distinct banks.
    __shared__ float sLowRank[CAP][8][32];
    __shared__ float sLogits[WARPS_PER_BLOCK][CAP][4];

    float sum0[CAP];
    float sum1[CAP];
    float sum2[CAP];
    float sum3[CAP];
#pragma unroll
    for (int r = 0; r < CAP; ++r) {
        sum0[r] = 0.0f; sum1[r] = 0.0f; sum2[r] = 0.0f; sum3[r] = 0.0f;
    }

    const half * __restrict__ w0 = weight + (size_t)ch * rank;
    const half * __restrict__ w1 = weight + (size_t)(channels + ch) * rank;
    const half * __restrict__ w2 = weight + (size_t)(2 * channels + ch) * rank;
    const half * __restrict__ w3 = weight + (size_t)(3 * channels + ch) * rank;

    for (int kBase = 0; kBase < rank; kBase += 256) {
        const int kChunk = (rank - kBase) < 256 ? (rank - kBase) : 256;
        const int vecsPerRow = kChunk >> 2;
        const int totalVecs = rows * vecsPerRow;
        for (int idx = threadIdx.x; idx < totalVecs; idx += WARPS_PER_BLOCK * 32) {
            const int r = idx / vecsPerRow;
            const int c4 = idx - r * vecsPerRow;
            const int c = c4 << 2;
            const float4 v = *reinterpret_cast<const float4 *>(
                lowRank + (size_t)r * rank + kBase + c);
            const int l = c >> 3;
            const int j0 = c & 7;
            sLowRank[r][j0 + 0][l] = v.x;
            sLowRank[r][j0 + 1][l] = v.y;
            sLowRank[r][j0 + 2][l] = v.z;
            sLowRank[r][j0 + 3][l] = v.w;
        }
        __syncthreads();

        const int i = kBase + lane * 8;
        if (ch < channels && i < rank) {
            auto accumGroup = [&](const half * __restrict__ wp, float (&acc)[CAP]) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(wp + i));
                const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
                const float2 b0 = __half22float2(h2[0]);
                const float2 b1 = __half22float2(h2[1]);
                const float2 b2 = __half22float2(h2[2]);
                const float2 b3 = __half22float2(h2[3]);
#pragma unroll
                for (int r = 0; r < CAP; ++r) {
                    if (STATIC_ROWS > 0 || r < rows) {
                        float a = acc[r];
                        a = fmaf(sLowRank[r][0][lane], b0.x, a);
                        a = fmaf(sLowRank[r][1][lane], b0.y, a);
                        a = fmaf(sLowRank[r][2][lane], b1.x, a);
                        a = fmaf(sLowRank[r][3][lane], b1.y, a);
                        a = fmaf(sLowRank[r][4][lane], b2.x, a);
                        a = fmaf(sLowRank[r][5][lane], b2.y, a);
                        a = fmaf(sLowRank[r][6][lane], b3.x, a);
                        a = fmaf(sLowRank[r][7][lane], b3.y, a);
                        acc[r] = a;
                    }
                }
            };
            accumGroup(w0, sum0);
            accumGroup(w1, sum1);
            accumGroup(w2, sum2);
            accumGroup(w3, sum3);
        }
        if (kBase + 256 < rank) __syncthreads();
    }

    if (ch >= channels) return;

#pragma unroll
    for (int r = 0; r < CAP; ++r) {
        if (STATIC_ROWS > 0 || r < rows) {
            float v0 = sum0[r], v1 = sum1[r], v2 = sum2[r], v3 = sum3[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                v0 += __shfl_down_sync(0xffffffffu, v0, s);
                v1 += __shfl_down_sync(0xffffffffu, v1, s);
                v2 += __shfl_down_sync(0xffffffffu, v2, s);
                v3 += __shfl_down_sync(0xffffffffu, v3, s);
            }
            if (lane == 0) {
                sLogits[warp][r][0] = v0;
                sLogits[warp][r][1] = v1;
                sLogits[warp][r][2] = v2;
                sLogits[warp][r][3] = v3;
            }
        }
    }
    __syncwarp();

    if (lane < rows) {
        const int r = lane;
        const float g0 = 1.0f / (1.0f + expf(-sLogits[warp][r][0]));
        const float g1 = 1.0f / (1.0f + expf(-sLogits[warp][r][1]));
        const float g2 = 1.0f / (1.0f + expf(-sLogits[warp][r][2]));
        const float g3 = 1.0f / (1.0f + expf(-sLogits[warp][r][3]));
        const float * __restrict__ normRow = normalized + (size_t)r * 4 * channels;
        float mixed = normRow[ch] * g0;
        mixed = fmaf(normRow[(size_t)channels + ch], g1, mixed);
        mixed = fmaf(normRow[(size_t)2 * channels + ch], g2, mixed);
        mixed = fmaf(normRow[(size_t)3 * channels + ch], g3, mixed);
        const float outVal = mixed * 0.25f;
        if constexpr (std::is_same_v<OutT, half>) {
            output[(size_t)r * channels + ch] = __float2half_rz(outVal);
        } else {
            output[(size_t)r * channels + ch] = outVal;
        }
    }
}

// Multi-row (2..8 rows) vectorized FP32xFP16 HC down+injection projection with
// optional SM90+ Programmatic Dependent Launch (PDL). Pre-stages FP16 weights
// once via cp.async into shared memory BEFORE cudaGridDependencySynchronize()
// and reuses unpacked weights across all rows (coherent ld.global.ca.v4.f32).
template <bool PDL, int STATIC_ROWS>
__global__ __launch_bounds__(256)
void FastllmGemvFp32Fp16HyperProjectMultiRowCpAsyncKernel(
        float * A, const half * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated, float * __restrict__ injection,
        const float * __restrict__ downBias, const float * __restrict__ injectionBias,
        int n, int m, int downRows, int injectionRows, int groups) {
    constexpr int THREADS = 256;
    constexpr int CAP = STATIC_ROWS > 0 ? STATIC_ROWS : 8;
    const int rows = STATIC_ROWS > 0 ? STATIC_ROWS : n;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 smemW[4 * THREADS]; // Covers up to 8192 FP16 weights.
#endif
    const int combinedRow = blockIdx.x;
    const bool isInjection = combinedRow >= downRows;
    const int row = isInjection ? combinedRow - downRows : combinedRow;
    if (row >= (isInjection ? injectionRows : downRows)) return;

    const half * __restrict__ baseWeight = isInjection
        ? injectionWeight + (size_t)row * m
        : downWeight + (size_t)row * m;

    if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = (it * THREADS + threadIdx.x) * 8;
            if (i < m) {
                const uint32_t saddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smemW[it * THREADS + threadIdx.x]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(saddr), "l"(baseWeight + i) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    }

    float sum[CAP];
#pragma unroll
    for (int r = 0; r < CAP; ++r) sum[r] = 0.0f;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = (it * THREADS + threadIdx.x) * 8;
        if (i < m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint4 raw = PDL ? smemW[it * THREADS + threadIdx.x]
                                  : __ldg(reinterpret_cast<const uint4 *>(baseWeight + i));
#else
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseWeight + i));
#endif
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
            const float2 b0 = __half22float2(h2[0]);
            const float2 b1 = __half22float2(h2[1]);
            const float2 b2 = __half22float2(h2[2]);
            const float2 b3 = __half22float2(h2[3]);
#pragma unroll
            for (int r = 0; r < CAP; ++r) {
                if (STATIC_ROWS > 0 || r < rows) {
                    const float *aPtr = A + (size_t)r * m + i;
                    float4 a0, a1;
                    if constexpr (PDL) {
                        asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w)
                                     : "l"(aPtr) : "memory");
                        asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w)
                                     : "l"(aPtr + 4) : "memory");
                    } else {
                        a0 = *reinterpret_cast<const float4 *>(aPtr);
                        a1 = *reinterpret_cast<const float4 *>(aPtr + 4);
                    }
                    float acc = sum[r];
                    acc = fmaf(a0.x, b0.x, acc);
                    acc = fmaf(a0.y, b0.y, acc);
                    acc = fmaf(a0.z, b1.x, acc);
                    acc = fmaf(a0.w, b1.y, acc);
                    acc = fmaf(a1.x, b2.x, acc);
                    acc = fmaf(a1.y, b2.y, acc);
                    acc = fmaf(a1.z, b3.x, acc);
                    acc = fmaf(a1.w, b3.y, acc);
                    sum[r] = acc;
                }
            }
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float warpSums[CAP][THREADS / 32];
#pragma unroll
    for (int r = 0; r < CAP; ++r) {
        if (STATIC_ROWS > 0 || r < rows) {
            float v = sum[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, s);
            }
            if (lane == 0) warpSums[r][warp] = v;
        }
    }
    __syncthreads();

    if (warp < rows) {
        float total = (lane < THREADS / 32) ? warpSums[warp][lane] : 0.0f;
#pragma unroll
        for (int s = (THREADS / 32) / 2; s > 0; s >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, s);
        }
        if (lane == 0) {
            const float biasValue = isInjection
                ? (injectionBias == nullptr ? 0.0f : __ldg(injectionBias + row))
                : (downBias == nullptr ? 0.0f : __ldg(downBias + row));
            const float scaled = (total + biasValue) / (float)groups;
            const float gate = 1.0f / (1.0f + expf(-scaled));
            if (isInjection) {
                injection[(size_t)warp * injectionRows + row] = gate * 2.0f;
            } else {
                activated[(size_t)warp * downRows + row] = scaled * gate;
            }
        }
    }
}


#if !defined(USE_ROCM)
namespace fastllm_hc_tc {
constexpr int ProjectionSplits = 16;
__device__ __forceinline__ void mma_m16n8k16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
        uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t saddr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#endif
}

__device__ __forceinline__ void stage_16(void *sdst, const void *gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gsrc) : "memory");
#else
    *reinterpret_cast<uint4 *>(sdst) = *reinterpret_cast<const uint4 *>(gsrc);
#endif
}

__device__ __forceinline__ void commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (N == 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    else if constexpr (N == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else if constexpr (N == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    else asm volatile("cp.async.wait_group 3;\n" ::: "memory");
#endif
}

} // namespace fastllm_hc_tc

// SM80+ Tensor Core (m16n8k16) fused multi-row (2..8) HC up-projection + 4-group mix.
// 8 warps = 4 groups x 2 K-halves; double-buffered cp.async weight staging; direct FP16/FP32 output.
template <typename OutT = float, bool PDL = false>
__global__ __launch_bounds__(256)
void FastllmQwen4HyperMixTCKernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const half * __restrict__ upWeight, OutT * __restrict__ output,
        int n, int rank, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int WARPS_PER_GROUP = 2;
    constexpr int K_STEP = 64 * WARPS_PER_GROUP; // 128
    constexpr int W_STRIDE = 64 + 8;
    constexpr int THREADS = 256;
#if __CUDA_ARCH__ >= 800
    constexpr int W_BUFS = 2;
#else
    constexpr int W_BUFS = 1;
#endif
    union SharedUnion {
        half w[W_BUFS][4][WARPS_PER_GROUP][16][W_STRIDE];
        float logits[WARPS_PER_GROUP][4][16][9];
    };
    __shared__ SharedUnion smem;
    __shared__ half sB[8][WARPS_PER_GROUP][W_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int g = warp >> 1;
    const int kh = warp & 1;
    const int lane = tid & 31;
    const int chBase = blockIdx.x * 16;
    if (chBase >= channels) return;
    const int groupID = lane >> 2, tidInGroup = lane & 3;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto stageW = [&](int buf, int kBase) {
        const int rowBase = g * channels + chBase;
        const int colBase = kBase + kh * 64;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 3, c8 = (idx & 7) * 8;

            if (chBase + r < channels && colBase + c8 < rank)
                fastllm_hc_tc::stage_16(&smem.w[buf][g][kh][r][c8], upWeight + (size_t)(rowBase + r) * rank + colBase + c8);
            else
                *reinterpret_cast<uint4 *>(&smem.w[buf][g][kh][r][c8]) = make_uint4(0, 0, 0, 0);
        }
        fastllm_hc_tc::commit_group();
    };

    const int numTiles = (rank + K_STEP - 1) / K_STEP;
    auto loadB = [&](int kBase) {
        const int r = tid >> 5;           // 0..7
        const int c4 = (tid & 31) * 4;    // 0..124
        const int h = c4 >> 6, cLocal = c4 & 63;
        half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
        if (r < n && kBase + c4 < rank) {
            float4 v;
            const float *lrPtr = lowRank + (size_t)r * rank + kBase + c4;
            if constexpr (PDL) {
                asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                             : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                             : "l"(lrPtr) : "memory");
            } else {
                v = *reinterpret_cast<const float4 *>(lrPtr);
            }
            h0 = __float22half2_rn(make_float2(v.x, v.y));
            h1 = __float22half2_rn(make_float2(v.z, v.w));
        }
        *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 0]) = h0;
        *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 2]) = h1;
    };
#if __CUDA_ARCH__ >= 800
    stageW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif
    for (int t = 0; t < numTiles; ++t) {
        const int kBase = t * K_STEP, cur = t & 1;
        if (t + 1 < numTiles) stageW(cur ^ 1, kBase + K_STEP);
        loadB(kBase);
        if (t + 1 < numTiles) fastllm_hc_tc::wait_group<1>();
        else fastllm_hc_tc::wait_group<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[cur][g][kh][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[groupID][kh][ko + tidInGroup * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[groupID][kh][ko + tidInGroup * 2 + 8]);
            fastllm_hc_tc::mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (t + 1 < numTiles) __syncthreads();
    }
#else
    if (numTiles > 0) {
        stageW(0, 0);
        loadB(0);
        __syncthreads();
    }
    for (int t = 0; t < numTiles; ++t) {
        uint4 wPref[4];
        half2 bPref0 = __float22half2_rn(make_float2(0.0f, 0.0f)), bPref1 = bPref0;
        if (t + 1 < numTiles) {
            const int nkBase = (t + 1) * K_STEP;
            const int rowBase = g * channels + chBase;
            const int colBase = nkBase + kh * 64;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 32 + lane;
                const int r = idx >> 3, c8 = (idx & 7) * 8;
                if (chBase + r < channels && colBase + c8 < rank)
                    wPref[it] = *reinterpret_cast<const uint4 *>(upWeight + (size_t)(rowBase + r) * rank + colBase + c8);
                else
                    wPref[it] = make_uint4(0, 0, 0, 0);
            }
            const int r = tid >> 5;
            const int c4 = (tid & 31) * 4;
            if (r < n && nkBase + c4 < rank) {
                const float4 v = *reinterpret_cast<const float4 *>(lowRank + (size_t)r * rank + nkBase + c4);
                bPref0 = __float22half2_rn(make_float2(v.x, v.y));
                bPref1 = __float22half2_rn(make_float2(v.z, v.w));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[0][g][kh][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[groupID][kh][ko + tidInGroup * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[groupID][kh][ko + tidInGroup * 2 + 8]);
            fastllm_hc_tc::mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (t + 1 < numTiles) {
            __syncthreads();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 32 + lane;
                const int r = idx >> 3, c8 = (idx & 7) * 8;
                *reinterpret_cast<uint4 *>(&smem.w[0][g][kh][r][c8]) = wPref[it];
            }
            const int r = tid >> 5;
            const int c4 = (tid & 31) * 4;
            const int h = c4 >> 6, cLocal = c4 & 63;
            *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 0]) = bPref0;
            *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 2]) = bPref1;
            __syncthreads();
        }
    }
#endif

    __syncthreads();
    smem.logits[kh][g][groupID    ][tidInGroup * 2 + 0] = d0;
    smem.logits[kh][g][groupID    ][tidInGroup * 2 + 1] = d1;
    smem.logits[kh][g][groupID + 8][tidInGroup * 2 + 0] = d2;
    smem.logits[kh][g][groupID + 8][tidInGroup * 2 + 1] = d3;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (tid < 128) {
        const int cLocal = tid & 15, r = tid >> 4, ch = chBase + cLocal;
        if (r < n && ch < channels) {
            const float l0 = smem.logits[0][0][cLocal][r] + smem.logits[1][0][cLocal][r];
            const float l1 = smem.logits[0][1][cLocal][r] + smem.logits[1][1][cLocal][r];
            const float l2 = smem.logits[0][2][cLocal][r] + smem.logits[1][2][cLocal][r];
            const float l3 = smem.logits[0][3][cLocal][r] + smem.logits[1][3][cLocal][r];
            const float g0 = 1.0f / (1.0f + expf(-l0)), g1 = 1.0f / (1.0f + expf(-l1));
            const float g2 = 1.0f / (1.0f + expf(-l2)), g3 = 1.0f / (1.0f + expf(-l3));
            const float * __restrict__ normRow = normalized + (size_t)r * 4 * channels;
            float mixed = normRow[ch] * g0;
            mixed = fmaf(normRow[(size_t)channels + ch], g1, mixed);
            mixed = fmaf(normRow[(size_t)2 * channels + ch], g2, mixed);
            mixed = fmaf(normRow[(size_t)3 * channels + ch], g3, mixed);
            const float outVal = mixed * 0.25f;
            if constexpr (std::is_same_v<OutT, half>) {
                output[(size_t)r * channels + ch] = __float2half_rz(outVal);
            } else {
                output[(size_t)r * channels + ch] = outVal;
            }
        }
    }
#endif
}

// SM80+ Tensor Core (m16n8k16) fused multi-row (2..8) HC down+injection projection
// with deterministic split-K=16 last-block epilogue and optional SM90+ PDL.
template <bool PDL>
__global__ __launch_bounds__(128)
void FastllmGemvFp32Fp16HyperProjectTCKernel(
        float * A, const half * __restrict__ downWeight, const half * __restrict__ injectionWeight,
        float * __restrict__ activated, float * __restrict__ injection,
        const float * __restrict__ downBias, const float * __restrict__ injectionBias,
        float * __restrict__ partials, int * __restrict__ arriveCount,
        int n, int m, int downRows, int injectionRows, int groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int K_STEP = 128;
    constexpr int SPLIT_K = fastllm_hc_tc::ProjectionSplits;
    constexpr int W_STRIDE = K_STEP + 8;
    constexpr int W_BUFS = 2;
#if __CUDA_ARCH__ >= 800
    constexpr int A_BUFS = 1;
#else
    constexpr int A_BUFS = 2;
#endif
    __shared__ half sW[W_BUFS][16][W_STRIDE];
    __shared__ half sA[A_BUFS][8][W_STRIDE];
    __shared__ float sWarpSum[4][16][8];
    __shared__ int sIsLast;

    const int mTile = blockIdx.x, sk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int groupID = lane >> 2, tidInGroup = lane & 3;

    const int downTiles = (downRows + 15) >> 4;
    const bool isInjection = mTile >= downTiles;
    const int rowBase = isInjection ? (mTile - downTiles) * 16 : mTile * 16;
    const int maxRows = isInjection ? injectionRows : downRows;
    const half * __restrict__ wBase = isInjection ? injectionWeight : downWeight;

    const int totalSteps = (m + K_STEP - 1) / K_STEP;
    const int stepStart = (totalSteps * sk) / SPLIT_K;
    const int stepEnd = (totalSteps * (sk + 1)) / SPLIT_K;

    auto stageW = [&](int buf, int kBase) {
        constexpr int VECS = (16 * K_STEP) / 8; // 256
#pragma unroll
        for (int idx = tid; idx < VECS; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            if (rowBase + r < maxRows && kBase + c8 < m)
                fastllm_hc_tc::stage_16(&sW[buf][r][c8], wBase + (size_t)(rowBase + r) * m + kBase + c8);
            else
                *reinterpret_cast<uint4 *>(&sW[buf][r][c8]) = make_uint4(0, 0, 0, 0);
        }
        fastllm_hc_tc::commit_group();
    };

    auto loadA = [&](int buf, int kBase) {
        constexpr int A_VECS = (8 * K_STEP) / 4; // 256
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 128) {
            const int r = idx >> 5;
            const int c4 = (idx & 31) * 4;
            half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
            if (r < n && kBase + c4 < m) {
                float4 v;
                const float *aPtr = A + (size_t)r * m + kBase + c4;
                if constexpr (PDL) {
                    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                 : "l"(aPtr));
                } else {
                    v = *reinterpret_cast<const float4 *>(aPtr);
                }
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
            *reinterpret_cast<half2 *>(&sA[buf][r][c4 + 0]) = h0;
            *reinterpret_cast<half2 *>(&sA[buf][r][c4 + 2]) = h1;
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int numSteps = stepEnd - stepStart;
    const int koBase = warp * 32;
    const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;

#if __CUDA_ARCH__ >= 800
    if (stepStart < stepEnd) stageW(0, stepStart * K_STEP);
    if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
#endif
    }
    for (int t = 0; t < numSteps; ++t) {
        const int kBase = (stepStart + t) * K_STEP, cur = t & 1;
        if (t + 1 < numSteps) stageW(cur ^ 1, kBase + K_STEP);
        loadA(0, kBase);
        if (t + 1 < numSteps) fastllm_hc_tc::wait_group<1>();
        else fastllm_hc_tc::wait_group<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int ko = koBase + ks;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sA[0][groupID][ko + tidInGroup * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sA[0][groupID][ko + tidInGroup * 2 + 8]);
            fastllm_hc_tc::mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (t + 1 < numSteps) __syncthreads();
    }
#else
    if (numSteps > 0) {
        stageW(0, stepStart * K_STEP);
        loadA(0, stepStart * K_STEP);
        __syncthreads();
    }
    for (int t = 0; t < numSteps; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        uint4 wPref[2];
        half2 aPref0[2], aPref1[2];
        if (t + 1 < numSteps) {
            const int nkBase = (stepStart + t + 1) * K_STEP;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                wPref[it] = (rowBase + r < maxRows && nkBase + c8 < m)
                    ? *reinterpret_cast<const uint4 *>(wBase + (size_t)(rowBase + r) * m + nkBase + c8)
                    : make_uint4(0, 0, 0, 0);
                const int ar = idx >> 5, ac4 = (idx & 31) * 4;
                if (ar < n && nkBase + ac4 < m) {
                    const float4 v = *reinterpret_cast<const float4 *>(A + (size_t)ar * m + nkBase + ac4);
                    aPref0[it] = __float22half2_rn(make_float2(v.x, v.y));
                    aPref1[it] = __float22half2_rn(make_float2(v.z, v.w));
                } else {
                    aPref0[it] = __float22half2_rn(make_float2(0.0f, 0.0f));
                    aPref1[it] = aPref0[it];
                }
            }
        }
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int ko = koBase + ks;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sA[cur][groupID][ko + tidInGroup * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sA[cur][groupID][ko + tidInGroup * 2 + 8]);
            fastllm_hc_tc::mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (t + 1 < numSteps) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                *reinterpret_cast<uint4 *>(&sW[nxt][r][c8]) = wPref[it];
                const int ar = idx >> 5, ac4 = (idx & 31) * 4;
                *reinterpret_cast<half2 *>(&sA[nxt][ar][ac4 + 0]) = aPref0[it];
                *reinterpret_cast<half2 *>(&sA[nxt][ar][ac4 + 2]) = aPref1[it];
            }
            __syncthreads();
        }
    }
#endif

    sWarpSum[warp][groupID    ][tidInGroup * 2 + 0] = d0;
    sWarpSum[warp][groupID    ][tidInGroup * 2 + 1] = d1;
    sWarpSum[warp][groupID + 8][tidInGroup * 2 + 0] = d2;
    sWarpSum[warp][groupID + 8][tidInGroup * 2 + 1] = d3;
    __syncthreads();

    const int rLocal = tid >> 3, tok = tid & 7;
    const float blockVal = sWarpSum[0][rLocal][tok] + sWarpSum[1][rLocal][tok] +
                           sWarpSum[2][rLocal][tok] + sWarpSum[3][rLocal][tok];
    partials[((size_t)mTile * SPLIT_K + sk) * 128 + tid] = blockVal;

    __threadfence();
    __syncthreads();
    if (tid == 0) sIsLast = (atomicAdd(&arriveCount[mTile], 1) == SPLIT_K - 1) ? 1 : 0;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (sIsLast) {
        if (tid == 0) atomicExch(&arriveCount[mTile], 0);
        const int outRow = rowBase + rLocal;
        if (outRow < maxRows && tok < n) {
            float total = 0.0f;
            const float *tileBase = partials + (size_t)mTile * SPLIT_K * 128 + tid;
#pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) {
                float pv;
                asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(pv) : "l"(tileBase + s * 128));
                total += pv;
            }
            const float biasVal = isInjection
                ? (injectionBias ? __ldg(injectionBias + outRow) : 0.0f)
                : (downBias ? __ldg(downBias + outRow) : 0.0f);
            const float scaled = (total + biasVal) / (float)groups;
            const float gate = 1.0f / (1.0f + expf(-scaled));
            if (isInjection) injection[(size_t)tok * injectionRows + outRow] = gate * 2.0f;
            else activated[(size_t)tok * downRows + outRow] = scaled * gate;
        }
    }
#endif
}
#endif // !USE_ROCM

// SM80+ Tensor Core (m16n8k16 x 2) fused multi-row (9..64) HC up-projection + 4-group mix.
// 16 rows/CTA with 2x weight reuse, grid.y = (n + 15) / 16.
template <typename OutT = float, bool PDL = false>
__global__ __launch_bounds__(256)
void FastllmQwen4HyperMixTC16Kernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const half * __restrict__ upWeight, OutT * __restrict__ output,
        int n, int rank, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int WARPS_PER_GROUP = 2;
    constexpr int K_STEP = 64 * WARPS_PER_GROUP; // 128
    constexpr int W_STRIDE = 64 + 8;
#if __CUDA_ARCH__ >= 800
    constexpr int W_BUFS = 2;
#else
    constexpr int W_BUFS = 1;
#endif
    __shared__ half sB[16][WARPS_PER_GROUP][W_STRIDE];
    __shared__ half sW[W_BUFS][4][WARPS_PER_GROUP][16][W_STRIDE];
    __shared__ float sLogits[WARPS_PER_GROUP][4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int g = warp >> 1;
    const int kh = warp & 1;
    const int lane = tid & 31;
    const int chBase = blockIdx.x * 16;
    const int rowBaseN = blockIdx.y * 16;
    if (chBase >= channels || rowBaseN >= n) return;
    const int rowN = min(16, n - rowBaseN);
    const int groupID = lane >> 2, tidInGroup = lane & 3;
    float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f}, d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};

    auto stageW = [&](int buf, int kBase) {
        const int rowBase = g * channels + chBase;
        const int colBase = kBase + kh * 64;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 3, c8 = (idx & 7) * 8;
            if (chBase + r < channels && colBase + c8 < rank)
                fastllm_hc_tc::stage_16(&sW[buf][g][kh][r][c8], upWeight + (size_t)(rowBase + r) * rank + colBase + c8);
            else
                *reinterpret_cast<uint4 *>(&sW[buf][g][kh][r][c8]) = make_uint4(0, 0, 0, 0);
        }
        fastllm_hc_tc::commit_group();
    };

    const int numTiles = (rank + K_STEP - 1) / K_STEP;
    if constexpr (W_BUFS == 2) stageW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif
    for (int t = 0; t < numTiles; ++t) {
        const int kBase = t * K_STEP, cur = (W_BUFS == 2) ? (t & 1) : 0;
        if constexpr (W_BUFS == 2) {
            if (t + 1 < numTiles) stageW(cur ^ 1, kBase + K_STEP);
        } else {
            stageW(0, kBase);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = nt * 8 + (tid >> 5);
            const int c4 = (tid & 31) * 4;
            const int h = c4 >> 6, cLocal = c4 & 63;
            half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
            if (r < rowN && kBase + c4 < rank) {
                float4 v;
                const float *lrPtr = lowRank + (size_t)(rowBaseN + r) * rank + kBase + c4;
                if constexpr (PDL) {
                    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                 : "l"(lrPtr) : "memory");
                } else {
                    v = *reinterpret_cast<const float4 *>(lrPtr);
                }
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
            *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 0]) = h0;
            *reinterpret_cast<half2 *>(&sB[r][h][cLocal + 2]) = h1;
        }
        if constexpr (W_BUFS == 2) {
            if (t + 1 < numTiles) fastllm_hc_tc::wait_group<1>();
            else fastllm_hc_tc::wait_group<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][g][kh][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (t + 1 < numTiles) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1) __syncthreads();
        sLogits[kh][g][groupID    ][tidInGroup * 2 + 0] = d0[nt];
        sLogits[kh][g][groupID    ][tidInGroup * 2 + 1] = d1[nt];
        sLogits[kh][g][groupID + 8][tidInGroup * 2 + 0] = d2[nt];
        sLogits[kh][g][groupID + 8][tidInGroup * 2 + 1] = d3[nt];
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if (nt == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        if (tid < 128) {
            const int cLocal = tid >> 3, r = nt * 8 + (tid & 7), ch = chBase + cLocal;
            if (r < rowN && ch < channels) {
                const int r8 = tid & 7;
                const float l0 = sLogits[0][0][cLocal][r8] + sLogits[1][0][cLocal][r8];
                const float l1 = sLogits[0][1][cLocal][r8] + sLogits[1][1][cLocal][r8];
                const float l2 = sLogits[0][2][cLocal][r8] + sLogits[1][2][cLocal][r8];
                const float l3 = sLogits[0][3][cLocal][r8] + sLogits[1][3][cLocal][r8];
                const float g0 = 1.0f / (1.0f + expf(-l0)), g1 = 1.0f / (1.0f + expf(-l1));
                const float g2 = 1.0f / (1.0f + expf(-l2)), g3 = 1.0f / (1.0f + expf(-l3));
                const float * __restrict__ normRow = normalized + (size_t)(rowBaseN + r) * 4 * channels;
                float mixed = normRow[ch] * g0;
                mixed = fmaf(normRow[(size_t)channels + ch], g1, mixed);
                mixed = fmaf(normRow[(size_t)2 * channels + ch], g2, mixed);
                mixed = fmaf(normRow[(size_t)3 * channels + ch], g3, mixed);
                const float outVal = mixed * 0.25f;
                if constexpr (std::is_same_v<OutT, half>) {
                    output[(size_t)(rowBaseN + r) * channels + ch] = __float2half_rz(outVal);
                } else {
                    output[(size_t)(rowBaseN + r) * channels + ch] = outVal;
                }
            }
        }
    }
#endif
}

// SM80+ Tensor Core (m16n8k16) fused multi-row (9..64) HC up-projection + 4-group mix.
// ROW_TILE in {16, 32, 64} reads upWeight once per CTA (grid.y = (n + ROW_TILE - 1) / ROW_TILE),
// tiles sB in chunks of <=32 rows to stay <48 KB static smem (2 CTAs/SM), and uses a 256-thread
// coalesced epilogue (16 consecutive channels per half-warp).
template <int ROW_TILE, typename InT = float, typename OutT = float, bool PDL = false>
__global__ __launch_bounds__(256)
void FastllmQwen4HyperMixTCMultiKernel(
        const float * __restrict__ normalized, const InT * __restrict__ lowRank,
        const half * __restrict__ upWeight, OutT * __restrict__ output,
        int n, int rank, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(ROW_TILE == 16 || ROW_TILE == 32 || ROW_TILE == 64);
    constexpr int WARPS_PER_GROUP = 2;
    constexpr int K_STEP = 64 * WARPS_PER_GROUP; // 128
    constexpr int W_STRIDE = 64 + 8;             // 72
    constexpr int NT = ROW_TILE / 8;             // 2, 4, or 8
    constexpr int B_TILE = (ROW_TILE <= 32) ? ROW_TILE : 32;
    constexpr int B_NT = B_TILE / 8;             // 2 or 4
    constexpr int B_PASSES = ROW_TILE / B_TILE;  // 1 or 2
    constexpr int B_STRIDE = 64 + 4;             // 68 (bank-conflict-free for uint32_t loads)
#if __CUDA_ARCH__ >= 800
    constexpr int W_BUFS = 2;
#else
    constexpr int W_BUFS = 1;
#endif

    union SharedUnion {
        half w[W_BUFS][4][WARPS_PER_GROUP][16][W_STRIDE];
        float logits[2][4][16][17];
    };
    __shared__ SharedUnion smem;
    __shared__ half sB[B_TILE][WARPS_PER_GROUP][B_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int g = warp >> 1;
    const int kh = warp & 1;
    const int lane = tid & 31;
    const int chBase = blockIdx.x * 16;
    const int rowBaseN = blockIdx.y * ROW_TILE;
    if (chBase >= channels || rowBaseN >= n) return;
    const int rowN = min(ROW_TILE, n - rowBaseN);
    const int groupID = lane >> 2, tidInGroup = lane & 3;
    float d0[NT], d1[NT], d2[NT], d3[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        d0[i] = 0.0f; d1[i] = 0.0f; d2[i] = 0.0f; d3[i] = 0.0f;
    }

    auto stageW = [&](int buf, int kBase) {
        const int rowBase = g * channels + chBase;
        const int colBase = kBase + kh * 64;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 3, c8 = (idx & 7) * 8;
            if (chBase + r < channels && colBase + c8 < rank)
                fastllm_hc_tc::stage_16(&smem.w[buf][g][kh][r][c8], upWeight + (size_t)(rowBase + r) * rank + colBase + c8);
            else
                *reinterpret_cast<uint4 *>(&smem.w[buf][g][kh][r][c8]) = make_uint4(0, 0, 0, 0);
        }
        fastllm_hc_tc::commit_group();
    };

    auto loadB = [&](int kBase, int rowStart) {
        if constexpr (std::is_same_v<InT, half>) {
            constexpr int VECS = (B_TILE * K_STEP) / 8; // 256 (B_TILE=16) or 512 (B_TILE=32)
#pragma unroll
            for (int idx = tid; idx < VECS; idx += 256) {
                const int rLocal = idx >> 4;
                const int c8 = (idx & 15) * 8;
                const int r = rowStart + rLocal;
                const int h = c8 >> 6, cLocal = c8 & 63;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (r < rowN && kBase + c8 < rank) {
                    const half *lrPtr = lowRank + (size_t)(rowBaseN + r) * rank + kBase + c8;
                    if constexpr (PDL) {
                        asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(lrPtr) : "memory");
                    } else {
                        raw = __ldg(reinterpret_cast<const uint4 *>(lrPtr));
                    }
                }
                *reinterpret_cast<uint2 *>(&sB[rLocal][h][cLocal + 0]) = make_uint2(raw.x, raw.y);
                *reinterpret_cast<uint2 *>(&sB[rLocal][h][cLocal + 4]) = make_uint2(raw.z, raw.w);
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < B_NT; ++nt) {
                const int rLocal = nt * 8 + (tid >> 5);
                const int r = rowStart + rLocal;
                const int c4 = (tid & 31) * 4;
                const int h = c4 >> 6, cLocal = c4 & 63;
                half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
                if (r < rowN && kBase + c4 < rank) {
                    float4 v;
                    const float *lrPtr = lowRank + (size_t)(rowBaseN + r) * rank + kBase + c4;
                    if constexpr (PDL) {
                        asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                     : "l"(lrPtr) : "memory");
                    } else {
                        v = *reinterpret_cast<const float4 *>(lrPtr);
                    }
                    h0 = __float22half2_rn(make_float2(v.x, v.y));
                    h1 = __float22half2_rn(make_float2(v.z, v.w));
                }
                *reinterpret_cast<half2 *>(&sB[rLocal][h][cLocal + 0]) = h0;
                *reinterpret_cast<half2 *>(&sB[rLocal][h][cLocal + 2]) = h1;
            }
        }
    };

    const int numTiles = (rank + K_STEP - 1) / K_STEP;
#if __CUDA_ARCH__ >= 800
    stageW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif
    for (int t = 0; t < numTiles; ++t) {
        const int kBase = t * K_STEP, cur = t & 1;
        if (t + 1 < numTiles) stageW(cur ^ 1, kBase + K_STEP);
        loadB(kBase, 0);
        if (t + 1 < numTiles) fastllm_hc_tc::wait_group<1>();
        else fastllm_hc_tc::wait_group<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 16;
            const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[cur][g][kh][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
            for (int nt = 0; nt < B_NT; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        if constexpr (B_PASSES == 2) {
            __syncthreads();
            loadB(kBase, B_TILE);
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
                uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[cur][g][kh][ldRow][ko + ldCol]));
                uint32_t a0, a1, a2, a3;
                fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                    fastllm_hc_tc::mma_m16n8k16(d0[B_NT + nt], d1[B_NT + nt], d2[B_NT + nt], d3[B_NT + nt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (t + 1 < numTiles) __syncthreads();
    }
#else
    if constexpr (B_PASSES == 1) {
        if (numTiles > 0) {
            stageW(0, 0);
            loadB(0, 0);
            __syncthreads();
        }
        for (int t = 0; t < numTiles; ++t) {
            uint4 wPref[4];
            half2 bPref0[B_NT], bPref1[B_NT];
            if (t + 1 < numTiles) {
                const int nkBase = (t + 1) * K_STEP;
                const int rowBase = g * channels + chBase;
                const int colBase = nkBase + kh * 64;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 32 + lane;
                    const int r = idx >> 3, c8 = (idx & 7) * 8;
                    if (chBase + r < channels && colBase + c8 < rank)
                        wPref[it] = *reinterpret_cast<const uint4 *>(upWeight + (size_t)(rowBase + r) * rank + colBase + c8);
                    else
                        wPref[it] = make_uint4(0, 0, 0, 0);
                }
                const int c4 = (tid & 31) * 4;
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const int r = nt * 8 + (tid >> 5);
                    if (r < rowN && nkBase + c4 < rank) {
                        if constexpr (std::is_same_v<InT, half>) {
                            const half *lp = reinterpret_cast<const half *>(lowRank) + (size_t)(rowBaseN + r) * rank + nkBase + c4;
                            bPref0[nt] = *reinterpret_cast<const half2 *>(lp);
                            bPref1[nt] = *reinterpret_cast<const half2 *>(lp + 2);
                        } else {
                            const float4 v = *reinterpret_cast<const float4 *>(lowRank + (size_t)(rowBaseN + r) * rank + nkBase + c4);
                            bPref0[nt] = __float22half2_rn(make_float2(v.x, v.y));
                            bPref1[nt] = __float22half2_rn(make_float2(v.z, v.w));
                        }
                    } else {
                        bPref0[nt] = __float22half2_rn(make_float2(0.0f, 0.0f));
                        bPref1[nt] = bPref0[nt];
                    }
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
                uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[0][g][kh][ldRow][ko + ldCol]));
                uint32_t a0, a1, a2, a3;
                fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                    fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            if (t + 1 < numTiles) {
                __syncthreads();
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 32 + lane;
                    const int r = idx >> 3, c8 = (idx & 7) * 8;
                    *reinterpret_cast<uint4 *>(&smem.w[0][g][kh][r][c8]) = wPref[it];
                }
                const int c4 = (tid & 31) * 4;
                const int h = c4 >> 6, cLocal = c4 & 63;
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const int rLocal = nt * 8 + (tid >> 5);
                    *reinterpret_cast<half2 *>(&sB[rLocal][h][cLocal + 0]) = bPref0[nt];
                    *reinterpret_cast<half2 *>(&sB[rLocal][h][cLocal + 2]) = bPref1[nt];
                }
                __syncthreads();
            }
        }
    } else {
        for (int t = 0; t < numTiles; ++t) {
            const int kBase = t * K_STEP;
            stageW(0, kBase);
            loadB(kBase, 0);
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
                uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[0][g][kh][ldRow][ko + ldCol]));
                uint32_t a0, a1, a2, a3;
                fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                    fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
            loadB(kBase, B_TILE);
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;
                uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.w[0][g][kh][ldRow][ko + ldCol]));
                uint32_t a0, a1, a2, a3;
                fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
                for (int nt = 0; nt < B_NT; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + groupID][kh][ko + tidInGroup * 2 + 8]);
                    fastllm_hc_tc::mma_m16n8k16(d0[B_NT + nt], d1[B_NT + nt], d2[B_NT + nt], d3[B_NT + nt], a0, a1, a2, a3, b0, b1);
                }
            }
            if (t + 1 < numTiles) __syncthreads();
        }
    }
#endif

    __syncthreads();
#pragma unroll
    for (int ntPair = 0; ntPair < NT; ntPair += 2) {
        if (ntPair > 0) __syncthreads();
        smem.logits[kh][g][tidInGroup * 2 + 0][groupID    ] = d0[ntPair];
        smem.logits[kh][g][tidInGroup * 2 + 1][groupID    ] = d1[ntPair];
        smem.logits[kh][g][tidInGroup * 2 + 0][groupID + 8] = d2[ntPair];
        smem.logits[kh][g][tidInGroup * 2 + 1][groupID + 8] = d3[ntPair];
        smem.logits[kh][g][8 + tidInGroup * 2 + 0][groupID    ] = d0[ntPair + 1];
        smem.logits[kh][g][8 + tidInGroup * 2 + 1][groupID    ] = d1[ntPair + 1];
        smem.logits[kh][g][8 + tidInGroup * 2 + 0][groupID + 8] = d2[ntPair + 1];
        smem.logits[kh][g][8 + tidInGroup * 2 + 1][groupID + 8] = d3[ntPair + 1];
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            if (ntPair + 2 >= NT) cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        const int cLocal = tid & 15;
        const int r16 = tid >> 4;
        const int r = ntPair * 8 + r16;
        const int ch = chBase + cLocal;
        if (r < rowN && ch < channels) {
            const float l0 = smem.logits[0][0][r16][cLocal] + smem.logits[1][0][r16][cLocal];
            const float l1 = smem.logits[0][1][r16][cLocal] + smem.logits[1][1][r16][cLocal];
            const float l2 = smem.logits[0][2][r16][cLocal] + smem.logits[1][2][r16][cLocal];
            const float l3 = smem.logits[0][3][r16][cLocal] + smem.logits[1][3][r16][cLocal];
            const float g0 = 1.0f / (1.0f + expf(-l0)), g1 = 1.0f / (1.0f + expf(-l1));
            const float g2 = 1.0f / (1.0f + expf(-l2)), g3 = 1.0f / (1.0f + expf(-l3));
            const float * __restrict__ normRow = normalized + (size_t)(rowBaseN + r) * 4 * channels;
            float mixed = normRow[ch] * g0;
            mixed = fmaf(normRow[(size_t)channels + ch], g1, mixed);
            mixed = fmaf(normRow[(size_t)2 * channels + ch], g2, mixed);
            mixed = fmaf(normRow[(size_t)3 * channels + ch], g3, mixed);
            const float outVal = mixed * 0.25f;
            if constexpr (std::is_same_v<OutT, half>) {
                output[(size_t)(rowBaseN + r) * channels + ch] = __float2half_rz(outVal);
            } else {
                output[(size_t)(rowBaseN + r) * channels + ch] = outVal;
            }
        }
    }
#endif
}

// SM75+ Tensor Core (m16n8k16 x NT) fused multi-row (9..64) HC down+injection projection
// ROW_TILE in {16, 32} reuses each sW load across 16 or 32 rows (single weight read up to n=32)
// with deterministic split-K=16 last-block epilogue and optional SM90+ PDL.
template <int ROW_TILE, bool PDL>
__global__ __launch_bounds__(128)
void FastllmGemvFp32Fp16HyperProjectTCMultiKernel(
        float * A, const half * __restrict__ downWeight, const half * __restrict__ injectionWeight,
        float * __restrict__ activated, float * __restrict__ injection,
        const float * __restrict__ downBias, const float * __restrict__ injectionBias,
        float * __restrict__ partials, int * __restrict__ arriveCount,
        int n, int m, int downRows, int injectionRows, int groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(ROW_TILE == 16 || ROW_TILE == 32);
    constexpr int NT = ROW_TILE / 8;
    constexpr int ROW_SHIFT = (ROW_TILE == 32) ? 5 : 4;
    constexpr int TILE_ELEMS = 16 * ROW_TILE;
    constexpr int K_STEP = 128;
    constexpr int SPLIT_K = fastllm_hc_tc::ProjectionSplits;
    constexpr int W_BUFS = 2;
#if __CUDA_ARCH__ >= 800
    constexpr int W_STRIDE = K_STEP + 8;
    constexpr int A_BUFS = 1;
    union SharedBuf {
        struct {
            half w[W_BUFS][16][W_STRIDE];
            half a[A_BUFS][ROW_TILE][W_STRIDE];
        } tile;
        float warpSum[4][16][ROW_TILE];
    };
    __shared__ SharedBuf smem;
    __shared__ int sIsLast;
#else
    // On SM75, XOR-swizzled stride=128 keeps ROW_TILE=16 at exactly 16384 B (4 blocks/SM in 64 KB).
    constexpr int W_STRIDE = K_STEP;
    constexpr int A_BUFS = 2;
    union SharedBuf {
        struct {
            half w[W_BUFS][16][W_STRIDE];
            half a[A_BUFS][ROW_TILE][W_STRIDE];
        } tile;
        float warpSum[4][16][16];
        int isLast;
    };
    __shared__ SharedBuf smem;
#endif

    const int mTile = blockIdx.x, sk = blockIdx.y, nTile = blockIdx.z;
    const int rowBaseN = nTile * ROW_TILE;
    if (rowBaseN >= n) return;
    const int rowN = min(ROW_TILE, n - rowBaseN);
    const int tileSlot = mTile * gridDim.z + nTile;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int groupID = lane >> 2, tidInGroup = lane & 3;

    const int downTiles = (downRows + 15) / 16;
    const bool isInjection = (mTile >= downTiles);
    const int localTile = isInjection ? (mTile - downTiles) : mTile;
    const int rowBase = localTile * 16;
    const int maxRows = isInjection ? injectionRows : downRows;
    const half * __restrict__ wBase = isInjection ? injectionWeight : downWeight;

    const int totalSteps = (m + K_STEP - 1) / K_STEP;
    const int stepStart = (totalSteps * sk) / SPLIT_K;
    const int stepEnd = (totalSteps * (sk + 1)) / SPLIT_K;

    auto stageW = [&](int buf, int kBase) {
        constexpr int VECS = (16 * K_STEP) / 8; // 256 -> 2 per thread
#pragma unroll
        for (int idx = tid; idx < VECS; idx += 128) {
            const int r = idx >> 4;
            const int c8idx = idx & 15;
            const int c8 = c8idx * 8;
#if __CUDA_ARCH__ >= 800
            const int sc8 = c8;
#else
            const int sc8 = (c8idx ^ (r & 7)) * 8;
#endif
            if (rowBase + r < maxRows && kBase + c8 < m)
                fastllm_hc_tc::stage_16(&smem.tile.w[buf][r][sc8], wBase + (size_t)(rowBase + r) * m + kBase + c8);
            else
                *reinterpret_cast<uint4 *>(&smem.tile.w[buf][r][sc8]) = make_uint4(0, 0, 0, 0);
        }
        fastllm_hc_tc::commit_group();
    };

    auto loadA = [&](int buf, int kBase) {
        constexpr int A_VECS = (ROW_TILE * K_STEP) / 4; // 512 or 1024
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 128) {
            const int r = idx >> 5;
            const int c4 = (idx & 31) * 4;
            half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
            if (r < rowN && kBase + c4 < m) {
                float4 v;
                const float *aPtr = A + (size_t)(rowBaseN + r) * m + kBase + c4;
                if constexpr (PDL) {
                    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                 : "l"(aPtr) : "memory");
                } else {
                    v = *reinterpret_cast<const float4 *>(aPtr);
                }
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
#if __CUDA_ARCH__ >= 800
            const int sc4 = c4;
#else
            const int sc4 = (((c4 >> 1) ^ ((r & 7) << 2)) << 1);
#endif
            *reinterpret_cast<half2 *>(&smem.tile.a[buf][r][sc4 + 0]) = h0;
            *reinterpret_cast<half2 *>(&smem.tile.a[buf][r][sc4 + 2]) = h1;
        }
    };

    float d0[NT], d1[NT], d2[NT], d3[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        d0[i] = 0.0f; d1[i] = 0.0f; d2[i] = 0.0f; d3[i] = 0.0f;
    }
    const int numSteps = stepEnd - stepStart;
    const int koBase = warp * 32;
    const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;

#if __CUDA_ARCH__ >= 800
    if (stepStart < stepEnd) stageW(0, stepStart * K_STEP);
    if constexpr (PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
#endif
    }
    for (int t = 0; t < numSteps; ++t) {
        const int kBase = (stepStart + t) * K_STEP, cur = t & 1;
        if (t + 1 < numSteps) stageW(cur ^ 1, kBase + K_STEP);
        loadA(0, kBase);
        if (t + 1 < numSteps) fastllm_hc_tc::wait_group<1>();
        else fastllm_hc_tc::wait_group<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int ko = koBase + ks;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.tile.w[cur][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[0][nt * 8 + groupID][ko + tidInGroup * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[0][nt * 8 + groupID][ko + tidInGroup * 2 + 8]);
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        smem.warpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 0] = d0[nt];
        smem.warpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 1] = d1[nt];
        smem.warpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 0] = d2[nt];
        smem.warpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
        const int rLocal = idx >> ROW_SHIFT, tok = idx & (ROW_TILE - 1);
        const float blockVal = smem.warpSum[0][rLocal][tok] + smem.warpSum[1][rLocal][tok] +
                               smem.warpSum[2][rLocal][tok] + smem.warpSum[3][rLocal][tok];
        partials[((size_t)tileSlot * SPLIT_K + sk) * TILE_ELEMS + idx] = blockVal;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) sIsLast = (atomicAdd(&arriveCount[tileSlot], 1) == SPLIT_K - 1) ? 1 : 0;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (sIsLast) {
        if (tid == 0) atomicExch(&arriveCount[tileSlot], 0);
#pragma unroll
        for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
            const int rLocal = idx >> ROW_SHIFT, tok = idx & (ROW_TILE - 1);
            const int outRow = rowBase + rLocal;
            if (outRow < maxRows && tok < rowN) {
                float total = 0.0f;
                const float *tileBase = partials + (size_t)tileSlot * SPLIT_K * TILE_ELEMS + idx;
#pragma unroll
                for (int s = 0; s < SPLIT_K; ++s) {
                    float pv;
                    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(pv) : "l"(tileBase + s * TILE_ELEMS));
                    total += pv;
                }
                const float biasVal = isInjection
                    ? (injectionBias ? __ldg(injectionBias + outRow) : 0.0f)
                    : (downBias ? __ldg(downBias + outRow) : 0.0f);
                const float scaled = (total + biasVal) / (float)groups;
                const float gate = 1.0f / (1.0f + expf(-scaled));
                const int globalTok = rowBaseN + tok;
                if (isInjection) injection[(size_t)globalTok * injectionRows + outRow] = gate * 2.0f;
                else activated[(size_t)globalTok * downRows + outRow] = scaled * gate;
            }
        }
    }
#else
    if (numSteps > 0) {
        stageW(0, stepStart * K_STEP);
        loadA(0, stepStart * K_STEP);
        __syncthreads();
    }
    constexpr int A_ITERS = (ROW_TILE * K_STEP) / (4 * 128); // 4 or 8
    for (int t = 0; t < numSteps; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        uint4 wPref[2];
        half2 aPref0[A_ITERS], aPref1[A_ITERS];
        if (t + 1 < numSteps) {
            const int nkBase = (stepStart + t + 1) * K_STEP;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                wPref[it] = (rowBase + r < maxRows && nkBase + c8 < m)
                    ? *reinterpret_cast<const uint4 *>(wBase + (size_t)(rowBase + r) * m + nkBase + c8)
                    : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * 128;
                const int ar = idx >> 5, ac4 = (idx & 31) * 4;
                if (ar < rowN && nkBase + ac4 < m) {
                    const float4 v = *reinterpret_cast<const float4 *>(A + (size_t)(rowBaseN + ar) * m + nkBase + ac4);
                    aPref0[it] = __float22half2_rn(make_float2(v.x, v.y));
                    aPref1[it] = __float22half2_rn(make_float2(v.z, v.w));
                } else {
                    aPref0[it] = __float22half2_rn(make_float2(0.0f, 0.0f));
                    aPref1[it] = aPref0[it];
                }
            }
        }
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int ko = koBase + ks;
            const int swColW = (((ko + ldCol) >> 3) ^ (ldRow & 7)) << 3;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.tile.w[cur][ldRow][swColW]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
            const int swColA0 = ((((ko >> 1) + tidInGroup) ^ ((groupID & 7) << 2)) << 1);
            const int swColA1 = ((((ko >> 1) + 4 + tidInGroup) ^ ((groupID & 7) << 2)) << 1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[cur][nt * 8 + groupID][swColA0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[cur][nt * 8 + groupID][swColA1]);
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (t + 1 < numSteps) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8idx = idx & 15;
                const int sc8 = (c8idx ^ (r & 7)) * 8;
                *reinterpret_cast<uint4 *>(&smem.tile.w[nxt][r][sc8]) = wPref[it];
            }
#pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                const int idx = tid + it * 128;
                const int ar = idx >> 5, ac4 = (idx & 31) * 4;
                const int sc4 = (((ac4 >> 1) ^ ((ar & 7) << 2)) << 1);
                *reinterpret_cast<half2 *>(&smem.tile.a[nxt][ar][sc4 + 0]) = aPref0[it];
                *reinterpret_cast<half2 *>(&smem.tile.a[nxt][ar][sc4 + 2]) = aPref1[it];
            }
            __syncthreads();
        }
    }

    __syncthreads();
#pragma unroll
    for (int ntPair = 0; ntPair < NT; ntPair += 2) {
        if (ntPair > 0) __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            smem.warpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 0] = d0[ntPair + nt];
            smem.warpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 1] = d1[ntPair + nt];
            smem.warpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 0] = d2[ntPair + nt];
            smem.warpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 1] = d3[ntPair + nt];
        }
        __syncthreads();
#pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int rLocal = idx >> 4, tok = idx & 15;
            const float blockVal = smem.warpSum[0][rLocal][tok] + smem.warpSum[1][rLocal][tok] +
                                   smem.warpSum[2][rLocal][tok] + smem.warpSum[3][rLocal][tok];
            partials[((size_t)tileSlot * SPLIT_K + sk) * TILE_ELEMS + (ntPair >> 1) * 256 + idx] = blockVal;
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) smem.isLast = (atomicAdd(&arriveCount[tileSlot], 1) == SPLIT_K - 1) ? 1 : 0;
    __syncthreads();

    if (smem.isLast) {
        if (tid == 0) atomicExch(&arriveCount[tileSlot], 0);
#pragma unroll
        for (int ntPair = 0; ntPair < NT; ntPair += 2) {
#pragma unroll
            for (int idx = tid; idx < 256; idx += 128) {
                const int rLocal = idx >> 4, tok = (ntPair << 3) + (idx & 15);
                const int outRow = rowBase + rLocal;
                if (outRow < maxRows && tok < rowN) {
                    float total = 0.0f;
                    const float *tileBase = partials + (size_t)tileSlot * SPLIT_K * TILE_ELEMS + (ntPair >> 1) * 256 + idx;
#pragma unroll
                    for (int s = 0; s < SPLIT_K; ++s) {
                        float pv;
                        asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(pv) : "l"(tileBase + s * TILE_ELEMS));
                        total += pv;
                    }
                    const float biasVal = isInjection
                        ? (injectionBias ? __ldg(injectionBias + outRow) : 0.0f)
                        : (downBias ? __ldg(downBias + outRow) : 0.0f);
                    const float scaled = (total + biasVal) / (float)groups;
                    const float gate = 1.0f / (1.0f + expf(-scaled));
                    const int globalTok = rowBaseN + tok;
                    if (isInjection) injection[(size_t)globalTok * injectionRows + outRow] = gate * 2.0f;
                    else activated[(size_t)globalTok * downRows + outRow] = scaled * gate;
                }
            }
        }
    }
#endif
#endif
}


// SM80+ 1-Sync Multi-Stage XOR-Swizzled Tensor Core (m16n8k16) fused HC down+injection
// projection supporting both FP32/FP16 input and FP32/FP16 activated output, tunable SPLIT_K
// (8 = 136 CTAs = 1 wave on 140-SM Blackwell, 16 = 272 CTAs) and SM90+ PDL overlap.
template <int ROW_TILE, typename InT, typename OutActT, int SPLIT_K, int STAGES, bool PDL>
__global__ __launch_bounds__(128)
void FastllmGemvHyperProjectTCV2Kernel(
        const InT * __restrict__ A, const half * __restrict__ downWeight, const half * __restrict__ injectionWeight,
        OutActT * __restrict__ activated, float * __restrict__ injection,
        const float * __restrict__ downBias, const float * __restrict__ injectionBias,
        float * __restrict__ partials, int * __restrict__ arriveCount,
        int n, int m, int downRows, int injectionRows, int groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert((ROW_TILE == 8 || ROW_TILE == 16 || ROW_TILE == 32) && STAGES >= 3 && SPLIT_K >= 1);
    constexpr int NT = ROW_TILE / 8;
    constexpr int ROW_SHIFT = (ROW_TILE == 32) ? 5 : ((ROW_TILE == 16) ? 4 : 3);
    constexpr int TILE_ELEMS = 16 * ROW_TILE;
    constexpr int K_STEP = 128;
    constexpr int INFLIGHT = STAGES - 2;
    union SharedBuf {
        struct {
            __align__(16) half sW[STAGES][16][K_STEP];
            __align__(16) half sA[STAGES][ROW_TILE][K_STEP];
        } stage;
        float sWarpSum[4][16][ROW_TILE];
    };
    __shared__ SharedBuf smem;
    __shared__ int sIsLast;

    const int mTile = blockIdx.x, sk = blockIdx.y, nTile = blockIdx.z;
    const int rowBaseN = nTile * ROW_TILE;
    if (rowBaseN >= n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(ROW_TILE, n - rowBaseN);
    const int tileSlot = mTile * gridDim.z + nTile;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int groupID = lane >> 2, tidInGroup = lane & 3;

    const int downTiles = (downRows + 15) >> 4;
    const bool isInjection = mTile >= downTiles;
    const int rowBase = isInjection ? (mTile - downTiles) * 16 : mTile * 16;
    const int maxRows = isInjection ? injectionRows : downRows;
    const half * __restrict__ wBase = isInjection ? injectionWeight : downWeight;

    const int totalSteps = (m + K_STEP - 1) / K_STEP;
    const int stepStart = (totalSteps * sk) / SPLIT_K;
    const int stepEnd = (totalSteps * (sk + 1)) / SPLIT_K;
    const int numSteps = stepEnd - stepStart;

    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        constexpr int W_VECS = (16 * K_STEP) / 8; // 256
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) * 8;
            const int cs = swz(r, c);
            if (rowBase + r < maxRows && kBase + c < m) {
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[stg][r][cs]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(dst), "l"(wBase + (size_t)(rowBase + r) * m + kBase + c));
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        if constexpr (std::is_same_v<InT, half>) {
            constexpr int A_VECS = (ROW_TILE * K_STEP) / 8;
#pragma unroll
            for (int idx = tid; idx < A_VECS; idx += 128) {
                const int r = idx >> 4;
                const int c = (idx & 15) * 8;
                const int cs = swz(r, c);
                if (r < rowN && kBase + c < m) {
                    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[stg][r][cs]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(dst), "l"(A + (size_t)(rowBaseN + r) * m + kBase + c));
                } else {
                    *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
                }
            }
        } else {
            constexpr int A_VECS = (ROW_TILE * K_STEP) / 4;
#pragma unroll
            for (int idx = tid; idx < A_VECS; idx += 128) {
                const int r = idx >> 5;
                const int c4 = (idx & 31) * 4;
                const int cs = swz(r, c4 & ~7) + (c4 & 7);
                half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
                if (r < rowN && kBase + c4 < m) {
                    float4 v;
                    const float *aPtr = A + (size_t)(rowBaseN + r) * m + kBase + c4;
                    if constexpr (PDL) {
                        asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                     : "l"(aPtr));
                    } else {
                        v = *reinterpret_cast<const float4 *>(aPtr);
                    }
                    h0 = __float22half2_rn(make_float2(v.x, v.y));
                    h1 = __float22half2_rn(make_float2(v.z, v.w));
                }
                *reinterpret_cast<half2 *>(&smem.stage.sA[stg][r][cs + 0]) = h0;
                *reinterpret_cast<half2 *>(&smem.stage.sA[stg][r][cs + 2]) = h1;
            }
        }
    };

    const int preload = min(INFLIGHT, numSteps);
    if (preload > 0) {
        issueW(0, stepStart);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, stepStart);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        for (int s = 1; s < preload; ++s) {
            issueW(s, stepStart + s);
            issueA(s, stepStart + s);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }

    float d0[NT], d1[NT], d2[NT], d3[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        d0[nt] = 0.0f; d1[nt] = 0.0f; d2[nt] = 0.0f; d3[nt] = 0.0f;
    }
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int t = 0; t < numSteps; ++t) {
        const int cur = t % STAGES;
        if (t + preload < numSteps) {
            const int nxt = (t + preload) % STAGES;
            issueW(nxt, stepStart + t + preload);
            issueA(nxt, stepStart + t + preload);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 3;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kOff = (warp * 2 + ks) * 16;
            const uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int ar = nt * 8 + aRow;
                const uint32_t saddrB = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[cur][ar][swz(ar, kOff + aCol)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(saddrB));
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        smem.sWarpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 0] = d0[nt];
        smem.sWarpSum[warp][groupID    ][nt * 8 + tidInGroup * 2 + 1] = d1[nt];
        smem.sWarpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 0] = d2[nt];
        smem.sWarpSum[warp][groupID + 8][nt * 8 + tidInGroup * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
        const int rLocal = idx >> ROW_SHIFT, tok = idx & (ROW_TILE - 1);
        const float blockVal = smem.sWarpSum[0][rLocal][tok] + smem.sWarpSum[1][rLocal][tok] +
                               smem.sWarpSum[2][rLocal][tok] + smem.sWarpSum[3][rLocal][tok];
        partials[((size_t)tileSlot * SPLIT_K + sk) * TILE_ELEMS + idx] = blockVal;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) sIsLast = (atomicAdd(&arriveCount[tileSlot], 1) == SPLIT_K - 1) ? 1 : 0;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (sIsLast) {
        if (tid == 0) atomicExch(&arriveCount[tileSlot], 0);
#pragma unroll
        for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
            const int rLocal = idx >> ROW_SHIFT, tok = idx & (ROW_TILE - 1);
            const int outRow = rowBase + rLocal;
            if (outRow < maxRows && tok < rowN) {
                float total = 0.0f;
                const float *tileBase = partials + (size_t)tileSlot * SPLIT_K * TILE_ELEMS + idx;
#pragma unroll
                for (int s = 0; s < SPLIT_K; ++s) {
                    float pv;
                    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(pv) : "l"(tileBase + s * TILE_ELEMS));
                    total += pv;
                }
                const float biasVal = isInjection
                    ? (injectionBias ? __ldg(injectionBias + outRow) : 0.0f)
                    : (downBias ? __ldg(downBias + outRow) : 0.0f);
                const float scaled = (total + biasVal) / (float)groups;
                const float gate = 1.0f / (1.0f + expf(-scaled));
                const int globalTok = rowBaseN + tok;
                if (isInjection) {
                    injection[(size_t)globalTok * injectionRows + outRow] = gate * 2.0f;
                } else {
                    const float actVal = scaled * gate;
                    if constexpr (std::is_same_v<OutActT, half>)
                        activated[(size_t)globalTok * downRows + outRow] = __float2half_rn(actVal);
                    else
                        activated[(size_t)globalTok * downRows + outRow] = actVal;
                }
            }
        }
    }
#endif
}

// SM80+ 4-Warp 1-Sync Multi-Stage XOR-Swizzled Tensor Core (m16n8k16) HC up-projection + 4-group mix.
// 1 warp per group (g=0..3) owns all K=0..rank with K_STEP=64 (4 stages for RT<=16, 3 stages for RT=32),
// eliminating cross-warp kh reduction, bank conflicts, and FP32->FP16 overhead when InT=half.
template <int ROW_TILE, typename InT, typename OutT, int STAGES, bool PDL>
__global__ __launch_bounds__(128)
void FastllmQwen4HyperMixTCV2Kernel(
        const float * __restrict__ normalized, const InT * __restrict__ lowRank,
        const half * __restrict__ upWeight, OutT * __restrict__ output,
        int n, int rank, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert((ROW_TILE == 8 || ROW_TILE == 16 || ROW_TILE == 32) && STAGES >= 3);
    constexpr int NT = ROW_TILE / 8;
    constexpr int K_STEP = 64;
    constexpr int INFLIGHT = STAGES - 2;
    union SharedBuf {
        struct {
            __align__(16) half sW[STAGES][4][16][K_STEP];
            __align__(16) half sB[STAGES][ROW_TILE][K_STEP];
        } stage;
        float logits[4][16][ROW_TILE + 1];
    };
    __shared__ SharedBuf smem;

    const int tid = threadIdx.x;
    const int g = tid >> 5;
    const int lane = tid & 31;
    const int chBase = blockIdx.x * 16;
    const int rowBaseN = blockIdx.y * ROW_TILE;
    if (chBase >= channels || rowBaseN >= n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(ROW_TILE, n - rowBaseN);
    const int groupID = lane >> 2, tidInGroup = lane & 3;
    const int numTiles = (rank + K_STEP - 1) / K_STEP;

    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        const int rowBase = g * channels + chBase;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 3;
            const int c = (idx & 7) * 8;
            const int cs = swz(r, c);
            if (chBase + r < channels && kBase + c < rank) {
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[stg][g][r][cs]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(dst), "l"(upWeight + (size_t)(rowBase + r) * rank + kBase + c));
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][g][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

    auto issueB = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        if constexpr (std::is_same_v<InT, half>) {
            constexpr int B_VECS = (ROW_TILE * K_STEP) / 8; // 64, 128, 256
#pragma unroll
            for (int idx = tid; idx < B_VECS; idx += 128) {
                const int r = idx >> 3;
                const int c = (idx & 7) * 8;
                const int cs = swz(r, c);
                if (r < rowN && kBase + c < rank) {
                    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sB[stg][r][cs]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                                 :: "r"(dst), "l"(lowRank + (size_t)(rowBaseN + r) * rank + kBase + c));
                } else {
                    *reinterpret_cast<int4 *>(&smem.stage.sB[stg][r][cs]) = {0, 0, 0, 0};
                }
            }
        } else {
            constexpr int B_VECS = (ROW_TILE * K_STEP) / 4; // 128, 256, 512
#pragma unroll
            for (int idx = tid; idx < B_VECS; idx += 128) {
                const int r = idx >> 4;
                const int c4 = (idx & 15) * 4;
                const int cs = swz(r, c4 & ~7) + (c4 & 7);
                half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
                if (r < rowN && kBase + c4 < rank) {
                    float4 v;
                    const float *lrPtr = lowRank + (size_t)(rowBaseN + r) * rank + kBase + c4;
                    if constexpr (PDL) {
                        asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                                     : "l"(lrPtr) : "memory");
                    } else {
                        v = *reinterpret_cast<const float4 *>(lrPtr);
                    }
                    h0 = __float22half2_rn(make_float2(v.x, v.y));
                    h1 = __float22half2_rn(make_float2(v.z, v.w));
                }
                *reinterpret_cast<half2 *>(&smem.stage.sB[stg][r][cs + 0]) = h0;
                *reinterpret_cast<half2 *>(&smem.stage.sB[stg][r][cs + 2]) = h1;
            }
        }
    };

    const int preload = min(INFLIGHT, numTiles);
    if (preload > 0) {
        issueW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueB(0, 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        for (int s = 1; s < preload; ++s) {
            issueW(s, s);
            issueB(s, s);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }

    float d0[NT], d1[NT], d2[NT], d3[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        d0[nt] = 0.0f; d1[nt] = 0.0f; d2[nt] = 0.0f; d3[nt] = 0.0f;
    }
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int t = 0; t < numTiles; ++t) {
        const int cur = t % STAGES;
        if (t + preload < numTiles) {
            const int nxt = (t + preload) % STAGES;
            issueW(nxt, t + preload);
            issueB(nxt, t + preload);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 3;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kOff = ks * 16;
            const uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][g][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            fastllm_hc_tc::ldmatrix_x4(a0, a1, a2, a3, saddrA);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int ar = nt * 8 + aRow;
                const uint32_t saddrB = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sB[cur][ar][swz(ar, kOff + aCol)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(saddrB));
                fastllm_hc_tc::mma_m16n8k16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        smem.logits[g][groupID    ][nt * 8 + tidInGroup * 2 + 0] = d0[nt];
        smem.logits[g][groupID    ][nt * 8 + tidInGroup * 2 + 1] = d1[nt];
        smem.logits[g][groupID + 8][nt * 8 + tidInGroup * 2 + 0] = d2[nt];
        smem.logits[g][groupID + 8][nt * 8 + tidInGroup * 2 + 1] = d3[nt];
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    const int cLocal = tid & 15;
    const int ch = chBase + cLocal;
    if (ch < channels) {
#pragma unroll
        for (int r = tid >> 4; r < rowN; r += 8) {
            const float g0 = 1.0f / (1.0f + expf(-smem.logits[0][cLocal][r]));
            const float g1 = 1.0f / (1.0f + expf(-smem.logits[1][cLocal][r]));
            const float g2 = 1.0f / (1.0f + expf(-smem.logits[2][cLocal][r]));
            const float g3 = 1.0f / (1.0f + expf(-smem.logits[3][cLocal][r]));
            const float * __restrict__ normRow = normalized + (size_t)(rowBaseN + r) * 4 * channels;
            float mixed = __ldg(&normRow[ch]) * g0;
            mixed = fmaf(__ldg(&normRow[(size_t)channels + ch]), g1, mixed);
            mixed = fmaf(__ldg(&normRow[(size_t)2 * channels + ch]), g2, mixed);
            mixed = fmaf(__ldg(&normRow[(size_t)3 * channels + ch]), g3, mixed);
            const float outVal = mixed * 0.25f;
            if constexpr (std::is_same_v<OutT, half>) {
                output[(size_t)(rowBaseN + r) * channels + ch] = __float2half_rz(outVal);
            } else {
                output[(size_t)(rowBaseN + r) * channels + ch] = outVal;
            }
        }
    }
#endif
}


#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
static bool Qwen4HyperProjectSupportsPdl() {
    if (FastllmCudaRuntimeArch() < 90) return false;
    static thread_local int previous = -1;
    static thread_local bool supported = false;
    const int device = FastllmCudaGetDevice();
    if (device != previous) {
        cudaFuncAttributes attr{};
        const auto rc = cudaFuncGetAttributes(&attr, FastllmGemvFp32Fp16HyperProjectCpAsyncKernel<true>);
        supported = rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
        if (rc != cudaSuccess) cudaGetLastError();
        previous = device;
    }
    return supported;
}
#endif
