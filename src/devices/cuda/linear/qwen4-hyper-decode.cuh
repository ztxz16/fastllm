#pragma once

// General single-token fused HC up-projection + 4-group weighted mix.
// Each warp computes all 4 group logits for 1 output channel using 128-bit weight
// loads and warp-shuffle reductions (zero shared memory, zero block barriers).
template <int WARPS_PER_BLOCK, typename OutT = float>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmQwen4HyperMixGeneralDecodeKernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const half * __restrict__ weight, OutT * __restrict__ output,
        int rank, int channels) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ch = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (ch >= channels) return;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const half * __restrict__ w0 = weight + (size_t)ch * rank;
    const half * __restrict__ w1 = weight + (size_t)(channels + ch) * rank;
    const half * __restrict__ w2 = weight + (size_t)(2 * channels + ch) * rank;
    const half * __restrict__ w3 = weight + (size_t)(3 * channels + ch) * rank;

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
