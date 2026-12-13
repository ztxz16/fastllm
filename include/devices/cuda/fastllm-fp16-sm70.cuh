#pragma once
// Native SM70 (Volta) HMMA m8n8k4 skinny-M FP16 GEMM (M <= 32).
// Computes Y[M, N] = X[M, K] * W[N, K]^T (+ bias) (+ Y if AddTo),
// with FP32 Tensor Core accumulation, coalesced row-major FP16 weight reads
// (zero weight repacking), in-register FP32->FP16 input conversion when InT == float,
// and caller-owned SplitKWorkspace (graph-safe counters + stream-safe scratch).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace fastllm { namespace fp16sm70 {

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
__device__ __forceinline__ void Mma884(float (&d)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                   "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

template <typename InT>
__device__ __forceinline__ uint4 LoadInput8Half(const InT * __restrict__ ptr) {
    if constexpr (std::is_same_v<InT, half>) {
        return __ldg(reinterpret_cast<const uint4 *>(ptr));
    } else {
        const float4 f0 = __ldg(reinterpret_cast<const float4 *>(ptr));
        const float4 f1 = __ldg(reinterpret_cast<const float4 *>(ptr + 4));
        const half2 h0 = __float22half2_rn(make_float2(f0.x, f0.y));
        const half2 h1 = __float22half2_rn(make_float2(f0.z, f0.w));
        const half2 h2 = __float22half2_rn(make_float2(f1.x, f1.y));
        const half2 h3 = __float22half2_rn(make_float2(f1.z, f1.w));
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t *>(&h0);
        out.y = *reinterpret_cast<const uint32_t *>(&h1);
        out.z = *reinterpret_cast<const uint32_t *>(&h2);
        out.w = *reinterpret_cast<const uint32_t *>(&h3);
        return out;
    }
}

template <typename OutT, bool AddTo>
__device__ __forceinline__ void StoreOutputElem(OutT * __restrict__ out,
                                                const OutT * __restrict__ bias,
                                                int row, int col, int N, float val) {
    if (bias) {
        if constexpr (std::is_same_v<OutT, half>) val += __half2float(__ldg(bias + col));
        else val += __ldg(bias + col);
    }
    const size_t idx = size_t(row) * N + col;
    if constexpr (AddTo) {
        if constexpr (std::is_same_v<OutT, half>) out[idx] = __float2half_rn(val + __half2float(out[idx]));
        else out[idx] = val + out[idx];
    } else {
        if constexpr (std::is_same_v<OutT, half>) out[idx] = __float2half_rn(val);
        else out[idx] = val;
    }
}

template <int MWarps, int KWarps, int SplitK, typename InT, typename Store>
__device__ __forceinline__ void MWarpFp16Project(const InT * __restrict__ X,
        const half * __restrict__ W, float * __restrict__ partials, int * __restrict__ counters,
        int M, int K, int N, Store store) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr int kTotalWarps = MWarps * KWarps;
    constexpr int kThreads = kTotalWarps * 32;
    constexpr int kTileFloats = MWarps * 64;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mWarp = (MWarps == 1) ? 0 : (warp % MWarps);
    const int kWarp = (MWarps == 1) ? warp : (warp / MWarps);
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) | ((lane & 16) >> 2);

    const int colBase = blockIdx.x * 8;
    const int col = colBase + r;
    const half * __restrict__ wRow = W + size_t(col < N ? col : 0) * K;
    const int rowIdx = mWarp * 8 + r;
    const bool validRow = (rowIdx < M);
    const InT * __restrict__ xRow = validRow ? (X + size_t(rowIdx) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int totalKParts = SplitK * KWarps;
    const int gKWarp = blockIdx.y * KWarps + kWarp;
    const int perPart = totalSteps / totalKParts;
    const int rem = totalSteps % totalKParts;
    const int stepBegin = gKWarp * perPart + (gKWarp < rem ? gKWarp : rem);
    const int stepEnd = stepBegin + perPart + (gKWarp < rem ? 1 : 0);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int s = stepBegin;
    for (; s + 1 < stepEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + kOff0));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + kOff1));
        uint4 a0 = make_uint4(0, 0, 0, 0);
        uint4 a1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            a0 = LoadInput8Half(xRow + kOff0);
            a1 = LoadInput8Half(xRow + kOff1);
        }
        Mma884(acc, a0.x, a0.y, w0.x, w0.y);
        Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        Mma884(acc, a1.x, a1.y, w1.x, w1.y);
        Mma884(acc, a1.z, a1.w, w1.z, w1.w);
    }
    for (; s < stepEnd; ++s) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 w = __ldg(reinterpret_cast<const uint4 *>(wRow + kOff));
        uint4 a = make_uint4(0, 0, 0, 0);
        if (validRow) a = LoadInput8Half(xRow + kOff);
        Mma884(acc, a.x, a.y, w.x, w.y);
        Mma884(acc, a.z, a.w, w.z, w.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }

    if constexpr (KWarps == 1 && SplitK == 1) {
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = mWarp * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                const int outCol = colBase + cc;
                if (rr < M && outCol < N) {
                    store(rr, outCol, acc[i]);
                }
            }
        }
        return;
    }

    __shared__ float smem[KWarps][kTileFloats];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][mWarp * 64 + rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();

    const int totalOut = M * 8;
    if constexpr (SplitK == 1) {
        for (int idx = tid; idx < totalOut; idx += kThreads) {
            const int row = idx >> 3;
            const int cc = idx & 7;
            const int outCol = colBase + cc;
            if (outCol < N) {
                float sum = 0.0f;
#pragma unroll
                for (int kw = 0; kw < KWarps; ++kw) sum += smem[kw][idx];
                store(row, outCol, sum);
            }
        }
    } else {
        float *myPartial = partials + (size_t(blockIdx.x) * SplitK + blockIdx.y) * kTileFloats;
        for (int idx = tid; idx < totalOut; idx += kThreads) {
            float sum = 0.0f;
#pragma unroll
            for (int kw = 0; kw < KWarps; ++kw) sum += smem[kw][idx];
            myPartial[idx] = sum;
        }
        __threadfence();
        __syncthreads();
        __shared__ int isLast;
        if (tid == 0) {
            const int prev = atomicAdd(&counters[blockIdx.x], 1);
            isLast = (prev == SplitK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (isLast) {
            const float *basePartial = partials + size_t(blockIdx.x) * SplitK * kTileFloats;
            for (int idx = tid; idx < totalOut; idx += kThreads) {
                const int row = idx >> 3;
                const int cc = idx & 7;
                const int outCol = colBase + cc;
                if (outCol < N) {
                    float sum = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < SplitK; ++sp) sum += basePartial[size_t(sp) * kTileFloats + idx];
                    store(row, outCol, sum);
                }
            }
            __syncthreads();
            if (tid == 0) counters[blockIdx.x] = 0;
        }
    }
#endif
}

template <int MWarps, int KWarps, int SplitK, typename InT, typename OutT, bool AddTo>
__global__ __launch_bounds__(MWarps * KWarps * 32)
void MWarpFp16Kernel(const InT * __restrict__ X,
                     const half * __restrict__ W,
                     OutT * __restrict__ Y,
                     const OutT * __restrict__ bias,
                     float * __restrict__ partials,
                     int * __restrict__ counters,
                     int M, int K, int N) {
    MWarpFp16Project<MWarps, KWarps, SplitK>(X, W, partials, counters, M, K, N,
        [=](int row, int col, float value) {
            StoreOutputElem<OutT, AddTo>(Y, bias, row, col, N, value);
        });
}

template <typename OutT, bool AddTo>
__device__ __forceinline__ void StoreOutputPair(OutT * __restrict__ out,
                                                const OutT * __restrict__ bias,
                                                int row, int col, int N,
                                                float v0, float v1) {
    if (bias) {
        if constexpr (std::is_same_v<OutT, half>) {
            v0 += __half2float(__ldg(bias + col));
            v1 += __half2float(__ldg(bias + col + 1));
        } else {
            v0 += __ldg(bias + col);
            v1 += __ldg(bias + col + 1);
        }
    }
    const size_t idx = size_t(row) * N + col;
    if constexpr (AddTo) {
        if constexpr (std::is_same_v<OutT, half>) {
            const half2 cur = *reinterpret_cast<const half2 *>(out + idx);
            const float2 cf = __half22float2(cur);
            *reinterpret_cast<half2 *>(out + idx) = __float22half2_rn(make_float2(v0 + cf.x, v1 + cf.y));
        } else {
            const float2 cur = *reinterpret_cast<const float2 *>(out + idx);
            *reinterpret_cast<float2 *>(out + idx) = make_float2(v0 + cur.x, v1 + cur.y);
        }
    } else {
        if constexpr (std::is_same_v<OutT, half>) {
            *reinterpret_cast<half2 *>(out + idx) = __float22half2_rn(make_float2(v0, v1));
        } else {
            *reinterpret_cast<float2 *>(out + idx) = make_float2(v0, v1);
        }
    }
}

template <int MWarps, int KWarps, int SplitK, typename InT, typename OutT, bool AddTo>
__global__ __launch_bounds__(MWarps * KWarps * 32)
void MWarpFp16NT2Kernel(const InT * __restrict__ X,
                        const half * __restrict__ W,
                        OutT * __restrict__ Y,
                        const OutT * __restrict__ bias,
                        float * __restrict__ partials,
                        int * __restrict__ counters,
                        int M, int K, int N) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr int kTotalWarps = MWarps * KWarps;
    constexpr int kThreads = kTotalWarps * 32;
    constexpr int kCols = 16;
    constexpr int kTileFloats = MWarps * 8 * kCols;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mWarp = warp / KWarps;
    const int kWarp = warp - mWarp * KWarps;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) | ((lane & 16) >> 2);

    const int colBase = blockIdx.x * kCols;
    const int col0 = colBase + r;
    const int col1 = colBase + 8 + r;
    const half * __restrict__ wRow0 = W + size_t(col0 < N ? col0 : 0) * K;
    const half * __restrict__ wRow1 = W + size_t(col1 < N ? col1 : 0) * K;
    const int rowIdx = mWarp * 8 + r;
    const bool validRow = (rowIdx < M);
    const InT * __restrict__ xRow = validRow ? (X + size_t(rowIdx) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int totalKParts = SplitK * KWarps;
    const int gKWarp = blockIdx.y * KWarps + kWarp;
    const int perPart = totalSteps / totalKParts;
    const int rem = totalSteps - perPart * totalKParts;
    const int stepBegin = gKWarp * perPart + (gKWarp < rem ? gKWarp : rem);
    const int stepEnd = stepBegin + perPart + (gKWarp < rem ? 1 : 0);

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int s = stepBegin;
    for (; s + 1 < stepEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 w00 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + kOff0));
        const uint4 w01 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + kOff1));
        const uint4 w10 = __ldg(reinterpret_cast<const uint4 *>(wRow1 + kOff0));
        const uint4 w11 = __ldg(reinterpret_cast<const uint4 *>(wRow1 + kOff1));
        uint4 x0 = make_uint4(0, 0, 0, 0);
        uint4 x1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            x0 = LoadInput8Half(xRow + kOff0);
            x1 = LoadInput8Half(xRow + kOff1);
        }
        Mma884(acc0, x0.x, x0.y, w00.x, w00.y);
        Mma884(acc0, x0.z, x0.w, w00.z, w00.w);
        Mma884(acc0, x1.x, x1.y, w01.x, w01.y);
        Mma884(acc0, x1.z, x1.w, w01.z, w01.w);
        Mma884(acc1, x0.x, x0.y, w10.x, w10.y);
        Mma884(acc1, x0.z, x0.w, w10.z, w10.w);
        Mma884(acc1, x1.x, x1.y, w11.x, w11.y);
        Mma884(acc1, x1.z, x1.w, w11.z, w11.w);
    }
    if (s < stepEnd) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + kOff));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow1 + kOff));
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (validRow) xv = LoadInput8Half(xRow + kOff);
        Mma884(acc0, xv.x, xv.y, w0.x, w0.y);
        Mma884(acc0, xv.z, xv.w, w0.z, w0.w);
        Mma884(acc1, xv.x, xv.y, w1.x, w1.y);
        Mma884(acc1, xv.z, xv.w, w1.z, w1.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
    }

    if constexpr (KWarps == 1 && SplitK == 1) {
        if (qp == 0) {
            const int rBase = mWarp * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
            const int cBase = ((lane >> 1) & 1) << 1;
            const int cb0 = colBase + cBase;
            const int cb1 = colBase + 8 + cBase;
            if (rBase < M) {
                if (cb0 + 1 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase, cb0, N, acc0[0], acc0[1]);
                if (cb0 + 5 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase, cb0 + 4, N, acc0[4], acc0[5]);
                if (cb1 + 1 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase, cb1, N, acc1[0], acc1[1]);
                if (cb1 + 5 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase, cb1 + 4, N, acc1[4], acc1[5]);
            }
            if (rBase + 2 < M) {
                if (cb0 + 1 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase + 2, cb0, N, acc0[2], acc0[3]);
                if (cb0 + 5 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase + 2, cb0 + 4, N, acc0[6], acc0[7]);
                if (cb1 + 1 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase + 2, cb1, N, acc1[2], acc1[3]);
                if (cb1 + 5 < N) StoreOutputPair<OutT, AddTo>(Y, bias, rBase + 2, cb1 + 4, N, acc1[6], acc1[7]);
            }
        }
        return;
    }

    __shared__ float smem[KWarps][kTileFloats];
    if (qp == 0) {
        const int r0 = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int c0 = ((lane >> 1) & 1) << 1;
        float *myBuf = &smem[kWarp][mWarp * 8 * kCols];
        myBuf[r0 * kCols + c0 + 0] = acc0[0];
        myBuf[r0 * kCols + c0 + 1] = acc0[1];
        myBuf[(r0 + 2) * kCols + c0 + 0] = acc0[2];
        myBuf[(r0 + 2) * kCols + c0 + 1] = acc0[3];
        myBuf[r0 * kCols + c0 + 4] = acc0[4];
        myBuf[r0 * kCols + c0 + 5] = acc0[5];
        myBuf[(r0 + 2) * kCols + c0 + 4] = acc0[6];
        myBuf[(r0 + 2) * kCols + c0 + 5] = acc0[7];
        myBuf[r0 * kCols + 8 + c0 + 0] = acc1[0];
        myBuf[r0 * kCols + 8 + c0 + 1] = acc1[1];
        myBuf[(r0 + 2) * kCols + 8 + c0 + 0] = acc1[2];
        myBuf[(r0 + 2) * kCols + 8 + c0 + 1] = acc1[3];
        myBuf[r0 * kCols + 8 + c0 + 4] = acc1[4];
        myBuf[r0 * kCols + 8 + c0 + 5] = acc1[5];
        myBuf[(r0 + 2) * kCols + 8 + c0 + 4] = acc1[6];
        myBuf[(r0 + 2) * kCols + 8 + c0 + 5] = acc1[7];
    }
    __syncthreads();

    const int totalOut = M * kCols;
    if constexpr (SplitK == 1) {
        for (int idx = tid * 2; idx < totalOut; idx += kThreads * 2) {
            const int row = idx >> 4;
            const int cc = idx & 15;
            const int outCol = colBase + cc;
            if (outCol + 1 < N) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int kw = 0; kw < KWarps; ++kw) {
                    s0 += smem[kw][idx];
                    s1 += smem[kw][idx + 1];
                }
                StoreOutputPair<OutT, AddTo>(Y, bias, row, outCol, N, s0, s1);
            }
        }
    } else {
        float *myPartial = partials + (size_t(blockIdx.x) * SplitK + blockIdx.y) * kTileFloats;
        for (int idx = tid; idx < totalOut; idx += kThreads) {
            float sum = 0.0f;
#pragma unroll
            for (int kw = 0; kw < KWarps; ++kw) sum += smem[kw][idx];
            myPartial[idx] = sum;
        }
        __threadfence();
        __syncthreads();
        __shared__ int isLast;
        if (tid == 0) {
            const int prev = atomicAdd(&counters[blockIdx.x], 1);
            isLast = (prev == SplitK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (isLast) {
            const float *basePartial = partials + size_t(blockIdx.x) * SplitK * kTileFloats;
            for (int idx = tid * 2; idx < totalOut; idx += kThreads * 2) {
                const int row = idx >> 4;
                const int cc = idx & 15;
                const int outCol = colBase + cc;
                if (outCol + 1 < N) {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < SplitK; ++sp) {
                        const float2 pv = *reinterpret_cast<const float2 *>(basePartial + size_t(sp) * kTileFloats + idx);
                        s0 += pv.x;
                        s1 += pv.y;
                    }
                    StoreOutputPair<OutT, AddTo>(Y, bias, row, outCol, N, s0, s1);
                }
            }
            __syncthreads();
            if (tid == 0) counters[blockIdx.x] = 0;
        }
    }
#endif
}

inline bool IsSm70BinaryReady(int device) {
    static constexpr int kMaxDevs = 16;
    static std::atomic<int8_t> cached[kMaxDevs]{};
    if (device < 0 || device >= kMaxDevs) return false;
    int8_t v = cached[device].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
    cudaDeviceProp prop{};
    bool ok = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major == 7 && prop.minor == 0;
    if (ok) {
        cudaFuncAttributes attr{};
        const cudaError_t st = cudaFuncGetAttributes(&attr, MWarpFp16Kernel<1, 4, 1, half, half, false>);
        ok = (st == cudaSuccess && attr.binaryVersion == attr.ptxVersion &&
              (attr.binaryVersion == 70 || attr.binaryVersion == 75 || attr.binaryVersion == 89 || attr.binaryVersion == 120));
        if (st != cudaSuccess) cudaGetLastError();
    }
    cached[device].store(ok ? int8_t(1) : int8_t(-1), std::memory_order_release);
    return ok;
}

inline bool ShouldUseShape(int M, int K, int N, bool inputIsFloat) {
    if (M <= 8) {
        if (N == 640 && K == 2048) return false;
        return true;
    }
    if (M <= 16) {
        if (N <= 512 && K >= 512) return true;
        if (N == 1024 && K >= 1024) return true;
        if (N <= 8192 && K <= 256) return true;
        if (N == 2048 && (K <= 512 || K >= 2048)) return true;
        if (N == 4608 && K == 2048) return true;
        if (inputIsFloat && N <= 2048) return true;
        return false;
    }
    // M = 17..32
    if (N <= 512 && K >= 1024) return true;
    if (N <= 8192 && K <= 256) return true;
    if (N <= 2048 && K <= 512) return true;
    if (inputIsFloat && N <= 1024 && K <= 2048) return true;
    return false;
}

template <int N>
inline constexpr std::integral_constant<int, N> TileDim{};

// prepareSplitK(tiles, splits, tileFloats, partialsOut, countersOut) -> bool
template <typename InT, typename OutT, bool AddTo, typename PrepareSplitKFn>
inline bool TryLaunchWithWorkspace(const InT *X, const half *W, OutT *Y, const OutT *bias,
                                   int M, int K, int N, int device, cudaStream_t stream,
                                   PrepareSplitKFn &&prepareSplitK) {
    if (!X || !W || !Y || M < 1 || M > 32 || N < 8 || (N & 7) != 0 || K < 128 || (K & 63) != 0)
        return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15) != 0 || (reinterpret_cast<uintptr_t>(W) & 15) != 0)
        return false;
    if (!ShouldUseShape(M, K, N, std::is_same_v<InT, float>))
        return false;
    const uintptr_t xp = reinterpret_cast<uintptr_t>(X);
    const uintptr_t wp = reinterpret_cast<uintptr_t>(W);
    const uintptr_t yp = reinterpret_cast<uintptr_t>(Y);
    const size_t xBytes = size_t(M) * K * sizeof(InT);
    const size_t wBytes = size_t(N) * K * sizeof(half);
    const size_t yBytes = size_t(M) * N * sizeof(OutT);
    if ((yp < xp + xBytes && xp < yp + yBytes) || (yp < wp + wBytes && wp < yp + yBytes))
        return false;
    if (!IsSm70BinaryReady(device)) return false;

    const int nTiles = N >> 3;
    const int kSteps = K >> 5;
    const int mWarps = (M + 7) >> 3;
    const bool yPairAligned = (reinterpret_cast<uintptr_t>(Y) & (2 * sizeof(OutT) - 1)) == 0;

    auto withMWarps = [&](auto &launch, auto k, auto splits) {
        switch (mWarps) {
        case 1: return launch(TileDim<1>, k, splits);
        case 2: return launch(TileDim<2>, k, splits);
        case 3: return launch(TileDim<3>, k, splits);
        default: return launch(TileDim<4>, k, splits);
        }
    };

    // Two adjacent output tiles share input loads and use paired stores.
    if (yPairAligned && (N & 15) == 0) {
        auto launchNT2 = [&](auto mwTag, auto kwTag, auto skTag) -> bool {
            constexpr int MW = decltype(mwTag)::value;
            constexpr int KW = decltype(kwTag)::value;
            constexpr int SK = decltype(skTag)::value;
            float *partials = nullptr;
            int *counters = nullptr;
            if constexpr (SK > 1) {
                if (!prepareSplitK(N >> 4, SK, MW * 128, partials, counters)) return false;
            }
            const dim3 grid(N >> 4, SK);
            const dim3 block(MW * KW * 32);
            MWarpFp16NT2Kernel<MW, KW, SK, InT, OutT, AddTo><<<grid, block, 0, stream>>>(
                X, W, Y, bias, partials, counters, M, K, N);
            return cudaPeekAtLastError() == cudaSuccess;
        };
        if (K <= 256 && N >= 4096) {
            if (withMWarps(launchNT2, TileDim<1>, TileDim<1>)) return true;
        } else if (mWarps == 1) {
            if (N >= 32768 && K >= 1024 && launchNT2(TileDim<1>, TileDim<8>, TileDim<1>)) return true;
            if (N == 9216 && K == 2048 && launchNT2(TileDim<1>, TileDim<4>, TileDim<1>)) return true;
        } else if (mWarps == 2) {
            if (N == 256 && K >= 1024 && launchNT2(TileDim<2>, TileDim<2>, TileDim<4>)) return true;
            if (((N == 1024 && K >= 1024) || ((N == 2048 || N == 4608) && K == 2048)) &&
                launchNT2(TileDim<2>, TileDim<4>, TileDim<1>)) return true;
        }
    }
    const int tileFloats = mWarps * 64;

    int splitK = 1;
    int kWarps = 1;
    if (nTiles <= 40 && kSteps >= 128) {
        splitK = 8;
        kWarps = (mWarps <= 2) ? 2 : 1;
    } else if (nTiles <= 40 && kSteps >= 64) {
        splitK = (mWarps == 1) ? 8 : 4;
        kWarps = (mWarps == 1) ? 2 : 1;
    } else if (nTiles <= 80 && kSteps >= 64) {
        splitK = 4;
        kWarps = (mWarps <= 2) ? 2 : 1;
    } else if (nTiles <= 128 && kSteps >= 64) {
        splitK = 2;
        kWarps = (mWarps <= 2) ? 2 : 1;
    } else if (nTiles <= 256 && kSteps >= 128) {
        kWarps = (mWarps == 1) ? 8 : ((mWarps == 2) ? 4 : 2);
    } else if (kSteps <= 8) {
        kWarps = (mWarps == 1) ? 2 : 1;
    } else {
        kWarps = (mWarps == 1) ? 4 : ((mWarps == 2) ? 2 : 1);
    }

    float *partials = nullptr;
    int *counters = nullptr;
    if (splitK > 1) {
        if (!prepareSplitK(nTiles, splitK, tileFloats, partials, counters)) {
            splitK = 1;
            kWarps = (mWarps == 1) ? ((kSteps >= 32) ? 8 : 4) : ((mWarps == 2) ? 2 : 1);
        }
    }

    auto dispatch = [&](auto mwTag, auto kwTag, auto skTag) {
        constexpr int MW = decltype(mwTag)::value;
        constexpr int KW = decltype(kwTag)::value;
        constexpr int SK = decltype(skTag)::value;
        MWarpFp16Kernel<MW, KW, SK, InT, OutT, AddTo>
            <<<dim3(nTiles, SK), MW * KW * 32, 0, stream>>>(X, W, Y, bias, partials, counters, M, K, N);
    };

    if (splitK == 8) {
        if (kWarps == 2) withMWarps(dispatch, TileDim<2>, TileDim<8>);
        else withMWarps(dispatch, TileDim<1>, TileDim<8>);
    } else if (splitK == 4) {
        if (kWarps == 2) withMWarps(dispatch, TileDim<2>, TileDim<4>);
        else withMWarps(dispatch, TileDim<1>, TileDim<4>);
    } else if (splitK == 2) {
        if (kWarps == 2) withMWarps(dispatch, TileDim<2>, TileDim<2>);
        else withMWarps(dispatch, TileDim<1>, TileDim<2>);
    } else {
        if (kWarps == 8 && mWarps == 1) dispatch(TileDim<1>, TileDim<8>, TileDim<1>);
        else if (kWarps == 4 && mWarps <= 2) {
            if (mWarps == 1) dispatch(TileDim<1>, TileDim<4>, TileDim<1>);
            else dispatch(TileDim<2>, TileDim<4>, TileDim<1>);
        } else if (kWarps == 2) withMWarps(dispatch, TileDim<2>, TileDim<1>);
        else withMWarps(dispatch, TileDim<1>, TileDim<1>);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

} } // namespace fastllm::fp16sm70
