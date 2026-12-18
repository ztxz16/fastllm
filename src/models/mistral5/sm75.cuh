#pragma once

#include "kernels.cuh"
#include "storage.cuh"
#include <cublas_v2.h>

namespace fastllm::mistral5 {

// Power-of-two shifts preserve BF16 significands in the normal FP16 range.
// If a row cannot be represented exactly, recompute that row from BF16.
template <int LogScale>
__global__ void EncodeHalf(const BF *src, int pitch, half *dst, int k, unsigned *bad) {
    int row = blockIdx.y;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= k) return;
    Vec8 r = *reinterpret_cast<const Vec8 *>(src + row * pitch + i);
    union alignas(16) {
        unsigned short data[8];
        uint4 bits;
    } v;
    bool miss = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = float(r.a[j]) * float(1 << LogScale);
        half h = __float2half_rn(x);
        v.data[j] = __half_as_ushort(h);
        miss |= x != float(h);
    }
    *reinterpret_cast<uint4 *>(dst + row * k + i) = v.bits;
    if (miss) atomicOr(bad + (row >> 5), 1u << (row & 31));
}

// Fast case writes a full warp of columns. On range exceptions, tile a
// handful of affected outputs over the same K slice, preserving both the
// lane-wise FMA order and the final warp reduction of the BF16 reference.
template <class T>
__global__ void FromFloat(const float *src, int m, T *dst, int ld, const unsigned *badW, const unsigned *badX,
                          const BF *w, const BF *x, int k, int pitch, int cols) {
    constexpr int N = 4;
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * N;
    if ((i & ~31) >= m) return;
    int lane = threadIdx.x & 31;
    unsigned mask = badW[i >> 5];
    unsigned bad = (badX[j >> 5] >> (j & 31)) & 15u;
#pragma unroll
    for (int b = 0; b < N; ++b) {
        if (j + b < cols && i < m && !(mask & (1u << lane)) && !(bad & (1u << b)))
            dst[(j + b) * ld + i] = T(src[(j + b) * m + i]);
    }
    if (mask) {
        while (mask) {
            int row = (i & ~31) + __ffs(mask) - 1;
            float sum[N] = {};
            for (int a = lane * 8; a < k; a += 256) {
                Vec8 u = *reinterpret_cast<const Vec8 *>(w + row * k + a);
#pragma unroll
                for (int b = 0; b < N; ++b) {
                    Vec8 v = *reinterpret_cast<const Vec8 *>(x + min(cols - 1, j + b) * pitch + a);
#pragma unroll
                    for (int p = 0; p < 8; ++p) sum[b] = fmaf(float(u.a[p]), float(v.a[p]), sum[b]);
                }
            }
#pragma unroll
            for (int b = 0; b < N; ++b) {
                float value = warpSum(sum[b]);
                if (!lane && j + b < cols) dst[(j + b) * ld + row] = T(value);
            }
            mask &= mask - 1;
        }
    }
    // Reuse weight vectors across exceptional token rows. Accumulate
    // the same eight products per lane as the scalar reference.
    while (bad) {
        int col = j + __ffs(bad) - 1;
        if (col >= cols) break;
        bad &= bad - 1;
        int other = bad ? j + __ffs(bad) - 1 : cols;
        if (other < cols) bad &= bad - 1;
        for (int row = (i & ~31); row < min((i & ~31) + 32, m); row += 8) {
            float sum[2][8] = {};
            for (int a = lane * 8; a < k; a += 256) {
                Vec8 v = *reinterpret_cast<const Vec8 *>(x + col * pitch + a);
                Vec8 t = *reinterpret_cast<const Vec8 *>(x + min(other, cols - 1) * pitch + a);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    Vec8 u = *reinterpret_cast<const Vec8 *>(w + (row + b) * k + a);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        sum[0][b] = fmaf(float(u.a[p]), float(v.a[p]), sum[0][b]);
                        if (other < cols) sum[1][b] = fmaf(float(u.a[p]), float(t.a[p]), sum[1][b]);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                float value = warpSum(sum[0][b]);
                if (!lane) dst[col * ld + row + b] = T(value);
                if (other < cols) {
                    float value = warpSum(sum[1][b]);
                    if (!lane) dst[other * ld + row + b] = T(value);
                }
            }
        }
    }
}

// SM75: reuse converted BF16 values across both output channels and tokens.
// The lane assignment, FMA chain and shuffle order match dotRows exactly.
constexpr int TileN = 8, TileM = 4;
template <int K, class T>
__device__ __forceinline__ void projectTile(const BF *weight, const BF *x, int pitch, T *y, int ld) {
    float acc[TileM][TileN] = {};
    int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int k = lane * 8; k < K; k += 256) {
        Vec8 a[TileM];
#pragma unroll
        for (int r = 0; r < TileM; ++r) a[r] = *reinterpret_cast<const Vec8 *>(weight + r * K + k);
#pragma unroll
        for (int j = 0; j < TileN; ++j) {
            Vec8 b = *reinterpret_cast<const Vec8 *>(x + j * pitch + k);
#pragma unroll
            for (int r = 0; r < TileM; ++r) {
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[r][j] = fmaf(float(a[r].a[t]), float(b.a[t]), acc[r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < TileM; ++r) {
#pragma unroll
        for (int j = 0; j < TileN; ++j) {
            float v = warpSum(acc[r][j]);
            if (!lane) y[j * ld + r] = T(v);
        }
    }
}

template <int Dim, class T>
__global__ void ProjectMatrix(int rows, const BF *w, const BF *x, int stride, T *out, int ld) {
    int r = rowId() * TileM, i = blockIdx.y * TileN;
    if (r < rows) projectTile<Dim>(w + r * Dim, x + i * stride, stride, out + i * ld + r, ld);
}

template <int Dim, class T>
inline void tiled(int n, int rows, const BF *w, const BF *x, int stride, T *out, int ld, cudaStream_t s) {
    dim3 grid((rows + TileM * 4 - 1) / (TileM * 4), n / TileN);
    ProjectMatrix<Dim><<<grid, 128, 0, s>>>(rows, w, x, stride, out, ld);
}

struct MatrixEngine {
    cublasHandle_t h = nullptr;
    cudaStream_t stream = nullptr;
    half *a = nullptr, *b = nullptr;
    float *c = nullptr;
    unsigned *bad = nullptr;
    static constexpr int Elements = 12 << 20, Out = 6 << 20;
    static constexpr int MaxCols = 8192, MaxRows = 24576;
    static constexpr int RowWords = MaxRows / 32, ColWords = MaxCols / 32;

    static bool eligible(int n, int rows) { return n >= 128 && rows % 8 == 0; }

    void init(Storage &gpu, cudaStream_t s) {
        stream = s;
        require(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && cublasSetStream(h, s) == CUBLAS_STATUS_SUCCESS &&
                    cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) == CUBLAS_STATUS_SUCCESS,
                "SM75 prefill cuBLAS setup failed");
        a = gpu.make<half>(2 * Elements);
        b = a + Elements;
        c = gpu.make<float>(Out);
        bad = gpu.make<unsigned>(RowWords + ColWords);
    }
    void close() {
        if (h) cublasDestroy(h);
        h = nullptr;
    }

    template <class T>
    void run(int n, int m, int k, const BF *weights, const BF *x, int pitch, T *dst, int ld) const {
        const float alpha = 1.f / (1 << 19), beta = 0.f;
        for (int j = 0; j < n;) {
            int cols = std::min(std::min(n - j, MaxCols), (Elements / k) / 128 * 128);
            int step = std::min(std::min(Elements / k, MaxRows), Out / cols) / 128 * 128;
            check(cudaMemsetAsync(bad + RowWords, 0, ColWords * sizeof(unsigned), stream));
            EncodeHalf<6><<<dim3((k + 1023) / 1024, cols), 128, 0, stream>>>(x + j * pitch, pitch, b, k, bad + RowWords);
            for (int i = 0; i < m; i += step) {
                int rows = std::min(step, m - i);
                check(cudaMemsetAsync(bad, 0, RowWords * sizeof(unsigned), stream));
                EncodeHalf<13><<<dim3((k + 1023) / 1024, rows), 128, 0, stream>>>(weights + i * k, k, a, k, bad);
                auto err =
                    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, k, &alpha, a, CUDA_R_16F, k, b, CUDA_R_16F, k,
                                 &beta, c, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                require(err == CUBLAS_STATUS_SUCCESS, "SM75 dense GEMM failed");
                FromFloat<<<dim3((rows + 127) / 128, (cols + 3) / 4), 128, 0, stream>>>(
                    c, rows, dst + j * ld + i, ld, bad, bad + RowWords, weights + i * k, x + j * pitch, k, pitch, cols);
            }
            j += cols;
        }
    }

    // TP callers give both ranks a whole number of token tiles.
    template <int K, class T>
    void project(int n, int rows, const BF *weight, const BF *x, int pitch, T *out, int ld) const {
        if (eligible(n, rows))
            run(n, rows, K, weight, x, pitch, out, ld);
        else
            tiled<K>(n, rows, weight, x, pitch, out, ld, stream);
    }
};
} // namespace fastllm::mistral5
