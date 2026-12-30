#pragma once
#include "dot.cuh"
#include "matrix.h"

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

// Compact the two range masks entirely on device. Each warp emits the
// count followed by the exceptional indices in increasing order.
__global__ void ListExceptions(const unsigned *badW, const unsigned *badX, int m, int n,
                               unsigned *rows, unsigned *cols) {
    int lane = threadIdx.x & 31;
    bool weight = threadIdx.x < 32;
    const unsigned *mask = weight ? badW : badX;
    unsigned *list = weight ? rows : cols;
    int size = weight ? m : n, total = 0;
    for (int base = 0; base < size; base += 1024) {
        int i = base + lane * 32;
        unsigned bits = i < size ? mask[i >> 5] : 0;
        int pos = __popc(bits);
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int prev = __shfl_up_sync(~0u, pos, offset);
            if (lane >= offset) pos += prev;
        }
        int end = total + pos + 1;
        total += __shfl_sync(~0u, pos, 31);
        for (; bits; bits &= bits - 1) list[end - __popc(bits)] = i + __ffs(bits) - 1;
    }
    if (!lane) *list = total;
}

// One warp recomputes 4 exceptional vectors against 8 consecutive ones.
// Preserve dot()'s exact lane-wise FMA order and reduction. The row pass
// owns intersections, so each GEMM result is overwritten at most once.
__global__ void RepairProjection(float *src, int m, int n, const unsigned *badW,
                                 const unsigned *rows, const unsigned *cols,
                                 const BF *w, const BF *x, int k, int pitch) {
    constexpr int N = 4, M = 8;
    int lane = threadIdx.x & 31;
    int nr = *rows, nc = *cols;
    int nx = (n + M - 1) / M, nw = (m + M - 1) / M;
    int rowJobs = (nr + N - 1) / N * nx;
    int jobs = rowJobs + (nc + N - 1) / N * nw;
    for (int job = (blockIdx.x * blockDim.x + threadIdx.x) / 32; job < jobs; job += gridDim.x * blockDim.x / 32) {
        bool weight = job < rowJobs;
        int count = weight ? nr : nc, width = weight ? nx : nw;
        int tile = weight ? job : job - rowJobs;
        // Bound the set of exceptional vectors competing for L2.
        int groups = (count + N - 1) / N;
        int first = tile / (16 * width) * 16;
        int span = min(16, groups - first);
        int inner = tile - first * width;
        int start = inner / span * M;
        int group = first + inner % span;

        int limit = weight ? n : m;
        const BF *a = weight ? w : x, *b = weight ? x : w;
        int lda = weight ? k : pitch, ldb = weight ? pitch : k;
        int idx[N];
#pragma unroll
        for (int r = 0; r < N; ++r) idx[r] = (weight ? rows : cols)[min(group * N + r + 1, count)];
        float sum[N][M] = {};
        for (int z = lane * 8; z < k; z += 256) {
            Vec8 u[N];
#pragma unroll
            for (int r = 0; r < N; ++r) u[r] = *reinterpret_cast<const Vec8 *>(a + idx[r] * lda + z);
#pragma unroll
            for (int i = 0; i < M; ++i) {
                Vec8 v = *reinterpret_cast<const Vec8 *>(b + min(limit - 1, start + i) * ldb + z);
#pragma unroll
                for (int r = 0; r < N; ++r) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) sum[r][i] = fmaf(float(u[r].a[p]), float(v.a[p]), sum[r][i]);
                }
            }
        }
        unsigned skip = weight ? 0 : badW[start >> 5];
#pragma unroll
        for (int i = 0; i < M; ++i) {
#pragma unroll
            for (int r = 0; r < N; ++r) {
                float s = warpSum(sum[r][i]);
                int v = start + i;
                if (!lane && v < limit && group * N + r < count && !(skip & (1u << (v & 31))))
                    src[weight ? v * m + idx[r] : idx[r] * m + v] = s;
            }
        }
    }
}

template <class T>
__global__ void FromFloat(const float *src, int m, T *dst, int ld, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * 4;
#pragma unroll
    for (int b = 0; b < 4; ++b)
        if (i < m && j + b < n) dst[(j + b) * ld + i] = T(src[(j + b) * m + i]);
}

// SM7x: reuse converted BF16 values across both output channels and tokens.
// The lane assignment, FMA chain and shuffle order match dotRows exactly.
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

// SM7x has no BF16 cuBLAS GEMM. Reuse the decode dot product, including
// BF16 I/O, FP32 FMA and the same warp reduction. No unpacked weight cache.
template <int N, int Dim, class T>
__global__ void PrefillGemv(int rows, const BF *w, const BF *x, T *out, int lhs, int dst) {
    int row = rowId();
    if (row >= rows) return;
    int start = blockIdx.y * N;
    dotRows<N, Dim>(w + row * Dim, x + start * lhs, lhs, out + start * dst + row, dst);
}


} // namespace fastllm::mistral5
