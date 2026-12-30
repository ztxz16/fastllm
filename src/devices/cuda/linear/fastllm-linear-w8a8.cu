// Dynamic per-token activations and the standard INT8_PERCHANNEL row layout.
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-w8a8.h"
#include <cuda_bf16.h>
#include "packed-int8-mma.cuh"

namespace {
using B = __nv_bfloat16;
constexpr int Threads = 256;

__global__ void quantizeRows(const B *x, int8_t *scratch, int k) {
    const int tid = threadIdx.x;
    x += size_t(blockIdx.x) * k;
    int8_t *q = scratch + size_t(blockIdx.x) * (k + 8);
    __shared__ float peaks[Threads / 32];
    __shared__ int sums[Threads / 32];
    float peak = 0.f;
    for (int i = tid; i < k; i += Threads) peak = fmaxf(peak, fabsf(float(x[i])));
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (tid % 32 == 0) peaks[tid / 32] = peak;
    __syncthreads();
    peak = peaks[tid % (Threads / 32)];
    for (int d = Threads / 64; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const float inv = peak > 0.f ? __fdiv_rn(127.f, peak) : 0.f;
    int sum = 0;
    for (int i = tid; i < k; i += Threads) {
        const int value = __float2int_rn(float(x[i]) * inv);
        q[i] = value;
        sum += value;
    }
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (tid % 32 == 0) sums[tid / 32] = sum;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int i = 0; i < Threads / 32; ++i) total += sums[i];
        *reinterpret_cast<float *>(q + k) = __fdiv_rn(peak, 127.f);
        *reinterpret_cast<int *>(q + k + 4) = total;
    }
}

__device__ void storeResult(const int8_t *q, const uint8_t *w, const float *bias, B *y,
                            int row, int col, int k, int n, int dot) {
    q += size_t(row) * (k + 8) + k;
    w += size_t(col) * (k + 8) + k;
    const float sx = *reinterpret_cast<const float *>(q);
    const int sum = *reinterpret_cast<const int *>(q + 4);
    const auto meta = *reinterpret_cast<const float2 *>(w);
    const float v = (sx * meta.y) * float(dot) + (meta.x + 128.f * meta.y) * (sx * sum);
    y[size_t(row) * n + col] = B(v + (bias ? bias[col] : 0.f));
}

// Shift unsigned codes by -128 in registers. The affine correction is zero
// for symmetric weights. No repacked copy of the matrix is needed.
__global__ void matvec(const int8_t *q, const uint8_t *w, const float *bias, B *y, int n, int k) {
    int row = blockIdx.y, col = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    if (col >= n) return;
    const int *a = reinterpret_cast<const int *>(q + size_t(row) * (k + 8));
    const int *b = reinterpret_cast<const int *>(w + size_t(col) * (k + 8));
    int dot = 0;
    for (int i = threadIdx.x % 32; i < k / 4; i += 32) {
        dot = fastllm::cuda::packed::signedDot4(a[i], int(b[i] ^ 0x80808080u), dot);
    }
    for (int d = 16; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d);
    if (threadIdx.x % 32 == 0) storeResult(q, w, bias, y, row, col, k, n, dot);
}

// Each warp shares two A and two B fragments over a 16 by 16 output tile.
__global__ void matmul(const int8_t *q, const uint8_t *w, const float *bias, B *y, int m, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int r = blockIdx.y * 16 + lane / 4;
    const int c = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (c >= n) return;
    int acc[2][2][2] = {};
    for (int p = lane % 4 * 4; p < k; p += 16) {
        int a[2], b[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            int row = r + t * 8, col = c + lane / 4 + t * 8;
            a[t] = row < m ? *reinterpret_cast<const int *>(q + size_t(row) * (k + 8) + p) : 0;
            b[t] = col < n ? int(*reinterpret_cast<const int *>(w + size_t(col) * (k + 8) + p) ^ 0x80808080u) : 0;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                fastllm::cuda::packed::mmaInt8(acc[i][j][0], acc[i][j][1], a[i], b[j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = r + i * 8, col = c + lane % 4 * 2 + j / 2 * 8 + j % 2;
            if (row < m && col < n) storeResult(q, w, bias, y, row, col, k, n, acc[i][j / 2][j % 2]);
        }
    }
}
}

bool FastllmCudaInt8PerChannelLinear(const fastllm::Data &input, const fastllm::Data &weight,
                                    const fastllm::Data &bias, fastllm::Data &output) {
    using namespace fastllm;
    if (weight.dims.size() != 2 || input.dims.empty() || weight.dataType != INT8_PERCHANNEL ||
        input.dataType != BFLOAT16 || output.dataType != BFLOAT16) return false;
    const int k = weight.dims[1], n = weight.dims[0];
    if (k <= 0 || k > 65536 || k % 16 || n <= 0 || input.dims.back() != k ||
        (!bias.dims.empty() && (bias.dataType != FLOAT32 || bias.Count(0) != n))) return false;
    const int rows = input.Count(0) / k;
    if (rows == 0) return true;
    const int chunk = std::min({rows, 65535, (32 << 20) / (k + 8)});
    const auto *x = static_cast<const B *>(input.cudaData);
    const auto *w = static_cast<const uint8_t *>(weight.cudaData);
    const auto *b = bias.dims.empty() ? nullptr : static_cast<const float *>(bias.cudaData);
    auto *y = static_cast<B *>(output.cudaData);
    auto *q = static_cast<int8_t *>(FastllmCudaMalloc(size_t(chunk) * (k + 8)));
    const int arch = FastllmCudaRuntimeArch();
    for (int off = 0; off < rows; off += chunk) {
        int m = std::min(chunk, rows - off);
        quantizeRows<<<m, Threads>>>(x + size_t(off) * k, q, k);
        if (m <= 4 || arch < 75)
            matvec<<<dim3((n + 7) / 8, m), Threads>>>(q, w, b, y + size_t(off) * n, n, k);
        else
            matmul<<<dim3((n + 63) / 64, (m + 15) / 16), 128>>>(q, w, b, y + size_t(off) * n, m, n, k);
    }
    FastllmCudaFree(q);
    return true;
}
