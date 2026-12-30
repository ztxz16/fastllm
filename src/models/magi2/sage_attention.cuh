// SageAttention 2 style sparse GQA, specialized for MAGI-2. Q/K are
// symmetric INT8, probabilities and V are E4M3. All softmax state is FP32.
// Inspired by https://github.com/thu-ml/SageAttention (Apache-2.0).
// The kernel consumes FastMAGI2's adaptive page indices, never a dense mask.
#pragma once
#include "device.cuh"
#include "math.cuh"

namespace fastllm::magi2 {
namespace {
__device__ float quadMax(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
__device__ float quadSum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}
__device__ unsigned packInt(const float *x, float mul) {
    unsigned a = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        a |= (unsigned(__float2int_rn(x[i] * mul)) & 255u) << (8 * i);
    return a;
}
__device__ unsigned fp8(float a, float b, float c, float d) {
#if __CUDA_ARCH__ >= 890
    unsigned p;
    asm("{ .reg .b16 lo,hi; cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;"
        " cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3; mov.b32 %0, {lo,hi}; }"
        : "=r"(p)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return p;
#else
    asm("trap;");
    return 0;
#endif
}
__device__ void dotI(int *z, const unsigned *a, unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y));
}
__device__ void dotF(float *z, const unsigned *a, unsigned x, unsigned y) {
#if __CUDA_ARCH__ >= 890
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y));
#else
    asm("trap;");
#endif
}

// Reduce over the entire sequence once per shared KV head.
__global__ void partialStats(const B *k, const B *v, int stride, int n, float2 *stats) {
    int d = threadIdx.x;
    float sum = 0, maxv = 0;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        sum += float(k[size_t(i) * stride + d]);
        maxv = fmaxf(maxv, fabsf(float(v[size_t(i) * stride + d])));
    }
    stats[blockIdx.x * 128 + d] = {sum, maxv};
}
__global__ void finishStats(const float2 *stats, int count, int n, float *mean, float *vs) {
    float sum = 0, maxv = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        auto p = stats[i * 128 + blockIdx.x];
        sum += p.x;
        maxv = fmaxf(maxv, p.y);
    }
    sum = blockSum(sum);
    maxv = blockMax256(maxv);
    if (!threadIdx.x) {
        mean[blockIdx.x] = sum / n;
        vs[blockIdx.x] = fmaxf(1.e-12f, maxv / 448.f);
    }
}

// Permute K so two adjacent m16n8 output fragments pack directly into
// the four consecutive bytes of a PV operand, without any warp exchange.
__device__ int keyRow(int r) {
    return (r & ~15) + (r & 6) * 2 + ((r & 8) >> 2) + (r & 1);
}

__global__ void packKV(const B *k, const B *v, int stride, int n, const float *mean, const float *vs, float *ks,
                       uint4 *packed) {
    __shared__ float x[64][132];
    int t = threadIdx.x, d = t % 128, start = blockIdx.x * 64;
    float amax = 0;
    for (int r = t / 128; r < 64; r += 2) {
        float val = start + r < n ? float(k[size_t(start + r) * stride + d]) - mean[d] : 0;
        x[r][d] = val;
        amax = fmaxf(amax, fabsf(val));
    }
    float scale = fmaxf(blockMax256(amax) / 127.f, 1.e-12f);
    if (!t)
        ks[blockIdx.x] = scale;
    // Each 64-token tile holds 512 uint4 K fragments followed by
    // 512 transposed V fragments, in lane order for m16n8k32.
    auto dst = packed + size_t(blockIdx.x) * 1024;
#pragma unroll
    for (int i = t; i < 512; i += 256) {
        int r = (i / 128) * 16 + (i / 4) % 8, j = (i / 32 % 4) * 32 + i % 4 * 4;
        auto a = x[keyRow(r)] + j, b = x[keyRow(r + 8)] + j;
        dst[i] = make_uint4(packInt(a, 1.f / scale), packInt(a + 16, 1.f / scale), packInt(b, 1.f / scale),
                            packInt(b + 16, 1.f / scale));
    }
    __syncthreads();
    for (int r = t / 128; r < 64; r += 2)
        x[r][d] = start + r < n ? float(v[size_t(start + r) * stride + d]) / vs[d] : 0;
    __syncthreads();
#pragma unroll
    for (int i = t; i < 512; i += 256) {
        int c = (i / 64) * 16 + (i / 4) % 8, j = (i / 32 % 2) * 32 + i % 4 * 4;
        auto pack = [&](int r, int f) { return fp8(x[r][f], x[r + 1][f], x[r + 2][f], x[r + 3][f]); };
        dst[i + 512] = make_uint4(pack(j, c), pack(j + 16, c), pack(j, c + 8), pack(j + 16, c + 8));
    }
}

__device__ void stageKV(uint4 *s, const uint4 *packed, int id) {
#pragma unroll
    for (int i = 0; i < 1024; i += 256) {
        int j = threadIdx.x + i;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(s + j))),
                     "l"(packed + size_t(id) * 1024 + j)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ __launch_bounds__(256, 2) void sagePages(const B *q, int stride, B *out, float *lse, int heads,
                                                    int firstHead, int n, int pages, int keep, const int *indices,
                                                    const VideoSample *samples, const uint4 *packed,
                                                    const float *mean, const float *vs, const float *ks) {
    using flashinfer::math::ptx_exp2;
    constexpr float scale = flashinfer::math::log2e / 11.313708499f;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int row = blockIdx.x, h = firstHead + blockIdx.z;
    int offset = blockIdx.z * gridDim.x + row;
    int base = row * 128 + warp * 16 + lane / 4;
    auto list = indices + offset * pages;
    VideoSample sample = samples[offset];
    __shared__ uint4 buf[2][1024];
    int id = list[0] * 2;
    stageKV(buf[0], packed, id);
    // Keep one row scale per Q and undo K centering in the final log2 LSE.
    // The shift cancels in softmax but matters for MAGI-2's learned sink.
    unsigned qa[4][4];
    float qs[2], corr[2];
#pragma unroll
    for (int m = 0; m < 2; m++) {
        const B *src = q + size_t(base + m * 8) * stride + h * 128;
        float amax = 0, dot = 0, f[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int d = j * 16 + (lane % 4) * 4 + i;
                float x = float(src[d]);
                f[j][i] = x;
                amax = fmaxf(fabsf(x), amax);
                dot += x * mean[d];
            }
        }
        float sc = fmaxf(quadMax(amax) / 127.f, 1.e-12f);
        qs[m] = sc * scale;
        corr[m] = quadSum(dot) * scale;
#pragma unroll
        for (int j = 0; j < 8; j++)
            qa[j / 2][(j % 2) * 2 + m] = packInt(f[j], 1.f / sc);
    }

    float o[16][4] = {}, maximum[2] = {-INFINITY, -INFINITY}, denom[2] = {};
    // Two 64-key tiles per page. The last page may be shorter than half.
    int iters = pages * 2 - ((n - 1) % 128 < 64);
#pragma unroll 1
    for (int it = 0; it < iters; it++) {
        const auto tile = buf[it & 1];
        float ksc = ks[id], bias = (it * 64 >= sample.begin && it < keep * 2) ? sample.bias * scale : 0;
        bool last = it + 1 == iters;
        if (!last) {
            id = list[(it + 1) / 2] * 2 + ((it + 1) & 1);
            stageKV(buf[(it + 1) & 1], packed, id);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int a[4] = {}, b[4] = {};
#pragma unroll
            for (int l = 0; l < 4; l++) {
                uint4 f = tile[(j * 4 + l) * 32 + lane];
                dotI(a, qa[l], f.x, f.y);
                dotI(b, qa[l], f.z, f.w);
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                s[j * 2][r] = float(a[r]) * (qs[r / 2] * ksc) + bias;
                s[j * 2 + 1][r] = float(b[r]) * (qs[r / 2] * ksc) + bias;
            }
        }
        if (last) {
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++)
                    if (id * 64 + keyRow(j * 8 + (lane % 4) * 2 + r % 2) >= n)
                        s[j][r] = -INFINITY;
        }
        float alpha[2];
#pragma unroll
        for (int m = 0; m < 2; m++) {
            float peak = maximum[m];
#pragma unroll
            for (int j = 0; j < 8; j++)
                peak = fmaxf(peak, fmaxf(s[j][2 * m], s[j][2 * m + 1]));
            peak = quadMax(peak);
            alpha[m] = ptx_exp2(maximum[m] - peak);
            maximum[m] = peak;
            float add = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float a = ptx_exp2(s[j][2 * m] - peak), b = ptx_exp2(s[j][2 * m + 1] - peak);
                s[j][2 * m] = a * 256.f;
                s[j][2 * m + 1] = b * 256.f;
                add += a + b;
            }
            denom[m] = denom[m] * alpha[m] + add;
        }
        // Scale probabilities by 256 for FP8 range. Accumulate each
        // 64-key partial separately before the FP32 online update.
        unsigned p[2][4];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int m = 0; m < 2; m++)
                p[j / 2][j % 2 * 2 + m] =
                    fp8(s[j * 2][2 * m], s[j * 2][2 * m + 1], s[j * 2 + 1][2 * m], s[j * 2 + 1][2 * m + 1]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float a[4] = {}, b[4] = {};
#pragma unroll
            for (int l = 0; l < 2; l++) {
                auto f = tile[512 + (j * 2 + l) * 32 + lane];
                dotF(a, p[l], f.x, f.y);
                dotF(b, p[l], f.z, f.w);
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                o[j * 2][r] = o[j * 2][r] * alpha[r / 2] + a[r];
                o[j * 2 + 1][r] = o[j * 2 + 1][r] * alpha[r / 2] + b[r];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 2; m++) {
        int t = base + m * 8;
        float sum = quadSum(denom[m]);
        if (lane % 4 == 0)
            lse[t * heads + h] = maximum[m] + log2f(sum) + corr[m];
        auto dest = out + (size_t(t) * heads + h) * 128;
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int d = j * 8 + (lane % 4) * 2 + r;
                dest[d] = B(o[j][2 * m + r] * (1.f / 256.f / sum) * vs[d]);
            }
    }
}

struct SageGroup {
    static constexpr int statBlocks = 2048;
    const int n, tiles;
    Buf<float2> temp;
    Buf<uint4> packed;
    Buf<float> stats;
    explicit SageGroup(int n) : n(n), tiles((n + 63) / 64) {
        require(supportsSageAttention(), "--sage-attention requires a build and GPU targeting SM89 or newer");
        temp = Buf<float2>(statBlocks * 128);
        packed = Buf<uint4>(size_t(tiles) * 1024);
        stats = Buf<float>(tiles + 256);
    }
    void prepare(const B *k, const B *v, int stride) {
        partialStats<<<statBlocks, 128>>>(k, v, stride, n, temp.p);
        finishStats<<<128, 256>>>(temp.p, statBlocks, n, stats.p, stats.p + 128);
        packKV<<<tiles, 256>>>(k, v, stride, n, stats.p, stats.p + 128, stats.p + 256, packed.p);
        GPU(cudaGetLastError());
    }
    void run(const B *q, int stride, B *o, float *lse, int heads, int h, int rows,
             const VideoSelector &selector) {
        sagePages<<<dim3(rows, 1, 8), 256>>>(q, stride, o, lse, heads, h, n, selector.pages, selector.plan.keep,
                                             selector.indices.p, selector.samples.p, packed.p, stats.p,
                                             stats.p + 128, stats.p + 256);
        GPU(cudaGetLastError());
    }
};
} // namespace
} // namespace fastllm::magi2
