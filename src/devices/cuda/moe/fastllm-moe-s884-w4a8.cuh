// SM89 routed NVFP4 prefill. Read the same S884 weights as FP16 decode.
#pragma once

namespace sm89_w4a8 {
constexpr int Rows = 64;

#if CUDART_VERSION >= 12000 && !defined(CUDA_NO_TENSOR_CORE)
// Quantize E2M1 * block_scale / 8 to E4M3, ties to even. The common /8
// keeps 6 * 448 in range. Undo it with the per-tile factor after the MMA.
// Use a 1 KiB table to cover small and subnormal scales without clipping.
struct WeightTable {
    uint2 values[128];
    // E4M3 magnitudes in units of 2^-9.
    static constexpr int units(int e) {
        return e < 8 ? e : (8 + (e & 7)) << ((e >> 3) - 1);
    }
    constexpr WeightTable() : values{} {
        constexpr int twice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int i = 0; i < 128; ++i) {
            int b = 0;
            for (int j = 1; j < 8; ++j) {
                const int target = units(i) * twice[j];
                while (b < 126 && target + (b & 1) > (units(b) + units(b + 1)) * 8) ++b;
                (j < 4 ? values[i].x : values[i].y) |= unsigned(b) << (8 * (j & 3));
            }
        }
    }
};
__device__ const WeightTable weightTable{};

// When Compact is false, K==512 quantizes W13 FP16 output in place (1024 B/row).
// When Compact is true, K==512 writes out-of-place at 544 B/row (35.6 MiB at 65536 routes)
// so both mid and N-sliced W2 outputs stay L2-resident on SM89.
template<int K, bool Compact = false>
constexpr int PackedStride = ((K == 512 && !Compact) ? 2 * K : K + 32) / sizeof(uint2);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
__device__ __forceinline__ uint4 LdCsU4(const uint4 *src) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
    return v;
}

__device__ __forceinline__ unsigned LdCsU32(const unsigned *src) {
    unsigned v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(src));
    return v;
}

__device__ __forceinline__ uint2 LdEvictLastU2(const uint2 *src) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(src), "l"(policy));
    return v;
}

__device__ __forceinline__ void StEvictLastU2(uint2 *dst, uint2 v) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "l"(policy) : "memory");
}
#endif

template<int K, bool Compact = false>
__global__ void Quantize(const half *input, uint2 *packed, const int *ids = nullptr, const int *offsets = nullptr,
                         int *positions = nullptr, int *order = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
    constexpr int Threads = K / 8;
    constexpr int Stride = PackedStride<K, Compact>;
    const int tid = threadIdx.x;
    const uint4 v = (K == 2048 || Compact)
        ? LdCsU4(reinterpret_cast<const uint4 *>(input) + size_t(blockIdx.x) * Threads + tid)
        : reinterpret_cast<const uint4 *>(input)[size_t(blockIdx.x) * Threads + tid];
    if constexpr (K == 2048) {
        // The CTA owns exactly one token and its eight top-k routes.
        if (tid < 8) {
            const int route = blockIdx.x * 8 + tid;
            const int pos = offsets[ids[route]] + positions[route];
            positions[route] = pos;
            order[pos] = blockIdx.x;
        }
    }
    half2 pair[4];
    memcpy(pair, &v, sizeof(v));
    half2 hi = __hmax2(__habs2(pair[0]), __habs2(pair[1]));
    half2 lo = __hmax2(__habs2(pair[2]), __habs2(pair[3]));
    hi = __hmax2(hi, lo);
    float peak = float(__hmax(__low2half(hi), __high2half(hi)));
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    __shared__ float peaks[Threads / 32];
    if (!(tid & 31)) peaks[tid / 32] = peak;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Threads / 32; ++i) peak = fmaxf(peak, peaks[i]);
    uint2 *row = packed + size_t(blockIdx.x) * Stride;
    if (!tid) *reinterpret_cast<float *>(row + Threads) = peak * (1.f / 448.f);
    const float inv = peak > 0 ? 448.f / peak : 0.f;
    // A packed word holds the even nibbles followed by the odd ones.
    // Match the activation order once per token instead of shuffling weights.
    half x[8];
    memcpy(x, &v, sizeof(v));
    unsigned short p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = (j & 1) * 4 + (j >> 1);
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p[j]) : "f"(float(x[i + 2]) * inv), "f"(float(x[i]) * inv));
    }
    uint2 out;
    memcpy(&out, p, sizeof(out));
    if constexpr (K == 2048 || Compact) StEvictLastU2(row + tid, out);
    else row[tid] = out;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
__device__ __forceinline__ uint2 expand(unsigned v, unsigned s) {
    const uint2 t = __ldg(weightTable.values + s);
    const unsigned a = __byte_perm(t.x, t.y, v);
    const unsigned b = __byte_perm(t.x, t.y, v >> 16);
    const unsigned sign0 = __byte_perm(v, 0, 0x1100);
    const unsigned sign1 = __byte_perm(v, 0, 0x3322);
    return make_uint2(a | (sign0 & 0x80008000u) | ((sign0 << 4) & 0x00800080u),
                      b | (sign1 & 0x80008000u) | ((sign1 << 4) & 0x00800080u));
}

__device__ __forceinline__ void dot(float *d, uint2 x, uint2 y, uint2 w) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(x.x), "r"(y.x), "r"(x.y), "r"(y.y), "r"(w.x), "r"(w.y));
}
#endif

// Two pairs of gate/up warps (128 threads) share L1 input loads and stream
// one-shot weights with ld.global.cs so quantized activations stay hot in L2.
__global__ __launch_bounds__(128)
void ProjectGate2Pair(const uint2 *__restrict__ input, half *__restrict__ output, uint8_t *const *table,
                      const S884RouteTile *tiles, const int *order) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
    constexpr int K = 2048, N = 1024, Out = 512;
    constexpr int Stride = PackedStride<K, false>;
    constexpr int M = Rows / 16;
    const S884RouteTile job = tiles[blockIdx.y];
    if (!job.count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pairIdx = warp >> 1, side = warp & 1;
    const int col = blockIdx.x * 2 + pairIdx;
    const int tile = col + side * (Out / 32);
    const uint8_t *base = table[job.expert];
    const auto *w = reinterpret_cast<const uint4 *>(base) + tile * K + lane;
    const auto *s = reinterpret_cast<const unsigned *>(base + K * N / 2) + tile * (K / 2) + (lane >> 1);
    const auto *g = reinterpret_cast<const float *>(base + K * N / 2 + K * N / 16);
    const float multiplier = 8.f * g[tile];
    int row[M * 2];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const int pos = job.start + min(8 * r + (lane >> 2), int(job.count) - 1);
        row[r] = order[pos] * Stride;
    }
    float acc[M][4][4] = {};
#pragma unroll 4
    for (int pg = 0; pg < K / 32; ++pg) {
        const uint4 v = LdCsU4(w + 32 * pg);
        const unsigned sf = LdCsU32(s + 16 * pg);
        uint2 x[M * 2];
#pragma unroll
        for (int r = 0; r < M * 2; ++r)
            x[r] = LdEvictLastU2(input + row[r] + 4 * pg + (lane & 3));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            unsigned word = n == 0 ? v.x : n == 1 ? v.y : n == 2 ? v.z : v.w;
            uint2 b = expand(word, (sf >> (8 * n)) & 255);
#pragma unroll
            for (int r = 0; r < M; ++r) dot(acc[r][n], x[2 * r], x[2 * r + 1], b);
        }
    }
    __shared__ float2 up[2][Rows / 8][4][32];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const float scale = multiplier * *reinterpret_cast<const float *>(input + row[r] + K / 8);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float *a = acc[r / 2][n] + (r & 1) * 2;
            a[0] *= scale;
            a[1] *= scale;
            if (side) up[pairIdx][r][n][lane] = make_float2(a[0], a[1]);
        }
    }
    __syncthreads();
    if (side) return;
    alignas(16) __shared__ half2 sOut[2][8][16];
    const int r8 = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float *a = acc[r / 2][n] + (r & 1) * 2;
            float2 u = up[pairIdx][r][n][lane];
            const float o0 = (a[0] / (1.f + __expf(-a[0]))) * u.x;
            const float o1 = (a[1] / (1.f + __expf(-a[1]))) * u.y;
            sOut[pairIdx][r8][n * 4 + c4] = __floats2half2_rn(o0, o1);
        }
        __syncwarp();
        const int dst = 8 * r + r8;
        if (dst < job.count) {
            const uint4 vec = reinterpret_cast<const uint4 *>(sOut[pairIdx][r8])[c4];
            reinterpret_cast<uint4 *>(output)[size_t(job.start + dst) * (Out / 8) + col * 4 + c4] = vec;
        }
        __syncwarp();
    }
#endif
}

// N-sliced L2-resident W2 projection (SliceCols = 256 -> 33.5 MiB at 65536 routes).
// 4 warps/CTA (128 channels) stream one-shot weights with ld.global.cs, retain
// compact mid (35.6 MiB) in L2 with evict_last, and write coalesced 16B vectors.
template<int SliceCols>
__global__ __launch_bounds__(128)
void ProjectDownSlice(const uint2 *__restrict__ input, half *__restrict__ pSlice,
                      uint8_t *const *table, const S884RouteTile *tiles, int colTileStart) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
    constexpr int K = 512, N = 2048;
    constexpr int Stride = PackedStride<K, true>;
    constexpr int M = Rows / 16;
    const S884RouteTile job = tiles[blockIdx.y];
    if (!job.count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int localColTile = blockIdx.x * 4 + warp;
    const int col = colTileStart + localColTile;
    const uint8_t *base = table[job.expert];
    const auto *w = reinterpret_cast<const uint4 *>(base) + col * K + lane;
    const auto *s = reinterpret_cast<const unsigned *>(base + K * N / 2) + col * (K / 2) + (lane >> 1);
    const auto *g = reinterpret_cast<const float *>(base + K * N / 2 + K * N / 16);
    const float multiplier = 8.f * g[col];
    int row[M * 2];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const int pos = job.start + min(8 * r + (lane >> 2), int(job.count) - 1);
        row[r] = pos * Stride;
    }
    float acc[M][4][4] = {};
#pragma unroll 2
    for (int pg = 0; pg < K / 32; ++pg) {
        const uint4 v = LdCsU4(w + 32 * pg);
        const unsigned sf = LdCsU32(s + 16 * pg);
        uint2 x[M * 2];
#pragma unroll
        for (int r = 0; r < M * 2; ++r)
            x[r] = LdEvictLastU2(input + row[r] + 4 * pg + (lane & 3));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            unsigned word = n == 0 ? v.x : n == 1 ? v.y : n == 2 ? v.z : v.w;
            uint2 b = expand(word, (sf >> (8 * n)) & 255);
#pragma unroll
            for (int r = 0; r < M; ++r) dot(acc[r][n], x[2 * r], x[2 * r + 1], b);
        }
    }
    alignas(16) __shared__ half2 sOut[4][8][16];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const float scale = multiplier * *reinterpret_cast<const float *>(input + row[r] + K / 8);
        const int r8 = lane >> 2, c4 = lane & 3;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float *a = acc[r / 2][n] + (r & 1) * 2;
            sOut[warp][r8][n * 4 + c4] = __floats2half2_rn(a[0] * scale, a[1] * scale);
        }
        __syncwarp();
        const int wr = lane >> 2, wc = lane & 3;
        const int dst = 8 * r + wr;
        if (dst < job.count) {
            const uint4 vec = reinterpret_cast<const uint4 *>(sOut[warp][wr])[wc];
            reinterpret_cast<uint4 *>(pSlice)[size_t(job.start + dst) * (SliceCols / 8) + localColTile * 4 + wc] = vec;
        }
        __syncwarp();
    }
#endif
}

// Generic single-pass fallback (e.g. BF16 output or graph parallel-join path).
template<bool Gate>
__global__ void Project(const uint2 *input, half *output, uint8_t *const *table,
                        const S884RouteTile *tiles, const int *order) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && CUDART_VERSION >= 12000
    constexpr int K = Gate ? 2048 : 512;
    constexpr int N = Gate ? 1024 : 2048;
    constexpr int Out = Gate ? 512 : 2048;
    constexpr int Stride = PackedStride<K, false>;
    constexpr int M = Rows / 16;
    const S884RouteTile job = tiles[blockIdx.y];
    if (!job.count) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int side = Gate ? warp : 0;
    const int col = blockIdx.x;
    const int tile = col + side * (Out / 32);
    const uint8_t *base = table[job.expert];
    const auto *w = reinterpret_cast<const uint4 *>(base) + tile * K + lane;
    const auto *s = reinterpret_cast<const unsigned *>(base + K * N / 2) + tile * (K / 2) + (lane >> 1);
    const auto *g = reinterpret_cast<const float *>(base + K * N / 2 + K * N / 16);
    const float multiplier = 8.f * g[tile];
    int row[M * 2];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const int pos = job.start + min(8 * r + (lane >> 2), int(job.count) - 1);
        row[r] = (Gate ? order[pos] : pos) * Stride;
    }
    float acc[M][4][4] = {};
    constexpr int unrollK = Gate ? 2 : 1;
#pragma unroll unrollK
    for (int pg = 0; pg < K / 32; ++pg) {
        const uint4 v = __ldg(w + 32 * pg);
        const unsigned sf = __ldg(s + 16 * pg);
        uint2 x[M * 2];
#pragma unroll
        for (int r = 0; r < M * 2; ++r)
            x[r] = __ldg(input + row[r] + 4 * pg + (lane & 3));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            unsigned word = n == 0 ? v.x : n == 1 ? v.y : n == 2 ? v.z : v.w;
            uint2 b = expand(word, (sf >> (8 * n)) & 255);
#pragma unroll
            for (int r = 0; r < M; ++r) dot(acc[r][n], x[2 * r], x[2 * r + 1], b);
        }
    }
    __shared__ float2 up[Gate ? Rows / 8 : 1][4][32];
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        const float scale = multiplier * *reinterpret_cast<const float *>(input + row[r] + K / 8);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float *a = acc[r / 2][n] + (r & 1) * 2;
            a[0] *= scale;
            a[1] *= scale;
            if (side) up[r][n][lane] = make_float2(a[0], a[1]);
        }
    }
    if constexpr (Gate) __syncthreads();
    if (side) return;
#pragma unroll
    for (int r = 0; r < M * 2; ++r) {
        int dst = 8 * r + (lane >> 2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float *a = acc[r / 2][n] + (r & 1) * 2;
            if constexpr (Gate) {
                float2 u = up[r][n][lane];
                a[0] = (a[0] / (1.f + __expf(-a[0]))) * u.x;
                a[1] = (a[1] / (1.f + __expf(-a[1]))) * u.y;
            }
            if (dst < job.count)
                reinterpret_cast<half2 *>(output)[size_t(job.start + dst) * (Out / 2) +
                                                  col * 16 + n * 4 + (lane & 3)] =
                    __floats2half2_rn(a[0], a[1]);
        }
    }
#endif
}
#endif
} // namespace sm89_w4a8
