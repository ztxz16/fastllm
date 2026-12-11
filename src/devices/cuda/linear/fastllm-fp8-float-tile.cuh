#pragma once
#include "fastllm-fp8-fused-primitives.cuh"

namespace fastllm::fp8_fused {

// Losslessly split an 8 x 128 FP32 activation tile into three half planes.
// Keep a mask of outliers that need their original FP32 value in the dot product.
struct alignas(128) FloatTile {
    uint2 fragment[8][3][32];
    unsigned outliers[8][4];
    union {
        unsigned char row[8];
        unsigned long long any;
    } outlierFlags;
};

static inline size_t FloatTileCount(int rows, int inner) {
    return size_t((rows + 7) / 8) * (inner / 128);
}

template<bool Marlin>
__device__ __forceinline__ void PackFloatFragment(FloatTile &tile, float4 v, int r) {
    const int j = (threadIdx.x % 32) * 4;
    unsigned exceptional = 0;
    auto split = [&](float a, float b, int pair) {
        const half2 hi = __floats2half2_rn(a, b);
        const float2 h = __half22float2(hi);
        const float ar = (a - h.x) * 4096.f, br = (b - h.y) * 4096.f;
        const half2 mid = __floats2half2_rn(ar, br);
        const float2 m = __half22float2(mid);
        const float at = (ar - m.x) * 4096.f, bt = (br - m.y) * 4096.f;
        const half2 tail = __floats2half2_rn(at, bt);
        const float2 t = __half22float2(tail);
        const unsigned ab = __float_as_uint(a) & 0x7fffffffu, bb = __float_as_uint(b) & 0x7fffffffu;
        const bool ax = !isfinite(at) || at != t.x || (ab != 0 && ab < 0x00800000u);
        const bool bx = !isfinite(bt) || bt != t.y || (bb != 0 && bb < 0x00800000u);
        exceptional |= (unsigned(ax) | (unsigned(bx) << 1)) << ((pair & 1) * 2);
        const unsigned keep = (ax ? 0u : 0xffffu) | (bx ? 0u : 0xffff0000u);
        return make_uint3(*reinterpret_cast<const uint32_t *>(&hi) & keep,
                          *reinterpret_cast<const uint32_t *>(&mid) & keep,
                          *reinterpret_cast<const uint32_t *>(&tail) & keep);
    };
    const int pair = j / 2;
    const uint3 a = split(v.x, v.y, pair), b = split(v.z, v.w, pair + 1);
    if constexpr (!Marlin) {
        const int chunk = (pair / 32) * 4 + (pair % 8) / 2;
        const int lane = r * 4 + (pair / 8) % 4;
        tile.fragment[chunk][0][lane] = {a.x, b.x};
        tile.fragment[chunk][1][lane] = {a.y, b.y};
        tile.fragment[chunk][2][lane] = {a.z, b.z};
    } else {
        const int half = pair / 4 % 2;
        const int lane = r * 4 + pair % 4;
        auto write = [&](int l, uint3 u) {
            reinterpret_cast<uint32_t *>(&tile.fragment[pair / 8][0][l])[half] = u.x;
            reinterpret_cast<uint32_t *>(&tile.fragment[pair / 8][1][l])[half] = u.y;
            reinterpret_cast<uint32_t *>(&tile.fragment[pair / 8][2][l])[half] = u.z;
        };
        write(lane, a);
        write(lane + 1, b);
    }
    const bool any = __any_sync(0xffffffffu, exceptional != 0);
    if ((threadIdx.x & 31) == 0) tile.outlierFlags.row[r] = any;
    if (any) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned mask = __ballot_sync(0xffffffffu, exceptional & (1u << i));
            if ((threadIdx.x & 31) == 0) tile.outliers[r][i] = mask;
        }
    }
}

template<bool Marlin>
static __global__ void PackFloatTiles(const float *x, FloatTile *packed, int rows, int inner) {
    const int kb = blockIdx.x, rb = blockIdx.y * 2;
    auto &tile = packed[size_t(rb / 8) * gridDim.x + kb];
    const int r = threadIdx.x / 32;
    const int j = (threadIdx.x % 32) * 4;
    const float4 v = __ldg(reinterpret_cast<const float4 *>(
        x + size_t(min(rb + r, rows - 1)) * inner + kb * 128 + j));
    PackFloatFragment<Marlin>(tile, v, (rb + r) % 8);
}

template<bool Marlin>
__device__ __forceinline__ uint32_t FloatWeightByte(FloatProjectionWeight w, int col, int i) {
    if constexpr (!Marlin) return reinterpret_cast<const uint8_t *>(w.words)[size_t(col) * w.inner + i];
    const size_t tile = size_t(i / 16) * (w.columns / 64) + col / 64;
    const int word = (col % 8) * 32 + ((i % 8) / 2) * 8 + ((col % 64) / 16) * 2 + (col / 8) % 2;
    const int byte = 2 * (i % 2) + (i / 8) % 2;
    return (__ldg(w.words + tile * 256 + word) >> (8 * byte)) & 255u;
}

// Weight pairs are exactly representable in half. Preserve E4M3 NaNs on
// architectures that expand the bytes with integer instructions.
__device__ __forceinline__ uint32_t PreserveFp8Nan(uint32_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Magnitude 0x7f expands to 0x3f80 before exponent-bias correction.
    pair |= ((pair & 0x3f803f80u) + 0x00800080u) & 0x40004000u;
#endif
    return pair;
}

template<int RowTiles, bool Marlin, bool PackedMarlin = Marlin, bool SharedFragments = false>
__device__ __forceinline__ void FloatTileDotRows(FloatProjectionWeight w, const float *raw,
        const FloatTile *tiles, int rb, int cb, int kb, int rows, float (*sum)[4]) {
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int blocks = w.inner / 128;
    const float scale = __ldg(w.scales + size_t(cb / 128) * blocks + kb);
    if (!(fabsf(scale) <= 0x1p118f)) {
        // Each lane owns two consecutive tokens and two output features.
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            for (int v = 0; v < 4; ++v) {
                const int col = cb + g + (v / 2) * 8;
                const int row = min(rb + rt * 8 + t * 2 + v % 2, rows - 1);
                if (col >= w.columns) continue;
                const float *x = raw + size_t(row) * w.inner + kb * 128;
                for (int j = 0; j < 128; ++j)
                    sum[rt][v] = fmaf(x[j], E4m3Float(FloatWeightByte<Marlin>(w, col, kb * 128 + j)) * scale, sum[rt][v]);
            }
        }
        return;
    }
    float acc[RowTiles][3][4]{};
    auto mma = [&](const uint32_t (&wf)[4], int chunk) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
#pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const auto *fragment = &tiles[rt * blocks].fragment[chunk][p][lane];
                const uint2 b = SharedFragments ? *fragment : __ldg(fragment);
                MmaHalfF32(acc[rt][p], wf, b.x, b.y);
            }
        }
    };
    if constexpr (Marlin) {
#pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            const size_t tileIndex = size_t(kb * 8 + chunk) * (w.columns / 64) + cb / 64;
            const int word = g * 32 + t * 8 + ((cb % 64) / 16) * 2;
            const uint2 q = __ldg(reinterpret_cast<const uint2 *>(w.words + tileIndex * 256 + word));
            const uint32_t wf[4] = {PreserveFp8Nan(DecodeMarlinLowPairU32(q.x)), PreserveFp8Nan(DecodeMarlinLowPairU32(q.y)),
                                    PreserveFp8Nan(DecodeMarlinHighPairU32(q.x)), PreserveFp8Nan(DecodeMarlinHighPairU32(q.y))};
            mma(wf, chunk);
        }
    } else if constexpr (!PackedMarlin) {
        const int c0 = cb + g, c1 = c0 + 8;
        const auto *base = w.words + kb * 32 + t * 4;
#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            const auto *ptr = base + k64 * 16;
            const uint4 a = c0 < w.columns ? __ldg(reinterpret_cast<const uint4 *>(ptr + size_t(c0) * (w.inner / 4))) : uint4{};
            const uint4 b = c1 < w.columns ? __ldg(reinterpret_cast<const uint4 *>(ptr + size_t(c1) * (w.inner / 4))) : uint4{};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t x = reinterpret_cast<const uint32_t *>(&a)[q];
                const uint32_t y = reinterpret_cast<const uint32_t *>(&b)[q];
                const uint32_t wf[4] = {PreserveFp8Nan(DecodeE4m3LowPairU32(x)), PreserveFp8Nan(DecodeE4m3LowPairU32(y)),
                                        PreserveFp8Nan(DecodeE4m3HighPairU32(x)), PreserveFp8Nan(DecodeE4m3HighPairU32(y))};
                mma(wf, k64 * 4 + q);
            }
        }
    } else {
        const int c0 = cb + g, c1 = c0 + 8;
        const auto *base = reinterpret_cast<const uint16_t *>(w.words) + kb * 64 + t;
#pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            auto load = [&](int col) {
                if (col >= w.columns) return 0u;
                const auto *p = base + size_t(col) * (w.inner / 2) + chunk * 8;
                return uint32_t(__ldg(p)) | (uint32_t(__ldg(p + 4)) << 16);
            };
            const uint32_t x = load(c0), y = load(c1);
            const uint32_t wf[4] = {PreserveFp8Nan(DecodeE4m3LowPairU32(x)), PreserveFp8Nan(DecodeE4m3LowPairU32(y)),
                                    PreserveFp8Nan(DecodeE4m3HighPairU32(x)), PreserveFp8Nan(DecodeE4m3HighPairU32(y))};
            mma(wf, chunk);
        }
    }
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float d = fmaf(fmaf(acc[rt][2][v], 0x1p-12f, acc[rt][1][v]), 0x1p-12f, acc[rt][0][v]);
            sum[rt][v] = fmaf(d * Fp8HalfScaleMultiplier(), scale, sum[rt][v]);
        }
        const FloatTile &tile = tiles[rt * blocks];
        const unsigned long long flags = tile.outlierFlags.any;
        if (flags) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = t * 2 + rr;
                if (rb + rt * 8 + row >= rows || !(flags & (1ull << (row * 8)))) continue;
                const float *x = raw + size_t(rb + rt * 8 + row) * w.inner + kb * 128;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned mask = tile.outliers[row][j];
                    while (mask) {
                        const int i = (__ffs(mask) - 1) * 4 + j;
                        const float value = x[i];
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int col = cb + g + c * 8;
                            if (col < w.columns) {
                                const float weight = E4m3Float(FloatWeightByte<Marlin>(w, col, kb * 128 + i));
                                sum[rt][rr + c * 2] = fmaf(value, weight * scale, sum[rt][rr + c * 2]);
                            }
                        }
                        mask &= mask - 1;
                    }
                }
            }
        }
    }
}

template<bool Marlin, bool PackedMarlin = Marlin>
__device__ __forceinline__ void FloatTileDot(FloatProjectionWeight w, const float *raw,
        const FloatTile &tile, int rb, int cb, int kb, int rows, float (&sum)[4]) {
    FloatTileDotRows<1, Marlin, PackedMarlin>(w, raw, &tile, rb, cb, kb, rows, &sum);
}

template<bool Marlin, bool Gated, bool Extra = false, int KWarps = 4, int RowTiles = 1>
static __global__ void FloatTileLinear(const float *x, const FloatTile *tiles, FloatProjectionWeight w,
        float *out, const float *bias, const float *gate, int rows, FloatProjectionWeight extra = {}) {
    const int rb = blockIdx.y * RowTiles * 8;
    int cb = blockIdx.x * 16;
    bool isExtra = false;
    if constexpr (Extra) {
        isExtra = cb >= w.columns;
        if (isExtra) {
            out += size_t(gridDim.z) * rows * w.columns;
            w = extra;
            cb = 0;
        }
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, blocks = w.inner / 128;
    float sum[RowTiles][4]{};
    for (int kb = blockIdx.z * KWarps + warp; kb < blocks; kb += KWarps * gridDim.z) {
        const auto *firstTile = tiles + size_t(blockIdx.y) * RowTiles * blocks + kb;
        if (Marlin && isExtra) FloatTileDotRows<RowTiles, false, true>(w, x, firstTile, rb, cb, kb, rows, sum);
        else FloatTileDotRows<RowTiles, Marlin>(w, x, firstTile, rb, cb, kb, rows, sum);
    }
    __shared__ float4 partial[RowTiles][KWarps][32];
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
        partial[rt][warp][lane] = {sum[rt][0], sum[rt][1], sum[rt][2], sum[rt][3]};
    }
    __syncthreads();
    if (warp) return;
    const int row = rb + lane % 4 * 2, col = cb + lane / 4;
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = row + rt * 8 + v % 2, c = col + v / 2 * 8;
            if (r < rows && c < w.columns) {
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < KWarps; ++i) a += reinterpret_cast<const float *>(&partial[rt][i][lane])[v];
                if constexpr (Gated) a *= 1.f / (1.f + expf(-gate[r]));
                else if (bias) a += bias[c];
                out[(size_t(blockIdx.z) * rows + r) * w.columns + c] = a;
            }
        }
    }
}

template<bool Gated = false>
inline void LaunchFloatTileLinear(const float *x, FloatTile *tiles, FloatProjectionWeight w,
        bool marlin, float *out, int rows, const float *bias = nullptr, int splits = 1, const float *gate = nullptr) {
    // The vocabulary projection can reuse each decoded weight across two token tiles.
    if constexpr (!Gated) {
        if (!marlin && (rows == 16 || rows == 32) && w.inner == 2048 && w.columns >= 32768 &&
            FastllmCudaRuntimeArch() == 75) {
            const dim3 grid((w.columns + 15) / 16, rows / 16, splits);
            FloatTileLinear<false, false, false, 4, 2><<<grid, 128, 0, cudaStreamPerThread>>>(
                x, tiles, w, out, bias, gate, rows);
            return;
        }
    }
    const dim3 grid((w.columns + 15) / 16, (rows + 7) / 8, splits);
    if (marlin) FloatTileLinear<true, Gated><<<grid, 128, 0, cudaStreamPerThread>>>(x, tiles, w, out, bias, gate, rows);
    else FloatTileLinear<false, Gated><<<grid, 128, 0, cudaStreamPerThread>>>(x, tiles, w, out, bias, gate, rows);
}

inline void PackFloatInput(const float *x, FloatTile *tiles, int rows, int inner, bool marlin) {
    const dim3 grid(inner / 128, 4 * ((rows + 7) / 8));
    if (marlin) PackFloatTiles<true><<<grid, 64, 0, cudaStreamPerThread>>>(x, tiles, rows, inner);
    else PackFloatTiles<false><<<grid, 64, 0, cudaStreamPerThread>>>(x, tiles, rows, inner);
}

} // namespace fastllm::fp8_fused
