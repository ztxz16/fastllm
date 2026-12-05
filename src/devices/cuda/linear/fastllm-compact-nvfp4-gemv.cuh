#pragma once

#include "fastllm-nvfp4-scale-layout.cuh"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace fastllm_compact_gemv {

constexpr int Warps = 8;
constexpr int Channels = 8;

__device__ __forceinline__ unsigned LoadWeight(const unsigned *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Each weight bundle is streamed once; keep the shared activation row in L1.
    unsigned word;
    asm("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(word) : "l"(p));
    return word;
#else
    return *p;
#endif
}

__device__ __forceinline__ half2 BlockScale(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Rebase the normal exponent from E4M3 to FP16. The eight subnormal
    // magnitudes are all exact FP16 values with a zero low byte.
    unsigned mag = code & 127;
    unsigned bits = mag >= 8 ? 0x2000 + (mag << 7) :
        (__byte_perm(0x1e1c1800u, 0x23222120u, mag) & 255) << 8;
    return __half2half2(__ushort_as_half(bits | ((code & 128u) << 8)));
#else
    __nv_fp8_e4m3 fp8;
    fp8.__x = code;
    // Compact GGUF uses the finite extension of E4M3 at both reserved codes.
    const half value = (code & 127) == 127 ? __float2half_rn(code & 128 ? -480.f : 480.f)
                                           : static_cast<half>(fp8);
    return __half2half2(value);
#endif
}

__device__ __forceinline__ unsigned WeightPair(uint8_t codes, half2 scale) {
    // The eight unsigned E2M1 values have zero low bytes in FP16.
    // Select both high bytes and insert their signs before scaling.
    unsigned selectors = ((codes & 7u) << 4) | ((codes & 0x70u) << 8);
    unsigned bits = __byte_perm(0x3e3c3800u, 0x46444240u, selectors) |
                    ((codes & 8u) << 12) | ((codes & 0x80u) << 24);
    half2 values;
    memcpy(&values, &bits, sizeof(bits));
    const half2 product = __hmul2(values, scale);
    return __half_as_ushort(__low2half(product)) | (unsigned(__half_as_ushort(__high2half(product))) << 16);
}

__device__ __forceinline__ void Dot16(float (&sum)[4], uint4 a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]) : "r"(a.x), "r"(a.y), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]) : "r"(a.z), "r"(a.w), "r"(b1));
#endif
}

__device__ __forceinline__ uint4 ExpandWord(unsigned codes, half2 scale) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)
    // Convert a packed word together. Separate byte casts in NVCC 12.9
    // otherwise introduce permutations around each native FP4 conversion.
    uint4 w;
    asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b; "
        "cvt.rn.f16x2.e2m1x2 %2,c; cvt.rn.f16x2.e2m1x2 %3,d; }"
        : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(codes));
    unsigned s;
    memcpy(&s, &scale, sizeof(s));
    asm("mul.f16x2 %0,%0,%4; mul.f16x2 %1,%1,%4; mul.f16x2 %2,%2,%4; mul.f16x2 %3,%3,%4;"
        : "+r"(w.x), "+r"(w.y), "+r"(w.z), "+r"(w.w) : "r"(s));
    return w;
#else
    return make_uint4(WeightPair(codes, scale), WeightPair(codes >> 8, scale),
                      WeightPair(codes >> 16, scale), WeightPair(codes >> 24, scale));
#endif
}

__device__ __forceinline__ void DotHalfBlock(float (&sum)[4], uint4 x, unsigned codes, half2 scale) {
    const uint4 w = ExpandWord(codes, scale);
    Dot16(sum, make_uint4(x.x, x.x, x.y, x.y), w.x, w.y);
    Dot16(sum, make_uint4(x.z, x.z, x.w, x.w), w.z, w.w);
}

// Place 16 distinct weight rows in A and eight activation rows in B. Both
// halves of the accumulator now contain useful outputs for the same eight tokens.
__device__ __forceinline__ void DotWeightRows(float (&sum)[4], uint4 w0, uint4 w8, uint4 x) {
    Dot16(sum, make_uint4(w0.x, w8.x, w0.y, w8.y), x.x, x.y);
    Dot16(sum, make_uint4(w0.z, w8.z, w0.w, w8.w), x.z, x.w);
}

struct CompactBlock {
    uint2 codes;
    half2 scale;
};

// Four lanes unpack four interleaved nine-byte blocks from an aligned bundle.
__device__ __forceinline__ CompactBlock LoadCompactBlock(const uint8_t *row, int tile, int part) {
    const unsigned *bundle = reinterpret_cast<const unsigned *>(row + sizeof(float) + size_t(36) * tile);
    const unsigned a = LoadWeight(bundle + 2 * part);
    const unsigned b = LoadWeight(bundle + 2 * part + 1);
    const unsigned c = LoadWeight(bundle + 2 * part + 2);
    const unsigned shift = 8 * part;
    return {make_uint2(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift)),
            BlockScale(static_cast<uint8_t>(c >> shift))};
}

__device__ __forceinline__ half CompactOutput(float sum, const uint8_t *weights, size_t pitch,
                                              const half *bias, int column) {
    const float scale = *reinterpret_cast<const float *>(weights + size_t(column) * pitch);
    return __float2half_rn(sum * scale + (bias ? __half2float(bias[column]) : 0.f));
}

__device__ __forceinline__ half Swiglu(half gate, half up) {
    return __hmul(__hdiv(gate, __hadd(__float2half(1.f), hexp(-gate))), up);
}

// Weight columns are [group,key,channel]; recurrent output is [key,group,channel].
static __device__ __forceinline__ int GroupedHeadTile(int tile, int headShift, int keyShift, int groups) {
    const int head = tile >> headShift;
    const int key = head & ((1 << keyShift) - 1);
    return ((key * groups + (head >> keyShift)) << headShift) + (tile & ((1 << headShift) - 1));
}

// One CTA reduces K for adjacent outputs directly from the compact
// [FP32 row scale, {8 bytes of E2M1, 1 byte of E4M3} ...] representation.
template <bool AddResidual = false, bool GroupedHeads = false, int Partitions = 1, bool SwiGLU = false,
          bool OutputTail = false>
static __global__ void CompactNvfp4Gemv(const half *__restrict__ input, const uint8_t *__restrict__ weights,
                                        const half *bias, half *output, int width,
                                        int headShift = 0, int keyShift = 0, int groups = 1, int mid = 0,
                                        int columns = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    static_assert(!SwiGLU || (!AddResidual && !GroupedHeads && Partitions == 1), "SwiGLU needs four gate/up pairs");
    static_assert(!OutputTail || (!SwiGLU && !AddResidual));
    constexpr int outputs = Channels / Partitions;
    const int part = lane % 4, fragment = lane / 4;
    const int channel = SwiGLU ? blockIdx.x * 4 + fragment % 4 + (fragment / 4) * mid
                               : blockIdx.x * outputs + fragment / Partitions;
    const int pitch = sizeof(float) + 9 * (width / 16);
    const uint8_t *row = weights + size_t(OutputTail ? min(channel, columns - 1) : channel) * pitch;
    float sum[4] = {};

    #pragma unroll 2
    for (int tile = warp * Partitions + fragment % Partitions; tile < width / 64; tile += Warps * Partitions) {
        const CompactBlock block = LoadCompactBlock(row, tile, part);
        const int sourceTile = GroupedHeads ? GroupedHeadTile(tile, headShift, keyShift, groups) : tile;
        const uint4 *x = reinterpret_cast<const uint4 *>(input + sourceTile * 64 + part * 16);
        DotHalfBlock(sum, x[0], block.codes.x, block.scale);
        DotHalfBlock(sum, x[1], block.codes.y, block.scale);
    }
    __shared__ float partial[Warps][Channels];
    if constexpr (Partitions != 1) {
        // Diagonal of C: the activation and weight fragments use the same K stripe.
        if (part == fragment / 2) partial[warp][fragment] = sum[fragment & 1];
    } else if (lane < 4) {
        partial[warp][2 * lane] = sum[0];
        partial[warp][2 * lane + 1] = sum[1];
    }
    __syncthreads();
    if (threadIdx.x < outputs) {
        const int out = SwiGLU ? blockIdx.x * 4 + threadIdx.x % 4 + (threadIdx.x / 4) * mid
                               : blockIdx.x * outputs + threadIdx.x;
        if constexpr (OutputTail) {
            if (out >= columns) return;
        }
        float total = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            #pragma unroll
            for (int i = 0; i < Partitions; ++i) total += partial[w][threadIdx.x * Partitions + i];
        }
        const half value = CompactOutput(total, weights, pitch, bias, out);
        if constexpr (SwiGLU) {
            const half up = __ushort_as_half(__shfl_xor_sync(0xffu, unsigned(__half_as_ushort(value)), 4));
            if (threadIdx.x < 4) output[out] = Swiglu(value, up);
        } else if constexpr (AddResidual) output[out] = __hadd(output[out], value);
        else output[out] = value;
    }
}

// Use all eight distinct rows of the same MMA fragment for a small GEMM.
// Each warp owns a stripe of K, and reuses its activation fragment across output tiles.
template<int ColumnTiles, int KWarps, bool WeightMajor = false, int Mode = 0, int RowTiles = 1,
         bool GroupedHeads = false, bool WaitForNorm = false, bool NativeLayout = false>
static __global__ void CompactNvfp4Gemm(const half *__restrict__ input, const uint8_t *__restrict__ weights,
                                        const half *bias, half *output, int rows, int columns, int width,
                                        int headShift = 0, int keyShift = 0, int groups = 1) {
    constexpr int tileRows = 8, tileColumns = Channels * ColumnTiles;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int fragment = lane / 4, part = lane % 4;
    static_assert(Mode != 1 || ColumnTiles == 2, "SwiGLU pairs one tile of gates with one tile of up values");
    const int rowBase = blockIdx.y * (tileRows * RowTiles);
    const int columnBase = blockIdx.x * (Mode == 1 ? Channels : tileColumns);
    const int columnStep = Mode == 1 ? columns / 2 : Channels;
    const size_t pitch = sizeof(float) + size_t(9) * (width / 16);
    // Both layouts feed the same FP16 MMA and fused epilogue. Native weights
    // keep row-major codes and a separate tiled scale plane used by large GEMMs.
    auto readBlock = [&](int column, int tile) {
        if constexpr (NativeLayout) {
            const int group = tile * 4 + part;
            const uint8_t *scales = weights + size_t(columns) * width / 2;
            const size_t index = fastllm_native_layout::ScaleIndex(column, group, width / 16);
            const uint2 *address = reinterpret_cast<const uint2 *>(weights) + size_t(column) * (width / 16) + group;
            uint2 codes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            if constexpr (WeightMajor && Mode == 2 && RowTiles == 2) {
                // Neighboring K stripes consume the rest of this weight line.
                asm("ld.global.L2::128B.v2.u32 {%0,%1}, [%2];"
                    : "=r"(codes.x), "=r"(codes.y) : "l"(address));
            } else
#endif
            {
                codes = *address;
            }
            return CompactBlock{codes, BlockScale(scales[index])};
        } else {
            return LoadCompactBlock(weights + size_t(column) * pitch, tile, part);
        }
    };
    auto project = [&](float sum, int column) {
        if constexpr (NativeLayout) {
            const auto *global = reinterpret_cast<const float *>(weights + size_t(columns) * width * 9 / 16);
            const half value = __float2half_rn(sum * (*global / 128.f));
            return bias ? __hadd(value, bias[column]) : value;
        } else {
            return CompactOutput(sum, weights, pitch, bias, column);
        }
    };
    const half *x[RowTiles];
    #pragma unroll
    for (int t = 0; t < RowTiles; ++t)
        x[t] = input + size_t(min(rowBase + t * tileRows + fragment, rows - 1)) * width;
    static_assert(ColumnTiles == 2);
    float sums[RowTiles][WeightMajor ? 1 : ColumnTiles][4] = {};
    CompactBlock firstA{}, firstB{};
    if constexpr (WaitForNorm) {
        static_assert(WeightMajor && !GroupedHeads);
        if (warp < width / 64) {
            firstA = readBlock(columnBase + fragment, warp);
            firstB = readBlock(columnBase + fragment + columnStep, warp);
            // Keep the independent weight reads ahead of the acquire.
            asm volatile("" :: "r"(firstA.codes.x), "r"(firstA.codes.y),
                               "r"(firstB.codes.x), "r"(firstB.codes.y) : "memory");
        }
#if CUDART_VERSION >= 12000 && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
    }
    #pragma unroll 2
    for (int tile = warp; tile < width / 64; tile += KWarps) {
        const int sourceTile = GroupedHeads ? GroupedHeadTile(tile, headShift, keyShift, groups) : tile;
        uint4 lo[RowTiles], hi[RowTiles];
        #pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
            const auto *values = reinterpret_cast<const uint4 *>(x[r] + sourceTile * 64 + part * 16);
            lo[r] = values[0];
            hi[r] = values[1];
        }
        if constexpr (WeightMajor) {
            const CompactBlock a = WaitForNorm && tile == warp ? firstA : readBlock(columnBase + fragment, tile);
            const CompactBlock b = WaitForNorm && tile == warp ? firstB : readBlock(columnBase + fragment + columnStep, tile);
            #pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
                DotWeightRows(sums[r][0], ExpandWord(a.codes.x, a.scale), ExpandWord(b.codes.x, b.scale), lo[r]);
                DotWeightRows(sums[r][0], ExpandWord(a.codes.y, a.scale), ExpandWord(b.codes.y, b.scale), hi[r]);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < ColumnTiles; ++t) {
                const int col = columnBase + t * columnStep + fragment;
                const CompactBlock b = readBlock(col, tile);
                #pragma unroll
                for (int r = 0; r < RowTiles; ++r) {
                    DotHalfBlock(sums[r][t], lo[r], b.codes.x, b.scale);
                    DotHalfBlock(sums[r][t], hi[r], b.codes.y, b.scale);
                }
            }
        }
    }
    __shared__ float partial[KWarps][RowTiles][tileRows * tileColumns];
    #pragma unroll
    for (int j = 0; j < RowTiles; ++j) {
        #pragma unroll
        for (int t = 0; t < ColumnTiles; ++t) {
            if constexpr (WeightMajor) {
                const int index = (t * Channels + fragment) * tileRows + 2 * part;
                partial[warp][j][index] = sums[j][0][2 * t];
                partial[warp][j][index + 1] = sums[j][0][2 * t + 1];
            } else {
                const int index = fragment * tileColumns + t * Channels + 2 * part;
                partial[warp][j][index] = sums[j][t][0];
                partial[warp][j][index + 1] = sums[j][t][1];
            }
        }
    }
    __syncthreads();
    if constexpr (WeightMajor && Mode == 1 && (RowTiles == 1 || (NativeLayout && RowTiles == 2))) {
        // Reduce both halves of the pair in one lane; adjacent lanes read
        // contiguous entries even when a CTA handles two token fragments.
        for (int item = threadIdx.x; item < RowTiles * Channels * tileRows; item += blockDim.x) {
            const int tile = item / (Channels * tileRows);
            const int i = item % (Channels * tileRows);
            const int row = rowBase + tile * tileRows + i % tileRows;
            const int col = columnBase + i / tileRows;
            if (row >= rows) continue;
            float gate = 0.f, up = 0.f;
            #pragma unroll
            for (int w = 0; w < KWarps; ++w) {
                gate += partial[w][tile][i];
                up += partial[w][tile][i + Channels * tileRows];
            }
            output[size_t(row) * columnStep + col] = Swiglu(project(gate, col), project(up, col + columnStep));
        }
    } else {
        for (int item = threadIdx.x; item < RowTiles * tileRows * tileColumns; item += blockDim.x) {
            const int r = item / tileColumns, c = item % tileColumns;
            if (rowBase + r >= rows) continue;
            const int rowInTile = r % tileRows;
            const int index = WeightMajor ? c * tileRows + rowInTile : rowInTile * tileColumns + c;
            float total = 0.f;
            #pragma unroll
            for (int w = 0; w < KWarps; ++w) total += partial[w][r / tileRows][index];
            const int col = columnBase + c % Channels + (c / Channels) * columnStep;
            const half value = project(total, col);
            if constexpr (Mode == 1) {
                // A half warp holds the eight gate/up pairs for one valid input row.
                const unsigned mask = 0xffffu << (threadIdx.x & 16);
                const half up = __ushort_as_half(__shfl_xor_sync(mask, unsigned(__half_as_ushort(value)), Channels));
                if (c < Channels)
                    output[size_t(rowBase + r) * columnStep + col] = Swiglu(value, up);
            } else {
                half *dest = output + size_t(rowBase + r) * columns + col;
                if constexpr (Mode == 2) *dest = __hadd(*dest, value);
                else *dest = value;
            }
        }
    }
}
} // namespace fastllm_compact_gemv
