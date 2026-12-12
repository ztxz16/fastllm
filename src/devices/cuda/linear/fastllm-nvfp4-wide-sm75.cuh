// BF16 x canonical NVFP4 on Turing. Work on 16-weight groups so the
// original FP32 group scales and BF16 output range are retained.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace nvfp4_wide_sm75 {

constexpr int Slice = 32;  // groups of 16 weights per split
constexpr int Warps = 4;
constexpr int Width = 6144, Columns = 2048;
constexpr int Blocks = Width / 16, Splits = Blocks / Slice;

struct ActivationTile {
    uint2 pairs[32];
};

// A half pair represents most BF16 activations exactly. Mark any tile that
// would overflow, underflow or round so Project reads its original BF16 data.
static __global__ void Pack(const __nv_bfloat16 *input, ActivationTile *tiles, unsigned *wide, int rows,
                            unsigned *counters) {
    if (counters && blockIdx.x == 0 && threadIdx.x < Columns / 16)
        counters[threadIdx.x] = 0;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ unsigned masks[8];
    unsigned mask = 0;
#pragma unroll
    for (int offset = warp; offset < Slice; offset += 8) {
        const int tile = blockIdx.x * Slice + offset;
        const int row = min((tile / Blocks) * 8 + lane / 4, rows - 1);
        const auto *src = reinterpret_cast<const __nv_bfloat162 *>(
            input + size_t(row) * Width + (tile % Blocks) * 16) + lane % 4;
        const float2 a = __bfloat1622float2(src[0]), b = __bfloat1622float2(src[4]);
        const half2 p = __float22half2_rn(a), q = __float22half2_rn(b);
        const float2 u = __half22float2(p), v = __half22float2(q);
        if (__any_sync(0xffffffffu, a.x != u.x || a.y != u.y || b.x != v.x || b.y != v.y))
            mask |= 1u << offset;
        tiles[tile].pairs[lane] = make_uint2(reinterpret_cast<const unsigned &>(p),
                                             reinterpret_cast<const unsigned &>(q));
    }
    if (lane == 0) masks[warp] = mask;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned flags = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) flags |= masks[i];
        wide[blockIdx.x] = flags;
    }
}

static __device__ __forceinline__ unsigned WeightPair(unsigned byte) {
    const unsigned hi = __byte_perm(0x3e3c3800u, 0x46444240u, byte & 0x77);
    return __byte_perm(0, hi, 0x5040) | ((byte & 8) << 12) | ((byte & 128) << 24);
}

static __device__ __forceinline__ void Mma(float (&d)[4], unsigned a, unsigned b, unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a), "r"(b), "r"(x));
#endif
}

// Pad each staged row to a 16-byte boundary without aligning it to a bank cycle.
constexpr int Pitch = Slice * 3 + 4;

static __device__ __noinline__ void WideDot(float (&sum)[4], const __nv_bfloat16 *x,
                                            const unsigned *tile, int rows) {
    const int group = (threadIdx.x % 32) / 4, pair = threadIdx.x % 4;
    for (int j = 0; j < 4; ++j) {
        const unsigned *block = tile + (group + 8 * (j / 2)) * Pitch;
        const auto *bytes = reinterpret_cast<const unsigned char *>(block);
        const float scale = __uint_as_float(block[2]);
        const auto *row = x + size_t(min(pair * 2 + j % 2, rows - 1)) * Width;
        for (int i = 0; i < 8; ++i) {
            const unsigned bits = WeightPair(bytes[i]);
            const float2 q = __half22float2(reinterpret_cast<const half2 &>(bits));
            sum[j] = fmaf(float(row[i * 2]), q.x * scale, sum[j]);
            sum[j] = fmaf(float(row[i * 2 + 1]), q.y * scale, sum[j]);
        }
    }
}

template<int RowTiles>
static __global__ void Project(const __nv_bfloat16 *input, const ActivationTile *tiles,
                               const unsigned *wide, const unsigned *weight, float *scratch, int rows,
                               unsigned *counters, __nv_bfloat16 *output) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group = lane / 4, pair = lane % 4;
    const int col = blockIdx.x * 16, begin = Slice * blockIdx.y;
    __shared__ __align__(16) unsigned staged[16][Pitch];
#pragma unroll
    for (int i = threadIdx.x; i < 16 * Slice * 3 / 4; i += Warps * 32) {
        const int c = i / (Slice * 3 / 4), j = i % (Slice * 3 / 4);
        const auto *src = reinterpret_cast<const uint4 *>(weight + (size_t(col + c) * Blocks + begin) * 3);
        reinterpret_cast<uint4 *>(staged[c])[j] = __ldcs(src + j);
    }
    __syncthreads();
    float sum[RowTiles][4]{};
    unsigned masks[RowTiles];
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) masks[r] = wide[r * Splits + blockIdx.y];
#pragma unroll 8
    for (int kk = 0; kk < Slice; kk += Warps) {
        const int offset = kk + warp;
        const unsigned *a = &staged[group][offset * 3], *b = &staged[group + 8][offset * 3];
        const int shift = pair * 8;
        const unsigned a0 = WeightPair(a[0] >> shift), a1 = WeightPair(b[0] >> shift);
        const unsigned a2 = WeightPair(a[1] >> shift), a3 = WeightPair(b[1] >> shift);
        const float s0 = __uint_as_float(a[2]), s1 = __uint_as_float(b[2]);
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
            if ((masks[r] & (1u << offset)) == 0) {
                const uint2 x = tiles[r * Blocks + begin + offset].pairs[lane];
                float dot[4]{};
                Mma(dot, a0, a1, x.x);
                Mma(dot, a2, a3, x.y);
#pragma unroll
                for (int j = 0; j < 4; ++j) sum[r][j] = fmaf(dot[j], j < 2 ? s0 : s1, sum[r][j]);
            } else {
                WideDot(sum[r], input + size_t(r * 8) * Width + (begin + offset) * 16, &staged[0][offset * 3], rows - r * 8);
            }
        }
    }
    __shared__ float partial[RowTiles][Warps][128];
#pragma unroll
    for (int r = 0; r < RowTiles; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[r][warp][(pair * 2 + j % 2) * 16 + group + (j / 2) * 8] = sum[r][j];
    __syncthreads();
    const int item = threadIdx.x;
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
        float result = partial[r][0][item];
#pragma unroll
        for (int i = 1; i < Warps; ++i) result += partial[r][i][item];
        // The last CTA reads a contiguous tile. Multi-tile launches still
        // use the original row-major scratch for the separate finish kernel.
        if (RowTiles == 1 && counters)
            scratch[(blockIdx.x * Splits + blockIdx.y) * 128 + item] = result;
        else
            scratch[((r * 8 + item / 16) * Splits + blockIdx.y) * Columns + col + item % 16] = result;
    }
    if constexpr (RowTiles == 1) {
        if (!counters) return;
        // Last split finishes the 8x16 tile in the same order as Finish.
        // Pack resets these per-launch counters even during graph replay.
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (item == 0) last = atomicAdd(counters + blockIdx.x, 1u) == Splits - 1;
        __syncthreads();
        if (last && item / 16 < rows) {
            const int column = col + item % 16;
            const float *p = scratch + blockIdx.x * Splits * 128 + item;
            float value = 0.f;
#pragma unroll
            for (int i = 0; i < Splits; ++i) value += __ldcg(p + i * 128);
            output[(item / 16) * Columns + column] = __float2bfloat16_rn(value);
        }
    }
}

static __global__ void Finish(const float *scratch, __nv_bfloat16 *output) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const float *p = scratch + size_t(blockIdx.y) * Splits * Columns + col;
    float value = 0;
#pragma unroll
    for (int i = 0; i < Splits; ++i) value += p[i * Columns];
    output[size_t(blockIdx.y) * Columns + col] = __float2bfloat16_rn(value);
}

static bool TryProject(const __nv_bfloat16 *input, const void *weight, __nv_bfloat16 *output,
                       int rows, int width, int columns) {
    if (width != Width || columns != Columns || rows <= 0 || (uintptr_t(weight) & 15) ||
        FastllmCudaRuntimeArch() != 75) return false;
    // A build containing only older PTX can still run on Turing.
    cudaFuncAttributes image{};
    if (cudaFuncGetAttributes(&image, Project<1>) != cudaSuccess || image.ptxVersion < 75) return false;
    constexpr int maxRowsPerLaunch = 32;
    const int rowTiles = (std::min(rows, maxRowsPerLaunch) + 7) / 8;
    const size_t tileCount = size_t(rowTiles) * Blocks;
    const bool singleTile = rows <= 8;
    const size_t flagCount = rowTiles * Splits + (singleTile ? Columns / 16 : 0);
    const size_t partialCount = size_t(rowTiles * 8) * Splits * Columns;
    void *workspace = nullptr;
    const auto status = FastllmCudaTryMalloc(&workspace, tileCount * sizeof(ActivationTile) +
        flagCount * sizeof(unsigned) + partialCount * sizeof(float));
    if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
    if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        throw std::runtime_error("NVFP4 Turing projection workspace allocation failed");
    auto *tiles = static_cast<ActivationTile *>(workspace);
    auto *flags = reinterpret_cast<unsigned *>(tiles + tileCount);
    auto *counters = singleTile ? flags + rowTiles * Splits : nullptr;
    auto *partial = reinterpret_cast<float *>(flags + flagCount);
    const auto stream = cudaStreamPerThread;
    // Reuse a bounded workspace across row tiles. The last tile replicates the
    // last input row for the MMA lanes and writes only the requested rows.
    for (int first = 0; first < rows; ) {
        const int count = std::min(rows - first, maxRowsPerLaunch);
        const int countTiles = (count + 7) / 8;
        const auto *x = input + size_t(first) * Width;
        Pack<<<countTiles * Splits, 256, 0, stream>>>(x, tiles, flags, count, counters);
        auto project = [&](auto r) {
            Project<decltype(r)::value><<<dim3(Columns / 16, Splits), Warps * 32, 0, stream>>>(
                x, tiles, flags, static_cast<const unsigned *>(weight), partial, count, counters,
                output + size_t(first) * Columns);
        };
        switch (countTiles) {
            case 1: project(std::integral_constant<int, 1>{}); break;
            case 2: project(std::integral_constant<int, 2>{}); break;
            case 3: project(std::integral_constant<int, 3>{}); break;
            case 4: project(std::integral_constant<int, 4>{}); break;
        }
        if (!singleTile)
            Finish<<<dim3(Columns / 256, count), 256, 0, stream>>>(partial, output + size_t(first) * Columns);
        first += count;
    }
    const auto error = cudaPeekAtLastError();
    if (!FastllmCudaFreeAfterStream(workspace, stream)) FastllmCudaFree(workspace);
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
}
}  // namespace nvfp4_wide_sm75
