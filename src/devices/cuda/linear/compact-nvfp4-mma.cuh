#pragma once

#include "packed-bf16-mma.cuh"
#include "compact-nvfp4-layout.cuh"

// Adapted from FastMuse nvlinear.cu. Activations stay in BF16. The E2M1
// value times its E4M3 block scale is exact in BF16. Apply the per-channel
// FP32 scale after reduction, including fused weights with different scales.
namespace compact_mma {
using fastllm::cuda::packed::finishMma;
using fastllm::cuda::packed::mmaBF16;
using B = __nv_bfloat16;

__device__ __forceinline__ unsigned byteTable(unsigned v) {
    unsigned mag = __byte_perm(0x5e5c5800u, 0x66646260u, v & 0x7777u);
    return mag | (__byte_perm(v << 4, v, 0x5140) & 0x80808080u);
}

__device__ __forceinline__ unsigned bpair(unsigned high, unsigned sel, __half2 s) {
    unsigned bits = __byte_perm(high, 0, sel);
    __half2 h = __hmul2(*reinterpret_cast<__half2 *>(&bits), s);
    __nv_bfloat162 v = __float22bfloat162_rn(__half22float2(h));
    return *reinterpret_cast<unsigned *>(&v);
}

__device__ __forceinline__ __half2 blockScale(unsigned code) {
    return __half2half2(__ushort_as_half(((code & 127u) << 7) | ((code & 128u) << 8)));
}

__device__ __forceinline__ uint4 decode(unsigned word, unsigned code) {
    auto scale = blockScale(code);
    unsigned lo = byteTable(word), hi = byteTable(word >> 16);
    return make_uint4(bpair(lo, 0x1404, scale), bpair(lo, 0x3424, scale),
                      bpair(hi, 0x1404, scale), bpair(hi, 0x3424, scale));
}

__device__ __forceinline__ uint4 read(const uint8_t *src, int j, int l) {
    const uint8_t *block = src + 4 + 18 * j + 9 * (l >> 1);
    int shift = (j & 1) * 2 + (l >> 1);
    auto p = reinterpret_cast<const unsigned *>(block - shift) + (l & 1);
    return decode(__funnelshift_r(p[0], p[1], shift * 8), block[8]);
}

__device__ __forceinline__ uint4 fragment(const Tile &tile, int r, int l) {
    unsigned word = tile.q[r][l], code = tile.scale[r][l >> 1];
#if CUDART_VERSION >= 13050 && __CUDA_ARCH__ == 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint4 v;
    asm("{.reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4;"
        "cvt.rn.bf16x2.e2m1x2 %0,a; cvt.rn.bf16x2.e2m1x2 %1,b;"
        "cvt.rn.bf16x2.e2m1x2 %2,c; cvt.rn.bf16x2.e2m1x2 %3,d;}"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(word));
    auto scale = __float2bfloat162_rn(256.f * __low2float(blockScale(code)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto &p = reinterpret_cast<__nv_bfloat162 *>(&v)[i];
        p = __hmul2(p, scale);
    }
    return v;
#else
    return decode(word, code);
#endif
}

__global__ void expand(const uint8_t *__restrict__ w, uint4 *out, int groups) {
    int r = threadIdx.x / 4, l = threadIdx.x % 4;
    auto *panel = w + blockIdx.y * (64 + sizeof(Tile) * groups);
    const auto &tile = reinterpret_cast<const Tile *>(panel + 64)[blockIdx.x];
    unsigned word = tile.q[r][l], code = tile.scale[r][l / 2];
    float s = __fmul_rn(reinterpret_cast<const float *>(panel)[r], 256.f * __low2float(blockScale(code)));
    uint4 result;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 v = FastllmNvfp4ByteToFloat2((word >> (8 * i)) & 255);
        reinterpret_cast<__nv_bfloat162 *>(&result)[i] = __floats2bfloat162_rn(v.x * s, v.y * s);
    }
    out[((blockIdx.y * 16 + r) * groups + blockIdx.x) * 4 + l] = result;
}

template<int R, int W, int U, bool Tiled = false>
__global__ void project(const B *__restrict__ x, const uint8_t *__restrict__ w, B *__restrict__ y,
                        int rows, int cols, int k) {
#if __CUDA_ARCH__ >= 800
    int g = threadIdx.x % 32 / 4, lane = threadIdx.x % 4;
    int begin = blockIdx.y * (8 * R), count = k / 32;
    size_t pitch = 4 + count * 18;
    const auto *panel = w + blockIdx.x * 16 * pitch;
    const auto *a = panel + g * pitch;
    float4 sum[R]{};
#pragma unroll U
    for (int j = threadIdx.x / 32; j < count; j += W) {
        uint4 low, high;
        if constexpr (Tiled) {
            const auto &tile = reinterpret_cast<const Tile *>(panel + 64)[j];
            low = fragment(tile, g, lane);
            high = fragment(tile, g + 8, lane);
        } else {
            low = read(a, j, lane);
            high = read(a + 8 * pitch, j, lane);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = min(begin + r * 8 + g, rows - 1);
            uint4 v = reinterpret_cast<const uint4 *>(x)[(row * count + j) * 4 + lane];
            mmaBF16(sum[r], low.x, high.x, low.y, high.y, v.x, v.y);
            mmaBF16(sum[r], low.z, high.z, low.w, high.w, v.z, v.w);
        }
    }
    finishMma<W>(sum, rows, [&](int row, int col, float value) {
        float factor = Tiled ? reinterpret_cast<const float *>(panel)[col % 16] :
                               *reinterpret_cast<const float *>(w + col * pitch);
        y[row * cols + col] = B(value * factor);
    });
#endif
}

static bool prepare(fastllm::Data &w, int cols, int k) {
#if CUDART_VERSION >= 12080
    if (w.cudaNativeNvfp4Layout) return true;
    // DFlash appends accepted tokens through row views into its merged
    // projection. Those views must keep their original byte offsets.
    if (w.name.compare(0, 7, "dflash.") == 0) return false;
    if (w.IsRepacked || w.isFake || w.cudaDataBorrowed || !w.isModelWeight || w.isGGUFData ||
        w.multiDeviceData || !w.cudaData || w.dataDevice != fastllm::CUDA ||
        w.dims.size() != 2 || w.dims[0] != cols || w.dims[1] != k ||
        k <= 0 || cols <= 0 || k % 256 || cols % 16 || (uintptr_t(w.cudaData) & 15) ||
        FastllmCudaRuntimeArch() != 120 || FastllmCudaGraphIsCapturingFast()) return false;
    return changeLayout<true>(w);
#else
    return false;
#endif
}

// Bound BF16 scratch and keep channel panels cacheable. Favor a whole
// attention projection or a divisor of the FFN for longer prompts.
static int panelWidth(int rows, int columns, int inner) {
    if (inner <= 4096) return std::min(columns, 6656);
    if (inner > 6656) return std::min(columns, 3328);
    int width = rows <= 512 ? 4352 : rows < 2048 ? 3328 : 6144;
    if (rows >= 2048 && columns <= 8704) width = columns;
    return std::min(columns, width);
}

static void tiledProject(const B *x, const uint8_t *w, B *y, int rows, int cols, int k) {
    if (rows <= 8)
        project<1, 8, 4, true><<<cols / 16, 256>>>(x, w, y, rows, cols, k);
    else if (rows <= 16)
        project<2, 8, 2, true><<<cols / 16, 256>>>(x, w, y, rows, cols, k);
    else
        project<4, 8, 1, true><<<cols / 16, 256>>>(x, w, y, rows, cols, k);
}

static bool tryProject(const B *x, const uint8_t *w, B *y, int rows, int cols, int k) {
    if (rows < 2 || rows >= 32 || cols % 16 || k % 256 || FastllmCudaRuntimeArch() < 80 ||
        (uintptr_t(x) & 15) || (uintptr_t(w) & 3)) return false;
    if (rows <= 8) {
        if (cols < 16384 && k <= 6656)
            project<1, 4, 8><<<dim3(cols / 16, 1), 128>>>(x, w, y, rows, cols, k);
        else
            project<1, 8, 4><<<dim3(cols / 16, 1), 256>>>(x, w, y, rows, cols, k);
    } else if (rows <= 16 && cols < 16384 && k <= 6656) {
        project<2, 4, 4><<<dim3(cols / 16, 1), 128>>>(x, w, y, rows, cols, k);
    } else if (rows <= 16 && cols < 16384) {
        project<1, 8, 4><<<dim3(cols / 16, 2), 256>>>(x, w, y, rows, cols, k);
    } else {
        project<4, 8, 2><<<dim3(cols / 16, 1), 256>>>(x, w, y, rows, cols, k);
    }
    return true;
}
} // namespace compact_mma
