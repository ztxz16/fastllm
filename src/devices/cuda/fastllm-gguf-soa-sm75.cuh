#pragma once

#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fastllm_gguf_soa_sm75 {

// Zero-padding R_TILE=32 Tile-Local True SoA layouts for SM75 dense projections.
// Exact same byte count as AoS (0 B extra VRAM), 16B/64B aligned per-plane loads.
struct alignas(16) Q6KSoATile32 {
    uint4 ql[8][32];    // 4096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint2 qh[8][32];    // 2048 B: [kc=0..7][lane=0..31], linear K-contiguous 32 high-2b pairs
    uint4 sc[32];       //  512 B: [lane=0..31], 16 int8 scales
    uint16_t d[32];     //   64 B: [lane=0..31], fp16 d bits
};
static_assert(sizeof(Q6KSoATile32) == 32 * 210, "Q6KSoATile32 must have 0 B padding");

struct alignas(16) Q5KSoATile32 {
    uint4 qs[8][32];    // 4096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint32_t qh[8][32]; // 1024 B: [kc=0..7][lane=0..31], 32 high-1b bits
    uint4 dm_sc[32];    //  512 B: [lane=0..31], half2 dm (4 B) + scales[12] (12 B)
};
static_assert(sizeof(Q5KSoATile32) == 32 * 176, "Q5KSoATile32 must have 0 B padding");

struct alignas(16) Q4KSoATile32 {
    uint4 qs[8][32];    // 4096 B: [kc=0..7][lane=0..31], linear K-contiguous 32 low-4b nibbles
    uint4 dm_sc[32];    //  512 B: [lane=0..31], half2 dm (4 B) + scales[12] (12 B)
};
static_assert(sizeof(Q4KSoATile32) == 32 * 144, "Q4KSoATile32 must have 0 B padding");

struct alignas(16) IQ4XSSoATile32 {
    uint4 qs[8][32];    // 4096 B: [kc=0..7][lane=0..31], GGML 16B nibble layout (lo=0..15, hi=16..31)
    uint2 d_sc[32];     //  256 B: [lane=0..31], x = d | (scales_h << 16), y = scales_l[0..3]
};
static_assert(sizeof(IQ4XSSoATile32) == 32 * 136, "IQ4XSSoATile32 must have 0 B padding");

// 16B-aligned transient activation block (48 B per 32 elements = 3x int4 loads,
// precomputed fp32 scale and exact s0/s1 sums for Q6_K/Q5_K/Q4_K).
struct alignas(16) SoaQ8Block {
    int4 qlo;
    int4 qhi;
    float d;
    int s0;     // sum(qlo[0..15])
    int s1;     // sum(qhi[16..31])
    int s32;    // s0 + s1
};
static_assert(sizeof(SoaQ8Block) == 48, "SoaQ8Block must be 48 B");

struct RawQ4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(RawQ4KBlock) == 144, "RawQ4KBlock size");

struct RawQ5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(RawQ5KBlock) == 176, "RawQ5KBlock size");

struct RawQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(RawQ6KBlock) == 210, "RawQ6KBlock size");

struct RawIQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(RawIQ4XSBlock) == 136, "RawIQ4XSBlock size");

constexpr int kTypeQ4K = 12;
constexpr int kTypeQ5K = 13;
constexpr int kTypeQ6K = 14;
constexpr int kTypeIQ4XS = 23;

inline constexpr bool IsSupportedType(int ggmlType) {
    return ggmlType == kTypeQ4K || ggmlType == kTypeQ5K ||
           ggmlType == kTypeQ6K || ggmlType == kTypeIQ4XS;
}

inline constexpr size_t BlockBytes(int ggmlType) {
    return ggmlType == kTypeQ4K ? 144u :
           ggmlType == kTypeQ5K ? 176u :
           ggmlType == kTypeQ6K ? 210u :
           ggmlType == kTypeIQ4XS ? 136u : 0u;
}

inline constexpr bool IsSupportedShape(int ggmlType, int cols, int rows) {
    return IsSupportedType(ggmlType) && cols > 0 && (cols % 256) == 0 && rows >= 512 && (rows % 32) == 0;
}

inline constexpr size_t SoaQ8Bytes(int ncols, int n_in) {
    return size_t(ncols) * size_t(n_in >> 5) * sizeof(SoaQ8Block);
}

template <int TY> struct SoaTileOf;
template <> struct SoaTileOf<kTypeQ6K> { using Type = Q6KSoATile32; };
template <> struct SoaTileOf<kTypeQ5K> { using Type = Q5KSoATile32; };
template <> struct SoaTileOf<kTypeQ4K> { using Type = Q4KSoATile32; };
template <> struct SoaTileOf<kTypeIQ4XS> { using Type = IQ4XSSoATile32; };

__device__ __forceinline__ int Dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

template <typename T>
__device__ __forceinline__ float ToFloatVal(T v) {
    if constexpr (std::is_same<T, half>::value) {
        return __half2float(v);
    } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        return __bfloat162float(v);
    } else {
        return static_cast<float>(v);
    }
}

template <typename OutT, int StoreMode>
__device__ __forceinline__ void StoreOutVal(OutT *dst, float v) {
    if constexpr (StoreMode == 1) {
        if constexpr (std::is_same<OutT, half>::value) {
            *dst = __float2half(__half2float(*dst) + v);
        } else if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            *dst = __float2bfloat16(__bfloat162float(*dst) + v);
        } else {
            *dst = *dst + v;
        }
    } else {
        if constexpr (std::is_same<OutT, half>::value) {
            *dst = __float2half(v);
        } else if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            *dst = __float2bfloat16(v);
        } else {
            *dst = v;
        }
    }
}

__device__ __forceinline__ void Iq4nlTable16(uint32_t q4, uint32_t &lo, uint32_t &hi) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(t0, t1, q4);
    const uint32_t h0 = __byte_perm(t2, t3, q4);
    const uint32_t m0 = __byte_perm(l0, h0, sel);
    const uint32_t l1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t h1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t m1 = __byte_perm(l1, h1, sel >> 16);
    lo = __byte_perm(m0, m1, 0x6420);
    hi = __byte_perm(m0, m1, 0x7531);
}

__device__ __forceinline__ void K4ScaleMin(const uint4 &dm_sc, int kc, int &sc_out, int &mn_out) {
    auto sb_byte = [&](int j) -> uint32_t {
        const uint32_t w = (j < 4) ? dm_sc.y : ((j < 8) ? dm_sc.z : dm_sc.w);
        return (w >> (8 * (j & 3))) & 0xFFu;
    };
    if (kc < 4) {
        sc_out = int(sb_byte(kc) & 63u);
        mn_out = int(sb_byte(kc + 4) & 63u);
    } else {
        sc_out = int((sb_byte(kc + 4) & 15u) | ((sb_byte(kc - 4) >> 6) << 4));
        mn_out = int((sb_byte(kc + 4) >> 4) | ((sb_byte(kc) >> 6) << 4));
    }
}

// GPU STREAMING REPACK KERNELS (AoS -> Tile32 SoA, 0 B padding)
__device__ __forceinline__ uint8_t ReadQ6KU6(const RawQ6KBlock &b, int idx) {
    const int h = idx >> 7;
    const int rem = idx & 127;
    const int qgrp = rem >> 5;
    const int l = rem & 31;
    const uint8_t *ql = b.ql + 64 * h;
    const uint8_t *qh = b.qh + 32 * h;
    const uint8_t lb = ql[((qgrp & 1) ? 32 : 0) + l];
    const uint8_t lo = (qgrp >= 2) ? (lb >> 4) : (lb & 0x0Fu);
    const uint8_t hi = (qh[l] >> (2 * qgrp)) & 3u;
    return uint8_t(lo | (hi << 4));
}

__global__ void __launch_bounds__(32) RepackQ6KToSoa32Kernel(
    const RawQ6KBlock *__restrict__ src, Q6KSoATile32 *__restrict__ dst, int n_sb) {
    const int rt = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = rt * 32 + lane;

    const RawQ6KBlock &b = src[size_t(row) * n_sb + sb];
    Q6KSoATile32 &tile = dst[size_t(rt) * n_sb + sb];

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const int base = kc * 32;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t h0 = 0, h1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q00 = ReadQ6KU6(b, base +  0 + i);
            const uint8_t q04 = ReadQ6KU6(b, base +  4 + i);
            const uint8_t q08 = ReadQ6KU6(b, base +  8 + i);
            const uint8_t q12 = ReadQ6KU6(b, base + 12 + i);
            const uint8_t q16 = ReadQ6KU6(b, base + 16 + i);
            const uint8_t q20 = ReadQ6KU6(b, base + 20 + i);
            const uint8_t q24 = ReadQ6KU6(b, base + 24 + i);
            const uint8_t q28 = ReadQ6KU6(b, base + 28 + i);
            u0 |= uint32_t((q00 & 0x0Fu) | ((q04 & 0x0Fu) << 4)) << (8 * i);
            u1 |= uint32_t((q08 & 0x0Fu) | ((q12 & 0x0Fu) << 4)) << (8 * i);
            u2 |= uint32_t((q16 & 0x0Fu) | ((q20 & 0x0Fu) << 4)) << (8 * i);
            u3 |= uint32_t((q24 & 0x0Fu) | ((q28 & 0x0Fu) << 4)) << (8 * i);
            const uint8_t b0 = ((q00 >> 4) & 3u) | (((q04 >> 4) & 3u) << 2)
                             | (((q08 >> 4) & 3u) << 4) | (((q12 >> 4) & 3u) << 6);
            const uint8_t b1 = ((q16 >> 4) & 3u) | (((q20 >> 4) & 3u) << 2)
                             | (((q24 >> 4) & 3u) << 4) | (((q28 >> 4) & 3u) << 6);
            h0 |= uint32_t(b0) << (8 * i);
            h1 |= uint32_t(b1) << (8 * i);
        }
        tile.ql[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = make_uint2(h0, h1);
    }

    uint32_t scw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        scw[i] = uint32_t(uint8_t(b.scales[4 * i + 0]))
               | (uint32_t(uint8_t(b.scales[4 * i + 1])) << 8)
               | (uint32_t(uint8_t(b.scales[4 * i + 2])) << 16)
               | (uint32_t(uint8_t(b.scales[4 * i + 3])) << 24);
    }
    tile.sc[lane] = make_uint4(scw[0], scw[1], scw[2], scw[3]);
    tile.d[lane] = *reinterpret_cast<const uint16_t *>(&b.d);
}

__global__ void __launch_bounds__(32) RepackQ5KToSoa32Kernel(
    const RawQ5KBlock *__restrict__ src, Q5KSoATile32 *__restrict__ dst, int n_sb) {
    const int rt = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = rt * 32 + lane;

    const RawQ5KBlock &b = src[size_t(row) * n_sb + sb];
    Q5KSoATile32 &tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t *hdr = reinterpret_cast<const uint32_t *>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t *qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        uint32_t qh_w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);

            uint8_t hb = 0;
            hb |= (((b.qh[ 0 + i] >> kc) & 1u) << 0);
            hb |= (((b.qh[ 4 + i] >> kc) & 1u) << 1);
            hb |= (((b.qh[ 8 + i] >> kc) & 1u) << 2);
            hb |= (((b.qh[12 + i] >> kc) & 1u) << 3);
            hb |= (((b.qh[16 + i] >> kc) & 1u) << 4);
            hb |= (((b.qh[20 + i] >> kc) & 1u) << 5);
            hb |= (((b.qh[24 + i] >> kc) & 1u) << 6);
            hb |= (((b.qh[28 + i] >> kc) & 1u) << 7);
            qh_w |= uint32_t(hb) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
        tile.qh[kc][lane] = qh_w;
    }
}

__global__ void __launch_bounds__(32) RepackQ4KToSoa32Kernel(
    const RawQ4KBlock *__restrict__ src, Q4KSoATile32 *__restrict__ dst, int n_sb) {
    const int rt = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = rt * 32 + lane;

    const RawQ4KBlock &b = src[size_t(row) * n_sb + sb];
    Q4KSoATile32 &tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t *hdr = reinterpret_cast<const uint32_t *>(&b);
    tile.dm_sc[lane] = make_uint4(hdr[0], hdr[1], hdr[2], hdr[3]);

#pragma unroll 1
    for (int kc = 0; kc < 8; ++kc) {
        const uint8_t *qs32 = b.qs + 32 * (kc >> 1);
        const int hi_sh = (kc & 1) ? 4 : 0;
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t n00 = (qs32[ 0 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n04 = (qs32[ 4 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n08 = (qs32[ 8 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n12 = (qs32[12 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n16 = (qs32[16 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n20 = (qs32[20 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n24 = (qs32[24 + i] >> hi_sh) & 0x0Fu;
            const uint8_t n28 = (qs32[28 + i] >> hi_sh) & 0x0Fu;
            u0 |= uint32_t(n00 | (n04 << 4)) << (8 * i);
            u1 |= uint32_t(n08 | (n12 << 4)) << (8 * i);
            u2 |= uint32_t(n16 | (n20 << 4)) << (8 * i);
            u3 |= uint32_t(n24 | (n28 << 4)) << (8 * i);
        }
        tile.qs[kc][lane] = make_uint4(u0, u1, u2, u3);
    }
}

__global__ void __launch_bounds__(32) RepackIQ4XSToSoa32Kernel(
    const RawIQ4XSBlock *__restrict__ src, IQ4XSSoATile32 *__restrict__ dst, int n_sb) {
    const int rt = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = rt * 32 + lane;

    const RawIQ4XSBlock &b = src[size_t(row) * n_sb + sb];
    IQ4XSSoATile32 &tile = dst[size_t(rt) * n_sb + sb];

    const uint32_t *hdr = reinterpret_cast<const uint32_t *>(&b);
    tile.d_sc[lane] = make_uint2(hdr[0], hdr[1]);

    const uint32_t *q32 = reinterpret_cast<const uint32_t *>(b.qs);
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        tile.qs[kc][lane] = make_uint4(q32[kc * 4 + 0], q32[kc * 4 + 1], q32[kc * 4 + 2], q32[kc * 4 + 3]);
    }
}

inline bool RepackInplace(int ty, void *d_weights, int n_in, int n_out, cudaStream_t st) {
    if (!IsSupportedShape(ty, n_in, n_out) || !d_weights || (reinterpret_cast<uintptr_t>(d_weights) & 15)) {
        return false;
    }
    const size_t blk_b = BlockBytes(ty);
    const int n_sb = n_in >> 8;
    const size_t tile_bytes = 32u * size_t(n_sb) * blk_b;
    const int n_tiles = n_out >> 5;
    const size_t total_bytes = size_t(n_tiles) * tile_bytes;
    const size_t max_scratch = size_t(16) * 1024 * 1024;
    const size_t scratch_bytes = std::max(tile_bytes, std::min(total_bytes, max_scratch));
    const int chunk_tiles = int(std::min<size_t>(size_t(n_tiles), scratch_bytes / tile_bytes));
    if (chunk_tiles <= 0) return false;

    void *d_scratch = nullptr;
    if (cudaMalloc(&d_scratch, size_t(chunk_tiles) * tile_bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    auto *base = static_cast<uint8_t *>(d_weights);
    bool ok = true;
    for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
        const int nt = std::min(chunk_tiles, n_tiles - t0);
        const size_t off = size_t(t0) * tile_bytes;
        const size_t len = size_t(nt) * tile_bytes;
        const dim3 grid(unsigned(nt), unsigned(n_sb), 1u);
        switch (ty) {
            case kTypeQ6K:
                RepackQ6KToSoa32Kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const RawQ6KBlock *>(base + off),
                    reinterpret_cast<Q6KSoATile32 *>(d_scratch), n_sb);
                break;
            case kTypeQ5K:
                RepackQ5KToSoa32Kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const RawQ5KBlock *>(base + off),
                    reinterpret_cast<Q5KSoATile32 *>(d_scratch), n_sb);
                break;
            case kTypeQ4K:
                RepackQ4KToSoa32Kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const RawQ4KBlock *>(base + off),
                    reinterpret_cast<Q4KSoATile32 *>(d_scratch), n_sb);
                break;
            case kTypeIQ4XS:
                RepackIQ4XSToSoa32Kernel<<<grid, 32, 0, st>>>(
                    reinterpret_cast<const RawIQ4XSBlock *>(base + off),
                    reinterpret_cast<IQ4XSSoATile32 *>(d_scratch), n_sb);
                break;
            default:
                ok = false;
                break;
        }
        if (!ok || cudaMemcpyAsync(base + off, d_scratch, len, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (ok) ok = (cudaStreamSynchronize(st) == cudaSuccess);
    cudaFree(d_scratch);
    // A failed copy may leave part of the original allocation transformed.
    // Only failures before the first write can safely take the old path.
    if (!ok || cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("SM75 GGUF projection weight conversion failed");
    return true;
}

// FAST 16B-ALIGNED ACTIVATION QUANTIZATION (SoaQ8Block)
template <typename InT, bool Permuted = false>
__global__ void __launch_bounds__(256) QuantizeToSoaQ8Kernel(
    const InT *__restrict__ x, SoaQ8Block *__restrict__ dst,
    int n_in, int ncols, int keyHeads, int groups, int headDim) {
    const int n_q8 = n_in >> 5;
    const int warp_global = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (warp_global >= ncols * n_q8) return;

    const int m = warp_global / n_q8;
    const int qb = warp_global % n_q8;
    const int col = qb * 32 + lane;
    int src = col;
    if constexpr (Permuted) {
        const int head = col / headDim;
        src = ((head % keyHeads) * groups + head / keyHeads) * headDim + (col % headDim);
    }

    const float xi = ToFloatVal(x[size_t(m) * n_in + src]);
    float amax = fabsf(xi);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float d_raw = amax * (1.0f / 127.0f);
    const float d = __half2float(__float2half(d_raw));
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const int qi = __float2int_rn(xi * inv_d);

    const uint32_t qb8 = uint32_t(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb8, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb8, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb8, 3);
    const int packed4 = int(qb8 | (q1 << 8) | (q2 << 16) | (q3 << 24));

    int s = qi;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, mask);
    }
    const int s0 = __shfl_sync(0xffffffffu, s, 0);
    const int s1 = __shfl_sync(0xffffffffu, s, 16);

    SoaQ8Block *out = dst + warp_global;
    if ((lane & 3) == 0) {
        reinterpret_cast<int *>(out)[lane >> 2] = packed4;
    }
    if (lane == 0) {
        out->d = d;
        out->s0 = s0;
        out->s1 = s1;
        out->s32 = s0 + s1;
    }
}

template <typename InT, bool Permuted = false>
inline void QuantizeToSoaQ8(const InT *x, SoaQ8Block *dst, int n_in, int ncols, cudaStream_t st,
                            int keyHeads = 0, int groups = 0, int headDim = 0) {
    const int total_warps = ncols * (n_in >> 5);
    const int warps_per_cta = 8;
    const unsigned grid = unsigned((total_warps + warps_per_cta - 1) / warps_per_cta);
    QuantizeToSoaQ8Kernel<InT, Permuted><<<grid, 256, 0, st>>>(x, dst, n_in, ncols, keyHeads, groups, headDim);
}

// Fast 128-bit SMEM loader from SoaQ8Block (3x LDG.128 per block, 0 DP4A overhead!)
template <int TY, int NCOLS, int QB_STRIDE>
__device__ __forceinline__ void LoadSoaQ8ToSmem(
    const SoaQ8Block *__restrict__ x, int n_q8, int qb0, int n_load, int tid, int nthreads,
    int4 (&sx_qs)[QB_STRIDE][NCOLS][2],
    float (&sx_d8)[QB_STRIDE][NCOLS],
    int (&sx_s)[(TY == kTypeQ6K ? QB_STRIDE * 2 : (TY == kTypeIQ4XS ? 1 : QB_STRIDE))][NCOLS]) {
    const int total = NCOLS * n_load;
    for (int idx = tid; idx < total; idx += nthreads) {
        const int m = idx / n_load;
        const int lq = idx % n_load;
        const SoaQ8Block *xb = x + size_t(m) * n_q8 + qb0 + lq;
        sx_qs[lq][m][0] = __ldg(&xb->qlo);
        sx_qs[lq][m][1] = __ldg(&xb->qhi);
        const int4 meta = __ldg(reinterpret_cast<const int4 *>(&xb->d));
        sx_d8[lq][m] = __int_as_float(meta.x);
        if constexpr (TY == kTypeQ6K) {
            sx_s[lq * 2 + 0][m] = -32 * meta.y;
            sx_s[lq * 2 + 1][m] = -32 * meta.z;
        } else if constexpr (TY == kTypeQ5K || TY == kTypeQ4K) {
            sx_s[lq][m] = meta.w;
        }
    }
}

// SUPERBLOCK EVALUATOR (Q6_K / Q5_K / Q4_K / IQ4_XS)
template <int TY, int NCOLS, int QB_STRIDE>
__device__ __forceinline__ void EvalSuperblockDp4a(
    const typename SoaTileOf<TY>::Type *__restrict__ T,
    int lane, int qb_base,
    const int4 (&sx_qs)[QB_STRIDE][NCOLS][2],
    const float (&sx_d8)[QB_STRIDE][NCOLS],
    const int (&sx_s)[(TY == kTypeQ6K ? QB_STRIDE * 2 : (TY == kTypeIQ4XS ? 1 : QB_STRIDE))][NCOLS],
    float (&acc)[NCOLS]) {

    if constexpr (TY == kTypeQ6K) {
        const uint4 sc_vec = __ldcs(&T->sc[lane]);
        const uint16_t d_bits = __ldcs(&T->d[lane]);
        const float dw = __half2float(*reinterpret_cast<const half *>(&d_bits));

        float sb_acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;

        uint4 ql_cur = __ldcs(&T->ql[0][lane]);
        uint2 qh_cur = __ldcs(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 ql_nxt;
            uint2 qh_nxt;
            if (kc + 1 < 8) {
                ql_nxt = __ldcs(&T->ql[kc + 1][lane]);
                qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
            const int sh = (kc & 1) ? 16 : 0;
            const int sc0 = int(int8_t((scw >> (sh + 0)) & 0xFFu));
            const int sc1 = int(int8_t((scw >> (sh + 8)) & 0xFFu));

            const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
            const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;
            const int q0 = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
            const int q1 = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
            const int q2 = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
            const int q3 = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
            const int q4 = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
            const int q5 = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
            const int q6 = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
            const int q7 = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int d0 = sx_s[qb * 2 + 0][m];
                d0 = Dp4a(q0, xlo.x, d0); d0 = Dp4a(q1, xlo.y, d0);
                d0 = Dp4a(q2, xlo.z, d0); d0 = Dp4a(q3, xlo.w, d0);
                int d1 = sx_s[qb * 2 + 1][m];
                d1 = Dp4a(q4, xhi.x, d1); d1 = Dp4a(q5, xhi.y, d1);
                d1 = Dp4a(q6, xhi.z, d1); d1 = Dp4a(q7, xhi.w, d1);
                sb_acc[m] += sx_d8[qb][m] * __int2float_rn(d0 * sc0 + d1 * sc1);
            }
            if (kc + 1 < 8) {
                ql_cur = ql_nxt;
                qh_cur = qh_nxt;
            }
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];

    } else if constexpr (TY == kTypeQ5K || TY == kTypeQ4K) {
        const uint4 dm_sc = __ldcs(&T->dm_sc[lane]);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_sc.x));

        float sb_d[NCOLS], sb_m[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            sb_d[m] = 0.0f;
            sb_m[m] = 0.0f;
        }

        uint4 qs_cur = __ldcs(&T->qs[0][lane]);
        uint32_t qh_cur = 0;
        if constexpr (TY == kTypeQ5K) qh_cur = __ldcs(&T->qh[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            uint32_t qh_nxt = 0;
            if (kc + 1 < 8) {
                qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
                if constexpr (TY == kTypeQ5K) qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            const int qb = qb_base + kc;
            int sc = 0, mn = 0;
            K4ScaleMin(dm_sc, kc, sc, mn);

            const uint32_t u0 = qs_cur.x, u1 = qs_cur.y, u2 = qs_cur.z, u3 = qs_cur.w;
            int q0 = int(u0 & 0x0f0f0f0fu);
            int q1 = int((u0 >> 4) & 0x0f0f0f0fu);
            int q2 = int(u1 & 0x0f0f0f0fu);
            int q3 = int((u1 >> 4) & 0x0f0f0f0fu);
            int q4 = int(u2 & 0x0f0f0f0fu);
            int q5 = int((u2 >> 4) & 0x0f0f0f0fu);
            int q6 = int(u3 & 0x0f0f0f0fu);
            int q7 = int((u3 >> 4) & 0x0f0f0f0fu);
            if constexpr (TY == kTypeQ5K) {
                q0 |= int(((qh_cur >> 0) & 0x01010101u) << 4);
                q1 |= int(((qh_cur >> 1) & 0x01010101u) << 4);
                q2 |= int(((qh_cur >> 2) & 0x01010101u) << 4);
                q3 |= int(((qh_cur >> 3) & 0x01010101u) << 4);
                q4 |= int(((qh_cur >> 4) & 0x01010101u) << 4);
                q5 |= int(((qh_cur >> 5) & 0x01010101u) << 4);
                q6 |= int(((qh_cur >> 6) & 0x01010101u) << 4);
                q7 |= int(((qh_cur >> 7) & 0x01010101u) << 4);
            }

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = Dp4a(q0, xlo.x, dot); dot = Dp4a(q1, xlo.y, dot);
                dot = Dp4a(q2, xlo.z, dot); dot = Dp4a(q3, xlo.w, dot);
                dot = Dp4a(q4, xhi.x, dot); dot = Dp4a(q5, xhi.y, dot);
                dot = Dp4a(q6, xhi.z, dot); dot = Dp4a(q7, xhi.w, dot);
                const float d8 = sx_d8[qb][m];
                sb_d[m] += d8 * __int2float_rn(dot * sc);
                sb_m[m] += d8 * __int2float_rn(sx_s[qb][m] * mn);
            }
            if (kc + 1 < 8) {
                qs_cur = qs_nxt;
                if constexpr (TY == kTypeQ5K) qh_cur = qh_nxt;
            }
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += fmaf(dmf.x, sb_d[m], -dmf.y * sb_m[m]);

    } else {
        const uint2 d_sc = __ldcs(&T->d_sc[lane]);
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half *>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;

        float sb_acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;

        uint4 qs_cur = __ldcs(&T->qs[0][lane]);

#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            if (kc + 1 < 8) qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
            const int qb = qb_base + kc;
            const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) |
                               (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;

            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            Iq4nlTable16(qs_cur.x, q0, q4);
            Iq4nlTable16(qs_cur.y, q1, q5);
            Iq4nlTable16(qs_cur.z, q2, q6);
            Iq4nlTable16(qs_cur.w, q3, q7);

#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[qb][m][0];
                const int4 xhi = sx_qs[qb][m][1];
                int dot = 0;
                dot = Dp4a(int(q0), xlo.x, dot); dot = Dp4a(int(q1), xlo.y, dot);
                dot = Dp4a(int(q2), xlo.z, dot); dot = Dp4a(int(q3), xlo.w, dot);
                dot = Dp4a(int(q4), xhi.x, dot); dot = Dp4a(int(q5), xhi.y, dot);
                dot = Dp4a(int(q6), xhi.z, dot); dot = Dp4a(int(q7), xhi.w, dot);
                sb_acc[m] += sx_d8[qb][m] * __int2float_rn(dot * ls);
            }
            if (kc + 1 < 8) qs_cur = qs_nxt;
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
    }
}

// Overlapped DRAM weight prefetch + L2 Q8 load superblock evaluator (for Split-K warps).
// Issues weight header + kc=0 __ldcs BEFORE LoadSoaQ8ToSmem so DRAM latency overlaps Q8 staging.
template <int TY, int NCOLS>
__device__ __forceinline__ void EvalSuperblockDp4aWithLoad(
    const typename SoaTileOf<TY>::Type *__restrict__ T,
    const SoaQ8Block *__restrict__ x, int n_q8, int sb, int lane,
    int4 (&sx_qs)[8][NCOLS][2],
    float (&sx_d8)[8][NCOLS],
    int (&sx_s)[(TY == kTypeQ6K ? 16 : (TY == kTypeIQ4XS ? 1 : 8))][NCOLS],
    float (&acc)[NCOLS]) {

    if constexpr (TY == kTypeQ6K) {
        const uint4 sc_vec = __ldcs(&T->sc[lane]);
        const uint16_t d_bits = __ldcs(&T->d[lane]);
        uint4 ql_cur = __ldcs(&T->ql[0][lane]);
        uint2 qh_cur = __ldcs(&T->qh[0][lane]);
        LoadSoaQ8ToSmem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, lane, 32, sx_qs, sx_d8, sx_s);
        __syncwarp();
        const float dw = __half2float(*reinterpret_cast<const half *>(&d_bits));
        float sb_acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 ql_nxt; uint2 qh_nxt;
            if (kc + 1 < 8) {
                ql_nxt = __ldcs(&T->ql[kc + 1][lane]);
                qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
            const int sh = (kc & 1) ? 16 : 0;
            const int sc0 = int(int8_t((scw >> (sh + 0)) & 0xFFu));
            const int sc1 = int(int8_t((scw >> (sh + 8)) & 0xFFu));
            const uint32_t u0 = ql_cur.x, u1 = ql_cur.y, u2 = ql_cur.z, u3 = ql_cur.w;
            const uint32_t h0 = qh_cur.x, h1 = qh_cur.y;
            const int q0 = int((u0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x30303030u));
            const int q1 = int(((u0 >> 4) & 0x0f0f0f0fu) | ((h0 << 2) & 0x30303030u));
            const int q2 = int((u1 & 0x0f0f0f0fu) | (h0 & 0x30303030u));
            const int q3 = int(((u1 >> 4) & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
            const int q4 = int((u2 & 0x0f0f0f0fu) | ((h1 << 4) & 0x30303030u));
            const int q5 = int(((u2 >> 4) & 0x0f0f0f0fu) | ((h1 << 2) & 0x30303030u));
            const int q6 = int((u3 & 0x0f0f0f0fu) | (h1 & 0x30303030u));
            const int q7 = int(((u3 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[kc][m][0];
                const int4 xhi = sx_qs[kc][m][1];
                int d0 = sx_s[kc * 2 + 0][m];
                d0 = Dp4a(q0, xlo.x, d0); d0 = Dp4a(q1, xlo.y, d0);
                d0 = Dp4a(q2, xlo.z, d0); d0 = Dp4a(q3, xlo.w, d0);
                int d1 = sx_s[kc * 2 + 1][m];
                d1 = Dp4a(q4, xhi.x, d1); d1 = Dp4a(q5, xhi.y, d1);
                d1 = Dp4a(q6, xhi.z, d1); d1 = Dp4a(q7, xhi.w, d1);
                sb_acc[m] += sx_d8[kc][m] * __int2float_rn(d0 * sc0 + d1 * sc1);
            }
            if (kc + 1 < 8) { ql_cur = ql_nxt; qh_cur = qh_nxt; }
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
    } else if constexpr (TY == kTypeQ5K || TY == kTypeQ4K) {
        const uint4 dm_sc = __ldcs(&T->dm_sc[lane]);
        uint4 qs_cur = __ldcs(&T->qs[0][lane]);
        uint32_t qh_cur = 0;
        if constexpr (TY == kTypeQ5K) qh_cur = __ldcs(&T->qh[0][lane]);
        LoadSoaQ8ToSmem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, lane, 32, sx_qs, sx_d8, sx_s);
        __syncwarp();
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_sc.x));
        float sb_d[NCOLS], sb_m[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) { sb_d[m] = 0.0f; sb_m[m] = 0.0f; }
#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt; uint32_t qh_nxt = 0;
            if (kc + 1 < 8) {
                qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
                if constexpr (TY == kTypeQ5K) qh_nxt = __ldcs(&T->qh[kc + 1][lane]);
            }
            int sc = 0, mn = 0;
            K4ScaleMin(dm_sc, kc, sc, mn);
            const uint32_t u0 = qs_cur.x, u1 = qs_cur.y, u2 = qs_cur.z, u3 = qs_cur.w;
            int q0 = int(u0 & 0x0f0f0f0fu), q1 = int((u0 >> 4) & 0x0f0f0f0fu);
            int q2 = int(u1 & 0x0f0f0f0fu), q3 = int((u1 >> 4) & 0x0f0f0f0fu);
            int q4 = int(u2 & 0x0f0f0f0fu), q5 = int((u2 >> 4) & 0x0f0f0f0fu);
            int q6 = int(u3 & 0x0f0f0f0fu), q7 = int((u3 >> 4) & 0x0f0f0f0fu);
            if constexpr (TY == kTypeQ5K) {
                q0 |= int(((qh_cur >> 0) & 0x01010101u) << 4);
                q1 |= int(((qh_cur >> 1) & 0x01010101u) << 4);
                q2 |= int(((qh_cur >> 2) & 0x01010101u) << 4);
                q3 |= int(((qh_cur >> 3) & 0x01010101u) << 4);
                q4 |= int(((qh_cur >> 4) & 0x01010101u) << 4);
                q5 |= int(((qh_cur >> 5) & 0x01010101u) << 4);
                q6 |= int(((qh_cur >> 6) & 0x01010101u) << 4);
                q7 |= int(((qh_cur >> 7) & 0x01010101u) << 4);
            }
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[kc][m][0];
                const int4 xhi = sx_qs[kc][m][1];
                int dot = 0;
                dot = Dp4a(q0, xlo.x, dot); dot = Dp4a(q1, xlo.y, dot);
                dot = Dp4a(q2, xlo.z, dot); dot = Dp4a(q3, xlo.w, dot);
                dot = Dp4a(q4, xhi.x, dot); dot = Dp4a(q5, xhi.y, dot);
                dot = Dp4a(q6, xhi.z, dot); dot = Dp4a(q7, xhi.w, dot);
                const float d8 = sx_d8[kc][m];
                sb_d[m] += d8 * __int2float_rn(dot * sc);
                sb_m[m] += d8 * __int2float_rn(sx_s[kc][m] * mn);
            }
            if (kc + 1 < 8) {
                qs_cur = qs_nxt;
                if constexpr (TY == kTypeQ5K) qh_cur = qh_nxt;
            }
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += fmaf(dmf.x, sb_d[m], -dmf.y * sb_m[m]);
    } else {
        const uint2 d_sc = __ldcs(&T->d_sc[lane]);
        uint4 qs_cur = __ldcs(&T->qs[0][lane]);
        LoadSoaQ8ToSmem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, lane, 32, sx_qs, sx_d8, sx_s);
        __syncwarp();
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half *>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;
        float sb_acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) sb_acc[m] = 0.0f;
#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            uint4 qs_nxt;
            if (kc + 1 < 8) qs_nxt = __ldcs(&T->qs[kc + 1][lane]);
            const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) |
                               (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;
            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            Iq4nlTable16(qs_cur.x, q0, q4); Iq4nlTable16(qs_cur.y, q1, q5);
            Iq4nlTable16(qs_cur.z, q2, q6); Iq4nlTable16(qs_cur.w, q3, q7);
#pragma unroll
            for (int m = 0; m < NCOLS; ++m) {
                const int4 xlo = sx_qs[kc][m][0];
                const int4 xhi = sx_qs[kc][m][1];
                int dot = 0;
                dot = Dp4a(int(q0), xlo.x, dot); dot = Dp4a(int(q1), xlo.y, dot);
                dot = Dp4a(int(q2), xlo.z, dot); dot = Dp4a(int(q3), xlo.w, dot);
                dot = Dp4a(int(q4), xhi.x, dot); dot = Dp4a(int(q5), xhi.y, dot);
                dot = Dp4a(int(q6), xhi.z, dot); dot = Dp4a(int(q7), xhi.w, dot);
                sb_acc[m] += sx_d8[kc][m] * __int2float_rn(dot * ls);
            }
            if (kc + 1 < 8) qs_cur = qs_nxt;
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] += dw * sb_acc[m];
    }
}

template <int WARPS, int NCOLS, int S_DIM, bool AliasPartial>
struct SplitKSmemLayout;

template <int WARPS, int NCOLS, int S_DIM>
struct SplitKSmemLayout<WARPS, NCOLS, S_DIM, false> {
    struct {
        int4 sx_qs[WARPS][8][NCOLS][2];
        float sx_d8[WARPS][8][NCOLS];
        int sx_s[WARPS][S_DIM][NCOLS];
    } act;
    float partial[WARPS - 1][NCOLS][32];
};

template <int WARPS, int NCOLS, int S_DIM>
struct SplitKSmemLayout<WARPS, NCOLS, S_DIM, true> {
    union {
        struct {
            int4 sx_qs[WARPS][8][NCOLS][2];
            float sx_d8[WARPS][8][NCOLS];
            int sx_s[WARPS][S_DIM][NCOLS];
        } act;
        float partial[WARPS - 1][NCOLS][32];
    };
};

// KERNEL FAMILY A: Full-K SMEM64 SoA-DP4A (Persistent or Direct, Pair-capable)
template <int TY, int NCOLS, typename OutT, int StoreMode, bool Pair>
__launch_bounds__(128, 2)
__global__ void DenseSoaDp4aSmem64Kernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles0,
    const typename SoaTileOf<TY>::Type *__restrict__ tiles1,
    const SoaQ8Block *__restrict__ x,
    OutT *__restrict__ y0,
    OutT *__restrict__ y1,
    int n_in, int n_out0, int n_out1) {
    constexpr int MAX_QB = 64;
    constexpr int WARPS = 4;
    constexpr int S_DIM = (TY == kTypeQ6K ? MAX_QB * 2 : (TY == kTypeIQ4XS ? 1 : MAX_QB));
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int tiles_0 = n_out0 >> 5;
    const int total_tiles = Pair ? (tiles_0 + (n_out1 >> 5)) : tiles_0;

    __shared__ int4 sx_qs[MAX_QB][NCOLS][2];
    __shared__ float sx_d8[MAX_QB][NCOLS];
    __shared__ int sx_s[S_DIM][NCOLS];

    LoadSoaQ8ToSmem<TY, NCOLS, MAX_QB>(x, n_q8, 0, n_q8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s);
    __syncthreads();

    const int stride_tiles = int(gridDim.x) * WARPS;
    for (int gt = int(blockIdx.x) * WARPS + warp_id; gt < total_tiles; gt += stride_tiles) {
        const bool is_second = Pair && (gt >= tiles_0);
        const int rt = is_second ? (gt - tiles_0) : gt;
        const auto *tiles = is_second ? tiles1 : tiles0;
        OutT *y = is_second ? y1 : y0;
        const int n_out = is_second ? n_out1 : n_out0;
        const int row = rt * 32 + lane;

        float acc[NCOLS];
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

        const auto *tile_base = tiles + size_t(rt) * n_sb;
        for (int sb = 0; sb < n_sb; ++sb) {
            EvalSuperblockDp4a<TY, NCOLS, MAX_QB>(tile_base + sb, lane, sb * 8, sx_qs, sx_d8, sx_s, acc);
        }
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            StoreOutVal<OutT, StoreMode>(y + size_t(m) * n_out + row, acc[m]);
        }
    }
}

// KERNEL FAMILY B: Deterministic 4-Warp Split-K CTA (Medium n_out, Pair-capable)
template <int TY, int NCOLS, typename OutT, int StoreMode, bool Pair>
__launch_bounds__(128, 2)
__global__ void DenseSoaDp4aSplitK4WKernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles0,
    const typename SoaTileOf<TY>::Type *__restrict__ tiles1,
    const SoaQ8Block *__restrict__ x,
    OutT *__restrict__ y0,
    OutT *__restrict__ y1,
    int n_in, int n_out0, int n_out1) {
    constexpr int WARPS = 4;
    constexpr int S_DIM = (TY == kTypeQ6K ? 16 : (TY == kTypeIQ4XS ? 1 : 8));
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int gt = int(blockIdx.x);
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int tiles_0 = n_out0 >> 5;
    const bool is_second = Pair && (gt >= tiles_0);
    const int rt = is_second ? (gt - tiles_0) : gt;
    const auto *tiles = is_second ? tiles1 : tiles0;
    OutT *y = is_second ? y1 : y0;
    const int n_out = is_second ? n_out1 : n_out0;
    const int row = rt * 32 + lane;

    __shared__ int4 sx_qs[WARPS][8][NCOLS][2];
    __shared__ float sx_d8[WARPS][8][NCOLS];
    __shared__ int sx_s[WARPS][S_DIM][NCOLS];
    __shared__ float partial[WARPS - 1][NCOLS][32];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto *tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = warp_id; sb < n_sb; sb += WARPS) {
        EvalSuperblockDp4aWithLoad<TY, NCOLS>(
            tile_base + sb, x, n_q8, sb, lane, sx_qs[warp_id], sx_d8[warp_id], sx_s[warp_id], acc);
        __syncwarp();
    }

    if (warp_id > 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += partial[w][m][lane];
            StoreOutVal<OutT, StoreMode>(y + size_t(m) * n_out + row, v);
        }
    }
}

// ============================================================================
// 6. KERNEL FAMILY C: Deterministic 8-Warp Split-K CTA (Pair & K=2048/1-SB-per-warp)
// ============================================================================
template <int TY, int NCOLS, typename OutT, int StoreMode, bool Pair = false>
__launch_bounds__(256, 2)
__global__ void DenseSoaDp4aSplitK8WKernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles0,
    const typename SoaTileOf<TY>::Type *__restrict__ tiles1,
    const SoaQ8Block *__restrict__ x,
    OutT *__restrict__ y0,
    OutT *__restrict__ y1,
    int n_in, int n_out0, int n_out1) {
    constexpr int WARPS = 8;
    constexpr int S_DIM = (TY == kTypeQ6K ? 16 : (TY == kTypeIQ4XS ? 1 : 8));
    constexpr bool kAlias = (NCOLS > 6);
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int gt = int(blockIdx.x);
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;
    const int tiles_0 = n_out0 >> 5;
    const bool is_second = Pair && (gt >= tiles_0);
    const int rt = is_second ? (gt - tiles_0) : gt;
    const auto *tiles = is_second ? tiles1 : tiles0;
    OutT *y = is_second ? y1 : y0;
    const int n_out = is_second ? n_out1 : n_out0;
    const int row = rt * 32 + lane;

    __shared__ SplitKSmemLayout<WARPS, NCOLS, S_DIM, kAlias> smem;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto *tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = warp_id; sb < n_sb; sb += WARPS) {
        EvalSuperblockDp4aWithLoad<TY, NCOLS>(
            tile_base + sb, x, n_q8, sb, lane,
            smem.act.sx_qs[warp_id], smem.act.sx_d8[warp_id], smem.act.sx_s[warp_id], acc);
        __syncwarp();
    }

    if constexpr (kAlias) __syncthreads();
    if (warp_id > 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) smem.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += smem.partial[w][m][lane];
            StoreOutVal<OutT, StoreMode>(y + size_t(m) * n_out + row, v);
        }
    }
}

// ============================================================================
// 6B. KERNEL FAMILY C2: Deterministic 16-Warp Split-K CTA (Small n_out, K >= 4096)
//     1 CTA = 16 warps (512 threads) = 1 tile of 32 rows; 64 CTAs = 16 warps/SM!
//     Non-aliased SMEM for NCOLS <= 4 eliminates 1st __syncthreads(); union for NCOLS=5..8.
// ============================================================================
template <int TY, int NCOLS, typename OutT, int StoreMode>
__launch_bounds__(512, 1)
__global__ void DenseSoaDp4aSplitK16WKernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles,
    const SoaQ8Block *__restrict__ x,
    OutT *__restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS = 16;
    constexpr int S_DIM = (TY == kTypeQ6K ? 16 : (TY == kTypeIQ4XS ? 1 : 8));
    constexpr bool kAlias = (NCOLS > 4);
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int rt = int(blockIdx.x);
    const int row = rt * 32 + lane;
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;

    __shared__ SplitKSmemLayout<WARPS, NCOLS, S_DIM, kAlias> smem;

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const auto *tile_base = tiles + size_t(rt) * n_sb;
    for (int sb = warp_id; sb < n_sb; sb += WARPS) {
        EvalSuperblockDp4aWithLoad<TY, NCOLS>(
            tile_base + sb, x, n_q8, sb, lane,
            smem.act.sx_qs[warp_id], smem.act.sx_d8[warp_id], smem.act.sx_s[warp_id], acc);
        __syncwarp();
    }

    if constexpr (kAlias) __syncthreads();
    if (warp_id > 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) smem.partial[warp_id - 1][m][lane] = acc[m];
    }
    __syncthreads();
    if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) {
            float v = acc[m];
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) v += smem.partial[w][m][lane];
            StoreOutVal<OutT, StoreMode>(y + size_t(m) * n_out + row, v);
        }
    }
}

// KERNEL FAMILY D: Staged 1-SB SoA-DP4A (arbitrary K > 2048 & large n_out)
template <int TY, int NCOLS, typename OutT, int StoreMode>
__launch_bounds__(128, 2)
__global__ void DenseSoaDp4aStagedKernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles,
    const SoaQ8Block *__restrict__ x,
    OutT *__restrict__ y,
    int n_in, int n_out) {
    constexpr int WARPS = 4;
    constexpr int S_DIM = (TY == kTypeQ6K ? 16 : (TY == kTypeIQ4XS ? 1 : 8));
    const int warp_id = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int rt = int(blockIdx.x) * WARPS + warp_id;
    const int row = rt * 32 + lane;
    const int n_sb = n_in >> 8;
    const int n_q8 = n_in >> 5;

    __shared__ int4 sx_qs[8][NCOLS][2];
    __shared__ float sx_d8[8][NCOLS];
    __shared__ int sx_s[S_DIM][NCOLS];

    float acc[NCOLS];
#pragma unroll
    for (int m = 0; m < NCOLS; ++m) acc[m] = 0.0f;

    const bool valid = (row < n_out);
    const auto *tile_base = tiles + size_t(rt) * n_sb;

    for (int sb = 0; sb < n_sb; ++sb) {
        LoadSoaQ8ToSmem<TY, NCOLS, 8>(x, n_q8, sb * 8, 8, int(threadIdx.x), 128, sx_qs, sx_d8, sx_s);
        __syncthreads();
        if (valid) {
            EvalSuperblockDp4a<TY, NCOLS, 8>(tile_base + sb, lane, 0, sx_qs, sx_d8, sx_s, acc);
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int m = 0; m < NCOLS; ++m) StoreOutVal<OutT, StoreMode>(y + size_t(m) * n_out + row, acc[m]);
    }
}

// ============================================================================
// PREFILL / FALLBACK DEQUANT FROM TILE32 SoA (FP16 / FP32 / BF16)
// ============================================================================
template <int TY, typename DstT>
__global__ void __launch_bounds__(256) DequantSoa32Kernel(
    const typename SoaTileOf<TY>::Type *__restrict__ tiles,
    DstT *__restrict__ dst,
    int64_t nrows, int64_t n_in) {
    const int64_t n_sb = n_in >> 8;
    const size_t total_blks = size_t(nrows) * size_t(n_sb) * 8u;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    // One warp reads a single sub-block across all 32 lanes of the SoA tile.
    const int lane = int(idx & 31u);
    const int kc = int((idx >> 5) & 7u);
    const size_t tile = idx >> 8;
    const int64_t sb = int64_t(tile % size_t(n_sb));
    const int64_t row = int64_t(tile / size_t(n_sb)) * 32 + lane;
    const auto &T = tiles[tile];
    alignas(16) DstT out[32];

    if constexpr (TY == kTypeQ6K) {
        const uint4 sc_vec = T.sc[lane];
        const uint32_t scw = (kc < 2) ? sc_vec.x : ((kc < 4) ? sc_vec.y : ((kc < 6) ? sc_vec.z : sc_vec.w));
        const int sh = (kc & 1) ? 16 : 0;
        const float d = __half2float(*reinterpret_cast<const half *>(&T.d[lane]));
        const float s0 = d * float(int8_t((scw >> (sh + 0)) & 0xFFu));
        const float s1 = d * float(int8_t((scw >> (sh + 8)) & 0xFFu));
        const uint4 ql = T.ql[kc][lane];
        const uint2 qh = T.qh[kc][lane];
        const uint32_t u[4] = {ql.x, ql.y, ql.z, ql.w};
        const uint32_t h[2] = {qh.x, qh.y};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t uw = u[g >> 1];
            const uint32_t lo = (g & 1) ? ((uw >> 4) & 0x0f0f0f0fu) : (uw & 0x0f0f0f0fu);
            const uint32_t hw = h[g >> 2];
            const int hsh = 2 * (g & 3);
            const uint32_t hi = ((hw >> hsh) & 0x03030303u) << 4;
            const uint32_t qv = lo | hi;
            const float sf = (g < 4) ? s0 : s1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qi = int((qv >> (8 * i)) & 0xFFu) - 32;
                StoreOutVal<DstT, 0>(out + g * 4 + i, sf * float(qi));
            }
        }
    } else if constexpr (TY == kTypeQ5K || TY == kTypeQ4K) {
        const uint4 dm_sc = T.dm_sc[lane];
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_sc.x));
        int sc = 0, mn = 0;
        K4ScaleMin(dm_sc, kc, sc, mn);
        const float sf = dmf.x * float(sc);
        const float mf = dmf.y * float(mn);
        const uint4 qs = T.qs[kc][lane];
        const uint32_t u[4] = {qs.x, qs.y, qs.z, qs.w};
        uint32_t qh_w = 0;
        if constexpr (TY == kTypeQ5K) qh_w = T.qh[kc][lane];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t uw = u[g >> 1];
            uint32_t qv = (g & 1) ? ((uw >> 4) & 0x0f0f0f0fu) : (uw & 0x0f0f0f0fu);
            if constexpr (TY == kTypeQ5K) qv |= (((qh_w >> g) & 0x01010101u) << 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qi = int((qv >> (8 * i)) & 0xFFu);
                StoreOutVal<DstT, 0>(out + g * 4 + i, sf * float(qi) - mf);
            }
        }
    } else {
        const uint2 d_sc = T.d_sc[lane];
        const uint16_t d_bits = uint16_t(d_sc.x & 0xFFFFu);
        const float dw = __half2float(*reinterpret_cast<const half *>(&d_bits));
        const uint32_t sc_h = d_sc.x >> 16;
        const uint32_t sc_l = d_sc.y;
        const int ls = int(((sc_l >> (4 * (kc & 1) + 8 * (kc >> 1))) & 15u) |
                           (((sc_h >> (2 * kc)) & 3u) << 4)) - 32;
        const float sf = dw * float(ls);
        const uint4 qs = T.qs[kc][lane];
        uint32_t qv[8];
        Iq4nlTable16(qs.x, qv[0], qv[4]);
        Iq4nlTable16(qs.y, qv[1], qv[5]);
        Iq4nlTable16(qs.z, qv[2], qv[6]);
        Iq4nlTable16(qs.w, qv[3], qv[7]);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int8_t qi = int8_t((qv[g] >> (8 * i)) & 0xFFu);
                StoreOutVal<DstT, 0>(out + g * 4 + i, sf * float(qi));
            }
        }
    }

    DstT *rowOut = dst + size_t(row) * n_in + sb * 256 + kc * 32;
#pragma unroll
    for (int i = 0; i < int(sizeof(out) / sizeof(uint4)); ++i) {
        reinterpret_cast<uint4 *>(rowOut)[i] = reinterpret_cast<const uint4 *>(out)[i];
    }
}

template <int TY, typename DstT>
static void DequantSoa32Fn(const void *__restrict__ src, DstT *__restrict__ dst,
                           int64_t nrows, int64_t n_in, cudaStream_t st) {
    const size_t total_blks = size_t(nrows) * size_t(n_in >> 8) * 8u;
    const unsigned grid = unsigned((total_blks + 255u) / 256u);
    DequantSoa32Kernel<TY, DstT><<<grid, 256, 0, st>>>(
        static_cast<const typename SoaTileOf<TY>::Type *>(src), dst, nrows, n_in);
}

template <typename DstT>
using DequantFnT = void (*)(const void *__restrict__, DstT *__restrict__, int64_t, int64_t, cudaStream_t);

template <typename DstT>
inline DequantFnT<DstT> GetDequantFn(int ty) {
    switch (ty) {
        case kTypeQ4K: return &DequantSoa32Fn<kTypeQ4K, DstT>;
        case kTypeQ5K: return &DequantSoa32Fn<kTypeQ5K, DstT>;
        case kTypeQ6K: return &DequantSoa32Fn<kTypeQ6K, DstT>;
        case kTypeIQ4XS: return &DequantSoa32Fn<kTypeIQ4XS, DstT>;
        default: return nullptr;
    }
}

// LAUNCH DISPATCHER (carveout=100 cached once per kernel)
inline int GetDeviceSmCount() {
    static thread_local int cachedDev = -1;
    static thread_local int cachedSms = 68;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != cachedDev) {
        int sms = 68;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cachedSms = sms;
        }
        cachedDev = dev;
    }
    return cachedSms;
}

template <typename KernelT>
inline void SetMaxSmemCarveoutOnce(KernelT kernel) {
    static thread_local KernelT last = nullptr;
    static thread_local int device = -1;
    int current = -1;
    if (cudaGetDevice(&current) == cudaSuccess && (last != kernel || device != current)) {
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        device = current;
        last = kernel;
    }
}

template <int TY, int NCOLS, typename OutT, int StoreMode>
inline void LaunchSingleQ8TypedM(
    const void *w_soa, const SoaQ8Block *x, OutT *y, int n_in, int n_out, cudaStream_t st) {
    using TileT = typename SoaTileOf<TY>::Type;
    const auto *tiles = static_cast<const TileT *>(w_soa);
    const int n_sb = n_in >> 8;
    const int n_tiles = n_out >> 5;
    const int sms = GetDeviceSmCount();

    // Small-n_out / large-K (e.g., 2048x4096): 16-warp Split-K CTA with overlapped weight prefetch
    if (n_tiles < 128 && n_sb >= 16) {
        auto k = DenseSoaDp4aSplitK16WKernel<TY, NCOLS, OutT, StoreMode>;
        SetMaxSmemCarveoutOnce(k);
        k<<<unsigned(n_tiles), 512, 0, st>>>(tiles, x, y, n_in, n_out);
        return;
    }

    if (n_tiles < 128 && n_sb >= 8) {
        auto k = DenseSoaDp4aSplitK8WKernel<TY, NCOLS, OutT, StoreMode, false>;
        SetMaxSmemCarveoutOnce(k);
        k<<<unsigned(n_tiles), 256, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
        return;
    }

    // Large-n_out Q6_K (LM Head / Draft Head, K <= 2048)
    if constexpr (TY == kTypeQ6K) {
        if (n_sb <= 8 && n_tiles >= 1024) {
            if constexpr (NCOLS == 1) {
                if (n_sb == 8) {
                    auto k = DenseSoaDp4aSplitK8WKernel<TY, 1, OutT, StoreMode, false>;
                    SetMaxSmemCarveoutOnce(k);
                    k<<<unsigned(n_tiles), 256, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
                    return;
                }
                auto k = DenseSoaDp4aSplitK4WKernel<TY, 1, OutT, StoreMode, false>;
                SetMaxSmemCarveoutOnce(k);
                k<<<unsigned(n_tiles), 128, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
                return;
            } else {
                auto k = DenseSoaDp4aSmem64Kernel<TY, NCOLS, OutT, StoreMode, false>;
                SetMaxSmemCarveoutOnce(k);
                const int blocks = (n_tiles + 3) / 4;
                const int smMult = (NCOLS == 2) ? 3 : 2;
                const unsigned grid = (NCOLS <= 7 && blocks > sms * smMult) ? unsigned(sms * smMult) : unsigned(blocks);
                k<<<grid, 128, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
                return;
            }
        }
    }

    // Medium-n_out / K <= 2048 (e.g., 8192x2048, 4096x2048): 4-warp Split-K with weight prefetch
    if (n_sb >= 4 && n_sb <= 8 &&
        (n_tiles <= 256 || (n_tiles <= 384 && (TY != kTypeIQ4XS || NCOLS <= 2)))) {
        auto k = DenseSoaDp4aSplitK4WKernel<TY, NCOLS, OutT, StoreMode, false>;
        SetMaxSmemCarveoutOnce(k);
        k<<<unsigned(n_tiles), 128, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
        return;
    }

    if (n_sb <= 8) {
        auto k = DenseSoaDp4aSmem64Kernel<TY, NCOLS, OutT, StoreMode, false>;
        SetMaxSmemCarveoutOnce(k);
        const int blocks = (n_tiles + 3) / 4;
        const unsigned grid = (NCOLS >= 2 && blocks > sms * 2) ? unsigned(sms * 2) : unsigned(blocks);
        k<<<grid, 128, 0, st>>>(tiles, nullptr, x, y, nullptr, n_in, n_out, 0);
        return;
    }

    auto k = DenseSoaDp4aStagedKernel<TY, NCOLS, OutT, StoreMode>;
    SetMaxSmemCarveoutOnce(k);
    k<<<unsigned((n_tiles + 3) / 4), 128, 0, st>>>(tiles, x, y, n_in, n_out);
}

template <int TY, int NCOLS, typename OutT>
inline void LaunchPairQ8TypedM(
    const void *w0_soa, const void *w1_soa, const SoaQ8Block *x, OutT *y0, OutT *y1,
    int n_in, int n_out0, int n_out1, cudaStream_t st) {
    using TileT = typename SoaTileOf<TY>::Type;
    const auto *t0 = static_cast<const TileT *>(w0_soa);
    const auto *t1 = static_cast<const TileT *>(w1_soa);
    const int n_sb = n_in >> 8;
    const int total_tiles = (n_out0 >> 5) + (n_out1 >> 5);

    // 1-SB-per-warp 8-warp Split-K with overlapped weight prefetch + single sync for NCOLS=1..6!
    if (n_sb == 8 && total_tiles <= 512 && NCOLS <= 6) {
        auto k = DenseSoaDp4aSplitK8WKernel<TY, NCOLS, OutT, 0, true>;
        SetMaxSmemCarveoutOnce(k);
        k<<<unsigned(total_tiles), 256, 0, st>>>(t0, t1, x, y0, y1, n_in, n_out0, n_out1);
        return;
    }

    if (n_sb >= 4 && n_sb <= 8 && total_tiles <= 512 && !(TY == kTypeIQ4XS && NCOLS >= 3)) {
        auto k = DenseSoaDp4aSplitK4WKernel<TY, NCOLS, OutT, 0, true>;
        SetMaxSmemCarveoutOnce(k);
        k<<<unsigned(total_tiles), 128, 0, st>>>(t0, t1, x, y0, y1, n_in, n_out0, n_out1);
        return;
    }

    auto k = DenseSoaDp4aSmem64Kernel<TY, NCOLS, OutT, 0, true>;
    SetMaxSmemCarveoutOnce(k);
    k<<<unsigned((total_tiles + 3) / 4), 128, 0, st>>>(t0, t1, x, y0, y1, n_in, n_out0, n_out1);
}

template <typename OutT, int StoreMode = 0>
inline bool LaunchSingleQ8(
    int ty, const void *w_soa, const SoaQ8Block *x, OutT *y,
    int n_in, int n_out, int ncols, cudaStream_t st) {
    if (!IsSupportedShape(ty, n_in, n_out) || ncols < 1 || ncols > 16 || !w_soa || !x || !y) return false;
    if (ncols > 8) {
        if (!LaunchSingleQ8<OutT, StoreMode>(ty, w_soa, x, y, n_in, n_out, 8, st)) return false;
        x += 8 * (n_in >> 5);
        y += size_t(8) * n_out;
        ncols -= 8;
    }
#define DISPATCH_M(T) \
    switch (ncols) { \
        case 1: LaunchSingleQ8TypedM<T, 1, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 2: LaunchSingleQ8TypedM<T, 2, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 3: LaunchSingleQ8TypedM<T, 3, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 4: LaunchSingleQ8TypedM<T, 4, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 5: LaunchSingleQ8TypedM<T, 5, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 6: LaunchSingleQ8TypedM<T, 6, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 7: LaunchSingleQ8TypedM<T, 7, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        case 8: LaunchSingleQ8TypedM<T, 8, OutT, StoreMode>(w_soa, x, y, n_in, n_out, st); return true; \
        default: return false; \
    }
    switch (ty) {
        case kTypeQ4K: DISPATCH_M(kTypeQ4K);
        case kTypeQ5K: DISPATCH_M(kTypeQ5K);
        case kTypeQ6K: DISPATCH_M(kTypeQ6K);
        case kTypeIQ4XS: DISPATCH_M(kTypeIQ4XS);
        default: return false;
    }
#undef DISPATCH_M
}

template <typename OutT>
inline bool LaunchPairQ8(
    int ty, const void *w0_soa, const void *w1_soa, const SoaQ8Block *x, OutT *y0, OutT *y1,
    int n_in, int n_out0, int n_out1, int ncols, cudaStream_t st) {
    if (!IsSupportedShape(ty, n_in, n_out0) || !IsSupportedShape(ty, n_in, n_out1) ||
        n_in > 2048 || ncols < 1 || ncols > 16 || !w0_soa || !w1_soa || !x || !y0 || !y1) return false;
    if (ncols > 8) {
        if (!LaunchPairQ8<OutT>(ty, w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, 8, st)) return false;
        x += 8 * (n_in >> 5);
        y0 += size_t(8) * n_out0;
        y1 += size_t(8) * n_out1;
        ncols -= 8;
    }
#define DISPATCH_PM(T) \
    switch (ncols) { \
        case 1: LaunchPairQ8TypedM<T, 1, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 2: LaunchPairQ8TypedM<T, 2, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 3: LaunchPairQ8TypedM<T, 3, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 4: LaunchPairQ8TypedM<T, 4, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 5: LaunchPairQ8TypedM<T, 5, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 6: LaunchPairQ8TypedM<T, 6, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 7: LaunchPairQ8TypedM<T, 7, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        case 8: LaunchPairQ8TypedM<T, 8, OutT>(w0_soa, w1_soa, x, y0, y1, n_in, n_out0, n_out1, st); return true; \
        default: return false; \
    }
    switch (ty) {
        case kTypeQ4K: DISPATCH_PM(kTypeQ4K);
        case kTypeQ5K: DISPATCH_PM(kTypeQ5K);
        case kTypeQ6K: DISPATCH_PM(kTypeQ6K);
        case kTypeIQ4XS: DISPATCH_PM(kTypeIQ4XS);
        default: return false;
    }
#undef DISPATCH_PM
}

} // namespace fastllm_gguf_soa_sm75
