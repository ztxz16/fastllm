#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace fastllm_moe_soa_sm75 {

// Shared, unpadded SM75 expert layout for decode and grouped MMQ prefill.
// (hidden=2048 -> 8 superblocks, inter=512 -> 2 superblocks, S=8 slices of 64 inter rows).

constexpr int kDModel = 2048;
constexpr int kDFf = 512;
constexpr int kNbGU = kDModel / 256; // 8
constexpr int kNbDown = kDFf / 256;  // 2
constexpr int kMaxExperts = 256;

constexpr int kTypeQ4K = 12;
constexpr int kTypeIQ2XXS = 16;
constexpr int kTypeIQ2XS = 17;
constexpr int kTypeIQ3XXS = 18;
constexpr int kTypeIQ3S = 21;
constexpr int kTypeIQ2S = 22;
constexpr int kTypeIQ1M = 29;

__host__ __device__ inline constexpr bool IsSoaMoeDownType(int ty) {
    return ty == kTypeIQ3S || ty == kTypeIQ3XXS ||
           ty == kTypeIQ2XXS || ty == kTypeIQ2XS || ty == kTypeIQ2S;
}

__host__ __device__ inline constexpr bool IsSoaMoeType(int ty) {
    return IsSoaMoeDownType(ty) || ty == kTypeIQ1M || ty == kTypeQ4K;
}

__host__ __device__ inline constexpr bool IsSoaMoePair(int gateType, int downType) {
    return (IsSoaMoeDownType(gateType) && IsSoaMoeDownType(downType)) ||
           (gateType == kTypeIQ1M && downType == kTypeIQ2XXS) ||
           (gateType == kTypeQ4K && downType == kTypeQ4K);
}

__host__ __device__ inline constexpr size_t SoaMoeBlockBytes(int ty) {
    return ty == kTypeQ4K ? 144u :
           ty == kTypeIQ3S ? 110u :
           ty == kTypeIQ3XXS ? 98u :
           ty == kTypeIQ2XXS ? 66u :
           ty == kTypeIQ2XS ? 74u :
           ty == kTypeIQ2S ? 82u :
           ty == kTypeIQ1M ? 56u : 0u;
}

// ============================================================================
// 1. ZERO-PADDING TILE-LOCAL SoA TILE STRUCTS
// ============================================================================
struct alignas(16) GuTileIQ3S {
    uint32_t qs[16 * 32 * 4];
    uint32_t signs[16 * 32 * 2];
    uint16_t qh[16 * 32];
    uint8_t scales[16 * 32];
    uint16_t d[16 * 8];
};
static_assert(sizeof(GuTileIQ3S) == 16 * 8 * 110, "GuTileIQ3S 0 B padding");

struct alignas(16) DnTileIQ3S {
    uint32_t qs[64 * 4];
    uint32_t signs[64 * 2];
    uint16_t qh[64];
    uint8_t scales[64];
};
static_assert(8 * 32 * sizeof(DnTileIQ3S) + 2 * 2048 * 2 == 2048 * 2 * 110, "DnTileIQ3S 0 B padding");

struct alignas(16) GuTileIQ3XXS {
    uint32_t qs[16 * 32 * 4];
    uint32_t ss[16 * 32 * 2];
    uint16_t d[16 * 8];
};
static_assert(sizeof(GuTileIQ3XXS) == 16 * 8 * 98, "GuTileIQ3XXS 0 B padding");

struct alignas(16) DnTileIQ3XXS {
    uint32_t qs[64 * 4];
    uint32_t ss[64 * 2];
};
static_assert(8 * 32 * sizeof(DnTileIQ3XXS) + 2 * 2048 * 2 == 2048 * 2 * 98, "DnTileIQ3XXS 0 B padding");

struct alignas(16) GuTileIQ2XXS {
    uint32_t qs[16 * 32 * 4];
    uint16_t d[16 * 8];
};
static_assert(sizeof(GuTileIQ2XXS) == 16 * 8 * 66, "GuTileIQ2XXS 0 B padding");

struct alignas(16) DnTileIQ2XXS {
    uint32_t qs[64 * 4];
};
static_assert(8 * 32 * sizeof(DnTileIQ2XXS) + 2 * 2048 * 2 == 2048 * 2 * 66, "DnTileIQ2XXS 0 B padding");

struct alignas(16) GuTileIQ2XS {
    uint32_t qs[16 * 32 * 4];
    uint16_t scales[16 * 32];
    uint16_t d[16 * 8];
};
static_assert(sizeof(GuTileIQ2XS) == 16 * 8 * 74, "GuTileIQ2XS 0 B padding");

struct alignas(16) DnTileIQ2XS {
    uint32_t qs[64 * 4];
    uint16_t scales[64];
};
static_assert(8 * 32 * sizeof(DnTileIQ2XS) + 2 * 2048 * 2 == 2048 * 2 * 74, "DnTileIQ2XS 0 B padding");

struct alignas(16) GuTileIQ2S {
    uint32_t qs[16 * 32 * 2];
    uint32_t signs[16 * 32 * 2];
    uint16_t qh[16 * 32];
    uint16_t scales[16 * 32];
    uint16_t d[16 * 8];
};
static_assert(sizeof(GuTileIQ2S) == 16 * 8 * 82, "GuTileIQ2S 0 B padding");

struct alignas(16) DnTileIQ2S {
    uint32_t qs[64 * 2];
    uint32_t signs[64 * 2];
    uint16_t qh[64];
    uint16_t scales[64];
};
static_assert(8 * 32 * sizeof(DnTileIQ2S) + 2 * 2048 * 2 == 2048 * 2 * 82, "DnTileIQ2S 0 B padding");

struct alignas(16) GuTileIQ1M {
    uint32_t qs[16 * 32 * 2];  // 4096 B: 8 B per (row, pair)
    uint32_t qh[16 * 32];      // 2048 B: 4 B per (row, pair)
    uint16_t sc[16 * 32];      // 1024 B: 2 B per (row, pair), top 4 bits carry FP16 scale nibbles
};
static_assert(sizeof(GuTileIQ1M) == 16 * 8 * 56, "GuTileIQ1M 0 B padding");

struct alignas(16) GuTileQ4K {
    uint4 qs0[16 * 32];        // 8192 B: bytes [0..15] of each 32-byte pair
    uint4 qs1[16 * 32];        // 8192 B: bytes [16..31] of each 32-byte pair
    uint16_t sc_lo[16 * 32];   // 1024 B: bits [0..15] of packed (sc0 | m0<<6 | sc1<<12 | m1<<18)
    uint8_t sc_hi[16 * 32];    //  512 B: bits [16..23] of packed scales/mins
    uint32_t dm[16 * 8];       //  512 B: half2(d, dmin) per (row, sb)
};
static_assert(sizeof(GuTileQ4K) == 16 * 8 * 144, "GuTileQ4K 0 B padding");

struct alignas(16) DnTileQ4K {
    uint4 qs0[64];             // 1024 B
    uint4 qs1[64];             // 1024 B
    uint16_t sc_lo[64];        //  128 B
    uint8_t sc_hi[64];         //   64 B
};
// Tail stores uint32_t dm[2 * 2048] (half2(d, dmin) per (sb, row))
static_assert(8 * 32 * sizeof(DnTileQ4K) + 2 * 2048 * 4 == 2048 * 2 * 144, "DnTileQ4K 0 B padding");

template<int Type> struct ExpertTiles;
template <> struct ExpertTiles<kTypeIQ3S> {
    using GuTile = GuTileIQ3S;
    using DnTile = DnTileIQ3S;
};
template <> struct ExpertTiles<kTypeIQ3XXS> {
    using GuTile = GuTileIQ3XXS;
    using DnTile = DnTileIQ3XXS;
};
template <> struct ExpertTiles<kTypeIQ2XXS> {
    using GuTile = GuTileIQ2XXS;
    using DnTile = DnTileIQ2XXS;
};
template <> struct ExpertTiles<kTypeIQ2XS> {
    using GuTile = GuTileIQ2XS;
    using DnTile = DnTileIQ2XS;
};
template <> struct ExpertTiles<kTypeIQ2S> {
    using GuTile = GuTileIQ2S;
    using DnTile = DnTileIQ2S;
};
template <> struct ExpertTiles<kTypeIQ1M> {
    using GuTile = GuTileIQ1M;
    using DnTile = DnTileIQ2XXS;
};
template <> struct ExpertTiles<kTypeQ4K> {
    using GuTile = GuTileQ4K;
    using DnTile = DnTileQ4K;
};

bool RunGrouped(const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &output,
                const void *table, const int32_t *indices, const float *scores,
                void *workspace, size_t bytes, int gateType, int downType);

} // namespace fastllm_moe_soa_sm75
