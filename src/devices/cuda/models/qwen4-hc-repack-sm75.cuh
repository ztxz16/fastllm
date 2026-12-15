#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "fastllm.h"

namespace fastllm::qwen4 {

// Both formats use the same row permutation. The Q8_0 layout stores the
// 32 signed values of every block before a single plane of half scales.
constexpr int HcElements = 256 * 8192;
constexpr int HcQ8Blocks = HcElements / 32;
constexpr int HcQ8Bytes = HcElements + HcQ8Blocks * sizeof(uint16_t);

enum class Sm75HcKind : uint8_t {
    None = 0,
    Down256x8192 = 1,
    Up8192x256 = 2,
};

Sm75HcKind GetSm75HcKind(const void *ptr, int device);
bool EnsureSm75HcPacked(const Data &down, const Data &up, int device, cudaStream_t stream);
void LaunchSm75HcUnpack(Sm75HcKind kind, const void *src, void *dst, cudaStream_t stream);
void LaunchSm75HcQ8Unpack(bool up, const void *src, void *dst, bool toHalf, cudaStream_t stream);
bool TrySm75UpMix(const Data &residual, const Data &scales, const Data &weight,
                  const Data &lowRank, const Data &up, Data &mixed);
bool UnpackSm75HcFp16Weight(const Data &w, Data &scratch, int device, cudaStream_t stream);

#if defined(__CUDACC__)
// Packed Q8_0 has two contiguous 16-byte planes and one half scale per
// lane. Bias the signed codes to [0,255] and expand eight values at a time.
__device__ __forceinline__ uint4 ExpandHcQ8(uint2 q, half2 scale) {
    uint4 result;
    const half2 bias = __float2half2_rn(1152.f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned u = (i == 0 ? q.x : q.y) ^ 0x80808080u;
        const unsigned lo = __byte_perm(u, 0x64646464u, 0x5140);
        const unsigned hi = __byte_perm(u, 0x64646464u, 0x5342);
        half2 a = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&lo), bias), scale);
        half2 b = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&hi), bias), scale);
        reinterpret_cast<half2 *>(&result)[2*i] = a;
        reinterpret_cast<half2 *>(&result)[2*i+1] = b;
    }
    return result;
}

struct HyperQ8Tile {
    uint4 lo, hi;
    half d;
    __device__ __forceinline__ uint4 expand(int i) const {
        uint4 v = i < 2 ? lo : hi;
        return ExpandHcQ8(i & 1 ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y), __half2half2(d));
    }
};

__device__ __forceinline__ void FetchHyperPacked(
        HyperQ8Tile &tile, const uint4 *packed, int bid, int pass, int warp, int lane) {
    const int group = ((bid * 2 + pass) * 16 + warp) * 32;
    tile.lo = __ldcs(packed + group * 2 + lane);
    tile.hi = __ldcs(packed + group * 2 + 32 + lane);
    tile.d = __ldcs(reinterpret_cast<const half *>(packed + HcElements / sizeof(uint4)) + group + lane);
}

// Volta TP4 reads one contiguous stripe per rank. Local PLE and the
// prefill/transfer paths use this same mapping for all four stripes.
__device__ __forceinline__ int HyperPackedOffset(int bid, int pass, int warp, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int group = (2 * pass + (warp >> 3)) * 512 + bid * 8 + (warp & 7);
#else
    const int group = (bid * 2 + pass) * 16 + warp;
#endif
    return group * 128 + lane;
}

__device__ __forceinline__ void FetchHyperPacked(
        uint4 (&w)[4], const uint4 * __restrict__ packed, int bid, int pass, int warp, int lane) {
    const uint4 *p = packed + HyperPackedOffset(bid, pass, warp, lane);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        w[st] = __ldcs(p + st * 32);
    }
}
#endif

} // namespace fastllm::qwen4
