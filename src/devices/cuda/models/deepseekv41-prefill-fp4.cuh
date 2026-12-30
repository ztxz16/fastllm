#pragma once

// A warp gathers its consecutive candidate IDs in one transaction. Keep the
// IDs in registers across QK/softmax/PV and broadcast one per row on use.
template<int Rows>
__device__ __forceinline__ int V41PrefetchFp4Index(const int *indices, int width, int64_t offset) {
    const int lane = threadIdx.x % 32;
    const int64_t i = offset + (threadIdx.x / 32) * Rows + lane;
    return lane < Rows && i >= 0 && i < width ? indices[i] : -1;
}

// The product of finite E2M1 and E4M3 is exactly representable in
// BF16 (at most six significant bits). Decode pairs with a byte permute
// and multiply them together, keeping the same signed zeros and scales.
__device__ __forceinline__ void V41LoadPrefillFp4(const uint8_t *row, int lane, __nv_bfloat16 *dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_fp8_e4m3 s;
    s.__x = row[256 + lane];
    const auto scale = __float2bfloat162_rn(float(s));
    const uint2 raw = reinterpret_cast<const uint2 *>(row)[lane];
    uint4 result[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned pair = (i < 4 ? raw.x : raw.y) >> ((i % 4) * 8);
#if CUDART_VERSION >= 13000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200
        // Native pair conversion requires a family-specific image, not
        // just a device with a high enough compute capability.
        unsigned bits;
        asm("{ .reg .b8 e,o; mov.b16 {e,o}, %1; cvt.rn.bf16x2.e2m1x2 %0, e; }"
            : "=r"(bits) : "h"(uint16_t(pair)));
#else
        // BF16 magnitudes have high bytes 00 3f 3f 3f 40 40 40 40;
        // low bytes are 00 00 80 c0 00 40 80 c0.
        const unsigned idx = pair & 0x77u;
        const unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, idx);
        const unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, idx);
        unsigned bits = __byte_perm(lo, hi, 0x5140) | ((pair & 8u) << 12) | ((pair & 128u) << 24);
#endif
        const auto v = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&bits), scale);
        reinterpret_cast<__nv_bfloat162 *>(result)[i] = v;
    }
    reinterpret_cast<uint4 *>(dst)[0] = result[0];
    reinterpret_cast<uint4 *>(dst)[1] = result[1];
#else
    V41LoadKvRow16Bf16(row, 512, lane * 16, 3, dst);
#endif
}

template<int Rows>
__device__ __forceinline__ void V41GatherFp4Tile(const uint8_t *compressed, int batch, int capacity,
                                                  int index, __nv_bfloat16 (*kv)[520], int *valid) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        const int id = __shfl_sync(0xffffffff, index, i);
        const int slot = (threadIdx.x / 32) * Rows + i;
        const bool live = id >= 0 && id < capacity;
        if (lane == 0) valid[slot] = live;
        auto *dst = &kv[slot][lane * 16];
        if (live) {
            const size_t row = size_t(batch) * capacity + id;
            V41LoadPrefillFp4(compressed + row * 288, lane, dst);
        } else {
            // A masked probability must not multiply stale NaNs.
            *reinterpret_cast<uint4 *>(dst) = {};
            *reinterpret_cast<uint4 *>(dst + 8) = {};
        }
    }
}
