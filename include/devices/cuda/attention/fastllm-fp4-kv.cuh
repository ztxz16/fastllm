#ifndef FASTLLM_FP4_KV_CUH
#define FASTLLM_FP4_KV_CUH

#include "fastllm-attention-dtype.cuh"
#include "devices/cuda/fastllm-fp4-unpack.cuh"
#include <cstdint>
#include <type_traits>

// NVFP4 KV uses an E4M3 scale per 16 E2M1 values. Each physical page
// contains [packed values][scales], so page copies include both arrays.
// The tensor-level scale is 1; attention receives the same block scales.
__device__ __forceinline__ uint8_t FastllmFP4KVEncode(float value) {
    const float a = fabsf(value);
    const uint8_t code = a <= 0.25f ? 0 : a < 0.75f ? 1 :
        a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 :
        a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return code | (signbit(value) ? 8 : 0);
}

// Software decode: no FP4 hardware instructions or CUDA 12.8 headers required.
__device__ __forceinline__ float FastllmFP4KVDecode(uint8_t code) {
    const int magnitude = code & 7;
    // E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6. Normal values map exactly to FP32 bits.
    const float value = magnitude < 2 ? magnitude * 0.5f :
        __int_as_float(((126 + (magnitude >> 1)) << 23) | ((magnitude & 1) << 22));
    return code & 8 ? -value : value;
}

__device__ __forceinline__ uint4 FastllmReadFP4KVHalf8(const uint8_t *packed, const uint8_t *sf) {
    __nv_fp8_e4m3 scale;
    scale.__x = __ldg(sf);
    return fastllm_fp4::ExpandWord(__ldg(reinterpret_cast<const unsigned *>(packed)),
                                  __half2half2(static_cast<half>(scale)));
}

// One aligned load for 4/8 consecutive values, sharing their block16 scale.
// The caller must keep the vector within one block; the LUT is optional on
// older GPUs where software E4M3 conversion is more expensive than a lookup.
template <int N>
__device__ __forceinline__ void FastllmReadFP4KVVector(
        const uint8_t *packed, const uint8_t *sf, float *out, const float *scaleLut = nullptr) {
    static_assert(N == 4 || N == 8);
    const uint32_t raw = N == 8 ? __ldg(reinterpret_cast<const uint32_t *>(packed)) :
        __ldg(reinterpret_cast<const uint16_t *>(packed));
    __nv_fp8_e4m3 scale;
    scale.__x = __ldg(sf);
    const float s = scaleLut == nullptr ? float(scale) : scaleLut[scale.__x];
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = FastllmFP4KVDecode(raw >> (i * 4)) * s;
}

template <typename T>
__device__ __forceinline__ void FastllmWriteFP4KVBlock(
        uint8_t *cache, const T *input, size_t logicalOffset, size_t pageElements, uint8_t *mirrorPage = nullptr) {
    // Caller provides one lane for each aligned block of 16 contiguous values.
    const size_t page = logicalOffset / pageElements;
    const size_t offset = logicalOffset % pageElements;
    uint8_t *pageData = cache + page * (pageElements / 16 * 9);
    float values[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = float(input[i]);
        amax = fmaxf(amax, fabsf(values[i]));
    }
    const __nv_fp8_e4m3 scale(amax / 6.0f);
    const float roundedScale = float(scale);
    const float invScale = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
    uint32_t encoded[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t byte = FastllmFP4KVEncode(values[2 * i] * invScale) |
            (FastllmFP4KVEncode(values[2 * i + 1] * invScale) << 4);
        encoded[i / 4] |= byte << ((i % 4) * 8);
    }
    auto write = [&](uint8_t *page) {
        page[pageElements / 2 + offset / 16] = scale.__x;
        uint8_t *packed = page + offset / 2;
        // Row-packed caches can have a 4-byte-aligned stride (e.g. 108 bytes).
        // Keep byte stores for unaligned views; never touch an adjacent block.
        if ((reinterpret_cast<uintptr_t>(packed) & 7) == 0) {
            *reinterpret_cast<uint2 *>(packed) = make_uint2(encoded[0], encoded[1]);
        } else if ((reinterpret_cast<uintptr_t>(packed) & 3) == 0) {
            reinterpret_cast<uint32_t *>(packed)[0] = encoded[0];
            reinterpret_cast<uint32_t *>(packed)[1] = encoded[1];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) packed[i] = encoded[i / 4] >> ((i % 4) * 8);
        }
    };
    write(pageData);
    if (mirrorPage) write(mirrorPage);
}

template <typename DstT, typename SrcT>
__device__ __forceinline__ void FastllmWritePagedKV(
        DstT *cache, const SrcT *input, size_t logicalOffset, size_t pageElements) {
    if constexpr (std::is_same_v<DstT, uint8_t>) {
        if (logicalOffset % 16 == 0) {
            FastllmWriteFP4KVBlock(cache, input, logicalOffset, pageElements);
        }
    } else {
        cache[logicalOffset] = FastllmAttentionFloatToValue<DstT>(
            FastllmAttentionValueToFloat(*input));
    }
}

#endif
