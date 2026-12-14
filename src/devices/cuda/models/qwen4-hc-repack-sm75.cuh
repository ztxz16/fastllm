#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "fastllm.h"

namespace fastllm::qwen4 {

enum class Sm75HcFp16Kind : uint8_t {
    None = 0,
    Down256x8192 = 1,
    Up8192x256 = 2,
};

Sm75HcFp16Kind GetSm75HcFp16Kind(const void *ptr, int device);
bool TryEnsureSm75HcFp16Repacked(const Data &down, const Data &up, int device, cudaStream_t stream);
void LaunchSm75HcUnpack(Sm75HcFp16Kind kind, const void *src, void *dst, cudaStream_t stream);
bool UnpackSm75HcFp16Weight(const Data &w, Data &scratch, int device, cudaStream_t stream);

#if defined(__CUDACC__)
__device__ __forceinline__ void FetchHyperPacked(
        uint4 (&w)[4], const uint4 * __restrict__ packed, int bid, int pass, int warp, int lane) {
    const uint4 *p = packed + ((((bid * 2 + pass) * 16 + warp) * 4) * 32) + lane;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        w[st] = __ldcs(p + st * 32);
    }
}
#endif

} // namespace fastllm::qwen4
