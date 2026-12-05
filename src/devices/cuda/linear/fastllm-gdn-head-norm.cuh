#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fastllm::gdn {
template <int Width>
__device__ __forceinline__ float BroadcastSum(float value) {
#pragma unroll
    for (int offset = Width / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset, Width);
    return __shfl_sync(0xffffffffu, value, 0, Width);
}

__device__ __forceinline__ float HeadInvRms(const half *row, int lane, float eps) {
    const half2 *pairs = reinterpret_cast<const half2 *>(row);
    float2 a = __half22float2(pairs[lane]), b = __half22float2(pairs[lane + 32]);
    float left = BroadcastSum<32>(a.x*a.x + a.y*a.y);
    float right = BroadcastSum<32>(b.x*b.x + b.y*b.y);
    return rsqrtf((left + right) / 128.f + eps);
}

} // namespace fastllm::gdn
