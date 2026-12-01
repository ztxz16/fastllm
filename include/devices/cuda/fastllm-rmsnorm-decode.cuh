#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

namespace fastllm {
namespace normdecode {
constexpr int Threads = 512;
constexpr int VirtualThreads = 1024;
constexpr int UnrolledPairs = 4;
// Keep the generic 1024-thread kernel's reduction tree while using 512 physical
// threads. A single block per row also supports in-place output. Each warp
// repeats the final reduction, avoiding a second block barrier.
template <class T, bool SplitOutput = false, int FixedChannels = 5120, int PairBound = UnrolledPairs,
          bool ReleaseDependent = false>
__global__ __launch_bounds__(Threads) void Kernel(const T *input, const float *weight, T *output, float eps,
                                                 int channels = 5120) {
    static_assert(__is_same(T, half) || __is_same(T, __nv_bfloat16));
#if CUDART_VERSION >= 12000 && __CUDA_ARCH__ >= 900
    if constexpr (ReleaseDependent) cudaTriggerProgrammaticLaunchCompletion();
#endif
    constexpr int B = Threads;
    static_assert(FixedChannels || SplitOutput);
    const int D = FixedChannels ? FixedChannels : channels;
    constexpr int LegacyThreads = VirtualThreads, Groups = LegacyThreads / B;
    constexpr int Pairs = FixedChannels ? (FixedChannels / 2 + LegacyThreads - 1) / LegacyThreads : PairBound;
    // Only the single-block path caches a whole row. Split blocks can stream
    // arbitrarily wide rows, using a bounded unrolled loop for smaller ones.
    const int rounds = Pairs ? Pairs : 1 + (D / 2 - 1) / LegacyThreads;
    constexpr int TilePairs = B / 2;
    input += size_t(blockIdx.x) * D;
    output += size_t(blockIdx.x) * D;
    int tid = threadIdx.x;
    constexpr int OutputGroups = SplitOutput ? 1 : Groups, OutputPairs = SplitOutput ? 1 : Pairs;
    uint32_t values[OutputGroups][OutputPairs];
    float2 weights[OutputGroups][OutputPairs];
    // With split output each block reduces the full row and writes its own
    // tile. Other blocks may still be reading, so the input must stay intact.
    const int tilePair = blockIdx.y * TilePairs + tid;
    constexpr bool FullTiles = FixedChannels && FixedChannels % (2 * TilePairs) == 0;
    const bool ownsPair = tid < TilePairs && (FullTiles || tilePair < D / 2);
    if constexpr (SplitOutput) {
        if (ownsPair) {
            values[0][0] = reinterpret_cast<const uint32_t *>(input)[tilePair];
            weights[0][0] = reinterpret_cast<const float2 *>(weight)[tilePair];
        }
    }
    float sums[Groups] = {};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int j = 0; j < rounds; ++j) {
            int pair = tid + g * B + j * LegacyThreads;
            if (pair < D / 2) {
                uint32_t packed = reinterpret_cast<const uint32_t *>(input)[pair];
                if constexpr (!SplitOutput) {
                    values[g][j] = packed;
                    weights[g][j] = reinterpret_cast<const float2 *>(weight)[pair];
                }
                float2 value;
                if constexpr (__is_same(T, half))
                    value = __half22float2(*reinterpret_cast<half2 *>(&packed));
                else
                    value = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&packed));
                sums[g] += value.x * value.x + value.y * value.y;
            }
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
            sums[g] += __shfl_down_sync(0xffffffff, sums[g], delta);
    }
    __shared__ float partial[LegacyThreads / 32];
    if ((tid & 31) == 0) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
            partial[g * (B / 32) + tid / 32] = sums[g];
    }
    __syncthreads();
    float total = partial[tid & 31];
    // XOR gives every lane the same sum of squares with the legacy pairings.
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        if constexpr (SplitOutput)
            total += __shfl_xor_sync(0xffffffff, total, delta);
        else
            total += __shfl_down_sync(0xffffffff, total, delta);
    }
    if constexpr (!SplitOutput)
        total = __shfl_sync(0xffffffff, total, 0);
    // The generic kernel divides by a runtime channel count. Preserve that
    // rounding instead of contracting a constant reciprocal with epsilon.
    float scale = rsqrtf(__fdiv_rn(total, float(D)) + eps);
#pragma unroll
    for (int g = 0; g < OutputGroups; ++g) {
#pragma unroll
        for (int j = 0; j < OutputPairs; ++j) {
            int pair = SplitOutput ? tilePair : tid + g * B + j * LegacyThreads;
            if (SplitOutput ? ownsPair : pair < D / 2) {
                float2 value;
                if constexpr (__is_same(T, half))
                    value = __half22float2(*reinterpret_cast<half2 *>(&values[g][j]));
                else
                    value = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&values[g][j]));
                float a = (value.x * scale) * weights[g][j].x;
                float b = (value.y * scale) * weights[g][j].y;
                if constexpr (__is_same(T, half))
                    reinterpret_cast<half2 *>(output)[pair] = __floats2half2_rn(a, b);
                else
                    reinterpret_cast<__nv_bfloat162 *>(output)[pair] = __floats2bfloat162_rn(a, b);
            }
        }
    }
}
// Launch only the disjoint split-output kernel; a successful call must be
// followed on the same stream by a consumer that waits before reading output.
bool TryReleaseHalf(const half *input, const float *weight, half *output, int rows, int channels, float eps);
} // namespace normdecode
} // namespace fastllm
