/*
 * MXFP8, MXFP4 and NVFP4 MoE integration using FastLLM's in-tree Marlin kernel.
 *
 * The CUDA kernel is adapted from vLLM's Apache-2.0
 * marlin_moe_wna16 implementation and compiled directly into FastLLM.  It has
 * no Torch, Python, vLLM extension, dlopen, or machine-path dependency.
 *
 * Weight and scale permutations follow vLLM's Apache-2.0 implementations:
 *   vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py
 *   vllm/model_executor/layers/quantization/utils/marlin_utils.py
 *   csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu
 *
 * The original compact weights are allocated directly (outside FastLLM's
 * model-weight slab), repacked once during warmup, and then released.  This is
 * important for DeepSeek V4: retaining both layouts would cost roughly 16 GiB
 * per rank for all routed-expert layers.
 */

#include "devices/cuda/fastllm-cuda-activation.cuh"
#include "devices/cuda/fastllm-cuda-router-topk.cuh"
#include "fastllm-cuda.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/cuda/fastllm-mxfp4-marlin-tp.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"

namespace fastllm::cuda::nvfp4_tma_moe {
static thread_local Nvfp4PrefillMode prefillMode = Nvfp4PrefillMode::Disabled;
Nvfp4PrefillMode GetPrefillMode() { return prefillMode; }
void SetPrefillMode(Nvfp4PrefillMode mode) { prefillMode = mode; }
} // namespace fastllm::cuda::nvfp4_tma_moe

#include "devices/cuda/low_latency/router.cuh"
#include "devices/cuda/fastllm-cuda-pdl.cuh"
#include <cuda/atomic>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define MARLIN_NAMESPACE_NAME fastllm_marlin_moe_wna16
#include "marlin_moe/marlin_template.cuh"
#undef STATIC_ASSERT_SCALAR_TYPE_VALID
#undef MARLIN_NAMESPACE_NAME

#include "marlin_moe/verify_router_sm120.cuh"
#include "fastllm-block16-experts.cuh"
#include "utils/kernel_registry.h"

namespace fastllm_marlin_moe {

namespace marlin_kernel = ::fastllm_marlin_moe_wna16;
namespace marlin_types = ::fastllm_marlin_moe_types;

using MarlinMoeKernelFn = void (*)(
    const int4 *, const int4 *, int4 *, int4 *, const int4 *,
    const float *, const int4 *, const float *, const int4 *, const int *,
    const int32_t *, const int32_t *, const int32_t *, const float *,
    int, bool, int, int, int, int, int *, bool, bool, bool);

// Six 64x128 Gate/Up stages (FP4 weights, UE8M0 scales and eight BF16 rows)
// share the arena with four Down stages. The first 128 bytes hold route IDs.
constexpr int kVerifySharedBytes = 128 + 6 * (4096 + 256 + 1024);

struct VerifyExpertsArgs {
    const int4 *input;
    uint8_t *const *gateWeights;
    uint8_t *const *downWeights;
    int4 *gateUp;
    int4 *activation;
    int4 *output;
    int4 *temporary;
    const int32_t *sorted;
    const int32_t *experts;
    const int32_t *padded;
    const float *scores;
    int *locks;
};

template<int N>
__device__ __forceinline__ void VerifyProjection(const VerifyExpertsArgs &p, unsigned cta, unsigned blocks,
                                                 unsigned group = 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
    constexpr bool down = N == 4096;
    // Split-K reductions must not share locks or partial sums while the
    // two projections overlap. Each 16x128 FP32 tile occupies 512 int4s.
    const int sms = gridDim.x / 3;
    const int lockBase = down ? sms + 1 : 0;
    fastllm_marlin_verify::ExpertTile tile{reinterpret_cast<__nv_bfloat16 *>(p.activation),
                                           fastllm_marlin_verify::ExpertStates(p.locks, sms)};
    marlin_kernel::MarlinBody<marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
        128, 1, 8, 4, true, (down ? 4 : 6), 2, false, false, false, false, true, N, true>(
        down ? p.activation : p.input, reinterpret_cast<const int4 *>(down ? p.downWeights : p.gateWeights),
        down ? p.output : p.gateUp, p.temporary + lockBase * 512, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        p.sorted, p.experts, p.padded, p.scores, down ? 1 : 8, down, down ? 8 : 128,
        down ? 64 : 8, N, down ? 256 : 4096, p.locks + lockBase, false, false, true, cta, blocks, group, tile);
#endif
}

__global__ __launch_bounds__(128, 3) void FusedVerifyExpertsSm120(VerifyExpertsArgs p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
    // The normalized verification input is complete before routing begins.
    // Warm its 64 KiB while the router finishes top-k and tile grouping.
    if (blockIdx.x < 8 && threadIdx.x < 64) {
        const char *line = reinterpret_cast<const char *>(p.input) + blockIdx.x * 8192 + threadIdx.x * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(line) : "memory");
    }
    fastllm::cuda_pdl::Wait();
    const unsigned sms = gridDim.x / 3;
    // All three blocks per SM must be resident so a consumer can never
    // prevent its Gate/Up producer from being scheduled.
    VerifyProjection<512>(p, blockIdx.x % sms, sms, blockIdx.x / sms);
    __syncthreads();
    VerifyProjection<4096>(p, blockIdx.x, gridDim.x);
#endif
}

template <int VerifyN>
static constexpr MarlinMoeKernelFn IndexedMxfp4Kernel() {
    return marlin_kernel::Marlin<marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
        128, 1, 8, 4, true, 4, 2, false, false, false, false, true, false, VerifyN>;
}

static MarlinMoeKernelFn GetMarlinMoeKernel(int threadK, int threadN,
                                            int &threads, int tileRows = 8, bool foldBias = false, bool indexed = false, int verifyN = 0) {
    if (indexed) {
        if (threadK != 64 || threadN != 128) return nullptr;
        if (tileRows == 32) {
            threads = 128;
            return marlin_kernel::Marlin<marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
                marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
                128, 2, 8, 4, false, 4, 2, false, false, false, false, true>;
        }
        if (tileRows != 8) return nullptr;
        threads = 128;
        if (verifyN == 512) return IndexedMxfp4Kernel<512>();
        if (verifyN == 4096) return IndexedMxfp4Kernel<4096>();
        return IndexedMxfp4Kernel<0>();
    }
    if (tileRows == 32 && threadK == 64 && threadN == 128) {
        threads = 128;
        return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
            128, 2, 8, 4, false, 4, 2, false>;
    }
    if (threadK == 128 && threadN == 128) {
        threads = 256;
        return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
            256, 1, 8, 8, true, 4, 2, false>;
    }
    if (threadK == 64 && threadN == 128) {
        threads = 128;
        if (foldBias) return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
            128, 1, 8, 4, true, 4, 2, false, false, false, true>;

        return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(),
            128, 1, 8, 4, true, 4, 2, false>;
    }
    threads = 0;
    return nullptr;
}

static MarlinMoeKernelFn GetAwqMarlinMoeKernel(bool gate, bool smallBatch,
                                               int &threads) {
    if (smallBatch) {
        // vLLM's small-M choice: an 8-row MoE tile backed by the
        // 64x128x128-thread configuration. Decode routes at most eight rows,
        // so this avoids the 32/64-row padding used by prefill.
        threads = 128;
        return marlin_kernel::Marlin<
            marlin_types::kFloat16.id(), marlin_types::kU4.id(),
            marlin_types::kFloat16.id(), marlin_types::kFloat16.id(),
            128, 1, 8, 4, true, 4, 2, false>;
    }
    if (gate) {
        threads = 256;
        return marlin_kernel::Marlin<
            marlin_types::kFloat16.id(), marlin_types::kU4.id(),
            marlin_types::kFloat16.id(), marlin_types::kFloat16.id(),
            256, 4, 16, 4, false, 4, 2, false>;
    }
    threads = 128;
    return marlin_kernel::Marlin<
        marlin_types::kFloat16.id(), marlin_types::kU4.id(),
        marlin_types::kFloat16.id(), marlin_types::kFloat16.id(),
        128, 2, 8, 4, false, 4, 2, false>;
}

template<int Stages>
static MarlinMoeKernelFn GetNvfp4E4M3MarlinMoeKernelImpl(
        bool gate, bool smallBatch, int &threads) {
    if (smallBatch) {
        threads = 256;
        return marlin_kernel::Marlin<
            marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
            256, 1, 8, 8, true, Stages, 1, false>;
    }
    if (gate) {
        threads = 256;
        return marlin_kernel::Marlin<
            marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
            256, 4, 16, 4, false, Stages, 1, false>;
    }
    threads = 128;
    return marlin_kernel::Marlin<
        marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
        128, 2, 8, 4, false, Stages, 1, false>;
}

template <bool Gate, bool FullK = false>
static MarlinMoeKernelFn GetBf16Nvfp4MarlinMoeKernel(
        bool smallBatch, bool narrowPrefill, int &threads) {
    threads = (smallBatch || narrowPrefill) ? 256 : 128;
    if (smallBatch) {
        return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE4M3fn.id(),
            256, 1, 8, 8, true, 4, 1, false, Gate, FullK>;
    }
    if (narrowPrefill) {
        return marlin_kernel::Marlin<
            marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kBFloat16.id(), marlin_types::kFE4M3fn.id(),
            256, 1, 16, 4, false, 4, 1, false, Gate>;
    }
    return marlin_kernel::Marlin<
        marlin_types::kBFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kBFloat16.id(), marlin_types::kFE4M3fn.id(),
        128, 2, 8, 4, false, 4, 1, false, Gate>;
}

static bool Nvfp4MarlinIsSm75(int device) {
    int major = 0, minor = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
           major == 7 && minor == 5;
}

static MarlinMoeKernelFn GetNvfp4E4M3MarlinMoeKernel(
        bool gate, bool smallBatch, int &threads, bool bf16 = false,
        bool narrowPrefill = false) {
    if (bf16) {
        return gate
            ? GetBf16Nvfp4MarlinMoeKernel<true>(smallBatch, narrowPrefill, threads)
            : GetBf16Nvfp4MarlinMoeKernel<false>(smallBatch, narrowPrefill, threads);
    }
    return Nvfp4MarlinIsSm75(FastllmCudaGetDevice())
        ? GetNvfp4E4M3MarlinMoeKernelImpl<2>(gate, smallBatch, threads)
        : GetNvfp4E4M3MarlinMoeKernelImpl<4>(gate, smallBatch, threads);
}

constexpr int kSm75Nvfp4M32N128SharedBytes = 18432;

static int GetNvfp4E4M3MarlinMoeSharedMemorySize(
        bool gate, bool smallBatch, bool bf16 = false,
        bool narrowPrefill = false) {
    if (bf16) return smallBatch ? 45184 : (narrowPrefill ? 45312 : 35328);
    if (Nvfp4MarlinIsSm75(FastllmCudaGetDevice())) {
        return smallBatch ? 22656 : (gate ? 53248 : kSm75Nvfp4M32N128SharedBytes);
    }
    return smallBatch ? 45184 : (gate ? 71680 : 35328);
}

static int GetAwqMarlinMoeSharedMemorySize(bool gate, bool smallBatch) {
    // Match the two steady-state configurations selected by vLLM for this
    // W4A16 MoE shape.  The values include all activation, weight, scale,
    // zero-point, reduction, and route-metadata stages.
    if (smallBatch) {
        return 27392;
    }
    return gate ? 101376 : 49664;
}

static int GetMarlinMoeSharedMemorySize(int threadK, int threadN, int tileRows = 8, int packFactor = 8) {
    constexpr int stages = 4;
    const int threadM = std::max(16, tileRows);
    constexpr int groupSize = 32;

    int groupCount = (threadK + groupSize - 1) / groupSize;
    int scaleBytes = groupCount * threadN * 2 * stages;
    int activationBytes = stages * threadM * threadK * 2;
    int weightBytes = stages * (threadK * threadN / packFactor) * 4;
    int reductionBytes = threadM * (threadN + 8) * 2;
    int biasBytes = threadN * 2;
    int temporaryBytes =
        std::max(std::max(weightBytes, reductionBytes),
                 std::min(weightBytes, reductionBytes) + biasBytes);
    int metadataBytes = threadM * 16;
    return temporaryBytes + activationBytes + scaleBytes + metadataBytes;
}

static bool MarlinMoeDeviceSupported(int device) {
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                  device) == cudaSuccess &&
           major >= 8;
}

static bool PrepareMarlinMoeKernels(int device) {
    if (!MarlinMoeDeviceSupported(device)) {
        return false;
    }
    int maxSharedMemory = 0;
    if (cudaDeviceGetAttribute(&maxSharedMemory,
                               cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device) != cudaSuccess ||
        maxSharedMemory <= 0) {
        return false;
    }

    static const int configurations[][2] = {{128, 128}, {64, 128}};
    for (const auto &configuration : configurations) {
        int threads = 0;
        MarlinMoeKernelFn kernel =
            GetMarlinMoeKernel(configuration[0], configuration[1], threads);
        if (kernel == nullptr ||
            GetMarlinMoeSharedMemorySize(configuration[0], configuration[1]) >
                maxSharedMemory ||
            cudaFuncSetAttribute(kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 maxSharedMemory) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

// Optional exact-arithmetic MXFP4 specialization. Readiness is established
// while building the layer cache, never inside CUDA Graph capture.
static bool PrepareMarlinMoeFoldedBiasKernel() {
    int threads = 0;
    auto kernel = GetMarlinMoeKernel(64, 128, threads, 8, true);
    const bool ready = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        GetMarlinMoeSharedMemorySize(64, 128)) == cudaSuccess;
    if (!ready) cudaGetLastError();
    return ready;
}

// Optional prefill tile. The ordinary eight-row kernels remain usable on
// devices that cannot launch it.
static bool PrepareMarlinMoePrefillKernel(int device, bool indexed) {
    static thread_local std::map<std::pair<int, bool>, bool> ready;
    const auto key = std::make_pair(device, indexed);
    auto it = ready.find(key);
    if (it != ready.end()) return it->second;
    int threads = 0, available = 0;
    auto kernel = GetMarlinMoeKernel(64, 128, threads, 32, false, indexed);
    const int needed = GetMarlinMoeSharedMemorySize(64, 128, 32);
    bool ok = kernel && MarlinMoeDeviceSupported(device) &&
        cudaDeviceGetAttribute(&available, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
        needed <= available && cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, needed) == cudaSuccess;
    ready[key] = ok;
    return ok;
}

static bool PrepareAwqMarlinMoeKernels(int device) {
    if (!MarlinMoeDeviceSupported(device)) {
        return false;
    }
    int maxSharedMemory = 0;
    if (cudaDeviceGetAttribute(&maxSharedMemory,
                               cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device) != cudaSuccess ||
        maxSharedMemory <= 0) {
        return false;
    }
    for (bool smallBatch : {false, true}) {
        for (bool gate : {true, false}) {
            int threads = 0;
            MarlinMoeKernelFn kernel =
                GetAwqMarlinMoeKernel(gate, smallBatch, threads);
            int sharedMemory =
                GetAwqMarlinMoeSharedMemorySize(gate, smallBatch);
            if (kernel == nullptr || sharedMemory > maxSharedMemory ||
                cudaFuncSetAttribute(
                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    sharedMemory) != cudaSuccess) {
                return false;
            }
        }
    }
    return true;
}

// A 64-column down shard can have an odd number of K64 panels. The
// usual K128 decode tile would silently discard the last panel.
static MarlinMoeKernelFn Nvfp4K64DecodeKernel() {
    return marlin_kernel::Marlin<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
                                 marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(), 128, 1, 8, 4, true, 4,
                                 1, false>;
}
static bool PrepareNvfp4K64Decode(int device) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    static thread_local std::map<int, bool> ready;
    auto found = ready.find(device);
    if (found != ready.end())
        return found->second;
    cudaDeviceProp prop{};
    const bool ok = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major == 12 &&
                    cudaFuncSetAttribute(Nvfp4K64DecodeKernel(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         GetNvfp4E4M3MarlinMoeSharedMemorySize(false, true)) == cudaSuccess;
    if (!ok)
        cudaGetLastError();
    ready[device] = ok;
    return ok;
#endif
}

template<bool Gate, int Inter, bool SplitKTail = false>
static __global__ void Sm75Nvfp4Prefill(
        const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *, const float *,
        const int4 *scales, const float *global, const int4 *, const int *,
        const int *sorted, const int *expertIds, const int *padded, const float *scores,
        int, bool, int, int rows, int, int, int *locks, bool, bool, bool) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    constexpr int n = Gate ? (Inter * 2) : 2048, k = Gate ? 2048 : Inter;
    constexpr bool wideGate = Gate && SplitKTail;
    marlin_kernel::MarlinBody<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
        wideGate ? 256 : 128, wideGate ? 4 : 2, wideGate ? 16 : 8,
        4, false, 2, 1, false, false, !SplitKTail, false, false, 0, false, false, SplitKTail>(
        a, b, c, tmp, nullptr, nullptr, scales, global, nullptr, nullptr,
        sorted, expertIds, padded, scores, Gate ? 8 : 1, !Gate, k / 16,
        rows, n, k, locks, false, false, true, blockIdx.x, gridDim.x, blockIdx.y);
#endif
}

static __global__ void Sm75Nvfp4GateSwiglu256(
        const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *, const float *,
        const int4 *scales, const float *global, const int4 *, const int *,
        const int *sorted, const int *expertIds, const int *padded, const float *scores,
        int, bool, int, int rows, int, int, int *locks, bool, bool, bool) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    // One CTA owns two matching 32 x 128 tiles, with the same sorted rows.
    int4 gate[4];
#pragma unroll 1
    for (int phase = 0; phase < 2; ++phase) {
        const unsigned tile = (blockIdx.x / 2) * 4 + blockIdx.x % 2 + phase * 2;
        marlin_kernel::MarlinBody<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(), 128, 2, 8, 4, false, 2,
            1, false, false, true, false, false, 0, false, false, false, true>(
            a, b, c, tmp, nullptr, nullptr, scales, global, nullptr, nullptr,
            sorted, expertIds, padded, scores, 8, false, 128, rows, 512, 2048,
            locks, false, false, true, tile, gridDim.x * 2, 0, {}, gate, phase == 0);
    }
#endif
}

// Read the existing packed 16x64 Marlin tiles directly into registers. Each
// pair of warps shares the same 32 routed rows, and computes either matching
// gate/up columns or consecutive output columns. Keep Marlin's two FP32 K
// partitions and rounding points so packed and row-major results agree.
template<bool Gate>
static __global__ void Sm75BlockFp8Prefill(
        const half *x, uint8_t **weights, half *y, float **scales,
        const int *sorted, const int *tiles, const int *padded, int routes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    constexpr int Cols = 64, K = Gate ? 2048 : 256, N = Gate ? 512 : 2048;
    constexpr int Out = Gate ? 256 : N;
    constexpr auto fp16 = marlin_types::kFloat16.id();
    using Mma = marlin_kernel::MarlinScalarType<fp16>;
    const int base = blockIdx.y * 32;
    if (base >= *padded) return;
    const int tid = threadIdx.x, lane = tid % 32, side = (tid / 32) % 2, split = tid / 64;
    const int expert = tiles[blockIdx.y];
    const int col = Gate ? blockIdx.x * Cols + side * Out : (blockIdx.x * 2 + side) * Cols;
    const auto *w = reinterpret_cast<const uint4 *>(weights[expert]) + col + lane * 2 + split * 2 * N;
    const auto *s = scales[expert] + (col / 128) * (K / 128);
    const int route = sorted[base + tid / 4];
    const int row = unsigned(route) < unsigned(routes) ? route / (Gate ? 8 : 1) : 0;
    const auto *a = reinterpret_cast<const uint4 *>(x + row * K) + tid % 4;
    __shared__ union {
        uint4 input[2][32][8];
        float partial[Cols][64];
        unsigned output[32][Cols];
    } sm;
    Mma::FragC accum[2][Cols / 8] = {};
#pragma unroll 1
    for (int step = 0; step < K / 64; ++step) {
        const half2 scale = __float2half2_rn(s[step / 2] * 256.f);
        uint4 b[2][Cols / 32];
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int j = 0; j < Cols / 32; ++j)
                b[k][j] = w[(step * 4 + k) * N + j];
        auto &tile = sm.input[step % 2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            tile[tid / 4][(tid % 4 + 4 * i) ^ (tid / 4 % 8)] = a[step * 8 + i * 4];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            Mma::FragA ax[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                marlin_kernel::ldsm<4, fp16>(ax[i], &tile[i * 16 + lane % 16]
                    [(split * 4 + k * 2 + lane / 16) ^ (lane % 8)]);
#pragma unroll
            for (int j = 0; j < Cols / 8; ++j) {
                Mma::FragB bw;
                marlin_kernel::dequant<half2, marlin_types::kFE4M3fn.id(), true>(
                    reinterpret_cast<const int *>(&b[k][j / 4])[j % 4], &bw[0]);
                bw[0] = __hmul2(bw[0], scale);
                bw[1] = __hmul2(bw[1], scale);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    marlin_kernel::mma<fp16, false>(ax[i], bw, accum[i][j]);
            }
        }
    }
    __syncthreads();
    if (split) {
#pragma unroll
        for (int i = 0; i < Cols; ++i)
            sm.partial[i][tid - 64] = reinterpret_cast<float *>(accum)[i];
    }
    __syncthreads();
    if (!split) {
#pragma unroll
        for (int i = 0; i < Cols; ++i)
            reinterpret_cast<float *>(accum)[i] += sm.partial[i][tid];
    }
    __syncthreads();
    if (!split) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < Cols / 8; ++j) {
                auto &v = accum[i / 2][j];
                const half2 z = __floats2half2_rn(v[(i % 2) * 2], v[(i % 2) * 2 + 1]);
                const int c = side * (Cols / 2) + j * 4 + lane % 4;
                sm.output[i * 8 + lane / 4][c ^ ((lane / 4) * 4)] = *reinterpret_cast<const unsigned *>(&z);
            }
        }
    }
    __syncthreads();
    if (unsigned(route) >= unsigned(routes)) return;
    auto *dst = reinterpret_cast<uint4 *>(y + route * Out) + blockIdx.x * (Gate ? Cols / 8 : Cols / 4);
    const auto *src = reinterpret_cast<const uint4 *>(sm.output[tid / 4]);
#pragma unroll
    for (int j = 0; j < (Gate ? Cols / 32 : Cols / 16); ++j) {
        const int c = j * 4 + tid % 4;
        uint4 value = src[c ^ (tid / 4 % 8)];
        if constexpr (Gate) {
            const uint4 up = src[(c + Cols / 8) ^ (tid / 4 % 8)];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                half &g = reinterpret_cast<half *>(&value)[i];
                const float f = __half2float(g), u = __half2float(reinterpret_cast<const half *>(&up)[i]);
                g = __float2half_rn((f / (1.f + __expf(-f))) * u);
            }
        }
        dst[c] = value;
    }
#endif
}

static void ConfigureSm75Nvfp4DecodeKernels();
static bool PrepareNvfp4E4M3MarlinMoeKernels(int device, bool bf16 = false) {
    if (bf16 && !MarlinMoeDeviceSupported(device)) return false;
    if (!MarlinMoeDeviceSupported(device) && !Nvfp4MarlinIsSm75(device)) {
        return false;
    }
    int maxSharedMemory = 0;
    if (cudaDeviceGetAttribute(&maxSharedMemory,
                               cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device) != cudaSuccess ||
        maxSharedMemory <= 0) {
        return false;
    }
    for (int configuration = 0; configuration < (bf16 ? 4 : 2); ++configuration) {
        const bool smallBatch = configuration == 0 || configuration == 3;
        const bool narrowPrefill = configuration == 2;
        for (bool gate : {true, false}) {
            int threads = 0;
            MarlinMoeKernelFn kernel = GetNvfp4E4M3MarlinMoeKernel(
                gate, smallBatch, threads, bf16, narrowPrefill);
            if (configuration == 0 && gate) {
                // Older PTX can JIT on a newer device, but its Marlin entry is a stub.
                cudaFuncAttributes image{};
                if (!kernel || cudaFuncGetAttributes(&image, kernel) != cudaSuccess ||
                    (image.ptxVersion ? image.ptxVersion : image.binaryVersion) < (bf16 ? 80 : 75))
                    return false;
            }
            if (configuration == 3)
                kernel = gate ? GetBf16Nvfp4MarlinMoeKernel<true, true>(true, false, threads)
                              : GetBf16Nvfp4MarlinMoeKernel<false, true>(true, false, threads);
            int sharedMemory = GetNvfp4E4M3MarlinMoeSharedMemorySize(
                gate, smallBatch, bf16, narrowPrefill);
            if (kernel == nullptr || sharedMemory > maxSharedMemory ||
                cudaFuncSetAttribute(
                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    sharedMemory) != cudaSuccess) {
                return false;
            }
        }
    }
    if (!bf16 && Nvfp4MarlinIsSm75(device)) {
        ConfigureSm75Nvfp4DecodeKernels();
    }
    return true;
}

static bool LaunchMarlinMoe(
        const void *activation, const void *weight, void *output,
        float *temporaryOutput, const void *scales,
        const int32_t *sortedTokenIds, const int32_t *expertIds,
        const int32_t *numTokensPadded, const float *topkWeights,
        int topk, bool multiplyTopkWeights, int numGroups, int rows,
        int outputColumns, int inputColumns, int *workspace,
        cudaStream_t stream, int threadK, int threadN, int sms,
        int blocksPerSm, int tileRows = 8, bool foldBias = false, uint8_t *const *expertTable = nullptr, int verifyN = 0) {
    int threads = 0;
    MarlinMoeKernelFn kernel = GetMarlinMoeKernel(threadK, threadN, threads, tileRows, foldBias, expertTable != nullptr, verifyN);
    if (kernel == nullptr || activation == nullptr || (!expertTable && (!weight || !scales)) ||
        output == nullptr || temporaryOutput == nullptr ||
        sortedTokenIds == nullptr || expertIds == nullptr ||
        numTokensPadded == nullptr || topkWeights == nullptr ||
        workspace == nullptr || rows <= 0 || outputColumns <= 0 ||
        inputColumns <= 0 || numGroups != inputColumns / 32 ||
        inputColumns % threadK != 0 || outputColumns % threadN != 0 ||
        sms <= 0 || blocksPerSm <= 0) {
        return false;
    }

    kernel<<<sms * blocksPerSm, threads,
             GetMarlinMoeSharedMemorySize(threadK, threadN, tileRows), stream>>>(
        reinterpret_cast<const int4 *>(activation),
        expertTable ? reinterpret_cast<const int4 *>(expertTable) : reinterpret_cast<const int4 *>(weight),
        reinterpret_cast<int4 *>(output),
        reinterpret_cast<int4 *>(temporaryOutput),
        nullptr, nullptr, reinterpret_cast<const int4 *>(scales), nullptr,
        nullptr, nullptr, sortedTokenIds, expertIds, numTokensPadded,
        topkWeights, topk, multiplyTopkWeights, numGroups, rows,
        outputColumns, inputColumns, workspace, false, false, true);
    return cudaPeekAtLastError() == cudaSuccess;
}

static bool LaunchAwqMarlinMoe(
        bool gate, bool smallBatch, const void *activation,
        const void *weight, void *output,
        float *temporaryOutput, const void *scales, const void *zeros,
        const int32_t *sortedTokenIds, const int32_t *expertIds,
        const int32_t *numTokensPadded, const float *topkWeights,
        int topk, bool multiplyTopkWeights, int rows, int outputColumns,
        int inputColumns, int *workspace, cudaStream_t stream, int sms) {
    int threads = 0;
    MarlinMoeKernelFn kernel =
        GetAwqMarlinMoeKernel(gate, smallBatch, threads);
    if (kernel == nullptr || activation == nullptr || weight == nullptr ||
        output == nullptr || temporaryOutput == nullptr || scales == nullptr ||
        zeros == nullptr || sortedTokenIds == nullptr || expertIds == nullptr ||
        numTokensPadded == nullptr || topkWeights == nullptr ||
        workspace == nullptr || rows <= 0 || outputColumns <= 0 ||
        inputColumns <= 0 || inputColumns % 32 != 0 || sms <= 0) {
        return false;
    }

    const int blocksPerSm = smallBatch ? (gate ? 1 : 3) : (gate ? 1 : 2);
    kernel<<<sms * blocksPerSm, threads,
             GetAwqMarlinMoeSharedMemorySize(gate, smallBatch), stream>>>(
        reinterpret_cast<const int4 *>(activation),
        reinterpret_cast<const int4 *>(weight),
        reinterpret_cast<int4 *>(output),
        reinterpret_cast<int4 *>(temporaryOutput),
        nullptr, nullptr, reinterpret_cast<const int4 *>(scales), nullptr,
        reinterpret_cast<const int4 *>(zeros), nullptr, sortedTokenIds,
        expertIds, numTokensPadded, topkWeights, topk,
        multiplyTopkWeights, inputColumns / 32, rows, outputColumns,
        inputColumns, workspace, false, false, true);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Run two independent full-K tiles concurrently without changing the original
// logical grid used for partial reductions on narrowly sharded gate/up.
static __global__ void Nvfp4PairedGatePrefill(
        const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *bias, const float *aScales,
        const int4 *scales, const float *global, const int4 *zp, const int *groupIds,
        const int *sorted, const int *expertIds, const int *padded, const float *scores,
        int top, bool multiply, int groups, int m, int n, int k, int *locks,
        bool hasBias, bool atomic, bool fp32Reduce) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    marlin_kernel::MarlinBody<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
        128, 2, 8, 4, false, 4, 1, false, false, false, false, false, 0, false, true>(
        a,b,c,tmp,bias,aScales,scales,global,zp,groupIds,sorted,expertIds,padded,scores,
        top,multiply,groups,m,n,k,locks,hasBias,atomic,fp32Reduce,blockIdx.x,gridDim.x,blockIdx.y);
#endif
}

// The decode dispatcher checks the expert shape before selecting this kernel.
// Keeping N, K and the routing stride constant removes runtime divisions from
// tile addressing. The eight-slot loader counts valid routes with a warp ballot.
template<bool Gate, int NBlocks, int KBlocks, int Inter = 512>
static __global__ void Sm75Nvfp4Decode(
        const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *, const float *,
        const int4 *scales, const float *global, const int4 *, const int *,
        const int *sorted, const int *expertIds, const int *padded, const float *scores,
        int, bool multiply, int, int rows, int, int, int *locks, bool, bool, bool) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    constexpr int n = Gate ? Inter * 2 : 2048, k = Gate ? 2048 : Inter;
    // A routed 256-wide expert streams once through the SM75 decode tile.
    constexpr bool streamExpertWeights = Inter == 256;
    marlin_kernel::MarlinBody<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
        marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
        128, 1, NBlocks, KBlocks, true, 2, 1, false, false, true, false, false, 0, true,
        false, false, false, false, streamExpertWeights>(
        a, b, c, tmp, nullptr, nullptr, scales, global, nullptr, nullptr,
        sorted, expertIds, padded, scores, Gate ? 8 : 1, !Gate && multiply,
        k / 16, rows, n, k, locks, false, false, true, blockIdx.x, gridDim.x, blockIdx.y);
#endif
}

static void ConfigureSm75Nvfp4DecodeKernels() {
    MarlinMoeKernelFn sm75Kernels[] = {
        Sm75Nvfp4Decode<true, 4, 8, 256>, Sm75Nvfp4Decode<false, 8, 4, 256>,
        Sm75Nvfp4Decode<true, 4, 8, 512>, Sm75Nvfp4Decode<false, 8, 4, 512>,
    };
    for (MarlinMoeKernelFn k : sm75Kernels) {
        if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            cudaGetLastError();
        }
    }
}

// The SM89 candidates keep the original K tile, warp reduction and half
// rounding. Only direct eight-row verification has a route-independent,
// unsplit K dimension, so only that path can freely regroup experts.
enum class Sm89Tile { Prefill, Decode, Grouped, Paired };
constexpr int kSm89GateSharedBytes = 71680;
constexpr int kSm89DownSharedBytes = 35328;

template<bool Gate, Sm89Tile Tile = Sm89Tile::Prefill>
static __global__ void Sm89Nvfp4(
        const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *, const float *,
        const int4 *scales, const float *global, const int4 *, const int *,
        const int *sorted, const int *expertIds, const int *padded, const float *scores,
        int, bool, int, int rows, int, int, int *locks, bool, bool, bool) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ <= 890)
    constexpr bool paired = Tile == Sm89Tile::Paired;
    constexpr bool decode = Tile != Sm89Tile::Prefill;
    constexpr bool wide = Gate && !decode;
    constexpr bool fullK = Tile == Sm89Tile::Grouped || paired;
    constexpr int n = Gate ? 1024 : 2048, k = Gate ? 2048 : 512;
    int4 gate[1];
#pragma unroll 1
    for (int phase = 0; phase < (paired ? 2 : 1); ++phase) {
        // One CTA owns corresponding 128-column tiles in both halves.
        unsigned tile = paired ? blockIdx.x / 4 * 8 + blockIdx.x % 4 + phase * 4 : blockIdx.x;
        marlin_kernel::MarlinBody<marlin_types::kFloat16.id(), marlin_types::kFE2M1f.id(),
            marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
            wide || decode ? 256 : 128, decode ? 1 : (wide ? 4 : 2), wide ? 16 : 8,
            decode ? 8 : 4, decode, 4, 1, false, false, fullK, false, false, 0,
            decode, false, false, paired>(
            a, b, c, tmp, nullptr, nullptr, scales, global, nullptr, nullptr,
            sorted, expertIds, padded, scores, Gate ? 8 : 1, !Gate, k / 16,
            rows, n, k, locks, false, false, true, tile, gridDim.x * (paired ? 2 : 1),
            0, {}, gate, phase == 0);
    }
#endif
}

static bool LaunchNvfp4E4M3MarlinMoe(
        bool gate, bool smallBatch, const void *activation,
        const void *weight, void *output, float *temporaryOutput,
        const void *scales, const float *globalScale,
        const int32_t *sortedTokenIds, const int32_t *expertIds,
        const int32_t *numTokensPadded, const float *topkWeights,
        int topk, bool multiplyTopkWeights, int rows, int outputColumns,
        int inputColumns, int *workspace, cudaStream_t stream, int sms,
        bool bf16, bool narrowPrefill, bool singleToken,
        bool groupedRows, bool sm75Decode, int sm75PrefillRowTiles, const int32_t *row32Experts,
        bool useSplitKTail, bool sm89, bool fuseGate = false) {
    int threads = 0;
    MarlinMoeKernelFn kernel = GetNvfp4E4M3MarlinMoeKernel(
        gate, smallBatch, threads, bf16, narrowPrefill);
    // Large gate/up shards ending in 128 columns use the existing N128/M32
    // prefill tile. Gate and up share a single global scale in this layout.
    const bool shortN = !bf16 && gate && !smallBatch && outputColumns % 256 != 0;
    if (shortN)
        kernel = GetNvfp4E4M3MarlinMoeKernel(false, false, threads);
    if (!bf16 && smallBatch && inputColumns % 128 != 0) {
        kernel = Nvfp4K64DecodeKernel();
        threads = 128;
    }
    if (groupedRows) {
        kernel = gate ? GetBf16Nvfp4MarlinMoeKernel<true, true>(true, false, threads)
                      : GetBf16Nvfp4MarlinMoeKernel<false, true>(true, false, threads);
    }
    if (kernel == nullptr || activation == nullptr || weight == nullptr ||
        output == nullptr || temporaryOutput == nullptr || scales == nullptr ||
        globalScale == nullptr || sortedTokenIds == nullptr ||
        expertIds == nullptr || numTokensPadded == nullptr ||
        topkWeights == nullptr || workspace == nullptr || rows <= 0 ||
        outputColumns <= 0 || inputColumns <= 0 ||
        inputColumns % 16 != 0 || sms <= 0) {
        return false;
    }

    const bool paired = shortN && FastllmCudaRuntimeArch() == 120;
    if (paired) kernel = Nvfp4PairedGatePrefill;
    const int blocksPerSm = narrowPrefill ? 2 : (gate ? 1 : 2);
    int blocks = sms * blocksPerSm;
    int sharedMemory = GetNvfp4E4M3MarlinMoeSharedMemorySize(
        gate && !shortN, smallBatch, bf16, narrowPrefill);
    if (sm75Decode) {
        // Keep the K tile and its reduction order independent of how many
        // later draft tokens route to this expert.
        const int inter = gate ? (outputColumns / 2) : inputColumns;
        if (inter == 256) {
            kernel = gate ? Sm75Nvfp4Decode<true, 4, 8, 256> : Sm75Nvfp4Decode<false, 8, 4, 256>;
        } else {
            kernel = gate ? Sm75Nvfp4Decode<true, 4, 8, 512> : Sm75Nvfp4Decode<false, 8, 4, 512>;
        }
        threads = 128;
        sharedMemory = (gate ? 16 : 15) * 1024;
        blocks = sms * 4;
    }
    if (bf16 && smallBatch && singleToken) {
        // Each route owns one padded 8-row block; the selected kernel has
        // 128-column tiles. Give each tile its full K range when there are
        // enough tiles to fill the device, avoiding cross-CTA FP32 reduction.
        // Keep split-K for smaller grids and respect the workspace capacity.
        const int64_t tiles =
            (int64_t)(outputColumns / 128) * (gate ? topk : rows);
        if (tiles >= sms && tiles <= (int64_t)sms * 4) {
            blocks = (int)tiles;
        }
    }
    auto launch = [&](MarlinMoeKernelFn fn, dim3 grid, int blockThreads, int smem, const int32_t *experts) {
        fn<<<grid, blockThreads, smem, stream>>>(
            reinterpret_cast<const int4 *>(activation),
            reinterpret_cast<const int4 *>(weight),
            reinterpret_cast<int4 *>(output),
            reinterpret_cast<int4 *>(temporaryOutput),
            nullptr, nullptr, reinterpret_cast<const int4 *>(scales),
            globalScale, nullptr, nullptr, sortedTokenIds, experts,
            numTokensPadded, topkWeights, topk, multiplyTopkWeights,
            inputColumns / 16, rows, outputColumns, inputColumns, workspace,
            false, false, true);
        return cudaPeekAtLastError() == cudaSuccess;
    };
    if (sm89 && smallBatch) {
        if (fuseGate) {
            // One pair per CTA, even when every route uses a different expert.
            return launch(Sm89Nvfp4<true, Sm89Tile::Paired>, rows * 8 * 4, 256, sharedMemory, expertIds);
        }
        if ((gate ? rows : rows / 8) == 8) {
            kernel = gate ? Sm89Nvfp4<true, Sm89Tile::Grouped> : Sm89Nvfp4<false, Sm89Tile::Grouped>;
            blocks = 2 * sms;
        } else {
            kernel = gate ? Sm89Nvfp4<true, Sm89Tile::Decode> : Sm89Nvfp4<false, Sm89Tile::Decode>;
        }
    } else if (sm89) {
        kernel = gate ? Sm89Nvfp4<true> : Sm89Nvfp4<false>;
        sharedMemory = gate ? kSm89GateSharedBytes : kSm89DownSharedBytes;
    }
    if (sm75PrefillRowTiles) {
        const int tiles = static_cast<int>(std::min<int64_t>(INT_MAX,
            int64_t(sm75PrefillRowTiles) * (outputColumns / 128)));
        if (fuseGate) return launch(Sm75Nvfp4GateSwiglu256, tiles / 2, 128,
                                    kSm75Nvfp4M32N128SharedBytes, row32Experts);
        const bool inter512 = gate ? (outputColumns == 1024) : (inputColumns == 512);
        MarlinMoeKernelFn prefillFn = inter512
            ? (gate ? Sm75Nvfp4Prefill<true, 512> : Sm75Nvfp4Prefill<false, 512>)
            : (gate ? Sm75Nvfp4Prefill<true, 256> : Sm75Nvfp4Prefill<false, 256>);
        const bool launched = launch(prefillFn, tiles, 128, kSm75Nvfp4M32N128SharedBytes, row32Experts);
        if (!launched || !useSplitKTail) return launched;
        // Reproduce the original FP32 split-K stripes on the final tiles.
        auto tail = gate ? Sm75Nvfp4Prefill<true, 512, true> : Sm75Nvfp4Prefill<false, 512, true>;
        return launch(tail, blocks, threads, sharedMemory, expertIds);
    }
    return launch(kernel, dim3(blocks, paired ? 2 : 1), threads, sharedMemory, expertIds);
}

template <typename T>
__device__ __forceinline__ float ToFloat(T value);

template <>
__device__ __forceinline__ float ToFloat(float value) { return value; }

template <>
__device__ __forceinline__ float ToFloat(half value) {
    return __half2float(value);
}

template <>
__device__ __forceinline__ float ToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T FromFloat(float value);

template <>
__device__ __forceinline__ float FromFloat(float value) { return value; }

template <>
__device__ __forceinline__ half FromFloat(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat(float value) {
    return __float2bfloat16_rn(value);
}

// FastLLM compact MXFP4 is [N, K/2] bytes.  vLLM first views each row as
// uint32 and transposes it to GPTQ layout [K/8, N] before Marlin repacking.
__global__ void TransposePackedMarlinWordsKernel(const uint32_t *__restrict__ source,
                                         uint32_t *__restrict__ destination,
                                         int rows, int packedK) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * packedK;
    if (id >= count) {
        return;
    }
    int row = id / packedK;
    int k = id - row * packedK;
    destination[(size_t)k * rows + row] = source[id];
}

// Row format: FP32 global, followed by K/16 blocks of 8 FP4 bytes + E4M3.
__global__ void TransposeRowPackedFp4Kernel(const uint8_t *source,
                                           uint32_t *destination,
                                           int rows, int packedK) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * packedK) return;
    int row = id / packedK, k = id % packedK;
    const uint8_t *p = source + (size_t)row * (4 + packedK / 2 * 9) +
                       4 + k / 2 * 9 + (k % 2) * 4;
    destination[(size_t)k * rows + row] =
        uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

// Check every row before retiring the native layout. The global transformation
// below requires a constant global per gate/up/down tensor. Scales outside the
// lossless S0E5M3 range retain the native fallback instead of silently clipping.
__global__ void InspectRowPackedNvfp4Kernel(const uint8_t *source, int rows,
                                           int groups, int globalCount,
                                           float *globals, int *invalid) {
    int row = blockIdx.x;
    int stride = 4 + groups * 9;
    int part = globalCount == 2 && row >= rows / 2 ? 1 : 0;
    float expected = *(const float *)(source + (size_t)part * (rows / 2) * stride);
    float actual = *(const float *)(source + (size_t)row * stride);
    if (threadIdx.x == 0) {
        if (row == part * (rows / 2)) globals[part] = actual;
        if (!(actual > 0.0f) || !isfinite(actual) || actual != expected) atomicExch(invalid, 1);
    }
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        uint8_t scale = source[(size_t)row * stride + 12 + g * 9];
        if (scale > 126 || (scale != 0 && scale < 8)) atomicExch(invalid, 1);
    }
}

// Equivalent to marlin_permute_scales(..., group_size=32, is_a_8bit=False)
// followed by mxfp4_marlin_process_scales(..., input_dtype=fp16/bf16).
// E8M0 values are exact powers of two, so conversion through fp16/bf16 does
// not alter the byte; only the two permutations need to be materialized.
__global__ void PermuteMarlinE8M0ScalesKernel(const uint8_t *__restrict__ source,
                                         uint8_t *__restrict__ destination,
                                         int outputRows, int groups, int *unsafeBias = nullptr) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int count = outputRows * groups;
    if (id >= count) {
        return;
    }

    // mxfp4_marlin_process_scales: [0, 2, 1, 3] in each group of four.
    constexpr int processPerm[4] = {0, 2, 1, 3};
    int block = id & ~63;
    int position = id & 63;
    int afterProcess = (position & ~3) + processPerm[position & 3];

    // get_scale_perms(): destination i*8+j reads source i+8*j.
    int scaleSource = (afterProcess >> 3) + 8 * (afterProcess & 7);
    int transposedFlat = block + scaleSource;
    int group = transposedFlat / outputRows;
    int row = transposedFlat - group * outputRows;
    const uint8_t exponent = source[(size_t)row * groups + group];
    destination[id] = exponent;
    // Preserve the compact scales for every fallback and other batch shape.
    // One unsafe byte disables bias folding for the whole layer.
    if (unsafeBias && (exponent == 0 || exponent >= 128)) atomicExch(unsafeBias, 1);
}

// Convert planar raw E4M3 block-16 scales into Marlin's special S0E5M3
// layout. This is the same scale permutation and normalization used by the
// existing dense NVFP4 Marlin path, but keeps the checkpoint bytes compact
// until the one-time GPU repack.
__global__ void BuildNvfp4E4M3MarlinScalesKernel(
        const uint8_t *__restrict__ source,
        uint8_t *__restrict__ destination,
        int outputRows, int groups, int globalCount,
        float global0, float global1, float commonGlobal, bool rowPacked = false) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int count = outputRows * groups;
    if (id >= count) {
        return;
    }

    constexpr int processPerm[4] = {0, 2, 1, 3};
    int block = id & ~63;
    int position = id & 63;
    int afterProcess = (position & ~3) + processPerm[position & 3];
    int scaleSource = (afterProcess >> 3) + 8 * (afterProcess & 7);
    int transposedFlat = block + scaleSource;
    int group = transposedFlat / outputRows;
    int row = transposedFlat - group * outputRows;

    __nv_fp8_e4m3 rawScale;
    rawScale.__x = rowPacked
        ? source[(size_t)row * (4 + groups * 9) + 12 + group * 9]
        : source[(size_t)row * groups + group];
    float tensorGlobal =
        globalCount == 2 && row >= outputRows / 2 ? global1 : global0;
    float normalizedScale = (rowPacked || tensorGlobal == commonGlobal) ? static_cast<float>(rawScale) :
        static_cast<float>(rawScale) * tensorGlobal / commonGlobal;
    half normalized = __float2half_rn(normalizedScale);
    half shifted = __hmul(normalized, __float2half_rn(128.0f));
    uint16_t bits = __half_as_ushort(shifted);
    // The FP16 kernels reconstruct half bits 7..14 directly, including
    // shifted scales below 2. Only the row-packed BF16 encoding needs the cutoff.
    destination[id] = rowPacked && __half2float(shifted) < 2.0f
                          ? 0
                          : static_cast<uint8_t>(bits >> 7);
}

__global__ void BuildEpMetadataKernel(const int32_t *__restrict__ globalIndices,
                                      int32_t *__restrict__ sortedTokenIds,
                                      int32_t *__restrict__ expertIds,
                                      int32_t *__restrict__ numTokensPadded,
                                      int topk, int ownerRank, int ownerCount,
                                      int localExperts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int active = 0;
    for (int slot = 0; slot < topk; ++slot) {
        int expert = globalIndices[slot];
        if (ownerRank < 0 || ownerCount <= 0 || expert < 0 ||
            expert % ownerCount != ownerRank) {
            continue;
        }
        int localExpert = expert / ownerCount;
        if (localExpert < 0 || localExpert >= localExperts) {
            continue;
        }
        int base = active * 8;
        sortedTokenIds[base] = slot;
        for (int i = 1; i < 8; ++i) {
            sortedTokenIds[base + i] = topk;
        }
        expertIds[active] = localExpert;
        ++active;
    }
    numTokensPadded[0] = active * 8;
}

// Fallback metadata outside the compact small-batch path. Each route uses
// row zero of an eight-row tile and retains its original flattened route id.
__global__ void BuildEpMetadataRowsKernel(
        const int32_t *__restrict__ globalIndices,
        int32_t *__restrict__ sortedTokenIds,
        int32_t *__restrict__ expertIds,
        int32_t *__restrict__ secondaryExpertIds,
        int32_t *__restrict__ numTokensPadded,
        int rows, int topk, int ownerRank, int ownerCount,
        int localExperts) {
    if (blockIdx.x != 0) {
        return;
    }
    const int routes = rows * topk;

    // The single-owner path receives valid TopK expert ids and needs no
    // filtering or compaction.  Routes therefore map one-to-one to padded
    // Marlin blocks and can be generated independently.  Writing the second
    // expert-id array here also removes a tiny D2D copy from every MoE layer.
    if (ownerRank == 0 && ownerCount == 1) {
        for (int route = threadIdx.x; route < routes;
             route += blockDim.x) {
            const int expert = globalIndices[route];
            const int base = route * 8;
            reinterpret_cast<int4 *>(sortedTokenIds + base)[0] =
                make_int4(route, routes, routes, routes);
            reinterpret_cast<int4 *>(sortedTokenIds + base)[1] =
                make_int4(routes, routes, routes, routes);
            expertIds[route] = expert;
            if (secondaryExpertIds != nullptr) {
                secondaryExpertIds[route] = expert;
            }
        }
        if (threadIdx.x == 0) {
            numTokensPadded[0] = routes * 8;
        }
        return;
    }

    if (threadIdx.x != 0) {
        return;
    }
    int activeBlocks = 0;
    for (int route = 0; route < routes; ++route) {
        int expert = globalIndices[route];
        if (ownerRank < 0 || ownerCount <= 0 || expert < 0 ||
            expert % ownerCount != ownerRank) {
            continue;
        }
        int localExpert = expert / ownerCount;
        if (localExpert < 0 || localExpert >= localExperts) {
            continue;
        }
        int base = activeBlocks * 8;
        sortedTokenIds[base] = route;
        for (int position = base + 1; position < base + 8; ++position) {
            sortedTokenIds[position] = routes;
        }
        expertIds[activeBlocks] = localExpert;
        if (secondaryExpertIds != nullptr) {
            secondaryExpertIds[activeBlocks] = localExpert;
        }
        ++activeBlocks;
    }
    numTokensPadded[0] = activeBlocks * 8;
}

// Each CTA groups up to Threads routes into eight-row expert tiles. Original
// route IDs preserve the output scatter and subsequent token reduction order.
template <int Threads = 128, bool emitAbsent = false>
__device__ __forceinline__ void BuildGroupedMoeRows(
        const int32_t *indices, int32_t *sortedTokenIds,
        int32_t *gateExpertIds, int32_t *downExpertIds,
        int32_t *numTokensPadded, int routes, int localExperts,
        int ownerRank, int ownerCount) {
    __shared__ int experts[Threads], blocks[Threads], warpCounts[Threads / 32];
    const int route = threadIdx.x;
    int expert = route < routes ? indices[route] : -1;
    const bool valid = expert >= 0 && expert % ownerCount == ownerRank && expert / ownerCount < localExperts;
    const bool local = valid || (emitAbsent && route < routes);
    // A native projection writes zero for the sentinel expert, even in a reused graph buffer.
    expert = valid ? expert / ownerCount : (local ? localExperts : -1);
    experts[route] = expert;
    __syncthreads();
    int count = 0, leader = route;
    // Nonlocal and inactive lanes cannot emit a tile or a token. Their
    // counts are unused; scanning their shared -1 entries only adds work.
    if (local) {
        for (int i = 0; i < route; ++i) {
            if (experts[i] == expert) {
                if (count % 8 == 0) leader = i;
                ++count;
            }
        }
    }
    const bool first = local && count % 8 == 0;
    if (first) leader = route;
    int prefix = first;
    const int lane = route % 32, warp = route / 32;
    for (int offset = 1; offset < 32; offset *= 2) {
        int previous = __shfl_up_sync(0xffffffff, prefix, offset);
        if (lane >= offset) prefix += previous;
    }
    if (lane == 31) warpCounts[warp] = prefix;
    __syncthreads();
    for (int i = 0; i < warp; ++i) prefix += warpCounts[i];
    if (route == Threads - 1) numTokensPadded[0] = prefix * 8;
    if (first) {
        const int block = prefix - 1;
        blocks[route] = block;
        gateExpertIds[block] = expert;
        if (downExpertIds) downExpertIds[block] = expert;
        reinterpret_cast<int4 *>(sortedTokenIds + block * 8)[0] =
            make_int4(routes, routes, routes, routes);
        reinterpret_cast<int4 *>(sortedTokenIds + block * 8)[1] =
            make_int4(routes, routes, routes, routes);
    }
    __syncthreads();
    if (local) sortedTokenIds[blocks[leader] * 8 + count % 8] = route;
}

#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
template<int Threads>
__global__ void BuildTmaRoutePlan(const int *indices, int *plan, int routes, int experts,
                                  const float4 *input, half2 *converted, size_t vectors) {
    constexpr int chunk = fastllm::cuda::nvfp4_tma_moe::RouteChunk;
    const int planBlocks = 1 + (routes - 1) / chunk;
    if (blockIdx.x >= planBlocks) {
        const size_t i = size_t(blockIdx.x - planBlocks) * Threads + threadIdx.x;
        if (i < vectors) {
            const float4 x = input[i];
            converted[2 * i] = __halves2half2(__float2half_rz(x.x), __float2half_rz(x.y));
            converted[2 * i + 1] = __halves2half2(__float2half_rz(x.z), __float2half_rz(x.w));
        }
        return;
    }
    const int first = blockIdx.x * chunk, count = min(chunk, routes - first);
    int *tile = plan + size_t(blockIdx.x) * fastllm::cuda::nvfp4_tma_moe::RouteChunkStride;
    BuildGroupedMoeRows<Threads, true>(indices + first, tile, tile + 8 * count, nullptr, tile + 9 * count,
                                      count, experts, 0, 1);
}
#endif

// Four top-8 tokens fit in one warp. Assign equal expert IDs to the same
// eight-route tile, keeping both the tile and scatter order stable.
__global__ void BuildDecodeMoeRows32(const int *indices, int *sorted, int *experts,
                                     int *padded, int expertCount, const float *input, half *activation) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Additional warps convert the FP32 residual in parallel with route packing.
    if (blockIdx.x) {
        const int shift = ((blockIdx.x - 1) * blockDim.x + threadIdx.x) * 4;
        const float4 x = *reinterpret_cast<const float4 *>(input + shift);
        auto *out = reinterpret_cast<half2 *>(activation + shift);
        // Match FastllmCudaFloat2HalfKernel at the expert input boundary.
        out[0] = __halves2half2(__float2half_rz(x.x), __float2half_rz(x.y));
        out[1] = __halves2half2(__float2half_rz(x.z), __float2half_rz(x.w));
        return;
    }
    constexpr unsigned full = 0xffffffffu;
    constexpr int routes = 32;
    const int lane = threadIdx.x, expert = indices[lane];
    const bool valid = unsigned(expert) < unsigned(expertCount);
    const unsigned bit = 1u << lane, preceding = bit - 1;
    const unsigned peers = __match_any_sync(full, expert);
    const int rank = __popc(peers & preceding);
    const bool startsTile = valid && rank % 8 == 0;
    const unsigned leaders = __ballot_sync(full, startsTile);
    if (lane == 0) *padded = __popc(leaders) * 8;
    if (startsTile) {
        const int tile = __popc(leaders & preceding);
        experts[tile] = expert;
        const int4 padding = make_int4(routes, routes, routes, routes);
        reinterpret_cast<int4 *>(sorted)[2 * tile] = padding;
        reinterpret_cast<int4 *>(sorted)[2 * tile + 1] = padding;
    }
    __syncwarp();
    if (valid) {
        const int leader = 31 - __clz(peers & leaders & (preceding | bit));
        const int tile = __popc(leaders & ((1u << leader) - 1));
        sorted[tile * 8 + rank % 8] = lane;
    }
#endif
}

__global__ void BuildGroupedMoeRowsKernel(
        const int32_t *indices, int32_t *sortedTokenIds,
        int32_t *gateExpertIds, int32_t *downExpertIds,
        int32_t *numTokensPadded, int routes, int localExperts,
        int ownerRank = 0, int ownerCount = 1) {
    BuildGroupedMoeRows(indices, sortedTokenIds, gateExpertIds, downExpertIds, numTokensPadded,
                        routes, localExperts, ownerRank, ownerCount);
}

__global__ void BuildGroupedMoeRows256Kernel(
        const int32_t *indices, int32_t *sortedTokenIds,
        int32_t *gateExpertIds, int32_t *downExpertIds,
        int32_t *numTokensPadded, int routes, int localExperts,
        int ownerRank = 0, int ownerCount = 1) {
    BuildGroupedMoeRows<256>(indices, sortedTokenIds, gateExpertIds, downExpertIds, numTokensPadded,
                             routes, localExperts, ownerRank, ownerCount);
}

template <int Threads>
__device__ __forceinline__ void SelectGroupedMarlinRoutesBody(const float *probabilities, const float *bias,
        int32_t *ids, float *scores, int32_t *sortedIds, int32_t *experts, int32_t *padded,
        bool normalize, float scale) {
    constexpr int warps = Threads / 32;
    __shared__ fastllm::cuda::RouterTopKScratch<8> scratch[warps];
    const int warp = threadIdx.x / 32;
    for (int row = warp; row < 8; row += warps) {
        fastllm::cuda::SelectRouterTopK<256, 8>(probabilities + row * 256, bias,
            ids + row * 8, scores + row * 8, true, normalize, scale, scratch[warp]);
        __syncwarp();
    }
    __syncthreads();
    BuildGroupedMoeRows<Threads>(ids, sortedIds, experts, nullptr, padded, 64, 256, 0, 1);
}

__global__ void SelectGroupedMarlinRoutes(const float *probs, const float *bias, int32_t *ids,
        float *scores, int32_t *sortedIds, int32_t *experts, int32_t *padded, bool normalize, float scale, int *verifyReady) {
    if (verifyReady && threadIdx.x < fastllm_marlin_verify::kRoutes) verifyReady[threadIdx.x] = 0;
    SelectGroupedMarlinRoutesBody<128>(probs, bias, ids, scores, sortedIds, experts, padded, normalize, scale);
}

// Each CTA projects one expert. The last CTA selects all eight rows and
// constructs stable Marlin tiles without a separate router graph node.
__global__ void ProjectGroupedMarlinRoutes(const __nv_bfloat16 *input, const float *weight,
        float *probs, const float *bias, int32_t *ids, float *scores, int32_t *sortedIds,
        int32_t *experts, int32_t *padded, unsigned *finished, bool normalize, float scale, int *verifyReady) {
    if (verifyReady && blockIdx.x == 0 && threadIdx.x < fastllm_marlin_verify::kRoutes) verifyReady[threadIdx.x] = 0;
    const int t = threadIdx.x;
    __shared__ float dot[8][8];
    __shared__ bool last;
    fastllm::cuda::low_latency::RouterRowsBody<8, 4096>(input, weight, probs, 8, 256,
        t, 0, blockIdx.x, dot);
    __syncthreads();
    if (t == 0) {
        ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> ticket(*finished);
        last = ticket.fetch_add(1, ::cuda::memory_order_acq_rel) == gridDim.x - 1;
        if (last) ticket.store(0, ::cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (last)
        SelectGroupedMarlinRoutesBody<256>(probs, bias, ids, scores, sortedIds, experts, padded, normalize, scale);
}

__global__ void ClearAwqMoeRouteCountsKernel(
        int32_t *__restrict__ expertCounts, int experts) {
    int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert < experts) {
        expertCounts[expert] = 0;
    }
}

__global__ void CountAwqMoeRoutesKernel(
        const int32_t *__restrict__ indices,
        int32_t *__restrict__ expertCounts, int routes, int experts,
        int ownerRank, int ownerCount) {
    int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route >= routes) {
        return;
    }
    int expert = indices[route];
    if (expert < 0 || expert % ownerCount != ownerRank) return;
    expert /= ownerCount;
    if ((unsigned int)expert < (unsigned int)experts) {
        atomicAdd(expertCounts + expert, 1);
    }
}

__global__ void BuildAwqMoeRouteOffsetsKernel(
        const int32_t *__restrict__ expertCounts,
        int32_t *__restrict__ expertStarts,
        int32_t *__restrict__ sortedTokenIds,
        int32_t *__restrict__ gateExpertIds,
        int32_t *__restrict__ downExpertIds,
        int32_t *__restrict__ numTokensPadded, int routes, int experts,
        int gateBlock, int downBlock) {

    constexpr int threads = 256;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scratch;
    int base = 0;
    for (int tile = 0; tile < experts; tile += threads) {
        const int expert = tile + threadIdx.x;
        const int count = expert < experts ? expertCounts[expert] : 0;
        const int padded = (count + gateBlock - 1) / gateBlock * gateBlock;
        int offset, tileSize;
        Scan(scratch).ExclusiveSum(padded, offset, tileSize);
        if (expert < experts) {
            const int start = base + offset;
            expertStarts[expert] = start;
            // The stable scatter fills the valid prefix of each expert.
            for (int j = count; j < padded; ++j) sortedTokenIds[start + j] = routes;
            for (int j = 0; j < padded; j += gateBlock) gateExpertIds[(start+j)/gateBlock] = expert;
            if (downExpertIds) {
                for (int j = 0; j < padded; j += downBlock) downExpertIds[(start+j)/downBlock] = expert;
            }
        }
        base += tileSize;
        __syncthreads();
    }
    if (threadIdx.x == 0) *numTokensPadded = base;
}

// Preserve the flattened route order within every expert. The parallel
// atomic-scatter implementation is fast, but its row assignment depends on
// block scheduling. Different assignments are mathematically equivalent, yet
// the tensor-core row layout can change low-order FP16 results enough to flip
// a near-tied token. Assign one block to each expert and compact fixed route
// tiles with warp ballots. This keeps the result deterministic while exposing
// enough blocks to hide the scan latency and requires no extra workspace.
__global__ void ScatterAwqMoeRoutesStableKernel(
        const int32_t *__restrict__ indices,
        const int32_t *__restrict__ expertStarts,
        int32_t *__restrict__ sortedTokenIds, int routes, int experts,
        int ownerRank, int ownerCount) {
    int expert = blockIdx.x;
    if (expert >= experts) {
        return;
    }

    constexpr int WARPS = 8;
    __shared__ int warpOffsets[WARPS];
    __shared__ int tileCount;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int outputOffset = expertStarts[expert];
    for (int tile = 0; tile < routes; tile += blockDim.x) {
        int route = tile + threadIdx.x;
        bool selected = route < routes && indices[route] == expert * ownerCount + ownerRank;
        unsigned int mask = __ballot_sync(0xffffffffu, selected);
        if (lane == 0) {
            warpOffsets[warp] = __popc(mask);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int prefix = 0;
#pragma unroll
            for (int i = 0; i < WARPS; ++i) {
                int count = warpOffsets[i];
                warpOffsets[i] = prefix;
                prefix += count;
            }
            tileCount = prefix;
        }
        __syncthreads();
        if (selected) {
            unsigned int lowerLanes = lane == 0
                ? 0u : (0xffffffffu >> (32 - lane));
            int rank = warpOffsets[warp] + __popc(mask & lowerLanes);
            sortedTokenIds[outputOffset + rank] = route;
        }
        __syncthreads();
        outputOffset += tileCount;
    }
}

// Deterministic 3-pass __match_any_sync route builder (bit-identical to ScatterAwqMoeRoutesStableKernel).
// Reads indices only twice instead of experts times, with zero global atomics.
constexpr int kFastRouteHistBlocks = 64;

__global__ __launch_bounds__(32, 8)
void CountAwqMoeBlockHist64Kernel(
        const int32_t *__restrict__ indices,
        int32_t *__restrict__ blockHist,
        int routes, int experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ int shHist[256];
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
#pragma unroll
    for (int i = 0; i < 8; ++i) shHist[i * 32 + lane] = 0;
    __syncwarp();
    const int chunk = (routes + kFastRouteHistBlocks - 1) / kFastRouteHistBlocks;
    const int start = b * chunk;
    const int end = min(routes, start + chunk);
    for (int base = start; base < end; base += 32) {
        const int r = base + lane;
        const int e = (r < end) ? indices[r] : -1;
        const bool valid = ((unsigned int)e < (unsigned int)experts);
        const unsigned int activeMask = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            const unsigned int match = __match_any_sync(activeMask, e);
            if (lane == (__ffs(match) - 1)) {
                shHist[e] += __popc(match);
            }
        }
        __syncwarp();
    }
    int32_t *dst = blockHist + size_t(b) * experts;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        if (e < experts) dst[e] = shHist[e];
    }
#endif
}

__global__ __launch_bounds__(256, 1)
void ScanAwqMoeBlockHist64BuildKernel(
        int32_t *__restrict__ blockHist,
        int32_t *__restrict__ expertCounts,
        int32_t *__restrict__ expertStarts,
        int32_t *__restrict__ sortedTokenIds,
        int32_t *__restrict__ gateExpertIds,
        int32_t *__restrict__ downExpertIds,
        int32_t *__restrict__ numTokensPadded,
        int routes, int experts, int gateBlock, int downBlock) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage scratch;
    const int e = threadIdx.x;
    int count = 0;
    if (e < experts) {
        for (int b = 0; b < kFastRouteHistBlocks; ++b) {
            const int c = blockHist[b * experts + e];
            blockHist[b * experts + e] = count;
            count += c;
        }
    }
    const int padded = (e < experts) ? ((count + gateBlock - 1) / gateBlock * gateBlock) : 0;
    int start = 0, totalPadded = 0;
    Scan(scratch).ExclusiveSum(padded, start, totalPadded);
    if (e < experts) {
        expertCounts[e] = count;
        expertStarts[e] = start;
        for (int b = 0; b < kFastRouteHistBlocks; ++b) {
            blockHist[b * experts + e] += start;
        }
        for (int j = count; j < padded; ++j) sortedTokenIds[start + j] = routes;
        for (int j = 0; j < padded; j += gateBlock) gateExpertIds[(start + j) / gateBlock] = e;
        if (downExpertIds) {
            for (int j = 0; j < padded; j += downBlock) downExpertIds[(start + j) / downBlock] = e;
        }
    }
    if (e == 0) *numTokensPadded = totalPadded;
}

__global__ __launch_bounds__(32, 8)
void ScatterAwqMoeBlockStable64Kernel(
        const int32_t *__restrict__ indices,
        const int32_t *__restrict__ blockHist,
        int32_t *__restrict__ sortedTokenIds,
        int routes, int experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ int shCursor[256];
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    const int32_t *src = blockHist + size_t(b) * experts;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        if (e < experts) shCursor[e] = src[e];
    }
    __syncwarp();
    const unsigned int prefixMask = (1u << lane) - 1u;
    const int chunk = (routes + kFastRouteHistBlocks - 1) / kFastRouteHistBlocks;
    const int start = b * chunk;
    const int end = min(routes, start + chunk);
    for (int base = start; base < end; base += 32) {
        const int r = base + lane;
        const int e = (r < end) ? indices[r] : -1;
        const bool valid = ((unsigned int)e < (unsigned int)experts);
        const unsigned int activeMask = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            const unsigned int match = __match_any_sync(activeMask, e);
            const int rank = __popc(match & prefixMask);
            const int cnt = __popc(match);
            const int leader = __ffs(match) - 1;
            int outBase = 0;
            if (lane == leader) {
                outBase = shCursor[e];
                shCursor[e] = outBase + cnt;
            }
            outBase = __shfl_sync(match, outBase, leader);
            sortedTokenIds[outBase + rank] = r;
        }
        __syncwarp();
    }
#endif
}

static void LaunchAwqMoeRouteMetadata(
        const int32_t *indices, int32_t *expertCounts,
        int32_t *expertStarts,
        int32_t *sortedTokenIds, int32_t *gateExpertIds,
        int32_t *downExpertIds, int32_t *numTokensPadded,
        int routes, int experts, int gateBlock, int downBlock,
        cudaStream_t stream, int ownerRank = 0, int ownerCount = 1,
        int32_t *scratchBlockHist = nullptr) {
    if (scratchBlockHist != nullptr && ownerCount == 1 && ownerRank == 0 &&
        experts > 0 && experts <= 256 && routes >= 1024 &&
        FastllmCudaRuntimeArch() >= 70) {
        CountAwqMoeBlockHist64Kernel<<<kFastRouteHistBlocks, 32, 0, stream>>>(
            indices, scratchBlockHist, routes, experts);
        ScanAwqMoeBlockHist64BuildKernel<<<1, 256, 0, stream>>>(
            scratchBlockHist, expertCounts, expertStarts, sortedTokenIds,
            gateExpertIds, downExpertIds, numTokensPadded,
            routes, experts, gateBlock, downBlock);
        ScatterAwqMoeBlockStable64Kernel<<<kFastRouteHistBlocks, 32, 0, stream>>>(
            indices, scratchBlockHist, sortedTokenIds, routes, experts);
        return;
    }
    constexpr int threads = 256;
    ClearAwqMoeRouteCountsKernel<<<
        (experts + threads - 1) / threads, threads, 0, stream>>>(
        expertCounts, experts);
    CountAwqMoeRoutesKernel<<<
        (routes + threads - 1) / threads, threads, 0, stream>>>(
        indices, expertCounts, routes, experts, ownerRank, ownerCount);
    BuildAwqMoeRouteOffsetsKernel<<<1, threads, 0, stream>>>(
        expertCounts, expertStarts, sortedTokenIds, gateExpertIds,
        downExpertIds, numTokensPadded, routes, experts,
        gateBlock, downBlock);
    ScatterAwqMoeRoutesStableKernel<<<experts, threads, 0, stream>>>(
        indices, expertStarts, sortedTokenIds, routes, experts, ownerRank, ownerCount);
}

template <typename T, bool situ = false>
__global__ void SwigluRowsKernel(const T *__restrict__ gateUp,
                                 T *__restrict__ output,
                                 int rows, int intermediate, float limit = 0.0f,
                                 const float *routeScores = nullptr, float gateBeta = 0.f, float linearBeta = 0.f) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int count = rows * intermediate;
    if (id >= count) {
        return;
    }
    int row = id / intermediate;
    int col = id - row * intermediate;
    const T *input = gateUp + (size_t)row * intermediate * 2;
    float gate = ToFloat(input[col]);
    float up = ToFloat(input[intermediate + col]);
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fmaxf(-limit, fminf(up, limit));
    }
    float value = situ ? FastllmSiTUAndMul(gate, up, gateBeta, linearBeta) : (gate / (1.0f + expf(-gate))) * up;
    if (routeScores != nullptr) value *= routeScores[row];
    output[id] = FromFloat<T>(value);
}

__global__ void SwigluRowsHalfVec8Kernel(const uint4 *__restrict__ gateUp,
                                         uint4 *__restrict__ output,
                                         int rows, int vecsPerRow, float limit) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * vecsPerRow;
    if (idx >= total) return;
    const size_t row = idx / vecsPerRow;
    const size_t col = idx - row * vecsPerRow;
    const size_t inBase = row * size_t(vecsPerRow) * 2;
    const uint4 gv = gateUp[inBase + col];
    const uint4 uv = gateUp[inBase + vecsPerRow + col];
    const half2 *gh = reinterpret_cast<const half2 *>(&gv);
    const half2 *uh = reinterpret_cast<const half2 *>(&uv);
    uint4 ov;
    half2 *oh = reinterpret_cast<half2 *>(&ov);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        float2 gf = __half22float2(gh[a]);
        float2 uf = __half22float2(uh[a]);
        if (limit > 0.0f) {
            gf.x = fminf(gf.x, limit); gf.y = fminf(gf.y, limit);
            uf.x = fmaxf(-limit, fminf(uf.x, limit));
            uf.y = fmaxf(-limit, fminf(uf.y, limit));
        }
        oh[a] = __floats2half2_rn((gf.x / (1.0f + __expf(-gf.x))) * uf.x,
                                  (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
    }
    output[idx] = ov;
}

template <typename T>
__global__ void SwigluRowsEpKernel(const T *__restrict__ gateUp,
                                   T *__restrict__ output,
                                   const int32_t *__restrict__ indices,
                                   int ownerRank, int ownerCount,
                                   int rows, int intermediate, float limit = 0.0f) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int expert = indices[row];
    if (expert < 0 || (expert % ownerCount) != ownerRank) return;
    const T *input = gateUp + (size_t)row * intermediate * 2;
    T *out = output + (size_t)row * intermediate;
    if constexpr (std::is_same_v<T, half>) {
        if ((intermediate & 7) == 0) {
            const int vecs = intermediate >> 3;
            const uint4 *g4 = reinterpret_cast<const uint4 *>(input);
            const uint4 *u4 = reinterpret_cast<const uint4 *>(input + intermediate);
            uint4 *o4 = reinterpret_cast<uint4 *>(out);
            auto act2 = [&](uint32_t gw, uint32_t uw) -> uint32_t {
                half2 gh = *reinterpret_cast<const half2 *>(&gw);
                half2 uh = *reinterpret_cast<const half2 *>(&uw);
                float g0 = __low2float(gh), g1 = __high2float(gh);
                float u0 = __low2float(uh), u1 = __high2float(uh);
                if (limit > 0.0f) {
                    g0 = fminf(g0, limit); g1 = fminf(g1, limit);
                    u0 = fmaxf(-limit, fminf(u0, limit)); u1 = fmaxf(-limit, fminf(u1, limit));
                }
                half2 rh = __floats2half2_rn((g0 / (1.0f + expf(-g0))) * u0,
                                             (g1 / (1.0f + expf(-g1))) * u1);
                return *reinterpret_cast<const uint32_t *>(&rh);
            };
            for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
                const uint4 gv = g4[i], uv = u4[i];
                o4[i] = make_uint4(act2(gv.x, uv.x), act2(gv.y, uv.y),
                                   act2(gv.z, uv.z), act2(gv.w, uv.w));
            }
            return;
        }
    }
    for (int col = threadIdx.x; col < intermediate; col += blockDim.x) {
        float gate = ToFloat(input[col]);
        float up = ToFloat(input[intermediate + col]);
        if (limit > 0.0f) {
            gate = fminf(gate, limit);
            up = fmaxf(-limit, fminf(up, limit));
        }
        out[col] = FromFloat<T>((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, typename OutT = T, bool JOIN_SHARED = false>
__global__ void ReduceEpRowsKernel(const T *__restrict__ expertRows,
                                   const int32_t *__restrict__ globalIndices,
                                   OutT *__restrict__ output, int logicalRows,
                                   int topk,
                                   int ownerRank, int ownerCount, int hidden, const float *shared = nullptr) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = logicalRows * hidden;
    if (index >= total) {
        return;
    }
    int row = index / hidden;
    int col = index - row * hidden;
    float value = 0.0f;
    if (ownerRank >= 0 && ownerCount > 0) {
        for (int slot = 0; slot < topk; ++slot) {
            int route = row * topk + slot;
            int expert = globalIndices[route];
            if (expert >= 0 && expert % ownerCount == ownerRank) {
                value += ToFloat(
                    expertRows[(size_t)route * hidden + col]);
            }
        }
    }
    if constexpr (JOIN_SHARED) {
        // Match V41MoeJoinBFloat16Kernel: each local branch rounds before
        // addition, and the sum rounds again before the rank collective.
        value = ToFloat(FromFloat<T>(value)) +
                ToFloat(FromFloat<T>(shared[(size_t)row * hidden + col]));
    }
    output[(size_t)row * hidden + col] = FromFloat<OutT>(value);
}

// The TP prefill path owns every expert. Read one aligned vector from each
// active slot and keep the original slot order and FP32 accumulation.
template <typename T, int TopK>
__global__ void SumTpRowsVectorKernel(const T *__restrict__ rows, const int32_t *__restrict__ indices,
                                     T *__restrict__ output, int tokens, int hidden) {
    struct alignas(16) Pack { T values[8]; };
    const int packs = hidden / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * packs) return;
    const int token = i / packs;
    const auto *src = reinterpret_cast<const Pack *>(rows) + size_t(token) * TopK * packs + i % packs;
    float sum[8] = {};
    #pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        if (indices[token * TopK + slot] < 0) continue;
        const Pack value = src[slot * packs];
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum[k] += ToFloat(value.values[k]);
    }
    Pack result;
    #pragma unroll
    for (int k = 0; k < 8; ++k) result.values[k] = FromFloat<T>(sum[k]);
    reinterpret_cast<Pack *>(output)[i] = result;
}

template <typename T, bool ApplyScores = false>
__global__ void SumAwqMoeRowsKernel(const T *__restrict__ rows,
                                    T *__restrict__ output,
                                    int batch, int topk, int hidden, const float *scores = nullptr) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    int pairsPerRow = hidden / 2;
    int count = batch * pairsPerRow;
    if (pair >= count) {
        return;
    }
    int token = pair / pairsPerRow;
    int columnPair = pair - token * pairsPerRow;
    float2 sum = make_float2(0.0f, 0.0f);
    for (int slot = 0; slot < topk; ++slot) {
        size_t offset = ((size_t)token * topk + slot) * hidden + columnPair * 2;
        float2 converted = make_float2(ToFloat(rows[offset]), ToFloat(rows[offset + 1]));
        if constexpr (ApplyScores) {
            float score = scores[token * topk + slot];
            converted.x = __fmul_rn(converted.x, score);
            converted.y = __fmul_rn(converted.y, score);
        }
        sum.x += converted.x;
        sum.y += converted.y;
    }
    size_t offset = (size_t)token * hidden + columnPair * 2;
    output[offset] = FromFloat<T>(sum.x);
    output[offset + 1] = FromFloat<T>(sum.y);
}

__global__ void SumAwqMoeRowsHalfVec8Kernel(const uint4 *__restrict__ rows,
                                            uint4 *__restrict__ output,
                                            int batch, int topk, int vecsPerRow) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * vecsPerRow;
    if (idx >= total) return;
    const int token = idx / vecsPerRow;
    const int col = idx - token * vecsPerRow;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    const uint4 *src = rows + size_t(token) * topk * vecsPerRow + col;
    for (int slot = 0; slot < topk; ++slot) {
        const uint4 v = src[size_t(slot) * vecsPerRow];
        const half2 *h = reinterpret_cast<const half2 *>(&v);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
        s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    uint4 out;
    half2 *oh = reinterpret_cast<half2 *>(&out);
    oh[0] = __floats2half2_rn(s0, s1);
    oh[1] = __floats2half2_rn(s2, s3);
    oh[2] = __floats2half2_rn(s4, s5);
    oh[3] = __floats2half2_rn(s6, s7);
    output[idx] = out;
}

template<bool AddPeer = false>
__global__ void SumAwqMoeRowsHalfVec8GatedSharedKernel(
        const uint4 *__restrict__ rows,
        const uint4 *__restrict__ sharedRows,
        const half *__restrict__ sharedGate,
        uint4 *__restrict__ output,
        int batch, int topk, int vecsPerRow, const uint4 *peer = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * vecsPerRow;
    if (idx >= total) return;
    const int token = idx / vecsPerRow;
    const int col = idx - token * vecsPerRow;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    const uint4 *src = rows + size_t(token) * topk * vecsPerRow + col;
    for (int slot = 0; slot < topk; ++slot) {
        const uint4 v = src[size_t(slot) * vecsPerRow];
        const half2 *h = reinterpret_cast<const half2 *>(&v);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
        s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    const half gp = __hdiv(__float2half(1.0f), __hadd(__float2half(1.0f), hexp(-sharedGate[token])));
    const half2 gp2 = __half2half2(gp);
    const uint4 sv = sharedRows[idx];
    const half2 *sh = reinterpret_cast<const half2 *>(&sv);
    auto mulAddNoFma = [](half2 r, half2 s, half2 g) -> half2 {
        uint32_t rb = *reinterpret_cast<const uint32_t *>(&r);
        uint32_t sb = *reinterpret_cast<const uint32_t *>(&s);
        uint32_t gb = *reinterpret_cast<const uint32_t *>(&g);
        uint32_t p, o;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p) : "r"(sb), "r"(gb));
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(o) : "r"(rb), "r"(p));
        return *reinterpret_cast<const half2 *>(&o);
    };
    uint4 out;
    half2 *oh = reinterpret_cast<half2 *>(&out);
    oh[0] = mulAddNoFma(__floats2half2_rn(s0, s1), sh[0], gp2);
    oh[1] = mulAddNoFma(__floats2half2_rn(s2, s3), sh[1], gp2);
    oh[2] = mulAddNoFma(__floats2half2_rn(s4, s5), sh[2], gp2);
    oh[3] = mulAddNoFma(__floats2half2_rn(s6, s7), sh[3], gp2);
    if constexpr (AddPeer) {
        const uint4 other = peer[idx];
        const half2 *ph = reinterpret_cast<const half2 *>(&other);
#pragma unroll
        for (int i = 0; i < 4; ++i) oh[i] = __hadd2(oh[i], ph[i]);
    }
    output[idx] = out;
}

template <class T, bool SkipAbsent = false>
__global__ void SumAwqMoeRowsFloatKernel(const T *__restrict__ rows,
                                         float *__restrict__ output,
                                         int batch, int topk, int hidden, const int32_t *ids = nullptr) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int count = batch * hidden;
    if (column >= count) {
        return;
    }
    int token = column / hidden;
    int hiddenColumn = column - token * hidden;
    float sum = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        if constexpr (SkipAbsent) {
            if (ids[token * topk + slot] < 0) continue;
        }
        sum += ToFloat(rows[
            ((size_t)token * topk + slot) * hidden + hiddenColumn]);
    }
    output[column] = sum;
}

struct alignas(8) Nvfp4Row1Half4Out { half2 a, b; };

// Finish a local FP32 expert branch in slot order before adding its shared branch.
template <typename Output, typename Shared, bool PDL = false, bool EpFilter = false>
__global__ void SumMarlinRowsAddShared(const ushort4 *rows, const Shared *shared, const half *gate, Output *output,
                                      int topk, int vectors,
                                      const int32_t *epIndices = nullptr, int epOwnerRank = 0, int epOwnerCount = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    const size_t token = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (column >= vectors) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const size_t i = token * vectors + column;
    const size_t base = token * topk * vectors + column;
    float4 sum = {};
    for (int slot = 0; slot < topk; ++slot) {
        if constexpr (EpFilter) {
            const int e = epIndices[token * topk + slot];
            if (e < 0 || (e % epOwnerCount) != epOwnerRank) continue;
        }
        const ushort4 v = rows[base + size_t(slot) * vectors];
        sum.x += __half2float(__ushort_as_half(v.x));
        sum.y += __half2float(__ushort_as_half(v.y));
        sum.z += __half2float(__ushort_as_half(v.z));
        sum.w += __half2float(__ushort_as_half(v.w));
    }
    float4 v;
    if constexpr (std::is_same_v<Shared, float4>) {
        v = shared[i];
    } else {
        const float probability = 1.0 / (1.0 + expf(-__half2float(gate[token])));
        const ushort4 h = shared[i];
        // Preserve the FP32 rounding of the previously materialized shared branch.
        v = {__fmul_rn(__half2float(__ushort_as_half(h.x)), probability),
             __fmul_rn(__half2float(__ushort_as_half(h.y)), probability),
             __fmul_rn(__half2float(__ushort_as_half(h.z)), probability),
             __fmul_rn(__half2float(__ushort_as_half(h.w)), probability)};
    }
    sum = {sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w};
    if constexpr (std::is_same_v<Output, float4>) {
        output[i] = sum;
    } else if constexpr (std::is_same_v<Output, Nvfp4Row1Half4Out>) {
        output[i] = {__floats2half2_rn(sum.x, sum.y), __floats2half2_rn(sum.z, sum.w)};
    } else {
        output[i] = {__bfloat16_as_ushort(__float2bfloat16_rn(sum.x)), __bfloat16_as_ushort(__float2bfloat16_rn(sum.y)),
                     __bfloat16_as_ushort(__float2bfloat16_rn(sum.z)), __bfloat16_as_ushort(__float2bfloat16_rn(sum.w))};
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// General 1-row FP32-in x Marlin-NVFP4-weight MoE GEMV (Contiguous Warp-per-Stripe
// Split-K Gate/Up + fused SwiGLU/Down + FP32 partial reduction).
// Preserves full FP16/FP32 activation precision (no Q8_1 quantization) and exact
// NVFP4 E2M1 + UE4M3 block-16 weight dequantization, with SM90+ PDL overlap on
// routing and clean fallback to Marlin when disabled or unsupported.
__device__ __forceinline__ half2 Nvfp4Row1DecodePairH2(unsigned byteVal) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    unsigned h2;
    asm("{.reg .b8 p; cvt.u8.u32 p, %1; cvt.rn.f16x2.e2m1x2 %0, p;}" : "=r"(h2) : "r"(byteVal & 0xffu));
    return *reinterpret_cast<const half2 *>(&h2);
#else
    constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return __floats2half2_rn(lut[byteVal & 15u], lut[(byteVal >> 4) & 15u]);
#endif
}

__device__ __forceinline__ void Nvfp4Row1AccumStripe(
        uint4 v, uint2 sc, half2 x02, half2 x13, float acc[4][2]) {
    // Marlin S0E5M3 scale bytes are (FP16(normalizedScale * 128) >> 7), packed as
    // [pos0, pos1, pos2, pos3] in sc.x and [pos4, pos5, pos6, pos7] in sc.y.
    // Reconstruct half2 pairs (scaled by 128) in 2 ALU ops; fold 1/128 into outer scale.
    const uint32_t sRaw[4] = {
        (sc.x & 0x00ff00ffu) << 7,
        (sc.x >> 1) & 0x7f807f80u,
        (sc.y & 0x00ff00ffu) << 7,
        (sc.y >> 1) & 0x7f807f80u
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const unsigned word = reinterpret_cast<const unsigned *>(&v)[p];
        const half2 w0 = Nvfp4Row1DecodePairH2(word);
        const half2 w1 = Nvfp4Row1DecodePairH2(word >> 8);
        const half2 w2 = Nvfp4Row1DecodePairH2(word >> 16);
        const half2 w3 = Nvfp4Row1DecodePairH2(word >> 24);
        const half2 h0 = __hfma2(w0, x02, __hmul2(w2, x13));
        const half2 h1 = __hfma2(w1, x02, __hmul2(w3, x13));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 sf = __half22float2(*reinterpret_cast<const half2 *>(&sRaw[p]));
        acc[p][0] = fmaf(f0.x + f0.y, sf.x, acc[p][0]);
        acc[p][1] = fmaf(f1.x + f1.y, sf.y, acc[p][1]);
    }
}

__device__ __forceinline__ uint4 Nvfp4Row1LdU4(const uint4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 Nvfp4Row1LdU2(const uint2 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
        : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void Nvfp4Row1AccumStripes(
        const uint4 *wPtr, const uint2 *sPtr, const half *sx, int kgStart,
        int kgCount, int nStripes, int stripe, int lane, int c8, int r0, int r1,
        uint4 vCur, uint2 scCur, float acc[4][2]) {
    uint4 vNxt{};
    uint2 scNxt{};
    if (kgCount > 1) {
        const int s1 = (kgStart + 1) * nStripes + stripe;
        vNxt = Nvfp4Row1LdU4(wPtr + s1 * 32 + lane);
        scNxt = Nvfp4Row1LdU2(sPtr + s1 * 8 + c8);
    }
    for (int lg = 0; lg < kgCount; ++lg) {
        const int kBase = lg << 4;
        const half2 x02 = __halves2half2(sx[kBase + r0], sx[kBase + r0 + 8]);
        const half2 x13 = __halves2half2(sx[kBase + r1], sx[kBase + r1 + 8]);
        uint4 vPf{};
        uint2 scPf{};
        if (lg + 2 < kgCount) {
            const int sp = (kgStart + lg + 2) * nStripes + stripe;
            vPf = Nvfp4Row1LdU4(wPtr + sp * 32 + lane);
            scPf = Nvfp4Row1LdU2(sPtr + sp * 8 + c8);
        }
        Nvfp4Row1AccumStripe(vCur, scCur, x02, x13, acc);
        vCur = vNxt;
        scCur = scNxt;
        vNxt = vPf;
        scNxt = scPf;
    }
}

template <int WARPS, int SK, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void Nvfp4Row1GateUpContigKernel(
        const float * __restrict__ input,
        const uint32_t * __restrict__ weights,
        const uint8_t * __restrict__ scales,
        const int32_t * __restrict__ expertIds,
        float * __restrict__ partials,
        int n, int k, int topk) {
    extern __shared__ half sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = lane >> 2;
    const int rpair = lane & 3;
    const int r0 = rpair << 1;
    const int r1 = r0 + 1;
    const int stripe = blockIdx.x * WARPS + warp;
    const int slot = blockIdx.y;
    const int split = blockIdx.z;
    const int batchRow = (topk > 0) ? (slot / topk) : 0;
    const float *rowInput = input + size_t(batchRow) * k;

    const int kPerSplit = k / SK;
    const int kStart = split * kPerSplit;
    const int kgStart = kStart >> 4;
    const int kgCount = kPerSplit >> 4;

    for (int col = tid * 4; col < kPerSplit; col += WARPS * 32 * 4) {
        const float4 v = *reinterpret_cast<const float4 *>(rowInput + kStart + col);
        *reinterpret_cast<half2 *>(sx + col + 0) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<half2 *>(sx + col + 2) = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif

    const int expert = expertIds[slot];
    const auto *wPtr = reinterpret_cast<const uint4 *>(weights + size_t(expert) * n * k / 8);
    const auto *sPtr = reinterpret_cast<const uint2 *>(scales + size_t(expert) * n * k / 16);
    const int nStripes = n >> 6;

    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (kgCount > 0) {
        const int s0 = kgStart * nStripes + stripe;
        uint4 vCur = Nvfp4Row1LdU4(wPtr + s0 * 32 + lane);
        uint2 scCur = Nvfp4Row1LdU2(sPtr + s0 * 8 + c8);
        Nvfp4Row1AccumStripes(wPtr, sPtr, sx, kgStart, kgCount, nStripes, stripe,
                             lane, c8, r0, r1, vCur, scCur, acc);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        acc[p][0] += __shfl_xor_sync(0xffffffffu, acc[p][0], 1);
        acc[p][0] += __shfl_xor_sync(0xffffffffu, acc[p][0], 2);
        acc[p][1] += __shfl_xor_sync(0xffffffffu, acc[p][1], 1);
        acc[p][1] += __shfl_xor_sync(0xffffffffu, acc[p][1], 2);
    }
    if (rpair == 0) {
        float *out = partials + (size_t(slot) * SK + split) * n + stripe * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            out[p * 16 + c8] = acc[p][0];
            out[p * 16 + 8 + c8] = acc[p][1];
        }
    }
}

template <int WARPS, int GU_SK, int DN_SK, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void Nvfp4Row1DownContigFloatKernel(
        const float * __restrict__ guPartials,
        const float * __restrict__ guGlobalScales,
        const uint32_t * __restrict__ weights,
        const uint8_t * __restrict__ scales,
        const float * __restrict__ globalScales,
        const int32_t * __restrict__ expertIds,
        const float * __restrict__ scores,
        float * __restrict__ outPartials,
        int n, int k, float swigluLimit) {
    extern __shared__ half sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = lane >> 2;
    const int rpair = lane & 3;
    const int r0 = rpair << 1;
    const int r1 = r0 + 1;
    const int stripe = blockIdx.x * WARPS + warp;
    const int slot = blockIdx.y;
    const int split = blockIdx.z;

    const int kPerSplit = k / DN_SK;
    const int kStart = split * kPerSplit;
    const int kgStart = kStart >> 4;
    const int kgCount = kPerSplit >> 4;
    // expertIds and scores were written by Router prior to GateUp; safe to read before PDL wait.
    const int expert = expertIds[slot];
    // Fold both Marlin 1/128 (global) and 1/128 (shifted scale) into 1/16384.
    const float guOuter = guGlobalScales[expert] * (1.0f / 16384.0f);
    const auto *wPtr = reinterpret_cast<const uint4 *>(weights + size_t(expert) * n * k / 8);
    const auto *sPtr = reinterpret_cast<const uint2 *>(scales + size_t(expert) * n * k / 16);
    const int nStripes = n >> 6;

    uint4 v0{};
    uint2 sc0{};
    if constexpr (PDL) {
        if (kgCount > 0) {
            const int s0 = kgStart * nStripes + stripe;
            v0 = __ldg(wPtr + s0 * 32 + lane);
            sc0 = __ldg(sPtr + s0 * 8 + c8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll
            for (int pf = 1; pf <= 3; ++pf) {
                if (pf < kgCount) {
                    const int sp = (kgStart + pf) * nStripes + stripe;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(wPtr + sp * 32 + lane));
                    if (rpair == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(sPtr + sp * 8 + c8));
                }
            }
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    const float *base = guPartials + size_t(slot) * GU_SK * 2 * k;
    for (int col = tid; col < kPerSplit; col += WARPS * 32) {
        const int gCol = kStart + col;
        float gSum = 0.f, uSum = 0.f;
#pragma unroll
        for (int sp = 0; sp < GU_SK; ++sp) {
            gSum += base[size_t(sp) * 2 * k + gCol];
            uSum += base[size_t(sp) * 2 * k + k + gCol];
        }
        float a = __half2float(__float2half_rn(gSum * guOuter));
        float b = __half2float(__float2half_rn(uSum * guOuter));
        if (swigluLimit > 0.f) {
            a = fminf(a, swigluLimit);
            b = fminf(fmaxf(b, -swigluLimit), swigluLimit);
        }
        sx[col] = __float2half_rn(a / (1.0f + expf(-a)) * b);
    }
    __syncthreads();

    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (kgCount > 0) {
        uint4 vCur = PDL ? v0 : Nvfp4Row1LdU4(wPtr + (kgStart * nStripes + stripe) * 32 + lane);
        uint2 scCur = PDL ? sc0 : Nvfp4Row1LdU2(sPtr + (kgStart * nStripes + stripe) * 8 + c8);
        Nvfp4Row1AccumStripes(wPtr, sPtr, sx, kgStart, kgCount, nStripes, stripe,
                             lane, c8, r0, r1, vCur, scCur, acc);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        acc[p][0] += __shfl_xor_sync(0xffffffffu, acc[p][0], 1);
        acc[p][0] += __shfl_xor_sync(0xffffffffu, acc[p][0], 2);
        acc[p][1] += __shfl_xor_sync(0xffffffffu, acc[p][1], 1);
        acc[p][1] += __shfl_xor_sync(0xffffffffu, acc[p][1], 2);
    }
    if (rpair == 0) {
        const float outer = globalScales[expert] * (1.0f / 16384.0f) * scores[slot];
        float *out = outPartials + (size_t(slot) * DN_SK + split) * n + stripe * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            out[p * 16 + c8] = acc[p][0] * outer;
            out[p * 16 + 8 + c8] = acc[p][1] * outer;
        }
    }
}

template <typename Output, typename Shared>
__global__ __launch_bounds__(32)
void SumNvfp4Row1FloatAddSharedKernel(
        const float4 * __restrict__ rows, const Shared * __restrict__ shared,
        const half * __restrict__ gate, Output * __restrict__ output,
        int rowCount, int vectors) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vectors) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int b = blockIdx.y;
    const float4 *bRows = rows + size_t(b) * rowCount * vectors;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < rowCount; ++r) {
        const float4 v = bRows[size_t(r) * vectors + col];
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    if (shared) {
        const Shared *bShared = shared + size_t(b) * vectors;
        if constexpr (std::is_same_v<Shared, float4>) {
            const float4 s = bShared[col];
            sum.x += s.x; sum.y += s.y; sum.z += s.z; sum.w += s.w;
        } else {
            const float g = gate ? 1.0f / (1.0f + expf(-__half2float(gate[b]))) : 1.0f;
            const ushort4 s = bShared[col];
            sum.x += g * __half2float(__ushort_as_half(s.x));
            sum.y += g * __half2float(__ushort_as_half(s.y));
            sum.z += g * __half2float(__ushort_as_half(s.z));
            sum.w += g * __half2float(__ushort_as_half(s.w));
        }
    }
    Output *bOut = output + size_t(b) * vectors;
    if constexpr (std::is_same_v<Output, float4>) {
        bOut[col] = sum;
    } else if constexpr (std::is_same_v<Output, ushort4>) {
        bOut[col] = {__bfloat16_as_ushort(__float2bfloat16_rn(sum.x)),
                     __bfloat16_as_ushort(__float2bfloat16_rn(sum.y)),
                     __bfloat16_as_ushort(__float2bfloat16_rn(sum.z)),
                     __bfloat16_as_ushort(__float2bfloat16_rn(sum.w))};
    } else {
        const half2 h0 = __floats2half2_rn(sum.x, sum.y);
        const half2 h1 = __floats2half2_rn(sum.z, sum.w);
        bOut[col] = {h0, h1};
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

static void SumNvfp4FloatRows(const float4 *rows, const void *shared, const half *sharedGate,
        fastllm::Data &output, int batch, int rowsPerToken, int hidden, cudaStream_t stream) {
    const int vectors = hidden / 4;
    auto launch = [&](auto *dest, auto *addend) {
        // grid.y is limited to 65535 on CUDA. All offsets are in four-channel vectors.
        for (int first = 0; first < batch;) {
            const int count = std::min(batch - first, 65535);
            const size_t offset = size_t(first) * vectors;
            SumNvfp4Row1FloatAddSharedKernel<<<dim3((vectors + 31) / 32, count), 32, 0, stream>>>(
                rows + offset * rowsPerToken, addend ? addend + offset : nullptr,
                sharedGate ? sharedGate + first : nullptr, dest + offset, rowsPerToken, vectors);
            first += count;
        }
    };
    auto finish = [&](auto *dest) {
        if (sharedGate) launch(dest, static_cast<const ushort4 *>(shared));
        else launch(dest, static_cast<const float4 *>(shared));
    };
    if (output.dataType == fastllm::FLOAT16) finish(static_cast<Nvfp4Row1Half4Out *>(output.cudaData));
    else if (output.dataType == fastllm::BFLOAT16) finish(static_cast<ushort4 *>(output.cudaData));
    else finish(static_cast<float4 *>(output.cudaData));
}

__device__ __forceinline__ int AwqDecodeLoadZero(
        const uint8_t *__restrict__ zeros, size_t rowMajorIndex) {
    uint8_t packed = __ldg(zeros + (rowMajorIndex >> 1));
    return (rowMajorIndex & 1) ? (packed & 15) : (packed >> 4);
}

__device__ __forceinline__ size_t AwqMarlinWeightTileBase(
        int inputTile, int output, int outputColumns) {
    const int outputTile = output >> 6;
    const int outputInTile = output & 63;
    const int warp = outputInTile >> 4;
    const int tensorCoreColumn = outputInTile & 7;
    const int outputTiles = outputColumns >> 6;
    return ((size_t)inputTile * outputTiles + outputTile) * 128 +
           tensorCoreColumn * 16 + warp;
}

__device__ __forceinline__ half2 AwqDecodeZeroHalf2(int zero) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return __floats2half2_rn((float)zero, (float)zero);
#else
    const uint32_t scalar = (uint32_t)(0x6400 + zero);
    const uint32_t packed = scalar | (scalar << 16);
    return *reinterpret_cast<const half2 *>(&packed);
#endif
}

__device__ __forceinline__ void AwqMarlinAccumulatePackedPair(
        uint32_t packed, half2 inputLow, half2 inputHigh,
        half2 zero0, half2 zero1, half2 &sum0, half2 &sum1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    const half2 quant00 = __floats2half2_rn(
        (float)((packed >> 0) & 15), (float)((packed >> 16) & 15));
    const half2 quant01 = __floats2half2_rn(
        (float)((packed >> 4) & 15), (float)((packed >> 20) & 15));
    const half2 quant10 = __floats2half2_rn(
        (float)((packed >> 8) & 15), (float)((packed >> 24) & 15));
    const half2 quant11 = __floats2half2_rn(
        (float)((packed >> 12) & 15), (float)((packed >> 28) & 15));
    sum0 = __hfma2(inputLow, __hsub2(quant00, zero0), sum0);
    sum0 = __hfma2(inputHigh, __hsub2(quant01, zero0), sum0);
    sum1 = __hfma2(inputLow, __hsub2(quant10, zero1), sum1);
    sum1 = __hfma2(inputHigh, __hsub2(quant11, zero1), sum1);
#else
    half2 quant0[2];
    half2 quant1[2];
    marlin_kernel::dequant<
        half2, marlin_types::kU4.id(), true>(
            (int)packed, quant0);
    marlin_kernel::dequant<
        half2, marlin_types::kU4.id(), true>(
            (int)(packed >> 8), quant1);
    sum0 = __hfma2(inputLow, __hsub2(quant0[0], zero0), sum0);
    sum0 = __hfma2(inputHigh, __hsub2(quant0[1], zero0), sum0);
    sum1 = __hfma2(inputLow, __hsub2(quant1[0], zero1), sum1);
    sum1 = __hfma2(inputHigh, __hsub2(quant1[1], zero1), sum1);
#endif
}

__device__ __forceinline__ float AwqHorizontalHalf2(half2 value) {
    const float2 converted = __half22float2(value);
    return converted.x + converted.y;
}

__device__ __forceinline__ float AwqMarlinDot16(
        const half *__restrict__ input,
        const uint32_t *__restrict__ weight,
        int inputTile, int output, int outputColumns,
        float scale, int zero) {
    const int outputInTile = output & 63;
    const int nibbleBase = (outputInTile & 8) ? 2 : 0;
    const size_t tileBase =
        AwqMarlinWeightTileBase(inputTile, output, outputColumns);
    const half *inputBase = input + inputTile * 16;
    float sum = 0.0f;
#pragma unroll
    for (int rowPair = 0; rowPair < 4; ++rowPair) {
        uint32_t packed = __ldg(weight + tileBase + rowPair * 4);
        int low = rowPair * 2;
        int q0 = (packed >> ((nibbleBase + 0) * 4)) & 15;
        int q8 = (packed >> ((nibbleBase + 1) * 4)) & 15;
        int q1 = (packed >> ((nibbleBase + 4) * 4)) & 15;
        int q9 = (packed >> ((nibbleBase + 5) * 4)) & 15;
        sum += __half2float(inputBase[low]) * (q0 - zero) * scale;
        sum += __half2float(inputBase[low + 1]) * (q1 - zero) * scale;
        sum += __half2float(inputBase[low + 8]) * (q8 - zero) * scale;
        sum += __half2float(inputBase[low + 9]) * (q9 - zero) * scale;
    }
    return sum;
}

template <int WARPS_PER_BLOCK>
__global__ void AwqMarlinMoeDecodeGateupSwigluKernel(
        const half *__restrict__ input,
        const uint32_t *__restrict__ weights,
        const half *__restrict__ scales,
        const uint8_t *__restrict__ zeros,
        const int32_t *__restrict__ indices,
        half *__restrict__ middle,
        int topk, int experts, int hidden, int intermediate) {
    const int warpInBlock = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int task = blockIdx.x * WARPS_PER_BLOCK + warpInBlock;
    const int tasks = topk * intermediate;
    if (task >= tasks) {
        return;
    }
    const int route = task / intermediate;
    const int output = task - route * intermediate;
    const int expert = __ldg(indices + route);
    float gate = 0.0f;
    float up = 0.0f;
    if ((unsigned int)expert < (unsigned int)experts) {
        const int outputColumns = intermediate * 2;
        const size_t weightWords =
            (size_t)(hidden / 8) * outputColumns;
        const size_t scaleValues =
            (size_t)(hidden / 32) * outputColumns;
        const uint32_t *expertWeight =
            weights + (size_t)expert * weightWords;
        const half *expertScale =
            scales + (size_t)expert * scaleValues;
        const uint8_t *expertZero =
            zeros + (size_t)expert * (scaleValues / 2);
        for (int inputTile = lane; inputTile < hidden / 16;
             inputTile += 32) {
            int group = inputTile >> 1;
            int groups = hidden / 32;
            size_t gateMeta = (size_t)output * groups + group;
            size_t upMeta =
                (size_t)(intermediate + output) * groups + group;
            float gateScale = __half2float(__ldg(expertScale + gateMeta));
            float upScale = __half2float(__ldg(expertScale + upMeta));
            int gateZero = AwqDecodeLoadZero(expertZero, gateMeta);
            int upZero = AwqDecodeLoadZero(expertZero, upMeta);
            int gateNibbleBase = (output & 8) ? 2 : 0;
            int upOutput = intermediate + output;
            int upNibbleBase = (upOutput & 8) ? 2 : 0;
            size_t gateTileBase = AwqMarlinWeightTileBase(
                inputTile, output, outputColumns);
            size_t upTileBase = AwqMarlinWeightTileBase(
                inputTile, upOutput, outputColumns);
            union_half8 inputLow, inputHigh;
            const half *inputBase = input + inputTile * 16;
            inputLow.in =
                *reinterpret_cast<const uint4 *>(inputBase);
            inputHigh.in =
                *reinterpret_cast<const uint4 *>(inputBase + 8);
#pragma unroll
            for (int rowPair = 0; rowPair < 4; ++rowPair) {
                uint32_t gatePacked =
                    __ldg(expertWeight + gateTileBase + rowPair * 4);
                uint32_t upPacked =
                    __ldg(expertWeight + upTileBase + rowPair * 4);
                int low = rowPair * 2;
                float input0 = __half2float(inputLow.out[low]);
                float input1 = __half2float(inputLow.out[low + 1]);
                float input8 = __half2float(inputHigh.out[low]);
                float input9 = __half2float(inputHigh.out[low + 1]);
                int gateQ0 =
                    (gatePacked >> ((gateNibbleBase + 0) * 4)) & 15;
                int gateQ8 =
                    (gatePacked >> ((gateNibbleBase + 1) * 4)) & 15;
                int gateQ1 =
                    (gatePacked >> ((gateNibbleBase + 4) * 4)) & 15;
                int gateQ9 =
                    (gatePacked >> ((gateNibbleBase + 5) * 4)) & 15;
                int upQ0 =
                    (upPacked >> ((upNibbleBase + 0) * 4)) & 15;
                int upQ8 =
                    (upPacked >> ((upNibbleBase + 1) * 4)) & 15;
                int upQ1 =
                    (upPacked >> ((upNibbleBase + 4) * 4)) & 15;
                int upQ9 =
                    (upPacked >> ((upNibbleBase + 5) * 4)) & 15;
                gate += input0 * (gateQ0 - gateZero) * gateScale;
                gate += input1 * (gateQ1 - gateZero) * gateScale;
                gate += input8 * (gateQ8 - gateZero) * gateScale;
                gate += input9 * (gateQ9 - gateZero) * gateScale;
                up += input0 * (upQ0 - upZero) * upScale;
                up += input1 * (upQ1 - upZero) * upScale;
                up += input8 * (upQ8 - upZero) * upScale;
                up += input9 * (upQ9 - upZero) * upScale;
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(0xffffffff, gate, offset);
        up += __shfl_down_sync(0xffffffff, up, offset);
    }
    if (lane == 0) {
        float activated = gate / (1.0f + expf(-gate));
        middle[(size_t)route * intermediate + output] =
            __float2half_rn(activated * up);
    }
}

// Shape-specialized companion to the down kernel below.  Each block produces
// 16 gate/up outputs for one route.  Eight warps split the 64 quantization
// groups, and every packed load supplies the weights for outputs j and j+8.
__global__ void AwqMarlinMoeDecodeGateupH2048N256Top8Kernel(
        const half *__restrict__ input,
        const uint32_t *__restrict__ weights,
        const half *__restrict__ scales,
        const uint8_t *__restrict__ zeros,
        const int32_t *__restrict__ indices,
        half *__restrict__ middle,
        int experts) {
    __shared__ float warpValues[8][32];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = lane & 7;
    const int groupPartition =
        warp * 2 + (lane >> 4);
    const int halfTile = (lane >> 3) & 1;

    constexpr int hidden = 2048;
    constexpr int intermediate = 256;
    constexpr int outputColumns = intermediate * 2;
    constexpr int groups = hidden / 32;
    constexpr size_t weightWords =
        (size_t)(hidden / 8) * outputColumns;
    constexpr size_t scaleValues =
        (size_t)groups * outputColumns;

    const int route = blockIdx.x >> 4;
    const int outputTask = blockIdx.x & 15;
    const int outputTile = outputTask >> 2;
    const int columnPairGroup = outputTask & 3;
    const int tensorCoreColumn =
        columnPairGroup * 2 + (pair >> 2);
    const int marlinWarp = pair & 3;
    const int output0 =
        outputTile * 64 + marlinWarp * 16 + tensorCoreColumn;
    const int output1 = output0 + 8;
    const int upOutput0 = intermediate + output0;

    float gate0 = 0.0f;
    float gate1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
    const int expert = __ldg(indices + route);
    if ((unsigned int)expert < (unsigned int)experts) {
        const uint32_t *expertWeight =
            weights + (size_t)expert * weightWords;
        const half *expertScale =
            scales + (size_t)expert * scaleValues;
        const uint8_t *expertZero =
            zeros + (size_t)expert * (scaleValues / 2);
        const half2 *expertScale2 =
            reinterpret_cast<const half2 *>(expertScale);

#pragma unroll
        for (int group = groupPartition; group < groups; group += 16) {
            const int inputTile = group * 2 + halfTile;
            const size_t gatePairMeta =
                ((size_t)outputTask * groups + group) * 8 + pair;
            const size_t upPairMeta =
                ((size_t)(outputTask + 16) * groups + group) * 8 + pair;
            const float2 gateScale =
                __half22float2(__ldg(expertScale2 + gatePairMeta));
            const float2 upScale =
                __half22float2(__ldg(expertScale2 + upPairMeta));
            const uint8_t gateZero =
                __ldg(expertZero + gatePairMeta);
            const uint8_t upZero =
                __ldg(expertZero + upPairMeta);
            const int gateZero0 = gateZero >> 4;
            const int gateZero1 = gateZero & 15;
            const int upZero0 = upZero >> 4;
            const int upZero1 = upZero & 15;
            const half2 gateZeroHalf0 =
                AwqDecodeZeroHalf2(gateZero0);
            const half2 gateZeroHalf1 =
                AwqDecodeZeroHalf2(gateZero1);
            const half2 upZeroHalf0 =
                AwqDecodeZeroHalf2(upZero0);
            const half2 upZeroHalf1 =
                AwqDecodeZeroHalf2(upZero1);
            const size_t gateTileBase = AwqMarlinWeightTileBase(
                inputTile, output0, outputColumns);
            const size_t upTileBase = AwqMarlinWeightTileBase(
                inputTile, upOutput0, outputColumns);
            const half *inputBase = input + inputTile * 16;
            union_half8 inputLow, inputHigh;
            inputLow.in =
                *reinterpret_cast<const uint4 *>(inputBase);
            inputHigh.in =
                *reinterpret_cast<const uint4 *>(inputBase + 8);
            half2 gateTile0 = __float2half2_rn(0.0f);
            half2 gateTile1 = __float2half2_rn(0.0f);
            half2 upTile0 = __float2half2_rn(0.0f);
            half2 upTile1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int rowPair = 0; rowPair < 4; ++rowPair) {
                const uint32_t gatePacked =
                    __ldg(expertWeight + gateTileBase + rowPair * 4);
                const uint32_t upPacked =
                    __ldg(expertWeight + upTileBase + rowPair * 4);
                AwqMarlinAccumulatePackedPair(
                    gatePacked, inputLow.out2[rowPair],
                    inputHigh.out2[rowPair], gateZeroHalf0,
                    gateZeroHalf1, gateTile0, gateTile1);
                AwqMarlinAccumulatePackedPair(
                    upPacked, inputLow.out2[rowPair],
                    inputHigh.out2[rowPair], upZeroHalf0,
                    upZeroHalf1, upTile0, upTile1);
            }
            gate0 += AwqHorizontalHalf2(gateTile0) * gateScale.x;
            gate1 += AwqHorizontalHalf2(gateTile1) * gateScale.y;
            up0 += AwqHorizontalHalf2(upTile0) * upScale.x;
            up1 += AwqHorizontalHalf2(upTile1) * upScale.y;
        }
    }

    gate0 += __shfl_down_sync(0xffffffff, gate0, 16);
    gate1 += __shfl_down_sync(0xffffffff, gate1, 16);
    up0 += __shfl_down_sync(0xffffffff, up0, 16);
    up1 += __shfl_down_sync(0xffffffff, up1, 16);
    gate0 += __shfl_down_sync(0xffffffff, gate0, 8);
    gate1 += __shfl_down_sync(0xffffffff, gate1, 8);
    up0 += __shfl_down_sync(0xffffffff, up0, 8);
    up1 += __shfl_down_sync(0xffffffff, up1, 8);
    if (lane < 8) {
        warpValues[warp][pair * 4] = gate0;
        warpValues[warp][pair * 4 + 1] = gate1;
        warpValues[warp][pair * 4 + 2] = up0;
        warpValues[warp][pair * 4 + 3] = up1;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float totalGate0 = 0.0f;
        float totalGate1 = 0.0f;
        float totalUp0 = 0.0f;
        float totalUp1 = 0.0f;
#pragma unroll
        for (int warpIndex = 0; warpIndex < 8; ++warpIndex) {
            totalGate0 += warpValues[warpIndex][pair * 4];
            totalGate1 += warpValues[warpIndex][pair * 4 + 1];
            totalUp0 += warpValues[warpIndex][pair * 4 + 2];
            totalUp1 += warpValues[warpIndex][pair * 4 + 3];
        }
        const float activated0 =
            totalGate0 / (1.0f + expf(-totalGate0));
        const float activated1 =
            totalGate1 / (1.0f + expf(-totalGate1));
        half *routeOutput =
            middle + (size_t)route * intermediate;
        routeOutput[output0] =
            __float2half_rn(activated0 * totalUp0);
        routeOutput[output1] =
            __float2half_rn(activated1 * totalUp1);
    }
}

template <int ROUTES_PER_BLOCK, int LANES_PER_ROUTE>
__global__ void AwqMarlinMoeDecodeDownKernel(
        const half *__restrict__ middle,
        const uint32_t *__restrict__ weights,
        const half *__restrict__ scales,
        const uint8_t *__restrict__ zeros,
        const int32_t *__restrict__ indices,
        const float *__restrict__ scores,
        half *__restrict__ output,
        int topk, int experts, int hidden, int intermediate) {
    __shared__ float routeValues[ROUTES_PER_BLOCK];
    const int route = threadIdx.x / LANES_PER_ROUTE;
    const int lane = threadIdx.x & (LANES_PER_ROUTE - 1);
    const int outputColumn = blockIdx.x;
    float sum = 0.0f;
    if (route < topk) {
        const int expert = __ldg(indices + route);
        if ((unsigned int)expert < (unsigned int)experts) {
            const size_t weightWords =
                (size_t)(intermediate / 8) * hidden;
            const size_t scaleValues =
                (size_t)(intermediate / 32) * hidden;
            const uint32_t *expertWeight =
                weights + (size_t)expert * weightWords;
            const half *expertScale =
                scales + (size_t)expert * scaleValues;
            const uint8_t *expertZero =
                zeros + (size_t)expert * (scaleValues / 2);
            const half *routeInput =
                middle + (size_t)route * intermediate;
            for (int inputTile = lane; inputTile < intermediate / 16;
                 inputTile += LANES_PER_ROUTE) {
                int group = inputTile >> 1;
                size_t meta =
                    (size_t)outputColumn * (intermediate / 32) + group;
                float scale =
                    __half2float(__ldg(expertScale + meta));
                int zero = AwqDecodeLoadZero(expertZero, meta);
                sum += AwqMarlinDot16(
                    routeInput, expertWeight, inputTile, outputColumn,
                    hidden, scale, zero);
            }
        }
    }
#pragma unroll
    for (int offset = LANES_PER_ROUTE / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(
            0xffffffff, sum, offset, LANES_PER_ROUTE);
    }
    if (lane == 0) {
        routeValues[route] =
            route < topk ? sum * __ldg(scores + route) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int routeIndex = 0;
             routeIndex < ROUTES_PER_BLOCK; ++routeIndex) {
            total += routeValues[routeIndex];
        }
        output[outputColumn] = __float2half_rn(total);
    }
}

// Qwen3.5/3.6 TP=2 has H=2048, N=256 and topk=8.  In Marlin's packed
// layout, outputs separated by eight columns share every 32-bit weight word.
// The generic output-parallel kernel reads that word twice and its lanes walk
// input tiles 16 KiB apart.  This shape-specialized kernel assigns two warps
// to each route and computes 16 outputs together, so the eight useful lanes
// read adjacent Marlin columns and unpack both outputs from each word.
__global__ void AwqMarlinMoeDecodeDownH2048N256Top8Kernel(
        const half *__restrict__ middle,
        const uint32_t *__restrict__ weights,
        const half *__restrict__ scales,
        const uint8_t *__restrict__ zeros,
        const int32_t *__restrict__ indices,
        const float *__restrict__ scores,
        half *__restrict__ output,
        int topk, int experts) {
    __shared__ float routeWarpValues[8][2][16];

    const int route = threadIdx.x >> 6;
    const int warpInRoute = (threadIdx.x >> 5) & 1;
    const int lane = threadIdx.x & 31;
    const int pair = lane & 7;
    const int groupPartition =
        warpInRoute * 2 + (lane >> 4);
    const int halfTile = (lane >> 3) & 1;

    const int outputTile = blockIdx.x >> 2;
    const int columnPairGroup = blockIdx.x & 3;
    const int tensorCoreColumn =
        columnPairGroup * 2 + (pair >> 2);
    const int marlinWarp = pair & 3;
    const int output0 =
        outputTile * 64 + marlinWarp * 16 + tensorCoreColumn;
    const int output1 = output0 + 8;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const int expert =
        route < topk ? __ldg(indices + route) : -1;
    if ((unsigned int)expert < (unsigned int)experts) {
        constexpr int hidden = 2048;
        constexpr int intermediate = 256;
        constexpr int groups = intermediate / 32;
        constexpr size_t weightWords =
            (size_t)(intermediate / 8) * hidden;
        constexpr size_t scaleValues =
            (size_t)groups * hidden;
        const uint32_t *expertWeight =
            weights + (size_t)expert * weightWords;
        const half *expertScale =
            scales + (size_t)expert * scaleValues;
        const uint8_t *expertZero =
            zeros + (size_t)expert * (scaleValues / 2);
        const half2 *expertScale2 =
            reinterpret_cast<const half2 *>(expertScale);
        const half *routeInput =
            middle + (size_t)route * intermediate;

#pragma unroll
        for (int group = groupPartition; group < groups; group += 4) {
            const int inputTile = group * 2 + halfTile;
            const size_t pairMeta =
                ((size_t)blockIdx.x * groups + group) * 8 + pair;
            const float2 scale =
                __half22float2(__ldg(expertScale2 + pairMeta));
            const uint8_t zero = __ldg(expertZero + pairMeta);
            const int zero0 = zero >> 4;
            const int zero1 = zero & 15;
            const half2 zeroHalf0 = AwqDecodeZeroHalf2(zero0);
            const half2 zeroHalf1 = AwqDecodeZeroHalf2(zero1);
            const size_t tileBase = AwqMarlinWeightTileBase(
                inputTile, output0, hidden);
            const half *inputBase = routeInput + inputTile * 16;
            union_half8 inputLow, inputHigh;
            inputLow.in =
                *reinterpret_cast<const uint4 *>(inputBase);
            inputHigh.in =
                *reinterpret_cast<const uint4 *>(inputBase + 8);
            half2 tile0 = __float2half2_rn(0.0f);
            half2 tile1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int rowPair = 0; rowPair < 4; ++rowPair) {
                const uint32_t packed =
                    __ldg(expertWeight + tileBase + rowPair * 4);
                AwqMarlinAccumulatePackedPair(
                    packed, inputLow.out2[rowPair],
                    inputHigh.out2[rowPair], zeroHalf0, zeroHalf1,
                    tile0, tile1);
            }
            sum0 += AwqHorizontalHalf2(tile0) * scale.x;
            sum1 += AwqHorizontalHalf2(tile1) * scale.y;
        }
    }

    // Lanes p, p+8, p+16 and p+24 own the two half-tiles from half of
    // the quantization groups for the same output pair.
    sum0 += __shfl_down_sync(0xffffffff, sum0, 16);
    sum1 += __shfl_down_sync(0xffffffff, sum1, 16);
    sum0 += __shfl_down_sync(0xffffffff, sum0, 8);
    sum1 += __shfl_down_sync(0xffffffff, sum1, 8);
    if (lane < 8) {
        routeWarpValues[route][warpInRoute][pair * 2] = sum0;
        routeWarpValues[route][warpInRoute][pair * 2 + 1] = sum1;
    }
    __syncthreads();

    if (warpInRoute == 0 && lane < 8) {
        const float score =
            route < topk ? __ldg(scores + route) : 0.0f;
        routeWarpValues[route][0][pair * 2] =
            (routeWarpValues[route][0][pair * 2] +
             routeWarpValues[route][1][pair * 2]) * score;
        routeWarpValues[route][0][pair * 2 + 1] =
            (routeWarpValues[route][0][pair * 2 + 1] +
             routeWarpValues[route][1][pair * 2 + 1]) * score;
    }
    __syncthreads();

    if (route == 0 && warpInRoute == 0 && lane < 8) {
        float total0 = 0.0f;
        float total1 = 0.0f;
#pragma unroll
        for (int routeIndex = 0; routeIndex < 8; ++routeIndex) {
            total0 += routeWarpValues[routeIndex][0][pair * 2];
            total1 += routeWarpValues[routeIndex][0][pair * 2 + 1];
        }
        output[output0] = __float2half_rn(total0);
        output[output1] = __float2half_rn(total1);
    }
}

struct MarlinLayerCache {
    static constexpr int kSmallBatchRows = 8;
    static constexpr int kV41BatchRows = 256;
    int batchRows = kSmallBatchRows;

    bool ready = false;
    std::atomic<bool> retired {false};
    int device = -1;
    int computeMajor = 0;
    bool foldMxfp4Bias = false;
    bool fixedVerify = false;
    bool fusedVerify = false;
    int experts = 0;
    int hidden = 0;
    int intermediate = 0;
    int topk = 0;
    int sms = 0;

    uint8_t *gateWeight = nullptr;
    uint8_t *downWeight = nullptr;
    uint8_t *gateScale = nullptr;
    uint8_t *downScale = nullptr;

    int32_t *sortedTokenIds = nullptr;
    int32_t *expertIds = nullptr;
    int32_t *expertCounts = nullptr;
    int32_t *expertStarts = nullptr;
    int32_t *numTokensPadded = nullptr;
    int *workspace = nullptr;
    float *temporaryOutput = nullptr;
    void *gateOutput = nullptr;
    void *downOutput = nullptr;

    fastllm::Data quantizedInput;
    // Decode graphs must not borrow the resizable prefill quantization buffer.
    // Power-of-two buckets keep addresses stable without caching every length.
    std::map<int, fastllm::Data> decodeQuantizedInputs;

    std::mutex buildMutex;

    ~MarlinLayerCache();
};

static std::mutex &LayerCacheRegistryMutex() {
    static std::mutex *mutex = new std::mutex();
    return *mutex;
}

static std::map<const fastllm::Data *, std::shared_ptr<MarlinLayerCache>> &
LayerCacheRegistry() {
    // Data destruction explicitly retires entries. Keep the registry object
    // itself alive so static teardown never calls CUDA after runtime shutdown.
    static auto *registry =
        new std::map<const fastllm::Data *, std::shared_ptr<MarlinLayerCache>>();
    return *registry;
}

static thread_local std::map<const fastllm::Data *,
                             std::weak_ptr<MarlinLayerCache>> layerCacheFront;

static void *AllocateDirect(size_t bytes) {
    return bytes == 0 ? nullptr : FastllmCudaDirectMalloc(bytes);
}

static void ReleaseDirect(void *pointer) {
    if (pointer != nullptr) {
        FastllmCudaDirectFree(pointer);
    }
}

static void ReleaseCacheStorage(MarlinLayerCache &cache) {
    int originalDevice = -1;
    bool restoreDevice = false;
    if (cache.device >= 0 && cudaGetDevice(&originalDevice) == cudaSuccess &&
        originalDevice != cache.device) {
        restoreDevice = cudaSetDevice(cache.device) == cudaSuccess;
    }
    ReleaseDirect(cache.gateWeight);
    ReleaseDirect(cache.downWeight);
    ReleaseDirect(cache.gateScale);
    ReleaseDirect(cache.downScale);
    ReleaseDirect(cache.sortedTokenIds);
    ReleaseDirect(cache.expertIds);
    ReleaseDirect(cache.expertCounts);
    ReleaseDirect(cache.expertStarts);
    ReleaseDirect(cache.numTokensPadded);
    ReleaseDirect(cache.workspace);
    ReleaseDirect(cache.temporaryOutput);
    ReleaseDirect(cache.gateOutput);
    ReleaseDirect(cache.downOutput);
    cache.gateWeight = nullptr;
    cache.downWeight = nullptr;
    cache.gateScale = nullptr;
    cache.downScale = nullptr;
    cache.sortedTokenIds = nullptr;
    cache.expertIds = nullptr;
    cache.expertCounts = nullptr;
    cache.expertStarts = nullptr;
    cache.numTokensPadded = nullptr;
    cache.workspace = nullptr;
    cache.temporaryOutput = nullptr;
    cache.gateOutput = nullptr;
    cache.downOutput = nullptr;
    cache.ready = false;
    if (restoreDevice) {
        cudaSetDevice(originalDevice);
    }
}

MarlinLayerCache::~MarlinLayerCache() {
    ReleaseCacheStorage(*this);
}

static bool ValidateWeight(const fastllm::Data *weight, int rows, int columns, bool requireDirect = true) {
    if (weight == nullptr || weight->dataType != fastllm::DataType::NVFP4 ||
        weight->dims.size() != 2 || weight->dims[0] != rows ||
        weight->dims[1] != columns || weight->blockK != 1 ||
        weight->blockM != 32 || !weight->scales.empty() ||
        weight->cudaData == nullptr || (requireDirect && !weight->directMemory)) {
        return false;
    }
    size_t weightBytes = (size_t)rows * columns / 2;
    size_t scaleBytes = (size_t)rows * (columns / 32);
    return weight->expansionBytes >= weightBytes + scaleBytes;
}

// TP can still execute the compact kernels if the rank workspace does not fit.
static void *TryAllocateMarlinStorage(size_t bytes) {
    void *p = nullptr;
    if (FastllmCudaTryDirectMalloc(&p, bytes) == FASTLLM_CUDA_TRY_MALLOC_ERROR)
        throw std::runtime_error("CUDA error preparing the MXFP4 Marlin workspace.");
    return p;
}

static bool AllocateMarlinMoeScratch(MarlinLayerCache &cache, size_t packScratchBytes = 0) {
    const auto allocate = packScratchBytes ? TryAllocateMarlinStorage : AllocateDirect;
    const int experts = cache.experts, topk = cache.topk, sms = cache.sms;
    const int hidden = cache.hidden, intermediate = cache.intermediate;
    constexpr size_t scalarBytes = sizeof(uint16_t);
    const int routeCapacity = topk * cache.batchRows;
    // In the worst case every route belongs to a different expert and needs
    // its own eight-row Marlin block.
    const int paddedRouteCapacity = routeCapacity * 8;

    cache.sortedTokenIds = (int32_t *)allocate(
        (size_t)paddedRouteCapacity * sizeof(int32_t));
    cache.expertIds = (int32_t *)allocate(
        (size_t)routeCapacity * sizeof(int32_t));
    cache.expertCounts = (int32_t *)allocate((size_t)experts * sizeof(int32_t));
    cache.expertStarts = (int32_t *)allocate((size_t)experts * sizeof(int32_t));
    cache.numTokensPadded = (int32_t *)allocate(sizeof(int32_t));
    cache.workspace = (int *)allocate(((size_t)sms * 4 + (cache.fusedVerify ? fastllm_marlin_verify::kExtraLocks : 0)) * sizeof(int));
    size_t temporaryFloats = (size_t)sms * 4 * 8 * 256 * 2;
    cache.temporaryOutput = (float *)allocate(std::max(temporaryFloats * sizeof(float), packScratchBytes));
    cache.gateOutput = allocate(
        (size_t)routeCapacity * intermediate * 2 * scalarBytes);
    cache.downOutput = allocate(
        (size_t)routeCapacity * hidden * scalarBytes);
    return cache.sortedTokenIds && cache.expertIds && cache.expertCounts && cache.expertStarts &&
           cache.numTokensPadded && cache.workspace && cache.temporaryOutput && cache.gateOutput && cache.downOutput;
}

static bool BuildLayerCache(fastllm::Data **weights, int weightsBatch,
                            int topk, MarlinLayerCache &cache) {
    if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1) != 0 ||
        topk <= 0 || topk > 16 || weights[2] == nullptr || weights[3] == nullptr ||
        weights[2]->dims.size() != 2 || weights[3]->dims.size() != 2) {
        return false;
    }

    int experts = weightsBatch / 2 - 1;
    int intermediate = weights[3]->dims[1];
    int hidden = weights[3]->dims[0];
    if (experts <= 0 || hidden <= 0 || intermediate <= 0 ||
        hidden % 128 != 0 || intermediate % 128 != 0 ||
        weights[2]->dims[0] != intermediate * 2 ||
        weights[2]->dims[1] != hidden) {
        return false;
    }
    for (int expert = 0; expert < experts; ++expert) {
        int slot = 2 + expert * 2;
        if (!ValidateWeight(weights[slot], intermediate * 2, hidden) ||
            !ValidateWeight(weights[slot + 1], hidden, intermediate)) {
            static thread_local bool warned = false;
            if (!warned) {
                std::fprintf(stderr,
                             "[FastLLM] Marlin MoE requires direct compact "
                             "MXFP4 expert allocations with block [1,32]; falling back.\n");
                std::fflush(stderr);
                warned = true;
            }
            return false;
        }
    }

    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return false;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess || sms <= 0 || !PrepareMarlinMoeKernels(device)) {
        return false;
    }

    size_t gateWeightBytes = (size_t)intermediate * 2 * hidden / 2;
    size_t downWeightBytes = (size_t)hidden * intermediate / 2;
    size_t gateScaleBytes = (size_t)intermediate * 2 * (hidden / 32);
    size_t downScaleBytes = (size_t)hidden * (intermediate / 32);
    cache.device = device;
    cudaDeviceGetAttribute(&cache.computeMajor, cudaDevAttrComputeCapabilityMajor, device);
    cache.experts = experts;
    cache.hidden = hidden;
    cache.intermediate = intermediate;
    cache.topk = topk;
    cache.sms = sms;
    int minor = 0;
    cache.foldMxfp4Bias = cache.computeMajor == 9 && sms == 78 &&
        hidden == 5120 && intermediate == 2304 &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        minor == 0 && PrepareMarlinMoeFoldedBiasKernel();

    cache.gateWeight = (uint8_t *)AllocateDirect(gateWeightBytes * experts);
    cache.downWeight = (uint8_t *)AllocateDirect(downWeightBytes * experts);
    cache.gateScale = (uint8_t *)AllocateDirect(gateScaleBytes * experts);
    cache.downScale = (uint8_t *)AllocateDirect(downScaleBytes * experts);
    if (!cache.gateWeight || !cache.downWeight || !cache.gateScale || !cache.downScale ||
        !AllocateMarlinMoeScratch(cache)) {
        ReleaseCacheStorage(cache);
        return false;
    }

    size_t transposeBytes = std::max(gateWeightBytes, downWeightBytes);
    uint32_t *transposed = (uint32_t *)AllocateDirect(transposeBytes + sizeof(int));
    if (transposed == nullptr) {
        ReleaseCacheStorage(cache);
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;
    bool success = true;
    cudaError_t state = cudaMemsetAsync(cache.workspace, 0,
                                        (size_t)sms * 4 * sizeof(int), stream);
    success = state == cudaSuccess;
    int unsafeBias = 0;
    int *unsafeBiasDevice = cache.foldMxfp4Bias ?
        reinterpret_cast<int *>(reinterpret_cast<uint8_t *>(transposed) + transposeBytes) : nullptr;
    if (success && unsafeBiasDevice)
        success = cudaMemsetAsync(unsafeBiasDevice, 0, sizeof(int), stream) == cudaSuccess;
    constexpr int threads = 256;
    for (int expert = 0; expert < experts && success; ++expert) {
        int slot = 2 + expert * 2;
        fastllm::Data *gate = weights[slot];
        fastllm::Data *down = weights[slot + 1];

        int gatePackedK = hidden / 8;
        int gateWords = intermediate * 2 * gatePackedK;
        TransposePackedMarlinWordsKernel<<<(gateWords + threads - 1) / threads, threads,
                                   0, stream>>>(
            (const uint32_t *)gate->cudaData, transposed,
            intermediate * 2, gatePackedK);
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      transposed,
                      (uint32_t *)(cache.gateWeight + gateWeightBytes * expert),
                      hidden, intermediate * 2, (void *)stream);
        if (!success) {
            break;
        }
        int gateScaleCount = (int)gateScaleBytes;
        PermuteMarlinE8M0ScalesKernel<<<(gateScaleCount + threads - 1) / threads,
                                   threads, 0, stream>>>(
            (const uint8_t *)gate->cudaData + gateWeightBytes,
            cache.gateScale + gateScaleBytes * expert,
            intermediate * 2, hidden / 32, unsafeBiasDevice);

        int downPackedK = intermediate / 8;
        int downWords = hidden * downPackedK;
        TransposePackedMarlinWordsKernel<<<(downWords + threads - 1) / threads, threads,
                                   0, stream>>>(
            (const uint32_t *)down->cudaData, transposed, hidden, downPackedK);
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      transposed,
                      (uint32_t *)(cache.downWeight + downWeightBytes * expert),
                      intermediate, hidden, (void *)stream);
        if (!success) {
            break;
        }
        int downScaleCount = (int)downScaleBytes;
        PermuteMarlinE8M0ScalesKernel<<<(downScaleCount + threads - 1) / threads,
                                   threads, 0, stream>>>(
            (const uint8_t *)down->cudaData + downWeightBytes,
            cache.downScale + downScaleBytes * expert,
            hidden, intermediate / 32, unsafeBiasDevice);
        success = cudaGetLastError() == cudaSuccess;
    }
    if (success && unsafeBiasDevice)
        success = cudaMemcpyAsync(&unsafeBias, unsafeBiasDevice, sizeof(int),
                                  cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    if (success) {
        success = cudaStreamSynchronize(stream) == cudaSuccess;
    }
    cache.foldMxfp4Bias = cache.foldMxfp4Bias && unsafeBias == 0;
    ReleaseDirect(transposed);
    if (!success) {
        ReleaseCacheStorage(cache);
        return false;
    }

    // The consolidated Marlin buffers now own the only required copy.  Source
    // expert allocations were forced to directMemory before upload, so these
    // frees return memory to CUDA instead of leaving holes in a weight slab.
    for (int expert = 0; expert < experts; ++expert) {
        int slot = 2 + expert * 2;
        for (int offset = 0; offset < 2; ++offset) {
            fastllm::Data *weight = weights[slot + offset];
            void *old = weight->cudaData;
            weight->cudaData = nullptr;
            weight->cudaDataBorrowed = false;
            FastllmCudaDirectFree(old);
        }
    }

    cache.ready = true;
    std::fprintf(stderr,
                 "[FastLLM] repacked %d local MXFP4 experts for Marlin "
                 "on GPU %d (H=%d, N=%d).\n",
                 experts, device, hidden, intermediate);
    std::fflush(stderr);
    return true;
}

static std::shared_ptr<MarlinLayerCache> GetOrBuildLayerCache(
        fastllm::Data **weights, int weightsBatch, int topk, int batchRows) {
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr) {
        return {};
    }
    const fastllm::Data *key = weights[2];
    auto local = layerCacheFront.find(key);
    if (local != layerCacheFront.end()) {
        std::shared_ptr<MarlinLayerCache> cached = local->second.lock();
        if (cached != nullptr &&
            !cached->retired.load(std::memory_order_acquire) &&
            cached->ready && cached->topk == topk) {
            return cached;
        }
        layerCacheFront.erase(local);
    }

    std::shared_ptr<MarlinLayerCache> cache;
    {
        std::lock_guard<std::mutex> lock(LayerCacheRegistryMutex());
        auto &registry = LayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            cache = std::make_shared<MarlinLayerCache>();
            registry.emplace(key, cache);
        } else {
            cache = it->second;
        }
    }

    bool failed = false;
    {
        std::lock_guard<std::mutex> lock(cache->buildMutex);
        if (cache->retired.load(std::memory_order_acquire)) {
            failed = true;
        } else if (!cache->ready) {
            cache->batchRows = batchRows;
            failed = !BuildLayerCache(weights, weightsBatch, topk, *cache);
            if (failed) {
                // Prevent another waiter from retrying this same cache between
                // build failure and registry removal.
                cache->retired.store(true, std::memory_order_release);
            }
        }
        if (!failed && cache->retired.load(std::memory_order_acquire)) {
            failed = true;
        } else if (!failed && cache->topk != topk) {
            return {};
        }
    }
    if (failed) {
        std::lock_guard<std::mutex> lock(LayerCacheRegistryMutex());
        auto &registry = LayerCacheRegistry();
        auto it = registry.find(key);
        if (it != registry.end() && it->second == cache) {
            registry.erase(it);
        }
        return {};
    }
    layerCacheFront[key] = cache;
    return cache;
}

static void ReleaseLayerCache(const fastllm::Data *key) {
    if (key == nullptr) {
        return;
    }
    std::shared_ptr<MarlinLayerCache> retired;
    {
        std::lock_guard<std::mutex> lock(LayerCacheRegistryMutex());
        auto &registry = LayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            return;
        }
        it->second->retired.store(true, std::memory_order_release);
        retired = std::move(it->second);
        registry.erase(it);
    }
    // Destruction happens outside the registry lock. An in-flight invocation
    // retains its own shared_ptr until it has enqueued its final kernel.
}

__global__ void AwqInt4GroupToMarlinQWeightKernel(
        const uint8_t *__restrict__ weight,
        uint32_t *__restrict__ qweight, int inputColumns, int outputColumns) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int packsPerRow = inputColumns / 8;
    int count = packsPerRow * outputColumns;
    if (index >= count) {
        return;
    }

    int pack = index / outputColumns;
    int output = index - pack * outputColumns;
    int inputBase = pack * 8;
    const uint8_t *row =
        weight + (size_t)output * inputColumns / 2;
    uint32_t value = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t packed = row[(inputBase + i) >> 1];
        uint32_t quantized =
            ((inputBase + i) & 1) ? (packed & 15) : (packed >> 4);
        value |= quantized << (i * 4);
    }
    qweight[index] = value;
}

static void AppendAwqMarlinScalesAndZeros(
        const fastllm::Data &weight, std::vector<half> &scales,
        std::vector<uint32_t> &zeros, int outputColumns) {
    const int groups = weight.group;
    const size_t values = (size_t)groups * outputColumns;
    const size_t scaleBase = scales.size();
    scales.resize(scaleBase + values);
    std::vector<float> scaleGroupOutput(values);
    std::vector<uint8_t> zeroGroupOutput(values);

    for (int group = 0; group < groups; ++group) {
        for (int output = 0; output < outputColumns; ++output) {
            size_t destination = (size_t)group * outputColumns + output;
            size_t source = (size_t)output * groups + group;
            scaleGroupOutput[destination] = weight.scales[source];
            int zero = (int)weight.zeros[source];
            zeroGroupOutput[destination] =
                (uint8_t)std::max(0, std::min(15, zero));
        }
    }

    static constexpr int scalePermutation[64] = {
        0, 8, 16, 24, 32, 40, 48, 56,
        1, 9, 17, 25, 33, 41, 49, 57,
        2, 10, 18, 26, 34, 42, 50, 58,
        3, 11, 19, 27, 35, 43, 51, 59,
        4, 12, 20, 28, 36, 44, 52, 60,
        5, 13, 21, 29, 37, 45, 53, 61,
        6, 14, 22, 30, 38, 46, 54, 62,
        7, 15, 23, 31, 39, 47, 55, 63
    };
    std::vector<uint8_t> permutedZeros(values);
    for (size_t base = 0; base < values; base += 64) {
        for (int i = 0; i < 64; ++i) {
            int source = scalePermutation[i];
            scales[scaleBase + base + i] =
                (half)scaleGroupOutput[base + source];
            permutedZeros[base + i] = zeroGroupOutput[base + source];
        }
    }

    static constexpr int zeroInterleave[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    zeros.reserve(zeros.size() + values / 8);
    for (size_t base = 0; base < values; base += 8) {
        uint32_t packed = 0;
        for (int i = 0; i < 8; ++i) {
            packed |= (uint32_t)permutedZeros[
                base + zeroInterleave[i]] << (i * 4);
        }
        zeros.push_back(packed);
    }
}

static void AppendAwqDecodeScalesAndZeros(
        const fastllm::Data &weight, std::vector<half> &scales,
        std::vector<uint8_t> &zeros) {
    const size_t values = weight.scales.size();
    const size_t scaleBase = scales.size();
    const size_t zeroBase = zeros.size();
    scales.resize(scaleBase + values);
    zeros.resize(zeroBase + (values + 1) / 2, 0);
    for (size_t index = 0; index < values; ++index) {
        scales[scaleBase + index] = (half)weight.scales[index];
        int zero = (int)weight.zeros[index];
        zero = std::max(0, std::min(15, zero));
        uint8_t &packed = zeros[zeroBase + (index >> 1)];
        if (index & 1) {
            packed |= (uint8_t)zero;
        } else {
            packed |= (uint8_t)(zero << 4);
        }
    }
}

// Keep the same byte count as the row-major decode metadata, but order it by
// the 16-output tasks used by the shape-specialized GEMV kernels.  One half2
// and one byte then describe the two outputs sharing a Marlin weight word.
static void AppendAwqPairedDecodeScalesAndZeros(
        const fastllm::Data &weight, std::vector<half> &scales,
        std::vector<uint8_t> &zeros) {
    const int outputs = weight.dims[0];
    const int groups = weight.group;
    const int tasks = outputs / 16;
    const size_t values = weight.scales.size();
    scales.reserve(scales.size() + values);
    zeros.reserve(zeros.size() + values / 2);
    for (int task = 0; task < tasks; ++task) {
        const int outputTile = task >> 2;
        const int columnPairGroup = task & 3;
        for (int group = 0; group < groups; ++group) {
            for (int pair = 0; pair < 8; ++pair) {
                const int tensorCoreColumn =
                    columnPairGroup * 2 + (pair >> 2);
                const int marlinWarp = pair & 3;
                const int output0 =
                    outputTile * 64 + marlinWarp * 16 +
                    tensorCoreColumn;
                const int output1 = output0 + 8;
                const size_t meta0 =
                    (size_t)output0 * groups + group;
                const size_t meta1 =
                    (size_t)output1 * groups + group;
                scales.push_back((half)weight.scales[meta0]);
                scales.push_back((half)weight.scales[meta1]);
                int zero0 = std::max(
                    0, std::min(15, (int)weight.zeros[meta0]));
                int zero1 = std::max(
                    0, std::min(15, (int)weight.zeros[meta1]));
                zeros.push_back(
                    (uint8_t)((zero0 << 4) | zero1));
            }
        }
    }
}

struct AwqMarlinRouteBuffers {
    int32_t *sortedTokenIds = nullptr;
    int32_t *gateExpertIds = nullptr;
    int32_t *downExpertIds = nullptr;
    int32_t *numTokensPadded = nullptr;
};

struct AwqMarlinRouteStorage : AwqMarlinRouteBuffers {
    size_t routeCapacity = 0;
    int gateBlock = 0;
    int downBlock = 0;
    std::atomic<bool> capturedInGraph{false};
};

struct AwqMarlinLayerCache {
    bool ready = false;
    bool failed = false;
    std::atomic<bool> retired {false};
    int device = -1;
    int experts = 0;
    int hidden = 0;
    int intermediate = 0;
    int sms = 0;
    int sourceDirectWeights = 0;
    size_t sourceWeightBytes = 0;

    uint32_t *gateWeight = nullptr;
    uint32_t *downWeight = nullptr;
    half *gateScale = nullptr;
    half *downScale = nullptr;
    uint32_t *gateZero = nullptr;
    uint32_t *downZero = nullptr;
    half *gateDecodeScale = nullptr;
    half *downDecodeScale = nullptr;
    uint8_t *gateDecodeZero = nullptr;
    uint8_t *downDecodeZero = nullptr;

    int32_t *expertCounts = nullptr;
    int32_t *expertStarts = nullptr;
    AwqMarlinRouteStorage smallRoutes;
    AwqMarlinRouteStorage largeRoutes;
    std::vector<AwqMarlinRouteBuffers> retiredRoutes;

    int *workspace = nullptr;
    float *temporaryOutput = nullptr;
    std::mutex buildMutex;
    std::mutex runtimeMutex;

    ~AwqMarlinLayerCache();
};

static bool AwqCompactFallbackUnavailable(
        fastllm::Data **weights, int weightsBatch) {
    if (weights == nullptr || weightsBatch < 4) {
        return false;
    }
    for (int slot = 2; slot < weightsBatch; ++slot) {
        const fastllm::Data *weight = weights[slot];
        if (weight != nullptr &&
            weight->dataType == fastllm::DataType::INT4_GROUP &&
            weight->cudaData == nullptr) {
            return true;
        }
    }
    return false;
}

[[noreturn]] static void FailAwqMarlinAfterRepack(
        const char *stage, const AwqMarlinLayerCache *cache = nullptr) {
    cudaError_t state = cudaPeekAtLastError();
    std::string message =
        "AWQ grouped-Marlin " + std::string(stage) +
        " failed after the compact expert weights were released; "
        "the legacy INT4_GROUP fallback is unavailable";
    if (cache != nullptr) {
        message += " (cuda:" + std::to_string(cache->device) +
                   ", H=" + std::to_string(cache->hidden) +
                   ", N=" + std::to_string(cache->intermediate) + ")";
    }
    if (state != cudaSuccess) {
        message += ": ";
        message += cudaGetErrorString(state);
    }
    message += ".";
    std::fprintf(stderr, "[FastLLM] %s\n", message.c_str());
    std::fflush(stderr);
    FastllmCudaSetThreadError();
    throw std::runtime_error(message);
}

static std::mutex &AwqLayerCacheRegistryMutex() {
    static auto *mutex = new std::mutex();
    return *mutex;
}

static std::map<const fastllm::Data *, std::shared_ptr<AwqMarlinLayerCache>> &
AwqLayerCacheRegistry() {
    static auto *registry = new std::map<
        const fastllm::Data *, std::shared_ptr<AwqMarlinLayerCache>>();
    return *registry;
}

static thread_local std::map<
    const fastllm::Data *, std::weak_ptr<AwqMarlinLayerCache>>
    awqLayerCacheFront;

static void ReleaseAwqRouteBuffers(AwqMarlinRouteBuffers &buffers) {
    ReleaseDirect(buffers.sortedTokenIds);
    ReleaseDirect(buffers.gateExpertIds);
    ReleaseDirect(buffers.downExpertIds);
    ReleaseDirect(buffers.numTokensPadded);
    buffers.sortedTokenIds = nullptr;
    buffers.gateExpertIds = nullptr;
    buffers.downExpertIds = nullptr;
    buffers.numTokensPadded = nullptr;
}

static void ReleaseAwqRouteStorage(AwqMarlinRouteStorage &storage) {
    ReleaseAwqRouteBuffers(storage);
    storage.routeCapacity = 0;
    storage.gateBlock = 0;
    storage.downBlock = 0;
    storage.capturedInGraph.store(false, std::memory_order_release);
}

static bool ReplaceAwqRouteStorage(
        AwqMarlinRouteStorage &storage,
        std::vector<AwqMarlinRouteBuffers> &retiredRoutes,
        int experts, size_t routeCapacity, bool smallBatch,
        int gateBlock, int downBlock, bool padPerSmallRoute) {
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        return false;
    }
    size_t paddedCapacity =
        routeCapacity + (size_t)experts * (gateBlock - 1);
    if (smallBatch && padPerSmallRoute) {
        // Deterministic small-batch metadata can assign one padded block per
        // route. Reserve for every route admitted by this reusable storage,
        // even when there are few experts or top-k is larger than in Naive.
        paddedCapacity = std::max(paddedCapacity, routeCapacity * gateBlock);
    }
    size_t gateBlocks = (paddedCapacity + gateBlock - 1) / gateBlock;
    size_t downBlocks = (paddedCapacity + downBlock - 1) / downBlock;
    AwqMarlinRouteBuffers next;
    next.sortedTokenIds = (int32_t *)AllocateDirect(
        paddedCapacity * sizeof(int32_t));
    next.gateExpertIds = (int32_t *)AllocateDirect(
        gateBlocks * sizeof(int32_t));
    next.downExpertIds = (int32_t *)AllocateDirect(
        downBlocks * sizeof(int32_t));
    next.numTokensPadded =
        (int32_t *)AllocateDirect(sizeof(int32_t));
    if (next.sortedTokenIds == nullptr ||
        next.gateExpertIds == nullptr ||
        next.downExpertIds == nullptr ||
        next.numTokensPadded == nullptr) {
        ReleaseAwqRouteBuffers(next);
        return false;
    }
    if (storage.sortedTokenIds != nullptr ||
        storage.gateExpertIds != nullptr ||
        storage.downExpertIds != nullptr ||
        storage.numTokensPadded != nullptr) {
        if (smallBatch || storage.capturedInGraph.load(std::memory_order_acquire)) {
            // Keep pointers baked into live CUDA graphs valid until cache teardown.
            retiredRoutes.push_back(static_cast<const AwqMarlinRouteBuffers &>(storage));
        } else {
            ReleaseAwqRouteBuffers(storage);
        }
    }
    static_cast<AwqMarlinRouteBuffers &>(storage) = next;
    storage.routeCapacity = routeCapacity;
    storage.gateBlock = gateBlock;
    storage.downBlock = downBlock;
    storage.capturedInGraph.store(false, std::memory_order_release);
    return true;
}

static void MarkRouteStorageIfCapturing(
        AwqMarlinRouteStorage &storage, std::mutex &runtimeMutex,
        cudaStream_t stream) {
    if (storage.capturedInGraph.load(std::memory_order_acquire)) {
        return;
    }
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &captureStatus) == cudaSuccess &&
        captureStatus != cudaStreamCaptureStatusNone) {
        std::lock_guard<std::mutex> lock(runtimeMutex);
        storage.capturedInGraph.store(true, std::memory_order_release);
    }
}

static void ReleaseAwqCacheStorage(AwqMarlinLayerCache &cache) {
    int originalDevice = -1;
    bool restoreDevice = false;
    if (cache.device >= 0 && cudaGetDevice(&originalDevice) == cudaSuccess &&
        originalDevice != cache.device) {
        restoreDevice = cudaSetDevice(cache.device) == cudaSuccess;
    }
    ReleaseDirect(cache.gateWeight);
    ReleaseDirect(cache.downWeight);
    ReleaseDirect(cache.gateScale);
    ReleaseDirect(cache.downScale);
    ReleaseDirect(cache.gateZero);
    ReleaseDirect(cache.downZero);
    ReleaseDirect(cache.gateDecodeScale);
    ReleaseDirect(cache.downDecodeScale);
    ReleaseDirect(cache.gateDecodeZero);
    ReleaseDirect(cache.downDecodeZero);
    ReleaseDirect(cache.expertCounts);
    ReleaseDirect(cache.expertStarts);
    ReleaseAwqRouteStorage(cache.smallRoutes);
    ReleaseAwqRouteStorage(cache.largeRoutes);
    for (auto &retired : cache.retiredRoutes) {
        ReleaseAwqRouteBuffers(retired);
    }
    cache.retiredRoutes.clear();
    ReleaseDirect(cache.workspace);
    ReleaseDirect(cache.temporaryOutput);
    cache.gateWeight = nullptr;
    cache.downWeight = nullptr;
    cache.gateScale = nullptr;
    cache.downScale = nullptr;
    cache.gateZero = nullptr;
    cache.downZero = nullptr;
    cache.gateDecodeScale = nullptr;
    cache.downDecodeScale = nullptr;
    cache.gateDecodeZero = nullptr;
    cache.downDecodeZero = nullptr;
    cache.expertCounts = nullptr;
    cache.expertStarts = nullptr;
    cache.workspace = nullptr;
    cache.temporaryOutput = nullptr;
    cache.ready = false;
    if (restoreDevice) {
        cudaSetDevice(originalDevice);
    }
}

AwqMarlinLayerCache::~AwqMarlinLayerCache() {
    ReleaseAwqCacheStorage(*this);
}

static bool ValidateAwqWeight(const fastllm::Data *weight,
                              int outputColumns, int inputColumns) {
    return weight != nullptr &&
           weight->dataType == fastllm::DataType::INT4_GROUP &&
           weight->dims.size() == 2 &&
           weight->dims[0] == outputColumns &&
           weight->dims[1] == inputColumns &&
           weight->groupCnt == 32 &&
           weight->group == inputColumns / 32 &&
           weight->scales.size() ==
               (size_t)outputColumns * weight->group &&
           weight->zeros.size() ==
               (size_t)outputColumns * weight->group &&
           weight->cudaData != nullptr &&
           !weight->cudaDataBorrowed;
}

static void ReleaseAwqOriginalWeight(fastllm::Data &weight) {
    // Legacy INT4_GROUP setup intentionally aliases its FP16 scale/min slots
    // to extraCudaData[0/1]. Repacking may happen after that fallback metadata
    // has been initialized, so release unique allocations rather than vector
    // entries; otherwise the aliases reach cudaFree twice.
    std::set<void *> released;
    auto releaseExtra = [&](void *&pointer) {
        if (pointer != nullptr && released.insert(pointer).second) {
            FastllmCudaFree(pointer);
        }
        pointer = nullptr;
    };
    for (void *&pointer : weight.extraCudaData) {
        releaseExtra(pointer);
    }
    for (void *&pointer : weight.extraCudaHalfData) {
        releaseExtra(pointer);
    }
    if (weight.cudaData != nullptr) {
        if (weight.directMemory) {
            FastllmCudaDirectFree(weight.cudaData);
        } else {
            FastllmCudaFree(weight.cudaData);
        }
        weight.cudaData = nullptr;
        weight.cudaDataBorrowed = false;
    }
}

static bool BuildAwqLayerCache(fastllm::Data **weights, int weightsBatch,
                               AwqMarlinLayerCache &cache) {
    if (weights == nullptr || weightsBatch < 4 ||
        (weightsBatch & 1) != 0 || weights[0] != nullptr ||
        weights[1] != nullptr || weights[2] == nullptr ||
        weights[3] == nullptr || weights[2]->dims.size() != 2 ||
        weights[3]->dims.size() != 2) {
        return false;
    }

    const int experts = weightsBatch / 2 - 1;
    const int gateRows = weights[2]->dims[0];
    const int hidden = weights[2]->dims[1];
    const int intermediate = gateRows / 2;
    if (experts <= 0 || gateRows <= 0 || hidden <= 0 ||
        (gateRows & 1) != 0 || gateRows % 256 != 0 ||
        hidden % 128 != 0 || intermediate % 64 != 0 ||
        weights[3]->dims[0] != hidden ||
        weights[3]->dims[1] != intermediate) {
        return false;
    }
    for (int expert = 0; expert < experts; ++expert) {
        int slot = 2 + expert * 2;
        if (!ValidateAwqWeight(weights[slot], gateRows, hidden) ||
            !ValidateAwqWeight(weights[slot + 1], hidden, intermediate)) {
            return false;
        }
    }

    int device = 0;
    int sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess ||
        sms <= 0 || !PrepareAwqMarlinMoeKernels(device)) {
        return false;
    }

    const size_t gateWeightBytes =
        (size_t)gateRows * hidden / 2;
    const size_t downWeightBytes =
        (size_t)hidden * intermediate / 2;
    const size_t gateScaleValues =
        (size_t)gateRows * (hidden / 32);
    const size_t downScaleValues =
        (size_t)hidden * (intermediate / 32);
    const size_t gateZeroWords = gateScaleValues / 8;
    const size_t downZeroWords = downScaleValues / 8;
    const size_t temporaryFloats =
        (size_t)sms * 4 * 8 * 256 * 2;
    const size_t persistentBytes =
        (gateWeightBytes + downWeightBytes) * experts +
        (gateScaleValues + downScaleValues) * experts * sizeof(half) +
        (gateZeroWords + downZeroWords) * experts * sizeof(uint32_t) +
        (gateScaleValues + downScaleValues) * experts * sizeof(half) +
        (gateScaleValues + downScaleValues) * experts / 2 +
        temporaryFloats * sizeof(float) +
        (size_t)sms * 4 * sizeof(int) +
        (size_t)experts * 3 * sizeof(int32_t);
    size_t freeMemory = 0;
    size_t totalMemory = 0;
    constexpr size_t reserveBytes = (size_t)1024 << 20;
    if (cudaMemGetInfo(&freeMemory, &totalMemory) != cudaSuccess ||
        freeMemory < persistentBytes + reserveBytes) {
        static std::atomic<unsigned long long> warnedDevices {0};
        unsigned long long bit =
            device < 64 ? (1ull << device) : 0;
        if (bit == 0 ||
            (warnedDevices.fetch_or(bit, std::memory_order_relaxed) & bit) ==
                0) {
            std::fprintf(
                stderr,
                "[FastLLM] AWQ grouped-Marlin prefill needs %.1f MiB for "
                "this layer but only %.1f MiB is free on GPU %d; "
                "keeping the fallback path.\n",
                persistentBytes / 1048576.0, freeMemory / 1048576.0,
                device);
            std::fflush(stderr);
        }
        return false;
    }

    cache.device = device;
    cache.experts = experts;
    cache.hidden = hidden;
    cache.intermediate = intermediate;
    cache.sms = sms;
    cache.gateWeight = (uint32_t *)AllocateDirect(
        gateWeightBytes * experts);
    cache.downWeight = (uint32_t *)AllocateDirect(
        downWeightBytes * experts);
    cache.gateScale = (half *)AllocateDirect(
        gateScaleValues * experts * sizeof(half));
    cache.downScale = (half *)AllocateDirect(
        downScaleValues * experts * sizeof(half));
    cache.gateZero = (uint32_t *)AllocateDirect(
        gateZeroWords * experts * sizeof(uint32_t));
    cache.downZero = (uint32_t *)AllocateDirect(
        downZeroWords * experts * sizeof(uint32_t));
    cache.gateDecodeScale = (half *)AllocateDirect(
        gateScaleValues * experts * sizeof(half));
    cache.downDecodeScale = (half *)AllocateDirect(
        downScaleValues * experts * sizeof(half));
    cache.gateDecodeZero = (uint8_t *)AllocateDirect(
        gateScaleValues * experts / 2);
    cache.downDecodeZero = (uint8_t *)AllocateDirect(
        downScaleValues * experts / 2);
    cache.expertCounts = (int32_t *)AllocateDirect(
        (size_t)experts * sizeof(int32_t));
    cache.expertStarts = (int32_t *)AllocateDirect(
        (size_t)experts * sizeof(int32_t));
    cache.workspace = (int *)AllocateDirect(
        (size_t)sms * 4 * sizeof(int));
    cache.temporaryOutput = (float *)AllocateDirect(
        temporaryFloats * sizeof(float));
    if (cache.gateWeight == nullptr || cache.downWeight == nullptr ||
        cache.gateScale == nullptr || cache.downScale == nullptr ||
        cache.gateZero == nullptr || cache.downZero == nullptr ||
        cache.gateDecodeScale == nullptr ||
        cache.downDecodeScale == nullptr ||
        cache.gateDecodeZero == nullptr ||
        cache.downDecodeZero == nullptr ||
        cache.expertCounts == nullptr || cache.expertStarts == nullptr ||
        cache.workspace == nullptr ||
        cache.temporaryOutput == nullptr) {
        ReleaseAwqCacheStorage(cache);
        return false;
    }

    const size_t gateQWeightCount =
        (size_t)(hidden / 8) * gateRows;
    const size_t downQWeightCount =
        (size_t)(intermediate / 8) * hidden;
    const size_t temporaryQWeightCount =
        std::max(gateQWeightCount, downQWeightCount);
    uint32_t *standardQWeight = (uint32_t *)AllocateDirect(
        temporaryQWeightCount * sizeof(uint32_t));
    if (standardQWeight == nullptr) {
        ReleaseAwqCacheStorage(cache);
        return false;
    }

    std::vector<half> gateScales;
    std::vector<half> downScales;
    std::vector<uint32_t> gateZeros;
    std::vector<uint32_t> downZeros;
    std::vector<half> gateDecodeScales;
    std::vector<half> downDecodeScales;
    std::vector<uint8_t> gateDecodeZeros;
    std::vector<uint8_t> downDecodeZeros;
    gateScales.reserve(gateScaleValues * experts);
    downScales.reserve(downScaleValues * experts);
    gateZeros.reserve(gateZeroWords * experts);
    downZeros.reserve(downZeroWords * experts);
    gateDecodeScales.reserve(gateScaleValues * experts);
    downDecodeScales.reserve(downScaleValues * experts);
    gateDecodeZeros.reserve(gateScaleValues * experts / 2);
    downDecodeZeros.reserve(downScaleValues * experts / 2);

    cudaStream_t stream = cudaStreamPerThread;
    constexpr int threads = 256;
    bool success =
        cudaMemsetAsync(cache.workspace, 0,
                        (size_t)sms * 4 * sizeof(int), stream) ==
        cudaSuccess;
    for (int expert = 0; expert < experts && success; ++expert) {
        fastllm::Data &gate = *weights[2 + expert * 2];
        fastllm::Data &down = *weights[3 + expert * 2];

        AwqInt4GroupToMarlinQWeightKernel<<<
            (gateQWeightCount + threads - 1) / threads, threads, 0,
            stream>>>((const uint8_t *)gate.cudaData, standardQWeight,
                       hidden, gateRows);
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      standardQWeight,
                      cache.gateWeight + gateQWeightCount * expert,
                      hidden, gateRows, (void *)stream);
        if (!success) {
            break;
        }
        AppendAwqMarlinScalesAndZeros(
            gate, gateScales, gateZeros, gateRows);
        if (hidden == 2048 && intermediate == 256) {
            AppendAwqPairedDecodeScalesAndZeros(
                gate, gateDecodeScales, gateDecodeZeros);
        } else {
            AppendAwqDecodeScalesAndZeros(
                gate, gateDecodeScales, gateDecodeZeros);
        }

        AwqInt4GroupToMarlinQWeightKernel<<<
            (downQWeightCount + threads - 1) / threads, threads, 0,
            stream>>>((const uint8_t *)down.cudaData, standardQWeight,
                       intermediate, hidden);
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      standardQWeight,
                      cache.downWeight + downQWeightCount * expert,
                      intermediate, hidden, (void *)stream);
        if (!success) {
            break;
        }
        AppendAwqMarlinScalesAndZeros(
            down, downScales, downZeros, hidden);
        if (hidden == 2048 && intermediate == 256) {
            AppendAwqPairedDecodeScalesAndZeros(
                down, downDecodeScales, downDecodeZeros);
        } else {
            AppendAwqDecodeScalesAndZeros(
                down, downDecodeScales, downDecodeZeros);
        }
    }

    if (success) {
        success =
            gateScales.size() == gateScaleValues * experts &&
            downScales.size() == downScaleValues * experts &&
            gateZeros.size() == gateZeroWords * experts &&
            downZeros.size() == downZeroWords * experts &&
            gateDecodeScales.size() == gateScaleValues * experts &&
            downDecodeScales.size() == downScaleValues * experts &&
            gateDecodeZeros.size() == gateScaleValues * experts / 2 &&
            downDecodeZeros.size() == downScaleValues * experts / 2;
    }
    if (success) {
        success =
            cudaMemcpyAsync(cache.gateScale, gateScales.data(),
                            gateScales.size() * sizeof(half),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(cache.downScale, downScales.data(),
                            downScales.size() * sizeof(half),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(cache.gateZero, gateZeros.data(),
                            gateZeros.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(cache.downZero, downZeros.data(),
                            downZeros.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(
                cache.gateDecodeScale, gateDecodeScales.data(),
                gateDecodeScales.size() * sizeof(half),
                cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(
                cache.downDecodeScale, downDecodeScales.data(),
                downDecodeScales.size() * sizeof(half),
                cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(
                cache.gateDecodeZero, gateDecodeZeros.data(),
                gateDecodeZeros.size() * sizeof(uint8_t),
                cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(
                cache.downDecodeZero, downDecodeZeros.data(),
                downDecodeZeros.size() * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    if (success) {
        success = cudaStreamSynchronize(stream) == cudaSuccess;
    }
    ReleaseDirect(standardQWeight);
    if (!success) {
        ReleaseAwqCacheStorage(cache);
        return false;
    }

    // The grouped Marlin layout is now the canonical expert representation
    // for both prefill and decode. Drop compact AWQ weights and their old
    // pointer/quant-metadata caches so resident GPU memory stays single-copy.
    for (int expert = 0; expert < experts; ++expert) {
        fastllm::Data *gate = weights[2 + expert * 2];
        fastllm::Data *down = weights[3 + expert * 2];
        cache.sourceDirectWeights += gate->directMemory ? 1 : 0;
        cache.sourceDirectWeights += down->directMemory ? 1 : 0;
        cache.sourceWeightBytes += gate->GetBytes() + down->GetBytes();
        ReleaseAwqOriginalWeight(*weights[2 + expert * 2]);
        ReleaseAwqOriginalWeight(*weights[3 + expert * 2]);
    }

    cache.ready = true;
    static std::atomic<unsigned long long> announcedDevices {0};
    unsigned long long bit = device < 64 ? (1ull << device) : 0;
    if (bit == 0 ||
        (announcedDevices.fetch_or(bit, std::memory_order_relaxed) & bit) ==
            0) {
        std::fprintf(
            stderr,
            "[FastLLM] replaced compact AWQ-MoE weights with grouped Marlin "
            "on GPU %d (%d experts, H=%d, N=%d; prefill and decode; "
            "released %.1f MiB, direct %d/%d).\n",
            device, experts, hidden, intermediate,
            cache.sourceWeightBytes / 1048576.0,
            cache.sourceDirectWeights, experts * 2);
        std::fflush(stderr);
    }
    return true;
}

static AwqMarlinRouteStorage *EnsureAwqRuntimeCapacity(
        AwqMarlinLayerCache &cache, size_t routes, bool smallBatch,
        int gateBlock, int downBlock) {
    AwqMarlinRouteStorage &storage =
        smallBatch ? cache.smallRoutes : cache.largeRoutes;
    if (routes <= storage.routeCapacity &&
        storage.gateBlock == gateBlock &&
        storage.downBlock == downBlock) {
        return &storage;
    }
    std::lock_guard<std::mutex> lock(cache.runtimeMutex);
    if (routes <= storage.routeCapacity &&
        storage.gateBlock == gateBlock &&
        storage.downBlock == downBlock) {
        return &storage;
    }
    // Keep the graph-captured decode/small-batch metadata stable even if a
    // later request uses a larger prefill buffer.
    size_t routeCapacity = smallBatch ? std::max<size_t>(routes, 64 * 8) : routes;
    if (!ReplaceAwqRouteStorage(storage, cache.retiredRoutes, cache.experts,
                                routeCapacity, smallBatch, gateBlock, downBlock, false)) {
        return nullptr;
    }
    return &storage;
}

static std::shared_ptr<AwqMarlinLayerCache> GetOrBuildAwqLayerCache(
        fastllm::Data **weights, int weightsBatch) {
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr) {
        return {};
    }
    const fastllm::Data *key = weights[2];
    auto local = awqLayerCacheFront.find(key);
    if (local != awqLayerCacheFront.end()) {
        std::shared_ptr<AwqMarlinLayerCache> cached = local->second.lock();
        if (cached != nullptr &&
            !cached->retired.load(std::memory_order_acquire) &&
            cached->ready && !cached->failed) {
            return cached;
        }
        awqLayerCacheFront.erase(local);
    }

    std::shared_ptr<AwqMarlinLayerCache> cache;
    {
        std::lock_guard<std::mutex> lock(AwqLayerCacheRegistryMutex());
        auto &registry = AwqLayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            cache = std::make_shared<AwqMarlinLayerCache>();
            registry.emplace(key, cache);
        } else {
            cache = it->second;
        }
    }
    {
        std::lock_guard<std::mutex> lock(cache->buildMutex);
        if (cache->retired.load(std::memory_order_acquire) ||
            cache->failed) {
            return {};
        }
        if (!cache->ready &&
            !BuildAwqLayerCache(weights, weightsBatch, *cache)) {
            cache->failed = true;
            return {};
        }
    }
    awqLayerCacheFront[key] = cache;
    return cache;
}

static void ReleaseAwqLayerCache(const fastllm::Data *key) {
    if (key == nullptr) {
        return;
    }
    std::shared_ptr<AwqMarlinLayerCache> retired;
    {
        std::lock_guard<std::mutex> lock(AwqLayerCacheRegistryMutex());
        auto &registry = AwqLayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            return;
        }
        it->second->retired.store(true, std::memory_order_release);
        retired = std::move(it->second);
        registry.erase(it);
    }
}

static bool RunAwqMarlinMoe(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.dims.size() != 2 || input.dims[0] != batch ||
        input.cudaData == nullptr || indices == nullptr || scores == nullptr ||
        batch <= 0 || topk <= 0 || topk > 8) {
        if (AwqCompactFallbackUnavailable(weights, weightsBatch)) {
            FailAwqMarlinAfterRepack("received an incompatible invocation");
        }
        return false;
    }
    std::shared_ptr<AwqMarlinLayerCache> cache =
        GetOrBuildAwqLayerCache(weights, weightsBatch);
    if (cache == nullptr || !cache->ready) {
        if (AwqCompactFallbackUnavailable(weights, weightsBatch)) {
            FailAwqMarlinAfterRepack("could not recover its canonical cache");
        }
        return false;
    }
    if (input.dims[1] != cache->hidden) {
        FailAwqMarlinAfterRepack("received an incompatible hidden size",
                                 cache.get());
    }

    if (batch == 1) {
        activation.dataType = fastllm::DataType::FLOAT16;
        activation.dataDevice = fastllm::DataDevice::CUDA;
        activation.dataDeviceIds = input.dataDeviceIds;
        activation.Resize({topk, cache->intermediate});
        activation.Allocate(false);
        output.dataType = fastllm::DataType::FLOAT16;
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
        output.Resize(input.dims);
        output.Allocate(false);
        if (activation.cudaData == nullptr || output.cudaData == nullptr) {
            FailAwqMarlinAfterRepack("decode buffer allocation",
                                     cache.get());
        }

        if (cache->hidden == 2048 && cache->intermediate == 256) {
            AwqMarlinMoeDecodeGateupH2048N256Top8Kernel
                <<< topk * (256 / 16), 8 * 32,
                    0, cudaStreamPerThread >>>(
                    (const half *)input.cudaData, cache->gateWeight,
                    cache->gateDecodeScale, cache->gateDecodeZero,
                    indices, (half *)activation.cudaData,
                    cache->experts);
        } else {
            constexpr int warps = 8;
            int tasks = topk * cache->intermediate;
            AwqMarlinMoeDecodeGateupSwigluKernel<warps>
                <<< (tasks + warps - 1) / warps, warps * 32,
                    0, cudaStreamPerThread >>>(
                    (const half *)input.cudaData, cache->gateWeight,
                    cache->gateDecodeScale, cache->gateDecodeZero, indices,
                    (half *)activation.cudaData, topk, cache->experts,
                    cache->hidden, cache->intermediate);
        }
        if (cache->hidden == 2048 && cache->intermediate == 256) {
            AwqMarlinMoeDecodeDownH2048N256Top8Kernel
                <<< 2048 / 16, 16 * 32, 0, cudaStreamPerThread >>>(
                    (const half *)activation.cudaData, cache->downWeight,
                    cache->downDecodeScale, cache->downDecodeZero,
                    indices, scores, (half *)output.cudaData,
                    topk, cache->experts);
        } else if (cache->intermediate == 256) {
            AwqMarlinMoeDecodeDownKernel<8, 16>
                <<< cache->hidden, 8 * 16, 0, cudaStreamPerThread >>>(
                    (const half *)activation.cudaData, cache->downWeight,
                    cache->downDecodeScale, cache->downDecodeZero,
                    indices, scores,
                    (half *)output.cudaData, topk, cache->experts,
                    cache->hidden, cache->intermediate);
        } else {
            AwqMarlinMoeDecodeDownKernel<8, 32>
                <<< cache->hidden, 8 * 32, 0, cudaStreamPerThread >>>(
                    (const half *)activation.cudaData, cache->downWeight,
                    cache->downDecodeScale, cache->downDecodeZero,
                    indices, scores,
                    (half *)output.cudaData, topk, cache->experts,
                    cache->hidden, cache->intermediate);
        }
        if (cudaPeekAtLastError() != cudaSuccess) {
            FailAwqMarlinAfterRepack("decode kernel launch", cache.get());
        }
        return true;
    }

    const int routes = batch * topk;
    const bool smallBatch = batch <= 64;
    const int gateBlock = smallBatch ? 8 : 64;
    const int downBlock = smallBatch ? 8 : 32;
    AwqMarlinRouteStorage *routeStorage =
        EnsureAwqRuntimeCapacity(
            *cache, routes, smallBatch, gateBlock, downBlock);
    if (routeStorage == nullptr) {
        FailAwqMarlinAfterRepack("route-buffer allocation", cache.get());
    }
    if (!smallBatch) {
        MarkRouteStorageIfCapturing(*routeStorage, cache->runtimeMutex, cudaStreamPerThread);
    }

    gateOutput.dataType = fastllm::DataType::FLOAT16;
    gateOutput.dataDevice = fastllm::DataDevice::CUDA;
    gateOutput.dataDeviceIds = input.dataDeviceIds;
    gateOutput.Resize(
        {routes, std::max(cache->hidden, cache->intermediate * 2)});
    gateOutput.Allocate(false);
    activation.dataType = fastllm::DataType::FLOAT16;
    activation.dataDevice = fastllm::DataDevice::CUDA;
    activation.dataDeviceIds = input.dataDeviceIds;
    activation.Resize({routes, cache->intermediate});
    activation.Allocate(false);
    output.dataType = fastllm::DataType::FLOAT16;
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Resize(input.dims);
    output.Allocate(false);
    if (gateOutput.cudaData == nullptr || activation.cudaData == nullptr ||
        output.cudaData == nullptr) {
        FailAwqMarlinAfterRepack("prefill buffer allocation", cache.get());
    }

    cudaStream_t stream = cudaStreamPerThread;
    constexpr int threads = 256;
    LaunchAwqMoeRouteMetadata(
        indices, cache->expertCounts, cache->expertStarts,
        routeStorage->sortedTokenIds,
        routeStorage->gateExpertIds, routeStorage->downExpertIds,
        routeStorage->numTokensPadded, routes, cache->experts,
        gateBlock, downBlock, stream);
    if (cudaPeekAtLastError() != cudaSuccess) {
        FailAwqMarlinAfterRepack("route-metadata launch", cache.get());
    }

    if (!LaunchAwqMarlinMoe(
            true, smallBatch, input.cudaData, cache->gateWeight,
            gateOutput.cudaData, cache->temporaryOutput,
            cache->gateScale, cache->gateZero,
            routeStorage->sortedTokenIds, routeStorage->gateExpertIds,
            routeStorage->numTokensPadded, scores,
            topk, false, batch, cache->intermediate * 2,
            cache->hidden, cache->workspace, stream, cache->sms)) {
        FailAwqMarlinAfterRepack("gate/up Marlin launch", cache.get());
    }
    int activationElements = routes * cache->intermediate;
    SwigluRowsKernel<<<
        (activationElements + threads - 1) / threads, threads, 0, stream>>>(
        (const half *)gateOutput.cudaData,
        (half *)activation.cudaData, routes, cache->intermediate);
    if (cudaPeekAtLastError() != cudaSuccess) {
        FailAwqMarlinAfterRepack("SwiGLU launch", cache.get());
    }

    if (!LaunchAwqMarlinMoe(
            false, smallBatch, activation.cudaData, cache->downWeight,
            gateOutput.cudaData, cache->temporaryOutput,
            cache->downScale, cache->downZero,
            routeStorage->sortedTokenIds, routeStorage->downExpertIds,
            routeStorage->numTokensPadded, scores,
            1, true, routes, cache->hidden, cache->intermediate,
            cache->workspace, stream, cache->sms)) {
        FailAwqMarlinAfterRepack("down Marlin launch", cache.get());
    }
    int outputPairs = batch * (cache->hidden / 2);
    SumAwqMoeRowsKernel<<<
        (outputPairs + threads - 1) / threads, threads, 0, stream>>>(
        (const half *)gateOutput.cudaData, (half *)output.cudaData,
        batch, topk, cache->hidden);
    if (cudaPeekAtLastError() != cudaSuccess) {
        FailAwqMarlinAfterRepack("output-reduction launch", cache.get());
    }
    return true;
}

// In the one-route-per-eight-row layout, only the expert ids depend on
// routing. Marlin masks every row index >= routes. Share the immutable row
// map across layers and concurrent graphs on this CUDA device.
struct DirectMarlinRows {
    static constexpr int MaxRows = fastllm::CudaMarlinDirectMaxRows, MaxTopK = 16, Capacity = MaxRows * MaxTopK;
    int32_t tokens[Capacity * 8]{}, padded[Capacity + 1]{};
    constexpr DirectMarlinRows() {
        for (int r = 0; r < Capacity; ++r)
            for (int i = 0; i < 8; ++i) tokens[r * 8 + i] = i ? Capacity : r;
        for (int n = 0; n <= Capacity; ++n) padded[n] = n * 8;
    }
};
static __device__ __align__(16) DirectMarlinRows directMarlinRows{};

// Block-scaled E4M3 has one FP32 scale per 128x128 weight tile. Each CTA
// completes its K reduction in FP32 regardless of the other routed tokens.
template <bool Packed, int Tile = 8>
static constexpr auto BlockFp8Marlin = marlin_kernel::Marlin<
    marlin_types::kFloat16.id(), marlin_types::kFE4M3fn.id(),
    marlin_types::kFloat16.id(), marlin_types::kFloat16.id(),
    128, Tile == 32 ? 2 : 1, 8, 4, Tile == 8, 2, 8, false, false, true, false, true, false, 0, Packed>;

// An index-bit exchange is an involution. Each thread owns one disjoint
// byte pair; bits that already agree do not move. No device scratch is needed.
__global__ void SwapExpertIndexBits(uint8_t **bank, unsigned low, unsigned high) {
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned base = (pair & (low - 1)) | ((pair & ~(low - 1)) << 1);
    base = (base & (high - 1)) | ((base & ~(high - 1)) << 1);
    auto *w = bank[blockIdx.y];
    const uint8_t saved = w[base | low];
    w[base | low] = w[base | high];
    w[base | high] = saved;
}

static void PackBlockFp8Bank(uint8_t **bank, int experts, unsigned n, unsigned k) {
    // In a Marlin 16x64 tile a lane holds four columns with K bytes
    // interleaved as [0,8,1,9]. Power-of-two dimensions make the entire
    // row-major -> Marlin transform a permutation of the index bits.
    auto sourceIndex = [=](unsigned d) {
        const unsigned tile = d >> 10, lane = (d >> 5) & 31;
        const unsigned row = tile % (n / 64) * 64 + ((d >> 3) & 3) * 16 + lane / 4 + ((d >> 2) & 1) * 8;
        const unsigned col = tile / (n / 64) * 16 + 2 * (lane & 3) + ((d >> 1) & 1) + 8 * (d & 1);
        return row * k + col;
    };
    unsigned position[32];
    for (int i = 0; i < 32; ++i) position[i] = 1u << i;
    const dim3 grid(n * k / (4 * 256), experts);
    for (int i = 0; (1u << i) < n * k; ++i) {
        const auto want = sourceIndex(1u << i);
        int j = i;
        while (position[j] != want) ++j;
        if (j == i) continue;
        SwapExpertIndexBits<<<grid, 256, 0, cudaStreamPerThread>>>(bank, 1u << i, 1u << j);
        std::swap(position[i], position[j]);
    }
}

static bool BlockFp8MarlinSupported() {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    static thread_local int checkedDevice = -1;
    static thread_local bool supported = false;
    const int device = FastllmCudaGetDevice();
    if (device != checkedDevice) {
        cudaFuncAttributes attr{};
        supported = false;
        if (FastllmCudaRuntimeArch() == 75) {
            cudaError_t status = cudaFuncGetAttributes(&attr, BlockFp8Marlin<false>);
            if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice)
                cudaGetLastError();
            else if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            supported = status == cudaSuccess && attr.binaryVersion == 75 && attr.ptxVersion >= 75;
        }
        checkedDevice = device;
    }
    return supported;
#endif
}

template <class T, int Width = 1, bool Gated = false>
__global__ void SumBlockFp8Routes(const half *values, const int *ids, const float *scores,
                                  T *result, int rows, int top, int hidden, int experts,
                                  const half *down = nullptr, const half *gate = nullptr) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (i >= rows * hidden) return;
    const int route = (i / hidden) * top;
    float sum[Width]{};
    for (int j = 0; j < (Gated ? 8 : top); ++j) {
        if (static_cast<unsigned>(ids[route + j]) >= experts) continue;
        const auto *v = values + size_t(route + j) * hidden + i % hidden;
        if constexpr (Width == 1) sum[0] = fmaf(__half2float(*v), scores[route + j], sum[0]);
        else {
            const uint4 fragment = *reinterpret_cast<const uint4 *>(v);
#pragma unroll
            for (int col = 0; col < Width; ++col)
                sum[col] = fmaf(__half2float(reinterpret_cast<const half *>(&fragment)[col]), scores[route + j], sum[col]);
        }
    }
    if constexpr (Gated) {
        // Match SharedGateToFloat -> Float2Half -> AddToHalf. Both branches
        // round separately before the half addition, including on TP ranks.
        const float prob = float(1.0 / (1.0 + double(expf(-__half2float(gate[i / hidden])))));
        uint4 out = *reinterpret_cast<const uint4 *>(down + i);
#pragma unroll
        for (int c = 0; c < Width; ++c) {
            half &v = reinterpret_cast<half *>(&out)[c];
            v = __hadd(__float2half_rn(sum[c]), __float2half_rz(__fmul_rn(__half2float(v), prob)));
        }
        *reinterpret_cast<uint4 *>(result + i) = out;
    } else {
#pragma unroll
        for (int col = 0; col < Width; ++col) result[i + col] = static_cast<T>(sum[col]);
    }
}

// MXFP8 W8A16 uses the same BF16 tensor cores, scale permutation and GPU
// routing as the FP4 Marlin path. Full-K tiles need no split-K locks or
// partial outputs and give each routed row a batch-independent reduction.
static constexpr auto Mxfp8DecodeKernel = marlin_kernel::Marlin<
    marlin_types::kBFloat16.id(), marlin_types::kFE4M3fn.id(),
    marlin_types::kBFloat16.id(), marlin_types::kFE8M0fnu.id(), 128, 1, 8, 4, true, 4, 2,
    false, false, true, false, false, true>;

static constexpr auto Mxfp8BatchKernel = marlin_kernel::Marlin<
    marlin_types::kBFloat16.id(), marlin_types::kFE4M3fn.id(), marlin_types::kBFloat16.id(),
    marlin_types::kFE8M0fnu.id(), 128, 2, 8, 4, false, 4, 2, false, false, true, false, false, true>;

static MarlinMoeKernelFn Mxfp8GroupedKernel(int tile) {
    return tile == 8 ? Mxfp8DecodeKernel : Mxfp8BatchKernel;
}

struct MarlinDeviceFree { void operator()(void *p) const { cudaFree(p); } };
using MarlinOwnedBuffer = std::unique_ptr<void, MarlinDeviceFree>;

static MarlinOwnedBuffer TryMarlinBuffer(size_t bytes) {
    void *ptr = nullptr;
    auto status = cudaMalloc(&ptr, bytes);
    if (status == cudaErrorMemoryAllocation) cudaGetLastError();
    else if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return MarlinOwnedBuffer(ptr);
}

struct GroupedMxfp8Projection {
    int n, k;
    MarlinOwnedBuffer storage;
    const uint8_t *scales = nullptr;

    bool Pack(fastllm::Data **weights, int experts, uint32_t *transpose) {
        const size_t bytes = size_t(n) * k, groups = bytes / 32;
        storage = TryMarlinBuffer((bytes + groups) * experts);
        if (!storage) return false;
        auto *base = static_cast<uint8_t *>(storage.get()), *sf = base + bytes * experts;
        scales = sf;
        std::vector<uint8_t> exponents(groups);
        auto stream = cudaStreamPerThread;
        for (int e = 0; e < experts; ++e) {
            const auto *w = weights[2 * e];
            if (!w || w->dataType != fastllm::FP8_E4M3 || w->blockM != 32 || w->blockK != 1 ||
                w->IsRepacked || w->dims != std::vector<int>{n, k} || !w->cudaData ||
                w->dataDevice != fastllm::CUDA || w->scales.size() != groups) return false;
            for (size_t i = 0; i < groups; ++i) {
                int power = 0;
                if (std::frexp(w->scales[i], &power) != .5f || power < -118 || power > 120) return false;
                exponents[i] = uint8_t(power + 126);
            }
            TransposePackedMarlinWordsKernel<<<(bytes / 4 + 255) / 256, 256, 0, stream>>>(
                static_cast<const uint32_t *>(w->cudaData), transpose, n, k / 4);
            if (!FastllmCudaGptqMarlinRepackBitsStream(transpose,
                    reinterpret_cast<uint32_t *>(base + bytes * e), k, n, 8, stream)) return false;
            // The temporary transpose is dead here; reuse it for the raw E8M0 bytes.
            if (cudaMemcpyAsync(transpose, exponents.data(), groups, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return false;
            PermuteMarlinE8M0ScalesKernel<<<(groups + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<uint8_t *>(transpose), sf + groups * e, n, k / 32);
            if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("MXFP8 Marlin repack failed");
        }
        return true;
    }
};

class GroupedMxfp8Moe final : public fastllm::CudaGroupedMxfp8Moe {
public:
    int experts, sms;
    const DirectMarlinRows *direct = nullptr;
    GroupedMxfp8Projection gate, down;

    GroupedMxfp8Moe(int experts, int sms, int hidden, int inter)
        : experts(experts), sms(sms), gate{2 * inter, hidden}, down{hidden, inter} {}

    fastllm::CudaMarlinMxfp8Weights MarlinWeights(bool downProjection) const override {
        const auto &p = downProjection ? down : gate;
        return {static_cast<const uint32_t *>(p.storage.get()), p.scales};
    }

    size_t WorkspaceInts(int rows, int topk) const override {
        if (rows == 1 && topk <= DirectMarlinRows::MaxTopK) return 0;
        const size_t padded = size_t(rows) * topk + size_t(experts) * 31;
        return padded + (padded + 31) / 32 + 2 * experts + 1;
    }

    void Run(const fastllm::Data &input, fastllm::Data &output, const fastllm::Data &ids,
             const fastllm::Data &scores, fastllm::Data &gateOut, fastllm::Data &middle,
             int *scratch, const fastllm::CudaMoeActivation &activation) const override {
        ProjectRoutes(input, ids, scores, gateOut, middle, scratch, activation);
        const int rows = input.dims[0], top = ids.dims[1];
        SumAwqMoeRowsFloatKernel<<<(rows * down.n + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(gateOut.cudaData), static_cast<float *>(output.cudaData),
            rows, top, down.n);
        if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("MXFP8 route reduction failed");
    }

    void ProjectRoutes(const fastllm::Data &input, const fastllm::Data &ids, const fastllm::Data &scores,
                       fastllm::Data &gateOut, fastllm::Data &middle, int *scratch,
                       const fastllm::CudaMoeActivation &activation) const override {
        int rows = input.dims[0], top = ids.dims[1], routes = rows * top;
        int tile = rows == 1 && top <= DirectMarlinRows::MaxTopK ? 8 : 32;
        const auto *expertIds = static_cast<const int *>(ids.cudaData);
        const int *sorted = direct->tokens, *padded = nullptr;
        auto stream = cudaStreamPerThread;
        if (tile == 8) {
            padded = direct->padded + routes;
        } else {
            const size_t capacity = size_t(routes) + size_t(experts) * (tile - 1);
            auto *tiles = scratch + capacity, *counts = tiles + (capacity + tile - 1) / tile;
            auto *starts = counts + experts, *total = starts + experts;
            LaunchAwqMoeRouteMetadata(expertIds, counts, starts, scratch, tiles, nullptr, total,
                                      routes, experts, tile, tile, stream);
            sorted = scratch; expertIds = tiles; padded = total;
        }
        auto project = [&](const GroupedMxfp8Projection &p, const void *a, void *c, int m, int topk) {
            const int blocks = tile == 8 ? routes * (p.n / 128) : sms * 2;
            const int shared = GetMarlinMoeSharedMemorySize(64, 128, tile, 4);
            auto launch = [&](auto... args) {
                bool ok = tile == 8 ?
                    fastllm::cuda_launch::Launch<Mxfp8DecodeKernel>(blocks, 128, shared, stream, args...) :
                    fastllm::cuda_launch::Launch<Mxfp8BatchKernel>(blocks, 128, shared, stream, args...);
                if (!ok) throw std::runtime_error("MXFP8 projection launch failed");
            };
            launch(static_cast<const int4 *>(a), static_cast<const int4 *>(p.storage.get()), static_cast<int4 *>(c),
                nullptr, nullptr, nullptr, reinterpret_cast<const int4 *>(p.scales), nullptr, nullptr, nullptr,
                sorted, expertIds, padded, static_cast<const float *>(scores.cudaData), topk, false,
                p.k / 32, m, p.n, p.k, nullptr, false, false, false);
        };
        project(gate, input.cudaData, gateOut.cudaData, rows, top);
        activation.Run(gateOut, scores, middle, routes, down.k);
        project(down, middle.cudaData, gateOut.cudaData, routes, 1);
        if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("MXFP8 grouped Marlin launch failed");
    }
};

struct Nvfp4E4M3MarlinLayerCache {
    bool sm75SplitKTailReady = false;
    bool sm89Prefill = false;
    bool sm89Decode = false;
    int fp4PrefillMinBatch = 0;
    const DirectMarlinRows *directRows = nullptr;
    bool bf16 = false;
    bool ready = false;
    bool failed = false;
    std::atomic<bool> retired {false};
    int device = -1;
    int experts = 0;
    int epOwnerRank = 0;
    int epOwnerCount = 1;
    int hidden = 0;
    int intermediate = 0;
    int sms = 0;
    int sourceDirectWeights = 0;
    size_t sourceWeightBytes = 0;

    uint32_t *gateWeight = nullptr;
    uint32_t *downWeight = nullptr;
    uint8_t *gateScale = nullptr;
    uint8_t *downScale = nullptr;
    float *gateGlobalScale = nullptr;
    float *downGlobalScale = nullptr;

    bool tmaLayout = false;
    // Read-only view. Leave the packer's owning pointers null for KV loans.
    fastllm::cuda::nvfp4_tma_moe::WeightsView borrowed;

    int32_t *expertCounts = nullptr;
    int32_t *expertStarts = nullptr;
    AwqMarlinRouteStorage smallRoutes;
    AwqMarlinRouteStorage largeRoutes;
    std::vector<AwqMarlinRouteBuffers> retiredRoutes;

    int *workspace = nullptr;
    float *temporaryOutput = nullptr;
    std::mutex buildMutex;
    std::mutex runtimeMutex;

    ~Nvfp4E4M3MarlinLayerCache();
};

static bool Nvfp4E4M3CompactFallbackUnavailable(
        fastllm::Data **weights, int weightsBatch) {
    if (weights == nullptr || weightsBatch < 4) {
        return false;
    }
    for (int slot = 2; slot < weightsBatch; ++slot) {
        const fastllm::Data *weight = weights[slot];
        if (weight != nullptr &&
            (weight->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3 ||
             weight->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED) &&
            weight->Count(0) > 0 && weight->cudaData == nullptr) {
            return true;
        }
    }
    return false;
}

[[noreturn]] static void FailNvfp4E4M3MarlinAfterRepack(
        const char *stage,
        const Nvfp4E4M3MarlinLayerCache *cache = nullptr) {
    cudaError_t state = cudaPeekAtLastError();
    std::string message =
        "NVFP4 E4M3 MoE " + std::string(stage) +
        " failed after the compact expert weights were released; "
        "the source-layout fallback is unavailable";
    if (cache != nullptr) {
        message += " (cuda:" + std::to_string(cache->device) +
                   ", H=" + std::to_string(cache->hidden) +
                   ", N=" + std::to_string(cache->intermediate) + ")";
    }
    if (state != cudaSuccess) {
        message += ": ";
        message += cudaGetErrorString(state);
    }
    message += ".";
    std::fprintf(stderr, "[FastLLM] %s\n", message.c_str());
    std::fflush(stderr);
    FastllmCudaSetThreadError();
    throw std::runtime_error(message);
}

static std::mutex &Nvfp4E4M3LayerCacheRegistryMutex() {
    static auto *mutex = new std::mutex();
    return *mutex;
}

static std::map<
    const fastllm::Data *, std::shared_ptr<Nvfp4E4M3MarlinLayerCache>> &
Nvfp4E4M3LayerCacheRegistry() {
    static auto *registry = new std::map<
        const fastllm::Data *,
        std::shared_ptr<Nvfp4E4M3MarlinLayerCache>>();
    return *registry;
}

static thread_local std::map<
    const fastllm::Data *, std::weak_ptr<Nvfp4E4M3MarlinLayerCache>>
    nvfp4E4M3LayerCacheFront;

static void ReleaseNvfp4E4M3CacheStorage(
        Nvfp4E4M3MarlinLayerCache &cache) {
    int originalDevice = -1;
    bool restoreDevice = false;
    if (cache.device >= 0 && cudaGetDevice(&originalDevice) == cudaSuccess &&
        originalDevice != cache.device) {
        restoreDevice = cudaSetDevice(cache.device) == cudaSuccess;
    }
    ReleaseDirect(cache.gateWeight);
    ReleaseDirect(cache.downWeight);
    ReleaseDirect(cache.gateScale);
    ReleaseDirect(cache.downScale);
    ReleaseDirect(cache.gateGlobalScale);
    ReleaseDirect(cache.downGlobalScale);
    ReleaseDirect(cache.expertCounts);
    ReleaseDirect(cache.expertStarts);
    ReleaseAwqRouteStorage(cache.smallRoutes);
    ReleaseAwqRouteStorage(cache.largeRoutes);
    for (auto &retired : cache.retiredRoutes) {
        ReleaseAwqRouteBuffers(retired);
    }
    cache.retiredRoutes.clear();
    ReleaseDirect(cache.workspace);
    ReleaseDirect(cache.temporaryOutput);
    cache.tmaLayout = false;
    cache.gateWeight = nullptr;
    cache.downWeight = nullptr;
    cache.gateScale = nullptr;
    cache.downScale = nullptr;
    cache.gateGlobalScale = nullptr;
    cache.downGlobalScale = nullptr;
    cache.expertCounts = nullptr;
    cache.expertStarts = nullptr;
    cache.workspace = nullptr;
    cache.temporaryOutput = nullptr;
    cache.ready = false;
    if (restoreDevice) {
        cudaSetDevice(originalDevice);
    }
}

Nvfp4E4M3MarlinLayerCache::~Nvfp4E4M3MarlinLayerCache() {
    ReleaseNvfp4E4M3CacheStorage(*this);
}

static bool ValidateNvfp4E4M3Weight(
        const fastllm::Data *weight, int outputColumns, int inputColumns,
        int globalScales) {
    const size_t packedBytes = (size_t)outputColumns * inputColumns / 2;
    const size_t scaleBytes =
        (size_t)outputColumns * (inputColumns / 16);
    return weight != nullptr &&
           (weight->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3 ||
            weight->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED) &&
           weight->dims.size() == 2 &&
           weight->dims[0] == outputColumns &&
           weight->dims[1] == inputColumns &&
           weight->blockK == 1 && weight->blockM == 16 &&
           (weight->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
            weight->scales.size() == (size_t)globalScales) &&
           weight->GetBytes() >= packedBytes + scaleBytes &&
           weight->cudaData != nullptr && !weight->isFake &&
           (weight->directMemory || FastllmCudaIsWeightSlabPointer(weight->cudaData)) &&
           !weight->cudaDataBorrowed;
}

static bool GetNvfp4E4M3CommonGlobal(
        const fastllm::Data &weight, float &commonGlobal) {
    commonGlobal = INFINITY;
    for (float scale : weight.scales) {
        if (std::isfinite(scale) && scale > 0.0f) {
            commonGlobal = std::min(commonGlobal, scale);
        }
    }
    return std::isfinite(commonGlobal) && commonGlobal > 0.0f;
}

static bool BuildNvfp4E4M3LayerCache(
        fastllm::Data **weights, int weightsBatch,
        Nvfp4E4M3MarlinLayerCache &cache) {
    if (weights == nullptr || weightsBatch < 4 ||
        (weightsBatch & 1) != 0 || weights[0] != nullptr ||
        weights[1] != nullptr || weights[2] == nullptr ||
        weights[3] == nullptr || weights[2]->dims.size() != 2 ||
        weights[3]->dims.size() != 2) {
        return false;
    }

    const bool bf16 =
        weights[2]->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    const int totalExperts = weightsBatch / 2 - 1;
    int epOwnerRank = 0;
    int epOwnerCount = 1;
    if (!bf16 && totalExperts >= 2 && (totalExperts % 2) == 0 &&
        weights[4] != nullptr && weights[5] != nullptr &&
        weights[4]->dims.size() == 2 && weights[5]->dims.size() == 2) {
        if (weights[2]->dims[0] > 0 && weights[4]->dims[0] == 0) {
            epOwnerCount = 2;
            epOwnerRank = 0;
        } else if (weights[2]->dims[0] == 0 && weights[4]->dims[0] > 0) {
            epOwnerCount = 2;
            epOwnerRank = 1;
        }
    }
    const int firstGateSlot = 2 + epOwnerRank * 2;
    fastllm::Data *firstGate = weights[firstGateSlot];
    fastllm::Data *firstDown = weights[firstGateSlot + 1];
    const int experts = totalExperts / epOwnerCount;
    const int gateRows = firstGate->dims[0];
    const int hidden = firstGate->dims[1];
    const int intermediate = gateRows / 2;
    if (experts <= 0 || gateRows <= 0 || hidden <= 0 ||
        (gateRows & 1) != 0 || gateRows % (bf16 ? 256 : 128) != 0 ||
        hidden % 128 != 0 || intermediate % 64 != 0 ||
        firstDown->dims[0] != hidden ||
        firstDown->dims[1] != intermediate ||
        ((size_t)gateRows * (hidden / 16)) % 64 != 0 ||
        ((size_t)hidden * (intermediate / 16)) % 64 != 0) {
        return false;
    }
    bool basaltExperts = true;
    for (int ge = 0; ge < totalExperts; ++ge) {
        const int slot = 2 + ge * 2;
        if (weights[slot] == nullptr || weights[slot + 1] == nullptr ||
            weights[slot]->dataType != firstGate->dataType ||
            weights[slot + 1]->dataType != firstGate->dataType) {
            return false;
        }
        if ((ge % epOwnerCount) == epOwnerRank) {
            basaltExperts = basaltExperts && weights[slot]->isBasaltWeight && weights[slot + 1]->isBasaltWeight;
            if (!ValidateNvfp4E4M3Weight(weights[slot], gateRows, hidden, 2) ||
                !ValidateNvfp4E4M3Weight(weights[slot + 1], hidden, intermediate, 1)) {
                return false;
            }
        } else {
            if (weights[slot]->dims.size() != 2 || weights[slot + 1]->dims.size() != 2 ||
                weights[slot]->dims[0] != 0 || weights[slot + 1]->dims[1] != 0) {
                return false;
            }
        }
    }

    int device = 0;
    int sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                               device) != cudaSuccess ||
        sms <= 0) {
        return false;
    }
    bool tmaLayout = false;
#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
    tmaLayout = fastllm::cuda::nvfp4_tma_moe::IsOptInW4A4Active() && !bf16 &&
        epOwnerCount == 1 && hidden == 2048 && intermediate == 512 && experts <= 256 &&
        fastllm::cuda::nvfp4_tma_moe::Supported(device);
#endif
    if (!tmaLayout && !PrepareNvfp4E4M3MarlinMoeKernels(device, bf16)) return false;

    std::vector<float> packedGlobals;
    if (bf16) {
        float *deviceGlobals = nullptr;
        int *invalid = nullptr;
        cudaStream_t stream = cudaStreamPerThread;
        if (cudaMalloc(&deviceGlobals, experts * 3 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&invalid, sizeof(int)) != cudaSuccess) {
            cudaFree(deviceGlobals);
            cudaFree(invalid);
            return false;
        }
        cudaMemsetAsync(invalid, 0, sizeof(int), stream);
        for (int e = 0; e < experts; ++e) {
            InspectRowPackedNvfp4Kernel<<<gateRows, 256, 0, stream>>>(
                (const uint8_t *)weights[2 + e * 2]->cudaData,
                gateRows, hidden / 16, 2, deviceGlobals + e * 3, invalid);
            InspectRowPackedNvfp4Kernel<<<hidden, 256, 0, stream>>>(
                (const uint8_t *)weights[3 + e * 2]->cudaData,
                hidden, intermediate / 16, 1, deviceGlobals + e * 3 + 2, invalid);
        }
        packedGlobals.resize(experts * 3);
        int bad = 1;
        bool valid = cudaStreamSynchronize(stream) == cudaSuccess &&
            cudaMemcpy(&bad, invalid, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(packedGlobals.data(), deviceGlobals, experts * 3 * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(deviceGlobals);
        cudaFree(invalid);
        if (!valid || bad) return false;
        for (int e = 0; e < experts; ++e) {
            float g = packedGlobals[e * 3];
            float u = packedGlobals[e * 3 + 1], d = packedGlobals[e * 3 + 2];
            if (!std::isfinite(std::ldexp(g, 119)) ||
                !std::isfinite(std::ldexp(u, 119)) ||
                !std::isfinite(std::ldexp(d, 119))) return false;
        }
    }

    if (!bf16 && intermediate % 128 && !PrepareNvfp4K64Decode(device))
        return false;

    const size_t gateWeightBytes = (size_t)gateRows * hidden / 2;
    const size_t downWeightBytes = (size_t)hidden * intermediate / 2;
    const size_t gateScaleValues =
        (size_t)gateRows * (hidden / 16);
    const size_t downScaleValues =
        (size_t)hidden * (intermediate / 16);
    const size_t temporaryFloats = tmaLayout ? 0 : (size_t)sms * 4 * 8 * 256 * 2;
    // The launcher uses at most 4*SM blocks; grouped rows share one grid
    // instead of requiring separate per-row lock segments.
    const size_t workspaceBytes = tmaLayout ? 0 : (size_t)sms * 4 * sizeof(int);
    const size_t persistentBytes =
        (gateWeightBytes + downWeightBytes) * experts +
        (gateScaleValues + downScaleValues) * experts +
        (size_t)experts * (bf16 || tmaLayout ? 3 : 2) * sizeof(float) +
        temporaryFloats * sizeof(float) +
        workspaceBytes +
        (tmaLayout ? 0 : (size_t)experts * 2 * sizeof(int32_t));
    const size_t gateSourceBytes = firstGate->GetBytes();
    const size_t downSourceBytes = firstDown->GetBytes();
    const size_t expertSourceBytes = gateSourceBytes + downSourceBytes;
    const size_t sourceBytes = expertSourceBytes * experts;
    const size_t transposeBytes = tmaLayout ? 0 : std::max(gateWeightBytes, downWeightBytes);
    size_t freeMemory = 0;
    size_t totalMemory = 0;
    if (cudaMemGetInfo(&freeMemory, &totalMemory) != cudaSuccess) {
        return false;
    }
    constexpr size_t reserveBytes = (size_t)1024 << 20;
    const bool stageSource =
        freeMemory < persistentBytes + transposeBytes + reserveBytes;
    const size_t scratchBytes =
        transposeBytes + (stageSource ? expertSourceBytes : 0);
    if (freeMemory + (stageSource ? sourceBytes : 0) <
        persistentBytes + scratchBytes + reserveBytes) {
        static std::atomic<unsigned long long> warnedDevices {0};
        unsigned long long bit = device < 64 ? (1ull << device) : 0;
        if (bit == 0 ||
            (warnedDevices.fetch_or(bit, std::memory_order_relaxed) & bit) ==
                0) {
            std::fprintf(
                stderr,
                "[FastLLM] NVFP4 E4M3 MoE needs %.1f MiB for "
                "this layer but only %.1f MiB is free on GPU %d.\n",
                persistentBytes / 1048576.0, freeMemory / 1048576.0,
                device);
            std::fflush(stderr);
        }
        return false;
    }

    auto releaseSourceWeights = [&]() {
        for (int slot = 2; slot < weightsBatch; ++slot) {
            fastllm::Data &weight = *weights[slot];
            cache.sourceDirectWeights += weight.directMemory ? 1 : 0;
            cache.sourceWeightBytes += weight.GetBytes();
            ReleaseAwqOriginalWeight(weight);
        }
    };
    // Keep the fast GPU-only repack when it fits. Under memory pressure,
    // retain one layer on the host before releasing any source allocation.
    // The device then only needs one expert's compact weights as scratch.
    std::vector<uint8_t> hostSource;
    if (stageSource) {
        hostSource.resize(sourceBytes);
        for (int expert = 0; expert < experts; ++expert) {
            const int gSlot = 2 + (expert * epOwnerCount + epOwnerRank) * 2;
            float commonGlobal = 0.0f;
            if ((!bf16 && (!GetNvfp4E4M3CommonGlobal(*weights[gSlot], commonGlobal) ||
                !GetNvfp4E4M3CommonGlobal(*weights[gSlot + 1], commonGlobal))) ||
                cudaMemcpy(hostSource.data() + expertSourceBytes * expert,
                           weights[gSlot]->cudaData, gateSourceBytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(hostSource.data() + expertSourceBytes * expert + gateSourceBytes,
                           weights[gSlot + 1]->cudaData, downSourceBytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
        }
        releaseSourceWeights();
    }
    // Once the originals are released, a failed build cannot use the
    // source-layout fallback. Report the failure instead of dispatching it.
    auto failBuild = [&]() {
        ReleaseNvfp4E4M3CacheStorage(cache);
        if (stageSource) {
            FailNvfp4E4M3MarlinAfterRepack("host-staged weight repack", &cache);
        }
        return false;
    };

    if (!bf16 && hidden == 2048 && intermediate == 512 && epOwnerCount == 1 && Nvfp4MarlinIsSm75(device)) {
        cache.sm75SplitKTailReady = cudaFuncSetAttribute(Sm75Nvfp4Prefill<true, 512, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, GetNvfp4E4M3MarlinMoeSharedMemorySize(true, false)) == cudaSuccess;
        if (!cache.sm75SplitKTailReady) cudaGetLastError();
    }
    if (!bf16 && hidden == 2048 && intermediate == 512 && epOwnerCount == 1 &&
        sms == 128 && FastllmCudaRuntimeArch() == 89) {
        // SM75 PTX can JIT to an SM89 binary with an empty device body.
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, Sm89Nvfp4<true>) != cudaSuccess) {
            cudaGetLastError();
        } else if (attr.binaryVersion >= 80 && attr.binaryVersion <= 89 &&
                   attr.ptxVersion >= 80 && attr.ptxVersion <= 89) {
            cache.sm89Decode = true;
            cache.sm89Prefill =
                cudaFuncSetAttribute(Sm89Nvfp4<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kSm89GateSharedBytes) == cudaSuccess;
            if (!cache.sm89Prefill) cudaGetLastError();
        }
    }
    const char *minBatch = std::getenv("FASTLLM_NVFP4_PREFILL_MMA4_MIN_BATCH");
    cache.fp4PrefillMinBatch = minBatch && *minBatch ? std::atoi(minBatch) : (basaltExperts ? 1024 : 0);
    cache.tmaLayout = tmaLayout;
    cache.bf16 = bf16;
    cache.device = device;
    cache.experts = experts;
    cache.epOwnerRank = epOwnerRank;
    cache.epOwnerCount = epOwnerCount;
    cache.hidden = hidden;
    cache.intermediate = intermediate;
    cache.sms = sms;
    cache.gateWeight = (uint32_t *)AllocateDirect(
        gateWeightBytes * experts);
    cache.downWeight = (uint32_t *)AllocateDirect(
        downWeightBytes * experts);
    cache.gateScale = (uint8_t *)AllocateDirect(
        gateScaleValues * experts);
    cache.downScale = (uint8_t *)AllocateDirect(
        downScaleValues * experts);
    cache.gateGlobalScale = (float *)AllocateDirect(
        (size_t)experts * (bf16 || tmaLayout ? 2 : 1) * sizeof(float));
    cache.downGlobalScale = (float *)AllocateDirect(
        (size_t)experts * sizeof(float));
    if (!tmaLayout) {
        cache.expertCounts = (int32_t *)AllocateDirect((size_t)experts * sizeof(int32_t));
        cache.expertStarts = (int32_t *)AllocateDirect((size_t)experts * sizeof(int32_t));
    }
    cache.workspace = (int *)AllocateDirect(workspaceBytes);
    cache.temporaryOutput = (float *)AllocateDirect(
        temporaryFloats * sizeof(float));
    if (cache.gateWeight == nullptr || cache.downWeight == nullptr ||
        cache.gateScale == nullptr || cache.downScale == nullptr ||
        cache.gateGlobalScale == nullptr ||
        cache.downGlobalScale == nullptr ||
        (!tmaLayout && (!cache.expertCounts || !cache.expertStarts || !cache.workspace || !cache.temporaryOutput))) {
        return failBuild();
    }

    const size_t gateQWeightCount =
        (size_t)(hidden / 8) * gateRows;
    const size_t downQWeightCount =
        (size_t)(intermediate / 8) * hidden;
    uint32_t *standardQWeight = (uint32_t *)AllocateDirect(
        scratchBytes);
    if (scratchBytes && standardQWeight == nullptr) {
        return failBuild();
    }

    std::vector<float> gateGlobals(experts * (bf16 || tmaLayout ? 2 : 1));
    std::vector<float> downGlobals(experts);
    cudaStream_t stream = cudaStreamPerThread;
    constexpr int threads = 256;
    bool success = !workspaceBytes || cudaMemsetAsync(cache.workspace, 0, workspaceBytes, stream) == cudaSuccess;
    for (int expert = 0; expert < experts && success; ++expert) {
        const int gSlot = 2 + (expert * epOwnerCount + epOwnerRank) * 2;
        fastllm::Data &gate = *weights[gSlot];
        fastllm::Data &down = *weights[gSlot + 1];
        float gateCommon = 0.0f;
        float downCommon = 0.0f;
        if (!bf16 && (!GetNvfp4E4M3CommonGlobal(gate, gateCommon) ||
                      !GetNvfp4E4M3CommonGlobal(down, downCommon))) {
            success = false;
            break;
        }
        if (bf16) {
            // Preserve independent globals at the GEMM epilogue, before BF16 rounding.
            gateGlobals[expert * 2] = std::ldexp(packedGlobals[expert * 3], 119);
            gateGlobals[expert * 2 + 1] = std::ldexp(packedGlobals[expert * 3 + 1], 119);
            downGlobals[expert] = std::ldexp(packedGlobals[expert * 3 + 2], 119);
        } else if (tmaLayout) {
            gateGlobals[expert] = gate.scales[0];
            gateGlobals[experts + expert] = gate.scales[1];
            downGlobals[expert] = down.scales[0];
        } else {
            gateGlobals[expert] = gateCommon * 128.0f;
            downGlobals[expert] = downCommon * 128.0f;
        }

        const uint8_t *gateSource = (const uint8_t *)gate.cudaData;
        const uint8_t *downSource = (const uint8_t *)down.cudaData;
        if (stageSource) {
            auto *sourceScratch = (uint8_t *)standardQWeight + transposeBytes;
            success = cudaMemcpyAsync(
                sourceScratch, hostSource.data() + expertSourceBytes * expert,
                expertSourceBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            if (!success) {
                break;
            }
            gateSource = sourceScratch;
            downSource = sourceScratch + gateSourceBytes;
        }

#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
        if (tmaLayout) {
            success = cudaMemcpyAsync(reinterpret_cast<uint8_t *>(cache.gateWeight) + gateWeightBytes * expert,
                                      gateSource, gateWeightBytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                fastllm::cuda::nvfp4_tma_moe::SwizzleExpertScales(gateSource + gateWeightBytes,
                    cache.gateScale + gateScaleValues * expert, gateRows, hidden, stream) &&
                cudaMemcpyAsync(reinterpret_cast<uint8_t *>(cache.downWeight) + downWeightBytes * expert,
                                downSource, downWeightBytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                fastllm::cuda::nvfp4_tma_moe::SwizzleExpertScales(downSource + downWeightBytes,
                    cache.downScale + downScaleValues * expert, hidden, intermediate, stream);
            continue;
        }
#endif
        if (bf16) {
            TransposeRowPackedFp4Kernel<<<
                (gateQWeightCount + threads - 1) / threads, threads, 0, stream>>>(
                gateSource, standardQWeight, gateRows, hidden / 8);
        } else {
            TransposePackedMarlinWordsKernel<<<
                (gateQWeightCount + threads - 1) / threads,
                threads, 0, stream>>>(
                (const uint32_t *)gateSource, standardQWeight,
                gateRows, hidden / 8);
        }
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      standardQWeight,
                      cache.gateWeight + gateQWeightCount * expert,
                      hidden, gateRows, (void *)stream);
        if (!success) {
            break;
        }
        BuildNvfp4E4M3MarlinScalesKernel<<<
            (gateScaleValues + threads - 1) / threads,
            threads, 0, stream>>>(
            bf16 ? gateSource : gateSource + gateWeightBytes,
            cache.gateScale + gateScaleValues * expert,
            gateRows, hidden / 16, 2,
            bf16 ? 1.0f : gate.scales[0], bf16 ? 1.0f : gate.scales[1],
            gateCommon, bf16);
        success = cudaGetLastError() == cudaSuccess;
        if (!success) {
            break;
        }

        if (bf16) {
            TransposeRowPackedFp4Kernel<<<
                (downQWeightCount + threads - 1) / threads, threads, 0, stream>>>(
                downSource, standardQWeight, hidden, intermediate / 8);
        } else {
            TransposePackedMarlinWordsKernel<<<
                (downQWeightCount + threads - 1) / threads,
                threads, 0, stream>>>(
                (const uint32_t *)downSource, standardQWeight,
                hidden, intermediate / 8);
        }
        success = cudaGetLastError() == cudaSuccess &&
                  FastllmCudaGptqMarlinRepackStream(
                      standardQWeight,
                      cache.downWeight + downQWeightCount * expert,
                      intermediate, hidden, (void *)stream);
        if (!success) {
            break;
        }
        BuildNvfp4E4M3MarlinScalesKernel<<<
            (downScaleValues + threads - 1) / threads,
            threads, 0, stream>>>(
            bf16 ? downSource : downSource + downWeightBytes,
            cache.downScale + downScaleValues * expert,
            hidden, intermediate / 16, 1,
            bf16 ? 1.0f : down.scales[0], bf16 ? 1.0f : down.scales[0],
            downCommon, bf16);
        success = cudaGetLastError() == cudaSuccess;
    }
    if (success) {
        success =
            cudaMemcpyAsync(cache.gateGlobalScale, gateGlobals.data(),
                            gateGlobals.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(cache.downGlobalScale, downGlobals.data(),
                            downGlobals.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    void *layout = nullptr;
    if (success && !tmaLayout) success = cudaGetSymbolAddress(&layout, directMarlinRows) == cudaSuccess;
    cache.directRows = static_cast<const DirectMarlinRows *>(layout);
    cudaError_t syncState = cudaStreamSynchronize(stream);
    success = success && syncState == cudaSuccess;
    ReleaseDirect(standardQWeight);
    if (!success) {
        return failBuild();
    }

    if (!stageSource) {
        releaseSourceWeights();
    }

    if (stageSource) {
        std::fprintf(stderr,
                     "[FastLLM] NVFP4 E4M3 repacked via CPU staging on GPU %d "
                     "(%.1f MiB source, %.1f MiB device scratch).\n",
                     device, sourceBytes / 1048576.0, scratchBytes / 1048576.0);
    }
    cache.ready = true;
    static std::atomic<unsigned long long> announcedDevices[2]{};
    const unsigned long long bit = device < 64 ? (1ull << device) : 0;
    if (!bit || !(announcedDevices[tmaLayout].fetch_or(bit, std::memory_order_relaxed) & bit)) {
        std::fprintf(
            stderr,
            "[FastLLM] repacked compact E4M3 NVFP4-MoE weights in "
            "%s layout on GPU %d (%d experts, H=%d, N=%d; "
            "prefill and decode; released %.1f MiB, direct %d/%d).\n",
            tmaLayout ? "native TMA" : "grouped Marlin", device, experts, hidden, intermediate,
            cache.sourceWeightBytes / 1048576.0,
            cache.sourceDirectWeights, experts * 2);
        std::fflush(stderr);
    }
    return true;
}

static size_t Nvfp4SmallBatchRouteLimit(const Nvfp4E4M3MarlinLayerCache &cache) {
    const size_t totalExperts =
        (size_t)cache.experts * (size_t)std::max(1, cache.epOwnerCount);
    return std::max<size_t>(totalExperts * (cache.bf16 ? 4 : 16), 64 * 16);
}

static AwqMarlinRouteStorage *EnsureNvfp4E4M3RuntimeCapacity(
        Nvfp4E4M3MarlinLayerCache &cache, size_t routes,
        bool smallBatch, int gateBlock, int downBlock) {
    AwqMarlinRouteStorage &storage =
        smallBatch ? cache.smallRoutes : cache.largeRoutes;
    if (routes <= storage.routeCapacity &&
        storage.gateBlock == gateBlock &&
        storage.downBlock == downBlock) {
        return &storage;
    }
    std::lock_guard<std::mutex> lock(cache.runtimeMutex);
    if (routes <= storage.routeCapacity &&
        storage.gateBlock == gateBlock &&
        storage.downBlock == downBlock) {
        return &storage;
    }
    // Reserve the full small-batch route domain on first allocation so later
    // small-batch prefills never reallocate buffers baked into CUDA graphs.
    size_t routeCapacity = smallBatch
        ? std::max<size_t>(routes, Nvfp4SmallBatchRouteLimit(cache)) : routes;
    if (!ReplaceAwqRouteStorage(storage, cache.retiredRoutes, cache.experts,
                                routeCapacity, smallBatch, gateBlock, downBlock, true)) {
        return nullptr;
    }
    return &storage;
}

static std::shared_ptr<Nvfp4E4M3MarlinLayerCache>
GetOrBuildNvfp4E4M3LayerCache(
        fastllm::Data **weights, int weightsBatch) {
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr) {
        return {};
    }
    const fastllm::Data *key = weights[2];
    auto local = nvfp4E4M3LayerCacheFront.find(key);
    if (local != nvfp4E4M3LayerCacheFront.end()) {
        std::shared_ptr<Nvfp4E4M3MarlinLayerCache> cached =
            local->second.lock();
        if (cached != nullptr &&
            !cached->retired.load(std::memory_order_acquire) &&
            cached->ready && !cached->failed) {
            return cached;
        }
        nvfp4E4M3LayerCacheFront.erase(local);
    }

    std::shared_ptr<Nvfp4E4M3MarlinLayerCache> cache;
    {
        std::lock_guard<std::mutex> lock(
            Nvfp4E4M3LayerCacheRegistryMutex());
        auto &registry = Nvfp4E4M3LayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            cache = std::make_shared<Nvfp4E4M3MarlinLayerCache>();
            registry.emplace(key, cache);
        } else {
            cache = it->second;
        }
    }
    {
        std::lock_guard<std::mutex> lock(cache->buildMutex);
        if (cache->retired.load(std::memory_order_acquire) ||
            cache->failed) {
            return {};
        }
        if (!cache->ready &&
            !BuildNvfp4E4M3LayerCache(weights, weightsBatch, *cache)) {
            cache->failed = true;
            return {};
        }
    }
    nvfp4E4M3LayerCacheFront[key] = cache;
    return cache;
}

static void ReleaseNvfp4E4M3LayerCache(const fastllm::Data *key) {
    if (key == nullptr) {
        return;
    }
    std::shared_ptr<Nvfp4E4M3MarlinLayerCache> retired;
    {
        std::lock_guard<std::mutex> lock(
            Nvfp4E4M3LayerCacheRegistryMutex());
        auto &registry = Nvfp4E4M3LayerCacheRegistry();
        auto it = registry.find(key);
        if (it == registry.end()) {
            return;
        }
        it->second->retired.store(true, std::memory_order_release);
        retired = std::move(it->second);
        registry.erase(it);
    }
}

static void PrepareNvfp4MoeOutput(const fastllm::Data &input, fastllm::Data &output, fastllm::DataType type) {
    if (output.cudaData && output.dataType != type) output.FreeSpace();
    output.dataType = type;
    output.dataDevice = fastllm::CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Resize(input.dims);
    output.Allocate(false);
}

constexpr int kNvfp4DirectDecodeMaxBatch = 2;

#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
static bool RunTmaNvfp4Moe(const Nvfp4E4M3MarlinLayerCache &cache, const fastllm::Data &input,
        fastllm::Data &output, fastllm::Data &gateOutput, fastllm::Data &activation,
        const int *indices, const float *scores, int batch, int topk, float swigluLimit,
        const fastllm::CudaMoeActivation *customActivation, bool skipAbsent, const void *shared,
        const half *sharedGate, fastllm::DataType outputType, int parallelJoinLayer,
        const std::function<void()> *beforeReduceHook) {
    namespace tma = fastllm::cuda::nvfp4_tma_moe;
    const auto weights = cache.borrowed.records.slots ? cache.borrowed : tma::WeightsView{
        reinterpret_cast<const uint8_t *>(cache.gateWeight), cache.gateScale, cache.gateGlobalScale,
        cache.gateGlobalScale + cache.experts,
        reinterpret_cast<const uint8_t *>(cache.downWeight), cache.downScale, cache.downGlobalScale,
        cache.experts, cache.hidden, cache.intermediate};
    const auto stream = cudaStreamPerThread;
    const bool floatInput = input.dataType == fastllm::FLOAT32;
    const size_t routeCount = size_t(batch) * topk;
    if (routeCount > INT_MAX) FailNvfp4E4M3MarlinAfterRepack("route capacity exceeded", &cache);
    const int routes = static_cast<int>(routeCount);
    const bool inPlace = shared && shared == output.cudaData;
    const bool useW4A4 = tma::IsOptInW4A4Active() && !customActivation && !skipAbsent &&
        (outputType == fastllm::FLOAT32 || weights.records.slots) && topk == 8 && batch >= tma::MinW4A4Rows;
    if (inPlace && !useW4A4) return false;
    if (shared) output.ToDevice(input.dataDevice, input.dataDeviceIds, false);
    PrepareNvfp4MoeOutput(input, output, outputType);
    if (!output.cudaData) FailNvfp4E4M3MarlinAfterRepack("output allocation", &cache);
    auto join = [&] {
        if (beforeReduceHook && *beforeReduceHook) (*beforeReduceHook)();
        else if (parallelJoinLayer >= 0) FastllmCudaGraphMarkParallelJoin(parallelJoinLayer);
    };
    if (useW4A4) {
        tma::PrefillParams p{};
        p.weights = weights;
        p.input = input.cudaData;
        p.floatInput = floatInput;
        p.indices = indices;
        p.scores = scores;
        p.shared = shared;
        p.sharedGate = sharedGate;
        // TP may reduce in BF16/FP16. Keep the local sum in FP32 until
        // the shared expert has been added, reusing idle gate scratch.
        const bool narrow = outputType != fastllm::FLOAT32;
        if (narrow) PrepareNvfp4MoeOutput(input, gateOutput, fastllm::FLOAT32);
        p.output = static_cast<float *>(narrow ? gateOutput.cudaData : output.cudaData);
        p.batch = batch;
        p.topk = topk;
        p.swigluLimit = swigluLimit;
        p.device = cache.device;
        p.sms = cache.sms;
        p.stream = stream;
        if ((beforeReduceHook && *beforeReduceHook) || parallelJoinLayer >= 0) p.beforeOutputWrite = join;
        if (tma::ExecutePrefill(p)) {
            // One completed row per token. Match W4A16's round-to-nearest
            // conversion on the same stream, without adding shared twice.
            if (narrow) SumNvfp4FloatRows(reinterpret_cast<const float4 *>(p.output), nullptr, nullptr,
                                           output, batch, 1, cache.hidden, stream);
            return true;
        }
        if (inPlace) return false;
    }

    // The activation workspace holds routed FP16 rows followed by their plan.
    const bool grouped = batch > 1 && !skipAbsent && !customActivation;
    const size_t middleElements = routeCount * cache.intermediate;
    const size_t capacity = middleElements + (grouped ? 2 * tma::RoutePlanInts(routes) : 0);
    if (capacity > INT_MAX) FailNvfp4E4M3MarlinAfterRepack("activation capacity exceeded", &cache);
    if (shared) {
        gateOutput.ToDevice(input.dataDevice, input.dataDeviceIds, false);
        activation.ToDevice(input.dataDevice, input.dataDeviceIds, false);
    }
    // Reserve for the larger of the FP16 gate/up and FP32 down results.
    for (auto *scratch : {&gateOutput, &activation}) {
        scratch->dataType = fastllm::FLOAT16;
        scratch->dataDevice = fastllm::CUDA;
        scratch->dataDeviceIds = input.dataDeviceIds;
    }
    gateOutput.Resize({routes, 2 * std::max(cache.hidden, cache.intermediate)});
    gateOutput.Allocate(false);
    activation.Resize({static_cast<int>(capacity)});
    activation.Allocate(false);
    if (!gateOutput.cudaData || !activation.cudaData) FailNvfp4E4M3MarlinAfterRepack("workspace allocation", &cache);

    int *plan = nullptr;
    const bool direct = floatInput && batch <= kNvfp4DirectDecodeMaxBatch && !skipAbsent && !customActivation;
    const bool convertInput = grouped && floatInput && !direct && routes <= tma::RouteChunk;
    if (grouped) {
        plan = reinterpret_cast<int *>(static_cast<half *>(activation.cudaData) + middleElements);
        // Convert small verification batches once while packing routes. The down projection
        // can reuse the same storage after the gate has consumed the FP16 input.
        const size_t vectors = convertInput ? size_t(batch) * cache.hidden / 4 : 0;
        auto pack = [&](auto threadsTag) {
            constexpr int threads = decltype(threadsTag)::value;
            const int blocks = 1 + (routes - 1) / tma::RouteChunk + (vectors + threads - 1) / threads;
            BuildTmaRoutePlan<threads><<<blocks, threads, 0, stream>>>(indices, plan, routes, cache.experts,
                static_cast<const float4 *>(input.cudaData), static_cast<half2 *>(gateOutput.cudaData), vectors);
        };
        if (routes <= 64) pack(std::integral_constant<int, 64>{});
        else pack(std::integral_constant<int, tma::RouteChunk>{});
    }
    // Match the existing FP32 decode path's activation rounding and FP32 down partials.
    const void *gateInput = convertInput ? gateOutput.cudaData : input.cudaData;
    tma::GateW4A16(weights, gateInput, floatInput && !convertInput, direct, indices, routes, topk, swigluLimit,
                   customActivation ? gateOutput.cudaData : activation.cudaData, !customActivation, plan, stream);
    if (customActivation) {
        fastllm::Data gateRows(fastllm::FLOAT16, {routes, 2 * cache.intermediate}, fastllm::CUDA, gateOutput.cudaData);
        fastllm::Data routing(fastllm::FLOAT32, {batch, topk}, fastllm::CUDA, const_cast<float *>(scores));
        gateRows.dataDeviceIds = routing.dataDeviceIds = input.dataDeviceIds;
        customActivation->Run(gateRows, routing, activation, routes, cache.intermediate);
    }
    tma::DownW4A16(weights, activation.cudaData, indices, customActivation ? nullptr : scores, routes,
                   static_cast<float *>(gateOutput.cudaData), direct, plan, stream);
    join();
    SumNvfp4FloatRows(static_cast<const float4 *>(gateOutput.cudaData), shared, sharedGate,
                      output, batch, topk, cache.hidden, stream);
    if (cudaPeekAtLastError() != cudaSuccess) FailNvfp4E4M3MarlinAfterRepack("W4A16 launch", &cache);
    return true;
}
#endif

static bool RunNvfp4E4M3MarlinMoe(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk, float swigluLimit,
        fastllm::MoeActivationPrecision precision = fastllm::MoeActivationPrecision::Preserve,
        bool groupedRows = false,
        const fastllm::CudaMoeActivation *customActivation = nullptr, bool skipAbsent = false,
        const void *shared = nullptr, bool bf16SharedOutput = false, const half *sharedGate = nullptr, int parallelJoinLayer = -1, bool block16Only = false, const std::function<void()> *beforeReduceHook = nullptr, bool fp16SharedOutput = false,
        fastllm::TpPrefillCombine *combine = nullptr) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        (input.dataType != fastllm::DataType::FLOAT16 &&
         input.dataType != fastllm::DataType::FLOAT32 &&
         input.dataType != fastllm::DataType::BFLOAT16) ||
        input.dims.size() != 2 || input.dims[0] != batch ||
        input.cudaData == nullptr || indices == nullptr || scores == nullptr ||
        batch <= 0 || topk <= 0 || topk > 16) {
        if (Nvfp4E4M3CompactFallbackUnavailable(weights, weightsBatch)) {
            FailNvfp4E4M3MarlinAfterRepack(
                "received an incompatible invocation");
        }
        return false;
    }
    bool bf16 = input.dataType == fastllm::DataType::BFLOAT16;
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr ||
        bf16 != (weights[2]->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED)) {
        if (Nvfp4E4M3CompactFallbackUnavailable(weights, weightsBatch))
            FailNvfp4E4M3MarlinAfterRepack("received an incompatible dtype");
        return false;
    }
    std::shared_ptr<Nvfp4E4M3MarlinLayerCache> cache =
        GetOrBuildNvfp4E4M3LayerCache(weights, weightsBatch);
    if (cache == nullptr || !cache->ready) {
        if (Nvfp4E4M3CompactFallbackUnavailable(weights, weightsBatch)) {
            FailNvfp4E4M3MarlinAfterRepack(
                "could not recover its canonical cache");
        }
        return false;
    }
    const bool isEp = (cache->epOwnerCount > 1);
    const int totalExperts = cache->experts * cache->epOwnerCount;
    if (input.dims[1] != cache->hidden || cache->device != FastllmCudaGetDevice() ||
        cache->bf16 != bf16 || weightsBatch != (totalExperts + 1) * 2) {
        FailNvfp4E4M3MarlinAfterRepack(
            "received an incompatible hidden size", cache.get());
    }

    cudaStream_t stream = cudaStreamPerThread;

    if (groupedRows && (!bf16 || batch < 2 || batch > 8)) return false;
    const auto outputType = bf16SharedOutput ? fastllm::BFLOAT16 :
        (fp16SharedOutput ? fastllm::FLOAT16 : ((shared || customActivation) ? fastllm::FLOAT32 : input.dataType));
#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
    if (cache->tmaLayout) {
        return RunTmaNvfp4Moe(*cache, input, output, gateOutput, activation, indices, scores, batch, topk,
            swigluLimit, customActivation, skipAbsent, shared, sharedGate, outputType, parallelJoinLayer, beforeReduceHook);
    }
#endif
    const int routes = batch * topk;
    const bool smallBatch = groupedRows || routes <= totalExperts * (bf16 ? 4 : 16);
    // Sparse prefill routing wastes rows in the 32-row tile. The 16x256x64
    // tile reduces padding and reuses each activation across more columns.
    // Each gate/up half must be 256-column aligned because it has its own
    // global scale; the down projection needs the same output alignment.
    // Keep the small-batch layout unchanged.
    const bool narrowPrefill = bf16 && !smallBatch &&
        routes <= cache->experts * 16 && cache->hidden % 256 == 0 &&
        cache->intermediate % 256 == 0;
    const bool sm75Prefill = !bf16 && !smallBatch && !customActivation && !skipAbsent &&
        batch >= 2048 && topk == 8 && cache->hidden == 2048 &&
        (cache->intermediate == 256 || (isEp && cache->intermediate == 512) || cache->sm75SplitKTailReady) &&
        FastllmCudaRuntimeArch() == 75;
    const bool useSplitKTail = sm75Prefill && cache->sm75SplitKTailReady;
    // The same storage is reused by the FP32-to-half fallback. Decide before choosing route tiles or input conversion.
    const size_t activationBytes = sizeof(half) * std::max(size_t(batch) * cache->hidden, size_t(routes) * cache->intermediate);
    const bool useSm120Fp4Prefill =
        cache->fp4PrefillMinBatch > 0 && batch >= cache->fp4PrefillMinBatch && !smallBatch &&
        !isEp && !bf16 && !groupedRows && !customActivation && !skipAbsent &&
        (cache->hidden % 128 == 0) && (cache->intermediate % 64 == 0) &&
        ((cache->intermediate * 2) % 128 == 0) &&
        fastllm::cuda::block16::supported() &&
        fastllm::cuda::block16::prefillFp4WorkspaceBytes(batch, topk, cache->hidden, cache->intermediate) <= activationBytes;
    if (shared && shared == output.cudaData) return false;
    const int fp4PrefillTileM = (routes > cache->experts * 48) ? 64 : 32;
    const int downBlock = useSm120Fp4Prefill ? fp4PrefillTileM : (smallBatch ? 8 : (narrowPrefill ? 16 : 32));
    // A full-width SM75 gate keeps its original 64-row padding for the split-K tail.
    const bool sameRouteTile = bf16 || (sm75Prefill && !useSplitKTail) || cache->intermediate % 128 != 0;
    const int gateBlock = (useSm120Fp4Prefill || sameRouteTile) ? downBlock : (smallBatch ? 8 : 64);
    AwqMarlinRouteStorage *routeStorage =
        EnsureNvfp4E4M3RuntimeCapacity(
            *cache, routes, smallBatch, gateBlock, downBlock);
    if (routeStorage == nullptr) {
        FailNvfp4E4M3MarlinAfterRepack(
            "route-buffer allocation", cache.get());
    }
    if (!smallBatch) {
        MarkRouteStorageIfCapturing(*routeStorage, cache->runtimeMutex, stream);
    }

    if (groupedRows || shared) {
        // Serial layer placement reuses scratch across GPUs. This direct
        // entry bypasses Executor's placement, so migrate before assigning
        // device metadata; otherwise an existing allocation stays on the
        // previous layer's GPU. Scratch contents need not be copied.
        gateOutput.ToDevice(input.dataDevice, input.dataDeviceIds, false);
        activation.ToDevice(input.dataDevice, input.dataDeviceIds, false);
        output.ToDevice(input.dataDevice, input.dataDeviceIds, false);
    }
    gateOutput.dataType = bf16 ? fastllm::DataType::BFLOAT16 : fastllm::DataType::FLOAT16;
    gateOutput.dataDevice = fastllm::DataDevice::CUDA;
    gateOutput.dataDeviceIds = input.dataDeviceIds;
    const bool useRow1Contig =
        !isEp && batch >= 1 && batch <= kNvfp4DirectDecodeMaxBatch && !bf16 && input.dataType == fastllm::DataType::FLOAT32 &&
        !customActivation && !skipAbsent && !groupedRows &&
        (cache->hidden % 256) == 0 && (cache->intermediate % 256) == 0 &&
        cache->hidden <= 8192 && cache->intermediate <= 4096 &&
        FastllmCudaRuntimeArch() >= 80;
    constexpr int contigGuSk = 16;
    constexpr int contigDnSk = 4;
    gateOutput.Resize(
        {useRow1Contig ? routes * contigDnSk : routes,
         useRow1Contig ? std::max(cache->hidden * 2, cache->intermediate * 2)
                       : std::max(cache->hidden, cache->intermediate * 2)});
    gateOutput.Allocate(false);
    activation.dataType = gateOutput.dataType;
    activation.dataDevice = fastllm::DataDevice::CUDA;
    activation.dataDeviceIds = input.dataDeviceIds;
    const int inputElements = batch * cache->hidden;
    const int activationElements = routes * cache->intermediate;
    const int activationNeed = useRow1Contig
        ? std::max(inputElements, routes * contigGuSk * cache->intermediate * 4)
        : std::max(inputElements, activationElements);
    activation.Resize({activationNeed});
    activation.Allocate(false);
    PrepareNvfp4MoeOutput(input, output, outputType);
    if (gateOutput.cudaData == nullptr || activation.cudaData == nullptr ||
        output.cudaData == nullptr) {
        FailNvfp4E4M3MarlinAfterRepack(
            "runtime buffer allocation", cache.get());
    }

    namespace native = fastllm::cuda::block16;
    // The input quantizer, routing prefix scan and SwiGLU each use one CTA.
    // Reserve space for static reductions within the default 48 KiB CTA limit.
    constexpr int64_t maxSharedItems = (48 * 1024 - 64) / sizeof(int);
    if (!isEp && !useRow1Contig && precision == fastllm::MoeActivationPrecision::AllowQuantized && !bf16 && !groupedRows &&
        outputType == input.dataType && !customActivation && (!shared || (!sharedGate && input.dataType == fastllm::FLOAT32)) &&
        !skipAbsent && smallBatch && !fastllm::kernels::bypassDepth &&
        batch > 1 && int64_t(routes) + cache->experts <= maxSharedItems &&
        std::max(cache->hidden, cache->intermediate) <= maxSharedItems && native::supported() &&
        native::workspaceBytes(batch, topk, cache->hidden, cache->intermediate) <= activation.GetBytes()) {
        native::Operation op{{cache->gateWeight, cache->gateScale, cache->gateGlobalScale},
                             {cache->downWeight, cache->downScale, cache->downGlobalScale},
                             {routeStorage->sortedTokenIds, routeStorage->gateExpertIds,
                              routeStorage->numTokensPadded, scores, batch, topk, cache->experts},
                             indices,
                             input.cudaData,
                             static_cast<half *>(gateOutput.cudaData),
                             activation.cudaData,
                             output.cudaData,
                             cache->hidden,
                             cache->intermediate,
                             input.dataType == fastllm::FLOAT32,
                             swigluLimit};
        const int selected = native::choose(op, [&] {
            fastllm::kernels::Bypass bypass;
            return RunNvfp4E4M3MarlinMoe(input, gateOutput, activation, output, weights, weightsBatch, indices,
                                         scores, batch, topk, swigluLimit);
        });
        if (selected > 0) {
            op.addend = shared;
            if (beforeReduceHook && *beforeReduceHook) {
                op.beforeReduce = *beforeReduceHook;
            } else if (parallelJoinLayer >= 0) {
                op.beforeReduce = [parallelJoinLayer] { FastllmCudaGraphMarkParallelJoin(parallelJoinLayer); };
            }
            native::execute(op, selected == 1 ? native::Arithmetic::W4A4 : native::Arithmetic::W4A8);
            return true;
        }
    }
    if (!useRow1Contig && block16Only) return false;

    if (useRow1Contig) {
        auto launchContig = [&](auto guSkTag, auto dnSkTag) {
            constexpr int WARPS = 4;
            constexpr int GU_SK = decltype(guSkTag)::value;
            constexpr int DN_SK = decltype(dnSkTag)::value;
            const dim3 guGrid((cache->intermediate * 2) / (64 * WARPS), routes, GU_SK);
            const dim3 downGrid(cache->hidden / (64 * WARPS), routes, DN_SK);
            const size_t guSmem = size_t(cache->hidden / GU_SK) * sizeof(half);
            const size_t downSmem = size_t(cache->intermediate / DN_SK) * sizeof(half);
            bool usedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                static thread_local int prevDev = -1;
                static thread_local bool pdlOk = false;
                const int dev = FastllmCudaGetDevice();
                if (dev != prevDev) {
                    cudaFuncAttributes a1{};
                    auto r1 = cudaFuncGetAttributes(&a1, Nvfp4Row1GateUpContigKernel<WARPS, GU_SK, true>);
                    pdlOk = (r1 == cudaSuccess && a1.binaryVersion >= 90 && a1.ptxVersion >= 90);
                    if (r1 != cudaSuccess) cudaGetLastError();
                    prevDev = dev;
                }
                if (pdlOk) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t c1{};
                    c1.gridDim = guGrid; c1.blockDim = dim3(WARPS * 32); c1.dynamicSmemBytes = guSmem;
                    c1.stream = stream; c1.attrs = &attr; c1.numAttrs = 1;
                    if (cudaLaunchKernelEx(&c1, Nvfp4Row1GateUpContigKernel<WARPS, GU_SK, true>,
                            static_cast<const float *>(input.cudaData),
                            cache->gateWeight, cache->gateScale, indices,
                            static_cast<float *>(activation.cudaData),
                            cache->intermediate * 2, cache->hidden, topk) == cudaSuccess) {
                        usedPdl = true;
                    }
                }
            }
#endif
            if (!usedPdl) {
                Nvfp4Row1GateUpContigKernel<WARPS, GU_SK, false><<<guGrid, WARPS * 32, guSmem, stream>>>(
                    static_cast<const float *>(input.cudaData),
                    cache->gateWeight, cache->gateScale, indices,
                    static_cast<float *>(activation.cudaData),
                    cache->intermediate * 2, cache->hidden, topk);
            }
            bool usedDownPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000

            if (usedPdl) {
                cudaLaunchAttribute dAttr{};
                dAttr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                dAttr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t c2{};
                c2.gridDim = downGrid; c2.blockDim = dim3(WARPS * 32); c2.dynamicSmemBytes = downSmem;
                c2.stream = stream; c2.attrs = &dAttr; c2.numAttrs = 1;
                if (cudaLaunchKernelEx(&c2, Nvfp4Row1DownContigFloatKernel<WARPS, GU_SK, DN_SK, true>,
                        static_cast<const float *>(activation.cudaData), cache->gateGlobalScale,
                        cache->downWeight, cache->downScale, cache->downGlobalScale,
                        indices, scores, static_cast<float *>(gateOutput.cudaData),
                        cache->hidden, cache->intermediate, swigluLimit) == cudaSuccess) {
                    usedDownPdl = true;
                }
            }
#endif
            if (!usedDownPdl) {
                Nvfp4Row1DownContigFloatKernel<WARPS, GU_SK, DN_SK, false><<<downGrid, WARPS * 32, downSmem, stream>>>(
                    static_cast<const float *>(activation.cudaData), cache->gateGlobalScale,
                    cache->downWeight, cache->downScale, cache->downGlobalScale,
                    indices, scores, static_cast<float *>(gateOutput.cudaData),
                    cache->hidden, cache->intermediate, swigluLimit);
            }
            if (cudaPeekAtLastError() != cudaSuccess) {
                FailNvfp4E4M3MarlinAfterRepack("small-batch NVFP4 MoE launch", cache.get());
            }
            if (beforeReduceHook && *beforeReduceHook) {
                (*beforeReduceHook)();
            } else if (parallelJoinLayer >= 0) {
                FastllmCudaGraphMarkParallelJoin(parallelJoinLayer);
            }
            SumNvfp4FloatRows(static_cast<const float4 *>(gateOutput.cudaData), shared, sharedGate,
                              output, batch, topk * DN_SK, cache->hidden, stream);
            if (cudaPeekAtLastError() != cudaSuccess) {
                FailNvfp4E4M3MarlinAfterRepack("small-batch NVFP4 MoE reduce launch", cache.get());
            }
        };
        launchContig(std::integral_constant<int, contigGuSk>{}, std::integral_constant<int, contigDnSk>{});
        return true;
    }

    constexpr int threads = 256;
    const bool sm75Decode = !bf16 && smallBatch && batch <= 32 && topk == 8 &&
        cache->hidden == 2048 && (cache->intermediate == 256 || cache->intermediate == 512) &&
        FastllmCudaRuntimeArch() == 75;
    // The routes are padded to gateBlock per expert and indexed in downBlock rows.
    const int sm75PrefillRowTiles = sm75Prefill
        ? (int64_t(routes) + int64_t(cache->experts) * (gateBlock - 1)) / downBlock : 0;
    const bool packDecodeRows = sm75Decode && batch == 4 && !skipAbsent && !isEp;
    const bool sm75GroupedRoutes = sm75Decode && !packDecodeRows && !groupedRows &&
        !skipAbsent && !isEp && batch >= 2 && routes <= 256 && gateBlock == 8 && downBlock == 8;
    const bool sm89 = !customActivation && !groupedRows && !skipAbsent && !isEp && topk == 8 &&
        (smallBatch ? cache->sm89Decode && (batch == 8 || batch == 32)
                    : cache->sm89Prefill && batch == 8192);
    const bool sm89Group = sm89 && batch == 8;
    const bool sm89Pair = sm89Group && swigluLimit == 0.f;
    const bool convertDecodeInput = packDecodeRows && input.dataType == fastllm::FLOAT32;
    const void *marlinInput = input.cudaData;
    if (input.dataType == fastllm::DataType::FLOAT32 && !convertDecodeInput && !useSm120Fp4Prefill) {
        // Paired SwiGLU writes activation directly. The otherwise unused
        // gate buffer holds the much smaller converted input until down.
        half *converted = static_cast<half *>(sm89Pair ? gateOutput.cudaData : activation.cudaData);
        FastllmCudaFloat2HalfKernel<<<
            (inputElements + threads - 1) / threads,
            threads, 0, stream>>>(
            (float *)input.cudaData, converted, inputElements);
        if (cudaPeekAtLastError() != cudaSuccess) {
            FailNvfp4E4M3MarlinAfterRepack(
                "input FP16 conversion launch", cache.get());
        }
        marlinInput = converted;
    }
    // Reuse weights across ordinary BF16 decode rows that select an expert
    // in common. The existing stable scatter preserves route order. Below
    // four rows its metadata overhead often outweighs the saved GEMM work;
    // exact verification retains the batch-1 tensor-core row layout.
    const bool groupedDecode = bf16 && batch >= 4 && batch <= 8 &&
        batch >= fastllm::FastllmCudaGetLinearExactBatchThreshold();
    const int32_t *sorted = routeStorage->sortedTokenIds, *padded = routeStorage->numTokensPadded;
    const int32_t *gateExperts = routeStorage->gateExpertIds, *downExperts = routeStorage->downExpertIds;
    if (packDecodeRows) {
        downExperts = gateExperts;
        const int blocks = 1 + (convertDecodeInput ? inputElements / (4 * 32) : 0);
        BuildDecodeMoeRows32<<<blocks, 32, 0, stream>>>(indices, routeStorage->sortedTokenIds,
            routeStorage->gateExpertIds, routeStorage->numTokensPadded, cache->experts,
            static_cast<const float *>(input.cudaData), static_cast<half *>(activation.cudaData));
        if (convertDecodeInput) marlinInput = activation.cudaData;
    } else if (sm75GroupedRoutes || sm89Group) {
        downExperts = gateExperts;
        if (routes <= 128) {
            BuildGroupedMoeRowsKernel<<<1, 128, 0, stream>>>(
                indices, routeStorage->sortedTokenIds, routeStorage->gateExpertIds,
                nullptr, routeStorage->numTokensPadded, routes, cache->experts);
        } else {
            BuildGroupedMoeRows256Kernel<<<1, 256, 0, stream>>>(
                indices, routeStorage->sortedTokenIds, routeStorage->gateExpertIds,
                nullptr, routeStorage->numTokensPadded, routes, cache->experts);
        }
    } else if (groupedRows) {
        BuildGroupedMoeRowsKernel<<<1, 128, 0, stream>>>(
            indices, routeStorage->sortedTokenIds, routeStorage->gateExpertIds,
            routeStorage->downExpertIds, routeStorage->numTokensPadded, routes, cache->experts);
    } else if (smallBatch && batch <= DirectMarlinRows::MaxRows &&
               topk <= DirectMarlinRows::MaxTopK && !groupedDecode && !skipAbsent && !isEp) {
        sorted = cache->directRows->tokens;
        padded = cache->directRows->padded + routes;
        gateExperts = downExperts = indices;
    } else {
        int32_t *histScratch = (!skipAbsent && gateOutput.cudaData != nullptr &&
            size_t(gateOutput.Count(0)) * gateOutput.unitSize >= size_t(kFastRouteHistBlocks) * cache->experts * sizeof(int32_t))
            ? static_cast<int32_t *>(gateOutput.cudaData) : nullptr;
        LaunchAwqMoeRouteMetadata(
            indices, cache->expertCounts, cache->expertStarts,
            routeStorage->sortedTokenIds,
            routeStorage->gateExpertIds, routeStorage->downExpertIds,
            routeStorage->numTokensPadded, routes, cache->experts,
            gateBlock, downBlock, stream, cache->epOwnerRank, cache->epOwnerCount, histScratch);
    }
    if (cudaPeekAtLastError() != cudaSuccess) {
        FailNvfp4E4M3MarlinAfterRepack(
            "route-metadata launch", cache.get());
    }

    if (useSm120Fp4Prefill) {
        if (!fastllm::cuda::block16::executePrefillFp4(
                {cache->gateWeight, cache->gateScale, cache->gateGlobalScale},
                {cache->downWeight, cache->downScale, cache->downGlobalScale},
                sorted, gateExperts, downExperts, padded, scores,
                input.cudaData, input.dataType == fastllm::DataType::FLOAT32,
                static_cast<half *>(gateOutput.cudaData), activation.cudaData,
                batch, topk, cache->experts, cache->hidden, cache->intermediate,
                fp4PrefillTileM, swigluLimit, stream)) {
            FailNvfp4E4M3MarlinAfterRepack("SM120 FP4 prefill launch", cache.get());
        }
    } else {
        // The activation visits every route. Define the gate rows omitted by
        // the local expert GEMM before it reads them.
        if (skipAbsent && cudaMemsetAsync(gateOutput.cudaData, 0,
                size_t(routes) * 2 * cache->intermediate * sizeof(half), stream) != cudaSuccess)
            FailNvfp4E4M3MarlinAfterRepack("local gate initialization", cache.get());
        const bool fuseGate = sm89Pair || (sm75Prefill && fp16SharedOutput && sharedGate && !isEp &&
            cache->intermediate == 256 && !useSplitKTail && swigluLimit == 0.f && marlinInput != activation.cudaData);
        if (!LaunchNvfp4E4M3MarlinMoe(
                true, smallBatch, marlinInput, cache->gateWeight,
                fuseGate ? activation.cudaData : gateOutput.cudaData, cache->temporaryOutput,
                cache->gateScale, cache->gateGlobalScale,
                sorted, gateExperts,
                padded, scores, topk, false,
                batch, cache->intermediate * 2, cache->hidden,
                cache->workspace, stream, cache->sms,
                bf16, narrowPrefill, batch == 1, groupedRows, sm75Decode,
                sm75PrefillRowTiles, downExperts, useSplitKTail, sm89, fuseGate)) {
            FailNvfp4E4M3MarlinAfterRepack(
                "gate/up Marlin launch", cache.get());
        }
        if (customActivation) {
            fastllm::Data routing(fastllm::FLOAT32, {batch, topk}, fastllm::CUDA, const_cast<float *>(scores));
            customActivation->Run(gateOutput, routing, activation, routes, cache->intermediate);
        } else if (bf16) {
            SwigluRowsKernel<<<(activationElements + threads - 1) / threads, threads, 0, stream>>>(
                (const __nv_bfloat16 *)gateOutput.cudaData, (__nv_bfloat16 *)activation.cudaData,
                routes, cache->intermediate, swigluLimit);
        } else if (isEp) {
            const int epSwigluThreads = (cache->intermediate % 8 == 0 && cache->intermediate / 8 <= 64) ? 64 : 128;
            SwigluRowsEpKernel<<<routes, epSwigluThreads, 0, stream>>>(
                (const half *)gateOutput.cudaData, (half *)activation.cudaData, indices,
                cache->epOwnerRank, cache->epOwnerCount, routes, cache->intermediate, swigluLimit);
        } else if (!fuseGate && (cache->intermediate & 7) == 0 &&
                   ((reinterpret_cast<uintptr_t>(gateOutput.cudaData) |
                     reinterpret_cast<uintptr_t>(activation.cudaData)) & 15u) == 0u) {
            const int vecsPerRow = cache->intermediate >> 3;
            const size_t totalVecs = size_t(routes) * vecsPerRow;
            SwigluRowsHalfVec8Kernel<<<(totalVecs + threads - 1) / threads, threads, 0, stream>>>(
                reinterpret_cast<const uint4 *>(gateOutput.cudaData),
                reinterpret_cast<uint4 *>(activation.cudaData),
                routes, vecsPerRow, swigluLimit);
        } else if (!fuseGate) {
            SwigluRowsKernel<<<
                (activationElements + threads - 1) / threads,
                threads, 0, stream>>>(
                (const half *)gateOutput.cudaData,
                (half *)activation.cudaData, routes, cache->intermediate, swigluLimit);
        }
        if (cudaPeekAtLastError() != cudaSuccess) {
            FailNvfp4E4M3MarlinAfterRepack("SwiGLU launch", cache.get());
        }

        if (!LaunchNvfp4E4M3MarlinMoe(
                false, smallBatch, activation.cudaData, cache->downWeight,
                gateOutput.cudaData, cache->temporaryOutput,
                cache->downScale, cache->downGlobalScale,
                sorted, downExperts,
                padded, scores, 1, !bf16 && !customActivation,
                routes, cache->hidden, cache->intermediate,
                cache->workspace, stream, cache->sms,
                bf16, narrowPrefill, batch == 1, groupedRows, sm75Decode,
                sm75PrefillRowTiles, downExperts, useSplitKTail, sm89)) {
            FailNvfp4E4M3MarlinAfterRepack(
                "down Marlin launch", cache.get());
        }
    }
    if (beforeReduceHook && *beforeReduceHook) {
        (*beforeReduceHook)();
    } else if (parallelJoinLayer >= 0) {
        FastllmCudaGraphMarkParallelJoin(parallelJoinLayer);
    }
    if (!isEp && shared && sharedGate && fp16SharedOutput && !bf16 && (cache->hidden & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(gateOutput.cudaData) |
          reinterpret_cast<uintptr_t>(shared) |
          reinterpret_cast<uintptr_t>(output.cudaData)) & 15u) == 0u) {
        const int vecsPerRow = cache->hidden >> 3;
        const int totalVecs = batch * vecsPerRow;
        if (combine && sm75Prefill && cache->intermediate == 256 && batch % 2 == 0) {
            const auto *rows = static_cast<const uint4 *>(gateOutput.cudaData);
            const auto *sharedRows = static_cast<const uint4 *>(shared);
            const int halfRows = batch / 2;
            *combine = [=](int part, const void *peer, void *dst) {
                const size_t offset = size_t(part) * halfRows * vecsPerRow;
                const int blocks = (halfRows * vecsPerRow + threads - 1) / threads;
                if (peer) {
                    SumAwqMoeRowsHalfVec8GatedSharedKernel<true><<<blocks, threads, 0, stream>>>(
                        rows + offset * topk, sharedRows + offset, sharedGate + part * halfRows,
                        static_cast<uint4 *>(dst), halfRows, topk, vecsPerRow, static_cast<const uint4 *>(peer));
                } else {
                    SumAwqMoeRowsHalfVec8GatedSharedKernel<false><<<blocks, threads, 0, stream>>>(
                        rows + offset * topk, sharedRows + offset, sharedGate + part * halfRows,
                        static_cast<uint4 *>(dst), halfRows, topk, vecsPerRow);
                }
                if (cudaPeekAtLastError() != cudaSuccess) FastllmCudaSetThreadError();
            };
            return true;
        }
        SumAwqMoeRowsHalfVec8GatedSharedKernel<<<
            (totalVecs + threads - 1) / threads,
            threads, 0, stream>>>(
            reinterpret_cast<const uint4 *>(gateOutput.cudaData),
            reinterpret_cast<const uint4 *>(shared),
            sharedGate,
            reinterpret_cast<uint4 *>(output.cudaData),
            batch, topk, vecsPerRow);
    } else if (shared) {
        const int vectors = cache->hidden / 4;
        auto finish = [&](auto *out) {
            const dim3 grid(batch, (vectors + threads - 1) / threads);
            auto launch = [&](auto *value) {
                if (isEp) {
                    SumMarlinRowsAddShared<std::remove_cv_t<std::remove_pointer_t<decltype(out)>>,
                                           std::remove_cv_t<std::remove_pointer_t<decltype(value)>>, false, true>
                        <<<grid, threads, 0, stream>>>(
                            static_cast<const ushort4 *>(gateOutput.cudaData), value, sharedGate, out,
                            topk, vectors, indices, cache->epOwnerRank, cache->epOwnerCount);
                } else {
                    SumMarlinRowsAddShared<<<grid, threads, 0, stream>>>(
                        static_cast<const ushort4 *>(gateOutput.cudaData), value, sharedGate, out, topk, vectors);
                }
            };
            if (sharedGate) launch(static_cast<const ushort4 *>(shared));
            else launch(static_cast<const float4 *>(shared));
        };
        if (bf16SharedOutput) finish(static_cast<ushort4 *>(output.cudaData));
        else if (fp16SharedOutput) finish(static_cast<Nvfp4Row1Half4Out *>(output.cudaData));
        else finish(static_cast<float4 *>(output.cudaData));
    } else if (isEp) {
        const int outputElements = batch * cache->hidden;
        if (output.dataType == fastllm::DataType::FLOAT32) {
            ReduceEpRowsKernel<half, float, false><<<(outputElements + threads - 1) / threads, threads, 0, stream>>>(
                (const half *)gateOutput.cudaData, indices, (float *)output.cudaData,
                batch, topk, cache->epOwnerRank, cache->epOwnerCount, cache->hidden);
        } else {
            ReduceEpRowsKernel<half, half, false><<<(outputElements + threads - 1) / threads, threads, 0, stream>>>(
                (const half *)gateOutput.cudaData, indices, (half *)output.cudaData,
                batch, topk, cache->epOwnerRank, cache->epOwnerCount, cache->hidden);
        }
    } else if (output.dataType == fastllm::DataType::FLOAT32) {
        const int outputElements = batch * cache->hidden;
        auto sum = skipAbsent ? SumAwqMoeRowsFloatKernel<half, true> : SumAwqMoeRowsFloatKernel<half>;
        sum<<<
            (outputElements + threads - 1) / threads,
            threads, 0, stream>>>(
            (const half *)gateOutput.cudaData,
            (float *)output.cudaData, batch, topk, cache->hidden, indices);
    } else if (bf16) {
        const int outputPairs = batch * (cache->hidden / 2);
        // Round the down GEMM once, then apply the FP32 router scores in slot order.
        SumAwqMoeRowsKernel<__nv_bfloat16, true><<<
            (outputPairs + threads - 1) / threads, threads, 0, stream>>>(
            (const __nv_bfloat16 *)gateOutput.cudaData, (__nv_bfloat16 *)output.cudaData,
            batch, topk, cache->hidden, scores);
    } else if ((cache->hidden & 7) == 0 &&
               ((reinterpret_cast<uintptr_t>(gateOutput.cudaData) |
                 reinterpret_cast<uintptr_t>(output.cudaData)) & 15u) == 0u) {
        const int vecsPerRow = cache->hidden >> 3;
        const int totalVecs = batch * vecsPerRow;
        SumAwqMoeRowsHalfVec8Kernel<<<
            (totalVecs + threads - 1) / threads,
            threads, 0, stream>>>(
            reinterpret_cast<const uint4 *>(gateOutput.cudaData),
            reinterpret_cast<uint4 *>(output.cudaData),
            batch, topk, vecsPerRow);
    } else {
        const int outputPairs = batch * (cache->hidden / 2);
        SumAwqMoeRowsKernel<<<
            (outputPairs + threads - 1) / threads,
            threads, 0, stream>>>(
            (const half *)gateOutput.cudaData,
            (half *)output.cudaData, batch, topk, cache->hidden);
    }
    if (cudaPeekAtLastError() != cudaSuccess) {
        FailNvfp4E4M3MarlinAfterRepack(
            "output-reduction launch", cache.get());
    }
    return true;
}

template <typename T>
static bool RunMarlinMoe(const fastllm::Data &input, fastllm::Data &w1,
                             fastllm::Data &output, fastllm::Data **weights,
                             int weightsBatch, const int32_t *globalIndices,
                             const float *scores, int topk, int ownerRank,
                             int ownerCount, bool deepSeekV41 = false,
                             float swigluLimit = 0.0f,
                             const fastllm::Data *prequantizedInput = nullptr,
                             const fastllm::Data *sharedPartial = nullptr,
                             fastllm::Data *joinedOutput = nullptr, int parallelJoinLayer = -1,
                             MarlinLayerCache *preparedRank = nullptr, uint8_t **expertTable = nullptr,
                             bool *tpReduced = nullptr, fastllm::Mxfp4MarlinNorm *norm = nullptr, bool routesReady = false,
                             const fastllm::Mxfp4MarlinSiTU *situ = nullptr, bool independentRouteTiles = false) {
    if (globalIndices == nullptr || scores == nullptr || topk <= 0 ||
        topk > 16 || ownerCount <= 0 ||
        input.dims.empty() || input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }
    // The in-tree MXFP4 instantiations intentionally cover DeepSeek V4's BF16
    // path only. Other data types retain the native compact-kernel fallback.
    if (!std::is_same<T, __nv_bfloat16>::value) {
        return false;
    }

    auto owner = preparedRank ? nullptr : GetOrBuildLayerCache(weights, weightsBatch, topk,
            deepSeekV41 ? MarlinLayerCache::kV41BatchRows : MarlinLayerCache::kSmallBatchRows);
    auto *cache = preparedRank ? preparedRank : owner.get();
    if (cache == nullptr || !cache->ready || input.dims.back() != cache->hidden) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = input.dataType;
    int rows = (int)(input.Count(0) / cache->hidden);
    if (rows <= 0 || (size_t)rows * cache->hidden != input.Count(0)) {
        return false;
    }
    struct PrefillScratch {
        void *storage = nullptr;
        size_t capacity = 0;
        int device = -1;
        fastllm::Data quantizedInput;
        ~PrefillScratch() {
            if (storage || quantizedInput.cudaData) {
                int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
                if (storage) FastllmCudaFree(storage);
                quantizedInput.FreeSpace();
                FastllmCudaSetDevice(previous);
            }
        }
    };
    // Every invocation on this worker uses the same per-thread CUDA stream.
    // Reuse bounded scratch in stream order across layers. This avoids repeated
    // allocation/event bookkeeping and the synchronous release fallback when
    // the general allocator supplies storage that cannot be deferred.
    static thread_local std::map<int, std::unique_ptr<PrefillScratch>> prefillScratchByDevice;
    auto prefillScratch = [&]() -> PrefillScratch & {
        auto &scratch = prefillScratchByDevice[cache->device];
        if (!scratch) {
            scratch = std::make_unique<PrefillScratch>();
            scratch->device = cache->device;
        }
        return *scratch;
    };
    const fastllm::Data *gemmInput = &input;
    // Reuse is optional; incompatible metadata must retain ordinary quantization.
    // The producer keeps the original BF16 tensor for Router and fallback paths.
    if (deepSeekV41 && prequantizedInput != nullptr && prequantizedInput->cudaData &&
        prequantizedInput->dataType == input.dataType && prequantizedInput->dims == input.dims &&
        prequantizedInput->dataDevice == input.dataDevice &&
        prequantizedInput->dataDeviceIds == input.dataDeviceIds) {
        gemmInput = prequantizedInput;
    } else if (deepSeekV41) {
        // The checkpoint requires W4A8, including the BF16 rounding before
        // quantizing the routed activation fed to the down projection.
        int bucket = 1;
        while (bucket < rows && bucket < MarlinLayerCache::kV41BatchRows) bucket *= 2;
        const bool decodeBuffer = rows <= MarlinLayerCache::kV41BatchRows;
        // Prefill layers execute in order on this worker's stream. Keeping a
        // full-batch activation per layer pins O(layers * rows * hidden) bytes
        // and fragments the serving arena. Reuse one buffer per worker/device;
        // graph-owned decode buckets retain their stable per-layer addresses.
        const bool sharedPrefill = !decodeBuffer && !FastllmCudaGraphIsCapturingFast();
        fastllm::Data &quantized = decodeBuffer ? cache->decodeQuantizedInputs[bucket] :
            sharedPrefill ? prefillScratch().quantizedInput : cache->quantizedInput;
        if (sharedPrefill && quantized.cudaData && quantized.expansionSize < input.Count(0))
            fastllm::ReleasePrefillTemporary(quantized);
        quantized.dataType = input.dataType;
        quantized.Resize(decodeBuffer ? std::vector<int>{bucket, cache->hidden} : input.dims);
        quantized.ToDevice(fastllm::DataDevice::CUDA, input.dataDeviceIds, false);
        quantized.Allocate(false);
        quantized.Resize(input.dims);
        if (!FastllmCudaDeepSeekV41QuantizeActivation(input, quantized)) return false;
        gemmInput = &quantized;
    }

    const bool groupedRows = expertTable || (rows > 1 &&
        (deepSeekV41 || rows <= MarlinLayerCache::kSmallBatchRows));
    int chunkRows = std::min(rows, cache->batchRows);
    int tileRows = 8;
    auto *sortedTokenIds = cache->sortedTokenIds;
    auto *expertIds = cache->expertIds;
    void *gateOutput = cache->gateOutput, *downOutput = cache->downOutput;
    float *temporaryOutput = cache->temporaryOutput;
    if ((deepSeekV41 || (situ && expertTable)) && rows >= 512 && !FastllmCudaGraphIsCapturingFast() &&
        PrepareMarlinMoePrefillKernel(cache->device, situ && expertTable)) {
        const int candidateRows = std::min(rows, situ ? 4096 : 2048);
        const int routes = candidateRows * topk;
        const size_t paddedRoutes = (size_t)routes + cache->experts * 31;
        auto align = [](size_t size) { return (size + 255) & ~size_t(255); };
        const size_t sortedBytes = align(paddedRoutes * sizeof(int32_t));
        const size_t expertBytes = align(((paddedRoutes + 31) / 32) * sizeof(int32_t));
        const size_t gateBytes = align((size_t)routes * cache->intermediate * 2 * sizeof(T));
        const size_t downBytes = align((size_t)routes * cache->hidden * sizeof(T));
        const size_t temporaryBytes = align((size_t)cache->sms * 4 * 32 * 256 * 2 * sizeof(float));
        const size_t bytes = sortedBytes + expertBytes + gateBytes + downBytes + temporaryBytes;
        if (bytes <= (size_t)512 * 1024 * 1024) {
            auto *scratch = &prefillScratch();
            if (scratch->capacity < bytes) {
                size_t freeMemory = 0, totalMemory = 0;
                void *replacement = nullptr;
                // Capacity failure is optional: keep the ordinary small-chunk
                // implementation when the device cannot reserve this buffer.
                if (cudaMemGetInfo(&freeMemory, &totalMemory) == cudaSuccess &&
                    freeMemory >= bytes + ((size_t)1 << 30) &&
                    FastllmCudaTryDirectMalloc(&replacement, bytes) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
                    if (scratch->storage) {
                        FastllmCudaSyncCurrentThreadStream();
                        FastllmCudaFree(scratch->storage);
                    }
                    scratch->storage = replacement;
                    scratch->capacity = bytes;
                }
            }
            if (scratch->capacity >= bytes) {
                auto *storage = (uint8_t *)scratch->storage;
                sortedTokenIds = (int32_t *)storage; storage += sortedBytes;
                expertIds = (int32_t *)storage; storage += expertBytes;
                gateOutput = storage; storage += gateBytes;
                downOutput = storage; storage += downBytes;
                temporaryOutput = (float *)storage;
                chunkRows = candidateRows;
                tileRows = 32;
            }
        }
    }
    const int scratchRoutes = groupedRows ? chunkRows * topk : topk;
    // Bound temporary storage while processing the batch in grouped chunks.
    // Flattened route ids retain the activation and reduction buffer layout.
    w1.Resize({scratchRoutes, cache->intermediate});
    w1.Allocate(false);
    const auto outputType = deepSeekV41 ? fastllm::DataType::FLOAT32 : input.dataType;
    if (output.dataType != outputType) {
        // Data::Allocate tracks element capacity, not allocated bytes. A caller
        // can round this reusable buffer to BF16 between MoE stages; widening
        // its dtype alone would retain that half-sized allocation and corrupt
        // neighboring CUDA buffers on the next FP32 reduction.
        output.FreeSpace();
    }
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = outputType;
    output.UpdateUnitSize();
    output.Resize(input.dims);
    output.Allocate(false);

    T *activation = (T *)w1.cudaData;
    void *finalOutput = output.cudaData;
    if (activation == nullptr || finalOutput == nullptr) {
        return false;
    }

    auto checkStage = [&](const char *stage) {
        cudaError_t state = cudaGetLastError();
        if (state != cudaSuccess) {
            std::fprintf(stderr,
                         "[FastLLM] Marlin MoE failed after %s on GPU "
                         "%d: %s\n",
                         stage, cache->device, cudaGetErrorString(state));
            std::fflush(stderr);
            return false;
        }
        return true;
    };
    int gateGroups = cache->hidden / 32;
    int downGroups = cache->intermediate / 32;
    constexpr int threads = 256;
    // Match the two configurations selected in the profiled vLLM TP8 decode
    // graph. Supplying them directly also removes launcher-side search in
    // eager execution.
    constexpr int gateThreadK = 128;
    constexpr int gateThreadN = 128;
    // Two resident CTAs reduce the long gate/up tail on Hopper decode. The
    // ordinary configuration remains the fallback for other architectures.
    const int gateBlocksPerSm = deepSeekV41 && cache->computeMajor == 9 &&
        (rows == 1 || rows >= 16) ? 2 : 1;
    constexpr int downThreadK = 64;
    constexpr int downThreadN = 128;
    constexpr int downBlocksPerSm = 3;

    auto applyActivation = [&](int routes, const float *routeScores) {
        if (deepSeekV41 && cache->intermediate % 32 == 0)
            return FastllmCudaDeepSeekV41BFloat16SwigluQuantized(gateOutput, activation,
                routes, cache->intermediate, swigluLimit, routeScores);
        const int count = routes * cache->intermediate;
        if (situ) {
            SwigluRowsKernel<T, true><<<(count + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
                (const T *)gateOutput, activation, routes, cache->intermediate, 0.0f, nullptr,
                situ->gateBeta, situ->linearBeta);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        SwigluRowsKernel<<<(count + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
            (const T *)gateOutput, activation, routes, cache->intermediate,
            deepSeekV41 ? swigluLimit : 0.0f, deepSeekV41 ? routeScores : nullptr);
        return !deepSeekV41 || FastllmCudaDeepSeekV41QuantizeActivation(w1, w1);
    };

    auto reduceRows = [&](const int32_t *indices, void *destination, int count) {
        int blocks = (count * cache->hidden + threads - 1) / threads;
        if (sharedPartial != nullptr) {
            // This marker makes the fused consumer depend on both producers
            // when the captured shared/routed branches are made parallel.
            if (parallelJoinLayer >= 0) FastllmCudaGraphMarkParallelJoin(parallelJoinLayer);
            ReduceEpRowsKernel<T, T, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
                (const T *)downOutput, indices, (T *)joinedOutput->cudaData,
                count, topk, ownerRank, ownerCount, cache->hidden,
                (const float *)sharedPartial->cudaData);
        } else if (deepSeekV41) {
            ReduceEpRowsKernel<T, float><<<blocks, threads, 0, cudaStreamPerThread>>>(
                (const T *)downOutput, indices, (float *)destination,
                count, topk, ownerRank, ownerCount, cache->hidden);
        } else if (situ && count >= 512 && ownerRank == 0 && ownerCount == 1 && topk == 10 &&
                   cache->hidden % 8 == 0 && reinterpret_cast<uintptr_t>(destination) % 16 == 0) {
            int packs = count * (cache->hidden / 8);
            SumTpRowsVectorKernel<T, 10><<<(packs + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
                (const T *)downOutput, indices, (T *)destination, count, cache->hidden);
        } else {
            ReduceEpRowsKernel<T><<<blocks, threads, 0, cudaStreamPerThread>>>(
                (const T *)downOutput, indices, (T *)destination,
                count, topk, ownerRank, ownerCount, cache->hidden);
        }
    };

    if (groupedRows) {
        for (int first = 0; first < rows; first += chunkRows) {
            const int count = std::min(chunkRows, rows - first);
            const int routes = count * topk;
            const int32_t *chunkIndices = globalIndices + (size_t)first * topk;
            const float *chunkScores = scores + (size_t)first * topk;
            const T *chunkInput = (const T *)gemmInput->cudaData + (size_t)first * cache->hidden;
            void *chunkOutput = (uint8_t *)finalOutput + (size_t)first * cache->hidden *
                (deepSeekV41 ? sizeof(float) : sizeof(T));
            w1.Resize({routes, cache->intermediate});
            // A rejected suffix may change how many experts share a compact tile.
            // Use one tile per route when the verifier needs prefix-independent accumulation.
            const bool compactRoutes = count > 1 && count <= 8 && tileRows == 8 && !independentRouteTiles;
            // Compact tiles use K=64 with the existing route-ordered reduction.
            // On H20, four CTAs per SM improve these two model-sized projections;
            // other architectures and shapes retain the general launch geometry.
            const bool h20Compact = deepSeekV41 && compactRoutes &&
                cache->computeMajor == 9 && cache->sms == 78 && cache->hidden == 5120 &&
                cache->intermediate == 2304;
            const bool foldMxfp4Bias = h20Compact && cache->foldMxfp4Bias;
            const bool fixedVerify = !situ && cache->fixedVerify && expertTable && routesReady &&
                count == 8 && compactRoutes && !deepSeekV41;
            if (compactRoutes) {
                if (!routesReady) {
                    BuildGroupedMoeRowsKernel<<<1, 128, 0, cudaStreamPerThread>>>(
                        chunkIndices, sortedTokenIds, expertIds, nullptr,
                        cache->numTokensPadded, routes, cache->experts, ownerRank, ownerCount);
                }
            } else if (tileRows == 32 || (deepSeekV41 && count >= 16)) {
                // Group local routes using the selected tile, including tail chunks.
                // Keep flattened route ids and their reduction order unchanged.
                LaunchAwqMoeRouteMetadata(chunkIndices, cache->expertCounts, cache->expertStarts,
                    sortedTokenIds, expertIds, nullptr,
                    cache->numTokensPadded, routes, cache->experts, tileRows, tileRows,
                    cudaStreamPerThread, ownerRank, ownerCount);
            } else {
                BuildEpMetadataRowsKernel<<<1, 64, 0, cudaStreamPerThread>>>(
                    chunkIndices, sortedTokenIds, expertIds, nullptr,
                    cache->numTokensPadded, count, topk, ownerRank, ownerCount, cache->experts);
            }
            if (!checkStage("grouped EP metadata")) {
                return false;
            }

            if (fixedVerify && cache->fusedVerify) {
                VerifyExpertsArgs args{reinterpret_cast<const int4 *>(chunkInput), expertTable, expertTable + cache->experts,
                    reinterpret_cast<int4 *>(gateOutput), reinterpret_cast<int4 *>(activation), reinterpret_cast<int4 *>(downOutput),
                    reinterpret_cast<int4 *>(temporaryOutput), sortedTokenIds, expertIds, cache->numTokensPadded, chunkScores, cache->workspace};
                void *params[] = {&args};
                fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::VerifyRouter);
                if (cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(FusedVerifyExpertsSm120),
                        cache->sms * 3, 128, params, kVerifySharedBytes, cudaStreamPerThread) != cudaSuccess ||
                    !checkStage("fused verification experts")) return false;
                fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::VerifyExperts);
            } else {
                if (!LaunchMarlinMoe(
                        chunkInput, cache->gateWeight, gateOutput,
                        temporaryOutput, cache->gateScale,
                        sortedTokenIds, expertIds,
                        cache->numTokensPadded, chunkScores, topk, false, gateGroups,
                        count, cache->intermediate * 2, cache->hidden,
                        cache->workspace, cudaStreamPerThread, expertTable || tileRows == 32 || compactRoutes ? 64 : gateThreadK,
                        gateThreadN, cache->sms, h20Compact ? 4 : tileRows == 32 ? 2 : gateBlocksPerSm, tileRows, foldMxfp4Bias, expertTable, fixedVerify ? 512 : 0) ||
                    !checkStage("grouped gate/up GEMM")) {
                    return false;
                }

                if (!applyActivation(routes, chunkScores) || !checkStage("grouped SwiGLU")) {
                    return false;
                }

                if (!LaunchMarlinMoe(
                        activation, cache->downWeight, downOutput,
                        temporaryOutput, cache->downScale,
                        sortedTokenIds, expertIds,
                        cache->numTokensPadded, chunkScores, 1, !deepSeekV41, downGroups,
                        routes, cache->hidden, cache->intermediate,
                        cache->workspace, cudaStreamPerThread, downThreadK,
                        downThreadN, cache->sms, h20Compact ? 4 : tileRows == 32 ? 2 : downBlocksPerSm, tileRows, foldMxfp4Bias,
                        expertTable ? expertTable + cache->experts : nullptr, fixedVerify ? 4096 : 0) ||
                    !checkStage("grouped down GEMM")) {
                    return false;
                }
            }

            if (norm && tpReduced && ownerRank == 0 && ownerCount == 1 && count == rows &&
                FastllmCudaCustomAllReduceExpertRowsNorm(downOutput, chunkIndices, chunkOutput,
                    rows, cache->hidden, topk, cache->device, norm->hidden.cudaData,
                    static_cast<const float *>(norm->gamma.cudaData), norm->output.cudaData, norm->eps,
                    norm->next, norm->feature, norm->featureStride)) {
                norm->ready = *tpReduced = true;
            } else if (tpReduced && ownerRank == 0 && ownerCount == 1 && count == rows &&
                FastllmCudaCustomAllReduceExpertRows(downOutput, chunkIndices, chunkOutput,
                    rows, cache->hidden, topk, cache->device)) {
                *tpReduced = true;
            } else {
                reduceRows(chunkIndices, chunkOutput, count);
            }
            if (!checkStage("grouped EP row reduction")) return false;
        }
        return true;
    }

    for (int row = 0; row < rows; ++row) {
        const T *rowInput = (const T *)gemmInput->cudaData +
                            (size_t)row * cache->hidden;
        const int32_t *rowIndices = globalIndices + (size_t)row * topk;
        const float *rowScores = scores + (size_t)row * topk;
        void *rowOutput = (uint8_t *)finalOutput + (size_t)row * cache->hidden *
            (deepSeekV41 ? sizeof(float) : sizeof(T));

        BuildEpMetadataKernel<<<1, 1, 0, cudaStreamPerThread>>>(
            rowIndices, cache->sortedTokenIds, cache->expertIds,
            cache->numTokensPadded, topk, ownerRank, ownerCount,
            cache->experts);
        if (!checkStage("EP metadata")) {
            return false;
        }

        if (!LaunchMarlinMoe(
            rowInput, cache->gateWeight, cache->gateOutput,
            cache->temporaryOutput, cache->gateScale,
            cache->sortedTokenIds, cache->expertIds, cache->numTokensPadded,
            rowScores, topk, false, gateGroups, 1,
            cache->intermediate * 2, cache->hidden, cache->workspace,
            cudaStreamPerThread, gateThreadK, gateThreadN, cache->sms,
            gateBlocksPerSm)) {
            std::fprintf(stderr,
                         "[FastLLM] Marlin MoE gate/up launch configuration "
                         "is invalid on GPU %d.\n",
                         cache->device);
            std::fflush(stderr);
            return false;
        }
        if (!checkStage("gate/up GEMM")) {
            return false;
        }

        if (!applyActivation(topk, rowScores) || !checkStage("SwiGLU")) {
            return false;
        }

        if (!LaunchMarlinMoe(
            activation, cache->downWeight, cache->downOutput,
            cache->temporaryOutput, cache->downScale,
            cache->sortedTokenIds, cache->expertIds, cache->numTokensPadded,
            rowScores, 1, !deepSeekV41, downGroups, topk, cache->hidden,
            cache->intermediate, cache->workspace, cudaStreamPerThread,
            downThreadK, downThreadN, cache->sms, downBlocksPerSm)) {
            std::fprintf(stderr,
                         "[FastLLM] Marlin MoE down launch configuration is "
                         "invalid on GPU %d.\n",
                         cache->device);
            std::fflush(stderr);
            return false;
        }
        if (!checkStage("down GEMM")) {
            return false;
        }

        reduceRows(rowIndices, rowOutput, 1);
        if (!checkStage("EP row reduction")) {
            return false;
        }

        // Every metadata update and Marlin launch above is submitted to the
        // same per-thread stream. CUDA stream ordering therefore protects the
        // reused scratch from the next row without a host synchronization.
        // Keeping this loop asynchronous is also required when verification
        // (typically eight rows for DSpark-7) is captured into a CUDA graph.
    }
    return true;
}

}  // namespace fastllm_marlin_moe

namespace fastllm {
using fastllm_marlin_moe::MarlinLayerCache;

struct Mxfp4MarlinRank {
    MarlinLayerCache scratch;
    uint8_t **table = nullptr;
    std::vector<std::pair<void *, bool>> owned;
    std::vector<bool> moeLayers;
    unsigned *routeTicket = nullptr;

    ~Mxfp4MarlinRank() {
        if (scratch.device < 0) return;
        int previous = FastllmCudaGetDevice();
        FastllmCudaSetDevice(scratch.device);
        fastllm_marlin_moe::ReleaseDirect(table);
        for (auto &allocation : owned) {
            if (allocation.second) FastllmCudaDirectFree(allocation.first);
            else FastllmCudaFree(allocation.first);
        }
        FastllmCudaSetDevice(previous);
    }
};

std::shared_ptr<Mxfp4MarlinRank> PrepareMxfp4MarlinRank(int device,
        const std::vector<std::vector<Data *>> &layers, int hidden, int experts, int topk) {
    using namespace fastllm_marlin_moe;
#ifdef CUDA_NO_TENSOR_CORE
    return {};
#endif
    const int arch = FastllmCudaRuntimeArch();
    if (arch < 80 || hidden <= 0 || hidden % 128 ||
        experts <= 0 || topk <= 0 || topk > std::min(experts, 16)) return {};
    int inter = 0;
    std::set<void *> unique;
    std::vector<uint8_t *> pointers(layers.size() * 2 * experts, nullptr);
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        const auto &ws = layers[layer];
        if (ws.empty()) continue;
        if (ws.size() != 2u * (experts + 1) || ws[0] || ws[1] || !ws[3] || ws[3]->dims.size() != 2) return {};
        if (!inter) inter = ws[3]->dims[1];
        if (inter <= 0 || inter % 128 || inter > INT_MAX / (2LL * hidden)) return {};
        for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
            const Data *w = ws[2 + 2 * e + part];
            if (!ValidateWeight(w, part ? hidden : 2 * inter, part ? inter : hidden, false) ||
                w->dataDevice != CUDA || w->dataDeviceIds != std::vector<int>{device} ||
                w->isFake || w->cudaDataBorrowed || w->IsRepacked || w->cudaNativeNvfp4Layout ||
                !w->extraCudaData.empty() || !w->extraCudaHalfData.empty() ||
                !unique.insert(w->cudaData).second) return {};
            pointers[(layer * 2 + part) * experts + e] = (uint8_t *)w->cudaData;
        }
    }
    if (!inter) return {};
    const int smem = GetMarlinMoeSharedMemorySize(64, 128);
    int threads = 0, sms = 0;
    auto kernel = GetMarlinMoeKernel(64, 128, threads, 8, false, true);
    cudaFuncAttributes image{};
    if (!kernel || cudaFuncGetAttributes(&image, kernel) != cudaSuccess ||
        (image.ptxVersion ? image.ptxVersion : image.binaryVersion) < 80 ||
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) {
        cudaGetLastError();
        return {};
    }
    auto rank = std::make_shared<Mxfp4MarlinRank>();
    auto &s = rank->scratch;
    s.device = device; s.computeMajor = arch / 10; s.sms = sms;
    if (arch == 120 && hidden == 4096 && inter == 256 && topk == 8) {
        s.fixedVerify = cudaFuncSetAttribute(IndexedMxfp4Kernel<512>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
            cudaFuncSetAttribute(IndexedMxfp4Kernel<4096>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess;
        int cooperative = 0, resident = 0;
        cudaFuncAttributes fusedImage{};
        s.fusedVerify = s.fixedVerify &&
            cudaFuncGetAttributes(&fusedImage, FusedVerifyExpertsSm120) == cudaSuccess &&
            (fusedImage.ptxVersion ? fusedImage.ptxVersion : fusedImage.binaryVersion) >= 120 &&
            cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device) == cudaSuccess && cooperative &&
            cudaFuncSetAttribute(FusedVerifyExpertsSm120, cudaFuncAttributeMaxDynamicSharedMemorySize, kVerifySharedBytes) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, FusedVerifyExpertsSm120, 128, kVerifySharedBytes) == cudaSuccess && resident >= 3;
        if (!s.fusedVerify) cudaGetLastError();
    }
    s.hidden = hidden; s.intermediate = inter; s.experts = experts; s.topk = topk;
    rank->owned.reserve(unique.size());
    for (const auto &ws : layers) rank->moeLayers.push_back(!ws.empty());
    rank->table = (uint8_t **)TryAllocateMarlinStorage(pointers.size() * sizeof(uint8_t *) + sizeof(unsigned));
    if (rank->table) rank->routeTicket = reinterpret_cast<unsigned *>(rank->table + pointers.size());
    if (!rank->table || !AllocateMarlinMoeScratch(s, size_t(hidden) * inter) ||
        cudaMemsetAsync(rank->routeTicket, 0, sizeof(unsigned), cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(rank->table, pointers.data(), pointers.size() * sizeof(uint8_t *),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
        cudaMemsetAsync(s.workspace, 0, (size_t(sms) * 4 + (s.fusedVerify ? fastllm_marlin_verify::kExtraLocks : 0)) * sizeof(int), cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return {};
    return rank;
}

void PackMxfp4MarlinRank(Mxfp4MarlinRank &rank, const std::vector<std::vector<Data *>> &layers) {
    using namespace fastllm_marlin_moe;
    auto *scratch = reinterpret_cast<uint32_t *>(rank.scratch.temporaryOutput);
    auto stream = cudaStreamPerThread;
    for (const auto &ws : layers) for (size_t slot = 2; slot < ws.size(); ++slot) {
        auto &w = *ws[slot];
        const int n = w.dims[0], k = w.dims[1];
        const int words = n * (k / 8), scales = n * (k / 32);
        auto *q = static_cast<uint32_t *>(w.cudaData);
        auto *scale = reinterpret_cast<uint8_t *>(q + words);
        // The rank's existing reduction workspace stages one permutation at a time.
        // Both the packed matrix and its permuted scales land at their original addresses.
        TransposePackedMarlinWordsKernel<<<(words + 255) / 256, 256, 0, stream>>>(q, scratch, n, k / 8);
        if (cudaGetLastError() != cudaSuccess || !FastllmCudaGptqMarlinRepackStream(scratch, q, k, n, stream))
            throw std::runtime_error("Failed to repack MXFP4 TP weights in place.");
        PermuteMarlinE8M0ScalesKernel<<<(scales + 255) / 256, 256, 0, stream>>>(scale, (uint8_t *)scratch, n, k / 32);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(scale, scratch, scales, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            throw std::runtime_error("Failed to permute MXFP4 TP scales in place.");
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("MXFP4 TP weight repack failed.");
    for (const auto &ws : layers) for (size_t slot = 2; slot < ws.size(); ++slot) {
        Data &w = *ws[slot];
        rank.owned.emplace_back(w.cudaData, w.directMemory);
        w.cudaData = nullptr;
        w.FreeSpace();
    }
    rank.scratch.ready = true;
}

void Mxfp4MarlinNorm::BindOutputs(const Data &input, Data *featureTensor, int featureIndex, int featureCount) {
    auto allocate = [&](Data &target) {
        target.dataType = BFLOAT16;
        target.UpdateUnitSize();
        target.Resize(hidden.dims);
        target.ToDevice(hidden.dataDevice, hidden.dataDeviceIds, false);
        target.Allocate(false);
    };
    // Marlin reads its input as a matrix through the last GEMM.
    if (&output != &input) allocate(output);
    if (!featureTensor) return;
    const int width = hidden.dims.back();
    if (featureCount == 0) allocate(*featureTensor);
    feature = static_cast<uint16_t *>(featureTensor->cudaData) + size_t(featureIndex) * width;
    featureStride = std::max(featureCount, 1) * width;
}

static void PrepareMarlinRouteOutputs(Data &ids, Data &scores, const std::vector<int> &devices) {
    for (Data *out : {&ids, &scores}) {
        out->dataType = out == &ids ? INT32 : FLOAT32;
        out->UpdateUnitSize();
        out->Resize({8, 8});
        out->ToDevice(CUDA, devices, false);
        out->Allocate(false);
    }
}

bool Mxfp4MarlinRouter::Project(const Data &input, const Data &weight, const Data *hidden,
                                const Data *gamma, float eps) const {
    if (!rank || topk != 8 || input.dims.empty() || input.dims.back() <= 0 ||
        int(input.Count(0) / input.dims.back()) >= FastllmCudaGetLinearExactBatchThreshold()) return false;
    auto &s = rank->scratch;
    if (!s.ready || s.computeMajor != 12 || s.hidden != 4096 || s.experts != 256 || s.topk != 8 ||
        s.batchRows < 8 || s.intermediate < 128 || input.dataType != BFLOAT16 || input.dims.empty() ||
        input.dims.back() != 4096 || input.Count(0) != 8 * 4096 ||
        weight.dataType != FLOAT32 || weight.dims != std::vector<int>{256, 4096} ||
        bias.dataType != FLOAT32 || bias.Count(0) != 256) return false;
    for (const Data *v : {&input, &weight, &bias}) {
        if (!v->cudaData || v->dataDevice != CUDA || v->dataDeviceIds != std::vector<int>{s.device} ||
            v->dims.size() != v->strides.size()) return false;
        size_t stride = 1;
        for (size_t axis = v->dims.size(); axis-- > 0;) {
            if (v->strides[axis] != stride) return false;
            stride *= v->dims[axis];
        }
    }
    PrepareMarlinRouteOutputs(ids, scores, input.dataDeviceIds);
    const bool useSm120 = s.fusedVerify && !(reinterpret_cast<uintptr_t>(input.cudaData) & 3) &&
                          !(reinterpret_cast<uintptr_t>(weight.cudaData) & 7);
    if (hidden) {
        if (!useSm120 || !gamma || hidden->dataType != BFLOAT16 || hidden->Count(0) != input.Count(0) ||
            gamma->dataType != FLOAT32 || gamma->Count(0) != 4096 || !hidden->cudaData || !gamma->cudaData ||
            hidden->dataDeviceIds != input.dataDeviceIds || gamma->dataDeviceIds != input.dataDeviceIds) return false;
        const bool wait = fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::SwaOutput);
        auto kernel = wait ? fastllm_marlin_moe::NormRowsMarlinVerifyRoutes<true> :
                             fastllm_marlin_moe::NormRowsMarlinVerifyRoutes<false>;
        const dim3 grid(256 / fastllm_marlin_moe::VerifyRouterExperts, 8 / fastllm_marlin_moe::VerifyRouterRows);
        kernel<<<grid, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(hidden->cudaData), static_cast<const float *>(gamma->cudaData),
            static_cast<__nv_bfloat16 *>(input.cudaData), eps, static_cast<const float *>(weight.cudaData),
            static_cast<float *>(s.gateOutput), static_cast<const float *>(bias.cudaData),
            static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData),
            s.sortedTokenIds, s.expertIds, s.numTokensPadded, rank->routeTicket, normalize, scale,
            fastllm_marlin_verify::ExpertStates(s.workspace, s.sms));
    } else {
        auto kernel = useSm120 ? fastllm_marlin_moe::ProjectMarlinVerifyRoutesSm120 :
                                 fastllm_marlin_moe::ProjectGroupedMarlinRoutes;
        kernel<<<256, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData), static_cast<const float *>(weight.cudaData),
            static_cast<float *>(s.gateOutput), static_cast<const float *>(bias.cudaData),
            static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData),
            s.sortedTokenIds, s.expertIds, s.numTokensPadded, rank->routeTicket, normalize, scale,
            s.fusedVerify ? fastllm_marlin_verify::ExpertStates(s.workspace, s.sms) : nullptr);
    }
    if (useSm120) fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::VerifyRouter);
    return cudaGetLastError() == cudaSuccess;
}

bool Mxfp4MarlinRouter::Select(const Data &probs) const {
    if (!rank || topk != 8) return false;
    auto &s = rank->scratch;
    if (!s.ready || s.batchRows < 8 || s.topk != 8 || s.experts != 256 || s.computeMajor != 12 ||
        probs.dataType != FLOAT32 || probs.dims.empty() || probs.dims.back() != 256 ||
        probs.Count(0) != 8 * 256 || probs.dataDevice != CUDA || probs.dataDeviceIds != std::vector<int>{s.device} ||
        bias.dataType != FLOAT32 || bias.Count(0) != 256 || bias.dataDevice != CUDA ||
        bias.dataDeviceIds != probs.dataDeviceIds || !bias.cudaData || !probs.cudaData) return false;
    PrepareMarlinRouteOutputs(ids, scores, probs.dataDeviceIds);
    fastllm_marlin_moe::SelectGroupedMarlinRoutes<<<1, 128, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(probs.cudaData), static_cast<const float *>(bias.cudaData),
        static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData),
        s.sortedTokenIds, s.expertIds, s.numTokensPadded, normalize, scale,
        s.fusedVerify ? fastllm_marlin_verify::ExpertStates(s.workspace, s.sms) : nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool RunMxfp4MarlinTP(Mxfp4MarlinRank &rank, int layer, const Data &input,
        const Data &ids, const Data &scores, Data &activation, Data &output, bool *tpReduced, Mxfp4MarlinNorm *norm, bool routesReady, const Mxfp4MarlinSiTU *situ, bool independentRouteTiles) {
    if (tpReduced) *tpReduced = false;
    auto &s = rank.scratch;
    if (layer < 0 || size_t(layer) >= rank.moeLayers.size() || !rank.moeLayers[layer] ||
        input.dataType != BFLOAT16 || input.dims.size() != 2 || ids.dataType != INT32 ||
        ids.dataDevice != CUDA || scores.dataDevice != CUDA || input.dataDeviceIds != ids.dataDeviceIds ||
        input.dataDeviceIds != scores.dataDeviceIds || input.dataDeviceIds.size() != 1 || input.dataDeviceIds[0] != s.device ||
        scores.dataType != FLOAT32 || ids.dims.size() != 2 || ids.dims[0] != input.dims[0] ||
        ids.dims[1] != s.topk || scores.dims != ids.dims) return false;
    return fastllm_marlin_moe::RunMarlinMoe<__nv_bfloat16>(input, activation, output, nullptr, 0,
        (const int32_t *)ids.cudaData, (const float *)scores.cudaData, s.topk, 0, 1, false, 0.0f,
        nullptr, nullptr, nullptr, -1, &s, rank.table + size_t(layer) * 2 * s.experts, tpReduced, norm, routesReady, situ, independentRouteTiles);
}
}

bool FastllmCudaNVFP4E4M3GroupedMoeSupported(int device) {
#ifdef CUDA_NO_TENSOR_CORE
    (void)device;
    return false;
#else
    static std::mutex cacheMutex;
    static std::map<int, bool> cache;
    std::lock_guard<std::mutex> lock(cacheMutex);
    auto cached = cache.find(device);
    if (cached != cache.end()) {
        return cached->second;
    }

    int previousDevice = -1;
    const bool havePrevious = cudaGetDevice(&previousDevice) == cudaSuccess;
    bool supported = device >= 0 &&
        cudaSetDevice(device) == cudaSuccess &&
        fastllm_marlin_moe::PrepareNvfp4E4M3MarlinMoeKernels(device);
    if (havePrevious && previousDevice != device) {
        cudaSetDevice(previousDevice);
    }
    cache[device] = supported;
    return supported;
#endif
}

int FastllmCudaNvfp4ExpertShardAlignment(const std::vector<int> &devices) {
    static thread_local std::map<std::vector<int>, int> alignment;
    auto found = alignment.find(devices);
    if (found != alignment.end())
        return found->second;
    const int previous = FastllmCudaGetDevice();
    int unit = devices.empty() ? 128 : 64;
    for (int device : devices) {
        FastllmCudaSetDevice(device);
        if (!fastllm::cuda::block16::supported() || !fastllm_marlin_moe::PrepareNvfp4K64Decode(device)) {
            unit = 128;
            break;
        }
    }
    FastllmCudaSetDevice(previous);
    alignment[devices] = unit;
    return unit;
}

namespace fastllm::cuda::nvfp4_tma_moe {
#ifndef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
bool SupportsResident(int, int, int, int) { return false; }
#endif

bool BindResident(const Data &key, const WeightsView &weights) {
    using namespace fastllm_marlin_moe;
    const int device = FastllmCudaGetDevice();
    if (!key.cudaDataBorrowed || key.dataType != NVFP4_BLOCK_16_E4M3 || !weights.records.slots ||
        weights.records.count < weights.experts || weights.records.keyStride < 1 ||
        !SupportsResident(device, weights.hidden, weights.intermediate, weights.experts)) return false;
    auto cache = std::make_shared<Nvfp4E4M3MarlinLayerCache>();
    if (cudaDeviceGetAttribute(&cache->sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cache->sms <= 0) return false;
    cache->borrowed = weights;
    cache->device = device;
    cache->hidden = weights.hidden;
    cache->intermediate = weights.intermediate;
    cache->experts = weights.experts;
    cache->tmaLayout = cache->ready = true;
    std::lock_guard<std::mutex> lock(Nvfp4E4M3LayerCacheRegistryMutex());
    return Nvfp4E4M3LayerCacheRegistry().emplace(&key, std::move(cache)).second;
}
} // namespace fastllm::cuda::nvfp4_tma_moe

bool FastllmCudaPrepareNVFP4E4M3Moe(fastllm::Data **weights, int weightsBatch) {
    return fastllm_marlin_moe::GetOrBuildNvfp4E4M3LayerCache(
        weights, weightsBatch) != nullptr;
}

void FastllmCudaReleaseMergeMOEVllmMarlinCache(
        const fastllm::Data *layerKey) {
    fastllm_marlin_moe::ReleaseLayerCache(layerKey);
    fastllm_marlin_moe::ReleaseAwqLayerCache(layerKey);
    fastllm_marlin_moe::ReleaseNvfp4E4M3LayerCache(layerKey);
}

bool FastllmCudaHalfMergeMOEInt4GroupMarlinIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk) {
    return fastllm_marlin_moe::RunAwqMarlinMoe(
        input, gateOutput, activation, output, weights, weightsBatch,
        indices, scores, batch, topk);
}

bool FastllmCudaCanTryNvfp4MoeAddShared(
        const fastllm::Data &input, fastllm::Data **weights, int count) {
    using namespace fastllm;
    constexpr int maxRows = 64;
    if (input.dataType != FLOAT32 || input.dataDevice != CUDA || !input.cudaData ||
        input.multiDeviceData || input.dims.size() != 2 ||
        input.dims[0] < 1 || input.dims[0] > maxRows ||
        input.strides.size() != 2 || input.strides[1] != 1 ||
        input.strides[0] != size_t(input.dims[1]) ||
        count < 4 || !weights || !weights[2] || weights[2]->dataType != NVFP4_BLOCK_16_E4M3 ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        weights[2]->dataDeviceIds != input.dataDeviceIds) return false;
    if (input.dims[0] > 1 && !fastllm::cuda::block16::supported()) return false;
    return true;
}

bool FastllmCudaTryBlock16MoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data &gateUp, fastllm::Data &middle,
        fastllm::Data **weights, int count, int parallelJoinLayer,
        const std::function<void()> *beforeReduceHook) {
    using namespace fastllm;
    if (!FastllmCudaCanTryNvfp4MoeAddShared(input, weights, count) ||
        shared.dataType != FLOAT32 || shared.dims != input.dims ||
        index.dims.size() != 2 || score.dims != index.dims || index.dims[0] != input.dims[0] ||
        index.dims[1] <= 0 || index.dims[1] > 16 || index.dataType != INT32 || score.dataType != FLOAT32) return false;
    for (const Data *tensor : {&input, &index, &score, &shared}) {
        if (tensor->dataDevice != CUDA || !tensor->cudaData || tensor->multiDeviceData ||
            tensor->dataDeviceIds != input.dataDeviceIds || tensor->strides.size() != 2 ||
            tensor->strides[1] != 1 || tensor->strides[0] != size_t(tensor->dims[1])) return false;
    }
    if (&output == &gateUp || &output == &middle || &gateUp == &middle) return false;
    for (const Data *dest : {&output, &gateUp, &middle}) {
        if (dest->isFake || dest->multiDeviceData) return false;
        for (const Data *source : {&input, &index, &score, &shared})
            if (dest == source || (dest->cudaData && dest->cudaData == source->cudaData)) return false;
    }
    const bool block16Only = (input.dims[0] > 1);
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(
        input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
        input.dims[0], index.dims[1], 0.f, fastllm::MoeActivationPrecision::AllowQuantized,
        false, nullptr, false, shared.cudaData, false, nullptr, parallelJoinLayer, block16Only, beforeReduceHook);
}

bool FastllmCudaTryBlock16MoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data &gateUp, fastllm::Data &middle,
        fastllm::Data **weights, int count, int parallelJoinLayer) {
    return FastllmCudaTryBlock16MoeAddShared(
        input, index, score, shared, output, gateUp, middle, weights, count, parallelJoinLayer, nullptr);
}

bool FastllmCudaTryMarlinPrefillAddSharedTyped(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, fastllm::DataType outputType,
        const fastllm::Data *sharedGate) {
    return FastllmCudaTryMarlinPrefillCombineRows(input, index, score, shared, output, gateUp,
        middle, weights, count, outputType, sharedGate, nullptr);
}

bool FastllmCudaTryMarlinPrefillCombineRows(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, fastllm::DataType outputType,
        const fastllm::Data *sharedGate, fastllm::TpPrefillCombine *combine) {
    using namespace fastllm;
    if (outputType != FLOAT32 && outputType != FLOAT16 && outputType != BFLOAT16) return false;
    if (index.dims.size() != 2 || !FastllmCudaCanShareMarlinPrefillInput(weights, count, index.Count(0)) ||
        (input.dataType != FLOAT32 && input.dataType != FLOAT16) ||
        shared.dataType != (sharedGate ? FLOAT16 : FLOAT32) || input.dims.size() != 2 || shared.dims != input.dims ||
        index.dataType != INT32 || score.dataType != FLOAT32 || index.dims != score.dims ||
        index.dims[0] != input.dims[0] || index.dims[1] <= 0 ||
        index.dims[1] > 16 || input.dims[1] % 4 || input.dataDeviceIds.size() != 1 ||
        input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        weights[2]->dataDeviceIds != input.dataDeviceIds ||
        (uintptr_t(shared.cudaData) % alignof(float4)) || FastllmCudaGraphIsCapturingFast()) return false;
    if (sharedGate && (sharedGate->dataType != FLOAT16 ||
        sharedGate->dims != std::vector<int>{input.dims[0], 1})) return false;
    for (const Data *tensor : {&input, &index, &score, &shared, sharedGate}) {
        if (!tensor) continue;
        if (tensor->dataDevice != CUDA || !tensor->cudaData || tensor->multiDeviceData ||
            tensor->dataDeviceIds != input.dataDeviceIds || tensor->strides.size() != 2 ||
            tensor->strides[1] != 1 || tensor->strides[0] != size_t(tensor->dims[1])) return false;
    }
    if (&output == &gateUp || &output == &middle || &gateUp == &middle) return false;
    const bool allowInPlaceShared = (!sharedGate && outputType == FLOAT32 && shared.dataType == FLOAT32 &&
        output.dataDevice == CUDA && output.cudaData && output.cudaData == shared.cudaData &&
        output.dataType == FLOAT32 && output.dims == input.dims);
    for (const Data *dest : {&output, &gateUp, &middle}) {
        if (dest->isFake || dest->multiDeviceData) return false;
        for (const Data *source : {&input, &index, &score, &shared, sharedGate}) {
            if (!source) continue;
            if (allowInPlaceShared && dest == &output && source == &shared) continue;
            if (dest == source || (dest->cudaData && dest->cudaData == source->cudaData)) return false;
        }
    }
    if (index.Count(0) > INT_MAX ||
        input.Count(0) > INT_MAX) return false;
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
        input.dims[0], index.dims[1], 0.f, fastllm::MoeActivationPrecision::Preserve, false, nullptr, false, shared.cudaData, outputType == BFLOAT16,
        sharedGate ? static_cast<const half *>(sharedGate->cudaData) : nullptr, -1, false, nullptr, outputType == FLOAT16, combine);
}

bool FastllmCudaTryMarlinPrefillAddShared(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, bool bf16Output,
        const fastllm::Data *sharedGate) {
    return FastllmCudaTryMarlinPrefillAddSharedTyped(input, index, score, shared, output, gateUp, middle,
        weights, count, bf16Output ? fastllm::BFLOAT16 : fastllm::FLOAT32, sharedGate);
}

bool FastllmCudaTryNvfp4MarlinAddShared(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count,
        int parallelJoinLayer, bool fp16Output) {
    using namespace fastllm;
    if ((input.dataType != FLOAT32 && input.dataType != FLOAT16) ||
        shared.dataType != FLOAT32 || input.dims.size() != 2 || shared.dims != input.dims ||
        input.dims[0] < 1 || input.dims[0] > 64 || input.dims[1] % 4 != 0 ||
        index.dims.size() != 2 || score.dims != index.dims || index.dims[0] != input.dims[0] ||
        index.dims[1] <= 0 || index.dims[1] > 16 || index.dataType != INT32 || score.dataType != FLOAT32 ||
        count < 4 || count % 2 != 0 || !weights || weights[0] || weights[1] || !weights[2] ||
        weights[2]->dataType != NVFP4_BLOCK_16_E4M3 ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        weights[2]->dataDeviceIds != input.dataDeviceIds ||
        (uintptr_t(shared.cudaData) % alignof(float4)) != 0) return false;
    for (const Data *tensor : {&input, &index, &score, &shared}) {
        if (tensor->dataDevice != CUDA || !tensor->cudaData || tensor->multiDeviceData ||
            tensor->dataDeviceIds != input.dataDeviceIds || tensor->strides.size() != 2 ||
            tensor->strides[1] != 1 || tensor->strides[0] != size_t(tensor->dims[1])) return false;
    }
    if (&output == &gateUp || &output == &middle || &gateUp == &middle) return false;
    for (const Data *dest : {&output, &gateUp, &middle}) {
        if (dest->isFake || dest->multiDeviceData) return false;
        for (const Data *source : {&input, &index, &score, &shared})
            if (dest == source || (dest->cudaData && dest->cudaData == source->cudaData)) return false;
    }
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
        input.dims[0], index.dims[1], 0.f, fastllm::MoeActivationPrecision::AllowQuantized,
        false, nullptr, false, shared.cudaData, false, nullptr, parallelJoinLayer, false, nullptr, fp16Output);
}

bool FastllmCudaTryNvfp4MarlinAddGatedSharedHalf(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        const fastllm::Data &sharedGate, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count,
        int parallelJoinLayer) {
    using namespace fastllm;
    if (input.dataType != FLOAT16 || shared.dataType != FLOAT16 || sharedGate.dataType != FLOAT16 ||
        input.dims.size() != 2 || shared.dims != input.dims ||
        sharedGate.Count(0) != uint64_t(input.dims[0]) ||
        input.dims[0] < 128 || (input.dims[1] & 7) != 0 ||
        index.dims.size() != 2 || score.dims != index.dims || index.dims[0] != input.dims[0] ||
        index.dims[1] <= 0 || index.dims[1] > 16 || index.dataType != INT32 || score.dataType != FLOAT32 ||
        count < 4 || count % 2 != 0 || !weights || weights[0] || weights[1] || !weights[2] ||
        weights[2]->dataType != NVFP4_BLOCK_16_E4M3 ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        weights[2]->dataDeviceIds != input.dataDeviceIds ||
        ((reinterpret_cast<uintptr_t>(shared.cudaData)) & 15u) != 0u) return false;
    for (const Data *tensor : {&input, &index, &score, &shared, &sharedGate}) {
        if (tensor->dataDevice != CUDA || !tensor->cudaData || tensor->multiDeviceData ||
            tensor->dataDeviceIds != input.dataDeviceIds) return false;
    }
    if (shared.strides.size() != 2 || shared.strides[1] != 1 || shared.strides[0] != size_t(shared.dims[1]) ||
        input.strides.size() != 2 || input.strides[1] != 1 || input.strides[0] != size_t(input.dims[1]) ||
        index.strides.size() != 2 || index.strides[1] != 1 || index.strides[0] != size_t(index.dims[1]) ||
        score.strides.size() != 2 || score.strides[1] != 1 || score.strides[0] != size_t(score.dims[1])) return false;
    if (&output == &gateUp || &output == &middle || &gateUp == &middle) return false;
    for (const Data *dest : {&output, &gateUp, &middle}) {
        if (dest->isFake || dest->multiDeviceData) return false;
        for (const Data *source : {&input, &index, &score, &shared, &sharedGate})
            if (dest == source || (dest->cudaData && dest->cudaData == source->cudaData)) return false;
    }
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
        input.dims[0], index.dims[1], 0.f, fastllm::MoeActivationPrecision::AllowQuantized,
        false, nullptr, false, shared.cudaData, false, static_cast<const half *>(sharedGate.cudaData),
        parallelJoinLayer, false, nullptr, true);
}

bool FastllmCudaMergeMOENVFP4E4M3MarlinRows(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk) {
    if (input.dataType != fastllm::BFLOAT16 || batch < 2 || batch > 8 ||
        weights == nullptr || weightsBatch < 4 || weights[2] == nullptr ||
        weights[2]->dataType != fastllm::NVFP4_BLOCK_16_E4M3_PACKED)
        return false;
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(
        input, gateOutput, activation, output, weights, weightsBatch,
        indices, scores, batch, topk, 0.0f, fastllm::MoeActivationPrecision::Preserve, true);
}

bool FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk) {
    return FastllmCudaMergeMOENVFP4E4M3MarlinIndexedClamped(
        input, gateOutput, activation, output, weights, weightsBatch,
        indices, scores, batch, topk, 0.0f);
}

bool FastllmCudaMergeMOENVFP4E4M3MarlinIndexedClamped(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk, float swigluLimit) {
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateOutput, activation, output, weights,
        weightsBatch, indices, scores, batch, topk, swigluLimit);
}

bool fastllm::PrepareCudaBlockFp8MarlinMoe(Data **weights, int count) {
    using namespace fastllm_marlin_moe;
    if (!weights || count < 4 || count % 2 || count / 2 - 1 > 65535 || !weights[2] || !weights[3] ||
        FastllmCudaGraphIsCapturingFast() || !BlockFp8MarlinSupported()) return false;
    CudaIndexedMoeSlots slots{};
    const auto layout = weights[2]->dataType;
    if (layout != FP8_E4M3 && layout != FP8_E4M3_MARLIN) return false;
    const int device = FastllmCudaGetDevice();
    std::set<const void *> addresses;
    for (int i = 2; i < count; ++i) {
        const auto *w = weights[i];
        if (!w || w->isFake || w->cudaDataBorrowed || !w->cudaData || w->dataType != layout || w->dataDevice != CUDA ||
            w->dataDeviceIds.size() != 1 || w->dataDeviceIds.front() != device || w->dims.size() != 2 ||
            w->blockM != 128 || w->blockK != 128 || !addresses.insert(w->cudaData).second) return false;
        for (int d : w->dims) if (d < 128 || (d & (d - 1))) return false;
        if (int64_t(w->dims[0]) * w->dims[1] > INT_MAX) return false;
    }
    if (!GetCudaBlockFp8MarlinSlots(weights, count, slots)) return false;
    if (layout == FP8_E4M3_MARLIN) return true;
    PackBlockFp8Bank(slots.gate, count / 2 - 1, weights[2]->dims[0], weights[2]->dims[1]);
    PackBlockFp8Bank(slots.down, count / 2 - 1, weights[3]->dims[0], weights[3]->dims[1]);
    cudaError_t err = cudaStreamSynchronize(cudaStreamPerThread);
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    for (int i = 2; i < count; ++i) weights[i]->dataType = FP8_E4M3_MARLIN;
    return true;
}

bool fastllm::RunCudaBlockFp8MarlinMoe(const Data &input, const Data &indices, const Data &scores,
                                      Data &activation, Data &projection, Data &routing, Data &output,
                                      Data **weights, int count) {
    return RunCudaBlockFp8MarlinMoe(input, indices, scores, activation, projection, routing, output,
                                   weights, count, nullptr, nullptr);
}

bool fastllm::RunCudaBlockFp8MarlinMoe(const Data &input, const Data &indices, const Data &scores,
                                      Data &activation, Data &projection, Data &routing, Data &output,
                                      Data **weights, int count, const Data *sharedDown, const Data *sharedGate) {
    using namespace fastllm_marlin_moe;
    if ((input.dataType != FLOAT32 && input.dataType != FLOAT16) || input.dataDevice != CUDA ||
        input.dims.size() != 2 || !input.cudaData || indices.dataDevice != CUDA || scores.dataDevice != CUDA ||
        indices.dataType != INT32 || scores.dataType != FLOAT32 || indices.dims.size() != 2 ||
        indices.dims != scores.dims || indices.dims[0] != input.dims[0] || !indices.cudaData || !scores.cudaData ||
        !weights || count < 4 || count % 2 || !weights[2] || !weights[3] ||
        (weights[2]->dataType != FP8_E4M3 && weights[2]->dataType != FP8_E4M3_MARLIN) ||
        weights[3]->dataType != weights[2]->dataType ||
        weights[2]->dims.size() != 2 || weights[3]->dims.size() != 2) return false;
    const int rows = input.dims[0], hidden = input.dims[1], top = indices.dims[1];
    const int inter = weights[3]->dims[1], experts = count / 2 - 1;
    if (hidden <= 0 || inter <= 0 || rows <= 0 || top <= 0 || top > experts ||
        hidden % 128 || inter % 128 || weights[2]->blockM != 128 || weights[2]->blockK != 128 ||
        weights[3]->blockM != 128 || weights[3]->blockK != 128 ||
        weights[2]->dims[0] != 2LL * inter || weights[2]->dims[1] != hidden ||
        weights[3]->dims[0] != hidden) return false;
    CudaIndexedMoeSlots slots{};
    if (!BlockFp8MarlinSupported() || !GetCudaBlockFp8MarlinSlots(weights, count, slots)) return false;
    const bool packed = weights[2]->dataType == FP8_E4M3_MARLIN;
    if (sharedGate || sharedDown) {
        if (!sharedDown || !sharedGate || input.dataType != FLOAT16 || !packed || top != 8 ||
            rows < 128 || sharedDown->dims != input.dims || sharedGate->dims != std::vector<int>{rows, 1} ||
            input.dataDeviceIds.size() != 1 || input.dataDeviceIds[0] != FastllmCudaGetDevice() ||
            FastllmCudaGraphIsCapturingFast()) return false;
        for (const auto *v : {sharedDown, sharedGate}) {
            if (v->dataDevice != CUDA || v->dataType != FLOAT16 || !v->cudaData ||
                v->dataDeviceIds != input.dataDeviceIds || v->strides.size() != 2 ||
                v->strides[0] != uint64_t(v->dims[1]) || v->strides[1] != 1 || (uintptr_t(v->cudaData) & 15) ||
                v->cudaData == output.cudaData) return false;
        }
    }
    // Use idle prefill storage for larger groups. Decode graphs and constrained
    // prefill keep the original upper bound on owned projection buffers.
    int chunk = std::min(rows, 256);
    auto release = [](void *p) { TryFreeCudaWorkspace(p); };
    std::unique_ptr<void, decltype(release)> workspace(nullptr, release);
    const int activationWidth = std::max(hidden, top * inter);
    const int projectedWidth = std::max(2 * inter, hidden);
    if (packed && rows >= 512 && !FastllmCudaGraphIsCapturingFast()) {
        for (int candidate = std::min(4096, rows); candidate >= 512; candidate /= 2) {
            const size_t bytes = size_t(candidate) * (activationWidth + size_t(top) * projectedWidth) * sizeof(half);
            void *p = TryAllocatePrefillTemporary(FastllmCudaGetDevice(), bytes);
            if (!p && CurrentPrefillWorkspace() && CurrentPrefillWorkspace()->Device() == FastllmCudaGetDevice())
                p = AllocateCudaWorkspace(CurrentPrefillWorkspace(), bytes, false);
            if (p) {
                workspace.reset(p);
                chunk = candidate;
                break;
            }
        }
    }
    const int routes = chunk * top;
    int tile = 8;
    auto kernel = packed ? BlockFp8Marlin<true> : BlockFp8Marlin<false>;
    if (packed && rows >= 128) {
        tile = routes >= int64_t(experts) * 16 ? 32 : 16;
        kernel = tile == 32 ? BlockFp8Marlin<true, 32> : BlockFp8Marlin<true, 16>;
    }
    const bool fuseGate = tile == 32 && hidden == 2048 && inter == 256 && top == 8;
    const int capacity = routes + std::min(routes, experts) * (tile - 1);
    const int blocks = (capacity + tile - 1) / tile;
    auto scratch = [&](Data &tensor, size_t bytes) {
        tensor.dataDevice = CUDA;
        tensor.dataDeviceIds = input.dataDeviceIds;
        tensor.UpdateUnitSize();
        tensor.Resize({int((bytes + tensor.unitSize - 1) / tensor.unitSize)});
        tensor.Allocate(false);
    };
    if (!workspace) {
        scratch(activation, size_t(chunk) * activationWidth * sizeof(half));
        scratch(projection, size_t(routes) * projectedWidth * sizeof(half));
    }
    scratch(routing, size_t(capacity + blocks + 2 * experts + 1) * sizeof(int));
    ResizeCudaMoeOutput(input, output);
    output.dataDevice = CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Allocate(false);
    if ((!workspace && (!activation.cudaData || !projection.cudaData)) || !routing.cudaData || !output.cudaData)
        throw std::runtime_error("Block FP8 Marlin MoE workspace allocation failed");
    auto *sorted = static_cast<int *>(routing.cudaData), *tiles = sorted + capacity;
    auto *counts = tiles + blocks, *starts = counts + experts, *padded = starts + experts;
    auto *act = static_cast<half *>(workspace ? workspace.get() : activation.cudaData);
    auto *proj = workspace ? act + size_t(chunk) * activationWidth : static_cast<half *>(projection.cudaData);
    const auto stream = cudaStreamPerThread;
    for (int first = 0; first < rows; first += chunk) {
        const int batch = std::min(chunk, rows - first), nr = batch * top;
        const auto *ids = static_cast<const int *>(indices.cudaData) + size_t(first) * top;
        const auto *mix = static_cast<const float *>(scores.cudaData) + size_t(first) * top;
        if (tile == 8 && nr <= 128)
            BuildGroupedMoeRowsKernel<<<1, 128, 0, stream>>>(ids, sorted, tiles, nullptr, padded, nr, experts);
        else if (tile == 8 && nr <= 256)
            BuildGroupedMoeRows256Kernel<<<1, 256, 0, stream>>>(ids, sorted, tiles, nullptr, padded, nr, experts);
        else
            LaunchAwqMoeRouteMetadata(ids, counts, starts, sorted, tiles, nullptr, padded, nr, experts, tile, tile, stream);
        const size_t offset = size_t(first) * hidden;
        const int rowTiles = (nr + std::min(nr, experts) * (tile - 1) + tile - 1) / tile;
        half *converted = fuseGate ? proj : act;
        const half *x = converted;
        if (input.dataType == FLOAT32) {
            FastllmCudaFloat2HalfKernel<<<(batch * hidden + 255) / 256, 256, 0, stream>>>(
                static_cast<float *>(input.cudaData) + offset, converted, batch * hidden);
        } else {
            x = static_cast<const half *>(input.cudaData) + offset;
        }
        auto project = [&](const half *a, uint8_t **w, float **scales, int m, int n, int k, int fanout) {
            int grid = std::min<int64_t>(int64_t(rowTiles) * (n / 128), 1024);
            kernel<<<grid, 128, 32768, stream>>>(
                reinterpret_cast<const int4 *>(a), reinterpret_cast<const int4 *>(w), reinterpret_cast<int4 *>(proj),
                nullptr, nullptr, nullptr, reinterpret_cast<const int4 *>(scales), nullptr, nullptr, nullptr,
                sorted, tiles, padded, mix, fanout, false, k / 128, m, n, k, nullptr, false, false, false);
        };
        if (fuseGate) {
            Sm75BlockFp8Prefill<true><<<dim3(4, rowTiles), 128, 0, stream>>>(
                x, slots.gate, act, slots.gateScales, sorted, tiles, padded, nr);
            Sm75BlockFp8Prefill<false><<<dim3(16, rowTiles), 128, 0, stream>>>(
                act, slots.down, proj, slots.downScales, sorted, tiles, padded, nr);
        } else {
            project(x, slots.gate, slots.gateScales, batch, 2 * inter, hidden, top);
            const int vectors = nr * (inter / 8);
            SwigluRowsHalfVec8Kernel<<<(vectors + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const uint4 *>(proj), reinterpret_cast<uint4 *>(act), nr, inter / 8, 0.f);
            project(act, slots.down, slots.downScales, nr, hidden, inter, 1);
        }
        auto combine = [&](auto *dst) {
            using T = std::remove_pointer_t<decltype(dst)>;
            const int cols = batch * hidden;
            if (tile == 8)
                SumBlockFp8Routes<T><<<(cols + 255) / 256, 256, 0, stream>>>(proj, ids, mix, dst + offset, batch, top, hidden, experts);
            else
                SumBlockFp8Routes<T,8><<<(cols / 8 + 255) / 256, 256, 0, stream>>>(proj, ids, mix, dst + offset, batch, top, hidden, experts);
        };
        if (sharedGate) {
            SumBlockFp8Routes<half, 8, true><<<(batch * hidden / 8 + 255) / 256, 256, 0, stream>>>(
                proj, ids, mix, static_cast<half *>(output.cudaData) + offset, batch, top, hidden, experts,
                static_cast<const half *>(sharedDown->cudaData) + offset,
                static_cast<const half *>(sharedGate->cudaData) + first);
        } else if (output.dataType == FLOAT32) combine(static_cast<float *>(output.cudaData));
        else combine(static_cast<half *>(output.cudaData));
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("Block FP8 Marlin MoE launch failed");
    return true;
}

bool fastllm::RunCudaNvfp4MarlinMoe(const Data &input, Data &gateUp, Data &middle, Data &output,
        Data **weights, int count, const Data &indices, const Data &scores,
        int rows, int topK, float swigluLimit, MoeActivationPrecision precision) {
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(indices.cudaData), static_cast<const float *>(scores.cudaData),
        rows, topK, swigluLimit, precision);
}

bool FastllmCudaSwigluClamped(
        const fastllm::Data &input, float limit, fastllm::Data &output) {
    using namespace fastllm;
    if (input.dataDevice != DataDevice::CUDA || input.cudaData == nullptr ||
        input.dims.empty() || input.dims.back() % 2 != 0 ||
        (input.dataType != DataType::BFLOAT16 && input.dataType != DataType::FLOAT16 &&
         input.dataType != DataType::FLOAT32) || !std::isfinite(limit) || limit < 0.0f)
        return false;
    const int intermediate = input.dims.back() / 2;
    if (intermediate <= 0) return false;
    const int count = input.Count(0) / 2;
    auto dims = input.dims;
    dims.back() = intermediate;
    output.dataType = input.dataType;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Resize(dims);
    output.Allocate(false);
    if (count == 0) return true;
    const int blocks = (count + 255) / 256;
    const int rows = count / intermediate;
    if (input.dataType == DataType::BFLOAT16)
        fastllm_marlin_moe::SwigluRowsKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, (__nv_bfloat16 *)output.cudaData, rows, intermediate, limit);
    else if (input.dataType == DataType::FLOAT16)
        fastllm_marlin_moe::SwigluRowsKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const half *)input.cudaData, (half *)output.cudaData, rows, intermediate, limit);
    else
        fastllm_marlin_moe::SwigluRowsKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const float *)input.cudaData, (float *)output.cudaData, rows, intermediate, limit);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Keep the pre-generic internal symbol available for already-built tools.
extern "C" bool FastllmCudaHalfMergeMOENVFP4E4M3MarlinIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk) {
    return FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(
        input, gateOutput, activation, output, weights, weightsBatch,
        indices, scores, batch, topk);
}

bool FastllmCudaHalfMergeMOEVllmMarlinBatch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount) {
    return fastllm_marlin_moe::RunMarlinMoe<half>(
        input, w1, output, weights, weightsBatch, globalIndices, scores, topk,
        ownerRank, ownerCount);
}

bool FastllmCudaBFloat16MergeMOEVllmMarlinBatch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        bool deepSeekV41, float swigluLimit, const fastllm::Data *prequantizedInput) {
    return fastllm_marlin_moe::RunMarlinMoe<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, globalIndices, scores, topk,
        ownerRank, ownerCount, deepSeekV41, swigluLimit, prequantizedInput);
}

bool FastllmCudaV41MarlinExpertParallelShared(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        float swigluLimit, const fastllm::Data *prequantizedInput,
        const fastllm::Data &sharedPartial, fastllm::Data &joinedOutput, int parallelJoinLayer) {
    using namespace fastllm;
    if (input.dataType != BFLOAT16 || input.dims.empty() || input.dims.back() <= 0 ||
        input.Count(0) / input.dims.back() < 2 || input.Count(0) / input.dims.back() > 8 ||
        input.Count(0) % input.dims.back() || topk <= 0 || topk > 16 ||
        ownerRank < 0 || ownerRank >= ownerCount ||
        sharedPartial.dataType != FLOAT32 || joinedOutput.dataType != BFLOAT16 ||
        sharedPartial.dims != input.dims || joinedOutput.dims != input.dims ||
        sharedPartial.dataDevice != CUDA || joinedOutput.dataDevice != CUDA ||
        sharedPartial.dataDeviceIds != input.dataDeviceIds || joinedOutput.dataDeviceIds != input.dataDeviceIds ||
        sharedPartial.multiDeviceData || joinedOutput.multiDeviceData ||
        sharedPartial.isFake || joinedOutput.isFake ||
        &joinedOutput == &w1 || &joinedOutput == &output || &sharedPartial == &w1 || &sharedPartial == &output ||
        !sharedPartial.cudaData || !joinedOutput.cudaData ||
        joinedOutput.cudaData == input.cudaData || joinedOutput.cudaData == sharedPartial.cudaData ||
        joinedOutput.cudaData == output.cudaData) return false;
    return fastllm_marlin_moe::RunMarlinMoe<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, globalIndices, scores, topk,
        ownerRank, ownerCount, true, swigluLimit, prequantizedInput,
        &sharedPartial, &joinedOutput, parallelJoinLayer);
}

bool FastllmCudaV41MarlinGraphReady(const fastllm::Data *layerKey, int rows,
        const fastllm::Data *prequantizedInput) {
    using namespace fastllm_marlin_moe;
    std::lock_guard<std::mutex> lock(LayerCacheRegistryMutex());
    auto it = LayerCacheRegistry().find(layerKey);
    if (it == LayerCacheRegistry().end() || !it->second->ready ||
        it->second->retired.load(std::memory_order_acquire)) return false;
    int bucket = 1;
    while (bucket < rows && bucket < MarlinLayerCache::kV41BatchRows) bucket *= 2;
    if (rows < 1 || rows > bucket) return false;
    // Fused mHC supplies graph-owned quantized input. That path deliberately
    // skips the internal quantization buffer, so its absence is not a cold MoE.
    const auto &cache = *it->second;
    if (prequantizedInput && prequantizedInput->cudaData &&
        !prequantizedInput->multiDeviceData &&
        prequantizedInput->dataType == fastllm::DataType::BFLOAT16 &&
        prequantizedInput->dataDevice == fastllm::DataDevice::CUDA &&
        prequantizedInput->dataDeviceIds.size() == 1 && prequantizedInput->dataDeviceIds[0] == cache.device &&
        prequantizedInput->dims.size() == 2 && prequantizedInput->dims[0] == rows &&
        prequantizedInput->dims[1] == cache.hidden) return true;
    auto input = it->second->decodeQuantizedInputs.find(bucket);
    return input != it->second->decodeQuantizedInputs.end() && input->second.cudaData != nullptr;
}

namespace fastllm {
std::unique_ptr<CudaGroupedMxfp8Moe> PrepareCudaGroupedMxfp8Moe(Data **weights, int count) {
    using namespace fastllm_marlin_moe;
    if (!weights || count < 4 || count % 2 || weights[0] || weights[1] || !weights[2] ||
        weights[2]->dataType != FP8_E4M3 || weights[2]->dims.size() != 2) return {};
    const int gate = weights[2]->dims[0], hidden = weights[2]->dims[1];
    if (gate <= 0 || hidden <= 0 || gate % 128 || hidden % 128) return {};
    int device = FastllmCudaGetDevice(), sms = 0, limit = 0;
    if (!MarlinMoeDeviceSupported(device) ||
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return {};
    for (int tile : {8, 32}) {
        auto kernel = Mxfp8GroupedKernel(tile);
        cudaFuncAttributes attr{};
        int sh = GetMarlinMoeSharedMemorySize(64, 128, tile, 4);
        if (sh > limit || cudaFuncGetAttributes(&attr, kernel) != cudaSuccess || attr.binaryVersion < 80 || attr.ptxVersion < 80 ||
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sh) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    int experts = count / 2 - 1;
    auto packed = std::make_unique<GroupedMxfp8Moe>(experts, sms, hidden, gate / 2);
    void *layout = nullptr;
    if (cudaGetSymbolAddress(&layout, directMarlinRows) != cudaSuccess) return {};
    packed->direct = static_cast<const DirectMarlinRows *>(layout);
    auto tmp = TryMarlinBuffer(size_t(gate) * hidden);
    auto *transpose = static_cast<uint32_t *>(tmp.get());
    if (!tmp || !packed->gate.Pack(weights + 2, experts, transpose) ||
        !packed->down.Pack(weights + 3, experts, transpose)) return {};
    return packed;
}

bool PrepareCudaMergeMOE(Data **weights, int count) {
    if (!weights || count < 4 || !weights[2]) return false;
    if (weights[2]->dataType != NVFP4_BLOCK_16_E4M3)
        return PrepareCudaIndexedMoeWeights(weights, count);
    using namespace fastllm_marlin_moe;
    auto cache = GetOrBuildNvfp4E4M3LayerCache(weights, count);
    // The captured small-route buffers must survive all subsequent prefills.
    return cache && (cache->tmaLayout || EnsureNvfp4E4M3RuntimeCapacity(
        *cache, Nvfp4SmallBatchRouteLimit(*cache), true, 8, 8));
}

void ReleaseCudaMergeMOE(Data **weights, int count) {
    if (!weights || count < 4 || !weights[2]) return;
    if (weights[2]->dataType == NVFP4_BLOCK_16_E4M3)
        FastllmCudaReleaseMergeMOEVllmMarlinCache(weights[2]);
    else
        ReleaseCudaIndexedMoeWeights(weights);
}

bool RunCudaMarlinMoeWithActivation(const Data &input, Data &output, const Data &indices,
        const Data &scores, Data &gateUp, Data &middle, Data **weights, int count,
        const CudaMoeActivation &activation) {
    return RunCudaMarlinMoeWithActivation(input, output, indices, scores, gateUp, middle, weights, count,
                                          activation, false);
}

bool RunCudaMarlinMoeWithActivation(const Data &input, Data &output, const Data &indices,
        const Data &scores, Data &gateUp, Data &middle, Data **weights, int count,
        const CudaMoeActivation &activation, bool skipAbsent) {
    return fastllm_marlin_moe::RunNvfp4E4M3MarlinMoe(input, gateUp, middle, output, weights, count,
        static_cast<const int32_t *>(indices.cudaData), static_cast<const float *>(scores.cudaData),
        input.dims[0], indices.dims[1], 0.f, MoeActivationPrecision::Preserve, false, &activation, skipAbsent);
}
}
