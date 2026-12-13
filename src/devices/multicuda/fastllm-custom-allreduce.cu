#include <numeric>
// Graph-safe small-tensor all-reduce for single-process MultiCUDA.
//
// The kernel/barrier design is adapted from vLLM's Apache-2.0 licensed
// csrc/custom_all_reduce.cuh. Decode-sized messages use its one-stage direct
// peer-read shape; larger TP>=4 messages use reduce-scatter/all-gather. Fixed
// graph workspaces let us register every pointer during warmup.

#include "devices/cuda/fastllm-cuda-pdl.cuh"
#include "devices/cuda/fastllm-cuda-norm.cuh"
#include "devices/cuda/fastllm-mxfp8-activation.cuh"
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
#include "devices/cuda/fastllm-swa-prepare.cuh"
#endif
#include "fastllm-cuda.cuh"
#include "fastllm-cuda-launch.cuh"
#include "fastllm-multicuda.cuh"
#include "fastllm-draft-sm120.h"
#include "naive-n05-cuda.cuh"
#include "devices/multicuda/fastllm-naive-verify.h"
#include "devices/cuda/naive-n05-verify-groups.cuh"
#include "devices/cuda/naive-n05-swa-verify.cuh"
#ifdef FASTLLM_ENABLE_NAIVE_DP_VERIFY
#include "devices/cuda/naive-n05-dp-dsa-verify.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <climits>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "fastllm-custom-allreduce-tagged.cuh"
#include "fastllm-swa-output-state.cuh"

#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
#include "../cuda/models/naive-n05-swa-mma.cuh"
#include "devices/cuda/naive-n05-kv.cuh"
#include "../cuda/models/naive-n05-verify-softmax.cuh"
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <curand_kernel.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#endif
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
#include "../cuda/models/naive-n05-mxfp8-projection.cuh"
#include "../cuda/models/naive-n05-swa-mma.cuh"
#include "devices/cuda/naive-n05-kv.cuh"
#include "../cuda/models/naive-n05-verify-softmax.cuh"
#include "../cuda/models/naive-n05-sm90-replicated-dsa.h"
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#endif

namespace {

constexpr int kCustomArMaxRanks = 8;
constexpr int kCustomArMaxBlocks = 144;
constexpr int kCustomArThreads = 512;
constexpr int kCustomArPushMaxBlocks = 256;
constexpr size_t kCustomArPushMaxBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kCustomArAutoSmallBytes = 16ULL * 1024ULL;
constexpr size_t kCustomArAutoLargeBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kCustomArAutoTp2LargeBoundary = 256ULL * 1024ULL;
constexpr float kCustomArAutoRequiredRatio = 0.97f;
constexpr uint32_t kCustomArFp16SmallPath = 1U << 0;
constexpr uint32_t kCustomArFp16LargePath = 1U << 1;
constexpr uint32_t kCustomArBf16SmallPath = 1U << 2;
constexpr uint32_t kCustomArBf16LargePath = 1U << 3;
constexpr uint32_t kCustomArFloatSmallPath = 1U << 4;
constexpr uint32_t kCustomArFloatLargePath = 1U << 5;
constexpr uint32_t kCustomArAllPaths = kCustomArFp16SmallPath |
    kCustomArFp16LargePath | kCustomArBf16SmallPath |
    kCustomArBf16LargePath | kCustomArFloatSmallPath |
    kCustomArFloatLargePath;
using CustomArFlag = uint32_t;

enum class CustomArEnableMode {
    Disabled,
    Preferred,
    Auto,
    Forced,
};

CustomArEnableMode CustomArModeFromEnv() {
    static const CustomArEnableMode mode = []() {
        const char *env = std::getenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE");
        if (env == nullptr || env[0] == '\0') {
            return CustomArEnableMode::Preferred;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (value == "1" || value == "true" || value == "on" ||
            value == "yes") {
            return CustomArEnableMode::Forced;
        }
        if (value == "auto") {
            return CustomArEnableMode::Auto;
        }
        if (value == "prefer") {
            return CustomArEnableMode::Preferred;
        }
        return CustomArEnableMode::Disabled;
    }();
    return mode;
}

bool CustomArPushEnabledFromEnv() {
    static const bool enabled = []() {
        const char *env = std::getenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE_PUSH");
        if (env == nullptr || env[0] == '\0') {
            return false;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return value != "0" && value != "false" && value != "off" &&
               value != "no";
    }();
    return enabled;
}

bool CustomArPushPdlEnabledFromEnv() {
    const char *env = std::getenv(
        "FASTLLM_CUDA_CUSTOM_ALLREDUCE_PUSH_PDL");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return value != "0" && value != "false" && value != "off" &&
           value != "no";
}

int CustomArPushBlocksFromEnv(int availableBlocks) {
    const char *env = std::getenv(
        "FASTLLM_CUDA_CUSTOM_ALLREDUCE_PUSH_BLOCKS");
    if (env == nullptr || env[0] == '\0') {
        return availableBlocks;
    }
    char *end = nullptr;
    long requested = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || requested <= 0) {
        return availableBlocks;
    }
    return std::min(availableBlocks, (int)std::min(
        (long)kCustomArPushMaxBlocks, requested));
}

bool CustomArFusedCopyBackEnabledByEnv() {
    static const bool enabled = []() {
        const char *env = std::getenv(
            "FASTLLM_CUDA_CUSTOM_ALLREDUCE_FUSED_COPYBACK");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return value != "0" && value != "false" && value != "off" &&
               value != "no";
    }();
    return enabled;
}

void LogCustomArDisabledOnce() {
    static std::once_flag once;
    std::call_once(once, []() {
        std::fprintf(stderr,
                     "[Fastllm] graph-safe custom all-reduce is disabled; "
                     "unset FASTLLM_CUDA_CUSTOM_ALLREDUCE or set it to prefer "
                     "to use validated custom paths, set it to auto to "
                     "benchmark against NCCL, or to 1 to force-enable.\n");
        std::fflush(stderr);
    });
}

struct CustomArSignal {
    alignas(128) CustomArFlag start[kCustomArMaxBlocks][kCustomArMaxRanks];
    alignas(128) CustomArFlag end[kCustomArMaxBlocks][kCustomArMaxRanks];
    alignas(128) CustomArFlag flag[kCustomArMaxBlocks];
    alignas(128) CustomArFlag pushCounter[kCustomArPushMaxBlocks];
};

struct __align__(16) CustomArRankData {
    const void *ptrs[kCustomArMaxRanks];
};

// A captured fixed workspace keeps its registered device table. Transient
// operands travel with the kernel launch, including its graph node if captured.
struct CustomArPointers {
    const CustomArRankData *registered;
    CustomArRankData inputs;
    __device__ __forceinline__ CustomArRankData Load() const {
        return registered ? *registered : inputs;
    }
};

thread_local bool customArTransientInputs = false;

struct __align__(16) CustomArRankSignals {
    CustomArSignal *signals[kCustomArMaxRanks];
};

struct __align__(16) CustomArRankScratch {
    void *scratch[kCustomArMaxRanks];
};

struct __align__(16) CustomArPushWorkspaces {
    void *workspaces[kCustomArMaxRanks];
};

template <typename T, int N>
struct __align__(sizeof(T) * N) CustomArArray {
    T data[N];
    using Type = T;
};

template <typename T>
struct CustomArPacked {
    static constexpr int size = 16 / sizeof(T);
    using P = CustomArArray<T, 16 / sizeof(T)>;
    using A = CustomArArray<float, 16 / sizeof(T)>;
};

__device__ __forceinline__ float CustomArUpcast(float v) { return v; }
__device__ __forceinline__ float CustomArUpcast(half v) { return __half2float(v); }
__device__ __forceinline__ float CustomArUpcast(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T CustomArDowncast(float v);

template <>
__device__ __forceinline__ float CustomArDowncast<float>(float v) { return v; }

template <>
__device__ __forceinline__ half CustomArDowncast<half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 CustomArDowncast<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ void CustomArStoreRelease(CustomArFlag *ptr,
                                                      CustomArFlag value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%1], %0;" :: "r"(value), "l"(ptr));
#else
    asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::
                 "r"(value), "l"(ptr));
#endif
}

__device__ __forceinline__ CustomArFlag CustomArLoadAcquire(CustomArFlag *ptr) {
    CustomArFlag value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
#else
    asm volatile("ld.volatile.global.u32 %0, [%1]; membar.sys;" :
                 "=r"(value) : "l"(ptr));
#endif
    return value;
}

template <int Ranks>
__device__ __forceinline__ void CustomArBarrierStart(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        // Publishing the start flag also publishes every rank-local input
        // write queued before this collective.  Plain volatile accesses only
        // constrain the issuing GPU and are not a cross-device memory-order
        // primitive, which allowed a skewed CUDA Graph replay to observe the
        // flag before the peer input was globally visible.
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->start[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->start[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// The final barrier prevents in-place overwrite or allocator reuse while a
// peer is still reading.  It therefore needs the same system-scope ordering as
// the publish barrier: a peer's completion flag must become visible only after
// all of its reads have completed, and observing that flag must precede the
// local overwrite.
template <int Ranks>
__device__ __forceinline__ void CustomArBarrierFinal(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    __syncthreads();
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->end[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->end[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// A publish barrier orders scratch writes before peer GPUs consume them in the
// all-gather stage, so it requires system-scope release/acquire operations and
// a trailing block barrier.
template <int Ranks>
__device__ __forceinline__ void CustomArBarrierPublish(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    __syncthreads();
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->end[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->end[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// Owned slices are never overwritten, so peers can copy them directly without
// a staging buffer or arithmetic. Matching start/final barriers publish prior
// writes and prevent the next operator from reusing a source before all reads.
template <int Ranks, bool Flatten, bool Push = false>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllGatherInplaceKernel(CustomArPointers rankData,
        CustomArRankSignals allSignals, CustomArSignal *selfSignal,
        uint4 *output, int rank, int part) {
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    const int stride = gridDim.x * blockDim.x;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Push) {
        // The owned slice is ready on this stream. Send it to each peer's
        // disjoint receive slot, rotating destinations to spread PCIe writes.
        for (int offset = thread; offset < part; offset += stride) {
            const int index = rank * part + offset;
            const uint4 value = output[index];
            #pragma unroll
            for (int i = 1; i < Ranks; ++i) {
                const int dest = (rank + i) % Ranks;
                static_cast<uint4 *>(const_cast<void *>(pointers.ptrs[dest]))[index] = value;
            }
        }
    } else if constexpr (Flatten) {
        // Small messages have fewer than one CTA of payload per peer.
        // Flattening (source, offset) pairs keeps every participating thread
        // on one remote copy instead of serializing all peers through the few
        // payload threads.
        const int copies = part * (Ranks - 1);
        for (int index = thread; index < copies; index += stride) {
            int source = index / part;
            const int offset = index - source * part;
            if (source >= rank) ++source;
            output[source * part + offset] =
                reinterpret_cast<const uint4 *>(pointers.ptrs[source])[source * part + offset];
        }
    } else {
        for (int offset = thread; offset < part; offset += stride) {
#pragma unroll
            for (int source = 0; source < Ranks; ++source)
                if (source != rank)
                    output[source * part + offset] =
                        reinterpret_cast<const uint4 *>(pointers.ptrs[source])[source * part + offset];
        }
    }
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
}

// A joint small-message collective: retain rank-ordered FP32 arithmetic and
// gather each owner's already-rounded BF16 rows without doing arithmetic.
// A packet belongs to the same CTA on every rank. Both results stay in
// registers until all peers have finished reading that packet.
template <int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReduceAndGatherKernel(CustomArPointers routedData,
        CustomArPointers sharedData, CustomArRankSignals allSignals,
        CustomArSignal *selfSignal, float4 *routedOutput, uint2 *sharedOutput,
        int rank, int packedCount) {
    CustomArRankData routed = routedData.Load(), shared = sharedData.Load();
    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    float4 sum{};
    uint2 value{};
    if (index < packedCount) {
        sum = reinterpret_cast<const float4 *>(routed.ptrs[0])[index];
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            float4 x = reinterpret_cast<const float4 *>(routed.ptrs[peer])[index];
            sum.x += x.x; sum.y += x.y; sum.z += x.z; sum.w += x.w;
        }
        const int owner = index / (packedCount / Ranks);
        value = reinterpret_cast<const uint2 *>(shared.ptrs[owner])[index];
    }
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
    __syncthreads();
    if (index < packedCount) {
        routedOutput[index] = sum;
        sharedOutput[index] = value;
    }
}

// Scalar uint64 maximum: exact integer ordering, including encoded argmax keys.
template <int Ranks, bool Markov>
__global__ void FastllmCustomScalarMaxUint64Kernel(CustomArPointers data,
        CustomArRankSignals signals, CustomArSignal *self, unsigned long long *output, int rank, int *tokens, const __nv_bfloat16 *embed, float *context, int steps) {
    const CustomArRankData pointers = data.Load();
    CustomArBarrierStart<Ranks>(signals, self, rank);
    // One warp owns one request. All warps share one inter-rank rendezvous.
    const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
    unsigned long long value = lane < Ranks ?
        static_cast<const unsigned long long *>(pointers.ptrs[lane])[row] : 0;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const unsigned long long other = __shfl_down_sync(0xffffffffu, value, offset);
        value = value > other ? value : other;
    }
    CustomArBarrierFinal<Ranks>(signals, self, rank);
    __syncthreads();
    if constexpr (Markov) {
        tokens += row * (steps + 1);
        // The caller offsets tokens and context to this speculative step.
        if (context) {
            const auto previous = static_cast<int64_t>(tokens[0]);
#pragma unroll
            for (int i = 0; i < 256; i += 32)
                context[row * steps * 256 + i + lane] = __bfloat162float(embed[previous * 256 + i + lane]);
        }
        if (lane == 0) tokens[1] = int(0xffffffffu - unsigned(value));
    }
    if (lane == 0) output[row] = value;
}

// 4-GPU 1-Barrier 16-Byte Posted-Push FP16 AllReduce (for count <= 32768, count % 8 == 0; up to 16 rows x 2048!).
// Eliminates start barrier + PCIe non-posted P2P reads; uses 3 rotating frames & __ldcg local loads.
struct CustomArPush16BFlag4 {
    alignas(128) uint32_t arrive[3][16][4];
    alignas(128) uint32_t step[16];
};
struct CustomArCombineFlag4 {
    alignas(128) uint32_t arrive[3][64][4];
    alignas(128) uint32_t arrive2[3][64][4];
    alignas(128) uint32_t moeArrive4[3][64];
    alignas(128) uint32_t localReady[3][64];
    alignas(128) uint32_t step[64][4];
    alignas(128) uint32_t moeStep[64][4];
    // Wave 4C-1b: 128B-padded per-bucket flags (eliminates 4x serial barriers & false sharing).
    alignas(128) uint32_t bArrive[3][12][4][32];
    alignas(128) uint32_t bArrive2[3][12][4][32];
    alignas(128) uint32_t bMoeArrive4[3][12][32];
    alignas(128) uint32_t bStep[12][4][32];
    alignas(128) uint32_t bMoeStep[12][4][32];
};
struct CustomArScatter4to1Flag {
    alignas(128) uint32_t arrive[3][16][4][32];
    alignas(128) uint32_t step[16][32];
    alignas(128) uint32_t routeArrive[3][32];
    alignas(128) uint32_t routeStep[32];
};
constexpr size_t kCustomScatter4to1FrameBytes = 524288; // 64 rows x 2048 cols x 4 B FP32
constexpr size_t kCustomScatter4to1RouteFrameBytes = 4096; // 64 rows x 8 x (4B idx + 4B score)
struct CustomArPush16BPtrs4 { char *buf[4]; };
struct CustomArPush16BFlagPtrs4 { CustomArPush16BFlag4 *flag[4]; };
struct CustomArCombineFlagPtrs4 { CustomArCombineFlag4 *flag[4]; };
constexpr size_t kCustomArPush16BSlotBytes = 65536 + 128;
constexpr size_t kCustomArPush16BFrameBytes = kCustomArPush16BSlotBytes * 4;
constexpr size_t kCustomArCombinePushSlotBytes = 262144 + 128;
constexpr size_t kCustomArCombinePushFrameBytes = kCustomArCombinePushSlotBytes * 4;
// Extended 320 KiB slot for generic 4-GPU Push16B FP16 AllReduce (covers Qwen3.8-27B H=5120 up to M=32 C4!).
constexpr size_t kCustomArPush16BArSlotBytes = 327680 + 128;
constexpr size_t kCustomArPush16BArFrameBytes = kCustomArPush16BArSlotBytes * 4;
// 2-Stage Par3 Push Reduce-Scatter + All-Gather (4 rotating frames, fixed 8x3 CTAs, halves PCIe egress bytes!).
// 160 KiB/slice -> covers up to 640 KiB total (Qwen3.8-27B H=5120 up to M=64 full C8 verify!).
constexpr int kPush2SBlocks = 8;
constexpr size_t kPush2SSliceBytes = 163840 + 128;
constexpr size_t kPush2SSlotBytes = kPush2SSliceBytes * 2;
constexpr size_t kPush2SFrameBytes = kPush2SSlotBytes * 4;
struct CustomArPush2SFlag4 {
    alignas(128) uint32_t arrive1[4][kPush2SBlocks][4];
    alignas(128) uint32_t arrive2[4][kPush2SBlocks][4];
    alignas(128) uint32_t s1Read[4][kPush2SBlocks][3];
    alignas(128) uint32_t step[kPush2SBlocks][3];
};
struct CustomArPush2SFlagPtrs4 { CustomArPush2SFlag4 *flag[4]; };
constexpr size_t kCustomArPairFrameBytes = 262144; // 256 KiB -> fits up to 120 rows of [4, 256] FP16 + float2 ML

// 4-GPU Device-Only PIX P2P Broadcast (up to 2 MiB = 64 rows x 8192 FP32, 16B aligned, 3 rotating frames).
// Eliminates NCCL host-proxy wakeup (~1.3-1.6ms stall) inside CUDA Graphs for C1..C8 MTP3 & DFlash2!
constexpr int kCustomBcastBlocks = 16;
constexpr size_t kCustomBcastFrameBytes = 2097152;
struct CustomArBcastFlag4 {
    alignas(128) uint32_t arrive[3][kCustomBcastBlocks];
    alignas(128) uint32_t ack[3][kCustomBcastBlocks][4];
    alignas(128) uint32_t step[kCustomBcastBlocks];
};
struct CustomArBcastFlagPtrs4 { CustomArBcastFlag4 *flag[4]; };

__global__ __launch_bounds__(256, 2)
void FastllmCustomP2PBroadcastKernel4(
        void * __restrict__ data,
        char * __restrict__ localBuf,
        CustomArBcastFlagPtrs4 allFlags,
        CustomArBcastFlag4 * __restrict__ selfFlag,
        int packedCount, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[blockIdx.x] + 1;
        selfFlag->step[blockIdx.x] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t frameBase = size_t(frame) * kCustomBcastFrameBytes;
    const int stride = kCustomBcastBlocks * 256;
    if (rank == 0) {
        if (tag > 3) {
            if (threadIdx.x >= 1 && threadIdx.x <= 3) {
                while (CustomArLoadAcquire(&selfFlag->ack[frame][blockIdx.x][threadIdx.x]) != tag - 3) {}
            }
            __syncthreads();
        }
        const uint4 *src = reinterpret_cast<const uint4 *>(data);
        uint4 *d1 = reinterpret_cast<uint4 *>(peers.buf[1] + frameBase);
        uint4 *d2 = reinterpret_cast<uint4 *>(peers.buf[2] + frameBase);
        uint4 *d3 = reinterpret_cast<uint4 *>(peers.buf[3] + frameBase);
        for (int idx = blockIdx.x * 256 + threadIdx.x; idx < packedCount; idx += stride) {
            const uint4 v = src[idx];
            d1[idx] = v;
            d2[idx] = v;
            d3[idx] = v;
        }
        __syncthreads();
        if (threadIdx.x >= 1 && threadIdx.x <= 3) {
            CustomArStoreRelease(&allFlags.flag[threadIdx.x]->arrive[frame][blockIdx.x], tag);
        }
    } else {
        if (threadIdx.x == 0) {
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][blockIdx.x]) != tag) {}
        }
        __syncthreads();
        const uint4 *src = reinterpret_cast<const uint4 *>(localBuf + frameBase);
        uint4 *dst = reinterpret_cast<uint4 *>(data);
        for (int idx = blockIdx.x * 256 + threadIdx.x; idx < packedCount; idx += stride) {
            dst[idx] = __ldcg(src + idx);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            CustomArStoreRelease(&allFlags.flag[0]->ack[frame][blockIdx.x][rank], tag);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16Kernel4(
        const half * __restrict__ input, half * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int packedCount, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[blockIdx.x] + 1;
        selfFlag->step[blockIdx.x] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BArFrameBytes;
    const int stride = gridDim.x * blockDim.x;
    const int tid0 = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = tid0; idx < packedCount; idx += stride) {
        const uint4 myVal = reinterpret_cast<const uint4 *>(input)[idx];
        const size_t off = base + size_t(rank) * kCustomArPush16BArSlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 1) & 3] + off) = myVal;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 2) & 3] + off) = myVal;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 3) & 3] + off) = myVal;
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.x != rank) {
        CustomArStoreRelease(&allFlags.flag[threadIdx.x]->arrive[frame][blockIdx.x][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][blockIdx.x][threadIdx.x]) != tag) {}
    }
    __syncthreads();
    for (int idx = tid0; idx < packedCount; idx += stride) {
        const uint4 myVal = reinterpret_cast<const uint4 *>(input)[idx];
        const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArPush16BArSlotBytes) + idx);
        const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArPush16BArSlotBytes) + idx);
        const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArPush16BArSlotBytes) + idx);
        const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArPush16BArSlotBytes) + idx);
        uint4 res{};
        const half2 *h0 = reinterpret_cast<const half2 *>(&v0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&v1);
        const half2 *h2 = reinterpret_cast<const half2 *>(&v2);
        const half2 *h3 = reinterpret_cast<const half2 *>(&v3);
        half2 *hr = reinterpret_cast<half2 *>(&res);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(h0[k]);
            const float2 b = __half22float2(h1[k]);
            const float2 c = __half22float2(h2[k]);
            const float2 d = __half22float2(h3[k]);
            hr[k] = __floats2half2_rn(a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y);
        }
        reinterpret_cast<uint4 *>(output)[idx] = res;
    }
}

// 4-GPU 2-Stage Par3 Push Reduce-Scatter + All-Gather (fixed dim3(8, 3), block=256, 4 rotating frames).
// Halves PCIe bytes per GPU vs 1-stage all-to-all (3*N -> 1.5*N) and pushes all 3 peers concurrently.
// Bit-exact rank-ordered FP32 reduction; 100% in-place safe (input == output, or residual == output allowed).
template <bool HasResidual = false>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16B2StageFp16Kernel4(
        const half * __restrict__ input, half * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush2SFlagPtrs4 allFlags,
        CustomArPush2SFlag4 * __restrict__ selfFlag,
        int sliceCount, int rank, CustomArPush16BPtrs4 peers,
        const half * __restrict__ residual = nullptr) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    const int p = blockIdx.y;
    const int tid = threadIdx.x;
    const int dstPeer = (rank + 1 + p) & 3;
    if (tid == 0) {
        sStep = selfFlag->step[b][p] + 1;
        selfFlag->step[b][p] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag & 3u);
    const size_t frameBase = size_t(frame) * kPush2SFrameBytes;
    const int stride = kPush2SBlocks * 256;
    const int tid0 = b * 256 + tid;

    // Stage 1: push dstPeer's 1/4 slice from input -> dstPeer's stage-1 slot[rank].
    const uint4 *in4 = reinterpret_cast<const uint4 *>(input);
    const int dstSliceBase = dstPeer * sliceCount;
    uint4 *s1Dst = reinterpret_cast<uint4 *>(
        peers.buf[dstPeer] + frameBase + size_t(rank) * kPush2SSlotBytes);
    for (int idx = tid0; idx < sliceCount; idx += stride) {
        s1Dst[idx] = in4[dstSliceBase + idx];
    }
    __syncthreads();
    if (tid == 0) {
        CustomArStoreRelease(&allFlags.flag[dstPeer]->arrive1[frame][b][rank], tag);
    }

    // Wait for all 3 peers to deliver chunk b of our own slice.
    if (tid < 3) {
        const int pr = (rank + 1 + tid) & 3;
        while (CustomArLoadAcquire(&selfFlag->arrive1[frame][b][pr]) != tag) {}
    }
    __syncthreads();

    // Stage 1 Reduce (FP32 exact rank order, optional fused + residual) + Stage 2 Push.
    uint4 myRes[6];
    const int mySliceBase = rank * sliceCount;
    const uint4 *res4 = HasResidual ? reinterpret_cast<const uint4 *>(residual) : nullptr;
    const uint4 *lb0 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 0 * kPush2SSlotBytes);
    const uint4 *lb1 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 1 * kPush2SSlotBytes);
    const uint4 *lb2 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 2 * kPush2SSlotBytes);
    const uint4 *lb3 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 3 * kPush2SSlotBytes);
    uint4 *s2Dst = reinterpret_cast<uint4 *>(
        peers.buf[dstPeer] + frameBase + size_t(rank) * kPush2SSlotBytes + kPush2SSliceBytes);
    int it = 0;
    for (int idx = tid0; idx < sliceCount; idx += stride, ++it) {
        const uint4 myVal = in4[mySliceBase + idx];
        const uint4 v0 = (rank == 0) ? myVal : __ldcg(lb0 + idx);
        const uint4 v1 = (rank == 1) ? myVal : __ldcg(lb1 + idx);
        const uint4 v2 = (rank == 2) ? myVal : __ldcg(lb2 + idx);
        const uint4 v3 = (rank == 3) ? myVal : __ldcg(lb3 + idx);
        uint4 rv{};
        if (HasResidual) {
            rv = res4[mySliceBase + idx];
        }
        uint4 res{};
        const half2 *h0 = reinterpret_cast<const half2 *>(&v0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&v1);
        const half2 *h2 = reinterpret_cast<const half2 *>(&v2);
        const half2 *h3 = reinterpret_cast<const half2 *>(&v3);
        const half2 *hrIn = reinterpret_cast<const half2 *>(&rv);
        half2 *hr = reinterpret_cast<half2 *>(&res);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(h0[k]);
            const float2 b2 = __half22float2(h1[k]);
            const float2 c = __half22float2(h2[k]);
            const float2 d = __half22float2(h3[k]);
            if (HasResidual) {
                const float2 e = __half22float2(hrIn[k]);
                hr[k] = __floats2half2_rn(a.x + b2.x + c.x + d.x + e.x, a.y + b2.y + c.y + d.y + e.y);
            } else {
                hr[k] = __floats2half2_rn(a.x + b2.x + c.x + d.x, a.y + b2.y + c.y + d.y);
            }
        }
        myRes[it] = res;
        s2Dst[idx] = res;
    }
    __syncthreads();
    if (tid == 0) {
        CustomArStoreRelease(&allFlags.flag[dstPeer]->arrive2[frame][b][rank], tag);
        if (p > 0) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                         :: "l"(&selfFlag->s1Read[frame][b][p]), "r"(tag) : "memory");
        }
    }

    // Stage 2 Wait + Write Output (guaranteeing p=1,2 finished reading input[mySlice] before p=0 writes output[mySlice]).
    if (tid == 0) {
        while (CustomArLoadAcquire(&selfFlag->arrive2[frame][b][dstPeer]) != tag) {}
    } else if (p == 0 && tid == 1) {
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                         : "=r"(cur) : "l"(&selfFlag->s1Read[frame][b][1]) : "memory");
        } while (cur != tag);
    } else if (p == 0 && tid == 2) {
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                         : "=r"(cur) : "l"(&selfFlag->s1Read[frame][b][2]) : "memory");
        } while (cur != tag);
    }
    __syncthreads();
    uint4 *out4 = reinterpret_cast<uint4 *>(output);
    const uint4 *s2Src = reinterpret_cast<const uint4 *>(
        localBuf + frameBase + size_t(dstPeer) * kPush2SSlotBytes + kPush2SSliceBytes);
    int it2 = 0;
    for (int idx = tid0; idx < sliceCount; idx += stride, ++it2) {
        out4[dstSliceBase + idx] = __ldcg(s2Src + idx);
        if (p == 0) {
            out4[mySliceBase + idx] = myRes[it2];
        }
    }
}

// 5-GPU 1-Stage Direct Push16B FP16 AllReduce (optional fused + residual, 3 rotating frames, <= 64 KiB).
constexpr size_t kPush16B5SlotBytes = 65536 + 128;
constexpr size_t kPush16B5FrameBytes = kPush16B5SlotBytes * 5;
struct CustomArPush16BPtrs5 { char *buf[5]; };
struct CustomArPush16BFlag5 {
    alignas(128) uint32_t arrive[3][16][5];
    alignas(128) uint32_t step[16];
};
struct CustomArPush16BFlagPtrs5 { CustomArPush16BFlag5 *flag[5]; };

// 5-GPU 2-Stage Par4 Push Reduce-Scatter + All-Gather (fixed dim3(8, 4), block=256, 4 rotating frames).
// 128 KiB/slice x 5 = 640 KiB total (covers Qwen3.8-27B H=5120 up to M=64 full C8 verify!).
constexpr int kPush2S5Blocks = 12;
constexpr size_t kPush2S5SliceBytes = 131072 + 128;
constexpr size_t kPush2S5SlotBytes = kPush2S5SliceBytes * 2;
constexpr size_t kPush2S5FrameBytes = kPush2S5SlotBytes * 5;
struct CustomArPush2SFlag5 {
    alignas(128) uint32_t arrive1[4][kPush2S5Blocks][5];
    alignas(128) uint32_t arrive2[4][kPush2S5Blocks][5];
    alignas(128) uint32_t s1Read[4][kPush2S5Blocks][4];
    alignas(128) uint32_t step[kPush2S5Blocks][4];
};
struct CustomArPush2SFlagPtrs5 { CustomArPush2SFlag5 *flag[5]; };

template <bool HasResidual = false>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16Kernel5(
        const half * __restrict__ input, half * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs5 allFlags,
        CustomArPush16BFlag5 * __restrict__ selfFlag,
        int packedCount, int rank, CustomArPush16BPtrs5 peers,
        const half * __restrict__ residual = nullptr) {
    __shared__ uint32_t sStep;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[blockIdx.x] + 1;
        selfFlag->step[blockIdx.x] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kPush16B5FrameBytes;
    const int stride = gridDim.x * blockDim.x;
    const int tid0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int p1 = (rank + 1 >= 5) ? (rank + 1 - 5) : (rank + 1);
    const int p2 = (rank + 2 >= 5) ? (rank + 2 - 5) : (rank + 2);
    const int p3 = (rank + 3 >= 5) ? (rank + 3 - 5) : (rank + 3);
    const int p4 = (rank + 4 >= 5) ? (rank + 4 - 5) : (rank + 4);
    for (int idx = tid0; idx < packedCount; idx += stride) {
        const uint4 myVal = reinterpret_cast<const uint4 *>(input)[idx];
        const size_t off = base + size_t(rank) * kPush16B5SlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(peers.buf[p1] + off) = myVal;
        *reinterpret_cast<uint4 *>(peers.buf[p2] + off) = myVal;
        *reinterpret_cast<uint4 *>(peers.buf[p3] + off) = myVal;
        *reinterpret_cast<uint4 *>(peers.buf[p4] + off) = myVal;
    }
    __syncthreads();
    if (threadIdx.x < 5 && threadIdx.x != rank) {
        CustomArStoreRelease(&allFlags.flag[threadIdx.x]->arrive[frame][blockIdx.x][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][blockIdx.x][threadIdx.x]) != tag) {}
    }
    __syncthreads();
    const uint4 *res4 = HasResidual ? reinterpret_cast<const uint4 *>(residual) : nullptr;
    for (int idx = tid0; idx < packedCount; idx += stride) {
        const uint4 myVal = reinterpret_cast<const uint4 *>(input)[idx];
        const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kPush16B5SlotBytes) + idx);
        const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kPush16B5SlotBytes) + idx);
        const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kPush16B5SlotBytes) + idx);
        const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kPush16B5SlotBytes) + idx);
        const uint4 v4 = (rank == 4) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 4 * kPush16B5SlotBytes) + idx);
        uint4 rv{};
        if (HasResidual) rv = res4[idx];
        uint4 res{};
        const half2 *h0 = reinterpret_cast<const half2 *>(&v0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&v1);
        const half2 *h2 = reinterpret_cast<const half2 *>(&v2);
        const half2 *h3 = reinterpret_cast<const half2 *>(&v3);
        const half2 *h4 = reinterpret_cast<const half2 *>(&v4);
        const half2 *hrIn = reinterpret_cast<const half2 *>(&rv);
        half2 *hr = reinterpret_cast<half2 *>(&res);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(h0[k]);
            const float2 b = __half22float2(h1[k]);
            const float2 c = __half22float2(h2[k]);
            const float2 d = __half22float2(h3[k]);
            const float2 e = __half22float2(h4[k]);
            if (HasResidual) {
                const float2 r = __half22float2(hrIn[k]);
                hr[k] = __floats2half2_rn(a.x + b.x + c.x + d.x + e.x + r.x,
                                          a.y + b.y + c.y + d.y + e.y + r.y);
            } else {
                hr[k] = __floats2half2_rn(a.x + b.x + c.x + d.x + e.x,
                                          a.y + b.y + c.y + d.y + e.y);
            }
        }
        reinterpret_cast<uint4 *>(output)[idx] = res;
    }
}

template <bool HasResidual = false>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16B2StageFp16Kernel5(
        const half * __restrict__ input, half * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush2SFlagPtrs5 allFlags,
        CustomArPush2SFlag5 * __restrict__ selfFlag,
        int sliceCount, int rank, CustomArPush16BPtrs5 peers,
        const half * __restrict__ residual = nullptr) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    const int p = blockIdx.y; // 0..3
    const int tid = threadIdx.x;
    int dstPeer = rank + 1 + p;
    if (dstPeer >= 5) dstPeer -= 5;
    if (tid == 0) {
        sStep = selfFlag->step[b][p] + 1;
        selfFlag->step[b][p] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag & 3u);
    const size_t frameBase = size_t(frame) * kPush2S5FrameBytes;
    const int stride = kPush2S5Blocks * 256;
    const int tid0 = b * 256 + tid;

    // Stage 1: push dstPeer's 1/5 slice from input -> dstPeer's stage-1 slot[rank].
    const uint4 *in4 = reinterpret_cast<const uint4 *>(input);
    const int dstSliceBase = dstPeer * sliceCount;
    uint4 *s1Dst = reinterpret_cast<uint4 *>(
        peers.buf[dstPeer] + frameBase + size_t(rank) * kPush2S5SlotBytes);
    for (int idx = tid0; idx < sliceCount; idx += stride) {
        s1Dst[idx] = in4[dstSliceBase + idx];
    }
    __syncthreads();
    if (tid == 0) {
        CustomArStoreRelease(&allFlags.flag[dstPeer]->arrive1[frame][b][rank], tag);
    }

    // Wait for all 4 peers to deliver chunk b of our own slice.
    if (tid < 4) {
        int pr = rank + 1 + tid;
        if (pr >= 5) pr -= 5;
        while (CustomArLoadAcquire(&selfFlag->arrive1[frame][b][pr]) != tag) {}
    }
    __syncthreads();

    // Stage 1 Reduce (FP32 exact rank order, optional fused + residual) + Stage 2 Push.
    uint4 myRes[5];
    const int mySliceBase = rank * sliceCount;
    const uint4 *res4 = HasResidual ? reinterpret_cast<const uint4 *>(residual) : nullptr;
    const uint4 *lb0 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 0 * kPush2S5SlotBytes);
    const uint4 *lb1 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 1 * kPush2S5SlotBytes);
    const uint4 *lb2 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 2 * kPush2S5SlotBytes);
    const uint4 *lb3 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 3 * kPush2S5SlotBytes);
    const uint4 *lb4 = reinterpret_cast<const uint4 *>(localBuf + frameBase + 4 * kPush2S5SlotBytes);
    uint4 *s2Dst = reinterpret_cast<uint4 *>(
        peers.buf[dstPeer] + frameBase + size_t(rank) * kPush2S5SlotBytes + kPush2S5SliceBytes);
    int it = 0;
    for (int idx = tid0; idx < sliceCount; idx += stride, ++it) {
        const uint4 myVal = in4[mySliceBase + idx];
        const uint4 v0 = (rank == 0) ? myVal : __ldcg(lb0 + idx);
        const uint4 v1 = (rank == 1) ? myVal : __ldcg(lb1 + idx);
        const uint4 v2 = (rank == 2) ? myVal : __ldcg(lb2 + idx);
        const uint4 v3 = (rank == 3) ? myVal : __ldcg(lb3 + idx);
        const uint4 v4 = (rank == 4) ? myVal : __ldcg(lb4 + idx);
        uint4 rv{};
        if (HasResidual) rv = res4[mySliceBase + idx];
        uint4 res{};
        const half2 *h0 = reinterpret_cast<const half2 *>(&v0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&v1);
        const half2 *h2 = reinterpret_cast<const half2 *>(&v2);
        const half2 *h3 = reinterpret_cast<const half2 *>(&v3);
        const half2 *h4 = reinterpret_cast<const half2 *>(&v4);
        const half2 *hrIn = reinterpret_cast<const half2 *>(&rv);
        half2 *hr = reinterpret_cast<half2 *>(&res);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(h0[k]);
            const float2 b2 = __half22float2(h1[k]);
            const float2 c = __half22float2(h2[k]);
            const float2 d = __half22float2(h3[k]);
            const float2 e = __half22float2(h4[k]);
            if (HasResidual) {
                const float2 r = __half22float2(hrIn[k]);
                hr[k] = __floats2half2_rn(a.x + b2.x + c.x + d.x + e.x + r.x,
                                          a.y + b2.y + c.y + d.y + e.y + r.y);
            } else {
                hr[k] = __floats2half2_rn(a.x + b2.x + c.x + d.x + e.x,
                                          a.y + b2.y + c.y + d.y + e.y);
            }
        }
        myRes[it] = res;
        s2Dst[idx] = res;
    }
    __syncthreads();
    if (tid == 0) {
        CustomArStoreRelease(&allFlags.flag[dstPeer]->arrive2[frame][b][rank], tag);
        if (p > 0) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                         :: "l"(&selfFlag->s1Read[frame][b][p]), "r"(tag) : "memory");
        }
    }

    // Stage 2 Wait + Write Output (guaranteeing p=1,2,3 finished reading input/residual[mySlice] before p=0 writes output[mySlice]).
    if (tid == 0) {
        while (CustomArLoadAcquire(&selfFlag->arrive2[frame][b][dstPeer]) != tag) {}
    } else if (p == 0 && tid >= 1 && tid <= 3) {
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                         : "=r"(cur) : "l"(&selfFlag->s1Read[frame][b][tid]) : "memory");
        } while (cur != tag);
    }
    __syncthreads();
    uint4 *out4 = reinterpret_cast<uint4 *>(output);
    const uint4 *s2Src = reinterpret_cast<const uint4 *>(
        localBuf + frameBase + size_t(dstPeer) * kPush2S5SlotBytes + kPush2S5SliceBytes);
    int it2 = 0;
    for (int idx = tid0; idx < sliceCount; idx += stride, ++it2) {
        out4[dstSliceBase + idx] = __ldcg(s2Src + idx);
        if (p == 0) {
            out4[mySliceBase + idx] = myRes[it2];
        }
    }
}

// M12A-v2: 4-CTA parallel HC-group Push16B FP16 AllReduce + HyperCombine + RMSNorm (STACK:0 LOCAL:0).
// Grid: dim3(4, rows), block: 256. CTA (0, row) pushes & syncs across 4 GPUs, signals localReady[frame][row],
// then all 4 CTAs (g=0..3) compute their HC group in parallel on 4 SMs!
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16CombineRmsNormKernel4(
        const half * __restrict__ blockIn,
        const float * __restrict__ hyperInput,
        const float * __restrict__ injection,
        const float * __restrict__ normWeight,
        float * __restrict__ residualOut,
        float * __restrict__ normalizedOut,
        half * __restrict__ normalizedHalfOut,
        float eps, int shardRank,
        char * __restrict__ localBuf,
        char * __restrict__ peerA, char * __restrict__ peerB, char * __restrict__ peerC,
        CustomArCombineFlag4 * __restrict__ flagA,
        CustomArCombineFlag4 * __restrict__ flagB,
        CustomArCombineFlag4 * __restrict__ flagC,
        CustomArCombineFlag4 * __restrict__ selfFlag,
        int rank, int totalRows, size_t frameBytes) {
    __shared__ uint32_t sStep;
    __shared__ float sWarp[8];
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int row = blockIdx.y; row < totalRows; row += gridDim.y) {
    if (tid == 0) {
        sStep = selfFlag->step[row][g] + 1;
        selfFlag->step[row][g] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * frameBytes;
    const int idx = row * 256 + tid;
    uint4 myVal;
    if (g == 0) {
        myVal = reinterpret_cast<const uint4 *>(blockIn)[idx];
        const size_t off = base + size_t(rank) * kCustomArCombinePushSlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(peerA + off) = myVal;
        *reinterpret_cast<uint4 *>(peerB + off) = myVal;
        *reinterpret_cast<uint4 *>(peerC + off) = myVal;
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&flagA->arrive[frame][row][rank], tag);
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][row][(rank + 1) & 3]) != tag) {}
        } else if (tid == 1) {
            CustomArStoreRelease(&flagB->arrive[frame][row][rank], tag);
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][row][(rank + 2) & 3]) != tag) {}
        } else if (tid == 2) {
            CustomArStoreRelease(&flagC->arrive[frame][row][rank], tag);
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][row][(rank + 3) & 3]) != tag) {}
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                         :: "l"(&selfFlag->localReady[frame][row]), "r"(tag) : "memory");
        }
    } else {
        if (tid == 0) {
            uint32_t cur = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                             : "=r"(cur) : "l"(&selfFlag->localReady[frame][row]) : "memory");
            } while (cur != tag);
        }
        __syncthreads();
        myVal = reinterpret_cast<const uint4 *>(blockIn)[idx];
    }

    const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArCombinePushSlotBytes) + idx);
    auto reducePair = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> float2 {
        const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u0));
        const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&u1));
        const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&u2));
        const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&u3));
        return __half22float2(__floats2half2_rn(a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y));
    };
    const float2 rp0 = reducePair(v0.x, v1.x, v2.x, v3.x);
    const float2 rp1 = reducePair(v0.y, v1.y, v2.y, v3.y);
    const float2 rp2 = reducePair(v0.z, v1.z, v2.z, v3.z);
    const float2 rp3 = reducePair(v0.w, v1.w, v2.w, v3.w);

    const int colOff = tid * 8;
    const bool inShard = (shardRank < 0) || (tid >= shardRank * 64 && tid < (shardRank + 1) * 64);
    const int shardLocalCol = (shardRank >= 0) ? ((tid - shardRank * 64) * 8) : colOff;
    const float inj = __ldg(injection + size_t(row) * 4 + g);
    const size_t gOff = size_t(row) * 8192 + size_t(g) * 2048 + colOff;
    const size_t wOff = size_t(g) * 2048 + colOff;
    const float4 hi0 = *reinterpret_cast<const float4 *>(hyperInput + gOff);
    const float4 hi1 = *reinterpret_cast<const float4 *>(hyperInput + gOff + 4);
    const float4 r0 = make_float4(fmaf(rp0.x, inj, hi0.x), fmaf(rp0.y, inj, hi0.y),
                                  fmaf(rp1.x, inj, hi0.z), fmaf(rp1.y, inj, hi0.w));
    const float4 r1 = make_float4(fmaf(rp2.x, inj, hi1.x), fmaf(rp2.y, inj, hi1.y),
                                  fmaf(rp3.x, inj, hi1.z), fmaf(rp3.y, inj, hi1.w));
    *reinterpret_cast<float4 *>(residualOut + gOff) = r0;
    *reinterpret_cast<float4 *>(residualOut + gOff + 4) = r1;
    float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w +
               r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    const float totSq = (sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3]) +
                        (sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]);
    const float invRms = rsqrtf(totSq * (1.0f / 2048.0f) + eps);
    if (inShard) {
        const float4 w0 = __ldg(reinterpret_cast<const float4 *>(normWeight + wOff));
        const float4 w1 = __ldg(reinterpret_cast<const float4 *>(normWeight + wOff + 4));
        const float4 n0 = make_float4(r0.x * invRms * w0.x, r0.y * invRms * w0.y,
                                      r0.z * invRms * w0.z, r0.w * invRms * w0.w);
        const float4 n1 = make_float4(r1.x * invRms * w1.x, r1.y * invRms * w1.y,
                                      r1.z * invRms * w1.z, r1.w * invRms * w1.w);
        const size_t nOff = (shardRank < 0)
            ? gOff
            : (size_t(row) * 2048 + size_t(g) * 512 + shardLocalCol);
        if (normalizedOut) {
            *reinterpret_cast<float4 *>(normalizedOut + nOff) = n0;
            *reinterpret_cast<float4 *>(normalizedOut + nOff + 4) = n1;
        }
        if (normalizedHalfOut && shardRank < 0) {
            const half2 q0 = __floats2half2_rn(n0.x, n0.y);
            const half2 q1 = __floats2half2_rn(n0.z, n0.w);
            const half2 q2 = __floats2half2_rn(n1.x, n1.y);
            const half2 q3 = __floats2half2_rn(n1.z, n1.w);
            const uint4 hp = make_uint4(
                *reinterpret_cast<const uint32_t *>(&q0),
                *reinterpret_cast<const uint32_t *>(&q1),
                *reinterpret_cast<const uint32_t *>(&q2),
                *reinterpret_cast<const uint32_t *>(&q3));
            *reinterpret_cast<uint4 *>(normalizedHalfOut + gOff) = hp;
        }
    }
    __syncthreads();
    }
}

// Stage 2 W3 + Wave 4B Split-Plane 5->4: 3-SM parallel-peer-push + optional rank-4 MoE arrival CombineRmsNorm4.
template <bool HasRank4 = false>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16CombineRmsNormPar3Kernel4(
        const half * __restrict__ blockIn,
        const float * __restrict__ hyperInput,
        const float * __restrict__ injection,
        const float * __restrict__ normWeight,
        float * __restrict__ residualOut,
        float * __restrict__ normalizedOut,
        half * __restrict__ normalizedHalfOut,
        float eps, int shardRank,
        char * __restrict__ localBuf,
        char * __restrict__ peerA, char * __restrict__ peerB, char * __restrict__ peerC,
        CustomArCombineFlag4 * __restrict__ flagA,
        CustomArCombineFlag4 * __restrict__ flagB,
        CustomArCombineFlag4 * __restrict__ flagC,
        CustomArCombineFlag4 * __restrict__ selfFlag,
        int rank, int totalRows, size_t frameBytes) {
    __shared__ uint32_t sStep;
    __shared__ uint32_t sMoeStep;
    __shared__ float sWarp[8];
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int row = blockIdx.y; row < totalRows; row += gridDim.y) {
    if (tid == 0) {
        sStep = selfFlag->step[row][g] + 1;
        selfFlag->step[row][g] = sStep;
        if constexpr (HasRank4) {
            sMoeStep = selfFlag->moeStep[row][g] + 1;
            selfFlag->moeStep[row][g] = sMoeStep;
        }
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * frameBytes;
    const uint32_t moeTag = HasRank4 ? sMoeStep : 0u;
    const int moeFrame = HasRank4 ? int(moeTag % 3) : 0;
    const int idx = row * 256 + tid;
    const uint4 myVal = reinterpret_cast<const uint4 *>(blockIn)[idx];
    if (g < 3) {
        char *dstPeer = (g == 0) ? peerA : (g == 1 ? peerB : peerC);
        CustomArCombineFlag4 *dstFlag = (g == 0) ? flagA : (g == 1 ? flagB : flagC);
        const size_t off = base + size_t(rank) * kCustomArCombinePushSlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(dstPeer + off) = myVal;
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&dstFlag->arrive[frame][row][rank], tag);
        }
    }
    if (tid < 3) {
        const int peerRank = (rank + 1 + tid) & 3;
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][row][peerRank]) != tag) {}
    } else if constexpr (HasRank4) {
        if (tid == 3) {
            while (CustomArLoadAcquire(&selfFlag->moeArrive4[moeFrame][row]) != moeTag) {}
        }
    }
    __syncthreads();

    const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArCombinePushSlotBytes) + idx);
    const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArCombinePushSlotBytes) + idx);
    uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HasRank4) {
        const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
        v4 = __ldcg(reinterpret_cast<const uint4 *>(localBuf + moeBase) + idx);
    }
    auto reducePair = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4) -> float2 {
        const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u0));
        const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&u1));
        const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&u2));
        const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&u3));
        float sx = a.x + b.x + c.x + d.x;
        float sy = a.y + b.y + c.y + d.y;
        if constexpr (HasRank4) {
            const float2 e = __half22float2(*reinterpret_cast<const half2 *>(&u4));
            sx += e.x;
            sy += e.y;
        }
        return __half22float2(__floats2half2_rn(sx, sy));
    };
    const float2 rp0 = reducePair(v0.x, v1.x, v2.x, v3.x, v4.x);
    const float2 rp1 = reducePair(v0.y, v1.y, v2.y, v3.y, v4.y);
    const float2 rp2 = reducePair(v0.z, v1.z, v2.z, v3.z, v4.z);
    const float2 rp3 = reducePair(v0.w, v1.w, v2.w, v3.w, v4.w);

    const int colOff = tid * 8;
    const bool inShard = (shardRank < 0) || (tid >= shardRank * 64 && tid < (shardRank + 1) * 64);
    const int shardLocalCol = (shardRank >= 0) ? ((tid - shardRank * 64) * 8) : colOff;
    const float inj = __ldg(injection + size_t(row) * 4 + g);
    const size_t gOff = size_t(row) * 8192 + size_t(g) * 2048 + colOff;
    const size_t wOff = size_t(g) * 2048 + colOff;
    const float4 hi0 = *reinterpret_cast<const float4 *>(hyperInput + gOff);
    const float4 hi1 = *reinterpret_cast<const float4 *>(hyperInput + gOff + 4);
    const float4 r0 = make_float4(fmaf(rp0.x, inj, hi0.x), fmaf(rp0.y, inj, hi0.y),
                                  fmaf(rp1.x, inj, hi0.z), fmaf(rp1.y, inj, hi0.w));
    const float4 r1 = make_float4(fmaf(rp2.x, inj, hi1.x), fmaf(rp2.y, inj, hi1.y),
                                  fmaf(rp3.x, inj, hi1.z), fmaf(rp3.y, inj, hi1.w));
    *reinterpret_cast<float4 *>(residualOut + gOff) = r0;
    *reinterpret_cast<float4 *>(residualOut + gOff + 4) = r1;
    float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w +
               r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    const float totSq = (sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3]) +
                        (sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]);
    const float invRms = rsqrtf(totSq * (1.0f / 2048.0f) + eps);
    if (inShard) {
        const float4 w0 = __ldg(reinterpret_cast<const float4 *>(normWeight + wOff));
        const float4 w1 = __ldg(reinterpret_cast<const float4 *>(normWeight + wOff + 4));
        const float4 n0 = make_float4(r0.x * invRms * w0.x, r0.y * invRms * w0.y,
                                      r0.z * invRms * w0.z, r0.w * invRms * w0.w);
        const float4 n1 = make_float4(r1.x * invRms * w1.x, r1.y * invRms * w1.y,
                                      r1.z * invRms * w1.z, r1.w * invRms * w1.w);
        const size_t nOff = (shardRank < 0)
            ? gOff
            : (size_t(row) * 2048 + size_t(g) * 512 + shardLocalCol);
        if (normalizedOut) {
            *reinterpret_cast<float4 *>(normalizedOut + nOff) = n0;
            *reinterpret_cast<float4 *>(normalizedOut + nOff + 4) = n1;
        }
        if (normalizedHalfOut && shardRank < 0) {
            const half2 q0 = __floats2half2_rn(n0.x, n0.y);
            const half2 q1 = __floats2half2_rn(n0.z, n0.w);
            const half2 q2 = __floats2half2_rn(n1.x, n1.y);
            const half2 q3 = __floats2half2_rn(n1.z, n1.w);
            const uint4 hp = make_uint4(
                *reinterpret_cast<const uint32_t *>(&q0),
                *reinterpret_cast<const uint32_t *>(&q1),
                *reinterpret_cast<const uint32_t *>(&q2),
                *reinterpret_cast<const uint32_t *>(&q3));
            *reinterpret_cast<uint4 *>(normalizedHalfOut + gOff) = hp;
        }
    }
    __syncthreads();
    }
}

// Wave 4A + Wave 4B + Wave 4C-1b Bucket-Batched Split-Plane 5->4:
// 2-Stage Reduce-Scatter + All-Gather Par3 Push16B CombineRmsNorm4.
// Batches all numMyRows = (totalRows - 1 - b) / gridDim.y + 1 rows per bucket b into
// ONE Stage-1 fence & ONE Stage-2 fence with 100% active threads at C8 & 128B-padded flags.
template <bool HasRank4 = false>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16CombineRmsNorm2SPar3Kernel4(
        const half * __restrict__ blockIn,
        const float * __restrict__ hyperInput,
        const float * __restrict__ injection,
        const float * __restrict__ normWeight,
        float * __restrict__ residualOut,
        float * __restrict__ normalizedOut,
        half * __restrict__ normalizedHalfOut,
        float eps, int shardRank,
        char * __restrict__ localBuf,
        char * __restrict__ peerA, char * __restrict__ peerB, char * __restrict__ peerC,
        CustomArCombineFlag4 * __restrict__ flagA,
        CustomArCombineFlag4 * __restrict__ flagB,
        CustomArCombineFlag4 * __restrict__ flagC,
        CustomArCombineFlag4 * __restrict__ selfFlag,
        int rank, int totalRows, size_t frameBytes) {
    __shared__ uint32_t sStep;
    __shared__ uint32_t sMoeStep;
    __shared__ float sWarp[8];
    __shared__ uint4 sMySlice[6 * 64]; // max 64 rows / 12 buckets <= 6 rows/bucket (6 KiB smem)
    constexpr size_t kS2Off = 65536; // 64 rows * 64 uint4 * 16 B <= kCustomArCombinePushSlotBytes (256 KiB)
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= totalRows) return;
    const int numMyRows = (totalRows - 1 - b) / int(gridDim.y) + 1;
    const int totalVecs = numMyRows * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dstPeer = (rank + 1 + g) & 3;
    char *dstBuf = (g == 0) ? peerA : (g == 1 ? peerB : peerC);
    CustomArCombineFlag4 *dstFlag = (g == 0) ? flagA : (g == 1 ? flagB : flagC);

    if (tid == 0) {
        sStep = selfFlag->bStep[b][g][0] + 1;
        selfFlag->bStep[b][g][0] = sStep;
        if constexpr (HasRank4) {
            sMoeStep = selfFlag->bMoeStep[b][g][0] + 1;
            selfFlag->bMoeStep[b][g][0] = sMoeStep;
        }
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * frameBytes;
    const uint32_t moeTag = HasRank4 ? sMoeStep : 0u;
    const int moeFrame = HasRank4 ? int(moeTag % 3) : 0;

    // Stage 1: Reduce-Scatter — batch all numMyRows for dstPeer's 1/4 slice before ONE release.
    if (g < 3) {
        for (int k = tid; k < totalVecs; k += 256) {
            const int rIdx = k >> 6;
            const int sub = k & 63;
            const int row = b + rIdx * int(gridDim.y);
            const uint4 v = reinterpret_cast<const uint4 *>(blockIn)[row * 256 + dstPeer * 64 + sub];
            const size_t off = base + size_t(rank) * kCustomArCombinePushSlotBytes + size_t(row * 64 + sub) * 16;
            *reinterpret_cast<uint4 *>(dstBuf + off) = v;
        }
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&dstFlag->bArrive[frame][b][rank][0], tag);
        }
    }
    if (tid < 3) {
        const int peerRank = (rank + 1 + tid) & 3;
        while (CustomArLoadAcquire(&selfFlag->bArrive[frame][b][peerRank][0]) != tag) {}
    } else if constexpr (HasRank4) {
        if (tid == 3) {
            while (CustomArLoadAcquire(&selfFlag->bMoeArrive4[moeFrame][b][0]) != moeTag) {}
        }
    }
    __syncthreads();

    // Reduce our own 1/4 slice in exact FP32 rank order + Stage 2 All-Gather batch push.
    for (int k = tid; k < totalVecs; k += 256) {
        const int rIdx = k >> 6;
        const int sub = k & 63;
        const int row = b + rIdx * int(gridDim.y);
        const int sIdx = row * 64 + sub;
        const uint4 myVal = reinterpret_cast<const uint4 *>(blockIn)[row * 256 + rank * 64 + sub];
        const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArCombinePushSlotBytes) + sIdx);
        const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArCombinePushSlotBytes) + sIdx);
        const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArCombinePushSlotBytes) + sIdx);
        const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArCombinePushSlotBytes) + sIdx);
        uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HasRank4) {
            const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
            v4 = __ldcg(reinterpret_cast<const uint4 *>(localBuf + moeBase) + sIdx);
        }
        auto reduceHalf2 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4) -> uint32_t {
            const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u0));
            const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
            const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&u2));
            const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&u3));
            float sx = a.x + b2.x + c.x + d.x;
            float sy = a.y + b2.y + c.y + d.y;
            if constexpr (HasRank4) {
                const float2 e = __half22float2(*reinterpret_cast<const half2 *>(&u4));
                sx += e.x;
                sy += e.y;
            }
            const half2 h = __floats2half2_rn(sx, sy);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        const uint4 res = make_uint4(
            reduceHalf2(v0.x, v1.x, v2.x, v3.x, v4.x),
            reduceHalf2(v0.y, v1.y, v2.y, v3.y, v4.y),
            reduceHalf2(v0.z, v1.z, v2.z, v3.z, v4.z),
            reduceHalf2(v0.w, v1.w, v2.w, v3.w, v4.w));
        sMySlice[k] = res;
        if (g < 3) {
            const size_t off2 = base + size_t(rank) * kCustomArCombinePushSlotBytes + kS2Off + size_t(sIdx) * 16;
            *reinterpret_cast<uint4 *>(dstBuf + off2) = res;
        }
    }
    __syncthreads();
    if (g < 3 && tid == 0) {
        CustomArStoreRelease(&dstFlag->bArrive2[frame][b][rank][0], tag);
    }
    if (tid < 3) {
        const int peerRank = (rank + 1 + tid) & 3;
        while (CustomArLoadAcquire(&selfFlag->bArrive2[frame][b][peerRank][0]) != tag) {}
    }
    __syncthreads();

    const int q = tid >> 6;
    const int sub = tid & 63;
    const int colOff = tid * 8;
    const bool inShard = (shardRank < 0) || (tid >= shardRank * 64 && tid < (shardRank + 1) * 64);
    const int shardLocalCol = (shardRank >= 0) ? ((tid - shardRank * 64) * 8) : colOff;
    const size_t wOff = size_t(g) * 2048 + colOff;
    const float4 w0 = inShard ? __ldg(reinterpret_cast<const float4 *>(normWeight + wOff)) : make_float4(0, 0, 0, 0);
    const float4 w1 = inShard ? __ldg(reinterpret_cast<const float4 *>(normWeight + wOff + 4)) : make_float4(0, 0, 0, 0);

    for (int rIdx = 0; rIdx < numMyRows; ++rIdx) {
        const int row = b + rIdx * int(gridDim.y);
        const uint4 red = (q == rank)
            ? sMySlice[rIdx * 64 + sub]
            : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + size_t(q) * kCustomArCombinePushSlotBytes + kS2Off) + row * 64 + sub);
        const float2 rp0 = __half22float2(*reinterpret_cast<const half2 *>(&red.x));
        const float2 rp1 = __half22float2(*reinterpret_cast<const half2 *>(&red.y));
        const float2 rp2 = __half22float2(*reinterpret_cast<const half2 *>(&red.z));
        const float2 rp3 = __half22float2(*reinterpret_cast<const half2 *>(&red.w));

        const float inj = __ldg(injection + size_t(row) * 4 + g);
        const size_t gOff = size_t(row) * 8192 + size_t(g) * 2048 + colOff;
        const float4 hi0 = *reinterpret_cast<const float4 *>(hyperInput + gOff);
        const float4 hi1 = *reinterpret_cast<const float4 *>(hyperInput + gOff + 4);
        const float4 r0 = make_float4(fmaf(rp0.x, inj, hi0.x), fmaf(rp0.y, inj, hi0.y),
                                      fmaf(rp1.x, inj, hi0.z), fmaf(rp1.y, inj, hi0.w));
        const float4 r1 = make_float4(fmaf(rp2.x, inj, hi1.x), fmaf(rp2.y, inj, hi1.y),
                                      fmaf(rp3.x, inj, hi1.z), fmaf(rp3.y, inj, hi1.w));
        *reinterpret_cast<float4 *>(residualOut + gOff) = r0;
        *reinterpret_cast<float4 *>(residualOut + gOff + 4) = r1;
        float sq = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w +
                   r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
        if (lane == 0) sWarp[warp] = sq;
        __syncthreads();
        const float totSq = (sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3]) +
                            (sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]);
        const float invRms = rsqrtf(totSq * (1.0f / 2048.0f) + eps);
        if (inShard) {
            const float4 n0 = make_float4(r0.x * invRms * w0.x, r0.y * invRms * w0.y,
                                          r0.z * invRms * w0.z, r0.w * invRms * w0.w);
            const float4 n1 = make_float4(r1.x * invRms * w1.x, r1.y * invRms * w1.y,
                                          r1.z * invRms * w1.z, r1.w * invRms * w1.w);
            const size_t nOff = (shardRank < 0)
                ? gOff
                : (size_t(row) * 2048 + size_t(g) * 512 + shardLocalCol);
            if (normalizedOut) {
                *reinterpret_cast<float4 *>(normalizedOut + nOff) = n0;
                *reinterpret_cast<float4 *>(normalizedOut + nOff + 4) = n1;
            }
            if (normalizedHalfOut && shardRank < 0) {
                const half2 q0 = __floats2half2_rn(n0.x, n0.y);
                const half2 q1 = __floats2half2_rn(n0.z, n0.w);
                const half2 q2 = __floats2half2_rn(n1.x, n1.y);
                const half2 q3 = __floats2half2_rn(n1.z, n1.w);
                const uint4 hp = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&q0),
                    *reinterpret_cast<const uint32_t *>(&q1),
                    *reinterpret_cast<const uint32_t *>(&q2),
                    *reinterpret_cast<const uint32_t *>(&q3));
                *reinterpret_cast<uint4 *>(normalizedHalfOut + gOff) = hp;
            }
        }
        __syncthreads();
    }
}

// Wave 4B + Wave 4C-1b Bucket-Batched Split-Plane 5->4 Rank 4 MoE Producer.
template <bool TwoStage>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BMoeRank4Kernel(
        const half * __restrict__ blockIn,
        CustomArPush16BPtrs4 attnPeers,
        CustomArCombineFlagPtrs4 attnFlags,
        CustomArCombineFlag4 * __restrict__ rank4StepFlag,
        int totalRows, size_t frameBytes) {
    __shared__ uint32_t sMoeStep;
    const int dstRank = blockIdx.x; // 0..3
    const int b = blockIdx.y;
    if (b >= totalRows) return;
    const int tid = threadIdx.x;
    char *dstBuf = attnPeers.buf[dstRank];
    CustomArCombineFlag4 *dstFlag = attnFlags.flag[dstRank];
    if constexpr (TwoStage) {
        const int numMyRows = (totalRows - 1 - b) / int(gridDim.y) + 1;
        const int totalVecs = numMyRows * 64;
        if (tid == 0) {
            sMoeStep = rank4StepFlag->bMoeStep[b][dstRank][0] + 1;
            rank4StepFlag->bMoeStep[b][dstRank][0] = sMoeStep;
        }
        __syncthreads();
        const uint32_t moeTag = sMoeStep;
        const int moeFrame = int(moeTag % 3);
        const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
        for (int k = tid; k < totalVecs; k += 256) {
            const int rIdx = k >> 6;
            const int sub = k & 63;
            const int row = b + rIdx * int(gridDim.y);
            const uint4 v = reinterpret_cast<const uint4 *>(blockIn)[row * 256 + dstRank * 64 + sub];
            *reinterpret_cast<uint4 *>(dstBuf + moeBase + size_t(row * 64 + sub) * 16) = v;
        }
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&dstFlag->bMoeArrive4[moeFrame][b][0], moeTag);
        }
    } else {
        for (int row = b; row < totalRows; row += gridDim.y) {
            if (tid == 0) {
                sMoeStep = rank4StepFlag->moeStep[row][dstRank] + 1;
                rank4StepFlag->moeStep[row][dstRank] = sMoeStep;
            }
            __syncthreads();
            const uint32_t moeTag = sMoeStep;
            const int moeFrame = int(moeTag % 3);
            const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
            const int idx = row * 256 + tid;
            const uint4 v = reinterpret_cast<const uint4 *>(blockIn)[idx];
            *reinterpret_cast<uint4 *>(dstBuf + moeBase + size_t(idx) * 16) = v;
            __syncthreads();
            if (tid == 0) {
                CustomArStoreRelease(&dstFlag->moeArrive4[moeFrame][row], moeTag);
            }
            __syncthreads();
        }
    }
}

// Wave 4B + Wave 4C-1b Bucket-Batched Split-Plane 5->4 Unfused In-Place FP16 MoE Reduce.
template <bool TwoStage>
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BFp16MoeReduce5to4Kernel(
        half * __restrict__ blockInOut,
        char * __restrict__ localBuf,
        char * __restrict__ peerA, char * __restrict__ peerB, char * __restrict__ peerC,
        CustomArCombineFlag4 * __restrict__ flagA,
        CustomArCombineFlag4 * __restrict__ flagB,
        CustomArCombineFlag4 * __restrict__ flagC,
        CustomArCombineFlag4 * __restrict__ selfFlag,
        int rank, int totalRows, size_t frameBytes) {
    __shared__ uint32_t sStep;
    __shared__ uint32_t sMoeStep;
    __shared__ uint4 sMySlice[6 * 64];
    constexpr size_t kS2Off = 65536;
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= totalRows) return;
    const int tid = threadIdx.x;
    const int dstPeer = (rank + 1 + g) & 3;
    char *dstBuf = (g == 0) ? peerA : (g == 1 ? peerB : peerC);
    CustomArCombineFlag4 *dstFlag = (g == 0) ? flagA : (g == 1 ? flagB : flagC);

    if constexpr (TwoStage) {
        const int numMyRows = (totalRows - 1 - b) / int(gridDim.y) + 1;
        const int totalVecs = numMyRows * 64;
        if (tid == 0) {
            sStep = selfFlag->bStep[b][g][0] + 1;
            sMoeStep = selfFlag->bMoeStep[b][g][0] + 1;
            selfFlag->bMoeStep[b][g][0] = sMoeStep;
            if (g == 0 || g == 3) {
                selfFlag->bStep[b][g][0] = sStep;
            }
        }
        __syncthreads();
        const uint32_t tag = sStep;
        const int frame = int(tag % 3);
        const size_t base = size_t(frame) * frameBytes;
        const uint32_t moeTag = sMoeStep;
        const int moeFrame = int(moeTag % 3);

        if (g < 3) {
            for (int k = tid; k < totalVecs; k += 256) {
                const int rIdx = k >> 6;
                const int sub = k & 63;
                const int row = b + rIdx * int(gridDim.y);
                const uint4 v = reinterpret_cast<const uint4 *>(blockInOut)[row * 256 + dstPeer * 64 + sub];
                const size_t off = base + size_t(rank) * kCustomArCombinePushSlotBytes + size_t(row * 64 + sub) * 16;
                *reinterpret_cast<uint4 *>(dstBuf + off) = v;
            }
            __syncthreads();
            if (tid == 0) {
                CustomArStoreRelease(&dstFlag->bArrive[frame][b][rank][0], tag);
            }
            if (tid < 3) {
                const int peerRank = (rank + 1 + tid) & 3;
                while (CustomArLoadAcquire(&selfFlag->bArrive[frame][b][peerRank][0]) != tag) {}
            } else if (tid == 3) {
                while (CustomArLoadAcquire(&selfFlag->bMoeArrive4[moeFrame][b][0]) != moeTag) {}
            }
            __syncthreads();
            for (int k = tid; k < totalVecs; k += 256) {
                const int rIdx = k >> 6;
                const int sub = k & 63;
                const int row = b + rIdx * int(gridDim.y);
                const int sIdx = row * 64 + sub;
                const uint4 myQuarterVal = reinterpret_cast<const uint4 *>(blockInOut)[row * 256 + rank * 64 + sub];
                const uint4 v0 = (rank == 0) ? myQuarterVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArCombinePushSlotBytes) + sIdx);
                const uint4 v1 = (rank == 1) ? myQuarterVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArCombinePushSlotBytes) + sIdx);
                const uint4 v2 = (rank == 2) ? myQuarterVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArCombinePushSlotBytes) + sIdx);
                const uint4 v3 = (rank == 3) ? myQuarterVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArCombinePushSlotBytes) + sIdx);
                const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
                const uint4 v4 = __ldcg(reinterpret_cast<const uint4 *>(localBuf + moeBase) + sIdx);
                auto reduceHalf2 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4) -> uint32_t {
                    const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u0));
                    const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
                    const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&u2));
                    const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&u3));
                    const float2 e = __half22float2(*reinterpret_cast<const half2 *>(&u4));
                    const half2 h = __floats2half2_rn(a.x + b2.x + c.x + d.x + e.x, a.y + b2.y + c.y + d.y + e.y);
                    return *reinterpret_cast<const uint32_t *>(&h);
                };
                const uint4 res = make_uint4(
                    reduceHalf2(v0.x, v1.x, v2.x, v3.x, v4.x),
                    reduceHalf2(v0.y, v1.y, v2.y, v3.y, v4.y),
                    reduceHalf2(v0.z, v1.z, v2.z, v3.z, v4.z),
                    reduceHalf2(v0.w, v1.w, v2.w, v3.w, v4.w));
                if (g == 0) sMySlice[k] = res;
                const size_t off2 = base + size_t(rank) * kCustomArCombinePushSlotBytes + kS2Off + size_t(sIdx) * 16;
                *reinterpret_cast<uint4 *>(dstBuf + off2) = res;
            }
            __syncthreads();
            if (tid == 0) {
                CustomArStoreRelease(&dstFlag->bArrive2[frame][b][rank][0], tag);
                if (g == 1 || g == 2) {
                    asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                                 :: "l"(&selfFlag->bStep[b][g][0]), "r"(tag) : "memory");
                }
            }
        }
        if (g == 0) {
            if (tid < 3) {
                const int peerRank = (rank + 1 + tid) & 3;
                while (CustomArLoadAcquire(&selfFlag->bArrive2[frame][b][peerRank][0]) != tag) {}
            } else if (tid == 3 || tid == 4) {
                const int wg = tid - 2; // 1 or 2
                uint32_t cur = 0;
                do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                                 : "=r"(cur) : "l"(&selfFlag->bStep[b][wg][0]) : "memory");
                } while (cur != tag);
            }
            __syncthreads();
            const int q = tid >> 6;
            const int sub = tid & 63;
            for (int rIdx = 0; rIdx < numMyRows; ++rIdx) {
                const int row = b + rIdx * int(gridDim.y);
                const uint4 red = (q == rank)
                    ? sMySlice[rIdx * 64 + sub]
                    : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + size_t(q) * kCustomArCombinePushSlotBytes + kS2Off) + row * 64 + sub);
                reinterpret_cast<uint4 *>(blockInOut)[row * 256 + tid] = red;
            }
        }
        return;
    }

    for (int row = b; row < totalRows; row += gridDim.y) {
        if (tid == 0) {
            sStep = selfFlag->step[row][g] + 1;
            sMoeStep = selfFlag->moeStep[row][g] + 1;
            selfFlag->moeStep[row][g] = sMoeStep;
            if (g == 0 || g == 3) {
                selfFlag->step[row][g] = sStep;
            }
        }
        __syncthreads();
        const uint32_t tag = sStep;
        const int frame = int(tag % 3);
        const size_t base = size_t(frame) * frameBytes;
        const uint32_t moeTag = sMoeStep;
        const int moeFrame = int(moeTag % 3);
        const int idx = row * 256 + tid;
        uint4 myVal = make_uint4(0u, 0u, 0u, 0u);
        if (g < 3) {
            myVal = reinterpret_cast<const uint4 *>(blockInOut)[idx];
            const size_t off = base + size_t(rank) * kCustomArCombinePushSlotBytes + size_t(idx) * 16;
            *reinterpret_cast<uint4 *>(dstBuf + off) = myVal;
            __syncthreads();
            if (tid == 0) {
                CustomArStoreRelease(&dstFlag->arrive[frame][row][rank], tag);
                if (g == 1 || g == 2) {
                    asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
                                 :: "l"(&selfFlag->step[row][g]), "r"(tag) : "memory");
                }
            }
        }
        if (g == 0) {
            if (tid < 3) {
                const int peerRank = (rank + 1 + tid) & 3;
                while (CustomArLoadAcquire(&selfFlag->arrive[frame][row][peerRank]) != tag) {}
            } else if (tid == 3) {
                while (CustomArLoadAcquire(&selfFlag->moeArrive4[moeFrame][row]) != moeTag) {}
            } else if (tid == 4 || tid == 5) {
                const int wg = tid - 3; // 1 or 2
                uint32_t cur = 0;
                do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                                 : "=r"(cur) : "l"(&selfFlag->step[row][wg]) : "memory");
                } while (cur != tag);
            }
            __syncthreads();
            const uint4 v0 = (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArCombinePushSlotBytes) + idx);
            const uint4 v1 = (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArCombinePushSlotBytes) + idx);
            const uint4 v2 = (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArCombinePushSlotBytes) + idx);
            const uint4 v3 = (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArCombinePushSlotBytes) + idx);
            const size_t moeBase = size_t(moeFrame) * frameBytes + 4 * kCustomArCombinePushSlotBytes;
            const uint4 v4 = __ldcg(reinterpret_cast<const uint4 *>(localBuf + moeBase) + idx);
            auto reduceHalf2 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4) -> uint32_t {
                const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u0));
                const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
                const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&u2));
                const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&u3));
                const float2 e = __half22float2(*reinterpret_cast<const half2 *>(&u4));
                const half2 h = __floats2half2_rn(a.x + b2.x + c.x + d.x + e.x, a.y + b2.y + c.y + d.y + e.y);
                return *reinterpret_cast<const uint32_t *>(&h);
            };
            reinterpret_cast<uint4 *>(blockInOut)[idx] = make_uint4(
                reduceHalf2(v0.x, v1.x, v2.x, v3.x, v4.x),
                reduceHalf2(v0.y, v1.y, v2.y, v3.y, v4.y),
                reduceHalf2(v0.z, v1.z, v2.z, v3.z, v4.z),
                reduceHalf2(v0.w, v1.w, v2.w, v3.w, v4.w));
        }
        __syncthreads();
    }
}

__global__ void FastllmSplitPlaneAddFp16Kernel(half2 * __restrict__ dst, const half2 * __restrict__ src, size_t pairs) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < pairs) {
        const float2 a = __half22float2(dst[idx]);
        const float2 b = __half22float2(src[idx]);
        dst[idx] = __floats2half2_rn(a.x + b.x, a.y + b.y);
    }
}

// Wave 4B + Wave 4C-1b Split-Plane 4->1 Scatter Push (128B-padded flags).
__global__ __launch_bounds__(256, 2)
void FastllmCustomScatter4to1PushKernel(
        const uint4 * __restrict__ src,
        char * __restrict__ dstRank4Buf,
        CustomArScatter4to1Flag * __restrict__ dstRank4Flag,
        CustomArScatter4to1Flag * __restrict__ selfStepFlag,
        int rows, int rowVecs, int rank) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    if (b >= rows) return;
    if (threadIdx.x == 0) {
        sStep = selfStepFlag->step[b][0] + 1;
        selfStepFlag->step[b][0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    uint4 *dst4 = reinterpret_cast<uint4 *>(dstRank4Buf + size_t(frame) * kCustomScatter4to1FrameBytes);
    const int qVecs = rowVecs >> 2;
    const int qOff = rank * qVecs;
    for (int row = b; row < rows; row += 16) {
        const int rBase = row * rowVecs + qOff;
        for (int i = threadIdx.x; i < qVecs; i += 256) {
            dst4[rBase + i] = src[rBase + i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        CustomArStoreRelease(&dstRank4Flag->arrive[frame][b][rank][0], tag);
    }
}

// Wave 4B + Wave 4C-1b Split-Plane 4->1 Scatter Recv (128B-padded flags).
__global__ __launch_bounds__(256, 2)
void FastllmCustomScatter4to1RecvKernel(
        uint4 * __restrict__ dst,
        const char * __restrict__ localBuf,
        CustomArScatter4to1Flag * __restrict__ selfFlag,
        int rows, int rowVecs) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    if (b >= rows) return;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[b][0] + 1;
        selfFlag->step[b][0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    if (threadIdx.x < 4) {
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][b][threadIdx.x][0]) != tag) {}
    }
    __syncthreads();
    const uint4 *src4 = reinterpret_cast<const uint4 *>(localBuf + size_t(frame) * kCustomScatter4to1FrameBytes);
    for (int row = b; row < rows; row += 16) {
        const int rBase = row * rowVecs;
        for (int i = threadIdx.x; i < rowVecs; i += 256) {
            dst[rBase + i] = __ldcg(src4 + rBase + i);
        }
    }
}

// Wave 4C-1b: Fused FP32 -> FP16 Scatter4to1 Push (-50% PCIe bytes, bit-identical __floats2half2_rn!).
__global__ __launch_bounds__(256, 2)
void FastllmCustomScatter4to1PushFp32ToFp16Kernel(
        const float4 * __restrict__ srcFp32,
        char * __restrict__ dstRank4Buf,
        CustomArScatter4to1Flag * __restrict__ dstRank4Flag,
        CustomArScatter4to1Flag * __restrict__ selfStepFlag,
        int rows, int rowFp16Vecs, int rank) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    if (b >= rows) return;
    if (threadIdx.x == 0) {
        sStep = selfStepFlag->step[b][0] + 1;
        selfStepFlag->step[b][0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    uint4 *dst4 = reinterpret_cast<uint4 *>(dstRank4Buf + size_t(frame) * kCustomScatter4to1FrameBytes);
    const int qFp16Vecs = rowFp16Vecs >> 2;
    const int qFp16Off = rank * qFp16Vecs;
    const int numMyRows = (rows - 1 - b) / int(gridDim.x) + 1;
    const int totalWork = numMyRows * qFp16Vecs;
    for (int k = threadIdx.x; k < totalWork; k += 256) {
        const int rIdx = k / qFp16Vecs;
        const int i = k - rIdx * qFp16Vecs;
        const int row = b + rIdx * int(gridDim.x);
        const int dstIdx = row * rowFp16Vecs + qFp16Off + i;
        const int srcIdx = dstIdx << 1; // 1 FP16 uint4 (8 halfs) = 2 FP32 float4s (8 floats)
        const float4 f0 = __ldg(srcFp32 + srcIdx);
        const float4 f1 = __ldg(srcFp32 + srcIdx + 1);
        const half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const half2 h1 = __floats2half2_rn(f0.z, f0.w);
        const half2 h2 = __floats2half2_rn(f1.x, f1.y);
        const half2 h3 = __floats2half2_rn(f1.z, f1.w);
        dst4[dstIdx] = make_uint4(
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1),
            *reinterpret_cast<const uint32_t *>(&h2),
            *reinterpret_cast<const uint32_t *>(&h3));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        CustomArStoreRelease(&dstRank4Flag->arrive[frame][b][rank][0], tag);
    }
}

// Wave 4C-1b: Rank-0 -> Rank-4 1-CTA (index, score) route piggyback (<= 3 KiB/layer, 0 redundant router on Rank 4).
__global__ __launch_bounds__(256, 2)
void FastllmCustomPushRoute0to4PushKernel(
        const uint4 * __restrict__ idxSrc,
        const uint4 * __restrict__ scoreSrc,
        char * __restrict__ dstRank4RouteBuf,
        CustomArScatter4to1Flag * __restrict__ dstRank4Flag,
        CustomArScatter4to1Flag * __restrict__ selfStepFlag,
        int vecs) {
    __shared__ uint32_t sStep;
    const int tid = threadIdx.x;
    if (tid == 0) {
        sStep = selfStepFlag->routeStep[0] + 1;
        selfStepFlag->routeStep[0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    char *frameBase = dstRank4RouteBuf + size_t(frame) * kCustomScatter4to1RouteFrameBytes;
    uint4 *dstIdx = reinterpret_cast<uint4 *>(frameBase);
    uint4 *dstScore = reinterpret_cast<uint4 *>(frameBase + 2048);
    if (tid < vecs) {
        dstIdx[tid] = __ldg(idxSrc + tid);
    } else if (tid >= 128 && (tid - 128) < vecs) {
        const int j = tid - 128;
        dstScore[j] = __ldg(scoreSrc + j);
    }
    __syncthreads();
    if (tid == 0) {
        CustomArStoreRelease(&dstRank4Flag->routeArrive[frame][0], tag);
    }
}

__global__ __launch_bounds__(256, 2)
void FastllmCustomPushRoute0to4RecvKernel(
        uint4 * __restrict__ idxDst,
        uint4 * __restrict__ scoreDst,
        const char * __restrict__ localRouteBuf,
        CustomArScatter4to1Flag * __restrict__ selfFlag,
        int vecs) {
    __shared__ uint32_t sStep;
    const int tid = threadIdx.x;
    if (tid == 0) {
        sStep = selfFlag->routeStep[0] + 1;
        selfFlag->routeStep[0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    if (tid == 0) {
        while (CustomArLoadAcquire(&selfFlag->routeArrive[frame][0]) != tag) {}
    }
    __syncthreads();
    const char *frameBase = localRouteBuf + size_t(frame) * kCustomScatter4to1RouteFrameBytes;
    const uint4 *srcIdx = reinterpret_cast<const uint4 *>(frameBase);
    const uint4 *srcScore = reinterpret_cast<const uint4 *>(frameBase + 2048);
    if (tid < vecs) {
        idxDst[tid] = __ldcg(srcIdx + tid);
    } else if (tid >= 128 && (tid - 128) < vecs) {
        const int j = tid - 128;
        scoreDst[j] = __ldcg(srcScore + j);
    }
}

// Wave 4B: 5-GPU 1-CTA Posted-Push Multi-Row Greedy Top-1 Merge (reuses push16B5Ptrs/Flags!).
__global__ __launch_bounds__(64, 4)
void FastllmCustomPushFastTop1MergeMultiRowKernel5(
        const uint2 * __restrict__ partials, int numChunks, int vocabOffset, int rows,
        int32_t * __restrict__ outTokenIds, float * __restrict__ outTokenFloats,
        char * __restrict__ localBuf, CustomArPush16BPtrs5 peers,
        CustomArPush16BFlagPtrs5 allFlags, CustomArPush16BFlag5 * __restrict__ selfFlag,
        int rank) {
    const int lane = threadIdx.x;
    __shared__ uint32_t sTag;
    if (lane == 0) {
        sTag = selfFlag->step[0] + 1;
        selfFlag->step[0] = sTag;
    }
    __syncthreads();
    const uint32_t tag = sTag;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kPush16B5FrameBytes;

    uint2 myPair = make_uint2(0u, 0xff800000u);
    if (lane < rows) {
        float bestVal = -INFINITY;
        int bestIdx = 0;
        const uint2 *rowPart = partials + size_t(lane) * numChunks;
        for (int c = 0; c < numChunks; ++c) {
            const uint2 p = rowPart[c];
            const int cid = static_cast<int>(p.x);
            const float cval = __uint_as_float(p.y);
            if (cval > bestVal || (cval == bestVal && cid < bestIdx)) {
                bestVal = cval;
                bestIdx = cid;
            }
        }
        myPair = make_uint2(static_cast<uint32_t>(bestIdx + vocabOffset), __float_as_uint(bestVal));
        const size_t off = base + size_t(rank) * kPush16B5SlotBytes + size_t(lane) * sizeof(uint2);
        for (int p = 0; p < 5; ++p) {
            if (p != rank) *reinterpret_cast<uint2 *>(peers.buf[p] + off) = myPair;
        }
    }
    __syncthreads();
    if (lane < 5 && lane != rank) {
        CustomArStoreRelease(&allFlags.flag[lane]->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][lane]) != tag) {}
    }
    __syncthreads();
    if (lane < rows) {
        auto mergeOne = [](uint2 cand, int &bestId, float &bestVal) {
            const int cid = static_cast<int>(cand.x);
            const float cval = __uint_as_float(cand.y);
            if (cval > bestVal || (cval == bestVal && cid < bestId)) {
                bestId = cid;
                bestVal = cval;
            }
        };
        const size_t rOff = size_t(lane) * sizeof(uint2);
        const uint2 p0 = (rank == 0) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 0 * kPush16B5SlotBytes + rOff));
        const uint2 p1 = (rank == 1) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 1 * kPush16B5SlotBytes + rOff));
        const uint2 p2 = (rank == 2) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 2 * kPush16B5SlotBytes + rOff));
        const uint2 p3 = (rank == 3) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 3 * kPush16B5SlotBytes + rOff));
        const uint2 p4 = (rank == 4) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 4 * kPush16B5SlotBytes + rOff));
        int bestId = static_cast<int>(p0.x);
        float bestVal = __uint_as_float(p0.y);
        mergeOne(p1, bestId, bestVal);
        mergeOne(p2, bestId, bestVal);
        mergeOne(p3, bestId, bestVal);
        mergeOne(p4, bestId, bestVal);
        outTokenIds[lane] = bestId;
        if (outTokenFloats) outTokenFloats[lane] = static_cast<float>(bestId);
    }
}

// 4-GPU 1-CTA Push16B FP32 AllReduce + fused HC SiLU(u/4) & 2*sigmoid(v/4).
// Input layout: [rows, 264] FP32 (cols 0..255 = lowRank partial, 256..259 = inject partial).
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BHcActKernel4(
        const float * __restrict__ input,
        float * __restrict__ lowRankOut,
        float * __restrict__ injectOut,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rows, float invGroups, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[0] + 1;
        selfFlag->step[0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;
    const int packedCount = rows * 66; // 264 / 4 = 66 float4s per row (max rows=12 -> 792 <= 1024)
    uint4 myVals[4];
    for (int idx = threadIdx.x, it = 0; idx < packedCount; idx += 256, ++it) {
        const uint4 v = reinterpret_cast<const uint4 *>(input)[idx];
        myVals[it] = v;
        const size_t off = base + size_t(rank) * kCustomArPush16BSlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 1) & 3] + off) = v;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 2) & 3] + off) = v;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 3) & 3] + off) = v;
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.x != rank) {
        CustomArStoreRelease(&allFlags.flag[threadIdx.x]->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][threadIdx.x]) != tag) {}
    }
    __syncthreads();
    const uint4 *p0 = reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArPush16BSlotBytes);
    const uint4 *p1 = reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArPush16BSlotBytes);
    const uint4 *p2 = reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArPush16BSlotBytes);
    const uint4 *p3 = reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArPush16BSlotBytes);
    for (int idx = threadIdx.x, it = 0; idx < packedCount; idx += 256, ++it) {
        const uint4 u0 = (rank == 0) ? myVals[it] : __ldcg(p0 + idx);
        const uint4 u1 = (rank == 1) ? myVals[it] : __ldcg(p1 + idx);
        const uint4 u2 = (rank == 2) ? myVals[it] : __ldcg(p2 + idx);
        const uint4 u3 = (rank == 3) ? myVals[it] : __ldcg(p3 + idx);
        const float4 f0 = *reinterpret_cast<const float4 *>(&u0);
        const float4 f1 = *reinterpret_cast<const float4 *>(&u1);
        const float4 f2 = *reinterpret_cast<const float4 *>(&u2);
        const float4 f3 = *reinterpret_cast<const float4 *>(&u3);
        const float sx = (f0.x + f1.x + f2.x + f3.x) * invGroups;
        const float sy = (f0.y + f1.y + f2.y + f3.y) * invGroups;
        const float sz = (f0.z + f1.z + f2.z + f3.z) * invGroups;
        const float sw = (f0.w + f1.w + f2.w + f3.w) * invGroups;
        const int row = idx / 66;
        const int col4 = (idx - row * 66) * 4;
        if (col4 < 256) {
            float4 out;
            out.x = sx / (1.0f + expf(-sx));
            out.y = sy / (1.0f + expf(-sy));
            out.z = sz / (1.0f + expf(-sz));
            out.w = sw / (1.0f + expf(-sw));
            *reinterpret_cast<float4 *>(lowRankOut + size_t(row) * 256 + col4) = out;
        } else if (col4 == 256 && injectOut != nullptr) {
            float4 out;
            out.x = 2.0f / (1.0f + expf(-sx));
            out.y = 2.0f / (1.0f + expf(-sy));
            out.z = 2.0f / (1.0f + expf(-sz));
            out.w = 2.0f / (1.0f + expf(-sw));
            *reinterpret_cast<float4 *>(injectOut + size_t(row) * 4) = out;
        }
    }
}

// 4-GPU 1-CTA Push16B AllGather along channel dim: [rows, localCols] -> [rows, 4 * localCols].
__global__ __launch_bounds__(256, 2)
void FastllmCustomPush16BAllGatherKernel4(
        const uint4 * __restrict__ input, uint4 * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rows, int localVecs, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[0] + 1;
        selfFlag->step[0] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;
    const int packedCount = rows * localVecs; // <= 1024 (16 KiB)
    uint4 myVals[4];
    for (int idx = threadIdx.x, it = 0; idx < packedCount; idx += 256, ++it) {
        const uint4 v = input[idx];
        myVals[it] = v;
        const size_t off = base + size_t(rank) * kCustomArPush16BSlotBytes + size_t(idx) * 16;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 1) & 3] + off) = v;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 2) & 3] + off) = v;
        *reinterpret_cast<uint4 *>(peers.buf[(rank + 3) & 3] + off) = v;
    }
    __syncthreads();
    if (threadIdx.x < 4 && threadIdx.x != rank) {
        CustomArStoreRelease(&allFlags.flag[threadIdx.x]->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][threadIdx.x]) != tag) {}
    }
    __syncthreads();
    const uint4 *p0 = reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArPush16BSlotBytes);
    const uint4 *p1 = reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArPush16BSlotBytes);
    const uint4 *p2 = reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArPush16BSlotBytes);
    const uint4 *p3 = reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArPush16BSlotBytes);
    for (int idx = threadIdx.x, it = 0; idx < packedCount; idx += 256, ++it) {
        const int row = idx / localVecs;
        const int colVec = idx - row * localVecs;
        uint4 *dstRow = output + size_t(row) * 4 * localVecs;
        dstRow[0 * localVecs + colVec] = (rank == 0) ? myVals[it] : __ldcg(p0 + idx);
        dstRow[1 * localVecs + colVec] = (rank == 1) ? myVals[it] : __ldcg(p1 + idx);
        dstRow[2 * localVecs + colVec] = (rank == 2) ? myVals[it] : __ldcg(p2 + idx);
        dstRow[3 * localVecs + colVec] = (rank == 3) ? myVals[it] : __ldcg(p3 + idx);
    }
}

// M10C: 4-GPU 1-CTA CUDA-graph-safe Posted-Push Top-1 Greedy Merge across TP4 vocab shards.
// Uses exact qwen4_tp::Top1Before bit-reversed lane tie-breaking, writing winning tokenId (int32 + float)
// directly into device memory on all 4 GPUs with zero host sync.
__global__ __launch_bounds__(32, 4)
void FastllmCustomPushTop1MergeKernel4(
        const float * __restrict__ localTop2, int vocabOffset,
        int32_t * __restrict__ outTokenId, float * __restrict__ outTokenFloat,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rank, CustomArPush16BPtrs4 peers) {
    const int lane = threadIdx.x;
    uint32_t tag = 0, myId = 0, myValBits = 0;
    if (lane == 0) {
        tag = selfFlag->step[0] + 1;
        selfFlag->step[0] = tag;
        myId = static_cast<uint32_t>(int(localTop2[0] + 1e-3f) + vocabOffset);
        myValBits = __float_as_uint(localTop2[1]);
    }
    tag = __shfl_sync(0xffffffffu, tag, 0);
    myId = __shfl_sync(0xffffffffu, myId, 0);
    myValBits = __shfl_sync(0xffffffffu, myValBits, 0);
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;
    const uint2 myPair = make_uint2(myId, myValBits);

    if (lane < 4 && lane != rank) {
        const size_t off = base + size_t(rank) * kCustomArPush16BSlotBytes;
        *reinterpret_cast<uint2 *>(peers.buf[lane] + off) = myPair;
        CustomArStoreRelease(&allFlags.flag[lane]->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][lane]) != tag) {}
    }
    __syncthreads();
    if (lane == 0) {
        auto mergeOne = [](uint2 cand, int &bestId, float &bestVal) {
            const int cid = static_cast<int>(cand.x);
            const float cval = __uint_as_float(cand.y);
            bool better = false;
            if (cval != bestVal) {
                better = cval > bestVal;
            } else {
                const uint32_t ord = __brev(static_cast<uint32_t>(cid & 255)) >> 24;
                const uint32_t bestOrd = __brev(static_cast<uint32_t>(bestId & 255)) >> 24;
                better = (ord < bestOrd) || (ord == bestOrd && cid < bestId);
            }
            if (better) { bestId = cid; bestVal = cval; }
        };
        const uint2 p0 = (rank == 0) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 0 * kCustomArPush16BSlotBytes));
        const uint2 p1 = (rank == 1) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 1 * kCustomArPush16BSlotBytes));
        const uint2 p2 = (rank == 2) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 2 * kCustomArPush16BSlotBytes));
        const uint2 p3 = (rank == 3) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 3 * kCustomArPush16BSlotBytes));
        int bestId = static_cast<int>(p0.x);
        float bestVal = __uint_as_float(p0.y);
        mergeOne(p1, bestId, bestVal);
        mergeOne(p2, bestId, bestVal);
        mergeOne(p3, bestId, bestVal);
        if (outTokenId) *outTokenId = bestId;
        if (outTokenFloat) {
            const float bf = static_cast<float>(bestId);
            *reinterpret_cast<float4 *>(outTokenFloat) = make_float4(bf, bf, bf, bf);
        }
    }
}

// Stage 3 W2-4: 56-CTA Vectorized float4 Top-1 Partial + 0-Stack 4-GPU Multi-Row P2P Argmax Merge.
// Replaces 4-CTA FastllmLayerNormKernelTop1 (~180us) + 4 CPU barriers + 2KB D2H with ~9us total GPU time!
__global__ __launch_bounds__(256, 4)
void FastllmSm75LogitsTop1PartialKernel(
        const float * __restrict__ logits, int width, int numChunks,
        uint2 * __restrict__ partials) {
    const int row = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int vecWidth = width >> 2;
    const int chunkVecs = (vecWidth + numChunks - 1) / numChunks;
    const int vStart = chunk * chunkVecs;
    const int vEnd = (vStart + chunkVecs < vecWidth) ? (vStart + chunkVecs) : vecWidth;
    const float *rowPtr = logits + size_t(row) * width;

    float bestVal = -3.402823466e+38f;
    int bestIdx = 0;
    bool hasVal = false;
    auto upd = [&](float v, int idx) {
        if (!hasVal || v > bestVal || (v == bestVal && idx < bestIdx)) {
            bestVal = v;
            bestIdx = idx;
            hasVal = true;
        }
    };
    if (((uintptr_t)rowPtr & 15u) == 0u) {
        const float4 *rowVec = reinterpret_cast<const float4 *>(rowPtr);
        for (int v = vStart + tid; v < vEnd; v += 256) {
            const float4 f = __ldg(rowVec + v);
            const int base = v << 2;
            upd(f.x, base + 0);
            upd(f.y, base + 1);
            upd(f.z, base + 2);
            upd(f.w, base + 3);
        }
    } else {
        for (int v = vStart + tid; v < vEnd; v += 256) {
            const int base = v << 2;
            upd(__ldg(rowPtr + base + 0), base + 0);
            upd(__ldg(rowPtr + base + 1), base + 1);
            upd(__ldg(rowPtr + base + 2), base + 2);
            upd(__ldg(rowPtr + base + 3), base + 3);
        }
    }
    if (chunk == numChunks - 1) {
        const int idx = (vecWidth << 2) + tid;
        if (idx < width) upd(__ldg(rowPtr + idx), idx);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bestVal, d);
        const int oi = __shfl_xor_sync(0xffffffffu, bestIdx, d);
        const int oh = __shfl_xor_sync(0xffffffffu, hasVal ? 1 : 0, d);
        if (oh && (!hasVal || ov > bestVal || (ov == bestVal && oi < bestIdx))) {
            bestVal = ov;
            bestIdx = oi;
            hasVal = true;
        }
    }
    __shared__ float sVal[8];
    __shared__ int sIdx[8];
    __shared__ int sHas[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sVal[warp] = bestVal;
        sIdx[warp] = bestIdx;
        sHas[warp] = hasVal ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sVal[0];
        int bi = sIdx[0];
        int bh = sHas[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sHas[w] && (!bh || sVal[w] > bv || (sVal[w] == bv && sIdx[w] < bi))) {
                bv = sVal[w];
                bi = sIdx[w];
                bh = 1;
            }
        }
        partials[row * numChunks + chunk] = make_uint2(static_cast<uint32_t>(bi), __float_as_uint(bv));
    }
}

__global__ __launch_bounds__(64, 4)
void FastllmCustomPushFastTop1MergeMultiRowKernel4(
        const uint2 * __restrict__ partials, int numChunks, int vocabOffset, int rows,
        int32_t * __restrict__ outTokenIds,
        float * __restrict__ outTokenFloats,
        char * __restrict__ localBuf,
        char * __restrict__ peerBufA, char * __restrict__ peerBufB, char * __restrict__ peerBufC,
        CustomArPush16BFlag4 * __restrict__ flagA,
        CustomArPush16BFlag4 * __restrict__ flagB,
        CustomArPush16BFlag4 * __restrict__ flagC,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rank) {
    const int lane = threadIdx.x;
    __shared__ uint32_t sTag;
    if (lane == 0) {
        sTag = selfFlag->step[0] + 1;
        selfFlag->step[0] = sTag;
    }
    __syncthreads();
    const uint32_t tag = sTag;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;

    uint2 myPair = make_uint2(0u, 0u);
    if (lane < rows) {
        const uint2 *rp = partials + lane * numChunks;
        uint2 best = __ldg(rp);
        int bestIdx = static_cast<int>(best.x);
        float bestVal = __uint_as_float(best.y);
        for (int c = 1; c < numChunks; ++c) {
            const uint2 cand = __ldg(rp + c);
            const int ci = static_cast<int>(cand.x);
            const float cv = __uint_as_float(cand.y);
            if (cv > bestVal || (cv == bestVal && ci < bestIdx)) {
                bestVal = cv;
                bestIdx = ci;
            }
        }
        myPair = make_uint2(static_cast<uint32_t>(bestIdx + vocabOffset), __float_as_uint(bestVal));
        const size_t off = base + size_t(rank) * kCustomArPush16BSlotBytes + size_t(lane) * sizeof(uint2);
        *reinterpret_cast<uint2 *>(peerBufA + off) = myPair;
        *reinterpret_cast<uint2 *>(peerBufB + off) = myPair;
        *reinterpret_cast<uint2 *>(peerBufC + off) = myPair;
    }
    __syncthreads();
    if (lane == 0) {
        CustomArStoreRelease(&flagA->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][(rank + 1) & 3]) != tag) {}
    } else if (lane == 1) {
        CustomArStoreRelease(&flagB->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][(rank + 2) & 3]) != tag) {}
    } else if (lane == 2) {
        CustomArStoreRelease(&flagC->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][(rank + 3) & 3]) != tag) {}
    }
    __syncthreads();
    if (lane < rows) {
        auto mergeOne = [](uint2 cand, int &bestId, float &bestVal) {
            const int cid = static_cast<int>(cand.x);
            const float cval = __uint_as_float(cand.y);
            if (cval > bestVal || (cval == bestVal && cid < bestId)) {
                bestId = cid;
                bestVal = cval;
            }
        };
        const size_t rOff = size_t(lane) * sizeof(uint2);
        const uint2 p0 = (rank == 0) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 0 * kCustomArPush16BSlotBytes + rOff));
        const uint2 p1 = (rank == 1) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 1 * kCustomArPush16BSlotBytes + rOff));
        const uint2 p2 = (rank == 2) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 2 * kCustomArPush16BSlotBytes + rOff));
        const uint2 p3 = (rank == 3) ? myPair : __ldcg(reinterpret_cast<const uint2 *>(localBuf + base + 3 * kCustomArPush16BSlotBytes + rOff));
        int bestId = static_cast<int>(p0.x);
        float bestVal = __uint_as_float(p0.y);
        mergeOne(p1, bestId, bestVal);
        mergeOne(p2, bestId, bestVal);
        mergeOne(p3, bestId, bestVal);
        outTokenIds[lane] = bestId;
        if (outTokenFloats) outTokenFloats[lane] = static_cast<float>(bestId);
    }
}

struct CustomArSampleCtrl {
    float *rank0SavedRow;
    float *rank0LseOut;
    int32_t *rank0TokOut;
    float temperature;
    int32_t _pad;
};

// M13-G: 4-GPU 1-CTA CUDA-graph-safe Posted-Push Sampled MTP Merge across TP4 vocab shards.
// Exchanges 16-byte Partial{max, sum, best, globalToken} via st.release.sys / ld.acquire.sys
// (which also orders prior P2P writes from DraftShardKernel to rank0SavedRow), computes exact
// global logsumexp and Gumbel-Max winner, writes winner on all 4 ranks and (lse, winner) on rank 0.
__global__ __launch_bounds__(32, 4)
void FastllmCustomPushSampleMergeKernel4(
        const uint4 * __restrict__ localPartial16B,
        const CustomArSampleCtrl * __restrict__ ctrl,
        int32_t * __restrict__ outTokenId, float * __restrict__ outTokenFloat,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rank, CustomArPush16BPtrs4 peers) {
    const int lane = threadIdx.x;
    uint32_t tag = 0;
    uint4 myVal = make_uint4(0, 0, 0, 0);
    if (lane == 0) {
        tag = selfFlag->step[0] + 1;
        selfFlag->step[0] = tag;
        myVal = *localPartial16B;
    }
    tag = __shfl_sync(0xffffffffu, tag, 0);
    myVal.x = __shfl_sync(0xffffffffu, myVal.x, 0);
    myVal.y = __shfl_sync(0xffffffffu, myVal.y, 0);
    myVal.z = __shfl_sync(0xffffffffu, myVal.z, 0);
    myVal.w = __shfl_sync(0xffffffffu, myVal.w, 0);
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;

    if (lane < 4 && lane != rank) {
        const size_t off = base + size_t(rank) * kCustomArPush16BSlotBytes;
        *reinterpret_cast<uint4 *>(peers.buf[lane] + off) = myVal;
        CustomArStoreRelease(&allFlags.flag[lane]->arrive[frame][0][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][lane]) != tag) {}
    }
    __syncthreads();
    if (lane == 0) {
        const uint4 p[4] = {
            (rank == 0) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 0 * kCustomArPush16BSlotBytes)),
            (rank == 1) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 1 * kCustomArPush16BSlotBytes)),
            (rank == 2) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 2 * kCustomArPush16BSlotBytes)),
            (rank == 3) ? myVal : __ldcg(reinterpret_cast<const uint4 *>(localBuf + base + 3 * kCustomArPush16BSlotBytes))
        };
        float gMax = -INFINITY, gSum = 0.0f, gBest = -INFINITY;
        int32_t gTok = 0x7fffffff;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float rm = __uint_as_float(p[r].x);
            const float rs = __uint_as_float(p[r].y);
            const float rb = __uint_as_float(p[r].z);
            const int32_t rt = static_cast<int32_t>(p[r].w);
            const float m = fmaxf(gMax, rm);
            gSum = isfinite(m) ? (gSum * expf(gMax - m) + rs * expf(rm - m)) : 0.0f;
            gMax = m;
            if (rb > gBest || (rb == gBest && rt < gTok)) {
                gBest = rb;
                gTok = rt;
            }
        }
        const int32_t winner = isfinite(gBest) ? gTok : -1;
        const float lse = gMax + logf(gSum);
        if (outTokenId) *outTokenId = winner;
        if (outTokenFloat) {
            const float wf = static_cast<float>(winner);
            *reinterpret_cast<float4 *>(outTokenFloat) = make_float4(wf, wf, wf, wf);
        }
        if (rank == 0 && ctrl) {
            if (ctrl->rank0LseOut) *ctrl->rank0LseOut = lse;
            if (ctrl->rank0TokOut) *ctrl->rank0TokOut = winner;
        }
    }
}

struct CustomArSparseSampleCtrl {
    int32_t *rank0SparseIds;
    float *rank0SparseProbs;
    int32_t *rank0TokOut;
    float temperature;
    float topP;
    int32_t topK;
    int32_t _pad;
};

struct CustomArSparseSampleCtrl4 {
    int32_t *rank0SparseIds;   // row bi at + bi * 64
    float *rank0SparseProbs;   // row bi at + bi * 64
    int32_t *rank0TokOut;      // row bi at + bi
    float temperature[16];
    float topP[16];
    int32_t topK[16];
    int32_t batchSize;
    int32_t _pad;
};

__device__ __forceinline__ float CustomArSplitMixUniform(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return fminf(fmaxf(float(uint32_t(x >> 32)) * 0x1p-32f, 0x1p-32f), 0x1.fffffep-1f);
}

__device__ __forceinline__ bool CustomArTopCandBetter(float sa, int32_t ta, float sb, int32_t tb) {
    const bool va = (ta >= 0) && isfinite(sa);
    const bool vb = (tb >= 0) && isfinite(sb);
    if (va != vb) return va;
    if (!va) return false;
    return sa > sb || (sa == sb && ta < tb);
}

// Wave 10E: 4-GPU 1-CTA CUDA-graph-safe Exact (top_k, top_p) Sparse Sampled MTP Draft Merge.
// Merges 4x64 shard candidates on rank 0, filters exact (top_k, top_p) nucleus matching target FilterTopP,
// samples winner, stores 64-entry sparse (ids, probs) on rank 0, and pushes 4B winner to ranks 1..3.
__global__ __launch_bounds__(256, 2)
void FastllmCustomPushTop64SampleMergeKernel4(
        const uint2 * __restrict__ localTop64, int vocabOffset,
        const CustomArSparseSampleCtrl * __restrict__ ctrl,
        int32_t * __restrict__ outTokenId, float * __restrict__ outTokenFloat,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rank, CustomArPush16BPtrs4 peers, uint64_t rngSeed) {
    const int tid = threadIdx.x;
    __shared__ uint32_t sTag;
    if (tid == 0) {
        sTag = selfFlag->step[0] + 1;
        selfFlag->step[0] = sTag;
    }
    __syncthreads();
    const uint32_t tag = sTag;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;
    const float invT = (ctrl && ctrl->temperature > 0.0f) ? (1.0f / ctrl->temperature) : 1.0f;

    if (rank != 0) {
        if (tid < 64) {
            const uint2 raw = localTop64[tid];
            const float rawScore = __uint_as_float(raw.x);
            const int32_t localTok = static_cast<int32_t>(raw.y);
            const int32_t gTok = (localTok >= 0 && isfinite(rawScore)) ? (vocabOffset + localTok) : -1;
            const float sc = (gTok >= 0) ? (rawScore * invT) : -INFINITY;
            reinterpret_cast<uint2 *>(peers.buf[0] + base + size_t(rank) * kCustomArPush16BSlotBytes)[tid] =
                make_uint2(__float_as_uint(sc), static_cast<uint32_t>(gTok));
        }
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&allFlags.flag[0]->arrive[frame][0][rank], tag);
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][0]) != tag) {}
            const int32_t winner = __ldcg(reinterpret_cast<const int32_t *>(localBuf + base));
            if (outTokenId) *outTokenId = winner;
            if (outTokenFloat) {
                const float wf = static_cast<float>(winner);
                *reinterpret_cast<float4 *>(outTokenFloat) = make_float4(wf, wf, wf, wf);
            }
        }
        return;
    }

    __shared__ float sScore[256];
    __shared__ int32_t sTok[256];
    __shared__ float sProbs[64];
    if (tid < 64) {
        const uint2 raw = localTop64[tid];
        const float rawScore = __uint_as_float(raw.x);
        const int32_t localTok = static_cast<int32_t>(raw.y);
        const int32_t gTok = (localTok >= 0 && isfinite(rawScore)) ? (vocabOffset + localTok) : -1;
        sScore[tid] = (gTok >= 0) ? (rawScore * invT) : -INFINITY;
        sTok[tid] = gTok;
    }
    if (tid >= 1 && tid <= 3) {
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][tid]) != tag) {}
    }
    __syncthreads();
    if (tid >= 64) {
        const int r = tid >> 6;
        const int j = tid & 63;
        const uint2 raw = __ldcg(reinterpret_cast<const uint2 *>(
            localBuf + base + size_t(r) * kCustomArPush16BSlotBytes) + j);
        sScore[tid] = __uint_as_float(raw.x);
        sTok[tid] = static_cast<int32_t>(raw.y);
    }
    __syncthreads();

    // 256-element bitonic sort descending by (score, -tok).
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int lowMask = j - 1;
                const int lo = ((tid & ~lowMask) << 1) | (tid & lowMask);
                const int hi = lo | j;
                const bool desc = ((lo & k) == 0);
                const float sa = sScore[lo], sb = sScore[hi];
                const int32_t ta = sTok[lo], tb = sTok[hi];
                const bool swap = desc ? CustomArTopCandBetter(sb, tb, sa, ta)
                                       : CustomArTopCandBetter(sa, ta, sb, tb);
                if (swap) {
                    sScore[lo] = sb; sTok[lo] = tb;
                    sScore[hi] = sa; sTok[hi] = ta;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int validN = 0;
        while (validN < 64 && sTok[validN] >= 0 && isfinite(sScore[validN])) ++validN;
        int32_t winner = -1;
        int keep = 0;
        if (validN > 0) {
            int reqK = ctrl ? ctrl->topK : 64;
            if (reqK <= 0 || reqK > 64) reqK = 64;
            const int k = min(reqK, validN);
            const int validK = k;
            const float maxS = sScore[0];
            float sum = 0.0f;
            for (int i = 0; i < validK; ++i) {
                const float w = expf(sScore[i] - maxS);
                sProbs[i] = w;
                sum += w;
            }
            if (sum > 0.0f && isfinite(sum)) {
                const float invSum = 1.0f / sum;
                for (int i = 0; i < validK; ++i) sProbs[i] *= invSum;
                const float topP = ctrl ? fmaxf(1.0e-6f, fminf(1.0f, ctrl->topP)) : 1.0f;
                if (topP < 1.0f) {
                    float mass = 0.0f;
                    do { mass += sProbs[keep++]; } while (keep < validK && mass < topP);
                    const float boundary = sProbs[keep - 1];
                    while (keep < validK && sProbs[keep] == boundary) mass += sProbs[keep++];
                    const float invMass = 1.0f / mass;
                    for (int i = 0; i < keep; ++i) sProbs[i] *= invMass;
                } else {
                    keep = validK;
                }
                const float u = CustomArSplitMixUniform(rngSeed ^ (uint64_t(tag) * 0x9e3779b97f4a7c15ULL));
                float cum = 0.0f;
                winner = sTok[keep - 1];
                for (int i = 0; i < keep; ++i) {
                    cum += sProbs[i];
                    if (u < cum) { winner = sTok[i]; break; }
                }
            }
        }
        if (ctrl && ctrl->rank0SparseIds && ctrl->rank0SparseProbs) {
            for (int i = 0; i < 64; ++i) {
                ctrl->rank0SparseIds[i] = (i < keep) ? sTok[i] : -1;
                ctrl->rank0SparseProbs[i] = (i < keep) ? sProbs[i] : 0.0f;
            }
        }
        if (ctrl && ctrl->rank0TokOut) *ctrl->rank0TokOut = winner;
        if (outTokenId) *outTokenId = winner;
        if (outTokenFloat) {
            const float wf = static_cast<float>(winner);
            *reinterpret_cast<float4 *>(outTokenFloat) = make_float4(wf, wf, wf, wf);
        }
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            *reinterpret_cast<int32_t *>(peers.buf[p] + base) = winner;
            CustomArStoreRelease(&allFlags.flag[p]->arrive[frame][0][0], tag);
        }
    }
}

// Phase 4: 4-GPU 1-CTA CUDA-graph-safe Exact (top_k, top_p) Sparse Sampled MTP Draft Merge for batch=1..4.
// Single-CTA invariant preserves selfFlag->step[0] frame synchronization across all hcPushFlags kernels.
__global__ __launch_bounds__(256, 2)
void FastllmCustomPushTop64SampleMergeBatchKernel4(
        const uint2 * __restrict__ localTop64, int vocabOffset,
        const CustomArSparseSampleCtrl4 * __restrict__ ctrl,
        int32_t * __restrict__ outTokenId, float * __restrict__ outTokenFloat,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rank, CustomArPush16BPtrs4 peers, uint64_t rngSeed, int rows) {
    const int tid = threadIdx.x;
    __shared__ uint32_t sTag;
    if (tid == 0) {
        sTag = selfFlag->step[0] + 1;
        selfFlag->step[0] = sTag;
    }
    __syncthreads();
    const uint32_t tag = sTag;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPush16BFrameBytes;

    if (rank != 0) {
        const int totalCand = rows * 64;
        for (int idx = tid; idx < totalCand; idx += 256) {
            const int row = idx >> 6;
            const float T = ctrl ? ctrl->temperature[row] : 1.0f;
            const float invT = (T > 0.0f) ? (1.0f / T) : 1.0f;
            const uint2 raw = localTop64[idx];
            const float rawScore = __uint_as_float(raw.x);
            const int32_t localTok = static_cast<int32_t>(raw.y);
            const int32_t gTok = (localTok >= 0 && isfinite(rawScore)) ? (vocabOffset + localTok) : -1;
            const float sc = (gTok >= 0) ? (rawScore * invT) : -INFINITY;
            reinterpret_cast<uint2 *>(peers.buf[0] + base + size_t(rank) * kCustomArPush16BSlotBytes)[idx] =
                make_uint2(__float_as_uint(sc), static_cast<uint32_t>(gTok));
        }
        __syncthreads();
        if (tid == 0) {
            CustomArStoreRelease(&allFlags.flag[0]->arrive[frame][0][rank], tag);
            while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][0]) != tag) {}
        }
        __syncthreads();
        if (tid < rows) {
            const int32_t winner = __ldcg(reinterpret_cast<const int32_t *>(localBuf + base) + tid);
            if (outTokenId) outTokenId[tid] = winner;
            if (outTokenFloat) outTokenFloat[tid] = static_cast<float>(winner);
        }
        return;
    }

    __shared__ float sScore[256];
    __shared__ int32_t sTok[256];
    __shared__ float sProbs[64];
    __shared__ int32_t sWinners[16];

    if (tid >= 1 && tid <= 3) {
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][0][tid]) != tag) {}
    }
    __syncthreads();

    for (int row = 0; row < rows; ++row) {
        if (tid < 64) {
            const float T = ctrl ? ctrl->temperature[row] : 1.0f;
            const float invT = (T > 0.0f) ? (1.0f / T) : 1.0f;
            const uint2 raw = localTop64[row * 64 + tid];
            const float rawScore = __uint_as_float(raw.x);
            const int32_t localTok = static_cast<int32_t>(raw.y);
            const int32_t gTok = (localTok >= 0 && isfinite(rawScore)) ? (vocabOffset + localTok) : -1;
            sScore[tid] = (gTok >= 0) ? (rawScore * invT) : -INFINITY;
            sTok[tid] = gTok;
        } else {
            const int r = tid >> 6;
            const int j = tid & 63;
            const uint2 raw = __ldcg(reinterpret_cast<const uint2 *>(
                localBuf + base + size_t(r) * kCustomArPush16BSlotBytes) + row * 64 + j);
            sScore[tid] = __uint_as_float(raw.x);
            sTok[tid] = static_cast<int32_t>(raw.y);
        }
        __syncthreads();

        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < 128) {
                    const int lowMask = j - 1;
                    const int lo = ((tid & ~lowMask) << 1) | (tid & lowMask);
                    const int hi = lo | j;
                    const bool desc = ((lo & k) == 0);
                    const float sa = sScore[lo], sb = sScore[hi];
                    const int32_t ta = sTok[lo], tb = sTok[hi];
                    const bool swap = desc ? CustomArTopCandBetter(sb, tb, sa, ta)
                                           : CustomArTopCandBetter(sa, ta, sb, tb);
                    if (swap) {
                        sScore[lo] = sb; sTok[lo] = tb;
                        sScore[hi] = sa; sTok[hi] = ta;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            int validN = 0;
            while (validN < 64 && sTok[validN] >= 0 && isfinite(sScore[validN])) ++validN;
            int32_t winner = -1;
            int keep = 0;
            if (validN > 0) {
                int reqK = ctrl ? ctrl->topK[row] : 64;
                if (reqK <= 0 || reqK > 64) reqK = 64;
                const int k = min(reqK, validN);
                const int validK = k;
                const float maxS = sScore[0];
                float sum = 0.0f;
                for (int i = 0; i < validK; ++i) {
                    const float w = expf(sScore[i] - maxS);
                    sProbs[i] = w;
                    sum += w;
                }
                if (sum > 0.0f && isfinite(sum)) {
                    const float invSum = 1.0f / sum;
                    for (int i = 0; i < validK; ++i) sProbs[i] *= invSum;
                    const float topP = ctrl ? fmaxf(1.0e-6f, fminf(1.0f, ctrl->topP[row])) : 1.0f;
                    if (topP < 1.0f) {
                        float mass = 0.0f;
                        do { mass += sProbs[keep++]; } while (keep < validK && mass < topP);
                        const float boundary = sProbs[keep - 1];
                        while (keep < validK && sProbs[keep] == boundary) mass += sProbs[keep++];
                        const float invMass = 1.0f / mass;
                        for (int i = 0; i < keep; ++i) sProbs[i] *= invMass;
                    } else {
                        keep = validK;
                    }
                    const uint64_t rKey = rngSeed ^ (uint64_t(tag) * 0x9e3779b97f4a7c15ULL) ^
                                          (uint64_t(row) * 0xbf58476d1ce4e5b9ULL);
                    const float u = CustomArSplitMixUniform(rKey);
                    float cum = 0.0f;
                    winner = sTok[keep - 1];
                    for (int i = 0; i < keep; ++i) {
                        cum += sProbs[i];
                        if (u < cum) { winner = sTok[i]; break; }
                    }
                }
            }
            if (ctrl && ctrl->rank0SparseIds && ctrl->rank0SparseProbs) {
                int32_t *dstIds = ctrl->rank0SparseIds + row * 64;
                float *dstProbs = ctrl->rank0SparseProbs + row * 64;
                for (int i = 0; i < 64; ++i) {
                    dstIds[i] = (i < keep) ? sTok[i] : -1;
                    dstProbs[i] = (i < keep) ? sProbs[i] : 0.0f;
                }
            }
            sWinners[row] = winner;
        }
        __syncthreads();
    }

    if (tid < rows) {
        const int32_t winner = sWinners[tid];
        if (ctrl && ctrl->rank0TokOut) ctrl->rank0TokOut[tid] = winner;
        if (outTokenId) outTokenId[tid] = winner;
        if (outTokenFloat) outTokenFloat[tid] = static_cast<float>(winner);
#pragma unroll
        for (int p = 1; p < 4; ++p) {
            reinterpret_cast<int32_t *>(peers.buf[p] + base)[tid] = winner;
        }
    }
    __syncthreads();
    if (tid >= 1 && tid <= 3) {
        CustomArStoreRelease(&allFlags.flag[tid]->arrive[frame][0][0], tag);
    }
}

// Wave 4A: CUDA-graph-safe Multi-CTA (up to 16 bucket-disjoint CTAs) Pair-Split-KV Q exchange (0<->1, 2<->3).
// localQ: [rows, 4, 256] FP16 -> fullQ: [rows, 8, 256] FP16.
__global__ __launch_bounds__(256, 2)
void FastllmCustomPairExchangeQ4Kernel(
        const uint4 * __restrict__ localQ, uint4 * __restrict__ fullQ,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rows, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    if (b >= rows) return;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[b] + 1;
        selfFlag->step[b] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPairFrameBytes;
    const int peer = rank ^ 1;
    const int localHalf = rank & 1;
    const int peerHalf = localHalf ^ 1;
    const int numMyRows = (rows - 1 - b) / 16 + 1;
    const int totalMyVecs = numMyRows * 128; // 4 heads * 256 halves / 8 = 128 uint4/row
    uint4 *peerDst = reinterpret_cast<uint4 *>(peers.buf[peer] + base);
    const uint4 *localSrc = reinterpret_cast<const uint4 *>(localBuf + base);
    for (int j = threadIdx.x; j < totalMyVecs; j += 256) {
        const int row = b + (j >> 7) * 16;
        const int sub = j & 127;
        const int idx = row * 128 + sub;
        const uint4 v = localQ[idx];
        peerDst[idx] = v;
        fullQ[row * 256 + localHalf * 128 + sub] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        CustomArStoreRelease(&allFlags.flag[peer]->arrive[frame][b][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][b][peer]) != tag) {}
    }
    __syncthreads();
    for (int j = threadIdx.x; j < totalMyVecs; j += 256) {
        const int row = b + (j >> 7) * 16;
        const int sub = j & 127;
        const int idx = row * 128 + sub;
        fullQ[row * 256 + peerHalf * 128 + sub] = __ldcg(localSrc + idx);
    }
}

// Wave 4A: CUDA-graph-safe Multi-CTA (up to 16 bucket-disjoint CTAs) Pair-Split-KV (O, max, sum) exchange + exact FP32 LSE merge + sigmoid gate.
// localO: [rows, 8, 256] FP16 (normalized), localML: [rows, 8] float2{max_e, sum_e},
// qgate: [rows, 4, 512] FP16 -> output: [rows, 4, 256] FP16.
__global__ __launch_bounds__(256, 2)
void FastllmCustomPairMergeOLseGate4Kernel(
        const uint4 * __restrict__ localO, const float2 * __restrict__ localML,
        const uint4 * __restrict__ qgate, uint4 * __restrict__ output,
        char * __restrict__ localBuf, CustomArPush16BFlagPtrs4 allFlags,
        CustomArPush16BFlag4 * __restrict__ selfFlag,
        int rows, int rank, CustomArPush16BPtrs4 peers) {
    __shared__ uint32_t sStep;
    const int b = blockIdx.x;
    if (b >= rows) return;
    if (threadIdx.x == 0) {
        sStep = selfFlag->step[b] + 1;
        selfFlag->step[b] = sStep;
    }
    __syncthreads();
    const uint32_t tag = sStep;
    const int frame = int(tag % 3);
    const size_t base = size_t(frame) * kCustomArPairFrameBytes;
    constexpr size_t kPairMLOffsetBytes = 120 * 128 * 16; // Fixed 245,760 B offset (bucket-independent across dynamic rows!)
    const int peer = rank ^ 1;
    const int localHalf = rank & 1;
    const int peerHalf = localHalf ^ 1;
    const int numMyRows = (rows - 1 - b) / 16 + 1;
    const int totalMyVecs = numMyRows * 128;
    uint4 *peerODst = reinterpret_cast<uint4 *>(peers.buf[peer] + base);
    uint2 *peerMLDst = reinterpret_cast<uint2 *>(peers.buf[peer] + base + kPairMLOffsetBytes);
    for (int j = threadIdx.x; j < totalMyVecs; j += 256) {
        const int row = b + (j >> 7) * 16;
        const int sub = j & 127;
        peerODst[row * 128 + sub] = localO[row * 256 + peerHalf * 128 + sub];
    }
    const int totalMyHeads = numMyRows * 4;
    for (int i = threadIdx.x; i < totalMyHeads; i += 256) {
        const int row = b + (i >> 2) * 16;
        const int h = i & 3;
        const float2 ml = localML[row * 8 + peerHalf * 4 + h];
        peerMLDst[row * 4 + h] = make_uint2(__float_as_uint(ml.x), __float_as_uint(ml.y));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        CustomArStoreRelease(&allFlags.flag[peer]->arrive[frame][b][rank], tag);
        while (CustomArLoadAcquire(&selfFlag->arrive[frame][b][peer]) != tag) {}
    }
    __syncthreads();
    const uint4 *peerOSrc = reinterpret_cast<const uint4 *>(localBuf + base);
    const uint2 *peerMLSrc = reinterpret_cast<const uint2 *>(localBuf + base + kPairMLOffsetBytes);
    for (int j = threadIdx.x; j < totalMyVecs; j += 256) {
        const int row = b + (j >> 7) * 16;
        const int sub = j & 127;
        const int idx = row * 128 + sub;
        const int h = sub >> 5;
        const int c8 = sub & 31;
        const float2 mlA = localML[row * 8 + localHalf * 4 + h];
        const uint2 mlBRaw = __ldcg(peerMLSrc + row * 4 + h);
        const float2 mlB = make_float2(__uint_as_float(mlBRaw.x), __uint_as_float(mlBRaw.y));
        const bool hasA = (mlA.y > 0.0f && mlA.x > -1.0e30f);
        const bool hasB = (mlB.y > 0.0f && mlB.x > -1.0e30f);
        float wA = 0.0f, wB = 0.0f;
        if (hasA && hasB) {
            const float mx = fmaxf(mlA.x, mlB.x);
            const float eA = mlA.y * __expf(mlA.x - mx);
            const float eB = mlB.y * __expf(mlB.x - mx);
            const float inv = 1.0f / (eA + eB);
            wA = eA * inv;
            wB = eB * inv;
        } else if (hasA) {
            wA = 1.0f;
        } else if (hasB) {
            wB = 1.0f;
        }
        union { uint4 u4; half2 h2[4]; } vA, vB, vG, vOut;
        vA.u4 = localO[row * 256 + localHalf * 128 + sub];
        vB.u4 = __ldcg(peerOSrc + idx);
        vG.u4 = qgate[(row * 4 + h) * 64 + 32 + c8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(vA.h2[k]);
            const float2 b2 = __half22float2(vB.h2[k]);
            const float2 g = __half22float2(vG.h2[k]);
            const float m0 = fmaf(a.x, wA, b2.x * wB) * __frcp_rn(1.0f + __expf(-g.x));
            const float m1 = fmaf(a.y, wA, b2.y * wB) * __frcp_rn(1.0f + __expf(-g.y));
            vOut.h2[k] = __floats2half2_rn(m0, m1);
        }
        output[idx] = vOut.u4;
    }
}

template <typename T, int Ranks, bool OwnerOnly = false>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReduceKernel(CustomArPointers rankData,
                                  CustomArRankSignals allSignals,
                                  CustomArSignal *selfSignal,
                                  T *__restrict__ output,
                                  int rank, int packedCount,
                                  bool writeAfterBarrier) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    P deferredResult;
    int deferredIndex = -1;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         (!OwnerOnly || rank == 0) && index < packedCount; index += gridDim.x * blockDim.x) {
        const P *first = reinterpret_cast<const P *>(pointers.ptrs[0]);
        P firstValue = first[index];
        A sum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            sum.data[item] = CustomArUpcast(firstValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            P value = reinterpret_cast<const P *>(pointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                sum.data[item] += CustomArUpcast(value.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            result.data[item] = CustomArDowncast<T>(sum.data[item]);
        }
        if (writeAfterBarrier) {
            // The launch side enables this only when each thread owns at most
            // one packed vector, so the exact result can stay in registers.
            deferredResult = result;
            deferredIndex = index;
        } else {
            reinterpret_cast<P *>(output)[index] = result;
        }
    }
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
    if (writeAfterBarrier) {
        // All signal lanes must finish the cross-GPU final barrier before any
        // rank overwrites its input.  This replaces the old scratch write plus
        // 8 KiB graph memcpy node with one local store, while preserving the
        // rank-ordered FP32 accumulation byte for byte.
        __syncthreads();
        if (deferredIndex >= 0) {
            reinterpret_cast<P *>(output)[deferredIndex] = deferredResult;
        }
    }
}

// The one-stage kernel makes every rank read the complete tensor from every
// peer. That is ideal for decode-sized messages, but it is not the algorithm
// vLLM uses for larger TP>=4 messages. Reduce-scatter into per-rank scratch,
// publish it with a system-scope barrier, then all-gather into the destination.
// The publish barrier also makes in-place output safe: all peer reads from the
// original inputs have completed before any rank starts overwriting them.
template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReduceTwoStageKernel(
        CustomArPointers rankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData pointers = rankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int part = packedCount / Ranks;
    const int localStart = rank * part;
    const int localEnd = rank == Ranks - 1 ? packedCount : localStart + part;
    const int largestPart = part + packedCount % Ranks;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = localStart + thread; index < localEnd; index += stride) {
        P firstValue = reinterpret_cast<const P *>(pointers.ptrs[0])[index];
        A sum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            sum.data[item] = CustomArUpcast(firstValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            P value = reinterpret_cast<const P *>(pointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                sum.data[item] += CustomArUpcast(value.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            result.data[item] = CustomArDowncast<T>(sum.data[item]);
        }
        localScratch[index - localStart] = result;
    }

    CustomArBarrierPublish<Ranks>(allSignals, selfSignal, rank);
    P *packedOutput = reinterpret_cast<P *>(output);
    // Keep the same global thread mapping as reduce-scatter: the system-scope
    // publish barrier guarantees peer visibility for matching producer and
    // consumer threads.  The start barrier of the next collective also keeps
    // this shared scratch from being reused before every rank finishes gather.
    for (int offset = thread; offset < largestPart; offset += stride) {
        P values[Ranks];
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                const P *sourceScratch =
                    reinterpret_cast<const P *>(allScratch.scratch[source]);
                values[source] = sourceScratch[offset];
            }
        }
        // Issue peer reads before their dependent output stores, allowing
        // remote memory latency to overlap across ranks. This compiler fence
        // does not replace the system-scope publication barrier above.
        asm volatile("" ::: "memory");
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                packedOutput[source * part + offset] = values[source];
            }
        }
    }
}

template <typename T>
struct CustomArPairType {
    using Type = T;
};

template <>
struct CustomArPairType<half> {
    using Type = half2;
};

template <>
struct CustomArPairType<__nv_bfloat16> {
    using Type = __nv_bfloat162;
};

template <typename T>
__device__ __forceinline__ T CustomArPairAdd(T a, T b) {
    return a + b;
}

template <>
__device__ __forceinline__ half CustomArPairAdd(half a, half b) {
    return __hadd(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat16 CustomArPairAdd(
        __nv_bfloat16 a, __nv_bfloat16 b) {
    return __hadd(a, b);
}

template <>
__device__ __forceinline__ half2 CustomArPairAdd(half2 a, half2 b) {
    return __hadd2(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat162 CustomArPairAdd(
        __nv_bfloat162 a, __nv_bfloat162 b) {
    return __hadd2(a, b);
}

template <typename T>
__device__ __forceinline__ void CustomArAddPacket(
        typename CustomArPacked<T>::P &first,
        const typename CustomArPacked<T>::P &second) {
    using Pair = typename CustomArPairType<T>::Type;
    Pair *firstPairs = reinterpret_cast<Pair *>(&first);
    const Pair *secondPairs = reinterpret_cast<const Pair *>(&second);
#pragma unroll
    for (int item = 0; item < 16 / (int)sizeof(Pair); ++item) {
        firstPairs[item] = CustomArPairAdd(firstPairs[item],
                                           secondPairs[item]);
    }
}

// Reduce the routed and shared-expert partials independently, including the
// destination-type rounding boundary of each collective, and only then add
// them.  A rank-local pre-add would instead round before the cross-rank sum and
// changes DeepSeek-V4 target logits.
template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReducePairAddKernel(
        CustomArPointers firstRankData,
        CustomArPointers secondRankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData firstPointers = firstRankData.Load();
    CustomArRankData secondPointers = secondRankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = thread; index < packedCount; index += stride) {
        P firstValue =
            reinterpret_cast<const P *>(firstPointers.ptrs[0])[index];
        P secondValue =
            reinterpret_cast<const P *>(secondPointers.ptrs[0])[index];
        A firstSum;
        A secondSum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            firstSum.data[item] = CustomArUpcast(firstValue.data[item]);
            secondSum.data[item] = CustomArUpcast(secondValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            firstValue =
                reinterpret_cast<const P *>(firstPointers.ptrs[peer])[index];
            secondValue =
                reinterpret_cast<const P *>(secondPointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                firstSum.data[item] += CustomArUpcast(firstValue.data[item]);
                secondSum.data[item] += CustomArUpcast(secondValue.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            const T firstRounded =
                CustomArDowncast<T>(firstSum.data[item]);
            const T secondRounded =
                CustomArDowncast<T>(secondSum.data[item]);
            result.data[item] = CustomArPairAdd(firstRounded, secondRounded);
        }
        localScratch[index] = result;
    }

    // All peers must finish reading both source tensors before an in-place
    // destination may overwrite the first source.
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
    __syncthreads();
    P *packedOutput = reinterpret_cast<P *>(output);
    for (int index = thread; index < packedCount; index += stride) {
        packedOutput[index] = localScratch[index];
    }
}

template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReducePairAddTwoStageKernel(
        CustomArPointers firstRankData,
        CustomArPointers secondRankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData firstPointers = firstRankData.Load();
    CustomArRankData secondPointers = secondRankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int part = packedCount / Ranks;
    const int localStart = rank * part;
    const int localEnd = rank == Ranks - 1 ? packedCount : localStart + part;
    const int largestPart = part + packedCount % Ranks;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = localStart + thread; index < localEnd; index += stride) {
        P firstValue =
            reinterpret_cast<const P *>(firstPointers.ptrs[0])[index];
        P secondValue =
            reinterpret_cast<const P *>(secondPointers.ptrs[0])[index];
        A firstSum;
        A secondSum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            firstSum.data[item] = CustomArUpcast(firstValue.data[item]);
            secondSum.data[item] = CustomArUpcast(secondValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            firstValue =
                reinterpret_cast<const P *>(firstPointers.ptrs[peer])[index];
            secondValue =
                reinterpret_cast<const P *>(secondPointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                firstSum.data[item] += CustomArUpcast(firstValue.data[item]);
                secondSum.data[item] += CustomArUpcast(secondValue.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            const T firstRounded =
                CustomArDowncast<T>(firstSum.data[item]);
            const T secondRounded =
                CustomArDowncast<T>(secondSum.data[item]);
            result.data[item] = CustomArPairAdd(firstRounded, secondRounded);
        }
        localScratch[index - localStart] = result;
    }

    CustomArBarrierPublish<Ranks>(allSignals, selfSignal, rank);
    P *packedOutput = reinterpret_cast<P *>(output);
    for (int offset = thread; offset < largestPart; offset += stride) {
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                const P *sourceScratch =
                    reinterpret_cast<const P *>(allScratch.scratch[source]);
                packedOutput[source * part + offset] = sourceScratch[offset];
            }
        }
    }
}

// Qwen's tensor-parallel row projections reduce a rank-local partial and then
// add a replicated residual. Folding both operations into the direct-read
// kernel removes the rank-0 add/rank-1 copy, in-place scratch output and
// scratch copy-back that the generic graph path otherwise needs. The two
// half-precision additions intentionally preserve the eager TP=2 order:
// (rank0 + rank1) + residual.
template <typename T>
__global__ __launch_bounds__(kCustomArThreads, 1)
void FastllmCustomAllReduceAddKernel(CustomArPointers rankData,
                                     CustomArRankSignals allSignals,
                                     CustomArSignal *selfSignal,
                                     const T *__restrict__ residual,
                                     T *__restrict__ output,
                                     int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<2>(allSignals, selfSignal, rank);
    const P *rank0 = reinterpret_cast<const P *>(pointers.ptrs[0]);
    const P *rank1 = reinterpret_cast<const P *>(pointers.ptrs[1]);
    const P *packedResidual = reinterpret_cast<const P *>(residual);
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < packedCount; index += gridDim.x * blockDim.x) {
        P first = rank0[index];
        P second = rank1[index];
        P residualValue = packedResidual[index];
        CustomArAddPacket<T>(first, second);
        CustomArAddPacket<T>(first, residualValue);
        reinterpret_cast<P *>(output)[index] = first;
    }
    CustomArBarrierFinal<2>(allSignals, selfSignal, rank);
}

template <typename T>
struct CustomArZeroBits;

template <>
struct CustomArZeroBits<half> {
    using Type = uint16_t;
    static constexpr Type positive = 0x0000U;
    static constexpr Type negative = 0x8000U;
};

template <>
struct CustomArZeroBits<__nv_bfloat16> {
    using Type = uint16_t;
    static constexpr Type positive = 0x0000U;
    static constexpr Type negative = 0x8000U;
};

template <>
struct CustomArZeroBits<float> {
    using Type = uint32_t;
    static constexpr Type positive = 0x00000000U;
    static constexpr Type negative = 0x80000000U;
};

template <typename T>
__device__ __forceinline__ void CustomArClearPositiveZero(T &value) {
    using Bits = typename CustomArZeroBits<T>::Type;
    Bits *bits = reinterpret_cast<Bits *>(&value);
    if (*bits == CustomArZeroBits<T>::positive) {
        *bits = CustomArZeroBits<T>::negative;
    }
}

template <typename T>
__device__ __forceinline__ bool CustomArIsPositiveZero(const T &value) {
    using Bits = typename CustomArZeroBits<T>::Type;
    return *reinterpret_cast<const Bits *>(&value) ==
           CustomArZeroBits<T>::positive;
}

template <typename P>
__device__ __forceinline__ void CustomArLoadGlobal16(
        P &value, const void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const char *address = reinterpret_cast<const char *>(base) +
                          (size_t)index * sizeof(P);
    uint4 raw;
    asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
    value = *reinterpret_cast<const P *>(&raw);
}

template <typename P>
__device__ __forceinline__ void CustomArLoadRelaxedSystem16(
        P &value, const void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const char *address = reinterpret_cast<const char *>(base) +
                          (size_t)index * sizeof(P);
    uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
#else
    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
#endif
    value = *reinterpret_cast<const P *>(&raw);
}

template <typename P>
__device__ __forceinline__ void CustomArStoreGlobal16(
        const P &value, void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const uint4 raw = *reinterpret_cast<const uint4 *>(&value);
    char *address = reinterpret_cast<char *>(base) +
                    (size_t)index * sizeof(P);
    asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
}

template <typename P>
__device__ __forceinline__ void CustomArStoreRelaxedSystem16(
        const P &value, void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const uint4 raw = *reinterpret_cast<const uint4 *>(&value);
    char *address = reinterpret_cast<char *>(base) +
                    (size_t)index * sizeof(P);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
#else
    asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
#endif
}

template <bool UsePdl>
__device__ __forceinline__ void CustomArPdlWait() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template <bool UsePdl>
__device__ __forceinline__ void CustomArPdlTrigger() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
#endif
}

// TP=2 Lamport-style push reduction. Each source writes a 16-byte packet only
// to its peer's workspace; each target combines its direct local input with
// the peer packet polled from local memory. Positive zero is the empty-slot
// marker, so transmitted source +0 values are changed to -0.
// Double buffering and a per-block phase counter avoid a whole-grid peer
// barrier while keeping consecutive CUDA Graph replays independent.
template <typename T, bool UsePdl, int Rank>
__global__ __launch_bounds__(1024, 1)
void FastllmCustomAllReducePushAddKernel(
        const T *__restrict__ input,
        void *localWorkspace,
        void *peerWorkspace,
        CustomArSignal *selfSignal,
        const T *__restrict__ residual,
        T *__restrict__ output,
        int packedCount, size_t workspaceStride) {
    using P = typename CustomArPacked<T>::P;
    static_assert(Rank == 0 || Rank == 1, "TP=2 rank must be 0 or 1");
    CustomArPdlWait<UsePdl>();

    const int phase = selfSignal->pushCounter[blockIdx.x] & 1U;
    const size_t phaseOffset =
        (size_t)phase * 2ULL * workspaceStride;
    constexpr int peer = Rank ^ 1;
    void *pushPeer =
        reinterpret_cast<char *>(peerWorkspace) +
        phaseOffset + (size_t)Rank * workspaceStride;
    const int globalThread = blockIdx.x * blockDim.x + threadIdx.x;
    const int globalStride = gridDim.x * blockDim.x;

    for (int index = globalThread; index < packedCount;
         index += globalStride) {
        P value;
        CustomArLoadGlobal16(value, input, index);
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            CustomArClearPositiveZero(value.data[item]);
        }
        CustomArStoreRelaxedSystem16(value, pushPeer, index);
    }

    void *pollPeer =
        reinterpret_cast<char *>(localWorkspace) +
        phaseOffset + (size_t)peer * workspaceStride;
    const P *packedResidual = reinterpret_cast<const P *>(residual);
    P empty{};
    for (int index = globalThread; index < packedCount;
         index += globalStride) {
        P local;
        P remote;
        bool ready;
        CustomArLoadGlobal16(local, input, index);
        do {
            CustomArLoadRelaxedSystem16(remote, pollPeer, index);
            ready = true;
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                ready = ready &&
                        !CustomArIsPositiveZero(remote.data[item]);
            }
        } while (!ready);

        P residualValue = packedResidual[index];
        if constexpr (Rank == 0) {
            CustomArAddPacket<T>(local, remote);
            CustomArAddPacket<T>(local, residualValue);
            CustomArStoreGlobal16(local, output, index);
        } else {
            CustomArAddPacket<T>(remote, local);
            CustomArAddPacket<T>(remote, residualValue);
            CustomArStoreGlobal16(remote, output, index);
        }
        CustomArStoreGlobal16(empty, pollPeer, index);
    }

    CustomArPdlTrigger<UsePdl>();
    __syncthreads();
    if (threadIdx.x == 0) {
        selfSignal->pushCounter[blockIdx.x]++;
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
// BF16 collective/residual rounding stays unchanged. Packed small-row RMSNorm
// uses a 512-thread FP32 square-sum tree; the larger path keeps the established
// 256-thread tree and overlaps affine loads with communication through PDL.
using CustomArNormBF16 = __nv_bfloat16;
__device__ __forceinline__ float CustomArNormRound(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float CustomArNormWarpSum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}
using CustomArNormPacketType = CustomArPacked<CustomArNormBF16>::P;
__device__ __forceinline__ void CustomArNormPacket(CustomArNormPacketType reduced, CustomArNormBF16 *hidden,
                                                 const float *weight, CustomArNormBF16 *output, float eps,
                                                 float *sums, int t) {
    CustomArNormPacketType residual = ((CustomArNormPacketType *)hidden)[t];
    float4 wa = ((const float4 *)weight)[t * 2], wb = ((const float4 *)weight)[t * 2 + 1];
    float cached[8], affine[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w}, sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        cached[i] = CustomArNormRound((float)residual.data[i] + (float)reduced.data[i]);
        sum += cached[i] * cached[i];
    }
    sum = CustomArNormWarpSum(sum);
    if (t % 32 == 0)
        sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        float total = CustomArNormWarpSum(t < 16 ? sums[t] : 0);
        if (t == 0)
            sums[0] = total;
    }
    __syncthreads();
    float scale = rsqrtf(sums[0] / 4096 + eps);
    CustomArNormPacketType norm;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        residual.data[i] = __float2bfloat16_rn(cached[i]);
        norm.data[i] = __float2bfloat16_rn(CustomArNormRound(cached[i] * scale) * affine[i]);
    }
    ((CustomArNormPacketType *)hidden)[t] = residual;
    ((CustomArNormPacketType *)output)[t] = norm;
}
template <int Ranks>
__device__ __forceinline__ CustomArNormPacketType CustomArReducePacket(CustomArRankData p, int offset) {
    CustomArNormPacketType first = ((const CustomArNormPacketType *)p.ptrs[0])[offset];
    float sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sum[i] = (float)first.data[i];
#pragma unroll
    for (int peer = 1; peer < Ranks; ++peer) {
        CustomArNormPacketType v = ((const CustomArNormPacketType *)p.ptrs[peer])[offset];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum[i] += (float)v.data[i];
    }
    CustomArNormPacketType result;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        result.data[i] = __float2bfloat16_rn(sum[i]);
    return result;
}

// Slot zero is no longer needed once this rank has summed the expert rows.
// Each CTA publishes and consumes exactly its own packet range on every rank.
struct ExpertNormPack {
    FastllmMxfp8Activation target;
    const CustomArNormBF16 *residual;
    CustomArNormBF16 *feature;
    int stride;
    __device__ void operator()(int row, int col, CustomArNormBF16 x) const {
        if (feature) feature[size_t(row) * stride + col] = residual[row * 4096 + col];
        if (target.values) {
            const CustomArNormBF16 one[] = {x};
            fastllm_mxfp8::StoreGroup(target, row, col, one);
        }
    }
};
// Each row is split into eight contiguous 1 KiB slices. Write each slice to
// its reduction owner, so all eight operands of the TP sum are local reads.
template <bool Early>
__global__ void CustomArExpertRowsPeerPush(CustomArRankScratch boxes, CustomArRankSignals signals,
        CustomArNormPacketType *partials, const int32_t *ids, CustomArNormBF16 *out,
        int rank, CustomArNormBF16 *residual, const float *weight, CustomArNormBF16 *normed,
        float eps, FastllmMxfp8Activation next, CustomArNormBF16 *feature, int featureStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    const int row = blockIdx.x, t = threadIdx.x;
    if (!residual || next.values) cudaTriggerProgrammaticLaunchCompletion();
    unsigned mask = 0;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        int id;
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(id) : "l"(ids + row * 8 + slot) : "memory");
        mask |= unsigned(id >= 0) << slot;
    }
    if constexpr (Early) {
        if (residual) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(weight + t * 8) : "memory");
            asm volatile("prefetch.global.L2 [%0];" :: "l"(residual + row * 4096 + t * 8) : "memory");
        }
        fastllm::cuda_pdl::Wait();
    }
    auto box = [&](int peer) { return static_cast<CustomArNormPacketType *>(boxes.scratch[peer]); };
    {
        const int col = t;
        auto reduce = [&](auto all) {
            float2 sums[4]{};
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                if (!all && !(mask & (1u << slot))) continue;
                const auto value = partials[(row * 8 + slot) * 512 + col];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&value)[i]);
                    sums[i].x += f.x;
                    sums[i].y += f.y;
                }
            }
            CustomArNormPacketType result;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                reinterpret_cast<__nv_bfloat162 *>(&result)[i] = __floats2bfloat162_rn(sums[i].x, sums[i].y);
            return result;
        };
        const auto result = mask == 255 ? reduce(std::true_type{}) : reduce(std::false_type{});
        CustomArStoreGlobal16(result, box(col / 64), (row * 8 + rank) * 64 + col % 64);
    }
    // The second rendezvous of the previous invocation protects the incoming
    // slices. This first rendezvous also retires reads of its returned row.
    __syncthreads();
    CustomArBarrierStart<8>(signals, signals.signals[rank], rank);
    __shared__ CustomArNormPacketType slice[64];
    if (t < 64) {
        float sum[8]{};
#pragma unroll
        for (int peer = 0; peer < 8; ++peer) {
            const auto x = box(rank)[(row * 8 + peer) * 64 + t];
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += float(x.data[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) slice[t].data[i] = __float2bfloat16_rn(sum[i]);
    }
    __syncthreads();
    const auto reduced = slice[t % 64];
    CustomArStoreGlobal16(reduced, box(t / 64), 4096 + row * 512 + rank * 64 + t % 64);
    CustomArBarrierPublish<8>(signals, signals.signals[rank], rank);
    const int offset = row * 512 + t;
    const auto result = box(rank)[4096 + offset];
    reinterpret_cast<CustomArNormPacketType *>(out)[offset] = result;
    if (!residual) return;
    auto h = reinterpret_cast<const CustomArNormPacketType *>(residual)[offset];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        reinterpret_cast<__nv_bfloat162 *>(&h)[i] = __hadd2(
            reinterpret_cast<const __nv_bfloat162 *>(&h)[i],
            reinterpret_cast<const __nv_bfloat162 *>(&result)[i]);
    reinterpret_cast<CustomArNormPacketType *>(residual)[offset] = h;
    if (feature) {
        auto *dst = feature + size_t(row) * featureStride + t * 8;
        if (!(reinterpret_cast<uintptr_t>(dst) & 15))
            *reinterpret_cast<CustomArNormPacketType *>(dst) = h;
        else
            for (int i = 0; i < 8; ++i) dst[i] = h.data[i];
    }
    __shared__ CustomArNormPacketType rowHidden[512];
    __shared__ float partial[8];
    rowHidden[t] = h;
    __syncthreads();
    // Preserve the 256-lane reference sum tree before packing eight BF16s per lane.
    if (t < 256) {
        const auto *values = reinterpret_cast<const CustomArNormBF16 *>(rowHidden);
        float sum = 0.f;
#pragma unroll
        for (int i = t; i < 4096; i += 256) {
            const float x = float(values[i]);
            sum += x * x;
        }
        sum = fastllm::cuda::WarpSum(sum);
        if (t % 32 == 0) partial[t / 32] = sum;
    }
    __syncthreads();
    const int lane = t % 32;
    const float inv = rsqrtf(fastllm::cuda::WarpSum(lane < 8 ? partial[lane] : 0.f) / 4096.f + eps);
    CustomArNormPacketType normalized;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        normalized.data[i] = __float2bfloat16_rn(float(__float2bfloat16_rn(float(h.data[i]) * inv)) * weight[t * 8 + i]);
    reinterpret_cast<CustomArNormPacketType *>(normed)[offset] = normalized;
    if (next.values) fastllm_mxfp8::Store8(next, row, t * 8, *reinterpret_cast<const uint4 *>(&normalized));
#endif
}

template <int Ranks, bool Norm = false>
__global__ void CustomArExpertRowsKernel(CustomArPointers registered, CustomArRankSignals signals,
        CustomArSignal *self, CustomArNormPacketType *local, const int32_t *ids, CustomArNormBF16 *out,
        int rank, int packets, int rowPackets, int topk, CustomArNormBF16 *residual = nullptr,
        const float *weight = nullptr, CustomArNormBF16 *normed = nullptr, float eps = 0, FastllmMxfp8Activation next = {},
        CustomArNormBF16 *feature = nullptr, int featureStride = 0) {
    const CustomArRankData peers = registered.Load();
    const int base = blockIdx.x * (Norm ? 512 : blockDim.x) + threadIdx.x;
    constexpr int parts = Norm ? 2 : 1;
    int offsets[parts];
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int packet = base + part * blockDim.x;
        if (packet >= packets) continue;
        const int row = packet / rowPackets;
        const int first = row * topk * rowPackets + packet % rowPackets;
        offsets[part] = first;
        float sum[8] = {};
        for (int slot = 0; slot < (Norm ? 8 : topk); ++slot) {
            if (ids[row * topk + slot] < 0) continue;
            const auto value = local[first + slot * rowPackets];
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += float(value.data[i]);
        }
        CustomArNormPacketType result;
#pragma unroll
        for (int i = 0; i < 8; ++i) result.data[i] = __float2bfloat16_rn(sum[i]);
        local[first] = result;
    }
    __syncthreads();
    CustomArBarrierStart<Ranks>(signals, self, rank);
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int packet = base + part * blockDim.x;
        if (packet < packets)
            reinterpret_cast<CustomArNormPacketType *>(out)[packet] = CustomArReducePacket<Ranks>(peers, offsets[part]);
    }
    CustomArBarrierFinal<Ranks>(signals, self, rank);
    if constexpr (Norm) {
        __syncthreads();
        fastllm::cuda_norm::AddRMSNormBody<CustomArNormBF16, 4096, true, false>(
            residual, out, weight, normed, 4096, eps, false, ExpertNormPack{next, residual, feature, featureStride});
    }
}

// Publish each rank's slice in row-major scratch. Both consumers retain their
// own RMS reduction tree and BF16 rounding after gathering the same row.
template <int Ranks>
__device__ __forceinline__ void CustomArPublishRowSlice(CustomArRankData peers, CustomArRankScratch scratch,
        CustomArRankSignals signals, CustomArSignal *self, int rank) {
    constexpr int width = 512 / Ranks, pitch = width + 512 % Ranks;
    if (threadIdx.x < (rank == Ranks - 1 ? pitch : width)) {
        auto *local = static_cast<CustomArNormPacketType *>(scratch.scratch[rank]);
        local[blockIdx.x * pitch + threadIdx.x] =
            CustomArReducePacket<Ranks>(peers, blockIdx.x * 512 + rank * width + threadIdx.x);
    }
    CustomArBarrierPublish<Ranks>(signals, self, rank);
}

template <int Ranks>
__device__ __forceinline__ CustomArNormPacketType CustomArGatherRowPacket(CustomArRankScratch scratch, int col) {
    constexpr int width = 512 / Ranks, pitch = width + 512 % Ranks;
    const int owner = min(col / width, Ranks - 1);
    const auto *source = static_cast<const CustomArNormPacketType *>(scratch.scratch[owner]);
    return source[blockIdx.x * pitch + col - owner * width];
}

// Match the draft's standalone 256-lane RMS reduction and BF16 affine boundary.
__global__ void DraftReduceAddNorm7(CustomArPointers registered, CustomArRankSignals signals,
        CustomArSignal *self, CustomArRankScratch scratch, CustomArNormBF16 *residual, const float *weight,
        CustomArNormBF16 *output, float eps, int rank) {
    CustomArBarrierStart<8>(signals, self, rank);
    CustomArPublishRowSlice<8>(registered.Load(), scratch, signals, self, rank);
    for (int i = threadIdx.x; i < 512; i += 256)
        reinterpret_cast<CustomArNormPacketType *>(output)[blockIdx.x * 512 + i] =
            CustomArGatherRowPacket<8>(scratch, i);
    __syncthreads();
    fastllm::cuda_norm::AddRMSNormBody<CustomArNormBF16, 4096, true, false>(residual, output,
        weight, output, 4096, eps, false, fastllm::cuda_norm::NoNormSideOutput{});
}

template <int Ranks, bool Direct>
__global__ __launch_bounds__(512, 1) void FastllmCustomAllReduceRMSNormKernel(
    CustomArPointers data, CustomArRankSignals signals, CustomArSignal *self, CustomArRankScratch scratch,
    CustomArNormBF16 *hidden, const float *weight, CustomArNormBF16 *output, float eps, int rank) {
    __shared__ float sums[16];
    // One CTA owns one complete row; the launcher caps the grid at the
    // number of available collective signal slots.
    int t = threadIdx.x, row = blockIdx.x;
    CustomArRankData p = data.Load();
    CustomArBarrierStart<Ranks>(signals, self, rank);
    if constexpr (!Direct) CustomArPublishRowSlice<Ranks>(p, scratch, signals, self, rank);
    // Publish completes all reads of the original input. Two-stage peers now
    // read only scratch; the next collective's start barrier cannot pass until
    // every peer has finished this kernel, so it also protects scratch reuse.
    CustomArNormPacketType v;
    if constexpr (Direct)
        v = CustomArReducePacket<Ranks>(p, row * 512 + t);
    else
        v = CustomArGatherRowPacket<Ranks>(scratch, t);
    CustomArNormPacket(v, hidden + row * 4096, weight, output + row * 4096, eps, sums, t);
    if constexpr (Direct)
        CustomArBarrierFinal<Ranks>(signals, self, rank);
}
template <int Ranks, bool TwoStage>
__global__ void FastllmCustomAllReduceResidualKernel(CustomArPointers data, CustomArRankSignals signals,
                                                   CustomArSignal *self, CustomArRankScratch scratch,
                                                   CustomArNormBF16 *hidden, int rank, int packedCount) {
    CustomArRankData p = data.Load();
    int t = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    CustomArBarrierStart<Ranks>(signals, self, rank);
    if constexpr (TwoStage) {
        int part = packedCount / Ranks, first = rank * part,
            last = rank == Ranks - 1 ? packedCount : first + part;
        for (int i = first + t; i < last; i += stride)
            ((CustomArNormPacketType *)scratch.scratch[rank])[i - first] = CustomArReducePacket<Ranks>(p, i);
        CustomArBarrierPublish<Ranks>(signals, self, rank);
        for (int offset = t; offset < part + packedCount % Ranks; offset += stride) {
            CustomArNormPacketType values[Ranks], residuals[Ranks];
#pragma unroll
            for (int peer = 0; peer < Ranks; ++peer) {
                int n = peer == Ranks - 1 ? packedCount - peer * part : part;
                if (offset < n) {
                    values[peer] = ((const CustomArNormPacketType *)scratch.scratch[peer])[offset];
                    residuals[peer] = ((CustomArNormPacketType *)hidden)[peer * part + offset];
                }
            }
            asm volatile("" ::: "memory");
#pragma unroll
            for (int peer = 0; peer < Ranks; ++peer) {
                int n = peer == Ranks - 1 ? packedCount - peer * part : part;
                if (offset < n) {
                    CustomArAddPacket<CustomArNormBF16>(values[peer], residuals[peer]);
                    ((CustomArNormPacketType *)hidden)[peer * part + offset] = values[peer];
                }
            }
        }
    } else {
        for (int i = t; i < packedCount; i += stride) {
            CustomArNormPacketType value = CustomArReducePacket<Ranks>(p, i),
                                   residual = ((CustomArNormPacketType *)hidden)[i];
            CustomArAddPacket<CustomArNormBF16>(value, residual);
            ((CustomArNormPacketType *)hidden)[i] = value;
        }
        CustomArBarrierFinal<Ranks>(signals, self, rank);
    }
}
__device__ __forceinline__ void CustomArNormRow256(const CustomArNormBF16 *input, const float *affine,
        CustomArNormBF16 *output, float eps, float *sums) {
    float value[16], partial = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        value[i] = (float)input[threadIdx.x + i * 256];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        partial += value[i] * value[i];
    partial = CustomArNormWarpSum(partial);
    if (threadIdx.x % 32 == 0)
        sums[threadIdx.x / 32] = partial;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = CustomArNormWarpSum(threadIdx.x < 8 ? sums[threadIdx.x] : 0);
        if (threadIdx.x == 0)
            sums[0] = total;
    }
    __syncthreads();
    float scale = rsqrtf(sums[0] / 4096 + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i)
        output[threadIdx.x + i * 256] =
            __float2bfloat16_rn(CustomArNormRound(value[i] * scale) * affine[i]);
}

__global__ void FastllmCustomRMSNormPdlKernel(const CustomArNormBF16 *input, const float *weight,
                                           CustomArNormBF16 *output, float eps) {
    __shared__ float sums[8];
    float affine[16];
    int row = blockIdx.x;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        affine[i] = weight[threadIdx.x + i * 256];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    CustomArNormRow256(input + row * 4096, affine, output + row * 4096, eps, sums);
}

// Reuse a bounded set of collective signal slots for arbitrarily many rows.
template <int Ranks>
__global__ void FastllmCustomAllReduceNormRowsKernel(CustomArPointers data, CustomArRankSignals signals,
        CustomArSignal *self, CustomArRankScratch scratch, CustomArNormBF16 *hidden, const float *weight,
        CustomArNormBF16 *output, float eps, int rank, int rows, bool staged) {
    __shared__ __align__(16) CustomArNormBF16 values[4096];
    __shared__ float sums[8];
    const CustomArRankData peers = data.Load();
    constexpr int part = 512 / Ranks, pitch = part + 512 % Ranks;
    float affine[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) affine[i] = weight[threadIdx.x + i * 256];
    CustomArBarrierStart<Ranks>(signals, self, rank);
    if (staged) {
        // A rank computes its slice of every row owned by the CTA. The
        // other ranks gather that slice after a single publish handshake.
        const int t = threadIdx.x;
        if (t < (rank == Ranks - 1 ? pitch : part))
            for (int row = blockIdx.x; row < rows; row += gridDim.x)
                reinterpret_cast<CustomArNormPacketType *>(scratch.scratch[rank])[row * pitch + t] =
                    CustomArReducePacket<Ranks>(peers, row * 512 + rank * part + t);
        CustomArBarrierPublish<Ranks>(signals, self, rank);
    }
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        auto *residual = reinterpret_cast<CustomArNormPacketType *>(hidden + row * 4096);
        for (int t = threadIdx.x; t < 512; t += 256) {
            const int peer = min(t / part, Ranks - 1);
            auto v = staged ? reinterpret_cast<const CustomArNormPacketType *>(scratch.scratch[peer])[
                                  row * pitch + t - peer * part]
                            : CustomArReducePacket<Ranks>(peers, row * 512 + t);
            CustomArAddPacket<CustomArNormBF16>(v, residual[t]);
            reinterpret_cast<CustomArNormPacketType *>(values)[t] = residual[t] = v;
        }
        __syncthreads();
        CustomArNormRow256(values, affine, output + row * 4096, eps, sums);
        if (row + gridDim.x < rows) __syncthreads();
    }
    // Publish completed all peer input reads. The next collective starts
    // only after every rank has finished reading the shared scratch.
    if (!staged) CustomArBarrierFinal<Ranks>(signals, self, rank);
}

template <int Ranks, int RowsPerBlock>
__global__ __launch_bounds__(256 * RowsPerBlock, 1)
void FastllmCustomAllGatherRMSNormKernel(CustomArPointers data,
        CustomArRankSignals signals, CustomArSignal *self, CustomArNormBF16 *hidden,
        const float *weight, CustomArNormBF16 *output, float eps, int rank, int rows) {
    __shared__ float sums[RowsPerBlock][8];
    CustomArRankData pointers = data.Load();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    CustomArBarrierStart<Ranks>(signals, self, rank);
    // The launcher fits all row groups into the existing collective signal
    // slots. Each group keeps the same 256-lane RMSNorm reduction tree.
    const int t = threadIdx.x % 256, slot = threadIdx.x / 256;
    const int row = blockIdx.x * RowsPerBlock + slot;
    // The owner ranges are [floor(N*r/R), floor(N*(r+1)/R)). This also
    // handles N < R without reading an empty owner's allocation.
    const int owner = ((int64_t)(row + 1) * Ranks - 1) / rows;
    const auto *branch = row < rows
        ? (const CustomArNormBF16 *)pointers.ptrs[owner] + row * 4096 : nullptr;
    float value[16], affine[16], partial = 0;
    if (row < rows) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = t + i * 256;
            value[i] = CustomArNormRound((float)hidden[row * 4096 + c] + (float)branch[c]);
            affine[i] = weight[c];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            hidden[row * 4096 + t + i * 256] = __float2bfloat16_rn(value[i]);
            partial += value[i] * value[i];
        }
    }
    partial = CustomArNormWarpSum(partial);
    if (t % 32 == 0) sums[slot][t / 32] = partial;
    __syncthreads();
    if (t < 32) {
        float total = CustomArNormWarpSum(t < 8 ? sums[slot][t] : 0);
        if (t == 0) sums[slot][0] = total;
    }
    __syncthreads();
    float scale = rsqrtf(sums[slot][0] / 4096 + eps);
    if (row < rows) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
            output[row * 4096 + t + i * 256] =
                __float2bfloat16_rn(CustomArNormRound(value[i] * scale) * affine[i]);
    }
    // Protect the owner slices until every peer has finished reading, even
    // when the next graph node immediately reuses the MoE output allocation.
    CustomArBarrierFinal<Ranks>(signals, self, rank);
}

template <int Ranks>
__global__ void FastllmCustomAllGatherResidualKernel(CustomArPointers data,
        CustomArRankSignals signals, CustomArSignal *self,
        CustomArNormBF16 *hidden, int rank, int rows) {
    CustomArRankData pointers = data.Load();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    CustomArBarrierStart<Ranks>(signals, self, rank);
    const int maxPart = ((rows + Ranks - 1) / Ranks) * (4096 / 8);
    for (int offset = blockIdx.x * blockDim.x + threadIdx.x;
         offset < maxPart; offset += gridDim.x * blockDim.x) {
        CustomArNormPacketType values[Ranks], residuals[Ranks];
#pragma unroll
        for (int peer = 0; peer < Ranks; ++peer) {
            const int first = (int64_t)rows * peer / Ranks * (4096 / 8);
            const int end = (int64_t)rows * (peer + 1) / Ranks * (4096 / 8);
            if (first + offset < end) {
                values[peer] = ((const CustomArNormPacketType *)pointers.ptrs[peer])[first + offset];
                residuals[peer] = ((const CustomArNormPacketType *)hidden)[first + offset];
            }
        }
#pragma unroll
        for (int peer = 0; peer < Ranks; ++peer) {
            const int first = (int64_t)rows * peer / Ranks * (4096 / 8);
            const int end = (int64_t)rows * (peer + 1) / Ranks * (4096 / 8);
            if (first + offset < end) {
                CustomArAddPacket<CustomArNormBF16>(values[peer], residuals[peer]);
                ((CustomArNormPacketType *)hidden)[first + offset] = values[peer];
            }
        }
    }
    CustomArBarrierFinal<Ranks>(signals, self, rank);
}
#endif

struct CustomArState {
    std::mutex mutex;
    std::condition_variable condition;
    std::atomic<bool> runtimeEnabled{false};
    std::atomic<uint32_t> enabledPaths{0};
    bool resetting = false;
    bool initializing = false;
    int activeCalls = 0;
    bool initAttempted = false;
    bool initialized = false;
    bool logged = false;
    uint64_t ncclGeneration = 0;
    std::vector<int> devices;
    std::map<int, int> rankByDevice;
    CustomArRankSignals allSignals{};
    CustomArRankScratch allScratch{};
    CustomArRankScratch expertBoxes{};
    CustomArPushWorkspaces allPushWorkspaces{};
    CustomArPush16BPtrs4 push16BPtrs{};
    CustomArPush16BFlagPtrs4 push16BFlags{};
    bool push16BReady = false;
    CustomArPush16BPtrs4 push2SPtrs{};
    CustomArPush2SFlagPtrs4 push2SFlags{};
    bool push2SReady = false;
    CustomArPush16BPtrs5 push16B5Ptrs{};
    CustomArPush16BFlagPtrs5 push16B5Flags{};
    bool push16B5Ready = false;
    CustomArPush16BPtrs5 push2S5Ptrs{};
    CustomArPush2SFlagPtrs5 push2S5Flags{};
    bool push2S5Ready = false;
    CustomArPush16BPtrs4 combinePushPtrs{};
    CustomArCombineFlagPtrs4 combinePushFlags{};
    CustomArCombineFlag4 *rank4CombineStepFlag = nullptr;
    size_t combinePushFrameBytes = kCustomArCombinePushFrameBytes;
    bool combinePushReady = false;
    char *scatter4to1Buf = nullptr;
    char *scatter4to1RouteBuf = nullptr;
    CustomArScatter4to1Flag *scatter4to1Flags[5]{};
    bool scatter4to1Ready = false;
    CustomArPush16BPtrs4 hcPushPtrs{};
    CustomArPush16BFlagPtrs4 hcPushFlags{};
    bool hcPushReady = false;
    CustomArPush16BPtrs4 pairPushPtrs{};
    CustomArPush16BFlagPtrs4 pairPushFlags{};
    bool pairPushReady = false;
    CustomArPush16BPtrs4 bcastPtrs{};
    CustomArBcastFlagPtrs4 bcastFlags{};
    bool bcastReady = false;
    std::unique_ptr<CustomArTaggedPeer> taggedPeer;
    int hopperSignalSlots = 0;
    bool swaFusionEnabled = false;
    std::unique_ptr<SwaOutputState> swaOutput;
    void *inplaceScratch[kCustomArMaxRanks]{};
    int pushBlocks = 0;
    bool sm120EightRanks = false, expertRowsPush = false;
    bool fastSwaVerify = false, fastDsaVerify = false;
    int splitDsaGrid = 0;
    bool pushAvailable = false;
    bool pushUsePdl = false;
    bool captureFallbackLogged = false;
    std::map<std::vector<uintptr_t>, std::vector<CustomArRankData *> > registrations;

    std::atomic<uint64_t> generation{0};
    int arrived = 0;
    int pendingCount = 0;
    int pendingType = -1;
    bool pendingMismatch = false;
    bool pendingTransientInputs = false;
    // Per-rank call ordinals identify *which* tensor a peer is on.  The
    // pointer tuple alone pairs ranks by arrival order, so any asymmetry in
    // the ranks' collective call streams shifts every later round (silent
    // wrong results, or an out-of-range read of a freed peer buffer).
    uint64_t rankCallSequence[kCustomArMaxRanks]{};
    uint64_t pendingSequences[kCustomArMaxRanks]{};
    bool sequenceDesyncLogged = false;
    bool lastRegistrationOk = false;
    bool lastRegistrationMissDuringCapture = false;
    std::vector<void *> pendingInputs;
    std::vector<char> pendingCapturing;
    // Pointer-local guard results (non-null and 16-byte aligned).  Unlike the
    // byte size and dtype, a pointer's alignment can differ from rank to rank,
    // so this must not be decided locally: every rank folds its own flag in
    // here and the rendezvous makes the launch-or-fall-back decision
    // collective.
    std::vector<char> pendingAligned;
    // Every rank consumes the published round before the next round can finish.
    // A successful round uses either a stable map entry or the inline peer tuple.
    const std::vector<CustomArRankData *> *lastRegistration = nullptr;
    CustomArRankData lastInputs{};
};

CustomArState &GetCustomArState() {
    static CustomArState *state = new CustomArState();
    return *state;
}

struct CustomArAllocation {
    int device = -1;
    void *pointer = nullptr;
    std::unique_ptr<CustomArTaggedPeer> taggedPeer;
    std::unique_ptr<SwaOutputState> swaOutput;
};

std::vector<CustomArAllocation> DetachCustomArAllocationsLocked(
        CustomArState &state) {
    std::vector<CustomArAllocation> allocations;
    if (state.taggedPeer) {
        allocations.push_back({-1, nullptr, std::move(state.taggedPeer)});
    }
    if (state.swaOutput) {
        CustomArAllocation allocation;
        allocation.swaOutput = std::move(state.swaOutput);
        allocations.push_back(std::move(allocation));
    }
    auto collect = [&](int rank, void *pointer) {
        if (pointer != nullptr && rank >= 0 &&
            rank < (int)state.devices.size()) {
            allocations.push_back({state.devices[rank], pointer});
        }
    };
    for (int rank = 0; rank < (int)state.devices.size() &&
                         rank < kCustomArMaxRanks; ++rank) {
        collect(rank, state.allSignals.signals[rank]);
        collect(rank, state.inplaceScratch[rank]);
        collect(rank, state.allPushWorkspaces.workspaces[rank]);
        if (rank < 4) {
            collect(rank, state.push16BPtrs.buf[rank]);
            collect(rank, state.push16BFlags.flag[rank]);
            collect(rank, state.push2SPtrs.buf[rank]);
            collect(rank, state.push2SFlags.flag[rank]);
            collect(rank, state.combinePushPtrs.buf[rank]);
            collect(rank, state.combinePushFlags.flag[rank]);
            collect(rank, state.hcPushPtrs.buf[rank]);
            collect(rank, state.hcPushFlags.flag[rank]);
            collect(rank, state.pairPushPtrs.buf[rank]);
            collect(rank, state.pairPushFlags.flag[rank]);
            collect(rank, state.bcastPtrs.buf[rank]);
            collect(rank, state.bcastFlags.flag[rank]);
        }
        if (rank < 5) {
            collect(rank, state.push16B5Ptrs.buf[rank]);
            collect(rank, state.push16B5Flags.flag[rank]);
            collect(rank, state.push2S5Ptrs.buf[rank]);
            collect(rank, state.push2S5Flags.flag[rank]);
            collect(rank, state.scatter4to1Flags[rank]);
        }
        if (rank == 4) {
            collect(rank, state.rank4CombineStepFlag);
            collect(rank, state.scatter4to1Buf);
            collect(rank, state.scatter4to1RouteBuf);
        }
    }
    state.push16BPtrs = CustomArPush16BPtrs4{};
    state.push16BFlags = CustomArPush16BFlagPtrs4{};
    state.push16BReady = false;
    state.push2SPtrs = CustomArPush16BPtrs4{};
    state.push2SFlags = CustomArPush2SFlagPtrs4{};
    state.push2SReady = false;
    state.push16B5Ptrs = CustomArPush16BPtrs5{};
    state.push16B5Flags = CustomArPush16BFlagPtrs5{};
    state.push16B5Ready = false;
    state.push2S5Ptrs = CustomArPush16BPtrs5{};
    state.push2S5Flags = CustomArPush2SFlagPtrs5{};
    state.push2S5Ready = false;
    state.combinePushPtrs = CustomArPush16BPtrs4{};
    state.combinePushFlags = CustomArCombineFlagPtrs4{};
    state.rank4CombineStepFlag = nullptr;
    state.combinePushFrameBytes = kCustomArCombinePushFrameBytes;
    state.combinePushReady = false;
    state.scatter4to1Buf = nullptr;
    state.scatter4to1RouteBuf = nullptr;
    for (int r = 0; r < 5; ++r) state.scatter4to1Flags[r] = nullptr;
    state.scatter4to1Ready = false;
    state.hcPushPtrs = CustomArPush16BPtrs4{};
    state.hcPushFlags = CustomArPush16BFlagPtrs4{};
    state.hcPushReady = false;
    state.pairPushPtrs = CustomArPush16BPtrs4{};
    state.pairPushFlags = CustomArPush16BFlagPtrs4{};
    state.pairPushReady = false;
    state.bcastPtrs = CustomArPush16BPtrs4{};
    state.bcastFlags = CustomArBcastFlagPtrs4{};
    state.bcastReady = false;
    for (const auto &registration : state.registrations) {
        for (int rank = 0; rank < (int)registration.second.size(); ++rank) {
            collect(rank, registration.second[rank]);
        }
    }
    state.allSignals = CustomArRankSignals{};
    state.allScratch = CustomArRankScratch{};
    state.expertBoxes = CustomArRankScratch{};
    state.allPushWorkspaces = CustomArPushWorkspaces{};
    for (void *&scratch : state.inplaceScratch) {
        scratch = nullptr;
    }
    state.pushBlocks = 0;
    state.pushAvailable = false;
    state.pushUsePdl = false;
    state.lastRegistration = nullptr;
    state.registrations.clear();
    return allocations;
}

void DrainAndReleaseCustomArAllocations(
        const std::vector<int> &devices,
        const std::vector<CustomArAllocation> &allocations) {
    int originalDevice = FastllmCudaGetDevice();
    for (int device : devices) {
        FastllmCudaSetDevice(device);
        FastllmCudaSyncDevice(device);
    }
    for (const CustomArAllocation &allocation : allocations) {
        if (allocation.swaOutput) {
            allocation.swaOutput->ReleaseAfterDrain();
            continue;
        }
        if (allocation.taggedPeer) {
            allocation.taggedPeer->ReleaseAfterDrain();
            continue;
        }
        if (allocation.device < 0 || allocation.pointer == nullptr) {
            continue;
        }
        FastllmCudaSetDevice(allocation.device);
        FastllmCudaFree(allocation.pointer);
    }
    if (originalDevice >= 0) {
        FastllmCudaSetDevice(originalDevice);
    }
}

constexpr size_t CustomArMaxBytes() {
    // Allow large Layer-0 dense MLP reductions (up to B=512 DP8 -> 32 MiB) in one shot.
    return 32ULL * 1024ULL * 1024ULL;
}

size_t CustomArEffectiveMaxBytes() {
    static const size_t limit = []() {
        const char *env = std::getenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE_MAX_BYTES");
        if (env != nullptr && env[0] != '\0') {
            char *end = nullptr;
            unsigned long long parsed = std::strtoull(env, &end, 10);
            if (end != env && parsed > 0) {
                return std::min<size_t>((size_t)parsed, CustomArMaxBytes());
            }
        }
        return CustomArMaxBytes();
    }();
    return limit;
}

bool CustomArUseTwoStage(size_t ranks, size_t bytes) {
    const size_t threshold = ranks <= 4 ? 512ULL * 1024ULL :
        (ranks >= 8 ? 48ULL * 1024ULL : 256ULL * 1024ULL);
    return ranks > 2 && bytes >= threshold;
}

bool CustomArUsePushAdd(const CustomArState &state, size_t bytes) {
    return state.devices.size() == 2 && state.pushAvailable &&
           bytes <= kCustomArPushMaxBytes;
}

uint32_t CustomArPathFor(size_t ranks, size_t bytes, int dataType) {
    // TP>=4 changes algorithm at this boundary. TP=2 remains one-stage, but
    // separating its bandwidth-oriented messages prevents a decode win from
    // automatically opting large prefill tensors into the same policy.
    bool large = ranks == 2
        ? bytes >= kCustomArAutoTp2LargeBoundary
        : CustomArUseTwoStage(ranks, bytes);
    uint32_t fp16Path = large
        ? kCustomArFp16LargePath : kCustomArFp16SmallPath;
    if (dataType == fastllm::DataType::BFLOAT16) {
        return fp16Path << 2;
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        return fp16Path << 4;
    }
    return fp16Path;
}

bool CustomArPathEnabled(const CustomArState &state, size_t bytes,
                         int dataType) {
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    uint32_t enabled = state.enabledPaths.load(std::memory_order_acquire);
    return (enabled & CustomArPathFor(
        state.devices.size(), bytes, dataType)) != 0;
}

class CustomArCallLease {
public:
    CustomArCallLease() = default;
    CustomArCallLease(const CustomArCallLease &) = delete;
    CustomArCallLease &operator=(const CustomArCallLease &) = delete;

    ~CustomArCallLease() {
        Release();
    }

    bool Acquire(CustomArState &target, size_t bytes, int dataType,
                 int deviceId, bool requireEnabledPath, int &rank) {
        std::lock_guard<std::mutex> lock(target.mutex);
        if (target.resetting || !target.initialized ||
            target.ncclGeneration != FastllmGetNcclGeneration() ||
            (requireEnabledPath &&
             !CustomArPathEnabled(target, bytes, dataType))) {
            return false;
        }
        auto rankIt = target.rankByDevice.find(deviceId);
        if (rankIt == target.rankByDevice.end()) {
            return false;
        }
        target.activeCalls++;
        state = &target;
        rank = rankIt->second;
        FastllmCudaGraphRecordCollective();
        return true;
    }

private:
    void Release() {
        if (state == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        state->activeCalls--;
        state->condition.notify_all();
        state = nullptr;
    }

    CustomArState *state = nullptr;
};

bool CustomArBuffersDisjoint(const void *a, size_t bytesA, const void *b, size_t bytesB) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x >= bytesA : x - y >= bytesB;
}

size_t CustomArTypeBytes(int dataType) {
    if (dataType == fastllm::DataType::FLOAT16 ||
        dataType == fastllm::DataType::BFLOAT16) {
        return 2;
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        return 4;
    }
    return 0;
}

bool BuildCustomArRegistration(CustomArState &state,
                               const std::vector<void *> &inputs,
                               std::vector<CustomArRankData *> &rankData) {
    CustomArRankData hostData{};
    for (int rank = 0; rank < (int)inputs.size(); ++rank) {
        hostData.ptrs[rank] = inputs[rank];
    }
    int originalDevice = FastllmCudaGetDevice();
    rankData.assign(inputs.size(), nullptr);
    bool ok = true;
    for (int rank = 0; rank < (int)inputs.size(); ++rank) {
        FastllmCudaSetDevice(state.devices[rank]);
        // Registration runs on the last arriving worker, including for its
        // peers' devices. Their pools may contain temporaries returned while
        // writes are still queued on another per-thread stream. Drain those
        // writers before reusing storage for this persistent pointer table.
        // This is only the cold registration path; cached tuples and graph
        // replay do not synchronize here.
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        rankData[rank] = reinterpret_cast<CustomArRankData *>(
            FastllmCudaMalloc(sizeof(CustomArRankData)));
        if (rankData[rank] == nullptr) {
            ok = false;
            break;
        }
        cudaError_t copyState = cudaMemcpy(rankData[rank], &hostData,
                                           sizeof(hostData),
                                           cudaMemcpyHostToDevice);
        // The last arriving worker publishes metadata for every GPU on its
        // own per-thread streams. A pageable H2D cudaMemcpy may return before
        // the device copy completes; the other workers consume these tables
        // on different streams as soon as the host rendezvous is released.
        // Finish each cold registration before publishing the pointer tuple.
        if (copyState == cudaSuccess) {
            copyState = cudaStreamSynchronize(cudaStreamPerThread);
        }
        if (copyState != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
    }
    FastllmCudaSetDevice(originalDevice);
    if (!ok) {
        std::vector<CustomArAllocation> allocations;
        for (int rank = 0; rank < (int)rankData.size(); ++rank) {
            if (rankData[rank] != nullptr) {
                allocations.push_back({state.devices[rank], rankData[rank]});
            }
        }
        DrainAndReleaseCustomArAllocations(state.devices, allocations);
        rankData.assign(inputs.size(), nullptr);
    }
    return ok;
}

bool FindOrRegisterCustomArPointers(CustomArState &state, int rank,
                                    void *input, int count, int dataType,
                                    bool localEligible,
                                    CustomArPointers &rankData,
                                    int hostSpinMicroseconds = 0) {
    // Registration is itself collective.  A local-pointer-only lookup is
    // unsafe because allocators can reuse an address on some ranks but not on
    // others; hit ranks would launch while miss ranks wait for registration.
    // Rendezvous on the full pointer tuple every time.  CUDA Graph replay does
    // not execute this host path, so steady-state decode pays no host barrier.
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t captureState = cudaStreamIsCapturing(cudaStreamPerThread,
                                                     &captureStatus);
    bool captureQueryOk = captureState == cudaSuccess;
    bool capturing = captureQueryOk &&
                     captureStatus != cudaStreamCaptureStatusNone;
    if (!captureQueryOk) {
        cudaGetLastError();
    }

    std::unique_lock<std::mutex> lock(state.mutex);
    uint64_t waitGeneration = state.generation;
    if (state.arrived == 0) {
        state.pendingTransientInputs = false;
        state.pendingCount = count;
        state.pendingType = dataType;
        state.pendingMismatch = false;
        state.pendingInputs.assign(state.devices.size(), nullptr);
        state.pendingCapturing.assign(state.devices.size(), 0);
        state.pendingAligned.assign(state.devices.size(), 0);
    } else if (state.pendingCount != count || state.pendingType != dataType) {
        state.pendingMismatch = true;
    }
    if (rank < 0 || rank >= (int)state.pendingInputs.size() ||
        state.pendingInputs[rank] != nullptr) {
        state.pendingMismatch = true;
    } else {
        state.pendingInputs[rank] = input;
        state.pendingCapturing[rank] = capturing ? 1 : 0;
        state.pendingAligned[rank] = localEligible ? 1 : 0;
        state.pendingSequences[rank] = state.rankCallSequence[rank]++;
    }
    state.pendingMismatch = state.pendingMismatch || !captureQueryOk;
    state.pendingTransientInputs |= customArTransientInputs;
    state.arrived++;

    if (state.arrived == (int)state.devices.size()) {
        const auto &inputs = state.pendingInputs;
        bool inputsValid = !state.pendingMismatch;
        for (void *ptr : inputs) {
            inputsValid = inputsValid && ptr != nullptr;
        }
        // Fold in every rank's local pointer-eligibility (non-null and 16-byte
        // aligned).  A rank with an unusable local view must not have bailed
        // out before arriving here: had it done so its peers would spin in this
        // rendezvous, or in the device barrier, forever.  One bad rank now
        // drops all ranks to NCCL together.
        for (char eligible : state.pendingAligned) {
            inputsValid = inputsValid && eligible != 0;
        }
        // A desynchronised call stream shifts the arrival-order pairing by
        // one; refuse the round so it falls back to NCCL instead of
        // reducing the wrong peer tensor (or reading a freed buffer).
        for (int other = 1; other < (int)state.devices.size() && inputsValid;
             ++other) {
            if (state.pendingSequences[other] != state.pendingSequences[0]) {
                inputsValid = false;
                state.pendingMismatch = true;
                if (rank == 0 && !state.sequenceDesyncLogged) {
                    state.sequenceDesyncLogged = true;
                    std::fprintf(stderr,
                                 "[Fastllm] custom all-reduce call "
                                 "sequences desynchronized across ranks; "
                                 "falling back to NCCL.\n");
                    std::fflush(stderr);
                }
            }
        }
        state.lastRegistration = nullptr;
        state.lastRegistrationMissDuringCapture = false;
        state.lastRegistrationOk = inputsValid;
        if (state.pendingTransientInputs) {
            std::copy(inputs.begin(), inputs.end(), state.lastInputs.ptrs);
        } else if (inputsValid) {
            std::vector<uintptr_t> key;
            key.reserve(inputs.size());
            for (void *ptr : inputs) {
                key.push_back(reinterpret_cast<uintptr_t>(ptr));
            }
            auto existing = state.registrations.find(key);
            if (existing != state.registrations.end()) {
                state.lastRegistration = &existing->second;
            } else if (std::any_of(state.pendingCapturing.begin(), state.pendingCapturing.end(),
                                   [](char value) { return value != 0; })) {
                state.lastRegistrationMissDuringCapture = true;
            } else {
                const auto registrationInputs = inputs;
                std::vector<CustomArRankData *> tables;
                lock.unlock();
                const bool ok = BuildCustomArRegistration(state, registrationInputs, tables);
                lock.lock();
                if (ok) {
                    auto entry = state.registrations.emplace(std::move(key), std::move(tables));
                    state.lastRegistration = &entry.first->second;
                }
            }
            state.lastRegistrationOk = state.lastRegistration != nullptr;
        }
        state.arrived = 0;
        state.generation++;
        state.condition.notify_all();
    } else {
        // Dedicated decode submitters can meet without a scheduler wake-up.
        // Keep the full tuple/eligibility rendezvous and its sleeping fallback;
        // only the generation is read without holding the registration mutex.
        if (hostSpinMicroseconds > 0 && !capturing) {
            const auto deadline = std::chrono::steady_clock::now() +
                std::chrono::microseconds(hostSpinMicroseconds);
            lock.unlock();
            unsigned spins = 0;
            while (state.generation.load(std::memory_order_acquire) == waitGeneration) {
                if ((++spins & 63U) == 0) {
                    if (std::chrono::steady_clock::now() >= deadline) break;
                    std::this_thread::yield();
                }
            }
            lock.lock();
        }
        state.condition.wait(lock, [&state, waitGeneration]() {
            return state.generation != waitGeneration;
        });
    }

    if (!state.lastRegistrationOk) {
        if (state.lastRegistrationMissDuringCapture) {
            // Registration allocates device metadata and copies the peer
            // pointer tuple, so it cannot be built while a stream is being
            // captured.  No custom kernel has launched yet, and the
            // rendezvous above makes this miss collective across all ranks.
            // Let the caller capture its NCCL/non-fused fallback instead of
            // poisoning an otherwise valid graph.
            if (rank == 0 && !state.captureFallbackLogged) {
                state.captureFallbackLogged = true;
                std::fprintf(stderr,
                             "[Fastllm] custom all-reduce is falling back "
                             "inside CUDA Graph for pointer tuples first "
                             "seen during capture.\n");
                std::fflush(stderr);
            }
        }
        return false;
    }
    if (!state.lastRegistration) {
        rankData.registered = nullptr;
        rankData.inputs = state.lastInputs;
        return true;
    }
    const auto &tables = *state.lastRegistration;
    if (rank < 0 || rank >= (int)tables.size() || tables[rank] == nullptr) {
        return false;
    }
    rankData.registered = tables[rank];
    return true;
}

template <typename T>
bool LaunchCustomAr(CustomArState &state, CustomArPointers rankData,
                    T *output, int rank, int count, bool writeAfterBarrier, int threads) {
    constexpr int packedWidth = CustomArPacked<T>::size;
    int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    // In the two-stage algorithm every rank reduces only its 1/RANKS shard
    // and then gathers equally sized peer shards.  Size the grid for that
    // largest shard; using the full tensor count creates RANKS-1 idle blocks
    // for DSpark's 7/8-row hidden states and multiplies barrier traffic.
    const int ranks = (int)state.devices.size();
    int workPackedCount = useTwoStage
        ? packedCount / ranks + packedCount % ranks
        : packedCount;
    int blocks = std::max(1, std::min(kCustomArMaxBlocks,
                          (workPackedCount + threads - 1) /
                              threads));
#define CUSTOM_AR_RANK_CASE(RANKS)                                           \
    case RANKS:                                                              \
        if (useTwoStage) {                                                   \
            FastllmCustomAllReduceTwoStageKernel<T, RANKS>                   \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    rankData, state.allSignals,                              \
                    state.allSignals.signals[rank], state.allScratch,        \
                    output, rank, packedCount);                              \
        } else {                                                             \
            FastllmCustomAllReduceKernel<T, RANKS>                           \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    rankData, state.allSignals,                              \
                    state.allSignals.signals[rank], output, rank,            \
                    packedCount, writeAfterBarrier);                         \
        }                                                                    \
        break
    switch (state.devices.size()) {
        CUSTOM_AR_RANK_CASE(2);
        CUSTOM_AR_RANK_CASE(4);
        CUSTOM_AR_RANK_CASE(6);
        CUSTOM_AR_RANK_CASE(8);
        default:
            return false;
    }
#undef CUSTOM_AR_RANK_CASE
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr,
                     "[Fastllm] custom all-reduce launch failed on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

template <typename T>
bool LaunchCustomArAdd(CustomArState &state, CustomArPointers rankData,
                       const T *input, const T *residual, T *output,
                       int rank, int count) {
    if (state.devices.size() != 2) {
        return false;
    }
    constexpr int packedWidth = CustomArPacked<T>::size;
    int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    if (CustomArUsePushAdd(state, bytes)) {
        // Match the compact pull kernel's occupancy for decode-sized
        // messages. Launching one CTA per SM left most CTAs empty at B8 and
        // displaced adjacent CUDA Graph work without improving PCIe traffic.
        int threads = kCustomArThreads;
        while (threads < 1024 &&
               (packedCount + threads - 1) / threads > state.pushBlocks) {
            threads *= 2;
        }
        const int blocks = std::max(
            1, std::min(state.pushBlocks,
                        (packedCount + threads - 1) / threads));
        cudaError_t launchState = cudaSuccess;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (state.pushUsePdl) {
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(blocks);
            config.blockDim = dim3(threads);
            config.dynamicSmemBytes = 0;
            config.stream = cudaStreamPerThread;
            cudaLaunchAttribute attribute{};
            attribute.id =
                cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute.val.programmaticStreamSerializationAllowed = 1;
            config.attrs = &attribute;
            config.numAttrs = 1;
            if (rank == 0) {
                launchState = cudaLaunchKernelEx(
                    &config,
                    FastllmCustomAllReducePushAddKernel<T, true, 0>,
                    input, state.allPushWorkspaces.workspaces[0],
                    state.allPushWorkspaces.workspaces[1],
                    state.allSignals.signals[0], residual, output,
                    packedCount, kCustomArPushMaxBytes);
            } else {
                launchState = cudaLaunchKernelEx(
                    &config,
                    FastllmCustomAllReducePushAddKernel<T, true, 1>,
                    input, state.allPushWorkspaces.workspaces[1],
                    state.allPushWorkspaces.workspaces[0],
                    state.allSignals.signals[1], residual, output,
                    packedCount, kCustomArPushMaxBytes);
            }
        } else
#endif
        {
            if (rank == 0) {
                FastllmCustomAllReducePushAddKernel<T, false, 0>
                    <<<blocks, threads, 0, cudaStreamPerThread>>>(
                        input, state.allPushWorkspaces.workspaces[0],
                        state.allPushWorkspaces.workspaces[1],
                        state.allSignals.signals[0], residual, output,
                        packedCount, kCustomArPushMaxBytes);
            } else {
                FastllmCustomAllReducePushAddKernel<T, false, 1>
                    <<<blocks, threads, 0, cudaStreamPerThread>>>(
                        input, state.allPushWorkspaces.workspaces[1],
                        state.allPushWorkspaces.workspaces[0],
                        state.allSignals.signals[1], residual, output,
                        packedCount, kCustomArPushMaxBytes);
            }
            launchState = cudaGetLastError();
        }
        if (launchState != cudaSuccess) {
            FastllmCudaSetThreadError();
            std::fprintf(stderr,
                         "[Fastllm] fused push all-reduce-add launch failed "
                         "on GPU %d: %s.\n",
                         state.devices[rank],
                         cudaGetErrorString(launchState));
            std::fflush(stderr);
            return false;
        }
        return true;
    }

    int blocks = std::max(1, std::min(kCustomArMaxBlocks,
                          (packedCount + kCustomArThreads - 1) /
                              kCustomArThreads));
    FastllmCustomAllReduceAddKernel<T>
        <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(
            rankData, state.allSignals, state.allSignals.signals[rank],
            residual, output, rank, packedCount);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr,
                     "[Fastllm] fused custom all-reduce-add launch failed "
                     "on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

template <typename T>
bool LaunchCustomArPairAdd(CustomArState &state,
                           CustomArPointers firstRankData,
                           CustomArPointers secondRankData,
                           T *output, int rank, int count) {
    constexpr int packedWidth = CustomArPacked<T>::size;
    const int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    const int ranks = (int)state.devices.size();
    const int workPackedCount = useTwoStage
        ? packedCount / ranks + packedCount % ranks
        : packedCount;
    const int blocks = std::max(
        1, std::min(kCustomArMaxBlocks,
                    (workPackedCount + kCustomArThreads - 1) /
                        kCustomArThreads));
#define CUSTOM_AR_PAIR_RANK_CASE(RANKS)                              \
    case RANKS:                                                      \
        if (useTwoStage) {                                           \
            FastllmCustomAllReducePairAddTwoStageKernel<T, RANKS>    \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(\
                    firstRankData, secondRankData, state.allSignals, \
                    state.allSignals.signals[rank], state.allScratch,\
                    output, rank, packedCount);                      \
        } else {                                                     \
            FastllmCustomAllReducePairAddKernel<T, RANKS>            \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(\
                    firstRankData, secondRankData, state.allSignals, \
                    state.allSignals.signals[rank], state.allScratch,\
                    output, rank, packedCount);                      \
        }                                                            \
        break
    switch (state.devices.size()) {
        CUSTOM_AR_PAIR_RANK_CASE(2);
        CUSTOM_AR_PAIR_RANK_CASE(4);
        CUSTOM_AR_PAIR_RANK_CASE(6);
        CUSTOM_AR_PAIR_RANK_CASE(8);
        default:
            return false;
    }
#undef CUSTOM_AR_PAIR_RANK_CASE
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr,
                     "[Fastllm] paired custom all-reduce-add launch failed "
                     "on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

// Registration/eligibility is complete before this function enqueues work.
// Keep one-row and batched reductions on the same rank-ordered arithmetic.
bool LaunchRegisteredCustomAr(CustomArState &state, CustomArPointers rankData,
                              void *data, void *dest, int count, int dataType,
                              int deviceId, int rank, int rowElements) {
    const size_t bytes = (size_t)count * CustomArTypeBytes(dataType);
    const size_t policyBytes = rowElements
        ? (size_t)rowElements * CustomArTypeBytes(dataType) : bytes;
    if (dataType == fastllm::DataType::FLOAT16 && state.taggedPeer &&
        state.taggedPeer->TryLaunchVoltaHalf(data, dest, count, rank)) {
        if (cudaGetLastError() == cudaSuccess) return true;
        FastllmCudaSetThreadError();
        return false;
    }
    if ((dataType == fastllm::DataType::BFLOAT16 || dataType == fastllm::DataType::FLOAT32) &&
        state.taggedPeer && state.taggedPeer->CanUse(count, dataType == fastllm::DataType::FLOAT32)) {
        const bool launched = state.taggedPeer->Launch(
            data, dest, count, rank, dataType == fastllm::DataType::FLOAT32);
        if (cudaGetLastError() != cudaSuccess) {
            FastllmCudaSetThreadError();
            return false;
        }
        return launched;
    }
    if (state.push16BReady && state.devices.size() == 4 &&
        dataType == fastllm::DataType::FLOAT16 &&
        count > 0 && count <= 327680 && (count % 8) == 0) {
        static const bool allowPush16B = []() {
            const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
            return !(e && e[0] == '1');
        }();
        if (allowPush16B) {
            const int packedCount = count / 8;
            static const size_t push2SMinBytes = []() -> size_t {
                const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
                if (dis && dis[0] == '0') return SIZE_MAX;
                const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
                if (e && e[0] != '\0') {
                    long long v = std::atoll(e);
                    if (v >= 0) return size_t(v);
                }
                return 65536ULL;
            }();
            const bool use2S = state.push2SReady && (packedCount & 3) == 0 && size_t(count) * 2 >= push2SMinBytes;
            if (use2S || count <= 163840) {
                if (use2S) {
                    FastllmCustomPush16B2StageFp16Kernel4<false><<<dim3(kPush2SBlocks, 3), 256, 0, cudaStreamPerThread>>>(
                        reinterpret_cast<const half *>(data),
                        reinterpret_cast<half *>(dest),
                        state.push2SPtrs.buf[rank],
                        state.push2SFlags,
                        state.push2SFlags.flag[rank],
                        packedCount >> 2, rank, state.push2SPtrs);
                } else {
                    const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
                    FastllmCustomPush16BFp16Kernel4<<<pushGrid, 256, 0, cudaStreamPerThread>>>(
                        reinterpret_cast<const half *>(data),
                        reinterpret_cast<half *>(dest),
                        state.push16BPtrs.buf[rank],
                        state.push16BFlags,
                        state.push16BFlags.flag[rank],
                        packedCount, rank, state.push16BPtrs);
                }
                if (cudaGetLastError() != cudaSuccess) {
                    FastllmCudaSetThreadError();
                    return false;
                }
                return true;
            }
        }
    }
    if (state.devices.size() == 5) {
        if ((state.push16B5Ready || state.push2S5Ready) &&
            dataType == fastllm::DataType::FLOAT16 &&
            count > 0 && count <= 327680 && (count % 8) == 0) {
            static const bool allowPush16B = []() {
                const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
                return !(e && e[0] == '1');
            }();
            if (allowPush16B) {
                const int packedCount = count / 8;
                static const size_t push2SMinBytes = []() -> size_t {
                    const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
                    if (dis && dis[0] == '0') return SIZE_MAX;
                    const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
                    if (e && e[0] != '\0') {
                        long long v = std::atoll(e);
                        if (v >= 0) return size_t(v);
                    }
                    return 65536ULL;
                }();
                const bool use2S5 = state.push2S5Ready && (packedCount % 5) == 0 && size_t(count) * 2 >= push2SMinBytes;
                if (use2S5 || (state.push16B5Ready && count <= 32768)) {
                    if (use2S5) {
                        FastllmCustomPush16B2StageFp16Kernel5<false><<<dim3(kPush2S5Blocks, 4), 256, 0, cudaStreamPerThread>>>(
                            reinterpret_cast<const half *>(data),
                            reinterpret_cast<half *>(dest),
                            state.push2S5Ptrs.buf[rank],
                            state.push2S5Flags,
                            state.push2S5Flags.flag[rank],
                            packedCount / 5, rank, state.push2S5Ptrs);
                    } else {
                        const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
                        FastllmCustomPush16BFp16Kernel5<false><<<pushGrid, 256, 0, cudaStreamPerThread>>>(
                            reinterpret_cast<const half *>(data),
                            reinterpret_cast<half *>(dest),
                            state.push16B5Ptrs.buf[rank],
                            state.push16B5Flags,
                            state.push16B5Flags.flag[rank],
                            packedCount, rank, state.push16B5Ptrs);
                    }
                    if (cudaGetLastError() != cudaSuccess) {
                        FastllmCudaSetThreadError();
                        return false;
                    }
                    return true;
                }
            }
        }
        return false;
    }
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    // A small block of decode rows gives each rank only a few KiB of the
    // reduce-scatter shard. More, smaller CTAs overlap peer-read latency while
    // retaining every start/publish barrier and the rank-ordered FP32 sum.
    // Row-wise collectives keep their existing compact geometry.
    const bool compactRows = rowElements > 0 && count > rowElements &&
        count / rowElements <= 8 && policyBytes <= kCustomArAutoSmallBytes;
    // A two-stage shard of at most 32 KiB otherwise occupies only one or
    // two 512-thread CTAs. Smaller CTAs overlap peer traffic on more SMs.
    const bool smallShard = state.devices.size() == 8 && bytes <= 256 * 1024;
    const int threads = !useTwoStage ? kCustomArThreads : compactRows ? 64 :
        smallShard ? 128 : kCustomArThreads;
    const bool fusedCopyBack =
        data == dest && !useTwoStage &&
        bytes <= (size_t)kCustomArMaxBlocks * kCustomArThreads * 16 &&
        CustomArFusedCopyBackEnabledByEnv();
    // Two-stage reduction is already safe in-place.  Decode-sized one-stage
    // reductions keep their result in registers until every peer has consumed
    // the inputs; larger messages retain the established scratch copy-back.
    void *kernelDest = data == dest && !useTwoStage && !fusedCopyBack
        ? state.inplaceScratch[rank] : dest;
    bool launched = false;
    if (dataType == fastllm::DataType::FLOAT16) {
        launched = LaunchCustomAr(state, rankData,
                                  reinterpret_cast<half *>(kernelDest),
                                  rank, count, fusedCopyBack, threads);
    } else if (dataType == fastllm::DataType::BFLOAT16) {
        launched = LaunchCustomAr(
            state, rankData, reinterpret_cast<__nv_bfloat16 *>(kernelDest),
            rank, count, fusedCopyBack, threads);
    } else if (dataType == fastllm::DataType::FLOAT32) {
        launched = LaunchCustomAr(state, rankData,
                                  reinterpret_cast<float *>(kernelDest),
                                  rank, count, fusedCopyBack, threads);
    }
    if (!launched) {
        return false;
    }
    if (kernelDest != dest) {
        cudaError_t copyState = cudaMemcpyAsync(
            dest, kernelDest, bytes, cudaMemcpyDeviceToDevice,
            cudaStreamPerThread);
        if (copyState != cudaSuccess) {
            FastllmCudaSetThreadError();
            std::fprintf(stderr,
                         "[Fastllm] custom all-reduce copy-back failed on "
                         "GPU %d: %s.\n",
                         deviceId, cudaGetErrorString(copyState));
            std::fflush(stderr);
            return false;
        }
    }
    return true;
}

bool RunCustomArCandidate(void *data, void *dest, int count,
                          int dataType, int deviceId,
                          bool requireEnabledPath = false, int rowElements = 0,
                          int hostSpinMicroseconds = 0) {
    if (count <= 0 || rowElements < 0 || (rowElements && count % rowElements)) {
        return false;
    }
    // The kernels access data/dest as 16-byte aligned packets; a misaligned or
    // null view would fault on the device (cudaErrorMisalignedAddress, Xid
    // 13).  Whether *this* rank's pointers are usable is local information and
    // must not be decided here: a rank that returned early would leave its
    // peers waiting in the rendezvous (or in the device barrier) forever.
    // Record the flag and let the collective rendezvous below drop every rank
    // to NCCL together.
    const bool localEligible = data != nullptr && dest != nullptr &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArEffectiveMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    // Both custom kernels sum ranks 0..N-1 in FP32 and round once.
    // Keep that arithmetic when a verification block crosses the automatic
    // message-size threshold; otherwise switching to NCCL changes logits.
    const size_t policyBytes = rowElements ? (size_t)rowElements * typeBytes : bytes;
    if (policyBytes % 16 != 0) return false;
    if (!lease.Acquire(state, policyBytes, dataType, deviceId,
                       requireEnabledPath, rank)) {
        return false;
    }

    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count,
                                        dataType, localEligible, rankData, hostSpinMicroseconds)) {
        return false;
    }
    return LaunchRegisteredCustomAr(state, rankData, data, dest, count,
                                    dataType, deviceId, rank, rowElements);
}

bool RunCustomArPairAddCandidate(void *first, void *second, void *dest,
                                 int count, int dataType, int deviceId,
                                 bool requireEnabledPath = false) {
    if (count <= 0) {
        return false;
    }
    // The kernel reads first/second and writes dest as 16-byte aligned
    // packets; a misaligned or null view would fault on the device
    // (cudaErrorMisalignedAddress, Xid 13).  This is local information, so it
    // goes into the collective rendezvous rather than an early return (see
    // RunCustomArCandidate).
    const bool localEligible = first != nullptr && second != nullptr &&
        dest != nullptr &&
        (((uintptr_t)first | (uintptr_t)second | (uintptr_t)dest) & 15u) == 0;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArEffectiveMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    if (!lease.Acquire(state, bytes, dataType, deviceId,
                       requireEnabledPath, rank)) {
        return false;
    }

    CustomArPointers firstRankData{};
    CustomArPointers secondRankData{};
    if (!FindOrRegisterCustomArPointers(
            state, rank, first, count, dataType, localEligible,
            firstRankData) ||
        !FindOrRegisterCustomArPointers(
            state, rank, second, count, dataType, localEligible,
            secondRankData)) {
        return false;
    }
    if (dataType == fastllm::DataType::FLOAT16) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<half *>(dest), rank, count);
    }
    if (dataType == fastllm::DataType::BFLOAT16) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<__nv_bfloat16 *>(dest), rank, count);
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<float *>(dest), rank, count);
    }
    return false;
}

bool RunCustomArAddCandidate(void *data, void *dest, int count,
                             int dataType, int deviceId,
                             bool requireEnabledPath = false) {
    if (count <= 0) {
        return false;
    }
    // The kernel reads data/dest as 16-byte aligned packets; a misaligned or
    // null view would fault on the device (cudaErrorMisalignedAddress, Xid
    // 13).  This is local information, so it goes into the collective
    // rendezvous rather than an early return (see RunCustomArCandidate).
    const bool localEligible = data != nullptr && dest != nullptr &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArEffectiveMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    if (!lease.Acquire(state, bytes, dataType, deviceId,
                       requireEnabledPath, rank) ||
        state.devices.size() != 2) {
        return false;
    }

    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count,
                                        dataType, localEligible, rankData)) {
        return false;
    }
    if (dataType == fastllm::DataType::FLOAT16) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const half *>(data),
            reinterpret_cast<const half *>(dest),
            reinterpret_cast<half *>(dest), rank, count);
    }
    if (dataType == fastllm::DataType::BFLOAT16) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const __nv_bfloat16 *>(data),
            reinterpret_cast<const __nv_bfloat16 *>(dest),
            reinterpret_cast<__nv_bfloat16 *>(dest), rank, count);
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const float *>(data),
            reinterpret_cast<const float *>(dest),
            reinterpret_cast<float *>(dest), rank, count);
    }
    return false;
}

class CustomArThreadBarrier {
public:
    explicit CustomArThreadBarrier(int participants)
        : participants(participants) {
    }

    bool Wait(bool localOk = true) {
        std::unique_lock<std::mutex> lock(mutex);
        int waitGeneration = generation;
        roundOk = roundOk && localOk;
        arrived++;
        if (arrived == participants) {
            lastResult = roundOk;
            roundOk = true;
            arrived = 0;
            generation++;
            condition.notify_all();
            return lastResult;
        }
        condition.wait(lock, [&]() { return generation != waitGeneration; });
        return lastResult;
    }

private:
    int participants;
    int arrived = 0;
    int generation = 0;
    bool roundOk = true;
    bool lastResult = true;
    std::mutex mutex;
    std::condition_variable condition;
};

using CustomArRankOperation = std::function<bool(int)>;

bool RunCustomArRankOperation(const std::vector<int> &devices,
                              int iterations,
                              const CustomArRankOperation &operation,
                              float &averageUs) {
    if (devices.empty() || iterations <= 0) {
        return false;
    }
    CustomArThreadBarrier barrier((int)devices.size());
    std::vector<char> rankOk(devices.size(), 0);
    std::vector<float> rankMilliseconds(devices.size(), 0.0f);
    std::vector<std::thread> workers;
    workers.reserve(devices.size());
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        workers.emplace_back([&, rank]() {
            cudaEvent_t begin = nullptr;
            cudaEvent_t end = nullptr;
            bool setupOk = cudaSetDevice(devices[rank]) == cudaSuccess;
            setupOk = setupOk &&
                cudaEventCreateWithFlags(&begin, cudaEventDefault) == cudaSuccess;
            setupOk = setupOk &&
                cudaEventCreateWithFlags(&end, cudaEventDefault) == cudaSuccess;
            bool run = barrier.Wait(setupOk);
            bool localOk = setupOk && run;
            if (run) {
                FastllmCudaClearThreadError();
                if (cudaEventRecord(begin, cudaStreamPerThread) != cudaSuccess) {
                    localOk = false;
                }
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    bool iterationOk = operation(rank);
                    localOk = localOk && iterationOk;
                }
                if (cudaEventRecord(end, cudaStreamPerThread) != cudaSuccess ||
                    cudaEventSynchronize(end) != cudaSuccess) {
                    localOk = false;
                }
                if (localOk &&
                    cudaEventElapsedTime(&rankMilliseconds[rank], begin, end) !=
                        cudaSuccess) {
                    localOk = false;
                }
                localOk = localOk && !FastllmCudaGetThreadError();
            }
            if (begin != nullptr) {
                cudaEventDestroy(begin);
            }
            if (end != nullptr) {
                cudaEventDestroy(end);
            }
            if (!localOk) {
                cudaGetLastError();
            }
            rankOk[rank] = localOk ? 1 : 0;
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    bool ok = std::all_of(rankOk.begin(), rankOk.end(),
                          [](char value) { return value != 0; });
    if (!ok) {
        return false;
    }
    float slowestMilliseconds = *std::max_element(
        rankMilliseconds.begin(), rankMilliseconds.end());
    averageUs = slowestMilliseconds * 1000.0f / (float)iterations;
    return std::isfinite(averageUs) && averageUs > 0.0f;
}

bool CaptureCustomArRankGraphs(const std::vector<int> &devices,
                               const CustomArRankOperation &operation,
                               std::vector<cudaGraphExec_t> &execs) {
    execs.assign(devices.size(), nullptr);
    CustomArThreadBarrier barrier((int)devices.size());
    std::vector<char> rankOk(devices.size(), 0);
    std::vector<std::thread> workers;
    workers.reserve(devices.size());
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        workers.emplace_back([&, rank]() {
            bool setupOk = cudaSetDevice(devices[rank]) == cudaSuccess &&
                cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
            if (!barrier.Wait(setupOk)) {
                rankOk[rank] = 0;
                return;
            }

            FastllmCudaClearThreadError();
            cudaGraph_t graph = nullptr;
            bool began = cudaStreamBeginCapture(
                cudaStreamPerThread, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            bool allBegan = barrier.Wait(began);
            if (!allBegan) {
                if (began) {
                    cudaStreamEndCapture(cudaStreamPerThread, &graph);
                    if (graph != nullptr) {
                        cudaGraphDestroy(graph);
                    }
                }
                cudaGetLastError();
                rankOk[rank] = 0;
                return;
            }

            bool operationOk = operation(rank) &&
                !FastllmCudaGetThreadError();
            bool allOperationsOk = barrier.Wait(operationOk);
            cudaError_t endState = cudaStreamEndCapture(
                cudaStreamPerThread, &graph);
            bool localOk = allOperationsOk && endState == cudaSuccess &&
                graph != nullptr;
            if (localOk) {
                localOk = cudaGraphInstantiate(
                    &execs[rank], graph, nullptr, nullptr, 0) == cudaSuccess;
            }
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            if (!localOk) {
                cudaGetLastError();
            }
            rankOk[rank] = localOk ? 1 : 0;
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    return std::all_of(rankOk.begin(), rankOk.end(),
                       [](char value) { return value != 0; });
}

void DestroyCustomArRankGraphs(const std::vector<int> &devices,
                               std::vector<cudaGraphExec_t> &execs) {
    for (int rank = 0; rank < (int)execs.size(); ++rank) {
        if (execs[rank] == nullptr) {
            continue;
        }
        cudaSetDevice(devices[rank]);
        cudaGraphExecDestroy(execs[rank]);
        execs[rank] = nullptr;
    }
}

struct CustomArBenchBuffers {
    std::vector<void *> inputs;
    std::vector<void *> outputs;
};

void FreeCustomArBenchBuffers(const std::vector<int> &devices,
                              CustomArBenchBuffers &buffers) {
    int originalDevice = FastllmCudaGetDevice();
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        FastllmCudaSetDevice(devices[rank]);
        if (rank < (int)buffers.inputs.size() &&
            buffers.inputs[rank] != nullptr) {
            cudaFree(buffers.inputs[rank]);
        }
        if (rank < (int)buffers.outputs.size() &&
            buffers.outputs[rank] != nullptr) {
            cudaFree(buffers.outputs[rank]);
        }
    }
    FastllmCudaSetDevice(originalDevice);
    buffers.inputs.clear();
    buffers.outputs.clear();
}

bool AllocateCustomArBenchBuffers(const std::vector<int> &devices,
                                  size_t bytes,
                                  CustomArBenchBuffers &buffers) {
    buffers.inputs.assign(devices.size(), nullptr);
    buffers.outputs.assign(devices.size(), nullptr);
    int originalDevice = FastllmCudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        FastllmCudaSetDevice(devices[rank]);
        if (cudaMalloc(&buffers.inputs[rank], bytes) != cudaSuccess ||
            cudaMalloc(&buffers.outputs[rank], bytes) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
    }
    FastllmCudaSetDevice(originalDevice);
    if (!ok) {
        FreeCustomArBenchBuffers(devices, buffers);
    }
    return ok;
}

template <typename T>
T CustomArHostFromFloat(float value);

template <>
half CustomArHostFromFloat<half>(float value) {
    return __float2half(value);
}

template <>
__nv_bfloat16 CustomArHostFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
float CustomArHostFromFloat<float>(float value) {
    return value;
}

template <typename T>
float CustomArHostToFloat(T value);

template <>
float CustomArHostToFloat<half>(half value) {
    return __half2float(value);
}

template <>
float CustomArHostToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
float CustomArHostToFloat<float>(float value) {
    return value;
}

template <typename T>
bool CheckCustomArCorrectnessTyped(const CustomArState &state,
                                   CustomArBenchBuffers &buffers,
                                   size_t bytes, int dataType) {
    const int count = (int)(bytes / sizeof(T));
    std::vector<float> expected(count, 0.0f);
    std::vector<T> host(count);
    int originalDevice = FastllmCudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)state.devices.size() && ok; ++rank) {
        for (int index = 0; index < count; ++index) {
            float value = (float)(rank + 1) +
                (float)(index % 17) * 0.03125f;
            host[index] = CustomArHostFromFloat<T>(value);
            expected[index] += CustomArHostToFloat<T>(host[index]);
        }
        FastllmCudaSetDevice(state.devices[rank]);
        // The rank workers consume these buffers on other per-thread streams.
        // Pageable H2D copies and memset may still be running when they return.
        ok = cudaMemcpy(buffers.inputs[rank], host.data(), bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(buffers.outputs[rank], 0, bytes) == cudaSuccess &&
             cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
        }
    }
    FastllmCudaSetDevice(originalDevice);
    if (!ok) {
        return false;
    }

    float ignoredUs = 0.0f;
    ok = RunCustomArRankOperation(
        state.devices, 1,
        [&](int rank) {
            return RunCustomArCandidate(
                buffers.inputs[rank], buffers.outputs[rank], count,
                dataType, state.devices[rank]);
        },
        ignoredUs);
    if (!ok) {
        return false;
    }

    for (int rank = 0; rank < (int)state.devices.size() && ok; ++rank) {
        FastllmCudaSetDevice(state.devices[rank]);
        if (cudaMemcpy(host.data(), buffers.outputs[rank], bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        for (int index = 0; index < count; ++index) {
            float expectedRounded = CustomArHostToFloat<T>(
                CustomArHostFromFloat<T>(expected[index]));
            float actual = CustomArHostToFloat<T>(host[index]);
            if (!std::isfinite(actual) || std::fabs(actual - expectedRounded) > 0.001f) {
                std::fprintf(stderr,
                             "[Fastllm] custom all-reduce self-test "
                             "mismatch on GPU %d at element %d: expected "
                             "%.6f, got %.6f.\n",
                             state.devices[rank], index,
                             expectedRounded, actual);
                ok = false;
                break;
            }
        }
    }
    FastllmCudaSetDevice(originalDevice);
    return ok;
}

bool CheckCustomArCorrectness(const CustomArState &state,
                              CustomArBenchBuffers &buffers,
                              size_t bytes, int dataType) {
    if (dataType == fastllm::DataType::FLOAT16) {
        return CheckCustomArCorrectnessTyped<half>(
            state, buffers, bytes, dataType);
    }
    if (dataType == fastllm::DataType::BFLOAT16) {
        return CheckCustomArCorrectnessTyped<__nv_bfloat16>(
            state, buffers, bytes, dataType);
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        return CheckCustomArCorrectnessTyped<float>(
            state, buffers, bytes, dataType);
    }
    return false;
}

bool ZeroCustomArBenchInputs(const std::vector<int> &devices,
                             CustomArBenchBuffers &buffers,
                             size_t bytes) {
    int originalDevice = FastllmCudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size() && ok; ++rank) {
        FastllmCudaSetDevice(devices[rank]);
        ok = cudaMemset(buffers.inputs[rank], 0, bytes) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
        }
    }
    FastllmCudaSetDevice(originalDevice);
    return ok;
}

float CustomArMedian(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

bool BenchmarkCustomArPath(const CustomArState &state,
                           CustomArBenchBuffers &buffers,
                           size_t bytes, int dataType, bool useCudaGraph,
                           float &customUs, float &ncclUs) {
    size_t typeBytes = CustomArTypeBytes(dataType);
    if (typeBytes == 0 || bytes % typeBytes != 0) {
        return false;
    }
    const int count = (int)(bytes / typeBytes);
    CustomArRankOperation eagerCustom = [&](int rank) {
        return RunCustomArCandidate(
            buffers.inputs[rank], buffers.inputs[rank], count,
            dataType, state.devices[rank]);
    };
    CustomArRankOperation eagerNccl = [&](int rank) {
        FastllmNcclAllReduceNoCustom(
            buffers.inputs[rank], buffers.inputs[rank], count,
            dataType, state.devices[rank]);
        return !FastllmCudaGetThreadError();
    };

    std::vector<cudaGraphExec_t> customGraphs;
    std::vector<cudaGraphExec_t> ncclGraphs;
    CustomArRankOperation measuredCustom = eagerCustom;
    CustomArRankOperation measuredNccl = eagerNccl;
    float ignoredUs = 0.0f;

    // Register the benchmark pointer tuple outside capture so this benchmark
    // measures the custom path instead of the graph-safe NCCL fallback.
    if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(state.devices, 1, eagerCustom, ignoredUs)) {
        return false;
    }

    if (useCudaGraph) {
        if (!CaptureCustomArRankGraphs(
                state.devices, eagerCustom, customGraphs) ||
            !CaptureCustomArRankGraphs(
                state.devices, eagerNccl, ncclGraphs)) {
            DestroyCustomArRankGraphs(state.devices, customGraphs);
            DestroyCustomArRankGraphs(state.devices, ncclGraphs);
            return false;
        }
        measuredCustom = [&](int rank) {
            return cudaGraphLaunch(customGraphs[rank], cudaStreamPerThread) ==
                cudaSuccess;
        };
        measuredNccl = [&](int rank) {
            return cudaGraphLaunch(ncclGraphs[rank], cudaStreamPerThread) ==
                cudaSuccess;
        };
    }

    auto cleanupGraphs = [&]() {
        DestroyCustomArRankGraphs(state.devices, customGraphs);
        DestroyCustomArRankGraphs(state.devices, ncclGraphs);
    };
    constexpr int warmupIterations = 8;
    int iterations = bytes <= kCustomArAutoSmallBytes ? 100 : 20;
    if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(
            state.devices, warmupIterations, measuredCustom, ignoredUs) ||
        !ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(
            state.devices, warmupIterations, measuredNccl, ignoredUs)) {
        cleanupGraphs();
        return false;
    }

    std::vector<float> customSamples;
    std::vector<float> ncclSamples;
    // Alternate order and take five samples so clock ramp and a single busy
    // sample cannot flip the startup policy near the selection margin.
    for (int round = 0; round < 5; ++round) {
        float firstUs = 0.0f;
        float secondUs = 0.0f;
        CustomArRankOperation &first =
            (round & 1) == 0 ? measuredCustom : measuredNccl;
        CustomArRankOperation &second =
            (round & 1) == 0 ? measuredNccl : measuredCustom;
        if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
            !RunCustomArRankOperation(
                state.devices, iterations, first, firstUs) ||
            !ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
            !RunCustomArRankOperation(
                state.devices, iterations, second, secondUs)) {
            cleanupGraphs();
            return false;
        }
        if ((round & 1) == 0) {
            customSamples.push_back(firstUs);
            ncclSamples.push_back(secondUs);
        } else {
            ncclSamples.push_back(firstUs);
            customSamples.push_back(secondUs);
        }
    }
    cleanupGraphs();
    customUs = CustomArMedian(customSamples);
    ncclUs = CustomArMedian(ncclSamples);
    return std::isfinite(customUs) && std::isfinite(ncclUs) &&
        customUs > 0.0f && ncclUs > 0.0f;
}

uint32_t SelectCustomArPaths(CustomArState &state, bool benchmarkPerformance) {
    struct ScopedNcclForceSync {
        bool previous = FastllmCudaGetNcclForceSync();
        ScopedNcclForceSync() {
            FastllmCudaSetNcclForceSync(false);
        }
        ~ScopedNcclForceSync() {
            FastllmCudaSetNcclForceSync(previous);
        }
    } scopedNcclForceSync;

    const bool useCudaGraph = fastllm::GetFastllmEnv().cudaGraph;
    struct PathCase {
        uint32_t bit;
        size_t bytes;
        int dataType;
        const char *typeName;
        const char *sizeName;
    };
    const PathCase paths[] = {
        {kCustomArFp16SmallPath, kCustomArAutoSmallBytes,
         (int)fastllm::DataType::FLOAT16, "FP16", "small"},
        {kCustomArFp16LargePath, kCustomArAutoLargeBytes,
         (int)fastllm::DataType::FLOAT16, "FP16", "large"},
        {kCustomArBf16SmallPath, kCustomArAutoSmallBytes,
         (int)fastllm::DataType::BFLOAT16, "BF16", "small"},
        {kCustomArBf16LargePath, kCustomArAutoLargeBytes,
         (int)fastllm::DataType::BFLOAT16, "BF16", "large"},
        {kCustomArFloatSmallPath, kCustomArAutoSmallBytes,
         (int)fastllm::DataType::FLOAT32, "FP32", "small"},
        {kCustomArFloatLargePath, kCustomArAutoLargeBytes,
         (int)fastllm::DataType::FLOAT32, "FP32", "large"},
    };

    uint32_t enabledPaths = 0;
    for (const PathCase &path : paths) {
        CustomArBenchBuffers buffers;
        if (!AllocateCustomArBenchBuffers(state.devices, path.bytes, buffers)) {
            std::fprintf(stderr,
                         "[Fastllm] custom all-reduce self-test could not "
                         "allocate the %s %s-message buffers; keeping NCCL "
                         "for that path.\n",
                         path.typeName, path.sizeName);
            continue;
        }
        bool correctnessOk = CheckCustomArCorrectness(
            state, buffers, path.bytes, path.dataType);
        float customUs = 0.0f;
        float ncclUs = 0.0f;
        bool benchmarkOk = correctnessOk && (!benchmarkPerformance ||
            BenchmarkCustomArPath(state, buffers, path.bytes, path.dataType,
                                  useCudaGraph, customUs, ncclUs));
        FreeCustomArBenchBuffers(state.devices, buffers);

        if (!correctnessOk) {
            std::fprintf(stderr,
                         "[Fastllm] custom all-reduce self-test failed "
                         "correctness for the %s %s-message path; using "
                         "NCCL.\n",
                         path.typeName, path.sizeName);
            continue;
        }
        if (!benchmarkPerformance) {
            enabledPaths |= path.bit;
            std::fprintf(stderr,
                         "[Fastllm] custom all-reduce self-test: %zu GPUs, "
                         "%s %s %zu KiB: correctness passed -> custom preferred.\n",
                         state.devices.size(), path.typeName, path.sizeName,
                         (size_t)(path.bytes / 1024ULL));
            continue;
        }
        if (!benchmarkOk) {
            std::fprintf(stderr,
                         "[Fastllm] custom all-reduce auto-test could not "
                         "benchmark the %s %s-message %s path; using NCCL.\n",
                         path.typeName, path.sizeName,
                         useCudaGraph ? "CUDA Graph" : "eager");
            continue;
        }

        bool faster = customUs <= ncclUs * kCustomArAutoRequiredRatio;
        if (faster) {
            enabledPaths |= path.bit;
        }
        std::fprintf(stderr,
                     "[Fastllm] custom all-reduce auto-test: %zu GPUs, %s, "
                     "%s %s %zu KiB: custom %.3f us, NCCL %.3f us -> %s "
                     "(requires >= %.0f%% speedup).\n",
                     state.devices.size(),
                     useCudaGraph ? "CUDA Graph replay" : "eager",
                     path.typeName, path.sizeName,
                     (size_t)(path.bytes / 1024ULL),
                     customUs, ncclUs,
                     faster ? "custom enabled" : "NCCL retained",
                     (1.0f - kCustomArAutoRequiredRatio) * 100.0f);
    }
    std::fflush(stderr);
    return enabledPaths;
}

#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
#include "fastllm-naive-sm120-verify.cuh"
#include "fastllm-draft-attention-sm120.cuh"
#include "fastllm-draft-mlp-sm120.cuh"
#include "fastllm-draft-head-sm120.cuh"
#include "fastllm-draft-context-sm120.cuh"
#endif
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
#include "fastllm-sm90-swa-tail.cuh"
void LaunchHopperTaggedNorm(const void *input, CustomArNormBF16 *residual, const float *gamma,
        CustomArNormBF16 *normed, float eps, int rank, int rows, TaggedPeerView transport,
        const float *routerWeight = nullptr) {
    auto kernel = rows <= 8 ? HopperTaggedNormRouterInput<true> : HopperTaggedNormRouterInput<false>;
    kernel<<<kTaggedPeerBlocks, rows <= 8 ? 512 : 256, 0, cudaStreamPerThread>>>(
        static_cast<const unsigned *>(input), residual, gamma, normed, eps, rank, rows, transport, routerWeight);
}

#include "fastllm-naive-sm90-verify.cuh"
#endif
}  // namespace

#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY

bool FastllmCudaNaiveHopperReduceNormRouter(const fastllm::Data &projection, fastllm::Data &hidden,
        const fastllm::Data &gamma, fastllm::Data &normed, const fastllm::Data &weight,
        fastllm::Data &router, float eps, int gpu) {
    using namespace fastllm;
    if (FastllmCudaRuntimeArch() != 90) return false;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, 8192, BFLOAT16, gpu, true, rank) || state.devices.size() != 8) return false;
    const int rows = projection.dims.size() == 3 ? projection.dims[1] : 0;
    auto local = [&](const Data &x, DataType type, const std::vector<int> &dims) {
        if (x.dataType != type || x.dims != dims || x.dataDevice != CUDA || x.dataDeviceIds != std::vector<int>{gpu} ||
            !x.cudaData || uintptr_t(x.cudaData) % 16 || x.strides.size() != dims.size()) return false;
        size_t stride = 1;
        for (int i = int(dims.size()) - 1; i >= 0; --i) {
            if (x.strides[i] != stride) return false;
            stride *= dims[i];
        }
        return true;
    };
    auto disjoint = [](const Data &a, const Data &b) {
        return &a != &b && (!a.cudaData || !b.cudaData ||
            CustomArBuffersDisjoint(a.cudaData, a.GetBytes(), b.cudaData, b.GetBytes()));
    };
    const bool supportedRows = rows >= 2 && rows <= 16;
    const bool eligible = supportedRows && state.taggedPeer && std::isfinite(eps) && eps > 0 &&
        local(projection, BFLOAT16, {1, rows, 4096}) && local(hidden, BFLOAT16, projection.dims) &&
        local(gamma, FLOAT32, {4096}) && local(weight, FLOAT32, {256, 4096}) &&
        disjoint(projection, hidden) && disjoint(hidden, gamma) && disjoint(hidden, weight) &&
        disjoint(normed, hidden) && disjoint(normed, projection) && disjoint(normed, gamma) &&
        disjoint(normed, weight) && disjoint(router, hidden) && disjoint(router, normed) &&
        disjoint(router, projection) && disjoint(router, weight) && disjoint(router, gamma);
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state, rank, projection.cudaData, supportedRows ? rows * 4096 : 0,
                                        BFLOAT16, eligible, registered)) return false;
    auto output = [&](Data &x, DataType type, int cols) {
        x.dataType = type;
        x.UpdateUnitSize();
        x.Resize({1, rows, cols});
        x.ToDevice(CUDA, {gpu}, false);
        x.Allocate(false);
    };
    output(normed, BFLOAT16, 4096);
    output(router, FLOAT32, 256);
    LaunchHopperTaggedNorm(projection.cudaData, static_cast<CustomArNormBF16 *>(hidden.cudaData),
        static_cast<const float *>(gamma.cudaData), static_cast<CustomArNormBF16 *>(normed.cudaData),
        eps, rank, rows, state.taggedPeer->View(rank), static_cast<const float *>(weight.cudaData));
    auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("Hopper SWA TP reduction failed: ") + cudaGetErrorString(status));
    }
    FastllmCudaNaiveHopperRouterAfterNorm(normed.cudaData, static_cast<const float *>(weight.cudaData),
                                         static_cast<float *>(router.cudaData), rows);
    return true;
}

bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router) {
    return FastllmCudaNaiveHopperVerifyLayer(input, qkvWeight, bias, outWeight, norm, sink, positions, q, attn,
                                             projected, hidden, normed, scratch, rows, stride, ring, theta,
                                             valueScale, eps, gpu, indexer, routerWeight, router, nullptr);
}

bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router,
                                       std::shared_ptr<void> *wideBindings) {
    return FastllmCudaNaiveHopperVerifyLayer(input, qkvWeight, bias, outWeight, norm, sink, positions, q, attn,
        projected, hidden, normed, scratch, rows, stride, ring, theta, valueScale, eps, gpu, indexer,
        routerWeight, router, wideBindings, nullptr);
}

bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router,
                                       std::shared_ptr<void> *wideBindings, fastllm::Data *feature) {
    using namespace fastllm;
    if (FastllmCudaRuntimeArch() != 90 || (ring == (indexer != nullptr)))
        return false;
    CustomArCallLease lease;
    hopper_verify::Args a{};
    auto &state = GetCustomArState();
    if (!lease.Acquire(state, 8192, BFLOAT16, gpu, true, a.rank) || !state.swaFusionEnabled ||
        state.devices.size() != 8)
        return false;
    const bool replicated = indexer && !rows.empty() &&
        (rows.front().keyStride == 320 || (rows.front().fp8 && rows.front().keyStride == 192 + FastllmNaiveIndexerBytes));
    const int expectedStride = ring ? 128 : (replicated ? std::min(2048, rows.empty() ? 0 : rows[0].capacity) : 2048);
    const int floatsPerRow = 1152 + 8 * expectedStride + (ring ? 0 : (expectedStride / 64) * 1024);
    // Both element offsets and scratch dimensions use signed 32-bit indexing.
    const int count = rows.size() <= size_t(INT_MAX / std::max(4096, floatsPerRow)) ? int(rows.size()) : 0;
    auto local = [&](const Data &x, int type) {
        if (x.dims.empty() || x.strides.size() != x.dims.size())
            return false;
        size_t stride = 1;
        for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
            if (x.dims[i] <= 0 || x.strides[i] != stride)
                return false;
            stride *= x.dims[i];
        }
        return x.dataDevice == CUDA && x.dataDeviceIds == std::vector<int>{gpu} && x.dataType == type &&
               x.cudaData && !(reinterpret_cast<uintptr_t>(x.cudaData) & 15);
    };
    auto matrix = [&](const Data &w, int n, int k) {
        return local(w, FP8_E4M3) && w.dims == std::vector<int>({n, k}) && !w.IsRepacked && w.blockM == 32 &&
               w.blockK == 1 && !w.extraCudaData.empty() && w.extraCudaData[0];
    };
    bool eligible = std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0 &&
                    std::isfinite(valueScale) && count > 0 &&
                    stride == expectedStride && local(input, BFLOAT16) &&
                    input.Count(0) == size_t(count) * 4096 && local(hidden, BFLOAT16) &&
                    hidden.Count(0) == input.Count(0) && local(norm, FLOAT32) && norm.Count(0) == 4096 &&
                    (sink.dims.empty() || (local(sink, FLOAT32) && sink.Count(0) == 8)) &&
                    local(positions, FLOAT32) && positions.Count(0) >= count && bias.dims.empty() &&
                    matrix(qkvWeight, 1856, 4096) && matrix(outWeight, 4096, 1024);
    for (const auto &r : rows)
        eligible = eligible && r.cache && r.liveKeys && r.capacity > 0 && r.keyStride == (replicated ? rows.front().keyStride : 192) && !r.fp4 &&
                   r.key && r.value &&
                   (ring ? !r.pageLen && r.verifyOffset >= 0 && r.verifyOffset < INT_MAX - 128 : r.verifyOffset < 0);
    if (indexer) {
        eligible = eligible && indexer->wq && indexer->wk && indexer->weights && indexer->norm &&
                   indexer->bias && indexer->indices;
        auto indexWeight = [&](const Data &w, int n) {
            return local(w, BFLOAT16) && w.dims == std::vector<int>({n, 4096});
        };
        eligible = eligible && indexer->rank == a.rank && (replicated || stride == 2048) &&
                   indexWeight(*indexer->wq, 2048) && indexWeight(*indexer->wk, 128) &&
                   indexWeight(*indexer->weights, 16) && local(*indexer->norm, FLOAT32) &&
                   indexer->norm->Count(0) == 128 && local(*indexer->bias, FLOAT32) &&
                   indexer->bias->Count(0) == 128;
        for (const auto &r : rows)
            eligible = eligible && (replicated
                ? r.fp8 == rows[0].fp8 && count <= 8 && r.capacity == rows[0].capacity && r.cache == rows[0].cache
                : r.fp8 && r.capacity > 2048 && r.pageLen >= 8 && r.pageLen % 8 == 0 &&
                    ((r.capacity + r.pageLen - 1) / r.pageLen) * (r.pageLen / 8) <= hopper_verify::ShardWidth);
    }
    // A cooperative grid must fit together, including the CTAs waiting for TP peers.
    auto kernel = routerWeight
        ? (ring ? hopper_verify::Layer<true, true> : hopper_verify::Layer<false, true>)
        : (ring ? hopper_verify::Layer<true, false> : hopper_verify::Layer<false, false>);
    const bool wide = count > 8 && count <= 16 && state.taggedPeer &&
        state.taggedPeer->CanUseBf16Publish(count * 4096);
    if (wide) kernel = routerWeight
        ? (ring ? hopper_verify::WideLayer<true, true> : hopper_verify::WideLayer<false, true>)
        : (ring ? hopper_verify::WideLayer<true, false> : hopper_verify::WideLayer<false, false>);
    // One tagged word per BF16 pair within this rank's 512-channel shard.
    const bool shardedSwa = ring && count > 16 && count <= 32 && state.taggedPeer &&
        state.taggedPeer->CanUse(count * 512);
    if (shardedSwa) kernel = routerWeight
        ? hopper_verify::WideLayer<true, true, 4> : hopper_verify::WideLayer<true, false, 4>;
    const auto replicatedFront = !rows.empty() && rows.front().capacity <= 2048
        ? hopper_verify::ReplicatedProjection<true> : hopper_verify::ReplicatedProjection<false>;
    const bool fp8Ring = ring && !rows.empty() && rows.front().fp8;
    const auto qkvStage = hopper_verify::SwaQkv<true>;
    bool splitRing = eligible && ring && count <= 8 &&
        state.taggedPeer && state.taggedPeer->CanUse(count * 4096) &&
        !(reinterpret_cast<uintptr_t>(qkvWeight.extraCudaData[0]) & 15) &&
        std::all_of(rows.begin(), rows.end(), [&](const auto &r) { return r.fp8 == fp8Ring; });
    if (splitRing && cudaFuncSetAttribute(qkvStage, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         hopper_verify::QkvStageBytes) != cudaSuccess) {
        cudaGetLastError();
        splitRing = false;
    }
    if (splitRing) kernel = fp8Ring ? hopper_verify::SwaPackedOutput<true, true> : hopper_verify::SwaPackedOutput<true, false>;
    if (feature) {
        eligible = eligible && ring && local(*feature, BFLOAT16) && feature->dims == hidden.dims;
        for (const auto *data : std::initializer_list<const Data *>{&input, &hidden, &normed, &projected, &q,
                 &attn, &scratch, &qkvWeight, &outWeight, &norm, &sink, &positions, routerWeight, router})
            if (data && (feature == data || feature->cudaData == data->cudaData)) eligible = false;
    }
    int selectGrid = 0, frontActive = 0;
    size_t indexBytes = 0;
    if (replicated) {
        kernel = routerWeight ? hopper_verify::ReplicatedOutput<true> : hopper_verify::ReplicatedOutput<false>;
        a.indexCapacity = rows.front().capacity;
        a.indexKeyStride = rows.front().keyStride;
        eligible = eligible && FastllmSm90DsaSelectConfig(gpu, count, a.indexCapacity, rows.front().fp8, selectGrid, indexBytes) &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&frontActive, replicatedFront,
                hopper_verify::Threads, 0) == cudaSuccess && frontActive > 0;
    }
    int sm = 0, coop = 0, active = 0;
    int dynamicBytes = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, gpu) != cudaSuccess ||
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, gpu) != cudaSuccess || !coop)
        eligible = false;
    if (eligible && ring && !splitRing && !(reinterpret_cast<uintptr_t>(qkvWeight.extraCudaData[0]) & 15) &&
        (!shardedSwa || !(reinterpret_cast<uintptr_t>(outWeight.extraCudaData[0]) & 15))) {
        // Smaller Hopper partitions can keep the same fused layer and use direct weight reads.
        constexpr int bytes = hopper_verify::QkvStageBytes;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, hopper_verify::Threads, bytes) ==
                cudaSuccess &&
            active * sm >= hopper_verify::QkvTiles) {
            dynamicBytes = bytes;
            a.stageWeights = true;
        } else {
            cudaGetLastError();
        }
    }
    if ((!dynamicBytes && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, hopper_verify::Threads,
                                                                        0) != cudaSuccess) ||
        active * sm <= 0)
        eligible = false;
    auto output = [&](Data &x, DataType type, std::vector<int> dims) {
        x.dataType = type;
        x.UpdateUnitSize();
        x.Resize(dims);
        x.ToDevice(CUDA, {gpu}, false);
        x.Allocate(false);
    };
    if (routerWeight || router) {
        eligible = eligible && routerWeight && router && local(*routerWeight, FLOAT32) &&
            routerWeight->dims == std::vector<int>({256, 4096}) && router != routerWeight &&
            router != &input && router != &q && router != &attn && router != &projected &&
            router != &hidden && router != &normed && router != &scratch;
    }
    a.signalSlots = state.hopperSignalSlots;
    eligible = eligible && a.signalSlots > 0;
    if (eligible && count > FastllmNaiveDSABatchLimit) {
        using namespace hopper_verify;
        auto table = wideBindings ? std::static_pointer_cast<BindingTable>(*wideBindings) : nullptr;
        if (!table && wideBindings) {
            cudaStreamCaptureStatus status;
            if (cudaStreamIsCapturing(cudaStreamPerThread, &status) == cudaSuccess &&
                status == cudaStreamCaptureStatusNone) {
                table = std::make_shared<BindingTable>();
                for (const auto &r : rows)
                    table->rows.push_back(RowBinding::From(r));
                const int bytes = count * sizeof(RowBinding);
                output(table->device, INT8, {bytes});
                if (cudaMemcpyAsync(table->device.cudaData, table->rows.data(), bytes, cudaMemcpyHostToDevice,
                                    cudaStreamPerThread) == cudaSuccess)
                    *wideBindings = table;
                else
                    table.reset();
            }
        }
        eligible = table && table->rows.size() == rows.size();
        for (int i = 0; eligible && i < count; ++i) {
            const RowBinding b = RowBinding::From(rows[i]);
            eligible = std::memcmp(&b, &table->rows[i], sizeof(b)) == 0;
        }
        if (eligible) a.external = static_cast<const RowBinding *>(table->device.cudaData);
    }
    if (eligible)
        output(projected, BFLOAT16, {1, count, 4096});
    if (!FindOrRegisterCustomArPointers(state, a.rank, projected.cudaData, count * 4096, BFLOAT16, eligible,
                                        a.peers))
        return false;
    if (routerWeight) {
        output(*router, FLOAT32, {1, count, 256});
        a.routerWeight = static_cast<const float *>(routerWeight->cudaData);
        a.probabilities = static_cast<float *>(router->cudaData);
    }
    output(q, BFLOAT16, {1, count, 1536});
    output(attn, BFLOAT16, {1, count, 1024});
    output(normed, BFLOAT16, {1, count, 4096});
    const int scoreFloats = replicated ? 4 : count * 8 * stride, partialFloats = ring ? 0 : count * ((stride + 63) / 64) * 1024;
    const int packedFloats = count * 4096 / 4, scaleFloats = count * 128;
    const int workFloats = replicated ? int(indexBytes / sizeof(float)) : partialFloats;
    output(scratch, FLOAT32, {packedFloats + scaleFloats + scoreFloats + workFloats});
    a.packed = static_cast<uint8_t *>(scratch.cudaData);
    a.scales = static_cast<float *>(scratch.cudaData) + packedFloats;
    a.scores = a.scales + scaleFloats;
    a.partials = a.scores + scoreFloats;
    a.input = static_cast<const __nv_bfloat16 *>(input.cudaData);
    a.qkvWeight = qkvWeight.cudaData;
    a.outWeight = outWeight.cudaData;
    a.qkvScales = static_cast<const float *>(qkvWeight.extraCudaData[0]);
    a.outScales = static_cast<const float *>(outWeight.extraCudaData[0]);
    a.query = static_cast<__nv_bfloat16 *>(q.cudaData);
    a.attn = static_cast<__nv_bfloat16 *>(attn.cudaData);
    a.projection = static_cast<__nv_bfloat16 *>(projected.cudaData);
    a.hidden = static_cast<__nv_bfloat16 *>(hidden.cudaData);
    a.normed = static_cast<__nv_bfloat16 *>(normed.cudaData);
    a.gamma = static_cast<const float *>(norm.cudaData);
    a.pos = static_cast<const float *>(positions.cudaData);
    a.sink = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
    a.rows = count;
    a.stride = stride;
    a.theta = theta;
    a.valueScale = float(__float2bfloat16_rn(valueScale));
    a.eps = eps;
    a.signals = state.allSignals;
    if (shardedSwa || wide || (count <= 8 && state.taggedPeer && state.taggedPeer->CanUse(count * 4096)))
        a.transport = state.taggedPeer->View(a.rank);
    if (!a.external) {
        for (int i = 0; i < count; ++i) a.local[i] = hopper_verify::RowBinding::From(rows[i]);
    }
    if (indexer) {
        a.iqWeight = static_cast<const __nv_bfloat16 *>(indexer->wq->cudaData);
        a.ikWeight = static_cast<const __nv_bfloat16 *>(indexer->wk->cudaData);
        a.iwWeight = static_cast<const __nv_bfloat16 *>(indexer->weights->cudaData);
        a.indexNorm = static_cast<const float *>(indexer->norm->cudaData);
        a.indexBias = static_cast<const float *>(indexer->bias->cudaData);
        // Index scratch expires before sparse attention starts using the value partials.
        a.indexRaw = reinterpret_cast<__nv_bfloat16 *>(a.partials);
        a.iqBytes = reinterpret_cast<uint8_t *>(a.indexRaw + count * 2192);
        a.iqScale = reinterpret_cast<float *>(a.iqBytes + (replicated ? 0 : count * 2048));
        a.indexScores = reinterpret_cast<unsigned *>(a.iqScale + count * 16);
        if (!replicated)
            a.lists = reinterpret_cast<unsigned long long *>(a.indexScores + count * hopper_verify::ShardWidth);
        output(*indexer->indices, INT32, {count, stride});
        a.selected = static_cast<int *>(indexer->indices->cudaData);
    }
    // For multiple M8 tiles, each CTA keeps its QKV weight tile in shared
    // memory while projecting every row group assigned to that tile.
    const int ringBlocks = !a.stageWeights ? 128 : hopper_verify::QkvTiles +
        (count <= 8 ? count * hopper_verify::RingTilesPerRow : 0);
    const int grid = std::min(active * sm, ring ? ((wide || shardedSwa) ? 128 : ringBlocks) : (replicated ? 256 : sm));
    void *args[] = {&a};
    cudaError_t status = cudaSuccess;
    // A device without four-stage resources can still run the original ring kernel.
    if (feature && !splitRing)
        status = cudaMemcpyAsync(feature->cudaData, hidden.cudaData, size_t(count) * 4096 * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    if (splitRing) {
        auto launchStages = [&](auto format) {
            constexpr bool fp8 = decltype(format)::value;
            auto result = fastllm::cuda_launch::LaunchProgrammatic<hopper_verify::SwaPrepare<fp8>>(
                8, hopper_verify::Threads, 0, cudaStreamPerThread, a,
                feature ? static_cast<__nv_bfloat16 *>(feature->cudaData) : nullptr);
            if (result != cudaSuccess) return result;
            return fastllm::cuda_launch::LaunchProgrammatic<hopper_verify::SwaQkv<true>>(
                hopper_verify::QkvTiles, hopper_verify::Threads, hopper_verify::QkvStageBytes, cudaStreamPerThread, a);
        };
        status = fp8Ring ? launchStages(std::true_type{}) : launchStages(std::false_type{});
    } else if (replicated) {
        status = cudaLaunchCooperativeKernel((const void *)replicatedFront,
            std::min(frontActive * sm, hopper_verify::QkvTiles + 137), hopper_verify::Threads,
            args, 0, cudaStreamPerThread);
        if (status == cudaSuccess)
            status = FastllmSm90DsaSelectAttention(rows, selectGrid, a.indexScores, a.query,
                a.sink, a.attn, a.partials, a.selected, a.indexRaw, a.iqScale, a.packed, a.scales);
    }
    if (splitRing && status == cudaSuccess) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = hopper_verify::Threads;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        status = cudaLaunchKernelExC(&cfg, (const void *)kernel, args);
        if (status == cudaSuccess) {
            if (routerWeight)
                status = fastllm::cuda_launch::LaunchProgrammatic<hopper_verify::SwaNormRouter>(((count + 3) / 4) * 64,
                    hopper_verify::Threads, 0, cudaStreamPerThread, a);
            else
                status = fastllm::cuda_launch::LaunchProgrammatic<hopper_verify::SwaPostNorm>(
                    count, hopper_verify::Threads, 0, cudaStreamPerThread, a);
        }
    } else if (status == cudaSuccess) {
        status = cudaLaunchCooperativeKernel((const void *)kernel, grid, hopper_verify::Threads, args,
                                            dynamicBytes, cudaStreamPerThread);
    }
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("Hopper verify launch failed: ") + cudaGetErrorString(status));
    }
    return true;
}

#endif

fastllm::TransientAllReduceInputs::TransientAllReduceInputs(bool enabled)
    : previous(customArTransientInputs) {
    customArTransientInputs |= enabled;
}

fastllm::TransientAllReduceInputs::~TransientAllReduceInputs() {
    customArTransientInputs = previous;
}

#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120

const uint8_t *FastllmCudaSm120GemvScales(const fastllm::Data &, int, int);

struct FastllmNaiveVerifyIndexerSm120 {
    const fastllm::Data *wq, *wk, *weights, *norm, *bias;
    fastllm::Data *indices;
    int rank;
    bool scaled;
};

static bool RunPackedVerifyAttention(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveVerifyIndexerSm120 *indexer, FastllmMxfp8Activation prepared,
                                       const fastllm::Data *branch, const fastllm::Data *inputNorm,
                                       fastllm::Data *feature, bool deferPostNorm) {
    using namespace fastllm;
    if (FastllmCudaRuntimeArch() != 120 || (ring == (indexer != nullptr)))
        return false;
    CustomArCallLease lease;
    sm120_verify::Args a{};
    auto &state = GetCustomArState();
    if (!lease.Acquire(state, 8192, BFLOAT16, gpu, true, a.rank) || state.devices.size() != 8)
        return false;
    const int count = rows.size();
    auto local = [&](const Data &x, int type) {
        if (x.dims.empty() || x.strides.size() != x.dims.size())
            return false;
        size_t stride = 1;
        for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
            if (x.dims[i] <= 0 || x.strides[i] != stride)
                return false;
            stride *= x.dims[i];
        }
        return x.dataDevice == CUDA && x.dataDeviceIds == std::vector<int>{gpu} && x.dataType == type &&
               x.cudaData && !(reinterpret_cast<uintptr_t>(x.cudaData) & 15);
    };
    auto matrix = [&](const Data &w, int n, int k) {
        return local(w, FP8_E4M3) && w.dims == std::vector<int>({n, k}) && !w.IsRepacked && w.blockM == 32 &&
               w.blockK == 1 && !w.extraCudaData.empty() && w.extraCudaData[0];
    };
    bool eligible = std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0 &&
                    std::isfinite(valueScale) && count == 8 &&
                    (ring ? stride == 128 : stride > 0 && stride <= 2048) && local(input, BFLOAT16) &&
                    input.Count(0) == size_t(count) * 4096 && local(hidden, BFLOAT16) &&
                    hidden.Count(0) == input.Count(0) && local(norm, FLOAT32) && norm.Count(0) == 4096 &&
                    (sink.dims.empty() || (local(sink, FLOAT32) && sink.Count(0) == 8)) &&
                    local(positions, FLOAT32) && positions.Count(0) >= count && bias.dims.empty() &&
                    matrix(qkvWeight, 1856, 4096) && matrix(outWeight, 4096, 1024);
    if (!(ring ? state.fastSwaVerify : state.fastDsaVerify)) return false;
    for (const auto &r : rows)
        eligible = eligible && r.fp8 && r.cache && r.liveKeys && r.capacity > 0 && r.keyStride == 192 && !r.fp4 &&
                   r.key && r.value &&
                   (ring ? !r.pageLen && r.verifyOffset >= 0 && r.verifyOffset < 8 : r.verifyOffset < 0);
    int shardWidth = 1024;
    if (indexer) {
        eligible = eligible && indexer->wq && indexer->wk && indexer->weights && indexer->norm &&
                   indexer->bias && indexer->indices;
        auto indexWeight = [&](const Data &w, int n) {
            return local(w, BFLOAT16) && w.dims == std::vector<int>({n, 4096});
        };
        eligible = eligible && !ring && indexer->rank == a.rank && stride == 2048 &&
                   indexWeight(*indexer->wq, 2048) && indexWeight(*indexer->wk, 128) &&
                   indexWeight(*indexer->weights, 16) && local(*indexer->norm, FLOAT32) &&
                   indexer->norm->Count(0) == 128 && local(*indexer->bias, FLOAT32) &&
                   indexer->bias->Count(0) == 128;
        for (const auto &r : rows) {
            if (!r.fp8 || r.capacity <= 2048 || r.pageLen < 8 || r.pageLen % 8) {
                eligible = false;
                break;
            }
            const int64_t pages = (int64_t(r.capacity) + r.pageLen - 1) / r.pageLen;
            const int64_t localKeys = pages * (r.pageLen / 8);
            if (localKeys > 1024)
                shardWidth = std::max(shardWidth, int((localKeys + 2047) / 2048 * 2048));
        }
    }
    // A cooperative grid must fit together, including the CTAs waiting for TP peers.
    auto kernel = ring ? sm120_verify::SwaPackedLayer : sm120_verify::DsaLayer<>;
    int sm = 0, coop = 0, active = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, gpu) != cudaSuccess ||
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, gpu) != cudaSuccess || !coop ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, sm120_verify::Threads, 0) !=
            cudaSuccess ||
        active * sm < (ring ? sm120_verify::SwaGrid : sm120_verify::IndexProjectionTiles))
        eligible = false;
    if (branch)
        eligible = eligible && ring && inputNorm && local(*branch, BFLOAT16) && branch->Count(0) == input.Count(0) &&
                   local(*inputNorm, FLOAT32) && inputNorm->Count(0) == 4096 &&
                   (!feature || (local(*feature, BFLOAT16) && feature->Count(0) == input.Count(0)));
    auto output = [&](Data &x, DataType type, std::vector<int> dims) {
        x.dataType = type;
        x.UpdateUnitSize();
        x.Resize(dims);
        x.ToDevice(CUDA, {gpu}, false);
        x.Allocate(false);
    };
    if (eligible) {
        a.swaScales = FastllmCudaSm120GemvScales(qkvWeight, 1856, 4096);
        eligible = a.swaScales && FastllmCudaSm120GemvScales(outWeight, 4096, 1024);
    }
    if (eligible)
        output(projected, BFLOAT16, {1, count, 4096});
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state, a.rank, projected.cudaData, count * 4096, BFLOAT16, eligible,
                                        registered))
        return false;
    output(q, BFLOAT16, {1, count, 1536});
    output(attn, BFLOAT16, {1, count, 1024});
    output(normed, BFLOAT16, {1, count, 4096});
    // The FP8 ring needs just the rotary pairs; DSA also materializes attention scores.
    const int scoreFloats = ring ? count * 32 : count * 8 * stride, partialFloats = ring ? 0 : count * ((stride + 63) / 64) * 1024;
    const int packedFloats = count * 4096 / 4, scaleFloats = 4096 / 128 * 512 / 4;
    // Per row, Indexer projection, FP8 queries, scores and merge lists expire
    // before the value partials are produced. Reuse the larger of those arenas.
    const int64_t listWords = std::max<int64_t>(8192, int64_t(shardWidth) * (shardWidth > 2048 ? 2 : 1));
    const int64_t indexFloats = indexer ? 2192 / 2 + 2048 / 4 + 16 + shardWidth + 2 * listWords : 0;
    const int64_t scratchPerRow = (packedFloats + scaleFloats + scoreFloats) / count +
                                  std::max<int64_t>(partialFloats / count, indexFloats);
    output(scratch, FLOAT32, {count, static_cast<int>(scratchPerRow)});
    auto *base = static_cast<uint8_t *>(scratch.cudaData);
    a.quant = {base, base + packedFloats * 4, count, 4096, count, 0};
    a.prepared = prepared.Matches(count,4096) && prepared.swizzledRowOffset >= 0 ? prepared : FastllmMxfp8Activation{};
    a.scores = reinterpret_cast<float *>(base) + packedFloats + scaleFloats;
    a.partials = a.scores + scoreFloats;
    a.input = static_cast<const __nv_bfloat16 *>(input.cudaData);
    a.qkvWeight = qkvWeight.cudaData;
    a.outWeight = outWeight.cudaData;
    a.qkvScales = static_cast<const float *>(qkvWeight.extraCudaData[0]);
    a.outScales = static_cast<const float *>(outWeight.extraCudaData[0]);
    a.query = static_cast<__nv_bfloat16 *>(q.cudaData);
    a.attn = static_cast<__nv_bfloat16 *>(attn.cudaData);
    a.projection = static_cast<__nv_bfloat16 *>(projected.cudaData);
    a.hidden = static_cast<__nv_bfloat16 *>(hidden.cudaData);
    a.normed = static_cast<__nv_bfloat16 *>(normed.cudaData);
    a.gamma = deferPostNorm ? nullptr : static_cast<const float *>(norm.cudaData);
    a.pos = static_cast<const float *>(positions.cudaData);
    a.sink = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
    a.rows = count;
    a.stride = stride;
    a.theta = theta;
    a.valueScale = float(__float2bfloat16_rn(valueScale));
    a.eps = eps;
    a.signals = state.allSignals;
    for (int rank = 0; rank < 8; ++rank)
        a.exchange.scratch[rank] = static_cast<char *>(state.allScratch.scratch[rank]) + CustomArMaxBytes();
    std::copy(rows.begin(), rows.end(), a.batch.rows);
    if (indexer) {
        a.scaledIndex = indexer->scaled;
        a.iqWeight = static_cast<const __nv_bfloat16 *>(indexer->wq->cudaData);
        a.ikWeight = static_cast<const __nv_bfloat16 *>(indexer->wk->cudaData);
        a.iwWeight = static_cast<const __nv_bfloat16 *>(indexer->weights->cudaData);
        a.indexNorm = static_cast<const float *>(indexer->norm->cudaData);
        a.indexBias = static_cast<const float *>(indexer->bias->cudaData);
        // Index scratch expires before sparse attention starts using the value partials.
        a.shardWidth = shardWidth;
        a.indexRaw = reinterpret_cast<__nv_bfloat16 *>(a.partials);
        a.iqBytes = reinterpret_cast<uint8_t *>(a.indexRaw + count * 2192);
        a.iqScale = reinterpret_cast<float *>(a.iqBytes + count * 2048);
        a.indexScores = reinterpret_cast<unsigned *>(a.iqScale + count * 16);
        a.lists = reinterpret_cast<unsigned long long *>(a.indexScores + size_t(count) * shardWidth);
        output(*indexer->indices, INT32, {count, stride});
        a.selected = static_cast<int *>(indexer->indices->cudaData);
        for (int i = 0; i < count; ++i) {
            a.batch.rows[i].indices = a.selected + i * stride;
            a.batch.rows[i].selectedCount = stride;
        }
    }
    int grid = ring ? sm120_verify::SwaGrid : std::min(256, active * sm);
    void *args[] = {&a};
    if (ring) {
        a.prepared = {};
        auto *rotary = reinterpret_cast<__nv_bfloat162 *>(a.scores);
        a.rotary = rotary;
        const bool afterExpert = cuda_pdl::Prepare(cuda_pdl::Producer::VerifyExpertReduce);
        auto prepare = afterExpert ? fastllm_swa_qkv::PrepareSwaQkv<true, true> :
                                     fastllm_swa_qkv::PrepareSwaQkv<false, true>;
        prepare<<<count + 1, 512, 0, cudaStreamPerThread>>>(
            a.hidden, branch ? static_cast<const __nv_bfloat16 *>(branch->cudaData) : nullptr,
            inputNorm ? static_cast<const float *>(inputNorm->cudaData) : nullptr, eps,
            nullptr, nullptr, a.quant.values, a.quant.scales,
            count, a.quant.pitch, a.pos, theta, rotary, branch ? nullptr : a.input,
            feature ? static_cast<__nv_bfloat16 *>(feature->cudaData) : nullptr);
        cuda_pdl::Mark(cuda_pdl::Producer::SwaPrepare);
        cuda_pdl::Prepare(cuda_pdl::Producer::SwaPrepare);
        sm120_verify::SwaQkvGemm<<<116, sm120_verify::Threads, 0, cudaStreamPerThread>>>(a);
        if (cudaPeekAtLastError() != cudaSuccess)
            throw std::runtime_error("SM120 SWA QKV launch failed");
        cuda_pdl::Mark(cuda_pdl::Producer::SwaQkv);
        cuda_pdl::Prepare(cuda_pdl::Producer::SwaQkv);
    }
    auto launch = [&](auto stage) {
        auto status = cudaLaunchCooperativeKernel((const void *)stage, grid, sm120_verify::Threads, args, 0,
                                                   cudaStreamPerThread);
        if (status != cudaSuccess) {
            FastllmCudaSetThreadError();
            throw std::runtime_error(std::string("SM120 verify launch failed: ") + cudaGetErrorString(status));
        }
    };
    if (!ring && state.splitDsaGrid) {
        using namespace sm120_verify;
        grid = state.splitDsaGrid;
        if (a.prepared.values) fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::VerifyExpertReduce);
        launch(DsaLayer<DsaStage::IndexScores>);
        launch(DsaLayer<DsaStage::Select>);
        kernel = DsaLayer<DsaStage::AttentionOutput>;
    }
    launch(kernel);
    if (ring) cuda_pdl::Mark(cuda_pdl::Producer::SwaOutput);
    return true;
}

#endif

bool FastllmCudaCustomAllReduceEnabled() {
    CustomArState &state = GetCustomArState();
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == FastllmGetNcclGeneration();
}

bool FastllmCudaCustomAllReduceMatches(const std::vector<int>& devices) {
    CustomArState &state = GetCustomArState();
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == FastllmGetNcclGeneration() &&
        state.devices == devices;
}

bool FastllmCudaCustomAllReduceCanRun(int count, int dataType,
                                      int deviceId) {
    if (count <= 0) {
        return false;
    }
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArEffectiveMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == FastllmGetNcclGeneration() &&
        CustomArPathEnabled(state, bytes, dataType) &&
        state.rankByDevice.find(deviceId) != state.rankByDevice.end();
}

void FastllmCudaCustomAllReduceReset() {
    CustomArState &state = GetCustomArState();
    std::vector<int> oldDevices;
    std::vector<CustomArAllocation> allocations;
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        // Stop publishing the old policy before waiting. Calls which already
        // acquired a lease are allowed to enqueue their final kernels; the
        // device drain below keeps their GPU-side state alive until completion.
        state.enabledPaths.store(0, std::memory_order_release);
        state.runtimeEnabled.store(false, std::memory_order_release);
        state.resetting = true;
        state.condition.wait(lock, [&state]() {
            return !state.initializing && state.activeCalls == 0;
        });

        oldDevices = state.devices;
        allocations = DetachCustomArAllocationsLocked(state);
        state.rankByDevice.clear();
        state.initialized = false;
        state.initAttempted = false;
        state.logged = false;
        state.ncclGeneration = 0;
        state.devices.clear();
        state.arrived = 0;
        state.pendingCount = 0;
        state.pendingType = -1;
        state.pendingMismatch = false;
        for (uint64_t &sequence : state.rankCallSequence) {
            sequence = 0;
        }
        for (uint64_t &sequence : state.pendingSequences) {
            sequence = 0;
        }
        state.sequenceDesyncLogged = false;
        state.lastRegistrationOk = false;
        state.lastRegistrationMissDuringCapture = false;
        state.captureFallbackLogged = false;
        state.pendingInputs.clear();
        state.pendingCapturing.clear();
        state.pendingAligned.clear();
        state.generation++;
    }

    DrainAndReleaseCustomArAllocations(oldDevices, allocations);

    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.resetting = false;
        state.condition.notify_all();
    }
}

bool FastllmCudaCustomAllReduceInit(const std::vector<int> &devices) {
    CustomArEnableMode mode = CustomArModeFromEnv();
    if (mode == CustomArEnableMode::Disabled) {
        LogCustomArDisabledOnce();
        return false;
    }
    const bool autoMode = mode == CustomArEnableMode::Auto;
    if (devices.size() != 2 && devices.size() != 4 &&
        devices.size() != 5 && devices.size() != 6 && devices.size() != 8) {
        return false;
    }
    const uint64_t ncclGeneration = FastllmGetNcclGeneration();
    if (ncclGeneration == 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    std::unique_lock<std::mutex> lock(state.mutex);
    state.condition.wait(lock, [&state]() {
        return !state.resetting && !state.initializing;
    });
    if (state.initialized) {
        return state.runtimeEnabled.load(std::memory_order_relaxed) &&
               state.devices == devices &&
               state.ncclGeneration == ncclGeneration;
    }
    if (state.initAttempted) {
        return false;
    }
    state.initAttempted = true;
    state.initializing = true;
    state.devices = devices;
    state.sm120EightRanks = devices.size() == 8;
    state.expertRowsPush = state.sm120EightRanks;
    state.fastSwaVerify = state.fastDsaVerify = state.sm120EightRanks && SwaOutputState::Enabled();
    state.splitDsaGrid = 256;
    state.ncclGeneration = ncclGeneration;
    state.rankByDevice.clear();
    state.pushBlocks = 0;
    state.pushAvailable = false;
    state.pushUsePdl = false;

    int originalDevice = FastllmCudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size() && ok; ++rank) {
        int device = devices[rank];
        state.rankByDevice[device] = rank;
        FastllmCudaSetDevice(device);
        state.sm120EightRanks = state.sm120EightRanks && FastllmCudaRuntimeArch() == 120;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (state.expertRowsPush) {
            cudaFuncAttributes image{};
            state.expertRowsPush = state.sm120EightRanks &&
                cudaFuncGetAttributes(&image, CustomArExpertRowsPeerPush<true>) == cudaSuccess &&
                image.ptxVersion >= 120 && image.maxThreadsPerBlock >= 512;
            if (!state.expertRowsPush) cudaGetLastError();
        }
#else
        state.expertRowsPush = false;
#endif
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
        // Choose one transport and grid size for the entire peer group, including heterogeneous groups.
        if (state.fastSwaVerify || state.fastDsaVerify) {
            int sms = 0, coop = 0;
            const bool cooperative = state.sm120EightRanks &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
                cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device) == cudaSuccess && coop;
            auto fits = [&](auto kernel, int minimumBlocks) {
                int blocks = 0;
                if (cooperative && cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &blocks, kernel, sm120_verify::Threads, 0) == cudaSuccess)
                    return blocks * sms >= minimumBlocks;
                cudaGetLastError();
                return false;
            };
            state.fastSwaVerify = state.fastSwaVerify && fits(sm120_verify::SwaPackedLayer, sm120_verify::SwaGrid);
            state.fastDsaVerify = state.fastDsaVerify && fits(sm120_verify::DsaLayer<>, sm120_verify::IndexProjectionTiles);
            if (state.fastDsaVerify && state.splitDsaGrid) {
                using namespace sm120_verify;
                for (auto stage : {DsaLayer<DsaStage::IndexScores>, DsaLayer<DsaStage::Select>,
                                   DsaLayer<DsaStage::AttentionOutput>}) {
                    int blocks = 0;
                    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, stage, Threads, 0) != cudaSuccess) {
                        cudaGetLastError();
                        blocks = 0;
                    }
                    state.splitDsaGrid = std::min(state.splitDsaGrid, sms * blocks);
                }
                if (state.splitDsaGrid < IndexProjectionTiles) state.splitDsaGrid = 0;
            }
        }
#endif
        for (int peer : devices) {
            if (peer == device) {
                continue;
            }
            int canAccess = 0;
            cudaError_t peerState = cudaDeviceCanAccessPeer(&canAccess,
                                                             device, peer);
            if (peerState != cudaSuccess || !canAccess) {
                if (peerState != cudaSuccess) {
                    cudaGetLastError();
                }
                ok = false;
                break;
            }
            peerState = cudaDeviceEnablePeerAccess(peer, 0);
            if (peerState == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else if (peerState != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
        CustomArSignal *signal = reinterpret_cast<CustomArSignal *>(
            FastllmCudaMalloc(sizeof(CustomArSignal)));
        if (signal == nullptr) {
            ok = false;
            break;
        }
        state.allSignals.signals[rank] = signal;
        if (cudaMemset(signal, 0, sizeof(CustomArSignal)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        // The one-stage direct-read algorithm cannot overwrite an input before
        // every peer has consumed it. FastLLM's TP reductions are normally
        // in-place, so reduce into a fixed per-rank scratch buffer and enqueue
        // the copy-back after the kernel's final cross-GPU barrier.
        size_t scratchBytes = CustomArMaxBytes();
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
        // Projection and Indexer peer writes must not alias live buffers from adjacent collectives.
        if (state.fastSwaVerify || state.fastDsaVerify) scratchBytes += sm120_verify::VerifyExchangeBytes;
        if (state.fastDsaVerify) scratchBytes += sm120_verify::DsaListBytes;
        if (state.fastDsaVerify && state.splitDsaGrid) scratchBytes += sm120_verify::DsaSelectionBytes;
#endif
        const size_t expertOffset = scratchBytes;
        if (state.expertRowsPush) scratchBytes += 2 * 8 * 4096 * sizeof(uint16_t);
        if (devices.size() != 5) {
            state.inplaceScratch[rank] = FastllmCudaMalloc(scratchBytes);
            if (state.inplaceScratch[rank] == nullptr) {
                ok = false;
                break;
            }
            state.allScratch.scratch[rank] = state.inplaceScratch[rank];
            if (state.expertRowsPush)
                state.expertBoxes.scratch[rank] = static_cast<char *>(state.inplaceScratch[rank]) + expertOffset;
        }
    }
    const bool wantPush = ok && devices.size() == 2 &&
                          CustomArPushEnabledFromEnv();
    if (wantPush) {
        bool pushOk = true;
        int minSmCount = kCustomArPushMaxBlocks;
        int minComputeMajor = 100;
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            int smCount = 0;
            int computeMajor = 0;
            if (cudaDeviceGetAttribute(&smCount,
                                       cudaDevAttrMultiProcessorCount,
                                       device) != cudaSuccess ||
                cudaDeviceGetAttribute(&computeMajor,
                                       cudaDevAttrComputeCapabilityMajor,
                                       device) != cudaSuccess ||
                smCount <= 0) {
                cudaGetLastError();
                pushOk = false;
                break;
            }
            minSmCount = std::min(minSmCount, smCount);
            minComputeMajor = std::min(minComputeMajor, computeMajor);
        }
        const size_t workspaceBytes =
            2ULL * devices.size() * kCustomArPushMaxBytes;
        for (int rank = 0; rank < (int)devices.size() && pushOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *workspace = FastllmCudaMalloc(workspaceBytes);
            state.allPushWorkspaces.workspaces[rank] = workspace;
            if (workspace == nullptr ||
                cudaMemset(workspace, 0, workspaceBytes) != cudaSuccess) {
                cudaGetLastError();
                pushOk = false;
                break;
            }
        }
        if (pushOk) {
            state.pushBlocks = CustomArPushBlocksFromEnv(minSmCount);
            state.pushAvailable = state.pushBlocks > 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            state.pushUsePdl = minComputeMajor >= 9 &&
                               CustomArPushPdlEnabledFromEnv();
#endif
        } else {
            for (int rank = 0; rank < (int)devices.size(); ++rank) {
                void *workspace = state.allPushWorkspaces.workspaces[rank];
                if (workspace == nullptr) {
                    continue;
                }
                FastllmCudaSetDevice(devices[rank]);
                FastllmCudaFree(workspace);
                state.allPushWorkspaces.workspaces[rank] = nullptr;
            }
        }
    }
    if (ok && (devices.size() == 4 || devices.size() == 5)) {
        bool p16Ok = true;
        const size_t p16ArBufBytes = kCustomArPush16BArFrameBytes * 3;
        const size_t p16BufBytes = kCustomArPush16BFrameBytes * 3;
        for (int rank = 0; rank < 4 && p16Ok; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(p16ArBufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush16BFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, p16ArBufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush16BFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                p16Ok = false;
                break;
            }
            state.push16BPtrs.buf[rank] = static_cast<char *>(b);
            state.push16BFlags.flag[rank] = static_cast<CustomArPush16BFlag4 *>(f);
        }
        if (p16Ok) {
            state.push16BReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.push16BPtrs.buf[rank]) { FastllmCudaFree(state.push16BPtrs.buf[rank]); state.push16BPtrs.buf[rank] = nullptr; }
                if (state.push16BFlags.flag[rank]) { FastllmCudaFree(state.push16BFlags.flag[rank]); state.push16BFlags.flag[rank] = nullptr; }
            }
        }
        bool p2sOk = true;
        const size_t p2sBufBytes = kPush2SFrameBytes * 4;
        for (int rank = 0; rank < 4 && p2sOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(p2sBufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush2SFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, p2sBufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush2SFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                p2sOk = false;
                break;
            }
            state.push2SPtrs.buf[rank] = static_cast<char *>(b);
            state.push2SFlags.flag[rank] = static_cast<CustomArPush2SFlag4 *>(f);
        }
        if (p2sOk) {
            state.push2SReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.push2SPtrs.buf[rank]) { FastllmCudaFree(state.push2SPtrs.buf[rank]); state.push2SPtrs.buf[rank] = nullptr; }
                if (state.push2SFlags.flag[rank]) { FastllmCudaFree(state.push2SFlags.flag[rank]); state.push2SFlags.flag[rank] = nullptr; }
            }
        }
        bool cbOk = true;
        const size_t cbFrameBytes = (devices.size() == 5)
            ? (kCustomArCombinePushSlotBytes * 5) : kCustomArCombinePushFrameBytes;
        const size_t cbBufBytes = 3 * cbFrameBytes;
        for (int rank = 0; rank < 4 && cbOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(cbBufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArCombineFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, cbBufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArCombineFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                cbOk = false;
                break;
            }
            state.combinePushPtrs.buf[rank] = static_cast<char *>(b);
            state.combinePushFlags.flag[rank] = static_cast<CustomArCombineFlag4 *>(f);
        }
        if (cbOk && devices.size() == 5) {
            FastllmCudaSetDevice(devices[4]);
            void *f4 = FastllmCudaMalloc(sizeof(CustomArCombineFlag4));
            if (!f4 || cudaMemset(f4, 0, sizeof(CustomArCombineFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (f4) FastllmCudaFree(f4);
                cbOk = false;
            } else {
                state.rank4CombineStepFlag = static_cast<CustomArCombineFlag4 *>(f4);
            }
        }
        if (cbOk) {
            state.combinePushFrameBytes = cbFrameBytes;
            state.combinePushReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.combinePushPtrs.buf[rank]) { FastllmCudaFree(state.combinePushPtrs.buf[rank]); state.combinePushPtrs.buf[rank] = nullptr; }
                if (state.combinePushFlags.flag[rank]) { FastllmCudaFree(state.combinePushFlags.flag[rank]); state.combinePushFlags.flag[rank] = nullptr; }
            }
            if (state.rank4CombineStepFlag) {
                FastllmCudaSetDevice(devices[4]);
                FastllmCudaFree(state.rank4CombineStepFlag);
                state.rank4CombineStepFlag = nullptr;
            }
        }
        bool hcOk = true;
        for (int rank = 0; rank < 4 && hcOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(p16BufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush16BFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, p16BufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush16BFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                hcOk = false;
                break;
            }
            state.hcPushPtrs.buf[rank] = static_cast<char *>(b);
            state.hcPushFlags.flag[rank] = static_cast<CustomArPush16BFlag4 *>(f);
        }
        if (hcOk) {
            state.hcPushReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.hcPushPtrs.buf[rank]) { FastllmCudaFree(state.hcPushPtrs.buf[rank]); state.hcPushPtrs.buf[rank] = nullptr; }
                if (state.hcPushFlags.flag[rank]) { FastllmCudaFree(state.hcPushFlags.flag[rank]); state.hcPushFlags.flag[rank] = nullptr; }
            }
        }
        bool pairOk = true;
        const size_t pairBufBytes = kCustomArPairFrameBytes * 3;
        for (int rank = 0; rank < 4 && pairOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(pairBufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush16BFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, pairBufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush16BFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                pairOk = false;
                break;
            }
            state.pairPushPtrs.buf[rank] = static_cast<char *>(b);
            state.pairPushFlags.flag[rank] = static_cast<CustomArPush16BFlag4 *>(f);
        }
        if (pairOk) {
            state.pairPushReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.pairPushPtrs.buf[rank]) { FastllmCudaFree(state.pairPushPtrs.buf[rank]); state.pairPushPtrs.buf[rank] = nullptr; }
                if (state.pairPushFlags.flag[rank]) { FastllmCudaFree(state.pairPushFlags.flag[rank]); state.pairPushFlags.flag[rank] = nullptr; }
            }
        }
        bool bcOk = true;
        const size_t bcBufBytes = kCustomBcastFrameBytes * 3;
        for (int rank = 0; rank < 4 && bcOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(bcBufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArBcastFlag4));
            if (!b || !f ||
                cudaMemset(b, 0, bcBufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArBcastFlag4)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                bcOk = false;
                break;
            }
            state.bcastPtrs.buf[rank] = static_cast<char *>(b);
            state.bcastFlags.flag[rank] = static_cast<CustomArBcastFlag4 *>(f);
        }
        if (bcOk) {
            state.bcastReady = true;
        } else {
            for (int rank = 0; rank < 4; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.bcastPtrs.buf[rank]) { FastllmCudaFree(state.bcastPtrs.buf[rank]); state.bcastPtrs.buf[rank] = nullptr; }
                if (state.bcastFlags.flag[rank]) { FastllmCudaFree(state.bcastFlags.flag[rank]); state.bcastFlags.flag[rank] = nullptr; }
            }
        }
    }
    if (ok && devices.size() == 5) {
        bool p165Ok = true;
        const size_t p165BufBytes = kPush16B5FrameBytes * 3;
        for (int rank = 0; rank < 5 && p165Ok; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(p165BufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush16BFlag5));
            if (!b || !f ||
                cudaMemset(b, 0, p165BufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush16BFlag5)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                p165Ok = false;
                break;
            }
            state.push16B5Ptrs.buf[rank] = static_cast<char *>(b);
            state.push16B5Flags.flag[rank] = static_cast<CustomArPush16BFlag5 *>(f);
        }
        if (p165Ok) {
            state.push16B5Ready = true;
        } else {
            for (int rank = 0; rank < 5; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.push16B5Ptrs.buf[rank]) { FastllmCudaFree(state.push16B5Ptrs.buf[rank]); state.push16B5Ptrs.buf[rank] = nullptr; }
                if (state.push16B5Flags.flag[rank]) { FastllmCudaFree(state.push16B5Flags.flag[rank]); state.push16B5Flags.flag[rank] = nullptr; }
            }
        }
        bool scOk = true;
        FastllmCudaSetDevice(devices[4]);
        void *scBuf = FastllmCudaMalloc(3 * kCustomScatter4to1FrameBytes);
        void *scRouteBuf = FastllmCudaMalloc(3 * kCustomScatter4to1RouteFrameBytes);
        if (!scBuf || !scRouteBuf ||
            cudaMemset(scBuf, 0, 3 * kCustomScatter4to1FrameBytes) != cudaSuccess ||
            cudaMemset(scRouteBuf, 0, 3 * kCustomScatter4to1RouteFrameBytes) != cudaSuccess) {
            cudaGetLastError();
            if (scBuf) FastllmCudaFree(scBuf);
            if (scRouteBuf) FastllmCudaFree(scRouteBuf);
            scBuf = nullptr;
            scRouteBuf = nullptr;
            scOk = false;
        } else {
            state.scatter4to1Buf = static_cast<char *>(scBuf);
            state.scatter4to1RouteBuf = static_cast<char *>(scRouteBuf);
        }
        for (int rank = 0; rank < 5 && scOk; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *sf = FastllmCudaMalloc(sizeof(CustomArScatter4to1Flag));
            if (!sf || cudaMemset(sf, 0, sizeof(CustomArScatter4to1Flag)) != cudaSuccess) {
                cudaGetLastError();
                if (sf) FastllmCudaFree(sf);
                scOk = false;
                break;
            }
            state.scatter4to1Flags[rank] = static_cast<CustomArScatter4to1Flag *>(sf);
        }
        if (scOk) {
            state.scatter4to1Ready = true;
        } else {
            if (state.scatter4to1Buf) {
                FastllmCudaSetDevice(devices[4]);
                FastllmCudaFree(state.scatter4to1Buf);
                state.scatter4to1Buf = nullptr;
            }
            if (state.scatter4to1RouteBuf) {
                FastllmCudaSetDevice(devices[4]);
                FastllmCudaFree(state.scatter4to1RouteBuf);
                state.scatter4to1RouteBuf = nullptr;
            }
            for (int rank = 0; rank < 5; ++rank) {
                if (state.scatter4to1Flags[rank]) {
                    FastllmCudaSetDevice(devices[rank]);
                    FastllmCudaFree(state.scatter4to1Flags[rank]);
                    state.scatter4to1Flags[rank] = nullptr;
                }
            }
        }
        bool p2s5Ok = true;
        const size_t p2s5BufBytes = kPush2S5FrameBytes * 4;
        for (int rank = 0; rank < 5 && p2s5Ok; ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            void *b = FastllmCudaMalloc(p2s5BufBytes);
            void *f = FastllmCudaMalloc(sizeof(CustomArPush2SFlag5));
            if (!b || !f ||
                cudaMemset(b, 0, p2s5BufBytes) != cudaSuccess ||
                cudaMemset(f, 0, sizeof(CustomArPush2SFlag5)) != cudaSuccess) {
                cudaGetLastError();
                if (b) FastllmCudaFree(b);
                if (f) FastllmCudaFree(f);
                p2s5Ok = false;
                break;
            }
            state.push2S5Ptrs.buf[rank] = static_cast<char *>(b);
            state.push2S5Flags.flag[rank] = static_cast<CustomArPush2SFlag5 *>(f);
        }
        if (p2s5Ok) {
            state.push2S5Ready = true;
        } else {
            for (int rank = 0; rank < 5; ++rank) {
                FastllmCudaSetDevice(devices[rank]);
                if (state.push2S5Ptrs.buf[rank]) { FastllmCudaFree(state.push2S5Ptrs.buf[rank]); state.push2S5Ptrs.buf[rank] = nullptr; }
                if (state.push2S5Flags.flag[rank]) { FastllmCudaFree(state.push2S5Flags.flag[rank]); state.push2S5Flags.flag[rank] = nullptr; }
            }
        }
        if (!state.push16B5Ready && !state.push2S5Ready) ok = false;
    }
    if (ok) {
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
    }
    if (ok && devices.size() != 5) {
        state.taggedPeer = CustomArTaggedPeer::Create(devices);
        state.swaFusionEnabled = SwaOutputState::Enabled();
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
        state.hopperSignalSlots = kCustomArMaxBlocks;
        for (int id : devices) {
            int sm = 0;
            if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, id) != cudaSuccess) {
                cudaGetLastError();
                sm = 0;
            }
            state.hopperSignalSlots = std::min(state.hopperSignalSlots, sm);
        }
#endif
        state.swaOutput = SwaOutputState::Create(devices, state.swaFusionEnabled);
    }
    FastllmCudaSetDevice(originalDevice);
    if (!ok) {
        state.enabledPaths.store(0, std::memory_order_release);
        state.runtimeEnabled.store(false, std::memory_order_release);
        std::vector<int> failedDevices = state.devices;
        std::vector<CustomArAllocation> failedAllocations =
            DetachCustomArAllocationsLocked(state);
        state.rankByDevice.clear();
        state.devices.clear();
        state.ncclGeneration = 0;
        lock.unlock();
        DrainAndReleaseCustomArAllocations(failedDevices,
                                           failedAllocations);
        lock.lock();
        state.initializing = false;
        state.condition.notify_all();
        lock.unlock();
        std::fprintf(stderr,
                     "[Fastllm] graph-safe custom all-reduce is unavailable; "
                     "falling back to NCCL.\n");
        std::fflush(stderr);
        return false;
    }
    state.initialized = true;
    state.enabledPaths.store(kCustomArAllPaths, std::memory_order_release);
    // Keep the public path disabled while selection exercises the private
    // candidate. Concurrent callers safely retain NCCL until selection ends.
    state.runtimeEnabled.store(false, std::memory_order_release);
    const bool pushAvailable = state.pushAvailable;
    lock.unlock();

    bool policyPublished = false;
    auto publishPolicy = [&](uint32_t enabledPaths) {
        std::lock_guard<std::mutex> publishLock(state.mutex);
        bool valid = !state.resetting && state.initialized &&
            state.devices == devices &&
            state.ncclGeneration == ncclGeneration &&
            ncclGeneration == FastllmGetNcclGeneration();
        if (valid) {
            state.enabledPaths.store(enabledPaths, std::memory_order_release);
            state.runtimeEnabled.store(enabledPaths != 0,
                                       std::memory_order_release);
        } else {
            state.enabledPaths.store(0, std::memory_order_release);
            state.runtimeEnabled.store(false, std::memory_order_release);
        }
        policyPublished = valid;
        state.initializing = false;
        state.condition.notify_all();
        return valid && enabledPaths != 0;
    };

    if (mode == CustomArEnableMode::Forced || devices.size() == 5) {
        bool enabled = publishPolicy(kCustomArAllPaths);
        if (!enabled) {
            return false;
        }
        std::fprintf(stderr,
                     "[Fastllm] graph-safe custom all-reduce %s "
                     "for %zu GPUs%s.\n",
                     devices.size() == 5 ? "5-GPU Push16B enabled" : "force-enabled",
                     devices.size(),
                     pushAvailable
                         ? "; TP=2 fused push path enabled" : "");
        std::fflush(stderr);
        return true;
    }

    uint32_t enabledPaths = SelectCustomArPaths(state, autoMode);
    bool enabled = publishPolicy(enabledPaths);
    if (!policyPublished) {
        return false;
    }
    if (enabledPaths == 0) {
        std::fprintf(stderr,
                     "[Fastllm] custom all-reduce %s mode retained NCCL "
                     "for every tested path.\n", autoMode ? "auto" : "prefer");
    } else {
        int selectedPathCount = 0;
        for (uint32_t bit = 1; bit <= kCustomArFloatLargePath; bit <<= 1) {
            selectedPathCount += (enabledPaths & bit) != 0 ? 1 : 0;
        }
        std::fprintf(stderr,
                     "[Fastllm] custom all-reduce %s for %zu GPUs "
                     "(%d of 6 dtype/message paths).\n",
                     autoMode ? "auto-selected" : "preferred",
                     devices.size(), selectedPathCount);
    }
    std::fflush(stderr);
    return enabled;
}

bool FastllmCudaCustomAllReduce(void *data, void *dest, int count,
                                int dataType, int deviceId) {
    return RunCustomArCandidate(data, dest, count, dataType, deviceId, true);
}

bool FastllmCudaCustomBroadcastFp32(const void *send, void *recv, int count, int device) {
    if (FastllmCudaRuntimeArch() != 75) return false;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, size_t(count) * sizeof(float), fastllm::FLOAT32, device, true, rank) ||
        !state.taggedPeer || !state.taggedPeer->TryBroadcastFp32(send, recv, count, rank)) return false;
    // Never retry with NCCL once either rank has submitted a tagged collective.
    if (cudaPeekAtLastError() != cudaSuccess) FastllmCudaSetThreadError();
    return true;
}

// Fast device-only staged 4-GPU FP16 Push16B AllReduce: zero pointer registration,
// zero host barriers, zero D2D staging memcpy. Used by eager small-batch TP4 steps (e.g. MTP draft).
bool FastllmCudaCustomPushAllReduce4(void *data, void *dest, int count,
                                     int dataType, int deviceId) {
    if (dataType != fastllm::DataType::FLOAT16 || count <= 0 || count > 327680 || (count & 7) != 0 ||
        size_t(count) * 2 > CustomArEffectiveMaxBytes()) {
        return false;
    }
    if (!data || !dest || (((uintptr_t)data | (uintptr_t)dest) & 15u) != 0) {
        return false;
    }
    static const bool allowPush16B = []() {
        const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
        return !(e && e[0] == '1');
    }();
    if (!allowPush16B) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized) return false;
    const size_t nr = state.devices.size();
    if (nr != 4 && nr != 5) return false;
    int rank = -1;
    for (int i = 0; i < (int)nr; ++i) {
        if (state.devices[i] == deviceId) {
            rank = i;
            break;
        }
    }
    if (rank < 0) return false;
    const int packedCount = count / 8;
    static const size_t push2SMinBytes = []() -> size_t {
        const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
        if (dis && dis[0] == '0') return SIZE_MAX;
        const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
        if (e && e[0] != '\0') {
            long long v = std::atoll(e);
            if (v >= 0) return size_t(v);
        }
        return 65536ULL;
    }();
    if (nr == 4) {
        if (!state.push16BReady) return false;
        const bool use2S = state.push2SReady && (packedCount & 3) == 0 && size_t(count) * 2 >= push2SMinBytes;
        if (!use2S && count > 163840) return false;
        if (use2S) {
            FastllmCustomPush16B2StageFp16Kernel4<false><<<dim3(kPush2SBlocks, 3), 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(data),
                reinterpret_cast<half *>(dest),
                state.push2SPtrs.buf[rank],
                state.push2SFlags,
                state.push2SFlags.flag[rank],
                packedCount >> 2, rank, state.push2SPtrs);
        } else {
            const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
            FastllmCustomPush16BFp16Kernel4<<<pushGrid, 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(data),
                reinterpret_cast<half *>(dest),
                state.push16BPtrs.buf[rank],
                state.push16BFlags,
                state.push16BFlags.flag[rank],
                packedCount, rank, state.push16BPtrs);
        }
    } else {
        const bool use2S5 = state.push2S5Ready && (packedCount % 5) == 0 && size_t(count) * 2 >= push2SMinBytes;
        if (!use2S5 && (!state.push16B5Ready || count > 32768)) return false;
        if (use2S5) {
            FastllmCustomPush16B2StageFp16Kernel5<false><<<dim3(kPush2S5Blocks, 4), 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(data),
                reinterpret_cast<half *>(dest),
                state.push2S5Ptrs.buf[rank],
                state.push2S5Flags,
                state.push2S5Flags.flag[rank],
                packedCount / 5, rank, state.push2S5Ptrs);
        } else {
            const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
            FastllmCustomPush16BFp16Kernel5<false><<<pushGrid, 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(data),
                reinterpret_cast<half *>(dest),
                state.push16B5Ptrs.buf[rank],
                state.push16B5Flags,
                state.push16B5Flags.flag[rank],
                packedCount, rank, state.push16B5Ptrs);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushAllReduceAdd4Ready(int count, int dataType, int deviceId) {
    static const bool allowFuseAdd = []() {
        const char *e = std::getenv("FASTLLM_PUSH16B_FUSE_ADD");
        return !(e && e[0] == '0');
    }();
    static const bool allowPush16B = []() {
        const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
        return !(e && e[0] == '1');
    }();
    static const size_t push2SMinBytes = []() -> size_t {
        const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
        if (dis && dis[0] == '0') return SIZE_MAX;
        const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
        if (e && e[0] != '\0') {
            long long v = std::atoll(e);
            if (v >= 0) return size_t(v);
        }
        return 65536ULL;
    }();
    if (!allowFuseAdd || !allowPush16B || dataType != fastllm::DataType::FLOAT16 ||
        count <= 0 || count > 327680 || (count & 7) != 0) {
        return false;
    }
    const size_t bytes = size_t(count) * 2;
    if (bytes > CustomArEffectiveMaxBytes()) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized) return false;
    const size_t nr = state.devices.size();
    if (nr == 4) {
        if (!state.push2SReady || (count & 31) != 0 || bytes < push2SMinBytes) return false;
    } else if (nr == 5) {
        const int packedCount = count / 8;
        const bool use2S5 = state.push2S5Ready && (packedCount % 5) == 0 && bytes >= push2SMinBytes;
        const bool use1S5 = state.push16B5Ready && count <= 32768;
        if (!use2S5 && !use1S5) return false;
    } else {
        return false;
    }
    for (int i = 0; i < (int)nr; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPushAllReduceAdd4(void *partial, void *residualInOut, int count,
                                        int dataType, int deviceId) {
    if (!partial || !residualInOut || partial == residualInOut ||
        (((uintptr_t)partial | (uintptr_t)residualInOut) & 15u) != 0 ||
        !FastllmCudaCustomPushAllReduceAdd4Ready(count, dataType, deviceId)) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    int rank = -1;
    for (int i = 0; i < (int)nr; ++i) {
        if (state.devices[i] == deviceId) {
            rank = i;
            break;
        }
    }
    if (rank < 0) return false;
    const int packedCount = count / 8;
    if (nr == 4) {
        FastllmCustomPush16B2StageFp16Kernel4<true><<<dim3(kPush2SBlocks, 3), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(partial),
            reinterpret_cast<half *>(residualInOut),
            state.push2SPtrs.buf[rank],
            state.push2SFlags,
            state.push2SFlags.flag[rank],
            packedCount >> 2, rank, state.push2SPtrs,
            reinterpret_cast<const half *>(residualInOut));
    } else {
        static const size_t push2SMinBytes = []() -> size_t {
            const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
            if (dis && dis[0] == '0') return SIZE_MAX;
            const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
            if (e && e[0] != '\0') {
                long long v = std::atoll(e);
                if (v >= 0) return size_t(v);
            }
            return 65536ULL;
        }();
        const bool use2S5 = state.push2S5Ready && (packedCount % 5) == 0 && size_t(count) * 2 >= push2SMinBytes;
        if (use2S5) {
            FastllmCustomPush16B2StageFp16Kernel5<true><<<dim3(kPush2S5Blocks, 4), 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(partial),
                reinterpret_cast<half *>(residualInOut),
                state.push2S5Ptrs.buf[rank],
                state.push2S5Flags,
                state.push2S5Flags.flag[rank],
                packedCount / 5, rank, state.push2S5Ptrs,
                reinterpret_cast<const half *>(residualInOut));
        } else {
            const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
            FastllmCustomPush16BFp16Kernel5<true><<<pushGrid, 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(partial),
                reinterpret_cast<half *>(residualInOut),
                state.push16B5Ptrs.buf[rank],
                state.push16B5Flags,
                state.push16B5Flags.flag[rank],
                packedCount, rank, state.push16B5Ptrs,
                reinterpret_cast<const half *>(residualInOut));
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushAllReduceAttn4(void *data, void *dest, int count,
                                         int dataType, int deviceId) {
    if (dataType != fastllm::DataType::FLOAT16 || count <= 0 || count > 327680 || (count & 7) != 0 ||
        size_t(count) * 2 > CustomArEffectiveMaxBytes()) {
        return false;
    }
    if (!data || !dest || (((uintptr_t)data | (uintptr_t)dest) & 15u) != 0) {
        return false;
    }
    static const bool allowPush16B = []() {
        const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
        return !(e && e[0] == '1');
    }();
    if (!allowPush16B) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || (nr != 4 && nr != 5) || !state.push16BReady) return false;
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) {
            rank = i;
            break;
        }
    }
    if (rank < 0) return false;
    const int packedCount = count / 8;
    static const size_t push2SMinBytes = []() -> size_t {
        const char *dis = std::getenv("FASTLLM_PUSH16B_2STAGE");
        if (dis && dis[0] == '0') return SIZE_MAX;
        const char *e = std::getenv("FASTLLM_PUSH16B_2STAGE_MIN_BYTES");
        if (e && e[0] != '\0') {
            long long v = std::atoll(e);
            if (v >= 0) return size_t(v);
        }
        return 65536ULL;
    }();
    const bool use2S = state.push2SReady && (packedCount & 3) == 0 && size_t(count) * 2 >= push2SMinBytes;
    if (!use2S && count > 163840) return false;
    if (use2S) {
        FastllmCustomPush16B2StageFp16Kernel4<false><<<dim3(kPush2SBlocks, 3), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(data),
            reinterpret_cast<half *>(dest),
            state.push2SPtrs.buf[rank],
            state.push2SFlags,
            state.push2SFlags.flag[rank],
            packedCount >> 2, rank, state.push2SPtrs);
    } else {
        const int pushGrid = std::max(1, std::min(16, (packedCount + 255) / 256));
        FastllmCustomPush16BFp16Kernel4<<<pushGrid, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(data),
            reinterpret_cast<half *>(dest),
            state.push16BPtrs.buf[rank],
            state.push16BFlags,
            state.push16BFlags.flag[rank],
            packedCount, rank, state.push16BPtrs);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

static int CustomCombine2SMinRows() {
    static const int val = []() {
        const char *e = std::getenv("FASTLLM_SM75_AR_COMBINE_2S_MIN_ROWS");
        if (e && e[0] != '\0') return std::atoi(e);
        return 16;
    }();
    return val;
}

static int CustomCombine2SMinRows5to4() {
    static const int val = []() {
        const char *e = std::getenv("FASTLLM_SM75_AR_COMBINE_2S_MIN_ROWS_5TO4");
        if (e && e[0] != '\0') return std::atoi(e);
        return 8;
    }();
    return val;
}

bool FastllmCudaCustomPush16BReady4(int deviceId) {
    static const bool allowPush16B = []() {
        const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
        return !(e && e[0] == '1');
    }();
    static const bool allowFuse = []() {
        const char *e = std::getenv("FASTLLM_ENABLE_FUSED_PUSH16B_NORM");
        return !(e && e[0] == '0');
    }();
    if (!allowPush16B || !allowFuse) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.combinePushReady || (nr != 4 && nr != 5)) return false;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPush16BReady5to4(int deviceId) {
    static const bool allowPush16B = []() {
        const char *e = std::getenv("FASTLLM_DISABLE_PUSH16B_AR");
        return !(e && e[0] == '1');
    }();
    static const bool allowFuse = []() {
        const char *e = std::getenv("FASTLLM_ENABLE_FUSED_PUSH16B_NORM");
        return !(e && e[0] == '0');
    }();
    if (!allowPush16B || !allowFuse) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.combinePushReady || !state.scatter4to1Ready ||
        !state.rank4CombineStepFlag || state.devices.size() != 5) {
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPush16BCombineRmsNorm4(
        const void *blockIn, const void *hyperInput, const void *injection,
        const void *normWeight, void *residualOut, void *normalizedOut,
        void *normalizedHalfOut, int rows, int groups, int groupChannels,
        float eps, int shardRank, int deviceId) {
    if (!blockIn || !hyperInput || !injection || !normWeight || !residualOut ||
        (!normalizedOut && !(normalizedHalfOut && shardRank < 0)) ||
        rows <= 0 || rows > 64 || groups != 4 || groupChannels != 2048 ||
        (shardRank >= 0 && shardRank >= 4)) {
        return false;
    }
    if ((((uintptr_t)blockIn | (uintptr_t)hyperInput | (uintptr_t)normWeight |
          (uintptr_t)residualOut | (uintptr_t)normalizedOut | (uintptr_t)normalizedHalfOut) & 15u) != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.combinePushReady || (nr != 4 && nr != 5)) return false;
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int rA = (rank + 1) & 3;
    const int rB = (rank + 2) & 3;
    const int rC = (rank + 3) & 3;
    static const bool usePar3Push = []() {
        const char *e = std::getenv("FASTLLM_SM75_AR_PAR3_PUSH");
        return !(e && e[0] == '0');
    }();
    const int combine2SMinRows = CustomCombine2SMinRows();
    const int gridRowsSafe = std::min(rows, 12); // 4 * 12 = 48 <= 56 SMs (100% deadlock-free!)
    if (usePar3Push && rows >= combine2SMinRows) {
        FastllmCustomPush16BFp16CombineRmsNorm2SPar3Kernel4<false><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            reinterpret_cast<const float *>(hyperInput),
            reinterpret_cast<const float *>(injection),
            reinterpret_cast<const float *>(normWeight),
            reinterpret_cast<float *>(residualOut),
            reinterpret_cast<float *>(normalizedOut),
            reinterpret_cast<half *>(normalizedHalfOut),
            eps, shardRank,
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    } else if (usePar3Push) {
        FastllmCustomPush16BFp16CombineRmsNormPar3Kernel4<false><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            reinterpret_cast<const float *>(hyperInput),
            reinterpret_cast<const float *>(injection),
            reinterpret_cast<const float *>(normWeight),
            reinterpret_cast<float *>(residualOut),
            reinterpret_cast<float *>(normalizedOut),
            reinterpret_cast<half *>(normalizedHalfOut),
            eps, shardRank,
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    } else {
        FastllmCustomPush16BFp16CombineRmsNormKernel4<<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            reinterpret_cast<const float *>(hyperInput),
            reinterpret_cast<const float *>(injection),
            reinterpret_cast<const float *>(normWeight),
            reinterpret_cast<float *>(residualOut),
            reinterpret_cast<float *>(normalizedOut),
            reinterpret_cast<half *>(normalizedHalfOut),
            eps, shardRank,
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPush16BCombineRmsNorm5to4(
        const void *blockIn, const void *hyperInput, const void *injection,
        const void *normWeight, void *residualOut, void *normalizedOut,
        void *normalizedHalfOut, int rows, int groups, int groupChannels,
        float eps, int shardRank, int deviceId) {
    if (!blockIn || !hyperInput || !injection || !normWeight || !residualOut ||
        (!normalizedOut && !(normalizedHalfOut && shardRank < 0)) ||
        rows <= 0 || rows > 64 || groups != 4 || groupChannels != 2048 ||
        (shardRank >= 0 && shardRank >= 4)) {
        return false;
    }
    if ((((uintptr_t)blockIn | (uintptr_t)hyperInput | (uintptr_t)normWeight |
          (uintptr_t)residualOut | (uintptr_t)normalizedOut | (uintptr_t)normalizedHalfOut) & 15u) != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.combinePushReady || !state.rank4CombineStepFlag ||
        state.devices.size() != 5) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int rA = (rank + 1) & 3;
    const int rB = (rank + 2) & 3;
    const int rC = (rank + 3) & 3;
    const int combine2SMinRows = CustomCombine2SMinRows5to4();
    const int gridRowsSafe = std::min(rows, 12);
    if (rows >= combine2SMinRows) {
        FastllmCustomPush16BFp16CombineRmsNorm2SPar3Kernel4<true><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            reinterpret_cast<const float *>(hyperInput),
            reinterpret_cast<const float *>(injection),
            reinterpret_cast<const float *>(normWeight),
            reinterpret_cast<float *>(residualOut),
            reinterpret_cast<float *>(normalizedOut),
            reinterpret_cast<half *>(normalizedHalfOut),
            eps, shardRank,
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    } else {
        FastllmCustomPush16BFp16CombineRmsNormPar3Kernel4<true><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            reinterpret_cast<const float *>(hyperInput),
            reinterpret_cast<const float *>(injection),
            reinterpret_cast<const float *>(normWeight),
            reinterpret_cast<float *>(residualOut),
            reinterpret_cast<float *>(normalizedOut),
            reinterpret_cast<half *>(normalizedHalfOut),
            eps, shardRank,
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPush16BMoeReduce5to4(void *blockInOut, int rows, int deviceId) {
    if (!blockInOut || rows <= 0 || rows > 64 || ((uintptr_t)blockInOut & 15u) != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.combinePushReady || !state.rank4CombineStepFlag ||
        state.devices.size() != 5) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int rA = (rank + 1) & 3;
    const int rB = (rank + 2) & 3;
    const int rC = (rank + 3) & 3;
    const int combine2SMinRows = CustomCombine2SMinRows5to4();
    const int gridRowsSafe = std::min(rows, 12);
    if (rows >= combine2SMinRows) {
        FastllmCustomPush16BFp16MoeReduce5to4Kernel<true><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<half *>(blockInOut),
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    } else {
        FastllmCustomPush16BFp16MoeReduce5to4Kernel<false><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<half *>(blockInOut),
            state.combinePushPtrs.buf[rank],
            state.combinePushPtrs.buf[rA],
            state.combinePushPtrs.buf[rB],
            state.combinePushPtrs.buf[rC],
            state.combinePushFlags.flag[rA],
            state.combinePushFlags.flag[rB],
            state.combinePushFlags.flag[rC],
            state.combinePushFlags.flag[rank],
            rank, rows, state.combinePushFrameBytes);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaSplitPlaneAddFp16(void *dst, const void *src, size_t count) {
    if (!dst || !src || count == 0 || (count & 1u) != 0) return false;
    const size_t pairs = count >> 1;
    const int threads = 256;
    const int blocks = int((pairs + threads - 1) / threads);
    FastllmSplitPlaneAddFp16Kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        reinterpret_cast<half2 *>(dst), reinterpret_cast<const half2 *>(src), pairs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPush16BMoeRank4(const void *blockIn, int rows, int deviceId) {
    if (!blockIn || rows <= 0 || rows > 64 || ((uintptr_t)blockIn & 15u) != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.combinePushReady || !state.rank4CombineStepFlag ||
        state.devices.size() != 5 || state.devices[4] != deviceId) {
        return false;
    }
    const int combine2SMinRows = CustomCombine2SMinRows5to4();
    const int gridRowsSafe = std::min(rows, 12);
    if (rows >= combine2SMinRows) {
        FastllmCustomPush16BMoeRank4Kernel<true><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            state.combinePushPtrs,
            state.combinePushFlags,
            state.rank4CombineStepFlag,
            rows, state.combinePushFrameBytes);
    } else {
        FastllmCustomPush16BMoeRank4Kernel<false><<<dim3(4, gridRowsSafe), 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const half *>(blockIn),
            state.combinePushPtrs,
            state.combinePushFlags,
            state.rank4CombineStepFlag,
            rows, state.combinePushFrameBytes);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomScatter4to1(const void *src, void *dstRank4, int rows, int cols,
                                  int dataType, int deviceId) {
    if (rows <= 0 || rows > 64 || cols <= 0) return false;
    const size_t elemBytes = CustomArTypeBytes(dataType);
    if (elemBytes == 0) return false;
    const size_t rowBytes = size_t(cols) * elemBytes;
    if ((rowBytes & 63u) != 0 || size_t(rows) * rowBytes > kCustomScatter4to1FrameBytes) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.scatter4to1Ready || state.devices.size() != 5) return false;
    int rank = -1;
    for (int i = 0; i < 5; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int rowVecs = int(rowBytes >> 4);
    const int gridBlocks = std::min(rows, 16);
    if (rank < 4) {
        if (!src || ((uintptr_t)src & 15u) != 0) return false;
        FastllmCustomScatter4to1PushKernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint4 *>(src),
            state.scatter4to1Buf,
            state.scatter4to1Flags[4],
            state.scatter4to1Flags[rank],
            rows, rowVecs, rank);
    } else {
        if (!dstRank4 || ((uintptr_t)dstRank4 & 15u) != 0) return false;
        FastllmCustomScatter4to1RecvKernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<uint4 *>(dstRank4),
            state.scatter4to1Buf,
            state.scatter4to1Flags[4],
            rows, rowVecs);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomScatter4to1Fp32ToFp16(const void *srcFp32, void *dstRank4Fp16,
                                           int rows, int cols, int deviceId) {
    if (rows <= 0 || rows > 64 || cols <= 0 || (cols & 31) != 0) return false;
    const size_t rowFp16Bytes = size_t(cols) * 2;
    if (size_t(rows) * rowFp16Bytes > kCustomScatter4to1FrameBytes) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.scatter4to1Ready || state.devices.size() != 5) return false;
    int rank = -1;
    for (int i = 0; i < 5; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int rowFp16Vecs = int(rowFp16Bytes >> 4);
    const int gridBlocks = std::min(rows, 16);
    if (rank < 4) {
        if (!srcFp32 || ((uintptr_t)srcFp32 & 15u) != 0) return false;
        FastllmCustomScatter4to1PushFp32ToFp16Kernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float4 *>(srcFp32),
            state.scatter4to1Buf,
            state.scatter4to1Flags[4],
            state.scatter4to1Flags[rank],
            rows, rowFp16Vecs, rank);
    } else {
        if (!dstRank4Fp16 || ((uintptr_t)dstRank4Fp16 & 15u) != 0) return false;
        FastllmCustomScatter4to1RecvKernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<uint4 *>(dstRank4Fp16),
            state.scatter4to1Buf,
            state.scatter4to1Flags[4],
            rows, rowFp16Vecs);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushRoute0to4(const void *idxSrc, const void *scoreSrc,
                                    void *idxDstRank4, void *scoreDstRank4,
                                    int rows, int deviceId) {
    if (rows <= 0 || rows > 64) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.scatter4to1Ready || !state.scatter4to1RouteBuf ||
        state.devices.size() != 5) {
        return false;
    }
    const int vecs = rows * 2; // rows * 8 * 4B / 16B = rows * 2 <= 128
    if (deviceId == state.devices[0]) {
        if (!idxSrc || !scoreSrc || (((uintptr_t)idxSrc | (uintptr_t)scoreSrc) & 15u) != 0) return false;
        FastllmCustomPushRoute0to4PushKernel<<<1, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint4 *>(idxSrc),
            reinterpret_cast<const uint4 *>(scoreSrc),
            state.scatter4to1RouteBuf,
            state.scatter4to1Flags[4],
            state.scatter4to1Flags[0],
            vecs);
    } else if (deviceId == state.devices[4]) {
        if (!idxDstRank4 || !scoreDstRank4 ||
            (((uintptr_t)idxDstRank4 | (uintptr_t)scoreDstRank4) & 15u) != 0) return false;
        FastllmCustomPushRoute0to4RecvKernel<<<1, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<uint4 *>(idxDstRank4),
            reinterpret_cast<uint4 *>(scoreDstRank4),
            state.scatter4to1RouteBuf,
            state.scatter4to1Flags[4],
            vecs);
    } else {
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushHcAct4(const void *packedPartial, void *lowRankOut, void *injectOut,
                                 int rows, int rankDim, int groups, int deviceId) {
    if (!packedPartial || !lowRankOut || rows <= 0 || rows > 12 || rankDim != 256 || groups != 4) {
        return false;
    }
    if ((((uintptr_t)packedPartial | (uintptr_t)lowRankOut | (uintptr_t)injectOut) & 15u) != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.hcPushReady || (nr != 4 && nr != 5)) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    FastllmCustomPush16BHcActKernel4<<<1, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const float *>(packedPartial),
        reinterpret_cast<float *>(lowRankOut),
        reinterpret_cast<float *>(injectOut),
        state.hcPushPtrs.buf[rank],
        state.hcPushFlags,
        state.hcPushFlags.flag[rank],
        rows, 1.0f / float(groups), rank, state.hcPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushAllGather4(const void *localIn, void *fullOut,
                                     int rows, int localCols, int dataType, int deviceId) {
    if (!localIn || !fullOut || rows <= 0 || localCols <= 0) return false;
    const int elemBytes = (dataType == fastllm::DataType::FLOAT16) ? 2
                        : (dataType == fastllm::DataType::FLOAT32 ? 4 : 0);
    if (elemBytes == 0) return false;
    const int rowBytes = localCols * elemBytes;
    if ((rowBytes & 15) != 0) return false;
    const int localVecs = rowBytes / 16;
    if (rows * localVecs > 1024) return false;
    if ((((uintptr_t)localIn | (uintptr_t)fullOut) & 15u) != 0) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.hcPushReady || (nr != 4 && nr != 5)) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    FastllmCustomPush16BAllGatherKernel4<<<1, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(localIn),
        reinterpret_cast<uint4 *>(fullOut),
        state.hcPushPtrs.buf[rank],
        state.hcPushFlags,
        state.hcPushFlags.flag[rank],
        rows, localVecs, rank, state.hcPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushTop1Merge5Ready(int deviceId) {
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.push16B5Ready || state.devices.size() != 5) {
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPushFastTop1Verify5(const float *logits, int width, int vocabOffset, int rows,
                                          void *partialsBuf, void *outTokenIds, int deviceId,
                                          void *outTokenFloats) {
    if (!logits || !partialsBuf || !outTokenIds || width <= 0 || rows <= 0 || rows > 64) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.push16B5Ready || state.devices.size() != 5) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 5; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int numChunks = std::max(1, std::min(32, 56 / rows));
    FastllmSm75LogitsTop1PartialKernel<<<dim3(numChunks, rows), 256, 0, cudaStreamPerThread>>>(
        logits, width, numChunks, reinterpret_cast<uint2 *>(partialsBuf));
    FastllmCustomPushFastTop1MergeMultiRowKernel5<<<1, 64, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint2 *>(partialsBuf), numChunks, vocabOffset, rows,
        reinterpret_cast<int32_t *>(outTokenIds),
        reinterpret_cast<float *>(outTokenFloats),
        state.push16B5Ptrs.buf[rank],
        state.push16B5Ptrs,
        state.push16B5Flags,
        state.push16B5Flags.flag[rank],
        rank);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushTop1Merge4Ready(int deviceId) {
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.hcPushReady || state.devices.size() != 4) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPushTop1Merge4(const void *localTop2, int vocabOffset,
                                     void *outTokenId, void *outTokenFloat,
                                     int deviceId) {
    if (!localTop2 || (!outTokenId && !outTokenFloat)) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.hcPushReady || state.devices.size() != 4) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    FastllmCustomPushTop1MergeKernel4<<<1, 32, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const float *>(localTop2), vocabOffset,
        reinterpret_cast<int32_t *>(outTokenId),
        reinterpret_cast<float *>(outTokenFloat),
        state.hcPushPtrs.buf[rank],
        state.hcPushFlags,
        state.hcPushFlags.flag[rank],
        rank, state.hcPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushFastTop1Verify4(const float *logits, int width, int vocabOffset, int rows,
                                          void *partialsBuf, void *outTokenIds, int deviceId,
                                          void *outTokenFloats) {
    if (!logits || !partialsBuf || !outTokenIds || width <= 0 || rows <= 0 || rows > 64) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.hcPushReady || state.devices.size() != 4) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int numChunks = std::max(1, std::min(32, 56 / rows));
    const int rA = (rank + 1) & 3;
    const int rB = (rank + 2) & 3;
    const int rC = (rank + 3) & 3;
    FastllmSm75LogitsTop1PartialKernel<<<dim3(numChunks, rows), 256, 0, cudaStreamPerThread>>>(
        logits, width, numChunks, reinterpret_cast<uint2 *>(partialsBuf));
    FastllmCustomPushFastTop1MergeMultiRowKernel4<<<1, 64, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint2 *>(partialsBuf), numChunks, vocabOffset, rows,
        reinterpret_cast<int32_t *>(outTokenIds),
        reinterpret_cast<float *>(outTokenFloats),
        state.hcPushPtrs.buf[rank],
        state.hcPushPtrs.buf[rA], state.hcPushPtrs.buf[rB], state.hcPushPtrs.buf[rC],
        state.hcPushFlags.flag[rA], state.hcPushFlags.flag[rB], state.hcPushFlags.flag[rC],
        state.hcPushFlags.flag[rank], rank);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushSampleMerge4(const void *localPartial16B, const void *ctrlDevice,
                                       void *outTokenId, void *outTokenFloat,
                                       int deviceId) {
    if (!localPartial16B || !ctrlDevice || (!outTokenId && !outTokenFloat)) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.hcPushReady || state.devices.size() != 4) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    FastllmCustomPushSampleMergeKernel4<<<1, 32, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(localPartial16B),
        reinterpret_cast<const CustomArSampleCtrl *>(ctrlDevice),
        reinterpret_cast<int32_t *>(outTokenId),
        reinterpret_cast<float *>(outTokenFloat),
        state.hcPushPtrs.buf[rank],
        state.hcPushFlags,
        state.hcPushFlags.flag[rank],
        rank, state.hcPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPushTop64SampleMerge4(
        const void *localTop64, int vocabOffset, const void *ctrlDevice,
        void *outTokenId, void *outTokenFloat, int deviceId, int rows) {
    if (!localTop64 || !ctrlDevice || (!outTokenId && !outTokenFloat) || rows < 1 || rows > 16) return false;
    CustomArState &state = GetCustomArState();
    if (!state.initialized || !state.hcPushReady || state.devices.size() != 4) {
        return false;
    }
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    static const uint64_t sSeed = []() {
        std::random_device rd;
        return (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ 0xd2b74407b1ce6e93ULL;
    }();
    if (rows == 1) {
        FastllmCustomPushTop64SampleMergeKernel4<<<1, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint2 *>(localTop64), vocabOffset,
            reinterpret_cast<const CustomArSparseSampleCtrl *>(ctrlDevice),
            reinterpret_cast<int32_t *>(outTokenId),
            reinterpret_cast<float *>(outTokenFloat),
            state.hcPushPtrs.buf[rank],
            state.hcPushFlags,
            state.hcPushFlags.flag[rank],
            rank, state.hcPushPtrs, sSeed);
    } else {
        FastllmCustomPushTop64SampleMergeBatchKernel4<<<1, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint2 *>(localTop64), vocabOffset,
            reinterpret_cast<const CustomArSparseSampleCtrl4 *>(ctrlDevice),
            reinterpret_cast<int32_t *>(outTokenId),
            reinterpret_cast<float *>(outTokenFloat),
            state.hcPushPtrs.buf[rank],
            state.hcPushFlags,
            state.hcPushFlags.flag[rank],
            rank, state.hcPushPtrs, sSeed, rows);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPairExchangeQ4Ready(int deviceId) {
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.pairPushReady || (nr != 4 && nr != 5)) return false;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) return true;
    }
    return false;
}

bool FastllmCudaCustomPairExchangeQ4(const void *localQ, void *fullQ, int rows, int deviceId) {
    if (!localQ || !fullQ || rows <= 0 || rows > 120) return false;
    if ((((uintptr_t)localQ | (uintptr_t)fullQ) & 15u) != 0) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.pairPushReady || (nr != 4 && nr != 5)) return false;
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int gridBlocks = std::min(rows, 16);
    FastllmCustomPairExchangeQ4Kernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(localQ),
        reinterpret_cast<uint4 *>(fullQ),
        state.pairPushPtrs.buf[rank],
        state.pairPushFlags,
        state.pairPushFlags.flag[rank],
        rows, rank, state.pairPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomPairMergeOLseGate4(const void *localO, const void *localML,
                                         const void *qgate, void *output, int rows, int deviceId) {
    if (!localO || !localML || !qgate || !output || rows <= 0 || rows > 120) return false;
    if ((((uintptr_t)localO | (uintptr_t)qgate | (uintptr_t)output) & 15u) != 0) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.initialized || !state.pairPushReady || (nr != 4 && nr != 5)) return false;
    int rank = -1;
    for (int i = 0; i < 4; ++i) {
        if (state.devices[i] == deviceId) { rank = i; break; }
    }
    if (rank < 0) return false;
    const int gridBlocks = std::min(rows, 16);
    FastllmCustomPairMergeOLseGate4Kernel<<<gridBlocks, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(localO),
        reinterpret_cast<const float2 *>(localML),
        reinterpret_cast<const uint4 *>(qgate),
        reinterpret_cast<uint4 *>(output),
        state.pairPushPtrs.buf[rank],
        state.pairPushFlags,
        state.pairPushFlags.flag[rank],
        rows, rank, state.pairPushPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

// The consumer lives on the first device. Peers publish their BF16 inputs
// and keep them alive through the final barrier without reading other shards.
bool FastllmCudaCustomReduceOwnerBF16(void *data, int count, int owner, int device) {
    if (count <= 0 || count % 8 || size_t(count) * 2 > CustomArMaxBytes()) return false;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    const int type = fastllm::DataType::BFLOAT16;
    if (!lease.Acquire(state, size_t(count) * 2, type, device, true, rank) ||
        state.devices.size() != 8 || state.devices.front() != owner) return false;
    CustomArPointers pointers{};
    const bool eligible = data && (reinterpret_cast<uintptr_t>(data) % 16 == 0);
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, type, eligible, pointers)) return false;
    const int packed = count / 8;
    const int threads = 128;
    const int blocks = std::min(kCustomArMaxBlocks, (packed + threads - 1) / threads);
    FastllmCustomAllReduceKernel<__nv_bfloat16, 8, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
        pointers, state.allSignals, state.allSignals.signals[rank], static_cast<__nv_bfloat16 *>(data),
        rank, packed, false);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
}

bool FastllmCudaCustomAllReduceWithSpin(void *data, void *dest, int count,
                                      int dataType, int deviceId, int hostSpinMicroseconds) {
    return RunCustomArCandidate(data, dest, count, dataType, deviceId, true, 0,
                                hostSpinMicroseconds);
}

bool FastllmCudaCustomAllReduceRows(void *data, void *dest, int count,
                                    int rowElements, int dataType, int deviceId) {
    if (count <= 0 || rowElements <= 0 || count % rowElements) return false;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    if (bytes <= CustomArMaxBytes())
        return RunCustomArCandidate(data, dest, count, dataType, deviceId, true, rowElements);
    const size_t rowBytes = (size_t)rowElements * typeBytes;
    if (!typeBytes || rowBytes > CustomArMaxBytes() || rowBytes % 16) return false;
    const int chunkElements = (CustomArMaxBytes() / rowBytes) * rowElements;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, rowBytes, dataType, deviceId, true, rank)) return false;
    const bool eligible = data && dest &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    auto at = [typeBytes](void *pointer, int offset) -> void * {
        return pointer ? (uint8_t *)pointer + (size_t)offset * typeBytes : nullptr;
    };
    // Register every chunk before launching any of them. A cold Graph tuple or
    // one misaligned rank must reject the whole operation without modifying an
    // in-place input that the caller may subsequently reduce through fallback.
    std::vector<CustomArPointers> pointers;
    for (int offset = 0; offset < count;) {
        const int size = std::min(chunkElements, count - offset);
        CustomArPointers registered{};
        if (!FindOrRegisterCustomArPointers(state, rank, at(data, offset), size,
                                            dataType, eligible, registered)) return false;
        pointers.push_back(registered);
        offset += size;
    }
    size_t chunk = 0;
    for (int offset = 0; offset < count;) {
        const int size = std::min(chunkElements, count - offset);
        if (!LaunchRegisteredCustomAr(state, pointers[chunk++], at(data, offset),
                at(dest, offset), size, dataType, deviceId, rank, rowElements)) {
            // A CUDA launch error is not a recoverable eligibility miss: earlier
            // chunks may already have written their reductions back in place.
            throw std::runtime_error("chunked custom all-reduce launch failed");
        }
        offset += size;
    }
    return true;
}


// Preserve the original API and its accumulation policy for existing callers.
bool FastllmCudaSwaOutputAddRMSNorm(const fastllm::Data &input,
        fastllm::Data &weight, fastllm::Data &projected,
        fastllm::Data &hidden, const fastllm::Data &normWeight,
        fastllm::Data &normed, float eps, int deviceId,
        const fastllm::Data *routerWeight, fastllm::Data *router, bool orderedProjection) {
    return FastllmCudaSwaOutputAddRMSNormWithProjection(input, weight, projected, hidden,
        normWeight, normed, eps, deviceId, routerWeight, router, orderedProjection, false);
}

bool FastllmCudaSwaOutputAddRMSNormWithProjection(const fastllm::Data &input,
        fastllm::Data &weight, fastllm::Data &projected,
        fastllm::Data &hidden, const fastllm::Data &normWeight,
        fastllm::Data &normed, float eps, int deviceId,
        const fastllm::Data *routerWeight, fastllm::Data *router, bool orderedProjection, bool allowMmaProjection) {
    return FastllmCudaSwaOutputAddRMSNormPrepared(input, weight, projected, hidden,
        normWeight, normed, eps, deviceId, routerWeight, router, orderedProjection, allowMmaProjection, nullptr);
}

// Row-major E4M3 values and the resident FP32 K32 scales owned by this weight.
static const float *SingleRowMxScales(const fastllm::Data &w, int n, int k) {
    if (w.dataType != fastllm::FP8_E4M3 || w.IsRepacked || w.isFake || w.blockK != 1 ||
        w.blockM != 32 || w.scales.size() != size_t(n) * k / 32 || w.extraCudaData.empty())
        return nullptr;
    const auto *scales = static_cast<const float *>(w.extraCudaData[0]);
    return (uintptr_t(scales) & 15) ? nullptr : scales;
}

bool FastllmCudaSwaOutputAddRMSNormPrepared(const fastllm::Data &input,
        fastllm::Data &weight, fastllm::Data &projected,
        fastllm::Data &hidden, const fastllm::Data &normWeight,
        fastllm::Data &normed, float eps, int deviceId,
        const fastllm::Data *routerWeight, fastllm::Data *router, bool orderedProjection, bool allowMmaProjection,
        const FastllmMoePreparedInput *prepared) {
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, 8192, fastllm::BFLOAT16, deviceId, true, rank)) return false;
    if (!state.swaOutput) return false; // A group-wide, immutable initialization result.
    auto tensor = [&](const fastllm::Data &x, int type, size_t count) {
        if (x.dataType != type || x.dataDevice != fastllm::DataDevice::CUDA ||
            x.dataDeviceIds != std::vector<int>{deviceId} || !x.cudaData ||
            (reinterpret_cast<uintptr_t>(x.cudaData) & 15) || x.dims.empty() ||
            x.strides.size() != x.dims.size()) return false;
        size_t stride = 1;
        for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
            if (x.dims[i] <= 0 || x.strides[i] != stride ||
                stride > count / size_t(x.dims[i])) return false;
            stride *= x.dims[i];
        }
        return stride == count;
    };
    auto prepare = [&](fastllm::Data &x) {
        x.dataType = fastllm::BFLOAT16; x.UpdateUnitSize();
        x.Resize(hidden.dims); x.ToDevice(hidden.dataDevice, hidden.dataDeviceIds, false);
        x.Allocate(false);
    };
    auto disjoint = [](const void *a, size_t na, const void *b, size_t nb) {
        uintptr_t x = uintptr_t(a), y = uintptr_t(b);
        return x <= y ? y - x >= na : x - y >= nb;
    };
    int rows = input.dims.empty() || input.dims.back() != 1024 ? 0 : 1;
    for (size_t i = 0; rows && i + 1 < input.dims.size(); ++i) {
        if (input.dims[i] <= 0 || rows > fastllm_swa_output::MaxRows / input.dims[i]) rows = 0;
        else rows *= input.dims[i];
    }
    const size_t elements = size_t(rows) * 4096, bytes = elements * 2;
    const bool rowKernel = rows > 1 || orderedProjection;
    const bool mma = allowMmaProjection && !orderedProjection && rows > 1 &&
        state.swaOutput->RowsMmaSupported();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const bool captureQueryOk = !rowKernel ||
        cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess;
    if (!captureQueryOk) cudaGetLastError();
    const bool mx = weight.dataType == fastllm::FP8_E4M3;
    const float *scales = mx && rows == 1 && !rowKernel && !prepared
        ? SingleRowMxScales(weight, 4096, 1024) : nullptr;
    const bool withRouter = routerWeight && router;
    bool eligible = captureQueryOk && rows > 0 && (!mx || (scales && state.swaOutput->MxOutputSupported())) &&
        (!prepared || (withRouter && state.swaOutput->PreparedRouterSupported(prepared->routed, rows) && prepared->Valid(rows))) && (!rowKernel || state.swaOutput->RowsSupported()) &&
        !hidden.dims.empty() && hidden.dims.back() == 4096 &&
        bool(routerWeight) == bool(router) &&
        (!withRouter || rows == 1 || rows < fastllm::FastllmCudaGetLinearExactBatchThreshold()) &&
        (!withRouter || rowKernel || state.swaOutput->OutputRouterSupported()) &&
        tensor(input, fastllm::BFLOAT16, size_t(rows) * 1024) &&
        tensor(weight, mx ? fastllm::FP8_E4M3 : fastllm::BFLOAT16, 4096 * 1024) &&
        weight.dims == std::vector<int>({4096, 1024}) &&
        // Bias-free BF16 Linear needs no bias cache on an owned weight.
        // Keep the prepared-view requirement for borrowed eight-row GEMM weights.
        (mma || rows != 8 || (!weight.isFake && !weight.cudaDataBorrowed) || weight.extraCudaData.size() >= 2) &&
        tensor(hidden, fastllm::BFLOAT16, elements) &&
        tensor(normWeight, fastllm::FLOAT32, 4096) && std::isfinite(eps) && eps > 0;
    if (withRouter) {
        eligible = eligible && &projected != routerWeight && &normed != routerWeight &&
            tensor(*routerWeight, fastllm::FLOAT32, 256 * 4096) &&
            routerWeight->dims == std::vector<int>({256, 4096});
        for (const fastllm::Data *x : std::initializer_list<const fastllm::Data *>{
                &input, &weight, &hidden, &normWeight, &projected, &normed, routerWeight})
            eligible = eligible && router != x;
        if (router->isFake || router->cudaDataBorrowed)
            eligible = eligible && tensor(*router, fastllm::FLOAT32, size_t(rows) * 256);
    }
    // Validate sources before preparing destinations. In particular, an
    // unsupported input or aliased Data object must not be resized/retagged.
    eligible = eligible && &projected != &normed;
    for (const fastllm::Data *source : std::initializer_list<const fastllm::Data *>{
            &input, &weight, &hidden, &normWeight})
        eligible = eligible && &projected != source && &normed != source;
    for (const fastllm::Data *dest : {&projected, &normed})
        if (dest->isFake || dest->cudaDataBorrowed)
            eligible = eligible && tensor(*dest, fastllm::BFLOAT16, elements);
    if (capture != cudaStreamCaptureStatusNone) {
        // Capture may reuse a registered output with new weights or buffers.
        // Reject collectively before any lazy allocation or GPU write. The
        // ordinary eager path prepares the GEMM on this rank.
        eligible = eligible && tensor(projected, fastllm::BFLOAT16, elements) &&
            tensor(normed, fastllm::BFLOAT16, elements) &&
            (!withRouter || tensor(*router, fastllm::FLOAT32, size_t(rows) * 256)) &&
            (mma || rows != 8 || state.swaOutput->RowsGemmPrepared(rank));
    }
    if (eligible) {
        prepare(projected); prepare(normed);
        if (withRouter) {
            auto dims = hidden.dims; dims.back() = 256;
            router->dataType = fastllm::FLOAT32; router->UpdateUnitSize(); router->Resize(dims);
            router->ToDevice(hidden.dataDevice, hidden.dataDeviceIds, false); router->Allocate(false);
        }
    }
    eligible = eligible && tensor(projected, fastllm::BFLOAT16, elements) &&
        tensor(normed, fastllm::BFLOAT16, elements);
    const void *outputs[] = {projected.cudaData, hidden.cudaData, normed.cudaData};
    for (int i = 0; i < 3; ++i) {
        eligible = eligible && disjoint(outputs[i], bytes, input.cudaData, size_t(rows) * 2048) &&
            disjoint(outputs[i], bytes, weight.cudaData, weight.GetBytes()) &&
            (!scales || disjoint(outputs[i], bytes, scales, 4096 * 1024 / 32 * sizeof(float))) &&
            disjoint(outputs[i], bytes, normWeight.cudaData, 4096 * 4);
        for (int j = 0; j < i; ++j)
            eligible = eligible && disjoint(outputs[i], bytes, outputs[j], bytes);
    }
    if (withRouter) {
        eligible = eligible && tensor(*router, fastllm::FLOAT32, size_t(rows) * 256);
        if (scales) eligible = eligible && disjoint(router->cudaData, size_t(rows)*256*4, scales, 4096*1024/32*sizeof(float));
        for (const void *out : outputs)
            eligible = eligible && disjoint(out, bytes, routerWeight->cudaData, 256 * 4096 * 4) &&
                disjoint(out, bytes, router->cudaData, size_t(rows) * 256 * 4);
        for (const fastllm::Data *source : std::initializer_list<const fastllm::Data *>{
                &input, &weight, &normWeight, routerWeight})
            eligible = eligible && disjoint(router->cudaData, size_t(rows) * 256 * 4, source->cudaData, source->GetBytes());
    }
    if (prepared) {
        for (const fastllm::Data *x : std::initializer_list<const fastllm::Data *>{
                &input, &weight, &hidden, &normWeight, &projected, &normed, routerWeight, router})
            if (x) eligible = eligible && prepared->Disjoint(x->cudaData, x->GetBytes());
    }
    // Reuse the ordinary collective rendezvous and Graph pointer registration.
    // A local layout/shape miss rejects the operation on all ranks before writes.
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state, rank, projected.cudaData, int(elements),
            fastllm::BFLOAT16, eligible, registered)) return false;
    // Preserve the established eight-row GEMM algorithm and rounding. It is
    // prepared on the same borrowed weights during ordinary startup warmup.
    if (rows == 8 && !mma) {
        fastllm::Data bias;
        if (!FastllmCudaBFloat16MatMulBFloat16(input, weight, bias, projected, rows, 1024, 4096)) {
            FastllmCudaSetThreadError();
            throw std::runtime_error("attention output GEMM failed after collective admission");
        }
        if (capture == cudaStreamCaptureStatusNone) state.swaOutput->MarkRowsGemmPrepared(rank);
    }
    const cudaError_t status = mx
        ? state.swaOutput->LaunchMxOutput(input.cudaData, weight.cudaData, scales, projected.cudaData,
            hidden.cudaData, (const float *)normWeight.cudaData, normed.cudaData, eps,
            withRouter ? (const float *)routerWeight->cudaData : nullptr, withRouter ? (float *)router->cudaData : nullptr, rank)
        : rowKernel
        ? state.swaOutput->LaunchRows(input.cudaData, weight.cudaData,
            projected.cudaData, hidden.cudaData, (const float *)normWeight.cudaData,
            normed.cudaData, eps, withRouter ? (const float *)routerWeight->cudaData : nullptr,
            withRouter ? (float *)router->cudaData : nullptr, rank, rows, mma, prepared)
        : withRouter
        ? state.swaOutput->LaunchOutputRouter(input.cudaData, weight.cudaData,
            projected.cudaData, hidden.cudaData, (const float *)normWeight.cudaData,
            normed.cudaData, eps, (const float *)routerWeight->cudaData, (float *)router->cudaData, rank)
        : state.swaOutput->Launch(input.cudaData, weight.cudaData,
            projected.cudaData, hidden.cudaData, (const float *)normWeight.cudaData,
            normed.cudaData, eps, rank);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("SWA fused output launch failed: ") + cudaGetErrorString(status));
    }
    return true;
}

bool FastllmCudaSwaLayerSupported(int deviceId) {
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease; int rank = -1;
    return lease.Acquire(state, 8192, fastllm::BFLOAT16, deviceId, true, rank) &&
        state.swaOutput && (state.swaOutput->LayerSupported() || state.swaOutput->LayerSupported(true));
}

bool FastllmCudaSwaLayer(const fastllm::Data &branch, fastllm::Data &hidden,
        const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
        const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
        const fastllm::Data &postNorm, const fastllm::Data &routerWeight,
        const fastllm::Data &sink, const fastllm::Data &position,
        const fastllm::Data &live, const fastllm::Data &key, const fastllm::Data &value,
        const void *const *cache, fastllm::Data &q, fastllm::Data &attn,
        fastllm::Data &projected, fastllm::Data &normed, fastllm::Data &router,
        FastllmSwaLayerConfig c, int deviceId) {
    using namespace fastllm;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    const bool mx = qkvWeight.dataType == FP8_E4M3;
    if (!lease.Acquire(state, 8192, BFLOAT16, deviceId, true, rank) ||
        !state.swaOutput) return false;
    auto located = [&](const Data &x, int type, size_t alignment = 16) {
        return x.dataType == type && x.dataDevice == DataDevice::CUDA &&
            x.dataDeviceIds.size() == 1 && x.dataDeviceIds.front() == deviceId && x.cudaData &&
            !(uintptr_t(x.cudaData) & (alignment - 1)) && !x.dims.empty() &&
            x.strides.size() == x.dims.size();
    };
    auto tensor = [&](const Data &x, int type, size_t count, size_t alignment = 16) {
        if (!located(x, type, alignment)) return false;
        size_t stride = 1;
        for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
            if (x.dims[i] <= 0 || x.strides[i] != stride || stride > count / x.dims[i]) return false;
            stride *= x.dims[i];
        }
        return stride == count;
    };
    auto ring = [&](const Data &x, int width) {
        return located(x, BFLOAT16) && !x.isPagedKVCache &&
            x.dims.size() == 3 && x.dims[0] == 1 && x.dims[2] == width &&
            x.strides[2] == 1 && x.strides[1] == width &&
            x.expansionDims.size() == 3 && x.expansionDims[1] >= 128;
    };
    const auto *qkvScales = mx ? SingleRowMxScales(qkvWeight,1856,4096) : nullptr;
    const auto *oScales = mx ? SingleRowMxScales(oWeight,4096,1024) : nullptr;
    const auto weightType = mx ? FP8_E4M3 : BFLOAT16;
    bool eligible = state.swaOutput->LayerSupported(mx) && (!mx || (qkvScales && oScales)) && c.heads == 8 && c.kvHeads == 1 && c.headDim == 192 &&
        c.valueDim == 128 && c.rotaryDim == 64 && c.window == 128 &&
        std::isfinite(c.eps) && c.eps > 0 && std::isfinite(c.theta) && c.theta > 0 &&
        std::isfinite(c.valueScale) && tensor(hidden, BFLOAT16, 4096) && hidden.dims.back() == 4096 &&
        tensor(branch, BFLOAT16, 4096) && branch.dims.back() == 4096 && tensor(inputNorm, FLOAT32, 4096) &&
        tensor(qkvWeight, weightType, 1856 * 4096) && qkvBias.dims.empty() &&
        qkvWeight.dims == std::vector<int>({1856,4096}) &&
        tensor(oWeight, weightType, 4096 * 1024) && oWeight.dims == std::vector<int>({4096,1024}) &&
        tensor(postNorm, FLOAT32, 4096) && tensor(routerWeight, FLOAT32, 256 * 4096) &&
        routerWeight.dims == std::vector<int>({256,4096}) &&
        (sink.dims.empty() || tensor(sink, FLOAT32, 8)) &&
        tensor(position, FLOAT32, 1, 4) && tensor(live, INT32, 1, 4) &&
        ring(key, 192) && ring(value, 128) && (!cache || !(uintptr_t(cache) & 7));
    Data *outputs[] = {&q, &attn, &projected, &normed, &router};
    const size_t counts[] = {1536,1024,4096,4096,256};
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < i; ++j) eligible = eligible && outputs[i] != outputs[j];
        for (const Data *source : {&branch, (const Data *)&hidden, &inputNorm, &qkvWeight, &qkvBias,
                &oWeight, &postNorm, &routerWeight, &sink, &position, &live, &key, &value})
            eligible = eligible && outputs[i] != source;
        if (outputs[i]->isFake || outputs[i]->cudaDataBorrowed)
            eligible = eligible && tensor(*outputs[i], i == 4 ? FLOAT32 : BFLOAT16, counts[i]);
    }
    if (eligible) for (int i = 0; i < 5; ++i) {
        auto &x = *outputs[i]; x.dataType = i == 4 ? FLOAT32 : BFLOAT16; x.UpdateUnitSize();
        x.Resize({1,1,int(counts[i])}); x.ToDevice(DataDevice::CUDA, {deviceId}, false); x.Allocate(false);
    }
    auto disjoint = [](const void *a, size_t na, const void *b, size_t nb) {
        uintptr_t x = uintptr_t(a), y = uintptr_t(b);
        return x <= y ? y - x >= na : x - y >= nb;
    };
    std::pair<const void *, size_t> writes[8] = {{hidden.cudaData,8192},
        {key.cudaData,128*192*2},{value.cudaData,128*128*2}};
    for (int i = 0; i < 5; ++i) {
        eligible = eligible && tensor(*outputs[i], i == 4 ? FLOAT32 : BFLOAT16, counts[i]);
        writes[i + 3] = {outputs[i]->cudaData, counts[i] * (i == 4 ? 4 : 2)};
    }
    const std::pair<const void *, size_t> reads[] = {
        {branch.cudaData,8192},{inputNorm.cudaData,16384},
        {qkvWeight.cudaData,qkvWeight.GetBytes()},{oWeight.cudaData,oWeight.GetBytes()},
        {qkvScales,qkvScales ? 1856u*4096/32*4 : 0u},{oScales,oScales ? 4096u*1024/32*4 : 0u},
        {postNorm.cudaData,16384},{routerWeight.cudaData,256*4096*4},
        {sink.cudaData,sink.dims.empty()?0u:32u},{position.cudaData,4},{live.cudaData,4},{cache,cache?32u:0u}};
    for (size_t i = 0; i < 8; ++i) {
        for (const auto &r : reads) if (r.second)
            eligible = eligible && disjoint(writes[i].first,writes[i].second,r.first,r.second);
        for (size_t j = 0; j < i; ++j)
            eligible = eligible && disjoint(writes[i].first,writes[i].second,writes[j].first,writes[j].second);
    }
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state,rank,projected.cudaData,4096,BFLOAT16,eligible,registered)) return false;
    fastllm_swa_layer::Args args{};
    args.qkvScales = qkvScales; args.oScales = oScales;
    args.branch = (const __nv_bfloat16 *)branch.cudaData;
    args.qkvWeight = (const __nv_bfloat16 *)qkvWeight.cudaData;
    args.oWeight = (const __nv_bfloat16 *)oWeight.cudaData;
    args.hidden = (__nv_bfloat16 *)hidden.cudaData; args.normed = (__nv_bfloat16 *)normed.cudaData;
    args.q = (__nv_bfloat16 *)q.cudaData; args.k = (__nv_bfloat16 *)key.cudaData;
    args.v = (__nv_bfloat16 *)value.cudaData; args.attn = (__nv_bfloat16 *)attn.cudaData;
    args.projected = (__nv_bfloat16 *)projected.cudaData;
    args.inputNorm = (const float *)inputNorm.cudaData; args.postNorm = (const float *)postNorm.cudaData;
    args.routerWeight = (const float *)routerWeight.cudaData; args.routerOut = (float *)router.cudaData;
    args.sink = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    args.position = (const float *)position.cudaData; args.live = (const int *)live.cudaData;
    args.cache = cache; args.eps = c.eps; args.theta = c.theta; args.valueScale = c.valueScale;
    const cudaError_t status = state.swaOutput->LaunchLayer(args,rank);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("SWA layer launch failed: ") + cudaGetErrorString(status));
    }
    return true;
}

bool FastllmCudaSwaPreparedRouterSupported(int deviceId, bool routed, int rows) {
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease; int rank = -1;
    return lease.Acquire(state, 8192, fastllm::BFLOAT16, deviceId, true, rank) &&
        state.swaOutput && state.swaOutput->PreparedRouterSupported(routed, rows);
}

bool FastllmCudaSwaVerifyLayerSupported(int deviceId, int rows) {
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease; int rank = -1;
    return lease.Acquire(state, 8192, fastllm::BFLOAT16, deviceId, true, rank) &&
        state.swaOutput && state.swaOutput->VerifySupported(rows);
}

static bool RunSwaVerifyLayer(const fastllm::Data *branch, fastllm::Data &hidden,
        const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
        const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
        const fastllm::Data &postNorm, const fastllm::Data &sink,
        const fastllm::Data &position, const fastllm::Data &live,
        const std::vector<FastllmNaiveRopeCacheRow> &caches,
        fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
        fastllm::Data &normed, fastllm::Data *feature,
        const fastllm::Data *routerWeight, fastllm::Data *router,
        FastllmSwaLayerConfig c, int deviceId,
        const FastllmMoePreparedInput *prepared, bool afterExpertReduce, bool packedWideOnly = false) {
    using namespace fastllm;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease; int rank = -1;
    // Only group-wide state may reject before the collective rendezvous.
    if (!lease.Acquire(state, 8192, BFLOAT16, deviceId, true, rank) || !state.swaOutput)
        return false;
    const int rows = int(caches.size());
    const size_t elements = rows > 0 && rows <= fastllm_swa_verify::RowLimit ? size_t(rows) * 4096 : 0;
    auto located = [&](const Data &x, int type, size_t alignment = 16) {
        return x.dataType == type && x.dataDevice == DataDevice::CUDA &&
            x.dataDeviceIds == std::vector<int>{deviceId} && x.cudaData &&
            !(uintptr_t(x.cudaData) & (alignment - 1)) && !x.dims.empty() &&
            x.strides.size() == x.dims.size();
    };
    auto tensor = [&](const Data &x, int type, size_t count, size_t alignment = 16) {
        if (!located(x, type, alignment) || !count) return false;
        size_t stride = 1;
        for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
            if (x.dims[i] <= 0 || x.strides[i] != stride || stride > count / size_t(x.dims[i]))
                return false;
            stride *= x.dims[i];
        }
        return stride == count;
    };
    const bool fp8Cache = !caches.empty() && caches.front().key && caches.front().key->dataType == FP8_E4M3;
    const auto cacheType = fp8Cache ? FP8_E4M3 : BFLOAT16;
    auto ring = [&](const Data &x, int width) {
        const int capacity = x.expansionDims.size() == 3 ? x.expansionDims[1]
            : x.dims.size() == 3 ? x.dims[1] : 0;
        return located(x, cacheType) && !x.isPagedKVCache && x.dims.size() == 3 &&
            x.dims[0] == 1 && x.dims[2] == width && capacity >= 136 &&
            x.strides[2] == 1 && x.strides[1] == size_t(width);
    };
    struct Range { const void *data; size_t bytes; };
    auto disjoint = [](Range a, Range b) {
        if (!a.bytes || !b.bytes) return true;
        const uintptr_t x = uintptr_t(a.data), y = uintptr_t(b.data);
        return x <= y ? y - x >= a.bytes : x - y >= b.bytes;
    };
    const bool withRouter = routerWeight && router;
    const bool mx = qkvWeight.dataType == FP8_E4M3;
    const auto *qkvScales = mx ? FastllmCudaVerifyMxfp8Scales(qkvWeight,1856,4096,deviceId) : nullptr;
    const auto *outputScales = mx ? FastllmCudaVerifyMxfp8Scales(oWeight,4096,1024,deviceId) : nullptr;
    const auto weightType = mx ? FP8_E4M3 : BFLOAT16;
    bool eligible = (!packedWideOnly || rows <= 16 || mx) && (!fp8Cache || mx) && state.swaOutput->VerifySupported(rows, mx, fp8Cache) &&
        (!mx || (qkvScales && outputScales)) &&
        (!prepared || (withRouter && state.swaOutput->PreparedRouterSupported(prepared->routed, rows) && prepared->Valid(rows))) &&
        c.heads == 8 && c.kvHeads == 1 && c.headDim == 192 && c.valueDim == 128 &&
        c.rotaryDim == 64 && c.window == 128 && std::isfinite(c.eps) && c.eps > 0 &&
        std::isfinite(c.theta) && c.theta > 0 && std::isfinite(c.valueScale) &&
        tensor(hidden, BFLOAT16, elements) && hidden.dims.back() == 4096 &&
        (branch ? tensor(*branch, BFLOAT16, elements) && branch->dims == hidden.dims
                : mx && tensor(normed, BFLOAT16, elements) && normed.dims == hidden.dims) &&
        tensor(inputNorm, FLOAT32, 4096) && tensor(postNorm, FLOAT32, 4096) &&
        tensor(qkvWeight, weightType, 1856 * 4096) && qkvBias.dims.empty() &&
        qkvWeight.dims == std::vector<int>({1856, 4096}) &&
        tensor(oWeight, weightType, 4096 * 1024) && oWeight.dims == std::vector<int>({4096, 1024}) &&
        (sink.dims.empty() || tensor(sink, FLOAT32, 8, 4)) &&
        tensor(position, FLOAT32, rows, 4) && tensor(live, INT32, rows, 4) &&
        bool(routerWeight) == bool(router) &&
        (!feature || (tensor(*feature, BFLOAT16, elements) && feature->dims == hidden.dims)) &&
        (!withRouter || ((rows == 1 || rows < FastllmCudaGetLinearExactBatchThreshold()) &&
            tensor(*routerWeight, FLOAT32, 256 * 4096) &&
            routerWeight->dims == std::vector<int>({256, 4096})));
    std::vector<const Data *> sources{branch, &hidden, &inputNorm, &qkvWeight, &qkvBias,
        &oWeight, &postNorm, &sink, &position, &live};
    if (routerWeight) sources.push_back(routerWeight);
    if (feature) sources.push_back(feature);
    std::vector<Data *> outputs{&q, &attn, &projected, &normed};
    std::vector<int> widths{1536, 1024, 4096, 4096};
    if (withRouter) { outputs.push_back(router); widths.push_back(256); }
    fastllm_swa_verify::Args args{};
    args.fp8Cache = fp8Cache;
    std::vector<Range> keys, values;
    std::vector<Range> reads{
        {branch ? branch->cudaData : nullptr, branch ? elements * 2 : 0}, {inputNorm.cudaData, 4096 * 4},
        {qkvWeight.cudaData, qkvWeight.GetBytes()}, {oWeight.cudaData, oWeight.GetBytes()},
        {postNorm.cudaData, 4096 * 4}, {sink.cudaData, sink.dims.empty() ? 0u : 32u},
        {position.cudaData, size_t(std::max(0, rows)) * 4},
        {live.cudaData, size_t(std::max(0, rows)) * 4}};
    if (mx) {
        reads.push_back({qkvScales,1856 * 4096 / 32 * sizeof(float)});
        reads.push_back({outputScales,4096 * 1024 / 32 * sizeof(float)});
    }
    if (withRouter) reads.push_back({routerWeight->cudaData, 256 * 4096 * 4});
    if (eligible) for (int i = 0; i < rows; ++i) {
        const auto &r = caches[i];
        if (!r.key || !r.value || !ring(*r.key, 192) || !ring(*r.value, 128) ||
            (r.indexKey && !r.indexKey->dims.empty()) || r.indexCache || r.indexerContextRank ||
            r.cacheOffset >= 0 || r.verifyOffset < 0 || r.verifyOffset >= 8 ||
            (r.cache && uintptr_t(r.cache) % alignof(void *))) { eligible = false; break; }
        sources.push_back(r.key); sources.push_back(r.value);
        keys.push_back({r.key->cudaData, 136u * 192 * r.key->unitSize});
        values.push_back({r.value->cudaData, 136u * 128 * r.value->unitSize});
        if (r.cache) reads.push_back({r.cache, 2 * sizeof(void *)});
        args.bindings.rows[i] = {(fastllm_swa_output::BF16 *)r.key->cudaData,
            (fastllm_swa_output::BF16 *)r.value->cudaData, r.cache, r.verifyOffset};
        // Request-owned tables may rebind at replay. Shared host views must
        // have distinct candidate slots; partial or inconsistent aliases reject.
        for (int j = 0; j < i; ++j) {
            const bool sameKey = keys[i].data == keys[j].data;
            const bool sameValue = values[i].data == values[j].data;
            if ((!disjoint(keys[i], keys[j]) && !sameKey) ||
                (!disjoint(values[i], values[j]) && !sameValue) ||
                sameKey != sameValue ||
                ((sameKey || (r.cache && r.cache == caches[j].cache)) &&
                 r.verifyOffset == caches[j].verifyOffset)) eligible = false;
        }
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    const bool captureOk = cudaStreamIsCapturing(cudaStreamPerThread, &capturing) == cudaSuccess;
    if (!captureOk) cudaGetLastError();
    eligible = eligible && captureOk;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const int type = i == 4 ? FLOAT32 : BFLOAT16;
        for (const Data *source : sources) eligible = eligible && outputs[i] != source;
        for (size_t j = 0; j < i; ++j) eligible = eligible && outputs[i] != outputs[j];
        if (outputs[i]->isFake || outputs[i]->cudaDataBorrowed || capturing != cudaStreamCaptureStatusNone)
            eligible = eligible && tensor(*outputs[i], type, size_t(rows) * widths[i]);
    }
    if (eligible) for (size_t i = 0; i < outputs.size(); ++i) {
        auto &out = *outputs[i]; out.dataType = i == 4 ? FLOAT32 : BFLOAT16; out.UpdateUnitSize();
        auto dims = hidden.dims; dims.back() = widths[i]; out.Resize(dims);
        out.ToDevice(DataDevice::CUDA, {deviceId}, false); out.Allocate(false);
    }
    std::vector<Range> writes{{hidden.cudaData, elements * 2}};
    for (size_t i = 0; i < outputs.size(); ++i) {
        eligible = eligible && tensor(*outputs[i], i == 4 ? FLOAT32 : BFLOAT16, size_t(rows) * widths[i]);
        writes.push_back({outputs[i]->cudaData, size_t(std::max(0, rows)) * widths[i] * (i == 4 ? 4u : 2u)});
    }
    if (feature) writes.push_back({feature->cudaData, elements * 2});
    for (size_t i = 0; i < writes.size(); ++i) {
        for (size_t j = 0; j < i; ++j) eligible = eligible && disjoint(writes[i], writes[j]);
        for (auto r : reads) eligible = eligible && disjoint(writes[i], r);
        for (auto k : keys) eligible = eligible && disjoint(writes[i], k);
        for (auto v : values) eligible = eligible && disjoint(writes[i], v);
    }
    for (auto k : keys) {
        for (auto r : reads) eligible = eligible && disjoint(k, r);
        for (auto v : values) eligible = eligible && disjoint(k, v);
    }
    for (auto v : values) for (auto r : reads) eligible = eligible && disjoint(v, r);
    if (prepared) {
        for (const auto *ranges : {&reads, &writes, &keys, &values})
            for (auto range : *ranges) eligible = eligible && prepared->Disjoint(range.data, range.bytes);
    }
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state, rank, projected.cudaData, int(elements),
            BFLOAT16, eligible, registered)) return false;
    using BF16Value = fastllm_swa_output::BF16;
    args.outputScales = outputScales;
    args.branch = branch ? (const BF16Value *)branch->cudaData : nullptr;
    args.weight = (const BF16Value *)qkvWeight.cudaData;
    args.oWeight = (const BF16Value *)oWeight.cudaData;
    args.hidden = (BF16Value *)hidden.cudaData; args.q = (BF16Value *)q.cudaData;
    args.attn = (BF16Value *)attn.cudaData; args.projected = (BF16Value *)projected.cudaData;
    args.normed = (BF16Value *)normed.cudaData;
    args.feature = feature ? (BF16Value *)feature->cudaData : nullptr;
    args.gamma = (const float *)inputNorm.cudaData;
    args.positions = (const float *)position.cudaData;
    args.bindings.length = (const int *)live.cudaData;
    args.sink = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    args.rows = rows; args.eps = c.eps; args.theta = c.theta; args.scale = c.valueScale;
    if (mx) {
        // Preserve native QKV rounding before attention and O re-quantize
        // its result. Borrow the larger projected buffer until the fused tail.
        if (!branch || !FastllmCudaMxfp8SwaQkv(hidden.cudaData, args.branch, args.gamma, c.eps,
                                    qkvWeight, qkvScales, projected.cudaData, rows, args.positions, c.theta, normed.cudaData,
                                    afterExpertReduce)) {
            Data packed(BFLOAT16);
            auto dims = hidden.dims;
            dims.back() = 1856;
            packed.Resize(dims);
            packed.FakeFrom(projected, 0);
            if (branch) FastllmCudaNaiveAddDecodeRMSNorm(hidden, *branch, inputNorm, c.eps, normed);
            if (!FastllmCudaBFloat16MatMulFP8E4M3(normed, const_cast<Data &>(qkvWeight), qkvBias,
                                                   packed, rows, 4096, 1856))
                throw std::runtime_error("SWA MXFP8 QKV projection failed after collective admission");
        } else {
            args.rotary = static_cast<const __nv_bfloat162 *>(normed.cudaData);
        }
        args.branch = nullptr;
    }
    const cudaError_t status = state.swaOutput->LaunchVerify(args, rank, (const float *)postNorm.cudaData,
        withRouter ? (const float *)routerWeight->cudaData : nullptr,
        withRouter ? (float *)router->cudaData : nullptr, prepared);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("SWA verification layer launch failed: ") + cudaGetErrorString(status));
    }
    return true;
}

static bool LocalDsaVerifyAvailable() {
#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
    return FastllmCudaRuntimeArch() == 103;
#else
    return false;
#endif
}

bool FastllmCudaLocalDsaLayerSupported(const std::vector<int> &requests, int rows, int capacity,
                                      int heads, int dim, int topK) {
    return LocalDsaVerifyAvailable() && rows > 0 && rows <= 64 && capacity > 8192 && capacity <= 65536 &&
        heads == 16 && dim == 128 && topK == 2048 &&
        std::all_of(requests.begin(), requests.end(), [](int n) { return n > 0 && n <= 8; });
}

bool FastllmCudaLocalDsaIndexerSupported(const std::vector<FastllmNaiveVerifyIndexerItem> &items,
                                        int heads, int kvHeads, int dim, int valueDim) {
    return LocalDsaVerifyAvailable() && !items.empty() && heads == 8 && kvHeads == 1 && dim == 192 &&
        valueDim == 128 && std::all_of(items.begin(), items.end(), [](const auto &item) {
            return item.rows >= 1 && item.rows <= 8 && (item.capacity ? item.capacity : item.past + item.rows) > 8192;
        });
}

bool FastllmCudaVerifyLocalDsaIndexer(const fastllm::Data &query, const fastllm::Data &indexQuery,
                                    const fastllm::Data &weights, const fastllm::Data &sink,
                                    const std::vector<FastllmNaiveVerifyIndexerItem> &items,
                                    const std::vector<FastllmNaiveDSARow> &rows, bool fp8Query, int heads,
                                    int kvHeads, int dim, int valueDim, FastllmNaiveDecodeScratch &scratch,
                                    fastllm::Data &output) {
#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
    return FastllmCudaNaiveFusedDSAVerify(query, indexQuery, weights, sink, items, rows, fp8Query,
                                          heads, kvHeads, dim, valueDim, scratch, output);
#else
    return false;
#endif
}

bool FastllmCudaPackedVerifySupported(int rows, int ranks) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    if (rows != 8 || ranks != 8) return false;
    // Collective attention must take the same path on every TP rank.
    auto &state = GetCustomArState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.initialized && !state.resetting && state.sm120EightRanks &&
           state.ncclGeneration == FastllmGetNcclGeneration() &&
           CustomArPathEnabled(state, 8192, fastllm::BFLOAT16);
#else
    return false;
#endif
}

// Return the local O projection. The caller owns the TP reduction and residual.
static FastllmVerifyOutput RunBlackwellProjectedVerifyAttention(const FastllmNaiveVerifyAttentionInput &x) {
    const auto &c = x.config;
    const bool tpSwa = !x.replica && x.sliding && c.heads == 8 && c.kvHeads == 1;
    const int width = x.requests.empty() ? 0 : x.requests.front(), rows = x.caches.size();
    const FastllmNaiveRopeCacheRow empty{};
    const auto &cache = rows ? x.caches.front() : empty;
    const auto *projection = FastllmCudaGetMxfp8ProjectionBackend();
    const auto groups = FastllmNaiveVerifyGroups::Plan(rows, width, &x.requests);
    int bindingStride = 0;
    auto supported = [&] {
        if (x.branch || !x.normed || !x.attention || !x.projected || !x.positions || !x.live || !x.sink ||
            (tpSwa ? !x.query : !x.projectionScratch) || !x.qkv || !groups.count ||
            (!tpSwa && c.heads != 64) || c.headDim != 192 || c.valueDim != 128 || c.rotaryDim != 64) return false;
        if (!cache.key || !cache.value || !cache.cache) return false;
        if (x.sliding) {
            if (c.window != 128 || (!tpSwa && rows > 512)) return false;
            if (x.requests.size() > 1) bindingStride = x.caches[width].cache == cache.cache + 4 ? 4 : 8;
            for (size_t request = 0; request < x.requests.size(); ++request) {
                const int start = groups.First(request), count = groups.Size(request);
                const auto &first = x.caches[start];
                if (first.cache != cache.cache + request * bindingStride || !first.key ||
                    first.key->dataType != cache.key->dataType ||
                    !FastllmCudaCanPackedSwaVerify(first, count, c.heads, c.kvHeads, groups.count, groups.maxWidth)) return false;
                for (int i = 1; i < count; ++i) {
                    const auto &r = x.caches[start + i];
                    if (r.cache != first.cache || r.key != first.key || r.value != first.value ||
                        r.verifyOffset != i) return false;
                }
            }
        } else {
#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
            if (c.kvHeads != 4 || x.indexHeads != 16 || x.indexDim != 128 || x.topK != 2048 ||
                !x.fp8Query || x.fp8IndexerCache || x.capacity <= 8192 || x.capacity > 65536) return false;
            if ((x.requests.size() > 1 || cache.key->dataType == fastllm::FP4_E2M1) &&
                !FastllmCudaCanBatchDpDSAVerify(x.caches, width, x.capacity, *x.projectionScratch, x.query, x.indexPool, &x.requests))
                return false;
#else
            return false;
#endif
        }
        if (tpSwa) {
            const int gpu = FastllmCudaGetDevice();
            auto vector = [&](const fastllm::Data &d, fastllm::DataType type, int count) {
                return d.dataType == type && d.dataDevice == fastllm::CUDA &&
                       d.dataDeviceIds == std::vector<int>{gpu} && d.cudaData &&
                       !(uintptr_t(d.cudaData) & 15) && d.Count(0) == count;
            };
            if (x.normed->dims != std::vector<int>{1, rows, 4096} ||
                !vector(*x.positions, fastllm::FLOAT32, rows) || !vector(*x.live, fastllm::INT32, rows) ||
                (!x.sink->dims.empty() && !vector(*x.sink, fastllm::FLOAT32, c.heads)) ||
                !std::isfinite(x.theta) || x.theta <= 0 || !std::isfinite(x.valueScale)) return false;
        }
        return projection != nullptr;
    };
    const bool eligible = supported();
    if (tpSwa) {
        auto &state = GetCustomArState();
        CustomArCallLease lease;
        CustomArPointers peers;
        int rank = -1;
        if (!lease.Acquire(state, 8192, fastllm::BFLOAT16, FastllmCudaGetDevice(), true, rank) ||
            !FindOrRegisterCustomArPointers(state, rank, x.normed ? x.normed->cudaData : nullptr, rows * 4096,
                                             fastllm::BFLOAT16, eligible, peers)) return FastllmVerifyOutput::Unsupported;
    } else if (!eligible) return FastllmVerifyOutput::Unsupported;
    auto packed = projection->Borrow(*x.outputWeight, rows, tpSwa ? *x.query : *x.projectionScratch);
    if (!tpSwa && !packed.Matches(rows, c.heads * c.valueDim)) return FastllmVerifyOutput::Unsupported;
    if (!projection->TryProject(x.qkvActivation, *x.normed, *x.qkvWeight, *x.qkvBias, *x.qkv, true))
        fastllm::Linear(*x.normed, *x.qkvWeight, *x.qkvBias, *x.qkv);
    bool ready = false;
    if (x.sliding)
        ready = FastllmCudaTryPackedSwaVerify(*x.qkv, *x.positions, *x.live, cache, *x.sink,
            c.heads, c.kvHeads, x.theta, x.valueScale, packed, *x.attention, projection->projectPdl != nullptr, width, bindingStride, &x.requests);
#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
    else
        ready = FastllmCudaTryDpDSAVerify(*x.normed, *x.qkv, *x.indexKeyWeight, *x.indexQueryWeight,
            *x.indexWeight, *x.indexNorm, *x.indexBias, *x.sink, *x.positions, *x.live,
            *cache.key, *cache.value, cache.cache, x.capacity, x.theta, x.valueScale,
            packed, *x.scratch, *x.attention, true, width, x.projectionScratch, x.query, x.indexPool, &x.requests,
            false);
#endif
    if (!ready) {
        if (tpSwa) throw std::runtime_error("Failed to launch admitted TP sliding attention.");
        return FastllmVerifyOutput::Unsupported;
    }
    if (!tpSwa && x.fuseSplitKNorm && projection->projectSplitK4 && x.projectionScratch &&
        x.projectionScratch->cudaData && x.hidden && x.hidden->cudaData &&
        x.hidden->dataType == fastllm::BFLOAT16 && x.postNorm && x.postNorm->cudaData &&
        x.postNorm->dataType == fastllm::FLOAT32 && x.normed &&
        rows >= 1 && rows <= 32 && x.hidden->Count(0) == size_t(rows) * 4096 &&
        ((uintptr_t(x.hidden->cudaData) | uintptr_t(x.postNorm->cudaData)) & 15) == 0 &&
        x.outputWeight->dims == std::vector<int>{4096, 8192}) {
        const size_t splitBytes = size_t(4) * rows * 4096 * sizeof(float);
        const size_t usedFront = size_t(packed.pitch) * (packed.width + packed.width / 32) + 4096;
        if (x.projectionScratch->expansionBytes >= usedFront + splitBytes) {
            const size_t offset = (x.projectionScratch->expansionBytes - splitBytes) & ~size_t(255);
            if (offset >= usedFront) {
                auto *partial = reinterpret_cast<float *>(
                    static_cast<char *>(x.projectionScratch->cudaData) + offset);
                if (projection->projectSplitK4(packed, *x.outputWeight, partial)) {
                    FastllmCudaNaiveReduceSplitKAddDecodeRMSNorm(*x.hidden, partial, 4,
                        *x.postNorm, x.eps, *x.normed);
                    return FastllmVerifyOutput::Normalized;
                }
            }
        }
    }
    if (!projection->TryProject(packed, *x.attention, *x.outputWeight, fastllm::Data(), *x.projected, true))
        fastllm::Linear(*x.attention, *x.outputWeight, fastllm::Data(), *x.projected);
    return FastllmVerifyOutput::Projected;
}

static FastllmVerifyOutput RunProjectedVerifyAttention(const FastllmNaiveVerifyAttentionInput &x) {
    const int arch = FastllmCudaRuntimeArch();
    if (arch == 100 || arch == 103) return RunBlackwellProjectedVerifyAttention(x);
    const auto &c = x.config;
    const int owners = x.requests.size();
    const int rows = x.caches.size();
    const bool hopper = FastllmCudaRuntimeArch() == 90;
    if (owners < 1 || rows < 1 || rows > 128 || owners > rows ||
        !std::all_of(x.requests.begin(), x.requests.end(), [](int n) { return n >= 1 && n <= 8; }) ||
        std::accumulate(x.requests.begin(), x.requests.end(), 0) != rows) return FastllmVerifyOutput::Unsupported;
    const bool staged = hopper && rows > 16;
    const bool pair = owners == 2;
    if (x.branch || !x.projectionScratch || !x.qkv || (!hopper && (owners != 1 || rows < 2)) ||
        c.heads != 64 || c.headDim != 192 || c.valueDim != 128 || c.rotaryDim != 64) return FastllmVerifyOutput::Unsupported;
    const auto &cache = x.caches.front();
    if (!cache.key || !cache.value || !cache.cache) return FastllmVerifyOutput::Unsupported;
    const bool fp8Dsa = hopper && cache.key->dataType == fastllm::FP8_E4M3;
    if (x.sliding) {
        if (c.kvHeads != 8 || c.window != 128) return FastllmVerifyOutput::Unsupported;
    } else {
#ifdef FASTLLM_ENABLE_NAIVE_DP_VERIFY
        if (c.kvHeads != 4 || x.indexHeads != 16 || x.indexDim != 128 || x.topK != 2048 ||
            !x.fp8Query || x.fp8IndexerCache || x.capacity <= ((staged || fp8Dsa) ? 2048 : 0) || x.capacity > 65536 ||
            (FastllmCudaRuntimeArch() != 90 && x.capacity <= 8192)) return FastllmVerifyOutput::Unsupported;
#else
        return FastllmVerifyOutput::Unsupported;
#endif
    }
    const auto *projection = FastllmCudaGetMxfp8ProjectionBackend();
    if (!projection) return FastllmVerifyOutput::Unsupported;
    const auto *output = projection;
    const bool overlap = !staged;
    if (staged) {
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
        output = FastllmCudaSm90SwaOutputProjection();
#else
        return FastllmVerifyOutput::Unsupported;
#endif
    }
    const auto *second = pair ? &x.caches[x.requests.front()] : nullptr;
    auto packed = output->Borrow(*x.outputWeight, rows, *x.projectionScratch);
    if (!packed.Matches(rows, c.heads * c.valueDim)) return FastllmVerifyOutput::Unsupported;
    if (!projection->TryProject(x.qkvActivation, *x.normed, *x.qkvWeight, *x.qkvBias, *x.qkv, overlap))
        fastllm::Linear(*x.normed, *x.qkvWeight, *x.qkvBias, *x.qkv);
    bool ready = false;
    if (x.sliding)
        ready = FastllmCudaTryPackedSwaVerify(*x.qkv, *x.positions, *x.live, x.caches.data(), *x.sink,
            c.heads, c.kvHeads, x.theta, x.valueScale, packed, *x.attention, overlap && projection->projectPdl != nullptr,
            x.requests.data(), owners);
#ifdef FASTLLM_ENABLE_NAIVE_DP_VERIFY
    else if (staged || fp8Dsa || (hopper && owners > 1 && !pair))
        ready = FastllmCudaSm90VerifyDsaBatch(x, packed);
    else
        ready = FastllmCudaTryDpDSAVerify(*x.normed, *x.qkv, *x.indexKeyWeight, *x.indexQueryWeight,
            *x.indexWeight, *x.indexNorm, *x.indexBias, *x.sink, *x.positions, *x.live,
            *cache.key, *cache.value, cache.cache, x.capacity, x.theta, x.valueScale,
            packed, *x.scratch, *x.attention, projection->projectPdl != nullptr, second, x.requests.front());
#endif
    if (!ready) return FastllmVerifyOutput::Unsupported;
    if (!output->TryProject(packed, *x.attention, *x.outputWeight, fastllm::Data(), *x.projected, overlap))
        fastllm::Linear(*x.attention, *x.outputWeight, fastllm::Data(), *x.projected);
    return FastllmVerifyOutput::Projected;
}

FastllmVerifyOutput FastllmCudaVerifyAttention(const FastllmNaiveVerifyAttentionInput &x, int device,
                                               const FastllmMoePreparedInput *prepared) {
    using Result = FastllmVerifyOutput;
    const auto &cfg = x.config;
    if (x.replica || ((FastllmCudaRuntimeArch() == 100 || FastllmCudaRuntimeArch() == 103) && x.sliding && !x.branch && !x.packedTp && x.requests.size() >= 3 &&
                      cfg.heads == 8 && cfg.kvHeads == 1))
        return RunProjectedVerifyAttention(x);
    const bool verifyShape = cfg.heads == 8 && cfg.kvHeads == 1 && cfg.headDim == 192 &&
                             cfg.valueDim == 128 && cfg.rotaryDim == 64;
    if (!x.sliding && !verifyShape) return Result::Unsupported;
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
    if (FastllmCudaRuntimeArch() == 90) {
        if (!x.packedTp || x.branch || !verifyShape || x.caches.empty() || x.requests.empty() ||
            (x.sliding ? cfg.window != 128 : !x.indices || x.topK != 2048 ||
             x.indexHeads != 16 || x.indexDim != 128)) return Result::Unsupported;
        std::vector<FastllmNaiveDSARow> rows(x.caches.size());
        size_t first = 0, seq = 0;
        for (int n : x.requests) {
            if (n <= 0 || size_t(n) > rows.size() - first) return Result::Unsupported;
            for (int j = 0; j < n; ++j) {
                const size_t i = first + j;
                const auto &cache = x.caches[i];
                const auto &k = *cache.key, &v = *cache.value;
                if (k.isPagedKVCache != v.isPagedKVCache || k.dataType != v.dataType ||
                    (k.dataType != fastllm::BFLOAT16 && k.dataType != fastllm::FP8_E4M3) ||
                    k.dims.size() != 3 || v.dims.size() != 3 || v.dims.back() != 128 ||
                    (k.isPagedKVCache && (k.pageLen != v.pageLen || !k.pagedKVCacheData || !v.pagedKVCacheData)) ||
                    (x.sliding && (k.isPagedKVCache || k.expansionDims.size() != 3 || v.expansionDims.size() != 3 ||
                     std::min(k.expansionDims[1], v.expansionDims[1]) < 128 + n))) continue;
                auto &row = rows[i];
                row.key = k.isPagedKVCache ? k.pagedKVCacheData->cudaData : k.cudaData;
                row.value = v.isPagedKVCache ? v.pagedKVCacheData->cudaData : v.cudaData;
                row.pageLen = k.isPagedKVCache ? k.pageLen : 0;
                row.keyStride = k.dims.back();
                row.fp8 = k.dataType == fastllm::FP8_E4M3;
                row.capacity = x.capacity;
                // Context-sharded DSA has a second four-pointer descriptor for its Indexer.
                row.cache = !x.sliding && x.fp8Query && x.caches.front().cache
                    ? x.caches.front().cache + 8 * seq : cache.cache;
                row.verifyOffset = x.sliding ? j : -1;
                row.liveKeys = static_cast<const int *>(x.live->cudaData) + i;
            }
            first += n;
            ++seq;
        }
        if (first != rows.size()) return Result::Unsupported;
        FastllmNaiveHopperIndexer index{x.indexQueryWeight, x.indexKeyWeight, x.indexWeight,
                                        x.indexNorm, x.indexBias, x.indices, x.attentionRank};
        auto *table = rows.size() > FastllmNaiveDSABatchLimit ?
            &x.scratch->wideBindings[{x.caches.front().cache, x.live->cudaData, rows.size(), x.capacity}] : nullptr;
        if (!FastllmCudaNaiveHopperVerifyLayer(*x.normed, *x.qkvWeight, *x.qkvBias, *x.outputWeight,
                *x.postNorm, *x.sink, *x.positions, *x.query, *x.attention, *x.projected, *x.hidden,
                *x.normed, x.scratch->attentionPartial, rows, x.sliding ? 128 : std::min(x.topK, x.capacity),
                x.sliding, x.theta, x.valueScale, x.eps, device, x.sliding ? nullptr : &index,
                x.routerWeight, x.router, table, x.feature)) return Result::Unsupported;
        if (x.sliding && x.router) fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::VerifyRouter);
        else if (!x.router) fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::SwaOutput);
        return x.router ? Result::Router : Result::Normalized;
    }
#endif
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    if (FastllmCudaRuntimeArch() == 120) {
        if (!x.packedTp || !verifyShape || x.requests.size() != 1 || x.requests.front() != 8 || x.caches.size() != 8 ||
            x.hidden->dims.empty() || x.hidden->dims.back() != 4096 ||
            (!x.sliding && (!x.indices || x.branch || x.indexHeads != 16 || x.indexDim != 128 ||
                            x.topK != 2048 || x.capacity <= x.topK)) || (x.sliding && cfg.window != 128))
            return Result::Unsupported;
        std::vector<FastllmNaiveDSARow> bindings(8);
        for (int i = 0; i < 8; ++i) {
            const auto &cache = x.caches[i];
            const auto &k = *cache.key, &v = *cache.value;
            if (k.isPagedKVCache != v.isPagedKVCache || k.dataType != fastllm::FP8_E4M3 ||
                v.dataType != k.dataType || k.dims.size() != 3 || v.dims.size() != 3 || v.dims.back() != 128 ||
                (k.isPagedKVCache && (k.pageLen != v.pageLen || !k.pagedKVCacheData || !v.pagedKVCacheData)) ||
                (x.sliding && (k.isPagedKVCache || k.expansionDims.size() != 3 || v.expansionDims.size() != 3 ||
                               std::min(k.expansionDims[1], v.expansionDims[1]) < 136)))
                continue; // All ranks still enter collective admission with their local eligibility.
            auto &row = bindings[i];
            row.key = k.isPagedKVCache ? k.pagedKVCacheData->cudaData : k.cudaData;
            row.value = v.isPagedKVCache ? v.pagedKVCacheData->cudaData : v.cudaData;
            row.pageLen = k.isPagedKVCache ? k.pageLen : 0;
            row.keyStride = k.dims.back();
            row.fp8 = true;
            row.capacity = x.capacity;
            row.cache = cache.cache;
            row.verifyOffset = x.sliding ? i : -1;
            row.liveKeys = static_cast<const int *>(x.live->cudaData) + i;
        }
        FastllmNaiveVerifyIndexerSm120 indexer{x.indexQueryWeight, x.indexKeyWeight, x.indexWeight,
            x.indexNorm, x.indexBias, x.indices, x.attentionRank, x.fp8IndexerCache};
        const bool deferNorm = x.sliding && x.deferPostNorm;
        if (!RunPackedVerifyAttention(*x.normed, *x.qkvWeight, *x.qkvBias, *x.outputWeight,
                *x.postNorm, *x.sink, *x.positions, *x.query, *x.attention, *x.projected, *x.hidden,
                *x.normed, x.scratch->attentionPartial, bindings, x.sliding ? 128 : std::min(x.topK, x.capacity),
                x.sliding, x.theta, x.valueScale, x.eps, device, x.sliding ? nullptr : &indexer,
                x.qkvActivation, x.branch, x.branch ? x.inputNorm : nullptr, x.feature, deferNorm))
            return Result::Unsupported;
        return deferNorm ? Result::DeferredNorm : Result::Normalized;
    }
#endif
    bool launched = false;
    if (x.sliding && (x.branch || !x.packedTp)) {
        launched = RunSwaVerifyLayer(x.branch, *x.hidden, *x.inputNorm, *x.qkvWeight, *x.qkvBias,
                *x.outputWeight, *x.postNorm, *x.sink, *x.positions, *x.live, x.caches, *x.query,
                *x.attention, *x.projected, *x.normed, x.feature, x.routerWeight, x.router,
                x.config, device, prepared, x.afterExpertReduce, true);
    }
#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
    else if (!x.sliding)
        launched = FastllmCudaNaiveDSALayer(x, device, prepared, x.deferPostNorm);
#endif
    if (!launched) return Result::Unsupported;
    return x.router ? Result::Router : Result::Normalized;
}

bool FastllmCudaSwaVerifyLayer(const fastllm::Data &branch, fastllm::Data &hidden,
        const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
        const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
        const fastllm::Data &postNorm, const fastllm::Data &sink,
        const fastllm::Data &position, const fastllm::Data &live,
        const std::vector<FastllmNaiveRopeCacheRow> &caches,
        fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
        fastllm::Data &normed, fastllm::Data *feature,
        const fastllm::Data *routerWeight, fastllm::Data *router,
        FastllmSwaLayerConfig c, int deviceId) {
    return RunSwaVerifyLayer(&branch, hidden, inputNorm, qkvWeight, qkvBias,
        oWeight, postNorm, sink, position, live, caches, q, attn, projected, normed,
        feature, routerWeight, router, c, deviceId, nullptr, false);
}

bool FastllmCudaSwaVerifyLayerPrepared(const fastllm::Data &branch, fastllm::Data &hidden,
        const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
        const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
        const fastllm::Data &postNorm, const fastllm::Data &sink,
        const fastllm::Data &position, const fastllm::Data &live,
        const std::vector<FastllmNaiveRopeCacheRow> &caches,
        fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
        fastllm::Data &normed, fastllm::Data *feature,
        const fastllm::Data *routerWeight, fastllm::Data *router,
        FastllmSwaLayerConfig c, int deviceId,
        const FastllmMoePreparedInput *prepared) {
    return RunSwaVerifyLayer(&branch, hidden, inputNorm, qkvWeight, qkvBias, oWeight,
        postNorm, sink, position, live, caches, q, attn, projected, normed,
        feature, routerWeight, router, c, deviceId, prepared, false);
}

bool FastllmCudaSwaVerifyLayerAfterExpertReduce(const fastllm::Data &branch, fastllm::Data &hidden,
        const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
        const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
        const fastllm::Data &postNorm, const fastllm::Data &sink,
        const fastllm::Data &position, const fastllm::Data &live,
        const std::vector<FastllmNaiveRopeCacheRow> &caches,
        fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
        fastllm::Data &normed, fastllm::Data *feature,
        const fastllm::Data *routerWeight, fastllm::Data *router,
        FastllmSwaLayerConfig c, int deviceId,
        const FastllmMoePreparedInput *prepared) {
    return RunSwaVerifyLayer(&branch, hidden, inputNorm, qkvWeight, qkvBias, oWeight,
        postNorm, sink, position, live, caches, q, attn, projected, normed,
        feature, routerWeight, router, c, deviceId, prepared, true);
}

#ifdef FASTLLM_ENABLE_NAIVE_DSA_FUSED
bool FastllmCudaNaiveDSALayer(const FastllmNaiveDSALayerInput &input, int deviceId,
                              const FastllmMoePreparedInput *prepared) {
    return FastllmCudaNaiveDSALayer(input,deviceId,prepared,false);
}
bool FastllmCudaNaiveDSALayer(const FastllmNaiveDSALayerInput &input,int deviceId,
                              const FastllmMoePreparedInput *prepared,bool deferPostNorm) {
    using namespace fastllm;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, 8192, BFLOAT16, deviceId, true, rank) || !state.swaOutput)
        return false;
    const int rows = input.caches.size();
    const bool withRouter = input.routerWeight && input.router;
    FastllmNaiveDSALayerArgs args{};
    std::vector<FastllmNaiveDSALayerArgs> tiles;
    const Data *const routerSources[] = {
        input.branch,
        input.inputNorm,
        input.postNorm,
        input.qkvWeight,
        input.indexKeyWeight,
        input.indexQueryWeight,
        input.indexWeight,
        input.indexNorm,
        input.indexBias,
        input.outputWeight,
        input.sink,
        input.positions,
        input.live,
        input.routerWeight,
        input.hidden,
        input.feature,
        input.query,
        input.attention,
        input.projected,
        input.normed,
        input.scratch ? &input.scratch->dsaLayer : nullptr,
        input.scratch ? &input.scratch->dsaFused : nullptr,
    };
    bool routerDisjoint = true;
    if (input.router) {
        for (const Data *d : routerSources)
            routerDisjoint = routerDisjoint && input.router != d;
        for (const auto &cache : input.caches)
            routerDisjoint = routerDisjoint && input.router != cache.key && input.router != cache.value;
    }
    bool eligible = routerDisjoint && FastllmCudaNaiveDSALayerPrepare(input, deviceId, args, &tiles) &&
                    bool(input.routerWeight) == bool(input.router) &&
                    (!prepared || (withRouter && state.swaOutput->PreparedRouterSupported(prepared->routed, rows) &&
                                   prepared->Valid(rows)));
    if (withRouter) {
        const auto &w = *input.routerWeight;
        eligible = eligible && (rows == 1 || rows < FastllmCudaGetLinearExactBatchThreshold()) &&
                   w.dataType == FLOAT32 && w.dataDevice == CUDA && w.cudaData &&
                   w.dataDeviceIds == std::vector<int>{deviceId} && w.dims == std::vector<int>({256, 4096}) &&
                   uintptr_t(w.cudaData) % 16 == 0;
        if (eligible) {
            auto &out = *input.router;
            if ((FastllmCudaGraphIsCapturingFast() || out.isFake || out.cudaDataBorrowed) &&
                (!out.cudaData || out.dataType != FLOAT32 || out.Count(0) != size_t(rows) * 256))
                eligible = false;
            if (eligible) {
                out.dataType = FLOAT32;
                out.UpdateUnitSize();
                auto dims = input.hidden->dims;
                dims.back() = 256;
                out.Resize(dims);
                out.ToDevice(CUDA, {deviceId}, false);
                out.Allocate(false);
            }
        }
    }
    if (eligible && withRouter) {
        const uintptr_t start = uintptr_t(input.router->cudaData);
        const size_t bytes = size_t(rows) * 256 * sizeof(float);
        auto disjoint = [&](const Data *d) {
            if (!d || !d->cudaData || d->dims.empty())
                return true;
            const uintptr_t other = uintptr_t(d->cudaData);
            // Paged cache cudaData is an int page table, not the logical KV
            // tensor described by dims/strides. The physical pools are checked
            // separately below. Keep real table aliases on the fallback path.
            if (d->isPagedKVCache && d->pageLen <= 0) return false;
            const size_t count = d->isPagedKVCache
                ? (size_t(input.capacity) + d->pageLen - 1) / d->pageLen * sizeof(int)
                : d->Count(0) * d->unitSize;
            return start <= other ? other - start >= bytes : start - other >= count;
        };
        eligible = !(start % 16);
        for (const Data *d : routerSources)
            eligible = eligible && disjoint(d);
        for (const auto &c : input.caches) {
            eligible = eligible && disjoint(c.key) && disjoint(c.value);
            if (c.key->isPagedKVCache)
                eligible =
                    eligible && disjoint(c.key->pagedKVCacheData) && disjoint(c.value->pagedKVCacheData);
        }
    }
    if (eligible && prepared) {
        for (Data *d : {input.hidden, input.feature, input.query, input.attention, input.projected,
                        input.normed, input.router, &input.scratch->dsaLayer, &input.scratch->dsaFused})
            if (d)
                eligible = eligible && prepared->Disjoint(d->cudaData, d->Count(0) * d->unitSize);
    }
    // Every rank participates even when a local weight/cache/layout rejects.
    // The all-rank decision is complete before the fused writer is launched.
    CustomArPointers registered{};
    if (!FindOrRegisterCustomArPointers(state, rank, input.projected ? input.projected->cudaData : nullptr,
                                        rows >= 1 && rows <= INT_MAX / 4096 ? rows * 4096 : 0, BFLOAT16, eligible,
                                        registered))
        return false;
    auto status =
        state.swaOutput->LaunchDsa(args, rank, (const float *)input.postNorm->cudaData,
                                   withRouter ? (const float *)input.routerWeight->cudaData : nullptr,
                                   withRouter ? (float *)input.router->cudaData : nullptr, prepared, deferPostNorm && !withRouter, tiles);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        throw std::runtime_error(std::string("DSA layer launch failed: ") + cudaGetErrorString(status));
    }
    return true;
}
#endif

static bool ReduceExpertRows(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId, bool norm, void *residual, const float *weight, void *normed, float eps,
        const FastllmMxfp8Activation &next, void *feature, int featureStride) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr int threads = 256;
    if (rows <= 0 || hidden <= 0 || hidden % 8 || topk <= 0 || topk > 16 ||
        (int64_t)rows * hidden > 8 * threads * kCustomArMaxBlocks) return false;
    const int packets = rows * hidden / 8, blocks = norm ? rows : (packets + threads - 1) / threads;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, size_t(hidden) * 2, fastllm::BFLOAT16, deviceId, true, rank)) return false;
    CustomArPointers peers{};
    const size_t outputBytes = size_t(packets) * sizeof(CustomArNormPacketType);
    const size_t partialBytes = outputBytes * topk, idBytes = size_t(rows) * topk * sizeof(*ids);
    const bool normEligible = !norm || (hidden == 4096 && topk == 8 && state.devices.size() == 8 &&
        residual && weight && normed && std::isfinite(eps) && eps > 0 &&
        ((uintptr_t(residual) | uintptr_t(normed)) & 15) == 0 &&
        CustomArBuffersDisjoint(output, outputBytes, residual, outputBytes) &&
        CustomArBuffersDisjoint(output, outputBytes, normed, outputBytes) &&
        CustomArBuffersDisjoint(residual, outputBytes, normed, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, residual, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, normed, outputBytes));
    const bool eligible = normEligible && partials && ids && output &&
        ((uintptr_t(partials) | uintptr_t(output)) & 15) == 0 && uintptr_t(ids) % alignof(int32_t) == 0 &&
        CustomArBuffersDisjoint(partials, partialBytes, output, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, ids, idBytes) &&
        CustomArBuffersDisjoint(output, outputBytes, ids, idBytes);
    if (!FindOrRegisterCustomArPointers(state, rank, partials, rows * hidden, fastllm::BFLOAT16,
                                        eligible, peers)) return false;
    auto launch = [&](auto ranks) {
        CustomArExpertRowsKernel<decltype(ranks)::value><<<blocks, threads, 0, cudaStreamPerThread>>>(
            peers, state.allSignals, state.allSignals.signals[rank],
            static_cast<CustomArNormPacketType *>(partials), ids,
            static_cast<CustomArNormBF16 *>(output), rank, packets, hidden / 8, topk);
    };
    if (state.expertRowsPush && hidden == 4096 && rows <= 8 && topk == 8) {
        const bool early = fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::VerifyExperts);
        auto kernel = early ? CustomArExpertRowsPeerPush<true> : CustomArExpertRowsPeerPush<false>;
        kernel<<<rows, 512, 0, cudaStreamPerThread>>>(state.expertBoxes, state.allSignals,
            static_cast<CustomArNormPacketType *>(partials), ids, static_cast<CustomArNormBF16 *>(output),
            rank, static_cast<CustomArNormBF16 *>(residual), weight, static_cast<CustomArNormBF16 *>(normed),
            eps, next, static_cast<CustomArNormBF16 *>(feature), featureStride);
        if (!norm || next.values) fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::VerifyExpertReduce);
    } else if (norm) {
        CustomArExpertRowsKernel<8, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
            peers, state.allSignals, state.allSignals.signals[rank], static_cast<CustomArNormPacketType *>(partials),
            ids, static_cast<CustomArNormBF16 *>(output), rank, packets, hidden / 8, topk,
            static_cast<CustomArNormBF16 *>(residual), weight, static_cast<CustomArNormBF16 *>(normed), eps, next,
            static_cast<CustomArNormBF16 *>(feature), featureStride);
    } else switch (state.devices.size()) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    // The caller checks the launch error before consuming output. A single rank cannot retry a collective.
    if (cudaPeekAtLastError() != cudaSuccess) FastllmCudaSetThreadError();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaCustomAllReduceExpertRows(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId) {
    return ReduceExpertRows(partials, ids, output, rows, hidden, topk, deviceId, false, nullptr, nullptr, nullptr, 0, {}, nullptr, 0);
}
bool FastllmCudaCustomAllReduceExpertRowsNorm(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId, void *residual, const float *weight, void *normed, float eps,
        const FastllmMxfp8Activation &next, void *feature, int featureStride) {
    return ReduceExpertRows(partials, ids, output, rows, hidden, topk, deviceId, true, residual, weight, normed, eps, next, feature, featureStride);
}

static bool CustomReduceAddNorm(void *data, void *residual,
        const float *weight, void *output, int count, int channels,
        float eps, int dataType, int deviceId, bool draft) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (dataType != fastllm::BFLOAT16 || channels != 4096 || count <= 0 ||
        count % channels ||
        !std::isfinite(eps) || eps <= 0) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, channels * 2, dataType, deviceId, true, rank)) return false;
    // Fold pointer/architecture eligibility into the collective rendezvous:
    // a single unsupported rank must send every peer through the fallback.
    const bool aligned = data && residual && weight && output &&
        (((uintptr_t)data | (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)output) & 15u) == 0;
    auto disjoint = [count](const void *a, const void *b) {
        uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
        return (x > y ? x - y : y - x) >= (size_t)count * 2;
    };
    const int arch = FastllmCudaRuntimeArch();
    // The direct one-CTA-per-row kernel uses only portable packet loads and warp reductions.
    const int rows = count / channels;
    const bool eligible = aligned && (arch == 90 || (size_t)count * 2 <= CustomArMaxBytes()) &&
        ((rows <= 8 && arch >= 70) || arch == 90 || arch == 103) &&
        disjoint(data, residual) && disjoint(data, output) && disjoint(residual, output);
    CustomArPointers pointers{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, dataType,
                                      eligible, pointers)) return false;
    auto *hidden = (CustomArNormBF16 *)residual;
    auto *normed = (CustomArNormBF16 *)output;
    if (draft) {
        if (!state.sm120EightRanks || rows != 7) return false;
        DraftReduceAddNorm7<<<rows, 256, 0, cudaStreamPerThread>>>(pointers, state.allSignals,
            state.allSignals.signals[rank], state.allScratch, hidden, weight, normed, eps, rank);
        if (cudaGetLastError() != cudaSuccess) return false;
        fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::DraftNorm);
        return true;
    }
    const bool twoStage = CustomArUseTwoStage(state.devices.size(), (size_t)count * 2);
    const int threads = twoStage && rows <= 128 ? 256 : 512;
    const int packed = count / 8, ranks = state.devices.size();
    const bool rowLoop = arch == 90 && ((rows > 8 && rows <= 16) || rows > kCustomArMaxBlocks);
    const int work = twoStage ? packed / ranks + packed % ranks : packed;
    const int blocks = std::min(kCustomArMaxBlocks, (work + threads - 1) / threads);
    const bool directRows = rows <= 8 && !(state.sm120EightRanks && rows == 8);
#define CUSTOM_AR_NORM_RANK_CASE(RANKS)                                      \
    case RANKS:                                                             \
        if (rowLoop)                                                        \
            FastllmCustomAllReduceNormRowsKernel<RANKS>                      \
                <<<std::min(rows, kCustomArMaxBlocks), 256, 0, cudaStreamPerThread>>>( \
                    pointers, state.allSignals, state.allSignals.signals[rank], \
                    state.allScratch, hidden, weight, normed, eps, rank, rows, \
                    size_t(rows) * (512 / RANKS + 512 % RANKS) * 16 <= CustomArMaxBytes()); \
        else if (directRows || (RANKS == 2 && rows <= kCustomArMaxBlocks))          \
            FastllmCustomAllReduceRMSNormKernel<RANKS, true>                 \
                <<<rows, 512, 0, cudaStreamPerThread>>>(                    \
                    pointers, state.allSignals, state.allSignals.signals[rank], \
                    state.allScratch, hidden, weight, normed, eps, rank);    \
        else if (rows <= kCustomArMaxBlocks)                                 \
            FastllmCustomAllReduceRMSNormKernel<RANKS, false>                \
                <<<rows, 512, 0, cudaStreamPerThread>>>(                    \
                    pointers, state.allSignals, state.allSignals.signals[rank], \
                    state.allScratch, hidden, weight, normed, eps, rank);    \
        else if (twoStage)                                                  \
            FastllmCustomAllReduceResidualKernel<RANKS, true>                \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    pointers, state.allSignals, state.allSignals.signals[rank], \
                    state.allScratch, hidden, rank, packed);                \
        else                                                                \
            FastllmCustomAllReduceResidualKernel<RANKS, false>               \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    pointers, state.allSignals, state.allSignals.signals[rank], \
                    state.allScratch, hidden, rank, packed);                \
        break
#ifdef FASTLLM_ENABLE_NAIVE_HOPPER_VERIFY
    if (arch == 90 && state.taggedPeer && rows >= 2 && rows <= 16) {
        if (fastllm::cuda_pdl::Follows(fastllm::cuda_pdl::Producer::VerifyExperts)) {
            auto launch = [&](auto small) {
                constexpr auto kernel = HopperTaggedNormRouterInput<decltype(small)::value, true>;
                return fastllm::cuda_launch::LaunchProgrammatic<kernel>(kTaggedPeerBlocks, small ? 512 : 256, 0,
                    cudaStreamPerThread, static_cast<const unsigned *>(data), hidden, weight, normed, eps,
                    rank, rows, state.taggedPeer->View(rank), static_cast<const float *>(nullptr));
            };
            const auto status = rows <= 8 ? launch(std::true_type{}) : launch(std::false_type{});
            if (status != cudaSuccess) {
                FastllmCudaSetThreadError();
                std::fprintf(stderr, "[Fastllm] tagged all-reduce RMSNorm failed on GPU %d: %s.\n",
                             deviceId, cudaGetErrorString(status));
                return false;
            }
        } else {
            LaunchHopperTaggedNorm(data, hidden, weight, normed, eps, rank, rows, state.taggedPeer->View(rank));
        }
    } else
#endif
    switch (ranks) {
        CUSTOM_AR_NORM_RANK_CASE(2);
        CUSTOM_AR_NORM_RANK_CASE(4);
        CUSTOM_AR_NORM_RANK_CASE(6);
        CUSTOM_AR_NORM_RANK_CASE(8);
        default: return false;
    }
#undef CUSTOM_AR_NORM_RANK_CASE
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && !rowLoop && rows > kCustomArMaxBlocks) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(rows);
        config.blockDim = dim3(256);
        config.stream = cudaStreamPerThread;
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attribute;
        config.numAttrs = 1;
        status = cudaLaunchKernelEx(&config, FastllmCustomRMSNormPdlKernel,
            (const CustomArNormBF16 *)hidden, weight, normed, eps);
    }
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr, "[Fastllm] fused all-reduce RMSNorm failed on GPU %d: %s.\n",
                     deviceId, cudaGetErrorString(status));
        return false;
    }
    return true;
#else
    return false;
#endif
}
bool FastllmCudaCustomAllReduceAddRMSNorm(void *data, void *residual, const float *weight,
        void *output, int count, int channels, float eps, int dataType, int deviceId) {
    return CustomReduceAddNorm(data, residual, weight, output, count, channels, eps, dataType, deviceId, false);
}
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
static bool DraftTensor(const fastllm::Data &x, fastllm::DataType type, size_t count, int gpu) {
    if (x.dims.empty() || x.dataType != type || x.Count(0) != count || !x.cudaData ||
        x.dataDevice != fastllm::CUDA || x.dataDeviceIds != std::vector<int>{gpu} ||
        x.strides.size() != x.dims.size() || (reinterpret_cast<uintptr_t>(x.cudaData) & 3))
        return false;
    size_t stride = 1;
    for (int i = int(x.dims.size()) - 1; i >= 0; --i) {
        if (x.strides[i] != stride)
            return false;
        stride *= x.dims[i];
    }
    return true;
}
static void DraftBuffer(fastllm::Data &x, fastllm::DataType type, const std::vector<int> &dims, int gpu) {
    x.dataType = type;
    x.UpdateUnitSize();
    x.Resize(dims);
    x.ToDevice(fastllm::CUDA, {gpu}, false);
    x.Allocate(false);
}
template <class Kernel> static bool DraftGridFits(Kernel kernel, int gpu, int grid = sm120_draft::Grid) {
    int sm = 0, active = 0, coop = 0;
    return cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, gpu) == cudaSuccess &&
           cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, gpu) == cudaSuccess && coop &&
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, sm120_draft::Threads, 0) ==
               cudaSuccess &&
           active * sm >= grid;
}
// All ranks must agree on their operand shapes before packing or entering a peer collective.
static void PackDraftProjections(const fastllm::Data &first, const fastllm::Data &second, bool pairedGateUp,
                                 fastllm::Data &packed, const void *(&sources)[2], int gpu) {
    using namespace sm120_draft;
    const int firstSize = first.Count(0), secondSize = second.Count(0);
    DraftBuffer(packed, fastllm::BFLOAT16, {firstSize + secondSize}, gpu);
    auto *dst = static_cast<uint4 *>(packed.cudaData);
    if (pairedGateUp) {
        PackMlpGateUp<<<firstSize / (4 * 256), 256, 0, cudaStreamPerThread>>>(
            static_cast<const B *>(first.cudaData), reinterpret_cast<uint2 *>(dst));
    } else {
        PackProjection<<<firstSize / (8 * 256), 256, 0, cudaStreamPerThread>>>(
            static_cast<const B *>(first.cudaData), dst, first.dims[1]);
    }
    PackProjection<<<secondSize / (8 * 256), 256, 0, cudaStreamPerThread>>>(
        static_cast<const B *>(second.cudaData), dst + firstSize / 8, second.dims[1]);
    if (cudaPeekAtLastError() != cudaSuccess)
        throw std::runtime_error("SM120 draft weight packing failed");
    sources[0] = first.cudaData;
    sources[1] = second.cudaData;
}
#endif
bool FastllmCudaDraftAttention7(fastllm::Data &activation, fastllm::Data &hidden, const fastllm::Data &qkv,
                                const fastllm::Data &out, const fastllm::Data &qNorm,
                                const fastllm::Data &kNorm, const fastllm::Data &gamma,
                                const fastllm::Data &live, const fastllm::Data &bindings, int layer,
                                float eps, float theta, int gpu, FastllmDraftLayerProjection &storage) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    auto &[packed, workspace, sources] = storage;
    using namespace fastllm;
    using namespace sm120_draft;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    Args a{};
    if (!lease.Acquire(state, 8192, BFLOAT16, gpu, true, a.rank) || !state.sm120EightRanks)
        return false;
    bool ok =
        std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0 &&
        DraftTensor(activation, BFLOAT16, Rows * 4096, gpu) &&
        DraftTensor(hidden, BFLOAT16, Rows * 4096, gpu) && DraftTensor(qkv, BFLOAT16, 768 * 4096, gpu) &&
        qkv.dims == std::vector<int>{768, 4096} && DraftTensor(out, BFLOAT16, 4096 * 512, gpu) &&
        out.dims == std::vector<int>{4096, 512} && !qkv.IsRepacked && !out.IsRepacked &&
        DraftTensor(qNorm, FLOAT32, Dim, gpu) && DraftTensor(kNorm, FLOAT32, Dim, gpu) &&
        DraftTensor(gamma, FLOAT32, 4096, gpu) && DraftTensor(live, INT32, 1, gpu) && layer >= 0 &&
        bindings.cudaData && bindings.dataType == INT32 && bindings.dataDevice == CUDA &&
        bindings.dataDeviceIds == std::vector<int>{gpu} &&
        bindings.GetBytes() >= (layer + 1) * 2 * sizeof(void *) && activation.cudaData != hidden.cudaData;
    ok = ok && DraftGridFits(FusedDraftAttentionSm120, gpu);
    const bool pack = sources[0] != qkv.cudaData || sources[1] != out.cudaData || !packed.cudaData;
    ok = ok && !(pack && FastllmCudaGraphIsCapturingFast());
    if (ok)
        DraftBuffer(workspace, INT32, {int((sizeof(Workspace) + 3) / 4)}, gpu);
    if (!FindOrRegisterCustomArPointers(state, a.rank, workspace.cudaData, Rows * 4096, BFLOAT16, ok,
                                        a.peers))
        return false;
    if (pack)
        PackDraftProjections(qkv, out, false, packed, sources, gpu);
    a.qkv = static_cast<uint4 *>(packed.cudaData);
    a.out = a.qkv + 768 * 4096 / 8;
    a.input = static_cast<const B *>(activation.cudaData);
    a.normed = static_cast<B *>(activation.cudaData);
    a.hidden = static_cast<B *>(hidden.cudaData);
    a.qNorm = static_cast<const float *>(qNorm.cudaData);
    a.kNorm = static_cast<const float *>(kNorm.cudaData);
    a.gamma = static_cast<const float *>(gamma.cudaData);
    a.live = static_cast<const int *>(live.cudaData);
    a.cache = static_cast<B *const *>(bindings.cudaData) + layer * 2;
    a.w = static_cast<Workspace *>(workspace.cudaData);
    a.eps = eps;
    a.theta = theta;
    a.signals = state.allSignals;
    void *args[] = {&a};
    fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::DraftNorm);
    auto err = cudaLaunchCooperativeKernel((const void *)FusedDraftAttentionSm120, Grid, Threads, args, 0,
                                           cudaStreamPerThread);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("SM120 draft attention launch failed: ") +
                                 cudaGetErrorString(err));
    fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::DraftNorm);
    return true;
#else
    return false;
#endif
}
bool FastllmCudaDraftMlp7(const fastllm::Data &input, fastllm::Data &hidden, fastllm::Data &output,
                          const fastllm::Data &gateUp, const fastllm::Data &down, const fastllm::Data &gamma,
                          float eps, int gpu, FastllmDraftLayerProjection &storage) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    auto &[packed, workspace, sources] = storage;
    using namespace fastllm;
    using namespace sm120_draft;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    MlpArgs a{};
    if (!lease.Acquire(state, 8192, BFLOAT16, gpu, true, a.rank) || !state.sm120EightRanks)
        return false;
    auto kernel = FusedDraftMlpSm120;
    bool ok = std::isfinite(eps) && eps > 0 && DraftTensor(input, BFLOAT16, Rows * 4096, gpu) &&
              input.dims.back() == 4096 && input.dims == hidden.dims &&
              DraftTensor(hidden, BFLOAT16, Rows * 4096, gpu) && hidden.cudaData != input.cudaData &&
              DraftTensor(gamma, FLOAT32, 4096, gpu) && gateUp.dims == std::vector<int>{1024, 4096} &&
              DraftTensor(gateUp, BFLOAT16, 1024 * 4096, gpu) && down.dims == std::vector<int>{4096, 512} &&
              DraftTensor(down, BFLOAT16, 4096 * 512, gpu) && !gateUp.IsRepacked && !down.IsRepacked &&
              DraftGridFits(kernel, gpu, MlpGrid);
    const bool pack = !packed.cudaData || sources[0] != gateUp.cudaData || sources[1] != down.cudaData;
    ok = ok && !(pack && FastllmCudaGraphIsCapturingFast());
    if (ok)
        DraftBuffer(workspace, INT32, {int((sizeof(MlpWorkspace) + 3) / 4)}, gpu);
    if (!FindOrRegisterCustomArPointers(state, a.rank, workspace.cudaData, Rows * 4096, BFLOAT16, ok,
                                        a.peers))
        return false;
    if (pack)
        PackDraftProjections(gateUp, down, true, packed, sources, gpu);
    if (&output != &input)
        DraftBuffer(output, BFLOAT16, input.dims, gpu);
    a.input = static_cast<const B *>(input.cudaData);
    a.gateUp = static_cast<const uint2 *>(packed.cudaData);
    a.down = static_cast<const uint4 *>(packed.cudaData) + 1024 * 4096 / 8;
    a.hidden = static_cast<B *>(hidden.cudaData);
    a.normed = static_cast<B *>(output.cudaData);
    a.gamma = static_cast<const float *>(gamma.cudaData);
    a.w = static_cast<MlpWorkspace *>(workspace.cudaData);
    a.signals = state.allSignals;
    a.eps = eps;
    void *args[] = {&a};
    fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::DraftNorm);
    auto err =
        cudaLaunchCooperativeKernel((const void *)kernel, MlpGrid, Threads, args, 0, cudaStreamPerThread);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("SM120 draft MLP launch failed: ") + cudaGetErrorString(err));
    fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::DraftNorm);
    return true;
#else
    return false;
#endif
}
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
namespace {
struct DraftHead120State {
    std::array<int, 8> devices{};
    std::array<sm120_draft::HeadArgs120, 8> ranks{};
    ~DraftHead120State() {
        int old = 0;
        cudaGetDevice(&old);
        for (int rank = 0; rank < 8; ++rank) {
            auto &a = ranks[rank];
            cudaSetDevice(devices[rank]);
            if (a.weight)
                cudaFree(const_cast<uint4 *>(a.weight));
            if (a.epoch)
                cudaFree(a.epoch);
            if (!rank && a.w2)
                cudaFree(const_cast<uint4 *>(a.w2));
            if (!rank && a.scratch)
                cudaFree(a.scratch);
        }
        cudaSetDevice(old);
    }
};
} // namespace
#endif
std::shared_ptr<void> FastllmCudaCreateDraftHead120(const std::vector<int> &devices,
                                                    const std::vector<const fastllm::Data *> &weights,
                                                    const fastllm::Data &w1, const fastllm::Data &w2) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    using namespace sm120_draft;
    if (devices.size() != 8 || weights.size() != 8 || FastllmCudaGraphIsCapturingFast() ||
        !DraftTensor(w1, fastllm::BFLOAT16, HeadVocab * 256, devices.front()) ||
        !DraftTensor(w2, fastllm::BFLOAT16, HeadVocab * 256, devices.front()) || w1.IsRepacked ||
        w2.IsRepacked)
        return {};
    for (int rank = 0; rank < 8; ++rank) {
        const auto *w = weights[rank];
        int major = 0, minor = 0;
        if (!w || w->dims != std::vector<int>{HeadShard, 4096} || w->IsRepacked ||
            !DraftTensor(*w, fastllm::BFLOAT16, HeadShard * 4096, devices[rank]) ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, devices[rank]) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, devices[rank]) != cudaSuccess ||
            major != 12 || minor != 0)
            return {};
    }
    if (!FastllmCudaPeerAccessInit(devices))
        return {};
    auto state = std::make_shared<DraftHead120State>();
    std::copy(devices.begin(), devices.end(), state->devices.begin());
    bool ok = true;
    for (int rank = 0; rank < 8 && ok; ++rank) {
        cudaSetDevice(devices[rank]);
        auto kernel = rank ? FusedDraftHeadProposalSm120<false> : FusedDraftHeadProposalSm120<true>;
        auto &a = state->ranks[rank];
        uint4 *packed = nullptr;
        ok = DraftGridFits(kernel, devices[rank], HeadGrid) &&
             cudaMalloc(&packed, size_t(HeadShard) * 4096 * sizeof(B)) == cudaSuccess;
        a.weight = packed;
        if (!ok)
            break;
        if (!rank) {
            ok = cudaMalloc(&a.scratch, sizeof(ProposalScratch)) == cudaSuccess &&
                 cudaMemsetAsync(a.scratch->ready, 0, sizeof(a.scratch->ready), cudaStreamPerThread) ==
                     cudaSuccess &&
                 cudaMemsetAsync(a.scratch->selected, 0, sizeof(a.scratch->selected), cudaStreamPerThread) ==
                     cudaSuccess &&
                 cudaMemsetAsync(a.scratch->tags, 0, sizeof(a.scratch->tags), cudaStreamPerThread) ==
                     cudaSuccess;
        } else
            a.scratch = state->ranks[0].scratch;
        a.w1 = static_cast<const B *>(w1.cudaData);
        if (!rank && ok) {
            uint4 *biasWeights = nullptr;
            ok = cudaMalloc(&biasWeights, size_t(HeadVocab) * 256 * sizeof(B)) == cudaSuccess;
            a.w2 = biasWeights;
            if (ok) {
                PackProjection<<<HeadVocab / 8, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const B *>(w2.cudaData), biasWeights, 256);
                ok = cudaGetLastError() == cudaSuccess;
            }
        }
        a.rank = rank;
        ok = ok && cudaMalloc(&a.epoch, sizeof(unsigned)) == cudaSuccess &&
             cudaMemsetAsync(a.epoch, 0, sizeof(unsigned), cudaStreamPerThread) == cudaSuccess;
        if (!ok)
            break;
        PackProjection<<<HeadShard * 4096 / (8 * 256), 256, 0, cudaStreamPerThread>>>(
            static_cast<const B *>(weights[rank]->cudaData), packed, 4096);
        ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    }
    cudaSetDevice(devices.front());
    if (ok)
        return state;
    cudaGetLastError();
#endif
    return {};
}
void FastllmCudaLaunchDraftProposal(void *opaque, int rank, const fastllm::Data &normalized,
                                   const fastllm::Data &bindings, int layers) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    using namespace sm120_draft;
    auto a = static_cast<DraftHead120State *>(opaque)->ranks[rank];
    // Single-request binding layout: a K/V pair per layer, one token/length word, then the request.
    a.request = rank ? nullptr : reinterpret_cast<const FastllmDraftSamplingRequest *>(
        static_cast<const uint64_t *>(bindings.cudaData) + 2 * layers + 1);
    a.input = static_cast<const B *>(normalized.cudaData);
    void *args[] = {&a};
    auto kernel = rank ? FusedDraftHeadProposalSm120<false> : FusedDraftHeadProposalSm120<true>;
    fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::DraftNorm);
    auto error =
        cudaLaunchCooperativeKernel((const void *)kernel, HeadGrid, Threads, args, 0, cudaStreamPerThread);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("SM120 draft head launch: ") + cudaGetErrorString(error));
#endif
}
void FastllmCudaReadDraftProposal(void *opaque, int *tokens) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    auto &a = static_cast<DraftHead120State *>(opaque)->ranks[0];
    if (cudaMemcpyAsync(tokens, a.scratch->ids, sizeof(a.scratch->ids), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        throw std::runtime_error("SM120 draft token read failed");
#endif
}

#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
namespace {
struct DraftContext120State {
    std::array<int, 8> devices{};
    std::array<sm120_draft::ContextArgs, 8> args{};
    ~DraftContext120State() {
        int previous;
        cudaGetDevice(&previous);
        for (int r = 0; r < 8; ++r) {
            cudaSetDevice(devices[r]);
            const auto &a = args[r];
            if (a.fc)
                cudaFree(const_cast<uint4 *>(a.fc));
            if (a.peers[r])
                cudaFree(a.peers[r]);
        }
        cudaSetDevice(previous);
    }
};
} // namespace
#endif

std::shared_ptr<void> FastllmCudaCreateDraftContext120(const std::vector<int> &devices,
                                                       const FastllmDraftContextWeights120 (&weights)[8]) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    using namespace sm120_draft;
    using fastllm::BFLOAT16;
    using fastllm::FLOAT32;
    if (devices.size() != 8 || FastllmCudaGraphIsCapturingFast())
        return {};
    for (int r = 0; r < 8; ++r) {
        int gpu = devices[r], major = 0, minor = 0;
        const auto &w = weights[r];
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpu) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, gpu) != cudaSuccess ||
            major != 12 || minor != 0 || !DraftGridFits(FusedDraftContextSm120, gpu, 256) || !w.fc ||
            !w.gamma || w.fc->IsRepacked || w.fc->dims != std::vector<int>{4096, 32768} ||
            !DraftTensor(*w.fc, BFLOAT16, 4096 * 32768, gpu) || !DraftTensor(*w.gamma, FLOAT32, 4096, gpu))
            return {};
        for (int l = 0; l < 5; ++l)
            if (!w.qkv[l] || !w.kNorm[l] || w.qkv[l]->IsRepacked ||
                w.qkv[l]->dims != std::vector<int>{768, 4096} ||
                !DraftTensor(*w.qkv[l], BFLOAT16, 768 * 4096, gpu) ||
                !DraftTensor(*w.kNorm[l], FLOAT32, 128, gpu))
                return {};
    }
    if (!FastllmCudaPeerAccessInit(devices))
        return {};
    auto s = std::make_shared<DraftContext120State>();
    std::copy(devices.begin(), devices.end(), s->devices.begin());
    bool ok = true;
    for (int r = 0; r < 8 && ok; ++r) {
        cudaSetDevice(devices[r]);
        const auto &w = weights[r];
        auto &a = s->args[r];
        uint4 *packed = nullptr;
        ok = cudaMalloc(&packed, size_t(4096 + 1280) * 4096 * sizeof(B)) == cudaSuccess;
        a.fc = packed;
        if (!ok)
            break;
        a.kv = packed + 4096 * 4096 / 8;
        ok = cudaMalloc(&a.peers[r], sizeof(ContextWork)) == cudaSuccess &&
             cudaMemsetAsync(a.peers[r]->ready, 0, sizeof(a.peers[r]->ready), cudaStreamPerThread) ==
                 cudaSuccess;
        if (!ok)
            break;
        a.gamma = static_cast<const float *>(w.gamma->cudaData);
        a.rank = r;
        PackContextFc<<<4096 * 4096 / (8 * 256), 256, 0, cudaStreamPerThread>>>(
            static_cast<const B *>(w.fc->cudaData), packed, r);
        for (int l = 0; l < 5; ++l) {
            a.kNorm[l] = static_cast<const float *>(w.kNorm[l]->cudaData);
            PackProjection<<<256 * 4096 / (8 * 256), 256, 0, cudaStreamPerThread>>>(
                static_cast<const B *>(w.qkv[l]->cudaData) + 512 * 4096,
                packed + size_t(4096 + l * 256) * 4096 / 8, 4096);
        }
        ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    }
    cudaSetDevice(devices.front());
    if (ok) {
        for (auto &a : s->args)
            for (int r = 0; r < 8; ++r)
                a.peers[r] = s->args[r].peers[r];
        return s;
    }
    cudaGetLastError();
#endif
    return {};
}

void FastllmCudaCommitDraftContext120(void *state, int rank, const FastllmDraftContextInput120 &input,
                                      int count, int old, int position, float eps, float theta) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    using namespace sm120_draft;
    auto &a = static_cast<DraftContext120State *>(state)->args[rank];
    a.feature = static_cast<const B *>(input.feature);
    a.nextBindings = static_cast<uint64_t *>(input.nextBindings);
    a.anchor = input.anchor;
    a.request = input.request;
    for (int i = 0; i < 10; ++i)
        a.cache[i] = static_cast<B *>(input.cache[i]);
    a.count = count;
    a.old = old;
    a.position = position;
    a.eps = eps;
    a.theta = theta;
    ++a.epoch;
    void *args[] = {&a};
    auto err = cudaLaunchCooperativeKernel((const void *)FusedDraftContextSm120, 256, Threads, args, 0,
                                           cudaStreamPerThread);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("SM120 draft context: ") + cudaGetErrorString(err));
#endif
}

// A completed producer stream has no outstanding feature writes for peers to wait on.
bool FastllmCudaDraftFeaturesReady120() {
    auto status = cudaStreamQuery(cudaStreamPerThread);
    if (status == cudaSuccess)
        return true;
    if (status != cudaErrorNotReady)
        throw std::runtime_error(std::string("SM120 draft feature readiness: ") + cudaGetErrorString(status));
    return false;
}

// Only a captured embedding with packed bindings can consume device-published inputs.
bool FastllmCudaCanContinueDraftGraph(void *opaque) {
#if defined(FASTLLM_ENABLE_NAIVE_VERIFY_SM120) && CUDART_VERSION >= 12030
    using namespace sm120_draft;
    auto graph = static_cast<cudaGraph_t>(opaque);
    size_t roots = 0, children = 0;
    cudaGraphNode_t embedding = nullptr, attention = nullptr;
#if CUDART_VERSION >= 13000
    auto dependentNodes = cudaGraphNodeGetDependentNodes;
#else
    auto dependentNodes = cudaGraphNodeGetDependentNodes_v2;
#endif
    cudaGraphEdgeData edge{};
    cudaKernelNodeParams kernel{};
    if (cudaGraphGetRootNodes(graph, nullptr, &roots) != cudaSuccess || roots != 1 ||
        cudaGraphGetRootNodes(graph, &embedding, &roots) != cudaSuccess ||
        cudaGraphKernelNodeGetParams(embedding, &kernel) != cudaSuccess ||
        kernel.func != (void *)PrepareDraftEmbeddingSm120 ||
        dependentNodes(embedding, nullptr, nullptr, &children) != cudaSuccess || children != 1 ||
        dependentNodes(embedding, &attention, &edge, &children) != cudaSuccess ||
        cudaGraphKernelNodeGetParams(attention, &kernel) != cudaSuccess ||
        kernel.func != (void *)FusedDraftAttentionSm120) {
        cudaGetLastError();
        return false;
    }
    return true;
#else
    return false;
#endif
}

bool FastllmCudaPrepareDraftEmbedding(const fastllm::Data &id, const fastllm::Data &live,
                                  const fastllm::Data &embedding, const fastllm::Data &mask,
                                  const fastllm::Data &gamma, fastllm::Data &hidden, fastllm::Data &positions,
                                  fastllm::Data &normed, float eps, int gpu) {
#ifdef FASTLLM_ENABLE_NAIVE_VERIFY_SM120
    using namespace sm120_draft;
    using namespace fastllm;
    if (!DraftTensor(id, FLOAT32, 1, gpu) || !DraftTensor(live, INT32, 1, gpu) ||
        embedding.dims.size() != 2 || embedding.dims[1] != 4096 ||
        !DraftTensor(embedding, BFLOAT16, embedding.Count(0), gpu) ||
        !DraftTensor(mask, BFLOAT16, 4096, gpu) || !DraftTensor(gamma, FLOAT32, 4096, gpu))
        return false;
    DraftBuffer(hidden, BFLOAT16, {1, Rows, 4096}, gpu);
    DraftBuffer(normed, BFLOAT16, {1, Rows, 4096}, gpu);
    DraftBuffer(positions, FLOAT32, {1, Rows}, gpu);
    PrepareDraftEmbeddingSm120<<<Rows, Threads, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(id.cudaData), static_cast<const int *>(live.cudaData),
        static_cast<const B *>(embedding.cudaData), static_cast<const B *>(mask.cudaData),
        static_cast<const float *>(gamma.cudaData), static_cast<B *>(hidden.cudaData),
        static_cast<B *>(normed.cudaData), static_cast<float *>(positions.cudaData), eps);
    if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("SM120 draft embedding launch failed");
    fastllm::cuda_pdl::Mark(fastllm::cuda_pdl::Producer::DraftNorm);
    return true;
#else
    return false;
#endif
}

bool FastllmCudaDraftReduceAddNorm7(void *data, void *residual, const float *weight,
        void *output, float eps, int deviceId) {
    return CustomReduceAddNorm(data, residual, weight, output, 7 * 4096, 4096, eps, fastllm::BFLOAT16, deviceId, true);
}

bool FastllmCudaCustomAllReduceAndGather(void *routed, void *dest,
        void *shared, int count, int deviceId) {
    if (count <= 0 || count % 8 ||
        count / 4 > kCustomArThreads * kCustomArMaxBlocks ||
        (size_t)count * sizeof(float) > CustomArMaxBytes()) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, (size_t)count * sizeof(float), fastllm::FLOAT32,
                       deviceId, true, rank)) return false;
    const int ranks = (int)state.devices.size();
    if (count % (ranks * 8)) return false;
    const size_t routedBytes = (size_t)count * 4, sharedBytes = (size_t)count * 2;
    // Rank-local eligibility must participate in the pointer rendezvous: no
    // rank can return early while other ranks wait for its pointer or barrier.
    const bool eligible = routed && dest && shared &&
        (((uintptr_t)routed | (uintptr_t)dest | (uintptr_t)shared) & 15u) == 0 &&
        (routed == dest || CustomArBuffersDisjoint(routed, routedBytes, dest, routedBytes)) &&
        CustomArBuffersDisjoint(routed, routedBytes, shared, sharedBytes) &&
        CustomArBuffersDisjoint(dest, routedBytes, shared, sharedBytes);
    CustomArPointers routedData{}, sharedData{};
    if (!FindOrRegisterCustomArPointers(state, rank, routed, count,
            fastllm::FLOAT32, eligible, routedData) ||
        !FindOrRegisterCustomArPointers(state, rank, shared, count,
            fastllm::BFLOAT16, eligible, sharedData)) return false;
    if (state.taggedPeer && state.taggedPeer->CanUseJoint(count)) {
        const bool launched = state.taggedPeer->LaunchJoint(routed, dest, shared, count, rank);
        if (cudaGetLastError() != cudaSuccess) {
            FastllmCudaSetThreadError();
            return false;
        }
        return launched;
    }
    // Spread small messages across more CTAs without exceeding signal capacity.
    // Larger messages retain the original 512-thread blocks.
    const int threads =
        count / 4 <= 128 * kCustomArMaxBlocks ? 128 : kCustomArThreads;
    const int blocks = (count / 4 + threads - 1) / threads;
#define CUSTOM_AR_GATHER_CASE(RANKS)                                        \
    case RANKS:                                                            \
        FastllmCustomAllReduceAndGatherKernel<RANKS>                        \
            <<<blocks, threads, 0, cudaStreamPerThread>>>(                   \
                routedData, sharedData, state.allSignals,                  \
                state.allSignals.signals[rank], (float4 *)dest,            \
                (uint2 *)shared, rank, count / 4);                         \
        break
    switch (ranks) {
        CUSTOM_AR_GATHER_CASE(2);
        CUSTOM_AR_GATHER_CASE(4);
        CUSTOM_AR_GATHER_CASE(6);
        CUSTOM_AR_GATHER_CASE(8);
        default: return false;
    }
#undef CUSTOM_AR_GATHER_CASE
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr, "[Fastllm] joint reduce/gather failed on GPU %d: %s.\n",
                     deviceId, cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool FastllmCudaCustomAllGatherRows(void *data, int count, int rowElements,
                                   int dataType, int deviceId) {
    if (count <= 0 || rowElements <= 0 || count % rowElements) return false;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    const size_t policyBytes = (size_t)rowElements * typeBytes;
    if (!typeBytes || bytes > CustomArMaxBytes() || policyBytes % 16) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, policyBytes, dataType, deviceId, true, rank)) return false;
    const int ranks = (int)state.devices.size();
    if (bytes % (ranks * 16)) return false;
    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, dataType,
            data && ((uintptr_t)data & 15u) == 0, rankData)) return false;
    const int part = bytes / (ranks * 16);
    const int blocks = std::max(1, std::min(kCustomArMaxBlocks,
        (part + kCustomArThreads - 1) / kCustomArThreads));
    if (state.sm120EightRanks && count / rowElements == 64 && dataType == fastllm::FLOAT32 &&
        part >= kCustomArThreads) {
        FastllmCustomAllGatherInplaceKernel<8, false, true><<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(
            rankData, state.allSignals, state.allSignals.signals[rank], static_cast<uint4 *>(data), rank, part);
        return cudaGetLastError() == cudaSuccess;
    }
#define CUSTOM_AG_RANK_CASE(RANKS)                                           \
    case RANKS:                                                             \
        if (RANKS > 2 && part <= kCustomArThreads / 2)                       \
            FastllmCustomAllGatherInplaceKernel<RANKS, true>                  \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(       \
                    rankData, state.allSignals, state.allSignals.signals[rank], \
                    reinterpret_cast<uint4 *>(data), rank, part);            \
        else                                                                 \
            FastllmCustomAllGatherInplaceKernel<RANKS, false>                 \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(       \
                    rankData, state.allSignals, state.allSignals.signals[rank], \
                    reinterpret_cast<uint4 *>(data), rank, part);            \
        break
    switch (ranks) {
        CUSTOM_AG_RANK_CASE(2);
        CUSTOM_AG_RANK_CASE(4);
        CUSTOM_AG_RANK_CASE(6);
        CUSTOM_AG_RANK_CASE(8);
        default: return false;
    }
#undef CUSTOM_AG_RANK_CASE
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        std::fprintf(stderr, "[Fastllm] custom all-gather launch failed on GPU %d: %s.\n",
                     deviceId, cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool FastllmCudaCustomAllGatherAddRMSNorm(void *data, void *residual,
        const float *weight, void *output, int count, int channels,
        float eps, int dataType, int deviceId) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    // This path reads the owner shards directly and writes the residual;
    // unlike AllReduce it does not use the bounded in-place scratch buffer.
    // Its collective grid is capped below and loops over larger row batches.
    if (dataType != fastllm::BFLOAT16 || channels != 4096 || count <= 0 ||
        count % channels ||
        !std::isfinite(eps) || eps <= 0) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, channels * 2, dataType, deviceId, true, rank)) return false;
    const int rows = count / channels, ranks = state.devices.size();
    const bool aligned = data && residual && weight && output &&
        (((uintptr_t)data | (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)output) & 15u) == 0;
    auto disjoint = [count](const void *a, const void *b) {
        uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
        return (x > y ? x - y : y - x) >= (size_t)count * 2;
    };
    const bool eligible = aligned && FastllmCudaRuntimeArch() == 90 &&
        disjoint(data, residual) && disjoint(data, output) && disjoint(residual, output);
    CustomArPointers pointers{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, dataType,
                                      eligible, pointers)) return false;
    auto *hidden = (CustomArNormBF16 *)residual;
    auto *normed = (CustomArNormBF16 *)output;
    const int rowsPerBlock = rows <= 32 ? 1 : rows <= 64 ? 2 : 4;
    // Once the bounded collective grid would serialize row groups, coalesce
    // the peer reads and residual stores, then let PDL launch one Norm CTA per
    // row. Both paths use the same 256-thread reduction and existing buffers.
    const bool splitNorm = rows > 4 * kCustomArMaxBlocks;
    const int part = ((rows + ranks - 1) / ranks) * (channels / 8);
    const int blocks = std::min(splitNorm ? (part + 511) / 512 :
                               (rows + rowsPerBlock - 1) / rowsPerBlock, kCustomArMaxBlocks);
#define CUSTOM_AG_NORM_RANK_CASE(RANKS)                                      \
    case RANKS:                                                             \
        if (splitNorm)                                                      \
            FastllmCustomAllGatherResidualKernel<RANKS>                      \
            <<<blocks, 512, 0, cudaStreamPerThread>>>(                       \
                pointers, state.allSignals, state.allSignals.signals[rank], \
                hidden, rank, rows);                                       \
        else if (rowsPerBlock == 1)                                         \
            FastllmCustomAllGatherRMSNormKernel<RANKS, 1>                    \
            <<<blocks, 256, 0, cudaStreamPerThread>>>(                       \
                pointers, state.allSignals, state.allSignals.signals[rank], \
                hidden, weight, normed, eps, rank, rows);                   \
        else if (rowsPerBlock == 2)                                         \
            FastllmCustomAllGatherRMSNormKernel<RANKS, 2>                    \
            <<<blocks, 512, 0, cudaStreamPerThread>>>(                       \
                pointers, state.allSignals, state.allSignals.signals[rank], \
                hidden, weight, normed, eps, rank, rows);                   \
        else                                                               \
            FastllmCustomAllGatherRMSNormKernel<RANKS, 4>                    \
            <<<blocks, 1024, 0, cudaStreamPerThread>>>(                      \
                pointers, state.allSignals, state.allSignals.signals[rank], \
                hidden, weight, normed, eps, rank, rows);                   \
        break
    switch (ranks) {
        CUSTOM_AG_NORM_RANK_CASE(2);
        CUSTOM_AG_NORM_RANK_CASE(4);
        CUSTOM_AG_NORM_RANK_CASE(6);
        CUSTOM_AG_NORM_RANK_CASE(8);
        default: return false;
    }
#undef CUSTOM_AG_NORM_RANK_CASE
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && splitNorm) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(rows);
        config.blockDim = dim3(256);
        config.stream = cudaStreamPerThread;
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attribute;
        config.numAttrs = 1;
        status = cudaLaunchKernelEx(&config, FastllmCustomRMSNormPdlKernel,
            (const CustomArNormBF16 *)hidden, weight, normed, eps);
    }
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        // In the split path the residual kernel may already be queued. A
        // fallback would add it twice; only pre-launch rejection returns false.
        throw std::runtime_error(std::string("Fused all-gather RMSNorm launch failed: ") +
                                 cudaGetErrorString(status));
    }
    return true;
#else
    return false;
#endif
}

bool FastllmCudaCustomAllReducePairAdd(void *first, void *second, void *dest,
                                      int count, int dataType, int deviceId) {
    return RunCustomArPairAddCandidate(first, second, dest, count, dataType,
                                       deviceId, true);
}

bool FastllmCudaCustomAllReduceAdd(void *data, void *dest, int count,
                                   int dataType, int deviceId) {
    return RunCustomArAddCandidate(data, dest, count, dataType, deviceId,
                                   true);
}

template <bool Markov>
static bool CustomScalarMax(void *value, int deviceId, int *tokens, const void *embed, float *context, int batch = 1, int steps = 0) {
    if (batch < 1 || batch > 8) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    // Reuse the small-message P2P eligibility; the integer kernel uses exactly
    // the same system-scope barriers as the calibrated float path.
    if (!lease.Acquire(state, batch * sizeof(unsigned long long), fastllm::FLOAT32,
                       deviceId, true, rank)) return false;
    CustomArPointers pointers{};
    // A distinct rendezvous tag prevents pairing a mismatched SUM/MAX round.
    constexpr int scalarMaxRegistration = Markov ? -7 : -2;
    const bool eligible = (!Markov || (tokens && (!context || embed))) && value && (((uintptr_t)value & 7u) == 0);
    if (!FindOrRegisterCustomArPointers(state, rank, value, batch,
            scalarMaxRegistration, eligible, pointers)) return false;
#define CUSTOM_MAX_CASE(N) case N: FastllmCustomScalarMaxUint64Kernel<N, Markov> \
        <<<1, batch * 32, 0, cudaStreamPerThread>>>(pointers, state.allSignals, \
            state.allSignals.signals[rank], (unsigned long long*)value, rank, tokens, \
            static_cast<const __nv_bfloat16 *>(embed), context, steps); break
    switch (state.devices.size()) {
        CUSTOM_MAX_CASE(2);
        CUSTOM_MAX_CASE(4);
        CUSTOM_MAX_CASE(6);
        CUSTOM_MAX_CASE(8);
        default: return false;
    }
#undef CUSTOM_MAX_CASE
    if (cudaGetLastError() != cudaSuccess) { FastllmCudaSetThreadError(); return false; }
    return true;
}

bool FastllmCudaCustomScalarMaxUint64(void *value, int deviceId) {
    return CustomScalarMax<false>(value, deviceId, nullptr, nullptr, nullptr);
}

bool FastllmCudaCustomMarkovWinner(void *value, int device, int *tokens, const void *embed, float *context) {
    return CustomScalarMax<true>(value, device, tokens, embed, context);
}

bool FastllmCudaCustomMarkovWinners(void *values, int device, int *tokens, const void *embed,
                                     float *context, int batch, int steps) {
    return CustomScalarMax<true>(values, device, tokens, embed, context, batch, steps);
}

bool FastllmGetVoltaTaggedPeerTransport(int deviceId, FastllmVoltaTaggedPeerTransport &out) {
    CustomArState &state = GetCustomArState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const int world = static_cast<int>(state.devices.size());
    if (!state.initialized || !state.taggedPeer || !state.taggedPeer->IsVoltaReady() ||
        (world != 2 && world != 4)) {
        return false;
    }
    auto it = state.rankByDevice.find(deviceId);
    if (it == state.rankByDevice.end() || it->second < 0 || it->second >= world) {
        return false;
    }
    const int rank = it->second;
    const TaggedPeerView view = state.taggedPeer->View(rank);
    for (int p = 0; p < 4; ++p) {
        out.peerData[p] = (p < world) ? view.peers.data[p] : nullptr;
        out.devices[p] = (p < world) ? state.devices[p] : -1;
    }
    out.epochs = view.epochs;
    out.slotBytes = view.slotBytes;
    out.frameBytes = view.frameBytes;
    out.rank = rank;
    out.worldSize = world;
    return true;
}

bool FastllmCudaCustomP2PBroadcast4(void *data, int count, int dataType, int rootDevice, int deviceId) {
#if !defined(USE_ROCM)
    if (!data || count <= 0 || (reinterpret_cast<uintptr_t>(data) & 15u) != 0u) return false;
    const size_t elemBytes = CustomArTypeBytes(dataType);
    if (elemBytes == 0) return false;
    const size_t bytes = size_t(count) * elemBytes;
    if (bytes > kCustomBcastFrameBytes || (bytes & 15u) != 0u) return false;
    CustomArState &state = GetCustomArState();
    const size_t nr = state.devices.size();
    if (!state.bcastReady || (nr != 4 && nr != 5) || state.devices[0] != rootDevice) return false;
    auto it = state.rankByDevice.find(deviceId);
    if (it == state.rankByDevice.end() || it->second >= 4) return false;
    const int rank = it->second;
    FastllmCudaSetDevice(deviceId);
    FastllmCustomP2PBroadcastKernel4<<<kCustomBcastBlocks, 256, 0, cudaStreamPerThread>>>(
        data, state.bcastPtrs.buf[rank], state.bcastFlags, state.bcastFlags.flag[rank],
        int(bytes >> 4), rank, state.bcastPtrs);
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaSetThreadError();
        return false;
    }
    return true;
#else
    return false;
#endif
}
