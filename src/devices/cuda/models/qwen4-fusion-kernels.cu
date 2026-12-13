#include "../moe/fastllm-moe-gguf-resident.h"
// SM70, SM75, SM89 and SM120 fused CUDA kernels for Qwen4-35B-A3B speculative decoding and verification.
// Design references: 1CatAI/1Cat-vLLM v1.6.1, csrc/sm70_turbomind/ops (Apache-2.0).
// See sm70_router.cuh and qwen38_gdn_input_batch_sm70.cu for warp scans and
// routing, and hcx_sm70.cu for the single-hop TP4 schedule and local RMS scaling.
// FastLLM uses FP32 routing scores and its own peer buffers and graph dispatch.
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-fp16-mma884.cuh"
#include "devices/cuda/fastllm-fp8-sm70.cuh"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "../linear/fastllm-nvfp4-gate-s884.cuh"
#include "devices/cuda/fastllm-mma16816.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "qwen4-sm120-fp8-moe.cuh"
#include "../linear/fastllm-fp8-float-tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <mutex>
#include <unordered_map>

bool FastllmCudaGetSm70Nvfp4ExpertTables(fastllm::Data **weights, int count, int hidden, int inter,
                                         uint8_t **&gateWeights, uint8_t **&downWeights);

// Keep the device passes in sync with DecodeFusion::hasLocalKernels.
// The host pass needs the declarations for all supported images.
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define QWEN4_LOCAL_FUSION_IMAGE 1
#else
#define QWEN4_LOCAL_FUSION_IMAGE 0
#endif

// Ada and Blackwell use the same m16n8k16 half MMA register layout.
// Packed FP32 arithmetic is still restricted to Blackwell.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define QWEN4_VERIFY_MMA 1
#else
#define QWEN4_VERIFY_MMA 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890)
#define QWEN4_GDN_PRECONVOLVED 1
#else
#define QWEN4_GDN_PRECONVOLVED 0
#endif

namespace fastllm::mma16816 {
// The dense checkpoint supplies independent, row-major [N,K] expert matrices.
// Load a quad's 32 K elements directly, with the same K permutation for W and X.
template<int K, int Splits>
__device__ __forceinline__ void halfExpert(float *acc, const uint8_t *weights, int tile,
                                           const half *x, int split) {
    static_assert(K % (32 * Splits) == 0);
    const int lane = threadIdx.x & 31;
    const half *w = reinterpret_cast<const half *>(weights) + (tile * 32 + (lane >> 2)) * K;
#pragma unroll 2
    for (int k = split * 32 + (lane & 3) * 8; k < K; k += Splits * 32) {
        const uint4 a = x ? __ldg(reinterpret_cast<const uint4 *>(x + k)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const half *p = w + j * 16 * K + k;
            const uint4 lo = __ldg(reinterpret_cast<const uint4 *>(p));
            const uint4 hi = __ldg(reinterpret_cast<const uint4 *>(p + 8 * K));
            mma(acc + 4 * j, lo.x, hi.x, lo.y, hi.y, a.x, a.y);
            mma(acc + 4 * j, lo.z, hi.z, lo.w, hi.w, a.z, a.w);
        }
    }
}


// [32 output channels, 8 positions] tile. All four K segments are
// cooperatively consumed by the warp, so no post-MMA shuffle is needed.
__device__ __forceinline__ void project32(float *d, const uint4 *w, uint4 x) {
#pragma unroll
    for (int j=0; j<2; j++) {
        const uint4 a=w[2*j], b=w[2*j+1];
        mma(d+4*j, a.x,b.x,a.y,b.y,x.x,x.y);
        mma(d+4*j, a.z,b.z,a.w,b.w,x.z,x.w);
    }
}
}
namespace fastllm::qwen4 {

#if CUDART_VERSION >= 12000 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define Q4_GRID_CONSTANT __grid_constant__
#else
#define Q4_GRID_CONSTANT
#endif

// The FP8 HC and router kernels can prefetch weights before their input
// is ready. Fall back to an ordinary launch only if the launch mode is rejected.
template<bool Pdl = true, class Kernel, class... Args>
static bool LaunchVerifyKernel(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
#if CUDART_VERSION >= 12000
    if constexpr (Pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        const auto err = cudaLaunchKernelEx(&cfg, kernel, args...);
        if (err == cudaSuccess) return true;
        if (err != cudaErrorNotSupported && err != cudaErrorInvalidValue) return false;
        cudaGetLastError();
    }
#endif
    kernel<<<grid, block, 0, stream>>>(args...);
    return cudaGetLastError() == cudaSuccess;
}

// Use the original E4M3 bytes with FP32 128x128 scales. CUDA Graph nodes
// own a copy of the small scale tables, so no secondary weight layout or
// asynchronous host staging is needed on replay.
struct NoBlockScales {};
template<int N>
static bool ReadBlockScales(const Data &w, int out, int k, int device, float (&scales)[N]) {
    if (w.dataType != FP8_E4M3 || w.dataDevice != CUDA || !w.cudaData || w.multiDeviceData ||
        w.dataDeviceIds.size() != 1 || w.dataDeviceIds.front() != device ||
        w.dims.size() != 2 || w.dims[0] != out || w.dims[1] != k || (uintptr_t(w.cudaData) & 15) ||
        w.IsRepacked || w.blockM != 128 || w.blockK < std::min(128, out) ||
        (out > 128 && w.blockK != 128) || k % 128 || ((out+127)/128)*(k/128) != N ||
        w.scales.size() != N || FastllmCudaHasFp8MarlinLayout(w)) return false;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(w.scales[i]) || w.scales[i] < 0.f) return false;
        scales[i] = w.scales[i];
    }
    return true;
}

bool Sm70StrictReduction() {
    // Capture and replay must agree. Cache only the option, never the current device.
    static const bool enabled = [] {
        const char *value = std::getenv("FASTLLM_SM70_STRICT_REDUCTION");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && FastllmCudaRuntimeArch() == 70;
}

bool DecodeFusion::parallelPrefill(int world) const {
    return arch == 70 && (world == 2 || world == 4) && !Sm70StrictReduction();
}

bool DecodeFusion::fusedMtp(int world) const {
    return arch == 70 && (world == 2 || world == 4) && !Sm70StrictReduction();
}

namespace {

// Keep older allocations alive for captured shapes until the inference
// worker exits. Growth is geometric and only permitted before capture.
struct VerifyTileDeleter {
    void operator()(void *p) const noexcept { cudaFree(p); }
};

template<class T> static T *VerifyTiles(int device, int count) {
    using Buffer = std::unique_ptr<T, VerifyTileDeleter>;
    struct Pool {
        int capacity = 0;
        std::vector<Buffer> blocks;
    };
    static thread_local std::unordered_map<int, Pool> pools;
    auto &pool = pools[device];
    if (pool.capacity >= count) return pool.blocks.back().get();
    if (FastllmCudaGraphIsCapturingFast() || device != FastllmCudaGetDevice()) return nullptr;
    int capacity = 1;
    while (capacity < count) capacity *= 2;
    T *buffer = nullptr;
    const size_t bytes = sizeof(T) * capacity;
    if (cudaMalloc(&buffer, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    Buffer allocation(buffer);
    if (cudaMemsetAsync(buffer, 0, bytes, cudaStreamPerThread) != cudaSuccess) return nullptr;
    pool.blocks.emplace_back(std::move(allocation));
    pool.capacity = capacity;
    return buffer;
}

// The grid barriers below need 64 resident CTAs. Fall back on smaller GPUs.
static bool CanRunVerifyCohort(int device) {
    static thread_local int last = -1, sms = 0;
    if (device != last) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
        last = device;
    }
    return sms >= 64;
}

template <typename Launch>
static void DispatchSm70Reduction(Launch launch) {
    if (Sm70StrictReduction()) launch(std::true_type{});
    else launch(std::false_type{});
}

struct alignas(16) Sm70MoeRouteMeta {
    float routerPartials[8][8 * 256]; // Split-K<=8 router logit partials (64 KB)
    alignas(16) half inputHalf[8][2048]; // L2-cached FP16 copy of input for W13 (32 KB)
    float sharedGateProb[8];          // sigmoid(input @ shared_gate_w^T)
    int32_t uniqueExperts[64];        // active unique expert IDs (<= 64)
    int32_t uniqueOffsets[65];        // CSR offsets into routeTokens / routeScores
    int32_t routeTokens[64];          // token index (0..rows-1) for grouped route pos
    float routeScores[64];            // normalized weight for grouped route pos
    int32_t rowTopIds[64];            // per-row top-8 expert IDs written by Last8 parallel CTAs
    float rowTopScores[64];           // per-row top-8 softmax weights written by Last8 parallel CTAs
    int32_t numUnique;                // number of unique active experts (<= 64)
    int32_t downCount;                // gate/up batches reused by FP8-shared down
    int32_t pad[2];
    // Local offsets for each expert. Adjacent tiles can share a W13 fetch
    // without changing W2 reduction order or the per-request slot layout.
    int spans[256];
};

struct alignas(128) Sm70W2Scratch {
    float accum[8][2048];
    int tileDone[64];
    int scaleUnsafeFlag;
    alignas(16) half zeroRow2048[2048];
};

struct Sm70W2ScratchOrdered : Sm70W2Scratch {
    float splitSum[5][8][2048];
};

static std::mutex gSm70SafeScale14Mutex;
static std::unordered_map<uint8_t **, bool> gSm70SafeScale14Cache;

__global__ void Sm70CheckNvfp4SafeScale14Kernel(
        uint8_t *const * __restrict__ table,
        size_t scaleOffsetU32,
        int numScalesPerExpert,
        int * __restrict__ unsafeFlag) {
    const int e = blockIdx.x;
    const uint32_t *w = reinterpret_cast<const uint32_t *>(table[e]);
    const half *scales = reinterpret_cast<const half *>(w + scaleOffsetU32);
    int bad = 0;
    for (int i = threadIdx.x; i < numScalesPerExpert; i += blockDim.x) {
        const float v = __half2float(__ldg(scales + i));
        if (!isfinite(v) || fabsf(v) > 3.99f) {
            bad = 1;
            break;
        }
    }
    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) {
        atomicOr(unsafeFlag, 1);
    }
}

static bool IsSm70TableSafeScale14(
        uint8_t **table, int experts, size_t scaleOffsetU32, int numScalesPerExpert,
        Sm70W2Scratch *w2Ws, cudaStream_t stream) {
    if (!table || !w2Ws || experts <= 0) return false;
    {
        std::lock_guard<std::mutex> lock(gSm70SafeScale14Mutex);
        auto it = gSm70SafeScale14Cache.find(table);
        if (it != gSm70SafeScale14Cache.end()) return it->second;
    }
    if (FastllmCudaGraphIsCapturingFast()) return false;
    if (cudaMemsetAsync(&w2Ws->scaleUnsafeFlag, 0, sizeof(int), stream) != cudaSuccess) return false;
    Sm70CheckNvfp4SafeScale14Kernel<<<experts, 256, 0, stream>>>(
        table, scaleOffsetU32, numScalesPerExpert, &w2Ws->scaleUnsafeFlag);
    int hUnsafe = 1;
    if (cudaMemcpyAsync(&hUnsafe, &w2Ws->scaleUnsafeFlag, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const bool safe = (hUnsafe == 0);
    std::lock_guard<std::mutex> lock(gSm70SafeScale14Mutex);
    gSm70SafeScale14Cache[table] = safe;
    return safe;
}

static std::mutex gSm70W2ScratchMutex;
static std::unordered_map<int, Sm70W2Scratch *> gSm70W2Scratch;

static Sm70W2Scratch *GetSm70W2Scratch(int device) {
    thread_local int cachedDev = -1;
    thread_local Sm70W2Scratch *cachedWs = nullptr;
    if (cachedDev == device && cachedWs) return cachedWs;
    std::lock_guard<std::mutex> lock(gSm70W2ScratchMutex);
    auto it = gSm70W2Scratch.find(device);
    if (it != gSm70W2Scratch.end()) {
        cachedDev = device;
        cachedWs = it->second;
        return cachedWs;
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != device && cudaSetDevice(device) != cudaSuccess) return nullptr;
    Sm70W2Scratch *ws = nullptr;
    const size_t bytes = Sm70StrictReduction() ? sizeof(Sm70W2ScratchOrdered) : sizeof(Sm70W2Scratch);
    if (cudaMalloc(&ws, bytes) != cudaSuccess ||
        cudaMemset(ws, 0, bytes) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        if (ws) cudaFree(ws);
        if (prev >= 0 && prev != device) cudaSetDevice(prev);
        return nullptr;
    }
    if (prev >= 0 && prev != device) cudaSetDevice(prev);
    gSm70W2Scratch[device] = ws;
    cachedDev = device;
    cachedWs = ws;
    return ws;
}

template <int Pair>
__device__ __forceinline__ unsigned DecodePairFast(unsigned word, half2 sc14) {
    const unsigned pair = word >> (4 * Pair);
    const unsigned bits = ((pair << 12) & 0x80008000u) | ((pair << 9) & 0x0e000e00u);
    half2 weights;
    memcpy(&weights, &bits, sizeof(weights));
    weights = __hmul2(weights, sc14);
    unsigned packed;
    memcpy(&packed, &weights, sizeof(packed));
    return packed;
}

__device__ __forceinline__ void Decode2E4M3Scale14(
        uint16_t u01, half2 gPow8, half2 kPow14, half2 &sc0, half2 &sc1) {
    const uint32_t packed = ((uint32_t(u01) & 0xffu) << 7) | ((uint32_t(u01) & 0xff00u) << 15);
    half2 h;
    memcpy(&h, &packed, 4);
    h = __hmul2(__hmul2(h, gPow8), kPow14);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

__device__ __forceinline__ float LoadGlobalCgF32(const float *p) {
    float v = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ float4 LoadGlobalCgF32x4(const float *p) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ uint4 LoadGlobalCsU4(const uint4 *p) {
    uint4 v{0u, 0u, 0u, 0u};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ uint16_t LoadGlobalCsU16(const uint16_t *p) {
    uint16_t v = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ float4 LoadGlobalCsF32x4(const float4 *p) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ void StoreGlobalCsF32x4(float4 *p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *p = v;
#endif
}

__device__ __forceinline__ uint32_t PackRouterValU32Sm70(float v) {
    if (!isfinite(v)) v = -1.0e38f;
    v = v + 0.0f;
    uint32_t u = __float_as_uint(v);
    u ^= (u >> 31) ? 0xffffffffu : 0x80000000u;
    return u;
}

__device__ __forceinline__ uint64_t PackRouterKeySm70(float v, int eid) {
    return (uint64_t(PackRouterValU32Sm70(v)) << 9) | uint64_t(255 - eid);
}

__device__ __forceinline__ float UnpackRouterValSm70(uint64_t key) {
    uint32_t u = uint32_t(key >> 9);
    u ^= (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(u);
}

// Kernel 1: 80-CTA Split-K=2 Volta m8n8k4 TC Router GEMM + Parallel SharedExpert W13+SwiGLU!
// CTAs 0..63 (512 warps): Router GEMM + FP16 inputHalf cache + Last-CTA Top8 + Route Grouping.
// CTAs 64..79 (16 CTAs on the 16 otherwise-idle V100 SMs!): SharedExpert W13+SwiGLU (+ SharedGate on CTA 64)!
// Fallback (when sharedGateUpW == nullptr): 65 CTAs (CTA 64 = SharedGate only).
__global__ __launch_bounds__(256, 2)
void Qwen4Sm70RouterTop8GroupSharedGateKernel(
        const float * __restrict__ input,
        const half * __restrict__ routerW,
        const half * __restrict__ sharedGateW,
        const half * __restrict__ sharedGateUpW,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        half * __restrict__ sharedAct,
        Sm70MoeRouteMeta * __restrict__ meta,
        int * __restrict__ arriveCounter,
        int rows, int hidden, int inter, float routeScale) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x; // 0..63 Router, 64..79 parallel SharedExpert W13+SwiGLU (+ SharedGate on 64)

    __shared__ union {
        float routerSmem[8][64];
        float sShared[2][4][64];
    } gemmSmem;

    auto runSharedGate = [&]() {
        if (warp < rows) {
            const int r = warp;
            const float * __restrict__ xRow = input + size_t(r) * hidden;
            float acc = 0.0f;
            for (int k = lane * 4; k < hidden; k += 128) {
                const uint2 wRaw = __ldg(reinterpret_cast<const uint2 *>(sharedGateW + k));
                const half2 *wh = reinterpret_cast<const half2 *>(&wRaw);
                const float2 w0 = __half22float2(wh[0]);
                const float2 w1 = __half22float2(wh[1]);
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(xRow + k));
                acc = fmaf(xv.x, w0.x, acc);
                acc = fmaf(xv.y, w0.y, acc);
                acc = fmaf(xv.z, w1.x, acc);
                acc = fmaf(xv.w, w1.y, acc);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
            if (lane == 0) {
                meta->sharedGateProb[r] = 1.0f / (1.0f + expf(-acc));
            }
        }
    };

    if (bid >= 64) {
        const int sCta = bid - 64; // 0..15
        if (sCta == 0) runSharedGate();
        if (!sharedGateUpW || !sharedAct) return;
        // 16 CTAs (sCta in 0..15 -> 8 cols/CTA = 128 cols, 4 K-warps/side) compute SharedExpert W13+SwiGLU!
        const int side = warp >> 2;   // 0 = gate, 1 = up
        const int split = warp & 3;   // 0..3 along K=2048
        const int qp = (lane >> 2) & 3;
        const int rLane = (lane & 3) | ((lane & 16) >> 2);
        const int colBase = sCta * 8;
        const half * __restrict__ wRow = sharedGateUpW + size_t(side * inter + colBase + rLane) * hidden;
        const bool validRow = (rLane < rows);
        const float * __restrict__ xRow = validRow ? (input + size_t(rLane) * hidden) : nullptr;
        const int totalSteps = hidden >> 5;
        const int perWarp = totalSteps >> 2;
        const int sBegin = split * perWarp;
        const int sEnd = sBegin + perWarp;
        float acc[8] = {};
        for (int s = sBegin; s < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = fp16_mma884::LoadInput8Half<float>(xRow + k0);
                a1 = fp16_mma884::LoadInput8Half<float>(xRow + k0 + 32);
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                gemmSmem.sShared[side][split][rr * 8 + cc] = acc[i];
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const float gate = (gemmSmem.sShared[0][0][tid] + gemmSmem.sShared[0][1][tid]) +
                               (gemmSmem.sShared[0][2][tid] + gemmSmem.sShared[0][3][tid]);
            const float up   = (gemmSmem.sShared[1][0][tid] + gemmSmem.sShared[1][1][tid]) +
                               (gemmSmem.sShared[1][2][tid] + gemmSmem.sShared[1][3][tid]);
            const float act = (gate / (1.0f + __expf(-gate))) * up;
            sharedAct[size_t(rr) * inter + colBase + cc] = __float2half_rn(act);
        }
        return;
    }

    // Parallel FP32->FP16 inputHalf caching across CTAs 0..63 (32 floats/row per CTA -> 8 float4/row!)
    if (hidden == 2048) {
        const int r = tid >> 3;     // 0..31
        const int v4 = tid & 7;     // 0..7 (8 float4 = 32 floats)
        if (r < rows) {
            const int kOff = bid * 32 + v4 * 4;
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(input + size_t(r) * 2048 + kOff));
            const half2 h0 = __floats2half2_rn(xv.x, xv.y);
            const half2 h1 = __floats2half2_rn(xv.z, xv.w);
            *reinterpret_cast<uint2 *>(&meta->inputHalf[r][kOff]) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&h0),
                *reinterpret_cast<const uint32_t *>(&h1));
        }
    }

    // 32 colTiles x 2 split-K halves = 64 CTAs, 8 warps along K (specialized unrolled hidden=2048 fast path!)
    {
        const int colTile = bid & 31;
        const int sp = bid >> 5;
        const int qp = (lane >> 2) & 3;
        const int rLane = (lane & 3) | ((lane & 16) >> 2);
        const int colBase = colTile * 8;
        const int col = colBase + rLane;
        const half * __restrict__ wRow = routerW + size_t(col) * hidden;
        const bool validRow = (rLane < rows);
        const float * __restrict__ xRow = validRow ? (input + size_t(rLane) * hidden) : nullptr;

        float acc[8] = {};
        if (hidden == 2048) {
            const int sBegin = sp * 32 + warp * 4;
#pragma unroll
            for (int st = 0; st < 4; st += 2) {
                const int k0 = ((sBegin + st) << 5) + (qp << 3);
                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
                uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
                if (validRow) {
                    a0 = fp16_mma884::LoadInput8Half<float>(xRow + k0);
                    a1 = fp16_mma884::LoadInput8Half<float>(xRow + k0 + 32);
                }
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
        } else {
            const int totalSteps = hidden >> 5;
            const int halfSteps = totalSteps >> 1;
            const int stepBase = sp * halfSteps;
            const int perWarp = halfSteps >> 3;
            const int rem = halfSteps & 7;
            const int sBegin = stepBase + warp * perWarp + (warp < rem ? warp : rem);
            const int sEnd = sBegin + perWarp + (warp < rem ? 1 : 0);
            int s = sBegin;
            for (; s + 1 < sEnd; s += 2) {
                const int k0 = (s << 5) + (qp << 3);
                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
                uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
                if (validRow) {
                    a0 = fp16_mma884::LoadInput8Half<float>(xRow + k0);
                    a1 = fp16_mma884::LoadInput8Half<float>(xRow + k0 + 32);
                }
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
            for (; s < sEnd; ++s) {
                const int kOff = (s << 5) + (qp << 3);
                const uint4 w = __ldg(reinterpret_cast<const uint4 *>(wRow + kOff));
                const uint4 a = validRow ? fp16_mma884::LoadInput8Half<float>(xRow + kOff) : make_uint4(0, 0, 0, 0);
                fp16_mma884::Mma884(acc, a.x, a.y, w.x, w.y);
                fp16_mma884::Mma884(acc, a.z, a.w, w.z, w.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                gemmSmem.routerSmem[warp][rr * 8 + cc] = acc[i];
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const float sum = ((gemmSmem.routerSmem[0][tid] + gemmSmem.routerSmem[1][tid]) +
                               (gemmSmem.routerSmem[2][tid] + gemmSmem.routerSmem[3][tid])) +
                              ((gemmSmem.routerSmem[4][tid] + gemmSmem.routerSmem[5][tid]) +
                               (gemmSmem.routerSmem[6][tid] + gemmSmem.routerSmem[7][tid]));
            meta->routerPartials[sp][rr * 256 + colBase + cc] = sum;
        }
    }

    __threadfence();
    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sIsLast = (arr == 64) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (!sIsLast) return;

    // Last CTA: 8 warps compute Top-8 softmax for all <=8 rows simultaneously in 1 pass (ZERO stack spill!).
    __shared__ int32_t sIds[64];
    __shared__ float sScores[64];
    if (warp < rows) {
        const int r = warp;
        const float *p0 = meta->routerPartials[0] + r * 256;
        const float *p1 = meta->routerPartials[1] + r * 256;
        float4 a0, a1, b0, b1;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "l"(p0 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(b0.x), "=f"(b0.y), "=f"(b0.z), "=f"(b0.w) : "l"(p1 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "l"(p0 + 128 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(b1.x), "=f"(b1.y), "=f"(b1.z), "=f"(b1.w) : "l"(p1 + 128 + lane * 4));

        uint64_t k0 = PackRouterKeySm70(a0.x + b0.x, lane * 4 + 0);
        uint64_t k1 = PackRouterKeySm70(a0.y + b0.y, lane * 4 + 1);
        uint64_t k2 = PackRouterKeySm70(a0.z + b0.z, lane * 4 + 2);
        uint64_t k3 = PackRouterKeySm70(a0.w + b0.w, lane * 4 + 3);
        uint64_t k4 = PackRouterKeySm70(a1.x + b1.x, 128 + lane * 4 + 0);
        uint64_t k5 = PackRouterKeySm70(a1.y + b1.y, 128 + lane * 4 + 1);
        uint64_t k6 = PackRouterKeySm70(a1.z + b1.z, 128 + lane * 4 + 2);
        uint64_t k7 = PackRouterKeySm70(a1.w + b1.w, 128 + lane * 4 + 3);

        auto cswap = [](uint64_t &x, uint64_t &y) {
            const uint64_t hi = x > y ? x : y;
            const uint64_t lo = x > y ? y : x;
            x = hi; y = lo;
        };
        cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
        cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
        cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
        cswap(k1, k5); cswap(k2, k6);
        cswap(k1, k4); cswap(k3, k6);
        cswap(k2, k4); cswap(k3, k5);
        cswap(k3, k4);

        float myTopVal = -1.0e38f;
        int myTopId = 0;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint64_t wK = k0;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
                if (oK > wK) wK = oK;
            }
            if (k0 == wK) {
                k0 = k1; k1 = k2; k2 = k3; k3 = k4;
                k4 = k5; k5 = k6; k6 = k7; k7 = 0ull;
            }
            if (lane == step) {
                myTopVal = UnpackRouterValSm70(wK);
                myTopId = 255 - int(wK & 511ull);
            }
        }
        const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
        const float val = (lane < 8 && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
        float sum = val;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < 8) {
            const float sc = val / sum * routeScale;
            outIndex[r * 8 + lane] = myTopId;
            outScore[r * 8 + lane] = sc;
            sIds[r * 8 + lane] = myTopId;
            sScores[r * 8 + lane] = sc;
        }
    }
    __syncthreads();

    // Compact unique-expert route grouping for 256 experts (1 expert per thread!).
    __shared__ int sCount[256];
    __shared__ int sOff[256];
    __shared__ int sWarpCnt[8];
    __shared__ int sWarpAct[8];

    sCount[tid] = 0;
    __syncthreads();

    const int routes = rows * 8;
    int myExp = -1, myRank = 0;
    if (tid < routes) {
        myExp = sIds[tid];
        if ((unsigned)myExp < 256u) {
            myRank = atomicAdd(&sCount[myExp], 1);
        }
    }
    __syncthreads();

    const int c0 = sCount[tid];
    const int a0 = c0 > 0 ? 1 : 0;
    int scanCnt = c0;
    int scanAct = a0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, scanCnt, d);
        const int va = __shfl_up_sync(0xffffffffu, scanAct, d);
        if (lane >= d) { scanCnt += vc; scanAct += va; }
    }
    if (lane == 31) {
        sWarpCnt[warp] = scanCnt;
        sWarpAct[warp] = scanAct;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int wc = sWarpCnt[lane], wa = sWarpAct[lane];
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int vc = __shfl_up_sync(0xffu, wc, d);
            const int va = __shfl_up_sync(0xffu, wa, d);
            if (lane >= d) { wc += vc; wa += va; }
        }
        sWarpCnt[lane] = wc;
        sWarpAct[lane] = wa;
    }
    __syncthreads();
    const int baseCnt = (warp > 0 ? sWarpCnt[warp - 1] : 0) + scanCnt - c0;
    const int baseAct = (warp > 0 ? sWarpAct[warp - 1] : 0) + scanAct - a0;
    sOff[tid] = baseCnt;
    if (a0) {
        meta->uniqueExperts[baseAct] = tid;
        meta->uniqueOffsets[baseAct] = baseCnt;
    }
    if (tid == 255) {
        const int totalAct = baseAct + a0;
        meta->numUnique = totalAct;
        meta->uniqueOffsets[totalAct] = routes;
    }
    __syncthreads();

    if (tid < routes && (unsigned)myExp < 256u) {
        const int pos = sOff[myExp] + myRank;
        meta->routeTokens[pos] = tid >> 3;
        meta->routeScores[pos] = sScores[tid];
    }
#endif
}

// Specialized FP16-input 80-CTA Router + SharedExpert W13+SwiGLU + SharedGate + Top8 + Route Grouping (hidden=2048, inter=128).
// Eliminates all FP32->FP16 input conversions and meta->inputHalf writes; compiles <= 64 regs (4 blocks/SM)!
template <int kInter = 128>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70Router2048HalfKernel(
        const half * __restrict__ input,
        const half * __restrict__ routerW,
        const half * __restrict__ sharedGateW,
        const half * __restrict__ sharedGateUpW,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        half * __restrict__ sharedAct,
        Sm70MoeRouteMeta * __restrict__ meta,
        int * __restrict__ arriveCounter,
        int rows, float routeScale) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const bool validRow = (rLane < rows);
    const half * __restrict__ xRow = validRow ? (input + size_t(rLane) * kHidden) : nullptr;

    __shared__ union {
        float routerSmem[8][64];
        float sShared[2][4][64];
    } gemmSmem;

    auto runSharedGateHalf = [&]() {
        if (warp < rows) {
            const half * __restrict__ sgRow = input + size_t(warp) * kHidden;
            float acc = 0.0f;
#pragma unroll 4
            for (int k = lane * 8; k < kHidden; k += 256) {
                const uint4 wRaw = __ldg(reinterpret_cast<const uint4 *>(sharedGateW + k));
                const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(sgRow + k));
                const half2 *wh = reinterpret_cast<const half2 *>(&wRaw);
                const half2 *xh = reinterpret_cast<const half2 *>(&xRaw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __half22float2(wh[j]);
                    const float2 xf = __half22float2(xh[j]);
                    acc = fmaf(xf.x, wf.x, acc);
                    acc = fmaf(xf.y, wf.y, acc);
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
            if (lane == 0) meta->sharedGateProb[warp] = 1.0f / (1.0f + expf(-acc));
        }
    };

    if (bid >= 64) {
        if (bid == 64) runSharedGateHalf();
        const int sCta = bid - 64; // 0..15
        const int side = warp >> 2;
        const int split = warp & 3;
        const int colBase = sCta * 8;
        const half * __restrict__ wRow = sharedGateUpW + size_t(side * kInter + colBase + rLane) * kHidden;
        const int sBegin = split * 16;
        float acc[8] = {};
        if (rows == 8) {
#pragma unroll 4
            for (int st = 0; st < 16; st += 2) {
                const int k0 = ((sBegin + st) << 5) + (qp << 3);
                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
                const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0));
                const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0 + 32));
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
        } else {
            for (int st = 0; st < 16; st += 2) {
                const int k0 = ((sBegin + st) << 5) + (qp << 3);
                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
                uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
                if (validRow) {
                    a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0 + 32));
                }
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                gemmSmem.sShared[side][split][rr * 8 + cc] = acc[i];
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const float gate = (gemmSmem.sShared[0][0][tid] + gemmSmem.sShared[0][1][tid]) +
                               (gemmSmem.sShared[0][2][tid] + gemmSmem.sShared[0][3][tid]);
            const float up   = (gemmSmem.sShared[1][0][tid] + gemmSmem.sShared[1][1][tid]) +
                               (gemmSmem.sShared[1][2][tid] + gemmSmem.sShared[1][3][tid]);
            const float act = (gate / (1.0f + __expf(-gate))) * up;
            sharedAct[size_t(rr) * kInter + colBase + cc] = __float2half_rn(act);
        }
        return;
    }

    // CTAs 0..63: 32 colTiles x 2 split-K halves, pure FP16 Mma884
    const int colTile = bid & 31;
    const int sp = bid >> 5;
    const int colBase = colTile * 8;
    const half * __restrict__ wRow = routerW + size_t(colBase + rLane) * kHidden;
    float acc[8] = {};
    const int sBegin = sp * 32 + warp * 4;
    if (rows == 8) {
#pragma unroll
        for (int st = 0; st < 4; st += 2) {
            const int k0 = ((sBegin + st) << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0 + 32));
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    } else {
#pragma unroll
        for (int st = 0; st < 4; st += 2) {
            const int k0 = ((sBegin + st) << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0 + 32));
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            gemmSmem.routerSmem[warp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = ((gemmSmem.routerSmem[0][tid] + gemmSmem.routerSmem[1][tid]) +
                           (gemmSmem.routerSmem[2][tid] + gemmSmem.routerSmem[3][tid])) +
                          ((gemmSmem.routerSmem[4][tid] + gemmSmem.routerSmem[5][tid]) +
                           (gemmSmem.routerSmem[6][tid] + gemmSmem.routerSmem[7][tid]));
        meta->routerPartials[sp][rr * 256 + colBase + cc] = sum;
    }

    __threadfence();
    __syncthreads();

    __shared__ int sArr;
    if (tid == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sArr = arr;
        if (arr == 64) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (sArr != 64) return;

    __shared__ int32_t sIds[64];
    __shared__ float sScores[64];
    if (warp < rows) {
        const int r = warp;
        const float *p0 = meta->routerPartials[0] + r * 256;
        const float *p1 = meta->routerPartials[1] + r * 256;
        float4 a0, a1, b0, b1;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "l"(p0 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(b0.x), "=f"(b0.y), "=f"(b0.z), "=f"(b0.w) : "l"(p1 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "l"(p0 + 128 + lane * 4));
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(b1.x), "=f"(b1.y), "=f"(b1.z), "=f"(b1.w) : "l"(p1 + 128 + lane * 4));

        uint64_t k0 = PackRouterKeySm70(a0.x + b0.x, lane * 4 + 0);
        uint64_t k1 = PackRouterKeySm70(a0.y + b0.y, lane * 4 + 1);
        uint64_t k2 = PackRouterKeySm70(a0.z + b0.z, lane * 4 + 2);
        uint64_t k3 = PackRouterKeySm70(a0.w + b0.w, lane * 4 + 3);
        uint64_t k4 = PackRouterKeySm70(a1.x + b1.x, 128 + lane * 4 + 0);
        uint64_t k5 = PackRouterKeySm70(a1.y + b1.y, 128 + lane * 4 + 1);
        uint64_t k6 = PackRouterKeySm70(a1.z + b1.z, 128 + lane * 4 + 2);
        uint64_t k7 = PackRouterKeySm70(a1.w + b1.w, 128 + lane * 4 + 3);

        auto cswap = [](uint64_t &x, uint64_t &y) {
            const uint64_t hi = x > y ? x : y;
            const uint64_t lo = x > y ? y : x;
            x = hi; y = lo;
        };
        cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
        cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
        cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
        cswap(k1, k5); cswap(k2, k6);
        cswap(k1, k4); cswap(k3, k6);
        cswap(k2, k4); cswap(k3, k5);
        cswap(k3, k4);

        float myTopVal = -1.0e38f;
        int myTopId = 0;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint64_t wK = k0;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
                if (oK > wK) wK = oK;
            }
            if (k0 == wK) {
                k0 = k1; k1 = k2; k2 = k3; k3 = k4;
                k4 = k5; k5 = k6; k6 = k7; k7 = 0ull;
            }
            if (lane == step) {
                myTopVal = UnpackRouterValSm70(wK);
                myTopId = 255 - int(wK & 511ull);
            }
        }
        const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
        const float val = (lane < 8 && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
        float sum = val;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < 8) {
            const float sc = val / sum * routeScale;
            outIndex[r * 8 + lane] = myTopId;
            outScore[r * 8 + lane] = sc;
            sIds[r * 8 + lane] = myTopId;
            sScores[r * 8 + lane] = sc;
        }
    }
    __syncthreads();

    __shared__ int sCount[256];
    __shared__ int sOff[256];
    __shared__ int sWarpCnt[8];
    __shared__ int sWarpAct[8];

    sCount[tid] = 0;
    __syncthreads();

    const int routes = rows * 8;
    int myExp = -1, myRank = 0;
    if (tid < routes) {
        myExp = sIds[tid];
        if ((unsigned)myExp < 256u) {
            myRank = atomicAdd(&sCount[myExp], 1);
        }
    }
    __syncthreads();

    const int c0 = sCount[tid];
    const int a0 = c0 > 0 ? 1 : 0;
    int scanCnt = c0;
    int scanAct = a0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, scanCnt, d);
        const int va = __shfl_up_sync(0xffffffffu, scanAct, d);
        if (lane >= d) { scanCnt += vc; scanAct += va; }
    }
    if (lane == 31) {
        sWarpCnt[warp] = scanCnt;
        sWarpAct[warp] = scanAct;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int wc = sWarpCnt[lane], wa = sWarpAct[lane];
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int vc = __shfl_up_sync(0xffu, wc, d);
            const int va = __shfl_up_sync(0xffu, wa, d);
            if (lane >= d) { wc += vc; wa += va; }
        }
        sWarpCnt[lane] = wc;
        sWarpAct[lane] = wa;
    }
    __syncthreads();
    const int baseCnt = (warp > 0 ? sWarpCnt[warp - 1] : 0) + scanCnt - c0;
    const int baseAct = (warp > 0 ? sWarpAct[warp - 1] : 0) + scanAct - a0;
    sOff[tid] = baseCnt;
    if (a0) {
        meta->uniqueExperts[baseAct] = tid;
        meta->uniqueOffsets[baseAct] = baseCnt;
    }
    if (tid == 255) {
        const int totalAct = baseAct + a0;
        meta->numUnique = totalAct;
        meta->uniqueOffsets[totalAct] = routes;
    }
    __syncthreads();

    if (tid < routes && (unsigned)myExp < 256u) {
        const int pos = sOff[myExp] + myRank;
        meta->routeTokens[pos] = tid >> 3;
        meta->routeScores[pos] = sScores[tid];
    }
#endif
}

// Pre-pack Router [256, 2048] FP16 into 100% coalesced 64-CTA (32 colTile x 2 sp) x 8-warp x 4-step x 32-lane uint4 layout (1 MiB).
__global__ void PackSm70Router64Kernel(const half * __restrict__ src, uint4 * __restrict__ dst) {
    const int cta = blockIdx.x;   // 0..63
    const int colTile = cta & 31;
    const int sp = cta >> 5;
    const int t = threadIdx.x;    // 0..255
    const int warp = t >> 5;
    const int lane = t & 31;
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const int col = colTile * 8 + rLane;
    const int sBegin = sp * 32 + warp * 4;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int k = ((sBegin + st) << 5) + (qp << 3);
        dst[(size_t(cta) * 32 + warp * 4 + st) * 32 + lane] =
            *reinterpret_cast<const uint4 *>(src + size_t(col) * 2048 + k);
    }
}

// Pre-pack SharedGateUp [2*kInter, 2048] FP16 into 100% coalesced (kInter/8)-CTA x 8-warp (side 0..1, split 0..3) x 16-step x 32-lane uint4 layout.
template <int kInter = 128>
__global__ void PackSm70Shared16Kernel(const half * __restrict__ src, uint4 * __restrict__ dst) {
    const int sCta = blockIdx.x;  // 0..(kInter/8 - 1)
    const int t = threadIdx.x;    // 0..255
    const int warp = t >> 5;
    const int lane = t & 31;
    const int side = warp >> 2;
    const int split = warp & 3;
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const int col = side * kInter + sCta * 8 + rLane;
    const int sBegin = split * 16;
#pragma unroll 4
    for (int st = 0; st < 16; ++st) {
        const int k = ((sBegin + st) << 5) + (qp << 3);
        dst[(size_t(sCta) * 128 + warp * 16 + st) * 32 + lane] =
            *reinterpret_cast<const uint4 *>(src + size_t(col) * 2048 + k);
    }
}

struct Sm70Top8Scratch {
    uint32_t sGrpMax[16];
    uint64_t sCand[32];
    uint32_t sThresh;
    int sCandCnt;
    uint64_t sWarpBest[8];
};

// One thread per expert. The caller clears sCandCnt before entering.
__device__ __forceinline__ void SelectSm70Top8(uint32_t u, Sm70Top8Scratch &scratch,
                                               float &myTopVal, int &myTopId) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // The eighth group maximum is a lower bound on the eighth expert score.
    uint32_t gm = u;
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
    if ((lane & 15) == 0) scratch.sGrpMax[warp * 2 + (lane >> 4)] = gm;
    __syncthreads();

    // A half warp ranks one group maximum against all sixteen maxima.
    // Group index breaks ties so precisely one thread writes the threshold.
    const int group = tid >> 4;
    const int peer = lane & 15;
    const uint32_t rival = scratch.sGrpMax[peer];
    const uint32_t better = __ballot_sync(0xffffffffu, rival > gm || (rival == gm && peer < group));
    const int groupRank = __popc((better >> (lane & 16)) & 0xffffu);
    if (!peer && groupRank == 7) scratch.sThresh = gm;
    __syncthreads();

    const uint32_t thresh = scratch.sThresh;
    const bool pass = (u >= thresh);
    const uint32_t mask = __ballot_sync(0xffffffffu, pass);
    int wBase = 0;
    if (lane == 0 && mask != 0u) wBase = atomicAdd(&scratch.sCandCnt, __popc(mask));
    wBase = __shfl_sync(0xffffffffu, wBase, 0);
    const uint64_t myFullKey = (uint64_t(u) << 9) | uint64_t(255 - tid);
    if (pass) {
        const int pos = wBase + __popc(mask & ((1u << lane) - 1u));
        if (pos < 32) scratch.sCand[pos] = myFullKey;
    }
    __syncthreads();

    const int total = scratch.sCandCnt;
    myTopVal = -1.0e38f;
    myTopId = 0;
    if (total <= 32) {
        // Rank by the full FP32 key and expert ID. Each warp compares
        // up to four candidates with the short list, one rival per lane.
        const uint64_t rival = lane < total ? scratch.sCand[lane] : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int candidate = warp + 8 * i;
            if (candidate < total) {
                const uint64_t key = scratch.sCand[candidate];
                const int place = __popc(__ballot_sync(0xffffffffu, rival > key));
                if (lane == 0 && place < 8) scratch.sWarpBest[place] = key;
            }
        }
        __syncthreads();
        if (tid < 8) {
            const uint64_t winner = scratch.sWarpBest[tid];
            myTopVal = UnpackRouterValSm70(winner);
            myTopId = 255 - int(winner & 511ull);
        }
    } else {
        // A long candidate list can include ties. Select over all experts.
        bool alive = true;
        for (int step = 0; step < 8; ++step) {
            uint64_t wK = alive ? myFullKey : 0ull;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
                if (oK > wK) wK = oK;
            }
            if (lane == 0) scratch.sWarpBest[warp] = wK;
            __syncthreads();
            uint64_t gK = scratch.sWarpBest[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (scratch.sWarpBest[w] > gK) gK = scratch.sWarpBest[w];
            }
            if (alive && myFullKey == gK) alive = false;
            if (warp == 0 && lane == step) {
                myTopVal = UnpackRouterValSm70(gK);
                myTopId = 255 - int(gK & 511ull);
            }
            __syncthreads();
        }
    }
}

union RouterScratch {
    float routerSmem[8][64];
    float sShared[2][4][64];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    Sm70Top8Scratch t8;
    struct {
        int sOff[256];
        int sWarpCounts[8];
    } grp;
#else
    struct {
        uint32_t sGrpMax[16];
        uint64_t sCand[64];
        uint32_t sThresh;
        int sCandCnt;
        uint64_t sWarpBest[8];
    } t8;
    struct {
        int sOff[256];
        int sWarpCnt[8];
        int sWarpAct[8];
    } grp;
#endif
};

template<bool FullTile = false, class Gate>
__device__ __forceinline__ void FinalizeRouterTile(
        RouterScratch &smem, Sm70MoeRouteMeta *meta, int *arriveCounter,
        int32_t *outIndex, float *outScore, int rows, float routeScale, Gate sharedGate);

// Coalesced packed FP16 router (64 Split-K=2 router CTAs + (kInter/8) shared-expert W13+SwiGLU CTAs),
// off-critical-path shared gate, and exact FP32 Top-8 selection + route grouping.
template <int kInter = 128, typename InputT = half, bool FullTile = false, bool PackFp8 = false>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70RouterPacked80HalfKernel(
        const InputT * __restrict__ input,
        const uint4 * __restrict__ routerWPack,
        const half * __restrict__ sharedGateW,
        const uint4 * __restrict__ sharedGateUpWPack,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        half * __restrict__ sharedAct,
        Sm70MoeRouteMeta * __restrict__ meta,
        int * __restrict__ arriveCounter,
        int rows, float routeScale, bool sharedMarlin = false) {
#if QWEN4_LOCAL_FUSION_IMAGE
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 750
    // Only Turing launches the float-input router with an FP8 shared branch.
    if constexpr (std::is_same_v<InputT, half>) {
#endif
    if constexpr (FullTile) rows = 8;
    constexpr int kHidden = 2048;
    const int group = blockIdx.y;
    input += group * 8 * kHidden;
    outIndex += group * 64;
    outScore += group * 64;
    sharedAct += group * 8 * kInter;
    meta += group;
    arriveCounter += group;
    rows = min(rows - group * 8, 8);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const bool validRow = (rLane < rows);
    const InputT * __restrict__ xRow = validRow ? (input + size_t(rLane) * kHidden) : nullptr;

    __shared__ RouterScratch smem;

    auto runSharedGate = [&]() {
        if constexpr (std::is_same_v<InputT, float>) {
            constexpr int hidden = kHidden;
            const int r = warp;
            if (r >= rows) return;
            const float * __restrict__ xRow = input + size_t(r) * hidden;
            float acc = 0.0f;
            for (int k = lane * 4; k < hidden; k += 128) {
                const uint2 wRaw = __ldg(reinterpret_cast<const uint2 *>(sharedGateW + k));
                const half2 *wh = reinterpret_cast<const half2 *>(&wRaw);
                const float2 w0 = __half22float2(wh[0]);
                const float2 w1 = __half22float2(wh[1]);
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(xRow + k));
                acc = fmaf(xv.x, w0.x, acc);
                acc = fmaf(xv.y, w0.y, acc);
                acc = fmaf(xv.z, w1.x, acc);
                acc = fmaf(xv.w, w1.y, acc);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
            if (lane == 0) {
                meta->sharedGateProb[r] = 1.0f / (1.0f + expf(-acc));
            }
        } else {
            if (warp < rows) {
                const half * __restrict__ sgRow = input + size_t(warp) * kHidden;
                float acc = 0.0f;
#pragma unroll 4
                for (int k = lane * 8; k < kHidden; k += 256) {
                    const uint4 wRaw = __ldg(reinterpret_cast<const uint4 *>(sharedGateW + k));
                    const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(sgRow + k));
                    const half2 *wh = reinterpret_cast<const half2 *>(&wRaw);
                    const half2 *xh = reinterpret_cast<const half2 *>(&xRaw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(wh[j]);
                        const float2 xf = __half22float2(xh[j]);
                        acc = fmaf(xf.x, wf.x, acc);
                        acc = fmaf(xf.y, wf.y, acc);
                    }
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
                if (lane == 0) meta->sharedGateProb[warp] = 1.0f / (1.0f + __expf(-acc));
            }
        }
    };

    if (bid >= 64) {
        if constexpr (PackFp8) {
            const int kb = bid - 64;
            auto &tile = reinterpret_cast<fp8_fused::FloatTile *>(sharedAct)[kb];
            const auto p = reinterpret_cast<const float4 *>(input + min(warp, rows - 1) * 2048 + kb * 128);
            const auto v = __ldg(p + lane);
            if (sharedMarlin) fp8_fused::PackFloatFragment<true>(tile, v, warp);
            else fp8_fused::PackFloatFragment<false>(tile, v, warp);
            return;
        }
        const int sCta = bid - 64; // 0..15
        const int side = warp >> 2;
        const int split = warp & 3;
        const int colBase = sCta * 8;
        const uint4 * __restrict__ wp = sharedGateUpWPack + (size_t(sCta) * 128 + warp * 16) * 32 + lane;
        const int sBegin = split * 16;
#if QWEN4_VERIFY_MMA
        float frag[4]={};
        mma16816::dot8<16>(frag,wp,32,validRow?xRow+sBegin*32:nullptr);
        smem.sShared[side][split][(qp*2)*8+rLane]=frag[0];
        smem.sShared[side][split][(qp*2+1)*8+rLane]=frag[1];
#else
        float acc[8] = {};
        if (rows == 8) {
#pragma unroll 4
            for (int st = 0; st < 16; st += 2) {
                const int k0 = ((sBegin + st) << 5) + (qp << 3);
                const uint4 w0 = LoadGlobalCsU4(wp + st * 32);
                const uint4 w1 = LoadGlobalCsU4(wp + (st + 1) * 32);
                const uint4 a0 = fp16_mma884::LoadInput8Half(xRow + k0);
                const uint4 a1 = fp16_mma884::LoadInput8Half(xRow + k0 + 32);
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
        } else {
            for (int st = 0; st < 16; st += 2) {
                const int k0 = ((sBegin + st) << 5) + (qp << 3);
                const uint4 w0 = LoadGlobalCsU4(wp + st * 32);
                const uint4 w1 = LoadGlobalCsU4(wp + (st + 1) * 32);
                uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
                if (validRow) {
                    a0 = fp16_mma884::LoadInput8Half(xRow + k0);
                    a1 = fp16_mma884::LoadInput8Half(xRow + k0 + 32);
                }
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
                fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                smem.sShared[side][split][rr * 8 + cc] = acc[i];
            }
        }
#endif
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const float gate = (smem.sShared[0][0][tid] + smem.sShared[0][1][tid]) +
                               (smem.sShared[0][2][tid] + smem.sShared[0][3][tid]);
            const float up   = (smem.sShared[1][0][tid] + smem.sShared[1][1][tid]) +
                               (smem.sShared[1][2][tid] + smem.sShared[1][3][tid]);
            const float act = (gate / (1.0f + __expf(-gate))) * up;
            sharedAct[size_t(rr) * kInter + colBase + cc] = __float2half_rn(act);
        }
        return;
    }

    if constexpr (std::is_same_v<InputT, float>) {
        // The same half activations feed the routed HMMA instructions.
        const int r = tid / 4, start = bid * 32 + (tid & 3) * 8;
        if (r < rows) {
            *reinterpret_cast<uint4 *>(&meta->inputHalf[r][start]) =
                fp16_mma884::LoadInput8Half(input + r * kHidden + start);
        }
    }
    // CTAs 0..63: 32 colTiles x 2 split-K halves, coalesced packed uint4 Mma884
    const int colTile = bid & 31;
    const int sp = bid >> 5;
    const int colBase = colTile * 8;
    const uint4 * __restrict__ wp = routerWPack + (size_t(bid) * 32 + warp * 4) * 32 + lane;
    const int sBegin = sp * 32 + warp * 4;
#if QWEN4_VERIFY_MMA
        float frag[4]={};
        mma16816::dot8<4>(frag,wp,32,validRow?xRow+sBegin*32:nullptr);
        smem.routerSmem[warp][(qp*2)*8+rLane]=frag[0];
        smem.routerSmem[warp][(qp*2+1)*8+rLane]=frag[1];
#else
    float acc[8] = {};
    if (rows == 8) {
#pragma unroll
        for (int st = 0; st < 4; st += 2) {
            const int k0 = ((sBegin + st) << 5) + (qp << 3);
            const uint4 w0 = LoadGlobalCsU4(wp + st * 32);
            const uint4 w1 = LoadGlobalCsU4(wp + (st + 1) * 32);
            const uint4 a0 = fp16_mma884::LoadInput8Half(xRow + k0);
            const uint4 a1 = fp16_mma884::LoadInput8Half(xRow + k0 + 32);
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    } else {
#pragma unroll
        for (int st = 0; st < 4; st += 2) {
            const int k0 = ((sBegin + st) << 5) + (qp << 3);
            const uint4 w0 = LoadGlobalCsU4(wp + st * 32);
            const uint4 w1 = LoadGlobalCsU4(wp + (st + 1) * 32);
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = fp16_mma884::LoadInput8Half(xRow + k0);
                a1 = fp16_mma884::LoadInput8Half(xRow + k0 + 32);
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.routerSmem[warp][rr * 8 + cc] = acc[i];
        }
    }
#endif
    __syncthreads();
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = ((smem.routerSmem[0][tid] + smem.routerSmem[1][tid]) +
                           (smem.routerSmem[2][tid] + smem.routerSmem[3][tid])) +
                          ((smem.routerSmem[4][tid] + smem.routerSmem[5][tid]) +
                           (smem.routerSmem[6][tid] + smem.routerSmem[7][tid]));
        meta->routerPartials[sp][rr * 256 + colBase + cc] = sum;
    }

    FinalizeRouterTile<FullTile>(smem, meta, arriveCounter, outIndex, outScore, rows, routeScale, runSharedGate);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 750
    }
#endif
#endif
}

// The last eight CTAs select the routes. Both projection formats share
// the same tie handling, ordered scores and cross-tile expert spans.
template<bool FullTile, class Gate>
__device__ __forceinline__ void FinalizeRouterTile(
        RouterScratch &smem, Sm70MoeRouteMeta *meta, int *arriveCounter,
        int32_t *outIndex, float *outScore, int rows, float routeScale, Gate sharedGate) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int sRtrCount[256];
    __shared__ int32_t sRtrIds[64];
    __shared__ float sRtrScores[64];
    __shared__ int sRtrRanks[64];
    __shared__ int sArr;

    __syncthreads();

    if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        sArr = atomicAdd(arriveCounter, 1) + 1;
    }
    __syncthreads();
    if (sArr == 1) {
        sharedGate();
        return;
    }
    // Last `rows` CTAs (sArr in 65-rows .. 64) execute bit-exact FP32 Top-8 in parallel (1 CTA/row, 1 thread/expert).
    const int r = sArr - (65 - rows);
    if (r < 0) return;

    if (tid == 0) {
        if (sArr < 64) {
            int v = 0;
            do {
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(arriveCounter) : "memory");
            } while (v < 64);
        }
        smem.t8.sCandCnt = 0;
    }
    __syncthreads();

    float v0, v1;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v0) : "l"(meta->routerPartials[0] + r * 256 + tid));
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v1) : "l"(meta->routerPartials[1] + r * 256 + tid));
    const uint32_t u = PackRouterValU32Sm70(v0 + v1);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    float myTopVal;
    int myTopId;
    SelectSm70Top8(u, smem.t8, myTopVal, myTopId);
#else
    // 16 disjoint half-warp maxes (4 SHFLs) -> exact 8th-largest threshold guaranteed <= true 8th-largest!
    uint32_t gm = u;
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = max(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
    if ((lane & 15) == 0) smem.t8.sGrpMax[warp * 2 + (lane >> 4)] = gm;
    __syncthreads();

    if (warp == 0) {
        uint32_t s = smem.t8.sGrpMax[lane & 15];
        auto bstep32 = [&](int j, bool dir) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, s, j);
            s = ((((lane & j) == 0) == dir) ? max(s, o) : min(s, o));
        };
        bstep32(1, (lane & 2) == 0);
        bstep32(2, (lane & 4) == 0); bstep32(1, (lane & 4) == 0);
        bstep32(4, (lane & 8) == 0); bstep32(2, (lane & 8) == 0); bstep32(1, (lane & 8) == 0);
        bstep32(8, true); bstep32(4, true); bstep32(2, true); bstep32(1, true);
        if (lane == 7) smem.t8.sThresh = s;
    }
    __syncthreads();

    const uint32_t thresh = smem.t8.sThresh;
    const bool pass = (u >= thresh);
    const uint32_t mask = __ballot_sync(0xffffffffu, pass);
    int wBase = 0;
    if (lane == 0 && mask != 0u) wBase = atomicAdd(&smem.t8.sCandCnt, __popc(mask));
    wBase = __shfl_sync(0xffffffffu, wBase, 0);
    const uint64_t myFullKey = (uint64_t(u) << 9) | uint64_t(255 - tid);
    if (pass) {
        const int pos = wBase + __popc(mask & ((1u << lane) - 1u));
        if (pos < 64) smem.t8.sCand[pos] = myFullKey;
    }
    __syncthreads();

    const int total = smem.t8.sCandCnt;
    float myTopVal = -1.0e38f;
    int myTopId = 0;
    if (total <= 32) {
        if constexpr (FullTile) {
            // Each group of eight lanes ranks one unique (score, expert) key.
            const int candidate = tid >> 3;
            const int sub = lane & 7;
            const uint64_t key = candidate < total ? smem.t8.sCand[candidate] : 0ull;
            int rank = 0;
#pragma unroll
            for (int i = sub; i < 32; i += 8)
                rank += i < total && smem.t8.sCand[i] > key;
#pragma unroll
            for (int d = 4; d > 0; d >>= 1)
                rank += __shfl_xor_sync(0xffffffffu, rank, d);
            if (sub == 0 && candidate < total && rank < 8)
                smem.t8.sWarpBest[rank] = key;
            __syncthreads();
            if (tid < 8) {
                const uint64_t k = smem.t8.sWarpBest[tid];
                myTopVal = UnpackRouterValSm70(k);
                myTopId = 255 - int(k & 511ull);
            }
        } else if (warp == 0) {
            uint64_t k = (lane < total) ? smem.t8.sCand[lane] : 0ull;
            auto bstep64 = [&](int j, bool dir) {
                const uint64_t o = __shfl_xor_sync(0xffffffffu, k, j);
                k = ((((lane & j) == 0) == dir) ? (k > o) : (k < o)) ? k : o;
            };
            if (total <= 16) {
                bstep64(1, (lane & 2) == 0);
                bstep64(2, (lane & 4) == 0); bstep64(1, (lane & 4) == 0);
                bstep64(4, (lane & 8) == 0); bstep64(2, (lane & 8) == 0); bstep64(1, (lane & 8) == 0);
                bstep64(8, true); bstep64(4, true); bstep64(2, true); bstep64(1, true);
            } else {
                bstep64(1, (lane & 2) == 0);
                bstep64(2, (lane & 4) == 0); bstep64(1, (lane & 4) == 0);
                bstep64(4, (lane & 8) == 0); bstep64(2, (lane & 8) == 0); bstep64(1, (lane & 8) == 0);
                bstep64(8, (lane & 16) == 0); bstep64(4, (lane & 16) == 0); bstep64(2, (lane & 16) == 0); bstep64(1, (lane & 16) == 0);
                bstep64(16, true); bstep64(8, true); bstep64(4, true); bstep64(2, true); bstep64(1, true);
            }
            if (lane < 8) {
                myTopVal = UnpackRouterValSm70(k);
                myTopId = 255 - int(k & 511ull);
            }
        }
    } else {
        // 100% exact CTA-wide fallback when >32 experts tie at thresh (e.g. degenerate all-equal / all-NaN input)
        bool alive = true;
        for (int step = 0; step < 8; ++step) {
            uint64_t wK = alive ? myFullKey : 0ull;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
                if (oK > wK) wK = oK;
            }
            if (lane == 0) smem.t8.sWarpBest[warp] = wK;
            __syncthreads();
            uint64_t gK = smem.t8.sWarpBest[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (smem.t8.sWarpBest[w] > gK) gK = smem.t8.sWarpBest[w];
            }
            if (alive && myFullKey == gK) alive = false;
            if (warp == 0 && lane == step) {
                myTopVal = UnpackRouterValSm70(gK);
                myTopId = 255 - int(gK & 511ull);
            }
            __syncthreads();
        }
    }
#endif

    if (warp == 0 && lane < 8) {
        const float maxKey = __shfl_sync(0xffu, myTopVal, 0);
        const float val = isfinite(myTopVal) ? __expf(myTopVal - maxKey) : 0.0f;
        float sum = val;
        sum += __shfl_xor_sync(0xffu, sum, 1);
        sum += __shfl_xor_sync(0xffu, sum, 2);
        sum += __shfl_xor_sync(0xffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        const float sc = val / sum * routeScale;
        outIndex[r * 8 + lane] = myTopId;
        outScore[r * 8 + lane] = sc;
        meta->rowTopIds[r * 8 + lane] = myTopId;
        meta->rowTopScores[r * 8 + lane] = sc;
    }
    __syncthreads();

    if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        // Reuse guaranteed-zero arriveCounter (>= 64 after Phase 1) for parallel Top-8 completion.
        const int a2 = atomicAdd(arriveCounter, 1) + 1;
        sArr = a2;
        if (a2 == 64 + rows) {
            atomicExch(arriveCounter, 0);
        }
    }
    __syncthreads();
    if (sArr != 64 + rows) return;

    // Last of the `rows` Top-8 CTAs performs fast 2-barrier grouping over all routes = rows * 8!
    const int routes = rows * 8;
    sRtrCount[tid] = 0;
    __syncthreads();
    if (tid < routes) {
        int id;
        float sc;
        asm("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(&meta->rowTopIds[tid]));
        asm("ld.global.cg.f32 %0, [%1];" : "=f"(sc) : "l"(&meta->rowTopScores[tid]));
        sRtrIds[tid] = id;
        sRtrScores[tid] = sc;
        sRtrRanks[tid] = ((unsigned)id < 256u) ? atomicAdd(&sRtrCount[id], 1) : 0;
    }
    __syncthreads();

    const int c0 = sRtrCount[tid];
    const int a0 = c0 > 0 ? 1 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // At most 64 routes and 64 experts. One scan computes both offsets.
    const int count = c0 | (a0 << 16);
    int scan = count;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += prev;
    }
    if (lane == 31) smem.grp.sWarpCounts[warp] = scan;
    __syncthreads();
    int base = scan - count;
#pragma unroll
    for (int w = 0; w < 7; ++w)
        if (w < warp) base += smem.grp.sWarpCounts[w];
    const int baseCnt = base & 0xffff;
    const int baseAct = base >> 16;
#else
    int scanCnt = c0;
    int scanAct = a0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, scanCnt, d);
        const int va = __shfl_up_sync(0xffffffffu, scanAct, d);
        if (lane >= d) { scanCnt += vc; scanAct += va; }
    }
    if (lane == 31) {
        smem.grp.sWarpCnt[warp] = scanCnt;
        smem.grp.sWarpAct[warp] = scanAct;
    }
    __syncthreads();
    int wBaseCnt = 0, wBaseAct = 0;
#pragma unroll
    for (int w = 0; w < 7; ++w) {
        if (w < warp) {
            wBaseCnt += smem.grp.sWarpCnt[w];
            wBaseAct += smem.grp.sWarpAct[w];
        }
    }
    const int baseCnt = wBaseCnt + scanCnt - c0;
    const int baseAct = wBaseAct + scanAct - a0;
#endif
    smem.grp.sOff[tid] = baseCnt;
    if (gridDim.y > 1) meta->spans[tid] = (baseCnt << 4) | c0;
    if (a0) {
        meta->uniqueExperts[baseAct] = tid;
        meta->uniqueOffsets[baseAct] = baseCnt;
    }
    if (tid == 255) {
        const int totalAct = baseAct + a0;
        meta->numUnique = totalAct;
        meta->uniqueOffsets[totalAct] = routes;
    }
    __syncthreads();

    if (tid < routes) {
        const int myExp = sRtrIds[tid];
        if ((unsigned)myExp < 256u) {
            const int pos = smem.grp.sOff[myExp] + sRtrRanks[tid];
            meta->routeTokens[pos] = tid >> 3;
            meta->routeScores[pos] = sRtrScores[tid];
        }
    }
#endif
}

#include "qwen4-sm120-fp8-shared.cuh"

// Kernel 2 (Fast Path, hidden=2048, inter=128): software-pipelined 256-thread routed-only NVFP4 W13+SwiGLU.
template <bool FastDec>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70SkinnyW13RoutedOnlyKernel(
        uint8_t *const * __restrict__ gateTable,
        const half * __restrict__ xHalfBase,
        const half * __restrict__ zeroRow,
        const Sm70MoeRouteMeta * __restrict__ meta,
        half * __restrict__ routedAct) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kSplitWarps = 4;
    constexpr int kHidden = 2048;
    constexpr int kInter = 128;
    constexpr int kN = 256;
    constexpr int kGroups = 128;
    const int u = blockIdx.z;
    if (u >= meta->numUnique) return;
    const int start = meta->uniqueOffsets[u];
    const int cnt = meta->uniqueOffsets[u + 1] - start;
    if (cnt <= 0) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int side = warp >> 2;
    const int split = warp & 3;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;

    const int expertId = meta->uniqueExperts[u];
    const uint32_t * __restrict__ weights = reinterpret_cast<const uint32_t *>(gateTable[expertId]);
    const half * __restrict__ scales = reinterpret_cast<const half *>(weights + size_t(kN) * kHidden / 8);
    const int tile = blockIdx.x + side * 4;
    const uint32_t * __restrict__ words = weights + size_t(tile) * kGroups * 64 + col;
    const half * __restrict__ groupScales = scales + tile * 32 + col;
    const half * __restrict__ xHalfRow =
        (owner < cnt) ? (xHalfBase + size_t(meta->routeTokens[start + owner]) * kHidden) : zeroRow;

    float acc[8] = {};
    uint32_t lo0 = __ldg(words + split * 64);
    uint32_t hi0 = __ldg(words + split * 64 + 32);
    half sc0 = __ldg(groupScales + size_t(split) * kN);
    uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + split * 16));
    uint4 b0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + split * 16 + 8));
    const half2 kPow14 = __float2half2_rn(16384.0f);
#pragma unroll 4
    for (int it = 0; it < 31; ++it) {
        const int gNext = split + (it + 1) * kSplitWarps;
        const uint32_t lo1 = __ldg(words + gNext * 64);
        const uint32_t hi1 = __ldg(words + gNext * 64 + 32);
        const half sc1 = __ldg(groupScales + size_t(gNext) * kN);
        const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + gNext * 16));
        const uint4 b1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + gNext * 16 + 8));
        const half2 scale = __half2half2(sc0);
        if constexpr (FastDec) {
            const half2 sc14 = __hmul2(scale, kPow14);
            s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(lo0, sc14), DecodePairFast<1>(lo0, sc14), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(lo0, sc14), DecodePairFast<3>(lo0, sc14), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(hi0, sc14), DecodePairFast<1>(hi0, sc14), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(hi0, sc14), DecodePairFast<3>(hi0, sc14), acc);
        } else {
            s884gate::Accumulate(make_uint2(a0.x, a0.y), s884gate::DecodePair<0>(lo0, scale), s884gate::DecodePair<1>(lo0, scale), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), s884gate::DecodePair<2>(lo0, scale), s884gate::DecodePair<3>(lo0, scale), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), s884gate::DecodePair<0>(hi0, scale), s884gate::DecodePair<1>(hi0, scale), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), s884gate::DecodePair<2>(hi0, scale), s884gate::DecodePair<3>(hi0, scale), acc);
        }
        lo0 = lo1; hi0 = hi1; sc0 = sc1; a0 = a1; b0 = b1;
    }
    {
        const half2 scale = __half2half2(sc0);
        if constexpr (FastDec) {
            const half2 sc14 = __hmul2(scale, kPow14);
            s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(lo0, sc14), DecodePairFast<1>(lo0, sc14), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(lo0, sc14), DecodePairFast<3>(lo0, sc14), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(hi0, sc14), DecodePairFast<1>(hi0, sc14), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(hi0, sc14), DecodePairFast<3>(hi0, sc14), acc);
        } else {
            s884gate::Accumulate(make_uint2(a0.x, a0.y), s884gate::DecodePair<0>(lo0, scale), s884gate::DecodePair<1>(lo0, scale), acc);
            s884gate::Accumulate(make_uint2(a0.z, a0.w), s884gate::DecodePair<2>(lo0, scale), s884gate::DecodePair<3>(lo0, scale), acc);
            s884gate::Accumulate(make_uint2(b0.x, b0.y), s884gate::DecodePair<0>(hi0, scale), s884gate::DecodePair<1>(hi0, scale), acc);
            s884gate::Accumulate(make_uint2(b0.z, b0.w), s884gate::DecodePair<2>(hi0, scale), s884gate::DecodePair<3>(hi0, scale), acc);
        }
    }

    __shared__ float partial[2][kSplitWarps][8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
        if (r < cnt) partial[side][split][r][c] = acc[i];
    }
    __syncthreads();

    half *dstBase = routedAct + size_t(start) * kInter;
    const int totalOut = cnt * 32;
    if (tid < totalOut) {
        const int r = tid >> 5;
        const int c = tid & 31;
        float gate = (partial[0][0][r][c] + partial[0][1][r][c]) +
                     (partial[0][2][r][c] + partial[0][3][r][c]);
        float up   = (partial[1][0][r][c] + partial[1][1][r][c]) +
                     (partial[1][2][r][c] + partial[1][3][r][c]);
        gate = float(__float2half_rn(gate));
        up = float(__float2half_rn(up));
        const float act = (gate / (1.0f + __expf(-gate))) * up;
        dstBase[size_t(r) * kInter + blockIdx.x * 32 + c] = __float2half_rn(act);
    }
#endif
}

// Capture expert addresses by value. Each node owns its 2 KiB table, so eager
// and graph execution need neither a device-side mirror nor a host route read.
struct HalfExpertTable {
    const uint8_t *ptrs[256];
    __device__ const uint8_t *operator[](int id) const { return ptrs[id]; }
};

template <int kInter = 128, int kSplitWarps = 8, bool Fp8 = false, typename Table = uint8_t **,
          int Span = 4, bool SharedFp8 = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
// Leave room for three resident CTAs when verifying NVFP4 experts on Ada.
__global__ __launch_bounds__(64 * kSplitWarps, (kInter == 512 && kSplitWarps == 4 && !Fp8) ? 3 : 2)
#else
__global__ __launch_bounds__(64 * kSplitWarps, 2)
#endif
void Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel(
        const Q4_GRID_CONSTANT Table gateTable,
        const half * __restrict__ xHalfBase,
        const half * __restrict__ zeroRow,
        Sm70MoeRouteMeta * __restrict__ meta,
        half * __restrict__ routedAct, float *const *blockScales = nullptr) {
#if QWEN4_LOCAL_FUSION_IMAGE

    constexpr int kHidden = 2048;
    constexpr int kN = 2 * kInter;
    constexpr int kTilesPerSide = kInter / 32;
    const int u = blockIdx.z;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // Volta accepts one tile of up to eight rows. Its routes are contiguous.
    const auto &local = *meta;
#else
    const int group = blockIdx.y;
    const auto &local = meta[group];
#endif
    if (u >= local.numUnique) return;
    const int expertId = local.uniqueExperts[u];
    const int start = local.uniqueOffsets[u];
    int cnt = local.uniqueOffsets[u + 1] - start;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    auto indexFor = [=](int i) { return start + i; };
#else
    // Assign disjoint octets of one expert to the tiles containing
    // their first token. Scatter directly back into the original route order.
    const int base = group & ~(Span - 1);
    int spans[Span] = {};
    int skip = 0;
    if (gridDim.y > 1) {
#pragma unroll
        for (int t = 0; t < Span; ++t) {
            if (base + t < gridDim.y) spans[t] = meta[base+t].spans[expertId];
            if (base + t < group) skip -= spans[t] & 15;
        }
        skip &= 7;
        if (skip >= cnt) return;
        cnt = -skip;
#pragma unroll
        for (int t = 0; t < Span; ++t) if (base + t >= group) cnt += spans[t] & 15;
        cnt = min(cnt, 8);
    }
    auto indexFor = [&](int i) {
        int at = i + skip;
        int dst = start + i;
#pragma unroll
        for (int t = 0; t < Span; ++t) {
            if (base + t < group || at < 0) continue;
            const int n = spans[t] & 15;
            if (at < n) dst = (base + t) * 64 + (spans[t] >> 4) + at;
            at -= n;
        }
        return dst;
    };
#endif

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int side = warp / kSplitWarps;
    const int split = warp % kSplitWarps;

    const uint8_t * __restrict__ basePtr = gateTable[expertId];
    const int tile = blockIdx.x + side * kTilesPerSide;
#if QWEN4_VERIFY_MMA
    const int token=lane>>2;
    int src = 0;
    if (token < cnt) {
        const int pos = indexFor(token);
        src = (pos >> 6) * 8 + meta[pos >> 6].routeTokens[pos & 63];
    }
    if (SharedFp8 && blockIdx.x == 0 && tid < 8) {
        auto *head = meta + base;
        int jobId = tid == 0 ? atomicAdd(&head->downCount, 1) : 0;
        jobId = __shfl_sync(0xff, jobId, 0);
        Fp8DownJob &job = DownJobs(head)[jobId];
        if (tid == 0) {
            job.expert = expertId;
            job.count = cnt;
        }
        if (tid < cnt) job.slots[tid] = indexFor(tid);
    }
    const half *x = nullptr;
    if (token < cnt) {
        if constexpr (SharedFp8) x = meta[src / 8].inputHalf[src % 8];
        else x = xHalfBase + size_t(src) * kHidden;
    }
    float acc[8]={};
    if constexpr (std::is_same_v<Table, HalfExpertTable>) {
        mma16816::halfExpert<kHidden, kSplitWarps>(acc, basePtr, tile, x, split);
    } else if constexpr (Fp8) {
        mma16816::fp8Expert<kHidden, kSplitWarps>(acc, basePtr, blockScales[expertId], tile, x, split);
    } else {
        mma16816::expert<kHidden,kN,kSplitWarps>(acc,basePtr,tile,x,split);
    }
    __shared__ float partial[2][kSplitWarps][8][SharedFp8 ? 36 : 32];
#pragma unroll
    for(int i=0;i<8;++i)
        partial[side][split][2*(lane&3)+(i&1)][token+8*(i>>1)]=acc[i];
#else
    constexpr int kPairGroups = 64;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const uint4 * __restrict__ words128 =
        reinterpret_cast<const uint4 *>(basePtr) + size_t(tile) * kPairGroups * 32 + col;
    const uint16_t * __restrict__ scales16 =
        reinterpret_cast<const uint16_t *>(basePtr + size_t(kN) * kHidden / 2) + size_t(tile) * kPairGroups * 32 + col;
    const float * __restrict__ globalPerTile =
        reinterpret_cast<const float *>(basePtr + size_t(kN) * kHidden / 2 + size_t(kN) * (kHidden / 16));
    const half2 gPow8 = __float2half2_rn(__ldg(globalPerTile + tile) * 256.0f);
    const half2 kPow14 = __float2half2_rn(16384.0f);

    const half * __restrict__ xHalfRow =
        (owner < cnt) ? (xHalfBase + size_t(meta->routeTokens[start + owner]) * kHidden) : zeroRow;

    float acc[8] = {};
    uint4 w0 = LoadGlobalCsU4(words128 + split * 32);
    uint16_t s0 = LoadGlobalCsU16(scales16 + split * 32);
    const int kOff0 = split * 32;
    uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0));
    uint4 b0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 8));
    uint4 c0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 16));
    uint4 d0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff0 + 24));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#pragma unroll 1
#else
#pragma unroll 2
#endif
    for (int it = 0; it < (kPairGroups / kSplitWarps) - 1; ++it) {
        const int pg = split + (it + 1) * kSplitWarps;
        const uint4 w1 = LoadGlobalCsU4(words128 + pg * 32);
        const uint16_t s1 = LoadGlobalCsU16(scales16 + pg * 32);
        const int kOff1 = pg * 32;
        const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1));
        const uint4 b1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 8));
        const uint4 c1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 16));
        const uint4 d1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + kOff1 + 24));
        half2 scA, scB;
        Decode2E4M3Scale14(s0, gPow8, kPow14, scA, scB);
        s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(w0.x, scA), DecodePairFast<1>(w0.x, scA), acc);
        s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(w0.x, scA), DecodePairFast<3>(w0.x, scA), acc);
        s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(w0.y, scA), DecodePairFast<1>(w0.y, scA), acc);
        s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(w0.y, scA), DecodePairFast<3>(w0.y, scA), acc);
        s884gate::Accumulate(make_uint2(c0.x, c0.y), DecodePairFast<0>(w0.z, scB), DecodePairFast<1>(w0.z, scB), acc);
        s884gate::Accumulate(make_uint2(c0.z, c0.w), DecodePairFast<2>(w0.z, scB), DecodePairFast<3>(w0.z, scB), acc);
        s884gate::Accumulate(make_uint2(d0.x, d0.y), DecodePairFast<0>(w0.w, scB), DecodePairFast<1>(w0.w, scB), acc);
        s884gate::Accumulate(make_uint2(d0.z, d0.w), DecodePairFast<2>(w0.w, scB), DecodePairFast<3>(w0.w, scB), acc);
        w0 = w1; s0 = s1; a0 = a1; b0 = b1; c0 = c1; d0 = d1;
    }
    {
        half2 scA, scB;
        Decode2E4M3Scale14(s0, gPow8, kPow14, scA, scB);
        s884gate::Accumulate(make_uint2(a0.x, a0.y), DecodePairFast<0>(w0.x, scA), DecodePairFast<1>(w0.x, scA), acc);
        s884gate::Accumulate(make_uint2(a0.z, a0.w), DecodePairFast<2>(w0.x, scA), DecodePairFast<3>(w0.x, scA), acc);
        s884gate::Accumulate(make_uint2(b0.x, b0.y), DecodePairFast<0>(w0.y, scA), DecodePairFast<1>(w0.y, scA), acc);
        s884gate::Accumulate(make_uint2(b0.z, b0.w), DecodePairFast<2>(w0.y, scA), DecodePairFast<3>(w0.y, scA), acc);
        s884gate::Accumulate(make_uint2(c0.x, c0.y), DecodePairFast<0>(w0.z, scB), DecodePairFast<1>(w0.z, scB), acc);
        s884gate::Accumulate(make_uint2(c0.z, c0.w), DecodePairFast<2>(w0.z, scB), DecodePairFast<3>(w0.z, scB), acc);
        s884gate::Accumulate(make_uint2(d0.x, d0.y), DecodePairFast<0>(w0.w, scB), DecodePairFast<1>(w0.w, scB), acc);
        s884gate::Accumulate(make_uint2(d0.z, d0.w), DecodePairFast<2>(w0.w, scB), DecodePairFast<3>(w0.w, scB), acc);
    }

    __shared__ float partial[2][kSplitWarps][8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        // Rows beyond cnt are zero padded and ignored after the barrier.
        partial[side][split][r][c] = acc[i];
#else
        if (r < cnt) partial[side][split][r][c] = acc[i];
#endif
    }
#endif
    __syncthreads();

    const int totalOut = cnt * 32;
    if (tid < totalOut) {
        const int r = tid >> 5;
        const int c = tid & 31;
        auto reduce = [&](int j) {
            if constexpr (kSplitWarps == 4) {
                return (partial[j][0][r][c] + partial[j][2][r][c]) +
                       (partial[j][1][r][c] + partial[j][3][r][c]);
            } else {
                return ((partial[j][0][r][c] + partial[j][4][r][c]) + (partial[j][2][r][c] + partial[j][6][r][c])) +
                       ((partial[j][1][r][c] + partial[j][5][r][c]) + (partial[j][3][r][c] + partial[j][7][r][c]));
            }
        };
        float gate = reduce(0), up = reduce(1);
        gate = float(__float2half_rn(gate));
        up = float(__float2half_rn(up));
        const float act = (gate / (1.0f + __expf(-gate))) * up;
        routedAct[size_t(indexFor(r)) * kInter + blockIdx.x * 32 + c] = __float2half_rn(act);
    }
#endif
}

// Kernel 2 (Fallback for non-(2048,128)): 8-Warp (256-thread, kSplitWarps=4) Grouped Skinny SM70 NVFP4 W13+SwiGLU + 16-CTA Shared Expert.
// Grid: dim3(inter / 32, 1, 68), Block: 256 threads (2 sides x 4 K-split warps -> 8 KB union smem, 4 CTAs/SM = 320 CTAs/wave -> 1 WAVE!).
// blockIdx.z in 0..3: 16-CTA Mma884 Shared Expert (launched FIRST, 16 K-steps/warp, balanced with routed CTAs!)
// blockIdx.z in 4..67: Routed NVFP4 unique expert u = blockIdx.z - 4 (strided K-warps, 1 single wave!).
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70SkinnyW13SwigluWithSharedKernel(
        const float * __restrict__ input,
        uint8_t *const * __restrict__ gateTable,
        const half * __restrict__ sharedGateUpW,
        const Sm70MoeRouteMeta * __restrict__ meta,
        half * __restrict__ routedAct,
        half * __restrict__ sharedAct,
        int rows, int hidden, int inter) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kSplitWarps = 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int side = warp >> 2;    // 0 = gate, 1 = up
    const int split = warp & 3;    // 0..3 along K
    const bool useCachedHalf = (hidden == 2048);

    __shared__ union {
        float sShared[2][kSplitWarps][64];
        float partial[2][kSplitWarps][8][32];
    } smem;

    if (blockIdx.z < 4) {
        // 16-CTA Shared Expert: (blockIdx.x in 0..inter/32-1, blockIdx.z in 0..3) -> 8 cols/CTA, 4 K-warps/side!
        const int qp = (lane >> 2) & 3;
        const int rLane = (lane & 3) | ((lane & 16) >> 2);
        const int colBase = blockIdx.x * 32 + blockIdx.z * 8;
        const half * __restrict__ wRow = sharedGateUpW + size_t(side * inter + colBase + rLane) * hidden;
        const bool validRow = (rLane < rows);
        const half * __restrict__ xHalfRow = (useCachedHalf && validRow) ? meta->inputHalf[rLane] : nullptr;
        const float * __restrict__ xFloatRow = (!useCachedHalf && validRow) ? (input + size_t(rLane) * hidden) : nullptr;

        const int totalSteps = hidden >> 5;
        const int perWarp = totalSteps >> 2;
        const int rem = totalSteps & 3;
        const int sBegin = split * perWarp + (split < rem ? split : rem);
        const int sEnd = sBegin + perWarp + (split < rem ? 1 : 0);

        float acc[8] = {};
        int s = sBegin;
        for (; s + 1 < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (xHalfRow) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + k0 + 32));
            } else if (xFloatRow) {
                a0 = fp16_mma884::LoadInput8Half<float>(xFloatRow + k0);
                a1 = fp16_mma884::LoadInput8Half<float>(xFloatRow + k0 + 32);
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
        for (; s < sEnd; ++s) {
            const int k0 = (s << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            uint4 a0 = make_uint4(0, 0, 0, 0);
            if (xHalfRow) a0 = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + k0));
            else if (xFloatRow) a0 = fp16_mma884::LoadInput8Half<float>(xFloatRow + k0);
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                smem.sShared[side][split][rr * 8 + cc] = acc[i];
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const float gate = (smem.sShared[0][0][tid] + smem.sShared[0][1][tid]) +
                               (smem.sShared[0][2][tid] + smem.sShared[0][3][tid]);
            const float up   = (smem.sShared[1][0][tid] + smem.sShared[1][1][tid]) +
                               (smem.sShared[1][2][tid] + smem.sShared[1][3][tid]);
            const float act = (gate / (1.0f + __expf(-gate))) * up;
            sharedAct[size_t(rr) * inter + colBase + cc] = __float2half_rn(act);
        }
        return;
    }

    const int u = blockIdx.z - 4;
    if (u >= meta->numUnique) return;
    const int start = meta->uniqueOffsets[u];
    const int cnt = meta->uniqueOffsets[u + 1] - start;
    if (cnt <= 0) return;

    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const int groups = hidden >> 4;
    const int n = 2 * inter;
    const int myTok = (owner < cnt) ? meta->routeTokens[start + owner] : -1;

    float acc[8] = {};
    {
        const int expertId = meta->uniqueExperts[u];
        const uint32_t * __restrict__ weights = reinterpret_cast<const uint32_t *>(gateTable[expertId]);
        const half * __restrict__ scales = reinterpret_cast<const half *>(weights + size_t(n) * hidden / 8);
        const int tile = blockIdx.x + side * (n / 64);
        const uint32_t * __restrict__ words = weights + size_t(tile) * groups * 64 + col;
        const half * __restrict__ groupScales = scales + tile * 32 + col;

        if (useCachedHalf) {
            const half * __restrict__ xHalfRow = (myTok >= 0) ? meta->inputHalf[myTok] : nullptr;
            for (int g = split; g < groups; g += kSplitWarps) {
                const uint32_t lo = __ldg(words + g * 64);
                const uint32_t hi = __ldg(words + g * 64 + 32);
                const half2 scale = __half2half2(__ldg(groupScales + size_t(g) * n));
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (xHalfRow) {
                    a = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + g * 16));
                    b = __ldg(reinterpret_cast<const uint4 *>(xHalfRow + g * 16 + 8));
                }
                s884gate::Accumulate(make_uint2(a.x, a.y), s884gate::DecodePair<0>(lo, scale), s884gate::DecodePair<1>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), s884gate::DecodePair<2>(lo, scale), s884gate::DecodePair<3>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), s884gate::DecodePair<0>(hi, scale), s884gate::DecodePair<1>(hi, scale), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), s884gate::DecodePair<2>(hi, scale), s884gate::DecodePair<3>(hi, scale), acc);
            }
        } else {
            const float * __restrict__ xFloatRow = (myTok >= 0) ? (input + size_t(myTok) * hidden) : nullptr;
            for (int g = split; g < groups; g += kSplitWarps) {
                const uint32_t lo = __ldg(words + g * 64);
                const uint32_t hi = __ldg(words + g * 64 + 32);
                const half2 scale = __half2half2(__ldg(groupScales + size_t(g) * n));
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (xFloatRow) {
                    a = fp16_mma884::LoadInput8Half<float>(xFloatRow + g * 16);
                    b = fp16_mma884::LoadInput8Half<float>(xFloatRow + g * 16 + 8);
                }
                s884gate::Accumulate(make_uint2(a.x, a.y), s884gate::DecodePair<0>(lo, scale), s884gate::DecodePair<1>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), s884gate::DecodePair<2>(lo, scale), s884gate::DecodePair<3>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), s884gate::DecodePair<0>(hi, scale), s884gate::DecodePair<1>(hi, scale), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), s884gate::DecodePair<2>(hi, scale), s884gate::DecodePair<3>(hi, scale), acc);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
        if (r < cnt) smem.partial[side][split][r][c] = acc[i];
    }
    __syncthreads();

    half *dstBase = routedAct + size_t(start) * inter;
    const int totalOut = cnt * 32;
    if (tid < totalOut) {
        const int r = tid >> 5;
        const int c = tid & 31;
        float gate = (smem.partial[0][0][r][c] + smem.partial[0][1][r][c]) +
                     (smem.partial[0][2][r][c] + smem.partial[0][3][r][c]);
        float up   = (smem.partial[1][0][r][c] + smem.partial[1][1][r][c]) +
                     (smem.partial[1][2][r][c] + smem.partial[1][3][r][c]);
        gate = float(__float2half_rn(gate));
        up = float(__float2half_rn(up));
        const float act = (gate / (1.0f + __expf(-gate))) * up;
        dstBase[size_t(r) * inter + blockIdx.x * 32 + c] = __float2half_rn(act);
    }
#endif
}

// Kernel 3 (Fast Path): 320-CTA (64 colTiles x 5 uSlices = EXACT 4.00 CTAs/SM on 80 V100 SMs!)
// Grouped Skinny SM70 NVFP4 W2 + Weighted Reduce + Gated Shared Down (on slice 4) + L2-hot FP32 Accum!
// Grid: dim3(64, 5, 1), Block: 256 threads (8 K-warps, 8 KB smem, REG <= 54 -> 4 CTAs/SM!).
template <typename OutT, bool FastDec>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70SkinnyW2Reduce5SliceKernel(
        const half * __restrict__ routedAct,
        const half * __restrict__ sharedAct,
        uint8_t *const * __restrict__ downTable,
        const half * __restrict__ sharedDownW,
        const Sm70MoeRouteMeta * __restrict__ meta,
        Sm70W2Scratch * __restrict__ w2Ws,
        OutT * __restrict__ output,
        int rows) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kInter = 128;
    constexpr int kSlices = 5;
    const int colTile = blockIdx.x;  // 0..63
    const int slice = blockIdx.y;    // 0..4
    const int tid = threadIdx.x;     // 0..255
    const int lane = tid & 31;
    const int split = tid >> 5;      // 0..7 along K=128
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const int baseC = (lane & 12) * 2 + (lane & 2);
    const int colBase = colTile * 32;

    __shared__ const uint32_t *sDownPtrs[64];
    __shared__ int32_t sUniqueOffsets[65];
    __shared__ int32_t sRouteTokens[64];
    __shared__ float sRouteScores[64];
    __shared__ float sSharedProb[8];
    __shared__ float sOut[8][8][32]; // 8 KB!

    const int numUnique = meta->numUnique;
    if (tid < numUnique && tid < 64) {
        sDownPtrs[tid] = reinterpret_cast<const uint32_t *>(downTable[meta->uniqueExperts[tid]]);
    }
    if (tid < 64) {
        sRouteTokens[tid] = meta->routeTokens[tid];
        sRouteScores[tid] = meta->routeScores[tid];
    }
    if (tid <= numUnique && tid <= 64) sUniqueOffsets[tid] = meta->uniqueOffsets[tid];
    if (tid < 8) sSharedProb[tid] = meta->sharedGateProb[tid];
    float *sOutFlat = &sOut[0][0][0];
#pragma unroll
    for (int i = 0; i < 8; ++i) sOutFlat[i * 256 + tid] = 0.0f;
    __syncthreads();

    const int r0 = (lane & 1) + ((lane & 16) >> 2);
    const int r1 = r0 + 2;
    const size_t wOff = size_t(colTile) * 512 + split * 64 + col;
    const size_t sOff = size_t(kHidden) * 16;
    const size_t scIdx = size_t(split) * kHidden + colBase + col;

    if (slice < numUnique) {
        const uint32_t *wp0 = sDownPtrs[slice];
        uint32_t lo0 = __ldg(wp0 + wOff);
        uint32_t hi0 = __ldg(wp0 + wOff + 32);
        half sc0 = __ldg(reinterpret_cast<const half *>(wp0 + sOff) + scIdx);

        uint32_t lo1 = 0u, hi1 = 0u;
        half sc1 = __float2half(0.0f);
        if (slice + kSlices < numUnique) {
            const uint32_t *wp1 = sDownPtrs[slice + kSlices];
            lo1 = __ldg(wp1 + wOff);
            hi1 = __ldg(wp1 + wOff + 32);
            sc1 = __ldg(reinterpret_cast<const half *>(wp1 + sOff) + scIdx);
        }

        for (int uCur = slice; uCur < numUnique; uCur += kSlices) {
            const uint32_t lo = lo0;
            const uint32_t hi = hi0;
            const half2 scale = __half2half2(sc0);
            const int start = sUniqueOffsets[uCur];
            const int cnt = sUniqueOffsets[uCur + 1] - start;

            uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
            if (owner < cnt) {
                const uint4 *x = reinterpret_cast<const uint4 *>(routedAct + size_t(start + owner) * kInter + split * 16);
                a = __ldg(x);
                b = __ldg(x + 1);
            }

            lo0 = lo1; hi0 = hi1; sc0 = sc1;
            const int uPref = uCur + 2 * kSlices;
            if (uPref < numUnique) {
                const uint32_t *wpN = sDownPtrs[uPref];
                lo1 = __ldg(wpN + wOff);
                hi1 = __ldg(wpN + wOff + 32);
                sc1 = __ldg(reinterpret_cast<const half *>(wpN + sOff) + scIdx);
            }

            float acc[8] = {};
            if constexpr (FastDec) {
                const half2 sc14 = __hmul2(scale, __float2half2_rn(16384.0f));
                s884gate::Accumulate(make_uint2(a.x, a.y), DecodePairFast<0>(lo, sc14), DecodePairFast<1>(lo, sc14), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), DecodePairFast<2>(lo, sc14), DecodePairFast<3>(lo, sc14), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), DecodePairFast<0>(hi, sc14), DecodePairFast<1>(hi, sc14), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), DecodePairFast<2>(hi, sc14), DecodePairFast<3>(hi, sc14), acc);
            } else {
                s884gate::Accumulate(make_uint2(a.x, a.y), s884gate::DecodePair<0>(lo, scale), s884gate::DecodePair<1>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), s884gate::DecodePair<2>(lo, scale), s884gate::DecodePair<3>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), s884gate::DecodePair<0>(hi, scale), s884gate::DecodePair<1>(hi, scale), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), s884gate::DecodePair<2>(hi, scale), s884gate::DecodePair<3>(hi, scale), acc);
            }

            if (r0 < cnt) {
                const int tok = sRouteTokens[start + r0];
                const float w = sRouteScores[start + r0];
                sOut[split][tok][baseC + 0] = fmaf(w, acc[0], sOut[split][tok][baseC + 0]);
                sOut[split][tok][baseC + 1] = fmaf(w, acc[1], sOut[split][tok][baseC + 1]);
                sOut[split][tok][baseC + 4] = fmaf(w, acc[4], sOut[split][tok][baseC + 4]);
                sOut[split][tok][baseC + 5] = fmaf(w, acc[5], sOut[split][tok][baseC + 5]);
            }
            if (r1 < cnt) {
                const int tok = sRouteTokens[start + r1];
                const float w = sRouteScores[start + r1];
                sOut[split][tok][baseC + 0] = fmaf(w, acc[2], sOut[split][tok][baseC + 0]);
                sOut[split][tok][baseC + 1] = fmaf(w, acc[3], sOut[split][tok][baseC + 1]);
                sOut[split][tok][baseC + 4] = fmaf(w, acc[6], sOut[split][tok][baseC + 4]);
                sOut[split][tok][baseC + 5] = fmaf(w, acc[7], sOut[split][tok][baseC + 5]);
            }
        }
    }

    // Add gated shared expert down on slice 4 (fewest routed experts -> balanced!)
    if (slice == 4) {
        const half * __restrict__ wRow = sharedDownW + size_t(colBase + col) * kInter;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + split * 16));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + split * 16 + 8));
        uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
        if (owner < rows) {
            const uint4 *x = reinterpret_cast<const uint4 *>(sharedAct + size_t(owner) * kInter + split * 16);
            a = __ldg(x);
            b = __ldg(x + 1);
        }
        float sAcc[8] = {};
        s884gate::Accumulate(make_uint2(a.x, a.y), w0.x, w0.y, sAcc);
        s884gate::Accumulate(make_uint2(a.z, a.w), w0.z, w0.w, sAcc);
        s884gate::Accumulate(make_uint2(b.x, b.y), w1.x, w1.y, sAcc);
        s884gate::Accumulate(make_uint2(b.z, b.w), w1.z, w1.w, sAcc);
        if (r0 < rows) {
            const float p = sSharedProb[r0];
            sOut[split][r0][baseC + 0] = fmaf(p, sAcc[0], sOut[split][r0][baseC + 0]);
            sOut[split][r0][baseC + 1] = fmaf(p, sAcc[1], sOut[split][r0][baseC + 1]);
            sOut[split][r0][baseC + 4] = fmaf(p, sAcc[4], sOut[split][r0][baseC + 4]);
            sOut[split][r0][baseC + 5] = fmaf(p, sAcc[5], sOut[split][r0][baseC + 5]);
        }
        if (r1 < rows) {
            const float p = sSharedProb[r1];
            sOut[split][r1][baseC + 0] = fmaf(p, sAcc[2], sOut[split][r1][baseC + 0]);
            sOut[split][r1][baseC + 1] = fmaf(p, sAcc[3], sOut[split][r1][baseC + 1]);
            sOut[split][r1][baseC + 4] = fmaf(p, sAcc[6], sOut[split][r1][baseC + 4]);
            sOut[split][r1][baseC + 5] = fmaf(p, sAcc[7], sOut[split][r1][baseC + 5]);
        }
    }
    __syncthreads();

    const int rr = tid >> 5;
    const int cc = tid & 31;
    if (rr < rows) {
        const float sum = ((sOut[0][rr][cc] + sOut[1][rr][cc]) + (sOut[2][rr][cc] + sOut[3][rr][cc])) +
                          ((sOut[4][rr][cc] + sOut[5][rr][cc]) + (sOut[6][rr][cc] + sOut[7][rr][cc]));
        atomicAdd(&w2Ws->accum[rr][colBase + cc], sum);
    }
    __threadfence();
    __syncthreads();

    __shared__ int sIsLastSlice;
    if (tid == 0) {
        const int arr = atomicAdd(&w2Ws->tileDone[colTile], 1) + 1;
        sIsLastSlice = (arr == kSlices) ? 1 : 0;
        if (sIsLastSlice) w2Ws->tileDone[colTile] = 0;
    }
    __syncthreads();

    if (sIsLastSlice && rr < rows) {
        const float val = w2Ws->accum[rr][colBase + cc];
        w2Ws->accum[rr][colBase + cc] = 0.0f;
        const size_t outIdx = size_t(rr) * kHidden + colBase + cc;
        if constexpr (std::is_same_v<OutT, half>) {
            output[outIdx] = __float2half_rn(val);
        } else {
            output[outIdx] = val;
        }
    }
#endif
}

struct Sm70HyperMixPeerPtrs {
    uint64_t *epochs;
    size_t frameBytes;
    int rank, rA, rB, rC;
    char *selfSlot;
    char *pushA, *pushB, *pushC;
    const char *recvA, *recvB, *recvC;
};

static bool InitSm70HyperMixPeerPtrs(const FastllmVoltaTaggedPeerTransport &peer, Sm70HyperMixPeerPtrs &peerPtrs) {
    peerPtrs = {};
    peerPtrs.rank = -1;
    peerPtrs.rA = -1;
    peerPtrs.rB = -1;
    peerPtrs.rC = -1;
    const int world = peer.worldSize;
    if ((world != 2 && world != 4) || peer.rank < 0 || peer.rank >= world || !peer.epochs) {
        return false;
    }
    for (int r = 0; r < world; ++r) {
        if (!peer.peerData[r]) return false;
    }
    peerPtrs.epochs = peer.epochs;
    peerPtrs.frameBytes = peer.frameBytes;
    peerPtrs.rank = peer.rank;
    peerPtrs.rA = (peer.rank == 0) ? 1 : 0;
    peerPtrs.selfSlot = peer.peerData[peer.rank] + size_t(peer.rank) * peer.slotBytes;
    peerPtrs.pushA = peer.peerData[peerPtrs.rA] + size_t(peer.rank) * peer.slotBytes;
    peerPtrs.recvA = peer.peerData[peer.rank] + size_t(peerPtrs.rA) * peer.slotBytes;
    if (world == 4) {
        peerPtrs.rB = (peer.rank <= 1) ? 2 : 1;
        peerPtrs.rC = (peer.rank == 3) ? 2 : 3;
        peerPtrs.pushB = peer.peerData[peerPtrs.rB] + size_t(peer.rank) * peer.slotBytes;
        peerPtrs.pushC = peer.peerData[peerPtrs.rC] + size_t(peer.rank) * peer.slotBytes;
        peerPtrs.recvB = peer.peerData[peer.rank] + size_t(peerPtrs.rB) * peer.slotBytes;
        peerPtrs.recvC = peer.peerData[peer.rank] + size_t(peerPtrs.rC) * peer.slotBytes;
    }
    return true;
}

__device__ __forceinline__ void PeerStoreU64(char *dst, uint64_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(val) : "memory");
#endif
}

__device__ __forceinline__ void PeerPushRemote3(const Sm70HyperMixPeerPtrs &p, size_t off, uint64_t val) {
    PeerStoreU64(p.pushA + off, val);
    PeerStoreU64(p.pushB + off, val);
    PeerStoreU64(p.pushC + off, val);
}

__device__ __forceinline__ void PeerPushAll4(const Sm70HyperMixPeerPtrs &p, size_t off, uint64_t val) {
    PeerStoreU64(p.selfSlot + off, val);
    PeerStoreU64(p.pushA + off, val);
    PeerStoreU64(p.pushB + off, val);
    PeerStoreU64(p.pushC + off, val);
}

__device__ __forceinline__ uint64_t PeerLoadU64(const uint64_t *ptr) {
    uint64_t v = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
#endif
    return v;
}

static constexpr uint32_t kSm70HyperMixSentU32 = 0x7f7f7f7fu;

// Each of 64 CTAs owns a fixed 32-channel input partition.
template <int Width>
struct alignas(128) HyperMixPartials {
    float down[8][64][4][Width];
    float sq[8][4][64];
    float inj[8][Width / 64][4][64];
};

struct alignas(128) Sm70HyperMixPeerBuffer {
    uint4 arSent[4][3][64][32];       // 384 KiB: 4 pages x 3 peer slots x 64 CTAs x 32 uint4 (8 rows x 4)
    uint4 loraDirect[4][8][32];       //  16 KiB: Zero-Copy direct all-4-ranks [page][row][rank*8 + v8]
    uint4 injDirect[4][4][8];         //   2 KiB: Off-critical-path HasInject [page][rank][row]
    uint4 hbSent[4][3][64][16];       // 192 KiB: 4 pages x 3 peer slots x 64 CTAs x 16 uint4 (up to 8 rows x 2 for f32)
    uint4 dflashFcSent[4][3][64][8];  //  96 KiB: 4 pages x 3 peers x 64 CTAs x 8 rows (8 BF16/uint4 = 512 cols/peer)
    uint4 pleEmbedSent[4][8192];      // 512 KiB: 4 pages x up to 8 rows x 4096 f32 (1024 uint4/row) or half
    uint4 pleKeySent[4][3][8][512];   // 768 KiB: 4 pages x 3 peers x 8 rows x 2048 f32 (512 uint4/row)
    uint4 pleValSent[4][3][8][128];   // 192 KiB: 4 pages x 3 peers x 8 rows x 512 f32 (128 uint4/row)
    uint4 pleResSent[4][64][256];     //   4 MiB: 4 pages x 64 CTAs x 256 uint4 (8 rows x 128 f32/CTA = 256 KiB/page)
    uint4 propSent[4][2];             // 128 B: 4 pages x 2 uint4 (anchor + up to 7 draft token IDs)
    float sqSum[4][32];               // 512 B: 4-page [page][rr*4+g]
    float downF32[4][4][8][64];       // 32 KiB: 4-page 1-barrier factored-RMS FP32 [page][g][rr][col] (TP4)
    float downF32Tp2[4][4][8][128];   // 64 KiB: 4-page 1-barrier factored-RMS FP32 [page][g][rr][col] (TP2)
    float injF32[4][4][8];            // 512 B: 4-page 1-barrier factored-RMS FP32 [page][g][rr] (TP4)
    float injF32Tp2[4][2][4][8];      // 1 KiB: 4-page 1-barrier factored-RMS FP32 [page][j][g][rr] (TP2)
    float pleSums[2][4][8][4];        //   1 KiB: double-buffered [slot][0=key,1=qry,2=dot,3=val][row][g]
    float dflashSumSq[4][8];          // 128 B: 4-page [page][rr]
    int barDpartPage[4];
    int barDflashFcPage[4];
    int loraDoneSeq;
    int hyperMixSeq;
    int dflashFcSeq;
    int propSeq;
    int pleSumToggle;
};

struct Sm70HyperMixPeerBufferOrdered : Sm70HyperMixPeerBuffer {
    HyperMixPartials<128> partial;
    float plePartial[8][13][64];
};

__device__ __forceinline__ void FenceGpuSm70() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}

struct Sm70HyperMixPeerBuffers {
    Sm70HyperMixPeerBuffer *self;
    Sm70HyperMixPeerBuffer *p0;
    Sm70HyperMixPeerBuffer *p1;
    Sm70HyperMixPeerBuffer *p2;
    int rank;
    int worldSize;
};

__device__ __forceinline__ int LoadGlobalCgS32(const int *p) {
    int v = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void StoreGlobalCgS32(int *p, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ float LoadGlobalCgF32Early(const float *p) {
    float v = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint4 LoadGlobalCgU4(const uint4 *p) {
    uint4 v{0u, 0u, 0u, 0u};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint4 LoadGlobalCvU4(const uint4 *p) {
    uint4 v{0u, 0u, 0u, 0u};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void StoreGlobalCgU4(uint4 *p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#endif
}

__device__ __forceinline__ void StoreGlobalWtU4(uint4 *p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

__device__ __forceinline__ bool IsHyperMixSentU4(uint4 v) {
    return (v.x == kSm70HyperMixSentU32) || (v.y == kSm70HyperMixSentU32) ||
           (v.z == kSm70HyperMixSentU32) || (v.w == kSm70HyperMixSentU32);
}

struct ScopedRelaxedCaptureMode {
    cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
    bool switched = false;
    ScopedRelaxedCaptureMode() {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
            prev = mode;
            switched = (prev != cudaStreamCaptureModeRelaxed);
        }
    }
    ~ScopedRelaxedCaptureMode() {
        if (switched) {
            cudaStreamCaptureMode restore = prev;
            cudaThreadExchangeStreamCaptureMode(&restore);
        }
    }
};

static std::mutex gSm70PackStreamMutex;
static std::unordered_map<int, cudaStream_t> gSm70PackStreams;

static cudaStream_t GetSm70PackStream(int dev) {
    std::lock_guard<std::mutex> lk(gSm70PackStreamMutex);
    auto it = gSm70PackStreams.find(dev);
    if (it != gSm70PackStreams.end()) return it->second;
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    gSm70PackStreams[dev] = st;
    return st;
}

static std::mutex gSm70HyperMixSentMutex;
static std::unordered_map<int, Sm70HyperMixPeerBuffer *> gSm70HyperMixPeerBuffers;

enum class Sm70PackKind { Router, SharedGateUp, SharedDown, SharedRow, HcDown, HcUp, HcInject, HcOutput, HcOutputFp8, Projection, AdaProjection, AdaHcOutput, AdaHcMix, Fp8Projection, DraftFc, Head };

struct Sm70WeightPackKey {
    Sm70PackKind kind;
    int device;
    std::array<const Data *, 4> owners;
    std::array<int, 4> layout;

    bool operator==(const Sm70WeightPackKey &other) const {
        return kind == other.kind && device == other.device && owners == other.owners && layout == other.layout;
    }
};

struct Sm70WeightPackHash {
    size_t operator()(const Sm70WeightPackKey &key) const {
        size_t h = size_t(key.kind) * 31 + key.device;
        for (const Data *owner : key.owners) h = h * 31 + std::hash<const Data *>{}(owner);
        for (int value : key.layout) h = h * 31 + value;
        return h;
    }
};

static std::mutex sm70WeightPackMutex;
static std::unordered_map<Sm70WeightPackKey, void *, Sm70WeightPackHash> sm70WeightPacks;

// Each source tensor retires all packs that depend on it before its storage
// changes. Borrowed views cannot own the lifetime of their source allocation.
template<class Pack>
static void *GetSm70WeightPack(const Sm70WeightPackKey &key, size_t bytes, const Pack &pack, bool lookupOnly = false) {
    if (key.device < 0 || !key.owners[0] || !bytes) return nullptr;
    for (const Data *owner : key.owners) {
        if (owner && (!owner->cudaData || owner->isFake || owner->cudaDataBorrowed)) return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(sm70WeightPackMutex);
        auto it = sm70WeightPacks.find(key);
        if (it != sm70WeightPacks.end()) return it->second;
    }
    if (lookupOnly) return nullptr;
    ScopedRelaxedCaptureMode relaxed;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess ||
        (previous != key.device && cudaSetDevice(key.device) != cudaSuccess)) return nullptr;
    // Optional, duplicate layouts must leave space for graph workspaces and
    // the output head. Only check on cache miss, never during graph replay.
    if ((key.kind == Sm70PackKind::Projection ||
         (key.kind == Sm70PackKind::HcDown && key.layout[0] == 1)) && FastllmCudaRuntimeArch() == 120) {
        constexpr size_t layoutHeadroom = size_t(2) << 30;
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < bytes + layoutHeadroom) {
            if (previous != key.device) cudaSetDevice(previous);
            return nullptr;
        }
    }
    cudaStream_t stream = GetSm70PackStream(key.device);
    void *buffer = nullptr;
    if (stream && cudaMalloc(&buffer, bytes) == cudaSuccess) {
        const bool ready = pack(buffer, stream) && cudaStreamSynchronize(stream) == cudaSuccess;
        void *selected = nullptr;
        if (ready) {
            std::lock_guard<std::mutex> lock(sm70WeightPackMutex);
            selected = sm70WeightPacks.emplace(key, buffer).first->second;
            for (const Data *owner : key.owners) {
                if (owner) owner->hasSm70PackedWeights = true;
            }
        }
        if (selected != buffer) cudaFree(buffer);
        buffer = selected;
    }
    if (!buffer) cudaGetLastError();
    if (previous != key.device) cudaSetDevice(previous);
    return buffer;
}

static Sm70HyperMixPeerBuffer *GetOrCreateSm70HyperMixPeerBuffer(int dev) {
    auto it = gSm70HyperMixPeerBuffers.find(dev);
    if (it != gSm70HyperMixPeerBuffers.end()) return it->second;
    ScopedRelaxedCaptureMode relaxed;
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != dev && cudaSetDevice(dev) != cudaSuccess) return nullptr;
    cudaStream_t pst = GetSm70PackStream(dev);
    Sm70HyperMixPeerBuffer *ring = nullptr;
    const size_t bytes = Sm70StrictReduction() ? sizeof(Sm70HyperMixPeerBufferOrdered) : sizeof(Sm70HyperMixPeerBuffer);
    const bool ok =
        pst != nullptr &&
        cudaMalloc(&ring, bytes) == cudaSuccess &&
        cudaMemsetAsync(ring, 0, bytes, pst) == cudaSuccess &&
        cudaMemsetAsync(ring->arSent, 0x7f, sizeof(ring->arSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->loraDirect, 0x7f, sizeof(ring->loraDirect), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->injDirect, 0x7f, sizeof(ring->injDirect), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->hbSent, 0x7f, sizeof(ring->hbSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->dflashFcSent, 0x7f, sizeof(ring->dflashFcSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->pleEmbedSent, 0x7f, sizeof(ring->pleEmbedSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->pleKeySent, 0x7f, sizeof(ring->pleKeySent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->pleValSent, 0x7f, sizeof(ring->pleValSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->pleResSent, 0x7f, sizeof(ring->pleResSent), pst) == cudaSuccess &&
        cudaMemsetAsync(ring->propSent, 0x7f, sizeof(ring->propSent), pst) == cudaSuccess &&
        cudaStreamSynchronize(pst) == cudaSuccess;
    if (!ok) {
        if (ring) cudaFree(ring);
        if (prev >= 0 && prev != dev) cudaSetDevice(prev);
        return nullptr;
    }
    if (prev >= 0 && prev != dev) cudaSetDevice(prev);
    gSm70HyperMixPeerBuffers[dev] = ring;
    return ring;
}

static bool GetSm70HyperMixPeerBuffers(int deviceId, Sm70HyperMixPeerBuffers &out) {
    thread_local int cachedDev = -1;
    thread_local bool cachedValid = false;
    thread_local Sm70HyperMixPeerBuffers cachedPeers{};
    if (cachedValid && cachedDev == deviceId) {
        out = cachedPeers;
        return true;
    }
    FastllmVoltaTaggedPeerTransport peer{};
    if (!FastllmGetVoltaTaggedPeerTransport(deviceId, peer)) return false;
    const int world = peer.worldSize;
    if ((world != 2 && world != 4) || peer.rank < 0 || peer.rank >= world) return false;
    Sm70HyperMixPeerBuffer *rings[4] = {};
    {
        std::lock_guard<std::mutex> lk(gSm70HyperMixSentMutex);
        for (int r = 0; r < world; ++r) {
            rings[r] = GetOrCreateSm70HyperMixPeerBuffer(peer.devices[r]);
            if (!rings[r]) return false;
        }
    }
    const int rk = peer.rank;
    out.rank = rk;
    out.worldSize = world;
    out.self = rings[rk];
    if (world == 2) {
        out.p0 = rings[rk ^ 1];
        out.p1 = nullptr;
        out.p2 = nullptr;
    } else {
        out.p0 = rings[(rk + 1) & 3];
        out.p1 = rings[(rk + 2) & 3];
        out.p2 = rings[(rk + 3) & 3];
    }
    cachedDev = deviceId;
    cachedPeers = out;
    cachedValid = true;
    return true;
}

thread_local bool gSm70W2ArmDirectPush = false;
thread_local bool gSm70W2Prepushed = false;
thread_local int gSm70W2PrepushedRows = 0;

__global__ __launch_bounds__(96)
void Qwen4Sm70DrainPrepushedArSentKernel(Sm70HyperMixPeerBuffers sent, int rows) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int colTile = blockIdx.x; // 0..63
    const int peerSlot = threadIdx.x >> 5; // 0..2
    const int lane = threadIdx.x & 31;
    const int numPeers = (sent.worldSize == 2) ? 1 : 3;
    if (peerSlot < numPeers && lane < rows * 4) {
        const int page = (LoadGlobalCgS32(&sent.self->hyperMixSeq) + 1) & 3;
        const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
        uint4 *slot = &sent.self->arSent[page][peerSlot][colTile][lane];
        uint4 v;
        do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
        StoreGlobalCgU4(slot, kSent);
    }
#endif
}

static void DrainSm70PrepushedArSent(int deviceId, int rows, cudaStream_t stream) {
    if (rows < 1 || rows > 8) return;
    Sm70HyperMixPeerBuffers sent{};
    if (!GetSm70HyperMixPeerBuffers(deviceId, sent)) return;
    Qwen4Sm70DrainPrepushedArSentKernel<<<64, 96, 0, stream>>>(sent, rows);
}

// Kernel 3-E4M3: 128-thread (4 K-warp!) 5-Slice Grouped Skinny SM70 NVFP4 W2 + Reduce + Shared Down!
// Coalesced packer for sharedDownW [2048, kInter] FP16 -> [64 colTiles, 4 splits, kSteps, 4 st, 32 lanes] uint4
template <int kInter = 128>
__global__ __launch_bounds__(128)
void PackSm70SharedDown64Kernel(const half * __restrict__ src, uint4 * __restrict__ dst) {
    constexpr int kSteps = kInter / 128;
    const int colTile = blockIdx.x; // 0..63
    const int tid = threadIdx.x;    // 0..127
    const int split = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const half *wRowBase = src + size_t(colTile * 32 + col) * kInter;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        const half *wRow = wRowBase + (step * 4 + split) * 32;
        uint4 *dBase = dst + ((size_t(colTile) * 4 + split) * kSteps + step) * 4 * 32 + lane;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            dBase[st * 32] = *reinterpret_cast<const uint4 *>(wRow + st * 8);
        }
    }
}

// FP32 shared expert. Router CTAs pack the activation once. In W13 the
// first 16 CTAs project it without rounding the hidden activation to half.
static __device__ __forceinline__ void Sm75SharedFp8Gate(
        const float *x, const fp8_fused::FloatTile *tiles, fp8_fused::FloatProjectionWeight w,
        bool marlin, int col, float *hidden, int rows) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int cb = col + (warp >= 4 ? 256 : 0);
    float sum[4] = {};
    w.inner = 2048;
    w.columns = 512;
#pragma unroll 1
    for (int kb = warp % 4; kb < 16; kb += 4) {
        if (marlin) fp8_fused::FloatTileDot<true>(w, x, tiles[kb], 0, cb, kb, rows, sum);
        else fp8_fused::FloatTileDot<false>(w, x, tiles[kb], 0, cb, kb, rows, sum);
    }
    __shared__ float4 part[8][32];
    part[warp][lane] = {sum[0], sum[1], sum[2], sum[3]};
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int row = lane % 4 * 2 + v % 2;
        if (row >= rows) continue;
        float gate = 0.f, up = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            gate += reinterpret_cast<const float *>(&part[i][lane])[v];
            up += reinterpret_cast<const float *>(&part[i+4][lane])[v];
        }
        hidden[row * 256 + col + lane / 4 + v / 2 * 8] = (gate / (1.f + expf(-gate))) * up;
    }
}

// Marlin stores each 16x64 tile in lane order. Each half of the CTA
// computes 32 columns for one side of SwiGLU over the same routed rows.
template<bool SharedFp8>
__global__ __launch_bounds__(256) void Sm75Fp8ExpertGateUp(
        uint8_t *const *weights, float *const *scales,
        const Sm70MoeRouteMeta *meta, half *routedAct, const void *input,
        const fp8_fused::FloatTile *tiles, fp8_fused::FloatProjectionWeight sharedW,
        bool sharedMarlin, float *hidden, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    // With FP16 projections the router already computed the shared expert.
    // Its input is the original half tensor, not the float router's cached copy.
    if constexpr (SharedFp8) {
        if (blockIdx.y < 2) {
            Sm75SharedFp8Gate(static_cast<const float *>(input), tiles, sharedW, sharedMarlin,
                              (blockIdx.y * 8 + blockIdx.x) * 16, hidden, rows);
            return;
        }
    }
    const half *x = SharedFp8 ? &meta->inputHalf[0][0] : static_cast<const half *>(input);
    const int u = blockIdx.y - (SharedFp8 ? 2 : 0);
    if (u >= meta->numUnique) return;
    const int expert = meta->uniqueExperts[u];
    const int begin = meta->uniqueOffsets[u], count = meta->uniqueOffsets[u + 1] - begin;
    const int tid = threadIdx.x, side = tid / 128, warp = tid / 32 % 4, lane = tid % 32;
    const int tile = blockIdx.x + side * 8;
    const int token[1] = {meta->routeTokens[begin + (lane / 4 < count ? lane / 4 : 0)]};
    const auto *w = reinterpret_cast<const uint32_t *>(weights[expert]);
    const float *sc = scales[expert] + tile / 4 * 16;
    float sum[2][4] = {};
#pragma unroll 1
    for (int kb = warp; kb < 16; kb += 4) {
        float acc[2][1][4] = {};
        fp8_fused::DotMarlinBlock128Half<half, 1, 2>(
            w, 8, tile / 2, tile % 2 * 2, x, token, 2048, kb, lane / 4, lane % 4, acc);
        const float scale = __ldg(sc + kb) * 256.f;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[j][i] = fmaf(acc[j][0][i], scale, sum[j][i]);
    }
    __shared__ float4 partial[2][2][4][32];
#pragma unroll
    for (int j = 0; j < 2; ++j)
        partial[side][j][warp][lane] = {sum[j][0], sum[j][1], sum[j][2], sum[j][3]};
    __syncthreads();
    const int row = tid / 32, col = tid % 32;
    if (row >= count) return;
    float v[2] = {};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[p] += reinterpret_cast<const float *>(&partial[p][col / 16][i][(col & 7) * 4 + row / 2])
                        [(col / 8 % 2) * 2 + row % 2];
        v[p] = __half2float(__float2half_rn(v[p]));
    }
    routedAct[(begin + row) * 256 + blockIdx.x * 32 + col] =
        __float2half_rn((v[0] / (1.f + __expf(-v[0]))) * v[1]);
#endif
}

// The last slice reduces the partials and optionally publishes the result to peers.
template <typename OutT, int kInter, bool ArDirectPush, int kWorldSize, bool Ordered, bool Fp8 = false,
          bool BlockFp8 = false, bool SharedFp8 = false, typename Table = uint8_t **>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// 64 column tiles x 5 slices fit in five blocks per SM on a 68-SM card.
// Leave enough registers for both K steps instead of forcing eight blocks.
__global__ __launch_bounds__(128, 5)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Allow more registers for the pipelined down projection on wider shards.
__global__ __launch_bounds__(128, kInter == 128 ? (ArDirectPush && kWorldSize == 4 && !Ordered ? 4 : 8) : 6)
#else
__global__ __launch_bounds__(128, Fp8 ? 5 : 8)
#endif
void Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel(
        const half * __restrict__ routedAct,
        const half * __restrict__ sharedAct,
        const Q4_GRID_CONSTANT Table downTable,
        const half * __restrict__ sharedDownW,
        const uint4 * __restrict__ sharedDownPacked,
        const Sm70MoeRouteMeta * __restrict__ meta,
        Sm70W2Scratch * __restrict__ w2Ws,
        OutT * __restrict__ output,
        Sm70HyperMixPeerBuffers sent,
        int rows, float *const *blockScales = nullptr,
        fp8_fused::FloatProjectionWeight sharedW = {}, bool sharedMarlin = false) {
    static_assert((!Fp8 && !std::is_same_v<Table, HalfExpertTable>) || (kInter == 512 && !Ordered && !ArDirectPush));
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int kSlices = 5;
#else
    const int kSlices = Ordered ? 5 : int(gridDim.z);
    const int group = blockIdx.y;
    meta += group;
    w2Ws += group;
    routedAct += group * 64 * kInter;
    sharedAct += group * 8 * kInter;
    output += group * 8 * kHidden;
    rows = min(rows - group * 8, 8);
#endif
    constexpr int kSteps = kInter / 128;
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int split = tid >> 5;  // 0..3
    const int colTile = blockIdx.x; // 0..63
    const int slice = blockIdx.z;
    const int colBase = colTile * 32;

    __shared__ const uint8_t *sDownPtrs[64];
    __shared__ const float *sScales[(Fp8 || BlockFp8) ? 64 : 1];
    __shared__ int32_t sUniqueOffsets[65];
    __shared__ int32_t sRouteTokens[64];
    __shared__ float sRouteScores[64];
    __shared__ float sSharedProb[8];
    __shared__ alignas(16) float sOut[4][8][32]; // 4 KB (half of 256t version!)

    __shared__ int orderedEnds[64];
    __shared__ int orderedCount;
    int numUnique;
    if constexpr (Ordered) {
        // Keep each expert in the same slice regardless of other rows in a verifier batch.
        if (tid < 32) {
            int used = 0;
#pragma unroll
            for (int first = 0; first < 64; first += 32) {
                const int idx = first + lane;
                const int id = idx < meta->numUnique ? meta->uniqueExperts[idx] : -1;
                const bool match = id >= 0 && id % kSlices == slice;
                const unsigned mask = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const int dst = used + __popc(mask & ((1u << lane) - 1u));
                    sDownPtrs[dst] = downTable[id];
                    if constexpr (BlockFp8) sScales[dst] = blockScales[id];
                    sUniqueOffsets[dst] = meta->uniqueOffsets[idx];
                    orderedEnds[dst] = meta->uniqueOffsets[idx + 1];
                }
                used += __popc(mask);
            }
            if (lane == 0) orderedCount = used;
        }
    } else {
        numUnique = meta->numUnique;
        if (tid < numUnique && tid < 64) {
            const int id = meta->uniqueExperts[tid];
            sDownPtrs[tid] = downTable[id];
            if constexpr (Fp8 || BlockFp8) sScales[tid] = blockScales[id];
        }
    }
    if (tid < 64) {
        sRouteTokens[tid] = meta->routeTokens[tid];
        sRouteScores[tid] = meta->routeScores[tid];
    }
    if constexpr (!Ordered) {
        if (tid <= numUnique && tid <= 64) sUniqueOffsets[tid] = meta->uniqueOffsets[tid];
    }
    if (tid < 8) sSharedProb[tid] = meta->sharedGateProb[tid];
    float *sOutFlat = &sOut[0][0][0];
#pragma unroll
    for (int i = 0; i < 8; ++i) sOutFlat[i * 128 + tid] = 0.0f;
    __syncthreads();


    if constexpr (Ordered) numUnique = orderedCount;
    const int firstExpert = Ordered ? 0 : slice;
    const int stride = Ordered ? 1 : kSlices;
#if QWEN4_VERIFY_MMA
    const int ch=lane>>2, token=2*(lane&3);
    for (int u=firstExpert; u<numUnique; u+=stride) {
        int start=sUniqueOffsets[u], count=(Ordered?orderedEnds[u]:sUniqueOffsets[u+1])-start;
        const half *x=ch<count ? routedAct+size_t(start+ch)*kInter : nullptr;
        float frag[8]={};
        if constexpr (std::is_same_v<Table, HalfExpertTable>) {
            mma16816::halfExpert<kInter, 4>(frag, sDownPtrs[u], colTile, x, split);
        } else if constexpr (Fp8) {
            mma16816::fp8Expert<kInter, 4>(frag, sDownPtrs[u], sScales[u], colTile, x, split);
        } else {
            mma16816::expert<kInter,kHidden,4>(frag,sDownPtrs[u],colTile,x,split);
        }
#pragma unroll
        for(int i=0;i<2;++i) if(token+i<count) {
            const int at=start+token+i;
            float *dst=sOut[split][sRouteTokens[at]]+ch;
            const float r=sRouteScores[at];
#pragma unroll
            for(int j=0;j<4;j++)dst[j*8]=fmaf(r,frag[2*j+i],dst[j*8]);
        }
        // Different experts may accumulate the same token from different lanes.
        __syncwarp();
    }
    if(slice==4){
        float frag[8]={};
#pragma unroll
        for(int step=0;step<kSteps;step++){
            int k=(step*4+split)*32+(lane&3)*8;
            uint4 x=ch<rows ? __ldg(reinterpret_cast<const uint4*>(sharedAct+size_t(ch)*kInter+k)) : make_uint4(0,0,0,0);
#pragma unroll
            for(int j=0;j<2;j++){
                const auto *w=sharedDownW+size_t(colBase+ch+16*j)*kInter+k;
                uint4 a=__ldg(reinterpret_cast<const uint4*>(w));
                uint4 b=__ldg(reinterpret_cast<const uint4*>(w+8*kInter));
                mma16816::mma(frag+4*j,a.x,b.x,a.y,b.y,x.x,x.y);
                mma16816::mma(frag+4*j,a.z,b.z,a.w,b.w,x.z,x.w);
            }
        }
#pragma unroll
        for(int i=0;i<2;++i)if(token+i<rows){
            float *dst=sOut[split][token+i]+ch;
#pragma unroll
            for(int j=0;j<4;j++)dst[j*8]=fmaf(sSharedProb[token+i],frag[2*j+i],dst[j*8]);
        }
    }
#else
    constexpr int kPairGroups = kInter / 32;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const int baseC = (lane & 12) * 2 + (lane & 2);
    const int r0 = (lane & 1) + ((lane & 16) >> 2);
    const int r1 = r0 + 2;
    const size_t wElemOff = (size_t(colTile) * kPairGroups + split) * 32 + col;
    constexpr size_t kScalesByteOff = size_t(kHidden) * kInter / 2;
    constexpr size_t kGlobalByteOff = kScalesByteOff + size_t(kHidden) * (kInter / 16);
    const half2 kPow14 = __float2half2_rn(16384.0f);
    if constexpr (BlockFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        if (SharedFp8 && slice == 0) {
            // One warp per 16 columns and 128-wide K segment. Reuse the
            // shared tile for both segments, retaining FP32 outlier handling.
            __shared__ fp8_fused::FloatTile tile;
            float value[4] = {};
            const float *x = reinterpret_cast<const float *>(sharedAct);
            const int cb = colBase + (split % 2) * 16;
            sharedW.inner = 256;
            sharedW.columns = 2048;
#pragma unroll 1
            for (int kb = 0; kb < 2; ++kb) {
                for (int r = split; r < 8; r += 4) {
                    const auto p = reinterpret_cast<const float4 *>(x + min(rows - 1, r) * 256 + kb * 128);
                    const auto v = __ldg(p + lane);
                    if (sharedMarlin) fp8_fused::PackFloatFragment<true>(tile, v, r);
                    else fp8_fused::PackFloatFragment<false>(tile, v, r);
                }
                __syncthreads();
                if (split / 2 == kb) {
                    if (sharedMarlin)
                        fp8_fused::FloatTileDotRows<1, true, true, true>(sharedW, x, &tile, 0, cb, kb, rows, &value);
                    else
                        fp8_fused::FloatTileDotRows<1, false, false, true>(sharedW, x, &tile, 0, cb, kb, rows, &value);
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane % 4 * 2 + i % 2;
                if (r < rows)
                    sOut[split][r][cb - colBase + lane / 4 + i / 2 * 8] = value[i] * sSharedProb[r];
            }
            __syncwarp();
        }
        // A warp owns a complete expert dot product for this output tile.
        // Use the original Marlin FP32 scales and retain the FP16 output
        // boundary before applying the per-route score.
        for (int u = firstExpert + split * stride; u < numUnique; u += 4 * stride) {
            const int begin = sUniqueOffsets[u];
            const int count = (Ordered ? orderedEnds[u] : sUniqueOffsets[u + 1]) - begin;
            const int pos[1] = {begin + (lane / 4 < count ? lane / 4 : 0)};
            const auto *w = reinterpret_cast<const uint32_t *>(sDownPtrs[u]);
            const float *sc = sScales[u] + colTile / 4 * 2;
            float sum[2][4] = {};
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                float acc[2][1][4] = {};
                fp8_fused::DotMarlinBlock128Half<half, 1, 2>(
                    w, 32, colTile / 2, colTile % 2 * 2, routedAct, pos, 256, kb, lane / 4, lane % 4, acc);
                const float scale = __ldg(sc + kb) * 256.f;
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[j][i] = fmaf(acc[j][0][i], scale, sum[j][i]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = lane % 4 * 2 + r;
                if (row < count) {
                    const int tok = sRouteTokens[begin + row];
                    const float score = sRouteScores[begin + row];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float &dst = sOut[split][tok][lane / 4 + 8 * j];
                        dst = fmaf(score, __half2float(__float2half_rn(sum[j / 2][j % 2 * 2 + r])), dst);
                    }
                }
            }
            __syncwarp();
        }
#endif
    } else if (firstExpert < numUnique) {
        if constexpr (kSteps == 1) {
            const uint8_t *bp0 = sDownPtrs[firstExpert];
            uint4 w0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bp0) + wElemOff);
            uint16_t s0 = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bp0 + kScalesByteOff) + wElemOff);
            float g0 = __ldg(reinterpret_cast<const float *>(bp0 + kGlobalByteOff) + colTile);

            uint4 w1 = make_uint4(0, 0, 0, 0);
            uint16_t s1 = 0;
            float g1 = 0.0f;
            if (firstExpert + stride < numUnique) {
                const uint8_t *bp1 = sDownPtrs[firstExpert + stride];
                w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bp1) + wElemOff);
                s1 = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bp1 + kScalesByteOff) + wElemOff);
                g1 = __ldg(reinterpret_cast<const float *>(bp1 + kGlobalByteOff) + colTile);
            }

            for (int uCur = firstExpert; uCur < numUnique; uCur += stride) {
                const uint4 wv = w0;
                const uint16_t sv = s0;
                const half2 gPow8 = __float2half2_rn(g0 * 256.0f);
                const int start = sUniqueOffsets[uCur];
                const int cnt = (Ordered ? orderedEnds[uCur] : sUniqueOffsets[uCur + 1]) - start;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
                // Every live expert has at least one route. Fill unused MMA rows
                // from its first activation and discard them via r0/r1 below.
                const int route = start + (owner < cnt ? owner : 0);
                const uint4 *x = reinterpret_cast<const uint4 *>(routedAct + size_t(route) * kInter + split * 32);
                const uint4 a = __ldg(x), b = __ldg(x + 1);
                const uint4 c = __ldg(x + 2), d = __ldg(x + 3);
#else
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                uint4 c = make_uint4(0, 0, 0, 0), d = make_uint4(0, 0, 0, 0);
                if (owner < cnt) {
                    const uint4 *x = reinterpret_cast<const uint4 *>(routedAct + size_t(start + owner) * kInter + split * 32);
                    a = __ldg(x + 0); b = __ldg(x + 1);
                    c = __ldg(x + 2); d = __ldg(x + 3);
                }
#endif

                w0 = w1; s0 = s1; g0 = g1;
                const int uPref = uCur + 2 * stride;
                if (uPref < numUnique) {
                    const uint8_t *bpN = sDownPtrs[uPref];
                    w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bpN) + wElemOff);
                    s1 = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bpN + kScalesByteOff) + wElemOff);
                    g1 = __ldg(reinterpret_cast<const float *>(bpN + kGlobalByteOff) + colTile);
                }

                half2 scA, scB;
                Decode2E4M3Scale14(sv, gPow8, kPow14, scA, scB);
                float acc[8] = {};
                s884gate::Accumulate(make_uint2(a.x, a.y), DecodePairFast<0>(wv.x, scA), DecodePairFast<1>(wv.x, scA), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), DecodePairFast<2>(wv.x, scA), DecodePairFast<3>(wv.x, scA), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), DecodePairFast<0>(wv.y, scA), DecodePairFast<1>(wv.y, scA), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), DecodePairFast<2>(wv.y, scA), DecodePairFast<3>(wv.y, scA), acc);
                s884gate::Accumulate(make_uint2(c.x, c.y), DecodePairFast<0>(wv.z, scB), DecodePairFast<1>(wv.z, scB), acc);
                s884gate::Accumulate(make_uint2(c.z, c.w), DecodePairFast<2>(wv.z, scB), DecodePairFast<3>(wv.z, scB), acc);
                s884gate::Accumulate(make_uint2(d.x, d.y), DecodePairFast<0>(wv.w, scB), DecodePairFast<1>(wv.w, scB), acc);
                s884gate::Accumulate(make_uint2(d.z, d.w), DecodePairFast<2>(wv.w, scB), DecodePairFast<3>(wv.w, scB), acc);

                if (r0 < cnt) {
                    const int tok = sRouteTokens[start + r0];
                    const float w = sRouteScores[start + r0];
                    sOut[split][tok][baseC + 0] = fmaf(w, acc[0], sOut[split][tok][baseC + 0]);
                    sOut[split][tok][baseC + 1] = fmaf(w, acc[1], sOut[split][tok][baseC + 1]);
                    sOut[split][tok][baseC + 4] = fmaf(w, acc[4], sOut[split][tok][baseC + 4]);
                    sOut[split][tok][baseC + 5] = fmaf(w, acc[5], sOut[split][tok][baseC + 5]);
                }
                if (r1 < cnt) {
                    const int tok = sRouteTokens[start + r1];
                    const float w = sRouteScores[start + r1];
                    sOut[split][tok][baseC + 0] = fmaf(w, acc[2], sOut[split][tok][baseC + 0]);
                    sOut[split][tok][baseC + 1] = fmaf(w, acc[3], sOut[split][tok][baseC + 1]);
                    sOut[split][tok][baseC + 4] = fmaf(w, acc[6], sOut[split][tok][baseC + 4]);
                    sOut[split][tok][baseC + 5] = fmaf(w, acc[7], sOut[split][tok][baseC + 5]);
                }
            }
        } else {
            const uint8_t *bpCur = sDownPtrs[firstExpert];
            uint4 wCur = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bpCur) + wElemOff);
            uint16_t sCur = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bpCur + kScalesByteOff) + wElemOff);
            float gCur = __ldg(reinterpret_cast<const float *>(bpCur + kGlobalByteOff) + colTile);

            for (int uCur = firstExpert; uCur < numUnique; uCur += stride) {
                const half2 gPow8 = __float2half2_rn(gCur * 256.0f);
                const int start = sUniqueOffsets[uCur];
                const int cnt = (Ordered ? orderedEnds[uCur] : sUniqueOffsets[uCur + 1]) - start;
                const half *xBase = (owner < cnt) ? (routedAct + size_t(start + owner) * kInter) : nullptr;
                const uint8_t *bpNext = (uCur + stride < numUnique) ? sDownPtrs[uCur + stride] : nullptr;
                float gNext = bpNext ? __ldg(reinterpret_cast<const float *>(bpNext + kGlobalByteOff) + colTile) : 0.0f;

                float acc[8] = {};
#pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const uint4 wv = wCur;
                    const uint16_t sv = sCur;
                    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                    uint4 c = make_uint4(0, 0, 0, 0), d = make_uint4(0, 0, 0, 0);
                    if (xBase) {
                        const uint4 *x = reinterpret_cast<const uint4 *>(xBase + (step * 4 + split) * 32);
                        a = __ldg(x + 0); b = __ldg(x + 1);
                        c = __ldg(x + 2); d = __ldg(x + 3);
                    }
                    if (step + 1 < kSteps) {
                        const size_t nextOff = wElemOff + size_t((step + 1) * 4) * 32;
                        wCur = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bpCur) + nextOff);
                        sCur = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bpCur + kScalesByteOff) + nextOff);
                    } else if (bpNext) {
                        wCur = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(bpNext) + wElemOff);
                        sCur = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(bpNext + kScalesByteOff) + wElemOff);
                    }
                    half2 scA, scB;
                    Decode2E4M3Scale14(sv, gPow8, kPow14, scA, scB);
                    s884gate::Accumulate(make_uint2(a.x, a.y), DecodePairFast<0>(wv.x, scA), DecodePairFast<1>(wv.x, scA), acc);
                    s884gate::Accumulate(make_uint2(a.z, a.w), DecodePairFast<2>(wv.x, scA), DecodePairFast<3>(wv.x, scA), acc);
                    s884gate::Accumulate(make_uint2(b.x, b.y), DecodePairFast<0>(wv.y, scA), DecodePairFast<1>(wv.y, scA), acc);
                    s884gate::Accumulate(make_uint2(b.z, b.w), DecodePairFast<2>(wv.y, scA), DecodePairFast<3>(wv.y, scA), acc);
                    s884gate::Accumulate(make_uint2(c.x, c.y), DecodePairFast<0>(wv.z, scB), DecodePairFast<1>(wv.z, scB), acc);
                    s884gate::Accumulate(make_uint2(c.z, c.w), DecodePairFast<2>(wv.z, scB), DecodePairFast<3>(wv.z, scB), acc);
                    s884gate::Accumulate(make_uint2(d.x, d.y), DecodePairFast<0>(wv.w, scB), DecodePairFast<1>(wv.w, scB), acc);
                    s884gate::Accumulate(make_uint2(d.z, d.w), DecodePairFast<2>(wv.w, scB), DecodePairFast<3>(wv.w, scB), acc);
                }
                bpCur = bpNext;
                gCur = gNext;

                if (r0 < cnt) {
                    const int tok = sRouteTokens[start + r0];
                    const float w = sRouteScores[start + r0];
                    sOut[split][tok][baseC + 0] = fmaf(w, acc[0], sOut[split][tok][baseC + 0]);
                    sOut[split][tok][baseC + 1] = fmaf(w, acc[1], sOut[split][tok][baseC + 1]);
                    sOut[split][tok][baseC + 4] = fmaf(w, acc[4], sOut[split][tok][baseC + 4]);
                    sOut[split][tok][baseC + 5] = fmaf(w, acc[5], sOut[split][tok][baseC + 5]);
                }
                if (r1 < cnt) {
                    const int tok = sRouteTokens[start + r1];
                    const float w = sRouteScores[start + r1];
                    sOut[split][tok][baseC + 0] = fmaf(w, acc[2], sOut[split][tok][baseC + 0]);
                    sOut[split][tok][baseC + 1] = fmaf(w, acc[3], sOut[split][tok][baseC + 1]);
                    sOut[split][tok][baseC + 4] = fmaf(w, acc[6], sOut[split][tok][baseC + 4]);
                    sOut[split][tok][baseC + 5] = fmaf(w, acc[7], sOut[split][tok][baseC + 5]);
                }
            }
        }
    }

    if (!SharedFp8 && slice == 4) {
        float sAcc[8] = {};
        const half *wRowBase = sharedDownPacked ? nullptr : (sharedDownW + size_t(colBase + col) * kInter);
#pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            uint4 w0, w1, w2, w3;
            if (sharedDownPacked) {
                const uint4 * __restrict__ sdBase =
                    sharedDownPacked + ((size_t(colTile) * 4 + split) * kSteps + step) * 4 * 32 + lane;
                w0 = LoadGlobalCsU4(sdBase + 0 * 32);
                w1 = LoadGlobalCsU4(sdBase + 1 * 32);
                w2 = LoadGlobalCsU4(sdBase + 2 * 32);
                w3 = LoadGlobalCsU4(sdBase + 3 * 32);
            } else {
                const half * __restrict__ wRow = wRowBase + (step * 4 + split) * 32;
                w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + 0));
                w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + 8));
                w2 = __ldg(reinterpret_cast<const uint4 *>(wRow + 16));
                w3 = __ldg(reinterpret_cast<const uint4 *>(wRow + 24));
            }
            uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
            uint4 c = make_uint4(0, 0, 0, 0), d = make_uint4(0, 0, 0, 0);
            if (owner < rows) {
                const uint4 *x = reinterpret_cast<const uint4 *>(sharedAct + size_t(owner) * kInter + (step * 4 + split) * 32);
                a = __ldg(x + 0); b = __ldg(x + 1);
                c = __ldg(x + 2); d = __ldg(x + 3);
            }
            s884gate::Accumulate(make_uint2(a.x, a.y), w0.x, w0.y, sAcc);
            s884gate::Accumulate(make_uint2(a.z, a.w), w0.z, w0.w, sAcc);
            s884gate::Accumulate(make_uint2(b.x, b.y), w1.x, w1.y, sAcc);
            s884gate::Accumulate(make_uint2(b.z, b.w), w1.z, w1.w, sAcc);
            s884gate::Accumulate(make_uint2(c.x, c.y), w2.x, w2.y, sAcc);
            s884gate::Accumulate(make_uint2(c.z, c.w), w2.z, w2.w, sAcc);
            s884gate::Accumulate(make_uint2(d.x, d.y), w3.x, w3.y, sAcc);
            s884gate::Accumulate(make_uint2(d.z, d.w), w3.z, w3.w, sAcc);
        }
        if (r0 < rows) {
            const float p = sSharedProb[r0];
            sOut[split][r0][baseC + 0] = fmaf(p, sAcc[0], sOut[split][r0][baseC + 0]);
            sOut[split][r0][baseC + 1] = fmaf(p, sAcc[1], sOut[split][r0][baseC + 1]);
            sOut[split][r0][baseC + 4] = fmaf(p, sAcc[4], sOut[split][r0][baseC + 4]);
            sOut[split][r0][baseC + 5] = fmaf(p, sAcc[5], sOut[split][r0][baseC + 5]);
        }
        if (r1 < rows) {
            const float p = sSharedProb[r1];
            sOut[split][r1][baseC + 0] = fmaf(p, sAcc[2], sOut[split][r1][baseC + 0]);
            sOut[split][r1][baseC + 1] = fmaf(p, sAcc[3], sOut[split][r1][baseC + 1]);
            sOut[split][r1][baseC + 4] = fmaf(p, sAcc[6], sOut[split][r1][baseC + 4]);
            sOut[split][r1][baseC + 5] = fmaf(p, sAcc[7], sOut[split][r1][baseC + 5]);
        }
    }
#endif
    __syncthreads();

    for (int idx = tid; idx < rows * 32; idx += 128) {
        const int rr = idx >> 5;
        const int cc = idx & 31;
        const float sum = (sOut[0][rr][cc] + sOut[1][rr][cc]) + (sOut[2][rr][cc] + sOut[3][rr][cc]);
        if constexpr (Ordered) {
            static_cast<Sm70W2ScratchOrdered *>(w2Ws)->splitSum[slice][rr][colBase + cc] = sum;
        } else {
            atomicAdd(&w2Ws->accum[rr][colBase + cc], sum);
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int sIsLastSlice;
    if (tid == 0) {
        const int arr = atomicAdd(&w2Ws->tileDone[colTile], 1) + 1;
        sIsLastSlice = (arr == kSlices) ? 1 : 0;
        if (sIsLastSlice) w2Ws->tileDone[colTile] = 0;
    }
    __syncthreads();

    if (sIsLastSlice) {
        if constexpr (Ordered) {
            // Each tile's last CTA folds the same five partials in slice order.
            const auto *partials = static_cast<const Sm70W2ScratchOrdered *>(w2Ws);
            half *const tmp = reinterpret_cast<half *>(sOutFlat);
            for (int idx = tid; idx < rows * 32; idx += 128) {
                const int rr = idx >> 5;
                const int colOut = colBase + (idx & 31);
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < kSlices; ++i)
                    sum += LoadGlobalCgF32Early(&partials->splitSum[i][rr][colOut]);
                if constexpr (std::is_same_v<OutT, half>) {
                    half h = __float2half_rn(sum);
                    output[size_t(rr) * kHidden + colOut] = h;
                    if constexpr (ArDirectPush) tmp[idx] = h;
                } else {
                    output[size_t(rr) * kHidden + colOut] = sum;
                }
            }
        }
        if constexpr (ArDirectPush && std::is_same_v<OutT, half>) {
            const int page = (LoadGlobalCgS32(&sent.self->hyperMixSeq) + 1) & 3;
            uint4 *sPush = reinterpret_cast<uint4 *>(sOutFlat);
            if (!Ordered && tid < rows * 4) {
                const int rr = tid >> 2;
                const int v4 = tid & 3;
                const int c0 = colBase + v4 * 8;
                float4 a0, a1;
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w)
                             : "l"(&w2Ws->accum[rr][c0]));
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w)
                             : "l"(&w2Ws->accum[rr][c0 + 4]));
                *reinterpret_cast<float4 *>(&w2Ws->accum[rr][c0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4 *>(&w2Ws->accum[rr][c0 + 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                uint4 val;
                __half2 *hp = reinterpret_cast<__half2 *>(&val);
                hp[0] = __floats2half2_rn(a0.x, a0.y);
                hp[1] = __floats2half2_rn(a0.z, a0.w);
                hp[2] = __floats2half2_rn(a1.x, a1.y);
                hp[3] = __floats2half2_rn(a1.z, a1.w);
                *reinterpret_cast<uint4 *>(output + size_t(rr) * kHidden + c0) = val;
                sPush[tid] = val;
            }
            __syncthreads();
            if constexpr (kWorldSize == 2) {
                if (split == 0 && lane < rows * 4) {
                    const uint4 val = sPush[lane];
                    StoreGlobalWtU4(&sent.p0->arSent[page][0][colTile][lane], val);
                }
            } else {
                if (split < 3 && lane < rows * 4) {
                    const uint4 val = sPush[lane];
                    const int rk = sent.rank;
                    const int pr = (rk + 1 + split) & 3;
                    const int mySlot = (rk < pr) ? rk : (rk - 1);
                    Sm70HyperMixPeerBuffer *peer = (split == 0) ? sent.p0 : ((split == 1) ? sent.p1 : sent.p2);
                    StoreGlobalWtU4(&peer->arSent[page][mySlot][colTile][lane], val);
                }
            }
        } else if constexpr (!Ordered) {
            for (int idx = tid; idx < rows * 32; idx += 128) {
                const int rr = idx >> 5;
                const int cc = idx & 31;
                const float val = w2Ws->accum[rr][colBase + cc];
                w2Ws->accum[rr][colBase + cc] = 0.0f;
                const size_t outIdx = size_t(rr) * kHidden + colBase + cc;
                if constexpr (std::is_same_v<OutT, half>) {
                    output[outIdx] = __float2half_rn(val);
                } else {
                    output[outIdx] = val;
                }
            }
        }
    }
#endif
}


// Kernel 3: Zero-Spill 16-Warp (1,024 warps/GPU!) Grouped Skinny SM70 NVFP4 W2 + Reduce + Shared Down.
// Grid: dim3(hidden / 32, 1, 1) = 64 CTAs, Block: 512 threads (2 expert-halves x 8 K-warps).
// ZERO local memory stack spills! Each warp accumulates directly into its own shared sOut[warp][tok][col]
// because within any single expert u, all active tokens are strictly distinct (no duplicate expert in top-8)!
template <typename OutT>
__global__ __launch_bounds__(512, 1)
void Qwen4Sm70SkinnyW2ReduceWithSharedKernel(
        const half * __restrict__ routedAct,
        const half * __restrict__ sharedAct,
        uint8_t *const * __restrict__ downTable,
        const half * __restrict__ sharedDownW,
        const Sm70MoeRouteMeta * __restrict__ meta,
        OutT * __restrict__ output,
        int rows, int hidden, int inter) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kSplitWarps = 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;       // 0..15
    const int uHalf = warp >> 3;     // 0 or 1 (splits unique experts 2-way!)
    const int split = warp & 7;      // 0..7 along K=inter
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const int baseC = (lane & 12) * 2 + (lane & 2);
    const int colBase = blockIdx.x * 32;
    const int groups = inter >> 4;   // 8 for inter=128

    __shared__ const uint32_t *sDownPtrs[64];
    __shared__ int32_t sUniqueExperts[64];
    __shared__ int32_t sUniqueOffsets[65];
    __shared__ int32_t sRouteTokens[64];
    __shared__ float sRouteScores[64];
    __shared__ float sSharedProb[8];
    __shared__ float sOut[16][8][32]; // 16 KiB of partial outputs.

    const int numUnique = meta->numUnique;
    if (tid < numUnique && tid < 64) {
        const int eId = meta->uniqueExperts[tid];
        sUniqueExperts[tid] = eId;
        sDownPtrs[tid] = reinterpret_cast<const uint32_t *>(downTable[eId]);
    }
    if (tid < 64) {
        sRouteTokens[tid] = meta->routeTokens[tid];
        sRouteScores[tid] = meta->routeScores[tid];
    }
    if (tid <= numUnique && tid <= 64) sUniqueOffsets[tid] = meta->uniqueOffsets[tid];
    if (tid < 8) sSharedProb[tid] = meta->sharedGateProb[tid];
    // Zero sOut (4096 floats / 512 threads = 8 floats/thread)
    float *sOutFlat = &sOut[0][0][0];
#pragma unroll
    for (int i = 0; i < 8; ++i) sOutFlat[i * 512 + tid] = 0.0f;
    __syncthreads();

    const int r0 = (lane & 1) + ((lane & 16) >> 2);
    const int r1 = r0 + 2;

    if (groups == 8) {
        // Fast path for inter == 128 (groups == 8 == kSplitWarps): 2-expert-ahead prefetch + preloaded sDownPtrs!
        const size_t wOff = size_t(blockIdx.x) * 512 + split * 64 + col;
        const size_t sOff = size_t(hidden) * 16;
        const size_t scIdx = size_t(split) * hidden + colBase + col;
        if (uHalf < numUnique) {
            const uint32_t *wp0 = sDownPtrs[uHalf];
            uint32_t lo0 = __ldg(wp0 + wOff);
            uint32_t hi0 = __ldg(wp0 + wOff + 32);
            half sc0 = __ldg(reinterpret_cast<const half *>(wp0 + sOff) + scIdx);

            uint32_t lo1 = 0u, hi1 = 0u;
            half sc1 = __float2half(0.0f);
            if (uHalf + 2 < numUnique) {
                const uint32_t *wp1 = sDownPtrs[uHalf + 2];
                lo1 = __ldg(wp1 + wOff);
                hi1 = __ldg(wp1 + wOff + 32);
                sc1 = __ldg(reinterpret_cast<const half *>(wp1 + sOff) + scIdx);
            }

            for (int uCur = uHalf; uCur < numUnique; uCur += 2) {
                const uint32_t lo = lo0;
                const uint32_t hi = hi0;
                const half2 scale = __half2half2(sc0);
                const int start = sUniqueOffsets[uCur];
                const int cnt = sUniqueOffsets[uCur + 1] - start;

                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (owner < cnt) {
                    const uint4 *x = reinterpret_cast<const uint4 *>(routedAct + size_t(start + owner) * 128 + split * 16);
                    a = __ldg(x);
                    b = __ldg(x + 1);
                }

                lo0 = lo1; hi0 = hi1; sc0 = sc1;
                const int uPref = uCur + 4;
                if (uPref < numUnique) {
                    const uint32_t *wpN = sDownPtrs[uPref];
                    lo1 = __ldg(wpN + wOff);
                    hi1 = __ldg(wpN + wOff + 32);
                    sc1 = __ldg(reinterpret_cast<const half *>(wpN + sOff) + scIdx);
                }

                float acc[8] = {};
                s884gate::Accumulate(make_uint2(a.x, a.y), s884gate::DecodePair<0>(lo, scale), s884gate::DecodePair<1>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), s884gate::DecodePair<2>(lo, scale), s884gate::DecodePair<3>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), s884gate::DecodePair<0>(hi, scale), s884gate::DecodePair<1>(hi, scale), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), s884gate::DecodePair<2>(hi, scale), s884gate::DecodePair<3>(hi, scale), acc);

                if (r0 < cnt) {
                    const int tok = sRouteTokens[start + r0];
                    const float w = sRouteScores[start + r0];
                    sOut[warp][tok][baseC + 0] = fmaf(w, acc[0], sOut[warp][tok][baseC + 0]);
                    sOut[warp][tok][baseC + 1] = fmaf(w, acc[1], sOut[warp][tok][baseC + 1]);
                    sOut[warp][tok][baseC + 4] = fmaf(w, acc[4], sOut[warp][tok][baseC + 4]);
                    sOut[warp][tok][baseC + 5] = fmaf(w, acc[5], sOut[warp][tok][baseC + 5]);
                }
                if (r1 < cnt) {
                    const int tok = sRouteTokens[start + r1];
                    const float w = sRouteScores[start + r1];
                    sOut[warp][tok][baseC + 0] = fmaf(w, acc[2], sOut[warp][tok][baseC + 0]);
                    sOut[warp][tok][baseC + 1] = fmaf(w, acc[3], sOut[warp][tok][baseC + 1]);
                    sOut[warp][tok][baseC + 4] = fmaf(w, acc[6], sOut[warp][tok][baseC + 4]);
                    sOut[warp][tok][baseC + 5] = fmaf(w, acc[7], sOut[warp][tok][baseC + 5]);
                }
            }
        }
    } else {
        for (int u = uHalf; u < numUnique; u += 2) {
            const int start = sUniqueOffsets[u];
            const int cnt = sUniqueOffsets[u + 1] - start;
            const int expertId = sUniqueExperts[u];
            const uint32_t * __restrict__ weights = reinterpret_cast<const uint32_t *>(downTable[expertId]);
            const half * __restrict__ scales = reinterpret_cast<const half *>(weights + size_t(hidden) * inter / 8);
            const uint32_t * __restrict__ words = weights + size_t(blockIdx.x) * groups * 64 + col;
            const half * __restrict__ groupScales = scales + colBase + col;

            float acc[8] = {};
            for (int g = split; g < groups; g += kSplitWarps) {
                const uint32_t lo = __ldg(words + g * 64);
                const uint32_t hi = __ldg(words + g * 64 + 32);
                const half2 scale = __half2half2(__ldg(groupScales + size_t(g) * hidden));
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (owner < cnt) {
                    const uint4 *x = reinterpret_cast<const uint4 *>(routedAct + size_t(start + owner) * inter + g * 16);
                    a = __ldg(x);
                    b = __ldg(x + 1);
                }
                s884gate::Accumulate(make_uint2(a.x, a.y), s884gate::DecodePair<0>(lo, scale), s884gate::DecodePair<1>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(a.z, a.w), s884gate::DecodePair<2>(lo, scale), s884gate::DecodePair<3>(lo, scale), acc);
                s884gate::Accumulate(make_uint2(b.x, b.y), s884gate::DecodePair<0>(hi, scale), s884gate::DecodePair<1>(hi, scale), acc);
                s884gate::Accumulate(make_uint2(b.z, b.w), s884gate::DecodePair<2>(hi, scale), s884gate::DecodePair<3>(hi, scale), acc);
            }
            if (r0 < cnt) {
                const int tok = sRouteTokens[start + r0];
                const float w = sRouteScores[start + r0];
                sOut[warp][tok][baseC + 0] = fmaf(w, acc[0], sOut[warp][tok][baseC + 0]);
                sOut[warp][tok][baseC + 1] = fmaf(w, acc[1], sOut[warp][tok][baseC + 1]);
                sOut[warp][tok][baseC + 4] = fmaf(w, acc[4], sOut[warp][tok][baseC + 4]);
                sOut[warp][tok][baseC + 5] = fmaf(w, acc[5], sOut[warp][tok][baseC + 5]);
            }
            if (r1 < cnt) {
                const int tok = sRouteTokens[start + r1];
                const float w = sRouteScores[start + r1];
                sOut[warp][tok][baseC + 0] = fmaf(w, acc[2], sOut[warp][tok][baseC + 0]);
                sOut[warp][tok][baseC + 1] = fmaf(w, acc[3], sOut[warp][tok][baseC + 1]);
                sOut[warp][tok][baseC + 4] = fmaf(w, acc[6], sOut[warp][tok][baseC + 4]);
                sOut[warp][tok][baseC + 5] = fmaf(w, acc[7], sOut[warp][tok][baseC + 5]);
            }
        }
    }

    // Add gated shared expert down projection on uHalf == 1 (balances odd numUnique!).
    if (uHalf == 1) {
        const half * __restrict__ wRow = sharedDownW + size_t(colBase + col) * inter;
        float sAcc[8] = {};
        for (int g = split; g < groups; g += kSplitWarps) {
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + g * 16));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + g * 16 + 8));
            uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
            if (owner < rows) {
                const uint4 *x = reinterpret_cast<const uint4 *>(sharedAct + size_t(owner) * inter + g * 16);
                a = __ldg(x);
                b = __ldg(x + 1);
            }
            s884gate::Accumulate(make_uint2(a.x, a.y), w0.x, w0.y, sAcc);
            s884gate::Accumulate(make_uint2(a.z, a.w), w0.z, w0.w, sAcc);
            s884gate::Accumulate(make_uint2(b.x, b.y), w1.x, w1.y, sAcc);
            s884gate::Accumulate(make_uint2(b.z, b.w), w1.z, w1.w, sAcc);
        }
        if (r0 < rows) {
            const float p = sSharedProb[r0];
            sOut[warp][r0][baseC + 0] = fmaf(p, sAcc[0], sOut[warp][r0][baseC + 0]);
            sOut[warp][r0][baseC + 1] = fmaf(p, sAcc[1], sOut[warp][r0][baseC + 1]);
            sOut[warp][r0][baseC + 4] = fmaf(p, sAcc[4], sOut[warp][r0][baseC + 4]);
            sOut[warp][r0][baseC + 5] = fmaf(p, sAcc[5], sOut[warp][r0][baseC + 5]);
        }
        if (r1 < rows) {
            const float p = sSharedProb[r1];
            sOut[warp][r1][baseC + 0] = fmaf(p, sAcc[2], sOut[warp][r1][baseC + 0]);
            sOut[warp][r1][baseC + 1] = fmaf(p, sAcc[3], sOut[warp][r1][baseC + 1]);
            sOut[warp][r1][baseC + 4] = fmaf(p, sAcc[6], sOut[warp][r1][baseC + 4]);
            sOut[warp][r1][baseC + 5] = fmaf(p, sAcc[7], sOut[warp][r1][baseC + 5]);
        }
    }
    __syncthreads();

    const int totalOut = rows * 32;
    if (tid < totalOut) {
        const int r = tid >> 5;
        const int c = tid & 31;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sOut[w][r][c];
        const size_t outIdx = size_t(r) * hidden + colBase + c;
        if constexpr (std::is_same_v<OutT, half>) {
            output[outIdx] = __float2half_rn(sum);
        } else {
            output[outIdx] = sum;
        }
    }
#endif
}


// Build directly into the tensor-core layout once, including the local HC
// shard. No whole-matrix FP16 temporary is required. Logical FP8 rows may
// have been reordered in place for the Marlin prefill path.
struct Sm75ProjectionScales {
    float values[128];
};

__global__ void PackSm75Fp8FusionKernel(fp8_fused::FloatProjectionWeight w, Sm75ProjectionScales scales, bool marlin,
                                        Sm70PackKind kind, int rank, half *packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i & 31;
    const int quad = (lane >> 2) & 3;
    const int owner = (lane & 3) + ((lane >> 2) & 4);
    const int bid = i >> 11, warp = (i >> 7) & 15, step = (i >> 5) & 3;
    int row, k;
    if (kind == Sm70PackKind::HcDown) {
        row = rank * 128 + (warp >> 2) * 32 + quad * 8 + owner;
        k = (warp & 3) * 2048 + bid * 32 + step * 8;
    } else if (kind == Sm70PackKind::HcUp) {
        row = quad * 2048 + bid * 32 + rank * 16 + (warp >> 3) * 8 + owner;
        k = (warp & 7) * 32 + step * 8;
    } else if (kind == Sm70PackKind::HcInject) {
        row = rank * 2 + ((i >> 4) & 1);
        k = ((i >> 2) & 3) * 2048 + (i >> 5) * 32 + (i & 3) * 8;
    } else if (kind == Sm70PackKind::SharedGateUp) {
        const int warp8 = (i >> 9) & 7;
        row = (warp8 >> 2) * (w.columns / 2) + (i >> 12) * 8 + owner;
        k = (warp8 & 3) * 512 + ((i >> 5) & 15) * 32 + quad * 8;
    } else if (kind == Sm70PackKind::SharedDown) {
        const int steps = w.inner / 128;
        const int block = (i >> 7) / steps;
        row = (block >> 2) * 32 + quad * 8 + owner;
        k = ((i >> 7) % steps * 4 + (block & 3)) * 32 + step * 8;
    } else {
        row = i * 8 / w.inner;
        k = i * 8 % w.inner;
    }
    const float scale = scales.values[(row / w.blockK) * (w.inner / 128) + k / 128];
    uint2 bytes;
    if (!marlin) {
        bytes = *reinterpret_cast<const uint2 *>(w.words + (row * w.inner + k) / 4);
    } else {
        const int tile = (k / 16) * (w.columns / 64) + row / 64;
        const int off = tile * 256 + (row % 8) * 32 + ((row % 64) / 16) * 2 + (row / 8) % 2;
        const int shift = k & 8;
        const unsigned a = w.words[off] >> shift, b = w.words[off + 8] >> shift;
        const unsigned c = w.words[off + 16] >> shift, d = w.words[off + 24] >> shift;
        bytes = make_uint2(__byte_perm(a, b, 0x6420), __byte_perm(c, d, 0x6420));
    }
    half out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = __float2half_rn(fp8_fused::E4m3Float((j < 4 ? bytes.x : bytes.y) >> ((j & 3) * 8)) * scale);
    }
    uint4 word;
    memcpy(&word, out, sizeof(word));
    reinterpret_cast<uint4 *>(packed)[i] = word;
}

static const half *PackSm75Fp8Projection(const Data &w, int device, Sm70PackKind kind, int rank = 0) {
    bool marlin = false;
    if (w.dims.size() != 2 || w.IsRepacked || FastllmCudaRuntimeArch() != 75 ||
        !fp8_fused::ValidBlock128Fp8Weight(w, device, w.dims[1], w.dims[0], marlin)) return nullptr;
    const bool shard = kind == Sm70PackKind::HcDown || kind == Sm70PackKind::HcUp || kind == Sm70PackKind::HcInject;
    const int count = (w.dims[0] * w.dims[1]) / (shard ? 2 : 1);
    if (count <= 0 || count % 2048) return nullptr;
    if (w.scales.size() > 128) return nullptr;
    const size_t bytes = count * sizeof(half);
    const Sm70WeightPackKey key{kind, device, {&w}, {rank, w.dims[0], w.dims[1], 8}};
    return static_cast<const half *>(GetSm70WeightPack(key, bytes, [&](void *dst, cudaStream_t st) {
        Sm75ProjectionScales table{};
        std::copy(w.scales.begin(), w.scales.end(), table.values);
        PackSm75Fp8FusionKernel<<<count / 2048, 256, 0, st>>>(
            fp8_fused::FloatWeight(w, nullptr), table, marlin, kind, rank, static_cast<half *>(dst));
        return cudaGetLastError() == cudaSuccess;
    }));
}

static const uint4 *GetOrPackSm70RouterOrShared(int device, bool isRouter, int inter, const Data &weight) {
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const size_t bytes = size_t(isRouter ? 256 : 2 * inter) * 2048 * sizeof(half);
    const Sm70WeightPackKey key{isRouter ? Sm70PackKind::Router : Sm70PackKind::SharedGateUp,
                                device, {&weight}, {isRouter ? 0 : inter}};
    return static_cast<const uint4 *>(GetSm70WeightPack(key, bytes, [&](void *dst, cudaStream_t pst) {
        auto *buf = static_cast<uint4 *>(dst);
        if (isRouter) PackSm70Router64Kernel<<<64, 256, 0, pst>>>(orig, buf);
        else if (inter == 128) PackSm70Shared16Kernel<128><<<16, 256, 0, pst>>>(orig, buf);
        else if (inter == 256) PackSm70Shared16Kernel<256><<<32, 256, 0, pst>>>(orig, buf);
        else PackSm70Shared16Kernel<512><<<64, 256, 0, pst>>>(orig, buf);
        return cudaGetLastError() == cudaSuccess;
    }));
}

static const uint4 *GetOrPackSm70SharedDown(int device, int inter, const Data &weight) {
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const Sm70WeightPackKey key{Sm70PackKind::SharedDown, device, {&weight}, {inter}};
    return static_cast<const uint4 *>(GetSm70WeightPack(key, size_t(2048) * inter * sizeof(half), [&](void *dst, cudaStream_t pst) {
        auto *buf = static_cast<uint4 *>(dst);
        if (inter == 128) PackSm70SharedDown64Kernel<128><<<64, 128, 0, pst>>>(orig, buf);
        else if (inter == 256) PackSm70SharedDown64Kernel<256><<<64, 128, 0, pst>>>(orig, buf);
        else PackSm70SharedDown64Kernel<512><<<64, 128, 0, pst>>>(orig, buf);
        return cudaGetLastError() == cudaSuccess;
    }));
}

} // namespace

// Eight rows per tile in grid.y. The INT8 metadata workspace has an int dimension.
static bool FitsMoeTiles(int rows) {
    constexpr size_t bytesPerTile = sizeof(Sm70MoeRouteMeta) + sizeof(int);
    return rows > 0 && rows <= 8 * 65535 && size_t((rows + 7) / 8) <= INT_MAX / bytesPerTile;
}

static bool IsLocalHalfMatrix(const Data &w, int rows, int cols, int device) {
    return w.dataDevice == CUDA && w.dataType == FLOAT16 && w.cudaData && !w.multiDeviceData &&
           w.dims.size() == 2 && w.dims[0] == rows && w.dims[1] == cols &&
           w.dataDeviceIds.size() == 1 && w.dataDeviceIds.front() == device &&
           (reinterpret_cast<uintptr_t>(w.cudaData) & 15) == 0;
}

static bool GetLocalHalfSlots(Data **weights, int count, int device,
                              HalfExpertTable *gate = nullptr, HalfExpertTable *down = nullptr) {
    if (count != 2 * (256 + 1) || weights[0] || weights[1] ||
        Sm70StrictReduction() || !CanRunVerifyCohort(device)) return false;
    for (int i = 0; i < 256; ++i) {
        const Data *gu = weights[2 + 2 * i], *d = weights[3 + 2 * i];
        if (!gu || !d || gu->IsRepacked || d->IsRepacked ||
            !IsLocalHalfMatrix(*gu, 1024, 2048, device) || !IsLocalHalfMatrix(*d, 2048, 512, device))
            return false;
        if (gate) gate->ptrs[i] = static_cast<const uint8_t *>(gu->cudaData);
        if (down) down->ptrs[i] = static_cast<const uint8_t *>(d->cudaData);
    }
    return true;
}

static bool GetLocalFp8Slots(Data **weights, int count, int device, CudaIndexedMoeSlots &slots) {
    // One reserved pair followed by 256 routed gate/up and down pairs.
    if (count != 2 * (256 + 1) || weights[0] || !weights[2] || weights[2]->dataType != FP8_E4M3 ||
        weights[2]->dims.size() != 2 || weights[2]->dims[0] != 2 * 512 || weights[2]->dims[1] != 2048 ||
        !CanRunVerifyCohort(device) || !fp8_fused::Fp8FusedImageSupports(120)) {
        return false;
    }
    return GetCudaVectorizedFp8MoeSlots(weights, count, slots) &&
           slots.gateBlockM == 128 && slots.gateBlockK == 128 &&
           slots.downBlockM == 128 && slots.downBlockK == 128;
}

static bool CanUseHalfMoeInput(std::vector<Data *> *localWeights, int rows, bool verifying, int device) {
    const int arch = FastllmCudaRuntimeArch();
    if (arch != 120) return rows > 0 && rows <= 8 && DecodeFusion::Current().hasLocalKernels();
    if (!localWeights || localWeights->size() <= 2 || !(*localWeights)[2] ||
        (rows > 8 && !verifying) || !FitsMoeTiles(rows)) return false;
    if ((*localWeights)[2]->dataType == NVFP4_BLOCK_16_S884_E4M3) return true;
    if ((*localWeights)[2]->dataType == FLOAT16)
        return GetLocalHalfSlots(localWeights->data(), int(localWeights->size()), device);
    CudaIndexedMoeSlots slots{};
    return GetLocalFp8Slots(localWeights->data(), int(localWeights->size()), device, slots);
}

DataType SelectMoeInput(std::vector<Data *> *localWeights, DataType sharedGateUp, DataType activation, int hidden,
                        int rows, bool verifying, int device) {
    // FP8 shared experts consume FP32 for the router and convert only the routed activations.
    if (sharedGateUp == FP8_E4M3 && FastllmCudaRuntimeArch() == 120) return FLOAT32;
    if (activation == FLOAT16 && hidden == 2048 && CanUseHalfMoeInput(localWeights, rows, verifying, device))
        return FLOAT16;
    return FLOAT32;
}

// Native MTP uses FP32 activations with FP16 projections and BF16 routed
// experts. Match the separate GEMVs, including their compensated sum order.
namespace mtp {

template<class T>
__device__ __forceinline__ float Dot4(const float *a, const T *b, float sum = 0.f) {
    const float4 x = *reinterpret_cast<const float4 *>(a);
    const uint2 bits = *reinterpret_cast<const uint2 *>(b);
    if constexpr (std::is_same_v<T, half>) {
        const auto *h = reinterpret_cast<const half2 *>(&bits);
        const float2 y = __half22float2(h[0]), z = __half22float2(h[1]);
        sum = fmaf(x.x, y.x, sum);
        sum = fmaf(x.y, y.y, sum);
        sum = fmaf(x.z, z.x, sum);
        return fmaf(x.w, z.y, sum);
    } else {
        sum = fmaf(x.x, __uint_as_float(bits.x << 16), sum);
        sum = fmaf(x.y, __uint_as_float(bits.x & 0xffff0000u), sum);
        sum = fmaf(x.z, __uint_as_float(bits.y << 16), sum);
        return fmaf(x.w, __uint_as_float(bits.y & 0xffff0000u), sum);
    }
}

template<int Width, int Lanes>
__device__ __forceinline__ float HalfDot(const float *x, const half *w) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Width; i += Lanes * 8) {
        const int k = i + (threadIdx.x % Lanes) * 8;
        sum = Dot4(x + k, w + k, sum);
        sum = Dot4(x + k + 4, w + k + 4, sum);
    }
#pragma unroll
    for (int s = Lanes / 2; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s, Lanes);
    return sum;
}

__device__ __forceinline__ void Add(float &sum, float &error, float value) {
    const float other = value - error;
    const float next = sum + other;
    error = (next - sum) - other;
    sum = next;
}

template<int N>
__device__ __forceinline__ void Reduce(float (&sum)[N], float (&scratch)[N][256]) {
    const int t = threadIdx.x;
    float error[N] = {};
#pragma unroll
    for (int s = 128; s >= 32; s >>= 1) {
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (t >= s && t < 2 * s) scratch[j][t] = sum[j];
        __syncthreads();
        if (t < s) {
#pragma unroll
            for (int j = 0; j < N; ++j) Add(sum[j], error[j], scratch[j][t + s]);
        }
    }
    if (t < 32) {
#pragma unroll
        for (int s = 16; s; s >>= 1) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                Add(sum[j], error[j], __shfl_down_sync(0xffffffffu, sum[j], s));
        }
    }
}

// Two 2048-wide expert logits per CTA. Preserve the four 512-wide
// partials of the FP32 router, then select top-8 in the last CTA.
__global__ void RouterKernel(const float *x, const half *w, float *logits, int *counter,
                             int *ids, float *scores, float scale) {
    __shared__ float partials[8];
    __shared__ Sm70Top8Scratch scratch;
    __shared__ int last;
    const int t = threadIdx.x, warp = t >> 5, col = blockIdx.x * 2 + (t >> 7);
    const int offset = (warp & 3) * 512;
    const float v = HalfDot<512, 32>(x + offset, w + col * 2048 + offset);
    if (!(t & 31)) partials[warp] = v;
    __syncthreads();
    if (!t) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sum += partials[4 * j + k];
            __stcg(logits + blockIdx.x * 2 + j, sum);
        }
        __threadfence();
        last = atomicInc(reinterpret_cast<unsigned *>(counter), 127u) == 127u;
        scratch.sCandCnt = 0;
    }
    __syncthreads();
    if (!last) return;
    float value;
    int id;
    SelectSm70Top8(PackRouterValU32Sm70(__ldcg(logits + t)), scratch, value, id);
    if (t < 8) {
        const float peak = __shfl_sync(0xff, value, 0);
        const float prob = expf(value - peak);
        float sum = prob;
        sum += __shfl_xor_sync(0xff, sum, 1);
        sum += __shfl_xor_sync(0xff, sum, 2);
        sum += __shfl_xor_sync(0xff, sum, 4);
        ids[t] = id;
        scores[t] = prob / sum * scale;
    }
}

// By-value tables are captured with each graph node. No device registry or
// extra copy of the weights is required.
struct Experts {
    const __nv_bfloat16 *ptr[256];
};

template<class T>
__device__ __forceinline__ float Partial(const float *x, const T *w) {
    const int k = threadIdx.x * 4;
    return Dot4(x + k, w + k) + Dot4(x + k + 1024, w + k + 1024);
}

__global__ void GateUpKernel(const float *x, Experts table, const int *ids,
                             const half *shared, const half *gate, float *act) {
    __shared__ float scratch[2][256];
    const int route = blockIdx.x / 128, col = blockIdx.x % 128;
    float sum[2];
    if (route < 8) {
        const auto *w = table.ptr[ids[route]] + col * 2048;
        sum[0] = Partial(x, w);
        sum[1] = Partial(x, w + 128 * 2048);
    } else {
        sum[0] = Partial(x, route == 8 ? shared + col * 2048 : gate);
        sum[1] = route == 8 ? Partial(x, shared + (col + 128) * 2048) : 0.f;
    }
    Reduce(sum, scratch);
    if (threadIdx.x == 0) {
        if (route == 9) act[blockIdx.x] = 1.0 / (1.0 + expf(-sum[0]));
        else act[blockIdx.x] = (sum[0] / (1.f + expf(-sum[0]))) * sum[1];
    }
}

__global__ void DownKernel(const float *act, Experts table, const int *ids, const float *scores,
                           const half *shared, float *output) {
    __shared__ float parts[9];
    const int t = threadIdx.x, route = t >> 5, lane = t & 31, col = blockIdx.x;
    const auto *w = table.ptr[ids[route]] + col * 128;
    float sum = Dot4(act + route * 128 + lane * 4, w + lane * 4), error = 0.f;
#pragma unroll
    for (int s = 16; s; s >>= 1) Add(sum, error, __shfl_down_sync(0xffffffffu, sum, s));
    if (!lane) parts[route] = sum;
    if (!route) {
        const float z = HalfDot<128, 8>(act + 8 * 128, shared + col * 128);
        if (!lane) parts[8] = __fmul_rn(z, act[9 * 128]);
    }
    __syncthreads();
    if (!t) {
        float result = parts[0] * scores[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) result = fmaf(parts[i], scores[i], result);
        output[col] = result + parts[8];
    }
}

bool RunExperts(const Data &input, const Data &router, const Data &sharedUp, const Data &sharedDown,
                const Data &gate, Data **weights, float scale, Data &index, Data &score, Data &output,
                Data &activation, Data &meta) {
    Experts up{}, down{};
    const int device = input.dataDeviceIds.front();
    for (int e = 0; e < 256; ++e) {
        auto get = [&](int off, int rows, int cols) -> const __nv_bfloat16 * {
            const Data *w = weights[2 + e * 2 + off];
            if (!w || w->dataType != BFLOAT16 || w->dataDevice != CUDA || !w->cudaData ||
                w->multiDeviceData || w->isDiskWeight || w->lockInCPU || w->dims.size() != 2 ||
                w->dims[0] != rows || w->dims[1] != cols || (uintptr_t(w->cudaData) & 7) ||
                (!w->dataDeviceIds.empty() && w->dataDeviceIds != input.dataDeviceIds)) return nullptr;
            return static_cast<const __nv_bfloat16 *>(w->cudaData);
        };
        up.ptr[e] = get(0, 256, 2048);
        down.ptr[e] = get(1, 2048, 128);
        if (!up.ptr[e] || !down.ptr[e]) return false;
    }
    if (!PrepareOutput(index, INT32, {1, 8}, device) || !PrepareOutput(score, FLOAT32, {1, 8}, device) ||
        !PrepareOutput(output, FLOAT32, {1, 2048}, device) ||
        !PrepareOutput(activation, FLOAT32, {9 * 128 + 1}, device) ||
        !PrepareOutput(meta, FLOAT32, {257}, device)) return false;
    auto *logits = static_cast<float *>(meta.cudaData);
    int *counter = FastllmCudaSplitKGraphCounters::Scope::Take(1);
    if (!counter) {
        counter = reinterpret_cast<int *>(logits + 256);
        if (cudaMemsetAsync(counter, 0, sizeof(int), cudaStreamPerThread) != cudaSuccess) return false;
    }
    auto *ids = static_cast<int *>(index.cudaData);
    auto *scores = static_cast<float *>(score.cudaData);
    auto *act = static_cast<float *>(activation.cudaData);
    const auto *x = static_cast<const float *>(input.cudaData);
    RouterKernel<<<128, 256, 0, cudaStreamPerThread>>>(x, static_cast<const half *>(router.cudaData),
        logits, counter, ids, scores, scale);
    GateUpKernel<<<9 * 128 + 1, 256, 0, cudaStreamPerThread>>>(x, up, ids,
        static_cast<const half *>(sharedUp.cudaData), static_cast<const half *>(gate.cudaData), act);
    DownKernel<<<2048, 256, 0, cudaStreamPerThread>>>(act, down, ids, scores,
        static_cast<const half *>(sharedDown.cudaData), static_cast<float *>(output.cudaData));
    return cudaGetLastError() == cudaSuccess;
}


// Read the token embedding and normalize both operands concurrently. Keep
// the same 512/1024-lane trees as the two FP32 RMSNorm launches.
__global__ void InputNormKernel(const float *token, const uint16_t *table, int vocab,
                                const float4 *hidden, const float4 *embedNorm, const float4 *hiddenNorm,
                                float4 *out, float eps) {
    __shared__ float warps[32];
    __shared__ float scale;
    const int t = threadIdx.x;
    const bool embed = blockIdx.x == 0;
    float4 a, b;
    if (embed) {
        const int id = int(*token + 1e-5f);
        const auto *row = reinterpret_cast<const uint2 *>(table) + size_t(unsigned(id) < unsigned(vocab) ? id : 0) * 512;
        const uint2 v = row[t & 511];
        a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                        __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    } else {
        a = hidden[t];
        b = hidden[t + 1024];
    }
    // Keep the generic RMSNorm's y*y rounding point in both float4 chunks.
    auto square = [](float4 v) {
        float s = fmaf(v.x, v.x, __fmul_rn(v.y, v.y));
        return fmaf(v.w, v.w, fmaf(v.z, v.z, s));
    };
    float sum = square(a);
    if (!embed) sum += square(b);
    if (embed && t >= 512) sum = 0.f;
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
    if (!(t & 31)) warps[t >> 5] = sum;
    __syncthreads();
    if (t < 32) {
        sum = warps[t];
#pragma unroll
        for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
        if (!t) scale = rsqrtf(sum / (embed ? 2048.f : 8192.f) + eps);
    }
    __syncthreads();
    auto norm = [&](float4 x, float4 w) {
        return make_float4(x.x * scale * w.x, x.y * scale * w.y, x.z * scale * w.z, x.w * scale * w.w);
    };
    if (embed) {
        if (t < 512) out[t] = norm(a, embedNorm[t]);
    } else {
        out[512 + t] = norm(a, hiddenNorm[t]);
        out[512 + 1024 + t] = norm(b, hiddenNorm[t + 1024]);
    }
}

__global__ void InputProjectKernel(const float *x, const half *embedW, const half *hiddenW, float *output) {
    __shared__ float scratch[4][256], embedding;
    const int col = blockIdx.x, t = threadIdx.x;
    float sum[4] = {};
    if (t >= 256) {
        const float e = HalfDot<2048, 32>(x, embedW + col * 2048);
        if (t == 256) embedding = e;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sum[i] = Partial(x + (i + 1) * 2048, hiddenW + col * 2048);
    }
    Reduce(sum, scratch);
    if (t == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) output[i * 2048 + col] = sum[i] + embedding;
    }
}

} // namespace mtp

bool CanSampleMtpShards(const std::vector<int> &devices, int rank) {
    FastllmVoltaTaggedPeerTransport peer{};
    return DecodeFusion::Current().peerMtpSampling(int(devices.size())) && unsigned(rank) < devices.size() &&
           FastllmGetVoltaTaggedPeerTransport(devices[rank], peer) && peer.rank == rank &&
           peer.worldSize == 4 && std::equal(devices.begin(), devices.end(), peer.devices);
}

bool TryFusedMtpInput(const Data &token, const Data &table, const Data &hidden,
                      const Data &embedNorm, const Data &hiddenNorm, const Data &embedW,
                      const Data &hiddenW, float eps, Data &workspace, Data &output) {
    const int device = FastllmCudaGetDevice();
    auto valid = [&](const Data &v, DataType dtype) {
        return v.dataDevice == CUDA && v.cudaData && !v.multiDeviceData && v.dataType == dtype &&
               v.dataDeviceIds == std::vector<int>{device} && !(uintptr_t(v.cudaData) & 15);
    };
    if (FastllmCudaRuntimeArch() != 70 || !valid(token, FLOAT32) || token.Count(0) != 1 ||
        !valid(table, BFLOAT16) || table.dims.size() != 2 || table.dims[1] != 2048 || table.dims[0] <= 0 ||
        !valid(hidden, FLOAT32) || hidden.dims != std::vector<int>{1, 1, 8192} ||
        !valid(embedNorm, FLOAT32) || embedNorm.Count(0) != 2048 ||
        !valid(hiddenNorm, FLOAT32) || hiddenNorm.Count(0) != 8192 ||
        !valid(embedW, FLOAT16) || embedW.dims != std::vector<int>{2048, 2048} ||
        !valid(hiddenW, FLOAT16) || hiddenW.dims != embedW.dims ||
        !PrepareOutput(workspace, FLOAT32, {5, 2048}, device) ||
        !PrepareOutput(output, FLOAT32, hidden.dims, device)) return false;
    mtp::InputNormKernel<<<2, 1024, 0, cudaStreamPerThread>>>(static_cast<const float *>(token.cudaData),
        static_cast<const uint16_t *>(table.cudaData), table.dims[0], static_cast<const float4 *>(hidden.cudaData),
        static_cast<const float4 *>(embedNorm.cudaData), static_cast<const float4 *>(hiddenNorm.cudaData),
        static_cast<float4 *>(workspace.cudaData), eps);
    mtp::InputProjectKernel<<<2048, 288, 0, cudaStreamPerThread>>>(static_cast<const float *>(workspace.cudaData),
        static_cast<const half *>(embedW.cudaData), static_cast<const half *>(hiddenW.cudaData),
        static_cast<float *>(output.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool TryFusedDecodeMoe(
        const Data &input,
        const Data &routerWeight,
        const Data &sharedGateUpWeight,
        const Data &sharedDownWeight,
        const Data &sharedGateWeight,
        Data **expertWeights,
        int expertWeightCount,
        int topK,
        bool normalize,
        float routeScale,
        Data &indexOut,
        Data &scoreOut,
        Data &output,
        Data &activationWorkspace,
        Data &metaWorkspace,
        bool fp16Output) {
    const bool wantDirectPush = gSm70W2ArmDirectPush;
    gSm70W2ArmDirectPush = false;
    gSm70W2Prepushed = false;
    gSm70W2PrepushedRows = 0;
    const int arch = FastllmCudaRuntimeArch();
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (arch == 120 && !wantDirectPush && normalize && topK == 8 && expertWeightCount == 514 &&
        expertWeights && expertWeights[2] && expertWeights[2]->dataType == DATA_GGUF_FORMAT) {
        return TryGgufRoutedMoe(input, routerWeight, sharedGateUpWeight, sharedDownWeight, sharedGateWeight,
                                expertWeights, expertWeightCount, routeScale, indexOut, scoreOut,
                                output, activationWorkspace, metaWorkspace);
    }
    if (!normalize || topK != 8 || !expertWeights || expertWeightCount < 4 ||
        expertWeights[0] != nullptr || !expertWeights[2] || !expertWeights[3] ||
        (expertWeights[2]->dataType != NVFP4_BLOCK_16_S884 &&
         expertWeights[2]->dataType != NVFP4_BLOCK_16_S884_E4M3 &&
         expertWeights[2]->dataType != FP8_E4M3 &&
         expertWeights[2]->dataType != FP8_E4M3_MARLIN &&
         expertWeights[2]->dataType != FLOAT16 && expertWeights[2]->dataType != BFLOAT16) ||
        expertWeights[3]->dims.size() != 2) {
        return false;
    }
    const bool fp8 = expertWeights[2]->dataType == FP8_E4M3;
    const bool isE4M3 = fp8 || expertWeights[2]->dataType == NVFP4_BLOCK_16_S884_E4M3;
    const bool blockFp8 = expertWeights[2]->dataType == FP8_E4M3_MARLIN;
    const bool dense = expertWeights[2]->dataType == FLOAT16;
    const bool grouped = dense || isE4M3;
    const int experts = expertWeightCount / 2 - 1;
    if (experts != 256) return false;
    const bool bf16Draft = expertWeights[2]->dataType == BFLOAT16;
    if (bf16Draft) {
        FastllmVoltaTaggedPeerTransport peer{};
        if (arch != 70 || fp16Output || expertWeightCount != 2 * (experts + 1) ||
            !FastllmGetVoltaTaggedPeerTransport(FastllmCudaGetDevice(), peer) || peer.worldSize != 4)
            return false;
    }
    const bool inputIsHalf = (input.dataType == FLOAT16);
    if (input.dataDevice != CUDA || (input.dataType != FLOAT32 && !inputIsHalf) || input.dims.size() != 2 ||
        !input.cudaData || input.dataDeviceIds.size() != 1 ||
        input.dataDeviceIds.front() != FastllmCudaGetDevice()) {
        return false;
    }
    const int rows = input.dims[0];
    const int hidden = input.dims[1];
    const int inter = expertWeights[3]->dims[1];
    const bool fastInterOk = (hidden == 2048 && (inter == 128 || ((grouped || blockFp8) && (inter == 256 || inter == 512))));
    if ((dense || fp8) && (arch != 120 || !inputIsHalf || wantDirectPush ||
                hidden != 2048 || inter != 512)) return false;
    if (!FitsMoeTiles(rows)) return false;
    const int tiles = (rows + 7) / 8;
    const bool sm120SharedFp8 = arch == 120 && sharedGateUpWeight.dataType == FP8_E4M3;
    if (sm120SharedFp8 && (rows > DecodeFusion::fp8SharedRows || inputIsHalf || wantDirectPush ||
                      hidden != 2048 || inter != 512 ||
                      expertWeights[2]->dataType != NVFP4_BLOCK_16_S884_E4M3 ||
                      !fp8_fused::Fp8FusedImageSupports(120))) return false;
    if (tiles > 1 && (wantDirectPush || (!inputIsHalf && !sm120SharedFp8) || !fastInterOk || !grouped ||
                      arch != 120)) return false;
    if (hidden < 256 || (hidden % 256) != 0 ||
        inter < 32 || (inter % 32) != 0 ||
        (inputIsHalf && !fastInterOk)) {
        return false;
    }
    const int device = input.dataDeviceIds.front();
    const bool sm75Experts = (isE4M3 || blockFp8) && fastInterOk && inter == 256 && fp16Output &&
        arch == 75;
    const bool sm75SharedFp8 = sm75Experts && !inputIsHalf &&
        sharedGateUpWeight.dataType == FP8_E4M3 && sharedDownWeight.dataType == FP8_E4M3;
    const bool halfShared = sm75Experts && inputIsHalf &&
        sharedGateUpWeight.dataType == FLOAT16 && sharedDownWeight.dataType == FLOAT16;
    CudaIndexedMoeSlots slots{};
    if (blockFp8 && ((!sm75SharedFp8 && !halfShared) || expertWeightCount != 514 ||
        expertWeights[3]->dataType != FP8_E4M3_MARLIN || expertWeights[3]->dims[0] != hidden ||
        expertWeights[2]->dims != std::vector<int>({2 * inter, hidden}) ||
        expertWeights[2]->dataDeviceIds != input.dataDeviceIds || expertWeights[3]->dataDeviceIds != input.dataDeviceIds ||
        !GetCudaBlockFp8MarlinSlots(expertWeights, expertWeightCount, slots))) return false;
    if ((reinterpret_cast<uintptr_t>(input.cudaData) & 15) != 0 ||
        !IsLocalHalfMatrix(routerWeight, 256, hidden, device)) return false;
    SharedUpScales sm120Up{};
    SharedDownScales sm120Down{};
    if (sm120SharedFp8) {
        sm120Up.halfGate = IsLocalHalfMatrix(sharedGateWeight, 1, hidden, device);
        if (!ReadBlockScales(sharedGateUpWeight, 1024, 2048, device, sm120Up.gateUp) ||
            !ReadBlockScales(sharedDownWeight, 2048, 512, device, sm120Down.down) ||
            (!sm120Up.halfGate && !ReadBlockScales(sharedGateWeight, 1, 2048, device, sm120Up.gate))) return false;
    } else if (sm75SharedFp8) {
        auto validShared = [&](const Data &w, int out, int in) {
            return (w.dataType == FP8_E4M3 || w.dataType == FLOAT16) && w.dataDevice == CUDA &&
                   w.cudaData && !w.multiDeviceData && w.dims == std::vector<int>{out, in} &&
                   w.dataDeviceIds == input.dataDeviceIds && !(uintptr_t(w.cudaData) & 15);
        };
        if (!validShared(sharedGateUpWeight, 2 * inter, hidden) ||
            !validShared(sharedDownWeight, hidden, inter) ||
            !validShared(sharedGateWeight, 1, hidden)) return false;
    } else if (!IsLocalHalfMatrix(sharedGateUpWeight, 2 * inter, hidden, device) ||
               !IsLocalHalfMatrix(sharedDownWeight, hidden, inter, device) ||
               !IsLocalHalfMatrix(sharedGateWeight, 1, hidden, device)) {
        return false;
    }
    if (bf16Draft) {
        return !inputIsHalf && rows == 1 && hidden == 2048 && inter == 128 && !expertWeights[1] &&
            mtp::RunExperts(input, routerWeight, sharedGateUpWeight, sharedDownWeight, sharedGateWeight,
                expertWeights, routeScale, indexOut, scoreOut, output, activationWorkspace, metaWorkspace);
    }
    const auto *sharedW = static_cast<const half *>(sharedGateUpWeight.cudaData);
    const auto *gateW = static_cast<const half *>(sharedGateWeight.cudaData);
    const uint4 *fp8Down = nullptr, *fp8Router = nullptr;
    fp8_fused::FloatProjectionWeight sharedUp{}, sharedDown{};
    bool upMarlin = false, downMarlin = false;
    if (blockFp8 && sm75SharedFp8) {
        const int dev = input.dataDeviceIds.front();
        auto project = [&](const Data &w, bool &marlin, fp8_fused::FloatProjectionWeight &dst) {
            if (!fp8_fused::ValidBlock128Fp8Weight(w, dev, w.dims[1], w.dims[0], marlin)) return false;
            auto *sc = FastllmCudaBlockFp8Scales(const_cast<Data &>(w));
            if (!sc) return false;
            dst = fp8_fused::FloatWeight(w, sc);
            return true;
        };
        if (!project(sharedGateUpWeight, upMarlin, sharedUp) || !project(sharedDownWeight, downMarlin, sharedDown))
            return false;
        fp8Router = GetOrPackSm70RouterOrShared(dev, true, inter, routerWeight);
        if (sharedGateWeight.dataType == FP8_E4M3)
            gateW = PackSm75Fp8Projection(sharedGateWeight, dev, Sm70PackKind::SharedRow);
        if (!fp8Router || !gateW) return false;
    } else if (sm75SharedFp8) {
        const int dev = input.dataDeviceIds.front();
        sharedW = PackSm75Fp8Projection(sharedGateUpWeight, dev, Sm70PackKind::SharedGateUp);
        if (sharedGateWeight.dataType == FP8_E4M3)
            gateW = PackSm75Fp8Projection(sharedGateWeight, dev, Sm70PackKind::SharedRow);
        fp8Down = reinterpret_cast<const uint4 *>(
            PackSm75Fp8Projection(sharedDownWeight, dev, Sm70PackKind::SharedDown));
        fp8Router = GetOrPackSm70RouterOrShared(dev, true, inter, routerWeight);
        if (!sharedW || !gateW || !fp8Down || !fp8Router) return false;
    }
    uint8_t **gateWeights = nullptr;
    uint8_t **downWeights = nullptr;
    HalfExpertTable gateHalf, downHalf;
    if (dense) {
        if (!GetLocalHalfSlots(expertWeights, expertWeightCount, device, &gateHalf, &downHalf))
            return false;
    } else if (fp8) {
        if (!GetLocalFp8Slots(expertWeights, expertWeightCount, device, slots))
            return false;
        gateWeights = slots.gate;
        downWeights = slots.down;
    } else if (!blockFp8 && !FastllmCudaGetSm70Nvfp4ExpertTables(expertWeights, expertWeightCount, hidden, inter, gateWeights, downWeights)) {
        return false;
    }

    const auto stream = cudaStreamPerThread;
    if (!PrepareOutput(indexOut, INT32, {rows, topK}, device) ||
        !PrepareOutput(scoreOut, FLOAT32, {rows, topK}, device) ||
        !PrepareOutput(output, fp16Output ? FLOAT16 : FLOAT32, {rows, hidden}, device) ||
        !PrepareOutput(activationWorkspace, FLOAT16, {rows * topK + (blockFp8 && sm75SharedFp8 ?
            2 * rows + int(16 * sizeof(fp8_fused::FloatTile) / (256 * sizeof(half))) : rows), inter}, device)) {
        return false;
    }

    int *reservedCounter = FastllmCudaSplitKGraphCounters::Scope::Take(tiles);
    const size_t dataBytes = sizeof(Sm70MoeRouteMeta) * tiles;
    const size_t metaBytes = dataBytes + (reservedCounter ? 0 : tiles * sizeof(int));
    if (!PrepareOutput(metaWorkspace, INT8, {int(metaBytes)}, device)) {
        return false;
    }
    auto *meta = reinterpret_cast<Sm70MoeRouteMeta *>(metaWorkspace.cudaData);
    int *counter = reservedCounter;
    if (!counter) {
        counter = reinterpret_cast<int *>(static_cast<uint8_t *>(metaWorkspace.cudaData) + dataBytes);
        if (cudaMemsetAsync(counter, 0, tiles * sizeof(int), stream) != cudaSuccess) return false;
    }

    auto *routedAct = static_cast<half *>(activationWorkspace.cudaData);
    auto *sharedAct = routedAct + size_t(rows * topK) * inter;
    auto *sharedTiles = blockFp8 && sm75SharedFp8 ? reinterpret_cast<fp8_fused::FloatTile *>(sharedAct + 2 * rows * inter) : nullptr;
    Sm70W2Scratch *w2Ws = tiles > 1 ? VerifyTiles<Sm70W2Scratch>(device, tiles) :
                                 fastInterOk ? GetSm70W2Scratch(device) : nullptr;
    const bool fuseSharedInRouter = (fastInterOk && w2Ws != nullptr);
    if ((inputIsHalf || grouped || blockFp8) && !fuseSharedInRouter) return false;

    // Kernel 1: (64 + inter/8)-CTA Router + Top8 + Parallel SharedExpert W13+SwiGLU + SharedGate + Grouping!
    if (sm120SharedFp8) {
        if (!LaunchVerifyKernel(Qwen4Fp8RouteShared, dim3(64 + inter/8, tiles), dim3(256), stream,
            static_cast<const float *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData),
            sharedGateWeight.cudaData, static_cast<const uint8_t *>(sharedGateUpWeight.cudaData), sm120Up,
            static_cast<int *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
            sharedAct, meta, counter, rows, routeScale)) return false;
    } else if (inputIsHalf) {
        const uint4 *packedRouterW = GetOrPackSm70RouterOrShared(
            device, true, inter, routerWeight);
        const uint4 *packedSharedW = GetOrPackSm70RouterOrShared(
            device, false, inter, sharedGateUpWeight);
        if (tiles > 1 && !(packedRouterW && packedSharedW)) return false;
        const dim3 rtrGrid(64 + inter / 8, tiles);
        if (packedRouterW && packedSharedW) {
            if (inter == 128) {
                Qwen4Sm70RouterPacked80HalfKernel<128><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), packedRouterW,
                    static_cast<const half *>(sharedGateWeight.cudaData), packedSharedW,
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            } else if (inter == 256) {
                Qwen4Sm70RouterPacked80HalfKernel<256><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), packedRouterW,
                    static_cast<const half *>(sharedGateWeight.cudaData), packedSharedW,
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            } else {
                Qwen4Sm70RouterPacked80HalfKernel<512><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), packedRouterW,
                    static_cast<const half *>(sharedGateWeight.cudaData), packedSharedW,
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            }
        } else {
            if (inter == 128) {
                Qwen4Sm70Router2048HalfKernel<128><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData),
                    static_cast<const half *>(sharedGateWeight.cudaData), static_cast<const half *>(sharedGateUpWeight.cudaData),
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            } else if (inter == 256) {
                Qwen4Sm70Router2048HalfKernel<256><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData),
                    static_cast<const half *>(sharedGateWeight.cudaData), static_cast<const half *>(sharedGateUpWeight.cudaData),
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            } else {
                Qwen4Sm70Router2048HalfKernel<512><<<rtrGrid, 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData),
                    static_cast<const half *>(sharedGateWeight.cudaData), static_cast<const half *>(sharedGateUpWeight.cudaData),
                    static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
                    sharedAct, meta, counter, rows, routeScale);
            }
        }
    } else if (blockFp8) {
        Qwen4Sm70RouterPacked80HalfKernel<256, float, false, true><<<80, 256, 0, stream>>>(
            static_cast<const float *>(input.cudaData), fp8Router, gateW, nullptr,
            static_cast<int32_t *>(indexOut.cudaData), static_cast<float *>(scoreOut.cudaData),
            reinterpret_cast<half *>(sharedTiles), meta, counter, rows, routeScale, upMarlin);
    } else if (sm75SharedFp8) {
        auto launch = [&](auto fullTile) {
            Qwen4Sm70RouterPacked80HalfKernel<256, float, decltype(fullTile)::value><<<96, 256, 0, stream>>>(
                static_cast<const float *>(input.cudaData), fp8Router, gateW,
                reinterpret_cast<const uint4 *>(sharedW), static_cast<int32_t *>(indexOut.cudaData),
                static_cast<float *>(scoreOut.cudaData), sharedAct, meta, counter, rows, routeScale);
        };
        if (rows == 8) launch(std::true_type{});
        else launch(std::false_type{});
    } else {
        Qwen4Sm70RouterTop8GroupSharedGateKernel<<<fuseSharedInRouter ? (64 + inter / 8) : 65, 256, 0, stream>>>(
            static_cast<const float *>(input.cudaData),
            static_cast<const half *>(routerWeight.cudaData),
            gateW, fuseSharedInRouter ? sharedW : nullptr,
            static_cast<int32_t *>(indexOut.cudaData),
            static_cast<float *>(scoreOut.cudaData),
            fuseSharedInRouter ? sharedAct : nullptr,
            meta, counter, rows, hidden, inter, routeScale);
    }

    if (blockFp8) {
        Sm70HyperMixPeerBuffers peers{};
        const bool push = wantDirectPush && (reinterpret_cast<uintptr_t>(output.cudaData) & 15) == 0 &&
                          GetSm70HyperMixPeerBuffers(device, peers) && peers.worldSize == 2;
        auto run = [&](auto sharedTag) {
            constexpr bool SharedFp8 = decltype(sharedTag)::value;
            Sm75Fp8ExpertGateUp<SharedFp8><<<dim3(8, rows * topK + (SharedFp8 ? 2 : 0)), 256, 0, stream>>>(
                slots.gate, slots.gateScales, meta, routedAct, input.cudaData,
                sharedTiles, sharedUp, upMarlin, reinterpret_cast<float *>(sharedAct), rows);
            const auto *rawDown = SharedFp8 ? nullptr : static_cast<const half *>(sharedDownWeight.cudaData);
            const auto *packedDown = SharedFp8 ? nullptr : GetOrPackSm70SharedDown(device, inter, sharedDownWeight);
            auto launch = [&](auto send, auto policy) {
                Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel<half, 256, decltype(send)::value, 2,
                                                       decltype(policy)::value, false, true, SharedFp8>
                    <<<dim3(64, 1, 5), 128, 0, stream>>>(
                        routedAct, sharedAct, slots.down, rawDown, packedDown, meta, w2Ws,
                        static_cast<half *>(output.cudaData), peers, rows, slots.downScales, sharedDown, downMarlin);
            };
            DispatchSm70Reduction([&](auto policy) {
                if (push) launch(std::true_type{}, policy);
                else launch(std::false_type{}, policy);
            });
        };
        if (sm75SharedFp8) run(std::true_type{});
        else run(std::false_type{});
        gSm70W2Prepushed = push;
        gSm70W2PrepushedRows = push ? rows : 0;
        return cudaGetLastError() == cudaSuccess;
    }

    // Kernel 2: Branchless Software-Pipelined NVFP4 W13+SwiGLU!
    if (fuseSharedInRouter) {
        const half *xHalfPtr = inputIsHalf ? static_cast<const half *>(input.cudaData) : &meta->inputHalf[0][0];
        const dim3 w13Grid(inter / 32, tiles, 64);
        if (sm120SharedFp8) {
            auto launch = [&](auto span) {
                Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512, 4, false, uint8_t **, decltype(span)::value, true>
                    <<<w13Grid, 256, 0, stream>>>(gateWeights, nullptr, nullptr, meta, routedAct);
            };
            if (tiles <= 4) launch(std::integral_constant<int, 4>{});
            else launch(std::integral_constant<int, 8>{});
        } else if (dense) {
            Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512, 4><<<w13Grid, 256, 0, stream>>>(
                gateHalf, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
        } else if (fp8) {
            Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512, 4, true><<<w13Grid, 256, 0, stream>>>(
                gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct, slots.gateScales);
        } else if (grouped) {
            if (inter == 128) {
                Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<128><<<w13Grid, 512, 0, stream>>>(
                    gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
            } else if (inter == 256) {
                Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<256><<<w13Grid, 512, 0, stream>>>(
                    gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
            } else {
                if (arch == 89 || arch == 120) {
                    Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512, 4><<<w13Grid, 256, 0, stream>>>(
                        gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
                } else {
                    Qwen4Sm70SkinnyW13RoutedOnlyE4M3Kernel<512><<<w13Grid, 512, 0, stream>>>(
                        gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
                }
            }
        } else {
            const bool gateSafe = IsSm70TableSafeScale14(
                gateWeights, experts, size_t(256) * 2048 / 8, (2048 / 16) * 256, w2Ws, stream);
            if (gateSafe) {
                Qwen4Sm70SkinnyW13RoutedOnlyKernel<true><<<w13Grid, 256, 0, stream>>>(
                    gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
            } else {
                Qwen4Sm70SkinnyW13RoutedOnlyKernel<false><<<w13Grid, 256, 0, stream>>>(
                    gateWeights, xHalfPtr, w2Ws->zeroRow2048, meta, routedAct);
            }
        }
    } else {
        const dim3 w13Grid(inter / 32, 1, 68);
        Qwen4Sm70SkinnyW13SwigluWithSharedKernel<<<w13Grid, 256, 0, stream>>>(
            static_cast<const float *>(input.cudaData),
            gateWeights,
            static_cast<const half *>(sharedGateUpWeight.cudaData),
            meta, routedAct, sharedAct, rows, hidden, inter);
    }

    // Grouped down with weighted reduction and gated shared expert output.
    if (w2Ws) {
        const dim3 w2Grid(64, 5, 1);
        if (grouped) {
            const half *sdOrig = static_cast<const half *>(sharedDownWeight.cudaData);
            const uint4 *sdPacked = (arch == 89 || arch == 120) ? nullptr : fp8Down ? fp8Down : GetOrPackSm70SharedDown(device, inter, sharedDownWeight);
            Sm70HyperMixPeerBuffers sentPeers{};
            auto launchW2E4M3 = [&](auto interTag, auto policy, auto fp8Tag, const auto &table) {
                // Adjacent request tiles read the same expert intervals while they are hot in L2.
                const bool spread = arch == 89 && !decltype(policy)::value && rows == 8 && inter == 512;
                const dim3 groupedGrid(64, tiles, (tiles > 1 || spread) ? 8 : 5);
                constexpr bool Fp8 = decltype(fp8Tag)::value;
                constexpr bool Ordered = decltype(policy)::value;
                constexpr int kI = decltype(interTag)::value;
                if (fp16Output) {
                    if (!dense && !Fp8 && wantDirectPush && (reinterpret_cast<uintptr_t>(output.cudaData) & 15) == 0 &&
                        GetSm70HyperMixPeerBuffers(device, sentPeers)) {
                        if (sentPeers.worldSize == 2) {
                            Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel<half, kI, true, 2, Ordered><<<groupedGrid, 128, 0, stream>>>(
                                routedAct, sharedAct, downWeights, sdOrig, sdPacked,
                                meta, w2Ws, static_cast<half *>(output.cudaData), sentPeers, rows);
                        } else {
                            Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel<half, kI, true, 4, Ordered><<<groupedGrid, 128, 0, stream>>>(
                                routedAct, sharedAct, downWeights, sdOrig, sdPacked,
                                meta, w2Ws, static_cast<half *>(output.cudaData), sentPeers, rows);
                        }
                        gSm70W2Prepushed = true;
                        gSm70W2PrepushedRows = rows;
                    } else {
                        Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel<half, kI, false, 4, Ordered, Fp8><<<groupedGrid, 128, 0, stream>>>(
                            routedAct, sharedAct, table, sdOrig, sdPacked,
                            meta, w2Ws, static_cast<half *>(output.cudaData), sentPeers, rows, slots.downScales);
                    }
                } else {
                    Qwen4Sm70SkinnyW2Reduce5SliceE4M3Kernel<float, kI, false, 4, Ordered, Fp8><<<groupedGrid, 128, 0, stream>>>(
                        routedAct, sharedAct, table, sdOrig, sdPacked,
                        meta, w2Ws, static_cast<float *>(output.cudaData), sentPeers, rows, slots.downScales);
                }
            };
            if (sm120SharedFp8) {
                // Each expert contributes at most one partial batch in
                // addition to the full octets of the rows*8 routes.
                const dim3 grid(32, 1, tiles + std::min(rows * 8, 256 + rows));
                auto launch = [&](auto *dst) {
                    Qwen4GroupedDownSharedFp8<<<grid, 128, 0, stream>>>(
                        routedAct, sharedAct, downWeights, static_cast<const uint8_t *>(sharedDownWeight.cudaData),
                        sm120Down, meta, w2Ws, dst, rows);
                };
                if (fp16Output) launch(static_cast<half *>(output.cudaData));
                else launch(static_cast<float *>(output.cudaData));
            } else if (dense) {
                launchW2E4M3(std::integral_constant<int, 512>{}, std::false_type{}, std::false_type{}, downHalf);
            } else if (fp8) {
                launchW2E4M3(std::integral_constant<int, 512>{}, std::false_type{}, std::true_type{}, downWeights);
            } else {
                DispatchSm70Reduction([&](auto policy) {
                    if (inter == 128) launchW2E4M3(std::integral_constant<int, 128>{}, policy, std::false_type{}, downWeights);
                    else if (inter == 256) launchW2E4M3(std::integral_constant<int, 256>{}, policy, std::false_type{}, downWeights);
                    else launchW2E4M3(std::integral_constant<int, 512>{}, policy, std::false_type{}, downWeights);
                });
            }
        } else {
            const bool downSafe = IsSm70TableSafeScale14(
                downWeights, experts, size_t(2048) * 128 / 8, (128 / 16) * 2048, w2Ws, stream);
            if (fp16Output) {
                if (downSafe) {
                    Qwen4Sm70SkinnyW2Reduce5SliceKernel<half, true><<<w2Grid, 256, 0, stream>>>(
                        routedAct, sharedAct, downWeights,
                        static_cast<const half *>(sharedDownWeight.cudaData),
                        meta, w2Ws, static_cast<half *>(output.cudaData), rows);
                } else {
                    Qwen4Sm70SkinnyW2Reduce5SliceKernel<half, false><<<w2Grid, 256, 0, stream>>>(
                        routedAct, sharedAct, downWeights,
                        static_cast<const half *>(sharedDownWeight.cudaData),
                        meta, w2Ws, static_cast<half *>(output.cudaData), rows);
                }
            } else {
                if (downSafe) {
                    Qwen4Sm70SkinnyW2Reduce5SliceKernel<float, true><<<w2Grid, 256, 0, stream>>>(
                        routedAct, sharedAct, downWeights,
                        static_cast<const half *>(sharedDownWeight.cudaData),
                        meta, w2Ws, static_cast<float *>(output.cudaData), rows);
                } else {
                    Qwen4Sm70SkinnyW2Reduce5SliceKernel<float, false><<<w2Grid, 256, 0, stream>>>(
                        routedAct, sharedAct, downWeights,
                        static_cast<const half *>(sharedDownWeight.cudaData),
                        meta, w2Ws, static_cast<float *>(output.cudaData), rows);
                }
            }
        }
    } else {
        const dim3 w2Grid(hidden / 32, 1, 1);
        if (fp16Output) {
            Qwen4Sm70SkinnyW2ReduceWithSharedKernel<half><<<w2Grid, 512, 0, stream>>>(
                routedAct, sharedAct, downWeights,
                static_cast<const half *>(sharedDownWeight.cudaData),
                meta, static_cast<half *>(output.cudaData), rows, hidden, inter);
        } else {
            Qwen4Sm70SkinnyW2ReduceWithSharedKernel<float><<<w2Grid, 512, 0, stream>>>(
                routedAct, sharedAct, downWeights,
                static_cast<const half *>(sharedDownWeight.cudaData),
                meta, static_cast<float *>(output.cudaData), rows, hidden, inter);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

void ArmExpertDownPush(bool enable) {
    gSm70W2ArmDirectPush = enable;
    if (!enable) {
        gSm70W2Prepushed = false;
        gSm70W2PrepushedRows = 0;
    }
}

bool ConsumeExpertDownPush() {
    const bool v = gSm70W2Prepushed;
    gSm70W2ArmDirectPush = false;
    gSm70W2Prepushed = false;
    return v;
}

// ============================================================================
// SM70 TP4 1-Hop Sharded Fused HyperMix Kernel (fallback / non-packed path)
// ============================================================================
namespace {

// One block per 128 input channels, reused by successive layers. The
// reduction keeps the same 8 x 8 grouping as FloatTileLinear.
struct alignas(128) Sm75Fp8MixScratch {
    float sq[8][4][64];
    float norm[8][8192];
    float4 down[64][16][32];
    float4 inject[64][32];
    float low[8][256];
    int nextPage;
};

struct alignas(128) Sm70HyperMixWorkspace {
    Sm75Fp8MixScratch fp8Mix;
    float sumSq[2][8][4];          // Double-buffered RMSNorm sumSq (256 B)
    float injectSum[2][8][4];      // Double-buffered inject projection sum (256 B)
    float downPartials[8][8][256]; // [sp 0..7][row 0..7][col 0..255] = 64 KB
    alignas(16) float gdnCore[8][32][128]; // [tok 0..7][vh 0..31][128] = 128 KB
    float gdnTileSumSq[8][32][16];         // [tok 0..7][vh 0..31][tile 0..15] = 16 KB
    float pleSumKey[8][4];
    float pleSumQry[8][4];
    float pleDot[8][4];
    float pleSumGated[8][4];
    float dflashSumSq[2][8];
    alignas(16) half lowRankAll[8][256];
    union {
        alignas(16) half normHalf[8][8192];
        fp8_fused::FloatTile pleTiles[16]; // Bcast through PLE projection only
    };
    alignas(16) float pleEmbedF32[8][4096];
    int downTileDone[8];
    alignas(16) float gdnQkv[8 * 64 * 128]; // SM75 and SM89: shared across value tiles and layers
    int gdnKhReadDone[16];
    int gdnVhDone[32];
    int ex2Done;
    int ex2Sense;
    int hyperMixToggle;
    int dflashToggle;
    int barrierCounter;
    int barrierSense;
    // TP1 local fused HyperMix double-buffered scratch (~74 KB)
    alignas(16) float downF32Local[2][4][8][256];
    float injF32Local[2][4][4][8];
    float sqSumLocal[2][32];
    alignas(16) half lowRankLocal[2][8][256];
    int barDpartLocal[2];
    int barLoraLocal[2];
    int hyperMixLocalSeq;
    unsigned admission;
};

struct Sm70HyperMixWorkspaceOrdered : Sm70HyperMixWorkspace {
    HyperMixPartials<256> partial;
};

static std::mutex gSm70HyperMixWsMutex;
static std::unordered_map<int, Sm70HyperMixWorkspace *> gSm70HyperMixWs;

static Sm70HyperMixWorkspace *GetSm70HyperMixWorkspace(int device) {
    thread_local int cachedDev = -1;
    thread_local Sm70HyperMixWorkspace *cachedWs = nullptr;
    if (cachedDev == device && cachedWs) return cachedWs;
    std::lock_guard<std::mutex> lock(gSm70HyperMixWsMutex);
    auto it = gSm70HyperMixWs.find(device);
    if (it != gSm70HyperMixWs.end()) {
        cachedDev = device;
        cachedWs = it->second;
        return cachedWs;
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != device && cudaSetDevice(device) != cudaSuccess) return nullptr;
    Sm70HyperMixWorkspace *ws = nullptr;
    const size_t bytes = Sm70StrictReduction() ? sizeof(Sm70HyperMixWorkspaceOrdered) : sizeof(Sm70HyperMixWorkspace);
    if (cudaMalloc(&ws, bytes) != cudaSuccess ||
        cudaMemset(ws, 0, bytes) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        if (ws) cudaFree(ws);
        if (prev >= 0 && prev != device) cudaSetDevice(prev);
        return nullptr;
    }
    if (prev >= 0 && prev != device) cudaSetDevice(prev);
    gSm70HyperMixWs[device] = ws;
    cachedDev = device;
    cachedWs = ws;
    return ws;
}

__device__ __forceinline__ int LoadAcquireGpuS32(const int *p) {
    int v = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void StoreReleaseGpuS32(int *p, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

template <int NumCtas>
__device__ __forceinline__ void GridBarrierN(int *counter, int *sense, int &localSense) {
    __syncthreads();
    if (threadIdx.x == 0) {
        FenceGpuSm70();
        localSense ^= 1;
        if (atomicAdd(counter, 1) == (NumCtas - 1)) {
            *counter = 0;
            StoreReleaseGpuS32(sense, localSense);
        } else {
            while (LoadAcquireGpuS32(sense) != localSense) {}
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void GridBarrier64(int *counter, int *sense, int &localSense) {
    GridBarrierN<64>(counter, sense, localSense);
}

__device__ __forceinline__ float2 Reduce4HalfPairs(uint32_t bSelf, uint32_t bA, uint32_t bB, uint32_t bC) {
    const float2 fSelf = __half22float2(*reinterpret_cast<const half2 *>(&bSelf));
    const float2 fA = __half22float2(*reinterpret_cast<const half2 *>(&bA));
    const float2 fB = __half22float2(*reinterpret_cast<const half2 *>(&bB));
    const float2 fC = __half22float2(*reinterpret_cast<const half2 *>(&bC));
    const float2 sum = make_float2((fSelf.x + fA.x) + (fB.x + fC.x), (fSelf.y + fA.y) + (fB.y + fC.y));
    const half2 rounded = __float22half2_rn(sum);
    return __half22float2(rounded);
}

template <bool HasBlock, bool HasOutProj, bool HasInject, bool UsePeer, typename MixedOutT>
__global__ __launch_bounds__(256, 2)
void Qwen4Sm70FusedHyperMixTp4UnpackedKernel(
        const float * __restrict__ hyperInput,
        const half * __restrict__ blockInput,
        const half * __restrict__ outProjWeight,
        const float * __restrict__ prevInjection,
        const float * __restrict__ normWeight,
        const half * __restrict__ downWeight,
        const half * __restrict__ upWeight,
        const half * __restrict__ injectWeight,
        float * __restrict__ residualOut,
        MixedOutT * __restrict__ mixedOut,
        float * __restrict__ injectionOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        Sm70HyperMixPeerPtrs peer,
        int rows, int outProjK, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kChannels = 8192;
    constexpr int kRank = 256;
    constexpr int kEx2Offset = 8192;
    constexpr int kEx3Offset = 10240;

    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..255 (8 warps!)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int cBase = bid * 32;

    int localSense = LoadAcquireGpuS32(&ws->barrierSense);
    const int curSlot = LoadAcquireGpuS32(&ws->hyperMixToggle) & 1;
    int localEx2Sense = 0;
    if constexpr (UsePeer) {
        localEx2Sense = LoadAcquireGpuS32(&ws->ex2Sense) ^ 1;
    }

    if (bid == 0 && tid < 32) {
        ws->sumSq[curSlot ^ 1][tid >> 2][tid & 3] = 0.0f;
        ws->injectSum[curSlot ^ 1][tid >> 2][tid & 3] = 0.0f;
    }

    __shared__ uint64_t sStep;
    if constexpr (UsePeer) {
        if (tid == 0) sStep = peer.epochs[bid & 31];
    }

    __shared__ float sInvRms[8][4];
    __shared__ alignas(16) union {
        struct {
            float proj[4][2][64];
            half blockHalf[8][32];
            float red[8][32];
        } p1;
        float downSmem[8][64];
        struct {
            alignas(16) half lowRank[8][256];
            float upPart[4][2][64];
            float mixLogit[8][4][32];
            uint32_t outPack[8][8];
        } p3;
    } smem;

    // ------------------------------------------------------------------------
    // Phase 0: Optional deferred o_proj (4 colTiles x 2 K-warps, s += 2 -> REG <= 64!)
    // Exact same bid*32 geometry as Ex1 -> ZERO selfSlot, ZERO GridBarrier!
    // ------------------------------------------------------------------------
    if constexpr (HasBlock && HasOutProj) {
        const int colTile = warp >> 1;  // 0..3
        const int kWarp = warp & 1;     // 0..1
        const int col = cBase + colTile * 8 + rLane;
        const half * __restrict__ wRow = outProjWeight + size_t(col) * outProjK;
        const bool validRow = (rLane < rows);
        const half * __restrict__ xRow = validRow ? (blockInput + size_t(rLane) * outProjK) : nullptr;
        const int totalSteps = outProjK >> 5;
        const int perWarp = totalSteps >> 1;
        const int rem = totalSteps & 1;
        const int sBegin = kWarp * perWarp + (kWarp < rem ? kWarp : rem);
        const int sEnd = sBegin + perWarp + (kWarp < rem ? 1 : 0);

        float acc[8] = {};
        int s = sBegin;
        for (; s + 1 < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + k0 + 32));
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
        for (; s < sEnd; ++s) {
            const int kOff = (s << 5) + (qp << 3);
            const uint4 w = __ldg(reinterpret_cast<const uint4 *>(wRow + kOff));
            const uint4 a = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + kOff)) : make_uint4(0, 0, 0, 0);
            fp16_mma884::Mma884(acc, a.x, a.y, w.x, w.y);
            fp16_mma884::Mma884(acc, a.z, a.w, w.z, w.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                smem.p1.proj[colTile][kWarp][rr * 8 + cc] = acc[i];
            }
        }
        __syncthreads();
        if (tid < rows * 32) {
            const int rr = tid >> 5;
            const int cc = tid & 31;
            const int ct = cc >> 3;
            const int cIn = cc & 7;
            const float val = smem.p1.proj[ct][0][rr * 8 + cIn] + smem.p1.proj[ct][1][rr * 8 + cIn];
            smem.p1.blockHalf[rr][cc] = __float2half_rn(val);
        }
        __syncthreads();
    } else if constexpr (UsePeer) {
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Phase 1: Optional Ex1 + OVERLAP 1.05 MB downWeight prefetch behind Ex1 / sumSq+GB64!
    // ------------------------------------------------------------------------
    uint32_t tag = 0u;
    size_t base = 0;
    uint4 dw0 = make_uint4(0, 0, 0, 0), dw1 = make_uint4(0, 0, 0, 0);
    uint4 dw2 = make_uint4(0, 0, 0, 0), dw3 = make_uint4(0, 0, 0, 0);
    if constexpr (UsePeer) {
        const uint64_t step = sStep;
        tag = uint32_t(step) + 1u;
        const bool clearUnused = (tag <= 3u || tag > 0xffffffffu - 3u);
        base = (step % 3u) * peer.frameBytes;
        const int payloadWords = HasBlock ? (rows * (kHidden / 2)) : 0;

        uint32_t selfBits = 0u;
        int ex1WordIdx = 0;
        if constexpr (HasBlock) {
            if (tid < rows * 16) {
                const int rr = tid >> 4;
                const int pair = tid & 15;
                ex1WordIdx = rr * (kHidden / 2) + bid * 16 + pair;
                if constexpr (HasOutProj) {
                    selfBits = *reinterpret_cast<const uint32_t *>(&smem.p1.blockHalf[rr][pair * 2]);
                } else {
                    selfBits = reinterpret_cast<const uint32_t *>(blockInput)[ex1WordIdx];
                }
                const uint64_t pkt = (uint64_t(selfBits) << 32) | uint64_t(tag);
                PeerPushRemote3(peer, base + size_t(ex1WordIdx) * 8, pkt);
            }
        }

        // PREFETCH ALL 1.05 MB OF downWeight INTO REGISTERS OVERLAPPED BEHIND Ex1 / sumSq+GB64!
        {
            const int dwColTile = bid & 7;
            const int dwSp = bid >> 3;
            const int dwColBase = peer.rank * 64 + dwColTile * 8;
            const half * __restrict__ dwRow = downWeight + size_t(dwColBase + rLane) * kChannels;
            const int dwK0 = ((dwSp * 32 + warp * 4) << 5) + (qp << 3);
            dw0 = __ldg(reinterpret_cast<const uint4 *>(dwRow + dwK0));
            dw1 = __ldg(reinterpret_cast<const uint4 *>(dwRow + dwK0 + 32));
            dw2 = __ldg(reinterpret_cast<const uint4 *>(dwRow + dwK0 + 64));
            dw3 = __ldg(reinterpret_cast<const uint4 *>(dwRow + dwK0 + 96));
        }

        if constexpr (HasBlock) {
            if (tid < rows * 16) {
                const int rr = tid >> 4;
                const int pair = tid & 15;
                const uint64_t *rA = reinterpret_cast<const uint64_t *>(peer.recvA + base) + ex1WordIdx;
                const uint64_t *rB = reinterpret_cast<const uint64_t *>(peer.recvB + base) + ex1WordIdx;
                const uint64_t *rC = reinterpret_cast<const uint64_t *>(peer.recvC + base) + ex1WordIdx;
                uint64_t vA, vB, vC;
                do {
                    vA = PeerLoadU64(rA);
                    vB = PeerLoadU64(rB);
                    vC = PeerLoadU64(rC);
                } while (uint32_t(vA) != tag || uint32_t(vB) != tag || uint32_t(vC) != tag);

                const float2 rf = Reduce4HalfPairs(selfBits, uint32_t(vA >> 32), uint32_t(vB >> 32), uint32_t(vC >> 32));
                smem.p1.red[rr][pair * 2 + 0] = rf.x;
                smem.p1.red[rr][pair * 2 + 1] = rf.y;
            }
        }
        if (clearUnused) {
            constexpr int sweepWords = 32768;
            const int ex2End = kEx2Offset + rows * 32;
            const int ex3Words = std::is_same_v<MixedOutT, half> ? (rows * 256) : (rows * 512);
            const int ex3End = kEx3Offset + ex3Words;
            for (int i = bid * 256 + tid; i < sweepWords; i += 64 * 256) {
                const bool used = (i < payloadWords) ||
                                  (i >= kEx2Offset && i < ex2End) ||
                                  (i >= kEx3Offset && i < ex3End);
                if (!used) {
                    PeerPushAll4(peer, base + size_t(i) * 8, 0ULL);
                }
            }
        }
        if constexpr (HasBlock) {
            __syncthreads();
        }
    }

    // ALL 256 threads do vectorized float4 HyperCombine + RMSNorm sumSq across all 8 rows x 4 groups x 32 cols!
    if (warp < rows) {
        const int rr = warp;
        const int g = lane >> 3;     // 0..3
        const int v4 = lane & 7;     // 0..7 (8 float4 = 32 floats)
        const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
        float4 hv = *reinterpret_cast<const float4 *>(hyperInput + off);
        if constexpr (HasBlock) {
            const float inj = prevInjection[rr * 4 + g];
            const float4 rv = *reinterpret_cast<const float4 *>(&smem.p1.red[rr][v4 * 4]);
            hv.x = fmaf(rv.x, inj, hv.x);
            hv.y = fmaf(rv.y, inj, hv.y);
            hv.z = fmaf(rv.z, inj, hv.z);
            hv.w = fmaf(rv.w, inj, hv.w);
            *reinterpret_cast<float4 *>(residualOut + off) = hv;
        }
        float sq = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if (v4 == 0) {
            atomicAdd(&ws->sumSq[curSlot][rr][g], sq);
        }
    }

    // THE ONLY FULL-GRID BARRIER WHEN HasBlock=true!
    GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

    if (bid == 0 && tid == 0) {
        StoreReleaseGpuS32(&ws->hyperMixToggle, curSlot ^ 1);
    }
    if constexpr (UsePeer) {
        if (bid < 32 && tid == 0) {
            peer.epochs[bid] = (sStep + 1 == 0xffffffffULL) ? 0ULL : (sStep + 1);
        }
    }

    if (tid < rows * 4) {
        const int rr = tid >> 2;
        const int g = tid & 3;
        sInvRms[rr][g] = rsqrtf(ws->sumSq[curSlot][rr][g] * (1.0f / float(kHidden)) + eps);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 2: HyperProject (normalizing L2-hot srcHyper on-the-fly -> ZERO 128KB ws->normHalf!)
    // ------------------------------------------------------------------------
    const bool validRow = (rLane < rows);
    if constexpr (UsePeer) {
        const float * __restrict__ srcHyper = HasBlock ? residualOut : hyperInput;
        const int colTile = bid & 7;   // 0..7 (8 rows each = 64 rows per rank)
        const int sp = bid >> 3;       // 0..7 (8 split-K slices of 1024 K each -> 1 group gIdx = sp >> 1!)
        const int sBegin = sp * 32 + warp * 4;
        const int gIdx = sp >> 1;
        const float ir = validRow ? sInvRms[rLane][gIdx] : 0.0f;
        const float * __restrict__ rRow = validRow ? (srcHyper + (size_t(rLane) * 4 + gIdx) * kHidden) : nullptr;
        const float * __restrict__ nwRow = normWeight + gIdx * kHidden;
        const int localKBase = ((sp & 1) * 1024) + (warp * 128) + (qp << 3);
        const int k0 = (sBegin << 5) + (qp << 3);
        const uint4 dwArr[4] = {dw0, dw1, dw2, dw3};

        float acc[8] = {};
        float iAcc[8] = {};
        const half * __restrict__ iwRow = nullptr;
        if constexpr (HasInject) {
            if (colTile == 0) {
                const int injCol = (rLane < 4) ? rLane : 0;
                iwRow = injectWeight + size_t(injCol) * kChannels;
            }
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (validRow) {
                const int lk = localKBase + st * 32;
                const float4 rv0 = *reinterpret_cast<const float4 *>(rRow + lk);
                const float4 rv1 = *reinterpret_cast<const float4 *>(rRow + lk + 4);
                const float4 nw0 = __ldg(reinterpret_cast<const float4 *>(nwRow + lk));
                const float4 nw1 = __ldg(reinterpret_cast<const float4 *>(nwRow + lk + 4));
                const half2 h0 = __floats2half2_rn(rv0.x * ir * nw0.x, rv0.y * ir * nw0.y);
                const half2 h1 = __floats2half2_rn(rv0.z * ir * nw0.z, rv0.w * ir * nw0.w);
                const half2 h2 = __floats2half2_rn(rv1.x * ir * nw1.x, rv1.y * ir * nw1.y);
                const half2 h3 = __floats2half2_rn(rv1.z * ir * nw1.z, rv1.w * ir * nw1.w);
                a0 = *reinterpret_cast<const uint32_t *>(&h0);
                a1 = *reinterpret_cast<const uint32_t *>(&h1);
                a2 = *reinterpret_cast<const uint32_t *>(&h2);
                a3 = *reinterpret_cast<const uint32_t *>(&h3);
            }
            fp16_mma884::Mma884(acc, a0, a1, dwArr[st].x, dwArr[st].y);
            fp16_mma884::Mma884(acc, a2, a3, dwArr[st].z, dwArr[st].w);
            if constexpr (HasInject) {
                if (colTile == 0) {
                    const uint4 iw = __ldg(reinterpret_cast<const uint4 *>(iwRow + k0 + st * 32));
                    fp16_mma884::Mma884(iAcc, a0, a1, iw.x, iw.y);
                    fp16_mma884::Mma884(iAcc, a2, a3, iw.z, iw.w);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                smem.downSmem[warp][rr * 8 + cc] = acc[i];
            }
        }
        if constexpr (HasInject) {
            if (colTile == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    iAcc[i] += __shfl_xor_sync(0xffffffffu, iAcc[i], 4);
                    iAcc[i] += __shfl_xor_sync(0xffffffffu, iAcc[i], 8);
                }
                if (qp == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                        if (rr < rows && cc < 4) {
                            atomicAdd(&ws->injectSum[curSlot][rr][cc], iAcc[i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem.downSmem[w][tid];
            ws->downPartials[sp][rr][colTile * 8 + cc] = sum;
        }
        __threadfence();
        __syncthreads();

        __shared__ int sIsLastTile;
        if (tid == 0) {
            const int arr = atomicAdd(&ws->downTileDone[colTile], 1) + 1;
            sIsLastTile = (arr == 8) ? 1 : 0;
            if (sIsLastTile) ws->downTileDone[colTile] = 0;
        }
        __syncthreads();

        if (sIsLastTile) {
            if (tid < rows * 4) {
                const int rr = tid >> 2;
                const int pair = tid & 3;
                const int c0 = colTile * 8 + pair * 2;
                const int c1 = c0 + 1;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    s0 += ws->downPartials[s][rr][c0];
                    s1 += ws->downPartials[s][rr][c1];
                }
                half h0, h1;
                if constexpr (HasInject) {
                    const float sc0 = __half2float(__float2half_rn(s0)) * 0.25f;
                    const float sc1 = __half2float(__float2half_rn(s1)) * 0.25f;
                    h0 = __float2half_rz(sc0 / (1.0f + expf(-sc0)));
                    h1 = __float2half_rz(sc1 / (1.0f + expf(-sc1)));
                } else {
                    const float sc0 = s0 * 0.25f;
                    const float sc1 = s1 * 0.25f;
                    h0 = __float2half_rn(sc0 / (1.0f + expf(-sc0)));
                    h1 = __float2half_rn(sc1 / (1.0f + expf(-sc1)));
                }
                const half2 h2 = __halves2half2(h0, h1);
                const uint32_t bits = *reinterpret_cast<const uint32_t *>(&h2);
                *reinterpret_cast<uint32_t *>(&ws->lowRankAll[rr][peer.rank * 64 + c0]) = bits;
                const uint64_t pkt = (uint64_t(bits) << 32) | uint64_t(tag);
                const int wordIdx = kEx2Offset + rr * 32 + colTile * 4 + pair;
                PeerPushRemote3(peer, base + size_t(wordIdx) * 8, pkt);
            }
            if constexpr (HasInject) {
                // colTile == 0 arrival == 8 guarantees all 8 sp slices of injectSum are complete!
                if (colTile == 0 && tid < rows * 4) {
                    const int rr = tid >> 2;
                    const int gg = tid & 3;
                    const float sum = LoadGlobalCgF32(&ws->injectSum[curSlot][rr][gg]);
                    const float scaled = __half2float(__float2half_rn(sum)) * 0.25f;
                    injectionOut[rr * 4 + gg] = (1.0f / (1.0f + expf(-scaled))) * 2.0f;
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                if (atomicAdd(&ws->ex2Done, 1) + 1 == 16) {
                    ws->ex2Done = 0;
                    StoreReleaseGpuS32(&ws->ex2Sense, localEx2Sense);
                }
            }
        }

        // PREFETCH ALL 1.05 MB OF upWeight INTO REGISTERS OVERLAPPED BEHIND Ex2 NVLINK LATENCY!!
        const int g = warp >> 1;    // 0..3
        const int ks = warp & 1;    // 0..1
        const int myColBase = peer.rank * 512 + bid * 8;
        const int wCol = g * kHidden + myColBase + rLane;
        const half * __restrict__ uRow = upWeight + size_t(wCol) * kRank;
        const int uk0 = (ks << 7) + (qp << 3);
        const uint4 uw0 = __ldg(reinterpret_cast<const uint4 *>(uRow + uk0));
        const uint4 uw1 = __ldg(reinterpret_cast<const uint4 *>(uRow + uk0 + 32));
        const uint4 uw2 = __ldg(reinterpret_cast<const uint4 *>(uRow + uk0 + 64));
        const uint4 uw3 = __ldg(reinterpret_cast<const uint4 *>(uRow + uk0 + 96));

        if (bid < 8) {
            if (tid < rows * 4) {
                const int rr = tid >> 2;
                const int pair = tid & 3;
                const int wordIdx = kEx2Offset + rr * 32 + bid * 4 + pair;
                const uint64_t *rA = reinterpret_cast<const uint64_t *>(peer.recvA + base) + wordIdx;
                const uint64_t *rB = reinterpret_cast<const uint64_t *>(peer.recvB + base) + wordIdx;
                const uint64_t *rC = reinterpret_cast<const uint64_t *>(peer.recvC + base) + wordIdx;
                uint64_t vA, vB, vC;
                do {
                    vA = PeerLoadU64(rA);
                    vB = PeerLoadU64(rB);
                    vC = PeerLoadU64(rC);
                } while (uint32_t(vA) != tag || uint32_t(vB) != tag || uint32_t(vC) != tag);
                const int cOff = bid * 8 + pair * 2;
                *reinterpret_cast<uint32_t *>(&ws->lowRankAll[rr][peer.rA * 64 + cOff]) = uint32_t(vA >> 32);
                *reinterpret_cast<uint32_t *>(&ws->lowRankAll[rr][peer.rB * 64 + cOff]) = uint32_t(vB >> 32);
                *reinterpret_cast<uint32_t *>(&ws->lowRankAll[rr][peer.rC * 64 + cOff]) = uint32_t(vC >> 32);
                __threadfence();
            }
            __syncthreads();
            if (tid == 0) {
                if (atomicAdd(&ws->ex2Done, 1) + 1 == 16) {
                    ws->ex2Done = 0;
                    StoreReleaseGpuS32(&ws->ex2Sense, localEx2Sense);
                }
            }
        }

        if (tid == 0) {
            while (LoadAcquireGpuS32(&ws->ex2Sense) != localEx2Sense) {}
        }
        __syncthreads();

        // Phase 3: Sharded upWeight MMA using ALREADY-IN-REGISTERS uw0..uw3!
        {
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            uint4 a2 = make_uint4(0, 0, 0, 0), a3 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = *reinterpret_cast<const uint4 *>(&ws->lowRankAll[rLane][uk0]);
                a1 = *reinterpret_cast<const uint4 *>(&ws->lowRankAll[rLane][uk0 + 32]);
                a2 = *reinterpret_cast<const uint4 *>(&ws->lowRankAll[rLane][uk0 + 64]);
                a3 = *reinterpret_cast<const uint4 *>(&ws->lowRankAll[rLane][uk0 + 96]);
            }
            float uAcc[8] = {};
            fp16_mma884::Mma884(uAcc, a0.x, a0.y, uw0.x, uw0.y);
            fp16_mma884::Mma884(uAcc, a0.z, a0.w, uw0.z, uw0.w);
            fp16_mma884::Mma884(uAcc, a1.x, a1.y, uw1.x, uw1.y);
            fp16_mma884::Mma884(uAcc, a1.z, a1.w, uw1.z, uw1.w);
            fp16_mma884::Mma884(uAcc, a2.x, a2.y, uw2.x, uw2.y);
            fp16_mma884::Mma884(uAcc, a2.z, a2.w, uw2.z, uw2.w);
            fp16_mma884::Mma884(uAcc, a3.x, a3.y, uw3.x, uw3.y);
            fp16_mma884::Mma884(uAcc, a3.z, a3.w, uw3.z, uw3.w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uAcc[i] += __shfl_xor_sync(0xffffffffu, uAcc[i], 4);
                uAcc[i] += __shfl_xor_sync(0xffffffffu, uAcc[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                    smem.p3.upPart[g][ks][rr * 8 + cc] = uAcc[i];
                }
            }
        }
        __syncthreads();

        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            const int myCol = peer.rank * 512 + bid * 8 + cc;
            float mixSum = 0.0f;
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                const float rawLogit = smem.p3.upPart[gg][0][tid] + smem.p3.upPart[gg][1][tid];
                const float logit = __half2float(__float2half_rn(rawLogit));
                const float gate = 1.0f / (1.0f + expf(-logit));
                const float rv = srcHyper[(size_t(rr) * 4 + gg) * kHidden + myCol];
                const float nv = rv * sInvRms[rr][gg] * __ldg(normWeight + gg * kHidden + myCol);
                mixSum = (gg == 0) ? __fmul_rn(nv, gate) : __fmaf_rn(nv, gate, mixSum);
            }
            const float outVal = mixSum * 0.25f;
            if constexpr (std::is_same_v<MixedOutT, half>) {
                reinterpret_cast<half *>(&smem.p3.outPack[rr][0])[cc] = __float2half_rz(outVal);
            } else {
                smem.p3.outPack[rr][cc] = __float_as_uint(outVal);
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<MixedOutT, half>) {
            if (tid < rows * 4) {
                const int rr = tid >> 2;
                const int pair = tid & 3;
                const uint32_t bits = smem.p3.outPack[rr][pair];
                const int wordIdx = kEx3Offset + rr * 256 + bid * 4 + pair;
                const uint64_t pkt = (uint64_t(bits) << 32) | uint64_t(tag);
                PeerPushRemote3(peer, base + size_t(wordIdx) * 8, pkt);
                uint32_t *outU32 = reinterpret_cast<uint32_t *>(mixedOut + size_t(rr) * kHidden);
                outU32[peer.rank * 256 + bid * 4 + pair] = bits;
                const uint64_t *rA = reinterpret_cast<const uint64_t *>(peer.recvA + base) + wordIdx;
                const uint64_t *rB = reinterpret_cast<const uint64_t *>(peer.recvB + base) + wordIdx;
                const uint64_t *rC = reinterpret_cast<const uint64_t *>(peer.recvC + base) + wordIdx;
                uint64_t vA, vB, vC;
                do {
                    vA = PeerLoadU64(rA);
                    vB = PeerLoadU64(rB);
                    vC = PeerLoadU64(rC);
                } while (uint32_t(vA) != tag || uint32_t(vB) != tag || uint32_t(vC) != tag);
                outU32[peer.rA * 256 + bid * 4 + pair] = uint32_t(vA >> 32);
                outU32[peer.rB * 256 + bid * 4 + pair] = uint32_t(vB >> 32);
                outU32[peer.rC * 256 + bid * 4 + pair] = uint32_t(vC >> 32);
            }
        } else {
            if (tid < rows * 8) {
                const int rr = tid >> 3;
                const int cc = tid & 7;
                const uint32_t bits = smem.p3.outPack[rr][cc];
                const int wordIdx = kEx3Offset + rr * 512 + bid * 8 + cc;
                const uint64_t pkt = (uint64_t(bits) << 32) | uint64_t(tag);
                PeerPushRemote3(peer, base + size_t(wordIdx) * 8, pkt);
                float *outF = mixedOut + size_t(rr) * kHidden;
                outF[peer.rank * 512 + bid * 8 + cc] = __uint_as_float(bits);
                const uint64_t *rA = reinterpret_cast<const uint64_t *>(peer.recvA + base) + wordIdx;
                const uint64_t *rB = reinterpret_cast<const uint64_t *>(peer.recvB + base) + wordIdx;
                const uint64_t *rC = reinterpret_cast<const uint64_t *>(peer.recvC + base) + wordIdx;
                uint64_t vA, vB, vC;
                do {
                    vA = PeerLoadU64(rA);
                    vB = PeerLoadU64(rB);
                    vC = PeerLoadU64(rC);
                } while (uint32_t(vA) != tag || uint32_t(vB) != tag || uint32_t(vC) != tag);
                outF[peer.rA * 512 + bid * 8 + cc] = __uint_as_float(uint32_t(vA >> 32));
                outF[peer.rB * 512 + bid * 8 + cc] = __uint_as_float(uint32_t(vB >> 32));
                outF[peer.rC * 512 + bid * 8 + cc] = __uint_as_float(uint32_t(vC >> 32));
            }
        }
    } else {
        // Unsharded path for the 2 non-peer boundaries (layer 0 head + pleLayer):
        // Pre-normalize once into L2-hot ws->normHalf[8][8192] so 32 colTiles read uint4 FP16!
        if (warp < rows) {
            const int rr = warp;
            const int g = lane >> 3;
            const int v4 = lane & 7;
            const int col = g * kHidden + cBase + v4 * 4;
            const float ir = sInvRms[rr][g];
            const float4 hv = *reinterpret_cast<const float4 *>(hyperInput + size_t(rr) * kChannels + col);
            const float4 nw = __ldg(reinterpret_cast<const float4 *>(normWeight + col));
            const half2 h0 = __floats2half2_rn(hv.x * ir * nw.x, hv.y * ir * nw.y);
            const half2 h1 = __floats2half2_rn(hv.z * ir * nw.z, hv.w * ir * nw.w);
            *reinterpret_cast<uint2 *>(&ws->normHalf[rr][col]) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
        }
        GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

        const int colTile = bid & 31;
        const int sp = bid >> 5;
        const int colBase = colTile * 8;
        const half * __restrict__ wRow = downWeight + size_t(colBase + rLane) * kChannels;
        const int sBegin = sp * 128 + warp * 16;
        const half * __restrict__ nhRow = validRow ? ws->normHalf[rLane] : nullptr;

        float acc[8] = {};
        float iAcc[8] = {};
        const half * __restrict__ iwRow = nullptr;
        if constexpr (HasInject) {
            if (colTile == 0) {
                const int injCol = (rLane < 4) ? rLane : 0;
                iwRow = injectWeight + size_t(injCol) * kChannels;
            }
        }
#pragma unroll 4
        for (int st = 0; st < 16; st += 2) {
            const int k0 = ((sBegin + st) << 5) + (qp << 3);
            const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(wRow + k0 + 32));
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (validRow) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(nhRow + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(nhRow + k0 + 32));
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
            if constexpr (HasInject) {
                if (colTile == 0) {
                    const uint4 iw0 = __ldg(reinterpret_cast<const uint4 *>(iwRow + k0));
                    const uint4 iw1 = __ldg(reinterpret_cast<const uint4 *>(iwRow + k0 + 32));
                    fp16_mma884::Mma884(iAcc, a0.x, a0.y, iw0.x, iw0.y);
                    fp16_mma884::Mma884(iAcc, a0.z, a0.w, iw0.z, iw0.w);
                    fp16_mma884::Mma884(iAcc, a1.x, a1.y, iw1.x, iw1.y);
                    fp16_mma884::Mma884(iAcc, a1.z, a1.w, iw1.z, iw1.w);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                smem.downSmem[warp][rr * 8 + cc] = acc[i];
            }
        }
        if constexpr (HasInject) {
            if (colTile == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    iAcc[i] += __shfl_xor_sync(0xffffffffu, iAcc[i], 4);
                    iAcc[i] += __shfl_xor_sync(0xffffffffu, iAcc[i], 8);
                }
                if (qp == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                        if (rr < rows && cc < 4) {
                            atomicAdd(&ws->injectSum[curSlot][rr][cc], iAcc[i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid < rows * 8) {
            const int rr = tid >> 3;
            const int cc = tid & 7;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem.downSmem[w][tid];
            ws->downPartials[sp][rr][colBase + cc] = sum;
        }

        GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

        if constexpr (HasInject) {
            if (bid == 0 && tid < rows * 4) {
                const int rr = tid >> 2;
                const int gg = tid & 3;
                const float sum = LoadGlobalCgF32(&ws->injectSum[curSlot][rr][gg]);
                const float scaled = __half2float(__float2half_rn(sum)) * 0.25f;
                injectionOut[rr * 4 + gg] = (1.0f / (1.0f + expf(-scaled))) * 2.0f;
            }
        }

        const int totalLR = rows * kRank;
        for (int idx = tid; idx < totalLR; idx += 256) {
            const int rr = idx >> 8;
            const int cc = idx & 255;
            const float sum = ws->downPartials[0][rr][cc] + ws->downPartials[1][rr][cc];
            if constexpr (HasInject) {
                const float scaled = __half2float(__float2half_rn(sum)) * 0.25f;
                smem.p3.lowRank[rr][cc] = __float2half_rz(scaled / (1.0f + expf(-scaled)));
            } else {
                const float scaled = sum * 0.25f;
                smem.p3.lowRank[rr][cc] = __float2half_rn(scaled / (1.0f + expf(-scaled)));
            }
        }
        __syncthreads();

        {
            const int g = warp >> 1;
            const int ct2 = warp & 1;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int cLocal = (pass * 2 + ct2) * 8;
                const int wCol = g * kHidden + cBase + cLocal + rLane;
                const half * __restrict__ uRow = upWeight + size_t(wCol) * kRank;
                float uAcc[8] = {};
#pragma unroll
                for (int s = 0; s < 8; s += 2) {
                    const int k0 = (s << 5) + (qp << 3);
                    const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(uRow + k0));
                    const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(uRow + k0 + 32));
                    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
                    if (validRow) {
                        a0 = *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[rLane][k0]);
                        a1 = *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[rLane][k0 + 32]);
                    }
                    fp16_mma884::Mma884(uAcc, a0.x, a0.y, w0.x, w0.y);
                    fp16_mma884::Mma884(uAcc, a0.z, a0.w, w0.z, w0.w);
                    fp16_mma884::Mma884(uAcc, a1.x, a1.y, w1.x, w1.y);
                    fp16_mma884::Mma884(uAcc, a1.z, a1.w, w1.z, w1.w);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uAcc[i] += __shfl_xor_sync(0xffffffffu, uAcc[i], 4);
                    uAcc[i] += __shfl_xor_sync(0xffffffffu, uAcc[i], 8);
                }
                if (qp == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                        const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                        if (rr < rows) smem.p3.mixLogit[rr][g][cLocal + cc] = uAcc[i];
                    }
                }
            }
        }
        __syncthreads();

        if (warp < rows) {
            const int rr = warp;
            float mixSum = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float logit = __half2float(__float2half_rn(smem.p3.mixLogit[rr][g][lane]));
                const float gate = 1.0f / (1.0f + expf(-logit));
                const float hv = hyperInput[(size_t(rr) * 4 + g) * kHidden + cBase + lane];
                const float nv = hv * sInvRms[rr][g] * __ldg(normWeight + g * kHidden + cBase + lane);
                mixSum = (g == 0) ? __fmul_rn(nv, gate) : __fmaf_rn(nv, gate, mixSum);
            }
            const float outVal = mixSum * 0.25f;
            const size_t outIdx = size_t(rr) * kHidden + cBase + lane;
            if constexpr (std::is_same_v<MixedOutT, half>) {
                mixedOut[outIdx] = __float2half_rz(outVal);
            } else {
                mixedOut[outIdx] = outVal;
            }
        }
    }
#endif
}

// ============================================================================
// Exact-FP16 Pre-Packed 16-Warp (64x512) 1-Hop HyperMix Kernel
// Exact original FP16 weights permuted into 512B coalesced warp tiles matching
// Volta mma.sync.m8n8k4 layout, with overlapped wd/wu prefetch and W2->HyperMix direct push.
// ============================================================================

__global__ void PackSm70HyperMixDownKernel(
        const half * __restrict__ downW,
        uint4 * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x >> 3;   // 0..63
    const int dw = blockIdx.x & 7;     // 0..7
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int tileD = dw >> 2;         // 0..1
    const int stream = dw & 3;         // 0..3
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int outCol = rank * 64 + tileD * 32 + qp * 8 + rLane;
    const int kBase = stream * 2048 + bid * 32 + step8 * 8;
    const size_t dstIdx = ((size_t(bid) * 8 + dw) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(downW + size_t(outCol) * 8192 + kBase);
}

__global__ void PackSm70HyperMixInjectKernel(
        const half * __restrict__ injW,
        half * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x;        // 0..63
    const int tid = threadIdx.x;       // 0..127 (4 streams x 32 cols = 16 KiB/rank!)
    const int stream = tid >> 5;       // 0..3
    const int c = tid & 31;            // 0..31
    packed[size_t(bid) * 128 + tid] = injW[size_t(rank) * 8192 + stream * 2048 + bid * 32 + c];
}

__global__ void PackSm70HyperMixUpKernel(
        const half * __restrict__ upW,
        uint4 * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x >> 3;   // 0..63
    const int wu = blockIdx.x & 7;     // 0..7
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int stream = (lane >> 2) & 3;
    const int localCol = (lane & 3) | ((lane & 16) >> 2);
    const int outRow = stream * 2048 + bid * 32 + rank * 8 + localCol;
    const int kBase = wu * 32 + step8 * 8;
    const size_t dstIdx = ((size_t(bid) * 8 + wu) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(upW + size_t(outRow) * 256 + kBase);
}

__global__ void PackSm70HyperMixDownTp2Kernel(
        const half * __restrict__ downW,
        uint4 * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x >> 4;   // 0..63
    const int dw = blockIdx.x & 15;    // 0..15 (4 tiles x 4 streams = 128 cols)
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int tileD = dw >> 2;         // 0..3
    const int stream = dw & 3;         // 0..3
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int outCol = rank * 128 + tileD * 32 + qp * 8 + rLane;
    const int kBase = stream * 2048 + bid * 32 + step8 * 8;
    const size_t dstIdx = ((size_t(bid) * 16 + dw) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(downW + size_t(outCol) * 8192 + kBase);
}

__global__ void PackSm70HyperMixDownLocalKernel(
        const half * __restrict__ downW,
        uint4 * __restrict__ packed) {
    const int bid = blockIdx.x >> 5;   // 0..63
    const int dw = blockIdx.x & 31;    // 0..31 (pass 0..1 x 16 warps = 256 cols)
    const int pass = dw >> 4;          // 0..1
    const int w = dw & 15;             // 0..15
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int tileD = w >> 2;          // 0..3
    const int stream = w & 3;          // 0..3
#if QWEN4_VERIFY_MMA
    const int outCol = pass * 128 + tileD * 32 + step8 * 8 + (lane >> 2);
    const int kBase = stream * 2048 + bid * 32 + (lane & 3) * 8;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int outCol = pass * 128 + tileD * 32 + qp * 8 + rLane;
    const int kBase = stream * 2048 + bid * 32 + step8 * 8;
#endif
    const size_t dstIdx = ((size_t(bid) * 32 + dw) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(downW + size_t(outCol) * 8192 + kBase);
}

__global__ void PackSm70HyperMixInjectTp2Kernel(
        const half * __restrict__ injW,
        half * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x;        // 0..63
    const int tid = threadIdx.x;       // 0..255 (2 rows x 4 streams x 32 cols)
    const int j = tid >> 7;            // 0..1
    const int stream = (tid >> 5) & 3; // 0..3
    const int c = tid & 31;            // 0..31
    packed[size_t(bid) * 256 + tid] = injW[size_t(rank * 2 + j) * 8192 + stream * 2048 + bid * 32 + c];
}

__global__ void PackSm70HyperMixInjectLocalKernel(
        const half * __restrict__ injW,
        half * __restrict__ packed) {
    const int bid = blockIdx.x;        // 0..63
    const int tid = threadIdx.x;       // 0..511 (4 rows x 4 streams x 32 cols)
    const int j = tid >> 7;            // 0..3
    const int stream = (tid >> 5) & 3; // 0..3
    const int c = tid & 31;            // 0..31
    packed[size_t(bid) * 512 + tid] = injW[size_t(j) * 8192 + stream * 2048 + bid * 32 + c];
}

__global__ void PackSm70HyperMixUpTp2Kernel(
        const half * __restrict__ upW,
        uint4 * __restrict__ packed,
        int rank) {
    const int bid = blockIdx.x >> 4;   // 0..63
    const int wu = blockIdx.x & 15;    // 0..15 (ht 0..1 x kGroup 0..7)
    const int ht = wu >> 3;            // 0..1
    const int kGroup = wu & 7;         // 0..7
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int stream = (lane >> 2) & 3;
    const int localCol = (lane & 3) | ((lane & 16) >> 2);
    const int outRow = stream * 2048 + bid * 32 + rank * 16 + ht * 8 + localCol;
    const int kBase = kGroup * 32 + step8 * 8;
    const size_t dstIdx = ((size_t(bid) * 16 + wu) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(upW + size_t(outRow) * 256 + kBase);
}

__global__ void PackSm70HyperMixUpLocalKernel(
        const half * __restrict__ upW,
        uint4 * __restrict__ packed) {
    const int bid = blockIdx.x >> 5;   // 0..63
    const int wu = blockIdx.x & 31;    // 0..31 (ht 0..3 x kGroup 0..7)
    const int ht = wu >> 3;            // 0..3
    const int kGroup = wu & 7;         // 0..7
    const int step8 = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
#if QWEN4_VERIFY_MMA
    const int outRow = step8 * 2048 + bid * 32 + ht * 8 + (lane >> 2);
    const int kBase = kGroup * 32 + (lane & 3) * 8;
#else
    const int stream = (lane >> 2) & 3;
    const int localCol = (lane & 3) | ((lane & 16) >> 2);
    const int outRow = stream * 2048 + bid * 32 + ht * 8 + localCol;
    const int kBase = kGroup * 32 + step8 * 8;
#endif
    const size_t dstIdx = ((size_t(bid) * 32 + wu) * 4 + step8) * 32 + lane;
    packed[dstIdx] = *reinterpret_cast<const uint4 *>(upW + size_t(outRow) * 256 + kBase);
}

// fp8_decode_quad yields E4M3 / 256. Apply the matching FP32
// block scale once per accumulator, after all MMAs in that block.
[[maybe_unused]] __device__ __forceinline__ void Sm70AccumulateFp8(float (&acc)[8], uint4 a, uint2 b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    half2 decoded[4];
    fp8sm70::fp8_decode_quad(b.x, decoded[0], decoded[1]);
    fp8sm70::fp8_decode_quad(b.y, decoded[2], decoded[3]);
    uint4 w;
    memcpy(&w, decoded, sizeof(w));
    fp16_mma884::Mma884(acc, a.x, a.y, w.x, w.y);
    fp16_mma884::Mma884(acc, a.z, a.w, w.z, w.w);
#endif
}

// SM89 attention projections consume FP16 images of BF16 weights. The
// normal values need only 13 bits in the supported range. For tiny values
// 0xc00..0xfff represent the exact FP16 subnormal mantissa, with sign
// stored separately. Reject the whole pack if even one value cannot be
// encoded. The decoder restores the original MMA operands bit for bit.
#if QWEN4_VERIFY_MMA
__device__ __forceinline__ unsigned EncodeAdaHalf(unsigned h, bool &ok) {
    const unsigned mag = h & 0x7fff;
    // A normal half converted from BF16 has three trailing zeros.
    // Use a reserved exponent range to carry the ten raw subnormal bits.
    if (mag >= 0x6000 || (mag >= 0x400 && (mag & 7))) ok = false;
    return ((h & 0x8000) >> 3) | (mag < 0x400 ? mag | 0xc00 : mag >> 3);
}

__device__ __forceinline__ unsigned DecodeAdaPair(unsigned code) {
    unsigned h = ((code << 3) & 0xfff8u) | ((code << 6) & 0xfff80000u);
    // In each half, exponent bits 14 and 13 both set mark a subnormal
    // payload. Expand the flags to masks without changing the sign bits.
    unsigned mask = (((h & (h << 1)) & 0x40004000u) >> 14) * 0x7fffu;
    return (h & ~mask) | ((h >> 3) & 0x03ff03ffu & mask);
}

// 64 adjacent pairs in 13 uint4 registers per lane. No pair crosses
// more than one 32-bit word boundary.
template<int I>
__device__ __forceinline__ unsigned AdaPair(const uint4 *p) {
    constexpr int word = I * 26 / 32, shift = I * 26 % 32;
    const unsigned *q = reinterpret_cast<const unsigned *>(p);
    if constexpr (shift == 0) return DecodeAdaPair(q[word]);
    else if constexpr (shift <= 6) return DecodeAdaPair(q[word] >> shift);
    else return DecodeAdaPair(__funnelshift_r(q[word], q[word + 1], shift));
}

template<int base>
__device__ __forceinline__ void DecodeAdaTile(const uint4 *packed, uint4 (&w)[4]) {
    auto decode = [&](auto index) {
        constexpr int j = decltype(index)::value;
        constexpr int k = base + j * 4;
        w[j] = make_uint4(AdaPair<k>(packed), AdaPair<k+1>(packed),
                          AdaPair<k+2>(packed), AdaPair<k+3>(packed));
    };
    decode(std::integral_constant<int, 0>{});
    decode(std::integral_constant<int, 1>{});
    decode(std::integral_constant<int, 2>{});
    decode(std::integral_constant<int, 3>{});
}

template<int I = 0>
__device__ __forceinline__ void ProjectAda13(float *acc, const uint4 *packed, const uint4 *x) {
    constexpr int base = I * 16;
    uint4 w[4];
    DecodeAdaTile<base>(packed, w);
    mma16816::project32(acc, w, __ldg(x + I * 4));
    if constexpr (I < 3) ProjectAda13<I + 1>(acc, packed, x);
}

template<int I = 0>
__device__ __forceinline__ void DotAda13(float *frag, const uint4 *w, const uint4 *src, bool valid) {
    constexpr int k = I * 4;
    const uint4 a = valid ? __ldg(src + k) : make_uint4(0, 0, 0, 0);
    mma16816::mma(frag, a.x, 0, a.y, 0, AdaPair<k>(w), AdaPair<k + 1>(w));
    mma16816::mma(frag, a.z, 0, a.w, 0, AdaPair<k + 2>(w), AdaPair<k + 3>(w));
    if constexpr (I < 15) DotAda13<I + 1>(frag, w, src, valid);
}

template<int Stride, class Load>
__device__ __forceinline__ void PackAda13(Load load, uint4 *out, int *invalid) {
    bool ok = true;
    unsigned buf[52] = {};
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint4 x = load(i);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned t = reinterpret_cast<const unsigned *>(&x)[j];
            unsigned bits = EncodeAdaHalf(t & 0xffff, ok) | (EncodeAdaHalf(t >> 16, ok) << 13);
            int start = (i * 4 + j) * 26;
            buf[start / 32] |= bits << (start % 32);
            if (start % 32 > 6) buf[start / 32 + 1] |= bits >> (32 - start % 32);
        }
    }
    if (__syncthreads_or(!ok) && threadIdx.x == 0) atomicExch(invalid, 1);
#pragma unroll
    for (int i = 0; i < 13; i++)
        out[i * Stride] = make_uint4(buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]);
}
#endif

__global__ void PackAdaHcOutput(const half *weight, uint4 *dst, int *invalid) {
#if QWEN4_VERIFY_MMA
    const int tile = blockIdx.x >> 4, warp = blockIdx.x & 15;
    const int side = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto load = [&](int i) {
        const int col = tile * 32 + (i & 3) * 8 + (lane >> 2);
        const int k = warp * 32 + side * 16 + (i & ~3) + (lane & 3);
        return reinterpret_cast<const uint4 *>(weight)[col * 512 + k];
    };
    PackAda13<32>(load, dst + (blockIdx.x * 2 + side) * 416 + lane, invalid);
#endif
}

// Each lane consumes two passes of down followed by two passes of up.
// Together they fill a 128-element packet. Its middle word spans the two matrices.
__global__ void PackAdaHcMix(const half *down, const half *up, uint4 *dst, int *invalid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    const int tile = blockIdx.x >> 4, warp = blockIdx.x & 15, lane = threadIdx.x;
    auto load = [&](int i) {
        const int step = i & 3, w = warp + (i & 4) * 4;
        if (i < 8) {
            const int row = (w >> 2) * 32 + step * 8 + (lane >> 2);
            const int k = (w & 3) * 2048 + tile * 32 + (lane & 3) * 8;
            return *reinterpret_cast<const uint4 *>(down + row * 8192 + k);
        }
        const int row = step * 2048 + tile * 32 + (w >> 3) * 8 + (lane >> 2);
        const int k = (w & 7) * 32 + (lane & 3) * 8;
        return *reinterpret_cast<const uint4 *>(up + row * 256 + k);
    };
    PackAda13<32>(load, dst + blockIdx.x * (13 * 32) + lane, invalid);
#endif
}

template<class Compressed>
static const uint4 *TryPackAda13(const Sm70WeightPackKey &key, size_t bytes, Compressed compress) {
    // Check eligibility once during packing, outside graph replay. Both
    // layouts use the existing owner-based cache and retirement mechanism.
    const size_t size = bytes / 16 * 13;
    auto prepare = [&](void *dst, cudaStream_t stream) {
        auto *flag = reinterpret_cast<int *>(static_cast<char *>(dst) + size);
        if (cudaMemsetAsync(flag, 0, sizeof(int), stream) != cudaSuccess) return false;
        compress(static_cast<uint4 *>(dst), flag, stream);
        int invalid = 1;
        return cudaGetLastError() == cudaSuccess &&
            cudaMemcpyAsync(&invalid, flag, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess && !invalid;
    };
    return static_cast<const uint4 *>(GetSm70WeightPack(key, size + sizeof(int), prepare));
}

static const uint4 *GetAdaHcMix(int device, const Data &down, const Data &up) {
    if (down.dataType != FLOAT16 || up.dataType != FLOAT16 ||
        down.dims.size() != 2 || down.dims[0] != 256 || down.dims[1] != 8192 ||
        up.dims.size() != 2 || up.dims[0] != 8192 || up.dims[1] != 256 ||
        down.dataDeviceIds != std::vector<int>{device} || up.dataDeviceIds != std::vector<int>{device} ||
        (reinterpret_cast<uintptr_t>(down.cudaData) | reinterpret_cast<uintptr_t>(up.cudaData)) % 16) return nullptr;
    const Sm70WeightPackKey key{Sm70PackKind::AdaHcMix, device, {&down, &up}, {}};
    constexpr size_t bytes = size_t(256) * 8192 * sizeof(half);
    // A rejected pair already has an ordinary down pack. Do not retry every step.
    const Sm70WeightPackKey plain{Sm70PackKind::HcDown, device, {&down}, {1, 0}};
    if (GetSm70WeightPack(plain, bytes, [](void *, cudaStream_t) { return false; }, true)) return nullptr;
    return TryPackAda13(key, 2 * bytes, [&](uint4 *dst, int *invalid, cudaStream_t stream) {
        PackAdaHcMix<<<1024, 32, 0, stream>>>(static_cast<const half *>(down.cudaData),
                                              static_cast<const half *>(up.cudaData), dst, invalid);
    });
}

template<class Ordinary, class Compressed>
static const uint4 *GetAdaProjection(const Sm70WeightPackKey &key, size_t bytes,
                                     Ordinary standard, Compressed compress, bool *compact) {
    // Reuse the ordinary pack if a previous attempt found ineligible values.
    if (auto *full = GetSm70WeightPack(key, bytes, standard, true))
        return static_cast<const uint4 *>(full);
    auto smallKey = key;
    smallKey.kind = key.kind == Sm70PackKind::Projection ? Sm70PackKind::AdaProjection : Sm70PackKind::AdaHcOutput;
    if (auto *packed = TryPackAda13(smallKey, bytes, compress)) {
        if (compact) *compact = true;
        return static_cast<const uint4 *>(packed);
    }
    return static_cast<const uint4 *>(GetSm70WeightPack(key, bytes, standard));
}

template<class Scalar>
__global__ void PackSm70HyperMixOutProjKernel(
        const Scalar * __restrict__ opW,
        uint4 * __restrict__ packed,
        int K, int stepsPerWarp) {
    const int bid = blockIdx.x >> 4;   // 0..63
    const int w = blockIdx.x & 15;     // 0..15
    const int lane = threadIdx.x & 31;
#if QWEN4_VERIFY_MMA
    for (int s = threadIdx.x >> 5; s < stepsPerWarp; s += (blockDim.x >> 5)) {
        const int outCol = bid * 32 + (s & 3) * 8 + (lane >> 2);
        const int kBase = (w * stepsPerWarp + (s & ~3) + (lane & 3)) * 8;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int outCol = bid * 32 + qp * 8 + rLane;
    for (int s = threadIdx.x >> 5; s < stepsPerWarp; s += (blockDim.x >> 5)) {
        const int kBase = (w * stepsPerWarp + s) * (sizeof(uint4) / sizeof(Scalar));
#endif
        const size_t dstIdx = ((size_t(bid) * 16 + w) * stepsPerWarp + s) * 32 + lane;
        packed[dstIdx] = *reinterpret_cast<const uint4 *>(opW + size_t(outCol) * K + kBase);
    }
}

static const uint4 *GetOrPackSm70HyperMixDown(int dev, int rank, int worldSize, const Data &weight) {
    if (worldSize == 2 && weight.dataType == FP8_E4M3)
        return reinterpret_cast<const uint4 *>(PackSm75Fp8Projection(weight, dev, Sm70PackKind::HcDown, rank));
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const size_t mult = (worldSize == 1) ? 32 : ((worldSize == 2) ? 16 : 8);
    const Sm70WeightPackKey key{Sm70PackKind::HcDown, dev, {&weight}, {worldSize, rank}};
    return static_cast<const uint4 *>(GetSm70WeightPack(key, size_t(64) * mult * 4 * 32 * sizeof(uint4), [&](void *dst, cudaStream_t pst) {
        auto *buf = static_cast<uint4 *>(dst);
        if (worldSize == 1) PackSm70HyperMixDownLocalKernel<<<2048, 128, 0, pst>>>(orig, buf);
        else if (worldSize == 2) PackSm70HyperMixDownTp2Kernel<<<1024, 128, 0, pst>>>(orig, buf, rank);
        else PackSm70HyperMixDownKernel<<<512, 128, 0, pst>>>(orig, buf, rank);
        return cudaGetLastError() == cudaSuccess;
    }));
}

static const half *GetOrPackSm70HyperMixInject(int dev, int rank, int worldSize, const Data &weight) {
    if (worldSize == 2 && weight.dataType == FP8_E4M3)
        return reinterpret_cast<const half *>(PackSm75Fp8Projection(weight, dev, Sm70PackKind::HcInject, rank));
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const size_t perCta = (worldSize == 1) ? 512 : ((worldSize == 2) ? 256 : 128);
    const Sm70WeightPackKey key{Sm70PackKind::HcInject, dev, {&weight}, {worldSize, rank}};
    return static_cast<const half *>(GetSm70WeightPack(key, size_t(64) * perCta * sizeof(half), [&](void *dst, cudaStream_t pst) {
        auto *buf = static_cast<half *>(dst);
        if (worldSize == 1) PackSm70HyperMixInjectLocalKernel<<<64, 512, 0, pst>>>(orig, buf);
        else if (worldSize == 2) PackSm70HyperMixInjectTp2Kernel<<<64, 256, 0, pst>>>(orig, buf, rank);
        else PackSm70HyperMixInjectKernel<<<64, 128, 0, pst>>>(orig, buf, rank);
        return cudaGetLastError() == cudaSuccess;
    }));
}

static const uint4 *GetOrPackSm70HyperMixUp(int dev, int rank, int worldSize, const Data &weight) {
    if (worldSize == 2 && weight.dataType == FP8_E4M3)
        return reinterpret_cast<const uint4 *>(PackSm75Fp8Projection(weight, dev, Sm70PackKind::HcUp, rank));
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const size_t mult = (worldSize == 1) ? 32 : ((worldSize == 2) ? 16 : 8);
    const Sm70WeightPackKey key{Sm70PackKind::HcUp, dev, {&weight}, {worldSize, rank}};
    return static_cast<const uint4 *>(GetSm70WeightPack(key, size_t(64) * mult * 4 * 32 * sizeof(uint4), [&](void *dst, cudaStream_t pst) {
        auto *buf = static_cast<uint4 *>(dst);
        if (worldSize == 1) PackSm70HyperMixUpLocalKernel<<<2048, 128, 0, pst>>>(orig, buf);
        else if (worldSize == 2) PackSm70HyperMixUpTp2Kernel<<<1024, 128, 0, pst>>>(orig, buf, rank);
        else PackSm70HyperMixUpKernel<<<512, 128, 0, pst>>>(orig, buf, rank);
        return cudaGetLastError() == cudaSuccess;
    }));
}

static bool UseDirectTp2OutputProjection(int worldSize, int k) {
    return worldSize == 2 && k >= 128 && k % 128 == 0 && PreferCompactTpMemory();
}

static const uint4 *GetOrPackSm70HyperMixOutProj(int dev, const Data &weight, int K, bool *compact = nullptr) {
    if (K < 128 || (K % 128) != 0) return nullptr;
    if (weight.dataType == FP8_E4M3) {
        if (FastllmCudaRuntimeArch() != 70 || (K != 1024 && K != 2048 && K != 4096) ||
            weight.blockM != 128 || weight.blockK != 128 ||
            weight.IsRepacked || weight.scales.size() != size_t(16 * (K / 128))) return nullptr;
        const Sm70WeightPackKey key{Sm70PackKind::HcOutputFp8, dev, {&weight}, {K}};
        const size_t bytes = size_t(2048) * K;
        const size_t scaleBytes = weight.scales.size() * sizeof(float);
        return static_cast<const uint4 *>(GetSm70WeightPack(key, bytes + scaleBytes,
            [&](void *dst, cudaStream_t stream) {
                PackSm70HyperMixOutProjKernel<<<1024, 256, 0, stream>>>(
                    static_cast<const uint8_t *>(weight.cudaData), static_cast<uint4 *>(dst), K, K / 256);
                return cudaGetLastError() == cudaSuccess &&
                    cudaMemcpyAsync(static_cast<uint8_t *>(dst) + bytes, weight.scales.data(),
                                    scaleBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            }));
    }
    const auto *orig = static_cast<const half *>(weight.cudaData);
    const int stepsPerWarp = K / 128;
    const Sm70WeightPackKey key{Sm70PackKind::HcOutput, dev, {&weight}, {K}};
    const size_t bytes = size_t(64) * 16 * stepsPerWarp * 32 * sizeof(uint4);
    auto standard = [&](void *dst, cudaStream_t stream) {
        PackSm70HyperMixOutProjKernel<<<1024, 256, 0, stream>>>(orig, static_cast<uint4 *>(dst), K, stepsPerWarp);
        return cudaGetLastError() == cudaSuccess;
    };
    if (compact && K == 4096 && FastllmCudaRuntimeArch() == 89) {
        auto compress = [&](uint4 *dst, int *flag, cudaStream_t stream) {
            PackAdaHcOutput<<<1024, 64, 0, stream>>>(orig, dst, flag);
        };
        return GetAdaProjection(key, bytes, standard, compress, compact);
    }
    return static_cast<const uint4 *>(GetSm70WeightPack(key, bytes, standard));
}

// Each warp handles 64, 128 or 256 columns for TP4, TP2 or TP1.
// FP8 scales span 128 columns. Split a local stripe into two MMA sums
// and apply each scale before reducing the 16 warps.
template<int Fp8K, typename Phase>
__device__ __forceinline__ void Sm70HyperMixOutProj(
        Phase &p, const half *blockInput, const uint4 *opPacked, int rows, int outProjK) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    const int bid = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const bool validRow = rLane < rows;
    float acc[8] = {};
    if constexpr (Fp8K != 0) {
        constexpr int width = Fp8K / 16;
        constexpr int stripe = width < 128 ? width : 128;
        const auto *scales = reinterpret_cast<const float *>(opPacked + 2048 * Fp8K / 16);
        const uint4 *w = opPacked + (bid * 16 + warp) * (width / 16) * 32 + lane;
        const half *x = validRow ? blockInput + rLane * Fp8K + warp * width : nullptr;
#pragma unroll
        for (int base = 0; base < width; base += stripe) {
            const int scaleIdx = (bid >> 2) * (Fp8K / 128) + (warp * width + base) / 128;
            const float scale = __ldg(scales + scaleIdx) * 256.f;
            float part[8] = {};
#pragma unroll
            for (int k = base; k < base + stripe; k += 16) {
                const uint4 b = LoadGlobalCsU4(w + (k / 16) * 32);
                const uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(x + k)) : uint4{};
                const uint4 a1 = validRow ? __ldg(reinterpret_cast<const uint4 *>(x + k + 8)) : uint4{};
                Sm70AccumulateFp8(part, a0, make_uint2(b.x, b.y));
                Sm70AccumulateFp8(part, a1, make_uint2(b.z, b.w));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (base == 0) acc[i] = part[i] * scale;
                else acc[i] += part[i] * scale;
            }
        }
    } else {
        const int stepsPerWarp = outProjK >> 7; // K / 128
        const uint4 * __restrict__ wWarp = opPacked + (size_t(bid) * 16 + warp) * stepsPerWarp * 32 + lane;
        const half * __restrict__ xRow = validRow ? (blockInput + size_t(rLane) * outProjK + warp * stepsPerWarp * 8) : nullptr;
        if (stepsPerWarp > 0) {
            uint4 w0 = LoadGlobalCsU4(wWarp);
            uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow)) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
            for (int s = 0; s + 1 < stepsPerWarp; ++s) {
                const uint4 wN = LoadGlobalCsU4(wWarp + (s + 1) * 32);
                const uint4 aN = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + (s + 1) * 8)) : make_uint4(0, 0, 0, 0);
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                w0 = wN; a0 = aN;
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        p.oProj[warp][rr][cc] = acc[i];
    }
    __syncthreads();
    if (tid < rows * 32) {
        const int rr = tid >> 5;
        const int cc = tid & 31;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += p.oProj[w][rr][cc];
        p.blockHalf[rr][cc] = __float2half_rn(sum);
    }
    __syncthreads();
#endif
}

template <bool HasBlock, bool HasOutProj, bool HasInject, bool ArPrepushed, typename MixedOutT, bool Fp8Out = false>
__global__ __launch_bounds__(512, 1)
void Qwen4Sm70FusedHyperMixTp4Kernel(
        const float * __restrict__ hyperInput,
        const half * __restrict__ blockInput,
        const uint4 * __restrict__ opPacked,
        const float * __restrict__ prevInjection,
        const float * __restrict__ normWeight,
        const uint4 * __restrict__ wdPacked,
        const uint4 * __restrict__ wuPacked,
        const half * __restrict__ injPacked,
        float * __restrict__ residualOut,
        MixedOutT * __restrict__ mixedOut,
        float * __restrict__ injectionOut,
        Sm70HyperMixPeerBuffers sent,
        int rows, int outProjK, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;

    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..511 (16 warps!)
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int cBase = bid * 32;
    const bool validRow = (rLane < rows);

    Sm70HyperMixPeerBuffer *const wsSelf = sent.self;
    const int rank = sent.rank;
    const int seq = LoadGlobalCgS32(&wsSelf->hyperMixSeq) + 1;
    const int page = seq & 3;
    const int clearPage = (page + 2) & 3;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    auto getPeer = [&](int p) -> Sm70HyperMixPeerBuffer * { return p == 0 ? sent.p0 : (p == 1 ? sent.p1 : sent.p2); };
    auto getPeerRank = [&](int p) -> int { return (rank + 1 + p) & 3; };

    if (bid == 0 && tid == 0) {
        StoreGlobalCgS32(&wsSelf->barDpartPage[clearPage], 0);
    }
    if (bid == 0) {
        reinterpret_cast<float4 *>(wsSelf->downF32[clearPage])[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 32) {
            wsSelf->sqSum[clearPage][tid] = 0.0f;
            wsSelf->injF32[clearPage][tid >> 3][tid & 7] = 0.0f;
        }
    }

    __shared__ float sInvRms[8][4];
    __shared__ float sLocalRms[8][4];
    __shared__ float sNormW[4][32];                //  512 B: prefetched during Ex1!
    __shared__ alignas(16) float sHv[8][4][32];    // 4096 B: stays hot for Phases 1, 2 & 3!
    __shared__ alignas(16) half sXNorm[8][4][32];  // 2048 B: local-RMS normalized half x for Phase 2!
    __shared__ alignas(16) union {
        struct {
            float oProj[16][8][33];   // 16896 B (Phase 0 only, bank-conflict-free!)
            half blockHalf[8][32];    //   512 B
            uint4 ex1Buf[4][32];      //  2048 B (0..2 peers, 3 local)
        } p0;                         // 19456 B
        struct {
            uint4 ex1Buf[4][32];      //  2048 B (0..2 peers, 3 local)
            float downPart[4][8][65]; //  8320 B (bank-conflict-free!)
        } p2;                         // 10368 B
        struct {
            alignas(16) half sendRow[72]; // 144 B (9 uint4: 64 down + 1 f32 inj)
        } p25;
        struct {
            alignas(16) half lowRank[8][256]; // 4096 B
            float upPart[8][8][34];           // 8704 B (bank-conflict-free float2 stores!)
            alignas(16) half outHalf[8][8];   //  128 B
            alignas(16) float outFloat[8][8]; //  256 B
        } p3;                         // 13184 B
    } smem;

    if constexpr (HasBlock && HasOutProj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        Sm70HyperMixOutProj<Fp8Out ? 1024 : 0>(smem.p0, blockInput, opPacked, rows, outProjK);
#else
        const int stepsPerWarp = outProjK >> 7; // K / 128
        const uint4 * __restrict__ wWarp = opPacked + (size_t(bid) * 16 + warp) * stepsPerWarp * 32 + lane;
        const half * __restrict__ xRow = validRow ? (blockInput + size_t(rLane) * outProjK + warp * stepsPerWarp * 8) : nullptr;
        float acc[8] = {};
        if (stepsPerWarp > 0) {
            uint4 w0 = LoadGlobalCsU4(wWarp);
            uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow)) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
            for (int s = 0; s + 1 < stepsPerWarp; ++s) {
                const uint4 wN = LoadGlobalCsU4(wWarp + (s + 1) * 32);
                const uint4 aN = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + (s + 1) * 8)) : make_uint4(0, 0, 0, 0);
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                w0 = wN; a0 = aN;
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p0.oProj[warp][rr][cc] = acc[i];
        }
        __syncthreads();
        if (tid < rows * 32) {
            const int rr = tid >> 5;
            const int cc = tid & 31;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) sum += smem.p0.oProj[w][rr][cc];
            smem.p0.blockHalf[rr][cc] = __float2half_rn(sum);
        }
        __syncthreads();
#endif
    }

    // ------------------------------------------------------------------------
    // Phase 1: 16B uint4 Sentinel Ex1 + Simultaneous 1.00 MiB wd + hyperInput Prefetch!
    // ------------------------------------------------------------------------
    if constexpr (HasBlock) {
        if constexpr (!ArPrepushed) {
            if (warp < 3) {
                const int rr = lane >> 2;
                const int v4 = lane & 3;
                if (rr < rows) {
                    uint4 v;
                    if constexpr (HasOutProj) {
                        v = reinterpret_cast<const uint4 *>(smem.p0.blockHalf[rr])[v4];
                    } else {
                        v = reinterpret_cast<const uint4 *>(blockInput + size_t(rr) * kHidden + cBase)[v4];
                    }
                    if (warp == 0) {
                        if constexpr (HasOutProj) smem.p0.ex1Buf[3][lane] = v;
                        else smem.p2.ex1Buf[3][lane] = v;
                    }
                    const int pr = getPeerRank(warp);
                    const int mySlot = (rank < pr) ? rank : (rank - 1);
                    StoreGlobalWtU4(&getPeer(warp)->arSent[page][mySlot][bid][lane], v);
                }
            }
        } else {
            if (warp == 0) {
                const int rr = lane >> 2;
                const int v4 = lane & 3;
                if (rr < rows) {
                    smem.p2.ex1Buf[3][lane] =
                        reinterpret_cast<const uint4 *>(blockInput + size_t(rr) * kHidden + cBase)[v4];
                }
            }
        }
    }

    // PREFETCH 1.00 MiB OF COALESCED wd (warps 0..7) ONLY! wu (1.00 MiB) is overlapped behind Ex2 NVLink!
    uint4 wPref0, wPref1, wPref2, wPref3;
    if (warp < 8) {
        const uint4 * __restrict__ wdBase = wdPacked + ((size_t(bid) * 8 + warp) * 4) * 32 + lane;
        wPref0 = LoadGlobalCsU4(wdBase + 0 * 32);
        wPref1 = LoadGlobalCsU4(wdBase + 1 * 32);
        wPref2 = LoadGlobalCsU4(wdBase + 2 * 32);
        wPref3 = LoadGlobalCsU4(wdBase + 3 * 32);
    }

    // Overlap hyperInput float4 load (warps 8..15) + normWeight (warps 3..6) with Ex1 NVLink polling (warps 0..2)!
    float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp >= 8 && (warp - 8) < rows) {
        const int rr = warp - 8;
        const int g = lane >> 3;
        const int v4 = lane & 7;
        const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
        hv = *reinterpret_cast<const float4 *>(hyperInput + off);
    } else if (warp >= 3 && warp < 7) {
        const int g = warp - 3;
        sNormW[g][lane] = __ldg(normWeight + g * kHidden + cBase + lane);
    }

    if constexpr (HasBlock) {
        if (warp < 3) {
            const int rr = lane >> 2;
            if (rr < rows) {
                uint4 *slot = &wsSelf->arSent[page][warp][bid][lane];
                uint4 v;
                do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
                StoreGlobalCgU4(slot, kSent);
                if constexpr (HasOutProj) smem.p0.ex1Buf[warp][lane] = v;
                else smem.p2.ex1Buf[warp][lane] = v;
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    // Parallel 8-warp Ex1 FP32 sum + vectorized float4 HyperCombine + local-RMS sXNorm.
    if (warp >= 8 && (warp - 8) < rows) {
        const int rr = warp - 8;
        const int g = lane >> 3;
        const int v4 = lane & 7;
        if constexpr (HasBlock) {
            const float inj = prevInjection[rr * 4 + g];
            const auto &eb = HasOutProj ? smem.p0.ex1Buf : smem.p2.ex1Buf;
            const half2 *b0 = reinterpret_cast<const half2 *>(&eb[3][rr * 4]) + v4 * 2;
            const half2 *b1 = reinterpret_cast<const half2 *>(&eb[0][rr * 4]) + v4 * 2;
            const half2 *b2 = reinterpret_cast<const half2 *>(&eb[1][rr * 4]) + v4 * 2;
            const half2 *b3 = reinterpret_cast<const half2 *>(&eb[2][rr * 4]) + v4 * 2;
            const float2 a0 = __half22float2(b0[0]), a1 = __half22float2(b1[0]);
            const float2 a2 = __half22float2(b2[0]), a3 = __half22float2(b3[0]);
            const float2 c0 = __half22float2(b0[1]), c1 = __half22float2(b1[1]);
            const float2 c2 = __half22float2(b2[1]), c3 = __half22float2(b3[1]);
            hv.x = fmaf((a0.x + a1.x) + (a2.x + a3.x), inj, hv.x);
            hv.y = fmaf((a0.y + a1.y) + (a2.y + a3.y), inj, hv.y);
            hv.z = fmaf((c0.x + c1.x) + (c2.x + c3.x), inj, hv.z);
            hv.w = fmaf((c0.y + c1.y) + (c2.y + c3.y), inj, hv.w);
        }
        *reinterpret_cast<float4 *>(&sHv[rr][g][v4 * 4]) = hv;
        float sq = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float localRmsSq = sq * (1.0f / 32.0f) + eps;
        const float invL = rsqrtf(localRmsSq);
        if (v4 == 0) {
            atomicAdd(&wsSelf->sqSum[page][rr * 4 + g], sq);
            sLocalRms[rr][g] = localRmsSq * invL;
        }
        const float4 nw = *reinterpret_cast<const float4 *>(&sNormW[g][v4 * 4]);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 0]) =
            __floats2half2_rn(hv.x * invL * nw.x, hv.y * invL * nw.y);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 2]) =
            __floats2half2_rn(hv.z * invL * nw.z, hv.w * invL * nw.w);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 2: 8-warp coalesced wd MMA + 4-stream factored inject.
    // ------------------------------------------------------------------------
    if (warp < 8) {
        const int tileD = warp >> 2;
        const int stream = warp & 3;
        const uint4 wdArr[4] = {wPref0, wPref1, wPref2, wPref3};
        float acc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&sXNorm[rLane][stream][st * 8]);
            fp16_mma884::Mma884(acc, a.x, a.y, wdArr[st].x, wdArr[st].y);
            fp16_mma884::Mma884(acc, a.z, a.w, wdArr[st].z, wdArr[st].w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p2.downPart[stream][rr][tileD * 32 + cc] = acc[i];
        }
    } else if constexpr (HasInject) {
        // Warps 8..15: 8-way parallel sharded inject per stream (factored RMS)!
        const int rr = warp - 8;
        if (rr < rows) {
            const half * __restrict__ iwBase = injPacked + size_t(bid) * 128;
            float s0 = __half2float(sXNorm[rr][0][lane]) * __half2float(__ldg(iwBase + 0 * 32 + lane));
            float s1 = __half2float(sXNorm[rr][1][lane]) * __half2float(__ldg(iwBase + 1 * 32 + lane));
            float s2 = __half2float(sXNorm[rr][2][lane]) * __half2float(__ldg(iwBase + 2 * 32 + lane));
            float s3 = __half2float(sXNorm[rr][3][lane]) * __half2float(__ldg(iwBase + 3 * 32 + lane));
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, d);
                s1 += __shfl_xor_sync(0xffffffffu, s1, d);
                s2 += __shfl_xor_sync(0xffffffffu, s2, d);
                s3 += __shfl_xor_sync(0xffffffffu, s3, d);
            }
            if (lane == 0) {
                atomicAdd(&wsSelf->injF32[page][0][rr], s0 * sLocalRms[rr][0]);
                atomicAdd(&wsSelf->injF32[page][1][rr], s1 * sLocalRms[rr][1]);
                atomicAdd(&wsSelf->injF32[page][2][rr], s2 * sLocalRms[rr][2]);
                atomicAdd(&wsSelf->injF32[page][3][rr], s3 * sLocalRms[rr][3]);
            }
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if (warp >= 8) {
        const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 8 + (warp - 8)) * 4) * 32 + lane;
        wPref0 = LoadGlobalCsU4(wuBase + 0 * 32);
        wPref1 = LoadGlobalCsU4(wuBase + 1 * 32);
        wPref2 = LoadGlobalCsU4(wuBase + 2 * 32);
        wPref3 = LoadGlobalCsU4(wuBase + 3 * 32);
    }
#endif

    // Hardware 32-bit FP32 atomicAdd into downF32[page].
    if (tid < rows * 64) {
        const int rr = tid >> 6;
        const int col = tid & 63;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            atomicAdd(&wsSelf->downF32[page][g][rr][col], smem.p2.downPart[g][rr][col] * sLocalRms[rr][g]);
        }
    }
    __syncthreads();

    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&wsSelf->barDpartPage[page], 1);
    }

    // Phase 2.5: Zero-Copy Direct loraDirect push + Off-Critical-Path HasInject + bid==0 8-warp Ex2 poll!
    if (bid < rows) {
        const int rr = bid;
        if (tid == 0) {
            while (LoadGlobalCgS32(&wsSelf->barDpartPage[page]) < 64) {}
        }
        __syncthreads();

        if (tid < 64) {
            const float i0 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
            const float i1 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
            const float i2 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
            const float i3 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
            const float tot =
                (LoadGlobalCgF32Early(&wsSelf->downF32[page][0][rr][tid]) * i0 +
                 LoadGlobalCgF32Early(&wsSelf->downF32[page][1][rr][tid]) * i1) +
                (LoadGlobalCgF32Early(&wsSelf->downF32[page][2][rr][tid]) * i2 +
                 LoadGlobalCgF32Early(&wsSelf->downF32[page][3][rr][tid]) * i3);
            half sh;
            if constexpr (HasInject) {
                const float sc = __half2float(__float2half_rn(tot)) * 0.25f;
                sh = __float2half_rz(sc / (1.0f + __expf(-sc)));
            } else {
                const float sc = tot * 0.25f;
                sh = __float2half_rn(sc / (1.0f + __expf(-sc)));
            }
            smem.p25.sendRow[tid] = sh;
        } else if constexpr (HasInject) {
            if (tid == 64) {
                const float i0 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
                const float i1 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
                const float i2 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
                const float i3 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
                const float iv =
                    (LoadGlobalCgF32Early(&wsSelf->injF32[page][0][rr]) * i0 +
                     LoadGlobalCgF32Early(&wsSelf->injF32[page][1][rr]) * i1) +
                    (LoadGlobalCgF32Early(&wsSelf->injF32[page][2][rr]) * i2 +
                     LoadGlobalCgF32Early(&wsSelf->injF32[page][3][rr]) * i3);
                const float scaled = __half2float(__float2half_rn(iv)) * 0.25f;
                const float injVal = (1.0f / (1.0f + __expf(-scaled))) * 2.0f;
                injectionOut[rr * 4 + rank] = injVal;
                reinterpret_cast<uint4 *>(smem.p25.sendRow)[8] =
                    make_uint4(__float_as_uint(injVal), 0u, 0u, 0u);
            }
        }
        __syncthreads();
        // Warps 0..3 push directly into peers' & self's loraDirect.
        if (warp < 4) {
            if (lane < 8) {
                const uint4 v = reinterpret_cast<const uint4 *>(smem.p25.sendRow)[lane];
                Sm70HyperMixPeerBuffer *dstRing = (warp == 3) ? wsSelf : getPeer(warp);
                StoreGlobalWtU4(&dstRing->loraDirect[page][rr][rank * 8 + lane], v);
            } else if constexpr (HasInject) {
                if (warp < 3 && lane == 8) {
                    const uint4 iv = reinterpret_cast<const uint4 *>(smem.p25.sendRow)[8];
                    StoreGlobalWtU4(&getPeer(warp)->injDirect[page][rank][rr], iv);
                }
            }
        }
    }

    // Other targets prefetch during the peer exchange. Volta started the reads before reduction.
    if (bid == 0) {
        if (warp < 8) {
            uint4 lv = make_uint4(0u, 0u, 0u, 0u);
            if (warp < rows) {
                uint4 *lp = &wsSelf->loraDirect[page][warp][lane];
                do { lv = LoadGlobalCvU4(lp); } while (IsHyperMixSentU4(lv));
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (tid == 0) {
                StoreGlobalCgS32(&wsSelf->loraDoneSeq, seq);
                StoreGlobalCgS32(&wsSelf->hyperMixSeq, seq);
            }
            if (warp < rows) {
                reinterpret_cast<uint4 *>(smem.p3.lowRank[warp])[lane] = lv;
            }
            if (tid < rows * 4) {
                const float v = LoadGlobalCgF32Early(&wsSelf->sqSum[page][tid]);
                sInvRms[tid >> 2][tid & 3] = rsqrtf(v * (1.0f / float(kHidden)) + eps);
            }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 700
        } else {
            const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 8 + (warp - 8)) * 4) * 32 + lane;
            wPref0 = LoadGlobalCsU4(wuBase + 0 * 32);
            wPref1 = LoadGlobalCsU4(wuBase + 1 * 32);
            wPref2 = LoadGlobalCsU4(wuBase + 2 * 32);
            wPref3 = LoadGlobalCsU4(wuBase + 3 * 32);
#endif
        }
        __syncthreads();
    } else {
        if (warp >= 8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 700
            const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 8 + (warp - 8)) * 4) * 32 + lane;
            wPref0 = LoadGlobalCsU4(wuBase + 0 * 32);
            wPref1 = LoadGlobalCsU4(wuBase + 1 * 32);
            wPref2 = LoadGlobalCsU4(wuBase + 2 * 32);
            wPref3 = LoadGlobalCsU4(wuBase + 3 * 32);
#endif
        } else {
            if (tid == 0) {
                while (LoadGlobalCgS32(&wsSelf->loraDoneSeq) < seq) {}
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int rLd = (warp + bid) & 7;
            const int cLd = (lane + (bid << 3)) & 31;
            if (rLd < rows) {
                reinterpret_cast<uint4 *>(smem.p3.lowRank[rLd])[cLd] =
                    LoadGlobalCgU4(&wsSelf->loraDirect[page][rLd][cLd]);
            }
            if (tid < rows * 4) {
                const float v = LoadGlobalCgF32Early(&wsSelf->sqSum[page][tid]);
                sInvRms[tid >> 2][tid & 3] = rsqrtf(v * (1.0f / float(kHidden)) + eps);
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Phase 3: 8-warp coalesced wu MMA (ALREADY in regs!) + bank-free float2 stores + 3-warp Ex3!
    // ------------------------------------------------------------------------
    if (warp >= 8) {
        const int wu = warp - 8;
        const uint4 wuArr[4] = {wPref0, wPref1, wPref2, wPref3};
        float uAcc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[rLane][wu * 32 + st * 8]);
            fp16_mma884::Mma884(uAcc, a.x, a.y, wuArr[st].x, wuArr[st].y);
            fp16_mma884::Mma884(uAcc, a.z, a.w, wuArr[st].z, wuArr[st].w);
        }
        const int rwEv = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rwOd = rwEv | 2;
        const int cLo = (qp << 3) + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2 *>(&smem.p3.upPart[wu][rwEv][cLo])     = make_float2(uAcc[0], uAcc[1]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[wu][rwOd][cLo])     = make_float2(uAcc[2], uAcc[3]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[wu][rwEv][cLo + 4]) = make_float2(uAcc[4], uAcc[5]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[wu][rwOd][cLo + 4]) = make_float2(uAcc[6], uAcc[7]);
    }
    __syncthreads();

    // 4-stream parallel gate-mix + bar.sync 1, 256 + 3-warp independent Ex3 (warps 0..7)
    // overlapped with residualOut write (warps 8..15, ZERO wait for residualOut before Ex3 push!)
    if (warp < 8) {
        if (warp < rows) {
            const int rr = warp;
            const int gg = lane >> 3;  // 0..3
            const int lc = lane & 7;   // 0..7
            const float rawLogit =
                ((smem.p3.upPart[0][rr][lane] + smem.p3.upPart[1][rr][lane]) +
                 (smem.p3.upPart[2][rr][lane] + smem.p3.upPart[3][rr][lane])) +
                ((smem.p3.upPart[4][rr][lane] + smem.p3.upPart[5][rr][lane]) +
                 (smem.p3.upPart[6][rr][lane] + smem.p3.upPart[7][rr][lane]));
            const float logit = __half2float(__float2half_rn(rawLogit));
            const float gate = 1.0f / (1.0f + __expf(-logit));
            const float nv = sHv[rr][gg][rank * 8 + lc] * sInvRms[rr][gg] * sNormW[gg][rank * 8 + lc];
            float term = __fmul_rn(nv, gate);
            term += __shfl_xor_sync(0xffffffffu, term, 8);
            term += __shfl_xor_sync(0xffffffffu, term, 16);
            if (gg == 0) {
                const float outVal = term * 0.25f;
                if constexpr (std::is_same_v<MixedOutT, half>) {
                    smem.p3.outHalf[rr][lc] = __float2half_rz(outVal);
                } else {
                    smem.p3.outFloat[rr][lc] = outVal;
                }
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");

        // 3 dedicated warps (1 per peer!) for independent Ex3 push + poll + in-place clear!
        if (warp < 3) {
            const int pIdx = warp;
            const int pr = getPeerRank(pIdx);
            const int mySlot = (rank < pr) ? rank : (rank - 1);
            const int peerRank = (pIdx < rank) ? pIdx : (pIdx + 1);
            Sm70HyperMixPeerBuffer *peer = getPeer(pIdx);
            if constexpr (std::is_same_v<MixedOutT, half>) {
                if (lane < rows) {
                    const int rr = lane;
                    const uint4 v = *reinterpret_cast<const uint4 *>(smem.p3.outHalf[rr]);
                    StoreGlobalWtU4(&peer->hbSent[page][mySlot][bid][rr], v);
                    uint4 *dstRow = reinterpret_cast<uint4 *>(mixedOut + size_t(rr) * kHidden + cBase);
                    if (pIdx == 0) dstRow[rank] = v;
                    uint4 *slot = &wsSelf->hbSent[page][pIdx][bid][rr];
                    uint4 rv;
                    do { rv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(rv));
                    StoreGlobalCgU4(slot, kSent);
                    dstRow[peerRank] = rv;
                }
            } else {
                if (lane < 2 * rows) {
                    const int rr = lane >> 1;
                    const int v2 = lane & 1;
                    const uint4 v = reinterpret_cast<const uint4 *>(smem.p3.outFloat[rr])[v2];
                    StoreGlobalWtU4(&peer->hbSent[page][mySlot][bid][lane], v);
                    uint4 *dstRow = reinterpret_cast<uint4 *>(mixedOut + size_t(rr) * kHidden + cBase);
                    if (pIdx == 0) dstRow[rank * 2 + v2] = v;
                    uint4 *slot = &wsSelf->hbSent[page][pIdx][bid][lane];
                    uint4 rv;
                    do { rv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(rv));
                    StoreGlobalCgU4(slot, kSent);
                    dstRow[peerRank * 2 + v2] = rv;
                }
            }
        }
    } else {
        if constexpr (HasBlock) {
            if ((warp - 8) < rows) {
                const int rr = warp - 8;
                const int g = lane >> 3;
                const int v4 = lane & 7;
                const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
                *reinterpret_cast<float4 *>(residualOut + off) = hv;
            }
        }
        // Clear 4 uint4/CTA of loraDirect[clearPage] (total 256 uint4 = all 8 rows x 4 ranks) completely hidden behind Ex3!
        if (warp == 15 && lane < 4) {
            const int idx4 = bid * 4 + lane;
            StoreGlobalCgU4(&wsSelf->loraDirect[clearPage][idx4 >> 5][idx4 & 31], kSent);
        }
        // Off-critical-path HasInject peer receive + in-place clear completely hidden behind Ex3!
        if constexpr (HasInject) {
            if (bid < rows && warp == 14 && lane < 3) {
                const int peerRank = (lane < rank) ? lane : (lane + 1);
                uint4 *slot = &wsSelf->injDirect[page][peerRank][bid];
                uint4 iv;
                do { iv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(iv));
                StoreGlobalCgU4(slot, kSent);
                injectionOut[bid * 4 + peerRank] = __uint_as_float(iv.x);
            }
        }
    }
#endif
}

// Eight CTAs per row. Each CTA folds 1/8 of the down columns, preserving
// the same FP32 reduction tree for a single token and an eight-row verify.
struct HyperMixFold {
    float sum[8][128];
    float inv[4];
    float inj[4][4];
    alignas(16) half out[32];
    float injection[4];
};

template <int Width, bool Inject>
__device__ __forceinline__ void OrderedHyperMixFold(
        const HyperMixPartials<Width> *parts, HyperMixFold &fold, float *sqOut,
        float *injOut, int rr, int tile, int rank, float eps) {
    static_assert(Width == 128 || Width == 256);
    constexpr int N = Width / 8;
    constexpr int Count = N * 4;
    constexpr int Lanes = 512 / Count;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int cell = tid % Count;
    const int group = tid / Count;
    const int col = tile * N + cell % N;
    const int g = cell / N;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; i += Lanes)
        sum += LoadGlobalCgF32Early(&parts->down[rr][i + group][g][col]);
    fold.sum[group][cell] = sum;
    if (warp < 4) {
        const float *x = &parts->sq[rr][warp][lane];
        float v = LoadGlobalCgF32Early(x) + LoadGlobalCgF32Early(x + 32);
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
        if (lane == 0) {
            fold.inv[warp] = rsqrtf(v * (1.0f / 2048.0f) + eps);
            if (tile == 0) sqOut[rr * 4 + warp] = v;
        }
    }
    if constexpr (Inject) {
        if (tile == 0) {
            for (int k = warp; k < Width / 16; k += 16) {
                const float *x = &parts->inj[rr][k >> 2][k & 3][lane];
                float v = LoadGlobalCgF32Early(x) + LoadGlobalCgF32Early(x + 32);
#pragma unroll
                for (int i = 16; i > 0; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
                if (lane == 0) fold.inj[k >> 2][k & 3] = v;
            }
        }
    }
    __syncthreads();
    if (tid < Count) {
        float v = fold.sum[0][tid];
#pragma unroll
        for (int i = 1; i < Lanes; ++i) v += fold.sum[i][tid];
        fold.sum[0][tid] = v * fold.inv[tid / N];
    }
    __syncthreads();
    if (tid < N) {
        const float *x = fold.sum[0] + tid;
        float v = (x[0] + x[N]) + (x[2 * N] + x[3 * N]);
        if constexpr (Inject) v = __half2float(__float2half_rn(v));
        v *= 0.25f;
        const float act = v / (1.0f + __expf(-v));
        fold.out[tid] = Inject ? __float2half_rz(act) : __float2half_rn(act);
    }
    if constexpr (Inject) {
        if (tile == 0 && tid < Width / 64) {
            const float *x = fold.inj[tid];
            const float v = (x[0] * fold.inv[0] + x[1] * fold.inv[1]) +
                            (x[2] * fold.inv[2] + x[3] * fold.inv[3]);
            const float sc = __half2float(__float2half_rn(v)) * 0.25f;
            const float inj = (1.0f / (1.0f + __expf(-sc))) * 2.0f;
            fold.injection[tid] = inj;
            injOut[rr * 4 + rank * (Width / 64) + tid] = inj;
        }
    }
    __syncthreads();
}

template <bool HasBlock, bool HasOutProj, bool HasInject, bool ArPrepushed, typename MixedOutT, bool Ordered,
          bool DirectOutput, bool Fp8Out = false>
__global__ __launch_bounds__(512, 1)
void Qwen4Sm70FusedHyperMixTp2Kernel(
        const float * __restrict__ hyperInput,
        const half * __restrict__ blockInput,
        const uint4 * __restrict__ opWeight,
        const float * __restrict__ prevInjection,
        const float * __restrict__ normWeight,
        const uint4 * __restrict__ wdPacked,
        const uint4 * __restrict__ wuPacked,
        const half * __restrict__ injPacked,
        float * __restrict__ residualOut,
        MixedOutT * __restrict__ mixedOut,
        float * __restrict__ injectionOut,
        Sm70HyperMixPeerBuffers sent,
        int rows, int outProjK, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;

    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..511 (16 warps)
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int cBase = bid * 32;
    const bool validRow = (rLane < rows);

    Sm70HyperMixPeerBuffer *const wsSelf = sent.self;
    Sm70HyperMixPeerBuffer *const peer = sent.p0;
    const int rank = sent.rank;         // 0 or 1
    const int peerRank = rank ^ 1;      // 1 or 0
    const int seq = LoadGlobalCgS32(&wsSelf->hyperMixSeq) + 1;
    const int page = seq & 3;
    const int clearPage = (page + 2) & 3;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);

    if (bid == 0 && tid == 0) {
        StoreGlobalCgS32(&wsSelf->barDpartPage[clearPage], 0);
    }
    if (!Ordered && bid == 0) {
        for (int i = tid; i < 1024; i += 512) {
            reinterpret_cast<float4 *>(wsSelf->downF32Tp2[clearPage])[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (tid < 32) wsSelf->sqSum[clearPage][tid] = 0.0f;
        if (tid < 64) {
            wsSelf->injF32Tp2[clearPage][tid >> 5][(tid >> 3) & 3][tid & 7] = 0.0f;
        }
    }

    __shared__ float sInvRms[8][4];
    __shared__ float sLocalRms[8][4];
    __shared__ float sNormW[4][32];
    __shared__ alignas(16) float sHv[8][4][32];
    __shared__ alignas(16) half sXNorm[8][4][32];
    __shared__ alignas(16) union {
        struct {
            float oProj[16][8][33];   // 16896 B
            half blockHalf[8][32];    //   512 B
            uint4 ex1Buf[2][32];      //  1024 B (0 peer, 1 local)
        } p0;                         // 18432 B
        struct {
            uint4 ex1Buf[2][32];      //  1024 B
            float downPart[4][8][129];// 16512 B
        } p2;                         // 17536 B
        struct {
            alignas(16) half sendRow[128]; // 256 B (16 uint4)
            alignas(16) float injVals[4];  //  16 B
        } p25;
        struct {
            alignas(16) half lowRank[8][256]; //  4096 B
            float upPart[8][8][66];           // 16896 B
            alignas(16) half outHalf[8][16];  //   256 B
            alignas(16) float outFloat[8][16];//   512 B
        } p3;                                 // 21760 B
    } smem;

    // Phase 0: FP16 o_proj. Low-memory TP2 reads the original matrix with
    // exactly the same (output channel, K) mapping as the packer.
    if constexpr (HasBlock && HasOutProj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        Sm70HyperMixOutProj<Fp8Out ? 2048 : 0>(smem.p0, blockInput, opWeight, rows, outProjK);
#else
        const int stepsPerWarp = outProjK >> 7;
        const uint4 * __restrict__ wWarp = DirectOutput ?
            opWeight + size_t(cBase + qp * 8 + rLane) * (outProjK / 8) + warp * stepsPerWarp :
            opWeight + (size_t(bid) * 16 + warp) * stepsPerWarp * 32 + lane;
        const half * __restrict__ xRow = validRow ? (blockInput + size_t(rLane) * outProjK + warp * stepsPerWarp * 8) : nullptr;
        float acc[8] = {};
        if (stepsPerWarp > 0) {
            uint4 w0 = DirectOutput ? __ldg(wWarp) : LoadGlobalCsU4(wWarp);
            uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow)) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
            for (int s = 0; s + 1 < stepsPerWarp; ++s) {
                const uint4 wN = DirectOutput ? __ldg(wWarp + s + 1) : LoadGlobalCsU4(wWarp + (s + 1) * 32);
                const uint4 aN = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + (s + 1) * 8)) : make_uint4(0, 0, 0, 0);
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                w0 = wN; a0 = aN;
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p0.oProj[warp][rr][cc] = acc[i];
        }
        __syncthreads();
        if (tid < rows * 32) {
            const int rr = tid >> 5;
            const int cc = tid & 31;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) sum += smem.p0.oProj[w][rr][cc];
            smem.p0.blockHalf[rr][cc] = __float2half_rn(sum);
        }
        __syncthreads();
#endif
    }

    // Phase 1: 1-peer Ex1 + hyperInput + normWeight overlap
    if constexpr (HasBlock) {
        if (warp == 0) {
            const int rr = lane >> 2;
            const int v4 = lane & 3;
            if (rr < rows) {
                uint4 v;
                if constexpr (HasOutProj) {
                    v = reinterpret_cast<const uint4 *>(smem.p0.blockHalf[rr])[v4];
                    smem.p0.ex1Buf[1][lane] = v;
                } else {
                    v = reinterpret_cast<const uint4 *>(blockInput + size_t(rr) * kHidden + cBase)[v4];
                    smem.p2.ex1Buf[1][lane] = v;
                }
                if constexpr (!ArPrepushed) {
                    StoreGlobalWtU4(&peer->arSent[page][0][bid][lane], v);
                }
            }
        }
    }

    float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp >= 8 && (warp - 8) < rows) {
        const int rr = warp - 8;
        const int g = lane >> 3;
        const int v4 = lane & 7;
        const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
        hv = *reinterpret_cast<const float4 *>(hyperInput + off);
    } else if (warp >= 3 && warp < 7) {
        const int g = warp - 3;
        sNormW[g][lane] = __ldg(normWeight + g * kHidden + cBase + lane);
    }

    if constexpr (HasBlock) {
        if (warp == 0) {
            const int rr = lane >> 2;
            if (rr < rows) {
                uint4 *slot = &wsSelf->arSent[page][0][bid][lane];
                uint4 v;
                do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
                StoreGlobalCgU4(slot, kSent);
                if constexpr (HasOutProj) smem.p0.ex1Buf[0][lane] = v;
                else smem.p2.ex1Buf[0][lane] = v;
            }
        }
    }
    __syncthreads();

    if (warp >= 8 && (warp - 8) < rows) {
        const int rr = warp - 8;
        const int g = lane >> 3;
        const int v4 = lane & 7;
        if constexpr (HasBlock) {
            const float inj = prevInjection[rr * 4 + g];
            const auto &eb = HasOutProj ? smem.p0.ex1Buf : smem.p2.ex1Buf;
            const half2 *b0 = reinterpret_cast<const half2 *>(&eb[1][rr * 4]) + v4 * 2;
            const half2 *b1 = reinterpret_cast<const half2 *>(&eb[0][rr * 4]) + v4 * 2;
            const float2 a0 = __half22float2(b0[0]), a1 = __half22float2(b1[0]);
            const float2 c0 = __half22float2(b0[1]), c1 = __half22float2(b1[1]);
            hv.x = fmaf(a0.x + a1.x, inj, hv.x);
            hv.y = fmaf(a0.y + a1.y, inj, hv.y);
            hv.z = fmaf(c0.x + c1.x, inj, hv.z);
            hv.w = fmaf(c0.y + c1.y, inj, hv.w);
        }
        *reinterpret_cast<float4 *>(&sHv[rr][g][v4 * 4]) = hv;
        float sq = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float localRmsSq = sq * (1.0f / 32.0f) + eps;
        const float invL = rsqrtf(localRmsSq);
        if (v4 == 0) {
            if constexpr (Ordered) {
                static_cast<Sm70HyperMixPeerBufferOrdered *>(wsSelf)->partial.sq[rr][g][bid] = sq;
            } else {
                atomicAdd(&wsSelf->sqSum[page][rr * 4 + g], sq);
            }
            sLocalRms[rr][g] = localRmsSq * invL;
        }
        const float4 nw = *reinterpret_cast<const float4 *>(&sNormW[g][v4 * 4]);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 0]) =
            __floats2half2_rn(hv.x * invL * nw.x, hv.y * invL * nw.y);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 2]) =
            __floats2half2_rn(hv.z * invL * nw.z, hv.w * invL * nw.w);
    }
    __syncthreads();

    // Phase 2: All 16 warps compute 128 local down cols (4 tiles x 4 streams), issuing all 4 HBM loads upfront
    {
        const int tileD = warp >> 2;
        const int stream = warp & 3;
        const uint4 * __restrict__ wdBase = wdPacked + ((size_t(bid) * 16 + warp) * 4) * 32 + lane;
        const uint4 wd0 = LoadGlobalCsU4(wdBase + 0 * 32);
        const uint4 wd1 = LoadGlobalCsU4(wdBase + 1 * 32);
        const uint4 wd2 = LoadGlobalCsU4(wdBase + 2 * 32);
        const uint4 wd3 = LoadGlobalCsU4(wdBase + 3 * 32);
        const uint4 wdArr[4] = {wd0, wd1, wd2, wd3};
        float acc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&sXNorm[rLane][stream][st * 8]);
            fp16_mma884::Mma884(acc, a.x, a.y, wdArr[st].x, wdArr[st].y);
            fp16_mma884::Mma884(acc, a.z, a.w, wdArr[st].z, wdArr[st].w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p2.downPart[stream][rr][tileD * 32 + cc] = acc[i];
        }
    }
    __syncthreads();

    for (int i = tid; i < rows * 128; i += 512) {
        const int rr = i >> 7;
        const int col = i & 127;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if constexpr (Ordered) {
                auto &part = static_cast<Sm70HyperMixPeerBufferOrdered *>(wsSelf)->partial.down[rr][bid][g];
                part[col] = smem.p2.downPart[g][rr][col] * sLocalRms[rr][g];
            } else {
                atomicAdd(&wsSelf->downF32Tp2[page][g][rr][col], smem.p2.downPart[g][rr][col] * sLocalRms[rr][g]);
            }
        }
    }
    if constexpr (HasInject) {
        if (warp >= 8 && (warp - 8) < rows) {
            const int rr = warp - 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const half * __restrict__ iwBase = injPacked + size_t(bid) * 256 + j * 128;
                float s0 = __half2float(sXNorm[rr][0][lane]) * __half2float(__ldg(iwBase + 0 * 32 + lane));
                float s1 = __half2float(sXNorm[rr][1][lane]) * __half2float(__ldg(iwBase + 1 * 32 + lane));
                float s2 = __half2float(sXNorm[rr][2][lane]) * __half2float(__ldg(iwBase + 2 * 32 + lane));
                float s3 = __half2float(sXNorm[rr][3][lane]) * __half2float(__ldg(iwBase + 3 * 32 + lane));
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, d);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, d);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, d);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, d);
                }
                if (lane == 0) {
                    if constexpr (Ordered) {
                        auto &inj = static_cast<Sm70HyperMixPeerBufferOrdered *>(wsSelf)->partial.inj[rr][j];
                        inj[0][bid] = s0 * sLocalRms[rr][0];
                        inj[1][bid] = s1 * sLocalRms[rr][1];
                        inj[2][bid] = s2 * sLocalRms[rr][2];
                        inj[3][bid] = s3 * sLocalRms[rr][3];
                    } else {
                        atomicAdd(&wsSelf->injF32Tp2[page][j][0][rr], s0 * sLocalRms[rr][0]);
                        atomicAdd(&wsSelf->injF32Tp2[page][j][1][rr], s1 * sLocalRms[rr][1]);
                        atomicAdd(&wsSelf->injF32Tp2[page][j][2][rr], s2 * sLocalRms[rr][2]);
                        atomicAdd(&wsSelf->injF32Tp2[page][j][3][rr], s3 * sLocalRms[rr][3]);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&wsSelf->barDpartPage[page], 1);
    }

    if constexpr (Ordered) {
        __shared__ HyperMixFold fold;
        const auto &partials = static_cast<Sm70HyperMixPeerBufferOrdered *>(wsSelf)->partial;
        const int outRow = bid & 7;
        const int outTile = bid >> 3;
        if (outRow < rows) {
            if (tid == 0) {
                while (LoadGlobalCgS32(&wsSelf->barDpartPage[page]) < 64) {}
            }
            __syncthreads();
            OrderedHyperMixFold<128, HasInject>(&partials, fold, wsSelf->sqSum[page],
                                             injectionOut, outRow, outTile, rank, eps);

            if (warp < 2 && lane < 2) {
                const uint4 v = reinterpret_cast<const uint4 *>(fold.out)[lane];
                Sm70HyperMixPeerBuffer *dst = warp ? wsSelf : peer;
                StoreGlobalWtU4(&dst->loraDirect[page][outRow][rank * 16 + outTile * 2 + lane], v);
            }
            if constexpr (HasInject) {
                if (outTile == 0 && tid == 2) {
                    const uint4 iv = make_uint4(__float_as_uint(fold.injection[0]),
                                                 __float_as_uint(fold.injection[1]), 0u, 0u);
                    StoreGlobalWtU4(&peer->injDirect[page][rank][outRow], iv);
                }
            }
        }
    } else {
        // Phase 2.5: Push 128 down cols (16 uint4s) + 2 inj floats (1 uint4) to self & peer
        if (bid < rows) {
            const int rr = bid;
            if (tid == 0) {
                while (LoadGlobalCgS32(&wsSelf->barDpartPage[page]) < 64) {}
            }
            __syncthreads();

            if (tid < 128) {
                const float i0 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
                const float i1 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
                const float i2 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
                const float i3 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
                const float tot =
                    (LoadGlobalCgF32Early(&wsSelf->downF32Tp2[page][0][rr][tid]) * i0 +
                     LoadGlobalCgF32Early(&wsSelf->downF32Tp2[page][1][rr][tid]) * i1) +
                    (LoadGlobalCgF32Early(&wsSelf->downF32Tp2[page][2][rr][tid]) * i2 +
                     LoadGlobalCgF32Early(&wsSelf->downF32Tp2[page][3][rr][tid]) * i3);
                half sh;
                if constexpr (HasInject) {
                    const float sc = __half2float(__float2half_rn(tot)) * 0.25f;
                    sh = __float2half_rz(sc / (1.0f + __expf(-sc)));
                } else {
                    const float sc = tot * 0.25f;
                    sh = __float2half_rn(sc / (1.0f + __expf(-sc)));
                }
                smem.p25.sendRow[tid] = sh;
            } else if constexpr (HasInject) {
                if (tid >= 128 && tid < 130) {
                    const int j = tid - 128;
                    const float i0 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
                    const float i1 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
                    const float i2 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
                    const float i3 = rsqrtf(LoadGlobalCgF32Early(&wsSelf->sqSum[page][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
                    const float iv =
                        (LoadGlobalCgF32Early(&wsSelf->injF32Tp2[page][j][0][rr]) * i0 +
                         LoadGlobalCgF32Early(&wsSelf->injF32Tp2[page][j][1][rr]) * i1) +
                        (LoadGlobalCgF32Early(&wsSelf->injF32Tp2[page][j][2][rr]) * i2 +
                         LoadGlobalCgF32Early(&wsSelf->injF32Tp2[page][j][3][rr]) * i3);
                    const float scaled = __half2float(__float2half_rn(iv)) * 0.25f;
                    const float injVal = (1.0f / (1.0f + __expf(-scaled))) * 2.0f;
                    injectionOut[rr * 4 + rank * 2 + j] = injVal;
                    smem.p25.injVals[j] = injVal;
                }
            }
            __syncthreads();
            if (warp < 2) {
                if (lane < 16) {
                    const uint4 v = reinterpret_cast<const uint4 *>(smem.p25.sendRow)[lane];
                    Sm70HyperMixPeerBuffer *dstRing = (warp == 1) ? wsSelf : peer;
                    StoreGlobalWtU4(&dstRing->loraDirect[page][rr][rank * 16 + lane], v);
                } else if constexpr (HasInject) {
                    if (warp == 0 && lane == 16) {
                        const uint4 iv = make_uint4(
                            __float_as_uint(smem.p25.injVals[0]),
                            __float_as_uint(smem.p25.injVals[1]), 0u, 0u);
                        StoreGlobalWtU4(&peer->injDirect[page][rank][rr], iv);
                    }
                }
            }
        }
    }

    // Phase 2.6: Poll loraDirect + prefetch halfTile=0 of wu (warps 8..15)
    uint4 wPref0, wPref1, wPref2, wPref3;
    if (bid == 0) {
        if (warp < 8) {
            uint4 lv = make_uint4(0u, 0u, 0u, 0u);
            if (warp < rows) {
                uint4 *lp = &wsSelf->loraDirect[page][warp][lane];
                do { lv = LoadGlobalCvU4(lp); } while (IsHyperMixSentU4(lv));
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (tid == 0) {
                StoreGlobalCgS32(&wsSelf->loraDoneSeq, seq);
                StoreGlobalCgS32(&wsSelf->hyperMixSeq, seq);
            }
            if (warp < rows) reinterpret_cast<uint4 *>(smem.p3.lowRank[warp])[lane] = lv;
            if (tid < rows * 4) {
                const float v = LoadGlobalCgF32Early(&wsSelf->sqSum[page][tid]);
                sInvRms[tid >> 2][tid & 3] = rsqrtf(v * (1.0f / float(kHidden)) + eps);
            }
        } else {
            const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 16 + (warp - 8)) * 4) * 32 + lane;
            wPref0 = LoadGlobalCsU4(wuBase + 0 * 32);
            wPref1 = LoadGlobalCsU4(wuBase + 1 * 32);
            wPref2 = LoadGlobalCsU4(wuBase + 2 * 32);
            wPref3 = LoadGlobalCsU4(wuBase + 3 * 32);
        }
        __syncthreads();
    } else {
        if (warp >= 8) {
            const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 16 + (warp - 8)) * 4) * 32 + lane;
            wPref0 = LoadGlobalCsU4(wuBase + 0 * 32);
            wPref1 = LoadGlobalCsU4(wuBase + 1 * 32);
            wPref2 = LoadGlobalCsU4(wuBase + 2 * 32);
            wPref3 = LoadGlobalCsU4(wuBase + 3 * 32);
        } else {
            if (tid == 0) {
                while (LoadGlobalCgS32(&wsSelf->loraDoneSeq) < seq) {}
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int rLd = (warp + bid) & 7;
            const int cLd = (lane + (bid << 3)) & 31;
            if (rLd < rows) {
                reinterpret_cast<uint4 *>(smem.p3.lowRank[rLd])[cLd] =
                    LoadGlobalCgU4(&wsSelf->loraDirect[page][rLd][cLd]);
            }
            if (tid < rows * 4) {
                const float v = LoadGlobalCgF32Early(&wsSelf->sqSum[page][tid]);
                sInvRms[tid >> 2][tid & 3] = rsqrtf(v * (1.0f / float(kHidden)) + eps);
            }
        }
        __syncthreads();
    }

    // Phase 3: 16-warp coalesced wu MMA (warps 8..15 -> halfTile=0, warps 0..7 -> halfTile=1)
    {
        const int ht = (warp < 8) ? 1 : 0;
        const int kGroup = warp & 7;
        uint4 wuArr[4];
        if (ht == 0) {
            wuArr[0] = wPref0; wuArr[1] = wPref1; wuArr[2] = wPref2; wuArr[3] = wPref3;
        } else {
            const uint4 * __restrict__ wuBase = wuPacked + ((size_t(bid) * 16 + 8 + kGroup) * 4) * 32 + lane;
            wuArr[0] = LoadGlobalCsU4(wuBase + 0 * 32);
            wuArr[1] = LoadGlobalCsU4(wuBase + 1 * 32);
            wuArr[2] = LoadGlobalCsU4(wuBase + 2 * 32);
            wuArr[3] = LoadGlobalCsU4(wuBase + 3 * 32);
        }
        float uAcc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[rLane][kGroup * 32 + st * 8]);
            fp16_mma884::Mma884(uAcc, a.x, a.y, wuArr[st].x, wuArr[st].y);
            fp16_mma884::Mma884(uAcc, a.z, a.w, wuArr[st].z, wuArr[st].w);
        }
        const int rwEv = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rwOd = rwEv | 2;
        const int cLo = ht * 32 + (qp << 3) + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwEv][cLo])     = make_float2(uAcc[0], uAcc[1]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwOd][cLo])     = make_float2(uAcc[2], uAcc[3]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwEv][cLo + 4]) = make_float2(uAcc[4], uAcc[5]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwOd][cLo + 4]) = make_float2(uAcc[6], uAcc[7]);
    }
    __syncthreads();

    if (warp < 8) {
        if (warp < rows) {
            const int rr = warp;
            const int gg = lane >> 3;
            const int lc = lane & 7;
#pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                const int upIdx = ht * 32 + lane;
                const float rawLogit =
                    ((smem.p3.upPart[0][rr][upIdx] + smem.p3.upPart[1][rr][upIdx]) +
                     (smem.p3.upPart[2][rr][upIdx] + smem.p3.upPart[3][rr][upIdx])) +
                    ((smem.p3.upPart[4][rr][upIdx] + smem.p3.upPart[5][rr][upIdx]) +
                     (smem.p3.upPart[6][rr][upIdx] + smem.p3.upPart[7][rr][upIdx]));
                const float logit = __half2float(__float2half_rn(rawLogit));
                const float gate = 1.0f / (1.0f + __expf(-logit));
                const int colInCta = rank * 16 + ht * 8 + lc;
                const float nv = sHv[rr][gg][colInCta] * sInvRms[rr][gg] * sNormW[gg][colInCta];
                float term = __fmul_rn(nv, gate);
                term += __shfl_xor_sync(0xffffffffu, term, 8);
                term += __shfl_xor_sync(0xffffffffu, term, 16);
                if (gg == 0) {
                    const float outVal = term * 0.25f;
                    if constexpr (std::is_same_v<MixedOutT, half>) {
                        smem.p3.outHalf[rr][ht * 8 + lc] = __float2half_rz(outVal);
                    } else {
                        smem.p3.outFloat[rr][ht * 8 + lc] = outVal;
                    }
                }
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");

        if constexpr (std::is_same_v<MixedOutT, half>) {
            if (warp == 0 && lane < 2 * rows) {
                const int rr = lane >> 1;
                const int v2 = lane & 1;
                const uint4 v = reinterpret_cast<const uint4 *>(smem.p3.outHalf[rr])[v2];
                StoreGlobalWtU4(&peer->hbSent[page][0][bid][lane], v);
                uint4 *dstRow = reinterpret_cast<uint4 *>(mixedOut + size_t(rr) * kHidden + cBase);
                dstRow[rank * 2 + v2] = v;
                uint4 *slot = &wsSelf->hbSent[page][0][bid][lane];
                uint4 rv;
                do { rv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(rv));
                StoreGlobalCgU4(slot, kSent);
                dstRow[peerRank * 2 + v2] = rv;
            }
        } else {
            if (warp < 2 && lane < 2 * rows) {
                const int rr = lane >> 1;
                const int v4 = warp * 2 + (lane & 1);
                const uint4 v = reinterpret_cast<const uint4 *>(smem.p3.outFloat[rr])[v4];
                StoreGlobalWtU4(&peer->hbSent[page][warp][bid][lane], v);
                uint4 *dstRow = reinterpret_cast<uint4 *>(mixedOut + size_t(rr) * kHidden + cBase);
                dstRow[rank * 4 + v4] = v;
                uint4 *slot = &wsSelf->hbSent[page][warp][bid][lane];
                uint4 rv;
                do { rv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(rv));
                StoreGlobalCgU4(slot, kSent);
                dstRow[peerRank * 4 + v4] = rv;
            }
        }
    } else {
        if constexpr (HasBlock) {
            if ((warp - 8) < rows) {
                const int rr = warp - 8;
                const int g = lane >> 3;
                const int v4 = lane & 7;
                const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
                *reinterpret_cast<float4 *>(residualOut + off) = hv;
            }
        }
        if (warp == 15 && lane < 4) {
            const int idx4 = bid * 4 + lane;
            StoreGlobalCgU4(&wsSelf->loraDirect[clearPage][idx4 >> 5][idx4 & 31], kSent);
        }
        if constexpr (HasInject) {
            if (bid < rows && warp == 14 && lane == 0) {
                uint4 *slot = &wsSelf->injDirect[page][peerRank][bid];
                uint4 iv;
                do { iv = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(iv));
                StoreGlobalCgU4(slot, kSent);
                injectionOut[bid * 4 + peerRank * 2 + 0] = __uint_as_float(iv.x);
                injectionOut[bid * 4 + peerRank * 2 + 1] = __uint_as_float(iv.y);
            }
        }
    }
#endif
}

// A CTA may wait for others in the same 64-block cohort. Issue contiguous
// tickets in arrival order so no cohort can be stranded by later batches.
__device__ __forceinline__ unsigned VerifyCohort(unsigned *counter) {
    if (gridDim.y == 1) return blockIdx.x;
    __shared__ __align__(16) unsigned ticket[4];
    if (threadIdx.x == 0) ticket[0] = atomicInc(counter, gridDim.y * 64 - 1);
    __syncthreads();
    return ticket[0];
}
#include "qwen4-hc-verify.cuh"
#undef Q4_GRID_CONSTANT
template <bool HasBlock, bool HasOutProj, bool HasInject, typename MixedOutT, bool Ordered,
          bool Fp8Out = false, bool Compact = false, bool CompactMix = false, typename BlockT>
__global__ __launch_bounds__(512, 1)
void Qwen4Sm70FusedHyperMixLocalKernel(
        const float * __restrict__ hyperInput,
        const BlockT * __restrict__ blockInput,
        const uint4 * __restrict__ opPacked,
        const float * __restrict__ prevInjection,
        const float * __restrict__ normWeight,
        const uint4 * __restrict__ wdPacked,
        const uint4 * __restrict__ wuPacked,
        const half * __restrict__ injPacked,
        float * __restrict__ residualOut,
        MixedOutT * __restrict__ mixedOut,
        float * __restrict__ injectionOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        int rows, int outProjK, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;

    const int bid = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..511 (16 warps)
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int cBase = bid * 32;
#if !QWEN4_VERIFY_MMA
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const bool validRow = (rLane < rows);
#endif

    const int seq = LoadGlobalCgS32(&ws->hyperMixLocalSeq) + 1;
    const int slot = seq & 1;
    const int clrSlot = slot ^ 1;

    if (bid == 0) {
        if (tid == 0) {
            StoreGlobalCgS32(&ws->barDpartLocal[clrSlot], 0);
            StoreGlobalCgS32(&ws->barLoraLocal[clrSlot], 0);
        }
        if constexpr (!Ordered) {
            for (int i = tid; i < 2048; i += 512) {
                reinterpret_cast<float4 *>(ws->downF32Local[clrSlot])[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (tid < 32) ws->sqSumLocal[clrSlot][tid] = 0.0f;
            if (tid < 128) {
                ws->injF32Local[clrSlot][tid >> 5][(tid >> 3) & 3][tid & 7] = 0.0f;
            }
        }
    }

    __shared__ __align__(16) float sInvRms[8][4];
    __shared__ __align__(16) float sLocalRms[8][4];
    __shared__ __align__(16) float sNormW[4][32];
    __shared__ __align__(16) float sHv[8][4][32];
    __shared__ __align__(16) half sXNorm[8][4][32];
    __shared__ __align__(16) union {
        struct {
            float oProj[16][8][33];    // 16896 B
            half blockHalf[8][32];     //   512 B
        } p0;                          // 17408 B
        struct {
            float downPart[4][8][129]; // 16512 B
        } p2;
        struct {
            alignas(16) half lowRank[8][256]; //  4096 B
            float upPart[8][8][66];           // 16896 B
        } p3;                                 // 20992 B
    } smem;

    if constexpr (HasBlock && HasOutProj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        Sm70HyperMixOutProj<Fp8Out ? 4096 : 0>(smem.p0, blockInput, opPacked, rows, outProjK);
#else
        const int stepsPerWarp = outProjK >> 7;
        const uint4 * __restrict__ wWarp = opPacked + (size_t(bid) * 16 + warp) * stepsPerWarp * 32 + lane;
#if QWEN4_VERIFY_MMA
        const int pos = lane >> 2;
        const auto *x = reinterpret_cast<const uint4 *>(blockInput) + size_t(pos) * (outProjK / 8) + warp * stepsPerWarp;
        float acc[8] = {};
        if constexpr (Compact) {
            const auto *wp = opPacked + (bid * 16 + warp) * 832 + lane;
#pragma unroll 1
            for (int side = 0; side < 2; ++side) {
                uint4 packed[13];
#pragma unroll
                for (int i = 0; i < 13; ++i) packed[i] = LoadGlobalCsU4(wp + side * 416 + i * 32);
                ProjectAda13(acc, packed, x + side * 16 + (lane & 3));
            }
        } else {
    #pragma unroll 2
            for (int s=0; s<stepsPerWarp; s+=4) {
                uint4 w[4];
    #pragma unroll
                for (int j=0; j<4; ++j) w[j] = LoadGlobalCsU4(wWarp + (s+j) * 32);
                const uint4 a = pos < rows ? __ldg(x+s+(lane & 3)) : make_uint4(0,0,0,0);
                mma16816::project32(acc, w, a);
            }
        }
#pragma unroll
        for (int i=0; i<8; ++i)
            smem.p0.oProj[warp][2 * (lane & 3) + (i & 1)][(lane >> 2) + 8 * (i >> 1)] = acc[i];
#else
        const half * __restrict__ xRow = validRow ? (blockInput + size_t(rLane) * outProjK + warp * stepsPerWarp * 8) : nullptr;
        float acc[8] = {};
        if (stepsPerWarp > 0) {
            uint4 w0 = LoadGlobalCsU4(wWarp);
            uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow)) : make_uint4(0, 0, 0, 0);
#pragma unroll 4
            for (int s = 0; s + 1 < stepsPerWarp; ++s) {
                const uint4 wN = LoadGlobalCsU4(wWarp + (s + 1) * 32);
                const uint4 aN = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + (s + 1) * 8)) : make_uint4(0, 0, 0, 0);
                fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
                fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
                w0 = wN; a0 = aN;
            }
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p0.oProj[warp][rr][cc] = acc[i];
        }
#endif
        __syncthreads();
        if (tid < rows * 32) {
            const int rr = tid >> 5;
            const int cc = tid & 31;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) sum += smem.p0.oProj[w][rr][cc];
            smem.p0.blockHalf[rr][cc] = __float2half_rn(sum);
        }
        __syncthreads();
#endif
    }

    // Read the first down fragment while the residual and normalization run.
    uint4 mix[13];
    const uint4 *mixBase = nullptr;
    if constexpr (CompactMix) {
        mixBase = wdPacked + (bid * 16 + warp) * (13 * 32) + lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) mix[i] = LoadGlobalCsU4(mixBase + i * 32);
    }

    // Phase 1: Local HyperCombine + GroupedRMSNorm stats + sXNorm
    if (warp >= 3 && warp < 7) {
        const int g = warp - 3;
        sNormW[g][lane] = __ldg(normWeight + g * kHidden + cBase + lane);
    }
    __syncthreads();

    float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp >= 8 && (warp - 8) < rows) {
        const int rr = warp - 8;
        const int g = lane >> 3;
        const int v4 = lane & 7;
        const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
        hv = *reinterpret_cast<const float4 *>(hyperInput + off);
        if constexpr (HasBlock) {
            const float inj = prevInjection[rr * 4 + g];
            float4 block;
            if constexpr (std::is_same_v<BlockT, float>) {
                // Hybrid experts reduce into FP32. Preserve the sum through the residual update.
                block = reinterpret_cast<const float4 *>(blockInput + size_t(rr) * kHidden + cBase)[v4];
            } else {
                const half *row = HasOutProj ? smem.p0.blockHalf[rr] : blockInput + size_t(rr) * kHidden + cBase;
                const half2 *bp = reinterpret_cast<const half2 *>(row) + v4 * 2;
                const float2 a = __half22float2(bp[0]), b = __half22float2(bp[1]);
                block = make_float4(a.x, a.y, b.x, b.y);
            }
            hv.x = fmaf(block.x, inj, hv.x);
            hv.y = fmaf(block.y, inj, hv.y);
            hv.z = fmaf(block.z, inj, hv.z);
            hv.w = fmaf(block.w, inj, hv.w);
        }
        *reinterpret_cast<float4 *>(&sHv[rr][g][v4 * 4]) = hv;
        float sq = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float localRmsSq = sq * (1.0f / 32.0f) + eps;
        const float invL = rsqrtf(localRmsSq);
        if (v4 == 0) {
            if constexpr (Ordered) {
                static_cast<Sm70HyperMixWorkspaceOrdered *>(ws)->partial.sq[rr][g][bid] = sq;
            } else {
                atomicAdd(&ws->sqSumLocal[slot][rr * 4 + g], sq);
            }
            sLocalRms[rr][g] = localRmsSq * invL;
        }
        const float4 nw = *reinterpret_cast<const float4 *>(&sNormW[g][v4 * 4]);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 0]) =
            __floats2half2_rn(hv.x * invL * nw.x, hv.y * invL * nw.y);
        *reinterpret_cast<half2 *>(&sXNorm[rr][g][v4 * 4 + 2]) =
            __floats2half2_rn(hv.z * invL * nw.z, hv.w * invL * nw.w);
    }
    __syncthreads();

    // Phase 2: All 256 down cols in 2 passes of 128 cols (16 warps/pass), pass-1 wd overlapped with pass-0 atomics!
    uint4 wdP1[4];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tileD = warp >> 2;
        const int stream = warp & 3;
        uint4 wdArr[4];
#if QWEN4_VERIFY_MMA
        if constexpr (CompactMix) {
            if (pass == 0) DecodeAdaTile<0>(mix, wdArr);
            else DecodeAdaTile<16>(mix, wdArr);
        } else
#endif
        if (pass == 0) {
            const uint4 * __restrict__ wdBase = wdPacked + ((size_t(bid) * 32 + warp) * 4) * 32 + lane;
            wdArr[0] = LoadGlobalCsU4(wdBase + 0 * 32);
            wdArr[1] = LoadGlobalCsU4(wdBase + 1 * 32);
            wdArr[2] = LoadGlobalCsU4(wdBase + 2 * 32);
            wdArr[3] = LoadGlobalCsU4(wdBase + 3 * 32);
        } else {
            wdArr[0] = wdP1[0]; wdArr[1] = wdP1[1]; wdArr[2] = wdP1[2]; wdArr[3] = wdP1[3];
        }
#if QWEN4_VERIFY_MMA
        float acc[8] = {};
        const uint4 a = (lane >> 2) < rows ? *reinterpret_cast<const uint4 *>(&sXNorm[lane >> 2][stream][(lane & 3) * 8]) : make_uint4(0,0,0,0);
        mma16816::project32(acc, wdArr, a);
#pragma unroll
        for (int i=0; i<8; ++i)
            smem.p2.downPart[stream][2 * (lane & 3) + (i & 1)][tileD * 32 + (lane >> 2) + 8 * (i >> 1)] = acc[i];
#else
        float acc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&sXNorm[rLane][stream][st * 8]);
            fp16_mma884::Mma884(acc, a.x, a.y, wdArr[st].x, wdArr[st].y);
            fp16_mma884::Mma884(acc, a.z, a.w, wdArr[st].z, wdArr[st].w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (qp << 3) | (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem.p2.downPart[stream][rr][tileD * 32 + cc] = acc[i];
        }
#endif
        if (pass == 0) {
            if constexpr (CompactMix) {
#pragma unroll
                for (int i = 4; i < 7; ++i) mix[i] = LoadGlobalCsU4(mixBase + i * 32);
            } else {
                const uint4 * __restrict__ wdBase1 = wdPacked + ((size_t(bid) * 32 + 16 + warp) * 4) * 32 + lane;
                wdP1[0] = LoadGlobalCsU4(wdBase1 + 0 * 32);
                wdP1[1] = LoadGlobalCsU4(wdBase1 + 1 * 32);
                wdP1[2] = LoadGlobalCsU4(wdBase1 + 2 * 32);
                wdP1[3] = LoadGlobalCsU4(wdBase1 + 3 * 32);
            }
        }
        __syncthreads();
        for (int i = tid; i < rows * 128; i += 512) {
            const int rr = i >> 7;
            const int col = (i + (bid << 4)) & 127;
#pragma unroll
            for (int gIt = 0; gIt < 4; ++gIt) {
                const int g = (gIt + (bid & 3)) & 3;
                if constexpr (Ordered) {
                    auto &part = static_cast<Sm70HyperMixWorkspaceOrdered *>(ws)->partial.down[rr][bid][g];
                    part[pass * 128 + col] = smem.p2.downPart[g][rr][col] * sLocalRms[rr][g];
                } else {
                    atomicAdd(&ws->downF32Local[slot][g][rr][pass * 128 + col],
                              smem.p2.downPart[g][rr][col] * sLocalRms[rr][g]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (HasInject) {
        if (warp >= 8 && (warp - 8) < rows) {
            const int rr = warp - 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half * __restrict__ iwBase = injPacked + size_t(bid) * 512 + j * 128;
                float s0 = __half2float(sXNorm[rr][0][lane]) * __half2float(__ldg(iwBase + 0 * 32 + lane));
                float s1 = __half2float(sXNorm[rr][1][lane]) * __half2float(__ldg(iwBase + 1 * 32 + lane));
                float s2 = __half2float(sXNorm[rr][2][lane]) * __half2float(__ldg(iwBase + 2 * 32 + lane));
                float s3 = __half2float(sXNorm[rr][3][lane]) * __half2float(__ldg(iwBase + 3 * 32 + lane));
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, d);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, d);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, d);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, d);
                }
                if (lane == 0) {
                    if constexpr (Ordered) {
                        auto &inj = static_cast<Sm70HyperMixWorkspaceOrdered *>(ws)->partial.inj[rr][j];
                        inj[0][bid] = s0 * sLocalRms[rr][0];
                        inj[1][bid] = s1 * sLocalRms[rr][1];
                        inj[2][bid] = s2 * sLocalRms[rr][2];
                        inj[3][bid] = s3 * sLocalRms[rr][3];
                    } else {
                        atomicAdd(&ws->injF32Local[slot][j][0][rr], s0 * sLocalRms[rr][0]);
                        atomicAdd(&ws->injF32Local[slot][j][1][rr], s1 * sLocalRms[rr][1]);
                        atomicAdd(&ws->injF32Local[slot][j][2][rr], s2 * sLocalRms[rr][2]);
                        atomicAdd(&ws->injF32Local[slot][j][3][rr], s3 * sLocalRms[rr][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // The upper half of mix[6] is already available. Fetch the rest before
    // the cross-block reduction so the up projection need not wait on DRAM.
    if constexpr (CompactMix) {
#pragma unroll
        for (int i = 7; i < 13; ++i) mix[i] = LoadGlobalCsU4(mixBase + i * 32);
    }

    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&ws->barDpartLocal[slot], 1);
    }

    if constexpr (Ordered) {
        __shared__ HyperMixFold fold;
        const auto &partials = static_cast<Sm70HyperMixWorkspaceOrdered *>(ws)->partial;
        const int outRow = bid & 7;
        const int outTile = bid >> 3;
        if (outRow < rows) {
            if (tid == 0) {
                while (LoadGlobalCgS32(&ws->barDpartLocal[slot]) < 64) {}
            }
            __syncthreads();
            OrderedHyperMixFold<256, HasInject>(&partials, fold, ws->sqSumLocal[slot],
                                             injectionOut, outRow, outTile, 0, eps);

            if (tid < 32) ws->lowRankLocal[slot][outRow][outTile * 32 + tid] = fold.out[tid];
            __syncthreads();
            if (tid == 0) {
                FenceGpuSm70();
                atomicAdd(&ws->barLoraLocal[slot], 1);
            }
        }
    } else {
        if (bid < rows) {
            const int rr = bid;
            if (tid == 0) {
                while (LoadGlobalCgS32(&ws->barDpartLocal[slot]) < 64) {}
            }
            __syncthreads();
            if (tid < 256) {
                const float i0 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
                const float i1 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
                const float i2 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
                const float i3 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
                const float tot =
                    (LoadGlobalCgF32Early(&ws->downF32Local[slot][0][rr][tid]) * i0 +
                     LoadGlobalCgF32Early(&ws->downF32Local[slot][1][rr][tid]) * i1) +
                    (LoadGlobalCgF32Early(&ws->downF32Local[slot][2][rr][tid]) * i2 +
                     LoadGlobalCgF32Early(&ws->downF32Local[slot][3][rr][tid]) * i3);
                half sh;
                if constexpr (HasInject) {
                    const float sc = __half2float(__float2half_rn(tot)) * 0.25f;
                    sh = __float2half_rz(sc / (1.0f + __expf(-sc)));
                } else {
                    const float sc = tot * 0.25f;
                    sh = __float2half_rn(sc / (1.0f + __expf(-sc)));
                }
                ws->lowRankLocal[slot][rr][tid] = sh;
            } else if constexpr (HasInject) {
                if (tid >= 256 && tid < 260) {
                    const int j = tid - 256;
                    const float i0 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 0]) * (1.0f / float(kHidden)) + eps);
                    const float i1 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 1]) * (1.0f / float(kHidden)) + eps);
                    const float i2 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 2]) * (1.0f / float(kHidden)) + eps);
                    const float i3 = rsqrtf(LoadGlobalCgF32Early(&ws->sqSumLocal[slot][rr * 4 + 3]) * (1.0f / float(kHidden)) + eps);
                    const float iv =
                        (LoadGlobalCgF32Early(&ws->injF32Local[slot][j][0][rr]) * i0 +
                         LoadGlobalCgF32Early(&ws->injF32Local[slot][j][1][rr]) * i1) +
                        (LoadGlobalCgF32Early(&ws->injF32Local[slot][j][2][rr]) * i2 +
                         LoadGlobalCgF32Early(&ws->injF32Local[slot][j][3][rr]) * i3);
                    const float scaled = __half2float(__float2half_rn(iv)) * 0.25f;
                    injectionOut[rr * 4 + j] = (1.0f / (1.0f + __expf(-scaled))) * 2.0f;
                }
            }
            __syncthreads();
            if (tid == 0) {
                FenceGpuSm70();
                atomicAdd(&ws->barLoraLocal[slot], 1);
            }
        }
    }

    // Overlap Phase 3 pass-0 wu HBM prefetch (warps 0..15) with barLoraLocal wait!
    uint4 wuP0[4];
    if constexpr (!CompactMix) {
        const uint4 * __restrict__ wuBase0 = wuPacked + ((size_t(bid) * 32 + warp) * 4) * 32 + lane;
        wuP0[0] = LoadGlobalCsU4(wuBase0 + 0 * 32);
        wuP0[1] = LoadGlobalCsU4(wuBase0 + 1 * 32);
        wuP0[2] = LoadGlobalCsU4(wuBase0 + 2 * 32);
        wuP0[3] = LoadGlobalCsU4(wuBase0 + 3 * 32);
    }
    if (tid == 0) {
        const int expected = Ordered ? rows * 8 : rows;
        while (LoadGlobalCgS32(&ws->barLoraLocal[slot]) < expected) {}
        if (bid == 0) StoreGlobalCgS32(&ws->hyperMixLocalSeq, seq);
    }
    __syncthreads();

    if (warp < rows) {
        reinterpret_cast<uint4 *>(smem.p3.lowRank[warp])[lane] =
            LoadGlobalCgU4(&reinterpret_cast<const uint4 *>(ws->lowRankLocal[slot][warp])[lane]);
    }
    if (tid < rows * 4) {
        const float v = LoadGlobalCgF32Early(&ws->sqSumLocal[slot][tid]);
        sInvRms[tid >> 2][tid & 3] = rsqrtf(v * (1.0f / float(kHidden)) + eps);
    }
    __syncthreads();

    // Phase 3: All 32 local cols in 2 passes of 16 cols (16 warps/pass), pass-1 wu overlapped with pass-0 epilogue!
    uint4 wuP1[4];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int ht = warp >> 3;
        const int kGroup = warp & 7;
        uint4 wuArr[4];
#if QWEN4_VERIFY_MMA
        if constexpr (CompactMix) {
            if (pass == 0) DecodeAdaTile<32>(mix, wuArr);
            else DecodeAdaTile<48>(mix, wuArr);
        } else
#endif
        if (pass == 0) {
            wuArr[0] = wuP0[0]; wuArr[1] = wuP0[1]; wuArr[2] = wuP0[2]; wuArr[3] = wuP0[3];
        } else {
            wuArr[0] = wuP1[0]; wuArr[1] = wuP1[1]; wuArr[2] = wuP1[2]; wuArr[3] = wuP1[3];
        }
#if QWEN4_VERIFY_MMA
        float acc[8] = {};
        const uint4 a = (lane >> 2) < rows ? *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[lane >> 2][kGroup * 32 + (lane & 3) * 8]) : make_uint4(0,0,0,0);
        mma16816::project32(acc, wuArr, a);
#pragma unroll
        for (int i=0; i<8; ++i)
            smem.p3.upPart[kGroup][2 * (lane & 3) + (i & 1)][ht * 32 + (lane >> 2) + 8 * (i >> 1)] = acc[i];
#else
        float uAcc[8] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            if (validRow) a = *reinterpret_cast<const uint4 *>(&smem.p3.lowRank[rLane][kGroup * 32 + st * 8]);
            fp16_mma884::Mma884(uAcc, a.x, a.y, wuArr[st].x, wuArr[st].y);
            fp16_mma884::Mma884(uAcc, a.z, a.w, wuArr[st].z, wuArr[st].w);
        }
        const int rwEv = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rwOd = rwEv | 2;
        const int cLo = ht * 32 + (qp << 3) + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwEv][cLo])     = make_float2(uAcc[0], uAcc[1]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwOd][cLo])     = make_float2(uAcc[2], uAcc[3]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwEv][cLo + 4]) = make_float2(uAcc[4], uAcc[5]);
        *reinterpret_cast<float2 *>(&smem.p3.upPart[kGroup][rwOd][cLo + 4]) = make_float2(uAcc[6], uAcc[7]);
#endif
        if (!CompactMix && pass == 0) {
            const uint4 * __restrict__ wuBase1 = wuPacked + ((size_t(bid) * 32 + 16 + warp) * 4) * 32 + lane;
            wuP1[0] = LoadGlobalCsU4(wuBase1 + 0 * 32);
            wuP1[1] = LoadGlobalCsU4(wuBase1 + 1 * 32);
            wuP1[2] = LoadGlobalCsU4(wuBase1 + 2 * 32);
            wuP1[3] = LoadGlobalCsU4(wuBase1 + 3 * 32);
        }
        __syncthreads();

        if (warp < rows) {
            const int rr = warp;
            const int gg = lane >> 3;
            const int lc = lane & 7;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int upIdx = h * 32 + lane;
                const float rawLogit =
                    ((smem.p3.upPart[0][rr][upIdx] + smem.p3.upPart[1][rr][upIdx]) +
                     (smem.p3.upPart[2][rr][upIdx] + smem.p3.upPart[3][rr][upIdx])) +
                    ((smem.p3.upPart[4][rr][upIdx] + smem.p3.upPart[5][rr][upIdx]) +
                     (smem.p3.upPart[6][rr][upIdx] + smem.p3.upPart[7][rr][upIdx]));
                const float logit = __half2float(__float2half_rn(rawLogit));
                const float gate = 1.0f / (1.0f + __expf(-logit));
                const int colInCta = pass * 16 + h * 8 + lc;
                const float nv = sHv[rr][gg][colInCta] * sInvRms[rr][gg] * sNormW[gg][colInCta];
                float term = __fmul_rn(nv, gate);
                term += __shfl_xor_sync(0xffffffffu, term, 8);
                term += __shfl_xor_sync(0xffffffffu, term, 16);
                if (gg == 0) {
                    const float outVal = term * 0.25f;
                    const size_t outIdx = size_t(rr) * kHidden + cBase + colInCta;
                    if constexpr (std::is_same_v<MixedOutT, half>) {
                        mixedOut[outIdx] = __float2half_rz(outVal);
                    } else {
                        mixedOut[outIdx] = outVal;
                    }
                }
            }
        }
        if (pass == 0) __syncthreads();
    }

    if constexpr (HasBlock) {
        if (warp >= 8 && (warp - 8) < rows) {
            const int rr = warp - 8;
            const int g = lane >> 3;
            const int v4 = lane & 7;
            const size_t off = (size_t(rr) * 4 + g) * kHidden + cBase + v4 * 4;
            *reinterpret_cast<float4 *>(residualOut + off) = hv;
        }
    }
#endif
}

// DFlash TP2 verification: retain FP32 HC activations, including the low-rank
// SiLU, throughout the fused operation. Each rank computes the same HC result
// after exchanging only its FP16 output-projection partial.
template<bool Project>
__global__ __launch_bounds__(512, 1)
void Sm75Fp8OutputHyperMix(
        const float *input, const half *core, fp8_fused::FloatProjectionWeight op,
        const float *prev, const float *normW, fp8_fused::FloatProjectionWeight down,
        fp8_fused::FloatProjectionWeight up, fp8_fused::FloatProjectionWeight inject,
        float *residual, std::conditional_t<Project, float, half> *mixed, float *injection,
        Sm70HyperMixPeerBuffers peers, Sm70HyperMixWorkspace *ws, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    using namespace fp8_fused;
    const int bid = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    auto &tmp = ws->fp8Mix;
    int sense = LoadAcquireGpuS32(&ws->barrierSense);
    auto syncGrid = [&]() { GridBarrier64(&ws->barrierCounter, &ws->barrierSense, sense); };
    __shared__ union {
        struct { float4 part[16][2][32]; half projected[8][32]; } proj;
        FloatTile tile;
        float4 rdown[8][32];
        FloatTile local[2];
        float injectSum[8];
        struct { float4 parts[2][2][128]; float partial[2][128]; } mix;
    } sm;

    if constexpr (Project) {
        // 16 K blocks per output. Match the standalone Marlin FP32 sum order.
        const int tokens[1] = {g};
        float dot[2][1][4]{};
        const float scale = __ldg(op.scales + (bid >> 2) * 16 + warp) * Fp8HalfScaleMultiplier();
        DotMarlinBlock128Half<half, 1, 2>(op.words, 32, bid >> 1, (bid & 1) * 2,
                                         core, tokens, 2048, warp, g, t, dot);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float *a = dot[j][0];
            sm.proj.part[warp][j][lane] = make_float4(a[0] * scale, a[1] * scale, a[2] * scale, a[3] * scale);
        }
        __syncthreads();
        // The first two warps reduce the projection while four otherwise
        // idle warps fetch the first half of this CTA's HC down weights.
        if (tid >= 256 && tid < 384) {
            const auto *line = down.words + (tid - 256) * 2048 + bid * 32;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
        }
        if (tid < 64) {
            const int j = tid >> 5;
            float4 v = sm.proj.part[0][j][lane];
#pragma unroll
            for (int k = 1; k < 16; ++k) {
                const float4 a = sm.proj.part[k][j][lane];
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            }
            const int r = t * 2, c = j * 16 + g;
            sm.proj.projected[r][c] = __float2half_rn(v.x);
            sm.proj.projected[r + 1][c] = __float2half_rn(v.y);
            sm.proj.projected[r][c + 8] = __float2half_rn(v.z);
            sm.proj.projected[r + 1][c + 8] = __float2half_rn(v.w);
        }
        __syncthreads();

        // TP2 uses peer slot 0 for ordinary HC and W2. Use slot 1 with
        // alternating pages for this exchange, independent of hyperMixSeq.
        if (warp == 0) {
            const int page = tmp.nextPage;
            auto &local = reinterpret_cast<uint4 *>(sm.proj.projected)[lane];
            StoreGlobalWtU4(&peers.p0->arSent[page][1][bid][lane], local);
            auto *slot = &peers.self->arSent[page][1][bid][lane];
            uint4 v;
            do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
            StoreGlobalCgU4(slot, make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32,
                                          kSm70HyperMixSentU32, kSm70HyperMixSentU32));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto *p = reinterpret_cast<half2 *>(&local);
                p[j] = __hadd2(p[j], reinterpret_cast<const half2 *>(&v)[j]);
            }
        }
        __syncthreads();
    }

    // Eight lanes per (token, channel group), four residual elements per lane.
    if (tid < 256) {
        const int r = warp, group = lane / 8, col = (lane & 7) * 4;
        const int off = (r * 4 + group) * 2048 + bid * 32 + col;
        float4 h = *reinterpret_cast<const float4 *>(input + off);
        if constexpr (Project) {
            const auto *p = reinterpret_cast<const half2 *>(&sm.proj.projected[r][col]);
            const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
            const float gate = prev[r * 4 + group];
            h.x = fmaf(a.x, gate, h.x); h.y = fmaf(a.y, gate, h.y);
            h.z = fmaf(b.x, gate, h.z); h.w = fmaf(b.y, gate, h.w);
            *reinterpret_cast<float4 *>(residual + off) = h;
        }
        float sq = h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w;
#pragma unroll
        for (int d = 4; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
        if ((lane & 7) == 0) tmp.sq[r][group][bid] = sq;
    }
    syncGrid();
    if (Project && bid == 0 && tid == 0) tmp.nextPage ^= 1;
    const int stream = bid >> 4;
    down.inner = 8192; down.columns = 256;
    up.inner = 256; up.columns = 8192;
    inject.inner = 8192; inject.columns = 4;
    if (warp < 8) {
        const float *src = Project ? residual : input;
        const int idx = bid * 128 + lane * 4;
        const float4 v = *reinterpret_cast<const float4 *>(src + warp * 8192 + idx);
        const float4 w = __ldg(reinterpret_cast<const float4 *>(normW + idx));
        const float2 p = reinterpret_cast<const float2 *>(tmp.sq[warp][stream])[lane];
        float ss = p.x + p.y;
#pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        const float inv = rsqrtf(ss * (1.f / 2048.f) + eps);
        const float4 y = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        *reinterpret_cast<float4 *>(&tmp.norm[warp][idx]) = y;
        PackFloatFragment<false>(sm.tile, y, warp);
    }
    __syncthreads();
    float a[1][4]{};
    FloatTileDotRows<1, false, false, true>(down, tmp.norm[0], &sm.tile, 0, warp * 16, bid, 8, a);
    tmp.down[bid][warp][lane] = make_float4(a[0][0], a[0][1], a[0][2], a[0][3]);
    if (warp == 0) {
        float b[1][4]{};
        FloatTileDotRows<1, false, false, true>(inject, tmp.norm[0], &sm.tile, 0, 0, bid, 8, b);
        tmp.inject[bid][lane] = make_float4(b[0][0], b[0][1], b[0][2], b[0][3]);
    }
    syncGrid();

    // CTAs 0..15 fold the rank, 16..23 fold injection, 24..55 fetch up weights.
    if (bid >= 24) {
        const int line = (bid - 24) * 512 + tid;
        if (line < 16384)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(up.words + line * 32));
    }
    // One block per 8 x 16 tile, eight independent 128-wide partials per warp.
    if (bid < 16 && warp < 8) {
        float4 val = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 f = tmp.down[warp * 8 + j][bid][lane];
            val.x += f.x; val.y += f.y; val.z += f.z; val.w += f.w;
        }
        sm.rdown[warp][lane] = val;
    }
    __syncthreads();
    if (bid < 16 && warp < 4) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v += reinterpret_cast<const float *>(&sm.rdown[j][lane])[warp];
        v *= 0.25f;
        tmp.low[t * 2 + warp % 2][bid * 16 + g + (warp / 2) * 8] = v / (1.f + expf(-v));
    }
    if (bid >= 16 && bid < 24 && tid < 256) {
        const int group = tid >> 6;
        const float4 v = tmp.inject[tid & 63][group * 4 + (bid - 16) / 2];
        float total = (bid & 1) ? v.y : v.x;
#pragma unroll
        for (int d = 16; d; d >>= 1) total += __shfl_xor_sync(0xffffffffu, total, d);
        if (!lane) sm.injectSum[warp] = total;
    }
    __syncthreads();
    if (bid >= 16 && bid < 24 && tid < 4) {
        const float total = sm.injectSum[tid * 2] + sm.injectSum[tid * 2 + 1];
        injection[(bid - 16) * 4 + tid] = 2.f / (1.f + expf(-total * 0.25f));
    }
    syncGrid();
    // Repack in shared memory to avoid a second grid-wide handoff.
    const int tile = warp >> 3, token = warp & 7;
    const float4 low = reinterpret_cast<const float4 *>(tmp.low[token])[tile * 32 + lane];
    PackFloatFragment<false>(sm.local[tile], low, token);
    __syncthreads();

    // Two 16-column tiles per CTA, four streams and two rank halves per tile.
    const int halfTile = warp >> 3, kb = (warp >> 2) & 1, channel = warp & 3;
    const int first = bid * 32 + halfTile * 16;
    float z[1][4]{};
    FloatTileDotRows<1, false, false, true>(up, tmp.low[0], &sm.local[kb], 0,
                                           channel * 2048 + first, kb, 8, z);
    __syncthreads();
    sm.mix.parts[halfTile][kb][tid % 128] = make_float4(z[0][0], z[0][1], z[0][2], z[0][3]);
    __syncthreads();
    const int row = t * 2 + (channel & 1), col = first + g + (channel >> 1) * 8;
    float term[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int group = kb * 2 + i, idx = group * 32 + lane;
        const float u = reinterpret_cast<const float *>(&sm.mix.parts[halfTile][0][idx])[channel] +
                        reinterpret_cast<const float *>(&sm.mix.parts[halfTile][1][idx])[channel];
        term[i] = tmp.norm[row][group * 2048 + col] / (1.f + expf(-u));
    }
    if (kb) sm.mix.partial[halfTile][tid % 128] = term[0] + term[1];
    __syncthreads();
    if (!kb) {
        const float v = 0.25f * ((term[0] + term[1]) + sm.mix.partial[halfTile][tid % 128]);
        if constexpr (Project) mixed[row * 2048 + col] = v;
        else mixed[row * 2048 + col] = __float2half_rn(v);
    }
#endif
}

} // namespace

// TP2 HyperMix synchronizes 64 CTAs. Require a native image and space
// for the full grid. A PTX or older cubin fallback cannot supply these kernels.
bool DecodeFusion::hasNativeFusionKernels(int arch) {
    const int dev = FastllmCudaGetDevice();
    static thread_local int cachedDevice = -1;
    static thread_local bool eligible = false;
    if (dev < 0) return false;
    if (dev != cachedDevice) {
        int sms = 0;
        cudaFuncAttributes attr{};
        eligible = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                   sms >= 64 && cudaFuncGetAttributes(&attr, PackSm70Router64Kernel) == cudaSuccess &&
                   attr.binaryVersion == arch && attr.ptxVersion == arch;
        cachedDevice = dev;
    }
    return eligible;
}

// At more than two 16-row tiles, GEMM reuses the same weights across
// more queries than the small verification kernels. Hybrid keeps direct weights.
bool PreferWideVerifyGemm(uint64_t rows) {
    return rows > 32 && FastllmCudaRuntimeArch() == 120 && !DirectVerifyWeights::Enabled();
}

bool CanFuseDecodeHyperMix(int deviceId, DataType activation, int rows, int hcCount, int hidden, int rank, bool needsPeer,
                          const std::vector<Data *> *localWeights) {
    if (activation != FLOAT16) return false;
    const int arch = FastllmCudaRuntimeArch();
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (arch == 120 && !CanRunVerifyCohort(deviceId)) return false;
    // A wide S884 batch groups routes across all requests. The FP8 path
    // still consumes the half output of the fused HyperMix directly.
    if (PreferWideVerifyGemm(rows) && localWeights && localWeights->size() > 2 && (*localWeights)[2] &&
        (*localWeights)[2]->dataType == NVFP4_BLOCK_16_S884_E4M3) return false;
    if (rows < 1 || hcCount != 4 || hidden != 2048 || rank != 256) return false;
    if (rows > 8 && (needsPeer || arch != 120)) return false;
    if (!GetSm70HyperMixWorkspace(deviceId)) return false;
    if (needsPeer) {
        FastllmVoltaTaggedPeerTransport peer{};
        if (!FastllmGetVoltaTaggedPeerTransport(deviceId, peer)) return false;
        if (peer.worldSize == 2) {
            Sm70HyperMixPeerBuffers sent{};
            if (!GetSm70HyperMixPeerBuffers(deviceId, sent)) return false;
        }
    }
    return true;
}

static bool CanDeferSm7xOutputProjection(const Data &w, int deviceId, int rows, bool needsPeer) {
    if (w.dataType == FLOAT16) return true;
    bool marlin = false;
    return needsPeer && rows == 8 && FastllmCudaRuntimeArch() == 75 &&
           fp8_fused::ValidBlock128Fp8Weight(w, deviceId, 2048, 2048, marlin) && marlin;
}

bool TryFusedDecodeHyperMix(
        const Data &hyperInput,
        const Data *blockInput,
        const Data *outProjWeight,
        const Data *prevInjection,
        const Data &normWeight,
        const Data &downWeight,
        const Data &upWeight,
        const Data *injectWeight,
        Data *residualOut,
        Data &mixedOut,
        Data *injectionOut,
        DataType mixedType,
        int hcCount,
        float eps,
        int deviceId,
        bool allowPeerShard,
        bool arPrepushed, const Data *sharedBlock) {
    const int prepushedRows = arPrepushed ? gSm70W2PrepushedRows : 0;
    gSm70W2PrepushedRows = 0;
    struct PrepushedDrainGuard {
        bool armed;
        int deviceId;
        int rows;
        cudaStream_t stream;
        ~PrepushedDrainGuard() {
            if (armed) {
                DrainSm70PrepushedArSent(deviceId, rows, stream);
            }
        }
    } prepushGuard{arPrepushed, deviceId,
                   prepushedRows > 0 ? prepushedRows
                                     : (blockInput ? int(blockInput->Count(0) / 2048) : 0),
                   cudaStreamPerThread};
    if (FastllmCudaRuntimeArch() == 120 && !CanRunVerifyCohort(deviceId)) return false;
    if (!DecodeFusion::Current().hasLocalKernels() || hcCount != 4 || !std::isfinite(eps) || eps < 0.0f) return false;
    if (mixedType != FLOAT32 && mixedType != FLOAT16) return false;
    if (hyperInput.dataDevice != CUDA || hyperInput.dataType != FLOAT32 || !hyperInput.cudaData ||
        hyperInput.dims.empty() || hyperInput.dims.back() != 8192 ||
        hyperInput.dataDeviceIds != std::vector<int>{deviceId}) {
        return false;
    }
    const uint64_t rows64 = hyperInput.Count(0) / 8192;
    if (rows64 < 1 || (rows64 > 8 && (allowPeerShard || FastllmCudaRuntimeArch() != 120))) return false;
    const int rows = int(rows64);

    if (bool(blockInput) != bool(prevInjection) || bool(blockInput) != bool(residualOut) ||
        bool(injectWeight) != bool(injectionOut) || (outProjWeight && !blockInput)) {
        return false;
    }
    // Retain the FP32 router input for FP8 output projection and shared experts.
    if (outProjWeight && outProjWeight->dataType == FP8_E4M3 && FastllmCudaRuntimeArch() == 75)
        mixedType = FLOAT32;
    const bool fp8Mix = rows == 8 && injectWeight && FastllmCudaRuntimeArch() == 75 &&
        ((outProjWeight && allowPeerShard && mixedType == FLOAT32 &&
          outProjWeight->dataType == FP8_E4M3 &&
          CanDeferSm7xOutputProjection(*outProjWeight, deviceId, rows, true)) ||
         (!allowPeerShard && !blockInput && mixedType == FLOAT16)) &&
        fp8_fused::ValidBlock128Fp8RowMajor(downWeight, deviceId, 8192, 256) &&
        fp8_fused::ValidBlock128Fp8RowMajor(upWeight, deviceId, 256, 8192) &&
        fp8_fused::ValidBlock128Fp8RowMajor(*injectWeight, deviceId, 8192, 4);
    const bool fp8Hc = fp8Mix || (downWeight.dataType == FP8_E4M3 && upWeight.dataType == FP8_E4M3 &&
        (!injectWeight || injectWeight->dataType == FP8_E4M3) && allowPeerShard &&
        FastllmCudaRuntimeArch() == 75 && !outProjWeight);
    auto checkHcWeight = [&](const Data &w, int r0, int r1) {
        return w.dataDevice == CUDA && w.dataType == (fp8Hc ? FP8_E4M3 : FLOAT16) && w.cudaData && !w.multiDeviceData &&
               w.dims.size() == 2 && w.dims[0] == r0 && w.dims[1] == r1 &&
               w.dataDeviceIds == std::vector<int>{deviceId} &&
               (reinterpret_cast<uintptr_t>(w.cudaData) & 15) == 0;
    };
    if (normWeight.dataDevice != CUDA || normWeight.dataType != FLOAT32 || !normWeight.cudaData ||
        normWeight.Count(0) != 8192 || normWeight.dataDeviceIds != std::vector<int>{deviceId}) return false;
    const int arch = FastllmCudaRuntimeArch();
    const bool local = !allowPeerShard && !arPrepushed && (arch == 89 || arch == 120);
    const bool fp8 = local && arch == 120 && downWeight.dataType == FP8_E4M3;
    HcVerifyScales scales{};
    if (fp8) {
        if (rows > DecodeFusion::fp8HcRows || !fp8_fused::Fp8FusedImageSupports(120) ||
            (outProjWeight && !ReadBlockScales(*outProjWeight, 2048, 4096, deviceId, scales.outProj)) ||
            !ReadBlockScales(downWeight, 256, 8192, deviceId, scales.down) ||
            !ReadBlockScales(upWeight, 8192, 256, deviceId, scales.up) ||
            (injectWeight && !ReadBlockScales(*injectWeight, 4, 8192, deviceId, scales.inject))) return false;
    } else if (!checkHcWeight(downWeight, 256, 8192) || !checkHcWeight(upWeight, 8192, 256) ||
               (injectWeight && !checkHcWeight(*injectWeight, 4, 8192))) return false;

    // The output precision of the expert backend is independent of HC
    // weight packing. Both FP8 and hybrid experts can produce FP32 here.
    bool direct = fp8 || (local && DirectVerifyWeights::Enabled());
    const bool localDraft = !allowPeerShard && !arPrepushed && FastllmCudaRuntimeArch() == 70;
    const bool floatBlock = (local || localDraft) && blockInput && !outProjWeight && blockInput->dataType == FLOAT32;
    if (sharedBlock && (!local || !floatBlock || sharedBlock->dataDevice != CUDA || sharedBlock->dataType != FLOAT32 ||
        !sharedBlock->cudaData || sharedBlock->Count(0) != uint64_t(rows) * 2048 ||
        sharedBlock->dataDeviceIds != std::vector<int>{deviceId} ||
        (reinterpret_cast<uintptr_t>(sharedBlock->cudaData) & 15))) return false;
    int outProjK = 0;
    if (blockInput) {
        if (blockInput->dataDevice != CUDA || (!floatBlock && blockInput->dataType != FLOAT16) || !blockInput->cudaData ||
            blockInput->dataDeviceIds != std::vector<int>{deviceId} ||
            (reinterpret_cast<uintptr_t>(blockInput->cudaData) & 15) != 0) {
            return false;
        }
        if (outProjWeight) {
            if (outProjWeight->dataDevice != CUDA || outProjWeight->multiDeviceData ||
                (outProjWeight->dataType != FLOAT16 && outProjWeight->dataType != FP8_E4M3) ||
                (FastllmCudaRuntimeArch() == 120 && (outProjWeight->dataType == FP8_E4M3) != fp8) ||
                (FastllmCudaRuntimeArch() == 75 && (outProjWeight->dataType == FP8_E4M3) != fp8Mix) ||
                !outProjWeight->cudaData || outProjWeight->dims.size() != 2 ||
                outProjWeight->dims[0] != 2048 || outProjWeight->dims[1] < 128 ||
                (outProjWeight->dims[1] % 32) != 0 ||
                outProjWeight->dataDeviceIds != std::vector<int>{deviceId} ||
                (reinterpret_cast<uintptr_t>(outProjWeight->cudaData) & 15) != 0) {
                return false;
            }
            outProjK = outProjWeight->dims[1];
            if (blockInput->Count(0) != uint64_t(rows) * outProjK) return false;
        } else {
            if (blockInput->Count(0) != uint64_t(rows) * 2048) return false;
        }
        if (prevInjection->dataDevice != CUDA || prevInjection->dataType != FLOAT32 ||
            !prevInjection->cudaData || prevInjection->Count(0) != uint64_t(rows) * 4 ||
            prevInjection->dataDeviceIds != std::vector<int>{deviceId}) {
            return false;
        }
    }

    FastllmVoltaTaggedPeerTransport peer{};
    Sm70HyperMixPeerPtrs peerPtrs{};
    bool usePeer = false;
    // An FP32 block is already reduced, even on a rank with peer transport.
    if (!floatBlock && (blockInput || allowPeerShard)) {
        if (FastllmGetVoltaTaggedPeerTransport(deviceId, peer) && InitSm70HyperMixPeerPtrs(peer, peerPtrs)) {
            usePeer = true;
        } else if ((blockInput && allowPeerShard) || arPrepushed) {
            return false;
        }
    }
    if (fp8Hc && !fp8Mix && (!usePeer || peer.worldSize != 2)) return false;
    if (arPrepushed && (!usePeer || !blockInput || outProjWeight)) return false;
    if ((rows > 8 || direct) && usePeer) return false;
    Sm70HyperMixWorkspace *ws = GetSm70HyperMixWorkspace(deviceId);
    if (!ws) return false;

    auto mixedDims = hyperInput.dims;
    mixedDims.back() = 2048;
    if (!PrepareOutput(mixedOut, mixedType, mixedDims, deviceId)) return false;
    if (residualOut && !PrepareOutput(*residualOut, FLOAT32, hyperInput.dims, deviceId)) return false;
    if (injectionOut) {
        auto injDims = hyperInput.dims;
        injDims.back() = 4;
        if (!PrepareOutput(*injectionOut, FLOAT32, injDims, deviceId)) return false;
    }
    if ((reinterpret_cast<uintptr_t>(hyperInput.cudaData) & 15) != 0 ||
        (residualOut && (reinterpret_cast<uintptr_t>(residualOut->cudaData) & 15) != 0)) {
        return false;
    }

    const auto stream = cudaStreamPerThread;
    const auto *hIn = static_cast<const float *>(hyperInput.cudaData);
    const auto *bIn = blockInput ? static_cast<const half *>(blockInput->cudaData) : nullptr;
    const auto *opW = outProjWeight ? static_cast<const half *>(outProjWeight->cudaData) : nullptr;
    const auto *pInj = prevInjection ? static_cast<const float *>(prevInjection->cudaData) : nullptr;
    const auto *nW = static_cast<const float *>(normWeight.cudaData);
    const auto *dW = static_cast<const half *>(downWeight.cudaData);
    const auto *uW = static_cast<const half *>(upWeight.cudaData);
    const auto *iW = injectWeight ? static_cast<const half *>(injectWeight->cudaData) : nullptr;
    auto *rOut = residualOut ? static_cast<float *>(residualOut->cudaData) : nullptr;
    auto *iOut = injectionOut ? static_cast<float *>(injectionOut->cudaData) : nullptr;

    if (fp8Mix) {
        Sm70HyperMixPeerBuffers peers{};
        if (outProjWeight && (!GetSm70HyperMixPeerBuffers(deviceId, peers) || peers.worldSize != 2))
            return false;
        auto fp8 = [](const Data &w) {
            return fp8_fused::FloatWeight(w, FastllmCudaBlockFp8Scales(const_cast<Data &>(w)));
        };
        auto down = fp8(downWeight), up = fp8(upWeight), inj = fp8(*injectWeight);
        if (!down.scales || !up.scales || !inj.scales) return false;
        if (outProjWeight) {
            const auto op = fp8(*outProjWeight);
            if (!op.scales) return false;
            Sm75Fp8OutputHyperMix<true><<<64, 512, 0, stream>>>(
                hIn, bIn, op, pInj, nW, down, up, inj, rOut, static_cast<float *>(mixedOut.cudaData),
                iOut, peers, ws, eps);
        } else {
            Sm75Fp8OutputHyperMix<false><<<64, 512, 0, stream>>>(
                hIn, nullptr, {}, nullptr, nW, down, up, inj, nullptr, static_cast<half *>(mixedOut.cudaData),
                iOut, peers, ws, eps);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Fast path: 16-warp coalesced exact-FP16 4-page uint4 sentinel 1-hop HyperMix (TP4 & TP2)
    // and local 0-peer fused HyperMix (TP1).
    Sm70HyperMixPeerBuffers sentPeers{};
    // Only the local HC consumer uses the Blackwell 4x8 interleave.
    // Unaligned and peer inputs must not consume this packed layout.
    if ((FastllmCudaRuntimeArch() == 89 || FastllmCudaRuntimeArch() == 120) &&
        (usePeer || (outProjK % 512) != 0)) return false;
    if (direct && (reinterpret_cast<uintptr_t>(mixedOut.cudaData) & 15) != 0) return false;
    const bool fp8Out = outProjWeight && outProjWeight->dataType == FP8_E4M3;
    const bool packedPeer = usePeer && (reinterpret_cast<uintptr_t>(mixedOut.cudaData) & 15) == 0 &&
        GetSm70HyperMixPeerBuffers(deviceId, sentPeers);
    const bool packedLocal = !usePeer && !allowPeerShard &&
        (reinterpret_cast<uintptr_t>(mixedOut.cudaData) & 15) == 0;
    if (fp8Out && !fp8) {
        const int world = packedPeer ? sentPeers.worldSize : (packedLocal ? 1 : 0);
        if (FastllmCudaRuntimeArch() != 70 || !injectWeight || mixedType != FLOAT16 || world * outProjK != 4096) return false;
    }
    if (packedPeer) {
        const uint4 *wdP = GetOrPackSm70HyperMixDown(deviceId, sentPeers.rank, sentPeers.worldSize, downWeight);
        const uint4 *wuP = GetOrPackSm70HyperMixUp(deviceId, sentPeers.rank, sentPeers.worldSize, upWeight);
        const half *injP = iW ? GetOrPackSm70HyperMixInject(deviceId, sentPeers.rank, sentPeers.worldSize, *injectWeight) : nullptr;
        const bool directOutput = opW && !fp8Out && UseDirectTp2OutputProjection(sentPeers.worldSize, outProjK);
        const uint4 *opP = directOutput ? reinterpret_cast<const uint4 *>(opW) :
                           opW ? GetOrPackSm70HyperMixOutProj(deviceId, *outProjWeight, outProjK) : nullptr;
        if (wdP && wuP && (!iW || injP) && (!opW || opP)) {
            if (fp8Out) {
                if (sentPeers.worldSize == 2) {
                    DispatchSm70Reduction([&](auto policy) {
                        Qwen4Sm70FusedHyperMixTp2Kernel<true, true, true, false, half, decltype(policy)::value, false, true>
                            <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                                static_cast<half *>(mixedOut.cudaData), iOut, sentPeers, rows, outProjK, eps);
                    });
                } else {
                    Qwen4Sm70FusedHyperMixTp4Kernel<true, true, true, false, half, true>
                        <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<half *>(mixedOut.cudaData), iOut, sentPeers, rows, outProjK, eps);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            auto launchPeerHyperMix = [&](auto hbTag, auto hoTag, auto hiTag, auto apTag) {
                constexpr bool HB = decltype(hbTag)::value;
                constexpr bool HO = decltype(hoTag)::value;
                constexpr bool HI = decltype(hiTag)::value;
                constexpr bool AP = decltype(apTag)::value;
                if (sentPeers.worldSize == 2) {
                    DispatchSm70Reduction([&](auto policy) {
                        constexpr bool Ordered = decltype(policy)::value;
                        auto run = [&](auto *out, auto rowMajor) {
                            using T = std::remove_pointer_t<decltype(out)>;
                            Qwen4Sm70FusedHyperMixTp2Kernel<HB, HO, HI, AP, T, Ordered, decltype(rowMajor)::value>
                                <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                                                         out, iOut, sentPeers, rows, outProjK, eps);
                        };
                        auto dispatch = [&](auto *out) {
                            if constexpr (HO) {
                                if (directOutput) return run(out, std::true_type{});
                            }
                            run(out, std::false_type{});
                        };
                        if (mixedType == FLOAT16) dispatch(static_cast<half *>(mixedOut.cudaData));
                        else dispatch(static_cast<float *>(mixedOut.cudaData));
                    });
                } else {
                    if (mixedType == FLOAT16) {
                        Qwen4Sm70FusedHyperMixTp4Kernel<HB, HO, HI, AP, half><<<64, 512, 0, stream>>>(
                            hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<half *>(mixedOut.cudaData), iOut, sentPeers, rows, outProjK, eps);
                    } else {
                        Qwen4Sm70FusedHyperMixTp4Kernel<HB, HO, HI, AP, float><<<64, 512, 0, stream>>>(
                            hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<float *>(mixedOut.cudaData), iOut, sentPeers, rows, outProjK, eps);
                    }
                }
            };
            if (!blockInput) {
                if (injectWeight) launchPeerHyperMix(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
                else launchPeerHyperMix(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            } else if (outProjWeight) {
                if (injectWeight) launchPeerHyperMix(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
                else launchPeerHyperMix(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            } else if (arPrepushed) {
                if (injectWeight) launchPeerHyperMix(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
                else launchPeerHyperMix(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
                prepushGuard.armed = false;
            } else {
                if (injectWeight) launchPeerHyperMix(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
                else launchPeerHyperMix(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            }
            return cudaGetLastError() == cudaSuccess;
        }
        // Never pass FP8 storage to the unpacked FP16 fallback.
        if (fp8Out) return false;
    } else if (packedLocal) {
        const half *injP = direct ? iW : iW ? GetOrPackSm70HyperMixInject(deviceId, 0, 1, *injectWeight) : nullptr;
        bool compact = false;
        const bool tryCompact = local && arch == 89 && rows == 8 && mixedType == FLOAT16 &&
            iW && !sharedBlock && !Sm70StrictReduction();
        const uint4 *opP = direct ? reinterpret_cast<const uint4 *>(opW) :
            opW ? GetOrPackSm70HyperMixOutProj(deviceId, *outProjWeight, outProjK, tryCompact ? &compact : nullptr) : nullptr;
        if (tryCompact && !direct && !floatBlock && blockInput && injP && (!opW || compact)) {
            if (const uint4 *mix = GetAdaHcMix(deviceId, downWeight, upWeight)) {
                auto launchMix = [&](auto projected) {
                    constexpr bool project = decltype(projected)::value;
                    Qwen4Sm70FusedHyperMixLocalKernel<true, project, true, half, false, false, project, true>
                        <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, mix, nullptr, injP, rOut,
                            static_cast<half *>(mixedOut.cudaData), iOut, ws, rows, outProjK, eps);
                };
                if (compact) launchMix(std::true_type{});
                else launchMix(std::false_type{});
                return cudaGetLastError() == cudaSuccess;
            }
        }
        const uint4 *wdP = direct ? reinterpret_cast<const uint4 *>(dW) : GetOrPackSm70HyperMixDown(deviceId, 0, 1, downWeight);
        if (local && !wdP) {
            // RowMajor applies to every weight, including any packed before the down projection.
            direct = true;
            wdP = reinterpret_cast<const uint4 *>(dW);
            injP = iW;
            opP = reinterpret_cast<const uint4 *>(opW);
            compact = false;
        }
        const uint4 *wuP = direct ? reinterpret_cast<const uint4 *>(uW) : GetOrPackSm70HyperMixUp(deviceId, 0, 1, upWeight);
        if (wdP && wuP && (!iW || injP) && (!opW || opP)) {
            if (compact) {
                Qwen4Sm70FusedHyperMixLocalKernel<true, true, true, half, false, false, true>
                    <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                        static_cast<half *>(mixedOut.cudaData), iOut, ws, rows, outProjK, eps);
                return cudaGetLastError() == cudaSuccess;
            }
            // Eight rows fit in the local kernel. Keep the wider path for
            // direct-layout inputs and a separate shared expert residual.
            if (local && (direct || sharedBlock || (arch == 120 && (floatBlock || rows >= 8)))) {
                const int groups = (rows + 31) / 32;
                auto *pool = VerifyTiles<HcBatch>(deviceId, groups);
                if (!pool) return false;
                auto launch = [&](auto tile, auto native, const auto &scaleTable) {
                    using ScaleTable = std::decay_t<decltype(scaleTable)>;
                    constexpr bool pdl = std::is_same_v<ScaleTable, HcVerifyScales>;
                    return LaunchVerifyKernel<pdl>(
                        Qwen4VerifyHyperMix<decltype(tile)::value, decltype(native)::value, ScaleTable>,
                        dim3(64, groups), dim3(512), stream,
                        hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut, mixedOut.cudaData,
                        iOut, pool, rows, outProjK, eps, mixedType == FLOAT16, floatBlock,
                        sharedBlock ? static_cast<const float *>(sharedBlock->cudaData) : nullptr, scaleTable);
                };
                auto dispatch = [&](auto tile) {
                    if (fp8) return launch(tile, std::true_type{}, scales);
                    if (direct) return launch(tile, std::true_type{}, NoBlockScales{});
                    return launch(tile, std::false_type{}, NoBlockScales{});
                };
                if (rows <= 16) return dispatch(std::integral_constant<int, 16>{});
                return dispatch(std::integral_constant<int, 32>{});
            }
            if (fp8Out) {
                DispatchSm70Reduction([&](auto policy) {
                    Qwen4Sm70FusedHyperMixLocalKernel<true, true, true, half, decltype(policy)::value, true>
                        <<<64, 512, 0, stream>>>(hIn, bIn, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<half *>(mixedOut.cudaData), iOut, ws, rows, outProjK, eps);
                });
                return cudaGetLastError() == cudaSuccess;
            }
            auto launchLocal = [&](auto hbTag, auto hoTag, auto hiTag, const auto *block) {
                constexpr bool HB = decltype(hbTag)::value;
                constexpr bool HO = decltype(hoTag)::value;
                constexpr bool HI = decltype(hiTag)::value;
                DispatchSm70Reduction([&](auto policy) {
                    constexpr bool Ordered = decltype(policy)::value;
                    if (mixedType == FLOAT16) {
                        Qwen4Sm70FusedHyperMixLocalKernel<HB, HO, HI, half, Ordered><<<64, 512, 0, stream>>>(
                            hIn, block, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<half *>(mixedOut.cudaData), iOut, ws, rows, outProjK, eps);
                    } else {
                        Qwen4Sm70FusedHyperMixLocalKernel<HB, HO, HI, float, Ordered><<<64, 512, 0, stream>>>(
                            hIn, block, opP, pInj, nW, wdP, wuP, injP, rOut,
                            static_cast<float *>(mixedOut.cudaData), iOut, ws, rows, outProjK, eps);
                    }
                });
            };
            if (!blockInput) {
                if (injectWeight) launchLocal(std::false_type{}, std::false_type{}, std::true_type{}, bIn);
                else launchLocal(std::false_type{}, std::false_type{}, std::false_type{}, bIn);
            } else if (outProjWeight) {
                if (injectWeight) launchLocal(std::true_type{}, std::true_type{}, std::true_type{}, bIn);
                else launchLocal(std::true_type{}, std::true_type{}, std::false_type{}, bIn);
            } else if (floatBlock) {
                const auto *x = static_cast<const float *>(blockInput->cudaData);
                if (injectWeight) launchLocal(std::true_type{}, std::false_type{}, std::true_type{}, x);
                else launchLocal(std::true_type{}, std::false_type{}, std::false_type{}, x);
            } else {
                if (injectWeight) launchLocal(std::true_type{}, std::false_type{}, std::true_type{}, bIn);
                else launchLocal(std::true_type{}, std::false_type{}, std::false_type{}, bIn);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (blockInput) return false;
    }

    if (floatBlock || fp8 || fp8Out || rows > 8) return false;
    // Legacy Qwen4Sm70FusedHyperMixTp4UnpackedKernel peer mode assumes four ranks and tagged-u64 slots
    // (never sentinel-prepushed W2 data). Return false on TP2 or when arPrepushed is set
    // so prepushGuard drains arSent and the caller executes the standard AllReduce fallback.
    if (fp8Hc || (usePeer && (peer.worldSize != 4 || arPrepushed))) {
        return false;
    }

    auto launch = [&](auto hasBlockTag, auto hasOutProjTag, auto hasInjectTag, auto usePeerTag) {
        constexpr bool HB = decltype(hasBlockTag)::value;
        constexpr bool HO = decltype(hasOutProjTag)::value;
        constexpr bool HI = decltype(hasInjectTag)::value;
        constexpr bool UP = decltype(usePeerTag)::value;
        if (mixedType == FLOAT16) {
            Qwen4Sm70FusedHyperMixTp4UnpackedKernel<HB, HO, HI, UP, half><<<64, 256, 0, stream>>>(
                hIn, bIn, opW, pInj, nW, dW, uW, iW, rOut,
                static_cast<half *>(mixedOut.cudaData), iOut, ws, peerPtrs, rows, outProjK, eps);
        } else {
            Qwen4Sm70FusedHyperMixTp4UnpackedKernel<HB, HO, HI, UP, float><<<64, 256, 0, stream>>>(
                hIn, bIn, opW, pInj, nW, dW, uW, iW, rOut,
                static_cast<float *>(mixedOut.cudaData), iOut, ws, peerPtrs, rows, outProjK, eps);
        }
    };

    if (!blockInput) {
        if (usePeer) {
            if (injectWeight) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            else launch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            if (injectWeight) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
    } else if (outProjWeight) {
        if (injectWeight) launch(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
    } else {
        if (injectWeight) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
    }
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Direct 2..4-Output SM70 FP16 MultiLinear (writes directly to each output)
// ============================================================================
namespace {

__device__ __forceinline__ uint4 MultiLinLoadA8(const half * __restrict__ ptr) {
    return __ldg(reinterpret_cast<const uint4 *>(ptr));
}

// A tile contains eight output channels. Each warp consumes 512 input columns.
template<class Scalar, bool Compact = false>
__global__ void PackSm70MultiLinear4Tile8ContigKernel(
        const Scalar * __restrict__ w0, const Scalar * __restrict__ w1,
        const Scalar * __restrict__ w2, const Scalar * __restrict__ w3,
        int c1, int c2, int c3,
        uint4 * __restrict__ dst, int *invalid = nullptr) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tile = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const int globalCol = tile * 8 + rLane;
    const Scalar * __restrict__ wBase = w0;
    int localCol = globalCol;
    if (globalCol >= c3) {
        wBase = w3; localCol = globalCol - c3;
    } else if (globalCol >= c2) {
        wBase = w2; localCol = globalCol - c2;
    } else if (globalCol >= c1) {
        wBase = w1; localCol = globalCol - c1;
    }
    const Scalar * __restrict__ wRow = wBase + size_t(localCol) * 2048 + warp * 512 + qp * 8;
    if constexpr (sizeof(Scalar) == 1) {
        // Pair two consecutive FP8 fragments in one 128-bit transaction.
        uint4 *out = dst + size_t(tile) * 1024 + tid;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const auto lo = *reinterpret_cast<const uint2 *>(wRow + st * 64);
            const auto hi = *reinterpret_cast<const uint2 *>(wRow + st * 64 + 32);
            out[st * 128] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else if constexpr (Compact) {
#if QWEN4_VERIFY_MMA
        PackAda13<128>([&](int i) { return reinterpret_cast<const uint4 *>(wRow)[i * 4]; },
                       dst + size_t(tile) * 1664 + tid, invalid);
#endif
    } else {
        uint4 *out = dst + size_t(tile) * 2048 + tid;
#pragma unroll 4
        for (int st = 0; st < 16; ++st)
            out[st * 128] = *reinterpret_cast<const uint4 *>(wRow + st * 32);
    }
#endif
}

struct Sm70BatchConv1DItem {
    float *state;
    half *captureOut;
    int startRow;
    int seqLen;
};
struct Qwen4ProjectionWeights {
    const half *w[4];
};

template <bool Exact8, bool Conv = false, bool RowMajor = false, bool Fp8 = false, bool Compact = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// Two balanced waves for a 6176-column projection on 68 SMs.
__global__ __launch_bounds__(128, 6)
#else
__global__ __launch_bounds__(128, 8)
#endif
void Qwen4Sm70MultiLinear4Packed8ContigKernel(
        const half * __restrict__ input,
        const uint4 * __restrict__ packedW,
        half * __restrict__ o0, half * __restrict__ o1,
        half * __restrict__ o2, half * __restrict__ o3,
        int c1, int c2, int c3,
        int n0, int n1, int n2, int n3,
        int rows, const Sm70BatchConv1DItem *items = nullptr, const float *conv = nullptr,
        float *convolved = nullptr, int width = 0, Qwen4ProjectionWeights original = {}) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int rowsPerTile = 16;
    const int rowStart = int(blockIdx.x) * rowsPerTile;
    input += size_t(rowStart) * 2048;
    rows = min(rows - rowStart, rowsPerTile);
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3 (each warp owns 512 K in 16 steps of 32)
    const int lane = tid & 31;
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const bool validRow = Exact8 ? true : (rLane < rows);
    const int colBase = blockIdx.y * 8;
#if QWEN4_VERIFY_MMA
    const uint4 *wPtr;
    if constexpr (RowMajor) {
        const int col = colBase + rLane;
        const half *w = col >= c3 ? original.w[3] : col >= c2 ? original.w[2] :
                        col >= c1 ? original.w[1] : original.w[0];
        const int offset = col >= c3 ? c3 : col >= c2 ? c2 : col >= c1 ? c1 : 0;
        wPtr = reinterpret_cast<const uint4 *>(w) + size_t(col - offset) * 256 + warp * 64 + qp;
    } else {
        wPtr = packedW + size_t(blockIdx.y) * (Compact ? 1664 : 2048) + tid;
    }
    __shared__ float smem[4][128];
    float frag[4] = {};
    // Transpose the MMA: the M=16 operand carries two octets of rows.
    // The eight output channels share the same packed weights.
    const uint4 *src = reinterpret_cast<const uint4 *>(input + rLane * 2048 + warp * 512) + qp;
    if constexpr (Compact) {
        uint4 packed[13];
#pragma unroll
        for (int i = 0; i < 13; ++i) packed[i] = __ldg(wPtr + 128*i);
        DotAda13(frag, packed, src, validRow);
    } else {
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const uint4 w = __ldg(wPtr + (RowMajor ? 4 : 128) * i);
            const uint4 a = validRow ? __ldg(src + 4*i) : make_uint4(0, 0, 0, 0);
            const uint4 b = rLane+8 < rows ? __ldg(src + 2048 + 4*i) : make_uint4(0, 0, 0, 0);
            mma16816::mma(frag, a.x, b.x, a.y, b.y, w.x, w.y);
            mma16816::mma(frag, a.z, b.z, a.w, b.w, w.z, w.w);
        }
    }
    *reinterpret_cast<float2 *>(&smem[warp][lane*2]) = make_float2(frag[0], frag[1]);
    *reinterpret_cast<float2 *>(&smem[warp][64+lane*2]) = make_float2(frag[2], frag[3]);
#else
    const half * __restrict__ xRow =
        validRow ? (input + size_t(rLane) * 2048 + warp * 512 + qp * 8) : nullptr;
    float acc[8] = {};
    if constexpr (Fp8) {
        const uint4 *wp = packedW + size_t(blockIdx.y) * 1024 + tid;
        const auto *scales = reinterpret_cast<const float4 *>(packedW + size_t(gridDim.y) * 1024);
        const float4 scale = __ldg(scales + blockIdx.y * 4 + warp);
        const float factors[] = {scale.x, scale.y, scale.z, scale.w};
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            float partial[8] = {};
#pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                const int st = group * 2 + slice;
                const uint4 b = LoadGlobalCsU4(wp + st * 128);
                const uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + st * 64)) : uint4{};
                const uint4 a1 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + st * 64 + 32)) : uint4{};
                Sm70AccumulateFp8(partial, a0, make_uint2(b.x, b.y));
                Sm70AccumulateFp8(partial, a1, make_uint2(b.z, b.w));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = fmaf(partial[i], factors[group], acc[i]);
        }
    } else {
        const uint4 * __restrict__ wPtr = packedW + size_t(blockIdx.y) * 2048 + tid;

        uint4 w0 = LoadGlobalCsU4(wPtr);
        uint4 a0 = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int st = 0; st < 15; ++st) {
            const uint4 wN = LoadGlobalCsU4(wPtr + (st + 1) * 128);
            const uint4 aN = validRow ? __ldg(reinterpret_cast<const uint4 *>(xRow + (st + 1) * 32))
                                      : make_uint4(0u, 0u, 0u, 0u);
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            w0 = wN; a0 = aN;
        }
        fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
        fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }

    __shared__ float smem[4][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[warp][rr * 8 + cc] = acc[i];
        }
    }
#endif
    __syncthreads();

    if constexpr (Conv) {
        if (colBase < c1) {
            // All tokens for a request belong to the same warp group. Read
            // history once and update it after all convolution rows are ready.
            __shared__ half raw[128];
            if (tid < rows * 8)
                raw[tid] = __float2half_rn((smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]));
            __syncthreads();
            if (tid < rows * 8) {
                const int t = tid >> 3, col = tid & 7, ch = colBase + col;
                const int local = t % width;
                const auto item = items[(rowStart + t)/width];
                const float4 w = __ldg(reinterpret_cast<const float4 *>(conv) + ch);
                auto *history = reinterpret_cast<float4 *>(item.state) + ch;
                float4 old = *history;
                float a = local >= 3 ? __half2float(raw[(t-3)*8+col]) :
                          local == 2 ? old.w : local == 1 ? old.z : old.y;
                float b = local >= 2 ? __half2float(raw[(t-2)*8+col]) : local == 1 ? old.w : old.z;
                float c = local >= 1 ? __half2float(raw[(t-1)*8+col]) : old.w;
                const float d = __half2float(raw[tid]);
                float val = fastllm::cuda_conv::Accumulate<half, false>(0.f, a, w.x);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, b, w.y);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, c, w.z);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, d, w.w);
                convolved[size_t(rowStart+t)*n0+ch] = val / (1.f + expf(-val));
                if (item.captureOut) item.captureOut[local*n0+ch] = raw[tid];
            }
            __syncthreads();
            if (tid < rows) {
                // Width eight leaves the final four history rows entirely in the new block.
                const auto item = items[(rowStart+tid)/8];
                const int i = tid & 7;
                const half *p = raw + (tid & ~7) * 8 + i;
                reinterpret_cast<float4 *>(item.state)[colBase+i] = make_float4(
                    __half2float(p[32]), __half2float(p[40]), __half2float(p[48]), __half2float(p[56]));
            }
            return;
        }
    }
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
        const int globalCol = colBase + cc;
        half *outPtr = o0;
        int localCol = globalCol;
        int outWidth = n0;
        if (globalCol >= c3) {
            outPtr = o3; localCol = globalCol - c3; outWidth = n3;
        } else if (globalCol >= c2) {
            outPtr = o2; localCol = globalCol - c2; outWidth = n2;
        } else if (globalCol >= c1) {
            outPtr = o1; localCol = globalCol - c1; outWidth = n1;
        }
        outPtr[size_t(rowStart + rr) * outWidth + localCol] = __float2half_rn(sum);
    }
#endif
}

struct Sm70BatchGdnSeqItem {
    float *state;
    float *nextState;
    float *updates;
    void *alphaCap;
    void *betaCap;
    const float *pendingUpdates;
    int startRow;
    int seqLen;
    int pendingCommitted;
};

__device__ __forceinline__ float FastSiluPromotedSm70(float x) {
    const float e = expf(-x);
    if (!isfinite(e)) return 0.0f;
#if __CUDA_ARCH__ == 1200
    return x / (1.0f + e);
#else
    const double den = 1.0 + double(e);
    double rcp;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(rcp) : "d"(den));
    rcp = __fma_rn(rcp, __fma_rn(-den, rcp, 1.0), rcp);
    double q = double(x) * rcp;
    q = __fma_rn(__fma_rn(-q, den, double(x)), rcp, q);
    return float(q);
#endif
}

template <typename InT, typename OutT, bool FullTile, bool GdnConv = false>
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70MultiLinear4Kernel(
        const InT * __restrict__ input,
        const half * __restrict__ w0, const half * __restrict__ w1,
        const half * __restrict__ w2, const half * __restrict__ w3,
        OutT * __restrict__ o0, OutT * __restrict__ o1,
        OutT * __restrict__ o2, OutT * __restrict__ o3,
        int c1, int c2, int c3,
        int n0, int n1, int n2, int n3,
        int rows, int K, const float *convWeight = nullptr,
        const Sm70BatchConv1DItem *convSpec = nullptr) {
#if QWEN4_LOCAL_FUSION_IMAGE
    // Stream weights once per verify tile. Keep activations in the read-only cache.
    if constexpr (FullTile) {
        rows = 8;
        K = 2048;
    }
    auto loadWeight = [](const uint4 *p) {
        if constexpr (FullTile) return __ldcs(p);
        return __ldg(p);
    };
    const int tid = threadIdx.x;
    const int kWarp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);

    const int globalColBase = blockIdx.x * 8;
    const half * __restrict__ wBase = w0;
    OutT * __restrict__ outPtr = o0;
    int localColBase = globalColBase;
    int outWidth = n0;
    if (globalColBase >= c3) {
        wBase = w3; outPtr = o3; localColBase = globalColBase - c3; outWidth = n3;
    } else if (globalColBase >= c2) {
        wBase = w2; outPtr = o2; localColBase = globalColBase - c2; outWidth = n2;
    } else if (globalColBase >= c1) {
        wBase = w1; outPtr = o1; localColBase = globalColBase - c1; outWidth = n1;
    }

    const half * __restrict__ wRow = wBase + size_t(localColBase + rLane) * K;
    const bool validRow = (rLane < rows);
    const InT * __restrict__ xRow = validRow ? (input + size_t(rLane) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perWarp = totalSteps >> 2;
    const int rem = totalSteps & 3;
    const int sBegin = kWarp * perWarp + (kWarp < rem ? kWarp : rem);
    const int sEnd = sBegin + perWarp + (kWarp < rem ? 1 : 0);

    float acc[8] = {};
    int s = sBegin;
    constexpr int unrollPairs = FullTile ? 4 : 1;
#pragma unroll unrollPairs
    for (; s + 1 < sEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const uint4 wv0 = loadWeight(reinterpret_cast<const uint4 *>(wRow + kOff0));
        const uint4 wv1 = loadWeight(reinterpret_cast<const uint4 *>(wRow + kOff0 + 32));
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            a0 = MultiLinLoadA8(xRow + kOff0);
            a1 = MultiLinLoadA8(xRow + kOff0 + 32);
        }
        fp16_mma884::Mma884(acc, a0.x, a0.y, wv0.x, wv0.y);
        fp16_mma884::Mma884(acc, a0.z, a0.w, wv0.z, wv0.w);
        fp16_mma884::Mma884(acc, a1.x, a1.y, wv1.x, wv1.y);
        fp16_mma884::Mma884(acc, a1.z, a1.w, wv1.z, wv1.w);
    }
    for (; s < sEnd; ++s) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 wv = loadWeight(reinterpret_cast<const uint4 *>(wRow + kOff));
        uint4 a = make_uint4(0, 0, 0, 0);
        if (validRow) a = MultiLinLoadA8(xRow + kOff);
        fp16_mma884::Mma884(acc, a.x, a.y, wv.x, wv.y);
        fp16_mma884::Mma884(acc, a.z, a.w, wv.z, wv.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }

    __shared__ float smem[4][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();

    if constexpr (GdnConv) {
        // One CTA owns all eight input rows for eight QKV channels. Round
        // exactly once before the causal filter and save the raw rollback tile.
        if (globalColBase < c1) {
            const int ch = globalColBase + (tid & 7);
            const int t = tid >> 3;
            const auto &conv = convSpec[0];
            float4 *history = reinterpret_cast<float4 *>(conv.state) + ch;
            if (tid < 64) {
                const float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
                const half raw = __float2half_rn(sum);
                smem[0][tid] = __half2float(raw);
                if (conv.captureOut) conv.captureOut[t * n0 + ch] = raw;
            }
            __syncthreads();
            // Stage history separately so the writers cannot race the first three rows.
            if (tid < 8) {
                const float4 h = *history;
                smem[1][tid] = h.y;
                smem[1][8 + tid] = h.z;
                smem[1][16 + tid] = h.w;
                *history = make_float4(smem[0][32 + tid], smem[0][40 + tid],
                                       smem[0][48 + tid], smem[0][56 + tid]);
            }
            __syncthreads();
            if (tid < 64) {
                const float4 w = __ldg(reinterpret_cast<const float4 *>(convWeight) + ch);
                const float a = t < 3 ? smem[1][tid] : smem[0][tid - 24];
                const float b = t < 2 ? smem[1][tid + 8] : smem[0][tid - 16];
                const float c = t < 1 ? smem[1][tid + 16] : smem[0][tid - 8];
                float v = fastllm::cuda_conv::Accumulate<half, false>(0.f, a, w.x);
                v = fastllm::cuda_conv::Accumulate<half, false>(v, b, w.y);
                v = fastllm::cuda_conv::Accumulate<half, false>(v, c, w.z);
                v = fastllm::cuda_conv::Accumulate<half, false>(v, smem[0][tid], w.w);
                reinterpret_cast<float *>(o0)[t * n0 + ch] = FastSiluPromotedSm70(v);
            }
            return;
        }
    }
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
        const size_t outIdx = size_t(rr) * outWidth + localColBase + cc;
        if constexpr (std::is_same_v<OutT, half>) {
            outPtr[outIdx] = __float2half_rn(sum);
        } else {
            outPtr[outIdx] = sum;
        }
    }
#endif
}

// ============================================================================
// Single-Kernel SM70 GDN Verify
// ============================================================================
// On Turing the promoted SiLU dominates repeated Q/K work. Compute all QKV
// convolutions once, keeping the previous four samples and SiLU rounding.
__global__ void Qwen4Sm75GdnQkvKernel(
        const half *__restrict__ qkvRaw, const float *__restrict__ convWeight,
        const Sm70BatchConv1DItem *__restrict__ convSpec,
        const Sm70BatchGdnSeqItem *__restrict__ gdnSpec,
        Sm70HyperMixWorkspace *__restrict__ ws, int keyHeads, int valueHeads) {
#if QWEN4_GDN_PRECONVOLVED
    const int c = threadIdx.x & 31;
    const int ch = blockIdx.x * 32 + c;
    const int tok = threadIdx.x >> 5;
    const int width = (2 * keyHeads + valueHeads) * 128;
    const auto &conv = convSpec[0];
    const auto &spec = gdnSpec[0];
    const int sequence = spec.seqLen;
    auto *history = reinterpret_cast<float4 *>(conv.state) + ch;
    const float4 w = __ldg(reinterpret_cast<const float4 *>(convWeight) + ch);
    __shared__ float samples[12][32];
    if (tok == 0) {
        const float4 h = *history;
        samples[0][c] = h.x; samples[1][c] = h.y; samples[2][c] = h.z; samples[3][c] = h.w;
    }
    if (tok < sequence) {
        const half raw = __ldg(qkvRaw + (spec.startRow + tok) * width + ch);
        if (conv.captureOut) conv.captureOut[tok * width + ch] = raw;
        samples[4 + tok][c] = __half2float(raw);
    }
    __syncthreads();
    if (tok >= sequence) return;
    float val = fastllm::cuda_conv::Accumulate<half, false>(0.f, samples[tok + 1][c], w.x);
    val = fastllm::cuda_conv::Accumulate<half, false>(val, samples[tok + 2][c], w.y);
    val = fastllm::cuda_conv::Accumulate<half, false>(val, samples[tok + 3][c], w.z);
    val = fastllm::cuda_conv::Accumulate<half, false>(val, samples[tok + 4][c], w.w);
    ws->gdnQkv[tok * width + ch] = FastSiluPromotedSm70(val);
    if (tok == 0) {
        *history = make_float4(samples[sequence][c], samples[sequence + 1][c],
                               samples[sequence + 2][c], samples[sequence + 3][c]);
    }
#endif
}

// 64-CTA 512-thread warp-local GDN Verify (dim3(8, 8), VTILE=16, 64B coalesced .cs state).
__global__ __launch_bounds__(512, 2)
void Qwen4Sm70GdnVerifyFusedKernel(
        const half * __restrict__ qkvRaw, const float *convolved,
        const half * __restrict__ zGate,
        const half * __restrict__ betaRaw,
        const half * __restrict__ alphaRaw,
        const float * __restrict__ convWeight,
        const float * __restrict__ aLog,
        const float * __restrict__ dtBias,
        const float * __restrict__ normWeight,
        const Sm70BatchConv1DItem * __restrict__ convSpec,
        const Sm70BatchGdnSeqItem * __restrict__ gdnSpec,
        half * __restrict__ coreOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        int keyHeads, int valueHeads, float recurrentEps, float normEps, float inverseHead) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int KEY_DIM = 128;
    constexpr int VALUE_DIM = 128;
    constexpr int VTILE = 16;

    const int tile = blockIdx.x;      // 0..7 (x-fastest for deadlock-free QK write)
    const int valueHead = blockIdx.y; // 0..valueHeads-1 (8, 16, or 32)
    const int tid = threadIdx.x;      // 0..511
    const int warp = tid >> 5;        // 0..15 (1 warp owns 1 V channel)
    const int lane = tid & 31;        // 0..31 (1 lane owns 4 K rows via float4)

    const int repeat = valueHeads / keyHeads;
    const int keyHead = valueHead / repeat;
    const int vBase = tile * VTILE;
    const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
    ws += blockIdx.z;
#if QWEN4_GDN_PRECONVOLVED
    if (!convolved) convolved = ws->gdnQkv;
#else
    const Sm70BatchConv1DItem cItem = convSpec[blockIdx.z];
#endif
    const Sm70BatchGdnSeqItem gItem = gdnSpec[blockIdx.z];
    const int rowBase = gItem.startRow;
    const int sequence = gItem.seqLen;

    __shared__ __align__(16) float sState[VTILE][KEY_DIM + 4]; // 8448 B, 0 bank conflicts!
    __shared__ __align__(16) float sQ[8][KEY_DIM];
    __shared__ __align__(16) float sK[8][KEY_DIM];
    __shared__ float sV[8][VTILE];
#if QWEN4_GDN_PRECONVOLVED
    // One previous update is shared by all 16 value warps in the block.
    __shared__ float sPending[8][KEY_DIM + VTILE + 4];  // key, 16 deltas, decay, padding
#else
    __shared__ float sVBuf[VTILE][12];
#endif
    __shared__ float sB[8];
    __shared__ float sG[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ float sTileCore[8][VTILE];
    __shared__ float sDelta[8][VTILE];
#else
    __shared__ float sTileSq[8][VTILE];
#endif

    // Non-blocking float4 LDG.CS.128 into register BEFORE Phase 1 -> 100% overlapped with Conv1D + L2Norm!
    float *headState = gItem.state + uint64_t(valueHead) * KEY_DIM * VALUE_DIM;
    const int sRow = tid >> 2;  // 0..127 (K row)
    const int sV4  = tid & 3;   // 0..3 (4 float4s = 16 V cols)
    float4 myState4 = LoadGlobalCsF32x4(
        reinterpret_cast<const float4 *>(headState + uint64_t(sRow) * VALUE_DIM + vBase) + sV4);

#if !QWEN4_GDN_PRECONVOLVED
    // ------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // Warps 8..15 stage one committed update each. The first convolution
    // barrier also makes the shared K, V tile and decay visible to all warps.
    __shared__ __align__(16) float sPending[8][KEY_DIM + VTILE + 4];
    const int upd = warp - 8;
    const int elem = lane;
    if (gItem.pendingUpdates && upd >= 0 && upd < gItem.pendingCommitted) {
        const float *u = gItem.pendingUpdates +
            (uint64_t(upd) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
        sPending[upd][elem] = __ldg(u + elem);
        sPending[upd][elem + 32] = __ldg(u + elem + 32);
        sPending[upd][elem + 96] = __ldg(u + elem + 96);
        sPending[upd][elem + 64] = __ldg(u + elem + 64);
        if (elem < VTILE) sPending[upd][KEY_DIM + elem] = __ldg(u + KEY_DIM + vBase + elem);
        if (elem == VTILE) sPending[upd][KEY_DIM + VTILE] = __ldg(u + KEY_DIM + VALUE_DIM);
    }
#endif

    // Phase 1: Parallel Conv1D(QK) in warps 0..7 + V/Gates load in warps 8..15!
    // ------------------------------------------------------------------------
    float4 *histBase4 = reinterpret_cast<float4 *>(cItem.state);
    const bool ownsQKWrite = ((valueHead % repeat) == (repeat - 1) && tile == 7);
    half *capBase = cItem.captureOut;
#endif
    half *reqAlphaCap = static_cast<half *>(gItem.alphaCap);
    half *reqBetaCap = static_cast<half *>(gItem.betaCap);
    float *reqUpdates = gItem.updates;

#if QWEN4_GDN_PRECONVOLVED
    if (gItem.pendingUpdates) {
        const int count = min(8, gItem.pendingCommitted);
        // Round up to five warps per record so a warp never straddles updates.
        for (int idx = tid; idx < count * 160; idx += 512) {
            const int pt = idx / 160;
            const int c = idx % 160;
            if (c <= KEY_DIM + VTILE) {
                const float *u = gItem.pendingUpdates +
                    (uint64_t(pt) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                sPending[pt][c] = __ldg(u + (c == KEY_DIM + VTILE ? KEY_DIM + VALUE_DIM :
                                              c >= KEY_DIM ? c + vBase : c));
            }
        }
    }
    if (tid >= 256) {
        const int t2 = tid - 256;
        if (t2 < sequence * VTILE) {
            sV[t2 >> 4][t2 & 15] = convolved[(t2 >> 4) * qkvChannels + (2 * keyHeads + valueHead) * 128 + vBase + (t2 & 15)];
        }
#else
    const int chVBase = (2 * keyHeads + valueHead) * KEY_DIM + vBase;
    float4 wV = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float h_0 = 0.0f, h_1 = 0.0f, h_2 = 0.0f, h_3 = 0.0f;
    int chQK = 0;

    if (tid < 256) {
        const bool isK = (tid >= 128);
        const int cLocal = tid & 127;
        chQK = (isK ? (keyHeads + keyHead) : keyHead) * KEY_DIM + cLocal;
        const float4 wQK = __ldg(reinterpret_cast<const float4 *>(convWeight) + chQK);
        const float4 h0 = histBase4[chQK];
        h_0 = h0.x; h_1 = h0.y; h_2 = h0.z; h_3 = h0.w;
        if (sequence == 8) {
            half rawQK[8];
#pragma unroll
            for (int tok = 0; tok < 8; ++tok) {
                rawQK[tok] = __ldg(qkvRaw + uint64_t(rowBase + tok) * qkvChannels + chQK);
            }
#pragma unroll
            for (int token = 0; token < 8; ++token) {
                if (ownsQKWrite && capBase) {
                    capBase[uint64_t(token) * qkvChannels + chQK] = rawQK[token];
                }
                const float d = __half2float(rawQK[token]);
                float val = fastllm::cuda_conv::Accumulate<half, false>(0.f, h_1, wQK.x);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, h_2, wQK.y);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, h_3, wQK.z);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, d, wQK.w);
                const float sv = FastSiluPromotedSm70(val);
                if (isK) sK[token][cLocal] = sv; else sQ[token][cLocal] = sv;
                h_0 = h_1; h_1 = h_2; h_2 = h_3; h_3 = d;
            }
        } else {
            for (int token = 0; token < sequence; ++token) {
                const half raw = __ldg(qkvRaw + uint64_t(rowBase + token) * qkvChannels + chQK);
                if (ownsQKWrite && capBase) {
                    capBase[uint64_t(token) * qkvChannels + chQK] = raw;
                }
                const float d = __half2float(raw);
                float val = fastllm::cuda_conv::Accumulate<half, false>(0.f, h_1, wQK.x);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, h_2, wQK.y);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, h_3, wQK.z);
                val = fastllm::cuda_conv::Accumulate<half, false>(val, d, wQK.w);
                const float sv = FastSiluPromotedSm70(val);
                if (isK) sK[token][cLocal] = sv; else sQ[token][cLocal] = sv;
                h_0 = h_1; h_1 = h_2; h_2 = h_3; h_3 = d;
            }
        }
    } else {
        const int t2 = tid - 256; // 0..255
        if (t2 < sequence * VTILE) {
            const int tok = t2 >> 4;
            const int c = t2 & 15;
            const half rawV = __ldg(qkvRaw + uint64_t(rowBase + tok) * qkvChannels + chVBase + c);
            wV = __ldg(reinterpret_cast<const float4 *>(convWeight) + chVBase + c);
            if (capBase) capBase[uint64_t(tok) * qkvChannels + chVBase + c] = rawV;
            sVBuf[c][4 + tok] = __half2float(rawV);
        }
        if (t2 >= 128 && (t2 - 128) < VTILE) {
            const int c = t2 - 128;
            const float4 hv = histBase4[chVBase + c];
            sVBuf[c][0] = hv.x; sVBuf[c][1] = hv.y; sVBuf[c][2] = hv.z; sVBuf[c][3] = hv.w;
        }
#endif
        if (t2 >= 160 && (t2 - 160) < sequence) {
            const int tk = t2 - 160;
            const float aLogNegExp = -expf(__ldg(aLog + valueHead));
            const float dtBiasVal = __ldg(dtBias + valueHead);
            const uint64_t gateIndex = uint64_t(rowBase + tk) * valueHeads + valueHead;
            const half rawA = __ldg(alphaRaw + gateIndex);
            const half rawB = __ldg(betaRaw + gateIndex);
            if (tile == 0) {
                if (reqAlphaCap) reqAlphaCap[uint64_t(tk) * valueHeads + valueHead] = rawA;
                if (reqBetaCap) reqBetaCap[uint64_t(tk) * valueHeads + valueHead] = rawB;
            }
            const float biasedAlpha = __half2float(rawA) + dtBiasVal;
            const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1pf(expf(biasedAlpha));
            const float betaValue = __half2float(rawB);
            sB[tk] = 1.0f / (1.0f + expf(-betaValue));
            const float gVal = expf(aLogNegExp * softplus);
            sG[tk] = gVal;
            if (reqUpdates && tile == 0) {
                reqUpdates[(uint64_t(tk) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1) + KEY_DIM + VALUE_DIM] = gVal;
            }
        }
    }
#if !QWEN4_GDN_PRECONVOLVED
    __syncthreads();
    if (tid == 0) atomicAdd(&ws->gdnKhReadDone[keyHead], 1);

    // Parallel L2Norm(QK) in warps 0..7 + V Conv1D in warps 8..11!
#endif
    if (warp < sequence) {
        const int token = warp;
#if QWEN4_GDN_PRECONVOLVED
        const float4 qv = reinterpret_cast<const float4 *>(convolved + token * qkvChannels + keyHead * 128)[lane];
        const float4 kv = reinterpret_cast<const float4 *>(convolved + token * qkvChannels + (keyHeads + keyHead) * 128)[lane];
#else
        const float4 qv = reinterpret_cast<const float4 *>(sQ[token])[lane];
        const float4 kv = reinterpret_cast<const float4 *>(sK[token])[lane];
#endif
        float qs = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float ks = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            qs += __shfl_xor_sync(0xffffffffu, qs, offset);
            ks += __shfl_xor_sync(0xffffffffu, ks, offset);
        }
        const float qScale = rsqrtf(qs / KEY_DIM + recurrentEps);
        const float kScale = rsqrtf(ks / KEY_DIM + recurrentEps);
        const float4 qn = make_float4(
            (qv.x * qScale * inverseHead) * inverseHead,
            (qv.y * qScale * inverseHead) * inverseHead,
            (qv.z * qScale * inverseHead) * inverseHead,
            (qv.w * qScale * inverseHead) * inverseHead);
        const float4 kn = make_float4(
            kv.x * kScale * inverseHead,
            kv.y * kScale * inverseHead,
            kv.z * kScale * inverseHead,
            kv.w * kScale * inverseHead);
        reinterpret_cast<float4 *>(sQ[token])[lane] = qn;
        reinterpret_cast<float4 *>(sK[token])[lane] = kn;
        if (reqUpdates && tile == 0) {
            float *record = reqUpdates + (uint64_t(token) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
            record[lane * 4 + 0] = kn.x;
            record[lane * 4 + 1] = kn.y;
            record[lane * 4 + 2] = kn.z;
            record[lane * 4 + 3] = kn.w;
        }
#if !QWEN4_GDN_PRECONVOLVED
    } else if (tid >= 256 && (tid - 256) < sequence * VTILE) {
        const int t2 = tid - 256;
        const int tok = t2 >> 4;
        const int c = t2 & 15;
        float val = fastllm::cuda_conv::Accumulate<half, false>(0.f, sVBuf[c][tok + 1], wV.x);
        val = fastllm::cuda_conv::Accumulate<half, false>(val, sVBuf[c][tok + 2], wV.y);
        val = fastllm::cuda_conv::Accumulate<half, false>(val, sVBuf[c][tok + 3], wV.z);
        val = fastllm::cuda_conv::Accumulate<half, false>(val, sVBuf[c][tok + 4], wV.w);
        sV[tok][c] = FastSiluPromotedSm70(val);
        if (tok == 0) {
            histBase4[chVBase + c] = make_float4(
                sVBuf[c][sequence + 0], sVBuf[c][sequence + 1],
                sVBuf[c][sequence + 2], sVBuf[c][sequence + 3]);
        }
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // Commit in the original [K, V] layout. Four adjacent V channels share
    // a single key component and need no second shared-memory transpose.
    if (gItem.pendingCommitted > 0 && gItem.pendingUpdates) {
        for (int pt = 0; pt < gItem.pendingCommitted; ++pt) {
            float k, decay;
            float4 v;
            if (pt < 8) {
                const float *u = sPending[pt];
                decay = u[KEY_DIM + VTILE];
                k = u[sRow];
                v = reinterpret_cast<const float4 *>(u + KEY_DIM)[sV4];
            } else {
                const float *u = gItem.pendingUpdates +
                    (uint64_t(pt) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                decay = __ldg(u + KEY_DIM + VALUE_DIM);
                k = __ldg(u + sRow);
                const float *p = u + KEY_DIM + vBase + sV4 * 4;
                v = make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
            }
            myState4.x = fmaf(k, v.x, __fmul_rn(myState4.x, decay));
            myState4.y = fmaf(k, v.y, __fmul_rn(myState4.y, decay));
            myState4.z = fmaf(k, v.z, __fmul_rn(myState4.z, decay));
            myState4.w = fmaf(k, v.w, __fmul_rn(myState4.w, decay));
        }
        StoreGlobalCsF32x4(
            reinterpret_cast<float4 *>(headState + uint64_t(sRow) * VALUE_DIM + vBase) + sV4, myState4);
    }
#endif
    sState[sV4 * 4 + 0][sRow] = myState4.x;
    sState[sV4 * 4 + 1][sRow] = myState4.y;
    sState[sV4 * 4 + 2][sRow] = myState4.z;
    sState[sV4 * 4 + 3][sRow] = myState4.w;
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 2: 16-Warp Warp-Local 4-K/lane ZERO-__syncthreads() GDN Recurrence!
    // ------------------------------------------------------------------------
    float4 s = *reinterpret_cast<const float4 *>(&sState[warp][lane * 4]);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 700
    if (gItem.pendingCommitted > 0 && gItem.pendingUpdates) {
        const float *pendingUpdates = gItem.pendingUpdates;
        const int pendingCommitted = gItem.pendingCommitted;
#if QWEN4_GDN_PRECONVOLVED
#pragma unroll 2
#endif
        for (int pt = 0; pt < pendingCommitted; ++pt) {
#if QWEN4_GDN_PRECONVOLVED
            const float *u = pt < 8 ? sPending[pt] : pendingUpdates +
                (uint64_t(pt) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
            const float decay = u[pt < 8 ? KEY_DIM + VTILE : KEY_DIM + VALUE_DIM];
            const float delta = u[KEY_DIM + (pt < 8 ? 0 : vBase) + warp];
            const float k0 = u[lane * 4 + 0];
            const float k1 = u[lane * 4 + 1];
            const float k2 = u[lane * 4 + 2];
            const float k3 = u[lane * 4 + 3];
#else
            const float *u = pendingUpdates + (uint64_t(pt) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
            const float decay = __ldg(&u[KEY_DIM + VALUE_DIM]);
            const float delta = __ldg(&u[KEY_DIM + vBase + warp]);
            const float k0 = __ldg(u + lane * 4 + 0);
            const float k1 = __ldg(u + lane * 4 + 1);
            const float k2 = __ldg(u + lane * 4 + 2);
            const float k3 = __ldg(u + lane * 4 + 3);
#endif
            s.x = fmaf(k0, delta, __fmul_rn(s.x, decay));
            s.y = fmaf(k1, delta, __fmul_rn(s.y, decay));
            s.z = fmaf(k2, delta, __fmul_rn(s.z, decay));
            s.w = fmaf(k3, delta, __fmul_rn(s.w, decay));
        }
        *reinterpret_cast<float4 *>(&sState[warp][lane * 4]) = s;
        __syncthreads();
        const float4 out4 = make_float4(
            sState[sV4 * 4 + 0][sRow], sState[sV4 * 4 + 1][sRow],
            sState[sV4 * 4 + 2][sRow], sState[sV4 * 4 + 3][sRow]);
        StoreGlobalCsF32x4(
            reinterpret_cast<float4 *>(headState + uint64_t(sRow) * VALUE_DIM + vBase) + sV4, out4);
    }
#endif

    auto runStep = [&](int token) {
        const float bVal = sB[token];
        const float gVal = sG[token];
        const float4 kv = *reinterpret_cast<const float4 *>(&sK[token][lane * 4]);
        const float4 qv = *reinterpret_cast<const float4 *>(&sQ[token][lane * 4]);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
        const float2 gg = make_float2(gVal, gVal);
        const float2 xy = __fmul2_rn(make_float2(s.x,s.y),gg);
        const float2 zw = __fmul2_rn(make_float2(s.z,s.w),gg);
        s = make_float4(xy.x, xy.y, zw.x, zw.y);
#else
        s.x *= gVal; s.y *= gVal; s.z *= gVal; s.w *= gVal;
#endif
        float mem = fmaf(s.w, kv.w, fmaf(s.z, kv.z, fmaf(s.y, kv.y, s.x * kv.x)));
        mem += __shfl_xor_sync(0xffffffffu, mem, 16);
        mem += __shfl_xor_sync(0xffffffffu, mem, 8);
        mem += __shfl_xor_sync(0xffffffffu, mem, 4);
        mem += __shfl_xor_sync(0xffffffffu, mem, 2);
        mem += __shfl_xor_sync(0xffffffffu, mem, 1);
        const float delta = (sV[token][warp] - mem) * bVal;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        if (lane == 0) sDelta[token][warp] = delta;
#else
        if (reqUpdates && lane == 0) {
            float *record = reqUpdates + (uint64_t(token) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
            record[KEY_DIM + vBase + warp] = delta;
        }
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
        const float2 dd = make_float2(delta, delta);
        const float2 lo = __ffma2_rn(make_float2(kv.x,kv.y),dd,xy);
        const float2 hi = __ffma2_rn(make_float2(kv.z,kv.w),dd,zw);
        s = make_float4(lo.x,lo.y,hi.x,hi.y);
#else
        s.x = fmaf(kv.x, delta, s.x);
        s.y = fmaf(kv.y, delta, s.y);
        s.z = fmaf(kv.z, delta, s.z);
        s.w = fmaf(kv.w, delta, s.w);
#endif
        float core = fmaf(s.w, qv.w, fmaf(s.z, qv.z, fmaf(s.y, qv.y, s.x * qv.x)));
        core += __shfl_xor_sync(0xffffffffu, core, 16);
        core += __shfl_xor_sync(0xffffffffu, core, 8);
        core += __shfl_xor_sync(0xffffffffu, core, 4);
        core += __shfl_xor_sync(0xffffffffu, core, 2);
        core += __shfl_xor_sync(0xffffffffu, core, 1);
        if (lane == 0) {
            const float cv = __half2float(__float2half_rn(core));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            sTileCore[token][warp] = cv;
#else
            ws->gdnCore[token][valueHead][vBase + warp] = cv;
            sTileSq[token][warp] = cv * cv;
#endif
        }
    };
    if (sequence == 8) {
#pragma unroll
        for (int token = 0; token < 8; ++token) runStep(token);
    } else {
        for (int token = 0; token < sequence; ++token) runStep(token);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    // Coalesce each tile's core and speculative updates. The half-warp
    // reduction follows the original pairwise FP32 summation order.
    if (tid < sequence * VTILE) {
        const int token = tid / VTILE;
        const int c = tid % VTILE;
        const float core = sTileCore[token][c];
        ws->gdnCore[token][valueHead][vBase + c] = core;
        if (reqUpdates)
            reqUpdates[(uint64_t(token) * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1)
                       + KEY_DIM + vBase + c] = sDelta[token][c];
        float sum = core * core;
        const unsigned mask = warp < sequence / 2 ? 0xffffffffu : 0xffffu;
#pragma unroll
        for (int d = 1; d < VTILE; d <<= 1)
            sum += __shfl_xor_sync(mask, sum, d, VTILE);
        if (!c) ws->gdnTileSumSq[token][valueHead][tile] = sum;
    }
#else
    if (tid < sequence) {
        const float sum =
            (((sTileSq[tid][0] + sTileSq[tid][1]) + (sTileSq[tid][2] + sTileSq[tid][3])) +
             ((sTileSq[tid][4] + sTileSq[tid][5]) + (sTileSq[tid][6] + sTileSq[tid][7]))) +
            (((sTileSq[tid][8] + sTileSq[tid][9]) + (sTileSq[tid][10] + sTileSq[tid][11])) +
             ((sTileSq[tid][12] + sTileSq[tid][13]) + (sTileSq[tid][14] + sTileSq[tid][15])));
        ws->gdnTileSumSq[tid][valueHead][tile] = sum;
    }
#endif
    __syncthreads();

    __shared__ int sIsLastVh;
    if (tid == 0) {
        FenceGpuSm70();
        const int arr = atomicAdd(&ws->gdnVhDone[valueHead], 1) + 1;
        sIsLastVh = (arr == 8) ? 1 : 0;
        if (sIsLastVh) ws->gdnVhDone[valueHead] = 0;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 3: Fused OutputGateExact (last of 8 tiles runs ALL <=8 tokens in parallel!)
    // ------------------------------------------------------------------------
    if (sIsLastVh && warp < sequence) {
        const int outTok = warp;
        const float *tsq = ws->gdnTileSumSq[outTok][valueHead];
        const float4 s0 = LoadGlobalCgF32x4(tsq + 0);
        const float4 s1 = LoadGlobalCgF32x4(tsq + 4);
        const float sum = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
        const float scale = rsqrtf(sum * (1.0f / 128.0f) + normEps);

        const float4 f = LoadGlobalCgF32x4(&ws->gdnCore[outTok][valueHead][lane * 4]);
        const float4 w = __ldg(reinterpret_cast<const float4 *>(normWeight) + lane);
        const uint64_t outRowOff = uint64_t((rowBase + outTok) * valueHeads + valueHead) * 128;
        const uint2 graw = *reinterpret_cast<const uint2 *>(zGate + outRowOff + lane * 4);
        const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&graw.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&graw.y));
        const float sig0 = 1.0f / (1.0f + __expf(-g0.x));
        const float sig1 = 1.0f / (1.0f + __expf(-g0.y));
        const float sig2 = 1.0f / (1.0f + __expf(-g1.x));
        const float sig3 = 1.0f / (1.0f + __expf(-g1.y));
        const half2 o0 = __floats2half2_rn(f.x * scale * w.x * sig0, f.y * scale * w.y * sig1);
        const half2 o1 = __floats2half2_rn(f.z * scale * w.z * sig2, f.w * scale * w.w * sig3);
        *reinterpret_cast<uint2 *>(coreOut + outRowOff + lane * 4) = make_uint2(
            *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
    }
    if (gItem.nextState) {
        *reinterpret_cast<float4 *>(&sState[warp][lane * 4]) = s;
        __syncthreads();
        float *headNextState = gItem.nextState + uint64_t(valueHead) * KEY_DIM * VALUE_DIM;
        const float4 out4 = make_float4(
            sState[sV4 * 4 + 0][sRow], sState[sV4 * 4 + 1][sRow],
            sState[sV4 * 4 + 2][sRow], sState[sV4 * 4 + 3][sRow]);
        StoreGlobalCsF32x4(
            reinterpret_cast<float4 *>(headNextState + uint64_t(sRow) * VALUE_DIM + vBase) + sV4, out4);
    }
#if !QWEN4_GDN_PRECONVOLVED
    // Deferred histBase4[chQK] write at kernel tail -> ZERO spin-wait on gdnKhReadDone!
    if (ownsQKWrite) {
        if (tid == 0) {
            while (LoadAcquireGpuS32(&ws->gdnKhReadDone[keyHead]) < repeat * 8) {}
            ws->gdnKhReadDone[keyHead] = 0;
        }
        __syncthreads();
        if (tid < 256 && sequence > 0) {
            histBase4[chQK] = make_float4(h_0, h_1, h_2, h_3);
        }
    }
#endif
#endif
}

// ============================================================================
// 2-Kernel SM70 DFlash PrecomputeAllKv
// Kernel 1: Gather 5 features + fc [rows, 10240] x [2048, 10240]^T + BF16 RMSNorm -> FP16
// Kernel 2: allKv [rows, 2048] x [kvOutCols, 2048]^T -> BF16 directly
// ============================================================================
template <typename NormT>
__global__ __launch_bounds__(128, 4)
void Qwen4Sm70DFlashGatherFcNormKernel(
        const half * __restrict__ f0, const half * __restrict__ f1,
        const half * __restrict__ f2, const half * __restrict__ f3,
        const half * __restrict__ f4,
        int s0, int s1, int s2, int s3, int s4,
        const half * __restrict__ fcW,
        const NormT * __restrict__ normW,
        half * __restrict__ scHalfOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        int rows, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kTotalK = 10240;
    const int bid = blockIdx.x;   // 0..127 (16 cols/CTA = 2048 cols, 4 CTAs/SM -> 100% co-resident!)
    const int tid = threadIdx.x;  // 0..127 (4 K-warps)
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int colBase = bid * 16;

    int localSense = LoadAcquireGpuS32(&ws->barrierSense);
    const int curSlot = LoadAcquireGpuS32(&ws->dflashToggle) & 1;
    if (bid == 0 && tid < 8) {
        ws->dflashSumSq[curSlot ^ 1][tid] = 0.0f;
    }

    const half * __restrict__ wRow0 = fcW + size_t(colBase + rLane) * kTotalK;
    const half * __restrict__ wRow1 = fcW + size_t(colBase + 8 + rLane) * kTotalK;
    const bool validRow = (rLane < rows);

    float acc0[8] = {};
    float acc1[8] = {};
    auto accumFeat = [&](const half * __restrict__ fPtr, int fStride, int fIdx) {
        const half * __restrict__ fp = validRow ? (fPtr + size_t(rLane) * fStride) : nullptr;
        const half * __restrict__ wf0 = wRow0 + size_t(fIdx) * 2048;
        const half * __restrict__ wf1 = wRow1 + size_t(fIdx) * 2048;
        const int sBegin = warp * 16;
        const int sEnd = sBegin + 16;
        for (int s = sBegin; s < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (fp) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(fp + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(fp + k0 + 32));
            }
            const uint4 w00 = __ldg(reinterpret_cast<const uint4 *>(wf0 + k0));
            const uint4 w01 = __ldg(reinterpret_cast<const uint4 *>(wf0 + k0 + 32));
            fp16_mma884::Mma884(acc0, a0.x, a0.y, w00.x, w00.y);
            fp16_mma884::Mma884(acc0, a0.z, a0.w, w00.z, w00.w);
            fp16_mma884::Mma884(acc0, a1.x, a1.y, w01.x, w01.y);
            fp16_mma884::Mma884(acc0, a1.z, a1.w, w01.z, w01.w);
            const uint4 w10 = __ldg(reinterpret_cast<const uint4 *>(wf1 + k0));
            const uint4 w11 = __ldg(reinterpret_cast<const uint4 *>(wf1 + k0 + 32));
            fp16_mma884::Mma884(acc1, a0.x, a0.y, w10.x, w10.y);
            fp16_mma884::Mma884(acc1, a0.z, a0.w, w10.z, w10.w);
            fp16_mma884::Mma884(acc1, a1.x, a1.y, w11.x, w11.y);
            fp16_mma884::Mma884(acc1, a1.z, a1.w, w11.z, w11.w);
        }
    };
    accumFeat(f0, s0, 0);
    accumFeat(f1, s1, 1);
    accumFeat(f2, s2, 2);
    accumFeat(f3, s3, 3);
    accumFeat(f4, s4, 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
    }
    __shared__ float smem[2][4][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[0][warp][rr * 8 + cc] = acc0[i];
            smem[1][warp][rr * 8 + cc] = acc1[i];
        }
    }
    __syncthreads();

    // All 128 threads handle 8 rows x 16 cols = 128 elements (1 element/thread!)
    const int rr = tid >> 4; // 0..7
    const int cc = tid & 15; // 0..15
    const int nt = cc >> 3;  // 0 or 1
    const int c8 = cc & 7;
    float myBfVal = 0.0f;
    if (rr < rows) {
        const int idx64 = rr * 8 + c8;
        const float sum = (smem[nt][0][idx64] + smem[nt][1][idx64]) +
                          (smem[nt][2][idx64] + smem[nt][3][idx64]);
        myBfVal = __bfloat162float(__float2bfloat16_rn(__half2float(__float2half_rn(sum))));
        float sq = myBfVal * myBfVal;
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if (cc == 0) atomicAdd(&ws->dflashSumSq[curSlot][rr], sq);
    }

    // Parallel 128-CTA GridBarrier (myBfVal stays in register).
    GridBarrierN<128>(&ws->barrierCounter, &ws->barrierSense, localSense);

    if (bid == 0 && tid == 0) {
        StoreReleaseGpuS32(&ws->dflashToggle, curSlot ^ 1);
    }
    if (rr < rows) {
        const int ch = colBase + cc;
        float nw;
        if constexpr (std::is_same_v<NormT, __nv_bfloat16>) {
            nw = __bfloat162float(__ldg(normW + ch));
        } else {
            nw = __ldg(normW + ch);
        }
        const float invRms = rsqrtf(ws->dflashSumSq[curSlot][rr] * (1.0f / float(kHidden)) + eps);
        const float normed = myBfVal * invRms * nw;
        const float normedBf = __bfloat162float(__float2bfloat16_rn(normed));
        scHalfOut[size_t(rr) * kHidden + ch] = __float2half_rn(normedBf);
    }
#endif
}

__global__ __launch_bounds__(128, 4)
void Qwen4Sm70LinearFp16ToBf16Kernel(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        __nv_bfloat16 * __restrict__ output,
        int rows, int K, int N) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x;
    const int kWarp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int colBase = blockIdx.x * 8;
    const half * __restrict__ wRow = weight + size_t(colBase + rLane) * K;
    const bool validRow = (rLane < rows);
    const half * __restrict__ xRow = validRow ? (input + size_t(rLane) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perWarp = totalSteps >> 2;
    const int rem = totalSteps & 3;
    const int sBegin = kWarp * perWarp + (kWarp < rem ? kWarp : rem);
    const int sEnd = sBegin + perWarp + (kWarp < rem ? 1 : 0);

    float acc[8] = {};
    int s = sBegin;
    for (; s + 1 < sEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 w0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff0));
        const uint4 w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff1));
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff0));
            a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff1));
        }
        fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
        fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
        fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
        fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
    }
    for (; s < sEnd; ++s) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 w = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff));
        uint4 a = make_uint4(0, 0, 0, 0);
        if (validRow) a = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff));
        fp16_mma884::Mma884(acc, a.x, a.y, w.x, w.y);
        fp16_mma884::Mma884(acc, a.z, a.w, w.z, w.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    __shared__ float smem[4][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
        output[size_t(rr) * N + colBase + cc] = __float2bfloat16_rn(__half2float(__float2half_rn(sum)));
    }
#endif
}

// ============================================================================
// Single-Kernel SM70 PLE Tail
// Fuses GroupedRMSNorm(key) + GroupedRMSNorm(query) + PLEGate + GroupedRMSNorm(gated)
// + PLECausalConv + PLEUpdateHistory (+ optional in-place AddTo hyperInput).
// Grid: 64 CTAs, Block: 256 threads.
// ============================================================================
__global__ __launch_bounds__(256, 1)
void Qwen4Sm70PleTailFusedKernel(
        const float * __restrict__ keyIn,
        float * __restrict__ hyperInOut,
        const float * __restrict__ valIn,
        const float * __restrict__ normKeyW,
        const float * __restrict__ normQryW,
        const float * __restrict__ normConvW,
        const float * __restrict__ convWeight,
        const float * __restrict__ histIn,
        float * __restrict__ histOut,
        float * __restrict__ normCapOut,
        float * __restrict__ pleOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        int rows, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kChannels = 8192;
    constexpr int kHistLen = 9; // (4 - 1) * 3
    const unsigned ticket = VerifyCohort(&ws->admission);
    const int bid = ticket & 63;
    const int request = ticket >> 6;
    keyIn += request * rows * kChannels;
    hyperInOut += request * rows * kChannels;
    valIn += request * rows * kHidden;
    histIn += request * kHistLen * kChannels;
    histOut += request * kHistLen * kChannels;
    if (normCapOut) normCapOut += request * rows * kChannels;
    if (pleOut) pleOut += request * rows * kChannels;
    ws += request;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int cBase = bid * 32;

    int localSense = LoadAcquireGpuS32(&ws->barrierSense);

    // Zero Phase 2 & 3 accumulators before Barrier 1.
    if (bid == 0 && tid < 32) {
        ws->pleDot[tid >> 2][tid & 3] = 0.0f;
        ws->pleSumGated[tid >> 2][tid & 3] = 0.0f;
    }

    // Phase 1: sumSq(key) and sumSq(hyperInput)
    if (warp < rows) {
        const int rr = warp;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const size_t idx = (size_t(rr) * 4 + g) * kHidden + cBase + lane;
            const float kv = keyIn[idx];
            const float qv = hyperInOut[idx];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            const float2 kq = make_float2(kv,qv);
            const float2 sqPair = __fmul2_rn(kq,kq);
            float sk = sqPair.x, sq = sqPair.y;
#else
            float sk = kv * kv;
            float sq = qv * qv;
#endif
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sk += __shfl_xor_sync(0xffffffffu, sk, d);
                sq += __shfl_xor_sync(0xffffffffu, sq, d);
            }
            if (lane == 0) {
                atomicAdd(&ws->pleSumKey[rr][g], sk);
                atomicAdd(&ws->pleSumQry[rr][g], sq);
            }
        }
    }
    GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

    // Phase 2: dot(keyNorm, queryNorm) per (row, group)
    if (warp < rows) {
        const int rr = warp;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ch = g * kHidden + cBase + lane;
            const size_t idx = size_t(rr) * kChannels + ch;
            const float invK = rsqrtf(ws->pleSumKey[rr][g] * (1.0f / float(kHidden)) + eps);
            const float invQ = rsqrtf(ws->pleSumQry[rr][g] * (1.0f / float(kHidden)) + eps);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            const float2 knqn = __fmul2_rn(__fmul2_rn(make_float2(keyIn[idx],hyperInOut[idx]),
                make_float2(invK,invQ)),make_float2(__ldg(normKeyW+ch),__ldg(normQryW+ch)));
            float dot = knqn.x * knqn.y;
#else
            const float kn = keyIn[idx] * invK * __ldg(normKeyW + ch);
            const float qn = hyperInOut[idx] * invQ * __ldg(normQryW + ch);
            float dot = kn * qn;
#endif
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
            if (lane == 0) atomicAdd(&ws->pleDot[rr][g], dot);
        }
    }
    GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

    // Reset Phase 1 accumulators for next call!
    if (bid == 0 && tid < 32) {
        ws->pleSumKey[tid >> 2][tid & 3] = 0.0f;
        ws->pleSumQry[tid >> 2][tid & 3] = 0.0f;
    }

    // Phase 3: PLEGate prob + sumSq(gated = val * prob)
    const float invSqrtH = 1.0f / sqrtf(float(kHidden));
    if (warp < rows) {
        const int rr = warp;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float gate = ws->pleDot[rr][g] * invSqrtH;
            if (gate != 0.0f) gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
            const float prob = 1.0f / (1.0f + expf(-gate));
            const float gv = valIn[size_t(rr) * kHidden + cBase + lane] * prob;
            float sg = gv * gv;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sg += __shfl_xor_sync(0xffffffffu, sg, d);
            if (lane == 0) atomicAdd(&ws->pleSumGated[rr][g], sg);
        }
    }
    GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

    // Phase 4: 128 channels per CTA (64 * 128 = 8192) -> NormConv + Dilated Causal Conv + History Update (+ AddTo)
    if (tid < 128) {
        const int ch = bid * 128 + tid;
        const int g = ch >> 11; // 0..3
        const float nwConv = __ldg(normConvW + ch);
        const float4 cw = __ldg(reinterpret_cast<const float4 *>(convWeight) + ch);

        float gated[8];
        float normed[8];
        for (int r = 0; r < rows; ++r) {
            float gate = ws->pleDot[r][g] * invSqrtH;
            if (gate != 0.0f) gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
            const float prob = 1.0f / (1.0f + expf(-gate));
            const float invG = rsqrtf(ws->pleSumGated[r][g] * (1.0f / float(kHidden)) + eps);
            const float gv = valIn[size_t(r) * kHidden + (ch & (kHidden - 1))] * prob;
            const float nv = gv * invG * nwConv;
            gated[r] = gv;
            normed[r] = nv;
            if (normCapOut) normCapOut[size_t(r) * kChannels + ch] = nv;
        }

        float hCache[kHistLen];
#pragma unroll
        for (int h = 0; h < kHistLen; ++h) {
            hCache[h] = __ldg(histIn + size_t(h) * kChannels + ch);
        }

        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            const int r0 = r - 9;
            const int r1 = r - 6;
            const int r2 = r - 3;
            const float s0 = (r0 >= 0) ? normed[r0] : hCache[9 + r0];
            const float s1 = (r1 >= 0) ? normed[r1] : hCache[9 + r1];
            const float s2 = (r2 >= 0) ? normed[r2] : hCache[9 + r2];
            const float s3 = normed[r];
            sum = s0 * cw.x + s1 * cw.y + s2 * cw.z + s3 * cw.w;
            const float outV = gated[r] + sum / (1.0f + expf(-sum));
            if (pleOut) {
                pleOut[size_t(r) * kChannels + ch] = outV;
            } else {
                hyperInOut[size_t(r) * kChannels + ch] += outV;
            }
        }

#pragma unroll
        for (int h = 0; h < kHistLen; ++h) {
            const int srcTok = rows - kHistLen + h;
            histOut[size_t(h) * kChannels + ch] = (srcTok >= 0) ? normed[srcTok] : hCache[kHistLen + srcTok];
        }
    }
#endif
}

static const uint4 *GetOrPackSm70MultiLinear4(int device, const Data *const *weights, int count,
                                             const int widths[4], const int colOffsets[5], int columns, bool *compact = nullptr) {
    if (columns <= 0 || columns % 16 != 0) return nullptr;
    // Avoid a second copy of the attention projections in low-memory TP.
    if (FastllmCudaRuntimeArch() == 75 && !GetCudaEmbeddingRequested()) return nullptr;
    const bool fp8 = weights[0]->dataType == FP8_E4M3;
    if (fp8 && (FastllmCudaRuntimeArch() != 70 || count != 4)) return nullptr;
    Sm70WeightPackKey key{fp8 ? Sm70PackKind::Fp8Projection : Sm70PackKind::Projection, device, {}, {}};
    for (int i = 0; i < count; ++i) {
        const Data &w = *weights[i];
        if (!w.isModelWeight || w.dataType != weights[0]->dataType) return nullptr;
        if (fp8 && (w.IsRepacked || w.blockM != 128 || w.blockK <= 0 || w.blockK % 8 ||
                    w.scales.size() != size_t((widths[i] - 1) / w.blockK + 1) * 16))
            return nullptr;
        key.owners[i] = &w;
        key.layout[i] = widths[i];
    }
    std::vector<float> scales;
    const size_t elements = size_t(columns) * 2048;
    const size_t bytes = fp8 ? elements + size_t(columns / 8) * 16 * sizeof(float) : elements * sizeof(half);
    auto standard = [&](void *dst, cudaStream_t stream) {
        auto pack = [&](auto *src) {
            using Scalar = std::remove_pointer_t<decltype(src)>;
            const Scalar *w[4] = {};
            for (int i = 0; i < count; ++i)
                w[i] = static_cast<const Scalar *>(weights[i]->cudaData);
            PackSm70MultiLinear4Tile8ContigKernel<<<columns / 8, 128, 0, stream>>>(
                w[0], w[1], w[2], w[3], colOffsets[1], colOffsets[2], colOffsets[3], static_cast<uint4 *>(dst));
            return cudaGetLastError() == cudaSuccess;
        };
        if (!fp8) return pack(static_cast<half *>(nullptr));
        // The four projections have independent scale grids. Repeat sixteen
        // scales per 8-column tile so even the small GDN gates stay aligned.
        scales.resize(size_t(columns / 8) * 16);
        for (int i = 0; i < count; ++i) {
            const Data &w = *weights[i];
            for (int c = 0; c < widths[i]; c += 8)
                for (int g = 0; g < 16; ++g)
                    scales[(colOffsets[i] + c) / 8 * 16 + g] = w.scales[c / w.blockK * 16 + g] * 256.f;
        }
        return cudaMemcpyAsync(static_cast<uint8_t *>(dst) + elements, scales.data(), scales.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream) == cudaSuccess &&
               pack(static_cast<uint8_t *>(nullptr));
    };
    if (!fp8 && FastllmCudaRuntimeArch() == 89) {
        auto compress = [&](uint4 *dst, int *flag, cudaStream_t stream) {
            const half *w[4] = {};
            for (int i = 0; i < count; ++i) w[i] = static_cast<const half *>(weights[i]->cudaData);
            PackSm70MultiLinear4Tile8ContigKernel<half, true><<<columns / 8, 128, 0, stream>>>(
                w[0], w[1], w[2], w[3], colOffsets[1], colOffsets[2], colOffsets[3], dst, flag);
        };
        return GetAdaProjection(key, bytes, standard, compress, compact);
    }
    return static_cast<const uint4 *>(GetSm70WeightPack(key, bytes, standard));
}

} // namespace

void ReleaseSm70PackedWeights(Data &owner) {
    std::vector<std::pair<int, void *>> retired;
    {
        std::lock_guard<std::mutex> lock(sm70WeightPackMutex);
        for (auto it = sm70WeightPacks.begin(); it != sm70WeightPacks.end();) {
            const auto &sources = it->first.owners;
            if (std::find(sources.begin(), sources.end(), &owner) == sources.end()) {
                ++it;
            } else {
                retired.emplace_back(it->first.device, it->second);
                it = sm70WeightPacks.erase(it);
            }
        }
        owner.hasSm70PackedWeights = false;
    }
    if (retired.empty()) return;
    int previous = -1;
    cudaGetDevice(&previous);
    for (const auto &entry : retired) {
        cudaSetDevice(entry.first);
        cudaFree(entry.second);
    }
    if (previous >= 0) cudaSetDevice(previous);
}

void RetireSm70ScaleTables(uint8_t **gate, uint8_t **down) {
    std::lock_guard<std::mutex> lock(gSm70SafeScale14Mutex);
    gSm70SafeScale14Cache.erase(gate);
    gSm70SafeScale14Cache.erase(down);
}

// Read one FP32 PLE embedding for both projections. Keep the input RZ
// and output RN half conversions of the two standalone linear calls.
static __global__ __launch_bounds__(128)
void Qwen4PleProjectKV8(const float *input, const half *key, const half *value,
                        float *outKey, float *outValue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool isKey = blockIdx.x < 512;
    const int column = (int(blockIdx.x) - (isKey ? 0 : 512)) * 16;
    const half *w = (isKey ? key : value) + (column + (lane >> 2)) * 2048;
    const float *x = input + (lane >> 2) * 2048;
    float frag[4] = {};
#pragma unroll 4
    for (int k = warp * 512 + (lane & 3) * 8; k < (warp + 1) * 512; k += 32) {
        const auto a = __ldg(reinterpret_cast<const uint4 *>(w + k));
        const auto b = __ldg(reinterpret_cast<const uint4 *>(w + 8 * 2048 + k));
        const float4 lo = __ldg(reinterpret_cast<const float4 *>(x + k));
        const float4 hi = __ldg(reinterpret_cast<const float4 *>(x + k + 4));
        auto pair = [](float v, float u) {
            return unsigned(__half_as_ushort(__float2half_rz(v))) |
                  (unsigned(__half_as_ushort(__float2half_rz(u))) << 16);
        };
        mma16816::mma(frag, a.x, b.x, a.y, b.y, pair(lo.x,lo.y), pair(lo.z,lo.w));
        mma16816::mma(frag, a.z, b.z, a.w, b.w, pair(hi.x,hi.y), pair(hi.z,hi.w));
    }
    __shared__ float partial[4][8][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[warp][2 * (lane & 3) + (i & 1)][(lane >> 2) + 8 * (i >> 1)] = frag[i];
    __syncthreads();
    const int row = tid / 16, col = tid % 16;
    const float sum = (partial[0][row][col] + partial[1][row][col]) +
                      (partial[2][row][col] + partial[3][row][col]);
    (isKey ? outKey : outValue)[row * (isKey ? 8192 : 2048) + column + col] =
        __half2float(__float2half_rn(sum));
#endif
}

bool TryFusedDecodeProjections(
        const Data &input,
        const Data *const *weights,
        Data *const *outputs,
        int count, const void *convSpec, const float *convWeight, int width) {
    if (convSpec && (!convWeight || width != 8 || count != 4 || (uintptr_t(convWeight) & 15))) return false;
    if (!weights || !outputs || count < 2 || count > 4) return false;
    // Keep Volta's packed FP8 projection. Other architectures can dispatch
    // QKV and the indexer through the common multi-linear backend.
    const bool fp8Qsa = !convSpec && count == 4 && weights[0] && weights[0]->dataType == FP8_E4M3;
    const int arch = FastllmCudaRuntimeArch();
    if (!fp8Qsa && !DecodeFusion::Current().hasLocalKernels()) return false;
    const bool ple = !convSpec && count == 2 && input.dataType == FLOAT32 &&
        arch == 89 && input.dims == std::vector<int>({1, 8, 2048});
    if (input.dataDevice != CUDA || (!ple && input.dataType != FLOAT16) || !input.cudaData ||
        input.multiDeviceData || input.dims.empty() || input.dims.back() <= 0) {
        return false;
    }
    const int K = input.dims.back();
    if (K < 128 || (K % 32) != 0 || (reinterpret_cast<uintptr_t>(input.cudaData) & 15) != 0) {
        return false;
    }
    const uint64_t totalElems = input.Count(0);
    const uint64_t rows64 = totalElems / K;
    if (rows64 == 0 || totalElems != rows64 * K || (convSpec && rows64 % width != 0)) return false;
    if (fp8Qsa && arch != 70) {
        if (rows64 > 32) return false;
        // Projection helpers lazily bind the weight scales to this device.
        Data *matrices[4];
        for (int i = 0; i < 4; ++i) matrices[i] = const_cast<Data *>(weights[i]);
        return TryProjectQsaWithIndexer(input, matrices, outputs);
    }
    if (PreferWideVerifyGemm(rows64) || (rows64 > 8 && arch != 120)) return false;
    const int rows = int(rows64);
    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];

    const bool fp8 = weights[0] && weights[0]->dataType == FP8_E4M3;
    if (fp8 && (arch != 70 || convSpec || K != 2048 || count != 4)) return false;
    const half *wPtrs[4] = {nullptr, nullptr, nullptr, nullptr};
    int widths[4] = {0, 0, 0, 0};
    int colOffsets[5] = {0, 0, 0, 0, 0};
    int colOffset = 0;
    for (int i = 0; i < count; ++i) {
        const Data *w = weights[i];
        if (!w || !outputs[i] || w->dataDevice != CUDA || w->dataType != (fp8 ? FP8_E4M3 : FLOAT16) ||
            !w->cudaData || w->multiDeviceData || w->dims.size() != 2 ||
            w->dims[1] != K || w->dims[0] <= 0 || (w->dims[0] % 8) != 0 ||
            (reinterpret_cast<uintptr_t>(w->cudaData) & 15) != 0 ||
            (!w->dataDeviceIds.empty() && w->dataDeviceIds[0] != device)) {
            return false;
        }
        wPtrs[i] = static_cast<const half *>(w->cudaData);
        widths[i] = w->dims[0];
        colOffsets[i] = colOffset;
        colOffset += w->dims[0];
    }
    if (ple) {
        if (fp8 || widths[0] != 8192 || widths[1] != 2048 || device != FastllmCudaGetDevice() ||
            weights[0]->IsRepacked || weights[1]->IsRepacked ||
            !PrepareOutput(*outputs[0], FLOAT32, {1, 8, 8192}, device) ||
            !PrepareOutput(*outputs[1], FLOAT32, {1, 8, 2048}, device)) return false;
        Qwen4PleProjectKV8<<<640, 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(input.cudaData), wPtrs[0], wPtrs[1],
            static_cast<float *>(outputs[0]->cudaData), static_cast<float *>(outputs[1]->cudaData));
        return cudaGetLastError() == cudaSuccess;
    }
    for (int i = count; i <= 4; ++i) colOffsets[i] = colOffset;

    const int totalTiles8 = colOffset / 8;
    half *oPtrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < count; ++i) {
        std::vector<int> outDims = input.dims;
        outDims.back() = widths[i];
        if (!PrepareOutput(*outputs[i], (convSpec && !i) ? FLOAT32 : FLOAT16, outDims, device)) return false;
        oPtrs[i] = static_cast<half *>(outputs[i]->cudaData);
    }
    if ((!convSpec || arch == 89 || arch == 120) && K == 2048 && (colOffset % 16) == 0 && device >= 0 && device < 8) {
        const bool localDirect = arch == 120;
        bool compact = false;
        const uint4 *packedW = localDirect && DirectVerifyWeights::Enabled() ? nullptr :
            GetOrPackSm70MultiLinear4(device, weights, count, widths, colOffsets, colOffset, &compact);
        if (localDirect && !packedW) {
            const Qwen4ProjectionWeights direct{{wPtrs[0], wPtrs[1], wPtrs[2], wPtrs[3]}};
            auto launch = [&](auto conv) {
                Qwen4Sm70MultiLinear4Packed8ContigKernel<false, decltype(conv)::value, true>
                    <<<dim3((rows + 15) / 16, totalTiles8), 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(input.cudaData), nullptr, oPtrs[0], oPtrs[1], oPtrs[2], oPtrs[3],
                        colOffsets[1], colOffsets[2], colOffsets[3], widths[0], widths[1], widths[2], widths[3], rows,
                        static_cast<const Sm70BatchConv1DItem *>(convSpec), convWeight,
                        convSpec ? static_cast<float *>(outputs[0]->cudaData) : nullptr, width, direct);
            };
            if (convSpec) launch(std::true_type{});
            else launch(std::false_type{});
            return cudaGetLastError() == cudaSuccess;
        }
        if (packedW && compact) {
            auto launch = [&](auto conv) {
                Qwen4Sm70MultiLinear4Packed8ContigKernel<false, decltype(conv)::value, false, false, true>
                    <<<dim3(1, totalTiles8), 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(input.cudaData), packedW, oPtrs[0], oPtrs[1], oPtrs[2], oPtrs[3],
                        colOffsets[1], colOffsets[2], colOffsets[3], widths[0], widths[1], widths[2], widths[3], rows,
                        static_cast<const Sm70BatchConv1DItem *>(convSpec), convWeight,
                        convSpec ? static_cast<float *>(outputs[0]->cudaData) : nullptr, width);
            };
            if (convSpec) launch(std::true_type{});
            else launch(std::false_type{});
            return cudaGetLastError() == cudaSuccess;
        }
        if (packedW) {
            if (convSpec) {
                Qwen4Sm70MultiLinear4Packed8ContigKernel<false, true>
                    <<<dim3((rows + 15) / 16, colOffset / 8), 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(input.cudaData), packedW,
                        nullptr, oPtrs[1], oPtrs[2], oPtrs[3],
                        colOffsets[1], colOffsets[2], colOffsets[3],
                        widths[0], widths[1], widths[2], widths[3], rows,
                        static_cast<const Sm70BatchConv1DItem *>(convSpec),convWeight,
                        static_cast<float *>(outputs[0]->cudaData),width);
                return cudaGetLastError() == cudaSuccess;
            }
            auto launch = [&](auto exact, auto useFp8) {
                Qwen4Sm70MultiLinear4Packed8ContigKernel<decltype(exact)::value, false, false, decltype(useFp8)::value>
                    <<<dim3((rows + 15) / 16, colOffset / 8), 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(input.cudaData), packedW,
                        oPtrs[0], oPtrs[1], oPtrs[2], oPtrs[3],
                        colOffsets[1], colOffsets[2], colOffsets[3],
                        widths[0], widths[1], widths[2], widths[3], rows);
            };
            auto dispatch = [&](auto useFp8) {
                if (rows == 8 || rows % 16 == 0) launch(std::true_type{}, useFp8);
                else launch(std::false_type{}, useFp8);
            };
            if (fp8) dispatch(std::true_type{});
            else dispatch(std::false_type{});
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (fp8 || rows > 8) return false;
    auto launch = [&](auto full, auto conv) {
        Qwen4Sm70MultiLinear4Kernel<half, half, decltype(full)::value, decltype(conv)::value>
            <<<totalTiles8, 128, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(input.cudaData),
            wPtrs[0], wPtrs[1], wPtrs[2], wPtrs[3],
            oPtrs[0], oPtrs[1], oPtrs[2], oPtrs[3],
            colOffsets[1], colOffsets[2], colOffsets[3],
            widths[0], widths[1], widths[2], widths[3],
            rows, K, convWeight,
            static_cast<const Sm70BatchConv1DItem *>(convSpec));
    };
    if (convSpec) launch(std::true_type{}, std::true_type{});
    else if (rows == 8 && K == 2048 && FastllmCudaRuntimeArch() == 75) launch(std::true_type{}, std::false_type{});
    else launch(std::false_type{}, std::false_type{});
    return cudaGetLastError() == cudaSuccess;
}

bool TryFusedGdnVerify(
        const Data &qkv,
        const Data &z,
        const Data &beta,
        const Data &alpha,
        const Data &convWeight,
        const Data &aLog,
        const Data &dtBias,
        const Data &normWeight,
        const void *indirectConvSpec,
        const void *indirectGdnSpec,
        Data &coreOut,
        int keyHeads,
        int valueHeads,
        float recurrentEps,
        float normEps,
        int deviceId, int requests) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (!indirectConvSpec || !indirectGdnSpec || keyHeads <= 0 || keyHeads > 16 ||
        (valueHeads != 8 && valueHeads != 16 && valueHeads != 32) ||
        (valueHeads % keyHeads) != 0) {
        return false;
    }
    const bool preconvolved = qkv.dataType == FLOAT32 &&
        (FastllmCudaRuntimeArch() == 75 || FastllmCudaRuntimeArch() == 89);
    if (qkv.dataDevice != CUDA || (!preconvolved && qkv.dataType != FLOAT16) || !qkv.cudaData || qkv.dims.size() != 3 ||
        qkv.dims[0] != 1 || qkv.dims[1] < 1 || requests <= 0 || qkv.dims[1] > 8 * requests ||
        qkv.dims[2] != (2 * keyHeads + valueHeads) * 128) {
        return false;
    }
    const int rows = qkv.dims[1];
    if (z.dataDevice != CUDA || z.dataType != FLOAT16 || !z.cudaData ||
        z.Count(0) != uint64_t(rows) * valueHeads * 128 ||
        beta.dataDevice != CUDA || beta.dataType != FLOAT16 || !beta.cudaData ||
        beta.Count(0) != uint64_t(rows) * valueHeads ||
        alpha.dataDevice != CUDA || alpha.dataType != FLOAT16 || !alpha.cudaData ||
        alpha.Count(0) != uint64_t(rows) * valueHeads ||
        convWeight.dataDevice != CUDA || convWeight.dataType != FLOAT32 || !convWeight.cudaData ||
        convWeight.Count(0) != uint64_t(qkv.dims[2]) * 4 ||
        (reinterpret_cast<uintptr_t>(convWeight.cudaData) & 15) != 0 ||
        aLog.dataDevice != CUDA || aLog.dataType != FLOAT32 || !aLog.cudaData ||
        dtBias.dataDevice != CUDA || dtBias.dataType != FLOAT32 || !dtBias.cudaData ||
        normWeight.dataDevice != CUDA || normWeight.dataType != FLOAT32 || !normWeight.cudaData ||
        (reinterpret_cast<uintptr_t>(normWeight.cudaData) & 15) != 0) {
        return false;
    }
    Sm70HyperMixWorkspace *ws = requests > 1 ? VerifyTiles<Sm70HyperMixWorkspace>(deviceId, requests)
                                            : GetSm70HyperMixWorkspace(deviceId);
    if (!ws) return false;
    if (!PrepareOutput(coreOut, FLOAT16, {1, rows, valueHeads * 128}, deviceId)) return false;

    const float inverseHead = 1.0f / std::sqrt(128.0f);
    if (!preconvolved && (FastllmCudaRuntimeArch() == 75 || FastllmCudaRuntimeArch() == 89)) {
        Qwen4Sm75GdnQkvKernel<<<4 * (2 * keyHeads + valueHeads), 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(convWeight.cudaData),
            static_cast<const Sm70BatchConv1DItem *>(indirectConvSpec),
            static_cast<const Sm70BatchGdnSeqItem *>(indirectGdnSpec), ws, keyHeads, valueHeads);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    Qwen4Sm70GdnVerifyFusedKernel<<<dim3(8, valueHeads, requests), 512, 0, cudaStreamPerThread>>>(
        preconvolved ? nullptr : static_cast<const half *>(qkv.cudaData),
        preconvolved ? static_cast<const float *>(qkv.cudaData) : nullptr,
        static_cast<const half *>(z.cudaData),
        static_cast<const half *>(beta.cudaData),
        static_cast<const half *>(alpha.cudaData),
        static_cast<const float *>(convWeight.cudaData),
        static_cast<const float *>(aLog.cudaData),
        static_cast<const float *>(dtBias.cudaData),
        static_cast<const float *>(normWeight.cudaData),
        static_cast<const Sm70BatchConv1DItem *>(indirectConvSpec),
        static_cast<const Sm70BatchGdnSeqItem *>(indirectGdnSpec),
        static_cast<half *>(coreOut.cudaData),
        ws, keyHeads, valueHeads, recurrentEps, normEps, inverseHead);
    return cudaGetLastError() == cudaSuccess;
}

// TP2/TP4-sharded DFlash Gather+FC+RMSNorm (TP4: 64 CTAs/GPU x 8 cols = 512 cols/GPU;
// TP2: 128 CTAs/GPU x 8 cols = 1024 cols/GPU).
template <int kWorldSize>
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70DFlashFcPeerShardKernel(
        const half * __restrict__ f0, const half * __restrict__ f1,
        const half * __restrict__ f2, const half * __restrict__ f3,
        const half * __restrict__ f4,
        int s0, int s1, int s2, int s3, int s4,
        const half * __restrict__ fcShardW,
        Sm70HyperMixPeerBuffer * __restrict__ wsSelf,
        Sm70HyperMixPeerBuffer * __restrict__ wsRoot,
        int peerSlot, int rows) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kTotalK = 10240;
    constexpr int kCtas = (kWorldSize == 2) ? 128 : 64;
    const int bid = blockIdx.x;  // TP4: 0..63 (512 cols), TP2: 0..127 (1024 cols)
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int colBase = bid * 8;

    __shared__ int sSeq;
    if (tid == 0) sSeq = LoadGlobalCgS32(&wsSelf->dflashFcSeq) + 1;
    __syncthreads();
    const int seq = sSeq;
    const int page = seq & 3;
    const int clearPage = (page + 2) & 3;
    if (bid == 0 && tid == 0) StoreGlobalCgS32(&wsSelf->barDflashFcPage[clearPage], 0);

    const half * __restrict__ wRow = fcShardW + size_t(colBase + rLane) * kTotalK;
    const bool validRow = (rLane < rows);
    float acc[8] = {};
    auto accumFeat = [&](const half * __restrict__ fPtr, int fStride, int fIdx) {
        const half * __restrict__ fp = validRow ? (fPtr + size_t(rLane) * fStride) : nullptr;
        const half * __restrict__ wf = wRow + size_t(fIdx) * 2048;
        const int sBegin = warp * 16;
        const int sEnd = sBegin + 16;
#pragma unroll 4
        for (int s = sBegin; s < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (fp) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(fp + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(fp + k0 + 32));
            }
            const uint4 w0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0));
            const uint4 w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0 + 32));
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    };
    accumFeat(f0, s0, 0);
    accumFeat(f1, s1, 1);
    accumFeat(f2, s2, 2);
    accumFeat(f3, s3, 3);
    accumFeat(f4, s4, 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    __shared__ float smem[4][64];
    __shared__ alignas(16) __nv_bfloat16 sOut[8][8];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[warp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();
    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
        sOut[rr][cc] = __float2bfloat16_rn(__half2float(__float2half_rn(sum)));
    }
    __syncthreads();
    if (tid < rows) {
        const uint4 v = *reinterpret_cast<const uint4 *>(sOut[tid]);
        if constexpr (kWorldSize == 2) {
            StoreGlobalWtU4(&wsRoot->dflashFcSent[page][bid >> 6][bid & 63][tid], v);
        } else {
            StoreGlobalWtU4(&wsRoot->dflashFcSent[page][peerSlot][bid][tid], v);
        }
    }
    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&wsSelf->barDflashFcPage[page], 1);
        if (bid == 0) {
            while (LoadGlobalCgS32(&wsSelf->barDflashFcPage[page]) < kCtas) {}
            StoreGlobalCgS32(&wsSelf->dflashFcSeq, seq);
        }
    }
#endif
}

template <typename NormT>
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70DFlashGatherFcNormTp2RootKernel(
        const half * __restrict__ f0, const half * __restrict__ f1,
        const half * __restrict__ f2, const half * __restrict__ f3,
        const half * __restrict__ f4,
        int s0, int s1, int s2, int s3, int s4,
        const half * __restrict__ fcW,
        const NormT * __restrict__ normW,
        half * __restrict__ scHalfOut,
        Sm70HyperMixPeerBuffer * __restrict__ wsSelf,
        int rows, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kTotalK = 10240;
    const int bid = blockIdx.x;  // 0..127 -> 8 cols/rank x 2 ranks = 16 cols/CTA!
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int colBase = bid * 8;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);

    __shared__ int sSeq;
    if (tid == 0) sSeq = LoadGlobalCgS32(&wsSelf->dflashFcSeq) + 1;
    __syncthreads();
    const int seq = sSeq;
    const int page = seq & 3;
    const int clearPage = (page + 2) & 3;
    if (bid == 0 && tid < 8) {
        wsSelf->dflashSumSq[clearPage][tid] = 0.0f;
        if (tid == 0) StoreGlobalCgS32(&wsSelf->barDflashFcPage[clearPage], 0);
    }

    const half * __restrict__ wRow = fcW + size_t(colBase + rLane) * kTotalK;
    const bool validRow = (rLane < rows);
    float acc[8] = {};
    auto accumFeat = [&](const half * __restrict__ fPtr, int fStride, int fIdx) {
        const half * __restrict__ fp = validRow ? (fPtr + size_t(rLane) * fStride) : nullptr;
        const half * __restrict__ wf = wRow + size_t(fIdx) * 2048;
        const int sBegin = warp * 16;
        const int sEnd = sBegin + 16;
#pragma unroll 4
        for (int s = sBegin; s < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (fp) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(fp + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(fp + k0 + 32));
            }
            const uint4 w0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0));
            const uint4 w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0 + 32));
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    };
    accumFeat(f0, s0, 0);
    accumFeat(f1, s1, 1);
    accumFeat(f2, s2, 2);
    accumFeat(f3, s3, 3);
    accumFeat(f4, s4, 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    __shared__ float smem[4][64];
    __shared__ alignas(16) __nv_bfloat16 sAll[2][8][8];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[warp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();

    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
        sAll[0][rr][cc] = __float2bfloat16_rn(__half2float(__float2half_rn(sum)));
    } else if (tid >= 64 && tid < 64 + rows) {
        const int rr = tid - 64;
        uint4 *slot = &wsSelf->dflashFcSent[page][bid >> 6][bid & 63][rr];
        uint4 v;
        do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
        StoreGlobalCgU4(slot, kSent);
        *reinterpret_cast<uint4 *>(sAll[1][rr]) = v;
    }
    __syncthreads();

    // 128 threads = 8 rows x 16 cols (2 ranks x 8 cols) in 1 single pass!
    const int rr = tid >> 4;
    if (rr < rows) {
        const int rk = (tid >> 3) & 1;
        const int cc = tid & 7;
        const float bv = __bfloat162float(sAll[rk][rr][cc]);
        float sq = bv * bv;
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
        if ((tid & 15) == 0) atomicAdd(&wsSelf->dflashSumSq[page][rr], sq);
    }
    __syncthreads();
    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&wsSelf->barDflashFcPage[page], 1);
        while (LoadGlobalCgS32(&wsSelf->barDflashFcPage[page]) < 128) {}
        if (bid == 0) StoreGlobalCgS32(&wsSelf->dflashFcSeq, seq);
    }
    __syncthreads();

    __shared__ float sInvRms[8];
    if (tid < rows) {
        sInvRms[tid] = rsqrtf(LoadGlobalCgF32Early(&wsSelf->dflashSumSq[page][tid]) * (1.0f / float(kHidden)) + eps);
    }
    __syncthreads();

    if (rr < rows) {
        const int rk = (tid >> 3) & 1;
        const int cc = tid & 7;
        const int ch = rk * 1024 + colBase + cc;
        float nw;
        if constexpr (std::is_same_v<NormT, __nv_bfloat16>) {
            nw = __bfloat162float(__ldg(normW + ch));
        } else {
            nw = __ldg(normW + ch);
        }
        const float bv = __bfloat162float(sAll[rk][rr][cc]);
        const float normedBf = __bfloat162float(__float2bfloat16_rn(bv * sInvRms[rr] * nw));
        scHalfOut[size_t(rr) * kHidden + ch] = __float2half_rn(normedBf);
    }
#endif
}

template <typename NormT>
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70DFlashGatherFcNormTp4RootKernel(
        const half * __restrict__ f0, const half * __restrict__ f1,
        const half * __restrict__ f2, const half * __restrict__ f3,
        const half * __restrict__ f4,
        int s0, int s1, int s2, int s3, int s4,
        const half * __restrict__ fcW,
        const NormT * __restrict__ normW,
        half * __restrict__ scHalfOut,
        Sm70HyperMixPeerBuffer * __restrict__ wsSelf,
        int rows, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kTotalK = 10240;
    const int bid = blockIdx.x;  // 0..63 -> 8 cols/rank x 4 ranks = 32 cols/CTA!
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
    const int colBase = bid * 8;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);

    __shared__ int sSeq;
    if (tid == 0) sSeq = LoadGlobalCgS32(&wsSelf->dflashFcSeq) + 1;
    __syncthreads();
    const int seq = sSeq;
    const int page = seq & 3;
    const int clearPage = (page + 2) & 3;
    if (bid == 0 && tid < 8) {
        wsSelf->dflashSumSq[clearPage][tid] = 0.0f;
        if (tid == 0) StoreGlobalCgS32(&wsSelf->barDflashFcPage[clearPage], 0);
    }

    const half * __restrict__ wRow = fcW + size_t(colBase + rLane) * kTotalK;
    const bool validRow = (rLane < rows);
    float acc[8] = {};
    auto accumFeat = [&](const half * __restrict__ fPtr, int fStride, int fIdx) {
        const half * __restrict__ fp = validRow ? (fPtr + size_t(rLane) * fStride) : nullptr;
        const half * __restrict__ wf = wRow + size_t(fIdx) * 2048;
        const int sBegin = warp * 16;
        const int sEnd = sBegin + 16;
#pragma unroll 4
        for (int s = sBegin; s < sEnd; s += 2) {
            const int k0 = (s << 5) + (qp << 3);
            uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
            if (fp) {
                a0 = __ldg(reinterpret_cast<const uint4 *>(fp + k0));
                a1 = __ldg(reinterpret_cast<const uint4 *>(fp + k0 + 32));
            }
            const uint4 w0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0));
            const uint4 w1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wf + k0 + 32));
            fp16_mma884::Mma884(acc, a0.x, a0.y, w0.x, w0.y);
            fp16_mma884::Mma884(acc, a0.z, a0.w, w0.z, w0.w);
            fp16_mma884::Mma884(acc, a1.x, a1.y, w1.x, w1.y);
            fp16_mma884::Mma884(acc, a1.z, a1.w, w1.z, w1.w);
        }
    };
    accumFeat(f0, s0, 0);
    accumFeat(f1, s1, 1);
    accumFeat(f2, s2, 2);
    accumFeat(f3, s3, 3);
    accumFeat(f4, s4, 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    __shared__ float smem[4][64];
    __shared__ alignas(16) __nv_bfloat16 sAll[4][8][8];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[warp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();

    if (tid < rows * 8) {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const float sum = (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
        sAll[0][rr][cc] = __float2bfloat16_rn(__half2float(__float2half_rn(sum)));
    } else if (tid >= 64 && tid < 64 + 3 * rows) {
        const int rem = tid - 64;
        const int pIdx = rem / rows;
        const int rr = rem - pIdx * rows;
        uint4 *slot = &wsSelf->dflashFcSent[page][pIdx][bid][rr];
        uint4 v;
        do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
        StoreGlobalCgU4(slot, kSent);
        *reinterpret_cast<uint4 *>(sAll[pIdx + 1][rr]) = v;
    }
    __syncthreads();

    // All 128 threads accumulate sumSq across 4 ranks x 8 cols (128 threads = 4 rows x 32 cols in 2 passes!)
    for (int pass = 0; pass < 2; ++pass) {
        const int rr = pass * 4 + warp;
        if (rr < rows) {
            const int rk = lane >> 3; // 0..3
            const int cc = lane & 7;  // 0..7
            const float bv = __bfloat162float(sAll[rk][rr][cc]);
            float sq = bv * bv;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
            if (lane == 0) atomicAdd(&wsSelf->dflashSumSq[page][rr], sq);
        }
    }
    __syncthreads();
    if (tid == 0) {
        FenceGpuSm70();
        atomicAdd(&wsSelf->barDflashFcPage[page], 1);
        while (LoadGlobalCgS32(&wsSelf->barDflashFcPage[page]) < 64) {}
        if (bid == 0) StoreGlobalCgS32(&wsSelf->dflashFcSeq, seq);
    }
    __syncthreads();

    __shared__ float sInvRms[8];
    if (tid < rows) {
        sInvRms[tid] = rsqrtf(LoadGlobalCgF32Early(&wsSelf->dflashSumSq[page][tid]) * (1.0f / float(kHidden)) + eps);
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        const int rr = pass * 4 + warp;
        if (rr < rows) {
            const int rk = lane >> 3;
            const int cc = lane & 7;
            const int ch = rk * 512 + colBase + cc;
            float nw;
            if constexpr (std::is_same_v<NormT, __nv_bfloat16>) {
                nw = __bfloat162float(__ldg(normW + ch));
            } else {
                nw = __ldg(normW + ch);
            }
            const float bv = __bfloat162float(sAll[rk][rr][cc]);
            const float normedBf = __bfloat162float(__float2bfloat16_rn(bv * sInvRms[rr] * nw));
            scHalfOut[size_t(rr) * kHidden + ch] = __float2half_rn(normedBf);
        }
    }
#endif
}

bool PrepareSm70DFlashFcTp4(int rootDevice, const Data &fcWeight, const void **peerShards) {
    if (!DecodeFusion::Current().hasLocalKernels() || !peerShards || rootDevice < 0 || rootDevice >= 8) return false;
    if (fcWeight.dataDevice != CUDA || fcWeight.dataType != FLOAT16 || !fcWeight.cudaData ||
        fcWeight.dims != std::vector<int>({2048, 10240}) ||
        (reinterpret_cast<uintptr_t>(fcWeight.cudaData) & 15) != 0) return false;
    const auto *rootW = static_cast<const half *>(fcWeight.cudaData);
    FastllmVoltaTaggedPeerTransport peer{};
    if (!FastllmGetVoltaTaggedPeerTransport(rootDevice, peer) || peer.rank != 0) return false;
    Sm70HyperMixPeerBuffers sent{};
    if (!GetSm70HyperMixPeerBuffers(rootDevice, sent)) return false;

    const int world = peer.worldSize;
    if (world != 2 && world != 4) return false;
    const int colsPerRank = 2048 / world;

    const size_t shardBytes = size_t(colsPerRank) * 10240 * sizeof(half);
    for (int r = 1; r < world; ++r) {
        const int device = peer.devices[r];
        if (device < 0 || device >= 8) return false;
        const Sm70WeightPackKey key{Sm70PackKind::DraftFc, device, {&fcWeight}, {world, r, rootDevice}};
        peerShards[device] = GetSm70WeightPack(key, shardBytes, [&](void *dst, cudaStream_t stream) {
            const half *start = rootW + size_t(r) * colsPerRank * 10240;
            return cudaMemcpyPeerAsync(dst, device, start, rootDevice, shardBytes, stream) == cudaSuccess;
        });
        if (!peerShards[device]) return false;
    }
    return true;
}

bool TryDraftFcPeerShard(int deviceId, int rows, const std::vector<Data> &features, const void *shard) {
    if (!DecodeFusion::Current().hasLocalKernels() || rows != 8 || features.size() != 5 ||
        deviceId < 0 || deviceId >= 8) return false;
    const auto *fcShard = static_cast<const half *>(shard);
    if (!fcShard) return false;
    Sm70HyperMixPeerBuffers sent{};
    if (!GetSm70HyperMixPeerBuffers(deviceId, sent) || sent.rank <= 0 || sent.rank >= sent.worldSize) return false;
    const half *fPtrs[5];
    int fStrides[5];
    for (int i = 0; i < 5; ++i) {
        const Data &cap = features[i];
        if (cap.dataDevice != CUDA || !cap.cudaData || cap.dataType != FLOAT16 ||
            cap.dims.size() != 3 || cap.dims[0] != 1 || cap.dims[1] < rows || cap.dims[2] != 2048 ||
            cap.strides.size() != 3 || (cap.strides[1] % 8) != 0 ||
            (reinterpret_cast<uintptr_t>(cap.cudaData) & 15) != 0) {
            return false;
        }
        fPtrs[i] = static_cast<const half *>(cap.cudaData);
        fStrides[i] = int(cap.strides[1]);
    }
    if (sent.worldSize == 2) {
        Qwen4Sm70DFlashFcPeerShardKernel<2><<<128, 128, 0, cudaStreamPerThread>>>(
            fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
            fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
            fcShard, sent.self, sent.p0, 0, rows);
    } else {
        Sm70HyperMixPeerBuffer *wsRoot = (sent.rank == 1) ? sent.p2 : ((sent.rank == 2) ? sent.p1 : sent.p0);
        Qwen4Sm70DFlashFcPeerShardKernel<4><<<64, 128, 0, cudaStreamPerThread>>>(
            fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
            fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
            fcShard, sent.self, wsRoot, sent.rank - 1, rows);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool TrySm70DFlashPrecomputeAllKv(
        int deviceId,
        int rows,
        const std::vector<Data> &features,
        const Data &fcWeight,
        const Data &normWeight,
        const Data &allKvWeight,
        float eps,
        Data &scHalf,
        Data &outAllKv,
        bool tp4FcSharded) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (rows != 8 || features.size() != 5) return false;
    if (!tp4FcSharded && (FastllmCudaRuntimeArch() == 75 || FastllmCudaRuntimeArch() == 89) &&
        fcWeight.dataType == NVFP4_BLOCK_16 &&
        allKvWeight.dataType == NVFP4_BLOCK_16 && allKvWeight.dims == std::vector<int>({2560, 2048}) &&
        normWeight.dataDevice == CUDA && normWeight.cudaData && normWeight.dataType == FLOAT32 &&
        normWeight.dataDeviceIds == fcWeight.dataDeviceIds && normWeight.Count(0) == 2048) {
        // Keep the two BF16 rounding points in the non-sharded draft.
        Data projected, normalized;
        return FastllmCudaDFlashNvfp4Sm75(features.front(), fcWeight, projected, &features) &&
               PrepareOutput(normalized, BFLOAT16, projected.dims, deviceId) &&
               FastllmCudaRMSNorm(projected, const_cast<Data &>(normWeight), normalized, eps) &&
               FastllmCudaDFlashNvfp4Sm75(normalized, allKvWeight, outAllKv);
    }
    if (fcWeight.dataDevice != CUDA || fcWeight.dataType != FLOAT16 || !fcWeight.cudaData ||
        fcWeight.dims != std::vector<int>({2048, 10240}) ||
        (reinterpret_cast<uintptr_t>(fcWeight.cudaData) & 15) != 0 ||
        allKvWeight.dataDevice != CUDA || allKvWeight.dataType != FLOAT16 || !allKvWeight.cudaData ||
        allKvWeight.dims.size() != 2 || allKvWeight.dims[1] != 2048 || (allKvWeight.dims[0] % 8) != 0 ||
        (reinterpret_cast<uintptr_t>(allKvWeight.cudaData) & 15) != 0 ||
        normWeight.dataDevice != CUDA || !normWeight.cudaData ||
        (normWeight.dataType != BFLOAT16 && normWeight.dataType != FLOAT32) ||
        normWeight.Count(0) != 2048 ||
        !scHalf.cudaData || scHalf.dataType != FLOAT16 ||
        !outAllKv.cudaData || outAllKv.dataType != BFLOAT16) {
        return false;
    }
    const half *fPtrs[5];
    int fStrides[5];
    for (int i = 0; i < 5; ++i) {
        const Data &cap = features[i];
        if (cap.dataDevice != CUDA || !cap.cudaData || cap.dataType != FLOAT16 ||
            cap.dims.size() != 3 || cap.dims[0] != 1 || cap.dims[1] < rows || cap.dims[2] != 2048 ||
            cap.strides.size() != 3 || (cap.strides[1] % 8) != 0 ||
            (reinterpret_cast<uintptr_t>(cap.cudaData) & 15) != 0) {
            return false;
        }
        fPtrs[i] = static_cast<const half *>(cap.cudaData);
        fStrides[i] = int(cap.strides[1]);
    }
    Sm70HyperMixWorkspace *ws = GetSm70HyperMixWorkspace(deviceId);
    if (!ws) return false;

    const int kvOutCols = allKvWeight.dims[0];
    scHalf.Resize({1, rows, 2048});
    outAllKv.Resize({1, rows, kvOutCols});
    Sm70HyperMixPeerBuffers sent{};
    const bool useTp4 = tp4FcSharded &&
        GetSm70HyperMixPeerBuffers(deviceId, sent) && sent.rank == 0;
    if (useTp4) {
        if (sent.worldSize == 2) {
            if (normWeight.dataType == BFLOAT16) {
                Qwen4Sm70DFlashGatherFcNormTp2RootKernel<__nv_bfloat16><<<128, 128, 0, cudaStreamPerThread>>>(
                    fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
                    fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
                    static_cast<const half *>(fcWeight.cudaData),
                    static_cast<const __nv_bfloat16 *>(normWeight.cudaData),
                    static_cast<half *>(scHalf.cudaData), sent.self, rows, eps);
            } else {
                Qwen4Sm70DFlashGatherFcNormTp2RootKernel<float><<<128, 128, 0, cudaStreamPerThread>>>(
                    fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
                    fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
                    static_cast<const half *>(fcWeight.cudaData),
                    static_cast<const float *>(normWeight.cudaData),
                    static_cast<half *>(scHalf.cudaData), sent.self, rows, eps);
            }
        } else if (normWeight.dataType == BFLOAT16) {
            Qwen4Sm70DFlashGatherFcNormTp4RootKernel<__nv_bfloat16><<<64, 128, 0, cudaStreamPerThread>>>(
                fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
                fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
                static_cast<const half *>(fcWeight.cudaData),
                static_cast<const __nv_bfloat16 *>(normWeight.cudaData),
                static_cast<half *>(scHalf.cudaData), sent.self, rows, eps);
        } else {
            Qwen4Sm70DFlashGatherFcNormTp4RootKernel<float><<<64, 128, 0, cudaStreamPerThread>>>(
                fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
                fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
                static_cast<const half *>(fcWeight.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<half *>(scHalf.cudaData), sent.self, rows, eps);
        }
    } else if (normWeight.dataType == BFLOAT16) {
        Qwen4Sm70DFlashGatherFcNormKernel<__nv_bfloat16><<<128, 128, 0, cudaStreamPerThread>>>(
            fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
            fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
            static_cast<const half *>(fcWeight.cudaData),
            static_cast<const __nv_bfloat16 *>(normWeight.cudaData),
            static_cast<half *>(scHalf.cudaData), ws, rows, eps);
    } else {
        Qwen4Sm70DFlashGatherFcNormKernel<float><<<128, 128, 0, cudaStreamPerThread>>>(
            fPtrs[0], fPtrs[1], fPtrs[2], fPtrs[3], fPtrs[4],
            fStrides[0], fStrides[1], fStrides[2], fStrides[3], fStrides[4],
            static_cast<const half *>(fcWeight.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            static_cast<half *>(scHalf.cudaData), ws, rows, eps);
    }
    Qwen4Sm70LinearFp16ToBf16Kernel<<<kvOutCols / 8, 128, 0, cudaStreamPerThread>>>(
        static_cast<const half *>(scHalf.cudaData),
        static_cast<const half *>(allKvWeight.cudaData),
        static_cast<__nv_bfloat16 *>(outAllKv.cudaData),
        rows, 2048, kvOutCols);
    return cudaGetLastError() == cudaSuccess;
}

bool TryFusedPleTail(
        const Data &key,
        Data &hyperInput,
        const Data &value,
        const Data &normKey,
        const Data &normQuery,
        const Data &normConv,
        const Data &convWeight,
        const Data &historyIn,
        Data &historyOut,
        Data *normalizedCapture,
        Data *pleOut,
        int hcCount,
        int convKernel,
        int dilation,
        float eps,
        int deviceId, int requests) {
    if (FastllmCudaRuntimeArch() == 120 && !CanRunVerifyCohort(deviceId)) return false;
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (hcCount != 4 || convKernel != 4 || dilation != 3) return false;
    if (key.dataDevice != CUDA || key.dataType != FLOAT32 || !key.cudaData ||
        hyperInput.dataDevice != CUDA || hyperInput.dataType != FLOAT32 || !hyperInput.cudaData ||
        value.dataDevice != CUDA || value.dataType != FLOAT32 || !value.cudaData ||
        key.dims.size() != 3 || key.dims[0] != 1 || key.dims[2] != 8192 ||
        hyperInput.dims != key.dims ||
        value.dims.size() != 3 || value.dims[0] != 1 || value.dims[1] != key.dims[1] || value.dims[2] != 2048) {
        return false;
    }
    if (requests <= 0 || key.dims[1] % requests) return false;
    const int rows = key.dims[1] / requests;
    if (rows < 1 || rows > 8) return false;
    if (normKey.dataDevice != CUDA || normKey.dataType != FLOAT32 || !normKey.cudaData || normKey.Count(0) != 8192 ||
        normQuery.dataDevice != CUDA || normQuery.dataType != FLOAT32 || !normQuery.cudaData || normQuery.Count(0) != 8192 ||
        normConv.dataDevice != CUDA || normConv.dataType != FLOAT32 || !normConv.cudaData || normConv.Count(0) != 8192 ||
        convWeight.dataDevice != CUDA || convWeight.dataType != FLOAT32 || !convWeight.cudaData ||
        convWeight.Count(0) != 8192ULL * 4ULL || (reinterpret_cast<uintptr_t>(convWeight.cudaData) & 15) != 0 ||
        historyIn.dataDevice != CUDA || historyIn.dataType != FLOAT32 || !historyIn.cudaData ||
        historyIn.Count(0) != 9ULL * 8192ULL ||
        historyOut.dataDevice != CUDA || historyOut.dataType != FLOAT32 || !historyOut.cudaData ||
        historyOut.Count(0) != 9ULL * 8192ULL) {
        return false;
    }
    Sm70HyperMixWorkspace *ws = requests > 1 ? VerifyTiles<Sm70HyperMixWorkspace>(deviceId, requests)
                                            : GetSm70HyperMixWorkspace(deviceId);
    if (!ws) return false;

    if (normalizedCapture && !PrepareOutput(*normalizedCapture, FLOAT32, key.dims, deviceId)) return false;
    if (pleOut && !PrepareOutput(*pleOut, FLOAT32, key.dims, deviceId)) return false;

    Qwen4Sm70PleTailFusedKernel<<<dim3(64, requests), 256, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(key.cudaData),
        static_cast<float *>(hyperInput.cudaData),
        static_cast<const float *>(value.cudaData),
        static_cast<const float *>(normKey.cudaData),
        static_cast<const float *>(normQuery.cudaData),
        static_cast<const float *>(normConv.cudaData),
        static_cast<const float *>(convWeight.cudaData),
        static_cast<const float *>(historyIn.cudaData),
        static_cast<float *>(historyOut.cudaData),
        normalizedCapture ? static_cast<float *>(normalizedCapture->cudaData) : nullptr,
        pleOut ? static_cast<float *>(pleOut->cudaData) : nullptr,
        ws, rows, eps);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

__device__ __forceinline__ uint64_t PleNextPeerStep(uint64_t s) {
    return (s + 1ULL == 0xffffffffULL) ? 0ULL : (s + 1ULL);
}


// Kernel 1 (32 CTAs x 256 threads): Rank 0 converts pleEmbeddings FP32->FP16 into ws->normHalf
// and pushes rows*(K/8) 16B uint4 sentinel packets to Ranks 1..3; Ranks 1..3 receive into ws->normHalf.
template<bool PackFp8 = false, bool PackHalf = false>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70PleBcastEmbedKernel(
        const float * __restrict__ pleEmbedRank0,
        Sm70HyperMixWorkspace * __restrict__ ws,
        Sm70HyperMixPeerPtrs peer,
        Sm70HyperMixPeerBuffers sent,
        int rows, int K) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x;  // 0..31 (each CTA owns peer.epochs[bid]!)
    const int tid = threadIdx.x; // 0..255
    __shared__ uint64_t sStep;
    if (tid == 0) {
        const uint64_t st = peer.epochs[bid];
        sStep = st;
        peer.epochs[bid] = PleNextPeerStep(st);
    }
    __syncthreads();

    const int embedPage = int(sStep & 3ULL);
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    if (sent.worldSize == 2 && !PackHalf) {
        // Exact FP32 PLE embedding broadcast for TP2 (preserves exact FP32 precision matching rows=1).
        const int u4Count = rows * (K >> 2);
        uint4 * __restrict__ dstU4 = reinterpret_cast<uint4 *>(&ws->pleEmbedF32[0][0]);
        if (peer.rank == 0) {
            const uint4 * __restrict__ srcU4 = reinterpret_cast<const uint4 *>(pleEmbedRank0);
            for (int idx = bid * 256 + tid; idx < u4Count; idx += 32 * 256) {
                const uint4 v = __ldg(srcU4 + idx);
                dstU4[idx] = v;
                if constexpr (PackFp8)
                    fp8_fused::PackFloatFragment<false>(ws->pleTiles[(idx >> 5) & 15],
                        *reinterpret_cast<const float4 *>(&v), idx >> 9);
                StoreGlobalWtU4(&sent.p0->pleEmbedSent[embedPage][idx], v);
            }
        } else {
            for (int idx = bid * 256 + tid; idx < u4Count; idx += 32 * 256) {
                uint4 *slot = &sent.self->pleEmbedSent[embedPage][idx];
                uint4 v;
                do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
                StoreGlobalCgU4(slot, kSent);
                dstU4[idx] = v;
                if constexpr (PackFp8)
                    fp8_fused::PackFloatFragment<false>(ws->pleTiles[(idx >> 5) & 15],
                        *reinterpret_cast<const float4 *>(&v), idx >> 9);
            }
        }
        return;
    }
    const int u4Count = rows * (K >> 3);
    uint4 * __restrict__ dstU4 = reinterpret_cast<uint4 *>(&ws->normHalf[0][0]);

    if (peer.rank == 0) {
        const float4 * __restrict__ srcF4 = reinterpret_cast<const float4 *>(pleEmbedRank0);
        for (int idx = bid * 256 + tid; idx < u4Count; idx += 32 * 256) {
            const float4 f0 = __ldg(srcF4 + idx * 2 + 0);
            const float4 f1 = __ldg(srcF4 + idx * 2 + 1);
            const half2 h0 = __floats2half2_rn(f0.x, f0.y);
            const half2 h1 = __floats2half2_rn(f0.z, f0.w);
            const half2 h2 = __floats2half2_rn(f1.x, f1.y);
            const half2 h3 = __floats2half2_rn(f1.z, f1.w);
            const uint4 v = make_uint4(
                *reinterpret_cast<const uint32_t *>(&h0),
                *reinterpret_cast<const uint32_t *>(&h1),
                *reinterpret_cast<const uint32_t *>(&h2),
                *reinterpret_cast<const uint32_t *>(&h3));
            dstU4[idx] = v;
            StoreGlobalWtU4(&sent.p0->pleEmbedSent[embedPage][idx], v);
            if constexpr (!PackHalf) {
                StoreGlobalWtU4(&sent.p1->pleEmbedSent[embedPage][idx], v);
                StoreGlobalWtU4(&sent.p2->pleEmbedSent[embedPage][idx], v);
            }
        }
    } else {
        for (int idx = bid * 256 + tid; idx < u4Count; idx += 32 * 256) {
            uint4 *slot = &sent.self->pleEmbedSent[embedPage][idx];
            uint4 v;
            do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
            StoreGlobalCgU4(slot, kSent);
            dstU4[idx] = v;
        }
    }
#endif
}

// Each CTA owns sixteen output features. Reuse the FP32 decomposition
// and K-warp reduction order of FloatTileLinear, sending peer output directly
// to the existing PLE tail in 16-byte packets.
__global__ __launch_bounds__(128)
void Sm75Fp8PleShard(fp8_fused::FloatProjectionWeight key, fp8_fused::FloatProjectionWeight value,
                     float *keyOut, float *valueOut, const Sm70HyperMixWorkspace *ws,
                     Sm70HyperMixPeerPtrs peer, Sm70HyperMixPeerBuffers sent) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool isKey = blockIdx.x < 256;
    const int col = int(isKey ? blockIdx.x : blockIdx.x - 256) * 16;
    const int cb = col + peer.rank * (isKey ? 4096 : 1024);
    float sum[4] = {};
    for (int kb = warp; kb < 16; kb += 4)
        fp8_fused::FloatTileDot<false>(isKey ? key : value, &ws->pleEmbedF32[0][0],
                                      ws->pleTiles[kb], 0, cb, kb, 8, sum);
    __shared__ float4 partial[4][32];
    __shared__ alignas(16) float tile[8][16];
    partial[warp][lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    __syncthreads();
    const int r = tid >> 4, c = tid & 15;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        acc += reinterpret_cast<const float *>(&partial[i][(c & 7) * 4 + r / 2])[(c / 8) * 2 + r % 2];
    tile[r][c] = acc;
    __syncthreads();
    if (tid < 32) {
        const int row = tid >> 2, u = (col >> 2) + (tid & 3);
        const uint4 v = reinterpret_cast<const uint4 *>(tile[row])[tid & 3];
        if (peer.rank == 0) {
            float *dst = isKey ? keyOut + row * 4096 : valueOut + row * 2048;
            reinterpret_cast<uint4 *>(dst)[u] = v;
        } else {
            const int page = int(peer.epochs[0] & 3ULL);
            if (isKey) StoreGlobalWtU4(&sent.p0->pleKeySent[page][u / 512][row][u % 512], v);
            else StoreGlobalWtU4(&sent.p0->pleValSent[page][u / 128][row][u % 128], v);
        }
    }
}

// Kernel 2 (TP2 exact FP32 x FP16 -> FP32, 640 CTAs x 128 threads):
// Each rank computes 1/2 of key_proj (4096xK = 512 CTAs) + 1/2 of value_proj (1024xK = 128 CTAs)
// using exact FP32 pleEmbedF32 without FP16 input rounding (matches rows=1 RunPLEProjection).
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70PleProjShardTp2F32Kernel(
        const half * __restrict__ keyProjW,
        const half * __restrict__ valProjW,
        float * __restrict__ keyOutRank0,
        float * __restrict__ valOutRank0,
        const Sm70HyperMixWorkspace * __restrict__ ws,
        Sm70HyperMixPeerPtrs peer,
        Sm70HyperMixPeerBuffers sent,
        int rows, int K) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x;  // 0..639
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3 (each warp computes 2 output cols)
    const int lane = tid & 31;

    const bool isKey = (bid < 512);
    const int localColBase = isKey ? (bid * 8) : ((bid - 512) * 8);
    const int shardRowBase = isKey ? (peer.rank * 4096 + localColBase) : (peer.rank * 1024 + localColBase);
    const half * __restrict__ wBase = isKey ? keyProjW : valProjW;
    const uint2 * __restrict__ w0 = reinterpret_cast<const uint2 *>(wBase + size_t(shardRowBase + warp * 2 + 0) * K);
    const uint2 * __restrict__ w1 = reinterpret_cast<const uint2 *>(wBase + size_t(shardRowBase + warp * 2 + 1) * K);
    const float4 * __restrict__ xBase = reinterpret_cast<const float4 *>(&ws->pleEmbedF32[0][0]);
    const int K4 = K >> 2;

    float acc0[8] = {};
    float acc1[8] = {};
    for (int k4 = lane; k4 < K4; k4 += 32) {
        const uint2 u0 = __ldg(w0 + k4);
        const uint2 u1 = __ldg(w1 + k4);
        const float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&u0.x));
        const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&u0.y));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&u1.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&u1.y));
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows) {
                const float4 xv = __ldg(xBase + size_t(r) * K4 + k4);
                acc0[r] = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, b0.x, fmaf(xv.w, b0.y, acc0[r]))));
                acc1[r] = fmaf(xv.x, a1.x, fmaf(xv.y, a1.y, fmaf(xv.z, b1.x, fmaf(xv.w, b1.y, acc1[r]))));
            }
        }
    }

    __shared__ alignas(16) float smem[8][8];
    for (int r = 0; r < rows; ++r) {
        float s0 = acc0[r];
        float s1 = acc1[r];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, d);
            s1 += __shfl_xor_sync(0xffffffffu, s1, d);
        }
        if (lane == 0) {
            smem[r][warp * 2 + 0] = s0;
            smem[r][warp * 2 + 1] = s1;
        }
    }
    __syncthreads();

    if (tid < rows * 2) {
        const int rr = tid >> 1;
        const int v2 = tid & 1;
        const uint4 v = reinterpret_cast<const uint4 *>(smem[0])[tid];
        if (peer.rank == 0) {
            if (isKey) {
                *reinterpret_cast<uint4 *>(keyOutRank0 + size_t(rr) * 4096 + localColBase + v2 * 4) = v;
            } else {
                *reinterpret_cast<uint4 *>(valOutRank0 + size_t(rr) * 2048 + localColBase + v2 * 4) = v;
            }
        } else {
            const int plePage = int(peer.epochs[0] & 3ULL);
            Sm70HyperMixPeerBuffer *wsRoot = sent.p0;
            if (isKey) {
                const int pIdx = bid >> 8;
                const int bLocal = bid & 255;
                StoreGlobalWtU4(&wsRoot->pleKeySent[plePage][pIdx][rr][bLocal * 2 + v2], v);
            } else {
                const int vBid = bid - 512;
                const int pIdx = vBid >> 6;
                const int bLocal = vBid & 63;
                StoreGlobalWtU4(&wsRoot->pleValSent[plePage][pIdx][rr][bLocal * 2 + v2], v);
            }
        }
    }
#endif
}

// Kernel 2 (320 CTAs x 128 threads = 1 exact full wave on 80-SM V100!):
// Each rank computes 1/4 of key_proj (2048xK = 256 CTAs) + 1/4 of value_proj (512xK = 64 CTAs).
// Rank 0 writes uint4 directly to keyOut/valOut; Ranks 1..3 push 16B uint4 sentinel to Rank 0!
__global__ __launch_bounds__(128, 8)
void Qwen4Sm70PleProjShardKernel(
        const half * __restrict__ keyProjW,
        const half * __restrict__ valProjW,
        float * __restrict__ keyOutRank0,
        float * __restrict__ valOutRank0,
        const Sm70HyperMixWorkspace * __restrict__ ws,
        Sm70HyperMixPeerPtrs peer,
        Sm70HyperMixPeerBuffers sent,
        int rows, int K) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x;  // 0..319
    const int tid = threadIdx.x; // 0..127
    const int kWarp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);

    const int keyCtas = (sent.worldSize == 2) ? 512 : 256;
    const int keyColsPerRank = (sent.worldSize == 2) ? 4096 : 2048;
    const int valColsPerRank = (sent.worldSize == 2) ? 1024 : 512;
    const bool isKey = (bid < keyCtas);
    const int localColBase = isKey ? (bid * 8) : ((bid - keyCtas) * 8);
    const int shardRowBase = isKey ? (peer.rank * keyColsPerRank + localColBase) : (peer.rank * valColsPerRank + localColBase);
    const half * __restrict__ wRow = (isKey ? keyProjW : valProjW) + size_t(shardRowBase + rLane) * K;
    const bool validRow = (rLane < rows);
    const half * __restrict__ xRow = validRow ? (&ws->normHalf[0][0] + size_t(rLane) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perWarp = totalSteps >> 2;
    const int rem = totalSteps & 3;
    const int sBegin = kWarp * perWarp + (kWarp < rem ? kWarp : rem);
    const int sEnd = sBegin + perWarp + (kWarp < rem ? 1 : 0);

    float acc[8] = {};
    int s = sBegin;
#pragma unroll 4
    for (; s + 1 < sEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const uint4 wv0 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff0));
        const uint4 wv1 = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff0 + 32));
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            a0 = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff0));
            a1 = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff0 + 32));
        }
        fp16_mma884::Mma884(acc, a0.x, a0.y, wv0.x, wv0.y);
        fp16_mma884::Mma884(acc, a0.z, a0.w, wv0.z, wv0.w);
        fp16_mma884::Mma884(acc, a1.x, a1.y, wv1.x, wv1.y);
        fp16_mma884::Mma884(acc, a1.z, a1.w, wv1.z, wv1.w);
    }
    for (; s < sEnd; ++s) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 wv = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + kOff));
        uint4 a = make_uint4(0, 0, 0, 0);
        if (validRow) a = __ldg(reinterpret_cast<const uint4 *>(xRow + kOff));
        fp16_mma884::Mma884(acc, a.x, a.y, wv.x, wv.y);
        fp16_mma884::Mma884(acc, a.z, a.w, wv.z, wv.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }

    __shared__ alignas(16) float smem[4][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][rr * 8 + cc] = acc[i];
        }
    }
    __syncthreads();

    if (tid < rows * 8) {
        const float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
        // TP2 replaces the FP16 cuBLAS projections and their casts to float.
        smem[0][tid] = sent.worldSize == 2 ? __half2float(__float2half_rn(sum)) : sum;
    }
    __syncthreads();

    if (tid < rows * 2) {
        const int rr = tid >> 1;
        const int v2 = tid & 1;
        const uint4 v = reinterpret_cast<const uint4 *>(smem[0])[tid];
        if (peer.rank == 0) {
            if (isKey) {
                *reinterpret_cast<uint4 *>(keyOutRank0 + size_t(rr) * keyColsPerRank + localColBase + v2 * 4) = v;
            } else {
                *reinterpret_cast<uint4 *>(valOutRank0 + size_t(rr) * 2048 + localColBase + v2 * 4) = v;
            }
        } else {
            const int plePage = int(peer.epochs[0] & 3ULL); // Read-only! Advanced by Kernel 3 on all ranks.
            if (sent.worldSize == 2) {
                Sm70HyperMixPeerBuffer *wsRoot = sent.p0;
                if (isKey) {
                    const int pIdx = bid >> 8;     // 0..1 (groups 2..3)
                    const int bLocal = bid & 255;  // 0..255
                    StoreGlobalWtU4(&wsRoot->pleKeySent[plePage][pIdx][rr][bLocal * 2 + v2], v);
                } else {
                    const int vBid = bid - 512;    // 0..127
                    const int pIdx = vBid >> 6;    // 0..1 (val quarters 2..3)
                    const int bLocal = vBid & 63;  // 0..63
                    StoreGlobalWtU4(&wsRoot->pleValSent[plePage][pIdx][rr][bLocal * 2 + v2], v);
                }
            } else {
                Sm70HyperMixPeerBuffer *wsRoot = (sent.rank == 1) ? sent.p2 : ((sent.rank == 2) ? sent.p1 : sent.p0);
                const int pIdx = sent.rank - 1;
                if (isKey) {
                    StoreGlobalWtU4(&wsRoot->pleKeySent[plePage][pIdx][rr][bid * 2 + v2], v);
                } else {
                    StoreGlobalWtU4(&wsRoot->pleValSent[plePage][pIdx][rr][(bid - 256) * 2 + v2], v);
                }
            }
        }
    }
#endif
}

// Kernel 3a (Rank 0 only, 64 CTAs x 256 threads):
// 1-Barrier exact FP32 PLE: receives peer key/val shards via 16B uint4 sentinel (4x fewer polls!),
// factors invK*invQ out of pleDot to eliminate Phase 2 + 2nd GridBarrier64 + 512 KiB keyBuf HBM,
// computes val^2 in Phase 1, and pushes updated residual via 16B uint4 sentinel to Ranks 1..3!
template <bool Ordered>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70PleTailFusedPeerKernel(
        const float * __restrict__ keyBufRank0,
        float * __restrict__ hyperInOut,
        float * __restrict__ valBuf,
        const float * __restrict__ normKeyW,
        const float * __restrict__ normQryW,
        const float * __restrict__ normConvW,
        const float * __restrict__ convWeight,
        const float * __restrict__ histIn,
        float * __restrict__ histOut,
        float * __restrict__ normCapOut,
        Sm70HyperMixWorkspace * __restrict__ ws,
        Sm70HyperMixPeerPtrs peer,
        Sm70HyperMixPeerBuffers sent,
        int rows, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kHidden = 2048;
    constexpr int kChannels = 8192;
    constexpr int kHistLen = 9;
    const int bid = blockIdx.x;  // 0..63
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int cBase = bid * 32;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);

    int localSense = LoadAcquireGpuS32(&ws->barrierSense);
    __shared__ uint64_t sStep1;
    if (tid == 0) sStep1 = peer.epochs[bid & 31];
    __shared__ float sProb[8][4];
    __shared__ float sInvG[8][4];
    __shared__ alignas(16) union {
        struct {
            alignas(16) float keyPeer[8][3][32]; // 3 KiB
            alignas(16) float valPeer[8][3][32]; // 3 KiB
        } p1;
        struct {
            alignas(16) float normed[8][128];    // 4 KiB
            alignas(16) float newH[8][128];      // 4 KiB
        } p4;
    } smem;
    __syncthreads();

    const uint64_t step1 = sStep1;
    const int plePage = int(step1 & 3ULL);
    const int pleSlot = Ordered ? 0 : (LoadGlobalCgS32(&sent.self->pleSumToggle) & 1);
    const int clrSlot = pleSlot ^ 1;
    if (!Ordered && bid == 0 && tid < 128) {
        sent.self->pleSums[clrSlot][tid >> 5][(tid >> 2) & 7][tid & 3] = 0.0f;
    }

    // Phase 1 (SINGLE-PASS!): Receive peer key[1..3] & val[1..3] via 16B uint4 sentinel +
    // compute sumSq(key), sumSq(query), factored rawDot = sum((kv*nwK)*(qv*nwQ)), and sum(val^2)!
    if (warp < rows) {
        const int rr = warp;
        // Poll peer key shards simultaneously (TP4: 3 peers x 8 uint4s; TP2: 2 slots x 8 uint4s)
        const int keyPollLanes = (sent.worldSize == 2) ? 16 : 24;
        if (lane < keyPollLanes) {
            const int pIdx = lane >> 3;
            const int v8 = lane & 7;
            uint4 *slot = &sent.self->pleKeySent[plePage][pIdx][rr][bid * 8 + v8];
            uint4 v;
            do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
            StoreGlobalCgU4(slot, kSent);
            reinterpret_cast<uint4 *>(smem.p1.keyPeer[rr][pIdx])[v8] = v;
        }
        __syncwarp();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int ch = g * kHidden + cBase + lane;
            const size_t idx = size_t(rr) * kChannels + ch;
            float kv;
            if (sent.worldSize == 2) {
                kv = (g < 2) ? __ldg(keyBufRank0 + size_t(rr) * 4096 + g * kHidden + cBase + lane)
                             : smem.p1.keyPeer[rr][g - 2][lane];
            } else {
                kv = (g == 0) ? __ldg(keyBufRank0 + size_t(rr) * kHidden + cBase + lane)
                              : smem.p1.keyPeer[rr][g - 1][lane];
            }
            const float qv = hyperInOut[idx];
            const float nwK = __ldg(normKeyW + ch);
            const float nwQ = __ldg(normQryW + ch);
            float sk = kv * kv;
            float sq = qv * qv;
            float dot = (kv * nwK) * (qv * nwQ);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sk += __shfl_xor_sync(0xffffffffu, sk, d);
                sq += __shfl_xor_sync(0xffffffffu, sq, d);
                dot += __shfl_xor_sync(0xffffffffu, dot, d);
            }
            if (lane == 0) {
                if constexpr (Ordered) {
                    auto &parts = static_cast<Sm70HyperMixPeerBufferOrdered *>(sent.self)->plePartial[rr];
                    parts[g][bid] = sk;
                    parts[4 + g][bid] = sq;
                    parts[8 + g][bid] = dot;
                } else {
                    atomicAdd(&sent.self->pleSums[pleSlot][0][rr][g], sk);
                    atomicAdd(&sent.self->pleSums[pleSlot][1][rr][g], sq);
                    atomicAdd(&sent.self->pleSums[pleSlot][2][rr][g], dot);
                }
            }
        }
        if (bid < 16) {
            if (lane < keyPollLanes) {
                const int pIdx = lane >> 3;
                const int v8 = lane & 7;
                uint4 *slot = &sent.self->pleValSent[plePage][pIdx][rr][bid * 8 + v8];
                uint4 v;
                do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
                StoreGlobalCgU4(slot, kSent);
                const int dstQuarter = (sent.worldSize == 2) ? (pIdx + 2) : (pIdx + 1);
                *reinterpret_cast<uint4 *>(valBuf + size_t(rr) * kHidden + dstQuarter * 512 + cBase + v8 * 4) = v;
                reinterpret_cast<uint4 *>(smem.p1.valPeer[rr][pIdx])[v8] = v;
            }
            __syncwarp();
            const float v0 = valBuf[size_t(rr) * kHidden + cBase + lane];
            const float v1 = (sent.worldSize == 2) ? valBuf[size_t(rr) * kHidden + 512 + cBase + lane]
                                                   : smem.p1.valPeer[rr][0][lane];
            const float v2 = (sent.worldSize == 2) ? smem.p1.valPeer[rr][0][lane]
                                                   : smem.p1.valPeer[rr][1][lane];
            const float v3 = (sent.worldSize == 2) ? smem.p1.valPeer[rr][1][lane]
                                                   : smem.p1.valPeer[rr][2][lane];
            float sv = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, d);
            if (lane == 0) {
                if constexpr (Ordered) {
                    static_cast<Sm70HyperMixPeerBufferOrdered *>(sent.self)->plePartial[rr][12][bid] = sv;
                } else {
                    atomicAdd(&sent.self->pleSums[pleSlot][3][rr][0], sv);
                }
            }
        }
    }
    // THE ONLY FULL-GRID BARRIER IN PLE!
    GridBarrier64(&ws->barrierCounter, &ws->barrierSense, localSense);

    if (bid < 32 && tid == 0) {
        peer.epochs[bid] = PleNextPeerStep(step1);
        if (!Ordered && bid == 0) StoreGlobalCgS32(&sent.self->pleSumToggle, clrSlot);
    }

    __shared__ float stableSum[8][13];
    if constexpr (Ordered) {
        // Three groups of four statistics, then one value norm from CTAs 0..15.
        const auto &partial = static_cast<const Sm70HyperMixPeerBufferOrdered *>(sent.self)->plePartial;
        for (int k = warp; k < rows * 13; k += 8) {
            const int rr = k / 13;
            const int type = k % 13;
            const float *x = &partial[rr][type][lane];
            float v = 0.f;
            if (type < 12) v = LoadGlobalCgF32Early(x) + LoadGlobalCgF32Early(x + 32);
            else if (lane < 16) v = LoadGlobalCgF32Early(x);
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
            if (lane == 0) stableSum[rr][type] = v;
        }
        __syncthreads();
    }
    // Phase 3 (zero-barrier): PLEGate prob + analytical invG using factored invK*invQ!
    const float invSqrtH = 1.0f / sqrtf(float(kHidden));
    if (tid < rows * 4) {
        const int rr = tid >> 2;
        const int g = tid & 3;
        const float invK = rsqrtf((Ordered ? stableSum[rr][g] : sent.self->pleSums[pleSlot][0][rr][g]) * (1.0f / float(kHidden)) + eps);
        const float invQ = rsqrtf((Ordered ? stableSum[rr][4 + g] : sent.self->pleSums[pleSlot][1][rr][g]) * (1.0f / float(kHidden)) + eps);
        float gate = ((Ordered ? stableSum[rr][8 + g] : sent.self->pleSums[pleSlot][2][rr][g]) * (invK * invQ)) * invSqrtH;
        if (gate != 0.0f) gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
        const float p = 1.0f / (1.0f + expf(-gate));
        sProb[rr][g] = p;
        sInvG[rr][g] = rsqrtf(((Ordered ? stableSum[rr][12] : sent.self->pleSums[pleSlot][3][rr][0]) * (p * p)) * (1.0f / float(kHidden)) + eps);
    }
    __syncthreads();

    // Phase 4: STACK=0 SMEM NormConv + Dilated Conv + History + Coalesced uint4 Push to Ranks 1..3!
    if (tid < 128) {
        const int ch = bid * 128 + tid;
        const int g = ch >> 11;
        const int vCh = ch & (kHidden - 1);
        const float nwConv = __ldg(normConvW + ch);
        const float4 cw = __ldg(reinterpret_cast<const float4 *>(convWeight) + ch);

        for (int r = 0; r < rows; ++r) {
            const float gv = valBuf[size_t(r) * kHidden + vCh] * sProb[r][g];
            const float nv = gv * sInvG[r][g] * nwConv;
            smem.p4.normed[r][tid] = nv;
            smem.p4.newH[r][tid] = gv; // temporarily hold gated[r]
            if (normCapOut) normCapOut[size_t(r) * kChannels + ch] = nv;
        }
        for (int r = 0; r < rows; ++r) {
            const int r0 = r - 9;
            const int r1 = r - 6;
            const int r2 = r - 3;
            const float s0 = (r0 >= 0) ? smem.p4.normed[r0][tid] : __ldg(histIn + size_t(9 + r0) * kChannels + ch);
            const float s1 = (r1 >= 0) ? smem.p4.normed[r1][tid] : __ldg(histIn + size_t(9 + r1) * kChannels + ch);
            const float s2 = (r2 >= 0) ? smem.p4.normed[r2][tid] : __ldg(histIn + size_t(9 + r2) * kChannels + ch);
            const float s3 = smem.p4.normed[r][tid];
            const float sum = s0 * cw.x + s1 * cw.y + s2 * cw.z + s3 * cw.w;
            const float outV = smem.p4.newH[r][tid] + sum / (1.0f + expf(-sum));
            smem.p4.newH[r][tid] = hyperInOut[size_t(r) * kChannels + ch] + outV;
        }
#pragma unroll
        for (int h = 0; h < kHistLen; ++h) {
            const int srcTok = rows - kHistLen + h;
            histOut[size_t(h) * kChannels + ch] =
                (srcTok >= 0) ? smem.p4.normed[srcTok][tid] : __ldg(histIn + size_t(kHistLen + srcTok) * kChannels + ch);
        }
    }
    __syncthreads();

    // All 256 threads (warp = row 0..7, lane = vec4 0..31 -> 128 floats) write hyperInOut + push 16B uint4 to Peers 1..3!
    if (warp < rows) {
        const uint4 v = reinterpret_cast<const uint4 *>(smem.p4.newH[warp])[lane];
        *reinterpret_cast<uint4 *>(hyperInOut + size_t(warp) * kChannels + bid * 128 + lane * 4) = v;
        StoreGlobalWtU4(&sent.p0->pleResSent[plePage][bid][tid], v);
        if (sent.worldSize == 4) {
            StoreGlobalWtU4(&sent.p1->pleResSent[plePage][bid][tid], v);
            StoreGlobalWtU4(&sent.p2->pleResSent[plePage][bid][tid], v);
        }
    }
#endif
}

// Kernel 3b (Ranks 1..3 only, 32 CTAs x 256 threads):
// Receives updated residual from Rank 0 via 16B uint4 sentinel ring (256 KiB vs 1.57 MiB TagU64!).
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70PlePeerRecvResidualKernel(
        float * __restrict__ hyperOut,
        Sm70HyperMixPeerPtrs peer,
        Sm70HyperMixPeerBuffer * __restrict__ wsSelf,
        int rows) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kChannels = 8192;
    const int bid = blockIdx.x;  // 0..31 (each CTA owns peer.epochs[bid] and handles 2x 128-ch blocks!)
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // row 0..7
    const int lane = tid & 31;   // vec4 0..31 (128 floats)
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);

    __shared__ uint64_t sStep1;
    if (tid == 0) {
        const uint64_t st1 = peer.epochs[bid];
        sStep1 = st1;
        peer.epochs[bid] = PleNextPeerStep(st1);
    }
    __syncthreads();

    const int resPage = int(sStep1 & 3ULL);
    if (warp < rows) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int b64 = bid * 2 + h;
            uint4 *slot = &wsSelf->pleResSent[resPage][b64][tid];
            uint4 v;
            do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
            StoreGlobalCgU4(slot, kSent);
            *reinterpret_cast<uint4 *>(hyperOut + size_t(warp) * kChannels + b64 * 128 + lane * 4) = v;
        }
    }
#endif
}

} // namespace

bool CanShardSm75Fp8Ple(const Data &key, const Data &value, int deviceId, int rows) {
    if (rows != 8 || FastllmCudaRuntimeArch() != 75 ||
        !fp8_fused::ValidBlock128Fp8RowMajor(key, deviceId, 2048, 8192) ||
        !fp8_fused::ValidBlock128Fp8RowMajor(value, deviceId, 2048, 2048) ||
        !fp8_fused::Fp8FusedImageSupports()) return false;
    Sm70HyperMixPeerBuffers peers{};
    return GetSm70HyperMixPeerBuffers(deviceId, peers) && peers.worldSize == 2 &&
        FastllmCudaBlockFp8Scales(const_cast<Data &>(key)) &&
        FastllmCudaBlockFp8Scales(const_cast<Data &>(value));
}

bool CanShardSm75HalfPle(const Data &key, const Data &value, int deviceId, int rows) {
    if (rows != 8 || FastllmCudaRuntimeArch() != 75 ||
        key.dataType != FLOAT16 || value.dataType != FLOAT16 ||
        key.dims != std::vector<int>({8192, 2048}) || value.dims != std::vector<int>({2048, 2048})) return false;
    Sm70HyperMixPeerBuffers peers{};
    return GetSm70HyperMixPeerBuffers(deviceId, peers) && peers.worldSize == 2;
}

bool TryShardedPle(
        const Data *pleEmbeddings,
        const Data &keyProjWeight,
        const Data &valProjWeight,
        Data &hyperInput,
        Data *keyScratch,
        Data *valScratch,
        const Data *normKey,
        const Data *normQuery,
        const Data *normConv,
        const Data *convWeight,
        const Data *historyIn,
        Data *historyOut,
        Data *normalizedCapture,
        int hcCount,
        int convKernel,
        int dilation,
        float eps,
        int deviceId) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (hcCount != 4 || convKernel != 4 || dilation != 3) return false;
    if (hyperInput.dataDevice != CUDA || hyperInput.dataType != FLOAT32 || !hyperInput.cudaData ||
        hyperInput.dims.size() != 3 || hyperInput.dims[0] != 1 || hyperInput.dims[2] != 8192) {
        return false;
    }
    const int rows = hyperInput.dims[1];
    if (rows < 1 || rows > 8) return false;
    const bool fp8 = CanShardSm75Fp8Ple(keyProjWeight, valProjWeight, deviceId, rows);
    const bool directHalfPle = CanShardSm75HalfPle(keyProjWeight, valProjWeight, deviceId, rows);
    if (keyProjWeight.dataDevice != CUDA || (!fp8 && keyProjWeight.dataType != FLOAT16) || !keyProjWeight.cudaData ||
        keyProjWeight.multiDeviceData || keyProjWeight.dims.size() != 2 || keyProjWeight.dims[0] != 8192 ||
        (reinterpret_cast<uintptr_t>(keyProjWeight.cudaData) & 15) != 0) {
        return false;
    }
    const int K = keyProjWeight.dims[1];
    if (K < 128 || (K % 64) != 0 || K > 4096 || rows * (K >> 1) > 32768) return false;
    if (valProjWeight.dataDevice != CUDA || (!fp8 && valProjWeight.dataType != FLOAT16) || !valProjWeight.cudaData ||
        valProjWeight.multiDeviceData || valProjWeight.dims != std::vector<int>({2048, K}) ||
        (reinterpret_cast<uintptr_t>(valProjWeight.cudaData) & 15) != 0) {
        return false;
    }

    FastllmVoltaTaggedPeerTransport peer{};
    if (!FastllmGetVoltaTaggedPeerTransport(deviceId, peer)) return false;
    Sm70HyperMixPeerPtrs peerPtrs{};
    if (!InitSm70HyperMixPeerPtrs(peer, peerPtrs)) return false;

    Sm70HyperMixWorkspace *ws = GetSm70HyperMixWorkspace(deviceId);
    if (!ws) return false;
    Sm70HyperMixPeerBuffers sent{};
    if (!GetSm70HyperMixPeerBuffers(deviceId, sent) ||
        sent.worldSize != peer.worldSize || sent.rank != peer.rank) return false;

    float *keyBuf = nullptr;
    float *valBuf = nullptr;
    const float *pleEmbedPtr = nullptr;
    if (peer.rank == 0) {
        if (!pleEmbeddings || !keyScratch || !valScratch || !normKey || !normQuery ||
            !normConv || !convWeight || !historyIn || !historyOut) {
            return false;
        }
        if (pleEmbeddings->dataDevice != CUDA || pleEmbeddings->dataType != FLOAT32 || !pleEmbeddings->cudaData ||
            (reinterpret_cast<uintptr_t>(pleEmbeddings->cudaData) & 15) != 0 ||
            pleEmbeddings->dims != std::vector<int>({1, rows, K})) {
            return false;
        }
        if (normKey->dataDevice != CUDA || normKey->dataType != FLOAT32 || !normKey->cudaData || normKey->Count(0) != 8192 ||
            normQuery->dataDevice != CUDA || normQuery->dataType != FLOAT32 || !normQuery->cudaData || normQuery->Count(0) != 8192 ||
            normConv->dataDevice != CUDA || normConv->dataType != FLOAT32 || !normConv->cudaData || normConv->Count(0) != 8192 ||
            convWeight->dataDevice != CUDA || convWeight->dataType != FLOAT32 || !convWeight->cudaData ||
            convWeight->Count(0) != 8192ULL * 4ULL || (reinterpret_cast<uintptr_t>(convWeight->cudaData) & 15) != 0 ||
            historyIn->dataDevice != CUDA || historyIn->dataType != FLOAT32 || !historyIn->cudaData ||
            historyIn->Count(0) != 9ULL * 8192ULL ||
            historyOut->dataDevice != CUDA || historyOut->dataType != FLOAT32 || !historyOut->cudaData ||
            historyOut->Count(0) != 9ULL * 8192ULL) {
            return false;
        }
        if (!PrepareOutput(*keyScratch, FLOAT32, {1, rows, (sent.worldSize == 2) ? 4096 : 2048}, deviceId)) return false;
        if (!PrepareOutput(*valScratch, FLOAT32, {1, rows, 2048}, deviceId)) return false;
        if (normalizedCapture && !PrepareOutput(*normalizedCapture, FLOAT32, {1, rows, 8192}, deviceId)) return false;
        keyBuf = static_cast<float *>(keyScratch->cudaData);
        valBuf = static_cast<float *>(valScratch->cudaData);
        pleEmbedPtr = static_cast<const float *>(pleEmbeddings->cudaData);
    }

    const auto stream = cudaStreamPerThread;
    if (fp8) {
        Qwen4Sm70PleBcastEmbedKernel<true><<<32, 256, 0, stream>>>(pleEmbedPtr, ws, peerPtrs, sent, rows, K);
        auto proj = [](const Data &w) {
            return fp8_fused::FloatWeight(w, FastllmCudaBlockFp8Scales(const_cast<Data &>(w)));
        };
        Sm75Fp8PleShard<<<320, 128, 0, stream>>>(proj(keyProjWeight), proj(valProjWeight),
            keyBuf, valBuf, ws, peerPtrs, sent);
    } else if (directHalfPle) {
        Qwen4Sm70PleBcastEmbedKernel<false, true><<<32, 256, 0, stream>>>(pleEmbedPtr, ws, peerPtrs, sent, rows, K);
        Qwen4Sm70PleProjShardKernel<<<640, 128, 0, stream>>>(
            static_cast<const half *>(keyProjWeight.cudaData),
            static_cast<const half *>(valProjWeight.cudaData),
            keyBuf, valBuf, ws, peerPtrs, sent, rows, K);
    } else if (sent.worldSize == 2) {
        Qwen4Sm70PleBcastEmbedKernel<false><<<32, 256, 0, stream>>>(pleEmbedPtr, ws, peerPtrs, sent, rows, K);
        Qwen4Sm70PleProjShardTp2F32Kernel<<<640, 128, 0, stream>>>(
            static_cast<const half *>(keyProjWeight.cudaData),
            static_cast<const half *>(valProjWeight.cudaData),
            keyBuf, valBuf, ws, peerPtrs, sent, rows, K);
    } else {
        Qwen4Sm70PleBcastEmbedKernel<false><<<32, 256, 0, stream>>>(pleEmbedPtr, ws, peerPtrs, sent, rows, K);
        Qwen4Sm70PleProjShardKernel<<<320, 128, 0, stream>>>(
            static_cast<const half *>(keyProjWeight.cudaData),
            static_cast<const half *>(valProjWeight.cudaData),
            keyBuf, valBuf, ws, peerPtrs, sent, rows, K);
    }
    if (peer.rank == 0) {
        DispatchSm70Reduction([&](auto policy) {
            Qwen4Sm70PleTailFusedPeerKernel<decltype(policy)::value><<<64, 256, 0, stream>>>(
                keyBuf,
                static_cast<float *>(hyperInput.cudaData),
                valBuf,
                static_cast<const float *>(normKey->cudaData),
                static_cast<const float *>(normQuery->cudaData),
                static_cast<const float *>(normConv->cudaData),
                static_cast<const float *>(convWeight->cudaData),
                static_cast<const float *>(historyIn->cudaData),
                static_cast<float *>(historyOut->cudaData),
                normalizedCapture ? static_cast<float *>(normalizedCapture->cudaData) : nullptr,
                ws, peerPtrs, sent, rows, eps);
        });
    } else {
        Qwen4Sm70PlePeerRecvResidualKernel<<<32, 256, 0, stream>>>(
            static_cast<float *>(hyperInput.cudaData), peerPtrs, sent.self, rows);
    }
    return cudaGetLastError() == cudaSuccess;
}


// ============================================================================
// Direct NVLink P2P TP4 Draft LM Head Transport (CUDA-Graph-safe)
// ============================================================================
namespace {

constexpr int kSm70DraftSlots = 8;
constexpr int kSm70DraftMaxPeers = 3; // worldSize up to 4

struct alignas(128) Sm70DraftFlag {
    uint32_t value;
    uint32_t pad[31];
};

struct alignas(256) Sm70DraftPeerBuf {
    Sm70DraftFlag ready[kSm70DraftSlots];
    // Followed by kSm70DraftSlots * hiddenSlotBytes bytes of hidden payload
};

struct alignas(256) Sm70DraftRootBuf {
    Sm70DraftFlag peerDone[kSm70DraftMaxPeers][kSm70DraftSlots];
    Sm70DraftFlag rootConsumed[kSm70DraftMaxPeers][kSm70DraftSlots];
    // Followed by kSm70DraftMaxPeers * kSm70DraftSlots * topkSlotBytes bytes of topk payload
};

struct Sm70Tp4DraftHeadState {
    std::mutex mu;
    bool available = false;
    int worldSize = 0;
    int devices[4] = {-1, -1, -1, -1};
    size_t hiddenSlotBytes = 0;
    size_t topkSlotBytes = 0;
    Sm70DraftRootBuf *rootBuf = nullptr;
    Sm70DraftPeerBuf *peerBuf[kSm70DraftMaxPeers] = {nullptr, nullptr, nullptr};
    uint32_t *rootSendSeq = nullptr;
    uint32_t *rootRecvSeq = nullptr;
    uint32_t *peerLoadSeq[kSm70DraftMaxPeers] = {nullptr, nullptr, nullptr};
    uint32_t *peerPubSeq[kSm70DraftMaxPeers] = {nullptr, nullptr, nullptr};
};

Sm70Tp4DraftHeadState &GetSm70Tp4DraftHeadState() {
    static Sm70Tp4DraftHeadState s;
    return s;
}

__device__ __forceinline__ uint32_t Sm70LoadAcqSysU32(const uint32_t *ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void Sm70StoreRelSysU32(uint32_t *ptr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void Sm70StoreWtU4(uint4 *ptr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 Sm70LoadCvU4(const uint4 *ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void Sm70StoreWtU32(uint32_t *ptr, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t Sm70LoadCvU32(const uint32_t *ptr) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__global__ __launch_bounds__(512)
void Sm70Tp4DraftHeadSendKernel(
        const uint4 * __restrict__ src, int vecCount,
        Sm70DraftRootBuf * __restrict__ rootBuf,
        Sm70DraftPeerBuf *peer0, Sm70DraftPeerBuf *peer1, Sm70DraftPeerBuf *peer2,
        int numPeers, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        if (seq > uint32_t(kSm70DraftSlots)) {
            const uint32_t need = seq - uint32_t(kSm70DraftSlots);
            const int slot = int(seq & (kSm70DraftSlots - 1));
            for (int p = 0; p < numPeers; ++p) {
                while (int32_t(Sm70LoadAcqSysU32(&rootBuf->peerDone[p][slot].value) - need) < 0) {}
            }
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = int(seq & (kSm70DraftSlots - 1));
    uint4 *d0 = reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(peer0 + 1) + size_t(slot) * slotBytes);
    uint4 *d1 = (numPeers > 1) ? reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(peer1 + 1) + size_t(slot) * slotBytes) : nullptr;
    uint4 *d2 = (numPeers > 2) ? reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(peer2 + 1) + size_t(slot) * slotBytes) : nullptr;
    for (int i = t; i < vecCount; i += 512) {
        const uint4 v = src[i];
        Sm70StoreWtU4(d0 + i, v);
        if (d1) Sm70StoreWtU4(d1 + i, v);
        if (d2) Sm70StoreWtU4(d2 + i, v);
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        Sm70StoreRelSysU32(&peer0->ready[slot].value, seq);
        if (numPeers > 1) Sm70StoreRelSysU32(&peer1->ready[slot].value, seq);
        if (numPeers > 2) Sm70StoreRelSysU32(&peer2->ready[slot].value, seq);
    }
}

__global__ __launch_bounds__(512)
void Sm70Tp4DraftHeadPeerWaitLoadKernel(
        uint4 * __restrict__ dst, int vecCount,
        Sm70DraftPeerBuf * __restrict__ myBuf,
        size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        const int slot = int(seq & (kSm70DraftSlots - 1));
        while (int32_t(Sm70LoadAcqSysU32(&myBuf->ready[slot].value) - seq) < 0) {}
    }
    __syncthreads();
    const int slot = int(sSeq & (kSm70DraftSlots - 1));
    const uint4 *src = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(myBuf + 1) + size_t(slot) * slotBytes);
    for (int i = t; i < vecCount; i += 512) {
        dst[i] = Sm70LoadCvU4(src + i);
    }
}

__global__ __launch_bounds__(256)
void Sm70Tp4DraftHeadPeerPublishKernel(
        const uint32_t * __restrict__ src, int u32Count,
        Sm70DraftRootBuf * __restrict__ rootBuf,
        int peerIdx, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        if (seq > uint32_t(kSm70DraftSlots)) {
            const uint32_t need = seq - uint32_t(kSm70DraftSlots);
            const int slot = int(seq & (kSm70DraftSlots - 1));
            while (int32_t(Sm70LoadAcqSysU32(&rootBuf->rootConsumed[peerIdx][slot].value) - need) < 0) {}
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = int(seq & (kSm70DraftSlots - 1));
    uint8_t *base = reinterpret_cast<uint8_t *>(rootBuf + 1) +
                    size_t(peerIdx * kSm70DraftSlots + slot) * slotBytes;
    if ((u32Count & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
        uint4 *d4 = reinterpret_cast<uint4 *>(base);
        const int vCount = u32Count >> 2;
        for (int i = t; i < vCount; i += 256) Sm70StoreWtU4(d4 + i, s4[i]);
    } else {
        uint32_t *d1 = reinterpret_cast<uint32_t *>(base);
        for (int i = t; i < u32Count; i += 256) Sm70StoreWtU32(d1 + i, src[i]);
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        Sm70StoreRelSysU32(&rootBuf->peerDone[peerIdx][slot].value, seq);
    }
}

__global__ __launch_bounds__(256)
void Sm70Tp4DraftHeadRecvKernel(
        uint32_t * __restrict__ dstBase, int perPeerU32,
        Sm70DraftRootBuf * __restrict__ rootBuf,
        int numPeers, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        const int slot = int(seq & (kSm70DraftSlots - 1));
        for (int p = 0; p < numPeers; ++p) {
            while (int32_t(Sm70LoadAcqSysU32(&rootBuf->peerDone[p][slot].value) - seq) < 0) {}
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = int(seq & (kSm70DraftSlots - 1));
    for (int p = 0; p < numPeers; ++p) {
        const uint8_t *srcBytes = reinterpret_cast<const uint8_t *>(rootBuf + 1) +
                                  size_t(p * kSm70DraftSlots + slot) * slotBytes;
        uint32_t *dstP = dstBase + size_t(p) * perPeerU32;
        if ((perPeerU32 & 3) == 0 && (reinterpret_cast<uintptr_t>(dstP) & 15) == 0) {
            const uint4 *s4 = reinterpret_cast<const uint4 *>(srcBytes);
            uint4 *d4 = reinterpret_cast<uint4 *>(dstP);
            const int vCount = perPeerU32 >> 2;
            for (int i = t; i < vCount; i += 256) d4[i] = Sm70LoadCvU4(s4 + i);
        } else {
            const uint32_t *s1 = reinterpret_cast<const uint32_t *>(srcBytes);
            for (int i = t; i < perPeerU32; i += 256) dstP[i] = Sm70LoadCvU32(s1 + i);
        }
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        for (int p = 0; p < numPeers; ++p) {
            Sm70StoreRelSysU32(&rootBuf->rootConsumed[p][slot].value, seq);
        }
    }
}

} // namespace

static bool EnableSm70DraftPeers(const std::vector<int> &devices) {
    auto enable = [](int from, int to) {
        int accessible = 0;
        if (from == to || cudaDeviceCanAccessPeer(&accessible, from, to) != cudaSuccess || !accessible ||
            cudaSetDevice(from) != cudaSuccess) return false;
        const auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        return status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t r = 1; r < devices.size(); ++r) {
        if (!enable(devices[0], devices[r]) || !enable(devices[r], devices[0])) return false;
    }
    return true;
}

template<class T>
static void FreeSm70DraftBuffer(T *&buffer) {
    if (buffer) cudaFree(buffer);
    buffer = nullptr;
}

bool TryInitPeerDraftHead(const std::vector<int> &devices, size_t maxRows, int hiddenSize, int topK) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    const int world = int(devices.size());
    if (world < 2 || world > 4 || maxRows == 0 || hiddenSize <= 0 || topK <= 0 || (hiddenSize & 7) != 0) {
        return false;
    }
    // An independent checkpoint draft head uses the regular TP2 transport
    // even when the target uses the SM7x peer kernels. Prepare both before capture.
    if (world == 2 && FastllmCudaRuntimeArch() == 75 &&
        !FastllmInitTP2DraftHead(devices[0], devices[1], maxRows, hiddenSize, topK))
        return false;
    const size_t rawHidden = maxRows * size_t(hiddenSize) * sizeof(half);
    const size_t rawTopk = maxRows * size_t(topK) * 2 * sizeof(int32_t);
    const size_t hiddenSlot = (rawHidden + 255) & ~size_t(255);
    const size_t topkSlot = (rawTopk + 255) & ~size_t(255);

    auto &st = GetSm70Tp4DraftHeadState();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.available) {
        if (st.worldSize != world ||
            hiddenSlot > st.hiddenSlotBytes || topkSlot > st.topkSlotBytes) {
            return false;
        }
        for (int r = 0; r < world; ++r) {
            if (st.devices[r] != devices[r]) return false;
        }
        return true;
    }

    int oldDev = 0;
    cudaGetDevice(&oldDev);
    const int numPeers = world - 1;
    bool ok = EnableSm70DraftPeers(devices);

    if (ok) {
        cudaSetDevice(devices[0]);
        const size_t rootBytes = sizeof(Sm70DraftRootBuf) + size_t(numPeers) * kSm70DraftSlots * topkSlot;
        ok = (cudaMalloc(&st.rootBuf, rootBytes) == cudaSuccess &&
              cudaMemset(st.rootBuf, 0, sizeof(Sm70DraftRootBuf)) == cudaSuccess &&
              cudaMalloc(&st.rootSendSeq, sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&st.rootRecvSeq, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(st.rootSendSeq, 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(st.rootRecvSeq, 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
    }
    for (int p = 0; p < numPeers && ok; ++p) {
        cudaSetDevice(devices[p + 1]);
        const size_t peerBytes = sizeof(Sm70DraftPeerBuf) + size_t(kSm70DraftSlots) * hiddenSlot;
        ok = (cudaMalloc(&st.peerBuf[p], peerBytes) == cudaSuccess &&
              cudaMemset(st.peerBuf[p], 0, sizeof(Sm70DraftPeerBuf)) == cudaSuccess &&
              cudaMalloc(&st.peerLoadSeq[p], sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&st.peerPubSeq[p], sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(st.peerLoadSeq[p], 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(st.peerPubSeq[p], 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok) {
        cudaSetDevice(devices[0]);
        FreeSm70DraftBuffer(st.rootBuf);
        FreeSm70DraftBuffer(st.rootSendSeq);
        FreeSm70DraftBuffer(st.rootRecvSeq);
        for (int p = 0; p < numPeers; ++p) {
            if (cudaSetDevice(devices[p + 1]) != cudaSuccess) continue;
            FreeSm70DraftBuffer(st.peerBuf[p]);
            FreeSm70DraftBuffer(st.peerLoadSeq[p]);
            FreeSm70DraftBuffer(st.peerPubSeq[p]);
        }
        cudaSetDevice(oldDev);
        cudaGetLastError();
        return false;
    }
    cudaSetDevice(oldDev);
    st.worldSize = world;
    for (int r = 0; r < world; ++r) st.devices[r] = devices[r];
    st.hiddenSlotBytes = hiddenSlot;
    st.topkSlotBytes = topkSlot;
    st.available = true;
    return true;
}

bool FastllmSm70Tp4DraftHeadSend(const void *hiddenData, size_t bytes) {
    auto &st = GetSm70Tp4DraftHeadState();
    if (!st.available || !hiddenData || bytes == 0 || bytes > st.hiddenSlotBytes ||
        (bytes & 15) != 0 || (reinterpret_cast<uintptr_t>(hiddenData) & 15) != 0) {
        return false;
    }
    Sm70Tp4DraftHeadSendKernel<<<1, 512, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(hiddenData), int(bytes >> 4),
        st.rootBuf, st.peerBuf[0], st.peerBuf[1], st.peerBuf[2],
        st.worldSize - 1, st.hiddenSlotBytes, st.rootSendSeq);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftHeadPeerWaitLoad(int rank, void *hiddenDst, size_t bytes) {
    auto &st = GetSm70Tp4DraftHeadState();
    const int p = rank - 1;
    if (!st.available || p < 0 || p >= st.worldSize - 1 || !hiddenDst || bytes == 0 ||
        bytes > st.hiddenSlotBytes || (bytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(hiddenDst) & 15) != 0) {
        return false;
    }
    Sm70Tp4DraftHeadPeerWaitLoadKernel<<<1, 512, 0, cudaStreamPerThread>>>(
        static_cast<uint4 *>(hiddenDst), int(bytes >> 4),
        st.peerBuf[p], st.hiddenSlotBytes, st.peerLoadSeq[p]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftHeadPeerPublish(int rank, const void *packedSrc, size_t bytes) {
    auto &st = GetSm70Tp4DraftHeadState();
    const int p = rank - 1;
    if (!st.available || p < 0 || p >= st.worldSize - 1 || !packedSrc || bytes == 0 ||
        bytes > st.topkSlotBytes || (bytes & 3) != 0) {
        return false;
    }
    Sm70Tp4DraftHeadPeerPublishKernel<<<1, 256, 0, cudaStreamPerThread>>>(
        static_cast<const uint32_t *>(packedSrc), int(bytes >> 2),
        st.rootBuf, p, st.topkSlotBytes, st.peerPubSeq[p]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftHeadRecv(void *packedPeerDst, size_t perPeerBytes) {
    auto &st = GetSm70Tp4DraftHeadState();
    if (!st.available || !packedPeerDst || perPeerBytes == 0 ||
        perPeerBytes > st.topkSlotBytes || (perPeerBytes & 3) != 0) {
        return false;
    }
    Sm70Tp4DraftHeadRecvKernel<<<1, 256, 0, cudaStreamPerThread>>>(
        static_cast<uint32_t *>(packedPeerDst), int(perPeerBytes >> 2),
        st.rootBuf, st.worldSize - 1, st.topkSlotBytes, st.rootRecvSeq);
    return cudaPeekAtLastError() == cudaSuccess;
}

// ============================================================================
// Single-Kernel Exact SM70 FP16 DFlash TopK
// ============================================================================
namespace {

struct alignas(16) Sm70DFlashTopKRowScratch {
    uint64_t cand[8 * 32];
    int done;
    int pad[3];
};

__device__ __forceinline__ uint32_t Sm70HalfOrderKey(uint16_t h) {
    if ((h & 0x7fffu) > 0x7c00u) return 0u;
    return (h & 0x8000u) ? (uint32_t(~h) & 0xffffu) : (uint32_t(h) | 0x8000u);
}

__device__ __forceinline__ uint64_t LoadGlobalCgU64(const uint64_t *p) {
    uint64_t v = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#endif
    return v;
}

__global__ __launch_bounds__(256, 4)
void Qwen4Sm70DFlashTopK1Kernel(
        const half * __restrict__ logits,
        int * __restrict__ outIds,
        float * __restrict__ outScores,
        Sm70DFlashTopKRowScratch * __restrict__ scratch,
        int N, int topK, int offset) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kChunks = 8;
    const int row = blockIdx.x / kChunks;
    const int chunk = blockIdx.x % kChunks;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vecN = N >> 3;
    const int vPerChunk = (vecN + kChunks - 1) / kChunks;
    const int vStart = chunk * vPerChunk;
    const int vEnd = min(vecN, vStart + vPerChunk);
    const uint4 *rowV = reinterpret_cast<const uint4 *>(logits + size_t(row) * N);

    __shared__ int sHist[256];
    __shared__ int sWS[8];
    __shared__ int sCutBin;
    __shared__ int sCount;
    __shared__ uint64_t sCand[256];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    // Shard the hot high-byte histogram across warps.
    __shared__ int hot[8][256];
#pragma unroll
    for (int w=0;w<8;++w) hot[w][tid]=0;
#else
    sHist[tid] = 0;
#endif
    if (tid == 0) { sCount = 0; sCutBin = 0; }
    __syncthreads();

    for (int v = vStart + tid; v < vEnd; v += 256) {
        const uint4 raw = __ldg(rowV + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
            atomicAdd(&hot[warp][Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu)) >> 8], 1);
            atomicAdd(&hot[warp][Sm70HalfOrderKey(uint16_t(ws[i] >> 16)) >> 8], 1);
#else
            atomicAdd(&sHist[Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu)) >> 8], 1);
            atomicAdd(&sHist[Sm70HalfOrderKey(uint16_t(ws[i] >> 16)) >> 8], 1);
#endif
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    __syncthreads();
    int binCount=0;
#pragma unroll
    for (int w=0;w<8;++w) binCount+=hot[w][tid];
    sHist[tid]=binCount;
    __syncthreads();
#else
    __syncthreads();
#endif

    auto findCutoff = [&](int need) -> int {
        const int revBin = 255 - tid;
        int c = sHist[revBin], sc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, sc, d); if (lane >= d) sc += v; }
        if (lane == 31) sWS[warp] = sc;
        __syncthreads();
        if (warp == 0 && lane < 8) {
            int w = sWS[lane];
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) { int v = __shfl_up_sync(0xffu, w, d); if (lane >= d) w += v; }
            sWS[lane] = w;
        }
        __syncthreads();
        const int sIncl = (warp > 0 ? sWS[warp - 1] : 0) + sc;
        const int sExcl = sIncl - c;
        if (tid == 0) sCutBin = 0;
        __syncthreads();
        if (sExcl < need && sIncl >= need) sCutBin = revBin;
        __syncthreads();
        return sCutBin;
    };

    const int cutHi = findCutoff(topK);
    const int cutHiCount = sHist[cutHi];

    for (int v = vStart + tid; v < vEnd; v += 256) {
        const uint4 raw = __ldg(rowV + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        const int baseId = v * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t k0 = Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu));
            if (int(k0 >> 8) > cutHi) {
                int p = atomicAdd(&sCount, 1);
                if (p < 256) sCand[p] = (uint64_t(k0) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2));
            }
            const uint32_t k1 = Sm70HalfOrderKey(uint16_t(ws[i] >> 16));
            if (int(k1 >> 8) > cutHi) {
                int p = atomicAdd(&sCount, 1);
                if (p < 256) sCand[p] = (uint64_t(k1) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2 + 1));
            }
        }
    }
    __syncthreads();

    const int gtCnt = sCount;
    if (gtCnt < topK) {
        if (gtCnt + cutHiCount <= 256) {
            for (int v = vStart + tid; v < vEnd; v += 256) {
                const uint4 raw = __ldg(rowV + v);
                const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
                const int baseId = v * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t k0 = Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu));
                    if (int(k0 >> 8) == cutHi) {
                        int p = atomicAdd(&sCount, 1);
                        if (p < 256) sCand[p] = (uint64_t(k0) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2));
                    }
                    const uint32_t k1 = Sm70HalfOrderKey(uint16_t(ws[i] >> 16));
                    if (int(k1 >> 8) == cutHi) {
                        int p = atomicAdd(&sCount, 1);
                        if (p < 256) sCand[p] = (uint64_t(k1) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2 + 1));
                    }
                }
            }
            __syncthreads();
        } else {
            // Exact 2nd-level lower-8-bit histogram for degenerate/flat logit distributions!
            sHist[tid] = 0;
            __syncthreads();
            for (int v = vStart + tid; v < vEnd; v += 256) {
                const uint4 raw = __ldg(rowV + v);
                const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t k0 = Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu));
                    if (int(k0 >> 8) == cutHi) atomicAdd(&sHist[k0 & 0xffu], 1);
                    const uint32_t k1 = Sm70HalfOrderKey(uint16_t(ws[i] >> 16));
                    if (int(k1 >> 8) == cutHi) atomicAdd(&sHist[k1 & 0xffu], 1);
                }
            }
            __syncthreads();
            const int cutLo = findCutoff(topK - gtCnt);
            const uint32_t cutExact = (uint32_t(cutHi) << 8) | uint32_t(cutLo);
            for (int v = vStart + tid; v < vEnd; v += 256) {
                const uint4 raw = __ldg(rowV + v);
                const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
                const int baseId = v * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t k0 = Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu));
                    if (int(k0 >> 8) == cutHi && int(k0 & 0xffu) > cutLo) {
                        int p = atomicAdd(&sCount, 1);
                        if (p < 256) sCand[p] = (uint64_t(k0) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2));
                    }
                    const uint32_t k1 = Sm70HalfOrderKey(uint16_t(ws[i] >> 16));
                    if (int(k1 >> 8) == cutHi && int(k1 & 0xffu) > cutLo) {
                        int p = atomicAdd(&sCount, 1);
                        if (p < 256) sCand[p] = (uint64_t(k1) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2 + 1));
                    }
                }
            }
            __syncthreads();
            // Deterministic ascending scan for exact-value ties so smallest indices always win!
            for (int vBase = vStart; vBase < vEnd && sCount < topK; vBase += 256) {
                const int v = vBase + tid;
                if (v < vEnd) {
                    const uint4 raw = __ldg(rowV + v);
                    const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
                    const int baseId = v * 8;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t k0 = Sm70HalfOrderKey(uint16_t(ws[i] & 0xffffu));
                        if (k0 == cutExact) {
                            int p = atomicAdd(&sCount, 1);
                            if (p < 256) sCand[p] = (uint64_t(k0) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2));
                        }
                        const uint32_t k1 = Sm70HalfOrderKey(uint16_t(ws[i] >> 16));
                        if (k1 == cutExact) {
                            int p = atomicAdd(&sCount, 1);
                            if (p < 256) sCand[p] = (uint64_t(k1) << 32) | uint64_t(0x7fffffffu - uint32_t(baseId + i * 2 + 1));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    const int cnt = min(sCount, 256);
    if (tid >= cnt) sCand[tid] = 0ull;
    __syncthreads();

    if (warp == 0) {
        uint64_t m0 = sCand[lane], m1 = sCand[32 + lane], m2 = sCand[64 + lane], m3 = sCand[96 + lane];
        uint64_t m4 = sCand[128 + lane], m5 = sCand[160 + lane], m6 = sCand[192 + lane], m7 = sCand[224 + lane];
        uint64_t *dst = scratch[row].cand + chunk * topK;
        for (int step = 0; step < topK; ++step) {
            uint64_t b0 = m0 > m1 ? m0 : m1, b1 = m2 > m3 ? m2 : m3;
            uint64_t b2 = m4 > m5 ? m4 : m5, b3 = m6 > m7 ? m6 : m7;
            uint64_t b01 = b0 > b1 ? b0 : b1, b23 = b2 > b3 ? b2 : b3;
            uint64_t best = b01 > b23 ? b01 : b23;
            uint64_t wBest = best;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                uint64_t o = __shfl_xor_sync(0xffffffffu, wBest, d);
                if (o > wBest) wBest = o;
            }
            if (m0 == wBest) m0 = 0ull;
            else if (m1 == wBest) m1 = 0ull;
            else if (m2 == wBest) m2 = 0ull;
            else if (m3 == wBest) m3 = 0ull;
            else if (m4 == wBest) m4 = 0ull;
            else if (m5 == wBest) m5 = 0ull;
            else if (m6 == wBest) m6 = 0ull;
            else if (m7 == wBest) m7 = 0ull;
            if (lane == 0) dst[step] = wBest;
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int arr = atomicAdd(&scratch[row].done, 1) + 1;
        sIsLast = (arr == kChunks) ? 1 : 0;
        if (sIsLast) scratch[row].done = 0;
    }
    __syncthreads();
    if (!sIsLast) return;

    if (warp == 0) {
        const int total = kChunks * topK;
        const uint64_t *src = scratch[row].cand;
        uint64_t m0 = (lane < total) ? LoadGlobalCgU64(src + lane) : 0ull;
        uint64_t m1 = (32 + lane < total) ? LoadGlobalCgU64(src + 32 + lane) : 0ull;
        uint64_t m2 = (64 + lane < total) ? LoadGlobalCgU64(src + 64 + lane) : 0ull;
        uint64_t m3 = (96 + lane < total) ? LoadGlobalCgU64(src + 96 + lane) : 0ull;
        uint64_t m4 = (128 + lane < total) ? LoadGlobalCgU64(src + 128 + lane) : 0ull;
        uint64_t m5 = (160 + lane < total) ? LoadGlobalCgU64(src + 160 + lane) : 0ull;
        uint64_t m6 = (192 + lane < total) ? LoadGlobalCgU64(src + 192 + lane) : 0ull;
        uint64_t m7 = (224 + lane < total) ? LoadGlobalCgU64(src + 224 + lane) : 0ull;
        for (int step = 0; step < topK; ++step) {
            uint64_t b0 = m0 > m1 ? m0 : m1, b1 = m2 > m3 ? m2 : m3;
            uint64_t b2 = m4 > m5 ? m4 : m5, b3 = m6 > m7 ? m6 : m7;
            uint64_t b01 = b0 > b1 ? b0 : b1, b23 = b2 > b3 ? b2 : b3;
            uint64_t best = b01 > b23 ? b01 : b23;
            uint64_t wBest = best;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                uint64_t o = __shfl_xor_sync(0xffffffffu, wBest, d);
                if (o > wBest) wBest = o;
            }
            if (m0 == wBest) m0 = 0ull;
            else if (m1 == wBest) m1 = 0ull;
            else if (m2 == wBest) m2 = 0ull;
            else if (m3 == wBest) m3 = 0ull;
            else if (m4 == wBest) m4 = 0ull;
            else if (m5 == wBest) m5 = 0ull;
            else if (m6 == wBest) m6 = 0ull;
            else if (m7 == wBest) m7 = 0ull;
            if (lane == 0) {
                const int id = int(0x7fffffffu - uint32_t(wBest));
                outIds[row * topK + step] = id + offset;
                outScores[row * topK + step] = __half2float(logits[size_t(row) * N + id]);
            }
        }
    }
#endif
}

__device__ __forceinline__ uint32_t LoadGlobalCgU32(const uint32_t *p) {
    uint32_t v = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ uint32_t Sm70WarpBitonicSort32Desc(uint32_t v, int lane) {
    auto step = [&](int d, bool dir) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, d);
        const bool keepMax = ((lane & d) == 0) ? dir : !dir;
        v = keepMax ? (v > o ? v : o) : (v < o ? v : o);
    };
    step(1, (lane & 2) == 0);
    step(2, (lane & 4) == 0); step(1, (lane & 4) == 0);
    step(4, (lane & 8) == 0); step(2, (lane & 8) == 0); step(1, (lane & 8) == 0);
    step(8, (lane & 16) == 0); step(4, (lane & 16) == 0); step(2, (lane & 16) == 0); step(1, (lane & 16) == 0);
    step(16, true); step(8, true); step(4, true); step(2, true); step(1, true);
    return v;
}

// Fast zero-spill 1-pass exact threshold-knockout 32-bit packed key TopK for N <= 65536 and topK <= 16.
// 100% bit-exact ties & ordering (with exact CTA-wide fallback on degenerate >128-survivor chunks).
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70DFlashTopK32Kernel(
        const half * __restrict__ logits,
        int * __restrict__ outIds,
        float * __restrict__ outScores,
        Sm70DFlashTopKRowScratch * __restrict__ scratch,
        int N, int topK, int offset) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kChunks = 16;
    const int row = blockIdx.x / kChunks;
    const int chunk = blockIdx.x % kChunks;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vecN = N >> 3;
    const int vPerChunk = (vecN + kChunks - 1) / kChunks;
    const int vStart = chunk * vPerChunk;
    const int vEnd = min(vecN, vStart + vPerChunk);
    const uint4 *rowV = reinterpret_cast<const uint4 *>(logits + size_t(row) * N);

    const int v0 = vStart + tid;
    const int v1 = vStart + 256 + tid;
    const bool ok0 = (v0 < vEnd);
    const bool ok1 = (v1 < vEnd);
    const uint4 r0 = ok0 ? LoadGlobalCsU4(rowV + v0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 r1 = ok1 ? LoadGlobalCsU4(rowV + v1) : make_uint4(0u, 0u, 0u, 0u);
    auto maxOfRaw = [](uint4 raw, int b, bool valid) -> uint32_t {
        if (!valid) return 0u;
        uint32_t m = (Sm70HalfOrderKey(uint16_t(raw.x & 0xffffu)) << 16) | uint32_t(65535 - (b + 0));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.x >> 16))     << 16) | uint32_t(65535 - (b + 1)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.y & 0xffffu)) << 16) | uint32_t(65535 - (b + 2)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.y >> 16))     << 16) | uint32_t(65535 - (b + 3)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.z & 0xffffu)) << 16) | uint32_t(65535 - (b + 4)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.z >> 16))     << 16) | uint32_t(65535 - (b + 5)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.w & 0xffffu)) << 16) | uint32_t(65535 - (b + 6)));
        m = max(m, (Sm70HalfOrderKey(uint16_t(raw.w >> 16))     << 16) | uint32_t(65535 - (b + 7)));
        return m;
    };
    const uint32_t myMax = max(maxOfRaw(r0, v0 * 8, ok0), maxOfRaw(r1, v1 * 8, ok1));

    // Tight mathematically exact lower-bound threshold: topK-th largest of 256 per-thread maxima.
    const uint32_t sm = Sm70WarpBitonicSort32Desc(myMax, lane);
    __shared__ uint32_t sTop32[32];
    __shared__ uint32_t sSurv[128];
    __shared__ uint32_t sThresh;
    __shared__ int sCount;
    if (lane < 4) sTop32[warp * 4 + lane] = sm;
    if (tid == 0) sCount = 0;
    __syncthreads();
    if (warp == 0) {
        const uint32_t t = Sm70WarpBitonicSort32Desc(sTop32[lane], lane);
        if (lane == topK - 1) sThresh = t;
    }
    __syncthreads();
    const uint32_t thresh = sThresh;

    auto emitRaw = [&](uint4 raw, int b, bool valid) {
        if (!valid) return;
        const uint32_t ks[8] = {
            (Sm70HalfOrderKey(uint16_t(raw.x & 0xffffu)) << 16) | uint32_t(65535 - (b + 0)),
            (Sm70HalfOrderKey(uint16_t(raw.x >> 16))     << 16) | uint32_t(65535 - (b + 1)),
            (Sm70HalfOrderKey(uint16_t(raw.y & 0xffffu)) << 16) | uint32_t(65535 - (b + 2)),
            (Sm70HalfOrderKey(uint16_t(raw.y >> 16))     << 16) | uint32_t(65535 - (b + 3)),
            (Sm70HalfOrderKey(uint16_t(raw.z & 0xffffu)) << 16) | uint32_t(65535 - (b + 4)),
            (Sm70HalfOrderKey(uint16_t(raw.z >> 16))     << 16) | uint32_t(65535 - (b + 5)),
            (Sm70HalfOrderKey(uint16_t(raw.w & 0xffffu)) << 16) | uint32_t(65535 - (b + 6)),
            (Sm70HalfOrderKey(uint16_t(raw.w >> 16))     << 16) | uint32_t(65535 - (b + 7))
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (ks[i] >= thresh) {
                const int slot = atomicAdd(&sCount, 1);
                if (slot < 128) sSurv[slot] = ks[i];
            }
        }
    };
    if (myMax >= thresh && thresh != 0u) {
        emitRaw(r0, v0 * 8, ok0);
        emitRaw(r1, v1 * 8, ok1);
    }
    __syncthreads();

    uint32_t *candU32 = reinterpret_cast<uint32_t *>(scratch[row].cand);
    const int cnt = sCount;
    if (cnt <= 32 && thresh != 0u) {
        if (warp == 0) {
            const uint32_t sv = Sm70WarpBitonicSort32Desc((lane < cnt) ? sSurv[lane] : 0u, lane);
            if (lane < topK) candU32[chunk * topK + lane] = sv;
        }
    } else if (cnt <= 128 && thresh != 0u) {
        if (warp < 4) {
            const uint32_t sv = Sm70WarpBitonicSort32Desc((tid < cnt) ? sSurv[tid] : 0u, lane);
            if (lane < topK) sSurv[warp * topK + lane] = sv;
        }
        __syncthreads();
        if (warp == 0) {
            const int mCnt = 4 * topK;
            const uint32_t hi = Sm70WarpBitonicSort32Desc((lane < mCnt) ? sSurv[lane] : 0u, lane);
            const uint32_t lo = Sm70WarpBitonicSort32Desc((lane + 32 < mCnt) ? sSurv[lane + 32] : 0u, lane);
            const uint32_t loS = __shfl_sync(0xffffffffu, lo, (lane - 16) & 31);
            const uint32_t m = Sm70WarpBitonicSort32Desc((lane < 16) ? hi : loS, lane);
            if (lane < topK) candU32[chunk * topK + lane] = m;
        }
    } else {
        // Zero-spill exact fallback for degenerate >128-survivor chunks (recomputes from r0/r1 using 16-bit mask).
        uint32_t usedMask = 0u;
        auto getKey = [&](int idx) -> uint32_t {
            const bool is1 = (idx >= 8);
            if (is1 ? !ok1 : !ok0) return 0u;
            const uint4 raw = is1 ? r1 : r0;
            const int b = (is1 ? v1 : v0) * 8;
            const int j = idx & 7;
            const uint32_t w = (j < 2) ? raw.x : (j < 4 ? raw.y : (j < 6 ? raw.z : raw.w));
            const uint16_t hb = (j & 1) ? uint16_t(w >> 16) : uint16_t(w & 0xffffu);
            return (Sm70HalfOrderKey(hb) << 16) | uint32_t(65535 - (b + j));
        };
        for (int step = 0; step < topK; ++step) {
            uint32_t m = 0u;
            int bestJ = -1;
            for (int i = 0; i < 16; ++i) {
                if ((usedMask & (1u << i)) == 0u) {
                    const uint32_t kv = getKey(i);
                    if (kv > m) { m = kv; bestJ = i; }
                }
            }
            uint32_t wm = m;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) wm = max(wm, __shfl_xor_sync(0xffffffffu, wm, d));
            if (lane == 0) sTop32[warp] = wm;
            __syncthreads();
            uint32_t gm = sTop32[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) gm = max(gm, sTop32[w]);
            if (tid == 0) candU32[chunk * topK + step] = gm;
            if (m == gm && gm != 0u && bestJ >= 0) usedMask |= (1u << bestJ);
            __syncthreads();
        }
    }
    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
        FenceGpuSm70();
        const int arr = atomicAdd(&scratch[row].done, 1) + 1;
        sIsLast = (arr == kChunks) ? 1 : 0;
        if (sIsLast) scratch[row].done = 0;
    }
    __syncthreads();
    if (!sIsLast) return;

    const int total = kChunks * topK;
    const uint32_t fv = Sm70WarpBitonicSort32Desc((tid < total) ? LoadGlobalCgU32(candU32 + tid) : 0u, lane);
    if (lane < topK) sSurv[warp * topK + lane] = fv;
    __syncthreads();
    if (warp < 4) {
        const uint32_t x = Sm70WarpBitonicSort32Desc((tid < 8 * topK) ? sSurv[tid] : 0u, lane);
        if (lane < topK) sSurv[warp * topK + lane] = x;
    }
    __syncthreads();
    if (warp == 0) {
        const int mCnt = 4 * topK;
        const uint32_t hi = Sm70WarpBitonicSort32Desc((lane < mCnt) ? sSurv[lane] : 0u, lane);
        const uint32_t lo = Sm70WarpBitonicSort32Desc((lane + 32 < mCnt) ? sSurv[lane + 32] : 0u, lane);
        const uint32_t loS = __shfl_sync(0xffffffffu, lo, (lane - 16) & 31);
        const uint32_t m = Sm70WarpBitonicSort32Desc((lane < 16) ? hi : loS, lane);
        if (lane < topK) {
            const int id = int(65535u - (m & 0xffffu));
            outIds[row * topK + lane] = id + offset;
            outScores[row * topK + lane] = __half2float(logits[size_t(row) * N + id]);
        }
    }
#endif
}

} // namespace

bool TrySm70DFlashTopK1(const void *logitsHalf, int *outIds, float *outScores,
                        int rows, int channels, int topk, int globalIdOffset,
                        void *scratch, size_t scratchBytes) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (!logitsHalf || !outIds || !outScores) return false;
    if (rows < 1 || rows > INT_MAX / 16 || topk < 1 || topk > 32) return false;
    if (channels < 256 || (channels & 7) != 0 || (reinterpret_cast<uintptr_t>(logitsHalf) & 15) != 0) return false;
    // The peer wait may already be queued. Never grow a tile pool here.
    if (!scratch || reinterpret_cast<uintptr_t>(scratch) % alignof(Sm70DFlashTopKRowScratch) ||
        scratchBytes < sizeof(Sm70DFlashTopKRowScratch) * size_t(rows)) return false;
    auto *ws = static_cast<Sm70DFlashTopKRowScratch *>(scratch);
    if (channels <= 65536 && topk <= 16) {
        Qwen4Sm70DFlashTopK32Kernel<<<16 * rows, 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(logitsHalf), outIds, outScores, ws, channels, topk, globalIdOffset);
    } else {
        Qwen4Sm70DFlashTopK1Kernel<<<8 * rows, 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(logitsHalf), outIds, outScores, ws, channels, topk, globalIdOffset);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {

__device__ __forceinline__ float SelBf16ToFloat(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t SelFloatToBf16Rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

template <bool WeightIsBf16>
__global__ __launch_bounds__(256, 4)
void Qwen4Sm70LinearBf16ToFp32Kernel(
        const uint4 * __restrict__ xBf16,
        const uint4 * __restrict__ wRow4,
        float * __restrict__ outFp32,
        int rows, int N, int kU4) {
#if QWEN4_LOCAL_FUSION_IMAGE
    // Keep the BF16 rounding and the FP32 writeback in the projection.
    const int first = int(blockIdx.x) * 8;
    const int col = blockIdx.y;
    xBf16 += size_t(first) * kU4;
    outFp32 += size_t(first) * N;
    rows = min(8, rows - first);
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc[8] = {};
    const uint4 *wPtr = wRow4 + size_t(col) * kU4;
    for (int ku = tid; ku < kU4; ku += 256) {
        const uint4 wv = LoadGlobalCsU4(wPtr + ku);
        float wf[8];
        if constexpr (WeightIsBf16) {
            wf[0] = SelBf16ToFloat(uint16_t(wv.x));
            wf[1] = SelBf16ToFloat(uint16_t(wv.x >> 16));
            wf[2] = SelBf16ToFloat(uint16_t(wv.y));
            wf[3] = SelBf16ToFloat(uint16_t(wv.y >> 16));
            wf[4] = SelBf16ToFloat(uint16_t(wv.z));
            wf[5] = SelBf16ToFloat(uint16_t(wv.z >> 16));
            wf[6] = SelBf16ToFloat(uint16_t(wv.w));
            wf[7] = SelBf16ToFloat(uint16_t(wv.w >> 16));
        } else {
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 f0 = __half22float2(wh[0]), f1 = __half22float2(wh[1]);
            const float2 f2 = __half22float2(wh[2]), f3 = __half22float2(wh[3]);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f1.x; wf[3] = f1.y;
            wf[4] = f2.x; wf[5] = f2.y; wf[6] = f3.x; wf[7] = f3.y;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
#pragma unroll
        for (int r=0;r<8;r+=2) if (r<rows) {
            const uint4 a = __ldg(xBf16 + size_t(r)*kU4 + ku);
            const uint4 b = r+1<rows ? __ldg(xBf16 + size_t(r+1)*kU4 + ku) : make_uint4(0,0,0,0);
            float2 t = make_float2(acc[r],acc[r+1]);
            const uint16_t *av = reinterpret_cast<const uint16_t *>(&a);
            const uint16_t *bv = reinterpret_cast<const uint16_t *>(&b);
#pragma unroll
            for (int j=0;j<8;++j)
                t = __ffma2_rn(make_float2(SelBf16ToFloat(av[j]),SelBf16ToFloat(bv[j])),make_float2(wf[j],wf[j]),t);
            acc[r]=t.x; acc[r+1]=t.y;
        }
#else
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows) {
                const uint4 xv = __ldg(xBf16 + size_t(r) * kU4 + ku);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.x)),       wf[0], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.x >> 16)), wf[1], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.y)),       wf[2], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.y >> 16)), wf[3], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.z)),       wf[4], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.z >> 16)), wf[5], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.w)),       wf[6], acc[r]);
                acc[r] = fmaf(SelBf16ToFloat(uint16_t(xv.w >> 16)), wf[7], acc[r]);
            }
        }
#endif
    }
    __shared__ float sWarp[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < rows) {
            float v = acc[r];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) sWarp[r][warp] = v;
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float sum = ((sWarp[tid][0] + sWarp[tid][1]) + (sWarp[tid][2] + sWarp[tid][3])) +
                          ((sWarp[tid][4] + sWarp[tid][5]) + (sWarp[tid][6] + sWarp[tid][7]));
        // Preserve exact BF16 Linear -> ToDataType(FLOAT32) rounding boundary!
        outFp32[size_t(tid) * N + col] = SelBf16ToFloat(SelFloatToBf16Rn(sum));
    }
#endif
}

} // namespace

bool TrySm70LinearBf16Fp16ToFp32(const Data &input, const Data &weight, Data &output, int deviceId) {
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (input.dataDevice != CUDA || input.dataType != BFLOAT16 || !input.cudaData ||
        weight.dataDevice != CUDA || !weight.cudaData ||
        (weight.dataType != FLOAT16 && weight.dataType != BFLOAT16) ||
        weight.dims.size() != 2 || input.dims.empty()) return false;
    const int K = input.dims.back();
    const int N = weight.dims[0];
    if (weight.dims[1] != K || K <= 0 || (K & 7) != 0 || N <= 0) return false;
    int rows = 1;
    for (size_t i = 0; i + 1 < input.dims.size(); ++i) rows *= input.dims[i];
    if (rows < 1 || N > 65535 || (rows > 8 && FastllmCudaRuntimeArch() != 120)) return false;
    const dim3 grid((rows + 7) / 8, N);
    if ((reinterpret_cast<uintptr_t>(input.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15) != 0) return false;
    std::vector<int> outDims = input.dims;
    outDims.back() = N;
    if (!PrepareOutput(output, FLOAT32, outDims, deviceId)) return false;
    if (weight.dataType == BFLOAT16) {
        Qwen4Sm70LinearBf16ToFp32Kernel<true><<<grid, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(input.cudaData),
            static_cast<const uint4 *>(weight.cudaData),
            static_cast<float *>(output.cudaData), rows, N, K >> 3);
    } else {
        Qwen4Sm70LinearBf16ToFp32Kernel<false><<<grid, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(input.cudaData),
            static_cast<const uint4 *>(weight.cudaData),
            static_cast<float *>(output.cudaData), rows, N, K >> 3);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

// ============================================================================
// Zero-Event 16B uint4-Sentinel NVLink Sync for 4-GPU Draft Graph
// ============================================================================
namespace {

constexpr int kSm70DraftSyncCtas = 32;
constexpr int kSm70DraftSyncSlots = 8;
constexpr int kSm70DraftSyncFrameU4 = 4096; // 64 KB max payload per sync op

struct Sm70Tp4DraftSyncState {
    std::mutex mu;
    bool available = false;
    int worldSize = 0;
    int devices[4] = {-1, -1, -1, -1};
    uint4 *peerRecv[3] = {nullptr, nullptr, nullptr}; // allocated on devices[1..3], init 0x7f
    uint4 *rootRecv[3] = {nullptr, nullptr, nullptr}; // allocated on devices[0], init 0x7f
    uint32_t *rootBcastEpochs = nullptr;              // [32] on devices[0]
    uint32_t *rootRecvEpochs = nullptr;               // [32] on devices[0]
    uint32_t *peerWaitEpochs[3] = {nullptr, nullptr, nullptr}; // [32] on devices[1..3]
    uint32_t *peerPushEpochs[3] = {nullptr, nullptr, nullptr}; // [32] on devices[1..3]
    int *rootBarrier = nullptr;                                // [2] (counter, sense) on devices[0]
};

Sm70Tp4DraftSyncState &GetSm70Tp4DraftSyncState() {
    static Sm70Tp4DraftSyncState s;
    return s;
}

__device__ __forceinline__ float DraftSyncBf16ToFloat(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t DraftSyncFloatToBf16Rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
// Exact match to FastllmCudaBF162HalfKernel: widen already-rounded BF16 to FP32, then convert via __float2half_rz.
__device__ __forceinline__ uint16_t DraftSyncBf16ToHalfRzBits(uint16_t b) {
    return __half_as_ushort(__float2half_rz(DraftSyncBf16ToFloat(b)));
}
__device__ __forceinline__ uint16_t DraftSyncBf16Sum4(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    uint16_t s = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(a) + DraftSyncBf16ToFloat(b));
    s = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(s) + DraftSyncBf16ToFloat(c));
    s = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(s) + DraftSyncBf16ToFloat(d));
    return s;
}
__device__ __forceinline__ uint32_t DraftSyncBf16PairSum4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint16_t lo = DraftSyncBf16Sum4(uint16_t(a), uint16_t(b), uint16_t(c), uint16_t(d));
    const uint16_t hi = DraftSyncBf16Sum4(uint16_t(a >> 16), uint16_t(b >> 16), uint16_t(c >> 16), uint16_t(d >> 16));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}
__device__ __forceinline__ uint4 DraftSyncBf16U4Sum4(uint4 a, uint4 b, uint4 c, uint4 d) {
    return make_uint4(
        DraftSyncBf16PairSum4(a.x, b.x, c.x, d.x),
        DraftSyncBf16PairSum4(a.y, b.y, c.y, d.y),
        DraftSyncBf16PairSum4(a.z, b.z, c.z, d.z),
        DraftSyncBf16PairSum4(a.w, b.w, c.w, d.w));
}

__device__ __forceinline__ uint16_t DraftSyncBf16Sum2(uint16_t a, uint16_t b) {
    return DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(a) + DraftSyncBf16ToFloat(b));
}
__device__ __forceinline__ uint32_t DraftSyncBf16PairSum2(uint32_t a, uint32_t b) {
    const uint16_t lo = DraftSyncBf16Sum2(uint16_t(a), uint16_t(b));
    const uint16_t hi = DraftSyncBf16Sum2(uint16_t(a >> 16), uint16_t(b >> 16));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}
__device__ __forceinline__ uint4 DraftSyncBf16U4Sum2(uint4 a, uint4 b) {
    return make_uint4(
        DraftSyncBf16PairSum2(a.x, b.x),
        DraftSyncBf16PairSum2(a.y, b.y),
        DraftSyncBf16PairSum2(a.z, b.z),
        DraftSyncBf16PairSum2(a.w, b.w));
}

template <int NumPeers>
__global__ __launch_bounds__(64)
void Sm70DraftBroadcastSentU4Kernel(
        const uint4 * __restrict__ src, int u4Count,
        uint4 * __restrict__ p1, uint4 * __restrict__ p2, uint4 * __restrict__ p3,
        uint32_t * __restrict__ epochs) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int idx = bid * int(blockDim.x) + tid; idx < u4Count; idx += stride) {
        const uint4 v = src[idx];
        StoreGlobalWtU4(p1 + base + idx, v);
        if constexpr (NumPeers == 3) {
            StoreGlobalWtU4(p2 + base + idx, v);
            StoreGlobalWtU4(p3 + base + idx, v);
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void Sm70DraftPeerWaitLoadSentU4Kernel(
        uint4 * __restrict__ dst, int u4Count,
        uint4 * __restrict__ recvBuf, uint32_t * __restrict__ epochs) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    // Single-thread probe with clock64() backoff avoids L2/DRAM spin contention while waiting
    // so concurrent CommitLinearUpdates/BatchCopy on peer ranks proceed without interference.
    if (tid == 0) {
        const int probeIdx = bid * 256;
        if (probeIdx < u4Count) {
            uint4 *p0 = recvBuf + base + probeIdx;
            while (IsHyperMixSentU4(LoadGlobalCvU4(p0))) {
                const long long t0 = clock64();
                while (clock64() - t0 < 256LL) {}
            }
        }
    }
    __syncthreads();
    const int stride = int(gridDim.x) * 256;
    for (int idx = bid * 256 + tid; idx < u4Count; idx += stride) {
        uint4 *p = recvBuf + base + idx;
        uint4 v;
        while (IsHyperMixSentU4(v = LoadGlobalCvU4(p))) {
            const long long t0 = clock64();
            while (clock64() - t0 < 64LL) {}
        }
        StoreGlobalCgU4(p, kSent);
        dst[idx] = v;
    }
#endif
}

__global__ __launch_bounds__(64)
void Sm70DraftPeerPushSentU4Kernel(
        const uint4 * __restrict__ src, int u4Count,
        uint4 * __restrict__ rootRecv, uint32_t * __restrict__ epochs) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int idx = bid * int(blockDim.x) + tid; idx < u4Count; idx += stride) {
        StoreGlobalWtU4(rootRecv + base + idx, src[idx]);
    }
#endif
}

template <int NumPeers>
__global__ __launch_bounds__(256)
void Sm70DraftRootWaitSumBf16SentU4Kernel(
        const uint4 * __restrict__ local0,
        uint4 * __restrict__ r1,
        uint4 * __restrict__ r2,
        uint4 * __restrict__ r3,
        uint4 * __restrict__ out, int u4Count,
        uint32_t * __restrict__ epochs) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    const int stride = int(gridDim.x) * 256;
    for (int idx = bid * 256 + tid; idx < u4Count; idx += stride) {
        const uint4 a = local0[idx];
        uint4 *p1 = r1 + base + idx;
        if constexpr (NumPeers == 1) {
            uint4 v1;
            do { v1 = LoadGlobalCvU4(p1); } while (IsHyperMixSentU4(v1));
            StoreGlobalCgU4(p1, kSent);
            out[idx] = DraftSyncBf16U4Sum2(a, v1);
        } else {
            uint4 *p2 = r2 + base + idx;
            uint4 *p3 = r3 + base + idx;
            uint4 v1, v2, v3;
            do {
                v1 = LoadGlobalCvU4(p1);
                v2 = LoadGlobalCvU4(p2);
                v3 = LoadGlobalCvU4(p3);
            } while (IsHyperMixSentU4(v1) || IsHyperMixSentU4(v2) || IsHyperMixSentU4(v3));
            StoreGlobalCgU4(p1, kSent);
            StoreGlobalCgU4(p2, kSent);
            StoreGlobalCgU4(p3, kSent);
            out[idx] = DraftSyncBf16U4Sum4(a, v1, v2, v3);
        }
    }
#endif
}

template <int NumPeers>
__global__ __launch_bounds__(256)
void Sm70DraftRootWaitRecvSentU4Kernel(
        uint4 * __restrict__ dstBase, int perPeerU4,
        uint4 * __restrict__ r1,
        uint4 * __restrict__ r2,
        uint4 * __restrict__ r3,
        uint32_t * __restrict__ epochs) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    for (int idx = bid * 256 + tid; idx < perPeerU4; idx += kSm70DraftSyncCtas * 256) {
        uint4 *p1 = r1 + base + idx;
        if constexpr (NumPeers == 1) {
            uint4 v1;
            do { v1 = LoadGlobalCvU4(p1); } while (IsHyperMixSentU4(v1));
            StoreGlobalCgU4(p1, kSent);
            dstBase[idx] = v1;
        } else {
            uint4 *p2 = r2 + base + idx;
            uint4 *p3 = r3 + base + idx;
            uint4 v1, v2, v3;
            do {
                v1 = LoadGlobalCvU4(p1);
                v2 = LoadGlobalCvU4(p2);
                v3 = LoadGlobalCvU4(p3);
            } while (IsHyperMixSentU4(v1) || IsHyperMixSentU4(v2) || IsHyperMixSentU4(v3));
            StoreGlobalCgU4(p1, kSent);
            StoreGlobalCgU4(p2, kSent);
            StoreGlobalCgU4(p3, kSent);
            dstBase[idx] = v1;
            dstBase[perPeerU4 + idx] = v2;
            dstBase[2 * perPeerU4 + idx] = v3;
        }
    }
#endif
}

} // namespace

bool FastllmInitSm70Tp4DraftSync(const std::vector<int> &devices) {
    if (!DecodeFusion::Current().hasLocalKernels() || (devices.size() != 2 && devices.size() != 4)) return false;
    const int world = int(devices.size());
    const int numPeers = world - 1;
    auto &st = GetSm70Tp4DraftSyncState();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.available) {
        if (st.worldSize != world) return false;
        for (int r = 0; r < world; ++r) if (st.devices[r] != devices[r]) return false;
        return true;
    }
    if (FastllmCudaGraphIsCapturingFast()) return false;
    int oldDev = 0;
    cudaGetDevice(&oldDev);
    bool ok = EnableSm70DraftPeers(devices);
    const size_t ringBytes = size_t(kSm70DraftSyncSlots) * kSm70DraftSyncFrameU4 * sizeof(uint4);
    const size_t epochBytes = size_t(kSm70DraftSyncCtas) * sizeof(uint32_t);
    if (ok) {
        cudaSetDevice(devices[0]);
        ok = (cudaMalloc(&st.rootBcastEpochs, epochBytes) == cudaSuccess &&
              cudaMemset(st.rootBcastEpochs, 0, epochBytes) == cudaSuccess &&
              cudaMalloc(&st.rootRecvEpochs, epochBytes) == cudaSuccess &&
              cudaMemset(st.rootRecvEpochs, 0, epochBytes) == cudaSuccess &&
              cudaMalloc(&st.rootBarrier, 2 * sizeof(int)) == cudaSuccess &&
              cudaMemset(st.rootBarrier, 0, 2 * sizeof(int)) == cudaSuccess);
        for (int p = 0; p < numPeers && ok; ++p) {
            ok = (cudaMalloc(&st.rootRecv[p], ringBytes) == cudaSuccess &&
                  cudaMemset(st.rootRecv[p], 0x7f, ringBytes) == cudaSuccess);
        }
        if (ok) ok = (cudaDeviceSynchronize() == cudaSuccess);
    }
    for (int p = 0; p < numPeers && ok; ++p) {
        cudaSetDevice(devices[p + 1]);
        ok = (cudaMalloc(&st.peerRecv[p], ringBytes) == cudaSuccess &&
              cudaMemset(st.peerRecv[p], 0x7f, ringBytes) == cudaSuccess &&
              cudaMalloc(&st.peerWaitEpochs[p], epochBytes) == cudaSuccess &&
              cudaMemset(st.peerWaitEpochs[p], 0, epochBytes) == cudaSuccess &&
              cudaMalloc(&st.peerPushEpochs[p], epochBytes) == cudaSuccess &&
              cudaMemset(st.peerPushEpochs[p], 0, epochBytes) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok) {
        cudaSetDevice(devices[0]);
        FreeSm70DraftBuffer(st.rootBcastEpochs);
        FreeSm70DraftBuffer(st.rootRecvEpochs);
        FreeSm70DraftBuffer(st.rootBarrier);
        for (int p = 0; p < numPeers; ++p) FreeSm70DraftBuffer(st.rootRecv[p]);
        for (int p = 0; p < numPeers; ++p) {
            if (cudaSetDevice(devices[p + 1]) != cudaSuccess) continue;
            FreeSm70DraftBuffer(st.peerRecv[p]);
            FreeSm70DraftBuffer(st.peerWaitEpochs[p]);
            FreeSm70DraftBuffer(st.peerPushEpochs[p]);
        }
        cudaSetDevice(oldDev);
        cudaGetLastError();
        return false;
    }
    cudaSetDevice(oldDev);
    st.worldSize = world;
    for (int r = 0; r < world; ++r) st.devices[r] = devices[r];
    st.available = true;
    return true;
}

bool FastllmSm70Tp4DraftBroadcast(const void *src, size_t bytes) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || !src || bytes == 0 || (bytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(src) & 15) != 0 ||
        (bytes >> 4) > size_t(kSm70DraftSyncFrameU4)) return false;
    if (st.worldSize == 2) {
        Sm70DraftBroadcastSentU4Kernel<1><<<kSm70DraftSyncCtas, 64, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(src), int(bytes >> 4),
            st.peerRecv[0], nullptr, nullptr, st.rootBcastEpochs);
    } else {
        Sm70DraftBroadcastSentU4Kernel<3><<<kSm70DraftSyncCtas, 64, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(src), int(bytes >> 4),
            st.peerRecv[0], st.peerRecv[1], st.peerRecv[2], st.rootBcastEpochs);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftPeerWaitLoad(int rank, void *dst, size_t bytes) {
    auto &st = GetSm70Tp4DraftSyncState();
    const int p = rank - 1;
    if (!st.available || p < 0 || p >= st.worldSize - 1 || !dst || bytes == 0 || (bytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(dst) & 15) != 0 ||
        (bytes >> 4) > size_t(kSm70DraftSyncFrameU4)) return false;
    // Keep only 2 CTAs polling so the remaining 78 SMs stay free for concurrent CommitLinearUpdates.
    Sm70DraftPeerWaitLoadSentU4Kernel<<<2, 256, 0, cudaStreamPerThread>>>(
        static_cast<uint4 *>(dst), int(bytes >> 4),
        st.peerRecv[p], st.peerWaitEpochs[p]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftPeerPush(int rank, const void *src, size_t bytes) {
    auto &st = GetSm70Tp4DraftSyncState();
    const int p = rank - 1;
    if (!st.available || p < 0 || p >= st.worldSize - 1 || !src || bytes == 0 || (bytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(src) & 15) != 0 ||
        (bytes >> 4) > size_t(kSm70DraftSyncFrameU4)) return false;
    Sm70DraftPeerPushSentU4Kernel<<<kSm70DraftSyncCtas, 64, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(src), int(bytes >> 4),
        st.rootRecv[p], st.peerPushEpochs[p]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftRootWaitSumBf16(const void *localPartial, void *outBf16, size_t numBf16) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || !localPartial || !outBf16 || numBf16 == 0 || (numBf16 & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(localPartial) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(outBf16) & 15) != 0 ||
        (numBf16 >> 3) > size_t(kSm70DraftSyncFrameU4)) return false;
    if (st.worldSize == 2) {
        Sm70DraftRootWaitSumBf16SentU4Kernel<1><<<kSm70DraftSyncCtas, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(localPartial),
            st.rootRecv[0], nullptr, nullptr,
            static_cast<uint4 *>(outBf16), int(numBf16 >> 3), st.rootRecvEpochs);
    } else {
        Sm70DraftRootWaitSumBf16SentU4Kernel<3><<<kSm70DraftSyncCtas, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(localPartial),
            st.rootRecv[0], st.rootRecv[1], st.rootRecv[2],
            static_cast<uint4 *>(outBf16), int(numBf16 >> 3), st.rootRecvEpochs);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftRootWaitRecv(void *peerDstBase, size_t perPeerBytes) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || !peerDstBase || perPeerBytes == 0 || (perPeerBytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(peerDstBase) & 15) != 0 ||
        (perPeerBytes >> 4) > size_t(kSm70DraftSyncFrameU4)) return false;
    if (st.worldSize == 2) {
        Sm70DraftRootWaitRecvSentU4Kernel<1><<<kSm70DraftSyncCtas, 256, 0, cudaStreamPerThread>>>(
            static_cast<uint4 *>(peerDstBase), int(perPeerBytes >> 4),
            st.rootRecv[0], nullptr, nullptr, st.rootRecvEpochs);
    } else {
        Sm70DraftRootWaitRecvSentU4Kernel<3><<<kSm70DraftSyncCtas, 256, 0, cudaStreamPerThread>>>(
            static_cast<uint4 *>(peerDstBase), int(perPeerBytes >> 4),
            st.rootRecv[0], st.rootRecv[1], st.rootRecv[2], st.rootRecvEpochs);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {

struct alignas(8) DraftSyncU16x4 {
    uint16_t v[4];
};
struct alignas(16) DraftSyncU16x8 {
    uint16_t v[8];
};

// Fused DynamicConv(BF16, side=0, kernelSize=2, blockSize=8, hidden=2048) + 16B uint4-Sentinel 3-Peer Broadcast!
// Fixed 32 CTAs x 64t = 2048 threads (ALL 32 SMs push 1 uint4/thread in parallel across NVLink!).
template <int NumPeers>
__global__ __launch_bounds__(64)
void Sm70DraftDynConvBroadcastSentU4Kernel(
        const DraftSyncU16x8 * __restrict__ src,
        const uint16_t * __restrict__ dynProj,
        const DraftSyncU16x8 * __restrict__ baseKernel,
        uint4 * __restrict__ outU4,
        uint4 * __restrict__ p1, uint4 * __restrict__ p2, uint4 * __restrict__ p3,
        uint32_t * __restrict__ epochs,
        int side, int blockSize, int hiddenSize, int groupSize) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int bid = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (tid == 0) {
        uint32_t seq = epochs[bid] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[bid] = seq;
        sSeq = seq;
    }
    __syncthreads();
    const size_t base = size_t((sSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const int u4PerRow = hiddenSize >> 3;
    const int u4Total = blockSize * u4PerRow;
    const int groups = hiddenSize / groupSize;
    const int stride = kSm70DraftSyncCtas * int(blockDim.x);
    for (int idx = bid * int(blockDim.x) + tid; idx < u4Total; idx += stride) {
        const int tok = idx / u4PerRow;
        const int u4Col = idx - tok * u4PerRow;
        const int grp = (u4Col << 3) / groupSize;
        const size_t dIdx0 = ((size_t(tok) * 2 + side) * 2 + 0) * groups + grp;
        const size_t bIdx0 = (size_t(side) * 2 + 0) * u4PerRow + u4Col;
        const float del0 = DraftSyncBf16ToFloat(dynProj[dIdx0]);
        const DraftSyncU16x8 s0 = src[idx];
        const DraftSyncU16x8 b0 = baseKernel[bIdx0];
        DraftSyncU16x8 acc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t c0 = DraftSyncFloatToBf16Rn(del0 + DraftSyncBf16ToFloat(b0.v[i]));
            acc.v[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(s0.v[i]) * DraftSyncBf16ToFloat(c0));
        }
        if (tok > 0) {
            const float del1 = DraftSyncBf16ToFloat(dynProj[dIdx0 + groups]);
            const DraftSyncU16x8 s1 = src[idx - u4PerRow];
            const DraftSyncU16x8 b1 = baseKernel[bIdx0 + u4PerRow];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t c1 = DraftSyncFloatToBf16Rn(del1 + DraftSyncBf16ToFloat(b1.v[i]));
                const uint16_t pr = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(s1.v[i]) * DraftSyncBf16ToFloat(c1));
                acc.v[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(acc.v[i]) + DraftSyncBf16ToFloat(pr));
            }
        }
        const uint4 outV = *reinterpret_cast<const uint4 *>(&acc);
        outU4[idx] = outV;
        StoreGlobalWtU4(p1 + base + idx, outV);
        if constexpr (NumPeers == 3) {
            StoreGlobalWtU4(p2 + base + idx, outV);
            StoreGlobalWtU4(p3 + base + idx, outV);
        }
    }
#endif
}

// Fused ConvAddRmsNorm(BF16, hidden=2048, blockSize=8) + 16B uint4-Sentinel 3-Peer Broadcast of rows 1..7!
// When BroadcastFp16 is true, converts already-rounded BF16 rows 1..7 to FP16 (__float2half_rz),
// writes the root FP16 head input to headFp16Out, and broadcasts those FP16 rows to peers.
// Grid: blockSize CTAs (1/row) x 256t (8 BF16s = 1 uint4 per thread). CTA 0 also advances epochs[blockSize..31].
template <bool BroadcastFp16, int NumPeers>
__global__ __launch_bounds__(256, 4)
void Sm70DraftConvAddRmsNormBroadcastSentU4Kernel(
        const DraftSyncU16x8 * __restrict__ src,
        const uint16_t * __restrict__ dyn,
        const DraftSyncU16x8 * __restrict__ baseW,
        DraftSyncU16x8 * __restrict__ residualInOut,
        const float * __restrict__ normW,
        DraftSyncU16x8 * __restrict__ normOut,
        uint4 * __restrict__ headFp16Out,
        uint4 * __restrict__ p1, uint4 * __restrict__ p2, uint4 * __restrict__ p3,
        uint32_t * __restrict__ epochs,
        int blockSize, int packsPerRow8, int packsPerGroup8, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int row = blockIdx.x;
    const int pack = threadIdx.x; // 0..255
    const int lane = pack & 31, warp = pack >> 5;
    __shared__ uint32_t sSeq;
    if (pack == 0) {
        uint32_t seq = epochs[row] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[row] = seq;
        sSeq = seq;
    } else if (row == 0 && pack >= blockSize && pack < kSm70DraftSyncCtas) {
        uint32_t seq = epochs[pack] + 1u;
        if (seq == 0u) seq = 1u;
        epochs[pack] = seq;
    }
    __syncthreads();
    const uint32_t seq = sSeq;

    const size_t idx = size_t(row) * packsPerRow8 + pack;
    const int groups = packsPerRow8 / packsPerGroup8;
    const uint16_t *dPtr = dyn + (size_t(row) * 4 + 2) * groups + pack / packsPerGroup8;
    const DraftSyncU16x8 *bPtr = baseW + size_t(2) * packsPerRow8 + pack;

    const DraftSyncU16x8 sv = src[idx];
    const DraftSyncU16x8 b0 = *bPtr;
    const float del0 = DraftSyncBf16ToFloat(*dPtr);
    uint16_t val[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t c0 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(b0.v[i]) + del0);
        val[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(sv.v[i]) * DraftSyncBf16ToFloat(c0));
    }
    if (row % blockSize != 0) {
        const DraftSyncU16x8 prev = src[idx - packsPerRow8];
        const DraftSyncU16x8 b1 = bPtr[packsPerRow8];
        const float del1 = DraftSyncBf16ToFloat(dPtr[groups]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t c1 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(b1.v[i]) + del1);
            const uint16_t pr1 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(prev.v[i]) * DraftSyncBf16ToFloat(c1));
            val[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(val[i]) + DraftSyncBf16ToFloat(pr1));
        }
    }
    DraftSyncU16x8 res = residualInOut[idx];
    float sq = 0.0f;
    float fv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        res.v[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(res.v[i]) + DraftSyncBf16ToFloat(val[i]));
        fv[i] = DraftSyncBf16ToFloat(res.v[i]);
        sq = fmaf(fv[i], fv[i], sq);
    }
    residualInOut[idx] = res;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sWarp[w];
    const float inv = rsqrtf(tot / float(packsPerRow8 * 8) + eps);
    const float4 nw0 = __ldg(reinterpret_cast<const float4 *>(normW + pack * 8));
    const float4 nw1 = __ldg(reinterpret_cast<const float4 *>(normW + pack * 8 + 4));
    DraftSyncU16x8 nout;
    nout.v[0] = DraftSyncFloatToBf16Rn(fv[0] * inv * nw0.x);
    nout.v[1] = DraftSyncFloatToBf16Rn(fv[1] * inv * nw0.y);
    nout.v[2] = DraftSyncFloatToBf16Rn(fv[2] * inv * nw0.z);
    nout.v[3] = DraftSyncFloatToBf16Rn(fv[3] * inv * nw0.w);
    nout.v[4] = DraftSyncFloatToBf16Rn(fv[4] * inv * nw1.x);
    nout.v[5] = DraftSyncFloatToBf16Rn(fv[5] * inv * nw1.y);
    nout.v[6] = DraftSyncFloatToBf16Rn(fv[6] * inv * nw1.z);
    nout.v[7] = DraftSyncFloatToBf16Rn(fv[7] * inv * nw1.w);
    normOut[idx] = nout;

    if (row >= 1) {
        const size_t base = size_t((seq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
        const int u4Idx = (row - 1) * packsPerRow8 + pack;
        uint4 outV;
        if constexpr (BroadcastFp16) {
            DraftSyncU16x8 hout;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                hout.v[i] = DraftSyncBf16ToHalfRzBits(nout.v[i]);
            }
            outV = *reinterpret_cast<const uint4 *>(&hout);
            headFp16Out[u4Idx] = outV;
        } else {
            outV = *reinterpret_cast<const uint4 *>(&nout);
        }
        StoreGlobalWtU4(p1 + base + u4Idx, outV);
        if constexpr (NumPeers == 3) {
            StoreGlobalWtU4(p2 + base + u4Idx, outV);
            StoreGlobalWtU4(p3 + base + u4Idx, outV);
        }
    }
#endif
}

constexpr int kSm70DraftHeadBcastNone = 0;
constexpr int kSm70DraftHeadBcastBf16 = 1;
constexpr int kSm70DraftHeadBcastFp16 = 2;

template <int HeadBcastMode, int NumPeers>
__global__ __launch_bounds__(256, 4)
void Sm70DraftRootWaitSumConvAddRmsNormSentU4Kernel(
        const uint4 * __restrict__ local0,
        uint4 * __restrict__ r1,
        uint4 * __restrict__ r2,
        uint4 * __restrict__ r3,
        uint4 * __restrict__ sumScratch,
        const uint16_t * __restrict__ dyn,
        const DraftSyncU16x8 * __restrict__ baseW,
        DraftSyncU16x8 * __restrict__ residualInOut,
        const float * __restrict__ normW,
        DraftSyncU16x8 * __restrict__ normOut,
        uint4 * __restrict__ headFp16Out,
        uint4 * __restrict__ p1,
        uint4 * __restrict__ p2,
        uint4 * __restrict__ p3,
        uint32_t * __restrict__ recvEpochs,
        uint32_t * __restrict__ bcastEpochs,
        int * __restrict__ rootBarrier,
        int packsPerRow8,
        int packsPerGroup8,
        float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kBlockSize = 8;
    const int row = blockIdx.x;
    const int pack = threadIdx.x; // 0..255 (8 BF16s = 1 uint4/thread!)
    const int lane = pack & 31, warp = pack >> 5;

    int localSense = (pack == 0) ? LoadAcquireGpuS32(&rootBarrier[1]) : 0;

    __shared__ uint32_t sRecvSeq;
    __shared__ uint32_t sBcastSeq;
    if (pack == 0) {
        uint32_t seq = recvEpochs[row] + 1u;
        if (seq == 0u) seq = 1u;
        recvEpochs[row] = seq;
        sRecvSeq = seq;
        if constexpr (HeadBcastMode != kSm70DraftHeadBcastNone) {
            uint32_t bseq = bcastEpochs[row] + 1u;
            if (bseq == 0u) bseq = 1u;
            bcastEpochs[row] = bseq;
            sBcastSeq = bseq;
        }
    } else if (row == 0 && pack >= kBlockSize && pack < kSm70DraftSyncCtas) {
        uint32_t seq = recvEpochs[pack] + 1u;
        if (seq == 0u) seq = 1u;
        recvEpochs[pack] = seq;
        if constexpr (HeadBcastMode != kSm70DraftHeadBcastNone) {
            uint32_t bseq = bcastEpochs[pack] + 1u;
            if (bseq == 0u) bseq = 1u;
            bcastEpochs[pack] = bseq;
        }
    }
    __syncthreads();
    const uint32_t recvSeq = sRecvSeq;

    const size_t recvBase = size_t((recvSeq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
    const size_t idx = size_t(row) * packsPerRow8 + pack;
    const uint4 a = local0[idx];
    uint4 *rp1 = r1 + recvBase + idx;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    uint4 sumU4;
    if constexpr (NumPeers == 1) {
        uint4 v1;
        do { v1 = LoadGlobalCvU4(rp1); } while (IsHyperMixSentU4(v1));
        StoreGlobalCgU4(rp1, kSent);
        sumU4 = DraftSyncBf16U4Sum2(a, v1);
    } else {
        uint4 *rp2 = r2 + recvBase + idx;
        uint4 *rp3 = r3 + recvBase + idx;
        uint4 v1, v2, v3;
        do {
            v1 = LoadGlobalCvU4(rp1);
            v2 = LoadGlobalCvU4(rp2);
            v3 = LoadGlobalCvU4(rp3);
        } while (IsHyperMixSentU4(v1) || IsHyperMixSentU4(v2) || IsHyperMixSentU4(v3));
        StoreGlobalCgU4(rp1, kSent);
        StoreGlobalCgU4(rp2, kSent);
        StoreGlobalCgU4(rp3, kSent);
        sumU4 = DraftSyncBf16U4Sum4(a, v1, v2, v3);
    }
    sumScratch[idx] = sumU4;
    GridBarrierN<kBlockSize>(&rootBarrier[0], &rootBarrier[1], localSense);

    DraftSyncU16x8 sv;
    *reinterpret_cast<uint4 *>(&sv) = sumU4;
    const int groups = packsPerRow8 / packsPerGroup8;
    const uint16_t *dPtr = dyn + (size_t(row) * 4 + 2) * groups + pack / packsPerGroup8;
    const DraftSyncU16x8 *bPtr = baseW + size_t(2) * packsPerRow8 + pack;

    const DraftSyncU16x8 bw0 = *bPtr;
    const float del0 = DraftSyncBf16ToFloat(*dPtr);
    uint16_t val[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t cw0 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(bw0.v[i]) + del0);
        val[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(sv.v[i]) * DraftSyncBf16ToFloat(cw0));
    }
    if (row != 0) {
        const uint4 prevRaw = LoadGlobalCgU4(sumScratch + idx - packsPerRow8);
        DraftSyncU16x8 prev;
        *reinterpret_cast<uint4 *>(&prev) = prevRaw;
        const DraftSyncU16x8 bw1 = bPtr[packsPerRow8];
        const float del1 = DraftSyncBf16ToFloat(dPtr[groups]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t cw1 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(bw1.v[i]) + del1);
            const uint16_t pr1 = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(prev.v[i]) * DraftSyncBf16ToFloat(cw1));
            val[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(val[i]) + DraftSyncBf16ToFloat(pr1));
        }
    }
    DraftSyncU16x8 res = residualInOut[idx];
    float sq = 0.0f;
    float fv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        res.v[i] = DraftSyncFloatToBf16Rn(DraftSyncBf16ToFloat(res.v[i]) + DraftSyncBf16ToFloat(val[i]));
        fv[i] = DraftSyncBf16ToFloat(res.v[i]);
        sq = fmaf(fv[i], fv[i], sq);
    }
    residualInOut[idx] = res;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sWarp[w];
    const float inv = rsqrtf(tot / float(packsPerRow8 * 8) + eps);
    const float4 nw0 = __ldg(reinterpret_cast<const float4 *>(normW + pack * 8));
    const float4 nw1 = __ldg(reinterpret_cast<const float4 *>(normW + pack * 8 + 4));
    DraftSyncU16x8 nout;
    nout.v[0] = DraftSyncFloatToBf16Rn(fv[0] * inv * nw0.x);
    nout.v[1] = DraftSyncFloatToBf16Rn(fv[1] * inv * nw0.y);
    nout.v[2] = DraftSyncFloatToBf16Rn(fv[2] * inv * nw0.z);
    nout.v[3] = DraftSyncFloatToBf16Rn(fv[3] * inv * nw0.w);
    nout.v[4] = DraftSyncFloatToBf16Rn(fv[4] * inv * nw1.x);
    nout.v[5] = DraftSyncFloatToBf16Rn(fv[5] * inv * nw1.y);
    nout.v[6] = DraftSyncFloatToBf16Rn(fv[6] * inv * nw1.z);
    nout.v[7] = DraftSyncFloatToBf16Rn(fv[7] * inv * nw1.w);
    normOut[idx] = nout;

    if constexpr (HeadBcastMode != kSm70DraftHeadBcastNone) {
        if (row >= 1) {
            const uint32_t bseq = sBcastSeq;
            const size_t bBase = size_t((bseq - 1u) & (kSm70DraftSyncSlots - 1u)) * kSm70DraftSyncFrameU4;
            const int bU4Idx = (row - 1) * packsPerRow8 + pack;
            uint4 outV;
            if constexpr (HeadBcastMode == kSm70DraftHeadBcastFp16) {
                DraftSyncU16x8 hout;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    hout.v[i] = DraftSyncBf16ToHalfRzBits(nout.v[i]);
                }
                outV = *reinterpret_cast<const uint4 *>(&hout);
                headFp16Out[bU4Idx] = outV;
            } else {
                outV = *reinterpret_cast<const uint4 *>(&nout);
            }
            StoreGlobalWtU4(p1 + bBase + bU4Idx, outV);
            if constexpr (NumPeers == 3) {
                StoreGlobalWtU4(p2 + bBase + bU4Idx, outV);
                StoreGlobalWtU4(p3 + bBase + bU4Idx, outV);
            }
        }
    }
#endif
}

} // namespace

bool FastllmSm70Tp4DraftDynConvBroadcast(const Data &source, const Data &dynamicProjection,
                                         const Data &baseKernel, Data &output,
                                         int side, int blockSize, int groupSize, int kernelSize, int deviceId) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || !DecodeFusion::Current().hasLocalKernels() || kernelSize != 2 || blockSize <= 0) return false;
    if (source.dataDevice != CUDA || source.dataType != BFLOAT16 || !source.cudaData ||
        dynamicProjection.dataDevice != CUDA || dynamicProjection.dataType != BFLOAT16 || !dynamicProjection.cudaData ||
        baseKernel.dataDevice != CUDA || baseKernel.dataType != BFLOAT16 || !baseKernel.cudaData ||
        source.dims.size() != 3 || source.dims[0] != 1 || source.dims[1] != blockSize) return false;
    const int hiddenSize = source.dims[2];
    if (hiddenSize <= 0 || (hiddenSize & 7) != 0 || groupSize <= 0 || (hiddenSize % groupSize) != 0 ||
        (groupSize & 7) != 0 || (size_t(blockSize) * hiddenSize >> 3) > size_t(kSm70DraftSyncFrameU4)) return false;
    if (!PrepareOutput(output, BFLOAT16, source.dims, deviceId)) return false;
    if (st.worldSize == 2) {
        Sm70DraftDynConvBroadcastSentU4Kernel<1><<<kSm70DraftSyncCtas, 64, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const DraftSyncU16x8 *>(source.cudaData),
            static_cast<const uint16_t *>(dynamicProjection.cudaData),
            reinterpret_cast<const DraftSyncU16x8 *>(baseKernel.cudaData),
            static_cast<uint4 *>(output.cudaData),
            st.peerRecv[0], nullptr, nullptr, st.rootBcastEpochs,
            side, blockSize, hiddenSize, groupSize);
    } else {
        Sm70DraftDynConvBroadcastSentU4Kernel<3><<<kSm70DraftSyncCtas, 64, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const DraftSyncU16x8 *>(source.cudaData),
            static_cast<const uint16_t *>(dynamicProjection.cudaData),
            reinterpret_cast<const DraftSyncU16x8 *>(baseKernel.cudaData),
            static_cast<uint4 *>(output.cudaData),
            st.peerRecv[0], st.peerRecv[1], st.peerRecv[2], st.rootBcastEpochs,
            side, blockSize, hiddenSize, groupSize);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftConvAddRmsNormBroadcast(const Data &source, const Data &dynamicProjection,
                                                const Data &baseKernel, Data &residualInOut,
                                                const Data &normWeight, Data &normOut,
                                                int blockSize, int groupSize, float eps,
                                                Data *headFp16Out) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || (st.worldSize != 2 && st.worldSize != 4) ||
        !DecodeFusion::Current().hasLocalKernels() || blockSize <= 1 || blockSize > kSm70DraftSyncCtas) return false;
    if (source.dataDevice != CUDA || source.dataType != BFLOAT16 || !source.cudaData ||
        dynamicProjection.dataDevice != CUDA || dynamicProjection.dataType != BFLOAT16 || !dynamicProjection.cudaData ||
        baseKernel.dataDevice != CUDA || baseKernel.dataType != BFLOAT16 || !baseKernel.cudaData ||
        residualInOut.dataDevice != CUDA || residualInOut.dataType != BFLOAT16 || !residualInOut.cudaData ||
        normWeight.dataDevice != CUDA || normWeight.dataType != FLOAT32 || !normWeight.cudaData ||
        source.dims.size() != 3 || source.dims[0] != 1 || source.dims[1] != blockSize ||
        residualInOut.dims != source.dims) return false;
    const int hiddenSize = source.dims[2];
    if (hiddenSize != 2048 || normWeight.Count(0) != uint64_t(hiddenSize) ||
        groupSize <= 0 || (hiddenSize % groupSize) != 0 || (groupSize & 7) != 0) return false;
    if ((size_t(blockSize - 1) * hiddenSize >> 3) > size_t(kSm70DraftSyncFrameU4)) return false;
    if ((reinterpret_cast<uintptr_t>(source.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(baseKernel.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(residualInOut.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(normWeight.cudaData) & 15) != 0) return false;
    const int deviceId = source.dataDeviceIds.empty() ? FastllmCudaGetDevice() : source.dataDeviceIds.front();
    if (st.devices[0] != deviceId) return false;
    if (!PrepareOutput(normOut, BFLOAT16, source.dims, deviceId)) return false;
    if ((reinterpret_cast<uintptr_t>(normOut.cudaData) & 15) != 0) return false;
    uint4 *headFp16Ptr = nullptr;
    if (headFp16Out) {
        const std::vector<int> headDims{1, blockSize - 1, hiddenSize};
        if (!PrepareOutput(*headFp16Out, FLOAT16, headDims, deviceId)) return false;
        if ((reinterpret_cast<uintptr_t>(headFp16Out->cudaData) & 15) != 0 ||
            headFp16Out->cudaData == normOut.cudaData ||
            headFp16Out->cudaData == residualInOut.cudaData ||
            headFp16Out->cudaData == source.cudaData) return false;
        headFp16Ptr = static_cast<uint4 *>(headFp16Out->cudaData);
    }
    auto launch = [&](auto fp16Tag, auto peersTag) {
        constexpr bool F = decltype(fp16Tag)::value;
        constexpr int P = decltype(peersTag)::value;
        Sm70DraftConvAddRmsNormBroadcastSentU4Kernel<F, P><<<blockSize, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const DraftSyncU16x8 *>(source.cudaData),
            static_cast<const uint16_t *>(dynamicProjection.cudaData),
            reinterpret_cast<const DraftSyncU16x8 *>(baseKernel.cudaData),
            reinterpret_cast<DraftSyncU16x8 *>(residualInOut.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            reinterpret_cast<DraftSyncU16x8 *>(normOut.cudaData),
            headFp16Ptr,
            st.peerRecv[0], P == 3 ? st.peerRecv[1] : nullptr, P == 3 ? st.peerRecv[2] : nullptr,
            st.rootBcastEpochs,
            blockSize, hiddenSize / 8, groupSize / 8, eps);
    };
    if (st.worldSize == 2) {
        if (headFp16Ptr) launch(std::true_type{}, std::integral_constant<int, 1>{});
        else launch(std::false_type{}, std::integral_constant<int, 1>{});
    } else {
        if (headFp16Ptr) launch(std::true_type{}, std::integral_constant<int, 3>{});
        else launch(std::false_type{}, std::integral_constant<int, 3>{});
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmSm70Tp4DraftRootWaitSumConvAddRmsNorm(const Data &localPartial, Data &sumScratch,
                                                  const Data &dynamicProjection,
                                                  const Data &baseKernel, Data &residualInOut,
                                                  const Data &normWeight, Data &normOut,
                                                  int blockSize, int groupSize, float eps,
                                                  bool doHeadBroadcast,
                                                  Data *headFp16Out) {
    auto &st = GetSm70Tp4DraftSyncState();
    if (!st.available || !st.rootBarrier || (st.worldSize != 2 && st.worldSize != 4) ||
        !DecodeFusion::Current().hasLocalKernels() || blockSize != 8) return false;
    if (headFp16Out && !doHeadBroadcast) return false;
    if (localPartial.dataDevice != CUDA || localPartial.dataType != BFLOAT16 || !localPartial.cudaData ||
        dynamicProjection.dataDevice != CUDA || dynamicProjection.dataType != BFLOAT16 || !dynamicProjection.cudaData ||
        baseKernel.dataDevice != CUDA || baseKernel.dataType != BFLOAT16 || !baseKernel.cudaData ||
        residualInOut.dataDevice != CUDA || residualInOut.dataType != BFLOAT16 || !residualInOut.cudaData ||
        normWeight.dataDevice != CUDA || normWeight.dataType != FLOAT32 || !normWeight.cudaData ||
        localPartial.dims.size() != 3 || localPartial.dims[0] != 1 || localPartial.dims[1] != blockSize ||
        residualInOut.dims != localPartial.dims) return false;
    const int hiddenSize = localPartial.dims[2];
    if (hiddenSize != 2048 || normWeight.Count(0) != uint64_t(hiddenSize) ||
        groupSize <= 0 || (hiddenSize % groupSize) != 0 || (groupSize & 7) != 0) return false;
    if ((size_t(blockSize) * hiddenSize >> 3) > size_t(kSm70DraftSyncFrameU4)) return false;
    if ((reinterpret_cast<uintptr_t>(localPartial.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(baseKernel.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(residualInOut.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(normWeight.cudaData) & 15) != 0) return false;
    const int deviceId = localPartial.dataDeviceIds.empty() ? FastllmCudaGetDevice() : localPartial.dataDeviceIds.front();
    if (st.devices[0] != deviceId) return false;
    if (!PrepareOutput(sumScratch, BFLOAT16, localPartial.dims, deviceId) ||
        !PrepareOutput(normOut, BFLOAT16, localPartial.dims, deviceId)) return false;
    if ((reinterpret_cast<uintptr_t>(sumScratch.cudaData) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(normOut.cudaData) & 15) != 0) return false;
    uint4 *headFp16Ptr = nullptr;
    if (doHeadBroadcast && headFp16Out) {
        const std::vector<int> headDims{1, blockSize - 1, hiddenSize};
        if (!PrepareOutput(*headFp16Out, FLOAT16, headDims, deviceId)) return false;
        if ((reinterpret_cast<uintptr_t>(headFp16Out->cudaData) & 15) != 0 ||
            headFp16Out->cudaData == normOut.cudaData ||
            headFp16Out->cudaData == residualInOut.cudaData ||
            headFp16Out->cudaData == sumScratch.cudaData ||
            headFp16Out->cudaData == localPartial.cudaData) return false;
        headFp16Ptr = static_cast<uint4 *>(headFp16Out->cudaData);
    }
    auto launch = [&](auto modeTag, auto peersTag) {
        constexpr int M = decltype(modeTag)::value;
        constexpr int P = decltype(peersTag)::value;
        Sm70DraftRootWaitSumConvAddRmsNormSentU4Kernel<M, P><<<8, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(localPartial.cudaData),
            st.rootRecv[0], P == 3 ? st.rootRecv[1] : nullptr, P == 3 ? st.rootRecv[2] : nullptr,
            static_cast<uint4 *>(sumScratch.cudaData),
            static_cast<const uint16_t *>(dynamicProjection.cudaData),
            reinterpret_cast<const DraftSyncU16x8 *>(baseKernel.cudaData),
            reinterpret_cast<DraftSyncU16x8 *>(residualInOut.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            reinterpret_cast<DraftSyncU16x8 *>(normOut.cudaData),
            headFp16Ptr,
            st.peerRecv[0], P == 3 ? st.peerRecv[1] : nullptr, P == 3 ? st.peerRecv[2] : nullptr,
            st.rootRecvEpochs, st.rootBcastEpochs, st.rootBarrier,
            hiddenSize / 8, groupSize / 8, eps);
    };
    auto dispatchPeers = [&](auto peersTag) {
        if (!doHeadBroadcast) launch(std::integral_constant<int, kSm70DraftHeadBcastNone>{}, peersTag);
        else if (headFp16Ptr) launch(std::integral_constant<int, kSm70DraftHeadBcastFp16>{}, peersTag);
        else launch(std::integral_constant<int, kSm70DraftHeadBcastBf16>{}, peersTag);
    };
    if (st.worldSize == 2) dispatchPeers(std::integral_constant<int, 1>{});
    else dispatchPeers(std::integral_constant<int, 3>{});
    return cudaPeekAtLastError() == cudaSuccess;
}

__global__ __launch_bounds__(512, 2)
void Sm70DraftEmbedRmsNormBf16Kernel(
        const float * __restrict__ tokenIds,
        const DraftSyncU16x4 * __restrict__ embedW,
        const float * __restrict__ normW,
        DraftSyncU16x4 * __restrict__ hiddenOut,
        DraftSyncU16x4 * __restrict__ normOut,
        int vocabSize, int packsPerRow4, float eps) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int row = blockIdx.x;
    const int pack = threadIdx.x; // 0..511 (for hidden=2048)
    const int lane = pack & 31, warp = pack >> 5;
    const float tokF = tokenIds[row];
    const int tok = (tokF >= 0.0f) ? int(tokF + 0.5f) : -1;
    DraftSyncU16x4 emb;
    if (tok >= 0 && tok < vocabSize) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(embedW) + size_t(tok) * packsPerRow4 + pack);
        emb.v[0] = uint16_t(raw.x);
        emb.v[1] = uint16_t(raw.x >> 16);
        emb.v[2] = uint16_t(raw.y);
        emb.v[3] = uint16_t(raw.y >> 16);
    } else {
        emb.v[0] = emb.v[1] = emb.v[2] = emb.v[3] = 0u;
    }
    const size_t outIdx = size_t(row) * packsPerRow4 + pack;
    hiddenOut[outIdx] = emb;

    float fv[4];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        fv[i] = DraftSyncBf16ToFloat(emb.v[i]);
        sq = fmaf(fv[i], fv[i], sq);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float sWarp[16];
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += sWarp[w];
    const float inv = rsqrtf(tot / float(packsPerRow4 * 4) + eps);
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(normW + pack * 4));
    DraftSyncU16x4 nout;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    const float2 inv2 = make_float2(inv,inv);
    const float2 a = __fmul2_rn(__fmul2_rn(make_float2(fv[0],fv[1]),inv2),make_float2(nw.x,nw.y));
    const float2 b = __fmul2_rn(__fmul2_rn(make_float2(fv[2],fv[3]),inv2),make_float2(nw.z,nw.w));
    nout.v[0] = DraftSyncFloatToBf16Rn(a.x);
    nout.v[1] = DraftSyncFloatToBf16Rn(a.y);
    nout.v[2] = DraftSyncFloatToBf16Rn(b.x);
    nout.v[3] = DraftSyncFloatToBf16Rn(b.y);
#else
    nout.v[0] = DraftSyncFloatToBf16Rn(fv[0] * inv * nw.x);
    nout.v[1] = DraftSyncFloatToBf16Rn(fv[1] * inv * nw.y);
    nout.v[2] = DraftSyncFloatToBf16Rn(fv[2] * inv * nw.z);
    nout.v[3] = DraftSyncFloatToBf16Rn(fv[3] * inv * nw.w);
#endif
    normOut[outIdx] = nout;
#endif
}

bool FastllmSm70DraftEmbedRmsNormBf16(const Data &tokenIds, const Data &embedWeight,
                                      const Data &normWeight, float eps,
                                      Data &hiddenOut, Data &normOut) {
    const int arch = FastllmCudaRuntimeArch();
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (tokenIds.dataDevice != CUDA || !tokenIds.cudaData || tokenIds.dataType != FLOAT32 ||
        embedWeight.dataDevice != CUDA || !embedWeight.cudaData || embedWeight.dataType != BFLOAT16 ||
        embedWeight.multiDeviceData || embedWeight.dims.size() != 2 ||
        normWeight.dataDevice != CUDA || !normWeight.cudaData || normWeight.dataType != FLOAT32 ||
        normWeight.multiDeviceData) return false;
    const int vocabSize = embedWeight.dims[0];
    const int hiddenSize = embedWeight.dims[1];
    if (vocabSize <= 0 || hiddenSize != 2048 || normWeight.Count(0) != uint64_t(hiddenSize)) return false;
    const uint64_t rows64 = tokenIds.Count(0);
    // One independent CTA per embedding; no cross-request scratch.
    if (rows64 < 1 || rows64 > INT_MAX || (rows64 > 64 && arch != 120)) return false;
    const int rows = int(rows64);
    const int deviceId = embedWeight.dataDeviceIds.empty() ? FastllmCudaGetDevice() : embedWeight.dataDeviceIds.front();
    if ((!tokenIds.dataDeviceIds.empty() && tokenIds.dataDeviceIds.front() != deviceId) ||
        (!normWeight.dataDeviceIds.empty() && normWeight.dataDeviceIds.front() != deviceId)) return false;
    std::vector<int> outDims = tokenIds.dims;
    outDims.push_back(hiddenSize);
    if (!PrepareOutput(hiddenOut, BFLOAT16, outDims, deviceId) ||
        !PrepareOutput(normOut, BFLOAT16, outDims, deviceId)) return false;
    Sm70DraftEmbedRmsNormBf16Kernel<<<rows, 512, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(tokenIds.cudaData),
        reinterpret_cast<const DraftSyncU16x4 *>(embedWeight.cudaData),
        static_cast<const float *>(normWeight.cudaData),
        reinterpret_cast<DraftSyncU16x4 *>(hiddenOut.cudaData),
        reinterpret_cast<DraftSyncU16x4 *>(normOut.cudaData),
        vocabSize, hiddenSize / 4, eps);
    return cudaPeekAtLastError() == cudaSuccess;
}

// =========================================================================
// Optional Qwen4 lm_head screening and FP16 candidate rescoring (2 kernels)
// =========================================================================
namespace {

struct __align__(8) BoundedHeadCandidate {
    float score;
    int token;
};

struct BoundedHeadScratch {
    BoundedHeadCandidate top8[8][160][8];
    float prunedUb[8][160];
    BoundedHeadCandidate exactBuf[8][256];
    float slicePrunedUb[8][16];
    int arrive[8];
};

struct BoundedHeadPack {
    uint4 *qPack = nullptr;
    half *scPack = nullptr;
    float *errNorm = nullptr;
    BoundedHeadScratch *scratch = nullptr;
};

__device__ __forceinline__ uint64_t PackBoundedUbKey(float val, int tok) {
    const uint32_t bits = __float_as_uint(val);
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (uint64_t(ord) << 32) | uint32_t(0x7fffffff - tok);
}

__device__ __forceinline__ float UnpackBoundedUbVal(uint64_t key) {
    const uint32_t ord = uint32_t(key >> 32);
    const uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int UnpackBoundedUbTok(uint64_t key) {
    return 0x7fffffff - int(uint32_t(key & 0xffffffffull));
}

// Pack the FP16 head into 32 groups of 64 weights per row for candidate screening.
// For the Volta quad-pair layout, see 1Cat-vLLM's fp8_qpn8_sm70.cu and
// third_party/licenses/v100-skinny.txt. Final candidate scores use the FP16 head.
//   qPack: [numTiles, 32_ksteps, 32_lanes] uint4 (unsigned u = q + 128 in [1,255] -> ZERO xor in Stage1!)
//   scPack: [numTiles, 32_ksteps, 8_rLanes] half  (stored_scale = maxAbs / 127 * 128)
//   errNorm: [V] float  exact ||w_fp16 - (half(q * scPack) / 128)||_2 * 1.001
__global__ void PackBoundedHeadQ8Kernel(
        const half * __restrict__ wFp16,
        uint4 * __restrict__ qPack,
        half * __restrict__ scPack,
        float * __restrict__ errNormOut,
        int V) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= V) return;
    const half * __restrict__ wRow = wFp16 + size_t(row) * 2048;
    const int tile = row >> 3;
    const int rLane = row & 7;
    const int kStep = lane; // 0..31 -> group of 64 K-elements

    float maxAbs = 0.0f;
    uint4 rBuf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rBuf[i] = __ldg(reinterpret_cast<const uint4 *>(wRow + kStep * 64 + i * 8));
        const half2 *h = reinterpret_cast<const half2 *>(&rBuf[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            maxAbs = fmaxf(maxAbs, fabsf(f.x));
            maxAbs = fmaxf(maxAbs, fabsf(f.y));
        }
    }
    const float sc = (maxAbs > 0.0f) ? (maxAbs / 127.0f) : 0.0f;
    const float invSc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const half sc128 = __float2half_rn(fminf(sc * 128.0f, 65504.0f));
    scPack[(size_t(tile) * 32 + kStep) * 8 + rLane] = sc128;

    float err2 = 0.0f;
#pragma unroll
    for (int qp = 0; qp < 4; ++qp) {
        const half2 *h0 = reinterpret_cast<const half2 *>(&rBuf[qp * 2]);
        const half2 *h1 = reinterpret_cast<const half2 *>(&rBuf[qp * 2 + 1]);
        uint32_t packed[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const half2 ha = (g < 2) ? h0[g * 2] : h1[(g - 2) * 2];
            const half2 hb = (g < 2) ? h0[g * 2 + 1] : h1[(g - 2) * 2 + 1];
            const float2 fa = __half22float2(ha);
            const float2 fb = __half22float2(hb);
            auto qf = [&](float v) -> uint32_t {
                int qi = __float2int_rn(v * invSc);
                qi = max(-127, min(127, qi));
                const half rep128 = __hmul(__int2half_rn(qi), sc128);
                const float diff = v - __half2float(rep128) * (1.0f / 128.0f);
                err2 = fmaf(diff, diff, err2);
                return uint32_t((qi + 128) & 0xff);
            };
            packed[g] = qf(fa.x) | (qf(fa.y) << 8) | (qf(fb.x) << 16) | (qf(fb.y) << 24);
        }
#if QWEN4_VERIFY_MMA
        const int laneMma = rLane * 4 + qp;
#else
        const int laneMma = (rLane & 3) | ((rLane & 4) << 2) | (qp << 2);
#endif
        qPack[(size_t(tile) * 32 + kStep) * 32 + laneMma] =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) err2 += __shfl_xor_sync(0xffffffffu, err2, d);
    if (lane == 0) errNormOut[row] = sqrtf(err2) * 1.001f;
}

// Match the dense verifier's FastllmCudaFloat2HalfKernel on Ada. Both
// screening and candidate rescoring must use the same rounded input.
__device__ __forceinline__ half2 BoundedHeadInputPair(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    return __halves2half2(__float2half_rz(a), __float2half_rz(b));
#else
    return __floats2half2_rn(a, b);
#endif
}

__global__ __launch_bounds__(256, 2)
void Qwen4BoundedHeadStage1Kernel(
        const float * __restrict__ xFp32,
        const uint4 * __restrict__ qPack,
        const half * __restrict__ scPack,
        const float * __restrict__ errNorm,
        BoundedHeadScratch * __restrict__ out,
        int rows, int V) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.y;
    xFp32 += blockIdx.x * 8 * 2048;
    out += blockIdx.x;
    rows = min(8, rows - int(blockIdx.x) * 8);
#if QWEN4_VERIFY_MMA
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif

    __shared__ half sX[8][2048];
    __shared__ float sXNorm[8];
    __shared__ float sPassUb[8][64];
    __shared__ int sPassCol[64];

    {
        float norm2 = 0.0f;
        if (warp < rows) {
            const float * __restrict__ xr = xFp32 + size_t(warp) * 2048;
            for (int i = 0; i < 16; ++i) {
                const int k = i * 128 + lane * 4;
                const float4 fv = __ldg(reinterpret_cast<const float4 *>(xr + k));
                const half2 h0 = BoundedHeadInputPair(fv.x, fv.y);
                const half2 h1 = BoundedHeadInputPair(fv.z, fv.w);
                *reinterpret_cast<half2 *>(&sX[warp][k]) = h0;
                *reinterpret_cast<half2 *>(&sX[warp][k + 2]) = h1;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                norm2 = fmaf(f0.x, f0.x, norm2);
                norm2 = fmaf(f0.y, f0.y, norm2);
                norm2 = fmaf(f1.x, f1.x, norm2);
                norm2 = fmaf(f1.y, f1.y, norm2);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) norm2 += __shfl_xor_sync(0xffffffffu, norm2, d);
            if (lane == 0) sXNorm[warp] = sqrtf(norm2);
        } else {
            for (int i = 0; i < 16; ++i) {
                const int k = i * 128 + lane * 4;
                *reinterpret_cast<uint2 *>(&sX[warp][k]) = make_uint2(0, 0);
            }
            if (lane == 0) sXNorm[warp] = 0.0f;
        }
    }
    __syncthreads();

    // Strided tile assignment (tile = bid + (p*8 + warp)*160) distributes clustered ASCII/BPE vocab 0..1000 across all 160 CTAs!
    const int numTiles = (V + 7) >> 3;
    const uint32_t halfSubVal = 0x64806480u;
    uint64_t myRun = 0ull; // lanes 0..8 of warp r hold running top-9!

    for (int tBase = bid; tBase < numTiles; tBase += 160 * 8) {
        const int tile = tBase + warp * 160;
        const int colBase = tile * 8;
        if (lane < 8) sPassCol[warp * 8 + lane] = colBase + lane;
        if (tile < numTiles && colBase < V) {
            float acc[8] = {};
            const uint4 * __restrict__ qTile = qPack + size_t(tile) * 32 * 32 + lane;
            const half * __restrict__ scTile = scPack + size_t(tile) * 32 * 8 + rLane;
            const half * __restrict__ sXRow = &sX[rLane][qp * 16];
#pragma unroll 4
            for (int ks = 0; ks < 32; ++ks) {
                const uint4 qCur = LoadGlobalCsU4(qTile + ks * 32);
                const uint16_t scCur = LoadGlobalCsU16(reinterpret_cast<const uint16_t *>(scTile + ks * 8));
                const half2 sc2 = __half2half2(*reinterpret_cast<const half *>(&scCur));
                const uint4 a0 = *reinterpret_cast<const uint4 *>(sXRow + ks * 64);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(sXRow + ks * 64 + 8);
                auto mma4 = [&](uint32_t u4, uint32_t ax0, uint32_t ax1) {
                    uint32_t b0 = __byte_perm(u4, 0x64646464u, 0x5140u);
                    uint32_t b1 = __byte_perm(u4, 0x64646464u, 0x5342u);
                    half2 bh0 = __hmul2(__hsub2(*reinterpret_cast<half2 *>(&b0), *reinterpret_cast<const half2 *>(&halfSubVal)), sc2);
                    half2 bh1 = __hmul2(__hsub2(*reinterpret_cast<half2 *>(&b1), *reinterpret_cast<const half2 *>(&halfSubVal)), sc2);
#if QWEN4_VERIFY_MMA
                    mma16816::mma(acc, *reinterpret_cast<uint32_t *>(&bh0), 0, *reinterpret_cast<uint32_t *>(&bh1), 0, ax0, ax1);
#else
                    fp16_mma884::Mma884(acc, ax0, ax1, *reinterpret_cast<uint32_t *>(&bh0), *reinterpret_cast<uint32_t *>(&bh1));
#endif
                };
                mma4(qCur.x, a0.x, a0.y);
                mma4(qCur.y, a0.z, a0.w);
                mma4(qCur.z, a1.x, a1.y);
                mma4(qCur.w, a1.z, a1.w);
            }
#if QWEN4_VERIFY_MMA
            const int col = colBase + rLane;
#pragma unroll
            for (int i=0; i<2; ++i) {
                const int rr = qp * 2 + i;
                sPassUb[rr][warp * 8 + rLane] = col < V ? fmaf(acc[i], 1.0f/128, sXNorm[rr] * __ldg(errNorm + col)) : -1e30f;
            }
        } else {
            sPassUb[qp*2][warp * 8 + rLane] = -1e30f;
            sPassUb[qp*2+1][warp * 8 + rLane] = -1e30f;
        }
#else
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                    const int gCol = colBase + cc;
                    float ub = -1e30f;
                    if (gCol < V) {
                        ub = fmaf(acc[i], (1.0f / 128.0f), sXNorm[rr] * __ldg(errNorm + gCol));
                    }
                    sPassUb[rr][warp * 8 + cc] = ub;
                }
            }
        } else {
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                    sPassUb[rr][warp * 8 + cc] = -1e30f;
                }
            }
        }
#endif
        __syncthreads();

        if (warp < rows) {
            const int r = warp;
            const int c0 = sPassCol[lane];
            const int c1 = sPassCol[lane + 32];
            uint64_t k0 = (c0 < V) ? PackBoundedUbKey(sPassUb[r][lane], c0) : 0ull;
            uint64_t k1 = (c1 < V) ? PackBoundedUbKey(sPassUb[r][lane + 32], c1) : 0ull;
            const uint64_t minRun = __shfl_sync(0xffffffffu, myRun, 8);
            if (__any_sync(0xffffffffu, k0 > minRun || k1 > minRun)) {
                uint64_t k2 = (lane < 9) ? myRun : 0ull;
                if (k1 > k0) { const uint64_t t = k0; k0 = k1; k1 = t; }
                if (k2 > k1) { const uint64_t t = k1; k1 = k2; k2 = t; }
                if (k1 > k0) { const uint64_t t = k0; k0 = k1; k1 = t; }
                uint64_t newRun = 0ull;
#pragma unroll
                for (int s = 0; s < 9; ++s) {
                    uint64_t wK = k0;
#pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
                        if (oK > wK) wK = oK;
                    }
                    if (k0 == wK) { k0 = k1; k1 = k2; k2 = 0ull; }
                    if (lane == s) newRun = wK;
                }
                myRun = newRun;
            }
        }
        __syncthreads();
    }

    if (warp < rows) {
        if (lane < 8) {
            out->top8[warp][bid][lane] = (myRun != 0ull)
                ? BoundedHeadCandidate{UnpackBoundedUbVal(myRun), UnpackBoundedUbTok(myRun)}
                : BoundedHeadCandidate{-1e30f, -1};
        } else if (lane == 8) {
            out->prunedUb[warp][bid] = (myRun != 0ull) ? UnpackBoundedUbVal(myRun) : -1e30f;
        }
    }
#endif
}

__global__ __launch_bounds__(256, 3)
void Qwen4BoundedHeadStage2Kernel(
        const float * __restrict__ xFp32,
        const half * __restrict__ wFp16,
        BoundedHeadScratch * __restrict__ buf,
        BoundedHeadCandidate * __restrict__ outTop64,
        int rows, int V) {
#if QWEN4_LOCAL_FUSION_IMAGE
    constexpr int kSlices = 16;
    constexpr int kPerSlice = 12;
    constexpr int kValidCand = 192;
    constexpr int kTotalCand = 256;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = (blockIdx.x >> 4) & 7;
    const int tile = blockIdx.x >> 7;
    xFp32 += tile * 8 * 2048;
    buf += tile;
    outTop64 += tile * 8 * 64;
    rows = min(8, rows - tile * 8);
    const int slice = blockIdx.x & 15;
    if (row >= rows) return;

    __shared__ half sX[2048];
    __shared__ uint64_t sCand[128];
    __shared__ int sCandTok[kPerSlice];
    __shared__ float sPu;

    for (int i = tid; i < 512; i += 256) {
        const float4 fv = __ldg(reinterpret_cast<const float4 *>(xFp32 + size_t(row) * 2048 + i * 4));
        *reinterpret_cast<half2 *>(&sX[i * 4])     = BoundedHeadInputPair(fv.x, fv.y);
        *reinterpret_cast<half2 *>(&sX[i * 4 + 2]) = BoundedHeadInputPair(fv.z, fv.w);
    }

    // 10 Stage-1 CTAs per slice x 8 top = 80 candidates -> parallel 4-warp 128-elem bitonic sort!
    if (tid < 80) {
        const int c = slice + (tid >> 3) * kSlices;
        const int slot = tid & 7;
        const BoundedHeadCandidate cp = buf->top8[row][c][slot];
        sCand[tid] = (cp.token >= 0) ? PackBoundedUbKey(cp.score, cp.token) : 0ull;
    } else if (tid < 128) {
        sCand[tid] = 0ull;
    }
    if (warp == 4) {
        float pu = (lane < 10) ? buf->prunedUb[row][slice + lane * kSlices] : -1e30f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) pu = fmaxf(pu, __shfl_xor_sync(0xffffffffu, pu, d));
        if (lane == 0) sPu = pu;
    }
    __syncthreads();

    uint64_t cVal = (tid < 128) ? sCand[tid] : 0ull;
    if (tid < 128) {
#pragma unroll
        for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dir = ((tid & sz) == 0);
#pragma unroll
            for (int st = sz >> 1; st > 0; st >>= 1) {
                const uint64_t o = __shfl_xor_sync(0xffffffffu, cVal, st);
                const bool lo = ((tid & st) == 0);
                cVal = (lo == dir) ? (cVal > o ? cVal : o) : (cVal < o ? cVal : o);
            }
        }
        sCand[tid] = cVal;
    }
    __syncthreads();
    if (tid < 128) {
        const bool dir = ((tid & 64) == 0);
        const uint64_t o = sCand[tid ^ 32];
        const bool lo = ((tid & 32) == 0);
        cVal = (lo == dir) ? (cVal > o ? cVal : o) : (cVal < o ? cVal : o);
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) {
            const uint64_t ow = __shfl_xor_sync(0xffffffffu, cVal, st);
            const bool low = ((tid & st) == 0);
            cVal = (low == dir) ? (cVal > ow ? cVal : ow) : (cVal < ow ? cVal : ow);
        }
        sCand[tid] = cVal;
    }
    __syncthreads();
    if (tid < 128) {
        const uint64_t o = sCand[tid ^ 64];
        const bool lo = ((tid & 64) == 0);
        cVal = lo ? (cVal > o ? cVal : o) : (cVal < o ? cVal : o);
        sCand[tid] = cVal;
    }
    __syncthreads();
    if (tid < 128) {
        const uint64_t o = sCand[tid ^ 32];
        const bool lo = ((tid & 32) == 0);
        cVal = lo ? (cVal > o ? cVal : o) : (cVal < o ? cVal : o);
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) {
            const uint64_t ow = __shfl_xor_sync(0xffffffffu, cVal, st);
            const bool low = ((tid & st) == 0);
            cVal = low ? (cVal > ow ? cVal : ow) : (cVal < ow ? cVal : ow);
        }
        if (tid < kPerSlice) {
            sCandTok[tid] = (cVal != 0ull) ? UnpackBoundedUbTok(cVal) : -1;
        } else if (tid == kPerSlice) {
            const float ubNext = (cVal != 0ull) ? UnpackBoundedUbVal(cVal) : -1e30f;
            buf->slicePrunedUb[row][slice] = fmaxf(sPu, ubNext);
        }
    }
    __syncthreads();

    // 8 warps compute 12 exact original-FP16 dot products (max 2/warp across 16 slices -> 192/rank = 768 globally!)
    for (int idx = warp; idx < kPerSlice; idx += 8) {
        const int tok = sCandTok[idx];
        float dot = -1e30f;
        if (tok >= 0 && tok < V) {
            const half * __restrict__ wRow = wFp16 + size_t(tok) * 2048;
            float acc = 0.0f;
#pragma unroll 4
            for (int k = lane * 8; k < 2048; k += 256) {
                const uint4 wRaw = LoadGlobalCsU4(reinterpret_cast<const uint4 *>(wRow + k));
                const uint4 xRaw = *reinterpret_cast<const uint4 *>(&sX[k]);
                const half2 *wh = reinterpret_cast<const half2 *>(&wRaw);
                const half2 *xh = reinterpret_cast<const half2 *>(&xRaw);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 wf = __half22float2(wh[u]);
                    const float2 xf = __half22float2(xh[u]);
                    acc = fmaf(xf.x, wf.x, acc);
                    acc = fmaf(xf.y, wf.y, acc);
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
            dot = acc;
        }
        if (lane == 0) {
            buf->exactBuf[row][slice * kPerSlice + idx] = { dot, tok };
        }
    }

    __syncthreads();

    __shared__ int sArr;
    if (tid == 0) {
        FenceGpuSm70();
        const int a = atomicAdd(&buf->arrive[row], 1) + 1;
        sArr = a;
        if (a == kSlices) atomicExch(&buf->arrive[row], 0);
    }
    __syncthreads();
    if (sArr != kSlices) return;

    __shared__ uint64_t sExact[kTotalCand];
    if (tid < kValidCand) {
        uint2 raw;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(raw.x), "=r"(raw.y) : "l"(&buf->exactBuf[row][tid]));
        const float sc = __uint_as_float(raw.x);
        const int tk = int(raw.y);
        sExact[tid] = (tk >= 0 && isfinite(sc)) ? PackBoundedUbKey(sc, tk) : 0ull;
    } else {
        sExact[tid] = 0ull;
    }
    __shared__ float sGlobalPruned;
    if (warp == 0 && lane < kSlices) {
        float p;
        asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(p) : "l"(&buf->slicePrunedUb[row][lane]));
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) p = fmaxf(p, __shfl_xor_sync(0xffffu, p, d));
        if (lane == 0) sGlobalPruned = p;
    }
    __syncthreads();

    // 8-warp register bitonic sort for 256 elements (only 6 __syncthreads()!)
    {
        uint64_t val = sExact[tid];
        auto wstep = [&](int j, bool dir) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, val, j);
            const bool keepHi = (((lane & j) == 0) == dir);
            val = (keepHi ? (val > o) : (val < o)) ? val : o;
        };
        wstep(1, (lane & 2) == 0);
        wstep(2, (lane & 4) == 0); wstep(1, (lane & 4) == 0);
        wstep(4, (lane & 8) == 0); wstep(2, (lane & 8) == 0); wstep(1, (lane & 8) == 0);
        wstep(8, (lane & 16) == 0); wstep(4, (lane & 16) == 0); wstep(2, (lane & 16) == 0); wstep(1, (lane & 16) == 0);
        const bool d32 = ((tid & 32) == 0);
        wstep(16, d32); wstep(8, d32); wstep(4, d32); wstep(2, d32); wstep(1, d32);
        sExact[tid] = val;
    }
    __syncthreads();
    {
        const int ixj = tid ^ 32;
        const bool d64 = ((tid & 64) == 0);
        const uint64_t a = sExact[tid], b = sExact[ixj];
        const bool keepHi = ((tid < ixj) == d64);
        uint64_t val = (keepHi ? (a > b) : (a < b)) ? a : b;
        auto wstep = [&](int j, bool dir) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, val, j);
            const bool kh = (((lane & j) == 0) == dir);
            val = (kh ? (val > o) : (val < o)) ? val : o;
        };
        wstep(16, d64); wstep(8, d64); wstep(4, d64); wstep(2, d64); wstep(1, d64);
        sExact[tid] = val;
    }
    __syncthreads();
    {
        const int ixj = tid ^ 64;
        const bool d128 = ((tid & 128) == 0);
        const uint64_t a = sExact[tid], b = sExact[ixj];
        const bool keepHi = ((tid < ixj) == d128);
        sExact[tid] = (keepHi ? (a > b) : (a < b)) ? a : b;
    }
    __syncthreads();
    {
        const int ixj = tid ^ 32;
        const bool d128 = ((tid & 128) == 0);
        const uint64_t a = sExact[tid], b = sExact[ixj];
        const bool keepHi = ((tid < ixj) == d128);
        uint64_t val = (keepHi ? (a > b) : (a < b)) ? a : b;
        auto wstep = [&](int j, bool dir) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, val, j);
            const bool kh = (((lane & j) == 0) == dir);
            val = (kh ? (val > o) : (val < o)) ? val : o;
        };
        wstep(16, d128); wstep(8, d128); wstep(4, d128); wstep(2, d128); wstep(1, d128);
        sExact[tid] = val;
    }
    __syncthreads();
    if (tid < 128) {
        const uint64_t a = sExact[tid], b = sExact[tid + 128];
        if (a < b) { sExact[tid] = b; sExact[tid + 128] = a; }
    }
    __syncthreads();
    if (tid < 128) {
        const int ixj = tid ^ 64;
        const uint64_t a = sExact[tid], b = sExact[ixj];
        sExact[tid] = ((tid < ixj) ? (a > b) : (a < b)) ? a : b;
    }
    __syncthreads();
    if (tid < 128) {
        const int ixj = tid ^ 32;
        const uint64_t a = sExact[tid], b = sExact[ixj];
        uint64_t val = ((tid < ixj) ? (a > b) : (a < b)) ? a : b;
        auto wstep = [&](int j) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, val, j);
            val = (((lane & j) == 0) ? (val > o) : (val < o)) ? val : o;
        };
        wstep(16); wstep(8); wstep(4); wstep(2); wstep(1);
        sExact[tid] = val;
    }
    __syncthreads();

    // Output 63 exact FP16 candidates in slots 0..62, and the exact mathematical upper bound
    // on EVERY non-returned token on this rank (max(sGlobalPruned, exact[63])) in slot 63 (token = -3)!
    if (tid < 63) {
        const uint64_t kv = sExact[tid];
        BoundedHeadCandidate res = (kv != 0ull)
            ? BoundedHeadCandidate{UnpackBoundedUbVal(kv), UnpackBoundedUbTok(kv)}
            : BoundedHeadCandidate{-1e30f, -1};
        outTop64[row * 64 + tid] = res;
    } else if (tid == 63) {
        const uint64_t k63 = sExact[63];
        const float sc63 = (k63 != 0ull) ? UnpackBoundedUbVal(k63) : -1e30f;
        const float rankUb = fmaxf(sGlobalPruned, sc63);
        outTop64[row * 64 + 63] = { rankUb, isfinite(rankUb) ? -3 : -2 };
    }
#endif
}

static BoundedHeadPack GetOrPackBoundedHead(const Data &weight, int vocab, int device) {
    if (!weight.cudaData || vocab < 64 || device < 0 || device >= 8) return {};
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t tiles = (size_t(vocab) + 7) / 8;
    const size_t qBytes = align256(tiles * 32 * 32 * sizeof(uint4));
    const size_t scaleBytes = align256(tiles * 32 * 8 * sizeof(half));
    const size_t errorBytes = align256(size_t(vocab) * sizeof(float));
    const size_t totalBytes = qBytes + scaleBytes + errorBytes + align256(sizeof(BoundedHeadScratch));
    auto view = [&](void *storage) {
        auto *base = static_cast<uint8_t *>(storage);
        return BoundedHeadPack{
            reinterpret_cast<uint4 *>(base), reinterpret_cast<half *>(base + qBytes),
            reinterpret_cast<float *>(base + qBytes + scaleBytes),
            reinterpret_cast<BoundedHeadScratch *>(base + qBytes + scaleBytes + errorBytes)};
    };
    const Sm70WeightPackKey key{Sm70PackKind::Head, device, {&weight}, {vocab}};
    void *buffer = GetSm70WeightPack(key, totalBytes, [&](void *dst, cudaStream_t stream) {
        auto out = view(dst);
        if (cudaMemsetAsync(out.scratch, 0, sizeof(BoundedHeadScratch), stream) != cudaSuccess) return false;
        PackBoundedHeadQ8Kernel<<<tiles, 256, 0, stream>>>(
            static_cast<const half *>(weight.cudaData), out.qPack, out.scPack, out.errNorm, vocab);
        cudaFuncSetAttribute(Qwen4BoundedHeadStage1Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return cudaGetLastError() == cudaSuccess;
    });
    return buffer ? view(buffer) : BoundedHeadPack{};
}

__global__ __launch_bounds__(32)
void Sm70BroadcastProposalTokensKernel(
        int anchor,
        const int32_t * __restrict__ tokensOnRoot,
        int32_t * __restrict__ dstRoot,
        Sm70HyperMixPeerBuffers sent,
        int slots) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x;
    Sm70HyperMixPeerBuffer *const wsSelf = sent.self;
    const int seq = LoadGlobalCgS32(&wsSelf->propSeq) + 1;
    const int page = seq & 3;
    int val = 0;
    if (tid == 0) val = anchor;
    else if (tid <= slots) val = tokensOnRoot[tid - 1];
    if (tid <= slots) dstRoot[tid] = val;
    const uint4 v0 = make_uint4(
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 0),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 1),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 2),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 3));
    const uint4 v1 = make_uint4(
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 4),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 5),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 6),
        __shfl_sync(0xffffffffu, static_cast<uint32_t>(val), 7));
    if (tid < sent.worldSize - 1) {
        Sm70HyperMixPeerBuffer *peer = (tid == 0) ? sent.p0 : ((tid == 1) ? sent.p1 : sent.p2);
        StoreGlobalWtU4(&peer->propSent[page][0], v0);
        StoreGlobalWtU4(&peer->propSent[page][1], v1);
    }
    if (tid == 0) StoreGlobalCgS32(&wsSelf->propSeq, seq);
#endif
}

__global__ __launch_bounds__(32)
void Sm70RecvProposalTokensKernel(
        int32_t * __restrict__ dstPeer,
        Sm70HyperMixPeerBuffers sent,
        int slots) {
#if QWEN4_LOCAL_FUSION_IMAGE
    const int tid = threadIdx.x;
    Sm70HyperMixPeerBuffer *const wsSelf = sent.self;
    const int seq = LoadGlobalCgS32(&wsSelf->propSeq) + 1;
    const int page = seq & 3;
    const uint4 kSent = make_uint4(kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32, kSm70HyperMixSentU32);
    if (tid < 2) {
        uint4 *slot = &wsSelf->propSent[page][tid];
        uint4 v;
        do { v = LoadGlobalCvU4(slot); } while (IsHyperMixSentU4(v));
        StoreGlobalCgU4(slot, kSent);
        const int base = tid * 4;
        if (base + 0 <= slots) dstPeer[base + 0] = static_cast<int32_t>(v.x);
        if (base + 1 <= slots) dstPeer[base + 1] = static_cast<int32_t>(v.y);
        if (base + 2 <= slots) dstPeer[base + 2] = static_cast<int32_t>(v.z);
        if (base + 3 <= slots) dstPeer[base + 3] = static_cast<int32_t>(v.w);
    }
    __syncwarp();
    if (tid == 0) StoreGlobalCgS32(&wsSelf->propSeq, seq);
#endif
}

} // namespace

bool TrySyncPeerProposals(
        int deviceId,
        int tpRank,
        int anchorToken,
        const void *tokensCudaOnRoot,
        void *dstTokensCuda,
        int slots) {
    if (!DecodeFusion::Current().hasLocalKernels() || tpRank < 0 || tpRank >= 4 ||
        !dstTokensCuda || slots < 1 || slots > 7) {
        return false;
    }
    if (tpRank == 0 && !tokensCudaOnRoot) return false;
    Sm70HyperMixPeerBuffers sent{};
    if (!GetSm70HyperMixPeerBuffers(deviceId, sent) || tpRank >= sent.worldSize || sent.rank != tpRank) return false;
    cudaStream_t stream = cudaStreamPerThread;
    if (tpRank == 0) {
        Sm70BroadcastProposalTokensKernel<<<1, 32, 0, stream>>>(
            anchorToken,
            static_cast<const int32_t *>(tokensCudaOnRoot),
            static_cast<int32_t *>(dstTokensCuda),
            sent, slots);
    } else {
        Sm70RecvProposalTokensKernel<<<1, 32, 0, stream>>>(
            static_cast<int32_t *>(dstTokensCuda),
            sent, slots);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool IsBoundedHeadEnabled() {
    static const bool enabled = []() {
        const char *value = std::getenv("FASTLLM_QWEN4_BOUNDED_HEAD");
        // An explicit 0 must override an older launcher's SM70 setting.
        if (!value) value = std::getenv("FASTLLM_SM70_BOUNDED_HEAD");
        return value && std::atoi(value) != 0;
    }();
    return enabled;
}

void PrewarmBoundedHead(const Data &weight, int deviceId) {
    if (!IsBoundedHeadEnabled()) return;
    if (!DecodeFusion::Current().hasLocalKernels()) return;
    if (weight.dataDevice != CUDA || weight.dataType != FLOAT16 || !weight.cudaData ||
        weight.dims.size() != 2 || weight.dims[1] != 2048) return;
    GetOrPackBoundedHead(weight, weight.dims[0], deviceId);
}

bool TryBoundedExactHeadTopK(
        const Data &hidden,
        const Data &weight,
        void *outCandidates,
        int rows,
        int vocabShard,
        int certK,
        int deviceId) {
    if (!IsBoundedHeadEnabled()) return false;
    // Once wider GEMMs are enabled, do not rescan the head in eight-row tiles.
    if (PreferWideVerifyGemm(rows)) return false;
    if (!DecodeFusion::Current().hasLocalKernels()) return false;
    if (!outCandidates || rows < 1 || (rows > 8 && FastllmCudaRuntimeArch() != 120) || vocabShard < 128 || certK < 1 || certK > 64) return false;
    if (hidden.dataDevice != CUDA || hidden.dataType != FLOAT32 || !hidden.cudaData ||
        weight.dataDevice != CUDA || weight.dataType != FLOAT16 || !weight.cudaData ||
        weight.dims.size() != 2 || weight.dims[0] != vocabShard || weight.dims[1] != 2048 ||
        hidden.dims.empty() || hidden.dims.back() != 2048 ||
        hidden.Count(0) != uint64_t(rows) * 2048) return false;
    const auto *xPtr = static_cast<const float *>(hidden.cudaData);
    const auto *wPtr = static_cast<const half *>(weight.cudaData);
    if ((uintptr_t(xPtr) & 15) || (uintptr_t(wPtr) & 15)) return false;
    const auto pack = GetOrPackBoundedHead(weight, vocabShard, deviceId);
    if (!pack.qPack) return false;
    cudaStream_t stream = cudaStreamPerThread;
    const int tiles = (rows + 7) / 8;
    auto *scratch = tiles > 1 ? VerifyTiles<BoundedHeadScratch>(deviceId, tiles) : pack.scratch;
    if (!scratch) return false;
    Qwen4BoundedHeadStage1Kernel<<<dim3(tiles, 160), 256, 0, stream>>>(
        xPtr, pack.qPack, pack.scPack, pack.errNorm, scratch, rows, vocabShard);
    Qwen4BoundedHeadStage2Kernel<<<rows * 16, 256, 0, stream>>>(
        xPtr, wPtr, scratch, static_cast<BoundedHeadCandidate *>(outCandidates), rows, vocabShard);
    return cudaPeekAtLastError() == cudaSuccess;
}

void PreparePeerDecodeWorkspace(int deviceId) {
    if (!DecodeFusion::Current().hasLocalKernels()) return;
    GetSm70PackStream(deviceId);
    GetSm70W2Scratch(deviceId);
    GetSm70HyperMixWorkspace(deviceId);
    Sm70HyperMixPeerBuffers sentPeers{};
    GetSm70HyperMixPeerBuffers(deviceId, sentPeers);
}

void PreparePeerHyperMixWeights(
        int deviceId,
        bool usePeerShard,
        const Data &downWeight,
        const Data &upWeight,
        const Data *injectWeight,
        const Data *outProjWeight) {
    if (!DecodeFusion::Current().hasLocalKernels()) return;
    if (downWeight.dataType == FP8_E4M3 && FastllmCudaRuntimeArch() == 75) {
        for (auto *w : {&downWeight, &upWeight, injectWeight, outProjWeight}) {
            if (w && w->dataType == FP8_E4M3 && w->dataDevice == CUDA && w->cudaData &&
                w->dataDeviceIds == std::vector<int>{deviceId} && !w->scales.empty())
                FastllmCudaBlockFp8Scales(const_cast<Data &>(*w));
        }
        return;
    }
    if (downWeight.dataDevice != CUDA || downWeight.dataType != FLOAT16 || !downWeight.cudaData ||
        upWeight.dataDevice != CUDA || upWeight.dataType != FLOAT16 || !upWeight.cudaData) {
        return;
    }
    int rank = 0;
    int worldSize = 1;
    if (usePeerShard) {
        Sm70HyperMixPeerBuffers sentPeers{};
        if (!GetSm70HyperMixPeerBuffers(deviceId, sentPeers)) return;
        rank = sentPeers.rank;
        worldSize = sentPeers.worldSize;
    }
    if (worldSize != 1 || FastllmCudaRuntimeArch() != 89 || !injectWeight ||
        !GetAdaHcMix(deviceId, downWeight, upWeight)) {
        GetOrPackSm70HyperMixDown(deviceId, rank, worldSize, downWeight);
        GetOrPackSm70HyperMixUp(deviceId, rank, worldSize, upWeight);
    }
    if (injectWeight && injectWeight->dataDevice == CUDA && injectWeight->dataType == FLOAT16 &&
        injectWeight->cudaData) {
        GetOrPackSm70HyperMixInject(deviceId, rank, worldSize, *injectWeight);
    }
    if (outProjWeight && outProjWeight->dataDevice == CUDA &&
        (outProjWeight->dataType == FLOAT16 || outProjWeight->dataType == FP8_E4M3) &&
        outProjWeight->cudaData && outProjWeight->dims.size() == 2 && outProjWeight->dims[0] == 2048) {
        const int k = outProjWeight->dims[1];
        if (!UseDirectTp2OutputProjection(worldSize, k)) {
            bool compact = false;
            GetOrPackSm70HyperMixOutProj(deviceId, *outProjWeight, k, worldSize == 1 ? &compact : nullptr);
        }
    }
}

void PreparePeerMoeWeights(
        int deviceId,
        const Data &routerWeight,
        const Data &sharedGateUpWeight,
        const Data &sharedDownWeight) {
    if (!DecodeFusion::Current().hasLocalKernels()) return;
    if (FastllmCudaRuntimeArch() == 75 && sharedGateUpWeight.dataType == FP8_E4M3 && sharedDownWeight.dataType == FP8_E4M3 &&
        sharedDownWeight.dims.size() == 2 && sharedDownWeight.dims[0] == 2048 &&
        sharedDownWeight.dims[1] == 256 && sharedGateUpWeight.dims == std::vector<int>({512, 2048})) {
        if (routerWeight.dataType == FLOAT16 && routerWeight.dims == std::vector<int>({256, 2048}) &&
            routerWeight.dataDeviceIds == std::vector<int>{deviceId})
            GetOrPackSm70RouterOrShared(deviceId, true, 256, routerWeight);
        PackSm75Fp8Projection(sharedGateUpWeight, deviceId, Sm70PackKind::SharedGateUp);
        PackSm75Fp8Projection(sharedDownWeight, deviceId, Sm70PackKind::SharedDown);
        return;
    }
    if (routerWeight.dataDevice != CUDA || routerWeight.dataType != FLOAT16 || !routerWeight.cudaData ||
        routerWeight.dims.size() != 2 || routerWeight.dims[0] != 256 || routerWeight.dims[1] != 2048 ||
        sharedGateUpWeight.dataDevice != CUDA || sharedGateUpWeight.dataType != FLOAT16 || !sharedGateUpWeight.cudaData ||
        sharedGateUpWeight.dims.size() != 2 || sharedGateUpWeight.dims[1] != 2048 ||
        sharedDownWeight.dataDevice != CUDA || sharedDownWeight.dataType != FLOAT16 || !sharedDownWeight.cudaData ||
        sharedDownWeight.dims.size() != 2 || sharedDownWeight.dims[0] != 2048) {
        return;
    }
    const int inter = sharedDownWeight.dims[1];
    if ((inter != 128 && inter != 256 && inter != 512) || sharedGateUpWeight.dims[0] != 2 * inter) return;
    GetOrPackSm70RouterOrShared(deviceId, true, inter, routerWeight);
    GetOrPackSm70RouterOrShared(deviceId, false, inter, sharedGateUpWeight);
    GetOrPackSm70SharedDown(deviceId, inter, sharedDownWeight);
}

void PreparePeerProjectionWeights(
        int deviceId,
        const Data *const *weights,
        int count) {
    if (!DecodeFusion::Current().hasLocalKernels() || !weights || count < 2 || count > 4) return;
    int widths[4] = {0, 0, 0, 0};
    int colOffsets[5] = {0, 0, 0, 0, 0};
    int colOffset = 0;
    for (int i = 0; i < count; ++i) {
        const Data *w = weights[i];
        if (!w || w->dataDevice != CUDA || (w->dataType != FLOAT16 && w->dataType != FP8_E4M3) || !w->cudaData ||
            w->multiDeviceData || w->dims.size() != 2 || w->dims[1] != 2048 ||
            w->dims[0] <= 0 || (w->dims[0] % 8) != 0 ||
            (reinterpret_cast<uintptr_t>(w->cudaData) & 15) != 0 ||
            (!w->dataDeviceIds.empty() && w->dataDeviceIds[0] != deviceId)) {
            return;
        }
        widths[i] = w->dims[0];
        colOffsets[i] = colOffset;
        colOffset += w->dims[0];
    }
    for (int i = count; i <= 4; ++i) colOffsets[i] = colOffset;
    if ((colOffset % 16) != 0) return;
    GetOrPackSm70MultiLinear4(deviceId, weights, count, widths, colOffsets, colOffset);
}

} // namespace fastllm::qwen4

#undef QWEN4_GDN_PRECONVOLVED
#undef QWEN4_VERIFY_MMA
#undef QWEN4_LOCAL_FUSION_IMAGE
