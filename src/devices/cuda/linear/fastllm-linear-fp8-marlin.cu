/*
 * Weight-only FP8 Marlin (W8A16) for FastLLM dense Linear on SM75+.
 *
 * Matches vLLM MarlinFP8ScaledMMLinearKernel:
 *   apply_fp8_marlin_linear -> ops.marlin_gemm(b_q_type=float8_e4m3fn)
 *
 * Launch uses dense Marlin (fastllm-marlin-fp8-dense.cu).
 */

#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "fastllm-cublas-prefill.cuh"
#include "devices/cuda/fastllm-cuda-fp8.h"
#include "fastllm-fp8-marlin-gemv.cuh"
#include "fastllm-fp8-fused-primitives.cuh"
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
#include "fastllm-verify-qkv.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <map>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

void FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(
    fastllm::Data &weight, const fastllm::Data &bias, int k);

namespace {

constexpr int FP8_MARLIN_WORKSPACE_IDX = 3;
constexpr int FP8_MARLIN_SCALES_HALF_IDX = 1;
constexpr int FP8_GROUP_SIZE = 128;

// Own only the auxiliary block-32 BF16 layouts introduced here. Legacy FP8
// layouts use different slots and keep their existing lifetime management.
struct BFloatFp8Auxiliary {
    int device = -1;
    void *packed = nullptr, *scales = nullptr, *locks = nullptr, *dequantized = nullptr;
    size_t dequantizedBytes = 0;
    void *verifyPanel = nullptr;
};
struct BFloatFp8AuxiliaryRegistry {
    std::mutex mutex;
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    // The allocation and its auxiliary slots move together during MultiCuda placement.
    struct ScaleInfo { int device; bool exact; uint32_t *packed = nullptr; void *panels = nullptr; };
    std::map<const void *, ScaleInfo> mxfp8Scales;
#endif
    std::map<const fastllm::Data *, std::shared_ptr<fastllm::Data>> routerBFloat16;
    std::map<const fastllm::Data *, std::shared_ptr<fastllm::Data>> hcSplit;
    std::map<const fastllm::Data *, BFloatFp8Auxiliary> weights;
    std::map<int, size_t> dequantizedBytes;
    std::map<const fastllm::Data *, std::map<std::tuple<bool, int, int>,
        std::shared_ptr<fastllm::Data>>> intermediateShards;
    std::map<const fastllm::Data *, std::map<std::pair<int, int>, std::shared_ptr<fastllm::Data>>> rowShards;
};
BFloatFp8AuxiliaryRegistry &BFloatFp8Registry() {
    static auto *registry = new BFloatFp8AuxiliaryRegistry;
    return *registry;
}

// Data invalidation hooks visit owners with at least seven auxiliary slots.
// Cached slices may be created before the source ever runs a GEMM, so every
// cache must mark its owner rather than relying on Marlin preparation.
void MarkAuxiliaryOwner(fastllm::Data &weight) {
    if (weight.extraCudaData.size() < 7) weight.extraCudaData.resize(7, nullptr);
}

constexpr int FP8_MARLIN_CONVERT_MAX_M = 8;

static bool Fp8MarlinEnvFlagDefaultEnabled(const char *name, bool defaultValue) {
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return defaultValue;
    }
    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 &&
           std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

// Runtime gate only: SM75+ uses dense FP8 Marlin; SM70/60 still compile
// (device stubs under __CUDA_ARCH__ < 750) and fall back to GEMV here. SM120
// and SM121 use CUTLASS FP8 prefill kernels that require the original row-major
// weights, so do not destructively repack them during warmup by default.
static bool Fp8MarlinDeviceSupported(int &runtimeArch) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return false;
    }
    int arch = major * 10 + minor;
    runtimeArch = arch;
    bool defaultEnabled = true;
#if defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
    defaultEnabled = defaultEnabled && arch != 120;
#endif
#if defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121)
    defaultEnabled = defaultEnabled && arch != 121;
#endif
    return arch >= 75 &&
           Fp8MarlinEnvFlagDefaultEnabled("FASTLLM_CUDA_FP8_MARLIN", defaultEnabled);
#endif
}

static bool Fp8MarlinShouldPreserveRowMajorForTriton(int arch) {
#if defined(_WIN32) || defined(USE_ROCM)
    (void)arch;
    return false;
#else
    if (arch != 89) {
        return false;
    }
    const char *globalEnv = std::getenv("FASTLLM_CUDA_TRITON");
    if (globalEnv != nullptr && globalEnv[0] != '\0') {
        return Fp8MarlinEnvFlagDefaultEnabled(
                   "FASTLLM_CUDA_TRITON", false) &&
               Fp8MarlinEnvFlagDefaultEnabled(
                   "FASTLLM_CUDA_TRITON_LINEAR_FP8", true);
    }
    return Fp8MarlinEnvFlagDefaultEnabled(
        "FASTLLM_CUDA_TRITON_LINEAR_FP8", false);
#endif
}

constexpr int FP8_PREFILL_MIN_ROWS = 1024;
constexpr int FP8_PREFILL_SMALL_WORKSPACE_MIN_ROWS = 1536;

static bool Fp8PrefillMatrixSupported(int sizeN, int sizeK) {
    // Small matrices remain launch-bound and can still favour Marlin at large M.
    return sizeN >= 1024 && sizeK >= 1024;
}

static bool Fp8PrefillEnabled() {
    static const bool enabled = Fp8MarlinEnvFlagDefaultEnabled(
        "FASTLLM_CUDA_FP8_PREFILL_CUBLAS", true);
    return enabled;
}

static bool Fp8UseMultiRowGemv(int arch, int rows, int sizeN, int sizeK) {
    if ((arch != 80 && arch != 86) || rows < 2 || rows > 3) return false;
    // SM86 measurements favor GEMV at 2-3 tokens on wide expansion matrices.
    // Down/narrow projections and >=4 rows retain Marlin GEMM by default.
    return sizeN >= 16384 && sizeK >= 4096 && sizeK <= sizeN / 2;
}

using fastllm_cuda_prefill::State;
using fastllm_cuda_prefill::CheckCuda;
using fastllm_cuda_prefill::CheckCublas;

#include "fastllm-fp8-prefill-dequant.cuh"

static bool Fp8PrefillCublas(State *state,
        const half *input, const uint32_t *weight, const half *scales,
        half *output, int rows, int sizeN, int sizeK) {
    if (state == nullptr || rows < FP8_PREFILL_MIN_ROWS) return false;
    cudaStreamCaptureStatus capture;
    CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    const int chunkN = int(std::min(size_t(sizeN),
        state->capacity / (size_t(sizeK) * sizeof(half))) / 64 * 64);
    if (chunkN < 1024) return false;
    // Full-matrix and >=64 MiB sliced scans cross Marlin around M=960; 1024
    // retains a margin across SM75 shapes. 32 MiB slices have regressions at
    // M=1024, so use 1536 there. Smaller unmeasured slices stay on Marlin.
    if (chunkN < sizeN && state->capacity < 64ULL * 1024 * 1024 &&
        (state->capacity < 32ULL * 1024 * 1024 ||
         rows < FP8_PREFILL_SMALL_WORKSPACE_MIN_ROWS)) {
        return false;
    }
    std::lock_guard<std::mutex> guard(state->mutex);
    // Order quantized prefill submissions to the dedicated cuBLAS handle.
    // Shared attention scratch also relies on the existing worker stream order.
    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, state->completed, 0));
    fastllm_cuda_prefill::SetPointerMode(state, CUBLAS_POINTER_MODE_HOST);
    const half alpha = __float2half_rn(1), beta = __float2half_rn(0);
    for (int offset = 0; offset < sizeN; offset += chunkN) {
        const int count = std::min(chunkN, sizeN - offset);
        Fp8PrefillDequantKernel<<<dim3(count / 64, (sizeK + 255) / 256), 256, 0, cudaStreamPerThread>>>(
            weight, scales, state->scratch, sizeN, sizeK, offset);
        CheckCuda(cudaPeekAtLastError());
        // FP16 accumulation is intentional for the measured SM75 speedup.
        // Dequantized weights match Marlin, but GEMM results are not bitwise equal.
        CheckCublas(cublasGemmEx(state->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            count, rows, sizeK, &alpha, state->scratch, CUDA_R_16F, sizeK,
            input, CUDA_R_16F, sizeK, &beta, output + offset, CUDA_R_16F, sizeN,
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CheckCuda(cudaEventRecord(state->completed, cudaStreamPerThread));
    if (!state->fp8Logged) {
        int device = 0;
        CheckCuda(cudaGetDevice(&device));
        std::fprintf(stderr,
            "[FP8 prefill cuBLAS] GPU %d: active, rows=%d N=%d K=%d; capacity=%zu.\n",
            device, rows, sizeN, sizeK, state->capacity);
        state->fp8Logged = true;
    }
    return true;
}

static bool HasFp8MarlinOnDevice(const fastllm::Data &weight) {
    return (int)weight.extraCudaData.size() > FP8_MARLIN_WORKSPACE_IDX &&
           weight.cudaData != nullptr &&
           weight.extraCudaData[FP8_MARLIN_WORKSPACE_IDX] != nullptr &&
           (int)weight.extraCudaHalfData.size() > FP8_MARLIN_SCALES_HALF_IDX &&
           weight.extraCudaHalfData[FP8_MARLIN_SCALES_HALF_IDX] != nullptr;
}

__global__ void FastllmFp8PackToGptqKernel(const uint8_t *__restrict__ weight,
                                           uint32_t *__restrict__ qweight,
                                           int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int packs = k / 4;
    int total = packs * n;
    if (idx >= total) return;
    int pack = idx / n;
    int out = idx - pack * n;
    const uint8_t *row = weight + (size_t)out * k + (size_t)pack * 4;
    qweight[(size_t)pack * n + out] = *reinterpret_cast<const uint32_t *>(row);
}

__device__ __forceinline__ void FastllmFp8MarlinDequantX4(
        uint32_t q, half2 &h01, half2 &h23) {
    uint32_t q01 = ((q & 0x000000FFu) << 8) | ((q & 0x0000FF00u) << 16);
    uint32_t q23 = ((q & 0x00FF0000u) >> 8) | (q & 0xFF000000u);
    uint32_t o01 = (q01 & 0x80008000u) | ((q01 & 0x7F007F00u) >> 1);
    uint32_t o23 = (q23 & 0x80008000u) | ((q23 & 0x7F007F00u) >> 1);
    h01 = *reinterpret_cast<const half2 *>(&o01);
    h23 = *reinterpret_cast<const half2 *>(&o23);
}

// Batch-one GEMV over the in-place Marlin weight layout. A block owns the eight
// outputs encoded by one storage warp; its compute warps split the K-scale
// groups and consume packed words in storage order. This keeps weight reads
// fully coalesced and exposes enough warps for narrow output matrices without
// using Marlin GEMM or retaining a second copy of the original FP8 weights.
__global__ void FastllmFp8MarlinLayoutGemvKernel(
        const half *__restrict__ input,
        const uint32_t *__restrict__ weight,
        const float *__restrict__ scales,
        const half *__restrict__ bias,
        half *__restrict__ output,
        int sizeN, int sizeK) {
    constexpr int kWarpsPerBlock = 8;
    __shared__ float partial[kWarpsPerBlock][8];

    const int computeWarp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int storageWarp = blockIdx.x & 7;
    const int nTile = blockIdx.x >> 3;
    const int word = storageWarp * 32 + lane;
    const int rowPair = lane >> 3;
    const int slot = lane & 7;
    const int outLocal =
        (slot >> 1) * 16 + storageWarp + (slot & 1) * 8;
    const int out = nTile * 64 + outLocal;
    const int nTiles = sizeN >> 6;
    const int scaleCols = sizeK >> 7;

    float acc = 0.0f;
    for (int group = computeWarp; group < scaleCols;
         group += kWarpsPerBlock) {
        float groupAcc = 0.0f;
        const size_t tileStride = (size_t)nTiles * 256;
        size_t offset =
            ((size_t)(group * 8) * nTiles + nTile) * 256 + word;
#pragma unroll
        for (int tile = 0; tile < 8; tile++) {
            half2 w01, w23;
            FastllmFp8MarlinDequantX4(weight[offset], w01, w23);
            offset += tileStride;

            const int in = group * 128 + tile * 16 + rowPair * 2;
            const half2 a01 = __halves2half2(input[in], input[in + 8]);
            const half2 a23 = __halves2half2(input[in + 1], input[in + 9]);
            const half2 sum =
                __hadd2(__hmul2(a01, w01), __hmul2(a23, w23));
            groupAcc += __half2float(__low2half(sum)) +
                        __half2float(__high2half(sum));
        }
        acc += groupAcc *
               (scales[(size_t)(nTile >> 1) * scaleCols + group] * 256.0f);
    }

    // Four lanes, spaced by eight, cover the 16 K values for one output in
    // each tile. Reduce those lanes while keeping the eight outputs per warp.
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    if (lane < 8) {
        partial[computeWarp][lane] = acc;
    }
    __syncthreads();

    if (computeWarp == 0 && lane < 8) {
        float value = partial[0][lane];
#pragma unroll
        for (int warp = 1; warp < kWarpsPerBlock; warp++) {
            value += partial[warp][lane];
        }
        if (bias != nullptr) value += __half2float(bias[out]);
        output[out] = __float2half_rn(value);
    }
}

static void BuildFp8MarlinPermutedScales(const fastllm::Data &weight, int m, int k,
                                         std::vector<half> &outScales) {
    const int blockM = weight.blockM;
    const int blockK = weight.blockK;
    const int ms = (m + blockM - 1) / blockM;
    const int numGroups = m / FP8_GROUP_SIZE;
    const float expBias = exp2f(8.0f);

    std::vector<float> groupN((size_t)numGroups * k);
    for (int g = 0; g < numGroups; g++) {
        for (int out = 0; out < k; out++) {
            int nBlock = out / blockK;
            float s = weight.scales[(size_t)nBlock * ms + g];
            groupN[(size_t)g * k + out] = s * expBias;
        }
    }

    const int scalePerm[64] = {
        0, 8, 16, 24, 32, 40, 48, 56,
        1, 9, 17, 25, 33, 41, 49, 57,
        2, 10, 18, 26, 34, 42, 50, 58,
        3, 11, 19, 27, 35, 43, 51, 59,
        4, 12, 20, 28, 36, 44, 52, 60,
        5, 13, 21, 29, 37, 45, 53, 61,
        6, 14, 22, 30, 38, 46, 54, 62,
        7, 15, 23, 31, 39, 47, 55, 63
    };
    outScales.resize(groupN.size());
    for (size_t base = 0; base < groupN.size(); base += 64) {
        for (int i = 0; i < 64; i++) {
            outScales[base + i] = (half)groupN[base + scalePerm[i]];
        }
    }
}

static std::mutex &Fp8MarlinPrepareMutex() {
    int device = -1;
    cudaGetDevice(&device);
    static std::mutex registryMutex;
    static std::map<int, std::mutex> deviceMutexes;
    std::lock_guard<std::mutex> registryLock(registryMutex);
    return deviceMutexes[device];
}

static bool EnsureFp8MarlinOnDevice(fastllm::Data &weight, int m, int k) {
    // TP shards own distinct device allocations. Serialize preparation on
    // each device while letting independent GPU repacks proceed together.
    std::lock_guard<std::mutex> lock(Fp8MarlinPrepareMutex());
    if (HasFp8MarlinOnDevice(weight)) return true;
    if (weight.cudaData == nullptr ||
        weight.blockM != FP8_GROUP_SIZE || weight.blockK != FP8_GROUP_SIZE ||
        m % FP8_GROUP_SIZE != 0 || k % 64 != 0 || m % 64 != 0 ||
        weight.scales.empty()) {
        return false;
    }

    FastllmCudaClearThreadError();
    std::vector<half> hostScales;
    BuildFp8MarlinPermutedScales(weight, m, k, hostScales);
    // Long-lived auxiliary data must not pin oversized pooled temporaries.
    half *marlinScales = (half *)FastllmCudaDirectMalloc(hostScales.size() * sizeof(half));
    if (marlinScales == nullptr || FastllmCudaGetThreadError()) {
        if (marlinScales != nullptr) FastllmCudaDirectFree(marlinScales);
        FastllmCudaClearThreadError();
        return false;
    }
    FastllmCudaCopyFromHostToDevice(marlinScales, hostScales.data(),
                                  hostScales.size() * sizeof(half));

    int sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int workspaceInts = std::max(1, sms * 4);
    // These locks live as long as the weight. Do not pin a much larger idle
    // temporary from the small-buffer pool for a roughly 1 KiB allocation.
    int *workspace = (int *)FastllmCudaDirectMalloc((size_t)workspaceInts * sizeof(int));
    if (workspace == nullptr || FastllmCudaGetThreadError()) {
        if (workspace != nullptr) FastllmCudaDirectFree(workspace);
        FastllmCudaDirectFree(marlinScales);
        FastllmCudaClearThreadError();
        return false;
    }
    FastllmCudaMemset0(workspace, (size_t)workspaceInts * sizeof(int));

    // The Marlin FP8 layout has exactly the same byte size as the source FP8
    // matrix. Model weights normally come from a large CUDA weight slab, so
    // releasing one source pointer after allocating a second persistent copy
    // cannot return the slab while its neighbouring weights are still alive.
    // Repack back into the source allocation instead and keep a single weight
    // copy resident. The temporary GPTQ layout is only needed during warmup.
    size_t qweightCount = (size_t)(m / 4) * k;
    size_t qweightBytes = qweightCount * sizeof(uint32_t);
    uint32_t *stdQWeight = (uint32_t *)FastllmCudaMalloc(qweightBytes);
    if (stdQWeight == nullptr || FastllmCudaGetThreadError()) {
        if (stdQWeight) FastllmCudaFree(stdQWeight);
        FastllmCudaDirectFree(workspace);
        FastllmCudaDirectFree(marlinScales);
        FastllmCudaClearThreadError();
        return false;
    }

    int threads = 256;
    int blocks = (int)((qweightCount + threads - 1) / threads);
    FastllmFp8PackToGptqKernel<<<blocks, threads>>>(
        (const uint8_t *)weight.cudaData, stdQWeight, k, m);
    bool repacked = cudaPeekAtLastError() == cudaSuccess &&
                    FastllmCudaGptqMarlinRepackBits(
                        stdQWeight, (uint32_t *)weight.cudaData, m, k, 8);
    cudaError_t syncState = cudaStreamSynchronize(cudaStreamPerThread);
    // This buffer is conversion-only. Returning it to the reusable pool would
    // intentionally retain up to 300 MB of idle big buffers per device.
    FastllmCudaForceFree(stdQWeight);
    if (!repacked || syncState != cudaSuccess) {
        FastllmCudaDirectFree(workspace);
        FastllmCudaDirectFree(marlinScales);
        if (syncState != cudaSuccess) {
            printf("Error: FP8 Marlin in-place repack failed: %s.\n",
                   cudaGetErrorString(syncState));
            throw("fp8 marlin repack error");
        }
        return false;
    }

    if ((int)weight.extraCudaData.size() <= FP8_MARLIN_WORKSPACE_IDX) {
        weight.extraCudaData.resize(FP8_MARLIN_WORKSPACE_IDX + 1, nullptr);
    }
    weight.extraCudaData[FP8_MARLIN_WORKSPACE_IDX] = (void *)workspace;
    if ((int)weight.extraCudaHalfData.size() <= FP8_MARLIN_SCALES_HALF_IDX) {
        weight.extraCudaHalfData.resize(FP8_MARLIN_SCALES_HALF_IDX + 1, nullptr);
    }
    weight.extraCudaHalfData[FP8_MARLIN_SCALES_HALF_IDX] = (void *)marlinScales;

    FastllmCudaClearThreadError();
    return true;
}

}  // namespace

bool FastllmCudaDequantFp8MarlinForCublas(fastllm::Data &weight, void *destination) {
    if (weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.dims.size() != 2 || !destination || !HasFp8MarlinOnDevice(weight) ||
        weight.blockM != 128 || weight.blockK != 128 ||
        weight.dims[0] % 64 || weight.dims[1] % 128) return false;
    Fp8PrefillDequantKernel<<<dim3(weight.dims[0] / 64, (weight.dims[1] + 255) / 256),
                              256, 0, cudaStreamPerThread>>>(
        static_cast<const uint32_t *>(weight.cudaData),
        static_cast<const half *>(weight.extraCudaHalfData[FP8_MARLIN_SCALES_HALF_IDX]),
        static_cast<half *>(destination), weight.dims[0], weight.dims[1], 0);
    return true;
}

extern "C" bool FastllmCudaHasFp8MarlinLayout(
        const fastllm::Data &weight) {
    return HasFp8MarlinOnDevice(weight);
}

extern "C" bool FastllmCudaPrepareFp8MarlinLayout(fastllm::Data &weight) {
    int arch = 0, device = -1;
    if (!Fp8MarlinDeviceSupported(arch) ||
        weight.dataType != fastllm::DataType::FP8_E4M3 || weight.dims.size() != 2 ||
        weight.multiDeviceData || weight.isFake || !weight.cudaData ||
        weight.dataDevice != fastllm::DataDevice::CUDA || weight.dataDeviceIds.size() != 1 ||
        weight.blockM != FP8_GROUP_SIZE || weight.blockK != FP8_GROUP_SIZE ||
        weight.dims[0] <= 0 || weight.dims[1] <= 0 || weight.dims[0] % 64 ||
        weight.dims[1] % FP8_GROUP_SIZE ||
        cudaGetDevice(&device) != cudaSuccess || device != weight.dataDeviceIds[0]) return false;
    if (HasFp8MarlinOnDevice(weight)) return true;
    // Keep the same native/Triton architecture preferences as the dispatcher.
    if (Fp8MarlinShouldPreserveRowMajorForTriton(arch)) return false;
#if defined(FASTLLM_ENABLE_DEEPGEMM_FP8_SM90)
    if (arch == 90 && weight.dims[0] % 128 == 0) return false;
#endif
    fastllm::Data emptyBias;
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weight, emptyBias, weight.dims[0]);
    return EnsureFp8MarlinOnDevice(weight, weight.dims[1], weight.dims[0]);
}

extern "C" bool FastllmCudaPrepareFp8MarlinWideLinear(fastllm::Data &weight) {
    // Turing stores 256 times the E4M3 block scale in half. Keep other scales
    // in their original layout for BF16 Linear.
    if (FastllmCudaRuntimeArch() != 75 || weight.dims.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0 ||
        weight.scales.size() != ((size_t(weight.dims[0]) + FP8_GROUP_SIZE - 1) / FP8_GROUP_SIZE) *
                                ((size_t(weight.dims[1]) + FP8_GROUP_SIZE - 1) / FP8_GROUP_SIZE) ||
        !std::all_of(weight.scales.begin(), weight.scales.end(), [](float scale) {
            return scale == 0 || (scale >= 0x1p-22f && scale <= 65504.0f / 256);
        })) return false;
    return FastllmCudaPrepareFp8MarlinLayout(weight);
}

// Turing Marlin stores its result in half. Scale each activation row by an exact
// power of two so both the GEMM input and the unrounded residual fit that store.
// Restore the exponent directly into BF16, before the residual convolution.
template<class T>
static __global__ void PackWideMarlinRows(const T *src, half *packed, int *shifts,
                                         int cols, int targetExponent) {
    const T *row = src + size_t(blockIdx.x) * cols;
    float peak = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        peak = fmaxf(peak, fabsf(float(row[i])));
    __shared__ float maxima[8];
    const int lane = threadIdx.x & 31;
    for (int delta = 16; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
    if (lane == 0) maxima[threadIdx.x >> 5] = peak;
    __syncthreads();
    __shared__ int shift;
    if (threadIdx.x == 0) {
        float maximum = 0;
        for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, maxima[i]);
        shifts[blockIdx.x] = shift = maximum > 0 && isfinite(maximum)
            ? targetExponent - ilogbf(maximum) : 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        packed[size_t(blockIdx.x) * cols + i] = __float2half_rn(scalbnf(float(row[i]), shift));
}

static __global__ void RestoreWideMarlinRows(const half *src, const int *shifts,
                                            __nv_bfloat16 *dst, int rows, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    for (unsigned row = blockIdx.y; row < static_cast<unsigned>(rows); row += gridDim.y) {
        const size_t i = size_t(row) * cols + col;
        dst[i] = __float2bfloat16(scalbnf(__half2float(src[i]), -shifts[row]));
    }
}

// The eight-row draft uses the packed Marlin weights in place. Keep its
// power-of-two row protection but unpack each BF16 vector just once.
static __global__ void PackSm75DraftDown(const __nv_bfloat16 *src, half *dst,
                                        int *shifts, int target, unsigned *arrivals) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row == 0 && tid < 64) arrivals[tid] = 0;
    const int off = row * 6144 + tid * 4;
    float a[3][4], peak = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(src + off + 2048 * j));
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const unsigned word = t < 2 ? v.x : v.y;
            a[j][t] = __uint_as_float(t & 1 ? word & 0xffff0000u : word << 16);
            peak = fmaxf(peak, fabsf(a[j][t]));
        }
    }
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    __shared__ float maxima[16];
    if (!(tid & 31)) maxima[tid >> 5] = peak;
    __syncthreads();
    peak = maxima[tid & 15];
    for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const int shift = peak > 0 && isfinite(peak) ? target - ilogbf(peak) : 0;
    if (!tid) shifts[row] = shift;
    const float scale = __uint_as_float(unsigned(shift + 127) << 23);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        half h[4];
#pragma unroll
        for (int t = 0; t < 4; ++t)
            h[t] = __float2half_rn(shift >= -126 && shift <= 127 ? a[j][t] * scale : scalbnf(a[j][t], shift));
        uint2 bits;
        memcpy(&bits, h, sizeof(bits));
        *reinterpret_cast<uint2 *>(dst + off + 2048 * j) = bits;
    }
}

// The last split restores the row exponent directly into the residual's
// BF16 input. Using the original FP32 block scale also avoids half overflow.
static __global__ __launch_bounds__(128) void Sm75DraftDown(
        const half *x, const uint32_t *w, const float *scales, const int *shifts,
        float *scratch, unsigned *arrivals, __nv_bfloat16 *out) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, tile = blockIdx.x;
    const int split = blockIdx.y, tok[1] = {lane / 4};
    float sum[2][4] = {};
    for (int kb = split * 8 + warp; kb < split * 8 + 8; kb += 4) {
        float acc[2][1][4] = {};
        fastllm::fp8_fused::DotMarlinBlock128Half<half, 1, 2>(w, 32, tile / 2,
            (tile % 2) * 2, x, tok, 6144, kb, lane / 4, lane % 4, acc);
        const float scale = __ldg(scales + tile / 4 * 48 + kb) * 256.f;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[j][i] = fmaf(acc[j][0][i], scale, sum[j][i]);
    }
    __shared__ float4 part[2][4][32];
    __shared__ int last;
#pragma unroll
    for (int j = 0; j < 2; ++j) part[j][warp][lane] = {sum[j][0], sum[j][1], sum[j][2], sum[j][3]};
    __syncthreads();
    const int row = tid / 16, col = tid % 16;
    const int idx = tile * 256 + row * 32 + col;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float p = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            p += reinterpret_cast<const float *>(&part[j][k][(col & 7) * 4 + row / 2])[col / 8 * 2 + row % 2];
        scratch[split * 16384 + idx + j * 16] = p;
    }
    __syncthreads();
    if (!tid) {
        __threadfence();
        last = atomicAdd(arrivals + tile, 1) == 5;
        __threadfence();
    }
    __syncthreads();
    if (!last) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float f = 0.f;
#pragma unroll
        for (int k = 0; k < 6; ++k) f += scratch[k * 16384 + idx + 16 * j];
        out[row * 2048 + tile * 32 + col + j * 16] = __float2bfloat16_rn(scalbnf(f, -shifts[row]));
    }
}

extern "C" bool FastllmCudaMarlinFp8WideLinear(const fastllm::Data &input, fastllm::Data &weight,
                                              fastllm::Data &output) {
    using namespace fastllm;
    if (!HasFp8MarlinOnDevice(weight) || weight.dims.size() != 2 || input.dataDevice != CUDA ||
        !input.cudaData || input.dims.empty() ||
        (input.dataType != BFLOAT16 && input.dataType != FLOAT16) ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dims.back() != weight.dims[1] ||
        weight.scales.empty()) return false;
    const auto dense = [](const Data &data) {
        if (data.dims.empty() || data.strides.size() != data.dims.size() || data.strides.back() != 1) return false;
        for (size_t i = 1; i < data.dims.size(); ++i)
            if (data.strides[i - 1] != data.strides[i] * data.dims[i]) return false;
        return true;
    };
    if (!dense(input) || &input == &output) return false;
    const int inner = weight.dims[1], cols = weight.dims[0];
    const auto rowCount = input.Count(0) / inner;
    if (!rowCount || rowCount > std::numeric_limits<int>::max()) return false;
    const int rows = static_cast<int>(rowCount);
    auto dims = input.dims;
    dims.back() = cols;
    if ((output.isFake || output.cudaDataBorrowed) && (output.dims != dims || !output.cudaData)) return false;
    if ((output.cudaData || output.cpuData) && (output.dataDevice != CUDA ||
        output.dataDeviceIds != input.dataDeviceIds || output.unitSize != sizeof(half))) {
        if (output.isFake || output.cudaDataBorrowed) return false;
        output.FreeSpace();
    }
    output.dataDevice = CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = BFLOAT16;
    output.UpdateUnitSize();
    output.Resize(dims);
    if (!dense(output)) return false;
    output.Allocate(false);
    // 448 is the largest finite E4M3 value. Bound even a fully coherent dot
    // product, with headroom for Marlin's half-rounded weight scales.
    const float maxScale = *std::max_element(weight.scales.begin(), weight.scales.end());
    const int exponent = std::min(10, 13 - std::ilogb(std::max(1.0f, 448.0f * maxScale * inner)));
    if (rows == 8 && cols == 2048 && inner == 6144 && input.dataType == BFLOAT16 &&
        FastllmCudaRuntimeArch() == 75 && fp8_fused::Fp8FusedImageSupports() &&
        !(uintptr_t(input.cudaData) & 7) && weight.blockM == 128 && weight.blockK == 128) {
        auto *scales = FastllmCudaBlockFp8Scales(weight);
        auto *raw = scales ? static_cast<half *>(FastllmCudaMalloc(8 * inner * 2 + 6 * 16384 * 4 + 72 * 4)) : nullptr;
        if (raw) {
            auto *scratch = reinterpret_cast<float *>(raw + 8 * inner);
            auto *shifts = reinterpret_cast<int *>(scratch + 6 * 16384);
            auto *arrivals = reinterpret_cast<unsigned *>(shifts + 8);
            PackSm75DraftDown<<<8, 512, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData), raw, shifts, exponent, arrivals);
            Sm75DraftDown<<<dim3(64, 6), 128, 0, cudaStreamPerThread>>>(
                raw, static_cast<const uint32_t *>(weight.cudaData), scales, shifts, scratch, arrivals,
                static_cast<__nv_bfloat16 *>(output.cudaData));
            bool ok = cudaPeekAtLastError() == cudaSuccess;
            FastllmCudaFree(raw);
            return ok;
        }
    }
    size_t inCount = size_t(rows) * inner, outCount = size_t(rows) * cols;
    auto *x = static_cast<half *>(FastllmCudaMalloc((inCount + outCount) * sizeof(half) + rows * sizeof(int)));
    if (!x) return false;
    half *y = x + inCount;
    int *shifts = reinterpret_cast<int *>(y + outCount);
    if (input.dataType == BFLOAT16)
        PackWideMarlinRows<<<rows, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData), x, shifts, inner, exponent);
    else
        PackWideMarlinRows<<<rows, 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(input.cudaData), x, shifts, inner, exponent);
    bool ok = cudaPeekAtLastError() == cudaSuccess && FastllmCudaMarlinHalfFP8Gemm(x, static_cast<const uint32_t *>(weight.cudaData),
        weight.extraCudaHalfData[FP8_MARLIN_SCALES_HALF_IDX], y, rows, cols, inner, FP8_GROUP_SIZE,
        static_cast<int *>(weight.extraCudaData[FP8_MARLIN_WORKSPACE_IDX]));
    if (ok) {
        RestoreWideMarlinRows<<<dim3((cols + 255) / 256, std::min(rows, 65535)), 256, 0, cudaStreamPerThread>>>(
            y, shifts, static_cast<__nv_bfloat16 *>(output.cudaData), rows, cols);
        ok = cudaPeekAtLastError() == cudaSuccess;
    }
    FastllmCudaFree(x);
    return ok;
}

extern "C" bool FastllmCudaTryMarlinHalfMatMulFloatFP8E4M3(
        const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output, int n, int m, int k) {
    int arch = 0;
    if (!Fp8MarlinDeviceSupported(arch) || n < 1 ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != FP8_GROUP_SIZE || weight.blockK != FP8_GROUP_SIZE ||
        m % 64 != 0 || k % 64 != 0 || m % FP8_GROUP_SIZE != 0) {
        return false;
    }

#if defined(FASTLLM_ENABLE_DEEPGEMM_FP8_SM90)
    // DeepGEMM prefill and native GEMV share row-major weights on SM90.
    // Preserve fresh eligible weights; already packed weights still use Marlin.
    if (arch == 90 && k % 128 == 0 &&
        weight.scales.size() == (size_t)(m / 128) * (k / 128) &&
        !HasFp8MarlinOnDevice(weight)) {
        return false;
    }
#endif

    // Triton SM89 FP8 consumes row-major weights, while Marlin repacks cudaData
    // in place during warmup. Preserve fresh eligible weights so Triton remains
    // available; already packed weights continue using Marlin.
    if (bias.dims.empty() && !weight.scales.empty() &&
        !HasFp8MarlinOnDevice(weight) &&
        Fp8MarlinShouldPreserveRowMajorForTriton(arch)) {
        return false;
    }

    // Warm the dedicated handle before the KV budget is calibrated, even
    // though the small warmup GEMM itself still goes through Marlin/GEMV.
    // Decode avoids the state lookup and CUDA event operations entirely.
    auto *prefillState = Fp8PrefillMatrixSupported(k, m) &&
        (n >= FP8_PREFILL_MIN_ROWS || FastllmCudaGetNcclForceSync()) &&
        Fp8PrefillEnabled() ? fastllm_cuda_prefill::GetState(arch, true) : nullptr;

    // Keep small decode on the packed layout. Before conversion the caller can use the
    // original-layout GEMV directly; during synchronized warmup convert first
    // and use the coalesced GEMV above, avoiding a second CUDA module path.
    if (n == 1 || Fp8UseMultiRowGemv(arch, n, k, m)) {
        if (!HasFp8MarlinOnDevice(weight)) {
            if (!FastllmCudaGetNcclForceSync() ||
                !EnsureFp8MarlinOnDevice(weight, m, k)) {
                return false;
            }
        }

        half *cudaInput = (half *)FastllmCudaPrepareInput(input);
        half *cudaOutput = (half *)FastllmCudaPrepareOutput(output);
        auto *marlinWeight = (const uint32_t *)weight.cudaData;
        auto *cudaScales = (const float *)weight.extraCudaData[0];
        auto *cudaBias = bias.dims.empty()
            ? nullptr : (const half *)weight.extraCudaHalfData[0];
        if (n == 1) {
            FastllmFp8MarlinLayoutGemvKernel<<<k / 8, 256, 0, cudaStreamPerThread>>>(
                cudaInput, marlinWeight, cudaScales, cudaBias, cudaOutput, k, m);
        } else {
            if (n == 2) {
                fastllm_fp8_marlin::MultiRowGemv<2><<<k / 8, 256, 0, cudaStreamPerThread>>>(
                    cudaInput, marlinWeight, cudaScales, cudaBias, cudaOutput, k, m);
            } else {
                fastllm_fp8_marlin::MultiRowGemv<3><<<k / 8, 256, 0, cudaStreamPerThread>>>(
                    cudaInput, marlinWeight, cudaScales, cudaBias, cudaOutput, k, m);
            }
        }
        if (cudaPeekAtLastError() != cudaSuccess) {
            printf("Error: FP8 Marlin-layout GEMV launch failed (rows=%d).\n", n);
            throw("fp8 marlin-layout gemv error");
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (!HasFp8MarlinOnDevice(weight)) {
        // Convert during warmup (NCCL force-sync) on small M only.
        // Microbench / pre-NCCL also has force-sync default true.
        if (n > FP8_MARLIN_CONVERT_MAX_M || !FastllmCudaGetNcclForceSync()) {
            return false;
        }
        if (!EnsureFp8MarlinOnDevice(weight, m, k)) {
            return false;
        }
    }

    if (arch == 75 && n == 8 && m == 2048 && k == 2048 && bias.dims.empty() &&
        FastllmCudaGraphIsCapturingFast()) {
        auto *w = &weight;
        auto *y = &output;
        if (fastllm::TryFastllmCudaFp8MultiLinear(input, &w, &y, 1)) return true;
    }

    half *cudaInput = (half *)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *)FastllmCudaPrepareOutput(output);
    auto *marlinWeight = (const uint32_t *)weight.cudaData;
    auto *workspace = (int *)weight.extraCudaData[FP8_MARLIN_WORKSPACE_IDX];
    auto *marlinScales = (const half *)weight.extraCudaHalfData[FP8_MARLIN_SCALES_HALF_IDX];

    bool ok = Fp8PrefillCublas(prefillState, cudaInput, marlinWeight,
                              marlinScales, cudaOutput, n, k, m);
    if (!ok) {
        ok = FastllmCudaMarlinHalfFP8Gemm(
            cudaInput, marlinWeight, marlinScales, cudaOutput,
            n, k, m, FP8_GROUP_SIZE, workspace);
    }

    if (!ok) {
        printf("Error: FP8 Marlin GEMM failed after the CUDA weight was repacked in place.\n");
        throw("fp8 marlin gemm error");
    }

    if (ok && bias.dims.size() > 0 &&
        !weight.extraCudaHalfData.empty() &&
        weight.extraCudaHalfData[0] != nullptr) {
        FastllmCudaBiasKernel<<<n, 256>>>(cudaOutput, (half *)weight.extraCudaHalfData[0], k);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return ok;
}


// Numerical eligibility does not depend on warmup or allocation state. The
// BF16 GEMV fallback also consumes the original BF16 activation if packing is
// temporarily unavailable during capture. Keep other scale formats unchanged.
extern "C" bool FastllmCudaCanUseMarlinBFloat16FP8(const fastllm::Data &weight,
        int rows, int inner, int columns) {
    int arch = 0;
    if (!Fp8MarlinDeviceSupported(arch) || arch < 80 || rows < 2 || rows > 8 ||
        weight.dataType != fastllm::DataType::FP8_E4M3 || weight.IsRepacked || weight.isFake ||
        weight.blockM != 32 || weight.blockK != 32 || inner <= 0 || columns <= 0 ||
        inner % 64 || columns % 64 || (columns % 128 && inner % 128) ||
        weight.dims != std::vector<int>{columns, inner} || HasFp8MarlinOnDevice(weight)) return false;
    if (weight.extraCudaData.size() > 6 && weight.extraCudaData[4]) return true;
    if (weight.scales.size() != (size_t)(columns / 32) * (inner / 32)) return false;
    for (float scale : weight.scales) {
        int exponent = 0;
        if (std::frexp(scale, &exponent) != 0.5f || exponent < -118 || exponent > 120) return false;
    }
    return true;
}

// Auxiliary packed copy: preserve the row-major source for generic GEMV and
// cuBLAS fallback, unlike the pre-existing destructive FP16/group-128 path.
extern "C" bool FastllmCudaPrepareMarlinBFloat16FP8(fastllm::Data &weight,
        int rows, int inner, int columns) {
    constexpr int packedIndex = 4, scalesIndex = 5, locksIndex = 6;
    int arch = 0;
    if (!Fp8MarlinDeviceSupported(arch) || arch < 80 || rows < 1 ||
        weight.dataType != fastllm::DataType::FP8_E4M3 || weight.IsRepacked || weight.isFake ||
        weight.blockM != 32 || weight.blockK != 32 ||
        inner <= 0 || columns <= 0 || inner % 64 || columns % 64 ||
        (columns % 128 && inner % 128) || !weight.cudaData ||
        HasFp8MarlinOnDevice(weight)) return false;
    if (weight.extraCudaData.size() <= locksIndex || !weight.extraCudaData[packedIndex]) {
        cudaStreamCaptureStatus capture;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) return false;
        const int groups = inner / 32;
        if (weight.scales.size() != (size_t)(columns / 32) * groups) return false;
        std::vector<uint8_t> exponents(weight.scales.size());
        for (size_t i = 0; i < exponents.size(); ++i) {
            int exponent = 0;
            const float mantissa = std::frexp(weight.scales[i], &exponent);
            // Only lossless E8M0 scales are eligible. Other scales retain the
            // generic FP32-scale implementation and the original weight bytes.
            if (mantissa != 0.5f || exponent < -118 || exponent > 120) return false;
            exponents[i] = uint8_t(exponent - 1 + 127);
        }
        std::vector<uint8_t> scales((size_t)columns * groups);
        constexpr int processPerm[4] = {0, 2, 1, 3};
        for (size_t i = 0; i < scales.size(); ++i) {
            int pos = int(i & 63);
            int after = (pos & ~3) + processPerm[pos & 3];
            size_t flat = (i & ~size_t(63)) + (after >> 3) + 8 * (after & 7);
            size_t group = flat / columns, row = flat % columns;
            scales[i] = exponents[(row / 32) * groups + group];
        }
        int device = 0, sms = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        const size_t bytes = (size_t)inner * columns;
        auto *packed = (uint32_t *)FastllmCudaDirectMalloc(bytes);
        auto *deviceScales = (uint8_t *)FastllmCudaDirectMalloc(scales.size());
        auto *locks = (int *)FastllmCudaDirectMalloc((size_t)std::max(1, sms * 4) * sizeof(int));
        auto *temporary = (uint32_t *)FastllmCudaMalloc(bytes);
        bool ok = packed && deviceScales && locks && temporary && !FastllmCudaGetThreadError();
        if (ok) {
            FastllmCudaCopyFromHostToDevice(deviceScales, scales.data(), scales.size());
            FastllmCudaMemset0(locks, (size_t)std::max(1, sms * 4) * sizeof(int));
            FastllmFp8PackToGptqKernel<<<(bytes / 4 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                (const uint8_t *)weight.cudaData, temporary, columns, inner);
            ok = cudaPeekAtLastError() == cudaSuccess &&
                FastllmCudaGptqMarlinRepackBits(temporary, packed, inner, columns, 8);
            ok = cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && ok;
        }
        if (temporary) FastllmCudaForceFree(temporary);
        if (!ok) {
            if (packed) FastllmCudaDirectFree(packed);
            if (deviceScales) FastllmCudaDirectFree(deviceScales);
            if (locks) FastllmCudaDirectFree(locks);
            FastllmCudaClearThreadError();
            return false;
        }
        void *verifyPanel = nullptr;
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (arch == 103 && sms == 148 && columns == fastllm_verify_qkv::Columns && inner == fastllm_verify_qkv::Inner)
            verifyPanel = fastllm_verify_qkv::Prepare(packed);
#endif
        if (weight.extraCudaData.size() <= locksIndex)
            weight.extraCudaData.resize(locksIndex + 1, nullptr);
        weight.extraCudaData[packedIndex] = packed;
        weight.extraCudaData[scalesIndex] = deviceScales;
        weight.extraCudaData[locksIndex] = locks;
        auto &registry = BFloatFp8Registry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.weights[&weight] = {device, packed, deviceScales, locks, nullptr, 0, verifyPanel};
    }
    return true;
}

static bool TryMarlinBFloat16MatMulFP8E4M3(
        const void *input, fastllm::Data &weight, void *output,
        int rows, int inner, int columns, bool floatOutput) {
    constexpr int packedIndex = 4, scalesIndex = 5, locksIndex = 6;
    if (!FastllmCudaPrepareMarlinBFloat16FP8(weight, rows, inner, columns)) return false;
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    if (!floatOutput && rows == fastllm_verify_qkv::Rows && columns == fastllm_verify_qkv::Columns &&
        inner == fastllm_verify_qkv::Inner) {
        auto &registry = BFloatFp8Registry();
        void *panel = nullptr;
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            auto it = registry.weights.find(&weight);
            if (it != registry.weights.end()) panel = it->second.verifyPanel;
        }
        if (panel && fastllm_verify_qkv::Run(input, panel, weight.extraCudaData[scalesIndex], output)) return true;
    }
#endif
    if (floatOutput) return FastllmCudaMarlinBFloat16MXFP8GemmToFloat(input,
        (const uint32_t *)weight.extraCudaData[packedIndex],
        (const uint8_t *)weight.extraCudaData[scalesIndex], (float *)output,
        rows, columns, inner, (int *)weight.extraCudaData[locksIndex]);
    return FastllmCudaMarlinBFloat16MXFP8Gemm(input,
        (const uint32_t *)weight.extraCudaData[packedIndex],
        (const uint8_t *)weight.extraCudaData[scalesIndex], output,
        rows, columns, inner, (int *)weight.extraCudaData[locksIndex]);
}


extern "C" bool FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(
        const void *input, fastllm::Data &weight, void *output,
        int rows, int inner, int columns) {
    return TryMarlinBFloat16MatMulFP8E4M3(input, weight, output, rows, inner, columns, false);
}

extern "C" bool FastllmCudaTryMarlinBFloat16MatMulFP8E4M3ToFloat(
        const void *input, fastllm::Data &weight, float *output,
        int rows, int inner, int columns) {
    if (rows < 1 || rows > 8) return false;
    return TryMarlinBFloat16MatMulFP8E4M3(input, weight, output, rows, inner, columns, true);
}

fastllm::Data *FastllmCudaFP8RowShard(fastllm::Data &weight, int start, int count) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (weight.dataType != DataType::FP8_E4M3 || weight.isFake || weight.IsRepacked ||
        weight.multiDeviceData || weight.dataDevice != DataDevice::CUDA ||
        weight.dataDeviceIds != std::vector<int>{device} || !weight.cudaData ||
        weight.dims.size() != 2 || weight.dims[1] <= 0 || weight.blockK <= 0 || weight.blockM <= 0 ||
        start < 0 || count <= 0 || start > weight.dims[0] - count ||
        start % weight.blockK || count % weight.blockK ||
        HasFp8MarlinOnDevice(weight)) return nullptr;
    auto &registry = BFloatFp8Registry();
    const auto key = std::make_pair(start, count);
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto owner = registry.rowShards.find(&weight);
        if (owner != registry.rowShards.end()) {
            auto found = owner->second.find(key);
            if (found != owner->second.end()) return found->second.get();
        }
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    const int groups = (weight.dims[1] - 1) / weight.blockM + 1;
    const size_t firstScale = size_t(start / weight.blockK) * groups;
    const size_t scaleCount = size_t(count / weight.blockK) * groups;
    if (firstScale > weight.scales.size() || scaleCount > weight.scales.size() - firstScale)
        return nullptr;
    auto shard = std::make_shared<Data>(DataType::FP8_E4M3, std::vector<int>{count, weight.dims[1]});
    shard->blockM = weight.blockM;
    shard->blockK = weight.blockK;
    shard->scales.assign(weight.scales.begin() + firstScale, weight.scales.begin() + firstScale + scaleCount);
    shard->dataDevice = DataDevice::CUDA;
    shard->dataDeviceIds = {device};
    shard->Allocate(false);
    if (!FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(shard->cudaData,
            (const uint8_t *)weight.cudaData + size_t(start) * weight.dims[1], shard->GetBytes()))
        throw std::runtime_error("FP8 output-channel shard copy failed.");
    // Publish only after the immutable copy is available to other streams.
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        throw std::runtime_error("FP8 output-channel shard synchronization failed.");
    Data *result;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        MarkAuxiliaryOwner(weight);
        result = registry.rowShards[&weight].emplace(key, shard).first->second.get();
    }
    return result;
}

// Immutable intermediate-TP slices. Both forms share the same zero padding,
// so the paired-row activation feeds the column slice without a pack kernel.
static fastllm::Data *FP8IntermediateShard(fastllm::Data &weight,
                                         int start, int count, bool pairedRows) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (weight.dataType != DataType::FP8_E4M3 || weight.isFake || weight.IsRepacked ||
        weight.multiDeviceData || weight.dataDevice != DataDevice::CUDA ||
        weight.dataDeviceIds != std::vector<int>{device} || !weight.cudaData ||
        weight.dims.size() != 2 || weight.blockM != 32 || weight.blockK != 32 ||
        weight.dims[0] <= 0 || weight.dims[1] <= 0 ||
        weight.dims[0] % 32 || weight.dims[1] % 32 ||
        start < 0 || count <= 0 || start % 32 || count % 32 ||
        HasFp8MarlinOnDevice(weight)) return nullptr;
    const int channels = pairedRows ? weight.dims[0] / 2 : weight.dims[1];
    if ((pairedRows && weight.dims[0] % 64) || start > channels - count) return nullptr;
    int arch = 0;
    if (!Fp8MarlinDeviceSupported(arch) || arch < 80) return nullptr;
    const auto key = std::make_tuple(pairedRows, start, count);
    auto &registry = BFloatFp8Registry();
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto owner = registry.intermediateShards.find(&weight);
        if (owner != registry.intermediateShards.end()) {
            auto found = owner->second.find(key);
            if (found != owner->second.end()) return found->second.get();
        }
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    const int padded = (count + 63) / 64 * 64;
    const int rows = pairedRows ? 2 * padded : weight.dims[0];
    const int inner = pairedRows ? weight.dims[1] : padded;
    const int oldGroups = weight.dims[1] / 32, groups = inner / 32;
    if (weight.scales.size() != size_t(weight.dims[0] / 32) * oldGroups) return nullptr;
    auto shard = std::make_shared<Data>(DataType::FP8_E4M3, std::vector<int>{rows, inner});
    shard->blockM = shard->blockK = 32;
    shard->scales.assign(size_t(rows / 32) * groups, 1.0f);
    if (pairedRows) {
        for (int half = 0; half < 2; ++half) {
            const size_t src = size_t((half * channels + start) / 32) * oldGroups;
            const size_t dst = size_t(half * padded / 32) * groups;
            std::copy_n(weight.scales.begin() + src, size_t(count / 32) * groups,
                        shard->scales.begin() + dst);
        }
    } else {
        for (int row = 0; row < rows / 32; ++row)
            std::copy_n(weight.scales.begin() + size_t(row) * oldGroups + start / 32,
                        count / 32, shard->scales.begin() + size_t(row) * groups);
    }
    shard->dataDevice = DataDevice::CUDA;
    shard->dataDeviceIds = {device};
    shard->Allocate(false);
    bool ok = cudaMemsetAsync(shard->cudaData, 0, shard->GetBytes(), cudaStreamPerThread) == cudaSuccess;
    if (pairedRows) {
        for (int half = 0; half < 2; ++half)
            ok = (cudaMemcpyAsync((uint8_t *)shard->cudaData + size_t(half) * padded * inner,
                (const uint8_t *)weight.cudaData + size_t(half * channels + start) * inner,
                size_t(count) * inner, cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess) && ok;
    } else {
        ok = (cudaMemcpy2DAsync(shard->cudaData, inner,
            (const uint8_t *)weight.cudaData + start, weight.dims[1], count, rows,
            cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess) && ok;
    }
    // Publish only once both bytes and scale metadata are ready on all streams.
    ok = (cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess) && ok;
    if (!ok) throw std::runtime_error("FP8 intermediate shard copy failed.");
    Data *result;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        MarkAuxiliaryOwner(weight);
        result = registry.intermediateShards[&weight].emplace(key, shard).first->second.get();
    }
    return result;
}

fastllm::Data *FastllmCudaFP8PairedRowShard(fastllm::Data &weight, int start, int count) {
    return FP8IntermediateShard(weight, start, count, true);
}

fastllm::Data *FastllmCudaFP8ColumnShard(fastllm::Data &weight, int start, int count) {
    return FP8IntermediateShard(weight, start, count, false);
}

#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
namespace {
__global__ void PackHcSplitWeight(const float *source, __nv_bfloat16 *planes, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = source[i];
    const auto high = __float2bfloat16_rn(value);
    planes[i] = high;
    planes[count + i] = __float2bfloat16_rn(value - __bfloat162float(high));
}
}
#endif

fastllm::Data *FastllmCudaHcSplitWeight(fastllm::Data &weight) {
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    using namespace fastllm;
    if (weight.isFake || weight.multiDeviceData || weight.dataType != FLOAT32 ||
        weight.dataDevice != CUDA || !weight.cudaData || weight.Count(0) != 24 * 20480 ||
        weight.dataDeviceIds.size() != 1 || weight.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        FastllmCudaRuntimeArch() != 103) return nullptr;
    auto &registry = BFloatFp8Registry();
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto found = registry.hcSplit.find(&weight);
        if (found != registry.hcSplit.end()) return found->second.get();
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    auto packed = std::make_shared<Data>(BFLOAT16, std::vector<int>{48, 20480});
    packed->ToDevice(CUDA, weight.dataDeviceIds, false);
    packed->Allocate(false);
    const int count = 24 * 20480;
    PackHcSplitWeight<<<(count+255)/256, 256, 0, cudaStreamPerThread>>>(
        (const float *)weight.cudaData, (__nv_bfloat16 *)packed->cudaData, count);
    checkCudaErrors("Pack mHC weight", cudaStreamSynchronize(cudaStreamPerThread));
    std::lock_guard<std::mutex> lock(registry.mutex);
    MarkAuxiliaryOwner(weight);
    return registry.hcSplit.emplace(&weight, packed).first->second.get();
#else
    return nullptr;
#endif
}

fastllm::Data *FastllmCudaExactRouterBFloat16Weight(fastllm::Data &weight) {
    using namespace fastllm;
    if (weight.isFake || weight.multiDeviceData || weight.dataType != DataType::FLOAT32 ||
        weight.dataDevice != DataDevice::CUDA || !weight.cudaData ||
        weight.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
        weight.dims.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0) return nullptr;
    auto &registry = BFloatFp8Registry();
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto found = registry.routerBFloat16.find(&weight);
        if (found != registry.routerBFloat16.end()) return found->second.get();
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    auto compact = std::make_shared<Data>();
    if (!FastllmCudaTryCompactBFloat16Weight(weight, *compact)) compact.reset();
    Data *result;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        MarkAuxiliaryOwner(weight);
        result = registry.routerBFloat16.emplace(&weight, compact).first->second.get();
    }
    return result;
}

#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
bool FastllmCudaPreparePerChannelW8A16SM90(fastllm::Data &weight);
#endif
bool FastllmCudaPreparePerChannelW8A16(fastllm::Data &weight) {
#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
    return FastllmCudaPreparePerChannelW8A16SM90(weight);
#else
    return false;
#endif
}

#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
void FastllmCudaRegisterMxfp8Scales(fastllm::Data &weight, void *allocation) {
    const bool exact = std::all_of(weight.scales.begin(), weight.scales.end(), [](float value) {
        int exponent;
        return std::frexp(value, &exponent) == 0.5f && exponent >= -126 && exponent <= 128;
    });
    const int device = FastllmCudaGetDevice();
    auto &registry = BFloatFp8Registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    MarkAuxiliaryOwner(weight);
    registry.mxfp8Scales.emplace(allocation, BFloatFp8AuxiliaryRegistry::ScaleInfo{device, exact});
}

bool FastllmCudaHasExactMxfp8Scales(const void *allocation, int device) {
    auto &registry = BFloatFp8Registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.mxfp8Scales.find(allocation);
    return it != registry.mxfp8Scales.end() && it->second.device == device && it->second.exact;
}

// A group of 128 output features consumes one contiguous 16 KiB weight panel per K step.
static __global__ void PackV41OutputPanels(const uint4 *weights, uint4 *panels) {
    const int tile = blockIdx.x, lane = threadIdx.x;
    constexpr int k = 8192, panel = 128, vec = panel / sizeof(uint4);
    const int baseRow = tile / (k / panel) * panel, kVec = tile % (k / panel) * vec;
    for (int i = lane; i < panel * vec; i += blockDim.x) {
        panels[tile * panel * vec + i] = weights[(baseRow + i / vec) * (k / sizeof(uint4)) + kVec + i % vec];
    }
}

void *FastllmCudaV41OutputPanels(fastllm::Data &w, int device) {
    if (w.dims != std::vector<int>{5120, 8192} || FastllmCudaGraphIsCapturing()) return nullptr;
    auto &registry = BFloatFp8Registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.mxfp8Scales.find(w.extraCudaData[0]);
    if (it == registry.mxfp8Scales.end() || it->second.device != device || !it->second.exact) return nullptr;
    if (it->second.panels) return it->second.panels;
    uint4 *panels = nullptr;
    if (cudaMalloc(&panels, size_t(5120) * 8192) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    PackV41OutputPanels<<<(5120 / 128) * (8192 / 128), 256, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(w.cudaData), panels);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaFree(panels);
        return nullptr;
    }
    return it->second.panels = panels;
}

// TMA addresses scale words by [K128, output row]. Repeat a checkpoint
// scale across its 32 output rows once, while preserving the original layout.
const uint32_t *FastllmCudaBlock32PackedScales(fastllm::Data &w, int device, bool capturing) {
    auto &registry = BFloatFp8Registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto found = registry.mxfp8Scales.find(w.extraCudaData[0]);
    if (found == registry.mxfp8Scales.end() || found->second.device != device || !found->second.exact)
        return nullptr;
    auto &entry = found->second;
    if (entry.packed || capturing) return entry.packed;
    const int n = w.dims[0], groups = w.dims[1] / 128;
    std::vector<uint32_t> packed(size_t(n) * groups);
    for (int g = 0; g < groups; ++g) {
        for (int row = 0; row < n; row += 32) {
            uint32_t word = 0;
            for (int j = 0; j < 4; ++j) {
                uint32_t bits;
                memcpy(&bits, &w.scales[(size_t(row / 32) * groups + g) * 4 + j], sizeof(bits));
                word |= ((bits >> 23) & 255u) << (8 * j);
            }
            std::fill_n(packed.data() + size_t(g) * n + row, 32, word);
        }
    }
    uint32_t *ptr = nullptr;
    if (cudaMalloc(&ptr, packed.size() * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    const auto status = cudaMemcpy(ptr, packed.data(), packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) { cudaFree(ptr); throw std::runtime_error(cudaGetErrorString(status)); }
    entry.packed = ptr;
    return ptr;
}
#else
bool FastllmCudaMxfp8SwaQkv(void *, const void *, const float *, float, const fastllm::Data &,
                            const float *, void *, int, const float *, float, void *, bool) { return false; }
const float *FastllmCudaVerifyMxfp8Scales(const fastllm::Data &, int, int, int) {
    return nullptr;
}
#endif

bool FastllmCudaMxfp8SwaQkv(void *hidden, const void *branch, const float *gamma, float eps,
                            const fastllm::Data &weight, const float *scales, void *output, int rows,
                            const float *positions, float theta, void *rotary) {
    return FastllmCudaMxfp8SwaQkv(hidden, branch, gamma, eps, weight, scales, output, rows,
                                  positions, theta, rotary, false);
}

extern "C" void FastllmCudaReleaseBFloat16FP8Auxiliary(fastllm::Data &weight) {
    if (weight.isFake) return;
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    if (weight.dataType == fastllm::FP8_E4M3 && weight.extraCudaData.size() > FastllmCompactMxfp8Slot &&
        weight.extraCudaData[FastllmCompactMxfp8Slot]) {
        checkCudaErrors("Release compact MXFP8 scales", cudaFree(weight.extraCudaData[FastllmCompactMxfp8Slot]));
        weight.extraCudaData[FastllmCompactMxfp8Slot] = nullptr;
    }
#endif
#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
    FastllmCudaReleasePerChannelW8A16(weight);
#endif
    auto &registry = BFloatFp8Registry();
    BFloatFp8Auxiliary owned;
    void *rowScales = nullptr, *blockScales = nullptr;
    void *panelWeight = nullptr;
    std::shared_ptr<fastllm::Data> routerBFloat16, hcSplit;
    std::map<std::pair<int, int>, std::shared_ptr<fastllm::Data>> shards;
    std::map<std::tuple<bool, int, int>, std::shared_ptr<fastllm::Data>> intermediateShards;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (!weight.extraCudaData.empty()) {
            auto scale = registry.mxfp8Scales.find(weight.extraCudaData[0]);
            if (scale != registry.mxfp8Scales.end()) {
                owned.device = scale->second.device;
                rowScales = weight.extraCudaData[0];
                blockScales = scale->second.packed;
                panelWeight = scale->second.panels;
                weight.extraCudaData[0] = nullptr;
                registry.mxfp8Scales.erase(scale);
            }
        }
#endif
        auto hcIt = registry.hcSplit.find(&weight);
        if (hcIt != registry.hcSplit.end()) {
            hcSplit = std::move(hcIt->second);
            registry.hcSplit.erase(hcIt);
        }
        auto routerIt = registry.routerBFloat16.find(&weight);
        if (routerIt != registry.routerBFloat16.end()) {
            routerBFloat16 = std::move(routerIt->second);
            registry.routerBFloat16.erase(routerIt);
        }
        auto tpIt = registry.intermediateShards.find(&weight);
        if (tpIt != registry.intermediateShards.end()) {
            intermediateShards = std::move(tpIt->second);
            registry.intermediateShards.erase(tpIt);
        }
        auto sliceIt = registry.rowShards.find(&weight);
        if (sliceIt != registry.rowShards.end()) {
            shards = std::move(sliceIt->second);
            registry.rowShards.erase(sliceIt);
        }
        auto it = registry.weights.find(&weight);
        if (it != registry.weights.end()) {
            owned = it->second;
            registry.dequantizedBytes[owned.device] -= owned.dequantizedBytes;
            registry.weights.erase(it);
        }
    }
    // Data destruction can reenter this registry. Release outside its mutex.
    shards.clear();
    intermediateShards.clear();
    routerBFloat16.reset();
    if (owned.device < 0) return;
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(owned.device);
    if (panelWeight) checkCudaErrors("Release MXFP8 output panels", cudaFree(panelWeight));
    if (blockScales) checkCudaErrors("Release MXFP8 block scales", cudaFree(blockScales));
    if (rowScales) checkCudaErrors("Release MXFP8 weight scales", cudaFree(rowScales));
    if (owned.verifyPanel) FastllmCudaDirectFree(owned.verifyPanel);
    void *pointers[] = {owned.packed, owned.scales, owned.locks, owned.dequantized};
    for (int i = 0; i < 4; ++i) {
        if (pointers[i]) FastllmCudaDirectFree(pointers[i]);
        if (weight.extraCudaData.size() > size_t(i + 4) && weight.extraCudaData[i + 4] == pointers[i])
            weight.extraCudaData[i + 4] = nullptr;
    }
    FastllmCudaSetDevice(previous);
}

extern "C" void FastllmCudaCacheBFloat16FP8Weight(fastllm::Data &weight,
                                                const void *dequantized, size_t bytes) {
    // The large-M cuBLAS path can reuse an exact BF16 materialization. Bound
    // the cache, retain KV headroom, and never allocate while capturing a graph.
    constexpr size_t maxWeight = size_t(64) << 20, maxDevice = size_t(4) << 30;
    if (!dequantized || !bytes || bytes > maxWeight || weight.isFake ||
        weight.extraCudaData.size() < 7 || !weight.extraCudaData[4] ||
        (weight.extraCudaData.size() > 7 && weight.extraCudaData[7]) ||
        FastllmCudaGraphIsCapturingFast()) return;
    auto &registry = BFloatFp8Registry();
    const int device = FastllmCudaGetDevice();
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.weights.find(&weight);
        if (it == registry.weights.end() || it->second.device != device ||
            it->second.dequantizedBytes || registry.dequantizedBytes[device] + bytes > maxDevice) return;
        it->second.dequantizedBytes = bytes;
        registry.dequantizedBytes[device] += bytes;
    }
    size_t available = 0, total = 0;
    void *cached = nullptr;
    bool ok = cudaMemGetInfo(&available, &total) == cudaSuccess &&
        available >= bytes + (size_t(8) << 30) &&
        FastllmCudaTryDirectMalloc(&cached, bytes) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS;
    if (ok) {
        ok = cudaMemcpyAsync(cached, dequantized, bytes, cudaMemcpyDeviceToDevice,
                             cudaStreamPerThread) == cudaSuccess;
        // Publish only after the copy completes, also permitting later use on
        // another stream. This executes once during eager warmup, never replay.
        ok = cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && ok;
    }
    if (!ok) {
        if (cached) FastllmCudaDirectFree(cached);
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.dequantizedBytes[device] -= bytes;
        registry.weights.at(&weight).dequantizedBytes = 0;
        return;
    }
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto &owned = registry.weights.at(&weight);
        owned.dequantized = cached;
        owned.dequantizedBytes = bytes;
        if (weight.extraCudaData.size() <= 7) weight.extraCudaData.resize(8, nullptr);
        weight.extraCudaData[7] = cached;
    }
}
