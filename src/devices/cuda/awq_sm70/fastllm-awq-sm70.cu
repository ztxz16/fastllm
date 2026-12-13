//
// SM70 (V100) quantized A16 GEMM bridge over ported TurboMind s884 kernels.
//
// The integration follows 1Cat-vLLM's csrc/sm70_turbomind adapter, but is
// rewritten to use raw CUDA pointers instead of torch::Tensor so it can be
// driven directly from FastLLM's INT4_GROUP, FP8_E4M3, and NVFP4_BLOCK_16
// weights. See the provenance links in the top-level README files.
//

#include "devices/cuda/fastllm-awq-sm70.cuh"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#include "fastllm.h"
#include "utils/utils.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>

#include "src/turbomind/core/data_type.h"
#include "src/turbomind/kernels/gemm/arch.h"
#include "src/turbomind/kernels/gemm/cast.h"
#include "src/turbomind/kernels/gemm/convert.h"
#include "src/turbomind/kernels/gemm/gemm.h"
#include "src/turbomind/kernels/gemm/arch/config_sm70_s884.h"
#include "src/turbomind/kernels/gemm/kernel_impl.h"
#include "src/turbomind/kernels/gemm/matrix_ptr.h"
#include "src/turbomind/kernels/gemm/types.h"
#include "src/turbomind/kernels/gemm/utils.h"
#include "fastllm-cuda.cuh"

namespace fastllm {
namespace awq_sm70 {

namespace tm = turbomind::gemm;

namespace {

constexpr int kFp8GroupSize = 128;
constexpr int kPackedOutputAlignment = 32;
constexpr int kNvfp4GroupSize = 16;

struct Handle {
    void *tmWeight = nullptr;   // device, uint4 packed
    void *tmScales = nullptr;   // device, int32 packed
    int K = 0;                  // input dim
    int N = 0;                  // output dim
    int kLd = 0;
    int qLd = 0;
    int groupSize = 0;
};

struct WorkspaceHolder {
    void *barriers = nullptr;
    void *partials = nullptr;
    void *tensormaps = nullptr;
    int *flags = nullptr;
    tm::Workspace workspace{};
};

enum class DenseWeightKind : int {
    kAwq,
    kNvfp4,
    kFp8,
};

using DenseTuneKey = std::tuple<int, int, int, int, int>;

struct DeviceRuntime {
    std::unique_ptr<tm::Gemm> gemm;
    std::once_flag initFlag;
    WorkspaceHolder workspace;
    std::mutex runMutex;
    std::set<DenseTuneKey> tunedShapes;
};

std::mutex g_prepareMutex;
std::mutex g_runtimeMutex;
std::unordered_map<int, std::unique_ptr<DeviceRuntime>> g_runtimes;

tm::DispatchPolicy SelectDispatch(DeviceRuntime &runtime,
                                  DenseWeightKind kind,
                                  int m, int n, int k, int group_size) {
    // Measure and reuse the best small-M specialization by default on SM70.
    // Larger calls use TurboMind's regular dispatch policy.
    constexpr int kTuneMaxRows = 16;
    if (m > kTuneMaxRows) {
        return tm::DispatchPolicy::kDefault;
    }
    // TurboMind's dispatch cache is operand-type-sensitive, so keep each
    // quantized format distinct even when its dimensions are identical.
    const auto key = std::make_tuple(
        static_cast<int>(kind), m, n, k, group_size);
    // The caller holds runtime.runMutex, so this per-device cache requires no
    // process-wide lock in the steady-state decode path.
    const bool needsMeasure = runtime.tunedShapes.insert(key).second;
    return needsMeasure ? tm::DispatchPolicy::kMeasure
                        : tm::DispatchPolicy::kReuse;
}

int CurrentDevice() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

DeviceRuntime &GetRuntime(int device) {
    // FastLLM normally has one worker thread per CUDA device. Cache stable
    // pointers after the first lookup so decode does not contend on a global
    // host mutex across tensor-parallel GPUs.
    thread_local int cachedDevice = -1;
    thread_local DeviceRuntime *cachedRuntime = nullptr;
    if (cachedDevice == device) {
        return *cachedRuntime;
    }
    DeviceRuntime *runtime;
    {
        // Do not construct GEMM or allocate CUDA workspace under a lock shared
        // by TP ranks: the allocation can wait for a peer's pending collective.
        std::lock_guard<std::mutex> lock(g_runtimeMutex);
        auto &entry = g_runtimes[device];
        if (!entry) {
            entry = std::make_unique<DeviceRuntime>();
        }
        runtime = entry.get();
    }
    std::call_once(runtime->initFlag, [runtime]() {
        runtime->gemm = std::make_unique<tm::Gemm>();
        auto &holder = runtime->workspace;
        cudaMalloc(&holder.barriers, tm::Gemm::kBarriersSize);
        cudaMalloc(&holder.partials, tm::Gemm::kPartialsSize);
        cudaMalloc(&holder.tensormaps, (size_t)8192 * 128);
        cudaMalloc((void **)&holder.flags, sizeof(int));
        cudaMemset(holder.barriers, 0, tm::Gemm::kBarriersSize);
        cudaMemset(holder.partials, 0, tm::Gemm::kPartialsSize);
        cudaMemset(holder.flags, 0, sizeof(int));
        holder.workspace.barriers = holder.barriers;
        holder.workspace.barriers_size = tm::Gemm::kBarriersSize;
        holder.workspace.partials = holder.partials;
        holder.workspace.partials_size = tm::Gemm::kPartialsSize;
        holder.workspace.tensormaps = holder.tensormaps;
        holder.workspace.tensormaps_size = (size_t)8192 * 128;
        holder.workspace.flags = holder.flags;
    });
    cachedRuntime = runtime;
    cachedDevice = device;
    return *cachedRuntime;
}

// dst[N, K] = src[K, N] (uint16, row-major transpose)
__global__ void TransposeU16Kernel(uint16_t *dst, const uint16_t *src, int K, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int total = K * N;
    if (idx >= total) {
        return;
    }
    int kk = idx / N;
    int nn = idx - kk * N;
    dst[(size_t)nn * K + kk] = src[idx];
}

// Decode FastLLM's per-output-row NVFP4_BLOCK_16 source directly into the
// uint16 input expected by TurboMind's layout converter. The common SM70
// converter is row-major and therefore consumes the transposed [N, K] view;
// retaining the other branch keeps this bridge correct if converter policy
// changes later.
__global__ void UnpackNvfp4Block16Kernel(const uint8_t *source,
                                        uint16_t *unpacked,
                                        half *scales,
                                        int K, int logicalN, int packedN,
                                        int sourceRowBytes,
                                        bool transposeWeight) {
    size_t flat = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)K * packedN;
    if (flat >= total) {
        return;
    }
    const int out = (int)(flat / K);
    const int in = (int)(flat - (size_t)out * K);
    const int group = in >> 4;
    const int offset = in & 15;
    uint16_t fp4 = 0;
    half scale = __float2half_rn(1.0f);
    if (out < logicalN) {
        const uint8_t *block = source + (size_t)out * sourceRowBytes +
                               (size_t)group * 12;
        const uint8_t packed = block[offset >> 1];
        fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xf);
        if (offset == 0) {
            scale = __float2half_rn(
                *reinterpret_cast<const float *>(block + 8));
        }
    }
    unpacked[transposeWeight ? flat : (size_t)in * packedN + out] = fp4;
    if (offset == 0) {
        scales[(size_t)group * packedN + out] = scale;
    }
}

__global__ void CropNvfp4OutputKernel(const half *padded, half *logical,
                                      int tokens, int logicalN, int packedN) {
    const int col = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= logicalN) {
        return;
    }
    for (int row = (int)blockIdx.y; row < tokens;
         row += (int)gridDim.y) {
        logical[(size_t)row * logicalN + col] =
            padded[(size_t)row * packedN + col];
    }
}

// Widen the row-major E4M3 bytes for TurboMind's converter and expand each
// FastLLM 2-D block scale across the output channels covered by that block.
__global__ void PrepareFp8SourcesKernel(const uint8_t *sourceWeight,
                                        const float *sourceScales,
                                        uint16_t *unpackedWeight,
                                        half *expandedScales,
                                        int K, int N,
                                        int inputBlockSize,
                                        int outputBlockSize,
                                        bool keepOutputMajor) {
    const size_t flat = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)K * N;
    if (flat >= total) {
        return;
    }
    const int out = (int)(flat / K);
    const int in = (int)(flat - (size_t)out * K);
    unpackedWeight[keepOutputMajor ? flat : (size_t)in * N + out] =
        sourceWeight[flat];
    if (in % inputBlockSize == 0) {
        const int inputGroup = in / inputBlockSize;
        const int inputGroups = K / inputBlockSize;
        expandedScales[(size_t)inputGroup * N + out] = __float2half_rn(
            sourceScales[(size_t)(out / outputBlockSize) * inputGroups +
                         inputGroup]);
    }
}

struct PackedLayouts {
    const tm::LayoutConverter *weightConverter = nullptr;
    const tm::LayoutConverter *scaleConverter = nullptr;
    tm::MatrixLayout weightSource{};
    tm::MatrixLayout packedWeight{};
    tm::MatrixLayout scaleSource{};
    tm::MatrixLayout packedScale{};
};

bool MakePackedLayouts(int K, int N, int groupSize,
                       turbomind::DataType packedWeightType,
                       PackedLayouts &layouts) {
    // Packing_v2<HMMA_884, OPERAND_B> packs output rows in groups of 32.
    if (K <= 0 || N <= 0 || groupSize <= 0 || K % groupSize != 0 ||
        N % kPackedOutputAlignment != 0) {
        return false;
    }
    auto weightConverters = tm::GetConverters(
        turbomind::kHalf, packedWeightType,
        turbomind::kHalf, true, 70);
    // Both dense FP8 and NVFP4 use an FP16 V operand. NVFP4's own scale
    // converter is for E8M0, so use the E4M3 converter for this shared layout.
    auto scaleConverters = tm::GetConverters(
        turbomind::kHalf, turbomind::kFloat8_e4m3,
        turbomind::kHalf, true, 70);
    layouts.weightConverter = weightConverters[0];
    layouts.scaleConverter = scaleConverters[1];
    if (layouts.weightConverter == nullptr || layouts.scaleConverter == nullptr) {
        return false;
    }

    const auto orderW = layouts.weightConverter->order;
    const bool weightIsA =
        tm::get_operand_tag(layouts.weightConverter->pack) == tm::OPERAND_A;
    layouts.weightSource = {
        turbomind::kHalf, orderW, N, K,
        orderW == tm::kRowMajor ? K : N,
    };
    if (!weightIsA) {
        std::swap(layouts.weightSource.rows, layouts.weightSource.cols);
        layouts.weightSource.order = ~layouts.weightSource.order;
    }
    layouts.packedWeight = layouts.weightSource;
    layouts.packedWeight.type = packedWeightType;
    layouts.packedWeight.pack = layouts.weightConverter->pack;
    if (weightIsA) {
        layouts.packedWeight = tm::transpose(layouts.packedWeight);
    }
    layouts.packedWeight.ld =
        layouts.weightConverter->GetConvertedLd(layouts.weightSource);

    const int groups = K / groupSize;
    const auto orderS = layouts.scaleConverter->order;
    const bool scaleIsU =
        tm::get_operand_tag(layouts.scaleConverter->pack) == tm::OPERAND_U;
    layouts.scaleSource = {
        turbomind::kUint16, orderS, N, groups, N,
    };
    if (!scaleIsU) {
        std::swap(layouts.scaleSource.rows, layouts.scaleSource.cols);
        layouts.scaleSource.order = ~layouts.scaleSource.order;
    }
    layouts.packedScale = layouts.scaleSource;
    layouts.packedScale.pack = layouts.scaleConverter->pack;
    if (scaleIsU) {
        layouts.packedScale = tm::transpose(layouts.packedScale);
    }
    layouts.packedScale.ld =
        layouts.scaleConverter->GetConvertedLd(layouts.scaleSource);
    return true;
}

bool MakeNvfp4Layouts(int K, int N, PackedLayouts &layouts) {
    return MakePackedLayouts(K, N, kNvfp4GroupSize,
                             turbomind::kFloat4_e2m1, layouts);
}

bool MakeFp8Layouts(int K, int N, PackedLayouts &layouts) {
    return MakePackedLayouts(K, N, kFp8GroupSize,
                             turbomind::kFloat8_e4m3, layouts);
}

bool GetNvfp4PackedOutputDim(int logicalN, int &packedN) {
    if (logicalN <= 0 ||
        logicalN > INT_MAX - (kPackedOutputAlignment - 1)) {
        return false;
    }
    packedN = ((logicalN + kPackedOutputAlignment - 1) /
               kPackedOutputAlignment) * kPackedOutputAlignment;
    return true;
}

}  // namespace

bool Supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    static thread_local std::unordered_map<int, bool> supportedByDevice;
    auto cached = supportedByDevice.find(dev);
    if (cached != supportedByDevice.end()) {
        return cached->second;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return false;
    }
    if (major != 7 || minor != 0) {
        supportedByDevice[dev] = false;
        return false;
    }
    cudaFuncAttributes attributes{};
    // This converter shares TurboMind's build target. Its virtual architecture
    // can be queried even on first use during capture, without submitting work.
    const auto status = cudaFuncGetAttributes(&attributes, PrepareFp8SourcesKernel);
    if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction) {
        cudaGetLastError();
        supportedByDevice[dev] = false;
        return false;
    }
    if (status != cudaSuccess) {
        return false;
    }
    if (!tm::Sm70::is_compatible(attributes.ptxVersion * 10)) {
        static std::once_flag warning;
        std::call_once(warning, [&]() {
            printf("[Fastllm] SM70 TurboMind kernels disabled: incompatible virtual "
                   "architecture sm_%d. Falling back to native paths.\n", attributes.ptxVersion);
        });
        supportedByDevice[dev] = false;
        return false;
    }
    bool grouped = true;
    auto converters = tm::GetConverters(turbomind::kHalf, turbomind::kUint4, turbomind::kHalf, grouped, 70);
    const bool supported = converters[0] != nullptr && converters[1] != nullptr;
    supportedByDevice[dev] = supported;
    return supported;
}

bool Fp8Supported() {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (!Supported()) {
        return false;
    }
    static const bool convertersAvailable = []() {
        PackedLayouts layouts;
        return MakeFp8Layouts(
            kFp8GroupSize, kPackedOutputAlignment, layouts);
    }();
    return convertersAvailable;
#endif
}

bool Nvfp4Supported() {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (!Supported()) {
        return false;
    }
    static const bool convertersAvailable = []() {
        PackedLayouts layouts;
        return MakeNvfp4Layouts(
            kNvfp4GroupSize, kPackedOutputAlignment, layouts);
    }();
    return convertersAvailable;
#endif
}

void *Prepare(const uint16_t *d_qvals_u16, const half *d_scales, const half *d_zeros,
              int K, int N, int num_groups, int group_size, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_prepareMutex);

    // 入参判空：任意源指针为空都会让后续 TurboMind Convert 命中
    // "'S' Must be non NULL" 断言并 abort，这里先打印出来便于定位。
    if (d_qvals_u16 == nullptr || d_scales == nullptr || d_zeros == nullptr) {
        printf("FastllmAwqSm70 Prepare error: null input pointer "
               "(qvals=%p scales=%p zeros=%p) K=%d N=%d num_groups=%d group_size=%d\n",
               (const void *)d_qvals_u16, (const void *)d_scales, (const void *)d_zeros,
               K, N, num_groups, group_size);
        return nullptr;
    }

    const bool grouped = (group_size != K);
    auto converters = tm::GetConverters(turbomind::kHalf, turbomind::kUint4, turbomind::kHalf, grouped, 70);
    const auto *conv_w = converters[0];
    const auto *conv_s = converters[1];
    if (conv_w == nullptr || conv_s == nullptr) {
        printf("FastllmAwqSm70 Prepare error: no compatible TurboMind converters.\n");
        return nullptr;
    }

    // ---- weight ----
    const auto order_w = conv_w->order;
    const bool is_A_w = tm::get_operand_tag(conv_w->pack) == tm::OPERAND_A;
    const bool is_B_w = !is_A_w;

    const uint16_t *srcU16 = d_qvals_u16;  // [K, N]
    uint16_t *transposed = nullptr;
    if (order_w == tm::kRowMajor) {
        cudaError_t e = cudaMalloc((void **)&transposed, (size_t)K * N * sizeof(uint16_t));
        if (e != cudaSuccess || transposed == nullptr) {
            printf("FastllmAwqSm70 Prepare error: cudaMalloc(transposed, %zu bytes) failed: %s\n",
                   (size_t)K * N * sizeof(uint16_t), cudaGetErrorString(e));
            return nullptr;
        }
        int total = K * N;
        int threads = 256;
        TransposeU16Kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(transposed, d_qvals_u16, K, N);
        srcU16 = transposed;  // [N, K]
    }

    tm::MatrixLayout w_desc{
        turbomind::kHalf,
        order_w,
        N,
        K,
        order_w == tm::kRowMajor ? K : N,
    };
    if (is_B_w) {
        std::swap(w_desc.rows, w_desc.cols);
        w_desc.order = ~w_desc.order;
    }

    tm::MatrixLayout k_desc = w_desc;
    k_desc.type = turbomind::data_type_v<turbomind::uint4_t>;
    k_desc.pack = conv_w->pack;
    if (is_A_w) {
        k_desc = tm::transpose(k_desc);
    }

    void *tmWeight = nullptr;
    {
        cudaError_t e = cudaMalloc(&tmWeight, (size_t)K * N / 2);  // uint4 packed
        if (e != cudaSuccess || tmWeight == nullptr) {
            printf("FastllmAwqSm70 Prepare error: cudaMalloc(tmWeight, %zu bytes) failed: %s\n",
                   (size_t)K * N / 2, cudaGetErrorString(e));
            if (transposed) cudaFree(transposed);
            return nullptr;
        }
    }
    if (srcU16 == nullptr) {
        printf("FastllmAwqSm70 Prepare error: weight source pointer is null before Convert "
               "(order_w=%d K=%d N=%d).\n", (int)order_w, K, N);
        if (transposed) cudaFree(transposed);
        cudaFree(tmWeight);
        return nullptr;
    }
    if (conv_w->Convert(srcU16, w_desc, tmWeight, k_desc, stream) != 0) {
        printf("FastllmAwqSm70 Prepare error: weight conversion failed.\n");
        if (transposed) cudaFree(transposed);
        cudaFree(tmWeight);
        return nullptr;
    }
    if (transposed) {
        cudaFree(transposed);
    }

    // ---- scales + zeros ----
    half *fused = nullptr;
    {
        cudaError_t e = cudaMalloc((void **)&fused, (size_t)num_groups * N * 2 * sizeof(half));
        if (e != cudaSuccess || fused == nullptr) {
            printf("FastllmAwqSm70 Prepare error: cudaMalloc(fused, %zu bytes) failed: %s\n",
                   (size_t)num_groups * N * 2 * sizeof(half), cudaGetErrorString(e));
            cudaFree(tmWeight);
            return nullptr;
        }
    }
    turbomind::fuse_scales_and_zeros(fused, d_scales, const_cast<half *>(d_zeros),
                                     (size_t)num_groups * N, stream);

    const auto order_s = conv_s->order;
    const bool is_A_s = tm::get_operand_tag(conv_s->pack) == tm::OPERAND_U;
    const bool is_B_s = !is_A_s;

    tm::MatrixLayout s_desc{
        turbomind::kUint32,
        order_s,
        N,
        num_groups,
        N,
    };
    if (is_B_s) {
        std::swap(s_desc.rows, s_desc.cols);
        s_desc.order = ~s_desc.order;
    }

    tm::MatrixLayout q_desc = s_desc;
    q_desc.pack = conv_s->pack;
    if (is_A_s) {
        q_desc = tm::transpose(q_desc);
    }

    void *tmScales = nullptr;
    {
        cudaError_t e = cudaMalloc(&tmScales, (size_t)num_groups * N * sizeof(int32_t));
        if (e != cudaSuccess || tmScales == nullptr) {
            printf("FastllmAwqSm70 Prepare error: cudaMalloc(tmScales, %zu bytes) failed: %s\n",
                   (size_t)num_groups * N * sizeof(int32_t), cudaGetErrorString(e));
            cudaFree(fused);
            cudaFree(tmWeight);
            return nullptr;
        }
    }
    if (fused == nullptr) {
        printf("FastllmAwqSm70 Prepare error: scale source pointer is null before Convert "
               "(num_groups=%d N=%d).\n", num_groups, N);
        cudaFree(fused);
        cudaFree(tmWeight);
        cudaFree(tmScales);
        return nullptr;
    }
    if (conv_s->Convert(fused, s_desc, tmScales, q_desc, stream) != 0) {
        printf("FastllmAwqSm70 Prepare error: scale conversion failed.\n");
        cudaFree(fused);
        cudaFree(tmWeight);
        cudaFree(tmScales);
        return nullptr;
    }
    cudaFree(fused);

    auto *handle = new Handle();
    handle->tmWeight = tmWeight;
    handle->tmScales = tmScales;
    handle->K = K;
    handle->N = N;
    handle->kLd = k_desc.ld;
    handle->qLd = q_desc.ld;
    handle->groupSize = group_size;
    return handle;
}

bool Gemm(void *handlePtr, const half *in, half *out, int tokens, cudaStream_t stream) {
    if (handlePtr == nullptr) {
        return false;
    }
    auto *handle = static_cast<Handle *>(handlePtr);
    const int m = tokens;          // tokens
    const int k = handle->K;       // input dim
    const int n = handle->N;       // output dim
    const int group_size = handle->groupSize;

    const int device = CurrentDevice();

    const bool grouped = (group_size != k);
    auto converters = tm::GetConverters(turbomind::kHalf, turbomind::kUint4, turbomind::kHalf, grouped, 70);
    const auto *conv_w = converters[0];
    const auto *conv_s = converters[1];
    if (conv_w == nullptr || conv_s == nullptr) {
        return false;
    }

    tm::MatrixLayout desc_A{turbomind::kHalf, tm::kRowMajor, m, k, k};
    tm::MatrixLayout desc_U{};

    const auto order_w = conv_w->order;
    const bool is_A_w = tm::get_operand_tag(conv_w->pack) == tm::OPERAND_A;
    const bool is_B_w = !is_A_w;

    tm::MatrixLayout w_desc{turbomind::kHalf, order_w, n, k, order_w == tm::kRowMajor ? k : n};
    if (is_B_w) {
        std::swap(w_desc.rows, w_desc.cols);
        w_desc.order = ~w_desc.order;
    }
    tm::MatrixLayout desc_B = w_desc;
    desc_B.type = turbomind::data_type_v<turbomind::uint4_t>;
    desc_B.pack = conv_w->pack;
    if (is_A_w) {
        desc_B = tm::transpose(desc_B);
    }
    desc_B.ld = handle->kLd;

    const auto order_s = conv_s->order;
    const bool is_A_s = tm::get_operand_tag(conv_s->pack) == tm::OPERAND_U;
    const bool is_B_s = !is_A_s;
    const int num_groups = k / group_size;

    tm::MatrixLayout s_desc{turbomind::kUint32, order_s, n, num_groups, n};
    if (is_B_s) {
        std::swap(s_desc.rows, s_desc.cols);
        s_desc.order = ~s_desc.order;
    }
    tm::MatrixLayout desc_V = s_desc;
    desc_V.pack = conv_s->pack;
    if (is_A_s) {
        desc_V = tm::transpose(desc_V);
    }
    desc_V.ld = handle->qLd;

    tm::MatrixLayout desc_D{turbomind::kHalf, tm::kRowMajor, m, n, n};

    tm::Operation op{};
    op.epilogue = tm::Epilogue::kNone;
    op.quant_a = {tm::QuantType::kNone, 0};
    op.quant_b = {tm::QuantType::kK, group_size};
    op.batch_dim = 0;

    DeviceRuntime &runtime = GetRuntime(device);
    std::lock_guard<std::mutex> runLock(runtime.runMutex);
    op.dispatch = SelectDispatch(
        runtime, DenseWeightKind::kAwq, m, n, k, group_size);
    const int ec = runtime.gemm->Run(
        op, 1.f, in, desc_A, nullptr, desc_U, handle->tmWeight, desc_B,
        handle->tmScales, desc_V, 0.f, out, desc_D, out, desc_D,
        runtime.workspace.workspace, stream);
    if (ec != 0) {
        printf("FastllmAwqSm70 Gemm error: TurboMind GEMM failed (ec=%d).\n", ec);
        return false;
    }
    return true;
}

void Free(void *handlePtr) {
    if (handlePtr == nullptr) {
        return;
    }
    auto *handle = static_cast<Handle *>(handlePtr);
    if (handle->tmWeight) cudaFree(handle->tmWeight);
    if (handle->tmScales) cudaFree(handle->tmScales);
    delete handle;
}

bool PrepareFp8InPlace(uint8_t *weight, const float *blockScales,
                       half **packedScales, int K, int N,
                       int inputBlockSize, int outputBlockSize,
                       cudaStream_t stream) {
    if (packedScales == nullptr) {
        return false;
    }
    *packedScales = nullptr;
    if (weight == nullptr || blockScales == nullptr ||
        inputBlockSize != kFp8GroupSize ||
        outputBlockSize != kFp8GroupSize || !Fp8Supported()) {
        return false;
    }

    PackedLayouts layouts;
    if (!MakeFp8Layouts(K, N, layouts)) {
        return false;
    }
    // Keep conversions serialized, but never block a peer needed by an
    // in-flight collective. The caller retains the native weight layout and
    // retries on a later Linear when another device is already preparing.
    std::unique_lock<std::mutex> lock(g_prepareMutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        return false;
    }

    const size_t elementCount = (size_t)K * N;
    const size_t unpackedWeightBytes = elementCount * sizeof(uint16_t);
    const size_t scaleBytes =
        (size_t)(K / inputBlockSize) * N * sizeof(half);
    const size_t scratchBytes =
        unpackedWeightBytes + scaleBytes + elementCount;

    FastllmCudaClearThreadError();
    auto *scratch = static_cast<uint8_t *>(FastllmCudaMalloc(scratchBytes));
    if (scratch == nullptr || FastllmCudaGetThreadError()) {
        if (scratch != nullptr) {
            FastllmCudaForceFree(scratch);
        }
        FastllmCudaClearThreadError();
        return false;
    }

    half *convertedScales = nullptr;
    cudaError_t operationState = cudaMalloc(
        reinterpret_cast<void **>(&convertedScales), scaleBytes);
    if (operationState != cudaSuccess || convertedScales == nullptr) {
        FastllmCudaForceFree(scratch);
        cudaGetLastError();
        FastllmCudaClearThreadError();
        return false;
    }

    auto *unpackedWeight = reinterpret_cast<uint16_t *>(scratch);
    auto *expandedScales = reinterpret_cast<half *>(
        scratch + unpackedWeightBytes);
    void *convertedWeight =
        scratch + unpackedWeightBytes + scaleBytes;

    cudaGetLastError();
    const int threads = 256;
    const int blocks = static_cast<int>((elementCount + threads - 1) /
                                        threads);
    PrepareFp8SourcesKernel<<<blocks, threads, 0, stream>>>(
        weight, blockScales, unpackedWeight, expandedScales,
        K, N, inputBlockSize, outputBlockSize,
        layouts.weightConverter->order == tm::kRowMajor);

    operationState = cudaPeekAtLastError();
    bool converted = operationState == cudaSuccess;
    if (converted) {
        converted = layouts.weightConverter->Convert(
            unpackedWeight, layouts.weightSource, convertedWeight,
            layouts.packedWeight, stream) == 0;
    }
    if (converted) {
        converted = layouts.scaleConverter->Convert(
            expandedScales, layouts.scaleSource, convertedScales,
            layouts.packedScale, stream) == 0;
    }
    if (converted) {
        operationState = cudaPeekAtLastError();
        converted = operationState == cudaSuccess;
    }

    bool overwriteStarted = false;
    if (converted) {
        operationState = cudaMemcpyAsync(
            weight, convertedWeight, elementCount,
            cudaMemcpyDeviceToDevice, stream);
        overwriteStarted = operationState == cudaSuccess;
        converted = overwriteStarted;
    }

    const cudaError_t syncState = cudaStreamSynchronize(stream);
    FastllmCudaForceFree(scratch);
    if (!converted || syncState != cudaSuccess) {
        const cudaError_t errorState = syncState != cudaSuccess
            ? syncState : operationState;
        cudaFree(convertedScales);
        if (overwriteStarted) {
            printf("Fastllm FP8 SM70 conversion failed after in-place copy began%s%s.\n",
                   errorState == cudaSuccess ? "" : ": ",
                   errorState == cudaSuccess ? "" : cudaGetErrorString(errorState));
            throw("fp8 sm70 in-place conversion error");
        }
        if (errorState != cudaSuccess) {
            printf("Fastllm FP8 SM70 conversion failed: %s.\n",
                   cudaGetErrorString(errorState));
        }
        cudaGetLastError();
        FastllmCudaClearThreadError();
        return false;
    }

    *packedScales = convertedScales;
    FastllmCudaClearThreadError();
    return true;
}

bool GemmFp8(const uint8_t *packedWeight, const half *packedScales,
             const half *in, half *out, int tokens, int K, int N,
             int groupSize, cudaStream_t stream) {
    if (packedWeight == nullptr || packedScales == nullptr || in == nullptr ||
        out == nullptr || tokens <= 0 || groupSize != kFp8GroupSize) {
        return false;
    }
    PackedLayouts layouts;
    if (!MakeFp8Layouts(K, N, layouts)) {
        return false;
    }

    tm::MatrixLayout descA{
        turbomind::kHalf, tm::kRowMajor, tokens, K, K,
    };
    tm::MatrixLayout descU{};
    tm::MatrixLayout descD{
        turbomind::kHalf, tm::kRowMajor, tokens, N, N,
    };
    tm::Operation op{};
    op.epilogue = tm::Epilogue::kNone;
    op.quant_a = {tm::QuantType::kNone, 0};
    op.quant_b = {tm::QuantType::kK, groupSize};
    op.batch_dim = 0;

    DeviceRuntime &runtime = GetRuntime(CurrentDevice());
    std::lock_guard<std::mutex> runLock(runtime.runMutex);
    op.dispatch = SelectDispatch(
        runtime, DenseWeightKind::kFp8, tokens, N, K, groupSize);
    const int ec = runtime.gemm->Run(
        op, 1.f, in, descA, nullptr, descU,
        packedWeight, layouts.packedWeight,
        packedScales, layouts.packedScale,
        0.f, out, descD, out, descD,
        runtime.workspace.workspace, stream);
    if (ec != 0) {
        printf("Fastllm FP8 SM70 GEMM failed (ec=%d, M=%d, N=%d, K=%d).\n",
               ec, tokens, N, K);
        return false;
    }
    return true;
}

bool PrepareNvfp4InPlace(uint8_t *storage, size_t storageBytes,
                         int K, int N, cudaStream_t stream) {
    if (storage == nullptr || !Nvfp4Supported()) {
        return false;
    }
    int packedN = 0;
    if (!GetNvfp4PackedOutputDim(N, packedN)) {
        return false;
    }
    PackedLayouts layouts;
    if (!MakeNvfp4Layouts(K, packedN, layouts)) {
        return false;
    }

    const size_t elementCount = (size_t)K * packedN;
    const size_t sourceRowBytes =
        (size_t)(K / kNvfp4GroupSize) * 12;
    const size_t sourceBytes = (size_t)N * sourceRowBytes;
    const size_t packedWeightBytes = elementCount / 2;
    const size_t scaleBytes =
        (size_t)(K / kNvfp4GroupSize) * packedN * sizeof(half);
    const size_t persistentBytes = packedWeightBytes + scaleBytes;
    // This check happens before allocating scratch space or launching work, so
    // failure leaves the native source representation completely untouched.
    if (storageBytes < sourceBytes || storageBytes < persistentBytes) {
        return false;
    }

    // The converter cannot safely write over the interleaved source layout.
    // Keep all temporary inputs and outputs in one allocation, then copy the
    // persistent representation back only after both conversions have been
    // enqueued successfully.
    const size_t unpackedWeightBytes = elementCount * sizeof(uint16_t);
    const size_t scratchBytes = unpackedWeightBytes + scaleBytes +
                                packedWeightBytes + scaleBytes;
    FastllmCudaClearThreadError();
    auto *scratch = static_cast<uint8_t *>(FastllmCudaMalloc(scratchBytes));
    if (scratch == nullptr || FastllmCudaGetThreadError()) {
        if (scratch != nullptr) {
            FastllmCudaForceFree(scratch);
        }
        FastllmCudaClearThreadError();
        return false;
    }

    auto *unpackedWeight = reinterpret_cast<uint16_t *>(scratch);
    auto *unpackedScales = reinterpret_cast<half *>(
        scratch + unpackedWeightBytes);
    void *convertedWeight = scratch + unpackedWeightBytes + scaleBytes;
    void *convertedScales = scratch + unpackedWeightBytes + scaleBytes +
                            packedWeightBytes;

    cudaGetLastError();
    const int threads = 256;
    const int blocks = static_cast<int>((elementCount + threads - 1) /
                                        threads);
    UnpackNvfp4Block16Kernel<<<blocks, threads, 0, stream>>>(
        storage, unpackedWeight, unpackedScales, K, N, packedN,
        static_cast<int>(sourceRowBytes),
        layouts.weightConverter->order == tm::kRowMajor);

    cudaError_t operationState = cudaPeekAtLastError();
    bool converted = operationState == cudaSuccess;
    if (converted) {
        converted = layouts.weightConverter->Convert(
            unpackedWeight, layouts.weightSource, convertedWeight,
            layouts.packedWeight, stream) == 0;
    }
    if (converted) {
        converted = layouts.scaleConverter->Convert(
            unpackedScales, layouts.scaleSource, convertedScales,
            layouts.packedScale, stream) == 0;
    }
    if (converted) {
        operationState = cudaPeekAtLastError();
        converted = operationState == cudaSuccess;
    }

    bool overwriteStarted = false;
    if (converted) {
        cudaError_t state = cudaMemcpyAsync(
            storage, convertedWeight, packedWeightBytes,
            cudaMemcpyDeviceToDevice, stream);
        operationState = state;
        overwriteStarted = state == cudaSuccess;
        converted = overwriteStarted;
    }
    if (converted) {
        cudaError_t state = cudaMemcpyAsync(
            storage + packedWeightBytes, convertedScales, scaleBytes,
            cudaMemcpyDeviceToDevice, stream);
        operationState = state;
        converted = state == cudaSuccess;
    }

    const cudaError_t syncState = cudaStreamSynchronize(stream);
    FastllmCudaForceFree(scratch);
    if (!converted || syncState != cudaSuccess) {
        const cudaError_t errorState = syncState != cudaSuccess
            ? syncState : operationState;
        if (overwriteStarted) {
            printf("Fastllm NVFP4 SM70 conversion failed after in-place copy began%s%s.\n",
                   errorState == cudaSuccess ? "" : ": ",
                   errorState == cudaSuccess ? "" : cudaGetErrorString(errorState));
            throw("nvfp4 sm70 in-place conversion error");
        }
        if (errorState != cudaSuccess) {
            printf("Fastllm NVFP4 SM70 conversion failed: %s.\n",
                   cudaGetErrorString(errorState));
        }
        cudaGetLastError();
        FastllmCudaClearThreadError();
        return false;
    }
    FastllmCudaClearThreadError();
    return true;
}

bool GemmNvfp4(const uint8_t *storage, const half *in, half *out,
               int tokens, int K, int N, cudaStream_t stream) {
    if (storage == nullptr || in == nullptr || out == nullptr || tokens <= 0) {
        return false;
    }
    int packedN = 0;
    if (!GetNvfp4PackedOutputDim(N, packedN)) {
        return false;
    }
    PackedLayouts layouts;
    if (!MakeNvfp4Layouts(K, packedN, layouts)) {
        return false;
    }

    half *gemmOutput = out;
    if (packedN != N) {
        void *temporary = nullptr;
        if (FastllmCudaTryMalloc(
                &temporary, (size_t)tokens * packedN * sizeof(half)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            return false;
        }
        gemmOutput = static_cast<half *>(temporary);
    }
    auto releaseTemporary = [&]() {
        if (gemmOutput != out &&
            !FastllmCudaFreeAfterStream(gemmOutput, stream)) {
            FastllmCudaFree(gemmOutput);
        }
    };

    tm::MatrixLayout descA{
        turbomind::kHalf, tm::kRowMajor, tokens, K, K,
    };
    tm::MatrixLayout descU{};
    tm::MatrixLayout descB = layouts.packedWeight;
    tm::MatrixLayout descV = layouts.packedScale;
    tm::MatrixLayout descD{
        turbomind::kHalf, tm::kRowMajor, tokens, packedN, packedN,
    };
    const size_t packedWeightBytes = (size_t)K * packedN / 2;

    tm::Operation op{};
    const int device = CurrentDevice();
    op.epilogue = tm::Epilogue::kNone;
    op.quant_a = {tm::QuantType::kNone, 0};
    op.quant_b = {tm::QuantType::kK, kNvfp4GroupSize};
    op.batch_dim = 0;

    DeviceRuntime &runtime = GetRuntime(device);
    std::lock_guard<std::mutex> runLock(runtime.runMutex);
    op.dispatch = SelectDispatch(
        runtime, DenseWeightKind::kNvfp4, tokens, packedN, K,
        kNvfp4GroupSize);
    const int ec = runtime.gemm->Run(
        op, 1.f, in, descA, nullptr, descU, storage, descB,
        storage + packedWeightBytes, descV, 0.f,
        gemmOutput, descD, gemmOutput, descD,
        runtime.workspace.workspace, stream);
    if (ec != 0) {
        releaseTemporary();
        printf("Fastllm NVFP4 SM70 GEMM failed "
               "(ec=%d, M=%d, N=%d, packedN=%d, K=%d).\n",
               ec, tokens, N, packedN, K);
        return false;
    }
    if (gemmOutput != out) {
        const int threads = 256;
        const dim3 grid(
            (N + threads - 1) / threads,
            std::min(tokens, 65535));
        CropNvfp4OutputKernel<<<grid, threads, 0, stream>>>(
            gemmOutput, out, tokens, N, packedN);
        if (cudaPeekAtLastError() != cudaSuccess) {
            releaseTemporary();
            return false;
        }
    }
    releaseTemporary();
    return true;
}

size_t GroupedNvfp4WorkspaceBytes(int K, int N, int experts) {
    const size_t elements = size_t(K) * N;
    const size_t scales = elements / kNvfp4GroupSize * sizeof(half);
    return experts * (elements / 2 + scales)
           + 2 * experts * sizeof(tm::StridedPtr) + (experts + 1) * sizeof(int);
}

// TurboMind HMMA_884 B stores a 32-channel stripe for every eight K
// values. V is [K/16,N]. Match Converter<uint16_t,uint4_t>'s nibble order.
__device__ __forceinline__ uint32_t s884Nibbles(uint32_t word) {
    const uint32_t even = word & 0x0f0f0f0fu, odd = (word >> 4) & 0x0f0f0f0fu;
    return __byte_perm(even | (even >> 4), odd | (odd >> 4), 0x6420);
}

static __global__ void packNvfp4S884Group(const uint8_t *const *weights, const int *offsets,
                                           uint8_t *dst, size_t expertStride, int groups, int N) {
    const int expert = blockIdx.z;
    if (offsets[expert] == offsets[expert + 1]) return;
    constexpr int tile = 16;
    __shared__ uint3 blocks[32][tile + 1];
    const int rowBase = blockIdx.y * 32, groupBase = blockIdx.x * tile;
    const auto *src = reinterpret_cast<const uint3 *>(weights[expert]);
    // Load block-16 records in their canonical order, then transpose the
    // tile in shared memory so both weight and scale stores are contiguous.
    for (int i = threadIdx.x; i < 32 * tile; i += blockDim.x) {
        const int row = i / tile, g = i % tile;
        if (groupBase + g < groups)
            blocks[row][g] = src[size_t(rowBase + row) * groups + groupBase + g];
    }
    __syncthreads();
    dst += expert * expertStride;
    auto *codes = reinterpret_cast<uint32_t *>(dst) + size_t(rowBase) * groups * 2;
    auto *scales = reinterpret_cast<half *>(dst + size_t(groups) * N * 8);
    const int row = threadIdx.x % 32;
    for (int g = threadIdx.x / 32; g < tile && groupBase + g < groups; g += blockDim.x / 32) {
        const uint3 block = blocks[row][g];
        auto *out = codes + size_t(groupBase + g) * 64 + row;
        out[0] = s884Nibbles(block.x);
        out[32] = s884Nibbles(block.y);
        scales[size_t(groupBase + g) * N + rowBase + row] = __float2half_rn(__uint_as_float(block.z));
    }
}

static __global__ void groupedOperands(tm::StridedPtr *weights, tm::StridedPtr *scales,
                                       int *local, const int *offsets, int firstRow, int experts,
                                       uint8_t *base, size_t payload, size_t stride, int ldw, int lds) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e <= experts) local[e] = offsets[e] - firstRow;
    if (e < experts) {
        weights[e] = {base + e * stride, ldw};
        scales[e] = {base + e * stride + payload, lds};
    }
}

static bool RunGroupedNvfp4(PackedLayouts layouts, int experts, int *local, int rows, int K, int N,
                            const half *input, half *output, tm::StridedPtr *w, tm::StridedPtr *v,
                            cudaStream_t stream, bool measureTiles, int *inputIdxs = nullptr) {
    tm::MatrixLayout a{turbomind::kHalf, tm::kRowMajor, rows, K, K};
    tm::MatrixLayout d{turbomind::kHalf, tm::kRowMajor, rows, N, N};
    a.num = d.num = layouts.packedWeight.num = layouts.packedScale.num = experts;
    a.offsets = d.offsets = local;
    a.idxs = inputIdxs;
    layouts.packedWeight.ld = layouts.packedScale.ld = 0;
    tm::Operation op{};
    op.quant_b = {tm::QuantType::kK, kNvfp4GroupSize};
    DeviceRuntime &runtime = GetRuntime(CurrentDevice());
    std::lock_guard<std::mutex> lock(runtime.runMutex);
    op.dispatch = tm::DispatchPolicy::kDefault;
    if (measureTiles || rows >= 4096) {
        cudaStreamCaptureStatus capture;
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone)
            op.dispatch = tm::DispatchPolicy::kMeasure;
    }
    // A 32-wide K tile improves SM70 occupancy for sparse decode.
    if (FastllmCudaRuntimeArch() == 70 && experts >= 64 && rows > 0 && rows <= 256 && (K & 31) == 0 &&
        layouts.packedWeight.pack == (tm::HMMA_884 | tm::OPERAND_B | 1) &&
        layouts.packedScale.pack == (tm::HMMA_884 | tm::OPERAND_V | 1)) {
        using C = tm::sm70_s884::Config_NVF4<tm::kColMajor, 0>;
        using DPol = turbomind::cache_policy::Default;
        using SPol = turbomind::cache_policy::Stream;
        auto launch = [&](auto &kernel, int swizzle = 1) {
            tm::Workspace workspace{};
            return kernel.Launch(op, 1.f, input, a, nullptr, {}, w, layouts.packedWeight,
                                 v, layouts.packedScale, 0.f, output, d, output, d,
                                 swizzle, 1, workspace, stream) == 0;
        };
        if (K == 2048 && N == 256 && experts == 256) {
            // A TP4 gate/up shard has only 256 output columns. A deeper K
            // tile suits sparse routes; with more routes a full-width tile
            // reads the activation once. Both retain one warp along K.
            if (rows <= 128) {
                static tm::KernelImpl<typename C::Type<8, 128, 128, 1, 4, 1, DPol, SPol, 2, true, 1, 16>::Kernel> narrow;
                if (launch(narrow, 0)) return true;
            } else {
                static tm::KernelImpl<typename C::Type<8, 256, 64, 1, 4, 1, DPol, SPol, 2, true, 1, 16>::Kernel> wide;
                if (launch(wide, 0)) return true;
            }
        } else if (rows <= 64 && N == 512 && K >= 1024 && (K & 63) == 0) {
            static tm::KernelImpl<typename C::Type<8, 128, 32, 1, 4, 2, DPol, SPol, 2, true, 1, 16>::Kernel> kC1Gate;
            if (launch(kC1Gate)) return true;
        } else if (N >= 2048 && (N & 255) == 0 && K <= 512) {
            static tm::KernelImpl<typename C::Type<8, 256, 32, 1, 4, 1, DPol, SPol, 2, true, 1, 16>::Kernel> kDown;
            if (launch(kDown)) return true;
        } else if (N >= 512 && (N & 127) == 0 && K >= 1024) {
            static tm::KernelImpl<typename C::Type<8, 128, 32, 1, 4, 1, DPol, SPol, 2, true, 1, 16>::Kernel> kGate;
            if (launch(kGate)) return true;
        }
    }
    // A no-split launch needs no shared reduction workspace across streams.
    return runtime.gemm->Run(op, 1.f, input, a, nullptr, {}, w, layouts.packedWeight,
                             v, layouts.packedScale, 0.f, output, d, output, d, {}, stream) == 0;
}

size_t ResidentNvfp4WorkspaceBytes(int experts) {
    return 2 * experts * sizeof(tm::StridedPtr);
}

static __global__ void residentOperands(uint8_t *const *table, tm::StridedPtr *weights, tm::StridedPtr *scales,
                                        int experts, size_t payload, int ldw, int lds) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < experts) {
        weights[e] = {table[e], ldw};
        scales[e] = {table[e] + payload, lds};
    }
}

bool PrepareResidentNvfp4Operands(uint8_t *const *weights, int experts, int K, int N,
                                  void *operands, cudaStream_t stream) {
    PackedLayouts layouts;
    if (!weights || !operands || experts <= 0 || !MakeNvfp4Layouts(K, N, layouts)) return false;
    auto *w = static_cast<tm::StridedPtr *>(operands);
    auto *v = w + experts;
    residentOperands<<<(experts + 255) / 256, 256, 0, stream>>>(
        weights, w, v, experts, size_t(K) * N / 2, layouts.packedWeight.ld, layouts.packedScale.ld);
    return cudaGetLastError() == cudaSuccess;
}

bool GroupedResidentNvfp4Prepared(void *operands, int experts, int *offsets, int rows,
                                  int K, int N, const half *input, half *output, cudaStream_t stream,
                                  int *inputIdxs) {
    PackedLayouts layouts;
    if (!operands || !MakeNvfp4Layouts(K, N, layouts)) return false;
    auto *w = static_cast<tm::StridedPtr *>(operands);
    auto *v = w + experts;
    return RunGroupedNvfp4(layouts, experts, offsets, rows, K, N, input, output, w, v, stream, false, inputIdxs);
}

bool GroupedResidentNvfp4(uint8_t *const *weights, int experts, int *offsets, int rows,
                          int K, int N, const half *input, half *output, void *workspace, cudaStream_t stream,
                          int *inputIdxs) {
    PackedLayouts layouts;
    if (!MakeNvfp4Layouts(K, N, layouts)) return false;
    auto *w = static_cast<tm::StridedPtr *>(workspace);
    auto *v = w + experts;
    residentOperands<<<(experts + 255) / 256, 256, 0, stream>>>(
        weights, w, v, experts, size_t(K) * N / 2, layouts.packedWeight.ld, layouts.packedScale.ld);
    return RunGroupedNvfp4(layouts, experts, offsets, rows, K, N, input, output, w, v, stream, false, inputIdxs);
}

bool GroupedNvfp4(const uint8_t *const *weights, int experts, const int *offsets,
                  int firstRow, int rows, int K, int N, const half *input,
                  half *output, void *workspace, cudaStream_t stream, bool measureTiles) {
    PackedLayouts layouts;
    if (experts <= 0 || experts > 65535 || N / 32 > 65535 || !MakeNvfp4Layouts(K, N, layouts) ||
        layouts.packedWeight.pack != (tm::HMMA_884 | tm::OPERAND_B | 1) ||
        layouts.packedScale.pack != (tm::HMMA_884 | tm::OPERAND_V | 1)) return false;
    const size_t elements = size_t(K) * N, payload = elements / 2;
    const size_t stride = payload + elements / kNvfp4GroupSize * sizeof(half);
    auto *packed = static_cast<uint8_t *>(workspace);
    const int groups = K / kNvfp4GroupSize;
    packNvfp4S884Group<<<dim3((groups + 15)/16, N/32, experts),256,0,stream>>>(
        weights, offsets, packed, stride, groups, N);
    auto *w = reinterpret_cast<tm::StridedPtr *>(packed + experts * stride);
    auto *v = w + experts;
    auto *local = reinterpret_cast<int *>(v + experts);
    groupedOperands<<<(experts + 256) / 256, 256, 0, stream>>>(
            w, v, local, offsets, firstRow, experts, packed, payload, stride,
            layouts.packedWeight.ld, layouts.packedScale.ld);
    return RunGroupedNvfp4(layouts, experts, local, rows, K, N, input, output, w, v, stream, measureTiles);
}

}  // namespace awq_sm70
}  // namespace fastllm

bool FastllmCudaPackSm70Nvfp4Expert(fastllm::Data &weight, const std::string &modelType,
                                   const std::string &name, int device) {
    return FastllmCudaPackSm70Nvfp4Expert(weight, modelType, name, std::vector<int>{device});
}

bool FastllmCudaPackSm70Nvfp4Expert(fastllm::Data &weight, const std::string &modelType,
                                   const std::string &name, const std::vector<int> &devices) {
    using namespace fastllm;
    const bool compact = weight.dataType == NVFP4_BLOCK_16_E4M3;
    if ((!compact && weight.dataType != NVFP4_BLOCK_16) || weight.dataDevice != CPU || !weight.cpuData ||
        weight.isFake || weight.isDiskWeight || weight.IsRepacked || weight.multiDeviceData || !weight.numasData.empty() ||
        weight.dims.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0 ||
        weight.dims[0] % 32 || weight.dims[1] % 32 || weight.blockM != 16 ||
        (compact ? weight.blockK <= 0 : weight.blockK != 1)) return false;
    if (modelType != "qwen4_exp" || name.find(".mlp.experts.") == std::string::npos ||
        !(StringEndWith(name, ".down_proj.weight") ||
          (StringEndWith(name, ".gateup_proj.weight") && weight.dims[0] % 64 == 0))) return false;
    int previous = -1;
    if (devices.empty() || cudaGetDevice(&previous) != cudaSuccess) return false;
    // The SM89/SM120 warp layout is local to a single device. Never share
    // a packed buffer between Volta and Ada/Blackwell or infer its layout
    // from the caller's current device after restoring it.
    int packArch = -1;
    int current = previous;
    for (int device : devices) {
        if (device != current && cudaSetDevice(device) != cudaSuccess) {
            cudaSetDevice(previous);
            return false;
        }
        current = device;
        const int arch = FastllmCudaRuntimeArch();
        if (packArch < 0) packArch = arch;
        const bool supported = arch == 120 ? devices.size() == 1 && compact :
            arch == 89 ? devices.size() == 1 && compact && qwen4::DecodeFusion::Current().hasLocalKernels() :
            arch == 75 ? devices.size() == 2 && compact && qwen4::DecodeFusion::Current().hasLocalKernels() :
            awq_sm70::Nvfp4Supported();
        if (packArch != arch || !supported) {
            cudaSetDevice(previous);
            return false;
        }
    }
    if (current != previous) cudaSetDevice(previous);
    const bool mma16816 = packArch == 89 || packArch == 120;
    const int N = weight.dims[0], groups = weight.dims[1] / 16;
    const uint8_t *rawScales = compact ? GetNVFP4ScaleData(weight) : nullptr;
    if (compact && (!rawScales || weight.scales.empty())) return false;
    static const FP8E4M3ToFP32Manager e4m3;
    const int scaleRows = (N - 1) / weight.blockK + 1;

    // Native FP8 E4M3 + 128-bit pair-group layout when safe (preserves exact values).
    bool canPackE4M3 = compact && (groups % 2 == 0) && (N % 32 == 0);
    if (canPackE4M3) {
        const int tiles = N / 32;
        for (int t = 0; t < tiles && canPackE4M3; ++t) {
            const int sr0 = (t * 32) / weight.blockK;
            const float g0 = weight.scales[size_t(sr0) * weight.scales.size() / scaleRows];
            if (!std::isfinite(g0) || fabsf(g0) * 256.0f > 65504.0f) {
                canPackE4M3 = false;
                break;
            }
            for (int c = 0; c < 32 && canPackE4M3; ++c) {
                const int n = t * 32 + c;
                const int sr = n / weight.blockK;
                const float g = weight.scales[size_t(sr) * weight.scales.size() / scaleRows];
                if (g != g0) { canPackE4M3 = false; break; }
                const uint8_t *rsRow = rawScales + size_t(sr) * groups;
                for (int gi = 0; gi < groups; ++gi) {
                    const uint8_t s = rsRow[gi];
                    if ((s & 0x80u) != 0u || s == 0x7fu || e4m3.dict[s] * fabsf(g0) > 3.99f) {
                        canPackE4M3 = false;
                        break;
                    }
                }
            }
        }
    }
    if (mma16816 && !canPackE4M3) return false;
    if (canPackE4M3) {
        const int tiles = N / 32;
        const int pairGroups = groups / 2;
        const size_t bytes = GetDataBytes(NVFP4_BLOCK_16_S884_E4M3, N, weight.dims[1]);
        std::unique_ptr<uint8_t[]> packed(new uint8_t[bytes]);
        auto *words128 = reinterpret_cast<uint4 *>(packed.get());
        auto *scales16 = reinterpret_cast<uint16_t *>(packed.get() + size_t(N) * weight.dims[1] / 2);
        auto *globalPerTile = reinterpret_cast<float *>(
            packed.get() + size_t(N) * weight.dims[1] / 2 + size_t(N) * groups);
        auto encodeBlock = [](const uint8_t *block, uint32_t &outLo, uint32_t &outHi) {
            uint32_t w[2];
            for (int i = 0; i < 2; ++i) {
                const uint8_t *x = block + i * 4;
                uint32_t lo = 0, hi = 0;
                for (int j = 0; j < 4; ++j) {
                    lo |= uint32_t(x[j] & 15) << (4 * j);
                    hi |= uint32_t(x[j] >> 4) << (4 * j);
                }
                w[i] = lo | (hi << 16);
            }
            outLo = w[0];
            outHi = w[1];
        };
        for (int t = 0; t < tiles; ++t) {
            const int sr0 = (t * 32) / weight.blockK;
            globalPerTile[t] = weight.scales[size_t(sr0) * weight.scales.size() / scaleRows];
            for (int c = 0; c < 32; ++c) {
                const int n = t * 32 + c;
                const int sr = n / weight.blockK;
                const uint8_t *rsRow = rawScales + size_t(sr) * groups;
                for (int pg = 0; pg < pairGroups; ++pg) {
                    const int g0 = pg * 2, g1 = pg * 2 + 1;
                    uint32_t lo0, hi0, lo1, hi1;
                    encodeBlock(weight.cpuData + (size_t(n) * groups + g0) * 8, lo0, hi0);
                    encodeBlock(weight.cpuData + (size_t(n) * groups + g1) * 8, lo1, hi1);
                    const size_t idx = (size_t(t) * pairGroups + pg) * 32 + c;
                    if (mma16816) {
                        const size_t group = idx - c;
                        const int row = c & 7, sub = c >> 3;
                        auto *d = reinterpret_cast<uint32_t *>(words128 + group + row * 4) + sub;
                        d[0] = lo0; d[4] = hi0; d[8] = lo1; d[12] = hi1;
                        auto *sc = reinterpret_cast<uint8_t *>(scales16 + group) + row * 8 + sub;
                        sc[0] = rsRow[g0]; sc[4] = rsRow[g1];
                        continue;
                    }
                    words128[idx] = make_uint4(lo0, hi0, lo1, hi1);
                    scales16[idx] = uint16_t(rsRow[g0]) | (uint16_t(rsRow[g1]) << 8);
                }
            }
        }
        weight.FreeSpace();
        weight.mapFile.reset();
        weight.dataType = NVFP4_BLOCK_16_S884_E4M3;
        weight.blockK = 1;
        weight.scales.clear();
        weight.cpuNVFP4Scales.clear();
        weight.UpdateUnitSize();
        weight.cpuData = packed.release();
        weight.expansionSize = weight.Count(0);
        weight.expansionBytes = bytes;
        return true;
    }

    if (packArch == 75) return false;
    const size_t bytes = GetDataBytes(NVFP4_BLOCK_16_S884, N, weight.dims[1]);
    std::unique_ptr<uint8_t[]> packed(new uint8_t[bytes]);
    auto *words = reinterpret_cast<uint32_t *>(packed.get());
    auto *scales = reinterpret_cast<half *>(words + size_t(N) * groups * 2);
    for (int n = 0; n < N; ++n) {
        const int scaleRow = n / weight.blockK;
        const float global = compact ? weight.scales[size_t(scaleRow) * weight.scales.size() / scaleRows] : 1.f;
        for (int g = 0; g < groups; ++g) {
            const uint8_t *block = weight.cpuData + (size_t(n) * groups + g) * (compact ? 8 : 12);
            auto *dst = words + (size_t(n / 32) * groups + g) * 64 + n % 32;
            for (int i = 0; i < 2; ++i) {
                const uint8_t *x = block + i * 4;
                uint32_t lo = 0, hi = 0;
                for (int j = 0; j < 4; ++j) {
                    lo |= uint32_t(x[j] & 15) << (4 * j);
                    hi |= uint32_t(x[j] >> 4) << (4 * j);
                }
                dst[32 * i] = lo | (hi << 16);
            }
            float scale;
            if (compact) scale = e4m3.dict[rawScales[size_t(scaleRow) * groups + g]] * global;
            else memcpy(&scale, block + 8, sizeof(scale));
            scales[size_t(g) * N + n] = __float2half_rn(scale);
        }
    }
    weight.FreeSpace();
    weight.mapFile.reset();
    weight.dataType = NVFP4_BLOCK_16_S884;
    weight.blockK = 1;
    weight.scales.clear();
    weight.cpuNVFP4Scales.clear();
    weight.UpdateUnitSize();
    weight.cpuData = packed.release();
    weight.expansionSize = weight.Count(0);
    weight.expansionBytes = bytes;
    return true;
}
