#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "../low_latency/data_layout.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-fp8-fused.h"
#include "../ernie55/dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"

namespace fastllm_cuda_cutlass_fp8 {

template <typename Kernel>
struct FastllmEnableSm120Family : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
        Kernel::operator()(std::forward<Args>(args)...);
#else
        printf("This kernel only supports sm120/sm121.\n");
        asm("trap;");
#endif
#endif
    }
};

using namespace cute;

template <class T>
struct FastllmCutlassIdentity {
    CUTLASS_HOST_DEVICE T operator()(T const &value) const {
        return value;
    }
};

template <class OutType>
using FastllmCutlassExactResidualCallbacks =
    cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<
            cutlass::plus, OutType, OutType,
            cutlass::FloatRoundStyle::round_to_nearest>,
        cutlass::epilogue::fusion::Sm90EVT<
            cutlass::epilogue::fusion::Sm90Compute<
                FastllmCutlassIdentity, OutType, float,
                cutlass::FloatRoundStyle::round_to_nearest>,
            cutlass::epilogue::fusion::Sm90AccFetch>,
        cutlass::epilogue::fusion::Sm90SrcFetch<OutType>>;

template <class OutType, int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK,
          class MmaTileShape, class ClusterShape, class EpilogueScheduler,
          class MainloopScheduler, bool SwapAB = false, bool ExactResidual = false>
struct FastllmCutlassFp8BlockwiseGemm {
    static constexpr bool swap_ab = SwapAB;
    static constexpr bool exact_residual = ExactResidual;
    using ElementAB = cutlass::float_e4m3_t;

    using ElementA = ElementAB;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutATranspose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
    static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

    using ElementB = ElementAB;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutBTranspose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
    static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

    using ElementD = OutType;
    using LayoutD = cutlass::layout::RowMajor;
    using LayoutDTranspose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ElementC = std::conditional_t<ExactResidual, OutType, void>;
    using LayoutC = LayoutD;
    using LayoutCTranspose = LayoutDTranspose;
    static constexpr int AlignmentC = AlignmentD;

    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBlockScale = float;

    using ScaleConfig = std::conditional_t<
        SwapAB,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN,
                                                   ScaleGranularityK, UMMA::Major::K,
                                                   UMMA::Major::MN>,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN,
                                                   ScaleGranularityK, UMMA::Major::MN,
                                                   UMMA::Major::K>>;

    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassTensorOp;

    static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
    using ElementScalar = float;
    using DefaultOperation = std::conditional_t<
        ExactResidual,
        FastllmCutlassExactResidualCallbacks<OutType>,
        cutlass::epilogue::fusion::LinearCombination<
            ElementD, ElementCompute, ElementC, ElementScalar, RoundStyle>>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass, MmaTileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementCompute,
        ElementC, std::conditional_t<SwapAB, LayoutCTranspose, LayoutC>, AlignmentC,
        ElementD, std::conditional_t<SwapAB, LayoutDTranspose, LayoutD>, AlignmentD,
        EpilogueScheduler, DefaultOperation>::CollectiveOp;

    using CollectiveMainloop = std::conditional_t<
        SwapAB,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementB, cute::tuple<LayoutBTranspose, LayoutSFA>,
            AlignmentB, ElementA, cute::tuple<LayoutATranspose, LayoutSFB>, AlignmentA,
            ElementAccumulator, MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignmentA,
            ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignmentB, ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp>;

    using KernelType = FastllmEnableSm120Family<cutlass::gemm::kernel::GemmUniversal<
        Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>>;

    struct GemmKernel : public KernelType {};
};

template <typename OutType, bool ExactResidual = false>
struct FastllmSm120Fp8DefaultConfig {
    using KernelSchedule = cutlass::gemm::collective::KernelScheduleAuto;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = FastllmCutlassFp8BlockwiseGemm<
        OutType, 1, 128, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, false, ExactResidual>;
};

template <typename OutType, bool ExactResidual = false>
struct FastllmSm120Fp8PingpongConfig {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_64, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = FastllmCutlassFp8BlockwiseGemm<
        OutType, 1, 128, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, false, ExactResidual>;
};

template <typename OutType, bool ExactResidual, int TileRows>
struct FastllmSm120Fp8SwapABConfig {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedBlockwiseCooperativeSm120;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, Int<TileRows>, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = FastllmCutlassFp8BlockwiseGemm<
        OutType, 128, 1, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, true, ExactResidual>;
};

struct FastllmCutlassFp8Scratch {
    std::mutex mutex;
    cutlass::float_e4m3_t *input = nullptr;
    float *inputScales = nullptr;
    size_t inputElems = 0;
    size_t scaleElems = 0;
    // CUDA graphs retain the exact scratch addresses observed during capture.
    // Qwen3.5 pre-captures increasing batch sizes, so growing this buffer must
    // not free storage that an earlier graph still references.
    std::vector<cutlass::float_e4m3_t*> retiredInputs;
    std::vector<float*> retiredInputScales;
};

struct FastllmCutlassFp8WeightCache {
    std::mutex mutex;
    cutlass::float_e4m3_t *weightTN = nullptr;
    float *weightScales = nullptr;
    const float *hostScales = nullptr;
    bool ownsWeightTN = false;
    size_t scaleCount = 0;
    int inFeatures = 0;
    int outFeatures = 0;
    int blockM = 0;
    int blockK = 0;
};

// Registry locks protect CPU-only map access. Never hold them across CUDA
// calls: a stream may be waiting for a TP peer that needs another cache entry.
// Entries are never erased, so their addresses remain valid after lookup.
static std::mutex g_cutlassScratchMutex;
static std::map<int, FastllmCutlassFp8Scratch> g_cutlassScratchByDevice;
static std::mutex g_cutlassWeightMutex;
static std::map<std::pair<int, const void*>, FastllmCutlassFp8WeightCache> g_cutlassWeightCache;

static bool FastllmCutlassIsStreamCapturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaError_t state = cudaStreamIsCapturing(stream, &status);
    return state == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

static bool FastllmCutlassFp8CompiledForRuntimeArch(int arch) {
    switch (arch) {
#if defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
    case 120:
        return true;
#endif
#if defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121)
    case 121:
        return true;
#endif
    default:
        return false;
    }
}

__device__ inline float FastllmCutlassToFloat(half x) {
    return __half2float(x);
}

__device__ inline float FastllmCutlassToFloat(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
struct FastllmCutlassInputFp8QuantTraits;

template <>
struct FastllmCutlassInputFp8QuantTraits<half> {
    __device__ static inline float ToFloat(uint16_t bits) {
        return __half2float(__ushort_as_half(bits));
    }
    __device__ static inline half FromBits(uint16_t bits) {
        return __ushort_as_half(bits);
    }
};

template <>
struct FastllmCutlassInputFp8QuantTraits<__nv_bfloat16> {
    __device__ static inline float ToFloat(uint16_t bits) {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    }
    __device__ static inline __nv_bfloat16 FromBits(uint16_t bits) {
        return __ushort_as_bfloat16(bits);
    }
};

template <typename T>
__device__ inline void FastllmCutlassLoad4AsFloat(const T *__restrict__ ptr, float (&values)[4]) {
    static_assert(sizeof(T) == 2, "FP8 input quantization expects 16-bit source elements");
    uint2 packed = *reinterpret_cast<const uint2 *>(ptr);
    values[0] = FastllmCutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.x & 0xffffu));
    values[1] = FastllmCutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.x >> 16));
    values[2] = FastllmCutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.y & 0xffffu));
    values[3] = FastllmCutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.y >> 16));
}

__device__ inline uint8_t FastllmCutlassFloatToFp8Byte(float v) {
    v = fminf(448.0f, fmaxf(-448.0f, v));
    return cutlass::float_e4m3_t(v).storage;
}

template <>
__device__ inline void FastllmCutlassLoad4AsFloat<float>(const float *ptr, float (&values)[4]) {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    values[0] = v.x;
    values[1] = v.y;
    values[2] = v.z;
    values[3] = v.w;
}

__device__ inline uint32_t FastllmCutlassPackFp8x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    uint32_t b0 = FastllmCutlassFloatToFp8Byte(v0);
    uint32_t b1 = FastllmCutlassFloatToFp8Byte(v1);
    uint32_t b2 = FastllmCutlassFloatToFp8Byte(v2);
    uint32_t b3 = FastllmCutlassFloatToFp8Byte(v3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

template <typename T>
__global__ void FastllmCutlassQuantInputFp8Kernel(
    const T *input, cutlass::float_e4m3_t *quant, float *scales,
    int rows, int cols, int scaleCols) {
    int row = blockIdx.x;
    int group = blockIdx.y;
    int base = group * 128;
    __shared__ float reduce[256];

    float maxAbs = 0.0f;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        int col = base + i;
        float v = col < cols ? FastllmCutlassToFloat(input[(size_t)row * cols + col]) : 0.0f;
        maxAbs = fmaxf(maxAbs, fabsf(v));
    }
    reduce[threadIdx.x] = maxAbs;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    float scale = fmaxf(reduce[0], 1.0e-10f) * (1.0f / 448.0f);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        int col = base + i;
        if (col < cols) {
            float v = FastllmCutlassToFloat(input[(size_t)row * cols + col]) / scale;
            v = fminf(448.0f, fmaxf(-448.0f, v));
            quant[(size_t)row * cols + col] = cutlass::float_e4m3_t(v);
        }
    }
    if (threadIdx.x == 0) {
        // CUTLASS blockwise SFA layout is physically K-block-major:
        // offset = k_block * rows + row.
        scales[(size_t)group * rows + row] = scale;
    }
}

template <typename T, int WARPS_PER_BLOCK, bool SigmoidGate = false>
__global__ void __launch_bounds__(256) FastllmCutlassQuantInputFp8PackedWarpKernel(
    const T *__restrict__ input, cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, int cols, int scaleCols,
    const T *__restrict__ gate = nullptr, int gateStride = 0, int gateOffset = 0) {
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * scaleCols;
    if (task >= totalTasks) {
        return;
    }

    int row = task / scaleCols;
    int group = task - row * scaleCols;
    int base = group * 128;
    size_t blockOffset = (size_t)row * cols + base;

    float values[4];
    FastllmCutlassLoad4AsFloat(input + blockOffset + laneId * 4, values);
    if constexpr (SigmoidGate) {
        // Preserve both BF16 roundings in FastllmSigmoidMulToKernel.
        float g[4];
        size_t gOff = (gateStride > 0)
            ? ((size_t)row * gateStride + gateOffset + base + laneId * 4)
            : (blockOffset + laneId * 4);
        FastllmCutlassLoad4AsFloat(gate + gOff, g);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-g[i]))));
            values[i] = __bfloat162float(__float2bfloat16_rn(values[i] * p));
        }
    }

    float maxAbs = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                         fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffff, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffff, maxAbs, 0);

    float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        // CUTLASS blockwise SFA layout is physically K-block-major:
        // offset = k_block * rows + row.
        scales[(size_t)group * rows + row] = scale;
    }
    float invScale = 1.0f / scale;

    uint32_t packed = FastllmCutlassPackFp8x4(values[0] * invScale, values[1] * invScale,
                                             values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(quant + blockOffset)[laneId] = packed;
}

// Fuse Qwen3.5 GDN's exact 128-wide output RMSNorm, FP16 SiLU gate and
// blockwise FP8 activation quantization.  The reduction and FP16 rounding
// deliberately match FastllmRMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel
// followed by FastllmCutlassQuantInputFp8PackedWarpKernel.
template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(256)
FastllmCutlassGdnOutputGateQuantInputFp8Half128HeadMajorKernel(
    const half *__restrict__ headMajorInput,
    const float *__restrict__ normWeight,
    const half *__restrict__ combinedGateInput,
    cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales,
    int rows, int seqLen, int paddedSeqLen,
    int gateStride, int gateOffset, int gateHeads, float eps) {
    constexpr int channels = 128;
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * gateHeads;
    if (task >= totalTasks) {
        return;
    }

    int row = task / gateHeads;
    int head = task - row * gateHeads;
    int batch = row / seqLen;
    int tokenInBatch = row - batch * seqLen;
    const half *input =
        headMajorInput +
        (((size_t)batch * gateHeads + head) * paddedSeqLen +
         tokenInBatch) * channels;
    const half *gate =
        combinedGateInput + (size_t)row * gateStride +
        gateOffset + head * channels;

    // Preserve the old kernel's two independent 64-value reductions and the
    // final lane-0 addition.  This is needed for bitwise-stable FP16 output.
    const half2 *input2 = reinterpret_cast<const half2 *>(input);
    float2 value0 = __half22float2(input2[laneId]);
    float2 value1 = __half22float2(input2[laneId + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float rowScale = 0.0f;
    if (laneId == 0) {
        rowScale = rsqrtf((sum0 + sum1) / channels + eps);
    }
    rowScale = __shfl_sync(0xffffffffu, rowScale, 0);

    int col = laneId * 4;
    uint2 packedInput =
        *reinterpret_cast<const uint2 *>(input + col);
    uint2 packedGate =
        *reinterpret_cast<const uint2 *>(gate + col);
    half inputValues[4] = {
        __ushort_as_half((uint16_t)(packedInput.x & 0xffffu)),
        __ushort_as_half((uint16_t)(packedInput.x >> 16)),
        __ushort_as_half((uint16_t)(packedInput.y & 0xffffu)),
        __ushort_as_half((uint16_t)(packedInput.y >> 16)),
    };
    half gateValues[4] = {
        __ushort_as_half((uint16_t)(packedGate.x & 0xffffu)),
        __ushort_as_half((uint16_t)(packedGate.x >> 16)),
        __ushort_as_half((uint16_t)(packedGate.y & 0xffffu)),
        __ushort_as_half((uint16_t)(packedGate.y >> 16)),
    };
    float values[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
#ifdef CUDA_NO_TENSOR_CORE
        float gateFloat = __half2float(gateValues[item]);
        half siluGate = __float2half(
            gateFloat / (1.0f + expf(-gateFloat)));
#else
        half siluGate = __hdiv(
            gateValues[item],
            __hadd(__float2half(1.0f), hexp(-gateValues[item])));
#endif
        half rms = __float2half_rn(
            __half2float(inputValues[item]) * rowScale *
            __ldg(normWeight + col + item));
#ifdef CUDA_NO_TENSOR_CORE
        half rounded = __float2half(
            __half2float(rms) * __half2float(siluGate));
#else
        half rounded = __hmul(rms, siluGate);
#endif
        values[item] = __half2float(rounded);
    }

    float maxAbs =
        fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
              fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(
            maxAbs,
            __shfl_down_sync(0xffffffffu, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
    float scale =
        fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        scales[(size_t)head * rows + row] = scale;
    }
    float invScale = 1.0f / scale;
    size_t blockOffset =
        (size_t)row * gateHeads * channels +
        head * channels;
    uint32_t packed = FastllmCutlassPackFp8x4(
        values[0] * invScale, values[1] * invScale,
        values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(
        quant + blockOffset)[laneId] = packed;
}

// Fuse the exact 5120-wide RMSNorm used by Qwen3.5/3.6 with the following
// blockwise FP8 activation quantization.  The first phase deliberately
// preserves FastllmRMSNormHalfVirtual1024Kernel's virtual-thread reduction
// order.  The quantization phase rounds each normalized value through FP16
// before computing the per-128 scale, matching the materialized RMSNorm
// output consumed by FastllmCutlassQuantInputFp8PackedWarpKernel.  Some GDN
// projections also need that FP16 value for a second, non-FP8 projection;
// MaterializeNorm stores the same rounded value without another input pass.
template <bool MaterializeNorm>
__global__ __launch_bounds__(512)
void FastllmCutlassRMSNormQuantInputFp8Half5120Kernel(
    const half *__restrict__ input, const float *__restrict__ normWeight,
    half *__restrict__ normOutput,
    cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, float eps) {
    constexpr int kChannels = 5120;
    constexpr int kScaleCols = kChannels / 128;
    constexpr int kPhysicalThreads = 512;
    constexpr int kVirtualThreads = 1024;
    constexpr int kPhysicalWarps = kPhysicalThreads / 32;
    __shared__ float warpSums[kVirtualThreads / 32];
    __shared__ float rowScaleShared;

    int row = blockIdx.x;
    input += (size_t)row * kChannels;
    quant += (size_t)row * kChannels;
    if constexpr (MaterializeNorm) {
        normOutput += (size_t)row * kChannels;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    constexpr int kHalf2Channels = kChannels / 2;
    const half2 *input2 = reinterpret_cast<const half2 *>(input);

    float sum0 = 0.0f;
    for (int i = tid; i < kHalf2Channels; i += kVirtualThreads) {
        float2 value = __half22float2(input2[i]);
        sum0 += value.x * value.x + value.y * value.y;
    }
    float sum1 = 0.0f;
    for (int i = tid + kPhysicalThreads;
         i < kHalf2Channels; i += kVirtualThreads) {
        float2 value = __half22float2(input2[i]);
        sum1 += value.x * value.x + value.y * value.y;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    if (lane == 0) {
        warpSums[warp] = sum0;
        warpSums[warp + kPhysicalWarps] = sum1;
    }
    __syncthreads();

    if (warp == 0) {
        float value = warpSums[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            rowScaleShared = rsqrtf(value / kChannels + eps);
        }
    }
    __syncthreads();

    float rowScale = rowScaleShared;
    for (int group = warp; group < kScaleCols;
         group += kPhysicalWarps) {
        int col = group * 128 + lane * 4;
        uint2 packedInput =
            *reinterpret_cast<const uint2 *>(input + col);
        half inputValues[4] = {
            __ushort_as_half((uint16_t)(packedInput.x & 0xffffu)),
            __ushort_as_half((uint16_t)(packedInput.x >> 16)),
            __ushort_as_half((uint16_t)(packedInput.y & 0xffffu)),
            __ushort_as_half((uint16_t)(packedInput.y >> 16)),
        };
        half roundedValues[4];
        float values[4];
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            roundedValues[item] = __float2half_rn(
                __half2float(inputValues[item]) * rowScale *
                __ldg(normWeight + col + item));
            values[item] = __half2float(roundedValues[item]);
        }
        if constexpr (MaterializeNorm) {
            uint2 packedNorm;
            packedNorm.x =
                (uint32_t)__half_as_ushort(roundedValues[0]) |
                ((uint32_t)__half_as_ushort(roundedValues[1]) << 16);
            packedNorm.y =
                (uint32_t)__half_as_ushort(roundedValues[2]) |
                ((uint32_t)__half_as_ushort(roundedValues[3]) << 16);
            *reinterpret_cast<uint2 *>(normOutput + col) = packedNorm;
        }

        float maxAbs =
            fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                  fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            maxAbs = fmaxf(
                maxAbs,
                __shfl_down_sync(0xffffffffu, maxAbs, offset));
        }
        maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
        float scale =
            fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) {
            scales[(size_t)group * rows + row] = scale;
        }
        float invScale = 1.0f / scale;
        uint32_t packed = FastllmCutlassPackFp8x4(
            values[0] * invScale, values[1] * invScale,
            values[2] * invScale, values[3] * invScale);
        reinterpret_cast<uint32_t *>(quant + group * 128)[lane] =
            packed;
    }
}

__device__ inline float FastllmCutlassRoundedSwiglu(half gate, half up) {
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(gate);
    float y = __half2float(up);
    half rounded = __float2half((x / (1.0 + expf(-x))) * y);
#else
    half rounded = __hmul(__hdiv(gate, __hadd(__float2half(1.0), hexp(-gate))), up);
#endif
    return __half2float(rounded);
}

__device__ inline float FastllmCutlassRoundedSwiglu(__nv_bfloat16 gate, __nv_bfloat16 up) {
    float x = __bfloat162float(gate);
    float y = __bfloat162float(up);
    __nv_bfloat16 rounded = __float2bfloat16((x / (1.0f + expf(-x))) * y);
    return __bfloat162float(rounded);
}

template <typename T>
__device__ inline void FastllmCutlassLoad4RoundedSwiglu(
    const T *__restrict__ gatePtr, const T *__restrict__ upPtr, float (&values)[4]) {
    uint2 gatePacked = *reinterpret_cast<const uint2 *>(gatePtr);
    uint2 upPacked = *reinterpret_cast<const uint2 *>(upPtr);
    values[0] = FastllmCutlassRoundedSwiglu(
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.x & 0xffffu)),
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.x & 0xffffu)));
    values[1] = FastllmCutlassRoundedSwiglu(
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.x >> 16)),
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.x >> 16)));
    values[2] = FastllmCutlassRoundedSwiglu(
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.y & 0xffffu)),
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.y & 0xffffu)));
    values[3] = FastllmCutlassRoundedSwiglu(
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.y >> 16)),
        FastllmCutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.y >> 16)));
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(256) FastllmCutlassSwigluQuantInputFp8PackedWarpKernel(
    const T *__restrict__ gateup, cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, int cols, int gateupStride, int scaleCols) {
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * scaleCols;
    if (task >= totalTasks) {
        return;
    }

    int row = task / scaleCols;
    int group = task - row * scaleCols;
    int base = group * 128;
    size_t gateOffset = (size_t)row * gateupStride + base + laneId * 4;
    size_t blockOffset = (size_t)row * cols + base;

    float values[4];
    FastllmCutlassLoad4RoundedSwiglu(gateup + gateOffset, gateup + gateOffset + cols, values);

    float maxAbs = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                         fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffff, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffff, maxAbs, 0);

    float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        scales[(size_t)group * rows + row] = scale;
    }
    float invScale = 1.0f / scale;

    uint32_t packed = FastllmCutlassPackFp8x4(values[0] * invScale, values[1] * invScale,
                                             values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(quant + blockOffset)[laneId] = packed;
}

static bool FastllmCutlassUseWarpQuant() {
    static const bool enabled = []() {
        const char *env = std::getenv("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_WARP_QUANT");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }();
    return enabled;
}

static bool FastllmCutlassUseFusedSwigluQuant() {
    static const bool enabled = []() {
        const char *env = std::getenv("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_SWIGLU_QUANT");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }();
    return enabled;
}

static int FastllmCutlassEnvInt(const char *name, int fallback) {
    const char *v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    char *end = nullptr;
    long value = std::strtol(v, &end, 10);
    if (end == v || value <= 0 || value > 4096) {
        return fallback;
    }
    return (int)value;
}

template <typename T>
__global__ void FastllmCutlassAddFloatBiasKernel(T *output, const float *bias, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)blockDim.x * gridDim.x) {
        int col = idx % cols;
        float v = FastllmCutlassToFloat(output[idx]) + bias[col];
        output[idx] = T(v);
    }
}

static bool FastllmCutlassEnsureScratch(
    int rows, int cols, cudaStream_t stream, FastllmCutlassFp8Scratch *&scratch) {
    int scaleCols = (cols + 127) / 128;
    size_t inputElems = (size_t)rows * cols;
    size_t scaleElems = (size_t)rows * scaleCols;
    int device = FastllmCudaGetDevice();
    FastllmCutlassFp8Scratch *entry = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_cutlassScratchMutex);
        entry = &g_cutlassScratchByDevice[device];
    }
    std::lock_guard<std::mutex> guard(entry->mutex);
    auto &deviceScratch = *entry;
    if (FastllmCutlassIsStreamCapturing(stream) &&
        (deviceScratch.inputElems < inputElems || deviceScratch.scaleElems < scaleElems)) {
        return false;
    }
    if (deviceScratch.inputElems < inputElems) {
        cutlass::float_e4m3_t *newInput =
            (cutlass::float_e4m3_t*)FastllmCudaMalloc(inputElems);
        if (newInput == nullptr) {
            return false;
        }
        if (deviceScratch.input != nullptr) {
            deviceScratch.retiredInputs.push_back(deviceScratch.input);
        }
        deviceScratch.input = newInput;
        deviceScratch.inputElems = inputElems;
    }
    if (deviceScratch.scaleElems < scaleElems) {
        float *newInputScales =
            (float*)FastllmCudaMalloc(scaleElems * sizeof(float));
        if (newInputScales == nullptr) {
            return false;
        }
        if (deviceScratch.inputScales != nullptr) {
            deviceScratch.retiredInputScales.push_back(deviceScratch.inputScales);
        }
        deviceScratch.inputScales = newInputScales;
        deviceScratch.scaleElems = scaleElems;
    }
    scratch = &deviceScratch;
    return scratch->input != nullptr && scratch->inputScales != nullptr;
}

static bool FastllmCutlassEnsureWeightCache(
    fastllm::Data &weight, int inFeatures, int outFeatures,
    cudaStream_t stream, FastllmCutlassFp8WeightCache *&cache) {
    // FP8 Marlin warmup repacks cudaData in place. CUTLASS aliases cudaData
    // as row-major FP8, so accepting that layout silently produces bad logits.
    if (FastllmCudaHasFp8MarlinLayout(weight)) {
        return false;
    }
    const void *key = weight.cudaData;
    if (key == nullptr || weight.scales.empty() || weight.blockM != 128 || weight.blockK != 128) {
        return false;
    }
    int device = FastllmCudaGetDevice();
    FastllmCutlassFp8WeightCache *entryPtr = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_cutlassWeightMutex);
        entryPtr = &g_cutlassWeightCache[std::make_pair(device, key)];
    }
    std::lock_guard<std::mutex> guard(entryPtr->mutex);
    auto &entry = *entryPtr;
    if (entry.weightTN != nullptr &&
        entry.inFeatures == inFeatures && entry.outFeatures == outFeatures &&
        entry.blockM == weight.blockM && entry.blockK == weight.blockK &&
        entry.hostScales == weight.scales.data() && entry.scaleCount == weight.scales.size()) {
        cache = &entry;
        return true;
    }
    if (FastllmCutlassIsStreamCapturing(stream)) {
        return false;
    }
    if (entry.weightTN != nullptr && entry.ownsWeightTN) {
        FastllmCudaFree(entry.weightTN);
    }
    entry.weightTN = nullptr;
    entry.ownsWeightTN = false;
    if (entry.weightScales != nullptr) {
        FastllmCudaFree(entry.weightScales);
        entry.weightScales = nullptr;
    }

    size_t scaleBytes = weight.scales.size() * sizeof(float);
    // CUTLASS consumes FastLLM's native packed [out][in] FP8 bytes directly.
    // Keep an alias here; allocating another weightTN copy doubles FP8 weight VRAM.
    entry.weightTN = (cutlass::float_e4m3_t*)weight.cudaData;
    entry.ownsWeightTN = false;
    entry.weightScales = (float*)FastllmCudaMalloc(scaleBytes);
    if (entry.weightTN == nullptr || entry.weightScales == nullptr) {
        return false;
    }
    // CUTLASS SFB layout for B scales matches FastLLM's native
    // [out_block][in_block] row-major order.
    cudaError_t state = cudaMemcpyAsync(entry.weightScales, weight.scales.data(), scaleBytes,
                                        cudaMemcpyHostToDevice, stream);
    if (state != cudaSuccess) {
        return false;
    }
    state = cudaStreamSynchronize(stream);
    if (state != cudaSuccess) {
        return false;
    }
    entry.inFeatures = inFeatures;
    entry.outFeatures = outFeatures;
    entry.blockM = weight.blockM;
    entry.blockK = weight.blockK;
    entry.hostScales = weight.scales.data();
    entry.scaleCount = weight.scales.size();
    cache = &entry;
    return true;
}

// One CTA per 16 output columns. Each warp computes two K blocks and
// the first warp combines them in the same order as the CUTLASS GEMM.
constexpr int kDownWarps = 24;
__global__ void FastllmFp8Down8x2048(
        const uint8_t *__restrict__ x, const uint8_t *__restrict__ w,
        const float *__restrict__ sx, const float *__restrict__ sw,
        __nv_bfloat16 *__restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int K = 6144, N = 2048, groups = K / 128;
    const int lane = threadIdx.x & 31, quad = lane & 3, row = lane / 4;
    const int col = 16 * blockIdx.x;
    __shared__ float4 partial[groups][32];
    __shared__ float2 scales[groups][4];
#pragma unroll
    for (int g = threadIdx.x / 32; g < groups; g += kDownWarps) {
        const int k = 128 * g + 4 * quad;
        auto load = [&](const uint8_t *p, int i, int offset) {
            return *reinterpret_cast<const uint32_t *>(p + i * K + k + offset);
        };
        float4 d = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 128; j += 32) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(load(w, col + row, j)), "r"(load(w, col + row + 8, j)),
                  "r"(load(w, col + row, j + 16)), "r"(load(w, col + row + 8, j + 16)),
                  "r"(load(x, row, j)), "r"(load(x, row, j + 16)));
        }
        partial[g][lane] = d;
        if (lane < 4) {
            const float2 t = reinterpret_cast<const float2 *>(sx)[g * 4 + lane];
            const float v = sw[(col / 128) * groups + g];
            scales[g][lane] = make_float2(t.x * v, t.y * v);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float4 v = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            const auto d = partial[g][lane];
            const auto s = scales[g][quad];
            v.x = fmaf(d.x, s.x, v.x); v.y = fmaf(d.y, s.y, v.y);
            v.z = fmaf(d.z, s.x, v.z); v.w = fmaf(d.w, s.y, v.w);
        }
        out += (quad * 2) * N + col + row;
        out[0] = __float2bfloat16_rn(v.x);
        out[N] = __float2bfloat16_rn(v.y);
        out[8] = __float2bfloat16_rn(v.z);
        out[N + 8] = __float2bfloat16_rn(v.w);
    }
#endif
}

__device__ __forceinline__ uint4 FastllmFp8DecodeLdCsU4(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4 *>(p);
#endif
}

// Generalized zero-SMEM prefetched SM120 FP8-TC m16n8k32 split-N decode kernel for B=8..16.
// Saturates all 110 SMs (N/16 = 416..544 CTAs) with 0 register spills and 128-bit .cs weight loads.
template<int BT, int WARPS>
__global__ __launch_bounds__(WARPS * 32, 4)
void FastllmFp8DecodeNoSmemPrefetchKernel(
        const uint8_t *__restrict__ x,
        const uint8_t *__restrict__ w,
        const float *__restrict__ sx,
        const float *__restrict__ sw,
        __nv_bfloat16 *__restrict__ out,
        int B, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int col = blockIdx.x * 16;
    if (col >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = lane >> 2;
    const int quad = lane & 3;
    const int groups = K >> 7;
    const uint8_t *w0 = w + size_t(col + row) * K;
    const uint8_t *w1 = w + size_t(col + row + 8) * K;
    const float *swRow = sw + size_t(col >> 7) * groups;

    int tok[BT];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) tok[bt] = min(bt * 8 + row, B - 1);

    float4 sum[BT];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) sum[bt] = {0.f, 0.f, 0.f, 0.f};

    uint4 lw0a, lw1a, lw0b, lw1b;
    if (warp < groups) {
        int k0 = warp * 128 + quad * 16;
        lw0a = FastllmFp8DecodeLdCsU4(w0 + k0);      lw1a = FastllmFp8DecodeLdCsU4(w1 + k0);
        lw0b = FastllmFp8DecodeLdCsU4(w0 + k0 + 64); lw1b = FastllmFp8DecodeLdCsU4(w1 + k0 + 64);
    }

#pragma unroll 1
    for (int g = warp; g < groups; g += WARPS) {
        const float wScale = __ldg(swRow + g);
        const int nextG = g + WARPS;
        uint4 nw0a, nw1a, nw0b, nw1b;
        if (nextG < groups) {
            int kN = nextG * 128 + quad * 16;
            nw0a = FastllmFp8DecodeLdCsU4(w0 + kN);      nw1a = FastllmFp8DecodeLdCsU4(w1 + kN);
            nw0b = FastllmFp8DecodeLdCsU4(w0 + kN + 64); nw1b = FastllmFp8DecodeLdCsU4(w1 + kN + 64);
        }
        int k0 = g * 128 + quad * 16;
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            float4 d = {0.f, 0.f, 0.f, 0.f};
            uint4 lxa = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0);
            uint4 lxb = *reinterpret_cast<const uint4 *>(x + size_t(tok[bt]) * K + k0 + 64);
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(lw0a.x), "r"(lw1a.x), "r"(lw0a.y), "r"(lw1a.y), "r"(lxa.x), "r"(lxa.y));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(lw0a.z), "r"(lw1a.z), "r"(lw0a.w), "r"(lw1a.w), "r"(lxa.z), "r"(lxa.w));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(lw0b.x), "r"(lw1b.x), "r"(lw0b.y), "r"(lw1b.y), "r"(lxb.x), "r"(lxb.y));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(lw0b.z), "r"(lw1b.z), "r"(lw0b.w), "r"(lw1b.w), "r"(lxb.z), "r"(lxb.w));
            int t0 = min(bt * 8 + quad * 2, B - 1);
            int t1 = min(bt * 8 + quad * 2 + 1, B - 1);
            float s0 = __ldg(sx + size_t(g) * B + t0) * wScale;
            float s1 = __ldg(sx + size_t(g) * B + t1) * wScale;
            sum[bt].x = fmaf(d.x, s0, sum[bt].x);
            sum[bt].y = fmaf(d.y, s1, sum[bt].y);
            sum[bt].z = fmaf(d.z, s0, sum[bt].z);
            sum[bt].w = fmaf(d.w, s1, sum[bt].w);
        }
        lw0a = nw0a; lw1a = nw1a; lw0b = nw0b; lw1b = nw1b;
    }
    __shared__ float4 sm[BT][WARPS][32];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) sm[bt][warp][lane] = sum[bt];
    __syncthreads();
    if (warp < BT) {
        int bt = warp;
        float4 v = sm[bt][0][lane];
#pragma unroll
        for (int wIdx = 1; wIdx < WARPS; ++wIdx) {
            float4 tmp = sm[bt][wIdx][lane];
            v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
        }
        int t0 = bt * 8 + quad * 2;
        if (t0 < B) {
            out[size_t(t0) * N + col + row]     = __float2bfloat16_rn(v.x);
            out[size_t(t0) * N + col + row + 8] = __float2bfloat16_rn(v.z);
        }
        if (t0 + 1 < B) {
            out[size_t(t0 + 1) * N + col + row]     = __float2bfloat16_rn(v.y);
            out[size_t(t0 + 1) * N + col + row + 8] = __float2bfloat16_rn(v.w);
        }
    }
#endif
}

static bool TryFastllmFp8DecodeSplitN(
        const void *quantInput, const void *weightTN,
        const float *inputScales, const float *weightScales,
        __nv_bfloat16 *outputData, int n, int m, int k, cudaStream_t stream) {
    if (FastllmCudaRuntimeArch() != 120 || n < 8 || n > 16 || m < 2048 || k < 2048 ||
        (m % 128) != 0 || (k % 16) != 0 ||
        ((reinterpret_cast<uintptr_t>(quantInput) | reinterpret_cast<uintptr_t>(weightTN)) & 15) != 0) {
        return false;
    }
    if (n <= 8) {
        FastllmFp8DecodeNoSmemPrefetchKernel<1, 4><<<k / 16, 128, 0, stream>>>(
            static_cast<const uint8_t *>(quantInput), static_cast<const uint8_t *>(weightTN),
            inputScales, weightScales, outputData, n, m, k);
    } else {
        FastllmFp8DecodeNoSmemPrefetchKernel<2, 4><<<k / 16, 128, 0, stream>>>(
            static_cast<const uint8_t *>(quantInput), static_cast<const uint8_t *>(weightTN),
            inputScales, weightScales, outputData, n, m, k);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <typename Gemm>
static bool FastllmRunCutlassFp8Blockwise(
    cutlass::float_e4m3_t *input, cutlass::float_e4m3_t *weightTN,
    float *inputScales, float *weightScales, typename Gemm::ElementD *output,
    int batch, int outFeatures, int inFeatures, cudaStream_t stream) {
    static constexpr bool swapAB = Gemm::swap_ab;
    using GemmKernel = typename Gemm::GemmKernel;
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideC = typename GemmKernel::StrideC;
    using StrideD = typename GemmKernel::StrideD;
    using LayoutSFA = typename Gemm::LayoutSFA;
    using LayoutSFB = typename Gemm::LayoutSFB;
    using ScaleConfig = typename Gemm::ScaleConfig;

    StrideA aStride = cutlass::make_cute_packed_stride(
        StrideA{}, cute::make_shape(batch, inFeatures, 1));
    StrideB bStride = cutlass::make_cute_packed_stride(
        StrideB{}, cute::make_shape(outFeatures, inFeatures, 1));
    StrideC cStride = cutlass::make_cute_packed_stride(
        StrideC{}, swapAB ? cute::make_shape(outFeatures, batch, 1)
                          : cute::make_shape(batch, outFeatures, 1));
    StrideD dStride = cutlass::make_cute_packed_stride(
        StrideD{}, swapAB ? cute::make_shape(outFeatures, batch, 1)
                          : cute::make_shape(batch, outFeatures, 1));

    LayoutSFA layoutSFA = swapAB
        ? ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(outFeatures, batch, inFeatures, 1))
        : ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(batch, outFeatures, inFeatures, 1));
    LayoutSFB layoutSFB = swapAB
        ? ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(outFeatures, batch, inFeatures, 1))
        : ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(batch, outFeatures, inFeatures, 1));

    typename GemmKernel::MainloopArguments mainloopArgs{};
    mainloopArgs.layout_SFA = layoutSFA;
    mainloopArgs.layout_SFB = layoutSFB;
    if constexpr (swapAB) {
        mainloopArgs.ptr_A = weightTN;
        mainloopArgs.dA = bStride;
        mainloopArgs.ptr_B = input;
        mainloopArgs.dB = aStride;
        mainloopArgs.ptr_SFA = weightScales;
        mainloopArgs.ptr_SFB = inputScales;
    } else {
        mainloopArgs.ptr_A = input;
        mainloopArgs.dA = aStride;
        mainloopArgs.ptr_B = weightTN;
        mainloopArgs.dB = bStride;
        mainloopArgs.ptr_SFA = inputScales;
        mainloopArgs.ptr_SFB = weightScales;
    }

    auto problemShape = swapAB ? cute::make_shape(outFeatures, batch, inFeatures, 1)
                               : cute::make_shape(batch, outFeatures, inFeatures, 1);
    typename GemmKernel::EpilogueArguments epilogueArgs{{}, output, cStride, output, dStride};
    cutlass::KernelHardwareInfo hwInfo;
    const int device = FastllmCudaGetDevice();
    hwInfo.device_id = device;
    static int sCachedSmCount[64] = {};
    int smCount = (device >= 0 && device < 64) ? sCachedSmCount[device] : 0;
    if (smCount <= 0) {
        smCount = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
        if (device >= 0 && device < 64 && smCount > 0) sCachedSmCount[device] = smCount;
    }
    hwInfo.sm_count = smCount;

    typename GemmKernel::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problemShape,
        mainloopArgs,
        epilogueArgs,
        hwInfo};

    using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    GemmOp gemm;
    cutlass::Status status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        return false;
    }
    size_t workspaceBytes = GemmOp::get_workspace_size(args);
    void *workspace = nullptr;
    if (workspaceBytes > 0) {
        if (FastllmCutlassIsStreamCapturing(stream)) {
            return false;
        }
        workspace = FastllmCudaMalloc(workspaceBytes);
        if (workspace == nullptr) {
            return false;
        }
    }
    status = gemm.run(args, workspace, stream);
    if (workspace != nullptr) {
        FastllmCudaFree(workspace);
    }
    return status == cutlass::Status::kSuccess;
}

template <bool ExactResidual = false, typename OutType>
static bool FastllmDispatchCutlassFp8Blockwise(
    cutlass::float_e4m3_t *input, cutlass::float_e4m3_t *weightTN,
    float *inputScales, float *weightScales, OutType *output,
    int batch, int outFeatures, int inFeatures, cudaStream_t stream) {
    // The SM120 ping-pong blockwise kernel can produce run-to-run differences
    // for Qwen3.5's wide projections (for example a 92-token prefill), which
    // is enough to change greedy decoding. Use the deterministic SwapAB path.
    if (batch <= 256) {
        // Wide projections can fill the device with fewer CTAs and reuse each
        // weight tile across more rows. Keep narrow and short GEMMs on 32 rows.
        if (batch >= 192 && outFeatures >= 4096 && inFeatures >= 4096) {
            using Gemm = typename FastllmSm120Fp8SwapABConfig<OutType, ExactResidual, 64>::Gemm;
            return FastllmRunCutlassFp8Blockwise<Gemm>(
                input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
        }
        if (batch >= 2048 && outFeatures == 4096 && inFeatures == 2048) {
        using SwGemm = typename FastllmSm120Fp8SwapABConfig<OutType, ExactResidual, 64>::Gemm;
        return FastllmRunCutlassFp8Blockwise<SwGemm>(
            input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
    }
    using Gemm =
            typename FastllmSm120Fp8SwapABConfig<OutType, ExactResidual, 32>::Gemm;
        return FastllmRunCutlassFp8Blockwise<Gemm>(
            input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
    }
    using Gemm =
        typename FastllmSm120Fp8DefaultConfig<OutType, ExactResidual>::Gemm;
    return FastllmRunCutlassFp8Blockwise<Gemm>(
        input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
}

} // namespace fastllm_cuda_cutlass_fp8

#endif

// The verifier and HC carry FP32 residuals. Quantize directly from them and
// store the FP32 accumulator, including when replaying with graph-owned scratch.
bool fastllm::qwen4::TryBlockFp8Projection(const Data &input, Data &weight, Data &output, bool fullDraftHead) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (input.dataType != FLOAT32 || input.dims.empty() || weight.dataType != FP8_E4M3 ||
        weight.dims.size() != 2 || weight.blockM != 128 || weight.blockK != 128) return false;
    const int width = weight.dims[1], columns = weight.dims[0];
    if (width <= 0 || columns <= 0 || width % 128 || columns % 128 || input.dims.back() != width ||
        weight.scales.size() != size_t(columns / 128) * (width / 128)) return false;
    const int device = FastllmCudaGetDevice();
    if (!cuda::low_latency::DenseData(input, device) || !cuda::low_latency::DenseData(weight, device) ||
        cuda::low_latency::DataOverlap(output, input) || cuda::low_latency::DataOverlap(output, weight) ||
        !FastllmCutlassFp8CompiledForRuntimeArch(FastllmCudaRuntimeArch())) return false;
    const auto rowCount = input.Count(0) / width;
    if (!rowCount || rowCount > INT_MAX / (width / 128)) return false;
    // A full draft vocabulary fills the GPU along its output axis even with two
    // requests. Reuse the weight tiles across rows; a single row favors GEMV.
    if (!(fullDraftHead ? CudaCutlassFp8Allowed(int(rowCount), 2) : CudaCutlassFp8Allowed(int(rowCount))))
        return false;
    const int rows = int(rowCount), blocks = rows * (width / 128);
    cudaStream_t stream = cudaStreamPerThread;
    if (FastllmCudaHasFp8MarlinLayout(weight)) return false;
    auto *weightScales = FastllmCudaBlockFp8Scales(weight);
    if (!weightScales) return false;
    void *scratch = nullptr;
    if (FastllmCudaTryMalloc(&scratch, size_t(rows) * width + size_t(blocks) * sizeof(float)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS || !scratch) return false;
    std::unique_ptr<void, decltype(&FastllmCudaFree)> lease(scratch, FastllmCudaFree);
    auto *packed = static_cast<cutlass::float_e4m3_t *>(scratch);
    auto *scales = reinterpret_cast<float *>(packed + size_t(rows) * width);
    auto shape = input.dims;
    shape.back() = columns;
    if (!PrepareOutput(output, FLOAT32, shape, device)) return false;
    constexpr int warps = 8;
    FastllmCutlassQuantInputFp8PackedWarpKernel<float, warps><<<1 + (blocks - 1) / warps, 256, 0, stream>>>(
        static_cast<const float *>(input.cudaData), packed, scales, rows, width, width / 128);
    checkCudaErrors("block FP8 projection activation quantization", cudaGetLastError());
    return FastllmDispatchCutlassFp8Blockwise(packed, static_cast<cutlass::float_e4m3_t *>(weight.cudaData),
        scales, weightScales,
        static_cast<float *>(output.cudaData), rows, columns, width, stream);
#else
    return false;
#endif
}

static bool FastllmCudaCutlassLinearFP8E4M3Block128Impl(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k, bool exactResidual, fastllm::Data *second = nullptr) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;

    if (n <= 0 || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        output.dataType != input.dataType ||
        (input.dataType != fastllm::DataType::FLOAT16 &&
         input.dataType != fastllm::DataType::BFLOAT16) ||
        (exactResidual && (input.dataType != fastllm::DataType::FLOAT16 || !bias.dims.empty() ||
                           output.dataDevice != fastllm::DataDevice::CUDA || output.cudaData == nullptr ||
                           output.Count(0) != (uint64_t)n * k)) ||
        (bias.dims.size() > 0 && bias.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }
    int arch = FastllmCudaRuntimeArch();
    if (!FastllmCutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    FastllmCutlassFp8Scratch *scratch = nullptr;
    FastllmCutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureScratch(n, m, stream, scratch) ||
        !FastllmCutlassEnsureWeightCache(weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = FastllmCudaPrepareInput(input);
    void *outputData = FastllmCudaPrepareOutput(output);
    if (inputData == nullptr || outputData == nullptr) {
        FastllmCudaFinishInput(input, inputData);
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    int scaleCols = (m + 127) / 128;
    if (FastllmCutlassUseWarpQuant() && (m % 128) == 0) {
        constexpr int warpQuantWarps = 8;
        int tasks = n * scaleCols;
        dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
        if (input.dataType == fastllm::DataType::FLOAT16) {
            FastllmCutlassQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                (const half*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            FastllmCutlassQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    } else {
        dim3 grid(n, scaleCols);
        if (input.dataType == fastllm::DataType::FLOAT16) {
            FastllmCutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                (const half*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            FastllmCutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaFinishInput(input, inputData);
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    bool ok = false;
    if (input.dataType == fastllm::DataType::FLOAT16) {
        if (exactResidual) {
            ok = FastllmDispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            FastllmCutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (half*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    } else {
        const int width = second ? output.dims.back() : k;
        if (arch == 120 && n == 8 && m == 6144 && k == 2048 && !second &&
            (reinterpret_cast<uintptr_t>(cache->weightTN) & 3) == 0) {
            FastllmFp8Down8x2048<<<k / 16, kDownWarps * 32, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(scratch->input),
                reinterpret_cast<const uint8_t *>(cache->weightTN),
                scratch->inputScales, cache->weightScales, static_cast<__nv_bfloat16 *>(outputData));
            ok = cudaGetLastError() == cudaSuccess;
        } else if (!second && TryFastllmFp8DecodeSplitN(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                static_cast<__nv_bfloat16 *>(outputData), n, m, k, stream)) {
            ok = true;
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::bfloat16_t*)outputData, n, width, m, stream);
        }
        if (ok && second) {
            // The joined weight and its scale plane have the same row-block boundary.
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN + size_t(width) * m, scratch->inputScales,
                cache->weightScales + size_t(width / 128) * (m / 128),
                static_cast<cutlass::bfloat16_t *>(second->cudaData), n, k - width, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            FastllmCutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (__nv_bfloat16*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    }

    FastllmCudaFinishInput(input, inputData);
    FastllmCudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, bias, output, n, m, k, false);
}

bool FastllmCudaCutlassCanLinearFP8E4M3Block128(
    const fastllm::Data &weight, fastllm::DataType actType, int n, int m, int k) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (!fastllm::CudaCutlassFp8Allowed(n) || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0) return false;
    if (actType != fastllm::DataType::FLOAT16 && actType != fastllm::DataType::BFLOAT16) return false;
    if (weight.dataDevice != fastllm::DataDevice::CUDA || weight.cudaData == nullptr ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        FastllmCudaHasFp8MarlinLayout(weight)) return false;
    const int arch = FastllmCudaRuntimeArch();
    return FastllmCutlassFp8CompiledForRuntimeArch(arch);
#else
    (void)weight; (void)actType; (void)n; (void)m; (void)k;
    return false;
#endif
}

bool FastllmCudaCutlassAcquireFp8InputScratch(int rows, int cols, void **quantOut, float **scalesOut) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (!quantOut || !scalesOut || rows <= 0 || cols <= 0 || (cols % 128) != 0) return false;
    const int arch = FastllmCudaRuntimeArch();
    if (!FastllmCutlassFp8CompiledForRuntimeArch(arch) || !FastllmCutlassUseWarpQuant()) return false;
    FastllmCutlassFp8Scratch *scratch = nullptr;
    if (!FastllmCutlassEnsureScratch(rows, cols, 0, scratch)) return false;
    *quantOut = scratch->input;
    *scalesOut = scratch->inputScales;
    return true;
#else
    (void)rows; (void)cols; (void)quantOut; (void)scalesOut;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
    const void *quantInput, const float *inputScales, fastllm::Data &weight,
    fastllm::Data &output, int n, int m, int k) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (!quantInput || !inputScales || !FastllmCudaCutlassCanLinearFP8E4M3Block128(weight, output.dataType, n, m, k) ||
        output.dataDevice != fastllm::DataDevice::CUDA || output.cudaData == nullptr) return false;
    FastllmCutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureWeightCache(weight, m, k, stream, cache)) return false;
    void *outputData = FastllmCudaPrepareOutput(output);
    if (!outputData) return false;
    bool ok = false;
    if (output.dataType == fastllm::DataType::FLOAT16) {
        ok = FastllmDispatchCutlassFp8Blockwise(
            const_cast<cutlass::float_e4m3_t *>(static_cast<const cutlass::float_e4m3_t *>(quantInput)),
            cache->weightTN, const_cast<float *>(inputScales), cache->weightScales,
            static_cast<cutlass::half_t *>(outputData), n, k, m, stream);
    } else {
        if (TryFastllmFp8DecodeSplitN(
                quantInput, cache->weightTN, inputScales, cache->weightScales,
                static_cast<__nv_bfloat16 *>(outputData), n, m, k, stream)) {
            ok = true;
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                const_cast<cutlass::float_e4m3_t *>(static_cast<const cutlass::float_e4m3_t *>(quantInput)),
                cache->weightTN, const_cast<float *>(inputScales), cache->weightScales,
                static_cast<cutlass::bfloat16_t *>(outputData), n, k, m, stream);
        }
    }
    FastllmCudaFinishOutput(output, outputData);
    return ok;
#else
    (void)quantInput; (void)inputScales; (void)weight; (void)output; (void)n; (void)m; (void)k;
    return false;
#endif
}

bool FastllmCudaBFloat16FP8GatedProjection(const fastllm::Data &input, const fastllm::Data &gate,
        fastllm::Data &weight, fastllm::Data &output, int gateStride, int gateOffset) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (input.dataType != fastllm::BFLOAT16 || gate.dataType != input.dataType ||
        output.dataType != input.dataType || !input.cudaData || !gate.cudaData || !output.cudaData ||
        input.dims.empty() || input.dims.back() <= 0 ||
        weight.dims.size() != 2 || weight.dims[1] != input.dims.back() ||
        (reinterpret_cast<uintptr_t>(input.cudaData) | reinterpret_cast<uintptr_t>(gate.cudaData)) % 8)
        return false;
    const int m = input.dims.back(), k = weight.dims[0];
    const auto rows = input.Count(0) / m;
    if (gateStride > 0) {
        if (gateOffset < 0 || gateOffset + m > gateStride || (gateOffset & 3) != 0 ||
            (gateStride & 3) != 0 || gate.Count(0) != rows * gateStride) return false;
    } else if (input.Count(0) != gate.Count(0)) {
        return false;
    }
    if (rows < 8 || rows > INT_MAX || output.Count(0) != rows * k ||
        !FastllmCudaCutlassCanLinearFP8E4M3Block128(weight, input.dataType, rows, m, k)) return false;
    void *packed = nullptr;
    float *scales = nullptr;
    if (!FastllmCudaCutlassAcquireFp8InputScratch(rows, m, &packed, &scales)) return false;
    constexpr int warps = 8;
    const int groups = m / 128;
    FastllmCutlassQuantInputFp8PackedWarpKernel<__nv_bfloat16, warps, true>
        <<<(rows * groups + warps - 1) / warps, 32 * warps>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData), static_cast<cutlass::float_e4m3_t *>(packed),
            scales, rows, m, groups, static_cast<const __nv_bfloat16 *>(gate.cudaData), gateStride, gateOffset);
    return cudaGetLastError() == cudaSuccess &&
        FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(packed, scales, weight, output, rows, m, k);
#else
    (void)gateStride; (void)gateOffset;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128Multi(
    const fastllm::Data &input, fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
    const std::function<void()> &afterQuantize, const std::function<void(int)> &afterEach) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    if (count < 2 || count > 8 || !weights || !outputs || input.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || input.dims.empty() ||
        (input.dataType != fastllm::DataType::FLOAT16 && input.dataType != fastllm::DataType::BFLOAT16)) {
        return false;
    }
    const int m = input.dims.back();
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > INT_MAX) return false;
    const int n = static_cast<int>(n64);
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || weights[i]->dims.size() != 2 || weights[i]->dims[1] != m ||
            outputs[i]->dataType != input.dataType || outputs[i]->dataDevice != fastllm::DataDevice::CUDA ||
            outputs[i]->cudaData == nullptr) return false;
        if (!FastllmCudaCutlassCanLinearFP8E4M3Block128(*weights[i], input.dataType, n, m, weights[i]->dims[0]))
            return false;
    }

    FastllmCutlassFp8Scratch *scratch = nullptr;
    FastllmCutlassFp8WeightCache *caches[8] = {};
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureScratch(n, m, stream, scratch)) return false;
    for (int i = 0; i < count; ++i) {
        if (!FastllmCutlassEnsureWeightCache(*weights[i], m, weights[i]->dims[0], stream, caches[i]))
            return false;
    }

    void *inputData = FastllmCudaPrepareInput(input);
    if (!inputData) return false;
    const int scaleCols = (m + 127) / 128;
    if (FastllmCutlassUseWarpQuant() && (m % 128) == 0) {
        constexpr int warpQuantWarps = 8;
        const int tasks = n * scaleCols;
        dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
        if (input.dataType == fastllm::DataType::FLOAT16) {
            FastllmCutlassQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                static_cast<const half *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            FastllmCutlassQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    } else {
        dim3 grid(n, scaleCols);
        if (input.dataType == fastllm::DataType::FLOAT16) {
            FastllmCutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                static_cast<const half *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            FastllmCutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    }
    FastllmCudaFinishInput(input, inputData);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (afterQuantize) afterQuantize();

    bool ok = true;
    for (int i = 0; i < count && ok; ++i) {
        const int k = weights[i]->dims[0];
        void *outputData = FastllmCudaPrepareOutput(*outputs[i]);
        if (!outputData) { ok = false; break; }
        if (input.dataType == fastllm::DataType::FLOAT16) {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, caches[i]->weightTN, scratch->inputScales, caches[i]->weightScales,
                static_cast<cutlass::half_t *>(outputData), n, k, m, stream);
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, caches[i]->weightTN, scratch->inputScales, caches[i]->weightScales,
                static_cast<cutlass::bfloat16_t *>(outputData), n, k, m, stream);
        }
        FastllmCudaFinishOutput(*outputs[i], outputData);
        if (ok && afterEach) afterEach(i);
    }
    return ok;
#else
    (void)input; (void)weights; (void)outputs; (void)count; (void)afterQuantize; (void)afterEach;
    return false;
#endif
}

bool FastllmCudaCutlassBf16Fp8Split(const fastllm::Data &input, fastllm::Data &weight,
                                    fastllm::Data &left, fastllm::Data &right) {
    if (input.dims.size() != 2 || weight.dims.size() != 2 || left.dims.size() != 2 || right.dims.size() != 2 ||
        input.dataType != fastllm::BFLOAT16 || left.dataType != input.dataType || right.dataType != input.dataType ||
        !left.cudaData || !right.cudaData || input.dims[0] != left.dims[0] || input.dims[0] != right.dims[0] ||
        input.dims[1] != weight.dims[1] || left.dims[1] + right.dims[1] != weight.dims[0] ||
        left.dims[1] <= 0 || right.dims[1] <= 0 || left.dims[1] % 128 || right.dims[1] % 128) return false;
    return FastllmCudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, fastllm::Data(), left, input.dims[0], input.dims[1], weight.dims[0], false, &right);
}

bool FastllmCudaCutlassLinearFP8E4M3Block128Add(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, bias, output, n, m, k, true);
}

static bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
    const fastllm::Data &input, fastllm::Data &normWeight, float eps,
    fastllm::Data *normOutput,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;

    if (!FastllmCutlassUseWarpQuant() ||
        n < 64 || m != 5120 || k <= 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || normWeight.cudaData == nullptr ||
        weight.cudaData == nullptr || output.cudaData == nullptr ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        output.dataType != fastllm::DataType::FLOAT16 ||
        input.dims.empty() || input.dims.back() != m ||
        (normOutput != nullptr &&
         (normOutput->cudaData == nullptr ||
          normOutput->dataType != fastllm::DataType::FLOAT16 ||
          normOutput->dims != input.dims)) ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        normWeight.Count(0) != m ||
        weight.dims.size() != 2 ||
        weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 ||
        weight.scales.empty() ||
        (bias.dims.size() > 0 &&
         bias.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }
    int arch = FastllmCudaRuntimeArch();
    if (!FastllmCutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    FastllmCutlassFp8Scratch *scratch = nullptr;
    FastllmCutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureScratch(n, m, stream, scratch) ||
        !FastllmCutlassEnsureWeightCache(
            weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = FastllmCudaPrepareInput(input);
    void *outputData = FastllmCudaPrepareOutput(output);
    void *normOutputData = normOutput == nullptr ?
        nullptr : FastllmCudaPrepareOutput(*normOutput);
    if (inputData == nullptr || outputData == nullptr ||
        (normOutput != nullptr && normOutputData == nullptr)) {
        FastllmCudaFinishInput(input, inputData);
        if (normOutput != nullptr) {
            FastllmCudaFinishOutput(*normOutput, normOutputData);
        }
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    if (normOutput != nullptr) {
        FastllmCutlassRMSNormQuantInputFp8Half5120Kernel<true>
            <<<n, 512, 0, stream>>>(
                (const half *)inputData,
                (const float *)normWeight.cudaData,
                (half *)normOutputData,
                scratch->input, scratch->inputScales, n, eps);
    } else {
        FastllmCutlassRMSNormQuantInputFp8Half5120Kernel<false>
            <<<n, 512, 0, stream>>>(
                (const half *)inputData,
                (const float *)normWeight.cudaData,
                nullptr,
                scratch->input, scratch->inputScales, n, eps);
    }
    bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        ok = FastllmDispatchCutlassFp8Blockwise(
            scratch->input, cache->weightTN,
            scratch->inputScales, cache->weightScales,
            (cutlass::half_t *)outputData, n, k, m, stream);
    }
    if (ok && bias.dims.size() > 0) {
        int threads = 256;
        int blocks = (int)std::min<size_t>(
            4096, ((size_t)n * k + threads - 1) / threads);
        FastllmCutlassAddFloatBiasKernel
            <<<blocks, threads, 0, stream>>>(
                (half *)outputData,
                (const float *)bias.cudaData, n, k);
        ok = cudaGetLastError() == cudaSuccess;
    }

    FastllmCudaFinishInput(input, inputData);
    if (normOutput != nullptr) {
        FastllmCudaFinishOutput(*normOutput, normOutputData);
    }
    FastllmCudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)normWeight;
    (void)eps;
    (void)normOutput;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNorm(
    const fastllm::Data &input, fastllm::Data &normWeight, float eps,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
            input, normWeight, eps, nullptr,
            weight, bias, output, n, m, k)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8RMSNormLinear(
        input, normWeight, eps, nullptr, weight, bias, output, n, m, k);
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
    const fastllm::Data &input, fastllm::Data &normWeight, float eps,
    fastllm::Data &normOutput,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
            input, normWeight, eps, &normOutput,
            weight, bias, output, n, m, k)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8RMSNormLinear(
        input, normWeight, eps, &normOutput, weight, bias, output, n, m, k);
}

static bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
    const fastllm::Data &headMajorInput,
    fastllm::Data &normWeight,
    const fastllm::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k,
    bool exactResidual) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;

    auto isDense = [](const fastllm::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };

    int minBatch = std::max(
        FastllmCutlassEnvInt(
            "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8),
        fastllm::FastllmCudaGetLinearExactBatchThreshold());
    if (!FastllmCutlassUseWarpQuant() ||
        batch <= 0 || seqLen <= 0 || gateOffset < 0 ||
        gateHeads <= 0 || n < minBatch ||
        n != batch * seqLen || m != gateHeads * 128 ||
        m <= 0 || k <= 0 || (m % 128) != 0 ||
        (k % 128) != 0 || !std::isfinite(eps) || eps < 0.0f ||
        headMajorInput.dataDevice != fastllm::DataDevice::CUDA ||
        combinedGateInput.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        headMajorInput.cudaData == nullptr ||
        combinedGateInput.cudaData == nullptr ||
        normWeight.cudaData == nullptr ||
        weight.cudaData == nullptr ||
        headMajorInput.dataType != fastllm::DataType::FLOAT16 ||
        combinedGateInput.dataType != fastllm::DataType::FLOAT16 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        output.dataType != fastllm::DataType::FLOAT16 ||
        normWeight.Count(0) != 128 ||
        !isDense(headMajorInput) || !isDense(combinedGateInput) ||
        headMajorInput.dims.size() != 4 ||
        headMajorInput.dims[0] != batch ||
        headMajorInput.dims[1] != gateHeads ||
        headMajorInput.dims[2] < seqLen ||
        headMajorInput.dims[3] != 128 ||
        combinedGateInput.dims.empty() ||
        weight.dims.size() != 2 ||
        weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 ||
        weight.scales.empty() ||
        output.dims.empty() || output.dims.back() != k ||
        output.Count(0) != (uint64_t)n * k ||
        (exactResidual && !bias.dims.empty()) ||
        (bias.dims.size() > 0 &&
         bias.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }

    int gateStride = combinedGateInput.dims.back();
    if (gateOffset > gateStride ||
        m > gateStride - gateOffset ||
        combinedGateInput.Count(0) !=
            (uint64_t)n * gateStride) {
        return false;
    }
    int64_t tasks64 = (int64_t)n * gateHeads;
    if (tasks64 <= 0 ||
        tasks64 > std::numeric_limits<int>::max()) {
        return false;
    }

    int arch = FastllmCudaRuntimeArch();
    if (!FastllmCutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    FastllmCutlassFp8Scratch *scratch = nullptr;
    FastllmCutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureScratch(n, m, stream, scratch) ||
        !FastllmCutlassEnsureWeightCache(
            weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = FastllmCudaPrepareInput(headMajorInput);
    void *gateData = FastllmCudaPrepareInput(combinedGateInput);
    void *outputData = FastllmCudaPrepareOutput(output);
    if (inputData == nullptr ||
        gateData == nullptr || outputData == nullptr) {
        FastllmCudaFinishInput(headMajorInput, inputData);
        FastllmCudaFinishInput(combinedGateInput, gateData);
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    constexpr int warpQuantWarps = 8;
    int tasks = (int)tasks64;
    dim3 grid(
        (tasks + warpQuantWarps - 1) / warpQuantWarps);
    FastllmCutlassGdnOutputGateQuantInputFp8Half128HeadMajorKernel<
        warpQuantWarps>
        <<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const half *)inputData,
            (const float *)normWeight.cudaData,
            (const half *)gateData,
            scratch->input, scratch->inputScales,
            n, seqLen, headMajorInput.dims[2],
            gateStride, gateOffset, gateHeads, eps);
    bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        if (exactResidual) {
            ok = FastllmDispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN,
                scratch->inputScales, cache->weightScales,
                (cutlass::half_t *)outputData,
                n, k, m, stream);
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN,
                scratch->inputScales, cache->weightScales,
                (cutlass::half_t *)outputData,
                n, k, m, stream);
        }
    }
    if (ok && bias.dims.size() > 0) {
        int threads = 256;
        int blocks = (int)std::min<size_t>(
            4096, ((size_t)n * k + threads - 1) / threads);
        FastllmCutlassAddFloatBiasKernel
            <<<blocks, threads, 0, stream>>>(
                (half *)outputData,
                (const float *)bias.cudaData, n, k);
        ok = cudaGetLastError() == cudaSuccess;
    }

    FastllmCudaFinishInput(headMajorInput, inputData);
    FastllmCudaFinishInput(combinedGateInput, gateData);
    FastllmCudaFinishOutput(output, outputData);
    return ok;
#else
    (void)headMajorInput;
    (void)normWeight;
    (void)combinedGateInput;
    (void)batch;
    (void)seqLen;
    (void)gateOffset;
    (void)gateHeads;
    (void)eps;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
    const fastllm::Data &headMajorInput,
    fastllm::Data &normWeight,
    const fastllm::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
            headMajorInput, normWeight, combinedGateInput,
            batch, seqLen, gateOffset, gateHeads, eps,
            weight, bias, output, n, m, k, false)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8GdnOutputGateLinear(
        headMajorInput, normWeight, combinedGateInput,
        batch, seqLen, gateOffset, gateHeads, eps,
        weight, bias, output, n, m, k, false);
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
    const fastllm::Data &headMajorInput,
    fastllm::Data &normWeight,
    const fastllm::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
            headMajorInput, normWeight, combinedGateInput,
            batch, seqLen, gateOffset, gateHeads, eps,
            weight, bias, output, n, m, k, true)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8GdnOutputGateLinear(
        headMajorInput, normWeight, combinedGateInput,
        batch, seqLen, gateOffset, gateHeads, eps,
        weight, bias, output, n, m, k, true);
}

// Check only backend-wide prerequisites here. Input-specific validation stays
// in the implementation so this remains a reusable, side-effect-free probe.
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAvailable() {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;
    return FastllmCutlassUseFusedSwigluQuant() &&
           FastllmCutlassUseWarpQuant() &&
           FastllmCutlassFp8CompiledForRuntimeArch(
               FastllmCudaRuntimeArch());
#else
    return false;
#endif
}

static bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k, bool exactResidual) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && \
    (defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) || defined(FASTLLM_CUTLASS_FP8_ENABLE_SM121))
    using namespace fastllm_cuda_cutlass_fp8;

    if (!FastllmCutlassUseFusedSwigluQuant() || !FastllmCutlassUseWarpQuant()) {
        return false;
    }
    int minBatch = std::max(
        FastllmCutlassEnvInt("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8),
        fastllm::FastllmCudaGetLinearExactBatchThreshold());
    if (n < minBatch) {
        return false;
    }
    if (n <= 0 || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        input.dims.empty() || input.dims.back() != m * 2 ||
        weight.dims.size() != 2 || weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        output.dataType != input.dataType ||
        (input.dataType != fastllm::DataType::FLOAT16 &&
         input.dataType != fastllm::DataType::BFLOAT16) ||
        (exactResidual && (input.dataType != fastllm::DataType::FLOAT16 || !bias.dims.empty() ||
                           output.dataDevice != fastllm::DataDevice::CUDA || output.cudaData == nullptr ||
                           output.Count(0) != (uint64_t)n * k)) ||
        (bias.dims.size() > 0 && bias.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }
    int arch = FastllmCudaRuntimeArch();
    if (!FastllmCutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    FastllmCutlassFp8Scratch *scratch = nullptr;
    FastllmCutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!FastllmCutlassEnsureScratch(n, m, stream, scratch) ||
        !FastllmCutlassEnsureWeightCache(weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = FastllmCudaPrepareInput(input);
    void *outputData = FastllmCudaPrepareOutput(output);
    if (inputData == nullptr || outputData == nullptr) {
        FastllmCudaFinishInput(input, inputData);
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    constexpr int warpQuantWarps = 8;
    int scaleCols = (m + 127) / 128;
    int tasks = n * scaleCols;
    dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
    if (input.dataType == fastllm::DataType::FLOAT16) {
        FastllmCutlassSwigluQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const half*)inputData, scratch->input, scratch->inputScales, n, m, m * 2, scaleCols);
    } else {
        FastllmCutlassSwigluQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, m * 2, scaleCols);
    }
    if (cudaGetLastError() != cudaSuccess) {
        FastllmCudaFinishInput(input, inputData);
        FastllmCudaFinishOutput(output, outputData);
        return false;
    }

    bool ok = false;
    if (input.dataType == fastllm::DataType::FLOAT16) {
        if (exactResidual) {
            ok = FastllmDispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        } else {
            ok = FastllmDispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            FastllmCutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (half*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    } else {
        ok = FastllmDispatchCutlassFp8Blockwise(
            scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
            (cutlass::bfloat16_t*)outputData, n, k, m, stream);
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            FastllmCutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (__nv_bfloat16*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    }

    FastllmCudaFinishInput(input, inputData);
    FastllmCudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
            input, weight, bias, output, n, m, k, false)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8SwigluLinear(
        input, weight, bias, output, n, m, k, false);
}

bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAdd(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &output, int n, int m, int k) {
    if (FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
            input, weight, bias, output, n, m, k, true)) {
        return true;
    }
    return fastllm::TryFastllmCudaBlockFp8SwigluLinear(
        input, weight, bias, output, n, m, k, true);
}
