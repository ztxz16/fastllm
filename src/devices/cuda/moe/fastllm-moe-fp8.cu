#include "devices/cuda/qwen4-fusion-kernels.h"
//
// FP8 MoE CUDA kernels and runtime helpers.
//

#include "fastllm-moe-stages.cuh"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "fastllm-cuda.cuh"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-awq-sm70.cuh"
#endif
#include "fastllm.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <unordered_set>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#endif

template <typename T>
struct FastllmMoeFp8Traits;

template <>
struct FastllmMoeFp8Traits<float> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::FLOAT32;
    __device__ __forceinline__ static float toFloat(float value) { return value; }
    __device__ __forceinline__ static float fromFloat(float value) { return value; }
    __device__ __forceinline__ static float fp8ToFloat(uint8_t value) {
        return __half2float(__ushort_as_half(((value & 0x80) << 8) | ((value & 0x7F) << 7)));
    }
    __device__ __forceinline__ static float magicScale() { return exp2f(8.0f); }
};

template <>
struct FastllmMoeFp8Traits<half> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::FLOAT16;

    __device__ __forceinline__ static float toFloat(half value) {
        return __half2float(value);
    }

    __device__ __forceinline__ static half fromFloat(float value) {
        return __float2half(value);
    }

    __device__ __forceinline__ static float fp8ToFloat(uint8_t value) {
        return __half2float(__ushort_as_half(((value & 0x80) << 8) | ((value & 0x7F) << 7)));
    }

    __device__ __forceinline__ static float magicScale() {
        return exp2f(8.0f);
    }
};

template <>
struct FastllmMoeFp8Traits<__nv_bfloat16> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::BFLOAT16;

    __device__ __forceinline__ static float toFloat(__nv_bfloat16 value) {
        return __bfloat162float(value);
    }

    __device__ __forceinline__ static __nv_bfloat16 fromFloat(float value) {
        return __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ static float fp8ToFloat(uint8_t value) {
        uint16_t bits = ((value & 0x80) << 8) | ((value & 0x7F) << 4);
        return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&bits));
    }

    __device__ __forceinline__ static float magicScale() {
        return exp2f(120.0f);
    }
};

template <typename T>
__device__ __forceinline__ float FastllmMoeFp8Round(float value) {
    return FastllmMoeFp8Traits<T>::toFloat(FastllmMoeFp8Traits<T>::fromFloat(value));
}

template <typename T>
__device__ __forceinline__ void FastllmMoeFp8Accumulate4(const T *A, int offset, uint32_t bytes, float scale, float &sum) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        sum += FastllmMoeFp8Traits<T>::toFloat(A[offset + j]) *
               FastllmMoeFp8Traits<T>::fp8ToFloat((uint8_t)(bytes >> (j * 8))) * scale;
    }
}

template <typename T>
__device__ __forceinline__ void FastllmMoeFp8Accumulate4Legacy(
        const T *A, int offset, uint32_t bytes, float scale, float &sum) {
    FastllmMoeFp8Accumulate4(A, offset, bytes, scale, sum);
}

template <>
__device__ __forceinline__ void FastllmMoeFp8Accumulate4Legacy<half>(
        const half *A, int offset, uint32_t bytes, float scale, float &sum) {
    __half2 values01 = make_half2(
        __short_as_half((((bytes >> 0) & 0x80) << 8) | (((bytes >> 0) & 0x7F) << 7)),
        __short_as_half((((bytes >> 8) & 0x80) << 8) | (((bytes >> 8) & 0x7F) << 7)));
    __half2 values23 = make_half2(
        __short_as_half((((bytes >> 16) & 0x80) << 8) | (((bytes >> 16) & 0x7F) << 7)),
        __short_as_half((((bytes >> 24) & 0x80) << 8) | (((bytes >> 24) & 0x7F) << 7)));
    const __half2 *input = reinterpret_cast<const __half2*>(A + offset);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
    sum += (__half2float(input[0].x) * __half2float(values01.x) +
            __half2float(input[0].y) * __half2float(values01.y) +
            __half2float(input[1].x) * __half2float(values23.x) +
            __half2float(input[1].y) * __half2float(values23.y)) * scale;
#else
    __half2 product01 = __hmul2(input[0], values01);
    __half2 product23 = __hmul2(input[1], values23);
    __half2 pair = __hadd2(product01, product23);
    __half value = __hadd(pair.x, pair.y);
    sum += __half2float(value) * scale;
#endif
}

template <typename T>
__device__ __forceinline__ void FastllmMoeFp8AccumulateRemainder(const T *A, const uint8_t *B, int offset, int remaining,
                                                                 float scale, float &sum) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j < remaining) {
            sum += FastllmMoeFp8Traits<T>::toFloat(A[offset + j]) *
                   FastllmMoeFp8Traits<T>::fp8ToFloat(B[offset + j]) * scale;
        }
    }
}

__device__ __forceinline__ float FastllmMoeNVFP4MagicScale() {
    return __uint_as_float(253u << 23);
}

__device__ __forceinline__ float FastllmMoeNVFP4E8M0ToFloat(uint8_t v) {
    uint32_t bits = v == 0 ? 0x00400000u : ((uint32_t)v << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float FastllmMoeNVFP4E8M0ToMagicScale(uint8_t v) {
    return __uint_as_float(((uint32_t)v + 126u) << 23);
}

__device__ __forceinline__ float FastllmMoeNVFP4PseudoBFloat16ToFloat(uint8_t v) {
    uint32_t bits = ((uint32_t)(v & 0x8) << 28) | ((uint32_t)(v & 0x7) << 22);
    return __uint_as_float(bits);
}

template <fastllm::DataType SCALE_FORMAT>
__device__ __forceinline__ float FastllmMoeNVFP4ApplyScale(float value, const uint8_t *blockData, const uint8_t *rowData) {
    if constexpr (SCALE_FORMAT == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
        // The row header retains its original gate/up/down global multiplier.
        // Round the effective block scale just as the FP32 layout packer does.
        __nv_fp8_e4m3 scale;
        scale.__x = blockData[8];
        float blockScale = __fmul_rn(float(scale), *(const float *)rowData);
        return (value * FastllmMoeNVFP4MagicScale()) * blockScale;
    } else if constexpr (SCALE_FORMAT == fastllm::DataType::NVFP4_BLOCK_16_E8M0) {
        uint8_t scaleByte = blockData[8];
        if (scaleByte <= 128) {
            return value * FastllmMoeNVFP4E8M0ToMagicScale(scaleByte);
        }
        return (value * FastllmMoeNVFP4MagicScale()) * FastllmMoeNVFP4E8M0ToFloat(scaleByte);
    } else {
        return (value * FastllmMoeNVFP4MagicScale()) * (*(float*)(blockData + 8));
    }
}

template <fastllm::DataType SCALE_FORMAT, bool linearOrder = false, typename T>
__device__ __forceinline__ void FastllmMoeNVFP4Block16Accumulate4(const T *A, int offset,
                                                                  const uint8_t *rowData, int m,
                                                                  float &sum) {
    const int blockBytes = SCALE_FORMAT != fastllm::DataType::NVFP4_BLOCK_16 ? 9 : (8 + (int)sizeof(float));
    int block = offset >> 4;
    int blockStart = block << 4;
    int blockEnd = min(blockStart + 16, m);
    const uint8_t *blockData = rowData + (SCALE_FORMAT == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ? sizeof(float) : 0) + block * blockBytes;
    int local = offset - blockStart;
    int remaining = min(4, blockEnd - offset);
    float blockSum = 0.0f;
    if (remaining == 4) {
        uint8_t packed01 = blockData[local >> 1];
        uint8_t packed23 = blockData[(local + 2) >> 1];
        const float x0 = FastllmMoeFp8Traits<T>::toFloat(A[offset]);
        const float x1 = FastllmMoeFp8Traits<T>::toFloat(A[offset + 1]);
        const float w0 = FastllmMoeNVFP4PseudoBFloat16ToFloat(packed01 & 15);
        const float w1 = FastllmMoeNVFP4PseudoBFloat16ToFloat(packed01 >> 4);
        if constexpr (linearOrder) {
            // The coalesced FP32 GEMV rounds lane 1's product before adding lane 0.
            blockSum = fmaf(x0, w0, __fmul_rn(x1, w1));
        } else {
            blockSum += x0 * w0;
            blockSum += x1 * w1;
        }
        blockSum += FastllmMoeFp8Traits<T>::toFloat(A[offset + 2]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed23 & 0xF);
        blockSum += FastllmMoeFp8Traits<T>::toFloat(A[offset + 3]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed23 >> 4);
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < remaining) {
                int col = offset + j;
                int localCol = col - blockStart;
                uint8_t packed = blockData[localCol >> 1];
                uint8_t fp4 = (localCol & 1) ? (packed >> 4) : (packed & 0xF);
                blockSum += FastllmMoeFp8Traits<T>::toFloat(A[col]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(fp4);
            }
        }
    }
    if constexpr (linearOrder) {
        static_assert(SCALE_FORMAT == fastllm::NVFP4_BLOCK_16);
        sum += blockSum * (*reinterpret_cast<const float *>(blockData + 8) * FastllmMoeNVFP4MagicScale());
    } else {
        sum += FastllmMoeNVFP4ApplyScale<SCALE_FORMAT>(blockSum, blockData, rowData);
    }
}

template <typename T>
__device__ __forceinline__ void FastllmMoeNVFP4CompactAccumulate4(const T *A, int offset,
                                                                  const uint8_t *weightData, int row,
                                                                  int rows, int m, int blockK, int blockM,
                                                                  int scaleCols, float &sum) {
    int remaining = min(4, m - offset);
    if (remaining <= 0) {
        return;
    }
    int packedPerRow = (m + 1) >> 1;
    const uint8_t *rowData = weightData + (size_t)row * packedPerRow;
    const uint8_t *scaleData = weightData + (size_t)rows * packedPerRow;
    int scaleRow = row / blockK;
    if (remaining == 4 && offset / blockM == (offset + 3) / blockM) {
        uint8_t packed01 = rowData[offset >> 1];
        uint8_t packed23 = rowData[(offset + 2) >> 1];
        float scaleMagic = FastllmMoeNVFP4E8M0ToMagicScale(scaleData[(size_t)scaleRow * scaleCols + offset / blockM]);
        float blockSum =
            FastllmMoeFp8Traits<T>::toFloat(A[offset + 0]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed01 & 0xF) +
            FastllmMoeFp8Traits<T>::toFloat(A[offset + 1]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed01 >> 4) +
            FastllmMoeFp8Traits<T>::toFloat(A[offset + 2]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed23 & 0xF) +
            FastllmMoeFp8Traits<T>::toFloat(A[offset + 3]) * FastllmMoeNVFP4PseudoBFloat16ToFloat(packed23 >> 4);
        sum += blockSum * scaleMagic;
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j < remaining) {
            int col = offset + j;
            uint8_t packed = rowData[col >> 1];
            uint8_t fp4 = (col & 1) ? (packed >> 4) : (packed & 0xF);
            float scaleMagic = FastllmMoeNVFP4E8M0ToMagicScale(scaleData[(size_t)scaleRow * scaleCols + col / blockM]);
            sum += FastllmMoeFp8Traits<T>::toFloat(A[col]) *
                   FastllmMoeNVFP4PseudoBFloat16ToFloat(fp4) * scaleMagic;
        }
    }
}

static inline size_t FastllmMoeNVFP4Block16BytesPerRow(int m, fastllm::DataType type) {
    if (type == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED)
        return fastllm::GetDataBytes(type, 1, m);
    const int blockBytes = (type == fastllm::DataType::NVFP4 ||
                           type == fastllm::DataType::NVFP4_BLOCK_16_E8M0) ? 9 : 12;
    return (size_t)((m - 1) / 16 + 1) * blockBytes;
}

// Select the same format for gate/up and down without duplicating each launch.
template <typename Launch>
static void DispatchFastllmMoeNVFP4Block16(fastllm::DataType type, Launch launch) {
    using fastllm::DataType;
    if (type == DataType::NVFP4_BLOCK_16_E8M0)
        launch(std::integral_constant<DataType, DataType::NVFP4_BLOCK_16_E8M0>{});
    else if (type == DataType::NVFP4_BLOCK_16_E4M3_PACKED)
        launch(std::integral_constant<DataType, DataType::NVFP4_BLOCK_16_E4M3_PACKED>{});
    else
        launch(std::integral_constant<DataType, DataType::NVFP4_BLOCK_16>{});
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3SwigluKernel(half *A, uint8_t *B, half *C, float *scales, int m, int k, int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                               (float)regA.out[1] * (float)gate01.y +
                               (float)regA.out[2] * (float)gate23.x +
                               (float)regA.out[3] * (float)gate23.y) * gateScale;
            sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                             (float)regA.out[1] * (float)up01.y +
                             (float)regA.out[2] * (float)up23.x +
                             (float)regA.out[3] * (float)up23.y) * upScale;
#else
            __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
            __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
            __half2 gatePair = __hadd2(gateProd01, gateProd23);
            __half gateSum = __hadd(gatePair.x, gatePair.y);
            sdataGate[tid] += __half2float(gateSum) * gateScale;

            __half2 upProd01 = __hmul2(regA.out2[0], up01);
            __half2 upProd23 = __hmul2(regA.out2[1], up23);
            __half2 upPair = __hadd2(upProd01, upProd23);
            __half upSum = __hadd(upPair.x, upPair.y);
            sdataUp[tid] += __half2float(upSum) * upScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
                float aVal = __half2float(A[i + j]);
                sdataGate[tid] += aVal * __half2float(gateVal);
                sdataUp[tid] += aVal * __half2float(upVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        C[p] = (half)((gate / (1.0f + expf(-gate))) * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3AddToKernel(half *A, uint8_t *B, half *C, float *scales, float alpha, bool overwrite, int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseB = B + (size_t)st * m;
    float *rowScales = scales + (st / blockK) * ms;
    union_half4 regA;

    sdata[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float curScale = rowScales[i / blockM];
        if (remaining >= 4) {
            uint32_t bb = *(uint32_t*)(baseB + i);
            __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                     __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
            __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                     __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                           (float)regA.out[1] * (float)B01.y +
                           (float)regA.out[2] * (float)B23.x +
                           (float)regA.out[3] * (float)B23.y) * curScale;
#else
            __half2 p01 = __hmul2(regA.out2[0], B01);
            __half2 p23 = __hmul2(regA.out2[1], B23);
            __half2 sumHalvesVec = __hadd2(p01, p23);
            __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
            sdata[tid] += __half2float(sumH) * curScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
                sdata[tid] += __half2float(A[i + j]) * __half2float(bVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float value = (float)(half)(sdata[0] * magicScaleConstant) * alpha;
        if (!overwrite) {
            value += __half2float(C[st]);
        }
        C[st] = (half)value;
    }
}

void LaunchFastllmGemmFp16FP8E4M3Swiglu(half *input, uint8_t *weight, half *output, float *scales, int m, int k, int blockM, int blockK) {
    FastllmGemvHalfFP8E4M3SwigluKernel<64> <<< k, 64 >>>(input, weight, output, scales, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3AddTo(half *input, uint8_t *weight, half *output, float *scales, float alpha, bool overwrite, int m, int k, int blockM, int blockK) {
    FastllmGemvHalfFP8E4M3AddToKernel<64> <<< k, 64 >>>(input, weight, output, scales, alpha, overwrite, m, k, blockM, blockK);
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3TopKSwigluKernel(half *A, uint8_t **weights, float **scalesPtrs,
                                                       half *C, int m, int k, int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                               (float)regA.out[1] * (float)gate01.y +
                               (float)regA.out[2] * (float)gate23.x +
                               (float)regA.out[3] * (float)gate23.y) * gateScale;
            sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                             (float)regA.out[1] * (float)up01.y +
                             (float)regA.out[2] * (float)up23.x +
                             (float)regA.out[3] * (float)up23.y) * upScale;
#else
            __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
            __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
            __half2 gatePair = __hadd2(gateProd01, gateProd23);
            __half gateSum = __hadd(gatePair.x, gatePair.y);
            sdataGate[tid] += __half2float(gateSum) * gateScale;

            __half2 upProd01 = __hmul2(regA.out2[0], up01);
            __half2 upProd23 = __hmul2(regA.out2[1], up23);
            __half2 upPair = __hadd2(upProd01, upProd23);
            __half upSum = __hadd(upPair.x, upPair.y);
            sdataUp[tid] += __half2float(upSum) * upScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
                float aVal = __half2float(A[i + j]);
                sdataGate[tid] += aVal * __half2float(gateVal);
                sdataUp[tid] += aVal * __half2float(upVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        C[(size_t)expert * k + p] = (half)((gate / (1.0f + expf(-gate))) * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3TopKDownReduceKernel(half *A, uint8_t **weights, float **scalesPtrs,
                                                           half *C, float *scores, int topk,
                                                           int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    union_half4 regA;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int expert = 0; expert < topk; expert++) {
        uint8_t *B = weights[expert];
        float *scales = scalesPtrs[expert];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        half *expertInput = A + (size_t)expert * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(baseB + i);
                __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
                __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(expertInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                               (float)regA.out[1] * (float)B01.y +
                               (float)regA.out[2] * (float)B23.x +
                               (float)regA.out[3] * (float)B23.y) * curScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[tid] += __half2float(sumH) * curScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
                    sdata[tid] += __half2float(expertInput[i + j]) * __half2float(bVal);
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += (float)(half)(sdata[0] * magicScaleConstant) * scores[expert];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = (half)out;
    }
}

void LaunchFastllmGemmFp16FP8E4M3TopKSwiglu(half *input, uint8_t **weights, float **scales, half *output,
                                            int topk, int m, int k, int blockM, int blockK) {
    dim3 grid(k, topk);
    FastllmGemvHalfFP8E4M3TopKSwigluKernel<64> <<< grid, 64 >>>(input, weights, scales, output, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3TopKDownReduce(half *input, uint8_t **weights, float **scales, half *output, float *scores,
                                                int topk, int m, int k, int blockM, int blockK) {
    FastllmGemvHalfFP8E4M3TopKDownReduceKernel<64> <<< k, 64 >>>(input, weights, scales, output, scores, topk, m, k, blockM, blockK);
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3TopKSwigluIndexedKernel(half *A, const int32_t *indices,
                                                              uint8_t **weights, float **scalesPtrs,
                                                              half *C, int topk, int m, int k,
                                                              int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int expertIdx = indices[topkSlot];
    uint8_t *B = weights[expertIdx];
    float *scales = scalesPtrs[expertIdx];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                               (float)regA.out[1] * (float)gate01.y +
                               (float)regA.out[2] * (float)gate23.x +
                               (float)regA.out[3] * (float)gate23.y) * gateScale;
            sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                             (float)regA.out[1] * (float)up01.y +
                             (float)regA.out[2] * (float)up23.x +
                             (float)regA.out[3] * (float)up23.y) * upScale;
#else
            __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
            __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
            __half2 gatePair = __hadd2(gateProd01, gateProd23);
            __half gateSum = __hadd(gatePair.x, gatePair.y);
            sdataGate[tid] += __half2float(gateSum) * gateScale;

            __half2 upProd01 = __hmul2(regA.out2[0], up01);
            __half2 upProd23 = __hmul2(regA.out2[1], up23);
            __half2 upPair = __hadd2(upProd01, upProd23);
            __half upSum = __hadd(upPair.x, upPair.y);
            sdataUp[tid] += __half2float(upSum) * upScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
                float aVal = __half2float(A[i + j]);
                sdataGate[tid] += aVal * __half2float(gateVal);
                sdataUp[tid] += aVal * __half2float(upVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        C[(size_t)topkSlot * k + p] = (half)((gate / (1.0f + expf(-gate))) * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3TopKDownReduceIndexedKernel(half *A, const int32_t *indices,
                                                                  uint8_t **weights, float **scalesPtrs,
                                                                  half *C, const float *scores, int topk,
                                                                  int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    union_half4 regA;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int expertIdx = indices[topkSlot];
        uint8_t *B = weights[expertIdx];
        float *scales = scalesPtrs[expertIdx];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        half *expertInput = A + (size_t)topkSlot * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(baseB + i);
                __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
                __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(expertInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                               (float)regA.out[1] * (float)B01.y +
                               (float)regA.out[2] * (float)B23.x +
                               (float)regA.out[3] * (float)B23.y) * curScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[tid] += __half2float(sumH) * curScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
                    sdata[tid] += __half2float(expertInput[i + j]) * __half2float(bVal);
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += (float)(half)(sdata[0] * magicScaleConstant) * scores[topkSlot];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = (half)out;
    }
}

void LaunchFastllmGemmFp16FP8E4M3TopKSwigluIndexed(half *input, const int32_t *indices,
                                                   uint8_t **weights, float **scales, half *output,
                                                   int topk, int m, int k, int blockM, int blockK) {
    dim3 grid(k, topk);
    FastllmGemvHalfFP8E4M3TopKSwigluIndexedKernel<64> <<< grid, 64 >>>(input, indices, weights, scales, output, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3TopKDownReduceIndexed(half *input, const int32_t *indices,
                                                       uint8_t **weights, float **scales, half *output, const float *scores,
                                                       int topk, int m, int k, int blockM, int blockK) {
    FastllmGemvHalfFP8E4M3TopKDownReduceIndexedKernel<64> <<< k, 64 >>>(input, indices, weights, scales, output, scores, topk, m, k, blockM, blockK);
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3SmallBatchTopKSwigluIndexedKernel(half *A, const int32_t *indices,
                                                                        uint8_t **weights, float **scalesPtrs,
                                                                        half *C, int batch, int topk, int m, int k,
                                                                        int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int task = blockIdx.y;
    int token = task / topk;
    if (token >= batch) {
        return;
    }

    int expertIdx = indices[task];
    uint8_t *B = weights[expertIdx];
    float *scales = scalesPtrs[expertIdx];
    half *tokenInput = A + (size_t)token * m;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(tokenInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                               (float)regA.out[1] * (float)gate01.y +
                               (float)regA.out[2] * (float)gate23.x +
                               (float)regA.out[3] * (float)gate23.y) * gateScale;
            sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                             (float)regA.out[1] * (float)up01.y +
                             (float)regA.out[2] * (float)up23.x +
                             (float)regA.out[3] * (float)up23.y) * upScale;
#else
            __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
            __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
            __half2 gatePair = __hadd2(gateProd01, gateProd23);
            __half gateSum = __hadd(gatePair.x, gatePair.y);
            sdataGate[tid] += __half2float(gateSum) * gateScale;

            __half2 upProd01 = __hmul2(regA.out2[0], up01);
            __half2 upProd23 = __hmul2(regA.out2[1], up23);
            __half2 upPair = __hadd2(upProd01, upProd23);
            __half upSum = __hadd(upPair.x, upPair.y);
            sdataUp[tid] += __half2float(upSum) * upScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
                float aVal = __half2float(tokenInput[i + j]);
                sdataGate[tid] += aVal * __half2float(gateVal);
                sdataUp[tid] += aVal * __half2float(upVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        C[(size_t)task * k + p] = (half)((gate / (1.0f + expf(-gate))) * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3SmallBatchTopKDownReduceIndexedKernel(half *A, const int32_t *indices,
                                                                            uint8_t **weights, float **scalesPtrs,
                                                                            half *C, const float *scores, int batch, int topk,
                                                                            int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    union_half4 regA;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        uint8_t *B = weights[expertIdx];
        float *scales = scalesPtrs[expertIdx];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        half *expertInput = A + (size_t)task * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(baseB + i);
                __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
                __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(expertInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                               (float)regA.out[1] * (float)B01.y +
                               (float)regA.out[2] * (float)B23.x +
                               (float)regA.out[3] * (float)B23.y) * curScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[tid] += __half2float(sumH) * curScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
                    sdata[tid] += __half2float(expertInput[i + j]) * __half2float(bVal);
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += (float)(half)(sdata[0] * magicScaleConstant) * scores[task];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * k + st] = (half)out;
    }
}

void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKSwigluIndexed(half *input, const int32_t *indices,
                                                             uint8_t **weights, float **scales, half *output,
                                                             int batch, int topk, int m, int k, int blockM, int blockK) {
    dim3 grid(k, batch * topk);
    FastllmGemvHalfFP8E4M3SmallBatchTopKSwigluIndexedKernel<64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, batch, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKDownReduceIndexed(half *input, const int32_t *indices,
                                                                 uint8_t **weights, float **scales, half *output, const float *scores,
                                                                 int batch, int topk, int m, int k, int blockM, int blockK) {
    dim3 grid(k, batch);
    FastllmGemvHalfFP8E4M3SmallBatchTopKDownReduceIndexedKernel<64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, scores, batch, topk, m, k, blockM, blockK);
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfFP8E4M3GroupedTopKSwigluIndexedKernel(half *A, const int *routeRows,
                                                                     const int *expertStarts, const int *expertCounts,
                                                                     uint8_t **weights, float **scalesPtrs,
                                                                     half *C, int maxChunks, int m, int k,
                                                                     int blockM, int blockK) {
    __shared__ float sdataGate[PART][THREAD_PER_BLOCK];
    __shared__ float sdataUp[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    int start = expertStarts[expert];
    int rows[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        rows[x] = active[x] ? routeRows[start + local] : 0;
        sdataGate[x][tid] = 0.0f;
        sdataUp[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;
    union_half4 regA;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (!active[x]) {
                    continue;
                }
                regA.in = *reinterpret_cast<const uint2 *>(A + (size_t)rows[x] * m + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdataGate[x][tid] += ((float)regA.out[0] * (float)gate01.x +
                                      (float)regA.out[1] * (float)gate01.y +
                                      (float)regA.out[2] * (float)gate23.x +
                                      (float)regA.out[3] * (float)gate23.y) * gateScale;
                sdataUp[x][tid] += ((float)regA.out[0] * (float)up01.x +
                                    (float)regA.out[1] * (float)up01.y +
                                    (float)regA.out[2] * (float)up23.x +
                                    (float)regA.out[3] * (float)up23.y) * upScale;
#else
                __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
                __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
                __half2 gatePair = __hadd2(gateProd01, gateProd23);
                __half gateSum = __hadd(gatePair.x, gatePair.y);
                sdataGate[x][tid] += __half2float(gateSum) * gateScale;

                __half2 upProd01 = __hmul2(regA.out2[0], up01);
                __half2 upProd23 = __hmul2(regA.out2[1], up23);
                __half2 upPair = __hadd2(upProd01, upProd23);
                __half upSum = __hadd(upPair.x, upPair.y);
                sdataUp[x][tid] += __half2float(upSum) * upScale;
#endif
            }
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    if (!active[x]) {
                        continue;
                    }
                    float aVal = __half2float(A[(size_t)rows[x] * m + i + j]);
                    sdataGate[x][tid] += aVal * __half2float(gateVal);
                    sdataUp[x][tid] += aVal * __half2float(upVal);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdataGate[x][tid] += sdataGate[x][tid + s];
                sdataUp[x][tid] += sdataUp[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float gate = (float)(half)(sdataGate[x][0] * magicScaleConstant);
                float up = (float)(half)(sdataUp[x][0] * magicScaleConstant);
                C[(size_t)(start + localBase + x) * k + p] = (half)((gate / (1.0f + expf(-gate))) * up);
            }
        }
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfFP8E4M3GroupedTopKDownScatterIndexedKernel(half *A, const int *routeRows,
                                                                          const float *routeScales,
                                                                          const int *expertStarts, const int *expertCounts,
                                                                          uint8_t **weights, float **scalesPtrs,
                                                                          half *C, int maxChunks, int m, int k,
                                                                          int blockM, int blockK) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    int start = expertStarts[expert];
    float alphas[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        alphas[x] = active[x] ? routeScales[start + local] : 0.0f;
        sdata[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseB = B + (size_t)st * m;
    float *rowScales = scales + (st / blockK) * ms;
    union_half4 regA;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float curScale = rowScales[i / blockM];
        if (remaining >= 4) {
            uint32_t bb = *(uint32_t*)(baseB + i);
            __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                     __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
            __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                     __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (!active[x]) {
                    continue;
                }
                regA.in = *reinterpret_cast<const uint2 *>(A + (size_t)(start + localBase + x) * m + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[x][tid] += ((float)regA.out[0] * (float)B01.x +
                                  (float)regA.out[1] * (float)B01.y +
                                  (float)regA.out[2] * (float)B23.x +
                                  (float)regA.out[3] * (float)B23.y) * curScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[x][tid] += __half2float(sumH) * curScale;
#endif
            }
        } else {
            for (int j = 0; j < remaining; j++) {
                half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    if (!active[x]) {
                        continue;
                    }
                    sdata[x][tid] += __half2float(A[(size_t)(start + localBase + x) * m + i + j]) * __half2float(bVal);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float value = (float)(half)(sdata[x][0] * magicScaleConstant) * alphas[x];
                C[(size_t)(start + localBase + x) * k + st] = __float2half(value);
            }
        }
    }
}

__global__ void FastllmGroupedMoeReduceOutputKernel(half *partOutput, const int *routePositions,
                                                    half *output, int batch, int topk, int hidden) {
    int st = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (token >= batch || st >= hidden) {
        return;
    }

    float value = 0.0f;
    for (int slot = 0; slot < topk; slot++) {
        int pos = routePositions[token * topk + slot];
        value += __half2float(partOutput[(size_t)pos * hidden + st]);
    }
    output[(size_t)token * hidden + st] = __float2half(value);
}

template <int PART>
void LaunchFastllmGemmFp16FP8E4M3GroupedTopKSwigluIndexed(half *input, const int *routeRows,
                                                          const int *expertStarts, const int *expertCounts,
                                                          uint8_t **weights, float **scales, half *output,
                                                          int experts, int maxExpertTasks, int m, int k,
                                                          int blockM, int blockK) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvHalfFP8E4M3GroupedTopKSwigluIndexedKernel<64, PART> <<< grid, 64 >>>(
        input, routeRows, expertStarts, expertCounts, weights, scales, output, maxChunks, m, k, blockM, blockK);
}

template <int PART>
void LaunchFastllmGemmFp16FP8E4M3GroupedTopKDownScatterIndexed(half *input, const int *routeRows, const float *routeScales,
                                                               const int *expertStarts, const int *expertCounts,
                                                               uint8_t **weights, float **scales, half *output,
                                                               int experts, int maxExpertTasks, int m, int k,
                                                               int blockM, int blockK) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvHalfFP8E4M3GroupedTopKDownScatterIndexedKernel<64, PART> <<< grid, 64 >>>(
        input, routeRows, routeScales, expertStarts, expertCounts, weights, scales, output, maxChunks, m, k, blockM, blockK);
}

void LaunchFastllmGroupedMoeReduceOutput(half *partOutput, const int *routePositions,
                                         half *output, int batch, int topk, int hidden) {
    dim3 block(256);
    dim3 grid((hidden + block.x - 1) / block.x, batch);
    FastllmGroupedMoeReduceOutputKernel <<< grid, block >>>(partOutput, routePositions, output, batch, topk, hidden);
}

__device__ __forceinline__ uint8_t FastllmFloatToFp8E4M3Byte(float value) {
#if (CUDART_VERSION >= 12000)
    __nv_fp8_e4m3 fp8(value);
    return *reinterpret_cast<uint8_t*>(&fp8);
#else
    return 0;
#endif
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3Block128SwigluKernel(half *A, uint8_t *B, half *C, int m, int k, int perRow) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    const int blockSize = 128;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;
    int numBlocks = (m - 1) / blockSize + 1;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;

    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, m);
        const uint8_t *gateBlock = baseGate + blk * (blockSize + sizeof(float));
        const uint8_t *upBlock = baseUp + blk * (blockSize + sizeof(float));
        float gateScale = *(float*)(gateBlock + blockSize);
        float upScale = *(float*)(upBlock + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                uint32_t gateBytes = *(uint32_t*)(gateBlock + localIdx);
                uint32_t upBytes = *(uint32_t*)(upBlock + localIdx);
                __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                            __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
                __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                            __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
                __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                          __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
                __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                          __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                                   (float)regA.out[1] * (float)gate01.y +
                                   (float)regA.out[2] * (float)gate23.x +
                                   (float)regA.out[3] * (float)gate23.y) * gateScale;
                sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                                 (float)regA.out[1] * (float)up01.y +
                                 (float)regA.out[2] * (float)up23.x +
                                 (float)regA.out[3] * (float)up23.y) * upScale;
#else
                __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
                __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
                __half2 gatePair = __hadd2(gateProd01, gateProd23);
                __half gateSum = __hadd(gatePair.x, gatePair.y);
                sdataGate[tid] += __half2float(gateSum) * gateScale;

                __half2 upProd01 = __hmul2(regA.out2[0], up01);
                __half2 upProd23 = __hmul2(regA.out2[1], up23);
                __half2 upPair = __hadd2(upProd01, upProd23);
                __half upSum = __hadd(upPair.x, upPair.y);
                sdataUp[tid] += __half2float(upSum) * upScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half gateVal = __float2half((float)__ushort_as_half(((gateBlock[localIdx + j] & 0x80) << 8) | ((gateBlock[localIdx + j] & 0x7F) << 7)) * gateScale);
                    half upVal = __float2half((float)__ushort_as_half(((upBlock[localIdx + j] & 0x80) << 8) | ((upBlock[localIdx + j] & 0x7F) << 7)) * upScale);
                    float aVal = __half2float(A[i + j]);
                    sdataGate[tid] += aVal * __half2float(gateVal);
                    sdataUp[tid] += aVal * __half2float(upVal);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        C[p] = (half)((gate / (1.0f + expf(-gate))) * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3Block128AddToKernel(half *A, uint8_t *B, half *C, float alpha, bool overwrite, int m, int k, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    const int blockSize = 128;
    const float magicScaleConstant = exp2f(8.0f);
    const uint8_t *baseB = B + (size_t)st * perRow;
    int numBlocks = (m - 1) / blockSize + 1;
    union_half4 regA;

    sdata[tid] = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, m);
        const uint8_t *blkData = baseB + blk * (blockSize + sizeof(float));
        float blkScale = *(float*)(blkData + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(blkData + localIdx);
                __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
                __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(A + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                               (float)regA.out[1] * (float)B01.y +
                               (float)regA.out[2] * (float)B23.x +
                               (float)regA.out[3] * (float)B23.y) * blkScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[tid] += __half2float(sumH) * blkScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((blkData[localIdx + j] & 0x80) << 8) | ((blkData[localIdx + j] & 0x7F) << 7)) * blkScale);
                    sdata[tid] += __half2float(A[i + j]) * __half2float(bVal);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float value = (float)(half)(sdata[0] * magicScaleConstant) * alpha;
        if (!overwrite) {
            value += __half2float(C[st]);
        }
        C[st] = (half)value;
    }
}

void LaunchFastllmGemmFp16FP8E4M3Block128Swiglu(half *input, uint8_t *weight, half *output, int m, int k, int perRow) {
    FastllmGemvHalfFP8E4M3Block128SwigluKernel<64> <<< k, 64 >>>(input, weight, output, m, k, perRow);
}

void LaunchFastllmGemmFp16FP8E4M3Block128AddTo(half *input, uint8_t *weight, half *output, float alpha, bool overwrite, int m, int k, int perRow) {
    FastllmGemvHalfFP8E4M3Block128AddToKernel<64> <<< k, 64 >>>(input, weight, output, alpha, overwrite, m, k, perRow);
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3SwigluKernel(T *A, uint8_t *B, T *C, float *scales,
                                                    int m, int k, int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseGate + i), gateScale, sdataGate[tid]);
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseUp + i), upScale, sdataUp[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(A, baseGate, i, remaining, gateScale, sdataGate[tid]);
            FastllmMoeFp8AccumulateRemainder(A, baseUp, i, remaining, upScale, sdataUp[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        C[p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3AddToKernel(T *A, uint8_t *B, T *C, float *scales,
                                                   float alpha, bool overwrite, int m, int k,
                                                   int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseB = B + (size_t)st * m;
    float *rowScales = scales + (st / blockK) * ms;

    sdata[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float curScale = rowScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseB + i), curScale, sdata[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(A, baseB, i, remaining, curScale, sdata[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float value = FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * alpha;
        if (!overwrite) {
            value += FastllmMoeFp8Traits<T>::toFloat(C[st]);
        }
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(value);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3TopKSwigluKernel(T *A, uint8_t **weights, float **scalesPtrs,
                                                        T *C, int m, int k, int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseGate + i), gateScale, sdataGate[tid]);
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseUp + i), upScale, sdataUp[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(A, baseGate, i, remaining, gateScale, sdataGate[tid]);
            FastllmMoeFp8AccumulateRemainder(A, baseUp, i, remaining, upScale, sdataUp[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        C[(size_t)expert * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3TopKDownReduceKernel(T *A, uint8_t **weights, float **scalesPtrs,
                                                            T *C, float *scores, int topk,
                                                            int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int expert = 0; expert < topk; expert++) {
        uint8_t *B = weights[expert];
        float *scales = scalesPtrs[expert];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        T *expertInput = A + (size_t)expert * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(baseB + i), curScale, sdata[tid]);
            } else {
                FastllmMoeFp8AccumulateRemainder(expertInput, baseB, i, remaining, curScale, sdata[tid]);
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * scores[expert];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK, bool Clip = false>
__global__ void FastllmGemvTypedFP8E4M3TopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                               uint8_t **weights, float **scalesPtrs, T *C,
                                                               int topk, int m, int k, int blockM, int blockK,
                                                               float limit = 0.f) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int expertIdx = indices[topkSlot];
    if (expertIdx < 0) return;
    uint8_t *B = weights[expertIdx];
    float *scales = scalesPtrs[expertIdx];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseGate + i), gateScale, sdataGate[tid]);
            FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(baseUp + i), upScale, sdataUp[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(A, baseGate, i, remaining, gateScale, sdataGate[tid]);
            FastllmMoeFp8AccumulateRemainder(A, baseUp, i, remaining, upScale, sdataUp[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        if constexpr (Clip) {
            gate = fminf(gate, limit);
            up = fmaxf(-limit, fminf(up, limit));
        }
        C[(size_t)topkSlot * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK, bool SeparateExperts = false>
__global__ void FastllmGemvTypedFP8E4M3TopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                   uint8_t **weights, float **scalesPtrs,
                                                                   T *C, const float *scores, int topk,
                                                                   int m, int k, int blockM, int blockK, float *perExpert = nullptr) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    const int first = SeparateExperts ? blockIdx.y : 0;
    const int end = SeparateExperts ? first + 1 : topk;
    for (int topkSlot = first; topkSlot < end; topkSlot++) {
        int expertIdx = indices[topkSlot];
        if (expertIdx < 0) continue;
        uint8_t *B = weights[expertIdx];
        float *scales = scalesPtrs[expertIdx];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        T *expertInput = A + (size_t)topkSlot * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(baseB + i), curScale, sdata[tid]);
            } else {
                FastllmMoeFp8AccumulateRemainder(expertInput, baseB, i, remaining, curScale, sdata[tid]);
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float value = FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant);
            if constexpr (SeparateExperts) perExpert[topkSlot * k + st] = value;
            else out += value * scores[topkSlot];
        }
        __syncthreads();
    }

    if (!SeparateExperts && tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

// One warp computes one output and one CTA computes eight outputs. Each
// lane reproduces the work of two lanes from the legacy 64-thread kernel, then
// performs the old stride-32 merge before the warp shuffle reduction. This
// keeps the floating-point reduction tree intact while removing block-wide
// barriers and cutting the number of launched CTAs.
template <typename T, int INTER = 256, bool Batched = false, bool Split = false>
__global__ __launch_bounds__(256) void FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel(
        const T *A, const int32_t *indices, uint8_t **weights, float **scalesPtrs,
        T *C) {
    constexpr int HIDDEN = 2048;
    constexpr int TOPK = 8;
    constexpr int BLOCK = 128;
    constexpr int LEGACY_THREADS = 64;
    constexpr int OUTPUTS_PER_CTA = 8;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int p = blockIdx.x * OUTPUTS_PER_CTA + warp;
    const int route = blockIdx.y;
    if (p >= INTER) {
        return;
    }

    if constexpr (Batched) A += size_t(route / TOPK) * HIDDEN;
    int expertIdx = indices[route];
    // CPU routes have no device slot. All lanes in a warp own the same route.
    if constexpr (Split) {
        if (expertIdx < 0) return;
    }
    const uint8_t *weight = weights[expertIdx];
    const float *scales = scalesPtrs[expertIdx];
    const uint8_t *baseGate = weight + (size_t)p * HIDDEN;
    const uint8_t *baseUp = weight + (size_t)(p + INTER) * HIDDEN;
    const float *gateScales = scales + (p / BLOCK) * (HIDDEN / BLOCK);
    const float *upScales = scales + ((p + INTER) / BLOCK) * (HIDDEN / BLOCK);

    float gate0 = 0.0f;
    float gate1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
#pragma unroll
    for (int part = 0; part < HIDDEN / (LEGACY_THREADS * 4); part++) {
        int offset0 = lane * 4 + part * LEGACY_THREADS * 4;
        int offset1 = (lane + 32) * 4 + part * LEGACY_THREADS * 4;
        float gateScale0 = gateScales[offset0 / BLOCK];
        float gateScale1 = gateScales[offset1 / BLOCK];
        float upScale0 = upScales[offset0 / BLOCK];
        float upScale1 = upScales[offset1 / BLOCK];
        FastllmMoeFp8Accumulate4Legacy(A, offset0, *(const uint32_t*)(baseGate + offset0), gateScale0, gate0);
        FastllmMoeFp8Accumulate4Legacy(A, offset1, *(const uint32_t*)(baseGate + offset1), gateScale1, gate1);
        FastllmMoeFp8Accumulate4Legacy(A, offset0, *(const uint32_t*)(baseUp + offset0), upScale0, up0);
        FastllmMoeFp8Accumulate4Legacy(A, offset1, *(const uint32_t*)(baseUp + offset1), upScale1, up1);
    }

    float gate = gate0 + gate1;
    float up = up0 + up1;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(FULL_WARP_MASK, gate, offset);
        up += __shfl_down_sync(FULL_WARP_MASK, up, offset);
    }
    if (lane == 0) {
        const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
        gate = FastllmMoeFp8Round<T>(gate * magicScaleConstant);
        up = FastllmMoeFp8Round<T>(up * magicScaleConstant);
        C[(size_t)route * INTER + p] =
            FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int INTER = 256, bool Batched = false, bool Split = false>
__global__ __launch_bounds__(256) void FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel(
        const T *A, const int32_t *indices, uint8_t **weights, float **scalesPtrs,
        T *C, const float *scores) {
    constexpr int HIDDEN = 2048;
    constexpr int TOPK = 8;
    constexpr int BLOCK = 128;
    constexpr int OUTPUTS_PER_CTA = 8;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int st = blockIdx.x * OUTPUTS_PER_CTA + warp;
    if (st >= HIDDEN) {
        return;
    }

    float out = 0.0f;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
    const size_t token = Batched ? blockIdx.y : 0;
    const size_t firstRoute = Split ? blockIdx.y : token * TOPK;
#pragma unroll
    for (int topkSlot = 0; topkSlot < (Split ? 1 : TOPK); topkSlot++) {
        size_t route = firstRoute + topkSlot;
        int expertIdx = indices[route];
        if constexpr (Split) {
            if (expertIdx < 0) return;
        }
        const uint8_t *weight = weights[expertIdx];
        const float *scales = scalesPtrs[expertIdx];
        const uint8_t *baseWeight = weight + (size_t)st * INTER;
        const float *rowScales = scales + (st / BLOCK) * (INTER / BLOCK);
        const T *expertInput = A + route * INTER;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (int base = 0; base < INTER; base += 64 * 4) {
            int offset0 = base + lane * 4, offset1 = base + (lane + 32) * 4;
            FastllmMoeFp8Accumulate4Legacy(expertInput, offset0,
                                           *(const uint32_t*)(baseWeight + offset0), rowScales[offset0 / BLOCK], sum0);
            FastllmMoeFp8Accumulate4Legacy(expertInput, offset1,
                                           *(const uint32_t*)(baseWeight + offset1), rowScales[offset1 / BLOCK], sum1);
        }
        float sum = sum0 + sum1;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(FULL_WARP_MASK, sum, offset);
        }
        if (lane == 0) {
            const float value = FastllmMoeFp8Round<T>(sum * FastllmMoeFp8Traits<T>::magicScale());
            // The hybrid join applies routing scores in the original order.
            if constexpr (Split) C[route * HIDDEN + st] = value;
            else out += value * scores[route];
        }
    }
    if (!Split && lane == 0) {
        C[token * HIDDEN + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK, bool PROJECT_ONLY = false, bool HOST_ROWS = false>
__global__ void FastllmGemvTypedFP8E4M3SmallBatchTopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                         uint8_t **weights, float **scalesPtrs,
                                                                         T *C, int batch, int topk, int m, int k,
                                                                         int blockM, int blockK) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int task = blockIdx.y;
    int token = task / topk;
    if (token >= batch) {
        return;
    }

    int expertIdx = indices[task];
    if constexpr (HOST_ROWS) { if (expertIdx < 0) return; }
    uint8_t *B = weights[expertIdx];
    float *scales = scalesPtrs[expertIdx];
    T *tokenInput = A + (size_t)token * m;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(baseGate + i), gateScale, sdataGate[tid]);
            FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(baseUp + i), upScale, sdataUp[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(tokenInput, baseGate, i, remaining, gateScale, sdataGate[tid]);
            FastllmMoeFp8AccumulateRemainder(tokenInput, baseUp, i, remaining, upScale, sdataUp[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        if constexpr (PROJECT_ONLY) {
            C[(size_t)task * (2 * k) + p] = gate;
            C[(size_t)task * (2 * k) + k + p] = up;
        } else {
            C[(size_t)task * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
        }
    }
}

template <typename T, int THREAD_PER_BLOCK, bool PREWEIGHTED = false, bool HOST_ROWS = false>
__global__ void FastllmGemvTypedFP8E4M3SmallBatchTopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                             uint8_t **weights, float **scalesPtrs,
                                                                             T *C, const float *scores, int batch, int topk,
                                                                             int m, int k, int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        if constexpr (HOST_ROWS) { if (expertIdx < 0) return; }
        uint8_t *B = weights[expertIdx];
        float *scales = scalesPtrs[expertIdx];
        const uint8_t *baseB = B + (size_t)st * m;
        float *rowScales = scales + (st / blockK) * ms;
        T *expertInput = A + (size_t)task * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(baseB + i), curScale, sdata[tid]);
            } else {
                FastllmMoeFp8AccumulateRemainder(expertInput, baseB, i, remaining, curScale, sdata[tid]);
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * (PREWEIGHTED ? 1.f : scores[task]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * k + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedFP8E4M3GroupedTopKSwigluIndexedKernel(T *A, const int *routeRows,
                                                                      const int *expertStarts, const int *expertCounts,
                                                                      uint8_t **weights, float **scalesPtrs,
                                                                      T *C, int maxChunks, int m, int k,
                                                                      int blockM, int blockK) {
    __shared__ float sdataGate[PART][THREAD_PER_BLOCK];
    __shared__ float sdataUp[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    int start = expertStarts[expert];
    int rows[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        rows[x] = active[x] ? routeRows[start + local] : 0;
        sdataGate[x][tid] = 0.0f;
        sdataUp[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * m;
    const uint8_t *baseUp = B + (size_t)(p + k) * m;
    float *gateScales = scales + (p / blockK) * ms;
    float *upScales = scales + ((p + k) / blockK) * ms;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float gateScale = gateScales[i / blockM];
        float upScale = upScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (active[x]) {
                    T *rowInput = A + (size_t)rows[x] * m;
                    FastllmMoeFp8Accumulate4(rowInput, i, gateBytes, gateScale, sdataGate[x][tid]);
                    FastllmMoeFp8Accumulate4(rowInput, i, upBytes, upScale, sdataUp[x][tid]);
                }
            }
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (active[x]) {
                    T *rowInput = A + (size_t)rows[x] * m;
                    FastllmMoeFp8AccumulateRemainder(rowInput, baseGate, i, remaining, gateScale, sdataGate[x][tid]);
                    FastllmMoeFp8AccumulateRemainder(rowInput, baseUp, i, remaining, upScale, sdataUp[x][tid]);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdataGate[x][tid] += sdataGate[x][tid + s];
                sdataUp[x][tid] += sdataUp[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float gate = FastllmMoeFp8Round<T>(sdataGate[x][0] * magicScaleConstant);
                float up = FastllmMoeFp8Round<T>(sdataUp[x][0] * magicScaleConstant);
                C[(size_t)(start + localBase + x) * k + p] =
                    FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
            }
        }
    }
}

template <typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedFP8E4M3GroupedTopKDownScatterIndexedKernel(T *A, const int *routeRows,
                                                                           const float *routeScales,
                                                                           const int *expertStarts, const int *expertCounts,
                                                                           uint8_t **weights, float **scalesPtrs,
                                                                           T *C, int maxChunks, int m, int k,
                                                                           int blockM, int blockK) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    (void)routeRows;
    int start = expertStarts[expert];
    float alphas[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        alphas[x] = active[x] ? routeScales[start + local] : 0.0f;
        sdata[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    float *scales = scalesPtrs[expert];
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseB = B + (size_t)st * m;
    float *rowScales = scales + (st / blockK) * ms;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int remaining = m - i;
        float curScale = rowScales[i / blockM];
        if (remaining >= 4) {
            uint32_t bytes = *(uint32_t*)(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (active[x]) {
                    T *rowInput = A + (size_t)(start + localBase + x) * m;
                    FastllmMoeFp8Accumulate4(rowInput, i, bytes, curScale, sdata[x][tid]);
                }
            }
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                if (active[x]) {
                    T *rowInput = A + (size_t)(start + localBase + x) * m;
                    FastllmMoeFp8AccumulateRemainder(rowInput, baseB, i, remaining, curScale, sdata[x][tid]);
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float value = FastllmMoeFp8Round<T>(sdata[x][0] * magicScaleConstant) * alphas[x];
                C[(size_t)(start + localBase + x) * k + st] = FastllmMoeFp8Traits<T>::fromFloat(value);
            }
        }
    }
}

template <typename T>
__global__ void FastllmGroupedMoeReduceOutputTypedKernel(T *partOutput, const int *routePositions,
                                                         T *output, int batch, int topk, int hidden) {
    int st = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (token >= batch || st >= hidden) {
        return;
    }

    float value = 0.0f;
    for (int slot = 0; slot < topk; slot++) {
        int pos = routePositions[token * topk + slot];
        value += FastllmMoeFp8Traits<T>::toFloat(partOutput[(size_t)pos * hidden + st]);
    }
    output[(size_t)token * hidden + st] = FastllmMoeFp8Traits<T>::fromFloat(value);
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4Block16TopKSwigluKernel(T *A, uint8_t **weights,
                                                             T *C, int m, int k, int perRow) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    uint8_t *B = weights[expert];
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(A, i, baseGate, m, sdataGate[tid]);
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(A, i, baseUp, m, sdataUp[tid]);
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0]);
        float up = FastllmMoeFp8Round<T>(sdataUp[0]);
        C[(size_t)expert * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4Block16TopKDownReduceKernel(T *A, uint8_t **weights,
                                                                 T *C, float *scores, int topk,
                                                                 int m, int k, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int expert = 0; expert < topk; expert++) {
        uint8_t *B = weights[expert];
        const uint8_t *baseB = B + (size_t)st * perRow;
        T *expertInput = A + (size_t)expert * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(expertInput, i, baseB, m, sdata[tid]);
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0]) * scores[expert];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

// Single-token BF16 packed NVFP4 path for Naive's 4096/2048, top-8 MoE.
// Preserve the pseudo-BF16 dot order: ordinary FP4 products differ on underflow.
// Share the specialization contract between launch dispatch and both kernels.
struct FastllmMoeNVFP4PackedDecodeConfig {
    static constexpr int hidden = 4096;
    static constexpr int inter = 2048;
    static constexpr int topk = 8;
    static constexpr int groupThreads = 64;
    static constexpr int warpThreads = 32;
    static constexpr int valuesPerThread = 4;
    static constexpr int inputStride = groupThreads * valuesPerThread;
    static constexpr int downThreads = topk * groupThreads;
    static constexpr int blockValues = 16;
    static constexpr int blockBytes = 9;
    static constexpr int headerBytes = sizeof(float);
    static constexpr int gateRowBytes = headerBytes + hidden / blockValues * blockBytes;
    static constexpr int downRowBytes = headerBytes + inter / blockValues * blockBytes;
    static_assert(groupThreads == 2 * warpThreads, "Packed decode reduction requires two warps");
};

struct FastllmMoeNVFP4PackedFour {
    unsigned bits;
    float scale;
};

__device__ __forceinline__ FastllmMoeNVFP4PackedFour FastllmMoeNVFP4LoadPackedFour(
        const uint8_t *row, int i, float header) {
    using Config = FastllmMoeNVFP4PackedDecodeConfig;
    const uint8_t *block = row + Config::headerBytes + (i >> 4) * Config::blockBytes;
    int offset = (i & 15) >> 1;
    __nv_fp8_e4m3 scale;
    scale.__x = block[8];
    return {unsigned(block[offset]) | (unsigned(block[offset + 1]) << 8),
            __fmul_rn(float(scale), header)};
}

__device__ __forceinline__ void FastllmMoeNVFP4AccumulatePackedFour(
        float a0, float a1, float a2, float a3, FastllmMoeNVFP4PackedFour w, float &sum) {
    float partial = 0;
    partial += a0 * FastllmMoeNVFP4PseudoBFloat16ToFloat(w.bits & 15);
    partial += a1 * FastllmMoeNVFP4PseudoBFloat16ToFloat((w.bits >> 4) & 15);
    partial += a2 * FastllmMoeNVFP4PseudoBFloat16ToFloat((w.bits >> 8) & 15);
    partial += a3 * FastllmMoeNVFP4PseudoBFloat16ToFloat((w.bits >> 12) & 15);
    sum += (partial * FastllmMoeNVFP4MagicScale()) * w.scale;
}

__device__ __forceinline__ float FastllmMoeNVFP4OrderedWarpReduce(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

#ifndef USE_ROCM
// A warp owns the two virtual halves of the original 64-lane dot product.
// Folding them before the shuffles preserves its FP32 tree and FP16 rounding.
namespace pascal_block16 {
template<int Inner, bool Gate>
__device__ __forceinline__ void dot(const half *input, const uint8_t *row, int upOffset,
                                    float &projection, float &up) {
    const int lane = threadIdx.x & 31;
    float sums[2] = {}, ups[2] = {};
    for (int base = lane * 4; base < Inner; base += 256) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int i = base + 128 * part;
            union_half4 x;
            x.in = *reinterpret_cast<const uint2 *>(input + i);
            const float2 xy = __half22float2(x.out2[0]), zw = __half22float2(x.out2[1]);
            const uint8_t *block = row + (i / 16) * 12;
            auto accumulate = [&](const uint8_t *b, float &sum) {
                FastllmMoeNVFP4PackedFour w{*reinterpret_cast<const uint16_t *>(b + (i & 15) / 2),
                                            *reinterpret_cast<const float *>(b + 8)};
                FastllmMoeNVFP4AccumulatePackedFour(xy.x, xy.y, zw.x, zw.y, w, sum);
            };
            accumulate(block, sums[part]);
            if constexpr (Gate) accumulate(block + upOffset, ups[part]);
        }
    }
    projection = FastllmMoeNVFP4OrderedWarpReduce(sums[0] + sums[1]);
    if constexpr (Gate) up = FastllmMoeNVFP4OrderedWarpReduce(ups[0] + ups[1]);
}

constexpr int hidden = 2048, inter = 512, experts = 8;
__global__ void GateUp(const half *input, const int32_t *ids, uint8_t **weights, half *middle) {
    constexpr int rowBytes = hidden / 16 * 12;
    const int task = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    const uint8_t *gate = weights[ids[task]] + row * rowBytes;
    float g, u;
    dot<hidden, true>(input + (task / experts) * hidden, gate, inter * rowBytes, g, u);
    if ((threadIdx.x & 31) == 0) {
        g = FastllmMoeFp8Round<half>(g);
        u = FastllmMoeFp8Round<half>(u);
        middle[task * inter + row] = __float2half_rn((g / (1.f + expf(-g))) * u);
    }
}

__global__ void DownReduce(const half *middle, const int32_t *ids, uint8_t **weights,
                           const float *scores, half *output, bool single) {
    constexpr int rowBytes = inter / 16 * 12;
    __shared__ float values[experts];
    const int row = blockIdx.x, token = blockIdx.y, slot = threadIdx.x / 32;
    const int task = token * experts + slot;
    float sum, unused;
    dot<inter, false>(middle + task * inter, weights[ids[task]] + row * rowBytes, 0, sum, unused);
    if ((threadIdx.x & 31) == 0) values[slot] = FastllmMoeFp8Round<half>(sum);
    __syncthreads();
    if (threadIdx.x == 0) {
        float mixed = 0.f;
#pragma unroll
        for (int e = 0; e < experts; ++e) {
            float scale = scores[token * experts + e];
            // The batch-one reference stores the weighted result before summing.
            mixed = single ? mixed + __fmul_rn(values[e], scale) : fmaf(values[e], scale, mixed);
        }
        output[token * hidden + row] = __float2half_rn(mixed);
    }
}

template<typename T>
bool launch(T *input, T *middle, T *output, const int32_t *ids, const float *scores,
            uint8_t **gate, uint8_t **down, fastllm::DataType layout, int batch, int topk, int m, int k) {
    if constexpr (std::is_same_v<T, half>) {
        if (layout == fastllm::NVFP4_BLOCK_16 && m == hidden && k == inter && topk == experts &&
            ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(middle)) & 7) == 0 &&
            FastllmCudaRuntimeArch() == 60) {
            GateUp<<<dim3(inter / 4, batch * experts), 128, 0, cudaStreamPerThread>>>(input, ids, gate, middle);
            DownReduce<<<dim3(hidden, batch), experts * 32, 0, cudaStreamPerThread>>>(
                middle, ids, down, scores, output, batch == 1);
            return true;
        }
    }
    return false;
}
} // namespace pascal_block16
#endif

__global__ void FastllmGemvBFloat16NVFP4PackedTopKSwigluIndexedKernel(
        __nv_bfloat16 *input, const int32_t *indices, uint8_t **weights,
        __nv_bfloat16 *output, int m, int k, int perRow) {
    using Config = FastllmMoeNVFP4PackedDecodeConfig;
    __shared__ float gatePartial[Config::groupThreads], upPartial[Config::groupThreads];
    int tid = threadIdx.x, row = blockIdx.x, slot = blockIdx.y;
    const uint8_t *gateRow = weights[indices[slot]] + (size_t)row * perRow;
    const uint8_t *upRow = gateRow + (size_t)k * perRow;
    // Hoist the row headers and share the four input values between gate/up.
    float gateHeader = *(const float *)gateRow, upHeader = *(const float *)upRow;
    float gateSum = 0, upSum = 0;
    for (int base = 0; base < m / Config::inputStride; ++base) {
        int i = tid * Config::valuesPerThread + base * Config::inputStride;
        auto gateWeight = FastllmMoeNVFP4LoadPackedFour(gateRow, i, gateHeader);
        auto upWeight = FastllmMoeNVFP4LoadPackedFour(upRow, i, upHeader);
        float a0 = __bfloat162float(input[i]), a1 = __bfloat162float(input[i + 1]);
        float a2 = __bfloat162float(input[i + 2]), a3 = __bfloat162float(input[i + 3]);
        FastllmMoeNVFP4AccumulatePackedFour(a0, a1, a2, a3, gateWeight, gateSum);
        FastllmMoeNVFP4AccumulatePackedFour(a0, a1, a2, a3, upWeight, upSum);
    }
    // Pair lanes 0..31 with 32..63 before the warp tree, matching the original
    // 64-lane shared-memory reduction bit for bit.
    gatePartial[tid] = gateSum;
    upPartial[tid] = upSum;
    __syncthreads();
    if (tid < Config::warpThreads) {
        gateSum = FastllmMoeNVFP4OrderedWarpReduce(gatePartial[tid] + gatePartial[tid + Config::warpThreads]);
        upSum = FastllmMoeNVFP4OrderedWarpReduce(upPartial[tid] + upPartial[tid + Config::warpThreads]);
        if (tid == 0) {
            float gate = FastllmMoeFp8Round<__nv_bfloat16>(gateSum);
            float up = FastllmMoeFp8Round<__nv_bfloat16>(upSum);
            output[(size_t)slot * k + row] = __float2bfloat16_rn((gate / (1.f + expf(-gate))) * up);
        }
    }
}

__global__ void FastllmGemvBFloat16NVFP4PackedTopKDownReduceIndexedKernel(
        __nv_bfloat16 *input, const int32_t *indices, uint8_t **weights,
        __nv_bfloat16 *output, const float *scores, int topk, int m, int perRow) {
    using Config = FastllmMoeNVFP4PackedDecodeConfig;
    __shared__ float partials[Config::downThreads], expertOutput[Config::topk];
    int tid = threadIdx.x, slot = tid / Config::groupThreads, lane = tid % Config::groupThreads, row = blockIdx.x;
    const uint8_t *weightRow = weights[indices[slot]] + (size_t)row * perRow;
    const __nv_bfloat16 *expertInput = input + (size_t)slot * m;
    float header = *(const float *)weightRow, sum = 0;
    for (int base = 0; base < m / Config::inputStride; ++base) {
        int i = lane * Config::valuesPerThread + base * Config::inputStride;
        auto weight = FastllmMoeNVFP4LoadPackedFour(weightRow, i, header);
        float a0 = __bfloat162float(expertInput[i]), a1 = __bfloat162float(expertInput[i + 1]);
        float a2 = __bfloat162float(expertInput[i + 2]), a3 = __bfloat162float(expertInput[i + 3]);
        FastllmMoeNVFP4AccumulatePackedFour(a0, a1, a2, a3, weight, sum);
    }
    partials[tid] = sum;
    __syncthreads();
    if (lane < Config::warpThreads) {
        sum = FastllmMoeNVFP4OrderedWarpReduce(partials[tid] + partials[tid + Config::warpThreads]);
        if (lane == 0) {
            expertOutput[slot] = FastllmMoeFp8Round<__nv_bfloat16>(sum) * scores[slot];
        }
    }
    // Store rounded, weighted expert values before the ordered slot sum;
    // combining the multiply with that sum would change FP32 rounding.
    __syncthreads();
    if (tid == 0) {
        float result = 0;
        for (int i = 0; i < topk; ++i) {
            result += expertOutput[i];
        }
        output[row] = __float2bfloat16_rn(result);
    }
}

// Match the two-warp row sum of the unfused FP32 block-16 GEMV.
__device__ __forceinline__ float FastllmMoeNVFP4RowSum64(float value, float *scratch, int lane) {
    value = FastllmMoeNVFP4OrderedWarpReduce(value);
    if ((lane & 31) == 0) scratch[lane] = value;
    __syncthreads();
    return lane == 0 ? scratch[0] + scratch[32] : 0.f;
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4Block16TopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                    uint8_t **weights, T *C,
                                                                    int topk, int m, int k, int perRow) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int expertIdx = indices[topkSlot];
    uint8_t *B = weights[expertIdx];
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;

    constexpr bool linearOrder = std::is_same_v<T, float> && SCALE_FORMAT == fastllm::NVFP4_BLOCK_16 &&
                                 THREAD_PER_BLOCK == 64;
    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT, linearOrder>(A, i, baseGate, m, sdataGate[tid]);
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT, linearOrder>(A, i, baseUp, m, sdataUp[tid]);
    }
    if constexpr (linearOrder) {
        const float gate = FastllmMoeNVFP4RowSum64(sdataGate[tid], sdataGate, tid);
        const float up = FastllmMoeNVFP4RowSum64(sdataUp[tid], sdataUp, tid);
        if (tid == 0) C[(size_t)topkSlot * k + p] = (gate / (1.f + expf(-gate))) * up;
        return;
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0]);
        float up = FastllmMoeFp8Round<T>(sdataUp[0]);
        C[(size_t)topkSlot * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4Block16TopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                        uint8_t **weights, T *C,
                                                                        const float *scores, int topk,
                                                                        int m, int k, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int expertIdx = indices[topkSlot];
        uint8_t *B = weights[expertIdx];
        const uint8_t *baseB = B + (size_t)st * perRow;
        T *expertInput = A + (size_t)topkSlot * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(expertInput, i, baseB, m, sdata[tid]);
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0]) * scores[topkSlot];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

// Decode uses only a few routed experts.  The original kernel evaluated them
// serially inside one 64-thread block, paying a full block reduction for every
// expert.  Assign one 64-thread group to each expert so all expert dot products
// run concurrently while preserving the original per-expert reduction order.
template <fastllm::DataType SCALE_FORMAT, typename T, int GROUP_THREADS, int MAX_TOPK>
__global__ void FastllmGemvTypedNVFP4Block16TopKDownReduceIndexedParallelKernel(
        T *A, const int32_t *indices, uint8_t **weights, T *C,
        const float *scores, int topk, int m, int k, int perRow) {
    __shared__ float partials[MAX_TOPK * GROUP_THREADS];
    __shared__ float expertOutputs[MAX_TOPK];
    int group = threadIdx.x / GROUP_THREADS;
    int local = threadIdx.x % GROUP_THREADS;
    int st = blockIdx.x;

    int expertIdx = indices[group];
    uint8_t *B = weights[expertIdx];
    const uint8_t *baseB = B + (size_t)st * perRow;
    T *expertInput = A + (size_t)group * m;
    constexpr bool linearOrder = std::is_same_v<T, float> && SCALE_FORMAT == fastllm::NVFP4_BLOCK_16 &&
                                 GROUP_THREADS == 64;
    float value = 0.0f;
    for (int i = local * 4; i < m; i += GROUP_THREADS * 4) {
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT, linearOrder>(expertInput, i, baseB, m, value);
    }
    if constexpr (linearOrder) {
        float dot = FastllmMoeNVFP4RowSum64(value, partials + group * GROUP_THREADS, local);
        if (local == 0) expertOutputs[group] = dot;
    } else {
        int sharedIdx = group * GROUP_THREADS + local;
        partials[sharedIdx] = value;
        __syncthreads();

        for (int stride = GROUP_THREADS / 2; stride > 0; stride >>= 1) {
            if (local < stride) {
                partials[sharedIdx] += partials[sharedIdx + stride];
            }
            __syncthreads();
        }
        if (local == 0) {
            expertOutputs[group] = FastllmMoeFp8Round<T>(partials[group * GROUP_THREADS]) * scores[group];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float output = 0.0f;
        for (int slot = 0; slot < topk; slot++) {
            if constexpr (linearOrder) output = fmaf(expertOutputs[slot], scores[slot], output);
            else output += expertOutputs[slot];
        }
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(output);
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK, bool PROJECT_ONLY = false, bool HOST_ROWS = false>
__global__ void FastllmGemvTypedNVFP4Block16SmallBatchTopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                              uint8_t **weights, T *C,
                                                                              int batch, int topk, int m, int k,
                                                                              int perRow) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int task = blockIdx.y;
    int token = task / topk;
    if (token >= batch) {
        return;
    }

    int expertIdx = indices[task];
    if constexpr (HOST_ROWS) { if (expertIdx < 0) return; }
    uint8_t *B = weights[expertIdx];
    T *tokenInput = A + (size_t)token * m;
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(tokenInput, i, baseGate, m, sdataGate[tid]);
        FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(tokenInput, i, baseUp, m, sdataUp[tid]);
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0]);
        float up = FastllmMoeFp8Round<T>(sdataUp[0]);
        if constexpr (PROJECT_ONLY) {
            C[(size_t)task * (2 * k) + p] = gate;
            C[(size_t)task * (2 * k) + k + p] = up;
        } else {
            C[(size_t)task * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
        }
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK, bool PREWEIGHTED = false, bool HOST_ROWS = false>
__global__ void FastllmGemvTypedNVFP4Block16SmallBatchTopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                                  uint8_t **weights, T *C,
                                                                                  const float *scores, int batch, int topk,
                                                                                  int m, int k, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        if constexpr (HOST_ROWS) { if (expertIdx < 0) return; }
        uint8_t *B = weights[expertIdx];
        const uint8_t *baseB = B + (size_t)st * perRow;
        T *expertInput = A + (size_t)task * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(expertInput, i, baseB, m, sdata[tid]);
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0]) * (PREWEIGHTED ? 1.f : scores[task]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * k + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactTopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                    uint8_t **weights, T *C,
                                                                    int topk, int m, int k,
                                                                    int blockK, int blockM, int scaleCols) {
    static_assert(THREAD_PER_BLOCK == 64, "NVFP4 compact GEMV reduction expects two warps");
    __shared__ float warpGate[2];
    __shared__ float warpUp[2];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int expertIdx = indices[topkSlot];
    uint8_t *B = weights[expertIdx];
    int rows = k * 2;

    float gateSum = 0.0f;
    float upSum = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4CompactAccumulate4(A, i, B, p, rows, m, blockK, blockM, scaleCols, gateSum);
        FastllmMoeNVFP4CompactAccumulate4(A, i, B, p + k, rows, m, blockK, blockM, scaleCols, upSum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        gateSum += __shfl_down_sync(0xffffffffu, gateSum, offset);
        upSum += __shfl_down_sync(0xffffffffu, upSum, offset);
    }
    if ((tid & 31) == 0) {
        warpGate[tid >> 5] = gateSum;
        warpUp[tid >> 5] = upSum;
    }
    __syncthreads();

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(warpGate[0] + warpGate[1]);
        float up = FastllmMoeFp8Round<T>(warpUp[0] + warpUp[1]);
        C[(size_t)topkSlot * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactTopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                        uint8_t **weights, T *C,
                                                                        const float *scores, int topk,
                                                                        int m, int k,
                                                                        int blockK, int blockM, int scaleCols) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int expertIdx = indices[topkSlot];
        uint8_t *B = weights[expertIdx];
        T *expertInput = A + (size_t)topkSlot * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4CompactAccumulate4(expertInput, i, B, st, k, m, blockK, blockM, scaleCols, sdata[tid]);
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0]) * scores[topkSlot];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int GROUP_THREADS, int MAX_TOPK>
__global__ void FastllmGemvTypedNVFP4CompactTopKDownReduceIndexedParallelKernel(
        T *A, const int32_t *indices, uint8_t **weights, T *C,
        const float *scores, int topk, int m, int k,
        int blockK, int blockM, int scaleCols) {
    static_assert(GROUP_THREADS == 64, "NVFP4 compact GEMV reduction expects two warps per route");
    __shared__ float warpPartials[MAX_TOPK * 2];
    __shared__ float expertOutputs[MAX_TOPK];
    int group = threadIdx.x / GROUP_THREADS;
    int local = threadIdx.x % GROUP_THREADS;
    int st = blockIdx.x;

    int expertIdx = indices[group];
    uint8_t *B = weights[expertIdx];
    T *expertInput = A + (size_t)group * m;
    float value = 0.0f;
    for (int i = local * 4; i < m; i += GROUP_THREADS * 4) {
        FastllmMoeNVFP4CompactAccumulate4(
            expertInput, i, B, st, k, m, blockK, blockM, scaleCols, value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if ((local & 31) == 0) {
        warpPartials[group * 2 + (local >> 5)] = value;
    }
    __syncthreads();
    if (local == 0) {
        expertOutputs[group] = FastllmMoeFp8Round<T>(warpPartials[group * 2] +
                                                      warpPartials[group * 2 + 1]) * scores[group];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float output = 0.0f;
        for (int slot = 0; slot < topk; slot++) {
            output += expertOutputs[slot];
        }
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(output);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactExpertParallelSwigluKernel(
        T *A, const int32_t *globalIndices, uint8_t **localWeights, T *C,
        int topk, int ownerRank, int ownerCount, int m, int k,
        int blockK, int blockM, int scaleCols) {
    static_assert(THREAD_PER_BLOCK == 64, "NVFP4 compact GEMV reduction expects two warps");
    __shared__ float warpGate[2];
    __shared__ float warpUp[2];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int globalExpert = globalIndices[topkSlot];
    if (ownerRank < 0 || ownerCount <= 0 || globalExpert < 0 ||
        globalExpert % ownerCount != ownerRank) {
        return;
    }
    int localExpert = globalExpert / ownerCount;
    uint8_t *B = localWeights[localExpert];
    int rows = k * 2;

    float gateSum = 0.0f;
    float upSum = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4CompactAccumulate4(A, i, B, p, rows, m,
                                           blockK, blockM, scaleCols, gateSum);
        FastllmMoeNVFP4CompactAccumulate4(A, i, B, p + k, rows, m,
                                           blockK, blockM, scaleCols, upSum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        gateSum += __shfl_down_sync(0xffffffffu, gateSum, offset);
        upSum += __shfl_down_sync(0xffffffffu, upSum, offset);
    }
    if ((tid & 31) == 0) {
        warpGate[tid >> 5] = gateSum;
        warpUp[tid >> 5] = upSum;
    }
    __syncthreads();
    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(warpGate[0] + warpGate[1]);
        float up = FastllmMoeFp8Round<T>(warpUp[0] + warpUp[1]);
        C[(size_t)topkSlot * k + p] =
            FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactExpertParallelDownReduceSerialKernel(
        T *A, const int32_t *globalIndices, uint8_t **localWeights, T *C,
        const float *scores, int topk, int ownerRank, int ownerCount,
        int m, int k, int blockK, int blockM, int scaleCols) {
    static_assert(THREAD_PER_BLOCK == 64, "NVFP4 compact GEMV reduction expects two warps");
    __shared__ float warpPartials[2];
    int tid = threadIdx.x;
    int st = blockIdx.x;
    float result = 0.0f;

    for (int slot = 0; slot < topk; ++slot) {
        int globalExpert = globalIndices[slot];
        bool active = ownerRank >= 0 && ownerCount > 0 && globalExpert >= 0 &&
                      globalExpert % ownerCount == ownerRank;
        float value = 0.0f;
        if (active) {
            int localExpert = globalExpert / ownerCount;
            uint8_t *B = localWeights[localExpert];
            T *expertInput = A + (size_t)slot * m;
            for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
                FastllmMoeNVFP4CompactAccumulate4(
                    expertInput, i, B, st, k, m, blockK, blockM, scaleCols, value);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if ((tid & 31) == 0) {
            warpPartials[tid >> 5] = value;
        }
        __syncthreads();
        if (tid == 0 && active) {
            result += FastllmMoeFp8Round<T>(warpPartials[0] + warpPartials[1]) *
                      scores[slot];
        }
        __syncthreads();
    }
    if (tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(result);
    }
}

// DeepSeek V4 Flash stores routed experts in compact NVFP4, while its shared
// expert stays in block-scaled FP8 E4M3.  Decode previously launched a separate
// pair of GEMV kernels (and, under tensor parallelism, a separate all-reduce)
// for the shared expert.  Treat the shared expert as one extra fixed route so
// routed and shared experts share the same two kernel launches.
template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactSharedFP8TopKSwigluIndexedKernel(
        T *A, const int32_t *indices, uint8_t **routedWeights,
        const uint8_t *sharedWeight, const float *sharedScales, T *C,
        int topk, int m, int k,
        int routedBlockK, int routedBlockM, int routedScaleCols,
        int sharedBlockK, int sharedBlockM) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int slot = blockIdx.y;

    float gateValue = 0.0f;
    float upValue = 0.0f;
    if (slot < topk) {
        int expertIdx = indices[slot];
        uint8_t *weight = routedWeights[expertIdx];
        int rows = k * 2;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4CompactAccumulate4(
                A, i, weight, p, rows, m,
                routedBlockK, routedBlockM, routedScaleCols, gateValue);
            FastllmMoeNVFP4CompactAccumulate4(
                A, i, weight, p + k, rows, m,
                routedBlockK, routedBlockM, routedScaleCols, upValue);
        }
    } else {
        int scaleCols = (m - 1) / sharedBlockM + 1;
        const uint8_t *baseGate = sharedWeight + (size_t)p * m;
        const uint8_t *baseUp = sharedWeight + (size_t)(p + k) * m;
        const float *gateScales = sharedScales + (p / sharedBlockK) * scaleCols;
        const float *upScales = sharedScales + ((p + k) / sharedBlockK) * scaleCols;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            int remaining = m - i;
            float gateScale = gateScales[i / sharedBlockM];
            float upScale = upScales[i / sharedBlockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(A, i, *(const uint32_t*)(baseGate + i), gateScale, gateValue);
                FastllmMoeFp8Accumulate4(A, i, *(const uint32_t*)(baseUp + i), upScale, upValue);
            } else {
                FastllmMoeFp8AccumulateRemainder(A, baseGate, i, remaining, gateScale, gateValue);
                FastllmMoeFp8AccumulateRemainder(A, baseUp, i, remaining, upScale, upValue);
            }
        }
        float magicScale = FastllmMoeFp8Traits<T>::magicScale();
        gateValue *= magicScale;
        upValue *= magicScale;
    }

    sdataGate[tid] = gateValue;
    sdataUp[tid] = upValue;
    __syncthreads();
    for (int stride = THREAD_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdataGate[tid] += sdataGate[tid + stride];
            sdataUp[tid] += sdataUp[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0]);
        float up = FastllmMoeFp8Round<T>(sdataUp[0]);
        C[(size_t)slot * k + p] =
            FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int GROUP_THREADS, int MAX_ROUTES>
__global__ void FastllmGemvTypedNVFP4CompactSharedFP8TopKDownReduceIndexedParallelKernel(
        T *A, const int32_t *indices, uint8_t **routedWeights,
        const uint8_t *sharedWeight, const float *sharedScales, T *C,
        const float *scores, float sharedScale, int topk, int m, int k,
        int routedBlockK, int routedBlockM, int routedScaleCols,
        int sharedBlockK, int sharedBlockM) {
    __shared__ float partials[MAX_ROUTES * GROUP_THREADS];
    __shared__ float routeOutputs[MAX_ROUTES];
    int group = threadIdx.x / GROUP_THREADS;
    int local = threadIdx.x % GROUP_THREADS;
    int st = blockIdx.x;
    bool shared = group == topk;

    T *routeInput = A + (size_t)group * m;
    float value = 0.0f;
    if (!shared) {
        int expertIdx = indices[group];
        uint8_t *weight = routedWeights[expertIdx];
        for (int i = local * 4; i < m; i += GROUP_THREADS * 4) {
            FastllmMoeNVFP4CompactAccumulate4(
                routeInput, i, weight, st, k, m,
                routedBlockK, routedBlockM, routedScaleCols, value);
        }
    } else {
        int scaleCols = (m - 1) / sharedBlockM + 1;
        const uint8_t *baseB = sharedWeight + (size_t)st * m;
        const float *rowScales = sharedScales + (st / sharedBlockK) * scaleCols;
        for (int i = local * 4; i < m; i += GROUP_THREADS * 4) {
            int remaining = m - i;
            float scale = rowScales[i / sharedBlockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(A + (size_t)group * m, i,
                                          *(const uint32_t*)(baseB + i), scale, value);
            } else {
                FastllmMoeFp8AccumulateRemainder(A + (size_t)group * m, baseB, i,
                                                  remaining, scale, value);
            }
        }
        value *= FastllmMoeFp8Traits<T>::magicScale();
    }

    int partialIdx = group * GROUP_THREADS + local;
    partials[partialIdx] = value;
    __syncthreads();
    for (int stride = GROUP_THREADS / 2; stride > 0; stride >>= 1) {
        if (local < stride) {
            partials[partialIdx] += partials[partialIdx + stride];
        }
        __syncthreads();
    }
    if (local == 0) {
        float alpha = shared ? sharedScale : scores[group];
        routeOutputs[group] = FastllmMoeFp8Round<T>(partials[group * GROUP_THREADS]) * alpha;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float output = 0.0f;
        for (int slot = 0; slot <= topk; slot++) {
            output += routeOutputs[slot];
        }
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(output);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactSmallBatchTopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                              uint8_t **weights, T *C,
                                                                              int batch, int topk, int m, int k,
                                                                              int blockK, int blockM, int scaleCols) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int task = blockIdx.y;
    int token = task / topk;
    if (token >= batch) {
        return;
    }

    int expertIdx = indices[task];
    uint8_t *B = weights[expertIdx];
    T *tokenInput = A + (size_t)token * m;
    int rows = k * 2;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        FastllmMoeNVFP4CompactAccumulate4(tokenInput, i, B, p, rows, m, blockK, blockM, scaleCols, sdataGate[tid]);
        FastllmMoeNVFP4CompactAccumulate4(tokenInput, i, B, p + k, rows, m, blockK, blockM, scaleCols, sdataUp[tid]);
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0]);
        float up = FastllmMoeFp8Round<T>(sdataUp[0]);
        C[(size_t)task * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedNVFP4CompactSmallBatchTopKDownReduceIndexedKernel(T *A, const int32_t *indices,
                                                                                  uint8_t **weights, T *C,
                                                                                  const float *scores, int batch, int topk,
                                                                                  int m, int k,
                                                                                  int blockK, int blockM, int scaleCols) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        uint8_t *B = weights[expertIdx];
        T *expertInput = A + (size_t)task * m;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            FastllmMoeNVFP4CompactAccumulate4(expertInput, i, B, st, k, m, blockK, blockM, scaleCols, sdata[tid]);
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0]) * scores[task];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * k + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedNVFP4Block16GroupedTopKSwigluIndexedKernel(T *A, const int *routeRows,
                                                                           const int *expertStarts, const int *expertCounts,
                                                                           uint8_t **weights, T *C, int maxChunks,
                                                                           int m, int k, int perRow) {
    __shared__ float sdataGate[PART][THREAD_PER_BLOCK];
    __shared__ float sdataUp[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    int start = expertStarts[expert];
    int rows[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        rows[x] = active[x] ? routeRows[start + local] : 0;
        sdataGate[x][tid] = 0.0f;
        sdataUp[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                T *rowInput = A + (size_t)rows[x] * m;
                FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(rowInput, i, baseGate, m, sdataGate[x][tid]);
                FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(rowInput, i, baseUp, m, sdataUp[x][tid]);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdataGate[x][tid] += sdataGate[x][tid + s];
                sdataUp[x][tid] += sdataUp[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float gate = FastllmMoeFp8Round<T>(sdataGate[x][0]);
                float up = FastllmMoeFp8Round<T>(sdataUp[x][0]);
                C[(size_t)(start + localBase + x) * k + p] =
                    FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
            }
        }
    }
}

template <fastllm::DataType SCALE_FORMAT, typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedNVFP4Block16GroupedTopKDownScatterIndexedKernel(T *A, const int *routeRows,
                                                                                const float *routeScales,
                                                                                const int *expertStarts,
                                                                                const int *expertCounts,
                                                                                uint8_t **weights, T *C,
                                                                                int maxChunks, int m, int k,
                                                                                int perRow) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int expert = blockIdx.y;
    int chunk = blockIdx.z;
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) {
        return;
    }

    (void)routeRows;
    int start = expertStarts[expert];
    float alphas[PART];
    bool active[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        alphas[x] = active[x] ? routeScales[start + local] : 0.0f;
        sdata[x][tid] = 0.0f;
    }

    uint8_t *B = weights[expert];
    const uint8_t *baseB = B + (size_t)st * perRow;

    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                T *rowInput = A + (size_t)(start + localBase + x) * m;
                FastllmMoeNVFP4Block16Accumulate4<SCALE_FORMAT>(rowInput, i, baseB, m, sdata[x][tid]);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float value = FastllmMoeFp8Round<T>(sdata[x][0]) * alphas[x];
                C[(size_t)(start + localBase + x) * k + st] = FastllmMoeFp8Traits<T>::fromFloat(value);
            }
        }
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3Block128SwigluKernel(T *A, uint8_t *B, T *C,
                                                            int m, int k, int perRow) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;
    int numBlocks = (m - 1) / blockSize + 1;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, m);
        const uint8_t *gateBlock = baseGate + blk * (blockSize + sizeof(float));
        const uint8_t *upBlock = baseUp + blk * (blockSize + sizeof(float));
        float gateScale = *(float*)(gateBlock + blockSize);
        float upScale = *(float*)(upBlock + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(gateBlock + localIdx), gateScale, sdataGate[tid]);
                FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(upBlock + localIdx), upScale, sdataUp[tid]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < remaining) {
                        float aVal = FastllmMoeFp8Traits<T>::toFloat(A[i + j]);
                        sdataGate[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(gateBlock[localIdx + j]) * gateScale;
                        sdataUp[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(upBlock[localIdx + j]) * upScale;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        C[p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3Block128AddToKernel(T *A, uint8_t *B, T *C,
                                                           float alpha, bool overwrite,
                                                           int m, int k, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseB = B + (size_t)st * perRow;
    int numBlocks = (m - 1) / blockSize + 1;

    sdata[tid] = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, m);
        const uint8_t *blkData = baseB + blk * (blockSize + sizeof(float));
        float blkScale = *(float*)(blkData + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(blkData + localIdx), blkScale, sdata[tid]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < remaining) {
                        sdata[tid] += FastllmMoeFp8Traits<T>::toFloat(A[i + j]) *
                                      FastllmMoeFp8Traits<T>::fp8ToFloat(blkData[localIdx + j]) * blkScale;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float value = FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * alpha;
        if (!overwrite) {
            value += FastllmMoeFp8Traits<T>::toFloat(C[st]);
        }
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(value);
    }
}

template <typename T, int THREAD_PER_BLOCK, bool Clip = false>
__global__ void FastllmGemvTypedFP8E4M3Block128TopKSwigluIndexedKernel(T *A, const int32_t *indices,
                                                                       uint8_t **weights, T *C, int topk,
                                                                       int m, int k, int perRow,
                                                                       float limit = 0.f) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    if (topkSlot >= topk) {
        return;
    }
    int expertIdx = indices[topkSlot];
    if (expertIdx < 0) return;
    uint8_t *B = weights[expertIdx];
    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const uint8_t *baseGate = B + (size_t)p * perRow;
    const uint8_t *baseUp = B + (size_t)(p + k) * perRow;
    int numBlocks = (m - 1) / blockSize + 1;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, m);
        const uint8_t *gateBlock = baseGate + blk * (blockSize + sizeof(float));
        const uint8_t *upBlock = baseUp + blk * (blockSize + sizeof(float));
        float gateScale = *(float*)(gateBlock + blockSize);
        float upScale = *(float*)(upBlock + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(gateBlock + localIdx), gateScale, sdataGate[tid]);
                FastllmMoeFp8Accumulate4(A, i, *(uint32_t*)(upBlock + localIdx), upScale, sdataUp[tid]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < remaining) {
                        float aVal = FastllmMoeFp8Traits<T>::toFloat(A[i + j]);
                        sdataGate[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(gateBlock[localIdx + j]) * gateScale;
                        sdataUp[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(upBlock[localIdx + j]) * upScale;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        if constexpr (Clip) {
            gate = fminf(gate, limit);
            up = fmaxf(-limit, fminf(up, limit));
        }
        C[(size_t)topkSlot * k + p] = FastllmMoeFp8Traits<T>::fromFloat((gate / (1.0f + expf(-gate))) * up);
    }
}

template <typename T, int THREAD_PER_BLOCK, bool SeparateExperts = false>
__global__ void FastllmGemvTypedFP8E4M3Block128TopKDownReduceIndexedKernel(
        T *A, const int32_t *indices, uint8_t **weights, T *C, const float *scores,
        int topk, int m, int k, int perRow, float *perExpert = nullptr) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    int numBlocks = (m - 1) / blockSize + 1;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    const int first = SeparateExperts ? blockIdx.y : 0;
    const int end = SeparateExperts ? first + 1 : topk;
    for (int topkSlot = first; topkSlot < end; topkSlot++) {
        int expertIdx = indices[topkSlot];
        if (expertIdx < 0) continue;
        uint8_t *B = weights[expertIdx];
        const uint8_t *baseB = B + (size_t)st * perRow;
        T *expertInput = A + (size_t)topkSlot * m;

        sdata[tid] = 0.0f;
        for (int blk = 0; blk < numBlocks; blk++) {
            int blkStart = blk * blockSize;
            int blkEnd = min(blkStart + blockSize, m);
            const uint8_t *blkData = baseB + blk * (blockSize + sizeof(float));
            float blkScale = *(float*)(blkData + blockSize);

            for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
                int localIdx = i - blkStart;
                int remaining = blkEnd - i;
                if (remaining >= 4) {
                    FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(blkData + localIdx), blkScale, sdata[tid]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j < remaining) {
                            sdata[tid] += FastllmMoeFp8Traits<T>::toFloat(expertInput[i + j]) *
                                          FastllmMoeFp8Traits<T>::fp8ToFloat(blkData[localIdx + j]) * blkScale;
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float value = FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant);
            if constexpr (SeparateExperts) perExpert[topkSlot * k + st] = value;
            else out += value * scores[topkSlot];
        }
        __syncthreads();
    }

    if (!SeparateExperts && tid == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3FusedTopKSwigluKernel(
        const T *A, const int32_t *indices, const uint8_t *gateWeight, const uint8_t *upWeight,
        const float *gateScales, const float *upScales, T *C,
        int batch, int topk, int hidden, int inter, int experts, int blockM, int blockK, float swigluLimit) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    int token = blockIdx.z;
    if (token >= batch || topkSlot >= topk) {
        return;
    }

    int task = token * topk + topkSlot;
    int expertIdx = indices[task];
    if (expertIdx < 0 || expertIdx >= experts) {
        if (tid == 0) {
            C[(size_t)task * inter + p] = FastllmMoeFp8Traits<T>::fromFloat(0.0f);
        }
        return;
    }

    int ms = (hidden - 1) / blockM + 1;
    int ks = (inter - 1) / blockK + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const T *tokenInput = A + (size_t)token * hidden;
    const uint8_t *baseGate = gateWeight + ((size_t)expertIdx * inter + p) * hidden;
    const uint8_t *baseUp = upWeight + ((size_t)expertIdx * inter + p) * hidden;
    const float *gateRowScales = gateScales + ((size_t)expertIdx * ks + p / blockK) * ms;
    const float *upRowScales = upScales + ((size_t)expertIdx * ks + p / blockK) * ms;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < hidden; i += THREAD_PER_BLOCK * 4) {
        int remaining = hidden - i;
        float gateScale = gateRowScales[i / blockM];
        float upScale = upRowScales[i / blockM];
        if (remaining >= 4) {
            FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(baseGate + i), gateScale, sdataGate[tid]);
            FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(baseUp + i), upScale, sdataUp[tid]);
        } else {
            FastllmMoeFp8AccumulateRemainder(tokenInput, baseGate, i, remaining, gateScale, sdataGate[tid]);
            FastllmMoeFp8AccumulateRemainder(tokenInput, baseUp, i, remaining, upScale, sdataUp[tid]);
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        float gateAct = gate / (1.0f + expf(-gate));
        if (swigluLimit > 0.0f) {
            gateAct = gateAct > swigluLimit ? swigluLimit : gateAct;
            up = up < -swigluLimit ? -swigluLimit : (up > swigluLimit ? swigluLimit : up);
        }
        C[(size_t)task * inter + p] = FastllmMoeFp8Traits<T>::fromFloat(gateAct * up);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3FusedTopKSwigluKernel(
        half *A, const int32_t *indices, uint8_t *gateWeight, uint8_t *upWeight,
        float *gateScales, float *upScales, half *C,
        int batch, int topk, int hidden, int inter, int experts, int blockM, int blockK, float swigluLimit) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    int token = blockIdx.z;
    if (token >= batch || topkSlot >= topk) {
        return;
    }

    int task = token * topk + topkSlot;
    int expertIdx = indices[task];
    if (expertIdx < 0 || expertIdx >= experts) {
        if (tid == 0) {
            C[(size_t)task * inter + p] = (half)0.0f;
        }
        return;
    }

    int ms = (hidden - 1) / blockM + 1;
    int ks = (inter - 1) / blockK + 1;
    const float magicScaleConstant = exp2f(8.0f);
    half *tokenInput = A + (size_t)token * hidden;
    const uint8_t *baseGate = gateWeight + ((size_t)expertIdx * inter + p) * hidden;
    const uint8_t *baseUp = upWeight + ((size_t)expertIdx * inter + p) * hidden;
    float *gateRowScales = gateScales + ((size_t)expertIdx * ks + p / blockK) * ms;
    float *upRowScales = upScales + ((size_t)expertIdx * ks + p / blockK) * ms;
    union_half4 regA;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int i = tid * 4; i < hidden; i += THREAD_PER_BLOCK * 4) {
        int remaining = hidden - i;
        float gateScale = gateRowScales[i / blockM];
        float upScale = upRowScales[i / blockM];
        if (remaining >= 4) {
            uint32_t gateBytes = *(uint32_t*)(baseGate + i);
            uint32_t upBytes = *(uint32_t*)(baseUp + i);
            __half2 gate01 = make_half2(__short_as_half((((gateBytes >> 0) & 0x80) << 8) | (((gateBytes >> 0) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 8) & 0x80) << 8) | (((gateBytes >> 8) & 0x7F) << 7)));
            __half2 gate23 = make_half2(__short_as_half((((gateBytes >> 16) & 0x80) << 8) | (((gateBytes >> 16) & 0x7F) << 7)),
                                        __short_as_half((((gateBytes >> 24) & 0x80) << 8) | (((gateBytes >> 24) & 0x7F) << 7)));
            __half2 up01 = make_half2(__short_as_half((((upBytes >> 0) & 0x80) << 8) | (((upBytes >> 0) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 8) & 0x80) << 8) | (((upBytes >> 8) & 0x7F) << 7)));
            __half2 up23 = make_half2(__short_as_half((((upBytes >> 16) & 0x80) << 8) | (((upBytes >> 16) & 0x7F) << 7)),
                                      __short_as_half((((upBytes >> 24) & 0x80) << 8) | (((upBytes >> 24) & 0x7F) << 7)));
            regA.in = *reinterpret_cast<const uint2 *>(tokenInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
            sdataGate[tid] += ((float)regA.out[0] * (float)gate01.x +
                               (float)regA.out[1] * (float)gate01.y +
                               (float)regA.out[2] * (float)gate23.x +
                               (float)regA.out[3] * (float)gate23.y) * gateScale;
            sdataUp[tid] += ((float)regA.out[0] * (float)up01.x +
                             (float)regA.out[1] * (float)up01.y +
                             (float)regA.out[2] * (float)up23.x +
                             (float)regA.out[3] * (float)up23.y) * upScale;
#else
            __half2 gateProd01 = __hmul2(regA.out2[0], gate01);
            __half2 gateProd23 = __hmul2(regA.out2[1], gate23);
            __half2 gatePair = __hadd2(gateProd01, gateProd23);
            __half gateSum = __hadd(gatePair.x, gatePair.y);
            sdataGate[tid] += __half2float(gateSum) * gateScale;

            __half2 upProd01 = __hmul2(regA.out2[0], up01);
            __half2 upProd23 = __hmul2(regA.out2[1], up23);
            __half2 upPair = __hadd2(upProd01, upProd23);
            __half upSum = __hadd(upPair.x, upPair.y);
            sdataUp[tid] += __half2float(upSum) * upScale;
#endif
        } else {
            for (int j = 0; j < remaining; j++) {
                half gateVal = __float2half((float)__ushort_as_half(((baseGate[i + j] & 0x80) << 8) | ((baseGate[i + j] & 0x7F) << 7)) * gateScale);
                half upVal = __float2half((float)__ushort_as_half(((baseUp[i + j] & 0x80) << 8) | ((baseUp[i + j] & 0x7F) << 7)) * upScale);
                float aVal = __half2float(tokenInput[i + j]);
                sdataGate[tid] += aVal * __half2float(gateVal);
                sdataUp[tid] += aVal * __half2float(upVal);
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = (float)(half)(sdataGate[0] * magicScaleConstant);
        float up = (float)(half)(sdataUp[0] * magicScaleConstant);
        float gateAct = gate / (1.0f + expf(-gate));
        if (swigluLimit > 0.0f) {
            gateAct = gateAct > swigluLimit ? swigluLimit : gateAct;
            up = up < -swigluLimit ? -swigluLimit : (up > swigluLimit ? swigluLimit : up);
        }
        C[(size_t)task * inter + p] = (half)(gateAct * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3FusedTopKDownReduceKernel(
        const T *A, const int32_t *indices, const uint8_t *downWeight, const float *downScales,
        T *C, const float *scores, int batch, int topk, int inter, int hidden, int experts,
        int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    int ms = (inter - 1) / blockM + 1;
    int ks = (hidden - 1) / blockK + 1;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        if (expertIdx < 0 || expertIdx >= experts) {
            continue;
        }
        const uint8_t *baseB = downWeight + ((size_t)expertIdx * hidden + st) * inter;
        const float *rowScales = downScales + ((size_t)expertIdx * ks + st / blockK) * ms;
        const T *expertInput = A + (size_t)task * inter;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < inter; i += THREAD_PER_BLOCK * 4) {
            int remaining = inter - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(baseB + i), curScale, sdata[tid]);
            } else {
                FastllmMoeFp8AccumulateRemainder(expertInput, baseB, i, remaining, curScale, sdata[tid]);
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * scores[task];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * hidden + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmGemvHalfFP8E4M3FusedTopKDownReduceKernel(
        half *A, const int32_t *indices, uint8_t *downWeight, float *downScales,
        half *C, const float *scores, int batch, int topk, int inter, int hidden, int experts,
        int blockM, int blockK) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    int ms = (inter - 1) / blockM + 1;
    int ks = (hidden - 1) / blockK + 1;
    const float magicScaleConstant = exp2f(8.0f);
    union_half4 regA;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        if (expertIdx < 0 || expertIdx >= experts) {
            continue;
        }
        const uint8_t *baseB = downWeight + ((size_t)expertIdx * hidden + st) * inter;
        float *rowScales = downScales + ((size_t)expertIdx * ks + st / blockK) * ms;
        half *expertInput = A + (size_t)task * inter;

        sdata[tid] = 0.0f;
        for (int i = tid * 4; i < inter; i += THREAD_PER_BLOCK * 4) {
            int remaining = inter - i;
            float curScale = rowScales[i / blockM];
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(baseB + i);
                __half2 B01 = make_half2(__short_as_half((((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7)));
                __half2 B23 = make_half2(__short_as_half((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7)),
                                         __short_as_half((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7)));
                regA.in = *reinterpret_cast<const uint2 *>(expertInput + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[tid] += ((float)regA.out[0] * (float)B01.x +
                               (float)regA.out[1] * (float)B01.y +
                               (float)regA.out[2] * (float)B23.x +
                               (float)regA.out[3] * (float)B23.y) * curScale;
#else
                __half2 p01 = __hmul2(regA.out2[0], B01);
                __half2 p23 = __hmul2(regA.out2[1], B23);
                __half2 sumHalvesVec = __hadd2(p01, p23);
                __half sumH = __hadd(sumHalvesVec.x, sumHalvesVec.y);
                sdata[tid] += __half2float(sumH) * curScale;
#endif
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((baseB[i + j] & 0x80) << 8) | ((baseB[i + j] & 0x7F) << 7)) * curScale);
                    sdata[tid] += __half2float(expertInput[i + j]) * __half2float(bVal);
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += (float)(half)(sdata[0] * magicScaleConstant) * scores[task];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * hidden + st] = (half)out;
    }
}

// Qwen3.5 TP2 fused-weight specialization. The lane mapping intentionally
// matches the legacy 64-thread reduction tree so that enabling the default
// fast path does not change FP16/BF16 results.
template <typename T>
__global__ __launch_bounds__(256) void FastllmGemvTypedFP8E4M3FusedTopKSwigluWarpKernel(
        const T *A, const int32_t *indices,
        const uint8_t *gateWeight, const uint8_t *upWeight,
        const float *gateScales, const float *upScales,
        T *C, int experts, float swigluLimit) {
    constexpr int HIDDEN = 2048;
    constexpr int INTER = 256;
    constexpr int TOPK = 8;
    constexpr int BLOCK = 128;
    constexpr int LEGACY_THREADS = 64;
    constexpr int OUTPUTS_PER_CTA = 8;
    constexpr int SCALE_COLS = HIDDEN / BLOCK;
    constexpr int SCALE_ROWS = INTER / BLOCK;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int p = blockIdx.x * OUTPUTS_PER_CTA + warp;
    int topkSlot = blockIdx.y;
    if (p >= INTER || topkSlot >= TOPK) {
        return;
    }

    int expertIdx = indices[topkSlot];
    if (expertIdx < 0 || expertIdx >= experts) {
        if (lane == 0) {
            C[(size_t)topkSlot * INTER + p] = FastllmMoeFp8Traits<T>::fromFloat(0.0f);
        }
        return;
    }

    const uint8_t *baseGate = gateWeight + ((size_t)expertIdx * INTER + p) * HIDDEN;
    const uint8_t *baseUp = upWeight + ((size_t)expertIdx * INTER + p) * HIDDEN;
    const float *gateRowScales = gateScales +
        ((size_t)expertIdx * SCALE_ROWS + p / BLOCK) * SCALE_COLS;
    const float *upRowScales = upScales +
        ((size_t)expertIdx * SCALE_ROWS + p / BLOCK) * SCALE_COLS;

    float gate0 = 0.0f;
    float gate1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
#pragma unroll
    for (int part = 0; part < HIDDEN / (LEGACY_THREADS * 4); part++) {
        int offset0 = lane * 4 + part * LEGACY_THREADS * 4;
        int offset1 = (lane + 32) * 4 + part * LEGACY_THREADS * 4;
        FastllmMoeFp8Accumulate4Legacy(A, offset0,
            *(const uint32_t*)(baseGate + offset0), gateRowScales[offset0 / BLOCK], gate0);
        FastllmMoeFp8Accumulate4Legacy(A, offset1,
            *(const uint32_t*)(baseGate + offset1), gateRowScales[offset1 / BLOCK], gate1);
        FastllmMoeFp8Accumulate4Legacy(A, offset0,
            *(const uint32_t*)(baseUp + offset0), upRowScales[offset0 / BLOCK], up0);
        FastllmMoeFp8Accumulate4Legacy(A, offset1,
            *(const uint32_t*)(baseUp + offset1), upRowScales[offset1 / BLOCK], up1);
    }

    float gate = gate0 + gate1;
    float up = up0 + up1;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(FULL_WARP_MASK, gate, offset);
        up += __shfl_down_sync(FULL_WARP_MASK, up, offset);
    }
    if (lane == 0) {
        const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
        gate = FastllmMoeFp8Round<T>(gate * magicScaleConstant);
        up = FastllmMoeFp8Round<T>(up * magicScaleConstant);
        float gateAct = gate / (1.0f + expf(-gate));
        if (swigluLimit > 0.0f) {
            gateAct = gateAct > swigluLimit ? swigluLimit : gateAct;
            up = up < -swigluLimit ? -swigluLimit : (up > swigluLimit ? swigluLimit : up);
        }
        C[(size_t)topkSlot * INTER + p] = FastllmMoeFp8Traits<T>::fromFloat(gateAct * up);
    }
}

template <typename T>
__global__ __launch_bounds__(256) void FastllmGemvTypedFP8E4M3FusedTopKDownReduceWarpKernel(
        const T *A, const int32_t *indices,
        const uint8_t *downWeight, const float *downScales,
        T *C, const float *scores, int experts) {
    constexpr int INTER = 256;
    constexpr int HIDDEN = 2048;
    constexpr int TOPK = 8;
    constexpr int BLOCK = 128;
    constexpr int OUTPUTS_PER_CTA = 8;
    constexpr int SCALE_COLS = INTER / BLOCK;
    constexpr int SCALE_ROWS = HIDDEN / BLOCK;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int st = blockIdx.x * OUTPUTS_PER_CTA + warp;
    if (st >= HIDDEN) {
        return;
    }

    float out = 0.0f;
    constexpr unsigned int FULL_WARP_MASK = 0xffffffffu;
#pragma unroll
    for (int topkSlot = 0; topkSlot < TOPK; topkSlot++) {
        int expertIdx = indices[topkSlot];
        if (expertIdx < 0 || expertIdx >= experts) {
            continue;
        }
        const uint8_t *baseWeight = downWeight + ((size_t)expertIdx * HIDDEN + st) * INTER;
        const float *rowScales = downScales +
            ((size_t)expertIdx * SCALE_ROWS + st / BLOCK) * SCALE_COLS;
        const T *expertInput = A + (size_t)topkSlot * INTER;

        int offset0 = lane * 4;
        int offset1 = (lane + 32) * 4;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        FastllmMoeFp8Accumulate4Legacy(expertInput, offset0,
            *(const uint32_t*)(baseWeight + offset0), rowScales[offset0 / BLOCK], sum0);
        FastllmMoeFp8Accumulate4Legacy(expertInput, offset1,
            *(const uint32_t*)(baseWeight + offset1), rowScales[offset1 / BLOCK], sum1);
        float sum = sum0 + sum1;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(FULL_WARP_MASK, sum, offset);
        }
        if (lane == 0) {
            out += FastllmMoeFp8Round<T>(sum * FastllmMoeFp8Traits<T>::magicScale()) *
                   scores[topkSlot];
        }
    }
    if (lane == 0) {
        C[st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3Block128FusedTopKSwigluKernel(
        const T *A, const int32_t *indices, const uint8_t *gateWeight, const uint8_t *upWeight,
        T *C, int batch, int topk, int hidden, int inter, int experts, int perRow, float swigluLimit) {
    __shared__ float sdataGate[THREAD_PER_BLOCK];
    __shared__ float sdataUp[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int p = blockIdx.x;
    int topkSlot = blockIdx.y;
    int token = blockIdx.z;
    if (token >= batch || topkSlot >= topk) {
        return;
    }

    int task = token * topk + topkSlot;
    int expertIdx = indices[task];
    if (expertIdx < 0 || expertIdx >= experts) {
        if (tid == 0) {
            C[(size_t)task * inter + p] = FastllmMoeFp8Traits<T>::fromFloat(0.0f);
        }
        return;
    }

    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    const T *tokenInput = A + (size_t)token * hidden;
    const uint8_t *baseGate = gateWeight + ((size_t)expertIdx * inter + p) * perRow;
    const uint8_t *baseUp = upWeight + ((size_t)expertIdx * inter + p) * perRow;
    int numBlocks = (hidden - 1) / blockSize + 1;

    sdataGate[tid] = 0.0f;
    sdataUp[tid] = 0.0f;
    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * blockSize;
        int blkEnd = min(blkStart + blockSize, hidden);
        const uint8_t *gateBlock = baseGate + blk * (blockSize + sizeof(float));
        const uint8_t *upBlock = baseUp + blk * (blockSize + sizeof(float));
        float gateScale = *(float*)(gateBlock + blockSize);
        float upScale = *(float*)(upBlock + blockSize);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            if (remaining >= 4) {
                FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(gateBlock + localIdx), gateScale, sdataGate[tid]);
                FastllmMoeFp8Accumulate4(tokenInput, i, *(uint32_t*)(upBlock + localIdx), upScale, sdataUp[tid]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j < remaining) {
                        float aVal = FastllmMoeFp8Traits<T>::toFloat(tokenInput[i + j]);
                        sdataGate[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(gateBlock[localIdx + j]) * gateScale;
                        sdataUp[tid] += aVal * FastllmMoeFp8Traits<T>::fp8ToFloat(upBlock[localIdx + j]) * upScale;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdataGate[tid] += sdataGate[tid + s];
            sdataUp[tid] += sdataUp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gate = FastllmMoeFp8Round<T>(sdataGate[0] * magicScaleConstant);
        float up = FastllmMoeFp8Round<T>(sdataUp[0] * magicScaleConstant);
        float gateAct = gate / (1.0f + expf(-gate));
        if (swigluLimit > 0.0f) {
            gateAct = gateAct > swigluLimit ? swigluLimit : gateAct;
            up = up < -swigluLimit ? -swigluLimit : (up > swigluLimit ? swigluLimit : up);
        }
        C[(size_t)task * inter + p] = FastllmMoeFp8Traits<T>::fromFloat(gateAct * up);
    }
}

template <typename T, int THREAD_PER_BLOCK>
__global__ void FastllmGemvTypedFP8E4M3Block128FusedTopKDownReduceKernel(
        const T *A, const int32_t *indices, const uint8_t *downWeight, T *C, const float *scores,
        int batch, int topk, int inter, int hidden, int experts, int perRow) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    __shared__ float out;
    unsigned int tid = threadIdx.x;
    int st = blockIdx.x;
    int token = blockIdx.y;
    if (token >= batch) {
        return;
    }

    const int blockSize = 128;
    const float magicScaleConstant = FastllmMoeFp8Traits<T>::magicScale();
    int numBlocks = (inter - 1) / blockSize + 1;

    if (tid == 0) {
        out = 0.0f;
    }
    __syncthreads();

    for (int topkSlot = 0; topkSlot < topk; topkSlot++) {
        int task = token * topk + topkSlot;
        int expertIdx = indices[task];
        if (expertIdx < 0 || expertIdx >= experts) {
            continue;
        }
        const uint8_t *baseB = downWeight + ((size_t)expertIdx * hidden + st) * perRow;
        const T *expertInput = A + (size_t)task * inter;

        sdata[tid] = 0.0f;
        for (int blk = 0; blk < numBlocks; blk++) {
            int blkStart = blk * blockSize;
            int blkEnd = min(blkStart + blockSize, inter);
            const uint8_t *blkData = baseB + blk * (blockSize + sizeof(float));
            float blkScale = *(float*)(blkData + blockSize);

            for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
                int localIdx = i - blkStart;
                int remaining = blkEnd - i;
                if (remaining >= 4) {
                    FastllmMoeFp8Accumulate4(expertInput, i, *(uint32_t*)(blkData + localIdx), blkScale, sdata[tid]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j < remaining) {
                            sdata[tid] += FastllmMoeFp8Traits<T>::toFloat(expertInput[i + j]) *
                                          FastllmMoeFp8Traits<T>::fp8ToFloat(blkData[localIdx + j]) * blkScale;
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            out += FastllmMoeFp8Round<T>(sdata[0] * magicScaleConstant) * scores[task];
        }
        __syncthreads();
    }

    if (tid == 0) {
        C[(size_t)token * hidden + st] = FastllmMoeFp8Traits<T>::fromFloat(out);
    }
}

void LaunchFastllmGemmBF16FP8E4M3Swiglu(__nv_bfloat16 *input, uint8_t *weight, __nv_bfloat16 *output,
                                        float *scales, int m, int k, int blockM, int blockK) {
    FastllmGemvTypedFP8E4M3SwigluKernel<__nv_bfloat16, 64> <<< k, 64 >>>(input, weight, output, scales, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3AddTo(__nv_bfloat16 *input, uint8_t *weight, __nv_bfloat16 *output,
                                       float *scales, float alpha, bool overwrite, int m, int k,
                                       int blockM, int blockK) {
    FastllmGemvTypedFP8E4M3AddToKernel<__nv_bfloat16, 64> <<< k, 64 >>>(
        input, weight, output, scales, alpha, overwrite, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3TopKSwiglu(__nv_bfloat16 *input, uint8_t **weights, float **scales,
                                            __nv_bfloat16 *output, int topk, int m, int k,
                                            int blockM, int blockK) {
    dim3 grid(k, topk);
    FastllmGemvTypedFP8E4M3TopKSwigluKernel<__nv_bfloat16, 64> <<< grid, 64 >>>(
        input, weights, scales, output, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3TopKDownReduce(__nv_bfloat16 *input, uint8_t **weights, float **scales,
                                                __nv_bfloat16 *output, float *scores, int topk,
                                                int m, int k, int blockM, int blockK) {
    FastllmGemvTypedFP8E4M3TopKDownReduceKernel<__nv_bfloat16, 64> <<< k, 64 >>>(
        input, weights, scales, output, scores, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3TopKSwigluIndexed(__nv_bfloat16 *input, const int32_t *indices,
                                                   uint8_t **weights, float **scales, __nv_bfloat16 *output,
                                                   int topk, int m, int k, int blockM, int blockK) {
    dim3 grid(k, topk);
    FastllmGemvTypedFP8E4M3TopKSwigluIndexedKernel<__nv_bfloat16, 64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3TopKDownReduceIndexed(__nv_bfloat16 *input, const int32_t *indices,
                                                       uint8_t **weights, float **scales, __nv_bfloat16 *output,
                                                       const float *scores, int topk,
                                                       int m, int k, int blockM, int blockK) {
    FastllmGemvTypedFP8E4M3TopKDownReduceIndexedKernel<__nv_bfloat16, 64> <<< k, 64 >>>(
        input, indices, weights, scales, output, scores, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3SmallBatchTopKSwigluIndexed(__nv_bfloat16 *input, const int32_t *indices,
                                                             uint8_t **weights, float **scales,
                                                             __nv_bfloat16 *output, int batch, int topk,
                                                             int m, int k, int blockM, int blockK) {
    dim3 grid(k, batch * topk);
    FastllmGemvTypedFP8E4M3SmallBatchTopKSwigluIndexedKernel<__nv_bfloat16, 64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, batch, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmBF16FP8E4M3SmallBatchTopKDownReduceIndexed(__nv_bfloat16 *input, const int32_t *indices,
                                                                 uint8_t **weights, float **scales,
                                                                 __nv_bfloat16 *output, const float *scores,
                                                                 int batch, int topk, int m, int k,
                                                                 int blockM, int blockK) {
    dim3 grid(k, batch);
    FastllmGemvTypedFP8E4M3SmallBatchTopKDownReduceIndexedKernel<__nv_bfloat16, 64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, scores, batch, topk, m, k, blockM, blockK);
}

template <int PART>
void LaunchFastllmGemmBF16FP8E4M3GroupedTopKSwigluIndexed(__nv_bfloat16 *input, const int *routeRows,
                                                          const int *expertStarts, const int *expertCounts,
                                                          uint8_t **weights, float **scales, __nv_bfloat16 *output,
                                                          int experts, int maxExpertTasks, int m, int k,
                                                          int blockM, int blockK) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvTypedFP8E4M3GroupedTopKSwigluIndexedKernel<__nv_bfloat16, 64, PART> <<< grid, 64 >>>(
        input, routeRows, expertStarts, expertCounts, weights, scales, output, maxChunks, m, k, blockM, blockK);
}

template <int PART>
void LaunchFastllmGemmBF16FP8E4M3GroupedTopKDownScatterIndexed(__nv_bfloat16 *input, const int *routeRows,
                                                               const float *routeScales,
                                                               const int *expertStarts, const int *expertCounts,
                                                               uint8_t **weights, float **scales, __nv_bfloat16 *output,
                                                               int experts, int maxExpertTasks, int m, int k,
                                                               int blockM, int blockK) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvTypedFP8E4M3GroupedTopKDownScatterIndexedKernel<__nv_bfloat16, 64, PART> <<< grid, 64 >>>(
        input, routeRows, routeScales, expertStarts, expertCounts, weights, scales, output, maxChunks, m, k, blockM, blockK);
}

void LaunchFastllmGroupedMoeReduceOutputBF16(__nv_bfloat16 *partOutput, const int *routePositions,
                                             __nv_bfloat16 *output, int batch, int topk, int hidden) {
    dim3 block(256);
    dim3 grid((hidden + block.x - 1) / block.x, batch);
    FastllmGroupedMoeReduceOutputTypedKernel<__nv_bfloat16> <<< grid, block >>>(
        partOutput, routePositions, output, batch, topk, hidden);
}

void LaunchFastllmGemmBF16FP8E4M3Block128Swiglu(__nv_bfloat16 *input, uint8_t *weight,
                                                __nv_bfloat16 *output, int m, int k, int perRow) {
    FastllmGemvTypedFP8E4M3Block128SwigluKernel<__nv_bfloat16, 64> <<< k, 64 >>>(
        input, weight, output, m, k, perRow);
}

void LaunchFastllmGemmBF16FP8E4M3Block128AddTo(__nv_bfloat16 *input, uint8_t *weight,
                                               __nv_bfloat16 *output, float alpha, bool overwrite,
                                               int m, int k, int perRow) {
    FastllmGemvTypedFP8E4M3Block128AddToKernel<__nv_bfloat16, 64> <<< k, 64 >>>(
        input, weight, output, alpha, overwrite, m, k, perRow);
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128TopKSwigluIndexed(
        T *input, const int32_t *indices, uint8_t **weights, T *output,
        int topk, int m, int k, int perRow) {
    dim3 grid(k, topk);
    FastllmGemvTypedFP8E4M3Block128TopKSwigluIndexedKernel<T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, topk, m, k, perRow);
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128TopKDownReduceIndexed(
        T *input, const int32_t *indices, uint8_t **weights, T *output, const float *scores,
        int topk, int m, int k, int perRow) {
    FastllmGemvTypedFP8E4M3Block128TopKDownReduceIndexedKernel<T, 64> <<< k, 64 >>>(
        input, indices, weights, output, scores, topk, m, k, perRow);
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3FusedTopKSwiglu(
        T *input, const int32_t *indices, uint8_t *gateWeight, uint8_t *upWeight,
        float *gateScales, float *upScales, T *output,
        int batch, int topk, int hidden, int inter, int experts, int blockM, int blockK,
        float swigluLimit, bool allowWarpSpecialization) {
    if (allowWarpSpecialization && batch == 1 && topk == 8 && hidden == 2048 && inter == 256 &&
        blockM == 128 && blockK == 128) {
        dim3 grid(inter / 8, topk);
        FastllmGemvTypedFP8E4M3FusedTopKSwigluWarpKernel<T><<<grid, 256>>>(
            input, indices, gateWeight, upWeight, gateScales, upScales,
            output, experts, swigluLimit);
        return;
    }
    dim3 grid(inter, topk, batch);
    if constexpr (std::is_same_v<T, half>) {
        FastllmGemvHalfFP8E4M3FusedTopKSwigluKernel<64> <<< grid, 64 >>>(
            input, indices, gateWeight, upWeight, gateScales, upScales, output,
            batch, topk, hidden, inter, experts, blockM, blockK, swigluLimit);
    } else {
        FastllmGemvTypedFP8E4M3FusedTopKSwigluKernel<T, 64> <<< grid, 64 >>>(
            input, indices, gateWeight, upWeight, gateScales, upScales, output,
            batch, topk, hidden, inter, experts, blockM, blockK, swigluLimit);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3FusedTopKDownReduce(
        T *input, const int32_t *indices, uint8_t *downWeight, float *downScales,
        T *output, const float *scores, int batch, int topk, int inter, int hidden, int experts,
        int blockM, int blockK, bool allowWarpSpecialization) {
    if (allowWarpSpecialization && batch == 1 && topk == 8 && inter == 256 && hidden == 2048 &&
        blockM == 128 && blockK == 128) {
        FastllmGemvTypedFP8E4M3FusedTopKDownReduceWarpKernel<T><<<hidden / 8, 256>>>(
            input, indices, downWeight, downScales, output, scores, experts);
        return;
    }
    dim3 grid(hidden, batch);
    if constexpr (std::is_same_v<T, half>) {
        FastllmGemvHalfFP8E4M3FusedTopKDownReduceKernel<64> <<< grid, 64 >>>(
            input, indices, downWeight, downScales, output, scores,
            batch, topk, inter, hidden, experts, blockM, blockK);
    } else {
        FastllmGemvTypedFP8E4M3FusedTopKDownReduceKernel<T, 64> <<< grid, 64 >>>(
            input, indices, downWeight, downScales, output, scores,
            batch, topk, inter, hidden, experts, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128FusedTopKSwiglu(
        const T *input, const int32_t *indices, const uint8_t *gateWeight, const uint8_t *upWeight,
        T *output, int batch, int topk, int hidden, int inter, int experts, int perRow, float swigluLimit) {
    dim3 grid(inter, topk, batch);
    FastllmGemvTypedFP8E4M3Block128FusedTopKSwigluKernel<T, 64> <<< grid, 64 >>>(
        input, indices, gateWeight, upWeight, output, batch, topk, hidden, inter, experts, perRow, swigluLimit);
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128FusedTopKDownReduce(
        const T *input, const int32_t *indices, const uint8_t *downWeight, T *output, const float *scores,
        int batch, int topk, int inter, int hidden, int experts, int perRow) {
    dim3 grid(hidden, batch);
    FastllmGemvTypedFP8E4M3Block128FusedTopKDownReduceKernel<T, 64> <<< grid, 64 >>>(
        input, indices, downWeight, output, scores, batch, topk, inter, hidden, experts, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4TopKSwiglu(T *input, uint8_t **weights, T *output,
                                                  int topk, int m, int k, int perRow) {
    dim3 grid(k, topk);
    FastllmGemvTypedNVFP4Block16TopKSwigluKernel<SCALE_FORMAT, T, 64> <<< grid, 64 >>>(
        input, weights, output, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4TopKDownReduce(T *input, uint8_t **weights, T *output,
                                                      float *scores, int topk, int m, int k, int perRow) {
    FastllmGemvTypedNVFP4Block16TopKDownReduceKernel<SCALE_FORMAT, T, 64> <<< k, 64 >>>(
        input, weights, output, scores, topk, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4TopKSwigluIndexed(T *input, const int32_t *indices,
                                                         uint8_t **weights, T *output,
                                                         int topk, int m, int k, int perRow) {
    dim3 grid(k, topk);
    if constexpr (SCALE_FORMAT == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
                  std::is_same_v<T, __nv_bfloat16>) {
        using Config = FastllmMoeNVFP4PackedDecodeConfig;
        if (topk == Config::topk && m == Config::hidden && k == Config::inter &&
            perRow == Config::gateRowBytes) {
            FastllmGemvBFloat16NVFP4PackedTopKSwigluIndexedKernel<<<grid, Config::groupThreads>>>(
                input, indices, weights, output, m, k, perRow);
            return;
        }
    }
    FastllmGemvTypedNVFP4Block16TopKSwigluIndexedKernel<SCALE_FORMAT, T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, topk, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4TopKDownReduceIndexed(T *input, const int32_t *indices,
                                                             uint8_t **weights, T *output,
                                                             const float *scores, int topk, int m, int k,
                                                             int perRow) {
    if constexpr (SCALE_FORMAT == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
                  std::is_same_v<T, __nv_bfloat16>) {
        using Config = FastllmMoeNVFP4PackedDecodeConfig;
        if (topk == Config::topk && m == Config::inter && k == Config::hidden &&
            perRow == Config::downRowBytes) {
            FastllmGemvBFloat16NVFP4PackedTopKDownReduceIndexedKernel<<<k, Config::downThreads>>>(
                input, indices, weights, output, scores, topk, m, perRow);
            return;
        }
    }
    if (topk > 0 && topk <= 16) {
        constexpr int groupThreads = 64;
        FastllmGemvTypedNVFP4Block16TopKDownReduceIndexedParallelKernel<
            SCALE_FORMAT, T, groupThreads, 16><<<k, topk * groupThreads>>>(
                input, indices, weights, output, scores, topk, m, k, perRow);
        return;
    }
    FastllmGemvTypedNVFP4Block16TopKDownReduceIndexedKernel<SCALE_FORMAT, T, 64> <<< k, 64 >>>(
        input, indices, weights, output, scores, topk, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4SmallBatchTopKSwigluIndexed(T *input, const int32_t *indices,
                                                                   uint8_t **weights, T *output,
                                                                   int batch, int topk, int m, int k,
                                                                   int perRow) {
    dim3 grid(k, batch * topk);
    FastllmGemvTypedNVFP4Block16SmallBatchTopKSwigluIndexedKernel<SCALE_FORMAT, T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, batch, topk, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T>
static void LaunchFastllmGemmTypedNVFP4SmallBatchTopKDownReduceIndexed(T *input, const int32_t *indices,
                                                                       uint8_t **weights, T *output,
                                                                       const float *scores, int batch, int topk,
                                                                       int m, int k, int perRow) {
    dim3 grid(k, batch);
    FastllmGemvTypedNVFP4Block16SmallBatchTopKDownReduceIndexedKernel<SCALE_FORMAT, T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, scores, batch, topk, m, k, perRow);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactTopKSwigluIndexed(T *input, const int32_t *indices,
                                                                uint8_t **weights, T *output,
                                                                int topk, int m, int k,
                                                                int blockK, int blockM, int scaleCols) {
    dim3 grid(k, topk);
    FastllmGemvTypedNVFP4CompactTopKSwigluIndexedKernel<T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, topk, m, k, blockK, blockM, scaleCols);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactTopKDownReduceIndexed(T *input, const int32_t *indices,
                                                                    uint8_t **weights, T *output,
                                                                    const float *scores, int topk, int m, int k,
                                                                    int blockK, int blockM, int scaleCols) {
    if (topk > 0 && topk <= 16) {
        constexpr int groupThreads = 64;
        FastllmGemvTypedNVFP4CompactTopKDownReduceIndexedParallelKernel<
            T, groupThreads, 16><<<k, topk * groupThreads>>>(
                input, indices, weights, output, scores, topk, m, k,
                blockK, blockM, scaleCols);
        return;
    }
    FastllmGemvTypedNVFP4CompactTopKDownReduceIndexedKernel<T, 64> <<< k, 64 >>>(
        input, indices, weights, output, scores, topk, m, k, blockK, blockM, scaleCols);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactExpertParallel(
        T *input, const int32_t *globalIndices, uint8_t **gateWeights,
        uint8_t **downWeights, T *intermediate, T *output, const float *scores,
        int topk, int ownerRank, int ownerCount, int hidden, int inter,
        int gateBlockK, int gateBlockM, int gateScaleCols,
        int downBlockK, int downBlockM, int downScaleCols) {
    dim3 gateGrid(inter, topk);
    FastllmGemvTypedNVFP4CompactExpertParallelSwigluKernel<T, 64><<<gateGrid, 64>>>(
        input, globalIndices, gateWeights, intermediate, topk, ownerRank, ownerCount,
        hidden, inter, gateBlockK, gateBlockM, gateScaleCols);
    FastllmGemvTypedNVFP4CompactExpertParallelDownReduceSerialKernel<T, 64>
        <<<hidden, 64>>>(intermediate, globalIndices, downWeights, output, scores,
                         topk, ownerRank, ownerCount, inter, hidden,
                         downBlockK, downBlockM, downScaleCols);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactSharedFP8TopKSwigluIndexed(
        T *input, const int32_t *indices, uint8_t **routedWeights,
        const uint8_t *sharedWeight, const float *sharedScales, T *output,
        int topk, int m, int k,
        int routedBlockK, int routedBlockM, int routedScaleCols,
        int sharedBlockK, int sharedBlockM) {
    dim3 grid(k, topk + 1);
    FastllmGemvTypedNVFP4CompactSharedFP8TopKSwigluIndexedKernel<T, 64><<<grid, 64>>>(
        input, indices, routedWeights, sharedWeight, sharedScales, output,
        topk, m, k, routedBlockK, routedBlockM, routedScaleCols,
        sharedBlockK, sharedBlockM);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactSharedFP8TopKDownReduceIndexed(
        T *input, const int32_t *indices, uint8_t **routedWeights,
        const uint8_t *sharedWeight, const float *sharedScales, T *output,
        const float *scores, float sharedScale, int topk, int m, int k,
        int routedBlockK, int routedBlockM, int routedScaleCols,
        int sharedBlockK, int sharedBlockM) {
    constexpr int groupThreads = 64;
    constexpr int maxRoutes = 16;
    FastllmGemvTypedNVFP4CompactSharedFP8TopKDownReduceIndexedParallelKernel<
        T, groupThreads, maxRoutes><<<k, (topk + 1) * groupThreads>>>(
            input, indices, routedWeights, sharedWeight, sharedScales, output,
            scores, sharedScale, topk, m, k,
            routedBlockK, routedBlockM, routedScaleCols,
            sharedBlockK, sharedBlockM);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactSmallBatchTopKSwigluIndexed(T *input, const int32_t *indices,
                                                                          uint8_t **weights, T *output,
                                                                          int batch, int topk, int m, int k,
                                                                          int blockK, int blockM, int scaleCols) {
    dim3 grid(k, batch * topk);
    FastllmGemvTypedNVFP4CompactSmallBatchTopKSwigluIndexedKernel<T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, batch, topk, m, k, blockK, blockM, scaleCols);
}

template <typename T>
static void LaunchFastllmGemmTypedNVFP4CompactSmallBatchTopKDownReduceIndexed(T *input, const int32_t *indices,
                                                                              uint8_t **weights, T *output,
                                                                              const float *scores, int batch, int topk,
                                                                              int m, int k,
                                                                              int blockK, int blockM, int scaleCols) {
    dim3 grid(k, batch);
    FastllmGemvTypedNVFP4CompactSmallBatchTopKDownReduceIndexedKernel<T, 64> <<< grid, 64 >>>(
        input, indices, weights, output, scores, batch, topk, m, k, blockK, blockM, scaleCols);
}

template <fastllm::DataType SCALE_FORMAT, typename T, int PART>
static void LaunchFastllmGemmTypedNVFP4GroupedTopKSwigluIndexed(T *input, const int *routeRows,
                                                                const int *expertStarts, const int *expertCounts,
                                                                uint8_t **weights, T *output,
                                                                int experts, int maxExpertTasks, int m, int k,
                                                                int perRow) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvTypedNVFP4Block16GroupedTopKSwigluIndexedKernel<SCALE_FORMAT, T, 64, PART> <<< grid, 64 >>>(
        input, routeRows, expertStarts, expertCounts, weights, output, maxChunks, m, k, perRow);
}

template <fastllm::DataType SCALE_FORMAT, typename T, int PART>
static void LaunchFastllmGemmTypedNVFP4GroupedTopKDownScatterIndexed(T *input, const int *routeRows,
                                                                     const float *routeScales,
                                                                     const int *expertStarts, const int *expertCounts,
                                                                     uint8_t **weights, T *output,
                                                                     int experts, int maxExpertTasks, int m, int k,
                                                                     int perRow) {
    int maxChunks = (maxExpertTasks + PART - 1) / PART;
    dim3 grid(k, experts, maxChunks);
    FastllmGemvTypedNVFP4Block16GroupedTopKDownScatterIndexedKernel<SCALE_FORMAT, T, 64, PART> <<< grid, 64 >>>(
        input, routeRows, routeScales, expertStarts, expertCounts, weights, output, maxChunks, m, k, perRow);
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Swiglu(T *input, uint8_t *weight, T *output, float *scales,
                                                int m, int k, int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3Swiglu(input, weight, output, scales, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3Swiglu(input, weight, output, scales, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3AddTo(T *input, uint8_t *weight, T *output, float *scales,
                                               float alpha, bool overwrite, int m, int k,
                                               int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3AddTo(input, weight, output, scales, alpha, overwrite, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3AddTo(input, weight, output, scales, alpha, overwrite, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3TopKSwiglu(T *input, uint8_t **weights, float **scales,
                                                    T *output, int topk, int m, int k,
                                                    int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3TopKSwiglu(input, weights, scales, output, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3TopKSwiglu(input, weights, scales, output, topk, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3TopKDownReduce(T *input, uint8_t **weights, float **scales,
                                                        T *output, float *scores, int topk, int m, int k,
                                                        int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3TopKDownReduce(input, weights, scales, output, scores, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3TopKDownReduce(input, weights, scales, output, scores, topk, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3TopKSwigluIndexed(T *input, const int32_t *indices,
                                                           uint8_t **weights, float **scales, T *output,
                                                           int topk, int m, int k, int blockM, int blockK,
                                                           bool allowWarpSpecialization) {
    if (allowWarpSpecialization && topk == 8 && m == 2048 && k == 256 &&
        blockM == 128 && blockK == 128) {
        dim3 grid(k / 8, topk);
        FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<T><<<grid, 256>>>(
            input, indices, weights, scales, output);
        return;
    }
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3TopKSwigluIndexed(input, indices, weights, scales, output, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3TopKSwigluIndexed(input, indices, weights, scales, output, topk, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3TopKDownReduceIndexed(T *input, const int32_t *indices,
                                                               uint8_t **weights, float **scales, T *output,
                                                               const float *scores, int topk, int m, int k,
                                                               int blockM, int blockK,
                                                               bool allowWarpSpecialization) {
    if (allowWarpSpecialization && topk == 8 && m == 256 && k == 2048 &&
        blockM == 128 && blockK == 128) {
        FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<T><<<k / 8, 256>>>(
            input, indices, weights, scales, output, scores);
        return;
    }
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3TopKDownReduceIndexed(input, indices, weights, scales, output, scores, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3TopKDownReduceIndexed(input, indices, weights, scales, output, scores, topk, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3SmallBatchTopKSwigluIndexed(T *input, const int32_t *indices,
                                                                     uint8_t **weights, float **scales, T *output,
                                                                     int batch, int topk, int m, int k,
                                                                     int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKSwigluIndexed(input, indices, weights, scales, output, batch, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3SmallBatchTopKSwigluIndexed(input, indices, weights, scales, output, batch, topk, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3SmallBatchTopKDownReduceIndexed(T *input, const int32_t *indices,
                                                                         uint8_t **weights, float **scales, T *output,
                                                                         const float *scores, int batch, int topk,
                                                                         int m, int k, int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKDownReduceIndexed(input, indices, weights, scales, output, scores, batch, topk, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3SmallBatchTopKDownReduceIndexed(input, indices, weights, scales, output, scores, batch, topk, m, k, blockM, blockK);
    }
}

template <typename T, int PART>
static void LaunchFastllmGemmTypedFP8E4M3GroupedTopKSwigluIndexed(T *input, const int *routeRows,
                                                                  const int *expertStarts, const int *expertCounts,
                                                                  uint8_t **weights, float **scales, T *output,
                                                                  int experts, int maxExpertTasks, int m, int k,
                                                                  int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3GroupedTopKSwigluIndexed<PART>(
            input, routeRows, expertStarts, expertCounts, weights, scales, output,
            experts, maxExpertTasks, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3GroupedTopKSwigluIndexed<PART>(
            input, routeRows, expertStarts, expertCounts, weights, scales, output,
            experts, maxExpertTasks, m, k, blockM, blockK);
    }
}

template <typename T, int PART>
static void LaunchFastllmGemmTypedFP8E4M3GroupedTopKDownScatterIndexed(T *input, const int *routeRows,
                                                                       const float *routeScales,
                                                                       const int *expertStarts, const int *expertCounts,
                                                                       uint8_t **weights, float **scales, T *output,
                                                                       int experts, int maxExpertTasks, int m, int k,
                                                                       int blockM, int blockK) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3GroupedTopKDownScatterIndexed<PART>(
            input, routeRows, routeScales, expertStarts, expertCounts, weights, scales, output,
            experts, maxExpertTasks, m, k, blockM, blockK);
    } else {
        LaunchFastllmGemmBF16FP8E4M3GroupedTopKDownScatterIndexed<PART>(
            input, routeRows, routeScales, expertStarts, expertCounts, weights, scales, output,
            experts, maxExpertTasks, m, k, blockM, blockK);
    }
}

template <typename T>
static void LaunchFastllmGroupedMoeReduceOutputTyped(T *partOutput, const int *routePositions,
                                                     T *output, int batch, int topk, int hidden) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGroupedMoeReduceOutput(partOutput, routePositions, output, batch, topk, hidden);
    } else {
        LaunchFastllmGroupedMoeReduceOutputBF16(partOutput, routePositions, output, batch, topk, hidden);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128Swiglu(T *input, uint8_t *weight, T *output,
                                                        int m, int k, int perRow) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3Block128Swiglu(input, weight, output, m, k, perRow);
    } else {
        LaunchFastllmGemmBF16FP8E4M3Block128Swiglu(input, weight, output, m, k, perRow);
    }
}

template <typename T>
static void LaunchFastllmGemmTypedFP8E4M3Block128AddTo(T *input, uint8_t *weight, T *output,
                                                       float alpha, bool overwrite, int m, int k, int perRow) {
    if constexpr (std::is_same_v<T, half>) {
        LaunchFastllmGemmFp16FP8E4M3Block128AddTo(input, weight, output, alpha, overwrite, m, k, perRow);
    } else {
        LaunchFastllmGemmBF16FP8E4M3Block128AddTo(input, weight, output, alpha, overwrite, m, k, perRow);
    }
}

template <typename T>
static bool FastllmCudaTypedMatMulFP8E4M3Swiglu(const fastllm::Data &input, fastllm::Data &weight,
                                                const fastllm::Data &bias, fastllm::Data &output,
                                                int n, int m, int k) {
    if (n != 1 || bias.dims.size() > 0 || weight.dataType != fastllm::DataType::FP8_E4M3 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || weight.blockM <= 0 || weight.blockK <= 0) {
        return false;
    }
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weight, bias, k);
    if (input.dataDevice == fastllm::DataDevice::CUDA) {
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
    }
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Allocate(false);
    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    float *cudaScales = (float*)weight.extraCudaData[0];
    LaunchFastllmGemmTypedFP8E4M3Swiglu(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaScales, m, k, weight.blockM, weight.blockK);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

template <typename T>
static bool FastllmCudaTypedMatMulFP8E4M3AddTo(const fastllm::Data &input, fastllm::Data &weight,
                                               fastllm::Data &output, float alpha, bool overwrite,
                                               int n, int m, int k) {
    if (n != 1 || weight.dataType != fastllm::DataType::FP8_E4M3 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        output.dataType != FastllmMoeFp8Traits<T>::dataType ||
        weight.blockM <= 0 || weight.blockK <= 0) {
        return false;
    }
    fastllm::Data emptyBias;
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weight, emptyBias, k);
    if (input.dataDevice == fastllm::DataDevice::CUDA) {
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
    }
    output.Allocate(false);
    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    float *cudaScales = (float*)weight.extraCudaData[0];
    LaunchFastllmGemmTypedFP8E4M3AddTo(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaScales, alpha, overwrite, m, k, weight.blockM, weight.blockK);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

template <typename T>
static bool FastllmCudaTypedMatMulFP8E4M3Block128Swiglu(const fastllm::Data &input, fastllm::Data &weight,
                                                        const fastllm::Data &bias, fastllm::Data &output,
                                                        int n, int m, int k) {
    if (n != 1 || bias.dims.size() > 0 || weight.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType) {
        return false;
    }
    if (input.dataDevice == fastllm::DataDevice::CUDA) {
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
    }
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Allocate(false);
    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    size_t perRow = m + ((m - 1) / 128 + 1) * sizeof(float);
    LaunchFastllmGemmTypedFP8E4M3Block128Swiglu(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, m, k, perRow);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

template <typename T>
static bool FastllmCudaTypedMatMulFP8E4M3Block128AddTo(const fastllm::Data &input, fastllm::Data &weight,
                                                       fastllm::Data &output, float alpha, bool overwrite,
                                                       int n, int m, int k) {
    if (n != 1 || weight.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        output.dataType != FastllmMoeFp8Traits<T>::dataType) {
        return false;
    }
    if (input.dataDevice == fastllm::DataDevice::CUDA) {
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
    }
    output.Allocate(false);
    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    size_t perRow = m + ((m - 1) / 128 + 1) * sizeof(float);
    LaunchFastllmGemmTypedFP8E4M3Block128AddTo(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, alpha, overwrite, m, k, perRow);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaHalfMatMulFloatFP8E4M3Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Swiglu<half>(input, weight, bias, output, n, m, k);
}

bool FastllmCudaHalfMatMulFloatFP8E4M3AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3AddTo<half>(input, weight, output, alpha, overwrite, n, m, k);
}

bool FastllmCudaBFloat16MatMulFP8E4M3Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Swiglu<__nv_bfloat16>(input, weight, bias, output, n, m, k);
}

bool FastllmCudaBFloat16MatMulFP8E4M3AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3AddTo<__nv_bfloat16>(input, weight, output, alpha, overwrite, n, m, k);
}

struct FastllmMoeFp8Batch1Scratch {
    int capacity = 0;
    uint8_t **gateWeights = nullptr;
    float **gateScales = nullptr;
    uint8_t **downWeights = nullptr;
    float **downScales = nullptr;
    float *scores = nullptr;
};

static std::map<int, FastllmMoeFp8Batch1Scratch> fastllmMoeFp8Batch1Scratch;
static std::mutex fastllmMoeFp8Batch1ScratchMutex;

static FastllmMoeFp8Batch1Scratch &FastllmGetMoeFp8Batch1Scratch(int topk) {
    int deviceId = FastllmCudaGetDevice();
    std::lock_guard<std::mutex> guard(fastllmMoeFp8Batch1ScratchMutex);
    FastllmMoeFp8Batch1Scratch &scratch = fastllmMoeFp8Batch1Scratch[deviceId];
    if (scratch.capacity < topk) {
        scratch.capacity = topk;
        size_t ptrBytes = (size_t)topk * sizeof(void*);
        scratch.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
        scratch.gateScales = (float**)FastllmCudaMalloc(ptrBytes);
        scratch.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
        scratch.downScales = (float**)FastllmCudaMalloc(ptrBytes);
        scratch.scores = (float*)FastllmCudaMalloc((size_t)topk * sizeof(float));
    }
    return scratch;
}

struct FastllmMoeFp8ExpertTable {
    bool aligned16 = false;
    bool inited = false;
    bool exactHalfScales = false;
    bool blockMarlinScales = false;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    int gateBlockM = 0;
    int gateBlockK = 0;
    int downBlockM = 0;
    int downBlockK = 0;
    uint8_t **gateWeights = nullptr;
    float **gateScales = nullptr;
    uint8_t **downWeights = nullptr;
    float **downScales = nullptr;
};

static std::map<std::pair<int, const void*>, FastllmMoeFp8ExpertTable> fastllmMoeFp8ExpertTables;
static std::mutex fastllmMoeFp8ExpertTablesMutex;

bool FastllmCudaRegisterMoeFp8ExpertTableFromPacked(fastllm::Data **weights, int weightsBatch, int hidden, int inter,
                                                    void *packedGateWeights, void *packedGateScales,
                                                    void *packedDownWeights, void *packedDownScales,
                                                    int gateBlockM, int gateBlockK, int downBlockM, int downBlockK) {
    if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1) ||
        hidden <= 0 || inter <= 0 || gateBlockM <= 0 || gateBlockK <= 0 || downBlockM <= 0 || downBlockK <= 0 ||
        packedGateWeights == nullptr || packedGateScales == nullptr ||
        packedDownWeights == nullptr || packedDownScales == nullptr) {
        return false;
    }
    int experts = weightsBatch / 2 - 1;
    if (experts <= 0 || weights[2] == nullptr) {
        return false;
    }

    int gateScaleRows = (inter * 2 + gateBlockK - 1) / gateBlockK;
    int gateScaleCols = (hidden + gateBlockM - 1) / gateBlockM;
    int downScaleRows = (hidden + downBlockK - 1) / downBlockK;
    int downScaleCols = (inter + downBlockM - 1) / downBlockM;
    size_t gateWeightBytes = (size_t)inter * 2 * hidden;
    size_t downWeightBytes = (size_t)hidden * inter;
    size_t gateScaleElements = (size_t)gateScaleRows * gateScaleCols;
    size_t downScaleElements = (size_t)downScaleRows * downScaleCols;

    std::vector<uint8_t*> hGateWeights(experts), hDownWeights(experts);
    std::vector<float*> hGateScales(experts), hDownScales(experts);
    for (int e = 0; e < experts; e++) {
        hGateWeights[e] = (uint8_t*)packedGateWeights + (size_t)e * gateWeightBytes;
        hDownWeights[e] = (uint8_t*)packedDownWeights + (size_t)e * downWeightBytes;
        hGateScales[e] = (float*)packedGateScales + (size_t)e * gateScaleElements;
        hDownScales[e] = (float*)packedDownScales + (size_t)e * downScaleElements;
    }

    int deviceId = FastllmCudaGetDevice();
    auto key = std::make_pair(deviceId, (const void*)weights[2]);
    std::lock_guard<std::mutex> guard(fastllmMoeFp8ExpertTablesMutex);
    FastllmMoeFp8ExpertTable &cached = fastllmMoeFp8ExpertTables[key];
    if (cached.inited &&
        (cached.experts != experts || cached.hidden != hidden || cached.inter != inter)) {
        return false;
    }

    size_t ptrBytes = (size_t)experts * sizeof(void*);
    if (cached.gateWeights == nullptr) {
        cached.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    }
    if (cached.gateScales == nullptr) {
        cached.gateScales = (float**)FastllmCudaMalloc(ptrBytes);
    }
    if (cached.downWeights == nullptr) {
        cached.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    }
    if (cached.downScales == nullptr) {
        cached.downScales = (float**)FastllmCudaMalloc(ptrBytes);
    }
    if (cached.gateWeights == nullptr || cached.gateScales == nullptr ||
        cached.downWeights == nullptr || cached.downScales == nullptr) {
        return false;
    }

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(cached.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when registering packed MoE gate pointer table!", state);
    state = cudaMemcpyAsync(cached.gateScales, hGateScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when registering packed MoE gate scale table!", state);
    state = cudaMemcpyAsync(cached.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when registering packed MoE down pointer table!", state);
    state = cudaMemcpyAsync(cached.downScales, hDownScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when registering packed MoE down scale table!", state);

    // Replacing an existing table invalidates its original per-expert alignment check.
    cached.aligned16 = false;
    cached.exactHalfScales = false;
    cached.blockMarlinScales = false;
    cached.inited = true;
    cached.experts = experts;
    cached.hidden = hidden;
    cached.inter = inter;
    cached.gateBlockM = gateBlockM;
    cached.gateBlockK = gateBlockK;
    cached.downBlockM = downBlockM;
    cached.downBlockK = downBlockK;
    return true;
}

static bool FastllmGetMoeFp8ExpertTable(fastllm::Data **weights, int weightsBatch, int hidden, int inter,
                                        FastllmMoeFp8ExpertTable *&table,
                                        fastllm::DataType layout = fastllm::FP8_E4M3) {
    // The pointer table survives in-place packing. Raw kernels must still
    // reject Marlin bytes when the table is already in the registry.
    if (!weights || weightsBatch < 4 || (weightsBatch & 1) || !weights[2] || weights[2]->dataType != layout) {
        return false;
    }
    int experts = weightsBatch / 2 - 1;
    if (experts <= 0) {
        return false;
    }

    int deviceId = FastllmCudaGetDevice();
    auto key = std::make_pair(deviceId, (const void*)weights[2]);
    std::lock_guard<std::mutex> guard(fastllmMoeFp8ExpertTablesMutex);
    FastllmMoeFp8ExpertTable &cached = fastllmMoeFp8ExpertTables[key];
    if (cached.inited) {
        if (cached.experts != experts || cached.hidden != hidden || cached.inter != inter) {
            return false;
        }
        table = &cached;
        return true;
    }

#ifndef USE_ROCM
    // The host arrays used to initialize the table do not live as long as a captured graph.
    if (FastllmCudaGraphIsCapturingFast()) return false;
#endif
    // Scaling finite E4M3 by 2^e is exact in FP16 for -15 <= e <= 7.
    // These endpoints cover both the smallest subnormal and the largest finite value.
    // Check host scales once at registration, never on graph replay.
    bool exactHalf = false;
    bool blockMarlinScales = false;
    uintptr_t addresses = 0;
#ifndef USE_ROCM
    const int arch = FastllmCudaRuntimeArch();
    exactHalf = arch == 60 || arch == 70;
    blockMarlinScales = arch == 75;
#endif
    // Only select W8A16 when scaling even the largest finite E4M3 value
    // cannot overflow FP16, and the smallest nonzero value can survive.
    auto fitsMarlin = [](const fastllm::Data &w) {
        return w.blockM == 128 && w.blockK == 128 &&
               w.scales.size() == size_t((w.dims[0] + 127) / 128) * ((w.dims[1] + 127) / 128) &&
               std::all_of(w.scales.begin(), w.scales.end(), [](float s) {
                   return s == 0.0f || (std::abs(s) >= 0x1p-15f && std::abs(s) <= 128.0f);
               });
    };
    auto fitsHalf = [](const fastllm::Data &w) {
        const size_t count = size_t((w.dims[0] - 1) / w.blockK + 1) * ((w.dims[1] - 1) / w.blockM + 1);
        return w.scales.size() == count && std::all_of(w.scales.begin(), w.scales.end(), [](float s) {
            uint32_t bits;
            std::memcpy(&bits, &s, sizeof(bits));
            return bits >= (112u << 23) && bits <= (134u << 23) && !(bits & 0x7fffffu);
        });
    };
    fastllm::Data emptyBias;
    std::vector<uint8_t*> hGateWeights(experts), hDownWeights(experts);
    std::vector<float*> hGateScales(experts), hDownScales(experts);
    int gateBlockM = -1, gateBlockK = -1, downBlockM = -1, downBlockK = -1;

    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        fastllm::Data *gateup = weights[idx];
        fastllm::Data *down = weights[idx + 1];
        if (gateup == nullptr || down == nullptr || gateup->IsRepacked || down->IsRepacked ||
            gateup->dataType != fastllm::DataType::FP8_E4M3 || down->dataType != fastllm::DataType::FP8_E4M3 ||
            gateup->dims.size() != 2 || down->dims.size() != 2 ||
            gateup->dims[1] != hidden || gateup->dims[0] != inter * 2 ||
            down->dims[1] != inter || down->dims[0] != hidden ||
            gateup->blockM <= 0 || gateup->blockK <= 0 ||
            down->blockM <= 0 || down->blockK <= 0 ||
            gateup->cudaData == nullptr || down->cudaData == nullptr) {
            return false;
        }
        if (gateBlockM < 0) {
            gateBlockM = gateup->blockM;
            gateBlockK = gateup->blockK;
            downBlockM = down->blockM;
            downBlockK = down->blockK;
        } else if (gateBlockM != gateup->blockM || gateBlockK != gateup->blockK ||
                   downBlockM != down->blockM || downBlockK != down->blockK) {
            return false;
        }

        exactHalf = exactHalf && fitsHalf(*gateup) && fitsHalf(*down);
        blockMarlinScales = blockMarlinScales && fitsMarlin(*gateup) && fitsMarlin(*down);
        FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*gateup, emptyBias, gateup->dims[0]);
        FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*down, emptyBias, hidden);
        if (gateup->extraCudaData.size() == 0 || down->extraCudaData.size() == 0) {
            return false;
        }
        hGateWeights[e] = (uint8_t*)gateup->cudaData;
        hDownWeights[e] = (uint8_t*)down->cudaData;
        hGateScales[e] = (float*)gateup->extraCudaData[0];
        hDownScales[e] = (float*)down->extraCudaData[0];
        addresses |= uintptr_t(hGateWeights[e]) | uintptr_t(hDownWeights[e]) |
                     uintptr_t(hGateScales[e]) | uintptr_t(hDownScales[e]);
    }

    size_t ptrBytes = (size_t)experts * sizeof(void*);
    cached.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    cached.gateScales = (float**)FastllmCudaMalloc(ptrBytes);
    cached.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    cached.downScales = (float**)FastllmCudaMalloc(ptrBytes);

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(cached.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching MoE gate pointer table!", state);
    state = cudaMemcpyAsync(cached.gateScales, hGateScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching MoE gate scale table!", state);
    state = cudaMemcpyAsync(cached.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching MoE down pointer table!", state);
    state = cudaMemcpyAsync(cached.downScales, hDownScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching MoE down scale table!", state);
    // Publish a complete table to consumers on other streams before the host arrays go out of scope.
    checkCudaErrors("Error: CUDA error when initializing MoE expert tables!", cudaStreamSynchronize(0));

    cached.aligned16 = (addresses & 15) == 0;
    cached.exactHalfScales = exactHalf;
    cached.blockMarlinScales = blockMarlinScales;
    cached.inited = true;
    cached.experts = experts;
    cached.hidden = hidden;
    cached.inter = inter;
    cached.gateBlockM = gateBlockM;
    cached.gateBlockK = gateBlockK;
    cached.downBlockM = downBlockM;
    cached.downBlockK = downBlockK;
    table = &cached;
    return true;
}

struct FastllmMoeFp8Block128ExpertTable {
    bool inited = false;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    int gatePerRow = 0;
    int downPerRow = 0;
    uint8_t **gateWeights = nullptr;
    uint8_t **downWeights = nullptr;
};

static std::map<std::pair<int, const void*>, FastllmMoeFp8Block128ExpertTable> fastllmMoeFp8Block128ExpertTables;
static std::mutex fastllmMoeFp8Block128ExpertTablesMutex;

static bool FastllmGetMoeFp8Block128ExpertTable(fastllm::Data **weights, int weightsBatch, int hidden, int inter,
                                                FastllmMoeFp8Block128ExpertTable *&table) {
    if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1) ||
        hidden <= 0 || inter <= 0) {
        return false;
    }
    int experts = weightsBatch / 2 - 1;
    if (experts <= 0) {
        return false;
    }

    int deviceId = FastllmCudaGetDevice();
    auto key = std::make_pair(deviceId, (const void*)weights[2]);
    std::lock_guard<std::mutex> guard(fastllmMoeFp8Block128ExpertTablesMutex);
    FastllmMoeFp8Block128ExpertTable &cached = fastllmMoeFp8Block128ExpertTables[key];
    if (cached.inited) {
        if (cached.experts != experts || cached.hidden != hidden || cached.inter != inter) {
            return false;
        }
        table = &cached;
        return true;
    }

    std::vector<uint8_t*> hGateWeights(experts), hDownWeights(experts);
    int gatePerRow = hidden + ((hidden - 1) / 128 + 1) * (int)sizeof(float);
    int downPerRow = inter + ((inter - 1) / 128 + 1) * (int)sizeof(float);
    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        fastllm::Data *gateup = weights[idx];
        fastllm::Data *down = weights[idx + 1];
        if (gateup == nullptr || down == nullptr ||
            gateup->dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
            down->dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
            gateup->dims.size() != 2 || down->dims.size() != 2 ||
            gateup->dims[1] != hidden || gateup->dims[0] != inter * 2 ||
            down->dims[1] != inter || down->dims[0] != hidden ||
            gateup->cudaData == nullptr || down->cudaData == nullptr) {
            return false;
        }
        hGateWeights[e] = (uint8_t*)gateup->cudaData;
        hDownWeights[e] = (uint8_t*)down->cudaData;
    }

    size_t ptrBytes = (size_t)experts * sizeof(void*);
    cached.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    cached.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);

    cudaError_t state = cudaMemcpyAsync(cached.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching block128 MoE gate pointer table!", state);
    state = cudaMemcpyAsync(cached.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when caching block128 MoE down pointer table!", state);

    cached.inited = true;
    cached.experts = experts;
    cached.hidden = hidden;
    cached.inter = inter;
    cached.gatePerRow = gatePerRow;
    cached.downPerRow = downPerRow;
    table = &cached;
    return true;
}

static inline bool FastllmMoeNVFP4IsWeightType(fastllm::DataType type) {
    return type == fastllm::DataType::NVFP4 ||
           type == fastllm::DataType::NVFP4_BLOCK_16 ||
           type == fastllm::DataType::NVFP4_BLOCK_16_E8M0 ||
           type == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED;
}

struct FastllmMoeNVFP4Batch1Scratch {
    int capacity = 0;
    uint8_t **gateWeights = nullptr;
    uint8_t **downWeights = nullptr;
    float *scores = nullptr;
};

static std::map<int, FastllmMoeNVFP4Batch1Scratch> fastllmMoeNVFP4Batch1Scratch;
static std::mutex fastllmMoeNVFP4Batch1ScratchMutex;

static FastllmMoeNVFP4Batch1Scratch &FastllmGetMoeNVFP4Batch1Scratch(int topk) {
    int deviceId = FastllmCudaGetDevice();
    std::lock_guard<std::mutex> guard(fastllmMoeNVFP4Batch1ScratchMutex);
    FastllmMoeNVFP4Batch1Scratch &scratch = fastllmMoeNVFP4Batch1Scratch[deviceId];
    if (scratch.capacity < topk) {
        scratch.capacity = topk;
        size_t ptrBytes = (size_t)topk * sizeof(void*);
        scratch.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
        scratch.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
        scratch.scores = (float*)FastllmCudaMalloc((size_t)topk * sizeof(float));
    }
    return scratch;
}

struct FastllmMoeNVFP4ExpertTable {
    std::unordered_set<const fastllm::Data *> members;
    fastllm::DataType weightType = fastllm::DataType::NVFP4_BLOCK_16;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    int gatePerRow = 0;
    int downPerRow = 0;
    int gateBlockK = 0;
    int gateBlockM = 0;
    int gateScaleCols = 0;
    int downBlockK = 0;
    int downBlockM = 0;
    int downScaleCols = 0;
    uint8_t **gateWeights = nullptr;
    uint8_t **downWeights = nullptr;
    void *gateOperands = nullptr;
    void *downOperands = nullptr;
};

static std::map<std::pair<int, const void*>, FastllmMoeNVFP4ExpertTable> fastllmMoeNVFP4ExpertTables;
static std::mutex fastllmMoeNVFP4ExpertTablesMutex;

static bool FastllmGetMoeNVFP4ExpertTable(fastllm::Data **weights, int weightsBatch, int hidden, int inter,
                                          FastllmMoeNVFP4ExpertTable *&table, bool s884 = false) {
    if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1)) {
        return false;
    }
    const int experts = weightsBatch / 2 - 1;

    fastllm::Data *firstGate = weights[2];
    fastllm::Data *firstDown = weights[3];
    if (firstGate == nullptr || firstDown == nullptr ||
        (s884 ? (firstGate->dataType != fastllm::NVFP4_BLOCK_16_S884 &&
                 firstGate->dataType != fastllm::NVFP4_BLOCK_16_S884_E4M3)
              : !FastllmMoeNVFP4IsWeightType(firstGate->dataType)) ||
        firstGate->dataType != firstDown->dataType ||
        (firstGate->dataType == fastllm::NVFP4_BLOCK_16 && (firstGate->IsRepacked || firstDown->IsRepacked))) {
        return false;
    }
    fastllm::DataType weightType = firstGate->dataType;
    bool compact = weightType == fastllm::DataType::NVFP4;
    int gateBlockK = compact ? firstGate->blockK : 0;
    int gateBlockM = compact ? firstGate->blockM : 0;
    int downBlockK = compact ? firstDown->blockK : 0;
    int downBlockM = compact ? firstDown->blockM : 0;
    if (compact && (gateBlockK <= 0 || gateBlockM <= 0 || downBlockK <= 0 || downBlockM <= 0 ||
                    !firstGate->scales.empty() || !firstDown->scales.empty())) {
        return false;
    }
    int gateScaleCols = compact ? ((hidden - 1) / gateBlockM + 1) : 0;
    int downScaleCols = compact ? ((inter - 1) / downBlockM + 1) : 0;

    int deviceId = FastllmCudaGetDevice();
    auto key = std::make_pair(deviceId, (const void*)weights[2]);
    std::lock_guard<std::mutex> guard(fastllmMoeNVFP4ExpertTablesMutex);
    auto found = fastllmMoeNVFP4ExpertTables.find(key);
    if (found != fastllmMoeNVFP4ExpertTables.end()) {
        auto &cached = found->second;
        if (cached.experts != experts || cached.hidden != hidden || cached.inter != inter ||
            cached.weightType != weightType ||
            cached.gateBlockK != gateBlockK || cached.gateBlockM != gateBlockM ||
            cached.downBlockK != downBlockK || cached.downBlockM != downBlockM) {
            return false;
        }
        table = &cached;
        return true;
    }

    // The first upload uses host vectors; a captured table must already be resident.
    if (FastllmCudaGraphIsCapturing()) return false;
    std::vector<uint8_t *> pointers(2 * experts);
    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        fastllm::Data *gateup = weights[idx];
        fastllm::Data *down = weights[idx + 1];
        if (gateup == nullptr || down == nullptr ||
            gateup->dataType != weightType || down->dataType != weightType ||
            (weightType == fastllm::NVFP4_BLOCK_16 && (gateup->IsRepacked || down->IsRepacked)) ||
            gateup->dims.size() != 2 || down->dims.size() != 2 ||
            gateup->dims[1] != hidden || gateup->dims[0] != inter * 2 ||
            down->dims[1] != inter || down->dims[0] != hidden ||
            gateup->cudaData == nullptr || down->cudaData == nullptr) {
            return false;
        }
        if (compact && (gateup->blockK != gateBlockK || gateup->blockM != gateBlockM ||
                        down->blockK != downBlockK || down->blockM != downBlockM ||
                        !gateup->scales.empty() || !down->scales.empty())) {
            return false;
        }
        pointers[e] = static_cast<uint8_t *>(gateup->cudaData);
        pointers[experts + e] = static_cast<uint8_t *>(down->cudaData);
    }

    // Gate and down pointers share one allocation. Publish it only after the upload
    // completes so another stream can use the table as soon as it finds the entry.
    const size_t bytes = pointers.size() * sizeof(uint8_t *);
    std::unique_ptr<void, decltype(&FastllmCudaFree)> devicePointers(FastllmCudaMalloc(bytes), FastllmCudaFree);
    if (!devicePointers) return false;
    auto status = cudaMemcpyAsync(devicePointers.get(), pointers.data(), bytes, cudaMemcpyHostToDevice, cudaStreamPerThread);
    if (status == cudaSuccess) status = cudaStreamSynchronize(cudaStreamPerThread);
    if (status != cudaSuccess) {
        checkCudaErrors("Error uploading NVFP4 MoE expert pointers", status);
        return false;
    }

    std::unordered_set<const fastllm::Data *> members(weights + 2, weights + weightsBatch);
    auto &cached = fastllmMoeNVFP4ExpertTables[key];
    cached.members = std::move(members);
    cached.gateWeights = static_cast<uint8_t **>(devicePointers.release());
    cached.downWeights = cached.gateWeights + experts;
#ifndef USE_ROCM
    if (s884 && weightType == fastllm::NVFP4_BLOCK_16_S884) {
        const size_t opBytes = fastllm::awq_sm70::ResidentNvfp4WorkspaceBytes(experts);
        void *ops = FastllmCudaMalloc(opBytes * 2);
        if (ops != nullptr) {
            void *gOps = ops;
            void *dOps = static_cast<uint8_t *>(ops) + opBytes;
            if (fastllm::awq_sm70::PrepareResidentNvfp4Operands(cached.gateWeights, experts, hidden, 2 * inter, gOps, cudaStreamPerThread) &&
                fastllm::awq_sm70::PrepareResidentNvfp4Operands(cached.downWeights, experts, inter, hidden, dOps, cudaStreamPerThread) &&
                cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess) {
                cached.gateOperands = gOps;
                cached.downOperands = dOps;
            } else {
                FastllmCudaFree(ops);
            }
        }
    }
#endif
    cached.weightType = weightType;
    cached.experts = experts;
    cached.hidden = hidden;
    cached.inter = inter;
    cached.gatePerRow = s884 ? 0 : (int)FastllmMoeNVFP4Block16BytesPerRow(hidden, weightType);
    cached.downPerRow = s884 ? 0 : (int)FastllmMoeNVFP4Block16BytesPerRow(inter, weightType);
    cached.gateBlockK = gateBlockK;
    cached.gateBlockM = gateBlockM;
    cached.gateScaleCols = gateScaleCols;
    cached.downBlockK = downBlockK;
    cached.downBlockM = downBlockM;
    cached.downScaleCols = downScaleCols;
    table = &cached;
    return true;
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                       fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                       const float *scores, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || indices == nullptr || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }

    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

#ifndef USE_ROCM
    if (pascal_block16::launch(cudaInput, cudaW1, cudaOutput, indices, scores, table->gateWeights,
                               table->downWeights, table->weightType, 1, topk, hidden, inter)) {
        FastllmCudaFinishInput(input, cudaInput);
        return true;
    }
#endif

    auto launchBlock16 = [&](auto format) {
        constexpr auto layout = decltype(format)::value;
        LaunchFastllmGemmTypedNVFP4TopKSwigluIndexed<layout>(cudaInput, indices, table->gateWeights,
            cudaW1, topk, hidden, inter, table->gatePerRow);
        LaunchFastllmGemmTypedNVFP4TopKDownReduceIndexed<layout>(cudaW1, indices, table->downWeights,
            cudaOutput, scores, topk, inter, hidden, table->downPerRow);
    };
    if constexpr (std::is_same_v<T, float>) {
        // Only the canonical FP32-scale layout has a fused FP32 decode path.
        launchBlock16(std::integral_constant<fastllm::DataType, fastllm::NVFP4_BLOCK_16>{});
    } else if (table->weightType == fastllm::NVFP4) {
        LaunchFastllmGemmTypedNVFP4CompactTopKSwigluIndexed(cudaInput, indices, table->gateWeights, cudaW1,
            topk, hidden, inter, table->gateBlockK, table->gateBlockM, table->gateScaleCols);
        LaunchFastllmGemmTypedNVFP4CompactTopKDownReduceIndexed(cudaW1, indices, table->downWeights, cudaOutput,
            scores, topk, inter, hidden, table->downBlockK, table->downBlockM, table->downScaleCols);
    } else {
        DispatchFastllmMoeNVFP4Block16(table->weightType, launchBlock16);
    }

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4Batch1IndexedSharedFP8(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, float sharedScale, int topk, int hidden, int inter) {
    if (topk <= 0 || topk + 1 > 16 || hidden <= 0 || inter <= 0 ||
        indices == nullptr || scores == nullptr || sharedScale == 0.0f ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        weights == nullptr || weightsBatch < 4) {
        return false;
    }

    fastllm::Data *sharedGateup = weights[0];
    fastllm::Data *sharedDown = weights[1];
    if (sharedGateup == nullptr || sharedDown == nullptr ||
        sharedGateup->dataType != fastllm::DataType::FP8_E4M3 ||
        sharedDown->dataType != fastllm::DataType::FP8_E4M3 ||
        sharedGateup->dims.size() != 2 || sharedDown->dims.size() != 2 ||
        sharedGateup->dims[0] != inter * 2 || sharedGateup->dims[1] != hidden ||
        sharedDown->dims[0] != hidden || sharedDown->dims[1] != inter ||
        sharedGateup->blockK <= 0 || sharedGateup->blockM <= 0 ||
        sharedDown->blockK <= 0 || sharedDown->blockM <= 0 ||
        sharedGateup->cudaData == nullptr || sharedDown->cudaData == nullptr) {
        return false;
    }

    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, weightsBatch, hidden, inter, table) ||
        table == nullptr || table->weightType != fastllm::NVFP4) {
        return false;
    }

    fastllm::Data emptyBias;
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*sharedGateup, emptyBias, inter);
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*sharedDown, emptyBias, hidden);
    if (sharedGateup->extraCudaData.empty() || sharedGateup->extraCudaData[0] == nullptr ||
        sharedDown->extraCudaData.empty() || sharedDown->extraCudaData[0] == nullptr) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk + 1, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    LaunchFastllmGemmTypedNVFP4CompactSharedFP8TopKSwigluIndexed(
        cudaInput, indices, table->gateWeights,
        (const uint8_t*)sharedGateup->cudaData,
        (const float*)sharedGateup->extraCudaData[0], cudaW1,
        topk, hidden, inter,
        table->gateBlockK, table->gateBlockM, table->gateScaleCols,
        sharedGateup->blockK, sharedGateup->blockM);
    LaunchFastllmGemmTypedNVFP4CompactSharedFP8TopKDownReduceIndexed(
        cudaW1, indices, table->downWeights,
        (const uint8_t*)sharedDown->cudaData,
        (const float*)sharedDown->extraCudaData[0], cudaOutput,
        scores, sharedScale, topk, inter, hidden,
        table->downBlockK, table->downBlockM, table->downScaleCols,
        sharedDown->blockK, sharedDown->blockM);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOENVFP4Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                               fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                               const float *scores, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1Indexed<half>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOENVFP4Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                   fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1Indexed<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4Batch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount) {
    if (topk <= 0 || topk > 16 || ownerCount <= 0 || globalIndices == nullptr || scores == nullptr ||
        input.dims.empty() || input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }
    int hidden = input.dims.back();
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    output.Allocate(false);
    if (ownerRank < 0) {
        cudaError_t state = cudaMemsetAsync(output.cudaData, 0, output.GetBytes(), cudaStreamPerThread);
        checkCudaErrors("Error: CUDA error when zeroing idle EP output!", state);
        return true;
    }

    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, weightsBatch, hidden,
                                       weights[3] == nullptr ? 0 : weights[3]->dims[1], table) ||
        table == nullptr || table->weightType != fastllm::NVFP4) {
        return false;
    }
    int inter = table->inter;
    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    w1.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    LaunchFastllmGemmTypedNVFP4CompactExpertParallel(
        cudaInput, globalIndices, table->gateWeights, table->downWeights,
        cudaW1, cudaOutput, scores, topk, ownerRank, ownerCount, hidden, inter,
        table->gateBlockK, table->gateBlockM, table->gateScaleCols,
        table->downBlockK, table->downBlockM, table->downScaleCols);
    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOENVFP4Batch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount) {
    return FastllmCudaTypedMergeMOENVFP4Batch1ExpertParallel<half>(
        input, w1, output, weights, weightsBatch, globalIndices, scores,
        topk, ownerRank, ownerCount);
}

bool FastllmCudaBFloat16MergeMOENVFP4Batch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount) {
    return FastllmCudaTypedMergeMOENVFP4Batch1ExpertParallel<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, globalIndices, scores,
        topk, ownerRank, ownerCount);
}

bool FastllmCudaHalfMergeMOENVFP4Batch1IndexedSharedFP8(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, float sharedScale, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1IndexedSharedFP8<half>(
        input, w1, output, weights, weightsBatch, indices, scores,
        sharedScale, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOENVFP4Batch1IndexedSharedFP8(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, float sharedScale, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1IndexedSharedFP8<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores,
        sharedScale, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                           fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                           const float *scores, int batch, int topk, int hidden, int inter) {
    if (batch <= 0 || batch > 64 || topk <= 0 || hidden <= 0 || inter <= 0 || indices == nullptr || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dims.size() == 0 || input.dims[0] != batch) {
        return false;
    }

    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({batch * topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({batch, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

#ifndef USE_ROCM
    if (pascal_block16::launch(cudaInput, cudaW1, cudaOutput, indices, scores, table->gateWeights,
                               table->downWeights, table->weightType, batch, topk, hidden, inter)) {
        FastllmCudaFinishInput(input, cudaInput);
        return true;
    }
#endif

    if (table->weightType == fastllm::NVFP4) {
        LaunchFastllmGemmTypedNVFP4CompactSmallBatchTopKSwigluIndexed(cudaInput, indices, table->gateWeights, cudaW1,
                                                                      batch, topk, hidden, inter,
                                                                      table->gateBlockK, table->gateBlockM, table->gateScaleCols);
        LaunchFastllmGemmTypedNVFP4CompactSmallBatchTopKDownReduceIndexed(cudaW1, indices, table->downWeights, cudaOutput, scores,
                                                                          batch, topk, inter, hidden,
                                                                          table->downBlockK, table->downBlockM, table->downScaleCols);
    } else {
        DispatchFastllmMoeNVFP4Block16(table->weightType, [&](auto format) {
            LaunchFastllmGemmTypedNVFP4SmallBatchTopKSwigluIndexed<decltype(format)::value>(cudaInput, indices, table->gateWeights, cudaW1,
                                                                          batch, topk, hidden, inter, table->gatePerRow);
            LaunchFastllmGemmTypedNVFP4SmallBatchTopKDownReduceIndexed<decltype(format)::value>(cudaW1, indices, table->downWeights, cudaOutput, scores,
                                                                              batch, topk, inter, hidden, table->downPerRow);
        });
    }

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOENVFP4SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                   fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int batch, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4SmallBatchIndexed<half>(
        input, w1, output, weights, weightsBatch, indices, scores, batch, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOENVFP4SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                       fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                       const float *scores, int batch, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4SmallBatchIndexed<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores, batch, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                        fastllm::Data **weights, int weightsBatch,
                                                        const int *routeRows, const float *routeScales,
                                                        const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                        int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    if (batch <= 0 || topk <= 0 || totalTasks <= 0 || maxExpertTasks <= 0 || hidden <= 0 || inter <= 0 ||
        routeRows == nullptr || routeScales == nullptr || routePositions == nullptr ||
        expertStarts == nullptr || expertCounts == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dims.size() == 0 || input.dims[0] != batch) {
        return false;
    }

    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }
    if (table->weightType == fastllm::NVFP4) {
        return false;
    }

    int experts = table->experts;
    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w2.dataDevice = input.dataDevice;
    w2.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({totalTasks, inter});
    w2.dataType = FastllmMoeFp8Traits<T>::dataType;
    w2.Resize({totalTasks, hidden});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({batch, hidden});
    w1.Allocate(false);
    w2.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaW2 = (T*)FastllmCudaPrepareOutput(w2);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    int *cudaRouteRows = (int*)FastllmCudaMalloc((size_t)totalTasks * sizeof(int));
    float *cudaRouteScales = (float*)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));
    int *cudaRoutePositions = (int*)FastllmCudaMalloc((size_t)batch * topk * sizeof(int));
    int *cudaExpertStarts = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(cudaRouteRows, routeRows, (size_t)totalTasks * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying NVFP4 grouped MoE route rows!", state);
    state = cudaMemcpyAsync(cudaRouteScales, routeScales, (size_t)totalTasks * sizeof(float), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying NVFP4 grouped MoE route scales!", state);
    state = cudaMemcpyAsync(cudaRoutePositions, routePositions, (size_t)batch * topk * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying NVFP4 grouped MoE route positions!", state);
    state = cudaMemcpyAsync(cudaExpertStarts, expertStarts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying NVFP4 grouped MoE expert starts!", state);
    state = cudaMemcpyAsync(cudaExpertCounts, expertCounts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying NVFP4 grouped MoE expert counts!", state);

    DispatchFastllmMoeNVFP4Block16(table->weightType, [&](auto format) {
        if (maxExpertTasks <= 8) {
            LaunchFastllmGemmTypedNVFP4GroupedTopKSwigluIndexed<decltype(format)::value, T, 8>(
                cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
                table->gateWeights, cudaW1, experts, maxExpertTasks, hidden, inter, table->gatePerRow);
            LaunchFastllmGemmTypedNVFP4GroupedTopKDownScatterIndexed<decltype(format)::value, T, 8>(
                cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts, cudaExpertCounts,
                table->downWeights, cudaW2, experts, maxExpertTasks, inter, hidden, table->downPerRow);
        } else {
            LaunchFastllmGemmTypedNVFP4GroupedTopKSwigluIndexed<decltype(format)::value, T, 16>(
                cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
                table->gateWeights, cudaW1, experts, maxExpertTasks, hidden, inter, table->gatePerRow);
            LaunchFastllmGemmTypedNVFP4GroupedTopKDownScatterIndexed<decltype(format)::value, T, 16>(
                cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts, cudaExpertCounts,
                table->downWeights, cudaW2, experts, maxExpertTasks, inter, hidden, table->downPerRow);
        }
    });
    LaunchFastllmGroupedMoeReduceOutputTyped(cudaW2, cudaRoutePositions, cudaOutput, batch, topk, hidden);

    FastllmCudaFree(cudaRouteRows);
    FastllmCudaFree(cudaRouteScales);
    FastllmCudaFree(cudaRoutePositions);
    FastllmCudaFree(cudaExpertStarts);
    FastllmCudaFree(cudaExpertCounts);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOENVFP4GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                fastllm::Data **weights, int weightsBatch,
                                                const int *routeRows, const float *routeScales,
                                                const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4GroupedIndexed<half>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOENVFP4GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                    fastllm::Data **weights, int weightsBatch,
                                                    const int *routeRows, const float *routeScales,
                                                    const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4GroupedIndexed<__nv_bfloat16>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOEFP8E4M3Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                         fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int topk, int hidden, int inter,
                                                         bool allowWarpSpecialization) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || indices == nullptr || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }

    FastllmMoeFp8ExpertTable *table = nullptr;
    if (!FastllmGetMoeFp8ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    LaunchFastllmGemmTypedFP8E4M3TopKSwigluIndexed(cudaInput, indices, table->gateWeights, table->gateScales, cudaW1,
                                                   topk, hidden, inter, table->gateBlockM, table->gateBlockK,
                                                   allowWarpSpecialization);
    LaunchFastllmGemmTypedFP8E4M3TopKDownReduceIndexed(cudaW1, indices, table->downWeights, table->downScales, cudaOutput, scores,
                                                       topk, inter, hidden, table->downBlockM, table->downBlockK,
                                                       allowWarpSpecialization);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

#ifndef USE_ROCM
// One warp per output channel, with all selected routes in the same grid.
// Keep the two halves of the original 64-thread reduction independent until
// their first addition. Missing routes are never consumed by the mailbox join.
template <bool Gate>
__global__ static void Fp8IndexedProjection(const float *inputs, float *outputs, const int32_t *slots,
        uint8_t *const *weights, float *const *scales, int topk, int columns, int channels, float limit) {
    const int route = blockIdx.y, slot = slots[route];
    const int channel = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (slot < 0 || channel >= channels) return;
    const float *x = inputs + size_t(Gate ? route / topk : route) * columns;
    const uint8_t *w = weights[slot] + size_t(channel) * columns;
    const int blocks = columns / 128;
    const float *scale = scales[slot] + size_t(channel / 128) * blocks;
    float a[2] = {}, b[2] = {};
    for (int first = lane * 4; first < columns; first += 256) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = first + h * 128;
            FastllmMoeFp8Accumulate4(x, c, *reinterpret_cast<const uint32_t *>(w + c), scale[c / 128], a[h]);
            if constexpr (Gate) {
                const auto *up = w + size_t(channels) * columns;
                FastllmMoeFp8Accumulate4(x, c, *reinterpret_cast<const uint32_t *>(up + c),
                    scale[(channels / 128) * blocks + c / 128], b[h]);
            }
        }
    }
    float v = a[0] + a[1], u = b[0] + b[1];
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
        if constexpr (Gate) u += __shfl_down_sync(0xffffffff, u, offset);
    }
    if (lane == 0) {
        v *= FastllmMoeFp8Traits<float>::magicScale();
        if constexpr (Gate) {
            u *= FastllmMoeFp8Traits<float>::magicScale();
            if (limit > 0) {
                v = fminf(v, limit);
                u = fmaxf(-limit, fminf(u, limit));
            }
            v = (v / (1.0f + expf(-v))) * u;
        }
        outputs[size_t(route) * channels + channel] = v;
    }
}

bool FastllmCudaMoeFP8IndexedProjections(const float *input, float *gate, float *partial,
        const FastllmCudaMoeFP8CacheView &view, const int32_t *slots, int rows, int topk,
        int hidden, int inter, float limit) {
    // Keep complete tokens together when the route grid exceeds CUDA's grid.y limit.
    if (topk <= 0 || topk > 65535 || rows <= 0) return false;
    const int tile = 65535 / topk;
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, tile);
        const int routes = count * topk;
        const size_t base = size_t(first) * topk;
        Fp8IndexedProjection<true><<<dim3(inter / 4, routes), 128, 0, cudaStreamPerThread>>>(
            input + size_t(first) * hidden, gate + base * inter, slots + base,
            view.gateWeights, view.gateScales, topk, hidden, inter, limit);
        Fp8IndexedProjection<false><<<dim3(hidden / 4, routes), 128, 0, cudaStreamPerThread>>>(
            gate + base * inter, partial + base * hidden, slots + base,
            view.downWeights, view.downScales, topk, inter, hidden, limit);
        first += count;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <typename T, bool SeparateExperts = false, bool Clip = false>
static bool LaunchMoeFP8Cache(const fastllm::Data &inputData, fastllm::Data &gateData,
                              fastllm::Data &outputData, const FastllmCudaMoeFP8CacheView &view,
                              const int32_t *slots, const float *scores, int topk, float *perExpert,
                              const FastllmCudaMoeStageEvents &events, float limit = 0.f) {
    T *input = static_cast<T *>(inputData.cudaData);
    T *gate = static_cast<T *>(gateData.cudaData);
    T *output = static_cast<T *>(outputData.cudaData);
    const int hidden = inputData.dims[1], inter = gateData.dims[1];
    // Reuse the resident FP8 warp reduction for a split batch. The route
    // dimension is independent of top-k, including an all-CPU layer.
#ifndef USE_ROCM
    if constexpr (SeparateExperts && !Clip && std::is_same_v<T, float>) {
        if (view.weightType == fastllm::FP8_E4M3 && hidden == 2048 && (inter == 256 || inter == 512) &&
            view.gateBlockM == 128 && view.gateBlockK == 128 &&
            view.downBlockM == 128 && view.downBlockK == 128) {
            auto launch = [&](auto width) {
                constexpr int N = decltype(width)::value;
                FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<float, N, false, true>
                    <<<dim3(N / 8, topk), 256, 0, cudaStreamPerThread>>>(
                        input, slots, view.gateWeights, view.gateScales, gate);
                if (!FastllmMoeWaitDown(events)) return false;
                FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<float, N, false, true>
                    <<<dim3(hidden / 8, topk), 256, 0, cudaStreamPerThread>>>(
                        gate, slots, view.downWeights, view.downScales, perExpert, scores);
                return cudaGetLastError() == cudaSuccess;
            };
            return inter == 256 ? launch(std::integral_constant<int, 256>{}) :
                                  launch(std::integral_constant<int, 512>{});
        }
    }
#endif
    const dim3 grid(inter, topk);
    const dim3 downGrid(hidden, SeparateExperts ? topk : 1);
    if (view.weightType == fastllm::DataType::FP8_E4M3_BLOCK_128) {
        const int gatePitch = hidden + ((hidden - 1) / 128 + 1) * sizeof(float);
        const int downPitch = inter + ((inter - 1) / 128 + 1) * sizeof(float);
        FastllmGemvTypedFP8E4M3Block128TopKSwigluIndexedKernel<T, 64, Clip>
            <<<grid, 64, 0, cudaStreamPerThread>>>(input, slots, view.gateWeights, gate, topk, hidden, inter,
                                                   gatePitch, limit);
        if (!FastllmMoeWaitDown(events)) return false;
        FastllmGemvTypedFP8E4M3Block128TopKDownReduceIndexedKernel<T, 64, SeparateExperts>
            <<<downGrid, 64, 0, cudaStreamPerThread>>>(
                gate, slots, view.downWeights, output, scores, topk, inter, hidden, downPitch, perExpert);
    } else if constexpr (std::is_same_v<T, half> && !SeparateExperts) {
        FastllmGemvHalfFP8E4M3TopKSwigluIndexedKernel<64>
            <<<grid, 64, 0, cudaStreamPerThread>>>(
                input, slots, view.gateWeights, view.gateScales, gate,
                topk, hidden, inter, view.gateBlockM, view.gateBlockK);
        if (!FastllmMoeWaitDown(events)) return false;
        FastllmGemvHalfFP8E4M3TopKDownReduceIndexedKernel<64>
            <<<downGrid, 64, 0, cudaStreamPerThread>>>(
                gate, slots, view.downWeights, view.downScales, output, scores,
                topk, inter, hidden, view.downBlockM, view.downBlockK);
    } else {
        FastllmGemvTypedFP8E4M3TopKSwigluIndexedKernel<T, 64, Clip><<<grid, 64, 0, cudaStreamPerThread>>>(
            input, slots, view.gateWeights, view.gateScales, gate, topk, hidden, inter, view.gateBlockM,
            view.gateBlockK, limit);
        if (!FastllmMoeWaitDown(events)) return false;
        FastllmGemvTypedFP8E4M3TopKDownReduceIndexedKernel<T, 64, SeparateExperts>
            <<<downGrid, 64, 0, cudaStreamPerThread>>>(
                gate, slots, view.downWeights, view.downScales, output, scores,
                topk, inter, hidden, view.downBlockM, view.downBlockK, perExpert);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMoeFP8CacheComputeLimited(const fastllm::Data &input, fastllm::Data &gateOutput,
                                          fastllm::Data &output, const FastllmCudaMoeFP8CacheView &view,
                                          const int32_t *slots, const float *scores, int topk,
                                          float *perExpert, const FastllmCudaMoeStageEvents &events,
                                          float limit) {
    if ((view.weightType != fastllm::DataType::FP8_E4M3 &&
         view.weightType != fastllm::DataType::FP8_E4M3_BLOCK_128) ||
        !view.gateWeights || !view.downWeights || !slots || !scores || topk <= 0 ||
        !input.cudaData || !gateOutput.cudaData || !output.cudaData ||
        input.dims.size() != 2 || gateOutput.dims.size() != 2 ||
        input.dims[0] != 1 || gateOutput.dims[0] != topk ||
        input.dims[1] <= 0 || gateOutput.dims[1] <= 0 ||
        output.dims != input.dims || input.dataType != gateOutput.dataType ||
        input.dataType != output.dataType) return false;
    if (view.weightType == fastllm::DataType::FP8_E4M3 &&
        (!view.gateScales || !view.downScales || view.gateBlockM <= 0 ||
         view.gateBlockK <= 0 || view.downBlockM <= 0 || view.downBlockK <= 0)) return false;
    // HY4 accumulates routed experts in FP32. Other profiles retain their
    // unclipped gate kernels, including the original half and BF16 variants.
    if (limit > 0.f) {
        if (input.dataType != fastllm::FLOAT32)
            return false;
        if (perExpert)
            return LaunchMoeFP8Cache<float, true, true>(input, gateOutput, output, view, slots, scores, topk,
                                                        perExpert, events, limit);
        return LaunchMoeFP8Cache<float, false, true>(input, gateOutput, output, view, slots, scores, topk,
                                                     nullptr, events, limit);
    }
    if (perExpert) {
        return input.dataType == fastllm::DataType::FLOAT32 &&
            LaunchMoeFP8Cache<float, true>(input, gateOutput, output, view, slots, scores, topk, perExpert, events);
    }
    switch (input.dataType) {
        case fastllm::DataType::FLOAT32:
            return LaunchMoeFP8Cache<float>(input, gateOutput, output, view, slots, scores, topk, nullptr, events);
        case fastllm::DataType::FLOAT16:
            return LaunchMoeFP8Cache<half>(input, gateOutput, output, view, slots, scores, topk, nullptr, events);
        case fastllm::DataType::BFLOAT16:
            return LaunchMoeFP8Cache<__nv_bfloat16>(input, gateOutput, output, view, slots, scores, topk, nullptr, events);
        default:
            return false;
    }
}
bool FastllmCudaMoeFP8CacheComputeStaged(const fastllm::Data &input, fastllm::Data &gateOutput,
                                         fastllm::Data &output, const FastllmCudaMoeFP8CacheView &view,
                                         const int32_t *slots, const float *scores, int topk,
                                         float *perExpert, const FastllmCudaMoeStageEvents &events) {
    return FastllmCudaMoeFP8CacheComputeLimited(input, gateOutput, output, view, slots, scores, topk,
                                                perExpert, events, 0.f);
}
// One warp produces one output channel. Keep two independent accumulators
// for the two halves of the old 64-thread reduction, including its FP32 order.
// Interleave adjacent sorted routes to reuse the same expert's cache lines.
template <bool Gate>
static __global__ void Fp8CacheRouteGEMV(const float *input, float *output,
        uint8_t **weights, float **scales, const int32_t *slots, const int32_t *routes,
        int count, const int32_t *active, int topk, int width, int channels) {
    const int route = blockIdx.y * 4 + (blockIdx.x & 3);
    if (route >= count || (active && route >= *active)) return;
    const int row = (blockIdx.x >> 2) * 8 + (threadIdx.x >> 5);
    const int slot = slots[route], dst = routes[route];
    const float *x = input + size_t(Gate ? dst / topk : route) * width;
    const uint8_t *w = weights[slot] + size_t(row) * width;
    const float *s = scales[slot] + (row / 128) * (width / 128);
    const int lane = threadIdx.x & 31;
    float a[2] = {}, b[2] = {};
    for (int base = 0; base < width; base += 256) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = base + j * 128 + lane * 4;
            FastllmMoeFp8Accumulate4(x, col, *reinterpret_cast<const uint32_t *>(w + col),
                                     s[col / 128], a[j]);
            if constexpr (Gate) {
                FastllmMoeFp8Accumulate4(x, col, *reinterpret_cast<const uint32_t *>(w + size_t(channels) * width + col),
                                         s[(channels / 128) * (width / 128) + col / 128], b[j]);
            }
        }
    }
    float v = a[0] + a[1], up = b[0] + b[1];
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, delta);
        if constexpr (Gate) up += __shfl_down_sync(0xffffffffu, up, delta);
    }
    if (lane == 0) {
        v *= FastllmMoeFp8Traits<float>::magicScale();
        if constexpr (Gate) {
            up *= FastllmMoeFp8Traits<float>::magicScale();
            output[size_t(route) * channels + row] = (v / (1.f + expf(-v))) * up;
        } else {
            output[size_t(dst) * channels + row] = v;
        }
    }
}

bool FastllmCudaMoeFP8CacheRoutes(
        const fastllm::Data &input, fastllm::Data &gate, const FastllmCudaMoeFP8CacheView &view,
        const int32_t *slots, const int32_t *routes, int count, const int32_t *active,
        int topk, float *perExpert) {
    const int hidden = input.dims[1], inter = gate.dims[1];
    const int groups = (count + 3) / 4;
    auto *mid = static_cast<float *>(gate.cudaData);
    Fp8CacheRouteGEMV<true><<<dim3(inter / 8 * 4, groups), 256, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(input.cudaData), mid, view.gateWeights, view.gateScales,
        slots, routes, count, active, topk, hidden, inter);
    Fp8CacheRouteGEMV<false><<<dim3(hidden / 8 * 4, groups), 256, 0, cudaStreamPerThread>>>(
        mid, perExpert, view.downWeights, view.downScales, slots, routes, count, active, topk, inter, hidden);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMoeFP8CacheCompute(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const FastllmCudaMoeFP8CacheView &view,
        const int32_t *slots, const float *scores, int topk, float *perExpert) {
    return FastllmCudaMoeFP8CacheComputeStaged(input, gateOutput, output, view,
        slots, scores, topk, perExpert, {});
}
#endif

bool FastllmCudaHalfMergeMOEFP8E4M3Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                 fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                 const float *scores, int topk, int hidden, int inter,
                                                 bool allowWarpSpecialization) {
    return FastllmCudaTypedMergeMOEFP8E4M3Batch1Indexed<half>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter,
        allowWarpSpecialization);
}

bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                     fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int topk, int hidden, int inter,
                                                     bool allowWarpSpecialization) {
    return FastllmCudaTypedMergeMOEFP8E4M3Batch1Indexed<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter,
        allowWarpSpecialization);
}

template <typename T>
static bool FastllmCudaTypedMergeMOEFP8E4M3Block128Batch1Indexed(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || indices == nullptr || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }

    FastllmMoeFp8Block128ExpertTable *table = nullptr;
    if (!FastllmGetMoeFp8Block128ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    LaunchFastllmGemmTypedFP8E4M3Block128TopKSwigluIndexed(
        cudaInput, indices, table->gateWeights, cudaW1, topk, hidden, inter, table->gatePerRow);
    LaunchFastllmGemmTypedFP8E4M3Block128TopKDownReduceIndexed(
        cudaW1, indices, table->downWeights, cudaOutput, scores, topk, inter, hidden, table->downPerRow);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOEFP8E4M3Block128Batch1Indexed(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3Block128Batch1Indexed<half>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEFP8E4M3Block128Batch1Indexed(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3Block128Batch1Indexed<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedFusedMOEFP8E4M3(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up, fastllm::Data &down,
        const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
        bool allowWarpSpecialization) {
    if (batch <= 0 || topk <= 0 || hidden <= 0 || inter <= 0 || experts <= 0 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        index.dataDevice != fastllm::DataDevice::CUDA || index.dataType != fastllm::DataType::INT32 ||
        score.dataDevice != fastllm::DataDevice::CUDA || score.dataType != fastllm::DataType::FLOAT32 ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        up.dataDevice != fastllm::DataDevice::CUDA ||
        down.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataType != fastllm::DataType::FP8_E4M3 ||
        up.dataType != fastllm::DataType::FP8_E4M3 ||
        down.dataType != fastllm::DataType::FP8_E4M3 ||
        gate.cudaData == nullptr || up.cudaData == nullptr || down.cudaData == nullptr ||
        index.cudaData == nullptr || score.cudaData == nullptr ||
        gate.extraCudaData.empty() || up.extraCudaData.empty() || down.extraCudaData.empty()) {
        return false;
    }
    if (gate.dims.size() != 3 || up.dims.size() != 3 || down.dims.size() != 3 ||
        gate.dims[0] != experts || gate.dims[1] != inter || gate.dims[2] != hidden ||
        up.dims[0] != experts || up.dims[1] != inter || up.dims[2] != hidden ||
        down.dims[0] != experts || down.dims[1] != hidden || down.dims[2] != inter ||
        gate.blockM <= 0 || gate.blockK <= 0 ||
        up.blockM != gate.blockM || up.blockK != gate.blockK ||
        down.blockM <= 0 || down.blockK <= 0) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({batch * topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize(input.dims);
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    const int32_t *cudaIndex = (const int32_t*)index.cudaData;
    const float *cudaScore = (const float*)score.cudaData;
    uint8_t *cudaGate = (uint8_t*)gate.cudaData;
    uint8_t *cudaUp = (uint8_t*)up.cudaData;
    uint8_t *cudaDown = (uint8_t*)down.cudaData;
    float *cudaGateScales = (float*)gate.extraCudaData[0];
    float *cudaUpScales = (float*)up.extraCudaData[0];
    float *cudaDownScales = (float*)down.extraCudaData[0];

    LaunchFastllmGemmTypedFP8E4M3FusedTopKSwiglu(
        cudaInput, cudaIndex, cudaGate, cudaUp, cudaGateScales, cudaUpScales, cudaW1,
        batch, topk, hidden, inter, experts, gate.blockM, gate.blockK, swigluLimit,
        allowWarpSpecialization);
    LaunchFastllmGemmTypedFP8E4M3FusedTopKDownReduce(
        cudaW1, cudaIndex, cudaDown, cudaDownScales, cudaOutput, cudaScore,
        batch, topk, inter, hidden, experts, down.blockM, down.blockK,
        allowWarpSpecialization);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfFusedMOEFP8E4M3(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
        fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
        bool allowWarpSpecialization) {
    return FastllmCudaTypedFusedMOEFP8E4M3<half>(
        input, gate, up, down, index, score, w1, output,
        batch, topk, hidden, inter, experts, swigluLimit, allowWarpSpecialization);
}

bool FastllmCudaBFloat16FusedMOEFP8E4M3(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
        fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
        bool allowWarpSpecialization) {
    return FastllmCudaTypedFusedMOEFP8E4M3<__nv_bfloat16>(
        input, gate, up, down, index, score, w1, output,
        batch, topk, hidden, inter, experts, swigluLimit, allowWarpSpecialization);
}

template <typename T>
static bool FastllmCudaTypedFusedMOEFP8E4M3Block128(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up, fastllm::Data &down,
        const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit) {
    if (batch <= 0 || topk <= 0 || hidden <= 0 || inter <= 0 || experts <= 0 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        index.dataDevice != fastllm::DataDevice::CUDA || index.dataType != fastllm::DataType::INT32 ||
        score.dataDevice != fastllm::DataDevice::CUDA || score.dataType != fastllm::DataType::FLOAT32 ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        up.dataDevice != fastllm::DataDevice::CUDA ||
        down.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        up.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        down.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        gate.cudaData == nullptr || up.cudaData == nullptr || down.cudaData == nullptr ||
        index.cudaData == nullptr || score.cudaData == nullptr) {
        return false;
    }
    if (gate.dims.size() != 3 || up.dims.size() != 3 || down.dims.size() != 3 ||
        gate.dims[0] != experts || gate.dims[1] != inter || gate.dims[2] != hidden ||
        up.dims[0] != experts || up.dims[1] != inter || up.dims[2] != hidden ||
        down.dims[0] != experts || down.dims[1] != hidden || down.dims[2] != inter) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({batch * topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize(input.dims);
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    const int32_t *cudaIndex = (const int32_t*)index.cudaData;
    const float *cudaScore = (const float*)score.cudaData;
    const uint8_t *cudaGate = (const uint8_t*)gate.cudaData;
    const uint8_t *cudaUp = (const uint8_t*)up.cudaData;
    const uint8_t *cudaDown = (const uint8_t*)down.cudaData;

    int gatePerRow = hidden + ((hidden - 1) / 128 + 1) * (int)sizeof(float);
    int downPerRow = inter + ((inter - 1) / 128 + 1) * (int)sizeof(float);
    LaunchFastllmGemmTypedFP8E4M3Block128FusedTopKSwiglu(
        cudaInput, cudaIndex, cudaGate, cudaUp, cudaW1, batch, topk, hidden, inter, experts, gatePerRow, swigluLimit);
    LaunchFastllmGemmTypedFP8E4M3Block128FusedTopKDownReduce(
        cudaW1, cudaIndex, cudaDown, cudaOutput, cudaScore, batch, topk, inter, hidden, experts, downPerRow);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfFusedMOEFP8E4M3Block128(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
        fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit) {
    return FastllmCudaTypedFusedMOEFP8E4M3Block128<half>(
        input, gate, up, down, index, score, w1, output, batch, topk, hidden, inter, experts, swigluLimit);
}

bool FastllmCudaBFloat16FusedMOEFP8E4M3Block128(
        const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
        fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &w1, fastllm::Data &output,
        int batch, int topk, int hidden, int inter, int experts, float swigluLimit) {
    return FastllmCudaTypedFusedMOEFP8E4M3Block128<__nv_bfloat16>(
        input, gate, up, down, index, score, w1, output, batch, topk, hidden, inter, experts, swigluLimit);
}

template <typename T>
static bool FastllmCudaTypedMergeMOEFP8E4M3SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                             fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                             const float *scores, int batch, int topk, int hidden, int inter) {
    if (batch <= 0 || batch > 64 || topk <= 0 || hidden <= 0 || inter <= 0 || indices == nullptr || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dims.size() == 0 || input.dims[0] != batch) {
        return false;
    }

    FastllmMoeFp8ExpertTable *table = nullptr;
    if (!FastllmGetMoeFp8ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({batch * topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({batch, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    LaunchFastllmGemmTypedFP8E4M3SmallBatchTopKSwigluIndexed(cudaInput, indices, table->gateWeights, table->gateScales, cudaW1,
                                                             batch, topk, hidden, inter, table->gateBlockM, table->gateBlockK);
    LaunchFastllmGemmTypedFP8E4M3SmallBatchTopKDownReduceIndexed(cudaW1, indices, table->downWeights, table->downScales, cudaOutput, scores,
                                                                 batch, topk, inter, hidden, table->downBlockM, table->downBlockK);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOEFP8E4M3SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                     fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int batch, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3SmallBatchIndexed<half>(
        input, w1, output, weights, weightsBatch, indices, scores, batch, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEFP8E4M3SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                         fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int batch, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3SmallBatchIndexed<__nv_bfloat16>(
        input, w1, output, weights, weightsBatch, indices, scores, batch, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOEFP8E4M3GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                          fastllm::Data **weights, int weightsBatch,
                                                          const int *routeRows, const float *routeScales,
                                                          const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                          int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    if (batch <= 0 || topk <= 0 || totalTasks <= 0 || maxExpertTasks <= 0 || hidden <= 0 || inter <= 0 ||
        routeRows == nullptr || routeScales == nullptr || routePositions == nullptr ||
        expertStarts == nullptr || expertCounts == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dims.size() == 0 || input.dims[0] != batch) {
        return false;
    }

    FastllmMoeFp8ExpertTable *table = nullptr;
    if (!FastllmGetMoeFp8ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }

    int experts = table->experts;
    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w2.dataDevice = input.dataDevice;
    w2.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({totalTasks, inter});
    w2.dataType = FastllmMoeFp8Traits<T>::dataType;
    w2.Resize({totalTasks, hidden});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({batch, hidden});
    w1.Allocate(false);
    w2.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaW2 = (T*)FastllmCudaPrepareOutput(w2);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    int *cudaRouteRows = (int*)FastllmCudaMalloc((size_t)totalTasks * sizeof(int));
    float *cudaRouteScales = (float*)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));
    int *cudaRoutePositions = (int*)FastllmCudaMalloc((size_t)batch * topk * sizeof(int));
    int *cudaExpertStarts = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(cudaRouteRows, routeRows, (size_t)totalTasks * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying grouped MoE route rows!", state);
    state = cudaMemcpyAsync(cudaRouteScales, routeScales, (size_t)totalTasks * sizeof(float), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying grouped MoE route scales!", state);
    state = cudaMemcpyAsync(cudaRoutePositions, routePositions, (size_t)batch * topk * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying grouped MoE route positions!", state);
    state = cudaMemcpyAsync(cudaExpertStarts, expertStarts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying grouped MoE expert starts!", state);
    state = cudaMemcpyAsync(cudaExpertCounts, expertCounts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when copying grouped MoE expert counts!", state);

    if (maxExpertTasks <= 8) {
        LaunchFastllmGemmTypedFP8E4M3GroupedTopKSwigluIndexed<T, 8>(
            cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
            table->gateWeights, table->gateScales, cudaW1,
            experts, maxExpertTasks, hidden, inter, table->gateBlockM, table->gateBlockK);
        LaunchFastllmGemmTypedFP8E4M3GroupedTopKDownScatterIndexed<T, 8>(
            cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts, cudaExpertCounts,
            table->downWeights, table->downScales, cudaW2,
            experts, maxExpertTasks, inter, hidden, table->downBlockM, table->downBlockK);
    } else {
        LaunchFastllmGemmTypedFP8E4M3GroupedTopKSwigluIndexed<T, 16>(
            cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
            table->gateWeights, table->gateScales, cudaW1,
            experts, maxExpertTasks, hidden, inter, table->gateBlockM, table->gateBlockK);
        LaunchFastllmGemmTypedFP8E4M3GroupedTopKDownScatterIndexed<T, 16>(
            cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts, cudaExpertCounts,
            table->downWeights, table->downScales, cudaW2,
            experts, maxExpertTasks, inter, hidden, table->downBlockM, table->downBlockK);
    }
    LaunchFastllmGroupedMoeReduceOutputTyped(cudaW2, cudaRoutePositions, cudaOutput, batch, topk, hidden);

    FastllmCudaFree(cudaRouteRows);
    FastllmCudaFree(cudaRouteScales);
    FastllmCudaFree(cudaRoutePositions);
    FastllmCudaFree(cudaExpertStarts);
    FastllmCudaFree(cudaExpertCounts);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOEFP8E4M3GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                  fastllm::Data **weights, int weightsBatch,
                                                  const int *routeRows, const float *routeScales,
                                                  const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                  int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3GroupedIndexed<half>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEFP8E4M3GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                      fastllm::Data **weights, int weightsBatch,
                                                      const int *routeRows, const float *routeScales,
                                                      const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                      int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3GroupedIndexed<__nv_bfloat16>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOEFP8E4M3Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                  fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                                  bool scoresOnCuda, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA) {
        return false;
    }

    int gateBlockM = gateups[0]->blockM, gateBlockK = gateups[0]->blockK;
    int downBlockM = downs[0]->blockM, downBlockK = downs[0]->blockK;
    if (gateBlockM <= 0 || gateBlockK <= 0 || downBlockM <= 0 || downBlockK <= 0) {
        return false;
    }

    fastllm::Data emptyBias;
    std::vector<uint8_t*> hGateWeights(topk), hDownWeights(topk);
    std::vector<float*> hGateScales(topk), hDownScales(topk);
    for (int i = 0; i < topk; i++) {
        fastllm::Data *gateup = gateups[i];
        fastllm::Data *down = downs[i];
        if (gateup == nullptr || down == nullptr ||
            gateup->dataType != fastllm::DataType::FP8_E4M3 || down->dataType != fastllm::DataType::FP8_E4M3 ||
            gateup->blockM != gateBlockM || gateup->blockK != gateBlockK ||
            down->blockM != downBlockM || down->blockK != downBlockK ||
            gateup->dims.size() != 2 || down->dims.size() != 2 ||
            gateup->dims[1] != hidden || gateup->dims[0] != inter * 2 ||
            down->dims[1] != inter || down->dims[0] != hidden) {
            return false;
        }
        FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*gateup, emptyBias, inter);
        FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(*down, emptyBias, hidden);
        hGateWeights[i] = (uint8_t*)gateup->cudaData;
        hDownWeights[i] = (uint8_t*)down->cudaData;
        hGateScales[i] = (float*)gateup->extraCudaData[0];
        hDownScales[i] = (float*)down->extraCudaData[0];
    }

    if (input.dataDevice == fastllm::DataDevice::CUDA) {
        w1.dataDevice = fastllm::DataDevice::CUDA;
        w1.dataDeviceIds = input.dataDeviceIds;
        output.dataDevice = fastllm::DataDevice::CUDA;
        output.dataDeviceIds = input.dataDeviceIds;
    }
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    FastllmMoeFp8Batch1Scratch &scratch = FastllmGetMoeFp8Batch1Scratch(topk);
    size_t ptrBytes = (size_t)topk * sizeof(void*);

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(scratch.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving MoE gate pointers to device!", state);
    state = cudaMemcpyAsync(scratch.gateScales, hGateScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving MoE gate scales to device!", state);
    state = cudaMemcpyAsync(scratch.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving MoE down pointers to device!", state);
    state = cudaMemcpyAsync(scratch.downScales, hDownScales.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving MoE down scales to device!", state);
    float *cudaScores = scratch.scores;
    if (scoresOnCuda) {
        cudaScores = (float*)scores;
    } else {
        state = cudaMemcpyAsync(scratch.scores, scores, (size_t)topk * sizeof(float), cudaMemcpyHostToDevice);
        checkCudaErrors("Error: CUDA error when moving MoE scores to device!", state);
    }

    LaunchFastllmGemmTypedFP8E4M3TopKSwiglu(cudaInput, scratch.gateWeights, scratch.gateScales, cudaW1,
                                            topk, hidden, inter, gateBlockM, gateBlockK);
    LaunchFastllmGemmTypedFP8E4M3TopKDownReduce(cudaW1, scratch.downWeights, scratch.downScales, cudaOutput, cudaScores,
                                                topk, inter, hidden, downBlockM, downBlockK);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOEFP8E4M3Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                          fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                          bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3Batch1<half>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                              fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                              bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEFP8E4M3Batch1<__nv_bfloat16>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

template <typename T>
static bool FastllmCudaTypedMergeMOENVFP4Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                                bool scoresOnCuda, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || scores == nullptr ||
        input.dataType != FastllmMoeFp8Traits<T>::dataType || input.dataDevice != fastllm::DataDevice::CUDA ||
        gateups == nullptr || downs == nullptr || gateups[0] == nullptr || downs[0] == nullptr ||
        !FastllmMoeNVFP4IsWeightType(gateups[0]->dataType) || gateups[0]->dataType != downs[0]->dataType ||
        gateups[0]->dataType == fastllm::DataType::NVFP4) {
        return false;
    }

    fastllm::DataType weightType = gateups[0]->dataType;
    int gatePerRow = (int)FastllmMoeNVFP4Block16BytesPerRow(hidden, weightType);
    int downPerRow = (int)FastllmMoeNVFP4Block16BytesPerRow(inter, weightType);

    std::vector<uint8_t*> hGateWeights(topk), hDownWeights(topk);
    for (int i = 0; i < topk; i++) {
        fastllm::Data *gateup = gateups[i];
        fastllm::Data *down = downs[i];
        if (gateup == nullptr || down == nullptr ||
            gateup->dataType != weightType || down->dataType != weightType ||
            gateup->dims.size() != 2 || down->dims.size() != 2 ||
            gateup->dims[1] != hidden || gateup->dims[0] != inter * 2 ||
            down->dims[1] != inter || down->dims[0] != hidden ||
            gateup->cudaData == nullptr || down->cudaData == nullptr) {
            return false;
        }
        hGateWeights[i] = (uint8_t*)gateup->cudaData;
        hDownWeights[i] = (uint8_t*)down->cudaData;
    }

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeFp8Traits<T>::dataType;
    w1.Resize({topk, inter});
    output.dataType = FastllmMoeFp8Traits<T>::dataType;
    output.Resize({1, hidden});
    w1.Allocate(false);
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    FastllmMoeNVFP4Batch1Scratch &scratch = FastllmGetMoeNVFP4Batch1Scratch(topk);
    size_t ptrBytes = (size_t)topk * sizeof(void*);

    cudaError_t state = cudaSuccess;
    state = cudaMemcpyAsync(scratch.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving NVFP4 MoE gate pointers to device!", state);
    state = cudaMemcpyAsync(scratch.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    checkCudaErrors("Error: CUDA error when moving NVFP4 MoE down pointers to device!", state);

    float *cudaScores = scratch.scores;
    if (scoresOnCuda) {
        cudaScores = (float*)scores;
    } else {
        state = cudaMemcpyAsync(scratch.scores, scores, (size_t)topk * sizeof(float), cudaMemcpyHostToDevice);
        checkCudaErrors("Error: CUDA error when moving NVFP4 MoE scores to device!", state);
    }

    DispatchFastllmMoeNVFP4Block16(weightType, [&](auto format) {
        LaunchFastllmGemmTypedNVFP4TopKSwiglu<decltype(format)::value>(cudaInput, scratch.gateWeights, cudaW1,
                                                     topk, hidden, inter, gatePerRow);
        LaunchFastllmGemmTypedNVFP4TopKDownReduce<decltype(format)::value>(cudaW1, scratch.downWeights, cudaOutput, cudaScores,
                                                         topk, inter, hidden, downPerRow);
    });

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

bool FastllmCudaHalfMergeMOENVFP4Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                        fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1<half>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOENVFP4Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                            fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                            bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOENVFP4Batch1<__nv_bfloat16>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool FastllmCudaHalfMatMulFloatFP8E4M3Block128Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Block128Swiglu<half>(input, weight, bias, output, n, m, k);
}

bool FastllmCudaHalfMatMulFloatFP8E4M3Block128AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Block128AddTo<half>(input, weight, output, alpha, overwrite, n, m, k);
}

bool FastllmCudaBFloat16MatMulFP8E4M3Block128Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Block128Swiglu<__nv_bfloat16>(input, weight, bias, output, n, m, k);
}

bool FastllmCudaBFloat16MatMulFP8E4M3Block128AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k) {
    return FastllmCudaTypedMatMulFP8E4M3Block128AddTo<__nv_bfloat16>(input, weight, output, alpha, overwrite, n, m, k);
}

#ifndef USE_ROCM
#include "fastllm-moe-legacy-experts.cuh"
#include "fastllm-moe-s884.cuh"
#include "fastllm-moe-legacy-decode-common.cuh"
#include "fastllm-moe-pascal-decode.cuh"
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(CUDA_NO_TENSOR_CORE)
#include "fastllm-moe-volta-decode.cuh"
#endif
#endif

namespace fastllm {
enum class IndexedMoeLayout { Any, AlignedFp8, BlockFp8Marlin };

static bool getIndexedSlots(Data **weights, int count, CudaIndexedMoeSlots &slots,
                            IndexedMoeLayout layout = IndexedMoeLayout::Any, bool *exactHalfScales = nullptr) {
    if (!weights || count < 4 || !weights[2] || weights[2]->dims.size() != 2) return false;
    const int hidden = weights[2]->dims[1], inter = weights[2]->dims[0] / 2;
    if (weights[2]->dataType == FP8_E4M3 ||
        (layout == IndexedMoeLayout::BlockFp8Marlin && weights[2]->dataType == FP8_E4M3_MARLIN)) {
        FastllmMoeFp8ExpertTable *table = nullptr;
        if (!FastllmGetMoeFp8ExpertTable(weights, count, hidden, inter, table, weights[2]->dataType)) return false;
        if (layout != IndexedMoeLayout::Any && !table->aligned16) return false;
        if (layout == IndexedMoeLayout::BlockFp8Marlin && !table->blockMarlinScales) return false;
        if (exactHalfScales) *exactHalfScales = table->exactHalfScales;
        slots = {table->gateWeights, table->downWeights, table->gateScales, table->downScales,
                 table->gateBlockM, table->gateBlockK, table->downBlockM, table->downBlockK};
    } else if (layout == IndexedMoeLayout::Any && weights[2]->dataType == NVFP4_BLOCK_16) {
        FastllmMoeNVFP4ExpertTable *table = nullptr;
        if (!FastllmGetMoeNVFP4ExpertTable(weights, count, hidden, inter, table)) return false;
        slots = {table->gateWeights, table->downWeights};
    } else return false;
    return true;
}

bool GetCudaIndexedMoeSlots(Data **weights, int count, CudaIndexedMoeSlots &slots) {
    return getIndexedSlots(weights, count, slots);
}

bool GetCudaVectorizedFp8MoeSlots(Data **weights, int count, CudaIndexedMoeSlots &slots) {
    return getIndexedSlots(weights, count, slots, IndexedMoeLayout::AlignedFp8);
}

bool GetCudaBlockFp8MarlinSlots(Data **weights, int count, CudaIndexedMoeSlots &slots) {
    return getIndexedSlots(weights, count, slots, IndexedMoeLayout::BlockFp8Marlin);
}

bool PrepareCudaIndexedMoeWeights(Data **weights, int count) {
    CudaIndexedMoeSlots slots{};
    return GetCudaIndexedMoeSlots(weights, count, slots);
}

void ReleaseCudaNvfp4ExpertTables(const Data *weight, int device) {
    if (device < 0) device = FastllmCudaGetDevice();
    std::lock_guard<std::mutex> guard(fastllmMoeNVFP4ExpertTablesMutex);
    for (auto it = fastllmMoeNVFP4ExpertTables.begin(); it != fastllmMoeNVFP4ExpertTables.end();) {
        if (it->first.first != device || !it->second.members.count(weight)) {
            ++it;
            continue;
        }
        const int previous = FastllmCudaGetDevice();
        if (previous != device) FastllmCudaSetDevice(device);
#ifndef USE_ROCM
        if (it->second.weightType == NVFP4_BLOCK_16_S884) {
            qwen4::RetireSm70ScaleTables(it->second.gateWeights, it->second.downWeights);
        }
#endif
        FastllmCudaFree(it->second.gateWeights);
        if (it->second.gateOperands) FastllmCudaFree(it->second.gateOperands);
        if (previous != device) FastllmCudaSetDevice(previous);
        it = fastllmMoeNVFP4ExpertTables.erase(it);
    }
}

void ReleaseCudaIndexedMoeWeights(Data **weights) {
    auto key = std::make_pair(FastllmCudaGetDevice(), (const void *)weights[2]);
    if (weights[2]->dataType == FP8_E4M3_BLOCK_128) {
        std::lock_guard<std::mutex> guard(fastllmMoeFp8Block128ExpertTablesMutex);
        auto it = fastllmMoeFp8Block128ExpertTables.find(key);
        if (it == fastllmMoeFp8Block128ExpertTables.end()) return;
        FastllmCudaFree(it->second.gateWeights);
        FastllmCudaFree(it->second.downWeights);
        fastllmMoeFp8Block128ExpertTables.erase(it);
    } else if (weights[2]->dataType == FP8_E4M3 || weights[2]->dataType == FP8_E4M3_MARLIN) {
        std::lock_guard<std::mutex> guard(fastllmMoeFp8ExpertTablesMutex);
        auto it = fastllmMoeFp8ExpertTables.find(key);
        if (it == fastllmMoeFp8ExpertTables.end()) return;
        auto &t = it->second;
        FastllmCudaFree(t.gateWeights); FastllmCudaFree(t.downWeights);
        FastllmCudaFree(t.gateScales); FastllmCudaFree(t.downScales);
        fastllmMoeFp8ExpertTables.erase(it);
    } else {
        ReleaseCudaNvfp4ExpertTables(weights[2], key.first);
    }
}

#ifndef USE_ROCM
void ReleaseCudaPackedNvfp4Slots(const Data &owner) {
    if (!owner.cudaData) return;
    const int device = owner.dataDeviceIds.empty() ? GetPointerDeviceId(owner.cudaData) : owner.dataDeviceIds.front();
    if (device >= 0) ReleaseCudaNvfp4ExpertTables(&owner, device);
}

bool RunCudaPackedNvfp4Decode(const Data &input, const Data &indices, const Data &scores,
                              Data &middle, Data &output, Data **weights, int count) {
    if (input.dataType != FLOAT32 || input.dims.size() != 2 || input.dims[0] != 1 ||
        !weights || count < 4 || !weights[2] || !weights[3] ||
        weights[2]->dataType != NVFP4_BLOCK_16_E4M3_PACKED || weights[3]->dims.size() != 2 ||
        indices.dataType != INT32 || scores.dataType != FLOAT32 || indices.dims.size() != 2 ||
        indices.dims[0] != 1 || indices.dims != scores.dims || indices.dims[1] <= 0 ||
        indices.dims[1] > 65535 || input.dataDevice != CUDA || indices.dataDevice != CUDA ||
        scores.dataDevice != CUDA || !input.cudaData || !indices.cudaData || !scores.cudaData)
        return false;
    const int hidden = input.dims[1], inter = weights[3]->dims[1], top = indices.dims[1];
    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, count, hidden, inter, table)) return false;
    middle.dataType = output.dataType = FLOAT32;
    middle.dataDevice = output.dataDevice = CUDA;
    middle.dataDeviceIds = output.dataDeviceIds = input.dataDeviceIds;
    middle.Resize({top, inter});
    output.Resize(input.dims);
    middle.Allocate(false);
    output.Allocate(false);
    auto *x = static_cast<float *>(input.cudaData), *mid = static_cast<float *>(middle.cudaData);
    auto *ids = static_cast<const int32_t *>(indices.cudaData);
    LaunchFastllmGemmTypedNVFP4TopKSwigluIndexed<NVFP4_BLOCK_16_E4M3_PACKED>(
        x, ids, table->gateWeights, mid, top, hidden, inter, table->gatePerRow);
    LaunchFastllmGemmTypedNVFP4TopKDownReduceIndexed<NVFP4_BLOCK_16_E4M3_PACKED>(
        mid, ids, table->downWeights, static_cast<float *>(output.cudaData),
        static_cast<const float *>(scores.cudaData), top, inter, hidden, table->downPerRow);
    return true;
}

bool TryCudaSm70Nvfp4Decode(const Data &input, const Data &indices, const Data &scores,
                            Data &middle, Data &output, Data **weights, int count, float sharedScale) {
    if (input.dataType != FLOAT32 || input.dims.size() != 2 || input.dims[0] != 1 ||
        !weights || count < 4 || !weights[2] || !weights[3] || weights[2]->dataType != NVFP4_BLOCK_16 ||
        (weights[0] && sharedScale != 0.f) || weights[3]->dims.size() != 2 ||
        !input.cudaData || indices.dataDevice != CUDA || scores.dataDevice != CUDA ||
        indices.dataType != INT32 || scores.dataType != FLOAT32 ||
        indices.dims.size() != 2 || indices.dims[0] != 1 || indices.dims != scores.dims ||
        indices.dims[1] > count / 2 - 1 || indices.dims[1] > 65535 ||
        FastllmCudaRuntimeArch() != 70) return false;
    return FastllmCudaTypedMergeMOENVFP4Batch1Indexed<float>(input, middle, output, weights, count,
        static_cast<const int32_t *>(indices.cudaData), static_cast<const float *>(scores.cudaData),
        indices.dims[1], input.dims[1], weights[3]->dims[1]);
}

bool CanUseLocalFp8Swiglu(const Data &input, const Data &indices, const Data &scores,
                         const std::vector<Data *> &weights, int device) {
    if (weights.size() < 4 || weights.size() % 2 || weights[0] || !weights[2] || !weights[3] ||
        weights[2]->dataType != FP8_E4M3 || weights[3]->dataType != FP8_E4M3 ||
        input.dataType != FLOAT32 || indices.dataType != INT32 || scores.dataType != FLOAT32 ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != device ||
        (input.dims.size() != 2 && input.dims.size() != 3) || indices.dims.size() != 2 ||
        indices.dims != scores.dims || indices.dims[1] <= 0 || indices.dims[1] > int(weights.size() / 2 - 1))
        return false;
    const auto &gate = *weights[2], &down = *weights[3];
    for (auto *data : {&input, &indices, &scores, &gate, &down})
        if (data->dataDevice != CUDA || !data->cudaData || data->dataDeviceIds != input.dataDeviceIds) return false;
    const int hidden = input.dims.back(), rows = indices.dims[0];
    return rows > 0 && rows <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH && hidden > 0 &&
           input.Count(0) == uint64_t(rows) * hidden && gate.dims.size() == 2 && down.dims.size() == 2 &&
           gate.dims[1] == hidden && down.dims[0] == hidden && gate.dims[0] == 2LL * down.dims[1] &&
           down.dims[1] > 0 && hidden % 4 == 0 && down.dims[1] % 4 == 0 &&
           gate.blockM % 4 == 0 && down.blockM % 4 == 0;
}

bool RunCudaResidentFp8Swiglu(const Data &input, const Data &indices, const Data &scores,
                              Data &middle, Data &output, Data **weights, int count) {
    const int rows = input.dims[0], hidden = input.dims[1], top = indices.dims[1];
    const int inter = weights[3]->dims[1];
    if (input.dataType != FLOAT32 || !input.cudaData || rows <= 0 || top <= 0 || rows > 65535 / top) return false;
    CudaIndexedMoeSlots slots{};
    if (!GetCudaIndexedMoeSlots(weights, count, slots)) return false;
    middle.dataDevice = output.dataDevice = input.dataDevice;
    middle.dataDeviceIds = output.dataDeviceIds = input.dataDeviceIds;
    middle.dataType = output.dataType = FLOAT32;
    middle.Resize({rows * top, inter});
    output.Resize(input.dims);
    middle.Allocate(false);
    output.Allocate(false);
    auto *x = static_cast<float *>(input.cudaData), *mid = static_cast<float *>(middle.cudaData);
    auto *out = static_cast<float *>(output.cudaData);
    const auto *ids = static_cast<const int32_t *>(indices.cudaData);
    const auto *mix = static_cast<const float *>(scores.cudaData);
    const int arch = FastllmCudaRuntimeArch();
    if (hidden == 2048 && top == 8 && (inter == 256 || inter == 512) &&
        slots.gateBlockM == 128 && slots.gateBlockK == 128 && slots.downBlockM == 128 && slots.downBlockK == 128 &&
        (arch == 120 || (arch == 75 && rows <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH))) {
        auto gateUp = inter == 256 ? FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<float, 256, true> :
                                     FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<float, 512, true>;
        auto down = inter == 256 ? FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<float, 256, true> :
                                   FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<float, 512, true>;
        gateUp<<<dim3(inter / 8, rows * top), 256, 0, cudaStreamPerThread>>>(x, ids, slots.gate, slots.gateScales, mid);
        down<<<dim3(hidden / 8, rows), 256, 0, cudaStreamPerThread>>>(mid, ids, slots.down, slots.downScales, out, mix);
        return true;
    }
    FastllmGemvTypedFP8E4M3SmallBatchTopKSwigluIndexedKernel<float, 64>
        <<<dim3(inter, rows * top), 64, 0, cudaStreamPerThread>>>(x, ids, slots.gate, slots.gateScales,
            mid, rows, top, hidden, inter, slots.gateBlockM, slots.gateBlockK);
    FastllmGemvTypedFP8E4M3SmallBatchTopKDownReduceIndexedKernel<float, 64>
        <<<dim3(hidden, rows), 64, 0, cudaStreamPerThread>>>(mid, ids, slots.down, slots.downScales,
            out, mix, rows, top, inter, hidden, slots.downBlockM, slots.downBlockK);
    return true;
}
#endif

// Negative slots belong to a host projection. The masked down launch uses top=1
// so its output has one row per route, in the same order as the host results.
template<bool hostRows> static void indexedSlotGate(const CudaIndexedMoeSlots &slots, float *x,
        const int *ids, float *gate, int rows, int top, int hidden, int inter, cudaStream_t stream) {
    const dim3 grid(inter, rows * top);
    if (slots.gateScales)
        FastllmGemvTypedFP8E4M3SmallBatchTopKSwigluIndexedKernel<float,64,true,hostRows>
            <<<grid,64,0,stream>>>(x, ids, slots.gate, slots.gateScales, gate,
                rows, top, hidden, inter, slots.gateBlockM, slots.gateBlockK);
    else
        FastllmGemvTypedNVFP4Block16SmallBatchTopKSwigluIndexedKernel<NVFP4_BLOCK_16,float,64,true,hostRows>
            <<<grid,64,0,stream>>>(x, ids, slots.gate, gate, rows, top, hidden, inter,
                FastllmMoeNVFP4Block16BytesPerRow(hidden, NVFP4_BLOCK_16));
}
template<bool hostRows> static void indexedSlotDown(const CudaIndexedMoeSlots &slots, float *mid,
        const int *ids, float *out, int rows, int top, int hidden, int inter, cudaStream_t stream) {
    const dim3 grid(hidden, rows);
    if (slots.gateScales)
        FastllmGemvTypedFP8E4M3SmallBatchTopKDownReduceIndexedKernel<float,64,true,hostRows>
            <<<grid,64,0,stream>>>(mid, ids, slots.down, slots.downScales, out, nullptr,
                rows, top, inter, hidden, slots.downBlockM, slots.downBlockK);
    else
        FastllmGemvTypedNVFP4Block16SmallBatchTopKDownReduceIndexedKernel<NVFP4_BLOCK_16,float,64,true,hostRows>
            <<<grid,64,0,stream>>>(mid, ids, slots.down, out, nullptr, rows, top, inter,
                hidden, FastllmMoeNVFP4Block16BytesPerRow(inter, NVFP4_BLOCK_16));
}

void CudaMoeGraphSlotGate(const CudaIndexedMoeSlots &slots, float *x, const int *ids, float *gate,
                          int rows, int top, int hidden, int inter, cudaStream_t stream) {
    indexedSlotGate<true>(slots, x, ids, gate, rows, top, hidden, inter, stream);
}
void CudaMoeGraphSlotDown(const CudaIndexedMoeSlots &slots, float *mid, const int *ids, float *out,
                          int routes, int hidden, int inter, cudaStream_t stream) {
    indexedSlotDown<true>(slots, mid, ids, out, routes, 1, hidden, inter, stream);
}

bool RunCudaIndexedMoeSlots(const CudaIndexedMoeSlots &slots, const Data &input, const Data &indices,
                            const Data &scores, Data &gateUp, Data &middle, Data &output,
                            int inter, const CudaMoeActivation &activation) {
    const int rows = input.dims[0], hidden = input.dims[1], top = indices.dims[1];
    const auto *ids = static_cast<const int32_t *>(indices.cudaData);
    auto *x = static_cast<float *>(input.cudaData), *gate = static_cast<float *>(gateUp.cudaData);
    auto *mid = static_cast<float *>(middle.cudaData), *out = static_cast<float *>(output.cudaData);
    if (top < 1 || rows < 1 || rows > 65535 / top || gateUp.dataType != FLOAT32 || middle.dataType != FLOAT32) return false;
    const int routes = rows * top;
    if (gateUp.Count(0) < size_t(routes) * 2 * inter || middle.Count(0) < size_t(routes) * inter)
        return false;
    indexedSlotGate<false>(slots, x, ids, gate, rows, top, hidden, inter, cudaStreamPerThread);
    activation.Run(gateUp, scores, middle, routes, inter);
    indexedSlotDown<false>(slots, mid, ids, out, rows, top, hidden, inter, cudaStreamPerThread);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool RunCudaIndexedMoeWithActivation(const Data &input, Data &output, const Data &indices,
        const Data &scores, Data &gateUp, Data &middle, Data **weights, int count,
        const CudaMoeActivation &activation) {
    if (input.dims.size() != 2 || !weights || count < 4 || !weights[2] ||
        weights[2]->dims.size() != 2 || input.dims[1] != weights[2]->dims[1]) return false;
    CudaIndexedMoeSlots slots{};
    bool exactHalfScales = false;
    if (!getIndexedSlots(weights, count, slots, IndexedMoeLayout::Any, &exactHalfScales)) return false;
#ifndef USE_ROCM
    const int arch = FastllmCudaRuntimeArch();
    if (arch == 60 || arch == 70) {
        if (legacy_experts::run(input, output, indices, scores, gateUp, middle, weights, count, slots,
                                activation, exactHalfScales, arch)) return true;
        if (weights[2]->dataType == NVFP4_BLOCK_16) {
            const int experts = count / 2 - 1, inter = weights[2]->dims[0] / 2;
            if (arch == 60 && pascal_decode::run(input, output, indices, scores, gateUp, middle,
                                                 experts, inter, slots, activation)) return true;
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(CUDA_NO_TENSOR_CORE)
            if (arch == 70 && volta_decode::run(input, output, indices, scores, gateUp, middle,
                                                experts, inter, slots, activation)) return true;
#endif
        }
    }
#endif
    return RunCudaIndexedMoeSlots(slots, input, indices, scores, gateUp, middle, output,
                                  weights[2]->dims[0] / 2, activation);
}
}
