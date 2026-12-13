#include "devices/cuda/qwen4-sm70-fusion.h"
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

void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKSwigluIndexed(half *input, const int32_t *indices,
                                                             uint8_t **weights, float **scales, half *output,
                                                             int batch, int topk, int m, int k, int blockM, int blockK);
void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKDownReduceIndexed(half *input, const int32_t *indices,
                                                                 uint8_t **weights, float **scales, half *output, const float *scores,
                                                                 int batch, int topk, int m, int k, int blockM, int blockK);

void LaunchFastllmGemmFp16FP8E4M3TopKSwigluIndexed(half *input, const int32_t *indices,
                                                   uint8_t **weights, float **scales, half *output,
                                                   int topk, int m, int k, int blockM, int blockK) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (blockM == 128 && blockK == 128 && (m % 128) == 0 && (k % 4) == 0) {
        LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKSwigluIndexed(
            input, indices, weights, scales, output, 1, topk, m, k, blockM, blockK);
        return;
    }
#endif
    dim3 grid(k, topk);
    FastllmGemvHalfFP8E4M3TopKSwigluIndexedKernel<64> <<< grid, 64 >>>(input, indices, weights, scales, output, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3TopKDownReduceIndexed(half *input, const int32_t *indices,
                                                       uint8_t **weights, float **scales, half *output, const float *scores,
                                                       int topk, int m, int k, int blockM, int blockK) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (blockM == 128 && blockK == 128 && (m % 128) == 0 && (k % 4) == 0) {
        LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKDownReduceIndexed(
            input, indices, weights, scales, output, scores, 1, topk, m, k, blockM, blockK);
        return;
    }
#endif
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

static __device__ __forceinline__ __half2 FastllmSm75SmallFp8PairUnscaled(uint16_t raw2) {
    uint32_t x = static_cast<uint32_t>(raw2);
    uint32_t shifted = ((x & 0x00FFu) << 7) | ((x & 0xFF00u) << 15);
    uint32_t h2bits = ((shifted & 0x40004000u) << 1) | (shifted & 0x3F803F80u);
    return *reinterpret_cast<const __half2 *>(&h2bits);
}

// High-speed SM75 warp-shuffle SmallBatch GateUp+SwiGLU (4 warps/block, 0 barriers, blockM=blockK=128)
__global__ void FastllmSm75SmallBatchTopKSwigluWarpKernel(
    const half * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    half * __restrict__ C, int batch, int topk, int m, int k) {
    const int task = blockIdx.y;
    const int tok = task / topk;
    if (tok >= batch) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 4 + warp;
    if (p >= k) return;

    const int expert = indices[task];
    const uint8_t *wGate = weights[expert] + static_cast<size_t>(p) * m;
    const uint8_t *wUp   = weights[expert] + static_cast<size_t>(p + k) * m;
    const int scaleCols = m >> 7;
    const float *sGate = scalesPtrs[expert] + static_cast<size_t>(p >> 7) * scaleCols;
    const float *sUp   = scalesPtrs[expert] + static_cast<size_t>((p + k) >> 7) * scaleCols;
    const half *inRow  = A + static_cast<size_t>(tok) * m;

    float gAcc = 0.0f, uAcc = 0.0f;
    for (int blk = 0; blk < scaleCols; ++blk) {
        const int off = blk * 128 + lane * 4;
        const uint32_t gb = *reinterpret_cast<const uint32_t *>(wGate + off);
        const uint32_t ub = *reinterpret_cast<const uint32_t *>(wUp + off);
        const uint2 aRaw = *reinterpret_cast<const uint2 *>(inRow + off);
        const __half2 a0 = *reinterpret_cast<const __half2 *>(&aRaw.x);
        const __half2 a1 = *reinterpret_cast<const __half2 *>(&aRaw.y);
        const __half2 g0 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(gb & 0xFFFFu));
        const __half2 g1 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(gb >> 16));
        const __half2 u0 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(ub & 0xFFFFu));
        const __half2 u1 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(ub >> 16));
        const __half2 gp = __hfma2(a1, g1, __hmul2(a0, g0));
        const __half2 up = __hfma2(a1, u1, __hmul2(a0, u0));
        gAcc += (__half2float(gp.x) + __half2float(gp.y)) * sGate[blk];
        uAcc += (__half2float(up.x) + __half2float(up.y)) * sUp[blk];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gAcc += __shfl_down_sync(0xffffffffu, gAcc, off);
        uAcc += __shfl_down_sync(0xffffffffu, uAcc, off);
    }
    if (lane == 0) {
        const float gate = __half2float(__float2half(gAcc * 256.0f));
        const float up   = __half2float(__float2half(uAcc * 256.0f));
        C[static_cast<size_t>(task) * k + p] = __float2half((gate / (1.0f + expf(-gate))) * up);
    }
}

// High-speed SM75 warp-shuffle SmallBatch DownReduce (4 warps/block, 0 barriers, m==128 or multiple of 128)
__global__ void FastllmSm75SmallBatchTopKDownReduceWarpKernel(
    const half * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    half * __restrict__ C, const float * __restrict__ scores,
    int batch, int topk, int m, int k) {
    const int tok = blockIdx.y;
    if (tok >= batch) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp;
    if (col >= k) return;

    const int scaleCols = m >> 7;
    const int sRowOff = (col >> 7) * scaleCols;
    float total = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int task = tok * topk + slot;
        const int expert = indices[task];
        const uint8_t *wRow = weights[expert] + static_cast<size_t>(col) * m;
        const float *rScales = scalesPtrs[expert] + sRowOff;
        const half *inRow = A + static_cast<size_t>(task) * m;
        const float rScore = scores[task];
        float acc = 0.0f;
        for (int blk = 0; blk < scaleCols; ++blk) {
            const int off = blk * 128 + lane * 4;
            const uint32_t wb = *reinterpret_cast<const uint32_t *>(wRow + off);
            const uint2 aRaw = *reinterpret_cast<const uint2 *>(inRow + off);
            const __half2 a0 = *reinterpret_cast<const __half2 *>(&aRaw.x);
            const __half2 a1 = *reinterpret_cast<const __half2 *>(&aRaw.y);
            const __half2 w0 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb & 0xFFFFu));
            const __half2 w1 = FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb >> 16));
            const __half2 p = __hfma2(a1, w1, __hmul2(a0, w0));
            acc += (__half2float(p.x) + __half2float(p.y)) * rScales[blk];
        }
        total += acc * rScore;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, off);
    }
    if (lane == 0) {
        C[static_cast<size_t>(tok) * k + col] = __float2half(total * 256.0f);
    }
}

void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKSwigluIndexed(half *input, const int32_t *indices,
                                                             uint8_t **weights, float **scales, half *output,
                                                             int batch, int topk, int m, int k, int blockM, int blockK) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (blockM == 128 && blockK == 128 && (m % 128) == 0 && (k % 4) == 0) {
        dim3 grid(k / 4, batch * topk);
        FastllmSm75SmallBatchTopKSwigluWarpKernel<<<grid, 128>>>(
            input, indices, weights, scales, output, batch, topk, m, k);
        return;
    }
#endif
    dim3 grid(k, batch * topk);
    FastllmGemvHalfFP8E4M3SmallBatchTopKSwigluIndexedKernel<64> <<< grid, 64 >>>(
        input, indices, weights, scales, output, batch, topk, m, k, blockM, blockK);
}

void LaunchFastllmGemmFp16FP8E4M3SmallBatchTopKDownReduceIndexed(half *input, const int32_t *indices,
                                                                 uint8_t **weights, float **scales, half *output, const float *scores,
                                                                 int batch, int topk, int m, int k, int blockM, int blockK) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (blockM == 128 && blockK == 128 && (m % 128) == 0 && (k % 4) == 0) {
        dim3 grid(k / 4, batch);
        FastllmSm75SmallBatchTopKDownReduceWarpKernel<<<grid, 128>>>(
            input, indices, weights, scales, output, scores, batch, topk, m, k);
        return;
    }
#endif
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
template <typename T, int INTER = 256, bool Batched = false>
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

template <typename T, int INTER = 256, bool Batched = false>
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
    const size_t firstRoute = token * TOPK;
#pragma unroll
    for (int topkSlot = 0; topkSlot < TOPK; topkSlot++) {
        size_t route = firstRoute + topkSlot;
        int expertIdx = indices[route];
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
            out += FastllmMoeFp8Round<T>(sum * FastllmMoeFp8Traits<T>::magicScale()) *
                   scores[route];
        }
    }
    if (lane == 0) {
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
    if (weights[2]->dataType == FP8_E4M3 || weights[2]->dataType == FP8_E4M3_MARLIN) {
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

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
template <typename OutT = float>
__global__ __launch_bounds__(64, 16) void FastllmSm75SmallBatchTopKSwigluHalfWarp2048Fp32Kernel(
    const float * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    OutT * __restrict__ C, int batch, int topk, int k) {
    const int task = blockIdx.y;
    const int tok = task / topk;
    if (tok >= batch) return;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int pBase = blockIdx.x * 4;
    const int p = pBase + hw;
    const int expert = indices[task];
    if (expert < 0) {
        if (p < k && hl == 0) {
            if constexpr (std::is_same<OutT, half>::value) C[static_cast<size_t>(task) * k + p] = __float2half_rn(0.0f);
            else C[static_cast<size_t>(task) * k + p] = 0.0f;
        }
        return;
    }

    // M11C-1: Keep SMEM at 128B (dropping 8KB sA[2048]) so SM75 runs 16 CTAs/SM = 32 warps/SM (1 wave).
    // The 8KB input row stays 100% resident in SM75 L1/L2 cache via __ldg broadcast.
    __shared__ float sSG[16];
    __shared__ float sSU[16];
    if (tid < 16) {
        const float *sGate = scalesPtrs[expert] + static_cast<size_t>(pBase >> 7) * 16;
        const float *sUp   = scalesPtrs[expert] + static_cast<size_t>((pBase + k) >> 7) * 16;
        sSG[tid] = __ldg(sGate + tid);
        sSU[tid] = __ldg(sUp + tid);
    }
    __syncthreads();
    if (p >= k) return;

    const float *inRow = A + static_cast<size_t>(tok) * 2048;
    const uint8_t *wGate = weights[expert] + static_cast<size_t>(p) * 2048;
    const uint8_t *wUp   = weights[expert] + static_cast<size_t>(p + k) * 2048;
    float gAcc = 0.0f, uAcc = 0.0f;

    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
    auto accumBlock = [&](uint2 gb, uint2 ub, int off, float sg, float su) {
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(inRow + off));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(inRow + off + 4));
        const half2 h0 = __floats2half2_rn(a0.x, a0.y);
        const half2 h1 = __floats2half2_rn(a0.z, a0.w);
        const half2 h2 = __floats2half2_rn(a1.x, a1.y);
        const half2 h3 = __floats2half2_rn(a1.z, a1.w);
        half2 gs = __hmul2(fp8H2(gb.x, 0), h0);
        gs = __hfma2(fp8H2(gb.x, 1), h1, gs);
        gs = __hfma2(fp8H2(gb.y, 0), h2, gs);
        gs = __hfma2(fp8H2(gb.y, 1), h3, gs);
        half2 us = __hmul2(fp8H2(ub.x, 0), h0);
        us = __hfma2(fp8H2(ub.x, 1), h1, us);
        us = __hfma2(fp8H2(ub.y, 0), h2, us);
        us = __hfma2(fp8H2(ub.y, 1), h3, us);
        const float2 gf = __half22float2(gs);
        const float2 uf = __half22float2(us);
        gAcc = fmaf(gf.x + gf.y, sg, gAcc);
        uAcc = fmaf(uf.x + uf.y, su, uAcc);
    };

#pragma unroll 2
    for (int blk = 0; blk < 16; blk += 2) {
        const int off0 = blk * 128 + hl * 8;
        const int off1 = (blk + 1) * 128 + hl * 8;
        const uint2 gb0 = __ldg(reinterpret_cast<const uint2 *>(wGate + off0));
        const uint2 ub0 = __ldg(reinterpret_cast<const uint2 *>(wUp + off0));
        const uint2 gb1 = __ldg(reinterpret_cast<const uint2 *>(wGate + off1));
        const uint2 ub1 = __ldg(reinterpret_cast<const uint2 *>(wUp + off1));
        accumBlock(gb0, ub0, off0, sSG[blk], sSU[blk]);
        accumBlock(gb1, ub1, off1, sSG[blk + 1], sSU[blk + 1]);
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        gAcc += __shfl_xor_sync(0xffffffffu, gAcc, d);
        uAcc += __shfl_xor_sync(0xffffffffu, uAcc, d);
    }
    if (hl == 0) {
        const float gate = gAcc * 256.0f;
        const float up   = uAcc * 256.0f;
        const float val = (gate / (1.0f + __expf(-gate))) * up;
        if constexpr (std::is_same<OutT, half>::value) C[static_cast<size_t>(task) * k + p] = __float2half_rn(val);
        else C[static_cast<size_t>(task) * k + p] = val;
    }
}

// M10C + Wave 10C: Inline-dedup Unique-Expert GateUp+SwiGLU for small batch (rows 2..8, topk=8, hidden=2048).
// Uses 64-thread dedup (uint64_t mask), native half2 __hfma2, __expf, and zero local-memory spills (STACK:0).
template <int MAX_BATCH, typename OutT = float>
__global__ __launch_bounds__(64) void FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel(
    const float * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    OutT * __restrict__ C, int batch, int k) {
    const int tid = threadIdx.x;
    const int totalTasks = batch * 8;
    __shared__ int32_t sIdx[64];
    __shared__ int32_t sW0Cnt;
    __shared__ int32_t sUniqCount;
    __shared__ int32_t sExpert;
    __shared__ uint64_t sMask;
    __shared__ int32_t sTasks[MAX_BATCH];
    __shared__ int32_t sToks[MAX_BATCH];
    __shared__ int32_t sCnt;

    if (tid < 64) {
        sIdx[tid] = (tid < totalTasks) ? __ldg(indices + tid) : -1;
    }
    __syncthreads();
    if (tid < 64) {
        const int myE = sIdx[tid];
        uint64_t matchMask = 0ULL;
        if (myE >= 0) {
            for (int t = 0; t < totalTasks; ++t) {
                if (sIdx[t] == myE) matchMask |= (1ULL << t);
            }
        }
        const bool isFirst = (myE >= 0) && ((__ffsll(matchMask) - 1) == tid);
        const int w = tid >> 5;
        const int l = tid & 31;
        const unsigned ballot = __ballot_sync(0xffffffffu, isFirst);
        if (tid == 0) sW0Cnt = __popc(ballot);
        __syncthreads();
        const int uSlot = (w == 0 ? 0 : sW0Cnt) + __popc(ballot & ((1u << l) - 1u));
        if (tid == 32) sUniqCount = sW0Cnt + __popc(ballot);
        if (isFirst && uSlot == (int)blockIdx.y) {
            sExpert = myE;
            sMask = matchMask;
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= sUniqCount) return;

    if (tid == 0) {
        uint64_t mask = sMask;
        int c = 0;
        while (mask && c < MAX_BATCH) {
            const int t = __ffsll(mask) - 1;
            sTasks[c] = t;
            sToks[c] = t >> 3;
            ++c;
            mask &= (mask - 1ULL);
        }
        sCnt = c;
    }

    const int expert = sExpert;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int pBase = blockIdx.x * 4;
    const int p = pBase + hw;

    __shared__ float sSG[16];
    __shared__ float sSU[16];
    if (tid < 16) {
        const float *sGate = scalesPtrs[expert] + static_cast<size_t>(pBase >> 7) * 16;
        const float *sUp   = scalesPtrs[expert] + static_cast<size_t>((pBase + k) >> 7) * 16;
        sSG[tid] = __ldg(sGate + tid);
        sSU[tid] = __ldg(sUp + tid);
    }
    __syncthreads();
    if (p >= k) return;

    const int cnt = sCnt;
    const uint8_t *wGate = weights[expert] + static_cast<size_t>(p) * 2048;
    const uint8_t *wUp   = weights[expert] + static_cast<size_t>(p + k) * 2048;
    float gAcc[MAX_BATCH];
    float uAcc[MAX_BATCH];
#pragma unroll
    for (int j = 0; j < MAX_BATCH; ++j) { gAcc[j] = 0.0f; uAcc[j] = 0.0f; }

    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p2 = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p2 & 0x80008000u) | ((p2 & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };

    auto accumBlk = [&](uint2 gb, uint2 ub, int off, float sg, float su) {
        const half2 g0 = fp8H2(gb.x, 0), g1 = fp8H2(gb.x, 1), g2 = fp8H2(gb.y, 0), g3 = fp8H2(gb.y, 1);
        const half2 u0 = fp8H2(ub.x, 0), u1 = fp8H2(ub.x, 1), u2 = fp8H2(ub.y, 0), u3 = fp8H2(ub.y, 1);
#pragma unroll
        for (int j = 0; j < MAX_BATCH; ++j) {
            if (j < cnt) {
                const float *ap = A + static_cast<size_t>(sToks[j]) * 2048 + off;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                const half2 ah0 = __floats2half2_rn(a0.x, a0.y);
                const half2 ah1 = __floats2half2_rn(a0.z, a0.w);
                const half2 ah2 = __floats2half2_rn(a1.x, a1.y);
                const half2 ah3 = __floats2half2_rn(a1.z, a1.w);
                half2 gs = __hmul2(g0, ah0);
                gs = __hfma2(g1, ah1, gs);
                gs = __hfma2(g2, ah2, gs);
                gs = __hfma2(g3, ah3, gs);
                const float2 gf = __half22float2(gs);
                gAcc[j] = fmaf(gf.x + gf.y, sg, gAcc[j]);
                half2 us = __hmul2(u0, ah0);
                us = __hfma2(u1, ah1, us);
                us = __hfma2(u2, ah2, us);
                us = __hfma2(u3, ah3, us);
                const float2 uf = __half22float2(us);
                uAcc[j] = fmaf(uf.x + uf.y, su, uAcc[j]);
            }
        }
    };

#pragma unroll 2
    for (int blk = 0; blk < 16; blk += 2) {
        const int off0 = blk * 128 + hl * 8;
        const int off1 = (blk + 1) * 128 + hl * 8;
        const uint2 gb0 = __ldg(reinterpret_cast<const uint2 *>(wGate + off0));
        const uint2 ub0 = __ldg(reinterpret_cast<const uint2 *>(wUp + off0));
        const uint2 gb1 = __ldg(reinterpret_cast<const uint2 *>(wGate + off1));
        const uint2 ub1 = __ldg(reinterpret_cast<const uint2 *>(wUp + off1));
        accumBlk(gb0, ub0, off0, sSG[blk], sSU[blk]);
        accumBlk(gb1, ub1, off1, sSG[blk + 1], sSU[blk + 1]);
    }

#pragma unroll
    for (int j = 0; j < MAX_BATCH; ++j) {
        if (j < cnt) {
            float gv = gAcc[j], uv = uAcc[j];
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, d);
                uv += __shfl_xor_sync(0xffffffffu, uv, d);
            }
            if (hl == 0) {
                const float gate = gv * 256.0f;
                const float up   = uv * 256.0f;
                const float val = (gate * __frcp_rn(1.0f + __expf(-gate))) * up;
                if constexpr (std::is_same<OutT, half>::value) {
                    C[static_cast<size_t>(sTasks[j]) * k + p] = __float2half_rn(val);
                } else {
                    C[static_cast<size_t>(sTasks[j]) * k + p] = val;
                }
            }
        }
    }
}

__global__ void FastllmSm75SmallBatchTopKSwigluWarpKernelFp32(
    const float * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    float * __restrict__ C, int batch, int topk, int m, int k) {
    const int task = blockIdx.y;
    const int tok = task / topk;
    if (tok >= batch) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 4 + warp;
    if (p >= k) return;

    const int expert = indices[task];
    if (expert < 0) {
        if (lane == 0) C[static_cast<size_t>(task) * k + p] = 0.0f;
        return;
    }
    const uint8_t *wGate = weights[expert] + static_cast<size_t>(p) * m;
    const uint8_t *wUp   = weights[expert] + static_cast<size_t>(p + k) * m;
    const int scaleCols = m >> 7;
    const float *sGate = scalesPtrs[expert] + static_cast<size_t>(p >> 7) * scaleCols;
    const float *sUp   = scalesPtrs[expert] + static_cast<size_t>((p + k) >> 7) * scaleCols;
    const float *inRow = A + static_cast<size_t>(tok) * m;

    float gAcc = 0.0f, uAcc = 0.0f;
    for (int blk = 0; blk < scaleCols; ++blk) {
        const int off = blk * 128 + lane * 4;
        const uint32_t gb = *reinterpret_cast<const uint32_t *>(wGate + off);
        const uint32_t ub = *reinterpret_cast<const uint32_t *>(wUp + off);
        const float4 a = *reinterpret_cast<const float4 *>(inRow + off);
        const float2 g0 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(gb & 0xFFFFu)));
        const float2 g1 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(gb >> 16)));
        const float2 u0 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(ub & 0xFFFFu)));
        const float2 u1 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(ub >> 16)));
        gAcc += (a.x * g0.x + a.y * g0.y + a.z * g1.x + a.w * g1.y) * sGate[blk];
        uAcc += (a.x * u0.x + a.y * u0.y + a.z * u1.x + a.w * u1.y) * sUp[blk];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gAcc += __shfl_down_sync(0xffffffffu, gAcc, off);
        uAcc += __shfl_down_sync(0xffffffffu, uAcc, off);
    }
    if (lane == 0) {
        const float gate = gAcc * 256.0f;
        const float up   = uAcc * 256.0f;
        C[static_cast<size_t>(task) * k + p] = (gate / (1.0f + expf(-gate))) * up;
    }
}

__global__ void FastllmSm75SmallBatchTopKDownReduceWarpKernelFp32(
    const float * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    float * __restrict__ C, const float * __restrict__ scores,
    int batch, int topk, int m, int k) {
    const int tok = blockIdx.y;
    if (tok >= batch) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp;
    if (col >= k) return;

    const int scaleCols = m >> 7;
    const int sRowOff = (col >> 7) * scaleCols;
    float total = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int task = tok * topk + slot;
        const int expert = indices[task];
        if (expert < 0) continue;
        const uint8_t *wRow = weights[expert] + static_cast<size_t>(col) * m;
        const float *rScales = scalesPtrs[expert] + sRowOff;
        const float *inRow = A + static_cast<size_t>(task) * m;
        const float rScore = scores ? scores[task] : 1.0f;
        float acc = 0.0f;
        for (int blk = 0; blk < scaleCols; ++blk) {
            const int off = blk * 128 + lane * 4;
            const uint32_t wb = *reinterpret_cast<const uint32_t *>(wRow + off);
            const float4 a = *reinterpret_cast<const float4 *>(inRow + off);
            const float2 w0 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb & 0xFFFFu)));
            const float2 w1 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb >> 16)));
            acc += (a.x * w0.x + a.y * w0.y + a.z * w1.x + a.w * w1.y) * rScales[blk];
        }
        total += acc * rScore;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, off);
    }
    if (lane == 0) {
        C[static_cast<size_t>(tok) * k + col] = total * 256.0f;
    }
}

// Wave 10C D3: Cross-token Unique-Expert Top8 Down + Shared Add for rows 2..8 (grid=256 CTAs x 128T).
// Loads each unique expert's Down FP8 weights strictly ONCE across all matching tokens (0 atomics, STACK:0).
template <int ROWS, typename InT = float>
__global__ __launch_bounds__(128, 8) void FastllmSm75SmallBatchTop8DownUniqueAddSharedFp16Kernel(
    const InT * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    const float * __restrict__ sharedFp32, half * __restrict__ C,
    const float * __restrict__ scores, int hidden) {
    constexpr int TOTAL_TASKS = ROWS * 8;
    __shared__ int32_t sIdx[64];
    __shared__ float sScore[64];
    __shared__ const uint8_t *sUniqW[64];
    __shared__ float sUniqSc[64];
    __shared__ uint64_t sUniqMask[64];
    __shared__ int32_t sW0Cnt;
    __shared__ int32_t sUniqCnt;

    const int tid = threadIdx.x;
    const int colBase = blockIdx.x * 8;
    const int sRowOff = colBase >> 7;
    if (tid < 64) {
        if (tid < TOTAL_TASKS) {
            sIdx[tid] = __ldg(indices + tid);
            sScore[tid] = scores ? __ldg(scores + tid) : 1.0f;
        } else {
            sIdx[tid] = -1;
            sScore[tid] = 0.0f;
        }
    }
    __syncthreads();
    bool isFirst = false;
    uint64_t myMask = 0ULL;
    int myE = -1;
    unsigned myBallot = 0u;
    if (tid < 64) {
        myE = sIdx[tid];
        if (myE >= 0) {
            for (int t = 0; t < TOTAL_TASKS; ++t) {
                if (sIdx[t] == myE) myMask |= (1ULL << t);
            }
        }
        isFirst = (myE >= 0) && ((__ffsll(myMask) - 1) == tid);
        myBallot = __ballot_sync(0xffffffffu, isFirst);
        if (tid == 0) sW0Cnt = __popc(myBallot);
    }
    __syncthreads();
    if (tid < 64) {
        const int w = tid >> 5;
        const int l = tid & 31;
        const int uSlot = (w == 0 ? 0 : sW0Cnt) + __popc(myBallot & ((1u << l) - 1u));
        if (tid == 32) sUniqCnt = sW0Cnt + __popc(myBallot);
        if (isFirst) {
            sUniqW[uSlot] = weights[myE] + static_cast<size_t>(colBase) * 128;
            sUniqSc[uSlot] = __ldg(&scalesPtrs[myE][sRowOff]) * 256.0f;
            sUniqMask[uSlot] = myMask;
        }
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col = colBase + hw;
    const int off = hl * 8;
    const int uniqCnt = sUniqCnt;

    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };

    float total[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) total[r] = 0.0f;

    for (int u = 0; u < uniqCnt; ++u) {
        const uint2 wb = __ldg(reinterpret_cast<const uint2 *>(sUniqW[u] + static_cast<size_t>(hw) * 128 + off));
        const half2 w0 = fp8H2(wb.x, 0), w1 = fp8H2(wb.x, 1);
        const half2 w2 = fp8H2(wb.y, 0), w3 = fp8H2(wb.y, 1);
        const float sc = sUniqSc[u];
        uint64_t mask = sUniqMask[u];
        while (mask) {
            const int t = __ffsll(mask) - 1;
            mask &= (mask - 1ULL);
            half2 acc2;
            if constexpr (std::is_same<InT, half>::value) {
                const uint4 aPacked = __ldg(reinterpret_cast<const uint4 *>(A + static_cast<size_t>(t) * 128 + off));
                const half2 ah0 = *reinterpret_cast<const half2 *>(&aPacked.x);
                const half2 ah1 = *reinterpret_cast<const half2 *>(&aPacked.y);
                const half2 ah2 = *reinterpret_cast<const half2 *>(&aPacked.z);
                const half2 ah3 = *reinterpret_cast<const half2 *>(&aPacked.w);
                acc2 = __hmul2(w0, ah0);
                acc2 = __hfma2(w1, ah1, acc2);
                acc2 = __hfma2(w2, ah2, acc2);
                acc2 = __hfma2(w3, ah3, acc2);
            } else {
                const float *ap = A + static_cast<size_t>(t) * 128 + off;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                acc2 = __hmul2(w0, __floats2half2_rn(a0.x, a0.y));
                acc2 = __hfma2(w1, __floats2half2_rn(a0.z, a0.w), acc2);
                acc2 = __hfma2(w2, __floats2half2_rn(a1.x, a1.y), acc2);
                acc2 = __hfma2(w3, __floats2half2_rn(a1.z, a1.w), acc2);
            }
            const float2 sf = __half22float2(acc2);
            const float contrib = (sf.x + sf.y) * sc * sScore[t];
            const int tok = t >> 3;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (tok == r) total[r] += contrib;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = total[r];
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (hl == 0) {
            const size_t outIdx = static_cast<size_t>(r) * hidden + col;
            C[outIdx] = __float2half_rn(v + __ldg(&sharedFp32[outIdx]));
        }
    }
}

// Half-warp (16 lanes x uint2 = 8 bytes/lane) + SMEM expert metadata + 8-way ILP for any small batch, topk=8, m=128.
template <typename InT = float>
__global__ __launch_bounds__(128, 8) void FastllmSm75SmallBatchTop8DownReduceAddSharedFp16HalfWarpKernel(
    const InT * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    const float * __restrict__ sharedFp32, half * __restrict__ C,
    const float * __restrict__ scores, int hidden) {
    __shared__ const uint8_t *sW[8];
    __shared__ float sSc[8];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const int taskBase = tok * 8;
    const int colBase = blockIdx.x * 8;
    const int sRowOff = colBase >> 7;
    if (tid < 8) {
        const int task = taskBase + tid;
        const int e = indices[task];
        if (e >= 0) {
            sW[tid] = weights[e] + static_cast<size_t>(colBase) * 128;
            sSc[tid] = __ldg(&scalesPtrs[e][sRowOff]) * (scores ? __ldg(&scores[task]) : 1.0f) * 256.0f;
        } else {
            sW[tid] = nullptr;
            sSc[tid] = 0.0f;
        }
    }
    __syncthreads();
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col = colBase + hw;
    const int off = hl * 8;
    auto ldW = [&](int s) -> uint2 {
        return sW[s] ? __ldg(reinterpret_cast<const uint2 *>(sW[s] + static_cast<size_t>(hw) * 128 + off))
                     : make_uint2(0, 0);
    };
    const uint2 wb0 = ldW(0), wb1 = ldW(1), wb2 = ldW(2), wb3 = ldW(3);
    const uint2 wb4 = ldW(4), wb5 = ldW(5), wb6 = ldW(6), wb7 = ldW(7);
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
    const InT *aBase = A + static_cast<size_t>(taskBase) * 128 + off;
    auto dot8 = [&](uint2 wb, int s) -> float {
        if (!sW[s]) return 0.0f;
        half2 acc2;
        if constexpr (std::is_same<InT, half>::value) {
            const uint4 aPacked = __ldg(reinterpret_cast<const uint4 *>(aBase + s * 128));
            const half2 ah0 = *reinterpret_cast<const half2 *>(&aPacked.x);
            const half2 ah1 = *reinterpret_cast<const half2 *>(&aPacked.y);
            const half2 ah2 = *reinterpret_cast<const half2 *>(&aPacked.z);
            const half2 ah3 = *reinterpret_cast<const half2 *>(&aPacked.w);
            acc2 = __hmul2(fp8H2(wb.x, 0), ah0);
            acc2 = __hfma2(fp8H2(wb.x, 1), ah1, acc2);
            acc2 = __hfma2(fp8H2(wb.y, 0), ah2, acc2);
            acc2 = __hfma2(fp8H2(wb.y, 1), ah3, acc2);
        } else {
            const float *ap = aBase + s * 128;
            const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
            const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
            acc2 = __hmul2(fp8H2(wb.x, 0), __floats2half2_rn(a0.x, a0.y));
            acc2 = __hfma2(fp8H2(wb.x, 1), __floats2half2_rn(a0.z, a0.w), acc2);
            acc2 = __hfma2(fp8H2(wb.y, 0), __floats2half2_rn(a1.x, a1.y), acc2);
            acc2 = __hfma2(fp8H2(wb.y, 1), __floats2half2_rn(a1.z, a1.w), acc2);
        }
        const float2 sf = __half22float2(acc2);
        return (sf.x + sf.y) * sSc[s];
    };
    float total = dot8(wb0, 0) + dot8(wb1, 1) + dot8(wb2, 2) + dot8(wb3, 3) +
                  dot8(wb4, 4) + dot8(wb5, 5) + dot8(wb6, 6) + dot8(wb7, 7);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, d);
    }
    if (hl == 0) {
        const size_t outIdx = static_cast<size_t>(tok) * hidden + col;
        C[outIdx] = __float2half_rn(total + __ldg(&sharedFp32[outIdx]));
    }
}

__global__ void FastllmSm75SmallBatchTopKDownReduceAddSharedFp16WarpKernel(
    const float * __restrict__ A, const int32_t * __restrict__ indices,
    uint8_t *const * __restrict__ weights, float *const * __restrict__ scalesPtrs,
    const float * __restrict__ sharedFp32, half * __restrict__ C,
    const float * __restrict__ scores, int batch, int topk, int m, int k) {
    const int tok = blockIdx.y;
    if (tok >= batch) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp;
    if (col >= k) return;

    const int scaleCols = m >> 7;
    const int sRowOff = (col >> 7) * scaleCols;
    float total = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int task = tok * topk + slot;
        const int expert = indices[task];
        if (expert < 0) continue;
        const uint8_t *wRow = weights[expert] + static_cast<size_t>(col) * m;
        const float *rScales = scalesPtrs[expert] + sRowOff;
        const float *inRow = A + static_cast<size_t>(task) * m;
        const float rScore = scores ? scores[task] : 1.0f;
        float acc = 0.0f;
        for (int blk = 0; blk < scaleCols; ++blk) {
            const int off = blk * 128 + lane * 4;
            const uint32_t wb = *reinterpret_cast<const uint32_t *>(wRow + off);
            const float4 a = *reinterpret_cast<const float4 *>(inRow + off);
            const float2 w0 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb & 0xFFFFu)));
            const float2 w1 = __half22float2(FastllmSm75SmallFp8PairUnscaled(static_cast<uint16_t>(wb >> 16)));
            acc += (a.x * w0.x + a.y * w0.y + a.z * w1.x + a.w * w1.y) * rScales[blk];
        }
        total += acc * rScore;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, off);
    }
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(tok) * k + col;
        C[idx] = __float2half_rn(total * 256.0f + sharedFp32[idx]);
    }
}
#endif

bool FastllmCudaSm75SmallBatchMoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if (input.dataType != FLOAT32 || sharedFp32.dataType != FLOAT32 ||
        input.dataDevice != CUDA || sharedFp32.dataDevice != CUDA ||
        !input.cudaData || !sharedFp32.cudaData ||
        indices.dataDevice != CUDA || indices.dataType != INT32 || !indices.cudaData ||
        scores.dataDevice != CUDA || scores.dataType != FLOAT32 || !scores.cudaData ||
        input.dims.size() != 2 || indices.dims.size() != 2 ||
        !weights || count < 4 || !weights[2] || !weights[3] ||
        weights[2]->dataType != FP8_E4M3 || weights[3]->dataType != FP8_E4M3) {
        return false;
    }
    const int rows = input.dims[0], hidden = input.dims[1], top = indices.dims[1];
    const int inter = weights[3]->dims[1];
    if (rows <= 0 || rows > 64 || top <= 0 || hidden <= 0 || inter <= 0 ||
        (hidden % 128) != 0 || (inter % 128) != 0 ||
        indices.dims[0] != rows || sharedFp32.Count(0) != uint64_t(rows) * hidden) {
        return false;
    }
    CudaIndexedMoeSlots slots{};
    if (!GetCudaIndexedMoeSlots(weights, count, slots)) return false;
    if (slots.gateBlockM != 128 || slots.gateBlockK != 128 ||
        slots.downBlockM != 128 || slots.downBlockK != 128) {
        return false;
    }
    static const bool useUnique = []() {
        const char *e = std::getenv("FASTLLM_SM75_UNIQUE_MOE_DECODE");
        return !(e && e[0] == '0');
    }();
    static const bool useUniqueDown = []() {
        const char *e = std::getenv("FASTLLM_SM75_UNIQUE_DOWN_DECODE");
        return !(e && e[0] == '0');
    }();
    static const bool useDecFp16Mid = []() {
        const char *e = std::getenv("FASTLLM_SM75_MOE_DEC_FP16_MID");
        return !(e && e[0] == '0');
    }();
    const bool useFp16Middle = useUnique && useUniqueDown &&
        hidden == 2048 && top == 8 && inter == 128 && (hidden % 8) == 0 &&
        rows >= 2 && rows <= 8 && (uintptr_t(input.cudaData) & 15) == 0;
    const bool useRow1Fp16Middle = useDecFp16Mid && !useFp16Middle &&
        rows == 1 && hidden == 2048 && top == 8 && inter == 128 &&
        (hidden % 8) == 0 && (uintptr_t(input.cudaData) & 15) == 0;
    middle.dataDevice = output.dataDevice = input.dataDevice;
    middle.dataDeviceIds = output.dataDeviceIds = input.dataDeviceIds;
    middle.dataType = (useFp16Middle || useRow1Fp16Middle) ? FLOAT16 : FLOAT32;
    middle.UpdateUnitSize();
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    middle.Resize({rows * top, inter});
    output.Resize(input.dims);
    middle.Allocate(false);
    output.Allocate(false);
    if (useFp16Middle) {
        if (rows <= 4) {
            FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel<4, half>
                <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.gate, slots.gateScales,
                    static_cast<half *>(middle.cudaData), rows, inter);
        } else if (rows <= 6) {
            FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel<6, half>
                <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.gate, slots.gateScales,
                    static_cast<half *>(middle.cudaData), rows, inter);
        } else {
            FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel<8, half>
                <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.gate, slots.gateScales,
                    static_cast<half *>(middle.cudaData), rows, inter);
        }
    } else if (hidden == 2048 && rows >= 2 && rows <= 8 && top == 8 && (uintptr_t(input.cudaData) & 15) == 0) {
        if (useUnique) {
            if (rows <= 4) {
                FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel<4, float>
                    <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                        static_cast<const float *>(input.cudaData),
                        static_cast<const int32_t *>(indices.cudaData),
                        slots.gate, slots.gateScales,
                        static_cast<float *>(middle.cudaData), rows, inter);
            } else {
                FastllmSm75SmallBatchTopKSwigluUnique2048Fp32Kernel<8, float>
                    <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                        static_cast<const float *>(input.cudaData),
                        static_cast<const int32_t *>(indices.cudaData),
                        slots.gate, slots.gateScales,
                        static_cast<float *>(middle.cudaData), rows, inter);
            }
        } else {
            FastllmSm75SmallBatchTopKSwigluHalfWarp2048Fp32Kernel
                <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.gate, slots.gateScales,
                    static_cast<float *>(middle.cudaData), rows, top, inter);
        }
    } else if (useRow1Fp16Middle) {
        FastllmSm75SmallBatchTopKSwigluHalfWarp2048Fp32Kernel<half>
            <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input.cudaData),
                static_cast<const int32_t *>(indices.cudaData),
                slots.gate, slots.gateScales,
                static_cast<half *>(middle.cudaData), rows, top, inter);
    } else if (hidden == 2048 && (uintptr_t(input.cudaData) & 15) == 0) {
        FastllmSm75SmallBatchTopKSwigluHalfWarp2048Fp32Kernel<float>
            <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input.cudaData),
                static_cast<const int32_t *>(indices.cudaData),
                slots.gate, slots.gateScales,
                static_cast<float *>(middle.cudaData), rows, top, inter);
    } else {
        FastllmSm75SmallBatchTopKSwigluWarpKernelFp32
            <<<dim3(inter / 4, rows * top), 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input.cudaData),
                static_cast<const int32_t *>(indices.cudaData),
                slots.gate, slots.gateScales,
                static_cast<float *>(middle.cudaData), rows, top, hidden, inter);
    }
    if (parallelLayer >= 0) {
        FastllmCudaGraphMarkParallelJoin(parallelLayer);
    }
    if (useFp16Middle) {
#define LAUNCH_SM75_DOWN_UNIQ_FP16(R) case R: \
        FastllmSm75SmallBatchTop8DownUniqueAddSharedFp16Kernel<R, half><<<dim3(hidden / 8, 1), 128, 0, cudaStreamPerThread>>>( \
            static_cast<const half *>(middle.cudaData), \
            static_cast<const int32_t *>(indices.cudaData), \
            slots.down, slots.downScales, \
            static_cast<const float *>(sharedFp32.cudaData), \
            static_cast<half *>(output.cudaData), \
            static_cast<const float *>(scores.cudaData), hidden); break
        switch (rows) {
            LAUNCH_SM75_DOWN_UNIQ_FP16(2); LAUNCH_SM75_DOWN_UNIQ_FP16(3); LAUNCH_SM75_DOWN_UNIQ_FP16(4);
            LAUNCH_SM75_DOWN_UNIQ_FP16(5); LAUNCH_SM75_DOWN_UNIQ_FP16(6); LAUNCH_SM75_DOWN_UNIQ_FP16(7);
            LAUNCH_SM75_DOWN_UNIQ_FP16(8);
        }
#undef LAUNCH_SM75_DOWN_UNIQ_FP16
    } else if (top == 8 && inter == 128 && (hidden % 8) == 0) {
        if (useUniqueDown && rows >= 2 && rows <= 8) {
#define LAUNCH_SM75_DOWN_UNIQ(R) case R: \
            FastllmSm75SmallBatchTop8DownUniqueAddSharedFp16Kernel<R, float><<<dim3(hidden / 8, 1), 128, 0, cudaStreamPerThread>>>( \
                static_cast<const float *>(middle.cudaData), \
                static_cast<const int32_t *>(indices.cudaData), \
                slots.down, slots.downScales, \
                static_cast<const float *>(sharedFp32.cudaData), \
                static_cast<half *>(output.cudaData), \
                static_cast<const float *>(scores.cudaData), hidden); break
            switch (rows) {
                LAUNCH_SM75_DOWN_UNIQ(2); LAUNCH_SM75_DOWN_UNIQ(3); LAUNCH_SM75_DOWN_UNIQ(4);
                LAUNCH_SM75_DOWN_UNIQ(5); LAUNCH_SM75_DOWN_UNIQ(6); LAUNCH_SM75_DOWN_UNIQ(7);
                LAUNCH_SM75_DOWN_UNIQ(8);
            }
#undef LAUNCH_SM75_DOWN_UNIQ
        } else if (useRow1Fp16Middle) {
            FastllmSm75SmallBatchTop8DownReduceAddSharedFp16HalfWarpKernel<half>
                <<<dim3(hidden / 8, rows), 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(middle.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.down, slots.downScales,
                    static_cast<const float *>(sharedFp32.cudaData),
                    static_cast<half *>(output.cudaData),
                    static_cast<const float *>(scores.cudaData), hidden);
        } else {
            FastllmSm75SmallBatchTop8DownReduceAddSharedFp16HalfWarpKernel<float>
                <<<dim3(hidden / 8, rows), 128, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(middle.cudaData),
                    static_cast<const int32_t *>(indices.cudaData),
                    slots.down, slots.downScales,
                    static_cast<const float *>(sharedFp32.cudaData),
                    static_cast<half *>(output.cudaData),
                    static_cast<const float *>(scores.cudaData), hidden);
        }
    } else {
        FastllmSm75SmallBatchTopKDownReduceAddSharedFp16WarpKernel
            <<<dim3(hidden / 4, rows), 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(middle.cudaData),
                static_cast<const int32_t *>(indices.cudaData),
                slots.down, slots.downScales,
                static_cast<const float *>(sharedFp32.cudaData),
                static_cast<half *>(output.cudaData),
                static_cast<const float *>(scores.cudaData), rows, top, inter, hidden);
    }
    return true;
#endif
}

bool FastllmCudaSm75SmallBatchMoeAddSharedFp16(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count) {
    return FastllmCudaSm75SmallBatchMoeAddSharedFp16WithJoin(
        input, indices, scores, sharedFp32, middle, output, weights, count, -1);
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
    if (hidden == 2048 && top == 8 && (inter == 256 || inter == 512) &&
        slots.gateBlockM == 128 && slots.gateBlockK == 128 && slots.downBlockM == 128 && slots.downBlockK == 128 &&
        FastllmCudaRuntimeArch() == 120) {
        auto gateUp = inter == 256 ? FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<float, 256, true> :
                                     FastllmGemvTypedFP8E4M3TopKSwigluIndexedWarpKernel<float, 512, true>;
        auto down = inter == 256 ? FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<float, 256, true> :
                                   FastllmGemvTypedFP8E4M3TopKDownReduceIndexedWarpKernel<float, 512, true>;
        gateUp<<<dim3(inter / 8, rows * top), 256, 0, cudaStreamPerThread>>>(x, ids, slots.gate, slots.gateScales, mid);
        down<<<dim3(hidden / 8, rows), 256, 0, cudaStreamPerThread>>>(mid, ids, slots.down, slots.downScales, out, mix);
        return true;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (FastllmCudaRuntimeArch() == 75 &&
        slots.gateBlockM == 128 && slots.gateBlockK == 128 &&
        slots.downBlockM == 128 && slots.downBlockK == 128 &&
        (hidden % 128) == 0 && (inter % 128) == 0 && (inter % 4) == 0 && (hidden % 4) == 0) {
        static std::atomic<bool> loggedWarp{false};
        if (!loggedWarp.exchange(true)) {
            printf("[Sm75DecodeMoe] warpFp32 active (rows=%d top=%d hidden=%d inter=%d)\n",
                   rows, top, hidden, inter);
            fflush(stdout);
        }
        if (hidden == 2048 && (uintptr_t(x) & 15) == 0) {
            FastllmSm75SmallBatchTopKSwigluHalfWarp2048Fp32Kernel
                <<<dim3(inter / 4, rows * top), 64, 0, cudaStreamPerThread>>>(
                    x, ids, slots.gate, slots.gateScales, mid, rows, top, inter);
        } else {
            FastllmSm75SmallBatchTopKSwigluWarpKernelFp32
                <<<dim3(inter / 4, rows * top), 128, 0, cudaStreamPerThread>>>(
                    x, ids, slots.gate, slots.gateScales, mid, rows, top, hidden, inter);
        }
        FastllmSm75SmallBatchTopKDownReduceWarpKernelFp32
            <<<dim3(hidden / 4, rows), 128, 0, cudaStreamPerThread>>>(
                mid, ids, slots.down, slots.downScales, out, mix, rows, top, inter, hidden);
        return true;
    }
#endif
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

extern void FastllmCudaFireQwen4MidHalfHook();

namespace {
__device__ __forceinline__ uint32_t Sm75Fp8x2ToF16x2_4Insn(uint32_t packed, uint32_t prmtSel) {
    uint32_t x, m, out;
    asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(x) : "r"(packed), "r"(prmtSel)); // 0x1404 or 0x3424
    m = (x >> 1) & 0x3f803f80u;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(out) : "r"(x), "n"(0x80008000u), "r"(m));
    return out;
}

__device__ __forceinline__ uint4 Sm75PackFp8ForLdmatrix(uint4 raw) {
    return make_uint4(
        __byte_perm(raw.x, raw.z, 0x5410u),
        __byte_perm(raw.x, raw.z, 0x7632u),
        __byte_perm(raw.y, raw.w, 0x5410u),
        __byte_perm(raw.y, raw.w, 0x7632u));
}

__device__ __forceinline__ uint4 Sm75LdCsU4(const void *p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void Sm75RedAddHalf2(half *ptr, half2 val) {
    const uint32_t bits = *reinterpret_cast<const uint32_t *>(&val);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(bits));
}

// M12C-1: Parallel 256-thread scan building triple BM=128 (mLen>64) + BM=64 (32<mLen<=64) + BM=32 (1<=mLen<=32)
// Packs 128-tiles at [0..tot128) and 64-tiles at [tot128..tot128+tot64) in blockExperts64/Starts64/Lens64.
__global__ void Sm75MoeBuildTilesTripleKernel(
        const int32_t * __restrict__ expertCounts,
        int32_t * __restrict__ expertTaskStarts,
        int32_t * __restrict__ expertCursors,
        int32_t * __restrict__ tileExpertsBig,
        int32_t * __restrict__ tileStartsBig,
        int32_t * __restrict__ tileLensBig,
        int32_t * __restrict__ tileExperts32,
        int32_t * __restrict__ tileStarts32,
        int32_t * __restrict__ tileLens32,
        int32_t * __restrict__ numBlocksQuad, // [0]=tot128, [1]=tot64, [2]=tot32, [3]=tot128+tot64
        int32_t * __restrict__ workCounters,  // [0]=gu128, [1]=gu64, [2]=gu32, [3]=down
        int experts, int maxTilesBig, int maxTiles32, int numWorkCounters) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < experts) ? expertCounts[tid] : 0;
    const int full128 = c >> 7;
    const int rem = c & 127;
    const int n128 = full128 + (rem > 64 ? 1 : 0);
    const int n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;

    int cScan = c, t128Scan = n128, t64Scan = n64, t32Scan = n32;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, cScan, off);
        int v128 = __shfl_up_sync(0xffffffffu, t128Scan, off);
        int v64 = __shfl_up_sync(0xffffffffu, t64Scan, off);
        int v32 = __shfl_up_sync(0xffffffffu, t32Scan, off);
        if (lane >= off) { cScan += vc; t128Scan += v128; t64Scan += v64; t32Scan += v32; }
    }
    __shared__ int sWarpC[8], sWarp128[8], sWarp64[8], sWarp32[8];
    if (lane == 31) { sWarpC[warp] = cScan; sWarp128[warp] = t128Scan; sWarp64[warp] = t64Scan; sWarp32[warp] = t32Scan; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? sWarpC[lane] : 0;
        int w128 = (lane < 8) ? sWarp128[lane] : 0;
        int w64 = (lane < 8) ? sWarp64[lane] : 0;
        int w32 = (lane < 8) ? sWarp32[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, wc, off);
            int v128 = __shfl_up_sync(0xffffffffu, w128, off);
            int v64 = __shfl_up_sync(0xffffffffu, w64, off);
            int v32 = __shfl_up_sync(0xffffffffu, w32, off);
            if (lane >= off) { wc += vc; w128 += v128; w64 += v64; w32 += v32; }
        }
        if (lane < 8) { sWarpC[lane] = wc; sWarp128[lane] = w128; sWarp64[lane] = w64; sWarp32[lane] = w32; }
    }
    __syncthreads();
    const int tot128 = sWarp128[7];
    const int taskStart = ((warp > 0) ? sWarpC[warp - 1] : 0) + cScan - c;
    const int st128 = ((warp > 0) ? sWarp128[warp - 1] : 0) + t128Scan - n128;
    const int st64 = tot128 + ((warp > 0) ? sWarp64[warp - 1] : 0) + t64Scan - n64;
    const int st32 = ((warp > 0) ? sWarp32[warp - 1] : 0) + t32Scan - n32;
    if (tid < experts) {
        expertTaskStarts[tid] = taskStart;
        expertCursors[tid] = 0;
        for (int b = 0; b < n128; ++b) {
            const int idx = st128 + b;
            if (idx < maxTilesBig) {
                tileExpertsBig[idx] = tid;
                tileStartsBig[idx] = taskStart + b * 128;
                tileLensBig[idx] = min(128, c - b * 128);
            }
        }
        if (n64 && st64 < maxTilesBig) {
            tileExpertsBig[st64] = tid;
            tileStartsBig[st64] = taskStart + full128 * 128;
            tileLensBig[st64] = rem;
        }
        if (n32 && st32 < maxTiles32) {
            tileExperts32[st32] = tid;
            tileStarts32[st32] = taskStart + full128 * 128;
            tileLens32[st32] = rem;
        }
    }
    if (tid == 0) {
        numBlocksQuad[0] = tot128;
        numBlocksQuad[1] = sWarp64[7];
        numBlocksQuad[2] = sWarp32[7];
        numBlocksQuad[3] = tot128 + sWarp64[7];
    }
    if (tid < numWorkCounters) workCounters[tid] = 0;
}

// M12C-1 / Wave 2a-clean: Exact 32,768 B SMEM GateUp+SwiGLU (unlocks 64 KiB L1 carveout=0 at 1 CTA/SM, or 2 CTAs/SM at carveout=100).
// Template PrefetchA optionally overlaps both random-row A global loads behind MMA.
template <bool PrefetchA = true>
__global__ __launch_bounds__(256, 2) void Sm75W8A16GateUpSwigluPersistent128x128Kernel(
        const half * __restrict__ A,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts,
        const int32_t * __restrict__ tileStarts,
        const int32_t * __restrict__ tileLens,
        const int32_t * __restrict__ totalTilesPtr,
        int32_t * __restrict__ workCounter,
        int K, int topk, int scaleCols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int totalTiles = *totalTilesPtr;
    if (totalTiles <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1; // 0..3 (32 rows each -> 128 rows total!)
    const int warpN = warp & 1;  // 0..1 (64 gate + 64 up cols each -> 128G + 128U!)

    __shared__ __align__(16) half sA[2][128][32];     // 16,384 B double-buffered
    __shared__ __align__(16) uint8_t sB[2][256][32];  // 16,384 B double-buffered raw FP8 -> EXACT 32,768 B = 2 CTAs/SM!

    const int ldRowA0 = tid >> 2;        // 0..63
    const int ldRowA1 = ldRowA0 + 64;    // 64..127
    const int ldColC = tid & 3;          // 0..3
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);

    const int bRow = tid >> 1;           // 0..127
    const int bC16 = tid & 1;            // 0..1
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK128 = K >> 7;
    int32_t *sTileIdxPtr = reinterpret_cast<int32_t *>(&sA[0][0][0]);

    while (true) {
        if (tid == 0) *sTileIdxPtr = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = *sTileIdxPtr;
        __syncthreads();
        if (tileIdx >= totalTiles) break;

        const int expert = tileExperts[tileIdx];
        const int mBase = tileStarts[tileIdx];
        const int mLen = tileLens[tileIdx];

        const size_t bUpStride = size_t(128) * K;
        const uint8_t *bGate = bPtrs[expert];
        const float *sGate = bScalePtrs[expert];

        const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
        const int aRow1 = (ldRowA1 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA1]) / topk) : -1;
        const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
        const half *aPtr1 = (aRow1 >= 0) ? (A + size_t(aRow1) * K) : nullptr;
        const uint8_t *bGateRow = bGate + size_t(bRow) * K + bC16 * 16;

        *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&sA[0][ldRowA1][ldSwizA * 8]) =
            aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
        *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow + bUpStride));
        __syncthreads();

        uint32_t totG[2][8][2] = {};
        uint32_t totU[2][8][2] = {};
        int stage = 0;

        for (int kg = 0; kg < numK128; ++kg) {
            const half2 hScG = __float2half2_rn(__ldg(&sGate[kg]) * 512.0f);
            const half2 hScU = __float2half2_rn(__ldg(&sGate[scaleCols + kg]) * 512.0f);
            const uint32_t scGBits = *reinterpret_cast<const uint32_t *>(&hScG);
            const uint32_t scUBits = *reinterpret_cast<const uint32_t *>(&hScU);
#pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const int kNext = kg * 128 + ks * 32 + 32;
                const bool hasNext = (kNext < K);
                const int nxt = stage ^ 1;
                uint4 pB, pA;
                if (hasNext) {
                    pB = Sm75LdCsU4(bGateRow + kNext);
                    if constexpr (PrefetchA) {
                        pA = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                    }
                }

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM * 32 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][0]) : "r"(scGBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][1]) : "r"(scGBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][2]) : "r"(scGBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][3]) : "r"(scGBits));
                    }
#pragma unroll
                    for (int ng = 0; ng < 2; ++ng) {
                        const int ldBRow = warpN * 64 + ng * 32 + lane;
                        const int bSwKh = kh ^ ((ldBRow >> 2) & 1);
                        unsigned rawW[4];
                        const uint32_t addrG = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow][bSwKh * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                     : "r"(addrG));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t bg0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                            const uint32_t bg1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
                            const int nIdx = ng * 4 + wn;
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(totG[wm][nIdx][0]), "+r"(totG[wm][nIdx][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bg0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bg1));
                            }
                        }
                    }
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM * 32 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][0]) : "r"(scUBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][1]) : "r"(scUBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][2]) : "r"(scUBits));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][3]) : "r"(scUBits));
                    }
#pragma unroll
                    for (int ng = 0; ng < 2; ++ng) {
                        const int ldBRow = warpN * 64 + ng * 32 + lane;
                        const int bSwKh = kh ^ ((ldBRow >> 2) & 1);
                        unsigned rawW[4];
                        const uint32_t addrU = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][128 + ldBRow][bSwKh * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                     : "r"(addrU));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t bu0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                            const uint32_t bu1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
                            const int nIdx = ng * 4 + wn;
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(totU[wm][nIdx][0]), "+r"(totU[wm][nIdx][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bu0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bu1));
                            }
                        }
                    }
                    if (kh == 0 && hasNext) {
                        *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(pB);
                        if constexpr (PrefetchA) {
                            *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                            pA = aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                        }
                        pB = Sm75LdCsU4(bGateRow + bUpStride + kNext);
                    }
                }

                if (hasNext) {
                    *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(pB);
                    if constexpr (PrefetchA) {
                        *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                    } else {
                        *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) =
                            aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) =
                            aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                    }
                    __syncthreads();
                    stage = nxt;
                }
            }
        }

        auto swiglu = [](float g, float u) {
            g *= 0.5f;
            u *= 0.5f;
            return (g * __frcp_rn(1.0f + __expf(-g))) * u;
        };
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warpM * 32 + wm * 16 + gRow;
            const int r1 = r0 + 8;
#pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                const int col = warpN * 64 + wn * 8 + gPair;
                if (r0 < mLen) {
                    const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][0]));
                    const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][0]));
                    *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) = __floats2half2_rn(
                        swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                }
                if (r1 < mLen) {
                    const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][1]));
                    const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][1]));
                    *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) = __floats2half2_rn(
                        swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Wave 3B: Unified 1-Queue Persistent SM75 W8A16 GateUp+SwiGLU (n128 -> n64 -> n32 LPT order!).
// Eliminates 160 wave-tail drains & 160 kernel launches per 8K chunk, 0-BC sA swizzle (row>>1)&3,
// ld.global.cs weights across all 3 tile sizes, and __launch_bounds__(256, 1) (0 register spills on 1-CTA/SM 64 KiB L1!).
template <bool PrefetchA = true, bool KeepARaw = false>
__global__ __launch_bounds__(256, 1) void Sm75W8A16GateUpSwigluUnifiedKernel(
        const half * __restrict__ A,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksQuad, // [0]=n128, [1]=n64, [2]=n32
        int32_t * __restrict__ workCounter,
        int K, int topk, int scaleCols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int n128 = numBlocksQuad[0];
    const int n64 = numBlocksQuad[1];
    const int n32 = numBlocksQuad[2];
    const int nBig = n128 + n64;
    const int totalTiles = nBig + n32;
    if (totalTiles <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int warpM4 = warp >> 1; // 0..3 (for n128: 4x2 warps)
    const int warpN2 = warp & 1;  // 0..1
    const int warpM2 = warp >> 2; // 0..1 (for n64: 2x4 warps; for n32: 0=Gate, 1=Up)
    const int warpN4 = warp & 3;  // 0..3

    __shared__ __align__(16) half sA[2][128][32];     // 16,384 B double-buffered
    __shared__ __align__(16) uint8_t sB[2][256][32];  // 16,384 B double-buffered -> EXACT 32,768 B (64 KiB L1!)

    const int ldRowA0 = tid >> 2;        // 0..63
    const int ldRowA1 = ldRowA0 + 64;    // 64..127
    const int ldColC = tid & 3;          // 0..3
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);

    const int bRow = tid >> 1;           // 0..127
    const int bC16 = tid & 1;            // 0..1
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal4 = warpN4 * 32 + lane;
    const int ldBSwizBit4 = (ldBRowLocal4 >> 2) & 1;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK128 = K >> 7;
    int32_t *sTileIdxPtr = reinterpret_cast<int32_t *>(&sA[0][0][0]);

    auto swiglu = [](float g, float u) {
        g *= 0.5f;
        u *= 0.5f;
        return (g * __frcp_rn(1.0f + __expf(-g))) * u;
    };

    while (true) {
        if (tid == 0) *sTileIdxPtr = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = *sTileIdxPtr;
        __syncthreads();
        if (tileIdx >= totalTiles) break;

        int expert, mBase, mLen;
        if (tileIdx < nBig) {
            expert = tileExpertsBig[tileIdx];
            mBase = tileStartsBig[tileIdx];
            mLen = tileLensBig[tileIdx];
        } else {
            const int i32 = tileIdx - nBig;
            expert = tileExperts32[i32];
            mBase = tileStarts32[i32];
            mLen = tileLens32[i32];
        }

        const size_t bUpStride = size_t(128) * K;
        const uint8_t *bGate = bPtrs[expert];
        const float *sGate = bScalePtrs[expert];
        const uint8_t *bGateRow = bGate + size_t(bRow) * K + bC16 * 16;

        if (mLen > 64) {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const int aRow1 = (ldRowA1 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA1]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            const half *aPtr1 = (aRow1 >= 0) ? (A + size_t(aRow1) * K) : nullptr;

            *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sA[0][ldRowA1][ldSwizA * 8]) =
                aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
            *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow + bUpStride));
            __syncthreads();

            uint32_t totG[2][8][2] = {};
            uint32_t totU[2][8][2] = {};
            int stage = 0;

            for (int kg = 0; kg < numK128; ++kg) {
                const half2 hScG = __float2half2_rn(__ldg(&sGate[kg]) * 512.0f);
                const half2 hScU = __float2half2_rn(__ldg(&sGate[scaleCols + kg]) * 512.0f);
                const uint32_t scGBits = *reinterpret_cast<const uint32_t *>(&hScG);
                const uint32_t scUBits = *reinterpret_cast<const uint32_t *>(&hScU);
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    const int kNext = kg * 128 + ks * 32 + 32;
                    const bool hasNext = (kNext < K);
                    const int nxt = stage ^ 1;
                    uint4 pB, pA;
                    if (hasNext) {
                        pB = Sm75LdCsU4(bGateRow + kNext);
                        if constexpr (PrefetchA) {
                            pA = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                        }
                    }

#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aRaw[2][4];
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM4 * 32 + wm * 16 + rA;
                            const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aRaw[wm][0]), "=r"(aRaw[wm][1]), "=r"(aRaw[wm][2]), "=r"(aRaw[wm][3])
                                         : "r"(addr));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][0]) : "r"(aRaw[wm][0]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][1]) : "r"(aRaw[wm][1]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][2]) : "r"(aRaw[wm][2]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][3]) : "r"(aRaw[wm][3]), "r"(scGBits));
                        }
#pragma unroll
                        for (int ng = 0; ng < 2; ++ng) {
                            const int ldBRow = warpN2 * 64 + ng * 32 + lane;
                            const int bSwKh = kh ^ ((ldBRow >> 2) & 1);
                            unsigned rawW[4];
                            const uint32_t addrG = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow][bSwKh * 16]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                         : "r"(addrG));
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const uint32_t bg0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                                const uint32_t bg1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
                                const int nIdx = ng * 4 + wn;
#pragma unroll
                                for (int wm = 0; wm < 2; ++wm) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                        : "+r"(totG[wm][nIdx][0]), "+r"(totG[wm][nIdx][1])
                                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bg0),
                                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bg1));
                                }
                            }
                        }
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            if constexpr (KeepARaw) {
                                asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][0]) : "r"(aRaw[wm][0]), "r"(scUBits));
                                asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][1]) : "r"(aRaw[wm][1]), "r"(scUBits));
                                asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][2]) : "r"(aRaw[wm][2]), "r"(scUBits));
                                asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aF[wm][3]) : "r"(aRaw[wm][3]), "r"(scUBits));
                            } else {
                                const int row = warpM4 * 32 + wm * 16 + rA;
                                const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                             : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                             : "r"(addr));
                                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][0]) : "r"(scUBits));
                                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][1]) : "r"(scUBits));
                                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][2]) : "r"(scUBits));
                                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][3]) : "r"(scUBits));
                            }
                        }
#pragma unroll
                        for (int ng = 0; ng < 2; ++ng) {
                            const int ldBRow = warpN2 * 64 + ng * 32 + lane;
                            const int bSwKh = kh ^ ((ldBRow >> 2) & 1);
                            unsigned rawW[4];
                            const uint32_t addrU = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][128 + ldBRow][bSwKh * 16]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                         : "r"(addrU));
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const uint32_t bu0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                                const uint32_t bu1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
                                const int nIdx = ng * 4 + wn;
#pragma unroll
                                for (int wm = 0; wm < 2; ++wm) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                        : "+r"(totU[wm][nIdx][0]), "+r"(totU[wm][nIdx][1])
                                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bu0),
                                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bu1));
                                }
                            }
                        }
                        if (kh == 0 && hasNext) {
                            *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(pB);
                            if constexpr (PrefetchA) {
                                *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                                pA = aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                            }
                            pB = Sm75LdCsU4(bGateRow + bUpStride + kNext);
                        }
                    }

                    if (hasNext) {
                        *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(pB);
                        if constexpr (PrefetchA) {
                            *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                        } else {
                            *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) =
                                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                            *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) =
                                aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                        }
                        __syncthreads();
                        stage = nxt;
                    }
                }
            }

#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = warpM4 * 32 + wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    const int col = warpN2 * 64 + wn * 8 + gPair;
                    if (r0 < mLen) {
                        const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][0]));
                        const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][0]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) = __floats2half2_rn(
                            swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                    }
                    if (r1 < mLen) {
                        const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][1]));
                        const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][1]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) = __floats2half2_rn(
                            swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                    }
                }
            }
            __syncthreads();
        } else if (mLen > 32) {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;

            *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
            *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow + bUpStride));
            __syncthreads();

            uint32_t totG[2][4][2] = {};
            uint32_t totU[2][4][2] = {};
            int stage = 0;

            for (int kg = 0; kg < numK128; ++kg) {
                const half2 hScG = __float2half2_rn(__ldg(&sGate[kg]) * 512.0f);
                const half2 hScU = __float2half2_rn(__ldg(&sGate[scaleCols + kg]) * 512.0f);
                const uint32_t scGBits = *reinterpret_cast<const uint32_t *>(&hScG);
                const uint32_t scUBits = *reinterpret_cast<const uint32_t *>(&hScU);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kNext = kg * 128 + ks * 32 + 32;
                    const bool hasNext = (kNext < K);
                    uint4 aP, rawBG, rawBU;
                    if (hasNext) {
                        aP = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                        rawBG = Sm75LdCsU4(bGateRow + kNext);
                        rawBU = Sm75LdCsU4(bGateRow + bUpStride + kNext);
                    }
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aRaw[2][4], aG[2][4], aU[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM2 * 32 + wm * 16 + rA;
                            const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aRaw[wm][0]), "=r"(aRaw[wm][1]), "=r"(aRaw[wm][2]), "=r"(aRaw[wm][3])
                                         : "r"(addr));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aG[wm][0]) : "r"(aRaw[wm][0]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aG[wm][1]) : "r"(aRaw[wm][1]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aG[wm][2]) : "r"(aRaw[wm][2]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aG[wm][3]) : "r"(aRaw[wm][3]), "r"(scGBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aU[wm][0]) : "r"(aRaw[wm][0]), "r"(scUBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aU[wm][1]) : "r"(aRaw[wm][1]), "r"(scUBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aU[wm][2]) : "r"(aRaw[wm][2]), "r"(scUBits));
                            asm("mul.f16x2 %0, %1, %2;\n" : "=r"(aU[wm][3]) : "r"(aRaw[wm][3]), "r"(scUBits));
                        }
                        const int bSwKh = kh ^ ldBSwizBit4;
                        unsigned rawG[4], rawU[4];
                        {
                            const uint32_t addrG = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRowLocal4][bSwKh * 16]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(rawG[0]), "=r"(rawG[1]), "=r"(rawG[2]), "=r"(rawG[3])
                                         : "r"(addrG));
                            const uint32_t addrU = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][128 + ldBRowLocal4][bSwKh * 16]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(rawU[0]), "=r"(rawU[1]), "=r"(rawU[2]), "=r"(rawU[3])
                                         : "r"(addrU));
                        }
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t bg0 = Sm75Fp8x2ToF16x2_4Insn(rawG[wn], 0x1404u);
                            const uint32_t bg1 = Sm75Fp8x2ToF16x2_4Insn(rawG[wn], 0x3424u);
                            const uint32_t bu0 = Sm75Fp8x2ToF16x2_4Insn(rawU[wn], 0x1404u);
                            const uint32_t bu1 = Sm75Fp8x2ToF16x2_4Insn(rawU[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(totG[wm][wn][0]), "+r"(totG[wm][wn][1])
                                    : "r"(aG[wm][0]), "r"(aG[wm][1]), "r"(bg0),
                                      "r"(aG[wm][2]), "r"(aG[wm][3]), "r"(bg1));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(totU[wm][wn][0]), "+r"(totU[wm][wn][1])
                                    : "r"(aU[wm][0]), "r"(aU[wm][1]), "r"(bu0),
                                      "r"(aU[wm][2]), "r"(aU[wm][3]), "r"(bu1));
                            }
                        }
                    }
                    if (hasNext) {
                        const int nxt = stage ^ 1;
                        *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = aP;
                        *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBG);
                        *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBU);
                        __syncthreads();
                        stage = nxt;
                    }
                }
            }

#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = warpM2 * 32 + wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int col = warpN4 * 32 + wn * 8 + gPair;
                    if (r0 < mLen) {
                        const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][0]));
                        const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][0]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) = __floats2half2_rn(
                            swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                    }
                    if (r1 < mLen) {
                        const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][1]));
                        const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][1]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) = __floats2half2_rn(
                            swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                    }
                }
            }
            __syncthreads();
        } else {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            const int bOffM = warpM2 * 128;

            if (ldRowA0 < 32) {
                *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                    aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            }
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
            *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow + bUpStride));
            __syncthreads();

            uint32_t tot[2][4][2] = {};
            int stage = 0;

            for (int kg = 0; kg < numK128; ++kg) {
                const half2 hSc = __float2half2_rn(__ldg(warpM2 == 0 ? &sGate[kg] : &sGate[scaleCols + kg]) * 512.0f);
                const uint32_t scBits = *reinterpret_cast<const uint32_t *>(&hSc);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kNext = kg * 128 + ks * 32 + 32;
                    const bool hasNext = (kNext < K);
                    uint4 aP = make_uint4(0, 0, 0, 0), rawBG, rawBU;
                    if (hasNext) {
                        if (aPtr0) aP = __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8));
                        rawBG = Sm75LdCsU4(bGateRow + kNext);
                        rawBU = Sm75LdCsU4(bGateRow + bUpStride + kNext);
                    }
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = wm * 16 + rA;
                            const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][0]) : "r"(scBits));
                            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][1]) : "r"(scBits));
                            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][2]) : "r"(scBits));
                            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(aF[wm][3]) : "r"(scBits));
                        }
                        const int bSwKh = kh ^ ldBSwizBit4;
                        unsigned rawW[4];
                        const uint32_t addrW = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][bOffM + ldBRowLocal4][bSwKh * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                     : "r"(addrW));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t bw0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                            const uint32_t bw1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(tot[wm][wn][0]), "+r"(tot[wm][wn][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bw0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bw1));
                            }
                        }
                    }
                    if (hasNext) {
                        const int nxt = stage ^ 1;
                        if (ldRowA0 < 32) *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = aP;
                        *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBG);
                        *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBU);
                        __syncthreads();
                        stage = nxt;
                    }
                }
            }
            __syncthreads();
            half *sUpStage = reinterpret_cast<half *>(&sB[0][0][0]);
            if (warpM2 == 1) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        *reinterpret_cast<uint32_t *>(&sUpStage[r0 * 128 + col]) = tot[wm][wn][0];
                        *reinterpret_cast<uint32_t *>(&sUpStage[r1 * 128 + col]) = tot[wm][wn][1];
                    }
                }
            }
            __syncthreads();
            if (warpM2 == 0) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow;
                    const int r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        if (r0 < mLen) {
                            const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&tot[wm][wn][0]));
                            const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&sUpStage[r0 * 128 + col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                                __floats2half2_rn(swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                        }
                        if (r1 < mLen) {
                            const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&tot[wm][wn][1]));
                            const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&sUpStage[r1 * 128 + col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                                __floats2half2_rn(swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

// M12C-1 / Wave 2a-clean: Single-Pass Persistent SM75 W8A16 Down (BM=64, 2 CTAs/SM = 16 warps/SM)
// with pinned sA[64][128], fire-and-forget red.global.add.noftz.f16x2, AND inter-nTile sB prefetch!
__global__ __launch_bounds__(256, 2) void Sm75W8A16DownDirectHalf2AtomicKernel(
        const half * __restrict__ actSorted,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outHalf, // [batch, hidden] pre-filled with sharedOutput or 0
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksQuad, // [2]=n32, [3]=nBig (tot128+tot64)
        int32_t * __restrict__ workCounter,
        const float * __restrict__ routeScores,
        int hidden, int topk, int nTileStart, int nTileEnd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int n128 = numBlocksQuad[0];
    const int n64 = numBlocksQuad[1];
    const int n32 = numBlocksQuad[2];
    const int nBigSub = 2 * n128 + n64;
    const int totalTiles = nBigSub + n32;
    const int numNTiles = hidden >> 7;
    const int nBegin = max(0, nTileStart);
    const int nStop = min(numNTiles, nTileEnd);
    if (totalTiles <= 0 || nBegin >= nStop) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2;
    const int warpN = warp & 3;

    __shared__ __align__(16) half sA[64][128];     // 16 KiB (pinned for ALL nTiles in band!)
    __shared__ __align__(16) uint8_t sB[2][128][32]; // 8 KiB
    __shared__ float sScore[64];                   // 256 B
    __shared__ int32_t sTokRow[64];                // 256 B
    __shared__ int32_t sTileIdx;

    const int bRow = tid >> 1;
    const int bC16 = tid & 1;
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);
    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal = warpN * 32 + lane;
    const int ldBSwizBit = (ldBRowLocal >> 2) & 1;
    const int ldBRow16 = warp * 16 + (lane & 15);
    const int ldBSwiz16 = (ldBRow16 >> 2) & 1;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        int expert, curBase, curM;
        if (tileIdx < 2 * n128) {
            const int t = tileIdx >> 1;
            const int sub = (tileIdx & 1) * 64;
            expert = tileExpertsBig[t];
            curBase = tileStartsBig[t] + sub;
            curM = min(64, tileLensBig[t] - sub);
        } else if (tileIdx < nBigSub) {
            const int t = n128 + (tileIdx - 2 * n128);
            expert = tileExpertsBig[t];
            curBase = tileStartsBig[t];
            curM = tileLensBig[t];
        } else {
            const int i32 = tileIdx - nBigSub;
            expert = tileExperts32[i32];
            curBase = tileStarts32[i32];
            curM = tileLens32[i32];
        }
        const uint8_t *wExp = bPtrs[expert];
        const float *scExp = bScalePtrs[expert];

        {
            if (tid < 64) {
                if (tid < curM) {
                    const int taskId = sortedTaskIds[curBase + tid];
                    sTokRow[tid] = taskId / topk;
                    sScore[tid] = __ldg(&routeScores[taskId]);
                } else {
                    sTokRow[tid] = -1;
                    sScore[tid] = 0.0f;
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int i = tid + s * 256;
                const int r = i >> 4;
                const int c8 = i & 15;
                const int cSwiz = (c8 & 12) | ((c8 & 3) ^ (r & 3));
                uint4 v = (r < curM) ? Sm75LdCsU4(actSorted + size_t(curBase + r) * 128 + c8 * 8) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sA[r][cSwiz * 8]) = v;
            }
            const uint8_t *bInitPtr = wExp + size_t(nBegin * 128 + bRow) * 128 + bC16 * 16;
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bInitPtr));
            __syncthreads();

            int stage = 0;
            for (int nTile = nBegin; nTile < nStop; ++nTile) {
                const int nBase = nTile * 128;
                const float bScale = __ldg(&scExp[nTile]) * 256.0f;
                const uint8_t *bRowPtr = wExp + size_t(nBase + bRow) * 128 + bC16 * 16;
                const bool hasNextTile = (nTile + 1 < nStop);
                const uint8_t *bNextTilePtr = hasNextTile ? (wExp + size_t((nTile + 1) * 128 + bRow) * 128 + bC16 * 16) : nullptr;

                uint32_t total[2][4][2] = {};
                if (curM <= 32) {
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const bool hasNextK = (ks < 3);
                        const bool doPrefetch = hasNextK || hasNextTile;
                        uint4 rawBP;
                        if (doPrefetch) rawBP = Sm75LdCsU4(hasNextK ? (bRowPtr + (ks + 1) * 32) : bNextTilePtr);
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            unsigned aF[2][4];
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                const int row = wm * 16 + rA;
                                const int cChunk = ks * 4 + ((kh * 2 + cABit) ^ (row & 3));
                                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                             : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                             : "r"(addr));
                            }
                            unsigned rawB[2];
                            const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow16][(kh ^ ldBSwiz16) * 16]));
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                         : "=r"(rawB[0]), "=r"(rawB[1])
                                         : "r"(addrB));
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                                const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                                for (int wm = 0; wm < 2; ++wm) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                        : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                                }
                            }
                        }
                        if (doPrefetch) {
                            const int nxt = stage ^ 1;
                            *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                            if (hasNextK) {
                                __syncthreads();
                                stage = nxt;
                            }
                        }
                    }
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int r0 = wm * 16 + gRow;
                        const int r1 = r0 + 8;
                        if (r0 < curM) {
                            const float sc0 = sScore[r0] * bScale;
                            half *out0 = outHalf + size_t(sTokRow[r0]) * hidden + nBase + warp * 16 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                                Sm75RedAddHalf2(out0 + wn * 8, __floats2half2_rn(v0.x * sc0, v0.y * sc0));
                            }
                        }
                        if (r1 < curM) {
                            const float sc1 = sScore[r1] * bScale;
                            half *out1 = outHalf + size_t(sTokRow[r1]) * hidden + nBase + warp * 16 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                                Sm75RedAddHalf2(out1 + wn * 8, __floats2half2_rn(v1.x * sc1, v1.y * sc1));
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const bool hasNextK = (ks < 3);
                        const bool doPrefetch = hasNextK || hasNextTile;
                        uint4 rawBP;
                        if (doPrefetch) rawBP = Sm75LdCsU4(hasNextK ? (bRowPtr + (ks + 1) * 32) : bNextTilePtr);
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            unsigned aF[2][4];
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                const int row = warpM * 32 + wm * 16 + rA;
                                const int cChunk = ks * 4 + ((kh * 2 + cABit) ^ (row & 3));
                                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                             : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                             : "r"(addr));
                            }
                            unsigned rawB[4];
                            const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRowLocal][(kh ^ ldBSwizBit) * 16]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(rawB[0]), "=r"(rawB[1]), "=r"(rawB[2]), "=r"(rawB[3])
                                         : "r"(addrB));
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                                const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                                for (int wm = 0; wm < 2; ++wm) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                        : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                                }
                            }
                        }
                        if (doPrefetch) {
                            const int nxt = stage ^ 1;
                            *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                            if (hasNextK) {
                                __syncthreads();
                                stage = nxt;
                            }
                        }
                    }
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int r0 = warpM * 32 + wm * 16 + gRow;
                        const int r1 = r0 + 8;
                        if (r0 < curM) {
                            const float sc0 = sScore[r0] * bScale;
                            half *out0 = outHalf + size_t(sTokRow[r0]) * hidden + nBase + warpN * 32 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                                Sm75RedAddHalf2(out0 + wn * 8, __floats2half2_rn(v0.x * sc0, v0.y * sc0));
                            }
                        }
                        if (r1 < curM) {
                            const float sc1 = sScore[r1] * bScale;
                            half *out1 = outHalf + size_t(sTokRow[r1]) * hidden + nBase + warpN * 32 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                                Sm75RedAddHalf2(out1 + wn * 8, __floats2half2_rn(v1.x * sc1, v1.y * sc1));
                            }
                        }
                    }
                }
                __syncthreads();
                if (hasNextTile) stage ^= 1;
            }
        }
    }
#endif
}

// Wave 2b-3 / 2b-3b: Single-Pass Persistent SM75 W8A16 Down (BM=128, 512t = 16 warps, 1 CTA/SM, 46,084 B static SMEM).
// Eliminates 2x n128 splitting (-5.56 GB/chunk HBM reads, flips weight AI from 128 -> 256 FLOP/B compute-bound),
// keeps 100% 16-warp utilization on n128 (4x4), n64 (2x8), and n32 (1x16) tiles with inter-nTile sB prefetch,
// and when CoalescedEpi=true stages outputs through 0-conflict 4 KiB sEpi so every warp emits 2 full 128B cache-line
// red.global.add.noftz.f16x2 bursts to 1 single token row (2.39x faster L2 atomics on T10 silicon!).
template <bool CoalescedEpi = true, bool Epi8 = false>
__global__ __launch_bounds__(512, 1) void Sm75W8A16DownDirectHalf2Atomic128Kernel(
        const half * __restrict__ actSorted,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outHalf,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksQuad, // [0]=n128, [1]=n64, [2]=n32
        int32_t * __restrict__ workCounter,
        const float * __restrict__ routeScores,
        int hidden, int topk, int nTileStart, int nTileEnd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int n128 = numBlocksQuad[0];
    const int n64 = numBlocksQuad[1];
    const int n32 = numBlocksQuad[2];
    const int nBig = n128 + n64;
    const int totalTiles = nBig + n32;
    const int numNTiles = hidden >> 7;
    const int nBegin = max(0, nTileStart);
    const int nStop = min(numNTiles, nTileEnd);
    if (totalTiles <= 0 || nBegin >= nStop) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int warpM4 = warp >> 2; // 0..3 (for curM > 64: 4x4 warps)
    const int warpN4 = warp & 3;  // 0..3
    const int warpM2 = warp >> 3; // 0..1 (for 32 < curM <= 64: 2x8 warps)
    const int warpN8 = warp & 7;  // 0..7

    __shared__ __align__(16) half sA[128][128];        // 32,768 B (pinned for all nTiles in band)
    __shared__ __align__(16) uint8_t sB[2][128][32];   //  8,192 B
    __shared__ __align__(16) uint32_t sEpi[4][4][64];  //  4,096 B (aliased [2][8][64] & [16][64] -> 46,084 B <= 48 KiB!)
    extern __shared__ __align__(16) uint32_t sEpiDyn[]; // 8,192 B when Epi8=true (total 50,180 B <= 64 KiB, 0 sB alias!)
    __shared__ float sScore[128];                      //    512 B
    __shared__ int32_t sTokRow[128];                   //    512 B
    __shared__ int32_t sTileIdx;                       //      4 B

    const bool loadB = (tid < 256);
    const int bRow = tid >> 1;   // 0..127 for tid < 256
    const int bC16 = tid & 1;
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRow32 = warpN4 * 32 + lane;
    const int ldBSwiz32 = (ldBRow32 >> 2) & 1;
    const int ldBRow16 = warpN8 * 16 + (lane & 15);
    const int ldBSwiz16 = (ldBRow16 >> 2) & 1;
    const int ldBRow8 = warp * 8 + (lane & 7);
    const int ldBSwiz8 = (ldBRow8 >> 2) & 1;
    const int gRow = lane >> 2;
    const int gCol2 = lane & 3;
    const int gPair = 2 * gCol2;

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        int expert, curBase, curM;
        if (tileIdx < nBig) {
            expert = tileExpertsBig[tileIdx];
            curBase = tileStartsBig[tileIdx];
            curM = tileLensBig[tileIdx];
        } else {
            const int i32 = tileIdx - nBig;
            expert = tileExperts32[i32];
            curBase = tileStarts32[i32];
            curM = tileLens32[i32];
        }
        const uint8_t *wExp = bPtrs[expert];
        const float *scExp = bScalePtrs[expert];

        if (tid < 128) {
            if (tid < curM) {
                const int taskId = sortedTaskIds[curBase + tid];
                sTokRow[tid] = taskId / topk;
                sScore[tid] = __ldg(&routeScores[taskId]);
            } else {
                sTokRow[tid] = -1;
                sScore[tid] = 0.0f;
            }
        }
        const int maxS = (curM <= 32) ? 1 : ((curM <= 64) ? 2 : 4);
        for (int s = 0; s < maxS; ++s) {
            const int i = tid + s * 512;
            const int r = i >> 4;
            const int c8 = i & 15;
            const int cSwiz = (c8 & 8) | ((c8 & 7) ^ (r & 7));
            const uint4 v = (r < curM) ? Sm75LdCsU4(actSorted + size_t(curBase + r) * 128 + c8 * 8) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sA[r][cSwiz * 8]) = v;
        }
        if (loadB) {
            const uint8_t *bInitPtr = wExp + size_t(nBegin * 128 + bRow) * 128 + bC16 * 16;
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bInitPtr));
        }
        __syncthreads();

        int stage = 0;
        for (int nTile = nBegin; nTile < nStop; ++nTile) {
            const int nBase = nTile * 128;
            const float bScale = __ldg(&scExp[nTile]) * 256.0f;
            const uint8_t *bRowPtr = wExp + size_t(nBase + bRow) * 128 + bC16 * 16;
            const bool hasNextTile = (nTile + 1 < nStop);
            const uint8_t *bNextTilePtr = hasNextTile ? (wExp + size_t((nTile + 1) * 128 + bRow) * 128 + bC16 * 16) : nullptr;

            uint32_t total[2][4][2] = {};
            if (curM > 64) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const bool hasNextK = (ks < 3);
                    const bool doPrefetch = hasNextK || hasNextTile;
                    uint4 rawBP;
                    if (doPrefetch && loadB) rawBP = Sm75LdCsU4(hasNextK ? (bRowPtr + (ks + 1) * 32) : bNextTilePtr);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM4 * 32 + wm * 16 + rA;
                            const int cRaw = ks * 4 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                        }
                        unsigned rawB[4];
                        const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow32][(kh ^ ldBSwiz32) * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawB[0]), "=r"(rawB[1]), "=r"(rawB[2]), "=r"(rawB[3])
                                     : "r"(addrB));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                            const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                            }
                        }
                    }
                    if (doPrefetch) {
                        const int nxt = stage ^ 1;
                        if (loadB) *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                        if (hasNextK) {
                            __syncthreads();
                            stage = nxt;
                        }
                    }
                }
                if constexpr (CoalescedEpi && Epi8) {
                    // Wave 3B-Fix: Dynamic SMEM sEpi[4][8][64] (8,192 B, total 50,180 B <= 64 KiB) -> 0 sB alias, 0 extra __syncthreads(),
                    // 100% lane util & cuts bar.sync 15->7!
                    uint32_t (*sEpi8)[8][64] = reinterpret_cast<uint32_t (*)[8][64]>(sEpiDyn);
                    const int barId = warpM4 + 1;
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int rBase8 = warpM4 * 32 + wm * 16 + sub * 8;
                            const int r = rBase8 + gRow;
                            if (r < curM) {
                                const float sc = sScore[r] * bScale;
#pragma unroll
                                for (int wn = 0; wn < 4; ++wn) {
                                    const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][sub]));
                                    const half2 hv = __floats2half2_rn(v.x * sc, v.y * sc);
                                    const int col2 = warpN4 * 16 + wn * 4 + gCol2;
                                    sEpi8[warpM4][gRow][col2 ^ ((gRow & 7) << 2)] = *reinterpret_cast<const uint32_t *>(&hv);
                                }
                            }
                            asm volatile("bar.sync %0, 128;" :: "r"(barId));
#pragma unroll
                            for (int gh = 0; gh < 2; ++gh) {
                                const int outLocalR = gh * 4 + warpN4;
                                const int outR = rBase8 + outLocalR;
                                if (outR < curM) {
                                    half *outRow = outHalf + size_t(sTokRow[outR]) * hidden + nBase;
                                    const int sw = (outLocalR & 7) << 2;
                                    const uint32_t b0 = sEpi8[warpM4][outLocalR][lane ^ sw];
                                    const uint32_t b1 = sEpi8[warpM4][outLocalR][(32 + lane) ^ sw];
                                    Sm75RedAddHalf2(outRow + lane * 2, *reinterpret_cast<const half2 *>(&b0));
                                    Sm75RedAddHalf2(outRow + 64 + lane * 2, *reinterpret_cast<const half2 *>(&b1));
                                }
                            }
                            if (!(wm == 1 && sub == 1)) {
                                asm volatile("bar.sync %0, 128;" :: "r"(barId));
                            }
                        }
                    }
                } else if constexpr (CoalescedEpi) {
                    const int barId = warpM4 + 1;
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int rBase8 = warpM4 * 32 + wm * 16 + sub * 8;
                            const int r = rBase8 + gRow;
#pragma unroll
                            for (int gHalf = 0; gHalf < 2; ++gHalf) {
                                const int localR = gRow - gHalf * 4;
                                if (localR >= 0 && localR < 4 && r < curM) {
                                    const float sc = sScore[r] * bScale;
#pragma unroll
                                    for (int wn = 0; wn < 4; ++wn) {
                                        const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][sub]));
                                        const half2 hv = __floats2half2_rn(v.x * sc, v.y * sc);
                                        const int col2 = warpN4 * 16 + wn * 4 + gCol2;
                                        sEpi[warpM4][localR][col2 ^ (localR << 2)] = *reinterpret_cast<const uint32_t *>(&hv);
                                    }
                                }
                                asm volatile("bar.sync %0, 128;" :: "r"(barId));
                                const int outLocalR = warpN4;
                                const int outR = rBase8 + gHalf * 4 + outLocalR;
                                if (outR < curM) {
                                    half *outRow = outHalf + size_t(sTokRow[outR]) * hidden + nBase;
                                    const int sw = outLocalR << 2;
                                    const uint32_t b0 = sEpi[warpM4][outLocalR][lane ^ sw];
                                    const uint32_t b1 = sEpi[warpM4][outLocalR][(32 + lane) ^ sw];
                                    Sm75RedAddHalf2(outRow + lane * 2, *reinterpret_cast<const half2 *>(&b0));
                                    Sm75RedAddHalf2(outRow + 64 + lane * 2, *reinterpret_cast<const half2 *>(&b1));
                                }
                                if (!(wm == 1 && sub == 1 && gHalf == 1)) {
                                    asm volatile("bar.sync %0, 128;" :: "r"(barId));
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int r0 = warpM4 * 32 + wm * 16 + gRow;
                        const int r1 = r0 + 8;
                        if (r0 < curM) {
                            const float sc0 = sScore[r0] * bScale;
                            half *out0 = outHalf + size_t(sTokRow[r0]) * hidden + nBase + warpN4 * 32 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                                Sm75RedAddHalf2(out0 + wn * 8, __floats2half2_rn(v0.x * sc0, v0.y * sc0));
                            }
                        }
                        if (r1 < curM) {
                            const float sc1 = sScore[r1] * bScale;
                            half *out1 = outHalf + size_t(sTokRow[r1]) * hidden + nBase + warpN4 * 32 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                                Sm75RedAddHalf2(out1 + wn * 8, __floats2half2_rn(v1.x * sc1, v1.y * sc1));
                            }
                        }
                    }
                }
            } else if (curM > 32) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const bool hasNextK = (ks < 3);
                    const bool doPrefetch = hasNextK || hasNextTile;
                    uint4 rawBP;
                    if (doPrefetch && loadB) rawBP = Sm75LdCsU4(hasNextK ? (bRowPtr + (ks + 1) * 32) : bNextTilePtr);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM2 * 32 + wm * 16 + rA;
                            const int cRaw = ks * 4 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                        }
                        unsigned rawB[2];
                        const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow16][(kh ^ ldBSwiz16) * 16]));
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(rawB[0]), "=r"(rawB[1])
                                     : "r"(addrB));
#pragma unroll
                        for (int wn = 0; wn < 2; ++wn) {
                            const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                            const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                            }
                        }
                    }
                    if (doPrefetch) {
                        const int nxt = stage ^ 1;
                        if (loadB) *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                        if (hasNextK) {
                            __syncthreads();
                            stage = nxt;
                        }
                    }
                }
                if constexpr (CoalescedEpi) {
                    uint32_t (*sEpi2)[8][64] = reinterpret_cast<uint32_t (*)[8][64]>(&sEpi[0][0][0]);
                    const int barId2 = warpM2 + 1;
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int rBase8 = warpM2 * 32 + wm * 16 + sub * 8;
                            const int r = rBase8 + gRow;
                            if (r < curM) {
                                const float sc = sScore[r] * bScale;
#pragma unroll
                                for (int wn = 0; wn < 2; ++wn) {
                                    const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][sub]));
                                    const half2 hv = __floats2half2_rn(v.x * sc, v.y * sc);
                                    const int col2 = warpN8 * 8 + wn * 4 + gCol2;
                                    sEpi2[warpM2][gRow][col2 ^ ((gRow & 7) << 2)] = *reinterpret_cast<const uint32_t *>(&hv);
                                }
                            }
                            asm volatile("bar.sync %0, 256;" :: "r"(barId2));
                            const int outLocalR = warpN8;
                            const int outR = rBase8 + outLocalR;
                            if (outR < curM) {
                                half *outRow = outHalf + size_t(sTokRow[outR]) * hidden + nBase;
                                const int sw = (outLocalR & 7) << 2;
                                const uint32_t b0 = sEpi2[warpM2][outLocalR][lane ^ sw];
                                const uint32_t b1 = sEpi2[warpM2][outLocalR][(32 + lane) ^ sw];
                                Sm75RedAddHalf2(outRow + lane * 2, *reinterpret_cast<const half2 *>(&b0));
                                Sm75RedAddHalf2(outRow + 64 + lane * 2, *reinterpret_cast<const half2 *>(&b1));
                            }
                            if (!(wm == 1 && sub == 1)) {
                                asm volatile("bar.sync %0, 256;" :: "r"(barId2));
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int r0 = warpM2 * 32 + wm * 16 + gRow;
                        const int r1 = r0 + 8;
                        if (r0 < curM) {
                            const float sc0 = sScore[r0] * bScale;
                            half *out0 = outHalf + size_t(sTokRow[r0]) * hidden + nBase + warpN8 * 16 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                                Sm75RedAddHalf2(out0 + wn * 8, __floats2half2_rn(v0.x * sc0, v0.y * sc0));
                            }
                        }
                        if (r1 < curM) {
                            const float sc1 = sScore[r1] * bScale;
                            half *out1 = outHalf + size_t(sTokRow[r1]) * hidden + nBase + warpN8 * 16 + gPair;
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                                Sm75RedAddHalf2(out1 + wn * 8, __floats2half2_rn(v1.x * sc1, v1.y * sc1));
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const bool hasNextK = (ks < 3);
                    const bool doPrefetch = hasNextK || hasNextTile;
                    uint4 rawBP;
                    if (doPrefetch && loadB) rawBP = Sm75LdCsU4(hasNextK ? (bRowPtr + (ks + 1) * 32) : bNextTilePtr);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = wm * 16 + rA;
                            const int cRaw = ks * 4 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                        }
                        unsigned rawB0;
                        const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow8][(kh ^ ldBSwiz8) * 16]));
                        asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];\n"
                                     : "=r"(rawB0)
                                     : "r"(addrB));
                        const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB0, 0x1404u);
                        const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB0, 0x3424u);
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(total[wm][0][0]), "+r"(total[wm][0][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                        }
                    }
                    if (doPrefetch) {
                        const int nxt = stage ^ 1;
                        if (loadB) *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                        if (hasNextK) {
                            __syncthreads();
                            stage = nxt;
                        }
                    }
                }
                if constexpr (CoalescedEpi) {
                    uint32_t (*sEpi1)[64] = reinterpret_cast<uint32_t (*)[64]>(&sEpi[0][0][0]);
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int rBase16 = wm * 16;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int localR = sub * 8 + gRow;
                            const int r = rBase16 + localR;
                            if (r < curM) {
                                const float sc = sScore[r] * bScale;
                                const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][0][sub]));
                                const half2 hv = __floats2half2_rn(v.x * sc, v.y * sc);
                                const int col2 = warp * 4 + gCol2;
                                sEpi1[localR][col2 ^ ((localR & 7) << 2)] = *reinterpret_cast<const uint32_t *>(&hv);
                            }
                        }
                        __syncthreads();
                        const int outLocalR = warp;
                        const int outR = rBase16 + outLocalR;
                        if (outR < curM) {
                            half *outRow = outHalf + size_t(sTokRow[outR]) * hidden + nBase;
                            const int sw = (outLocalR & 7) << 2;
                            const uint32_t b0 = sEpi1[outLocalR][lane ^ sw];
                            const uint32_t b1 = sEpi1[outLocalR][(32 + lane) ^ sw];
                            Sm75RedAddHalf2(outRow + lane * 2, *reinterpret_cast<const half2 *>(&b0));
                            Sm75RedAddHalf2(outRow + 64 + lane * 2, *reinterpret_cast<const half2 *>(&b1));
                        }
                        if (wm == 0) __syncthreads();
                    }
                } else {
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int r0 = wm * 16 + gRow;
                        const int r1 = r0 + 8;
                        if (r0 < curM) {
                            const float sc0 = sScore[r0] * bScale;
                            half *out0 = outHalf + size_t(sTokRow[r0]) * hidden + nBase + warp * 8 + gPair;
                            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][0][0]));
                            Sm75RedAddHalf2(out0, __floats2half2_rn(v0.x * sc0, v0.y * sc0));
                        }
                        if (r1 < curM) {
                            const float sc1 = sScore[r1] * bScale;
                            half *out1 = outHalf + size_t(sTokRow[r1]) * hidden + nBase + warp * 8 + gPair;
                            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][0][1]));
                            Sm75RedAddHalf2(out1, __floats2half2_rn(v1.x * sc1, v1.y * sc1));
                        }
                    }
                }
            }
            __syncthreads();
            if (hasNextTile) stage ^= 1;
        }
    }
#endif
}

// M10B-6: Parallel 256-thread scan building dual BM=64 (mLen>32) + BM=32 (1<=mLen<=32) tile descriptors
__global__ void Sm75MoeBuildTilesDualKernel(
        const int32_t * __restrict__ expertCounts,
        int32_t * __restrict__ expertTaskStarts,
        int32_t * __restrict__ expertCursors,
        int32_t * __restrict__ tileExperts64,
        int32_t * __restrict__ tileStarts64,
        int32_t * __restrict__ tileLens64,
        int32_t * __restrict__ tileExperts32,
        int32_t * __restrict__ tileStarts32,
        int32_t * __restrict__ tileLens32,
        int32_t * __restrict__ numBlocksDual, // [0]=n64, [1]=n32
        int32_t * __restrict__ workCounters,  // [0]=gu64, [1]=gu32, [2..2+numPasses-1]=down passes
        int experts, int maxTiles64, int maxTiles32, int numWorkCounters) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < experts) ? expertCounts[tid] : 0;
    const int full64 = c >> 6;
    const int rem = c & 63;
    const int n64 = full64 + (rem > 32 ? 1 : 0);
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;

    int cScan = c, t64Scan = n64, t32Scan = n32;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, cScan, off);
        int v64 = __shfl_up_sync(0xffffffffu, t64Scan, off);
        int v32 = __shfl_up_sync(0xffffffffu, t32Scan, off);
        if (lane >= off) { cScan += vc; t64Scan += v64; t32Scan += v32; }
    }
    __shared__ int sWarpC[8], sWarp64[8], sWarp32[8];
    if (lane == 31) { sWarpC[warp] = cScan; sWarp64[warp] = t64Scan; sWarp32[warp] = t32Scan; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? sWarpC[lane] : 0;
        int w64 = (lane < 8) ? sWarp64[lane] : 0;
        int w32 = (lane < 8) ? sWarp32[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, wc, off);
            int v64 = __shfl_up_sync(0xffffffffu, w64, off);
            int v32 = __shfl_up_sync(0xffffffffu, w32, off);
            if (lane >= off) { wc += vc; w64 += v64; w32 += v32; }
        }
        if (lane < 8) { sWarpC[lane] = wc; sWarp64[lane] = w64; sWarp32[lane] = w32; }
    }
    __syncthreads();
    const int taskStart = ((warp > 0) ? sWarpC[warp - 1] : 0) + cScan - c;
    const int st64 = ((warp > 0) ? sWarp64[warp - 1] : 0) + t64Scan - n64;
    const int st32 = ((warp > 0) ? sWarp32[warp - 1] : 0) + t32Scan - n32;
    if (tid < experts) {
        expertTaskStarts[tid] = taskStart;
        expertCursors[tid] = 0;
        for (int b = 0; b < n64; ++b) {
            const int idx = st64 + b;
            if (idx < maxTiles64) {
                tileExperts64[idx] = tid;
                tileStarts64[idx] = taskStart + b * 64;
                tileLens64[idx] = min(64, c - b * 64);
            }
        }
        if (n32 && st32 < maxTiles32) {
            tileExperts32[st32] = tid;
            tileStarts32[st32] = taskStart + full64 * 64;
            tileLens32[st32] = rem;
        }
    }
    if (tid == 0) {
        numBlocksDual[0] = sWarp64[7];
        numBlocksDual[1] = sWarp32[7];
    }
    if (tid < numWorkCounters) workCounters[tid] = 0;
}

// M10B-2 M2: Parallel 256-thread block scan building unified BM=64 tile descriptors (kills <<<1,1>>> & FillSentinel)
__global__ void Sm75MoeBuildTilesKernel(
        const int32_t * __restrict__ expertCounts,
        int32_t * __restrict__ expertTaskStarts,
        int32_t * __restrict__ expertCursors,
        int32_t * __restrict__ tileExperts,
        int32_t * __restrict__ tileStarts,
        int32_t * __restrict__ tileLens,
        int32_t * __restrict__ totalTilesOut,
        int32_t * __restrict__ workCounters, // [0]=gateUp, [1..16]=down per nTile
        int experts, int maxTiles, int numNTiles) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < experts) ? expertCounts[tid] : 0;
    const int nt = (c + 63) >> 6;

    // Warp inclusive scan for c and nt
    int cScan = c;
    int tScan = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, cScan, off);
        int vt = __shfl_up_sync(0xffffffffu, tScan, off);
        if (lane >= off) { cScan += vc; tScan += vt; }
    }
    __shared__ int sWarpC[8];
    __shared__ int sWarpT[8];
    if (lane == 31) {
        sWarpC[warp] = cScan;
        sWarpT[warp] = tScan;
    }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? sWarpC[lane] : 0;
        int wt = (lane < 8) ? sWarpT[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, wc, off);
            int vt = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) { wc += vc; wt += vt; }
        }
        if (lane < 8) {
            sWarpC[lane] = wc;
            sWarpT[lane] = wt;
        }
    }
    __syncthreads();
    const int prevWarpC = (warp > 0) ? sWarpC[warp - 1] : 0;
    const int prevWarpT = (warp > 0) ? sWarpT[warp - 1] : 0;
    const int taskStart = prevWarpC + cScan - c;
    const int tileStart = prevWarpT + tScan - nt;
    if (tid < experts) {
        expertTaskStarts[tid] = taskStart;
        expertCursors[tid] = 0;
        for (int b = 0; b < nt; ++b) {
            const int idx = tileStart + b;
            if (idx < maxTiles) {
                tileExperts[idx] = tid;
                tileStarts[idx] = taskStart + b * 64;
                tileLens[idx] = min(64, c - b * 64);
            }
        }
    }
    if (tid == 0) {
        *totalTilesOut = sWarpT[7];
    }
    if (tid <= numNTiles) {
        workCounters[tid] = 0;
    }
}

// M10B-2 M3: Persistent 112-CTA SM75 W8A16 GateUp+SwiGLU (BM=64, BN=256 [ALL 128G+128U in 1 CTA!], BK=32)
// Raw FP8 SMEM (16 KiB) + 4-insn prmt/lop3 register dequant + 0-conflict ldmatrix.x4 + scaled-B FP32 accum.
// Reads A[M, 2048] ONCE (halves A traffic), eliminates 2-bucket wave tails & empty CTAs.
// M10B-6: Persistent 112-CTA SM75 W8A16 GateUp+SwiGLU for BM=64 (mLen>32) writing sorted outAct (100% coalesced!)
template <bool SortedOut = false>
__global__ __launch_bounds__(256, 2) void Sm75W8A16GateUpSwigluPersistent128Kernel(
        const half * __restrict__ A,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outAct,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts,
        const int32_t * __restrict__ tileStarts,
        const int32_t * __restrict__ tileLens,
        const int32_t * __restrict__ totalTilesPtr,
        int32_t * __restrict__ workCounter,
        int K, int topk, int scaleCols,
        const int32_t * __restrict__ tileBaseOffPtr = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int totalTiles = *totalTilesPtr;
    if (totalTiles <= 0) return;
    const int tileBaseOff = tileBaseOffPtr ? *tileBaseOffPtr : 0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2; // 0..1 (32 rows each)
    const int warpN = warp & 3;  // 0..3 (32 gate + 32 up cols each)

    __shared__ __align__(16) half sA[2][64][32];      //  8 KiB
    __shared__ __align__(16) uint8_t sB[2][256][32];  // 16 KiB raw FP8 ([0..127]=Gate, [128..255]=Up)
    __shared__ int32_t sTask[64];
    __shared__ int32_t sARow[64];
    __shared__ int32_t sTileIdx;

    const int ldRowA = tid >> 2;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA >> 1) & 3);

    const int bRow = tid >> 1;   // 0..127
    const int bC16 = tid & 1;    // 0 or 1 (16 FP8 bytes = 1 uint4)
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal = warpN * 32 + lane;
    const int ldBSwizBit = (ldBRowLocal >> 2) & 1;

    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK128 = K >> 7;

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        const int expert = tileExperts[tileBaseOff + tileIdx];
        const int mBase = tileStarts[tileBaseOff + tileIdx];
        const int mLen = tileLens[tileBaseOff + tileIdx];
        if (tid < 64) {
            const int t = (tid < mLen) ? sortedTaskIds[mBase + tid] : -1;
            sTask[tid] = t;
            sARow[tid] = (t >= 0) ? (t / topk) : -1;
        }
        __syncthreads();

        const uint8_t *bGate = bPtrs[expert];
        const uint8_t *bUp = bGate + size_t(128) * K;
        const float *sGate = bScalePtrs[expert];
        const float *sUp = sGate + scaleCols;

        const int aRow = sARow[ldRowA];
        const half *aRowPtr = (aRow >= 0) ? (A + size_t(aRow) * K) : nullptr;
        const uint8_t *bGateRow = bGate + size_t(bRow) * K + bC16 * 16;
        const uint8_t *bUpRow = bUp + size_t(bRow) * K + bC16 * 16;

        // Stage 0 load (kBase = 0)
        *reinterpret_cast<uint4 *>(&sA[0][ldRowA][ldSwizA * 8]) =
            aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) =
            Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
        *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) =
            Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bUpRow));
        __syncthreads();

        uint32_t totG[2][4][2] = {};
        uint32_t totU[2][4][2] = {};
        int stage = 0;

        for (int kg = 0; kg < numK128; ++kg) {
            // M11C-1b: Full-rate SM75 FP16-accum Tensor Core MMA (130 TFLOP/s vs 65 TFLOP/s FP32-accum!).
            // 2x prescale (512 = 256 * 2) avoids FP16 subnormal underflow while keeping K=2048 sums well below 65504.
            const half2 hScG = __float2half2_rn(__ldg(&sGate[kg]) * 512.0f);
            const half2 hScU = __float2half2_rn(__ldg(&sUp[kg]) * 512.0f);
            const uint32_t scGBits = *reinterpret_cast<const uint32_t *>(&hScG);
            const uint32_t scUBits = *reinterpret_cast<const uint32_t *>(&hScU);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kNext = kg * 128 + ks * 32 + 32;
                const bool hasNext = (kNext < K);
                uint4 aP, rawBG, rawBU;
                if (hasNext) {
                    aP = aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + kNext + ldColC * 8))
                                 : make_uint4(0, 0, 0, 0);
                    rawBG = Sm75LdCsU4(bGateRow + kNext);
                    rawBU = Sm75LdCsU4(bUpRow + kNext);
                }

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM * 32 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                    }
                    const int bSwKh = kh ^ ldBSwizBit;
                    unsigned rawG[4], rawU[4];
                    {
                        const uint32_t addrG = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRowLocal][bSwKh * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawG[0]), "=r"(rawG[1]), "=r"(rawG[2]), "=r"(rawG[3])
                                     : "r"(addrG));
                        const uint32_t addrU = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][128 + ldBRowLocal][bSwKh * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawU[0]), "=r"(rawU[1]), "=r"(rawU[2]), "=r"(rawU[3])
                                     : "r"(addrU));
                    }
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        uint32_t bg0 = Sm75Fp8x2ToF16x2_4Insn(rawG[wn], 0x1404u);
                        uint32_t bg1 = Sm75Fp8x2ToF16x2_4Insn(rawG[wn], 0x3424u);
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bg0) : "r"(bg0), "r"(scGBits));
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bg1) : "r"(bg1), "r"(scGBits));
                        uint32_t bu0 = Sm75Fp8x2ToF16x2_4Insn(rawU[wn], 0x1404u);
                        uint32_t bu1 = Sm75Fp8x2ToF16x2_4Insn(rawU[wn], 0x3424u);
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bu0) : "r"(bu0), "r"(scUBits));
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bu1) : "r"(bu1), "r"(scUBits));
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(totG[wm][wn][0]), "+r"(totG[wm][wn][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bg0),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bg1));
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(totU[wm][wn][0]), "+r"(totU[wm][wn][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bu0),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bu1));
                        }
                    }
                }

                if (hasNext) {
                    const int nxt = stage ^ 1;
                    *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
                    *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBG);
                    *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBU);
                    __syncthreads();
                    stage = nxt;
                }
            }
        }

        auto swiglu = [](float g, float u) {
            g *= 0.5f;
            u *= 0.5f;
            return (g * __frcp_rn(1.0f + __expf(-g))) * u;
        };
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warpM * 32 + wm * 16 + gRow;
            const int r1 = r0 + 8;
            const int t0 = sTask[r0];
            const int t1 = sTask[r1];
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int col = warpN * 32 + wn * 8 + gPair;
                const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][0]));
                const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&totG[wm][wn][1]));
                const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][0]));
                const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&totU[wm][wn][1]));
                if constexpr (SortedOut) {
                    if (r0 < mLen) {
                        *reinterpret_cast<half2 *>(&outAct[size_t(mBase + r0) * 128 + col]) = __floats2half2_rn(
                            swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                    }
                    if (r1 < mLen) {
                        *reinterpret_cast<half2 *>(&outAct[size_t(mBase + r1) * 128 + col]) = __floats2half2_rn(
                            swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                    }
                } else {
                    if (t0 >= 0) {
                        *reinterpret_cast<half2 *>(&outAct[size_t(t0) * 128 + col]) = __floats2half2_rn(
                            swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                    }
                    if (t1 >= 0) {
                        *reinterpret_cast<half2 *>(&outAct[size_t(t1) * 128 + col]) = __floats2half2_rn(
                            swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// M10B-6: Dedicated 0-spill BM=32 GateUp+SwiGLU (warpM=0 computes Gate[0..127], warpM=1 computes Up[128..255]
// for rows 0..31 -> 2x faster on <=32 remainder tiles, half the accum regs -> STACK:0, 2 CTAs/SM!)
__global__ __launch_bounds__(256, 2) void Sm75W8A16GateUpSwigluPersistent32Kernel(
        const half * __restrict__ A,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numTiles32Ptr,
        int32_t * __restrict__ workCounter,
        int K, int topk, int scaleCols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int totalTiles = *numTiles32Ptr;
    if (totalTiles <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2; // 0=Gate, 1=Up
    const int warpN = warp & 3;

    __shared__ __align__(16) half sA[2][32][32];       //  4 KiB
    __shared__ __align__(16) uint8_t sB[2][256][32];   // 16 KiB (aliased for float[32][128] Up stage at epilogue)
    __shared__ int32_t sARow[32];
    __shared__ int32_t sTileIdx;

    const int ldRowA = tid >> 2;     // 0..63 (only 0..31 used for sA!)
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA >> 1) & 3);
    const int bRow = tid >> 1;       // 0..127
    const int bC16 = tid & 1;
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal = warpN * 32 + lane;
    const int ldBSwizBit = (ldBRowLocal >> 2) & 1;
    const int bOffM = warpM * 128;

    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK128 = K >> 7;

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        const int expert = tileExperts32[tileIdx];
        const int mBase = tileStarts32[tileIdx];
        const int mLen = tileLens32[tileIdx];
        if (tid < 32) {
            sARow[tid] = (tid < mLen) ? (sortedTaskIds[mBase + tid] / topk) : -1;
        }
        __syncthreads();

        const uint8_t *bGate = bPtrs[expert];
        const uint8_t *bUp = bGate + size_t(128) * K;
        const float *sGate = bScalePtrs[expert];
        const float *sUp = sGate + scaleCols;

        const half *aRowPtr = (ldRowA < 32 && sARow[ldRowA] >= 0) ? (A + size_t(sARow[ldRowA]) * K) : nullptr;
        const uint8_t *bGateRow = bGate + size_t(bRow) * K + bC16 * 16;
        const uint8_t *bUpRow = bUp + size_t(bRow) * K + bC16 * 16;

        if (ldRowA < 32) {
            *reinterpret_cast<uint4 *>(&sA[0][ldRowA][ldSwizA * 8]) =
                aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bGateRow));
        *reinterpret_cast<uint4 *>(&sB[0][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(Sm75LdCsU4(bUpRow));
        __syncthreads();

        uint32_t tot[2][4][2] = {};
        int stage = 0;
        for (int kg = 0; kg < numK128; ++kg) {
            const half2 hSc = __float2half2_rn(__ldg(warpM == 0 ? &sGate[kg] : &sUp[kg]) * 512.0f);
            const uint32_t scBits = *reinterpret_cast<const uint32_t *>(&hSc);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kNext = kg * 128 + ks * 32 + 32;
                const bool hasNext = (kNext < K);
                uint4 aP = make_uint4(0, 0, 0, 0), rawBG, rawBU;
                if (hasNext) {
                    if (aRowPtr) aP = __ldg(reinterpret_cast<const uint4 *>(aRowPtr + kNext + ldColC * 8));
                    rawBG = Sm75LdCsU4(bGateRow + kNext);
                    rawBU = Sm75LdCsU4(bUpRow + kNext);
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                    }
                    const int bSwKh = kh ^ ldBSwizBit;
                    unsigned rawW[4];
                    const uint32_t addrW = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][bOffM + ldBRowLocal][bSwKh * 16]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(rawW[0]), "=r"(rawW[1]), "=r"(rawW[2]), "=r"(rawW[3])
                                 : "r"(addrW));
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        uint32_t bw0 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x1404u);
                        uint32_t bw1 = Sm75Fp8x2ToF16x2_4Insn(rawW[wn], 0x3424u);
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bw0) : "r"(bw0), "r"(scBits));
                        asm("mul.f16x2 %0, %1, %2;\n" : "=r"(bw1) : "r"(bw1), "r"(scBits));
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(tot[wm][wn][0]), "+r"(tot[wm][wn][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bw0),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bw1));
                        }
                    }
                }
                if (hasNext) {
                    const int nxt = stage ^ 1;
                    if (ldRowA < 32) *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
                    *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBG);
                    *reinterpret_cast<uint4 *>(&sB[nxt][128 + bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBU);
                    __syncthreads();
                    stage = nxt;
                }
            }
        }
        __syncthreads();
        half *sUpStage = reinterpret_cast<half *>(&sB[0][0][0]);
        if (warpM == 1) {
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int col = warpN * 32 + wn * 8 + gPair;
                    *reinterpret_cast<uint32_t *>(&sUpStage[r0 * 128 + col]) = tot[wm][wn][0];
                    *reinterpret_cast<uint32_t *>(&sUpStage[r1 * 128 + col]) = tot[wm][wn][1];
                }
            }
        }
        __syncthreads();
        auto swiglu = [](float g, float u) {
            g *= 0.5f;
            u *= 0.5f;
            return (g * __frcp_rn(1.0f + __expf(-g))) * u;
        };
        if (warpM == 0) {
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int col = warpN * 32 + wn * 8 + gPair;
                    if (r0 < mLen) {
                        const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&tot[wm][wn][0]));
                        const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&sUpStage[r0 * 128 + col]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                            __floats2half2_rn(swiglu(g0.x, u0.x), swiglu(g0.y, u0.y));
                    }
                    if (r1 < mLen) {
                        const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&tot[wm][wn][1]));
                        const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&sUpStage[r1 * 128 + col]));
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                            __floats2half2_rn(swiglu(g1.x, u1.x), swiglu(g1.y, u1.y));
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// M10B-6 G1: Zero-Atomic Pinned-sA[64][128] Sorted Down (256 cols/pass = 8 passes, 16 MiB borrowed temp buf = 0 KV cost!)
// Reads sorted act[mBase+r] ONCE per 256 cols (halves A traffic, 100% coalesced), writes contiguous sortedOut (0 atomics!),
// and includes 8-warp BM=32 fast path for mLen<=32 tiles.
__global__ __launch_bounds__(256, 2) void Sm75W8A16DownPinnedSorted256Kernel(
        const half * __restrict__ actSorted,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        half * __restrict__ sortedOut, // [totalTasks, 256]
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts64,
        const int32_t * __restrict__ tileStarts64,
        const int32_t * __restrict__ tileLens64,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksDual,
        int32_t * __restrict__ workCounter,
        const float * __restrict__ routeScores,
        int passIdx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int n64 = numBlocksDual[0];
    const int totalTiles = n64 + numBlocksDual[1];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2;
    const int warpN = warp & 3;

    __shared__ __align__(16) half sA[64][128];     // 16 KiB (pinned for both 128-col sub-tiles!)
    __shared__ __align__(16) uint8_t sB[2][128][32]; //  8 KiB
    __shared__ float sScore[64];                   // 256 B  (total ~24.3 KiB <= 32 KiB -> 2 CTAs/SM)
    __shared__ int32_t sTileIdx;

    const int bRow = tid >> 1;
    const int bC16 = tid & 1;
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);
    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal = warpN * 32 + lane;
    const int ldBSwizBit = (ldBRowLocal >> 2) & 1;
    const int ldBRow16 = warp * 16 + (lane & 15);
    const int ldBSwiz16 = (ldBRow16 >> 2) & 1;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        int expert, mBase, mLen;
        if (tileIdx < n64) {
            expert = tileExperts64[tileIdx];
            mBase = tileStarts64[tileIdx];
            mLen = tileLens64[tileIdx];
        } else {
            const int i32 = tileIdx - n64;
            expert = tileExperts32[i32];
            mBase = tileStarts32[i32];
            mLen = tileLens32[i32];
        }

        if (tid < 64) {
            sScore[tid] = (tid < mLen) ? __ldg(&routeScores[sortedTaskIds[mBase + tid]]) : 0.0f;
        }
        // Load ENTIRE A[mLen][128] ONCE into pinned swizzled sA[64][128] (100% coalesced!)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256; // 0..1023
            const int r = i >> 4;        // 0..63
            const int c8 = i & 15;       // 0..15
            const int cSwiz = (c8 & 12) | ((c8 & 3) ^ (r & 3));
            uint4 v = (r < mLen) ? Sm75LdCsU4(actSorted + size_t(mBase + r) * 128 + c8 * 8) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sA[r][cSwiz * 8]) = v;
        }
        const uint8_t *wExp = bPtrs[expert];
        const float *scExp = bScalePtrs[expert];

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int nTile = passIdx * 2 + sub;
            const int nBase = nTile * 128;
            const float bScale = __ldg(&scExp[nTile]) * 256.0f;
            const uint8_t *bRowPtr = wExp + size_t(nBase + bRow) * 128 + bC16 * 16;
            *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(__ldg(reinterpret_cast<const uint4 *>(bRowPtr)));
            __syncthreads();

            uint32_t total[2][4][2] = {};
            int stage = 0;
            if (mLen <= 32) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const bool hasNext = (ks < 3);
                    uint4 rawBP;
                    if (hasNext) rawBP = __ldg(reinterpret_cast<const uint4 *>(bRowPtr + (ks + 1) * 32));
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = wm * 16 + rA;
                            const int cChunk = ks * 4 + ((kh * 2 + cABit) ^ (row & 3));
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                        }
                        unsigned rawB[2];
                        const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow16][(kh ^ ldBSwiz16) * 16]));
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(rawB[0]), "=r"(rawB[1])
                                     : "r"(addrB));
#pragma unroll
                        for (int wn = 0; wn < 2; ++wn) {
                            const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                            const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                            }
                        }
                    }
                    if (hasNext) {
                        const int nxt = stage ^ 1;
                        *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                        __syncthreads();
                        stage = nxt;
                    }
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow;
                    const int r1 = r0 + 8;
                    if (r0 < mLen) {
                        const float sc0 = sScore[r0] * bScale;
                        half *out0 = sortedOut + size_t(mBase + r0) * 256 + sub * 128 + warp * 16 + gPair;
#pragma unroll
                        for (int wn = 0; wn < 2; ++wn) {
                            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                            *reinterpret_cast<half2 *>(out0 + wn * 8) = __floats2half2_rn(v0.x * sc0, v0.y * sc0);
                        }
                    }
                    if (r1 < mLen) {
                        const float sc1 = sScore[r1] * bScale;
                        half *out1 = sortedOut + size_t(mBase + r1) * 256 + sub * 128 + warp * 16 + gPair;
#pragma unroll
                        for (int wn = 0; wn < 2; ++wn) {
                            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                            *reinterpret_cast<half2 *>(out1 + wn * 8) = __floats2half2_rn(v1.x * sc1, v1.y * sc1);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const bool hasNext = (ks < 3);
                    uint4 rawBP;
                    if (hasNext) rawBP = __ldg(reinterpret_cast<const uint4 *>(bRowPtr + (ks + 1) * 32));
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        unsigned aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM * 32 + wm * 16 + rA;
                            const int cChunk = ks * 4 + ((kh * 2 + cABit) ^ (row & 3));
                            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                         : "r"(addr));
                        }
                        unsigned rawB[4];
                        const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRowLocal][(kh ^ ldBSwizBit) * 16]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(rawB[0]), "=r"(rawB[1]), "=r"(rawB[2]), "=r"(rawB[3])
                                     : "r"(addrB));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                            const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                    : "+r"(total[wm][wn][0]), "+r"(total[wm][wn][1])
                                    : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                      "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                            }
                        }
                    }
                    if (hasNext) {
                        const int nxt = stage ^ 1;
                        *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                        __syncthreads();
                        stage = nxt;
                    }
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = warpM * 32 + wm * 16 + gRow;
                    const int r1 = r0 + 8;
                    if (r0 < mLen) {
                        const float sc0 = sScore[r0] * bScale;
                        half *out0 = sortedOut + size_t(mBase + r0) * 256 + sub * 128 + warpN * 32 + gPair;
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][0]));
                            *reinterpret_cast<half2 *>(out0 + wn * 8) = __floats2half2_rn(v0.x * sc0, v0.y * sc0);
                        }
                    }
                    if (r1 < mLen) {
                        const float sc1 = sScore[r1] * bScale;
                        half *out1 = sortedOut + size_t(mBase + r1) * 256 + sub * 128 + warpN * 32 + gPair;
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&total[wm][wn][1]));
                            *reinterpret_cast<half2 *>(out1 + wn * 8) = __floats2half2_rn(v1.x * sc1, v1.y * sc1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

template <int SharedMode> // 0=none, 1=FP16 shared, 2=FP32 shared
__global__ __launch_bounds__(256, 4) void Sm75MoeReduce8AddSharedKernel(
        const half * __restrict__ sortedOut, // [totalTasks, 256]
        const int32_t * __restrict__ invSortedTasks,
        const void * __restrict__ sharedPtr,
        half * __restrict__ outHalf,
        int batch, int hidden, int topk, int colBase) {
    const int totalVec = batch * 32; // 256 cols / 8 = 32 uint4s per row
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < totalVec; idx += gridDim.x * blockDim.x) {
        const int tok = idx >> 5;
        const int c8 = (idx & 31) << 3;
        float acc[8] = {};
        const int32_t *invRow = invSortedTasks + size_t(tok) * topk;
        auto addVec = [&](uint4 v) {
            const half2 *h = reinterpret_cast<const half2 *>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                acc[2 * j] += f.x;
                acc[2 * j + 1] += f.y;
            }
        };
        if (topk == 8) {
            const int4 id0 = __ldg(reinterpret_cast<const int4 *>(invRow));
            const int4 id1 = __ldg(reinterpret_cast<const int4 *>(invRow + 4));
            const int ids[8] = {id0.x, id0.y, id0.z, id0.w, id1.x, id1.y, id1.z, id1.w};
            uint4 v0 = (ids[0] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[0]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v1 = (ids[1] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[1]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v2 = (ids[2] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[2]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v3 = (ids[3] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[3]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            addVec(v0); addVec(v1); addVec(v2); addVec(v3);
            uint4 v4 = (ids[4] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[4]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v5 = (ids[5] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[5]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v6 = (ids[6] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[6]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            uint4 v7 = (ids[7] >= 0) ? Sm75LdCsU4(sortedOut + size_t(ids[7]) * 256 + c8) : make_uint4(0, 0, 0, 0);
            addVec(v4); addVec(v5); addVec(v6); addVec(v7);
        } else {
            for (int k = 0; k < topk; ++k) {
                const int sIdx = invRow[k];
                if (sIdx >= 0) addVec(Sm75LdCsU4(sortedOut + size_t(sIdx) * 256 + c8));
            }
        }
        const size_t outOff = size_t(tok) * hidden + colBase + c8;
        if constexpr (SharedMode == 1) {
            addVec(__ldg(reinterpret_cast<const uint4 *>(reinterpret_cast<const half *>(sharedPtr) + outOff)));
        } else if constexpr (SharedMode == 2) {
            const float *sf = reinterpret_cast<const float *>(sharedPtr) + outOff;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += sf[j];
        }
        uint4 res;
        half2 *rh = reinterpret_cast<half2 *>(&res);
#pragma unroll
        for (int j = 0; j < 4; ++j) rh[j] = __floats2half2_rn(acc[2 * j], acc[2 * j + 1]);
        *reinterpret_cast<uint4 *>(outHalf + outOff) = res;
    }
}
// Accumulates with hardware atomicAdd(float*) directly into L2-hot fp32Tile[batch, 128] (2.0 MiB <= 4 MiB L2!).
__global__ __launch_bounds__(256, 3) void Sm75W8A16DownL2Pinned128Kernel(
        const half * __restrict__ A,
        uint8_t *const * __restrict__ bPtrs,
        float *const * __restrict__ bScalePtrs,
        float * __restrict__ fp32Tile, // [batch, 128] 100% L2-resident
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts,
        const int32_t * __restrict__ tileStarts,
        const int32_t * __restrict__ tileLens,
        const int32_t * __restrict__ totalTilesPtr,
        int32_t * __restrict__ workCounter,
        const float * __restrict__ routeScores,
        int nTile, int topk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int totalTiles = *totalTilesPtr;
    const int nBase = nTile * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2;
    const int warpN = warp & 3;

    __shared__ __align__(16) half sA[2][64][32];      // 8 KiB
    __shared__ __align__(16) uint8_t sB[2][128][32];  // 8 KiB raw FP8 -> 16 KiB total = 3 CTAs/SM!
    __shared__ int32_t sTask[64];
    __shared__ int32_t sTileIdx;

    const int ldRowA = tid >> 2;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ (ldRowA & 3);

    const int bRow = tid >> 1; // 0..127
    const int bC16 = tid & 1;  // 0..1
    const int bSwiz = bC16 ^ ((bRow >> 2) & 1);

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int ldBRowLocal = warpN * 32 + lane;
    const int ldBSwizBit = (ldBRowLocal >> 2) & 1;

    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        const int expert = tileExperts[tileIdx];
        const int mBase = tileStarts[tileIdx];
        const int mLen = tileLens[tileIdx];
        if (tid < 64) {
            sTask[tid] = (tid < mLen) ? sortedTaskIds[mBase + tid] : -1;
        }
        __syncthreads();

        const uint8_t *bBase = bPtrs[expert] + size_t(nBase) * 128;
        const float bScale = __ldg(&bScalePtrs[expert][nTile]) * 256.0f;
        const int tRow = sTask[ldRowA];
        const half *aRowPtr = (tRow >= 0) ? (A + size_t(tRow) * 128) : nullptr;
        const uint8_t *bRowPtr = bBase + size_t(bRow) * 128 + bC16 * 16;

        *reinterpret_cast<uint4 *>(&sA[0][ldRowA][ldSwizA * 8]) =
            aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&sB[0][bRow][bSwiz * 16]) =
            Sm75PackFp8ForLdmatrix(__ldg(reinterpret_cast<const uint4 *>(bRowPtr)));
        __syncthreads();

        float total[2][4][4] = {};
        int stage = 0;
        if (mLen <= 32) {
            // M10B-5: BM=32 fast path — all 8 warps share rows 0..31 and split BN=128 into 8x16 cols (wn=0..1)
            const int ldBRow16 = warp * 16 + (lane & 15);
            const int ldBSwiz16 = (ldBRow16 >> 2) & 1;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const bool hasNext = (ks < 3);
                const int kNext = (ks + 1) * 32;
                uint4 aP, rawBP;
                if (hasNext) {
                    aP = aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + kNext + ldColC * 8))
                                 : make_uint4(0, 0, 0, 0);
                    rawBP = __ldg(reinterpret_cast<const uint4 *>(bRowPtr + kNext));
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ (row & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                    }
                    const int bSwKh = kh ^ ldBSwiz16;
                    unsigned rawB[2];
                    const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRow16][bSwKh * 16]));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(rawB[0]), "=r"(rawB[1])
                                 : "r"(addrB));
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                        const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                                : "+f"(total[wm][wn][0]), "+f"(total[wm][wn][1]),
                                  "+f"(total[wm][wn][2]), "+f"(total[wm][wn][3])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                        }
                    }
                }
                if (hasNext) {
                    const int nxt = stage ^ 1;
                    *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
                    *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                    __syncthreads();
                    stage = nxt;
                }
            }
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = wm * 16 + gRow;
                const int r1 = r0 + 8;
                const int t0 = sTask[r0];
                const int t1 = sTask[r1];
                if (t0 >= 0) {
                    const float sc0 = routeScores[t0] * bScale;
                    float *out0 = fp32Tile + size_t(t0 / topk) * 128 + warp * 16 + gPair;
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        atomicAdd(out0 + wn * 8, total[wm][wn][0] * sc0);
                        atomicAdd(out0 + wn * 8 + 1, total[wm][wn][1] * sc0);
                    }
                }
                if (t1 >= 0) {
                    const float sc1 = routeScores[t1] * bScale;
                    float *out1 = fp32Tile + size_t(t1 / topk) * 128 + warp * 16 + gPair;
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        atomicAdd(out1 + wn * 8, total[wm][wn][2] * sc1);
                        atomicAdd(out1 + wn * 8 + 1, total[wm][wn][3] * sc1);
                    }
                }
            }
            __syncthreads();
            continue;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const bool hasNext = (ks < 3);
            const int kNext = (ks + 1) * 32;
            uint4 aP, rawBP;
            if (hasNext) {
                aP = aRowPtr ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + kNext + ldColC * 8))
                             : make_uint4(0, 0, 0, 0);
                rawBP = __ldg(reinterpret_cast<const uint4 *>(bRowPtr + kNext));
            }
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned aF[2][4];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int row = warpM * 32 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ (row & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                 : "r"(addr));
                }
                const int bSwKh = kh ^ ldBSwizBit;
                unsigned rawB[4];
                {
                    const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][ldBRowLocal][bSwKh * 16]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(rawB[0]), "=r"(rawB[1]), "=r"(rawB[2]), "=r"(rawB[3])
                                 : "r"(addrB));
                }
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const uint32_t b0 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x1404u);
                    const uint32_t b1 = Sm75Fp8x2ToF16x2_4Insn(rawB[wn], 0x3424u);
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(total[wm][wn][0]), "+f"(total[wm][wn][1]),
                              "+f"(total[wm][wn][2]), "+f"(total[wm][wn][3])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0),
                              "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1));
                    }
                }
            }
            if (hasNext) {
                const int nxt = stage ^ 1;
                *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
                *reinterpret_cast<uint4 *>(&sB[nxt][bRow][bSwiz * 16]) = Sm75PackFp8ForLdmatrix(rawBP);
                __syncthreads();
                stage = nxt;
            }
        }

#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warpM * 32 + wm * 16 + gRow;
            const int r1 = r0 + 8;
            const int t0 = sTask[r0];
            const int t1 = sTask[r1];
            if (t0 >= 0) {
                const float sc0 = routeScores[t0] * bScale;
                float *out0 = fp32Tile + size_t(t0 / topk) * 128 + warpN * 32 + gPair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(out0 + wn * 8, total[wm][wn][0] * sc0);
                    atomicAdd(out0 + wn * 8 + 1, total[wm][wn][1] * sc0);
                }
            }
            if (t1 >= 0) {
                const float sc1 = routeScores[t1] * bScale;
                float *out1 = fp32Tile + size_t(t1 / topk) * 128 + warpN * 32 + gPair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(out1 + wn * 8, total[wm][wn][2] * sc1);
                    atomicAdd(out1 + wn * 8 + 1, total[wm][wn][3] * sc1);
                }
            }
        }
        __syncthreads();
    }
#endif
}

template <int SharedMode> // 0=none, 1=FP16 shared, 2=FP32 shared
__global__ void Sm75MoeL2FlushAddSharedZeroKernel(
        float * __restrict__ fp32Tile,
        const void * __restrict__ sharedPtr,
        half * __restrict__ outHalf,
        int batch, int hidden, int nBase) {
    const int totalPairs = batch * 64; // 128 cols = 64 pairs per row
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < totalPairs; idx += gridDim.x * blockDim.x) {
        const int row = idx >> 6;
        const int colPair = idx & 63;
        float2 *tileP = reinterpret_cast<float2 *>(fp32Tile) + idx;
        float2 v = *tileP;
        *tileP = make_float2(0.0f, 0.0f); // Re-zero inside L2 for next nTile!
        const size_t outPairIdx = size_t(row) * (hidden >> 1) + (nBase >> 1) + colPair;
        if constexpr (SharedMode == 1) {
            const float2 sh = __half22float2(reinterpret_cast<const half2 *>(sharedPtr)[outPairIdx]);
            v.x += sh.x;
            v.y += sh.y;
        } else if constexpr (SharedMode == 2) {
            const float2 sh = reinterpret_cast<const float2 *>(sharedPtr)[outPairIdx];
            v.x += sh.x;
            v.y += sh.y;
        }
        reinterpret_cast<half2 *>(outHalf)[outPairIdx] = __floats2half2_rn(v.x, v.y);
    }
}

__device__ __forceinline__ uint32_t FastllmSm75Fp8PairPrmt(uint32_t x, uint32_t sel) {
    uint32_t u;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(u) : "r"(x), "r"(sel));
    return ((u & 0x00800080u) << 8) | ((u & 0x007f007fu) << 7);
}

__device__ __forceinline__ uint4 FastllmSm75Fp8Dequant8(uint2 bits) {
    return make_uint4(
        FastllmSm75Fp8PairPrmt(bits.x, 0x4140u),
        FastllmSm75Fp8PairPrmt(bits.x, 0x4342u),
        FastllmSm75Fp8PairPrmt(bits.y, 0x4140u),
        FastllmSm75Fp8PairPrmt(bits.y, 0x4342u));
}

__global__ void Sm75MoeCountKernel(const int32_t * __restrict__ indices, int32_t * __restrict__ expertCounts,
                                   int totalTasks, int experts) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= totalTasks) return;
    const int e = indices[t];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
        atomicAdd(&expertCounts[e], 1);
    }
}

__global__ void Sm75MoeCountSmemKernel(const int32_t * __restrict__ indices, int32_t * __restrict__ expertCounts,
                                       int totalTasks, int experts) {
    __shared__ int32_t sCnt[256];
    const int tid = threadIdx.x;
    sCnt[tid] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int t = blockIdx.x * 256 + tid; t < totalTasks; t += stride) {
        const int e = __ldg(&indices[t]);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
            atomicAdd(&sCnt[e], 1);
        }
    }
    __syncthreads();
    if (tid < experts) {
        const int c = sCnt[tid];
        if (c) atomicAdd(&expertCounts[tid], c);
    }
}

__global__ void Sm75MoePrefixDualBlocksKernel(const int32_t * __restrict__ expertCounts,
                                              int32_t * __restrict__ expertBlockStarts,
                                              int32_t * __restrict__ expertCursors,
                                              int32_t * __restrict__ blockExperts64,
                                              int32_t * __restrict__ blockStarts64,
                                              int32_t * __restrict__ blockExperts32,
                                              int32_t * __restrict__ blockStarts32,
                                              int32_t * __restrict__ numBlocksDual,
                                              int experts, int maxBlocks64, int maxBlocks32) {
    int blk64 = 0;
    int blk32 = 0;
    int pos = 0;
    for (int e = 0; e < experts; ++e) {
        const int c = expertCounts[e];
        expertBlockStarts[e] = pos;
        expertCursors[e] = 0;
        const int full64 = c >> 6;
        const int rem = c & 63;
        const int n64 = full64 + (rem > 32 ? 1 : 0);
        for (int b = 0; b < n64; ++b) {
            if (blk64 < maxBlocks64) {
                blockExperts64[blk64] = e;
                blockStarts64[blk64] = pos;
            }
            pos += 64;
            ++blk64;
        }
        if (rem >= 1 && rem <= 32) {
            if (blk32 < maxBlocks32) {
                blockExperts32[blk32] = e;
                blockStarts32[blk32] = pos;
            }
            pos += 32;
            ++blk32;
        }
    }
    numBlocksDual[0] = blk64;
    numBlocksDual[1] = blk32;
}

__global__ void Sm75MoeFillSentinelKernel(int32_t * __restrict__ sortedTasks, int sentinel, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sortedTasks[i] = sentinel;
}

__global__ void Sm75MoeScatterTasksInvKernel(const int32_t * __restrict__ indices,
                                             const int32_t * __restrict__ expertBlockStarts,
                                             int32_t * __restrict__ expertCursors,
                                             int32_t * __restrict__ sortedTasks,
                                             int32_t * __restrict__ invSortedTasks,
                                             int totalTasks, int experts) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= totalTasks) return;
    const int e = indices[t];
    if (static_cast<unsigned>(e) >= static_cast<unsigned>(experts)) {
        invSortedTasks[t] = -1;
        return;
    }
    const int pos = expertBlockStarts[e] + atomicAdd(&expertCursors[e], 1);
    sortedTasks[pos] = t;
    invSortedTasks[t] = pos;
}

__global__ void Sm75MoeScatterTasksKernel(const int32_t * __restrict__ indices,
                                          const int32_t * __restrict__ expertBlockStarts,
                                          int32_t * __restrict__ expertCursors,
                                          int32_t * __restrict__ sortedTasks,
                                          int totalTasks, int experts) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= totalTasks) return;
    const int e = __ldg(&indices[t]);
    if (static_cast<unsigned>(e) >= static_cast<unsigned>(experts)) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned activeMask = __activemask();
    const unsigned peerMask = __match_any_sync(activeMask, e);
    const int leader = __ffs(peerMask) - 1;
    const int lane = threadIdx.x & 31;
    const int rankInGroup = __popc(peerMask & ((1u << lane) - 1u));
    const int groupCnt = __popc(peerMask);
    int baseCur = 0;
    if (lane == leader) {
        baseCur = atomicAdd(&expertCursors[e], groupCnt);
    }
    baseCur = __shfl_sync(peerMask, baseCur, leader);
    sortedTasks[__ldg(&expertBlockStarts[e]) + baseCur + rankInGroup] = t;
#else
    const int pos = expertBlockStarts[e] + atomicAdd(&expertCursors[e], 1);
    sortedTasks[pos] = t;
#endif
}

__global__ void Sm75MoeFp32ToHalfKernel(const float * __restrict__ src, half * __restrict__ dst, int countPairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= countPairs) return;
    const float2 f = reinterpret_cast<const float2 *>(src)[idx];
    reinterpret_cast<half2 *>(dst)[idx] = __floats2half2_rn(f.x, f.y);
}

// Fused GateUp + SwiGLU dual-bucket SM75 Tensor Core kernel (BM=64 8-warp or BM=32 4-warp).
// Each CTA computes 64 gate cols + 64 matching up cols and writes SwiGLU(gate, up) directly to outAct,
// eliminating the intermediate gateUp buffer traffic and separate SwiGLU kernel.
template <int BM>
__global__ __launch_bounds__((BM == 64 ? 256 : 128), 2) void Sm75W8A16GateUpSwigluDualKernel(
    const half * __restrict__ A,
    uint8_t *const * __restrict__ bPtrs,
    float *const * __restrict__ bScalePtrs,
    half * __restrict__ outAct,
    const int32_t * __restrict__ sortedTaskIds,
    const int32_t * __restrict__ blockExperts,
    const int32_t * __restrict__ blockStarts,
    const int32_t * __restrict__ numBlocksPtr,
    int inter, int K, int topk, int numValidTasks, int scaleCols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int pidM = blockIdx.x;
    if (pidM >= *numBlocksPtr) return;
    const int expert = blockExperts[pidM];
    if (expert < 0) return;

    const int mBase = blockStarts[pidM];
    const int colBase = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = (BM == 64) ? (warp >> 2) : 0;
    const int warpN = warp & 3;
    constexpr int NT = (BM == 64) ? 256 : 128;

    __shared__ __align__(16) half sA[2][BM][32];
    __shared__ __align__(16) half sB[2][128][32]; // [0..63] = gate, [64..127] = up
    __shared__ int32_t sTask[BM];
    __shared__ int32_t sARow[BM];

    if (tid < BM) {
        const int t = sortedTaskIds[mBase + tid];
        sTask[tid] = t;
        sARow[tid] = (t < numValidTasks) ? (t / topk) : -1;
    }
    __syncthreads();

    const uint8_t *bGate = bPtrs[expert] + static_cast<size_t>(colBase) * K;
    const uint8_t *bUp = bPtrs[expert] + static_cast<size_t>(inter + colBase) * K;
    const float *sGate = bScalePtrs[expert] + static_cast<size_t>(colBase >> 7) * scaleCols;
    const float *sUp = bScalePtrs[expert] + static_cast<size_t>((inter + colBase) >> 7) * scaleCols;

    const int ldRowA = tid >> 2;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ (ldRowA & 3);
    const int aRow = sARow[ldRowA];

    auto loadStage = [&](int kBase, int stage) {
        *reinterpret_cast<uint4 *>(&sA[stage][ldRowA][ldSwizA * 8]) =
            (aRow >= 0) ? __ldg(reinterpret_cast<const uint4 *>(A + static_cast<size_t>(aRow) * K + kBase + ldColC * 8))
                        : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int it = 0; it < (512 / NT); ++it) {
            const int idx = tid + it * NT;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sw = c ^ (r & 3);
            const uint8_t *src = (r < 64) ? (bGate + static_cast<size_t>(r) * K + kBase + c * 8)
                                          : (bUp + static_cast<size_t>(r - 64) * K + kBase + c * 8);
            *reinterpret_cast<uint4 *>(&sB[stage][r][sw * 8]) =
                FastllmSm75Fp8Dequant8(__ldg(reinterpret_cast<const uint2 *>(src)));
        }
    };

    float totG[2][2][4] = {};
    float totU[2][2][4] = {};

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int rB = (lane & 7) + ((lane >> 4) * 8);
    const int cBBit = (lane >> 3) & 1;

    loadStage(0, 0);
    __syncthreads();

    int stage = 0;
    const int numK128 = K >> 7;
    for (int kg = 0; kg < numK128; ++kg) {
        const float scG = __ldg(&sGate[kg]) * 256.0f;
        const float scU = __ldg(&sUp[kg]) * 256.0f;
        float accG[2][2][4] = {};
        float accU[2][2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kNext = kg * 128 + ks * 32 + 32;
            const bool hasNext = (kNext < K);

            uint4 aP;
            uint2 rawB[512 / NT];
            if (hasNext) {
                aP = (aRow >= 0) ? __ldg(reinterpret_cast<const uint4 *>(A + static_cast<size_t>(aRow) * K + kNext + ldColC * 8))
                                 : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int it = 0; it < (512 / NT); ++it) {
                    const int idx = tid + it * NT;
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    const uint8_t *src = (r < 64) ? (bGate + static_cast<size_t>(r) * K + kNext + c * 8)
                                                  : (bUp + static_cast<size_t>(r - 64) * K + kNext + c * 8);
                    rawB[it] = __ldg(reinterpret_cast<const uint2 *>(src));
                }
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned aF[2][4];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int row = warpM * 32 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ (row & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                 : "r"(addr));
                }
                unsigned bFG[4], bFU[4];
                {
                    const int rowG = warpN * 16 + rB;
                    const int chG = (kh * 2 + cBBit) ^ (rowG & 3);
                    const uint32_t addrG = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][rowG][chG * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bFG[0]), "=r"(bFG[1]), "=r"(bFG[2]), "=r"(bFG[3])
                                 : "r"(addrG));
                    const int rowU = 64 + warpN * 16 + rB;
                    const int chU = (kh * 2 + cBBit) ^ (rowU & 3);
                    const uint32_t addrU = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][rowU][chU * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bFU[0]), "=r"(bFU[1]), "=r"(bFU[2]), "=r"(bFU[3])
                                 : "r"(addrU));
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[wm][0][0]), "+f"(accG[wm][0][1]), "+f"(accG[wm][0][2]), "+f"(accG[wm][0][3])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bFG[0]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bFG[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[wm][1][0]), "+f"(accG[wm][1][1]), "+f"(accG[wm][1][2]), "+f"(accG[wm][1][3])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bFG[2]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bFG[3]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[wm][0][0]), "+f"(accU[wm][0][1]), "+f"(accU[wm][0][2]), "+f"(accU[wm][0][3])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bFU[0]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bFU[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[wm][1][0]), "+f"(accU[wm][1][1]), "+f"(accU[wm][1][2]), "+f"(accU[wm][1][3])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bFU[2]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bFU[3]));
                }
            }

            if (hasNext) {
                const int nxt = stage ^ 1;
                *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
#pragma unroll
                for (int it = 0; it < (512 / NT); ++it) {
                    const int idx = tid + it * NT;
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    const int sw = c ^ (r & 3);
                    *reinterpret_cast<uint4 *>(&sB[nxt][r][sw * 8]) = FastllmSm75Fp8Dequant8(rawB[it]);
                }
                __syncthreads();
                stage = nxt;
            }
        }
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
#pragma unroll
            for (int wn = 0; wn < 2; ++wn)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    totG[wm][wn][i] += accG[wm][wn][i] * scG;
                    totU[wm][wn][i] += accU[wm][wn][i] * scU;
                }
    }

    auto swiglu = [](float g, float u) { return (g / (1.0f + __expf(-g))) * u; };
    const int g = lane >> 2;
    const int pair = 2 * (lane & 3);
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int r0 = warpM * 32 + wm * 16 + g;
        const int r1 = r0 + 8;
        const int t0 = sTask[r0];
        const int t1 = sTask[r1];
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int col = colBase + warpN * 16 + wn * 8 + pair;
            if (t0 < numValidTasks) {
                *reinterpret_cast<half2 *>(&outAct[static_cast<size_t>(t0) * inter + col]) = __floats2half2_rn(
                    swiglu(totG[wm][wn][0], totU[wm][wn][0]),
                    swiglu(totG[wm][wn][1], totU[wm][wn][1]));
            }
            if (t1 < numValidTasks) {
                *reinterpret_cast<half2 *>(&outAct[static_cast<size_t>(t1) * inter + col]) = __floats2half2_rn(
                    swiglu(totG[wm][wn][2], totU[wm][wn][2]),
                    swiglu(totG[wm][wn][3], totU[wm][wn][3]));
            }
        }
    }
#endif
}

// Dual-bucket SM75 Down projection + weighted atomic reduction (BM=64 8-warp or BM=32 4-warp).
template <int BM, int ReduceMode, bool SingleKGroup>
__global__ __launch_bounds__((BM == 64 ? 256 : 128), 2) void Sm75W8A16DownDualKernel(
    const half * __restrict__ A,
    uint8_t *const * __restrict__ bPtrs,
    float *const * __restrict__ bScalePtrs,
    half * __restrict__ C,
    float * __restrict__ fp32Out,
    const int32_t * __restrict__ sortedTaskIds,
    const int32_t * __restrict__ blockExperts,
    const int32_t * __restrict__ blockStarts,
    const int32_t * __restrict__ numBlocksPtr,
    const float * __restrict__ routeScores,
    int N, int K, int topk, int numValidTasks, int scaleCols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int pidM = blockIdx.x;
    if (pidM >= *numBlocksPtr) return;
    const int expert = blockExperts[pidM];
    if (expert < 0) return;

    const int mBase = blockStarts[pidM];
    const int nBase = blockIdx.y * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = (BM == 64) ? (warp >> 2) : 0;
    const int warpN = warp & 3;
    constexpr int NT = (BM == 64) ? 256 : 128;

    __shared__ __align__(16) half sA[2][BM][32];
    __shared__ __align__(16) half sB[2][128][32];
    __shared__ int32_t sTask[BM];

    if (tid < BM) {
        sTask[tid] = sortedTaskIds[mBase + tid];
    }
    __syncthreads();

    const uint8_t *bBase = bPtrs[expert] + static_cast<size_t>(nBase) * K;
    const float *sBase = bScalePtrs[expert] + static_cast<size_t>(nBase >> 7) * scaleCols;

    const int ldRowA = tid >> 2;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA >> 1) & 3);
    const int tRow = sTask[ldRowA];

    auto loadStage = [&](int kBase, int stage) {
        *reinterpret_cast<uint4 *>(&sA[stage][ldRowA][ldSwizA * 8]) =
            (tRow < numValidTasks) ? __ldg(reinterpret_cast<const uint4 *>(A + static_cast<size_t>(tRow) * K + kBase + ldColC * 8))
                                   : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int it = 0; it < (512 / NT); ++it) {
            const int idx = tid + it * NT;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int sw = c ^ (r & 3);
            *reinterpret_cast<uint4 *>(&sB[stage][r][sw * 8]) =
                FastllmSm75Fp8Dequant8(__ldg(reinterpret_cast<const uint2 *>(bBase + static_cast<size_t>(r) * K + kBase + c * 8)));
        }
    };

    float total[2][4][4] = {};

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int rB = (lane & 7) + ((lane >> 4) * 8);
    const int cBBit = (lane >> 3) & 1;

    loadStage(0, 0);
    __syncthreads();

    int stage = 0;
    const int numK128 = SingleKGroup ? 1 : (K >> 7);
    const float singleBScale = SingleKGroup ? (__ldg(&sBase[0]) * 256.0f) : 1.0f;
    for (int kg = 0; kg < numK128; ++kg) {
        const float bScale = SingleKGroup ? singleBScale : (__ldg(&sBase[kg]) * 256.0f);
        float accLocal[2][4][4] = {};
        auto &acc = SingleKGroup ? total : accLocal;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kNext = kg * 128 + ks * 32 + 32;
            const bool hasNext = SingleKGroup ? (ks < 3) : (kNext < K);

            uint4 aP;
            uint2 rawB[512 / NT];
            if (hasNext) {
                aP = (tRow < numValidTasks) ? __ldg(reinterpret_cast<const uint4 *>(A + static_cast<size_t>(tRow) * K + kNext + ldColC * 8))
                                            : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int it = 0; it < (512 / NT); ++it) {
                    const int idx = tid + it * NT;
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    rawB[it] = __ldg(reinterpret_cast<const uint2 *>(bBase + static_cast<size_t>(r) * K + kNext + c * 8));
                }
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned aF[2][4];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int row = warpM * 32 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ (row & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                 : "r"(addr));
                }
                unsigned bF[2][4];
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int row = warpN * 32 + wn * 16 + rB;
                    const int chunk = (kh * 2 + cBBit) ^ (row & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bF[wn][0]), "=r"(bF[wn][1]), "=r"(bF[wn][2]), "=r"(bF[wn][3])
                                 : "r"(addr));
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[wm][wn * 2][0]), "+f"(acc[wm][wn * 2][1]), "+f"(acc[wm][wn * 2][2]), "+f"(acc[wm][wn * 2][3])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bF[wn][0]),
                              "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bF[wn][1]));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[wm][wn * 2 + 1][0]), "+f"(acc[wm][wn * 2 + 1][1]), "+f"(acc[wm][wn * 2 + 1][2]), "+f"(acc[wm][wn * 2 + 1][3])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bF[wn][2]),
                              "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bF[wn][3]));
                    }
                }
            }

            if (hasNext) {
                const int nxt = stage ^ 1;
                *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
#pragma unroll
                for (int it = 0; it < (512 / NT); ++it) {
                    const int idx = tid + it * NT;
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    const int sw = c ^ (r & 3);
                    *reinterpret_cast<uint4 *>(&sB[nxt][r][sw * 8]) = FastllmSm75Fp8Dequant8(rawB[it]);
                }
                __syncthreads();
                stage = nxt;
            }
        }
        if constexpr (!SingleKGroup) {
#pragma unroll
            for (int wm = 0; wm < 2; ++wm)
#pragma unroll
                for (int wn = 0; wn < 4; ++wn)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        total[wm][wn][i] += accLocal[wm][wn][i] * bScale;
        }
    }

    const int g = lane >> 2;
    const int pair = 2 * (lane & 3);
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int r0 = warpM * 32 + wm * 16 + g;
        const int r1 = r0 + 8;
        const int t0 = sTask[r0];
        const int t1 = sTask[r1];
        const float sc0 = (t0 < numValidTasks) ? (SingleKGroup ? routeScores[t0] * singleBScale : routeScores[t0]) : 0.0f;
        const float sc1 = (t1 < numValidTasks) ? (SingleKGroup ? routeScores[t1] * singleBScale : routeScores[t1]) : 0.0f;
        if constexpr (ReduceMode == 1) {
            if (t0 < numValidTasks) {
                float *out0 = fp32Out + static_cast<size_t>(t0 / topk) * N + nBase + warpN * 32 + pair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(out0 + wn * 8, total[wm][wn][0] * sc0);
                    atomicAdd(out0 + wn * 8 + 1, total[wm][wn][1] * sc0);
                }
            }
            if (t1 < numValidTasks) {
                float *out1 = fp32Out + static_cast<size_t>(t1 / topk) * N + nBase + warpN * 32 + pair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(out1 + wn * 8, total[wm][wn][2] * sc1);
                    atomicAdd(out1 + wn * 8 + 1, total[wm][wn][3] * sc1);
                }
            }
        } else {
            if (t0 < numValidTasks) {
                half *out0 = C + static_cast<size_t>(t0 / topk) * N + nBase + warpN * 32 + pair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(reinterpret_cast<half2 *>(out0 + wn * 8),
                              __floats2half2_rn(total[wm][wn][0] * sc0, total[wm][wn][1] * sc0));
                }
            }
            if (t1 < numValidTasks) {
                half *out1 = C + static_cast<size_t>(t1 / topk) * N + nBase + warpN * 32 + pair;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    atomicAdd(reinterpret_cast<half2 *>(out1 + wn * 8),
                              __floats2half2_rn(total[wm][wn][2] * sc1, total[wm][wn][3] * sc1));
                }
            }
        }
    }
#endif
}

struct Sm75MoeScratch {
    int32_t *expertCounts = nullptr;
    int32_t *expertBlockStarts = nullptr;
    int32_t *expertCursors = nullptr;
    int32_t *blockExperts64 = nullptr;
    int32_t *blockStarts64 = nullptr;
    int32_t *blockExperts32 = nullptr;
    int32_t *blockStarts32 = nullptr;
    int32_t *tileLens = nullptr;
    int32_t *tileLens32 = nullptr;
    int32_t *workCounters = nullptr;
    int32_t *sortedTasks = nullptr;
    int32_t *invSortedTasks = nullptr;
    int32_t *numBlocksDual = nullptr; // [0]=numBlocks64, [1]=numBlocks32
    half *inputHalf = nullptr;
    half *act = nullptr;
    float *fp32Out = nullptr;
    float *fp32Tile = nullptr; // [maxBatch, 128] = 2.0 MiB L2-pinned
    int capExperts = 0;
    int capBlocks64 = 0;
    int capBlocks32 = 0;
    size_t capInputHalf = 0;
    size_t capAct = 0;
    size_t capFp32Out = 0;
    size_t capFp32Tile = 0;
};

static std::mutex g_sm75MoeScratchMutex;
static std::map<int, Sm75MoeScratch> g_sm75MoeScratch;

static Sm75MoeScratch *EnsureSm75MoeScratch(int dev, int experts, int maxBlocks64, int maxBlocks32,
                                            size_t inputHalfElems, size_t actElems, size_t fp32OutElems,
                                            size_t fp32TileElems = 0) {
    std::lock_guard<std::mutex> lock(g_sm75MoeScratchMutex);
    auto &s = g_sm75MoeScratch[dev];
    auto grow = [](auto *&ptr, auto &cap, auto need) -> bool {
        if (need == 0) return true;
        if (cap >= need && ptr != nullptr) return true;
        if (ptr) FastllmCudaFree(ptr);
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(FastllmCudaMalloc(size_t(need) * sizeof(*ptr)));
        if (!ptr) { cap = 0; return false; }
        cap = need;
        return true;
    };
    if (!s.numBlocksDual) {
        s.numBlocksDual = reinterpret_cast<int32_t *>(FastllmCudaMalloc(4 * sizeof(int32_t)));
        if (!s.numBlocksDual) return nullptr;
    }
    if (!s.workCounters) {
        s.workCounters = reinterpret_cast<int32_t *>(FastllmCudaMalloc(64 * sizeof(int32_t)));
        if (!s.workCounters) return nullptr;
    }
    int capExp = s.capExperts;
    if (!grow(s.expertCounts, capExp, experts)) return nullptr;
    capExp = s.capExperts;
    if (!grow(s.expertBlockStarts, capExp, experts)) return nullptr;
    capExp = s.capExperts;
    if (!grow(s.expertCursors, capExp, experts)) return nullptr;
    s.capExperts = capExp;

    int capBlk64 = s.capBlocks64;
    if (!grow(s.blockExperts64, capBlk64, maxBlocks64)) return nullptr;
    capBlk64 = s.capBlocks64;
    if (!grow(s.blockStarts64, capBlk64, maxBlocks64)) return nullptr;
    capBlk64 = s.capBlocks64;
    if (!grow(s.tileLens, capBlk64, maxBlocks64)) return nullptr;
    int capSorted = s.capBlocks64 * 64;
    if (!grow(s.sortedTasks, capSorted, maxBlocks64 * 64)) return nullptr;
    capSorted = s.capBlocks64 * 64;
    if (!grow(s.invSortedTasks, capSorted, maxBlocks64 * 64)) return nullptr;
    s.capBlocks64 = capBlk64;

    int capBlk32 = s.capBlocks32;
    if (!grow(s.blockExperts32, capBlk32, maxBlocks32)) return nullptr;
    capBlk32 = s.capBlocks32;
    if (!grow(s.blockStarts32, capBlk32, maxBlocks32)) return nullptr;
    capBlk32 = s.capBlocks32;
    if (!grow(s.tileLens32, capBlk32, maxBlocks32)) return nullptr;
    s.capBlocks32 = capBlk32;

    if (!grow(s.inputHalf, s.capInputHalf, inputHalfElems)) return nullptr;
    if (!grow(s.act, s.capAct, actElems)) return nullptr;
    if (!grow(s.fp32Out, s.capFp32Out, fp32OutElems)) return nullptr;
    if (!grow(s.fp32Tile, s.capFp32Tile, fp32TileElems)) return nullptr;
    return &s;
}
} // namespace

static bool RunSm75TensorCoreMoeImpl(const fastllm::Data &input, fastllm::Data &output,
                                     const fastllm::Data &index, const fastllm::Data &score,
                                     const fastllm::Data *sharedFp32,
                                     fastllm::Data **weights, int weightsBatch,
                                     int batch, int topk, int hidden, int inter) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if (FastllmCudaRuntimeArch() < 75 || batch <= 64 || topk <= 0 || hidden <= 0 || inter <= 0 ||
        (hidden % 128) != 0 || (inter % 128) != 0 ||
        (input.dataType != fastllm::DataType::FLOAT16 && input.dataType != fastllm::DataType::FLOAT32) ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || input.dims.size() < 2 || input.dims[0] != batch ||
        index.dataDevice != fastllm::DataDevice::CUDA || index.dataType != fastllm::DataType::INT32 ||
        index.cudaData == nullptr ||
        score.dataDevice != fastllm::DataDevice::CUDA || score.dataType != fastllm::DataType::FLOAT32 ||
        score.cudaData == nullptr) {
        return false;
    }
    if (sharedFp32 && (sharedFp32->dataDevice != fastllm::DataDevice::CUDA ||
                       (sharedFp32->dataType != fastllm::DataType::FLOAT32 &&
                        sharedFp32->dataType != fastllm::DataType::FLOAT16) ||
                       sharedFp32->cudaData == nullptr ||
                       sharedFp32->Count(0) != uint64_t(batch) * hidden)) {
        return false;
    }
    FastllmMoeFp8ExpertTable *table = nullptr;
    if (!FastllmGetMoeFp8ExpertTable(weights, weightsBatch, hidden, inter, table)) {
        return false;
    }
    if (table->gateBlockM != 128 || table->gateBlockK != 128 ||
        table->downBlockM != 128 || table->downBlockK != 128 || table->experts <= 0 || table->experts > 512) {
        return false;
    }

    const int experts = table->experts;
    const int totalTasks = batch * topk;
    const int maxBlocks64 = (totalTasks + experts * 63 + 63) / 64;
    const int maxBlocks32 = experts;
    const int dev = FastllmCudaGetDevice();
    const bool needInputCast = (input.dataType == fastllm::DataType::FLOAT32);
    static const bool useDirectAtomicDown = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MOE_DIRECT_ATOMIC_DOWN");
        return !(e && e[0] == '0');
    }();
    static const bool useBm128GateUp = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MOE_BM128");
        return !(e && e[0] == '0');
    }();
    const bool usePersistentL2 = (inter == 128 && experts <= 256 && (hidden / 128) <= 48 &&
                                  (useDirectAtomicDown ? (batch <= 8192) : (batch <= 4096)));
    const bool useHalf2Atomic = (!usePersistentL2 && sharedFp32 != nullptr);
    auto *scratch = EnsureSm75MoeScratch(
        dev, experts, maxBlocks64, maxBlocks32,
        needInputCast ? size_t(batch) * hidden : 0,
        size_t(totalTasks) * inter,
        (usePersistentL2 || useHalf2Atomic) ? 0 : size_t(batch) * hidden,
        (usePersistentL2 && !useDirectAtomicDown) ? size_t(batch) * 128 : 0);
    if (!scratch) return false;

    const bool inPlaceSharedHalf = (sharedFp32 != nullptr &&
                                    sharedFp32->dataType == fastllm::DataType::FLOAT16 &&
                                    output.dataDevice == fastllm::DataDevice::CUDA &&
                                    output.dataType == fastllm::DataType::FLOAT16 &&
                                    output.cudaData == sharedFp32->cudaData &&
                                    output.Count(0) == uint64_t(batch) * hidden);
    if (!inPlaceSharedHalf) {
        output.dataDevice = input.dataDevice;
        output.dataDeviceIds = input.dataDeviceIds;
        output.dataType = fastllm::DataType::FLOAT16;
        output.Resize({batch, hidden});
        output.Allocate(false);
    }

    void *cudaInputRaw = FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *)FastllmCudaPrepareOutput(output);
    const int32_t *cudaIdx = reinterpret_cast<const int32_t *>(index.cudaData);
    const float *cudaScore = reinterpret_cast<const float *>(score.cudaData);
    cudaStream_t stream = cudaStreamPerThread;

    half *cudaInput = nullptr;
    if (needInputCast) {
        Sm75MoeFp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float *>(cudaInputRaw), scratch->inputHalf, (batch * hidden) / 2);
        cudaInput = scratch->inputHalf;
    } else {
        cudaInput = reinterpret_cast<half *>(cudaInputRaw);
    }

    cudaMemsetAsync(scratch->expertCounts, 0, size_t(experts) * sizeof(int32_t), stream);

    if (usePersistentL2) {
        static const bool usePinnedSortedDown = []() {
            const char *e = std::getenv("FASTLLM_QWEN4_MOE_SORTED_DOWN");
            return !(e && e[0] == '0');
        }();
        static const bool moeProf = std::getenv("FASTLLM_QWEN4_MOE_PROFILE") != nullptr;
        const bool doMoeProf = moeProf && (dev == 0) && (batch >= 512);
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
        if (doMoeProf) {
            cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3);
            cudaEventRecord(ev0, stream);
        }

        if (useDirectAtomicDown && (hidden % 128) == 0) {
            if (!inPlaceSharedHalf) {
                if (sharedFp32 && sharedFp32->dataType == fastllm::DataType::FLOAT16) {
                    cudaMemcpyAsync(cudaOutput, sharedFp32->cudaData,
                                    size_t(batch) * hidden * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                } else if (sharedFp32 && sharedFp32->dataType == fastllm::DataType::FLOAT32) {
                    Sm75MoeFp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float *>(sharedFp32->cudaData), cudaOutput, (batch * hidden) / 2);
                } else {
                    cudaMemsetAsync(cudaOutput, 0, size_t(batch) * hidden * sizeof(half), stream);
                }
            }
            static const bool gateUpUnified = []() {
                const char *e = std::getenv("FASTLLM_SM75_GATEUP_UNIFIED");
                return !(e && e[0] == '0');
            }();
            static const bool gateUpKeepARaw = []() {
                const char *e = std::getenv("FASTLLM_SM75_GATEUP_KEEP_ARAW");
                return (e && e[0] == '1');
            }();
            static const bool gateUp1Cta = []() {
                const char *e = std::getenv("FASTLLM_SM75_GATEUP_1CTA");
                return !(e && e[0] == '0');
            }();
            static const bool gateUpPrefetchA = []() {
                const char *e = std::getenv("FASTLLM_SM75_GATEUP_PREFETCH_A");
                return !(e && e[0] == '0');
            }();
            static const bool useDownBm128 = []() {
                const char *e = std::getenv("FASTLLM_SM75_DOWN_BM128");
                return !(e && e[0] == '0');
            }();
            static const bool useDownCoalescedEpi = []() {
                const char *e = std::getenv("FASTLLM_SM75_DOWN_COALESCED_EPI");
                return !(e && e[0] == '0');
            }();
            static const bool useDownEpi8 = []() {
                const char *e = std::getenv("FASTLLM_SM75_DOWN_EPI8");
                return e && e[0] == '1';
            }();
            static thread_local int sm75MoeInitDev = -1;
            static thread_local int sm75SmCount = 56;
            static thread_local int sm75PersistGrid = 112;
            if (sm75MoeInitDev != dev) {
                int smCount = 56;
                cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
                // 32 KiB SMEM + 64 KiB L1 carveout (0%) when 1 CTA/SM -> 2x L1 for random-row A, 0 2-CTA L2 thrash!
                const int guCarve = gateUp1Cta ? 0 : 100;
                cudaFuncSetAttribute(Sm75W8A16GateUpSwigluPersistent128x128Kernel<true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, guCarve);
                cudaFuncSetAttribute(Sm75W8A16GateUpSwigluPersistent128x128Kernel<false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, guCarve);
                cudaFuncSetAttribute(Sm75W8A16GateUpSwigluUnifiedKernel<true, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                cudaFuncSetAttribute(Sm75W8A16GateUpSwigluUnifiedKernel<true, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 0);
                cudaFuncSetAttribute(Sm75W8A16DownDirectHalf2Atomic128Kernel<true, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Sm75W8A16DownDirectHalf2Atomic128Kernel<true, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
                cudaFuncSetAttribute(Sm75W8A16DownDirectHalf2Atomic128Kernel<true, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Sm75W8A16DownDirectHalf2Atomic128Kernel<false, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                sm75SmCount = std::max(16, smCount);
                sm75PersistGrid = std::max(32, smCount * 2);
                sm75MoeInitDev = dev;
            }
            const int numDownNTiles = hidden / 128;
            static const int downBandNTiles = [&]() {
                const char *e = std::getenv("FASTLLM_SM75_DOWN_BAND_NTILES");
                if (e && e[0]) { int v = atoi(e); return (v >= 1 && v <= 16) ? v : 4; }
                return (useDownBm128 && useDownCoalescedEpi) ? 2 : 4; // 2 MiB (50% L2) optimal for 128B-coalesced red.f16x2
            }();
            const int l2CapBand = std::max(1, (4 << 20) / std::max(1, batch * 256));
            const int effBand = (batch <= 1024) ? numDownNTiles : std::min(numDownNTiles, std::min(downBandNTiles, l2CapBand));
            const int numDownBands = (numDownNTiles + effBand - 1) / effBand;
            if (experts <= 256 && totalTasks >= 4096) {
                Sm75MoeCountSmemKernel<<<32, 256, 0, stream>>>(
                    cudaIdx, scratch->expertCounts, totalTasks, experts);
            } else {
                Sm75MoeCountKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
                    cudaIdx, scratch->expertCounts, totalTasks, experts);
            }
            if (useBm128GateUp) {
                Sm75MoeBuildTilesTripleKernel<<<1, 256, 0, stream>>>(
                    scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
                    scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                    scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                    scratch->numBlocksDual, scratch->workCounters,
                    experts, maxBlocks64, maxBlocks32, 3 + numDownBands);
            } else {
                Sm75MoeBuildTilesDualKernel<<<1, 256, 0, stream>>>(
                    scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
                    scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                    scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                    scratch->numBlocksDual, scratch->workCounters,
                    experts, maxBlocks64, maxBlocks32, 3 + numDownBands);
            }
            Sm75MoeScatterTasksKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
                cudaIdx, scratch->expertBlockStarts, scratch->expertCursors,
                scratch->sortedTasks, totalTasks, experts);
            if (doMoeProf) cudaEventRecord(ev1, stream);

            if (useBm128GateUp) {
                const int guGrid = gateUp1Cta ? sm75SmCount : sm75PersistGrid;
                if (gateUpUnified && gateUpPrefetchA) {
                    if (gateUpKeepARaw) {
                        Sm75W8A16GateUpSwigluUnifiedKernel<true, true><<<sm75SmCount, 256, 0, stream>>>(
                            cudaInput, table->gateWeights, table->gateScales, scratch->act,
                            scratch->sortedTasks,
                            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                            scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
                    } else {
                        Sm75W8A16GateUpSwigluUnifiedKernel<true, false><<<sm75SmCount, 256, 0, stream>>>(
                            cudaInput, table->gateWeights, table->gateScales, scratch->act,
                            scratch->sortedTasks,
                            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                            scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
                    }
                } else {
                    if (gateUpPrefetchA) {
                        Sm75W8A16GateUpSwigluPersistent128x128Kernel<true><<<guGrid, 256, 0, stream>>>(
                            cudaInput, table->gateWeights, table->gateScales, scratch->act,
                            scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
                    } else {
                        Sm75W8A16GateUpSwigluPersistent128x128Kernel<false><<<guGrid, 256, 0, stream>>>(
                            cudaInput, table->gateWeights, table->gateScales, scratch->act,
                            scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
                    }
                    Sm75W8A16GateUpSwigluPersistent128Kernel<true><<<sm75PersistGrid, 256, 0, stream>>>(
                        cudaInput, table->gateWeights, table->gateScales, scratch->act,
                        scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                        scratch->numBlocksDual + 1, scratch->workCounters + 1, hidden, topk, hidden / 128,
                        scratch->numBlocksDual);
                    Sm75W8A16GateUpSwigluPersistent32Kernel<<<sm75PersistGrid, 256, 0, stream>>>(
                        cudaInput, table->gateWeights, table->gateScales, scratch->act,
                        scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                        scratch->numBlocksDual + 2, scratch->workCounters + 2, hidden, topk, hidden / 128);
                }
            } else {
                Sm75W8A16GateUpSwigluPersistent128Kernel<true><<<sm75PersistGrid, 256, 0, stream>>>(
                    cudaInput, table->gateWeights, table->gateScales, scratch->act,
                    scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                    scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
                Sm75W8A16GateUpSwigluPersistent32Kernel<<<sm75PersistGrid, 256, 0, stream>>>(
                    cudaInput, table->gateWeights, table->gateScales, scratch->act,
                    scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                    scratch->numBlocksDual + 1, scratch->workCounters + 1, hidden, topk, hidden / 128);
            }
            if (doMoeProf) cudaEventRecord(ev2, stream);
            // Wave 2b: Fire Zero-Bubble Mid-Block HC(h)+AG(h) hook right between GateUp and Down so AG(h) overlaps Down!
            if (batch >= 1024) {
                FastllmCudaFireQwen4MidHalfHook();
            }

            // BuildTilesDual wrote [0]=n64, [1]=n32 -> map to [0]=0 (n128), [1]=n64, [2]=n32 for unified Down!
            if (!useBm128GateUp) {
                cudaMemcpyAsync(scratch->numBlocksDual + 2, scratch->numBlocksDual + 1, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(scratch->numBlocksDual + 1, scratch->numBlocksDual + 0, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
                cudaMemsetAsync(scratch->numBlocksDual + 0, 0, sizeof(int32_t), stream);
            }
            for (int b = 0; b < numDownBands; ++b) {
                const int nSt = b * effBand;
                const int nEn = std::min(numDownNTiles, nSt + effBand);
                if (useDownBm128) {
                    if (useDownCoalescedEpi && useDownEpi8) {
                        Sm75W8A16DownDirectHalf2Atomic128Kernel<true, true><<<sm75SmCount, 512, 8192, stream>>>(
                            scratch->act, table->downWeights, table->downScales, cudaOutput,
                            scratch->sortedTasks,
                            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                            scratch->numBlocksDual, scratch->workCounters + 3 + b, cudaScore, hidden, topk,
                            nSt, nEn);
                    } else if (useDownCoalescedEpi) {
                        Sm75W8A16DownDirectHalf2Atomic128Kernel<true, false><<<sm75SmCount, 512, 0, stream>>>(
                            scratch->act, table->downWeights, table->downScales, cudaOutput,
                            scratch->sortedTasks,
                            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                            scratch->numBlocksDual, scratch->workCounters + 3 + b, cudaScore, hidden, topk,
                            nSt, nEn);
                    } else {
                        Sm75W8A16DownDirectHalf2Atomic128Kernel<false, false><<<sm75SmCount, 512, 0, stream>>>(
                            scratch->act, table->downWeights, table->downScales, cudaOutput,
                            scratch->sortedTasks,
                            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                            scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                            scratch->numBlocksDual, scratch->workCounters + 3 + b, cudaScore, hidden, topk,
                            nSt, nEn);
                    }
                } else {
                    Sm75W8A16DownDirectHalf2AtomicKernel<<<sm75PersistGrid, 256, 0, stream>>>(
                        scratch->act, table->downWeights, table->downScales, cudaOutput,
                        scratch->sortedTasks,
                        scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                        scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                        scratch->numBlocksDual, scratch->workCounters + 3 + b, cudaScore, hidden, topk,
                        nSt, nEn);
                }
            }
            if (doMoeProf) {
                cudaEventRecord(ev3, stream);
                cudaEventSynchronize(ev3);
                float tPrep = 0, tGu = 0, tDn = 0;
                cudaEventElapsedTime(&tPrep, ev0, ev1);
                cudaEventElapsedTime(&tGu, ev1, ev2);
                cudaEventElapsedTime(&tDn, ev2, ev3);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
                static double sPrep = 0, sGu = 0, sDn = 0;
                static int sCnt = 0;
                sPrep += tPrep; sGu += tGu; sDn += tDn;
                if (++sCnt == 40) {
                    printf("[MoeKerProf40] tok=%d prep=%.2fms gateUp=%.2fms down+red=%.2fms sum=%.2fms\n",
                           batch, sPrep, sGu, sDn, sPrep + sGu + sDn);
                    fflush(stdout);
                    sPrep = sGu = sDn = 0; sCnt = 0;
                }
            }
            FastllmCudaFinishInput(input, cudaInputRaw);
            FastllmCudaFinishOutput(output, cudaOutput);
            return cudaPeekAtLastError() == cudaSuccess;
        }

        const size_t sortedOutBytes = size_t(totalTasks) * 256 * sizeof(half);
        size_t sortedOutAvail = 0;
        bool ownSortedOut = false;
        void *sortedOutRaw = (usePinnedSortedDown && (hidden % 256) == 0)
            ? FastllmBorrowCudaTempBuffer(sortedOutBytes, &sortedOutAvail, &ownSortedOut)
            : nullptr;

        if (sortedOutRaw && sortedOutAvail >= sortedOutBytes) {
            const int numPasses = hidden / 256;
            Sm75MoeCountKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
                cudaIdx, scratch->expertCounts, totalTasks, experts);
            Sm75MoeBuildTilesDualKernel<<<1, 256, 0, stream>>>(
                scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
                scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                scratch->numBlocksDual, scratch->workCounters,
                experts, maxBlocks64, maxBlocks32, 2 + numPasses);
            Sm75MoeScatterTasksInvKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
                cudaIdx, scratch->expertBlockStarts, scratch->expertCursors,
                scratch->sortedTasks, scratch->invSortedTasks, totalTasks, experts);
            if (doMoeProf) cudaEventRecord(ev1, stream);

            // 1. Dual 0-spill Persistent GateUp+SwiGLU writing sorted contiguous act[mBase+r]
            Sm75W8A16GateUpSwigluPersistent128Kernel<true><<<112, 256, 0, stream>>>(
                cudaInput, table->gateWeights, table->gateScales, scratch->act,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
            Sm75W8A16GateUpSwigluPersistent32Kernel<<<112, 256, 0, stream>>>(
                cudaInput, table->gateWeights, table->gateScales, scratch->act,
                scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                scratch->numBlocksDual + 1, scratch->workCounters + 1, hidden, topk, hidden / 128);
            if (doMoeProf) cudaEventRecord(ev2, stream);

            // 2. Zero-Atomic Pinned-sA Sorted Down (8 passes x 256 cols, 16 MiB borrowed temp buf) + 100% FP32 Reduce8!
            half *sortedOut = reinterpret_cast<half *>(sortedOutRaw);
            const int redBlocks = std::min(168, (batch * 32 + 255) / 256);
            const int shMode = !sharedFp32 ? 0 : (sharedFp32->dataType == fastllm::DataType::FLOAT16 ? 1 : 2);
            const void *shPtr = sharedFp32 ? sharedFp32->cudaData : nullptr;
            for (int p = 0; p < numPasses; ++p) {
                Sm75W8A16DownPinnedSorted256Kernel<<<112, 256, 0, stream>>>(
                    scratch->act, table->downWeights, table->downScales, sortedOut,
                    scratch->sortedTasks,
                    scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                    scratch->blockExperts32, scratch->blockStarts32, scratch->tileLens32,
                    scratch->numBlocksDual, scratch->workCounters + 2 + p, cudaScore, p);
                if (shMode == 1) {
                    Sm75MoeReduce8AddSharedKernel<1><<<redBlocks, 256, 0, stream>>>(
                        sortedOut, scratch->invSortedTasks, shPtr, cudaOutput, batch, hidden, topk, p * 256);
                } else if (shMode == 2) {
                    Sm75MoeReduce8AddSharedKernel<2><<<redBlocks, 256, 0, stream>>>(
                        sortedOut, scratch->invSortedTasks, shPtr, cudaOutput, batch, hidden, topk, p * 256);
                } else {
                    Sm75MoeReduce8AddSharedKernel<0><<<redBlocks, 256, 0, stream>>>(
                        sortedOut, scratch->invSortedTasks, nullptr, cudaOutput, batch, hidden, topk, p * 256);
                }
            }
            if (doMoeProf) {
                cudaEventRecord(ev3, stream);
                cudaEventSynchronize(ev3);
                float tPrep = 0, tGu = 0, tDn = 0;
                cudaEventElapsedTime(&tPrep, ev0, ev1);
                cudaEventElapsedTime(&tGu, ev1, ev2);
                cudaEventElapsedTime(&tDn, ev2, ev3);
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
                static double sPrep = 0, sGu = 0, sDn = 0;
                static int sCnt = 0;
                sPrep += tPrep; sGu += tGu; sDn += tDn;
                if (++sCnt == 40) {
                    printf("[MoeKerProf40] tok=%d prep=%.2fms gateUp=%.2fms down+red=%.2fms sum=%.2fms\n",
                           batch, sPrep, sGu, sDn, sPrep + sGu + sDn);
                    fflush(stdout);
                    sPrep = sGu = sDn = 0; sCnt = 0;
                }
            }
            if (ownSortedOut) DeviceSync();
            FastllmReleaseCudaTempBuffer(sortedOutRaw, ownSortedOut);
            FastllmCudaFinishInput(input, cudaInputRaw);
            FastllmCudaFinishOutput(output, cudaOutput);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        if (sortedOutRaw) {
            if (ownSortedOut) DeviceSync();
            FastllmReleaseCudaTempBuffer(sortedOutRaw, ownSortedOut);
        }

        const int numNTiles = hidden / 128;
        cudaMemsetAsync(scratch->fp32Tile, 0, size_t(batch) * 128 * sizeof(float), stream);
        Sm75MoeCountKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
            cudaIdx, scratch->expertCounts, totalTasks, experts);
        Sm75MoeBuildTilesKernel<<<1, 256, 0, stream>>>(
            scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
            scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
            scratch->numBlocksDual, scratch->workCounters, experts, maxBlocks64, numNTiles);
        Sm75MoeScatterTasksKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
            cudaIdx, scratch->expertBlockStarts, scratch->expertCursors,
            scratch->sortedTasks, totalTasks, experts);
        if (doMoeProf) cudaEventRecord(ev1, stream);

        // 1. Persistent 112-CTA GateUp+SwiGLU (ALL 128G+128U in 1 CTA, raw FP8 SMEM, 100% FP32 accum)
        Sm75W8A16GateUpSwigluPersistent128Kernel<false><<<112, 256, 0, stream>>>(
            cudaInput, table->gateWeights, table->gateScales, scratch->act,
            scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
            scratch->numBlocksDual, scratch->workCounters, hidden, topk, hidden / 128);
        if (doMoeProf) cudaEventRecord(ev2, stream);

        // 2. L2-Pinned N-First Down (168 persistent CTAs = 56 SMs x 3 CTAs/SM, 2 MiB FP32 tile pinned in 4 MiB L2)
        const int flushBlocks = std::min(168, (batch * 64 + 255) / 256);
        const int shMode = !sharedFp32 ? 0 : (sharedFp32->dataType == fastllm::DataType::FLOAT16 ? 1 : 2);
        const void *shPtr = sharedFp32 ? sharedFp32->cudaData : nullptr;
        for (int nt = 0; nt < numNTiles; ++nt) {
            Sm75W8A16DownL2Pinned128Kernel<<<168, 256, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, scratch->fp32Tile,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64, scratch->tileLens,
                scratch->numBlocksDual, scratch->workCounters + 1 + nt, cudaScore, nt, topk);
            if (shMode == 1) {
                Sm75MoeL2FlushAddSharedZeroKernel<1><<<flushBlocks, 256, 0, stream>>>(
                    scratch->fp32Tile, shPtr, cudaOutput, batch, hidden, nt * 128);
            } else if (shMode == 2) {
                Sm75MoeL2FlushAddSharedZeroKernel<2><<<flushBlocks, 256, 0, stream>>>(
                    scratch->fp32Tile, shPtr, cudaOutput, batch, hidden, nt * 128);
            } else {
                Sm75MoeL2FlushAddSharedZeroKernel<0><<<flushBlocks, 256, 0, stream>>>(
                    scratch->fp32Tile, nullptr, cudaOutput, batch, hidden, nt * 128);
            }
        }
        if (doMoeProf) {
            cudaEventRecord(ev3, stream);
            cudaEventSynchronize(ev3);
            float tPrep = 0, tGu = 0, tDn = 0;
            cudaEventElapsedTime(&tPrep, ev0, ev1);
            cudaEventElapsedTime(&tGu, ev1, ev2);
            cudaEventElapsedTime(&tDn, ev2, ev3);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
            static double sPrep = 0, sGu = 0, sDn = 0;
            static int sCnt = 0;
            sPrep += tPrep; sGu += tGu; sDn += tDn;
            if (++sCnt == 40) {
                printf("[MoeKerProf40] tok=%d prep=%.2fms gateUp=%.2fms down+flush=%.2fms sum=%.2fms\n",
                       batch, sPrep, sGu, sDn, sPrep + sGu + sDn);
                fflush(stdout);
                sPrep = sGu = sDn = 0; sCnt = 0;
            }
        }
        FastllmCudaFinishInput(input, cudaInputRaw);
        FastllmCudaFinishOutput(output, cudaOutput);
        return cudaPeekAtLastError() == cudaSuccess;
    }

    if (useHalf2Atomic) {
        if (sharedFp32->dataType == fastllm::DataType::FLOAT16) {
            if (static_cast<const void *>(sharedFp32->cudaData) != static_cast<const void *>(cudaOutput)) {
                cudaMemcpyAsync(cudaOutput, sharedFp32->cudaData,
                                size_t(batch) * hidden * sizeof(half), cudaMemcpyDeviceToDevice, stream);
            }
        } else {
            // Initialize output directly with sharedOutput (FP32 -> FP16); saves 32MB fp32Out memset + join!
            Sm75MoeFp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float *>(sharedFp32->cudaData), cudaOutput, (batch * hidden) / 2);
        }
    } else {
        cudaMemsetAsync(scratch->fp32Out, 0, size_t(batch) * hidden * sizeof(float), stream);
    }

    Sm75MoeCountKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
        cudaIdx, scratch->expertCounts, totalTasks, experts);
    Sm75MoePrefixDualBlocksKernel<<<1, 1, 0, stream>>>(
        scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
        scratch->blockExperts64, scratch->blockStarts64,
        scratch->blockExperts32, scratch->blockStarts32,
        scratch->numBlocksDual, experts, maxBlocks64, maxBlocks32);
    Sm75MoeFillSentinelKernel<<<(maxBlocks64 * 64 + 255) / 256, 256, 0, stream>>>(
        scratch->sortedTasks, totalTasks, maxBlocks64 * 64);
    Sm75MoeScatterTasksKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
        cudaIdx, scratch->expertBlockStarts, scratch->expertCursors,
        scratch->sortedTasks, totalTasks, experts);

    // 1. Fused GateUp + SwiGLU directly into scratch->act (Dual-Bucket: BM=64 + BM=32 remainder)
    const int gateUpGridY = inter / 64;
    Sm75W8A16GateUpSwigluDualKernel<64><<<dim3(maxBlocks64, gateUpGridY), 256, 0, stream>>>(
        cudaInput, table->gateWeights, table->gateScales, scratch->act,
        scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64,
        scratch->numBlocksDual, inter, hidden, topk, totalTasks, hidden / 128);
    Sm75W8A16GateUpSwigluDualKernel<32><<<dim3(maxBlocks32, gateUpGridY), 128, 0, stream>>>(
        cudaInput, table->gateWeights, table->gateScales, scratch->act,
        scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32,
        scratch->numBlocksDual + 1, inter, hidden, topk, totalTasks, hidden / 128);

    // 2. Down + weighted atomic reduce (Dual-Bucket: BM=64 + BM=32 remainder)
    const int downGridY = hidden / 128;
    if (useHalf2Atomic) {
        if (inter == 128) {
            Sm75W8A16DownDualKernel<64, 2, true><<<dim3(maxBlocks64, downGridY), 256, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, cudaOutput, nullptr,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64,
                scratch->numBlocksDual, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
            Sm75W8A16DownDualKernel<32, 2, true><<<dim3(maxBlocks32, downGridY), 128, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, cudaOutput, nullptr,
                scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32,
                scratch->numBlocksDual + 1, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
        } else {
            Sm75W8A16DownDualKernel<64, 2, false><<<dim3(maxBlocks64, downGridY), 256, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, cudaOutput, nullptr,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64,
                scratch->numBlocksDual, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
            Sm75W8A16DownDualKernel<32, 2, false><<<dim3(maxBlocks32, downGridY), 128, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, cudaOutput, nullptr,
                scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32,
                scratch->numBlocksDual + 1, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
        }
    } else {
        if (inter == 128) {
            Sm75W8A16DownDualKernel<64, 1, true><<<dim3(maxBlocks64, downGridY), 256, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, nullptr, scratch->fp32Out,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64,
                scratch->numBlocksDual, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
            Sm75W8A16DownDualKernel<32, 1, true><<<dim3(maxBlocks32, downGridY), 128, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, nullptr, scratch->fp32Out,
                scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32,
                scratch->numBlocksDual + 1, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
        } else {
            Sm75W8A16DownDualKernel<64, 1, false><<<dim3(maxBlocks64, downGridY), 256, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, nullptr, scratch->fp32Out,
                scratch->sortedTasks, scratch->blockExperts64, scratch->blockStarts64,
                scratch->numBlocksDual, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
            Sm75W8A16DownDualKernel<32, 1, false><<<dim3(maxBlocks32, downGridY), 128, 0, stream>>>(
                scratch->act, table->downWeights, table->downScales, nullptr, scratch->fp32Out,
                scratch->sortedTasks, scratch->blockExperts32, scratch->blockStarts32,
                scratch->numBlocksDual + 1, cudaScore, hidden, inter, topk, totalTasks, inter / 128);
        }
        Sm75MoeFp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
            scratch->fp32Out, cudaOutput, (batch * hidden) / 2);
    }

    FastllmCudaFinishInput(input, cudaInputRaw);
    FastllmCudaFinishOutput(output, cudaOutput);
    return cudaPeekAtLastError() == cudaSuccess;
#endif
}

bool FastllmCudaHalfMergeMOEFP8E4M3Sm75TensorCore(const fastllm::Data &input, fastllm::Data &output,
                                                  const fastllm::Data &index, const fastllm::Data &score,
                                                  fastllm::Data **weights, int weightsBatch,
                                                  int batch, int topk, int hidden, int inter) {
    return RunSm75TensorCoreMoeImpl(input, output, index, score, nullptr,
                                    weights, weightsBatch, batch, topk, hidden, inter);
}

bool FastllmCudaSm75TensorCoreMoeAddShared(const fastllm::Data &input, const fastllm::Data &index,
                                           const fastllm::Data &score, const fastllm::Data &shared,
                                           fastllm::Data &output, fastllm::Data **weights, int weightsBatch) {
    if (input.dims.size() != 2 || index.dims.size() < 2 || weightsBatch < 4 || weights[2] == nullptr ||
        weights[2]->dataType != fastllm::DataType::FP8_E4M3) {
        return false;
    }
    return RunSm75TensorCoreMoeImpl(input, output, index, score, &shared,
                                    weights, weightsBatch,
                                    input.dims[0], index.dims[1], input.dims[1], weights[2]->dims[0] / 2);
}
