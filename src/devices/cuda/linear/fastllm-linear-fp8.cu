#include "../ernie55/dispatch.h"
#include "devices/cuda/fastllm-cuda-launch.cuh"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/cuda/fastllm-kernel-benchmark.cuh"
#include <climits>
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#include "devices/cuda/fastllm-fp8-block-batch.cuh"
#include <stdexcept>
#include "devices/cuda/fastllm-fp8-small-t.cuh"
#include "devices/cuda/fastllm-fp8-sm70.cuh"
//
// Created by huangyuyang on 2/6/26.
//

#include "fastllm-cuda.cuh"
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
#include "devices/cuda/fastllm-fp8-small-sm120.h"
#endif
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-mxfp8-projection.h"
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-fp8.h"
#include "devices/cuda/fastllm-awq-sm70.cuh"

#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <cuda_fp8.h>
#include "devices/cuda/fastllm-fp8-row.cuh"
#include <cstdlib>
#include "fastllm-native-lowbit-prefill.cuh"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "../fastllm-hybrid-prefill.cuh"
#include "../fastllm-gguf-dequant.cuh"
#ifndef USE_ROCM
#include "../fastllm-mxfp4-math.cuh"
#include "fastllm-nvfp4-s884.cuh"
#ifndef CUDA_NO_TENSOR_CORE
#include "fastllm-nvfp4-wide-sm75.cuh"
#endif
#include "fastllm-fp8-block-sm70.cuh"
#endif

#ifdef __CUDACC__
#include <cuda_bf16.h>
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
#include <cooperative_groups.h>
#endif
#endif

typedef union __align__(16) _union_bf16_4_fp8 {
    uint2 in;
    __nv_bfloat16 out[4];
    __nv_bfloat162 out2[2];
    __device__ _union_bf16_4_fp8() {
      // Do nothing
    }
} union_bf16_4_fp8;

template <typename T>
__device__ __forceinline__ float FastllmFp8QuantLoad(const T *input,
                                                     size_t index);

template <>
__device__ __forceinline__ float FastllmFp8QuantLoad(
        const half *input, size_t index) {
    return __half2float(input[index]);
}

template <>
__device__ __forceinline__ float FastllmFp8QuantLoad(
        const __nv_bfloat16 *input, size_t index) {
    return __bfloat162float(input[index]);
}

template <typename T>
__global__ void FastllmQuantizeLinearWeightFP8E4M3Block128Kernel(
        const T *input, uint8_t *output, int rows, int columns,
        int packedRowBytes, int blocksPerRow, int totalBlocks) {
    constexpr int warpsPerBlock = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int tile = blockIdx.x * warpsPerBlock + warp;
    const int tileStride = gridDim.x * warpsPerBlock;

    for (; tile < totalBlocks; tile += tileStride) {
        int row = tile / blocksPerRow;
        int columnBlock = tile - row * blocksPerRow;
        int columnStart = columnBlock * 128;
        float localMax = 0.0f;
#pragma unroll
        for (int i = lane; i < 128; i += 32) {
            float value = FastllmFp8QuantLoad(
                input, (size_t)row * columns + columnStart + i);
            localMax = fmaxf(localMax, fabsf(value));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localMax = fmaxf(
                localMax, __shfl_down_sync(0xffffffff, localMax, offset));
        }
        float scale = __shfl_sync(0xffffffff, localMax, 0) / 448.0f;
        if (!(scale > 0.0f)) {
            scale = 1.0f;
        }

        uint8_t *packedBlock = output + (size_t)row * packedRowBytes +
                               (size_t)columnBlock * (128 + sizeof(float));
        if (lane == 0) {
            *reinterpret_cast<float*>(packedBlock + 128) = scale;
        }
        float inverseScale = 1.0f / scale;
#pragma unroll
        for (int i = lane; i < 128; i += 32) {
            float value = FastllmFp8QuantLoad(
                input, (size_t)row * columns + columnStart + i);
            packedBlock[i] = (uint8_t)__nv_cvt_float_to_fp8(
                value * inverseScale, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

bool FastllmCudaQuantizeLinearWeightFP8E4M3Block128(
        const fastllm::Data &input, fastllm::Data &output) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || input.dims.size() != 2 ||
        input.dims[0] <= 0 || input.dims[1] <= 0 ||
        input.dims[1] % 128 != 0 ||
        (input.dataType != fastllm::DataType::FLOAT16 &&
         input.dataType != fastllm::DataType::BFLOAT16) ||
        input.dataDeviceIds.empty()) {
        return false;
    }

    int device = input.dataDeviceIds[0];
    cudaSetDevice(device);
    output.FreeSpace();
    output.dataType = fastllm::DataType::FP8_E4M3_BLOCK_128;
    output.UpdateUnitSize();
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataDeviceIds = {device};
    output.directMemory = true;
    output.Resize(input.dims);
    output.Allocate(false);
    if (output.cudaData == nullptr) {
        return false;
    }

    int rows = input.dims[0];
    int columns = input.dims[1];
    int blocksPerRow = columns / 128;
    int packedRowBytes = columns + blocksPerRow * (int)sizeof(float);
    int totalBlocks = rows * blocksPerRow;
    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        cudaGetLastError();
        output.FreeSpace();
        return false;
    }
    int grid = std::max(1, std::min(totalBlocks,
                                    properties.multiProcessorCount * 8));
    if (input.dataType == fastllm::DataType::FLOAT16) {
        FastllmQuantizeLinearWeightFP8E4M3Block128Kernel<<<grid, 256>>>(
            (const half*)input.cudaData, (uint8_t*)output.cudaData,
            rows, columns, packedRowBytes, blocksPerRow, totalBlocks);
    } else {
        FastllmQuantizeLinearWeightFP8E4M3Block128Kernel<<<grid, 256>>>(
            (const __nv_bfloat16*)input.cudaData, (uint8_t*)output.cudaData,
            rows, columns, packedRowBytes, blocksPerRow, totalBlocks);
    }
    cudaError_t state = cudaGetLastError();
    if (state == cudaSuccess) {
        state = cudaDeviceSynchronize();
    }
    if (state != cudaSuccess) {
        printf("Error: FP8 block128 weight quantization failed on cuda:%d (%s).\n",
               device, cudaGetErrorString(state));
        output.FreeSpace();
        return false;
    }
    return true;
}

__device__ __forceinline__ uint8_t FastllmQuantizeNVFP4E2M1(float value) {
    const float absolute = fabsf(value);
    uint8_t magnitude;
    if (absolute < 0.25f) {
        magnitude = 0;
    } else if (absolute < 0.75f) {
        magnitude = 1;
    } else if (absolute < 1.25f) {
        magnitude = 2;
    } else if (absolute < 1.75f) {
        magnitude = 3;
    } else if (absolute < 2.5f) {
        magnitude = 4;
    } else if (absolute < 3.5f) {
        magnitude = 5;
    } else if (absolute < 5.0f) {
        magnitude = 6;
    } else {
        magnitude = 7;
    }
    return magnitude == 0 || value >= 0.0f
        ? magnitude : (uint8_t)(magnitude | 8);
}

__device__ __forceinline__ float FastllmQuantizedNVFP4E2M1Value(
        uint8_t value) {
    float magnitude;
    switch (value & 7) {
        case 0: magnitude = 0.0f; break;
        case 1: magnitude = 0.5f; break;
        case 2: magnitude = 1.0f; break;
        case 3: magnitude = 1.5f; break;
        case 4: magnitude = 2.0f; break;
        case 5: magnitude = 3.0f; break;
        case 6: magnitude = 4.0f; break;
        default: magnitude = 6.0f; break;
    }
    return (value & 8) != 0 ? -magnitude : magnitude;
}

struct FastllmInt4NVFP4QuantParams {
    const float2 *values = nullptr; // Scale and minimum/zero point per channel/group.
    int groups = 1, groupSize = 0;
    bool perTensor = false, useZeroPoint = false;
};

static bool FastllmPrepareInt4NVFP4QuantParams(
        const fastllm::Data &input, FastllmInt4NVFP4QuantParams &params,
        std::vector<float2> &values) {
    if (input.perChannelAxis != -1 && input.perChannelAxis != 0) return false;
    const bool grouped = input.dataType == fastllm::DataType::INT4_GROUP;
    if (grouped && input.perChannelAxis != 0) return false;
    params.perTensor = input.perChannelAxis == -1;
    params.groupSize = grouped ? input.groupCnt : input.dims[1];
    if (params.groupSize <= 0) return false;
    params.groups = (input.dims[1] - 1) / params.groupSize + 1;
    if (grouped && input.group != params.groups) return false;
    const size_t count = (params.perTensor ? 1 : size_t(input.dims[0])) * params.groups;
    const bool legacy = input.dataType == fastllm::DataType::INT4;
    params.useZeroPoint = legacy || (grouped && !input.zeros.empty());
    const bool configZeros = legacy && input.perChannelsConfigs.size() == count;
    if (input.scales.size() != count ||
        (params.useZeroPoint ? (!configZeros && input.zeros.size() != count)
                             : input.mins.size() != count)) return false;
    values.resize(count);
    for (size_t i = 0; i < count; ++i) {
        float scale = input.scales[i];
        float offset = params.useZeroPoint
            ? float(configZeros ? input.perChannelsConfigs[i].zeroPoint : input.zeros[i])
            : input.mins[i];
        if (!std::isfinite(scale) || scale < 0 || !std::isfinite(offset) ||
            (params.useZeroPoint && (offset < 0 || offset > 15))) return false;
        // Match the existing INT4 -> FP16 CUDA dequantization paths, including
        // the half-precision scale/min metadata used by INT4_GROUP.
        if (grouped) {
            scale = __half2float(__float2half_rn(scale));
            offset = __half2float(__float2half_rn(offset));
        }
        const float low = params.useZeroPoint ? scale * -offset : offset;
        const float high = params.useZeroPoint ? scale * (15 - offset) : std::fma(scale, 15.0f, offset);
        if (!std::isfinite(low) || !std::isfinite(high) ||
            std::max(std::fabs(low), std::fabs(high)) > 65504.0f) return false;
        values[i] = make_float2(scale, offset);
    }
    return true;
}

template <typename T, bool int4Input = false>
__global__ void FastllmQuantizeLinearWeightNVFP4Block16Kernel(
        const T *input, uint8_t *output, unsigned int *maximumScaleBits,
        int columns, int packedRowBytes, int blocksPerRow,
        int totalBlocks, const float *rowScales = nullptr, const int *rowIds = nullptr,
        FastllmInt4NVFP4QuantParams int4 = {}) {
    constexpr int warpsPerBlock = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int tile = blockIdx.x * warpsPerBlock + warp;
    const int tileStride = gridDim.x * warpsPerBlock;

    for (; tile < totalBlocks; tile += tileStride) {
        const int row = tile / blocksPerRow;
        const int sourceRow = rowIds ? rowIds[row] : row;
        const int columnBlock = tile - row * blocksPerRow;
        const int column = columnBlock * 16 + lane;
        float value = 0.0f;
        if (lane < 16) {
            if constexpr (int4Input) {
                const uint8_t packed = input[((size_t)sourceRow * columns + column) / 2];
                const float q = (column & 1) ? (packed & 15) : (packed >> 4);
                const size_t group = (int4.perTensor ? 0 : size_t(sourceRow)) * int4.groups +
                                     column / int4.groupSize;
                const float2 params = int4.values[group];
                const float decoded = int4.useZeroPoint
                    ? params.x * (q - params.y) : params.x * q + params.y;
                value = __half2float(__float2half_rn(decoded));
            } else if constexpr (__is_same(T, uint8_t)) {
                __nv_fp8_e4m3 code;
                code.__x = input[(size_t)sourceRow * columns + column];
                value = float(code) * rowScales[sourceRow];
            } else {
                value = FastllmFp8QuantLoad(input, (size_t)sourceRow * columns + column);
            }
        }
        float localMaximum = lane < 16 ? fabsf(value) : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localMaximum = fmaxf(
                localMaximum,
                __shfl_down_sync(0xffffffff, localMaximum, offset));
        }
        const float maximum =
            __shfl_sync(0xffffffff, localMaximum, 0);
        float scale = maximum > 0.0f ? maximum / 6.0f : 1.0f;
        float bestError = INFINITY;
#pragma unroll
        for (int candidate = 0; candidate < 5; candidate++) {
            const float divisor = 4.0f + 0.5f * candidate;
            const float candidateScale =
                maximum > 0.0f ? maximum / divisor : 1.0f;
            const uint8_t candidateValue = lane < 16
                ? FastllmQuantizeNVFP4E2M1(value / candidateScale) : 0;
            const float difference = lane < 16
                ? value - FastllmQuantizedNVFP4E2M1Value(
                              candidateValue) * candidateScale
                : 0.0f;
            float error = difference * difference;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                error += __shfl_down_sync(0xffffffff, error, offset);
            }
            if (lane == 0 && error < bestError) {
                bestError = error;
                scale = candidateScale;
            }
        }
        scale = __shfl_sync(0xffffffff, scale, 0);

        // One least-squares update minimizes the block error for the chosen
        // E2M1 assignments.  Requantization below handles assignments that
        // move across a midpoint after this small scale correction.
        const uint8_t initialValue = lane < 16
            ? FastllmQuantizeNVFP4E2M1(value / scale) : 0;
        const float level = lane < 16
            ? FastllmQuantizedNVFP4E2M1Value(initialValue) : 0.0f;
        float numerator = value * level;
        float denominator = level * level;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            numerator += __shfl_down_sync(
                0xffffffff, numerator, offset);
            denominator += __shfl_down_sync(
                0xffffffff, denominator, offset);
        }
        if (lane == 0 && denominator > 0.0f) {
            scale = numerator / denominator;
        }
        scale = __shfl_sync(0xffffffff, scale, 0);

        uint8_t *packedBlock =
            output ? output + (size_t)row * packedRowBytes +
            (size_t)columnBlock * (8 + sizeof(float)) : nullptr;
        if (lane == 0) {
            if (packedBlock) *reinterpret_cast<float *>(packedBlock + 8) = scale;
            atomicMax(maximumScaleBits, __float_as_uint(scale));
        }
        if (!output) continue; // Scale-only pass keeps selected rows numerically unchanged.
        const uint8_t quantized = lane < 16
            ? FastllmQuantizeNVFP4E2M1(value / scale) : 0;
        const uint8_t low = (uint8_t)__shfl_sync(
            0xffffffff, (int)quantized, (lane & 7) * 2);
        const uint8_t high = (uint8_t)__shfl_sync(
            0xffffffff, (int)quantized, (lane & 7) * 2 + 1);
        if (lane < 8) {
            packedBlock[lane] = low | (uint8_t)(high << 4);
        }
    }
}

// GGUF loaders describe packed rows with ggml byte strides. Data::strides
// can contain only the trailing 1 even for a contiguous vocabulary matrix.
static to_fp16_cuda_t FastllmGgufDraftDequant(const fastllm::Data &input) {
    const auto *t = static_cast<const ggml_tensor *>(input.ggmlTensor);
    if (!t || input.ggmlType < 0 || input.ggmlType >= GGML_TYPE_COUNT ||
        t->type != input.ggmlType || t->ne[0] != input.dims[1] ||
        t->ne[1] != input.dims[0] || t->ne[2] != 1 || t->ne[3] != 1) return nullptr;
    auto dequant = ggml_get_to_fp16_cuda(t->type);
    if (!dequant || t->ne[0] % ggml_blck_size(t->type) ||
        t->ne[1] % FastllmGGUFDequantRowGroup(t->type) ||
        t->nb[0] != ggml_type_size(t->type) ||
        t->nb[1] != ggml_row_size(t->type, t->ne[0]) ||
        t->nb[1] * t->ne[1] != input.GetBytes()) return nullptr;
    return dequant;
}

static cudaError_t FastllmQuantizeGgufDraftHead(const fastllm::Data &input,
        to_fp16_cuda_t dequant, uint8_t *output, unsigned int *maximumScaleBits,
        const std::vector<int> &selectedRows, int maxGrid) {
    const auto *t = static_cast<const ggml_tensor *>(input.ggmlTensor);
    const int rows = input.dims[0], columns = input.dims[1], blocksPerRow = columns / 16;
    const size_t packedRowBytes = size_t(blocksPerRow) * (8 + sizeof(float));
    const size_t halfRowBytes = size_t(columns) * sizeof(half);
    const int group = FastllmGGUFDequantRowGroup(t->type);
    // A full head writes directly to its final allocation. A shortlist also
    // stages packed rows so repeated/reordered IDs share the full tensor scale.
    const size_t scratchPerRow = halfRowBytes + (selectedRows.empty() ? 0 : packedRowBytes);
    const int chunkRows = std::min(rows, std::max(group,
        int((8U << 20) / scratchPerRow) / group * group));
    std::vector<std::vector<int>> destinations;
    if (!selectedRows.empty()) {
        destinations.resize(1 + (rows - 1) / chunkRows);
        for (int i = 0; i < int(selectedRows.size()); ++i)
            destinations[selectedRows[i] / chunkRows].push_back(i);
    }
    uint8_t *scratch = nullptr;
    cudaError_t state = cudaMalloc(&scratch, size_t(chunkRows) * scratchPerRow);
    if (state != cudaSuccess) return state;
    auto *decoded = reinterpret_cast<half *>(scratch);
    for (int start = 0; start < rows && state == cudaSuccess;) {
        const int count = std::min(rows - start, chunkRows);
        const int blocks = count * blocksPerRow;
        uint8_t *packed = selectedRows.empty() ? output + size_t(start) * packedRowBytes
                                               : scratch + size_t(chunkRows) * halfRowBytes;
        dequant(static_cast<const uint8_t *>(input.cudaData) + size_t(start) * t->nb[1],
                decoded, count, columns, cudaStreamPerThread);
        state = cudaGetLastError();
        if (state != cudaSuccess) break;
        FastllmQuantizeLinearWeightNVFP4Block16Kernel<<<std::min(blocks, maxGrid), 256, 0, cudaStreamPerThread>>>(
            decoded, packed, maximumScaleBits, columns, int(packedRowBytes), blocksPerRow, blocks);
        state = cudaGetLastError();
        if (!selectedRows.empty() && state == cudaSuccess) {
            const auto &ids = destinations[start / chunkRows];
            std::vector<void *> dst;
            std::vector<const void *> src;
            std::vector<size_t> sizes(ids.size(), packedRowBytes);
            for (int i : ids) {
                dst.push_back(output + size_t(i) * packedRowBytes);
                src.push_back(packed + size_t(selectedRows[i] - start) * packedRowBytes);
            }
            if (!FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    dst.data(), src.data(), sizes.data(), int(ids.size())))
                state = cudaErrorUnknown;
        }
        start += count;
    }
    const cudaError_t freed = cudaFree(scratch);
    return state == cudaSuccess ? freed : state;
}

bool FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(
        const fastllm::Data &input, fastllm::Data &output,
        const std::vector<int> &selectedRows) {
    const bool int4Input = input.dataType == fastllm::DataType::INT4 ||
        input.dataType == fastllm::DataType::INT4_NOZERO ||
        input.dataType == fastllm::DataType::INT4_GROUP;
    const bool ggufInput = input.dataType == fastllm::DataType::DATA_GGUF_FORMAT;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || input.dims.size() != 2 ||
        input.dims[0] <= 0 || input.dims[1] <= 0 ||
        input.dims[1] % 16 != 0 ||
        (!ggufInput && (input.strides.size() != 2 || input.strides[1] != 1 ||
                       input.strides[0] != (uint64_t)input.dims[1])) ||
        input.IsRepacked || input.multiDeviceData ||
        (!ggufInput && !int4Input && input.dataType != fastllm::DataType::FLOAT16 &&
         input.dataType != fastllm::DataType::BFLOAT16 &&
         !(input.dataType == fastllm::DataType::FP8_E4M3 &&
           input.blockK == 1 && input.blockM >= input.dims[1] &&
           input.scales.size() == size_t(input.dims[0]))) ||
        input.dataDeviceIds.size() != 1) {
        return false;
    }

    const auto dequant = ggufInput ? FastllmGgufDraftDequant(input) : nullptr;
    if (ggufInput && !dequant) return false;
    if (selectedRows.size() > size_t(input.dims[0])) return false;
    for (int row : selectedRows) {
        if (row < 0 || row >= input.dims[0]) return false;
    }
    const int rows = selectedRows.empty() ? input.dims[0] : int(selectedRows.size());
    if (input.dims[0] > INT_MAX / (input.dims[1] / 16)) return false;
    const int device = input.dataDeviceIds[0];
    if (cudaSetDevice(device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone || &input == &output) return false;
    FastllmInt4NVFP4QuantParams int4Params;
    std::vector<float2> int4Values;
    if (int4Input && !FastllmPrepareInt4NVFP4QuantParams(input, int4Params, int4Values)) return false;
    struct Int4ParamsAllocation {
        float2 *ptr = nullptr;
        ~Int4ParamsAllocation() { if (ptr) cudaFree(ptr); }
    } int4Allocation;
    if (int4Input) {
        const size_t bytes = int4Values.size() * sizeof(float2);
        if (cudaMalloc(reinterpret_cast<void **>(&int4Allocation.ptr), bytes) != cudaSuccess ||
            cudaMemcpy(int4Allocation.ptr, int4Values.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        int4Params.values = int4Allocation.ptr;
    }
    output.FreeSpace();
    output.dataType = fastllm::DataType::NVFP4_BLOCK_16;
    output.blockK = 1;
    output.blockM = 16;
    output.UpdateUnitSize();
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataDeviceIds = {device};
    output.Resize({rows, input.dims[1]});
    output.Allocate(false);
    if (output.cudaData == nullptr) {
        return false;
    }

    // Select directly while quantizing: no full-vocabulary temporary or gather buffer.
    struct RowIdsAllocation {
        int *ptr = nullptr;
        ~RowIdsAllocation() { if (ptr) cudaFree(ptr); }
    } rowIds;
    if (!ggufInput && !selectedRows.empty() &&
        (cudaMalloc(reinterpret_cast<void **>(&rowIds.ptr), selectedRows.size() * sizeof(int)) != cudaSuccess ||
         cudaMemcpy(rowIds.ptr, selectedRows.data(), selectedRows.size() * sizeof(int),
                    cudaMemcpyHostToDevice) != cudaSuccess)) {
        output.FreeSpace();
        cudaGetLastError();
        return false;
    }
    float *rowScales = nullptr;
    if (input.dataType == fastllm::DataType::FP8_E4M3) {
        if (cudaMalloc(reinterpret_cast<void **>(&rowScales), input.scales.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(rowScales, input.scales.data(), input.scales.size() * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            if (rowScales) cudaFree(rowScales);
            output.FreeSpace();
            cudaGetLastError();
            return false;
        }
    }
    unsigned int *deviceMaximumScaleBits = nullptr;
    cudaError_t state = cudaMalloc(
        reinterpret_cast<void **>(&deviceMaximumScaleBits),
        sizeof(unsigned int));
    if (state == cudaSuccess) {
        state = cudaMemset(deviceMaximumScaleBits, 0,
                           sizeof(unsigned int));
    }
    if (state != cudaSuccess) {
        if (deviceMaximumScaleBits != nullptr) {
            cudaFree(deviceMaximumScaleBits);
        }
        if (rowScales) cudaFree(rowScales);
        output.FreeSpace();
        cudaGetLastError();
        return false;
    }

    const int columns = input.dims[1];
    const int blocksPerRow = columns / 16;
    const int packedRowBytes =
        blocksPerRow * (8 + (int)sizeof(float));
    const int totalBlocks = rows * blocksPerRow;
    cudaDeviceProp properties;
    state = cudaGetDeviceProperties(&properties, device);
    if (state == cudaSuccess && ggufInput) {
        state = FastllmQuantizeGgufDraftHead(input, dequant, static_cast<uint8_t *>(output.cudaData),
                deviceMaximumScaleBits, selectedRows, properties.multiProcessorCount * 8);
    } else if (state == cudaSuccess) {
        auto launchQuantization = [&](int count, uint8_t *destination, const int *indices) {
            const int grid = std::max(1, std::min(count, properties.multiProcessorCount * 8));
            if (int4Input) {
                FastllmQuantizeLinearWeightNVFP4Block16Kernel<uint8_t, true><<<grid, 256>>>(
                    (const uint8_t *)input.cudaData, destination, deviceMaximumScaleBits,
                    columns, packedRowBytes, blocksPerRow, count, nullptr, indices, int4Params);
            } else if (input.dataType == fastllm::DataType::FP8_E4M3) {
                FastllmQuantizeLinearWeightNVFP4Block16Kernel<<<grid, 256>>>(
                    (const uint8_t *)input.cudaData, destination, deviceMaximumScaleBits,
                    columns, packedRowBytes, blocksPerRow, count, rowScales, indices);
            } else if (input.dataType == fastllm::DataType::FLOAT16) {
                FastllmQuantizeLinearWeightNVFP4Block16Kernel<<<grid, 256>>>(
                    (const half *)input.cudaData, destination, deviceMaximumScaleBits,
                    columns, packedRowBytes, blocksPerRow, count, nullptr, indices);
            } else {
                FastllmQuantizeLinearWeightNVFP4Block16Kernel<<<grid, 256>>>(
                    (const __nv_bfloat16 *)input.cudaData, destination, deviceMaximumScaleBits,
                    columns, packedRowBytes, blocksPerRow, count, nullptr, indices);
            }
            return cudaGetLastError();
        };
        if (!selectedRows.empty()) {
            // Repacking rounds block scales to FP8 relative to this tensor scale.
            // Compute it over the original matrix, so selecting rows cannot alter
            // their effective weights. No full-size quantized temporary is needed.
            state = launchQuantization(input.dims[0] * blocksPerRow, nullptr, nullptr);
        }
        if (state == cudaSuccess) {
            state = launchQuantization(totalBlocks, (uint8_t *)output.cudaData, rowIds.ptr);
        }
    }

    unsigned int maximumScaleBits = 0;
    if (state == cudaSuccess) {
        state = cudaMemcpy(
            &maximumScaleBits, deviceMaximumScaleBits,
            sizeof(unsigned int), cudaMemcpyDeviceToHost);
    }
    cudaFree(deviceMaximumScaleBits);
    if (rowScales) cudaFree(rowScales);
    if (state != cudaSuccess) {
        printf("Error: NVFP4 block16 weight quantization failed on "
               "cuda:%d (%s).\n", device, cudaGetErrorString(state));
        output.FreeSpace();
        return false;
    }

    float maximumScale = 0.0f;
    std::memcpy(&maximumScale, &maximumScaleBits,
                sizeof(maximumScale));
    // Dense NVFP4 Marlin represents each effective block scale relative to
    // one tensor scale.  Choosing max(blockScale) / 128 keeps every relative
    // scale in its supported exponent range; native kernels continue to use
    // the exact inline float scales above.
    output.scales = {
        maximumScale > 0.0f && std::isfinite(maximumScale)
            ? maximumScale / 128.0f : 1.0f};
    output.IsRepacked = false;
    return true;
}

bool FastllmCudaQuantizeLinearWeightNVFP4Block16(
        const fastllm::Data &input, fastllm::Data &output) {
    return FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(input, output, {});
}


__global__ void FastllmCudaFP8E4M3BLOCK1282HalfKernel(uint8_t* a, half *b) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;

    a += st * (128 + sizeof(float));
    b += st * 128;
    b[tid] = __float2half((float)__ushort_as_half(((a[tid] & 0x80) << 8) | ((a[tid] & 0x7F) << 7)) * *(float*)(a + 128));
}

// Vectorized 4-warps/CTA FP8_E4M3_BLOCK_128 -> true-scale FP16 dequant (scales by blkScale * 256.0f).
__global__ __launch_bounds__(128)
void FastllmCudaFP8E4M3Block128ToHalfScaledKernel(
        const uint8_t * __restrict__ src, half * __restrict__ dst, int totalBlocks) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= totalBlocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t *blkPtr = src + size_t(blk) * (128 + sizeof(float));
    const float sc = (*reinterpret_cast<const float *>(blkPtr + 128)) * 256.0f;
    const uint32_t bb = *reinterpret_cast<const uint32_t *>(blkPtr + lane * 4);
    const half2 b01 = make_half2(
        __short_as_half((short)((((bb >> 0)  & 0x80) << 8) | (((bb >> 0)  & 0x7F) << 7))),
        __short_as_half((short)((((bb >> 8)  & 0x80) << 8) | (((bb >> 8)  & 0x7F) << 7))));
    const half2 b23 = make_half2(
        __short_as_half((short)((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7))),
        __short_as_half((short)((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7))));
    const float2 f01 = __half22float2(b01);
    const float2 f23 = __half22float2(b23);
    union_half4 out;
    out.out2[0] = __floats2half2_rn(f01.x * sc, f01.y * sc);
    out.out2[1] = __floats2half2_rn(f23.x * sc, f23.y * sc);
    *reinterpret_cast<uint2 *>(dst + size_t(blk) * 128 + lane * 4) = out.in;
}

void FastllmCudaFP8E4M3Block128ToHalfScaled(
        const uint8_t *src, void *dstHalf, int rows, int cols) {
    const int totalBlocks = rows * (cols / 128);
    if (totalBlocks <= 0) return;
    const int grid = (totalBlocks + 3) >> 2;
    FastllmCudaFP8E4M3Block128ToHalfScaledKernel<<<grid, 128, 0, cudaStreamPerThread>>>(
        src, static_cast<half *>(dstHalf), totalBlocks);
}

__global__ void FastllmCudaFP8E4M3PERCHANNEL2HalfKernel(uint8_t* a, half *b, int m) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;
    size_t perRow = (size_t)m + sizeof(float);
    uint8_t *row = a + (size_t)st * perRow;
    half *out = b + (size_t)st * m;
    float scale = *(float*)(row + m);

    for (int i = tid; i < m; i += blockDim.x) {
        out[i] = __float2half((float)__ushort_as_half(((row[i] & 0x80) << 8) | ((row[i] & 0x7F) << 7)) * scale);
    }
}

__global__ void FastllmCudaFP8E4M32HalfKernel(uint8_t* a, float *scales, half *b, int k, int m, int blockK, int blockM) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;

    int ms = (m - 1) / blockM + 1;
    scales += (st / blockK) * ms;

    // Odd TP row widths and scale boundaries cannot use four-byte loads
    // or unconditional four-element stores, including on the final row.
    const uint8_t *row = a + size_t(st) * m;
    if ((m % 4 != 0) || (blockM % 4 != 0) ||
        (reinterpret_cast<uintptr_t>(row) % alignof(uint32_t) != 0)) {
        for (int i = tid; i < m; i += blockDim.x) {
            const unsigned int code = row[i];
            const half value = __ushort_as_half(
                ((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
            b[size_t(st) * m + i] = __float2half(float(value) * scales[i / blockM]);
        }
        return;
    }

    for (int i = tid * 4; i < m; i += blockDim.x * 4) {
        float curScale = scales[i / blockM];
        uint32_t ori = *(uint32_t*)(a + st * m + i);
        half bf0 = __ushort_as_half( (((ori >> 0) & 0x80) << 8) | (((ori >> 0) & 0x7F) << 7) );
        half bf1 = __ushort_as_half( (((ori >> 8) & 0x80) << 8) | (((ori >> 8) & 0x7F) << 7) );
        half bf2 = __ushort_as_half( (((ori >> 16) & 0x80) << 8) | (((ori >> 16) & 0x7F) << 7) );
        half bf3 = __ushort_as_half( (((ori >> 24) & 0x80) << 8) | (((ori >> 24) & 0x7F) << 7) );

        b[st * m + i + 0] = __float2half((float)bf0 * curScale);
        b[st * m + i + 1] = __float2half((float)bf1 * curScale);
        b[st * m + i + 2] = __float2half((float)bf2 * curScale);
        b[st * m + i + 3] = __float2half((float)bf3 * curScale);
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFP8E4M3Kernel1MultiRow(float *A, uint8_t *B, float *C,
                                                    float *bias, float *scales,
                                                    int m, int k, int blockM, int blockK) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    // 1. 计算
    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(120.0f);
    scales += (st / blockK) * ms;

    const uint8_t *baseB = (uint8_t*)B + st * m;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        float curScale = scales[i / blockM];
        uint32_t bb = ((uint32_t*)(baseB + i))[0];
        float bf0 = __uint_as_float( (((bb >> 0) & 0x80) << 24) | (((bb >> 0) & 0x7F) << 20) ) * curScale;
        float bf1 = __uint_as_float( (((bb >> 8) & 0x80) << 24) | (((bb >> 8) & 0x7F) << 20) ) * curScale;
        float bf2 = __uint_as_float( (((bb >> 16) & 0x80) << 24) | (((bb >> 16) & 0x7F) << 20) ) * curScale;
        float bf3 = __uint_as_float( (((bb >> 24) & 0x80) << 24) | (((bb >> 24) & 0x7F) << 20) ) * curScale;

        // float bf0 = (float)baseB[i + 0] * curScale;
        // float bf1 = (float)baseB[i + 1] * curScale;
        // float bf2 = (float)baseB[i + 2] * curScale;
        // float bf3 = (float)baseB[i + 3] * curScale;
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float4 aBuffer = FETCH_FLOAT4(A[i + x * m]);

            sdata[x][tid] += aBuffer.x * bf0;
            sdata[x][tid] += aBuffer.y * bf1;
            sdata[x][tid] += aBuffer.z * bf2;
            sdata[x][tid] += aBuffer.w * bf3;
        }
    }
    __syncthreads();

    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[st + k * x] = sdata[x][0] * magicScaleConstant;
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = sdata[x][0] * magicScaleConstant + bias[st];
        }
    }
    __syncthreads();
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfFP8E4M3Kernel1MultiRow(half *A, uint8_t *B, half *C,
                                                    half *bias, float *scales,
                                                    int m, int k, int blockM, int blockK) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    // 1. 计算
    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
    int ms = (m - 1) / blockM + 1;
    const float magicScaleConstant = exp2f(8.0f);
    scales += (st / blockK) * ms;

    const uint8_t *baseB = (uint8_t*)B + st * m;
    // Uneven TP shards may have odd K. The vector path requires both
    // weight rows (uint32_t) and activation rows (uint2) to stay aligned.
    // A non-multiple-of-four scale block also needs element-wise indexing.
    const bool scalarLoads = (m % 4 != 0) || (blockM % 4 != 0) ||
        (reinterpret_cast<uintptr_t>(baseB) % alignof(uint32_t) != 0) ||
        (reinterpret_cast<uintptr_t>(A) % alignof(uint2) != 0);
    if (scalarLoads) {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
            const unsigned int code = baseB[i];
            const half value = __short_as_half(
                ((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
            const float scale = scales[i / blockM];
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                sdata[x][tid] += float(A[size_t(x) * m + i]) * float(value) * scale;
            }
        }
    } else {
        union_half4 regA;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            float curScale = scales[i / blockM];
            uint32_t bb = ((uint32_t*)(baseB + i))[0];
            __half2 B01 = make_half2(__short_as_half( (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7) ),
                                    __short_as_half( (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7) ));
            __half2 B23 = make_half2(__short_as_half( (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7) ),
                                    __short_as_half( (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7) ));
    #pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint2 *>(A + x * m + i);
    #if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                sdata[x][tid] += ((float)regA.out[0] * (float)B01.x +
                                    (float)regA.out[1] * (float)B01.y +
                                    (float)regA.out[2] * (float)B23.x +
                                    (float)regA.out[3] * (float)B23.y) * curScale;
    #else
                __half2 p01 = __hmul2(regA.out2[0], B01); // {a0b0, a1b1}
                __half2 p23 = __hmul2(regA.out2[1], B23); // {a2b2, a3b3}
                __half2 sum_halves_vec = __hadd2(p01, p23); // {a0b0+a2b2, a1b1+a3b3}
                __half sum_h = __hadd(sum_halves_vec.x, sum_halves_vec.y); // (a0b0+a2b2) + (a1b1+a3b3)
                sdata[x][tid] += __half2float(sum_h) * curScale;
    #endif
            }
        }
    }
    __syncthreads();

    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] * magicScaleConstant);
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] * magicScaleConstant + (float)bias[st]);
        }
    }
    __syncthreads();
}

// Pack 4 sequential FP8-E4M3 bytes into 2×half2 via high-byte layout + >>1
// (same numeric mapping as the previous per-byte shift path).
__device__ __forceinline__ void FastllmDequantFp8E4M3x4(uint32_t bb, half2 &h01, half2 &h23) {
#if __CUDA_ARCH__ >= 1200
    uint32_t q01 = __byte_perm(bb, 0u, 0x1404);
    uint32_t q23 = __byte_perm(bb, 0u, 0x3424);
#else
    uint32_t q01 = ((bb & 0x000000FFu) << 8) |
                   ((bb & 0x0000FF00u) << 16);
    uint32_t q23 = ((bb & 0x00FF0000u) >> 8) |
                   (bb & 0xFF000000u);
#endif
    uint32_t o01 = (q01 & 0x80008000u) | ((q01 & 0x7F007F00u) >> 1);
    uint32_t o23 = (q23 & 0x80008000u) | ((q23 & 0x7F007F00u) >> 1);
    h01 = *reinterpret_cast<const half2 *>(&o01);
    h23 = *reinterpret_cast<const half2 *>(&o23);
}

// Stage ordinary FP16 values so the GEMM can accumulate in FP32.
struct alignas(8) FastllmHalf4 { half2 lo, hi; };
template<bool Block128>
static __global__ void FastllmUnpackScaledFp8Half(const uint32_t *codes,
                                                     const float *scales,
                                                     FastllmHalf4 *weights, int packsPerRow) {
    const size_t rowOffset = size_t(blockIdx.x) * packsPerRow;
    if constexpr (Block128) scales += size_t(blockIdx.x / 128) * (packsPerRow / 32);
    for (int i = threadIdx.x; i < packsPerRow; i += blockDim.x) {
        const float scale = scales[Block128 ? i / 32 : blockIdx.x] * 256.f;
        half2 lo, hi;
        FastllmDequantFp8E4M3x4(codes[rowOffset + i], lo, hi);
        const float2 a = __half22float2(lo);
        const float2 b = __half22float2(hi);
        const half2 first = __floats2half2_rn(a.x * scale, a.y * scale);
        const half2 second = __floats2half2_rn(b.x * scale, b.y * scale);
        weights[rowOffset + i] = {first, second};
    }
}

__device__ __forceinline__ void FastllmDequantFp8E4M3x16(uint4 bw, half2 Bv[8]) {
    FastllmDequantFp8E4M3x4(bw.x, Bv[0], Bv[1]);
    FastllmDequantFp8E4M3x4(bw.y, Bv[2], Bv[3]);
    FastllmDequantFp8E4M3x4(bw.z, Bv[4], Bv[5]);
    FastllmDequantFp8E4M3x4(bw.w, Bv[6], Bv[7]);
}

// Warp MultiRow GEMV: each warp owns ROWS consecutive output channels and
// reuses the same activation tile across those rows (cuts A traffic ~ROWS×).
// Requires m % 16 == 0. Generic blockM/blockK path.
template <int WARPS_PER_BLOCK, int PART, int ROWS, bool BatchGrid = false>
__global__ void FastllmGemvHalfFP8E4M3KernelWarpMultiRow(const half * __restrict__ A, const uint8_t * __restrict__ B,
                                                    half * __restrict__ C, const half * __restrict__ bias,
                                                    const float * __restrict__ scales,
                                                    int m, int k, int blockM, int blockK) {
    if constexpr (BatchGrid) {
        A += size_t(blockIdx.y) * PART * m;
        C += size_t(blockIdx.y) * PART * k;
    }
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st0 = blockIdx.x * (WARPS_PER_BLOCK * ROWS) + warpId * ROWS;
    if (st0 >= k) return;

    int nValid = 0;
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        if (st0 + r < k) nValid = r + 1;
    }

    const int ms = (m - 1) / blockM + 1;
    float acc[PART][ROWS];
#pragma unroll
    for (int x = 0; x < PART; x++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) acc[x][r] = 0.0f;
    }

    const int numGroups = m >> 4;
    for (int g = laneId; g < numGroups; g += 32) {
        const int i = g << 4;
        half2 Bv[ROWS][8];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= nValid) continue;
            const int st = st0 + r;
            const float curScale = scales[(st / blockK) * ms + (i / blockM)] * 256.0f;
            FastllmDequantFp8E4M3x16(*reinterpret_cast<const uint4 *>(B + (size_t)st * m + i), Bv[r]);
            const half2 hs = __float2half2_rn(curScale);
#pragma unroll
            for (int wi = 0; wi < 8; wi++) Bv[r][wi] = __hmul2(Bv[r][wi], hs);
        }
#pragma unroll
        for (int x = 0; x < PART; x++) {
            union_half8 a0, a1;
            a0.in = *reinterpret_cast<const uint4 *>(A + (size_t)x * m + i);
            a1.in = *reinterpret_cast<const uint4 *>(A + (size_t)x * m + i + 8);
            const half2 ah[8] = {a0.out2[0], a0.out2[1], a0.out2[2], a0.out2[3],
                                 a1.out2[0], a1.out2[1], a1.out2[2], a1.out2[3]};
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r >= nValid) continue;
                float gsum = 0.0f;
#pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    half2 p = __hadd2(__hmul2(ah[wi * 2], Bv[r][wi * 2]),
                                      __hmul2(ah[wi * 2 + 1], Bv[r][wi * 2 + 1]));
                    gsum += __half2float(p.x) + __half2float(p.y);
                }
                acc[x][r] += gsum;
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= nValid) continue;
            float v = acc[x][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (laneId == 0) {
                if (bias != nullptr) v += (float)bias[st0 + r];
                C[(st0 + r) + (size_t)k * x] = (half)v;
            }
        }
    }
}

// Specialized for blockM=blockK=128: shift indexing, float scale, software
// prefetch of the next weight tile to overlap DRAM latency on SM70/75.
template <int WARPS_PER_BLOCK, int PART, int ROWS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, 8)
FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128(const half * __restrict__ A, const uint8_t * __restrict__ B,
                                                    half * __restrict__ C, const half * __restrict__ bias,
                                                    const float * __restrict__ scales,
                                                    int m, int k) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st0 = blockIdx.x * (WARPS_PER_BLOCK * ROWS) + warpId * ROWS;
    if (st0 >= k) return;

    int nValid = 0;
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        if (st0 + r < k) nValid = r + 1;
    }

    const int ms = m >> 7;
    float acc[PART][ROWS];
#pragma unroll
    for (int x = 0; x < PART; x++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) acc[x][r] = 0.0f;
    }

    const int numGroups = m >> 4;
    // Prefetch first weight tile for each valid output row.
    uint4 bw[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        if (r < nValid && laneId < numGroups) {
            bw[r] = *reinterpret_cast<const uint4 *>(B + (size_t)(st0 + r) * m + (laneId << 4));
        }
    }

    for (int g = laneId; g < numGroups; g += 32) {
        const int i = g << 4;
        const int scaleCol = i >> 7;
        half2 Bv[ROWS][8];
        // st0 is ROWS-aligned and every instantiated ROWS divides blockM=128,
        // so all rows owned by this warp share the same block scale.
        const float sc = scales[(st0 >> 7) * ms + scaleCol] * 256.0f;
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= nValid) continue;
            FastllmDequantFp8E4M3x16(bw[r], Bv[r]);
        }

        // Prefetch next tile while computing current.
        const int gNext = g + 32;
        if (gNext < numGroups) {
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r >= nValid) continue;
                bw[r] = *reinterpret_cast<const uint4 *>(B + (size_t)(st0 + r) * m + (gNext << 4));
            }
        }

#pragma unroll
        for (int x = 0; x < PART; x++) {
            union_half8 a0, a1;
            a0.in = *reinterpret_cast<const uint4 *>(A + (size_t)x * m + i);
            a1.in = *reinterpret_cast<const uint4 *>(A + (size_t)x * m + i + 8);
            const half2 ah[8] = {a0.out2[0], a0.out2[1], a0.out2[2], a0.out2[3],
                                 a1.out2[0], a1.out2[1], a1.out2[2], a1.out2[3]};
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r >= nValid) continue;
                half2 s0 = __hmul2(ah[0], Bv[r][0]);
                s0 = __hfma2(ah[1], Bv[r][1], s0);
                s0 = __hfma2(ah[2], Bv[r][2], s0);
                s0 = __hfma2(ah[3], Bv[r][3], s0);
                half2 s1 = __hmul2(ah[4], Bv[r][4]);
                s1 = __hfma2(ah[5], Bv[r][5], s1);
                s1 = __hfma2(ah[6], Bv[r][6], s1);
                s1 = __hfma2(ah[7], Bv[r][7], s1);
                half2 sum = __hadd2(s0, s1);
                acc[x][r] += (__half2float(sum.x) + __half2float(sum.y)) * sc;
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= nValid) continue;
            float v = acc[x][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (laneId == 0) {
                if (bias != nullptr) v += (float)bias[st0 + r];
                C[(st0 + r) + (size_t)k * x] = (half)v;
            }
        }
    }
}

#ifndef USE_ROCM
// Two warps keep the original FP32 reduction order. Exchange the first
// pair of partials in shared memory, then finish inside a single warp.
template<int Rows>
__global__ __launch_bounds__(128)
void Sm70Fp8HeadKernel(const float *input, const uint8_t *weights,
                      float *output, const float *bias, const float *scales, int cols) {
    // Eight verification rows reuse each input vector across four output
    // channels. The aligned group never crosses a 128-channel scale block.
    constexpr int Outputs = Rows == 8 ? 4 : 1;
    constexpr int Accumulators = Rows * Outputs;
    constexpr int Unroll = Rows == 8 ? 2 : 8;
    const int col = (blockIdx.x * 2 + (threadIdx.x >> 6)) * Outputs;
    const int lane = threadIdx.x & 63;
    float sums[Accumulators] = {};
#pragma unroll Unroll
    for (int s = 0; s < 8; ++s) {
        const int offset = s * 64 + lane;
        const float scale = __ldg(scales + (col / 128) * 16 + offset / 32);
#pragma unroll
        for (int p = 0; p < Outputs; ++p) {
            const uint32_t bits = reinterpret_cast<const uint32_t *>(weights)[(col + p) * 512 + offset];
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = bits >> (8 * j);
                w[j] = __uint_as_float(((v & 128u) << 24) | ((v & 127u) << 20)) * scale;
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float4 x = reinterpret_cast<const float4 *>(input)[r * 512 + offset];
                float &sum = sums[p * Rows + r];
                sum += x.x * w[0];
                sum += x.y * w[1];
                sum += x.z * w[2];
                sum += x.w * w[3];
            }
        }
    }
    __shared__ float high[Accumulators][64];
    const int index = (threadIdx.x >> 6) * 32 + (lane & 31);
    if (lane >= 32) {
#pragma unroll
        for (int r = 0; r < Accumulators; ++r) high[r][index] = sums[r];
    }
    __syncthreads();
    if (lane >= 32) return;
    float diff[Accumulators] = {};
#pragma unroll
    for (int step = 32; step; step >>= 1) {
#pragma unroll
        for (int r = 0; r < Accumulators; ++r) {
            const float peer = step == 32 ? high[r][index] : __shfl_down_sync(0xffffffff, sums[r], step);
            const float add = peer - diff[r];
            const float next = sums[r] + add;
            diff[r] = (next - sums[r]) - add;
            sums[r] = next;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Accumulators; ++r)
            output[(r % Rows) * cols + col + r / Rows] = sums[r] * 0x1p120f + (bias ? bias[col + r / Rows] : 0.f);
    }
}
#endif

void LaunchFastllmGemmFp32FP8E4M3(float *input, uint8_t *weight, float *output, float *bias, float *scales, int n, int m, int k, int blockM, int blockK) {
#ifndef USE_ROCM
    if (m == 2048 && k >= 32768 && k % 256 == 0 && blockM == 128 && blockK == 128 &&
        uintptr_t(input) % alignof(float4) == 0 && uintptr_t(weight) % alignof(uint32_t) == 0 &&
        FastllmCudaRuntimeArch() == 70) {
        switch (n) {
            case 1: Sm70Fp8HeadKernel<1><<<k / 2, 128>>>(input, weight, output, bias, scales, k); return;
            case 4: Sm70Fp8HeadKernel<4><<<k / 2, 128>>>(input, weight, output, bias, scales, k); return;
            case 6: Sm70Fp8HeadKernel<6><<<k / 2, 128>>>(input, weight, output, bias, scales, k); return;
            case 8: Sm70Fp8HeadKernel<8><<<k / 8, 128>>>(input, weight, output, bias, scales, k); return;
        }
    }
#endif
    if (n == 1) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 1> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 2) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 2> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 3) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 3> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 4) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 4> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 5) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 5> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 6) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 6> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else if (n == 7) {
        FastllmGemvFP8E4M3Kernel1MultiRow<64, 7> <<< k, 64 >>>(input, weight, output, bias, scales, m, k, blockM, blockK);
    } else {
        int i = 0; 
        for (; i + 7 < n; i += 8) {
            FastllmGemvFP8E4M3Kernel1MultiRow<64, 8> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        for (; i < n; i++) {
            FastllmGemvFP8E4M3Kernel1MultiRow<64, 1> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        return;
    }
}

// All capability checks precede the sole launch; an unsupported path leaves
// output untouched and the caller continues through the established GEMV.
template <class T, int Values>
static bool CanRunFastllmRowFP8(const T *input, const uint8_t *weight, const T *output, const T *bias,
                                const float *scales, int batch, int K, int N, int blockM, int blockK) {
    const char *flag = std::getenv("FASTLLM_CUDA_FP8_ROW_GEMV");
    if (flag && (!std::strcmp(flag, "0") || !std::strcmp(flag, "false")))
        return false;
    // The eight-row MMA path also amortizes weight loads across wide
    // vocabulary projections.
    if (batch != 1 && (batch < 2 || batch > 32 || K % 256))
        return false;
    if (K < 512 || K > 32768 || N < (batch == 1 ? 4096 : 512) || blockM < K || blockK != 1 || !input ||
        !weight || !output || !scales || reinterpret_cast<uintptr_t>(input) % 4 ||
        reinterpret_cast<uintptr_t>(weight) % 16 || reinterpret_cast<uintptr_t>(output) % 2 ||
        reinterpret_cast<uintptr_t>(scales) % 4 || (bias && reinterpret_cast<uintptr_t>(bias) % 2))
        return false;
    const char *generic = std::getenv("FASTLLM_CUDA_TP_FUSIONS");
    if (generic && (!std::strcmp(generic, "0") || !std::strcmp(generic, "false")) &&
        (K % 512 || blockM != K)) return false;
    auto overlaps = [](const void *a, size_t as, const void *b, size_t bs) {
        uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
        return x < y + bs && y < x + as;
    };
    if (overlaps(output, size_t(batch) * N * 2, input, size_t(batch) * K * 2) ||
        overlaps(output, size_t(batch) * N * 2, weight, size_t(N) * K) ||
        overlaps(output, size_t(batch) * N * 2, scales, size_t(N) * 4) ||
        (bias && overlaps(output, size_t(batch) * N * 2, bias, size_t(N) * 2)))
        return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        return false;
    if (batch > 1) {
        if (N > 65536 && batch != 8 &&
            (!__is_same(T, half) || !(fastllm::fp8small::UseSm75Mma(device) ||
                                      (batch > 8 && fastllm::fp8small::IsSm120(device)))))
            return false;
        return fastllm::fp8small::CanRun<T>(device, K, N, batch);
    }
    static thread_local std::map<int, bool> available;
    auto it = available.find(device);
    if (it == available.end()) {
        cudaFuncAttributes attr{};
        auto status = cudaFuncGetAttributes(&attr, fastllm::fp8row::Kernel<T, 8, 1, 2, Values>);
        cudaFuncAttributes tailAttr{};
        auto tailStatus = cudaFuncGetAttributes(&tailAttr, fastllm::fp8row::TailKernel<T>);
        if (status != cudaSuccess || tailStatus != cudaSuccess)
            cudaGetLastError();
        it = available.emplace(device, status == cudaSuccess && attr.maxThreadsPerBlock >= 256 &&
                                      tailStatus == cudaSuccess && tailAttr.maxThreadsPerBlock >= 256).first;
    }
    return it->second;
}
template <class T>
static bool TryFastllmRowFP8(T *input, uint8_t *weight, T *output, T *bias, float *scales, int batch, int K,
                             int N, int blockM, int blockK) {
    if constexpr (__is_same(T, half)) {
        int device = 0;
        if (batch == 1 && K % 256 == 0 && cudaGetDevice(&device) == cudaSuccess &&
            fastllm::fp8small::UseSm75Mma(device) &&
            CanRunFastllmRowFP8<T, 8>(input, weight, output, bias, scales, batch, K, N, blockM, blockK) &&
            fastllm::fp8small::CanRun<T>(device, K, N, batch)) {
            return fastllm::fp8small::Dispatch<T>(input, weight, scales, bias, output,
                                                K, N, batch, cudaStreamPerThread, device);
        }
    }
    if (batch > 1) {
        if (!CanRunFastllmRowFP8<T, 8>(input, weight, output, bias, scales, batch, K, N, blockM, blockK))
            return false;
        fastllm::fp8small::Dispatch<T>(input, weight, scales, bias, output, K, N, batch, cudaStreamPerThread);
        return true;
    }
    if (K % 256) {
        if (!CanRunFastllmRowFP8<T, 16>(input, weight, output, bias, scales, batch, K, N, blockM, blockK))
            return false;
        fastllm::fp8row::TailKernel<T><<<(N + 7) / 8, 256>>>(input, weight, scales, bias, output, K, N);
        return true;
    }
    if (N >= 131072 || K % 512) {
        if (!CanRunFastllmRowFP8<T, 8>(input, weight, output, bias, scales, batch, K, N, blockM, blockK))
            return false;
        fastllm::fp8row::Kernel<T, 8, 1, 2, 8>
            <<<(N + 7) / 8, 256>>>(input, weight, scales, bias, output, K, N);
    } else {
        if (!CanRunFastllmRowFP8<T, 16>(input, weight, output, bias, scales, batch, K, N, blockM, blockK))
            return false;
        fastllm::fp8row::Kernel<T, 8, 1, 2, 16>
            <<<(N + 7) / 8, 256>>>(input, weight, scales, bias, output, K, N);
    }
    return true;
}

void LaunchFastllmGemmFp16FP8E4M3(half *input, uint8_t *weight, half *output, half *bias, float *scales, int n, int m, int k, int blockM, int blockK) {
    if (fastllm::fp8sm70::Try(input, weight, scales, bias, output,
                            m, k, n, blockM, blockK, cudaStreamPerThread)) {
        return;
    }
    if (TryFastllmRowFP8(input, weight, output, bias, scales, n, m, k, blockM, blockK)) {
        return;
    }

    // A narrow output supplies only a handful of CTAs when batching inside a
    // warp. Spread independent tokens over the grid with the same dot product.
    if (n >= 2 && n <= 16 && k <= 64 && m % 128 == 0 && blockM == 128 &&
        blockK == k && FastllmCudaRuntimeArch() == 120) {
        FastllmGemvHalfFP8E4M3KernelWarpMultiRow<2, 1, 1, true><<<dim3((k + 1) / 2, n), 64>>>(
            input, weight, output, bias, scales, m, k, blockM, blockK);
        return;
    }

    // m 不是 16 的倍数时, 无法安全使用 uint4 向量化加载, 回退到旧 kernel。
    if ((m & 15) != 0) {
        const bool exactRows = n > 1 &&
            n < fastllm::FastllmCudaGetLinearExactBatchThreshold();
        if (exactRows) {
            for (int i = 0; i < n; ++i) {
                FastllmGemvHalfFP8E4M3Kernel1MultiRow<64, 1>
                    <<<k, 64>>>(input + i * m, weight, output + i * k,
                                bias, scales, m, k, blockM, blockK);
            }
            return;
        }
        int i = 0;
        for (; i + 15 < n; i += 16) {
            FastllmGemvHalfFP8E4M3Kernel1MultiRow<64, 16> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        for (; i + 7 < n; i += 8) {
            FastllmGemvHalfFP8E4M3Kernel1MultiRow<64, 8> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        for (; i + 3 < n; i += 4) {
            FastllmGemvHalfFP8E4M3Kernel1MultiRow<64, 4> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        for (; i < n; i++) {
            FastllmGemvHalfFP8E4M3Kernel1MultiRow<64, 1> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, m, k, blockM, blockK);
        }
        return;
    }

    // SM75 microbench: W=2, ROWS=4 + weight prefetch wins on gate/up/o/qkv.
    constexpr int W = 2;
    constexpr int ROWS = 4;
    const int grid = (k + W * ROWS - 1) / (W * ROWS);
    const bool useBlock128 = (blockM == 128 && blockK == 128 && (m & 127) == 0);
    const bool exactRows = n > 1 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold();

    // PART=8 with four output rows per warp needs 128 registers/thread on
    // current nvcc. SM120 benefits from trading cache-resident activation
    // reloads for occupancy, with the best tradeoff depending on the output
    // width. Every layout below preserves each row's q1 accumulation order.
    // Other architectures retain the established layout below.
    if (exactRows && n == 8 && useBlock128) {
        static thread_local const int exactArch = FastllmCudaRuntimeArch();
        const bool tunedArch = exactArch == 120 || exactArch == 121;
        if (tunedArch && k >= 12288) {
            constexpr int EXACT_W = 4;
            constexpr int EXACT_ROWS = 1;
            const int exactGrid =
                (k + EXACT_W * EXACT_ROWS - 1) /
                (EXACT_W * EXACT_ROWS);
            FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128
                <EXACT_W, 8, EXACT_ROWS>
                <<<exactGrid, EXACT_W * 32>>>(
                    input, weight, output, bias, scales, m, k);
            return;
        } else if (tunedArch && k < 6144) {
            constexpr int EXACT_W = 2;
            constexpr int EXACT_ROWS = 2;
            const int exactGrid =
                (k + EXACT_W * EXACT_ROWS - 1) /
                (EXACT_W * EXACT_ROWS);
            FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128
                <EXACT_W, 8, EXACT_ROWS>
                <<<exactGrid, EXACT_W * 32>>>(
                    input, weight, output, bias, scales, m, k);
            return;
        } else if (tunedArch) {
            constexpr int EXACT_W = 2;
            constexpr int EXACT_ROWS = 1;
            const int exactGrid =
                (k + EXACT_W * EXACT_ROWS - 1) /
                (EXACT_W * EXACT_ROWS);
            FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128
                <EXACT_W, 8, EXACT_ROWS>
                <<<exactGrid, EXACT_W * 32>>>(
                    input, weight, output, bias, scales, m, k);
            return;
        }
    }

    // Six-token speculative verification is the dominant FP8 shape on the
    // target model.  Two output rows per warp expose twice as many blocks and
    // hide weight-load latency better than the generic four-row launch.
    if (n == 6 && useBlock128) {
        constexpr int N6_W = 2;
        constexpr int N6_ROWS = 2;
        const int n6Grid =
            (k + N6_W * N6_ROWS - 1) / (N6_W * N6_ROWS);
        FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128
            <N6_W, 6, N6_ROWS><<<n6Grid, N6_W * 32>>>(
                input, weight, output, bias, scales, m, k);
        return;
    }

    // Small batch-one projections do not expose enough warps when each warp
    // owns four rows (2048 outputs only launch four warps/SM on AD102).  The
    // activation is cache-resident, so using two rows per warp improves DRAM
    // latency hiding; keep ROWS=4 for larger outputs and multi-token calls to
    // limit repeated activation work.
    if (n == 1 && useBlock128 && k <= 2048) {
        constexpr int SMALL_W = 2;
        constexpr int SMALL_ROWS = 2;
        const int smallGrid =
            (k + SMALL_W * SMALL_ROWS - 1) / (SMALL_W * SMALL_ROWS);
        FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128
            <SMALL_W, 1, SMALL_ROWS> <<< smallGrid, SMALL_W * 32 >>>(
                input, weight, output, bias, scales, m, k);
        return;
    }

    if (n == 4 && useBlock128 && k <= 1024 && FastllmCudaRuntimeArch() == 75) {
        constexpr int SM75_W = 4;
        constexpr int SM75_ROWS = 2;
        const int sm75Grid = (k + SM75_W * SM75_ROWS - 1) / (SM75_W * SM75_ROWS);
        FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128<SM75_W, 4, SM75_ROWS>
            <<< sm75Grid, SM75_W * 32 >>>(input, weight, output, bias, scales, m, k);
        return;
    }

    // SM89 small-row verification benefits from more blocks and lower
    // register pressure. Two/three input rows favor one output per warp;
    // four through eight favor two. Preserve each output's accumulation order.
    const bool narrowSm89 = n >= 2 && n <= 8 && useBlock128 &&
                            FastllmCudaRuntimeArch() == 89;
#define FASTLLM_FP8_WARP_LAUNCH(PARTVAL, AOFF, COFF) do { \
    if (narrowSm89) { \
        constexpr bool smallPart = (PARTVAL == 2 || PARTVAL == 3); \
        constexpr int tunedW = smallPart ? 4 : 2; \
        constexpr int tunedRows = smallPart ? 1 : 2; \
        FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128<tunedW, PARTVAL, tunedRows> \
            <<< (k + 3) / 4, tunedW * 32 >>>( \
                input + (AOFF) * m, weight, output + (COFF) * k, bias, scales, m, k); \
    } else if (useBlock128) { \
        FastllmGemvHalfFP8E4M3KernelWarpMultiRowBlock128<W, PARTVAL, ROWS> <<< grid, W * 32 >>>( \
            input + (AOFF) * m, weight, output + (COFF) * k, bias, scales, m, k); \
    } else { \
        FastllmGemvHalfFP8E4M3KernelWarpMultiRow<W, PARTVAL, ROWS> <<< grid, W * 32 >>>( \
            input + (AOFF) * m, weight, output + (COFF) * k, bias, scales, m, k, blockM, blockK); \
    } \
} while (0)

    switch (n) {
        case 1:  FASTLLM_FP8_WARP_LAUNCH(1, 0, 0);  return;
        case 2:  FASTLLM_FP8_WARP_LAUNCH(2, 0, 0);  return;
        case 3:  FASTLLM_FP8_WARP_LAUNCH(3, 0, 0);  return;
        case 4:  FASTLLM_FP8_WARP_LAUNCH(4, 0, 0);  return;
        case 5:  FASTLLM_FP8_WARP_LAUNCH(5, 0, 0);  return;
        case 6:  FASTLLM_FP8_WARP_LAUNCH(6, 0, 0);  return;
        case 7:  FASTLLM_FP8_WARP_LAUNCH(7, 0, 0);  return;
        case 8:  FASTLLM_FP8_WARP_LAUNCH(8, 0, 0);  return;
        default: break;
    }

    int i = 0;
    for (; i + 7 < n; i += 8) {
        FASTLLM_FP8_WARP_LAUNCH(8, i, i);
    }
    for (; i + 3 < n; i += 4) {
        FASTLLM_FP8_WARP_LAUNCH(4, i, i);
    }
    for (; i + 1 < n; i += 2) {
        FASTLLM_FP8_WARP_LAUNCH(2, i, i);
    }
    for (; i < n; i++) {
        FASTLLM_FP8_WARP_LAUNCH(1, i, i);
    }
#undef FASTLLM_FP8_WARP_LAUNCH
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfFP8E4M3Block128Kernel1MultiRow(half *A, uint8_t *B, half *C,
                                                    half *bias,
                                                    int m, int k, int perRow) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    // 1. 计算
    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
    const int block_size = 128;
    const float magicScaleConstant = exp2f(8.0f);

    const uint8_t *baseB = B + st * perRow;
    int numBlocks = (m - 1) / block_size + 1;
    union_half4 regA;

    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * block_size;
        int blkEnd = min(blkStart + block_size, m);
        // 数据布局: [fp8_0..fp8_127][float_scale_0][fp8_128..fp8_255][float_scale_1]...
        // 每 (128 + 4) 字节为一个 block
        const uint8_t *blkData = baseB + blk * (block_size + sizeof(float));
        float blkScale = *(float*)(blkData + block_size);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;
            
            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(blkData + localIdx);
                __half2 B01 = make_half2(__short_as_half( (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 7) ), 
                                        __short_as_half( (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 7) ));
                __half2 B23 = make_half2(__short_as_half( (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7) ), 
                                        __short_as_half( (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7) ));
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    regA.in = *reinterpret_cast<const uint2 *>(A + x * m + i);
#if (CUDART_VERSION < 12000) || defined(CUDA_NO_TENSOR_CORE)
                    sdata[x][tid] += ((float)regA.out[0] * (float)B01.x + 
                                        (float)regA.out[1] * (float)B01.y +
                                        (float)regA.out[2] * (float)B23.x +
                                        (float)regA.out[3] * (float)B23.y) * blkScale;
#else
                    __half2 p01 = __hmul2(regA.out2[0], B01);
                    __half2 p23 = __hmul2(regA.out2[1], B23);
                    __half2 sum_halves_vec = __hadd2(p01, p23);
                    __half sum_h = __hadd(sum_halves_vec.x, sum_halves_vec.y);
                    sdata[x][tid] += __half2float(sum_h) * blkScale;
#endif
                }
            } else {
                for (int j = 0; j < remaining; j++) {
                    half bVal = __float2half((float)__ushort_as_half(((blkData[localIdx + j] & 0x80) << 8) | ((blkData[localIdx + j] & 0x7F) << 7)) * blkScale);
#pragma unroll
                    for (int x = 0; x < PART; x++) {
                        sdata[x][tid] += __half2float(A[x * m + i + j]) * __half2float(bVal);
                    }
                }
            }
        }
    }
    __syncthreads();

    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] * magicScaleConstant);
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] * magicScaleConstant + (float)bias[st]);
        }
    }
    __syncthreads();
}

// 优化版本: 每个 warp 负责一行输出。一个 128 大小的量化 block 恰好由 32 个 lane 各处理 4 个
// FP8 权重 (uint32), 完全利用整个 warp (旧版本 64 线程里有一半空闲)。使用 warp shuffle 归约,
// 去除 shared memory 与 __syncthreads, 显著提升访存带宽利用率。
template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfFP8E4M3Block128KernelWarpMultiRow(
        const half * __restrict__ A, const uint8_t * __restrict__ B, half * __restrict__ C,
        const half * __restrict__ bias, int m, int k, int perRow) {
    // grid.y is normally one.  Exact speculative verification uses one
    // independent PART=1 block row for every token so that it executes the
    // same template instantiation (and therefore the same FP16 arithmetic)
    // as ordinary single-token decode.
    A += (size_t)blockIdx.y * m;
    C += (size_t)blockIdx.y * k;
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const float magicScaleConstant = exp2f(8.0f);
    const int block_size = 128;
    const int numBlocks = (m - 1) / block_size + 1;
    const uint8_t *baseB = B + (size_t)st * perRow;

    float acc[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) acc[x] = 0.0f;

    for (int blk = 0; blk < numBlocks; blk++) {
        const int blkStart = blk * block_size;
        const uint8_t *blkData = baseB + (size_t)blk * (block_size + sizeof(float));
        const float blkScale = *(const float*)(blkData + block_size);
        const int localOff = laneId * 4;
        const int i = blkStart + localOff;

        if (i + 3 < m) {
            uint32_t bb = *(const uint32_t*)(blkData + localOff);
            half2 B01 = make_half2(__short_as_half((short)((((bb >> 0)  & 0x80) << 8) | (((bb >> 0)  & 0x7F) << 7))),
                                   __short_as_half((short)((((bb >> 8)  & 0x80) << 8) | (((bb >> 8)  & 0x7F) << 7))));
            half2 B23 = make_half2(__short_as_half((short)((((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 7))),
                                   __short_as_half((short)((((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 7))));
#pragma unroll
            for (int x = 0; x < PART; x++) {
                union_half4 regA;
                regA.in = *reinterpret_cast<const uint2*>(A + (size_t)x * m + i);
                half2 p = __hadd2(__hmul2(regA.out2[0], B01), __hmul2(regA.out2[1], B23));
                acc[x] += (__half2float(p.x) + __half2float(p.y)) * blkScale;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (i + j >= m) break;
                uint8_t bv = blkData[localOff + j];
                float bf = __half2float(__short_as_half((short)(((bv & 0x80) << 8) | ((bv & 0x7F) << 7)))) * blkScale;
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    acc[x] += __half2float(A[(size_t)x * m + i + j]) * bf;
                }
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float r = acc[x] * magicScaleConstant;
            if (bias != nullptr) r += (float)bias[st];
            C[st + (size_t)k * x] = (half)r;
        }
    }
}

// M12A: SM75 8-half-warps/CTA native half2 __hfma2 FP16 x FP8_E4M3_BLOCK_128 GEMV (FP32 block-scale accum, 0 SMEM, STACK:0).
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75GemvHalfFp8Block128WarpKernel(
        const half * __restrict__ A, const uint8_t * __restrict__ B, half * __restrict__ C,
        const half * __restrict__ bias, int m, int k, int perRow) {
    const int row = (blockIdx.x << 3) + (threadIdx.x >> 4);
    if (row >= k) return;
    const int hl = threadIdx.x & 15;
    const int numBlocks = m >> 7;
    const uint8_t *baseB = B + size_t(row) * perRow;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
#pragma unroll 2
    for (int blk = 0; blk < numBlocks; ++blk) {
        const uint8_t *blkData = baseB + size_t(blk) * (128 + sizeof(float));
        const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128));
        const uint32_t *wp = reinterpret_cast<const uint32_t *>(blkData + (hl << 3));
        uint32_t bb0, bb1;
        asm volatile("ld.global.cs.u32 %0, [%2];\nld.global.cs.u32 %1, [%3];\n"
                     : "=r"(bb0), "=r"(bb1) : "l"(wp), "l"(wp + 1));
        const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
        const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
        const int col = (blk << 7) + (hl << 3);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(r) * m + col));
            const half2 *ah = reinterpret_cast<const half2 *>(&av);
            half2 s = __hmul2(w0, ah[0]);
            s = __hfma2(w1, ah[1], s);
            s = __hfma2(w2, ah[2], s);
            s = __hfma2(w3, ah[3], s);
            const float2 sf = __half22float2(s);
            acc[r] = fmaf(sf.x + sf.y, blkScale, acc[r]);
        }
    }
    const float bVal = bias ? __half2float(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (hl == 0) C[size_t(r) * k + row] = __float2half_rn(v * 256.0f + bVal);
    }
}

// M11C-1 / M13-H: SM75 8-half-warps/CTA FP32 x FP8_E4M3_BLOCK_128 -> FP32 GEMV (lm_head, PLE, HC).
// For ROWS >= 2: 4-block (512-col) SMEM half2 staging (4 KiB -> 8 CTAs/SM) + native half2 __hfma2 with FP32 block-scale accum!
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75GemvFp32Fp8Block128WarpWideKernel(
        const float * __restrict__ A, const uint8_t * __restrict__ B, float * __restrict__ C,
        const float * __restrict__ bias, int m, int k, int perRow) {
    const int row = (blockIdx.x << 3) + (threadIdx.x >> 4);
    const int hl = threadIdx.x & 15;
    const int tid = threadIdx.x;
    const int numBlocks = m >> 7;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    if constexpr (ROWS >= 2) {
        constexpr int SUB_BLKS = (ROWS <= 4) ? 4 : 2;
        __shared__ __align__(16) half2 sA[ROWS][SUB_BLKS * 64]; // <= 4096 B -> 8 CTAs/SM!
        auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
            const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
            const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
            return *reinterpret_cast<const half2 *>(&h);
        };
        const bool validRow = (row < k);
        const uint8_t *baseB = validRow ? (B + size_t(row) * perRow) : nullptr;
        for (int blkBase = 0; blkBase < numBlocks; blkBase += SUB_BLKS) {
            const int subCnt = min(SUB_BLKS, numBlocks - blkBase);
            const int tileHalf2 = subCnt << 6; // subCnt * 64 half2 (subCnt * 128 floats)
            const int colBase = blkBase << 7;
            for (int idx = tid; idx < ROWS * tileHalf2; idx += 128) {
                const int r = idx / tileHalf2;
                const int c2 = idx - r * tileHalf2;
                const float2 fv = __ldg(reinterpret_cast<const float2 *>(A + size_t(r) * m + colBase + (c2 << 1)));
                sA[r][c2] = __floats2half2_rn(
                    fmaxf(-65504.0f, fminf(65504.0f, fv.x)),
                    fmaxf(-65504.0f, fminf(65504.0f, fv.y)));
            }
            __syncthreads();
            if (validRow) {
                for (int sub = 0; sub < subCnt; ++sub) {
                    const uint8_t *blkData = baseB + size_t(blkBase + sub) * (128 + sizeof(float));
                    const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128));
                    const uint32_t *wp = reinterpret_cast<const uint32_t *>(blkData + (hl << 3));
                    uint32_t bb0, bb1;
                    asm volatile("ld.global.cs.u32 %0, [%2];\nld.global.cs.u32 %1, [%3];\n"
                                 : "=r"(bb0), "=r"(bb1) : "l"(wp), "l"(wp + 1));
                    const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
                    const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
                    const int sOff = (sub << 6) + (hl << 2);
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        const uint4 av = *reinterpret_cast<const uint4 *>(&sA[r][sOff]);
                        const half2 *ah = reinterpret_cast<const half2 *>(&av);
                        half2 s = __hmul2(w0, ah[0]);
                        s = __hfma2(w1, ah[1], s);
                        s = __hfma2(w2, ah[2], s);
                        s = __hfma2(w3, ah[3], s);
                        const float2 sf = __half22float2(s);
                        acc[r] = fmaf(sf.x + sf.y, blkScale, acc[r]);
                    }
                }
            }
            __syncthreads();
        }
        if (!validRow) return;
    } else {
        if (row >= k) return;
        const uint8_t *baseB = B + size_t(row) * perRow;
        auto decode4 = [](uint32_t bb, float2 &lo, float2 &hi) {
            const uint32_t p0 = __byte_perm(bb, 0u, 0x1404u);
            const uint32_t p1 = __byte_perm(bb, 0u, 0x3424u);
            const uint32_t h0 = (p0 & 0x80008000u) | ((p0 & 0x7f007f00u) >> 1);
            const uint32_t h1 = (p1 & 0x80008000u) | ((p1 & 0x7f007f00u) >> 1);
            lo = __half22float2(*reinterpret_cast<const half2 *>(&h0));
            hi = __half22float2(*reinterpret_cast<const half2 *>(&h1));
        };
#pragma unroll 2
        for (int blk = 0; blk < numBlocks; ++blk) {
            const uint8_t *blkData = baseB + size_t(blk) * (128 + sizeof(float));
            const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128));
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(blkData + (hl << 3));
            const uint32_t bb0 = __ldg(wp);
            const uint32_t bb1 = __ldg(wp + 1);
            float2 f01, f23, f45, f67;
            decode4(bb0, f01, f23);
            decode4(bb1, f45, f67);
            const int col = (blk << 7) + (hl << 3);
            const float *ap = A + col;
            const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
            const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
            const float d0 = fmaf(a0.x, f01.x, fmaf(a0.y, f01.y, fmaf(a0.z, f23.x, a0.w * f23.y)));
            const float d1 = fmaf(a1.x, f45.x, fmaf(a1.y, f45.y, fmaf(a1.z, f67.x, a1.w * f67.y)));
            acc[0] = fmaf(d0 + d1, blkScale, acc[0]);
        }
    }
    const float bVal = bias ? __ldg(bias + row) : 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (hl == 0) C[size_t(r) * k + row] = v * 256.0f + bVal;
    }
}

void LaunchFastllmGemmFp16FP8E4M3Block128(half *input, uint8_t *weight, half *output, half *bias, int n, int m, int k, int perRow, bool exactRows) {
#if !defined(USE_ROCM)
    if (FastllmCudaRuntimeArch() == 75 && n >= 1 && n <= 8 && (m & 127) == 0 &&
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0u) {
        const int grid8 = (k + 7) >> 3;
        switch (n) {
            case 1: FastllmSm75GemvHalfFp8Block128WarpKernel<1><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 2: FastllmSm75GemvHalfFp8Block128WarpKernel<2><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 3: FastllmSm75GemvHalfFp8Block128WarpKernel<3><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 4: FastllmSm75GemvHalfFp8Block128WarpKernel<4><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 5: FastllmSm75GemvHalfFp8Block128WarpKernel<5><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 6: FastllmSm75GemvHalfFp8Block128WarpKernel<6><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 7: FastllmSm75GemvHalfFp8Block128WarpKernel<7><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
            case 8: FastllmSm75GemvHalfFp8Block128WarpKernel<8><<<grid8, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k, perRow); return;
        }
    }
#endif
    constexpr int W = 8; // 每个 block 8 个 warp (256 线程)
    const int grid = (k + W - 1) / W;
#define FASTLLM_FP8_B128_WARP_LAUNCH(PARTVAL, AOFF, COFF) \
    FastllmGemvHalfFP8E4M3Block128KernelWarpMultiRow<W, PARTVAL> <<< grid, W * 32 >>>( \
        input + (AOFF) * m, weight, output + (COFF) * k, bias, m, k, perRow)

    if (exactRows && n > 1) {
        FastllmGemvHalfFP8E4M3Block128KernelWarpMultiRow<W, 1>
            <<<dim3(grid, n), W * 32>>>(
                input, weight, output, bias, m, k, perRow);
        return;
    }

    switch (n) {
        case 1:  FASTLLM_FP8_B128_WARP_LAUNCH(1, 0, 0);  return;
        case 2:  FASTLLM_FP8_B128_WARP_LAUNCH(2, 0, 0);  return;
        case 3:  FASTLLM_FP8_B128_WARP_LAUNCH(3, 0, 0);  return;
        case 4:  FASTLLM_FP8_B128_WARP_LAUNCH(4, 0, 0);  return;
        case 5:  FASTLLM_FP8_B128_WARP_LAUNCH(5, 0, 0);  return;
        case 6:  FASTLLM_FP8_B128_WARP_LAUNCH(6, 0, 0);  return;
        case 7:  FASTLLM_FP8_B128_WARP_LAUNCH(7, 0, 0);  return;
        case 8:  FASTLLM_FP8_B128_WARP_LAUNCH(8, 0, 0);  return;
        default: break;
    }

    {
        int i = 0;
        for (; i + 7 < n; i += 8) {
            FASTLLM_FP8_B128_WARP_LAUNCH(8, i, i);
        }
        for (; i + 3 < n; i += 4) {
            FASTLLM_FP8_B128_WARP_LAUNCH(4, i, i);
        }
        for (; i + 1 < n; i += 2) {
            FASTLLM_FP8_B128_WARP_LAUNCH(2, i, i);
        }
        for (; i < n; i++) {
            FASTLLM_FP8_B128_WARP_LAUNCH(1, i, i);
        }
        return;
    }
#undef FASTLLM_FP8_B128_WARP_LAUNCH
}

static void FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        half *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }
}

static void FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        __nv_bfloat16 *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(__nv_bfloat16));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2Bf16Kernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(__nv_bfloat16));
        }
        checkCudaErrors("Error: CUDA error when moving bf16 bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }
}

static void FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr || weight.extraCudaData.empty() || !weight.extraCudaData[0]) {
        cudaError_t state = cudaSuccess;
        float *cudaBiasData;
        state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        if (weight.extraCudaData.empty()) weight.extraCudaData.resize(1, nullptr);
        weight.extraCudaData[0] = (void*)cudaBiasData;
    }
}

// ============================================================================
// Dual-Format Persistent FP16 Cache (SM75 NVFP4 spare-VRAM acceleration)
//   Keeps compact FP8 weights for rows<=8 (C1/C2 decode: 0 regression!) while
//   pre-packing/dequantizing persistent FP16 copies at model load (BEFORE KV
//   budget sizing -> 0 OOM risk, 0 impact on tight-VRAM FP8) for Prefill & C4!
// ============================================================================
namespace {
struct DualFp16SingleEntry {
    const half *ptr = nullptr;
    int k = 0;
    int m = 0;
};
struct DualFp16PackedKey {
    const void *s0 = nullptr;
    const void *s1 = nullptr;
    const void *s2 = nullptr;
    const void *s3 = nullptr;
    int totalK = 0;
    int m = 0;
    bool operator==(const DualFp16PackedKey &o) const {
        return s0 == o.s0 && s1 == o.s1 && s2 == o.s2 && s3 == o.s3 &&
               totalK == o.totalK && m == o.m;
    }
};
struct DualFp16PackedKeyHash {
    size_t operator()(const DualFp16PackedKey &k) const {
        uint64_t h = reinterpret_cast<uintptr_t>(k.s0) * 11400714819323198485ULL;
        h ^= reinterpret_cast<uintptr_t>(k.s1) * 14029467366897019727ULL;
        h ^= reinterpret_cast<uintptr_t>(k.s2) * 1609587929392839161ULL;
        h ^= reinterpret_cast<uintptr_t>(k.s3) * 9650029242287828579ULL;
        h ^= (uint64_t(uint32_t(k.totalK)) << 32) ^ uint64_t(uint32_t(k.m));
        return static_cast<size_t>(h ^ (h >> 33));
    }
};
struct DualFp16DevCache {
    std::atomic<bool> ready{false};
    std::mutex mu;
    std::unordered_map<const void *, DualFp16SingleEntry> singles;
    std::unordered_map<DualFp16PackedKey, const half *, DualFp16PackedKeyHash> packed;
    size_t allocBytes = 0;
    void *decodeScratch = nullptr;
    size_t decodeScratchBytes = 0;
    std::vector<void *> slabs;
    uint8_t *slabCur = nullptr;
    size_t slabRem = 0;
};
constexpr int kDualFp16MaxDevs = 16;
DualFp16DevCache g_dualFp16Caches[kDualFp16MaxDevs];

static half *DualFp16SlabAlloc(DualFp16DevCache &c, size_t bytes) {
    const size_t aligned = (bytes + 255u) & ~size_t(255u);
    if (aligned > c.slabRem) {
        constexpr size_t kSlabBytes = 64ULL << 20; // 64 MiB slabs eliminate 2 MiB cudaMalloc rounding waste!
        const size_t chunk = (aligned > kSlabBytes) ? ((aligned + (2ULL << 20) - 1) & ~((2ULL << 20) - 1)) : kSlabBytes;
        void *raw = nullptr;
        if (cudaMalloc(&raw, chunk) != cudaSuccess || !raw) {
            cudaGetLastError();
            if (chunk > aligned) {
                if (cudaMalloc(&raw, aligned) != cudaSuccess || !raw) {
                    cudaGetLastError();
                    return nullptr;
                }
                c.slabs.push_back(raw);
                return static_cast<half *>(raw);
            }
            return nullptr;
        }
        c.slabs.push_back(raw);
        c.slabCur = static_cast<uint8_t *>(raw);
        c.slabRem = chunk;
    }
    half *ptr = reinterpret_cast<half *>(c.slabCur);
    c.slabCur += aligned;
    c.slabRem -= aligned;
    return ptr;
}
} // namespace

bool FastllmCudaHasDualFp16Cache(int dev) {
    if (dev < 0 || dev >= kDualFp16MaxDevs) return false;
    return g_dualFp16Caches[dev].ready.load(std::memory_order_acquire);
}

void *FastllmCudaGetDualFp16DecodeScratch(int dev, size_t needBytes) {
    if (dev < 0 || dev >= kDualFp16MaxDevs) return nullptr;
    auto &c = g_dualFp16Caches[dev];
    if (!c.ready.load(std::memory_order_acquire)) return nullptr;
    return (c.decodeScratch && c.decodeScratchBytes >= needBytes) ? c.decodeScratch : nullptr;
}

const void *FastllmCudaLookupDualFp16Weight(int dev, const void *fp8Src, int k, int m) {
    if (!fp8Src || dev < 0 || dev >= kDualFp16MaxDevs) return nullptr;
    auto &c = g_dualFp16Caches[dev];
    if (!c.ready.load(std::memory_order_acquire)) return nullptr;
    auto it = c.singles.find(fp8Src);
    if (it == c.singles.end()) return nullptr;
    if (it->second.k != k || it->second.m != m) return nullptr;
    return it->second.ptr;
}

const void *FastllmCudaLookupDualFp16Packed(
        int dev, const void *s0, const void *s1, const void *s2, const void *s3, int totalK, int m) {
    if (!s0 || dev < 0 || dev >= kDualFp16MaxDevs) return nullptr;
    auto &c = g_dualFp16Caches[dev];
    if (!c.ready.load(std::memory_order_acquire)) return nullptr;
    DualFp16PackedKey key{s0, s1, s2, s3, totalK, m};
    auto it = c.packed.find(key);
    return (it == c.packed.end()) ? nullptr : it->second;
}

bool FastllmCudaRegisterDualFp16Weight(int dev, const void *fp8Src, int k, int m) {
    if (!fp8Src || k <= 0 || m <= 0 || (m % 128) != 0 || dev < 0 || dev >= kDualFp16MaxDevs) return false;
    auto &c = g_dualFp16Caches[dev];
    std::lock_guard<std::mutex> lock(c.mu);
    auto it = c.singles.find(fp8Src);
    if (it != c.singles.end() && it->second.k == k && it->second.m == m) return true;
    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (prevDev != dev) cudaSetDevice(dev);
    const size_t bytes = size_t(k) * size_t(m) * sizeof(half);
    half *buf = DualFp16SlabAlloc(c, bytes);
    if (!buf) {
        if (prevDev >= 0 && prevDev != dev) cudaSetDevice(prevDev);
        return false;
    }
    FastllmCudaFP8E4M3Block128ToHalfScaled(static_cast<const uint8_t *>(fp8Src), buf, k, m);
    if (prevDev >= 0 && prevDev != dev) cudaSetDevice(prevDev);
    c.singles[fp8Src] = DualFp16SingleEntry{buf, k, m};
    c.allocBytes += bytes;
    return true;
}

bool FastllmCudaRegisterDualFp16Packed4(
        int dev,
        const void *src0, bool isFp8_0, int k0,
        const void *src1, bool isFp8_1, int k1,
        const void *src2, bool isFp8_2, int k2,
        const void *src3, bool isFp8_3, int k3,
        int m, int paddedTotalK, bool registerSubSlices) {
    if (!src0 || k0 <= 0 || m <= 0 || (m % 128) != 0 || dev < 0 || dev >= kDualFp16MaxDevs) return false;
    const int sumK = k0 + (src1 ? k1 : 0) + (src2 ? k2 : 0) + (src3 ? k3 : 0);
    if (paddedTotalK < sumK) return false;
    auto &c = g_dualFp16Caches[dev];
    std::lock_guard<std::mutex> lock(c.mu);
    DualFp16PackedKey fullKey{src0, src1, src2, src3, paddedTotalK, m};
    if (c.packed.find(fullKey) != c.packed.end()) return true;

    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (prevDev != dev) cudaSetDevice(dev);
    const size_t bytes = size_t(paddedTotalK) * size_t(m) * sizeof(half);
    half *buf = DualFp16SlabAlloc(c, bytes);
    if (!buf) {
        if (prevDev >= 0 && prevDev != dev) cudaSetDevice(prevDev);
        return false;
    }
    cudaStream_t st = cudaStreamPerThread;
    auto fillPart = [&](const void *src, bool isFp8, int k, size_t rowOff) {
        if (!src || k <= 0) return;
        half *dst = buf + rowOff * size_t(m);
        if (isFp8) {
            FastllmCudaFP8E4M3Block128ToHalfScaled(static_cast<const uint8_t *>(src), dst, k, m);
        } else {
            cudaMemcpyAsync(dst, src, size_t(k) * size_t(m) * sizeof(half), cudaMemcpyDeviceToDevice, st);
        }
    };
    size_t off = 0;
    fillPart(src0, isFp8_0, k0, off);
    const size_t off0 = off; off += k0;
    const size_t off1 = off; if (src1) { fillPart(src1, isFp8_1, k1, off); off += k1; }
    const size_t off2 = off; if (src2) { fillPart(src2, isFp8_2, k2, off); off += k2; }
    const size_t off3 = off; if (src3) { fillPart(src3, isFp8_3, k3, off); off += k3; }
    if (paddedTotalK > sumK) {
        cudaMemsetAsync(buf + size_t(sumK) * size_t(m), 0,
                        size_t(paddedTotalK - sumK) * size_t(m) * sizeof(half), st);
    }
    if (prevDev >= 0 && prevDev != dev) cudaSetDevice(prevDev);

    c.packed[fullKey] = buf;
    c.allocBytes += bytes;
    if (registerSubSlices) {
        if (isFp8_0) c.singles[src0] = DualFp16SingleEntry{buf + off0 * size_t(m), k0, m};
        if (src1 && isFp8_1) c.singles[src1] = DualFp16SingleEntry{buf + off1 * size_t(m), k1, m};
        if (src2 && isFp8_2) c.singles[src2] = DualFp16SingleEntry{buf + off2 * size_t(m), k2, m};
        if (src3 && isFp8_3) c.singles[src3] = DualFp16SingleEntry{buf + off3 * size_t(m), k3, m};
        if (src0 && src1 && src2 && src3) {
            c.packed[DualFp16PackedKey{src0, src1, src2, nullptr, k0 + k1 + k2, m}] = buf;
            c.packed[DualFp16PackedKey{src1, src2, nullptr, nullptr, k1 + k2, m}] = buf + off1 * size_t(m);
        }
    }
    return true;
}

void FastllmCudaFinalizeDualFp16Cache(int dev) {
    if (dev < 0 || dev >= kDualFp16MaxDevs) return;
    auto &c = g_dualFp16Caches[dev];
    std::lock_guard<std::mutex> lock(c.mu);
    // Always allocate the 1 MiB decodeScratch even when a rank (e.g. SplitPlane5 Rank 4)
    // registers 0 Dual-FP16 weights so Sm75W8A16TcSmemBSplit2MultiRowKernel can run on lm_head!
    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (prevDev != dev) cudaSetDevice(dev);
    if (!c.decodeScratch) {
        const size_t scrBytes = 1024ULL * 1024ULL; // 1 MiB persistent decode TC scratch (fits 64 rows x 8192 cols FP16)
        if (cudaMalloc(&c.decodeScratch, scrBytes) == cudaSuccess && c.decodeScratch) {
            c.decodeScratchBytes = scrBytes;
            c.allocBytes += scrBytes;
        } else {
            cudaGetLastError();
            c.decodeScratch = nullptr;
            c.decodeScratchBytes = 0;
        }
    }
    cudaStreamSynchronize(cudaStreamPerThread);
    if (prevDev >= 0 && prevDev != dev) cudaSetDevice(prevDev);
    c.ready.store(true, std::memory_order_release);
}

size_t FastllmCudaDualFp16CacheBytes(int dev, int *singleCountOut, int *packedCountOut) {
    if (dev < 0 || dev >= kDualFp16MaxDevs) return 0;
    auto &c = g_dualFp16Caches[dev];
    std::lock_guard<std::mutex> lock(c.mu);
    if (singleCountOut) *singleCountOut = int(c.singles.size());
    if (packedCountOut) *packedCountOut = int(c.packed.size());
    return c.allocBytes;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {
__device__ __forceinline__ uint32_t Sm75W8A16Fp8PairToH2(uint32_t bb, int hi) {
    const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
    return (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
}

__device__ __forceinline__ uint32_t Sm75W8A16LdCsU32(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// SM75 W8A16 mma.m16n8k8.f32 128B-coalesced SMEM-B + intra-CTA Split-K=2 kernel (REG<=64, STACK:0!).
// Union SMEM (4,352 B -> 7 CTAs/SM at 32 KiB SMEM + 32 KiB L1), pointer hoisting, parallel scale loads.
template <int MAX_M, typename OutT>
__global__ __launch_bounds__(128, MAX_M <= 8 ? 8 : 6)
void Sm75W8A16TcSmemBSplit2Kernel(
        const half * __restrict__ A,
        const uint8_t * __restrict__ W,
        const OutT * __restrict__ bias,
        OutT * __restrict__ C,
        int M, int N, int K) {
    constexpr int WARPS_N = 2;
    constexpr int WARPS_K = 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int nBase = (blockIdx.x * WARPS_N + wn) * 8;
    const bool activeWarp = (nBase < N);
    const bool fullN = (nBase + 8 <= N);
    const bool valid0 = (gid < M);
    const bool valid1 = (MAX_M > 8) && ((gid + 8) < M);

    union SharedBuf {
        struct {
            uint32_t w[4][8][33];
            float s[4][8];
        } st;
        float red[WARPS_K][WARPS_N][MAX_M][8];
    };
    __shared__ SharedBuf smem;

    const int numBlocks = K >> 7;
    const size_t perRow = size_t(numBlocks) * 132;
    const half *aRow0 = valid0 ? (A + size_t(gid) * K) : A;
    const half *aRow1 = valid1 ? (A + size_t(gid + 8) * K) : A;
    const uint32_t zeroReg = 0u;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    if (activeWarp) {
        const uint8_t *bp0 = W + size_t(nBase) * perRow + size_t(wk) * 132;
        for (int blk = wk; blk < numBlocks; blk += WARPS_K, bp0 += size_t(WARPS_K) * 132) {
            const uint8_t *rp = bp0;
#pragma unroll 2
            for (int r = 0; r < 8; ++r, rp += perRow) {
                if (fullN || (nBase + r) < N) {
                    smem.st.w[warp][r][lane] = Sm75W8A16LdCsU32(rp + lane * 4);
                } else {
                    smem.st.w[warp][r][lane] = 0u;
                }
            }
            if (lane < 8) {
                smem.st.s[warp][lane] = (fullN || (nBase + lane) < N)
                    ? (__ldg(reinterpret_cast<const float *>(bp0 + size_t(lane) * perRow + 128)) * 256.0f)
                    : 0.0f;
            }
            __syncwarp();
            const float sC0 = smem.st.s[warp][tid4 * 2];
            const float sC1 = smem.st.s[warp][tid4 * 2 + 1];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 2
            for (int q = 0; q < 4; ++q) {
                const int wIdx = q * 8 + tid4 * 2;
                const uint32_t w0 = smem.st.w[warp][gid][wIdx];
                const uint32_t w1 = smem.st.w[warp][gid][wIdx + 1];
                const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
                const uint4 a0q = valid0 ? __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff)) : make_uint4(0, 0, 0, 0);
                uint4 a1q = make_uint4(zeroReg, zeroReg, zeroReg, zeroReg);
                if constexpr (MAX_M > 8) {
                    if (valid1) a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
                }
                const uint32_t b0 = Sm75W8A16Fp8PairToH2(w0, 0), b1 = Sm75W8A16Fp8PairToH2(w0, 1);
                const uint32_t b2 = Sm75W8A16Fp8PairToH2(w1, 0), b3 = Sm75W8A16Fp8PairToH2(w1, 1);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                      "r"(a0q.y), "r"(a1q.y), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                      "r"(a0q.w), "r"(a1q.w), "r"(b3));
            }
            tot0 = fmaf(d0, sC0, tot0);
            tot1 = fmaf(d1, sC1, tot1);
            if constexpr (MAX_M > 8) {
                tot2 = fmaf(d2, sC0, tot2);
                tot3 = fmaf(d3, sC1, tot3);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (valid0) {
        smem.red[wk][wn][gid][tid4 * 2] = tot0;
        smem.red[wk][wn][gid][tid4 * 2 + 1] = tot1;
    }
    if constexpr (MAX_M > 8) {
        if (valid1) {
            smem.red[wk][wn][gid + 8][tid4 * 2] = tot2;
            smem.red[wk][wn][gid + 8][tid4 * 2 + 1] = tot3;
        }
    }
    __syncthreads();

    if (wk == 0 && activeWarp) {
        const int c0 = nBase + tid4 * 2;
        const int c1 = c0 + 1;
        auto toOut = [](float v) -> OutT {
            if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(v);
            else return v;
        };
        auto readBias = [&](int c) -> float {
            if (!bias || c >= N) return 0.0f;
            if constexpr (std::is_same_v<OutT, half>) return __half2float(__ldg(bias + c));
            else return __ldg(bias + c);
        };
        const float b0 = readBias(c0);
        const float b1 = readBias(c1);
        if (valid0) {
            const float r0 = smem.red[0][wn][gid][tid4 * 2] + smem.red[1][wn][gid][tid4 * 2] + b0;
            const float r1 = smem.red[0][wn][gid][tid4 * 2 + 1] + smem.red[1][wn][gid][tid4 * 2 + 1] + b1;
            if (c0 < N) C[size_t(gid) * N + c0] = toOut(r0);
            if (c1 < N) C[size_t(gid) * N + c1] = toOut(r1);
        }
        if constexpr (MAX_M > 8) {
            if (valid1) {
                const float r2 = smem.red[0][wn][gid + 8][tid4 * 2] + smem.red[1][wn][gid + 8][tid4 * 2] + b0;
                const float r3 = smem.red[0][wn][gid + 8][tid4 * 2 + 1] + smem.red[1][wn][gid + 8][tid4 * 2 + 1] + b1;
                if (c0 < N) C[size_t(gid + 8) * N + c0] = toOut(r2);
                if (c1 < N) C[size_t(gid + 8) * N + c1] = toOut(r3);
            }
        }
    }
}

// Wave 4C-2b: Multi-16-row (M=17..64) SM75 W8A16 TC kernel for lm_head.weight (k>=16384).
// Reads 105 MiB FP8 lm_head ONCE (vs 6x = 630 MiB SIMT GEMV at C8!), reusing dequantized FP16 weights
// in registers across TILES_16 x 16 rows with zero extra SMEM and FP32 TC accumulation.
template <int TILES_16, typename OutT>
__global__ __launch_bounds__(128, 4)
void Sm75W8A16TcSmemBSplit2MultiRowKernel(
        const half * __restrict__ A,
        const uint8_t * __restrict__ W,
        const OutT * __restrict__ bias,
        OutT * __restrict__ C,
        int M, int N, int K) {
    constexpr int WARPS_N = 2;
    constexpr int WARPS_K = 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int nBase = (blockIdx.x * WARPS_N + wn) * 8;
    const bool activeWarp = (nBase < N);
    const bool fullN = (nBase + 8 <= N);

    union SharedBuf {
        struct {
            uint32_t w[4][8][33];
            float s[4][8];
        } st;
        float red[WARPS_K][WARPS_N][16][8];
    };
    __shared__ SharedBuf smem;

    const int numBlocks = K >> 7;
    const size_t perRow = size_t(numBlocks) * 132;
    float tot[TILES_16][4];
#pragma unroll
    for (int t = 0; t < TILES_16; ++t) {
        tot[t][0] = 0.0f; tot[t][1] = 0.0f; tot[t][2] = 0.0f; tot[t][3] = 0.0f;
    }

    if (activeWarp) {
        const uint8_t *bp0 = W + size_t(nBase) * perRow + size_t(wk) * 132;
        for (int blk = wk; blk < numBlocks; blk += WARPS_K, bp0 += size_t(WARPS_K) * 132) {
            const uint8_t *rp = bp0;
#pragma unroll 2
            for (int r = 0; r < 8; ++r, rp += perRow) {
                if (fullN || (nBase + r) < N) {
                    smem.st.w[warp][r][lane] = Sm75W8A16LdCsU32(rp + lane * 4);
                } else {
                    smem.st.w[warp][r][lane] = 0u;
                }
            }
            if (lane < 8) {
                smem.st.s[warp][lane] = (fullN || (nBase + lane) < N)
                    ? (__ldg(reinterpret_cast<const float *>(bp0 + size_t(lane) * perRow + 128)) * 256.0f)
                    : 0.0f;
            }
            __syncwarp();
            const float sC0 = smem.st.s[warp][tid4 * 2];
            const float sC1 = smem.st.s[warp][tid4 * 2 + 1];
            float d[TILES_16][4];
#pragma unroll
            for (int t = 0; t < TILES_16; ++t) {
                d[t][0] = 0.0f; d[t][1] = 0.0f; d[t][2] = 0.0f; d[t][3] = 0.0f;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int wIdx = q * 8 + tid4 * 2;
                const uint32_t w0 = smem.st.w[warp][gid][wIdx];
                const uint32_t w1 = smem.st.w[warp][gid][wIdx + 1];
                const uint32_t b0 = Sm75W8A16Fp8PairToH2(w0, 0), b1 = Sm75W8A16Fp8PairToH2(w0, 1);
                const uint32_t b2 = Sm75W8A16Fp8PairToH2(w1, 0), b3 = Sm75W8A16Fp8PairToH2(w1, 1);
                const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
#pragma unroll
                for (int t = 0; t < TILES_16; ++t) {
                    const int r0 = t * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint4 a0q = (r0 < M)
                        ? __ldg(reinterpret_cast<const uint4 *>(A + size_t(r0) * K + colOff))
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 a1q = (r1 < M)
                        ? __ldg(reinterpret_cast<const uint4 *>(A + size_t(r1) * K + colOff))
                        : make_uint4(0u, 0u, 0u, 0u);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                        : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                          "r"(a0q.y), "r"(a1q.y), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                        : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                          "r"(a0q.w), "r"(a1q.w), "r"(b3));
                }
            }
#pragma unroll
            for (int t = 0; t < TILES_16; ++t) {
                tot[t][0] = fmaf(d[t][0], sC0, tot[t][0]);
                tot[t][1] = fmaf(d[t][1], sC1, tot[t][1]);
                tot[t][2] = fmaf(d[t][2], sC0, tot[t][2]);
                tot[t][3] = fmaf(d[t][3], sC1, tot[t][3]);
            }
            __syncwarp();
        }
    }

    const int c0 = nBase + tid4 * 2;
    const int c1 = c0 + 1;
    auto toOut = [](float v) -> OutT {
        if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(v);
        else return v;
    };
    auto readBias = [&](int c) -> float {
        if (!bias || c >= N) return 0.0f;
        if constexpr (std::is_same_v<OutT, half>) return __half2float(__ldg(bias + c));
        else return __ldg(bias + c);
    };
    const float b0 = (wk == 0 && activeWarp) ? readBias(c0) : 0.0f;
    const float b1 = (wk == 0 && activeWarp) ? readBias(c1) : 0.0f;

#pragma unroll
    for (int t = 0; t < TILES_16; ++t) {
        const int r0 = t * 16 + gid;
        const int r1 = r0 + 8;
        __syncthreads();
        if (r0 < M) {
            smem.red[wk][wn][gid][tid4 * 2] = tot[t][0];
            smem.red[wk][wn][gid][tid4 * 2 + 1] = tot[t][1];
        }
        if (r1 < M) {
            smem.red[wk][wn][gid + 8][tid4 * 2] = tot[t][2];
            smem.red[wk][wn][gid + 8][tid4 * 2 + 1] = tot[t][3];
        }
        __syncthreads();
        if (wk == 0 && activeWarp) {
            if (r0 < M) {
                const float v0 = smem.red[0][wn][gid][tid4 * 2] + smem.red[1][wn][gid][tid4 * 2] + b0;
                const float v1 = smem.red[0][wn][gid][tid4 * 2 + 1] + smem.red[1][wn][gid][tid4 * 2 + 1] + b1;
                if (c0 < N) C[size_t(r0) * N + c0] = toOut(v0);
                if (c1 < N) C[size_t(r0) * N + c1] = toOut(v1);
            }
            if (r1 < M) {
                const float v2 = smem.red[0][wn][gid + 8][tid4 * 2] + smem.red[1][wn][gid + 8][tid4 * 2] + b0;
                const float v3 = smem.red[0][wn][gid + 8][tid4 * 2 + 1] + smem.red[1][wn][gid + 8][tid4 * 2 + 1] + b1;
                if (c0 < N) C[size_t(r1) * N + c0] = toOut(v2);
                if (c1 < N) C[size_t(r1) * N + c1] = toOut(v3);
            }
        }
    }
}

__global__ __launch_bounds__(256) void Sm75ClampFloat2HalfVec4Kernel(
        const float4 * __restrict__ src, uint2 * __restrict__ dst, int n4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 f = __ldg(src + idx);
    const half2 h0 = __floats2half2_rn(
        fminf(fmaxf(f.x, -65504.0f), 65504.0f),
        fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    const half2 h1 = __floats2half2_rn(
        fminf(fmaxf(f.z, -65504.0f), 65504.0f),
        fminf(fmaxf(f.w, -65504.0f), 65504.0f));
    dst[idx] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                          *reinterpret_cast<const uint32_t *>(&h1));
}

// Phase 4B: Fused FP32-Input SM75 W8A16 mma.m16n8k8.f32 128B-coalesced SMEM-B + Split-K=2 kernel.
// Eliminates Float2Half kernel launch & inHalf scratch on LM_Head (62080x2048); keeps A[4][2048] (32 KiB) L1-resident!
template <int MAX_M>
__global__ __launch_bounds__(128, MAX_M <= 8 ? 8 : 6)
void Sm75W8A16TcSmemBSplit2Fp32InKernel(
        const float * __restrict__ A,
        const uint8_t * __restrict__ W,
        const float * __restrict__ bias,
        float * __restrict__ C,
        int M, int N, int K) {
    constexpr int WARPS_N = 2;
    constexpr int WARPS_K = 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int nBase = (blockIdx.x * WARPS_N + wn) * 8;
    const bool activeWarp = (nBase < N);
    const bool fullN = (nBase + 8 <= N);
    const bool valid0 = (gid < M);
    const bool valid1 = (MAX_M > 8) && ((gid + 8) < M);

    union SharedBuf {
        struct {
            uint32_t w[4][8][33];
            float s[4][8];
        } st;
        float red[WARPS_K][WARPS_N][MAX_M][8];
    };
    __shared__ SharedBuf smem;

    const int numBlocks = K >> 7;
    const size_t perRow = size_t(numBlocks) * 132;
    const float *aRow0 = valid0 ? (A + size_t(gid) * K) : A;
    const float *aRow1 = valid1 ? (A + size_t(gid + 8) * K) : A;
    const uint32_t zeroReg = 0u;

    auto cvt4 = [](const float *p) -> uint2 {
        const float4 f = __ldg(reinterpret_cast<const float4 *>(p));
        const half2 h0 = __floats2half2_rn(
            fminf(fmaxf(f.x, -65504.0f), 65504.0f),
            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
        const half2 h1 = __floats2half2_rn(
            fminf(fmaxf(f.z, -65504.0f), 65504.0f),
            fminf(fmaxf(f.w, -65504.0f), 65504.0f));
        return make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                          *reinterpret_cast<const uint32_t *>(&h1));
    };

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    if (activeWarp) {
        const uint8_t *bp0 = W + size_t(nBase) * perRow + size_t(wk) * 132;
        for (int blk = wk; blk < numBlocks; blk += WARPS_K, bp0 += size_t(WARPS_K) * 132) {
            const uint8_t *rp = bp0;
#pragma unroll 2
            for (int r = 0; r < 8; ++r, rp += perRow) {
                if (fullN || (nBase + r) < N) {
                    smem.st.w[warp][r][lane] = Sm75W8A16LdCsU32(rp + lane * 4);
                } else {
                    smem.st.w[warp][r][lane] = 0u;
                }
            }
            if (lane < 8) {
                smem.st.s[warp][lane] = (fullN || (nBase + lane) < N)
                    ? (__ldg(reinterpret_cast<const float *>(bp0 + size_t(lane) * perRow + 128)) * 256.0f)
                    : 0.0f;
            }
            __syncwarp();
            const float sC0 = smem.st.s[warp][tid4 * 2];
            const float sC1 = smem.st.s[warp][tid4 * 2 + 1];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const int wIdx = q * 8 + tid4 * 2;
                const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
                {
                    const uint32_t w0 = smem.st.w[warp][gid][wIdx];
                    const uint2 a0 = valid0 ? cvt4(aRow0 + colOff) : make_uint2(zeroReg, zeroReg);
                    uint2 a1 = make_uint2(zeroReg, zeroReg);
                    if constexpr (MAX_M > 8) {
                        if (valid1) a1 = cvt4(aRow1 + colOff);
                    }
                    const uint32_t b0 = Sm75W8A16Fp8PairToH2(w0, 0);
                    const uint32_t b1 = Sm75W8A16Fp8PairToH2(w0, 1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0.x), "r"(a1.x), "r"(b0),
                          "r"(a0.y), "r"(a1.y), "r"(b1));
                }
                {
                    const uint32_t w1 = smem.st.w[warp][gid][wIdx + 1];
                    const uint2 a0 = valid0 ? cvt4(aRow0 + colOff + 4) : make_uint2(zeroReg, zeroReg);
                    uint2 a1 = make_uint2(zeroReg, zeroReg);
                    if constexpr (MAX_M > 8) {
                        if (valid1) a1 = cvt4(aRow1 + colOff + 4);
                    }
                    const uint32_t b2 = Sm75W8A16Fp8PairToH2(w1, 0);
                    const uint32_t b3 = Sm75W8A16Fp8PairToH2(w1, 1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0.x), "r"(a1.x), "r"(b2),
                          "r"(a0.y), "r"(a1.y), "r"(b3));
                }
            }
            tot0 = fmaf(d0, sC0, tot0);
            tot1 = fmaf(d1, sC1, tot1);
            if constexpr (MAX_M > 8) {
                tot2 = fmaf(d2, sC0, tot2);
                tot3 = fmaf(d3, sC1, tot3);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (valid0) {
        smem.red[wk][wn][gid][tid4 * 2] = tot0;
        smem.red[wk][wn][gid][tid4 * 2 + 1] = tot1;
    }
    if constexpr (MAX_M > 8) {
        if (valid1) {
            smem.red[wk][wn][gid + 8][tid4 * 2] = tot2;
            smem.red[wk][wn][gid + 8][tid4 * 2 + 1] = tot3;
        }
    }
    __syncthreads();

    if (wk == 0 && activeWarp) {
        const int c0 = nBase + tid4 * 2;
        const int c1 = c0 + 1;
        const float b0 = (bias && c0 < N) ? __ldg(bias + c0) : 0.0f;
        const float b1 = (bias && c1 < N) ? __ldg(bias + c1) : 0.0f;
        if (valid0) {
            const float r0 = smem.red[0][wn][gid][tid4 * 2] + smem.red[1][wn][gid][tid4 * 2] + b0;
            const float r1 = smem.red[0][wn][gid][tid4 * 2 + 1] + smem.red[1][wn][gid][tid4 * 2 + 1] + b1;
            if (c0 < N) C[size_t(gid) * N + c0] = r0;
            if (c1 < N) C[size_t(gid) * N + c1] = r1;
        }
        if constexpr (MAX_M > 8) {
            if (valid1) {
                const float r2 = smem.red[0][wn][gid + 8][tid4 * 2] + smem.red[1][wn][gid + 8][tid4 * 2] + b0;
                const float r3 = smem.red[0][wn][gid + 8][tid4 * 2 + 1] + smem.red[1][wn][gid + 8][tid4 * 2 + 1] + b1;
                if (c0 < N) C[size_t(gid + 8) * N + c0] = r2;
                if (c1 < N) C[size_t(gid + 8) * N + c1] = r3;
            }
        }
    }
}

// SM75 W8A16 mma.m16n8k8.f32 Zero-SMEM 32B-sector-coalesced kernel (STACK:0, SHARED:0!).
// Proven 290.4 GB/s for medium N (1024..8192) at M=2..8!
template <int MAX_M, typename OutT>
__global__ __launch_bounds__(128, 8)
void Sm75W8A16TcPipeN8Kernel(
        const half * __restrict__ A,
        const uint8_t * __restrict__ W,
        const OutT * __restrict__ bias,
        OutT * __restrict__ C,
        int M, int N, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int nBase = (blockIdx.x * 4 + warp) * 8;
    if (nBase >= N) return;

    const int numBlocks = K >> 7;
    const int perRow = numBlocks * 132;
    const int myN = nBase + gid;
    const uint8_t *wRow = (myN < N) ? (W + size_t(myN) * perRow) : nullptr;
    const half *aRow0 = (gid < M) ? (A + size_t(gid) * K) : A;
    const half *aRow1 = (MAX_M > 8 && (gid + 8) < M) ? (A + size_t(gid + 8) * K) : A;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (int blk = 0; blk < numBlocks; ++blk) {
        const uint8_t *bPtr = wRow + size_t(blk) * 132;
        const float myScale = wRow ? (__ldg(reinterpret_cast<const float *>(bPtr + 128)) * 256.0f) : 0.0f;
        const float sC0 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3));
        const float sC1 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3) + 4);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int baseOff = (q << 5) + (tid4 << 3);
            const uint32_t w0 = wRow ? Sm75W8A16LdCsU32(bPtr + baseOff) : 0u;
            const uint32_t w1 = wRow ? Sm75W8A16LdCsU32(bPtr + baseOff + 4) : 0u;
            const int colOff = (blk << 7) + baseOff;
            const uint4 a0q = __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff));
            uint4 a1q = make_uint4(0, 0, 0, 0);
            if constexpr (MAX_M > 8) {
                a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
            }
            const uint32_t b0 = Sm75W8A16Fp8PairToH2(w0, 0), b1 = Sm75W8A16Fp8PairToH2(w0, 1);
            const uint32_t b2 = Sm75W8A16Fp8PairToH2(w1, 0), b3 = Sm75W8A16Fp8PairToH2(w1, 1);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                  "r"(a0q.y), "r"(a1q.y), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                  "r"(a0q.w), "r"(a1q.w), "r"(b3));
        }
        tot0 = fmaf(d0, sC0, tot0);
        tot1 = fmaf(d1, sC1, tot1);
        if constexpr (MAX_M > 8) {
            tot2 = fmaf(d2, sC0, tot2);
            tot3 = fmaf(d3, sC1, tot3);
        }
    }
    const int c0 = nBase + tid4 * 2, c1 = c0 + 1;
    auto toOut = [](float v) -> OutT {
        if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(v);
        else return v;
    };
    auto readBias = [&](int c) -> float {
        if (!bias || c >= N) return 0.0f;
        if constexpr (std::is_same_v<OutT, half>) return __half2float(__ldg(bias + c));
        else return __ldg(bias + c);
    };
    const float b0 = readBias(c0), b1 = readBias(c1);
    if (gid < M) {
        if (c0 < N) C[size_t(gid) * N + c0] = toOut(tot0 + b0);
        if (c1 < N) C[size_t(gid) * N + c1] = toOut(tot1 + b1);
    }
    if constexpr (MAX_M > 8) {
        if ((gid + 8) < M) {
            if (c0 < N) C[size_t(gid + 8) * N + c0] = toOut(tot2 + b0);
            if (c1 < N) C[size_t(gid + 8) * N + c1] = toOut(tot3 + b1);
        }
    }
}

// SM75 W8A16 mma.m16n8k8.f32 2-N-tile/warp kernel (2x A reuse, STACK:0, SHARED:0!).
// Proven 227 GB/s for medium N (1024..8192) at M=9..16 (1.51x faster than Dual-FP16 cuBLAS!).
template <int MAX_M, typename OutT>
__global__ __launch_bounds__(128, 4)
void Sm75W8A16TcN16Kernel(
        const half * __restrict__ A,
        const uint8_t * __restrict__ W,
        const OutT * __restrict__ bias,
        OutT * __restrict__ C,
        int M, int N, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int nBase = (blockIdx.x * 4 + warp) * 16;
    if (nBase >= N) return;

    const int numBlocks = K >> 7;
    const int perRow = numBlocks * 132;
    const int myN0 = nBase + gid;
    const int myN1 = nBase + 8 + gid;
    const uint8_t *wRow0 = (myN0 < N) ? (W + size_t(myN0) * perRow) : nullptr;
    const uint8_t *wRow1 = (myN1 < N) ? (W + size_t(myN1) * perRow) : nullptr;
    const half *aRow0 = (gid < M) ? (A + size_t(gid) * K) : A;
    const half *aRow1 = (MAX_M > 8 && (gid + 8) < M) ? (A + size_t(gid + 8) * K) : A;

    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
    for (int blk = 0; blk < numBlocks; ++blk) {
        const uint8_t *bPtr0 = wRow0 + size_t(blk) * 132;
        const uint8_t *bPtr1 = wRow1 + size_t(blk) * 132;
        const float ms0 = wRow0 ? (__ldg(reinterpret_cast<const float *>(bPtr0 + 128)) * 256.0f) : 0.0f;
        const float ms1 = wRow1 ? (__ldg(reinterpret_cast<const float *>(bPtr1 + 128)) * 256.0f) : 0.0f;
        const float s00 = __shfl_sync(0xffffffffu, ms0, (tid4 << 3));
        const float s01 = __shfl_sync(0xffffffffu, ms0, (tid4 << 3) + 4);
        const float s10 = __shfl_sync(0xffffffffu, ms1, (tid4 << 3));
        const float s11 = __shfl_sync(0xffffffffu, ms1, (tid4 << 3) + 4);

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int subOff = (s << 4) + (tid4 << 2);
            const uint32_t w0W = wRow0 ? Sm75W8A16LdCsU32(bPtr0 + subOff) : 0u;
            const uint32_t w1W = wRow1 ? Sm75W8A16LdCsU32(bPtr1 + subOff) : 0u;
            const int colOff = (blk << 7) + subOff;
            const uint2 a0v = __ldg(reinterpret_cast<const uint2 *>(aRow0 + colOff));
            uint2 a1v = make_uint2(0, 0);
            if constexpr (MAX_M > 8) a1v = __ldg(reinterpret_cast<const uint2 *>(aRow1 + colOff));
            const uint32_t b0Lo = Sm75W8A16Fp8PairToH2(w0W, 0), b0Hi = Sm75W8A16Fp8PairToH2(w0W, 1);
            const uint32_t b1Lo = Sm75W8A16Fp8PairToH2(w1W, 0), b1Hi = Sm75W8A16Fp8PairToH2(w1W, 1);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                : "r"(a0v.x), "r"(a1v.x), "r"(b0Lo),
                  "r"(a0v.y), "r"(a1v.y), "r"(b0Hi));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                : "r"(a0v.x), "r"(a1v.x), "r"(b1Lo),
                  "r"(a0v.y), "r"(a1v.y), "r"(b1Hi));
        }
        t00 = fmaf(d00, s00, t00); t01 = fmaf(d01, s01, t01);
        t10 = fmaf(d10, s10, t10); t11 = fmaf(d11, s11, t11);
        if constexpr (MAX_M > 8) {
            t02 = fmaf(d02, s00, t02); t03 = fmaf(d03, s01, t03);
            t12 = fmaf(d12, s10, t12); t13 = fmaf(d13, s11, t13);
        }
    }
    const int c0 = nBase + tid4 * 2, c1 = c0 + 1;
    const int c2 = nBase + 8 + tid4 * 2, c3 = c2 + 1;
    auto toOut = [](float v) -> OutT {
        if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(v);
        else return v;
    };
    auto readBias = [&](int c) -> float {
        if (!bias || c >= N) return 0.0f;
        if constexpr (std::is_same_v<OutT, half>) return __half2float(__ldg(bias + c));
        else return __ldg(bias + c);
    };
    const float b0 = readBias(c0), b1 = readBias(c1), b2 = readBias(c2), b3 = readBias(c3);
    if (gid < M) {
        if (c0 < N) C[size_t(gid) * N + c0] = toOut(t00 + b0);
        if (c1 < N) C[size_t(gid) * N + c1] = toOut(t01 + b1);
        if (c2 < N) C[size_t(gid) * N + c2] = toOut(t10 + b2);
        if (c3 < N) C[size_t(gid) * N + c3] = toOut(t11 + b3);
    }
    if constexpr (MAX_M > 8) {
        if ((gid + 8) < M) {
            if (c0 < N) C[size_t(gid + 8) * N + c0] = toOut(t02 + b0);
            if (c1 < N) C[size_t(gid + 8) * N + c1] = toOut(t03 + b1);
            if (c2 < N) C[size_t(gid + 8) * N + c2] = toOut(t12 + b2);
            if (c3 < N) C[size_t(gid + 8) * N + c3] = toOut(t13 + b3);
        }
    }
}

static uint32_t Sm75W8A16TcMask() {
    static const uint32_t mask = []() -> uint32_t {
        if (const char *m = std::getenv("FASTLLM_SM75_W8A16_TC_MASK")) {
            if (m[0]) return static_cast<uint32_t>(std::strtoul(m, nullptr, 0));
        }
        const char *e = std::getenv("FASTLLM_SM75_W8A16_TC");
        return (e && e[0] == '0') ? 0u : 0xBBu;
    }();
    return mask;
}
static bool Sm75W8A16TcEnabledFor(int n, int k) {
    const uint32_t mask = Sm75W8A16TcMask();
    if (n <= 8) {
        if (k >= 16384) return (n >= 5) && ((mask & 0x01u) != 0u);
        return (n >= 5) && (k >= 2048) && ((mask & 0x100u) != 0u);
    }
    return (mask & 0x02u) != 0u;
}
} // namespace
#endif

bool FastllmCudaMatMulFloatFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    // SM75 W8A16 TC fast path for n=2..16 (LM_Head fused FP32-in <=64 reg, zero Float2Half launch!)
    if (Sm75W8A16TcEnabledFor(n, k) && FastllmCudaRuntimeArch() == 75 &&
        n >= 2 && n <= 16 && (m & 127) == 0 && k >= 2048 && weight.cudaData != nullptr) {
        const float *cudaBiasPtr = nullptr;
        if (bias.dims.size() > 0) {
            FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);
            cudaBiasPtr = (const float *)weight.extraCudaData[0];
        }
        float *cudaInput = (float *)FastllmCudaPrepareInput(input);
        float *cudaOutput = (float *)FastllmCudaPrepareOutput(output);
        if (k >= 16384 && (reinterpret_cast<uintptr_t>(cudaInput) & 15u) == 0u) {
            const int grid = (k + 15) >> 4;
            if (n <= 8) {
                Sm75W8A16TcSmemBSplit2Fp32InKernel<8><<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
            } else {
                Sm75W8A16TcSmemBSplit2Fp32InKernel<16><<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
            }
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        const int dev = FastllmCudaGetDevice();
        const size_t inHalfBytes = size_t(n) * size_t(m) * sizeof(half);
        half *inHalf = reinterpret_cast<half *>(FastllmCudaGetDualFp16DecodeScratch(dev, inHalfBytes));
        bool ownIn = false;
        if (!inHalf && !FastllmCudaGraphIsCapturingFast()) {
            inHalf = static_cast<half *>(FastllmCudaMalloc(inHalfBytes));
            ownIn = (inHalf != nullptr);
        }
        if (inHalf) {
            const int len = n * m;
            const int tpb = std::min(256, len);
            FastllmCudaFloat2HalfKernel<<<(len - 1) / tpb + 1, tpb, 0, cudaStreamPerThread>>>(
                cudaInput, inHalf, len);
            if (k >= 16384 || n <= 8) {
                const int grid = (k + 15) >> 4;
                if (n <= 8) {
                    Sm75W8A16TcSmemBSplit2Kernel<8, float><<<grid, 128, 0, cudaStreamPerThread>>>(
                        inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
                } else {
                    Sm75W8A16TcSmemBSplit2Kernel<16, float><<<grid, 128, 0, cudaStreamPerThread>>>(
                        inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
                }
            } else {
                Sm75W8A16TcN16Kernel<16, float><<<(k + 63) >> 6, 128, 0, cudaStreamPerThread>>>(
                    inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
            }
            if (ownIn) FastllmCudaFree(inHalf);
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
    }
#endif
#if !defined(USE_ROCM)
    // Wave 4C-2b: Multi-16-row SM75 W8A16 TC for lm_head (k>=16384, n=17..64, C4/C8!).
    // Replaces 3..6x SIMT GEMV passes (315..630 MiB HBM) with 1 single TC pass (105 MiB)!
    static const bool enableLmHeadMulti = []() {
        const char *e = std::getenv("FASTLLM_SM75_LMHEAD_W8A16_MULTI");
        return !(e && e[0] == '0');
    }();
    static const int fp32MultiMinK = []() {
        const char *e = std::getenv("FASTLLM_SM75_FP8_MULTIROW_MIN_K");
        return (e && e[0]) ? std::max(1024, std::atoi(e)) : 16384;
    }();
    if (enableLmHeadMulti && FastllmCudaRuntimeArch() == 75 &&
        n >= 17 && n <= 64 && k >= fp32MultiMinK && (m & 127) == 0 && weight.cudaData != nullptr) {
        const int dev = FastllmCudaGetDevice();
        const size_t inHalfBytes = size_t(n) * size_t(m) * sizeof(half);
        half *inHalf = reinterpret_cast<half *>(FastllmCudaGetDualFp16DecodeScratch(dev, inHalfBytes));
        bool ownIn = false;
        if (!inHalf && !FastllmCudaGraphIsCapturingFast()) {
            inHalf = static_cast<half *>(FastllmCudaMalloc(inHalfBytes));
            ownIn = (inHalf != nullptr);
        }
        if (inHalf && (reinterpret_cast<uintptr_t>(inHalf) & 15u) == 0u) {
            const float *cudaBiasPtr = nullptr;
            if (bias.dims.size() > 0) {
                FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);
                cudaBiasPtr = (const float *)weight.extraCudaData[0];
            }
            float *cudaInput = (float *)FastllmCudaPrepareInput(input);
            float *cudaOutput = (float *)FastllmCudaPrepareOutput(output);
            if ((reinterpret_cast<uintptr_t>(cudaInput) & 15u) == 0u) {
                const int n4 = (n * m) >> 2;
                Sm75ClampFloat2HalfVec4Kernel<<<(n4 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    reinterpret_cast<const float4 *>(cudaInput),
                    reinterpret_cast<uint2 *>(inHalf), n4);
                const int grid = (k + 15) >> 4;
                if (n <= 32) {
                    Sm75W8A16TcSmemBSplit2MultiRowKernel<2, float><<<grid, 128, 0, cudaStreamPerThread>>>(
                        inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
                } else if (n <= 48) {
                    Sm75W8A16TcSmemBSplit2MultiRowKernel<3, float><<<grid, 128, 0, cudaStreamPerThread>>>(
                        inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
                } else {
                    Sm75W8A16TcSmemBSplit2MultiRowKernel<4, float><<<grid, 128, 0, cudaStreamPerThread>>>(
                        inHalf, (const uint8_t *)weight.cudaData, cudaBiasPtr, cudaOutput, n, k, m);
                }
                if (ownIn) FastllmCudaFree(inHalf);
                FastllmCudaFinishInput(input, cudaInput);
                FastllmCudaFinishOutput(output, cudaOutput);
                return cudaPeekAtLastError() == cudaSuccess;
            }
            if (ownIn) FastllmCudaFree(inHalf);
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
        }
    }
    // Dual-Format Persistent FP16 TC path for rows>=17 (prefill / larger batches, CUDA Graph safe!)
    if (FastllmCudaRuntimeArch() == 75 && n >= 9 && (m & 127) == 0 && weight.cudaData != nullptr) {
        const int dev = FastllmCudaGetDevice();
        if (const half *persistW = reinterpret_cast<const half *>(
                FastllmCudaLookupDualFp16Weight(dev, weight.cudaData, k, m))) {
            const size_t inHalfBytes = size_t(n) * size_t(m) * sizeof(half);
            half *inHalf = reinterpret_cast<half *>(FastllmCudaGetDualFp16DecodeScratch(dev, inHalfBytes));
            bool ownIn = false;
            if (!inHalf && !FastllmCudaGraphIsCapturingFast()) {
                inHalf = static_cast<half *>(FastllmCudaMalloc(inHalfBytes));
                ownIn = (inHalf != nullptr);
            }
            if (inHalf) {
                float *cudaInput = (float *)FastllmCudaPrepareInput(input);
                float *cudaOutput = (float *)FastllmCudaPrepareOutput(output);
                const int len = n * m;
                const int tpb = std::min(256, len);
                FastllmCudaFloat2HalfKernel<<<(len - 1) / tpb + 1, tpb, 0, cudaStreamPerThread>>>(
                    cudaInput, inHalf, len);
                const float f_alpha = 1.0f, f_beta = 0.0f;
                const cublasStatus_t st = cublasGemmEx(
                    getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    k, n, m, &f_alpha, persistW, CUDA_R_16F, m,
                    inHalf, CUDA_R_16F, m, &f_beta, cudaOutput, CUDA_R_32F, k,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (ownIn) FastllmCudaFree(inHalf);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    if (bias.dims.size() > 0) {
                        FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);
                        FastllmCudaBiasKernel<<<n, 256, 0, cudaStreamPerThread>>>(
                            cudaOutput, (float *)weight.extraCudaData[0], k);
                    }
                    FastllmCudaFinishInput(input, cudaInput);
                    FastllmCudaFinishOutput(output, cudaOutput);
                    return true;
                }
                FastllmCudaFinishInput(input, cudaInput);
                FastllmCudaFinishOutput(output, cudaOutput);
            }
        }
    }
    if (FastllmCudaRuntimeArch() == 75 && (m & 127) == 0 &&
        (n >= 1 && (n <= 8 || (FastllmCudaGraphIsCapturingFast() && n <= 64)))) {
        const float *cudaBiasPtr = nullptr;
        if (bias.dims.size() > 0) {
            FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);
            cudaBiasPtr = (const float *)weight.extraCudaData[0];
        }
        float *cudaInput = (float *)FastllmCudaPrepareInput(input);
        float *cudaOutput = (float *)FastllmCudaPrepareOutput(output);
        if ((reinterpret_cast<uintptr_t>(cudaInput) & 15u) == 0u) {
            const int perRow = m + (m >> 7) * (int)sizeof(float);
            const int grid8 = (k + 7) >> 3;
            for (int off = 0; off < n; off += 8) {
                const int chunk = std::min(8, n - off);
                const float *inP = cudaInput + (size_t)off * m;
                float *outP = cudaOutput + (size_t)off * k;
                switch (chunk) {
                    case 1: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<1><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 2: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<2><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 3: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<3><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 4: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<4><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 5: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<5><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 6: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<6><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 7: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<7><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                    case 8: FastllmSm75GemvFp32Fp8Block128WarpWideKernel<8><<<grid8, 128, 0, cudaStreamPerThread>>>(inP, (const uint8_t *)weight.cudaData, outP, cudaBiasPtr, m, k, perRow); break;
                }
            }
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
            return true;
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
    }
#endif
    FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float*)weight.extraCudaData[0];

    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    if (n >= 0) {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        half *cudaFp16Input, *cudaFp16Output;

        cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
        cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

        __half h_alpha = __float2half_rn(1.0f), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        const size_t fp8BlockBytes = 128 + sizeof(float);
        const int blocksPerRow = m / 128;

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaFp16Input, len);

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);

            FastllmCudaFP8E4M3Block128ToHalfScaled(
                (const uint8_t *)weight.cudaData + (size_t)kOff * blocksPerRow * fp8BlockBytes,
                cudaFp16Weight, kc, m);

            status = cublasGemmEx(fastllmCublasHandle,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  kc, n, m,
                                  &h_alpha, cudaFp16Weight, AType,
                                  m, cudaFp16Input, BType,
                                  m, &h_beta,
                                  cudaFp16Output + kOff, CType,
                                  k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
                exit(0);
            }
        }

        len = n * k;
        FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput,
                                                                                           len);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
        }

        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaMatMulFloatFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    auto fastllmCublasHandle = getFastllmCublasHandle();
    half *cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
    half *cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    __half h_alpha = __float2half_rn(exp2f(8.0f)), h_beta = __float2half_rn(0.0);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    const size_t perRow = (size_t)m + sizeof(float);

    int len = n * m;
    int threadPerBlock = std::min(256, len);
    FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaInput, cudaFp16Input, len);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaFP8E4M3PERCHANNEL2HalfKernel <<< kc, 256 >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * perRow, cudaFp16Weight, m);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp16Output + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (FloatMatMulFP8E4M3PerChannel).\n");
            throw("cublas error");
            exit(0);
        }
    }

    len = n * k;
    threadPerBlock = std::min(256, len);
    FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput, len);
    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmCudaFree(cudaFp16Input);
    FastllmCudaFree(cudaFp16Output);
    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

static void FastllmCudaFP8E4M3EnsureScalesOnDevice(fastllm::Data &weight) {
    // After FP8 Marlin converts cudaData in place, scales/bias remain in
    // extraCudaData. Do not use the weight layout as the cache-init signal.
    // A cached output-channel shard can reserve the auxiliary vector before
    // this owner runs a GEMV. Reserved slots do not imply initialized scales.
    if (weight.extraCudaData.size() < 2) weight.extraCudaData.resize(2, nullptr);
    if (weight.extraCudaData[0] == nullptr) {
        const size_t bytes = weight.scales.size() * sizeof(float);
        float *cudaScales = nullptr;
        auto status = cudaMalloc(&cudaScales, bytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        try {
            status = cudaMemcpy(cudaScales, weight.scales.data(), bytes, cudaMemcpyHostToDevice);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
            if (!weight.isFake && (weight.blockK == 1 || weight.blockK == 32) && weight.blockM == 32 && FastllmCudaRuntimeArch() == 103)
                FastllmCudaRegisterMxfp8Scales(weight, cudaScales);
#endif
        } catch (...) {
            cudaFree(cudaScales);
            throw;
        }
        weight.extraCudaData[0] = cudaScales;
    }
}

// The block scale table belongs to the weight. A graph may only reference a
// table initialized before capture.
float *FastllmCudaBlockFp8Scales(fastllm::Data &weight) {
    if (weight.extraCudaData.empty() || !weight.extraCudaData[0]) {
        if (FastllmCudaGraphIsCapturingFast()) return nullptr;
        FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    }
    return static_cast<float *>(weight.extraCudaData[0]);
}

bool FastllmCudaCanUnpackBlockFp8LinearWeight(const fastllm::Data &w) {
    if (w.dataType != fastllm::FP8_E4M3 || !w.cudaData || w.dataDevice != fastllm::CUDA ||
        w.multiDeviceData || w.isGGUFData || w.dims.size() != 2 || w.dims[0] <= 0 || w.dims[1] <= 0 ||
        w.strides.size() != 2 || w.strides[0] != size_t(w.dims[1]) || w.strides[1] != 1 ||
        w.blockM != 128 || (w.blockK != 128 && w.blockK != std::min(128, w.dims[0])) ||
        w.IsRepacked || FastllmCudaHasFp8MarlinLayout(w)) return false;
    const size_t blocks = size_t(1 + (w.dims[0] - 1) / w.blockK) * (1 + (w.dims[1] - 1) / 128);
    return blocks == w.scales.size() && w.Count(0) <= INT_MAX;
}

void FastllmCudaUnpackBlockFp8LinearWeight(fastllm::Data &weight, int firstRow, int rows, void *halfPanel) {
    FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    const int width = weight.dims[1], scaleCols = (width - 1) / weight.blockM + 1;
    FastllmCudaFP8E4M32HalfKernel<<<rows, 256, 0, cudaStreamPerThread>>>(
        static_cast<uint8_t *>(weight.cudaData) + size_t(firstRow) * width,
        static_cast<float *>(weight.extraCudaData[0]) + size_t(firstRow / weight.blockK) * scaleCols,
        static_cast<half *>(halfPanel), rows, width, weight.blockK, weight.blockM);
}

namespace fastllm {
static bool IsLocalDenseHeadData(const Data &d, int device) {
    if (!d.cudaData || d.dataDevice != DataDevice::CUDA || d.multiDeviceData ||
        (!d.dataDeviceIds.empty() && (d.dataDeviceIds.size() != 1 || d.dataDeviceIds[0] != device)) ||
        d.strides.size() != d.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(d.dims.size()) - 1; i >= 0; --i) {
        if (d.dims[i] <= 0 || d.strides[i] != stride) return false;
        stride *= d.dims[i];
    }
    return true;
}

static bool WritableHeadBuffer(const Data &d, DataType type, int dev) {
    return !d.isFake && !d.cudaDataBorrowed && !d.cpuData && !d.multiDeviceData &&
           !d.isPagedKVCache && d.expansionDims.empty() &&
           (!d.cudaData || (d.dataType == type && d.dataDevice == DataDevice::CUDA &&
            (d.dataDeviceIds.empty() || (d.dataDeviceIds.size() == 1 && d.dataDeviceIds[0] == dev)) &&
            uintptr_t(d.cudaData) % 16 == 0));
}

static bool IsFp8HeadWeight(const Data &w) {
    return w.dataType == FP8_E4M3 && !w.IsRepacked && w.dims.size() == 2 &&
           w.blockK == 1 && w.blockM >= w.dims[1];
}

bool FastllmCudaTryPackFp8DraftInput(const Data &input, const Data &head, Data &packet) {
    using namespace fastllm_native_prefill;
    const int dev = FastllmCudaGetDevice();
    if (&input == &packet || &head == &packet || !WritableHeadBuffer(packet, INT8, dev) ||
        !IsFp8HeadWeight(head) || input.dataType != BFLOAT16 || input.dims.empty() ||
        input.dims.back() <= 0 || input.dims.back() != head.dims[1] || !IsLocalDenseHeadData(input, dev) ||
        uintptr_t(input.cudaData) % 4 || input.Count(0) / input.dims.back() > 65535) return false;
    const int k = input.dims.back(), m = int(input.Count(0) / k);
    const size_t bytes = Fp8DraftPacketBytes(m, head.dims[0], k);
    if (!bytes || bytes > INT_MAX) return false;
    packet.dataDevice = DataDevice::CUDA;
    packet.dataDeviceIds = {dev};
    packet.dataType = INT8;
    packet.UpdateUnitSize();
    packet.Resize({int(bytes)});
    packet.Allocate(false);
    PackFp8DraftInput(static_cast<const __nv_bfloat16 *>(input.cudaData), packet.cudaData, m, k);
    return true;
}

static bool TryFp8Head(const Data &input, Data &weight, const Data &bias, Data &logits, bool draft,
                       const std::vector<int> *unpackedShape = nullptr) {
    using namespace fastllm_native_prefill;
    const auto &shape = unpackedShape ? *unpackedShape : input.dims;
    if (!IsFp8HeadWeight(weight) || !bias.dims.empty() || shape.empty() ||
        input.dataType != (unpackedShape ? INT8 : (draft ? BFLOAT16 : FLOAT16)) ||
        (!draft && logits.dataType != FLOAT32) || shape.back() != weight.dims[1] ||
        &input == &logits || &weight == &logits) return false;
    const int k = weight.dims[1], n = weight.dims[0];
    if (k <= 0) return false;
    int m = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        if (shape[i] <= 0 || m > 65535 / shape[i]) return false;
        m *= shape[i];
    }
    const size_t bytes = unpackedShape ? Fp8DraftPacketBytes(m, n, k) : Fp8VerifyScratchBytes(m, n, k, draft);
    if (!bytes || (unpackedShape && bytes != input.GetBytes())) return false;
    const int dev = FastllmCudaGetDevice();
    if (!IsLocalDenseHeadData(input, dev) || !IsLocalDenseHeadData(weight, dev) ||
        uintptr_t(input.cudaData) % (unpackedShape ? 16 : 4) || uintptr_t(weight.cudaData) % 16 ||
        !WritableHeadBuffer(logits, draft ? FLOAT16 : FLOAT32, dev)) return false;
    const bool captured = FastllmCudaGraphIsCapturingFast();
    if (captured && !FastllmCudaGraphMemoryPoolActive()) return false;
    if (weight.extraCudaData.empty() || !weight.extraCudaData[0]) {
        if (captured || weight.scales.size() != size_t(n)) return false;
        FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    }
    void *scratch = nullptr;
    if (!unpackedShape && FastllmCudaTryMalloc(&scratch, bytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    std::unique_ptr<void, decltype(&FastllmCudaFree)> arena(scratch, FastllmCudaFree);
    auto outputShape = shape;
    outputShape.back() = n;
    logits.dataDevice = DataDevice::CUDA;
    logits.dataDeviceIds = input.dataDeviceIds;
    logits.dataType = draft ? FLOAT16 : FLOAT32;
    logits.Resize(outputShape);
    logits.Allocate(false);
    if (unpackedShape)
        return Fp8DraftScoresFromPacket(input.cudaData, static_cast<const uint8_t *>(weight.cudaData),
                static_cast<const float *>(weight.extraCudaData[0]), static_cast<half *>(logits.cudaData), m, n, k);
    if (draft)
        return Fp8DraftScores(static_cast<const __nv_bfloat16 *>(input.cudaData),
                              static_cast<const uint8_t *>(weight.cudaData),
                              static_cast<const float *>(weight.extraCudaData[0]), static_cast<half *>(logits.cudaData),
                              m, n, k, scratch, bytes);
    return Fp8VerifyLogits(static_cast<const half *>(input.cudaData), static_cast<const uint8_t *>(weight.cudaData),
                           static_cast<const float *>(weight.extraCudaData[0]), static_cast<float *>(logits.cudaData),
                           m, n, k, scratch, bytes);
}
bool FastllmCudaTryFp8DraftScoresFromPacket(const Data &packet, const std::vector<int> &inputShape,
                                           Data &weight, const Data &bias, Data &scores) {
    return TryFp8Head(packet, weight, bias, scores, true, &inputShape);
}
bool FastllmCudaTryFp8VerifyLogits(const Data &input, Data &weight, const Data &bias, Data &logits) {
    return TryFp8Head(input, weight, bias, logits, false);
}
bool FastllmCudaTryFp8DraftScores(const Data &input, Data &weight, const Data &bias, Data &scores) {
    return TryFp8Head(input, weight, bias, scores, true);
}
} // namespace fastllm

void FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    if (weight.extraCudaData[1] == nullptr) {
        float *cudaBiasData;
        cudaError_t state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData[1] = cudaBiasData;
    }
}

static void FastllmCudaFP8E4M3EnsureHalfBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0) {
        half *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }
}

namespace {

// Eager small-batch serving can repack in place for TurboMind. Graph mode
// keeps the checkpoint layout so every batch shares stable weight addresses.
constexpr int kSm70Fp8NativeMaxRows = 4;
constexpr int kSm70Fp8RepackMaxRows = 31;
constexpr size_t kFp8StandardCudaDataCount = 2;

bool FastllmCudaFp8E4M3HasSm70Layout(const fastllm::Data &weight) {
    return weight.IsRepacked && !weight.extraCudaData.empty() &&
           weight.extraCudaData[0] != nullptr &&
           fastllm::awq_sm70::Fp8Supported();
}

std::mutex &FastllmCudaFp8Sm70PrepareMutex() {
    const int device = FastllmCudaGetDevice();
    static std::mutex registryMutex;
    static std::map<int, std::mutex> deviceMutexes;
    // Only host bookkeeping is protected across devices. Repacking may wait
    // for NCCL, so it must let the other TP ranks keep submitting their work.
    std::lock_guard<std::mutex> lock(registryMutex);
    return deviceMutexes[device];
}

bool FastllmCudaFp8E4M3PrepareSm70Layout(fastllm::Data &weight,
                                         int rows, int inputDim,
                                         int outputDim, bool warmup = false) {
    if (FastllmCudaFp8E4M3HasSm70Layout(weight)) {
        return true;
    }
    // Graph replays retain the original weight and scale pointers. An eager
    // call between replays must not overwrite or free their storage.
    if (weight.isFake || weight.cudaDataBorrowed || weight.IsRepacked || fastllm::GetFastllmEnv().cudaGraph ||
        (!warmup && FastllmCudaGetNcclForceSync()) ||
        rows <= kSm70Fp8NativeMaxRows ||
        rows > kSm70Fp8RepackMaxRows || weight.blockM != 128 ||
        weight.blockK != 128 || inputDim % 128 != 0 ||
        outputDim % 32 != 0 ||
        weight.extraCudaData.size() < kFp8StandardCudaDataCount) {
        return false;
    }

    // Generic startup probes include small-row prefills and do not establish
    // a serving pattern. Outside explicit speculative warmup, require repeated
    // eligible serving calls before irreversibly selecting the MMA layout.
    std::lock_guard<std::mutex> lock(FastllmCudaFp8Sm70PrepareMutex());
    if (FastllmCudaFp8E4M3HasSm70Layout(weight)) {
        return true;
    }
    if (weight.IsRepacked) {
        return false;
    }
    if (weight.extraCudaData.size() == kFp8StandardCudaDataCount) {
        weight.extraCudaData.push_back(nullptr);
        if (!warmup) {
            return false;
        }
    }
    if (weight.extraCudaData.size() != kFp8StandardCudaDataCount + 1 ||
        weight.extraCudaData.back() != nullptr) {
        return false;
    }

    half *packedScales = nullptr;
    if (!fastllm::awq_sm70::PrepareFp8InPlace(
            static_cast<uint8_t *>(weight.cudaData),
            static_cast<const float *>(weight.extraCudaData[0]),
            &packedScales, inputDim, outputDim,
            weight.blockM, weight.blockK, cudaStreamPerThread)) {
        return false;
    }
    cudaFree(weight.extraCudaData[0]);
    weight.extraCudaData[0] = packedScales;
    weight.IsRepacked = true;
    return true;
}

}  // namespace

bool FastllmCudaWarmupFp8E4M3Sm70(fastllm::Data &weight, int rows) {
    if (weight.dataType != fastllm::DataType::FP8_E4M3 ||
        weight.dims.size() != 2 || weight.cudaData == nullptr ||
        rows <= kSm70Fp8NativeMaxRows || rows > kSm70Fp8RepackMaxRows ||
        !fastllm::awq_sm70::Fp8Supported()) {
        return false;
    }
    return FastllmCudaFp8E4M3PrepareSm70Layout(
        weight, rows, weight.dims[1], weight.dims[0], true);
}

bool FastllmCudaMatMulFloatFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
    // Small FP32 GEMV keeps the input exponent range. The scalar-output kernel
    // also accumulates directly in FP32; the other MMA kernels cast activations to half.
    if ((n >= 16 || k == 1) &&
        fastllm::TryFastllmCudaSm120SmallFp8Linear(input, weight, bias, output, n, m, k)) {
        return true;
    }
#endif
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weight, bias, k);

    if (!FastllmCudaFp8E4M3HasSm70Layout(weight) && n >= 1 && n <= 64 &&
        fastllm::TryFastllmCudaBlockFp8FloatLinear(input, weight, bias, output)) {
        return true;
    }

    float *cudaScales = (float*)weight.extraCudaData[0];
    float *cudaBiasData = (float*)weight.extraCudaData[1];

    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    // A weight may have been repacked by an earlier FP16 call. Keep mixed
    // activation-type reuse correct by adapting FP32 through the FP16 MMA path.
    if (FastllmCudaFp8E4M3HasSm70Layout(weight)) {
        const int inputLen = n * m;
        const int outputLen = n * k;
        half *cudaFp16Input = (half *)FastllmCudaMalloc(
            (size_t)inputLen * sizeof(half));
        half *cudaFp16Output = (half *)FastllmCudaMalloc(
            (size_t)outputLen * sizeof(half));
        FastllmCudaFloat2HalfKernel<<<(inputLen + 255) / 256, 256, 0,
                                      cudaStreamPerThread>>>(
            cudaInput, cudaFp16Input, inputLen);
        const bool ok = fastllm::awq_sm70::GemmFp8(
            static_cast<const uint8_t *>(weight.cudaData),
            static_cast<const half *>(weight.extraCudaData[0]),
            cudaFp16Input, cudaFp16Output, n, m, k, weight.blockM,
            cudaStreamPerThread);
        if (!ok) {
            throw("fp8 sm70 fp32 adapter gemm error");
        }
        FastllmCudaHalf2FloatKernel<<<(outputLen + 255) / 256, 256, 0,
                                      cudaStreamPerThread>>>(
            cudaFp16Output, cudaOutput, outputLen);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel<<<n, 256, 0, cudaStreamPerThread>>>(
                cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (n >= 16 && !FastllmCudaGraphIsCapturingFast()) {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        half *cudaFp16Input, *cudaFp16Output;

        cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
        cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int blockK = weight.blockK;
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));
        // FP8 per-blockK scales 要求 chunk 起点对齐 blockK；最后一个 chunk 大小可不对齐
        if (blockK > 0) {
            maxRowsPerChunk = (maxRowsPerChunk / blockK) * blockK;
            if (maxRowsPerChunk < blockK) {
                // workspace 太小，回退到 bigBuffer 一次性放下
                FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
                cudaFp16Weight = (half *) FastllmCudaMalloc((size_t)k * m * sizeof(half));
                ownScratch = true;
                maxRowsPerChunk = k;
            }
        }
        int ms = (m - 1) / weight.blockM + 1;

        __half h_alpha = __float2half_rn(exp2f(8.0f)), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaFp16Input,
                                                                                          len);

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            FastllmCudaFP8E4M32HalfKernel <<< kc, 256 >>>(
                (uint8_t*)weight.cudaData + (size_t)kOff * m,
                cudaScales + (size_t)(kOff / blockK) * ms,
                cudaFp16Weight, kc, m, weight.blockK, weight.blockM);
            status = cublasGemmEx(fastllmCublasHandle,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  kc, n, m,
                                  &h_alpha, cudaFp16Weight, AType,
                                  m, cudaFp16Input, BType,
                                  m, &h_beta,
                                  cudaFp16Output + kOff, CType,
                                  k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
                exit(0);
            }
        }

        len = n * k;
        FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput,
                                                                                           len);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
        }

        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        LaunchFastllmGemmFp32FP8E4M3(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData, cudaScales, n, m, k, weight.blockM, weight.blockK);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// Keep graph preparation and capture on the same bounded weight-panel layout.
static size_t FastllmDequantPanelBytes(int rows, size_t bytesPerRow, int rowsPerScale = 1) {
    return std::min(size_t(rows) * bytesPerRow, std::max(size_t(32) << 20, bytesPerRow * rowsPerScale));
}

static cublasStatus_t FastllmGemmHalfWeightPanel(cublasHandle_t handle, const half *weights,
        const half *input, half *output, int columns, int rows, int inner, int outputStride,
        bool accumulateFloat, float weightScale) {
    const float zero = 0.0f;
    const half halfScale = __float2half(weightScale), halfZero = __float2half(0.0f);
    const void *alpha = accumulateFloat ? static_cast<const void *>(&weightScale) : &halfScale;
    const void *beta = accumulateFloat ? static_cast<const void *>(&zero) : &halfZero;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, rows, inner,
        alpha, weights, CUDA_R_16F, inner, input, CUDA_R_16F, inner,
        beta, output, CUDA_R_16F, outputStride, accumulateFloat ? CUDA_R_32F : CUDA_R_16F,
        CUBLAS_GEMM_DEFAULT);
}

bool FastllmCudaHalfMatMulFloatFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    FastllmCudaFP8E4M3EnsureHalfBiasOnDevice(weight, bias, k);

    int nativeDevice = -1;
    if (fastllm_native_prefill::LinearPrefillEnabled(8, n, k, m))
        cudaGetDevice(&nativeDevice);
    auto nativeDense = [&](const fastllm::Data &d) {
        if (d.dataDevice != fastllm::DataDevice::CUDA || !d.cudaData || d.multiDeviceData ||
            d.dims.empty() || d.strides.size() != d.dims.size() ||
            (!d.dataDeviceIds.empty() && (d.dataDeviceIds.size() != 1 || d.dataDeviceIds[0] != nativeDevice))) return false;
        uint64_t stride = 1;
        for (int i = (int)d.dims.size() - 1; i >= 0; --i) {
            if (d.dims[i] <= 0 || d.strides[i] != stride) return false;
            stride *= d.dims[i];
        }
        return true;
    };
    auto nativeDisjoint = [](const fastllm::Data &a, const fastllm::Data &b) {
        uintptr_t ap = (uintptr_t)a.cudaData, bp = (uintptr_t)b.cudaData;
        return ap >= bp + b.GetBytes() || bp >= ap + a.GetBytes();
    };
    if (n > 0 && m > 0 && k > 0 && nativeDevice >= 0 &&
        weight.dims == std::vector<int>({k, m}) &&
        input.Count(0) == (uint64_t)n * m && output.Count(0) == (uint64_t)n * k &&
        nativeDense(input) && nativeDense(weight) && nativeDense(output) &&
        nativeDisjoint(input, output) && nativeDisjoint(weight, output) &&
        !weight.IsRepacked && weight.blockM >= m && weight.blockK == 1 &&
        input.dataType == fastllm::DataType::FLOAT16 &&
        output.dataType == fastllm::DataType::FLOAT16 &&
        input.cudaData && weight.cudaData && output.cudaData &&
        fastllm_native_prefill::Fp8(static_cast<const half *>(input.cudaData),
            static_cast<const uint8_t *>(weight.cudaData),
            static_cast<const float *>(weight.extraCudaData[0]),
            bias.dims.empty() ? nullptr : static_cast<const half *>(weight.extraCudaHalfData[0]),
            static_cast<half *>(output.cudaData), n, k, m)) {
        return true;
    }

    // SM75+: weight-only FP8 Marlin (vLLM-style W8A16). SM<75 skips at runtime
    // and keeps GEMV. Conversion reuses cudaData for the Marlin layout.
    if (n > 0 &&
        FastllmCudaTryMarlinHalfMatMulFloatFP8E4M3(input, weight, bias, output, n, m, k)) {
        return true;
    }
    if (weight.cudaData == nullptr) {
        printf("Error: FP8 weight has no cudaData and Marlin path unavailable "
               "(n=%d, m=%d, k=%d).\n", n, m, k);
        return false;
    }

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (!weight.IsRepacked && n > 8 && n <= 16 && m > 0 && m % 128 == 0 &&
        k > 0 && k % 16 == 0 && weight.blockM == 128 && weight.blockK == 128 &&
        uintptr_t(cudaInput) % 32 == 0 && uintptr_t(weight.cudaData) % alignof(uint2) == 0 &&
        fastllm::GetFastllmEnv().cudaGraph && fastllm::awq_sm70::Supported()) {
        fastllm::fp8sm70::BlockScaledSmall<<<k / 16, 128, 0, cudaStreamPerThread>>>(cudaInput,
            static_cast<const uint8_t *>(weight.cudaData), static_cast<const float *>(weight.extraCudaData[0]),
            {cudaOutput, cudaBiasData, k}, n, m);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    if (FastllmCudaFp8E4M3PrepareSm70Layout(weight, n, m, k)) {
        const bool ok = fastllm::awq_sm70::GemmFp8(
            static_cast<const uint8_t *>(weight.cudaData),
            static_cast<const half *>(weight.extraCudaData[0]),
            cudaInput, cudaOutput, n, m, k, weight.blockM,
            cudaStreamPerThread);
        if (!ok) {
            printf("Error: FP8 SM70 GEMM failed after the CUDA weight was "
                   "repacked in place.\n");
            throw("fp8 sm70 gemm error");
        }
        if (cudaBiasData != nullptr) {
            FastllmCudaBiasKernel<<<n, 256, 0, cudaStreamPerThread>>>(
                cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    float *cudaScales = (float*)weight.extraCudaData[0];
    // A TP input shard may retain the full weight's per-row scale block.
    const bool rowPanelShape = weight.blockK == 1 && weight.blockM >= m &&
        m >= 1024 && m % 16 == 0 && k >= 128;
    const bool blockPanelShape = weight.blockK == 128 && weight.blockM == 128 &&
        n <= 128 && m > 0 && m % 128 == 0;
    const int panelArch = n > 8 && (rowPanelShape || blockPanelShape) &&
        uintptr_t(weight.cudaData) % alignof(uint32_t) == 0 ? FastllmCudaRuntimeArch() : 0;
    // Two eight-row GEMV tiles amortize unpacking on SM8x.
    const bool rowGemm = rowPanelShape && ((panelArch == 70 && weight.blockM == m) ||
        (panelArch >= 80 && panelArch < 90 && n >= 16 && n < 32));
    const bool voltaBlockGemm = blockPanelShape && panelArch == 70;
    const bool scaledHalfPanel = rowGemm || voltaBlockGemm;
    if (n >= 32 || scaledHalfPanel) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t wsBytes = 0;
        bool ownScratch = false;
        const size_t bytesPerRow = (size_t)m * sizeof(half);
        const int blockK = std::max(weight.blockK, 1);
        // Use the same bounded staging tile in warmup and graph capture.
        // Capturing a vocabulary head must not reserve a second full matrix.
        const size_t requestBytes = FastllmDequantPanelBytes(k, bytesPerRow, blockK);
        half *cudaFp16Weight = (half *)FastllmBorrowDequantScratch(requestBytes, &wsBytes, &ownScratch);
        if (!cudaFp16Weight || wsBytes < requestBytes) {
            FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
            // A failed managed capture is discarded by all ranks together.
            // Throwing on just one rank strands peers in the next collective.
            if (FastllmCudaGraphMemoryPoolActive() && FastllmCudaGraphIsCapturingFast()) {
                FastllmCudaSetThreadError();
                return false;
            }
            throw std::runtime_error("FP8 dequantization workspace unavailable");
        }
        const int rows = std::min<size_t>(k, requestBytes / bytesPerRow);
        // Keep each output slice aligned for Tensor Core GEMM. The last
        // slice can be shorter without shifting any subsequent destination.
        const int rowAlignment = (128 % blockK == 0 && rows >= 128) ? 128 : blockK;
        const int maxRowsPerChunk = rows == k ? k : rows / rowAlignment * rowAlignment;
        int ms = (m - 1) / weight.blockM + 1;

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            auto *codes = static_cast<uint8_t *>(weight.cudaData) + size_t(kOff) * m;
            if (voltaBlockGemm) {
                FastllmUnpackScaledFp8Half<true><<<kc, 256>>>(
                    reinterpret_cast<const uint32_t *>(codes), cudaScales + size_t(kOff / 128) * ms,
                    reinterpret_cast<FastllmHalf4 *>(cudaFp16Weight), m / 4);
            } else if (rowGemm) {
                FastllmUnpackScaledFp8Half<false><<<kc, 256>>>(
                    reinterpret_cast<const uint32_t *>(codes), cudaScales + kOff,
                    reinterpret_cast<FastllmHalf4 *>(cudaFp16Weight), m / 4);
            } else {
                FastllmCudaFP8E4M32HalfKernel<<<kc, 256>>>(codes,
                    cudaScales + size_t(kOff / blockK) * ms, cudaFp16Weight,
                    kc, m, weight.blockK, weight.blockM);
            }

            const auto status = FastllmGemmHalfWeightPanel(fastllmCublasHandle, cudaFp16Weight,
                cudaInput, cudaOutput + kOff, kc, n, m, k, scaledHalfPanel, scaledHalfPanel ? 1.f : 256.f);
            if (status != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "Error: cublas %s failed: status=%d, n=%d, m=%d, k=%d.\n", __func__, int(status), n, m, k);
                FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
                throw("cublas error");
            }
        }
        if (cudaBiasData != nullptr) {
            FastllmCudaBiasKernel<<<n, 256>>>(cudaOutput, cudaBiasData, k);
        }

        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        LaunchFastllmGemmFp16FP8E4M3(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData, cudaScales, n, m, k, weight.blockM, weight.blockK);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ==================== BFloat16 x FP8_E4M3 ====================
// Restore the E4M3 exponent before multiplying the activation/block scale.
// Deferring the 2^120 correction until the output loses low bits through
// FP32 underflow (and through BF16 underflow in the cuBLAS weight staging).

__global__ void FastllmCudaFP8E4M32BF16Kernel(uint8_t* a, float *scales, __nv_bfloat16 *b, int k, int m, int blockK, int blockM) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;

    int ms = (m - 1) / blockM + 1;
    scales += (st / blockK) * ms;

    for (int i = tid * 4; i < m; i += blockDim.x * 4) {
        float curScale = scales[i / blockM];
        uint32_t ori = *(uint32_t*)(a + st * m + i);
        uint16_t b0_bits = (((ori >> 0) & 0x80) << 8) | (((ori >> 0) & 0x7F) << 4);
        uint16_t b1_bits = (((ori >> 8) & 0x80) << 8) | (((ori >> 8) & 0x7F) << 4);
        uint16_t b2_bits = (((ori >> 16) & 0x80) << 8) | (((ori >> 16) & 0x7F) << 4);
        uint16_t b3_bits = (((ori >> 24) & 0x80) << 8) | (((ori >> 24) & 0x7F) << 4);

        b[st * m + i + 0] = __float2bfloat16_rn((__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b0_bits)) * 0x1p120f) * curScale);
        b[st * m + i + 1] = __float2bfloat16_rn((__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b1_bits)) * 0x1p120f) * curScale);
        b[st * m + i + 2] = __float2bfloat16_rn((__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b2_bits)) * 0x1p120f) * curScale);
        b[st * m + i + 3] = __float2bfloat16_rn((__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b3_bits)) * 0x1p120f) * curScale);
    }
}

// Decode the same E4M3 grid without creating tiny intermediate BF16 values.
// Normal values can be constructed directly; subnormals retain their exact
// power-of-two grid. This helper does not require native FP8 instructions.
__device__ __forceinline__ float FastllmFp8GridToFloat(uint32_t code) {
    const uint32_t magnitude = code & 127u, sign = (code & 128u) << 24;
    if (magnitude >= 8)
        return __uint_as_float(sign | (0x3c000000u + (magnitude << 20)));
    return __uint_as_float(__float_as_uint(float(magnitude) * 0x1p-9f) | sign);
}

__device__ __forceinline__ uint2 FastllmFp8ScaledBFloat16x4(uint32_t packed, float scale) {
    const __nv_bfloat16 v0 = __float2bfloat16_rn(FastllmFp8GridToFloat(packed & 255u) * scale);
    const __nv_bfloat16 v1 = __float2bfloat16_rn(FastllmFp8GridToFloat((packed >> 8) & 255u) * scale);
    const __nv_bfloat16 v2 = __float2bfloat16_rn(FastllmFp8GridToFloat((packed >> 16) & 255u) * scale);
    const __nv_bfloat16 v3 = __float2bfloat16_rn(FastllmFp8GridToFloat(packed >> 24) * scale);
    uint2 values;
    values.x = __bfloat16_as_ushort(v0) | (uint32_t(__bfloat16_as_ushort(v1)) << 16);
    values.y = __bfloat16_as_ushort(v2) | (uint32_t(__bfloat16_as_ushort(v3)) << 16);
    return values;
}

// Vectorized BF16 staging for 32x32 blocks or one scale per output row.
template <bool ROW_SCALE>
__global__ void FastllmCudaFP8E4M3UnpackBF16Kernel(
        const uint8_t *__restrict__ input, const float *__restrict__ scales,
        __nv_bfloat16 *__restrict__ output, int columns) {
    const int row = blockIdx.x;
    const float *rowScales = ROW_SCALE ? scales + row : scales + (size_t)(row / 32) * (columns / 32);
    for (int i = threadIdx.x * 4; i < columns; i += blockDim.x * 4) {
        const uint32_t packed = *reinterpret_cast<const uint32_t *>(
            input + (size_t)row * columns + i);
        const float scale = rowScales[ROW_SCALE ? 0 : i / 32];
        const uint2 values = FastllmFp8ScaledBFloat16x4(packed, scale);
        *reinterpret_cast<uint2 *>(output + (size_t)row * columns + i) = values;
    }
}

template <int THREAD_PER_BLOCK, int PART, bool USE_WARP_REDUCE = false,
          bool POWER_OF_TWO_BLOCKS = false>
__global__ void FastllmGemvBF16FP8E4M3Kernel1MultiRow(__nv_bfloat16 *A, uint8_t *B, __nv_bfloat16 *C,
                                                    __nv_bfloat16 *bias, float *scales,
                                                    int m, int k, int blockM, int blockK) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    const size_t firstRow = size_t(blockIdx.y) * PART;
    A += firstRow * m;
    C += firstRow * k;

    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
    const int shiftM = POWER_OF_TWO_BLOCKS ? __ffs(blockM) - 1 : 0;
    const int shiftK = POWER_OF_TWO_BLOCKS ? __ffs(blockK) - 1 : 0;
    int ms = POWER_OF_TWO_BLOCKS ? ((m - 1) >> shiftM) + 1
                               : (m - 1) / blockM + 1;
    scales += (POWER_OF_TWO_BLOCKS ? st >> shiftK : st / blockK) * ms;

    const uint8_t *baseB = (uint8_t*)B + st * m;
    // Preserve a safe BF16 fallback for uneven TP widths as well.
    if (m % 4 || blockM % 4 || reinterpret_cast<uintptr_t>(baseB) % 4 ||
        reinterpret_cast<uintptr_t>(A) % alignof(uint2)) {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
            const unsigned int code = baseB[i];
            const uint16_t bits = ((code & 0x80u) << 8) | ((code & 0x7fu) << 4);
            const float value = (__bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&bits)) * 0x1p120f);
#pragma unroll
            for (int x = 0; x < PART; ++x)
                sdata[x][tid] += float(A[size_t(x) * m + i]) * value * scales[POWER_OF_TWO_BLOCKS ? i >> shiftM : i / blockM];
        }
    } else {
        union_bf16_4_fp8 regA;
        for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
            float curScale = scales[POWER_OF_TWO_BLOCKS ? i >> shiftM : i / blockM];
            uint32_t bb = ((uint32_t*)(baseB + i))[0];
            uint16_t b0_bits = (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 4);
            uint16_t b1_bits = (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 4);
            uint16_t b2_bits = (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 4);
            uint16_t b3_bits = (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 4);
            float bf0 = (__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b0_bits)) * 0x1p120f);
            float bf1 = (__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b1_bits)) * 0x1p120f);
            float bf2 = (__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b2_bits)) * 0x1p120f);
            float bf3 = (__bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b3_bits)) * 0x1p120f);

#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint2 *>(A + x * m + i);
                sdata[x][tid] += (__bfloat162float(regA.out[0]) * bf0 +
                                  __bfloat162float(regA.out[1]) * bf1 +
                                  __bfloat162float(regA.out[2]) * bf2 +
                                  __bfloat162float(regA.out[3]) * bf3) * curScale;
            }
        }
    }
    __syncthreads();

    if constexpr (USE_WARP_REDUCE && THREAD_PER_BLOCK == 64) {
        float sums[PART];
        float diff[PART];
#pragma unroll
        for (int x = 0; x < PART; x++) {
            sums[x] = sdata[x][tid];
            diff[x] = 0.0f;
        }

        // Keep the same binary reduction tree and compensation order as the
        // shared-memory implementation.  Only the intra-warp communication is
        // replaced with shuffles after the two warps have been combined.
        if (tid < 32) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + 32] - diff[x];
                float sumTmp = sums[x] + other;
                diff[x] = (sumTmp - sums[x]) - other;
                sums[x] = sumTmp;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    float source = __shfl_down_sync(
                        0xffffffffu, sums[x], offset);
                    if (tid < (unsigned int)offset) {
                        float other = source - diff[x];
                        float sumTmp = sums[x] + other;
                        diff[x] = (sumTmp - sums[x]) - other;
                        sums[x] = sumTmp;
                    }
                }
            }
        }

        if (tid == 0) {
            if (bias == nullptr) {
#pragma unroll
                for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sums[x]);
            } else {
#pragma unroll
                for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sums[x] + __bfloat162float(bias[st]));
            }
        }
    } else {
        float diff[PART];
#pragma unroll
        for (int x = 0; x < PART; x++) diff[x] = 0.0f;
        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    float other = sdata[x][tid + s] - diff[x];
                    float sumTmp = sdata[x][tid] + other;
                    diff[x] = (sumTmp - sdata[x][tid]) - other;
                    sdata[x][tid] = sumTmp;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (bias == nullptr) {
#pragma unroll
                for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sdata[x][0]);
            } else {
#pragma unroll
                for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sdata[x][0] + __bfloat162float(bias[st]));
            }
        }
    }
}

// Each physical warp emulates both warps of the established 64-thread
// kernel for one output channel.  Keeping two independent partial sums and
// the same compensated reduction tree makes this path bitwise identical,
// while grouping several output channels into one CUDA block removes half
// of the resident warps and all shared-memory barriers.
template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvBF16FP8E4M3KernelWarpRows(
        const __nv_bfloat16 * __restrict__ A,
        const uint8_t * __restrict__ B,
        __nv_bfloat16 * __restrict__ C,
        const __nv_bfloat16 * __restrict__ bias,
        const float * __restrict__ scales,
        int m, int k, int blockM, int blockK) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) {
        return;
    }

    const int ms = (m - 1) / blockM + 1;
    const float *rowScales = scales + (st / blockK) * ms;
    const uint8_t *baseB = B + (size_t)st * m;
    float partial[2][PART];
#pragma unroll
    for (int virtualWarp = 0; virtualWarp < 2; virtualWarp++) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            partial[virtualWarp][x] = 0.0f;
        }
        const int virtualTid = laneId + virtualWarp * 32;
        union_bf16_4_fp8 regA;
        for (int i = virtualTid * 4; i < m; i += 64 * 4) {
            const float curScale = rowScales[i / blockM];
            const uint32_t bb = *(const uint32_t*)(baseB + i);
            const uint16_t b0Bits =
                (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 4);
            const uint16_t b1Bits =
                (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 4);
            const uint16_t b2Bits =
                (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 4);
            const uint16_t b3Bits =
                (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 4);
            const float bf0 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b0Bits)) * 0x1p120f);
            const float bf1 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b1Bits)) * 0x1p120f);
            const float bf2 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b2Bits)) * 0x1p120f);
            const float bf3 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b3Bits)) * 0x1p120f);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint2*>(
                    A + (size_t)x * m + i);
                partial[virtualWarp][x] +=
                    (__bfloat162float(regA.out[0]) * bf0 +
                     __bfloat162float(regA.out[1]) * bf1 +
                     __bfloat162float(regA.out[2]) * bf2 +
                     __bfloat162float(regA.out[3]) * bf3) * curScale;
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float sum = partial[0][x];
        float diff = 0.0f;
        float other = partial[1][x] - diff;
        float sumTmp = sum + other;
        diff = (sumTmp - sum) - other;
        sum = sumTmp;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float source = __shfl_down_sync(
                0xffffffffu, sum, offset);
            if (laneId < offset) {
                other = source - diff;
                sumTmp = sum + other;
                diff = (sumTmp - sum) - other;
                sum = sumTmp;
            }
        }
        if (laneId == 0) {
            float result = sum;
            if (bias != nullptr) {
                result += __bfloat162float(bias[st]);
            }
            C[st + (size_t)k * x] = __float2bfloat16_rn(result);
        }
    }
}

__device__ __forceinline__ float GemvCompensatedReduce64(float sum, float other, int lane) {
    float tmp = sum + other;
    float diff = (tmp - sum) - other;
    sum = tmp;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float source = __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane < offset) {
            other = source - diff;
            tmp = sum + other;
            diff = (tmp - sum) - other;
            sum = tmp;
        }
    }
    return sum;
}

#ifndef USE_ROCM
// Decode two weights using the same sign/exponent placement and power-of-two
// scaling as RegisterRows, including its handling of reserved byte patterns.
__device__ __forceinline__ float2 GemvBlock32DecodePair(uint16_t codes) {
    const unsigned lanes = __byte_perm(unsigned(codes), 0, 0x4140);
    const unsigned bits = ((lanes & 0x007f007fu) << 4) | ((lanes & 0x00800080u) << 8);
    const auto decoded = __hmul2(reinterpret_cast<const __nv_bfloat162 &>(bits), __float2bfloat162_rn(0x1p120f));
    return __bfloat1622float2(decoded);
}

// Four warps per channel read eight consecutive weights per lane. Stage each
// four-element dot before replaying the original 64 partials in the same order.
__global__ void FastllmGemvBf16Block32SplitLoad(const __nv_bfloat16 *__restrict__ input,
        const uint8_t *__restrict__ weight, const float *__restrict__ scales,
        const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ output) {
    constexpr int inner = 4096, threadsPerRow = 128;
    const int row = threadIdx.x / threadsPerRow, tid = threadIdx.x % threadsPerRow;
    const int channel = blockIdx.x * 2 + row;
    __shared__ float dots[2][inner / 4], rowScales[2][inner / 32];
    rowScales[row][tid] = scales[size_t(channel) * (inner / 32) + tid];
#pragma unroll
    for (int col = tid * 8; col < inner; col += threadsPerRow * 8) {
        const uint2 w = *reinterpret_cast<const uint2 *>(weight + size_t(channel) * inner + col);
        const uint4 x = *reinterpret_cast<const uint4 *>(input + col);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned codes = half ? w.y : w.x;
            const float2 lo = GemvBlock32DecodePair(uint16_t(codes));
            const float2 hi = GemvBlock32DecodePair(uint16_t(codes >> 16));
            const float2 a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 &>(half ? x.z : x.x));
            const float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 &>(half ? x.w : x.y));
            dots[row][col / 4 + half] = a.x * lo.x + a.y * lo.y + b.x * hi.x + b.y * hi.y;
        }
    }
    __syncthreads();
    float sum = 0;
    if (tid < 64) {
#pragma unroll
        for (int i = tid; i < inner / 4; i += 64)
            sum = fmaf(dots[row][i], rowScales[row][i / 8], sum);
        if (tid >= 32) dots[row][tid] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        float result = GemvCompensatedReduce64(sum, dots[row][tid + 32], tid);
        if (tid == 0) {
            if (bias) result += __bfloat162float(bias[channel]);
            output[channel] = __float2bfloat16_rn(result);
        }
    }
}
#endif

// Group output channels without serializing their two 32-thread partials.
// The input traversal, FMA order and compensated 64-thread reduction match
// Kernel1MultiRow. Callers guarantee four-element input/weight alignment.
template <int ROWS, int PART, bool POWER_OF_TWO_BLOCKS, typename Scale = float, int Unroll = (PART == 1 ? 4 : 1), bool Packed = false>
__device__ __forceinline__ void FastllmGemvBF16FP8E4M3RegisterRowsBody(
        const __nv_bfloat16 *__restrict__ A, const uint8_t *__restrict__ B,
        __nv_bfloat16 *__restrict__ C, const __nv_bfloat16 *__restrict__ bias,
        const Scale *__restrict__ scales, int m, int k, int blockM, int blockK,
        int outputBlock) {
    const int tid = threadIdx.x % 64;
    const int lane = tid % 32;
    const int row = threadIdx.x / 64;
    const int outputRow = outputBlock * ROWS + row;
    // Inactive tail rows still participate in the block-wide barrier.
    const int st = min(outputRow, k - 1);
    const int shiftM = POWER_OF_TWO_BLOCKS ? __ffs(blockM) - 1 : 0;
    const int shiftK = POWER_OF_TWO_BLOCKS ? __ffs(blockK) - 1 : 0;
    const int ms = POWER_OF_TWO_BLOCKS ? ((m - 1) >> shiftM) + 1
                                     : (m - 1) / blockM + 1;
    const size_t scaleRow = size_t(POWER_OF_TWO_BLOCKS ? st >> shiftK : st / blockK) * ms;
    const uint8_t *baseB = B + (size_t)st * m;
    float partial[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) partial[x] = 0.0f;
    union_bf16_4_fp8 regA;
    // Hopper and SM120 batch-one projections benefit from overlapping address/decode
    // work across consecutive iterations. Preserve every lane's FMA order
    // and the compensated reduction; other architectures keep the old loop.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1200)
#pragma unroll Unroll
#endif
    for (int i = tid * 4; i < m; i += 256) {
        float curScale;
        if constexpr (std::is_same_v<Scale, uint8_t>) {
            // Native SM120 MXFP8 scales are tiled in 128 channels by four K32 groups.
            const size_t tile = size_t(st / 128) * (m / 128) + i / 128;
            const unsigned exponent = scales[tile * 512 + (st % 32) * 16 + (st % 128) / 32 * 4 + i / 32 % 4];
            curScale = __uint_as_float(exponent ? exponent << 23 : 0x00400000u);
        } else {
            curScale = scales[scaleRow + (POWER_OF_TWO_BLOCKS ? i >> shiftM : i / blockM)];
        }
        const uint32_t bb = *(const uint32_t*)(baseB + i);
        float bf0, bf1, bf2, bf3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && !defined(USE_ROCM)
        if constexpr (Packed) {
            // E4M3 shifted into a half represents w/256. Both lanes scale
            // exactly, including subnormals and the legacy signed 480 codes.
            auto decode = [](uint32_t bytes) {
                uint32_t bits = ((bytes & 0x007f007fu) << 7) | ((bytes & 0x00800080u) << 8);
                __half2 pair = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
                return __half22float2(__hmul2(pair, __float2half2_rn(256.f)));
            };
            const float2 lo = decode(__byte_perm(bb, 0, 0x4140));
            const float2 hi = decode(__byte_perm(bb, 0, 0x4342));
            bf0 = lo.x; bf1 = lo.y; bf2 = hi.x; bf3 = hi.y;
        } else
#endif
        {
            const uint16_t b0Bits =
                (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 4);
            const uint16_t b1Bits =
                (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 4);
            const uint16_t b2Bits =
                (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 4);
            const uint16_t b3Bits =
                (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 4);
            bf0 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b0Bits)) * 0x1p120f);
            bf1 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b1Bits)) * 0x1p120f);
            bf2 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b2Bits)) * 0x1p120f);
            bf3 = (__bfloat162float(
                *reinterpret_cast<const __nv_bfloat16*>(&b3Bits)) * 0x1p120f);
        }
#pragma unroll
        for (int x = 0; x < PART; x++) {
            regA.in = *reinterpret_cast<const uint2*>(
                A + (size_t)x * m + i);
            partial[x] +=
                (__bfloat162float(regA.out[0]) * bf0 +
                 __bfloat162float(regA.out[1]) * bf1 +
                 __bfloat162float(regA.out[2]) * bf2 +
                 __bfloat162float(regA.out[3]) * bf3) * curScale;
        }
    }
    // Keep accumulation in registers. Only the upper half of the original
    // 64-thread reduction crosses warps; the compensated tree is unchanged.
    __shared__ float high[ROWS][PART][32];
    if (tid >= 32) {
#pragma unroll
        for (int x = 0; x < PART; x++) high[row][x][lane] = partial[x];
    }
    __syncthreads();
    if (tid >= 32) return;
#pragma unroll
    for (int x = 0; x < PART; x++) {
        float sum = GemvCompensatedReduce64(partial[x], high[row][x][lane], lane);
        if (lane == 0 && outputRow < k) {
            float result = sum;
            if (bias != nullptr) result += __bfloat162float(bias[st]);
            C[st + (size_t)k * x] = __float2bfloat16_rn(result);
        }
    }
}

template <int ROWS, int PART, bool POWER_OF_TWO_BLOCKS, typename Scale = float, int Unroll = (PART == 1 ? 4 : 1), bool Packed = false>
__global__ void FastllmGemvBF16FP8E4M3KernelRegisterRows(
        const __nv_bfloat16 *__restrict__ A, const uint8_t *__restrict__ B,
        __nv_bfloat16 *__restrict__ C, const __nv_bfloat16 *__restrict__ bias,
        const Scale *__restrict__ scales, int m, int k, int blockM, int blockK) {
    FastllmGemvBF16FP8E4M3RegisterRowsBody<ROWS, PART, POWER_OF_TWO_BLOCKS, Scale, Unroll, Packed>(
        A, B, C, bias, scales, m, k, blockM, blockK, blockIdx.x);
}

// Different CTAs execute independent outputs; there is no cross-projection sum.
__global__ void FastllmGemvBF16FP8PairKernel(const __nv_bfloat16 *input,
        const uint8_t *w0, const uint8_t *w1, const float *s0, const float *s1,
        __nv_bfloat16 *out0, __nv_bfloat16 *out1, int inner, int n0, int n1,
        int bm0, int bk0, int bm1, int bk1) {
    const int blocks0 = (n0 + 1) / 2;
    const bool first = blockIdx.x < blocks0;
    FastllmGemvBF16FP8E4M3RegisterRowsBody<2, 1, true>(input, first ? w0 : w1,
        first ? out0 : out1, nullptr, first ? s0 : s1, inner, first ? n0 : n1,
        first ? bm0 : bm1, first ? bk0 : bk1, first ? blockIdx.x : blockIdx.x - blocks0);
}

static bool CanVectorizeBf16Fp8Rows(const __nv_bfloat16 *input, const uint8_t *weight, int m, int blockM) {
    return m % 4 == 0 && blockM % 4 == 0 &&
        reinterpret_cast<uintptr_t>(input) % alignof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(weight) % alignof(uint32_t) == 0;
}

template <int PART>
static void LaunchFastllmGemmBF16FP8E4M3SmallBatch(
        __nv_bfloat16 *input, uint8_t *weight, __nv_bfloat16 *output,
        __nv_bfloat16 *bias, float *scales, int m, int k,
        int blockM, int blockK) {
    // Power-of-two quantization blocks need only shifts for scale indexing.
    // Other layouts and unaligned TP slices retain the established fallback.
    const bool alignedPowerOfTwoBlocks = m > 0 && k > 0 &&
        blockM > 0 && (blockM & (blockM - 1)) == 0 &&
        blockK > 0 && (blockK & (blockK - 1)) == 0 &&
        CanVectorizeBf16Fp8Rows(input, weight, m, blockM);
    if (alignedPowerOfTwoBlocks) {
        if constexpr (PART == 4) {
            // Overlap consecutive loads on the SM120 block-128 projections
            // without changing any dot product or compensated reduction.
            if (fastllm::ernie55::ScopedDispatch::Active() && FastllmCudaRuntimeArch() == 120) {
                if (blockM == 128 && blockK == 128 &&
                    (m == 2048 || m == 4096) && (k == 2048 || k == 4096)) {
                    FastllmGemvBF16FP8E4M3KernelRegisterRows<2, PART, true, float, 4, true>
                        <<<k / 2, 128>>>(input, weight, output, bias, scales, m, k, blockM, blockK);
                } else {
                    FastllmGemvBF16FP8E4M3KernelRegisterRows<2, PART, true, float, 1, true>
                        <<<(k + 1) / 2, 128>>>(input, weight, output, bias, scales, m, k, blockM, blockK);
                }
                return;
            }
        }
        if constexpr (PART == 2 || PART == 3) {
            // Short batches benefit from parallel input traversal with the
            // existing per-channel block layout.
            FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, PART, PART == 3, true>
                <<<k, 64>>>(input, weight, output, bias, scales,
                            m, k, blockM, blockK);
            return;
        }
        if constexpr (PART == 5) {
            // Five-row eager/draft calls are sensitive to weight-cache misses.
            // Retain the original block layout and accumulation; simplify
            // scale indexing only on wide output projections.
            if (m <= k / 2) {
                FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, PART, true, true>
                    <<<k, 64>>>(input, weight, output, bias, scales,
                                m, k, blockM, blockK);
                return;
            }
        }
        // Six-row wide expansions already have a competitive warp-row path.
        if (PART != 5 && !(PART == 6 && k >= 2048 && m <= k / 2)) {
            constexpr int rowsPerBlock = 2;
            // At seven rows, integer-division code schedules better than the
            // shift variant on the measured register-accumulation path.
            FastllmGemvBF16FP8E4M3KernelRegisterRows<rowsPerBlock, PART, PART != 7>
                <<<(k + rowsPerBlock - 1) / rowsPerBlock, rowsPerBlock * 64>>>(
                    input, weight, output, bias, scales, m, k, blockM, blockK);
            return;
        }
    }
    if constexpr (PART == 6) {
        // Halving the resident warps wins when there is ample output-level
        // parallelism and each warp's two virtual halves stay short.  Keep
        // the 64-thread kernel for narrow or reduction-heavy projections.
        if (k >= 2048 && m <= k / 2 && CanVectorizeBf16Fp8Rows(input, weight, m, blockM)) {
            constexpr int warpsPerBlock = 8;
            const int grid =
                (k + warpsPerBlock - 1) / warpsPerBlock;
            FastllmGemvBF16FP8E4M3KernelWarpRows<warpsPerBlock, PART>
                <<<grid, warpsPerBlock * 32>>>(
                    input, weight, output, bias, scales,
                    m, k, blockM, blockK);
            return;
        }
    }
    if constexpr (PART >= 3 && PART <= 6) {
        // At six rows, narrow-output GEMVs are launch/memory dominated and
        // the shuffle variant can regress on some GPUs.  Keep the established
        // path below 2048 outputs; all smaller PART variants remain enabled.
        if (PART < 6 || k >= 2048) {
            FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, PART, true>
                <<<k, 64>>>(input, weight, output, bias, scales,
                            m, k, blockM, blockK);
            return;
        }
    }
    FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, PART, false>
        <<<k, 64>>>(input, weight, output, bias, scales,
                    m, k, blockM, blockK);
}

// Block-scaled FP8 reuses each decoded weight fragment across an MMA token
// tile. Keep SIMT for underfilled tiles and shapes with little output parallelism.
static bool TryFastllmBlockFP8Batch(__nv_bfloat16 *input, uint8_t *weight,
        __nv_bfloat16 *output, __nv_bfloat16 *bias, float *scales,
        int rows, int inner, int columns, int blockM, int blockK) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (rows <= 4 || rows >= 32 || inner <= 0 || inner % 64 || columns <= 0 ||
        blockM < 16 || blockM % 16 || blockK <= 0 ||
        reinterpret_cast<uintptr_t>(weight) % 16 ||
        reinterpret_cast<uintptr_t>(input) % 4) return false;
    struct Capability { int multiprocessors; bool supported; bool smallTile; };
    static thread_local std::map<int, Capability> capabilities;
    const int device = FastllmCudaGetDevice();
    auto found = capabilities.find(device);
    if (found == capabilities.end()) {
        if (FastllmCudaGraphIsCapturingFast()) return false;
        cudaDeviceProp properties{};
        cudaFuncAttributes attributes{};
        const bool supported = cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
            properties.major >= 8 && cudaFuncGetAttributes(&attributes,
                fastllm::fp8block::BlockFp8MmaBatch<16,16>) == cudaSuccess &&
            attributes.ptxVersion >= 80 && attributes.maxThreadsPerBlock >= 512;
        if (!supported) (void)cudaGetLastError();
        found = capabilities.emplace(device, Capability{properties.multiProcessorCount, supported, properties.major == 12 && properties.minor == 0}).first;
    }
    if (!found->second.supported) return false;
    const unsigned outputTiles = (columns + 15) / 16;
    if (rows <= 8) {
        // SM120 measurements favor an eight-token tile when it is more than
        // half full and at least two CTAs per SM can share output work. Other
        // architectures keep their existing small-batch dispatch.
        if (!found->second.smallTile ||
            outputTiles < unsigned(2 * found->second.multiprocessors)) return false;
        const dim3 grid(outputTiles);
#define FP8_SMALL_BATCH(W) fastllm::fp8block::BlockFp8MmaBatch<8,W><<<grid,W*32,0,cudaStreamPerThread>>>( \
        input,weight,scales,bias,output,rows,inner,columns,blockM,blockK)
        if (inner <= 2048 &&
                outputTiles >= unsigned(4 * found->second.multiprocessors)) { FP8_SMALL_BATCH(4); }
        else if (inner > 4096 &&
                outputTiles < unsigned(4 * found->second.multiprocessors)) { FP8_SMALL_BATCH(16); }
        else { FP8_SMALL_BATCH(8); }
#undef FP8_SMALL_BATCH
        return true;
    }
    const dim3 grid(outputTiles, (rows + 15) / 16);
#define FP8_BLOCK_BATCH(W) fastllm::fp8block::BlockFp8MmaBatch<16,W><<<grid,W*32,0,cudaStreamPerThread>>>( \
        input,weight,scales,bias,output,rows,inner,columns,blockM,blockK)
    if (grid.x < unsigned(found->second.multiprocessors)) { FP8_BLOCK_BATCH(16); }
    else if (inner <= 2048) { FP8_BLOCK_BATCH(4); }
    else { FP8_BLOCK_BATCH(8); }
#undef FP8_BLOCK_BATCH
    return true;
#endif
}

void LaunchFastllmGemmBF16FP8E4M3(__nv_bfloat16 *input, uint8_t *weight, __nv_bfloat16 *output, __nv_bfloat16 *bias, float *scales, int n, int m, int k, int blockM, int blockK) {
    if (TryFastllmRowFP8(input, weight, output, bias, scales, n, m, k, blockM, blockK)) {
        return;
    }

#ifndef USE_ROCM
    if (n == 1 && m == 4096 && blockM == 32 && blockK == 1 && k >= 512 && k <= 4096 &&
            k % 2 == 0 && reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0 &&
            reinterpret_cast<uintptr_t>(weight) % alignof(uint2) == 0) {
        const int arch = FastllmCudaRuntimeArch();
        if (arch >= 100 && arch < 110) {
            FastllmGemvBf16Block32SplitLoad<<<k / 2, 256>>>(input, weight, scales, bias, output);
            return;
        }
    }
#endif

    const bool exactBatch = n > 1 && n < fastllm::FastllmCudaGetLinearExactBatchThreshold();
    // The aligned MXFP8 small-row kernels reuse each weight across tokens
    // while retaining the single-row dot product and compensated reduction.
    const bool sharedExactTile = n <= 8 && blockM == 32 && blockK == 1 && m % 32 == 0 &&
        CanVectorizeBf16Fp8Rows(input, weight, m, blockM);
    if (exactBatch && !sharedExactTile) {
        if (n <= 65535) {
            FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, 1, false>
                <<<dim3(k, n), 64>>>(
                    input, weight, output, bias, scales,
                    m, k, blockM, blockK);
        } else {
            for (int i = 0; i < n; ++i) {
                FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, 1, false>
                    <<<k, 64>>>(input + (size_t)i * m, weight,
                                output + (size_t)i * k, bias, scales,
                                m, k, blockM, blockK);
            }
        }
        return;
    }
    if (!exactBatch && TryFastllmBlockFP8Batch(input, weight, output, bias, scales,
            n, m, k, blockM, blockK)) return;
    // Bound register accumulators per CTA, not the logical batch. Reuse the
    // same tuned tile for every batch and dispatch its final partial tile.
    // The caller retains GEMM selection for larger projection workloads.
    constexpr int tileRows = 8;
    for (int first = 0; first < n; first += tileRows) {
        const int rows = std::min(tileRows, n - first);
        auto *x = input + size_t(first) * m;
        auto *y = output + size_t(first) * k;
#define FP8_ROWS(R) case R: LaunchFastllmGemmBF16FP8E4M3SmallBatch<R>( \
            x, weight, y, bias, scales, m, k, blockM, blockK); break
        switch (rows) {
            FP8_ROWS(1); FP8_ROWS(2); FP8_ROWS(3); FP8_ROWS(4);
            FP8_ROWS(5); FP8_ROWS(6); FP8_ROWS(7); FP8_ROWS(8);
        }
#undef FP8_ROWS
    }
}

static void FastllmCudaFP8E4M3EnsureBFloat16BiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        __nv_bfloat16 *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(__nv_bfloat16));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2Bf16Kernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(__nv_bfloat16));
        }
        checkCudaErrors("Error: CUDA error when moving bf16 bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }
}

extern "C" bool FastllmCudaConcatFp8Rows(const fastllm::Data &first,
        const fastllm::Data &second, fastllm::Data &output) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (!output.dims.empty() || output.cudaData || output.cpuData || output.multiDeviceData ||
        &output == &first || &output == &second || FastllmCudaGraphIsCapturingFast()) return false;
    for (const Data *w : {&first, &second}) {
        if (w->dataType != DataType::FP8_E4M3 || w->IsRepacked || w->isFake || w->isGGUFData ||
            w->multiDeviceData || w->dataDevice != DataDevice::CUDA || !w->cudaData ||
            w->dataDeviceIds != std::vector<int>{device} || w->dims.size() != 2 ||
            w->dims[0] <= 0 || w->dims[1] <= 0 || w->blockM <= 0 || w->blockK <= 0 ||
            FastllmCudaHasFp8MarlinLayout(*w) || FastllmCudaFp8E4M3HasSm70Layout(*w)) return false;
        const size_t scales = size_t((w->dims[0] - 1) / w->blockK + 1) *
                                     ((w->dims[1] - 1) / w->blockM + 1);
        if (w->scales.size() != scales) return false;
    }
    if (first.dims[1] != second.dims[1] || first.blockM != second.blockM ||
        first.blockK != second.blockK || first.dims[0] % first.blockK ||
        first.dims[0] > INT_MAX - second.dims[0]) return false;
    output.dataType = DataType::FP8_E4M3;
    output.UpdateUnitSize();
    output.Resize({first.dims[0] + second.dims[0], first.dims[1]});
    output.blockM = first.blockM;
    output.blockK = first.blockK;
    output.scales = first.scales;
    output.scales.insert(output.scales.end(), second.scales.begin(), second.scales.end());
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = {device};
    output.Allocate();
    const bool copied = FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
        output.cudaData, first.cudaData, first.GetBytes()) &&
        FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
            (uint8_t*)output.cudaData + first.GetBytes(), second.cudaData, second.GetBytes());
    if (!copied) throw std::runtime_error("FP8 row concatenation failed.");
    return true;
}

extern "C" bool FastllmCudaBFloat16FP8LinearPair(const fastllm::Data &input,
        fastllm::Data &w0, fastllm::Data &w1, fastllm::Data &out0, fastllm::Data &out1) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    auto local = [device](const Data &d) {
        return !d.multiDeviceData && d.dataDevice == DataDevice::CUDA && d.cudaData &&
               d.dataDeviceIds.size() == 1 && d.dataDeviceIds[0] == device;
    };
    auto overlaps = [](const void *a, size_t na, const void *b, size_t nb) {
        const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
        return a && b && (x <= y ? y - x < na : x - y < nb);
    };
    if (!local(input) || input.dataType != DataType::BFLOAT16 || input.dims.empty() ||
        input.dims.back() <= 0 || input.Count(0) != (uint64_t)input.dims.back() ||
        input.dims.back() % 4 || reinterpret_cast<uintptr_t>(input.cudaData) % alignof(uint2)) return false;
    const int inner = input.dims.back();
    for (const Data *w : {&w0, &w1}) {
        if (!local(*w) || w->dataType != DataType::FP8_E4M3 || w->IsRepacked ||
            w->dims.size() != 2 || w->dims[0] <= 0 || w->dims[0] >= INT_MAX / 2 ||
            w->dims[1] != inner || w->blockM < 4 || (w->blockM & (w->blockM - 1)) ||
            w->blockK <= 1 || (w->blockK & (w->blockK - 1)) ||
            reinterpret_cast<uintptr_t>(w->cudaData) % 4 || FastllmCudaFp8E4M3HasSm70Layout(*w)) return false;
        const size_t scaleCount = size_t((w->dims[0] - 1) / w->blockK + 1) *
                                  ((inner - 1) / w->blockM + 1);
        if (w->scales.size() < scaleCount && w->extraCudaData.empty()) return false;
        if (w->extraCudaData.empty() && FastllmCudaGraphIsCapturingFast()) return false;
    }
    for (const auto &item : {std::make_pair(&out0, &w0), std::make_pair(&out1, &w1)}) {
        const Data &out = *item.first;
        auto dims = input.dims;
        dims.back() = item.second->dims[0];
        if (!local(out) || out.dataType != DataType::BFLOAT16 || out.dims != dims) return false;
        const Data *sources[] = {&input, &w0, &w1};
        for (const Data *source : sources)
            if (overlaps(out.cudaData, out.GetBytes(), source->cudaData, source->GetBytes())) return false;
    }
    if (overlaps(out0.cudaData, out0.GetBytes(), out1.cudaData, out1.GetBytes())) return false;
    Data bias;
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(w0, bias, w0.dims[0]);
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(w1, bias, w1.dims[0]);
    FastllmGemvBF16FP8PairKernel<<<(w0.dims[0] + 1) / 2 + (w1.dims[0] + 1) / 2, 128>>>(
        (const __nv_bfloat16 *)input.cudaData, (const uint8_t *)w0.cudaData, (const uint8_t *)w1.cudaData,
        (const float *)w0.extraCudaData[0], (const float *)w1.extraCudaData[0],
        (__nv_bfloat16 *)out0.cudaData, (__nv_bfloat16 *)out1.cudaData,
        inner, w0.dims[0], w1.dims[0], w0.blockM, w0.blockK, w1.blockM, w1.blockK);
    return true;
}

extern "C" bool FastllmCudaV41SharedExpertTP(const fastllm::Data &input,
        fastllm::Data &gateUpWeight, fastllm::Data &downWeight,
        fastllm::Data &gateUp, fastllm::Data &activation, fastllm::Data &output,
        int rank, int ranks, float swigluLimit) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    auto local = [device](const Data &d) {
        return !d.multiDeviceData && d.dataDevice == DataDevice::CUDA && d.cudaData &&
               d.dataDeviceIds == std::vector<int>{device};
    };
    if (ranks < 2 || rank < 0 || rank >= ranks || input.dims.empty() ||
        input.dataType != DataType::BFLOAT16 || output.dataType != DataType::FLOAT32 ||
        gateUp.dataType != DataType::BFLOAT16 || activation.dataType != DataType::BFLOAT16 ||
        gateUpWeight.dataType != DataType::FP8_E4M3 || downWeight.dataType != DataType::FP8_E4M3 ||
        gateUpWeight.dims.size() != 2 || downWeight.dims.size() != 2 ||
        !local(input) || !local(gateUpWeight) || !local(downWeight) ||
        !local(gateUp) || !local(activation) || !local(output)) return false;
    const int inner = input.dims.back(), mid = downWeight.dims[1], width = downWeight.dims[0];
    if (inner <= 0 || width <= 0 || mid <= 0 || mid % (ranks * 32) ||
        gateUpWeight.dims != std::vector<int>{2 * mid, inner}) return false;
    const uint64_t rowCount = input.Count(0) / inner;
    if (rowCount < 1 || rowCount > 8) return false;
    const int rows = rowCount, count = mid / ranks;
    const int padded = (count + 63) / 64 * 64;
    auto gdims = input.dims, adims = input.dims, odims = input.dims;
    gdims.back() = 2 * padded; adims.back() = padded; odims.back() = width;
    if (gateUp.dims != gdims || activation.dims != adims ||
        output.dims != odims || &output == &input || &gateUp == &activation ||
        &gateUp == &input || &activation == &input) return false;
    Data *gateShard = FastllmCudaFP8PairedRowShard(gateUpWeight, rank * count, count);
    Data *downShard = FastllmCudaFP8ColumnShard(downWeight, rank * count, count);
    if (!gateShard || !downShard ||
        !FastllmCudaPrepareMarlinBFloat16FP8(*gateShard, rows, inner, 2 * padded) ||
        !FastllmCudaPrepareMarlinBFloat16FP8(*downShard, rows, padded, width)) return false;
    if (!FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(input.cudaData,
            *gateShard, gateUp.cudaData, rows, inner, 2 * padded)) return false;
    if (!FastllmCudaDeepSeekV41SharedSwigluQuantized(gateUp, swigluLimit, activation)) return false;
    return FastllmCudaTryMarlinBFloat16MatMulFP8E4M3ToFloat(activation.cudaData,
        *downShard, (float *)output.cudaData, rows, padded, width);
}

// Each channel slice computes a full-K dot product before BF16 rounding.
// Multirow GEMM tiling can change the FP32 reduction order. The caller gathers
// disjoint completed slices; it never sums rounded partial products.
extern "C" bool FastllmCudaBFloat16FP8ReplicatedRowSlice(
        const fastllm::Data &input, fastllm::Data &weight,
        fastllm::Data &output, int rowStart, int rowCount) {
    if (input.dataType != fastllm::DataType::BFLOAT16 ||
        output.dataType != fastllm::DataType::BFLOAT16 ||
        weight.dataType != fastllm::DataType::FP8_E4M3 || weight.IsRepacked ||
        weight.dims.size() != 2 || input.dims.empty() ||
        weight.dims[0] <= 0 || weight.dims[1] <= 0 || input.dims.back() != weight.dims[1] ||
        input.Count(0) == 0 || input.Count(0) / weight.dims[1] > INT_MAX ||
        output.dims.empty() || output.dims.back() != weight.dims[0] ||
        output.Count(0) / weight.dims[0] != input.Count(0) / weight.dims[1] ||
        rowStart < 0 || rowStart >= weight.dims[0] ||
        rowCount <= 0 || rowCount > weight.dims[0] - rowStart ||
        weight.blockK <= 0 || rowStart % weight.blockK ||
        weight.blockM <= 0 || weight.dims[1] % weight.blockM ||
        !input.cudaData || !weight.cudaData || output.dataDevice != fastllm::DataDevice::CUDA ||
        FastllmCudaFp8E4M3HasSm70Layout(weight)) return false;
    const int m = weight.dims[1], k = weight.dims[0];
    const int rows = input.Count(0) / m;
    fastllm::Data emptyBias;
    if (rows > 1) {
        fastllm::Data *shard = FastllmCudaFP8RowShard(weight, rowStart, rowCount);
        if (!shard) return false;
        output.Allocate();
        // Rank-major packed output: [rank, input row, local output channel].
        fastllm::Data localOutput(fastllm::DataType::BFLOAT16, {rows, rowCount},
            fastllm::DataDevice::CUDA, (uint16_t *)output.cudaData + size_t(rowStart) * rows);
        return FastllmCudaBFloat16MatMulFP8E4M3(input, *shard, emptyBias, localOutput, rows, m, rowCount);
    }
    FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weight, emptyBias, k);
    output.Allocate();
    LaunchFastllmGemmBF16FP8E4M3(
        static_cast<__nv_bfloat16 *>(input.cudaData),
        static_cast<uint8_t *>(weight.cudaData) + (size_t)rowStart * m,
        static_cast<__nv_bfloat16 *>(output.cudaData) + rowStart,
        nullptr, static_cast<float *>(weight.extraCudaData[0]) +
            (size_t)(rowStart / weight.blockK) * ((m - 1) / weight.blockM + 1),
        1, m, rowCount, weight.blockM, weight.blockK);
    return true;
}

static thread_local const FastllmCudaNvfp4Scope *nvfp4Scope = nullptr;

namespace {
const fastllm::kernels::Family fp8ProjectionFamily{1,"linear.fp8.bf16",__DATE__ " " __TIME__,{
    {"cuda.projection.native",json11::Json::object{{"backend","cuda"},{"description","Existing FP8 CUDA implementation"},{"format","FP8_E4M3 block32 -> BF16"},{"graph",true}}},
    {"cuda.projection.triton",json11::Json::object{{"backend","triton"},{"sm",json11::Json::array{120,121}},{"rows",json11::Json::array{2,16}},
        {"description","Small FP8 projection"},{"parameters",json11::Json::object{{"warps",4},{"stages",3},{"block_n","32 or 64 by specialization"}}},{"graph",true}}},
    {"cuda.projection.triton.batch32",json11::Json::object{{"backend","triton"},{"sm",json11::Json::array{120,121}},{"description","Row-tiled FP8/BF16 projection; arbitrary logical rows"},{"parameters",json11::Json::object{{"block_m",32},{"warps",4},{"stages",3}}},{"graph",true}}},
    {"cuda.projection.triton.batch64",json11::Json::object{{"backend","triton"},{"sm",json11::Json::array{120,121}},{"description","Row-tiled FP8/BF16 projection; arbitrary logical rows"},{"parameters",json11::Json::object{{"block_m",64},{"warps",4},{"stages",3}}},{"graph",true}}}
}};
const bool fp8ProjectionRegistered=[] {fastllm::kernels::Register(&fp8ProjectionFamily);return true;}();
}

// Each warp computes a small panel of outputs. A 128-bit load supplies
// eight consecutive BF16 activations, following the single-row K reduction.
template <int Values, int Tokens, int Rows = 4>
static __global__ __launch_bounds__(128) void SenseNovaFp8VerifyTile(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ w, const float *__restrict__ scales,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y, int inner, int columns) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.y * 4 + threadIdx.x / 32) * Rows;
    x += size_t(blockIdx.x) * Tokens * inner;
    y += size_t(blockIdx.x) * Tokens * columns;
    float sums[Tokens][Rows][2] = {};
    // Stream one aligned E4M3 vector per lane. Leave L1 available for the
    // activations shared by every output tile. Each K chain keeps its order.
#pragma unroll (Values == 16 ? 2 : 1)
    for (int k = lane * Values; k < inner; k += 32 * Values) {
        float2 weights[Rows][Values / 2];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const uint8_t *ptr = w + size_t(row + r) * inner + k;
            uint32_t words[Values / 4];
            if constexpr (Values == 16) {
                const uint4 v = __ldcs(reinterpret_cast<const uint4 *>(ptr));
                words[0] = v.x;
                words[1] = v.y;
                words[2] = v.z;
                words[3] = v.w;
            } else {
                const uint2 v = __ldcs(reinterpret_cast<const uint2 *>(ptr));
                words[0] = v.x;
                words[1] = v.y;
            }
#pragma unroll
            for (int j = 0; j < Values / 2; ++j) {
                __nv_fp8x2_e4m3 pair;
                pair.__x = uint16_t(words[j / 2] >> ((j % 2) * 16));
                weights[r][j] = static_cast<float2>(pair);
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto *src = reinterpret_cast<const uint4 *>(x + size_t(t) * inner + k);
#pragma unroll
            for (int chunk = 0; chunk < Values / 8; ++chunk) {
                uint4 v = __ldg(src + chunk);
                uint32_t pairs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 *>(&pairs[j]));
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        float2 weight = weights[r][4 * chunk + j];
                        sums[t][r][0] = __fmaf_rn(a.x, weight.x, sums[t][r][0]);
                        sums[t][r][1] = __fmaf_rn(a.y, weight.y, sums[t][r][1]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float s = sums[t][r][0] + sums[t][r][1];
#pragma unroll
            for (int d = 16; d; d /= 2)
                s += __shfl_down_sync(0xffffffff, s, d);
            if (lane == 0)
                y[size_t(t) * columns + row + r] =
                    __nv_bfloat16(s * scales[row + r] + (bias ? float(bias[row + r]) : 0.f));
        }
    }
}

template <int Step, int Values>
static void LaunchSenseNovaFp8Tiles(const __nv_bfloat16 *x, const uint8_t *w, const float *scales,
                                    const __nv_bfloat16 *bias, __nv_bfloat16 *y, int rows, int inner, int columns) {
    if constexpr (Step == 3 && Values == 8) {
        // At full two-draft concurrency, a wider output tile reuses each
        // activation across eight columns of the long-K MLP down projection.
        if (rows == 24 && inner == 12288 && columns == 4096) {
            SenseNovaFp8VerifyTile<Values, 8, 8>
                <<<dim3(3, columns / 32), 128, 0, cudaStreamPerThread>>>(x, w, scales, bias, y, inner, columns);
            return;
        }
    }
    const int tiles = rows / (4 * Step), blocks = columns / 16;
    if (tiles) {
        SenseNovaFp8VerifyTile<Values, 4 * Step>
            <<<dim3(tiles, blocks), 128, 0, cudaStreamPerThread>>>(x, w, scales, bias, y, inner, columns);
        x += size_t(tiles) * 4 * Step * inner;
        y += size_t(tiles) * 4 * Step * columns;
    }
    const dim3 grid(1, blocks);
    switch (rows / Step % 4) {
    case 1:
        SenseNovaFp8VerifyTile<Values, Step>
            <<<grid, 128, 0, cudaStreamPerThread>>>(x, w, scales, bias, y, inner, columns);
        break;
    case 2:
        SenseNovaFp8VerifyTile<Values, 2 * Step>
            <<<grid, 128, 0, cudaStreamPerThread>>>(x, w, scales, bias, y, inner, columns);
        break;
    case 3:
        SenseNovaFp8VerifyTile<Values, 3 * Step>
            <<<grid, 128, 0, cudaStreamPerThread>>>(x, w, scales, bias, y, inner, columns);
        break;
    }
}

template <int Step>
static void LaunchSenseNovaFp8Verify(const __nv_bfloat16 *x, const uint8_t *w, const float *scales,
                                     const __nv_bfloat16 *bias, __nv_bfloat16 *y, int rows, int inner, int columns) {
    // The original two-row and three-row SIMT kernels use different K partitions.
    const bool wide =
        inner % 512 == 0 && (Step == 2 ? columns <= 8192 || columns >= 16384 : columns > 8192 && columns < 16384);
    if (wide)
        LaunchSenseNovaFp8Tiles<Step, 16>(x, w, scales, bias, y, rows, inner, columns);
    else
        LaunchSenseNovaFp8Tiles<Step, 8>(x, w, scales, bias, y, rows, inner, columns);
}

// Select once per model forward on the rank's current device. Other CUDA
// implementations of the K32 layout plug in here, including ones that keep
// their original weight scales.
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
const FastllmMxfp8ProjectionBackend *FastllmCudaBlackwellMxfp8Projection();
#endif
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
const FastllmMxfp8ProjectionBackend *FastllmCudaSm120PackedProjection();
#endif
#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
const FastllmMxfp8ProjectionBackend *FastllmCudaSm90PackedVerifyProjection();
#endif
const FastllmMxfp8ProjectionBackend *FastllmCudaGetMxfp8ProjectionBackend() {
#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
    if (FastllmCudaRuntimeArch() == 90) return FastllmCudaSm90PackedVerifyProjection();
#endif
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    if (FastllmCudaRuntimeArch() == 103) return FastllmCudaBlackwellMxfp8Projection();
#endif
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
    if (FastllmCudaRuntimeArch() == 120) return FastllmCudaSm120PackedProjection();
#endif
    return nullptr;
}

FastllmMxfp8Activation FastllmMxfp8ProjectionBackend::Bind(const fastllm::Data &weight,
        int rows, bool verifying, int maxWidth, fastllm::Data &storage) const {
    if (rows <= 0 || (sm120ScaleTiles && rows == 1) || weight.dims.size() != 2) return {};
    const int limit = maxRows(weight, verifying);
    const int width = weight.dims[1];
    if (rows > limit || width <= 0 || width % 128 || width > maxWidth || maxWidth % 128) return {};
    const size_t capacity = (size_t(limit) + 3) / 4 * 4;
    const size_t valueBytes = capacity * maxWidth;
    const size_t scaleRows = sm120ScaleTiles ? (capacity + 127) / 128 * 128 : capacity;
    const size_t bytes = valueBytes + scaleRows * (maxWidth / 32);
    // One address shared across layers. A later capture cannot grow an arena
    // already referenced by another graph.
    if (!storage.cudaData) {
        if (bytes / 4 > INT_MAX || FastllmCudaGraphIsCapturing()) return {};
        storage.dataType = fastllm::INT32;
        storage.UpdateUnitSize();
        storage.Resize({static_cast<int>(bytes / 4)});
        storage.ToDevice(fastllm::CUDA, weight.dataDeviceIds, false);
        storage.Allocate(false);
    }
    if (bytes > storage.expansionBytes || storage.dataDeviceIds != weight.dataDeviceIds) return {};
    auto *values = static_cast<uint8_t *>(storage.cudaData);
    return {values, values + valueBytes, rows, width, (rows + 3) / 4 * 4, sm120ScaleTiles ? 0 : -1};
}

FastllmMxfp8Activation FastllmMxfp8ProjectionBackend::Borrow(const fastllm::Data &weight, int rows,
        const fastllm::Data &scratch, bool prefill) const {
    if (weight.dims.size() != 2 || rows <= 0 || (sm120ScaleTiles && rows == 1) || rows > INT_MAX - 127 ||
        scratch.dataDevice != fastllm::CUDA || scratch.dataDeviceIds != weight.dataDeviceIds ||
        !scratch.cudaData || (uintptr_t(scratch.cudaData) & 15)) return {};
    const int width = weight.dims[1];
    if (width <= 0 || width % 128) return {};
    const int pitch = (rows + 3) / 4 * 4;
    const size_t bytes = size_t(pitch) * width;
    const size_t scaleRows = sm120ScaleTiles ? (size_t(rows) + 127) / 128 * 128 : pitch;
    if (bytes + scaleRows * (width / 32) > scratch.GetBytes()) return {};
    if (prefill) {
        if (!canPackPrefill || !canPackPrefill(weight, rows)) return {};
    } else if (rows > maxRows(weight, true)) return {};
    auto *values = static_cast<uint8_t *>(scratch.cudaData);
    return {values, values + bytes, rows, width, pitch, sm120ScaleTiles ? 0 : -1};
}

bool FastllmMxfp8ProjectionBackend::TryProject(FastllmMxfp8Activation prepared,
        const fastllm::Data &input, const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output) const {
    return TryProject(prepared, input, weight, bias, output, false);
}

bool FastllmMxfp8ProjectionBackend::TryProject(FastllmMxfp8Activation prepared,
        const fastllm::Data &input, const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output, bool pdl) const {
    if (!prepared.values || !bias.dims.empty() || input.dataType != fastllm::BFLOAT16 ||
        input.dims.empty() || weight.dims.size() != 2 || input.dims.back() != weight.dims[1] ||
        !prepared.Matches(prepared.rows, weight.dims[1]) ||
        input.Count(0) != size_t(prepared.rows) * prepared.width ||
        input.dataDeviceIds != weight.dataDeviceIds) return false;
    auto shape = input.dims;
    shape.back() = weight.dims[0];
    output.dataType = fastllm::BFLOAT16;
    output.UpdateUnitSize();
    output.Resize(shape);
    output.ToDevice(fastllm::CUDA, weight.dataDeviceIds, false);
    output.Allocate(false);
    if (pdl && projectPdl && projectPdl(prepared, weight, output.cudaData)) return true;
    return project(prepared, weight, output.cudaData);
}

#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
const uint8_t *FastllmCudaSm120GemvScales(const fastllm::Data &weight, int channels, int inner);
#endif

bool FastllmCudaBFloat16MatMulFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
    // Native row-wise MXFP8 projections use W8A8 for batched decode/prefill.
    // One-row GEMV retains better weight bandwidth and avoids activation quantization.
    // Other scale layouts retain their existing activation-quantization policy; e.g.
    // DeepSeek's block32x32 caller supplies its explicit quantization boundary.
    // Unsupported devices/layouts and non-E8M0 scales fall through.
    if (n > 1 && bias.dims.empty() && weight.blockK == 1 &&
        FastllmCudaTryMxfp8QuantizedLinear(input, weight, output)) return true;
#endif
    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120)
    // Streaming large projections is bandwidth-bound at batch one. Reuse the
    // exact UE8M0 table from prefill and retain the established W8A16 dot order.
    if (n == 1 && (m == 4096 || m == 8192) && k >= 4096 && k % 128 == 0 &&
        weight.blockM == 32 && weight.blockK == 1 && bias.dims.empty() &&
        CanVectorizeBf16Fp8Rows(cudaInput, static_cast<const uint8_t *>(weight.cudaData), m, 32) &&
        FastllmCudaRuntimeArch() == 120) {
        if (const auto *compact = FastllmCudaSm120GemvScales(weight, k, m)) {
            FastllmGemvBF16FP8E4M3KernelRegisterRows<2, 1, true, uint8_t><<<k / 2, 128>>>(
                cudaInput, static_cast<const uint8_t *>(weight.cudaData), cudaOutput, nullptr, compact, m, k, 32, 1);
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
            return true;
        }
    }
#endif

#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
    const bool compact = FastllmCudaCompactMxfp8(weight) != nullptr;
    if (!compact) FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    if (bias.dims.empty() && FastllmCudaMxfp8LinearSM103(cudaInput, weight, cudaOutput, n, m, k)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif

    FastllmCudaFP8E4M3EnsureScalesOnDevice(weight);
    FastllmCudaFP8E4M3EnsureBFloat16BiasOnDevice(weight, bias, k);
    float *cudaScales = (float*)weight.extraCudaData[0];
    __nv_bfloat16 *cudaBF16Bias = bias.dims.empty() ? nullptr : (__nv_bfloat16 *)weight.extraCudaHalfData[0];

    // Preserve the 2/3-row FP8 reduction of a single verifier. Independent
    // requests use the same launch for each wide projection.
    const int step = nvfp4Scope ? nvfp4Scope->verifyRows : 0;
    if ((step == 2 || step == 3) && n > step && n % step == 0 && n <= 24 && weight.blockK == 1 &&
        weight.blockM == m && !weight.IsRepacked && FastllmCudaRuntimeArch() == 120) {
        auto *w = (uint8_t *)weight.cudaData;
        if (k % 16 == 0 && reinterpret_cast<uintptr_t>(cudaInput) % 16 == 0 &&
            CanRunFastllmRowFP8<__nv_bfloat16, 8>(cudaInput, w, cudaOutput, cudaBF16Bias, cudaScales, step, m, k,
                                                  weight.blockM, weight.blockK)) {
            if (step == 2)
                LaunchSenseNovaFp8Verify<2>(cudaInput, w, cudaScales, cudaBF16Bias, cudaOutput, n, m, k);
            else
                LaunchSenseNovaFp8Verify<3>(cudaInput, w, cudaScales, cudaBF16Bias, cudaOutput, n, m, k);
        } else if (k < 512 && m == 4096 && step >= fastllm::FastllmCudaGetLinearExactBatchThreshold() &&
                   reinterpret_cast<uintptr_t>(cudaInput) % 8 == 0 && reinterpret_cast<uintptr_t>(w) % 4 == 0) {
            // Share the narrow GDN gate launch across request tiles.
            dim3 grid(k, n / step);
            if (step == 2)
                FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, 2, false, true>
                    <<<grid, 64>>>(cudaInput, w, cudaOutput, cudaBF16Bias, cudaScales, m, k, m, 1);
            else
                FastllmGemvBF16FP8E4M3Kernel1MultiRow<64, 3, true, true>
                    <<<grid, 64>>>(cudaInput, w, cudaOutput, cudaBF16Bias, cudaScales, m, k, m, 1);
        } else {
            for (int row = 0; row < n; row += step)
                LaunchFastllmGemmBF16FP8E4M3(cudaInput + size_t(row) * m, w, cudaOutput + size_t(row) * k,
                                             cudaBF16Bias, cudaScales, step, m, k, weight.blockM, weight.blockK);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    // Plain row-scaled checkpoints already hold the layout consumed by FP8 GEMM.
    // The native prefill policy controls activation quantization and warmup.
    if (weight.blockK == 1 && weight.blockM == m && !weight.IsRepacked && bias.dims.empty() &&
        (n >= 128 || FastllmCudaGetNcclForceSync()) &&
        fastllm_native_prefill::Fp8BFloat16(cudaInput, static_cast<const uint8_t *>(weight.cudaData),
            nullptr, cudaOutput, n, k, m, cudaScales)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
    // Preserve the original 1x32 weight/scales. Unlike the legacy SIMT and
    // expanded-BF16 paths, this computes with FP8 Tensor Cores at every batch.
    if (bias.dims.empty() && !weight.IsRepacked && weight.blockM == 32 && weight.blockK == 1 &&
        FastllmCudaBlock32W8A8SM90(cudaInput, weight.cudaData, cudaScales, cudaOutput, n, m, k)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif

    if (fastllm::kernels::Enabled() && bias.dims.empty() && weight.blockM == 32 && weight.blockK == 32 &&
            input.cudaData == cudaInput && output.cudaData == cudaOutput && !weight.IsRepacked) {
        struct Context { const fastllm::Data &input; fastllm::Data &weight; const fastllm::Data &bias;
            fastllm::Data &output; int rows,inner,columns;
            static bool Run(void *p,int impl) {
                auto &c=*static_cast<Context *>(p);
                if(impl>0)return fastllm::TryCudaTritonSmallProjectionCandidate(c.input,c.weight,c.output,1,true,impl==1?0:impl==2?32:64);
                return FastllmCudaBFloat16MatMulFP8E4M3(c.input,c.weight,c.bias,c.output,c.rows,c.inner,c.columns);
            }
            static std::string Unsupported(void *p,int impl) {
                auto &c=*static_cast<Context *>(p);
                if(!impl)return "";
                if(c.inner%32||c.columns%32)return "requires complete 32-element blocks";
                return fastllm::kernels::TritonSupport(c.rows,impl==1?16:INT_MAX,"FASTLLM_CUDA_TRITON_SMALL_PROJECTION");
            }
        } context{input,weight,bias,output,n,m,k};
        fastllm::kernels::Signature signature{{1,FastllmCudaGetDevice(),FastllmCudaRuntimeArch(),n,k,m,1,32,32,0,0,0}};
        fastllm::kernels::CudaCase benchmark{&context,Context::Run,Context::Unsupported,cudaOutput,size_t(n)*k,true};
        const int selected=fastllm::kernels::SelectCuda(fp8ProjectionFamily,signature,benchmark);
        if(selected>=0) {
            fastllm::kernels::Bypass bypass;
            const bool ok=fastllm::kernels::LaunchCuda(fp8ProjectionFamily,benchmark,selected);
            FastllmCudaFinishInput(input,cudaInput);FastllmCudaFinishOutput(output,cudaOutput);
            return ok;
        }
    }

    // Measured crossover: retain GEMV for one row and cuBLAS for large M.
    if (n > 1 && n <= 64 && bias.dims.empty() && FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(
            cudaInput, weight, cudaOutput, n, m, k)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (bias.dims.empty() && fastllm::TryCudaTritonSmallProjection(input, weight, output)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    // See the FP32 adapter above: this path is only needed if a caller reuses
    // an FP16-repacked weight with BF16 activations later in its lifetime.
    if (FastllmCudaFp8E4M3HasSm70Layout(weight)) {
        const int inputLen = n * m;
        const int outputLen = n * k;
        half *cudaFp16Input = (half *)FastllmCudaMalloc(
            (size_t)inputLen * sizeof(half));
        half *cudaFp16Output = (half *)FastllmCudaMalloc(
            (size_t)outputLen * sizeof(half));
        FastllmCudaBF162HalfKernel<<<(inputLen + 255) / 256, 256, 0,
                                     cudaStreamPerThread>>>(
            reinterpret_cast<uint16_t *>(cudaInput), cudaFp16Input, inputLen);
        const bool ok = fastllm::awq_sm70::GemmFp8(
            static_cast<const uint8_t *>(weight.cudaData),
            static_cast<const half *>(weight.extraCudaData[0]),
            cudaFp16Input, cudaFp16Output, n, m, k, weight.blockM,
            cudaStreamPerThread);
        if (!ok) {
            throw("fp8 sm70 bf16 adapter gemm error");
        }
        FastllmCudaHalf2BF16Kernel<<<(outputLen + 255) / 256, 256, 0,
                                     cudaStreamPerThread>>>(
            cudaFp16Output, cudaOutput, outputLen);
        if (cudaBF16Bias != nullptr) {
            FastllmCudaBiasKernel<<<n, 256, 0, cudaStreamPerThread>>>(
                cudaOutput, cudaBF16Bias, k);
        }
        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (n >= 32 && !FastllmCudaGraphIsCapturingFast()) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t wsBytes = 0;
        bool ownScratch = false;
        auto *cachedWeight = weight.blockM == 32 && weight.blockK == 32 &&
            !weight.IsRepacked && weight.extraCudaData.size() > 7 && weight.extraCudaData[4] ?
            (__nv_bfloat16 *)weight.extraCudaData[7] : nullptr;
        __nv_bfloat16 *cudaBF16Weight = cachedWeight;
        const size_t bytesPerRow = size_t(m) * sizeof(__nv_bfloat16);
        size_t requestBytes = bytesPerRow * k;
        if (!cachedWeight && weight.blockK == 1 && weight.blockM == m && FastllmCudaRuntimeArch() == 70)
            requestBytes = FastllmDequantPanelBytes(k, bytesPerRow);
        if (cachedWeight) wsBytes = requestBytes;
        else cudaBF16Weight = (__nv_bfloat16 *)FastllmBorrowDequantScratch(requestBytes, &wsBytes, &ownScratch);
        if (!cudaBF16Weight || wsBytes < bytesPerRow) {
            FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
            if (FastllmCudaGraphMemoryPoolActive() && FastllmCudaGraphIsCapturingFast()) {
                FastllmCudaSetThreadError();
                return false;
            }
            throw std::runtime_error("FP8 to BF16 dequantization workspace unavailable");
        }
        wsBytes = std::min(wsBytes, requestBytes);
        int blockK = weight.blockK;
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));
        if (blockK > 0) {
            maxRowsPerChunk = (maxRowsPerChunk / blockK) * blockK;
            if (maxRowsPerChunk < blockK) {
                FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
                cudaBF16Weight = (__nv_bfloat16 *) FastllmCudaMalloc((size_t)k * m * sizeof(__nv_bfloat16));
                ownScratch = true;
                maxRowsPerChunk = k;
            }
        }
        int ms = (m - 1) / weight.blockM + 1;
        const int promptRows = nvfp4Scope && nvfp4Scope->promptRows > 0 && n % nvfp4Scope->promptRows == 0
                             ? nvfp4Scope->promptRows : n;
        const bool rowScale = weight.blockK == 1 && weight.blockM == m && m % 4 == 0 &&
                              reinterpret_cast<uintptr_t>(weight.cudaData) % alignof(uint32_t) == 0 &&
                              reinterpret_cast<uintptr_t>(cudaBF16Weight) % alignof(uint2) == 0 &&
                              FastllmCudaRuntimeArch() == 120;

        float h_alpha = 1.0f, h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            const auto *weightChunk = (const uint8_t *)weight.cudaData + (size_t)kOff * m;
            auto *scaleChunk = cudaScales + (size_t)(kOff / blockK) * ms;
            if (cachedWeight) {
                // The copy was produced by the identical dequantization kernel.
            } else if (rowScale) {
                FastllmCudaFP8E4M3UnpackBF16Kernel<true><<<kc, 256>>>(
                    weightChunk, scaleChunk, cudaBF16Weight, m);
            } else if (weight.blockK == 32 && weight.blockM == 32 && m % 32 == 0 &&
                reinterpret_cast<uintptr_t>(weightChunk) % alignof(uint32_t) == 0 &&
                reinterpret_cast<uintptr_t>(cudaBF16Weight) % alignof(uint2) == 0) {
                const int threads = m >= 4096 ? 256 : 128;
                FastllmCudaFP8E4M3UnpackBF16Kernel<false><<<kc, threads>>>(
                    weightChunk, scaleChunk, cudaBF16Weight, m);
            } else {
                FastllmCudaFP8E4M32BF16Kernel<<<kc, 256>>>(
                    (uint8_t *)weightChunk, scaleChunk, cudaBF16Weight,
                    kc, m, weight.blockK, weight.blockM);
            }

            if (!cachedWeight && n > 64 && n <= 256 && kc == k)
                FastllmCudaCacheBFloat16FP8Weight(weight, cudaBF16Weight,
                    (size_t)k * m * sizeof(__nv_bfloat16));

            // Keep each prompt's original GEMM shape and reduction order. The
            // unpacked panel stays valid for all requests in this forward.
            for (int row = 0; row < n; row += promptRows) {
                auto *x = cudaInput + (size_t)row * m;
                auto *y = cudaOutput + (size_t)row * k + kOff;
                if (!FastllmCudaHybridBf16Gemm(x, cudaBF16Weight, y, promptRows, m, kc, k, fastllmCublasHandle)) {
                    const auto status = cublasGemmEx(fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                        kc, promptRows, m, &h_alpha, cudaBF16Weight, AType, m, x, BType, m,
                        &h_beta, y, CType, k, ComputeType, CUBLAS_GEMM_DEFAULT);
                    if (status != CUBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("FP8 to BF16 prefill GEMM failed.");
                }
            }
        }

        if (cudaBF16Bias != nullptr) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBF16Bias, k);
        }

        if (!cachedWeight) FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    } else {
        LaunchFastllmGemmBF16FP8E4M3(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBF16Bias, cudaScales, n, m, k, weight.blockM, weight.blockK);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// Shared 4-slot per-device FP16 dequant ring cache reused across FP8 dense matmuls
// and packed GDN projections (0 extra persistent VRAM vs separate packed cache!).
namespace {
struct Fp8HalfRingSlot {
    const void *src = nullptr;
    const void *src2 = nullptr;
    const void *src3 = nullptr;
    const void *src4 = nullptr;
    int k = 0, m = 0;
    half *buf = nullptr;
    size_t bytes = 0;
};
struct Fp8HalfRing {
    Fp8HalfRingSlot slots[4];
    int nextEvictLarge = 0; // slots 0..1 (> 8 MiB: max 32 MiB)
    int nextEvictSmall = 2; // slots 2..3 (<= 8 MiB: max 10 MiB; total <= 42 MiB!)
};
inline Fp8HalfRing &GetFp8HalfRing(int dev) {
    static thread_local std::map<int, Fp8HalfRing> s_ringMap;
    return s_ringMap[dev];
}
inline half *AcquireFp8HalfRingSlot(int dev, const void *src, const void *src2,
                                   const void *src3, const void *src4,
                                   int k, int m, size_t fullNeedBytes, bool &cacheHit) {
    cacheHit = false;
    Fp8HalfRing &ring = GetFp8HalfRing(dev);
    const bool isLarge = fullNeedBytes > (8ULL << 20);
    const int lo = isLarge ? 0 : 2;
    const int hi = isLarge ? 2 : 4;
    for (int si = lo; si < hi; ++si) {
        auto &s = ring.slots[si];
        if (s.buf != nullptr && s.bytes >= fullNeedBytes &&
            s.src == src && s.src2 == src2 && s.src3 == src3 && s.src4 == src4 &&
            s.k == k && s.m == m) {
            cacheHit = true;
            return s.buf;
        }
    }
    int ev;
    if (isLarge) {
        ev = ring.nextEvictLarge;
        ring.nextEvictLarge = (ring.nextEvictLarge == 0) ? 1 : 0;
    } else {
        ev = ring.nextEvictSmall;
        ring.nextEvictSmall = (ring.nextEvictSmall == 2) ? 3 : 2;
    }
    Fp8HalfRingSlot &s = ring.slots[ev];
    if (s.bytes < fullNeedBytes || s.buf == nullptr) {
        if (s.buf) cudaFree(s.buf);
        s.buf = nullptr;
        s.bytes = 0;
        s.src = s.src2 = s.src3 = s.src4 = nullptr;
        if (cudaMalloc(&s.buf, fullNeedBytes) == cudaSuccess) {
            s.bytes = fullNeedBytes;
        } else {
            cudaGetLastError();
            s.buf = nullptr;
            return nullptr;
        }
    }
    s.src = src;
    s.src2 = src2;
    s.src3 = src3;
    s.src4 = src4;
    s.k = k;
    s.m = m;
    return s.buf;
}
} // namespace

bool FastllmCudaHalfMatMulFloatFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(weight, bias, k);

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    size_t perRow = m + ((m - 1) / 128 + 1) * sizeof(float);

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    // SM75 W8A16 TC fast path for n=2..16 (1x FP8 HBM2 traffic vs 2x Dual-FP16 -> 1.5-1.8x faster!)
    if (Sm75W8A16TcEnabledFor(n, k) && FastllmCudaRuntimeArch() == 75 &&
        n >= 2 && n <= 16 && (m & 127) == 0 && k >= 1024 &&
        weight.cudaData != nullptr && (reinterpret_cast<uintptr_t>(cudaInput) & 15u) == 0u) {
        if (k >= 16384 || n <= 8) {
            const int grid = (k + 15) >> 4;
            if (n <= 8) {
                Sm75W8A16TcSmemBSplit2Kernel<8, half><<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
            } else {
                Sm75W8A16TcSmemBSplit2Kernel<16, half><<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
            }
        } else {
            Sm75W8A16TcN16Kernel<16, half><<<(k + 63) >> 6, 128, 0, cudaStreamPerThread>>>(
                cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    // Wave 4C-2b + 4D-1/2: Multi-16-row SM75 W8A16 TC for FP16-in FP8_BLOCK_128 (lm_head, out_proj/o_proj, FP8 DFlash backbone; n=17..64, C4/C8!).
    static const bool enableFp16LmHeadMulti = []() {
        const char *e = std::getenv("FASTLLM_SM75_LMHEAD_W8A16_MULTI");
        return !(e && e[0] == '0');
    }();
    static const int fp16MultiMinK = []() {
        const char *e = std::getenv("FASTLLM_SM75_FP8_MULTIROW_MIN_K");
        return (e && e[0]) ? std::max(1024, std::atoi(e)) : 16384;
    }();
    if (enableFp16LmHeadMulti && FastllmCudaRuntimeArch() == 75 &&
        n >= 17 && n <= 64 && k >= fp16MultiMinK && (m & 127) == 0 &&
        weight.cudaData != nullptr && (reinterpret_cast<uintptr_t>(cudaInput) & 15u) == 0u) {
        const int grid = (k + 15) >> 4;
        if (n <= 32) {
            Sm75W8A16TcSmemBSplit2MultiRowKernel<2, half><<<grid, 128, 0, cudaStreamPerThread>>>(
                cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
        } else if (n <= 48) {
            Sm75W8A16TcSmemBSplit2MultiRowKernel<3, half><<<grid, 128, 0, cudaStreamPerThread>>>(
                cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
        } else {
            Sm75W8A16TcSmemBSplit2MultiRowKernel<4, half><<<grid, 128, 0, cudaStreamPerThread>>>(
                cudaInput, (const uint8_t *)weight.cudaData, cudaBiasData, cudaOutput, n, k, m);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return cudaPeekAtLastError() == cudaSuccess;
    }
#endif
#if !defined(USE_ROCM)
    // Dual-Format Persistent FP16 TC fast path: handles prefill (n>=32, FP16 compute)
    // AND medium batches (n>=17, FP32 compute, 100% CUDA Graph capture safe!) with 0 dequant!
    if (n >= 9 && (m % 128) == 0 && weight.cudaData != nullptr) {
        const int dev = FastllmCudaGetDevice();
        if (const half *persistPtr = reinterpret_cast<const half *>(
                FastllmCudaLookupDualFp16Weight(dev, weight.cudaData, k, m))) {
            auto fastllmCublasHandle = getFastllmCublasHandle();
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            if (n >= 32) {
                const __half h_alpha = __float2half_rn(1.0f);
                const __half h_beta = __float2half_rn(0.0f);
                status = cublasGemmEx(
                    fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                    k, n, m, &h_alpha, persistPtr, CUDA_R_16F, m,
                    cudaInput, CUDA_R_16F, m, &h_beta, cudaOutput, CUDA_R_16F, k,
                    CUBLAS_COMPUTE_16F, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                const float f_alpha = 1.0f, f_beta = 0.0f;
                status = cublasGemmEx(
                    fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                    k, n, m, &f_alpha, persistPtr, CUDA_R_16F, m,
                    cudaInput, CUDA_R_16F, m, &f_beta, cudaOutput, CUDA_R_16F, k,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            if (status == CUBLAS_STATUS_SUCCESS) {
                if (bias.dims.size() > 0) {
                    FastllmCudaBiasKernel <<< n, 256, 0, cudaStreamPerThread >>> (cudaOutput, cudaBiasData, k);
                }
                FastllmCudaFinishInput(input, cudaInput);
                FastllmCudaFinishOutput(output, cudaOutput);
                return true;
            }
        }
    }
#endif

    if (n >= 32 && !FastllmCudaGraphIsCapturingFast()) {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        __half h_alpha = __float2half_rn(1.0f);
        __half h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        // M12C-8: 4-slot per-device FP16 dequant ring cache eliminating duplicate H0/H1 FP8 dequants
        // for GDN (qkv/z/out) and QSA (q/k/v/o) weights (~130 redundant kernel launches/8K chunk!).
        const size_t fullNeedBytes = (size_t)k * (size_t)m * sizeof(half);
        bool ranCachedFull = false;
        if (n >= 256 && (m % 128) == 0 && weight.cudaData != nullptr && fullNeedBytes <= (16ULL << 20)) {
            const int dev = FastllmCudaGetDevice();
            bool cacheHit = false;
            half *cachedPtr = AcquireFp8HalfRingSlot(
                dev, weight.cudaData, nullptr, nullptr, nullptr, k, m, fullNeedBytes, cacheHit);
            if (cachedPtr != nullptr) {
                if (!cacheHit) {
                    FastllmCudaFP8E4M3Block128ToHalfScaled(
                        (const uint8_t *)weight.cudaData, cachedPtr, k, m);
                }
                status = cublasGemmEx(fastllmCublasHandle,
                                      CUBLAS_OP_T, CUBLAS_OP_N,
                                      k, n, m,
                                      &h_alpha, cachedPtr, AType,
                                      m, cudaInput, BType,
                                      m, &h_beta,
                                      cudaOutput, CType,
                                      k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("Error: cublas error.\n");
                    throw("cublas error");
                    exit(0);
                }
                ranCachedFull = true;
            }
        }
        if (!ranCachedFull) {
            size_t wsBytes = 0;
            bool ownScratch = false;
            half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch(fullNeedBytes, &wsBytes, &ownScratch);
            size_t bytesPerRow = (size_t)m * sizeof(half);
            int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

            const size_t fp8BlockBytes = 128 + sizeof(float);
            const int blocksPerRow = m / 128;

            for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
                int kc = std::min(maxRowsPerChunk, k - kOff);
                FastllmCudaFP8E4M3Block128ToHalfScaled(
                    (const uint8_t *)weight.cudaData + (size_t)kOff * blocksPerRow * fp8BlockBytes,
                    cudaFp16Weight, kc, m);

                status = cublasGemmEx(fastllmCublasHandle,
                                        CUBLAS_OP_T, CUBLAS_OP_N,
                                        kc, n, m,
                                        &h_alpha, cudaFp16Weight, AType,
                                        m, cudaInput, BType,
                                        m, &h_beta,
                                        cudaOutput + kOff, CType,
                                        k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));

                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("Error: cublas error.\n");
                    throw("cublas error");
                    exit(0);
                }
            }
            FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
        }
        if (bias.dims.size() > 0) {
            half *cudaBiasDataHalf = (half*)weight.extraCudaHalfData[0];
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasDataHalf, k);
        }
    } else {
        bool exactRows = n > 1 &&
            n < fastllm::FastllmCudaGetLinearExactBatchThreshold();
        LaunchFastllmGemmFp16FP8E4M3Block128(
            cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData,
            n, m, k, perRow, exactRows);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// Wave 3D-3: Single packed FP16 GEMM for GDN30 [in_proj_qkv; in_proj_z; in_proj_b; in_proj_a] ([3088, 2048]).
// Cuts 16 MiB input HBM reads 3x->1x (5.3 ms/8K) and eliminates 120 launches/8K; 1-slot per-device FP16 cache hits 100% on Half 1.
bool FastllmCudaQwen4GdnPackedProj(
        const void *inputHalf,
        const fastllm::Data &qkvWeight, const fastllm::Data &zWeight,
        const fastllm::Data &betaWeight, const fastllm::Data &alphaWeight,
        void *packedOutHalf, int rows, int width) {
    if (!inputHalf || !packedOutHalf || rows < 64 || width <= 0 || (width % 128) != 0 ||
        FastllmCudaGraphIsCapturingFast() ||
        qkvWeight.dataDevice != fastllm::DataDevice::CUDA || zWeight.dataDevice != fastllm::DataDevice::CUDA ||
        betaWeight.dataDevice != fastllm::DataDevice::CUDA || alphaWeight.dataDevice != fastllm::DataDevice::CUDA ||
        qkvWeight.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        zWeight.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        betaWeight.dataType != fastllm::DataType::FLOAT16 ||
        alphaWeight.dataType != fastllm::DataType::FLOAT16 ||
        !qkvWeight.cudaData || !zWeight.cudaData || !betaWeight.cudaData || !alphaWeight.cudaData ||
        qkvWeight.dims.size() != 2 || zWeight.dims.size() != 2 ||
        betaWeight.dims.size() != 2 || alphaWeight.dims.size() != 2 ||
        qkvWeight.dims[1] != width || zWeight.dims[1] != width ||
        betaWeight.dims[1] != width || alphaWeight.dims[1] != width) {
        return false;
    }
    const int kQkv = qkvWeight.dims[0];
    const int kZ = zWeight.dims[0];
    const int kB = betaWeight.dims[0];
    const int kA = alphaWeight.dims[0];
    const int totalK = kQkv + kZ + kB + kA;
    if ((totalK & 7) != 0) return false;
    const size_t fullNeedBytes = size_t(totalK) * size_t(width) * sizeof(half);
    if (fullNeedBytes > (16ULL << 20)) return false;

    const int dev = FastllmCudaGetDevice();
    const half *packedWBuf = reinterpret_cast<const half *>(FastllmCudaLookupDualFp16Packed(
        dev, qkvWeight.cudaData, zWeight.cudaData, betaWeight.cudaData, alphaWeight.cudaData,
        totalK, width));
    if (!packedWBuf) {
        bool hit = false;
        half *ringBuf = AcquireFp8HalfRingSlot(
            dev, qkvWeight.cudaData, zWeight.cudaData, betaWeight.cudaData, alphaWeight.cudaData,
            totalK, width, fullNeedBytes, hit);
        if (!ringBuf) return false;
        if (!hit) {
            FastllmCudaFP8E4M3Block128ToHalfScaled(
                static_cast<const uint8_t *>(qkvWeight.cudaData), ringBuf, kQkv, width);
            FastllmCudaFP8E4M3Block128ToHalfScaled(
                static_cast<const uint8_t *>(zWeight.cudaData), ringBuf + size_t(kQkv) * width, kZ, width);
            cudaMemcpyAsync(ringBuf + size_t(kQkv + kZ) * width, betaWeight.cudaData,
                            size_t(kB) * width * sizeof(half), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
            cudaMemcpyAsync(ringBuf + size_t(kQkv + kZ + kB) * width, alphaWeight.cudaData,
                            size_t(kA) * width * sizeof(half), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        }
        packedWBuf = ringBuf;
    }
    auto handle = getFastllmCublasHandle();
    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta = __float2half_rn(0.0f);
    cublasStatus_t status = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        totalK, rows, width,
        &h_alpha, packedWBuf, CUDA_R_16F, width,
        inputHalf, CUDA_R_16F, width,
        &h_beta, packedOutHalf, CUDA_R_16F, totalK,
        CUDA_R_16F, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return status == CUBLAS_STATUS_SUCCESS && cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmCudaHalfMatMulFloatFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(weight, bias, k);

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    const size_t perRow = (size_t)m + sizeof(float);
    __half h_alpha = __float2half_rn(exp2f(8.0f));
    __half h_beta = __float2half_rn(0.0);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaFP8E4M3PERCHANNEL2HalfKernel <<< kc, 256 >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * perRow, cudaFp16Weight, m);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (HalfMatMulFP8E4M3PerChannel).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ==================== BFloat16 x FP8_E4M3_BLOCK_128 ====================

// FP8 BLOCK_128 -> BF16 转换 kernel
// 数据布局: 每个block = 128字节fp8 + 4字节float scale
// FP8 -> BF16 位操作: sign: (byte & 0x80) << 8, mantissa: (byte & 0x7F) << 4
__global__ void FastllmCudaFP8E4M3BLOCK1282BF16Kernel(uint8_t* a, __nv_bfloat16 *b) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;

    a += st * (128 + sizeof(float));
    b += st * 128;
    uint16_t bf16_bits = ((a[tid] & 0x80) << 8) | ((a[tid] & 0x7F) << 4);
    float val = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&bf16_bits)) * *(float*)(a + 128);
    b[tid] = __float2bfloat16_rn(val);
}

__global__ void FastllmCudaFP8E4M3PERCHANNEL2BF16Kernel(uint8_t* a, __nv_bfloat16 *b, int m) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;
    size_t perRow = (size_t)m + sizeof(float);
    uint8_t *row = a + (size_t)st * perRow;
    __nv_bfloat16 *out = b + (size_t)st * m;
    // Decode four bytes per load/store without changing scale or BF16 rounding.
    // Unaligned layouts retain the scalar path, including partial final groups.
    if (m % 4 == 0 && (reinterpret_cast<uintptr_t>(row) & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(out) & 7) == 0) {
        const float scale = *reinterpret_cast<const float *>(row + m);
        for (int i = tid * 4; i < m; i += blockDim.x * 4) {
            const uint32_t packed = *reinterpret_cast<const uint32_t *>(row + i);
            *reinterpret_cast<uint2 *>(out + i) = FastllmFp8ScaledBFloat16x4(packed, scale);
        }
    } else {
        const uint8_t *bytes = row + m;
        const float scale = __uint_as_float(uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
            (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24));
        for (int i = tid; i < m; i += blockDim.x) {
            out[i] = __float2bfloat16_rn(FastllmFp8GridToFloat(row[i]) * scale);
        }
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvBF16FP8E4M3Block128Kernel1MultiRow(__nv_bfloat16 *A, uint8_t *B, __nv_bfloat16 *C,
                                                    __nv_bfloat16 *bias,
                                                    int m, int k, int perRow) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
    const int block_size = 128;
    const float magicScaleConstant = exp2f(120.0f);

    const uint8_t *baseB = B + st * perRow;
    int numBlocks = (m - 1) / block_size + 1;
    union_bf16_4_fp8 regA;

    for (int blk = 0; blk < numBlocks; blk++) {
        int blkStart = blk * block_size;
        int blkEnd = min(blkStart + block_size, m);
        // 数据布局: [fp8_0..fp8_127][float_scale_0][fp8_128..fp8_255][float_scale_1]...
        const uint8_t *blkData = baseB + blk * (block_size + sizeof(float));
        float blkScale = *(float*)(blkData + block_size);

        for (int i = blkStart + tid * 4; i < blkEnd; i += THREAD_PER_BLOCK * 4) {
            int localIdx = i - blkStart;
            int remaining = blkEnd - i;

            if (remaining >= 4) {
                uint32_t bb = *(uint32_t*)(blkData + localIdx);
                // FP8 -> BF16 位操作: sign << 8, mantissa << 4
                uint16_t b0_bits = (((bb >> 0) & 0x80) << 8) | (((bb >> 0) & 0x7F) << 4);
                uint16_t b1_bits = (((bb >> 8) & 0x80) << 8) | (((bb >> 8) & 0x7F) << 4);
                uint16_t b2_bits = (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 4);
                uint16_t b3_bits = (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 4);
                float bf0 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b0_bits));
                float bf1 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b1_bits));
                float bf2 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b2_bits));
                float bf3 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b3_bits));
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    regA.in = *reinterpret_cast<const uint2 *>(A + x * m + i);
                    sdata[x][tid] += (__bfloat162float(regA.out[0]) * bf0 +
                                      __bfloat162float(regA.out[1]) * bf1 +
                                      __bfloat162float(regA.out[2]) * bf2 +
                                      __bfloat162float(regA.out[3]) * bf3) * blkScale;
                }
            } else {
                for (int j = 0; j < remaining; j++) {
                    uint16_t bj_bits = ((blkData[localIdx + j] & 0x80) << 8) | ((blkData[localIdx + j] & 0x7F) << 4);
                    float bVal = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&bj_bits)) * blkScale;
#pragma unroll
                    for (int x = 0; x < PART; x++) {
                        sdata[x][tid] += __bfloat162float(A[x * m + i + j]) * bVal;
                    }
                }
            }
        }
    }
    __syncthreads();

    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sdata[x][0] * magicScaleConstant);
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = __float2bfloat16_rn(sdata[x][0] * magicScaleConstant + __bfloat162float(bias[st]));
        }
    }
    __syncthreads();
}

// 优化版本: 每个 warp 负责一行输出。一个 128 大小的量化 block 恰好由 32 个 lane 各处理 4 个
// FP8 权重 (uint32), 完全利用整个 warp。使用 warp shuffle 归约, 去除 shared memory 与
// __syncthreads。V100(sm_70) 无原生 bf16 运算, 解码后转 float 累加。
__device__ __forceinline__ void FastllmStoreBF16FP8Block128Result(
        __nv_bfloat16 *output, size_t index, float value) {
    output[index] = __float2bfloat16_rn(value);
}

__device__ __forceinline__ void FastllmStoreBF16FP8Block128Result(
        float *output, size_t index, float value) {
    output[index] = value;
}

template <int WARPS_PER_BLOCK, int PART, typename OutputType>
__global__ void FastllmGemvBF16FP8E4M3Block128KernelWarpMultiRow(
        const __nv_bfloat16 * __restrict__ A, const uint8_t * __restrict__ B, OutputType * __restrict__ C,
        const __nv_bfloat16 * __restrict__ bias, int m, int k, int perRow) {
    A += (size_t)blockIdx.y * m;
    C += (size_t)blockIdx.y * k;
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const float magicScaleConstant = exp2f(120.0f);
    const int block_size = 128;
    const int numBlocks = (m - 1) / block_size + 1;
    const uint8_t *baseB = B + (size_t)st * perRow;

    float acc[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) acc[x] = 0.0f;

    for (int blk = 0; blk < numBlocks; blk++) {
        const int blkStart = blk * block_size;
        const uint8_t *blkData = baseB + (size_t)blk * (block_size + sizeof(float));
        const float blkScale = *(const float*)(blkData + block_size);
        const int localOff = laneId * 4;
        const int i = blkStart + localOff;

        if (i + 3 < m) {
            uint32_t bb = *(const uint32_t*)(blkData + localOff);
            uint16_t b0_bits = (((bb >> 0)  & 0x80) << 8) | (((bb >> 0)  & 0x7F) << 4);
            uint16_t b1_bits = (((bb >> 8)  & 0x80) << 8) | (((bb >> 8)  & 0x7F) << 4);
            uint16_t b2_bits = (((bb >> 16) & 0x80) << 8) | (((bb >> 16) & 0x7F) << 4);
            uint16_t b3_bits = (((bb >> 24) & 0x80) << 8) | (((bb >> 24) & 0x7F) << 4);
            float bf0 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b0_bits));
            float bf1 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b1_bits));
            float bf2 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b2_bits));
            float bf3 = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&b3_bits));
#pragma unroll
            for (int x = 0; x < PART; x++) {
                union_bf16_4_fp8 regA;
                regA.in = *reinterpret_cast<const uint2*>(A + (size_t)x * m + i);
                acc[x] += (__bfloat162float(regA.out[0]) * bf0 +
                           __bfloat162float(regA.out[1]) * bf1 +
                           __bfloat162float(regA.out[2]) * bf2 +
                           __bfloat162float(regA.out[3]) * bf3) * blkScale;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (i + j >= m) break;
                uint16_t bj_bits = ((blkData[localOff + j] & 0x80) << 8) | ((blkData[localOff + j] & 0x7F) << 4);
                float bVal = __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&bj_bits)) * blkScale;
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    acc[x] += __bfloat162float(A[(size_t)x * m + i + j]) * bVal;
                }
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float r = acc[x] * magicScaleConstant;
            if (bias != nullptr) r += __bfloat162float(bias[st]);
            FastllmStoreBF16FP8Block128Result(
                C, st + (size_t)k * x, r);
        }
    }
}

template <typename OutputType>
void LaunchFastllmGemmBF16FP8E4M3Block128(
        __nv_bfloat16 *input, uint8_t *weight, OutputType *output,
        __nv_bfloat16 *bias, int n, int m, int k, int perRow) {
    constexpr int W = 8; // 每个 block 8 个 warp (256 线程)
    const int grid = (k + W - 1) / W;
#define FASTLLM_BF16_FP8_B128_WARP_LAUNCH(PARTVAL, AOFF, COFF) \
    FastllmGemvBF16FP8E4M3Block128KernelWarpMultiRow<W, PARTVAL> <<< grid, W * 32 >>>( \
        input + (AOFF) * m, weight, output + (COFF) * k, bias, m, k, perRow)

    if (n > 1 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        FastllmGemvBF16FP8E4M3Block128KernelWarpMultiRow<W, 1>
            <<<dim3(grid, n), W * 32>>>(
                input, weight, output, bias, m, k, perRow);
        return;
    }

    switch (n) {
        case 1:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(1, 0, 0);  return;
        case 2:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(2, 0, 0);  return;
        case 3:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(3, 0, 0);  return;
        case 4:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(4, 0, 0);  return;
        case 5:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(5, 0, 0);  return;
        case 6:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(6, 0, 0);  return;
        case 7:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(7, 0, 0);  return;
        case 8:  FASTLLM_BF16_FP8_B128_WARP_LAUNCH(8, 0, 0);  return;
        default: break;
    }

    int i = 0;
    for (; i + 7 < n; i += 8) {
        FASTLLM_BF16_FP8_B128_WARP_LAUNCH(8, i, i);
    }
    for (; i + 3 < n; i += 4) {
        FASTLLM_BF16_FP8_B128_WARP_LAUNCH(4, i, i);
    }
    for (; i + 1 < n; i += 2) {
        FASTLLM_BF16_FP8_B128_WARP_LAUNCH(2, i, i);
    }
    for (; i < n; i++) {
        FASTLLM_BF16_FP8_B128_WARP_LAUNCH(1, i, i);
    }
#undef FASTLLM_BF16_FP8_B128_WARP_LAUNCH
}

bool FastllmCudaBFloat16MatMulFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(weight, bias, k);

    __nv_bfloat16 *cudaBF16Bias = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *) weight.extraCudaHalfData[0];

    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

    size_t perRow = m + ((m - 1) / 128 + 1) * sizeof(float);

    if (n >= 32 && !FastllmCudaGraphIsCapturingFast()) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t wsBytes = 0;
        bool ownScratch = false;
        __nv_bfloat16 *cudaBF16Weight = (__nv_bfloat16 *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(__nv_bfloat16), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(__nv_bfloat16);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

        const size_t fp8BlockBytes = 128 + sizeof(float);
        const int blocksPerRow = m / 128;

        float h_alpha = exp2f(120.0), h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            FastllmCudaFP8E4M3BLOCK1282BF16Kernel <<< kc * blocksPerRow, 128 >>>(
                (uint8_t*)weight.cudaData + (size_t)kOff * blocksPerRow * fp8BlockBytes,
                cudaBF16Weight);

            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaBF16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaOutput + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));

            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error (BFloat16MatMulFP8E4M3Block128).\n");
                throw("cublas error");
                exit(0);
            }
        }

        if (cudaBF16Bias != nullptr) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBF16Bias, k);
        }

        FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    } else {
        LaunchFastllmGemmBF16FP8E4M3Block128(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBF16Bias, n, m, k, perRow);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaBFloat16MatMulFP8E4M3Block128ToFloat(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k) {
    if (input.dataType != fastllm::DataType::BFLOAT16 ||
        weight.dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 ||
        output.dataType != fastllm::DataType::FLOAT32 ||
        !bias.dims.empty() || m % 128 != 0) {
        return false;
    }

    __nv_bfloat16 *cudaInput =
        (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);
    const size_t perRow =
        m + ((m - 1) / 128 + 1) * sizeof(float);
    if (n >= 32 && !FastllmCudaGraphIsCapturingFast()) {
        // The warp kernel below is tuned for GEMV-sized batches.  NUMA hybrid
        // prefill deliberately keeps FP32 projection outputs for accuracy, so
        // use the same dequantize-plus-GEMM strategy as the BF16-output path
        // once enough rows are available to saturate cuBLAS.
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t workspaceBytes = 0;
        bool ownScratch = false;
        __nv_bfloat16 *cudaBF16Weight =
            (__nv_bfloat16*)FastllmBorrowDequantScratch(
                (size_t)k * m * sizeof(__nv_bfloat16),
                &workspaceBytes, &ownScratch);
        const size_t bytesPerRow =
            (size_t)m * sizeof(__nv_bfloat16);
        const int maxRowsPerChunk = (int)std::min<size_t>(
            (size_t)k,
            std::max<size_t>(1, workspaceBytes / bytesPerRow));
        const size_t fp8BlockBytes = 128 + sizeof(float);
        const int blocksPerRow = m / 128;

        float alpha = exp2f(120.0f);
        float beta = 0.0f;
        for (int rowOffset = 0; rowOffset < k;
             rowOffset += maxRowsPerChunk) {
            int rows = std::min(maxRowsPerChunk, k - rowOffset);
            FastllmCudaFP8E4M3BLOCK1282BF16Kernel
                <<<rows * blocksPerRow, 128>>>(
                    (uint8_t*)weight.cudaData +
                        (size_t)rowOffset * blocksPerRow * fp8BlockBytes,
                    cudaBF16Weight);
            cublasStatus_t status = cublasGemmEx(
                fastllmCublasHandle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                rows, n, m,
                &alpha,
                cudaBF16Weight, CUDA_R_16BF, m,
                cudaInput, CUDA_R_16BF, m,
                &beta,
                cudaOutput + rowOffset, CUDA_R_32F, k,
                CUBLAS_COMPUTE_32F,
                static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
            if (status != CUBLAS_STATUS_SUCCESS) {
                FastllmReleaseDequantScratch(
                    cudaBF16Weight, ownScratch);
                printf("Error: CUDA BF16 x packed FP8 FP32-output GEMM failed.\n");
                throw("cublas error");
            }
        }
        FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    } else {
        LaunchFastllmGemmBF16FP8E4M3Block128(
            cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
            nullptr, n, m, k, perRow);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaBFloat16MatMulFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (input.dataDevice == fastllm::DataDevice::CUDA && weight.dataDevice == fastllm::DataDevice::CUDA &&
        output.dataDevice == fastllm::DataDevice::CUDA && (bias.dims.empty() ||
        (bias.dataDevice == fastllm::DataDevice::CUDA && bias.dataType == fastllm::DataType::FLOAT32)) &&
        fastllm_native_prefill::Fp8BFloat16((const __nv_bfloat16 *)input.cudaData,
            (const uint8_t *)weight.cudaData, bias.dims.empty() ? nullptr : (const float *)bias.cudaData,
            (__nv_bfloat16 *)output.cudaData, n, k, m)) return true;
    FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(weight, bias, k);

    __nv_bfloat16 *cudaBF16Bias = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *) weight.extraCudaHalfData[0];
    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

#ifdef FASTLLM_ENABLE_DEEPGEMM_FP8_SM90
    if (FastllmCudaPerChannelW8A16(cudaInput, weight, cudaOutput, n, m, k)) {
        if (cudaBF16Bias) FastllmCudaBiasKernel<<<n, 256>>>(cudaOutput, cudaBF16Bias, k);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    __nv_bfloat16 *cudaBF16Weight = (__nv_bfloat16 *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(__nv_bfloat16), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(__nv_bfloat16);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    const size_t perRow = (size_t)m + sizeof(float);
    float h_alpha = 1.0f, h_beta = 0.0f;
    cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaFP8E4M3PERCHANNEL2BF16Kernel <<< kc, 128 >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * perRow, cudaBF16Weight, m);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaBF16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (BFloat16MatMulFP8E4M3PerChannel).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (cudaBF16Bias != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBF16Bias, k);
    }

    FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ==================== NVFP4_BLOCK_16 ====================

__device__ __forceinline__ float FastllmCudaNVFP4E2M1ToFloat(uint8_t v) {
    float value = 0.0f;
    switch (v & 0x7) {
        case 0: value = 0.0f; break;
        case 1: value = 0.5f; break;
        case 2: value = 1.0f; break;
        case 3: value = 1.5f; break;
        case 4: value = 2.0f; break;
        case 5: value = 3.0f; break;
        case 6: value = 4.0f; break;
        default: value = 6.0f; break;
    }
    return (v & 0x8) ? -value : value;
}

// Decode an inline E4M3 block scale without materializing an FP32 scale tensor.
// Match the CPU scale table, including subnormals and signed zero.
__device__ __forceinline__ float FastllmCudaNVFP4E4M3ScaleToFloat(uint8_t value) {
    const uint32_t exponent = (value >> 3) & 15;
    const uint32_t mantissa = value & 7;
    const float magnitude = exponent == 0 ? mantissa * 0.001953125f :
        __uint_as_float(((exponent + 120) << 23) | (mantissa << 20));
    return (value & 128) ? -magnitude : magnitude;
}

__device__ __forceinline__ float FastllmCudaNVFP4E8M0ToFloat(uint8_t v) {
    uint32_t bits = v == 0 ? 0x00400000u : ((uint32_t)v << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float FastllmCudaNVFP4MagicScale() {
    return __uint_as_float(253u << 23);
}

__device__ __forceinline__ float FastllmCudaNVFP4PseudoBFloat16ToFloat(uint8_t v) {
    uint32_t bits = ((uint32_t)(v & 0x8) << 28) | ((uint32_t)(v & 0x7) << 22);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float FastllmCudaNVFP4E8M0ToMagicScale(uint8_t v) {
    uint32_t exp = (uint32_t)v + 126u;
    exp = exp >= 255u ? 255u : exp;
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ float FastllmCudaNVFP4ValueToFloat(float value) {
    return value;
}

__device__ __forceinline__ float FastllmCudaNVFP4ValueToFloat(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float FastllmCudaNVFP4ValueToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T FastllmCudaNVFP4FloatToValue(float value);

template <>
__device__ __forceinline__ float FastllmCudaNVFP4FloatToValue<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ half FastllmCudaNVFP4FloatToValue<half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FastllmCudaNVFP4FloatToValue<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float FastllmCudaNVFP4Dot4(
        const float *input, int i, float w0, float w1, float w2, float w3) {
    const float4 values = *reinterpret_cast<const float4 *>(input + i);
    return values.x * w0 + values.y * w1 + values.z * w2 + values.w * w3;
}

__device__ __forceinline__ float FastllmCudaNVFP4Dot4(
        const half *input, int i, float w0, float w1, float w2, float w3) {
    union_half4 values;
    values.in = *reinterpret_cast<const uint2 *>(input + i);
    return __half2float(values.out[0]) * w0 + __half2float(values.out[1]) * w1
         + __half2float(values.out[2]) * w2 + __half2float(values.out[3]) * w3;
}

__device__ __forceinline__ float FastllmCudaNVFP4Dot4(
        const __nv_bfloat16 *input, int i, float w0, float w1, float w2, float w3) {
    union_bf16_4_fp8 values;
    values.in = *reinterpret_cast<const uint2 *>(input + i);
    return __bfloat162float(values.out[0]) * w0 + __bfloat162float(values.out[1]) * w1
         + __bfloat162float(values.out[2]) * w2 + __bfloat162float(values.out[3]) * w3;
}

template <typename BiasT>
__device__ __forceinline__ float FastllmCudaNVFP4BiasValue(BiasT *bias, int idx) {
    return bias == nullptr ? 0.0f : FastllmCudaNVFP4ValueToFloat(bias[idx]);
}

static inline bool FastllmCudaNVFP4UseGemv(int n) {
    return n < 32;
}

template <int THREAD_PER_BLOCK, int PART, typename InputT, typename OutputT, typename BiasT>
__global__ void FastllmGemvNVFP4Kernel1MultiRow(InputT *A, uint8_t *packedWeight, uint8_t *scaleBytes,
                                                OutputT *C, BiasT *bias,
                                                int m, int k, int blockK, int blockM,
                                                int packedM, int scaleMs) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    int row = blockIdx.x;

#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0.0f;

    const uint8_t *rowData = packedWeight + (size_t)row * packedM;
    const size_t scaleRowOffset = (size_t)(row / blockK) * scaleMs;
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int scaleCol = i / blockM;
        int remaining = min(4, m - i);
        if (remaining == 4 && (scaleCol == (i + 3) / blockM)) {
            uint8_t packed01 = rowData[i >> 1];
            uint8_t packed23 = rowData[(i + 2) >> 1];
            float w0 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 & 0xF);
            float w1 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 >> 4);
            float w2 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 & 0xF);
            float w3 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 >> 4);
            float scaleMagic = FastllmCudaNVFP4E8M0ToMagicScale(scaleBytes[scaleRowOffset + scaleCol]);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                const InputT *inputRow = A + (size_t)x * m;
                float blockSum = FastllmCudaNVFP4ValueToFloat(inputRow[i + 0]) * w0 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 1]) * w1 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 2]) * w2 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 3]) * w3;
                sdata[x][tid] += blockSum * scaleMagic;
            }
        } else {
            for (int j = 0; j < remaining; j++) {
                int col = i + j;
                uint8_t packed = rowData[col >> 1];
                uint8_t fp4 = (col & 1) ? (packed >> 4) : (packed & 0xF);
                float w = FastllmCudaNVFP4PseudoBFloat16ToFloat(fp4);
                float scaleMagic = FastllmCudaNVFP4E8M0ToMagicScale(scaleBytes[scaleRowOffset + col / blockM]);
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    sdata[x][tid] += FastllmCudaNVFP4ValueToFloat(A[(size_t)x * m + col]) * w * scaleMagic;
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
        float biasValue = FastllmCudaNVFP4BiasValue(bias, row);
#pragma unroll
        for (int x = 0; x < PART; x++) {
            C[row + (size_t)k * x] = FastllmCudaNVFP4FloatToValue<OutputT>(sdata[x][0] + biasValue);
        }
    }
}

template <int THREAD_PER_BLOCK, int PART, bool SCALE_E8M0,
          bool BLOCK32, bool PLANAR, bool COMPACT = false, typename InputT, typename OutputT, typename BiasT>
__device__ __forceinline__ void NVFP4MultiRowBody(InputT *A, uint8_t *B, OutputT *C,
                                                       BiasT *bias, int m, int k, int perRow, int row) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0.0f;

    const int blocks = (m + 15) / 16;
    const uint8_t *rowData = B + (PLANAR ? fastllm::NVFP4PlanarWeightOffset(row, blocks) : (size_t)row * perRow);
    const float globalScale = COMPACT ? *(const float*)rowData : 1.0f;
    if (COMPACT) rowData += sizeof(float);
    const float *rowScales = PLANAR ? (const float *)(B + fastllm::NVFP4PlanarScaleOffset(row, blocks)) : nullptr;
    const int blockSize = BLOCK32 ? 32 : 16;
    const int blockShift = BLOCK32 ? 5 : 4;
    const int scaleOffset = BLOCK32 ? 16 : 8;
    const int blockBytes = BLOCK32 ? 17 :
        ((SCALE_E8M0 || COMPACT) ? 9 : (8 + (int)sizeof(float)));
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        int block = i >> blockShift;
        int blockStart = block * blockSize;
        int blockEnd = min(blockStart + blockSize, m);
        const uint8_t *blockData = rowData + block * (PLANAR ? 8 : blockBytes);
        float scaleMagic = COMPACT ?
            (__fmul_rn(FastllmCudaNVFP4E4M3ScaleToFloat(blockData[8]), globalScale)) * FastllmCudaNVFP4MagicScale() : SCALE_E8M0 ? FastllmCudaNVFP4E8M0ToMagicScale(blockData[scaleOffset])
                                      : (PLANAR ? rowScales[block] : *(float*)(blockData + 8)) * FastllmCudaNVFP4MagicScale();
        int local = i - blockStart;
        int remaining = min(4, blockEnd - i);
        if (remaining == 4) {
            uint8_t packed01 = blockData[local >> 1];
            uint8_t packed23 = blockData[(local + 2) >> 1];
            float w0 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 & 0xF);
            float w1 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 >> 4);
            float w2 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 & 0xF);
            float w3 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 >> 4);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                const InputT *inputRow = A + (size_t)x * m;
                float blockSum = FastllmCudaNVFP4ValueToFloat(inputRow[i + 0]) * w0 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 1]) * w1 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 2]) * w2 +
                                 FastllmCudaNVFP4ValueToFloat(inputRow[i + 3]) * w3;
                sdata[x][tid] += blockSum * scaleMagic;
            }
        } else {
            for (int j = 0; j < remaining; j++) {
                int col = i + j;
                int offset = col - blockStart;
                uint8_t packed = blockData[offset >> 1];
                uint8_t fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xF);
                float w = FastllmCudaNVFP4PseudoBFloat16ToFloat(fp4);
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    sdata[x][tid] += FastllmCudaNVFP4ValueToFloat(A[(size_t)x * m + col]) * w * scaleMagic;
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
        float biasValue = FastllmCudaNVFP4BiasValue(bias, row);
#pragma unroll
        for (int x = 0; x < PART; x++) {
            C[row + (size_t)k * x] = FastllmCudaNVFP4FloatToValue<OutputT>(sdata[x][0] + biasValue);
        }
    }
}

template <int THREAD_PER_BLOCK, int PART, bool SCALE_E8M0,
          bool BLOCK32, bool PLANAR, bool COMPACT = false, typename InputT, typename OutputT, typename BiasT>
__global__ void FastllmGemvNVFP4Block16Kernel1MultiRow(InputT *A, uint8_t *B, OutputT *C,
                                                       BiasT *bias, int m, int k, int perRow) {
    NVFP4MultiRowBody<THREAD_PER_BLOCK, PART, SCALE_E8M0, BLOCK32, PLANAR, COMPACT>(
        A, B, C, bias, m, k, perRow, blockIdx.x);
}

struct NVFP4Siblings {
    uint8_t *weights[3];
    void *outputs[3];
    int columns[3];
};

template<class T> __global__ void NVFP4SiblingGemv(const T *input, NVFP4Siblings args, int width) {
    int col = blockIdx.x, part = 0;
    while (col >= args.columns[part]) col -= args.columns[part++];
    constexpr int tile = 8;
    const size_t first = size_t(blockIdx.y) * tile;
    fastllm::cuda_launch::DependencyStart();
    NVFP4MultiRowBody<64, tile, false, false, false>(
        const_cast<T *>(input) + first * width, args.weights[part], static_cast<T *>(args.outputs[part]) + first * args.columns[part],
        static_cast<T *>(nullptr), width, args.columns[part], width / 16 * 12, col);
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// One exact BF16 encoding per E2M1 nibble. Each lane feeds two K positions
// into MMA; the original FP32 scale is applied to each 16-element dot.
__device__ __forceinline__ unsigned NVFP4BfloatPair(unsigned byte) {
    const unsigned select = byte & 0x77;
    const unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, select);
    const unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, select);
    return __byte_perm(lo, hi, 0x5140) | ((byte & 8) << 12) | ((byte & 128) << 24);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float NVFP4WindowPartial(const uint8_t *w, size_t rowBytes, const unsigned *x,
                                                     int sliceBlocks, float (&partial)[8][8][16]) {
    constexpr int warps = 8;
    const int warp = threadIdx.x / 32, group = (threadIdx.x % 32) / 4, pair = threadIdx.x % 4;
    float sum[4]{};
    for (int k = warp; k < sliceBlocks; k += warps) {
        const auto *a = w + k * 12;
        const auto *b = a + 8 * rowBytes;
        const unsigned a0 = NVFP4BfloatPair(a[pair]), a1 = NVFP4BfloatPair(b[pair]);
        const unsigned a2 = NVFP4BfloatPair(a[pair + 4]), a3 = NVFP4BfloatPair(b[pair + 4]);
        float dot[4];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(dot[0]), "=f"(dot[1]), "=f"(dot[2]), "=f"(dot[3])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(x[k*8+pair]),"r"(x[k*8+pair+4]),"f"(0.f));
        const float s0 = *reinterpret_cast<const float *>(a + 8), s1 = *reinterpret_cast<const float *>(b + 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = fmaf(dot[j], j < 2 ? s0 : s1, sum[j]);
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][pair*2 + j%2][group + (j/2)*8] = sum[j];
    __syncthreads();
    const int item = threadIdx.x;
    if (item < 128) {
        float value = partial[0][item/16][item%16];
#pragma unroll
        for (int i = 1; i < warps; ++i) value += partial[i][item/16][item%16];
        return value;
    }
    return 0.f;
}
#endif

__global__ void NVFP4SiblingWindowMma(const __nv_bfloat16 *input, NVFP4Siblings args, int width) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warps = 8;
    int firstCol = blockIdx.x * 16, part = 0;
    while (firstCol >= args.columns[part]) firstCol -= args.columns[part++];
    const int group = (threadIdx.x % 32) / 4, blocks = width / 16;
    const size_t rowBytes = size_t(blocks) * 12;
    const auto *w = args.weights[part] + (firstCol + group) * rowBytes;
    const auto *x = reinterpret_cast<const unsigned *>(input + (size_t(blockIdx.y) * 8 + group) * width);
    fastllm::cuda_launch::DependencyStart();
    __shared__ float partial[warps][8][16];
    const float value = NVFP4WindowPartial(w, rowBytes, x, blocks, partial);
    const int item = threadIdx.x;
    if (item < 128) {
        static_cast<__nv_bfloat16 *>(args.outputs[part])[(size_t(blockIdx.y)*8+item/16)*args.columns[part]
                                                          + firstCol + item%16] = __float2bfloat16_rn(value);
    }
#endif
}
#if CUDART_VERSION >= 12000
// Cluster-local split K keeps FP32 partials on chip and writes BF16 only once.
// Only immutable weight blocks can be copied before the PDL dependency resolves.
__global__ void NVFP4WindowSplitK(const __nv_bfloat16 *input, const uint8_t *weight, __nv_bfloat16 *output,
                                 int width, int columns, int splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    const auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank(), firstCol = blockIdx.x / splits * 16;
    const int units = width / 64;
    const int begin = units * rank / splits, end = units * (rank + 1) / splits;
    const int vectors = (end - begin) * 3, pitch = vectors + 1;
    extern __shared__ uint4 packed[];
    const uint4 *source = reinterpret_cast<const uint4 *>(weight) + size_t(firstCol) * units * 3 + begin * 3;
    for (int i = threadIdx.x; i < 16 * vectors; i += blockDim.x) {
        const int row = i / vectors, col = i % vectors;
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(packed + row * pitch + col));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst), "l"(source + size_t(row) * units * 3 + col) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    fastllm::cuda_launch::DependencyStart();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int group = (threadIdx.x % 32) / 4;
    const auto *x = reinterpret_cast<const unsigned *>(input + (size_t(blockIdx.y) * 8 + group) * width + begin * 64);
    __shared__ float partial[8][8][16];
    __shared__ float tile[128];
    const float value = NVFP4WindowPartial(reinterpret_cast<const uint8_t *>(packed + group * pitch),
                                           pitch * sizeof(uint4), x, (end - begin) * 4, partial);
    const int item = threadIdx.x;
    if (item < 128) tile[item] = value;
    cluster.sync();
    if (rank == 0 && item < 128) {
        float total = value;
        for (int other = 1; other < splits; ++other) total += *cluster.map_shared_rank(tile + item, other);
        output[(size_t(blockIdx.y) * 8 + item / 16) * columns + firstCol + item % 16] = __float2bfloat16_rn(total);
    }
    // A peer may still be reading this CTA's shared memory.
    cluster.sync();
#endif
}

static bool TryNVFP4WindowSplitK(const __nv_bfloat16 *input, const NVFP4Siblings &args, int rows, int width) {
    const int columns = args.columns[0];
    if (width % 64 || width / 2 < columns || reinterpret_cast<uintptr_t>(args.weights[0]) % alignof(uint4))
        return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int lastDevice = -1, sms = 0;
    if (lastDevice != device) {
        cudaFuncAttributes image{};
        int cluster = 0;
        sms = 0;
        if (cudaFuncGetAttributes(&image, NVFP4WindowSplitK) == cudaSuccess && image.ptxVersion >= 90 &&
            image.binaryVersion >= 90 && cudaDeviceGetAttribute(&cluster, cudaDevAttrClusterLaunch, device) == cudaSuccess &&
            cluster) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        lastDevice = device;
    }
    const int tiles = columns / 16 * (rows / 8);
    int splits = 1;
    while (splits < 4 && tiles * splits < 4 * sms && width / (2 * splits) >= 512) splits *= 2;
    if (splits < 2) return false;
    const size_t shared = 16 * sizeof(uint4) * (3 * ((width / 64 + splits - 1) / splits) + 1);
    if (shared + (8 + 1) * 128 * sizeof(float) > 48 * 1024) return false;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(columns / 16 * splits, rows / 8);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = cudaStreamPerThread;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {static_cast<unsigned>(splits), 1, 1};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    // The maximum cluster size may be smaller on a partitioned device.
    int maxCluster = 0;
    if (cudaOccupancyMaxPotentialClusterSize(&maxCluster, NVFP4WindowSplitK, &cfg) != cudaSuccess ||
        maxCluster < splits) return false;
    if (cudaLaunchKernelEx(&cfg, NVFP4WindowSplitK, input, static_cast<const uint8_t *>(args.weights[0]),
                           static_cast<__nv_bfloat16 *>(args.outputs[0]), width, columns, splits) != cudaSuccess)
        throw std::runtime_error("NVFP4 split-K window launch failed");
    return true;
}
#endif
#endif

bool FastllmCudaNVFP4SiblingProjections(const void *input, bool bf16, int rows, int width,
                                        const fastllm::Data *const *weights, void *const *outputs, int count) {
    if (!FastllmCudaNVFP4UseGemv(rows) || rows <= 0 || rows % 8 || width <= 0 || width % 16 ||
        count < 1 || count > 3) return false;
    NVFP4Siblings args{};
    int columns = 0;
    for (int i = 0; i < count; ++i) {
        const auto &w = *weights[i];
        if (w.dataType != fastllm::NVFP4_BLOCK_16 || !w.cudaData || w.IsRepacked || w.dims.size() != 2 ||
            w.dims[1] != width || w.dims[0] <= 0 || !outputs[i]) return false;
        args.weights[i] = static_cast<uint8_t *>(w.cudaData);
        args.outputs[i] = outputs[i];
        columns += args.columns[i] = w.dims[0];
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (bf16 && !(args.columns[0] % 16 || args.columns[1] % 16 || args.columns[2] % 16) &&
        FastllmCudaRuntimeArch() >= 80) {
        cudaFuncAttributes image{};
        if (cudaFuncGetAttributes(&image, NVFP4SiblingWindowMma) == cudaSuccess && image.binaryVersion >= 80 &&
            image.ptxVersion >= 80) {
#if CUDART_VERSION >= 12000
            if (count == 1 && TryNVFP4WindowSplitK(static_cast<const __nv_bfloat16 *>(input), args, rows, width))
                return true;
#endif
            if (!fastllm::cuda_launch::Launch<NVFP4SiblingWindowMma>(dim3(columns / 16, rows / 8), 256, 0,
                    cudaStreamPerThread, static_cast<const __nv_bfloat16 *>(input), args, width))
                throw std::runtime_error("NVFP4 window MMA launch failed");
            return true;
        }
    }
#endif
    auto run = [&](auto typed) {
        using T = std::remove_const_t<std::remove_pointer_t<decltype(typed)>>;
        return fastllm::cuda_launch::Launch<NVFP4SiblingGemv<T>>(dim3(columns, rows / 8), 64, 0,
                                                                 cudaStreamPerThread, typed, args, width);
    };
    if (!(bf16 ? run(static_cast<const __nv_bfloat16 *>(input)) : run(static_cast<const half *>(input))))
        throw std::runtime_error("NVFP4 sibling projection launch failed");
    return true;
}

// Float-scale NVFP4 stores each 16-weight block as 8 packed bytes followed by one
// float scale. Four neighboring threads consume exactly that block. Let three of
// them load one consecutive uint32 each and exchange the words within the 4-lane
// group. This turns three strided warp loads into one fully coalesced 12-byte/block
// load and keeps the dot accumulator in a register until reduction.
template <int THREAD_PER_BLOCK, bool PLANAR, bool COMPACT, int ROWS = 1, int WIDTH = 0, typename InputT, typename OutputT, typename BiasT>
__global__ void FastllmGemvNVFP4Block16Kernel1Coalesced(
        const InputT * __restrict__ A, const uint8_t * __restrict__ B,
        OutputT * __restrict__ C, const BiasT * __restrict__ bias,
        int m, int k, int perRow) {
    static_assert(THREAD_PER_BLOCK >= 32 && THREAD_PER_BLOCK % 32 == 0,
                  "NVFP4 coalesced GEMV requires whole warps");
    constexpr int WARP_COUNT = THREAD_PER_BLOCK / 32;
    __shared__ float warpSums[ROWS][WARP_COUNT];
    const unsigned int tid = threadIdx.x;
    const int laneId = tid & 31;
    const int warpId = tid >> 5;
    const int laneInGroup = laneId & 3;
    const int groupBaseLane = laneId & ~3;
    const int row = blockIdx.x;
    if constexpr (WIDTH) m = WIDTH;
    const int blocks = (m + 15) / 16;
    const uint8_t *rowData = B + (PLANAR ? fastllm::NVFP4PlanarWeightOffset(row, blocks) : (size_t)row * perRow);
    const float *rowScales = PLANAR ? (const float *)(B + fastllm::NVFP4PlanarScaleOffset(row, blocks)) : nullptr;
    const float globalScale = COMPACT ? *(const float *)rowData : 1.0f;
    if (COMPACT) rowData += sizeof(float);
    float acc[ROWS] = {};

    // Specializing the two common projection widths lets ptxas pipeline the
    // independent block-scale loads without changing a lane's accumulation.
    #pragma unroll
    for (int i = tid * 4; i < m; i += THREAD_PER_BLOCK * 4) {
        const uint8_t *blockData = rowData +
            (size_t)(i >> 4) * (COMPACT ? 9 : (PLANAR ? 8 : 12));
        uint16_t packed4;
        float blockScale;
        if constexpr (COMPACT) {
            // Nine-byte blocks can be unaligned. Preserve the expanded
            // kernel's dot products, thread count, and reduction order.
            packed4 = uint16_t(blockData[laneInGroup * 2]) |
                      (uint16_t(blockData[laneInGroup * 2 + 1]) << 8);
            const uint8_t scale = blockData[8];
            float value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(USE_ROCM)
            if constexpr (WIDTH) {
                uint32_t halfs;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halfs) : "h"((uint16_t)scale));
                // The legacy inline scale decoder assigns magnitude 480 to
                // the reserved E4M3 code. Retain it for older packed files.
                value = (scale & 127) == 127 ? (scale & 128 ? -480.f : 480.f)
                                             : __half2float(__ushort_as_half(halfs & 65535));
            } else
#endif
                value = FastllmCudaNVFP4E4M3ScaleToFloat(scale);
            blockScale = __fmul_rn(value, globalScale);
        } else {
            const uint32_t loaded = PLANAR && laneInGroup == 2
                    ? __float_as_uint(rowScales[i >> 4])
                    : (laneInGroup < (PLANAR ? 2 : 3)
                        ? *(const uint32_t *)(blockData + laneInGroup * 4) : 0u);
            const unsigned int mask = __activemask();
            const uint32_t weightWord0 = __shfl_sync(mask, loaded, groupBaseLane);
            const uint32_t weightWord1 = __shfl_sync(mask, loaded, groupBaseLane + 1);
            const uint32_t scaleWord = __shfl_sync(mask, loaded, groupBaseLane + 2);
            packed4 = laneInGroup < 2
                    ? (uint16_t)(weightWord0 >> (laneInGroup * 16))
                    : (uint16_t)(weightWord1 >> ((laneInGroup - 2) * 16));
            blockScale = __uint_as_float(scaleWord);
        }

        const uint8_t packed01 = packed4 & 0xFF;
        const uint8_t packed23 = packed4 >> 8;
        const float w0 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 & 0xF);
        const float w1 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed01 >> 4);
        const float w2 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 & 0xF);
        const float w3 = FastllmCudaNVFP4PseudoBFloat16ToFloat(packed23 >> 4);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float dot = FastllmCudaNVFP4Dot4(A + r * m, i, w0, w1, w2, w3);
            acc[r] += dot * (blockScale * FastllmCudaNVFP4MagicScale());
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            acc[r] += __shfl_down_sync(0xffffffff, acc[r], offset);
        if (laneId == 0) warpSums[r][warpId] = acc[r];
    }
    __syncthreads();
    if (warpId == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float sum = laneId < WARP_COUNT ? warpSums[r][laneId] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (laneId == 0)
                C[r * k + row] = FastllmCudaNVFP4FloatToValue<OutputT>(
                    sum + FastllmCudaNVFP4BiasValue((BiasT *)bias, row));
        }
    }
}

// Four FP4 values for one lane and the original row/block scale product.
__device__ __forceinline__ float FastllmCompactDecodeBlock4(const uint8_t *block, int lane,
        float global, float (&weights)[4]) {
    const int byte = (lane & 3) * 2;
    const unsigned packed = block[byte] | (unsigned(block[byte + 1]) << 8);
    #pragma unroll
    for (int d = 0; d < 4; ++d)
        weights[d] = FastllmCudaNVFP4PseudoBFloat16ToFloat((packed >> (4 * d)) & 15);
    const uint8_t raw = block[8];
    float scale;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(USE_ROCM)
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"((uint16_t)raw));
    scale = (raw & 127) == 127 ? (raw & 128 ? -480.f : 480.f)
                                : __half2float(__ushort_as_half(halves & 65535));
#else
    scale = FastllmCudaNVFP4E4M3ScaleToFloat(raw);
#endif
    return __fmul_rn(scale, global) * FastllmCudaNVFP4MagicScale();
}

// Each warp uses the original four-weight FP32 dot products and reduction order.
// Tile in blocks of 4096 columns to keep the scale and nibble loads independent.
template<int WIDTH, int ROWS, int OUTPUT_ROWS>
__global__ void FastllmCompactVerifyGemv(const __nv_bfloat16 *__restrict__ input,
        const uint8_t *__restrict__ weights, __nv_bfloat16 *__restrict__ output,
        const __nv_bfloat16 *bias, int channels) {
    constexpr int threads = 128, pitch = sizeof(float) + WIDTH / 16 * 9;
    int lane = threadIdx.x % threads, group = threadIdx.x / threads;
    int row = blockIdx.x * OUTPUT_ROWS + group;
    const uint8_t *base = weights + size_t(row) * pitch;
    const float global = *reinterpret_cast<const float*>(base);
    float sums[ROWS] = {};
    #pragma unroll
    for (int panel = 0; panel < WIDTH / 4096; ++panel) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int col = panel * 4096 + t * 512 + lane * 4;
            const uint8_t *block = base + 4 + (col / 16) * 9;
            float w[4];
            const float multiplier = FastllmCompactDecodeBlock4(block, lane, global, w);
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float dot = FastllmCudaNVFP4Dot4(input + r * WIDTH, col, w[0], w[1], w[2], w[3]);
                sums[r] = __fmaf_rn(dot, multiplier, sums[r]);
            }
        }
    }
    __shared__ float partial[OUTPUT_ROWS][ROWS][4];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset; offset /= 2)
            sums[r] += __shfl_down_sync(0xffffffff, sums[r], offset);
        if ((lane & 31) == 0) partial[group][r][lane / 32] = sums[r];
    }
    __syncthreads();
    if (lane < ROWS) {
        const float *w = partial[group][lane];
        output[lane * channels + row] = __float2bfloat16_rn(
            (w[0] + w[2]) + (w[1] + w[3]) + (bias ? float(bias[row]) : 0.f));
    }
}

// An activation row is shared across several output channels in registers.
// Each of the 128 lanes retains the single-request four-column dot and sum.
template<int WIDTH, int ROWS, int CHANNELS>
__global__ void FastllmCompactBatchGemv(const __nv_bfloat16 *__restrict__ input,
        const uint8_t *__restrict__ weights, __nv_bfloat16 *__restrict__ output,
        const __nv_bfloat16 *bias, int outputs) {
    constexpr int pitch = sizeof(float) + WIDTH / 16 * 9;
    int lane = threadIdx.x;
    int first = blockIdx.x * CHANNELS;
    float global[CHANNELS], sums[CHANNELS][ROWS] = {};
    #pragma unroll
    for (int c = 0; c < CHANNELS; ++c)
        global[c] = *reinterpret_cast<const float*>(weights + size_t(first + c) * pitch);
    #pragma unroll 8
    for (int col = lane * 4; col < WIDTH; col += 512) {
        float values[CHANNELS][4], scales[CHANNELS];
        #pragma unroll
        for (int c = 0; c < CHANNELS; ++c) {
            const uint8_t *block = weights + size_t(first + c) * pitch + 4 + (col / 16) * 9;
            scales[c] = FastllmCompactDecodeBlock4(block, lane, global[c], values[c]);
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            union_bf16_4_fp8 x;
            x.in = *reinterpret_cast<const uint2*>(input + r * WIDTH + col);
            #pragma unroll
            for (int c = 0; c < CHANNELS; ++c) {
                const float *w = values[c];
                float dot = float(x.out[0]) * w[0] + float(x.out[1]) * w[1]
                          + float(x.out[2]) * w[2] + float(x.out[3]) * w[3];
                sums[c][r] = __fmaf_rn(dot, scales[c], sums[c][r]);
            }
        }
    }
    __shared__ float partial[CHANNELS][ROWS][4];
    #pragma unroll
    for (int c = 0; c < CHANNELS; ++c) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int offset = 16; offset; offset /= 2)
                sums[c][r] += __shfl_down_sync(0xffffffff, sums[c][r], offset);
            if ((lane & 31) == 0) partial[c][r][lane / 32] = sums[c][r];
        }
    }
    __syncthreads();
    if (lane < CHANNELS * ROWS) {
        int c = lane / ROWS, r = lane % ROWS;
        const float *v = partial[c][r];
        output[r * outputs + first + c] = __float2bfloat16_rn(
            (v[0] + v[2]) + (v[1] + v[3]) + (bias ? float(bias[first + c]) : 0.f));
    }
}

template <int ROWS, typename T, typename O, typename B>
static void LaunchCompactVerify(T *input, uint8_t *weight, O *output, B *bias,
                                int m, int k, int perRow, int threads) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if (m == 4096) {
            FastllmCompactVerifyGemv<4096, ROWS, 1><<<k, 128>>>(input, weight, output, bias, k);
            return;
        }
        if (m == 12288) {
            if (k % 2 == 0) {
                FastllmCompactVerifyGemv<12288, ROWS, 2><<<k / 2, 256>>>(input, weight, output, bias, k);
            } else {
                FastllmGemvNVFP4Block16Kernel1Coalesced<128, false, true, ROWS, 12288><<<k, 128>>>(
                    input, weight, output, bias, m, k, perRow);
            }
            return;
        }
    }
    if (threads == 128)
        FastllmGemvNVFP4Block16Kernel1Coalesced<128, false, true, ROWS><<<k, 128>>>(
            input, weight, output, bias, m, k, perRow);
    else
        FastllmGemvNVFP4Block16Kernel1Coalesced<64, false, true, ROWS><<<k, 64>>>(
            input, weight, output, bias, m, k, perRow);
}

static inline int FastllmCudaNVFP4Block16ThreadsPerRow(int m) {
    return m >= 4096 ? 128 : 64;
}

template <typename InputT, typename OutputT, typename BiasT>
static void LaunchFastllmGemmNVFP4(InputT *input, uint8_t *packedWeight, uint8_t *scaleBytes,
                                   OutputT *output, BiasT *bias,
                                   int n, int m, int k, int blockK, int blockM,
                                   int packedM, int scaleMs) {
#define FASTLLM_LAUNCH_NVFP4_GEMV(PART, IN, OUT) \
    FastllmGemvNVFP4Kernel1MultiRow<64, PART> <<< k, 64 >>>(IN, packedWeight, scaleBytes, OUT, bias, m, k, blockK, blockM, packedM, scaleMs)
    if (n == 1) {
        FASTLLM_LAUNCH_NVFP4_GEMV(1, input, output);
    } else if (n == 2) {
        FASTLLM_LAUNCH_NVFP4_GEMV(2, input, output);
    } else if (n == 3) {
        FASTLLM_LAUNCH_NVFP4_GEMV(3, input, output);
    } else if (n == 4) {
        FASTLLM_LAUNCH_NVFP4_GEMV(4, input, output);
    } else if (n == 5) {
        FASTLLM_LAUNCH_NVFP4_GEMV(5, input, output);
    } else if (n == 6) {
        FASTLLM_LAUNCH_NVFP4_GEMV(6, input, output);
    } else if (n == 7) {
        FASTLLM_LAUNCH_NVFP4_GEMV(7, input, output);
    } else if (n == 8) {
        FASTLLM_LAUNCH_NVFP4_GEMV(8, input, output);
    } else if (n == 9) {
        FASTLLM_LAUNCH_NVFP4_GEMV(9, input, output);
    } else if (n == 10) {
        FASTLLM_LAUNCH_NVFP4_GEMV(10, input, output);
    } else if (n == 11) {
        FASTLLM_LAUNCH_NVFP4_GEMV(11, input, output);
    } else if (n == 12) {
        FASTLLM_LAUNCH_NVFP4_GEMV(12, input, output);
    } else if (n == 13) {
        FASTLLM_LAUNCH_NVFP4_GEMV(13, input, output);
    } else if (n == 14) {
        FASTLLM_LAUNCH_NVFP4_GEMV(14, input, output);
    } else if (n == 15) {
        FASTLLM_LAUNCH_NVFP4_GEMV(15, input, output);
    } else {
        int i = 0;
        for (; i + 15 < n; i += 16) {
            FASTLLM_LAUNCH_NVFP4_GEMV(16, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i + 7 < n; i += 8) {
            FASTLLM_LAUNCH_NVFP4_GEMV(8, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i + 3 < n; i += 4) {
            FASTLLM_LAUNCH_NVFP4_GEMV(4, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i < n; i++) {
            FASTLLM_LAUNCH_NVFP4_GEMV(1, input + (size_t)i * m, output + (size_t)i * k);
        }
    }
#undef FASTLLM_LAUNCH_NVFP4_GEMV
}

template <bool SCALE_E8M0, bool BLOCK32 = false, bool PLANAR = false, bool COMPACT = false,
          typename InputT, typename OutputT, typename BiasT>
static void LaunchFastllmGemmNVFP4Block16(InputT *input, uint8_t *weight, OutputT *output,
                                          BiasT *bias, int n, int m, int k, int perRow) {
    if constexpr (COMPACT && !PLANAR && !SCALE_E8M0 && !BLOCK32) {
        if ((m & 15) == 0 && (n == 2 || n == 3)) {
            int threads = FastllmCudaNVFP4Block16ThreadsPerRow(m);
            if (n == 2) LaunchCompactVerify<2>(input, weight, output, bias, m, k, perRow, threads);
            else LaunchCompactVerify<3>(input, weight, output, bias, m, k, perRow, threads);
            return;
        }
    }
    if (n == 1) {
        const int threads = FastllmCudaNVFP4Block16ThreadsPerRow(m);
        if (!SCALE_E8M0 && (m & 15) == 0) {
            if (threads == 128) {
                FastllmGemvNVFP4Block16Kernel1Coalesced<128, PLANAR, COMPACT> <<< k, 128 >>>(
                        input, weight, output, bias, m, k, perRow);
            } else {
                FastllmGemvNVFP4Block16Kernel1Coalesced<64, PLANAR, COMPACT> <<< k, 64 >>>(
                        input, weight, output, bias, m, k, perRow);
            }
            return;
        }
        FastllmGemvNVFP4Block16Kernel1MultiRow<64, 1, SCALE_E8M0, BLOCK32, PLANAR, COMPACT> <<< k, 64 >>>(
                input, weight, output, bias, m, k, perRow);
        return;
    }
#define FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(PART, IN, OUT) \
    FastllmGemvNVFP4Block16Kernel1MultiRow<64, PART, SCALE_E8M0, BLOCK32, PLANAR, COMPACT> <<< k, 64 >>>(IN, weight, OUT, bias, m, k, perRow)
    if (n == 2) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(2, input, output);
    } else if (n == 3) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(3, input, output);
    } else if (n == 4) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(4, input, output);
    } else if (n == 5) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(5, input, output);
    } else if (n == 6) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(6, input, output);
    } else if (n == 7) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(7, input, output);
    } else if (n == 8) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(8, input, output);
    } else if (n == 9) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(9, input, output);
    } else if (n == 10) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(10, input, output);
    } else if (n == 11) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(11, input, output);
    } else if (n == 12) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(12, input, output);
    } else if (n == 13) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(13, input, output);
    } else if (n == 14) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(14, input, output);
    } else if (n == 15) {
        FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(15, input, output);
    } else {
        int i = 0;
        for (; i + 15 < n; i += 16) {
            FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(16, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i + 7 < n; i += 8) {
            FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(8, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i + 3 < n; i += 4) {
            FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(4, input + (size_t)i * m, output + (size_t)i * k);
        }
        for (; i < n; i++) {
            FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV(1, input + (size_t)i * m, output + (size_t)i * k);
        }
    }
#undef FASTLLM_LAUNCH_NVFP4_BLOCK16_GEMV
}

template <typename InputT, typename OutputT, typename BiasT>
static void LaunchFastllmGemmNVFP4Block16Layout(InputT *input, uint8_t *weight, OutputT *output,
        BiasT *bias, int n, int m, int k, int perRow, bool planar, bool compactScales) {
    if (compactScales) {
        LaunchFastllmGemmNVFP4Block16<false, false, false, true>(input, weight, output, bias, n, m, k, perRow);
    } else if (planar) {
        LaunchFastllmGemmNVFP4Block16<false, false, true>(input, weight, output, bias, n, m, k, perRow);
    } else {
        LaunchFastllmGemmNVFP4Block16<false>(input, weight, output, bias, n, m, k, perRow);
    }
}

__global__ void FastllmCudaNVFP42HalfKernel(uint8_t *packedWeight, uint8_t *scaleBytes,
                                            half *out, int rowOffset, int m,
                                            int blockK, int blockM, int packedM, int scaleMs) {
    int row = blockIdx.x;
    int globalRow = rowOffset + row;
    int tid = threadIdx.x;
    uint8_t *rowData = packedWeight + (size_t)row * packedM;
    half *rowOut = out + (size_t)row * m;
    for (int i = tid; i < m; i += blockDim.x) {
        size_t scaleIdx = (size_t)(globalRow / blockK) * scaleMs + i / blockM;
        float scale = FastllmCudaNVFP4E8M0ToFloat(scaleBytes[scaleIdx]);
        uint8_t packed = rowData[i >> 1];
        uint8_t fp4 = (i & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2half_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

__global__ void FastllmCudaNVFP42BFloat16Kernel(uint8_t *packedWeight, uint8_t *scaleBytes,
                                                __nv_bfloat16 *out, int rowOffset, int m,
                                                int blockK, int blockM, int packedM, int scaleMs) {
    int row = blockIdx.x;
    int globalRow = rowOffset + row;
    int tid = threadIdx.x;
    uint8_t *rowData = packedWeight + (size_t)row * packedM;
    __nv_bfloat16 *rowOut = out + (size_t)row * m;
    for (int i = tid; i < m; i += blockDim.x) {
        size_t scaleIdx = (size_t)(globalRow / blockK) * scaleMs + i / blockM;
        float scale = FastllmCudaNVFP4E8M0ToFloat(scaleBytes[scaleIdx]);
        uint8_t packed = rowData[i >> 1];
        uint8_t fp4 = (i & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2bfloat16_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

static inline bool FastllmCudaNVFP4CheckCompact(const fastllm::Data &weight, int m, int k) {
    if (!weight.scales.empty() || weight.blockK <= 0 || weight.blockM <= 0 || weight.dims.size() != 2) {
        printf("Error: compact NVFP4 weight metadata is invalid.\n");
        return false;
    }
    size_t expectBytes = fastllm::GetNVFP4StorageBytes(k, m, weight.blockK, weight.blockM);
    if (weight.expansionBytes < expectBytes) {
        printf("Error: compact NVFP4 weight bytes mismatch.\n");
        return false;
    }
    return true;
}

bool FastllmCudaMatMulFloatNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (!FastllmCudaNVFP4CheckCompact(weight, m, k)) {
        throw("compact nvfp4 error");
        exit(0);
    }
    FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    int packedM = (m + 1) / 2;
    int scaleMs = (m - 1) / weight.blockM + 1;
    uint8_t *packedWeight = (uint8_t*)weight.cudaData;
    uint8_t *scaleBytes = packedWeight + fastllm::GetNVFP4WeightBytes(k, m);
    if (FastllmCudaNVFP4UseGemv(n)) {
        float *cudaBias = bias.dims.size() == 0 ? nullptr : cudaBiasData;
        LaunchFastllmGemmNVFP4(cudaInput, packedWeight, scaleBytes, cudaOutput, cudaBias,
                               n, m, k, weight.blockK, weight.blockM, packedM, scaleMs);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    half *cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
    half *cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    int len = n * m;
    int threadPerBlock = std::min(256, len);
    FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaInput, cudaFp16Input, len);

    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta = __float2half_rn(0.0f);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP42HalfKernel <<< kc, dequantThreads >>>(
            packedWeight + (size_t)kOff * packedM, scaleBytes, cudaFp16Weight,
            kOff, m, weight.blockK, weight.blockM, packedM, scaleMs);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp16Output + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (MatMulFloatNVFP4).\n");
            throw("cublas error");
            exit(0);
        }
    }

    len = n * k;
    threadPerBlock = std::min(256, len);
    FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput, len);
    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmCudaFree(cudaFp16Input);
    FastllmCudaFree(cudaFp16Output);
    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaHalfMatMulFloatNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (!FastllmCudaNVFP4CheckCompact(weight, m, k)) {
        throw("compact nvfp4 error");
        exit(0);
    }
    FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(weight, bias, k);

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    int packedM = (m + 1) / 2;
    int scaleMs = (m - 1) / weight.blockM + 1;
    uint8_t *packedWeight = (uint8_t*)weight.cudaData;
    uint8_t *scaleBytes = packedWeight + fastllm::GetNVFP4WeightBytes(k, m);
    if (FastllmCudaNVFP4UseGemv(n)) {
        LaunchFastllmGemmNVFP4(cudaInput, packedWeight, scaleBytes, cudaOutput, cudaBiasData,
                               n, m, k, weight.blockK, weight.blockM, packedM, scaleMs);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta = __float2half_rn(0.0f);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP42HalfKernel <<< kc, dequantThreads >>>(
            packedWeight + (size_t)kOff * packedM, scaleBytes, cudaFp16Weight,
            kOff, m, weight.blockK, weight.blockM, packedM, scaleMs);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (HalfMatMulFloatNVFP4).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaBFloat16MatMulNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (!FastllmCudaNVFP4CheckCompact(weight, m, k)) {
        throw("compact nvfp4 error");
        exit(0);
    }
    FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(weight, bias, k);

    __nv_bfloat16 *cudaBiasData = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *) weight.extraCudaHalfData[0];
    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

    int packedM = (m + 1) / 2;
    int scaleMs = (m - 1) / weight.blockM + 1;
    uint8_t *packedWeight = (uint8_t*)weight.cudaData;
    uint8_t *scaleBytes = packedWeight + fastllm::GetNVFP4WeightBytes(k, m);
    if (FastllmCudaNVFP4UseGemv(n)) {
        LaunchFastllmGemmNVFP4(cudaInput, packedWeight, scaleBytes, cudaOutput, cudaBiasData,
                               n, m, k, weight.blockK, weight.blockM, packedM, scaleMs);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    __nv_bfloat16 *cudaBF16Weight = (__nv_bfloat16 *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(__nv_bfloat16), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(__nv_bfloat16);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    float h_alpha = 1.0f, h_beta = 0.0f;
    cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP42BFloat16Kernel <<< kc, dequantThreads >>>(
            packedWeight + (size_t)kOff * packedM, scaleBytes, cudaBF16Weight,
            kOff, m, weight.blockK, weight.blockM, packedM, scaleMs);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaBF16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (BFloat16MatMulNVFP4).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

__global__ void FastllmCudaNVFP4Block162HalfKernel(uint8_t *a, half *b, int m, int perRow, int rowStart, bool planar, bool compactScales) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const int blocks = (m + 15) / 16;
    const int sourceRow = rowStart + row;
    uint8_t *rowData = a + (planar ? fastllm::NVFP4PlanarWeightOffset(sourceRow, blocks) : (size_t)sourceRow * perRow);
    const float globalScale = compactScales ? *(const float*)rowData : 1.0f;
    if (compactScales) rowData += sizeof(float);
    const float *rowScales = planar ? (const float *)(a + fastllm::NVFP4PlanarScaleOffset(sourceRow, blocks)) : nullptr;
    half *rowOut = b + (size_t)row * m;
    for (int i = tid; i < m; i += blockDim.x) {
        int block = i >> 4;
        int offset = i & 15;
        uint8_t *blockData = rowData + block * (compactScales ? 9 : (planar ? 8 : (8 + sizeof(float))));
        float scale = compactScales ? __fmul_rn(FastllmCudaNVFP4E4M3ScaleToFloat(blockData[8]), globalScale) : planar ? rowScales[block] : *(float*)(blockData + 8);
        uint8_t packed = blockData[offset >> 1];
        uint8_t fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2half_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

__global__ void FastllmCudaNVFP4Block162BFloat16Kernel(uint8_t *a, __nv_bfloat16 *b, int m, int perRow, int rowStart, bool planar, bool compactScales, bool lateScale, float *tensorScales) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const int blocks = (m + 15) / 16;
    const int sourceRow = rowStart + row;
    uint8_t *rowData = a + (planar ? fastllm::NVFP4PlanarWeightOffset(sourceRow, blocks) : (size_t)sourceRow * perRow);
    float tensorScale = 1.0f;
    if (compactScales) {
        const float header = *reinterpret_cast<const float *>(rowData);
        if (!lateScale) tensorScale = header;
        else if (tensorScales != nullptr && tid == 0) tensorScales[row] = header;
        rowData += sizeof(float);
    }
    const float *rowScales = planar ? (const float *)(a + fastllm::NVFP4PlanarScaleOffset(sourceRow, blocks)) : nullptr;
    __nv_bfloat16 *rowOut = b + (size_t)row * m;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (!compactScales && (m & 15) == 0 && (reinterpret_cast<uintptr_t>(rowOut) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(rowData) & 3u) == 0u) {
        auto byteToF2 = [](unsigned q) -> float2 {
            const unsigned lut = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x77u);
            const unsigned halves = __byte_perm(lut, 0u, 0x1404u) |
                ((q & 8u) << 12) | ((q & 128u) << 24);
            return __half22float2(*reinterpret_cast<const half2 *>(&halves));
        };
        auto pack4 = [&](uint32_t word, float sc) -> uint4 {
            uint4 out;
            __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(&out);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 p = byteToF2((word >> (k * 8)) & 0xFFu);
                dst2[k] = __floats2bfloat162_rn(p.x * sc, p.y * sc);
            }
            return out;
        };
        uint4 *outVec = reinterpret_cast<uint4 *>(rowOut);
        if (planar && (reinterpret_cast<uintptr_t>(rowData) & 7u) == 0u) {
            const uint2 *wVec = reinterpret_cast<const uint2 *>(rowData);
            for (int block = tid; block < blocks; block += blockDim.x) {
                const uint2 raw = __ldg(wVec + block);
                const float sc = __ldg(rowScales + block);
                outVec[block * 2 + 0] = pack4(raw.x, sc);
                outVec[block * 2 + 1] = pack4(raw.y, sc);
            }
        } else {
            for (int block = tid; block < blocks; block += blockDim.x) {
                const uint8_t *bd = rowData + size_t(block) * (planar ? 8 : 12);
                const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t *>(bd));
                const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t *>(bd + 4));
                const float sc = planar ? __ldg(rowScales + block)
                                        : __ldg(reinterpret_cast<const float *>(bd + 8));
                outVec[block * 2 + 0] = pack4(w0, sc);
                outVec[block * 2 + 1] = pack4(w1, sc);
            }
        }
        return;
    }
#endif
    for (int i = tid; i < m; i += blockDim.x) {
        int block = i >> 4;
        int offset = i & 15;
        uint8_t *blockData = rowData + block * (compactScales ? 9 : (planar ? 8 : (8 + sizeof(float))));
        float scale = compactScales ? __fmul_rn(tensorScale, FastllmCudaNVFP4E4M3ScaleToFloat(blockData[8])) : planar ? rowScales[block] : *(float*)(blockData + 8);
        uint8_t packed = blockData[offset >> 1];
        uint8_t fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2bfloat16_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

#ifndef USE_ROCM
__device__ __forceinline__ float2 FastllmNvfp4ByteToFloat2(unsigned q) {
    const unsigned lut = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x77u);
    const unsigned halves = __byte_perm(lut, 0u, 0x1404u) |
        ((q & 8u) << 12) | ((q & 128u) << 24);
    return __half22float2(*reinterpret_cast<const half2 *>(&halves));
}

// Each 16-value block is two packed words followed by its FP32 scale.
static __global__ void FastllmUnpackBlock16Fp4Half(const uint32_t *blocks,
                                                   FastllmHalf4 *weights, int width) {
    const int groups = width / 4;
    for (int i = threadIdx.x; i < groups; i += blockDim.x) {
        const uint32_t *block = blocks + (size_t(blockIdx.x) * (width / 16) + i / 4) * 3;
        const unsigned codes = block[(i / 2) & 1] >> ((i & 1) * 16);
        const float scale = __uint_as_float(block[2]);
        const float2 a = FastllmNvfp4ByteToFloat2(codes & 255);
        const float2 b = FastllmNvfp4ByteToFloat2(codes >> 8 & 255);
        weights[size_t(blockIdx.x) * groups + i] = {
            __floats2half2_rn(a.x * scale, a.y * scale),
            __floats2half2_rn(b.x * scale, b.y * scale)};
    }
}

// Eight adjacent BF16 weights per lane. Four 9-byte blocks occupy nine aligned
// words; the two fragments straddling a word are joined before decoding.
template<bool applyTensorScale>
__global__ void FastllmCompactPrefillUnpack(const uint8_t *__restrict__ input,
        __nv_bfloat16 *__restrict__ output, int width, int pitch, int firstRow, float *tensorScales) {
    const int row = blockIdx.x;
    const uint8_t *src = input + size_t(firstRow + row) * pitch;
    const float header = *reinterpret_cast<const float *>(src);
    if (tensorScales != nullptr && threadIdx.x == 0) tensorScales[row] = header;
    const float tensorScale = applyTensorScale ? header : 1.0f;
    src += sizeof(float);
    for (int col = threadIdx.x * 8; col < width; col += blockDim.x * 8) {
        const int block = col / 16;
        const uint8_t *group = src + block * 9;
        const int which = (col / 8) & 1;
        const uint32_t *words = reinterpret_cast<const uint32_t *>(src) + (block * 9) / 4 + which;
        const uint32_t packed = __funnelshift_r(words[0], words[1], (block & 3) * 8);
        const float scale = __fmul_rn(tensorScale, FastllmCudaNVFP4E4M3ScaleToFloat(group[8]));
        union { uint4 vector; __nv_bfloat162 pairs[4]; } decoded;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned q = (packed >> (8 * i)) & 255;
            // E2M1 values are exactly representable in FP16.
            const float2 vals = FastllmNvfp4ByteToFloat2(q);
            decoded.pairs[i] = __floats2bfloat162_rn(vals.x * scale, vals.y * scale);
        }
        *reinterpret_cast<uint4 *>(output + size_t(row) * width + col) = decoded.vector;
    }
}
#endif

// E2M1 times an E4M3 block scale fits exactly in BF16. Apply the remaining
// per-row tensor scale to the FP32 dot product before its only BF16 rounding.
__global__ void FastllmCompactPrefillScaleOutput(const float *sums, const float *tensorScales,
        __nv_bfloat16 *output, int tokens, int columns, int outputStride) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= columns) return;
    for (int row = blockIdx.y; row < tokens; row += gridDim.y) {
        output[size_t(row) * outputStride + col] = __float2bfloat16_rn(
            sums[size_t(row) * columns + col] * tensorScales[col]);
    }
}

__global__ void FastllmCudaNVFP4Block16E8M02HalfKernel(
        uint8_t *a, half *b, int m, int perRow, bool block32) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    uint8_t *rowData = a + (size_t)row * perRow;
    half *rowOut = b + (size_t)row * m;
    for (int i = tid; i < m; i += blockDim.x) {
        int block = block32 ? (i >> 5) : (i >> 4);
        int offset = block32 ? (i & 31) : (i & 15);
        int blockBytes = block32 ? 17 : 9;
        int scaleOffset = block32 ? 16 : 8;
        uint8_t *blockData = rowData + block * blockBytes;
        float scale = FastllmCudaNVFP4E8M0ToFloat(
            blockData[scaleOffset]);
        uint8_t packed = blockData[offset >> 1];
        uint8_t fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2half_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

__global__ void FastllmCudaNVFP4Block16E8M02BFloat16Kernel(
        uint8_t *a, __nv_bfloat16 *b, int m, int perRow,
        bool block32) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    uint8_t *rowData = a + (size_t)row * perRow;
    __nv_bfloat16 *rowOut = b + (size_t)row * m;
    for (int i = tid; i < m; i += blockDim.x) {
        int block = block32 ? (i >> 5) : (i >> 4);
        int offset = block32 ? (i & 31) : (i & 15);
        int blockBytes = block32 ? 17 : 9;
        int scaleOffset = block32 ? 16 : 8;
        uint8_t *blockData = rowData + block * blockBytes;
        float scale = FastllmCudaNVFP4E8M0ToFloat(
            blockData[scaleOffset]);
        uint8_t packed = blockData[offset >> 1];
        uint8_t fp4 = (offset & 1) ? (packed >> 4) : (packed & 0xF);
        rowOut[i] = __float2bfloat16_rn(FastllmCudaNVFP4E2M1ToFloat(fp4) * scale);
    }
}

bool FastllmCudaHasNVFP4Sm70TurboMindLayout(
        const fastllm::Data &weight) {
    return weight.cudaData != nullptr &&
           weight.dataType == fastllm::DataType::NVFP4_BLOCK_16 &&
           weight.blockM == 16 && weight.blockK == 1 &&
           weight.IsRepacked && fastllm::awq_sm70::Nvfp4Supported();
}

static bool FastllmCudaEnsureNVFP4Sm70TurboMindLayout(
        fastllm::Data &weight, int inputDim, int outputDim) {
    if (FastllmCudaHasNVFP4Sm70TurboMindLayout(weight)) {
        return true;
    }
    static std::mutex prepareMutex;
    std::lock_guard<std::mutex> lock(prepareMutex);
    if (FastllmCudaHasNVFP4Sm70TurboMindLayout(weight)) {
        return true;
    }
    if (weight.cudaData == nullptr || weight.IsRepacked ||
        weight.dataType != fastllm::DataType::NVFP4_BLOCK_16 ||
        weight.blockM != 16 || weight.blockK != 1) {
        return false;
    }
    if (!fastllm::awq_sm70::PrepareNvfp4InPlace(
            static_cast<uint8_t *>(weight.cudaData), weight.GetBytes(),
            inputDim, outputDim, cudaStreamPerThread)) {
        return false;
    }
    weight.IsRepacked = true;
    return true;
}

#ifndef USE_ROCM
// Packed stripes interleave 32 output channels. Transpose one stripe in
// shared memory for coalesced stores into the standard [channels, K] panel.
static __global__ void FastllmSm70UnpackNvfp4PrefillPanel(
        const uint32_t *codes, const half *scales, half *panel, int k, int channels, int first) {
    __shared__ uint4 tile[32][9];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int stripe = first / 32 + blockIdx.x, group8 = blockIdx.y * 8 + warp;
    const uint32_t word = codes[(size_t(stripe) * (k / 8) + group8) * 32 + lane];
    const half2 scale = __half2half2(scales[size_t(group8 / 2) * channels + stripe * 32 + lane]);
    using fastllm::sm70gate::DecodePair;
    tile[lane][warp] = make_uint4(DecodePair<0>(word, scale), DecodePair<1>(word, scale),
                                  DecodePair<2>(word, scale), DecodePair<3>(word, scale));
    __syncthreads();
    const int row = threadIdx.x / 8, pack = threadIdx.x % 8;
    reinterpret_cast<uint4 *>(panel)[size_t(blockIdx.x * 32 + row) * (k / 8) + blockIdx.y * 8 + pack]
        = tile[row][pack];
}

static bool FastllmSm70Nvfp4Prefill(const uint32_t *codes, const half *input, half *output,
                                    int rows, int k, int channels) {
    // Keep the original reduction order for short matrices, including verification.
    if (rows < 2048 || k % 64 || channels % 32) return false;
    auto handle = getFastllmCublasFp32ReductionHandle();
    if (handle == nullptr) return false;
    const size_t rowBytes = size_t(k) * sizeof(half);
    const size_t required = FastllmDequantPanelBytes(channels, rowBytes, 32);
    size_t bytes = 0;
    bool owned = false;
    auto *panel = static_cast<half *>(FastllmBorrowDequantScratch(required, &bytes, &owned));
    const int width = int(std::min(bytes, required) / rowBytes / 32) * 32;
    if (panel == nullptr || width == 0) {
        FastllmReleaseDequantScratch(panel, owned);
        return false;
    }
    const auto *scales = reinterpret_cast<const half *>(codes + size_t(channels) * k / 8);
    for (int first = 0; first < channels; first += width) {
        const int count = std::min(width, channels - first);
        FastllmSm70UnpackNvfp4PrefillPanel<<<dim3(count / 32, k / 64), 256, 0, cudaStreamPerThread>>>(
            codes, scales, panel, k, channels, first);
        const auto err = cudaGetLastError();
        if (err != cudaSuccess ||
            FastllmGemmHalfWeightPanel(handle, panel, input, output + first, count, rows, k,
                                       channels, true, 1.f) != CUBLAS_STATUS_SUCCESS) {
            FastllmReleaseDequantScratch(panel, owned);
            throw std::runtime_error("SM70 NVFP4 prefill GEMM failed");
        }
    }
    FastllmReleaseDequantScratch(panel, owned);
    return true;
}
#endif

static bool FastllmCudaTryNVFP4Sm70TurboMind(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k) {
    if (!FastllmCudaHasNVFP4Sm70TurboMindLayout(weight)) {
        if (n < 1 || n > 16 ||
            !FastllmCudaGetNcclForceSync() ||
            !FastllmCudaEnsureNVFP4Sm70TurboMindLayout(weight, m, k)) {
            return false;
        }
    }

    half *cudaInput = static_cast<half *>(FastllmCudaPrepareInput(input));
    half *cudaOutput = static_cast<half *>(FastllmCudaPrepareOutput(output));
    bool launched = false;
#ifndef USE_ROCM
    // TurboMind still wins for plain projections that fit its small-row tile.
    if (n > 16 && fastllm::sm70gate::UseTiledS884(n, m, k) && reinterpret_cast<uintptr_t>(cudaInput) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(weight.cudaData) % alignof(uint32_t) == 0) {
        const auto *codes = static_cast<const uint32_t *>(weight.cudaData);
        const auto *scales = reinterpret_cast<const half *>(codes + size_t(k) * m / 8);
        fastllm::sm70gate::LaunchTiledS884<false>(codes, scales, cudaInput, cudaOutput, n, m, k, cudaStreamPerThread);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        launched = true;
    } else {
        launched = FastllmSm70Nvfp4Prefill(static_cast<const uint32_t *>(weight.cudaData),
                                           cudaInput, cudaOutput, n, m, k);
    }
#endif
    if (!launched && !fastllm::awq_sm70::GemmNvfp4(
            static_cast<const uint8_t *>(weight.cudaData), cudaInput,
            cudaOutput, n, m, k, cudaStreamPerThread)) {
        printf("Error: SM70 NVFP4 TurboMind GEMM failed after in-place repack.\n");
        throw("nvfp4 sm70 turbomind gemm error");
    }
    if (bias.dims.size() > 0 && !weight.extraCudaHalfData.empty() &&
        weight.extraCudaHalfData[0] != nullptr) {
        FastllmCudaBiasKernel<<<n, 256, 0, cudaStreamPerThread>>>(
            cudaOutput, static_cast<half *>(weight.extraCudaHalfData[0]), k);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

static inline size_t FastllmCudaNVFP4Block16E8M0BytesPerRow(
        int m, bool block32 = false) {
    return block32 ?
        (size_t)((m - 1) / 32 + 1) * 17 :
        (size_t)((m - 1) / 16 + 1) * 9;
}

bool FastllmCudaMatMulFloatNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    const bool planar = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_PLANAR;
    const bool compactScales = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    const size_t packedBytesPerRow = fastllm::GetDataBytes(weight.dataType, 1, m);
    if (FastllmCudaNVFP4UseGemv(n)) {
        float *cudaBias = bias.dims.size() == 0 ? nullptr : cudaBiasData;
        LaunchFastllmGemmNVFP4Block16Layout(cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
            cudaBias, n, m, k, (int)packedBytesPerRow, planar, compactScales);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    half *cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));

    size_t wsBytes = 0;
    bool ownScratch = false;
    const size_t bytesPerRow = (size_t)m * sizeof(half);
    const size_t requestBytes = FastllmDequantPanelBytes(k, bytesPerRow);
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch(requestBytes, &wsBytes, &ownScratch);
    auto releaseScratch = [&] {
        if (cudaFp16Input) FastllmCudaFree(cudaFp16Input);
        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    };
    auto fail = [&](const char *message) -> bool {
        releaseScratch();
        FastllmCudaFinishInput(input, cudaInput);
        if (output.dataDevice != fastllm::CUDA && cudaOutput) FastllmCudaFree(cudaOutput);
        if (FastllmCudaGraphMemoryPoolActive() && FastllmCudaGraphIsCapturingFast()) {
            FastllmCudaSetThreadError();
            return false;
        }
        throw std::runtime_error(message);
    };
    if (!cudaInput || !cudaOutput || !cudaFp16Input || !cudaFp16Weight || wsBytes < bytesPerRow)
        return fail("NVFP4 FP32 projection workspace unavailable");
    const int maxRowsPerChunk = std::min<size_t>(k, std::min(wsBytes, requestBytes) / bytesPerRow);

    int len = n * m;
    int threadPerBlock = std::min(256, len);
    FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaInput, cudaFp16Input, len);

    const float h_alpha = 1.0f;
    const float h_beta = 0.0f;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP4Block162HalfKernel <<< kc, dequantThreads >>>(
            (uint8_t*)weight.cudaData,
            cudaFp16Weight, m, packedBytesPerRow, kOff, planar, compactScales);

        const auto status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, CUDA_R_16F,
                              m, cudaFp16Input, CUDA_R_16F,
                              m, &h_beta,
                              cudaOutput + kOff, CUDA_R_32F,
                              k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) return fail("cuBLAS NVFP4 FP32 projection failed");
    }

    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    releaseScratch();
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaMatMulFloatNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    const bool block32 =
        weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0;
    const size_t packedBytesPerRow =
        FastllmCudaNVFP4Block16E8M0BytesPerRow(m, block32);
    if (FastllmCudaNVFP4UseGemv(n)) {
        float *cudaBias = bias.dims.size() == 0 ? nullptr : cudaBiasData;
        if (block32) {
            LaunchFastllmGemmNVFP4Block16<true, true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBias, n, m, k, (int)packedBytesPerRow);
        } else {
            LaunchFastllmGemmNVFP4Block16<true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBias, n, m, k, (int)packedBytesPerRow);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    half *cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
    half *cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    int len = n * m;
    int threadPerBlock = std::min(256, len);
    FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaInput, cudaFp16Input, len);

    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta = __float2half_rn(0.0f);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP4Block16E8M02HalfKernel <<< kc, dequantThreads >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * packedBytesPerRow,
            cudaFp16Weight, m, packedBytesPerRow, block32);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp16Output + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (MatMulFloatNVFP4Block16E8M0).\n");
            throw("cublas error");
            exit(0);
        }
    }

    len = n * k;
    threadPerBlock = std::min(256, len);
    FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput, len);
    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmCudaFree(cudaFp16Input);
    FastllmCudaFree(cudaFp16Output);
    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

#ifndef USE_ROCM
// Small expert buckets reuse the decoded weight across four input rows. Each
// warp retains the two partials of the 64-thread GEMV until its first tree sum.
template<int Width>
static __global__ void PascalBlock16ExpertGemv(const half *input, const uint8_t *weights,
        const half *bias, half *output, int rows, int channels) {
    constexpr int tile = 4;
    const int channel = blockIdx.x * 4 + threadIdx.x / 32;
    if (channel >= channels) return;
    const int first = blockIdx.y * tile, lane = threadIdx.x & 31;
    const uint8_t *row = weights + size_t(channel) * (Width / 16 * 12);
    float sums[tile][2] = {};
    for (int base = lane * 4; base < Width; base += 256) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int i = base + part * 128;
            const uint8_t *block = row + (i / 16) * 12;
            const unsigned bits = *reinterpret_cast<const uint16_t *>(block + (i & 15) / 2);
            const float scale = *reinterpret_cast<const float *>(block + 8) * FastllmCudaNVFP4MagicScale();
            const float a = FastllmCudaNVFP4PseudoBFloat16ToFloat(bits & 15);
            const float b = FastllmCudaNVFP4PseudoBFloat16ToFloat((bits >> 4) & 15);
            const float c = FastllmCudaNVFP4PseudoBFloat16ToFloat((bits >> 8) & 15);
            const float d = FastllmCudaNVFP4PseudoBFloat16ToFloat(bits >> 12);
#pragma unroll
            for (int r = 0; r < tile; ++r) {
                if (first + r < rows) {
                    float dot = FastllmCudaNVFP4Dot4(input + (first + r) * Width, i, a, b, c, d);
                    sums[r][part] = fmaf(dot, scale, sums[r][part]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < tile; ++r) {
        if (first + r >= rows) break;
        float sum = sums[r][0] + sums[r][1];
#pragma unroll
        for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
        if (lane == 0) output[size_t(first + r) * channels + channel] =
            __float2half_rn(sum + (bias ? __half2float(bias[channel]) : 0.f));
    }
}
#endif

static bool HalfMatMulCanonicalNVFP4Block16(const fastllm::Data &input, const fastllm::Data &weight,
        half *cudaBiasData, fastllm::Data &output, int n, int m, int k) {
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    const bool planar = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_PLANAR;
    const bool compactScales = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    const size_t packedBytesPerRow = fastllm::GetDataBytes(weight.dataType, 1, m);
    const bool canonical = weight.dataType == fastllm::NVFP4_BLOCK_16 && m % 16 == 0 &&
        !weight.IsRepacked && reinterpret_cast<uintptr_t>(weight.cudaData) % alignof(uint32_t) == 0;
    const int arch = canonical && n > 1 ? FastllmCudaRuntimeArch() : 0;
    const bool voltaBlockGemm = arch == 70 && n > 8 && m >= 1024 && k >= 128;
    // GP100 uses the same vector unpack. Keep its GEMV cutoff and GEMM accumulator.
    const bool vectorUnpack = voltaBlockGemm || (arch == 60 && !FastllmCudaNVFP4UseGemv(n));
#ifndef USE_ROCM
    if (arch == 60 && FastllmCudaNVFP4UseGemv(n) && (m == 512 || m == 2048) &&
        reinterpret_cast<uintptr_t>(cudaInput) % alignof(uint2) == 0) {
        const dim3 grid((size_t(k) + 3) / 4, (n + 3) / 4);
        const auto *codes = static_cast<const uint8_t *>(weight.cudaData);
        if (m == 512)
            PascalBlock16ExpertGemv<512><<<grid, 128, 0, cudaStreamPerThread>>>(cudaInput, codes, cudaBiasData, cudaOutput, n, k);
        else
            PascalBlock16ExpertGemv<2048><<<grid, 128, 0, cudaStreamPerThread>>>(cudaInput, codes, cudaBiasData, cudaOutput, n, k);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    if (FastllmCudaNVFP4UseGemv(n) && !voltaBlockGemm) {
        LaunchFastllmGemmNVFP4Block16Layout(cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
            cudaBiasData, n, m, k, (int)packedBytesPerRow, planar, compactScales);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    const size_t bytesPerRow = size_t(m) * sizeof(half);
    size_t requestBytes = bytesPerRow * k;
    if (voltaBlockGemm)
        requestBytes = FastllmDequantPanelBytes(k, bytesPerRow);
    half *cudaFp16Weight = static_cast<half *>(FastllmBorrowDequantScratch(requestBytes, &wsBytes, &ownScratch));
    if (!cudaFp16Weight || wsBytes < bytesPerRow) {
        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
        if (FastllmCudaGraphMemoryPoolActive() && FastllmCudaGraphIsCapturingFast())
            FastllmCudaSetThreadError();
        return false;
    }
    int maxRowsPerChunk = std::min<size_t>(k, std::min(wsBytes, requestBytes) / bytesPerRow);
    if (voltaBlockGemm && maxRowsPerChunk < k && maxRowsPerChunk >= 128)
        maxRowsPerChunk = maxRowsPerChunk / 128 * 128;

    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
#ifndef USE_ROCM
        if (vectorUnpack) {
            const auto *codes = static_cast<const uint8_t *>(weight.cudaData) + size_t(kOff) * packedBytesPerRow;
            FastllmUnpackBlock16Fp4Half<<<kc, 256>>>(reinterpret_cast<const uint32_t *>(codes),
                reinterpret_cast<FastllmHalf4 *>(cudaFp16Weight), m);
        } else
#endif
        {
            FastllmCudaNVFP4Block162HalfKernel<<<kc, dequantThreads>>>(
                (uint8_t*)weight.cudaData, cudaFp16Weight, m, packedBytesPerRow, kOff, planar, compactScales);
        }

        const auto status = FastllmGemmHalfWeightPanel(fastllmCublasHandle, cudaFp16Weight,
            cudaInput, cudaOutput + kOff, kc, n, m, k, voltaBlockGemm, 1.0f);
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (HalfMatMulFloatNVFP4Block16).\n");
            FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
            throw("cublas error");
        }
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaHalfMatMulFloatNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(weight, bias, k);
    if (fastllm::FastllmCudaTryNativeNvfp4Linear(input, weight, bias, output, n, m, k)) return true;

    if (FastllmCudaTryNVFP4Sm70TurboMind(
            input, weight, bias, output, n, m, k)) {
        return true;
    }

    if (FastllmCudaTryMarlinHalfMatMulFloatNVFP4Block16(
            input, weight, bias, output, n, m, k)) {
        return true;
    }

    auto *deviceBias = bias.dims.empty() ? nullptr : static_cast<half *>(weight.extraCudaHalfData[0]);
    return HalfMatMulCanonicalNVFP4Block16(input, weight, deviceBias, output, n, m, k);
}

bool FastllmCudaHalfExpertLinearNVFP4Block16(const fastllm::Data &input, const fastllm::Data &weight,
                                        fastllm::Data &output) {
    const int inner = input.dims.back();
    return HalfMatMulCanonicalNVFP4Block16(input, weight, nullptr, output,
        input.Count(0) / inner, inner, weight.dims[0]);
}

bool FastllmCudaHalfMatMulFloatNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureHalfBiasOnDevice(weight, bias, k);

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    const bool block32 =
        weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0;
    const size_t packedBytesPerRow =
        FastllmCudaNVFP4Block16E8M0BytesPerRow(m, block32);
    if (FastllmCudaNVFP4UseGemv(n)) {
        if (block32) {
            LaunchFastllmGemmNVFP4Block16<true, true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBiasData, n, m, k, (int)packedBytesPerRow);
        } else {
            LaunchFastllmGemmNVFP4Block16<true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBiasData, n, m, k, (int)packedBytesPerRow);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(half);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta = __float2half_rn(0.0f);
    cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP4Block16E8M02HalfKernel <<< kc, dequantThreads >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * packedBytesPerRow,
            cudaFp16Weight, m, packedBytesPerRow, block32);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaFp16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput + kOff, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (HalfMatMulFloatNVFP4Block16E8M0).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

void FastllmCudaPlanNvfp4Prefill(FastllmNvfp4PrefillPlan &plan, const fastllm::Data &weight) {
    if (weight.dataType != fastllm::NVFP4_BLOCK_16_E4M3_PACKED || weight.dims.size() != 2 ||
        weight.dataDevice != fastllm::CPU || weight.cpuData == nullptr) return;
    const int rows = weight.dims[0];
    const size_t pitch = fastllm::GetDataBytes(weight.dataType, 1, weight.dims[1]);
    FastllmNvfp4ScaleRuns runs;
    for (int row = 0; row < rows; ++row) {
        float scale;
        std::memcpy(&scale, weight.cpuData + size_t(row) * pitch, sizeof(scale));
        if (runs.empty() || runs.back().scale != scale) {
            // Highly fragmented weights are cheaper with the existing vector epilogue.
            if (runs.size() >= 16 || !std::isfinite(scale) || scale <= 0.0f) return;
            runs.push_back({row + 1, scale});
        } else {
            runs.back().endRow = row + 1;
        }
    }
    if (!runs.empty()) plan.emplace(&weight, std::move(runs));
}

FastllmCudaNvfp4Scope::FastllmCudaNvfp4Scope(const FastllmNvfp4PrefillPlan &plan, bool batched,
        int promptRows, FastllmCompactMarlinCache *marlin)
    : FastllmCudaNvfp4Scope(plan, batched, promptRows, marlin, 0) {}

FastllmCudaNvfp4Scope::FastllmCudaNvfp4Scope(const FastllmNvfp4PrefillPlan &plan, bool batched,
        int promptRows, FastllmCompactMarlinCache *marlin, int verifyRows)
    : previous(nvfp4Scope), plan(plan), batched(batched), verifyRows(verifyRows == 2 || verifyRows == 3 ? verifyRows : 0),
      promptRows(promptRows), marlin(marlin) {
    nvfp4Scope = this;
}

FastllmCudaNvfp4Scope::~FastllmCudaNvfp4Scope() {
    nvfp4Scope = previous;
}

bool FastllmCudaNvfp4Scope::IsBatched() {
    return nvfp4Scope && nvfp4Scope->batched;
}

#include "fastllm-nvfp4-wide-sm120.cuh"

bool FastllmCudaBFloat16MatMulNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(weight, bias, k);

    __nv_bfloat16 *cudaBiasData = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *) weight.extraCudaHalfData[0];
    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

    const bool planar = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_PLANAR;
    const bool compactScales = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    const size_t packedBytesPerRow = fastllm::GetDataBytes(weight.dataType, 1, m);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (!cudaBiasData && weight.dataType == fastllm::NVFP4_BLOCK_16 && !weight.IsRepacked &&
        weight.blockK == 1 && weight.blockM == 16 &&
        (nvfp4_wide_sm75::TryProject(cudaInput, weight.cudaData, cudaOutput, n, m, k) ||
         nvfp4_wide_sm120::TryProject(cudaInput, weight.cudaData, cudaOutput, n, m, k))) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (compactScales && nvfp4Scope && nvfp4Scope->marlin && !cudaBiasData &&
        FastllmCudaCompactMarlinLinear(*nvfp4Scope->marlin, nvfp4Scope->plan, weight, cudaInput, cudaOutput, n, k, m)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    if (compactScales && nvfp4Scope && nvfp4Scope->batched && !nvfp4Scope->promptRows && (n == 2 || n >= 4) && m % 16 == 0) {
        // Share the packed weights while retaining the one-token reduction tree.
        int row = 0;
        const bool tileChannels = k >= 4096 && k % 8 == 0 && FastllmCudaRuntimeArch() == 120;
        const int threads = FastllmCudaNVFP4Block16ThreadsPerRow(m);
        auto launch = [&](auto size) {
            constexpr int rows = decltype(size)::value;
            auto *x = cudaInput + size_t(row) * m;
            auto *y = cudaOutput + size_t(row) * k;
            auto *w = static_cast<uint8_t*>(weight.cudaData);
            if (rows > 1 && tileChannels && m == 4096) {
                constexpr int channels = rows == 2 ? 4 : 8;
                FastllmCompactBatchGemv<4096, rows, channels><<<k / channels, 128>>>(x, w, y, cudaBiasData, k);
            } else if (rows > 1 && tileChannels && m == 12288) {
                constexpr int channels = rows == 2 ? 2 : 8;
                FastllmCompactBatchGemv<12288, rows, channels><<<k / channels, 128>>>(x, w, y, cudaBiasData, k);
            } else {
                LaunchCompactVerify<rows>(x, w, y, cudaBiasData, m, k, int(packedBytesPerRow), threads);
            }
            row += rows;
        };
        while (row + 8 <= n) launch(std::integral_constant<int, 8>{});
        if (row + 4 <= n) launch(std::integral_constant<int, 4>{});
        if (row + 2 <= n) launch(std::integral_constant<int, 2>{});
        if (row < n) launch(std::integral_constant<int, 1>{});
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    bool useGemv = FastllmCudaNVFP4UseGemv(n);
#ifndef USE_ROCM
    // On SM120, vectorized NVFP4->BF16 dequant + BF16 cuBLAS beats multi-row GEMV starting at n >= 8
    // (eliminating the linear GEMV spike at C=1..3 for fixed-7 draft down projections).
    if (useGemv && !compactScales && n >= 8 && (m & 15) == 0 && k >= 1024 && FastllmCudaRuntimeArch() >= 120)
        useGemv = false;
    // The canonical draft down weight needs BF16 output range on every GPU.
    // Before Ampere, cuBLAS cannot run the BF16 GEMM used for larger batches.
    if (!useGemv && weight.dataType == fastllm::NVFP4_BLOCK_16 && FastllmCudaRuntimeArch() < 80)
        useGemv = true;
#endif
    if (useGemv) {
        LaunchFastllmGemmNVFP4Block16Layout(cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
            cudaBiasData, n, m, k, (int)packedBytesPerRow, planar, compactScales);
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    // These SM120 panels fit the expanded weights in L2 for the following GEMM.
    // Keep the full width elsewhere, including tails where cuBLAS selects a
    // different split-K reduction.
    const int promptRows = compactScales && nvfp4Scope && nvfp4Scope->promptRows > 0 && n % nvfp4Scope->promptRows == 0
        ? nvfp4Scope->promptRows : n;
    int panelRows = k;
#ifndef USE_ROCM
    if (compactScales && promptRows >= 128 && promptRows <= 512 && promptRows % 64 == 0 && FastllmCudaRuntimeArch() == 120) {
        if (m == 4096 && (k == 12288 || k == 24576)) {
            panelRows = promptRows >= 256 ? 4096 : (k == 12288 ? 6144 : 8192);
        } else if (promptRows == 512 && m == 4096 && k == 10240) {
            panelRows = 4096;
        } else if (promptRows == 512 && m == 12288 && k == 4096) {
            panelRows = 2048;
        }
    }
#endif
    const bool lateScale = compactScales && nvfp4Scope != nullptr;
    const FastllmNvfp4ScaleRuns *runs = nullptr;
    if (lateScale) {
        auto it = nvfp4Scope->plan.find(&weight);
        if (it != nvfp4Scope->plan.end() && it->second.back().endRow == k) {
            if (auto handle = getFastllmCublasFp32ReductionHandle()) {
                fastllmCublasHandle = handle;
                runs = &it->second;
            }
        }
    }
    const bool separateScale = lateScale && !runs;
    const size_t bytesPerRow = (size_t)m * sizeof(__nv_bfloat16);
    // Bound the additional FP32 output tile for long prompts.
    if (separateScale) {
        const size_t maxColumns = std::max<size_t>(1, (32u << 20) / (sizeof(float) * size_t(n)));
        if (maxColumns < size_t(panelRows)) {
            panelRows = maxColumns < 64 ? int(maxColumns) : int(maxColumns / 64) * 64;
        }
    }
    const size_t weightBytes = (size_t(panelRows) * bytesPerRow + 255) & ~size_t(255);
    const size_t sumElements = separateScale ? size_t(panelRows) * n : 0;
    const size_t scratchBytes = weightBytes + (sumElements + (separateScale ? panelRows : 0)) * sizeof(float);
    __nv_bfloat16 *cudaBF16Weight = (__nv_bfloat16 *) FastllmBorrowDequantScratch(
        scratchBytes, &wsBytes, &ownScratch);
    if (cudaBF16Weight == nullptr || wsBytes < scratchBytes) {
        throw std::runtime_error("Insufficient NVFP4 prefill workspace.");
    }
    float *sums = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(cudaBF16Weight) + weightBytes);
    float *tensorScales = separateScale ? sums + sumElements : nullptr;

    float h_alpha = 1.0f, h_beta = 0.0f;
    cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    size_t runIndex = 0;
    for (int kOff = 0; kOff < k;) {
        int kc = std::min(panelRows, k - kOff);
        if (runs) {
            const auto &run = (*runs)[runIndex];
            kc = std::min(kc, run.endRow - kOff);
            h_alpha = run.scale;
            if (kOff + kc == run.endRow) ++runIndex;
        }
#ifndef USE_ROCM
        // Four consecutive nine-byte blocks keep row headers and vector reads aligned.
        if (compactScales && m % 64 == 0) {
            if (lateScale) {
                FastllmCompactPrefillUnpack<false><<<kc, 256>>>((const uint8_t *)weight.cudaData,
                    cudaBF16Weight, m, packedBytesPerRow, kOff, tensorScales);
            } else {
                FastllmCompactPrefillUnpack<true><<<kc, 256>>>((const uint8_t *)weight.cudaData,
                    cudaBF16Weight, m, packedBytesPerRow, kOff, nullptr);
            }
        } else
#endif
        {
            FastllmCudaNVFP4Block162BFloat16Kernel <<< kc, dequantThreads >>>(
                (uint8_t*)weight.cudaData,
                cudaBF16Weight, m, packedBytesPerRow, kOff, planar, compactScales, lateScale, tensorScales);
        }

        void *panelOutput = separateScale ? static_cast<void *>(sums) : static_cast<void *>(cudaOutput + kOff);
        for (int row = 0; row < n; row += promptRows) {
            void *rowOutput = separateScale ? static_cast<void *>(static_cast<float *>(panelOutput) + size_t(row) * kc)
                                            : static_cast<void *>(static_cast<__nv_bfloat16 *>(panelOutput) + size_t(row) * k);
            status = cublasGemmEx(fastllmCublasHandle,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  kc, promptRows, m,
                                  &h_alpha, cudaBF16Weight, AType,
                                  m, cudaInput + size_t(row) * m, BType,
                                  m, &h_beta,
                                  rowOutput, separateScale ? CUDA_R_32F : CType,
                                  separateScale ? kc : k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
            if (status != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cuBLAS NVFP4 BF16 prefill GEMM failed.");
            }
        }
        if (separateScale) {
            dim3 grid((kc + 255) / 256, std::min(n, 65535));
            FastllmCompactPrefillScaleOutput<<<grid, 256>>>(sums, tensorScales, cudaOutput + kOff, n, kc, k);
        }
        kOff += kc;
    }

    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

#ifndef USE_ROCM
// Tile rows internally without changing dot/reduction order. This also
// shares weight decoding across rows; request/verification size is unrestricted.
template<int tileRows>
static __global__ void FastllmMxfp4BFloat16LinearSmall(
        const __nv_bfloat16 *input, const uint8_t *weight, __nv_bfloat16 *output,
        const __nv_bfloat16 *bias, int rows, int columns, int outputs, size_t pitch) {
    const int col = blockIdx.x * 8 + threadIdx.x / 16;
    const int lane = threadIdx.x & 15;
    const int first = blockIdx.y * tileRows;
    // Keep both half-warps active for the shared shuffle mask on column tails.
    const uint8_t *w = weight + size_t(min(col, outputs - 1)) * pitch;
    float sums[tileRows] = {};
#pragma unroll 4
    for (int block = 0; block < columns / 32; ++block) {
        const float2 pair = fastllm::cuda::mxfp4::FP4Pair(w[block * 17 + lane], w[block * 17 + 16]);
#pragma unroll
        for (int r = 0; r < tileRows; ++r) if (first + r < rows) {
            const unsigned x = reinterpret_cast<const unsigned *>(input + size_t(first + r) * columns)[block * 16 + lane];
            const float product = __fadd_rn(__fmul_rn(__uint_as_float(x << 16), pair.x),
                                           __fmul_rn(__uint_as_float(x & 0xffff0000u), pair.y));
            sums[r] = __fadd_rn(sums[r], product);
        }
    }
#pragma unroll
    for (int delta = 8; delta; delta >>= 1)
#pragma unroll
        for (int r = 0; r < tileRows; ++r)
            sums[r] = __fadd_rn(sums[r], __shfl_down_sync(0xffffffff, sums[r], delta, 16));
    if (lane == 0 && col < outputs) {
#pragma unroll
        for (int r = 0; r < tileRows; ++r) if (first + r < rows)
            output[size_t(first + r) * outputs + col] = __float2bfloat16_rn(
                bias ? __fadd_rn(sums[r], __bfloat162float(bias[col])) : sums[r]);
    }
}

#endif

bool FastllmCudaBFloat16MatMulNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
#ifndef USE_ROCM
    // Ordinary CUDA weights keep their existing dispatch. Cache-owned weights
    // are repacked only after their actual (post-quantization) input is checked.
    if (weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0 &&
        (weight.IsRepacked || FastllmCudaDiskMxfp4Enabled(weight))) {
        if (bias.dims.empty() && input.cudaData && output.cudaData) {
            if (FastllmCudaTryDiskMxfp4Marlin(input.cudaData, weight, output.cudaData, n)) return true;
        } else {
            FastllmCudaSetDiskMxfp4MarlinLayout(weight, false);
        }
    }
#endif
    FastllmCudaFP8E4M3Block128EnsureBFloat16BiasOnDevice(weight, bias, k);

    __nv_bfloat16 *cudaBiasData = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *) weight.extraCudaHalfData[0];
    __nv_bfloat16 *cudaInput = (__nv_bfloat16*)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16*)FastllmCudaPrepareOutput(output);

    const bool block32 =
        weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0;
    const size_t packedBytesPerRow =
        FastllmCudaNVFP4Block16E8M0BytesPerRow(m, block32);
    if (FastllmCudaNVFP4UseGemv(n)) {
#ifndef USE_ROCM
        if (block32 && m % 32 == 0) {
            // Use the smallest power-of-two row tile that is useful. Every
            // specialization handles arbitrary counts, including the last tile.
#define FASTLLM_MXFP4_LINEAR_TILE(R) \
            FastllmMxfp4BFloat16LinearSmall<R><<<dim3((k + 7) / 8, (n + R - 1) / R), 128>>>( \
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k, packedBytesPerRow)
            if (n < 2) { FASTLLM_MXFP4_LINEAR_TILE(1); }
            else if (n < 3) { FASTLLM_MXFP4_LINEAR_TILE(2); }
            else { FASTLLM_MXFP4_LINEAR_TILE(4); }
#undef FASTLLM_MXFP4_LINEAR_TILE
        } else
#endif
        if (block32) {
            LaunchFastllmGemmNVFP4Block16<true, true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBiasData, n, m, k, (int)packedBytesPerRow);
        } else {
            LaunchFastllmGemmNVFP4Block16<true>(
                cudaInput, (uint8_t*)weight.cudaData, cudaOutput,
                cudaBiasData, n, m, k, (int)packedBytesPerRow);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    auto fastllmCublasHandle = getFastllmCublasHandle();
    size_t wsBytes = 0;
    bool ownScratch = false;
    __nv_bfloat16 *cudaBF16Weight = (__nv_bfloat16 *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(__nv_bfloat16), &wsBytes, &ownScratch);
    size_t bytesPerRow = (size_t)m * sizeof(__nv_bfloat16);
    int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

    float h_alpha = 1.0f, h_beta = 0.0f;
    cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
    // BF16 output lets cuBLAS reduce partial sums in BF16 even with FP32
    // compute. V4.1 requires FP32 accumulation followed by one BF16 cast.
    // A FP32 destination preserves that boundary without changing the shared
    // cuBLAS handle's math mode or disabling tensor cores.
    fastllm::Data floatOutput(fastllm::DataType::FLOAT32, {n, k});
    if (block32) {
        floatOutput.ToDevice(fastllm::DataDevice::CUDA);
        floatOutput.Allocate();
        CType = CUDA_R_32F;
    }
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    int dequantThreads = std::min(256, m);

    for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
        int kc = std::min(maxRowsPerChunk, k - kOff);
        FastllmCudaNVFP4Block16E8M02BFloat16Kernel <<< kc, dequantThreads >>>(
            (uint8_t*)weight.cudaData + (size_t)kOff * packedBytesPerRow,
            cudaBF16Weight, m, packedBytesPerRow, block32);

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              kc, n, m,
                              &h_alpha, cudaBF16Weight, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              block32 ? (void*)((float*)floatOutput.cudaData + kOff) : (void*)(cudaOutput + kOff), CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (BFloat16MatMulNVFP4Block16E8M0).\n");
            throw("cublas error");
            exit(0);
        }
    }

    if (block32) {
        FastllmFloatToBF16(floatOutput.cudaData, cudaOutput, (size_t)n * k);
    }
    if (cudaBiasData != nullptr) {
        FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
    }

    FastllmReleaseDequantScratch(cudaBF16Weight, ownScratch);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

namespace fastllm {
bool FastllmCudaNativeFp8FusedCanRun(const Data &input,const Data &weight,const Data &bias,const Data &output,bool gate) {
    if(!fastllm_native_prefill::Supported(8))return false;
    if(weight.dataType!=DataType::FP8_E4M3 || weight.IsRepacked || weight.dims.size()!=2 || input.dims.empty() || output.dims.empty() || !bias.dims.empty() || weight.extraCudaData.empty() || !weight.extraCudaData[0])return false;
    int n=weight.dims[0],k=weight.dims[1];if(n<=0 || k<=0 || n%16 || k%16 || weight.blockM<k || weight.blockK!=1)return false;
    int width=gate?n/2:n;uint64_t rows=input.Count(0)/k;
    if(rows>4096 || !fastllm_native_prefill::LinearPrefillEnabled(8, int(rows), n, k))return false;
    if(rows<32 || rows>4096 || input.Count(0)!=rows*k || input.dims.back()!=k || output.dims.back()!=width || output.Count(0)!=rows*width)return false;
    if(input.dataType!=DataType::FLOAT16 || output.dataType!=DataType::FLOAT16)return false;
    int device=0;if(cudaGetDevice(&device)!=cudaSuccess)return false;
    auto dense=[&](const Data &d,size_t align){
        if(d.dataDevice!=DataDevice::CUDA || !d.cudaData || d.multiDeviceData || uintptr_t(d.cudaData)%align || d.strides.size()!=d.dims.size() || (!d.dataDeviceIds.empty() && (d.dataDeviceIds.size()!=1 || d.dataDeviceIds[0]!=device)))return false;
        uint64_t stride=1;for(int i=int(d.dims.size())-1;i>=0;i--){if(d.dims[i]<=0 || d.strides[i]!=stride)return false;stride*=d.dims[i];}return true;
    };
    if(!dense(input,16) || !dense(weight,16) || !dense(output,4))return false;
    auto overlap=[](const Data&a,const Data&b){auto ap=uintptr_t(a.cudaData),bp=uintptr_t(b.cudaData);return ap<bp+b.GetBytes() && bp<ap+a.GetBytes();};
    return !overlap(input,weight) && !overlap(input,output) && !overlap(weight,output);
}
bool FastllmCudaNativeFp8Fused(Data &input,Data &weight,Data &output,bool gate) {
    int n=weight.dims[0],k=weight.dims[1];
    return fastllm_native_prefill::Fp8(static_cast<const half*>(input.cudaData),static_cast<const uint8_t*>(weight.cudaData),static_cast<const float*>(weight.extraCudaData[0]),nullptr,static_cast<half*>(output.cudaData),input.Count(0)/k,n,k,gate?1:2);
}
}

#include "fastllm-dflash-linear-sm70.cuh"
