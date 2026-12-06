//
// Native paged attention kernels (FlashInfer fallback, CUDA-graph capturable).
//
#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include "utils/utils.h"
#include "attention/fastllm-attention-dtype.cuh"
#include "attention/fastllm-fp4-kv.cuh"
#include "attention/fastllm-paged-attention-native.cuh"

#include <algorithm>
#include <cuda_fp8.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// Physical byte cursors avoid dividing each scalar address by pageElements.
// Advancing within a page only increments the packed-data and scale pointers.
struct FastllmFP4PagedCursor {
    size_t packed = 0, scale = 0;
    int pageIndex = 0, offset = 0;
    __device__ __forceinline__ void Map(
        const int32_t *pages, int pageStart, size_t pageElements,
        size_t tokenElements, size_t headOffset) {
        size_t base = (size_t)pages[pageStart + pageIndex] * (pageElements / 16 * 9);
        size_t row = offset * tokenElements + headOffset;
        packed = base + row / 2;
        scale = base + pageElements / 2 + row / 16;
    }
    __device__ __forceinline__ void Init(
        int token, const int32_t *pages, int pageStart, int pageLen,
        size_t pageElements, size_t tokenElements, size_t headOffset) {
        pageIndex = token / pageLen;
        offset = token % pageLen;
        Map(pages, pageStart, pageElements, tokenElements, headOffset);
    }
    __device__ __forceinline__ void Advance(
        int step, const int32_t *pages, int pageStart, int pageLen,
        size_t pageElements, size_t tokenElements, size_t headOffset) {
        offset += step;
        if (offset < pageLen) {
            packed += step * tokenElements / 2;
            scale += step * tokenElements / 16;
        } else {
            pageIndex += offset / pageLen;
            offset %= pageLen;
            Map(pages, pageStart, pageElements, tokenElements, headOffset);
        }
    }
};

template <typename KVType>
__device__ __forceinline__ float FastllmPagedSoftmaxExp(float x) {
    if constexpr (std::is_same_v<KVType, uint8_t>) return exp2f(x);
    else return __expf(x);
}

// Gather paged KV [maxPages, pageLen, numHeads, headDim] -> contiguous HND [numHeads, kvLen, headDim].
template <typename SrcT, int THREAD_PER_BLOCK>
__global__ void FastllmPagedCacheGatherKernel(
    const uint8_t *pagedData,
    const int32_t *pageIndices,
    int numPages,
    int lastPageLen,
    int pageLen,
    int numHeads,
    int headDim,
    int kvLen,
    uint8_t *outData) {
    int totalElements = numHeads * kvLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }
    int head = idx / (kvLen * headDim);
    int remainder = idx % (kvLen * headDim);
    int token = remainder / headDim;
    int dim = remainder % headDim;

    int remaining = token;
    int pageListIdx = 0;
    int offsetInPage = 0;
    for (int p = 0; p < numPages; p++) {
        int len = (p == numPages - 1) ? lastPageLen : pageLen;
        if (remaining < len) {
            pageListIdx = p;
            offsetInPage = remaining;
            break;
        }
        remaining -= len;
    }

    const SrcT *src = (const SrcT*)pagedData;
    half *dst = (half*)outData;
    int pageStride = pageLen * numHeads * headDim;
    int tokenStride = numHeads * headDim;
    int srcOffset = pageIndices[pageListIdx] * pageStride + offsetInPage * tokenStride + head * headDim + dim;
    dst[idx] = __float2half(FastllmAttentionValueToFloat<SrcT>(src[srcOffset]));
}

template <typename SrcT>
static void FastllmCudaPagedCacheGatherContiguous(
    uint8_t *pagedData,
    const int32_t *pageIndices,
    int numPages,
    int lastPageLen,
    int pageLen,
    int numHeads,
    int headDim,
    int kvLen,
    half *outData) {
    int totalElements = numHeads * kvLen * headDim;
    if (totalElements <= 0) {
        return;
    }
    const int THREAD_PER_BLOCK = 256;
    int numBlocks = (totalElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
    FastllmPagedCacheGatherKernel<SrcT, THREAD_PER_BLOCK><<<numBlocks, THREAD_PER_BLOCK>>>(
        pagedData, pageIndices, numPages, lastPageLen, pageLen, numHeads, headDim, kvLen,
        (uint8_t*)outData);
}

static void FastllmCudaPagedCacheGatherToHalf(
    fastllm::Data *pagedKVCache,
    const std::vector<int32_t> &pageIndices,
    int lastPageLen,
    int pageLen,
    int numHeads,
    int headDim,
    int kvLen,
    half *outData) {
    int numPages = (int)pageIndices.size();
    if (numPages <= 0 || kvLen <= 0) {
        return;
    }
    int32_t *pageIndicesGpu = (int32_t*)FastllmCudaMalloc((size_t)numPages * sizeof(int32_t));
    cudaMemcpy(pageIndicesGpu, pageIndices.data(), (size_t)numPages * sizeof(int32_t), cudaMemcpyHostToDevice);
    uint8_t *pagedBytes = (uint8_t*)pagedKVCache->cudaData;
    if (pagedKVCache->dataType == fastllm::DataType::FLOAT16) {
        FastllmCudaPagedCacheGatherContiguous<half>(pagedBytes, pageIndicesGpu, numPages, lastPageLen,
                                                    pageLen, numHeads, headDim, kvLen, outData);
    } else if (pagedKVCache->dataType == fastllm::DataType::BFLOAT16) {
        FastllmCudaPagedCacheGatherContiguous<__nv_bfloat16>(pagedBytes, pageIndicesGpu, numPages, lastPageLen,
                                                             pageLen, numHeads, headDim, kvLen, outData);
    } else if (pagedKVCache->dataType == fastllm::DataType::FP8_E4M3) {
        FastllmCudaPagedCacheGatherContiguous<__nv_fp8_e4m3>(pagedBytes, pageIndicesGpu, numPages, lastPageLen,
                                                             pageLen, numHeads, headDim, kvLen, outData);
    } else {
        FastllmCudaFree(pageIndicesGpu);
        printf("FastllmCudaPagedCacheGatherToHalf: unsupported paged KV cache dataType=%d\n",
               (int)pagedKVCache->dataType);
        exit(0);
    }
    FastllmCudaFree(pageIndicesGpu);
}

template <typename SrcT>
__global__ void FastllmPagedCacheGatherHeadRangeKernel(
    const uint8_t *pagedData,
    const int32_t *pageIndices,
    int kvStart,
    int chunkLen,
    int pageLen,
    int numHeads,
    int headDim,
    int kvHead,
    half *outData) {
    int totalElements = chunkLen * headDim;
    constexpr int kVector = std::is_same_v<SrcT, uint8_t> ? 8 : 1;
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * kVector;
    if (idx >= totalElements) {
        return;
    }
    int tokenInChunk = idx / headDim;
    int dim = idx - tokenInChunk * headDim;
    int token = kvStart + tokenInChunk;
    int pageListIdx = token / pageLen;
    int offsetInPage = token - pageListIdx * pageLen;

    const SrcT *src = (const SrcT*)pagedData;
    size_t pageStride = (size_t)pageLen * numHeads * headDim;
    size_t tokenStride = (size_t)numHeads * headDim;
    size_t srcOffset = (size_t)pageIndices[pageListIdx] * pageStride +
                       (size_t)offsetInPage * tokenStride +
                       (size_t)kvHead * headDim + dim;
    if constexpr (std::is_same_v<SrcT, uint8_t>) {
        size_t pageBase = (size_t)pageIndices[pageListIdx] * (pageStride / 16 * 9);
        size_t row = (size_t)offsetInPage * tokenStride + (size_t)kvHead * headDim + dim;
        float values[8];
        FastllmReadFP4KVVector<8>(pagedData + pageBase + row / 2,
            pagedData + pageBase + pageStride / 2 + row / 16, values);
        union { uint4 raw; half2 values[4]; } packed;
        #pragma unroll
        for (int i = 0; i < 4; ++i) packed.values[i] = __floats2half2_rn(values[2*i], values[2*i+1]);
        *reinterpret_cast<uint4 *>(outData + idx) = packed.raw;
    } else {
        outData[idx] = __float2half(FastllmAttentionValueToFloat(src[srcOffset]));
    }
}

static bool FastllmCudaPagedCacheGatherHeadRangeToHalf(
    fastllm::Data *pagedKVCache,
    const int32_t *pageIndicesGpu,
    int kvStart,
    int chunkLen,
    int pageLen,
    int numHeads,
    int headDim,
    int kvHead,
    half *outData) {
    if (chunkLen <= 0) {
        return true;
    }
    int totalElements = chunkLen * headDim;
    const int THREAD_PER_BLOCK = 256;
    int numBlocks = (totalElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
    uint8_t *pagedBytes = (uint8_t*)pagedKVCache->cudaData;
    if (pagedKVCache->dataType == fastllm::DataType::FLOAT16) {
        FastllmPagedCacheGatherHeadRangeKernel<half><<<numBlocks, THREAD_PER_BLOCK>>>(
            pagedBytes, pageIndicesGpu, kvStart, chunkLen, pageLen, numHeads, headDim, kvHead, outData);
    } else if (pagedKVCache->dataType == fastllm::DataType::BFLOAT16) {
        FastllmPagedCacheGatherHeadRangeKernel<__nv_bfloat16><<<numBlocks, THREAD_PER_BLOCK>>>(
            pagedBytes, pageIndicesGpu, kvStart, chunkLen, pageLen, numHeads, headDim, kvHead, outData);
    } else if (pagedKVCache->dataType == fastllm::DataType::FP8_E4M3) {
        FastllmPagedCacheGatherHeadRangeKernel<__nv_fp8_e4m3><<<numBlocks, THREAD_PER_BLOCK>>>(
            pagedBytes, pageIndicesGpu, kvStart, chunkLen, pageLen, numHeads, headDim, kvHead, outData);
    } else if (pagedKVCache->dataType == fastllm::DataType::FP4_E2M1) {
        int fp4Blocks = (totalElements / 8 + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
        FastllmPagedCacheGatherHeadRangeKernel<uint8_t><<<fp4Blocks, THREAD_PER_BLOCK>>>(
            pagedBytes, pageIndicesGpu, kvStart, chunkLen, pageLen, numHeads, headDim, kvHead, outData);
    } else {
        printf("FastllmCudaPagedCacheGatherHeadRangeToHalf: unsupported paged KV cache dataType=%d\n",
               (int)pagedKVCache->dataType);
        return false;
    }
    return true;
}

template <typename SrcT>
__global__ void FastllmPagedGatherQHeadToHalfKernel(
    const SrcT *qData,
    int qoLen,
    int headDim,
    int tokenStride,
    half *outData) {
    int totalElements = qoLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }
    int token = idx / headDim;
    int dim = idx - token * headDim;
    outData[idx] = __float2half(FastllmAttentionValueToFloat<SrcT>(
        qData[(size_t)token * tokenStride + dim]));
}

template <typename SrcT>
__global__ void FastllmPagedGatherQHeadGroupToHalfKernel(
    const SrcT *qData,
    int firstHead,
    int group,
    int qoLen,
    int headDim,
    int headStride,
    int tokenStride,
    half *outData) {
    int totalElements = group * qoLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }
    int row = idx / headDim;
    int dim = idx - row * headDim;
    int g = row / qoLen;
    int token = row - g * qoLen;
    outData[idx] = __float2half(FastllmAttentionValueToFloat<SrcT>(
        qData[(size_t)(firstHead + g) * headStride +
              (size_t)token * tokenStride + dim]));
}

template <typename DstT>
__global__ void FastllmPagedStoreHeadFromFloatKernel(
    const float *srcData,
    DstT *outData,
    int qoLen,
    int headDim,
    int tokenStride) {
    int totalElements = qoLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }
    int token = idx / headDim;
    int dim = idx - token * headDim;
    outData[(size_t)token * tokenStride + dim] =
        FastllmAttentionFloatToValue<DstT>(srcData[idx]);
}

template <typename DstT>
__global__ void FastllmPagedStoreHeadGroupFromFloatKernel(
    const float *srcData,
    DstT *outData,
    int firstHead,
    int group,
    int qoLen,
    int headDim,
    int headStride,
    int tokenStride) {
    int totalElements = group * qoLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }
    int row = idx / headDim;
    int dim = idx - row * headDim;
    int g = row / qoLen;
    int token = row - g * qoLen;
    outData[(size_t)(firstHead + g) * headStride +
            (size_t)token * tokenStride + dim] =
        FastllmAttentionFloatToValue<DstT>(srcData[idx]);
}

__global__ void FastllmPagedCublasInitBlockAtten(float *sum0, float *max0, float *sum1, float *max1, int len) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < len) {
        sum0[i] = sum1[i] = 0.0f;
        max0[i] = max1[i] = -10000.0f;
    }
}

__global__ void FastllmPagedCublasAttnBlockUpdateFloat(float *data, int m, int stride,
                                                       float *lastMax, float *lastSum,
                                                       float *curMax, float *curSum) {
    __shared__ float scale;
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    if (tid == 0) {
        float diff = fminf(lastMax[bid] - curMax[bid], 0.f);
        float oldSum = lastSum[bid] * expf(diff);
        scale = (curSum[bid] > 1e-10f) ? (oldSum / curSum[bid]) : 0.0f;
        lastSum[bid] = curSum[bid];
        lastMax[bid] = curMax[bid];
    }
    __syncthreads();

    for (int i = tid; i < m; i += blockDim.x) {
        data[(size_t)bid * stride + i] *= scale;
    }
}

template <int THREAD_PER_BLOCK>
__device__ void FastllmPagedCublasSoftmaxCausalFunc(half *input, half *output, int visible, int totalChannels,
                                                    float *maxp, float *sump) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    if (visible <= 0) {
        for (int i = tid; i < totalChannels; i += THREAD_PER_BLOCK) {
            output[i] = __float2half_rn(0.0f);
        }
        return;
    }
    if constexpr (THREAD_PER_BLOCK == 256) {
        if ((totalChannels & 7) == 0 && totalChannels <= 2048 &&
            ((uintptr_t(input) | uintptr_t(output)) & 15u) == 0u) {
            const int numVecs = totalChannels >> 3;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int baseCol = tid << 3;
            float vals[8];
            float localMax = -1e10f;
            if (tid < numVecs) {
                if (baseCol < visible) {
                    const uint4 iv = reinterpret_cast<const uint4 *>(input)[tid];
                    const half2 *ih = reinterpret_cast<const half2 *>(&iv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 f = __half22float2(ih[k]);
                        const int c0 = baseCol + 2 * k;
                        vals[2 * k + 0] = (c0 < visible) ? f.x : -1e10f;
                        vals[2 * k + 1] = (c0 + 1 < visible) ? f.y : -1e10f;
                        if (c0 < visible) localMax = fmaxf(localMax, f.x);
                        if (c0 + 1 < visible) localMax = fmaxf(localMax, f.y);
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, o));
            if (lane == 0) sdata[warp] = localMax;
            __syncthreads();
            float maxV = (lane < 8) ? sdata[lane] : -1e10f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) maxV = fmaxf(maxV, __shfl_xor_sync(0xffffffffu, maxV, o));
            if (tid == 0) sdata[0] = fmaxf(maxp[0], maxV);
            __syncthreads();
            maxV = sdata[0];

            constexpr float LOG2E = 1.4426950408889634f;
            const float maxLog2 = maxV * LOG2E;
            float localSum = 0.0f;
            if (tid < numVecs && baseCol < visible) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float e = (baseCol + k < visible) ? exp2f(vals[k] * LOG2E - maxLog2) : 0.0f;
                    vals[k] = e;
                    localSum += e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) localSum += __shfl_xor_sync(0xffffffffu, localSum, o);
            if (lane == 0) sdata[warp] = localSum;
            __syncthreads();
            float sumV = (lane < 8) ? sdata[lane] : 0.0f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sumV += __shfl_xor_sync(0xffffffffu, sumV, o);
            if (tid == 0) {
                if (fabsf(sumV) < 1e-6f) sumV = 0.0001f;
                sump[0] = sump[0] * expf(maxp[0] - maxV) + sumV;
                sdata[0] = sump[0];
                maxp[0] = maxV;
            }
            __syncthreads();
            const float invSum = 1.0f / sdata[0];
            if (tid < numVecs) {
                if (baseCol < visible) {
                    uint4 ov;
                    half2 *oh = reinterpret_cast<half2 *>(&ov);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        oh[k] = __floats2half2_rn(vals[2 * k + 0] * invSum, vals[2 * k + 1] * invSum);
                    }
                    reinterpret_cast<uint4 *>(output)[tid] = ov;
                } else {
                    reinterpret_cast<uint4 *>(output)[tid] = make_uint4(0, 0, 0, 0);
                }
            }
            return;
        }
    }
    float maxValue = -1e10f;
    for (int i = tid; i < visible; i += THREAD_PER_BLOCK) {
        maxValue = max(maxValue, (float)input[i]);
    }
    sdata[tid] = maxValue;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        sdata[0] = max(maxp[0], sdata[0]);
    }
    __syncthreads();
    float maxV = sdata[0];
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < visible; i += THREAD_PER_BLOCK) {
        sum += expf((float)input[i] - maxV);
    }
    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (fabsf(sdata[0]) < 1e-6f) {
            sdata[0] = 0.0001f;
        }
        sump[0] = sump[0] * expf(maxp[0] - maxV) + sdata[0];
        sdata[0] = sump[0];
        maxp[0] = maxV;
    }
    __syncthreads();

    float invSum = 1.0f / sdata[0];
    for (int i = tid; i < visible; i += THREAD_PER_BLOCK) {
        output[i] = (half)(expf((float)input[i] - maxV) * invSum);
    }
    for (int i = visible + tid; i < totalChannels; i += THREAD_PER_BLOCK) {
        output[i] = __float2half_rn(0.0f);
    }
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmPagedCublasSoftmaxWithCausalMask(half *input, half *output, int outer,
                                                        int channels, int base,
                                                        float *maxp, float *sump) {
    int o = blockIdx.x;
    int visible = o + base + 1;
    if (visible < 0) {
        visible = 0;
    }
    if (visible > channels) {
        visible = channels;
    }
    FastllmPagedCublasSoftmaxCausalFunc<THREAD_PER_BLOCK>(
        input + (size_t)o * channels, output + (size_t)o * channels, visible, channels,
        maxp + o, sump + o);
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmPagedCublasSoftmaxWithGroupedCausalMask(
    half *input,
    half *output,
    int outer,
    int qoLen,
    int channels,
    int base,
    float *maxp,
    float *sump) {
    int o = blockIdx.x;
    int queryToken = o % qoLen;
    int visible = queryToken + base + 1;
    if (visible < 0) {
        visible = 0;
    }
    if (visible > channels) {
        visible = channels;
    }
    FastllmPagedCublasSoftmaxCausalFunc<THREAD_PER_BLOCK>(
        input + (size_t)o * channels,
        output + (size_t)o * channels,
        visible, channels, maxp + o, sump + o);
}

static size_t FastllmPagedAlignWorkspaceOffset(size_t offset) {
    const size_t align = 256;
    return ((offset + align - 1) / align) * align;
}

static int FastllmPagedCublasChunkSizeFromEnv(int fallback) {
    const char *env = std::getenv("FASTLLM_PAGED_CUBLAS_CHUNK");
    if (env == nullptr || env[0] == '\0') {
        return fallback;
    }
    int value = atoi(env);
    if (value <= 0) {
        return fallback;
    }
    return value;
}

static int FastllmPagedCublasLinearKvChunkSizeFromEnv(int fallback) {
    const char *env = std::getenv("FASTLLM_PAGED_CUBLAS_LINEAR_KV_CHUNK");
    if (env != nullptr && env[0] != '\0') {
        int value = atoi(env);
        return value > 0 ? value : fallback;
    }
    // Keep the existing global knob as an override for users that already
    // tune all paged cuBLAS paths together.  The dedicated knob lets the
    // contiguous short-query path use a larger chunk without inflating the
    // O(qoLen * chunk) prefill workspace.
    return FastllmPagedCublasChunkSizeFromEnv(fallback);
}

static bool FastllmPagedCublasGroupedGqaEnabled() {
    const char *env = std::getenv("FASTLLM_PAGED_CUBLAS_GROUPED_GQA");
    return env == nullptr || env[0] != '0';
}

static bool FastllmPagedCublasLinearKvEnabled() {
    const char *env = std::getenv("FASTLLM_PAGED_CUBLAS_LINEAR_KV");
    if (env != nullptr && env[0] != '\0') {
        return env[0] != '0';
    }
    // This predicate is evaluated once per attention layer in the MTP hot
    // path. Device properties are invariant for a worker thread, so avoid a
    // CUDA runtime query on every layer while retaining the environment
    // override above for A/B and emergency fallback.
    static thread_local int defaultEnabled = -1;
    if (defaultEnabled < 0) {
        defaultEnabled = FastllmCudaRuntimeArch() == 70 ? 1 : 0;
    }
    return defaultEnabled != 0;
}

static int FastllmPagedLinearPageDirection(const std::vector<int32_t> &pageIndices) {
    if (pageIndices.empty()) {
        return 0;
    }
    if (pageIndices.size() == 1) {
        return 1;
    }
    int direction = pageIndices[1] == pageIndices[0] + 1 ? 1 :
                    pageIndices[1] == pageIndices[0] - 1 ? -1 : 0;
    if (direction == 0) {
        return 0;
    }
    for (size_t i = 1; i < pageIndices.size(); i++) {
        if (pageIndices[i] != pageIndices[0] + direction * (int32_t)i) {
            return 0;
        }
    }
    return direction;
}

struct FastllmPagedPhysicalRun {
    int firstPage;
    int pageCount;
};

static std::vector<FastllmPagedPhysicalRun> FastllmPagedPhysicalPrefixRuns(
    const std::vector<int32_t> &pageIndices, int pageCount, size_t &logicalRunCount) {
    std::vector<FastllmPagedPhysicalRun> runs;
    runs.reserve(std::min(pageCount, 16));
    for (int first = 0; first < pageCount;) {
        int end = first + 1;
        int direction = 0;
        if (end < pageCount) {
            int delta = pageIndices[end] - pageIndices[first];
            if (delta == 1 || delta == -1) {
                direction = delta;
            }
        }
        if (direction != 0) {
            while (end < pageCount &&
                   pageIndices[end] == pageIndices[end - 1] + direction) {
                end++;
            }
        }
        runs.push_back({std::min(pageIndices[first], pageIndices[end - 1]), end - first});
        first = end;
    }
    logicalRunCount = runs.size();
    // Only fully visible prefix pages may be reordered. Coalesce physical
    // neighbors before estimating cost: many logical runs can be one span.
    std::sort(runs.begin(), runs.end(),
              [](const FastllmPagedPhysicalRun &a, const FastllmPagedPhysicalRun &b) {
                  return a.firstPage < b.firstPage;
              });
    size_t merged = 0;
    for (const auto &run : runs) {
        if (merged > 0 && runs[merged - 1].firstPage + runs[merged - 1].pageCount == run.firstPage) {
            runs[merged - 1].pageCount += run.pageCount;
        } else {
            runs[merged++] = run;
        }
    }
    runs.resize(merged);
    return runs;
}

static bool FastllmCudaPagedAttentionNativeChunkedCublasRaw(
    void *qData,
    fastllm::DataType qType,
    int H,
    int qoLen,
    int qDim,
    int qHeadStride,
    int qTokenStride,
    const std::vector<int32_t> &pageIndices,
    const int32_t *pageIndicesGpuIn,
    int lastPageLen,
    fastllm::Data *pagedKVCacheK,
    fastllm::Data *pagedKVCacheV,
    int pageLen,
    int numKvHeads,
    int headDim,
    void *outData,
    fastllm::DataType outType,
    int outHeadStride,
    int outTokenStride,
    int group,
    float scale) {
    if (qData == nullptr || outData == nullptr) {
        return false;
    }
    bool qIsHalf = qType == fastllm::DataType::FLOAT16;
    bool qIsBf16 = qType == fastllm::DataType::BFLOAT16;
    bool outIsHalf = outType == fastllm::DataType::FLOAT16;
    bool outIsBf16 = outType == fastllm::DataType::BFLOAT16;
    if ((!qIsHalf && !qIsBf16) || (!outIsHalf && !outIsBf16)) {
        printf("FastllmCudaPagedAttentionNativeChunkedCublas: unsupported q/out dataType=%d/%d\n",
               (int)qType, (int)outType);
        return false;
    }
    int numPages = (int)pageIndices.size();
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLen) : 0;
    if (numPages <= 0 || kvLen <= 0) {
        return false;
    }
    if (qoLen <= 0 || qDim != headDim || H != group * numKvHeads ||
        qHeadStride <= 0 || qTokenStride < headDim ||
        outHeadStride < headDim || outTokenStride < headDim) {
        return false;
    }

    bool ownPageIndices = false;
    int32_t *pageIndicesGpu = (int32_t*)pageIndicesGpuIn;
    if (pageIndicesGpu == nullptr) {
        pageIndicesGpu = (int32_t*)FastllmCudaMalloc((size_t)numPages * sizeof(int32_t));
        cudaMemcpy(pageIndicesGpu, pageIndices.data(), (size_t)numPages * sizeof(int32_t), cudaMemcpyHostToDevice);
        ownPageIndices = true;
    }

    // MTP verifies only a handful of tokens.  Treat all query heads sharing a
    // KV head as the N dimension of one GEMM so cuBLAS can reuse the same K/V
    // tiles instead of launching and rereading them once per GQA head.
    const bool useGroupedGqa = FastllmPagedCublasGroupedGqaEnabled() &&
        group > 1 && group <= 8 && qoLen <= 8 && group * qoLen <= 64;
    const int groupedRows = useGroupedGqa ? group * qoLen : qoLen;

    // Paged KV is laid out as [page, token, kv_head, dim].  For the tested
    // SM70 Qwen3.5 MTP shapes (single GPU or TP2), consecutive FP16 pages can
    // be exposed directly to cuBLAS with tokenStride as the leading dimension. The page allocator
    // alternates between ascending and descending runs after a request is
    // released; both directions are handled below. On SM70, fragmented,
    // fully-visible prefix pages are also coalesced into physical runs.
    // Cache dtypes needing conversion retain the gather path.
    // Extra prefix/tail GEMMs can outweigh gathering on short reversed page
    // lists. Extend the four-KV-head single-GPU path only from 8K onward.
    const bool linearKvHeads = numKvHeads == 2 || (numKvHeads == 4 && kvLen >= 8192);
    const bool linearKvShape = useGroupedGqa &&
        group == 6 && linearKvHeads && headDim == 256 &&
        qoLen <= pageLen &&
        pagedKVCacheK->dataType == fastllm::DataType::FLOAT16 &&
        pagedKVCacheV->dataType == fastllm::DataType::FLOAT16;
    // Keep the new four-head policy on SM70 even with the environment override.
    // Check the existing enable gate first to avoid per-layer device queries
    // on architectures where direct reads are disabled by default.
    const bool linearKvCandidate = linearKvShape && FastllmPagedCublasLinearKvEnabled() &&
        (numKvHeads == 2 || FastllmCudaRuntimeArch() == 70);
    const int linearPageDirection = linearKvCandidate ?
        FastllmPagedLinearPageDirection(pageIndices) : 0;
    const int fullyVisiblePages = pageLen > 0 ? std::max(0, std::min(
        numPages, (kvLen - qoLen) / pageLen)) : 0;
    const int linearChunk = FastllmPagedCublasLinearKvChunkSizeFromEnv(32768);
    const int gatherChunk = FastllmPagedCublasChunkSizeFromEnv(8192);
    std::vector<FastllmPagedPhysicalRun> prefixRuns;
    bool useLinearKv = linearKvCandidate && linearPageDirection != 0;
    if (linearKvCandidate && linearPageDirection == 0) {
        size_t logicalRunCount = 0;
        prefixRuns = FastllmPagedPhysicalPrefixRuns(pageIndices, fullyVisiblePages, logicalRunCount);
        // Retain the established small-run path: on medium contexts, fewer
        // gathered blocks can still cost more than direct reads.
        useLinearKv = logicalRunCount <= 8;
        if (!useLinearKv) {
            long long directBlocks = 0;
            for (const auto &run : prefixRuns) {
                directBlocks += ((long long)run.pageCount * pageLen + linearChunk - 1) / linearChunk;
            }
            // Include the causal tail, which must retain logical page order.
            for (int page = fullyVisiblePages; page < numPages; page++) {
                int tokens = page == numPages - 1 ? lastPageLen : pageLen;
                directBlocks += ((long long)tokens + linearChunk - 1) / linearChunk;
            }
            const long long gatherBlocks = ((long long)kvLen + gatherChunk - 1) / gatherChunk;
            // Extend direct reads when coalescing avoids extra GEMM/softmax
            // launches. Truly scattered pages retain bounded gathering.
            // With four KV heads, avoiding the gather traffic pays for a few
            // additional direct GEMMs on long contexts. Prefix reuse and a
            // causal tail crossing a page boundary can otherwise move the
            // same request repeatedly across the strict block-count cutoff.
            const long long directBlockBudget = numKvHeads == 4 && kvLen >= 32768 ?
                gatherBlocks + gatherBlocks / 2 : gatherBlocks;
            useLinearKv = directBlocks <= directBlockBudget;
        }
    }

    const int configuredChunk = useLinearKv ? linearChunk : gatherChunk;
    // There is no benefit in reserving workspace beyond the current KV
    // length, especially for short requests using the larger linear-KV
    // decode default.
    const int targetChunk = std::min(configuredChunk, kvLen);
    size_t wsBytes = 0;
    bool wsOwn = false;
    size_t stateBytes = FastllmPagedAlignWorkspaceOffset((size_t)group * qoLen * sizeof(float));
    size_t qScratchBytes = (qIsBf16 || useGroupedGqa) ?
        FastllmPagedAlignWorkspaceOffset((size_t)groupedRows * headDim * sizeof(half)) : 0;
    size_t outFloatScratchBytes =
        FastllmPagedAlignWorkspaceOffset((size_t)group * qoLen * headDim * sizeof(float));
    auto chunkWorkspaceBytes = [&](int chunk) -> size_t {
        size_t bytes = 0;
        if (!useLinearKv) {
            bytes += FastllmPagedAlignWorkspaceOffset((size_t)chunk * headDim * sizeof(half));
            bytes += FastllmPagedAlignWorkspaceOffset((size_t)chunk * headDim * sizeof(half));
        }
        bytes += FastllmPagedAlignWorkspaceOffset((size_t)groupedRows * chunk * sizeof(half));
        return bytes;
    };
    size_t fixedBytes = stateBytes * 4 + qScratchBytes + outFloatScratchBytes;
    size_t needBytes = fixedBytes + chunkWorkspaceBytes(targetChunk) + 1024;
    uint8_t *workspace = (uint8_t*)FastllmBorrowCudaTempBuffer(needBytes, &wsBytes, &wsOwn);
    if (workspace == nullptr || wsBytes <= fixedBytes + 1024) {
        if (ownPageIndices) {
            FastllmCudaFree(pageIndicesGpu);
        }
        FastllmReleaseCudaTempBuffer(workspace, wsOwn);
        return false;
    }
    size_t availableChunkBytes = wsBytes - fixedBytes - 1024;
    int low = 0, high = targetChunk;
    while (low < high) {
        int mid = low + (high - low + 1) / 2;
        if (chunkWorkspaceBytes(mid) <= availableChunkBytes) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    int maxChunk = low;
    if (maxChunk <= 0) {
        if (ownPageIndices) {
            FastllmCudaFree(pageIndicesGpu);
        }
        FastllmReleaseCudaTempBuffer(workspace, wsOwn);
        return false;
    }

    size_t offset = 0;
    half *kChunk = nullptr;
    half *vChunk = nullptr;
    if (!useLinearKv) {
        kChunk = (half*)(workspace + offset);
        offset += FastllmPagedAlignWorkspaceOffset((size_t)maxChunk * headDim * sizeof(half));
        vChunk = (half*)(workspace + offset);
        offset += FastllmPagedAlignWorkspaceOffset((size_t)maxChunk * headDim * sizeof(half));
    }
    half *qk = (half*)(workspace + offset);
    offset += FastllmPagedAlignWorkspaceOffset((size_t)groupedRows * maxChunk * sizeof(half));
    float *lastSum = (float*)(workspace + offset);
    offset += stateBytes;
    float *lastMax = (float*)(workspace + offset);
    offset += stateBytes;
    float *currentSum = (float*)(workspace + offset);
    offset += stateBytes;
    float *currentMax = (float*)(workspace + offset);
    offset += stateBytes;
    half *qHalfScratch = (qIsBf16 || useGroupedGqa) ?
        (half*)(workspace + offset) : nullptr;
    offset += qScratchBytes;
    float *outFloatScratch = (float*)(workspace + offset);

    half beta = __float2half_rn(0.0f);
    half hscale = __float2half_rn(scale);
    float oneFloat = 1.0f;
    auto handle = getFastllmCublasHandle();
    bool ok = true;

    const size_t linearPageStride = (size_t)pageLen * numKvHeads * headDim;
    const size_t linearTokenStride = (size_t)numKvHeads * headDim;
    const half *linearK = useLinearKv ? (const half*)pagedKVCacheK->cudaData : nullptr;
    const half *linearV = useLinearKv ? (const half*)pagedKVCacheV->cudaData : nullptr;
    struct LinearKvChunk {
        int logicalStart;
        int length;
        size_t physicalOffset;
    };
    std::vector<LinearKvChunk> linearKvChunks;
    if (useLinearKv) {
        linearKvChunks.reserve((kvLen + maxChunk - 1) / maxChunk + 2);
        auto appendLinearRange = [&](int logicalStart, int tokens, size_t physicalOffset) {
            for (int start = 0; start < tokens; start += maxChunk) {
                linearKvChunks.push_back({
                    logicalStart + start,
                    std::min(maxChunk, tokens - start),
                    physicalOffset + (size_t)start * linearTokenStride
                });
            }
        };
        if (linearPageDirection > 0) {
            appendLinearRange(0, kvLen, (size_t)pageIndices[0] * linearPageStride);
        } else {
            // Only fully visible prefix pages may be reduced in physical
            // order. Descending pages form one run; fragmented pages reuse
            // the coalesced runs used for the cost estimate above.
            if (linearPageDirection < 0) {
                if (fullyVisiblePages > 0) {
                    appendLinearRange(0, fullyVisiblePages * pageLen,
                        (size_t)pageIndices[fullyVisiblePages - 1] * linearPageStride);
                }
            } else {
                int logicalStart = 0;
                for (const auto &run : prefixRuns) {
                    int runTokens = run.pageCount * pageLen;
                    appendLinearRange(logicalStart, runTokens, (size_t)run.firstPage * linearPageStride);
                    logicalStart += runTokens;
                }
            }
            // qoLen <= pageLen leaves at most two causal-tail pages. Preserve
            // their logical order, including queries crossing a page boundary.
            for (int page = fullyVisiblePages; page < numPages; page++) {
                int tokens = page == numPages - 1 ? lastPageLen : pageLen;
                appendLinearRange(page * pageLen, tokens, (size_t)pageIndices[page] * linearPageStride);
            }
        }
    }

    for (int kvh = 0; kvh < numKvHeads && ok; kvh++) {
        int stateLen = group * qoLen;
        int initThreads = std::min(256, std::max(1, stateLen));
        FastllmPagedCublasInitBlockAtten<<<(stateLen + initThreads - 1) / initThreads, initThreads>>>(
            lastSum, lastMax, currentSum, currentMax, stateLen);

        half *groupedQ = nullptr;
        if (useGroupedGqa) {
            int firstHead = kvh * group;
            bool directHalf = qIsHalf && qTokenStride == headDim &&
                qHeadStride == qoLen * headDim;
            if (directHalf) {
                groupedQ = (half*)qData + (size_t)firstHead * qHeadStride;
            } else {
                const int THREAD_PER_BLOCK = 256;
                int qElements = groupedRows * headDim;
                int qBlocks = (qElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
                if (qIsHalf) {
                    FastllmPagedGatherQHeadGroupToHalfKernel<half><<<qBlocks, THREAD_PER_BLOCK>>>(
                        (half*)qData, firstHead, group, qoLen, headDim,
                        qHeadStride, qTokenStride, qHalfScratch);
                } else {
                    FastllmPagedGatherQHeadGroupToHalfKernel<__nv_bfloat16><<<qBlocks, THREAD_PER_BLOCK>>>(
                        (__nv_bfloat16*)qData, firstHead, group, qoLen, headDim,
                        qHeadStride, qTokenStride, qHalfScratch);
                }
                groupedQ = qHalfScratch;
            }
        }

        int chunkCount = useLinearKv ? (int)linearKvChunks.size() :
            (kvLen + maxChunk - 1) / maxChunk;
        for (int chunkIndex = 0; chunkIndex < chunkCount && ok; chunkIndex++) {
            int kvStart = useLinearKv ? linearKvChunks[chunkIndex].logicalStart :
                chunkIndex * maxChunk;
            int chunkLen = useLinearKv ? linearKvChunks[chunkIndex].length :
                std::min(maxChunk, kvLen - kvStart);
            const half *kInput = kChunk;
            const half *vInput = vChunk;
            int kvLeadingDim = headDim;
            if (useLinearKv) {
                size_t base = linearKvChunks[chunkIndex].physicalOffset +
                              (size_t)kvh * headDim;
                kInput = linearK + base;
                vInput = linearV + base;
                kvLeadingDim = (int)linearTokenStride;
            } else {
                ok = FastllmCudaPagedCacheGatherHeadRangeToHalf(
                    pagedKVCacheK, pageIndicesGpu, kvStart, chunkLen, pageLen,
                    numKvHeads, headDim, kvh, kChunk);
                ok = ok && FastllmCudaPagedCacheGatherHeadRangeToHalf(
                    pagedKVCacheV, pageIndicesGpu, kvStart, chunkLen, pageLen,
                    numKvHeads, headDim, kvh, vChunk);
                if (!ok) {
                    break;
                }
            }

            if (useGroupedGqa) {
                cublasStatus_t status = cublasHgemm(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    chunkLen, groupedRows, headDim, &hscale,
                    kInput, kvLeadingDim,
                    groupedQ, headDim,
                    &beta,
                    qk, chunkLen);
                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("FastllmCudaPagedAttentionNativeChunkedCublas: grouped cublas qk failed, status=%d\n",
                           (int)status);
                    ok = false;
                    break;
                }

                const bool singleChunk = kvStart == 0 && chunkLen == kvLen;
                float *softmaxMax = singleChunk ? lastMax : currentMax;
                float *softmaxSum = singleChunk ? lastSum : currentSum;
                FastllmPagedCublasSoftmaxWithGroupedCausalMask<256><<<groupedRows, 256>>>(
                    qk, qk, groupedRows, qoLen, chunkLen,
                    kvLen - qoLen - kvStart, softmaxMax, softmaxSum);

                if (kvStart > 0) {
                    FastllmPagedCublasAttnBlockUpdateFloat<<<groupedRows, 128>>>(
                        outFloatScratch, headDim, headDim,
                        lastMax, lastSum, currentMax, currentSum);
                } else if (!singleChunk) {
                    cudaMemcpyAsync(lastMax, currentMax,
                                    (size_t)groupedRows * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    cudaStreamPerThread);
                    cudaMemcpyAsync(lastSum, currentSum,
                                    (size_t)groupedRows * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    cudaStreamPerThread);
                }

                float currentScale = kvStart > 0 ? 1.0f : 0.0f;
                status = cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    headDim, groupedRows, chunkLen, &oneFloat,
                    vInput, CUDA_R_16F, kvLeadingDim,
                    qk, CUDA_R_16F, chunkLen,
                    &currentScale,
                    outFloatScratch, CUDA_R_32F, headDim,
                    CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("FastllmCudaPagedAttentionNativeChunkedCublas: grouped cublas pv failed, status=%d\n",
                           (int)status);
                    ok = false;
                }
                continue;
            }

            for (int g = 0; g < group; g++) {
                int h = kvh * group + g;
                float *lastSumH = lastSum + (size_t)g * qoLen;
                float *lastMaxH = lastMax + (size_t)g * qoLen;
                float *currentSumH = currentSum + (size_t)g * qoLen;
                float *currentMaxH = currentMax + (size_t)g * qoLen;
                half *qHead = nullptr;
                int qLdb = qTokenStride;
                if (qIsHalf) {
                    qHead = (half*)qData + (size_t)h * qHeadStride;
                } else {
                    const int THREAD_PER_BLOCK = 256;
                    int qBlocks = (qoLen * headDim + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
                    const __nv_bfloat16 *qHeadBf16 =
                        (__nv_bfloat16*)qData + (size_t)h * qHeadStride;
                    FastllmPagedGatherQHeadToHalfKernel<__nv_bfloat16><<<qBlocks, THREAD_PER_BLOCK>>>(
                        qHeadBf16, qoLen, headDim, qTokenStride, qHalfScratch);
                    qHead = qHalfScratch;
                    qLdb = headDim;
                }
                float *outH = outFloatScratch + (size_t)g * qoLen * headDim;
                int outStrideForCublas = headDim;

                cublasStatus_t status = cublasHgemm(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    chunkLen, qoLen, headDim, &hscale,
                    kInput, kvLeadingDim,
                    qHead, qLdb,
                    &beta,
                    qk, chunkLen);
                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("FastllmCudaPagedAttentionNativeChunkedCublas: cublas qk failed, status=%d\n",
                           (int)status);
                    ok = false;
                    break;
                }

                // A single KV chunk has no later online-softmax merge. Write
                // its state directly to the final buffers and avoid two tiny
                // D2D handoff operations per query head.
                const bool singleChunk = kvStart == 0 && chunkLen == kvLen;
                float *softmaxMaxH = singleChunk ? lastMaxH : currentMaxH;
                float *softmaxSumH = singleChunk ? lastSumH : currentSumH;
                FastllmPagedCublasSoftmaxWithCausalMask<256><<<qoLen, 256>>>(
                    qk, qk, qoLen, chunkLen, kvLen - qoLen - kvStart,
                    softmaxMaxH, softmaxSumH);

                if (kvStart > 0) {
                    FastllmPagedCublasAttnBlockUpdateFloat<<<qoLen, 128>>>(
                        outH, headDim, outStrideForCublas, lastMaxH, lastSumH, currentMaxH, currentSumH);
                } else if (!singleChunk) {
                    // Keep the first-chunk state handoff on the PTDS.  The
                    // synchronous D2D copies used to drain all preceding QK
                    // and softmax work once per query head, leaving large GPU
                    // bubbles in small speculative-verify prefills.
                    cudaMemcpyAsync(lastMaxH, currentMaxH,
                                    (size_t)qoLen * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    cudaStreamPerThread);
                    cudaMemcpyAsync(lastSumH, currentSumH,
                                    (size_t)qoLen * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    cudaStreamPerThread);
                }

                float currentScale = kvStart > 0 ? 1.0f : 0.0f;
                status = cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    headDim, qoLen, chunkLen, &oneFloat,
                    vInput, CUDA_R_16F, kvLeadingDim,
                    qk, CUDA_R_16F, chunkLen,
                    &currentScale,
                    outH, CUDA_R_32F, outStrideForCublas,
                    CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (status != CUBLAS_STATUS_SUCCESS) {
                    printf("FastllmCudaPagedAttentionNativeChunkedCublas: cublas pv failed, status=%d\n",
                           (int)status);
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            const int THREAD_PER_BLOCK = 256;
            if (useGroupedGqa) {
                int storeElements = groupedRows * headDim;
                int storeBlocks = (storeElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
                int firstHead = kvh * group;
                if (outIsHalf) {
                    FastllmPagedStoreHeadGroupFromFloatKernel<half><<<storeBlocks, THREAD_PER_BLOCK>>>(
                        outFloatScratch, (half*)outData, firstHead, group, qoLen,
                        headDim, outHeadStride, outTokenStride);
                } else {
                    FastllmPagedStoreHeadGroupFromFloatKernel<__nv_bfloat16><<<storeBlocks, THREAD_PER_BLOCK>>>(
                        outFloatScratch, (__nv_bfloat16*)outData, firstHead, group, qoLen,
                        headDim, outHeadStride, outTokenStride);
                }
                continue;
            }
            int storeBlocks = (qoLen * headDim + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
            for (int g = 0; g < group; g++) {
                int h = kvh * group + g;
                if (outIsHalf) {
                    FastllmPagedStoreHeadFromFloatKernel<half><<<storeBlocks, THREAD_PER_BLOCK>>>(
                        outFloatScratch + (size_t)g * qoLen * headDim,
                        (half*)outData + (size_t)h * outHeadStride,
                        qoLen, headDim, outTokenStride);
                } else {
                    FastllmPagedStoreHeadFromFloatKernel<__nv_bfloat16><<<storeBlocks, THREAD_PER_BLOCK>>>(
                        outFloatScratch + (size_t)g * qoLen * headDim,
                        (__nv_bfloat16*)outData + (size_t)h * outHeadStride,
                        qoLen, headDim, outTokenStride);
                }
            }
        }
    }

    FastllmReleaseCudaTempBuffer(workspace, wsOwn);
    if (ownPageIndices) {
        FastllmCudaFree(pageIndicesGpu);
    }
    return ok;
}

static bool FastllmCudaHalfPagedAttentionNative(
    fastllm::Data &q,
    const std::vector<int32_t> &pageIndices,
    int lastPageLen,
    fastllm::Data *pagedKVCacheK,
    fastllm::Data *pagedKVCacheV,
    int pageLen,
    int numKvHeads,
    int headDim,
    fastllm::Data &output,
    int group,
    float scale,
    bool permuteOutput = true) {
    if (q.dataType != fastllm::DataType::FLOAT16) {
        printf("FastllmCudaHalfPagedAttentionNative: only FLOAT16 query is supported, got %d\n", (int)q.dataType);
        return false;
    }
    int numPages = (int)pageIndices.size();
    if (numPages <= 0) {
        printf("FastllmCudaHalfPagedAttentionNative: empty page list\n");
        return false;
    }
    int kvLen = (numPages - 1) * pageLen + lastPageLen;
    if (kvLen <= 0) {
        return false;
    }

    size_t kvBytes = (size_t)numKvHeads * kvLen * headDim * sizeof(half);
    half *kContig = (half*)FastllmCudaMalloc(kvBytes);
    half *vContig = (half*)FastllmCudaMalloc(kvBytes);
    FastllmCudaPagedCacheGatherToHalf(pagedKVCacheK, pageIndices, lastPageLen, pageLen, numKvHeads, headDim, kvLen, kContig);
    FastllmCudaPagedCacheGatherToHalf(pagedKVCacheV, pageIndices, lastPageLen, pageLen, numKvHeads, headDim, kvLen, vContig);

    fastllm::Data kData, vData, emptyMask;
    kData.dataType = fastllm::DataType::FLOAT16;
    kData.dataDevice = fastllm::DataDevice::CUDA;
    // 使用 Resize 正确填充 strides，否则 Data::Count 会越界访问 strides。
    kData.Resize({numKvHeads, kvLen, headDim});
    kData.cudaData = kContig;
    kData.isFake = true; // 视图，内存由本函数显式管理，析构时不要释放
    vData = kData;
    vData.cudaData = vContig;
    vData.isFake = true;

    bool ok = FastllmCudaHalfAttention(q, kData, vData, emptyMask, output, group, scale, 0);
    FastllmCudaFree(kContig);
    FastllmCudaFree(vContig);
    if (ok && permuteOutput) {
        // FastllmCudaHalfAttention 将结果写为 head-major 物理布局 [numHeads, qoLen, headDim]，
        // 这里显式按该物理布局设置 dims（不依赖入口 dims），再转置成与 FlashInfer 一致的
        // token-major 布局 [qoLen, numHeads, headDim]。
        int numHeads = q.dims[0];
        int qoLen = q.dims[1];
        int outHeadDim = output.dims[2];
        output.Resize({numHeads, qoLen, outHeadDim});
        FastllmCudaPermute(output, {1, 0, 2});
        DeviceSync();
    }
    return ok;
}

bool FastllmCudaHalfPagedAttentionFastllmFallback(
    fastllm::Data &q,
    fastllm::Data &k,
    fastllm::Data &v,
    fastllm::Data &output,
    int group,
    float scale) {
    if (!k.isPagedKVCache || !v.isPagedKVCache) {
        printf("FastllmCudaHalfPagedAttentionFastllmFallback: k/v must be paged KV cache.\n");
        exit(0);
    }
    fastllm::Data *pagedKVCacheK = k.pagedKVCacheData;
    fastllm::Data *pagedKVCacheV = v.pagedKVCacheData;
    if (pagedKVCacheK == nullptr || pagedKVCacheV == nullptr) {
        printf("FastllmCudaHalfPagedAttentionFastllmFallback: pagedKVCacheData is nullptr.\n");
        exit(0);
    }
    int numKvHeads = k.dims[0];
    int headDim = pagedKVCacheK->dims[3];
    if (pagedKVCacheK->dataType == fastllm::DataType::FP4_E2M1) {
        if (pagedKVCacheV->dataType != pagedKVCacheK->dataType || output.dataType != q.dataType) {
            return false;
        }
        bool ok = FastllmCudaPagedAttentionNativeChunkedCublasRaw(
            q.cudaData, q.dataType, q.dims[0], q.dims[1], q.dims[2], q.strides[0], q.strides[1],
            k.pageIndex, nullptr, k.lastPageLen, pagedKVCacheK, pagedKVCacheV,
            k.pageLen, numKvHeads, headDim, output.cudaData, output.dataType,
            q.dims[1] * headDim, headDim, group, scale);
        if (ok) output.Resize(q.dims);
        return ok;
    }
    return FastllmCudaHalfPagedAttentionNative(q, k.pageIndex, k.lastPageLen, pagedKVCacheK, pagedKVCacheV,
                                               k.pageLen, numKvHeads, headDim, output, group, scale);
}

// CUDA-graph 可捕获的分页注意力 kernel（前缀填充 + 解码统一实现）。
// 所有分页元数据均从 device 缓冲读取，kernel 内部按运行时长度循环，
// grid 维度仅依赖 batch_size 与 head 数（在每个捕获的 graph 中固定），
// 不做任何同步拷贝 / malloc / free，因此可安全用于 CUDA graph 流捕获与重放。
//
// 内存布局约定（与 FlashInfer 路径一致）：
//   q     : head-major [H, totalTokens, headDim]，token 维按 qSizes 在各 batch 间 ragged 拼接，
//           q(h, token, d) = qd[h*q_stride_h + token*q_stride_n + d]
//   paged : [maxPages, pageLen, numKvHeads, headDim]
//   output: token-major [totalTokens, H, headDim]，out(token, h, d) = od[token*H*headDim + h*headDim + d]
//   因果：batch 内第 tok 个 query（0 基）可见该 batch 的前 (kvLen - qoLen + tok + 1) 个 key。
__device__ __forceinline__ float FastllmWarpAllReduceSum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// pageIndex[i]==i 时 token j 的物理地址可线性化，省去每次 page 查表。
__device__ __forceinline__ size_t FastllmPagedKvTokenBase(
    int j, int pageStart, int pageLen, int numPages,
    const int32_t *pageIndexs, size_t pageStride, size_t tokenStride, size_t kvHeadOffset) {
    int pageListIdx = j / pageLen;
    int offsetInPage = j - pageListIdx * pageLen;
    if (pageStart == 0 && pageListIdx < numPages && pageIndexs[pageStart] == 0 &&
        pageIndexs[pageStart + pageListIdx] == pageListIdx) {
        return (size_t)j * tokenStride + kvHeadOffset;
    }
    int page = pageIndexs[pageStart + pageListIdx];
    return (size_t)page * pageStride + (size_t)offsetInPage * tokenStride + kvHeadOffset;
}

static bool FastllmPagedUseGqaDecode() {
    const char *env = std::getenv("FASTLLM_PAGED_GQA_DECODE");
    return env == nullptr || env[0] != '0';
}

// 微基准 / 对照：强制走非 split 的 BatchKernel（与部分 CUDA graph 捕获路径一致）。
static bool FastllmPagedForceNoSplit() {
    const char *env = std::getenv("FASTLLM_PAGED_NO_SPLIT");
    return env != nullptr && env[0] == '1';
}

static bool FastllmPagedUseGqaDecodeFor(int group, int headDim, int H, int numKvHeads) {
    return FastllmPagedUseGqaDecode() && group > 1 && headDim > 0 && headDim <= 128 &&
           group <= 4 && H == group * numKvHeads;
}

// Qwen3.5 在 TP=2 时使用 group=6、headDim=256。原来的共享 GQA kernel 只覆盖
// headDim<=128，因此会回退到 per-Q-head 路径，把同一个 KV head 从 HBM 重读 6 次。
// Volta/Turing 都能承载该 kernel 的寄存器和约 15KB 共享内存配置；严格限制为
// SM70-SM75，避免改变更新架构已有的 FlashInfer/native 路径。设为 0 可随时回退做对照。
static bool FastllmPagedUseSm7xGqaD256DecodeFor(int group, int headDim, int H, int numKvHeads) {
    const char *env = std::getenv("FASTLLM_PAGED_SM70_GQA_D256_DECODE");
    const int arch = FastllmCudaRuntimeArch();
    return arch >= 70 && arch <= 75 &&
           (env == nullptr || env[0] != '0') &&
           group == 6 && headDim == 256 && H == group * numKvHeads;
}

template <typename KVType>
__device__ __forceinline__ KVType FastllmKvLoad(const KVType *base, int d) {
    return __ldg(base + d);
}

template <>
__device__ __forceinline__ __nv_fp8_e4m3 FastllmKvLoad<__nv_fp8_e4m3>(const __nv_fp8_e4m3 *base, int d) {
    // 注意：__nv_fp8_e4m3 的整型构造函数会对数值做转换（把整数值转成 FP8），
    // 而这里需要的是把缓存里那一字节的 FP8「位模式」原样还原。因此必须直接写入存储位
    // __x，而不能用 __nv_fp8_e4m3(rawByte) 构造（那会把字节当作整数值再转一次，得到错误结果）。
    __nv_fp8_e4m3 result;
    result.__x = __ldg(reinterpret_cast<const unsigned char *>(base) + d);
    return result;
}

template <typename KVType>
__device__ __forceinline__ float FastllmKvLoadFloat(const KVType *base, int d) {
    return FastllmAttentionValueToFloat(FastllmKvLoad(base, d));
}

// 向量化加载 4 个「连续」的 KV 元素到 out[0..3]（float）。
// 调用方保证 d0 % 4 == 0；当 d0+4 <= headDim 时走一次性向量化读取（warp 内 32 lane 各读 4 个连续元素，
// 合并成单条 128B/256B 事务，完全 coalesce），否则逐元素回退（仅 headDim 非 128 的尾部）。
// 这是 SM70(V100) 上把分页注意力从 ~30% 带宽拉高的关键：原实现按 d=lane+(i*32) 跨步逐元素 __ldg，
// 每个 key 需 4 条 64B 事务，向量化后降为 1 条指令。
template <typename KVType>
__device__ __forceinline__ void FastllmKvLoad4Contig(const KVType *base, int d0, int headDim, float out[4]);

template <>
__device__ __forceinline__ void FastllmKvLoad4Contig<half>(const half *base, int d0, int headDim, float out[4]) {
    if (d0 + 4 <= headDim) {
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(base + d0));   // 8 字节 = 4 个 half
        const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
        float2 a = __half22float2(h2[0]);
        float2 b = __half22float2(h2[1]);
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            out[i] = (d0 + i < headDim) ? __half2float(__ldg(base + d0 + i)) : 0.0f;
        }
    }
}

template <>
__device__ __forceinline__ void FastllmKvLoad4Contig<__nv_bfloat16>(const __nv_bfloat16 *base, int d0, int headDim, float out[4]) {
    if (d0 + 4 <= headDim) {
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(base + d0));   // 8 字节 = 4 个 bf16
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        float2 a = __bfloat1622float2(b2[0]);
        float2 b = __bfloat1622float2(b2[1]);
        out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            out[i] = (d0 + i < headDim) ? __bfloat162float(__ldg(base + d0 + i)) : 0.0f;
        }
    }
}

template <>
__device__ __forceinline__ void FastllmKvLoad4Contig<__nv_fp8_e4m3>(const __nv_fp8_e4m3 *base, int d0, int headDim, float out[4]) {
    // FP8 与标量路径保持逐元素一致的数值语义（不改变 FP8 行为），仅改为连续 d 排布。
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        out[i] = (d0 + i < headDim) ? FastllmKvLoadFloat<__nv_fp8_e4m3>(base, d0 + i) : 0.0f;
    }
}

// Convert two E4M3 bytes to an exact half2 representation while building the
// shared decode table used by the SM7x D256 kernel. Moving the E4M3 fields into
// fp16 represents value / 256; one packed multiply restores both values. Only
// the E4M3 NaN encoding needs the scalar fallback.
__device__ __forceinline__ uint16_t FastllmFp8E4M3ToHalfBits(uint8_t raw) {
    const uint16_t sign = (uint16_t)(raw & 0x80u) << 8;
    const uint8_t magnitude = raw & 0x7fu;
    const uint8_t exponent = magnitude >> 3;
    const uint8_t mantissa = magnitude & 0x07u;
    if (magnitude == 0) {
        return sign;
    }
    if (exponent == 0) {
        const uint16_t magnitudeBits =
            mantissa < 2
                ? 0x1800u
                : (mantissa < 4
                       ? (uint16_t)(0x1c00u | ((mantissa - 2) << 9))
                       : (uint16_t)(0x2000u | ((mantissa - 4) << 8)));
        return sign | magnitudeBits;
    }
    if (magnitude == 0x7fu) {
        return sign | 0x7e00u;
    }
    return sign | (uint16_t)((exponent + 8) << 10) |
           (uint16_t)(mantissa << 7);
}

__device__ __forceinline__ uint32_t FastllmFp8E4M3PairToHalf2Bits(uint16_t rawPair) {
    const uint8_t raw0 = (uint8_t)rawPair;
    const uint8_t raw1 = (uint8_t)(rawPair >> 8);
    if ((raw0 & 0x7fu) == 0x7fu || (raw1 & 0x7fu) == 0x7fu) {
        return (uint32_t)FastllmFp8E4M3ToHalfBits(raw0) |
               ((uint32_t)FastllmFp8E4M3ToHalfBits(raw1) << 16);
    }
    uint32_t expanded = ((uint32_t)(rawPair & 0x0080u) << 8) |
                        ((uint32_t)(rawPair & 0x007fu) << 7) |
                        ((uint32_t)(rawPair & 0x8000u) << 16) |
                        ((uint32_t)(rawPair & 0x7f00u) << 15);
    union {
        uint32_t u;
        half2 h2;
    } converter;
    converter.u = expanded;
    converter.h2 = __hmul2(converter.h2, __float2half2_rn(256.0f));
    return converter.u;
}

// Shared per-head online softmax for full and split KV ranges. uint8_t uses
// packed FP4 pages and contiguous lane dimensions; other formats keep their
// existing scalar loads and strided dimensions.
template <typename KVType, int DIMS_PER_LANE>
__device__ __forceinline__ void FastllmPagedAttnKvRange(
    int kvStart, int kvEnd, int warpId, int numWarps, int lane, int headDim,
    const KVType *pagedK, const KVType *pagedV,
    int pageStart, int pageLen, int numPages, const int32_t *pageIndexs,
    size_t pageStride, size_t tokenStride, size_t kvHeadOffset,
    const float *sQ, float scale, float &m, float &l, float *acc) {
    constexpr bool kFP4 = std::is_same_v<KVType, uint8_t>;
    FastllmFP4PagedCursor fp4Cursor;
    if constexpr (kFP4) {
        if (kvStart + warpId < kvEnd) fp4Cursor.Init(kvStart + warpId, pageIndexs, pageStart, pageLen,
            pageStride, tokenStride, kvHeadOffset);
    }
    for (int j = kvStart + warpId; j < kvEnd; j += numWarps) {
        size_t base = 0;
        float kreg[DIMS_PER_LANE], vreg[DIMS_PER_LANE];
        if constexpr (kFP4) {
            int d0 = lane * DIMS_PER_LANE;
            FastllmReadFP4KVVector<DIMS_PER_LANE>(pagedK + fp4Cursor.packed + d0 / 2,
                pagedK + fp4Cursor.scale + d0 / 16, kreg);
            FastllmReadFP4KVVector<DIMS_PER_LANE>(pagedV + fp4Cursor.packed + d0 / 2,
                pagedV + fp4Cursor.scale + d0 / 16, vreg);
        } else {
            base = FastllmPagedKvTokenBase(j, pageStart, pageLen, numPages, pageIndexs,
                pageStride, tokenStride, kvHeadOffset);
        }

        float partial = 0.0f;
        #pragma unroll
        for (int i = 0; i < DIMS_PER_LANE; i++) {
            int d = kFP4 ? lane * DIMS_PER_LANE + i : lane + (i << 5);
            if (d < headDim) {
                if constexpr (kFP4) {
                    partial += sQ[d] * kreg[i];
                } else {
                    partial += sQ[d] * FastllmKvLoadFloat(pagedK + base, d);
                }
            }
        }
        float score = FastllmWarpAllReduceSum(partial) * (kFP4 ? scale * 1.4426950408889634f : scale);
        if constexpr (kFP4) {
            if (score > m) {
                float corr = exp2f(m - score);
                #pragma unroll
                for (int i = 0; i < DIMS_PER_LANE; ++i) acc[i] *= corr;
                l *= corr;
                m = score;
            }
            float p = exp2f(score - m);
            #pragma unroll
            for (int i = 0; i < DIMS_PER_LANE; ++i) acc[i] += p * vreg[i];
            l += p;
            if (j + numWarps < kvEnd) fp4Cursor.Advance(numWarps, pageIndexs,
                pageStart, pageLen, pageStride, tokenStride, kvHeadOffset);
        } else {
            float newM = fmaxf(m, score);
            float corr = __expf(m - newM);
            float p = __expf(score - newM);
            #pragma unroll
            for (int i = 0; i < DIMS_PER_LANE; i++) {
                int d = lane + (i << 5);
                if (d < headDim) {
                    acc[i] = acc[i] * corr + p * FastllmKvLoadFloat(pagedV + base, d);
                }
            }
            l = l * corr + p;
            m = newM;
        }
    }
}

// flash-decoding 风格：每个 block 处理一个 (batch, head)，blockDim = MAX_WARPS*32。
//   - 多个 warp 并行处理不同的 key（warp 内用 shfl 归约点积，避免逐 key 的 __syncthreads）；
//   - 每个 warp 维护各自的在线 softmax 状态，最后一次性跨 warp 合并；
//   - 每个 token 仅做一次 block 同步（载入 q + 合并），而非每个 key 同步。
// 约束：headDim <= DIMS_PER_LANE*32（acc 每 lane 承载 DIMS_PER_LANE 维），numWarps <= 8。
// DIMS_PER_LANE=4 覆盖 headDim<=128，DIMS_PER_LANE=8 覆盖 headDim<=256。
template <typename QType, typename KVType, int DIMS_PER_LANE>
__global__ void FastllmPagedAttentionBatchKernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    QType *od,
    const int32_t *qSizes,        // [batch+1] 前缀和
    const int32_t *pageSizes,     // [batch+1] 前缀和
    const int32_t *pageIndexs,    // [totalPages] 扁平页索引
    const int32_t *lastPageLens,  // [batch] 每个 batch 最后一页长度
    int H,                        // 每个 batch 的 query head 数 = group * numKvHeads
    int group,
    int numKvHeads,
    int headDim,
    int pageLen,
    int q_stride_h,
    int q_stride_n,
    float scale) {
    constexpr bool kFP4 = std::is_same_v<KVType, uint8_t>;
    int b = blockIdx.x;   // batch 下标
    int h = blockIdx.y;   // query head 下标
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLens[b]) : 0;

    const int HD_PAD = DIMS_PER_LANE * 32;
    __shared__ float sQ[HD_PAD];
    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sAcc[8 * HD_PAD];

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0) {
        return;   // 整个 block 条件一致，安全返回
    }

    int kvHead = h / group;
    size_t pageStride = (size_t)pageLen * numKvHeads * headDim;
    size_t tokenStride = (size_t)numKvHeads * headDim;
    size_t kvHeadOffset = (size_t)kvHead * headDim;

    for (int tok = 0; tok < qoLen; tok++) {
        int token = tokenStart + tok;
        for (int d = tid; d < headDim; d += blockDim.x) {
            sQ[d] = FastllmAttentionValueToFloat<QType>(
                qd[(size_t)h * q_stride_h + (size_t)token * q_stride_n + d]);
        }
        __syncthreads();

        int visible = kvLen - qoLen + tok + 1;   // 因果可见 key 数
        if (visible > kvLen) visible = kvLen;
        if (visible < 0) visible = 0;

        float m = -1e30f, l = 0.0f;
        float acc[DIMS_PER_LANE];
        #pragma unroll
        for (int i = 0; i < DIMS_PER_LANE; i++) {
            acc[i] = 0.0f;
        }

        FastllmPagedAttnKvRange<KVType, DIMS_PER_LANE>(
            0, visible, warpId, numWarps, lane, headDim, pagedK, pagedV,
            pageStart, pageLen, numPages, pageIndexs, pageStride, tokenStride, kvHeadOffset,
            sQ, scale, m, l, acc);

        if (lane == 0) {
            sM[warpId] = m;
            sL[warpId] = l;
        }
        #pragma unroll
        for (int i = 0; i < DIMS_PER_LANE; i++) {
            int d = kFP4 ? lane * DIMS_PER_LANE + i : lane + (i << 5);
            if (d < headDim) {
                sAcc[warpId * headDim + d] = acc[i];
            }
        }
        __syncthreads();

        // 跨 warp 合并在线 softmax 状态
        float M = -1e30f;
        for (int w = 0; w < numWarps; w++) {
            M = fmaxf(M, sM[w]);
        }
        float L = 0.0f;
        for (int w = 0; w < numWarps; w++) {
            L += sL[w] * FastllmPagedSoftmaxExp<KVType>(sM[w] - M);
        }
        for (int d = tid; d < headDim; d += blockDim.x) {
            float o = 0.0f;
            for (int w = 0; w < numWarps; w++) {
                o += sAcc[w * headDim + d] * FastllmPagedSoftmaxExp<KVType>(sM[w] - M);
            }
            o = (L > 0.0f) ? (o / L) : 0.0f;
            od[(size_t)token * H * headDim + (size_t)h * headDim + d] =
                FastllmAttentionFloatToValue<QType>(o);
        }
        __syncthreads();   // 下一个 token 复用 shared 前同步
    }
}

template <typename QType, int DIMS_PER_LANE>
static bool FastllmPagedAttentionBatchKernelDispatchKV(
    dim3 grid, dim3 block, QType *qd, QType *od,
    fastllm::Data *pagedKVCacheK, fastllm::Data *pagedKVCacheV,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale) {
    if (pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3) {
        FastllmPagedAttentionBatchKernel<QType, __nv_fp8_e4m3, DIMS_PER_LANE><<<grid, block>>>(
            qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, od,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    } else if (pagedKVCacheK->dataType == fastllm::DataType::FP4_E2M1) {
        FastllmPagedAttentionBatchKernel<QType, uint8_t, DIMS_PER_LANE><<<grid, block>>>(
            qd, (uint8_t*)pagedKVCacheK->cudaData, (uint8_t*)pagedKVCacheV->cudaData, od,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    } else if (pagedKVCacheK->dataType == fastllm::DataType::BFLOAT16) {
        FastllmPagedAttentionBatchKernel<QType, __nv_bfloat16, DIMS_PER_LANE><<<grid, block>>>(
            qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData, od,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    } else if (pagedKVCacheK->dataType == fastllm::DataType::FLOAT16) {
        FastllmPagedAttentionBatchKernel<QType, half, DIMS_PER_LANE><<<grid, block>>>(
            qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, od,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    } else {
        printf("FastllmCudaPagedAttentionBatchKernelLaunch: unsupported KV dataType=%d\n",
               (int)pagedKVCacheK->dataType);
        return false;
    }
    return true;
}

template <typename QType>
static bool FastllmCudaPagedAttentionBatchKernelLaunch(
    fastllm::Data &q, fastllm::Data &output,
    fastllm::Data *pagedKVCacheK, fastllm::Data *pagedKVCacheV,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale) {
    // 该 kernel 中每个 lane 承载 DIMS_PER_LANE 个维度，DIMS_PER_LANE=4 覆盖 headDim<=128，
    // DIMS_PER_LANE=8 覆盖 headDim<=256；numWarps<=8。
    if (headDim <= 0 || headDim > 256) {
        printf("FastllmCudaPagedAttentionBatchKernelLaunch: unsupported headDim=%d\n", headDim);
        return false;
    }
    const unsigned int kBlockThreads = 256;   // 8 warps
    dim3 grid(batch_size, (unsigned int)H, 1);
    dim3 block(kBlockThreads, 1, 1);
    QType *qd = (QType*)q.cudaData;
    QType *od = (QType*)output.cudaData;
    if (headDim <= 128) {
        return FastllmPagedAttentionBatchKernelDispatchKV<QType, 4>(
            grid, block, qd, od, pagedKVCacheK, pagedKVCacheV,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    }
    return FastllmPagedAttentionBatchKernelDispatchKV<QType, 8>(
        grid, block, qd, od, pagedKVCacheK, pagedKVCacheV,
        qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
        H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
}

// ===================== split-KV flash-decoding（仅解码，qoLen==1）=====================
// 单序列解码时只有 batch*H 个 block，远不足以填满 GPU，导致随上下文增长 attention 线性变慢。
// 这里把每个 (batch, head) 的 KV 再切成 S 段，用 batch*H*S 个 block 并行（phase1 写部分 softmax 状态），
// 再用一个合并 kernel（phase2）跨段归并。S 仅依赖 batch 与 H（在每个捕获的 graph 中固定），
// 部分结果写入进程级持久 scratch（首次在非捕获的 warmup 前向中分配，之后固定地址复用），
// 因此整条路径对 CUDA graph 捕获 / 重放安全。

// The SM7x FP8 D256 path can keep six CTAs resident per V100 SM. Allow enough
// splits to expose that occupancy (2 local KV heads * 240 splits = 480 CTAs on
// an 80-SM V100); other paths retain their established targets.
static const int FASTLLM_PAGED_MAX_SPLITS = 256;
static const int FASTLLM_PAGED_SPLIT_TARGET_BLOCKS = 1024;   // per-head split 期望并发 block 数
static const int FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_GQA = 384; // GQA：在 SM 占用与 combine 开销间折中（batch=1 时 S≈48）
static const int FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_SM7X_FP8_D256 = 480;

static int FastllmPagedSplitTargetBlocks(int defaultTarget) {
    const char *env = std::getenv("FASTLLM_PAGED_SPLIT_TARGET");
    if (env != nullptr && env[0] != '\0') {
        int t = atoi(env);
        return t < 32 ? 32 : (t > 4096 ? 4096 : t);
    }
    return defaultTarget;
}

// 根据 batch 与并行 head 数选择切分段数（host 端确定，CUDA graph 捕获与重放一致）。
static int FastllmChoosePagedSplits(
    uint32_t batch_size, int parallelHeads, int defaultTarget) {
    int bh = (int)batch_size * parallelHeads;
    if (bh <= 0) {
        return 1;
    }
    int target = FastllmPagedSplitTargetBlocks(defaultTarget);
    int s = (target + bh - 1) / bh;
    if (s < 1) {
        s = 1;
    }
    if (s > FASTLLM_PAGED_MAX_SPLITS) {
        s = FASTLLM_PAGED_MAX_SPLITS;
    }
    return s;
}

// 进程级持久 scratch（按 device + H 缓存）。容量按最坏情况一次性分配，绝不再 realloc，
// 以免使已捕获的 graph 持有悬空指针。capturing 且尚未分配时返回 nullptr（调用方回退到非切分 kernel）。
static float *FastllmGetPagedSplitScratch(int device, int H, int maxBatch, int headDim,
                                          bool needCombineStats,
                                          size_t &capacitySlots, float *&combineStats,
                                          bool capturing) {
    struct ScratchEntry {
        float *ptr = nullptr;
        float *stats = nullptr;  // [maxBatch, H, 2] final exp2-domain M/L
        size_t slots = 0;   // 槽位数，每槽 (headDim+2) 个 float
    };
    static std::mutex mtx;
    static std::map<int64_t, ScratchEntry> cache;   // key = ((device<<20)|H)<<9 | headDim
    std::lock_guard<std::mutex> guard(mtx);
    int64_t key = (((int64_t)device << 20) | (int64_t)H) << 9 | (int64_t)headDim;
    auto &entry = cache[key];
    // 最坏槽位数：覆盖 batch*H*S 的最大值。
    //   - S=1（bh 很大）时 ≈ maxBatch*H；
    //   - S 受 MAX_SPLITS 限制（bh 很小）时 ≈ MAX_SPLITS*H；
    //   - bh*ceil(TARGET/bh) 的峰值可接近 2*TARGET。
    // 覆盖 GQA decode：S 可达 MAX_SPLITS，槽位按 batch*H*S 计。
    size_t worstSlots = (size_t)maxBatch * H * FASTLLM_PAGED_MAX_SPLITS;
    worstSlots = std::max(worstSlots, (size_t)2 * FASTLLM_PAGED_SPLIT_TARGET_BLOCKS);
    if (entry.ptr != nullptr && entry.slots >= worstSlots &&
        (!needCombineStats || entry.stats != nullptr)) {
        capacitySlots = entry.slots;
        combineStats = needCombineStats ? entry.stats : nullptr;
        return entry.ptr;
    }
    if (capturing) {
        // 捕获期间禁止分配；若已有（不足）缓冲则不可用，返回 nullptr 让调用方回退。
        capacitySlots = entry.ptr ? entry.slots : 0;
        combineStats = needCombineStats ? entry.stats : nullptr;
        return nullptr;
    }
    // 非捕获：分配一次最坏容量。若之前分配过更小的（不应发生，因 worstSlots 固定），则保留旧的不动。
    if (entry.ptr == nullptr) {
        size_t bytes = worstSlots * (size_t)(headDim + 2) * sizeof(float);
        entry.ptr = (float*)FastllmCudaMalloc(bytes);
        entry.slots = worstSlots;
    }
    if (needCombineStats && entry.stats == nullptr) {
        entry.stats = (float*)FastllmCudaMalloc(
            (size_t)maxBatch * H * 2 * sizeof(float));
    }
    capacitySlots = entry.slots;
    combineStats = needCombineStats ? entry.stats : nullptr;
    return entry.ptr;
}

// phase1：每个 block 处理 (b, h, split)，计算该 KV 段的部分在线 softmax 状态写入 scratch。
// DIMS_PER_LANE=4 覆盖 headDim<=128，DIMS_PER_LANE=8 覆盖 headDim<=256。
template <typename QType, typename KVType, int DIMS_PER_LANE>
__global__ void FastllmPagedAttentionSplitKernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    float *scratch,               // [(b*H+h)*S + split] * (headDim+2)：[acc(headDim), M, L]
    const int32_t *qSizes,
    const int32_t *pageSizes,
    const int32_t *pageIndexs,
    const int32_t *lastPageLens,
    int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    constexpr bool kFP4 = std::is_same_v<KVType, uint8_t>;
    int b = blockIdx.x;
    int h = blockIdx.y;
    int split = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLens[b]) : 0;

    int headDimPlus = headDim + 2;
    float *slot = scratch + ((size_t)(b * H + h) * S + split) * headDimPlus;

    const int HD_PAD = DIMS_PER_LANE * 32;
    __shared__ float sQ[HD_PAD];
    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sAcc[8 * HD_PAD];

    // 计算该 split 的 KV 区间（仅解码：单 query token = tokenStart，可见全部 kvLen）。
    int chunk = (kvLen > 0) ? ((kvLen + S - 1) / S) : 0;
    int kvStart = split * chunk;
    int kvEnd = kvStart + chunk;
    if (kvEnd > kvLen) kvEnd = kvLen;

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0 || kvStart >= kvEnd) {
        // 空段：写中性值。
        for (int d = tid; d < headDim; d += blockDim.x) {
            slot[d] = 0.0f;
        }
        if (tid == 0) {
            slot[headDim] = -1e30f;   // M
            slot[headDim + 1] = 0.0f; // L
        }
        return;
    }

    int kvHead = h / group;
    size_t pageStride = (size_t)pageLen * numKvHeads * headDim;
    size_t tokenStride = (size_t)numKvHeads * headDim;
    size_t kvHeadOffset = (size_t)kvHead * headDim;
    int token = tokenStart;   // qoLen==1

    for (int d = tid; d < headDim; d += blockDim.x) {
        sQ[d] = FastllmAttentionValueToFloat<QType>(
            qd[(size_t)h * q_stride_h + (size_t)token * q_stride_n + d]);
    }
    __syncthreads();

    float m = -1e30f, l = 0.0f;
    float acc[DIMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; i++) {
        acc[i] = 0.0f;
    }
    FastllmPagedAttnKvRange<KVType, DIMS_PER_LANE>(
        kvStart, kvEnd, warpId, numWarps, lane, headDim, pagedK, pagedV,
        pageStart, pageLen, numPages, pageIndexs, pageStride, tokenStride, kvHeadOffset,
        sQ, scale, m, l, acc);

    if (lane == 0) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    #pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; i++) {
        int d = kFP4 ? lane * DIMS_PER_LANE + i : lane + (i << 5);
        if (d < headDim) {
            sAcc[warpId * headDim + d] = acc[i];
        }
    }
    __syncthreads();

    float M = -1e30f;
    for (int w = 0; w < numWarps; w++) {
        M = fmaxf(M, sM[w]);
    }
    float L = 0.0f;
    for (int w = 0; w < numWarps; w++) {
        L += sL[w] * FastllmPagedSoftmaxExp<KVType>(sM[w] - M);
    }
    // 写该 split 的未归一化 acc（相对 M）与 (M, L)。
    for (int d = tid; d < headDim; d += blockDim.x) {
        float o = 0.0f;
        for (int w = 0; w < numWarps; w++) {
            o += sAcc[w * headDim + d] * FastllmPagedSoftmaxExp<KVType>(sM[w] - M);
        }
        slot[d] = o;
    }
    if (tid == 0) {
        slot[headDim] = M;
        slot[headDim + 1] = L;
    }
}

// phase1（GQA 共享版，直读流式）：grid = (batch, numKvHeads, S)，blockDim = 256（8 warp）。
// 8 个 warp 跨 key 条带分工，每个 warp 对它负责的每个 key 把 K/V 直接从显存读一次到寄存器
//（与 per-head 版本一样保持高带宽、load/compute 自然重叠），随后复用给组内 group 个 query head，
// 各自维护在线 softmax。HBM 上 KV 流量降为 per-head 版本的 1/group。
// 连续物理页（pageIndex 递增 1）时跳过逐 key 查表。
__device__ __forceinline__ bool FastllmPagedIsLinearPageLayout(
    int pageStart, int numPages, const int32_t *pageIndexs) {
    if (pageStart != 0 || numPages <= 0 || pageIndexs[pageStart] != 0) {
        return false;
    }
    for (int i = 1; i < numPages; i++) {
        if (pageIndexs[pageStart + i] != pageIndexs[pageStart + i - 1] + 1) {
            return false;
        }
    }
    return true;
}

// GQA decode 内层：对 [kvStart,kvEnd) 做在线 softmax，K/V 每个 key 只读一次。
//
// 性能要点：原实现对 group 个 query head 串行做点积，每个 head 的 warp 归约
// （5 次依赖 __shfl）都落在关键路径上，再夹着 exp/累加，导致每个 key 有
// group*5 次完全串行的 shuffle —— 这是 GQA 内核比 per-Q-head 内核还慢的根因。
// 这里改为：先把 group 个点积的 lane 局部和算到寄存器，再「按 offset 交错」对
// group 个值同时做 warp 归约（彼此独立可流水），最后统一做在线 softmax 更新。
// 这样把关键路径从 group 段 5-shuffle 链压缩为 1 段 5-shuffle 链。
template <typename KVType, int GROUP_MAX>
__device__ __forceinline__ void FastllmPagedGqaAttnKvRange(
    bool linearKv,
    int kvStart, int kvEnd,
    int warpId, int numWarps, int lane, int headDim,
    const KVType *pagedK, const KVType *pagedV,
    int pageStart, int pageLen, int numPages, const int32_t *pageIndexs,
    size_t pageStride, size_t tokenStride, size_t kvHeadOffset,
    const float *sQ, int group, float scale,
    float *m, float *l, float *acc) {
    int d0 = lane << 2;   // 每个 lane 负责 4 个「连续」维度 [4*lane, 4*lane+4)，使整 warp 读取完全合并。
    for (int j = kvStart + warpId; j < kvEnd; j += numWarps) {
        size_t base = linearKv
            ? ((size_t)j * tokenStride + kvHeadOffset)
            : FastllmPagedKvTokenBase(j, pageStart, pageLen, numPages, pageIndexs,
                                      pageStride, tokenStride, kvHeadOffset);
        float kreg[4], vreg[4];
        FastllmKvLoad4Contig<KVType>(pagedK + base, d0, headDim, kreg);
        FastllmKvLoad4Contig<KVType>(pagedV + base, d0, headDim, vreg);

        // 1) 各 group 的 lane 局部点积（彼此独立）。
        float partial[GROUP_MAX];
        #pragma unroll
        for (int g = 0; g < GROUP_MAX; g++) {
            float p = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int d = d0 + i;
                if (d < headDim) {
                    p += sQ[g * headDim + d] * kreg[i];
                }
            }
            partial[g] = p;
        }

        // 2) 交错 warp 归约：同一 offset 下对 GROUP_MAX 个值各做一次 shuffle，
        //    彼此无依赖，硬件可流水，关键路径只剩 5 次 shuffle 延迟。
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int g = 0; g < GROUP_MAX; g++) {
                partial[g] += __shfl_xor_sync(0xffffffffu, partial[g], offset);
            }
        }

        // 3) 在线 softmax 更新（各 group 独立）。
        // SM70 优化：在 log2 域用 exp2f（少一次乘法），并对 acc 的 rescale 加 warp-uniform 条件分支
        //（partial[g] 经全 warp 归约后各 lane 相同，分支不会 divergence）。最大值不变时跳过 corr-exp 与
        // acc rescale —— decode 时最大值很快稳定，绝大多数 key 走这条便宜路径。m[g]/sM 存的是 log2 域最大值。
        const float kLog2e = 1.4426950408889634f;
        float scaleLog2 = scale * kLog2e;
        #pragma unroll
        for (int g = 0; g < GROUP_MAX; g++) {
            float s2 = partial[g] * scaleLog2;
            if (s2 > m[g]) {
                float corr = exp2f(m[g] - s2);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc[g * 4 + i] *= corr;
                }
                l[g] *= corr;
                m[g] = s2;
            }
            float p = exp2f(s2 - m[g]);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[g * 4 + i] += p * vreg[i];
            }
            l[g] += p;
        }
    }
}

// SM70(V100) 优化：默认编译该内核用到 ~91 寄存器，被寄存器数限制到每 SM 仅 2 个 block(25% 占用率)，
// 单 SM 在途访存请求不足以掩盖 HBM 延迟（实测带宽仅 ~31% 峰值）。用 __launch_bounds__ 强约束寄存器，
// 把每 SM 驻留 block 数提到 5（48 寄存器/线程、无 spill，受 18.7KB 共享内存约束 96KB/18.7KB≈5），
// 占用率 25% -> 62.5%，显著提升访存级并行与有效带宽（实测 split kernel 196us -> 176us，整体 attn 9.8ms -> ~7.5ms）。
#define FASTLLM_PAGED_GQA_MIN_BLOCKS_PER_SM 5
// 通过把切分段数 S 按 numKvHeads 选取，保持足够 SM 并行且控制 combine 段数。GROUP_MAX 为编译期上界。
template <typename QType, typename KVType, int GROUP_MAX>
__global__ void __launch_bounds__(256, FASTLLM_PAGED_GQA_MIN_BLOCKS_PER_SM)
FastllmPagedAttentionSplitGQAKernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    float *scratch,
    const int32_t *qSizes,
    const int32_t *pageSizes,
    const int32_t *pageIndexs,
    const int32_t *lastPageLens,
    int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    int b = blockIdx.x;
    int kvh = blockIdx.y;
    int split = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;   // 8
    int headDimPlus = headDim + 2;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLens[b]) : 0;

    __shared__ float sQ[GROUP_MAX * 128];
    __shared__ float sM[GROUP_MAX * 8];
    __shared__ float sL[GROUP_MAX * 8];
    __shared__ float sAcc[GROUP_MAX * 8 * 128];

    int chunk = (kvLen > 0) ? ((kvLen + S - 1) / S) : 0;
    int kvStart = split * chunk;
    int kvEnd = kvStart + chunk;
    if (kvEnd > kvLen) kvEnd = kvLen;

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0 || kvStart >= kvEnd) {
        for (int g = 0; g < group; g++) {
            int h = kvh * group + g;
            float *slot = scratch + ((size_t)(b * H + h) * S + split) * headDimPlus;
            for (int d = tid; d < headDim; d += blockDim.x) {
                slot[d] = 0.0f;
            }
            if (tid == 0) {
                slot[headDim] = -1e30f;
                slot[headDim + 1] = 0.0f;
            }
        }
        return;
    }

    int token = tokenStart;   // qoLen==1
    for (int idx = tid; idx < group * headDim; idx += blockDim.x) {
        int gg = idx / headDim;
        int dd = idx - gg * headDim;
        int hh = kvh * group + gg;
        sQ[idx] = FastllmAttentionValueToFloat<QType>(
            qd[(size_t)hh * q_stride_h + (size_t)token * q_stride_n + dd]);
    }
    __syncthreads();

    size_t pageStride = (size_t)pageLen * numKvHeads * headDim;
    size_t tokenStride = (size_t)numKvHeads * headDim;
    size_t kvHeadOffset = (size_t)kvh * headDim;
    bool linearKv = FastllmPagedIsLinearPageLayout(pageStart, numPages, pageIndexs);

    float m[GROUP_MAX], l[GROUP_MAX];
    float acc[GROUP_MAX * 4];
    #pragma unroll
    for (int g = 0; g < GROUP_MAX; g++) {
        m[g] = -1e30f;
        l[g] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < GROUP_MAX * 4; i++) {
        acc[i] = 0.0f;
    }

    FastllmPagedGqaAttnKvRange<KVType, GROUP_MAX>(
        linearKv, kvStart, kvEnd, warpId, numWarps, lane, headDim,
        pagedK, pagedV, pageStart, pageLen, numPages, pageIndexs,
        pageStride, tokenStride, kvHeadOffset, sQ, group, scale, m, l, acc);

    for (int g = 0; g < group; g++) {
        if (lane == 0) {
            sM[g * numWarps + warpId] = m[g];
            sL[g * numWarps + warpId] = l[g];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int d = (lane << 2) + i;
            if (d < headDim) {
                sAcc[(g * numWarps + warpId) * headDim + d] = acc[g * 4 + i];
            }
        }
    }
    __syncthreads();

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        float *slot = scratch + ((size_t)(b * H + h) * S + split) * headDimPlus;
        float M = -1e30f;
        for (int w = 0; w < numWarps; w++) {
            M = fmaxf(M, sM[g * numWarps + w]);
        }
        float L = 0.0f;
        for (int w = 0; w < numWarps; w++) {
            L += sL[g * numWarps + w] * exp2f(sM[g * numWarps + w] - M);
        }
        for (int d = tid; d < headDim; d += blockDim.x) {
            float o = 0.0f;
            for (int w = 0; w < numWarps; w++) {
                o += sAcc[(g * numWarps + w) * headDim + d] * exp2f(sM[g * numWarps + w] - M);
            }
            slot[d] = o;
        }
        if (tid == 0) {
            slot[headDim] = M;
            slot[headDim + 1] = L;
        }
    }
}

// SM70 headDim=256、group=6 的共享 GQA decode kernel。
//
// 一个 block 用 4 个 warp 处理一个 (kv head, 3 个 Q head, split)。同组 3 个 Q head
// 复用寄存器中的 K/V，因此完整 group=6 只需读取两遍 KV，而 per-Q-head 路径需要读取
// 六遍。拆成 2 个三头子组可把静态共享内存控制在约 15KB，并在 V100 上维持足够占用率。
// partial softmax 仍写入通用 scratch，后续沿用已有的 GQA combine kernel。
static const int FASTLLM_PAGED_SM70_GQA_D256_SUBGROUP = 3;
static const int FASTLLM_PAGED_SM70_GQA_D256_WARPS = 4;

template <typename QType, typename KVType, bool SmallT = false, bool BatchedVerify = false>
__global__ void __launch_bounds__(128, 4)
FastllmPagedAttentionSplitSm70GqaD256Kernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    float *scratch,
    const int32_t *qSizes,
    const int32_t *pageSizes,
    const int32_t *pageIndexs,
    const int32_t *lastPageLens,
    int H, int group, int numKvHeads, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S, QType *directOutput = nullptr, int requests = 1) {
    constexpr int kHeadDim = 256;
    constexpr int kSubgroup = FASTLLM_PAGED_SM70_GQA_D256_SUBGROUP;
    constexpr int kWarps = FASTLLM_PAGED_SM70_GQA_D256_WARPS;
    constexpr int kDimsPerLane = kHeadDim / 32;

    // SmallT is single-sequence verification: grid.x enumerates query tokens.
    // Keep the original decode instantiation and its arithmetic unchanged.
    int b = SmallT ? 0 : blockIdx.x;
    int queryOffset = SmallT ? blockIdx.x : 0;
    if constexpr (BatchedVerify) {
        // One CTA owns a packed query row. The prefix sums can change on
        // every replay, including ragged batches and requests with zero rows.
        const int token = qSizes[0] + blockIdx.x;
        if (token >= qSizes[requests]) return;
        int hi = requests;
        while (b + 1 < hi) {
            int mid = b + (hi - b) / 2;
            if (qSizes[mid] <= token) b = mid;
            else hi = mid;
        }
        queryOffset = token - qSizes[b];
    }
    int scratchRow = blockIdx.x;
    int packedGroup = blockIdx.y;
    int split = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int subgroupCount = group / kSubgroup; // 该路径固定为 group=6，因此为 2。
    int kvh = packedGroup / subgroupCount;
    int subgroup = packedGroup - kvh * subgroupCount;
    int firstQHead = kvh * group + subgroup * kSubgroup;
    int headDimPlus = kHeadDim + 2;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLens[b]) : 0;

    // The cache already includes all verification tokens. Each query can only
    // see the prefix ending at its own position, including across page edges.
    if constexpr (SmallT) kvLen = max(0, kvLen - qoLen + queryOffset + 1);

    __shared__ float sQ[kSubgroup * kHeadDim];
    __shared__ float sM[kSubgroup * kWarps];
    __shared__ float sL[kSubgroup * kWarps];
    __shared__ float sAcc[kSubgroup * kWarps * kHeadDim];

    int chunk = (kvLen > 0) ? ((kvLen + S - 1) / S) : 0;
    int kvStart = split * chunk;
    int kvEnd = min(kvStart + chunk, kvLen);

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0 || kvStart >= kvEnd) {
        for (int g = 0; g < kSubgroup; g++) {
            int h = firstQHead + g;
            if constexpr (BatchedVerify) {
                for (int d = tid; d < kHeadDim; d += blockDim.x)
                    directOutput[(size_t(tokenStart + queryOffset) * H + h) * kHeadDim + d] =
                        FastllmAttentionFloatToValue<QType>(0.f);
                continue;
            }
            float *slot = scratch + ((size_t)(scratchRow * H + h) * S + split) * headDimPlus;
            for (int d = tid; d < kHeadDim; d += blockDim.x) {
                slot[d] = 0.0f;
            }
            if (tid == 0) {
                slot[kHeadDim] = -1e30f;
                slot[kHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    int token = tokenStart + queryOffset;
    for (int idx = tid; idx < kSubgroup * kHeadDim; idx += blockDim.x) {
        int g = idx / kHeadDim;
        int d = idx - g * kHeadDim;
        int h = firstQHead + g;
        sQ[idx] = FastllmAttentionValueToFloat<QType>(
            qd[(size_t)h * q_stride_h + (size_t)token * q_stride_n + d]);
    }
    __syncthreads();

    size_t pageStride = (size_t)pageLen * numKvHeads * kHeadDim;
    size_t tokenStride = (size_t)numKvHeads * kHeadDim;
    size_t kvHeadOffset = (size_t)kvh * kHeadDim;
    int d0 = lane * kDimsPerLane;
    const float scaleLog2 = scale * 1.4426950408889634f;

    float m[kSubgroup], l[kSubgroup];
    float acc[kSubgroup * kDimsPerLane];
    #pragma unroll
    for (int g = 0; g < kSubgroup; g++) {
        m[g] = -1e30f;
        l[g] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < kSubgroup * kDimsPerLane; i++) {
        acc[i] = 0.0f;
    }

    // Walk each warp's strided token sequence with a page cursor.  Calling
    // FastllmPagedKvTokenBase for every token repeats the j/pageLen mapping and
    // page-table lookup even though the next token owned by a warp is known.
    // Most iterations stay in the same 128-token page; only refresh the page
    // mapping when the four-warp stride crosses a boundary.  This remains
    // correct for fragmented/non-linear page lists as well as contiguous ones.
    int j = kvStart + warpId;
    int pageListIdx = 0;
    int offsetInPage = 0;
    size_t base = 0;
    if (j < kvEnd) {
        pageListIdx = j / pageLen;
        offsetInPage = j - pageListIdx * pageLen;
        int page = pageIndexs[pageStart + pageListIdx];
        base = (size_t)page * pageStride +
               (size_t)offsetInPage * tokenStride + kvHeadOffset;
    }

    for (; j < kvEnd; j += kWarps) {
        float kreg[kDimsPerLane], vreg[kDimsPerLane];
        FastllmKvLoad4Contig<KVType>(pagedK + base, d0, kHeadDim, kreg);
        FastllmKvLoad4Contig<KVType>(pagedK + base, d0 + 4, kHeadDim, kreg + 4);
        FastllmKvLoad4Contig<KVType>(pagedV + base, d0, kHeadDim, vreg);
        FastllmKvLoad4Contig<KVType>(pagedV + base, d0 + 4, kHeadDim, vreg + 4);

        float partial[kSubgroup];
        #pragma unroll
        for (int g = 0; g < kSubgroup; g++) {
            float value = 0.0f;
            #pragma unroll
            for (int i = 0; i < kDimsPerLane; i++) {
                value += sQ[g * kHeadDim + d0 + i] * kreg[i];
            }
            partial[g] = value;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int g = 0; g < kSubgroup; g++) {
                partial[g] += __shfl_xor_sync(0xffffffffu, partial[g], offset);
            }
        }

        #pragma unroll
        for (int g = 0; g < kSubgroup; g++) {
            float score = partial[g] * scaleLog2;
            if (score > m[g]) {
                float corr = exp2f(m[g] - score);
                #pragma unroll
                for (int i = 0; i < kDimsPerLane; i++) {
                    acc[g * kDimsPerLane + i] *= corr;
                }
                l[g] *= corr;
                m[g] = score;
            }
            float p = exp2f(score - m[g]);
            #pragma unroll
            for (int i = 0; i < kDimsPerLane; i++) {
                acc[g * kDimsPerLane + i] += p * vreg[i];
            }
            l[g] += p;
        }

        int nextJ = j + kWarps;
        if (nextJ < kvEnd) {
            int nextOffset = offsetInPage + kWarps;
            if (nextOffset < pageLen) {
                offsetInPage = nextOffset;
                base += (size_t)kWarps * tokenStride;
            } else {
                int pageAdvance = nextOffset / pageLen;
                offsetInPage = nextOffset - pageAdvance * pageLen;
                pageListIdx += pageAdvance;
                int page = pageIndexs[pageStart + pageListIdx];
                base = (size_t)page * pageStride +
                       (size_t)offsetInPage * tokenStride + kvHeadOffset;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < kSubgroup; g++) {
        if (lane == 0) {
            sM[g * kWarps + warpId] = m[g];
            sL[g * kWarps + warpId] = l[g];
        }
        #pragma unroll
        for (int i = 0; i < kDimsPerLane; i++) {
            sAcc[(g * kWarps + warpId) * kHeadDim + d0 + i] =
                acc[g * kDimsPerLane + i];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < kSubgroup; g++) {
        int h = firstQHead + g;
        float *slot = nullptr;
        if constexpr (!BatchedVerify)
            slot = scratch + ((size_t)(scratchRow * H + h) * S + split) * headDimPlus;
        float M = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; w++) {
            M = fmaxf(M, sM[g * kWarps + w]);
        }
        float L = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; w++) {
            L += sL[g * kWarps + w] * exp2f(sM[g * kWarps + w] - M);
        }
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            float value = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWarps; w++) {
                value += sAcc[(g * kWarps + w) * kHeadDim + d] *
                         exp2f(sM[g * kWarps + w] - M);
            }
            if constexpr (BatchedVerify)
                directOutput[(size_t(token) * H + h) * kHeadDim + d] =
                    FastllmAttentionFloatToValue<QType>(L > 0.f ? value / L : 0.f);
            else
                slot[d] = value;
        }
        if (!BatchedVerify && tid == 0) {
            slot[kHeadDim] = M;
            slot[kHeadDim + 1] = L;
        }
    }
}

// Tiled GQA decode: one warp owns one Q head; all warps stage a KV tile once
// and reuse it across the group. FP8 retains its SM7x D256/G6 specialization.
// FP4 uses vectorized packed loads plus one scale per vector, with the same
// swizzled shared layout, page cursor and exp2 online-softmax update.
template <typename QType, typename KVType, int HEAD_DIM, int GROUP>
__global__ void __launch_bounds__(GROUP * 32, 4)
FastllmPagedAttentionSplitTiledGqaKernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    float *scratch,
    const int32_t *qSizes,
    const int32_t *pageSizes,
    const int32_t *pageIndexs,
    const int32_t *lastPageLens,
    int numKvHeads, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    constexpr int kHeadDim = HEAD_DIM;
    constexpr bool kFP4 = std::is_same_v<KVType, uint8_t>;
    constexpr int kGroup = GROUP;
    constexpr int kDimsPerLane = kHeadDim / 32;
    constexpr int kTileTokens = kGroup;
    constexpr int kHeadDimPlus = kHeadDim + 2;

    int b = blockIdx.x;
    int kvh = blockIdx.y;
    int split = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int h = kvh * kGroup + warpId;
    int d0 = lane * kDimsPerLane;
    int H = kGroup * numKvHeads;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0)
        ? ((numPages - 1) * pageLen + lastPageLens[b])
        : 0;
    int chunk = (kvLen > 0) ? ((kvLen + S - 1) / S) : 0;
    int kvStart = split * chunk;
    int kvEnd = min(kvStart + chunk, kvLen);

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0 || kvStart >= kvEnd) {
        float *slot = scratch +
            ((size_t)(b * H + h) * S + split) * kHeadDimPlus;
        #pragma unroll
        for (int i = 0; i < kDimsPerLane; i++) {
            slot[d0 + i] = 0.0f;
        }
        if (lane == 0) {
            slot[kHeadDim] = -1e30f;
            slot[kHeadDim + 1] = 0.0f;
        }
        return;
    }

    int token = tokenStart;
    float qreg[kDimsPerLane];
    float acc[kDimsPerLane];
    #pragma unroll
    for (int i = 0; i < kDimsPerLane; i++) {
        qreg[i] = FastllmAttentionValueToFloat<QType>(
            qd[(size_t)h * q_stride_h +
               (size_t)token * q_stride_n + d0 + i]);
        acc[i] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;
    const float scaleLog2 = scale * 1.4426950408889634f;

    // [tile token][dimension swizzled as i*32+lane]. The swizzle makes each
    // warp's per-i shared loads hit all 32 banks instead of four banks.
    __shared__ float sK[kTileTokens * kHeadDim];
    __shared__ float sV[kTileTokens * kHeadDim];
    __shared__ float sFp8Lut[256];

    for (int raw = tid; raw < 256; raw += blockDim.x) {
        uint16_t rawPair = (uint16_t)raw | ((uint16_t)raw << 8);
        union {
            uint32_t u;
            half2 h2;
        } converted;
        converted.u = FastllmFp8E4M3PairToHalf2Bits(rawPair);
        sFp8Lut[raw] = __half22float2(converted.h2).x;
    }
    __syncthreads();

    size_t pageStride = (size_t)pageLen * numKvHeads * kHeadDim;
    size_t tokenStride = (size_t)numKvHeads * kHeadDim;
    size_t kvHeadOffset = (size_t)kvh * kHeadDim;

    int loadJ = kvStart + warpId;
    int pageListIdx = 0;
    int offsetInPage = 0;
    size_t loadBase = 0;
    FastllmFP4PagedCursor fp4Cursor;
    if (loadJ < kvEnd) {
        pageListIdx = loadJ / pageLen;
        offsetInPage = loadJ - pageListIdx * pageLen;
        int page = pageIndexs[pageStart + pageListIdx];
        if constexpr (kFP4) {
            fp4Cursor.Init(loadJ, pageIndexs, pageStart, pageLen, pageStride, tokenStride, kvHeadOffset);
        } else {
            loadBase = (size_t)page * pageStride +
                       (size_t)offsetInPage * tokenStride + kvHeadOffset;
        }
    }

    for (int tileStart = kvStart; tileStart < kvEnd;
        tileStart += kTileTokens) {
        if (loadJ < kvEnd) {
            float kreg[kDimsPerLane], vreg[kDimsPerLane];
            if constexpr (kFP4) {
                FastllmReadFP4KVVector<kDimsPerLane>(
                    pagedK + fp4Cursor.packed + d0 / 2, pagedK + fp4Cursor.scale + d0 / 16, kreg, sFp8Lut);
                FastllmReadFP4KVVector<kDimsPerLane>(
                    pagedV + fp4Cursor.packed + d0 / 2, pagedV + fp4Cursor.scale + d0 / 16, vreg, sFp8Lut);
            } else {
                uint64_t kraw = __ldg(reinterpret_cast<const uint64_t *>(
                    pagedK + loadBase + d0));
                uint64_t vraw = __ldg(reinterpret_cast<const uint64_t *>(
                    pagedV + loadBase + d0));
                #pragma unroll
                for (int i = 0; i < kDimsPerLane; i++) {
                    kreg[i] = sFp8Lut[(uint8_t)(kraw >> (i * 8))];
                    vreg[i] = sFp8Lut[(uint8_t)(vraw >> (i * 8))];
                }
            }
            #pragma unroll
            for (int i = 0; i < kDimsPerLane; i++) {
                int sharedIndex = warpId * kHeadDim + (i << 5) + lane;
                sK[sharedIndex] = kreg[i];
                sV[sharedIndex] = vreg[i];
            }
        }
        __syncthreads();

        int tileCount = min(kTileTokens, kvEnd - tileStart);
        #pragma unroll
        for (int t = 0; t < kTileTokens; t++) {
            if (t < tileCount) {
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < kDimsPerLane; i++) {
                    int sharedIndex = t * kHeadDim + (i << 5) + lane;
                    partial += qreg[i] * sK[sharedIndex];
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    partial += __shfl_xor_sync(
                        0xffffffffu, partial, offset);
                }

                float score = partial * scaleLog2;
                if (score > m) {
                    float corr = exp2f(m - score);
                    #pragma unroll
                    for (int i = 0; i < kDimsPerLane; i++) {
                        acc[i] *= corr;
                    }
                    l *= corr;
                    m = score;
                }
                float p = exp2f(score - m);
                #pragma unroll
                for (int i = 0; i < kDimsPerLane; i++) {
                    int sharedIndex = t * kHeadDim + (i << 5) + lane;
                    acc[i] += p * sV[sharedIndex];
                }
                l += p;
            }
        }
        __syncthreads();

        int nextJ = loadJ + kTileTokens;
        if (nextJ < kvEnd) {
            if constexpr (kFP4) {
                fp4Cursor.Advance(kTileTokens, pageIndexs, pageStart, pageLen,
                    pageStride, tokenStride, kvHeadOffset);
            } else {
                int nextOffset = offsetInPage + kTileTokens;
                if (nextOffset < pageLen) {
                    offsetInPage = nextOffset;
                    loadBase += (size_t)kTileTokens * tokenStride;
                } else {
                    int pageAdvance = nextOffset / pageLen;
                    offsetInPage = nextOffset - pageAdvance * pageLen;
                    pageListIdx += pageAdvance;
                    int page = pageIndexs[pageStart + pageListIdx];
                    loadBase = (size_t)page * pageStride +
                               (size_t)offsetInPage * tokenStride + kvHeadOffset;
                }
            }
        }
        loadJ = nextJ;
    }

    float *slot = scratch +
        ((size_t)(b * H + h) * S + split) * kHeadDimPlus;
    #pragma unroll
    for (int i = 0; i < kDimsPerLane; i++) {
        slot[d0 + i] = acc[i];
    }
    if (lane == 0) {
        slot[kHeadDim] = m;
        slot[kHeadDim + 1] = l;
    }
}

// 解码 GQA 非 split：grid = (batch, numKvHeads)，一次扫完整 KV，无 scratch/combine。
// 同样用 __launch_bounds__ 提高 V100 占用率（短上下文 decode 走此路径）。
template <typename QType, typename KVType, int GROUP_MAX>
__global__ void __launch_bounds__(256, FASTLLM_PAGED_GQA_MIN_BLOCKS_PER_SM)
FastllmPagedAttentionBatchGQAKernel(
    const QType *qd,
    const KVType *pagedK,
    const KVType *pagedV,
    QType *od,
    const int32_t *qSizes,
    const int32_t *pageSizes,
    const int32_t *pageIndexs,
    const int32_t *lastPageLens,
    int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale) {
    int b = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;

    int tokenStart = qSizes[b];
    int qoLen = qSizes[b + 1] - tokenStart;
    int pageStart = pageSizes[b];
    int numPages = pageSizes[b + 1] - pageStart;
    int kvLen = (numPages > 0) ? ((numPages - 1) * pageLen + lastPageLens[b]) : 0;

    __shared__ float sQ[GROUP_MAX * 128];
    __shared__ float sM[GROUP_MAX * 8];
    __shared__ float sL[GROUP_MAX * 8];
    __shared__ float sAcc[GROUP_MAX * 8 * 128];

    if (qoLen <= 0 || numPages <= 0 || kvLen <= 0) {
        return;
    }

    int token = tokenStart;
    for (int idx = tid; idx < group * headDim; idx += blockDim.x) {
        int gg = idx / headDim;
        int dd = idx - gg * headDim;
        int hh = kvh * group + gg;
        sQ[idx] = FastllmAttentionValueToFloat<QType>(
            qd[(size_t)hh * q_stride_h + (size_t)token * q_stride_n + dd]);
    }
    __syncthreads();

    size_t pageStride = (size_t)pageLen * numKvHeads * headDim;
    size_t tokenStride = (size_t)numKvHeads * headDim;
    size_t kvHeadOffset = (size_t)kvh * headDim;
    bool linearKv = FastllmPagedIsLinearPageLayout(pageStart, numPages, pageIndexs);

    float m[GROUP_MAX], l[GROUP_MAX];
    float acc[GROUP_MAX * 4];
    #pragma unroll
    for (int g = 0; g < GROUP_MAX; g++) {
        m[g] = -1e30f;
        l[g] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < GROUP_MAX * 4; i++) {
        acc[i] = 0.0f;
    }

    FastllmPagedGqaAttnKvRange<KVType, GROUP_MAX>(
        linearKv, 0, kvLen, warpId, numWarps, lane, headDim,
        pagedK, pagedV, pageStart, pageLen, numPages, pageIndexs,
        pageStride, tokenStride, kvHeadOffset, sQ, group, scale, m, l, acc);

    for (int g = 0; g < group; g++) {
        if (lane == 0) {
            sM[g * numWarps + warpId] = m[g];
            sL[g * numWarps + warpId] = l[g];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int d = (lane << 2) + i;
            if (d < headDim) {
                sAcc[(g * numWarps + warpId) * headDim + d] = acc[g * 4 + i];
            }
        }
    }
    __syncthreads();

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        float M = -1e30f;
        for (int w = 0; w < numWarps; w++) {
            M = fmaxf(M, sM[g * numWarps + w]);
        }
        float L = 0.0f;
        for (int w = 0; w < numWarps; w++) {
            L += sL[g * numWarps + w] * exp2f(sM[g * numWarps + w] - M);
        }
        for (int d = tid; d < headDim; d += blockDim.x) {
            float o = 0.0f;
            for (int w = 0; w < numWarps; w++) {
                o += sAcc[(g * numWarps + w) * headDim + d] * exp2f(sM[g * numWarps + w] - M);
            }
            o = (L > 0.0f) ? (o / L) : 0.0f;
            od[(size_t)token * H * headDim + (size_t)h * headDim + d] =
                FastllmAttentionFloatToValue<QType>(o);
        }
    }
}

// phase2：合并某个 (b, h) 的 S 段部分状态，写出最终 output（token-major）。
template <typename QType>
__global__ void FastllmPagedAttentionCombineKernel(
    const float *scratch,
    QType *od,
    const int32_t *qSizes,
    int H, int headDim, int S) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int token = qSizes[b];   // 解码：token-major 行号 = tokenStart

    int headDimPlus = headDim + 2;
    const float *base = scratch + ((size_t)(b * H + h) * S) * headDimPlus;

    __shared__ float sMs[FASTLLM_PAGED_MAX_SPLITS];
    __shared__ float sLs[FASTLLM_PAGED_MAX_SPLITS];
    for (int s = tid; s < S; s += blockDim.x) {
        sMs[s] = base[(size_t)s * headDimPlus + headDim];
        sLs[s] = base[(size_t)s * headDimPlus + headDim + 1];
    }
    __syncthreads();

    float M = -1e30f;
    for (int s = 0; s < S; s++) {
        M = fmaxf(M, sMs[s]);
    }
    float L = 0.0f;
    for (int s = 0; s < S; s++) {
        L += sLs[s] * __expf(sMs[s] - M);
    }
    for (int d = tid; d < headDim; d += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < S; s++) {
            o += base[(size_t)s * headDimPlus + d] * __expf(sMs[s] - M);
        }
        o = (L > 0.0f) ? (o / L) : 0.0f;
        od[(size_t)token * H * headDim + (size_t)h * headDim + d] =
            FastllmAttentionFloatToValue<QType>(o);
    }
}

// Parallel exp2-domain combine for the SM70 D256 kernels. Phase 1 stores its
// online-softmax maxima in log2 space, so using exp2 here is required for an
// exact merge. The first kernel reduces one (M,L) pair per head into a small
// persistent stats buffer so every split's original maximum remains available
// to the output reduction.
__global__ void FastllmPagedAttentionCombineExp2StatsKernel(
    const float *scratch, float *stats, int H, int headDim, int S) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    constexpr int kWarps = 8;
    int headDimPlus = headDim + 2;
    const float *base = scratch +
        ((size_t)(b * H + h) * S) * headDimPlus;

    __shared__ float warpValues[kWarps];
    __shared__ float finalM;

    float localM = -1e30f;
    for (int s = tid; s < S; s += blockDim.x) {
        localM = fmaxf(localM,
                       base[(size_t)s * headDimPlus + headDim]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localM = fmaxf(localM,
                       __shfl_down_sync(0xffffffffu, localM, offset));
    }
    if (lane == 0) {
        warpValues[warpId] = localM;
    }
    __syncthreads();

    if (warpId == 0) {
        float value = (lane < kWarps) ? warpValues[lane] : -1e30f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value,
                          __shfl_down_sync(0xffffffffu, value, offset));
        }
        if (lane == 0) {
            finalM = value;
        }
    }
    __syncthreads();

    float localL = 0.0f;
    for (int s = tid; s < S; s += blockDim.x) {
        float ms = base[(size_t)s * headDimPlus + headDim];
        float ls = base[(size_t)s * headDimPlus + headDim + 1];
        localL += ls * exp2f(ms - finalM);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localL += __shfl_down_sync(0xffffffffu, localL, offset);
    }
    if (lane == 0) {
        warpValues[warpId] = localL;
    }
    __syncthreads();

    if (warpId == 0) {
        float value = (lane < kWarps) ? warpValues[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            size_t statsOffset = (size_t)(b * H + h) * 2;
            stats[statsOffset] = finalM;
            stats[statsOffset + 1] = value;
        }
    }
}

// Phase 2 assigns one output dimension to a warp and divides the split loop
// over its 32 lanes. Eight dimensions per CTA gives 32 CTAs/head at D=256,
// enough parallel work to fill V100 while each lane visits only ceil(S/32)
// partials. Maxima are staged once per CTA and the exp2 factor is reused for
// the numerator; the old kernel evaluated an additional exp per dimension for
// its redundantly recomputed denominator.
template <typename QType>
__global__ void FastllmPagedAttentionCombineExp2OutputKernel(
    const float *scratch,
    const float *stats,
    QType *od,
    const int32_t *qSizes,
    int H, int headDim, int S) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    constexpr int kWarps = 8;
    int d = blockIdx.z * kWarps + warpId;
    int token = qSizes[b];
    int headDimPlus = headDim + 2;
    const float *base = scratch +
        ((size_t)(b * H + h) * S) * headDimPlus;

    __shared__ float sMs[FASTLLM_PAGED_MAX_SPLITS];
    for (int s = tid; s < S; s += blockDim.x) {
        sMs[s] = base[(size_t)s * headDimPlus + headDim];
    }
    __syncthreads();

    if (d < headDim) {
        size_t statsOffset = (size_t)(b * H + h) * 2;
        float M = stats[statsOffset];
        float L = stats[statsOffset + 1];
        float localO = 0.0f;
        for (int s = lane; s < S; s += 32) {
            float factor = exp2f(sMs[s] - M);
            localO += base[(size_t)s * headDimPlus + d] * factor;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localO += __shfl_down_sync(0xffffffffu, localO, offset);
        }
        if (lane == 0) {
            float value = (L > 0.0f) ? (localO / L) : 0.0f;
            od[(size_t)token * H * headDim +
               (size_t)h * headDim + d] =
                FastllmAttentionFloatToValue<QType>(value);
        }
    }
}

// phase2（GQA）：每个 block 合并一个 kv head 下 group 个 Q head 的 S 段，launch 数 H/group。
template <typename QType, int GROUP_MAX, bool SmallT = false>
__global__ void FastllmPagedAttentionCombineGQAKernel(
    const float *scratch,
    QType *od,
    const int32_t *qSizes,
    int H, int group, int headDim, int S) {
    int b = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int token = SmallT ? qSizes[0] + b : qSizes[b];
    int headDimPlus = headDim + 2;

    __shared__ float sMs[FASTLLM_PAGED_MAX_SPLITS];
    __shared__ float sLs[FASTLLM_PAGED_MAX_SPLITS];

    for (int g = 0; g < group; g++) {
        int h = kvh * group + g;
        const float *base = scratch + ((size_t)(b * H + h) * S) * headDimPlus;
        for (int s = tid; s < S; s += blockDim.x) {
            sMs[s] = base[(size_t)s * headDimPlus + headDim];
            sLs[s] = base[(size_t)s * headDimPlus + headDim + 1];
        }
        __syncthreads();

        float M = -1e30f;
        for (int s = 0; s < S; s++) {
            M = fmaxf(M, sMs[s]);
        }
        float L = 0.0f;
        for (int s = 0; s < S; s++) {
            L += sLs[s] * exp2f(sMs[s] - M);
        }
        for (int d = tid; d < headDim; d += blockDim.x) {
            float o = 0.0f;
            for (int s = 0; s < S; s++) {
                o += base[(size_t)s * headDimPlus + d] * exp2f(sMs[s] - M);
            }
            o = (L > 0.0f) ? (o / L) : 0.0f;
            od[(size_t)token * H * headDim + (size_t)h * headDim + d] =
                FastllmAttentionFloatToValue<QType>(o);
        }
        __syncthreads();
    }
}

template <typename QType>
static void FastllmCudaPagedAttentionBatchGqaLaunch(
    fastllm::Data &q, fastllm::Data &output,
    fastllm::Data *pagedKVCacheK, fastllm::Data *pagedKVCacheV,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale) {
    const unsigned int kBlockThreads = 256;
    dim3 grid(batch_size, (unsigned int)numKvHeads, 1);
    dim3 block(kBlockThreads, 1, 1);
    QType *qd = (QType*)q.cudaData;
    QType *od = (QType*)output.cudaData;
    if (pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3) {
        if (group == 2) {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_fp8_e4m3, 2><<<grid, block>>>(
                qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else if (group == 3) {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_fp8_e4m3, 3><<<grid, block>>>(
                qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_fp8_e4m3, 4><<<grid, block>>>(
                qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        }
    } else if (pagedKVCacheK->dataType == fastllm::DataType::BFLOAT16) {
        if (group == 2) {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_bfloat16, 2><<<grid, block>>>(
                qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else if (group == 3) {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_bfloat16, 3><<<grid, block>>>(
                qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else {
            FastllmPagedAttentionBatchGQAKernel<QType, __nv_bfloat16, 4><<<grid, block>>>(
                qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        }
    } else {
        if (group == 2) {
            FastllmPagedAttentionBatchGQAKernel<QType, half, 2><<<grid, block>>>(
                qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else if (group == 3) {
            FastllmPagedAttentionBatchGQAKernel<QType, half, 3><<<grid, block>>>(
                qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        } else {
            FastllmPagedAttentionBatchGQAKernel<QType, half, 4><<<grid, block>>>(
                qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, od,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
        }
    }
}

template <typename QType>
static void FastllmCudaPagedAttentionSplitLaunchSm70GqaD256Fp8(
    QType *qd, __nv_fp8_e4m3 *pagedK, __nv_fp8_e4m3 *pagedV,
    float *scratch,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int numKvHeads, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    dim3 grid(batch_size, (unsigned int)numKvHeads, (unsigned int)S);
    dim3 block(6 * 32, 1, 1);
    FastllmPagedAttentionSplitTiledGqaKernel<QType, __nv_fp8_e4m3, 256, 6><<<grid, block>>>(
        qd, pagedK, pagedV, scratch,
        qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
        numKvHeads, pageLen, q_stride_h, q_stride_n, scale, S);
}

static bool FastllmPagedUseFP4TiledGqa(fastllm::DataType type, int group, int headDim) {
    return type == fastllm::DataType::FP4_E2M1 && FastllmPagedUseGqaDecode() &&
        group >= 2 && group <= 8 && (headDim == 128 || headDim == 256);
}

template <typename QType, int HEAD_DIM>
static void FastllmCudaPagedAttentionSplitLaunchFP4TiledGqa(
    QType *qd, uint8_t *pagedK, uint8_t *pagedV, float *scratch,
    int32_t *qSizes, int32_t *pageSizes, int32_t *pageIndices, int32_t *lastPageLens,
    uint32_t batch, int numKvHeads, int group, int pageLen,
    int qStrideH, int qStrideN, float scale, int splits) {
    dim3 grid(batch, numKvHeads, splits);
    auto launch = [&](auto groupTag) {
        constexpr int G = decltype(groupTag)::value;
        FastllmPagedAttentionSplitTiledGqaKernel<QType, uint8_t, HEAD_DIM, G>
            <<<grid, G * 32>>>(qd, pagedK, pagedV, scratch,
                qSizes, pageSizes, pageIndices, lastPageLens, numKvHeads, pageLen,
                qStrideH, qStrideN, scale, splits);
    };
    switch (group) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
    }
}

template <typename QType, typename KVType>
static void FastllmCudaPagedAttentionSplitLaunchSm70GqaD256(
    QType *qd, KVType *pagedK, KVType *pagedV, float *scratch,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int H, int group, int numKvHeads, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    constexpr int kBlockThreads = FASTLLM_PAGED_SM70_GQA_D256_WARPS * 32;
    constexpr int kSubgroupsPerKvHead =
        6 / FASTLLM_PAGED_SM70_GQA_D256_SUBGROUP;
    dim3 grid(batch_size,
              (unsigned int)(numKvHeads * kSubgroupsPerKvHead),
              (unsigned int)S);
    dim3 block(kBlockThreads, 1, 1);
    FastllmPagedAttentionSplitSm70GqaD256Kernel<QType, KVType><<<grid, block>>>(
        qd, pagedK, pagedV, scratch,
        qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
        H, group, numKvHeads, pageLen, q_stride_h, q_stride_n, scale, S);
}

template <typename QType, typename KVType>
static void FastllmCudaPagedAttentionSplitLaunchGqa(
    QType *qd, KVType *pagedK, KVType *pagedV, float *scratch, QType *od,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S, dim3 block1) {
    dim3 grid1(batch_size, (unsigned int)numKvHeads, (unsigned int)S);
    if (group == 2) {
        FastllmPagedAttentionSplitGQAKernel<QType, KVType, 2><<<grid1, block1>>>(
            qd, pagedK, pagedV, scratch, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    } else if (group == 3) {
        FastllmPagedAttentionSplitGQAKernel<QType, KVType, 3><<<grid1, block1>>>(
            qd, pagedK, pagedV, scratch, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    } else {
        FastllmPagedAttentionSplitGQAKernel<QType, KVType, 4><<<grid1, block1>>>(
            qd, pagedK, pagedV, scratch, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    }
}

template <typename QType, int DIMS_PER_LANE>
static void FastllmPagedAttentionSplitKernelDispatchKV(
    dim3 grid1, dim3 block1, QType *qd, float *scratch,
    fastllm::Data *pagedKVCacheK, fastllm::Data *pagedKVCacheV,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    if (pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3) {
        FastllmPagedAttentionSplitKernel<QType, __nv_fp8_e4m3, DIMS_PER_LANE><<<grid1, block1>>>(
            qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, scratch,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    } else if (pagedKVCacheK->dataType == fastllm::DataType::FP4_E2M1) {
        FastllmPagedAttentionSplitKernel<QType, uint8_t, DIMS_PER_LANE><<<grid1, block1>>>(
            qd, (uint8_t*)pagedKVCacheK->cudaData, (uint8_t*)pagedKVCacheV->cudaData, scratch,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    } else if (pagedKVCacheK->dataType == fastllm::DataType::BFLOAT16) {
        FastllmPagedAttentionSplitKernel<QType, __nv_bfloat16, DIMS_PER_LANE><<<grid1, block1>>>(
            qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData, scratch,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    } else {
        FastllmPagedAttentionSplitKernel<QType, half, DIMS_PER_LANE><<<grid1, block1>>>(
            qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, scratch,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
    }
}

template <typename QType>
static void FastllmCudaPagedAttentionSplitLaunch(
    fastllm::Data &q, fastllm::Data &output, float *scratch,
    float *combineStats,
    fastllm::Data *pagedKVCacheK, fastllm::Data *pagedKVCacheV,
    int32_t *qSizesData, int32_t *pageSizesData, int32_t *pageIndexsData, int32_t *lastPageLensData,
    uint32_t batch_size, int H, int group, int numKvHeads, int headDim, int pageLen,
    int q_stride_h, int q_stride_n, float scale, int S) {
    const unsigned int kBlockThreads = 256;   // 8 warps
    dim3 block1(kBlockThreads, 1, 1);
    QType *qd = (QType*)q.cudaData;
    QType *od = (QType*)output.cudaData;
    const bool useGqa = pagedKVCacheK->dataType != fastllm::DataType::FP4_E2M1 &&
        FastllmPagedUseGqaDecodeFor(group, headDim, H, numKvHeads);
    const bool useSm7xGqaD256 =
        pagedKVCacheK->dataType != fastllm::DataType::FP4_E2M1 &&
        FastllmPagedUseSm7xGqaD256DecodeFor(group, headDim, H, numKvHeads);
    const bool useSm7xGqaD256Fp8 = useSm7xGqaD256 &&
        pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3;

    const bool useFP4Tiled = FastllmPagedUseFP4TiledGqa(pagedKVCacheK->dataType, group, headDim);
    if (useFP4Tiled) {
        auto launch = [&](auto dimTag) {
            FastllmCudaPagedAttentionSplitLaunchFP4TiledGqa<QType, decltype(dimTag)::value>(
                qd, (uint8_t*)pagedKVCacheK->cudaData, (uint8_t*)pagedKVCacheV->cudaData, scratch,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, numKvHeads, group, pageLen, q_stride_h, q_stride_n, scale, S);
        };
        if (headDim == 128) launch(std::integral_constant<int, 128>{});
        else launch(std::integral_constant<int, 256>{});
    } else if (useSm7xGqaD256Fp8) {
        FastllmCudaPagedAttentionSplitLaunchSm70GqaD256Fp8<QType>(
            qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData,
            (__nv_fp8_e4m3*)pagedKVCacheV->cudaData, scratch,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            batch_size, numKvHeads, pageLen,
            q_stride_h, q_stride_n, scale, S);
    } else if (useSm7xGqaD256) {
        if (pagedKVCacheK->dataType == fastllm::DataType::BFLOAT16) {
            FastllmCudaPagedAttentionSplitLaunchSm70GqaD256<QType, __nv_bfloat16>(
                qd, (__nv_bfloat16*)pagedKVCacheK->cudaData,
                (__nv_bfloat16*)pagedKVCacheV->cudaData, scratch,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, H, group, numKvHeads, pageLen,
                q_stride_h, q_stride_n, scale, S);
        } else {
            FastllmCudaPagedAttentionSplitLaunchSm70GqaD256<QType, half>(
                qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData, scratch,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, H, group, numKvHeads, pageLen,
                q_stride_h, q_stride_n, scale, S);
        }
    } else if (useGqa) {
        if (pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3) {
            FastllmCudaPagedAttentionSplitLaunchGqa<QType, __nv_fp8_e4m3>(
                qd, (__nv_fp8_e4m3*)pagedKVCacheK->cudaData, (__nv_fp8_e4m3*)pagedKVCacheV->cudaData,
                scratch, od, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S, block1);
        } else if (pagedKVCacheK->dataType == fastllm::DataType::BFLOAT16) {
            FastllmCudaPagedAttentionSplitLaunchGqa<QType, __nv_bfloat16>(
                qd, (__nv_bfloat16*)pagedKVCacheK->cudaData, (__nv_bfloat16*)pagedKVCacheV->cudaData,
                scratch, od, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S, block1);
        } else {
            FastllmCudaPagedAttentionSplitLaunchGqa<QType, half>(
                qd, (half*)pagedKVCacheK->cudaData, (half*)pagedKVCacheV->cudaData,
                scratch, od, qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S, block1);
        }
    } else {
        dim3 grid1(batch_size, (unsigned int)H, (unsigned int)S);
        if (headDim <= 128) {
            FastllmPagedAttentionSplitKernelDispatchKV<QType, 4>(
                grid1, block1, qd, scratch, pagedKVCacheK, pagedKVCacheV,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
        } else {
            FastllmPagedAttentionSplitKernelDispatchKV<QType, 8>(
                grid1, block1, qd, scratch, pagedKVCacheK, pagedKVCacheV,
                qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
        }
    }
    dim3 grid2(batch_size, (unsigned int)H, 1);
    dim3 block2((unsigned int)headDim, 1, 1);
    if ((useSm7xGqaD256Fp8 || pagedKVCacheK->dataType == fastllm::DataType::FP4_E2M1) && combineStats != nullptr) {
        FastllmPagedAttentionCombineExp2StatsKernel<<<grid2, 256>>>(
            scratch, combineStats, H, headDim, S);
        constexpr int kCombineWarps = 8;
        dim3 grid3(batch_size, (unsigned int)H,
                   (unsigned int)((headDim + kCombineWarps - 1) /
                                  kCombineWarps));
        FastllmPagedAttentionCombineExp2OutputKernel<QType><<<grid3, 256>>>(
            scratch, combineStats, od, qSizesData, H, headDim, S);
    } else if (useSm7xGqaD256) {
        grid2.y = (unsigned int)numKvHeads;
        FastllmPagedAttentionCombineGQAKernel<QType, 6><<<grid2, block2>>>(
            scratch, od, qSizesData, H, group, headDim, S);
    } else if (useGqa) {
        grid2.y = (unsigned int)numKvHeads;
        if (group == 2) {
            FastllmPagedAttentionCombineGQAKernel<QType, 2><<<grid2, block2>>>(
                scratch, od, qSizesData, H, group, headDim, S);
        } else if (group == 3) {
            FastllmPagedAttentionCombineGQAKernel<QType, 3><<<grid2, block2>>>(
                scratch, od, qSizesData, H, group, headDim, S);
        } else {
            FastllmPagedAttentionCombineGQAKernel<QType, 4><<<grid2, block2>>>(
                scratch, od, qSizesData, H, group, headDim, S);
        }
    } else {
        FastllmPagedAttentionCombineKernel<QType><<<grid2, block2>>>(
            scratch, od, qSizesData, H, headDim, S);
    }
}

// 使用可捕获 kernel 计算批量分页注意力。读取 device 端元数据，输出 token-major [totalTokens, H, headDim]。
static bool FastllmCudaHalfPagedAttentionBatchCapturable(
    fastllm::Data &q,
    fastllm::Data &kCaches,
    fastllm::Data &vCaches,
    fastllm::Data &qSizes,
    fastllm::Data &pageSizes,
    fastllm::Data &pageIndexs,
    fastllm::Data &lastPageLens,
    fastllm::Data &output,
    int group,
    float scale) {
    uint32_t batch_size = qSizes.dims[0] - 1;
    int numKvHeads = kCaches.dims[0];
    int H = group * numKvHeads;
    int q2 = q.dims[2];
    fastllm::Data *pagedKVCacheK = kCaches.pagedKVCacheData;
    fastllm::Data *pagedKVCacheV = vCaches.pagedKVCacheData;
    int pageLen = kCaches.pageLen;
    int headDim = pagedKVCacheK->dims[3];
    int totalTokens = q.dims[1];

    int q_stride_h = q.strides.size() >= 1 ? (int)q.strides[0] : (totalTokens * q2);
    int q_stride_n = q.strides.size() >= 2 ? (int)q.strides[1] : q2;

    // 解码（每 batch 1 个 query，totalTokens == batch_size）时优先用 split-KV，提升 SM 利用率，
    // 使长上下文下解码基本不掉速。
    bool isDecode = (totalTokens == (int)batch_size);
    int32_t *qSizesData = (int32_t*)qSizes.cudaData;
    int32_t *pageSizesData = (int32_t*)pageSizes.cudaData;
    int32_t *pageIndexsData = (int32_t*)pageIndexs.cudaData;
    int32_t *lastPageLensData = (int32_t*)lastPageLens.cudaData;

    if (!FastllmPagedForceNoSplit() && isDecode && headDim > 0 && headDim <= 256) {
        bool capturing = false;
        cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &captureStatus) == cudaSuccess &&
            captureStatus != cudaStreamCaptureStatusNone) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
        int device = -1;
        cudaGetDevice(&device);
        const int kMaxDecodeBatch = 32;   // 与 qwen3 的 maxCudaGraphDecodeBatch 一致
        const bool useGqa =
            pagedKVCacheK->dataType != fastllm::DataType::FP4_E2M1 &&
            FastllmPagedUseGqaDecodeFor(group, headDim, H, numKvHeads);
        const bool useSm7xGqaD256 =
            pagedKVCacheK->dataType != fastllm::DataType::FP4_E2M1 &&
            FastllmPagedUseSm7xGqaD256DecodeFor(
                group, headDim, H, numKvHeads);
        const bool useSm7xGqaD256Fp8 = useSm7xGqaD256 &&
            pagedKVCacheK->dataType == fastllm::DataType::FP8_E4M3;

        const bool useFP4Tiled = FastllmPagedUseFP4TiledGqa(pagedKVCacheK->dataType, group, headDim);
        int parallelHeads = H;
        int splitTarget = FASTLLM_PAGED_SPLIT_TARGET_BLOCKS;
        if (useSm7xGqaD256Fp8 || useFP4Tiled) {
            parallelHeads = numKvHeads;
            splitTarget = FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_SM7X_FP8_D256;
        } else if (useSm7xGqaD256) {
            parallelHeads = numKvHeads *
                (group / FASTLLM_PAGED_SM70_GQA_D256_SUBGROUP);
            splitTarget = FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_GQA;
        } else if (useGqa) {
            parallelHeads = numKvHeads;
            splitTarget = FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_GQA;
        }
        int S = FastllmChoosePagedSplits(
            batch_size, parallelHeads, splitTarget);

        size_t capacitySlots = 0;
        float *combineStats = nullptr;
        float *scratch = FastllmGetPagedSplitScratch(
            device, H, kMaxDecodeBatch, headDim, useSm7xGqaD256Fp8 || pagedKVCacheK->dataType == fastllm::DataType::FP4_E2M1,
            capacitySlots, combineStats, capturing);
        if (useGqa && S == 1) {
            if (q.dataType == fastllm::DataType::BFLOAT16) {
                FastllmCudaPagedAttentionBatchGqaLaunch<__nv_bfloat16>(
                    q, output, pagedKVCacheK, pagedKVCacheV,
                    qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                    batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
            } else {
                FastllmCudaPagedAttentionBatchGqaLaunch<half>(
                    q, output, pagedKVCacheK, pagedKVCacheV,
                    qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                    batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
            }
            output.Resize({totalTokens, H, q2});
            return true;
        }
        if (scratch != nullptr && capacitySlots >= (size_t)batch_size * H * S && S > 1) {
            if (q.dataType == fastllm::DataType::BFLOAT16) {
                FastllmCudaPagedAttentionSplitLaunch<__nv_bfloat16>(
                    q, output, scratch, combineStats,
                    pagedKVCacheK, pagedKVCacheV,
                    qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                    batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
            } else {
                FastllmCudaPagedAttentionSplitLaunch<half>(
                    q, output, scratch, combineStats,
                    pagedKVCacheK, pagedKVCacheV,
                    qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
                    batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale, S);
            }
            output.Resize({totalTokens, H, q2});
            return true;
        }
        // 否则落到下面的非切分 per-Q-head kernel（S==1 非 GQA 或 scratch 不可用）。
    }

    bool ok;
    if (q.dataType == fastllm::DataType::BFLOAT16) {
        ok = FastllmCudaPagedAttentionBatchKernelLaunch<__nv_bfloat16>(
            q, output, pagedKVCacheK, pagedKVCacheV,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    } else {
        ok = FastllmCudaPagedAttentionBatchKernelLaunch<half>(
            q, output, pagedKVCacheK, pagedKVCacheV,
            qSizesData, pageSizesData, pageIndexsData, lastPageLensData,
            batch_size, H, group, numKvHeads, headDim, pageLen, q_stride_h, q_stride_n, scale);
    }
    if (ok) {
        // 输出物理布局已是 token-major [totalTokens, H, headDim]，仅更新 dims。
        output.Resize({totalTokens, H, q2});
    }
    return ok;
}

bool FastllmCudaHalfPagedAttentionBatchFastllmFallback(
    fastllm::Data &q,
    fastllm::Data &kCaches,
    fastllm::Data &vCaches,
    fastllm::Data &qSizes,
    fastllm::Data &pageSizes,
    fastllm::Data &pageIndexs,
    fastllm::Data &lastPageLens,
    fastllm::Data &output,
    int group,
    float scale) {
    uint32_t batch_size = qSizes.dims[0] - 1;
    if (batch_size == 0) {
        return false;
    }

    const bool fp4 = kCaches.pagedKVCacheData != nullptr &&
        kCaches.pagedKVCacheData->dataType == fastllm::DataType::FP4_E2M1;
    if (fp4) {
        fastllm::AssertInFastLLM(vCaches.pagedKVCacheData != nullptr &&
            vCaches.pagedKVCacheData->dataType == fastllm::DataType::FP4_E2M1 &&
            kCaches.pagedKVCacheData->dims.size() == 4 &&
            vCaches.pagedKVCacheData->dims == kCaches.pagedKVCacheData->dims &&
            (q.dataType == fastllm::DataType::FLOAT16 || q.dataType == fastllm::DataType::BFLOAT16) &&
            output.dataType == q.dataType && q.dims.size() == 3 &&
            group > 0 && q.dims[0] == group * kCaches.dims[0] &&
            (q.dims[2] == 128 || q.dims[2] == 256) &&
            q.dims[2] == kCaches.pagedKVCacheData->dims[3],
            "Native FP4 paged attention requires matching KV shapes, FP16/BF16 queries and head_dim 128/256.\n");
    }

    // 路由：
    //  - 解码阶段（每个 batch 仅 1 个 query，totalTokens == batch_size）或正处于 CUDA graph 流捕获时，
    //    使用完全从 device 元数据驱动的可捕获 kernel（无同步拷贝 / malloc / free）。这样 decode 的
    //    CUDA graph 捕获与重放才能正确工作（FlashInfer 不支持的 GPU 上）。
    //  - native prefill 走 chunked cublas 路径：K/V/qk 使用固定 workspace 分块复用，
    //    避免长上下文下全量 gather+cublas 反复申请递增的大块显存。
    bool capturing = false;
    {
        cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &captureStatus) == cudaSuccess &&
            captureStatus != cudaStreamCaptureStatusNone) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
    }
    // Small verification batches are not prefill. Reuse each paged KV load
    // across three GQA heads and fuse QK, causal softmax and PV in a split
    // kernel. With multiple requests, each CTA finishes its own rows directly.
    const char *smallTFlag = std::getenv("FASTLLM_PAGED_SM70_SMALL_T");
    if ((!smallTFlag || (std::strcmp(smallTFlag, "0") && std::strcmp(smallTFlag, "false"))) &&
        group == 6 && q.dims.size() == 3 &&
        q.dims[1] > int(batch_size) && q.dims[1] <= 8LL * batch_size && q.dims[2] == 256 &&
        kCaches.dims.size() == 3 && kCaches.dims[1] <= 4096 &&
        q.dataType == fastllm::DataType::FLOAT16 && output.dataType == q.dataType &&
        kCaches.pagedKVCacheData && vCaches.pagedKVCacheData &&
        kCaches.pagedKVCacheData->dataType == fastllm::DataType::FLOAT16 &&
        vCaches.pagedKVCacheData->dataType == fastllm::DataType::FLOAT16 &&
        kCaches.pagedKVCacheData->dims.size() == 4 &&
        kCaches.pagedKVCacheData->dims[3] == 256 &&
        vCaches.pagedKVCacheData->dims == kCaches.pagedKVCacheData->dims &&
        kCaches.pageLen > 0 && kCaches.pageLen == vCaches.pageLen &&
        q.dims[0] == group * kCaches.dims[0] && FastllmCudaRuntimeArch() == 70) {
        const int T = q.dims[1], H = q.dims[0], kvHeads = kCaches.dims[0];
        const int qStrideH = q.strides.size() >= 1 ? q.strides[0] : T * 256;
        const int qStrideT = q.strides.size() >= 2 ? q.strides[1] : 256;
        if (batch_size > 1) {
            FastllmPagedAttentionSplitSm70GqaD256Kernel<half, half, true, true>
                <<<dim3(T, kvHeads * 2), 128>>>(
                    (half*)q.cudaData, (half*)kCaches.pagedKVCacheData->cudaData,
                    (half*)vCaches.pagedKVCacheData->cudaData, nullptr,
                    (int32_t*)qSizes.cudaData, (int32_t*)pageSizes.cudaData,
                    (int32_t*)pageIndexs.cudaData, (int32_t*)lastPageLens.cudaData,
                    H, group, kvHeads, kCaches.pageLen, qStrideH, qStrideT, scale, 1,
                    (half*)output.cudaData, batch_size);
            output.Resize({T, H, 256});
            return true;
        }
        const int S = FastllmChoosePagedSplits(T, kvHeads * 2, FASTLLM_PAGED_SPLIT_TARGET_BLOCKS_GQA);
        int device = -1;
        cudaGetDevice(&device);
        size_t slots = 0;
        float *unusedStats = nullptr;
        float *scratch = FastllmGetPagedSplitScratch(device, H, 32, 256, false,
                                                     slots, unusedStats, capturing);
        if (scratch && slots >= size_t(T) * H * S) {
            FastllmPagedAttentionSplitSm70GqaD256Kernel<half, half, true>
                <<<dim3(T, kvHeads * 2, S), 128>>>(
                    (half*)q.cudaData, (half*)kCaches.pagedKVCacheData->cudaData,
                    (half*)vCaches.pagedKVCacheData->cudaData, scratch,
                    (int32_t*)qSizes.cudaData, (int32_t*)pageSizes.cudaData,
                    (int32_t*)pageIndexs.cudaData, (int32_t*)lastPageLens.cudaData,
                    H, group, kvHeads, kCaches.pageLen, qStrideH, qStrideT, scale, S);
            // Parallelize the merge across Q heads as well as query tokens.
            FastllmPagedAttentionCombineGQAKernel<half, 1, true>
                <<<dim3(T, H), 256>>>(scratch, (half*)output.cudaData,
                    (int32_t*)qSizes.cudaData, H, 1, 256, S);
            output.Resize({T, H, 256});
            return true;
        }
    }
    bool isDecode = (q.dims.size() >= 2 && (int)q.dims[1] == (int)batch_size);
    if ((capturing || isDecode || (fp4 && FastllmCudaRuntimeArch() < 70)) &&
        kCaches.pagedKVCacheData != nullptr && vCaches.pagedKVCacheData != nullptr &&
        (q.dataType == fastllm::DataType::FLOAT16 || q.dataType == fastllm::DataType::BFLOAT16)) {
        return FastllmCudaHalfPagedAttentionBatchCapturable(
            q, kCaches, vCaches, qSizes, pageSizes, pageIndexs, lastPageLens, output, group, scale);
    }
    // The chunked cuBLAS path is tuned around the SM70+ FP16 execution model.
    // Pascal (SM60) has no tensor cores and can fail inside the grouped/native
    // prefill sequence before cuBLAS reports the originating kernel error, so
    // retain the established gather + native-attention fallback there.
    bool useChunkedCublasPrefill = !isDecode && FastllmCudaRuntimeArch() >= 70;
    if (useChunkedCublasPrefill) {
        static thread_local bool loggedChunkedCublasPrefill = false;
        if (!loggedChunkedCublasPrefill) {
            printf("[Fastllm] Native paged prefill uses chunked cublas attention.\n");
            loggedChunkedCublasPrefill = true;
        }
    }

    if (batch_size == 1 && !useChunkedCublasPrefill) {
        return FastllmCudaHalfPagedAttentionFastllmFallback(q, kCaches, vCaches, output, group, scale);
    }

    int q2 = q.dims[2];
    int numKvHeads = kCaches.dims[0];
    uint32_t num_qo_heads_per_batch = (uint32_t)group * (uint32_t)numKvHeads;
    if (num_qo_heads_per_batch == 0) {
        printf("FastllmCudaHalfPagedAttentionBatchFastllmFallback: invalid head layout.\n");
        return false;
    }
    fastllm::Data *pagedKVCacheK = kCaches.pagedKVCacheData;
    fastllm::Data *pagedKVCacheV = vCaches.pagedKVCacheData;
    if (pagedKVCacheK == nullptr || pagedKVCacheV == nullptr) {
        printf("FastllmCudaHalfPagedAttentionBatchFastllmFallback: pagedKVCacheData is nullptr.\n");
        exit(0);
    }
    int pageLen = kCaches.pageLen;
    int headDim = pagedKVCacheK->dims[3];

    if (q.dataType != fastllm::DataType::FLOAT16 &&
        !(useChunkedCublasPrefill && q.dataType == fastllm::DataType::BFLOAT16)) {
        printf("FastllmCudaHalfPagedAttentionBatchFastllmFallback: only FLOAT16 query is supported by the legacy path.\n");
        return false;
    }

    // GeneratePagedBatchParams refreshes cpuIntDatas for prefill (including
    // speculative multi-token verify) immediately before uploading the same
    // metadata. Reuse that authoritative host copy here: reading four tiny
    // arrays back from the GPU at every attention layer serializes the PTDS
    // and costs much more than the payload. Decode can update metadata only
    // on-device, so its legacy fallback must still read the CUDA buffers.
    auto loadHostInts = [useChunkedCublasPrefill](
            fastllm::Data &data, int count,
            const std::vector<int> &fallbackHost) -> std::vector<int32_t> {
        std::vector<int32_t> host((size_t)std::max(count, 0));
        if (count <= 0) {
            return host;
        }
        if (useChunkedCublasPrefill &&
            (int)fallbackHost.size() >= count) {
            for (int i = 0; i < count; ++i) {
                host[i] = fallbackHost[i];
            }
            return host;
        }
        if (data.dataDevice == fastllm::DataDevice::CUDA && data.cudaData != nullptr) {
            FastllmCudaCopyFromDeviceToHost(host.data(), data.cudaData, (size_t)count * sizeof(int32_t));
        } else {
            for (int i = 0; i < count && i < (int)fallbackHost.size(); i++) {
                host[i] = fallbackHost[i];
            }
        }
        return host;
    };

    std::vector<int32_t> qSizesHost = loadHostInts(qSizes, (int)batch_size + 1, qSizes.cpuIntDatas);
    std::vector<int32_t> pageSizesHost = loadHostInts(pageSizes, (int)batch_size + 1, pageSizes.cpuIntDatas);
    std::vector<int32_t> lastPageLensHost = loadHostInts(lastPageLens, (int)batch_size, lastPageLens.cpuIntDatas);
    int totalPages = pageSizesHost.empty() ? 0 : pageSizesHost[batch_size];
    std::vector<int32_t> pageIndexsHost = loadHostInts(pageIndexs, totalPages, pageIndexs.cpuIntDatas);

    // q 的物理布局与 FlashInfer 一致：head-major [num_qo_heads_per_batch, totalTokens, headDim]，
    // 各 batch 的 query 沿 token 维（dim1）按 qSizes 拼接（ragged）。注意 batch 内部 query 不是连续的，
    // 同一 head 内只取该 batch 对应的 token 段，head 之间的跨度仍是 totalTokens*headDim。
    int H = (int)num_qo_heads_per_batch;
    int totalTokens = qSizesHost.empty() ? 0 : qSizesHost[batch_size];
    size_t unit = sizeof(half);

    bool ok = true;
    for (uint32_t b = 0; b < batch_size; b++) {
        int qo_start = qSizesHost[b];
        int qo_len = qSizesHost[b + 1] - qo_start;
        if (qo_len <= 0) {
            continue;
        }
        int page_start = pageSizesHost[b];
        int page_end = pageSizesHost[b + 1];
        std::vector<int32_t> pageIndices((size_t)(page_end - page_start));
        for (int i = page_start; i < page_end; i++) {
            pageIndices[i - page_start] = pageIndexsHost[i];
        }
        int lastPageLen = lastPageLensHost[b];
        const int32_t *pageIndicesGpu = nullptr;
        if (pageIndexs.dataDevice == fastllm::DataDevice::CUDA && pageIndexs.cudaData != nullptr) {
            pageIndicesGpu = (const int32_t*)pageIndexs.cudaData + page_start;
        }

        bool decodeLayout = (q.dims.size() >= 2 && q.dims[1] == 1);
        if (useChunkedCublasPrefill && !decodeLayout) {
            int qHeadStride = q.strides.size() >= 1 ? (int)q.strides[0] : totalTokens * q2;
            int qTokenStride = q.strides.size() >= 2 ? (int)q.strides[1] : q2;
            size_t qUnit = q.dataType == fastllm::DataType::BFLOAT16 ? sizeof(__nv_bfloat16) : sizeof(half);
            size_t outUnit = output.dataType == fastllm::DataType::BFLOAT16 ? sizeof(__nv_bfloat16) : sizeof(half);
            void *qBatchBase = (uint8_t*)q.cudaData + (size_t)qo_start * qTokenStride * qUnit;
            void *outBatchBase = (uint8_t*)output.cudaData + (size_t)qo_start * H * q2 * outUnit;
            bool okBatch = FastllmCudaPagedAttentionNativeChunkedCublasRaw(
                qBatchBase, q.dataType, H, qo_len, q2, qHeadStride, qTokenStride,
                pageIndices, pageIndicesGpu, lastPageLen,
                pagedKVCacheK, pagedKVCacheV, pageLen, numKvHeads, headDim,
                outBatchBase, output.dataType, q2, H * q2, group, scale);
            if (okBatch) {
                ok = okBatch && ok;
                continue;
            }
            ok = false;
            continue;
        }

        // 该 batch 的 query。q 有两种物理布局：
        //  - prefill：head-major [H, totalTokens, headDim]，各 batch 沿 token 维（dim1）拼接（ragged），
        //    某个 batch 的 token 段在每个 head 内并不连续（head 跨度=totalTokens*headDim）。
        //  - decode（q.dims[1]==1）：batch-major [bsz*H, 1, headDim]，batch b 占据连续的 H 行，
        //    该 batch 是一段连续的 [H, 1, headDim]。
        // 底层 FastllmCudaHalfAttention 的 cublas 批量 GEMM 路径假设同一 kv-head 下的 group 个 head
        // 在内存中按 head 跨度=q1*headDim 连续排布，无法处理 prefill 这种 head 跨度=totalTokens*headDim
        // 的跨步视图。因此 prefill 时必须先把该 batch 的 query 收集成连续的 [H, qo_len, headDim]。
        fastllm::Data qBatch;
        qBatch.dataType = fastllm::DataType::FLOAT16;
        qBatch.dataDevice = fastllm::DataDevice::CUDA;
        qBatch.isFake = true;
        qBatch.Resize({H, qo_len, q2});
        bool qBatchOwned = false;
        if (decodeLayout) {
            // batch b 是一段连续的 [H, 1, headDim]，可直接做视图。
            qBatch.cudaData = (uint8_t*)q.cudaData + (size_t)b * H * q2 * unit;
        } else {
            // prefill：把跨步的 token 段收集成连续缓冲。
            // 源中 head h、token t 位于偏移 (h*totalTokens + qo_start + t)*headDim。
            qBatch.cudaData = FastllmCudaMalloc((size_t)H * qo_len * q2 * unit);
            qBatchOwned = true;
            cudaMemcpy2D(qBatch.cudaData, (size_t)qo_len * q2 * unit,
                         (uint8_t*)q.cudaData + (size_t)qo_start * q.strides[1] * unit,
                         (size_t)q.strides[0] * unit,
                         (size_t)qo_len * q2 * unit, (size_t)H,
                         cudaMemcpyDeviceToDevice);
        }

        // Native 的输出是连续 head-major 写入，这里用一块连续临时缓冲承接，再让 Native 转置为 token-major。
        fastllm::Data tmpOut;
        tmpOut.dataType = output.dataType;
        tmpOut.dataDevice = fastllm::DataDevice::CUDA;
        tmpOut.Resize({H, qo_len, q2});
        tmpOut.cudaData = FastllmCudaMalloc((size_t)H * qo_len * q2 * unit);
        tmpOut.isFake = true; // 内存由本函数显式管理

        bool okBatch = FastllmCudaHalfPagedAttentionNative(qBatch, pageIndices, lastPageLen,
                                                           pagedKVCacheK, pagedKVCacheV,
                                                           pageLen, numKvHeads, headDim,
                                                           tmpOut, group, scale, /*permuteOutput=*/true);
        if (okBatch) {
            // tmpOut 现为 token-major [qo_len, H, headDim]，拷贝到整体输出对应的 token 偏移处。
            cudaMemcpy((uint8_t*)output.cudaData + (size_t)qo_start * H * q2 * unit,
                       tmpOut.cudaData, (size_t)qo_len * H * q2 * unit, cudaMemcpyDeviceToDevice);
        }
        FastllmCudaFree(tmpOut.cudaData);
        if (qBatchOwned) {
            FastllmCudaFree(qBatch.cudaData);
        }
        ok = okBatch && ok;
    }
    if (ok) {
        // 整体输出为 token-major [totalTokens, num_qo_heads_per_batch, headDim]，与 FlashInfer 输出布局一致。
        output.Resize({totalTokens, H, q2});
        DeviceSync();
    }
    return ok;
}
