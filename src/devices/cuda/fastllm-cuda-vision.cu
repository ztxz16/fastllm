#include "devices/cuda/fastllm-cuda-vision.h"
#include "devices/cuda/fastllm-cuda.cuh"

#ifndef USE_ROCM
#include "devices/cuda/fastllm-cuda-rope.cuh"
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTLLM_ENABLE_FLASHINFER
#include "devices/cuda/fastllm-dense-prefill.cuh"
#endif
#endif

#include <algorithm>
#include <climits>
#include <cstdio>

bool FastllmCudaVisionLinearFloat32(const fastllm::Data &input,
                                    const fastllm::Data &weight,
                                    fastllm::Data &output) {
    using namespace fastllm;
    if (input.dataDevice != DataDevice::CUDA || weight.dataDevice != DataDevice::CUDA ||
        output.dataDevice != DataDevice::CUDA || input.dataType != weight.dataType ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dataDeviceIds != output.dataDeviceIds ||
        output.dataType != DataType::FLOAT32 || input.dims.empty() || weight.dims.size() != 2 ||
        input.dims.back() != weight.dims[1] || input.dims.back() <= 0 ||
        input.Count(0) / input.dims.back() > INT_MAX ||
        input.cudaData == nullptr || weight.cudaData == nullptr || output.cudaData == nullptr) {
        return false;
    }
    cudaDataType_t operandType;
    if (input.dataType == DataType::FLOAT16) operandType = CUDA_R_16F;
    else if (input.dataType == DataType::BFLOAT16) operandType = CUDA_R_16BF;
    else if (input.dataType == DataType::FLOAT32) operandType = CUDA_R_32F;
    else return false;
    const int m = input.dims.back(), k = weight.dims[0];
    const int n = input.Count(0) / m;
    if (n <= 0 || k <= 0 || output.Count(0) != (uint64_t)n * k) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N, k, n, m,
        &alpha, weight.cudaData, operandType, m,
        input.cudaData, operandType, m, &beta,
        output.cudaData, CUDA_R_32F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[Vision] FP32 partial GEMM failed: status=%d, n=%d, m=%d, k=%d.\n",
                (int)status, n, m, k);
        return false;
    }
    return true;
}

namespace {
    __global__ void VisionFloat32ToHalfKernel(const float *input, half *output, uint64_t count) {
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < count; i += (uint64_t)blockDim.x * gridDim.x) {
            output[i] = __float2half_rn(input[i]);
        }
    }
}

bool FastllmCudaVisionFloat32ToHalf(const fastllm::Data &input,
                                  fastllm::Data &output) {
    using namespace fastllm;
    if (input.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dataDeviceIds != output.dataDeviceIds ||
        input.dataType != DataType::FLOAT32 || output.dataType != DataType::FLOAT16 ||
        input.dims != output.dims || input.dims.empty() ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        input.cudaData == output.cudaData) {
        return false;
    }
    const uint64_t count = input.Count(0);
    if (count == 0) return true;
    const int blocks = (int)std::min<uint64_t>((count + 255) / 256, 4096);
    VisionFloat32ToHalfKernel<<<blocks, 256>>>(
        (const float*)input.cudaData, (half*)output.cudaData, count);
    return cudaPeekAtLastError() == cudaSuccess;
}

#ifndef USE_ROCM
namespace {
    void VisionCudaTensor(fastllm::Data &out, const fastllm::Data &like,
                          fastllm::DataType type, const std::vector<int> &shape) {
        out.dataType = type;
        out.Resize(shape);
        out.ToDevice(fastllm::DataDevice::CUDA, like.dataDeviceIds, false);
        out.Allocate(false);
    }

    __global__ void VisionAngles(const float *h, const float *w, float2 *table,
                                 int tokens, int halfDim) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)tokens * halfDim;
             i += blockDim.x * gridDim.x) {
            int d = i % halfDim, quarter = halfDim / 2;
            float pos = d < quarter ? h[i / halfDim] : w[i / halfDim];
            float angle = FastllmPreciseRopeAngle(pos, d % quarter, halfDim, 10000.0f);
            table[i] = make_float2(cosf(angle), sinf(angle));
        }
    }

    __global__ void VisionPackQKV(const half *qkv, const float2 *angles,
                                  half *q, half *k, half *v, int tokens, int spatial,
                                  int heads, int sourceHeads, int dim, int width, bool tokenMajor) {
        int halfWidth = width / 2, halfDim = dim / 2;
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)tokens * heads * halfWidth;
             i += blockDim.x * gridDim.x) {
            int d = i % halfWidth, head = i / halfWidth % heads, row = i / (heads * halfWidth);
            size_t dest = tokenMajor ? (size_t)row * heads + head :
                ((size_t)(row / spatial) * heads + head) * spatial + row % spatial;
            dest *= width;
            if (d >= halfDim) {
                int pad = dim + 2 * (d - halfDim);
                q[dest + pad] = k[dest + pad] = v[dest + pad] = __float2half(0);
                q[dest + pad + 1] = k[dest + pad + 1] = v[dest + pad + 1] = __float2half(0);
                continue;
            }
            size_t src = ((size_t)row * 3 * sourceHeads + head) * dim + d;
            float2 rot = angles[(size_t)row * halfDim + d];
            FastllmRopePair(qkv[src], qkv[src + halfDim], rot.x, rot.y,
                            q[dest + d], q[dest + d + halfDim]);
            src += sourceHeads * dim;
            FastllmRopePair(qkv[src], qkv[src + halfDim], rot.x, rot.y,
                            k[dest + d], k[dest + d + halfDim]);
            src += sourceHeads * dim;
            v[dest + d] = qkv[src];
            v[dest + d + halfDim] = qkv[src + halfDim];
        }
    }

    __global__ void VisionStoreHeads(const half *in, half *out, size_t count, int spatial,
                                     int group, int heads, int dim, int width, bool tokenMajor) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
            size_t packed = i / dim, row = packed / group;
            int head = packed % group, d = i % dim;
            size_t src = tokenMajor ? packed : (row / spatial * group + head) * spatial + row % spatial;
            out[(row * heads + head) * dim + d] = in[src * width + d];
        }
    }
}

bool FastllmCudaVisionAttention(fastllm::Data &qkv, fastllm::Data &positionH,
                                fastllm::Data &positionW, fastllm::Data &angles,
                                int frames, int heads, int dim, fastllm::Data &output) {
    using namespace fastllm;
    if (qkv.dataType != FLOAT16 || qkv.dataDevice != DataDevice::CUDA || !qkv.cudaData ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || dim <= 0 || dim % 4 ||
        heads <= 0 || frames <= 0 || qkv.dims[2] != 3 * heads * dim) return false;
    const int tokens = qkv.dims[1];
    if (tokens <= 0 || tokens % frames || positionH.Count(0) != tokens || positionW.Count(0) != tokens)
        return false;
    const int spatial = tokens / frames;
    if (angles.dims.empty()) {
        positionH.ToDevice(DataDevice::CUDA, qkv.dataDeviceIds);
        positionW.ToDevice(DataDevice::CUDA, qkv.dataDeviceIds);
        VisionCudaTensor(angles, qkv, FLOAT32, {tokens, dim});
        const size_t pairs = (size_t)tokens * (dim / 2);
        VisionAngles<<<(int)std::min<size_t>(4096, (pairs + 255) / 256), 256>>>(
            (const float *)positionH.cudaData, (const float *)positionW.cudaData,
            (float2 *)angles.cudaData, tokens, dim / 2);
    }
    bool flash = false;
#ifdef FASTLLM_ENABLE_FLASHINFER
    flash = spatial >= 256 && (dim == 72 || dim == 96 || dim == 128) && FastllmCudaFlashInferSupported();
#endif

    const int headStep = std::max(1, std::min(heads, FastllmVisionAttentionHeadRows / spatial));
    const int frameStep = std::max(1, std::min(frames, FastllmVisionAttentionHeadRows / (headStep * spatial)));
    const float scale = 1.0f / std::sqrt((float)dim);
    VisionCudaTensor(output, qkv, FLOAT16, {1, tokens, heads * dim});
    for (int frame = 0; frame < frames; frame += frameStep) {
        const int frameCount = std::min(frames - frame, frameStep);
        const int rows = frameCount * spatial;
        const size_t firstRow = (size_t)frame * spatial;
        for (int head = 0; head < heads; head += headStep) {
            const int group = std::min(heads - head, headStep);
            Data q, k, v, result;
            auto pack = [&](bool tokenMajor, int width) {
                for (auto *part : {&q, &k, &v}) {
                    part->FreeSpace();
                    VisionCudaTensor(*part, qkv, FLOAT16, {frameCount * group, spatial, width});
                }
                const size_t n = (size_t)rows * group * width / 2;
                VisionPackQKV<<<(int)std::min<size_t>(4096, (n + 255) / 256), 256>>>(
                    (const half *)qkv.cudaData + firstRow * 3 * heads * dim + head * dim,
                    (const float2 *)angles.cudaData + firstRow * (dim / 2), (half *)q.cudaData,
                    (half *)k.cudaData, (half *)v.cudaData, rows, spatial, group, heads, dim, width, tokenMajor);
            };
            int width = flash ? 128 : dim;
            pack(flash, width);
#ifdef FASTLLM_ENABLE_FLASHINFER
            if (flash) {
                VisionCudaTensor(result, qkv, FLOAT16, {rows, group, width});
                for (int i = 0; i < frameCount; ++i) {
                    const size_t off = (size_t)i * spatial * group * width;
                    flashinfer::SinglePrefillParams<half, half, half> params(
                        (half *)q.cudaData + off, (half *)k.cudaData + off, (half *)v.cudaData + off,
                        nullptr, (half *)result.cudaData + off, nullptr, nullptr, group, group,
                        spatial, spatial, group * width, width, group * width, width, width,
                        -1, 0.0f, scale, 1.0f, 10000.0f);
                    auto status = DensePrefillHalf128(params, false, cudaStreamPerThread);
                    if (status == cudaErrorInvalidConfiguration || status == cudaErrorLaunchOutOfResources ||
                        status == cudaErrorNotSupported || status == cudaErrorInvalidDeviceFunction ||
                        status == cudaErrorNoKernelImageForDevice) {
                        cudaGetLastError();
                        result.FreeSpace();
                        flash = false;
                        width = dim;
                        pack(false, width);
                        break;
                    }
                    if (status != cudaSuccess)
                        throw std::runtime_error(std::string("Vision attention: ") + cudaGetErrorString(status));
                }
            }
#endif
            if (!flash) Attention(q, k, v, *GetEmptyData(), result, 1, scale, 2);
            const size_t n = (size_t)rows * group * dim;
            VisionStoreHeads<<<(int)std::min<size_t>(4096, (n + 255) / 256), 256>>>(
                (const half *)result.cudaData, (half *)output.cudaData + (firstRow * heads + head) * dim,
                n, spatial, group, heads, dim, width, flash);
        }
    }
    return true;
}

namespace {
    __global__ void VisionPackPixels(const float *rgb, half *patches, size_t elements,
                                     int frames, int gridH, int gridW, int patch, int time, int merge,
                                     float3 mean, float3 stddev) {
        const int area = patch * patch, patchWidth = 3 * time * area;
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += blockDim.x * gridDim.x) {
            int row = i / patchWidth, intra = i % patchWidth;
            int block = (row % (gridH * gridW)) / (merge * merge);
            int y = ((block / (gridW / merge)) * merge + row / merge % merge) * patch + intra / patch % patch;
            int x = ((block % (gridW / merge)) * merge + row % merge) * patch + intra % patch;
            int t = min(frames - 1, row / (gridH * gridW) * time + intra / area % time);
            int c = intra / (area * time);
            float value = rgb[(((size_t)t * gridH * patch + y) * gridW * patch + x) * 3 + c];
            float mu = c == 0 ? mean.x : (c == 1 ? mean.y : mean.z);
            float sd = c == 0 ? stddev.x : (c == 1 ? stddev.y : stddev.z);
            patches[i] = __float2half_rz(__fdiv_rn(__fdiv_rn(value, 255.0f) - mu, sd));
        }
    }
}

void FastllmCudaVisionPackPixels(fastllm::Data &rgb, fastllm::Data &pixels, int device,
                                 int frames, int gridH, int gridW, int patch, int time, int merge,
                                 const std::vector<float> &mean, const std::vector<float> &stddev) {
    using namespace fastllm;
    rgb.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    const int tokens = ((frames + time - 1) / time) * gridH * gridW;
    VisionCudaTensor(pixels, rgb, FLOAT16, {tokens, 3 * time * patch * patch});
    const size_t n = pixels.Count(0);
    VisionPackPixels<<<(int)std::min<size_t>(4096, (n + 255) / 256), 256>>>(
        (const float *)rgb.cudaData, (half *)pixels.cudaData, n, frames, gridH, gridW, patch, time, merge,
        make_float3(mean[0], mean[1], mean[2]), make_float3(stddev[0], stddev[1], stddev[2]));
}

namespace {
    __global__ void VisionProjectionResidual(const float *partial, const float *bias,
                                             half *residual, size_t n, int width, bool mlp) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
            const half sum = __float2half_rn(partial[i]);
            const float b = bias ? bias[i % width] : 0.0f;
            // Match the original separate projection, bias and residual rounding boundaries.
            half update = mlp ? __float2half_rz(__half2float(sum) + b)
                              : __float2half_rn(__half2float(sum) + __half2float(__float2half_rz(b)));
            residual[i] = __float2half_rn(__half2float(residual[i]) + __half2float(update));
        }
    }

    __global__ void VisionAddPosition(half *hidden, const float *weights, int hiddenSize,
                                      int side, int height, int width, int merge) {
        const int row = blockIdx.x, local = row % (height * width);
        const int tile = local / (merge * merge);
        const int y = tile / (width / merge) * merge + local / merge % merge;
        const int x = tile % (width / merge) * merge + local % merge;
        const float h = height > 1 ? __fdiv_rn((float)y * (side - 1), (float)(height - 1)) : 0.0f;
        const float w = width > 1 ? __fdiv_rn((float)x * (side - 1), (float)(width - 1)) : 0.0f;
        const int y0 = (int)h, x0 = (int)w, y1 = min(y0 + 1, side - 1), x1 = min(x0 + 1, side - 1);
        const float fy = h - y0, fx = w - x0, hh = __fmul_rn(fy, fx);
        const float hl = fy - hh, lh = fx - hh, ll = (1.0f - fy) - lh;
        for (int c = threadIdx.x; c < hiddenSize; c += blockDim.x) {
            const float *p = weights + c;
            float v = p[(y0 * side + x0) * hiddenSize] * ll + p[(y0 * side + x1) * hiddenSize] * lh +
                      p[(y1 * side + x0) * hiddenSize] * hl + p[(y1 * side + x1) * hiddenSize] * hh;
            size_t i = (size_t)row * hiddenSize + c;
            hidden[i] = __float2half_rn(__half2float(hidden[i]) + __half2float(__float2half_rz(v)));
        }
    }
}

void FastllmCudaVisionProjectionResidual(const fastllm::Data &partial, const fastllm::Data &bias,
                                         fastllm::Data &residual, bool mlp) {
    const int width = residual.dims.back();
    const size_t n = partial.Count(0);
    VisionProjectionResidual<<<(int)std::min<size_t>(4096, (n + 255) / 256), 256>>>(
        (const float *)partial.cudaData, bias.dims.empty() ? nullptr : (const float *)bias.cudaData,
        (half *)residual.cudaData, n, width, mlp);
}

bool FastllmCudaVisionAddPosition(fastllm::Data &hidden, fastllm::Data &weight,
                                  int side, int h, int w, int merge) {
    using namespace fastllm;
    if (hidden.dataDevice != DataDevice::CUDA || hidden.dataType != FLOAT16 || weight.dataType != FLOAT32 ||
        weight.dims != std::vector<int>{side * side, hidden.dims.back()} ||
        h % merge || w % merge) return false;
    weight.ToDevice(DataDevice::CUDA, hidden.dataDeviceIds);
    VisionAddPosition<<<hidden.dims[1], 256>>>((half *)hidden.cudaData, (const float *)weight.cudaData,
                                               hidden.dims.back(), side, h, w, merge);
    return true;
}
#endif
