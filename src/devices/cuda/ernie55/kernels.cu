#include "kernels.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-ordered-reduce.cuh"
#include "utils/utils.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "dispatch.h"
#include <cub/block/block_scan.cuh>
#include "dsa-attention.cuh"
#include "../models/naive-n05-verify-softmax.cuh"

namespace fastllm::ernie55 {
namespace {
using bf16 = __nv_bfloat16;
void Allocate(Data &x, const Data &like, DataType type, const std::vector<int> &shape) {
    x.dataType = type;
    x.UpdateUnitSize();
    x.Resize(shape);
    x.ToDevice(CUDA, like.dataDeviceIds, false);
    x.Allocate(false);
}
// Each block owns one FP32 dot product. The two matrices retain checkpoint
// precision; the BF16 activation is converted in registers on load.
template <typename Weight>
__global__ void PairGemv(const bf16 *x, const Weight *left, const Weight *right, float *a, float *b, int width) {
    const Weight *weight = (blockIdx.y ? right : left) + size_t(blockIdx.x) * width;
    const int tid = threadIdx.x;
    float sum = 0.f;
    for (int d = tid; d < width; d += 256)
        sum = fmaf(float(x[d]), float(weight[d]), sum);
    // Keep the original FP32 GEMV's adjacent-pair reduction order.
    for (int stride = 1; stride < 32; stride *= 2)
        sum += __shfl_down_sync(0xffffffff, sum, stride);
    __shared__ float warps[8];
    if ((tid & 31) == 0)
        warps[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < 8 ? warps[tid] : 0.f;
        for (int stride = 1; stride < 8; stride *= 2)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        if (!tid)
            (blockIdx.y ? b : a)[blockIdx.x] = sum;
    }
}
template <bool finish>
__global__ void Vha(bf16 *o, const float *matrix, float *latent, int count, int heads, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int d = i % width, target = (i / width) % (finish ? heads : 16),
              row = i / (width * (finish ? heads : 16));
    float sum = finish ? float(o[i]) : 0.f;
    for (int h = 0; h < (finish ? 16 : heads); ++h)
        sum += matrix[finish ? target * 16 + h : h * 16 + target] *
               (finish ? latent[(row * 16 + h) * width + d] : float(o[(row * heads + h) * width + d]));
    if (finish)
        o[i] = bf16(sum);
    else
        latent[i] = sum;
}
__global__ void Router(const float *a, const float *b, const float *bias, const float *scale, int *ids,
                       float *out) {
    __shared__ float original[512];
    __shared__ int chosen[10];
    const int lane = threadIdx.x, row = blockIdx.x;
    for (int j = lane; j < 512; j += 256) {
        const int i = row * 512 + j;
        original[j] = 1.f / (1.f + expf(-a[i])) + 1.f / (1.f + expf(-b[i]));
    }
    __syncthreads();
    if (lane >= 32)
        return;
    float keys[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        keys[i] = original[lane * 16 + i] + bias[lane * 16 + i];
    for (int k = 0; k < 10; ++k) {
        const int winner = fastllm::cuda::WarpArgMax(keys, lane * 16, 512).index;
        if (lane == k)
            chosen[k] = winner;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (lane * 16 + i == winner)
                keys[i] = -INFINITY;
    }
    __syncwarp();
    if (lane < 10) {
        float sum = 0;
        for (int k = 0; k < 10; ++k)
            sum += original[chosen[k]];
        const int expert = chosen[lane];
        ids[row * 10 + lane] = expert;
        out[row * 10 + lane] = original[expert] / sum * scale[expert];
    }
}
__device__ float MultiMaxValue(float v, const float *r, const float *w) {
    const float c = fmaxf(r[2] - v, 0.f), d = fmaxf(v - r[3], 0.f);
    return v + w[0] * fmaxf(r[0] - v, 0.f) + w[1] * fmaxf(v - r[1], 0.f) + w[2] * c * c + w[3] * d * d;
}
__global__ void Logits(float *x, int n, const float *r, const float *w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = MultiMaxValue(x[i], r, w);
}
__global__ void UnpackProjection(const uint4 *packed, int left, int right, uint4 *a, uint4 *b) {
    const size_t row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col < left) a[row * left + col] = packed[row * (left + right) + col];
    else if (col < left + right) b[row * right + col - left] = packed[row * (left + right) + col];
}
template<typename T>
__global__ void GatheredLogits(const T *packed, const float *ranges, const float *scale,
                               int width, float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int rank = blockIdx.y, row = blockIdx.z;
    if (i < width) out[(row * gridDim.y + rank) * size_t(width) + i] =
        MultiMaxValue(float(packed[(rank * gridDim.z + row) * size_t(width) + i]), ranges, scale);
}
__global__ void Rope(bf16 *x, int heads, int width, int start, bool neox, const int *position, int stride) {
    const int t = blockIdx.x / heads, h = blockIdx.x % heads, lane = threadIdx.x;
    auto p = x + (t * heads + h) * width + (neox ? 0 : width - 64);
    int a = neox ? lane : 2 * lane, b = neox ? lane + 32 : a + 1;
    float si, co;
    sincosf((stride ? position[t * stride] : (position ? *position : start) + t) * powf(8000000.f, -float(lane) / 32.f), &si, &co);
    float v = p[a], w = p[b];
    p[a] = bf16(v * co - w * si);
    p[b] = bf16(v * si + w * co);
}
__global__ void AppendWindow(const int *top, int *out, int k, int window, int start) {
    int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k + window)
        out[row * (k + window) + i] = i < k ? top[row * k + i] : start + row - window + 1 + i - k;
}
__global__ void CommitDsa(const GraphStep *step, int layer, const bf16 *nope, const bf16 *pe, const bf16 *values,
                          const bf16 *index, int heads) {
    const int row = blockIdx.y;
    step += row;
    nope += size_t(row) * heads * 192;
    pe += row * 64;
    values += size_t(row) * heads * 256;
    index += row * 128;
    const auto &p = step->layers[layer].ptr;
    const int pos = step->position, h = blockIdx.x, d = threadIdx.x;
    const size_t dst = (size_t(pos) * heads + h) * 256 + d;
    ((bf16 *)p[0])[dst] = d < 192 ? nope[h * 192 + d] : pe[d - 192];
    ((bf16 *)p[1])[dst] = values[h * 256 + d];
    if (h == 0 && d < 128)
        ((bf16 *)p[2])[pos * 128 + d] = index[d];
}
} // namespace
// A shared expert and the router read the same activation. Split only a
// single-node CUDA Graph frontier; eager execution retains stream ordering.
void *CaptureTail() {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    if (FastllmCudaGraphIsCapturingFast()) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t *nodes = nullptr;
        size_t count = 0;
        if (FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, nullptr, &nodes, &count)
                == cudaSuccess && status == cudaStreamCaptureStatusActive && count == 1)
            return nodes[0];
    }
#endif
    return nullptr;
}
void SetCaptureTail(void *node, bool join) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    auto dep = static_cast<cudaGraphNode_t>(node);
    AssertInFastLLM(FastllmCudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &dep, 1,
        join ? cudaStreamAddCaptureDependencies : cudaStreamSetCaptureDependencies) == cudaSuccess,
        "ERNIE shared expert graph dependency failed");
#endif
}
void ProjectPair(const Data &x, Data &left, Data &right, Data &a, Data &b) {
    const int tokens = x.dims[0], width = x.dims[1], rows = left.dims[0];
    const bool packed = left.dataType == BFLOAT16 && right.dataType == BFLOAT16 && right.isFake;
    AssertInFastLLM(x.dataType == BFLOAT16 && left.dims == right.dims && left.dims[1] == width &&
                    (packed || (left.dataType == FLOAT32 && right.dataType == FLOAT32)), "ERNIE paired projection shape");
    if (packed) {
        // Both results live as long as the owning first output. A zero input
        // stride broadcasts the same activation to the two projection planes.
        const size_t plane = size_t(tokens) * rows;
        Allocate(a, x, FLOAT32, {2 * tokens, rows});
        a.Resize({tokens, rows});
        if (!b.isFake && (b.cpuData || b.cudaData)) b.FreeSpace();
        b.FakeFrom(a, plane * sizeof(float));
        b.Resize(a.dims);
        if (tokens == 1) {
            PairGemv<<<dim3(rows, 2), 256, 0, cudaStreamPerThread>>>((const bf16 *)x.cudaData,
                (const bf16 *)left.cudaData, (const bf16 *)right.cudaData, (float *)a.cudaData,
                (float *)b.cudaData, width);
        } else {
            const float one = 1.f, zero = 0.f;
            const auto status = cublasGemmStridedBatchedEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                rows, tokens, width, &one, left.cudaData, CUDA_R_16BF, width, size_t(rows) * width,
                x.cudaData, CUDA_R_16BF, width, 0, &zero, a.cudaData, CUDA_R_32F, rows, plane,
                2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "ERNIE paired BF16 projection failed");
        }
        return;
    }
    if (tokens == 1) {
        Allocate(a, x, FLOAT32, {1, rows});
        Allocate(b, x, FLOAT32, {1, rows});
        PairGemv<<<dim3(rows, 2), 256, 0, cudaStreamPerThread>>>((const bf16 *)x.cudaData,
            (const float *)left.cudaData, (const float *)right.cudaData, (float *)a.cudaData,
            (float *)b.cudaData, width);
        return;
    }
    Data fp32;
    ToDataType(x, fp32, FLOAT32);
    Linear(fp32, left, Data(), a);
    Linear(fp32, right, Data(), b);
}
// Short dense DSA has one query per head. Keep its 2048 scores on chip and
// traverse the expanded BF16 value page in token order, as in the Naive path.
__global__ void DenseDsaDecode(const GraphStep *steps, int layer, const bf16 *query,
                               const float *sink, bf16 *output, int heads) {
    constexpr int width = 256;
    const int head = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, lane = tid % 32;
    const auto &step = steps[row];
    const int count = step.length, stride = heads * width;
    const auto &cache = step.layers[layer];
    const bf16 *keys = static_cast<const bf16 *>(cache.ptr[0]) + head * width;
    const bf16 *values = static_cast<const bf16 *>(cache.ptr[1]) + head * width;
    query += (size_t(row) * heads + head) * width;
    __shared__ float scores[2048], scratch[256], maximum, denominator;
    float q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = float(query[lane + 32 * i]);
    for (int k = tid / 32; k < count; k += 8) {
        const bf16 *key = keys + size_t(k) * stride;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q[i], float(key[lane + 32 * i]), dot);
        dot = naive_dsa_decode::WarpSum(dot);
        if (!lane) scores[k] = naive_dsa_decode::Round(naive_dsa_decode::Round(dot) * (1.f / 16.f));
    }
    __syncthreads();
    naive_dsa_decode::Normalize(scores, scores, sink, head, count, scratch, maximum, denominator, tid);
    __syncthreads();
    float sum = 0.f;
    for (int k = 0; k < count; ++k)
        sum = fmaf(scores[k], float(values[size_t(k) * stride + tid]), sum);
    output[(size_t(row) * heads + head) * width + tid] = bf16(sum);
}
void GraphDenseDsaDecode(const GraphStep *steps, int layer, const Data &query, const Data &sink, Data &output) {
    const int rows = query.dims[0], heads = query.dims[1];
    DenseDsaDecode<<<dim3(heads, rows), 256, 0, cudaStreamPerThread>>>(steps, layer,
        static_cast<const bf16 *>(query.cudaData), static_cast<const float *>(sink.cudaData),
        static_cast<bf16 *>(output.cudaData), heads);
}
void GraphDsaCache(const GraphStep *step, int layer, const Data &nope, const Data &pe, const Data &values,
                   const Data &index, int heads) {
    CommitDsa<<<dim3(heads, index.dims[0]), 256, 0, cudaStreamPerThread>>>(step, layer, (bf16 *)nope.cudaData, (bf16 *)pe.cudaData,
                                                      (bf16 *)values.cudaData, (bf16 *)index.cudaData, heads);
}
void VhaProject(const Data &o, const Data &u, Data &z) {
    const int d = o.dims.back(), h = u.dims[0], n = o.Count(0) / (h * d);
    Allocate(z, o, FLOAT32, {n, 16, d});
    int count = z.Count(0);
    Vha<false><<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>((bf16 *)o.cudaData, (float *)u.cudaData,
                                                                     (float *)z.cudaData, count, h, d);
}
void VhaFinish(Data &o, const Data &v, const Data &z) {
    int count = o.Count(0);
    Vha<true><<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (bf16 *)o.cudaData, (float *)v.cudaData, (float *)z.cudaData, count, v.dims[0], o.dims.back());
}
void Route(const Data &a, const Data &b, const Data &bias, const Data &scale, Data &ids, Data &out) {
    Allocate(ids, a, INT32, {a.dims[0], 10});
    Allocate(out, a, FLOAT32, ids.dims);
    Router<<<a.dims[0], 256, 0, cudaStreamPerThread>>>((float *)a.cudaData, (float *)b.cudaData,
                                                       (float *)bias.cudaData, (float *)scale.cudaData,
                                                       (int *)ids.cudaData, (float *)out.cudaData);
}
void ProjectSplit(Data &input, Data &weight, int width, Data &left, Data &right) {
    const int rows = input.dims[0], other = weight.dims[0] - width;
    // Long prompts would otherwise copy the entire Q/gate activation after GEMM.
    // Respect explicit linear backend overrides through the ordinary dispatch.
    if (rows >= 512 && CudaCutlassFp8Allowed(rows)) {
        Allocate(left, input, BFLOAT16, {rows, width});
        Allocate(right, input, BFLOAT16, {rows, other});
        if (FastllmCudaCutlassBf16Fp8Split(input, weight, left, right)) return;
    }
    Data packed;
    Linear(input, weight, Data(), packed);
    AssertInFastLLM(packed.dataType == BFLOAT16 && width % 8 == 0 && other % 8 == 0,
                    "ERNIE HCA packed projection alignment");
    Allocate(left, packed, BFLOAT16, {rows, width});
    Allocate(right, packed, BFLOAT16, {rows, other});
    UnpackProjection<<<dim3(rows, ((width + other) / 8 + 127) / 128), 128, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(packed.cudaData), width / 8, other / 8,
        static_cast<uint4 *>(left.cudaData), static_cast<uint4 *>(right.cudaData));
}
void UnpackLogits(const Data &packed, const Data &ranges, const Data &scale, Data &out) {
    const int ranks = packed.dims[0], rows = packed.dims[1], width = packed.dims[2];
    Allocate(out, packed, FLOAT32, {rows, ranks * width});
    const dim3 grid((width + 255) / 256, ranks, rows);
    auto launch = [&](const auto *input) {
        GatheredLogits<<<grid, 256, 0, cudaStreamPerThread>>>(input, static_cast<const float *>(ranges.cudaData),
            static_cast<const float *>(scale.cudaData), width, static_cast<float *>(out.cudaData));
    };
    if (packed.dataType == BFLOAT16) launch(static_cast<const bf16 *>(packed.cudaData));
    else if (packed.dataType == FLOAT16) launch(static_cast<const half *>(packed.cudaData));
    else if (packed.dataType == FLOAT32) launch(static_cast<const float *>(packed.cudaData));
    else ErrorInFastLLM("ERNIE logits dtype");
}
void MultiMax(Data &x, const Data &ranges, const Data &w) {
    int n = x.Count(0);
    Logits<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>((float *)x.cudaData, n, (float *)ranges.cudaData,
                                                             (float *)w.cudaData);
}
void IndexRope(Data &x, int start, bool neox, const int *position, int stride) {
    Rope<<<x.dims[0] * x.dims[1], 32, 0, cudaStreamPerThread>>>((bf16 *)x.cudaData, x.dims[1], x.dims[2], start,
                                                                neox, position, stride);
}
void MergeWindow(const Data &top, int start, int window, Data &out) {
    int rows = top.dims[1], k = top.dims[2];
    Allocate(out, top, INT32, {rows, k + window});
    AppendWindow<<<dim3((k + window + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        (const int *)top.cudaData, (int *)out.cudaData, k, window, start);
}
#include "index.cuh"
#include "mla.cuh"
} // namespace fastllm::ernie55
