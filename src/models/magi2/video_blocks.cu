#include "device.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>

namespace fastllm::magi2 {
namespace {
constexpr int page = VideoBlocks::size;

// Eight query heads share one K head. Pool post-RoPE vectors in FP32, then
// use a single GEMM to estimate the mean logit of each query/key page pair.
__global__ void poolHeads(const B *q, const B *k, int stride, B *means) {
    int h = blockIdx.y, d = threadIdx.x;
    auto src = (h == 8 ? k : q + h * 128) + size_t(blockIdx.x) * page * stride;
    float sum = 0;
#pragma unroll 8
    for (int r = 0; r < page; ++r)
        sum += float(src[r * stride + d]);
    means[(h * gridDim.x + blockIdx.x) * 128 + d] = B(sum / page);
}

__device__ bool mandatory(int q, int k, VideoBlocks plan) {
    // Cover the 3x3 patch neighborhood at t-1, t, t+1 for every query
    // in the page, including pages that straddle rows or frames.
    int delta = (k - q) * page;
    int reach = page + plan.width;
    return k < plan.clean || abs(delta) <= reach || abs(abs(delta) - plan.frame) <= reach;
}

// The highest ranked prefix is exact. Sample the remaining ranks at the
// midpoint of disjoint intervals, then append every non-video/tail page.
__device__ void writeSelection(VideoBlocks plan, int top, const int *ranked, int *indices, int pages,
                               VideoSample *meta) {
    int row = blockIdx.x, samples = plan.keep - top;
    int *dst = indices + row * pages;
    if (!threadIdx.x)
        meta[row] = {unsigned(top * page),
                     samples ? logf(float(plan.count - top) / samples) * sqrtf(128.f) : 0.f};
    for (int i = threadIdx.x; i < top; i += blockDim.x)
        dst[i] = ranked[i];
    for (int i = threadIdx.x; i < samples; i += blockDim.x)
        dst[top + i] = ranked[top + (2 * i + 1) * (plan.count - top) / (2 * samples)];
    for (int i = threadIdx.x; i < pages - plan.keep; i += blockDim.x)
        dst[plan.keep + i] = plan.count + i;
}

template <int threads, int items>
__global__ void selectPages(const float *scores, VideoBlocks plan, int *indices, int pages, VideoSample *meta) {
    using Sort = cub::BlockRadixSort<float, threads, items, int>;
    using Scan = cub::BlockScan<float, threads>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int ranked[threads * items];
    __shared__ int split;
    int row = blockIdx.x;
    int q = row % plan.count;
    int ids[items];
    float keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int k = threadIdx.x * items + i;
        ids[i] = k;
        float score = k < plan.count ? scores[row * plan.count + k] : -INFINITY;
        keys[i] = k < plan.count && mandatory(q, k, plan) ? INFINITY : score;
    }
    Sort(tmp).SortDescending(keys, ids);
    if (!threadIdx.x)
        split = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int rank = threadIdx.x * items + i;
        ranked[rank] = ids[i];
        if (keys[i] == INFINITY)
            atomicMax(&split, rank + 1);
    }
    __syncthreads();
    // Approximate the variance of sampling the remaining ranks uniformly.
    // With t exact pages and K slots, minimize sum(w[t:]^2)/(K-t).
    // The optimal prefix ends once the next squared softmax weight falls
    // below that ratio. Exclude mandatory pages from the estimate.
    int forced = split;
    const float *score = scores + row * plan.count;
    float peak = score[ranked[forced]];
    float weights[items], suffix[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int r = plan.count - 1 - int(threadIdx.x) * items - i;
        weights[i] = r < forced ? 0.f : expf((score[ranked[r]] - peak) * (2.f / sqrtf(128.f)));
    }
    Scan(scan).InclusiveSum(weights, suffix);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int r = plan.count - 1 - int(threadIdx.x) * items - i;
        if (r >= forced && r + 1 < plan.keep && weights[i] * (plan.keep - r) > suffix[i])
            atomicMax(&split, r + 1);
    }
    __syncthreads();
    writeSelection(plan, split, ranked, indices, pages, meta);
}

// The sort uses separate input and output buffers. Its page IDs and segment
// boundaries are identical for all KV heads, including the shorter last tile.
__global__ void initSortRows(int count, int *ids, int *offsets) {
    int row = blockIdx.x, offset = row * count;
    if (!threadIdx.x) {
        offsets[row] = offset;
        if (row == gridDim.x - 1)
            offsets[row + 1] = offset + count;
    }
    for (int k = threadIdx.x; k < count; k += blockDim.x)
        ids[offset + k] = k;
}

__global__ void protectPages(VideoBlocks plan, int first, int rows, float *scores) {
    int q = first + blockIdx.x % rows;
    for (int k = threadIdx.x; k < plan.count; k += blockDim.x)
        if (mandatory(q, k, plan))
            scores[blockIdx.x * plan.count + k] = INFINITY;
}

// Long rows do not fit a CTA radix sort. After a stable segmented sort,
// scan from the low end in stripes with a running sum across stripes.
__global__ void selectLongRows(VideoBlocks plan, const float *sorted, const int *ranked, int *indices, int pages,
                               VideoSample *meta) {
    using Scan = cub::BlockScan<float, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int split;
    sorted += blockIdx.x * plan.count;
    if (!threadIdx.x) {
        int forced = 0;
        while (forced < plan.keep && sorted[forced] == INFINITY)
            ++forced;
        split = forced;
    }
    __syncthreads();
    int forced = split;
    __syncthreads();
    if (forced < plan.keep) {
        float peak = sorted[forced], carry = 0;
        for (int last = plan.count - 1; last >= forced; last -= 256) {
            int r = last - int(threadIdx.x);
            float w = r < forced ? 0.f : expf((sorted[r] - peak) * (2.f / sqrtf(128.f)));
            float sum, total;
            Scan(tmp).InclusiveSum(w, sum, total);
            if (r >= forced && r + 1 < plan.keep && w * (plan.keep - r) > carry + sum)
                atomicMax(&split, r + 1);
            carry += total;
            __syncthreads();
        }
    }
    writeSelection(plan, split, ranked + blockIdx.x * plan.count, indices, pages, meta);
}

} // namespace

VideoSelector::VideoSelector(VideoBlocks plan, int pages)
    : plan(plan), pages(pages), means(9 * plan.count * 128), indices(8 * plan.tile() * pages),
      samples(8 * plan.tile()), scores(8 * plan.tile() * plan.count) {
    if (plan.count > VideoBlocks::localSort) {
        int segments = 8 * plan.tile();
        offsets = Buf<int>(segments + 1);
        ids = Buf<int>(scores.n);
        ranked = Buf<int>(scores.n);
        sorted = Buf<float>(scores.n);
        size_t bytes = 0;
        sortRows(segments, nullptr, bytes);
        scratch = Buf<U>(bytes);
        initSortRows<<<segments, 256>>>(plan.count, ids.p, offsets.p);
        GPU(cudaGetLastError());
    }
}

void VideoSelector::sortRows(int segments, void *storage, size_t &bytes) {
    GPU(cub::DeviceSegmentedRadixSort::SortPairsDescending(storage, bytes, scores.p, sorted.p, ids.p, ranked.p,
                                                           segments * plan.count, segments, offsets.p,
                                                           offsets.p + 1));
}

void VideoSelector::pool(const B *q, const B *k, int stride) {
    poolHeads<<<dim3(plan.count, 9), 128>>>(q, k, stride, means.p);
    GPU(cudaGetLastError());
}

int VideoSelector::select(int first) {
    int n = plan.count, rows = std::min(plan.tile(), n - first), segments = rows * 8;
    const float alpha = 1, beta = 0;
    const B *keys = means.p + n * 8 * 128;
    // Small plans fit in one tile. Preserve their GEMM and block sort order.
    if (n <= VideoBlocks::localSort) {
        blas(cublasGemmEx(handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, n * 8, 128, &alpha, keys, CUDA_R_16BF, 128,
                          means.p, CUDA_R_16BF, 128, &beta, scores.p, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT));
        if (n <= 256)
            selectPages<64, 4><<<segments, 64>>>(scores.p, plan, indices.p, pages, samples.p);
        else
            selectPages<256, 8><<<segments, 256>>>(scores.p, plan, indices.p, pages, samples.p);
    } else {
        blas(cublasGemmStridedBatchedEx(handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, rows, 128, &alpha, keys,
                                        CUDA_R_16BF, 128, 0, means.p + first * 128, CUDA_R_16BF, 128, n * 128,
                                        &beta, scores.p, CUDA_R_32F, n, n * rows, 8, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT));
        protectPages<<<segments, 256>>>(plan, first, rows, scores.p);
        size_t bytes = scratch.n;
        sortRows(segments, scratch.p, bytes);
        selectLongRows<<<segments, 256>>>(plan, sorted.p, ranked.p, indices.p, pages, samples.p);
    }
    GPU(cudaGetLastError());
    return rows;
}
} // namespace fastllm::magi2
