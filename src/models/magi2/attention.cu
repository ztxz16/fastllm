// FlashInfer adapter, based on FastH3. Keep the denominator in FP32.
// The sink has no V vector and its logit is in natural logarithm units.
#include "device.cuh"
#include "sage_attention.cuh"
#include <optional>
#include "attention/prefill.cuh"
#include "attention/default_prefill_params.cuh"
#include "attention/variants.cuh"
namespace fastllm::magi2 {
using Params = flashinfer::SinglePrefillParams<B, B, B>;
struct Dense : flashinfer::DefaultAttention<false, false, false, false> {
    using DefaultAttention::DefaultAttention;
    static constexpr bool use_fp32_softmax_sum = true;
    REGISTER_OUTPUT_TRANSFORM(params, output, batch_idx, qo_idx, qo_head_idx, m, d, scale,
                              { return output * ((m != -flashinfer::math::inf && d > 0.f) ? 1.f / d : 0.f); })
};
namespace {
constexpr int page = VideoBlocks::size;
struct Paged : flashinfer::BatchPrefillPagedParams<B, B, B, int> {
    using BatchPrefillPagedParams::BatchPrefillPagedParams;
    VideoSample sample;
    unsigned sampleEnd;
};
struct Weighted : Dense {
    using Dense::Dense;
    // A sampled page represents several lower-ranked pages. Add log(weight)
    // before softmax so the output and the sink's log-sum-exp agree.
    REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
        return logits + (kv_idx >= params.sample.begin && kv_idx < params.sampleEnd ? params.sample.bias : 0.f);
    })
};

// Each query page is a separate noncausal request. Keep the original Q/O
// strides, and point each query head at its own list of pages of the shared KV.
__global__ void pageTable(int *ptr, int count, int pages, int last) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > count)
        return;
    int span = count + 1;
    ptr[i] = i * page;
    ptr[span + i] = i * pages;
    ptr[2 * span + i] = last;
    ptr[3 * span + i] = i;
    ptr[4 * span + i] = 0;
}

__global__ __launch_bounds__(128) void attendPages(const FLASHINFER_GRID_CONSTANT Paged params, int first,
                                                   int pitch, const VideoSample *samples) {
    using namespace flashinfer;
    using T = KernelTraits<MaskMode::kNone, page, 2, 2, 8, 8, 4, 1, PosEncodingMode::kNone, B, B, B, float, int,
                           Weighted>;
    extern __shared__ __align__(16) uint8_t smem[];
    auto &storage = *reinterpret_cast<typename T::SharedStoragePaged *>(smem);
    static_assert(sizeof(storage) <= 49152);
    Paged p = params;
    p.sample = samples[blockIdx.z * gridDim.x + blockIdx.x];
    p.paged_kv.indices += blockIdx.z * pitch;
    BatchPrefillWithPagedKVCacheDevice<T>(p, storage, threadIdx, blockIdx.x, first + blockIdx.z, p.num_qo_heads);
}

void sparseVideo(B *q, B *k, B *v, B *o, float *lse, int n, int heads, int stride, VideoBlocks plan) {
    using namespace flashinfer;
    int count = plan.count, tile = plan.tile(), span = tile + 1;
    int pages = plan.keep + (n + page - 1) / page - count;
    VideoSelector selector(plan, pages);
    std::optional<SageGroup> sage;
    Buf<int> meta;
    if (plan.sage) {
        sage.emplace(n);
    } else {
        meta = Buf<int>(5 * span);
        pageTable<<<grid(span), 256>>>(meta.p, tile, pages, (n - 1) % page + 1);
    }
    for (int h = 0; h < heads; h += 8) {
        int kv = (h / 8) * 128;
        if (sage)
            sage->prepare(k + kv, v + kv, stride);
        selector.pool(q + h * 128, k + kv, stride);
        for (int first = 0; first < count; first += tile) {
            int rows = selector.select(first);
            size_t base = size_t(first) * page;
            B *query = q + base * stride, *output = o + base * heads * 128;
            float *logs = lse + base * heads;
            if (sage) {
                sage->run(query, stride, output, logs, heads, h, rows, selector);
                continue;
            }
            const int64_t strides[] = {page * stride, stride, 0};
            paged_kv_t<B, int> cache(heads, page, 128, rows, QKVLayout::kNHD, k + kv, v + kv, strides,
                                     selector.indices.p, meta.p + span, meta.p + 2 * span);
            Paged p(query, cache, nullptr, meta.p, nullptr, nullptr, output, logs, nullptr, heads, stride, 128,
                    -1, 0, 1.f / sqrtf(128.f), 1, 10000);
            p.sampleEnd = plan.keep * page;
            p.o_indptr = meta.p;
            p.request_indices = meta.p + 3 * span;
            p.qo_tile_indices = p.kv_tile_indices = meta.p + 4 * span;
            p.kv_chunk_size_ptr = meta.p + span + 1;
            attendPages<<<dim3(rows, 1, 8), dim3(32, 4), 49152>>>(p, h, rows * pages, selector.samples.p);
            GPU(cudaGetLastError());
        }
    }
}
} // namespace

bool supportsSageAttention() {
    // A newer GPU may be running PTX compiled for an older architecture.
    cudaFuncAttributes attr{};
    GPU(cudaFuncGetAttributes(&attr, sagePages));
    return attr.ptxVersion >= 89 && attr.binaryVersion >= 89;
}

void attention(B *q, B *k, B *v, B *o, float *lse, int n, int heads, int kvHeads, int stride, VideoBlocks plan) {
    using namespace flashinfer;
    const int prefix = plan.active() ? plan.count * page : 0;
    if (prefix) {
        sparseVideo(q, k, v, o, lse, n, heads, stride, plan);
        q += size_t(prefix) * stride;
        o += size_t(prefix) * heads * 128;
        lse += prefix * heads;
    }
    Params p(q, k, v, nullptr, o, lse, nullptr, heads, kvHeads, n - prefix, n, stride, 128, stride, 128, 128, -1,
             0, 1.f / sqrtf(128.f), 1, 10000);
    auto err = SinglePrefillWithKVCacheDispatched<128, 128, PosEncodingMode::kNone, false, MaskMode::kNone, Dense,
                                                  Params, false>(p, nullptr, 0);
    cudaCheck(err, "FlashInfer prefill");
}
} // namespace fastllm::magi2
