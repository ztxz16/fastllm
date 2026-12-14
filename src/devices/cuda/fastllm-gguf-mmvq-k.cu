#include "fastllm-gguf-mmvq-kernels.cuh"

FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(GGML_TYPE_Q2_K)
FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(GGML_TYPE_Q3_K)
FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(GGML_TYPE_Q4_K)
FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(GGML_TYPE_Q5_K)
FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(GGML_TYPE_Q6_K)

FASTLLM_INSTANTIATE_MMVQ_STORES(GGML_TYPE_Q2_K)
FASTLLM_INSTANTIATE_MMVQ_STORES(GGML_TYPE_Q4_K)

// Each CTA handles one group and a bounded token tile. The dot-product
// implementation and reduction order are shared with ordinary MMVQ.
template <typename Output, int Warps>
__global__ void FastllmGgufGroupedMmvqKernel(const char *weights, const block_q8_1 *input,
        Output *output, int groups, int columns, int rows, int padded, int tokens, size_t weightStride) {
    const int group = blockIdx.y, first = blockIdx.z * MMVQ_MAX_BATCH_SIZE;
    const int count = min(MMVQ_MAX_BATCH_SIZE, tokens - first);
    const auto *w = weights + size_t(group) * weightStride;
    const auto *x = input + (size_t(group) * tokens + first) * (padded / QK8_1);
    auto *y = output + (size_t(first) * groups + group) * rows;
#define GROUP_TILE(N) case N: \
    if constexpr (N <= 4) { \
        mul_mat_vec_q<GGML_TYPE_Q5_K, N, Warps, Output>(w,x,y,columns,rows,padded,groups*rows,2*blockIdx.x); \
        if (2*blockIdx.x+1<rows) mul_mat_vec_q<GGML_TYPE_Q5_K,N,Warps,Output>(w,x,y,columns,rows,padded,groups*rows,2*blockIdx.x+1); \
    } else mul_mat_vec_q<GGML_TYPE_Q5_K,N,Warps,Output>(w,x,y,columns,rows,padded,groups*rows); \
    break
    switch (count) {
        GROUP_TILE(1); GROUP_TILE(2); GROUP_TILE(3); GROUP_TILE(4);
        GROUP_TILE(5); GROUP_TILE(6); GROUP_TILE(7); GROUP_TILE(8);
    }
#undef GROUP_TILE
}

// Independent WoA groups retain the ordinary Linear reduction tree for
// each batch size. Write token-major output directly with a strided row pitch.
void FastllmGgufQ5KGroupedGemv(const void *weights, const void *input,
        void *output, fastllm::DataType dtype, int groups, int columns, int rows,
        int padded, int tokens, cudaStream_t stream) {
    const uint64_t ws = size_t(rows) * ggml_row_size(GGML_TYPE_Q5_K, columns);
    if (tokens > MMVQ_MAX_BATCH_SIZE) {
        const dim3 grid((rows + 1) / 2, groups, (tokens + MMVQ_MAX_BATCH_SIZE - 1) / MMVQ_MAX_BATCH_SIZE);
#define BATCH_GROUP(T, W) FastllmGgufGroupedMmvqKernel<T,W><<<grid,dim3(WARP_SIZE,W),0,stream>>>( \
        (const char*)weights,(const block_q8_1*)input,(T*)output,groups,columns,rows,padded,tokens,ws)
#define BATCH_TYPE(T) if(tokens < fastllm::FastllmCudaGetLinearExactBatchThreshold()) { BATCH_GROUP(T,4); } else { BATCH_GROUP(T,1); }
        if(dtype==fastllm::FLOAT32) { BATCH_TYPE(float); }
        else if(dtype==fastllm::FLOAT16) { BATCH_TYPE(half); }
        else { BATCH_TYPE(__nv_bfloat16); }
#undef BATCH_TYPE
#undef BATCH_GROUP
        return;
    }
    const uint64_t xs = size_t(tokens) * padded / QK8_1 * sizeof(block_q8_1);
#define GROUPED(T, WARPS) mul_mat_vec_q_cuda_T<GGML_TYPE_Q5_K, WARPS, T>(weights, input, \
    static_cast<T *>(output), nullptr, columns, rows, padded, tokens, groups * rows, \
    groups, ws, xs, size_t(rows) * sizeof(T), 0, stream)
#define DISPATCH(T) if (tokens <= 4 || tokens < fastllm::FastllmCudaGetLinearExactBatchThreshold()) { GROUPED(T, 4); } else { GROUPED(T, 1); }
    if (dtype == fastllm::FLOAT32) { DISPATCH(float); }
    else if (dtype == fastllm::FLOAT16) { DISPATCH(half); }
    else { DISPATCH(__nv_bfloat16); }
#undef DISPATCH
#undef GROUPED
}

#if !defined(USE_ROCM)
// Use the same reduction as the corresponding single projection. The two
// matrices may have different heights and need not be adjacent in memory.
template<int T>
static __global__ void Q5KPair(const void *w0, const void *w1, const block_q8_1 *input,
                               half *y0, half *y1, int tokens, int n0, int n1) {
    constexpr int tile = T <= 4 ? 4 : 64;
    const bool second = blockIdx.x >= n0 / tile;
    const int block = blockIdx.x - (second ? n0 / tile : 0);
    const int n = second ? n1 : n0;
    const void *w = second ? w1 : w0;
    half *y = second ? y1 : y0;
    if constexpr (T <= 4)
        FastllmGgufMmvqWarpTile<GGML_TYPE_Q5_K, half, T>(w, input, y, 2048, n, 2048, n, block);
    else
        fastllm_gguf_sm75::KQuantTile<GGML_TYPE_Q5_K, half, 2>(w, input, y, 8, 64, n, tokens, block);
}

bool FastllmGgufQ5KPair(const void *w0, const void *w1, const void *input, void *y0, void *y1,
                         int tokens, int n0, int n1, cudaStream_t stream) {
    if (n0 % 64 || n1 % 64 || tokens < 2 || tokens > 8) return false;
    if (tokens > 4 && (tokens < fastllm::FastllmCudaGetLinearExactBatchThreshold() ||
                       !Qwen4HasKernelImage<Q5KPair<8>, 75>())) return false;
    auto launch = [&](auto t) {
        constexpr int rows = decltype(t)::value;
        Q5KPair<rows><<<(n0 + n1) / (rows <= 4 ? 4 : 64), 128, 0, stream>>>(
            w0, w1, static_cast<const block_q8_1 *>(input), static_cast<half *>(y0),
            static_cast<half *>(y1), tokens, n0, n1);
    };
    switch (tokens) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: launch(std::integral_constant<int, 8>{}); break;
    }
    return true;
}
#endif

// Shared-input projections reuse this translation unit's GGUF primitives.
FASTLLM_INSTANTIATE_SHARED_MMVQ(GGML_TYPE_Q5_K)
FASTLLM_INSTANTIATE_SHARED_MMVQ(GGML_TYPE_Q6_K)
