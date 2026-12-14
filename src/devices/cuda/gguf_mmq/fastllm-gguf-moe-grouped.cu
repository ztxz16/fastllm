#include "devices/cuda/fastllm-moe.h"
#include "devices/cuda/fastllm-cuda-activation.cuh"
#include "fastllm-cuda-gguf-projections.h"
#include "fastllm-cuda-v41-gguf.h"
#include "fastllm-gguf-mmq-common.cuh"
#include "fastllm-gguf-moe-stream.cuh"
#include "fastllm-gguf-moe-glm5.h"
#include "fastllm-gguf-w8a8.h"
#include "../moe/fastllm-moe-v41-q8.cuh"

#include "../moe/fastllm-moe-gguf-soa-layout.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mutex>
#include <type_traits>

namespace fastllm_gguf_mmq {

#include "mmq.cuh"
#include "fastllm-gguf-mmq-iq1.cuh"
#include "../moe/fastllm-moe-gguf-q8.cuh"
#include "fastllm-gguf-mmq-io.cuh"
#include "fastllm-gguf-moe-grouped.cuh"

namespace grouped_moe {
static void ResidentMatrix(int type, const uint8_t *const *weights, int part, Workspace &w,
        int experts, int columns, int width, cudaStream_t stream) {
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ1_S)
        NativeV41Matrix(type, weights, part, w, experts, columns, width, stream);
    else Matrix(type, weights, part, w, experts, columns, width, stream);
}
} // namespace grouped_moe

#ifdef FASTLLM_HAS_GGUF_W8A8_SM120
void LaunchColdMmqStreamKCompactHalf(
        int type, const uint8_t *const *weights, int part,
        const void *qMmqIn, half *products,
        const int *counts, const int *coldOffsets,
        const int *tileExperts, const int *cursors, const int *tileMeta,
        int experts, int routes, int coldCapTiles, int columns, int width,
        int coldCapacity, int hotThresh, cudaStream_t stream) {
    using namespace grouped_moe;
    Workspace w(nullptr, 1, columns, width, experts, 1);
    w.capacity = coldCapacity;
    w.activeRows = coldCapacity;
    w.counts = const_cast<int *>(counts);
    w.offsets = const_cast<int *>(coldOffsets);
    w.tileExperts = const_cast<int *>(tileExperts);
    w.cursors = const_cast<int *>(cursors);
    w.tileMeta = const_cast<int *>(tileMeta);
    w.quantized = const_cast<block_q8_1_mmq *>(static_cast<const block_q8_1_mmq *>(qMmqIn));
    auto dispatch = [&](auto typeTag) {
        constexpr ggml_type T = decltype(typeTag)::value;
        if (hotThresh > 64) {
            const int max128 = std::min(coldCapTiles, routes / 128 + experts);
            LaunchMatrixStreamKCompact<T, 128, half, 0>(weights, part, w, products, max128, columns, width, stream);
        }
        if (hotThresh > 32) {
            LaunchMatrixStreamKCompact<T, 64, half, 1>(weights, part, w, products, experts, columns, width, stream);
        }
        LaunchMatrixStreamKCompact<T, 32, half, 2>(weights, part, w, products, experts, columns, width, stream);
    };
    if (type == GGML_TYPE_Q4_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else if (type == GGML_TYPE_Q5_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    else if (type == GGML_TYPE_Q6_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    else if (type == GGML_TYPE_IQ1_M) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
    else if (type == GGML_TYPE_IQ2_XXS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
    else if (type == GGML_TYPE_IQ2_XS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
    else if (type == GGML_TYPE_IQ2_S) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
    else if (type == GGML_TYPE_IQ3_S) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
    else if (type == GGML_TYPE_IQ3_XXS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
    else if (type == GGML_TYPE_IQ4_XS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
}
#endif
} // namespace fastllm_gguf_mmq

size_t fastllm_gguf_mmq::Glm5GroupedWorkspaceBytes(int gateType, int downType,
        int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    // Keep IQ4_XS on the existing GEMV fallback until its grouped prefill
    // path has independent numerical coverage.
    const auto kType = [](int type) {
        return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K;
    };
    if ((gateType != GGML_TYPE_IQ2_XXS && gateType != GGML_TYPE_IQ2_S && !kType(gateType)) ||
        (downType != GGML_TYPE_IQ3_XXS && !kType(downType)) || rows <= 0 || rows > 4096 ||
        hidden <= 0 || hidden > 24576 || hidden%256 ||
        inter <= 0 || inter > 24576 || inter%256 ||
        experts <= 0 || experts > 1024 || topk <= 0 || topk > 16 ||
        rows*topk + experts*(grouped_moe::kTile-1) + grouped_moe::kTile-1 > 65535 ||
        !int8_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return 0;
    return grouped_moe::Workspace(nullptr, rows, hidden, inter, experts, topk).bytes;
}

bool fastllm_gguf_mmq::RunGlm5Grouped(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &output, const void *weightPointers, const int32_t *indices,
        const float *scores, void *workspace, int gateType, int downType,
        int hidden, int inter, int experts, int topk, float swigluLimit) {
    if (input.dataType != fastllm::BFLOAT16 || input.dataDevice != fastllm::CUDA ||
        input.dims.size() != 2 || input.dims[1] != hidden || !input.cudaData ||
        !gate.cudaData || !output.cudaData || !weightPointers || !indices || !scores || !workspace ||
        !Glm5GroupedWorkspaceBytes(gateType, downType, input.dims[0], hidden, inter, experts, topk)) return false;
    const int rows = input.dims[0];
    grouped_moe::Workspace w(workspace, rows, hidden, inter, experts, topk);
    const auto *weights = static_cast<const uint8_t *const *>(weightPointers);
    grouped_moe::PrepareRoutes(weights, indices, w, rows*topk, experts, cudaStreamPerThread);
    grouped_moe::RunGlm5(static_cast<const __nv_bfloat16 *>(input.cudaData),
        static_cast<__nv_bfloat16 *>(gate.cudaData), static_cast<__nv_bfloat16 *>(output.cudaData),
        weights, indices, scores, w, gateType, downType, rows, hidden, inter, experts, topk, swigluLimit);
    return cudaGetLastError() == cudaSuccess;
}

size_t FastllmCudaMoeGGUFGroupedWorkspaceBytes(int gateType, int downType,
        int rows, int hidden, int inter, int experts, int topk, bool deepSeekV41) {
    using namespace fastllm_gguf_mmq;
    const bool typesSupported = deepSeekV41
        ? gateType == GGML_TYPE_Q2_K && downType == GGML_TYPE_Q4_K &&
          hidden%256 == 0 && inter%256 == 0
        : (grouped_moe::MatrixType(gateType, hidden) ||
          (gateType == GGML_TYPE_IQ1_M && hidden%256 == 0)) &&
          grouped_moe::MatrixType(downType, inter);
    const int64_t routes = int64_t(rows) * topk;
    const int64_t capacity = ((routes + int64_t(experts)*(grouped_moe::kTile-1) + grouped_moe::kTile-1) / grouped_moe::kTile) * grouped_moe::kTile;
    if (rows <= 32 || rows > 65535 || experts <= 0 || experts > 1024 || topk <= 0 || topk > 32 ||
        capacity / grouped_moe::kTile > 65535 || (deepSeekV41 && (rows > 4096 || capacity > 65535)) ||
        hidden <= 0 || hidden > 24576 || inter <= 0 || inter > 24576 ||
        !typesSupported) return 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!int8_mma_available(cc)) {
        if (!GgufW8A8Enabled() || deepSeekV41 || cc < MIN_CC_DP4A || cc >= CC_TURING ||
            !grouped_moe::StreamKType(gateType) || !grouped_moe::StreamKType(downType)) return 0;
        const auto &dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
        for (int type : {gateType, downType})
            if (mmq_get_shmem(static_cast<ggml_type>(type), grouped_moe::kTile, get_mmq_y_host(cc), cc) > dev.smpbo) return 0;
    }
    size_t bytes = grouped_moe::Workspace(nullptr, rows, hidden, inter, experts, topk).bytes;
#ifdef FASTLLM_HAS_GGUF_W8A8_SM120
    if (!deepSeekV41 && cc == 1200 && fastllm_gguf_mmq::GgufW8A8Enabled()) {
        const size_t w8Bytes = fastllm_gguf_mmq::PrefillW8A8Sm120WorkspaceBytes(
            gateType, downType, rows, hidden, inter, experts, topk);
        if (w8Bytes > bytes) bytes = w8Bytes;
    }
#endif
    return bytes;
}

bool fastllm_gguf_mmq::RunGrouped(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &output, const void *weightPointers, const int32_t *indices,
        const float *scores, void *workspace, int gateType, int downType,
        int hidden, int inter, int experts, int topk, bool deepSeekV41, float swigluLimit,
        cudaEvent_t downWeightsReady) {
    using namespace fastllm_gguf_mmq;
    if (deepSeekV41 && input.dataType != fastllm::BFLOAT16) return false;
    const size_t wsBytes = FastllmCudaMoeGGUFGroupedWorkspaceBytes(gateType, downType,
        input.dims[0], hidden, inter, experts, topk, deepSeekV41);
    if (!wsBytes) return false;
    const auto *weights = static_cast<const uint8_t *const *>(weightPointers);
    switch (input.dataType) {
#define GROUPED_RUN(DType, T) case fastllm::DType: return grouped_moe::Run( \
            static_cast<const T *>(input.cudaData), static_cast<T *>(gate.cudaData), \
            static_cast<T *>(output.cudaData), weights, indices, scores, workspace, wsBytes, \
            gateType, downType, input.dims[0], hidden, inter, experts, topk, deepSeekV41, swigluLimit, downWeightsReady);
        GROUPED_RUN(FLOAT32, float)
        GROUPED_RUN(FLOAT16, half)
        GROUPED_RUN(BFLOAT16, __nv_bfloat16)
#undef GROUPED_RUN
        default: return false;
    }
}

bool fastllm_moe_soa_sm75::RunGrouped(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &output, const void *table, const int32_t *indices, const float *scores,
        void *workspace, size_t bytes, int gateType, int downType) {
    auto run = [&](auto *data) {
        using T = std::remove_pointer_t<decltype(data)>;
        return fastllm_gguf_mmq::grouped_moe::Run(data, static_cast<T *>(gate.cudaData),
            static_cast<T *>(output.cudaData), static_cast<const uint8_t *const *>(table),
            indices, scores, workspace, bytes, gateType, downType, input.dims[0],
            kDModel, kDFf, kMaxExperts, 8, false, 0.0f, nullptr, true);
    };
    switch (input.dataType) {
        case fastllm::FLOAT32: return run(static_cast<float *>(input.cudaData));
        case fastllm::FLOAT16: return run(static_cast<half *>(input.cudaData));
        case fastllm::BFLOAT16: return run(static_cast<__nv_bfloat16 *>(input.cudaData));
        default: return false;
    }
}

bool FastllmCudaMoeGGUFGrouped(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &output, const void *weightPointers, const int32_t *indices,
        const float *scores, void *workspace, int gateType, int downType,
        int hidden, int inter, int experts, int topk, bool deepSeekV41, float swigluLimit) {
    return fastllm_gguf_mmq::RunGrouped(input, gate, output, weightPointers, indices,
        scores, workspace, gateType, downType, hidden, inter, experts, topk,
        deepSeekV41, swigluLimit, nullptr);
}

size_t fastllm_gguf_mmq::StreamedMoeWorkspaceBytes(int rows, int hidden, int inter, int topk, int capacity, bool nativeV41, bool compactScratch) {
    return grouped_moe::StreamedWorkspace(nullptr, rows, hidden, inter, topk, capacity, nativeV41, compactScratch).bytes;
}

bool fastllm_gguf_mmq::RunStreamedMoe(StreamedMoePhase phase, const fastllm::Data &input,
        fastllm::Data &gate, fastllm::Data &output, void *workspace, int capacity,
        int hidden, int inter, int topk, int gateType, int downType,
        const StreamedMoeBatch &batch, const float *scores, bool glm5,
        float swigluLimit, const int32_t *indices, bool nativeV41) {
    if ((glm5 || nativeV41) && (input.dataType != fastllm::BFLOAT16 || !indices)) return false;
    switch (input.dataType) {
#define STREAMED_RUN(DType, T) case fastllm::DType: return grouped_moe::RunStreamed( \
        phase, static_cast<const T *>(input.cudaData), static_cast<T *>(gate.cudaData), \
        static_cast<T *>(output.cudaData), workspace, capacity, input.dims[0], hidden, inter, topk, \
        gateType, downType, batch, scores, glm5, swigluLimit, indices, nativeV41);
        STREAMED_RUN(FLOAT32, float)
        STREAMED_RUN(FLOAT16, half)
        STREAMED_RUN(BFLOAT16, __nv_bfloat16)
#undef STREAMED_RUN
        default: return false;
    }
}

bool FastllmCudaV41GGUFStreamedSupported(int gateType, int downType,
        int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    const auto supported = [](int type) {
        return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
            type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K ||
            type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
            type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS;
    };
    if (rows <= 32 || !supported(gateType) || !supported(downType) ||
        hidden <= 0 || hidden > 24576 || hidden%256 ||
        inter <= 0 || inter > 24576 || inter%256 ||
        experts <= 0 || experts > 1024 || topk <= 0 || topk > 32 ||
        // Route IDs and the final flattened reduction still use signed int.
        // Input quantization is launched in bounded row windows; grouped
        // compute/activation grids use only the bounded padded route slice.
        int64_t(rows) * std::max(hidden, topk) > INT32_MAX - 255 ||
        !int8_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return false;
    return true;
}

size_t FastllmCudaV41GGUFGroupedWorkspaceBytes(int gateType, int downType,
        int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    if (!FastllmCudaV41GGUFStreamedSupported(gateType, downType,
            rows, hidden, inter, experts, topk) || rows > 4096 ||
        int64_t(rows)*topk + experts*(grouped_moe::kTile-1) + grouped_moe::kTile-1 > 65535) return 0;
    return grouped_moe::Workspace(nullptr, rows, hidden, inter, experts, topk).bytes;
}

bool FastllmCudaV41GGUFGroupedProjection(bool gate, int type, const void *inputQ8,
        void *outputBF16, const void *weightPointers, const int32_t *indices,
        void *workspace, int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    grouped_moe::Workspace w(workspace, rows, hidden, inter, experts, topk);
    const auto *weights = static_cast<const uint8_t *const *>(weightPointers);
    if (gate) grouped_moe::PrepareRoutes(weights, indices, w, rows*topk, experts, cudaStreamPerThread);
    const int columns = gate ? hidden : inter, width = gate ? 2*inter : hidden;
    // IQ1_S consumes the original FP16 scale AND sum. K-format bias
    // corrections use integer sums; all other formats consume D4 scales.
    const bool ds4 = type == GGML_TYPE_IQ1_S;
    const dim3 gather((w.activeRows+7)/8, columns/128);
    if (ds4) grouped_moe::GatherNativeV41<true><<<gather, 256, 0, cudaStreamPerThread>>>(
        static_cast<const block_q8_1 *>(inputQ8), w.quantized, w.groupRoutes,
        w.offsets+experts, columns, w.capacity, gate ? topk : 1);
    else grouped_moe::GatherNativeV41<false><<<gather, 256, 0, cudaStreamPerThread>>>(
        static_cast<const block_q8_1 *>(inputQ8), w.quantized, w.groupRoutes,
        w.offsets+experts, columns, w.capacity, gate ? topk : 1);
    if (!grouped_moe::NativeV41Matrix(type, weights, gate ? 0 : 1, w,
            experts, columns, width, cudaStreamPerThread)) return false;
    grouped_moe::ScatterNativeV41<<<dim3((width+255)/256, rows*topk), 256, 0, cudaStreamPerThread>>>(
        w.products, static_cast<__nv_bfloat16 *>(outputBF16), w.routeGroups, width);
    return cudaGetLastError() == cudaSuccess;
}

int FastllmCudaGGUFExpertMMQMaxRows(int gateType, int downType, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    const auto supported = [](int type, int cols, bool gate) {
        if (type == GGML_TYPE_BF16) return FastllmCudaRoutedBF16GemmSupported();
        if (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q5_0) return cols % 32 == 0;
        if (type == GGML_TYPE_Q3_K || (gate && (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)))
            return cols % 256 == 0;
        return grouped_moe::MatrixType(type, cols);
    };
    if (hidden <= 0 || inter <= 0 || hidden > 24576 || inter > 24576 || experts <= 0 || experts > 1024 ||
        topk <= 0 || topk > experts || !supported(gateType, hidden, true) ||
        (downType >= 0 && !supported(downType, inter, false)) ||
        !int8_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return 0;

    // Pad each expert to an MMQ tile. Keep quantization grids within CUDA's Y
    // limit and bound the products and activation packing to one shared workspace.
    constexpr size_t budget = 128u << 20;
    int lo = 0, hi = FastllmCudaGGUFExpertGroups::gridRowLimit(experts, topk);
    while (lo < hi) {
        int rows = lo + (hi - lo + 1) / 2;
        if (FastllmCudaGGUFExpertMMQBytes(rows, hidden, inter, experts, topk) <= budget) lo = rows;
        else hi = rows - 1;
    }
    // Prepare IQ1's device table during resident weight setup, before graph capture.
    if (lo > 1 && gateType == GGML_TYPE_IQ1_S) ensure_iq1s_grid(cudaStreamPerThread);
    return lo;
}

size_t FastllmCudaGGUFExpertMMQBytes(int rows, int hidden, int inter, int experts, int topk) {
    return fastllm_gguf_mmq::grouped_moe::Workspace(nullptr, rows, hidden, inter, experts, topk).bytes;
}

FastllmCudaGGUFExpertGroups FastllmCudaGGUFExpertGroupsView(void *workspace, int rows,
        int hidden, int intermediate, int experts, int topk) {
    using namespace fastllm_gguf_mmq::grouped_moe;
    Workspace w(workspace, rows, hidden, intermediate, experts, topk);
    return {w.capacity, w.counts, w.offsets, w.tileExperts, w.groupRoutes, w.routeGroups, w.products, w.quantized};
}

namespace {
// Move products back into the original top-k order before SiTU or reduction.
__global__ void scatterGGUFExperts(const float *products, const int *groups, const int *ids,
                                   const float *outer, float *output, int width) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) {
        const int group = groups[row];
        output[size_t(row) * width + col] = group < 0 ? 0.f :
            products[size_t(group) * width + col] * (outer ? outer[ids[row]] : 1.f);
    }
}

__global__ void sumGGUFExpertGroups(const float *products, const int *groups, const int *ids,
        const float *outer, float *out, int width, int topk) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width) return;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) {
        const int route = row * topk + k, group = groups[route];
        if (group >= 0) {
            const float value = products[size_t(group) * width + col];
            sum += outer ? __fmul_rn(value, outer[ids[route]]) : value;
        }
    }
    out[size_t(row) * width + col] = sum;
}
}

void FastllmCudaGGUFExpertMMQ(bool gate, int type, const void *weightPointers, const float *outer,
        const int *indices, const float *input, float *output, void *workspace,
        int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq;
    const int columns = gate ? hidden : inter, width = gate ? 2 * inter : hidden;
    const auto *weights = static_cast<const uint8_t *const *>(weightPointers);
    const auto stream = cudaStreamPerThread;
    grouped_moe::Workspace w(workspace, rows, hidden, inter, experts, topk);
    if (gate) grouped_moe::PrepareRoutes(weights, indices, w, rows * topk, experts, stream);
    if (type == GGML_TYPE_BF16) {
        FastllmCudaRoutedBF16Gemm(static_cast<const void *const *>(weightPointers) + (gate ? 0 : 1), 2,
            w.groupRoutes, w.tileExperts, w.offsets + experts, w.capacity, input, w.products,
            gate ? topk : 1, columns, width);
    } else {
        if (gate) {
            // Reuse the product buffer until the first MMA launch. Quantize each
            // token once even when it is selected by several experts.
            auto *q = reinterpret_cast<block_q8_1 *>(w.products);
            quantize_mmvq_q8_1<<<dim3((columns + 255) / 256, rows), 256, 0, stream>>>(input, q, columns);
            const dim3 grid((w.capacity + 7) / 8, ((columns + 255) / 256) * 2);
            if (type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ1_S) // DS4: scale and partial sum
                grouped_moe::GatherNativeV41<true><<<grid, 256, 0, stream>>>(
                    q, w.quantized, w.groupRoutes, w.offsets + experts, columns, w.capacity, topk);
            else grouped_moe::GatherQuantized<<<grid, 256, 0, stream>>>(
                q, w.quantized, w.groupRoutes, w.offsets + experts, columns, w.capacity, topk);
        } else {
            grouped_moe::Quantize<<<dim3((columns + 255) / 256, w.capacity), 256, 0, stream>>>(
                grouped_moe::RouteInput<float>{input}, w.quantized, w.groupRoutes, w.offsets + experts, columns, w.capacity);
        }
        grouped_moe::ResidentMatrix(type, weights, gate ? 0 : 1, w, experts, columns, width, stream);
    }
    if (output) scatterGGUFExperts<<<dim3((width + 255) / 256, rows * topk), 256, 0, stream>>>(
        w.products, w.routeGroups, indices, outer, output, width);
    CUDA_CHECK(cudaGetLastError());
}

void FastllmCudaGGUFExpertSiTUDown(int type, const void *weightPointers, const int *ids, const float *scores,
        const float *gateScales, float gateCap, float upCap, void *workspace,
        int rows, int hidden, int inter, int experts, int topk) {
    using namespace fastllm_gguf_mmq::grouped_moe;
    Workspace w(workspace, rows, hidden, inter, experts, topk);
    const auto stream = cudaStreamPerThread;
    fastllm::cuda::GroupedRoutedSiTU source{{w.products, scores, gateCap, upCap}, w.routeGroups, ids, gateScales};
    Quantize<<<dim3((inter + 255) / 256, w.capacity), 256, 0, stream>>>(
        source, w.quantized, w.groupRoutes, w.offsets + experts, inter, w.capacity);
    ResidentMatrix(type, static_cast<const uint8_t *const *>(weightPointers), 1, w, experts, inter, hidden, stream);
    CUDA_CHECK(cudaGetLastError());
}

void FastllmCudaGGUFSumExpertGroups(const FastllmCudaGGUFExpertGroups &groups, const int *ids,
        const float *outer, float *output, int rows, int width, int topk) {
    sumGGUFExpertGroups<<<dim3((width + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        groups.products, groups.routeGroups, ids, outer, output, width, topk);
    CUDA_CHECK(cudaGetLastError());
}
