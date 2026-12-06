#include "fastllm-cuda-gguf-projections.h"
#include "fastllm-cuda-gguf-linear-add.h"
#include "fastllm-gguf-mmvq-dispatch.cuh"

#include <cuda_bf16.h>

namespace fastllm_gguf_mmq {

#include "mmq.cuh"
#include "../moe/fastllm-moe-gguf-q8.cuh"

constexpr int kMaxMmvqRows = 8;
constexpr int kBlackwellMinMmqRows = 8;
constexpr int kDefaultMinMmqRows = 9;
constexpr size_t kMmqBufferBytes = size_t(128) * 1024 * 1024;

#include "fastllm-gguf-mmq-io.cuh"

static bool is_extended_mmvq_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

// Check the actual weight block size, not only the Q8 activation block.
// The caller must first establish that the type has an implemented kernel.
static bool supports_mmvq_shape(ggml_type type, int rows, int columns, int output_rows) {
    return rows > 0 && rows <= kMaxMmvqRows && columns > 0 &&
           columns % ggml_blck_size(type) == 0 && output_rows > 0;
}

template <typename OutputType, int StoreMode = 0>
static void dispatch_extended_mmvq(
        ggml_type type, const void *weight, const block_q8_1 *input,
        OutputType *output, int rows, int input_columns, int output_rows,
        cudaStream_t stream) {
// Instantiate fused stores only for formats admitted by the public entry points.
#define FASTLLM_DISPATCH_EXTENDED_MMVQ(type_name)                        \
    case type_name:                                                       \
        if constexpr (StoreMode == 0 || type_name == GGML_TYPE_IQ1_M ||   \
                      type_name == GGML_TYPE_IQ2_XXS ||                  \
                      type_name == GGML_TYPE_IQ2_XS || type_name == GGML_TYPE_IQ2_S) { \
            launch_extended_mmvq_type<type_name, OutputType, StoreMode>(  \
                weight, input, output, rows, input_columns, output_rows, stream); \
        }                                                                \
        break
    switch (type) {
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_Q4_0);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_Q4_1);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_IQ2_XXS);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_IQ2_XS);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_IQ2_S);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_IQ1_S);
        FASTLLM_DISPATCH_EXTENDED_MMVQ(GGML_TYPE_IQ1_M);
        default: break;
    }
#undef FASTLLM_DISPATCH_EXTENDED_MMVQ
}

static void dispatch_extended_gate_up(
        ggml_type type, const void *gate_weight, const void *up_weight,
        const block_q8_1 *input, half *output, int rows,
        int input_columns, int output_rows, cudaStream_t stream) {
#define FASTLLM_DISPATCH_EXTENDED_GATE_UP(type_name)                     \
    case type_name:                                                       \
        launch_extended_gate_up_type<type_name>(                          \
            gate_weight, up_weight, input, output, rows, input_columns,   \
            output_rows, stream);                                         \
        break
    switch (type) {
        FASTLLM_DISPATCH_EXTENDED_GATE_UP(GGML_TYPE_IQ2_XXS);
        FASTLLM_DISPATCH_EXTENDED_GATE_UP(GGML_TYPE_IQ2_XS);
        FASTLLM_DISPATCH_EXTENDED_GATE_UP(GGML_TYPE_IQ2_S);
        default: break;
    }
#undef FASTLLM_DISPATCH_EXTENDED_GATE_UP
}

// Ordinary Q2_0 rows can use the same Q8/DP4A arithmetic as resident experts.
// A warp computes one output row; the block shares its quantized activation.
template<typename OutputType>
static __global__ void q2_mmvq(
        const block_q2_0 *weight, const block_q8_1 *input,
        OutputType *output, int columns, int output_rows) {
    extern __shared__ uint32_t activation[];
    const int input_blocks = columns/QK8_1;
    const auto *source = reinterpret_cast<const uint32_t *>(
        input + size_t(blockIdx.y)*input_blocks);
    for (int i = threadIdx.x; i < input_blocks*int(sizeof(block_q8_1))/4;
         i += blockDim.x) activation[i] = source[i];
    __syncthreads();
    const int row = blockIdx.x*8+threadIdx.x/32;
    if (row >= output_rows) return;
    const float value = gguf_cache_q8::RowDot<GGML_TYPE_Q2_0>(
        weight + size_t(row)*(columns/QK2_0),
        reinterpret_cast<const block_q8_1 *>(activation), columns, nullptr);
    if (threadIdx.x%32 == 0)
        output[size_t(blockIdx.y)*output_rows+row] = mmq_io<OutputType>::from_float(value);
}

template <typename InputType, typename OutputType, int StoreMode = 0>
static bool matmul_mmvq(
        const InputType *input, const void *weight, OutputType *output,
        ggml_type type, int rows, int input_columns, int output_rows,
        cudaStream_t stream) {
    const bool q2 = type == GGML_TYPE_Q2_0;
    if constexpr (StoreMode == 1) {
        if (type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ2_XS) return false;
    }
    if ((!q2 && !is_extended_mmvq_type(type)) ||
        !supports_mmvq_shape(type, rows, input_columns, output_rows) ||
        (q2 && size_t(input_columns/QK8_1)*sizeof(block_q8_1) > 32*1024)) {
        return false;
    }
    if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
        ensure_extended_iq1s_grid(stream);
    }

    const size_t block_count =
        static_cast<size_t>(rows) * input_columns / QK8_1;
    block_q8_1 *quantized = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&quantized),
                             block_count * sizeof(block_q8_1)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    constexpr int threads = 256;
    const dim3 blocks(
        (input_columns + threads - 1) / threads, rows, 1);
    quantize_mmvq_q8_1<<<blocks, threads, 0, stream>>>(
        input, quantized, input_columns);

    if (q2) {
        q2_mmvq<<<dim3((output_rows+7)/8, rows), 256,
            size_t(input_columns/QK8_1)*sizeof(block_q8_1), stream>>>(
                static_cast<const block_q2_0 *>(weight), quantized, output,
                input_columns, output_rows);
    } else {
        dispatch_extended_mmvq<OutputType, StoreMode>(
            type, weight, quantized, output, rows, input_columns, output_rows,
            stream);
    }
    FastllmCudaFree(quantized);
    return true;
}

static bool gate_up_mmvq(
        const half *input, const void *gate_weight, const void *up_weight,
        half *output, ggml_type type, int rows, int input_columns,
        int output_rows, cudaStream_t stream) {
    // dispatch_extended_gate_up implements only the IQ2 family. Reject other
    // formats before allocating/quantizing so callers can use their fallback.
    if ((type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_XS &&
         type != GGML_TYPE_IQ2_S) ||
        !supports_mmvq_shape(type, rows, input_columns, output_rows)) {
        return false;
    }

    const size_t block_count =
        static_cast<size_t>(rows) * input_columns / QK8_1;
    block_q8_1 *quantized = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&quantized),
                             block_count * sizeof(block_q8_1)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    constexpr int threads = 256;
    const dim3 blocks(
        (input_columns + threads - 1) / threads, rows, 1);
    quantize_mmvq_q8_1<<<blocks, threads, 0, stream>>>(
        input, quantized, input_columns);
    dispatch_extended_gate_up(
        type, gate_weight, up_weight, quantized, output, rows,
        input_columns, output_rows, stream);
    FastllmCudaFree(quantized);
    return true;
}

#include "fastllm-gguf-mmq-quantize.cuh"
#include "fastllm-gguf-q8-rounding.cuh"

static bool is_supported_type(ggml_type type) {
    return type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q3_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S ||
           type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_0 ||
           type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
           type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_Q2_K ||
           type == GGML_TYPE_IQ1_M ||
           type == GGML_TYPE_IQ2_XXS ||
           type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
           type == GGML_TYPE_IQ1_S;
}

template <bool MatchQ8Projection, typename InputType>
static void launch_quantize(
        ggml_type type, const InputType *input,
        block_q8_1_mmq *quantized,
        int rows, int cols, int padded_cols, cudaStream_t stream,
        bool q5MmvqSum, int row_stride = 0) {
    const int grid_y = row_stride > rows ? row_stride : rows;
    const dim3 blocks((padded_cols + 4 * kQuantizeBlockSize - 1) /
                          (4 * kQuantizeBlockSize),
                      grid_y, 1);
    const dim3 threads(kQuantizeBlockSize, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, InputType, false, MatchQ8Projection>
                <<<blocks, threads, 0, stream>>>(
                    input, quantized, cols, rows, padded_cols, grid_y);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            if (q5MmvqSum) {
                quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, InputType, true>
                    <<<blocks, threads, 0, stream>>>(
                        input, quantized, cols, rows, padded_cols);
                break;
            }
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, InputType>
                <<<blocks, threads, 0, stream>>>(
                    input, quantized, cols, rows, padded_cols);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, InputType>
                <<<blocks, threads, 0, stream>>>(
                    input, quantized, cols, rows, padded_cols);
            break;
    }
}

template <ggml_type type, typename OutputType>
void launch_mmq_type(ggml_backend_cuda_context &context, const mmq_args &args,
                     OutputType *output, cudaStream_t stream);

template <typename OutputType>
static void launch_mmq(
        ggml_type type, ggml_backend_cuda_context &context,
        const mmq_args &args, OutputType *output, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_0:
            launch_mmq_type<GGML_TYPE_Q2_0, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q5_0:
            launch_mmq_type<GGML_TYPE_Q5_0, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q5_1:
            launch_mmq_type<GGML_TYPE_Q5_1, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q2_K:
            launch_mmq_type<GGML_TYPE_Q2_K, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ1_M:
            launch_mmq_type<GGML_TYPE_IQ1_M, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_mmq_type<GGML_TYPE_Q4_K, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mmq_type<GGML_TYPE_Q5_K, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_mmq_type<GGML_TYPE_IQ4_XS, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q3_K:
            launch_mmq_type<GGML_TYPE_Q3_K, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mmq_type<GGML_TYPE_Q6_K, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            launch_mmq_type<GGML_TYPE_IQ3_XXS, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ3_S:
            launch_mmq_type<GGML_TYPE_IQ3_S, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mmq_type<GGML_TYPE_IQ4_NL, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q4_0:
            launch_mmq_type<GGML_TYPE_Q4_0, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q4_1:
            launch_mmq_type<GGML_TYPE_Q4_1, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_Q8_0:
            launch_mmq_type<GGML_TYPE_Q8_0, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            launch_mmq_type<GGML_TYPE_IQ2_XXS, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            launch_mmq_type<GGML_TYPE_IQ2_XS, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ2_S:
            launch_mmq_type<GGML_TYPE_IQ2_S, OutputType>(
                context, args, output, stream);
            break;
        case GGML_TYPE_IQ1_S:
            launch_mmq_type<GGML_TYPE_IQ1_S, OutputType>(
                context, args, output, stream);
            break;
        default:
            break;
    }
}

template <typename OutputType, int Warps>
static __global__ void q6_verify_direct(const char * __restrict__ weight, const block_q8_1_mmq * __restrict__ input,
                                        OutputType * __restrict__ output, int blocks, int channels,
                                        int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE)
    using Fragment = mma_int_C_I16J8;
    __shared__ int tiles[Warps][16 * MMQ_MMA_TILE_X_K_Q6_K];
    __shared__ float red[Warps][Fragment::ne][WARP_SIZE];
    const int lane = threadIdx.x, warp = threadIdx.z;
    const int rowBase = blockIdx.y * 8;
    const int stride = blocks * sizeof(block_q6_K);
    weight += size_t(blockIdx.x) * 16 * stride;
    float sum[Fragment::ne] = {};
    for (int block = warp; block < blocks; block += Warps) {
        load_tiles_q6_K<16, 1, false>(weight, tiles[warp], block, 15, stride);
        __syncwarp();
        float sc[Fragment::ne];
        #pragma unroll
        for (int j = 0; j < Fragment::ne; ++j) {
            const int offset = Fragment::get_i(j) * MMQ_MMA_TILE_X_K_Q6_K + 2 * WARP_SIZE;
            sc[j] = __int_as_float(tiles[warp][offset]);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float values[Fragment::ne];
            const auto *q = reinterpret_cast<const int *>(input + (size_t(block) * 2 + h) * qRowStride + rowBase);
            vec_dot_q6_K_q8_1_mma<8, 16, 1, false>(tiles[warp], q, values, h * WARP_SIZE);
            #pragma unroll
            for (int j = 0; j < Fragment::ne; ++j) {
                sum[j] = __fmaf_rn(values[j], sc[j], sum[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Fragment::ne; ++j) {
        red[warp][j][lane] = sum[j];
    }
    __syncthreads();
    if constexpr (Warps == 4 && Fragment::ne == 4) {
        const int element = warp;
        const int r = rowBase + Fragment::get_j(element);
        if (r < rows) {
            float tot = red[0][element][lane] + red[1][element][lane] +
                        red[2][element][lane] + red[3][element][lane];
            output[size_t(r) * channels + blockIdx.x * 16 + Fragment::get_i(element)] =
                mmq_io<OutputType>::from_float(tot);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < Fragment::ne / Warps; ++j) {
            const int element = warp + j * Warps;
            const int r = rowBase + Fragment::get_j(element);
            if (r < rows) {
                float tot = red[0][element][lane];
                #pragma unroll
                for (int w = 1; w < Warps; ++w) tot += red[w][element][lane];
                output[size_t(r) * channels + blockIdx.x * 16 + Fragment::get_i(element)] =
                    mmq_io<OutputType>::from_float(tot);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
#else
    NO_DEVICE_CODE;
#endif
}

static bool q6_verify_direct_supported(int device) {
    static thread_local int cachedDev = -1;
    static thread_local bool cachedOk = false;
    if (cachedDev != device) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, q6_verify_direct<half, 4>);
        if (status != cudaSuccess) cudaGetLastError();
        cachedOk = (status == cudaSuccess && attributes.ptxVersion >= 75);
        cachedDev = device;
    }
    return cachedOk;
}

static bool q6_verify_rows(int rows) {
    return rows >= 4 && rows <= 16 && (rows < 8 || rows % 8 == 0);
}

template <bool MatchQ8Projection = false, typename InputType, typename OutputType>
static bool matmul_shared(
        const InputType *input, const void *const *weights, OutputType *const *outputs,
        const ggml_type *types, const int *widths, int jobs,
        int rows, int cols, cudaStream_t stream, float *q8ProjectionNorms = nullptr) {
    if (jobs <= 0 || rows <= 0 || cols <= 0) return false;
    // Exact batches use MMVQ's single-token reduction order.
    if (rows <= kMaxMmvqRows && rows < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!int8_mma_available(cc)) return false;
    const int padded_cols = ((cols + MMQ_ITER_K - 1) / MMQ_ITER_K) * MMQ_ITER_K;
    int output_cols = 0;
    std::vector<bool> smallQ5(jobs);
    for (int j = 0; j < jobs; ++j) {
        const auto type = types[j];
        if (!input || !weights[j] || !outputs[j] || !is_supported_type(type) ||
            cols % ggml_blck_size(type) || widths[j] <= 0 ||
            (cols % MMQ_ITER_K && type != GGML_TYPE_Q2_0 && type != GGML_TYPE_IQ4_NL)) return false;
        smallQ5[j] = std::is_same_v<InputType, __nv_bfloat16> &&
            std::is_same_v<OutputType, __nv_bfloat16> && type == GGML_TYPE_Q5_K &&
            rows >= 4 && rows <= kMaxMmvqRows && cols >= 1280 && widths[j] >= (rows == 4 ? 5120 : 4096);
        const bool q6DirectEligible = !MatchQ8Projection && type == GGML_TYPE_Q6_K && cc >= 1200 &&
            q6_verify_rows(rows) &&
            cols >= 256 && (cols % 256) == 0 && widths[j] > 0 && (widths[j] % 16) == 0 &&
            q6_verify_direct_supported(device);
        const int minimum = (smallQ5[j] || q6DirectEligible) ? std::min(rows, 4) :
            (cc >= 1200 ? kBlackwellMinMmqRows : kDefaultMinMmqRows);
        if (rows < minimum) return false;
        output_cols = std::max(output_cols, widths[j]);
    }
    // Bound activation and FP32 output scratch independently of the prefill
    // length. Reuse it on the caller's stream, like the dense Marlin row loop,
    // instead of sending long inputs to the dequantized GEMM fallback.
    const size_t quantized_guard_count = get_mmq_x_max_host(cc);
    const size_t quantized_row_bytes =
        static_cast<size_t>(padded_cols) / (4 * QK8_1) * sizeof(block_q8_1_mmq);
    // Each scratch buffer is capped separately. Small projections can process
    // more rows per launch; wide projections still split into bounded chunks.
    // The quantizer uses grid.y for rows, whose CUDA limit is 65535.
    size_t max_rows = std::min({size_t(65535),
        (kMmqBufferBytes - quantized_guard_count * sizeof(block_q8_1_mmq)) / quantized_row_bytes,
        kMmqBufferBytes / (static_cast<size_t>(output_cols) * sizeof(float))});
    if (max_rows == 0) return false;
    if (max_rows >= 128) max_rows = max_rows / 128 * 128;
    const int chunk_rows = static_cast<int>(std::min(static_cast<size_t>(rows), max_rows));
    // MMQ always loads a complete row tile. The final tile can therefore read
    // past the last real row in each K block and, for the final K block, past
    // the packed activation payload. ggml reserves one maximum-size tile as a
    // guard region for the same reason. Its values need not be initialized:
    // they belong only to output rows masked by the checked write-back path.
    bool allQ6Direct = (!MatchQ8Projection && cc >= 1200 && q6_verify_rows(chunk_rows) && cols >= 256 && (cols % 256) == 0 &&
        q6_verify_direct_supported(device));
    for (int j = 0; j < jobs && allQ6Direct; ++j) {
        if (types[j] != GGML_TYPE_Q6_K || widths[j] <= 0 || (widths[j] % 16) != 0) allQ6Direct = false;
    }
    const int qRowStrideChunk = (allQ6Direct && chunk_rows < 8) ? 8 : chunk_rows;
    const size_t quantized_payload_count =
        static_cast<size_t>(qRowStrideChunk) * padded_cols / (4 * QK8_1);
    const size_t quantized_count = quantized_payload_count + quantized_guard_count;
    const size_t output_count = static_cast<size_t>(chunk_rows) * output_cols;
    block_q8_1_mmq *quantized = nullptr;
    float *float_output = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&quantized),
                             quantized_count * sizeof(block_q8_1_mmq)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    if (!allQ6Direct) {
        if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&float_output),
                                 output_count * sizeof(float)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            FastllmCudaFree(quantized);
            return false;
        }
    }

    mmq_args args{};
    if constexpr (MatchQ8Projection) {
        q8_projection_norms<true><<<widths[0], 128, 0, stream>>>(
            weights[0], q8ProjectionNorms, widths[0], cols / QK8_1);
    }
    args.y = reinterpret_cast<const char *>(quantized);
    args.dst = float_output;
    args.ne00 = padded_cols;
    args.ne10 = padded_cols;
    ggml_backend_cuda_context context;
    auto sameQuantizer = [&](int a, int b) {
        return mmq_get_q8_1_ds_layout(types[a]) == mmq_get_q8_1_ds_layout(types[b]) &&
            smallQ5[a] == smallQ5[b];
    };
    for (int offset = 0; offset < rows; offset += chunk_rows) {
        const int count = std::min(chunk_rows, rows - offset);
        args.ne11 = count; args.stride11 = count;
        for (int first = 0; first < jobs; ++first) {
            bool already = false;
            for (int j = 0; j < first; ++j) already |= sameQuantizer(first, j);
            if (already) continue;
            const int qStride = (allQ6Direct && count < 8) ? 8 : count;
            launch_quantize<MatchQ8Projection>(types[first], input + size_t(offset) * cols,
                quantized, count, cols, padded_cols, stream, smallQ5[first], qStride);
            for (int j = first; j < jobs; ++j) if (sameQuantizer(first, j)) {
                if (!MatchQ8Projection && types[j] == GGML_TYPE_Q6_K && cc >= 1200 &&
                    q6_verify_rows(count) && (qStride % 8) == 0 &&
                    cols >= 256 && (cols % 256) == 0 && widths[j] > 0 && (widths[j] % 16) == 0 &&
                    q6_verify_direct_supported(device)) {
                    const int blocks = cols / 256;
                    const int nTilesY = (count + 7) / 8;
                    if (blocks > 2) {
                        q6_verify_direct<OutputType, 4><<<dim3(widths[j] / 16, nTilesY), dim3(32, 1, 4), 0, stream>>>(
                            static_cast<const char *>(weights[j]),
                            static_cast<const block_q8_1_mmq *>(quantized),
                            outputs[j] + size_t(offset) * widths[j],
                            blocks, widths[j], count, qStride);
                    } else {
                        q6_verify_direct<OutputType, 2><<<dim3(widths[j] / 16, nTilesY), dim3(32, 1, 2), 0, stream>>>(
                            static_cast<const char *>(weights[j]),
                            static_cast<const block_q8_1_mmq *>(quantized),
                            outputs[j] + size_t(offset) * widths[j],
                            blocks, widths[j], count, qStride);
                    }
                } else {
                    args.x = static_cast<const char *>(weights[j]);
                    args.ne01 = args.ne0 = widths[j];
                    args.stride01 = ggml_row_size(types[j], cols);
                    launch_mmq(types[j], context, args,
                        outputs[j] + size_t(offset) * widths[j], stream);
                }
                if constexpr (MatchQ8Projection) {
                    float *inputNorms = q8ProjectionNorms + widths[j];
                    q8_projection_norms<false><<<count, 128, 0, stream>>>(quantized, inputNorms, count, cols / QK8_1);
                    refine_q8_bf16_rounding<<<dim3((widths[j] + 127) / 128, count), 128, 0, stream>>>(
                        static_cast<const block_q8_0 *>(weights[j]), quantized, outputs[j] + size_t(offset) * widths[j],
                        inputNorms, q8ProjectionNorms, count, cols / QK8_1, widths[j]);
                }
            }
        }
    }

    if (float_output) FastllmCudaFree(float_output);
    FastllmCudaFree(quantized);
    return true;
}

template <typename InputType, typename OutputType>
static bool matmul(const InputType *input, const void *weight, OutputType *output,
        ggml_type type, int rows, int cols, int output_cols, cudaStream_t stream) {
    return matmul_shared(input, &weight, &output, &type, &output_cols, 1, rows, cols, stream);
}

// One CTA handles sixteen output channels and eight verifier rows. Its two warps
// decode adjacent K blocks. Fold the two 128-element dots from each block in
// the same order as ordinary MMQ, including its final FP16 rounding.
static __global__ void q6_verify_logits(const char *weight, const block_q8_1_mmq *input,
                                        float *output, int blocks, int channels) {
#if defined(INT8_MMA_AVAILABLE)
    using Fragment = mma_int_C_I16J8;
    constexpr int warps = 2;
    __shared__ int tiles[warps][16 * MMQ_MMA_TILE_X_K_Q6_K];
    __shared__ float dots[warps][2][Fragment::ne][WARP_SIZE];
    const int lane = threadIdx.x, warp = threadIdx.z;
    const int stride = blocks * sizeof(block_q6_K);
    weight += size_t(blockIdx.x) * 16 * stride;
    float sum[Fragment::ne / warps] = {};
    for (int first = 0; first < blocks; first += warps) {
        const int block = first + warp;
        if (block < blocks) {
            load_tiles_q6_K<16, 1, false>(weight, tiles[warp], block, 15, stride);
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float values[Fragment::ne];
                const auto *q = reinterpret_cast<const int *>(input + (block * 2 + h) * 8);
                vec_dot_q6_K_q8_1_mma<8, 16, 1, false>(tiles[warp], q, values, h * WARP_SIZE);
                #pragma unroll
                for (int j = 0; j < Fragment::ne; ++j) dots[warp][h][j][lane] = values[j];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < Fragment::ne / warps; ++j) {
            const int element = warp + j * warps;
            const int offset = Fragment::get_i(element) * MMQ_MMA_TILE_X_K_Q6_K + 2 * WARP_SIZE;
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                if (first + w >= blocks) continue;
                const float scale = __int_as_float(tiles[w][offset]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) sum[j] = __fmaf_rn(dots[w][h][element][lane], scale, sum[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < Fragment::ne / warps; ++j) {
        const int element = warp + j * warps;
        output[size_t(Fragment::get_j(element)) * channels + blockIdx.x * 16 + Fragment::get_i(element)] =
            __half2float(__float2half_rn(sum[j]));
    }
#else
    NO_DEVICE_CODE;
#endif
}

} // namespace fastllm_gguf_mmq

bool FastllmCudaTryGGUFRoundedLogits(const fastllm::Data &input, const fastllm::Data &weight,
                                    const fastllm::Data &bias, fastllm::Data &output) {
    using namespace fastllm;
    using namespace fastllm_gguf_mmq;
    if (weight.dataType != DATA_GGUF_FORMAT || weight.ggmlType != GGML_TYPE_Q6_K ||
        weight.forceGGUFFp32Dequant || weight.dims.size() != 2 || !bias.dims.empty() ||
        input.dataType != FLOAT16 || input.dims.empty() || input.dims.size() != input.strides.size() ||
        output.dataType != FLOAT32 || output.isFake || output.cudaDataBorrowed || output.multiDeviceData ||
        output.isPagedKVCache || !output.expansionDims.empty() || &output == &input || &output == &weight)
        return false;
    const int columns = weight.dims[1], channels = weight.dims[0];
    if (columns < 256 || columns % 256 || channels <= 0 || channels % 16 ||
        !blackwell_direct_tiles(1200, 1 + (channels - 1) / get_mmq_y_host(1200)) ||
        input.dims.back() != columns || input.Count(0) != size_t(8) * columns ||
        FastllmCudaGetLinearExactBatchThreshold() > 8 || FastllmCudaRuntimeArch() != 120) return false;
    uint64_t stride = 1;
    for (int i = int(input.dims.size()) - 1; i >= 0; --i) {
        if (input.dims[i] <= 0 || input.strides[i] != stride) return false;
        stride *= input.dims[i];
    }
    const int device = FastllmCudaGetDevice();
    auto local = [device](const Data &data) {
        return data.cudaData && data.dataDevice == DataDevice::CUDA && !data.multiDeviceData &&
               data.dataDeviceIds.size() == 1 && data.dataDeviceIds.front() == device;
    };
    if (!local(input) || !local(weight) || output.cpuData || (output.cudaData && !local(output))) return false;
    // An older PTX image can be JIT-compiled on Blackwell without containing INT8 MMA.
    static thread_local std::unordered_map<int, bool> available;
    auto it = available.find(device);
    if (it == available.end()) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, q6_verify_logits);
        if (status != cudaSuccess) cudaGetLastError();
        it = available.emplace(device, status == cudaSuccess && attributes.ptxVersion >= 75).first;
    }
    if (!it->second) return false;
    auto shape = input.dims;
    shape.back() = channels;
    if (output.cudaData && output.dims != shape) return false;
    block_q8_1_mmq *packed = nullptr;
    const size_t bytes = size_t(columns / 128) * 8 * sizeof(*packed);
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&packed), bytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Resize(shape);
    output.Allocate(false);
    launch_quantize<false>(GGML_TYPE_Q6_K, static_cast<const half *>(input.cudaData), packed, 8,
                           columns, columns, cudaStreamPerThread, false);
    q6_verify_logits<<<channels / 16, dim3(32, 1, 2), 0, cudaStreamPerThread>>>(
        static_cast<const char *>(weight.cudaData), packed, static_cast<float *>(output.cudaData), columns / 256, channels);
    CUDA_CHECK(cudaGetLastError());
    FastllmCudaFree(packed);
    return true;
}

bool FastllmCudaTryQ8ProjectionForBF16(const float *input, const void *weight, float *output,
                                      void *scratch, int rows, int columns, int outputs) {
    using namespace fastllm_gguf_mmq;
    if (rows < 2 * kMaxMmvqRows || !scratch || columns <= 0 || outputs <= 0 ||
        fastllm::FastllmCudaGetLinearExactBatchThreshold() > kMaxMmvqRows ||
        (size_t(rows) + outputs) * sizeof(float) > FastllmCudaQ8ProjectionScratchBytes(rows, columns) ||
        FastllmCudaGraphIsCapturing()) return false;
    const int mainRows = rows / kMaxMmvqRows * kMaxMmvqRows;
    const ggml_type type = GGML_TYPE_Q8_0;
    if (!matmul_shared<true>(input, &weight, &output, &type, &outputs, 1, mainRows, columns,
                       cudaStreamPerThread, static_cast<float *>(scratch))) return false;
    // The short tail uses a different warp grouping in MMVQ.
    if (mainRows < rows)
        FastllmCudaProjectQ8_0(input + size_t(mainRows) * columns, weight, output + size_t(mainRows) * outputs,
                               scratch, rows - mainRows, columns, outputs);
    return true;
}

bool FastllmCudaFloatMatMulGGUFMMQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul(
        static_cast<const float *>(input), weight, static_cast<float *>(output),
        static_cast<ggml_type>(weight_type), n, m, k,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaHalfMatMulGGUFMMQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul(
        static_cast<const half *>(input), weight, static_cast<half *>(output),
        static_cast<ggml_type>(weight_type), n, m, k,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaBFloat16MatMulGGUFMMQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul(
        static_cast<const __nv_bfloat16 *>(input), weight,
        static_cast<__nv_bfloat16 *>(output),
        static_cast<ggml_type>(weight_type), n, m, k,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaHalfMatMulGGUFMMVQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul_mmvq(
        static_cast<const half *>(input), weight, static_cast<half *>(output),
        static_cast<ggml_type>(weight_type), n, m, k,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaGGUFExtendedFromQ8(const void *input, const void *weight,
        void *output, int weightType, int rows, int columns, int outputRows,
        int storeMode, void *stream) {
    using namespace fastllm_gguf_mmq;
    const auto type = static_cast<ggml_type>(weightType);
    if ((type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ1_M) ||
        !supports_mmvq_shape(type, rows, columns, outputRows) || storeMode < 0 || storeMode > 2)
        return false;
    if (type == GGML_TYPE_IQ1_M) ensure_extended_iq1s_grid(reinterpret_cast<cudaStream_t>(stream));
#define SHARED_CASE(MODE) \
    case MODE: dispatch_extended_mmvq<half, MODE>(type, weight, \
        static_cast<const block_q8_1 *>(input), static_cast<half *>(output), \
        rows, columns, outputRows, reinterpret_cast<cudaStream_t>(stream)); break
    switch (storeMode) { SHARED_CASE(0); SHARED_CASE(1); SHARED_CASE(2); }
#undef SHARED_CASE
    return true;
}

bool FastllmCudaHalfMatMulGGUFMMVQAddTo(
        const void *input, const void *weight, void *output, int weightType,
        int rows, int columns, int outputRows, void *stream) {
    return fastllm_gguf_mmq::matmul_mmvq<half, half, true>(
        static_cast<const half *>(input), weight, static_cast<half *>(output),
        static_cast<ggml_type>(weightType), rows, columns, outputRows,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaBFloat16MatMulGGUFMMVQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul_mmvq(
        static_cast<const __nv_bfloat16 *>(input), weight,
        static_cast<__nv_bfloat16 *>(output),
        static_cast<ggml_type>(weight_type), n, m, k,
        reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaFloatMatMulGGUFMMVQ(
        const void *input, const void *weight, void *output, int weight_type,
        int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::matmul_mmvq(
        static_cast<const float *>(input), weight,
        static_cast<float *>(output), static_cast<ggml_type>(weight_type),
        n, m, k, reinterpret_cast<cudaStream_t>(stream));
}

bool FastllmCudaHalfGgufGateUpSiluMulMMVQ(
        const void *input, const void *gate_weight, const void *up_weight,
        void *output, int weight_type, int n, int m, int k, void *stream) {
    return fastllm_gguf_mmq::gate_up_mmvq(
        static_cast<const half *>(input), gate_weight, up_weight,
        static_cast<half *>(output), static_cast<ggml_type>(weight_type),
        n, m, k, reinterpret_cast<cudaStream_t>(stream));
}

// Share activation quantization between compatible MMQ layouts. Mixed GGUF
// formats remain separate projection jobs and share only identical quantizers.
bool FastllmCudaGGUFMMQShared(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count) {
    if (count < 2 || !weights || !outputs) return false;
    std::vector<const void *> w(count);
    std::vector<ggml_type> types(count);
    std::vector<int> widths(count);
    for (int i = 0; i < count; ++i) {
        if (weights[i]->forceGGUFFp32Dequant) return false;
        w[i] = weights[i]->cudaData; types[i] = static_cast<ggml_type>(weights[i]->ggmlType);
        widths[i] = weights[i]->dims[0];
    }
    const int cols = input.dims.back(), rows = input.Count(0) / cols;
    auto launch = [&](auto *x) {
        using T = std::remove_pointer_t<decltype(x)>;
        std::vector<T *> y(count);
        for (int i = 0; i < count; ++i) y[i] = static_cast<T *>(outputs[i]->cudaData);
        return fastllm_gguf_mmq::matmul_shared(x, w.data(), y.data(), types.data(), widths.data(),
            count, rows, cols, cudaStreamPerThread);
    };
    if (input.dataType == fastllm::BFLOAT16) return launch(static_cast<__nv_bfloat16 *>(input.cudaData));
    if (input.dataType == fastllm::FLOAT16) return launch(static_cast<half *>(input.cudaData));
    return false;
}
