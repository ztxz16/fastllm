#include "fastllm-cuda-gguf-projections.h"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-mma16816.cuh"
#endif
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "fastllm-cuda-gguf-linear-add.h"
#include "fastllm-gguf-mmvq-dispatch.cuh"
#ifdef FASTLLM_HAS_GGUF_W8A8_SM120
#include "fastllm-gguf-w8a8.h"
#endif

#include <cuda_bf16.h>
#include <mutex>
#include <unordered_map>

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
                        input, quantized, cols, rows, padded_cols, grid_y);
                break;
            }
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, InputType>
                <<<blocks, threads, 0, stream>>>(
                    input, quantized, cols, rows, padded_cols, grid_y);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, InputType>
                <<<blocks, threads, 0, stream>>>(
                    input, quantized, cols, rows, padded_cols, grid_y);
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
            const auto *q = reinterpret_cast<const int *>(input + (size_t(block) * 2 + h) * qRowStride);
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
        const int r = Fragment::get_j(element);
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
            const int r = Fragment::get_j(element);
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

template <typename OutputType, int Warps, int RowTiles>
static __device__ __forceinline__ void q6_verify_direct_tiled_impl(const char * __restrict__ weight, const block_q8_1_mmq * __restrict__ input,
                                              OutputType * __restrict__ output, int blocks, int channels,
                                              int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE)
    using Fragment = mma_int_C_I16J8;
    __shared__ union {
        int tiles[Warps][16 * MMQ_MMA_TILE_X_K_Q6_K];
        float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    } smem;
    const int lane = threadIdx.x, warp = threadIdx.z;
    const int stride = blocks * sizeof(block_q6_K);
    weight += size_t(blockIdx.x) * 16 * stride;
    float sum[RowTiles][Fragment::ne];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < Fragment::ne; ++j)
            sum[rt][j] = 0.0f;
    for (int block = warp; block < blocks; block += Warps) {
        load_tiles_q6_K<16, 1, false>(weight, smem.tiles[warp], block, 15, stride);
        __syncwarp();
        float sc[Fragment::ne];
        #pragma unroll
        for (int j = 0; j < Fragment::ne; ++j) {
            const int offset = Fragment::get_i(j) * MMQ_MMA_TILE_X_K_Q6_K + 2 * WARP_SIZE;
            sc[j] = __int_as_float(smem.tiles[warp][offset]);
        }
        if constexpr (RowTiles <= 3) {
            // For RowTiles <= 3, vec_dot_q6_K_q8_1_mma keeps B/dB loads contiguous per tile
            // and fits cleanly inside 128 regs/thread (4 blocks/SM via __launch_bounds__).
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    float values[Fragment::ne];
                    const auto *q = reinterpret_cast<const int *>(
                        input + (size_t(block) * 2 + h) * qRowStride + rt * 8);
                    vec_dot_q6_K_q8_1_mma<8, 16, 1, false>(smem.tiles[warp], q, values, h * WARP_SIZE);
                    #pragma unroll
                    for (int j = 0; j < Fragment::ne; ++j) {
                        sum[rt][j] = __fmaf_rn(values[j], sc[j], sum[rt][j]);
                    }
                }
            }
        } else {
            // For RowTiles >= 4, stream Q6_K A-fragments and int8 sub-scales ONCE per 32-elem
            // K-slice and reuse across all RowTiles to drop REG from ~146 (spills) to ~68 (STK:0).
            const int *x_qs = smem.tiles[warp];
            const int *x_sc = x_qs + WARP_SIZE * 2 + WARP_SIZE / QI6_K;
            #pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const int k00 = h * WARP_SIZE;
                const auto *inBase = input + (size_t(block) * 2 + h) * qRowStride;
                #pragma unroll 1
                for (int k01 = 0; k01 < WARP_SIZE; k01 += 8) {
                    const int k0 = k00 + k01;
                    const int scShift0 = ((k0 / 4) & 3) * 8;
                    const int scShift1 = scShift0 + 8;
                    int sc0[Fragment::ne / 2], sc1[Fragment::ne / 2];
                    #pragma unroll
                    for (int l = 0; l < Fragment::ne / 2; ++l) {
                        const int sc_packed = x_sc[Fragment::get_i(2 * l) * MMQ_MMA_TILE_X_K_Q6_K + k0 / 16];
                        sc0[l] = int(int8_t((sc_packed >> scShift0) & 0xFF));
                        sc1[l] = int(int8_t((sc_packed >> scShift1) & 0xFF));
                    }
                    mma_int_A_I16K4 A0, A1;
                    A0.load(x_qs + k00 + k01 + 0, MMQ_MMA_TILE_X_K_Q6_K);
                    A1.load(x_qs + k00 + k01 + 4, MMQ_MMA_TILE_X_K_Q6_K);
                    #pragma unroll
                    for (int rt = 0; rt < RowTiles; ++rt) {
                        const int   *y    = reinterpret_cast<const int *>(inBase + rt * 8);
                        const int   *y_qs = y + 4;
                        const float *y_df = reinterpret_cast<const float *>(y);
                        mma_int_B_J8K4 B0, B1;
                        B0.load(y_qs + k01 + 0, MMQ_TILE_Y_K);
                        B1.load(y_qs + k01 + 4, MMQ_TILE_Y_K);
                        float dB[Fragment::ne / 2];
                        #pragma unroll
                        for (int l = 0; l < Fragment::ne / 2; ++l) {
                            dB[l] = y_df[Fragment::get_j(l) * MMQ_TILE_Y_K + k01 / QI8_1];
                        }
                        mma_int_C_I16J8 C0, C1;
                        C0.mma_K4(A0, B0);
                        C1.mma_K4(A1, B1);
                        #pragma unroll
                        for (int l = 0; l < Fragment::ne; ++l) {
                            const int acc = C0.x[l] * sc0[l / 2] + C1.x[l] * sc1[l / 2];
                            sum[rt][l] = __fmaf_rn(float(acc), sc[l] * dB[l % 2], sum[rt][l]);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
        #pragma unroll
        for (int j = 0; j < Fragment::ne; ++j) {
            smem.red[warp][rt][j][lane] = sum[rt][j];
        }
    }
    __syncthreads();
    if constexpr (Warps == 4 && Fragment::ne == 4) {
        const int element = warp;
        const int outCol = blockIdx.x * 16 + Fragment::get_i(element);
        const int jOff = Fragment::get_j(element);
        #pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int r = rt * 8 + jOff;
            if (r < rows) {
                float tot = smem.red[0][rt][element][lane] + smem.red[1][rt][element][lane] +
                            smem.red[2][rt][element][lane] + smem.red[3][rt][element][lane];
                output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < Fragment::ne / Warps; ++j) {
            const int element = warp + j * Warps;
            const int outCol = blockIdx.x * 16 + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = smem.red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += smem.red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

template <typename OutputType, int Warps, int RowTiles>
static __global__ __launch_bounds__(Warps * 32, 4) void q6_verify_direct_tiled(
        const char * __restrict__ weight, const block_q8_1_mmq * __restrict__ input,
        OutputType * __restrict__ output, int blocks, int channels, int rows, int qRowStride) {
    q6_verify_direct_tiled_impl<OutputType, Warps, RowTiles>(weight, input, output, blocks, channels, rows, qRowStride);
}

template <typename OutputType, int Warps, int RowTiles>
static __global__ void q6_verify_direct_tiled_stream(
        const char * __restrict__ weight, const block_q8_1_mmq * __restrict__ input,
        OutputType * __restrict__ output, int blocks, int channels, int rows, int qRowStride) {
    q6_verify_direct_tiled_impl<OutputType, Warps, RowTiles>(weight, input, output, blocks, channels, rows, qRowStride);
}

template <typename OutputType>
static void launch_q6_verify_direct(const char *weight, const block_q8_1_mmq *input,
                                    OutputType *output, int blocks, int channels,
                                    int rows, int qRowStride, cudaStream_t stream) {
    const int rowTiles = (rows + 7) / 8;
    const int gridX = channels / 16;
    if (rowTiles == 1) {
        if (blocks > 2) {
            q6_verify_direct<OutputType, 4><<<dim3(gridX, 1), dim3(32, 1, 4), 0, stream>>>(
                weight, input, output, blocks, channels, rows, qRowStride);
        } else {
            q6_verify_direct<OutputType, 2><<<dim3(gridX, 1), dim3(32, 1, 2), 0, stream>>>(
                weight, input, output, blocks, channels, rows, qRowStride);
        }
        return;
    }
    auto dispatch = [&](auto warpsTag, auto tilesTag) {
        constexpr int W = decltype(warpsTag)::value;
        constexpr int RT = decltype(tilesTag)::value;
        if constexpr (RT <= 3) {
            q6_verify_direct_tiled<OutputType, W, RT><<<dim3(gridX, 1), dim3(32, 1, W), 0, stream>>>(
                weight, input, output, blocks, channels, rows, qRowStride);
        } else {
            q6_verify_direct_tiled_stream<OutputType, W, RT><<<dim3(gridX, 1), dim3(32, 1, W), 0, stream>>>(
                weight, input, output, blocks, channels, rows, qRowStride);
        }
    };
    auto dispatchTiles = [&](auto warpsTag) {
        if (rowTiles == 2) dispatch(warpsTag, std::integral_constant<int, 2>{});
        else if (rowTiles == 3) dispatch(warpsTag, std::integral_constant<int, 3>{});
        else dispatch(warpsTag, std::integral_constant<int, 4>{});
    };
    if (blocks > 2) dispatchTiles(std::integral_constant<int, 4>{});
    else dispatchTiles(std::integral_constant<int, 2>{});
}

struct alignas(16) Q6PackedTile {
    uint4 ql[4][32];
    uint2 qh[4][32];
    uint4 scales[16];
    half  d[16];
};
static_assert(sizeof(Q6PackedTile) == 3360, "Q6PackedTile must match 16 * sizeof(block_q6_K)");

static __device__ __forceinline__ uint8_t extract_q6_u6(const block_q6_K &b, int k) {
    const int half128 = k >> 7;
    const int rem128 = k & 127;
    const int quad = rem128 >> 5;
    const int l = rem128 & 31;
    const uint8_t *ql = b.ql + half128 * 64;
    const uint8_t *qh = b.qh + half128 * 32;
    const uint8_t lo = (quad & 2) ? (ql[l + (quad & 1) * 32] >> 4)
                                  : (ql[l + (quad & 1) * 32] & 0xFu);
    const uint8_t hi = (qh[l] >> (quad * 2)) & 3u;
    return uint8_t(lo | (hi << 4));
}

static __global__ void repack_q6_k_tiles_kernel(
        const block_q6_K * __restrict__ src,
        Q6PackedTile * __restrict__ outTiles,
        int blocks) {
    const int nTile = blockIdx.x;
    const int blk = blockIdx.y;
    const int lane = threadIdx.x;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const block_q6_K &b0 = src[size_t(nTile * 16 + row0) * blocks + blk];
    const block_q6_K &b1 = src[size_t(nTile * 16 + row1) * blocks + blk];
    Q6PackedTile *dst = outTiles + size_t(nTile) * blocks + blk;
    for (int g = 0; g < 4; ++g) {
        uint32_t qlw[4] = {0u, 0u, 0u, 0u};
        uint32_t qh01 = 0u, qh23 = 0u;
        for (int s = 0; s < 4; ++s) {
            const int sb = g * 4 + s;
            uint32_t w = 0u;
            uint32_t qhp = 0u;
            for (int byte = 0; byte < 4; ++byte) {
                const int k = sb * 16 + kWord * 4 + byte;
                const uint8_t u0 = extract_q6_u6(b0, k);
                const uint8_t u1 = extract_q6_u6(b1, k);
                const uint32_t qlByte = uint32_t(u0 & 0xFu) | (uint32_t(u1 & 0xFu) << 4);
                const uint32_t qhNib = uint32_t((u0 >> 4) & 3u) | (uint32_t((u1 >> 4) & 3u) << 2);
                w |= qlByte << (8 * byte);
                qhp |= qhNib << (8 * byte);
            }
            qlw[s] = w;
            if (s == 0) qh01 |= qhp;
            else if (s == 1) qh01 |= (qhp << 4);
            else if (s == 2) qh23 |= qhp;
            else qh23 |= (qhp << 4);
        }
        dst->ql[g][lane] = make_uint4(qlw[0], qlw[1], qlw[2], qlw[3]);
        dst->qh[g][lane] = make_uint2(qh01, qh23);
    }
    if (lane < 16) {
        const block_q6_K &br = src[size_t(nTile * 16 + lane) * blocks + blk];
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (int i = 0; i < 4; ++i) {
            s0 |= uint32_t(uint8_t(br.scales[0 + i])) << (8 * i);
            s1 |= uint32_t(uint8_t(br.scales[4 + i])) << (8 * i);
            s2 |= uint32_t(uint8_t(br.scales[8 + i])) << (8 * i);
            s3 |= uint32_t(uint8_t(br.scales[12 + i])) << (8 * i);
        }
        dst->scales[lane] = make_uint4(s0, s1, s2, s3);
        uint16_t dbits = 0;
        memcpy(&dbits, &br.d, sizeof(dbits));
        dst->d[lane] = __ushort_as_half(dbits);
    }
}

__device__ __forceinline__ uint4 q6_ld_stream_u4(const uint4 *ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#else
    v = __ldg(ptr);
#endif
    return v;
}
__device__ __forceinline__ uint2 q6_ld_stream_u2(const uint2 *ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
#else
    v = __ldg(ptr);
#endif
    return v;
}

template <typename OutputType, int Warps, int RowTiles>
static __global__ void __launch_bounds__(Warps * 32, (Warps <= 4 && RowTiles <= 3) ? 4 : 2)
q6_packed_verify(const Q6PackedTile * __restrict__ tiles,
                 const block_q8_1_mmq * __restrict__ input,
                 OutputType * __restrict__ output,
                 int blocks, int channels, int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE)
    using Fragment = mma_int_C_I16J8;
    __shared__ float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int rowBase = blockIdx.y * (RowTiles * 8);
    if (rowBase >= rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const int jEven = kWord * 2;
    const Q6PackedTile *baseTile = tiles + size_t(blockIdx.x) * blocks;

    float sum[RowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum[rt][j] = 0.0f;

    for (int block = warp; block < blocks; block += Warps) {
        const Q6PackedTile *tile = baseTile + block;
        const uint4 sc0 = __ldg(&tile->scales[row0]);
        const uint4 sc1 = __ldg(&tile->scales[row1]);
        const float d0 = __half2float(__ldg(&tile->d[row0]));
        const float d1 = __half2float(__ldg(&tile->d[row1]));

        float tmp[RowTiles][4];
        #pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                tmp[rt][j] = 0.0f;

        uint4 qlCur = q6_ld_stream_u4(&tile->ql[0][lane]);
        uint2 qhCur = q6_ld_stream_u2(&tile->qh[0][lane]);

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 qlNext;
            uint2 qhNext;
            if (g + 1 < 4) {
                qlNext = q6_ld_stream_u4(&tile->ql[g + 1][lane]);
                qhNext = q6_ld_stream_u2(&tile->qh[g + 1][lane]);
            }
            const int h = g >> 1;
            const int q8Base = (g & 1) * 2;
            const uint32_t sc0g = (g == 0) ? sc0.x : (g == 1) ? sc0.y : (g == 2) ? sc0.z : sc0.w;
            const uint32_t sc1g = (g == 0) ? sc1.x : (g == 1) ? sc1.y : (g == 2) ? sc1.z : sc1.w;
            const int s0_0 = int(int8_t(sc0g & 0xFFu));
            const int s0_1 = int(int8_t((sc0g >> 8) & 0xFFu));
            const int s0_2 = int(int8_t((sc0g >> 16) & 0xFFu));
            const int s0_3 = int(int8_t((sc0g >> 24) & 0xFFu));
            const int s1_0 = int(int8_t(sc1g & 0xFFu));
            const int s1_1 = int(int8_t((sc1g >> 8) & 0xFFu));
            const int s1_2 = int(int8_t((sc1g >> 16) & 0xFFu));
            const int s1_3 = int(int8_t((sc1g >> 24) & 0xFFu));

            // Pair 0: q8 = q8Base + 0 (sub-blocks 4*g+0, 4*g+1)
            mma_int_A_I16K4 A0, A1;
            A0.x[0] = __vsubss4((qlCur.x & 0x0F0F0F0Fu) | ((qhCur.x << 4) & 0x30303030u), 0x20202020u);
            A0.x[1] = __vsubss4(((qlCur.x >> 4) & 0x0F0F0F0Fu) | ((qhCur.x << 2) & 0x30303030u), 0x20202020u);
            A1.x[0] = __vsubss4((qlCur.y & 0x0F0F0F0Fu) | (qhCur.x & 0x30303030u), 0x20202020u);
            A1.x[1] = __vsubss4(((qlCur.y >> 4) & 0x0F0F0F0Fu) | ((qhCur.x >> 2) & 0x30303030u), 0x20202020u);

            const block_q8_1_mmq *yBase = input + (size_t(block) * 2 + h) * qRowStride + rowBase;
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const block_q8_1_mmq *yBlk = yBase + rt * 8;
                const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                mma_int_B_J8K4 B0, B1;
                B0.x[0] = __ldg(yQs + q8Base * 8 + 0 + kWord);
                B1.x[0] = __ldg(yQs + q8Base * 8 + 4 + kWord);
                const float dB0 = __ldg(&yBlk[jEven + 0].d4[q8Base]);
                const float dB1 = __ldg(&yBlk[jEven + 1].d4[q8Base]);
                mma_int_C_I16J8 C0, C1;
                C0.mma_K4(A0, B0);
                C1.mma_K4(A1, B1);
                tmp[rt][0] += float(C0.x[0] * s0_0 + C1.x[0] * s0_1) * dB0;
                tmp[rt][1] += float(C0.x[1] * s0_0 + C1.x[1] * s0_1) * dB1;
                tmp[rt][2] += float(C0.x[2] * s1_0 + C1.x[2] * s1_1) * dB0;
                tmp[rt][3] += float(C0.x[3] * s1_0 + C1.x[3] * s1_1) * dB1;
            }

            // Pair 1: q8 = q8Base + 1 (sub-blocks 4*g+2, 4*g+3)
            A0.x[0] = __vsubss4((qlCur.z & 0x0F0F0F0Fu) | ((qhCur.y << 4) & 0x30303030u), 0x20202020u);
            A0.x[1] = __vsubss4(((qlCur.z >> 4) & 0x0F0F0F0Fu) | ((qhCur.y << 2) & 0x30303030u), 0x20202020u);
            A1.x[0] = __vsubss4((qlCur.w & 0x0F0F0F0Fu) | (qhCur.y & 0x30303030u), 0x20202020u);
            A1.x[1] = __vsubss4(((qlCur.w >> 4) & 0x0F0F0F0Fu) | ((qhCur.y >> 2) & 0x30303030u), 0x20202020u);

            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const block_q8_1_mmq *yBlk = yBase + rt * 8;
                const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                mma_int_B_J8K4 B0, B1;
                B0.x[0] = __ldg(yQs + (q8Base + 1) * 8 + 0 + kWord);
                B1.x[0] = __ldg(yQs + (q8Base + 1) * 8 + 4 + kWord);
                const float dB0 = __ldg(&yBlk[jEven + 0].d4[q8Base + 1]);
                const float dB1 = __ldg(&yBlk[jEven + 1].d4[q8Base + 1]);
                mma_int_C_I16J8 C0, C1;
                C0.mma_K4(A0, B0);
                C1.mma_K4(A1, B1);
                tmp[rt][0] += float(C0.x[0] * s0_2 + C1.x[0] * s0_3) * dB0;
                tmp[rt][1] += float(C0.x[1] * s0_2 + C1.x[1] * s0_3) * dB1;
                tmp[rt][2] += float(C0.x[2] * s1_2 + C1.x[2] * s1_3) * dB0;
                tmp[rt][3] += float(C0.x[3] * s1_2 + C1.x[3] * s1_3) * dB1;
            }
            if (g + 1 < 4) {
                qlCur = qlNext;
                qhCur = qhNext;
            }
        }

        #pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            sum[rt][0] = __fmaf_rn(tmp[rt][0], d0, sum[rt][0]);
            sum[rt][1] = __fmaf_rn(tmp[rt][1], d0, sum[rt][1]);
            sum[rt][2] = __fmaf_rn(tmp[rt][2], d1, sum[rt][2]);
            sum[rt][3] = __fmaf_rn(tmp[rt][3], d1, sum[rt][3]);
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            red[warp][rt][j][lane] = sum[rt][j];
    __syncthreads();

    if constexpr (Warps >= 4) {
        if (warp < 4) {
            const int element = warp;
            const int outCol = blockIdx.x * 16 + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rowBase + rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4 / Warps; ++j) {
            const int element = warp + j * Warps;
            const int outCol = blockIdx.x * 16 + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rowBase + rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

template <typename OutputType>
struct Q6PackedMulti3Spec {
    const Q6PackedTile *tiles[3];
    OutputType *outputs[3];
    int channels[3];
    int tileOff[4];
};

template <typename OutputType, int Warps, int RowTiles>
static __global__ void __launch_bounds__(Warps * 32, (Warps <= 4 && RowTiles <= 3) ? 4 : 2)
q6_packed_verify_multi3(Q6PackedMulti3Spec<OutputType> spec,
                        const block_q8_1_mmq * __restrict__ input,
                        int blocks, int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE)
    using Fragment = mma_int_C_I16J8;
    __shared__ float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    const int tileId = blockIdx.x;
    const int rowBase = blockIdx.y * (RowTiles * 8);
    if (tileId >= spec.tileOff[3] || rowBase >= rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int mIdx = (tileId < spec.tileOff[1]) ? 0 : ((tileId < spec.tileOff[2]) ? 1 : 2);
    const int localTile = tileId - spec.tileOff[mIdx];
    const Q6PackedTile *baseTile = spec.tiles[mIdx] + size_t(localTile) * blocks;
    OutputType *output = spec.outputs[mIdx];
    const int channels = spec.channels[mIdx];

    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const int jEven = kWord * 2;

    float sum[RowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum[rt][j] = 0.0f;

    for (int block = warp; block < blocks; block += Warps) {
        const Q6PackedTile *tile = baseTile + block;
        const uint4 sc0 = __ldg(&tile->scales[row0]);
        const uint4 sc1 = __ldg(&tile->scales[row1]);
        const float d0 = __half2float(__ldg(&tile->d[row0]));
        const float d1 = __half2float(__ldg(&tile->d[row1]));

        float tmp[RowTiles][4];
        #pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                tmp[rt][j] = 0.0f;

        uint4 qlCur = q6_ld_stream_u4(&tile->ql[0][lane]);
        uint2 qhCur = q6_ld_stream_u2(&tile->qh[0][lane]);

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 qlNext;
            uint2 qhNext;
            if (g + 1 < 4) {
                qlNext = q6_ld_stream_u4(&tile->ql[g + 1][lane]);
                qhNext = q6_ld_stream_u2(&tile->qh[g + 1][lane]);
            }
            const int h = g >> 1;
            const int q8Base = (g & 1) * 2;
            const uint32_t sc0g = (g == 0) ? sc0.x : (g == 1) ? sc0.y : (g == 2) ? sc0.z : sc0.w;
            const uint32_t sc1g = (g == 0) ? sc1.x : (g == 1) ? sc1.y : (g == 2) ? sc1.z : sc1.w;
            const int s0_0 = int(int8_t(sc0g & 0xFFu));
            const int s0_1 = int(int8_t((sc0g >> 8) & 0xFFu));
            const int s0_2 = int(int8_t((sc0g >> 16) & 0xFFu));
            const int s0_3 = int(int8_t((sc0g >> 24) & 0xFFu));
            const int s1_0 = int(int8_t(sc1g & 0xFFu));
            const int s1_1 = int(int8_t((sc1g >> 8) & 0xFFu));
            const int s1_2 = int(int8_t((sc1g >> 16) & 0xFFu));
            const int s1_3 = int(int8_t((sc1g >> 24) & 0xFFu));

            mma_int_A_I16K4 A0, A1;
            A0.x[0] = __vsubss4((qlCur.x & 0x0F0F0F0Fu) | ((qhCur.x << 4) & 0x30303030u), 0x20202020u);
            A0.x[1] = __vsubss4(((qlCur.x >> 4) & 0x0F0F0F0Fu) | ((qhCur.x << 2) & 0x30303030u), 0x20202020u);
            A1.x[0] = __vsubss4((qlCur.y & 0x0F0F0F0Fu) | (qhCur.x & 0x30303030u), 0x20202020u);
            A1.x[1] = __vsubss4(((qlCur.y >> 4) & 0x0F0F0F0Fu) | ((qhCur.x >> 2) & 0x30303030u), 0x20202020u);

            const block_q8_1_mmq *yBase = input + (size_t(block) * 2 + h) * qRowStride + rowBase;
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const block_q8_1_mmq *yBlk = yBase + rt * 8;
                const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                mma_int_B_J8K4 B0, B1;
                B0.x[0] = __ldg(yQs + q8Base * 8 + 0 + kWord);
                B1.x[0] = __ldg(yQs + q8Base * 8 + 4 + kWord);
                const float dB0 = __ldg(&yBlk[jEven + 0].d4[q8Base]);
                const float dB1 = __ldg(&yBlk[jEven + 1].d4[q8Base]);
                mma_int_C_I16J8 C0, C1;
                C0.mma_K4(A0, B0);
                C1.mma_K4(A1, B1);
                tmp[rt][0] += float(C0.x[0] * s0_0 + C1.x[0] * s0_1) * dB0;
                tmp[rt][1] += float(C0.x[1] * s0_0 + C1.x[1] * s0_1) * dB1;
                tmp[rt][2] += float(C0.x[2] * s1_0 + C1.x[2] * s1_1) * dB0;
                tmp[rt][3] += float(C0.x[3] * s1_0 + C1.x[3] * s1_1) * dB1;
            }

            A0.x[0] = __vsubss4((qlCur.z & 0x0F0F0F0Fu) | ((qhCur.y << 4) & 0x30303030u), 0x20202020u);
            A0.x[1] = __vsubss4(((qlCur.z >> 4) & 0x0F0F0F0Fu) | ((qhCur.y << 2) & 0x30303030u), 0x20202020u);
            A1.x[0] = __vsubss4((qlCur.w & 0x0F0F0F0Fu) | (qhCur.y & 0x30303030u), 0x20202020u);
            A1.x[1] = __vsubss4(((qlCur.w >> 4) & 0x0F0F0F0Fu) | ((qhCur.y >> 2) & 0x30303030u), 0x20202020u);

            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const block_q8_1_mmq *yBlk = yBase + rt * 8;
                const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                mma_int_B_J8K4 B0, B1;
                B0.x[0] = __ldg(yQs + (q8Base + 1) * 8 + 0 + kWord);
                B1.x[0] = __ldg(yQs + (q8Base + 1) * 8 + 4 + kWord);
                const float dB0 = __ldg(&yBlk[jEven + 0].d4[q8Base + 1]);
                const float dB1 = __ldg(&yBlk[jEven + 1].d4[q8Base + 1]);
                mma_int_C_I16J8 C0, C1;
                C0.mma_K4(A0, B0);
                C1.mma_K4(A1, B1);
                tmp[rt][0] += float(C0.x[0] * s0_2 + C1.x[0] * s0_3) * dB0;
                tmp[rt][1] += float(C0.x[1] * s0_2 + C1.x[1] * s0_3) * dB1;
                tmp[rt][2] += float(C0.x[2] * s1_2 + C1.x[2] * s1_3) * dB0;
                tmp[rt][3] += float(C0.x[3] * s1_2 + C1.x[3] * s1_3) * dB1;
            }
            if (g + 1 < 4) {
                qlCur = qlNext;
                qhCur = qhNext;
            }
        }

        #pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            sum[rt][0] = __fmaf_rn(tmp[rt][0], d0, sum[rt][0]);
            sum[rt][1] = __fmaf_rn(tmp[rt][1], d0, sum[rt][1]);
            sum[rt][2] = __fmaf_rn(tmp[rt][2], d1, sum[rt][2]);
            sum[rt][3] = __fmaf_rn(tmp[rt][3], d1, sum[rt][3]);
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            red[warp][rt][j][lane] = sum[rt][j];
    __syncthreads();

    if constexpr (Warps >= 4) {
        if (warp < 4) {
            const int element = warp;
            const int outCol = localTile * 16 + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rowBase + rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

struct Q6PackedKey {
    int device;
    const void *src;
    int channels;
    int cols;
    bool operator==(const Q6PackedKey &o) const {
        return device == o.device && src == o.src && channels == o.channels && cols == o.cols;
    }
};
struct Q6PackedKeyHash {
    size_t operator()(const Q6PackedKey &k) const {
        size_t h = std::hash<const void *>{}(k.src);
        h ^= size_t(k.device) * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t(k.channels) << 16) ^ size_t(k.cols);
        return h;
    }
};
static std::mutex gQ6PackedMu;
static std::unordered_map<Q6PackedKey, Q6PackedTile *, Q6PackedKeyHash> gQ6PackedCache;
static thread_local bool gNextQ6RepackAllowed = false;

static const Q6PackedTile *GetOrRepackQ6KWeight(int device, const void *src, int channels, int cols,
                                                 bool allowRepack) {
    if (!allowRepack || !src || channels < 512 || cols < 512 || (channels % 16) != 0 || (cols % 256) != 0)
        return nullptr;
    const Q6PackedKey key{device, src, channels, cols};
    {
        std::lock_guard<std::mutex> lock(gQ6PackedMu);
        auto it = gQ6PackedCache.find(key);
        if (it != gQ6PackedCache.end()) return it->second;
    }
    if (FastllmCudaGraphIsCapturing()) return nullptr;
    const int blocks = cols / 256;
    const size_t nTiles = size_t(channels / 16) * blocks;
    const size_t bytes = nTiles * sizeof(Q6PackedTile);
    size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (freeMem < bytes + (384ULL << 20)) {
        FastllmCudaClearBigBuffer();
        if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess || freeMem < bytes + (384ULL << 20)) {
            cudaGetLastError();
            return nullptr;
        }
    }
    Q6PackedTile *buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    repack_q6_k_tiles_kernel<<<dim3(channels / 16, blocks), 32, 0, cudaStreamPerThread>>>(
        static_cast<const block_q6_K *>(src), buf, blocks);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(buf);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(gQ6PackedMu);
    auto [it, inserted] = gQ6PackedCache.emplace(key, buf);
    if (!inserted) cudaFree(buf);
    return it->second;
}

template <typename OutputType>
static void launch_q6_packed_verify(const Q6PackedTile *packed, const block_q8_1_mmq *input,
                                    OutputType *output, int blocks, int channels,
                                    int rows, int qRowStride, cudaStream_t stream) {
    const int rowTiles = (rows + 7) / 8;
    const int gridX = channels / 16;
    const int gridY = (rows > 32) ? ((rows + 31) / 32) : 1;
    auto dispatch = [&](auto warpsTag, auto tilesTag) {
        constexpr int W = decltype(warpsTag)::value;
        constexpr int RT = decltype(tilesTag)::value;
        q6_packed_verify<OutputType, W, RT><<<dim3(gridX, gridY), dim3(32, 1, W), 0, stream>>>(
            packed, input, output, blocks, channels, rows, qRowStride);
    };
    auto dispatchTiles = [&](auto warpsTag) {
        if (rowTiles == 1) dispatch(warpsTag, std::integral_constant<int, 1>{});
        else if (rowTiles == 2) dispatch(warpsTag, std::integral_constant<int, 2>{});
        else if (rowTiles == 3) dispatch(warpsTag, std::integral_constant<int, 3>{});
        else dispatch(warpsTag, std::integral_constant<int, 4>{});
    };
    if ((gridX == 128 || gridX == 32) && blocks >= 8) {
        dispatchTiles(std::integral_constant<int, 8>{});
    } else if (blocks > 2) {
        dispatchTiles(std::integral_constant<int, 4>{});
    } else {
        dispatchTiles(std::integral_constant<int, 2>{});
    }
}

template <typename OutputType>
static void launch_q6_packed_verify_multi3(const Q6PackedTile *const packed[3],
                                           const block_q8_1_mmq *input,
                                           OutputType *const outputs[3],
                                           const int widths[3], int blocks,
                                           int rows, int qRowStride, cudaStream_t stream) {
    Q6PackedMulti3Spec<OutputType> spec{};
    spec.tileOff[0] = 0;
    for (int i = 0; i < 3; ++i) {
        spec.tiles[i] = packed[i];
        spec.outputs[i] = outputs[i];
        spec.channels[i] = widths[i];
        spec.tileOff[i + 1] = spec.tileOff[i] + widths[i] / 16;
    }
    const int rowTiles = (rows + 7) / 8;
    const int gridX = spec.tileOff[3];
    const int gridY = (rows > 32) ? ((rows + 31) / 32) : 1;
    auto dispatch = [&](auto tilesTag) {
        constexpr int RT = decltype(tilesTag)::value;
        q6_packed_verify_multi3<OutputType, 4, RT><<<dim3(gridX, gridY), dim3(32, 1, 4), 0, stream>>>(
            spec, input, blocks, rows, qRowStride);
    };
    if (rowTiles == 1) dispatch(std::integral_constant<int, 1>{});
    else if (rowTiles == 2) dispatch(std::integral_constant<int, 2>{});
    else if (rowTiles == 3) dispatch(std::integral_constant<int, 3>{});
    else dispatch(std::integral_constant<int, 4>{});
}


__device__ __forceinline__ int q8_get_int_b2(const void *p, int i) {
    const auto *v = static_cast<const uint16_t *>(p);
    return int(uint32_t(__ldg(&v[2 * i])) | (uint32_t(__ldg(&v[2 * i + 1])) << 16));
}

// Branchless 4-byte-aligned loader for 2 consecutive block_q8_0 (68 bytes = 17 uint32_t).
// Exploits sizeof(block_q8_0) == 34 so 4 blocks == 136 bytes (always 8-byte aligned when weight is 4-byte aligned).
__device__ __forceinline__ void q8_load_even_aligned(
        const uint32_t * __restrict__ p, int lane, int kWord,
        int &eLo, int &eHi, float &dEven, float &dOdd) {
    const uint32_t u0 = __ldg(p + kWord);
    const uint32_t u1 = __ldg(p + 4 + kWord);
    const uint32_t u8 = __ldg(p + 8);
    const uint32_t dEvenBits = __shfl_sync(0xffffffffu, u0, lane & ~3);
    dEven = __half2float(__ushort_as_half(uint16_t(dEvenBits & 0xFFFFu)));
    dOdd  = __half2float(__ushort_as_half(uint16_t(u8 >> 16)));
    const uint32_t uNext0 = __shfl_down_sync(0xffffffffu, u0, 1);
    const uint32_t uP4    = __shfl_sync(0xffffffffu, u1, lane & ~3);
    const uint32_t uNext1 = __shfl_down_sync(0xffffffffu, u1, 1);
    eLo = int(__funnelshift_r(u0, (kWord < 3) ? uNext0 : uP4, 16));
    eHi = int(__funnelshift_r(u1, (kWord < 3) ? uNext1 : u8, 16));
}

// Coalesced 4-block (136 B -> 256 B) Q8_0 -> FP16 dequantizer for transient prefill cuBLAS TC.
static __global__ void __launch_bounds__(256)
dequant_q8_0_to_half_4blk(const void * __restrict__ srcRaw, half * __restrict__ dst, size_t totalChunks) {
    __shared__ uint32_t sRaw[8][34];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t chunk = size_t(blockIdx.x) * 8 + warp;
    if (chunk >= totalChunks) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(srcRaw) + chunk * 34;
    sRaw[warp][lane] = __ldg(src + lane);
    if (lane < 2) sRaw[warp][32 + lane] = __ldg(src + 32 + lane);
    __syncwarp();
    const block_q8_0 *blks = reinterpret_cast<const block_q8_0 *>(sRaw[warp]);
    const int sub = lane >> 3;
    const int k = lane & 7;
    const float d = __half2float(blks[sub].d);
    const int8_t *q = blks[sub].qs + k * 4;
    const half2 h0 = make_half2(__float2half(float(q[0]) * d), __float2half(float(q[1]) * d));
    const half2 h1 = make_half2(__float2half(float(q[2]) * d), __float2half(float(q[3]) * d));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t *>(&h0);
    out.y = *reinterpret_cast<const uint32_t *>(&h1);
    reinterpret_cast<uint2 *>(dst)[chunk * 32 + lane] = out;
}

static __global__ void __launch_bounds__(256)
dequant_q5_k_to_half(const void * __restrict__ srcRaw, half * __restrict__ dst, size_t totalBlocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t gid = size_t(blockIdx.x) * 8 + warp;
    if (gid >= totalBlocks) return;
    const block_q5_K *b = reinterpret_cast<const block_q5_K *>(srcRaw) + gid;
    const int sub = lane >> 2;
    const int k = lane & 3;
    const float2 dm = __half22float2(__ldg(&b->dm));
    uint32_t sc, m;
    if (sub < 4) {
        sc = __ldg(&b->scales[sub]) & 63u;
        m  = __ldg(&b->scales[sub + 4]) & 63u;
    } else {
        const uint32_t sHi = __ldg(&b->scales[sub + 4]);
        sc = (sHi & 0xFu) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4);
        m  = (sHi >> 4)   | ((__ldg(&b->scales[sub])     >> 6) << 4);
    }
    const float d = dm.x * float(sc);
    const float minv = dm.y * float(m);
    const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + (sub >> 1) * 32);
    const uint32_t *qh32 = reinterpret_cast<const uint32_t *>(b->qh);
    const int shift = (sub & 1) * 4;
    const uint32_t q0 = __ldg(qs32 + k * 2 + 0);
    const uint32_t q1 = __ldg(qs32 + k * 2 + 1);
    const uint32_t h0 = __ldg(qh32 + k * 2 + 0);
    const uint32_t h1 = __ldg(qh32 + k * 2 + 1);
    uint4 outRaw;
    half *oH = reinterpret_cast<half *>(&outRaw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v0 = ((q0 >> (i * 8 + shift)) & 0xFu) | (((h0 >> (i * 8 + sub)) & 1u) << 4);
        const uint32_t v1 = ((q1 >> (i * 8 + shift)) & 0xFu) | (((h1 >> (i * 8 + sub)) & 1u) << 4);
        oH[i]     = __float2half(__fmaf_rn(d, float(v0), -minv));
        oH[i + 4] = __float2half(__fmaf_rn(d, float(v1), -minv));
    }
    reinterpret_cast<uint4 *>(dst)[gid * 32 + lane] = outRaw;
}

template <typename OutputType, int Warps, int RowTiles>
static __global__ void __launch_bounds__(Warps * 32, (Warps <= 4 && RowTiles <= 3) ? 4 : 2)
q8_verify_direct(const char * __restrict__ weight,
                 const block_q8_1_mmq * __restrict__ input,
                 OutputType * __restrict__ output,
                 int blocks128, int channels, int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE) && __CUDA_ARCH__ >= 800
    using Fragment = mma_int_C_I16J8;
    __shared__ float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const int jEven = kWord * 2;
    const int chanBase = blockIdx.x * 16;
    const size_t rowStrideBytes = size_t(blocks128) * 4 * sizeof(block_q8_0);
    const block_q8_0 *w0Base = reinterpret_cast<const block_q8_0 *>(weight + size_t(chanBase + row0) * rowStrideBytes);
    const block_q8_0 *w1Base = reinterpret_cast<const block_q8_0 *>(weight + size_t(chanBase + row1) * rowStrideBytes);

    float sum[RowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum[rt][j] = 0.0f;

    const bool aligned4 = (reinterpret_cast<uintptr_t>(weight) & 3u) == 0u;
    if (aligned4) {
        for (int block = warp; block < blocks128; block += Warps) {
            const uint32_t *p0 = reinterpret_cast<const uint32_t *>(w0Base + block * 4);
            const uint32_t *p1 = reinterpret_cast<const uint32_t *>(w1Base + block * 4);
            const block_q8_1_mmq *yBase = input + size_t(block) * qRowStride;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t *g0 = p0 + g * 17;
                const uint32_t *g1 = p1 + g * 17;
                mma_int_A_I16K8 Ae;
                float d0e, d0o, d1e, d1o;
                q8_load_even_aligned(g0, lane, kWord, Ae.x[0], Ae.x[2], d0e, d0o);
                q8_load_even_aligned(g1, lane, kWord, Ae.x[1], Ae.x[3], d1e, d1o);
                const int subE = g * 2;
                const int subO = g * 2 + 1;
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 Be;
                    Be.x[0] = __ldg(yQs + subE * 8 + kWord);
                    Be.x[1] = __ldg(yQs + subE * 8 + 4 + kWord);
                    const float dBe0 = __ldg(&yBlk[jEven + 0].d4[subE]);
                    const float dBe1 = __ldg(&yBlk[jEven + 1].d4[subE]);
                    mma_int_C_I16J8 Ce;
                    Ce.mma_K8(Ae, Be);
                    sum[rt][0] = __fmaf_rn(float(Ce.x[0]), d0e * dBe0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(Ce.x[1]), d0e * dBe1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(Ce.x[2]), d1e * dBe0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(Ce.x[3]), d1e * dBe1, sum[rt][3]);
                }
                mma_int_A_I16K8 Ao;
                Ao.x[0] = int(__ldg(g0 + 9 + kWord));
                Ao.x[1] = int(__ldg(g1 + 9 + kWord));
                Ao.x[2] = int(__ldg(g0 + 13 + kWord));
                Ao.x[3] = int(__ldg(g1 + 13 + kWord));
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 Bo;
                    Bo.x[0] = __ldg(yQs + subO * 8 + kWord);
                    Bo.x[1] = __ldg(yQs + subO * 8 + 4 + kWord);
                    const float dBo0 = __ldg(&yBlk[jEven + 0].d4[subO]);
                    const float dBo1 = __ldg(&yBlk[jEven + 1].d4[subO]);
                    mma_int_C_I16J8 Co;
                    Co.mma_K8(Ao, Bo);
                    sum[rt][0] = __fmaf_rn(float(Co.x[0]), d0o * dBo0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(Co.x[1]), d0o * dBo1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(Co.x[2]), d1o * dBo0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(Co.x[3]), d1o * dBo1, sum[rt][3]);
                }
            }
        }
    } else {
        for (int block = warp; block < blocks128; block += Warps) {
            const block_q8_0 *w0Blk = w0Base + block * 4;
            const block_q8_0 *w1Blk = w1Base + block * 4;
            const block_q8_1_mmq *yBase = input + size_t(block) * qRowStride;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const float d0 = __half2float(__ldg(&w0Blk[sub].d));
                const float d1 = __half2float(__ldg(&w1Blk[sub].d));
                mma_int_A_I16K8 A;
                A.x[0] = q8_get_int_b2(w0Blk[sub].qs, kWord);
                A.x[1] = q8_get_int_b2(w1Blk[sub].qs, kWord);
                A.x[2] = q8_get_int_b2(w0Blk[sub].qs, kWord + 4);
                A.x[3] = q8_get_int_b2(w1Blk[sub].qs, kWord + 4);
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 B;
                    B.x[0] = __ldg(yQs + sub * 8 + kWord);
                    B.x[1] = __ldg(yQs + sub * 8 + 4 + kWord);
                    const float dB0 = __ldg(&yBlk[jEven + 0].d4[sub]);
                    const float dB1 = __ldg(&yBlk[jEven + 1].d4[sub]);
                    mma_int_C_I16J8 C;
                    C.mma_K8(A, B);
                    sum[rt][0] = __fmaf_rn(float(C.x[0]), d0 * dB0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(C.x[1]), d0 * dB1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(C.x[2]), d1 * dB0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(C.x[3]), d1 * dB1, sum[rt][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            red[warp][rt][j][lane] = sum[rt][j];
    __syncthreads();

    if constexpr (Warps >= 4) {
        if (warp < 4) {
            const int element = warp;
            const int outCol = chanBase + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4 / Warps; ++j) {
            const int element = warp + j * Warps;
            const int outCol = chanBase + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

template <typename OutputType>
struct Q8DirectMultiSpec {
    const char *w0, *w1, *w2;
    OutputType *o0, *o1, *o2;
    int c0, c1, c2;
    int t1, t2, jobs;
};

template <typename OutputType, int Warps, int RowTiles>
static __global__ void __launch_bounds__(Warps * 32, (Warps <= 4 && RowTiles <= 3) ? 4 : 2)
q8_verify_direct_multi(Q8DirectMultiSpec<OutputType> spec,
                       const block_q8_1_mmq * __restrict__ input,
                       int blocks128, int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE) && __CUDA_ARCH__ >= 800
    using Fragment = mma_int_C_I16J8;
    __shared__ float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    const int bx = int(blockIdx.x);
    const bool isJ2 = (spec.jobs >= 3 && bx >= spec.t2);
    const bool isJ1 = (!isJ2 && spec.jobs >= 2 && bx >= spec.t1);
    const char *weight = isJ2 ? spec.w2 : (isJ1 ? spec.w1 : spec.w0);
    OutputType *output = isJ2 ? spec.o2 : (isJ1 ? spec.o1 : spec.o0);
    const int channels = isJ2 ? spec.c2 : (isJ1 ? spec.c1 : spec.c0);
    const int localTile = bx - (isJ2 ? spec.t2 : (isJ1 ? spec.t1 : 0));

    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const int jEven = kWord * 2;
    const int chanBase = localTile * 16;
    const size_t rowStrideBytes = size_t(blocks128) * 4 * sizeof(block_q8_0);
    const block_q8_0 *w0Base = reinterpret_cast<const block_q8_0 *>(weight + size_t(chanBase + row0) * rowStrideBytes);
    const block_q8_0 *w1Base = reinterpret_cast<const block_q8_0 *>(weight + size_t(chanBase + row1) * rowStrideBytes);

    float sum[RowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum[rt][j] = 0.0f;

    const bool aligned4 = (reinterpret_cast<uintptr_t>(weight) & 3u) == 0u;
    if (aligned4) {
        for (int block = warp; block < blocks128; block += Warps) {
            const uint32_t *p0 = reinterpret_cast<const uint32_t *>(w0Base + block * 4);
            const uint32_t *p1 = reinterpret_cast<const uint32_t *>(w1Base + block * 4);
            const block_q8_1_mmq *yBase = input + size_t(block) * qRowStride;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t *g0 = p0 + g * 17;
                const uint32_t *g1 = p1 + g * 17;
                mma_int_A_I16K8 Ae;
                float d0e, d0o, d1e, d1o;
                q8_load_even_aligned(g0, lane, kWord, Ae.x[0], Ae.x[2], d0e, d0o);
                q8_load_even_aligned(g1, lane, kWord, Ae.x[1], Ae.x[3], d1e, d1o);
                const int subE = g * 2;
                const int subO = g * 2 + 1;
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 Be;
                    Be.x[0] = __ldg(yQs + subE * 8 + kWord);
                    Be.x[1] = __ldg(yQs + subE * 8 + 4 + kWord);
                    const float dBe0 = __ldg(&yBlk[jEven + 0].d4[subE]);
                    const float dBe1 = __ldg(&yBlk[jEven + 1].d4[subE]);
                    mma_int_C_I16J8 Ce;
                    Ce.mma_K8(Ae, Be);
                    sum[rt][0] = __fmaf_rn(float(Ce.x[0]), d0e * dBe0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(Ce.x[1]), d0e * dBe1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(Ce.x[2]), d1e * dBe0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(Ce.x[3]), d1e * dBe1, sum[rt][3]);
                }
                mma_int_A_I16K8 Ao;
                Ao.x[0] = int(__ldg(g0 + 9 + kWord));
                Ao.x[1] = int(__ldg(g1 + 9 + kWord));
                Ao.x[2] = int(__ldg(g0 + 13 + kWord));
                Ao.x[3] = int(__ldg(g1 + 13 + kWord));
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 Bo;
                    Bo.x[0] = __ldg(yQs + subO * 8 + kWord);
                    Bo.x[1] = __ldg(yQs + subO * 8 + 4 + kWord);
                    const float dBo0 = __ldg(&yBlk[jEven + 0].d4[subO]);
                    const float dBo1 = __ldg(&yBlk[jEven + 1].d4[subO]);
                    mma_int_C_I16J8 Co;
                    Co.mma_K8(Ao, Bo);
                    sum[rt][0] = __fmaf_rn(float(Co.x[0]), d0o * dBo0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(Co.x[1]), d0o * dBo1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(Co.x[2]), d1o * dBo0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(Co.x[3]), d1o * dBo1, sum[rt][3]);
                }
            }
        }
    } else {
        for (int block = warp; block < blocks128; block += Warps) {
            const block_q8_0 *w0Blk = w0Base + block * 4;
            const block_q8_0 *w1Blk = w1Base + block * 4;
            const block_q8_1_mmq *yBase = input + size_t(block) * qRowStride;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const float d0 = __half2float(__ldg(&w0Blk[sub].d));
                const float d1 = __half2float(__ldg(&w1Blk[sub].d));
                mma_int_A_I16K8 A;
                A.x[0] = q8_get_int_b2(w0Blk[sub].qs, kWord);
                A.x[1] = q8_get_int_b2(w1Blk[sub].qs, kWord);
                A.x[2] = q8_get_int_b2(w0Blk[sub].qs, kWord + 4);
                A.x[3] = q8_get_int_b2(w1Blk[sub].qs, kWord + 4);
                #pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const block_q8_1_mmq *yBlk = yBase + rt * 8;
                    const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                    mma_int_B_J8K8 B;
                    B.x[0] = __ldg(yQs + sub * 8 + kWord);
                    B.x[1] = __ldg(yQs + sub * 8 + 4 + kWord);
                    const float dB0 = __ldg(&yBlk[jEven + 0].d4[sub]);
                    const float dB1 = __ldg(&yBlk[jEven + 1].d4[sub]);
                    mma_int_C_I16J8 C;
                    C.mma_K8(A, B);
                    sum[rt][0] = __fmaf_rn(float(C.x[0]), d0 * dB0, sum[rt][0]);
                    sum[rt][1] = __fmaf_rn(float(C.x[1]), d0 * dB1, sum[rt][1]);
                    sum[rt][2] = __fmaf_rn(float(C.x[2]), d1 * dB0, sum[rt][2]);
                    sum[rt][3] = __fmaf_rn(float(C.x[3]), d1 * dB1, sum[rt][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            red[warp][rt][j][lane] = sum[rt][j];
    __syncthreads();

    if constexpr (Warps >= 4) {
        if (warp < 4) {
            const int element = warp;
            const int outCol = chanBase + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

template <typename OutputType>
static void launch_q8_verify_direct(const char *weight, const block_q8_1_mmq *input,
                                    OutputType *output, int blocks128, int channels,
                                    int rows, int qRowStride, cudaStream_t stream) {
    const int rowTiles = (rows + 7) / 8;
    const int gridX = channels / 16;
    auto dispatch = [&](auto warpsTag, auto tilesTag) {
        constexpr int W = decltype(warpsTag)::value;
        constexpr int RT = decltype(tilesTag)::value;
        q8_verify_direct<OutputType, W, RT><<<dim3(gridX, 1), dim3(32, 1, W), 0, stream>>>(
            weight, input, output, blocks128, channels, rows, qRowStride);
    };
    auto dispatchTiles = [&](auto warpsTag) {
        if (rowTiles == 1) dispatch(warpsTag, std::integral_constant<int, 1>{});
        else if (rowTiles == 2) dispatch(warpsTag, std::integral_constant<int, 2>{});
        else if (rowTiles == 3) dispatch(warpsTag, std::integral_constant<int, 3>{});
        else dispatch(warpsTag, std::integral_constant<int, 4>{});
    };
    if ((gridX <= 64 && blocks128 >= 8) || (rowTiles <= 3 && gridX <= 128 && blocks128 >= 16))
        dispatchTiles(std::integral_constant<int, 8>{});
    else if (rowTiles == 4 && gridX <= 128 && blocks128 >= 16)
        dispatch(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{});
    else if (blocks128 >= 4) dispatchTiles(std::integral_constant<int, 4>{});
    else dispatchTiles(std::integral_constant<int, 2>{});
}

template <typename OutputType>
static void launch_q8_verify_direct_multi(const void *const *weights, const block_q8_1_mmq *input,
                                          OutputType *const *outputs, const int *widths, int jobs,
                                          int blocks128, int rows, int qRowStride, cudaStream_t stream) {
    Q8DirectMultiSpec<OutputType> spec{};
    spec.jobs = jobs;
    spec.w0 = static_cast<const char *>(weights[0]);
    spec.o0 = outputs[0];
    spec.c0 = widths[0];
    spec.t1 = widths[0] / 16;
    if (jobs >= 2) {
        spec.w1 = static_cast<const char *>(weights[1]);
        spec.o1 = outputs[1];
        spec.c1 = widths[1];
        spec.t2 = spec.t1 + widths[1] / 16;
    } else {
        spec.t2 = spec.t1;
    }
    if (jobs >= 3) {
        spec.w2 = static_cast<const char *>(weights[2]);
        spec.o2 = outputs[2];
        spec.c2 = widths[2];
    }
    const int rowTiles = (rows + 7) / 8;
    const int gridX = spec.t2 + ((jobs >= 3) ? (widths[2] / 16) : 0);
    auto dispatch = [&](auto warpsTag, auto tilesTag) {
        constexpr int W = decltype(warpsTag)::value;
        constexpr int RT = decltype(tilesTag)::value;
        q8_verify_direct_multi<OutputType, W, RT><<<dim3(gridX, 1), dim3(32, 1, W), 0, stream>>>(
            spec, input, blocks128, rows, qRowStride);
    };
    auto dispatchTiles = [&](auto warpsTag) {
        if (rowTiles == 1) dispatch(warpsTag, std::integral_constant<int, 1>{});
        else if (rowTiles == 2) dispatch(warpsTag, std::integral_constant<int, 2>{});
        else if (rowTiles == 3) dispatch(warpsTag, std::integral_constant<int, 3>{});
        else dispatch(warpsTag, std::integral_constant<int, 4>{});
    };
    if (gridX <= 64 && blocks128 >= 8) dispatchTiles(std::integral_constant<int, 8>{});
    else dispatchTiles(std::integral_constant<int, 4>{});
}

static bool q8_verify_direct_supported(int device) {
    static thread_local int cachedDev = -1;
    static thread_local bool cachedOk = false;
    if (cachedDev != device) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, q8_verify_direct<half, 4, 1>);
        if (status != cudaSuccess) cudaGetLastError();
        cachedOk = (status == cudaSuccess && attributes.ptxVersion >= 80);
        cachedDev = device;
    }
    return cachedOk;
}

template <typename OutputType>
struct Q5DirectMultiSpec {
    const char *w0, *w1, *w2;
    OutputType *o0, *o1, *o2;
    int c0, c1, c2;
    int t1, t2, jobs;
};

static __device__ __forceinline__ void q5k_extract_sc_mn(
    uint32_t s0, uint32_t s1, uint32_t s2, int sub,
    float dmX, float dmY, float &dOut, float &mOut) {
    uint32_t sc, mn;
    if (sub < 4) {
        sc = (s0 >> (8 * sub)) & 63u;
        mn = (s1 >> (8 * sub)) & 63u;
    } else {
        const int i = sub - 4;
        const uint32_t b2 = (s2 >> (8 * i)) & 0xFFu;
        sc = (b2 & 0xFu) | ((((s0 >> (8 * i)) >> 6) & 3u) << 4);
        mn = (b2 >> 4)   | ((((s1 >> (8 * i)) >> 6) & 3u) << 4);
    }
    dOut = dmX * float(sc);
    mOut = dmY * float(mn);
}

template <typename OutputType, int Warps, int RowTiles>
static __global__ void __launch_bounds__(Warps * 32, (Warps <= 4 && RowTiles <= 3) ? 4 : ((Warps <= 4 && RowTiles == 4) ? 3 : 2))
q5_verify_direct_multi(Q5DirectMultiSpec<OutputType> spec,
                       const block_q8_1_mmq * __restrict__ input,
                       int blocks256, int rows, int qRowStride) {
#if defined(INT8_MMA_AVAILABLE) && __CUDA_ARCH__ >= 800
    using Fragment = mma_int_C_I16J8;
    __shared__ float red[Warps][RowTiles][Fragment::ne][WARP_SIZE];
    const int bx = int(blockIdx.x);
    const bool isJ2 = (spec.jobs >= 3 && bx >= spec.t2);
    const bool isJ1 = (!isJ2 && spec.jobs >= 2 && bx >= spec.t1);
    const char *weight = isJ2 ? spec.w2 : (isJ1 ? spec.w1 : spec.w0);
    OutputType *output = isJ2 ? spec.o2 : (isJ1 ? spec.o1 : spec.o0);
    const int channels = isJ2 ? spec.c2 : (isJ1 ? spec.c1 : spec.c0);
    const int localTile = bx - (isJ2 ? spec.t2 : (isJ1 ? spec.t1 : 0));

    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const int jEven = kWord * 2;
    const int quadBase = lane & ~3;
    const int chanBase = localTile * 16;
    const size_t rowStrideBytes = size_t(blocks256) * sizeof(block_q5_K);
    const block_q5_K *w0Base = reinterpret_cast<const block_q5_K *>(weight + size_t(chanBase + row0) * rowStrideBytes);
    const block_q5_K *w1Base = reinterpret_cast<const block_q5_K *>(weight + size_t(chanBase + row1) * rowStrideBytes);

    float sum[RowTiles][4];
    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum[rt][j] = 0.0f;

    auto load32_split = [&](const uint8_t *ptr, uint32_t &lo, uint32_t &hi) {
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(ptr) + kWord);
        const uint32_t lx = __shfl_sync(0xffffffffu, v.x, quadBase + (kWord >> 1));
        const uint32_t ly = __shfl_sync(0xffffffffu, v.y, quadBase + (kWord >> 1));
        const uint32_t hx = __shfl_sync(0xffffffffu, v.x, quadBase + 2 + (kWord >> 1));
        const uint32_t hy = __shfl_sync(0xffffffffu, v.y, quadBase + 2 + (kWord >> 1));
        lo = (kWord & 1) ? ly : lx;
        hi = (kWord & 1) ? hy : hx;
    };

    for (int block = warp; block < blocks256; block += Warps) {
        const block_q5_K *b0 = w0Base + block;
        const block_q5_K *b1 = w1Base + block;
        const uint32_t h0 = __ldg(reinterpret_cast<const uint32_t *>(b0) + kWord);
        const uint32_t h1 = __ldg(reinterpret_cast<const uint32_t *>(b1) + kWord);
        const uint32_t dm0u = __shfl_sync(0xffffffffu, h0, quadBase + 0);
        const uint32_t s00  = __shfl_sync(0xffffffffu, h0, quadBase + 1);
        const uint32_t s01  = __shfl_sync(0xffffffffu, h0, quadBase + 2);
        const uint32_t s02  = __shfl_sync(0xffffffffu, h0, quadBase + 3);
        const uint32_t dm1u = __shfl_sync(0xffffffffu, h1, quadBase + 0);
        const uint32_t s10  = __shfl_sync(0xffffffffu, h1, quadBase + 1);
        const uint32_t s11  = __shfl_sync(0xffffffffu, h1, quadBase + 2);
        const uint32_t s12  = __shfl_sync(0xffffffffu, h1, quadBase + 3);
        const float2 dm0 = __half22float2(*reinterpret_cast<const half2 *>(&dm0u));
        const float2 dm1 = __half22float2(*reinterpret_cast<const half2 *>(&dm1u));
        uint32_t qh0_lo, qh0_hi, qh1_lo, qh1_hi;
        load32_split(b0->qh, qh0_lo, qh0_hi);
        load32_split(b1->qh, qh1_lo, qh1_hi);

        auto runSub = [&](const mma_int_A_I16K8 &A, const block_q8_1_mmq *yBase, int subQ8,
                          float d0, float m0, float d1, float m1) {
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const block_q8_1_mmq *yBlk = yBase + rt * 8;
                const int *yQs = reinterpret_cast<const int *>(yBlk[row0].qs);
                mma_int_B_J8K8 B;
                B.x[0] = __ldg(yQs + subQ8 * 8 + kWord);
                B.x[1] = __ldg(yQs + subQ8 * 8 + 4 + kWord);
                const float2 ds0 = __half22float2(__ldg(&yBlk[jEven + 0].ds4[subQ8]));
                const float2 ds1 = __half22float2(__ldg(&yBlk[jEven + 1].ds4[subQ8]));
                mma_int_C_I16J8 C;
                C.mma_K8(A, B);
                sum[rt][0] = __fmaf_rn(float(C.x[0]), d0 * ds0.x, __fmaf_rn(-m0, ds0.y, sum[rt][0]));
                sum[rt][1] = __fmaf_rn(float(C.x[1]), d0 * ds1.x, __fmaf_rn(-m0, ds1.y, sum[rt][1]));
                sum[rt][2] = __fmaf_rn(float(C.x[2]), d1 * ds0.x, __fmaf_rn(-m1, ds0.y, sum[rt][2]));
                sum[rt][3] = __fmaf_rn(float(C.x[3]), d1 * ds1.x, __fmaf_rn(-m1, ds1.y, sum[rt][3]));
            }
        };

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t q0_lo, q0_hi, q1_lo, q1_hi;
            load32_split(b0->qs + c * 32, q0_lo, q0_hi);
            load32_split(b1->qs + c * 32, q1_lo, q1_hi);
            const int subE = c * 2;
            const int subO = subE + 1;
            const block_q8_1_mmq *yBase = input + (size_t(block) * 2 + (c >> 1)) * qRowStride;
            float d0, m0, d1, m1;
            q5k_extract_sc_mn(s00, s01, s02, subE, dm0.x, dm0.y, d0, m0);
            q5k_extract_sc_mn(s10, s11, s12, subE, dm1.x, dm1.y, d1, m1);
            mma_int_A_I16K8 A;
            A.x[0] = int((q0_lo & 0x0F0F0F0Fu) | (((qh0_lo >> subE) & 0x01010101u) << 4));
            A.x[2] = int((q0_hi & 0x0F0F0F0Fu) | (((qh0_hi >> subE) & 0x01010101u) << 4));
            A.x[1] = int((q1_lo & 0x0F0F0F0Fu) | (((qh1_lo >> subE) & 0x01010101u) << 4));
            A.x[3] = int((q1_hi & 0x0F0F0F0Fu) | (((qh1_hi >> subE) & 0x01010101u) << 4));
            runSub(A, yBase, (c & 1) * 2, d0, m0, d1, m1);

            q5k_extract_sc_mn(s00, s01, s02, subO, dm0.x, dm0.y, d0, m0);
            q5k_extract_sc_mn(s10, s11, s12, subO, dm1.x, dm1.y, d1, m1);
            A.x[0] = int(((q0_lo >> 4) & 0x0F0F0F0Fu) | (((qh0_lo >> subO) & 0x01010101u) << 4));
            A.x[2] = int(((q0_hi >> 4) & 0x0F0F0F0Fu) | (((qh0_hi >> subO) & 0x01010101u) << 4));
            A.x[1] = int(((q1_lo >> 4) & 0x0F0F0F0Fu) | (((qh1_lo >> subO) & 0x01010101u) << 4));
            A.x[3] = int(((q1_hi >> 4) & 0x0F0F0F0Fu) | (((qh1_hi >> subO) & 0x01010101u) << 4));
            runSub(A, yBase, (c & 1) * 2 + 1, d0, m0, d1, m1);
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            red[warp][rt][j][lane] = sum[rt][j];
    __syncthreads();

    if constexpr (Warps >= 4) {
        if (warp < 4) {
            const int element = warp;
            const int outCol = chanBase + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4 / Warps; ++j) {
            const int element = warp + j * Warps;
            const int outCol = chanBase + Fragment::get_i(element);
            const int jOff = Fragment::get_j(element);
            #pragma unroll
            for (int rt = 0; rt < RowTiles; ++rt) {
                const int r = rt * 8 + jOff;
                if (r < rows) {
                    float tot = red[0][rt][element][lane];
                    #pragma unroll
                    for (int w = 1; w < Warps; ++w) tot += red[w][rt][element][lane];
                    output[size_t(r) * channels + outCol] = mmq_io<OutputType>::from_float(tot);
                }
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

template <typename OutputType>
static void launch_q5_verify_direct_multi(const void *const *weights, const block_q8_1_mmq *input,
                                          OutputType *const *outputs, const int *widths, int jobs,
                                          int blocks256, int rows, int qRowStride, cudaStream_t stream) {
    Q5DirectMultiSpec<OutputType> spec{};
    spec.jobs = jobs;
    spec.w0 = static_cast<const char *>(weights[0]);
    spec.o0 = outputs[0];
    spec.c0 = widths[0];
    spec.t1 = widths[0] / 16;
    if (jobs >= 2) {
        spec.w1 = static_cast<const char *>(weights[1]);
        spec.o1 = outputs[1];
        spec.c1 = widths[1];
        spec.t2 = spec.t1 + widths[1] / 16;
    } else {
        spec.t2 = spec.t1;
    }
    if (jobs >= 3) {
        spec.w2 = static_cast<const char *>(weights[2]);
        spec.o2 = outputs[2];
        spec.c2 = widths[2];
    }
    const int gridX = spec.t2 + ((jobs >= 3) ? (widths[2] / 16) : 0);
    const int rowTiles = (rows + 7) / 8;
    auto dispatch = [&](auto wTag, auto rtTag) {
        constexpr int W = decltype(wTag)::value;
        constexpr int RT = decltype(rtTag)::value;
        q5_verify_direct_multi<OutputType, W, RT><<<dim3(gridX, 1), dim3(32, 1, W), 0, stream>>>(
            spec, input, blocks256, rows, qRowStride);
    };
    auto dispatchTiles = [&](auto wTag) {
        if (rowTiles == 1) dispatch(wTag, std::integral_constant<int, 1>{});
        else if (rowTiles == 2) dispatch(wTag, std::integral_constant<int, 2>{});
        else if (rowTiles == 3) dispatch(wTag, std::integral_constant<int, 3>{});
        else dispatch(wTag, std::integral_constant<int, 4>{});
    };
    if (blocks256 >= 4) dispatchTiles(std::integral_constant<int, 4>{});
    else dispatchTiles(std::integral_constant<int, 2>{});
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
    return rows >= 4 && rows <= 32;
}

template <bool MatchQ8Projection = false, typename InputType, typename OutputType>
static bool matmul_shared(
        const InputType *input, const void *const *weights, OutputType *const *outputs,
        const ggml_type *types, const int *widths, int jobs,
        int rows, int cols, cudaStream_t stream, float *q8ProjectionNorms = nullptr,
        const FastllmCudaGGUFProjectionHooks *hooks = nullptr) {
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
    if constexpr (std::is_same_v<InputType, half> && std::is_same_v<OutputType, half>) {
#ifdef FASTLLM_HAS_GGUF_W8A8_SM120
        if (!MatchQ8Projection && cc == 1200 && GgufW8A8Enabled()) {
            int rawTypes[8];
            if (jobs <= 8) {
                for (int j = 0; j < jobs; ++j) rawTypes[j] = static_cast<int>(types[j]);
                if (TryRunDenseLinearW8A8Sm120(input, weights, outputs, rawTypes, widths, jobs,
                        rows, cols, kMmqBufferBytes, hooks, stream)) {
                    return true;
                }
            }
        }
#endif
        bool allCublasHalf = (!MatchQ8Projection && cc >= 1200 && rows >= 512 &&
            cols >= 128 && (cols % 128) == 0 && !FastllmCudaGraphIsCapturing() &&
            static_cast<size_t>(output_cols) * cols * sizeof(half) <= kMmqBufferBytes);
        for (int j = 0; j < jobs && allCublasHalf; ++j) {
            const bool okQ8 = (types[j] == GGML_TYPE_Q8_0);
            const bool okQ5 = (types[j] == GGML_TYPE_Q5_K && (cols % 256) == 0);
            if ((!okQ8 && !okQ5) || (reinterpret_cast<uintptr_t>(weights[j]) & 3u) != 0u)
                allCublasHalf = false;
        }
        if (allCublasHalf) {
            half *wScratch = nullptr;
            if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&wScratch),
                                     static_cast<size_t>(output_cols) * cols * sizeof(half)) ==
                FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
                cublasHandle_t handle = getFastllmCublasHandle();
                cudaStream_t prevStream = nullptr;
                const bool savedStream = (cublasGetStream(handle, &prevStream) == CUBLAS_STATUS_SUCCESS);
                if (savedStream && prevStream != stream) cublasSetStream(handle, stream);
                const bool hasHooksCublas = hooks && (hooks->preparing || hooks->prepared || hooks->projected);
                if (hasHooksCublas && hooks->preparing) hooks->preparing();
                if (hasHooksCublas && hooks->prepared) hooks->prepared();
                const float alpha = 1.0f, beta = 0.0f;
                bool ok = true;
                for (int j = 0; j < jobs && ok; ++j) {
                    if (types[j] == GGML_TYPE_Q8_0) {
                        const size_t totalChunks = static_cast<size_t>(widths[j]) * (cols / 128);
                        dequant_q8_0_to_half_4blk<<<static_cast<unsigned int>((totalChunks + 7) / 8), 256, 0, stream>>>(
                            weights[j], wScratch, totalChunks);
                    } else {
                        const size_t totalBlocks = static_cast<size_t>(widths[j]) * (cols / 256);
                        dequant_q5_k_to_half<<<static_cast<unsigned int>((totalBlocks + 7) / 8), 256, 0, stream>>>(
                            weights[j], wScratch, totalBlocks);
                    }
                    if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     widths[j], rows, cols,
                                     &alpha, wScratch, CUDA_R_16F, cols,
                                     input, CUDA_R_16F, cols,
                                     &beta, outputs[j], CUDA_R_16F, widths[j],
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                    }
                    if (ok && hasHooksCublas && hooks->projected) hooks->projected(j);
                }
                if (savedStream && prevStream != stream) cublasSetStream(handle, prevStream);
                FastllmCudaFree(wScratch);
                if (ok && cudaGetLastError() == cudaSuccess) return true;
                cudaGetLastError();
            }
        }
    }
    const size_t quantized_guard_count = get_mmq_x_max_host(cc);
    const size_t quantized_row_bytes =
        static_cast<size_t>(padded_cols) / (4 * QK8_1) * sizeof(block_q8_1_mmq);
    // Each scratch buffer is capped separately. Small projections can process
    // more rows per launch; wide projections still split into bounded chunks.
    // The quantizer uses grid.y for rows, whose CUDA limit is 65535.
    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int mmqYHost = get_mmq_y_host(cc);
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;
    size_t quant_max_rows = std::min(size_t(65535),
        (kMmqBufferBytes - quantized_guard_count * sizeof(block_q8_1_mmq)) / quantized_row_bytes);
    if (quant_max_rows == 0) return false;
    if (quant_max_rows >= 128) quant_max_rows = quant_max_rows / 128 * 128;
    const int direct_chunk_rows = static_cast<int>(std::min(static_cast<size_t>(rows), quant_max_rows));
    bool allPrefillDirect = (!MatchQ8Projection && cc >= 1200 && smpbo >= 80 * 1024 && direct_chunk_rows > 64);
    for (int j = 0; j < jobs && allPrefillDirect; ++j) {
        if (types[j] != GGML_TYPE_Q8_0 && types[j] != GGML_TYPE_Q4_K &&
            types[j] != GGML_TYPE_Q5_K && types[j] != GGML_TYPE_Q6_K) {
            allPrefillDirect = false;
            break;
        }
        const int nty = (widths[j] + mmqYHost - 1) / mmqYHost;
        const int ntx = (direct_chunk_rows + 127) / 128;
        const int rem = rows % direct_chunk_rows;
        const int lastNtx = rem > 0 ? (rem + 127) / 128 : ntx;
        if (rem > 0 && rem <= 64) allPrefillDirect = false;
        if (int64_t(nty) * ntx < int64_t(2) * nsm || int64_t(nty) * lastNtx < int64_t(2) * nsm)
            allPrefillDirect = false;
    }
    size_t max_rows = allPrefillDirect ? quant_max_rows : std::min({quant_max_rows,
        kMmqBufferBytes / (static_cast<size_t>(output_cols) * sizeof(float))});
    if (max_rows == 0) return false;
    if (max_rows >= 128) max_rows = max_rows / 128 * 128;
    const int chunk_rows = static_cast<int>(std::min(static_cast<size_t>(rows), max_rows));
    // MMQ always loads a complete row tile. The final tile can therefore read
    // past the last real row in each K block and, for the final K block, past
    // the packed activation payload. ggml reserves one maximum-size tile as a
    // guard region for the same reason. Its values need not be initialized:
    // they belong only to output rows masked by the checked write-back path.
    const bool q6RowsPackedWide = (chunk_rows > 32 && chunk_rows <= 64 && chunk_rows == rows && gNextQ6RepackAllowed);
    bool allQ6Direct = (!MatchQ8Projection && cc >= 1200 && (q6_verify_rows(chunk_rows) || q6RowsPackedWide) &&
        cols >= 256 && (cols % 256) == 0 && q6_verify_direct_supported(device));
    for (int j = 0; j < jobs && allQ6Direct; ++j) {
        if (types[j] != GGML_TYPE_Q6_K || widths[j] <= 0 || (widths[j] % 16) != 0) allQ6Direct = false;
        if (allQ6Direct && q6RowsPackedWide &&
            !GetOrRepackQ6KWeight(device, weights[j], widths[j], cols, gNextQ6RepackAllowed)) {
            allQ6Direct = false;
        }
    }
    bool allQ8Direct = (!MatchQ8Projection && !allQ6Direct && cc >= 800 && chunk_rows == rows &&
        rows >= 1 && rows <= 32 && cols >= 128 && (cols % 128) == 0 && q8_verify_direct_supported(device));
    for (int j = 0; j < jobs && allQ8Direct; ++j) {
        if (types[j] != GGML_TYPE_Q8_0 || widths[j] < 16 || (widths[j] % 16) != 0) allQ8Direct = false;
    }
    bool allQ5Direct = (!MatchQ8Projection && !allQ6Direct && !allQ8Direct && cc >= 800 && chunk_rows == rows &&
        rows >= 1 && rows <= 32 && cols >= 256 && (cols % 256) == 0 && q8_verify_direct_supported(device));
    for (int j = 0; j < jobs && allQ5Direct; ++j) {
        if (types[j] != GGML_TYPE_Q5_K || widths[j] < 16 || (widths[j] % 16) != 0 ||
            (reinterpret_cast<uintptr_t>(weights[j]) & 7u) != 0u) allQ5Direct = false;
    }
    if (allQ6Direct || allQ8Direct || allQ5Direct) allPrefillDirect = false;
    const int qRowStrideChunk = (allQ6Direct || allQ8Direct || allQ5Direct) ? ((chunk_rows + 7) / 8) * 8 : chunk_rows;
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
    if (!allQ6Direct && !allQ8Direct && !allQ5Direct && !allPrefillDirect) {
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
    const bool hasHooks = hooks && (hooks->preparing || hooks->prepared || hooks->projected);
    if (allQ5Direct && chunk_rows == rows) {
        const int blocks256 = cols / 256;
        if (hasHooks && hooks->preparing) hooks->preparing();
        launch_quantize<MatchQ8Projection>(types[0], input, quantized, rows, cols, padded_cols,
            stream, false, qRowStrideChunk);
        if (hasHooks && hooks->prepared) hooks->prepared();
        if (!hasHooks && jobs >= 1 && jobs <= 3) {
            launch_q5_verify_direct_multi(weights, quantized, outputs, widths, jobs,
                blocks256, rows, qRowStrideChunk, stream);
            FastllmCudaFree(quantized);
            return true;
        }
        for (int j = 0; j < jobs; ++j) {
            const void *w1[1] = { weights[j] };
            OutputType *o1[1] = { outputs[j] };
            const int wd1[1] = { widths[j] };
            launch_q5_verify_direct_multi(w1, quantized, o1, wd1, 1,
                blocks256, rows, qRowStrideChunk, stream);
            if (hasHooks && hooks->projected) hooks->projected(j);
        }
        FastllmCudaFree(quantized);
        return true;
    }
    if (allQ8Direct && chunk_rows == rows) {
        const int blocks128 = cols / 128;
        if (hasHooks && hooks->preparing) hooks->preparing();
        launch_quantize<MatchQ8Projection>(types[0], input, quantized, rows, cols, padded_cols,
            stream, false, qRowStrideChunk);
        if (hasHooks && hooks->prepared) hooks->prepared();
        if (!hasHooks && (jobs == 2 || jobs == 3) && blocks128 >= 4) {
            launch_q8_verify_direct_multi(weights, quantized, outputs, widths, jobs,
                blocks128, rows, qRowStrideChunk, stream);
            FastllmCudaFree(quantized);
            return true;
        }
        for (int j = 0; j < jobs; ++j) {
            launch_q8_verify_direct(static_cast<const char *>(weights[j]), quantized,
                outputs[j], blocks128, widths[j], rows, qRowStrideChunk, stream);
            if (hasHooks && hooks->projected) hooks->projected(j);
        }
        FastllmCudaFree(quantized);
        return true;
    }
    if (allQ6Direct && chunk_rows == rows) {
        const int blocks = cols / 256;
        if (hasHooks && hooks->preparing) hooks->preparing();
        launch_quantize<MatchQ8Projection>(types[0], input, quantized, rows, cols, padded_cols,
            stream, smallQ5[0], qRowStrideChunk);
        if (hasHooks && hooks->prepared) hooks->prepared();
        if (!hasHooks && jobs == 3 && blocks > 2) {
            const Q6PackedTile *packed3[3] = {
                GetOrRepackQ6KWeight(device, weights[0], widths[0], cols, gNextQ6RepackAllowed),
                GetOrRepackQ6KWeight(device, weights[1], widths[1], cols, gNextQ6RepackAllowed),
                GetOrRepackQ6KWeight(device, weights[2], widths[2], cols, gNextQ6RepackAllowed),
            };
            if (packed3[0] && packed3[1] && packed3[2]) {
                launch_q6_packed_verify_multi3(packed3, quantized, outputs, widths, blocks,
                    rows, qRowStrideChunk, stream);
                FastllmCudaFree(quantized);
                return true;
            }
        }
        for (int j = 0; j < jobs; ++j) {
            const Q6PackedTile *packed = GetOrRepackQ6KWeight(
                device, weights[j], widths[j], cols, gNextQ6RepackAllowed);
            if (packed) {
                launch_q6_packed_verify(packed, quantized, outputs[j], blocks, widths[j],
                    rows, qRowStrideChunk, stream);
            } else {
                launch_q6_verify_direct(static_cast<const char *>(weights[j]), quantized,
                    outputs[j], blocks, widths[j], rows, qRowStrideChunk, stream);
            }
            if (hasHooks && hooks->projected) hooks->projected(j);
        }
        FastllmCudaFree(quantized);
        return true;
    }

    for (int offset = 0; offset < rows; offset += chunk_rows) {
        const int count = std::min(chunk_rows, rows - offset);
        args.ne11 = count; args.stride11 = count;
        for (int first = 0; first < jobs; ++first) {
            bool already = false;
            for (int j = 0; j < first; ++j) already |= sameQuantizer(first, j);
            if (already) continue;
            const int qStride = allQ6Direct ? ((count + 7) / 8) * 8 : count;
            launch_quantize<MatchQ8Projection>(types[first], input + size_t(offset) * cols,
                quantized, count, cols, padded_cols, stream, smallQ5[first], qStride);
            for (int j = first; j < jobs; ++j) if (sameQuantizer(first, j)) {
                if (!MatchQ8Projection && types[j] == GGML_TYPE_Q6_K && cc >= 1200 &&
                    q6_verify_rows(count) && (qStride % 8) == 0 &&
                    cols >= 256 && (cols % 256) == 0 && widths[j] > 0 && (widths[j] % 16) == 0 &&
                    q6_verify_direct_supported(device)) {
                    launch_q6_verify_direct(static_cast<const char *>(weights[j]), quantized,
                        outputs[j] + size_t(offset) * widths[j], cols / 256, widths[j], count, qStride, stream);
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
    if (hasHooks) {
        if (hooks->preparing) hooks->preparing();
        if (hooks->prepared) hooks->prepared();
        if (hooks->projected) for (int j = 0; j < jobs; ++j) hooks->projected(j);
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

#ifndef USE_ROCM
// Share one grid between Q8_1 packing and the narrow FP16 projections.
// Four K partitions and pairwise reduction match the packed gate kernel.
template<mmq_q8_1_ds_layout Layout>
static __global__ void __launch_bounds__(128) pack_q8_with_gate_pair(
        const half *x, block_q8_1_mmq *packed, const half *b, const half *a, half *bo, half *ao,
        int rows, int stride, int width) {
#if __CUDA_ARCH__ >= 800
    const int packTiles = 4 * stride;
    if (blockIdx.x < packTiles) {
        quantize_mmq_q8_1_tile<Layout, half>(x, packed, 2048, rows, 2048, stride,
                                            blockIdx.x % 4, blockIdx.x / 4);
        return;
    }
    const int gateTiles = width / 4;
    const int tile = (blockIdx.x - packTiles) % gateTiles;
    const int start = (blockIdx.x - packTiles) / gateTiles * 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = start + (lane >> 2);
    const int base = (tile * 8) % width;
    const int k = warp * 512 + (lane & 3) * 8;
    const half *w = tile * 8 < width ? b : a;
    const auto *wp = reinterpret_cast<const uint4 *>(w + (base + (lane >> 2)) * 2048 + k);
    float frag[4] = {};
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
        const uint4 weight = __ldg(wp + 4 * i);
        const int off = k + 32 * i;
        const uint4 lo = r < rows ? __ldg(reinterpret_cast<const uint4 *>(x + r * 2048 + off)) : make_uint4(0,0,0,0);
        const uint4 hi = r + 8 < rows ? __ldg(reinterpret_cast<const uint4 *>(x + (r+8) * 2048 + off)) : make_uint4(0,0,0,0);
        fastllm::mma16816::mma(frag, lo.x, hi.x, lo.y, hi.y, weight.x, weight.y);
        fastllm::mma16816::mma(frag, lo.z, hi.z, lo.w, hi.w, weight.z, weight.w);
    }
    __shared__ __align__(8) float partial[4][128];
    *reinterpret_cast<float2 *>(&partial[warp][lane * 2]) = make_float2(frag[0], frag[1]);
    *reinterpret_cast<float2 *>(&partial[warp][64 + lane * 2]) = make_float2(frag[2], frag[3]);
    __syncthreads();
    const int t = threadIdx.x;
    const int row = start + t / 8;
    if (row < rows) {
        half *out = tile * 8 < width ? bo : ao;
        out[row * width + base + (t & 7)] = __float2half_rn(
            (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]));
    }
#endif
}
#endif

} // namespace fastllm_gguf_mmq

bool FastllmCudaGGUFWithGatePair(const fastllm::Data &input, const fastllm::Data *const *weights,
                                    fastllm::Data *const *outputs) {
#if !defined(USE_ROCM) && defined(FASTLLM_HAS_GGUF_W8A8_SM120)
    using namespace fastllm_gguf_mmq;
    const bool q5 = weights[0]->ggmlType == GGML_TYPE_Q5_K;
    if (FastllmCudaRuntimeArch() != 120 || input.dims.empty() || input.dims.back() != 2048 ||
        input.dataType != fastllm::FLOAT16 || input.Count(0) < 8 * 2048 || input.Count(0) > 32 * 2048 ||
        (!q5 && weights[0]->ggmlType != GGML_TYPE_Q8_0) || weights[1]->ggmlType != weights[0]->ggmlType ||
        ((uintptr_t(weights[0]->cudaData) | uintptr_t(weights[1]->cudaData)) & 7) ||
        weights[0]->forceGGUFFp32Dequant || weights[1]->forceGGUFFp32Dequant ||
        weights[0]->dims[0] % 16 || weights[1]->dims[0] % 16 ||
        weights[2]->dims[0] % 8 || weights[2]->dims != weights[3]->dims ||
        ((uintptr_t(input.cudaData) | uintptr_t(weights[2]->cudaData) | uintptr_t(weights[3]->cudaData)) & 15) ||
        !q8_verify_direct_supported(FastllmCudaGetDevice())) return false;
    const int rows = input.Count(0) / 2048, stride = ((rows + 7) / 8) * 8;
    const int width = weights[2]->dims[0];
    block_q8_1_mmq *packed = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&packed), stride * 16 * sizeof(*packed)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    const void *w[] = {weights[0]->cudaData, weights[1]->cudaData};
    half *out[] = {static_cast<half *>(outputs[0]->cudaData), static_cast<half *>(outputs[1]->cudaData)};
    const int widths[] = {weights[0]->dims[0], weights[1]->dims[0]};
    const int tiles = 4 * stride + (width / 4) * ((rows + 15) / 16);
    auto pack = [&](auto layout) {
        pack_q8_with_gate_pair<decltype(layout)::value><<<tiles, 128, 0, stream>>>(
            static_cast<const half *>(input.cudaData), packed, static_cast<const half *>(weights[2]->cudaData),
            static_cast<const half *>(weights[3]->cudaData), static_cast<half *>(outputs[2]->cudaData),
            static_cast<half *>(outputs[3]->cudaData), rows, stride, width);
    };
    if (q5) {
        pack(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
        launch_q5_verify_direct_multi(w, packed, out, widths, 2, 8, rows, stride, stream);
    } else {
        pack(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
        launch_q8_verify_direct_multi(w, packed, out, widths, 2, 16, rows, stride, stream);
    }
    FastllmCudaFree(packed);
    return true;
#else
    return false;
#endif
}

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
// The source storage may be returned to the CUDA allocator when a model is
// unloaded or moved. Forget every derived view before that address is reused.
void FastllmCudaReleasePackedQ6KWeight(const void *source) {
    using namespace fastllm_gguf_mmq;
    std::vector<std::pair<int, Q6PackedTile *>> retired;
    {
        std::lock_guard<std::mutex> lock(gQ6PackedMu);
        for (auto it = gQ6PackedCache.begin(); it != gQ6PackedCache.end();) {
            if (it->first.src != source) {
                ++it;
                continue;
            }
            retired.emplace_back(it->first.device, it->second);
            it = gQ6PackedCache.erase(it);
        }
    }
    if (!retired.empty()) {
        fastllm::CudaDeviceScope scope;
        for (const auto &entry : retired) {
            FastllmCudaSetDevice(entry.first);
            cudaFree(entry.second);
        }
    }
}

void FastllmCudaSetNextQ6KRepackAllowed(bool allowed) {
    fastllm_gguf_mmq::gNextQ6RepackAllowed = allowed;
}

static bool FastllmCudaGGUFMMQSharedImpl(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
        const FastllmCudaGGUFProjectionHooks *hooks) {
    if (count < 2 || !weights || !outputs) return false;
    std::vector<const void *> w(count);
    std::vector<ggml_type> types(count);
    std::vector<int> widths(count);
    bool allModelWeights = true;
    for (int i = 0; i < count; ++i) {
        if (weights[i]->forceGGUFFp32Dequant) return false;
        allModelWeights &= (weights[i]->isModelWeight && !weights[i]->isFake && !weights[i]->cudaDataBorrowed);
        w[i] = weights[i]->cudaData; types[i] = static_cast<ggml_type>(weights[i]->ggmlType);
        widths[i] = weights[i]->dims[0];
    }
    const int cols = input.dims.back(), rows = input.Count(0) / cols;
    const bool prevAllow = fastllm_gguf_mmq::gNextQ6RepackAllowed;
    fastllm_gguf_mmq::gNextQ6RepackAllowed = allModelWeights;
    struct RestoreGuard { bool &slot; bool prev; ~RestoreGuard() { slot = prev; } } guard{fastllm_gguf_mmq::gNextQ6RepackAllowed, prevAllow};
    auto launch = [&](auto *x) {
        using T = std::remove_pointer_t<decltype(x)>;
        std::vector<T *> y(count);
        for (int i = 0; i < count; ++i) y[i] = static_cast<T *>(outputs[i]->cudaData);
        return fastllm_gguf_mmq::matmul_shared(x, w.data(), y.data(), types.data(), widths.data(),
            count, rows, cols, cudaStreamPerThread, nullptr, hooks);
    };
    if (input.dataType == fastllm::BFLOAT16) return launch(static_cast<__nv_bfloat16 *>(input.cudaData));
    if (input.dataType == fastllm::FLOAT16) return launch(static_cast<half *>(input.cudaData));
    return false;
}

bool FastllmCudaGGUFMMQShared(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count) {
    return FastllmCudaGGUFMMQSharedImpl(input, weights, outputs, count, nullptr);
}

bool FastllmCudaGGUFMMQShared(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
        const FastllmCudaGGUFProjectionHooks &hooks) {
    return FastllmCudaGGUFMMQSharedImpl(input, weights, outputs, count, &hooks);
}
