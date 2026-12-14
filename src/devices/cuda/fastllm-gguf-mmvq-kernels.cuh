#pragma once
#include "fastllm-gguf-mmvq-common.cuh"
#include "fastllm-gguf-mmvq-dispatch.cuh"

template <ggml_type type, int ncols_y, int nwarps, typename OType, int StoreMode = 0>
static __device__ void mul_mat_vec_q(
    const void * __restrict__ vx, const void * __restrict__ vy, OType * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const int outputBlock = -1) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    //int64_t rows_per_cuda_block = ggml_cuda_info().devices[id].cc < CC_RDNA2 ?
    //    ncols_y < 4 ? 1 : 2 : 1;

#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && (defined(RDNA2) || defined(RDNA3))
    constexpr int rows_per_cuda_block = 1;
#else
    // Q5_K/Q6_K reuse decoded weights across input rows. One output row per CTA
    // avoids the register pressure of the two-output-row verifier tile.
    constexpr int rows_per_cuda_block = ((type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K) && ncols_y == 4) || ncols_y < 4 ? 1 : 2;
#endif // defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && !defined(RDNA2) && !defined(RDNA3)

    const     int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(outputBlock < 0 ? blockIdx.x : outputBlock);
    const     int blocks_per_row_x = ncols_x / qk;
    const     int blocks_per_col_y = nrows_y / QK8_1;
    constexpr int blocks_per_iter = vdr * nwarps*WARP_SIZE / qi;

// partial sum for each thread
    float tmp[ncols_y][rows_per_cuda_block] = {0.0f};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        if constexpr (type == GGML_TYPE_Q5_K && ncols_y >= 2) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if (row0 + i < nrows_x) {
                    const FastllmQ5MmvqFragment fragment(
                        ((const block_q5_K *)vx)[(row0 + i) * blocks_per_row_x + kbx], kqs);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j)
                        tmp[j][i] += fragment.Dot(&y[j * blocks_per_col_y + kby], kqs);
                }
            }
        } else if constexpr (type == GGML_TYPE_Q8_0 && ncols_y >= 2) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if (row0 + i < nrows_x) {
                    const auto &weight = static_cast<const block_q8_0 *>(vx)[(row0+i)*blocks_per_row_x+kbx];
                    const float scale = __half2float(weight.d);
                    int packed[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                    for (int k = 0; k < VDR_Q8_0_Q8_1_MMVQ; ++k)
                        packed[k] = get_int_b2(weight.qs, kqs+k);
#pragma unroll
                    for (int j = 0; j < ncols_y; ++j) {
                        const auto &activation = y[j*blocks_per_col_y+kby];
                        int values[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                        for (int k = 0; k < VDR_Q8_0_Q8_1_MMVQ; ++k)
                            values[k] = get_int_b4(activation.qs, kqs+k);
                        tmp[j][i] += vec_dot_q8_0_q8_1_impl<float,VDR_Q8_0_Q8_1_MMVQ>(
                            packed, values, scale, __low2float(activation.ds));
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q6_K && ncols_y >= 2 && ncols_y <= 4) {
            const FastllmQ6MmvqFragment fragment(
                ((const block_q6_K *)vx)[row0 * blocks_per_row_x + kbx], kqs);
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
                tmp[j][0] += fragment.Dot(&y[j * blocks_per_col_y + kby], kqs);
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    // The final two-row tile may contain only one weight row.
                    // Mask the read as well as the output store below.
                    if (rows_per_cuda_block == 1 || row0 + i < nrows_x) {
                        tmp[j][i] += vec_dot_q_cuda(vx, &y[j*blocks_per_col_y + kby], (row0 + i)*blocks_per_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_y][rows_per_cuda_block][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum(tmp[j][i]);
        }

        if (threadIdx.x < rows_per_cuda_block &&
            (rows_per_cuda_block == 1 || (row0 + threadIdx.x < nrows_x && row0 + threadIdx.x < nrows_dst))) {
            FastllmGgufStore<StoreMode>(dst + j*nrows_dst + row0 + threadIdx.x, tmp[j][threadIdx.x]);
        }
    }
}

template <ggml_type type, int ncols_y, int nwarps, typename OType, int StoreMode = 0>
#if !defined(USE_ROCM)
__launch_bounds__(nwarps * WARP_SIZE, ((type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K) && ncols_y >= 2 && ncols_y <= 4 ? 4 : 1))
#endif
static __global__ void mul_mat_vec_q(
    const void * __restrict__ vx, const void * __restrict__ vy, OType * __restrict__ dst, const char * __restrict__ ids_data,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0) {
    int i2 = blockIdx.y;
    char * cdst = (char *)dst + i2*nb2;
    int i02 = ids_data ? *(const int *)(ids_data + i2*ids_nb0) : i2;
    if (i02 < 0) {
        // We clear the buffer via cudaMemset instead
//#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && (defined(RDNA2) || defined(RDNA3))
//        constexpr int rows_per_cuda_block = 1;
//#else
//        constexpr int rows_per_cuda_block = ncols_y == 1 ? 1 : 2;
//#endif // defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__) && !defined(RDNA2) && !defined(RDNA3)
//        const int row0 = rows_per_cuda_block*blockIdx.x;
//        if (threadIdx.y == 0) {
//            dst = (float *)cdst;
//            for (int j = 0; j < ncols_y; ++j) {
//                if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || row0 + threadIdx.x < nrows_dst)) {
//                    dst[j*nrows_dst + row0 + threadIdx.x] = 0;
//                }
//            }
//        }
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const char * cx = (const char *)vx + i02*nb02;
    const char * cy = (const char *)vy + i2*nb12;
    mul_mat_vec_q<type, ncols_y, nwarps, OType, StoreMode>(cx, cy, (OType *)cdst, ncols_x, nrows_x, nrows_y, nrows_dst);
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <ggml_type type, int nwarps, typename OType, int StoreMode = 0>
static void mul_mat_vec_q_cuda_T(
    const void * vx, const void * vy, OType * dst, const char * ids_data,
    const int ncols_x, const int nrows_x, const int nrows_y, const int ncols_y, const int nrows_dst,
    const int ne2, const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0, cudaStream_t stream) {

    assert(ncols_x % ggml_blck_size(type) == 0);
    assert(ncols_y <= MMVQ_MAX_BATCH_SIZE);

    const int64_t rows_per_cuda_block = ((type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K) && ncols_y == 4) || ncols_y < 4 ? 1 : 2;
    const int64_t nblocks = (nrows_x + rows_per_cuda_block - 1) / rows_per_cuda_block;
    const dim3 block_nums(nblocks, ne2, 1);
    const dim3 block_dims(WARP_SIZE, nwarps, 1);

#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if constexpr (nwarps == 4 && StoreMode == 0 && type == GGML_TYPE_Q6_K && std::is_same_v<OType, float>) {
        // Consecutive draft steps stream the same vocabulary matrix. Hint only
        // this launch, leaving the stream policy and the device L2 limit intact.
        if (ncols_y == 1 && ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            ncols_x == 2048 && nrows_y == 2048 && nrows_x >= 32768 && FastllmCudaRuntimeArch() == 120) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeAccessPolicyWindow;
            auto &window = attr.val.accessPolicyWindow;
            window.base_ptr = const_cast<void *>(vx);
            // Bound the hint even when the vocabulary is much larger than L2.
            window.num_bytes = 16 * 1024 * 1024;
            window.hitRatio = 1.f;
            window.hitProp = cudaAccessPropertyPersisting;
            window.missProp = cudaAccessPropertyNormal;
            cudaLaunchConfig_t config{};
            config.gridDim = block_nums;
            config.blockDim = block_dims;
            config.stream = stream;
            config.attrs = &attr;
            config.numAttrs = 1;
            using Kernel = void (*)(const void *, const void *, OType *, const char *,
                                    int, int, int, int, uint64_t, uint64_t, uint64_t, int64_t);
            Kernel kernel = mul_mat_vec_q<type, 1, nwarps, OType, StoreMode>;
            const auto status = cudaLaunchKernelEx(&config, kernel, vx, vy, dst, ids_data, ncols_x,
                                                   nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotSupported && status != cudaErrorInvalidValue) {
                checkCudaErrors("launch Q6_K vocabulary projection", status);
                return;
            }
            // Unsupported cache hints fall through to the ordinary launch.
            cudaGetLastError();
        }
    }
#endif
    switch (ncols_y) {
        case 1:
            mul_mat_vec_q<type, 1, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 2:
            mul_mat_vec_q<type, 2, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 3:
            mul_mat_vec_q<type, 3, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 4:
            mul_mat_vec_q<type, 4, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 5:
            mul_mat_vec_q<type, 5, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 6:
            mul_mat_vec_q<type, 6, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 7:
            mul_mat_vec_q<type, 7, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        case 8:
            mul_mat_vec_q<type, 8, nwarps, OType, StoreMode><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, nrows_dst, nb02, nb12, nb2, ids_nb0);
            break;
        default:
            printf("fatal error: ncols_y = %d exceeds MMVQ_MAX_BATCH_SIZE\n", ncols_y);
            exit(0);
            break;
    }
}

#if !defined(USE_ROCM)
#include "fastllm-gguf-iq3-gemv.cuh"
#include "fastllm-gguf-q3-k-gemv.cuh"
#include "fastllm-gguf-q4-k-gemv.cuh"
#include "fastllm-gguf-small-mmvq.cuh"
#include "fastllm-gguf-mmvq-sm75.cuh"
#endif

// Pack independent outputs into one CTA while retaining the legacy dot-product
// order. Exact batches use four virtual warp groups; ordinary B5-B8 uses one.
template <ggml_type type, typename Output, int Inputs = 1, int StoreMode = 0,
          int ReductionWarps = 4, int FixedK = 0>
static __device__ __forceinline__ void FastllmGgufMmvqWarpTile(
        const void * __restrict__ weights, const block_q8_1 * __restrict__ input,
        Output * __restrict__ output, int columns, int rows, int inputStride, int outputStride, int blockOffset) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    static_assert(ReductionWarps == 1 || ReductionWarps == 4, "invalid reduction width");
    constexpr int blocksPerIter = vdr * ReductionWarps * WARP_SIZE / qi;
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(type);
    static_assert(FixedK % qk == 0, "fixed width must contain whole quantization blocks");
    const int blocksPerRow = (FixedK ? FixedK : columns) / qk;
    const int row = blockOffset * 4 + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) return;
    float partial[Inputs][ReductionWarps] = {};
#pragma unroll
    for (int warp = 0; warp < ReductionWarps; ++warp) {
        const int tid = warp * WARP_SIZE + lane;
        const int qs = vdr * (tid % (qi / vdr));
        for (int block = tid / (qi / vdr); block < blocksPerRow; block += blocksPerIter) {
            if constexpr (Inputs == 1) {
                partial[0][warp] += dot(weights, input + block * (qk / QK8_1),
                    row * blocksPerRow + block, qs);
            } else if constexpr (type == GGML_TYPE_Q5_K) {
                const FastllmQ5MmvqFragment fragment(
                    static_cast<const block_q5_K *>(weights)[row * blocksPerRow + block], qs);
#pragma unroll
                for (int j = 0; j < Inputs; ++j)
                    partial[j][warp] += fragment.Dot(
                        input + j * (inputStride / QK8_1) + block * (qk / QK8_1), qs);
            } else {
                const FastllmQ6MmvqFragment fragment(
                    static_cast<const block_q6_K *>(weights)[row * blocksPerRow + block], qs);
#pragma unroll
                for (int j = 0; j < Inputs; ++j)
                    partial[j][warp] += fragment.Dot(
                        input + j * (inputStride / QK8_1) + block * (qk / QK8_1), qs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Inputs; ++j) {
        float sum = partial[j][0];
#pragma unroll
        for (int warp = 1; warp < ReductionWarps; ++warp) sum += partial[j][warp];
        sum = warp_reduce_sum(sum);
        if (lane == 0) FastllmGgufStore<StoreMode>(output + j * outputStride + row, sum);
    }
}

template <ggml_type type, typename Output, int Inputs = 1, int StoreMode = 0,
          int ReductionWarps = 4, int FixedK = 0>
static __global__ void FastllmGgufMmvqWarpRows(
        const void * __restrict__ weights, const block_q8_1 * __restrict__ input,
        Output * __restrict__ output, int columns, int rows, int inputStride, int outputStride) {
    FastllmGgufMmvqWarpTile<type, Output, Inputs, StoreMode, ReductionWarps, FixedK>(
        weights, input, output, columns, rows, inputStride, outputStride, blockIdx.x);
}

template <ggml_type type, typename OType, int StoreMode>
void mul_mat_vec_q_cuda(
    const void * vx, const void * vy, OType * dst, const char * ids_data,
    const int ncols_x, const int nrows_x, const int nrows_y, const int ncols_y, const int nrows_dst,
    const int ne2, const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0,
    cudaStream_t stream) {
#if !defined(USE_ROCM)
    if constexpr (StoreMode == 0 && (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
                  (std::is_same_v<OType, half> || std::is_same_v<OType, float>)) {
        // Four tiles amortize activation reads on large Q6_K vocabulary heads.
        // Narrow projection matrices need more independent CTAs.
        const bool head = type == GGML_TYPE_Q6_K && ncols_x == 2048 && nrows_y == 2048 &&
                          nrows_x >= 32768 && nrows_x % 128 == 0;
        if (ncols_y >= (head ? 4 : 5) && ncols_y <= 8 && ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            nrows_x >= 2048 && nrows_x % 32 == 0 && (ncols_x == 2048 || ncols_x == 4096) &&
            ncols_y >= fastllm::FastllmCudaGetLinearExactBatchThreshold() && FastllmCudaRuntimeArch() == 75) {
            using namespace fastllm_gguf_sm75;
            if constexpr (type == GGML_TYPE_Q6_K) {
                if (head && Launch<type, OType, 4>(vx, vy, dst, ncols_x, nrows_x, nrows_y, nrows_dst, ncols_y, stream)) return;
            }
            const bool wide = nrows_x >= 8192 && nrows_x % 64 == 0;
            if (wide ? Launch<type, OType, 2>(vx, vy, dst, ncols_x, nrows_x, nrows_y, nrows_dst, ncols_y, stream)
                     : Launch<type, OType, 1>(vx, vy, dst, ncols_x, nrows_x, nrows_y, nrows_dst, ncols_y, stream)) return;
        }
    }
    if constexpr (StoreMode == 0 && type == GGML_TYPE_Q4_K) {
        if (ncols_y == 1 && ne2 == 1 && ids_data == nullptr && nrows_dst >= nrows_x &&
            fastllm_gguf_q4_k::Supports(vx, vy, ncols_x, nrows_x)) {
            fastllm_gguf_q4_k::Launch(vx, static_cast<const block_q8_1 *>(vy), dst,
                                     ncols_x, nrows_x, stream);
            return;
        }
    }
    // For K=2048 the eight blocks fit in a fixed loop. One warp per output
    // reuses the unpacked weights across tokens in the original four-way sum order.
    if constexpr (StoreMode == 0 && ((type == GGML_TYPE_Q5_K && std::is_same_v<OType, half>) ||
                                     (type == GGML_TYPE_Q6_K && std::is_same_v<OType, float>))) {
        const bool shortBatch = type == GGML_TYPE_Q5_K ? ncols_y == 4 && nrows_x >= 4096
                                                       : (ncols_y == 2 || ncols_y == 3) && nrows_x >= 32768;
        if (shortBatch && ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            ncols_x == 2048 && nrows_y == 2048 && FastllmCudaRuntimeArch() == 120) {
            auto launch = [&](auto batch) {
                FastllmGgufMmvqWarpRows<type, OType, decltype(batch)::value, 0, 4, 2048>
                    <<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                        vx, static_cast<const block_q8_1 *>(vy), dst, 2048, nrows_x, 2048, nrows_dst);
            };
            if constexpr (type == GGML_TYPE_Q5_K) launch(std::integral_constant<int, 4>{});
            else if (ncols_y == 2) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 3>{});
            return;
        }
    }
    if constexpr (StoreMode == 0 && type == GGML_TYPE_Q5_K) {
        // Pack four output channels per CTA. Preserve the original one-warp
        // reduction for ordinary B5-B8, and four-warp reduction for B2-B4 or
        // an explicitly requested exact batch.
        // Wider K and small output matrices retain the existing kernel.
        if (ncols_y >= 2 && ncols_y <= 8 &&
            ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            ncols_x >= 1280 && ncols_x <= 2560 && nrows_x >= 2048 &&
            FastllmCudaRuntimeArch() == 75) {
#define Q5_WARP_LAUNCH(B, W) \
            FastllmGgufMmvqWarpRows<type, OType, B, 0, W><<<(nrows_x + 3) / 4, 128, 0, stream>>>( \
                vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst)
#define Q5_WARP_ROWS(B) case B: { \
            if constexpr (B > 4) { \
                if (B >= fastllm::FastllmCudaGetLinearExactBatchThreshold()) { \
                    Q5_WARP_LAUNCH(B, 1); break; \
                } \
            } \
            Q5_WARP_LAUNCH(B, 4); break; }
            switch (ncols_y) {
                Q5_WARP_ROWS(2); Q5_WARP_ROWS(3); Q5_WARP_ROWS(4);
                Q5_WARP_ROWS(5); Q5_WARP_ROWS(6); Q5_WARP_ROWS(7); Q5_WARP_ROWS(8);
            }
#undef Q5_WARP_ROWS
#undef Q5_WARP_LAUNCH
            return;
        }
    }
    if constexpr (StoreMode == 0 && (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)) {
        if ((ncols_y == 1 || (type == GGML_TYPE_Q6_K && ncols_y >= 2 && ncols_y <= 4)) &&
            ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            ncols_x == 2560 && nrows_x >= (type == GGML_TYPE_Q5_K ? 2048 : 32768)) {
            if (FastllmCudaRuntimeArch() == 75) {
                if (ncols_y == 1) {
                    FastllmGgufMmvqWarpRows<type, OType, 1><<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                        vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst);
                } else if constexpr (type == GGML_TYPE_Q6_K) {
                    switch (ncols_y) {
                        case 2: FastllmGgufMmvqWarpRows<type, OType, 2><<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                            vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst); break;
                        case 3: FastllmGgufMmvqWarpRows<type, OType, 3><<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                            vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst); break;
                        case 4: FastllmGgufMmvqWarpRows<type, OType, 4><<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                            vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst); break;
                    }
                }
                return;
            }
        }
    }
    if constexpr (type == GGML_TYPE_Q4_K) {
        // Short Q4_K projections (notably V4.1 wq_b) benefit from packing
        // four rows into a CTA. Long K retains the parallel four-warp path.
        if (ncols_y == 1 && ne2 == 1 && !ids_data && nrows_dst >= nrows_x &&
            nrows_y >= ncols_x && nrows_x >= 1024 && (ncols_x == 1280 || ncols_x == 2304) &&
            FastllmCudaRuntimeArch() == 75) {
            FastllmGgufMmvqWarpRows<type, OType, 1, StoreMode><<<(nrows_x + 3) / 4, 128, 0, stream>>>(
                vx, static_cast<const block_q8_1 *>(vy), dst, ncols_x, nrows_x, nrows_y, nrows_dst);
            return;
        }
    }
    if constexpr (type == GGML_TYPE_Q3_K) {
        if (ncols_y == 1 && ne2 == 1 && ids_data == nullptr && nrows_dst >= nrows_x &&
            fastllm_gguf_q3_k::Supports(vy, ncols_x, nrows_x)) {
            fastllm_gguf_q3_k::Launch(vx, static_cast<const block_q8_1 *>(vy), dst,
                                      ncols_x, nrows_x, stream);
            return;
        }
    }
    if constexpr (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS) {
        if (ncols_y == 1 && ne2 == 1 && ids_data == nullptr &&
            fastllm_gguf_iq3::Supports(vy, ncols_x, nrows_x)) {
            fastllm_gguf_iq3::Launch<type, false, OType, StoreMode>(
                vx, nullptr, (const block_q8_1 *)vy, dst, ncols_x, nrows_x, stream);
            return;
        }
    }
    if constexpr (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q2_K) {
        if (ncols_y >= 2 && ncols_y <= 8 && ne2 == 1 && ids_data == nullptr &&
            fastllm_gguf_small_mmvq::Supports(vy, ncols_x, nrows_x, nrows_y, nrows_dst)) {
            fastllm_gguf_small_mmvq::LaunchBatch<type, OType, StoreMode>(
                vx, (const block_q8_1 *)vy, dst, ncols_x, nrows_x,
                ncols_y, nrows_y, nrows_dst, stream);
            return;
        }
    }
#endif
    // Up to four input rows benefit from four-way K reduction. B5-B8 has
    // twice the live accumulator state after packing two output rows per
    // block, so a single warp preserves occupancy. Batched expert slices
    // also use one warp to avoid multiplying register pressure by ne2.
    // MTP verification retains decode's reduction order even at B5-B8.
    const bool exactBatch = ncols_y < fastllm::FastllmCudaGetLinearExactBatchThreshold();
    if (ne2 < 2 && (ncols_y <= 4 || exactBatch)) {
        mul_mat_vec_q_cuda_T<type, 4, OType, StoreMode>(
            vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, ncols_y,
            nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
    } else {
        mul_mat_vec_q_cuda_T<type, 1, OType, StoreMode>(
            vx, vy, dst, ids_data, ncols_x, nrows_x, nrows_y, ncols_y,
            nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
    }
}



// One flat grid for independent projections. Descriptors live in kernel
// arguments, so capture/replay needs neither pointer uploads nor packed weights.
// The dot products and their accumulation order are the ordinary MMVQ body.
template <ggml_type Type, int Tokens, int Warps, typename Output>
__global__ __launch_bounds__(Warps * WARP_SIZE,
    (Type == GGML_TYPE_Q5_K || Type == GGML_TYPE_Q6_K) && Tokens >= 2 && Tokens <= 4 ? 4 : 1)
void FastllmGgufSharedMmvqKernel(
        FastllmGgufSharedMmvqBatch batch, const void *input, int columns) {
    int job = 0, first = 0;
    while (blockIdx.x >= batch.jobs[job].blockEnd) first = batch.jobs[job++].blockEnd;
    const auto &p = batch.jobs[job];
    mul_mat_vec_q<Type, Tokens, Warps, Output, 0>(p.weight, input,
        static_cast<Output *>(p.output), columns, p.rows, columns, p.rows, blockIdx.x - first);
}

template <ggml_type Type, int Tokens, typename Output>
static void FastllmLaunchSharedMmvq(FastllmGgufSharedMmvqBatch batch,
        const void *input, int columns, cudaStream_t stream) {
    constexpr int tile = ((Type == GGML_TYPE_Q5_K || Type == GGML_TYPE_Q6_K) && Tokens == 4) || Tokens < 4 ? 1 : 2;
    int blocks = 0;
    for (int i = 0; i < batch.count; ++i) {
        blocks += (batch.jobs[i].rows + tile - 1) / tile;
        batch.jobs[i].blockEnd = blocks;
    }
    // Keep the exact-batch policy used by separate projections.
    if (Tokens <= 4 || Tokens < fastllm::FastllmCudaGetLinearExactBatchThreshold())
        FastllmGgufSharedMmvqKernel<Type, Tokens, 4, Output><<<blocks, dim3(WARP_SIZE, 4), 0, stream>>>(batch, input, columns);
    else
        FastllmGgufSharedMmvqKernel<Type, Tokens, 1, Output><<<blocks, dim3(WARP_SIZE, 1), 0, stream>>>(batch, input, columns);
}

template <ggml_type Type, typename Output>
bool FastllmGgufSharedMmvq(const FastllmGgufSharedMmvqBatch &batch,
        const void *input, int columns, int tokens, cudaStream_t stream) {
#if defined(USE_ROCM)
    // Keep the existing HIP layout/reduction dispatch until validated there.
    return false;
#else
    if (batch.count < 2 || batch.count > FastllmGgufMaxSharedJobs || tokens < 1 || tokens > 8)
        return false;
    // Large Q5/Q6 projections on Turing retain their specialized kernels.
    if constexpr (Type == GGML_TYPE_Q5_K || Type == GGML_TYPE_Q6_K) {
        if (FastllmCudaRuntimeArch() == 75) {
            for (int i = 0; i < batch.count; ++i) {
                const int rows = batch.jobs[i].rows;
                if constexpr (Type == GGML_TYPE_Q5_K) {
                    if (rows >= 2048 && ((tokens == 1 && columns == 2560) ||
                        (tokens >= 2 && columns >= 1280 && columns <= 2560))) return false;
                } else if (rows >= 32768 && columns == 2560 && tokens <= 4) return false;
            }
        }
    }
#define SHARED_ROWS(N) case N: FastllmLaunchSharedMmvq<Type, N, Output>(batch, input, columns, stream); break
    switch (tokens) {
        SHARED_ROWS(1); SHARED_ROWS(2); SHARED_ROWS(3); SHARED_ROWS(4);
        SHARED_ROWS(5); SHARED_ROWS(6); SHARED_ROWS(7); SHARED_ROWS(8);
    }
#undef SHARED_ROWS
    return true;
#endif
}

#define FASTLLM_INSTANTIATE_SHARED_MMVQ(TYPE) \
    template bool FastllmGgufSharedMmvq<TYPE, half>(const FastllmGgufSharedMmvqBatch &, const void *, int, int, cudaStream_t); \
    template bool FastllmGgufSharedMmvq<TYPE, __nv_bfloat16>(const FastllmGgufSharedMmvqBatch &, const void *, int, int, cudaStream_t);

#define FASTLLM_INSTANTIATE_MMVQ(TYPE, OUTPUT, STORE) \
    template void mul_mat_vec_q_cuda<TYPE, OUTPUT, STORE>( \
        const void *, const void *, OUTPUT *, const char *, \
        int, int, int, int, int, int, uint64_t, uint64_t, uint64_t, int64_t, cudaStream_t);

#define FASTLLM_INSTANTIATE_MMVQ_OUTPUTS(TYPE) \
    FASTLLM_INSTANTIATE_MMVQ(TYPE, float, 0) \
    FASTLLM_INSTANTIATE_MMVQ(TYPE, half, 0) \
    FASTLLM_INSTANTIATE_MMVQ(TYPE, __nv_bfloat16, 0)

#define FASTLLM_INSTANTIATE_MMVQ_STORES(TYPE) \
    FASTLLM_INSTANTIATE_MMVQ(TYPE, half, 1) \
    FASTLLM_INSTANTIATE_MMVQ(TYPE, half, 2)
