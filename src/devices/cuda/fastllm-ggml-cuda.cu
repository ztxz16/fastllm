#include "utils/qwen38_hybrid.h"
#include "fastllm-cuda-gguf-projections.h"
#include "fastllm-cuda-gguf-planar.h"
#include "fastllm-cuda-gguf-linear-add.h"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "fastllm-gguf-store.cuh"
//
// Created by huangyuyang on 8/6/25.
//
// This is the code compatible with GGUF in Fastllm
// Most code copy from
// https://github.com/ggml-org/llama.cpp
// https://github.com/ikawrakow/ik_llama.cpp

#include <cassert>
#include <set>
#include <cstdlib>
#include <string>
#include <map>
#include <memory>
#include <mutex>

#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include <cuda_bf16.h>

#include "fastllm-gguf-mmvq-common.cuh"
#include "fastllm-gguf-mmvq-dispatch.cuh"
#include "fastllm-gguf-dequant.cuh"
#if !defined(USE_ROCM)
#include "fastllm-gguf-iq3-gemv.cuh"
#include "fastllm-gguf-soa-sm75.cuh"
#include "sm75-weight-layout.cuh"
#include "sm75-weight-transfer.cuh"
#include "models/qwen4-kernel-image.cuh"
#include "moe/fastllm-moe-gguf-q8.cuh"
#endif

#define CUDA_QUANTIZE_BLOCK_SIZE     256

template <typename T, bool Permuted = false, bool Grouped = false, bool Planar = false>
static __global__ void quantize_q8_1(const T * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded, int keyHeads = 0, int groups = 0, int headDim = 0, int groupRows = 1, void *planar = nullptr) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (ix0 >= kx0_padded) {
        return;
    }

    const int64_t ix1 = blockIdx.y;

    const int64_t i_padded = ix1*kx0_padded + ix0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib = i_padded / QK8_1; // block index
    const int64_t iqs = i_padded % QK8_1; // quant index

    int64_t source = ix0;
    if constexpr (Permuted) {
        const int head = ix0 / headDim;
        source = ((head % keyHeads) * groups + head / keyHeads) * headDim + ix0 % headDim;
    }
    // Grouped WoA reads token-major input and writes group-major Q8 rows.
    // This removes the separate activation transpose before batched GEMV.
    const int64_t sourceRow = Grouped ? (ix1 % groupRows)*groups + ix1/groupRows : ix1;
    const float xi = ix0 < kx ? (float)x[sourceRow*kx + source] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max(amax);
    sum = warp_reduce_sum(sum);

    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    // One read/reduction prepares both layouts when parallel projections use
    // different MMVQ families. The packed Q8 representation stays unchanged.
    if constexpr (Planar) {
        auto *qs = static_cast<int8_t *>(planar);
        auto *ds = reinterpret_cast<half2 *>(qs + int64_t(gridDim.y) * kx0_padded);
        auto *sums = reinterpret_cast<short2 *>(ds + int64_t(gridDim.y) * kx0_padded / QK8_1);
        qs[i_padded] = q;
        int partial = q;
#pragma unroll
        for (int mask = 8; mask; mask >>= 1)
            partial += __shfl_xor_sync(0xffffffff, partial, mask);
        const int hi = __shfl_sync(0xffffffff, partial, 16);
        if (iqs == 0) {
            ds[ib] = __floats2half2_rn(d, sum);
            sums[ib] = make_short2(partial, hi);
        }
    }

    if (iqs > 0) {
        return;
    }

    reinterpret_cast<half&>(y[ib].ds.x) = d;
    reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

template <typename T>
void quantize_row_q8_1_cuda(
    const T * x, void * vy, const int64_t kx0, const int64_t kx1, const int64_t channels,
    const int64_t kx0_padded, const ggml_type type_x, cudaStream_t stream) {

    assert(kx0_padded % QK8_1 == 0);

    const int64_t block_num_x = (kx0_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, kx1*channels, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded);
}

bool FastllmCudaGGUFGroupedGemv(const fastllm::Data &input, fastllm::Data &weight,
        int groups, int rows, fastllm::Data &output) {
    using namespace fastllm;
    if (input.dims.size() != 4 || input.dims[0] <= 0 || input.dims[1] <= 0 ||
        int64_t(input.dims[0])*input.dims[1] > 2 * MMVQ_MAX_BATCH_SIZE ||
        int64_t(input.dims[0])*input.dims[1]*groups > 65535 ||
        groups <= 0 || rows <= 0 || input.dims[2] % groups ||
        weight.dataType != DATA_GGUF_FORMAT || weight.ggmlType != GGML_TYPE_Q5_K ||
        !input.cudaData || !weight.cudaData ||
        (input.dataType != FLOAT32 && input.dataType != FLOAT16 && input.dataType != BFLOAT16)) return false;
    const int columns = input.dims[2] / groups * input.dims[3];
    const int tokens = input.dims[0] * input.dims[1];
    if (columns <= 0 || columns % 256 ||
        weight.Count(0) != size_t(groups) * rows * ggml_row_size(GGML_TYPE_Q5_K, columns)) return false;
    // Keep specialized single-GEMV shapes on their existing path.
    if (columns == 2560 && rows >= 2048) return false;
    const int padded = (columns + 511) / 512 * 512;
    auto *q8 = static_cast<block_q8_1 *>(FastllmCudaMalloc(
        size_t(groups) * tokens * padded / QK8_1 * sizeof(block_q8_1)));
    output.dataType = input.dataType; output.UpdateUnitSize();
    output.Resize({input.dims[0], input.dims[1], groups * rows});
    output.dataDevice = CUDA; output.dataDeviceIds = input.dataDeviceIds;
    output.Allocate(false);
    const auto stream = cudaStreamPerThread;
    const dim3 blocks((padded+CUDA_QUANTIZE_BLOCK_SIZE-1)/CUDA_QUANTIZE_BLOCK_SIZE, groups*tokens);
#define GROUP_QUANT(T) quantize_q8_1<T, false, true><<<blocks, CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>( \
    static_cast<const T *>(input.cudaData), q8, columns, padded, 0, groups, 0, tokens)
    if (input.dataType == FLOAT32) { GROUP_QUANT(float); }
    else if (input.dataType == FLOAT16) { GROUP_QUANT(half); }
    else { GROUP_QUANT(__nv_bfloat16); }
#undef GROUP_QUANT
    FastllmGgufQ5KGroupedGemv(weight.cudaData, q8, output.cudaData, input.dataType,
        groups, columns, rows, padded, tokens, stream);
    checkCudaErrors("GGUF grouped WoA", cudaGetLastError());
    if (!FastllmCudaFreeAfterCurrentThreadStream(q8)) FastllmCudaFree(q8);
    return true;
}

bool get_has_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K   : return true;
        case GGML_TYPE_Q3_K   : return true;
        case GGML_TYPE_IQ3_XXS: return true;
        case GGML_TYPE_IQ3_S  : return true;
        case GGML_TYPE_Q4_K   : return true;
        case GGML_TYPE_IQ4_NL : return true;
        case GGML_TYPE_IQ4_XS : return true;
        case GGML_TYPE_Q5_0   : return true;
        case GGML_TYPE_Q5_1   : return true;
        case GGML_TYPE_Q5_K   : return true;
        case GGML_TYPE_Q6_K   : return true;
        case GGML_TYPE_Q8_0   : return true;
        default               : return false;
    }
}

// Only ordinary, block-aligned 2..8-row verification may bypass the model's
// dequant safety flag. Extended MMVQ must still succeed before fallback is
// skipped; unsupported types/layouts and larger prefill retain that fallback.
static bool FastllmGGUFSmallMmvqShape(ggml_type type, int n, int m, int k) {
    const int blockSize = ggml_blck_size(type);
    return n >= 2 && n <= MMVQ_MAX_BATCH_SIZE && m > 0 && k > 0 &&
           blockSize > 0 && m % blockSize == 0 && m % QK8_1 == 0;
}

struct ggml_backend_cuda_context {

};

template <typename OType>
static void ggml_cuda_op_mul_mat_vec_q_impl(ggml_backend_cuda_context & ctx, ggml_type type,
        const int64_t ne00, const int64_t ne0, const int64_t ne2,
        const int64_t nb02, const int64_t nb12, const int64_t nb2, const int64_t ids_nb0,
        const char * src0_dd_i, const char * src1_ddq_i, OType * dst_dd_i, const char * ids_data,
        const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
        const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t row_diff = row_high - row_low;

    /*
    int id = ggml_cuda_get_device();
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;
    */
    const int64_t nrows_dst = true ? ne0 : row_diff;

    switch (type) {
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q2_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q3_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ3_XXS, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ3_S, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q4_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ4_NL, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ4_XS, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_0, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_1, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q6_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_cuda<GGML_TYPE_Q8_0, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        default:
            printf("Error: unsupport cuda linear type %s\n", ggml_type_name(type));
            exit(0);
            break;
    }
}

/*
void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    assert(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, 1, 0, 0, 0, 0,
        src0_dd_i, src1_ddq_i, dst_dd_i, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, stream);

    GGML_UNUSED(src1_ddf_i);
}
*/

namespace {
// Eager dequantization and its GEMM consume the same buffer in stream order.
// Returning each shape to the event-aware general pool can leave many pending
// buffers behind a long prefill. Keep one bounded arena per device instead.
// Captures retain their existing private allocations: replay bypasses this
// host lease, so sharing an arena with a captured node would be unsafe.
struct GgufPrefillArena {
    std::mutex mutex;
    int device = -1;
    void *data = nullptr;
    cudaEvent_t ready = nullptr;
    bool recorded = false;
    ~GgufPrefillArena() {
        if (!data) return;
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        if (recorded) cudaEventSynchronize(ready);
        cudaFree(data);
        if (ready) cudaEventDestroy(ready);
        if (previous >= 0) cudaSetDevice(previous);
    }
};

struct GgufPrefillArenaLease {
    GgufPrefillArena &arena;
    std::unique_lock<std::mutex> lock;
    bool active = false;
    explicit GgufPrefillArenaLease(GgufPrefillArena &arena)
        : arena(arena), lock(arena.mutex) {}
    ~GgufPrefillArenaLease() {
        if (!active) return;
        checkCudaErrors("GGUF prefill arena completion",
            cudaEventRecord(arena.ready, cudaStreamPerThread));
        arena.recorded = true;
    }
};

constexpr size_t kGgufPrefillArenaBytes = size_t(64) * 1024 * 1024;

static std::unique_ptr<GgufPrefillArenaLease> AcquireGgufPrefillArena() {
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return nullptr;
    int device = -1;
    checkCudaErrors("GGUF prefill arena device", cudaGetDevice(&device));
    static std::mutex registryMutex;
    static std::map<int, std::unique_ptr<GgufPrefillArena>> registry;
    GgufPrefillArena *arena;
    {
        std::lock_guard<std::mutex> guard(registryMutex);
        auto &entry = registry[device];
        if (!entry) entry = std::make_unique<GgufPrefillArena>();
        arena = entry.get();
    }
    auto lease = std::make_unique<GgufPrefillArenaLease>(*arena);
    if (!arena->data) {
        const auto status = cudaMalloc(&arena->data, kGgufPrefillArenaBytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;  // The existing pool may still have reusable space.
        }
        checkCudaErrors("GGUF prefill arena allocation", status);
        arena->device = device;
        checkCudaErrors("GGUF prefill arena event",
            cudaEventCreateWithFlags(&arena->ready, cudaEventDisableTiming));
    }
    if (arena->recorded) checkCudaErrors("GGUF prefill arena handoff",
        cudaStreamWaitEvent(cudaStreamPerThread, arena->ready, 0));
    lease->active = true;
    return lease;
}
} // namespace

// Reuse an existing arena or borrow the required bytes from the pool,
// preserving the original 256 MiB chunk policy and workspace override.
struct FastllmGGUFDequantWorkspace {
    void *data = nullptr;
    size_t bytes = 0;
    bool owned = false;
    std::unique_ptr<GgufPrefillArenaLease> prefillLease;

    FastllmGGUFDequantWorkspace(const fastllm::Data &weight,
            const char *context, int m, int k,
            size_t elementBytes, size_t extraElementBytes = 0,
            size_t limitBytes = 0, bool soaPrefill = false) {
        if (!soaPrefill && limitBytes == kGgufPrefillArenaBytes) {
            const char *enabled = std::getenv("FASTLLM_QWEN38_PREFILL_ARENA");
            if (enabled && !std::strcmp(enabled, "1")) prefillLease = AcquireGgufPrefillArena();
        }
        if (!prefillLease) {
            data = FastllmCudaTryGetFlashInferFloatWorkspace(&bytes);
            if (!data && std::getenv("FT_FLOAT_WORKSPACE_SIZE") != nullptr)
                data = FastllmCudaGetFlashInferFloatWorkspace(&bytes);
            // SoA prefill dequantizes successive projections on the same stream.
            // Reuse one bounded buffer when attention has no workspace to lend.
            if (!data && soaPrefill) prefillLease = AcquireGgufPrefillArena();
        }
        if (prefillLease) {
            data = prefillLease->arena.data;
            bytes = kGgufPrefillArenaBytes;
        }
        if (data == nullptr) {
            const int rows = FastllmGGUFCalcChunkRows(
                limitBytes ? limitBytes : size_t(256) * 1024 * 1024, m, k,
                elementBytes, extraElementBytes,
                FastllmGGUFDequantRowGroup(static_cast<ggml_type>(weight.ggmlType)),
                weight, context);
            bytes = FastllmGGUFAlignBytes(size_t(rows) * m * elementBytes) +
                    size_t(rows) * m * extraElementBytes;
            data = FastllmCudaMalloc(bytes);
            owned = true;
        }
        if (limitBytes) bytes = std::min(bytes, limitBytes);
        if (data == nullptr || bytes == 0) {
            fastllm::ErrorInFastLLM(
                "Fastllm GGUF CUDA " + std::string(context) +
                " failed to get dequant workspace, weight = " +
                FastllmGGUFWeightDisplayName(weight) + ".\n");
        }
    }
    ~FastllmGGUFDequantWorkspace() {
        if (owned && !FastllmCudaFreeAfterCurrentThreadStream(data)) {
            FastllmCudaFree(data);
        }
    }
    FastllmGGUFDequantWorkspace(const FastllmGGUFDequantWorkspace &) = delete;
    FastllmGGUFDequantWorkspace &operator=(const FastllmGGUFDequantWorkspace &) = delete;
};

// Gate/up fusion reads GGUF rows directly. After a standard Linear has
// repacked either input, leave the pair to the layout-aware Linear path.
static bool HasDenseSoaLayout(const fastllm::Data &weight) {
#if !defined(USE_ROCM)
    return weight.IsRepacked && weight.dataType == fastllm::DATA_GGUF_FORMAT &&
           fastllm::sm75::WeightLayout(weight.cudaData) == fastllm::sm75::Layout::Dense;
#else
    return false;
#endif
}

#if !defined(USE_ROCM)
namespace {
static bool IsDenseSoa32Weight(const fastllm::Data &weight, int m, int k) {
    return weight.dims.size() == 2 && weight.dims[0] == k && weight.dims[1] == m &&
           HasDenseSoaLayout(weight);
}

static bool TryEnsureDenseSoa32Weight(fastllm::Data &weight, int n, int m, int k, cudaStream_t stream) {
    if (FastllmCudaRuntimeArch() != 75) return false;
    if (IsDenseSoa32Weight(weight, m, k)) return true;
    if (!weight.isModelWeight || weight.isFake || weight.cudaDataBorrowed ||
        weight.IsRepacked || weight.disableGGUFRepack ||
        weight.dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        !weight.cudaData || weight.multiDeviceData ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15) != 0 ||
        !fastllm_gguf_soa_sm75::IsSupportedShape(weight.ggmlType, m, k) ||
        weight.dims.size() != 2 || weight.dims[0] != k || weight.dims[1] != m) {
        return false;
    }
    if (weight.name.find("embed_tokens") != std::string::npos) return false;
    // Single-row target warmup precedes the MTP vocabulary gather. Let the
    // first verification batch repack this head, independently for each model.
    if (n == 1 && weight.name == "lm_head.weight") {
        const char *vocab = std::getenv("FASTLLM_MTP_DRAFT_VOCAB");
        if (vocab && *vocab) return false;
    }
    if (!Qwen4HasKernelImage<fastllm_gguf_soa_sm75::RepackQ6KToSoa32Kernel, 75>()) return false;
    const size_t expectedBytes = size_t(k) * ggml_row_size(static_cast<ggml_type>(weight.ggmlType), m);
    if (weight.GetBytes() != expectedBytes) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    auto &registry = fastllm::sm75::Layouts();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.packed.find(weight.cudaData);
    if (it == registry.packed.end()) {
        if (!fastllm_gguf_soa_sm75::RepackInplace(weight.ggmlType, weight.cudaData, m, k, stream))
            return false;
        registry.packed.emplace(weight.cudaData, fastllm::sm75::Layout::Dense);
    } else if (it->second != fastllm::sm75::Layout::Dense) {
        return false;
    }
    weight.IsRepacked = true;
    return true;
}

template <typename T>
static void DenseSoa32DequantGemm(
    const T *input, const fastllm::Data &weight, T *output,
    int n, int m, int k, cudaStream_t stream, bool prefillFp32Accum = false) {
    const ggml_type type = static_cast<ggml_type>(weight.ggmlType);
    const size_t srcRowBytes = ggml_row_size(type, m);
    auto dequant = fastllm_gguf_soa_sm75::GetDequantFn<T>(weight.ggmlType);
    const size_t limitBytes = (std::is_same<T, half>::value && prefillFp32Accum) ? kGgufPrefillArenaBytes : 0;
    const char *ctx = std::is_same<T, float>::value ? "SoA32 FP32 SGEMM" :
                      (std::is_same<T, half>::value ? "SoA32 FP16 GEMM" : "SoA32 BF16 GEMM");
    FastllmGGUFDequantWorkspace scratch(weight, ctx, m, k, sizeof(T), 0, limitBytes, n > 32);
    const int chunkRows = FastllmGGUFCalcChunkRows(scratch.bytes, m, k, sizeof(T), 0, 32, weight, ctx);
    T *dequantized = static_cast<T *>(scratch.data);
    cublasHandle_t handle = (std::is_same<T, half>::value && prefillFp32Accum)
                                ? getFastllmCublasFp32ReductionHandle()
                                : getFastllmCublasHandle();
    for (int offset = 0; offset < k; offset += chunkRows) {
        const int rows = std::min(chunkRows, k - offset);
        dequant(static_cast<const char *>(weight.cudaData) + size_t(offset) * srcRowBytes,
                dequantized, rows, m, stream);
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        if constexpr (std::is_same<T, float>::value) {
            const float alpha = 1.0f, beta = 0.0f;
            status = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                                 &alpha, dequantized, m, input, m, &beta, output + offset, k);
        } else {
            constexpr bool fp16 = std::is_same<T, half>::value;
            using Scalar = typename std::conditional<fp16, half, float>::type;
            const Scalar alpha = static_cast<Scalar>(1.0f);
            const Scalar beta = static_cast<Scalar>(0.0f);
            const float alpha32 = 1.0f, beta32 = 0.0f;
            constexpr cudaDataType_t dataType = fp16 ? CUDA_R_16F : CUDA_R_16BF;
            const cudaDataType_t computeType = (fp16 && !prefillFp32Accum) ? CUDA_R_16F : CUDA_R_32F;
            status = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                (fp16 && prefillFp32Accum) ? static_cast<const void *>(&alpha32) : &alpha,
                dequantized, dataType, m, input, dataType, m,
                (fp16 && prefillFp32Accum) ? static_cast<const void *>(&beta32) : &beta,
                output + offset, dataType, k, computeType, CUBLAS_GEMM_DEFAULT);
        }
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("Fastllm GGUF CUDA ") + ctx + " failed");
        }
    }
}

template <typename InT, typename OutT, int StoreMode = 0, bool Permuted = false>
static bool TryDenseSoa32Project(
    const InT *input, fastllm::Data &weight, OutT *output,
    int n, int m, int k, cudaStream_t stream,
    int keyHeads = 0, int groups = 0, int headDim = 0) {
    if (n < 1 || n > MMVQ_MAX_BATCH_SIZE) return false;
    if (!TryEnsureDenseSoa32Weight(weight, n, m, k, stream)) return false;
    void *qBuf = nullptr;
    if (FastllmCudaTryMalloc(&qBuf, fastllm_gguf_soa_sm75::SoaQ8Bytes(n, m)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    auto *soaQ8 = static_cast<fastllm_gguf_soa_sm75::SoaQ8Block *>(qBuf);
    fastllm_gguf_soa_sm75::QuantizeToSoaQ8<InT, Permuted>(input, soaQ8, m, n, stream, keyHeads, groups, headDim);
    const bool ok = fastllm_gguf_soa_sm75::LaunchSingleQ8<OutT, StoreMode>(
        weight.ggmlType, weight.cudaData, soaQ8, output, m, k, n, stream);
    FastllmCudaFree(qBuf);
    return ok;
}
} // namespace
#endif

bool FastllmCudaGGUFPrefillSupported(fastllm::DataType inputType, int weightType) {
    const auto type = static_cast<ggml_type>(weightType);
    if (inputType == fastllm::BFLOAT16) return ggml_get_to_bf16_cuda(type) != nullptr;
    if (inputType == fastllm::FLOAT16 || inputType == fastllm::FLOAT32)
        return ggml_get_to_fp16_cuda(type) != nullptr;
    return false;
}

std::size_t FastllmCudaQ8ProjectionScratchBytes(int rows, int columns) {
    return size_t(rows) * (columns / QK8_1) * sizeof(block_q8_1);
}

#if !defined(USE_ROCM)
namespace {
template <ggml_type Type>
__global__ void indexedExpertGemv(const uint8_t *weights, const float *outer, const int *indices,
                                  const block_q8_1 *input, float *output, int cols, int width, size_t rowBytes, int topk) {
    constexpr int lanes = 16;
    extern __shared__ uint64_t grid[];
    if constexpr (Type != GGML_TYPE_Q3_K) {
        gguf_cache_q8::StageGrid<Type>(grid);
        __syncthreads();
    }
    const int row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= width) return;
    const int expert = indices[blockIdx.y], lane = threadIdx.x % lanes;
    if (expert < 0) {
        if (lane == 0) output[size_t(blockIdx.y) * width + row] = 0.f;
        return;
    }
    input += size_t(blockIdx.y / topk) * (cols / QK8_1);
    const auto *w = weights + (size_t(expert) * width + row) * rowBytes;
    float sum = 0;
    if constexpr (Type == GGML_TYPE_Q3_K) {
        for (int i = lane; i < (cols / QK_K) * QI3_K; i += lanes)
            sum += vec_dot_q3_K_q8_1(w, input + 8 * (i / QI3_K), i / QI3_K, i % QI3_K);
        for (int delta = lanes / 2; delta; delta /= 2)
            sum += __shfl_xor_sync(__activemask(), sum, delta, lanes);
    } else {
        sum = gguf_cache_q8::RowDot<Type, lanes, false, true>(w, input, cols, grid);
    }
    if (lane == 0) output[size_t(blockIdx.y) * width + row] = sum * (outer ? outer[expert] : 1.f);
}
}
bool FastllmCudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes) {
    return FastllmCudaGGUFSingleExpertProjection(type, weights, outer, ids, input, output, scratch, topk, cols, width, rowBytes, 1);
}
bool FastllmCudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes, int rows) {
    using Kernel = decltype(&indexedExpertGemv<GGML_TYPE_Q3_K>);
    Kernel kernel;
    size_t smem;
    switch (type) {
#define INDEXED_CASE(T) case GGML_TYPE_##T: kernel = indexedExpertGemv<GGML_TYPE_##T>; \
        smem = gguf_cache_q8::Format<GGML_TYPE_##T>::gridSize * sizeof(uint64_t); break;
        INDEXED_CASE(IQ2_XS) INDEXED_CASE(IQ2_S) INDEXED_CASE(IQ3_XXS)
#undef INDEXED_CASE
        case GGML_TYPE_Q3_K: kernel = indexedExpertGemv<GGML_TYPE_Q3_K>; smem = 0; break;
        default: return false;
    }
    auto *q = static_cast<block_q8_1 *>(scratch);
    quantize_row_q8_1_cuda(input, q, cols, rows, 1, cols, GGML_TYPE_Q8_1, cudaStreamPerThread);
    kernel<<<dim3((width + 15) / 16, rows * topk), 256, smem, cudaStreamPerThread>>>(
        weights, outer, ids, q, output, cols, width, rowBytes, topk);
    return true;
}
#endif

void FastllmCudaProjectQ8_0(const float *input, const void *weight, float *output, void *scratch,
                            int rows, int columns, int outputs) {
    auto q = static_cast<block_q8_1 *>(scratch);
    const size_t blocksPerRow = columns / QK8_1;
    // The quantizer maps rows to grid.y, which is limited to 65535.
    for (int first = 0; first < rows; ) {
        const int count = std::min(rows - first, 65535);
        quantize_row_q8_1_cuda(input + size_t(first) * columns, q + first * blocksPerRow,
                               columns, count, 1, columns, GGML_TYPE_Q8_1, cudaStreamPerThread);
        first += count;
    }
    for (int row = 0; row < rows; ) {
        const int n = std::min(rows - row, int(MMVQ_MAX_BATCH_SIZE));
        mul_mat_vec_q_cuda<GGML_TYPE_Q8_0>(weight, q + row * blocksPerRow,
            output + size_t(row) * outputs, nullptr, columns, outputs, columns, n, outputs,
            1, 0, 0, 0, 0, cudaStreamPerThread);
        row += n;
    }
}

bool FastllmCudaMatMulFloatGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return FastllmCudaMatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    if (weight.cudaData == nullptr || weight.extraCudaData.size() == 0) {
        float *cudaBiasData;
        auto state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData.push_back((void*)cudaBiasData);
    }

    float *cudaBiasData = (float*)weight.extraCudaData[0];

    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);
    block_q8_1 * q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    ggml_type ggufType = (ggml_type)weight.ggmlType;
    cudaStream_t stream = cudaStreamPerThread;
#if !defined(USE_ROCM)
    if (n >= 1 && n <= MMVQ_MAX_BATCH_SIZE &&
        TryDenseSoa32Project<float, float, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<float>(cudaInput, weight, cudaOutput, n, m, k, stream, false);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        FastllmGGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceFp32Dequant = n != 1 && weight.forceGGUFFp32Dequant &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequantFp32 = weight.forceGGUFFp32Dequant ? ggml_get_to_fp32_cuda(ggufType) : nullptr;
    auto dequantFp16 = ggml_get_to_fp16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda((ggml_type)weight.ggmlType);
    const bool usedMmq = !forceFp32Dequant && !allowSmallMmvq &&
        FastllmCudaFloatMatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    // has_vec_dot covers only the legacy dispatcher. Try extended MMVQ
    // before the direct fallback so IQ2/IQ1 and Q4_0/Q4_1 are not shadowed.
    const bool usedExtendedMmvq = !usedMmq && (!forceFp32Dequant || allowSmallMmvq) &&
        FastllmCudaFloatMatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    const bool usedDirectGemv = n == 1 && !usedMmq && !usedExtendedMmvq && !has_vec_dot &&
        FastllmGgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
        (forceFp32Dequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequantFp32 != nullptr) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        FastllmGGUFDequantWorkspace scratch(weight, "FP32 SGEMM", m, k, sizeof(float));
        float *cudaFp32Weight = static_cast<float *>(scratch.data);
        int rowGroup = FastllmGGUFDequantRowGroup(ggufType);
        int maxRowsPerChunk = FastllmGGUFCalcChunkRows(
                scratch.bytes, m, k, sizeof(float), 0, rowGroup, weight, "FP32 SGEMM");
        size_t srcRowBytes = ggml_row_size(ggufType, m);

        cublasStatus_t status;

        float h_alpha = 1.0f, h_beta = 0.0f;
        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            dequantFp32((const char *)weight.cudaData + (size_t)kOff * srcRowBytes,
                        cudaFp32Weight, kc, m, stream);

            status = cublasSgemm(
                    fastllmCublasHandle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    kc, n, m,
                    &h_alpha, cudaFp32Weight,
                    m, cudaInput,
                    m, &h_beta,
                    cudaOutput + kOff,
                    k);
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
            }
        }
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
               (n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
               dequantFp16 != nullptr) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        FastllmGGUFDequantWorkspace scratch(
                weight, "FP16-to-FP32 SGEMM", m, k, sizeof(half), sizeof(float));
        uint8_t *workspace = static_cast<uint8_t *>(scratch.data);
        int rowGroup = FastllmGGUFDequantRowGroup(ggufType);
        int maxRowsPerChunk = FastllmGGUFCalcChunkRows(
                scratch.bytes, m, k, sizeof(half), sizeof(float), rowGroup,
                weight, "FP16-to-FP32 SGEMM");
        size_t srcRowBytes = ggml_row_size(ggufType, m);

        cublasStatus_t status;

        float h_alpha = 1.0f, h_beta = 0.0f;
        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            size_t fp16Bytes = (size_t)kc * m * sizeof(half);
            half *cudaFp16Weight = (half *)workspace;
            float *cudaFp32Weight = (float *)(workspace + FastllmGGUFAlignBytes(fp16Bytes));

            int len = kc * m;
            int threadPerBlock = std::min(256, len);
            dequantFp16((const char *)weight.cudaData + (size_t)kOff * srcRowBytes,
                        cudaFp16Weight, kc, m, stream);
            FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock, 0, stream >>>(
                    cudaFp16Weight, cudaFp32Weight, len);

            status = cublasSgemm(
                    fastllmCublasHandle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    kc, n, m,
                    &h_alpha, cudaFp32Weight,
                    m, cudaInput,
                    m, &h_beta,
                    cudaOutput + kOff,
                    k);
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
            }
        }
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq) {
        q8Input = (block_q8_1*)FastllmCudaMalloc(n * m * sizeof(half));
        quantize_row_q8_1_cuda (
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl (
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char*)weight.cudaData, (char*)q8Input, cudaOutput, nullptr,
                0, k, n, m, stream
        );
    }
    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        FastllmCudaFree(q8Input);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

namespace {
static bool GgufDenseLocal(const fastllm::Data &data) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (data.dataDevice != DataDevice::CUDA || !data.cudaData || data.multiDeviceData ||
        data.dims.empty() || data.strides.size() != data.dims.size() ||
        (!data.dataDeviceIds.empty() &&
         (data.dataDeviceIds.size() != 1 || data.dataDeviceIds[0] != device))) return false;
    uint64_t stride = 1;
    for (int i = int(data.dims.size())-1; i >= 0; --i) {
        if (data.dims[i] <= 0 || data.strides[i] != stride) return false;
        stride *= data.dims[i];
    }
    return true;
}
static bool GgufOverlap(const fastllm::Data &a, const fastllm::Data &b) {
    const auto x = reinterpret_cast<uintptr_t>(a.cudaData);
    const auto y = reinterpret_cast<uintptr_t>(b.cudaData);
    return x < y+b.GetBytes() && y < x+a.GetBytes();
}
static bool GgufSharedProjectionCanRun(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &output, bool sharedLinear = false) {
    using namespace fastllm;
    const bool bfloat16 = sharedLinear && input.dataType == BFLOAT16;
    if ((!bfloat16 && input.dataType != FLOAT16) || output.dataType != input.dataType ||
        weight.dataType != DATA_GGUF_FORMAT || weight.dims.size() != 2 ||
        !GgufDenseLocal(input) || !GgufDenseLocal(output) ||
        weight.dataDevice != DataDevice::CUDA || !weight.cudaData || weight.multiDeviceData ||
        (!weight.dataDeviceIds.empty() && (weight.dataDeviceIds.size() != 1 ||
            weight.dataDeviceIds[0] != FastllmCudaGetDevice()))) return false;
    const int columns = input.dims.back(), outputs = weight.dims[0];
    if (input.Count(0) / columns > INT_MAX) return false;
    const int rows = input.Count(0) / columns;
    if (columns % 256 || rows < 1 || (!sharedLinear && rows > MMVQ_MAX_BATCH_SIZE) || outputs < 1 || weight.dims[1] != columns ||
        output.dims.back() != outputs || output.Count(0) != size_t(rows)*outputs ||
        GgufOverlap(input, output) || GgufOverlap(weight, output)) return false;
    const auto type = static_cast<ggml_type>(weight.ggmlType);
    if (bfloat16) {
        // Match the ordinary BF16 MMVQ dispatch, including its reduction
        // order. Extended IQ kernels and large-batch MMQ keep their fallback.
        if (rows <= MMVQ_MAX_BATCH_SIZE && !get_has_vec_dot_q_cuda(type)) return false;
    } else {
        switch (type) {
            case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q2_K:
            case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ1_M: break;
            case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_NL:
                if (!sharedLinear) return false; // Plain shared projections only.
                break;
            default: return false;
        }
    }
    const auto *tensor = static_cast<const ggml_tensor *>(weight.ggmlTensor);
    if (!tensor || tensor->type != type || tensor->ne[0] != columns || tensor->ne[1] != outputs ||
        tensor->nb[0] != ggml_type_size(type) || tensor->nb[1] != ggml_row_size(type, columns)) return false;
    if (rows == MMVQ_MAX_BATCH_SIZE && !weight.forceGGUFFp32Dequant) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, FastllmCudaGetDevice()) != cudaSuccess)
            return false;
        if (major >= 10) {
            const bool q8DirectShared = sharedLinear && type == GGML_TYPE_Q8_0 &&
                !bfloat16 && columns >= 128 && (columns % 128) == 0 && outputs >= 16 && (outputs % 16) == 0;
            const bool q5DirectShared = sharedLinear && type == GGML_TYPE_Q5_K &&
                !bfloat16 && columns >= 256 && (columns % 256) == 0 && outputs >= 16 && (outputs % 16) == 0;
            if (!q8DirectShared && !q5DirectShared) return false;
        }
    }
    return true;
}

} // namespace

static bool GgufPlanarProjectionShape(int type, int tokens, int columns, int outputs) {
#if defined(USE_ROCM)
    return false;
#else
    // Use one arithmetic path for plain and fused projections at 1..8 rows.
    // Larger batches keep the established MMQ selection.
    return tokens >= 1 && tokens <= 8 &&
        FastllmGgufPlanarSupported(type, tokens, columns, outputs);
#endif
}

static bool GgufTryPlanarProjection(const void *input, const void *weight, void *output,
        int type, int tokens, int columns, int outputs, int mode,
        int keyHeads = 0, int groups = 0, int headDim = 0) {
#if defined(USE_ROCM)
    return false;
#else
    if (!GgufPlanarProjectionShape(type, tokens, columns, outputs)) return false;
    void *workspace = nullptr;
    if (FastllmCudaTryMalloc(&workspace, FastllmGgufPlanarBytes(tokens, columns)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    const bool quantized = FastllmGgufQuantizePlanar(input, 1, workspace, tokens, columns,
        stream, keyHeads, groups, headDim);
    const bool projected = quantized && FastllmGgufProjectPlanar(type, mode, weight, nullptr,
        workspace, output, tokens, columns, outputs, outputs, stream);
    FastllmCudaFree(workspace);
    return projected;
#endif
}

static bool FastllmGGUFLinearAddImpl(const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output, int keyHeads, int valueHeads, int headDim) {
    using namespace fastllm;
    if (weight.dataType == NVFP4_BLOCK_16_E4M3_PACKED)
        return FastllmCudaTryCompactNvfp4LinearAdd(input, weight, bias, output, keyHeads, valueHeads, headDim);
    if (!bias.dims.empty() || !GgufSharedProjectionCanRun(input, weight, output)) return false;
    const int m = input.dims.back(), k = weight.dims[0], n = input.Count(0) / m;
    const bool permuted = keyHeads != 0;
    if (permuted && (keyHeads < 1 || valueHeads < keyHeads || valueHeads % keyHeads ||
        headDim < 32 || headDim % 32 || int64_t(valueHeads) * headDim != m)) return false;
    const ggml_type type = static_cast<ggml_type>(weight.ggmlType);
    cudaStream_t stream = cudaStreamPerThread;
#if !defined(USE_ROCM)
    if (permuted) {
        if (TryDenseSoa32Project<half, half, 1, true>(
                static_cast<const half *>(input.cudaData), weight, static_cast<half *>(output.cudaData),
                n, m, k, stream, keyHeads, valueHeads / keyHeads, headDim)) return true;
    } else {
        if (TryDenseSoa32Project<half, half, 1, false>(
                static_cast<const half *>(input.cudaData), weight, static_cast<half *>(output.cudaData),
                n, m, k, stream)) return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) return false;
#endif
    switch (type) {
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: break;
        default: return false;
    }
    if (GgufTryPlanarProjection(input.cudaData, weight.cudaData, output.cudaData,
            type, n, m, k, 1, keyHeads, permuted ? valueHeads/keyHeads : 0, headDim)) return true;
    if (!permuted && (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS)) {
        return FastllmCudaHalfMatMulGGUFMMVQAddTo(input.cudaData, weight.cudaData,
            output.cudaData, weight.ggmlType, n, m, k, stream);
    }
    block_q8_1 *quantized = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&quantized),
                            size_t(n)*(m/QK8_1)*sizeof(block_q8_1)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    if (permuted) {
        quantize_q8_1<half, true><<<dim3((m+255)/256, n), 256, 0, stream>>>(
            static_cast<const half *>(input.cudaData), quantized, m, m,
            keyHeads, valueHeads/keyHeads, headDim);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), quantized,
                              m, n, 1, m, GGML_TYPE_Q8_1, stream);
    }
#define FASTLLM_GGUF_ADD_CASE(TYPE) \
    case TYPE: mul_mat_vec_q_cuda<TYPE, half, true>(weight.cudaData, quantized, \
        static_cast<half *>(output.cudaData), nullptr, m, k, m, n, k, \
        1, 0, 0, 0, 0, stream); break
    switch (type) {
        FASTLLM_GGUF_ADD_CASE(GGML_TYPE_IQ3_S);
        FASTLLM_GGUF_ADD_CASE(GGML_TYPE_IQ3_XXS);
        FASTLLM_GGUF_ADD_CASE(GGML_TYPE_IQ4_XS);
        FASTLLM_GGUF_ADD_CASE(GGML_TYPE_Q4_K);
        FASTLLM_GGUF_ADD_CASE(GGML_TYPE_Q2_K);
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS:
            FastllmCudaGGUFExtendedFromQ8(quantized, weight.cudaData, output.cudaData,
                type, n, m, k, 1, stream); break;
        default: break; // checked before allocating or writing
    }
#undef FASTLLM_GGUF_ADD_CASE
    FastllmCudaFree(quantized);
    return true;
}

bool FastllmCudaGGUFLinearAdd(const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output) {
    return FastllmGGUFLinearAddImpl(input, weight, bias, output, 0, 0, 0);
}

bool FastllmCudaGGUFLinearAddPermuted(const fastllm::Data &input,
        fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output,
        int keyHeads, int valueHeads, int headDim) {
    if (keyHeads <= 0) return false;
    return FastllmGGUFLinearAddImpl(input, weight, bias, output, keyHeads, valueHeads, headDim);
}

static bool FastllmGGUFPrefillDequant(int rows) {
    const char *flag = std::getenv("FASTLLM_QWEN38_PREFILL_DEQUANT");
#ifdef USE_ROCM
    return false;
#else
    return fastllm::qwen38ForwardActive && rows >= 128 && flag && std::strcmp(flag, "1") == 0;
#endif
}

#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
#include "basalt-i8.h"
#endif

bool FastllmCudaHalfMatMulGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    if (n >= 256 && bias.dims.empty()) {
        fastllm::Data *weights[] = {&weight}, *outputs[] = {&output};
        if (fastllm::TryBasaltI8Prefill(input, weights, outputs, 1)) return true;
    }
#endif
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return FastllmCudaHalfMatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        half *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }

    // float *cudaBiasData = (float*)weight.extraCudaData[0];
    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);
    block_q8_1 * q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    const ggml_type ggufType = (ggml_type)weight.ggmlType;
    const bool prefillDequant = FastllmGGUFPrefillDequant(n) && ggml_get_to_fp16_cuda(ggufType);
    cudaStream_t stream = cudaStreamPerThread;
#if !defined(USE_ROCM)
    if (n >= 1 && n <= MMVQ_MAX_BATCH_SIZE &&
        TryDenseSoa32Project<half, half, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<half>(cudaInput, weight, cudaOutput, n, m, k, stream, prefillDequant);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        FastllmGGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceDequant = n != 1 && (weight.forceGGUFFp32Dequant || prefillDequant) &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequant = ggml_get_to_fp16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda(ggufType);
    bool usedMmq = false;
    if (!forceDequant && !allowSmallMmvq) {
        usedMmq = FastllmCudaHalfMatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    }
    const bool usedPlanar = (!forceDequant || allowSmallMmvq) && !usedMmq &&
        GgufTryPlanarProjection(cudaInput, weight.cudaData, cudaOutput,
            weight.ggmlType, n, m, k, 0);
    const bool usedExtendedMmvq = (!forceDequant || allowSmallMmvq) && !usedMmq && !usedPlanar &&
        FastllmCudaHalfMatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);

    const bool usedDirectGemv = n == 1 && !usedMmq && !usedPlanar && !usedExtendedMmvq && !has_vec_dot &&
        FastllmGgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedPlanar && !usedExtendedMmvq &&
        (forceDequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequant != nullptr) {
        auto handle = prefillDequant ? getFastllmCublasFp32ReductionHandle() : getFastllmCublasHandle();
        if (!handle) throw std::runtime_error("GGUF prefill requires a warmed FP32-reduction cuBLAS handle");
        FastllmGGUFDequantWorkspace scratch(weight, "FP16 GEMM", m, k, sizeof(half), 0,
            prefillDequant ? size_t(64) * 1024 * 1024 : 0);
        FastllmGGUFDequantGemm(
                cudaInput, weight, cudaOutput, n, m, k,
                scratch.data, scratch.bytes, dequant, handle, stream, prefillDequant);
    } else if (!usedDirectGemv && !usedMmq && !usedPlanar && !usedExtendedMmvq) {
        q8Input = (block_q8_1*)FastllmCudaMalloc(n * m * sizeof(half));
        quantize_row_q8_1_cuda (
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl (
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char*)weight.cudaData, (char*)q8Input, cudaOutput, nullptr,
                0, k, n, m, stream
        );
    }
    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        FastllmCudaFree(q8Input);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);

    return true;
}

static __global__ void FastllmGgufHalfSiluMulKernel(
        half *gate, const half *up, int len) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len) {
        return;
    }
    gate[index] = FastllmGgufHalfSiluMulValue(gate[index], up[index]);
}

template <ggml_type type, int nwarps>
#if !defined(USE_ROCM)
__launch_bounds__(nwarps * WARP_SIZE, 1)
#endif
static __global__ void FastllmGgufFusedGateUpMmvqKernel(
        const void * __restrict__ gateWeight,
        const void * __restrict__ upWeight,
        const block_q8_1 * __restrict__ input,
        half * __restrict__ output,
        int inputColumns, int outputRows) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vecDot = get_vec_dot_q_cuda(type);
    constexpr int blocksPerIteration =
        vdr * nwarps * WARP_SIZE / qi;

    const int row = blockIdx.x;
    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int weightBlocksPerRow = inputColumns / qk;
    float gateSum = 0.0f;
    float upSum = 0.0f;

    for (int weightBlock = tid / (qi / vdr);
         weightBlock < weightBlocksPerRow;
         weightBlock += blocksPerIteration) {
        const int inputBlock = weightBlock * (qk / QK8_1);
        const int quantIndex = vdr * (tid % (qi / vdr));
        gateSum += vecDot(
            gateWeight, &input[inputBlock],
            row * weightBlocksPerRow + weightBlock, quantIndex);
        upSum += vecDot(
            upWeight, &input[inputBlock],
            row * weightBlocksPerRow + weightBlock, quantIndex);
    }

    __shared__ float gateShared[
        nwarps - 1 > 0 ? nwarps - 1 : 1][WARP_SIZE];
    __shared__ float upShared[
        nwarps - 1 > 0 ? nwarps - 1 : 1][WARP_SIZE];
    if (threadIdx.y > 0) {
        gateShared[threadIdx.y - 1][threadIdx.x] = gateSum;
        upShared[threadIdx.y - 1][threadIdx.x] = upSum;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int warp = 0; warp < nwarps - 1; ++warp) {
        gateSum += gateShared[warp][threadIdx.x];
        upSum += upShared[warp][threadIdx.x];
    }
    gateSum = warp_reduce_sum(gateSum);
    upSum = warp_reduce_sum(upSum);
    if (threadIdx.x == 0 && row < outputRows) {
        output[row] = FastllmGgufHalfSiluMulValue(
            (half)gateSum, (half)upSum);
    }
}

template <ggml_type type>
static void FastllmLaunchGgufFusedGateUpMmvq(
        const void *gateWeight, const void *upWeight,
        const block_q8_1 *input, half *output,
        int inputColumns, int outputRows, cudaStream_t stream) {
#if !defined(USE_ROCM)
    if constexpr (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS) {
        if (fastllm_gguf_iq3::Supports(input, inputColumns, outputRows)) {
            fastllm_gguf_iq3::Launch<type, true>(
                gateWeight, upWeight, input, output, inputColumns, outputRows, stream);
            return;
        }
    }
#endif
    constexpr int nwarps = 4;
    FastllmGgufFusedGateUpMmvqKernel<type, nwarps><<<
        outputRows, dim3(WARP_SIZE, nwarps, 1), 0, stream>>>(
            gateWeight, upWeight, input, output,
            inputColumns, outputRows);
}

static bool FastllmDispatchGgufFusedGateUpMmvq(
        ggml_type type,
        const void *gateWeight, const void *upWeight,
        const block_q8_1 *input, half *output,
        int inputColumns, int outputRows, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q2_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q3_K:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q3_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ3_XXS>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ3_S>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q4_K:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q4_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ4_NL>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ4_XS>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_0:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_0>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_1:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_1>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_K:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q6_K:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q6_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q8_0:
            FastllmLaunchGgufFusedGateUpMmvq<GGML_TYPE_Q8_0>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        default:
            return false;
    }
}

namespace {
template<int StoreMode>
static void GgufProjectFromQ8(const block_q8_1 *input, const fastllm::Data &weight,
        half *output, int rows, int columns, cudaStream_t stream) {
    const int outputs = weight.dims[0];
#define PROJECT_CASE(TYPE) \
    case TYPE: mul_mat_vec_q_cuda<TYPE, half, StoreMode>(weight.cudaData, input, \
        output, nullptr, columns, outputs, columns, rows, outputs, \
        1, 0, 0, 0, 0, stream); break
    switch (static_cast<ggml_type>(weight.ggmlType)) {
        PROJECT_CASE(GGML_TYPE_IQ3_S); PROJECT_CASE(GGML_TYPE_IQ3_XXS);
        PROJECT_CASE(GGML_TYPE_IQ4_XS); PROJECT_CASE(GGML_TYPE_Q4_K); PROJECT_CASE(GGML_TYPE_Q2_K);
#define SHARED_PROJECT_CASE(TYPE) \
        case TYPE: if constexpr (StoreMode == 0) \
            mul_mat_vec_q_cuda<TYPE, half, 0>(weight.cudaData, input, output, nullptr, \
                columns, outputs, columns, rows, outputs, 1, 0, 0, 0, 0, stream); break
        SHARED_PROJECT_CASE(GGML_TYPE_Q5_0); SHARED_PROJECT_CASE(GGML_TYPE_Q5_1); SHARED_PROJECT_CASE(GGML_TYPE_Q5_K);
        SHARED_PROJECT_CASE(GGML_TYPE_Q6_K); SHARED_PROJECT_CASE(GGML_TYPE_Q8_0); SHARED_PROJECT_CASE(GGML_TYPE_IQ4_NL);
#undef SHARED_PROJECT_CASE
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ1_M:
            FastllmCudaGGUFExtendedFromQ8(input, weight.cudaData, output,
                weight.ggmlType, rows, columns, outputs, StoreMode, stream); break;
        default: break; // validated before allocating or launching
    }
#undef PROJECT_CASE
}

template <typename Output>
static bool GgufLaunchSharedMmvq(int type, const FastllmGgufSharedMmvqBatch &batch,
        const void *input, int columns, int rows, cudaStream_t stream) {
#define SHARED_FORMAT(T) case T: return FastllmGgufSharedMmvq<T, Output>(batch, input, columns, rows, stream)
    switch (type) {
        SHARED_FORMAT(GGML_TYPE_Q8_0); SHARED_FORMAT(GGML_TYPE_Q5_0); SHARED_FORMAT(GGML_TYPE_Q5_1);
        SHARED_FORMAT(GGML_TYPE_Q5_K); SHARED_FORMAT(GGML_TYPE_Q6_K); SHARED_FORMAT(GGML_TYPE_IQ4_NL);
        default: return false; // Retain the specialized IQ/planar dispatch.
    }
#undef SHARED_FORMAT
}

template <typename Output>
static void GgufProjectSharedQ8(const block_q8_1 *input, fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count, int rows, int columns, cudaStream_t stream) {
    std::vector<bool> done(count, false);
    ggml_backend_cuda_context ctx;
    for (int i = 0; i < count; ++i) {
        if (done[i]) continue;
        FastllmGgufSharedMmvqBatch batch{};
        int indices[FastllmGgufMaxSharedJobs];
        for (int j = i; j < count && batch.count < FastllmGgufMaxSharedJobs; ++j) {
            if (done[j] || weights[j]->ggmlType != weights[i]->ggmlType) continue;
            indices[batch.count] = j;
            batch.jobs[batch.count++] = {weights[j]->cudaData, outputs[j]->cudaData, weights[j]->dims[0], 0};
        }
        if (GgufLaunchSharedMmvq<Output>(weights[i]->ggmlType, batch, input, columns, rows, stream)) {
            for (int j = 0; j < batch.count; ++j) done[indices[j]] = true;
            continue;
        }
        const int n = weights[i]->dims[0];
        if constexpr (std::is_same<Output, __nv_bfloat16>::value)
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, (ggml_type)weights[i]->ggmlType,
                columns, n, 1, 0, 0, 0, 0, (const char *)weights[i]->cudaData, (const char *)input,
                static_cast<Output *>(outputs[i]->cudaData), nullptr, 0, n, rows, columns, stream);
        else
            GgufProjectFromQ8<0>(input, *weights[i], static_cast<half *>(outputs[i]->cudaData), rows, columns, stream);
        done[i] = true;
    }
}
}

static bool GgufSharedInputsValid(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count) {
    if (count < 2 || !weights || !outputs) return false;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || !GgufSharedProjectionCanRun(input, *weights[i], *outputs[i], true)) return false;
        for (int j = 0; j < count; ++j) {
            if (!weights[j] || GgufOverlap(*weights[j], *outputs[i])) return false;
            if (j < i && GgufOverlap(*outputs[i], *outputs[j])) return false;
        }
    }
    return true;
}

static bool FastllmGgufQ6KDirectSharedEligible(int rows, int columns, fastllm::Data *const *weights, int count) {
    constexpr int minRows = 4;
    constexpr int maxRows = 32;
    if (rows < minRows || rows > maxRows ||
        columns < 256 || (columns % 256) != 0 || FastllmCudaRuntimeArch() < 120) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || weights[i]->ggmlType != GGML_TYPE_Q6_K || (weights[i]->dims[0] % 16) != 0) {
            return false;
        }
    }
    return true;
}

static bool FastllmGgufQ8DirectSharedEligible(const fastllm::Data &input, int rows, int columns,
                                              fastllm::Data *const *weights, int count) {
    if (input.dataType != fastllm::FLOAT16 || rows < 8 || rows > 32 ||
        columns < 128 || (columns % 128) != 0 || FastllmCudaRuntimeArch() < 120) {
        return false;
    }
    if (count <= 0 || !weights[0]) return false;
    const int t0 = weights[0]->ggmlType;
    if (t0 != GGML_TYPE_Q8_0 && !(t0 == GGML_TYPE_Q5_K && columns >= 256 && (columns % 256) == 0)) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || weights[i]->ggmlType != t0 ||
            weights[i]->forceGGUFFp32Dequant || weights[i]->dims[0] < 16 || (weights[i]->dims[0] % 16) != 0) {
            return false;
        }
    }
    return true;
}

// QKV and Z can share a grid without changing their storage. Only announce
// readiness to dependent graph branches once both projections have launched.
static bool GgufTryProjectionPair(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
        int rows, int columns, const void *planes, const void *packed, cudaStream_t stream) {
#if !defined(USE_ROCM)
    if (count != 2 || rows < 2 || rows > 8 || columns != 2048 || input.dataType != fastllm::FLOAT16 ||
        weights[0]->ggmlType != weights[1]->ggmlType || FastllmCudaRuntimeArch() != 75) return false;
    const int type = weights[0]->ggmlType;
    const int n0 = weights[0]->dims[0], n1 = weights[1]->dims[0];
    if (n0 < 2048 || n1 < 2048) return false;
    const void *w0 = weights[0]->cudaData, *w1 = weights[1]->cudaData;
    void *y0 = outputs[0]->cudaData, *y1 = outputs[1]->cudaData;
    if (planes && !packed)
        return FastllmGgufPlanarPair(type, w0, w1, planes, y0, y1, rows, n0, n1, stream);
    if (packed && !planes && type == GGML_TYPE_Q5_K)
        return FastllmGgufQ5KPair(w0, w1, packed, y0, y1, rows, n0, n1, stream);
#endif
    return false;
}

#if !defined(USE_ROCM)
template<typename T>
static void ProjectDenseSoaGroup(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
        int rows, int columns, fastllm_gguf_soa_sm75::SoaQ8Block *q8,
        const FastllmCudaGGUFProjectionHooks &hooks) {
    using namespace fastllm_gguf_soa_sm75;
    const auto stream = cudaStreamPerThread;
    if (hooks.preparing) hooks.preparing();
    QuantizeToSoaQ8<T, false>(static_cast<const T *>(input.cudaData), q8, columns, rows, stream);
    if (hooks.prepared) hooks.prepared();
    if (count == 2 && weights[0]->ggmlType == weights[1]->ggmlType &&
        LaunchPairQ8<T>(weights[0]->ggmlType, weights[0]->cudaData, weights[1]->cudaData, q8,
                        static_cast<T *>(outputs[0]->cudaData), static_cast<T *>(outputs[1]->cudaData),
                        columns, weights[0]->dims[0], weights[1]->dims[0], rows, stream)) {
        if (hooks.projected) { hooks.projected(0); hooks.projected(1); }
        return;
    }
    for (int i = 0; i < count; ++i) {
        if (!LaunchSingleQ8<T>(weights[i]->ggmlType, weights[i]->cudaData, q8,
                               static_cast<T *>(outputs[i]->cudaData), columns, weights[i]->dims[0], rows, stream))
            throw std::runtime_error("Unsupported packed GGUF projection shape");
        if (hooks.projected) hooks.projected(i);
    }
}

static bool TryDenseSoaGroup(const fastllm::Data &input, fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count, int rows, int columns,
        const FastllmCudaGGUFProjectionHooks &hooks = {}) {
    if (FastllmCudaRuntimeArch() != 75) return false;
    const bool decode = rows <= MMVQ_MAX_BATCH_SIZE;
    bool anyPacked = false, allPacked = true;
    for (int i = 0; i < count; ++i) {
        auto &w = *weights[i];
        const bool packed = decode ? TryEnsureDenseSoa32Weight(w, rows, columns, w.dims[0], cudaStreamPerThread)
                                   : IsDenseSoa32Weight(w, columns, w.dims[0]);
        anyPacked |= packed;
        allPacked &= packed;
    }
    if (!anyPacked) return false;
    if (decode && allPacked) {
        void *buffer = nullptr;
        if (FastllmCudaTryMalloc(&buffer, fastllm_gguf_soa_sm75::SoaQ8Bytes(rows, columns)) ==
                FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            std::unique_ptr<void, decltype(&FastllmCudaFree)> scratch(buffer, &FastllmCudaFree);
            auto *q8 = static_cast<fastllm_gguf_soa_sm75::SoaQ8Block *>(buffer);
            if (input.dataType == fastllm::BFLOAT16)
                ProjectDenseSoaGroup<__nv_bfloat16>(input, weights, outputs, count, rows, columns, q8, hooks);
            else
                ProjectDenseSoaGroup<half>(input, weights, outputs, count, rows, columns, q8, hooks);
            return true;
        }
    }
    // A partially packed group cannot fall through to a canonical MMQ reader.
    // The ordinary linear dispatcher knows each matrix's current layout.
    fastllm::Data emptyBias;
    if (hooks.preparing) hooks.preparing();
    if (hooks.prepared) hooks.prepared();
    const auto project = input.dataType == fastllm::BFLOAT16
        ? FastllmCudaBFloat16MatMulGGUF : FastllmCudaHalfMatMulGGUF;
    for (int i = 0; i < count; ++i) {
        if (!project(input, *weights[i], emptyBias, *outputs[i], rows, columns, weights[i]->dims[0]))
            throw std::runtime_error("Failed to project packed GGUF group");
        if (hooks.projected) hooks.projected(i);
    }
    return true;
}
#endif

bool FastllmCudaGGUFLinearShared(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count) {
    if (!GgufSharedInputsValid(input, weights, outputs, count)) return false;
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    if (fastllm::TryBasaltI8Prefill(input, weights, outputs, count)) return true;
#endif
    const int columns = input.dims.back(), rows = input.Count(0)/columns;
#if !defined(USE_ROCM)
    if (TryDenseSoaGroup(input, weights, outputs, count, rows, columns)) return true;
#endif
    if (rows > MMVQ_MAX_BATCH_SIZE ||
        FastllmGgufQ6KDirectSharedEligible(rows, columns, weights, count) ||
        FastllmGgufQ8DirectSharedEligible(input, rows, columns, weights, count))
        return FastllmCudaGGUFMMQShared(input, weights, outputs, count);
#if !defined(USE_ROCM)
    bool planar = input.dataType == fastllm::FLOAT16;
    for (int i = 0; i < count; ++i)
        planar = planar && GgufPlanarProjectionShape(weights[i]->ggmlType, rows, columns, weights[i]->dims[0]);
    if (planar) {
        void *workspace = nullptr;
        if (FastllmCudaTryMalloc(&workspace, FastllmGgufPlanarBytes(rows, columns)) ==
                FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            const auto stream = cudaStreamPerThread;
            FastllmGgufQuantizePlanar(input.cudaData, 1, workspace, rows, columns, stream);
            if (!GgufTryProjectionPair(input, weights, outputs, count, rows, columns, workspace, nullptr, stream)) {
                for (int i = 0; i < count; ++i)
                    FastllmGgufProjectPlanar(weights[i]->ggmlType, 0, weights[i]->cudaData, nullptr,
                        workspace, outputs[i]->cudaData, rows, columns, weights[i]->dims[0], weights[i]->dims[0], stream);
            }
            FastllmCudaFree(workspace);
            return true;
        }
    }
#endif
    block_q8_1 *q8 = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&q8),
            size_t(rows)*(columns/QK8_1)*sizeof(block_q8_1)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    if (input.dataType == fastllm::BFLOAT16) {
        quantize_row_q8_1_cuda(static_cast<const __nv_bfloat16 *>(input.cudaData), q8,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
        GgufProjectSharedQ8<__nv_bfloat16>(q8, weights, outputs, count, rows, columns, stream);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), q8,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
        if (!GgufTryProjectionPair(input, weights, outputs, count, rows, columns, nullptr, q8, stream))
            GgufProjectSharedQ8<half>(q8, weights, outputs, count, rows, columns, stream);
    }
    FastllmCudaFree(q8);
    return true;
}

bool FastllmCudaGGUFLinearShared(const fastllm::Data &input,
        fastllm::Data *const *weights, fastllm::Data *const *outputs, int count,
        const FastllmCudaGGUFProjectionHooks &hooks) {
    if (!GgufSharedInputsValid(input, weights, outputs, count)) return false;
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    if (fastllm::TryBasaltI8Prefill(input, weights, outputs, count)) {
        if (hooks.preparing) hooks.preparing();
        if (hooks.prepared) hooks.prepared();
        if (hooks.projected) for (int i = 0; i < count; ++i) hooks.projected(i);
        return true;
    }
#endif
    const int columns = input.dims.back(), rows = input.Count(0) / columns;
#if !defined(USE_ROCM)
    if (TryDenseSoaGroup(input, weights, outputs, count, rows, columns, hooks)) return true;
#endif
    if (FastllmGgufQ6KDirectSharedEligible(rows, columns, weights, count)) {
        if (FastllmCudaGGUFMMQShared(input, weights, outputs, count, hooks)) return true;
        if (rows <= MMVQ_MAX_BATCH_SIZE && (hooks.prepared || hooks.projected)) return false;
    }
    if (rows > MMVQ_MAX_BATCH_SIZE ||
        (rows == MMVQ_MAX_BATCH_SIZE && FastllmGgufQ8DirectSharedEligible(input, rows, columns, weights, count))) {
        // MMQ bounds scratch by chunking rows and may reorder jobs by layout.
        // Keep that scheduler and notify consumers once all outputs are ready.
        if (!FastllmCudaGGUFMMQShared(input, weights, outputs, count)) return false;
        if (hooks.preparing) hooks.preparing();
        if (hooks.prepared) hooks.prepared();
        if (hooks.projected) for (int i = 0; i < count; ++i) hooks.projected(i);
        return true;
    }
    std::vector<bool> planar(count, false);
    bool needPlanar = false, needPacked = false;
    for (int i = 0; i < count; ++i) {
        planar[i] = input.dataType == fastllm::FLOAT16 &&
            GgufPlanarProjectionShape(weights[i]->ggmlType, rows, columns, weights[i]->dims[0]);
        needPlanar |= planar[i]; needPacked |= !planar[i];
    }
    block_q8_1 *packed = nullptr;
    void *planes = nullptr;
    if (needPacked && FastllmCudaTryMalloc(reinterpret_cast<void **>(&packed),
            size_t(rows) * (columns / QK8_1) * sizeof(block_q8_1)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    if (needPlanar && FastllmCudaTryMalloc(&planes, FastllmGgufPlanarBytes(rows, columns)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        if (packed) FastllmCudaFree(packed);
        return false;
    }
    if (hooks.preparing) hooks.preparing();
    const auto stream = cudaStreamPerThread;
    if (needPlanar && needPacked) {
        quantize_q8_1<half, false, false, true><<<dim3((columns+255)/256, rows), 256, 0, stream>>>(
            static_cast<const half *>(input.cudaData), packed, columns, columns, 0, 0, 0, 1, planes);
    } else if (needPlanar) {
        FastllmGgufQuantizePlanar(input.cudaData, 1, planes, rows, columns, stream);
    } else if (input.dataType == fastllm::BFLOAT16) {
        quantize_row_q8_1_cuda(static_cast<const __nv_bfloat16 *>(input.cudaData), packed,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), packed,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    }
    if (hooks.prepared) hooks.prepared();
    const bool paired = GgufTryProjectionPair(input, weights, outputs, count, rows, columns, planes, packed, stream);
    if (paired && hooks.projected) {
        for (int i = 0; i < count; ++i) hooks.projected(i);
    }
    ggml_backend_cuda_context ctx;
    for (int i = 0; !paired && i < count; ++i) {
        if (planar[i]) {
            FastllmGgufProjectPlanar(weights[i]->ggmlType, 0, weights[i]->cudaData, nullptr,
                planes, outputs[i]->cudaData, rows, columns, weights[i]->dims[0], weights[i]->dims[0], stream);
        } else if (input.dataType == fastllm::BFLOAT16) {
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, (ggml_type)weights[i]->ggmlType,
                columns, weights[i]->dims[0], 1, 0, 0, 0, 0,
                (const char *)weights[i]->cudaData, (const char *)packed,
                static_cast<__nv_bfloat16 *>(outputs[i]->cudaData), nullptr,
                0, weights[i]->dims[0], rows, columns, stream);
        } else {
            GgufProjectFromQ8<0>(packed, *weights[i], static_cast<half *>(outputs[i]->cudaData), rows, columns, stream);
        }
        if (hooks.projected) hooks.projected(i);
    }
    // The caller has joined every consumer before shared scratch is recycled.
    if (packed) FastllmCudaFree(packed);
    if (planes) FastllmCudaFree(planes);
    return true;
}

// Share one quantization and one projection launch, including mixed formats.
static bool GgufTryPlanarGateUp(const void *input, const void *gate, const void *up,
        void *output, int gateType, int upType, int rows, int columns, int outputs) {
#if defined(USE_ROCM)
    return false;
#else
    if (!GgufPlanarProjectionShape(gateType, rows, columns, outputs) ||
        !GgufPlanarProjectionShape(upType, rows, columns, outputs)) return false;
    void *workspace = nullptr;
    if (FastllmCudaTryMalloc(&workspace, FastllmGgufPlanarBytes(rows, columns)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    const bool quantized = FastllmGgufQuantizePlanar(input, 1, workspace, rows, columns, stream);
    const bool projected = quantized && FastllmGgufGateUpPlanar(gateType, upType, gate, up, workspace,
        output, rows, columns, outputs, outputs, stream);
    FastllmCudaFree(workspace);
    return projected;
#endif
}

bool FastllmCudaGGUFMixedGateUp(const fastllm::Data &input,
        fastllm::Data &gate, fastllm::Data &up, fastllm::Data &output) {
    if (HasDenseSoaLayout(gate) || HasDenseSoaLayout(up)) return false;
    if (gate.dims != up.dims ||
        !GgufSharedProjectionCanRun(input, gate, output) ||
        !GgufSharedProjectionCanRun(input, up, output)) return false;
    const int columns = input.dims.back(), rows = input.Count(0)/columns;
    if (GgufTryPlanarGateUp(input.cudaData, gate.cudaData, up.cudaData,
            output.cudaData, gate.ggmlType, up.ggmlType, rows, columns, gate.dims[0])) return true;
    block_q8_1 *q8 = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&q8),
            size_t(rows)*(columns/QK8_1)*sizeof(block_q8_1)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), q8,
        columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    GgufProjectFromQ8<0>(q8, gate, static_cast<half *>(output.cudaData), rows, columns, stream);
    // The up projection reads the rounded FP16 gate already stored here.
    // Its epilogue preserves both the SiLU and projection rounding boundaries.
    GgufProjectFromQ8<2>(q8, up, static_cast<half *>(output.cudaData), rows, columns, stream);
    FastllmCudaFree(q8);
    return true;
}

bool FastllmCudaHalfGgufGateUpSiluMul(
        const fastllm::Data &input,
        fastllm::Data &gateWeight,
        fastllm::Data &upWeight,
        fastllm::Data &output,
        int n, int m, int k) {
    if (HasDenseSoaLayout(gateWeight) || HasDenseSoaLayout(upWeight)) return false;
    if (n <= 0 || n > MMVQ_MAX_BATCH_SIZE || m <= 0 || k <= 0 ||
        m % QK8_1 != 0 || input.dataType != fastllm::DataType::FLOAT16 ||
        gateWeight.dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
        upWeight.dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
        gateWeight.cudaData == nullptr || upWeight.cudaData == nullptr) {
        return false;
    }

    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);
    if (cudaInput == nullptr || cudaOutput == nullptr) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;

    // The batch-8 verifier is faster through the tensor-core MMQ path.  Keep
    // this at the fused gate/up boundary so both projections avoid falling
    // back to the high-register-pressure multi-row MMVQ kernel.
    if (n == 8) {
        half *upOutput = (half*)FastllmCudaMalloc(
            (size_t)n * k * sizeof(half));
        if (upOutput != nullptr) {
            const bool gateMmq = FastllmCudaHalfMatMulGGUFMMQ(
                cudaInput, gateWeight.cudaData, cudaOutput,
                gateWeight.ggmlType, n, m, k, stream);
            const bool upMmq = gateMmq && FastllmCudaHalfMatMulGGUFMMQ(
                cudaInput, upWeight.cudaData, upOutput,
                upWeight.ggmlType, n, m, k, stream);
            if (gateMmq && upMmq) {
                const int elements = n * k;
                constexpr int threads = 256;
                FastllmGgufHalfSiluMulKernel<<<
                    (elements + threads - 1) / threads,
                    threads, 0, stream>>>(cudaOutput, upOutput, elements);
                FastllmCudaFree(upOutput);
                FastllmCudaFinishInput(input, cudaInput);
                FastllmCudaFinishOutput(output, cudaOutput);
                return true;
            }
            FastllmCudaFree(upOutput);
        }
    }

    if (gateWeight.ggmlType != upWeight.ggmlType &&
        FastllmCudaGGUFMixedGateUp(input, gateWeight, upWeight, output)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (gateWeight.ggmlType == upWeight.ggmlType &&
        FastllmCudaHalfGgufGateUpSiluMulMMVQ(
            cudaInput, gateWeight.cudaData, upWeight.cudaData, cudaOutput,
            gateWeight.ggmlType, n, m, k, stream)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (!get_has_vec_dot_q_cuda((ggml_type)gateWeight.ggmlType) ||
        !get_has_vec_dot_q_cuda((ggml_type)upWeight.ggmlType)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }

    block_q8_1 *q8Input = (block_q8_1*)FastllmCudaMalloc(
        (size_t)n * (m / QK8_1) * sizeof(block_q8_1));
    if (q8Input == nullptr) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }

    quantize_row_q8_1_cuda(
        cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream);

    const bool fusedMmvq = n == 1 &&
        gateWeight.ggmlType == upWeight.ggmlType &&
        FastllmDispatchGgufFusedGateUpMmvq(
            (ggml_type)gateWeight.ggmlType,
            gateWeight.cudaData, upWeight.cudaData,
            q8Input, cudaOutput, m, k, stream);

    if (!fusedMmvq) {
        half *upOutput = (half*)FastllmCudaMalloc(
            (size_t)n * k * sizeof(half));
        if (upOutput == nullptr) {
            FastllmCudaFree(q8Input);
            FastllmCudaFinishInput(input, cudaInput);
            FastllmCudaFinishOutput(output, cudaOutput);
            return false;
        }

        ggml_backend_cuda_context ctx;
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)gateWeight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char*)gateWeight.cudaData, (char*)q8Input, cudaOutput, nullptr,
            0, k, n, m, stream);
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)upWeight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char*)upWeight.cudaData, (char*)q8Input, upOutput, nullptr,
            0, k, n, m, stream);

        const int elements = n * k;
        constexpr int threads = 256;
        FastllmGgufHalfSiluMulKernel<<<
            (elements + threads - 1) / threads,
            threads, 0, stream>>>(cudaOutput, upOutput, elements);
        FastllmCudaFree(upOutput);
    }

    FastllmCudaFree(q8Input);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaHalfGgufMergedGateUpSiluMul(
        const fastllm::Data &input,
        fastllm::Data &weight,
        fastllm::Data &output,
        int n, int m, int k) {
    if (HasDenseSoaLayout(weight)) return false;
    const ggml_type type = (ggml_type)weight.ggmlType;
    if (GgufPlanarProjectionShape(type, n, m, k) &&
        input.dataType == fastllm::FLOAT16 && output.dataType == fastllm::FLOAT16 &&
        weight.dataType == fastllm::DATA_GGUF_FORMAT &&
        GgufDenseLocal(input) && GgufDenseLocal(output) &&
        input.dims.back() == m && input.Count(0) == size_t(n)*m &&
        output.dims.back() == k && output.Count(0) == size_t(n)*k &&
        weight.dims == std::vector<int>({2*k,m}) &&
        weight.dataDevice == fastllm::DataDevice::CUDA && weight.cudaData && !weight.multiDeviceData &&
        (weight.dataDeviceIds.empty() || (weight.dataDeviceIds.size() == 1 &&
            weight.dataDeviceIds[0] == FastllmCudaGetDevice())) &&
        !GgufOverlap(input,output) && !GgufOverlap(weight,output)) {
        const auto *tensor = static_cast<const ggml_tensor *>(weight.ggmlTensor);
        int major = 0;
        if (tensor && tensor->type == type &&
            tensor->ne[0] == m && tensor->ne[1] == 2*k &&
            tensor->nb[0] == ggml_type_size(type) && tensor->nb[1] == ggml_row_size(type,m) &&
            (n != 8 || weight.forceGGUFFp32Dequant ||
                (cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,FastllmCudaGetDevice()) == cudaSuccess && major < 10))) {
            const char *up = static_cast<const char *>(weight.cudaData)+size_t(k)*ggml_row_size(type,m);
            if (GgufTryPlanarGateUp(input.cudaData,weight.cudaData,up,output.cudaData,
                    type,type,n,m,k)) return true;
        }
    }
    if (n != 1 || m <= 0 || k <= 0 || m % QK8_1 != 0 ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        weight.dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
        weight.cudaData == nullptr) {
        return false;
    }

    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);
    if (cudaInput == nullptr || cudaOutput == nullptr) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;
    const size_t rowBytes = ggml_row_size(type, m);
    const char *gateWeight = (const char*)weight.cudaData;
    const char *upWeight = gateWeight + (size_t)k * rowBytes;
    if (FastllmCudaHalfGgufGateUpSiluMulMMVQ(
            cudaInput, gateWeight, upWeight, cudaOutput,
            weight.ggmlType, n, m, k, stream)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (!get_has_vec_dot_q_cuda(type)) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }

    block_q8_1 *q8Input = (block_q8_1*)FastllmCudaMalloc(
        (size_t)(m / QK8_1) * sizeof(block_q8_1));
    if (q8Input == nullptr) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return false;
    }
    quantize_row_q8_1_cuda(
        cudaInput, q8Input, m, 1, 1, m, GGML_TYPE_Q8_1, stream);
    const bool launched = FastllmDispatchGgufFusedGateUpMmvq(
        type, gateWeight, upWeight, q8Input, cudaOutput,
        m, k, stream);

    FastllmCudaFree(q8Input);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return launched;
}

bool FastllmCudaBFloat16MatMulGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return FastllmCudaBFloat16MatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        __nv_bfloat16 *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(__nv_bfloat16));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2Bf16Kernel <<<(k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(__nv_bfloat16));
        }
        checkCudaErrors("Error: CUDA error when moving bias (bf16) to device!", state);
        weight.extraCudaHalfData.push_back((void *)cudaBiasData);
    }

    __nv_bfloat16 *cudaBiasData = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *)weight.extraCudaHalfData[0];
    __nv_bfloat16 *cudaInput = (__nv_bfloat16 *)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16 *)FastllmCudaPrepareOutput(output);
    block_q8_1 *q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    const ggml_type ggufType = (ggml_type)weight.ggmlType;
    cudaStream_t stream = cudaStreamPerThread;
#if !defined(USE_ROCM)
    if (n >= 1 && n <= MMVQ_MAX_BATCH_SIZE &&
        TryDenseSoa32Project<__nv_bfloat16, __nv_bfloat16, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<__nv_bfloat16>(cudaInput, weight, cudaOutput, n, m, k, stream, false);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(output, cudaOutput);
        return true;
    }
#endif
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        FastllmGGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceDequant = n != 1 && weight.forceGGUFFp32Dequant &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequant = ggml_get_to_bf16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda(ggufType);
    const bool usedMmq = !forceDequant && !allowSmallMmvq &&
        FastllmCudaBFloat16MatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    const bool usedExtendedMmvq = (!forceDequant || allowSmallMmvq) && !usedMmq &&
        FastllmCudaBFloat16MatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);

    const bool usedDirectGemv = n == 1 && !usedMmq && !usedExtendedMmvq && !has_vec_dot &&
        FastllmGgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
        (forceDequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequant != nullptr) {
        auto handle = getFastllmCublasHandle();
        FastllmGGUFDequantWorkspace scratch(weight, "BF16 GEMM", m, k, sizeof(__nv_bfloat16));
        FastllmGGUFDequantGemm(
                cudaInput, weight, cudaOutput, n, m, k,
                scratch.data, scratch.bytes, dequant, handle, stream);
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq) {
        q8Input = (block_q8_1 *)FastllmCudaMalloc(n * m * sizeof(__nv_bfloat16));
        quantize_row_q8_1_cuda(
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl(
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char *)weight.cudaData,
                (char *)(q8Input + i * (m / QK8_1)),
                cudaOutput + i * k,
                nullptr,
                0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl(
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char *)weight.cudaData,
                (char *)(q8Input + i * (m / QK8_1)),
                cudaOutput + i * k,
                nullptr,
                0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)weight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char *)weight.cudaData, (char *)q8Input, cudaOutput, nullptr,
            0, k, n, m, stream
        );
    }

    if (bias.dims.size() > 0) {
        FastllmCudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        FastllmCudaFree(q8Input);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);

    return true;
}

template <typename T>
struct FastllmMoeGGUFTraits;

template <>
struct FastllmMoeGGUFTraits<half> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::FLOAT16;
    __device__ __forceinline__ static float toFloat(half value) {
        return __half2float(value);
    }
    __device__ __forceinline__ static half fromFloat(float value) {
        return __float2half_rn(value);
    }
};

template <>
struct FastllmMoeGGUFTraits<__nv_bfloat16> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::BFLOAT16;
    __device__ __forceinline__ static float toFloat(__nv_bfloat16 value) {
        return __bfloat162float(value);
    }
    __device__ __forceinline__ static __nv_bfloat16 fromFloat(float value) {
        return __float2bfloat16_rn(value);
    }
};

template <>
struct FastllmMoeGGUFTraits<float> {
    static constexpr fastllm::DataType dataType = fastllm::DataType::FLOAT32;
    __device__ __forceinline__ static float toFloat(float value) {
        return value;
    }
    __device__ __forceinline__ static float fromFloat(float value) {
        return value;
    }
};

template <typename T>
static __global__ void FastllmMoeGGUFReduceKernel(const T *partOutput, T *output, const float *scores,
                                                  int topk, int hidden) {
    int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st >= hidden) {
        return;
    }

    float value = 0.0f;
    for (int j = 0; j < topk; j++) {
        value += FastllmMoeGGUFTraits<T>::toFloat(partOutput[(size_t)j * hidden + st]) * scores[j];
    }
    output[st] = FastllmMoeGGUFTraits<T>::fromFloat(value);
}

static size_t FastllmMoeGGUFQ8Bytes(int rows, int cols) {
    return (size_t)rows * (cols / QK8_1) * sizeof(block_q8_1);
}

template <typename T>
static void FastllmMoeGGUFMatMulQ8(ggml_type type, const void *weight, const block_q8_1 *q8Input,
                                   T *output, int m, int k) {
    ggml_backend_cuda_context ctx;
    ggml_cuda_op_mul_mat_vec_q_impl(
        ctx, type, m, k, 1,
        0, 0, 0, 0,
        (const char*)weight, (const char*)q8Input, output, nullptr,
        0, k, 1, m, nullptr
    );
}

static bool FastllmMoeGGUFCanRunWeight(const fastllm::Data *weight, int m, int k) {
    if (weight == nullptr || weight->dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
        weight->ggmlType < 0 || weight->cudaData == nullptr ||
        weight->dims.size() != 2 || weight->dims[0] != k || weight->dims[1] != m) {
        return false;
    }
    ggml_type type = (ggml_type)weight->ggmlType;
    return get_has_vec_dot_q_cuda(type) && m % ggml_blck_size(type) == 0;
}

template <typename T>
static bool FastllmCudaTypedMergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1,
                                               fastllm::Data &output, fastllm::Data **gateups,
                                               fastllm::Data **downs, const float *scores,
                                               bool scoresOnCuda, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || scores == nullptr ||
        gateups == nullptr || downs == nullptr ||
        input.dataType != FastllmMoeGGUFTraits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        hidden % QK8_1 != 0 || inter % QK8_1 != 0) {
        return false;
    }

    for (int j = 0; j < topk; j++) {
        if (!FastllmMoeGGUFCanRunWeight(gateups[j], hidden, inter * 2) ||
            !FastllmMoeGGUFCanRunWeight(downs[j], inter, hidden)) {
            return false;
        }
    }

    fastllm::Data gateOutput;
    gateOutput.dataDevice = input.dataDevice;
    gateOutput.dataDeviceIds = input.dataDeviceIds;
    gateOutput.dataType = FastllmMoeGGUFTraits<T>::dataType;
    gateOutput.Resize({topk, inter * 2});
    gateOutput.Allocate(false);

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = FastllmMoeGGUFTraits<T>::dataType;
    w1.Resize({topk, inter});
    w1.Allocate(false);

    fastllm::Data downOutput;
    downOutput.dataDevice = input.dataDevice;
    downOutput.dataDeviceIds = input.dataDeviceIds;
    downOutput.dataType = FastllmMoeGGUFTraits<T>::dataType;
    downOutput.Resize({topk, hidden});
    downOutput.Allocate(false);

    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = FastllmMoeGGUFTraits<T>::dataType;
    output.Resize({1, hidden});
    output.Allocate(false);

    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaGate = (T*)FastllmCudaPrepareOutput(gateOutput);
    T *cudaW1 = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaDown = (T*)FastllmCudaPrepareOutput(downOutput);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    block_q8_1 *q8Input = (block_q8_1*)FastllmCudaMalloc(FastllmMoeGGUFQ8Bytes(1, hidden));
    quantize_row_q8_1_cuda(cudaInput, q8Input, hidden, 1, 1, hidden, GGML_TYPE_Q8_1, nullptr);

    for (int j = 0; j < topk; j++) {
        FastllmMoeGGUFMatMulQ8((ggml_type)gateups[j]->ggmlType, gateups[j]->cudaData, q8Input,
                               cudaGate + (size_t)j * inter * 2, hidden, inter * 2);
    }

    FastllmCudaSwiglu(gateOutput, w1);

    block_q8_1 *q8W1 = (block_q8_1*)FastllmCudaMalloc(FastllmMoeGGUFQ8Bytes(topk, inter));
    quantize_row_q8_1_cuda(cudaW1, q8W1, inter, topk, 1, inter, GGML_TYPE_Q8_1, nullptr);
    for (int j = 0; j < topk; j++) {
        FastllmMoeGGUFMatMulQ8((ggml_type)downs[j]->ggmlType, downs[j]->cudaData,
                               q8W1 + (size_t)j * (inter / QK8_1),
                               cudaDown + (size_t)j * hidden, inter, hidden);
    }

    const float *cudaScores = scores;
    float *ownedCudaScores = nullptr;
    if (!scoresOnCuda) {
        ownedCudaScores = (float*)FastllmCudaMalloc((size_t)topk * sizeof(float));
        FastllmCudaCopyFromHostToDevice(ownedCudaScores, (void*)scores, (size_t)topk * sizeof(float));
        cudaScores = ownedCudaScores;
    }

    int threadPerBlock = 256;
    FastllmMoeGGUFReduceKernel<T><<<(hidden - 1) / threadPerBlock + 1, threadPerBlock>>>(
        cudaDown, cudaOutput, cudaScores, topk, hidden);

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);

    if (ownedCudaScores != nullptr) {
        FastllmCudaFree(ownedCudaScores);
    }
    FastllmCudaFree(q8W1);
    FastllmCudaFree(q8Input);
    return true;
}

bool FastllmCudaFloatMergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1,
                                        fastllm::Data &output, fastllm::Data **gateups,
                                        fastllm::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEGGUFBatch1<float>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool FastllmCudaHalfMergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1,
                                       fastllm::Data &output, fastllm::Data **gateups,
                                       fastllm::Data **downs, const float *scores,
                                       bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEGGUFBatch1<half>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1,
                                           fastllm::Data &output, fastllm::Data **gateups,
                                           fastllm::Data **downs, const float *scores,
                                           bool scoresOnCuda, int topk, int hidden, int inter) {
    return FastllmCudaTypedMergeMOEGGUFBatch1<__nv_bfloat16>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}
