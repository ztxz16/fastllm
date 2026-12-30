#ifndef FASTLLM_CUDA_CUH
#define FASTLLM_CUDA_CUH

#include "fastllm.h"
#include "parallel/prefill_combine.h"
#include <unordered_set>

// Device-resident request/chunk offsets shared by the ragged GDN frontend,
// recurrent kernels, and output layout conversion.  The backing storage is
// owned by a per-worker CUDA cache; callers must only retain this view until
// the next call made by the same worker with different sequence lengths.
struct FastllmCudaRaggedGdnMetadataView {
    const int *tokenOffsets = nullptr;
    const int *chunkOffsets = nullptr;
    const int *chunkTokenBases = nullptr;
    const int *chunkValidTokens = nullptr;
    int batch = 0;
    int totalTokens = 0;
    int totalChunks = 0;
    int maxChunks = 0;
    int maxPaddedTokens = 0;
};

// One independently positioned decode request. Tensor storage remains owned
// by the caller until its CUDA stream has consumed the batch.
struct FastllmCudaV41AttentionRequest {
    const fastllm::Data *q, *chunkKV, *ringKV, *compressedKV, *indices;
    fastllm::Data *output;
    int startPos;
};

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_profiler_api.h>
#include <cuda.h>
#include <stdio.h>
#include <vector>
#include <chrono>
#include <map>
#include <memory>

#define checkCudaErrors(message, val) showError(val, message, __FILE__, __LINE__)
void showError(cudaError_t result, char const* const message, const char* const file, int const line);

#ifdef USE_ROCM
#include "fastllm-hip.h"
#endif

#if !defined(USE_ROCM)
// CUDA 13 adds edge metadata to the capture dependency APIs. These callers
// use ordinary full dependencies, so no edge metadata is needed.
#if CUDART_VERSION >= 11030
inline cudaError_t FastllmCudaStreamGetCaptureDependencies(cudaStream_t stream,
        cudaStreamCaptureStatus *status, cudaGraph_t *graph,
        const cudaGraphNode_t **dependencies, size_t *count) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, dependencies, nullptr, count);
#elif CUDART_VERSION >= 12000
    return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, dependencies, count);
#else
    return cudaStreamGetCaptureInfo_v2(stream, status, nullptr, graph, dependencies, count);
#endif
}

inline cudaError_t FastllmCudaStreamUpdateCaptureDependencies(cudaStream_t stream,
        cudaGraphNode_t *dependencies, size_t count, unsigned int flags) {
#if CUDART_VERSION >= 13000
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, nullptr, count, flags);
#else
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, count, flags);
#endif
}
#endif

#include "fastllm-cuda-graph-api.cuh"
#endif

#define CUDA_MAX(a, b) ((a) > (b) ? (a) : (b))

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 // support tensor core
#include "mma.h"
using namespace nvcuda;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
#define CUDA_NO_TENSOR_CORE
#endif

typedef union __align__(16) {
    uint2 in;
    uint8_t out[8];
} union_char8;

typedef union __align__(16) {
    uint32_t in;
    uint8_t out[4];
} union_char4;

typedef union __align__(16) _union_half_4 {
    uint2 in;
    half out[4];
    half2 out2[2];
    __device__ _union_half_4() {
      // Do nothing
    }
} union_half4;

typedef union __align__(16) _union_half_8 {
    uint4 in;
    half out[8];
    half2 out2[4];
    __device__ _union_half_8() {
      // Do nothing
    }
} union_half8;
#else
typedef void* cublasHandle_t;
#endif

std::vector <long long> FastllmCudaGetFreeSizes();
long long FastllmCudaGetFreeSize();
bool FastllmCudaGetMemoryInfo(int device, uint64_t &freeBytes, uint64_t &totalBytes);
std::vector <long long> FastllmCudaGetTotalSizes();

// One owner per serial graph family and GPU. The caller must serialize replay
// of graphs sharing this workspace; unrelated graph families remain isolated.
class FastllmCudaLinearGraphScope {
public:
    explicit FastllmCudaLinearGraphScope(std::shared_ptr<void> &workspace);
    ~FastllmCudaLinearGraphScope();
    FastllmCudaLinearGraphScope(const FastllmCudaLinearGraphScope &) = delete;
    FastllmCudaLinearGraphScope &operator=(const FastllmCudaLinearGraphScope &) = delete;
private:
    std::shared_ptr<void> previous;
};

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])
#define FETCH_FLOAT2(pointer) (reinterpret_cast<float2*>(&(pointer))[0])

#ifdef  __cplusplus
extern "C" {
#endif

struct CudaInfos {
    int cudaArch;
    bool hasTensorCore;

    CudaInfos ();
};

const size_t ST128_FP16_COUNT = 8;

CudaInfos *getCudaInfos();

// FlashInfer attention requires compute capability >= 7.5 (Turing+).
bool FastllmCudaFlashInferSupported();
// BF16 FlashInfer kernels additionally require SM80; FP16 remains available
// from SM75. Other compute types are rejected.
bool FastllmCudaFlashInferDataTypeSupported(fastllm::DataType dataType);

void *FastllmCudaPrepareInput(const fastllm::Data &input);
void *FastllmCudaPrepareOutput(fastllm::Data &output);
void FastllmCudaFinishInput(const fastllm::Data &input, void *data);
void FastllmCudaFinishOutput(fastllm::Data &output, void *data);
cublasHandle_t getFastllmCublasHandle();
// Separate, immutable precision mode for BF16 output with FP32 reductions.
// Returns null if unsupported or first requested during graph capture.
cublasHandle_t getFastllmCublasFp32ReductionHandle();

void FastllmCudaPickInput(uint8_t *input, uint8_t *partInput, int rows, int cols, int *cudaIndex);
void FastllmCudaPickOutputFloat(float *partOutput, float *output, int rows, int cols, int *index, float *scales);
void FastllmCudaPickOutput(uint8_t *partOutput, uint8_t *output, int rows, int cols, int *index, float *scales, fastllm::DataType dataType);
void FastllmCudaFilterExpertParallelRoutes(int32_t *ids, int count, int rank, int worldSize);

void DeviceSync();
void ForceDeviceSync();
void FastllmCudaSyncCurrentThreadStream();
void FastllmInitCublas(void);

void *FastllmCudaStreamCreate(bool nonBlocking = true);
void *FastllmCudaStreamCreateHighPriority(bool nonBlocking = true);
void FastllmCudaStreamDestroy(void *stream);
void FastllmCudaStreamSynchronize(void *stream);
// Acquire/release a pooled low-priority non-blocking stream for background
// KV/PD transfers so active decode/compute graphs retain SM scheduling priority.
void *FastllmCudaAcquireLowPriorityStream(int device = -1);
void FastllmCudaReleaseLowPriorityStream(int device, void *stream);

void *FastllmCudaEventCreate();
void *FastllmCudaEventCreateTiming();
void FastllmCudaEventDestroy(void *event);
void FastllmCudaEventRecord(void *event, void *stream = nullptr);
void FastllmCudaEventRecordCurrentThread(void *event);
bool FastllmCudaEventRecordExternalCurrentThread(void *event);
void FastllmCudaEventSynchronize(void *event);
bool FastllmCudaEventComplete(void *event);
float FastllmCudaEventElapsedTime(void *start, void *end);
void FastllmCudaStreamWaitEvent(void *stream, void *event);
void FastllmCudaCurrentThreadStreamWaitEvent(void *event);

bool FastllmCudaGraphBeginCapture();
// Register a stream joined to an existing capture by a cross-device event.
// Its temporary allocations must be retained by the same graph memory pool.
bool FastllmCudaGraphJoinCapture();
// Resolve per-device process-lifetime graph sentinels before any stream in a
// multi-GPU capture has begun. Calling cudaMalloc after the first rank starts
// capture invalidates that rank even when the allocation targets another GPU.
bool FastllmCudaGraphPrepareCaptureDevice();
bool FastllmCudaGraphEndCapture(void **graph);
bool FastllmCudaGraphInstantiate(void *graph, void **exec);
// Compose captured children in order, preserving their stream dependencies.
bool FastllmCudaGraphCompose(const void *const *children, int count,
                             void **outGraph, void **outExec);
bool FastllmCudaTensorParallelGreedyGatherGraphCreate(
        int rootDevice, int ranks,
        const void *const *ids, const void *const *scores,
        void *cudaGather, void *hostGather,
        size_t rankBytes, size_t scoreBase, size_t totalBytes,
        void **exec);
bool FastllmCudaGraphLaunch(void *exec);
bool FastllmCudaGraphLaunchOnStream(void *exec, void *stream);
void FastllmCudaGraphDestroy(void *graph);
// 清掉当前线程粘着的 CUDA 运行时错误（捕获失败后回退到逐算子之前必须调用）
void FastllmCudaClearLastError();
void FastllmCudaGraphExecDestroy(void *exec);
const char *FastllmCudaGraphLastError();
bool FastllmCudaGraphIsCapturing();
// Hot-path query for FastLLM-managed captures. When CUDA Graph is disabled
// and no capture has been observed on this thread, this avoids a CUDA runtime
// call. External capturers should call the exact query above once first.
bool FastllmCudaGraphIsCapturingFast();
// For owned worker streams whose captures always use FastLLM's begin/end
// wrappers. Returns the previous mode so callers can restore it on exit.
bool FastllmCudaGraphSetManagedCaptureOnly(bool enabled);
bool FastllmCudaGraphCaptureInvalidated();
// Register an existing pool allocation used directly by a managed capture.
void FastllmCudaGraphRetainPoolBuffers(void *const *buffers, size_t count);
// Give pointer-batched kernels a stable, bounded set of device pointer tables
// while warming/capturing one whole-step graph. Scopes may be nested and must
// be balanced on the same host thread.
void FastllmCudaGraphPointerTablesBegin(const void *owner);
void FastllmCudaGraphPointerTablesEnd();

// MoE graph markers are emitted only while the per-thread stream is being
// captured. After capture, the optimizer rewires the sequential region into
// shared/routed expert branches and removes every marker node. CUDA does not
// allow node removal from graphs containing allocation/free nodes; in that
// case the optimizer leaves the graph untouched. The caller may retain that
// serial graph or capture again with markers disabled.
static constexpr int FASTLLM_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS = -2;
static constexpr int FASTLLM_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS =
    FASTLLM_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS;
bool FastllmCudaGraphSetQwen35MoeMarkersEnabled(bool enabled);
void FastllmCudaGraphMarkQwen35MoeFork(int layer);
void FastllmCudaGraphMarkQwen35MoeSharedDone(int layer);
void FastllmCudaGraphMarkQwen35MoeRoutedBegin(int layer);
void FastllmCudaGraphMarkQwen35MoeJoin(int layer);
// Returns the number of parallelized layers, the recapture status above, or
// -1 on an invalid graph/runtime error.
int FastllmCudaGraphOptimizeQwen35Moe(void *graph);
bool FastllmCudaGraphQwen35MoeSelfTest();

// Model-neutral aliases. The four markers describe two independent regions:
// fork -> first -> firstDone -> secondBegin -> second -> join. The optimizer
// removes the markers and makes both regions depend on the fork input, while
// the join depends on both region tails. Region ids only need to be unique in
// one captured graph. Keep the Qwen3.5 entry points for source/ABI
// compatibility.
// Callers must keep persistent branch buffers disjoint. Within a graph pool,
// temporary reuse and collectives in both branches retain serial dependencies.
// Begin an independent two-branch region in an owned capture pool. The
// negative id is unique in this capture; warmup records branch scratch needs.
// Zero means neither capture nor allocation recording is active.
// Unlike the conservative legacy markers, second-branch temporary allocations
// cannot reuse first-branch scratch until the join. Persistent inputs/outputs
// must still be disjoint; shared library workspaces retain serial dependencies.
int FastllmCudaGraphBeginIndependentRegion();
void FastllmCudaGraphRecordCollective();
void FastllmCudaGraphRecordSharedResource(void *workspace);
inline bool FastllmCudaGraphSetParallelMarkersEnabled(bool enabled) {
    return FastllmCudaGraphSetQwen35MoeMarkersEnabled(enabled);
}
inline void FastllmCudaGraphMarkParallelFork(int region) {
    FastllmCudaGraphMarkQwen35MoeFork(region);
}
inline void FastllmCudaGraphMarkParallelFirstDone(int region) {
    FastllmCudaGraphMarkQwen35MoeSharedDone(region);
}
inline void FastllmCudaGraphMarkParallelSecondBegin(int region) {
    FastllmCudaGraphMarkQwen35MoeRoutedBegin(region);
}
inline void FastllmCudaGraphMarkParallelJoin(int region) {
    FastllmCudaGraphMarkQwen35MoeJoin(region);
}
inline int FastllmCudaGraphOptimizeParallelRegions(void *graph) {
    return FastllmCudaGraphOptimizeQwen35Moe(graph);
}
// CUDA graph 捕获期间，算子内部仍会从 FastLLM 内存池申请并归还临时块。
// 捕获结束后 Graph 会长期保存这些地址，因此需要把已归还、但被 Graph 引用的
// 内存池块保留到 Graph 销毁。Begin/End 之间允许正常复用，以保持逐层 workspace
// 的峰值而不是把整步所有临时张量累加起来。
bool FastllmCudaGraphMemoryPoolBegin();
bool FastllmCudaGraphMemoryPoolActive();
bool FastllmCudaGraphMemoryPoolEnd(std::vector<void*> &reservedPointers);
void FastllmCudaGraphMemoryPoolAbort();
void FastllmCudaGraphMemoryPoolRelease(const std::vector<void*> &reservedPointers);
// Returns a valid device address only after an allocation failure in a managed
// whole-step capture. Kernels may retain this address while the failed capture
// is completed and discarded, but it must never be launched or freed by Data.
bool FastllmCudaGraphGetAllocationFailurePlaceholder(void **ptr);

// 线程级 CUDA 错误标志：showError 报错时置位；graph 捕获路径用于错误熔断。
void FastllmCudaClearThreadError();
void FastllmCudaSetThreadError();
bool FastllmCudaGetThreadError();
void FastllmCudaClearGraphError();
bool FastllmCudaGetGraphError();

// Best-effort warmup reserve allocation.  Returns the number of blocks added
// and preserves every existing pool entry when a later block cannot be
// allocated.  Capacity failures are reported to the caller without poisoning
// the CUDA thread/graph error flags, so the caller can restore its state and
// fail startup cleanly.
int FastllmCudaTryMallocBigBuffers(size_t size, int count);
void FastllmCudaMallocBigBuffer(size_t size);
void FastllmCudaClearBigBuffer();
// Bounded workspace reuse for models that explicitly opt in between forwards.
void FastllmCudaTrimBigBuffer();
void FastllmCudaClearBigBufferCurrentDevice();
void FastllmCudaClearBigBufferAll();
#ifdef __CUDACC__
cudaError_t FastllmCudaCheckedMalloc(void **ret, size_t size, const char *file, int line);
cudaError_t FastllmCudaCheckedFree(void *ret);
#endif
enum FastllmCudaTryMallocResult {
    FASTLLM_CUDA_TRY_MALLOC_SUCCESS = 0,
    FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE = 1,
    FASTLLM_CUDA_TRY_MALLOC_ERROR = 2,
};
// Optional pooled/direct allocations for acceleration workspaces. A capacity
// failure (including a frozen allocator pool miss) leaves the CUDA thread and
// graph error flags unchanged so the caller can use a safe fallback. Other
// CUDA failures retain the ordinary allocator's error reporting.
FastllmCudaTryMallocResult FastllmCudaTryMalloc(void **ret, size_t size);
FastllmCudaTryMallocResult FastllmCudaTryDirectMalloc(void **ret, size_t size);
void *FastllmCudaMalloc(size_t size);
void FastllmCudaForceFree(void *ret);
// Return a pooled allocation after all work already submitted to stream has
// completed. The allocation is detached from its Data owner immediately but is
// not eligible for pool reuse until the recorded stream event is ready. Returns
// false for non-pooled allocations or while CUDA Graph capture owns the
// ordinary free path.
#ifdef __CUDACC__
bool FastllmCudaFreeAfterStream(void *ret, cudaStream_t stream);
#endif
// Convenience wrapper for cudaStreamPerThread.
bool FastllmCudaFreeAfterCurrentThreadStream(void *ret);
void FastllmCudaFree(void *ret);
void DisableCudaMalloc();
// 由 multicuda 在 NCCL 初始化成功后置位；置位后真实 cudaMalloc 前会先排空在途 NCCL 集合通信，
// 规避 cudaMalloc 与 NCCL 主机 proxy 争用 CUDA 驱动锁导致的跨 rank 死锁。
void FastllmCudaSetNcclActive(bool value);
// 控制 NCCL 集合通信是否「发射后立即同步」。默认 true（权重加载/warmup 阶段防死锁），
// warmup 成功结束后由 basellm 置 false 以恢复稳态解码吞吐。
void FastllmCudaSetNcclForceSync(bool value);
bool FastllmCudaGetNcclForceSync();
void FastllmCudaSetWeightSlabBytes(size_t bytes);
size_t FastllmCudaGetWeightSlabBytes();
void *FastllmCudaMallocModelWeight(size_t size, const std::string &name);
void *FastllmCudaMallocModelWeightGrouped(size_t size, const std::string &name,
    bool transientExpert, bool releasableSource = false);
bool FastllmCudaIsWeightSlabPointer(const void *pointer);
void FastllmCudaMemPoolStats();
void * FastllmCudaDirectMalloc(size_t size);
void FastllmCudaDirectFree(void *ret);
void FastllmCudaMemset0(void *ret, size_t size);
void FastllmCudaMemset0AsyncCurrentThread(void *ret, size_t size);

// Borrow a per-device temporary CUDA buffer for short-lived intermediate data.
// Reuses an existing FlashInfer float workspace when it fits. Otherwise eager
// calls share a growable buffer. Graph callers pass outOwn so warmup can reserve
// pool storage and registered capture can pin it for the lifetime of the graph.
// Pass the returned ownership flag to Release after the last use on the stream.
void *FastllmBorrowCudaTempBuffer(size_t needBytes, size_t *outBytes, bool *outOwn);
void FastllmReleaseCudaTempBuffer(void *ptr, bool own);

// 借用 FlashInfer 的 d_float_workspace 作为临时 scratch（例如 INT4 反量化为 FP16 的临时缓冲）。
// 语义：
//   - 当前 device 的 workspace 指针 + 字节大小通过出参返回；
//   - 仅在两次 attention 调用之间使用是安全的，因为下一次 attention 会重新 plan 并覆盖里面的 tmp_v/tmp_s；
//   - 调用方需自行保证调用本身是串行的（同一个 stream），且不要在 attention kernel 还在跑时使用；
//   - 如果 workspace 还没有创建，会按默认大小（FT_FLOAT_WORKSPACE_SIZE 或 256MB）惰性分配。
// 注意：返回的指针只是借用，不需要 free。
void *FastllmCudaGetFlashInferFloatWorkspace(size_t *outSize);
// Return an existing arena without allocating one.
void *FastllmCudaTryGetFlashInferFloatWorkspace(size_t *outSize);

// 借/还 dequant 用的临时 scratch buffer。
// FastllmBorrowDequantScratch:
//   - needBytes: 期望大小（字节）；如果为 0，按 workspace 大小返回。
//   - outBytes:  实际可用字节数（>= 1，可能小于 needBytes，表示需要分块）。
//   - outOwn:    将此标记传给配对的 Release；整图捕获可以使用图内存池。
void *FastllmBorrowDequantScratch(size_t needBytes, size_t *outBytes, bool *outOwn);
// 与 Borrow 配对。
void FastllmReleaseDequantScratch(void *ptr, bool own);

bool FastllmCudaGptqMarlinRepack(const uint32_t *b_q_weight, uint32_t *out,
                                 int size_k, int size_n);
bool FastllmCudaGptqMarlinRepackStream(const uint32_t *b_q_weight, uint32_t *out,
                                       int size_k, int size_n, void *stream);
bool FastllmCudaGptqMarlinRepackBits(const uint32_t *b_q_weight, uint32_t *out,
                                     int size_k, int size_n, int num_bits);
bool FastllmCudaGptqMarlinRepackBitsStream(const uint32_t *b_q_weight, uint32_t *out,
                                           int size_k, int size_n, int num_bits,
                                           void *stream);
bool FastllmCudaMarlinHalfInt4Gemm(const void *a, const uint32_t *b_q_weight,
                                   const void *b_scales, const uint32_t *b_zeros,
                                   void *c, int size_m, int size_n, int size_k,
                                   int group_size, int *workspace);
// SM75+ weight-only FP8 Marlin (W8A16), for small-batch / MTP verify (n<=8).
// Returns false to fall back to native FP8 GEMV.
bool FastllmCudaMarlinHalfFP8Gemm(const void *a, const uint32_t *b_q_weight,
                                  const void *b_scales, void *c,
                                  int size_m, int size_n, int size_k,
                                  int group_size, int *workspace);
// SM80+ BF16 / E4M3 / E8M0 block-32; preserves generic row-major weights.
bool FastllmCudaMarlinBFloat16MXFP8Gemm(const void *a, const uint32_t *weight,
    const uint8_t *scales, void *c, int rows, int columns, int inner, int *workspace);
// Small-M MXFP8 partial dot products, with FP32 output and no BF16 rounding.
bool FastllmCudaMarlinBFloat16MXFP8GemmToFloat(const void *a, const uint32_t *weight,
    const uint8_t *scales, float *c, int rows, int columns, int inner, int *workspace);
bool FastllmCudaTryMarlinBFloat16MatMulFP8E4M3ToFloat(const void *input,
    fastllm::Data &weight, float *output, int rows, int inner, int columns);
bool FastllmCudaTryMarlinBFloat16MatMulFP8E4M3(const void *input,
    fastllm::Data &weight, void *output, int rows, int inner, int columns);
// SM120 W8A8 MXFP8 linear: FP8 E4M3 weights with exact block-32 UE8M0
// scales, BF16 input/output.  The implementation is optional and returns
// false when the current device or weight layout is unsupported.
void FastllmCudaReleaseMxfp8CutlassCache(const fastllm::Data *weight);
bool FastllmCudaTryMxfp8QuantizedLinear(const fastllm::Data &input,
    fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaTryMxfp8WoA(const fastllm::Data &input,
    const fastllm::Data &weight, int groups, int rank, fastllm::Data &output);
// SM75+ weight-only NVFP4 Marlin (W4A16, group size 16).  SM75 selects the
// two-stage Turing specialization; SM80+ selects the four-stage kernel.
// Small-batch residual epilogue: same Marlin FP32 reduction, no temporary output.
bool FastllmCudaMarlinNVFP4AddSupported(int size_n, int size_k);
bool FastllmCudaMarlinHalfNVFP4Add(const void *a, const uint32_t *b_q_weight,
                                const void *b_scales, const float *global_scale,
                                void *c, int size_m, int size_n, int size_k,
                                int *workspace, void *c_tmp);
bool FastllmCudaMarlinHalfNVFP4Gemm(const void *a,
                                    const uint32_t *b_q_weight,
                                    const void *b_scales,
                                    const float *global_scale, void *c,
                                    int size_m, int size_n, int size_k,
                                    int *workspace, void *c_tmp);
bool FastllmCudaMarlinNVFP4Supported(int size_n, int size_k);
// Exclusive disk-expert cache use: reversible, equal-size block32/E8M0 repack.
// IsRepacked marks this layout only for NVFP4_BLOCK_32_E8M0. No extra persistent
// allocation is attached to the weight; its cache record remains the owner.
bool FastllmCudaSetDiskMxfp4MarlinLayout(fastllm::Data &weight, bool enable);
// Restores the native layout before returning false (including unsafe FP16
// operand ranges). Repacking happens only after validating the BF16 input.
bool FastllmCudaTryDiskMxfp4Marlin(const void *input, fastllm::Data &weight,
    void *output, int rows);
bool FastllmCudaDiskMxfp4Enabled(const fastllm::Data &weight);
// Process-start opt-in for measured SM75 M=1..8 shapes. Also used by the
// single-row dispatcher so its GEMV shortcut cannot bypass the tuned GEMM.
bool FastllmCudaMarlinNVFP4DecodeTuneEnabled(int size_m, int size_n, int size_k,
                                          bool swiglu);
bool FastllmCudaMarlinNVFP4SwigluSupported(int size_n, int size_k);
bool FastllmCudaMarlinHalfNVFP4Swiglu(const void *a, const uint32_t *b_q_weight,
    const void *b_scales, const float *global_scale, void *c,
    int size_m, int size_n, int size_k, int *workspace, void *c_tmp);
bool FastllmCudaHasFp8MarlinLayout(const fastllm::Data &weight);
// Initialization of bias-free weights only, before use by other streams.
bool FastllmCudaPrepareFp8MarlinLayout(fastllm::Data &weight);
// Prepare and execute bias-free projections whose output requires the BF16 exponent range.
bool FastllmCudaPrepareFp8MarlinWideLinear(fastllm::Data &weight);
bool FastllmCudaMarlinFp8WideLinear(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaTryMarlinHalfMatMulFloatFP8E4M3(const fastllm::Data &input,
                                                fastllm::Data &weight,
                                                const fastllm::Data &bias,
                                                 fastllm::Data &output,
                                                 int n, int m, int k);
bool FastllmCudaHasNVFP4MarlinLayout(const fastllm::Data &weight);
bool FastllmCudaTryMarlinHalfMatMulFloatNVFP4Block16(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k);

void FastllmCudaCopyFromHostToDevice(void *dst, void *src, size_t size);
bool FastllmCudaUploadHostSnapshot(void *dst, const void *src, size_t size);
void FastllmCudaCopyFromPinnedHostToDevice(void *dst, void *src, size_t size);
void FastllmCudaCopyFromHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void FastllmCudaCopyFromPinnedHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void FastllmCudaCopyFromDeviceToHost(void *dst, void *src, size_t size);
bool FastllmCudaCopyFromDeviceToPinnedHostAsync(
    void *dst, const void *src, size_t size, void *stream);
bool FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
void FastllmCudaCopyFromDeviceToDevice(void *dst, void *src, size_t size);
bool FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
    void *dst, size_t dstPitch, const void *src, size_t srcPitch,
    size_t widthBytes, size_t height);
// Explicit-stream variant; the caller owns source/destination lifetime and dependencies.
bool FastllmCudaBatchCopyFromDeviceToDeviceAsync(
    void *const *dsts, const void *const *srcs,
    const size_t *sizes, int count, void *stream);
// Background DMA-first variant: uses hardware Copy Engine cudaMemcpyAsync for
// coarse non-overlapping segments (0 SM usage) and falls back to the batch copy
// kernel on the caller's stream for fragmented spans.
bool FastllmCudaBatchCopyFromDeviceToDeviceDmaAsync(
    void *const *dsts, const void *const *srcs,
    const size_t *sizes, int count, void *stream);
bool FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
    void *const *dsts, const void *const *srcs, const size_t *sizes, int count);
bool FastllmCudaBatchCopy2DAsync(
    void *const *dsts, const void *const *srcs, const size_t *dstPitch,
    const size_t *srcPitch, const size_t *widths, const size_t *heights, int count, void *stream);
bool FastllmCudaBatchCopy2DAsyncCurrentThread(
    void *const *dsts, const void *const *srcs, const size_t *dstPitch,
    const size_t *srcPitch, const size_t *widths, const size_t *heights, int count);

// Gather vocabulary shards on the destination device, widening BF16 bits directly into FP32.
struct FastllmCudaLogitShard { const uint16_t *src; int offset, columns; };
struct FastllmCudaLogitRows { float *dst; int first, rows; };
bool FastllmCudaGatherBf16Logits(const FastllmCudaLogitShard *shards, int shardCount,
                                const FastllmCudaLogitRows *requests, int count, int vocab);
bool FastllmCudaGatherBf16LogitsRaw(const FastllmCudaLogitShard *shards, int shardCount,
                                   const FastllmCudaLogitRows *requests, int count, int vocab);
bool FastllmCudaExpandStridedBf16RowsToFp32(float *logits, int rows, int vocab);

// Packed BF16 starts at the beginning of each disjoint FP32 destination slice.
struct FastllmCudaPackedBf16Slice { float *base; int columns, rows; };
bool FastllmCudaExpandPackedBf16Slices(const FastllmCudaPackedBf16Slice *slices,
                                       int count, int rowStride);

void *FastllmCudaHostMalloc(size_t size);
void *FastllmCudaTryHostMalloc(size_t size);
void FastllmCudaHostFree(void *ptr);
void FastllmCudaHostFreeSafe(void *ptr);
bool FastllmCudaHostRegister(void *ptr, size_t size);
void FastllmCudaHostUnregister(void *ptr);

// 将 host 端数据拷到 GPU 临时缓冲区，按数据类型加到 dst（GPU）上，len 为元素个数
void FastllmCudaAddHostToDevice(void *dst, void *hostSrc, int len, fastllm::DataType dataType);
void FastllmCudaMemcpyBetweenDevices(int dstId, void *dst, int srcId, void *src, size_t size);
// Synchronous handoff when both endpoints are exclusively owned or already
// ordered with the caller's stream on srcId or dstId.
void FastllmCudaCopyOrderedPeer(int dstId, void *dst, int srcId, void *src, size_t size);
bool FastllmCudaMemcpyPeerAsyncCurrentThread(
    int dstId, void *dst, int srcId, const void *src, size_t size);
// The caller orders the source and owns the destination's per-thread stream.
// Pitches and width are in bytes. A false result lets the caller stage the copy.
bool FastllmCudaCopyPeerRowsAsync(int dstId, void *dst, size_t dstPitch,
                                  int srcId, const void *src, size_t srcPitch,
                                  size_t width, size_t rows);
void FastllmCudaBeginPeerCopyCurrentThread();
bool FastllmCudaMemcpyPeerAsyncPeerStream(
    int dstId, void *dst, int srcId, const void *src, size_t size);
void FastllmCudaEndPeerCopyCurrentThread();
void FastllmCudaWaitPeerCopyCurrentThread();

void FastllmCudaMemcpy2DDeviceToDeviceAuto(void * 	dst, size_t 	dpitch, const void * 	src,
    size_t 	spitch, size_t 	width, size_t 	height, int dstDeviceId, int srcDeviceId);
    
void FastllmCudaMemcpy2DDeviceToDevice(void * 	dst, size_t 	dpitch, const void * 	src,
                                       size_t 	spitch, size_t 	width, size_t 	height);
void FastllmCudaMemcpy2DHostToDevice(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height);
void FastllmCudaMemcpy2DDeviceToHost(void *dst, size_t dpitch,
                                    const void *src, size_t spitch,
                                    size_t width, size_t height);
void FastllmCudaMemcpy2DDeviceToDeviceBatch(void ** 	dsts, size_t *	dpitchs, void ** 	srcs,
                                       size_t *	spitchs, size_t *widths, size_t *	heights,
                                       int batch);
void FastllmCudaShiftAppendWindow(uint8_t *cache, const uint8_t *newToken, int channels, int window, int unitSize);
void FastllmCudaRepeat(void *input, void *output, int outer, int repeatTimes, int inputStride, int outputStride0, int outputStride1, int copyLen);
void FastllmCudaPagedCacheCopy(uint8_t *pagedData, int pageIdx, int pageLen, int numHeads, int headDim,
                               fastllm::DataType dstType, uint8_t *inputData, fastllm::DataType srcType,
                               int seqLen, int inputOffset, int copyLen, int pageOffset);
bool FastllmCudaPagedCacheCopyMultiPage(uint8_t *pagedData, const int *pageIdxHost, int pageCount,
                                        int firstPageOffset, int pageLen, int numHeads, int headDim,
                                        fastllm::DataType dstType, uint8_t *inputData,
                                        fastllm::DataType srcType, int seqLen);
// Append a packed ragged batch laid out as [heads, totalTokens, headDim] into
// paged KV storage. All routing metadata lives on the device, so the launch is
// reusable from a CUDA Graph while page ids and in-page offsets change.
bool FastllmCudaPagedCacheAppendPackedBatch(
        uint8_t *pagedData,
        const int32_t *qSizes, const int32_t *pageSizes,
        const int32_t *pageIndexs, const int32_t *baseTokenLens,
        int batch, int totalTokens, int pageLen, int numHeads, int headDim,
        fastllm::DataType dstType, const uint8_t *inputData,
        fastllm::DataType srcType);
bool FastllmCudaPreparePagedBatchParamsSingle(
    int32_t *qSizes, int32_t *pageSizes, int32_t *pageIndexs,
    int32_t *lastPageLens, const int *pageIdxHost, int pageIndexCount,
    int totalPages, int qSize, int lastPageLen);
// Upload the paged batch parameters via a kernel carrying the values in its
// parameter space (upstream #722): bounded chunks fit legacy 4 KiB limits,
// avoid blocking pageable H2D copies, and can be captured by a CUDA Graph.
// Returns false for unsupported sizes; callers keep the memcpy fallback.
bool FastllmCudaUploadPagedIntParams(
    int32_t *qSizes, int qSizesCount,
    int32_t *pageSizes, int pageSizesCount,
    int32_t *pageIndexs, int pageIndexsCount,
    int32_t *lastPageLens, int lastPageLensCount,
    const int *qSizesHost, const int *pageSizesHost,
    const int *pageIndexsHost, const int *lastPageLensHost);
void FastllmCudaPagedCacheCopyBatch(uint8_t *pagedData, int32_t *pageIdxArray, int32_t *pageOffsetArray,
                                    int pageLen, int batch, int numHeads, int headDim,
                                    fastllm::DataType dstType, uint8_t *inputData, fastllm::DataType srcType,
                                    bool sync = true);

bool FastllmFloatToHalf(void *a, void *b, int len);
bool FastllmHalfToFloat(void *a, void *b, int len);
bool FastllmBF16ToFloat(void *a, void *b, int len);
bool FastllmFloatToBF16(void *a, void *b, int len);
bool FastllmBF16ToHalf(void *a, void *b, int len);
bool FastllmHalfToBF16(void *a, void *b, int len);

void FastllmReduce(uint8_t *output, uint8_t* partOutput, int len, int threadNum, fastllm::DataType dataType);

bool FastllmCudaMLA(const fastllm::Data &qNope, const fastllm::Data &qPe, const fastllm::Data &kvCache, const fastllm::Data &peCache, 
                    fastllm::Data &score, fastllm::Data &output, float softmaxScale);

bool FastllmCudaMLAPaged(const fastllm::Data &qNope, const fastllm::Data &qPe, const fastllm::Data &kvCachePaged, const fastllm::Data &peCachePaged,
                         fastllm::Data &output, float softmaxScale, int kvLen = -1,
                         const fastllm::Data *physicalTokenIndices = nullptr);
// HND queries/output, one query per request; descriptors share the same KV pools.
bool FastllmCudaMLAPagedBatch(const fastllm::Data &qNope, const fastllm::Data &qPe,
        const std::vector<const fastllm::Data*> &peCaches,
        const std::vector<const fastllm::Data*> &latentCaches,
        const std::vector<int> &kvLengths,
        const std::vector<const fastllm::Data*> &physicalTokenIndices,
        fastllm::Data &output, float softmaxScale);

bool FastllmCudaGGUFEmbedding(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output);
// Write repeated packed embedding rows to caller-provided FLOAT32 CUDA storage.
bool FastllmCudaGGUFEmbeddingRepeat(const fastllm::Data &input, const fastllm::Data &weight,
                                   fastllm::Data &output, int repeats);
bool FastllmCudaEmbedding(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaFractionalQ4Linear(const fastllm::Data &input, const fastllm::Data &weight,
                                   fastllm::Data &output, bool swiglu = false);
void FastllmCudaFractionalQ4Embedding(const fastllm::Data &input, const fastllm::Data &weight,
                                      fastllm::Data &output);
bool FastllmCudaEmbeddingDirect(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaAttention(const fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
                          const fastllm::Data &mask, const fastllm::Data &output, int group, float scale, int maskType);
bool FastllmCudaGeluNew(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaGelu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaGeglu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaRelu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaSilu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaSigmoid(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaSigmoidMulTo(fastllm::Data &input,
                             const fastllm::Data &gate);
bool FastllmCudaClamp(fastllm::Data &input, bool hasMin, float minValue, bool hasMax, float maxValue);
bool FastllmCudaGlm5NextClampedSilu(const fastllm::Data &input, float limit, fastllm::Data &output);

// Input must already use V4.1's block-32 activation quantization.
bool FastllmCudaV41Mxfp4Linear(const fastllm::Data &input, const fastllm::Data &weight,
                             fastllm::Data &output, fastllm::Data &scratch);
// FP32 routed-expert sum and BF16 shared expert, with an explicit BF16
// rounding boundary before the HC residual transform.
bool FastllmCudaDeepSeekV41MoeHcPost(const fastllm::Data &input,
    const fastllm::Data &shared, const fastllm::Data &residual,
    const fastllm::Data &post, const fastllm::Data &comb, fastllm::Data &output);
// Round each FP32 local branch to BF16, then round their sum to BF16.
// The distinct output is ready for a BF16 collective; inputs are not modified.
bool FastllmCudaDeepSeekV41JoinTokenRows(const float *routed, const void *shared, void *output, int count);
bool FastllmCudaDeepSeekV41MoeJoinBFloat16(const float *routed, const float *shared,
                                        void *output, int count);
// BF16 routed rows: preserve activation rounding before block-32 FP8 quantization.
bool FastllmCudaDeepSeekV41BFloat16SwigluQuantized(const void *input, void *output,
        int rows, int intermediate, float limit, const float *routeScales);
bool FastllmCudaDeepSeekV41SharedSwiglu(const fastllm::Data &input, float limit, fastllm::Data &output);
bool FastllmCudaDeepSeekV41SharedSwigluQuantized(const fastllm::Data &input, float limit, fastllm::Data &output, const float *routeScales = nullptr);
bool FastllmCudaExp(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaMambaSoftplus(const fastllm::Data &input, fastllm::Data &output, fastllm::Data &aLogData, fastllm::Data &dtBiasData, float outputScale = 1.0f);
bool FastllmCudaSigmoidMambaSoftplus(fastllm::Data &sigmoidInputOutput, const fastllm::Data &softplusInput, fastllm::Data &softplusOutput, const fastllm::Data &aLogData, const fastllm::Data &dtBiasData);
bool FastllmCudaSigmoidMambaSoftplusCombinedFloat16(
        const fastllm::Data &input,
        const fastllm::Data &aLogData,
        const fastllm::Data &dtBiasData,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        fastllm::Data &sigmoidOutput,
        fastllm::Data &softplusOutput);
bool FastllmCudaSwiglu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaCrossSwiglu(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaCopy(const fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaAdd(const fastllm::Data &input, float v, fastllm::Data &output);
bool FastllmCudaMul(const fastllm::Data &input, float v, fastllm::Data &output);
bool FastllmCudaSoftmax(const fastllm::Data &input, fastllm::Data &output, int axis);
bool FastllmCudaAddTo(fastllm::Data &input0, const fastllm::Data &input1, float alpha);
bool FastllmCudaRepeatAddTo(fastllm::Data &input0,
                            const fastllm::Data &input1,
                            int outer, int outputStride,
                            int inputStride, float alpha);
bool FastllmCudaMulTo(fastllm::Data &input0, const fastllm::Data &input1, float alpha);
bool FastllmCudaSiluMulTo(fastllm::Data &gate, const fastllm::Data &up);
bool FastllmCudaMulToCausalMask(fastllm::Data &input0,
                                const fastllm::Data &input1,
                                float alpha, int base, float maskValue);
bool FastllmCudaMulCausalMask(const fastllm::Data &input0,
                              const fastllm::Data &input1,
                              fastllm::Data &output,
                              float alpha, int base, float maskValue);
// Merge the routed and shared Qwen3.5 MoE branches into destination. When
// sharedGate is non-null it contains the per-token gate. It is pre-sigmoid
// unless sharedGateAlreadySigmoid is true. Setting addResidual preserves
// destination and adds the merged local result to it; otherwise destination
// is overwritten. The FLOAT16 path deliberately keeps the same intermediate
// FP16 rounding as Sigmoid + MulTo + AddTo (+ AddTo).
bool FastllmCudaQwen35FusedMoeJoin(
        fastllm::Data &destination,
        const fastllm::Data &routedOutput,
        const fastllm::Data &sharedOutput,
        const fastllm::Data *sharedGate,
        bool addResidual,
        bool sharedGateAlreadySigmoid = false);
bool FastllmCudaAttentionMask(fastllm::Data &input, const fastllm::Data &mask, float maskValue);
bool FastllmCudaAlibiMask(fastllm::Data &input, const fastllm::Data &mask, float maskValue);
bool FastllmCudaTransferAttn(fastllm::Data &input);
bool FastllmCudaCumSumLastDim(fastllm::Data &input);
bool FastllmCudaCausalMask(fastllm::Data &input, int base, float maskValue);
bool FastllmCudaMakeDecayMask(fastllm::Data &input, fastllm::Data &output);
bool FastllmCudaCumSumLastDimMakeDecayMask(fastllm::Data &input,
                                           fastllm::Data &output);
bool FastllmCudaCumSumDecayMaskNegMulCausal(
        fastllm::Data &input, const fastllm::Data &matrix,
        fastllm::Data &decayMask, fastllm::Data &output);
bool FastllmCudaApplyChunkDecayByLastLogG(fastllm::Data &input, const fastllm::Data &g);

bool FastllmCudaRMSNorm(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float eps);
bool FastllmCudaRMSNormCombinedQKFloat16(
        const fastllm::Data &qkvInput, const fastllm::Data &weight,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float eps,
        fastllm::Data &q, fastllm::Data &k);
bool FastllmCudaQwen35GdnPostConvExactFloat16(
        const fastllm::Data &qkvInput, const fastllm::Data &normWeight,
        const fastllm::Data &gInput, const fastllm::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
        fastllm::Data &g, fastllm::Data &beta,
        fastllm::Data &kBeta, fastllm::Data &vBeta);
bool FastllmCudaQwen35GdnConvPostConvExactFloat16(
        const fastllm::Data &qkvInput, const fastllm::Data &convWeight,
        fastllm::Data &convState, const fastllm::Data &normWeight,
        const fastllm::Data &gInput, const fastllm::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
        fastllm::Data &g, fastllm::Data &beta,
        fastllm::Data &kBeta, fastllm::Data &vBeta);
bool FastllmCudaQwen35GdnPostConvRaggedExactFloat16(
        const fastllm::Data &qkvInput,
        const fastllm::Data &normWeight,
        const fastllm::Data &combinedBaInput,
        const fastllm::Data &aLog,
        const fastllm::Data &dtBias,
        int baOffset, const std::vector<int> &seqLens,
        int chunkSize, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        fastllm::Data &q, fastllm::Data &k,
        fastllm::Data &g, fastllm::Data &kBeta,
        fastllm::Data &vBeta);
bool FastllmCudaKimiK3RMSNorm(const fastllm::Data &input,
                              const fastllm::Data &weight,
                              fastllm::Data &output, float eps);
bool FastllmCudaKimiK3CausalConv1D(const fastllm::Data &input,
                                   const fastllm::Data &weight,
                                   fastllm::Data *cache,
                                   fastllm::Data &output, int kernelSize,
                                   bool initializeCache);
bool FastllmCudaKimiK3UpdatePackedConvCache(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, fastllm::Data &cache,
        int history, int tokens);
// One token per request, with independently owned convolution/recurrent caches.
bool FastllmCudaKimiK3KdaBatchDecode(
        const fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &rawGate, const fastllm::Data &rawBeta,
        const fastllm::Data &qWeight, const fastllm::Data &kWeight,
        const fastllm::Data &vWeight, const fastllm::Data &aLog,
        const fastllm::Data &dtBias,
        const std::vector<fastllm::Data*> &convCaches,
        const std::vector<fastllm::Data*> &states,
        int heads, int dimension, int kernelSize, float lowerBound,
        fastllm::Data &output);
bool FastllmCudaKimiK3L2Norm(const fastllm::Data &input,
                             fastllm::Data &output, float eps);
bool FastllmCudaKimiK3RecurrentKDA(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &rawGate,
        const fastllm::Data &rawBeta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, fastllm::Data &state,
        fastllm::Data &output, fastllm::Data &decay,
        fastllm::Data &beta, float lowerBound, bool initializeState,
        int tokenLimit = -1, bool stateOnly = false,
        bool outputAux = true, bool normalizeQKInFp32 = false,
        bool roundBetaToBfloat16 = false);
bool FastllmCudaKimiK3RMSNormSigmoidGate(
        const fastllm::Data &input, const fastllm::Data &gate,
        const fastllm::Data &weight, fastllm::Data &output, float eps);
bool FastllmCudaKimiK3AttnRes(
        const fastllm::Data &prefixSum,
        const fastllm::Data &blockResidual,
        const fastllm::Data &projection, const fastllm::Data &norm,
        fastllm::Data &output, float eps);
bool FastllmCudaKimiK3SiTUAndMul(
        const fastllm::Data &gate, const fastllm::Data &up,
        fastllm::Data &output, float beta, float linearBeta);
bool FastllmCudaKimiK3CausalAttention(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, fastllm::Data &output, float scale);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 32 selects the exact FP16 channel-128 specialization.
bool FastllmCudaRMSNormFloat16WithThreadCount(const fastllm::Data &input, fastllm::Data &weight,
                                              fastllm::Data &output, float eps, int threadCount);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 256 selects the exact BF16 channel-3072 specialization.
bool FastllmCudaRMSNormBFloat16WithThreadCount(const fastllm::Data &input, fastllm::Data &weight,
                                               fastllm::Data &output, float eps, int threadCount);
bool FastllmCudaRMSNormPart(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float eps, int start, int end);
bool FastllmCudaQwen4GroupedRMSNorm(const fastllm::Data &input,
                                    const fastllm::Data &weight,
                                    fastllm::Data &output, float eps,
                                    int groups);
bool FastllmCudaQwen4PLEGate(const fastllm::Data &key,
                             const fastllm::Data &query,
                             const fastllm::Data &value,
                             fastllm::Data &output, int groups);
bool FastllmCudaQwen4PLEDecodeBatch(const fastllm::Data &normalized, const fastllm::Data &gated,
        const fastllm::Data &weight, const std::vector<float*> &histories, fastllm::Data &residual,
        int kernel, int dilation);
bool FastllmCudaQwen4PLECausalConv(
        const fastllm::Data &normalized, const fastllm::Data &gated,
        const fastllm::Data &weight, const fastllm::Data &history,
        fastllm::Data &output, fastllm::Data &newHistory,
        int kernel, int dilation);
bool FastllmCudaQwen4HyperMix(const fastllm::Data &normalized,
                              const fastllm::Data &mixLogits,
                              fastllm::Data &output, int groups);
bool FastllmCudaQwen4HyperMixPromotedFloatLogits(
        const fastllm::Data &normalized,
        const fastllm::Data &mixLogits,
        fastllm::Data &output, int groups);
bool FastllmCudaQwen4HyperMixProjected(
        const fastllm::Data &normalized,
        const fastllm::Data &lowRank,
        fastllm::Data &upWeight,
        fastllm::Data &output, int groups);
bool FastllmCudaFp32Fp16IndependentRows(const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &output);
bool FastllmCudaQwen4HyperProject(const fastllm::Data &normalized,
                                  fastllm::Data &downWeight,
                                  fastllm::Data &injectionWeight,
                                  fastllm::Data &activated,
                                  fastllm::Data &injection,
                                  int groups);
bool FastllmCudaQwen4HyperPrepare(const fastllm::Data &lowRankProjection,
                                  fastllm::Data &activated,
                                  int groups);
bool FastllmCudaQwen4HyperInject(const fastllm::Data &logits,
                                 fastllm::Data &output, int groups);
bool FastllmCudaQwen4HyperCombine(const fastllm::Data &hyperInput,
                                  const fastllm::Data &blockOutput,
                                  const fastllm::Data &injection,
                                  fastllm::Data &output, int groups);
bool FastllmCudaQwen4HyperCombineRMSNorm(
    const fastllm::Data &hyperInput,
    const fastllm::Data &blockOutput,
    const fastllm::Data &injection,
    const fastllm::Data &normWeight,
    fastllm::Data &residual,
    fastllm::Data &normalized,
    float eps, int groups,
    fastllm::Data *normalizedStorage = nullptr);
// Merges rank-major TopK(..., 1) pairs using Qwen4's existing tie order.
bool FastllmCudaQwen4MergeTpGreedy(const float *candidates, int *output,
                                 float *floatOutput, int vocabulary, int ranks);
// Single-row FP32 MTP confidence; maxLogit comes from the existing greedy
// selection. Output is one device float, without materializing a softmax row.
bool FastllmCudaQwen4TopProbability(const float *logits, float *output,
                                   int vocabulary, float maxLogit);
// Preserve TopK's token id and compute confidence without a host round trip.
bool FastllmCudaQwen4TopProbabilityFromTopK(const float *logits, float *output,
                                           int vocabulary, const float *top);
// Convert resident FP8 embedding rows with the model's exact scaled CPU lookup table.
bool FastllmCudaDecodeFp8Lookup(const uint8_t *input, float *output, int count, const float *lookup);
struct FastllmPageTableEntry {
    int *destination;
    int value;
};
// The launch copies the host descriptors before returning.
bool FastllmCudaWritePageTableEntries(const FastllmPageTableEntry *entries, int count);
// Single-row paged QSA adds the FlashInfer indptrs to the same stable
// graph input as the live length. Virtual pages are one compression group.
struct FastllmQwen4PagedDecodeMeta {
    static constexpr int words = 7;
    // A physical pack of N needs (N+1) query offsets, (N+1) page offsets and N tail lengths.
    static constexpr int batchStride = 5;
    int32_t previous, rows, queries[2], pages[2], last;

    static FastllmQwen4PagedDecodeMeta ForToken(int previous, int budget, int ratio) {
        const int length = previous + 1;
        const int tail = length % ratio;
        const int pages = std::min(length / ratio, budget / ratio) + (tail != 0);
        return {previous, 1, {0, 1}, {0, pages}, tail ? tail : ratio};
    }
};
static_assert(sizeof(FastllmQwen4PagedDecodeMeta) == FastllmQwen4PagedDecodeMeta::words * sizeof(int32_t));
// Independent request storage with packed projection rows. Device metadata is
// [previous_length, valid_rows] (valid_rows is optional), or FastllmQwen4PagedDecodeMeta.
struct FastllmCudaQwen4QSARequest {
    fastllm::Data *key, *value, *tailKeys, *tailPositions, *blocks;
    const fastllm::Data *positions, *meta;
    fastllm::Data *scores, *selected, *rawKeyCapture;
    int rows;
};
// A replicated TP index may select once and distribute the resulting token IDs.
// All ranks still append their own raw keys and maintain their local KV slots.
struct FastllmQwen4QsaExchange {
    bool receive = false;
    std::function<void(fastllm::Data &)> broadcast;
};
bool FastllmCudaQwen4QSABatchGraph(
    const std::vector<FastllmCudaQwen4QSARequest> &requests,
    const fastllm::Data &queryGate, const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indexProjection, const fastllm::Data &queryNorm,
    const fastllm::Data &keyNorm, const fastllm::Data &indexQueryNorm,
    const fastllm::Data &indexKeyNorm, fastllm::Data &output,
    int heads, int keyHeads, int headDim, int indexHeads, int indexDim,
    int ratio, int budget, int rotaryDim, float theta, float eps, fastllm::Data *pagedBatchMeta = nullptr,
    const FastllmQwen4QsaExchange &exchange = {});

bool FastllmCudaQwen4QSASelect(const fastllm::Data &query,
                               const fastllm::Data &compressedKeys,
                               fastllm::Data &indices, int keyLength,
                               int heads, int headDim, int tokenBudget,
                               int compressRatio, int queryStart);
bool FastllmCudaQwen4QSASelectBlocksRange(
                               const fastllm::Data &query,
                               const fastllm::Data &compressedKeys,
                               fastllm::Data &selectedBlocks, int keyLength,
                               int heads, int headDim, int tokenBudget,
                               int compressRatio, int queryStart,
                               int rowStart, int rowCount);
// Fixed-capacity decode helpers used while replaying a CUDA graph.  The
// logical cache length lives in decodeMeta[0], so every kernel launch keeps
// the same pointer, grid, and output shape across decode tokens.
bool FastllmCudaQwen4QSAAppendGraph(
        const fastllm::Data &rawKey, const fastllm::Data &position,
        const int32_t *decodeMeta, int tokenOffset, int compressRatio,
        fastllm::Data &tailKeys, fastllm::Data &tailPositions);
bool FastllmCudaQwen4QSACommitGraph(
        const fastllm::Data &compressedKey, const int32_t *decodeMeta,
        int tokenOffset, int compressRatio,
        fastllm::Data &compressedKeys);
// Append 1..4 rows to a ratio-4 QSA cache, compressing a completed group
// with the same FP32 reduction and RoPE order as the separate operators.
bool FastllmCudaQwen4QSAAppendCompress4(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        int previousLength,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps);
bool FastllmCudaQwen4QSAAppendCompress4Graph(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps);
// Ragged graph rows update persistent QSA state only for the device-side valid prefix.
bool FastllmCudaQwen4QSAAppendRaggedGraph(
        const fastllm::Data &rawKey, const fastllm::Data &position,
        const int32_t *decodeMeta, int tokenOffset, int compressRatio,
        fastllm::Data &tailKeys, fastllm::Data &tailPositions, const int32_t *validRows);
bool FastllmCudaQwen4QSACommitRaggedGraph(
        const fastllm::Data &compressedKey, const int32_t *decodeMeta,
        int tokenOffset, int compressRatio,
        fastllm::Data &compressedKeys, const int32_t *validRows);
bool FastllmCudaQwen4QSAAppendCompress4RaggedGraph(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps, const int32_t *validRows);
bool FastllmCudaQwen4LastValidRow(const fastllm::Data &input,
        const int32_t *validRows, fastllm::Data &output);

bool FastllmCudaQwen4QSASelectGraph(
        const fastllm::Data &query, const fastllm::Data &compressedKeys,
        const int32_t *decodeMeta, fastllm::Data &scores,
        fastllm::Data &selectedBlocks, fastllm::Data &indices,
        int heads, int headDim, int tokenBudget, int compressRatio);
bool FastllmCudaQwen4KVAppend(
        const fastllm::Data &key, const fastllm::Data &value,
        int previousLength,
        fastllm::Data &keyCache, fastllm::Data &valueCache);
// Token-major projections -> normalized/rotated head-major Q and strided KV
// cache. Preserve the separate RMSNorm and RoPE rounding boundaries.
void FastllmCudaQwen4AppendPagedIndex(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, int previous, int axes, int sectionH, int sectionW, float eps,
        float theta, fastllm::Data &tail, fastllm::Data &tailPositions, fastllm::Data &blocks);
bool FastllmCudaQwen4CompressPrefillGroups(const fastllm::Data &keys, const fastllm::Data &positions,
    const fastllm::Data &norm, int ratio, int rotary, float eps, float theta, fastllm::Data &output);

bool FastllmCudaQwen4AttentionPrepare(
        const fastllm::Data &qGate, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &qNorm,
        const fastllm::Data &kNorm, const fastllm::Data &positions,
        fastllm::Data &query, fastllm::Data &gate,
        fastllm::Data &keyCache, fastllm::Data &valueCache,
        int headDim, int rotaryDim, int sectionH, int sectionW,
        float eps, float ropeTheta, int previousLength,
        bool skipGateCopy = false);
bool FastllmCudaQwen4AttentionOutput(
        const fastllm::Data &context, const fastllm::Data &gate,
        fastllm::Data &output);
bool FastllmCudaQwen4KVAppendGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const int32_t *decodeMeta,
        fastllm::Data &keyCache, fastllm::Data &valueCache);
bool FastllmCudaQwen4GatherKVGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const int32_t *decodeMeta,
        fastllm::Data &compactKey, fastllm::Data &compactValue);
bool FastllmCudaQwen4QSABuildMask(const fastllm::Data &indices,
                                  const fastllm::Data &reference,
                                  fastllm::Data &mask, int keyLength);
bool FastllmCudaQwen4GatherKV(const fastllm::Data &key,
                             const fastllm::Data &value,
                             const fastllm::Data &indices,
                             fastllm::Data &compactKey,
                             fastllm::Data &compactValue);
// Registered multi-row indexed FP16 attention; causal lengths come from decodeMeta.
bool FastllmCudaQwen4SparseBatchGraph(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,fastllm::Data &output,
        int groups,float scale,const int32_t *decodeMeta);
// Indexed FP16 single-query attention; decodeMeta supplies the graph replay position.
bool FastllmCudaQwen4SparseDecode(const fastllm::Data &query, const fastllm::Data &key,
                                 const fastllm::Data &value, const fastllm::Data &indices,
                                 fastllm::Data &output, int groups, float scale,
                                 const int32_t *decodeMeta = nullptr);

// Indexed FP16 prefill; unsupported layouts and graph capture use the fallback.
bool FastllmCudaQwen4SparsePrefill(
    const fastllm::Data &query, const fastllm::Data &key,
    const fastllm::Data &value, const fastllm::Data &indices,
    fastllm::Data &output, int groups, float scale);

bool FastllmCudaQwen4GatedSparsePrefill(
    const fastllm::Data &query, const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indices, const fastllm::Data &gate, fastllm::Data &output, float scale);

// Causal QSA indices are unique per row. Select the attention implementation
// for the early queries independently of the enclosing projection/MoE batch.
bool FastllmCudaQwen4CausalPrefill(
    const fastllm::Data &query, const fastllm::Data &key,
    const fastllm::Data &value, const fastllm::Data &indices,
    fastllm::Data &output, int groups, float scale, int previousLength,
    int denseContextLimit);

bool FastllmCudaQwen4PrepareSparseBatch(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows);
bool FastllmCudaQwen4PrepareSparseBatchGraph(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        const int32_t *decodeMeta, int appendedSequence,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows);
bool FastllmCudaQwen4UnpackSparseBatch(
        const fastllm::Data &packedOutput, fastllm::Data &output,
        int rowStart, int rows);
// One token per row, packed [1, requests, channels], independent FP32 histories.
bool FastllmCudaCausalDepthwiseConv1DDecodeBatch(const fastllm::Data &input, const fastllm::Data &weight,
        const std::vector<fastllm::Data *> &histories, fastllm::Data &output, int taps, bool silu);
bool FastllmCudaCausalDepthwiseConv1DDecode(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState);
bool FastllmCudaCausalDepthwiseConv1DPrefill(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState);
bool FastllmCudaQwen4GatedDeltaRuleDecode(
    const fastllm::Data &qkv, const fastllm::Data &alpha,
    const fastllm::Data &beta,
    const fastllm::Data &aLog, const fastllm::Data &dtBias,
    fastllm::Data &state, fastllm::Data &output,
    int keyHeads, int valueHeads, int keyDim, int valueDim,
    float recurrentEps, fastllm::Data *stateOutput = nullptr);
bool FastllmCudaGatedDeltaRuleSequence(
    const fastllm::Data &qkv, const fastllm::Data &alpha,
    const fastllm::Data &beta,
    const fastllm::Data &aLog, const fastllm::Data &dtBias,
    fastllm::Data &state, fastllm::Data &output,
    int keyHeads, int valueHeads, int keyDim, int valueDim,
    float recurrentEps, fastllm::Data *stateOutput, bool betaIsProbability);
// Single-token FP16 decode with the exact output norm/gate in the same kernel.
// tiledOutput writes the local GGUF [value-within-group, key-head] layout.
// Unsupported inputs return false before modifying recurrent state.
bool FastllmCudaQwen4GatedDeltaRuleDecodeOutput(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &state,
        fastllm::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput);
// Independent single-token requests share one launch per bounded argument
// tile. Any request count is supported; validation failure changes no state.
struct FastllmCudaQwen4GdnDecodeRequest {
    const fastllm::Data *qkv, *alpha, *beta, *gate;
    fastllm::Data *state, *output;
};
bool FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(
        const std::vector<FastllmCudaQwen4GdnDecodeRequest> &requests,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const fastllm::Data &normWeight, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput = false);
// Exact verifier tail for Qwen4 GDN: FP32->FP16 (round-to-zero), RMSNorm,
// FP16 sigmoid and FP16 multiply retain the same boundaries as the four
// standard operations while sharing one launch. Unsupported layouts return
// false without modifying output.
bool FastllmCudaQwen4TryGdnChunkOutput(const fastllm::Data &core, const fastllm::Data &gate,
        const fastllm::Data &weight, fastllm::Data &output, float eps);
bool FastllmCudaQwen4GdnOutputGateExact(
        const fastllm::Data &input, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &output, float eps,
        bool tiledOutput = false, int keyHeads = 0, int valueHeads = 0);

struct FastllmCudaQwen4LinearReplayItem {
    const fastllm::Data *convInput = nullptr;
    const fastllm::Data *convWeight = nullptr;
    const fastllm::Data *convCheckpoint = nullptr;
    fastllm::Data *convState = nullptr;
    fastllm::Data *convolved = nullptr;
    const fastllm::Data *alpha = nullptr;
    const fastllm::Data *beta = nullptr;
    const fastllm::Data *aLog = nullptr;
    const fastllm::Data *dtBias = nullptr;
    const fastllm::Data *recurrentCheckpoint = nullptr;
    fastllm::Data *recurrentState = nullptr;
    fastllm::Data *coreOutput = nullptr;
};

// Record the already computed rank-one recurrent updates during verification.
// Each record contains normalized key[128], innovation[128], and decay[1].
// Unsupported layouts return false before modifying any state.
bool FastllmCudaQwen4GatedDeltaRuleCaptureUpdates(
    const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
    const fastllm::Data &aLog, const fastllm::Data &dtBias, fastllm::Data &state,
    fastllm::Data &nextState, fastllm::Data &output, fastllm::Data &updates,
    int keyHeads, int valueHeads, float recurrentEps);
struct FastllmCudaQwen4BatchGdnConvItem {
    fastllm::Data *convState;
    fastllm::Data *convCapture;
    int startRow;
    int seqLen;
};
bool FastllmCudaQwen4BatchGdnConv1DSequence(
    const fastllm::Data &qkv, const fastllm::Data &weight,
    const std::vector<FastllmCudaQwen4BatchGdnConvItem> &items,
    fastllm::Data &output, int kernel);
struct FastllmCudaQwen4BatchGdnSeqItem {
    fastllm::Data *state;
    fastllm::Data *nextState;
    fastllm::Data *updates;
    fastllm::Data *alphaCapture;
    fastllm::Data *betaCapture;
    int startRow;
    int seqLen;
    const fastllm::Data *pendingUpdates = nullptr;
    int pendingCommitted = 0;
};
bool FastllmCudaQwen4BatchGdnCaptureUpdates(
    const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
    const fastllm::Data &aLog, const fastllm::Data &dtBias,
    const std::vector<FastllmCudaQwen4BatchGdnSeqItem> &items,
    fastllm::Data &output, int keyHeads, int valueHeads, float recurrentEps);
struct FastllmCudaQwen4LinearCommitItem {
    const fastllm::Data *convInput, *convCheckpoint, *recurrentCheckpoint, *updates;
    fastllm::Data *convState, *recurrentState;
};
struct FastllmCudaQwen4LinearUpdate {
    const void *input;
    const float *convCheckpoint, *recurrentCheckpoint, *updates;
    float *convState, *recurrentState;
    int batch, heads, channels, rows, kernel, inputType;
};
// Preparation validates every tensor before any mutation. Prepared pointers
// remain borrowed until launch completion; the caller owns their lifetime.
bool FastllmCudaQwen4PrepareLinearUpdates(
    const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs,
    std::vector<FastllmCudaQwen4LinearUpdate> &prepared);
// mode: 0 = both recurrent + conv, 1 = conv only, 2 = recurrent only
void FastllmCudaQwen4LaunchLinearUpdates(
    const std::vector<FastllmCudaQwen4LinearUpdate> &prepared, int committedInputs, void *stream,
    int mode = 0);
bool FastllmCudaQwen4CommitLinearUpdates(
    const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs);

// Replays independent linear-attention cache transitions after a rejected
// speculative suffix.  Every item has the same Qwen GDN geometry, allowing
// all layers to share three launches instead of replaying three operations per
// layer.  Unsupported devices or shapes return false before launching.
bool FastllmCudaQwen4ReplayLinearAttentionBatch(
        const std::vector<FastllmCudaQwen4LinearReplayItem> &items,
        fastllm::Data &pointerWorkspace,
        std::vector<uint8_t> &pointerCache,
        int sequence, int convKernel, bool silu,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, bool batchRecurrent = true, bool synchronize = true);
bool FastllmCudaDeepSeekV4ScaleQRotary(fastllm::Data &q, int ropeDim, float ropeBase, int startPos,
                                       int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                                       float eps);
bool FastllmCudaDeepSeekV4ScaleQRotaryGraph(fastllm::Data &q, int ropeDim, float ropeBase,
                                            const int32_t *decodeMeta, int originalSeqLen,
                                            float ropeFactor, int betaFast, int betaSlow, float eps);
bool FastllmCudaDeepSeekV4RotaryQuant(fastllm::Data &x, int ropeDim, float ropeBase, int startPos,
                                      int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                                      int quantDim, int blockSize, int posStep);
bool FastllmCudaDeepSeekV4RotaryQuantGraph(fastllm::Data &x, int ropeDim, float ropeBase,
                                           const int32_t *decodeMeta, int originalSeqLen,
                                           float ropeFactor, int betaFast, int betaSlow,
                                           int quantDim, int blockSize, int posStep);
// Decode-only horizontal fusion matching DeepSeek-V4's production shape:
// per-head Q RMSNorm + RoPE, weighted KV RMSNorm + RoPE + quant round-trip,
// and the FLOAT32 sliding-window cache write. Unsupported layouts return false.
bool FastllmCudaDeepSeekV4FusedQKVRopeCacheGraph(
                                            fastllm::Data &q, fastllm::Data &kv,
                                            fastllm::Data &kvNormWeight,
                                            const int32_t *decodeMeta,
                                            int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow, float eps,
                                            int quantDim, int quantBlockSize,
                                            int windowSize, fastllm::Data &windowKV);
bool FastllmCudaDeepSeekV4RouteScoreTransform(fastllm::Data &logits, int scoreFuncMode);
// Fused DeepSeek-V4 sqrt-softplus router for the production 256-expert,
// top-6 shape. The built-in CUDA kernel is architecture-generic; when
// allowTriton is true an eligible SM120 device may use the faster Triton path.
bool FastllmCudaDeepSeekV4SqrtSoftplusRouter(const fastllm::Data &logits,
                                             const fastllm::Data &gateBias,
                                             float routeScale,
                                             fastllm::Data &expertIndex,
                                             fastllm::Data &expertScore,
                                             bool allowTriton = true);
bool FastllmCudaDeepSeekV4HashRouteScore(const fastllm::Data &logits, fastllm::Data &tid2eid,
                                         const int *inputIds, int tokens, int topk,
                                         int scoreFuncMode, float routeScale,
                                         fastllm::Data &expertIndex, fastllm::Data &expertScore);
bool FastllmCudaDeepSeekV4HashRouteScoreGraph(const fastllm::Data &logits, fastllm::Data &tid2eid,
                                              const int32_t *decodeMeta, int tokens, int topk,
                                              int scoreFuncMode, float routeScale,
                                              fastllm::Data &expertIndex, fastllm::Data &expertScore);
// Drop every per-device CUDA copy owned by a CPU route table. Data destruction
// calls this before the object's address can be reused by another model.
void FastllmCudaReleaseDeepSeekV4RouteTableCache(const fastllm::Data *routeTable);
// ---- DeepSeek-V4.1 专用 kernel（src/devices/cuda/models/deepseekv41-kernels.cu）----
bool FastllmCudaDeepSeekV41HcMix(const fastllm::Data &x, fastllm::Data &hcFn, fastllm::Data &hcScale,
                                 fastllm::Data &hcBase, int hcMult, int sinkhornIters, float eps,
                                 float normEps, fastllm::Data &pre, fastllm::Data &post, fastllm::Data &comb);
bool FastllmCudaDeepSeekV41HcApplyPre(const fastllm::Data &x, const fastllm::Data &pre, fastllm::Data &y);
// HcApplyPre + RMSNorm 的融合（结果与两步分开做逐 bit 相同；不支持的形状返回 false）
bool FastllmCudaDeepSeekV41HcPreNorm(const fastllm::Data &x, const fastllm::Data &pre,
                                     fastllm::Data &normWeight, float eps, fastllm::Data &output);
bool FastllmCudaDeepSeekV41EngramApply(fastllm::Data &hidden, const fastllm::Data &kv,
                                       fastllm::Data &qWeight, fastllm::Data &kWeight,
                                       const fastllm::Data *mask, float eps, float clampValue);
bool FastllmCudaDeepSeekV41RotaryQuant(fastllm::Data &x, int ropeDim, float ropeBase, int startPos,
                                       int posStep, bool inverse, int originalSeqLen, float ropeFactor,
                                       int betaFast, int betaSlow, int quantMode, int quantDim, int quantBlock);
// DSpark's root-local BF16 draft: fuse Q/KV rotary with the attention gather table.
bool FastllmCudaDeepSeekV41DraftRotaryTable(fastllm::Data &q, fastllm::Data &kv,
    const fastllm::Data &window, int ropeDim, float ropeBase, int startPos,
    int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
    const int *devicePosition, fastllm::Data &table);
// Graph replay reads the current absolute position from a device scalar.
bool FastllmCudaDeepSeekV41RotaryQuantPosition(fastllm::Data &x, int ropeDim, float ropeBase, int startPos,
                                       int posStep, bool inverse, int originalSeqLen, float ropeFactor,
                                       int betaFast, int betaSlow, int quantMode, int quantDim, int quantBlock,
                                       const int *devicePosition);
bool FastllmCudaDeepSeekV41Compress(const fastllm::Data &kv, const fastllm::Data *score,
                                    fastllm::Data &normWeight, int ratio, float normEps, fastllm::Data &output);
bool FastllmCudaDeepSeekV41IndexerScore(const fastllm::Data &q, const fastllm::Data &weights,
                                        const fastllm::Data &k, int ratio, int startPos,
                                        fastllm::Data &output);
bool FastllmCudaDeepSeekV41CandidateBlocks(const fastllm::Data &score, int blockSize, int topkBlocks,
                                           int ratio, int startPos, fastllm::Data &output);
bool FastllmCudaDeepSeekV41IndexerTopK(const fastllm::Data &score, const fastllm::Data *candidates,
                                       int topK, int ratio, int startPos, int blockSize, fastllm::Data &output);
// DSpark 草稿侧的 markov head 整条链（src/devices/cuda/models/deepseekv41-dspark-kernels.cu）
bool FastllmCudaDeepSeekV41MarkovChain(const fastllm::Data &logits, const fastllm::Data &embedWeight,
                                       const fastllm::Data &headWeight, int anchorToken, int block,
                                       std::vector<int> &outTokens, fastllm::Data &outEmbeds);
bool FastllmCudaDeepSeekV41SparseAttentionBatch(
    const std::vector<FastllmCudaV41AttentionRequest> &requests,
    fastllm::Data &attnSink, int windowSize, float softmaxScale);
bool FastllmCudaDeepSeekV41SparseAttention(const fastllm::Data &q, const fastllm::Data &chunkKV,
                                           const fastllm::Data *ringKV, const fastllm::Data *compressedKV,
                                           const fastllm::Data *cmpIdx, fastllm::Data &attnSink,
                                           int windowSize, int startPos, float softmaxScale,
                                           fastllm::Data &output);
bool FastllmCudaDeepSeekV41HybridSparseAttention(const fastllm::Data &q, const fastllm::Data &chunkKV,
                                           const fastllm::Data *ringKV, const fastllm::Data *compressedKV,
                                           const fastllm::Data *cmpIdx, fastllm::Data &attnSink,
                                           int windowSize, int startPos, float softmaxScale,
                                           fastllm::Data &output);
bool FastllmCudaDeepSeekV41WindowStore(const fastllm::Data &chunk, fastllm::Data &ring, int startPos, int windowSize);
// rowCount limits writes to a prefix without changing the source batch stride; -1 writes all rows.
bool FastllmCudaDeepSeekV41WindowStorePrefix(const fastllm::Data &chunk, fastllm::Data &ring,
                                            int startPos, int windowSize, int rowCount);
bool FastllmCudaDeepSeekV41QuantizeActivation(const fastllm::Data &input, fastllm::Data &output);
// Input has already undergone block-32 FP8 activation quantization.
bool FastllmCudaDeepSeekV41LinearBlock32(const fastllm::Data &input, fastllm::Data &weight,
                                      fastllm::Data &output);

bool FastllmCudaDeepSeekV41QuantizeKV(const fastllm::Data &input, fastllm::Data &output,
                                      int quantMode = 1, int quantBlock = 32);

bool FastllmCudaDeepSeekV4HcPre(const fastllm::Data &x, fastllm::Data &hcFn,
                                fastllm::Data &hcScale, fastllm::Data &hcBase,
                                int hcMult, int sinkhornIters, float eps, float normEps,
                                fastllm::Data &y, fastllm::Data &post, fastllm::Data &comb);
// Decode-only fused mHC pre + RMSNorm.  Unsupported layouts return false so
// callers can fall back to DeepSeekV4HcPre followed by RMSNorm.
bool FastllmCudaDeepSeekV4HcPreNorm(const fastllm::Data &x, fastllm::Data &hcFn,
                                    fastllm::Data &hcScale, fastllm::Data &hcBase,
                                    fastllm::Data &normWeight, int hcMult,
                                    int sinkhornIters, float eps, float normEps,
                                    fastllm::Data &normOutput, fastllm::Data &post,
                                    fastllm::Data &comb);
// Decode-only fusion across an mHC transition: previous HcPost, next HcPre,
// and the next block's RMSNorm. Unsupported layouts return false.
bool FastllmCudaDeepSeekV4HcPostPreNorm(
                                    const fastllm::Data &x,
                                    const fastllm::Data &residual,
                                    const fastllm::Data &previousPost,
                                    const fastllm::Data &previousComb,
                                    fastllm::Data &nextHcFn,
                                    fastllm::Data &nextHcScale,
                                    fastllm::Data &nextHcBase,
                                    fastllm::Data &nextNormWeight,
                                    int hcMult, int sinkhornIters,
                                    float eps, float normEps,
                                    fastllm::Data &residualOutput,
                                    fastllm::Data &normOutput,
                                    fastllm::Data &nextPost,
                                    fastllm::Data &nextComb);
bool FastllmCudaDeepSeekV4HcPreDots(const fastllm::Data &x, const fastllm::Data &hcFn,
                                    int hcMult, fastllm::Data &dotsFloat);
bool FastllmCudaDeepSeekV4HcHead(const fastllm::Data &x, const fastllm::Data &hcFn,
                                 const fastllm::Data &hcScale, const fastllm::Data &hcBase,
                                 int hcMult, float eps, float normEps, fastllm::Data &output);
// FP32-accumulating mean over the mHC axis. Unsupported layouts return false
// so CPU and older/general execution retain the operator-composed fallback.
bool FastllmCudaDeepSeekV4HcMean(const fastllm::Data &x,
                                 fastllm::Data &output);
bool FastllmCudaDeepSeekV4DsparkMarkovLocalArgmax(
    const float *baseLogits, const float *markovBias,
    int *packedCandidate, int vocabSize);
// SM120 graph path: copy the root rank's tiny FP32 Markov latent once to each
// TP rank, then compute the local FP16 weight shard from that local replica.
// Unsupported devices return false and retain the operator-composed fallback.
bool FastllmCudaDeepSeekV4DsparkMarkovPeerAvailable();
bool FastllmCudaDeepSeekV4DsparkMarkovLinearPeer(
    const float *peerLatent, const fastllm::Data &localWeight,
    float *localOutput, int hiddenSize, int localVocabSize);
bool FastllmCudaDeepSeekV4DsparkMarkovSignal(
    uint32_t *signal, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovCopyPeer(
    const uint32_t *peerSignal, uint32_t *localSeen, int step,
    const float *peerLatent, float *localLatent, int hiddenSize);
bool FastllmCudaDeepSeekV4DsparkMarkovWaitPeer(
    const uint32_t *peerSignal, uint32_t *localSeen, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovSelect(
    const int *packedCandidates, const int *globalOffsets,
    int ranks, int *proposalIds, float *previousId, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovSelectPeer(
    const uint64_t *peerCandidatePointers,
    const uint64_t *peerSignalPointers, uint32_t *localSeen,
    const int *globalOffsets, int ranks, int steps,
    int *proposalIds, float *previousId, int step);
// SM120 steady-state DSpark handoff.  Wait for the root draft proposal and
// populate this rank's target decode metadata without a GPU-to-host boundary.
bool FastllmCudaDeepSeekV4DsparkPrepareTargetPeer(
    const uint32_t *peerSignal, uint32_t *localSeen,
    const int *peerProposalIds, int proposalCount,
    int anchorToken, int startPos, int32_t *decodeMeta,
    float *inputIds);
// SM120 verifier postprocess: reduce the TP-local greedy candidates, compare
// them with the draft proposal, and publish the accepted prefix on the root.
bool FastllmCudaDeepSeekV4DsparkAcceptPeer(
    const int *candidateIds, const float *candidateScores,
    const int *globalOffsets, const int *proposalIds,
    int ranks, int rows, int *result, uint32_t *readySignal);
// SM120 next-draft preamble.  Every TP rank waits for the root acceptance,
// commits the dynamic prefix into its three chronological draft KV windows,
// and fills the stable draft graph metadata/input allocations.
bool FastllmCudaDeepSeekV4DsparkPrepareDraftPeer(
    const uint32_t *peerSignal, uint32_t *localSeen,
    const int *peerResult, int baseCommittedTokens,
    const void *stageKv0, void *windowKv0,
    const void *stageKv1, void *windowKv1,
    const void *stageKv2, void *windowKv2,
    int rows, int windowSize, int headDim,
    int noiseTokenId, int proposalCount,
    int32_t *decodeMeta, float *inputIds);
bool FastllmCudaDeepSeekV4StoreWindowKVCache(const fastllm::Data &kv, int startPos,
                                             int windowSize, fastllm::Data &windowKV);
bool FastllmCudaDeepSeekV4UpdateWindowKVCache(const fastllm::Data &kv, int startPos,
                                             int windowSize, fastllm::Data &windowKV);
bool FastllmCudaDeepSeekV4UpdateWindowKVCacheGraph(const fastllm::Data &kv,
                                                   const int32_t *decodeMeta,
                                                   int windowSize, fastllm::Data &windowKV);
// Append the first appendTokens rows of kv to an already-full chronological
// window in place. Appends longer than the window retain the trailing window
// rows of that committed prefix. This keeps the cache address captured by the
// draft CUDA graph stable and needs no temporary allocation.
bool FastllmCudaDeepSeekV4AppendFullWindowKVCache(const fastllm::Data &kv,
                                                  int appendTokens,
                                                  fastllm::Data &windowKV);
bool FastllmCudaDeepSeekV4BuildWindowKVPrefix(const fastllm::Data &windowKV, int startPos,
                                             int windowSize, int prefixLen, fastllm::Data &output);
bool FastllmCudaDeepSeekV4BuildCompressedKV(const fastllm::Data &kv, const fastllm::Data &score,
                                            const fastllm::Data &ape, int rawTokenBase, int rawLen,
                                            int blockStart, int blockCount, int compressRatio,
                                            int headDim, int wideDim, bool overlap,
                                            fastllm::Data &output);
// Preserve the eager pipeline's FP32 -> BF16 -> RMSNorm -> BF16 -> RoPE /
// quantization boundaries, but finish each compressed row in one launch and
// write it directly into an already-reserved cache.
bool FastllmCudaDeepSeekV4FinalizeCompressedKV(
                                            const fastllm::Data &compressed,
                                            const fastllm::Data &normWeight,
                                            int blockStart, int compressRatio,
                                            int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow,
                                            fastllm::Data &cache);
// Drop a disjoint prefix from the two raw compressor caches in place.  The
// allocation and its reserve stride remain stable; only logical dimensions
// are shortened after the byte-identical device copy is enqueued.
bool FastllmCudaDeepSeekV4CompactCompressorRaw(fastllm::Data &kv,
                                               fastllm::Data &score,
                                               int dropLen);
bool FastllmCudaDeepSeekV4InitGraphRawRing(const fastllm::Data &raw, int rawTokenBase,
                                           fastllm::Data &ring);
bool FastllmCudaDeepSeekV4UpdateCompressedKVGraph(
                                            const fastllm::Data &kv, const fastllm::Data &score,
                                            const fastllm::Data &ape, const fastllm::Data &normWeight,
                                            const int32_t *decodeMeta, int compressRatio,
                                            int headDim, int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow,
                                            fastllm::Data &kvRing, fastllm::Data &scoreRing,
                                            fastllm::Data &compressedKV);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCached(const fastllm::Data &q, const fastllm::Data &windowKV,
                                                      const fastllm::Data &compressedKV, fastllm::Data &attnSink,
                                                      int windowSize, int startPos, int compressedCount,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, fastllm::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraph(
                                                      const fastllm::Data &q,
                                                      const fastllm::Data &windowKV,
                                                      const fastllm::Data &compressedKV,
                                                      const fastllm::Data *compressedIndices,
                                                      const fastllm::Data *compressedLengths,
                                                      fastllm::Data &attnSink, int windowSize,
                                                      int compressRatio, const int32_t *decodeMeta,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, fastllm::Data &output,
                                                      bool allowTriton = true);
// SM120-only optimized path. The two cache tensors use FlashInfer's packed
// DSv4 ABI (64-token pages, 584 logical bytes/token). These helpers return
// false on unsupported devices/layouts so callers retain the generic kernel.
bool FastllmCudaDeepSeekV4SparseMlaSm120Available();
bool FastllmCudaDeepSeekV4PrepareSparseMlaSm120Cache(
                                                      const fastllm::Data &windowKV,
                                                      int totalLen, int windowSize,
                                                      const fastllm::Data &compressedKV,
                                                      int compressedCount,
                                                      fastllm::Data &packedWindowKV,
                                                      fastllm::Data &packedCompressedKV);
// Build C4 learned-indexer candidates.  The function uses the exact SM120
// DeepGEMM MQA scorer when available and an architecture-independent CUDA
// scorer otherwise; both preserve vLLM's ascending shortcut for <=512 rows.
bool FastllmCudaDeepSeekV4BuildIndexerTopKGraph(
                                                      const fastllm::Data &q,
                                                      const fastllm::Data &weights,
                                                      const fastllm::Data &compressedKV,
                                                      const int32_t *decodeMeta,
                                                      int compressRatio,
                                                      float ropeBase,
                                                      int originalSeqLen,
                                                      float ropeFactor,
                                                      int betaFast,
                                                      int betaSlow,
                                                      fastllm::Data &indices,
                                                      fastllm::Data &lengths);

// Host adapters for existing kernels, shared by GLM's KPool indexer.
bool FastllmCudaLayerNormWithEpsilon(const fastllm::Data &input,
    const fastllm::Data &gamma, const fastllm::Data &beta,
    fastllm::Data &output, float epsilon);
bool FastllmCudaQwen4ExpandSelectedBlocks(const fastllm::Data &selected,
        int keyLength, int queryStart, int compressRatio, fastllm::Data &indices,
        const fastllm::Data *pageTable = nullptr, int pageLen = 0);
bool FastllmCudaQwen4SelectBlocks(const fastllm::Data &scores,
        int selectedK, int queryStart, int compressRatio, fastllm::Data &selected);

// Dots3-Note DSA indexer. Q RoPE/NoPE halves are FP32 after leading-RoPE,
// K is BF16 after LayerNorm + leading-RoPE, and weights are the 64 projected
// coefficients. Quantized Q/K tensors use INT8 storage for raw E4M3 bytes;
// K scales are carried separately as FP32.
bool FastllmCudaDots3NotePackIndexerKey(
        const fastllm::Data &rope, const fastllm::Data &nope,
        fastllm::Data &output);

// Pack the main-attention key directly from the per-head NoPE portion of the
// combined KV projection and the shared RoPE key. The output is
// [heads, tokens, nopeDim + ropeDim].
bool FastllmCudaDots3NotePackAttentionKey(
        const fastllm::Data &kv, const fastllm::Data &rope,
        int nopeDim, fastllm::Data &output);

// Pack the main-attention value directly from the per-head value portion of
// the combined KV projection. The logical output is [heads, tokens, valueDim];
// physical output strides are preserved for pooled-cache capacity padding.
bool FastllmCudaDots3NotePackAttentionValue(
        const fastllm::Data &kv, int nopeDim, int valueDim,
        fastllm::Data &output);

bool FastllmCudaDots3NoteQuantizeIndexer(
        const fastllm::Data &qRope, const fastllm::Data &qNope,
        const fastllm::Data &k,
        const fastllm::Data &weights, fastllm::Data &qFp8,
        fastllm::Data &foldedWeights, fastllm::Data &kFp8,
        fastllm::Data &kScales);
bool FastllmCudaDots3NoteIndexerTopK(
        const fastllm::Data &qFp8,
        const fastllm::Data &foldedWeights,
        const fastllm::Data &kFp8, const fastllm::Data &kScales,
        int startPos, int topK, fastllm::Data &indices,
        void **headScoreWorkspace = nullptr,
        size_t *headScoreWorkspaceBytes = nullptr);
// Diagnostic entry point for tests. tensorCorePathUsed is true only when the
// complete call finishes on the Tensor Core scoring path without falling back.
bool FastllmCudaDots3NoteIndexerTopKWithPathInfo(
        const fastllm::Data &qFp8,
        const fastllm::Data &foldedWeights,
        const fastllm::Data &kFp8, const fastllm::Data &kScales,
        int startPos, int topK, fastllm::Data &indices,
        void **headScoreWorkspace,
        size_t *headScoreWorkspaceBytes,
        bool *tensorCorePathUsed);
bool FastllmCudaDots3NoteSparseAttention(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &indices,
        int startPos, float scale, fastllm::Data &output);
bool FastllmCudaDots3NoteSparseAttentionPrefill(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &indices,
        int startPos, float scale, fastllm::Data &output,
        void *borrowedScratch = nullptr,
        size_t borrowedScratchBytes = 0);
bool FastllmCudaDots3NoteSlidingAttentionPrefill(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, int startPos, int windowSize,
        float scale, fastllm::Data &output);
size_t FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraphSm120ScratchBytes(
                                                      int seqlen, int heads,
                                                      int compressRatio);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraphSm120(
                                                      const fastllm::Data &q,
                                                      const fastllm::Data &windowKV,
                                                      const fastllm::Data &compressedKV,
                                                      const fastllm::Data *compressedIndices,
                                                      const fastllm::Data *compressedLengths,
                                                      fastllm::Data &packedWindowKV,
                                                      fastllm::Data &packedCompressedKV,
                                                      fastllm::Data *scratch,
                                                      fastllm::Data &attnSink,
                                                      int windowSize, int compressRatio,
                                                      const int32_t *decodeMeta,
                                                      int ropeDim, float ropeBase,
                                                      int originalSeqLen, float ropeFactor,
                                                      int betaFast, int betaSlow,
                                                      float softmaxScale,
                                                      fastllm::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedBatch(
                                                      const std::vector<fastllm::Data*> &q,
                                                      const std::vector<fastllm::Data*> &windowKV,
                                                      const std::vector<fastllm::Data*> &compressedKV,
                                                      fastllm::Data &attnSink,
                                                      int windowSize,
                                                      const std::vector<int> &startPositions,
                                                      const std::vector<int> &compressedCounts,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, fastllm::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionPrefill(const fastllm::Data &q, const fastllm::Data &kv,
                                                 fastllm::Data &attnSink, int windowSize, int startPos,
                                                 int compressRatio, int ropeDim, float ropeBase,
                                                 int originalSeqLen, float ropeFactor, int betaFast,
                                                 int betaSlow, float softmaxScale, fastllm::Data &output,
                                                 int prefixLen = 0,
                                                 bool nonCausalBlock = false,
                                                 const int32_t *decodeMeta = nullptr);
bool FastllmCudaDeepSeekV41CompactWoA(const fastllm::Data &input, const fastllm::Data &weight,
                                     int groups, int rank, fastllm::Data &output);
bool FastllmCudaDeepSeekV4WoA(const fastllm::Data &o, const fastllm::Data &woA,
                              int groups, int oRank, fastllm::Data &output,
                              bool allowTriton = true);
bool FastllmCudaDeepSeekV4PrepareMoeDownInput(
                              const fastllm::Data &gateUp,
                              fastllm::Data &downInput,
                              const float *routeScales,
                              float swigluLimit,
                              bool quantize, int activationQuantBlock = 128);
#ifdef FASTLLM_ENABLE_DSV4_WOA_DEEPGEMM_SM120
extern "C" bool FastllmCudaDeepSeekV4WoADeepGemmSm120(
                              const fastllm::Data &o,
                              const fastllm::Data &woA,
                              int groups, int oRank,
                              fastllm::Data &output);
#endif
namespace fastllm {
// Request the single-row reduction order below this thread-local threshold
// for paths that support it (notably the FP32 expert router). BF16-to-BF16
// batches of eight or more rows may use FP32-accumulating cuBLAS and must be
// compared with a numerical tolerance, not bitwise equality.
int FastllmCudaGetLinearExactBatchThreshold();
void FastllmCudaSetLinearExactBatchThreshold(int threshold);
bool FastllmCudaTryTritonDeepSeekV4WoA(const Data &o, Data &woA,
                                       int groups, int oRank, Data &output);
bool FastllmCudaTryCombinedBaSigmoidMambaSoftplus(
        const Data &input, const Data &aLog, const Data &dtBias,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        Data &sigmoidOutput, Data &softplusOutput);
bool FastllmCudaTryCombinedGdnConvInput(
        const std::vector<Data*> &caches,
        const Data &combinedInput,
        Data &weight, Data &bias, Data &output);
bool FastllmCudaTryCombinedGdnZGate(
        const Data &input, Data &weight,
        const Data &combinedGateInput,
        int gateOffset, int gateHeads,
        Data &output, float eps);
bool FastllmCudaTryCombinedGdnOutputGate(
        const Data &headMajorInput, Data &weight,
        const Data &combinedGateInput,
        int batch, int seqLen,
        int gateOffset, int gateHeads,
        Data &output, float eps);
bool FastllmCudaCanUseTritonChunkGdnPrefill(
        int batch, int chunks, int chunkSize,
        int kDim, int vDim, bool floatState);
bool FastllmCudaTryTritonChunkGdnPostConv(
        const Data &qkvInput, const Data &normWeight,
        const Data &gInput, const Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        Data &normalizedQ, Data &normalizedK,
        Data &q, Data &k, Data &v, Data &g, Data &beta,
        Data &kBeta, Data &vBeta);
bool FastllmCudaTryTritonQwen4SparseAttention(
        const Data &query, const Data &key, const Data &value,
        const Data &indices, int group, float scale, Data &output);
bool FastllmCudaTryChunkGdnRaggedPostConv(
        const Data &qkvInput, const Data &normWeight,
        const Data &combinedBaInput, const Data &aLog,
        const Data &dtBias, int baOffset,
        const std::vector<int> &seqLens, int chunkSize,
        int keyHeads, int valueHeads, int kDim, int vDim,
        float normEps, float qScale,
        Data &q, Data &k, Data &g,
        Data &kBeta, Data &vBeta);
bool FastllmCudaMappedGdnKkt(
        const Data &kBeta, const Data &k,
        int headGroup, Data &output);
bool FastllmCudaTryTritonChunkGdnRecompute(
        const Data &attn, const Data &vBeta,
        const Data &kBeta, const Data &gExp, const Data &g,
        Data &vOutput, Data &kOutput);
bool FastllmCudaChunkGatedDeltaRuleVarlenPrefill(
        Data &q, Data &k, Data &v, Data &g, Data &attn,
        Data &decayMask, Data &kCumdecay, Data &lastRecurrentState,
        bool fuseDecayMask, bool directOutputQk,
        const std::vector<int> &seqLens, Data &coreAttnOut);
// Runs only the optional Triton implementation. Unlike the availability-first
// wrapper above, this returns false without entering the native CUDA fallback.
bool FastllmCudaTryTritonChunkGdnVarlenPrefill(
        Data &q, Data &k, Data &v, Data &g, Data &attn,
        Data &decayMask, Data &kCumdecay, Data &lastRecurrentState,
        bool fuseDecayMask, bool directOutputQk,
        const std::vector<int> &seqLens, Data &coreAttnOut);
bool FastllmCudaTryTritonDeepSeekV4SparseAttentionDecodeGraph(
        const Data &q, const Data &windowKV, const Data &compressedKV,
        const Data &attnSink, int windowSize, int compressRatio,
        const int32_t *decodeMeta, float softmaxScale, float *output);
bool FastllmCudaTryTritonDeepSeekV4SqrtSoftplusRouter(
        const Data &logits, const Data &gateBias,
        float routeScale, Data &expertIndex, Data &expertScore);
}
bool FastllmCudaDeepSeekV4HcPost(const fastllm::Data &x, const fastllm::Data &residual, const float *post,
                                 const float *comb, int bsz, int seqlen, int hcMult, int dim,
                                 fastllm::Data &output);
bool FastllmCudaDeepSeekV4HcPostCudaMix(const fastllm::Data &x, const fastllm::Data &residual,
                                        const fastllm::Data &post, const fastllm::Data &comb,
                                        int bsz, int seqlen, int hcMult, int dim,
                                        fastllm::Data &output);
// 计算每个 outer 行在 [start, end) 范围内的 sum(x^2) (FP32)，用于多卡 RMSNorm 的跨卡归约。
// outer 与通道的物理布局来自 input；output sumOut 长度为 outer。
// 同时如果 copyInput == true 且 input != outputBuffer，会把 input 完整内容拷到 outputBuffer（用于后续 apply 阶段就地写回）。
bool FastllmCudaRMSNormPartSum2(const fastllm::Data &input, float *sumOut, int start, int end);
// 给定外部已经聚合好的 sumIn（长度 outer，FP32），按 partChannelsGlobal 计算 scale，并对 input[start:end) 做 weight * scale 写到 output。
// input == output 时为 in-place 操作；start/end 可以是 input 局部坐标，weight 物理上是与 partLocal 对齐的局部权重。
bool FastllmCudaRMSNormPartApply(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, const float *sumIn, float eps, int start, int end, int partChannelsGlobal);
bool FastllmCudaRMSNormSiluMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &gateInput, fastllm::Data &output, float eps);
bool FastllmCudaRMSNormSiluMulFloat16WithThreadCount(
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &gateInput,
    fastllm::Data &output, float eps, int threadCount);
bool FastllmCudaRMSNormSiluMulFloat16CombinedGate(
    const fastllm::Data &input, fastllm::Data &weight,
    const fastllm::Data &combinedGateInput,
    int gateOffset, int gateHeads,
    fastllm::Data &output, float eps);
bool FastllmCudaRMSNormSiluMulFloat16HeadMajorCombinedGate(
    const fastllm::Data &headMajorInput, fastllm::Data &weight,
    const fastllm::Data &combinedGateInput,
    int batch, int seqLen,
    int gateOffset, int gateHeads,
    fastllm::Data &output, float eps);
bool FastllmCudaLayerNorm(const fastllm::Data &input, fastllm::Data &gamma, fastllm::Data &beta, fastllm::Data &output, int axis);
bool FastllmCudaTopK(const fastllm::Data &input, fastllm::Data &output, int topk);
bool FastllmCudaSelectExpert(const fastllm::Data &logits, const fastllm::Data *gateBias, 
    fastllm::Data &index, fastllm::Data &score, int topk, bool needNorm, float routeScale);
bool FastllmCudaFusedSoftmaxSelectExpert(const fastllm::Data &logits, const fastllm::Data *gateBias,
    fastllm::Data &index, fastllm::Data &score, int topk, bool needNorm, float routeScale);
bool FastllmCudaFusedSigmoidSelectExpert(const fastllm::Data &logits, const fastllm::Data *gateBias,
    fastllm::Data &index, fastllm::Data &score, int topk, bool needNorm, float routeScale);
// Remap global expert ids in [expertStart, expertEnd) to local ids. Remote slots
// become index -1 with score 0 so fused MoE kernels can skip them entirely.
bool FastllmCudaMaskAndRemapExpertsForLocalRange(fastllm::Data &index, fastllm::Data &score,
                                                 int expertStart, int expertEnd);
bool FastllmCudaPermute(fastllm::Data &input, const std::vector<int> &axis);
bool FastllmCudaPermuteTo(const fastllm::Data &input, fastllm::Data &output,
                          const std::vector<int> &axis);
bool FastllmCudaMatMulFloatInt8(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4NoZero(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4Group(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
// Materialize the persistent device-specific INT4_GROUP representation without
// running a GEMM. Returns false when the current device/shape needs the generic
// fallback and therefore must retain the original weight and host metadata.
bool FastllmCudaPrepareInt4GroupWeight(fastllm::Data &weight);
bool FastllmCudaMatMulFloatInt4Group32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloat32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
// The half panel uses the same 1/256 weight convention as the W8A16 Linear GEMM.
bool FastllmCudaCanUnpackBlockFp8LinearWeight(const fastllm::Data &weight);
float *FastllmCudaBlockFp8Scales(fastllm::Data &weight);
void FastllmCudaUnpackBlockFp8LinearWeight(fastllm::Data &weight, int firstRow, int rows, void *halfPanel);
bool FastllmCudaQuantizeLinearWeightFP8E4M3Block128(
    const fastllm::Data &input, fastllm::Data &output);
// Requires dense, unrepacked weights on a single CUDA device.
// Supports FP16/BF16, per-row FP8, INT4/INT4_NOZERO/INT4_GROUP, and contiguous
// GGUF weights with a CUDA FP16 decoder. GGUF conversion uses bounded staging.
// INT4 uses FP16 dequantization semantics, with FP16 group metadata for INT4_GROUP.
// Empty selection quantizes all rows; nonempty selection preserves its row order.
bool FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(
        const fastllm::Data &input, fastllm::Data &output,
        const std::vector<int> &selectedRows);

bool FastllmCudaQuantizeLinearWeightNVFP4Block16(
    const fastllm::Data &input, fastllm::Data &output);
// Check the concrete GGUF layout before NUMA prefill streams it to CUDA.
bool FastllmCudaGGUFPrefillSupported(fastllm::DataType inputType, int weightType);

bool FastllmCudaMatMulFloatGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaFloatMergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                        fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaMatMulFloatFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);

bool FastllmCudaHalfMatMulFloat32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);

bool FastllmCudaConv1DPerChannelFloat32(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &bias, int inputChannels, int outputChannels, int kernel, int stride, int pad, fastllm::Data &output);
bool FastllmCudaConv1DPerChannelSiluSingleTokenFloat16(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16(fastllm::Data &cache, const fastllm::Data &newToken, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluTwoTokenFloat16(fastllm::Data &cache, const fastllm::Data &newTokens, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output, fastllm::Data *firstTokenCache = nullptr);
bool FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16(fastllm::Data &cache, const fastllm::Data &newTokens, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output, fastllm::Data **tokenCaches, int numTokenCaches);
bool FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
    const std::vector<fastllm::Data*> &caches, const fastllm::Data &newTokens,
    fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output,
    const std::vector<fastllm::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset = 0);
bool FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointersWithTable(
    const std::vector<fastllm::Data*> &caches, const fastllm::Data &newTokens,
    fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output,
    const std::vector<fastllm::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset, void **liveTable);
bool FastllmCudaShiftAppendConv1DPerChannelSiluRaggedPrefillFloat16BatchPointers(
    const std::vector<fastllm::Data*> &caches, const fastllm::Data &newTokens,
    const std::vector<int> &seqLens, fastllm::Data &weight,
    fastllm::Data &bias, fastllm::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchPointers(const std::vector<fastllm::Data*> &caches, const fastllm::Data &newToken, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers(void *cudaCachePointers, int batch, const fastllm::Data &firstCache, const fastllm::Data &newToken, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchSlots(void *cudaCachePool, void *cudaSlotIds, int batch, const fastllm::Data &firstCache, const fastllm::Data &newToken, fastllm::Data &weight, fastllm::Data &bias, fastllm::Data &output);

bool FastllmCudaPackRaggedGdnPrefillFloat16(
    const fastllm::Data &q, const fastllm::Data &k,
    const fastllm::Data &v, const fastllm::Data &b,
    const fastllm::Data &g, const std::vector<int> &seqLens,
    int paddedSeqLen, float qScale,
    fastllm::Data &qPadded, fastllm::Data &kPadded,
    fastllm::Data &vPadded, fastllm::Data &bPadded,
    fastllm::Data &gPadded);
bool FastllmCudaUnpackRaggedGdnPrefillFloat16(
    const fastllm::Data &padded, const std::vector<int> &seqLens,
    fastllm::Data &ragged);
bool FastllmCudaPackRaggedGdnPrefillChunksFloat16(
    const fastllm::Data &q, const fastllm::Data &k,
    const fastllm::Data &v, const fastllm::Data &b,
    const fastllm::Data &g, const std::vector<int> &seqLens,
    int chunkSize, float qScale,
    fastllm::Data &qPacked, fastllm::Data &kPacked,
    fastllm::Data &vPacked, fastllm::Data &bPacked,
    fastllm::Data &gPacked);
bool FastllmCudaUnpackRaggedGdnPrefillChunksFloat16(
    const fastllm::Data &packed, const std::vector<int> &seqLens,
    int chunkSize, fastllm::Data &ragged);
bool FastllmCudaGetRaggedGdnMetadata(
    const std::vector<int> &seqLens, int chunkSize,
    FastllmCudaRaggedGdnMetadataView &view);

bool FastllmCudaConv2DFloat32(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, fastllm::Data &output);

bool FastllmCudaBatchMatMul(const fastllm::Data &input0, const fastllm::Data &input1, fastllm::Data &output,
                                  int input0Spatial, int input1Spatial, int outputSpatial,
                                  int input0Stride, int input1Stride,
                                  int batch, int n, int m, int k, float alpha);
// Dense [batch, rows, channels] projections with the same one-row cuBLAS
// calls as decode. Read/write strided rows directly, without Split/Cat copies.
bool FastllmCudaBatchMatMulSingleRows(const fastllm::Data &input,
    const fastllm::Data &weight, fastllm::Data &output, bool transposeWeight, float alpha = 1.0f);
bool FastllmCudaBatchMatMulTransB(const fastllm::Data &input0, const fastllm::Data &input1, fastllm::Data &output,
                              int input0Spatial, int input1Spatial, int outputSpatial,
                              int input0Stride, int input1Stride,
                              int batch, int n, int m, int k, float alpha);
bool FastllmCudaBatchMatMulTransBHeadMapped(
    const fastllm::Data &input0, const fastllm::Data &input1,
    fastllm::Data &output, int headGroup, float alpha = 1.0f);
bool FastllmCudaRotatePosition2D(fastllm::Data &data, const fastllm::Data &positionIds,
                                 const fastllm::Data &sinData, const fastllm::Data &cosData, int rotaryDim);
bool FastllmCudaNearlyRotatePosition2D(fastllm::Data &data, const fastllm::Data &positionIds,
                                 const fastllm::Data &sinData, const fastllm::Data &cosData, int rotaryDim, int positionStride);
bool FastllmCudaLlamaRotatePosition2D(fastllm::Data &data, const fastllm::Data &positionIds,
                                 const fastllm::Data &sinData, const fastllm::Data &cosData, int rotaryDim);
bool FastllmCudaLlamaRotatePosition2DPart(fastllm::Data &data, const fastllm::Data &positionIds,
                                 const fastllm::Data &sinData, const fastllm::Data &cosData, int rotaryDim, int part);
// Fused contiguous head-wise FP16 RMSNorm + RoPE. Returns false for layouts
// not covered by this fast path; callers retain the ordinary operators.
bool FastllmCudaRMSNormRope(fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &positions, float eps, int rotateDim,
        float theta, float ropeScale, bool preciseFreq = false);
bool FastllmCudaRopeEncoding(fastllm::Data &data, const fastllm::Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq = false);
bool FastllmCudaLlama3RopeEncoding(fastllm::Data &data, const fastllm::Data &positionIds, int rotaryDim,
                                   float ropeTheta, float factor, float originalMaxPosition,
                                   float lowFreqFactor, float highFreqFactor);
bool FastllmCudaYarnRopeEncoding(fastllm::Data &data, const fastllm::Data &positionIds, int rotaryDim,
                                 float ropeTheta, float factor, float attentionFactor,
                                 float correctionLow, float correctionHigh, int mrope = 0, int sectionH = 0, int sectionW = 0);
bool FastllmCudaQwen35InterleavedRope(fastllm::Data &data, const fastllm::Data &positionIds, int rotaryDim,
                                      int sectionT, int sectionH, int sectionW,
                                      float ropeTheta, float ropeScale);
bool FastllmCudaQKVRMSNormRope(fastllm::Data &qkv, fastllm::Data &qNormWeight, fastllm::Data &kNormWeight,
                                const fastllm::Data &positionIds,
                                int q_heads, int k_heads, int head_dim,
                                int rotateDim, float eps, float ropeTheta, float ropeScale);
// 融合 QKVRMSNormRope + Split KV + AppendPagedCacheBatch
// qkv: [bs, seqlen, total_dim], qOutput: [bs*q_heads, seqlen, head_dim] (permuted)
// K/V 直接写入 paged cache
bool FastllmCudaQKVRMSNormRopeSplitAppendPagedCache(
    fastllm::Data &qkv, fastllm::Data &qNormWeight, fastllm::Data &kNormWeight,
    const fastllm::Data &positionIds,
    fastllm::Data &qOutput,
    uint8_t *pagedKData, uint8_t *pagedVData,
    int32_t *insertIndexs, int32_t *insertPositions,
    int32_t *lastPageLens,
    int q_heads, int k_heads, int head_dim,
    int rotateDim, float eps, float ropeTheta, float ropeScale,
    int pageLen, int maxPages, fastllm::DataType pagedDataType, int batch,
    int doQKNorm,
    int useLlama3 = 0, float llama3Factor = 1.0f,
    float llama3OriginalMaxPosition = 131072.0f,
    float llama3LowFreqFactor = 1.0f,
    float llama3HighFreqFactor = 32.0f,
    int useYarn = 0, float yarnFactor = 1.0f,
    float yarnAttentionFactor = 1.0f,
    float yarnCorrectionLow = 0.0f,
    float yarnCorrectionHigh = 1.0f);
bool FastllmCudaQwen35QGateKVRMSNormRopeSplitAppendPagedCache(
    fastllm::Data &qgatekv, fastllm::Data &qNormWeight, fastllm::Data &kNormWeight,
    const fastllm::Data &positionIds,
    fastllm::Data &qOutput, fastllm::Data &gateOutput,
    uint8_t *pagedKData, uint8_t *pagedVData,
    int32_t *insertIndexs, int32_t *insertPositions,
    int32_t *lastPageLens,
    int qHeads, int kHeads, int headDim,
    int rotaryDim, int sectionT, int sectionH, int sectionW,
    float eps, float ropeTheta, float ropeScale,
    int pageLen, fastllm::DataType pagedDataType, int batch,
    int doQKNorm, int useYarn = 0, float yarnFactor = 1, float yarnAttentionFactor = 1,
    float yarnCorrectionLow = 0, float yarnCorrectionHigh = 1);
struct FastllmPackedPageTable {
    const int32_t *qSizes, *pageSizes, *pageIndices, *baseTokenLens;
    int batch, pageLen;
};
bool FastllmCudaQwen35QGateKVPrefill(
    const fastllm::Data &qgatekv,
    const fastllm::Data &qNormWeight,
    const fastllm::Data &kNormWeight,
    const fastllm::Data &positionIds,
    fastllm::Data &qOutput, fastllm::Data &gateOutput,
    fastllm::Data &kOutput, fastllm::Data &vOutput,
    int qHeads, int kHeads, int headDim,
    int rotaryDim, int sectionT, int sectionH, int sectionW,
    float eps, float ropeTheta, float ropeScale,
    FastllmPackedPageTable pages = {});
bool FastllmCudaAdvanceDecodeMeta(
    int32_t *insertPositions, int32_t *lastPageLens, int batch);
bool FastllmCudaRepeatPenalty (fastllm::Data &input, fastllm::Data &penalty, fastllm::Data &penaltyScale);
bool FastllmCudaTopKTopPSampling(float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize);
// Sequential top-k then top-p, with stable token-ID ties. The device API
// borrows startup-owned scratch and may consume logits in place; no allocation.
size_t FastllmCudaTopKFirstSamplingWorkspaceBytes(int batch);
bool FastllmCudaTopKFirstSampling(float *logits, float *temperatures,
    int *topKs, float *topPs, int *output, int batch, int vocab);
bool FastllmCudaTopKFirstSamplingToDeviceWithRng(
    float *logits, float *probs, float *temperatures, int *topKs, float *topPs,
    int *penaltyIds, float *penaltyFactors, int penaltyTokens,
    int *output, float *floatOutput, int batch, int vocab,
    uint64_t *requestSeeds, uint64_t *requestOffsets, void *workspace, size_t workspaceBytes);
// Request-owned sampling workspace for CUDA Graph capture. Parameters are fixed
// at creation; SetSeed runs outside capture before every execution. Run only
// enqueues device work and writes both the actual q distribution and sampled ID.
void *FastllmCudaMtpCreateDraftSampler(int vocab, float temperature, int topK, float topP);
void *FastllmCudaMtpCreateDraftSamplerBatch(int rows, int vocab,
    const float *temperatures, const int *topKs, const float *topPs);
// Per-row persistent workspace; offset separates successive draws in one graph.
bool FastllmCudaMtpDraftSamplerRunBatch(void *sampler, float *logits, float *proposalProbs,
    float *deviceTokens, uint64_t offset);
// Change the active rows/parameters within the creation-time capacity. No allocation.
// Call before capture/replay; graph owners must preserve their captured filtering branch.
bool FastllmCudaMtpDraftSamplerSetParameters(void *sampler, int rows,
    const float *temperatures, const int *topKs, const float *topPs);
void FastllmCudaMtpDestroyDraftSampler(void *sampler);
bool FastllmCudaMtpDraftSamplerSetSeed(void *sampler);
bool FastllmCudaMtpDraftSamplerRun(void *sampler, float *logits, float *proposalProbs,
                                 float *deviceToken);
// proposalProbs is a persistent CUDA buffer; other arrays except logits are host arrays.
// Draft sampling and verification intersect top-k/top-p on the original softmax.
bool FastllmCudaMtpSampleDraft(float *logits, float *proposalProbs,
                              const float *temperatures, const int *topKs,
                              const float *topPs, int *output, int batch, int vocabSize);
// Graph-safe samplers. Device output/proposal buffers and workspace stay valid
// for the graph lifetime. Rows use independent RNG subsequences; q and tokens
// can use strided chain storage.
bool FastllmCudaMtpSampleDraftBatchDevice(float *logits, float *proposalProbs,
        float temperature, int topK, float topP, int *output, int batch, int vocabSize,
        int probabilityStride, int tokenStride, fastllm::Data &workspace);
bool FastllmCudaMtpSampleDraftDevice(float *logits, float *proposalProbs,
    float temperature, int topK, float topP, int *output, int vocabSize,
    fastllm::Data &workspace);
// Optional device consumer, invoked synchronously after sampling is queued on
// cudaStreamPerThread. Unsupported backends omit the callback and still return
// ordinary host results. Counts contain one accepted-prefix length per request;
// consumers must finish before this caller/device's next rejection sampling.
// Cross-stream consumers must establish their own producer/completion fences.
bool FastllmCudaMtpRejectionSamplingWithConsumer(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs,
    const int *draftTokenIds, int *output, int *acceptedDraftTokens,
    int batch, int draftTokens, int vocabSize,
    void (*enqueue)(const int *, void *), void *context);
bool FastllmCudaMtpRejectionSampling(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize);
// Target law used by Naive: truncate logits to k before applying nucleus sampling.
bool FastllmCudaMtpRejectionSamplingTopKFirst(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize);

bool FastllmCudaTopKTopPSamplingWithTypicalAcceptance(
                                  float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize,
                                  const int *typicalCandidateIds,
                                  const int *typicalCandidateRows,
                                  unsigned char *typicalAccepted,
                                  int *typicalRecoveredIds,
                                  int typicalCount,
                                  float typicalPosteriorThreshold,
                                  float typicalPosteriorAlpha);
bool FastllmCudaDFlashRejectionSampling(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize);
bool FastllmCudaDFlashRejectionSamplingWithProposal(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize, bool deviceProposal);
bool FastllmCudaDFlashDynamicConv(
                                  const fastllm::Data &source,
                                  const fastllm::Data &dynamicProjection,
                                  const fastllm::Data &baseKernel,
                                  fastllm::Data &output,
                                  int side, int blockSize,
                                  int hiddenSize, int groupSize,
                                  int kernelSize);
bool FastllmCudaDFlashDynamicConvAdd(
                                  const fastllm::Data &source,
                                  const fastllm::Data &dynamicProjection,
                                  const fastllm::Data &baseKernel,
                                  fastllm::Data &output,
                                  int side, int blockSize,
                                  int hiddenSize, int groupSize,
                                  int kernelSize);
bool FastllmCudaDFlashApplyRope(fastllm::Data &input,
                                const fastllm::Data &positionIds,
                                const fastllm::Data &ropeInvFreq);
bool FastllmCudaDFlashPrepareQKV(
                                  const fastllm::Data &qkv,
                                  const fastllm::Data &qNormWeight,
                                  const fastllm::Data &kNormWeight,
                                  const fastllm::Data &positionIds,
                                  const fastllm::Data &ropeInvFreq,
                                  fastllm::Data &query,
                                  fastllm::Data &key,
                                  fastllm::Data &value,
                                  int tokens, int queryHeads,
                                  int kvHeads, int headDim, float eps);
bool FastllmCudaDFlashPrepareGateup(
                                  const fastllm::Data &gateup,
                                  fastllm::Data &output,
                                  int tokens, int intermediateSize);
bool FastllmCudaDFlashMaterializeKV(
                                  const fastllm::Data &projectedKv,
                                  const fastllm::Data &kNormWeights,
                                  const fastllm::Data &positionIds,
                                  const fastllm::Data &ropeInvFreq,
                                  fastllm::Data &output,
                                  int layers, int tokens,
                                  int kvHeads, int headDim, float eps);
bool FastllmCudaDFlashMaterializeKVToCache(
                                  const fastllm::Data &projectedKv,
                                  const fastllm::Data &kNormWeights,
                                  const fastllm::Data &positionIds,
                                  const fastllm::Data &ropeInvFreq,
                                  const std::vector<fastllm::Data*> &caches,
                                  int layers, int tokens,
                                  int kvHeads, int headDim, float eps);
bool FastllmCudaDFlashCompactKVCache(
                                  const std::vector<fastllm::Data*> &caches,
                                  int keepTokens);
size_t FastllmCudaDFlashTopKScratchBytes(int rows);
bool FastllmCudaDFlashTopK(
                                  const fastllm::Data &logits,
                                  fastllm::Data &packedCandidates,
                                  fastllm::Data &scratch,
                                  int topk, int globalIdOffset);
bool FastllmCudaDFlashMergeTopK(
                                  const fastllm::Data &packedCandidates,
                                  fastllm::Data &output,
                                  int ranks, int localRows,
                                  int firstRow, int outputRows,
                                  int topk);
// Advance active positions/live lengths in the three-plane decode input buffer.
// tokens may be a UVA peer pointer only after peer access has been enabled.
bool FastllmCudaAdvanceDecodeInput(void *storage, int stride, int rows,
                                   const float *tokens = nullptr);
// tokenRows is a device table of local/UVA peer token addresses, rebound only
// while the decode pipeline is drained. Zero live lengths mark padded rows.
bool FastllmCudaAdvanceMappedDecodeInput(void *storage, int stride, int rows,
        const float *const *tokenRows, float *localPositions, int *localLengths, int localRows);
// Per-request seeds/counters preserve sampling across batch reorder and replay.
bool FastllmCudaTopKTopPSamplingToDeviceWithRng(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets);
bool FastllmCudaTopKTopPSamplingToDevice(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize);
// Optional caller-owned scratch for long-vocabulary decode softmax. No allocation
// or capture occurs in these calls; missing/undersized scratch keeps the old path.
size_t FastllmCudaSamplingSoftmaxWorkspaceSize(int batch, int vocabSize);
bool FastllmCudaTopKTopPSamplingWithWorkspace(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr, float *topPArr,
                                  int *penaltyIds, float *penaltyFactors, int penaltyTokens,
                                  int *output, float *floatOutput, int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets,
                                  void *softmaxWorkspace, size_t softmaxWorkspaceBytes);
bool FastllmCudaGreedySampling(float *logits, int *output,
                               int batch, int vocabSize);
bool FastllmCudaGreedySamplingWithFloatOutput(float *logits, int *output,
                                              float *floatOutput,
                                              int batch, int vocabSize);
bool FastllmCudaGreedySamplingWithScores(float *logits, int *output,
                                         float *scores, int batch,
                                         int vocabSize);
bool FastllmCudaGreedySamplingPackedCandidateWithIdOffset(
                                         float *logits,
                                         void *packedCandidates,
                                         int batch, int vocabSize,
                                         int idOffset);
bool FastllmCudaMergeShardedGreedyCandidates(
                                         const void *packedCandidates,
                                         int *output, float *floatOutput,
                                         int ranks, int batch);
bool FastllmCudaSampleTopK(float *topk, float *temperatures,
                           int *topKArr, float *topPArr, float *randoms,
                           int *output,
                           int batch, int maxTopK);
bool FastllmCudaApplyLognAttn (fastllm::Data &input, fastllm::Data &lognAttn, fastllm::Data &positionIds);

bool FastllmCudaAttentionBatch(fastllm::Data **q, fastllm::Data **k, fastllm::Data **v,
                          fastllm::Data **mask, fastllm::Data **output, int group, float scale, int batch);
bool FastllmCudaSplitBatch(fastllm::Data &input, fastllm::Data **outputs, int axis);
bool FastllmCudaCatBatch(fastllm::Data **inputs, fastllm::Data &output, int axis);
bool FastllmCudaMulBatch(fastllm::Data **inputs, float v, int batch, fastllm::Data **outputs);
bool FastllmCudaSoftmaxBatch(fastllm::Data **inputs, fastllm::Data **outputs, int axis, int batch);
bool FastllmCudaBatchMatMulTransBBatch(void **i0s, void **i1s, void **os,
                                      int *ns, int *ms, int *ks,
                                      int *i0Strides, int *i1Strides, float alpha, int batch);
bool FastllmCudaBatchMatMulBatch(void **i0s, void **i1s, void **os,
                                       int *ns, int *ms, int *ks,
                                       int *i0Strides, int *i1Strides, float alpha, int batch);

bool FastllmCudaHalfAttention(const fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
                          const fastllm::Data &mask, const fastllm::Data &output, int group, float scale, int maskType);
bool FastllmCudaDFlashAttention(
                          const fastllm::Data &q,
                          const fastllm::Data &k,
                          const fastllm::Data &v,
                          fastllm::Data &output,
                          int group, float scale,
                          int runtimeBlockSize, int slidingWindow);
bool FastllmCudaHalfPagedAttention(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &output, int group, float scale, bool inited = false);
bool FastllmCudaHalfPagedAttentionBatch(fastllm::Data &q, fastllm::Data &kCaches, fastllm::Data &vCaches, fastllm::Data &qSizes, fastllm::Data &pageSizes, fastllm::Data &pageIndexs, fastllm::Data &lastPageLens, fastllm::Data &output, int group, float scale, int attentionType, bool inited = false, bool sync = true, bool enableCudaGraph = false, int flashInferCudaGraph = -1, int windowLeft = -1);
// Contiguous FP16 [n,m] x [k,m]^T, FP32 accumulation, FP16 output.
// Explicit opt-in for models whose routing requires FP32 reductions.
bool FastllmCudaHalfMatMulFloat16Fp32(const void *input, const void *weight, void *output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k, bool addTo = false);
// Runs up to four no-bias FP16 projections sharing a dense input. The registry
// selects cuBLAS or tiled native reductions for the actual shape; physical tile
// sizes do not limit logical rows. Off mode retains the original selection.
bool FastllmCudaHalfMultiLinear(
    const fastllm::Data &input, const fastllm::Data *const *weights,
    fastllm::Data *const *outputs, int count);
bool FastllmCudaBf16MultiLinear(
    const fastllm::Data &input, const fastllm::Data *const *weights,
    fastllm::Data *const *outputs, int count);
bool FastllmCudaQwen4HyperReadBf16(
    const fastllm::Data &input, const fastllm::Data *block,
    const fastllm::Data *previousInjection, const fastllm::Data &norm,
    const fastllm::Data &down, const fastllm::Data &up,
    const fastllm::Data *inject, fastllm::Data *residual,
    fastllm::Data &mixed, fastllm::Data *injection, int groups, float eps);
struct FastllmCudaGdnSeqConvItem {
    float *state;
    void *captureOut;
    int startRow;
    int seqLen;
};
bool FastllmCudaHalfMultiLinearFusedConv1DSeq(
    const fastllm::Data &input, const fastllm::Data *const *weights,
    fastllm::Data *const *outputs, int count,
    const fastllm::Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
    fastllm::Data &convOutput, const void *indirectSpec = nullptr, int indirectCount = 0);
enum FastllmCudaLinearFp16Path {
    FASTLLM_CUDA_LINEAR_FP16_PATH_AUTO = 0,
    FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE = 1,
    FASTLLM_CUDA_LINEAR_FP16_PATH_CUBLAS = 2,
};
// AUTO keeps B1-B7 on the native kernels, uses the verified Qwen3.6 B8 GDN
// specialization for 5120x48 without bias, and retains cuBLAS otherwise.
// Exposed so correctness tests can verify the production dispatch policy.
FastllmCudaLinearFp16Path FastllmCudaResolveLinearFp16AutoPath(int n, int m, int k, bool addTo, bool hasBias);
// Explicit path selection is intended for correctness tests and benchmarks.
// Production callers should use AUTO through FastllmCudaHalfMatMulFloat16.
// NATIVE supports one to eight rows; CUBLAS bypasses AUTO dispatch.
bool FastllmCudaHalfMatMulFloat16WithPath(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization, FastllmCudaLinearFp16Path path);
bool FastllmCudaHalfMatMulFloat16WithRouterSpecialization(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization);
// Fuses the Qwen3.5 FP16 router and shared-gate projections for one to seven
// flattened decode rows. Larger batches keep the cuBLAS GEMM path.
bool FastllmCudaQwen35RouterSharedGateFloat16(const fastllm::Data &input, fastllm::Data &routerWeight, fastllm::Data &sharedGateWeight, fastllm::Data &routerOutput, fastllm::Data &sharedGateOutput, bool sigmoidSharedGate = false);
bool FastllmCudaHalfMatMulFloat16AddToNoBias(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt8(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEInt8Batch1Indexed(const fastllm::Data &input,
                                              fastllm::Data &scratch,
                                              fastllm::Data &output,
                                              fastllm::Data **weights,
                                              int weightsBatch,
                                              const int32_t *indices,
                                              const float *scores,
                                              int topk);
bool FastllmCudaHalfMatMulFloatInt4Group(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt4Group32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEInt4GroupBatch1Indexed(const fastllm::Data &input,
                                                   fastllm::Data &scratch,
                                                   fastllm::Data &output,
                                                   fastllm::Data **weights,
                                                   int weightsBatch,
                                                   const int32_t *indices,
                                                   const float *scores,
                                                   int topk);
bool FastllmCudaHalfMergeMOEInt4GroupSmallBatchIndexed(const fastllm::Data &input,
                                                       fastllm::Data &scratch,
                                                       fastllm::Data &output,
                                                       fastllm::Data **weights,
                                                       int weightsBatch,
                                                       const int32_t *indices,
                                                       const float *scores,
                                                       int batch,
                                                       int topk);
bool FastllmCudaHalfMergeMOEInt4GroupMarlinIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool FastllmCudaMergeMOENVFP4E4M3MarlinIndexedClamped(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk, float swigluLimit);
// Below this crossover the expert backend can select a small-batch kernel
// that consumes the original activation. Keep its input and dispatch intact.
inline bool FastllmCudaCanShareMarlinPrefillInput(fastllm::Data *const *weights, int count, uint64_t routes) {
    return weights && count >= 4 && count % 2 == 0 && !weights[0] && !weights[1] && weights[2] &&
        weights[2]->dataType == fastllm::NVFP4_BLOCK_16_E4M3 && routes > uint64_t(count / 2 - 1) * 16;
}
bool FastllmCudaTryMarlinPrefillAddShared(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, bool bf16Output = false,
        const fastllm::Data *sharedGate = nullptr);
bool FastllmCudaTryMarlinPrefillAddSharedTyped(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, fastllm::DataType outputType,
        const fastllm::Data *sharedGate);
inline bool FastllmCudaCanShareSm70PrefillInput(fastllm::Data *const *weights, int count, uint64_t routes) {
    return weights && count >= 4 && count % 2 == 0 && !weights[0] && !weights[1] && weights[2] && weights[3] &&
        ((weights[2]->dataType == fastllm::NVFP4_BLOCK_16_S884 && weights[3]->dataType == fastllm::NVFP4_BLOCK_16_S884) ||
         (weights[2]->dataType == fastllm::NVFP4_BLOCK_16_S884_E4M3 && weights[3]->dataType == fastllm::NVFP4_BLOCK_16_S884_E4M3)) &&
        routes > 256;
}
bool FastllmCudaTrySm70PrefillAddSharedTyped(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, fastllm::DataType outputType,
        const fastllm::Data *sharedGate);
bool FastllmCudaTrySm70DecodeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data &gateUp, fastllm::Data &middle,
        fastllm::Data &metadata, fastllm::Data **weights, int count,
        int parallelJoinLayer, bool fp16Output);
bool FastllmCudaTryMarlinPrefillCombineRows(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, fastllm::DataType outputType,
        const fastllm::Data *sharedGate, fastllm::TpPrefillCombine *combine);
// Independent BF16 rows preserve the batch-1 Marlin reduction schedule.
// Returns false before launching when the shape cannot share bounded scratch.
bool FastllmCudaMergeMOENVFP4E4M3MarlinRows(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &activation, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool FastllmCudaSwigluClamped(
        const fastllm::Data &input, float limit, fastllm::Data &output);
#ifndef USE_ROCM
// Model-facing interface for the opt-in GPU expert cache. Preparation validates
// compact GGUF, NVFP4 or FP8 SwiGLU weights behind this format-independent interface.
struct FastllmCudaMoeCacheLayer {
    fastllm::Data *const *weights = nullptr;
    int weightsBatch = 0;
    // Opt in explicitly: V4.1 applies scores before FP8 block-32 activation
    // quantization and requires BF16 rounding at both projections.
    bool deepSeekV41 = false;
    float swigluLimit = 0.0f;
    // GLM: BF16 projections, scores before block-128 FP8 down activation,
    // without V4.1's block-32 quantization of the incoming activation.
    bool glm5 = false;
    // PP cache placement only; -1 permits every device. Expert-distributed
    // execution supplies its own ownership and does not use this restriction.
    int cacheDevice = -1;
    bool qwen38FlashNext = false; // Explicit caller profile; Standard arithmetic.
    bool standardFp8Graph = false; // Opt in to FP32 routed FP8 decode and verification.
};
// One anchor plus up to eight speculative tokens. Larger prefill batches
// keep using the configured MoE backend.
constexpr int FASTLLM_CUDA_MOE_CACHE_MAX_BATCH = 9;
// Packed FP8 expert parallelism has independent metadata and scratch.
// Do not enlarge the fixed-size native decode graphs for other formats.
constexpr int FASTLLM_CUDA_MOE_FP8_EP_MAX_ROWS = 32;

// A registered NUMA table may expose packed rows instead of its original
// block scales. The EP backend checks the registered layout before launch.
inline bool FastllmCudaMoePackedFp8Candidate(const std::vector<fastllm::Data *> &weights) {
    if (weights.size() < 4 || !weights[2] || !weights[3]) return false;
    const auto &gate = *weights[2], &down = *weights[3];
    const auto type = gate.dataType;
    return type == down.dataType && (type == fastllm::FP8_E4M3_BLOCK_128 || type == fastllm::FP8_E4M3) &&
        gate.dims.size() == 2 && down.dims.size() == 2 &&
        gate.dims[1] > 0 && down.dims[1] > 0 && gate.dims[1] % 256 == 0 && down.dims[1] % 256 == 0;
}

// Startup only, once warmup users have quiesced and before serving graphs.
bool FastllmCudaAllocateMoePages(fastllm::PagedCacheManager &pool);
void FastllmCudaShareMoePages(const fastllm::WeightMap &weights,
                             const std::vector<fastllm::PagedCacheManager *> &pools);
void FastllmCudaGrowMoeCache(const std::vector<std::vector<fastllm::Data *>> &weights,
                            int device, uint64_t extraBytes, uint64_t headroom);
bool FastllmCudaMoeCacheRequested();
// With a registration callback, retain only original metadata and borrow the
// registered pinned NUMA weights through byte-layout views. No duplicate
// host weight snapshot is made, including during preparation. The callback
// must not reenter cache APIs. Unsupported layouts or failed registration
// leave no published cache; the configured MoE backend remains usable.
// Borrowed shards must remain alive and unchanged until cache release.
// Without a callback, snapshot the host weights for the ordinary CUDA cache.
// allowStreaming permits a zero resident-cache budget when a registered NUMA
// backend can execute misses with temporary GPU uploads. It requires a callback.
bool FastllmCudaPrepareMoeCache(
        const FastllmCudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights = {}, bool allowStreaming = false);
// Explicit subgroup reservations remain inside the model's per-device budget.
// Fully resident groups fail if their executing device cannot hold every record.
bool FastllmCudaPrepareMoeCacheWithBudgets(
        const FastllmCudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights, bool allowStreaming,
        const std::map<int, uint64_t> &deviceBudgets, bool fullyResident);
bool FastllmCudaMoeCacheIsQwen38(fastllm::Data **weights, int weightsBatch);
bool FastllmCudaCanRunMoeCache(
        fastllm::Data **weights, int weightsBatch);

// Snapshot of canonical or native shared expert records on this GPU.
// create permits lazy allocation of a prepared cache; no admission/eviction
// is performed. The caller must finish
// using these pointers before the next decode/cache mutation or cache release.
struct FastllmCudaMoePrefillResidents {
    std::vector<const void *> weights; // gate/down pairs, zero-based expert IDs
    int weightType = -1;
    int gateType = -1, downType = -1, hidden = 0, inter = 0;
    int ownerRank = 0, ownerCount = 1;
    bool nativeGlm = false; // GGUF grouped backend math compatibility
    bool nativeGGUF = false; // Preserve packed NUMA records; grouped prefill restores its working tiles.
    bool nativeWeights = false; // Directly consumed by existing host-prefill kernels.
    bool sharedWeights = false; // Native or losslessly restored NUMA layout.
};
bool FastllmCudaGetMoePrefillResidents(fastllm::Data **weights, int experts,
                                  FastllmCudaMoePrefillResidents &view, bool create = false);

// Reservations exclude all currently active resident experts. Compatible layouts
// upload directly into these gate/down destinations; other native NUMA uploads
// use StoreMoePrefillExpert. Publish after both projections are ready on the same
// stream. The model serializes calls on each device.
struct FastllmCudaMoePrefillPlan {
    std::vector<void *> weights;
    std::vector<int> keys, slots;
    void *cache = nullptr;
    int table = -1;
};
void FastllmCudaPlanMoePrefill(fastllm::Data **weights, int experts,
    const int32_t *indices, const float *scores, int rows, int topk,
    const std::unordered_set<int> &selected, FastllmCudaMoePrefillPlan &plan);
void FastllmCudaPublishMoePrefill(const FastllmCudaMoePrefillPlan &plan);
// Retain an already-uploaded NUMA expert without uploading its weights again.
// The source tensors remain valid until the current compute stream completes.
void FastllmCudaStoreMoePrefillExpert(const FastllmCudaMoePrefillPlan &plan,
    int expert, const fastllm::Data &gate, const fastllm::Data &down);

struct FastllmCudaMoeGGUFCacheView {
    const uint8_t *records;
    const int32_t *routeSlots;
    size_t recordStride, downOffset;
    int gateType, downType, hidden, inter;
    void *workspace = nullptr;
    size_t workspaceBytes = 0;
    const uint64_t *slotOffsets = nullptr;
    // Reuse the Q8_1 input prefix produced by an earlier call on this stream.
    // Only valid for the same input/shape and workspace within one MoE call.
    // Gate/down scratch may change; the input prefix must remain untouched.
    bool q8InputPrepared = false;
    bool preserveMissing = false; // A second sparse pass must retain resident results.
    // Optional compact list of active routes into the original [rows, topk]
    // batch. Input rows and perExpert destinations use this mapping; slots
    // and activation scratch use compact order. Entries must be distinct.
    const int32_t *routeMap = nullptr;
    int routeCount = 0;
    // Temporary DMA and whole-expert GLM cache records can retain NUMA's
    // cross-interleaved gate/up and R4 packing. -1 means canonical GGUF.
    int numaGateType = -1, numaDownType = -1;
    // Optional device table of separately allocated canonical records. Disk
    // caches can batch resident experts without copying them into one arena.
    const uint8_t *const *recordPointers = nullptr;
    // Optional device-side count for compact perExpert calls. routeCount is
    // the launch bound; only the first *activeRouteCount entries are read or
    // written. Keep this count and the routing arrays alive through replay.
    const int32_t *activeRouteCount = nullptr;
    // Immutable Q8_1 [rows, hidden] input shared by forked resident/miss
    // branches. The producer must precede both branches; gate scratch stays
    // private. Null retains this view's ordinary workspace/input preparation.
    const void *preparedQ8Input = nullptr;
    bool exactSubwarp = false; // Qwen verification; other callers retain warp kernels.
    float swigluLimit = 0.f;
};
bool FastllmCudaMoeGGUFCacheNeedsPreparation(const fastllm::Data &input,
    const FastllmCudaMoeGGUFCacheView &view, int topk);
bool FastllmCudaMoeGGUFPrepareQ8Input(const fastllm::Data &input, void *destination, size_t bytes);
bool FastllmCudaMoeGGUFCacheSupported(int type, int columns);
bool FastllmCudaMoeGGUFCacheNumaSupported(int gateType, int downType,
    int hidden, int inter, int rows);
bool FastllmCudaMoeGlm5GGUFCacheSupported(int gateType, int downType, int hidden, int inter);
bool FastllmCudaMoeGlm5GGUFCacheNumaSupported(int gateType, int downType, int hidden, int inter);
// Canonical or supported NUMA IQ/K-quant records. Match GLM GGUF's Q8_K
// activations, asymmetric clamp, score placement and BF16 boundaries.
bool FastllmCudaMoeGlm5GGUFCacheCompute(
        const fastllm::Data &input, fastllm::Data &activation,
        const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert);
// Two-rank row TP: each record contains half the gate/up rows
// and half the down output rows. Gate activations must be all-gathered before
// the down stage; outputs retain full strides and original BF16 boundaries.
bool FastllmCudaMoeGlm5GGUFTpStage(bool down, int rank,
        const fastllm::Data &input, fastllm::Data &activation,
        const FastllmCudaMoeGGUFCacheView &view, const float *scores,
        int topk, float swigluLimit, float *perExpert);
// GPU-only GLM GGUF experts; shares the scored cache arithmetic and keeps
// routing on CUDA. Long prefills are tiled with bounded scratch storage.
bool FastllmCudaMergeMOEGlm5GGUFResident(
        const fastllm::Data &input, fastllm::Data &activation,
        fastllm::Data &workspace, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk, float swigluLimit);
// V4.1 cache records borrow NUMA's cross-interleaved Q2_K/Q4_K R4 blocks.
// Input already has the model's block-32 FP8 boundary. Scores precede
// down-input quantization, and per-expert outputs are rounded to BF16.
bool FastllmCudaMoeV41GGUFCacheCompute(
        const fastllm::Data &input, fastllm::Data &activation,
        const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert);
// Q8_1 input/mid activations and per-expert down results, reused on one stream.
size_t FastllmCudaMoeGGUFCacheWorkspaceBytes(int hidden, int inter);
size_t FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(int hidden, int inter, int rows, int topk);
// True when both stages support Q8 for single-token decode. Each supported
// stage can run independently for decode/verifier rows. Large prefill batches
// retain their existing grouped MMQ or legacy dispatch.
bool FastllmCudaMoeGGUFCacheQ8Supported(int gateType, int downType, int hidden, int inter);
bool FastllmCudaMoeGGUFCacheCompute(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert = nullptr);
// Gate weights are already ready on the calling stream. Down weights may
// still be uploading; optional timing events exclude that wait from compute.
struct FastllmCudaMoeStageEvents {
    // Keep this host-facing header independent of CUDA runtime types.
    void *downReady = nullptr, *gateDone = nullptr, *downStart = nullptr;
};
bool FastllmCudaMoeGlm5GGUFCacheComputeStaged(
        const fastllm::Data &input, fastllm::Data &activation,
        const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert,
        const FastllmCudaMoeStageEvents &events);
bool FastllmCudaMoeGGUFCacheComputeStaged(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert,
        const FastllmCudaMoeStageEvents &events);
// perExpert, when provided, receives unweighted FP32 [rows, topk, hidden]
// results; missing route slots write zero. The caller owns the final reduction.
// Use the same fused kernels with immutable GPU weight pointers. Routing stays
// on CUDA; only a pointer table is uploaded, without copying/repacking weights.
// Accepts 1..32 rows with the decode kernels; larger batches use grouped MMQ
// when supported. Indices/scores are contiguous [rows, topk]. Decode rows
// retain the single-token expert order and rounding. Scratch is caller-owned.
bool FastllmCudaMergeMOEGGUFResidentIndexed(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &workspace, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk);
// Invalidate pointer tables before any participating weight changes storage.
void FastllmCudaReleaseMoeGGUFResident(const fastllm::Data *weight);

// GPU route grouping and packed expert MMQ for prefill. Workspace sizing also
// checks type, shape and device support; zero leaves the ordinary path intact.
size_t FastllmCudaMoeGGUFGroupedWorkspaceBytes(
    int gateType, int downType, int rows, int hidden, int inter,
    int experts, int topk, bool deepSeekV41 = false);
bool FastllmCudaMoeGGUFGrouped(
    const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &output,
    const void *weightPointers, const int32_t *indices, const float *scores,
    void *workspace, int gateType, int downType, int hidden, int inter,
    int experts, int topk, bool deepSeekV41 = false, float swigluLimit = 0.0f);
// NUMA GPU-assisted prefill: reuse resident experts and stream the worker's
// misses through upload, layout restoration and grouped MMQ. Ordinary GGUF
// can retain uploaded weights in the cache; host weights stay immutable.
// Caller serializes and retains scratch on this GPU.
bool FastllmCudaMergeMOEGGUFHost(const fastllm::Data &input,
    fastllm::Data &gate, fastllm::Data &workspace, fastllm::Data &output,
    fastllm::Data **weights, int expertCount, const int32_t *indices,
    const float *scores, int topk, const std::unordered_set<int> &experts,
    bool crossSwiglu, bool deepSeekV4Mode = false, float swigluLimit = 0.0f,
    int activationQuantBlock = 128);
// Eager single-token decode: generic FP32 or explicitly registered V4.1
// BF16 math. Adapters execute disjoint CPU/CUDA subsets with shared scheduling.
bool FastllmCudaCanRunMoeHybrid(fastllm::Data **weights, int weightsBatch);
// Registered backend has a bounded, cache-aware multi-row implementation.
bool FastllmCudaCanRunMoeHybridPrefill(fastllm::Data **weights, int weightsBatch);
bool FastllmCudaMoeCacheFullyResident(fastllm::Data **weights, int weightsBatch);
// Optional single-token callback runs once after routing copies, never on
// rejection. It must not reenter the cache or alter its tensor allocations.
bool FastllmCudaMergeMOEHybrid(const fastllm::Data &input,
        const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel = {});
// Cooperative eager decode/verify: every TP rank calls once with the same
// context and row count (up to FASTLLM_CUDA_MOE_CACHE_MAX_BATCH, or
// FASTLLM_CUDA_MOE_FP8_EP_MAX_ROWS for packed FP8).
// routingRank supplies routes and executes the single NUMA subset (default 0).
// Each GPU computes its resident experts (expert ID modulo rank count); the
// caller sums the returned rank-local contributions. Physical expert ownership
// stays fixed when a PP layer changes routingRank.
// Rejection is collective and precedes every launchParallel callback.
struct FastllmCudaMoeExpertParallel;
struct FastllmCudaMoeExpertParallelStats {
    uint64_t steps = 0, cpuRoutes = 0, multiGpuSteps = 0;
    std::vector<uint64_t> gpuRoutes, admissions;
    // gpuRoutes includes temporary uploads; the difference is streamed work.
    std::vector<uint64_t> residentRoutes;
};
std::shared_ptr<FastllmCudaMoeExpertParallel> FastllmCudaCreateMoeExpertParallel(int ranks);
// Read only between calls, after all ranks have finished expert dispatch.
FastllmCudaMoeExpertParallelStats FastllmCudaGetMoeExpertParallelStats(
        const FastllmCudaMoeExpertParallel &state);
// Capture the single-row routing readback after an established EP warmup.
// Buffers remain owned by state; callers must retain it for the graph lifetime.
bool FastllmCudaMoeExpertParallelReadback(FastllmCudaMoeExpertParallel &state, int rank,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score);
bool FastllmCudaMergeMOEExpertParallel(FastllmCudaMoeExpertParallel &state, int rank,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel = {}, int routingRank = 0,
        bool preparedReadback = false);
bool FastllmCudaCanRunMoeCacheSmallBatch(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, fastllm::Data **weights,
        int weightsBatch, fastllm::MoeGateType gateType);
void FastllmCudaReleaseMoeCache(
        fastllm::Data **weights, int weightsBatch);
bool FastllmCudaMergeMOECache(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk);
// Slot pointer tables are device-resident and stable for the lifetime of a
// cache. Inputs/outputs are already allocated; this adapter only launches
// the existing indexed FP8 compute kernels on cudaStreamPerThread.
struct FastllmCudaMoeFP8CacheView {
    fastllm::DataType weightType;
    uint8_t **gateWeights;
    uint8_t **downWeights;
    float **gateScales;
    float **downScales;
    int gateBlockM, gateBlockK, downBlockM, downBlockK;
};
// Packed EP routes refer to the original token/Top-K positions, including
// repeated experts. The optional device count bounds padded graph launches.
bool FastllmCudaMoeFP8CacheRoutes(
        const fastllm::Data &input, fastllm::Data &gate, const FastllmCudaMoeFP8CacheView &view,
        const int32_t *slots, const int32_t *routes, int count, const int32_t *active,
        int topk, float *perExpert);
bool FastllmCudaMoeFP8CacheCompute(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const FastllmCudaMoeFP8CacheView &view,
        const int32_t *slots, const float *scores, int topk,
        float *perExpert = nullptr);
bool FastllmCudaMoeFP8CacheComputeStaged(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const FastllmCudaMoeFP8CacheView &view,
        const int32_t *slots, const float *scores, int topk, float *perExpert,
        const FastllmCudaMoeStageEvents &events);
#endif
bool FastllmCudaNVFP4E4M3GroupedMoeSupported(int device);
bool FastllmCudaHalfMatMulFloatInt4Group128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt4NoZero(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
void FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaFloat32MergeMOEBFloat16Indexed(
    const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
    fastllm::Data &gate, fastllm::Data &middle, fastllm::Data &parts, fastllm::Data &output,
    fastllm::Data **weights, int weightsBatch);

bool FastllmCudaRegisterMoeFp8ExpertTableFromPacked(fastllm::Data **weights, int weightsBatch, int hidden, int inter,
                                                    void *packedGateWeights, void *packedGateScales,
                                                    void *packedDownWeights, void *packedDownScales,
                                                    int gateBlockM, int gateBlockK, int downBlockM, int downBlockK);
bool FastllmCudaHalfMergeMOEFP8E4M3Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                          fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                          bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOEFP8E4M3Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                 fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                 const float *scores, int topk, int hidden, int inter,
                                                 bool allowWarpSpecialization = true);
bool FastllmCudaHalfMergeMOEFP8E4M3Block128Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                         fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfFusedMOEFP8E4M3(const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
                                    fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
                                    fastllm::Data &w1, fastllm::Data &output,
                                    int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                    bool allowWarpSpecialization = true);
bool FastllmCudaHalfFusedMOEFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
                                            fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
                                            fastllm::Data &w1, fastllm::Data &output,
                                            int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool FastllmCudaHalfMergeMOEFP8E4M3SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                     fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOEFP8E4M3GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                  fastllm::Data **weights, int weightsBatch,
                                                  const int *routeRows, const float *routeScales,
                                                  const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                  int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                        fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                               fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                               const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1IndexedSharedFP8(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                        fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                        const float *scores, float sharedScale,
                                                        int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                   fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                fastllm::Data **weights, int weightsBatch,
                                                const int *routeRows, const float *routeScales,
                                                const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaFloatMatMulGGUFMMQ(const void *input, const void *weight,
                                void *output, int weight_type,
                                int n, int m, int k, void *stream);
bool FastllmCudaHalfMatMulGGUFMMQ(const void *input, const void *weight,
                                 void *output, int ggmlType,
                                 int n, int m, int k, void *stream);
bool FastllmCudaBFloat16MatMulGGUFMMQ(const void *input, const void *weight,
                                     void *output, int ggmlType,
                                     int n, int m, int k, void *stream);
bool FastllmCudaHalfMatMulGGUFMMVQ(const void *input, const void *weight,
                                  void *output, int ggmlType,
                                  int n, int m, int k, void *stream);
bool FastllmCudaBFloat16MatMulGGUFMMVQ(const void *input, const void *weight,
                                      void *output, int ggmlType,
                                      int n, int m, int k, void *stream);
bool FastllmCudaFloatMatMulGGUFMMVQ(const void *input, const void *weight,
                                   void *output, int ggmlType,
                                   int n, int m, int k, void *stream);
bool FastllmCudaHalfGgufGateUpSiluMulMMVQ(
        const void *input, const void *gateWeight, const void *upWeight,
        void *output, int ggmlType, int n, int m, int k, void *stream);
bool FastllmCudaHalfGgufGateUpSiluMul(const fastllm::Data &input,
                                     fastllm::Data &gateWeight,
                                     fastllm::Data &upWeight,
                                     fastllm::Data &output,
                                     int n, int m, int k);
bool FastllmCudaHalfGgufMergedGateUpSiluMul(
        const fastllm::Data &input, fastllm::Data &weight,
        fastllm::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                       fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                       bool scoresOnCuda, int topk, int hidden, int inter);

// Gather a single K=256 embedding row and multiply directly into a preallocated BF16 output.
// Write a BF16 projection into a column range of an already peer-accessible device buffer.
bool FastllmCudaTryBf16ColumnProjection(const fastllm::Data &input, const fastllm::Data &weight,
        uint16_t *firstColumn, int rowPitch);
bool FastllmCudaIndexedBf16Gemv(const fastllm::Data &ids, const fastllm::Data &table,
        const fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaBFloat16MatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
// Hopper BF16 Indexer, K=4096 and Q/K/score widths 2048/128/16. Wq owns the
// packed allocation; Wk/weights borrow its trailing rows. Shapes and separate
// Linear remain valid. Pack once before graph warmup; keep weights immutable
// and Wq alive while the slices are used. Unsupported layouts return false.
bool FastllmCudaPackIndexerWeights(fastllm::Data &wq, fastllm::Data &wk, fastllm::Data &weights);
// Project all three outputs, preserving BF16 rounding before weights scaling.
// Scratch may alias a later operator's output, but not input or these outputs.
// Supports 1..256 rows; unsupported inputs return false without writing outputs.
bool FastllmCudaIndexerProjection(const fastllm::Data &input,
    const fastllm::Data &wq, const fastllm::Data &wk, const fastllm::Data &weights,
    fastllm::Data &query, fastllm::Data &key, fastllm::Data &scores, fastllm::Data &scratch,
    const fastllm::Data *kNormWeight = nullptr, const fastllm::Data *kNormBias = nullptr,
    const fastllm::Data *positions = nullptr, int rotaryDim = 0, float theta = 0.0f,
    bool *fusedNormRope = nullptr);
bool FastllmCudaBFloat16MatMulInt4Group32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFloat32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                              fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                              bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                     fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int topk, int hidden, int inter,
                                                     bool allowWarpSpecialization = true);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Block128Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                             fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                             const float *scores, int topk, int hidden, int inter);
bool FastllmCudaBFloat16FusedMOEFP8E4M3(const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
                                        fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
                                        fastllm::Data &w1, fastllm::Data &output,
                                        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                        bool allowWarpSpecialization = true);
bool FastllmCudaBFloat16FusedMOEFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up,
                                                fastllm::Data &down, const fastllm::Data &index, const fastllm::Data &score,
                                                fastllm::Data &w1, fastllm::Data &output,
                                                int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool FastllmCudaBFloat16MergeMOEFP8E4M3SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                         fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOEFP8E4M3GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                      fastllm::Data **weights, int weightsBatch,
                                                      const int *routeRows, const float *routeScales,
                                                      const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                      int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                            fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                            bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1Indexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                   fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1ExpertParallel(const fastllm::Data &input, fastllm::Data &w1,
                                                      fastllm::Data &output, fastllm::Data **weights,
                                                      int weightsBatch, const int32_t *globalIndices,
                                                      const float *scores, int topk,
                                                      int ownerRank, int ownerCount);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1ExpertParallel(const fastllm::Data &input, fastllm::Data &w1,
                                                           fastllm::Data &output, fastllm::Data **weights,
                                                           int weightsBatch, const int32_t *globalIndices,
                                                           const float *scores, int topk,
                                                           int ownerRank, int ownerCount);
bool FastllmCudaHalfMergeMOEVllmMarlinBatch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount);
bool FastllmCudaBFloat16MergeMOEVllmMarlinBatch1ExpertParallel(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        bool deepSeekV41 = false, float swigluLimit = 0.0f,
        const fastllm::Data *prequantizedInput = nullptr);

// Optional verification epilogue: preserve routed/shared BF16 rounding,
// then write the BF16 input of the existing rank reduction. Returns false
// before arithmetic for unsupported shapes; the caller retains ordinary join.
bool FastllmCudaV41MarlinExpertParallelShared(
        const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        float swigluLimit,
        const fastllm::Data *prequantizedInput,
        const fastllm::Data &sharedPartial, fastllm::Data &joinedOutput, int parallelJoinLayer);
#ifdef USE_ROCM
inline int FastllmCudaNvfp4ExpertShardAlignment(const std::vector<int> &) { return 128; }
#else
int FastllmCudaNvfp4ExpertShardAlignment(const std::vector<int> &devices);
#endif
bool FastllmCudaPrepareNVFP4E4M3Moe(fastllm::Data **weights, int weightsBatch);
void FastllmCudaReleaseMergeMOEVllmMarlinCache(const fastllm::Data *layerKey);
// Read-only readiness check: no repacking or allocation during graph capture.
bool FastllmCudaV41MarlinGraphReady(const fastllm::Data *layerKey, int rows,
        const fastllm::Data *prequantizedInput = nullptr);
// Resident backend admission, independent of checkpoint bit width. Unknown
// backends and CPU routing fallbacks must not enter a GPU MoE graph.
bool FastllmCudaExl3MoeGraphReady(const fastllm::Data *key, int rows, int topk);
bool FastllmCudaV41MoeGraphReady(const fastllm::Data *layerKey, int rows, int topk,
        const fastllm::Data *prequantizedInput = nullptr);
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
bool FastllmCudaBFloat16MergeMOEDeepGemmSm120ExpertParallel(
        const fastllm::Data &input, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *globalIndices, const float *scores,
        int topk, int ownerRank, int ownerCount, float swigluLimit);
bool FastllmCudaBFloat16MergeMOEDeepGemmSm120TensorParallel(
        const fastllm::Data &input, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch,
        const int32_t *globalIndices, const float *scores, int topk,
        float swigluLimit);
void FastllmCudaReleaseMergeMOEDeepGemmSm120Cache(
        const fastllm::Data *layerKey);
#endif
bool FastllmCudaBFloat16MergeMOENVFP4Batch1IndexedSharedFP8(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                            fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                            const float *scores, float sharedScale,
                                                            int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4SmallBatchIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                                       fastllm::Data **weights, int weightsBatch, const int32_t *indices,
                                                       const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4GroupedIndexed(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
                                                    fastllm::Data **weights, int weightsBatch,
                                                    const int *routeRows, const float *routeScales,
                                                    const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128ToFloat(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128AddTo(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3PerChannel(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassCanLinearFP8E4M3Block128(const fastllm::Data &weight, fastllm::DataType actType, int n, int m, int k);
bool FastllmCudaCutlassAcquireFp8InputScratch(int rows, int cols, void **quantOut, float **scalesOut);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(const void *quantInput, const float *inputScales, fastllm::Data &weight, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128Multi(const fastllm::Data &input, fastllm::Data *const *weights, fastllm::Data *const *outputs, int count, const std::function<void()> &afterQuantize = {}, const std::function<void(int)> &afterEach = {});
bool FastllmCudaCutlassLinearFP8E4M3Block128Add(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNorm(const fastllm::Data &input, fastllm::Data &normWeight, float eps, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
        const fastllm::Data &input, fastllm::Data &normWeight, float eps,
        fastllm::Data &normOutput,
        fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
        const fastllm::Data &headMajorInput, fastllm::Data &normWeight,
        const fastllm::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
        const fastllm::Data &headMajorInput, fastllm::Data &normWeight,
        const fastllm::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAvailable();
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAdd(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4Block16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4Block16E8M0(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulGGUF(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MergeMOEGGUFBatch1(const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
                                           fastllm::Data **gateups, fastllm::Data **downs, const float *scores,
                                           bool scoresOnCuda, int topk, int hidden, int inter);

bool FastllmCudaTritonLinearFP8E4M3Block128(
    const char *quantCubitPath, const char *quantKernelName, int quantNumWarps, int quantShared,
    const char *matmulCubitPath, const char *matmulKernelName, int matmulNumWarps, int matmulShared,
    int blockM, int blockN, int blockK, int groupSizeM, bool packedWeight, bool stridedMatmul,
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output,
    int n, int m, int k);

bool FastllmCudaTritonLinearFP8E4M3Block128FromSwiglu(
    const char *quantCubitPath, const char *quantKernelName, int quantNumWarps, int quantShared,
    const char *matmulCubitPath, const char *matmulKernelName, int matmulNumWarps, int matmulShared,
    int blockM, int blockN, int blockK, int groupSizeM, bool packedWeight, bool stridedMatmul,
    const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output,
    int n, int m, int k);

bool FastllmCudaTritonDeepSeekV4WoA(
    const char *cubinPath, const char *kernelName, int numWarps, int shared,
    int blockTokens, int blockOut, int blockHidden,
    const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output,
    int numTokens, int groups, int outRank, int hiddenSize);

bool FastllmCudaTritonDeepSeekV4SparseAttentionDecodeGraph(
    const char *splitCubinPath, const char *splitKernelName,
    int splitNumWarps, int splitShared,
    const char *mergeCubinPath, const char *mergeKernelName,
    int mergeNumWarps, int mergeShared,
    int compressedCapacity, int numSplits, int splitSize,
    int splitHeadBlock, int blockD, int mergeBlockD, const fastllm::Data &q,
    const fastllm::Data &windowKV, const fastllm::Data &compressedKV,
    const fastllm::Data &attnSink, int windowSize, int compressRatio,
    const int32_t *decodeMeta, float softmaxScale, float *output);

bool FastllmCudaTritonDeepSeekV4SqrtSoftplusRouter(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared, int numExperts, int topk, int blockN,
    const fastllm::Data &logits, const fastllm::Data &gateBias,
    float routeScale, fastllm::Data &expertIndex,
    fastllm::Data &expertScore);

bool FastllmCudaTritonChunkGatedDeltaRulePrefill(
    const char *hCubinPath, const char *hKernelName, int hNumWarps, int hShared,
    const char *oCubinPath, const char *oKernelName, int oNumWarps, int oShared,
    const char *oFusedDecayCubinPath,
    const char *oFusedDecayKernelName,
    int oFusedDecayNumWarps, int oFusedDecayShared,
    const char *hPrecomputedScaleCubinPath,
    const char *hPrecomputedScaleKernelName,
    int hPrecomputedScaleNumWarps, int hPrecomputedScaleShared,
    bool precomputeScale, bool fuseDecayMask,
    int chunks, int chunkSize, int kDim, int vDim,
    int hBlockV, int oBlockV,
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn,
    fastllm::Data &decayMask, fastllm::Data &kCumdecay,
    fastllm::Data &lastRecurrentState, fastllm::Data &coreAttnOut);

bool FastllmCudaTritonChunkGatedDeltaRuleVarlenPrefill(
    const char *hCubinPath, const char *hKernelName,
    int hNumWarps, int hShared,
    const char *oCubinPath, const char *oKernelName,
    int oNumWarps, int oShared,
    const char *oFusedDecayCubinPath,
    const char *oFusedDecayKernelName,
    int oFusedDecayNumWarps, int oFusedDecayShared,
    const char *hPrecomputedScaleCubinPath,
    const char *hPrecomputedScaleKernelName,
    int hPrecomputedScaleNumWarps, int hPrecomputedScaleShared,
    const char *oDirectQkCubinPath,
    const char *oDirectQkKernelName,
    int oDirectQkNumWarps, int oDirectQkShared,
    bool precomputeScale, bool fuseDecayMask, bool directOutputQk,
    int maxChunks, int chunkSize, int kDim, int vDim,
    int hBlockV, int oBlockV, const std::vector<int> &seqLens,
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn,
    fastllm::Data &decayMask, fastllm::Data &kCumdecay,
    fastllm::Data &lastRecurrentState,
    fastllm::Data &coreAttnOut);

bool FastllmCudaTritonChunkGdnKkt(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared,
    const fastllm::Data &kBeta, const fastllm::Data &k,
    int headGroup, fastllm::Data &output);

bool FastllmCudaTritonChunkGdnPostConv(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared, int blockT,
    const fastllm::Data &qInput, const fastllm::Data &kInput,
    const fastllm::Data &qkvInput, const fastllm::Data &gInput,
    const fastllm::Data &betaInput,
    int batch, int seqLen, int keyHeads, int valueHeads,
    int kDim, int vDim, float qScale,
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &beta,
    fastllm::Data &kBeta, fastllm::Data &vBeta);

bool FastllmCudaTritonQwen4SparseAttention(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared,
    const fastllm::Data &query, const fastllm::Data &key,
    const fastllm::Data &value, const fastllm::Data &indices,
    int group, float scale, fastllm::Data &output);

bool FastllmCudaTritonChunkGdnRecompute(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared,
    bool precomputeScale, bool internalExp, int blockD,
    const fastllm::Data &attn, const fastllm::Data &vBeta,
    const fastllm::Data &kBeta, const fastllm::Data &gExp,
    const fastllm::Data &g,
    fastllm::Data &vOutput, fastllm::Data &kOutput);

bool FastllmCudaTritonMergeMOEFP8E4M3Indexed(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN, int groupBlockK, int groupSizeM,
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &output,
    fastllm::Data **weights, int weightsBatch, const int32_t *indices, const float *scores,
    int batch, int topk, int hidden, int inter);
bool FastllmCudaTritonMergeMOEFP8E4M3IndexedIsPacked(
    fastllm::Data **weights, int weightsBatch, int hidden, int inter);

bool FastllmCudaTritonFusedMOEFP8E4M3(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN, int groupBlockK, int groupSizeM,
    const fastllm::Data &input, fastllm::Data &gate, fastllm::Data &up, fastllm::Data &down,
    const fastllm::Data &index, const fastllm::Data &score,
    fastllm::Data &w1, fastllm::Data &output,
    int batch, int topk, int hidden, int inter, int experts);

bool FastllmCudaHalfMatMulFloat16Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);

void FastllmResetLogitsOfEOS(int batch, fastllm::Data *logits, const std::vector<int> res_lenght, 
    const std::vector<int> eos_nums, const std::vector<int> eos_ids);
void FastllmResetLogitsOfEOSAll(int batch, fastllm::Data *logits, const std::vector<int> &eos_ids);

void FastllmRecurrentGatedDeltaRule(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &g, fastllm::Data &b, fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out, float qScale = 1.0f);
bool FastllmLinearAttentionStateTransposeKVToVKFloat16(fastllm::Data &last_recurrent_state);
bool FastllmLinearAttentionStateTransposeVKToKVFloat16(fastllm::Data &last_recurrent_state);
bool FastllmRecurrentGatedDeltaRuleNormTransposedFloat16(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &g, fastllm::Data &b, fastllm::Data &normWeight, fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out, float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleNormBaTransposedFloat16(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &a, fastllm::Data &b, fastllm::Data &normWeight, fastllm::Data &aLog, fastllm::Data &dtBias, fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out, float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
// Benchmark/validation entry for the single-token transposed recurrent kernel.
bool FastllmRecurrentGatedDeltaRuleFromConvBaTransposedFloat16WithConfig(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, int tileV, bool exactNorm128);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out,
    fastllm::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
struct FastllmGdnSequenceOutputGate {
    const fastllm::Data &input, &weight;
    int offset;
    bool applied = false;
    // Keep the first prefix as a full state and record subsequent rank-one updates.
    bool recordPrefixUpdates = false;
};
struct FastllmGdnPrefixCommit {
    const fastllm::Data *firstState;
    fastllm::Data *destination;
    std::vector<const fastllm::Data*> updates;
};
bool FastllmCudaCommitGdnPrefixes(const std::vector<FastllmGdnPrefixCommit> &layers);
bool FastllmCudaGdnVerifySequenceWithGate(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out,
    fastllm::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, FastllmGdnSequenceOutputGate *gate,
    int baOffset = 0);
// Restore independent accepted prefixes from cached verify activations. Full
// prefixes are untouched; rollback states remain read-only. Memory is O(B*T*D).
bool FastllmCudaDFlashRestoreLinearPrefixes(
    fastllm::Data &input, fastllm::Data &conv, fastllm::Data &ba,
    fastllm::Data &norm, fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &keys,
    const std::vector<fastllm::Data*> &values,
    const std::vector<fastllm::Data*> &initialKeys,
    const std::vector<fastllm::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &lastRecurrentStates,
    fastllm::Data &coreAttnOut,
    const std::vector<fastllm::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
// Optional distinct, preallocated output states preserve the input states.
// Snapshot and output arithmetic are identical to the in-place sequence.
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &lastRecurrentStates,
    fastllm::Data &coreAttnOut,
    const std::vector<fastllm::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<fastllm::Data*> &outputStates);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutputWithTable(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &lastRecurrentStates,
    fastllm::Data &coreAttnOut,
    const std::vector<fastllm::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<fastllm::Data*> &outputStates, void **liveTable, void **liveOutputs = nullptr);
bool FastllmCudaGdnVerifyBatchWithGate(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &lastRecurrentStates,
    fastllm::Data &coreAttnOut,
    const std::vector<fastllm::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<fastllm::Data*> &outputStates, void **liveTable, void **liveOutputs,
    FastllmGdnSequenceOutputGate *gate);
void FastllmRecurrentGatedDeltaRuleBatch(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &g, fastllm::Data &b, std::vector<fastllm::Data*> &last_recurrent_states, fastllm::Data &core_attn_out, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchDevicePointers(
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v, fastllm::Data &g, fastllm::Data &b,
    fastllm::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    fastllm::Data &core_attn_out, float qScale = 1.0f);
void FastllmRecurrentGatedDeltaRuleBatchFromConvBa(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    std::vector<fastllm::Data*> &last_recurrent_states, fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposed(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    std::vector<fastllm::Data*> &last_recurrent_states, fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaDevicePointers(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    fastllm::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposedSlots(
    fastllm::Data &convOutput, fastllm::Data &ba, fastllm::Data &normWeight,
    fastllm::Data &aLog, fastllm::Data &dtBias,
    void *cudaStatePool, void *cudaSlotIds, int batch,
    fastllm::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void FastllmChunkGatedDeltaRulePrefill(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn, fastllm::Data &k_cumdecay,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out);
bool FastllmChunkGatedDeltaRuleVarlenPrefillNative(
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn,
    fastllm::Data &k_cumdecay, fastllm::Data &last_recurrent_state,
    const std::vector<int> &seqLens, fastllm::Data &core_attn_out,
    const fastllm::Data *decay_mask = nullptr,
    bool apply_decay_mask = false);

void FastllmCudaSetDevice(int gpu_id);
// Release only idle transient CUDA buffers; graph-pinned and busy buffers stay alive.
// Returns the aligned bytes reclaimed from idle, unpinned blocks.
size_t FastllmCudaReleaseIdleCachedBuffers(int device = -1);
int FastllmCudaGetDevice();
int FastllmCudaRuntimeArch();
int GetPointerDeviceId(void *ptr);
bool FastllmCudaValidatePointerRange(const void *ptr, size_t bytes,
                                     int expectedDevice);
int FastllmCudaGetDeviceCount();
// Host NUMA node nearest this GPU, or -1 when PCI locality is unavailable.
int FastllmCudaGetHostNumaNode(int device);
#ifdef  __cplusplus
}
#endif

// Scratch belongs to the caller and must outlive execution (and graph replay).
// Different in-flight calls must use disjoint scratch and output buffers.
size_t FastllmCudaGreedySamplingWorkspaceBytes(int batch, int vocabSize);
bool FastllmCudaGreedySamplingTyped(
    const void *logits, fastllm::DataType type, int *output,
    float *floatOutput, const int *tokenMap, int batch, int vocabSize,
    void *scratch, size_t scratchBytes);
// Returns local token IDs and their FP32 scores for tensor-parallel merging.
// Unlike floatOutput above, scores contains maxima, not floating token IDs.
bool FastllmCudaGreedySamplingTypedWithScores(
    const void *logits, fastllm::DataType type, int *output, float *scores,
    int batch, int vocabSize, void *scratch, size_t scratchBytes);

#ifdef __CUDACC__
/* CUDA kernel declarations (shared by linear/ggml/attention .cu files) */
extern __global__ void FastllmCudaFloat2HalfKernel(float* a, half *b, int len);
extern __global__ void FastllmCudaHalf2FloatKernel(half* a, float *b, int len);
extern __global__ void FastllmAddToKernel(half* a, half *b, half alpha, int len);
extern __global__ void FastllmCudaBF162FloatKernel(uint16_t* a, float *b, int len);
extern __global__ void FastllmCudaBiasKernel(float *a, float *bias, int k);
extern __global__ void FastllmCudaBiasKernel(half *a, half *bias, int k);
extern __global__ void FastllmCudaFloat2Bf16Kernel(float* a, __nv_bfloat16* b, int len);
extern __global__ void FastllmCudaBF162HalfKernel(uint16_t* a, half *b, int len);
extern __global__ void FastllmCudaHalf2BF16Kernel(half* a, __nv_bfloat16 *b, int len);
extern __global__ void FastllmCudaBiasKernel(__nv_bfloat16* a, __nv_bfloat16* bias, int k);

#ifndef FASTLLM_CUDA_NO_MALLOC_CHECK_MACRO
#define cudaMalloc(ptr, size) FastllmCudaCheckedMalloc((void **)(ptr), (size), __FILE__, __LINE__)
#define cudaFree(ptr) FastllmCudaCheckedFree((void *)(ptr))
#endif
#endif

// Exact small-batch FP32 activation / FP16 weight shared expert fusion.
bool FastllmCudaQwen4SharedExpert(
    const fastllm::Data &input, fastllm::Data &gateUpWeight,
    fastllm::Data &downWeight, fastllm::Data &gateWeight,
    fastllm::Data &gateUp, fastllm::Data &hidden,
    fastllm::Data &gate, fastllm::Data &output);


// Snapshot completed GPU cache counters. values: hits, misses, payload bytes,
// slots, host records. Synchronizes the device; call outside timed inference.
extern "C" bool fastllm_moe_cuda_cache_stats(int device, uint64_t *values, bool reset);

bool FastllmCudaTryNvfp4MarlinAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data &gateUp, fastllm::Data &middle,
        fastllm::Data **weights, int count,
        int parallelJoinLayer, bool fp16Output);

// One compact expert, arbitrary routed rows; FP32 per-route output retains
// GLM's BF16 boundaries and score placement. Enqueues on the calling stream.
bool FastllmCudaGlm5DiskExpert(const fastllm::Data &input, const fastllm::Data &scores,
    const fastllm::Data &gate, const fastllm::Data &down, fastllm::Data &activation,
    fastllm::Data &output, float limit);

// Stream native NVFP4 records and reduce token-ordered BF16 expert outputs.
void FastllmCudaPackDiskMxfp4(const void *source, void *destination,
    int rows, int columns, bool cross, void *stream);
void FastllmCudaReduceDiskMxfp4(const void *values, float *sum,
    const int *indices, int rows, int columns);

// Only these two cache-owned projections may adopt the reversible layout.
// The enclosing disk cache lock protects their storage throughout this scope.
struct FastllmCudaDiskMxfp4Scope {
    const fastllm::Data *gate, *down;
    FastllmCudaDiskMxfp4Scope *previous;
    FastllmCudaDiskMxfp4Scope(const fastllm::Data *gate, const fastllm::Data *down);
    ~FastllmCudaDiskMxfp4Scope();
    FastllmCudaDiskMxfp4Scope(const FastllmCudaDiskMxfp4Scope &) = delete;
    FastllmCudaDiskMxfp4Scope &operator=(const FastllmCudaDiskMxfp4Scope &) = delete;
};


namespace fastllm {
bool TryCudaTritonSmallProjection(const Data &input, Data &weight, Data &output, int groups = 1);
bool TryCudaTritonSmallProjectionCandidate(const Data &input, Data &weight, Data &output, int groups, bool tuningCandidate, int blockRows = 0);
}
extern "C" bool FastllmCudaTritonSmallProjection(const char *cubin, const char *name, int shared,
    const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output,
    int rows, int groups, int columns, int blockN, int blockRows = 0);

// Sorted original MXFP4 expert slots, at most eight routes per slot.
namespace fastllm {
// The independent planar batch kernel is bounded by CUDA grid.y.
constexpr int kCudaTritonMxfp4GroupedMaxRoutes = 65535;
bool CudaTritonMxfp4GroupedEnabled();
bool TryCudaTritonMxfp4Grouped(const Data &input, Data &activation,
    const unsigned char *records, const int *slots, const int *routes,
    const float *scores, float *output, void *scratch, int count,
    int hidden, int inter, int topk, size_t stride, size_t down, float limit, bool planar = false);
bool TryCudaTritonMxfp4GroupedCandidate(const Data &input, Data &activation,
    const unsigned char *records, const int *slots, const int *routes,
    const float *scores, float *output, void *scratch, int count,
    int hidden, int inter, int topk, size_t stride, size_t down, float limit, bool planar, bool tuningCandidate);
bool TryCudaTritonMxfp4GroupedBatchCandidate(const Data &input, Data &activation,
    const unsigned char *records, const int *slots, const int *routes,
    const float *scores, float *output, void *scratch, int count,
    int hidden, int inter, int topk, size_t stride, size_t down, float limit, bool planar, bool tuningCandidate);
}
extern "C" bool FastllmCudaTritonMxfp4Grouped(
    const char *const *cubins, const char *const *names, const int *shared,
    const fastllm::Data &input, fastllm::Data &activation,
    const unsigned char *records, const int *slots, const int *routes,
    const float *scores, float *output, void *scratch, int count, bool planar = false);

// Return the owning cache only when a complete layer can use a native child
// at the requested row count. Equal non-null owners can share one launch.
void *FastllmCudaNativeMoeGraphOwner(fastllm::Data **weights, int count, int rows);
// Prepare optional expert plans before opening the parent graph memory pool.
// Unsupported formats and unavailable records keep their ordinary fallback.
void FastllmCudaPrepareNativeMoeKernelPlan(fastllm::Data **weights, int count, int rows, int topk);
bool FastllmCudaGraphAppendChild(const void *child);
// Release only after all parent graphs and executables referencing this child.
void FastllmCudaReleaseNativeMoeFullGraph(void *handle);

// Native single-GPU NUMA MoE child graph. The model keeps the source buffers
// and weight objects alive; the cache owns the returned handle and graph.
void *FastllmCudaCreateNativeMoeFullGraph(const fastllm::Data &input, const fastllm::Data &index,
    const fastllm::Data &score, fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    int layer, const void *sharedGraph, void **graph);
// Handles must follow the composed graph's sequential layer order. The
// exec must contain exactly these children; timed must match that exec.
// Queue ownership and CUDA launch are atomic with respect to the CPU
// dispatcher: a rejected launch leaves no pending CPU requests.
bool FastllmCudaLaunchNativeMoeFullGraph(void *exec, void *const *handles, int count, bool timed = true);
bool FastllmCudaCreateNativeMoeReplayGraph(void *graph, void *const *handles, int count, void **exec);

// Host bitset, applied before temperature/top-k/top-p on the calling stream.
void FastllmCudaApplyTokenMask(float *logits, const uint32_t *mask, int vocab);
// One host bitset per row; nullptr leaves that row unchanged. Unsupported
// batch geometry returns false before writing logits.
bool FastllmCudaApplyTokenMasks(float *logits, const uint32_t *const *masks, int rows, int vocab);


// Fused HC read. Unsupported geometry/layout returns false before any write.
bool FastllmCudaQwen4HyperRead(const fastllm::Data &input,
    const fastllm::Data *block, const fastllm::Data *previousInjection,
    const fastllm::Data &norm, const fastllm::Data &down, const fastllm::Data &up,
    const fastllm::Data *inject, fastllm::Data *residual, fastllm::Data &mixed,
    fastllm::Data *injection, int groups, float eps, int rowTile = 4, int columns = 16, bool planar = false);

// The callback is the existing model arithmetic, also used as the tuner oracle.
bool FastllmCudaQwen4SelectHyperRead(const fastllm::Data &input,
    const fastllm::Data *block, const fastllm::Data *previousInjection,
    const fastllm::Data &norm, const fastllm::Data &down, const fastllm::Data &up,
    const fastllm::Data *inject, fastllm::Data *residual, fastllm::Data &mixed,
    fastllm::Data *injection, int groups, float eps, bool referenceMode,
    const std::function<void()> &reference);

#endif // FASTLLM_CUDA_CUH

// Device alias for mapped pinned storage, or nullptr when unavailable.
void *FastllmCudaHostDevicePointer(void *pointer);
