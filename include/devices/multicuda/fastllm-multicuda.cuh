//
// Created by huangyuyang on 8/2/24.
//

#pragma once

#include "fastllm.h"
#include "parallel/prefill_combine.h"

#include <cstdint>
#include <functional>

std::vector <long long> FastllmCudaGetFreeSizes();
std::vector <long long> FastllmCudaGetTotalSizes();

bool FastllmTryTP2HostAllReduce(void *data, void *dest, int count, int dataType, int deviceId);
bool FastllmInitTPDraftHead(const std::vector<int> &devices,
                            size_t maxRows = 0, int hiddenSize = 0, int topK = 0);
bool FastllmTPDraftHeadSend(const void *hiddenFp16, size_t bytes);
bool FastllmTPDraftHeadRecv(void *packedDstAllPeers, size_t bytesPerPeer);
bool FastllmTPDraftHeadPeerWaitLoad(int peerIdx, void *hiddenDst, size_t bytes);
bool FastllmTPDraftHeadPeerPublish(int peerIdx, const void *packedSrc, size_t bytes);
bool FastllmInitTP2DraftHead(int dev0, int dev1, size_t maxRows, int hiddenSize, int topK);
bool FastllmInitTP2DraftHead(int dev0, int dev1);
bool FastllmTP2DraftHeadSend(const void *hiddenFp16, size_t bytes);
bool FastllmTP2DraftHeadRecv(void *packedDst, size_t bytes);
bool FastllmTP2DraftHeadPeerWaitLoad(void *hiddenDst, size_t bytes);
bool FastllmTP2DraftHeadPeerPublish(const void *packedSrc, size_t bytes);

struct FastllmNaiveRopeCacheRow;
struct FastllmMoePreparedInput;

#ifdef  __cplusplus
extern "C" {
#endif

// deviceId -> [[l0, r0), [l1, r1), ...]
using DivisionScheme = std::map <int, std::vector <std::pair <int, int> > >;

bool FastllmInitNccl(const std::vector<int>& devices);
// Independent NCCL group used by PP stages. The legacy functions above keep
// their process-global communicator for existing models; Qwen4 PP binds every
// stage to one of these opaque contexts so creating Stage 1 cannot replace
// Stage 0's communicator.
struct FastllmNcclGroup;
FastllmNcclGroup *FastllmCreateNcclGroup(const std::vector<int> &devices);
void FastllmDestroyNcclGroup(FastllmNcclGroup *group);
bool FastllmNcclGroupAllReduce(FastllmNcclGroup *group, void *data, void *dest,
                               int count, int dataType, int deviceId);
bool FastllmNcclGroupBroadcast(FastllmNcclGroup *group, void *data, void *recv,
                               int count, int dataType, int root, int deviceId);
bool FastllmNcclGroupAllGather(FastllmNcclGroup *group, const void *data, void *dest,
                               int count, int dataType, int deviceId);
// Monotonically identifies the currently initialized global NCCL communicator
// group. Custom collective state must match this generation before it can run.
uint64_t FastllmGetNcclGeneration();
// Enables and validates direct CUDA peer access for every device pair.  This
// capability is independent of the optional custom all-reduce implementation
// and can also be used by graph-safe peer signaling with NCCL collectives.
bool FastllmCudaPeerAccessInit(const std::vector<int>& devices);
// Graph-safe small-tensor all-reduce backed by direct peer reads and a GPU-side
// barrier. With FASTLLM_CUDA_CUSTOM_ALLREDUCE unset, empty or "prefer", use
// every supported path that passes its startup correctness test. FP16/BF16/FP32
// and small/large messages are validated independently for 2/4/6/8-GPU groups.
// "auto" additionally benchmarks against NCCL on the active eager/CUDA Graph
// path and selects custom only with >=3% speedup. 1 force-enables supported
// paths without the startup tests; 0 disables custom. Unsupported, disabled,
// or capture-registration-missing calls return false so NCCL remains the fallback.
bool FastllmCudaCustomAllReduceEnabled();
bool FastllmCudaCustomAllReduceMatches(const std::vector<int>& devices);
bool FastllmCudaCustomAllReduceCanRun(int count, int dataType, int deviceId);
bool FastllmCudaCustomAllReduceInit(const std::vector<int>& devices);
// Disable the published policy, drain the old device group and release all
// group-owned signal, scratch and pointer-registration allocations.
void FastllmCudaCustomAllReduceReset();
// Capture-only TP2 broadcast from rank zero using the tagged peer transport.
bool FastllmCudaCustomBroadcastFp32(const void *send, void *recv, int count, int device);
bool FastllmCudaCustomReduceOwnerBF16(void *data, int count, int owner, int device);
bool FastllmCudaCustomAllReduce(void* data, void* dest, int count,
                                int dataType, int deviceId);
// In-place unsigned maximum of one 8-byte value. Call on every active rank.
// Alignment/capture-registration misses are rejected collectively before launch.
bool FastllmCudaCustomMarkovWinner(void *value, int device, int *tokens, const void *embed, float *context);
bool FastllmCudaCustomMarkovWinners(void *values, int device, int *tokens, const void *embed,
                                     float *context, int batch, int steps);
bool FastllmCudaCustomScalarMaxUint64(void *value, int deviceId);
// Optional bounded host spin for dedicated decode submission cores. The
// pointer registration and collective fallback checks remain unchanged.
bool FastllmCudaCustomAllReduceWithSpin(void* data, void* dest, int count,
                                      int dataType, int deviceId, int hostSpinMicroseconds);
// Combine local BF16 expert slots and the rank-ordered TP sum, reusing consumed slot storage.
struct FastllmMxfp8Activation;
bool FastllmCudaCustomAllReduceExpertRowsNorm(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId, void *residual, const float *weight, void *normed, float eps,
        const FastllmMxfp8Activation &next, void *feature, int featureStride);
bool FastllmCudaCustomAllReduceExpertRows(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId);
// Reduce a block with the rank-ordered FP32 arithmetic selected for one row.
// Uses the single-row enable policy; large blocks are split on complete rows.
// All chunks are registered collectively before any output is modified.
// False means the caller must reduce rows separately with its ordinary path.
bool FastllmCudaCustomAllReduceRows(void* data, void* dest, int count,
                                    int rowElements, int dataType, int deviceId);
// Hopper BF16 decode: allreduce(data), BF16 residual addition and Kimi-style
// RMSNorm (BF16 normalization followed by FP32 affine and BF16 output).
// SM103 TP8 attention output for 1–8 flattened rows, enabled by default. Borrows BF16
// row-major weights. The initialized group must support cooperative launch
// and peer access; unsupported inputs return false collectively before writes.
// Eight rows reuse ordinary GEMM and its mutable auxiliary caches; capture
// requires eager preparation of that path and all destination buffers.
bool FastllmCudaSwaOutputAddRMSNorm(const fastllm::Data &input,
    fastllm::Data &weight, fastllm::Data &projected,
    fastllm::Data &hidden, const fastllm::Data &normWeight,
    fastllm::Data &normed, float eps, int deviceId,
    const fastllm::Data *routerWeight = nullptr, fastllm::Data *router = nullptr,
    bool orderedProjection = false);
// Explicitly allowing MMA permits FP32 projection reassociation for 2–8 rows
// and fuses projection with TP. orderedProjection takes precedence. Unsupported
// MMA resources retain the original path; all ranks must follow the same call order.
bool FastllmCudaSwaOutputAddRMSNormWithProjection(const fastllm::Data &input,
    fastllm::Data &weight, fastllm::Data &projected,
    fastllm::Data &hidden, const fastllm::Data &normWeight,
    fastllm::Data &normed, float eps, int deviceId,
    const fastllm::Data *routerWeight, fastllm::Data *router,
    bool orderedProjection, bool allowMmaProjection);
// Optional prepared FP8 activation output; unsupported inputs reject before writes.
bool FastllmCudaSwaOutputAddRMSNormPrepared(const fastllm::Data &input,
    fastllm::Data &weight, fastllm::Data &projected,
    fastllm::Data &hidden, const fastllm::Data &normWeight,
    fastllm::Data &normed, float eps, int deviceId,
    const fastllm::Data *routerWeight, fastllm::Data *router,
    bool orderedProjection, bool allowMmaProjection,
    const FastllmMoePreparedInput *prepared);

// SM103 TP8, one decode row. The group-wide capability is decided at startup.
// The complete call rejects unsupported input collectively before any writes.
struct FastllmSwaLayerConfig {
    int heads, kvHeads, headDim, valueDim, rotaryDim, window;
    float eps, theta, valueScale;
};
bool FastllmCudaSwaLayerSupported(int deviceId);
bool FastllmCudaSwaLayer(const fastllm::Data &branch, fastllm::Data &hidden,
    const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
    const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
    const fastllm::Data &postNorm, const fastllm::Data &routerWeight,
    const fastllm::Data &sink, const fastllm::Data &position,
    const fastllm::Data &live, const fastllm::Data &key, const fastllm::Data &value,
    const void *const *cache, fastllm::Data &q, fastllm::Data &attn,
    fastllm::Data &projected, fastllm::Data &normed, fastllm::Data &router,
    FastllmSwaLayerConfig config, int deviceId);
// SM103 TP8 verification, 1–64 flattened query rows with private candidate
// offsets 0..7. Uses existing row-major weights and output-state storage.
// All ranks reject together before writes when any input is unsupported.
// feature, when provided, receives BF16(hidden + branch) before attention;
// callers prepare it during startup. routerWeight/router are optional as a pair.
bool FastllmCudaSwaPreparedRouterSupported(int deviceId, bool routed = false, int rows = 8);
bool FastllmCudaSwaVerifyLayerSupported(int deviceId, int rows);
bool FastllmCudaSwaVerifyLayer(const fastllm::Data &branch, fastllm::Data &hidden,
    const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
    const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
    const fastllm::Data &postNorm, const fastllm::Data &sink,
    const fastllm::Data &position, const fastllm::Data &live,
    const std::vector<FastllmNaiveRopeCacheRow> &caches,
    fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
    fastllm::Data &normed, fastllm::Data *feature,
    const fastllm::Data *routerWeight, fastllm::Data *router,
    FastllmSwaLayerConfig config, int deviceId);
// Optional prepared FP8 activation output; unsupported inputs reject before writes.
bool FastllmCudaSwaVerifyLayerPrepared(const fastllm::Data &branch, fastllm::Data &hidden,
    const fastllm::Data &inputNorm, const fastllm::Data &qkvWeight,
    const fastllm::Data &qkvBias, const fastllm::Data &oWeight,
    const fastllm::Data &postNorm, const fastllm::Data &sink,
    const fastllm::Data &position, const fastllm::Data &live,
    const std::vector<FastllmNaiveRopeCacheRow> &caches,
    fastllm::Data &q, fastllm::Data &attn, fastllm::Data &projected,
    fastllm::Data &normed, fastllm::Data *feature,
    const fastllm::Data *routerWeight, fastllm::Data *router,
    FastllmSwaLayerConfig config, int deviceId,
    const FastllmMoePreparedInput *prepared);
// Paged eight-row expert TP reduce publishes a programmatic launch signal.
decltype(FastllmCudaSwaVerifyLayerPrepared) FastllmCudaSwaVerifyLayerAfterExpertReduce;
// Reads data without materializing its full reduction, updates residual, and
// writes output. The three tensors must not overlap. Unsupported inputs or a
// disabled custom collective return false before launching any work.
bool FastllmCudaDraftReduceAddNorm7(void *data, void *residual, const float *weight,
    void *output, float eps, int deviceId);
bool FastllmCudaCustomAllReduceAddRMSNorm(void *data, void *residual,
    const float *weight, void *output, int count, int channels,
    float eps, int dataType, int deviceId);
// Each rank owns its equal contiguous slice of the full tensor. Gather the
// other slices in-place, reusing the existing peer-access signals and policy.
bool FastllmCudaCustomAllGatherRows(void* data, int count,
                                  int rowElements, int dataType, int deviceId);
// Rank-ordered FP32 all-reduce plus in-place BF16 equal-row all-gather.
// dest may equal routed; shared must be disjoint from both FP32 tensors.
// Returns false before launching work on unsupported shapes/topologies.
bool FastllmCudaCustomAllReduceAndGather(void *routed, void *dest,
    void *shared, int count, int deviceId);
// Hopper BF16, width 4096: rank r owns rows [floor(N*r/R), floor(N*(r+1)/R)).
// Consume those possibly unequal shards directly, add to residual,
// and apply Kimi-style RMSNorm without materializing the gathered tensor.
// data stays unchanged; data/residual/output must be disjoint. False leaves
// tensors untouched so the ordinary gather and norm remain the fallback.
bool FastllmCudaCustomAllGatherAddRMSNorm(void *data, void *residual,
    const float *weight, void *output, int count, int channels,
    float eps, int dataType, int deviceId);
// Reduces two independent rank-local tensors, rounds each reduction to the
// destination type, then adds the rounded values into dest.  Keeping the two
// reduction accumulators separate preserves the result of
// Add(allreduce(first), allreduce(second)); this is not equivalent to reducing
// rank-local pre-added partials for FLOAT16/BFLOAT16.
bool FastllmCudaCustomAllReducePairAdd(void* first, void* second, void* dest,
                                      int count, int dataType, int deviceId);
// TP=2 graph-safe fused residual path: dest = allreduce(data) + dest.
// Returns false without modifying dest when the topology/type is unsupported.
bool FastllmCudaCustomAllReduceAdd(void* data, void* dest, int count,
                                   int dataType, int deviceId);
// CUDA Graph 中的跨卡点对点搬运使用独立的双 rank 通信域，避免与模型的
// TP/EP 集合通信共享 NCCL 操作序列。通信域必须在开始 stream capture 前创建。
bool FastllmInitNcclGraphPeer(int srcDevice, int dstDevice);
bool FastllmNcclGraphPeerCopy(int dstDevice, void *dst,
                              int srcDevice, const void *src, size_t bytes);
void FastllmNcclBroadcast(void* data, int count, int dataType, int root, int deviceId);
bool FastllmCudaCustomP2PBroadcast4(void *data, int count, int dataType, int rootDevice, int deviceId);
void FastllmNcclBroadcastFrom(void* send, void* recv, int count, int dataType, int root, int deviceId);
// Stop waiting ranks after a thread-TP forward fails. The group is unusable afterwards.
void FastllmNcclAbort(const char *reason);
void FastllmNcclAllReduce(void* data, void* dest, int count, int dataType, int deviceId);
bool FastllmNcclAllReduceMaxUint64(void *data, int count, int deviceId);
// Runs NCCL directly, bypassing the graph-safe custom all-reduce. Large TP
// prefill tensors can be bandwidth-bound on the direct-peer implementation
// even though it is faster for decode tensors.
// Multi-rank eager calls rendezvous before and after NCCL host submission;
// callers do not need another pair of host barriers. Capture bypasses both.
void FastllmNcclAllReduceNoCustom(void* data, void* dest, int count, int dataType, int deviceId);
void FastllmNcclAllReduceInPlaceOnStream(void *data, int count, int dataType, int deviceId, void *stream);
// Bounded host spin for callers with spare submission cores (nonpositive uses the default wait).
void FastllmNcclAllReduceNoCustomWithSpin(void* data, void* dest, int count, int dataType,
                                       int deviceId, int hostSpinMicroseconds);
// Communicator order can differ from model order when an existing group is reused.
int FastllmNcclDeviceRank(int deviceId);
// Requires an initialized TP communicator and matching submissions on every rank.
bool FastllmNcclAllGather(const void* data, void* dest, int count, int dataType, int deviceId);
// Variable counts in communicator-rank order, identical on every rank. Each
// source already occupies its final slice in data; zero-row ranks participate.
bool FastllmNcclAllGatherVInplace(void *data, const std::vector<int> &counts, int dataType, int deviceId);
// count is the number of output elements per rank. As with AllGather, the
// caller coordinates matching submissions on the initialized communicator.
bool FastllmNcclReduceScatter(const void* data, void* dest, int count, int dataType, int deviceId);
// Returns whether the TP=2 peer-access fast path can be used for this tensor.
// Callers use this preflight to preserve their existing NCCL fallback without
// first changing the reduction's compute or accumulation order.
bool FastllmCanUseTP2P2PAllReduceAdd(int count, int dataType, int deviceId);
// Computes dest = allreduce(data) + dest over CUDA peer access. This keeps TP
// ranks on an identical pre-reduction path and folds the replicated residual
// addition into the communication kernel. Returns false without modifying the
// tensors when the topology, data type or runtime state is not suitable.
bool FastllmTryTP2P2PAllReduceAdd(void* data, void* dest, int count, int dataType, int deviceId);
// Eager TP=2 small-tensor sum, including in-place reduction. Both ranks must
// submit matching tensors. Unsupported configurations leave the tensors alone.
void FastllmWarmTP2P2PAllReduce();
bool FastllmTryTP2P2PAllReduce(void* data, void* dest, int count, int dataType, int deviceId);
// Exposes the SM70 TP2/TP4 1-hop tagged peer transport initialized by CustomArTaggedPeer
// so fused Volta HC+AllReduce kernels can share the exact same peer buffers and epochs.
struct FastllmVoltaTaggedPeerTransport {
    char *peerData[4];
    uint64_t *epochs;
    size_t slotBytes;
    size_t frameBytes;
    int rank;
    int worldSize;
    int devices[4];
};
bool FastllmGetVoltaTaggedPeerTransport(int deviceId, FastllmVoltaTaggedPeerTransport &out);
// Multi-SM TP=2 direct P2P NVLink/PCIe collectives for prefill (no staging buffer).
// Return false without mutating buffers if P2P or shape is ineligible.
bool FastllmTryTP2DirectP2PExchangeSlices(void *fullBuf, size_t rank0OffsetBytes, size_t rank0Bytes,
                                          size_t rank1OffsetBytes, size_t rank1Bytes, int deviceId);
bool FastllmTryTP2DirectP2PReduceScatter(const void *src, void *dst, int totalCount,
                                         int dataType, int deviceId);
bool FastllmTryTP2DirectP2PCombineReduceScatter(void *src, void *dst, int totalCount,
                                         int dataType, int deviceId, const fastllm::TpPrefillCombine &combine);
bool FastllmTryTP2DirectP2PAllGather(const void *localSrc, void *fullDst, int localCount,
                                     int dataType, int deviceId);
bool FastllmTryTP2DirectP2PAllReduce(void *data, int count, int dataType, int deviceId);
bool FastllmTryTP4DirectP2PReduceScatter(const void *src, void *dst, int totalCount,
                                         int dataType, int deviceId);
bool FastllmTryTP4DirectP2PAllGather(const void *localSrc, void *fullDst, int localCount,
                                     int dataType, int deviceId);
void FastllmNcclReduce(void* data, void* dest, int count, int dataType, int root, int deviceId);
void FastllmCudaPackMoeEpPacket(void *packet, const void *hidden, size_t hiddenBytes,
                               const int32_t *indices, const float *scores, int topk);
void FastllmCudaSyncDevice(int deviceId);

std::vector <int> FastllmMultiCudaGetSplitPoints(std::vector <int> &multiCudaCurrentDevices, std::map <int, int> &multiCudaCurrentRatios, int total, int unit);
void FastllmGetMulticudaDeviceAndRatio(std::vector <int> &devices, std::map <int, int> &ratios, bool noSpecial);
void BalanceMultiCudaDivisionSchemeByLayer(const std::string &weightName,
    const std::vector <int> &multiCudaCurrentDevices, DivisionScheme &divisionScheme,
    bool explicitDeviceRatios = false);
void BalanceMultiCudaPairedHalfDivisionSchemeSizesByLayer(const std::string &weightName,
    const std::vector <int> &multiCudaCurrentDevices, DivisionScheme &divisionScheme,
    int mid, bool explicitDeviceRatios = false);
bool SplitMultiCudaWeight(fastllm::Data &weight, fastllm::Data &bias, 
    std::vector <int> &multiCudaCurrentDevices, DivisionScheme &divisionScheme, int splitAxis,
    bool explicitDeviceRatios = false, bool directLocalMemory = false);
bool SplitMultiCudaWeight1D(fastllm::Data &bias, std::vector <int> &multiCudaCurrentDevices, DivisionScheme divisionScheme); // 1维的多卡切分
bool PlaceMultiCudaWeightOnDevice(fastllm::Data &weight, std::vector <int> &multiCudaCurrentDevices, int targetDevice);
void CopyToMultiDevices(fastllm::Data &data, std::vector <int> devices, bool copyData);
void PrepareMultiCudaReplicatedData(fastllm::Data &data, std::vector <int> devices, bool copyData);
void PrepareMultiCudaShardedData(fastllm::Data &data, std::vector <int> devices,
    const std::vector <int> &globalDims, int axis, DivisionScheme divisionScheme);
DivisionScheme BuildMultiCudaRowSplitScheme(fastllm::Data &weight, std::vector <int> &devices, std::map <int, int> &ratios);
DivisionScheme BuildMultiCudaColumnSplitScheme(fastllm::Data &weight, std::vector <int> &devices, std::map <int, int> &ratios);

void FastllmMultiCudaSetDevice(std::vector <int> ids);
void FastllmMultiCudaSetDeviceRatio(std::map <int, int> &deviceRatio);

bool FastllmMultiCudaHalfMatMul(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);
bool FastllmMultiCudaMatMul(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k);

#ifdef  __cplusplus
}
#endif

struct FastllmCudaV41AttentionRequest;

namespace fastllm {
#ifndef USE_ROCM
    // Mark temporary operands on the worker that submits the collective.
    class TransientAllReduceInputs {
    public:
        explicit TransientAllReduceInputs(bool enabled);
        ~TransientAllReduceInputs();
        TransientAllReduceInputs(const TransientAllReduceInputs &) = delete;
        TransientAllReduceInputs &operator=(const TransientAllReduceInputs &) = delete;
    private:
        bool previous;
    };
#endif

    // Upload a compact CPU activation once, then broadcast it to TP ranks.
    // Unsupported layouts/devices return false before changing the input.
    bool MultiCudaBroadcastCpuActivation(Data &input, const std::vector<int> &devices);
    // Retire EP caches keyed by a routed-expert Data object before the object's
    // address can be reused by a subsequently loaded model.
    void MultiCudaReleaseMoeWeightCaches(const Data *layerKey);

    // Stable buffers and stream dependencies permit graph capture of a
    // vocabulary-sharded projection with FP32 output and FP32/BF16 input,
    // including uneven shard widths.
    struct MultiCudaDsparkMarkovRequest {
        Data &embed, &head, &tokens, &outEmbeds;
        std::shared_ptr<void> &workspace;
        bool completed = false;
        Data *proposalProbs = nullptr;
        float temperature = 1.0f;
    };
    bool MultiCudaLinearOutputGatherPersistent(Data &input, Data &weight, Data &output,
                                               std::shared_ptr<void> &workspace,
                                               MultiCudaDsparkMarkovRequest *markov = nullptr, bool draftFp8 = false);
    bool MultiCudaLinearRow(Data &input, Data &weight, Data &bias, Data &output);
    bool MultiCudaLinearColumn(Data &input, Data &weight, Data &bias, Data &output);
    struct MultiCudaAsyncMLPHandle;
    // Submit gateup -> SwiGLU -> down as one asynchronous task per rank and
    // retain the all-reduced result on every rank.  The caller may run CPU
    // work between begin and finish; finish joins the worker streams back to
    // the caller streams before the result is consumed.
    std::shared_ptr<MultiCudaAsyncMLPHandle>
    MultiCudaBeginMLPKeepReplicated(
        Data &input, Data &gateupWeight, Data &downWeight,
        Data &gateupOutput, Data &swigluOutput, Data &output);
    bool MultiCudaFinishMLPKeepReplicated(
        std::shared_ptr<MultiCudaAsyncMLPHandle> &handle);
    // Computes the rank-local column-linear partials without reducing them.
    // The returned tensor temporarily uses replicated storage so a following
    // fused collective can consume one partial from every device.
    bool MultiCudaLinearColumnLocal(Data &input, Data &weight, Data &bias,
                                    Data &output);
    // Sum rank-local tensors in their current dtype and retain every replica.
    bool MultiCudaReduceReplicated(Data &data);
    // Optional BF16 transport with FP32 accumulation and a single final
    // rounding. False leaves inputs untouched for the ordinary FP32 fallback.
    bool MultiCudaTryReduceReplicatedFp32Accumulated(Data &data);
    // Batch independent attention requests on each TP rank.
    // workerOrdered requires producer/consumer work on the same dedicated rank
    // streams, with buffers kept alive until the enclosing forward drains them.
    bool MultiCudaDeepSeekV41SparseAttentionBatch(
        const std::vector<FastllmCudaV41AttentionRequest> &requests,
        Data &attnSink, int windowSize, float scale, const std::vector<int> &devices,
        const std::function<void(int, int)> &before = {},
        const std::function<void(int, int)> &after = {}, bool workerOrdered = false);
    struct MultiCudaReplicatedCopyRange {
        Data *dst;
        const Data *src;
        size_t dstOffset, srcOffset, bytes;
    };
    // Batch independent byte ranges of compact replicas without allocations.
    // Validate the whole batch before writing; overlapping destinations or
    // source/destination ranges return false, so the caller can fall back.
    bool MultiCudaCopyReplicatedRanges(const std::vector<MultiCudaReplicatedCopyRange> &ranges,
                                       const std::vector<int> &devices);
    // Validate and prepare an owned replicated destination, without copying its
    // payload. The returned range can join a batch of independent state writes.
    // Keep both tensors alive until the batch completes; unsupported inputs
    // return false before changing the destination.
    bool MultiCudaPrepareReplicatedRowCopy(Data &dst, const Data &src, int start, int rows,
                                           const std::vector<int> &devices,
                                           MultiCudaReplicatedCopyRange &range);
    // Copy contiguous rows of a dense [1, tokens, width] replicated tensor
    // independently on each rank. Retains owned destination allocations and
    // replica layout; unsupported layouts/aliases return false without writes.
    bool MultiCudaCopyReplicatedRows(Data &dst, const Data &src, int start, int rows,
                                      const std::vector<int> &devices);
    // Copy compact TP activation shards while retaining destination addresses.
    bool MultiCudaCopyShardedActivation(Data &dst, const Data &src, const std::vector<int> &devices,
                                       bool copyData = true);

    // Replay one graph per device outside capture on persistent workers.
    // Every device, including the root, uses explicit producer/consumer
    // event handoffs. Preserves the current device, with a serial fallback
    // when workers are unavailable. False is an error, never a retry signal.
    bool MultiCudaLaunchGraphs(const std::vector<int> &devices,
                               const std::vector<void *> &execs);

    // 将常驻 MultiCUDA worker 的 per-thread stream 接入/并回调用线程正在捕获的
    // 每卡 CUDA Graph。events 必须与 devices 一一对应并归属相同设备。
    bool MultiCudaGraphWorkersWaitEvents(const std::vector<int> &devices,
                                         const std::vector<void*> &events);
    bool MultiCudaGraphWorkersRecordEvents(const std::vector<int> &devices,
                                           const std::vector<void*> &events);

    // 单 token、固定 workspace 的模型路径可让连续 MultiCUDA 算子复用每卡
    // 常驻 worker stream，省去每个算子边界的 device synchronize。调用方必须
    // 保证参与计算的 tensor 生命周期覆盖整个异步区间，并在回到调用线程的
    // CUDA stream 前显式等待对应 worker event。
    bool MultiCudaSetPersistentAsyncDispatch(bool enabled);
    // Only for an active capture whose operations and persistent tensors are
    // all on dedicated worker streams. The caller must join the streams at
    // entry/exit. Returns the previous thread-local setting for scoped restore.
    bool MultiCudaSetWorkerOrderedCapture(bool enabled);
    bool MultiCudaRunDeviceCallbacks(
        const std::vector<int> &devices,
        const std::function<void(int, int)> &callback);
    // Enqueue persistent-buffer work on each dedicated worker and wait only
    // until the callbacks have submitted their CUDA work.  Unlike the generic
    // callback path, this does not insert worker-completion waits into the
    // caller streams.  The callback must provide its own GPU-side producer /
    // consumer ordering and keep every referenced allocation alive.
    bool MultiCudaRunDeviceCallbacksEnqueueOnly(
        const std::vector<int> &devices,
        const std::function<void(int, int)> &callback);
    // Join the completion events of already-submitted callbacks on one caller
    // stream and wait once. Only covers work on the dedicated worker streams.
    // Returns false when a worker/event is unavailable, allowing a full drain.
    bool MultiCudaSynchronizeDeviceCallbacks(const std::vector<int> &devices);
    bool MultiCudaCurrentThreadWaitForWorker(int device);

    // Broadcast a root CUDA tensor into its fixed per-device replicas, then
    // execute Repeat independently on every device.  This keeps the output
    // replicas current without rebuilding their storage, so the whole handoff
    // can be captured by a multi-device CUDA Graph.
    // Unsupported NCCL dtypes return false without changing either tensor.
    bool MultiCudaRepeatToReplicated(Data &input, int axis, int repeatTimes,
                                     Data &output);
    bool MultiCudaDeepSeekV41SharedSwiglu(Data &input, float limit, Data &output);
    bool MultiCudaDeepSeekV41SharedSwigluQuantized(Data &input, float limit, Data &output);
    // Copy a dense activation replica directly to owned CPU storage. Returns
    // false without changing either tensor when the layout requires CopyFrom.
    bool MultiCudaCopyReplicaToCpu(Data &dst, const Data &src,
                                    const std::vector<int> &devices);
    // Run the original AddTo and HcPost kernels in one rank-local dispatch.
    // Retains the intermediate dtype rounding; false means no add was executed.
    // A compact CPU input is copied on each worker's stream;
    // the synchronous copy stages its source before the callback returns.
    bool MultiCudaDeepSeekV41AddHcPost(Data &input, Data &shared, Data &residual,
                                      Data &post, Data &comb, Data &output);
}
