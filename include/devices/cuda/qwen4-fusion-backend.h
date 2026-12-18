#pragma once
#include "fastllm.h"
#include "parallel/prefill_combine.h"
struct FastllmCudaQwen4QSARequest;
namespace fastllm { struct ReadGGUFTask; }

namespace fastllm::qwen4 {
// Preserve the unsliced HC reduction tree on sequence-parallel prefill.
class HyperShardScope {
    inline static thread_local int rows = 0;
    int previous;
public:
    explicit HyperShardScope(int fullRows) : previous(rows) { rows = fullRows; }
    ~HyperShardScope() { rows = previous; }
    HyperShardScope(const HyperShardScope &) = delete;
    HyperShardScope &operator=(const HyperShardScope &) = delete;
    static int Rows() { return rows; }
};
void SelectPackedHyperWeights(const std::map<std::string, int> &devices, std::vector<ReadGGUFTask> &tasks);
// Select once per decode batch. The graph cache and all three reduction
// sites must agree, including on TP worker threads.
class Sm75ReductionScope {
public:
    explicit Sm75ReductionScope(bool requireOrdered);
    ~Sm75ReductionScope();
    Sm75ReductionScope(const Sm75ReductionScope &) = delete;
    Sm75ReductionScope &operator=(const Sm75ReductionScope &) = delete;
    static bool Ordered();
private:
    bool previous;
};
bool RepeatDecodeEmbedding(const Data &ids, const Data &table, Data &hidden, int groups);
bool TryPlePrefillGateNorm(const Data &key, const Data &query, const Data &value,
    Data &normWeight, Data &gated, Data &normalized, int groups, float eps);
bool TryFusedPlePrefillInplace(
    const Data &embedding, Data &hyperResidual,
    Data &keyProjWeight, Data &valueProjWeight,
    const Data &normKeyWeight, const Data &normQueryWeight, const Data &normConvWeight,
    const Data &convWeight, const Data &historyIn, Data &historyOut,
    int hcCount, int convKernel, int dilation, float eps);
// Choose the graph input representation before allocating stable metadata.
bool PreferIndexedQsaDecode(size_t requests, int headDim, int64_t selectedWidth);
bool SupportsShortQsa(int keyHeads, int headDim, int indexDim, int ratio);
// Graph identity and kernel selection must agree for the whole verification tile.
inline bool QsaFitsIndexBudget(int previous, int rows, int budget) {
    return int64_t(previous) + rows <= budget;
}
inline bool SupportsSingleProjectedMix(const Data &up, int groups) {
    return groups == 4 && up.dims.size() == 2 && up.dims[0] > 0 && up.dims[0] % groups == 0 &&
           up.dims[1] > 0 && up.dims[1] % 8 == 0;
}
enum class GdnProjectionPass { Forward, IndependentDecode, Verify };
void ProjectGdn(Data &input, Data &qkvWeight, Data &zWeight, Data &betaWeight, Data &alphaWeight,
                Data &qkv, Data &z, Data &beta, Data &alpha, GdnProjectionPass pass, bool independentRegions,
                const std::function<void()> &qkvReady,
                const Data *aLog = nullptr, const Data *dtBias = nullptr, bool *fusedGatesDone = nullptr);
bool TryGdnVerifyLinear(const Data &input, const Data &weight, Data &output);
bool TryProjectQsa(const Data &input, Data *const *weights, Data *const *outputs, bool decodeEquivalent);
bool TryProjectQsaWithIndexer(const Data &input, Data *const *weights, Data *const *outputs);
bool TryGatedSparsePrefillOutProj(const Data &query, const Data &key, const Data &value,
                                  const Data &indices, const Data &gate, Data &oProjWeight,
                                  Data &output, float scale);
void Memset0BatchAsync(void *const *ptrs, const size_t *bytes, int count);

// Down + injection -> SiLU / sigmoid -> up -> grouped residual mix.
// A decline precedes all output writes. An error after submission propagates.
bool TryHyperMix(bool independentDecode, const Data &normalized, const Data *halfNormalized, Data &down,
                 Data &inject, Data &up, int groups, DataType mixedType, Data &mixed, Data &injection);
int HyperProjectTcMaxN();
bool UseHyperProjectionStorage(const Data &input, const Data &down, const Data &inject, uint64_t rows,
                               bool independent = true);
#if !defined(USE_ROCM)
bool TryVerifyHead(const Data &input, Data &weight, Data &output, bool adaptiveWidth);
bool TryBlockFp8Projection(const Data &input, Data &weight, Data &output, bool fullDraftHead = false);
bool TryTopExperts(const Data &input, const Data &weight, int top, bool normalize,
                   float scale, Data &index, Data &score);
bool TryPackedHyperMix(const Data &normalized, Data &down, Data &up, Data *inject, int groups,
                       DataType mixedType, Data &mixed, Data *injection);
bool TryPackedHyperRead(const Data &input, const Data *block, const Data *previousInjection,
                        Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
                        Data *injection, DataType mixedType, int groups, float eps);
// The result borrows the weight or caller-owned scratch for the duration of this HC block.
DataType HyperPrefillMixType(const Data &weight, DataType preferred);
Data *HyperPrefillWeight(Data &weight, Data &scratch, int device);
void PrepareLargePeerReduction(const std::vector<int> &devices);
bool TryLargePeerReduction(void *data, void *dest, int count, int dtype, int device);
struct PrefillL2Policy {
    struct Rank { int device; size_t original, candidate; };
    int rows;
    std::vector<Rank> ranks;
};

// The limit belongs to a CUDA context. Change all participating ranks together
// and restore their incoming limits before returning to the scheduler.
class PrefillL2Scope {
public:
    PrefillL2Scope() = default;
    PrefillL2Scope(const PrefillL2Scope &) = delete;
    PrefillL2Scope &operator=(const PrefillL2Scope &) = delete;
    ~PrefillL2Scope();
    void Enter(const PrefillL2Policy &policy);
private:
    friend std::shared_ptr<const PrefillL2Policy> TunePrefillL2(
        const std::vector<int> &, int, int, int, const std::function<double()> &);
    bool Acquire(const PrefillL2Policy &policy);
    bool Apply();
    void Restore();
    const PrefillL2Policy *policy = nullptr;
    size_t changed = 0;
};
std::shared_ptr<const PrefillL2Policy> TunePrefillL2(const std::vector<int> &devices,
    int rows, int groups, int width, const std::function<double()> &measurePrefillMs);

struct SharedExpertTerms {
    Data down, gate;
    bool preinitialized = false;
    void Materialize(Data &output) const;
};

struct ResidentExpertPrefill {
    bool ProjectRouterAndShared(const Data &input, Data &router, Data &gateUp, Data &down, Data &gate,
            std::vector<Data*> &experts, int topK, bool prefill, Data &logits, Data &shared,
            const Data *precomputedHalf = nullptr, Data *preinitOutput = nullptr);
    bool TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
            std::vector<Data*> &experts, bool bf16Output, Data &output, Data &gateUp, Data &middle);
    bool TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
            std::vector<Data*> &experts, DataType outputType, Data &output, Data &gateUp, Data &middle);
    bool TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
            std::vector<Data*> &experts, DataType outputType, Data &output, Data &gateUp, Data &middle,
            TpPrefillCombine *combine);
    void FinishShared(Data &output, const Data *preinitSource = nullptr) const;
private:
    Data halfInput;
    SharedExpertTerms terms;
};

bool TryRouterSharedPrefill(const Data &input, Data &router, Data &gateUp, Data &down,
                            Data &gate, Data &routerLogits, Data &sharedOutput, Data *halfInput = nullptr,
                            SharedExpertTerms *terms = nullptr, const Data *precomputedHalf = nullptr,
                            Data *preinitOutput = nullptr);
bool TryGdnDecayMask(Data &decay, const Data &kkt, Data &mask, Data &attention);
bool TryPrepareIndexer(const Data &packed, const Data &weight, const Data &positions,
                       int heads, int channels, int rotary, float eps, float theta, Data &query, Data &key);
bool TryGdnQkMask(Data &attention, const Data &mask);
bool TryFactoredHyperMix(const Data &residual, const Data &projection, const Data &scales, const Data &affine,
                         Data &down, Data &inject, Data &up, int groups, Data &mixed, Data &injection,
                         DataType mixedType = FLOAT32);
bool TryFactoredNorm(const Data &input, const Data &block, const Data &injection, const Data &weight,
                     int groups, float eps, Data &residual, Data &scales, Data &projection);
bool TryFactoredMix(const Data &residual, const Data &scales, const Data &weight, const Data &lowRank,
                    Data &up, int groups, Data &mixed);
bool FinishFactoredMix(const Data &residual, const Data &scales, const Data &weight,
                       const Data &logits, int groups, Data &mixed);
#endif
bool TryProjectedMix(const Data &normalized, const Data &lowRank, Data &up, int groups, Data &mixed);

bool DenseOn(const Data &tensor, const std::vector<int> &devices);
bool PrepareOutput(Data &output, DataType type, const std::vector<int> &dims, int device);
bool TryPleProjection(const Data &input, Data &weight, Data &output);
bool TryHyperRead(const Data &input, const Data *block, const Data *previousInjection,
                  Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
                  Data *injection, DataType mixedType, int groups, float eps, bool referenceMode,
                  const std::function<void()> &reference);

bool SupportsGdnDimensions(int keyDim, int valueDim);
enum class GdnPrefill { Chunk, MixedChunk, Recurrent };
GdnPrefill SelectGdnPrefill(const Data &qkv, int keyDim, int valueDim, int chunkSize);

bool SupportsBFloat16Reduction();
bool PreferLongPrefillReuse();
constexpr int HyperPrefillTileRows = 2048;
constexpr int CompactPleTileRows = 512;
// Graphs can enable CUDA embedding implicitly, but TP placement follows
// the explicit request. Use the same decision when budgeting scratch.
inline bool TpUsesHostEmbedding() {
    return GetLowMemMode() || !GetCudaEmbeddingRequested();
}
inline bool PreferCompactTpMemory() {
    return TpUsesHostEmbedding() && PreferLongPrefillReuse();
}
bool KeepPackedQsaGate();
bool SupportsGdnConvPrefill(int sequence);
bool CanFuseHyperPrefill(const Data &input, int groups);
bool TryFusedHyperPrefill(const Data &input, const Data *block, const Data *previous,
                          const Data &norm, const Data &down, const Data &up, const Data *inject,
                          int groups, float eps, Data &residual, Data &mixed, Data *injection,
                          Data *mixedHalf = nullptr);
bool TryPackedHyperPrefill(const Data &input, const Data &block, const Data &previous, float eps,
                           Data &residual, Data &scales, const Data &norm, Data &down, Data &up,
                           const Data &inject, Data &mixed, Data &injection);
struct GdnHeads { int keys, values, keyDim, valueDim; };
bool CanFuseGdnPrefill(const Data &qkv, DataType activation, GdnHeads heads, int sequence);
bool TryFusedGdnPrefill(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                         const Data &beta, const Data &z, const Data &norm, Data &state,
                         Data &output, int sequence, float eps, bool tiled,
                         Data *projection, Data &projected, bool &projectionDone);
bool TryDecodeGdn(const Data &qkv, const Data &alpha, const Data &beta, const Data &aLog,
                  const Data &dt, const Data &norm, const Data &z, Data &state, GdnHeads heads,
                  DataType activation, float normEps, bool tiled, Data &output);
bool TryCaptureGdn(const Data &qkv, const Data &alpha, const Data &beta, const Data &aLog,
                   const Data &dt, Data &state, Data &nextState, GdnHeads heads, Data &core, Data &updates);
bool TryGdnOutputGate(const Data &core, const Data &z, const Data &weight, DataType activation,
                      float eps, Data &output, bool tiledOutput = false, int keyHeads = 0, int valueHeads = 0);
struct GdnDecodeRow {
    const Data *convolved;
    Data *state;
};
bool TryBatchGdnConvolution(const Data &qkv, const Data &weight, const std::vector<Data*> &states,
                            int taps, Data &output, const void *deviceSpec = nullptr);
struct GdnSeqConvRow {
    Data *convState;
    Data *convCapture;
    int startRow;
    int seqLen;
};
size_t BatchConv1DSpecBytes(int count);
size_t BatchGdnSeqSpecBytes(int count);
size_t BatchDecodePtrTableBytes(int count);
size_t BatchQsaPackBytes(int count);
int BatchQsaPackCapacity();
bool FillBatchDecodeConv1DSpec(void *hostOut, const std::vector<Data*> &histories,
                               int channels, int taps, int device);
bool FillBatchDecodeGdnSpec(void *hostOut, const std::vector<Data*> &states,
                            int valueHeads, int device);
bool FillBatchConv1DSpec(void *hostOut, const std::vector<GdnSeqConvRow> &rows,
                         int totalRows, int channels, int device);
bool TryBatchGdnSequenceConvolution(const Data &qkv, const Data &weight,
                                    const std::vector<GdnSeqConvRow> &rows,
                                    int taps, Data &output,
                                    const void *deviceSpec = nullptr);
struct GdnSeqCaptureRow {
    Data *state;
    Data *nextState;
    Data *updates;
    Data *alphaCapture;
    Data *betaCapture;
    int startRow;
    int seqLen;
    const Data *pendingUpdates = nullptr;
    int pendingCommitted = 0;
};
bool FillBatchGdnSeqSpec(void *hostOut, const std::vector<GdnSeqCaptureRow> &rows,
                         int totalRows, GdnHeads heads, DataType alphaType, int device);
bool TryBatchGdnSequenceCapture(const Data &qkv, const Data &alpha, const Data &beta,
                                const Data &aLog, const Data &dtBias,
                                const std::vector<GdnSeqCaptureRow> &rows,
                                GdnHeads heads, Data &core,
                                const void *deviceSpec = nullptr);
bool TryProjectGdnFusedConvSeq(Data &input, Data &qkvWeight, Data &zWeight,
                               Data &betaWeight, Data &alphaWeight,
                               const Data &convWeight, const std::vector<GdnSeqConvRow> &rows,
                               Data &convolved, Data &z, Data &beta, Data &alpha,
                               int taps, const void *deviceSpec = nullptr);
bool TryBatchGdnSequenceCaptureFusedGate(const Data &qkv, const Data &alpha, const Data &beta,
                                         const Data &aLog, const Data &dtBias,
                                         const Data &z, const Data &normWeight,
                                         const std::vector<GdnSeqCaptureRow> &rows,
                                         GdnHeads heads, float normEps, Data &coreOut,
                                         bool tiledOutput, const void *deviceSpec = nullptr);
bool FillBatchQsaPack(void *hostOut, const std::vector<FastllmCudaQwen4QSARequest> &requests,
                      int keyHeads, int headDim, int indexDim, int ratio, int budget, int device,
                      int &maxCap, int &cacheLayouts, int &maxPageLen, bool &allowTC,
                      bool forceIndexed = false);
bool RunQsaBatchGraphIndirect(const std::vector<FastllmCudaQwen4QSARequest> &requests,
                              const Data &queryGate, const Data &key, const Data &value,
                              const Data &indexProjection, const Data &queryNorm,
                              const Data &keyNorm, const Data &indexQueryNorm,
                              const Data &indexKeyNorm, Data &output,
                              int heads, int keyHeads, int headDim, int indexHeads, int indexDim,
                              int ratio, int budget, int rotaryDim, float theta, float eps,
                              Data *pagedBatchMeta, const void *devicePack, int overrideCapacity,
                              const std::function<void()> &projectIndex = {},
                              const std::function<void()> &projectQkv = {},
                              bool forceIndexed = false);
bool TryBatchGdnOutput(const std::vector<GdnDecodeRow> &requests, const Data &alpha, const Data &beta,
                       const Data &z, const Data &aLog, const Data &dtBias, const Data &norm,
                       int keyHeads, int valueHeads, int valueDim, float normEps, Data &output,
                       const void *deviceSpec = nullptr, bool tiledOutput = false);
bool CanBatchGdn(const Data &input, int keyDim, int valueDim);
bool CanBatchQsa(const Data &input, DataType activation, int indexKvHeads, int headDim);
bool CanCompressQsa(int sequence, int ratio, int headDim, int rotaryDim);
bool TrySelectExperts(const Data &logits, int topK, bool normalize, float scale, Data &ids, Data &scores);
bool TryBatchPle(Data &residual, const Data &keyWeight, const Data &valueWeight, const Data &conv,
                 const Data &norm, const std::vector<const Data *> &histories, int embed, int groups,
                 int kernel, int dilation, float eps, const std::function<void(Data &, Data &, Data &)> &project);
}

#if !defined(USE_ROCM)
enum FastllmQwen4PleFormat : int {
    FASTLLM_QWEN4_PLE_FP8_E4M3 = 0,
    FASTLLM_QWEN4_PLE_Q8_0     = 1,
    FASTLLM_QWEN4_PLE_IQ4_NL   = 2,
    FASTLLM_QWEN4_PLE_BF16     = 3,
};

void *FastllmCudaQwen4CreatePinnedPle(
        int device,
        const void *const *hostShards, const size_t *shardBytes, int shardCount,
        int rowsPerShard, int ngramHeads, int headsPerNgram, int ngramHeadDim, int eosToken,
        const uint64_t *multipliers, int multCount,
        const int64_t *headVocabSizes, const int64_t *headOffsets,
        int pleFormat, size_t rowBytes, const float *fp8Lut256);
void FastllmCudaQwen4DestroyPinnedPle(void *opaque);
bool FastllmCudaQwen4GatherPinnedPle(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                     void *outputDevice, int rows, int requests = 1);
bool FastllmCudaQwen4GatherPinnedPleIndependent(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                                void *outputDevice, int rows);
bool FastllmCudaQwen4PrefetchPinnedPleHalfAsync(void *opaque, const int32_t *hostTokenIds, int32_t p1, int32_t p2,
                                                void *outputHalfDevice, int rows);
bool FastllmCudaQwen4WaitPinnedPleAsync(void *opaque);
void FastllmCudaQwen4SyncPinnedPleAsync(void *opaque);
bool FastllmCudaQwen4GatherPinnedPleFromHost(void *opaque, const int32_t *hostTokens, int32_t p1, int32_t p2,
                                             void *outputDevice, int rows);
#endif
