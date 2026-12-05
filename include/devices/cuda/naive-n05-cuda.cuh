#pragma once
#include "fastllm.h"
#include "fastllm-mxfp8-projection.h"
#include "devices/cuda/naive-n05-dsa.h"
#include "models/naive_indexer_compute.h"

inline bool FastllmNaiveKVType(fastllm::DataType type) {
    return type == fastllm::BFLOAT16 || type == fastllm::FP8_E4M3;
}

// Attention K/V can additionally use row-packed FP4. Indexer/SWA callers
// deliberately keep using FastllmNaiveKVType.
inline bool FastllmNaiveAttentionKVType(fastllm::DataType type) {
    return FastllmNaiveKVType(type) || type == fastllm::FP4_E2M1;
}

// Supported row-packed KV caches keep physical strides/capacity when logical length
// changes. Other layouts retain Data::Resize and its layout invalidation rules.
inline bool FastllmNaiveCanResizeKVLength(const fastllm::Data &cache, int length, int width) {
    return length >= 0 && FastllmNaiveAttentionKVType(cache.dataType) && !cache.cudaNativeNvfp4Layout &&
        cache.tpLayout == fastllm::TP_LAYOUT_NONE && (cache.dataType == fastllm::FP4_E2M1
            ? (width % 16 == 0 && cache.unitSize == 9 && cache.unitSizeDiv == 16)
            : (cache.unitSize == (cache.dataType == fastllm::FP8_E4M3 ? 1 : 2) && cache.unitSizeDiv == 1)) &&
        cache.dims.size() == 3 && cache.dims[0] == 1 && cache.dims[2] == width &&
        cache.expansionDims.size() == 3 && cache.expansionDims[0] == 1 &&
        cache.expansionDims[1] >= length && cache.expansionDims[2] == width;
}

inline void FastllmNaiveResizeKVLength(fastllm::Data &cache, int length, int width) {
    if (FastllmNaiveCanResizeKVLength(cache, length, width)) {
        cache.dims[1] = length;
    } else {
        cache.Resize({1, length, width});
    }
}

// Match the full-vocabulary CUDA Top1's 256-lane reduction order on ties.
// Global IDs are essential: shards need not start at a multiple of 256.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool FastllmNaiveTop1Better(float score, int id, float best, int bestId) {
    if (score != best) return score > best;
#ifdef __CUDA_ARCH__
    unsigned rank = __brev((unsigned)id & 255u), bestRank = __brev((unsigned)bestId & 255u);
#else
    auto reverseLane = [](unsigned x) {
        x = ((x & 0x55u) << 1) | ((x >> 1) & 0x55u);
        x = ((x & 0x33u) << 2) | ((x >> 2) & 0x33u);
        return ((x & 0x0fu) << 4) | ((x >> 4) & 0x0fu);
    };
    unsigned rank = reverseLane((unsigned)id & 255u), bestRank = reverseLane((unsigned)bestId & 255u);
#endif
    return rank < bestRank || (rank == bestRank && id < bestId);
}

// These limits come from the selection workspace and FP32 token-ID format,
// independent of the GPU architecture, model vocabulary or TP rank count.
constexpr int kNaiveLogitsMaxTopK = 64;
constexpr int kNaiveLogitsMaxShard = 256 * 1024;
constexpr int kNaiveLogitsMaxVocab = 1 << 24;
inline bool FastllmNaiveCanSelectLogits(int vocab, int offset, int count, bool greedy) {
    return vocab > 0 && offset >= 0 && (int64_t)offset + vocab <= kNaiveLogitsMaxVocab &&
        (greedy ? count == 1 : count > 0 && count <= kNaiveLogitsMaxTopK &&
                               vocab <= kNaiveLogitsMaxShard);
}

bool FastllmCudaFullLogitsTop1(const fastllm::Data &logits, fastllm::Data &output);

// Contiguous FP32 vocabulary shards. Output [rows, count * 2] holds global
// ID/score pairs. Missing candidates use ID -1; greedy ignores NaN/-infinity.
// Greedy retains the legacy Top1 tie order. Sampling returns score-descending,
// ID-ascending candidates, with scaling applied before ranking.
void FastllmCudaNaiveLogitsSelect(const fastllm::Data &logits, int vocabOffset,
    int count, bool greedy, float invTemperature,
    fastllm::Data &partial, fastllm::Data &output);

// Model-specific CUDA operations use BF16 activations and BF16 or unscaled
// E4M3 KV storage. Keys/values are packed
// as [1, tokens, heads * dim (+ Indexer tail for DSA keys)].
// kvCacheFp8Indexer marks a trailing 144-byte scaled E4M3 Indexer block.
// Per-layer raw projections [1, rows, 2 * heads * dim] and norm weights [dim].
// Returns false on unsupported layouts without changing cache contents/metadata.
// No cross-layer weight copies are needed.
bool FastllmCudaNaiveDraftKV(const std::vector<const fastllm::Data *> &raw,
    const std::vector<const fastllm::Data *> &norm, int start,
    std::vector<std::pair<fastllm::Data, fastllm::Data>> &kv,
    int heads, int dim, int window, int reserve, float eps, float theta);
struct FastllmNaiveKVBodyGraph {
    void *graph = nullptr, *write = nullptr, *exec = nullptr, *kvReady = nullptr;
};
bool FastllmCudaNaivePrepareKVBody(void *child, int layers, FastllmNaiveKVBodyGraph &plan);
bool FastllmCudaNaiveDraftKVWithBody(const std::vector<const fastllm::Data *> &raw,
    const std::vector<const fastllm::Data *> &norm, int start,
    std::vector<std::pair<fastllm::Data, fastllm::Data>> &kv,
    int heads, int dim, int window, int reserve, float eps, float theta, const FastllmNaiveKVBodyGraph *plan, bool &submitted);


// Project a shared BF16 input [1, rows, inner] through per-layer K/V row
// views [columns, inner]. Output [layers, rows, columns] and pointer scratch
// belong to the request; weight matrices are neither copied nor retained.
// Unsupported layouts return false so the caller can use separate GEMMs.
bool FastllmCudaNaiveDraftKVProject(const fastllm::Data &input,
    const std::vector<const fastllm::Data *> &weights,
    fastllm::Data &output, fastllm::Data &pointers);

// Packed [Q,K,V] projection: head RMSNorm, RoPE, contiguous Q and direct K/V
// cache writes. Preserve separate BF16 rounding; do not change cache metadata.
// liveKeys is the graph's committed length + 1, or empty for host cache length.
bool FastllmCudaNaiveDraftQKV(const fastllm::Data &raw,
    const fastllm::Data &qNorm, const fastllm::Data &kNorm,
    const fastllm::Data &positions, const fastllm::Data &liveKeys,
    fastllm::Data &key, fastllm::Data &value, fastllm::Data &query,
    int heads, int kvHeads, int dim, int window, float eps, float theta);
// One independent draft cache/length/position binding per request. Equal-size
// draft blocks are packed along the token axis; request count is unbounded and
// internally chunked to CUDA's portable kernel-argument limit.
struct FastllmNaiveDraftRow {
    fastllm::Data *key, *value;
    const fastllm::Data *positions, *liveKeys;
    bool shortAttention = false;
    const void *const *cacheTable = nullptr; // Optional device pair: key, value.
};
// Dynamic KV bindings are an INT32 [requests, 4] GPU tensor containing two
// uint64 pointers (K, V) per request. Update it before replay; the graph owns
// neither the pointed-to caches nor their request lifetimes.
bool FastllmCudaNaiveDraftCacheBindingsSupported(int count, int rows,
    int heads, int kvHeads, int dim, int window);
bool FastllmCudaNaiveBatchDraftQKV(const fastllm::Data &raw,
    const fastllm::Data &qNorm, const fastllm::Data &kNorm,
    const std::vector<FastllmNaiveDraftRow> &requests, fastllm::Data &query,
    int heads, int kvHeads, int dim, int window, float eps, float theta,
    fastllm::Data *descriptorsWorkspace = nullptr, const fastllm::Data *cacheBindings = nullptr);
bool FastllmCudaNaiveBatchDraftAttention(const fastllm::Data &query,
    const std::vector<FastllmNaiveDraftRow> &requests,
    int heads, int kvHeads, int dim, int window, fastllm::Data &scores, fastllm::Data &output,
    const fastllm::Data *cacheBindings = nullptr);
// Unlike generic SwiGLU, round SiLU to BF16 before multiplication, matching
// the draft's separate Silu + MulTo operations.
void FastllmCudaNaiveDraftSwiGLU(const fastllm::Data &gateUp, fastllm::Data &output);

void FastllmCudaNaiveRope(fastllm::Data &input, const fastllm::Data &positions,
                         int heads, int dim, int rotaryDim, float theta);
// Append transformed BF16 rows into allocated BF16/FP8 dense or paged storage.
void FastllmCudaNaivePackIndexer(const fastllm::Data &input, fastllm::Data &output);
void FastllmCudaNaivePagedWrite(fastllm::Data &cache, const fastllm::Data &input, int start,
    const fastllm::Data *liveKeys = nullptr);
// Write FP8 KV and return the same values expanded into the BF16 input rows.
void FastllmCudaNaiveWriteAndExpandFP8(fastllm::Data &cache, fastllm::Data &input, int start);
// Read logical cache slices into an existing BF16 staging allocation. Used by
// history recording; no full-cache dequantization is needed for attention.
struct FastllmNaiveKVRead {
    const fastllm::Data *source;
    void *target;
    int first, rows;
};
void FastllmCudaNaiveReadCache(const std::vector<FastllmNaiveKVRead> &slices);
// Q/K RoPE and V scaling, preserving eager BF16 rounding. With packedQkv,
// read [Q, K, V] within each row and write contiguous Q/K/V outputs; otherwise
// operate in place. Q/K and V may have different head dimensions.
void FastllmCudaNaiveRopeQKScaleV(fastllm::Data &q, fastllm::Data &k,
    fastllm::Data &v, const fastllm::Data &positions,
    int heads, int kvHeads, int dim, int valueDim,
    int rotaryDim, float theta, float valueScale, const fastllm::Data *packedQkv = nullptr);
struct FastllmNaiveSwaBatchItem {
    int length, localPast, globalPast;
    void *cacheKey, *cacheValue;
};
bool FastllmCudaNaiveSwaBatchPrepare(fastllm::Data &q, const fastllm::Data &packedQkv,
    const fastllm::Data &positions, void *stagedKey, void *stagedValue,
    const FastllmNaiveSwaBatchItem *items, int batchSize,
    int heads, int kvHeads, int dim, int valueDim,
    int rotaryDim, float theta, float valueScale, int window, bool ringCache);
struct FastllmNaiveSwaPrefixSave {
    int srcRow, rows;
    void *dstKey, *dstValue;
};
bool FastllmCudaNaiveSwaSavePrefixes(const void *stagedKey, const void *stagedValue,
    const FastllmNaiveSwaPrefixSave *saves, int count);
// Decode/verify: rotate Q in place and write rotated K/indexer K and scaled V
// directly to reserved caches. Inputs K/V remain unchanged; no metadata update.
// An empty indexKey denotes SWA. Unsupported layouts return false before writes.
// An empty liveKeys appends at the cache's host length, using existing capacity.
// packedQkv reads Q/K/V from a single projection; Q is written contiguously.
bool FastllmCudaNaiveRopeAppendCache(fastllm::Data &q, const fastllm::Data &k,
    const fastllm::Data &v, const fastllm::Data &indexKey,
    const fastllm::Data &positions, fastllm::Data &key, fastllm::Data &value,
    const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
    int rotaryDim, float theta, float valueScale, int window,
    const fastllm::Data *packedQkv = nullptr, bool ring = false, bool ringVerify = false);
// One decode token per independent cache. Descriptors are captured as kernel
// arguments; optional device indirection updates KV bindings without recapture.
struct FastllmNaiveRopeCacheRow {
    fastllm::Data *key, *value;
    const fastllm::Data *indexKey;
    const void *const *cache = nullptr;
    const fastllm::Data *indexCache = nullptr; // Separate GPU Indexer: cache[2] contiguous, cache[4] paged.
    int indexerContextRank = 0;
    int cacheOffset = -1; // Eager contiguous verification, independent of device length.
    int verifyOffset = -1; // Candidate slot after a retained 128-token SWA ring.
};
bool FastllmCudaNaiveVerifySwaRing8(const fastllm::Data &packed, fastllm::Data &q,
        const fastllm::Data &k, const fastllm::Data &v, const fastllm::Data &positions,
        const std::vector<FastllmNaiveRopeCacheRow> &rows, const fastllm::Data &liveKeys,
        float theta, float valueScale, const fastllm::Data &sink, fastllm::Data &attention, FastllmMxfp8Activation output);
struct FastllmNaiveHopperIndexer {
    const fastllm::Data *wq, *wk, *weights, *norm, *bias;
    fastllm::Data *indices;
    int rank;
};
void FastllmCudaNaiveHopperRouterAfterNorm(const void *input, const float *weight, float *output, int rows);
bool FastllmCudaNaiveHopperReduceNormRouter(const fastllm::Data &projection, fastllm::Data &hidden,
        const fastllm::Data &gamma, fastllm::Data &normed, const fastllm::Data &weight,
        fastllm::Data &router, float eps, int gpu);
// TP8 verification for Hopper block-32 FP8 projections. All ranks agree on
// admission before a single cooperative graph node updates KV and the residual.
bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router);
// Wide row descriptors are uploaded at warmup. Their owner must outlive graph replay.
bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router,
                                       std::shared_ptr<void> *wideBindings);
// A split SWA verify can export the preceding layer residual while packing QKV input.
bool FastllmCudaNaiveHopperVerifyLayer(const fastllm::Data &input, const fastllm::Data &qkvWeight,
                                       const fastllm::Data &bias, const fastllm::Data &outWeight,
                                       const fastllm::Data &norm, const fastllm::Data &sink,
                                       const fastllm::Data &positions, fastllm::Data &q, fastllm::Data &attn,
                                       fastllm::Data &projected, fastllm::Data &hidden, fastllm::Data &normed,
                                       fastllm::Data &scratch, const std::vector<FastllmNaiveDSARow> &rows,
                                       int stride, bool ring, float theta, float valueScale, float eps, int gpu,
                                       const FastllmNaiveHopperIndexer *indexer,
                                       const fastllm::Data *routerWeight, fastllm::Data *router,
                                       std::shared_ptr<void> *wideBindings, fastllm::Data *feature);
bool FastllmCudaNaiveBatchRopeAppendCache(fastllm::Data &q, const fastllm::Data &k,
    const fastllm::Data &v, const fastllm::Data &positions,
    const std::vector<FastllmNaiveRopeCacheRow> &rows, const fastllm::Data &liveKeys,
    int heads, int kvHeads, int dim, int valueDim, int rotaryDim, float theta,
    float valueScale, int window, const fastllm::Data *packedQkv = nullptr, bool ring = false);
// Hopper TP8 BF16 projection + RoPE + cache append. Unsupported layouts return
// false without touching outputs, allowing Linear + BatchRopeAppendCache fallback.
bool FastllmCudaNaiveBatchQkvRopeAppendCache(const fastllm::Data &input,
    const fastllm::Data &weight, const fastllm::Data &bias,
    fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
    const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
    const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
    int rotaryDim, float theta, float valueScale, int window, bool ring,
    fastllm::Data &scratch);
// SM103 BF16 verification, 2–7 independent candidate rows: QKV/RoPE/KV and
// attention in one cooperative launch. Output storage must already be prepared.
// Unsupported shapes/resources return false before writes; eight rows retain
// the faster staged QKV path. All KV bindings remain request-owned.
bool FastllmCudaNaiveSwaQkvAttention(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window,
        const fastllm::Data &sink, fastllm::Data &attention);
// Convert the retained suffix between chronological and 128-slot ring layout.
// Uses shared memory only, preserves allocations and host dimensions.
void FastllmCudaNaiveSwaCacheLayout(fastllm::Data &key, fastllm::Data &value,
    int past, bool toRing);
// Accept rows staged at [128, 128+count), preserving rejected history bitwise.
struct FastllmNaiveCacheCommit {
    fastllm::Data *key, *value;
    int past, count;
};
void FastllmCudaNaiveCommitBoundSwa(const void *const *bindings, const int *accepted,
        int rows, int layers, uint64_t slidingMask, int tableStride, int keyBytes, int valueBytes);
void FastllmCudaNaiveBatchCommitSwaVerify(const std::vector<FastllmNaiveCacheCommit> &caches);
// Layer-major, then request. K/V point to the first writable row.
struct FastllmNaiveDraftKVSlot {
    void *key, *value;
    const float *norm;
    int position;
    int *targetPair = nullptr;
    int paddingAfter = 0;
    int retained = 0, ownerSlot = -1;
};
struct FastllmNaiveBindingPatch {
    int offset, columns;
    void *pointers[8];
};
void FastllmCudaNaivePatchKVSlots(void *table, const std::vector<FastllmNaiveBindingPatch> &patches);
// The sampled anchor and absolute committed length remain indexed by the physical lease.
void FastllmCudaNaiveBindAcceptedBody(const void *slots, const int *emitted, const int *output,
    int *state, void *packet, int batch, int rows, int layers, int width, int window, int vocab,
    int nextBatch = 0);
bool FastllmCudaNaivePrepareDraftKVSlots(const std::vector<FastllmNaiveDraftKVSlot> &slots, fastllm::Data &scratch);
void FastllmCudaNaiveWriteAcceptedDraftKV(const fastllm::Data &raw, const void *slots, const int *emitted,
    int batch, int rows, int layers, int heads, int dim, float eps, float theta);

struct FastllmNaiveDraftKVUpdate {
    const fastllm::Data *raw, *norm;
    fastllm::Data *key, *value;
    int start;
    int firstRow = 0, rowCount = -1; // A negative-one count selects the remaining source rows.
};
bool FastllmCudaNaiveBatchDraftKV(const std::vector<FastllmNaiveDraftKVUpdate> &updates,
    int heads, int dim, int window, int reserve, float eps, float theta);
void FastllmCudaNaiveCommitSwaVerify(fastllm::Data &key, fastllm::Data &value,
    int past, int count);
// Keep the allocation and logical row order when retaining a sliding suffix.
void FastllmCudaNaiveTrimCache(fastllm::Data &key, fastllm::Data &value, int keep);
struct FastllmNaiveTrimItem { fastllm::Data *key; fastllm::Data *value; int keep; };
void FastllmCudaNaiveTrimCacheBatch(const std::vector<FastllmNaiveTrimItem> &items);
// Exact descending score / ascending position order for each query row.
// Row r considers only keys [0, queryStart + r]; missing slots are -1.
void FastllmCudaNaiveTopK(const fastllm::Data &scores, int queryStart, int topK,
                         fastllm::Data &indices);
// Optional exclusive, 8-byte-aligned CUDA scratch on the same device/stream.
void FastllmCudaNaiveTopK(const fastllm::Data &scores, int queryStart, int topK,
                         fastllm::Data &indices, void *scratch, size_t scratchBytes);
// Reuse the row quantizer for Indexer Q/K. Values are exact E4M3 numbers in
// BF16 storage, with a separate FP32 scale. roundScale selects UE8M0 scales.
bool FastllmCudaNaiveQuantizeIndexer(const fastllm::Data &input,
    fastllm::Data &values, fastllm::Data &scales, bool roundScale);
// In-place BF16 Indexer K LayerNorm, preserving the FP32 reference reduction,
// affine arithmetic and final BF16 rounding without conversion buffers.
bool FastllmCudaNaiveIndexerKeyNorm(fastllm::Data &input,
    const fastllm::Data &weight, const fastllm::Data &bias);
// Q uses blockwise E4M3 quantization when requested. K uses the main KV
// storage type by default, or its independent scaled E4M3 tail when marked.
// peerKeys requires enabled peer access and a producer dependency on this stream.
// Two balanced TP query ranges share quantization, scoring and exact TopK.
// Output is [front, back] for one rank. Unsupported layouts return false untouched.
bool FastllmCudaNaiveBalancedIndexer(const fastllm::Data &query, const fastllm::Data &weights,
    const fastllm::Data &keys, int past, int rank, int ranks,
    bool fp8Query, bool peerKeys, fastllm::Data &indices, fastllm::Data *scoreScratch = nullptr, bool fp8Compute = false);
bool FastllmCudaNaiveBalancedIndexer(const fastllm::Data &query, const fastllm::Data &weights,
    const fastllm::Data &keys, int past, int rank, int ranks,
    bool fp8Query, bool peerKeys, fastllm::Data &indices, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute);
// All items use the same rank/layout, but query and context lengths may differ.
// At most eight requests and 512 MiB of scores; rejection leaves outputs untouched.
struct FastllmNaivePrefillIndexerItem {
    const fastllm::Data *query, *weights, *keys;
    fastllm::Data *indices;
    int past;
};
bool FastllmCudaNaiveBatchBalancedIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
    int rank, int ranks, bool fp8Query, bool peerKeys, fastllm::Data *scoreScratch = nullptr, bool fp8Compute = false);
bool FastllmCudaNaiveBatchBalancedIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
    int rank, int ranks, bool fp8Query, bool peerKeys, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute);

// Local request batches use bounded score tiles and preserve serial fallback dispatch.
void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
    int heads, int dim, int topK, bool fp8Query, fastllm::Data *scoreScratch = nullptr, bool fp8Compute = false);
void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
    int heads, int dim, int topK, bool fp8Query, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute);
void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
    int heads, int dim, int topK, bool fp8Query, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute,
    bool sortOutput);

void FastllmCudaNaiveIndexer(const fastllm::Data &query,
                            const fastllm::Data &weights,
                            const fastllm::Data &packedKeys,
                            int heads, int dim, int queryStart, int topK,
                            bool fp8Query, fastllm::Data &indices, bool peerKeys = false, fastllm::Data *scoreScratch = nullptr, bool fp8Compute = false);
void FastllmCudaNaiveIndexer(const fastllm::Data &query,
                            const fastllm::Data &weights,
                            const fastllm::Data &packedKeys,
                            int heads, int dim, int queryStart, int topK,
                            bool fp8Query, fastllm::Data &indices, bool peerKeys, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute);
// Restore front/back-paired query shards after AllGather, in the same allocation.
void FastllmCudaNaiveRestoreIndexerRows(fastllm::Data &indices, int ranks);
// Consume front/back-paired Indexer rows directly. False leaves all inputs
// untouched so callers can restore rows and use the ordinary attention path.
bool FastllmCudaNaiveBalancedAttention(const fastllm::Data &query,
    const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indices, const fastllm::Data &sink,
    int heads, int kvHeads, int pastLength, int ranks, fastllm::Data &output);
struct FastllmNaivePrefillAttentionItem {
    const fastllm::Data *query, *key, *value, *indices;
    fastllm::Data *output;
    int past;
    FastllmMxfp8PrefillOutput packed{};
};
// Causal full-attention batches. Existing specialized kernels remain preferred;
// the materialized MMA path shares a bounded workspace across request tiles.
void FastllmCudaNaiveBatchAttention(const std::vector<FastllmNaivePrefillAttentionItem> &items,
    const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim);

void FastllmCudaNaiveAttention(const fastllm::Data &query,
                              const fastllm::Data &key,
                              const fastllm::Data &value,
                              const fastllm::Data &indices,
                              const fastllm::Data &sink,
                              int heads, int kvHeads, int dim, int valueDim,
                              int pastLength, int window,
                              fastllm::Data &output, bool causal = true);

// Reuse already reserved per-rank prefill scratch for an exact FP8 KV expansion.
// The caller must keep this scratch independent of the inputs and output.
void FastllmCudaNaiveAttention(const fastllm::Data &query,
                              const fastllm::Data &key,
                              const fastllm::Data &value,
                              const fastllm::Data &indices,
                              const fastllm::Data &sink,
                              int heads, int kvHeads, int dim, int valueDim,
                              int pastLength, int window,
                              fastllm::Data &output, bool causal, const fastllm::Data *prefillScratch);

// Small speculative blocks use the same per-position arithmetic as decode.
// The temporary KV suffix is visible only through each row's causal prefix.
void FastllmCudaNaiveVerifyIndexer(const fastllm::Data &query,
    const fastllm::Data &weights, const fastllm::Data &packedKeys,
    int heads, int dim, int queryStart, int topK, bool fp8Query,
    fastllm::Data &indices);
void FastllmCudaNaiveVerifyAttention(const fastllm::Data &query,
    const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indices, const fastllm::Data &sink,
    int heads, int kvHeads, int dim, int valueDim, int pastLength,
    int window, fastllm::Data &output);

// Whole-step decode graphs own these buffers until the executable is destroyed.
// liveKeys is an INT32 device scalar (past length + 1), updated before replay.
inline int FastllmNaiveIndexTileMaxStride(int capacity) {
    return capacity > 0 ? (((1 + (capacity - 1) / 8) + 15) & ~15) : 0;
}
struct FastllmNaiveDecodeScratch {
    fastllm::Data indexQuery, indexScale, indexScores, indexTileMax, topk;
    fastllm::Data attentionScores, attentionPartial, windowKey, windowValue;
    fastllm::Data attentionCompletion, dsaFrontReady, dsaFused, dsaLayer;
    std::map<std::tuple<const void *, const void *, size_t, int>, std::shared_ptr<void>> wideBindings;
};
// One query per independent sequence, up to 2048 selected keys. KV stays in
// place, and descriptors are kernel arguments. Graph replay reads device lengths
// and optional KV/TMA tables. Preserve BF16 score/probability rounding. Large
// batches use Tensor Cores with FP32 accumulation; unsupported shapes retain
// the existing CUDA kernels.
// Ordinary decode may use online softmax; verification retains its original rounding.
bool FastllmCudaNaiveOnlineDSADecode(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output);
bool FastllmCudaNaiveOnlineDSADecode(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, FastllmMxfp8Activation *packed);
void FastllmCudaNaiveBatchDSADecode(const fastllm::Data &query,
    const fastllm::Data &sink, const std::vector<FastllmNaiveDSARow> &rows,
    int heads, int kvHeads, int dim, int valueDim,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &output);
// SM103 BF16 DSA front, 1..8 independent rows, short dense KV.
// False means unsupported, before GPU writes; existing operators remain valid.
bool FastllmCudaNaiveDSAFront(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        const fastllm::Data &indexWeight, const fastllm::Data &indexNorm,
        const fastllm::Data &indexBias, fastllm::Data &raw, fastllm::Data &index,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const std::vector<int> &capacities, const fastllm::Data &liveKeys,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool orderedProjection = false);
// Independent 128-token SWA rings (QK=192, V=128). Cache descriptors are
// kernel arguments; liveKeys contains one absolute length per sequence.
struct FastllmNaiveSWARow {
    const void *key, *value;
    const void *const *cache = nullptr;
    bool fp8 = false;
    bool ring = true;
    int length = 0; // Eager causal length when no device length array is supplied.
    int verifyOffset = -1; // Staged candidate offset, or -1 for ordinary decode.
};
void FastllmCudaNaiveVerifyLengths(const fastllm::Data &positions, fastllm::Data &lengths);
void FastllmCudaNaiveBatchSWADecode(const fastllm::Data &query,
    const fastllm::Data &sink, const std::vector<FastllmNaiveSWARow> &rows,
    const fastllm::Data &liveKeys, int heads, int kvHeads,
    fastllm::Data &output);
void FastllmCudaNaiveBatchSWADecode(const fastllm::Data &query,
    const fastllm::Data &sink, const std::vector<FastllmNaiveSWARow> &rows,
    const fastllm::Data &liveKeys, int heads, int kvHeads,
    fastllm::Data &output, FastllmMxfp8Activation *packed);
bool FastllmCudaNaiveDecodeGraphSupported();
inline constexpr int FastllmNaivePackedNormMinPrefillRows = 2048;
// BF16 rows; update each residual and preserve RMSNorm rounding.
// Optional in/out views are cleared if the producer emitted BF16 only.
void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden,
    const fastllm::Data &branch, const fastllm::Data &weight,
    float eps, fastllm::Data &output);
void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden,
    const fastllm::Data &branch, const fastllm::Data &weight,
    float eps, fastllm::Data &output, FastllmMxfp8Activation *packed);
void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden,
    const fastllm::Data &branch, const fastllm::Data &weight,
    float eps, fastllm::Data &output, FastllmMxfp8Activation *packed, bool skipOutput);
void FastllmCudaNaiveReduceSplitKAddDecodeRMSNorm(fastllm::Data &hidden,
    const float *partials, int splitK, const fastllm::Data &weight,
    float eps, fastllm::Data &output);

bool FastllmCudaNaiveTryAddRMSNormFeature(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output, FastllmMxfp8Activation packed,
        fastllm::Data &features, int column, int columns);

void FastllmCudaNaiveAppendDecodeCache(fastllm::Data &key, fastllm::Data &value,
    const fastllm::Data &newKey, const fastllm::Data &newValue,
    const fastllm::Data &liveKeys, int window, bool ring = false);
void FastllmCudaNaiveTrimDecodeCache(fastllm::Data &key, fastllm::Data &value,
    const fastllm::Data &liveKeys, int window);
void FastllmCudaNaiveDecodeIndexer(const fastllm::Data &query,
    const fastllm::Data &weights, const fastllm::Data &packedKeys,
    const fastllm::Data &liveKeys, int capacity, bool fp8Query,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &indices,
    const void *const *cache = nullptr);
struct FastllmNaiveIndexerRow {
    const fastllm::Data *key;
    FastllmNaiveDecodeScratch *scratch;
    fastllm::Data *indices;
    int sequence, capacity;
    const void *const *cache = nullptr;
};
// Independent sequences share launches and reuse their existing scratch.
// Returning false leaves the caller free to use the single-sequence path.
bool FastllmCudaNaiveBatchDecodeIndexer(const fastllm::Data &query,
    const fastllm::Data &weights, const fastllm::Data &liveKeys,
    const std::vector<FastllmNaiveIndexerRow> &rows, bool fp8Query,
    int contextRank = 0, int contextRanks = 1, fastllm::Data *exchange = nullptr, int contextPageLen = 0);
// A positive width opts into a dedicated rank-major (score, position) exchange
// disjoint from score scratch. Zero keeps the existing alias-safe layout.
bool FastllmCudaNaiveBatchDecodeIndexer(const fastllm::Data &query,
    const fastllm::Data &weights, const fastllm::Data &liveKeys,
    const std::vector<FastllmNaiveIndexerRow> &rows, bool fp8Query,
    int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen, int directWidth);
// Causal blocks from independent requests share the normal decode Indexer.
// Query offsets address the packed Q/weight/position rows; output stays private.
struct FastllmNaiveVerifyIndexerItem {
    const fastllm::Data *key;
    fastllm::Data *indices;
    int offset, rows, past;
    // A nonzero capacity uses caller-owned dynamic live lengths during replay.
    int capacity = 0;
    const void *const *cache = nullptr;
};
void FastllmCudaNaivePrepareVerifyIndexerScratch(int rows, int capacity, bool fp8Query,
    FastllmNaiveDecodeScratch &scratch);
bool FastllmCudaNaiveBatchVerifyIndexer(const fastllm::Data &query,
    const fastllm::Data &weights,
    const std::vector<FastllmNaiveVerifyIndexerItem> &items, bool fp8Query,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &liveKeys,
    int contextRank = 0, int contextRanks = 1, fastllm::Data *exchange = nullptr,
    int contextPageLen = 0);
bool FastllmCudaNaiveBatchVerifyIndexer(const fastllm::Data &query,
    const fastllm::Data &weights,
    const std::vector<FastllmNaiveVerifyIndexerItem> &items, bool fp8Query,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &liveKeys,
    int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen, int directWidth);
// Complete the same causal rows after exchanging their local TopK candidates.
void FastllmCudaNaiveMergeVerifyIndexer(
    const std::vector<FastllmNaiveVerifyIndexerItem> &items,
    FastllmNaiveDecodeScratch &scratch, const fastllm::Data &liveKeys,
    const fastllm::Data &exchange, int contextRanks, int contextPageLen);
void FastllmCudaNaiveMergeVerifyIndexer(
    const std::vector<FastllmNaiveVerifyIndexerItem> &items,
    FastllmNaiveDecodeScratch &scratch, const fastllm::Data &liveKeys,
    const fastllm::Data &exchange, int contextRanks, int contextPageLen, int directWidth);
// Collective dispatch must agree across the entire TP group, including mixed GPUs.
bool FastllmCudaNaiveBatchedDraftHeadGroup(const std::vector<int> &devices);
bool FastllmCudaNaiveHopperGroup(const std::vector<int> &devices);
bool FastllmCudaNaiveIndexerContextSupported(const std::vector<int> &devices, bool requireSm120 = false);
// Merge rank-major (score bits, logical position) pairs after an all-gather.
void FastllmCudaNaiveMergeDecodeIndexer(const fastllm::Data &liveKeys,
    const std::vector<FastllmNaiveIndexerRow> &rows, const fastllm::Data &exchange,
    int contextRanks, int contextPageLen = 0);
void FastllmCudaNaiveMergeDecodeIndexer(const fastllm::Data &liveKeys,
    const std::vector<FastllmNaiveIndexerRow> &rows, const fastllm::Data &exchange,
    int contextRanks, int contextPageLen, int directWidth);
void FastllmCudaNaiveContextIndexerWrite(fastllm::Data &cache, const fastllm::Data &input,
    int start, const fastllm::Data *live, int rank, int ranks);
void FastllmCudaNaiveContextIndexerGather(const fastllm::Data &cache, int keys,
    int rank, int ranks, fastllm::Data &exchange);
void FastllmCudaNaiveContextIndexerUnpack(const fastllm::Data &exchange, int keys,
    int page, int ranks, fastllm::Data &full);
void FastllmCudaNaiveDecodeAttention(const fastllm::Data &query,
    const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indices, const fastllm::Data &sink,
    const fastllm::Data &liveKeys, int capacity, int heads, int kvHeads,
    int dim, int valueDim, int window,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool ring = false);

// Fixed-shape verification graphs keep one live prefix length per query.
void FastllmCudaNaiveAppendVerifyCache(fastllm::Data &key, fastllm::Data &value,
    const fastllm::Data &newKey, const fastllm::Data &newValue,
    const fastllm::Data &liveKeys, int window, bool ringVerify = false);
void FastllmCudaNaiveGraphVerifyIndexer(const fastllm::Data &query,
    const fastllm::Data &weights, const fastllm::Data &packedKeys,
    const fastllm::Data &liveKeys, int capacity, bool fp8Query,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &indices);
void FastllmCudaNaiveGraphVerifyAttention(const fastllm::Data &query,
    const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &indices, const fastllm::Data &sink,
    const fastllm::Data &liveKeys, int capacity, int heads, int kvHeads,
    int dim, int valueDim, int window,
    FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool ringVerify = false);

// Fixed draft inputs and attention read the live absolute prefix on the GPU.
void FastllmCudaNaiveDraftInput(const fastllm::Data &id, const fastllm::Data &embedding,
    const fastllm::Data &mask, const fastllm::Data &liveKeys, int rows,
    fastllm::Data &hidden, fastllm::Data &positions);
void FastllmCudaNaiveDraftAttention(const fastllm::Data &query,
    const fastllm::Data &key, const fastllm::Data &value,
    const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int window,
    bool shortAttention, fastllm::Data &scores, fastllm::Data &output);

// Greedy Markov proposals retain token ids on the GPU between steps. The
// argmax preserves the existing TopK(..., 1) tie order and BF16 addition.
void FastllmCudaNaiveDraftEmbedding(const fastllm::Data &ids, int step,
    const fastllm::Data &weight, fastllm::Data &latent);
void FastllmCudaNaiveDraftArgmax(const fastllm::Data &base,
    const fastllm::Data &bias, int step, fastllm::Data &partial,
    fastllm::Data &ids);
// One BF16 base/bias row and independent vocabulary mask per request.
void FastllmCudaNaiveBatchDraftSamplingLogits(const fastllm::Data &base,
    const fastllm::Data &bias, const fastllm::Data &mask, fastllm::Data &output,
    int step = 0, int steps = 1);
// Merge one BF16 draft row and bias with BF16 rounding, then apply its token mask.
void FastllmCudaNaiveDraftSamplingLogits(const fastllm::Data &base,
    const fastllm::Data &bias, const fastllm::Data &mask, int step, fastllm::Data &output);
// Join leading rows of dense, equal-width BF16 features on the current GPU.
// Unsupported layouts return false before modifying output.
bool FastllmCudaNaiveDraftConcat(const std::vector<const fastllm::Data *> &inputs,
    int rows, fastllm::Data &output);
// Pack selected source rows in caller order while joining their feature columns.
bool FastllmCudaNaiveDraftConcatRows(const std::vector<const fastllm::Data *> &inputs,
    int rows, const std::vector<int> &selected, fastllm::Data &output);

// Gather equal-width vocabulary shards into a preallocated BF16 sampling view.
// The caller enables peer access and orders source writes before the gather.
bool FastllmCudaNaiveGatherDraftLogits(const std::vector<const fastllm::Data *> &shards,
    const std::vector<int> &devices, int rows, const std::vector<int> &selected, fastllm::Data &output);

// NUMA FP8 weights are row-packed [128 E4M3 bytes, FP32 scale]. Gate/up
// output rows are interleaved. Route ids index the original [token, top-k].
struct FastllmNaiveFP8ExpertTask {
    const uint8_t *gateWeight, *downWeight;
    std::vector<int> routes;
};
bool FastllmCudaNaiveExpertPrefill(int device, const uint16_t *input,
    const float *scores, int tokens, int topk, int hidden, int intermediate,
    const std::vector<FastllmNaiveFP8ExpertTask> &tasks,
    const float *siluLookup, float *perRouteOutput);
void FastllmCudaNaiveClearExpertPrefill();

// Return FP32 logits for a local BF16 prefill projection. The caller lends
// an independent, dead MoE arena until expert dispatch on this stream.
bool FastllmCudaNaivePrefillRouter(const fastllm::Data &input, const fastllm::Data &weight,
    fastllm::Data &scratch, fastllm::Data &output);
bool FastllmCudaNaivePrefillRouterSelect(const fastllm::Data &input, const fastllm::Data &weight,
    const fastllm::Data &bias, fastllm::Data &scratch, fastllm::Data &indices, fastllm::Data &scores,
    int topk, bool normalize, float scale);
// Pre-split static FP32 router weights into 3 resident BF16 terms on Blackwell.
void FastllmCudaNaivePrepareRouterWeights(const fastllm::Data &weight);
void FastllmCudaNaiveReleaseRouterWeights(const fastllm::Data &weight);
// Large verification rows use cached or transient BF16 terms in the rank's idle attention arena.
bool FastllmCudaNaiveVerifyRouter(const fastllm::Data &input, const fastllm::Data &weight,
    const fastllm::Data &bias, const fastllm::Data &scratch, fastllm::Data &indices, fastllm::Data &scores,
    int topk, bool normalize, float scale);
bool FastllmCudaNaiveVerifyRouterPrepack(const fastllm::Data &input, const fastllm::Data &weight,
    const fastllm::Data &bias, const fastllm::Data &scratch, fastllm::Data &indices, fastllm::Data &scores,
    int topk, bool normalize, float scale, void *qx, void *sf, void *qi, void *qs,
    const int *live, void *combineReady, int ranks);
bool FastllmCudaNaiveRouterFP32(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaNaiveRouterFP32(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output, const fastllm::Data &arena);
// BF16 input, FP32 4096-column router, including sigmoid. Small batches
// share weights and retain exact single-row arithmetic when requested by the
// linear precision policy. Unsupported layouts return false without mutation.
bool FastllmCudaNaiveRouterSigmoid(const fastllm::Data &input,
    const fastllm::Data &weight, fastllm::Data &output);

// Independent draft subgroup; never replaces the target TP communicators.
void *FastllmCudaNaiveDraftTPCreate(const std::vector<int> &devices);
void FastllmCudaNaiveDraftTPDestroy(void *group);
void FastllmCudaNaiveDraftTPReduce(void *group, int rank, fastllm::Data &data);

// NaiveRT-derived SM103 verification indexer + sparse attention. Unsupported
// configurations return false before writes; scratch belongs to the caller.
bool FastllmCudaNaiveFusedDSAVerify(const fastllm::Data &query, const fastllm::Data &indexQuery,
                                    const fastllm::Data &weights, const fastllm::Data &sink,
                                    const std::vector<FastllmNaiveVerifyIndexerItem> &items,
                                    const std::vector<FastllmNaiveDSARow> &rows, bool fp8Query, int heads,
                                    int kvHeads, int dim, int valueDim, FastllmNaiveDecodeScratch &scratch,
                                    fastllm::Data &output);

#ifndef USE_ROCM
std::shared_ptr<void> FastllmCudaCreateDraftMarkovCache(const fastllm::Data &table, const fastllm::Data &projection);
bool FastllmCudaDraftIndexedBf16Gemv(const fastllm::Data &ids, const fastllm::Data &table,
        const fastllm::Data &weight, fastllm::Data &output, void *cache);
#endif
