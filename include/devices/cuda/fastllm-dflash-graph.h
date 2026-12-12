#pragma once
#include <vector>

namespace fastllm { class Data; }

// consumeLogits allows the sampler to reuse an exclusively owned target buffer
// after computing the row reductions. The read-only public sampler passes false.
bool FastllmCudaDFlashSampleProposal(float *logits, const float *temperatures,
        const int *topKs, const float *topPs, const int *draftTokenIds,
        const int *draftCandidateIds, const float *draftCandidateProbs,
        int *outputTokenIds, int *acceptedDraftTokens, int batch, int draftTokens,
        int selectorTopK, int vocabSize, bool deviceProposal, bool consumeLogits);

// Gather an already rounded verification head from a local or peer device.
void FastllmCudaDFlashGatherHalfShard(const void *source, float *destination,
                                     int rows, int columns, int vocab);
// Both partials must be ready on the current stream and peer access enabled.
bool FastllmCudaDFlashReducePeer(const fastllm::Data &local, const fastllm::Data &peer,
                                fastllm::Data &output);

bool FastllmCudaDFlashSumPeers(const std::vector<const fastllm::Data *> &partials, fastllm::Data &output);
bool FastllmCudaDFlashCopyFromPeer(void *dst, const void *src, size_t bytes);
bool FastllmCudaDFlashConvAddRmsNorm(const fastllm::Data &source, const fastllm::Data &dynamicProjection,
                                     const fastllm::Data &baseKernel, fastllm::Data &residualInOut,
                                     const fastllm::Data &normWeight, fastllm::Data &normOut,
                                     int blockSize, int groupSize, float eps);

// Preserve the draft's FP16 matmul boundary even when reading/writing BF16.
bool FastllmCudaDFlashNvfp4Sm75(const fastllm::Data &input, const fastllm::Data &weight,
                                fastllm::Data &output, const std::vector<fastllm::Data> *features = nullptr);
bool FastllmCudaDFlashNvfp4SwigluSm75(const fastllm::Data &input, const fastllm::Data &weight,
                                      fastllm::Data &output);
bool FastllmCudaDFlashPackSm70(const fastllm::Data &weight, fastllm::Data &packed);
bool FastllmCudaDFlashProjectSm70(const fastllm::Data &input, const fastllm::Data &packed,
                                 const fastllm::Data &weight, fastllm::Data &output,
                                 bool outputHalf = false);
bool FastllmCudaDFlashProjectSwigluSm70(const fastllm::Data &input, const fastllm::Data &packed,
                                       const fastllm::Data &weight, fastllm::Data &output);
bool FastllmCudaDFlashProjectDenseFp16Sm70(const fastllm::Data &input, const fastllm::Data &weight,
                                           fastllm::Data &output, bool outputHalf = false);
bool FastllmCudaDFlashProjectSwigluDenseFp16Sm70(const fastllm::Data &input, const fastllm::Data &weight,
                                                 fastllm::Data &output);

// Refreshed before replay: a request can grow or compact either KV allocation.
struct FastllmDFlashKvView {
    void *key, *value;
    int keyStride, valueStride, tokens;
};

bool FastllmCudaDFlashCanWriteProposalKv(int batch);
bool FastllmCudaDFlashPrepareQKVFused(
        const fastllm::Data &qkv,
        const fastllm::Data &qNormWeight,
        const fastllm::Data &kNormWeight,
        const fastllm::Data &positionIds,
        const fastllm::Data &ropeInvFreq,
        fastllm::Data &query,
        fastllm::Data &key,
        fastllm::Data &value,
        int tokens, int queryHeads, int kvHeads, int headDim, float eps,
        const FastllmDFlashKvView *kvCacheView, int requestWidth = 0);

bool FastllmCudaDFlashGraphAttentionSupported(int heads, int kvHeads, int rows, int window);
void FastllmCudaDFlashGraphAttention(const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const FastllmDFlashKvView *cache, fastllm::Data &scratch,
        fastllm::Data &output, int activeRows, int window, float scale, int batch = 1,
        bool skipWriteKv = false);

// Device-resident outputs and per-round draws, refreshed before graph replay.
struct FastllmDFlashSelection {
    float *verifyIds;
    int *tokens, *candidateIds;
    float *probabilities;
    float temperature, uniforms[16];
    int anchor, vocab;
    float topP;
    int topK;
    int flags; // bit 0: Bellman DP in greedy; bit 1: align draft top_k/top_p in sampled
};

void FastllmCudaDFlashSelect(const float *candidates, const float *hidden,
        const void *predecessor, const void *successor, const FastllmDFlashSelection *request,
        float *scores, int slots, int topK, int rank, int batch = 1);

struct FastllmDFlashAcceptedRow {
    int source, request, offset, position;
};

// The row table is followed by one device pointer per captured feature.
void FastllmCudaDFlashGatherAccepted(const FastllmDFlashAcceptedRow *rows, void *output,
        int tokens, int features, int width, bool sourceHalf, bool outputHalf);
void FastllmCudaDFlashWriteAcceptedKV(const fastllm::Data &projected, const fastllm::Data &norm,
        const fastllm::Data &invFreq, const FastllmDFlashAcceptedRow *rows,
        const FastllmDFlashKvView *caches, int layers, int tokens, int heads, int dim, float eps,
        bool useSourceRow = false);
bool FastllmCudaDFlashWriteAcceptedKVInline(const fastllm::Data &projected, const fastllm::Data &norm,
        const fastllm::Data &invFreq, const FastllmDFlashAcceptedRow *rows, int tokens,
        const FastllmDFlashKvView *caches, int cacheCount, int layers, int heads, int dim, float eps,
        bool useSourceRow = false);

// Per-layer, per-rank proof of placement and non-aliasing for owned GDN states.
// Two layouts cover verification exchanging a live matrix with its backup.
struct FastllmDFlashRestoreBindings {
    struct State {
        const fastllm::Data *owner;
        void *address;
        long long request;
        bool operator==(const State &other) const {
            return owner == other.owner && address == other.address && request == other.request;
        }
    };
    int device = -1;
    unsigned next = 0;
    std::vector<State> layouts[2];
};

// A launch argument contains only independent rejected rows. Live/backup KV
// and verification features remain owned by their request until the rank sync.
struct FastllmDFlashRestoreGroup {
    struct Row {
        const void *input, *conv, *ba;
        const float *norm, *aLog, *dtBias;
        void *key, *value;
        const void *initialKey, *initialValue;
        int accepted, seqLen, inputStride, keyHeads, valueHeads, headVDim;
        float eps;
    };
    static constexpr int capacity = 32;
    Row rows[capacity];
    int count = 0;
};
void FastllmCudaFlushDFlashRestore(FastllmDFlashRestoreGroup &group);
bool FastllmCudaQueueDFlashRestore(
    fastllm::Data &input, fastllm::Data &conv, fastllm::Data &ba,
    fastllm::Data &norm, fastllm::Data &aLog, fastllm::Data &dtBias,
    const std::vector<fastllm::Data*> &keys,
    const std::vector<fastllm::Data*> &values,
    const std::vector<fastllm::Data*> &initialKeys,
    const std::vector<fastllm::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps,
    FastllmDFlashRestoreBindings *bindings, FastllmDFlashRestoreGroup *group);
