#pragma once
#include <cstdint>
#include <cstddef>

namespace fastllm { class Data; }

// Use the verifier's top-k boundary tie rule and apply top-p on the retained mass.
extern "C" bool FastllmCudaMtpSampleDraftDeviceTopKFirst(float *logits, float *proposalProbs,
    float temperature, int topK, float topP, int *output, int vocabSize, fastllm::Data &workspace);

extern "C" bool FastllmCudaMtpRejectionSamplingTopKFirstDeviceIds(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *deviceTokens,
        int *output, int *accepted, int batch, int drafts, int vocab);

// Persist q directly into per-request chain storage. A zero stride selects
// contiguous vocabulary rows. Sampling uses identical probabilities and RNG.
bool FastllmCudaMtpDraftSamplerRunBatchStrided(void *sampler, float *logits,
    float *proposalProbs, float *deviceTokens, uint64_t offset, int probabilityStride);

// Pack owner-local, step-major sampler outputs into request-major graph input.
bool FastllmCudaMtpGatherVerifyIds(float *output, int width, const float *const *rows,
    const int *strides, const int *lengths, int count, int vocab);

struct FastllmMtpVerifyRow {
    const float *ids;
    const int *continuation; // Stable pair [anchor, committed position] on the owning device.
    int stride, length, promptPosition, localSlot;
};
bool FastllmCudaMtpGatherVerifyInputs(float *ids, float *positions, int *lengths,
    float *localPositions, int *localLengths, const FastllmMtpVerifyRow *rows,
    int slots, int localSlots, int width, int vocab);

// Reuse the host mirror and event only for sampler graphs of the same shape.
bool FastllmCudaMtpReadDraftIdsAsync(const float *ids, std::size_t count, float *&host, void *&ready);

uint64_t FastllmCudaNextDraftSamplingSeed();
uint64_t FastllmCudaPeekDraftSamplingSeed();

// Publish the anchors, temperatures and a fresh seed on the proposal graph's stream.
// Draft q is the full temperature-softmax; top-k/top-p are applied by the verifier.
bool FastllmCudaMtpPrepareDraftReplay(void *sampler, float *deviceAnchors, int rows,
    const float *anchors, const float *temperatures);

// Prepare the same graph inputs without advancing the rank worker's RNG.
bool FastllmCudaMtpPreviewDraftReplay(void *sampler, float *deviceAnchors, int rows,
    const float *anchors, const float *temperatures, uint64_t seed, const float *continuedAnchors = nullptr);

bool FastllmCudaMtpTryOwnerHead(void *sampler, const void *base, const void *embedding,
    const void *weight, float *ids, float *probabilities, int vocab, int steps);
bool FastllmCudaMtpTryOwnerHeadBatch(void *sampler, const void *base, const void *embedding,
    const void *weight, float *ids, float *probabilities, int vocab, int steps, int rows);

// Fuse BF16 base+bias (with BF16 rounding) and temperature softmax for large
// unfiltered draft batches. Unsupported cases return false before writing.
bool FastllmCudaMtpDraftSamplerRunBF16BiasBatch(void *sampler, const void *base, const void *bias,
    const uint32_t *mask, int step, int steps, float *proposalProbs,
    float *deviceTokens, uint64_t offset, int probabilityStride);

// Host descriptors; pointed-to storage remains on the current CUDA device.
// Batch APIs stage only these descriptors, never the full-vocabulary caches.
struct FastllmMtpProposalView {
    const float *logits;
    const float *logsumexp;
    const int *tokens;
};

struct FastllmCudaTopKCandidate;
struct FastllmMtpVerifyShard {
    const FastllmCudaTopKCandidate *top;
    const float *mass;
    int start;
};

#ifndef USE_ROCM
// Keep full softmax mass on each shard for top-p before top-k.
bool FastllmCudaMtpCanVerifyShards(int count, int rows, int topK, float topP);
bool FastllmCudaMtpPrepareVerifyShard(FastllmMtpVerifyShard &out, const float *logits, int start,
    int width, int rows, const FastllmCudaTopKCandidate *top, void *scratch, size_t bytes);
bool FastllmCudaMtpVerifyShards(const FastllmMtpVerifyShard *shards, int count,
    FastllmMtpProposalView q, int vocab, int rows, int topK, float topP, int *tokens, int &accepted);
#endif

struct FastllmMtpDraftOutput {
    float *logits;
    float *logsumexp;
    int *token;
    float *floatToken;
    float *peakProbability = nullptr;
};

// A contiguous vocabulary slice and optional graph inputs for its next proposal.
struct FastllmMtpDraftShard {
    const float *logits;
    int start;
    float *token = nullptr;
    float *position = nullptr;
    int *length = nullptr;
};

struct FastllmMtpDraftStep {
    int position;
    int length;
};

// Without a host token the caller orders shard reuse after the sampling stream.
bool FastllmCudaMtpSampleDraftShards(const FastllmMtpDraftShard *shards, int count, const FastllmMtpDraftOutput &out,
                                    float temperature, int vocab, int *hostToken,
                                    const FastllmMtpDraftStep *next = nullptr);

// Proposal logits are cached AFTER temperature, before normalization. All
// outputs stay on the current CUDA stream; the caller owns their lifetime.
// Warm the maximum batch/vocabulary before capturing this primitive in a graph;
// captured graphs require its per-worker scratch addresses to remain stable.
// Compact draft head, full-vocabulary proposal for exact residual sampling.
// rows[token] is the compact row or -1 if the draft cannot propose that token.
bool FastllmCudaMtpSampleDraftSubset(const float *logits, const int *rows, int vocab,
    float temperature, const FastllmMtpDraftOutput &out);

bool FastllmCudaMtpSampleDraftLogits(const float *logits, float *proposalLogits,
    float *proposalLogsumexp, int *output, float *floatOutput,
    const float *temperatures, int batch, int vocab, float *peakProbability = nullptr);

// Target probabilities have already received the ordinary sampling constraints.
// Only the first rejection (or bonus) is sampled. Outputs and prefix lengths
// are returned to the host together after GPU verification finishes.
bool FastllmCudaMtpRejectionFromProbs(const float *targetProbs,
    const float *proposalLogits, const float *proposalLogsumexp,
    const int *deviceDraftTokens, int *output, int *accepted,
    int batch, int drafts, int vocab);
bool FastllmCudaMtpFinalizeRelayRows(const float *p, const float *q, const int *ids, int *results,
    int batch, int drafts, int vocab, unsigned long long seed, const int *caps = nullptr,
    const float *fallbackP = nullptr, const void *cuts = nullptr);
// Retry only a rejected row with an empty FP32 residual. Reuse its output slot
// and acceptance RNG (the completed small-sampler counter, or the FlashInfer seed).
bool FastllmCudaMtpRecoverRoundedResidual(const float *p, const float *q, const int *ids,
    int *deviceOutput, int &output, int row, int step, int drafts, int vocab,
    unsigned long long seed, const unsigned long long *counter,
    const float *fallbackP = nullptr, const void *cuts = nullptr);

// Same rejection law when the proposal is already stored as probabilities.
// Parallelizes only the first residual/bonus row over vocabulary tiles.
bool FastllmCudaMtpRejectionFromProbabilities(const float *targetProbs,
    const float *proposalProbs, const int *deviceDraftTokens,
    int *output, int *accepted, int batch, int drafts, int vocab);

bool FastllmCudaMtpRejectionSamplingLogits(float *targetLogits,
    const float *proposalLogits, const float *proposalLogsumexp,
    const int *deviceDraftTokens, const float *temperatures,
    const int *topKs, const float *topPs, int *output, int *accepted,
    int batch, int drafts, int vocab);

bool FastllmCudaMtpSampleDraftLogitsBatch(const float *logits,
    const FastllmMtpDraftOutput *outputs, const float *temperatures,
    int *hostTokens, int batch, int vocab);
bool FastllmCudaMtpRejectionFromProbsBatch(const float *targetProbs,
    const FastllmMtpProposalView *proposals, int *output, int *accepted,
    int batch, int drafts, int vocab);
bool FastllmCudaMtpRejectionSamplingLogitsBatch(float *targetLogits,
    const FastllmMtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int *output, int *accepted,
    int batch, int drafts, int vocab);

// Borrow the sampled rows of this small-rejection callback on its producer
// device. The next use of the sampling workspace may overwrite the rows.
const int *FastllmCudaMtpSmallResultRows(const int *accepted,int batch,int drafts);
// Equivalent small-batch path with host token IDs copied into kernel arguments.
// Supports batch*drafts <= 64, drafts <= 8; larger shapes retain the device API.
bool FastllmCudaMtpRejectionFromHostProbabilities(const float *targetProbs,
    const float *proposalProbs, const int *hostDraftTokens,
    int *output, int *accepted, int batch, int drafts, int vocab,
    void (*enqueue)(const int *, void *) = nullptr, void *context = nullptr,
    const float *fallbackTargetProbs = nullptr, const void *topPCuts = nullptr);
// Multi-SM singleton rejection sampler writing directly into a caller-owned
// relay output buffer (output[0..drafts] followed by accepted at output[drafts+1]).
bool FastllmCudaMtpSingletonRelay(const float *targetProbs, const float *proposalProbs,
    const int *hostDraftTokens, int *deviceResults, int drafts, int vocab,
    const float *fallbackTargetProbs = nullptr, const void *topPCuts = nullptr,
    const int *caps = nullptr);
// Bound the sum of the shapes retained by one verifier, in vocabulary
// elements. Use the same limit when budgeting the two distribution planes.
inline constexpr uint64_t FastllmMtpVerifierShapeLimit(uint64_t peakElements) {
    return 4 * peakElements;
}

// Request-owned target sampling, with stable normalization/scratch storage.
// Enqueue borrows logits/proposals until Resolve and may replay a CUDA graph.
// Resolve is the only host-result fence. A plan must not have overlapping calls;
// distinct requests own distinct plans, including across scheduler workers.
void *FastllmCudaMtpCreateVerifier();
void FastllmCudaMtpDestroyVerifier(void *plan);
bool FastllmCudaMtpVerifierEnqueue(void *plan, float *targetLogits,
    const FastllmMtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int batch, int drafts, int vocab,
    bool useGraph);
// Same persistent plan with exact, already-normalized proposal probabilities.
// views.logits points to q; views.logsumexp is unused. Device token arrays and
// all q rows remain borrowed until Resolve. No draft-count specialization limit.
bool FastllmCudaMtpVerifierEnqueueProbabilities(void *plan, float *targetLogits,
    const FastllmMtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int batch, int drafts, int vocab,
    bool useGraph);
bool FastllmCudaMtpVerifierResolve(void *plan, int *output, int *accepted);

// Shared implementation between the normalization and rejection CUDA units.
void *FastllmCudaMtpCreateTargetDistribution(int rows, int vocab);
// Independent graph arguments over serially reused sampling scratch.
void *FastllmCudaMtpCreateGraphDistribution(int rows, int vocab, void *reuse);
void FastllmCudaMtpBindProposalSupport(void *workspace, float *probs, int *ids, int steps);
void FastllmCudaMtpDestroyTargetDistribution(void *distribution);
bool FastllmCudaMtpPrepareTargetDistribution(void *distribution,
    const float *temperatures, const int *topKs, const float *topPs, bool *changed);
bool FastllmCudaMtpNormalizeTargetDistribution(void *distribution,
    float *logits, float **probabilities);

// Retarget only the input-reading normalization nodes; all scratch stays owned.
bool FastllmCudaMtpRebindTargetDistribution(void *graph, void *exec, float *logits);

// Warm the current device's host-to-device staging and the current owner's
// small rejection readback before traffic reaches the decode workers.
bool FastllmCudaMtpReserveHostSnapshots(size_t maxPacketBytes);
// Snapshot transient host inputs for eager execution; preserve the normal copy during capture.
void FastllmCudaCopyMtpHostInput(void *dst, const void *src, size_t bytes);
bool FastllmCudaMtpReserveSmallRejection(int vocab);

constexpr int kFastllmMtpSmallRejectionMaxBatch = 1;
inline bool FastllmMtpUsesSmallRejection(int batch, int draftTokens, int vocabSize) {
    return batch <= kFastllmMtpSmallRejectionMaxBatch && draftTokens <= 8 && vocabSize >= 16384;
}

// Submit a same-stream consumer of the accepted prefix before the regular CPU
// result copy. The callback borrows the device pointer only for this submission.
// The output and accepted-prefix arrays are borrowed on the owner's sampling stream.
using FastllmMtpRelayCallback = void (*)(void *, const int *prefix, const int *output);
// One outstanding verification per owner. Resolve covers result and cache
// publication. It excludes the successor graph on the continuation stream.
constexpr int kFastllmMtpMaxTargetSlotMap = 128;
bool FastllmCudaMtpSubmitRelay(void *&ticket, float *logits, float *proposal,
    const float *temperatures, const int *topKs, const float *topPs, const int *ids,
    int batch, int drafts, int vocab, FastllmMtpRelayCallback enqueue, void *context, const int *caps = nullptr,
    bool bf16Logits = false, const int *targetSlots = nullptr, bool compactBf16Stride = false);
bool FastllmCudaMtpReserveRelay(void *&ticket, int batch, int drafts, int vocab);
bool FastllmCudaMtpResolveRelay(void *ticket, int *output, int *accepted);
void FastllmCudaMtpDestroyRelay(void *ticket);
void FastllmCudaMtpDiscardRelay(void *ticket);
bool FastllmCudaMtpRejectionWithRelay(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
    int *output, int *accepted, int batch, int drafts, int vocab, FastllmMtpRelayCallback enqueue,
    void *context, unsigned char *recovered, const int *caps = nullptr, bool bf16Logits = false,
    const int *targetSlots = nullptr, bool compactBf16Stride = false);
using FastllmMtpAcceptedCallback = void (*)(void *, const int *);
bool FastllmCudaMtpRejectionWithAccepted(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
    int *output, int *acceptedDraftTokens, int batch, int draftTokens, int vocabSize,
    FastllmMtpAcceptedCallback callback, void *context);

// Fixed-address graph stages. Parameters and the live proposal count are device
// inputs, so sampling settings and clipped tails do not change graph topology.
bool FastllmCudaMtpGraphDrawLogits(void *workspace, const void *logits, bool bf16, const float *temperature,
                                  int *topK, const float *topP, uint64_t *rng, float *q, int qStride,
                                  int *tokens, int tokenStride);
bool FastllmCudaMtpGraphDrawMarkovFloat(void *workspace, const float *base, int baseStride, const float *adjust,
                                       const float *bias, float cap, const float *temperature, int *topK,
                                       const float *topP, uint64_t *rng, int step, float *q,
                                       int qStride, int *tokens, int tokenStride);
extern "C" bool FastllmCudaMtpGraphDrawMarkov(void *workspace, const void *base, int baseStride, const void *adjust,
                                              const void *bias, float cap, bool bf16, const float *temperature,
                                              int *topK, const float *topP, uint64_t *rng, int step, float *q,
                                              int qStride, int *tokens, int tokenStride);
bool FastllmCudaMtpGraphDistribution(void *workspace, float *logits, const float *temperature, int *topK,
                                     const float *topP, float **probs);
size_t FastllmCudaMtpGraphRejectBytes(int batch, int vocab);
extern "C" void FastllmCudaMtpGraphReject(const float *p, const float *q, const int *tokens, int *result,
                                          void *partials, int batch, int drafts, int vocab, const int *live,
                                          uint64_t seed, unsigned long long *counter);
