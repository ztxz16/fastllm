#pragma once
#include "device.cuh"

namespace fastllm::mistral5 {

constexpr int CompactMinRows = 512;

// Flatten decode rows into one grid. A plan maps variable-length prefixes. Each
// sequence still addresses its own causal position, index and KV rows.
// A request keeps its own mapped KV, recent ring and deduplication plane.
struct AttentionBatch {
    struct Span {
        const int *position;
        BF *index, *kv;
        BF *cold = nullptr;
        RecentKV recent{};
    } spans[MaxDecodeBatch];
    int width;
    const VerifyPlan *plan;

    __device__ int position(const Work &w, int token) const {
        if (!width) return *w.position + token;
        if (plan) {
            int lane = plan->owner[token];
            return *spans[lane].position + token - plan->offsets[lane];
        }
        return *spans[token / width].position + token % width;
    }

    __device__ int plane(int token) const { return plan ? plan->owner[token] : width ? token / width : 0; }
};

constexpr int ParallelSelectionMin = 16384;
constexpr int StageRows = 8;
constexpr int PeerSelectionMin = 32 * 1024;
constexpr int SplitIndexRows = 64 * 1024;

struct PeerStream;

void cacheDraft(Work w, Layer l, int rows, cudaStream_t s, const AttentionBatch &lanes = {});
void bindStaging(Work w, Layer l, int hot, cudaStream_t s);
void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s, bool prefill = false,
                     AttentionBatch lanes = {}, PeerStream *tp = nullptr, int workspaceRows = 0, int reserved = 0);

} // namespace fastllm::mistral5
