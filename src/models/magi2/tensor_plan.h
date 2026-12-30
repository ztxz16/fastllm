#pragma once
#include <algorithm>
#include <cstddef>

namespace fastllm::magi2::tp {
constexpr int ranks = 4, alignment = 4096;
constexpr int query = 8192, kv = 1024, qkv = query + 2 * kv;
static_assert(kv % (128 * ranks) == 0, "each KV shard must contain whole NVFP4 scale tiles");

// Weights, per-rank activations and padded projections use the same layout.
// Visit each panel as (offset in full QKV, offset in shard, local width).
template <class F> void qkvPanels(int rank, int parts, F visit) {
    int start = 0;
    for (int width : {query, kv, kv}) {
        int count = width / parts;
        visit(start + rank * count, start / parts, count);
        start += width;
    }
}

// Keep the original mHC matmul boundaries. The last rank also owns the
// incomplete video chunk, audio and text, in the original sequence order.
inline int boundary(int rank, int video) {
    return rank == ranks ? video : (video / alignment * rank / ranks) * alignment;
}
inline int rows(int rank, int video, int total) {
    return (rank + 1 == ranks ? total : boundary(rank + 1, video)) - boundary(rank, video);
}

// Tensor parallelism keeps only local rows of the four mHC streams. The
// adapter state lives on rank zero. Reserve for a full input gather plus
// one local head group, or the dense FFN activation, whichever is larger.
inline size_t workspace(int rank, int video, int total) {
    size_t local = rows(rank, video, total);
    size_t state = size_t(rank ? local : total) * 24576 * 2;
    size_t gather = size_t(total) * (6144 + (qkv + query) / ranks) * 2;
    size_t dense = local * (32768 + 16384) * 2;
    size_t gate = rank ? 0 : size_t(total) * (6144 * 6 + 64 * 4);
    return (size_t(6) << 30) + state +
           std::max({local * 32768 + gather, local * 32768 + dense, local * 12288 + gate});
}
} // namespace fastllm::magi2::tp
