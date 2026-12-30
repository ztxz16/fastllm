#include "attention.cuh"
#include "peer.cuh"
#include <algorithm>

namespace fastllm::mistral5 {

void cacheDraft(Work w, Layer l, int rows, cudaStream_t s, const AttentionBatch &lanes) {
    SparseCache<true><<<dim3(5, 1, rows), 128, 0, s>>>(w, l, lanes);
}

void bindStaging(Work w, Layer l, int hot, cudaStream_t s) {
    StageSelected<<<1, 256, 0, s>>>(w, l, 0, 1, Top, nullptr);
    ResolveSelected<<<1, 256, 0, s>>>(w.indices, 1, hot, Top, nullptr);
}

inline void prefillAttentionTile(Work w, Layer l, int start, int rows, cudaStream_t s,
                                 bool compact = false) {
#ifdef FASTLLM_NANO_SM7X
    SharedAttention<8><<<dim3(Splits, AttnHeads / 8, rows), SharedThreads, 0, s>>>(w, l, start);
#else
    if (compact) PrefillAttention<true><<<dim3(Splits, 1, rows), 256, 0, s>>>(w, l, start);
    else PrefillAttention<false><<<dim3(Splits, 1, rows), 128, 0, s>>>(w, l, start);
#endif
}

// The peer's expert intermediate is idle throughout attention. Score one
// tile ahead of the owner and return only the selected IDs. No new storage
// or persistent duplicate of the KV index is required.
struct IndexPipeline {
    static_assert(QKV + IndexPitch <= GDP);
    int scoreRows = ProjectionRows;
    Work local;
    BF *keys;
    PeerStream *tp;

    bool init(PeerStream *pair, Work w, Layer l, int n, int limit, cudaStream_t s) {
        if (n < 512 || limit <= 8192) return false;
        size_t query = size_t(n) * IndexPitch;
        size_t ids = size_t(n) * Top * 2;
        size_t need = 8 + query + ids + size_t(limit) * Index;
        size_t space = size_t(pair->scratchRows) * Selected * ExpertDim;
        if (need >= space) return false;
        // The returned expert plane is idle after phase zero. Only the
        // permutation and latent must survive through the mixer.
        constexpr size_t rowBytes = sizeof(Selection);
        size_t returned = size_t(pair->scratchRows) * Selected * Latent * sizeof(BF);
        scoreRows = std::min(ProjectionRows, int((space - need) / (2 * limit)));
        scoreRows = std::min(scoreRows, int(returned / rowBytes));
        if (scoreRows < 4) return false;
        tp = pair;
        local = w;
        local.capacity = limit;
        local.projected = tp->work.expertUp;
        local.indices = reinterpret_cast<int *>(local.projected + query);
        keys = local.projected + query + ids;
        local.position = reinterpret_cast<int *>(keys + size_t(limit) * Index);
        local.scores = reinterpret_cast<unsigned *>(local.position + 4);
        local.parts = reinterpret_cast<float *>(tp->work.expertDown);
        tp->begin(s);
        DeviceGuard guard(tp->peer);
        auto p = tp->stream;
        PullTile<<<1, 1, 0, p>>>(local.position, w.position, 1, 1);
        // SelectPositions skips the dense initial prefix. A captured tile
        // can span that boundary; initialize the IDs copied back in bulk.
        check(cudaMemsetAsync(local.indices, 0, std::min(n, Top) * Top * sizeof(int), p));
        // Both ranks use the same index layout and reduction order.
        pullAttention<false>(keys, l, limit, local.position, n, p);
        PullTile<<<dim3((IndexPitch + 255) / 256, n), 128, 0, p>>>(reinterpret_cast<unsigned *>(local.projected),
                                                              reinterpret_cast<const unsigned *>(w.projected + QKV),
                                                              IndexPitch / 2, GDP / 2);
        return true;
    }

    // The owner's fixed work (KV staging, 16 heads and merge) costs
    // about as much as scoring 4M key/query pairs. As the prefix grows,
    // split more evenly. Keep both tiles even for two-query scoring.
    int peerRows(int count) const {
        if (local.capacity <= SplitIndexRows) return count;
        int extra = ((1 << 20) + local.capacity / 2) / local.capacity;
        return std::min(count, ProjectionRows / 2 + 2 * extra);
    }

    // Both ranks score the same packed index. Compact only the long
    // tiles, where rescanning every key for the low radix digits dominates.
    template<int Stride>
    static void score(Work w, const BF *index, int limit, int first, int rows, cudaStream_t s) {
#ifdef FASTLLM_NANO_SM7X
        if (limit >= 2 * SplitIndexRows) {
            TiledIndex<1, Stride, true, 4><<<dim3(rows, 256), 96, 0, s>>>(w, index, first, rows);
            return selectTiles<true>(w, limit, s, first, rows);
        }
        constexpr int blocks = Stride == IndexPitch ? 128 : 256;
        TiledIndex<2, Stride, true><<<dim3((rows + 1) / 2, blocks), 128, 0, s>>>(w, index, first, rows);
#else
        int blocks = std::min(256, (limit + 31) / 32);
        PrefillIndex<Stride><<<dim3(blocks, indexGroups(rows)), 128, 0, s>>>(w, index, first, rows);
        if (limit >= 2 * SplitIndexRows) return selectTiles<true>(w, limit, s, first, rows);
#endif
        if (limit > PeerSelectionMin) selectTiles(w, limit, s, first, rows);
        else SelectPositions<<<dim3(1, 1, rows), 256, 0, s>>>(w, first);
    }

    void submit(Work w, int start, int n) {
        DeviceGuard guard(tp->peer);
        auto p = tp->stream;
        int count = peerRows(std::min(n - start, ProjectionRows));
        for (int i = 0; i < count; i += scoreRows) {
            int rows = std::min(scoreRows, count - i);
            score<IndexPitch>(local, keys, local.capacity, start + i, rows, p);
        }
        int length = count * Top / 4;
        PullTile<<<(length + 127) / 128, 128, 0, p>>>(reinterpret_cast<uint4 *>(w.indices + start * Top),
                                                      reinterpret_cast<const uint4 *>(local.indices + start * Top),
                                                      length, length);
        check(cudaEventRecord(tp->done, p));
    }
};

// The peer finishes whole causal queries while the owner works on later
// rows. Only copy the prefix visible to the peer's last query.
inline int peerAttention(PeerStream &tp, Work w, Layer l, int n, int end, cudaStream_t s) {
    // The first Top queries have a triangular work distribution. With
    // a full prefix both sides process the same number of keys per row.
    int dense = std::clamp(Top - (end - n), 0, n);
    int rows = (n / 2 + dense / 8) / ProjectionRows * ProjectionRows;
    int limit = end - n + rows;
    // Reuse the idle peer expert planes. The routing permutation
    // and latent are still in use by the expert phase after the mixer.
    constexpr size_t parts = size_t(ProjectionRows) * AttnHeads * Splits * (Head + 2) * 2;
    size_t need = size_t(rows) * (GDP + Top * 2) + size_t(limit) * CacheRow + 8 + parts;
    if (need > size_t(tp.scratchRows) * Selected * ExpertDim ||
        size_t(ProjectionRows) * limit * 2 > size_t(tp.scratchRows) * Selected * Latent) return 0;
    Work q = w;
    q.projected = tp.work.expertUp;
    q.indices = reinterpret_cast<int *>(q.projected + rows * GDP);
    BF *kv = reinterpret_cast<BF *>(q.indices + rows * Top);
    BF *index = kv + limit * 2 * Head;
    q.position = reinterpret_cast<int *>(index + limit * Index);
    q.capacity = limit;
    q.parts = reinterpret_cast<float *>(q.position + 4);
    q.scores = reinterpret_cast<unsigned *>(tp.work.expertDown);
    tp.fork(s, [&] {
        auto stream = tp.stream;
        PullTile<<<1, 1, 0, stream>>>(q.position, w.position, 1, 1);
        pullAttention<true>(kv, l, limit, q.position, rows, stream);
        check(cudaMemcpy2DAsync(q.projected, GDP * sizeof(BF), w.projected, GDP * sizeof(BF),
                                Sparse * sizeof(BF), rows, cudaMemcpyDeviceToDevice, stream));
        l.kv = kv + (limit - 1) * 2 * Head;
        l.kvStride = 2 * Head;
        l.hot = limit;
        for (int i = 0; i < rows; i += ProjectionRows) {
            if (end - n + i + ProjectionRows > Top)
                IndexPipeline::score<GDP>(q, index, limit, i, ProjectionRows, stream);
            prefillAttentionTile(q, l, i, ProjectionRows, stream);
            AttentionMerge<<<dim3(AttnHeads, 1, ProjectionRows), Head, 0, stream>>>(q, i);
        }
    });
    return rows;
}

void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s, bool prefill,
                     AttentionBatch lanes, PeerStream *tp, int workspaceRows, int reserved) {
    if (prefill || lanes.width || n > StageRows) l.recent = {};
    SparseCache<<<dim3(10, 1, n), Experts, 0, s>>>(w, l, lanes);
    IndexPipeline pipe;
    int *table = nullptr;
    int slots = 0;
    bool stage = l.cold && maxPosition > l.hot;
    // The FFN's up projection is idle during the sparse mixer. Scores
    // grow from its front, and a long cold prefix can use the other end.
    // Never copy more rows than the individual top-k gathers would read.
    constexpr int rowWords = 2 * Head * sizeof(BF) / sizeof(unsigned);
    // An unpacked local mixer can borrow the entire FFN workspace even
    // for a short append. Packed and interleaved spans own only n rows.
    auto scratchBase = w.expertUp + reserved * Selected * ExpertDim;
    int rows = workspaceRows ? workspaceRows - reserved : n;
    constexpr int wordsPerRow = Selected * ExpertDim * sizeof(BF) / sizeof(unsigned);
    int scratch = rows * wordsPerRow;
    // A strided hot cache is expensive to gather for every query. Pack
    // once into the idle end of the expert buffer and leave the front
    // available to index scores. The original cache stays authoritative.
    bool compact = false;
#ifndef FASTLLM_NANO_SM7X
    if (prefill && !tp && n >= CompactMinRows && maxPosition <= l.hot &&
        maxPosition <= scratch / rowWords) {
        scratch -= maxPosition * rowWords;
        BF *packed = scratchBase + size_t(scratch) * (sizeof(unsigned) / sizeof(BF));
        CompactKV<<<maxPosition, 2 * Head / 8, 0, s>>>(packed, l, maxPosition, w.position, n);
        l.kv = packed + size_t(maxPosition - 1) * 2 * Head;
        l.kvStride = 2 * Head;
        compact = true;
    }
#endif
    if (stage && prefill) {
        int cold = maxPosition - l.hot;
        bool rolling = (workspaceRows || tp) && maxPosition - n >= Top &&
                       scratch / rowWords >= ProjectionRows * Top && cold + 2 <= rows * DenseDim / 2;
        if (cold <= n * Top && (cold <= StageRows * Top || cold <= scratch / rowWords) &&
            !(workspaceRows && rolling && cold > n * Top / 8)) {
            if (cold > StageRows * Top) {
                scratch -= cold * rowWords;
                w.stage = scratchBase + size_t(scratch) * (sizeof(unsigned) / sizeof(BF));
            }
            StageContiguous<<<std::min(4096, cold), 2 * Head / 8, 0, s>>>(w.stage, l.cold, w.position, n, l.hot);
            l.cold = w.stage;
            stage = false;
        } else if (rolling) {
            // Keep a rolling window of selected cold rows when the entire
            // prefix no longer fits. Both scratch planes die before FFN.
            slots = scratch / rowWords;
            table = reinterpret_cast<int *>(w.sharedUp + reserved * DenseDim);
            check(cudaMemsetAsync(table, 0, (cold + 2) * sizeof(int), s));
            w.stage = scratchBase;
            scratch = 0;
            stage = false;
        }
    }
    int first = 0;
    // Moving KV competes with mapped expert exchanges. Keep the peer
    // available to layers with no concurrent fill or a split backbone.
    bool shareMixer = prefill && tp &&
                      (!l.backing || tp->splitDense || l.residentSlots < Experts / 2);
    if (shareMixer && n >= 1024 && maxPosition <= SplitIndexRows && !stage && !table)
        first = peerAttention(*tp, w, l, n, maxPosition, s);
    bool peerIndex = shareMixer && !first && pipe.init(tp, w, l, n, maxPosition, s);
    if (peerIndex) pipe.submit(w, 0, n);
    int group = ProjectionRows;
    const bool parallel = maxPosition > (prefill ? SplitIndexRows : ParallelSelectionMin);
    if (!peerIndex && !parallel && prefill && maxPosition > Top && n > ProjectionRows) {
        int tiles = scratch / w.capacity / ProjectionRows;
        if (tiles >= 2) {
            w.scores = reinterpret_cast<unsigned *>(scratchBase);
            group = std::min(8, tiles) * ProjectionRows;
        }
    }
    for (int start = first; start < n; start += ProjectionRows) {
        int count = std::min(n - start, ProjectionRows);
        if (peerIndex) {
            int remote = pipe.peerRows(count);
            if (remote < count)
                IndexPipeline::score<GDP>(w, l.index, maxPosition, start + remote, count - remote, s);
            tp->join(s);
            if (start + count < n) pipe.submit(w, start + count, n);
        } else if (maxPosition > Top && (start - first) % group == 0) {
            int span = std::min(n - start, group);
#ifdef FASTLLM_NANO_SM7X
            int width = lanes.width ? lanes.width : span;
            int blocks = prefill ? 128 : std::min(2048, (maxPosition + 15) / 16);
            if (prefill && maxPosition >= 2 * SplitIndexRows && !lanes.width)
                TiledIndex<1, GDP, true, 4><<<dim3(span, 256), 96, 0, s>>>(w, l.index, start, span);
            else if (width == 1)
                TiledIndex<1, GDP, true><<<dim3(1, blocks, span), 128, 0, s>>>(w, l.index, start, 1, lanes);
            else
                TiledIndex<2, GDP, true><<<dim3((width + 1) / 2, blocks, span / width), 128, 0, s>>>(
                    w, l.index, start, width, lanes);
#else
            if (prefill) {
                int blocks = std::min(256, (maxPosition + 31) / 32);
                PrefillIndex<<<dim3(blocks, indexGroups(span)), 128, 0, s>>>(w, l.index, start, span);
            } else {
                // Eight lanes per key retain the FP32 reduction tree and
                // keep each query in registers across the entire scan.
                int width = lanes.width ? lanes.width : span;
                int blocks = std::min(512, (maxPosition + 15) / 16);
                if (lanes.width == 1 && span >= 16 && maxPosition <= ParallelSelectionMin)
                    blocks = std::min(blocks, 64);
                TiledIndex<1><<<dim3(width, blocks, span / width), 128, 0, s>>>(w, l.index, start, width, lanes);
            }
#endif
            if (prefill && workspaceRows && maxPosition >= 2 * SplitIndexRows)
                selectTiles<true>(w, maxPosition, s, start, span, lanes);
            else if (parallel) selectTiles(w, maxPosition, s, start, span, lanes);
            else SelectPositions<<<dim3(1, 1, span), 256, 0, s>>>(w, start, lanes);
        }
        Layer rowsLayer = l;
        if (table) {
            StageSelected<<<std::min(2048, count * Top / 8), 256, 0, s>>>(w, l, start, count, slots, table);
            ResolveSelected<<<count * Top / 256, 256, 0, s>>>(w.indices + start * Top, count, l.hot, slots, table);
            rowsLayer.cold = w.stage;
        }
        // Keep each lane's verification rows in the same staging pass.
        // Marks refer to global token rows, but the stage is reused per pass.
        int width = lanes.width ? lanes.width : n;
        const bool share = stage && !prefill && width > 1 && width <= StageRows;
        const unsigned *shared = share ? w.scores : nullptr;
        if (share) MarkCold<<<dim3((Top + 255) / 256, n), 256, 0, s>>>(w, l.hot, lanes);
        int step = !stage ? count : share ? StageRows / width * width : StageRows;
        for (int i = 0; i < count; i += step) {
            int rows = std::min(step, count - i);
            if (stage) GatherCold<<<dim3(Top, 1, rows), 2 * Head / 8, 0, s>>>(w, l, start + i, shared, lanes);
            if (prefill) prefillAttentionTile(w, rowsLayer, start + i, rows, s, compact);
            else if (lanes.width == 1 && rows >= 32)
                SharedAttention<AttnHeads, 128><<<dim3(Splits, 1, rows), 128, 0, s>>>(w, l, start + i, lanes, shared);
            else if (lanes.width == 1 && rows >= 16)
                SharedAttention<8, 128><<<dim3(Splits, AttnHeads / 8, rows), 128, 0, s>>>(w, l, start + i, lanes, shared);
            else if (lanes.width && rows >= 4)
                SharedAttention<4><<<dim3(Splits, AttnHeads / 4, rows), SharedThreads, 0, s>>>(w, l, start + i, lanes, shared);
            else AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head, 0, s>>>(w, l, start + i, lanes, shared);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, count), Head, 0, s>>>(w, start, lanes);
    }
    if (first) tp->join(s);
}

} // namespace fastllm::mistral5
