// CUDA Graph runner for Mistral's consolidated NemoChonk Nano preview.
// Architecture: github.com/mistral/Mistral5-NemoChonk-Preview (16916ca).
#include "mtp.cuh"
#include "mtp_sampling.cuh"
#include "selection.cuh"
#include "sparse_down.cuh"
#include "grouped_up.cuh"
#include "nano.h"
#include "replicas.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

namespace fastllm::mistral5 {
// Non-owning lane group. Graph replay never keeps the caller's buffer.
class Lanes {
    const int *ids = nullptr;
    size_t count = 0;
public:
    Lanes() = default;
    Lanes(const int *ids, size_t count) : ids(ids), count(count) {}
    const int *begin() const { return ids; }
    const int *end() const { return count ? ids + count : ids; }
    int operator[](size_t index) const { return ids[index]; }
    bool empty() const { return count == 0; }
    size_t size() const { return count; }
};

__device__ inline int warpMin(int x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

template<bool Shortlist = false>
__global__ void Greedy(Work w, int *choices = nullptr, float *peaks = nullptr, const Candidates *list = nullptr,
                       int common = Common) {
    w.logits += blockIdx.x * Vocab;
    int size = Shortlist ? common + list[blockIdx.x].size : Vocab;
    int t = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = Vocab;
    for (int i = t; i < size; i += blockDim.x) {
        if (w.logits[i] > best) {
            best = w.logits[i];
            id = i;
        }
    }
    __shared__ float maxima[32];
    __shared__ int ids[32];
    float value = warpMax(best);
    int winner = warpMin(best == value ? id : Vocab);
    if (!(t & 31)) {
        maxima[t / 32] = value;
        ids[t / 32] = winner;
    }
    __syncthreads();
    if (t < 32) {
        value = warpMax(maxima[t]);
        winner = warpMin(maxima[t] == value ? ids[t] : Vocab);
        if (!t) {
            if constexpr (Shortlist)
                if (winner >= common && winner < size) winner = list[blockIdx.x].ids[winner - common];
            if (choices) choices[blockIdx.x] = winner;
            else w.tokens[*w.position] = winner;
        }
    }
    if (peaks) {
        __syncthreads();
        float peak = warpMax(maxima[t % 32]), mass = 0.f;
        for (int i = t; i < size; i += blockDim.x) mass += expf(w.logits[i] - peak);
        mass = blockSum(mass);
        if (!t) peaks[blockIdx.x] = 1.f / mass;
    }
}

// The split follows the 14th MoE. Transmit the pending residual update
// unchanged, so the next device uses exactly the same fused WideRead.
constexpr int Boundary = (Streams + 2) * Hidden;
template<bool Pack>
__global__ void PipelineBoundary(Work w, BF *wire) {
    int token = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Work row = w.row(token);
    BF *data = i < Streams * Hidden ? row.residual + i :
               i < (Streams + 1) * Hidden ? row.update + (i - Streams * Hidden) :
               row.extra + (i - (Streams + 1) * Hidden);
    if (Pack) {
        wire[token * Boundary + i] = *data;
        if (!token && !i && w.position) *w.position += gridDim.y;
    } else {
        *data = wire[token * Boundary + i];
    }
}

struct Stream {
    cudaStream_t handle = nullptr;
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

// Only mutable sequence state is replicated. Weights, expert slots and
// temporary projections belong to the same ordered execution stream.
struct Sequence {
    Graph decode[2][3], prefill[2][2]; // [hybrid][attention plan]
    std::vector<Layer> layers;
    Rollback rollback{};
    int length = 0, reused = 0, wideAccepted = 0;
    int *position = nullptr, *tokens = nullptr;
    unsigned char *snapshot = nullptr;
    std::vector<int> prefix;

    int snapshotAt(int count) const {
        return snapshot ? (count - 1) / ProjectionRows * ProjectionRows : 0;
    }
};

struct PrefixStorage {
    unsigned char *data = nullptr;
    bool pinned = false;
    void allocate(size_t bytes) {
        // Bound locked host memory, and keep pageable caching available
        // on systems with a low pinning limit.
        if (bytes <= (512ull << 20)) {
            if (cudaMallocHost(&data, bytes) == cudaSuccess) {
                pinned = true;
                return;
            }
            cudaGetLastError();
        }
        data = new unsigned char[bytes];
    }
    PrefixStorage() = default;
    PrefixStorage(const PrefixStorage &) = delete;
    PrefixStorage &operator=(const PrefixStorage &) = delete;
    ~PrefixStorage() {
        if (pinned) cudaFreeHost(data);
        else delete[] data;
    }
};

struct PrefixRecord {
    std::vector<int> ids;
    unsigned char *data = nullptr;
    size_t bytes = 0;
};

// Compare time per committed token at each concurrency, including proposal
// and rollback. Ignore the first sample for each path (graph construction).
struct BatchCost {
    struct Sample {
        double ms = 0, output = 0;
        int count = 0;
        void observe(double elapsed, int tokens) {
            if (++count == 1) return;
            // Track time and committed tokens with identical weights.
            // Averaging the ratios overprices rounds with few acceptances.
            if (ms) elapsed = std::min(elapsed, 2 * ms);
            double weight = 1. / std::min(count - 1, 20);
            ms += weight * (elapsed - ms);
            output += weight * (tokens - output);
        }
    } path[4];
    unsigned rounds = 0;

    // Choose a cap before sampling. The confidence window can still stop
    // early. Charge discarded proposals to the path that paid for them.
    int choose(int limit, bool single, bool wide = false) {
        if (path[0].count < 3) return 0;
        if (single || wide) {
            // The first few tokens can have atypical acceptance. On wide
            // batches give the estimate time to settle, then retry the
            // costlier path occasionally as the workload changes.
            if (path[1].count < (wide ? 10 : 4)) return limit;
            bool plain = path[0].ms * path[1].output < path[1].ms * path[0].output;
            int period = plain ? (wide ? 24 : 5) : 64;
            bool probe = (path[0].count + path[1].count) % period == 0;
            return plain != probe ? 0 : limit;
        }
        int best = 0;
        for (int i = 1; i <= limit; ++i) {
            if (path[i].count < 4) return i;
            if (path[i].ms * path[best].output < path[best].ms * path[i].output) best = i;
        }
        // Periodically try a different budget as prompt locality changes.
        if (++rounds % 8) return best;
        return (best + 1 + (rounds / 8 - 1) % limit) % (limit + 1);
    }
};

// Packed prefill uses independent spans. A verification plan maps variable
// draft prefixes to contiguous target rows without changing graph bindings.
struct ForwardPass {
    BF *trace = nullptr;
    bool withHead = true;
    Lanes lanes{};
    const PrefillBatch *packed = nullptr;
    size_t first = 0, stop = SIZE_MAX;
    bool draftPrefilled = false;
    int checkpointRows = 0;
    const VerifyPlan *plan = nullptr;
};

struct WorkspaceSize {
    size_t bytes = 0;
    template<class T> T *make(size_t count) {
        bytes += sizeof(T) * count;
        return nullptr;
    }
};

// Every projection has a single owner. Slots only copy these pointers;
// a compact projection replaces its source before any graph is built.
inline void checkWeightLayout(const Layer &l) {
    auto one = [](const BF *plain, const void *packed) {
        return bool(plain) != bool(packed);
    };
    require(one(l.project, l.packedProject.data) && one(l.output, l.out8),
            "expected one mixer weight layout");
    if (l.hasFFN() || l.down || l.down8)
        require(one(l.up, l.up8) && one(l.down, l.down8), "expected one FFN weight layout");
    if (l.splitGDP()) require(one(l.peerKeys, l.packedKeys.data), "duplicate peer GDP weights");
    if (l.splitFFN() || l.peerDown || l.peerDown8)
        require(one(l.peerUp, l.peerUp8) && one(l.peerDown, l.peerDown8), "expected one peer FFN weight layout");
    if (l.pairDown) require(l.records && !l.backing && !l.peerRecords, "W2 requires local expert storage");
}

class Engine {
    std::unique_ptr<TensorParallel> tp;
    int rank = 0;
    int depth = 0;
    Draft draft{};
    Cache draftCache;
    Sampler sampler;
    AdaptiveDraftWindow windows[2][MaxUniformDraftBatch];
    BatchCost costs[2][MaxUniformDraftBatch];
    BatchCost wideCosts[3][MaxDecodeBatch - BatchDraft::SmallLanes];
    DraftStats counters{};
    using BatchKey = std::array<unsigned char, MaxDecodeBatch + 1>;
    std::map<BatchKey, Graph> batchGraphs;
    BF *residualTrace = nullptr;
    static constexpr int VerifyRows = MaxUniformDraftBatch * 4;
#ifdef FASTLLM_NANO_SM7X
    static constexpr int DecodeRows = VerifyRows;
    static constexpr int HeadRows = VerifyRows;
#else
    // Each warp scatters at most 32 independent dot products. Projection
    // tiles share one routing pass and one attention pass for all lanes.
    static constexpr int DecodeRows = 32;
    static constexpr int HeadRows = HeadBounds::Rows;
    static_assert(MaxDecodeBatch <= 2 * DecodeRows);
#endif
    static_assert(3 * MaxUniformDraftBatch <= MaxDecodeBatch);
    static_assert(BatchDraft::maxRows(BatchDraft::RegularLanes) == MaxDecodeBatch);
    static_assert(DecodeRows >= VerifyRows && MaxDecodeBatch <= ProjectionRows);
    // Cold KV and the paused prefill share the tail of the expert buffer.
    int savedRows() const { return hot < capacity ? VerifyRows : MaxDecodeBatch; }
    BF *paused = nullptr;
    int *recentTags = nullptr;
    int recentStride = 0;
    int pausedLane = -1, nextLayer = 0, pausedDone = 0;
    int *batchChoices = nullptr;
    BF *wire = nullptr;
    Connection previous{};
    Engine *second = nullptr;
    Storage gpu;
    Stream stream, prefixCopy;
    Blas blas;
    std::vector<Sequence> sequences;
    std::vector<int> reserved;
    int current = 0;
    std::list<PrefixRecord> saved, unused;
    PrefixStorage prefixArena;
    size_t savedBytes = 0, prefixBudget = 0;
    int prefixRecords = 0;
    BF *poolEnd = nullptr;
    size_t snapshotBytes = 0;
    int active = 0, maxSlots = 0;
    int *liveSpan = nullptr;
    size_t kvBytes = 0, slotBytes = 0;
    Work w{};
    BF *embedding = nullptr;
    VocabHead head{};
    HeadBounds bounds{};
    bool parallelDecode = false;
    Connection final;
    int capacity;
    std::vector<Cache> caches;
    unsigned long long *stats;
    int slots, hot, chunk;
    static constexpr size_t HistoryBytes = Conv * 3 * sizeof(BF);
    static constexpr size_t StateBytes = Heads * V * K * sizeof(float);

    Sequence &sequence() { return sequences[current]; }

    // Graphs keep the original token and state addresses for each lane.
    void select(int id) {
        require(id >= 0 && size_t(id) < sequences.size(), "invalid sequence");
        current = id;
        w.position = sequence().position;
        w.tokens = sequence().tokens;
    }

    Work laneWork(int id, int offset = 0) const {
        Work row = w.row(offset);
        row.tokens = sequences[id].tokens;
        row.position = sequences[id].position;
        return row;
    }

    // Avoid a tiny second projection tile. The wider 80/96-row
    // verification shapes already end in a complete 16/32-row tile.
    template<int Rows = VerifyRows, class Fn>
    void tiles(int n, Fn fn, int limit = Rows) {
        require(limit > 0 && limit <= Rows, "invalid decode tile");
        if constexpr (Rows == DecodeRows && DecodeRows > VerifyRows) {
            if (n > Rows) limit = std::min(limit, n - VerifyRows);
        }
        for (int j = 0; j < n; j += limit) {
            Work row = w.row(j);
            row.logits += j * Vocab;
            int count = std::min(limit, n - j);
            [&]<int... I>(std::integer_sequence<int, I...>) {
                (void)((count == I + 1 && (fn(row, std::integral_constant<int, I + 1>{}), true)) || ...);
            }(std::make_integer_sequence<int, Rows>{});
        }
    }

    // Give a sibling PCIe fill a scheduling point before the large
    // projection occupies every SM during graph replay.
    template<class Launch>
    static void projectGrid(int blocks, bool overlap, Launch launch) {
        int lead = overlap && blocks > 128 ? 128 : 0;
        if (lead) launch(lead, 0);
        launch(blocks - lead, lead * Warps);
    }

    template<bool ShortcutOnly = false>
    void project(Layer l, int n, cudaStream_t s, bool overlap = false) {
        int width = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
        int blocks = (width + (l.gateDown ? Experts + Latent : 0)) / Warps;
        if constexpr (!ShortcutOnly && DecodeRows == 32) {
            if (parallelDecode && l.state && l.project && n >= 32) return wideProject(w, l, n, s);
        }
        tiles<ShortcutOnly ? VerifyRows : DecodeRows>(n, [&]<int count>(Work row, std::integral_constant<int, count>) {
#if FASTLLM_NANO_SM7X == 75
            if constexpr (!ShortcutOnly) {
                if (l.splitGDP()) return tp->project<count>(row, l, s);
            }
#endif
            if constexpr (!ShortcutOnly && count >= PairedBatch) {
                if (count > VerifyRows || parallelDecode) {
                    constexpr int rows = ProjectionTile<count>;
                    if (!l.state)
                        PairedProject<count, true><<<(blocks + rows - 1) / rows, Threads, 0, s>>>(row, l);
                    else if (l.project)
                        PairedProject<count, false><<<blocks / rows, Threads, 0, s>>>(row, l);
                    else
                        PairedProject<count, false, true><<<blocks / rows, Threads, 0, s>>>(row, l);
                    return;
                }
            }
            if constexpr (count <= VerifyRows) {
                projectGrid(blocks, overlap, [&](int grid, int first) {
                    BatchProject<count, ShortcutOnly><<<grid, Threads, 0, s>>>(row, l, first);
                });
            }
        });
    }

    bool fullTiles(int n) const { return parallelDecode && n >= 32 && n % 16 == 0; }

    template<int Dim>
    void output(Layer l, int n, cudaStream_t s) {
        if constexpr (Dim == Heads * V) {
            if (fullTiles(n) && !l.gateDown && l.output) {
                WideOutput<<<Hidden / 32 * (n / 16), 128, 0, s>>>(w, l, n / 16);
                return;
            }
        }
        tiles<DecodeRows>(n, [&](Work row, auto count) {
            int rows = Hidden + (l.gateDown && !l.placement.total ? count * Selected * ExpertDim : 0);
            if constexpr (count >= PairedBatch) {
                if (count > VerifyRows || (rows == Hidden && parallelDecode)) {
                    PairedOutput<count, Dim><<<rows / (ProjectionTile<count> * Warps), Threads, 0, s>>>(row, l);
                    return;
                }
            }
            if constexpr (count <= VerifyRows) OutputAndExperts<Dim, count><<<rows / Warps, Threads, 0, s>>>(row, l);
        });
    }

    void vocabulary(int n, cudaStream_t s, int first = 0, int size = Vocab) {
        static_assert(Common <= Vocab / 2 && Common % Warps == 0);
        const bool split = tp && size == Vocab;
        const int blocks = (split ? Vocab / 2 : size) / Warps;
        tiles(n, [&]<int count>(Work row, std::integral_constant<int, count>) {
            row.input += first * Hidden;
            auto launch = [&](Work part, VocabHead weight, cudaStream_t stream, int stride) {
                if (bounds.delta)
                    SplitVocabulary<count><<<blocks, Threads, 0, stream>>>(part, bounds, stride);
                else if (weight.data)
                    PackedVocabulary<count><<<blocks, Threads, 0, stream>>>(part, weight, stride);
                else
                    BatchVocabulary<count><<<blocks, Threads, 0, stream>>>(part, weight.plain, stride);
            };
            if (split) tp->vocabulary(row, head, count, s, launch);
            else launch(row, head, s, Vocab);
        }, split && !tp->splitDense ? 4 : VerifyRows);
    }

    // Each time step interleaves the lanes. Copy only this lane's rows.
    void transferPrefix(PrefixRecord &rec, bool save) {
        auto s = save && prefixCopy.handle ? prefixCopy.handle : stream.handle;
        size_t n = rec.ids.size() - (depth != 0);
        auto *p = rec.data;
        auto copy = [&](void *live, size_t size) {
            check(cudaMemcpyAsync(save ? p : live, save ? live : p, size, cudaMemcpyDefault, s));
            p += size;
        };
        // Saves start only after the checkpoint stream is complete. On a
        // restore fence once before writing mapped cold rows, not per layer.
        if (!save && n > size_t(hot)) check(cudaStreamSynchronize(s));
        copy(sequence().snapshot, snapshotBytes);
        size_t rows = std::min(n, size_t(hot)), pitch = kvBytes * sequences.size();
        auto *live = reinterpret_cast<unsigned char *>(poolEnd) - (current + 1) * kvBytes - (rows - 1) * pitch;
        check(cudaMemcpy2DAsync(save ? p : live, save ? kvBytes : pitch, save ? live : p,
                                save ? pitch : kvBytes, kvBytes, rows, cudaMemcpyDefault, s));
        p += rows * kvBytes;
        for (auto &l : sequence().layers) if (!l.state) {
            copy(l.index, n * Index * sizeof(BF));
            if (n > size_t(hot)) {
                size_t bytes=(n-hot)*2*Head*sizeof(BF);
                auto *cpu=static_cast<unsigned char *>(gpu.hostAddress(l.cold));
                std::memcpy(save?p:cpu,save?cpu:p,bytes);
                p+=bytes;
            }
        }
        if (depth) {
            auto l = draftLayer(current);
            copy(l.kv - (n - 1) * 2 * Head, n * 2 * Head * sizeof(BF));
            copy(l.index, n * Index * sizeof(BF));
        }
        check(cudaStreamSynchronize(s));
    }

    int match(const std::vector<int> &prefix, const int *ids, int count) const {
        const int follow = depth != 0;
        if (!ids || count <= 0 || prefix.empty() || int(prefix.size()) > count - 1 + follow) return 0;
        return std::equal(prefix.begin(), prefix.end(), ids) ? int(prefix.size()) - follow : 0;
    }

    auto bestHostPrefix(const int *ids, int count, int skip) {
        auto best = saved.end();
        for (auto it = saved.begin(); it != saved.end(); ++it) {
            if (int(it->ids.size()) <= skip + (depth != 0)) continue;
            int hit = match(it->ids, ids, count);
            if (hit > skip) {
                best = it;
                skip = hit;
            }
        }
        return best;
    }

    // Evict to the byte budget before searching for a contiguous gap.
    unsigned char *prefixSpace(size_t bytes) {
        // Search in address order without changing the LRU. Leave a little
        // room for growing conversations if the gap permits it. Padding
        // is fully reclaimable, so it never changes which records fit.
        auto nextAfter = [&](size_t offset) {
            PrefixRecord *next = nullptr;
            for (auto &rec : saved)
                if (rec.data >= prefixArena.data + offset && (!next || rec.data < next->data)) next = &rec;
            return next;
        };
        size_t tail = 0;
        // Short continuations usually fit in the unused end of a slot.
        size_t stride = prefixBudget / std::min(size_t(prefixRecords), prefixBudget / bytes);
        bool compact = false;
        for (;;) {
            auto *next = nextAfter(tail);
            size_t limit = next ? size_t(next->data - prefixArena.data) : prefixBudget;
            if (bytes <= limit - tail) {
                size_t padding = (stride - tail % stride) % stride;
                if (padding <= limit - tail - bytes) tail += padding;
                return prefixArena.data + tail;
            }
            if (!next) {
                // Reclaim padding and holes only up to the first usable gap.
                compact = true;
                tail = 0;
            } else if (compact && tail != limit) {
                auto *dst = prefixArena.data + tail;
                std::memmove(dst, next->data, next->bytes);
                next->data = dst;
                tail += next->bytes;
            } else {
                tail = limit + next->bytes;
            }
        }
    }

    void remember(const int *ids, int saveAt) {
        auto &prefix = sequence().prefix;
        // The last draft KV row depends on the following embedding.
        prefix.assign(ids, ids + saveAt + (depth != 0));
        if (!prefixRecords) return;
        size_t bytes = snapshotBytes + size_t(saveAt) *
                       (kvBytes + kvBytes / 4 + (depth ? CacheRow * sizeof(BF) : 0));
        if (bytes > prefixBudget) return;
        for (auto it = saved.begin(); it != saved.end(); ++it) {
            if (it->ids == prefix) {
                saved.splice(saved.begin(), saved, it);
                return;
            }
        }
        while (unused.empty() || bytes > prefixBudget - savedBytes) {
            auto last = std::prev(saved.end());
            savedBytes -= last->bytes;
            unused.splice(unused.begin(), saved, last);
        }
        auto &rec = unused.front();
        rec.ids.assign(prefix.begin(), prefix.end());
        rec.bytes = bytes;
        rec.data = prefixSpace(bytes);
        transferPrefix(rec, true);
        saved.splice(saved.begin(), unused, unused.begin());
        savedBytes += bytes;
    }

    void transferState(unsigned char *&p, void *live, size_t bytes, bool save) {
        check(cudaMemcpyAsync(save ? p : live, save ? live : p, bytes,
                              cudaMemcpyDeviceToDevice, stream.handle));
        p += bytes;
    }

    void checkpointLayer(unsigned char *&p, const Layer &l, bool save) {
        if (!l.state) return;
        transferState(p, l.state, StateBytes, save);
        transferState(p, l.history, HistoryBytes, save);
    }

    void checkpoint(bool save) {
        auto *p = sequence().snapshot;
        transferState(p, w.position, sizeof(int), save);
        for (const auto &l : sequence().layers) checkpointLayer(p, l, save);
    }
    static constexpr int Threads = 128, Warps = Threads / 32;

    template<int Dim>
    void ffn(Layer l, cudaStream_t s, int n, bool routed = false) {
#if FASTLLM_NANO_SM7X == 75
        if (l.splitFFN()) return tiles(n, [&](Work row, auto count) {
            tp->decodeFFN<Dim, count>(row, l, s);
        });
#endif
        constexpr bool moe = Dim == ExpertDim;
        if (fullTiles(n) && l.up8 && (!moe || routed))
            WideUp<Dim><<<Dim / 16 * (n / 16), 64, 0, s>>>(w, l, n / 16);
        else tiles<DecodeRows>(n, [&](Work row, auto count) {
            int rows = Dim + (moe && !routed && !l.placement.total ? count * Selected * Latent : 0);
            if constexpr (count >= PairedBatch) {
                if (count > VerifyRows || (rows == Dim && parallelDecode)) {
                    PairedUp<count, Dim><<<rows / (ProjectionTile<count> * Warps), Threads, 0, s>>>(row, l);
                    return;
                }
            }
            if constexpr (count <= VerifyRows) SharedAndDown<Dim, count><<<rows / Warps, Threads, 0, s>>>(row, l);
        });
        if (l.placement.total && !tp->staged) tp->waitExperts(s);
        if (routed) blas.side.join(s);
        PrepareDown<false><<<dim3(Dim / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
        constexpr int size = (moe ? 2 : 1) * Hidden / Warps;
        if (fullTiles(n) && l.down8) {
            WideFinish<Dim><<<size / 4 * (n / 16), 64, 0, s>>>(w, l, n / 16);
            return;
        }
        tiles<DecodeRows>(n, [&](Work row, auto count) {
            if constexpr (count >= PairedBatch) {
                if (count > VerifyRows || parallelDecode) {
                    PairedFinish<count, Dim><<<size / ProjectionTile<count>, Threads, 0, s>>>(row, l);
                    return;
                }
            }
            if constexpr (count <= VerifyRows) BatchFinish<count><<<size, Threads, 0, s>>>(row, l);
        });
    }

    Layer draftLayer(int id) const {
        Layer l = draft.layer;
        l.kv += size_t(id) * capacity * 2 * Head;
        l.index += size_t(id) * capacity * Index;
        return l;
    }

    // Only rows with a known next embedding enter draft KV.
    void draftPrefill(int n, const BF *hidden, int tail = 0) {
        Layer l = draftLayer(current);
        Work d = w;
        auto s = stream.handle;
        DraftInput<<<dim3(2, 1, n), 768, 0, s>>>(w, draft, embedding, hidden, nullptr, tail);
        projectHistory(n);
        d.position = draft.position;
        DraftCachePosition<<<1, 1, 0, s>>>(d.position, w.position, n + tail);
        cacheDraft(d, l, n, s);
    }

    void projectHistory(int n) {
        auto l = draft.layer;
        auto s = stream.handle;
        blas.gemm(n, Hidden, 2 * Hidden, draft.linear, w.shortcut, w.residual);
        DraftNorm<0><<<dim3(1, 1, n), 768, 0, s>>>(w, l, l.mixer.norm);
        blas.gemm(n, Head * 2, Hidden, l.project + Queries * Hidden, w.input,
                  w.projected + Queries, Hidden, GDP);
        blas.gemm(n, Index, Hidden, l.project + (QKV + 4 * Index) * Hidden, w.shortcut + Hidden,
                  w.projected + QKV + 4 * Index, 2 * Hidden, GDP);
    }

    template<bool KeysOnly>
    void projectDraft(int batch) {
        auto s = stream.handle;
        auto l = draft.layer;
        constexpr int limit = KeysOnly ? VerifyRows : DecodeRows;
        const bool wide = !KeysOnly && batch > BatchDraft::SmallLanes;
        tiles<limit>(batch, [&](Work row, auto count) {
            // DraftLinear writes one stream per row. Keep later tiles
            // contiguous for DraftNorm, which sees the full draft batch.
            row.residual = w.residual + (row.input - w.input);
            if constexpr (count >= PairedBatch)
                PairedDraft<count><<<Hidden / (2 * Warps), Threads, 0, s>>>(row, draft.linear);
            else
                DraftLinear<count><<<Hidden / Warps, Threads, 0, s>>>(row, draft.linear);
            DraftNorm<0, KeysOnly><<<dim3(1, 1, count), 768, 0, s>>>(row, l, l.mixer.norm);
            if constexpr (KeysOnly)
                DraftKeys<count><<<(2 * Head + Index) / Warps, Threads, 0, s>>>(row, l.project);
            else if constexpr (count <= MaxUniformDraftBatch)
                BatchProject<count><<<(Sparse + Experts + Latent) / Warps, Threads, 0, s>>>(row, l);
        }, (wide || (KeysOnly && batch >= PairedBatch)) ? limit : MaxUniformDraftBatch);
        if (wide) project(l, batch, s);
    }

    LaneData laneData(Lanes lanes) {
        LaneData data{};
        for (int j = 0; j < int(lanes.size()); ++j) {
            int id = lanes[j];
            data.rows[j] = {sequences[id].tokens, sequences[id].position, depth ? draft.hidden + id * Hidden : nullptr};
        }
        return data;
    }

    void pairedExperts(Layer l, int n, cudaStream_t s, bool singleVerify = false) {
        const int count = n * Selected;
        UpJobs<<<1, upThreads(count), 0, s>>>(w, count, l.expertStride);
        if (n >= 24) {
            constexpr int group = 32;
            GroupedUp<group><<<dim3(ExpertDim / 32 * group, 64 / group), 128, 0, s>>>(w, l.records);
        } else {
            const int jobs = std::min(count, singleVerify ? 6 : 12);
            GroupedUp<><<<dim3(ExpertDim / 16, jobs), 128, 0, s>>>(w, l.records);
        }
        // W2 skips zeros independently per route. Smaller tiles keep enough
        // blocks in flight as requests drain.
        if (n < 4 || singleVerify)
            SparseDown<4><<<dim3(Latent / 128, count), 512, 0, s>>>(w, l.records, l.expertStride);
        else
            SparseDown<8><<<dim3(Latent / 256, count), 512, 0, s>>>(w, l.records, l.expertStride);
    }

    // Commit one shifted KV row per lane so that a shrinking batch
    // can resume speculation without recomputing its draft history.
    void advanceDraft(Lanes lanes) {
        auto s = stream.handle;
        int n = int(lanes.size());
        if (n >= PairedBatch) {
            DraftInput<<<dim3(2, 1, n), 768, 0, s>>>(w, draft, embedding, nullptr, nullptr, 0, laneData(lanes));
            projectDraft<true>(n);
            AttentionBatch spans{};
            spans.width = 1;
            for (int j = 0; j < n; ++j) {
                auto l = draftLayer(lanes[j]);
                spans.spans[j] = {sequences[lanes[j]].position, l.index, l.kv};
            }
            cacheDraft(w, draft.layer, n, s, spans);
            return;
        }
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, draft.hidden + id * Hidden);
        }
        projectDraft<true>(n);
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            Work row = laneWork(id, j);
            DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, row.position, 1);
            row.position = draft.position + j;
            cacheDraft(row, draftLayer(id), 1, s);
        }
    }

    // Save only the rows that Decode can overwrite. The remaining rows
    // stay in place. No intermediate rounding or change of GEMM shape.
    void preserve(bool save) {
        BF *ptr = paused;
        auto transfer = [&](BF *data, int streams) {
            int count = savedRows() * streams * Hidden;
            check(cudaMemcpyAsync(save ? ptr : data, save ? data : ptr,
                                  count * sizeof(BF), cudaMemcpyDeviceToDevice, stream.handle));
            ptr += count;
        };
        transfer(w.residual, Streams);
        transfer(w.update, 1);
        transfer(w.extra, 1);
    }

    // High-capacity sessions keep a single, fixed-pitch GDP allocation.
    // Small batches stream fewer bytes in packed form. Base the choice
    // on active requests so draft acceptance cannot toggle the layout.
    std::vector<PackedRows::Row *> projectIndex;
    bool packedInput = false;

    bool packInput(int n, Lanes lanes) const {
        return !projectIndex.empty() && (n == 1 || (!lanes.empty() && lanes.size() <= 16));
    }

    void prepareInput(int n, Lanes lanes) {
        bool pack = packInput(n, lanes);
        if (pack == packedInput) return;
        constexpr int threads = PackedRows::Blocks * 32;
        for (size_t i = 0; i < projectIndex.size(); ++i) {
            auto *rows = projectIndex[i];
            if (!rows) continue;
            BF *matrix = sequence().layers[i].project;
            auto *data = reinterpret_cast<unsigned *>(matrix);
            if (pack) PackVocab<true><<<GDP, threads, 0, stream.handle>>>(
                reinterpret_cast<const unsigned short *>(matrix), rows, data);
            else ExpandRows<true><<<GDP, threads, 0, stream.handle>>>({nullptr, rows, data}, 0, matrix);
        }
        check(cudaGetLastError());
        packedInput = pack;
    }

    void replay(Graph &graph, int n, Lanes lanes = {}) {
        prepareInput(n, lanes);
        check(cudaGraphLaunch(graph.executable, stream.handle));
    }

    void body(int n, int end, ForwardPass pass = {}, bool deferSelection = false) {
        prepareInput(n, pass.lanes);
        recordBody(n, end, pass, deferSelection);
    }

    // Capture binds pointers for the requested shape without executing
    // a format change. Both replay and uncaptured execution do that first.
    void recordBody(int n, int end, ForwardPass pass, bool deferSelection) {
        auto [trace, withHead, lanes, packed, first, stop, draftPrefilled, split, plan] = pass;
        const bool batched = !lanes.empty();
        const bool decode = batched || n == 1;
        dim3 rows(1, 1, n);
        cudaStream_t s = stream.handle;
        Connection prev = previous;
        const auto &layers = sequence().layers;
        auto *snapshot = sequence().snapshot;
        if (split) {
            DraftPosition<<<1, 1, 0, s>>>(reinterpret_cast<int *>(snapshot), end - n + split);
            snapshot += sizeof(int);
        }
        int stateIndex = 0;
        int batch = batched ? int(lanes.size()) : 1;
        const int pitch = BatchDraft::pitch(batch, depth);
        int width = plan ? 1 + std::min(depth, BatchDraft::maxDepth(batch)) : n / batch;
        const bool verify = batched && width > 1;
        const bool readLanes = batched && ((!verify && n >= PairedBatch) ||
                                          (plan && batch > BatchDraft::SmallLanes));
        const LaneData inputs = readLanes ? laneData(lanes) : LaneData{};
        // A prefill, including a resumed slice, can overwrite any lane's
        // borrowed rows. Keep tags outside the workspace so partial and
        // cancelled passes cannot expose stale data to the next graph.
        if (recentTags && !decode)
            check(cudaMemsetAsync(recentTags, 0, recentStride * sequences.size() * sizeof(int), s));
        if (batched && depth && !verify && !draftPrefilled) advanceDraft(lanes);
        const BF *lastResidual = trace ? w.residual + (n - 1) * Streams * Hidden : nullptr;
        bool extra = rank == 2;
        if (rank == 2) PipelineBoundary<false><<<dim3(Boundary / 256, n), 256, 0, s>>>(w, wire);
        if (first) {
            const auto &l = layers[first - 1];
            prev = l.hasFFN() ? l.ffn : l.mixer;
            extra = l.gateDown != nullptr;
            preserve(false);
        }
        for (size_t i = first; i < layers.size(); ++i) {
            if (i == stop) {
                preserve(true);
                return;
            }
            const auto &l = layers[i];
            bool moe = l.gateDown != nullptr;
            if (i == 0 && packed) {
                for (int j = 0; j < packed->size; ++j) {
                    const auto &span = packed->spans[j];
                    WideRead<true, false, false><<<dim3(1, 1, span.count), 768, 0, s>>>(
                        span.view(w), prev, l.mixer, l.shortcut, embedding, nullptr, nullptr, false);
                }
            } else if (i == 0 && readLanes) {
                WideRead<true, false, false><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    embedding, nullptr, nullptr, false, plan, 0, inputs);
            } else if (i == 0 && batched && rank != 2) {
                for (int j = 0; j < batch; ++j) {
                    Work row = laneWork(lanes[j], plan ? 0 : j * width);
                    WideRead<true, false, false><<<dim3(1, 1, width), 768, 0, s>>>(row, prev, l.mixer, l.shortcut,
                        embedding, nullptr, nullptr, false, plan, j);
                }
            } else if (i == 0 && rank != 2) {
                WideRead<true, false, false><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    embedding, nullptr, nullptr, false);
            } else if (l.state) {
                WideRead<false, false, false><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    nullptr, nullptr, nullptr, extra);
            } else {
                WideRead<false, true, true><<<rows, 768, 0, s>>>(w, prev, l.mixer, l.shortcut,
                    nullptr, l.indexQNorm, l.indexQBias, extra);
            }
            if (trace && i) check(cudaMemcpyAsync(trace + (i-1) * Streams * Hidden, lastResidual,
                Streams * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
            const bool fill = l.backing && active < Experts;
            const bool asyncExperts = decode && l.placement.total && !tp->staged;
            int usable = Experts;
            if (fill) {
                usable = caches[i].view.slots;
                if (!blas.streamExperts() || liveSpan) usable = std::min(slots, usable);
            }
            const bool localFill = decode && fill && blas.streamExperts();
            const bool syncFill = fill && !asyncExperts && !localFill;
            const bool parallel = decode && moe && parallelDecode;
            const bool singleVerify = verify && batch == 1;
            const bool sideRouter = singleVerify || n >= 16;
            const bool separateExperts = parallel || localFill;
            bool routed = false;
            Layer mixer = l;
            if (l.state && packInput(n, lanes)) {
                mixer.packedProject = {nullptr, projectIndex[i], reinterpret_cast<const unsigned *>(l.project)};
                mixer.project = nullptr;
            }
            // The shortcut is independent of the mixer. Group identical
            // expert IDs across the active rows and run both projections
            // alongside attention, output and the shared up projection.
            // PrepareDown is the first consumer on the main stream.
            auto residentExperts = [&] {
                blas.side.fork(s, [&](cudaStream_t stream) {
                    Placement local{0, 0, 0, l.expertStride};
                    if (sideRouter) Router<<<n, Experts, 0, stream>>>(w, l);
                    if (l.pairDown) pairedExperts(l, n, stream, singleVerify);
                    else decodeExperts<false>(w, l.records, local, n, stream, singleVerify);
                });
            };
            if (asyncExperts || localFill) {
                project<true>(l, n, s);
                Router<<<n, Experts, 0, s>>>(w, l);
                if (localFill) {
                    // Only PrepareDown consumes routed outputs. Let the mixer,
                    // output projection and shared up run during PCIe traffic.
                    caches[i].plan(l, w.routes, Selected * n, s);
                    blas.side.fork(s, [&](cudaStream_t stream) {
                        caches[i].fill(l, dim3(6), stream);
                        Placement local{0, 0, 0, l.expertStride};
                        decodeExperts<false>(w, l.records, local, n, stream);
                    });
                } else caches[i].startDecode(w, l, n, fill, s);
                mixer.gateDown = nullptr;
                mixer.routerBias = nullptr;
            }
            int routes = mixer.gateDown ? Experts + Latent : 0;
            int outRows = Hidden + (moe && !tp && !separateExperts ? Selected * ExpertDim : 0);
            if (batched) {
                project(mixer, n, s, localFill);
                if (parallel) {
                    if (!sideRouter) Router<<<n, Experts, 0, s>>>(w, l);
                    residentExperts();
                    mixer.gateDown = nullptr;
                    mixer.routerBias = nullptr;
                    routes = 0;
                }
                if (l.state) {
                    DecodeState lanesState{};
                    lanesState.pitch = Recurrent * pitch;
                    lanesState.plan = plan;
                    for (int j = 0; j < batch; ++j) {
                        const auto &layer = sequences[lanes[j]].layers[i];
                        lanesState.history[j] = layer.history;
                        lanesState.state[j] = layer.state;
                    }
                    int offset = stateIndex++ * pitch;
                    Convolve<<<dim3((Conv + 255) / 256, 1, batch), 256, 0, s>>>(w, l, width, lanesState,
                        verify ? draft.histories + offset * Conv * 3 : nullptr);
                    if (verify) {
                        if (routes) Router<<<n, Experts, 0, s>>>(w, l);
                        auto saved = draft.states + offset * Heads * V * K;
                        if (batch > BatchDraft::SmallLanes) {
                            // Enough independent heads to normalize locally and
                            // keep the state in registers across both tokens.
                            DeltaProduct<true, false><<<dim3(Heads, 1, batch), Experts, 0, s>>>(w, l, width, lanesState, saved);
                        } else {
                            DeltaProduct<true><<<dim3(Heads, V / RowsPerBlock, batch), RowsPerBlock * 32, 0, s>>>(
                                w, l, width, lanesState, saved);
                            NormalizeHeads<<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
                        }
                    } else {
                        DeltaProduct<false><<<dim3(Heads + int(routes != 0), 1, batch), Experts, 0, s>>>(w, l, 1, lanesState);
                    }
                } else if (batch > 1) {
                    AttentionBatch group{};
                    group.width = plan ? 1 : width;
                    group.plan = plan;
                    for (int j = 0; j < batch; ++j) {
                        auto &seq = sequences[lanes[j]];
                        auto &layer = seq.layers[i];
                        group.spans[j] = {seq.position, layer.index, layer.kv, layer.cold, layer.recent};
                    }
                    sparseAttention(w, mixer, n, end, s, false, group);
                } else {
                    Layer lane = sequences[lanes[0]].layers[i];
                    lane.routerBias = mixer.routerBias;
                    sparseAttention(laneWork(lanes[0]), lane, width, end, s);
                }
                if (syncFill) caches[i].ensure(l, w.routes, Selected * n, s);
                if (l.state) output<Heads * V>(separateExperts ? mixer : l, n, s);
                else output<Queries>(separateExperts ? mixer : l, n, s);
            } else if (!decode) {
                if (fill && blas.streamExperts() && !packed) {
                    size_t space = size_t(blas.capacity - n) * Selected * ExpertDim * sizeof(BF);
                    size_t need = l.state ? size_t(n) * Heads * sizeof(GdpInputs) :
                                  size_t(ProjectionRows) * Top * 2 * Head * sizeof(BF);
#if FASTLLM_NANO_SM7X == 75
                    if (l.state && blas.capacity == MaxPrefill) need = 0; // MatrixEngine scratch
#endif
                    if (space >= need) {
                        if (split) {
                            prefillShortcut(blas, w, l, split, s, nullptr);
                            prefillShortcut(blas, w.row(split), l, n - split, s, nullptr);
                        } else prefillShortcut(blas, w, l, n, s, nullptr);
                        Router<<<n, Experts, 0, s>>>(w, l);
                        blas.experts.fork(s, [&](cudaStream_t stream) {
                            streamedExperts(blas, w, l, n, stream, caches[i], usable, true);
                        });
                        mixer.gateDown = nullptr;
                        mixer.routerBias = nullptr;
                        routed = true;
                    }
                }
                if (split) {
                    // Save each recurrent layer before its tail runs. Only the
                    // expert pass crosses the boundary, so the projections
                    // keep their original shapes and the same prefix is reusable.
                    prefillMixer(blas, w, mixer, split, end - n + split, s, nullptr, 0, nullptr, routed ? n : 0);
                    checkpointLayer(snapshot, l, true);
                    Work tail = w.row(split);
                    tail.position = reinterpret_cast<int *>(sequence().snapshot);
                    tail.expertUp = w.expertUp;
                    tail.sharedUp = w.sharedUp;
                    tail.projected = w.projected;
                    prefillMixer(blas, tail, mixer, n - split, end, s, nullptr, 0, nullptr, routed ? n : 0);
                } else if (moe && caches[i].canPipeline(l, n)) {
                    // Routing uses only the pre-mixer shortcut. Run the peer's
                    // resident experts alongside the mixer, even on pinned layers.
                    prefillShortcut(blas, w, l, n, s, packed);
                    Router<<<n, Experts, 0, s>>>(w, l);
                    mixer.gateDown = nullptr;
                    mixer.routerBias = nullptr;
                    caches[i].pipeline(w, l, n, s, [&] {
                        prefillMixer(blas, w, mixer, n, end, s, packed, int(i), tp.get());
                    });
                } else prefillMixer(blas, w, mixer, n, end, s, packed, int(i), tp.get(), routed ? n : 0);
            } else if (l.state) {
#if FASTLLM_NANO_SM7X == 75
                if (l.splitGDP()) {
                    tp->project<1>(w, mixer, s);
                    DecodeState state{};
                    state.history[0] = l.history;
                    Convolve<<<(Conv + 255) / 256, 256, 0, s>>>(w, l, 1, state, nullptr);
                } else
#endif
                projectGrid((GDP + routes) / Warps, localFill, [&](int grid, int first) {
                    Project<true><<<grid, Threads, 0, s>>>(w, mixer, first);
                });
                DeltaProduct<false><<<Heads + int(routes != 0), Experts, 0, s>>>(w, l, 1);
                if (parallel) residentExperts();
                if (syncFill) caches[i].ensure(l, w.routes, Selected, s);
                OutputAndExperts<Heads * V><<<outRows / Warps, Threads, 0, s>>>(w, l);
            } else {
                Project<false><<<(Sparse + routes) / Warps, Threads, 0, s>>>(w, l);
                if (parallel) {
                    Router<<<1, Experts, 0, s>>>(w, l);
                    residentExperts();
                    mixer.routerBias = nullptr;
                }
                sparseAttention(w, mixer, 1, end, s);
                if (syncFill) caches[i].ensure(l, w.routes, Selected, s);
                OutputAndExperts<Queries><<<outRows / Warps, Threads, 0, s>>>(w, l);
            }
            if (decode && tp && moe && !asyncExperts)
                tp->experts<false>(w, l, n, Selected * n, s);
            if (l.hasFFN()) {
                WideRead<false, true, false><<<rows, 768, 0, s>>>(w, l.mixer, l.ffn, {}, nullptr, nullptr, nullptr, false);
                if (!decode)
                    prefillFFN(blas, w, l, n, s, caches[i], usable, tp.get(), packed, split, routed);
                else if (moe) ffn<ExpertDim>(l, s, n, separateExperts);
                else ffn<DenseDim>(l, s, n);
            }
            prev = l.hasFFN() ? l.ffn : l.mixer;
            extra = moe;
        }
        if (rank == 1) {
            // A multi-request step commits each lane only after the peer's
            // vocabulary projection, when the chosen tokens are available.
            Work boundary = w;
            if (batched) boundary.position = nullptr;
            PipelineBoundary<true><<<dim3(Boundary / 256, n), 256, 0, s>>>(boundary, wire);
            check(cudaGetLastError());
            return;
        }
        auto finish = [&](Work row, int count, int lane = 0) {
            WideRead<false, false, false><<<dim3(1, 1, count), 768, 0, s>>>(
                row, prev, final, {}, nullptr, nullptr, nullptr, extra, plan, lane, inputs);
        };
        if (packed) {
            for (int j = 0; j < packed->size; ++j) {
                const auto &span = packed->spans[j];
                finish(span.view(w), span.count);
            }
            return;
        }
        if (batched && !readLanes) {
            for (int j = 0; j < batch; ++j) finish(laneWork(lanes[j], plan ? 0 : j * width), width, j);
        } else finish(w, n);
        if (trace) check(cudaMemcpyAsync(trace + (layers.size()-1) * Streams * Hidden, lastResidual,
            Streams * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
        if (deferSelection) return;
        if (batched || withHead) selectTokens(n, lanes, 0);
        else if (depth) {
            if (split) draftPrefill(split, w.input, n - split);
            draftPrefill(n - split, w.input + split * Hidden);
        }
        check(cudaGetLastError());
    }

    // A single decode graph serves logit export, sampling and greedy calls.
    // Choose the head after replay. Zero requests the full vocabulary.
    static int requiredTopK(const Sampling *params, int n) {
        int k = 1;
        if (params) for (int i = 0; i < n; ++i) {
            if (params[i].temperature == 0) continue;
            if (params[i].topK <= 0 || params[i].topK > HeadBounds::MaxK) return 0;
            k = std::max(k, params[i].topK);
        }
        return k;
    }

    void boundedHead(int n, int k) {
        tiles<HeadRows>(n, [&]<int count>(Work row, std::integral_constant<int, count>) {
            boundedScores<count>(row, bounds, k, stream.handle);
        });
    }

    void selectTokens(int n, Lanes lanes, int k) {
        auto s = stream.handle;
        if (k) boundedHead(n, k);
        else if (lanes.empty()) vocabulary(1, s, n - 1);
        else vocabulary(n, s);
        if (!lanes.empty()) {
            bool verify = n > int(lanes.size());
            Greedy<<<n, 1024, 0, s>>>(w, verify ? draft.choices : batchChoices);
            if (!verify && n >= PairedBatch) {
                StoreLanes<<<n, 256, 0, s>>>(w, batchChoices, laneData(lanes));
            } else if (!verify) {
                for (int j = 0; j < n; ++j) {
                    int id = lanes[j];
                    if (depth) check(cudaMemcpyAsync(draft.hidden + id * Hidden, w.input + j * Hidden,
                                                    Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                    SaveToken<<<1, 1, 0, s>>>(sequences[id].position, sequences[id].tokens, batchChoices + j);
                }
            }
        } else {
            Greedy<<<1, 1024, 0, s>>>(w);
            if (depth) {
                check(cudaMemcpyAsync(draft.hidden + current * Hidden, w.input + (n - 1) * Hidden,
                                      Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                if (n > 1) draftPrefill(n - 1, w.input, 1);
            }
        }
        check(cudaGetLastError());
    }

    void capture(Graph &graph, int end, int n, Lanes lanes = {}, const VerifyPlan *plan = nullptr) {
#if CUDART_VERSION >= 12080
        // cuBLASLt cannot create plans during capture. An uncached full
        // chunk would otherwise choose different math on its first replay.
        if (n > 1 && lanes.empty() && blas.input8) {
            blas.denseMatrices(sequences.front().layers, [&](unsigned char *p, const BF *, int rows, int k) {
                if (p) lt::GetPlan(blas.lt, n, rows, k, p + rows * k, blas.input8 + n * k, false);
            });
        }
#endif
        captureGraph(stream.handle, &graph.executable, [&] {
            recordBody(n, end, {.withHead = n == 1, .lanes = lanes, .plan = plan}, bounds.codes && (n == 1 || !lanes.empty()));
        });
    }

    // Measure the two schedules before capturing the session graphs. Keep
    // all writes in idle prefill scratch, including simulated misses.
    // No cache mapping, host weight, hit counter or sequence state changes.
    void tuneDecode() {
        constexpr int rows = 4, routes = rows * Selected, misses = routes / 5;
        if (!tp || tp->staged || slots < routes || slots == Experts ||
            std::min(4, int(sequences.size())) * (depth + 1) < rows ||
            size_t(chunk - rows) * Selected * ExpertDim * sizeof(BF) < routes / 2 * ExpertBytes) return;
        auto s = stream.handle;
        for (size_t i = 0; i < caches.size(); ++i) {
            Layer l = sequence().layers[i];
            if (!l.backing || Experts - l.residentSlots < misses) continue;
            const Cache &cache = caches[i];
            l.placement = {routes / 2, routes};
            l.residentSlots = 0;
            l.gateDown = nullptr;
            auto scratch = [](Work row, cudaStream_t lane) {
                auto *base = row.expertUp + rows * Selected * ExpertDim;
                check(cudaMemsetAsync(base, 0, routes / 2 * ExpertBytes, lane));
                return reinterpret_cast<Expert *>(base);
            };
            l.records = scratch(w, s);
            {
                DeviceGuard guard(tp->peer);
                l.peerRecords = scratch(tp->work, tp->stream);
                check(cudaStreamSynchronize(tp->stream));
            }
            int ids[routes];
            for (int j = 0; j < routes; ++j) ids[j] = j;
            check(cudaMemcpy(w.routes, ids, sizeof(ids), cudaMemcpyHostToDevice));
            check(cudaMemcpy(cache.missing, ids, misses * sizeof(int), cudaMemcpyHostToDevice));
            check(cudaMemcpy(cache.dest, ids, misses * sizeof(int), cudaMemcpyHostToDevice));
            check(cudaMemsetAsync(cache.count, 0, sizeof(int), s));
            check(cudaMemsetAsync(w.latent, 0, rows * Latent * sizeof(BF), s));
            check(cudaMemsetAsync(w.input, 0, rows * Hidden * sizeof(BF), s));
            if (!l.state) {
                check(cudaMemsetAsync(w.indexQ, 0, rows * Hidden * sizeof(BF), s));
                check(cudaMemsetAsync(w.shortcut, 0, rows * 2 * Hidden * sizeof(BF), s));
            }
            Graph plans[2];
            double total[2]{};
            for (int j = 0; j < 2; ++j) {
                captureGraph(s, &plans[j].executable, [&] {
                    cache.dispatch(w, l, rows, true, j != 0, s);
                    project(l, rows, s);
                    tp->waitExperts(s);
                });
                check(cudaGraphLaunch(plans[j].executable, s));
            }
            check(cudaStreamSynchronize(s));
            // Measure both a hot tile and a burst of mapped reads. A
            // single isolated transfer overestimates useful overlap.
            for (int count : {0, misses}) {
                check(cudaMemcpy(cache.count, &count, sizeof(int), cudaMemcpyHostToDevice));
                double best[2] = {1e30, 1e30};
                for (int r = 0; r < 6; ++r) {
                    int j = r % 2;
                    double start = nowMs();
                    for (int k = 0; k < 4; ++k) check(cudaGraphLaunch(plans[j].executable, s));
                    check(cudaStreamSynchronize(s));
                    best[j] = std::min(best[j], nowMs() - start);
                }
                for (int j = 0; j < 2; ++j) total[j] += best[j];
            }
            // Keep one grouped pass unless overlap wins beyond timing noise.
            tp->overlapDecode = total[1] < .95 * total[0];
            break;
        }
    }

    void reserveContext(int end, int lane = -1) {
        if (!liveSpan) return;
        reserved[lane < 0 ? current : lane] = end;
        // Only lend complete, unused time steps across ALL lanes. The high
        // water mark also covers pending writes and saved device prefixes.
        int used = *std::max_element(reserved.begin(), reserved.end());
        int next = slots + int(std::max(0, hot - used) * kvBytes * sequences.size() / slotBytes);
        next = std::min(next, maxSlots);
        if (next == active) return;
        auto s = stream.handle;
        // All layers and captured graphs share one active slot count.
        SetSpan<<<1, 1, 0, s>>>(liveSpan, next);
        if (next < active || next == Experts) {
            const auto &layers = sequence().layers;
            for (size_t i = 0; i < layers.size(); ++i)
                if (layers[i].backing) caches[i].resize(layers[i], next, s);
        }
        active = next;
    }

    void reset() {
        check(cudaMemsetAsync(w.position, 0, sizeof(int), stream.handle));
        for (const auto &l : sequence().layers) {
            if (l.state) {
                check(cudaMemsetAsync(l.history, 0, Conv * 3 * sizeof(BF), stream.handle));
                check(cudaMemsetAsync(l.state, 0, Heads * V * K * sizeof(float), stream.handle));
            }
        }
        // KV positions beyond the new prefix are never read.
    }

public:
    const int device;
    std::mutex lock;
    const std::string directory;
    std::shared_ptr<Vision> vision;

    const void *encode(const float *pixels, int width, int height, int offset, int total) {
        std::lock_guard<std::mutex> guard(lock);
        require(total > 0 && total <= capacity, "image features exceed the context length");
        return encodeImage(vision, directory, device, pixels, width, height, offset, total);
    }

    Engine(const Config &kv,int dev,int stage,int replicaFd)
        : capacity(kv.maxTokens), slots(kv.slots), hot(kv.residentTokens ? kv.residentTokens : capacity), device(dev),
          directory(kv.directory) {
        const int batch=kv.batch, records=kv.records, mtp=kv.mtp, tensorPeer=kv.tensor;
        size_t budget = kv.budget;
        const bool savePrefix=kv.prefix;
        size_t freeBytes, totalBytes;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        require(slots >= Selected && slots <= Experts, "expert slots must be in [10,512]");
        require(capacity > 0 && capacity <= 1048576, "context must be in [1, 1048576]");
        require(batch > 0 && batch <= 128 && records >= 0, "invalid concurrency or cache limit");
        require(hot > 0 && hot <= capacity, "invalid resident KV length");
        require(size_t(capacity - hot) * batch * KvRowBytes <= kv.hostBytes,
                "KVMem host budget cannot hold all cold rows");
        require(kv.prefillTokens >= ProjectionRows && kv.prefillTokens <= MaxPrefill &&
                kv.prefillTokens % ProjectionRows == 0, "invalid prefill_tokens");
        sequences.resize(batch);
        reserved.resize(batch);
        rank = stage;
        if (tensorPeer >= 0) {
            require(!rank && tensorPeer != device, "TP requires distinct devices and no pipeline parallelism");
            tp = std::make_unique<TensorParallel>(device, tensorPeer, kv.backend);
        }
        require(mtp >= 0 && mtp <= 3 && !(mtp && rank), "MTP supports depth 1-3 without pipeline parallelism");
        depth = mtp;
        prefixBudget = rank ? kv.prefixBytes/2 : kv.prefixBytes;
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device));
        checkExpertTarget(prop.major * 10 + prop.minor);
        check(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking));
        stats = gpu.make<unsigned long long>(2);
        check(cudaMemset(stats, 0, 2 * sizeof(unsigned long long)));
        Checkpoint ckpt(gpu, kv.directory, tensorPeer, kv.readers,
                        prop.hostRegisterSupported && prop.canMapHostMemory);
        sampler.init(gpu, depth, batch);
        // Pipeline stages must agree on the boundary shape.
        chunk = (rank && budget) || kv.slots < Experts ? ProjectionRows :
                std::clamp(capacity / ProjectionRows * ProjectionRows, ProjectionRows, kv.prefillTokens);
        if (tp) tp->init(ckpt, budget, gpu);
        if (rank != 1) {
            head = ckpt.vocabShard(gpu, tp ? 0 : -1);
            final = {ckpt.bf("wide_residual_readout.read_logit", Streams), ckpt.bf("norm.weight", Hidden)};
        }
        // A stage which cannot fit even its experts will stream them.
        // Leave the embedding mapped in this case, just like split TP.
        const auto stagePattern = rank == 1 ? Pattern.substr(0, 36) :
                                  rank == 2 ? Pattern.substr(36) : Pattern;
        size_t expertBytes = std::count(stagePattern.begin(), stagePattern.end(), 'E') * Experts * ExpertBytes;
        size_t limitBytes = budget ? std::min(budget, freeBytes) : freeBytes;
        const bool constrained = !rank && replicaFd < 0 && kv.slots == Experts && expertBytes >= limitBytes;
        int draftLanes = 0;
        if (depth) {
            // A hybrid proposal touches at most six top-k sets. Keep the next
            // power-of-two working set and give the rest to the main model.
            constexpr int draftWorkingSet = Experts / 8;
            static_assert(draftWorkingSet >= BatchDraft::SmallLanes * Selected);
            int draftSlots = !tp && constrained ? draftWorkingSet : Experts;
            draftLanes = draft.load(ckpt, gpu, capacity, batch, depth, draftSlots);
            if (draftSlots < Experts) draftCache.init(gpu, draftSlots, stats, draftSlots, nullptr);
        }
        if (rank != 2) ckpt.loadEmbedding(replicaFd < 0 && expertBytes >= limitBytes);
        if (rank == 2) previous = ckpt.boundary(34);
        auto &layers = sequence().layers;
        std::vector<int> source;
        size_t moeLayers = 0, recurrent = 0;
        for (int i = 0; i < int(Pattern.size()); ++i) {
            if ((rank == 1 && i >= 36) || (rank == 2 && i < 36)) continue;
            if (Pattern[i] != 'M' && Pattern[i] != '*') continue;
            source.push_back(i);
            layers.push_back(ckpt.load(i, capacity, hot, rank ? SparseLayers / 2 : SparseLayers));
            moeLayers += layers.back().gateDown != nullptr;
            recurrent += layers.back().state != nullptr;
        }
        // A large peer can absorb the deficit. On small devices with a
        // split backbone, keep packed reads on both ranks for bandwidth.
        const size_t peerLimit = !tp ? 0 : budget ? std::min(budget, tp->available) : tp->available;
        const bool compact = constrained && chunk >= 1024 &&
                             (!tp || (tp->splitDense && expertBytes >= freeBytes) ||
                              limitBytes + peerLimit < expertBytes + gpu.bytes + tp->storage.bytes);
        const bool packedProject = compact && chunk == MaxPrefill && !(tp && tp->splitDense);
        if (tp) tp->compact = compact;
        if (compact) ckpt.compact(layers, chunk);
        if (compact || (prop.major == 7 && prop.minor == 5)) {
            if (!compact) ckpt.flush();
            if (rank != 1) ckpt.compactVocab(gpu, head, tp ? Vocab / 2 : Vocab);
            if (tp) {
                DeviceGuard guard(tp->peer);
                ckpt.compactVocab(tp->storage, tp->head, Vocab / 2);
            }
        }
        require(!depth || recurrent == Recurrent, "invalid recurrent layer count");
        snapshotBytes = sizeof(int) + recurrent * (HistoryBytes + StateBytes);
        check(cudaStreamSynchronize(nullptr));
        require(records <= 1024, "too many prefix records");
        if (savePrefix && records && prefixBudget > snapshotBytes) {
            prefixRecords = int(std::min(size_t(records),prefixBudget/snapshotBytes));
            prefixArena.allocate(prefixBudget);
            if (prefixArena.pinned && !rank && batch > 1)
                check(cudaStreamCreateWithFlags(&prefixCopy.handle, cudaStreamNonBlocking));
            for(int i=0;i<prefixRecords;++i) unused.emplace_back().ids.reserve(capacity);
        }
        if (hot < capacity) w.stage = gpu.make<BF>(size_t(StageRows) * Top * 2 * Head);
        kvBytes = (layers.size() - recurrent) * 2 * Head * sizeof(BF);
        require(kvBytes == (rank ? KvRowBytes / 2 : KvRowBytes), "unexpected sparse layer count");
        slotBytes = moeLayers * ExpertBytes;
        size_t kvPool = batch * size_t(hot) * kvBytes;
        for (int i = 0; i < batch; ++i) {
            auto &seq = sequences[i];
            if (savePrefix) seq.prefix.reserve(capacity);
            seq.position = gpu.make<int>(1);
            seq.tokens = gpu.make<int>(capacity + 1);
            if (savePrefix && capacity > ProjectionRows) seq.snapshot = gpu.make<unsigned char>(snapshotBytes);
            if (i == 0) continue;
            seq.layers = layers;
            for (auto &l : seq.layers) {
                if (l.state) {
                    l.state = gpu.make<float>(StateBytes / sizeof(float));
                    l.history = gpu.make<BF>(HistoryBytes / sizeof(BF));
                } else {
                    l.index = gpu.make<BF>(size_t(capacity) * Index);
                    if (hot < capacity)
                        l.cold = static_cast<BF *>(gpu.host(size_t(capacity - hot) * 2 * Head * sizeof(BF)).Device());
                }
            }
        }
        if (depth) for (auto &seq : sequences) {
            int i = 0;
            for (const auto &layer : seq.layers) if (layer.state) {
                seq.rollback.state[i] = layer.state;
                seq.rollback.history[i++] = layer.history;
            }
        }
        select(0);
        w.scores = gpu.make<unsigned>(size_t(capacity) * ProjectionRows);
        w.logits = gpu.make<float>(Vocab * logitRows(batch));
        if (batch > 1) batchChoices = gpu.make<int>(std::min(batch, MaxDecodeBatch));
        w.capacity = capacity;
        // Only the packed prompt workspace grows. Budget KV, experts,
        // dense weights and a driver reserve before admitting extra spans.
        BF *scratch = nullptr;
        auto buffers = [&](auto &storage, Work &w, int workspace) {
            static_assert(ProjectionRows * Selected >= Experts);
            int maxRoutes = workspace * Selected;
            if (rank) wire = storage.template make<BF>(workspace * Boundary);
            // Prefill groups up to TensorGroup visits. Decode groups only
            // four, so its worst case can exceed the small-chunk estimate.
            const int decodeRoutes = logitRows(batch) * Selected;
            w.jobs = storage.template make<Job>(std::max(maxJobs(maxRoutes), decodeRoutes));
            w.numJobs = storage.template make<int>(1);
            w.images = storage.template make<const BF *>(1);
            w.routes = storage.template make<int>(maxRoutes);
            w.order = storage.template make<int>(maxRoutes);
            if (budget || tp || kv.slots < Experts) w.sorted = storage.template make<int>(3 * Experts);
            w.indices = storage.template make<int>(workspace * Top);
            w.residual = storage.template make<BF>(workspace * Streams * Hidden);
            w.input = storage.template make<BF>(workspace * Hidden);
            w.shortcut = storage.template make<BF>(workspace * 2 * Hidden);
            w.indexQ = storage.template make<BF>(workspace * Hidden);
            w.projected = storage.template make<BF>(workspace * GDP);
            w.mix = storage.template make<BF>(workspace * Queries);
            w.update = storage.template make<BF>(workspace * Hidden);
            w.extra = storage.template make<BF>(workspace * Hidden);
            w.latent = storage.template make<BF>(workspace * Latent);
            int expertRows = workspace;
            // A tight budget can shorten the chunk after compacting weights.
            // Size both the estimate and allocation for a complete expansion.
            if (compact) expertRows = std::max(expertRows, 1024);
            w.expertUp = storage.template make<BF>(expertRows * Selected * ExpertDim);
            w.expertDown = storage.template make<BF>(workspace * Selected * Latent);
            static_assert(DenseDim * Hidden <= 1024 * Selected * ExpertDim);
            w.sharedUp = storage.template make<BF>(std::max(workspace * DenseDim, packedProject ? GDP * Hidden : 0));
            w.router = storage.template make<float>(workspace * Experts);
            w.weights = storage.template make<float>(workspace * Selected);
            w.parts = storage.template make<float>(std::max(ProjectionRows * AttnHeads * Splits * (Head + 2), workspace * Heads * V));
            // GDP prefill scratch dies at the layer boundary. MTP needs
            // its rollback rows only inside a verification round, through
            // RestoreDraft. Both use the owner stream, even when a prompt
            // is paused between layers. Budget the larger of the two.
            const size_t prefill = !tp && !budget && kv.slots == Experts
                                 ? size_t(workspace) * Heads * sizeof(GdpInputs) : 0;
            const int lanes = std::min(draftLanes, BatchDraft::laneLimit(workspace));
            const int rollbackRows = BatchDraft::rollbackRows(lanes, depth);
            const size_t states = size_t(Recurrent) * rollbackRows * Heads * V * K;
            const size_t histories = size_t(Recurrent) * rollbackRows * Conv * 3;
            const size_t rollback = states * sizeof(float) + histories * sizeof(BF);
            static_assert(sizeof(GdpInputs) % sizeof(float) == 0 && Conv % 2 == 0);
            if (size_t bytes = std::max(prefill, rollback)) {
                auto *base = storage.template make<float>(bytes / sizeof(float));
                if (base && prefill) scratch = reinterpret_cast<BF *>(base);
                if (base && rollback) {
                    draft.states = base;
                    draft.histories = reinterpret_cast<BF *>(base + states);
                }
            }
        };
        blas.init(stream.handle, gpu);
        // A user budget already includes a 1 GiB safety margin. Count
        // physical free space outside that budget towards graph headroom.
        const int graphs = ((1 << std::min(batch, MaxUniformDraftBatch)) - 1) * (depth + 1) * (attentionPlan(capacity) + 1);
        const bool staged = tp && tp->staged;
        auto reserve = [&](bool peer) {
            int mib = staged ? 768 + 9 * graphs : peer ? 192 + 6 * graphs : 384 + 7 * graphs;
#ifndef FASTLLM_NANO_SM7X
            // The owner also captures a cuBLAS graph for each distinct
            // projection address and row bucket, independently of Decode.
            if (!peer) {
                int buckets = 0;
                for (int n = 1; n <= chunk; n = blas.bucket(n + 1)) {
                    ++buckets;
                    if (n == chunk) break;
                }
                mib = std::max(1024, 512 + 5 * graphs) + 48 * buckets + (staged ? 768 : 0);
            }
#endif
            return size_t(std::max(1024, mib)) << 20;
        };
        blas.capacity = chunk;
        if (!tp && !budget) {
            WorkspaceSize estimate;
            Work probe{};
            buffers(estimate, probe, chunk);
            size_t free, total;
            check(cudaMemGetInfo(&free, &total));
            if (kvPool + size_t(slots) * slotBytes + estimate.bytes + reserve(false) > free)
                budget = freeBytes;
        }
        size_t localFree = 0, peerFree = 0;
        if (budget || tp) {
            blas.compact = !rank && (budget || expertBytes >= freeBytes);
            auto usable = [&](size_t free, bool peer) {
                constexpr size_t margin = size_t(1) << 30;
                size_t extra = reserve(peer);
                if (free <= extra || (budget && budget <= margin)) return size_t(0);
                return budget ? std::min(free - extra, budget - margin) : free - extra;
            };
            const size_t cacheBytes = Experts * (24 + 2 * sizeof(int)) + 12;
            const size_t fixed = gpu.bytes + kvPool + moeLayers * cacheBytes + sizeof(int);
            const size_t loan = size_t(hot - 1) * kvBytes * batch;
            // Evaluate both ranks before allocating either workspace. Keep
            // full residency (including loans) and verification capacity
            // whenever they fit at the minimum tile size.
            auto plan = [&](int rows) {
                chunk = blas.capacity = rows;
                WorkspaceSize owner, other;
                Work probe{};
                buffers(owner, probe, rows);
                if (tp) tp->workspace(owner, other, rows);
                size_t available = usable(freeBytes, false);
                localFree = available - std::min(available, fixed + owner.bytes);
                if (tp) {
                    available = usable(tp->available, true);
                    peerFree = available - std::min(available, tp->storage.bytes + other.bytes);
                    if (peerFree < ExpertBytes || localFree < ExpertBytes) return slots = 0;
                }
                // Count integral expert records. Every loan is an extra
                // complete slot across layers on the KV-owning rank.
                size_t records = localFree / ExpertBytes + peerFree / ExpertBytes;
                slots = int(std::min(size_t(kv.slots), records / moeLayers));
                return std::min(kv.slots, slots + int(loan / slotBytes));
            };
            const int limit = chunk;
            const int peak = plan(ProjectionRows);
            int floor = Selected;
            for (int lanes = 1; lanes <= std::min(4, batch); ++lanes)
                for (int width = 1; width <= depth + 1; ++width)
                    if (int count = Selected * lanes * width; count <= slots) floor = std::max(floor, count);
            if (slots == Experts) floor = Experts;
            if (limit > ProjectionRows) {
                for (int rows = limit; rows >= ProjectionRows; rows -= ProjectionRows) {
                    int live = plan(rows);
                    if (slots >= floor && (peak < Experts || live == Experts)) break;
                }
            }
            require(slots >= Selected,
                    "GPU budget too small for ten experts per layer and fixed weights");
        }
        int workspace = chunk;
        bool fullBatch = !budget && !tp && !rank && slots == Experts && hot == capacity && batch > 1 && chunk == MaxPrefill;
        if (fullBatch) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total));
            size_t fixed = kvPool + slots * slotBytes + (2ull << 30) + blas.denseBytes(chunk);
            for (int n = std::min(batch, 4); n > 1; --n) {
                WorkspaceSize estimate;
                Work probe{};
                buffers(estimate, probe, n * chunk);
                if (fixed + estimate.bytes <= free) {
                    workspace = n * chunk;
                    break;
                }
            }
        }
        if (tp) tp->workspace(gpu, tp->storage, chunk);
        buffers(gpu, w, workspace);
        // Between layers this plane is dead. Decode and short draft
        // repairs only touch the first savedRows() rows.
        static_assert(Boundary <= Selected * ExpertDim && 2 * MaxDecodeBatch <= MaxPrefill);
        if (!rank && batch > 1 && chunk >= 1024) paused = w.expertUp + savedRows() * Selected * ExpertDim;
        if ((tp || (!rank && budget)) && hot < capacity && chunk >= 512) {
            static_assert((Streams + 2) * Hidden <= Selected * ExpertDim);
            constexpr int first = 2 * VerifyRows * Selected * ExpertDim;
            int available = (workspace * Selected * ExpertDim - first) / (2 * Head);
            int count = int(layers.size() - recurrent);
            int rows = std::min(capacity - hot, available / (batch * count));
            if (rows >= Top) {
                recentStride = count * rows;
                recentTags = gpu.make<int>(batch * recentStride);
                int offset = 0;
                for (auto &seq : sequences) for (auto &l : seq.layers) if (!l.state) {
                    l.recent = {w.expertUp + first + offset * 2 * Head, recentTags + offset, rows};
                    offset += rows;
                }
            }
        }
        blas.capacity = workspace;
        blas.chunk = chunk;
        if (scratch) blas.overlap(scratch);
#if FASTLLM_NANO_SM7X == 75
        if (tp) {
            tp->ownerGemm = &blas.engine;
            tp->ownerScratch = w.expertUp;
        }
#endif
        require(!depth || slots >= Selected * (depth + 1), "insufficient expert slots for MTP");
        // Replicas can keep entire layers private in VRAM. Use at most
        // half the pool for them, leaving at least one full verification
        // and one four-lane decode tile for the other layers.
        const bool shared = replicaFd >= 0 && slots < Experts;
        int privateLayers = 0;
        if (shared) {
            int minimum = std::max(Selected * std::max(depth + 1, std::min(batch, 4)), (slots + 1) / 2);
            if (kv.slots == Experts && slots > minimum)
                privateLayers = int(moeLayers) * (slots - minimum) / (Experts - minimum);
            slots = (int(moeLayers) * slots - privateLayers * Experts) / (int(moeLayers) - privateLayers);
            slotBytes = (moeLayers - privateLayers) * ExpertBytes;
        }
        // Interleave the layers so one slot across all experts can borrow an
        // integral suffix of the KV pool. KV grows backwards, experts forwards.
        // A single owner frees both, regardless of the last graph replayed.
        maxSlots = std::min(kv.slots, slots + int((hot - 1) * kvBytes * batch / slotBytes));
        // Keep both projections of an expert on the same rank.
        // Distribute permanent records evenly when capacity allows. The
        // loaned suffix follows the local records, in slot-major order.
        const size_t totalRecords = slots * moeLayers;
        size_t localRecords = 0;
        if (tp) {
            size_t least = totalRecords - std::min(totalRecords, peerFree / ExpertBytes);
            localRecords = std::clamp(totalRecords / 2, least, localFree / ExpertBytes);
        }
        size_t poolBytes = (tp ? localRecords * ExpertBytes : slots * slotBytes) + kvPool +
                           size_t(privateLayers) * Experts * ExpertBytes;
        auto *pool = gpu.make<unsigned char>(poolBytes);
        Expert *peerPool = nullptr;
        if (tp) {
            DeviceGuard guard(tp->peer);
            peerPool = tp->storage.make<Expert>(totalRecords - localRecords);
        }
        poolEnd = reinterpret_cast<BF *>(pool + poolBytes);
        if (maxSlots > slots) liveSpan = gpu.make<int>(1);
        if (!rank && !tp && slots < Experts) blas.overlap(nullptr);
        caches.resize(layers.size());
        // Early routers show the least locality. Spend a bounded part of the
        // existing pool on complete layers and distribute the remainder evenly.
        // Keep explicit slot caps and the interleaved elastic layout intact.
        int early = (int(moeLayers) + 4) / 5;
        int pinned = 0;
        if (tp && !liveSpan && kv.slots == Experts && slots > Experts / 2 && slots < Experts)
            pinned = std::min(tp->compact ? early : int(moeLayers) / 8,
                              int(moeLayers) * (slots - Experts / 2) / (Experts / 2));
        int rest = int(moeLayers) - pinned, remaining = slots * int(moeLayers) - pinned * Experts;
        // In a small fixed pool the early, less local routers benefit
        // most from an extra slot. Move at most one sixth of each later
        // layer's slots and keep every supported verification width.
        int floor = Selected * (depth + 1) * std::min(4, batch);
        int loan = 0;
        if (blas.streamExperts() && !shared && !liveSpan && kv.slots == Experts && slots > floor)
            loan = std::min({slots / 6, slots - floor, (Experts - slots) * early / (rest - early)});
        // Gate rows are BF16 and need no scale conversion. Finish their
        // queued reads before choosing the initial location of each expert.
        const bool seed = tp && maxSlots < Experts && slots >= Experts / 2;
        if (seed) ckpt.flush();
        constexpr size_t layerBytes = ExpertBytes * Experts;
        ReplicaWeights replicas(shared ? replicaFd : -1, (moeLayers - privateLayers) * layerBytes);
        int kvIndex = 0, moeIndex = 0, offset = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            if (!l.state) {
                l.kvStride = int(kvBytes * batch / sizeof(BF));
                l.kv = reinterpret_cast<BF *>(pool + poolBytes - kvBytes) + kvIndex++ * 2 * Head;
            }
            if (!l.gateDown) continue;
            int layerSlots = moeIndex < pinned + privateLayers ? Experts :
                             remaining / rest + int(moeIndex - pinned < remaining % rest);
            if (loan) {
                int extra = (rest - early) * loan;
                layerSlots += moeIndex < early ? extra / early + int(moeIndex < extra % early) : -loan;
            }
            if (tp) {
                // Round cumulative offsets so no per-layer padding can
                // consume KV or exceed the original sharded memory plan.
                const auto local = [&](int i) { return int(size_t(i) * localRecords / totalRecords); };
                const int start = local(offset);
                l.placement = {local(offset + layerSlots) - start, layerSlots,
                               int(localRecords) - start + moeIndex, int(moeLayers)};
                l.records = reinterpret_cast<Expert *>(pool) + start;
                l.peerRecords = peerPool + (offset - start);
                l.expertStride = 1;
                offset += layerSlots;
            } else {
                l.records = reinterpret_cast<Expert *>(pool);
                if (loan) {
                    l.expertStride = 1;
                    l.records += offset;
                    offset += layerSlots;
                } else if (moeIndex < privateLayers) {
                    l.expertStride = 1;
                    l.records += moeIndex * Experts;
                } else {
                    l.expertStride = int(moeLayers) - privateLayers;
                    l.records += privateLayers * Experts + (moeIndex - privateLayers);
                }
            }
            // Only permanent slots can exchange records with host rows.
            // Borrowed slots retain their backing when KV reclaims them.
            // Replica host rows are immutable. Replacement writes only
            // the local GPU cache, even when a different replica evicts.
            int order[Experts];
            const bool sorted = seed && layerSlots < Experts;
            if (shared && layerSlots < Experts) {
                // Index from the end. Different-sized GPUs can share any
                // common suffix without agreeing on a device budget.
                size_t start = (moeLayers - 1 - moeIndex) * layerBytes;
                auto &rows = gpu.host(layerBytes, replicaFd, start);
                l.backing = static_cast<Expert *>(rows.Device());
                if (replicas.needsLoad(start))
                    ckpt.experts(l, source[i], false, nullptr, static_cast<Expert *>(rows.Host()));
            } else {
                if (maxSlots < Experts && layerSlots < Experts) l.residentSlots = layerSlots;
                if (sorted) initialOrder(l, order);
                ckpt.experts(l, source[i], layerSlots < Experts, sorted ? order : nullptr);
            }
            ++moeIndex;
            caches[i].transport = tp.get();
            if (layerSlots < Experts) {
                if (sorted) check(cudaMemcpy(w.order, order, sizeof(order), cudaMemcpyHostToDevice));
                caches[i].init(gpu, pinned || loan ? layerSlots : maxSlots, stats, l.residentSlots,
                               sorted ? w.order : nullptr);
                caches[i].view.liveSlots = liveSpan;
            }
        }
        embedding = ckpt.finish();
        ckpt.prepareConnections(previous, layers, final);
        if (loan) slots = maxSlots = slots - loan;
        replicas.publish();
        if (prop.major == 12 && !budget && !compact && slots == Experts && chunk >= 128 &&
            blas.prepareDense(gpu, chunk))
            ckpt.compactDense(layers);
        if (prop.major == 12 && !tp && !rank && !kv.budget && !compact && replicaFd < 0 && slots == Experts) {
            // The automatic KV plan may have reduced the workspace. Only
            // reuse retired expert rows when W1/W2 do not overlap prefill.
            bool compactFFN = budget && chunk >= 1024 && !blas.gdpScratch;
            size_t free, total;
            check(cudaMemGetInfo(&free, &total));
            constexpr size_t headBytes = size_t(Vocab) * Hidden * sizeof(BF);
            // Conversion ends before graph capture. HeadBounds accepts only
            // layouts no larger than the BF16 matrix it releases, so the
            // conversion and graph reserves never need to coexist.
            constexpr size_t conversion = headBytes + (512ull << 20);
            // Wide decode can reuse the original BF16 matrix across tiles.
            // Keep that single layout only if the head and graph reserves fit.
            const size_t indexBytes = recurrent * GDP * sizeof(PackedRows::Row);
            if (fullBatch && batch >= 32 && free >= std::max(reserve(false), conversion) + indexBytes) {
                projectIndex.resize(layers.size());
                for (size_t i = 0; i < layers.size(); ++i) if (layers[i].state) {
                    projectIndex[i] = gpu.make<PackedRows::Row>(GDP);
                    auto *input = reinterpret_cast<const unsigned short *>(layers[i].project);
                    InspectVocab<true><<<GDP, 256>>>(input, projectIndex[i]);
                }
                check(cudaGetLastError());
            } else ckpt.prepareDecode(layers, blas.projectScratch, compactFFN);
            check(cudaMemGetInfo(&free, &total));
            if (free >= reserve(false) && free >= conversion) {
                bounds.tiled = batch > 4 && hot == capacity;
                bounds.init(gpu, head);
            }
            if (head.plain && free >= conversion) ckpt.compactVocab(gpu, head, Vocab);
            if (!blas.side.stream) blas.side.init();
            if (batch >= PairedBatch && hot == capacity) {
                for (auto &l : layers)
                    if (l.gateDown) prepareDownWeights(l);
            }
            if (depth && bounds.codes && batch > BatchDraft::SmallLanes && hot == capacity && !draft.layer.backing)
                prepareDownWeights(draft.layer);
            parallelDecode = true;
        }
        if (rank != 1) {
            require(int(bool(head.plain)) + int(bool(head.data)) + int(bool(bounds.delta)) == 1 &&
                    bool(bounds.codes) == bool(bounds.delta), "expected one vocabulary layout");
        }
        for (const auto &l : layers) checkWeightLayout(l);
        if (depth) checkWeightLayout(draft.layer);
        for (int lane = 1; lane < batch; ++lane) {
            for (size_t i = 0; i < layers.size(); ++i) {
                auto &l = sequences[lane].layers[i];
                auto &base = layers[i];
                l.mixer = base.mixer;
                l.ffn = base.ffn;
                l.shortcut = base.shortcut;
                l.project = base.project;
                l.packedProject = base.packedProject;
                l.output = base.output;
                l.up = base.up;
                l.down = base.down;
                l.up8 = base.up8;
                l.down8 = base.down8;
                l.out8 = base.out8;
                l.records = base.records;
                l.peerRecords = base.peerRecords;
                l.expertStride = base.expertStride;
                l.pairDown = base.pairDown;
                l.placement = base.placement;
                l.backing = base.backing;
                l.residentSlots = base.residentSlots;
                if (!l.state) {
                    l.kvStride = base.kvStride;
                    l.kv = base.kv - size_t(lane) * kvBytes / sizeof(BF);
                }
            }
        }
        check(cudaStreamSynchronize(nullptr));
        active = liveSpan ? 0 : slots;
        if (tp) tuneDecode();
        if (parallelDecode && blas.projectScratch) {
            for (const auto &layer : layers) if (layer.packedProject.data) {
                blas.preparePanels(layer.packedProject, w);
                break;
            }
        }
    }

    ~Engine() {
        if (second) {
            int other = second->device;
            cudaSetDevice(other);
            delete second;
            cudaSetDevice(device);
        }
    }

    void attach(Engine *stage) {
        second = stage;
        // Auto budgeting can shrink the two stages independently. Both
        // must use the same row count for boundary copies and graph replay.
        chunk = second->chunk = std::min(chunk, second->chunk);
    }

    int findIdle(const int *ids, int count, Lanes pending = {}) const {
        int best = -1, longest = 0;
        for (int i = 0; i < int(sequences.size()); ++i) {
            const auto &seq = sequences[i];
            if (seq.length || std::find(pending.begin(), pending.end(), i) != pending.end()) continue;
            int hit = match(seq.prefix, ids, count);
            if (best < 0 || hit > longest ||
                (!longest && seq.prefix.empty() && !sequences[best].prefix.empty())) {
                best = i;
                longest = hit;
            }
        }
        return best;
    }

    void release(int lane) {
        std::lock_guard<std::mutex> guard(lock);
        select(lane);
        if (pausedLane == lane) pausedLane = -1;
        sequence().length = 0;
        sequence().wideAccepted = 0;
        if (liveSpan) {
            auto &prefix = sequence().prefix;
            // Keep short device prefixes if a full round of equally long
            // snapshots cannot fit in the host LRU. Retaining them costs
            // at most one column of experts. Never block full residency.
            int rows = prefix.empty() ? 0 : int(prefix.size()) - (depth != 0);
            size_t rowBytes = kvBytes * sequences.size();
            size_t spare = size_t(std::max(0, hot - rows)) * rowBytes;
            if (rows && spare < size_t(maxSlots - slots) * slotBytes) {
                for (const auto &rec : saved) if (rec.ids == prefix) {
                    bool fits = size_t(prefixRecords) >= sequences.size() &&
                                rec.bytes <= prefixBudget / sequences.size();
                    if (fits || maxSlots == Experts || size_t(rows) * rowBytes > slotBytes) {
                        prefix.clear();
                        rows = 0;
                    }
                    break;
                }
            }
            reserveContext(rows);
            check(cudaStreamSynchronize(stream.handle));
        }
        if (second) {
            DeviceGuard peerGuard(second->device);
            second->release(lane);
        }
    }

    DraftStats draftStats() { std::lock_guard guard(lock); return counters; }
    void readStats(unsigned long long *out) {
        std::lock_guard<std::mutex> guard(lock);
        check(cudaMemcpy(out, stats, 2 * sizeof(*out), cudaMemcpyDeviceToHost));
        out[2] = gpu.bytes + visionBytes(vision) + (tp ? tp->storage.bytes : 0);
        out[3] = gpu.hostBytes + savedBytes;
        out[4] = active ? active : maxSlots;
        out[5] = sequence().reused;
        out[6] = slots;
        out[7] = liveSpan != nullptr;
        out[8] = tp ? (tp->hostLink ? 3 : tp->staged ? 2 : 1) : 0;
        if (second) {
            DeviceGuard guard(second->device);
            unsigned long long other[9];
            second->readStats(other);
            out[7] |= other[7];
            for (int i = 0; i < 4; ++i) out[i] += other[i];
            for (int i = 4; i < 7; ++i) out[i] = std::min(out[i], other[i]);
        }
    }

    static double nowMs() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool wideDecode() const { return parallelDecode && hot == capacity; }

    int draftWidth() const {
        const int limit = draft.layer.pairDown ? BatchDraft::laneLimit(chunk) : BatchDraft::SmallLanes;
        return std::min(decodeWidth(), limit);
    }

    int logitRows(int batch) const {
        const int uniform = (1 + depth) * std::min(batch, MaxUniformDraftBatch);
        const int selective = depth && batch > MaxUniformDraftBatch
                            ? BatchDraft::maxRows(std::min(batch, BatchDraft::laneLimit(chunk))) : 0;
        return std::max({uniform, selective, std::min(batch, MaxDecodeBatch)});
    }

    int decodeWidth() const {
        return std::min(int(sequences.size()), wideDecode() ? MaxDecodeBatch : MaxUniformDraftBatch);
    }

    void propose(Lanes lanes, int step, int maxEnd, bool confidence, const Sampling *params, bool shortlist = false) {
        auto s = stream.handle;
        int batch = int(lanes.size());
        auto l = draft.layer;
        const bool wide = batch > BatchDraft::SmallLanes;
        LaneData data{};
        if (wide) {
            data = laneData(lanes);
            DraftInput<<<dim3(2, 1, batch), 768, 0, s>>>(w, draft, embedding, nullptr, draft.proposal, 0, data);
        } else for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            // Proposal storage is step-major. Each active request reads its
            // own previous token and hidden state.
            const BF *hidden = step ? w.input + j * Hidden : draft.hidden + id * Hidden;
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, hidden,
                                               draft.proposal + step * batch + j);
        }
        projectDraft<false>(batch);
        dim3 rows(1, 1, batch);
        AttentionBatch group{};
        group.width = 1;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            auto layer = draftLayer(id);
            if (!wide) DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, sequences[id].position, 1 - step);
            group.spans[j] = {draft.position + j, layer.index, layer.kv};
        }
        // Only the mixer skips routing. The small-batch FFN still needs
        // gateDown to distinguish the expert and dense down projections.
        Layer mixer = l;
        if (l.backing) {
            Router<<<batch, Experts, 0, s>>>(w, l);
            blas.side.fork(s, [&](cudaStream_t stream) {
                draftCache.plan(l, w.routes, Selected * batch, stream);
                draftCache.fill(l, dim3(6), stream);
            });
            mixer.routerBias = nullptr;
        } else if (l.pairDown) {
            blas.side.fork(s, [&](cudaStream_t side) {
                Router<<<batch, Experts, 0, side>>>(w, l);
                pairedExperts(l, batch, side);
            });
            mixer.gateDown = nullptr;
            mixer.routerBias = nullptr;
        }
        sparseAttention(w, mixer, batch, maxEnd, s, false, group);
        if (l.backing) blas.side.join(s);
        output<Queries>(mixer, batch, s);
        DraftNorm<1><<<rows, 768, 0, s>>>(w, l, l.ffn.norm);
        ffn<ExpertDim>(l, s, batch, l.pairDown);
        DraftNorm<2><<<rows, 768, 0, s>>>(w, l, draft.norm);
        // A sharded head can use remote rows only over a direct peer link.
        auto list = shortlist && (!tp || !tp->staged) ? draft.candidates : nullptr;
        // Reuse the resident head codes to cover more vocabulary per byte.
        // Sampling still evaluates the original proposal distribution.
        bool fastDraft = list && !params && bounds.codes;
        int common = fastDraft ? DraftCommon : Common;
        if (list) {
            if (wide) CollectCandidates<<<batch, 512, 0, s>>>(nullptr, nullptr, list, common, data);
            else if (!step) for (int j = 0; j < batch; ++j) {
                Work row = laneWork(lanes[j]);
                CollectCandidates<<<1, 512, 0, s>>>(row.tokens, row.position, list + j, common);
            }
            if (params) MaskDraft<<<dim3((Vocab - Common + 255) / 256, batch), 256, 0, s>>>(w.logits);
            RecentVocabulary<<<dim3(Recent / Warps, batch), Threads, 0, s>>>(
                w, head, list, tp ? tp->head : VocabHead{}, params != nullptr, common, bounds);
        }
        if (fastDraft) {
            // The activation planes start after all target rows, even
            // though the draft reads only a prefix of those rows.
            BoundVectors<<<batch, 256, 0, s>>>(w.input, bounds, Vocab);
            // The two activation planes have the full draft batch as
            // their pitch, even when DraftLinear needed multiple launches.
            tiles<MaxDecodeBatch>(batch, [&](Work, auto count) {
                scoreBounds<count, Vocab, true>(bounds, w.logits, common, s);
            });
        } else vocabulary(batch, s, 0, list ? Common : Vocab);
        auto tokens = draft.proposal + (step + 1) * batch;
        auto peaks = confidence ? draft.peaks : nullptr;
        if (params) sampler.propose(w.logits, tokens, peaks, params, step, depth, batch, s);
        else if (list) Greedy<true><<<batch, 1024, 0, s>>>(w, tokens, peaks, list, common);
        else Greedy<<<batch, 1024, 0, s>>>(w, tokens, peaks);
    }

    // Pack proposals from step-major to request-major order, then validate
    // all rows together. Only the accepted prefix can affect the next round.
    int speculate(Lanes lanes, int limit, float minP, int *out, int *counts,
                  const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        const int batch = int(lanes.size());
        require(depth && limit > 0 && limit <= depth && batch <= decodeWidth() &&
                (batch <= MaxUniformDraftBatch || (minP < 0 && !params)) &&
                (minP == -1.f || (minP >= 0.f && minP <= 1.f)), "invalid speculative round");
        const bool wide = batch > BatchDraft::SmallLanes;
        if (!wide) {
            limit = std::min(limit, slots / (Selected * batch) - 1);
            require(limit > 0, "insufficient expert slots for MTP batch");
        }
        const bool selective = minP < 0 && !params && batch > 1 &&
                               wideDecode() && batch <= draftWidth();
        if (selective) limit = std::min(limit, BatchDraft::maxDepth(batch));
        else if (batch > MaxUniformDraftBatch) limit = 0;
        int base[MaxDecodeBatch], longest = 0;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            require(id >= 0 && size_t(id) < sequences.size() && (!j || id > lanes[j-1]), "invalid lane order");
            base[j] = sequences[id].length;
            if (wide && base[j] + 2 > capacity) limit = 0;
            require(base[j] > 0 && base[j] + limit + 1 <= capacity, "invalid MTP context length");
            longest = std::max(longest, base[j]);
        }
        // A new prompt is waiting for the next group of layers. Keep the
        // gap short without teaching the cost model a forced decision.
        bool interleaved = pausedLane >= 0 && minP < 0 && !params;
        // Sampling, manual widths and hybrid models use uniform verification.
        BatchCost *cost = minP < 0 && !selective && batch <= MaxUniformDraftBatch
                        ? &costs[params != nullptr][batch-1] : nullptr;
        if (wide && selective && limit)
            cost = &wideCosts[attentionPlan(longest + 2)][batch - BatchDraft::SmallLanes - 1];
        double started = cost ? nowMs() : 0;
        if (cost && !interleaved) limit = cost->choose(limit, batch == 1, wide);
        if (interleaved || !limit) {
            if (batch == 1) out[0] = run(nullptr, 1, false, nullptr, nullptr, lanes[0], nullptr, 0, params);
            else decodeBatch(lanes, out, params);
            std::fill_n(counts, batch, 1);
            if (cost && !interleaved) cost->path[0].observe(nowMs() - started, batch);
            ++counters.batches[batch-1][0];
            return 0;
        }
        auto s = stream.handle;
        auto copy = [&](void *to, const void *from, size_t size) {
            check(cudaMemcpyAsync(to, from, size, cudaMemcpyDeviceToDevice, s));
        };
        if (!wide) for (int j = 0; j < batch; ++j)
            copy(draft.proposal + j, laneWork(lanes[j]).tokens + base[j], sizeof(int));
        AdaptiveDraftWindow *window = cost && !wide ? &windows[params != nullptr][batch-1] : nullptr;
        if (window) {
            window->Reset(depth);
            window->BeginSequence(batch, nowMs());
        }
        BatchDraft budget(batch);
        int progress[MaxDecodeBatch]{};
        if (wide) for (int j = 0; j < batch; ++j) progress[j] = sequences[lanes[j]].wideAccepted;
        float peaks[3][MaxDecodeBatch] = {};
        int width = 0;
        for (int step = 0; step < limit; ++step) {
            propose(lanes, step, longest + step, minP != 0, params, selective || window);
            if (minP != 0) {
                check(cudaMemcpyAsync(peaks[step], draft.peaks, batch * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                if (selective) {
                    const bool more = budget.extend(step, peaks[step], wide ? progress : nullptr);
                    width = budget.width;
                    if (!more) break;
                    continue;
                }
                if (window) {
                    auto action = window->Step(step, peaks[step], nowMs(), limit);
                    if (action == AdaptiveDraftWindow::Action::Discard && step) break;
                    ++width;
                    if (action != AdaptiveDraftWindow::Action::Continue) break;
                    continue;
                }
                if (*std::min_element(peaks[step], peaks[step] + batch) < minP) {
                    width = std::max(step, 1);
                    break;
                }
            }
            ++width;
        }
        const int rows = width + 1;
        // Keep the output stride uniform. Only target input, activations
        // and logits are compacted, in increasing request order.
        VerifyPlan plan{};
        plan.compact = wide;
        for (int j = 0; j < batch; ++j) {
            int count = selective ? 1 + budget.lengths[j] : rows;
            plan.offsets[j + 1] = plan.offsets[j] + count;
            if (selective) std::fill_n(plan.owner + plan.offsets[j], count, j);
        }
        const int total = plan.offsets[batch];
        if (selective) check(cudaMemcpyAsync(draft.plan, &plan, sizeof(plan), cudaMemcpyHostToDevice, s));
        double start = window ? nowMs() : 0;
        for (int j = 0; j < batch; ++j) {
            int count = plan.size(j);
            reserveContext(base[j] + count, lanes[j]);
            auto dst = laneWork(lanes[j]).tokens + base[j];
            if (batch == 1) copy(dst, draft.proposal, rows * sizeof(int));
            else if (!wide) PackProposal<<<1, 32, 0, s>>>(dst, draft.proposal + j, batch, count);
            if (params) copy(sampler.ids + j * depth, dst + 1, width * sizeof(int));
        }
        LaneData data{};
        if (wide) {
            data = laneData(lanes);
            PackDraftLanes<<<1, batch, 0, s>>>(draft.proposal, draft.plan, data);
        }
        launchBatch(lanes, longest + rows, rows, false, requiredTopK(params, batch), selective ? total : 0);
        int proposed[MaxDecodeBatch];
        int acceptedRows[MaxDecodeBatch]{};
        // Uniform verification may project history before later lanes
        // have consumed their hidden states. Selective repair is batched.
        if (!selective) copy(draft.verified, w.input, total * Hidden * sizeof(BF));
        if (params) {
            sampler.verify(w.logits, out, acceptedRows, params, batch, width, depth, s);
            check(cudaMemcpyAsync(draft.choices, out, batch * rows * sizeof(int), cudaMemcpyHostToDevice, s));
        } else {
            check(cudaMemcpyAsync(out, draft.choices, total * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(proposed, draft.proposal + batch, batch * width * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
        }
        if (selective) {
            for (int j = batch - 1; j > 0; --j)
                std::memmove(out + j * rows, out + plan.offsets[j], plan.size(j) * sizeof(int));
        }
        // A wide plan has at most one accepted row per lane. Gather its
        // shifted draft inputs before projectHistory overwrites w.input.
        DraftCommit commit{};
        LaneData history{};
        AttentionBatch cache{};
        int historyRows = 0;
        const int pitch = BatchDraft::pitch(batch, depth);
        for (int j = 0; j < batch; ++j) {
            select(lanes[j]);
            const int length = plan.size(j) - 1;
            int accepted = acceptedRows[j];
            if (!params) {
                while (accepted < length && out[j * rows + accepted] == proposed[accepted * batch + j]) ++accepted;
            }
            int committed = base[j] + accepted + 1;
            if (accepted < length) {
                int slot = plan.snapshot(j);
                size_t offset = size_t(slot) * Recurrent * pitch + accepted;
                constexpr int blocks = (StateVectors + HistoryVectors + 255) / 256;
                RestoreDraft<<<dim3(blocks, Recurrent), 256, 0, s>>>(sequence().rollback,
                    draft.states + offset * Heads * V * K, draft.histories + offset * 3 * Conv, pitch);
            }
            if (wide) {
                commit.rows[j] = {committed, plan.offsets[j] + accepted};
                if (accepted) {
                    Layer layer = draftLayer(current);
                    history.rows[historyRows] = {w.tokens, draft.position + j, w.input + plan.offsets[j] * Hidden};
                    cache.spans[historyRows] = {draft.position + j, layer.index, layer.kv};
                    ++historyRows;
                }
            } else {
                int *choice = draft.choices + plan.offsets[j] + accepted;
                const BF *hidden = (selective ? w.input : draft.verified) + plan.offsets[j] * Hidden;
                DraftPosition<<<1, 1, 0, s>>>(w.position, committed);
                copy(w.tokens + committed, choice, sizeof(int));
                copy(draft.hidden + current * Hidden, hidden + accepted * Hidden, Hidden * sizeof(BF));
                if (accepted && selective) {
                    // The next round supplies the last row. Only project the
                    // intervening shifted keys, after consuming all target rows.
                    DraftInput<<<dim3(2, 1, accepted), 768, 0, s>>>(
                        laneWork(current, historyRows), draft, embedding, hidden, nullptr, 1);
                    historyRows += accepted;
                } else if (accepted) draftPrefill(accepted + 1, hidden);
            }
            sequence().length = committed;
            if (wide) sequence().wideAccepted += accepted;
            counts[j] = accepted + 1;
            if (window) window->ObservePrefix(std::array<float, 3>{peaks[0][j], peaks[1][j], peaks[2][j]}, width, accepted);
        }
        if (wide) CommitDraftLanes<<<batch, 256, 0, s>>>(w.input, draft.choices, draft.position, data, commit);
        if (historyRows) {
            // Project accepted histories together, then scatter to lane-local KV.
            if (wide) DraftInput<<<dim3(2, 1, historyRows), 768, 0, s>>>(w, draft, embedding, nullptr, nullptr, 0, history);
            projectHistory(historyRows);
            if (wide) {
                cache.width = 1;
                cacheDraft(w, draft.layer, historyRows, s, cache);
            } else {
                int first = 0;
                for (int j = 0; j < batch; ++j) {
                    if (counts[j] == 1) continue;
                    auto row = laneWork(lanes[j], first);
                    DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, row.position, counts[j]);
                    row.position = draft.position + j;
                    cacheDraft(row, draftLayer(lanes[j]), counts[j] - 1, s);
                    first += counts[j] - 1;
                }
            }
        }
        check(cudaStreamSynchronize(s));
        ++counters.batches[batch-1][width];
        counters.drafted += total - batch;
        int tokens = 0;
        for (int j = 0; j < batch; ++j) tokens += counts[j];
        counters.accepted += tokens - batch;
        if (window) window->ObserveTime(width, nowMs() - start);
        if (cost) cost->path[batch == 1 ? 1 : limit].observe(nowMs() - started, tokens);
        return width;
    }

    // Keep the long-context radix grid off short requests even when
    // a session reserves all 1M positions. Both paths share the same KV.
    static int attentionPlan(int end) {
        return int(end > Top) + int(end > ParallelSelectionMin);
    }

    int attentionBound(int plan) const {
        return std::min(capacity, plan == 0 ? Top : plan == 1 ? ParallelSelectionMin : capacity);
    }

    void launchBatch(Lanes lanes, int maxEnd, int width = 1, bool prepare = false, int k = 0, int packedRows = 0) {
        const int total = packedRows ? packedRows : int(lanes.size()) * width;
        auto layout = packedRows ? draft.plan : nullptr;
        // Each graph binds the persistent state pointers of its participant lanes.
        int plan = attentionPlan(maxEnd);
        // Wide plans have one fixed row count for each lane list. Give
        // them one shape distinct from uniform widths 1..4. Variable
        // small plans still key on their exact number of target rows.
        const int shape = !packedRows ? width : lanes.size() > BatchDraft::SmallLanes ? 5 : packedRows + 4;
        BatchKey key{};
        key[0] = 3 * (2 * shape + (active < Experts)) + plan;
        for (size_t i = 0; i < lanes.size(); ++i) key[i + 1] = lanes[i] + 1;
        auto it = batchGraphs.find(key);
        if (it == batchGraphs.end() && batchGraphs.size() < 256) {
            it = batchGraphs.try_emplace(key).first;
            capture(it->second, attentionBound(plan), total, lanes, layout);
        }
        // A warm-up probe has no live request, even if the graph cache is full.
        if (prepare) return;
        if (it == batchGraphs.end())
            body(total, maxEnd, {.lanes = lanes, .plan = layout}, bounds.codes != nullptr);
        else
            replay(it->second, total, lanes);
        if (bounds.codes) selectTokens(total, lanes, k);
    }

    void decodeBatch(Lanes lanes, int *out, const Sampling *params) {
        int n = int(lanes.size());
        require(n >= 2 && n <= decodeWidth() && (slots == Experts || slots >= Selected * n) &&
                (!second || second->slots >= Selected * n), "invalid decode batch");
        int maxEnd = 0, previousLane = -1;
        for (int id : lanes) {
            require(id > previousLane && size_t(id) < sequences.size(), "invalid lane order");
            int len = sequences[id].length;
            require(len > 0 && len < capacity, "inactive or full lane");
            maxEnd = std::max(maxEnd, len + 1);
            previousLane = id;
        }
        for (int id : lanes) {
            int end = sequences[id].length + 1;
            reserveContext(end, id);
            if (second) {
                DeviceGuard guard(second->device);
                second->reserveContext(end, id);
            }
        }
        launchBatch(lanes, maxEnd, 1, false, requiredTopK(params, n));
        if (params && !second) sampleBatch(lanes, params, out);
        if (second) {
            check(cudaStreamSynchronize(stream.handle));
            {
                DeviceGuard guard(second->device);
                check(cudaMemcpyPeerAsync(second->wire, second->device, wire, device,
                                          size_t(n) * Boundary * sizeof(BF), second->stream.handle));
                second->launchBatch(lanes, maxEnd);
                if (params) second->sampleBatch(lanes, params, out);
                check(cudaStreamSynchronize(second->stream.handle));
            }
            check(cudaMemcpyPeerAsync(batchChoices, device, second->batchChoices, second->device,
                                      n * sizeof(int), stream.handle));
            saveChoices(lanes, true);
        }
        if (!params) check(cudaMemcpyAsync(out, batchChoices, n * sizeof(int), cudaMemcpyDeviceToHost, stream.handle));
        check(cudaStreamSynchronize(stream.handle));
        for (int id : lanes) ++sequences[id].length;
    }

    void saveChoices(Lanes lanes, bool advance = false) {
        for (size_t j = 0; j < lanes.size(); ++j) {
            const auto &seq = sequences[lanes[j]];
            SaveToken<<<1, 1, 0, stream.handle>>>(seq.position, seq.tokens, batchChoices + j, advance);
        }
    }

    void sampleBatch(Lanes lanes, const Sampling *params, int *out) {
        auto s = stream.handle;
        // Sampler scratch holds four distributions, independent of decode width.
        for (int j = 0; j < int(lanes.size()); j += 4)
            sampler.draw(w.logits + j * Vocab, params + j, std::min(4, int(lanes.size()) - j), out + j, s);
        check(cudaMemcpyAsync(batchChoices, out, lanes.size() * sizeof(int), cudaMemcpyHostToDevice, s));
        saveChoices(lanes);
    }

    int prefillBound(bool longPrefix) const {
        return longPrefix ? capacity : std::min(capacity, Top);
    }

    bool prefillGraph(bool longPrefix) const {
        // Long graphs use capacity as their bound. Rolling KV needs the
        // actual prefix length to know whether every query has Top IDs.
        if (!longPrefix) return chunk <= Top;
        return capacity <= SplitIndexRows || hot == capacity || !(blas.streamExperts() || (tp && !tp->staged));
    }

    void execute(int rows, int end, bool last, int k = 0) {
        bool captureOK = last;
#ifndef FASTLLM_NANO_SM7X
        captureOK |= rows == chunk && (active == Experts || slots >= ProjectionRows) &&
                     prefillGraph(end > Top);
#endif
        if (captureOK) {
            int plan = attentionPlan(end);
            Graph &graph = last ? sequence().decode[active < Experts][plan]
                                : sequence().prefill[active < Experts][end > Top];
            int bound = last ? attentionBound(plan) : prefillBound(end > Top);
            if (!graph.executable) capture(graph, bound, rows);
            if (graph.executable) {
                replay(graph, rows);
                if (last && bounds.codes) selectTokens(rows, {}, k);
            } else body(rows, end, {.withHead = last});
        } else {
            body(rows, end, {.withHead = false});
        }
        if (second) {
            check(cudaStreamSynchronize(stream.handle));
            DeviceGuard guard(second->device);
            check(cudaMemcpyPeerAsync(second->wire, second->device, wire, device,
                                      size_t(rows) * Boundary * sizeof(BF), second->stream.handle));
            second->execute(rows, end, last);
            check(cudaStreamSynchronize(second->stream.handle));
        }
    }

    struct PrefixHit {
        int rows = 0;
        std::list<PrefixRecord>::iterator host{};
    };

    PrefixHit lookup(const Sequence &seq, const int *ids, int count) {
        if (!seq.snapshotAt(count)) return {0, saved.end()};
        int skip = match(seq.prefix, ids, count);
        auto best = bestHostPrefix(ids, count, skip);
        if (best != saved.end()) skip = int(best->ids.size()) - (depth != 0);
        return {skip, best};
    }

    // Reserve KV first. A host hit may migrate across lanes, including
    // between two requests that are about to share a prefill pass.
    void restore(PrefixHit hit) {
        if (recentTags)
            check(cudaMemsetAsync(recentTags + current * recentStride, 0, recentStride * sizeof(int), stream.handle));
        if (hit.host != saved.end()) {
            transferPrefix(*hit.host, false);
            saved.splice(saved.begin(), saved, hit.host);
        }
        sequence().prefix.clear();
        sequence().reused = hit.rows;
        if (hit.rows) checkpoint(false);
        else reset();
    }

    int run(const int *ids, int count, bool fresh, float *logits, unsigned short *residuals,
            int lane, const BF *images, int imageRows, const Sampling *params) {
        select(lane);
        auto &seq = sequence();
        require(!second || !residuals, "residual tracing requires one GPU");
        require(count > 0 && count <= capacity - (fresh ? 0 : seq.length), "invalid length or context limit");
        require(fresh || seq.length > 0, "start a new sequence before appending");
        require(pausedLane == -1 || (!fresh && !ids), "resume or release the paused prompt first");
        require(ids || (!fresh && count == 1), "missing input");
        require(imageRows >= 0 && (!imageRows || (images && fresh)), "invalid image buffer");
        for (int i = 0; ids && i < count; ++i) require(ids[i] >= -imageRows && ids[i] < Vocab, "invalid token");
        cudaStream_t s = stream.handle;
        if (imageRows) check(cudaMemcpyAsync(w.images, &images, sizeof(images), cudaMemcpyHostToDevice, s));
        // A failed launch may advance the device position. Do not allow
        // appending until the whole step succeeds. Protect KV before restore.
        int end = fresh ? count : seq.length + count;
        seq.length = 0;
        if (fresh) seq.wideAccepted = 0;
        reserveContext(end);
        int saveAt = 0;
        PrefixHit hit{0, saved.end()};
        if (fresh && !imageRows) {
            hit = lookup(seq, ids, count);
            saveAt = seq.snapshotAt(count);
        }
        if (second) {
            DeviceGuard guard(second->device);
            second->select(lane);
            second->reserveContext(end);
            if (fresh) {
                // Each stage may lend a different amount of KV to experts.
                // Only resume from a boundary both stages can still restore.
                PrefixHit peer{0, second->saved.end()};
                if (hit.rows) peer = second->lookup(second->sequence(), ids, hit.rows + 1);
                while (hit.rows != peer.rows) {
                    if (hit.rows > peer.rows) hit = lookup(seq, ids, peer.rows + 1);
                    else peer = second->lookup(second->sequence(), ids, hit.rows + 1);
                }
                second->restore(peer);
            }
        }
        if (fresh) restore(hit);
        // Host snapshots can migrate between lanes. Restore the token history
        // as well as KV so the draft candidate list sees the right prompt.
        if (ids) check(cudaMemcpyAsync(w.tokens + end - count, ids, count * sizeof(int), cudaMemcpyHostToDevice, s));
        if (depth && !fresh) advanceDraft(Lanes(&lane,1));
        return finishPrompt(ids, count, end, hit.rows, saveAt, params, logits, residuals);
    }

    int finishPrompt(const int *ids, int count, int end, int done, int saveAt,
                     const Sampling *params, float *logits = nullptr, unsigned short *residuals = nullptr) {
        auto s = stream.handle;
        // Use identical target projections with or without MTP. Only
        // project the vocabulary for the final hidden row of the chunk.
        int tail = !rank && !saveAt && count <= chunk ? count : 1;
        int remaining = count - done - tail;
        while (remaining > 0) {
            int n = std::min(chunk, remaining);
            // Snapshot on the same 64-row boundary, and preserve single-row
            // tails that use the fused decode projections instead of cuBLAS.
            int untilSave = saveAt - (count - 1 - remaining);
            // A streamed expert can serve both sides of the checkpoint
            // without being fetched twice. Keep single-row tails on decode.
            if (blas.combineSnapshot() && !residuals && n == remaining &&
                untilSave > 1 && n - untilSave > 1) {
                body(n, end - 1, {.withHead = false, .checkpointRows = untilSave});
                break;
            }
            if (untilSave > 0) n = std::min(n, untilSave);
            if (n > 1 && n % ProjectionRows == 1) --n;
            int last = end - remaining + n - 1;
            if (residuals) body(n, last, {.withHead = false});
            else execute(n, last, false);
            remaining -= n;
            if (saveAt && count - 1 - remaining == saveAt) {
                checkpoint(true);
                if (second) {
                    DeviceGuard guard(second->device);
                    second->checkpoint(true);
                }
            }
        }
        if (residuals) {
            size_t n = sequence().layers.size() * Streams * Hidden;
            if (!residualTrace) residualTrace = gpu.make<BF>(n);
            body(tail, end, {.trace = residualTrace});
            check(cudaMemcpyAsync(residuals, residualTrace, n * sizeof(BF), cudaMemcpyDeviceToHost, s));
        } else if (tail > 1) {
            body(tail, end);
        } else {
            execute(1, end, true, logits ? 0 : requiredTopK(params, 1));
        }
        return readToken(ids, end, saveAt, params, logits);
    }

    int readToken(const int *ids, int end, int saveAt, const Sampling *params, float *logits = nullptr) {
        auto &seq = sequence();
        auto s = stream.handle;
        int token;
        // The token buffer is also the next decode input. Only the first
        // pipeline stage reads it, so a sampled ID needs just one upload.
        if (params || logits) {
            Engine &target = second ? *second : *this;
            DeviceGuard guard(target.device);
            auto ts = target.stream.handle;
            if (logits) check(cudaMemcpyAsync(logits, target.w.logits, Vocab * sizeof(float), cudaMemcpyDeviceToHost, ts));
            if (params) target.sampler.draw(target.w.logits, params, 1, &token, ts);
            else if (second) check(cudaStreamSynchronize(ts));
        }
        if (params) {
            check(cudaMemcpyAsync(w.tokens + end, &token, sizeof(int), cudaMemcpyHostToDevice, s));
        } else {
            if (second) check(cudaMemcpyPeerAsync(w.tokens + end, device, second->w.tokens + end,
                                                  second->device, sizeof(int), s));
            check(cudaMemcpyAsync(&token, w.tokens + end, sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        check(cudaStreamSynchronize(s));
        require(token >= 0 && token < Vocab, "no finite logits");
        if (saveAt) {
            remember(ids, saveAt);
            if (second) {
                DeviceGuard guard(second->device);
                second->remember(ids, saveAt);
            }
        }
        seq.length = end;
        return token;
    }

    static const Sampling *sample(const Prompt &p) {
        return p.sampling.temperature ? &p.sampling : nullptr;
    }

    void startOne(Prompt &p, int lane) {
        p.token = run(p.ids, p.count, true, nullptr, nullptr, lane, nullptr, 0, sample(p));
        p.lane = lane;
        p.reused = sequence().reused;
    }

    bool slice(Prompt &p) {
        require(p.ids && p.count > 0 && p.count <= capacity, "invalid prompt");
        int lane = p.lane == -1 ? findIdle(p.ids, p.count) : p.lane;
        select(lane);
        auto &seq = sequence();
        int save = seq.snapshotAt(p.count);
        auto s = stream.handle;
        const int limit = save ? save : p.count - int(p.count > chunk);
        if (pausedLane == -1) {
            require(!seq.length, "expected idle lane");
            auto hit = lookup(seq, p.ids, p.count);
            bool canYield = paused ? limit - hit.rows >= 1024 :
                            !rank && sequences.size() == 1 && limit - hit.rows > chunk;
            if (!canYield) {
                startOne(p, lane);
                return true;
            }
            for (int i = 0; i < p.count; ++i) require(unsigned(p.ids[i]) < Vocab, "invalid text token");
            if (p.sampling.temperature) (void)SamplingRows(&p.sampling, 1, 1);
            reserveContext(p.count);
            restore(hit);
            pausedDone = hit.rows;
            seq.length = -p.count; // reserved and not yet decodable
            p.lane = pausedLane = lane;
            nextLayer = 0;
            check(cudaMemcpyAsync(w.tokens, p.ids, p.count * sizeof(int), cudaMemcpyHostToDevice, s));
        }
        require(pausedLane == lane && seq.length == -p.count, "resume the same prompt");
        // The server reconstructs Prompt on each poll, including the last one.
        p.reused = seq.reused;
        // A single lane has no spill area for partial layers. Yield only at
        // full chunk boundaries, then use the normal joint checkpoint + tail.
        if (!paused) {
            if (limit - pausedDone > chunk) {
                execute(chunk, pausedDone + chunk, false);
                pausedDone += chunk;
                check(cudaStreamSynchronize(s));
                return false;
            }
            p.token = finishPrompt(p.ids, p.count, p.count, pausedDone, save, sample(p));
            pausedLane = -1;
            return true;
        }
        // Preserve the same projection cuts and final token as finishPrompt.
        int n = std::min(chunk, limit - pausedDone);
        const bool whole = !save && p.count <= chunk;
        if (!whole && n > 1 && n % ProjectionRows == 1) --n;
        if (n == 1) {
            execute(1, pausedDone + 1, false);
        } else {
            const int layers = int(seq.layers.size());
            const int rounds = 1 + n / (tp ? 256 : 1024);
            int stop = nextLayer + (layers + rounds - 1) / rounds;
            body(n, pausedDone + n, {.withHead = whole, .first = size_t(nextLayer), .stop = size_t(stop)});
            if (stop < layers) {
                nextLayer = stop;
                check(cudaStreamSynchronize(s));
                return false;
            }
        }
        nextLayer = 0;
        pausedDone += n;
        if (pausedDone < limit) {
            check(cudaStreamSynchronize(s));
            return false;
        }
        if (save) checkpoint(true);
        p.token = whole ? readToken(p.ids, p.count, 0, sample(p))
                        : finishPrompt(p.ids, p.count, p.count, pausedDone, save, sample(p));
        pausedLane = -1;
        return true;
    }

    void projectPrompts(const PrefillBatch &group, Lanes lanes, int total, int tail) {
        if (!total) return;
        body(total, 0, {.packed = &group});
        // Draft projections overwrite w.input. Keep target rows in
        // the idle mixer and replay each lane's original KV plan.
        static_assert(Queries >= Hidden);
        if (!depth) return;
        auto s = stream.handle;
        check(cudaMemcpyAsync(w.mix, w.input, total * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
        for (int j = 0; j < group.size; ++j) {
            const auto &span = group.spans[j];
            select(lanes[j]);
            draftPrefill(span.count - tail, w.mix + span.first * Hidden, tail);
        }
    }

    void finishCachedPrompts(Prompt *requests, Lanes lanes, const PrefillBatch &pack, const Sampling *params) {
        const int size = pack.size;
        auto s = stream.handle;
        // The rows after each checkpoint still share a set of weights.
        // Preserve the fused single-row path for the very last token.
        PrefillBatch suffix{};
        suffix.small = true;
        int total = 0;
        bool join = true;
        for (int j = 0; j < size; ++j) {
            const auto &span = pack.spans[j];
            select(lanes[j]);
            if (span.count) checkpoint(true);
            int done = span.end();
            int n = requests[j].count - done - 1;
            suffix.spans[j] = {span.layers, span.tokens, span.position, total, n, done};
            total += n;
            // Snapshots ending just before the last token have no suffix
            // matrix. They can still share one batched final projection.
            join &= n != 1 && total <= blas.capacity && ((n == 0) == (suffix.spans[0].count == 0));
        }
        suffix.size = size;
        // Freeze the prefix before launching the suffix. Its KV and
        // snapshot are read-only until the next request, so the host
        // copies can overlap the suffix on a separate stream.
        bool overlap = join && prefixCopy.handle;
        if (overlap) check(cudaStreamSynchronize(s));
        if (join) projectPrompts(suffix, lanes, total, 0);
        if (join) {
            // Unlike a Decode round, all shifted draft rows already
            // exist. Consume the final inputs without advancing twice.
            int end = 0;
            for (int j = 0; j < size; ++j) end = std::max(end, requests[j].count);
            body(size, end, {.lanes = lanes, .draftPrefilled = true});
        }
        if (overlap) {
            for (int j = 0; j < size; ++j) {
                select(lanes[j]);
                remember(requests[j].ids, suffix.spans[j].skip);
            }
        }
        int tokens[4];
        if (join) {
            if (params) sampleBatch(lanes, params, tokens);
            else check(cudaMemcpyAsync(tokens, batchChoices, size * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
        }
        for (int j = 0; j < size; ++j) {
            auto &p = requests[j];
            select(lanes[j]);
            int save = suffix.spans[j].skip;
            if (join) {
                require(unsigned(tokens[j]) < Vocab, "no finite logits");
                if (!overlap) remember(p.ids, save);
                p.token = tokens[j];
                sequence().length = p.count;
            } else {
                p.token = finishPrompt(p.ids, p.count, p.count, save, save, sample(p));
            }
        }
    }

    void finishFreshPrompts(Prompt *requests, Lanes lanes, const PrefillBatch &pack, const Sampling *params) {
        const int size = pack.size;
        auto s = stream.handle;
        // Every span has at least two rows. Gathering in ascending
        // order cannot overwrite a source that has yet to be read.
        for (int j = 0; j < size; ++j) {
            const auto &span = pack.spans[j];
            auto *last = (depth ? w.mix : w.input) + (span.first + span.count - 1) * Hidden;
            if (depth) check(cudaMemcpyAsync(draft.hidden + lanes[j] * Hidden, last,
                                             Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
            check(cudaMemcpyAsync(w.input + j * Hidden, last, Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
        }
        int k = bounds.codes ? requiredTopK(params, size) : 0;
        if (k) boundedHead(size, k);
        else vocabulary(size, s);
        int tokens[4];
        if (params) sampleBatch(lanes, params, tokens);
        else {
            Greedy<<<size, 1024, 0, s>>>(w, batchChoices);
            saveChoices(lanes);
            check(cudaMemcpyAsync(tokens, batchChoices, size * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        check(cudaStreamSynchronize(s));
        for (int j = 0; j < size; ++j) {
            require(unsigned(tokens[j]) < Vocab, "no finite logits");
            requests[j].token = tokens[j];
            sequences[lanes[j]].length = requests[j].count;
        }
    }

    int startPrompts(Prompt *requests, int count) {
        for (int j = 0; j < count; ++j) {
            const auto &p = requests[j];
            require(p.ids && p.count > 0 && p.count <= capacity, "invalid Nano prompt");
            for (int i = 0; i < p.count; ++i)
                require(p.ids[i] >= 0 && p.ids[i] < Vocab, "invalid Nano text token");
        }
        require(pausedLane == -1, "resume or release the paused prompt first");
        PrefillBatch pack{};
        int lanes[4], rows = 0;
        bool snapshot = false;
        PrefixHit hits[4];
        for (int j = 0; j < count; ++j) {
            const auto &p = requests[j];
            require(p.ids && p.count > 0 && p.count <= capacity, "invalid prompt");
            int id = p.lane == -1 ? findIdle(p.ids, p.count, Lanes(lanes, j)) : p.lane;
            if (id == -1 && j) break;
            require(id >= 0 && size_t(id) < sequences.size() && !sequences[id].length &&
                    std::find(lanes, lanes + j, id) == lanes + j, "expected distinct idle lanes");
            lanes[j] = id;
            const auto &seq = sequences[id];
            int save = seq.snapshotAt(p.count);
            hits[j] = lookup(seq, p.ids, p.count);
            int skip = hits[j].rows;
            int n = save ? save - skip : p.count;
            const bool small = n <= PrefillBatch::SmallRows;
            // Repeated prompts may already be at the snapshot boundary.
            // Keep these together so no zero-sized span reaches a kernel.
            if (rank || n == 1 || n > chunk || rows + n > blas.capacity || (j + 1) * Selected > slots ||
                (j && (snapshot != bool(save) || pack.small != small || (rows == 0) != (n == 0)))) break;
            pack.small = small;
            snapshot = save != 0;
            pack.spans[j] = {seq.layers.data(), seq.tokens, seq.position, rows, n, skip};
            rows += n;
            ++pack.size;
        }
        if (pack.size < 2) {
            startOne(requests[0], lanes[0]);
            return 1;
        }
        auto s = stream.handle;
        int size = pack.size;
        Sampling params[4];
        bool sampling = false;
        for (int j = 0; j < size; ++j) {
            const auto &p = requests[j];
            for (int i = 0; i < p.count; ++i) require(unsigned(p.ids[i]) < Vocab, "invalid text token");
            params[j] = p.sampling;
            sampling |= sample(p) != nullptr;
        }
        if (sampling) (void)SamplingRows(params, size, 1);
        for (int j = 0; j < size; ++j) {
            const auto &p = requests[j];
            select(lanes[j]);
            reserveContext(p.count);
            restore(hits[j]);
            check(cudaMemcpyAsync(w.tokens, p.ids, p.count * sizeof(int), cudaMemcpyHostToDevice, s));
        }
        Lanes batchLanes(lanes, size);
        projectPrompts(pack, batchLanes, rows, snapshot ? 0 : 1);
        if (snapshot) finishCachedPrompts(requests, batchLanes, pack, sampling ? params : nullptr);
        else finishFreshPrompts(requests, batchLanes, pack, sampling ? params : nullptr);
        for (int j = 0; j < size; ++j) {
            requests[j].lane = lanes[j];
            requests[j].reused = pack.spans[j].skip;
        }
        return size;
    }

};

Engine *open(const Config &cfg) { return openReplica(cfg, -1); }

Engine *openReplica(const Config &cfg, int fd) {
    require(fd < 0 || (cfg.tensor < 0 && cfg.pipeline < 0), "replicas require independent devices");
    require(cfg.directory && cfg.pipeline != cfg.device, "missing directory or duplicate device");
    DeviceGuard guard(cfg.device);
    auto create = [&](int id,int rank) {
        return new Engine(cfg,id,rank,fd);
    };
    std::unique_ptr<Engine> engine(create(cfg.device,cfg.pipeline<0?0:1));
    if (cfg.pipeline>=0) {
        DeviceGuard peer(cfg.pipeline);
        engine->attach(create(cfg.pipeline,2));
    }
    return engine.release();
}

static thread_local std::string lastError;

// The C API never propagates exceptions across the Python boundary.
template<class Fn>
int withSession(Engine *model, Fn fn) {
    try {
        require(model != nullptr, "missing handle");
        DeviceGuard guard(model->device);
        return fn();
    } catch (const std::exception &e) {
        lastError = e.what();
        return -1;
    }
}
} // namespace fastllm::mistral5

extern "C" {
using namespace fastllm::mistral5;

const char *fastllm_nano_error() { return lastError.c_str(); }

void *fastllm_nano_open_v3(const char *directory, int device, int capacity, int slots, int hot,
                        int prefix, unsigned long long budget, int batch, int records,
                        unsigned long long prefixBytes, unsigned long long hostBytes, int prefill,
                        int peer, int mtp, int tensorPeer, int backend) {
    try {
        require(directory, "missing model directory");
        Config cfg;
        cfg.directory = directory;
        cfg.device = device;
        cfg.maxTokens = capacity;
        cfg.slots = slots;
        cfg.residentTokens = hot;
        cfg.prefillTokens = prefill;
        cfg.prefix = prefix != 0;
        cfg.budget = budget;
        cfg.batch = batch;
        cfg.records = records;
        cfg.prefixBytes = prefixBytes;
        cfg.hostBytes = hostBytes;
        cfg.pipeline = peer;
        cfg.mtp = mtp;
        cfg.tensor = tensorPeer;
        cfg.backend = backend;
        return fastllm::mistral5::open(cfg);
    } catch (const std::exception &e) {
        lastError = e.what();
        return nullptr;
    }
}

int fastllm_nano_decode_width(Engine *model) {
    return withSession(model, [&] { return model->decodeWidth(); });
}

int fastllm_nano_draft_stats(Engine *model, unsigned long long *out) {
    return withSession(model, [&] {
        require(out, "missing draft counters");
        auto counters = model->draftStats();
        out[0] = counters.drafted;
        out[1] = counters.accepted;
        return 0;
    });
}

int fastllm_nano_release(Engine *model, int lane) {
    return withSession(model, [&] {
        model->release(lane);
        return 0;
    });
}

int fastllm_nano_stats(Engine *model, unsigned long long *out) {
    return withSession(model, [&] {
        require(out, "missing stats");
        model->readStats(out);
        return 0;
    });
}

int fastllm_nano_encode_image(Engine *model, const float *pixels, int width, int height,
                              int offset, int total, const void **out) {
    return withSession(model, [&] {
        require(out, "missing image output");
        *out = model->encode(pixels, width, height, offset, total);
        return 0;
    });
}

int fastllm_nano_step(Engine *model, int lane, const int *ids, int count, int fresh, float *logits,
                      unsigned short *residuals, const BF *images, int imageRows, const Sampling *params) {
    return withSession(model, [&] {
        std::lock_guard<std::mutex> lock(model->lock);
        return model->run(ids, count, fresh, logits, residuals, lane, images, imageRows, params);
    });
}

int fastllm_nano_prefill(Engine *model, Prompt *requests, int count) {
    return withSession(model, [&] {
        require(requests && count > 0 && count <= 4, "invalid Nano prompt batch");
        std::lock_guard<std::mutex> lock(model->lock);
        return model->startPrompts(requests, count);
    });
}

int fastllm_nano_batch(Engine *model, int count, const int *lanes, int *out, const Sampling *params) {
    return withSession(model, [&] {
        require(lanes && out && count >= 2 && count <= model->decodeWidth(), "invalid batch");
        std::lock_guard<std::mutex> lock(model->lock);
        model->decodeBatch(Lanes(lanes, count), out, params);
        return 0;
    });
}

int fastllm_nano_speculate(Engine *model, int count, const int *lanes, int limit, float minP,
                          int *out, int *counts, const Sampling *params) {
    return withSession(model, [&] {
        require(out && counts && lanes && count >= 1 && count <= model->decodeWidth(), "missing speculative buffers");
        return model->speculate(Lanes(lanes, count), limit, minP, out, counts, params);
    });
}

void fastllm_nano_free(Engine *model) {
    if (!model) return;
    withSession(model, [&] {
        delete model;
        return 0;
    });
}
}
