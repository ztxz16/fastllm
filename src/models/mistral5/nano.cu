// CUDA Graph runner for Mistral's consolidated Nano preview.
// Architecture: github.com/mistral/Mistral5-NemoChonk-Preview (16916ca).
#include "prefill.cuh"
#include "mtp.cuh"
#include "batch.cuh"
#include "mtp_sampling.cuh"
#include "kvmem.h"
#include "utils/adaptive_draft.h"

#include <algorithm>
#include <chrono>
#include <list>
#include <mutex>

namespace fastllm::mistral5 {

__device__ inline int warpMin(int x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

__global__ void Greedy(Work w, int *choices = nullptr, float *peaks = nullptr) {
    w.logits += blockIdx.x * Vocab;
    int t = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = Vocab;
    for (int i = t; i < Vocab; i += blockDim.x) {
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
            if (choices) choices[blockIdx.x] = winner;
            else w.tokens[*w.position] = winner;
        }
    }
    if (peaks) {
        __syncthreads();
        float peak = w.logits[min(choices[blockIdx.x], Vocab - 1)], mass = 0.f;
        for (int i = t; i < Vocab; i += blockDim.x) mass += expf(w.logits[i] - peak);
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

struct Graph {
    cudaGraphExec_t executable = nullptr;
    Graph() = default;
    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    Graph(Graph &&other) noexcept : executable(other.executable) { other.executable = nullptr; }
    ~Graph() { if (executable) cudaGraphExecDestroy(executable); }
};

struct Stream {
    cudaStream_t handle = nullptr;
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

// Only mutable sequence state is replicated. Weights, expert slots and
// temporary projections belong to the same ordered execution stream.
struct Sequence {
    // [hybrid][context bucket]. The last prefill bucket bounds cold
    // reads by the expert scratch size, irrespective of the KV budget.
    Graph decode[2][3], prefill[2][4];
    std::vector<Layer> layers;
    int length = 0, reused = 0;
    int *position = nullptr, *tokens = nullptr;
    unsigned char *snapshot = nullptr;
    std::vector<int> prefix;
};

struct PrefixRecord {
    std::vector<int> ids;
    std::vector<unsigned char> data;
};

// Compare time per committed token at each concurrency, including proposal
// and rollback. Ignore the first sample for each path (graph construction).
struct BatchCost {
    struct Sample {
        double ms = 0, output = 0;
        int count = 0;
        void observe(double elapsed, int tokens, bool single) {
            if (++count == 1) return;
            if (single) {
                // A long, successful round commits more tokens. Average the
                // two totals separately so one rejection has the right weight.
                double weight = count <= 5 ? 1.0 / (count - 1) : 0.125;
                if (ms) elapsed = std::min(elapsed, 2 * ms);
                ms += weight * (elapsed - ms);
                output += weight * (tokens - output);
                return;
            }
            double value = elapsed / tokens;
            if (count <= 4) ms = ms ? std::min(ms, value) : value;
            else ms += 0.2 * (std::min(value, 2 * ms) - ms);
        }
    } plain, speculative;

    bool usePlain(bool single) const {
        if (plain.count < 3) return true;
        if (speculative.count < 4) return false;
        // Probe the other path periodically as content and acceptance change.
        if (single) {
            // Re-evaluate soon when code follows low-acceptance prose.
            int round = plain.count + speculative.count;
            if (plain.ms * speculative.output < speculative.ms) return round % 5 != 0;
            return round % 64 == 0;
        }
        bool preferPlain = plain.ms < speculative.ms;
        return (plain.count + speculative.count) % 32 ? preferPlain : !preferPlain;
    }
};

class Nano {
    std::unique_ptr<TensorParallel> tp;
    int rank = 0;
    int depth = 0;
    Draft draft{};
    Sampler sampler;
    AdaptiveDraftWindow windows[2][4];
    BatchCost costs[2][4];
    std::map<std::vector<int>, Graph> batchGraphs;
    int *batchChoices = nullptr;
    BF *wire = nullptr;
    Connection previous{};
    Nano *second = nullptr;
    Storage gpu;
    Stream stream;
    Blas blas;
    std::vector<Sequence> sequences;
    std::vector<int> reserved;
    int current = 0;
    std::list<PrefixRecord> saved;
    size_t savedBytes = 0, prefixBudget = 0;
    int prefixRecords = 0;
    BF *poolEnd = nullptr;
    size_t snapshotBytes = 0;
    bool warmed = false;
    int active = 0, maxSlots = 0;
    int *liveSpan = nullptr;
    size_t kvBytes = 0, slotBytes = 0;
    Work w{};
    BF *embedding;
    VocabHead head;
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

    // Tile flattened verification rows into the existing 2/3/4-row GEMVs.
    // Avoid a one-row tail so every projection uses the same FMA order.
    template<class Fn>
    void tiles(int n, Fn fn) {
        for (int j = 0; j < n;) {
            int count = n - j == 5 ? 3 : std::min(n - j, 4);
            Work row = w.row(j);
            row.logits += j * Vocab;
            fn(row, count);
            j += count;
        }
    }

    template<bool ShortcutOnly = false>
    void project(Layer l, int n, cudaStream_t s) {
        int rows = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
        int blocks = (rows + (l.gateDown ? Experts + Latent : 0)) / Warps;
        tiles(n, [&](Work row, int count) {
            if (!ShortcutOnly && l.peerKeys) {
                if (count == 1)
                    tp->project<1>(row, l, s);
                else if (count == 2)
                    tp->project<2>(row, l, s);
                else if (count == 3)
                    tp->project<3>(row, l, s);
                else
                    tp->project<4>(row, l, s);
            } else if (count == 1)
                BatchProject<1, ShortcutOnly><<<blocks, Threads, 0, s>>>(row, l);
            else if (count == 2)
                BatchProject<2, ShortcutOnly><<<blocks, Threads, 0, s>>>(row, l);
            else if (count == 3)
                BatchProject<3, ShortcutOnly><<<blocks, Threads, 0, s>>>(row, l);
            else
                BatchProject<4, ShortcutOnly><<<blocks, Threads, 0, s>>>(row, l);
        });
    }

    template<int N>
    static void vocabTile(Work row, VocabHead weight, int blocks, cudaStream_t s, int stride) {
        if (weight.plain)
            BatchVocabulary<N><<<blocks, Threads, 0, s>>>(row, weight.plain, stride);
        else
            PackedVocabulary<N><<<blocks, Threads, 0, s>>>(row, weight.rows, weight.data, stride);
    }

    void vocabulary(int n, cudaStream_t s, int first = 0) {
        const int blocks = (tp ? Vocab / 2 : Vocab) / Warps;
        tiles(n, [&](Work row, int count) {
            row.input += first * Hidden;
            auto launch = [&](Work part, VocabHead weight, cudaStream_t stream, int stride) {
                if (count == 1) vocabTile<1>(part, weight, blocks, stream, stride);
                else if (count == 2) vocabTile<2>(part, weight, blocks, stream, stride);
                else if (count == 3) vocabTile<3>(part, weight, blocks, stream, stride);
                else vocabTile<4>(part, weight, blocks, stream, stride);
            };
            if (tp) tp->vocabulary(row, head, count, s, launch);
            else launch(row, head, s, Vocab);
        });
    }

    // Each time step interleaves the lanes. Copy only this lane's rows.
    void transferPrefix(PrefixRecord &rec, bool save) {
        size_t n = rec.ids.size() - (depth != 0);
        auto *p = rec.data.data();
        auto copy = [&](void *live, size_t size) {
            check(cudaMemcpyAsync(save ? p : live, save ? live : p, size, cudaMemcpyDefault, stream.handle));
            p += size;
        };
        copy(sequence().snapshot, snapshotBytes);
        size_t rows = std::min(n, size_t(hot)), pitch = kvBytes * sequences.size();
        auto *live = reinterpret_cast<unsigned char *>(poolEnd) - (current + 1) * kvBytes - (rows - 1) * pitch;
        check(cudaMemcpy2DAsync(save ? p : live, save ? kvBytes : pitch, save ? live : p,
                                save ? pitch : kvBytes, kvBytes, rows, cudaMemcpyDefault, stream.handle));
        p += rows * kvBytes;
        for (auto &l : sequence().layers) if (!l.state) {
            copy(l.index, n * Index * sizeof(BF));
            if (n > size_t(hot)) copy(l.cold, (n - hot) * 2 * Head * sizeof(BF));
        }
        if (depth) {
            auto l = draftLayer(current);
            copy(l.kv - (n - 1) * 2 * Head, n * 2 * Head * sizeof(BF));
            copy(l.index, n * Index * sizeof(BF));
        }
        check(cudaStreamSynchronize(stream.handle));
    }

    void remember() {
        const auto &prefix = sequence().prefix;
        if (!prefixRecords || prefix.empty()) return;
        size_t bytes = snapshotBytes + (prefix.size() - (depth != 0)) *
                       (kvBytes + kvBytes / 4 + (depth ? CacheRow * sizeof(BF) : 0));
        if (bytes > prefixBudget) return;
        for (auto it = saved.begin(); it != saved.end(); ++it) {
            if (it->ids == prefix) {
                saved.splice(saved.begin(), saved, it);
                return;
            }
        }
        while (saved.size() >= size_t(prefixRecords) || savedBytes + bytes > prefixBudget) {
            savedBytes -= saved.back().data.size();
            saved.pop_back();
        }
        PrefixRecord rec{prefix, std::vector<unsigned char>(bytes)};
        transferPrefix(rec, true);
        saved.emplace_front(std::move(rec));
        savedBytes += bytes;
    }

    void checkpoint(bool save) {
        auto *p = sequence().snapshot;
        auto transfer = [&](void *live, size_t bytes) {
            check(cudaMemcpyAsync(save ? p : live, save ? live : p, bytes,
                                  cudaMemcpyDeviceToDevice, stream.handle));
            p += bytes;
        };
        transfer(w.position, sizeof(int));
        for (const auto &l : sequence().layers) {
            if (!l.state) continue;
            transfer(l.state, StateBytes);
            transfer(l.history, HistoryBytes);
        }
    }
    static constexpr int Threads = 128, Warps = Threads / 32;

    template<int Dim>
    void ffn(Layer l, cudaStream_t s, int n) {
        constexpr bool moe = Dim == ExpertDim;
        if (l.peerUp) return tp->sharedFFN<Dim>(w, l, n, s);
        constexpr int rows = Dim + (moe ? Selected * Latent : 0);
        int localRows = l.localShard.data ? Dim : rows;
        SharedAndDown<Dim><<<dim3(localRows / Warps, 1, n), Threads, 0, s>>>(w, l);
        PrepareDown<false><<<dim3(Dim / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
        constexpr int size = (moe ? 2 : 1) * Hidden / Warps;
        if (n == 1) FinishFFN<Dim><<<size, Threads, 0, s>>>(w, l);
        else tiles(n, [&](Work row, int count) {
            if (count == 2) BatchFinish<2><<<size, Threads, 0, s>>>(row, l);
            else if (count == 3) BatchFinish<3><<<size, Threads, 0, s>>>(row, l);
            else BatchFinish<4><<<size, Threads, 0, s>>>(row, l);
        });
    }

    Layer draftLayer(int id) const {
        Layer l = draft.layer;
        l.kv += size_t(id) * capacity * 2 * Head;
        l.index += size_t(id) * capacity * Index;
        return l;
    }

    // Shift token embeddings by one against the target activations. Populate
    // draft KV for all prompt rows except the final one, which starts round 1.
    void draftPrefill(int n, const BF *hidden, int tail = 0) {
        Layer l = draftLayer(current);
        Work d = w;
        auto s = stream.handle;
        // The combined prompt has advanced the target past the last
        // hidden row. Only rows with a known next embedding enter draft KV.
        DraftInput<<<dim3(2, 1, n), 768, 0, s>>>(w, draft, embedding, hidden, nullptr, tail);
        blas.gemm(n, Hidden, 2 * Hidden, draft.linear, w.shortcut, w.residual);
        DraftNorm<0><<<dim3(1, 1, n), 768, 0, s>>>(w, l, l.mixer.norm);
        blas.gemm(n, Head * 2, Hidden, l.project + Queries * Hidden, w.input,
                  w.projected + Queries, Hidden, GDP);
        blas.gemm(n, Index, Hidden, l.project + (QKV + 4 * Index) * Hidden, w.shortcut + Hidden,
                  w.projected + QKV + 4 * Index, 2 * Hidden, GDP);
        d.position = draft.position;
        DraftCachePosition<<<1, 1, 0, s>>>(d.position, w.position, n + tail);
        SparseCache<<<dim3(9, 1, n), Experts, 0, s>>>(d, l);
    }

    void projectDraft(int batch) {
        auto s = stream.handle;
        auto l = draft.layer;
        DraftLinear<<<dim3(Hidden / Warps, batch), Threads, 0, s>>>(w, draft.linear);
        DraftNorm<0><<<dim3(1, 1, batch), 768, 0, s>>>(w, l, l.mixer.norm);
        if (batch == 1) Project<false><<<(Sparse + Experts + Latent) / Warps, Threads, 0, s>>>(w, l);
        else project(l, batch, s);
    }

    // Ordinary decoding with MTP loaded still commits one shifted draft KV
    // row. This lets an active lane switch back to speculation in any batch.
    void advanceDraft(const std::vector<int> &lanes) {
        auto s = stream.handle;
        int n = int(lanes.size());
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, draft.hidden + id * Hidden);
        }
        projectDraft(n);
        for (int j = 0; j < n; ++j) {
            int id = lanes[j];
            Work row = laneWork(id, j);
            DraftCachePosition<<<1, 1, 0, s>>>(draft.position + j, row.position, 1);
            row.position = draft.position + j;
            SparseCache<<<9, Experts, 0, s>>>(row, draftLayer(id));
        }
    }

    void body(int n, int end, BF *trace, bool withHead = true, bool verify = false,
              const std::vector<int> *lanes = nullptr) {
        dim3 rows(1, 1, n);
        cudaStream_t s = stream.handle;
        Connection prev = previous;
        const auto &layers = sequence().layers;
        int stateIndex = 0;
        int batch = lanes ? int(lanes->size()) : 1;
        int width = n / batch;
        if (lanes && depth && !verify) advanceDraft(*lanes);
        const BF *lastResidual = trace ? w.residual + (n - 1) * Streams * Hidden : nullptr;
        const int span = active == Experts ? Experts : slots;
        bool extra = rank == 2;
        if (rank == 2) PipelineBoundary<false><<<dim3(Boundary / 256, n), 256, 0, s>>>(w, wire);
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto &l = layers[i];
            bool moe = l.gateDown != nullptr;
            if (i == 0 && lanes && rank != 2) {
                for (int j = 0; j < batch; ++j) {
                    Work row = laneWork((*lanes)[j], j * width);
                    WideRead<true, false, false><<<dim3(1, 1, width), 768, 0, s>>>(row, prev, l.mixer, l.shortcut,
                        embedding, nullptr, nullptr, false);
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
            int outRows = Hidden + (moe && !tp ? Selected * ExpertDim : 0);
            bool fuseMixer = n == 1 && !lanes && moe && l.peerUp;
            const bool fill = moe && active < Experts;
            const bool overlap = fill && l.peerUp && caches[i].hostRow && (lanes || n == 1);
            Layer mixer = l;
            if (overlap) {
                // Routing only reads the shortcut. Both ranks can swap
                // experts while the mixer consumes the other input.
                if (lanes) project<true>(l, n, s);
                else Project<false, true><<<(Experts + Latent) / Warps, Threads, 0, s>>>(w, l);
                Router<<<n, Experts, 0, s>>>(w, l);
                caches[i].startDecode(w, l, n, s);
                mixer.gateDown = nullptr;
                mixer.routerBias = nullptr;
            }
            if (lanes) {
                project(mixer, n, s);
                // Independent recurrences and causal attention for each request.
                // The verification snapshots use a fixed lane stride even when
                // the adaptive window shortens this round.
                for (int j = 0; j < batch; ++j) {
                    int id = (*lanes)[j];
                    auto layer = sequences[id].layers[i];
                    layer.routerBias = mixer.routerBias;
                    Work row = laneWork(id, j * width);
                    if (!l.state) {
                        sparseAttention(row, layer, width, end, s, false, overlap && end > ParallelSelectionMin);
                    } else if (verify) {
                        size_t offset = (j * RecurrentLayers + stateIndex) * depth;
                        Convolve<<<(Conv + 255) / 256, 256, 0, s>>>(row, layer, width, draft.histories + offset * Conv * 3);
                        if (mixer.gateDown) Router<<<width, Experts, 0, s>>>(row, layer);
                        DeltaProduct<true><<<dim3(Heads, V / RowsPerBlock), RowsPerBlock * 32, 0, s>>>(
                            row, layer, width, draft.states + offset * Heads * V * K);
                        NormalizeHeads<<<dim3(Heads / 4, width), 128, 0, s>>>(row, layer.oNorm);
                    } else {
                        Convolve<<<(Conv + 255) / 256, 256, 0, s>>>(row, layer, 1);
                        DeltaProduct<false><<<Heads + int(mixer.gateDown != nullptr), Experts, 0, s>>>(row, layer, 1);
                    }
                }
                stateIndex += l.state != nullptr;
                if (fill && !overlap) caches[i].ensure(l, w.routes, Selected * n, s);
                if (tp) {
                    // The tensor-parallel experts run separately. Share
                    // the output projection across all verification rows.
                    if (l.state) blas.gemv<Heads * V>(n, Hidden, l.output, w.mix, w.update, Queries, Hidden);
                    else blas.gemv<Queries>(n, Hidden, l.output, w.mix, w.update, Queries, Hidden);
                } else if (l.state)
                    OutputAndExperts<Heads * V><<<dim3(outRows / Warps, 1, n), Threads, 0, s>>>(w, l);
                else OutputAndExperts<Queries><<<dim3(outRows / Warps, 1, n), Threads, 0, s>>>(w, l);
            } else if (n > 1) {
                prefillWithCache(blas, w, l, n, end, s, tp.get(), caches[i]);
            } else {
                int routes = mixer.gateDown ? Experts + Latent : 0;
                if (mixer.state) {
                    if (mixer.peerKeys) {
                        tp->project<1>(w, mixer, s);
                        Convolve<<<(Conv + 255) / 256, 256, 0, s>>>(w, mixer, 1);
                    } else
                        Project<true><<<(GDP + routes) / Warps, Threads, 0, s>>>(w, mixer);
                    DeltaProduct<false><<<Heads + int(routes != 0), Experts, 0, s>>>(w, mixer, 1);
                } else {
                    Project<false><<<(Sparse + routes) / Warps, Threads, 0, s>>>(w, mixer);
                    sparseAttention(w, mixer, 1, end, s, false, overlap && end > ParallelSelectionMin);
                }
                if (fill && !overlap) caches[i].ensure(l, w.routes, Selected, s);
                if (!fuseMixer) {
                    if (l.state) OutputAndExperts<Heads * V><<<outRows / Warps, Threads, 0, s>>>(w, l);
                    else OutputAndExperts<Queries><<<outRows / Warps, Threads, 0, s>>>(w, l);
                }
            }
            if (overlap) caches[i].finishFill(s);
            if (tp && moe && (n == 1 || lanes)) tp->experts<false>(w, l, n, Selected * n, s, fuseMixer);
            if (l.up) {
                WideRead<false, true, false><<<rows, 768, 0, s>>>(w, l.mixer, l.ffn, {}, nullptr, nullptr, nullptr, false);
                if (n > 1 && !lanes)
                    prefillFFN(blas, w, l, n, s, caches[i], span, tp.get());
                else if (moe) ffn<ExpertDim>(l, s, n);
                else ffn<DenseDim>(l, s, n);
            }
            prev = l.up ? l.ffn : l.mixer;
            extra = moe;
        }
        if (rank == 1) {
            // A multi-request step commits each lane only after the peer's
            // vocabulary projection, when the chosen tokens are available.
            Work boundary = w;
            if (lanes) boundary.position = nullptr;
            PipelineBoundary<true><<<dim3(Boundary / 256, n), 256, 0, s>>>(boundary, wire);
            check(cudaGetLastError());
            return;
        }
        if (lanes) {
            for (int j = 0; j < batch; ++j) {
                Work row = laneWork((*lanes)[j], j * width);
                WideRead<false, false, false><<<dim3(1, 1, width), 768, 0, s>>>(row, prev, final, {}, nullptr, nullptr, nullptr, extra);
            }
        } else WideRead<false, false, false><<<rows, 768, 0, s>>>(w, prev, final, {}, nullptr, nullptr, nullptr, extra);
        if (trace) check(cudaMemcpyAsync(trace + (layers.size()-1) * Streams * Hidden, lastResidual,
            Streams * Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
        if (lanes) {
            vocabulary(n, s);
            Greedy<<<n, 1024, 0, s>>>(w, verify ? draft.choices : batchChoices);
            if (!verify) {
                for (int j = 0; j < n; ++j) {
                    int id = (*lanes)[j];
                    if (depth) check(cudaMemcpyAsync(draft.hidden + id * Hidden, w.input + j * Hidden,
                                                    Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                    SaveToken<<<1, 1, 0, s>>>(sequences[id].position, sequences[id].tokens, batchChoices + j);
                }
            }
        } else if (withHead) {
            vocabulary(1, s, n - 1);
            Greedy<<<1, 1024, 0, s>>>(w);
            if (depth) {
                check(cudaMemcpyAsync(draft.hidden + current * Hidden, w.input + (n - 1) * Hidden,
                                      Hidden * sizeof(BF), cudaMemcpyDeviceToDevice, s));
                if (n > 1) draftPrefill(n - 1, w.input, 1);
            }
        } else if (depth) draftPrefill(n, w.input);
        check(cudaGetLastError());
    }

    void capture(Graph &graph, int end, int n, bool verify = false,
                 const std::vector<int> *lanes = nullptr) {
        cudaGraph_t g = nullptr;
        check(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal));
        try {
            body(n, end, nullptr, n == 1, verify, lanes);
        } catch (...) {
            cudaStreamEndCapture(stream.handle, &g);
            if (g) cudaGraphDestroy(g);
            throw;
        }
        check(cudaStreamEndCapture(stream.handle, &g));
        auto status = cudaGraphInstantiate(&graph.executable, g, 0);
        cudaGraphDestroy(g);
        check(status);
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
        // One two-int span shared by all layers and captured graphs.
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
    Nano(int dev, const std::string &dir, const KvMemConfig &kv, int expertSlots,
         bool savePrefix, size_t budget, int batch, int records, size_t prefixBytes,
         int stage, int mtp, int tensorPeer, int backend)
        : capacity(kv.maxTokens), slots(expertSlots), hot(kv.enabled ? kv.residentTokens : capacity), device(dev) {
        size_t freeBytes, totalBytes;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        require(slots >= Selected && slots <= Experts, "expert slots must be in [10,512]");
        require(capacity > 0 && capacity <= 1048576, "context must be in [1, 1048576]");
        require(batch > 0 && batch <= 128 && records >= 0, "invalid concurrency or cache limit");
        require(hot > 0 && hot <= capacity, "invalid resident KV length");
        constexpr size_t kvRowBytes = 8 * 2 * Head * sizeof(BF);
        require(size_t(capacity - hot) * batch * kvRowBytes <= kv.hostBytes,
                "KVMem host budget cannot hold all cold rows");
        require(kv.prefillTokens >= ProjectionRows && kv.prefillTokens <= MaxPrefill &&
                kv.prefillTokens % ProjectionRows == 0, "invalid prefill_tokens");
        sequences.resize(batch);
        reserved.resize(batch);
        rank = stage;
        if (tensorPeer >= 0) {
            require(!rank && tensorPeer != device, "TP requires distinct devices and no pipeline parallelism");
            tp = std::make_unique<TensorParallel>(device, tensorPeer, backend);
        }
        require(mtp >= 0 && mtp <= 3 && !(mtp && rank), "MTP supports depth 1-3 without pipeline parallelism");
        depth = mtp;
        prefixRecords = records;
        prefixBudget = prefixBytes;
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device));
        require(prop.major * 10 + prop.minor >= 75, "requires SM75 or newer");
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, TensorExpert<true>));
        int target = prop.major == 7 ? 75 : 80;
        require(attr.binaryVersion >= target && attr.ptxVersion >= target, "incompatible Nano CUDA build");
        check(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking));
        stats = gpu.make<unsigned long long>(2);
        check(cudaMemset(stats, 0, 2 * sizeof(unsigned long long)));
        Checkpoint ckpt(gpu, dir);
        if (depth) {
            draft.load(ckpt, gpu, capacity, batch, depth);
            sampler.init(gpu, depth, batch);
        }
        if (rank != 2) {
            // For a hybrid TP pair, fetching the selected embedding rows from
            // mapped memory leaves more room for permanently resident experts.
            size_t experts = std::count(ckpt.pattern.begin(), ckpt.pattern.end(), 'E');
            bool hybrid = tp && !tp->nccl && prop.major == 7 &&
                          totalBytes < experts * Experts * ExpertBytes / 2 + size_t(Vocab) * Hidden * sizeof(BF);
            embedding = hybrid ? ckpt.mappedEmbedding() : ckpt.bf("tok_embeddings.weight", Vocab, Hidden);
        }
        if (rank != 1) {
            if (tp) head = ckpt.vocabShard(gpu, 0, prop);
            else head.plain = ckpt.bf("output.weight", Vocab, Hidden);
            final = {ckpt.bf("wide_residual_readout.read_logit", Streams), ckpt.bf("norm.weight", Hidden)};
        }
        if (rank == 2) previous = ckpt.boundary(34);
        // Keep the original workspace for tight budgets and small sessions.
        chunk = budget || expertSlots < Experts
                    ? ProjectionRows
                    : std::clamp(capacity / ProjectionRows * ProjectionRows, ProjectionRows, kv.prefillTokens);
        if (tp) tp->init(ckpt, chunk, budget, gpu);
        auto &layers = sequence().layers;
        std::vector<int> source;
        size_t moeLayers = 0, recurrent = 0;
        for (int i = 0; i < int(ckpt.pattern.size()); ++i) {
            if ((rank == 1 && i >= 36) || (rank == 2 && i < 36)) continue;
            if (ckpt.pattern[i] != 'M' && ckpt.pattern[i] != '*') continue;
            source.push_back(i);
            layers.push_back(ckpt.load(i, capacity, hot, rank ? 4 : 8, 1, tp && tp->splitDense ? &tp->storage : nullptr,
                                       tensorPeer));
            moeLayers += layers.back().gateDown != nullptr;
            recurrent += layers.back().state != nullptr;
        }
        require(!depth || recurrent == RecurrentLayers, "invalid MTP state layout");
        snapshotBytes = sizeof(int) + recurrent * (HistoryBytes + StateBytes);
        check(cudaStreamSynchronize(nullptr));
        if (hot < capacity) w.stage = gpu.make<BF>(size_t(StageRows) * Top * 2 * Head);
        int maxRoutes = chunk * Selected;
        if (rank) wire = gpu.make<BF>(chunk * Boundary);
        w.jobs = gpu.make<Job>(maxJobs(maxRoutes));
        w.numJobs = gpu.make<int>(1);
        w.images = gpu.make<const BF *>(1);
        w.routes = gpu.make<int>(maxRoutes);
        w.order = gpu.make<int>(maxRoutes);
        if (budget || tp || expertSlots < Experts) w.sorted = gpu.make<int>(maxRoutes);
        w.indices = gpu.make<int>(chunk * Top);
        w.residual = gpu.make<BF>(chunk * Streams * Hidden);
        w.input = gpu.make<BF>(chunk * Hidden);
        w.shortcut = gpu.make<BF>(chunk * 2 * Hidden);
        w.indexQ = gpu.make<BF>(chunk * Hidden);
        w.projected = gpu.make<BF>(chunk * GDP);
        w.mix = gpu.make<BF>(chunk * Queries);
        w.update = gpu.make<BF>(chunk * Hidden);
        w.extra = gpu.make<BF>(chunk * Hidden);
        w.latent = gpu.make<BF>(chunk * Latent);
        w.expertUp = gpu.make<BF>(chunk * Selected * ExpertDim);
        w.expertDown = gpu.make<BF>(chunk * Selected * Latent);
        w.sharedUp = gpu.make<BF>(chunk * DenseDim);
        w.router = gpu.make<float>(chunk * Experts);
        w.weights = gpu.make<float>(chunk * Selected);
        w.scores = gpu.make<unsigned>(size_t(capacity) * ProjectionRows);
        w.parts = gpu.make<float>(ProjectionRows * AttnHeads * Splits * (Head + 2));
        w.logits = gpu.make<float>(Vocab * (1 + depth) * std::min(batch, 4));
        if (batch > 1) batchChoices = gpu.make<int>(4);
        w.capacity = capacity;
        if (tp && tp->splitDense) {
            tp->ownerGemm.init(gpu, stream.handle);
            blas.engine = &tp->ownerGemm;
        }
        blas.init(stream.handle);
        if (!tp && !budget && expertSlots == Experts)
            blas.overlap(gpu.make<BF>(chunk * Heads * sizeof(GdpInputs) / sizeof(BF)));
        kvBytes = (layers.size() - recurrent) * 2 * Head * sizeof(BF);
        slotBytes = moeLayers * ExpertBytes;
        size_t kvPool = batch * size_t(hot) * kvBytes;
        for (int i = 0; i < batch; ++i) {
            auto &seq = sequences[i];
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
        select(0);
        const bool compactCache = prop.major == 7 && (hot < capacity || (tp && tp->splitDense));
        if (budget || tp) {
            // Leave room for CUDA graphs, cuBLAS, registration and allocator
            // overhead. The configured budget limits this session's allocations.
            constexpr size_t reserve = 1024ull << 20;
            size_t available = budget ? std::min(freeBytes, budget) : freeBytes;
            size_t cacheBytes = Experts * 24 + 12;
            if (compactCache) cacheBytes += 2 * Experts * sizeof(int);
            size_t fixed = gpu.bytes + kvPool + reserve + moeLayers * cacheBytes + 2 * sizeof(int);
            if (tp) {
                size_t peerFixed = tp->storage.bytes + reserve;
                require(available > fixed && tp->available > peerFixed, "TP budget too small for fixed weights");
                size_t peerBytes = tp->available - peerFixed;
                tp->balance((available - fixed) / moeLayers, peerBytes / moeLayers, expertSlots);
                slotBytes = moeLayers * tp->local.bytes();
                size_t peerSlots = peerBytes / (moeLayers * tp->pool.bytes());
                require(peerSlots >= Selected, "TP peer has insufficient memory");
                expertSlots = int(std::min(size_t(expertSlots), peerSlots));
            }
            require(available >= fixed + Selected * slotBytes,
                    "GPU budget too small for ten experts per layer and fixed weights");
            slots = int(std::min(size_t(expertSlots), (available - fixed) / slotBytes));
        }
        require(!depth || slots >= Selected * (depth + 1), "insufficient expert slots for MTP");
        // Interleave the layers so one slot across all experts can borrow an
        // integral suffix of the KV pool. KV grows backwards, experts forwards.
        // A single owner frees both, regardless of the last graph replayed.
        maxSlots = std::min(expertSlots, slots + int((hot - 1) * kvBytes * batch / slotBytes));
        size_t poolBytes = slots * slotBytes + kvPool;
        auto *pool = gpu.make<unsigned char>(poolBytes);
        if (tp) tp->allocate(maxSlots * moeLayers);
        poolEnd = reinterpret_cast<BF *>(pool + poolBytes);
        if (maxSlots > slots) liveSpan = gpu.make<int>(2);
        caches.resize(layers.size());
        int kvIndex = 0, moeIndex = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = layers[i];
            if (!l.state) {
                l.kvStride = int(kvBytes * batch / sizeof(BF));
                l.kv = reinterpret_cast<BF *>(pool + poolBytes - kvBytes) + kvIndex++ * 2 * Head;
            }
            if (!l.gateDown) continue;
            l.expertStride = int(moeLayers);
            if (tp) {
                l.localShard = tp->local;
                l.localShard.data = pool + moeIndex * tp->local.bytes();
                l.peerShard = tp->pool;
                l.peerShard.data = tp->pool.at(moeIndex);
            } else {
                l.records = reinterpret_cast<Expert *>(pool) + moeIndex;
            }
            // Avoid a second full set of weights alongside cold KV. A
            // cache that can reach identity placement still needs the
            // original host layout for its bulk reorder.
            if (compactCache && maxSlots < Experts) l.residentSlots = slots;
            int order[Experts];
            bool seed = tp && tp->splitDense && l.residentSlots >= Experts / 2;
            if (seed) initialOrder(l, order);
            ckpt.experts(l, source[i], slots < Experts, seed ? order : nullptr);
            ++moeIndex;
            if (l.backing) {
                if (seed) check(cudaMemcpy(w.order, order, sizeof(order), cudaMemcpyHostToDevice));
                caches[i].init(gpu, maxSlots, stats, l.residentSlots, seed ? w.order : nullptr);
                caches[i].view.liveSlots = liveSpan;
                if (tp && tp->cachePlan) caches[i].transport = tp.get();
            }
        }
        if (prop.major == 12 && !budget && slots == Experts && chunk >= 128)
            blas.prepareDense(gpu, layers, chunk);
        for (int lane = 1; lane < batch; ++lane) {
            for (size_t i = 0; i < layers.size(); ++i) {
                auto &l = sequences[lane].layers[i];
                auto &base = layers[i];
                l.up8 = base.up8;
                l.down8 = base.down8;
                l.out8 = base.out8;
                l.records = base.records;
                l.localShard = base.localShard;
                l.peerShard = base.peerShard;
                l.expertStride = base.expertStride;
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
    }

    ~Nano() {
        if (second) {
            int other = second->device;
            cudaSetDevice(other);
            delete second;
            cudaSetDevice(device);
        }
    }

    void attach(Nano *stage) { second = stage; }

    void release(int lane) {
        std::lock_guard<std::mutex> guard(lock);
        select(lane);
        sequence().length = 0;
        if (liveSpan) {
            auto &prefix = sequence().prefix;
            // Keep the only copy of a device prefix, but never pin KV for
            // a retired request when its checkpoint is already on the host.
            if (!prefix.empty() && std::any_of(saved.begin(), saved.end(),
                    [&](const PrefixRecord &rec) { return rec.ids == prefix; })) prefix.clear();
            reserveContext(prefix.empty() ? 0 : int(prefix.size()) - (depth != 0));
            check(cudaStreamSynchronize(stream.handle));
        }
        if (second) {
            DeviceGuard peerGuard(second->device);
            second->release(lane);
        }
    }

    void readStats(unsigned long long *out) {
        std::lock_guard<std::mutex> guard(lock);
        check(cudaMemcpy(out, stats, 2 * sizeof(*out), cudaMemcpyDeviceToHost));
        out[2] = gpu.bytes + (tp ? tp->storage.bytes : 0);
        out[3] = gpu.hostBytes + savedBytes;
        out[4] = active ? active : maxSlots;
        out[5] = sequence().reused;
        out[6] = slots;
        out[7] = liveSpan != nullptr;
        out[8] = tp ? (tp->nccl ? 2 : 1) : 0;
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

    void propose(const std::vector<int> &lanes, int step, int maxEnd, bool confidence, const Sampling *params) {
        auto s = stream.handle;
        int batch = int(lanes.size());
        auto l = draft.layer;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            // Proposal storage is step-major. Each active request reads its
            // own previous token and hidden state.
            const BF *hidden = step ? w.input + j * Hidden : draft.hidden + id * Hidden;
            DraftInput<<<2, 768, 0, s>>>(laneWork(id, j), draft, embedding, hidden,
                                               draft.proposal + step * batch + j);
        }
        projectDraft(batch);
        dim3 rows(1, 1, batch);
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            Work row = laneWork(id, j);
            row.position = draft.position + j;
            int base = sequences[id].length;
            DraftPosition<<<1, 1, 0, s>>>(row.position, base - 1 + step);
            sparseAttention(row, draftLayer(id), 1, maxEnd, s, false,
                            tp && tp->splitDense && maxEnd > ParallelSelectionMin);
        }
        OutputAndExperts<Queries><<<dim3((Hidden + Selected * ExpertDim) / Warps, 1, batch), Threads, 0, s>>>(w, l);
        DraftNorm<1><<<rows, 768, 0, s>>>(w, l, l.ffn.norm);
        ffn<ExpertDim>(l, s, batch);
        DraftNorm<2><<<rows, 768, 0, s>>>(w, l, draft.norm);
        vocabulary(batch, s);
        auto tokens = draft.proposal + (step + 1) * batch;
        auto peaks = confidence ? draft.peaks : nullptr;
        if (params) sampler.propose(w.logits, tokens, peaks, params, step, depth, batch, s);
        else Greedy<<<batch, 1024, 0, s>>>(w, tokens, peaks);
    }

    // Pack proposals from step-major to request-major order, then validate
    // all rows together. Only the accepted prefix can affect the next round.
    int speculate(const std::vector<int> &lanes, int limit, float minP, int *out, int *counts,
                  const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        const int batch = int(lanes.size());
        require(depth && limit > 0 && limit <= depth && batch <= 4 &&
                (minP == -1.f || (minP >= 0.f && minP <= 1.f)), "invalid speculative round");
        limit = std::min(limit, slots / (Selected * batch) - 1);
        require(limit > 0, "insufficient expert slots for MTP batch");
        int base[4], longest = 0;
        for (int j = 0; j < batch; ++j) {
            int id = lanes[j];
            require(id >= 0 && size_t(id) < sequences.size() && (!j || id > lanes[j-1]), "invalid lane order");
            base[j] = sequences[id].length;
            require(base[j] > 0 && base[j] + limit + 1 <= capacity, "invalid MTP context length");
            longest = std::max(longest, base[j]);
        }
        const bool single = batch == 1;
        BatchCost *cost = minP < 0 ? &costs[params != nullptr][batch-1] : nullptr;
        double started = cost ? nowMs() : 0;
        if (cost && cost->usePlain(single)) {
            if (single) out[0] = runLocked(nullptr, 1, false, nullptr, nullptr, lanes[0], nullptr, 0, params);
            else decodeBatch(lanes, out, params);
            std::fill_n(counts, batch, 1);
            cost->plain.observe(nowMs() - started, batch, single);
            return 0;
        }
        auto s = stream.handle;
        auto copy = [&](void *to, const void *from, size_t size) {
            check(cudaMemcpyAsync(to, from, size, cudaMemcpyDeviceToDevice, s));
        };
        for (int j = 0; j < batch; ++j)
            copy(draft.proposal + j, laneWork(lanes[j]).tokens + base[j], sizeof(int));
        AdaptiveDraftWindow *window = minP < 0 ? &windows[params != nullptr][batch-1] : nullptr;
        if (window) {
            window->Reset(depth);
            window->BeginSequence(batch, nowMs());
        }
        float peaks[3][4] = {};
        int width = 0;
        for (int step = 0; step < limit; ++step) {
            propose(lanes, step, longest + step, minP != 0, params);
            if (minP != 0) {
                check(cudaMemcpyAsync(peaks[step], draft.peaks, batch * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                if (window) {
                    auto action = window->Step(step, peaks[step], nowMs());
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
        double start = window ? nowMs() : 0;
        for (int j = 0; j < batch; ++j) {
            reserveContext(base[j] + rows, lanes[j]);
            auto dst = laneWork(lanes[j]).tokens + base[j];
            if (single) copy(dst, draft.proposal, rows * sizeof(int));
            else PackProposal<<<1, 32, 0, s>>>(dst, draft.proposal + j, batch, rows);
            if (params) copy(sampler.ids + j * depth, dst + 1, width * sizeof(int));
        }
        launchBatch(lanes, longest + rows, rows);
        int proposed[12], acceptedRows[4]{};
        if (params) {
            sampler.verify(w.logits, out, acceptedRows, params, batch, width, depth, s);
            check(cudaMemcpyAsync(draft.choices, out, batch * rows * sizeof(int), cudaMemcpyHostToDevice, s));
        } else {
            check(cudaMemcpyAsync(out, draft.choices, batch * rows * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(proposed, draft.proposal + batch, batch * width * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
        }
        for (int j = 0; j < batch; ++j) {
            select(lanes[j]);
            int accepted = acceptedRows[j];
            if (!params) {
                while (accepted < width && out[j * rows + accepted] == proposed[accepted * batch + j]) ++accepted;
            }
            int committed = base[j] + accepted + 1;
            if (accepted < width) {
                RecurrentRows dst{};
                int layers = 0;
                for (auto &l : sequence().layers) if (l.state) {
                    dst.state[layers] = l.state;
                    dst.history[layers++] = l.history;
                }
                size_t offset = j * RecurrentLayers * depth + accepted;
                RestoreDraft<<<dim3(StateBytes / (256 * sizeof(uint4)), layers), 256, 0, s>>>(
                    dst, draft.states + offset * Heads * V * K, draft.histories + offset * 3 * Conv, depth);
            }
            int *choice = draft.choices + j * rows + accepted;
            // DraftInput reads this whole prefix before draftPrefill reuses
            // the first rows of w.input. Later lanes start beyond that tile.
            const BF *hidden = w.input + j * rows * Hidden;
            DraftPosition<<<1, 1, 0, s>>>(w.position, committed);
            copy(w.tokens + committed, choice, sizeof(int));
            copy(draft.hidden + current * Hidden, hidden + accepted * Hidden, Hidden * sizeof(BF));
            if (accepted) draftPrefill(accepted + 1, hidden);
            sequence().length = committed;
            counts[j] = accepted + 1;
            if (window) window->ObservePrefix({peaks[0][j], peaks[1][j], peaks[2][j]}, width, accepted);
        }
        check(cudaStreamSynchronize(s));
        if (window) window->ObserveTime(width, nowMs() - start);
        if (cost) {
            int tokens = 0;
            for (int j = 0; j < batch; ++j) tokens += counts[j];
            cost->speculative.observe(nowMs() - started, tokens, single);
        }
        return width;
    }

    void launchBatch(const std::vector<int> &lanes, int maxEnd, int width = 1) {
        // Each graph binds the persistent state pointers of its participant lanes.
        auto key = lanes;
        key.push_back(-10 - width);
        key.push_back(active < Experts ? -3 : -4);
        int bound = maxEnd > Top ? capacity : Top;
        if (tp && tp->splitDense && maxEnd > Top && maxEnd <= ParallelSelectionMin)
            bound = std::min(capacity, ParallelSelectionMin);
        key.push_back(-bound);
        if (batchGraphs.size() >= 32 && !batchGraphs.count(key)) batchGraphs.erase(batchGraphs.begin());
        auto &graph = batchGraphs[key];
        if (!graph.executable) capture(graph, bound, int(lanes.size()) * width, width > 1, &lanes);
        check(cudaGraphLaunch(graph.executable, stream.handle));
    }

    void batchStep(const std::vector<int> &lanes, int *out, const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        decodeBatch(lanes, out, params);
    }

    void decodeBatch(const std::vector<int> &lanes, int *out, const Sampling *params) {
        int n = int(lanes.size());
        require(n >= 2 && n <= 4 && slots >= Selected * n &&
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
        launchBatch(lanes, maxEnd);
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
            for (int j = 0; j < n; ++j) {
                int id = lanes[j];
                SaveToken<<<1, 1, 0, stream.handle>>>(sequences[id].position, sequences[id].tokens,
                                                      batchChoices + j, true);
            }
        }
        if (!params) check(cudaMemcpyAsync(out, batchChoices, n * sizeof(int), cudaMemcpyDeviceToHost, stream.handle));
        check(cudaStreamSynchronize(stream.handle));
        for (int id : lanes) ++sequences[id].length;
    }

    void sampleBatch(const std::vector<int> &lanes, const Sampling *params, int *out) {
        auto s = stream.handle;
        Sampler::draw(w.logits, params, int(lanes.size()), out, s);
        check(cudaMemcpyAsync(batchChoices, out, lanes.size() * sizeof(int), cudaMemcpyHostToDevice, s));
        for (size_t j = 0; j < lanes.size(); ++j) {
            const auto &seq = sequences[lanes[j]];
            SaveToken<<<1, 1, 0, s>>>(seq.position, seq.tokens, batchChoices + j);
        }
    }

    void execute(int rows, int end, bool last) {
        bool captureOK = last || (rows == chunk && warmed && (active == Experts || slots >= ProjectionRows));
        if (captureOK) {
            // Do not force the first captured chunk to gather every query
            // from host just because the session reserves a large context.
            int bucket = end > Top;
            int bound = bucket ? capacity : Top;
            if (last && bucket && tp && tp->splitDense) {
                if (end <= ParallelSelectionMin)
                    bound = std::min(capacity, ParallelSelectionMin);
                else
                    bucket = 2;
            } else if (!last && bucket && hot < capacity && tp && tp->splitDense) {
                int limit = hot + contiguousRows(rows);
                int single = std::min(limit, IndexPipeline::SplitThreshold);
                if (end <= single)
                    bound = std::min(capacity, single);
                else if (end <= limit) {
                    bound = std::min(capacity, limit);
                    bucket = 2;
                } else
                    bucket = 3;
            }
            Graph &graph =
                last ? sequence().decode[active < Experts][bucket] : sequence().prefill[active < Experts][bucket];
            if (!graph.executable) capture(graph, bound, rows);
            check(cudaGraphLaunch(graph.executable, stream.handle));
        } else {
            body(rows, end, nullptr, false);
            if (rows == chunk) warmed = true;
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

    int run(const int *ids, int count, bool fresh, float *logits, unsigned short *residuals,
            int lane, const BF *images, int imageRows, const Sampling *params) {
        std::lock_guard<std::mutex> guard(lock);
        return runLocked(ids, count, fresh, logits, residuals, lane, images, imageRows, params);
    }

private:
    int runLocked(const int *ids, int count, bool fresh, float *logits, unsigned short *residuals,
                  int lane, const BF *images, int imageRows, const Sampling *params) {
        select(lane);
        auto &seq = sequence();
        auto &prefix = seq.prefix;
        require(!second || !residuals, "residual tracing requires one GPU");
        require(count > 0 && count <= capacity - (fresh ? 0 : seq.length), "invalid length or context limit");
        require(fresh || seq.length, "start a new sequence before appending");
        require(ids || (!fresh && count == 1), "missing input");
        require(imageRows >= 0 && (!imageRows || (images && fresh)), "invalid image buffer");
        for (int i = 0; ids && i < count; ++i) require(ids[i] >= -imageRows && ids[i] < Vocab, "invalid token");
        cudaStream_t s = stream.handle;
        if (imageRows) check(cudaMemcpyAsync(w.images, &images, sizeof(images), cudaMemcpyHostToDevice, s));
        // A failed launch may advance the device position. Do not allow
        // appending until the whole step succeeds. Protect KV before restore.
        int end = fresh ? count : seq.length + count;
        seq.length = 0;
        reserveContext(end);
        int skip = 0, saveAt = 0;
        if (fresh) {
            seq.reused = 0;
            if (seq.snapshot && !imageRows) {
                // Keep checkpoints aligned even when projection chunks are larger.
                saveAt = (count - 1) / ProjectionRows * ProjectionRows;
                // The last draft KV row depends on the following embedding.
                int follow = depth != 0;
                if (!prefix.empty() && int(prefix.size()) <= saveAt + follow &&
                    std::equal(prefix.begin(), prefix.end(), ids)) skip = int(prefix.size()) - follow;
                auto best = saved.end();
                for (auto it = saved.begin(); it != saved.end(); ++it) {
                    if (int(it->ids.size()) > skip + follow && int(it->ids.size()) <= saveAt + follow &&
                        std::equal(it->ids.begin(), it->ids.end(), ids)) {
                        best = it;
                        skip = int(it->ids.size()) - follow;
                    }
                }
                if (best != saved.end()) {
                    transferPrefix(*best, false);
                    saved.splice(saved.begin(), saved, best);
                }
            }
            prefix.clear();
            if (skip) checkpoint(false);
            else reset();
        }
        if (second) {
            DeviceGuard guard(second->device);
            second->select(lane);
            second->reserveContext(end);
            if (fresh) {
                auto &peer = second->sequence();
                if (skip) {
                    if (int(peer.prefix.size()) != skip || !std::equal(peer.prefix.begin(), peer.prefix.end(), ids)) {
                        auto &records = second->saved;
                        auto match = std::find_if(records.begin(), records.end(), [&](const auto &item) {
                            return int(item.ids.size()) == skip && std::equal(item.ids.begin(), item.ids.end(), ids);
                        });
                        require(match != records.end(), "inconsistent pipeline checkpoint");
                        second->transferPrefix(*match, false);
                        records.splice(records.begin(), records, match);
                    }
                    second->checkpoint(false);
                } else second->reset();
                peer.prefix.clear();
                peer.reused = skip;
            }
        }
        if (ids) check(cudaMemcpyAsync(w.tokens + end - count + skip, ids + skip,
                                       (count - skip) * sizeof(int), cudaMemcpyHostToDevice, s));
        // The target is already positioned at the next input. A plain
        // step needs the shifted draft K/V only, never Q or expert logits.
        if (depth && !fresh) {
            if (blas.turing) draftPrefill(1, draft.hidden + lane * Hidden);
            else advanceDraft({lane});
        }
        // Use identical target projections with or without MTP. Only
        // project the vocabulary for the final hidden row of the chunk.
        int tail = !rank && !saveAt && count <= chunk ? count : 1;
        int remaining = count - skip - tail;
        while (remaining > 0) {
            int n = std::min(chunk, remaining);
            // Snapshot on the same 64-row boundary, and preserve single-row
            // tails that use the fused decode projections instead of cuBLAS.
            int untilSave = saveAt - (count - 1 - remaining);
            if (untilSave > 0) n = std::min(n, untilSave);
            if (n > 1 && n % ProjectionRows == 1) --n;
            int last = end - remaining + n - 1;
            // Warm up cuBLAS outside capture. The final partial chunk retains
            // its exact row count and very small caches avoid oversized graphs.
            if (residuals) body(n, last, nullptr, false);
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
        Storage scratch;
        if (residuals) {
            size_t n = seq.layers.size() * Streams * Hidden;
            BF *debug = scratch.make<BF>(n);
            body(tail, end, debug);
            check(cudaMemcpyAsync(residuals, debug, n * sizeof(BF), cudaMemcpyDeviceToHost, s));
        } else if (tail > 1) {
            body(tail, end, nullptr);
        } else {
            execute(1, end, true);
        }
        int token;
        // The token buffer is also the next decode input. Only the first
        // pipeline stage reads it, so a sampled ID needs just one upload.
        if (params || logits) {
            Nano &target = second ? *second : *this;
            DeviceGuard guard(target.device);
            auto ts = target.stream.handle;
            if (logits) check(cudaMemcpyAsync(logits, target.w.logits, Vocab * sizeof(float), cudaMemcpyDeviceToHost, ts));
            if (params) Sampler::draw(target.w.logits, params, 1, &token, ts);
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
        if (fresh && saveAt) {
            prefix.assign(ids, ids + saveAt + (depth != 0));
            seq.reused = skip;
            remember();
            if (second) {
                DeviceGuard guard(second->device);
                second->sequence().prefix = prefix;
                second->remember();
            }
        }
        seq.length = end;
        return token;
    }
};

static thread_local std::string lastError;

// The C API never propagates exceptions across the Python boundary.
template<class Fn>
int withSession(Nano *model, Fn fn) {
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
        fastllm::KvMemConfig kv;
        kv.enabled = hot != 0;
        kv.maxTokens = capacity;
        kv.residentTokens = hot;
        kv.prefillTokens = prefill;
        kv.hostBytes = hostBytes;
        DeviceGuard guard(device);
        require(peer != device, "duplicate pipeline device");
        auto create = [&](int id, int rank) {
            return new Nano(id, directory, kv, slots, prefix, budget, batch, records,
                            rank ? prefixBytes / 2 : prefixBytes, rank, mtp, tensorPeer, backend);
        };
        std::unique_ptr<Nano> main(create(device, peer < 0 ? 0 : 1));
        if (peer >= 0) {
            DeviceGuard other(peer);
            main->attach(create(peer, 2));
        }
        return main.release();
    } catch (const std::exception &e) {
        lastError = e.what();
        return nullptr;
    }
}

int fastllm_nano_release(Nano *model, int lane) {
    return withSession(model, [&] {
        model->release(lane);
        return 0;
    });
}

int fastllm_nano_stats(Nano *model, unsigned long long *out) {
    return withSession(model, [&] {
        require(out, "missing stats");
        model->readStats(out);
        return 0;
    });
}

int fastllm_nano_step(Nano *model, int lane, const int *ids, int count, int fresh, float *logits,
                      unsigned short *residuals, const BF *images, int imageRows, const Sampling *params) {
    return withSession(model, [&] {
        return model->run(ids, count, fresh, logits, residuals, lane, images, imageRows, params);
    });
}

int fastllm_nano_batch(Nano *model, int count, const int *lanes, int *out, const Sampling *params) {
    return withSession(model, [&] {
        require(lanes && out && count >= 2 && count <= 4, "invalid batch");
        model->batchStep(std::vector<int>(lanes, lanes + count), out, params);
        return 0;
    });
}

int fastllm_nano_speculate(Nano *model, int count, const int *lanes, int limit, float minP,
                          int *out, int *counts, const Sampling *params) {
    return withSession(model, [&] {
        require(out && counts && lanes && count >= 1 && count <= 4, "missing speculative buffers");
        return model->speculate(std::vector<int>(lanes, lanes + count), limit, minP, out, counts, params);
    });
}

void fastllm_nano_free(Nano *model) {
    if (!model) return;
    withSession(model, [&] {
        delete model;
        return 0;
    });
}
}
