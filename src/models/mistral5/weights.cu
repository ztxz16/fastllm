#include "weights.cuh"
#include "packing.cuh"

namespace fastllm::mistral5 {

// Store weight-only GEMV input as BF16, with the same E4M3 rounding as the checkpoint.
__global__ void ConvertMX8(BF *w, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = fp8(float(w[i]), scale[i / 32]);
}

void Checkpoint::copy(const std::string &name, void *out, const char *dtype, int rows, int cols, int part) {
    reader.tensor(name, out, dtype, rows, cols, part == 1 ? peer : primary, part);
}

void Checkpoint::matrix(const std::string &name, BF *out, int rows, int cols, bool mx, int part) {
    copy(name + ".weight", out, "BF16", rows, cols, part);
    if (mx) {
        auto &offset = scaleCount[part == 1];
        conversions.push_back({name + ".qscale_weight", out, offset, rows, cols, part});
        offset += conversions.back().elements() / 32;
    }
}

Connection Checkpoint::connection(const std::string &prefix, const std::string &branch) {
    std::string base = prefix + branch + "_connection.";
    return {bf(base + "reader.read_logit", Streams), bf(prefix + branch + "_norm.weight", Hidden),
            bf(base + "writer.write_logit", Streams),
            bf(base + "writer.discount.retention_logit", Streams)};
}

void Checkpoint::expertProjections(Layer &l, const std::string &p, bool draft) {
    l.shortcut = {draft ? nullptr : bf(p + "shortcut_moe_reader.read_logit", Streams),
                  bf(p + "shortcut_moe_pre_norm.weight", Hidden)};
    l.gateDown = gpu.make<BF>((Experts + Latent) * Hidden);
    matrix(p + "gate", l.gateDown, Experts, Hidden, false);
    matrix(p + "routed_expert_down_proj", l.gateDown + Experts * Hidden, Latent, Hidden, false);
    l.raise = bf(p + "routed_expert_up_proj.weight", Hidden, Latent);
    l.latentNorm = bf(p + "routed_expert_norm.weight", Latent);
    l.routerBias = gpu.make<float>(Experts);
    copy(p + "router_biases", l.routerBias, "F32", Experts);
}

// Registration may fail after a successful prefix. Allocate releases
// the whole old mapping before retrying only the affected tensor or layer.
static bool needsReload(cuda::MappedHostBuffer &buffer) {
    size_t bytes = buffer.Size();
    if (buffer.Register() == cudaSuccess) return false;
    check(buffer.Allocate(bytes));
    return true;
}

void Checkpoint::pinWeights() {
    if (!mappedEmbedding && pending.empty()) return;
    flush(); // Finish populating the private ranges before pinning.
    if (mappedEmbedding) {
        if (needsReload(*mappedEmbedding))
            reader.tensor("tok_embeddings.weight", mappedEmbedding->Host(), "BF16", Vocab, Hidden, -1);
        embedding = static_cast<BF *>(mappedEmbedding->Device());
        mappedEmbedding = nullptr;
    }
    for (auto &[layer, records, prefix, order] : pending) {
        if (needsReload(*records)) {
            auto *host = static_cast<Expert *>(records->Host());
            for (int i = layer->residentSlots; i < Experts; ++i) {
                int key = order.empty() ? i : order[i - layer->residentSlots];
                reader.expert(prefix + std::to_string(key), host + (i - layer->residentSlots), -1);
            }
        }
        layer->backing = static_cast<Expert *>(records->Device());
    }
    pending.clear();
}

void Checkpoint::loadEmbedding(bool mapped) {
    if (!densePeer && !mapped) {
        embedding = bf("tok_embeddings.weight", Vocab, Hidden);
        return;
    }
    // Like cold expert rows, let the readers populate pages before pinning.
    auto &buf = gpu.host(size_t(Vocab) * Hidden * sizeof(BF), -1, 0, deferMapping);
    reader.tensor("tok_embeddings.weight", buf.Host(), "BF16", Vocab, Hidden, -1);
    embedding = static_cast<BF *>(buf.Device());
    if (!embedding) mappedEmbedding = &buf;
}

static PackedRows packRows(Storage &owner, const BF *matrix, int rows) {
    Storage tmp;
    auto *input = reinterpret_cast<const unsigned short *>(matrix);
    auto masks = tmp.make<PackedRows::Row>(rows);
    InspectVocab<<<rows, 256>>>(input, masks);
    check(cudaGetLastError());
    std::vector<PackedRows::Row> layout(rows);
    const size_t bytes = rows * sizeof(PackedRows::Row);
    check(cudaMemcpy(layout.data(), masks, bytes, cudaMemcpyDeviceToHost));
    unsigned units = 0;
    for (auto &row : layout) units = row.place(units);
    if (size_t(units) * 128 + bytes < size_t(rows) * Hidden * sizeof(BF)) {
        auto index = owner.make<PackedRows::Row>(rows);
        auto data = owner.make<unsigned>(units * 32);
        check(cudaMemcpy(index, layout.data(), bytes, cudaMemcpyHostToDevice));
        PackVocab<<<rows, PackedRows::Blocks * 32>>>(input, index, data);
        check(cudaGetLastError());
        auto *failed = tmp.make<unsigned>(1);
        check(cudaMemset(failed, 0, sizeof(unsigned)));
        PackedRows packed{nullptr, index, data};
        CheckRows<<<rows, PackedRows::Blocks * 32>>>(input, packed, failed);
        unsigned bad;
        check(cudaMemcpy(&bad, failed, sizeof(unsigned), cudaMemcpyDeviceToHost));
        if (!bad) return packed;
        owner.release(data, units * 32);
        owner.release(index, rows);
    }
    return {};
}

VocabHead Checkpoint::vocabShard(Storage &owner, int rank) {
    const int rows = rank < 0 ? Vocab : Vocab / 2;
    auto out = owner.make<BF>(size_t(rows) * Hidden);
    copy("output.weight", out, "BF16", Vocab, Hidden, rank);
    return {out};
}

void Checkpoint::compactVocab(Storage &owner, VocabHead &head, int rows) {
    auto packed = packRows(owner, head.plain, rows);
    if (packed.data) {
        owner.release(head.plain, size_t(rows) * Hidden);
        head = packed;
    }
}

Connection Checkpoint::boundary(int layer) {
    return connection("layers." + std::to_string(layer) + ".", "ffn");
}

// Read both projections directly into the rank that owns the expert.
void Checkpoint::experts(Layer &l, int layer, bool hybrid, const int *order, Expert *host) {
    std::string p = layer < 0 ? "mtp_layers.0.experts." : "layers." + std::to_string(layer) + ".experts.";
    if (hybrid) {
        // Both draft.layer and the final layer array stay in place
        // through finish(). Shared replica rows retain their eager maps.
        size_t bytes = (Experts - l.residentSlots) * ExpertBytes;
        auto &records = gpu.host(bytes, -1, 0, deferMapping);
        host = static_cast<Expert *>(records.Host());
        l.backing = static_cast<Expert *>(records.Device());
        if (!l.backing) {
            pending.push_back({&l, &records, p, {}});
            if (order) pending.back().order.assign(order + l.residentSlots, order + Experts);
        }
    }
    for (int i = 0; i < Experts; ++i) {
        auto base = p + std::to_string(order ? order[i] : i);
        bool cold = host && i >= l.residentSlots;
        auto *row = cold ? host + (i - l.residentSlots) : nullptr;
        int device = cold ? -1 : primary;
        if (!cold && l.placement.total) {
            int slot = l.placement.locate(i);
            if (slot < 0) device = peer;
            row = slot < 0 ? l.peerRecords + ~slot : l.records + slot;
        } else if (!cold) row = &l.expert(i);
        reader.expert(base, row, device);
    }
}

void Checkpoint::convertWeights() {
    Storage scratch[2];
    float *all[2]{};
    for (int r = 0; r < 2; ++r) if (scaleCount[r]) {
        DeviceGuard guard(r ? peer : primary);
        all[r] = scratch[r].make<float>(scaleCount[r]);
    }
    for (const auto &op : conversions)
        copy(op.scale, all[op.part == 1] + op.offset, "F32", op.rows, op.cols / 32, op.part);
    pinWeights();
    flush();
    for (int r = 0; r < 2; ++r) if (scaleCount[r]) {
        DeviceGuard guard(r ? peer : primary);
        for (const auto &op : conversions) if ((op.part == 1) == r) {
            int count = op.elements();
            ConvertMX8<<<(count + 255) / 256, 256>>>(op.out, all[r] + op.offset, count);
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
        scratch[r].clear();
        scaleCount[r] = 0;
    }
    conversions.clear();
}

BF *Checkpoint::finish() {
    convertWeights();
    reader.finish(readers);
    return embedding;
}

// These coefficients are constant for the entire session. Use the same
// device sigmoid, BF16 rounding and fused discount as the residual kernel.
static __global__ void ComputeGains(Connection c, Gains *out) {
    int i = threadIdx.x;
    if (c.read) out->read[i] = rounded(sigmoid(float(c.read[i])));
    if (c.write) {
        out->keep[i] = fmaf(-.1f, sigmoid(-float(c.retain[i])), 1.f);
        out->write[i] = 2.f * sigmoid(float(c.write[i]));
    }
}

void Checkpoint::prepareConnections(Connection &first, std::vector<Layer> &layers, Connection &last) {
    std::vector<Connection *> connections{&first, &last};
    for (auto &l : layers) {
        connections.push_back(&l.mixer);
        connections.push_back(&l.shortcut);
        connections.push_back(&l.ffn);
    }
    Storage scratch;
    const size_t bytes = connections.size() * sizeof(Gains);
    auto *out = scratch.make<Gains>(connections.size());
    check(cudaMemset(out, 0, bytes));
    for (size_t i = 0; i < connections.size(); ++i)
        ComputeGains<<<1, Streams>>>(*connections[i], out + i);
    check(cudaGetLastError());
    std::vector<Gains> gains(connections.size());
    check(cudaMemcpy(gains.data(), out, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < connections.size(); ++i) connections[i]->gains = gains[i];
}

// Only the checkpoint's already rounded MXFP8 matrices are eligible.
// Compare every reconstructed bit before making a packed plane visible.
static unsigned char *packExact(Storage &owner, BF *src, int rows, int cols, int *bad) {
    const size_t bytes = packedBytes(rows, cols);
    auto *dst = owner.make<unsigned char>(bytes);
    check(cudaMemset(bad, 0, sizeof(int)));
    int blocks = rows * cols / (8 * 256);
    PackDense<<<blocks, 256>>>(src, dst, rows, cols);
    ExpandDense<true><<<blocks, 256>>>(dst, src, rows, cols, 0, rows, bad);
    check(cudaGetLastError());
    int failed;
    check(cudaMemcpy(&failed, bad, sizeof(int), cudaMemcpyDeviceToHost));
    if (failed) owner.release(dst, bytes);
    return dst;
}

void Checkpoint::compactRank(std::vector<Layer> &layers, Storage &owner, bool remote, bool projects) {
    Storage scratch;
    int *bad = scratch.make<int>(1);
    auto pack = [&](BF *&src, unsigned char *&dst, int rows, int cols) {
        dst = packExact(owner, src, rows, cols, bad);
        if (dst) owner.release(src, size_t(rows) * cols);
    };
    for (auto &l : layers) {
        if (l.state && projects) {
            auto &matrix = remote ? l.peerKeys : l.project;
            auto &packed = remote ? l.packedKeys : l.packedProject;
            int rows = remote ? Keys : densePeer ? GDP - Keys : GDP;
            packed = packRows(owner, matrix, rows);
            if (packed.data) owner.release(matrix, rows * Hidden);
        }
        auto &up = remote ? l.peerUp : l.up;
        if (!up) continue;
        int d = l.gateDown ? ExpertDim : DenseDim;
        int parts = densePeer ? 2 : 1;
        pack(up, remote ? l.peerUp8 : l.up8, d / parts, Hidden);
        pack(remote ? l.peerDown : l.down, remote ? l.peerDown8 : l.down8, Hidden / parts, d);
    }
}

// Use a single lossless layout for prefill, decode and verification.
// The full-residency Lt path can consume the packed weights directly.
void Checkpoint::compactDense(std::vector<Layer> &layers) {
    compactRank(layers, gpu, false, false);
    Storage scratch;
    int *bad = scratch.make<int>(1);
    for (auto &l : layers) if (!l.state) {
        l.out8 = packExact(gpu, l.output, Hidden, Queries, bad);
        if (l.out8) gpu.release(l.output, Hidden * Queries);
    }
}

void Checkpoint::prepareDecode(std::vector<Layer> &layers, BF *&projectScratch, bool compactFFN) {
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    constexpr size_t matrix = size_t(GDP) * Hidden;
    if (free < (512ull << 20) + 2 * matrix * sizeof(BF)) return;
    if (compactFFN) compactRank(layers, gpu, false, false);
    for (auto &l : layers) if (l.state) {
        l.packedProject = packRows(gpu, l.project, GDP);
        if (l.packedProject.data) {
            gpu.release(l.project, matrix);
            if (!projectScratch) projectScratch = gpu.make<BF>(matrix);
        }
    }
}

void Checkpoint::compact(std::vector<Layer> &layers, int workspace) {
    convertWeights();
    compactRank(layers, gpu, false, densePeer || workspace == MaxPrefill);
    if (densePeer) {
        DeviceGuard guard(peer);
        compactRank(layers, *densePeer, true, true);
    }
}

Checkpoint::Checkpoint(Storage &gpu, const std::string &dir, int other, int threads, bool defer)
    : gpu(gpu), reader(dir), readers(threads), deferMapping(defer), peer(other) {
    check(cudaGetDevice(&primary));
}

BF *Checkpoint::bf(const std::string &name, int rows, int cols) {
    auto x = gpu.make<BF>(size_t(rows) * (cols ? cols : 1));
    copy(name, x, "BF16", rows, cols);
    return x;
}

BF *Checkpoint::draftProjection() {
    auto out = gpu.make<BF>(2 * Hidden * Hidden);
    matrix("mtp_linear", out, Hidden, 2 * Hidden, true);
    return out;
}

Layer Checkpoint::load(int i, int capacity, int hot, int sparseLayers, int indexBatch) {
    Layer l{};
    bool draft = i == -1;
    std::string p = draft ? "mtp_layers.0." : "layers." + std::to_string(i) + ".";
    auto a = p + "attention.";
    if (draft) l.mixer.norm = bf(p + "attention_norm.weight", Hidden);
    else l.mixer = connection(p, "attention");
    bool delta = !draft && Pattern[i] == 'M';
    bool split = densePeer && !draft;
    l.project = gpu.make<BF>((delta ? GDP - (split ? Keys : 0) : Sparse) * Hidden);
    BF *next = l.project;
    auto proj = [&](const char *name, int n, bool mx = false) {
        matrix(a + name, next, n, Hidden, mx);
        next += n * Hidden;
    };
    if (delta) {
        proj("wq", Q);
        if (split) {
            DeviceGuard guard(peer);
            l.peerKeys = densePeer->make<BF>(Keys * Hidden);
            reader.tensor(a + "wk.weight", l.peerKeys, "BF16", Keys, Hidden, peer);
        } else proj("wk", Keys);
        proj("wv", Values);
        proj("wo_gate", Heads * V);
        proj("w_decay", Heads);
        proj("w_beta", Heads * Steps);
        l.filter = gpu.make<BF>(Conv * 4);
        copy(a + "q_conv1d.weight", l.filter, "BF16", Q, 4);
        copy(a + "k_conv1d.weight", l.filter + Q * 4, "BF16", Keys, 4);
        copy(a + "v_conv1d.weight", l.filter + (Q + Keys) * 4, "BF16", Values, 4);
        l.aLog = bf(a + "decay.A_log", Heads);
        l.bias = bf(a + "decay.dt_bias", Heads);
        l.oNorm = bf(a + "o_norm.weight", Heads * V);
        l.state = gpu.make<float>(Heads * V * K);
        l.history = gpu.make<BF>(Conv * 3);
    } else {
        proj("wq", Queries, true);
        proj("wk", Head, true);
        proj("wv", Head, true);
        proj("indexer.wq_b", 4 * Index, true);
        proj("indexer.wk", Index);
        proj("indexer.weights_proj", 4);
        l.indexQNorm = bf(a + "indexer.q_input_norm.weight", Hidden);
        l.indexQBias = bf(a + "indexer.q_input_norm.bias", Hidden);
        l.indexKNorm = bf(a + "indexer.k_norm.weight", Index);
        l.indexKBias = bf(a + "indexer.k_norm.bias", Index);
        l.hot = hot;
        l.index = gpu.make<BF>(size_t(capacity) * indexBatch * Index);
        if (hot < capacity) {
            size_t stride = size_t(capacity - hot) * 2 * Head;
            if (!coldBase) {
                coldBase = static_cast<BF *>(gpu.host(sparseLayers * stride * sizeof(BF)).Device());
            }
            require(coldLayer < sparseLayers, "unexpected sparse layer count");
            l.cold = coldBase + coldLayer++ * stride;
        }
    }
    int dim = delta ? Heads * V : Queries;
    l.output = gpu.make<BF>(Hidden * dim);
    matrix(a + "wo", l.output, Hidden, dim, !delta);
    char ffn = draft ? 'E' : Pattern[i + 1];
    if (ffn == 'E' || ffn == '-') {
        bool moe = ffn == 'E';
        // Expert tensors live under the mixer sublayer, dense FFNs under
        // the next numbered sublayer in the Megatron checkpoint.
        if (moe) expertProjections(l, p, draft);
        else p = "layers." + std::to_string(i + 1) + ".";
        if (draft) l.ffn.norm = bf(p + "ffn_norm.weight", Hidden);
        else l.ffn = connection(p, "ffn");
        auto base = p + (moe ? "shared_experts." : "ffn.ffn.");
        int d = moe ? ExpertDim : DenseDim;
        auto loadPair = [&](Storage &owner, BF *&up, BF *&down, int part) {
            int count = Hidden * d / (split ? 2 : 1);
            up = owner.make<BF>(count);
            down = owner.make<BF>(count);
            matrix(base + "w1", up, d, Hidden, true, part);
            matrix(base + "w2", down, Hidden, d, true, part);
        };
        loadPair(gpu, l.up, l.down, split ? 0 : -1);
        if (split) {
            DeviceGuard guard(peer);
            loadPair(*densePeer, l.peerUp, l.peerDown, 1);
        }
    }
    return l;
}

} // namespace fastllm::mistral5
