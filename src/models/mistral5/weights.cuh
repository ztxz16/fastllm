#pragma once

#include "batch.cuh"
#include "json11.hpp"
#include "storage.cuh"
#include <algorithm>
#include <fstream>
#include <map>

namespace fastllm::mistral5 {

// Only the original consolidated Nano preview layout is supported. Read weights
// into bounded staging memory in logical order, even when split across shards.
class Checkpoint {
    using Json = json11::Json;
    struct CheckpointFile {
        std::ifstream file;
        uint64_t base, bytes;
    };
    struct Entry {
        CheckpointFile *shard;
        Json header;
    };
    Storage &gpu;
    Storage scratch;
    std::map<std::string, CheckpointFile> files;
    std::map<std::string, Entry> tensors;
    std::vector<char> buffer;
    float *scales;
    BF *coldBase = nullptr;
    int coldLayer = 0;
    static constexpr size_t Chunk = 32 << 20;

    static Json parse(std::ifstream &file, size_t n) {
        std::string text(n, ' '), err;
        require(bool(file.read(text.data(), n)), "truncated JSON");
        Json value = Json::parse(text, err);
        require(err.empty() && value.is_object(), "invalid JSON " + err);
        return value;
    }

    void open(const std::string &path) {
        auto &s = files[path];
        s.file.open(path, std::ios::ate | std::ios::binary);
        require(s.file.good() && s.file.tellg() > 8, "cannot open " + path);
        s.bytes = s.file.tellg();
        s.file.seekg(0);
        uint64_t n;
        require(bool(s.file.read(reinterpret_cast<char *>(&n), 8)) &&
                n <= 100000000 && n <= s.bytes - 8, "invalid header in " + path);
        s.base = 8 + n;
        auto meta = parse(s.file, n);
        for (const auto &kv : meta.object_items()) {
            if (kv.first != "__metadata__")
                require(tensors.emplace(kv.first, Entry{&s, kv.second}).second, "duplicate " + kv.first);
        }
    }

    void copy(const std::string &name, void *out, const char *dtype, int rows, int cols = 0,
              bool host = false, int part = -1) {
        auto it = tensors.find(name);
        require(it != tensors.end(), "missing " + name);
        auto &s = *it->second.shard;
        const Json &meta = it->second.header;
        const auto &shape = meta["shape"].array_items();
        const auto &offsets = meta["data_offsets"].array_items();
        size_t bytes = size_t(rows) * (cols ? cols : 1) * (dtype[0] == 'U' ? 1 : dtype[0] == 'B' ? 2 : 4);
        require(meta["dtype"].string_value() == dtype &&
                shape.size() == (cols ? 2 : 1) && shape[0].number_value() == rows &&
                (!cols || shape[1].number_value() == cols) && offsets.size() == 2 &&
                offsets[0].is_number() && offsets[0].number_value() >= 0 &&
                offsets[1].number_value() <= s.bytes - s.base &&
                offsets[1].number_value() == offsets[0].number_value() + bytes,
                "unexpected dtype, shape or offsets for " + name);
        if (part >= 0) bytes /= 2;
        s.file.seekg(s.base + uint64_t(offsets[0].number_value()) + (part == 1 ? bytes : 0));
        if (host) {
            require(bool(s.file.read(static_cast<char *>(out), bytes)), "truncated tensor " + name);
            return;
        }
        for (size_t i = 0; i < bytes; i += Chunk) {
            size_t n = std::min(Chunk, bytes - i);
            require(bool(s.file.read(buffer.data(), n)), "truncated tensor " + name);
            check(cudaMemcpy(static_cast<char *>(out) + i, buffer.data(), n, cudaMemcpyHostToDevice));
        }
    }

    void matrix(const std::string &name, BF *out, int rows, int cols, bool mx, int part = -1,
                float *scratchScales = nullptr) {
        copy(name + ".weight", out, "BF16", rows, cols, false, part);
        if (!mx) return;
        float *scale = scratchScales ? scratchScales : scales;
        int count = (part < 0 ? rows : rows / 2) * cols;
        copy(name + ".qscale_weight", scale, "F32", rows, cols / 32, false, part);
        ConvertMX8<<<(count + 255) / 256, 256>>>(out, scale, count);
        check(cudaGetLastError());
    }

    // Split complete output rows, including the original scale groups.
    void ffnMatrix(const std::string &name, int rows, int cols, BF *&local, BF *&remote, Storage &peer, int other) {
        size_t count = size_t(rows / 2) * cols;
        local = gpu.make<BF>(count);
        matrix(name, local, rows, cols, true, 0);
        DeviceGuard guard(other);
        Storage tmp;
        remote = peer.make<BF>(count);
        matrix(name, remote, rows, cols, true, 1, tmp.make<float>(count / 32));
    }

    Connection connection(const std::string &prefix, const std::string &branch) {
        std::string base = prefix + branch + "_connection.";
        return {bf(base + "reader.read_logit", Streams), bf(prefix + branch + "_norm.weight", Hidden),
                bf(base + "writer.write_logit", Streams),
                bf(base + "writer.discount.retention_logit", Streams)};
    }

    void expertProjections(Layer &l, const std::string &p, bool draft) {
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

public:
    VocabHead vocabShard(Storage &owner, int rank, const cudaDeviceProp &prop) {
        constexpr int rows = Vocab / 2;
        constexpr size_t elements = size_t(rows) * Hidden;
        if (prop.major == 7 && prop.minor == 5) {
            // Load before allocating the expert pool. Only the final
            // representation is charged to the persistent memory budget.
            Storage tmp;
            auto input = tmp.make<unsigned short>(elements);
            copy("output.weight", input, "BF16", Vocab, Hidden, false, rank);
            auto masks = tmp.make<VocabHead::Row>(rows);
            InspectVocab<<<rows, 256>>>(input, masks);
            check(cudaGetLastError());
            std::vector<VocabHead::Row> layout(rows);
            constexpr size_t bytes = rows * sizeof(VocabHead::Row);
            check(cudaMemcpy(layout.data(), masks, bytes, cudaMemcpyDeviceToHost));
            unsigned units = 0;
            for (auto &row : layout) units = row.place(units);
            if (size_t(units) * 128 + bytes < elements * sizeof(BF)) {
                auto index = owner.make<VocabHead::Row>(rows);
                auto data = owner.make<unsigned>(units * 32);
                check(cudaMemcpy(index, layout.data(), bytes, cudaMemcpyHostToDevice));
                PackVocab<<<rows, VocabHead::Blocks * 32>>>(input, index, data);
                check(cudaGetLastError());
                check(cudaStreamSynchronize(nullptr));
                return {nullptr, index, data};
            }
        }
        auto out = owner.make<BF>(elements);
        copy("output.weight", out, "BF16", Vocab, Hidden, false, rank);
        return {out};
    }

    Connection boundary(int layer) {
        return connection("layers." + std::to_string(layer) + ".", "ffn");
    }

    BF *mappedEmbedding() {
        auto &table = gpu.host(size_t(Vocab) * Hidden * sizeof(BF));
        copy("tok_embeddings.weight", table.Host(), "BF16", Vocab, Hidden, true);
        return static_cast<BF *>(table.Device());
    }

    // Read each tensor once. TP splits complete output rows into adjacent
    // records, ready for a cache miss without further repacking.
    void experts(Layer &l, int layer, bool hybrid, const int *order = nullptr) {
        std::string p = layer < 0 ? "mtp_layers.0.experts." : "layers." + std::to_string(layer) + ".experts.";
        Expert *cold = nullptr;
        if (hybrid) {
            auto &records = gpu.host((Experts - l.residentSlots) * ExpertBytes);
            cold = static_cast<Expert *>(records.Host());
            l.backing = static_cast<Expert *>(records.Device());
        }
        std::unique_ptr<Expert> staging;
        if (l.localShard.data) staging = std::make_unique<Expert>();
        for (int i = 0; i < Experts; ++i) {
            auto base = p + std::to_string(order ? order[i] : i);
            // Seed permanent GPU slots directly. Borrowed slots never own
            // the only copy, as KV growth can invalidate them at any time.
            Expert *host = cold && i >= l.residentSlots ? cold + (i - l.residentSlots) : nullptr;
            Expert &rec = staging ? *staging : host ? *host : l.expert(i);
            bool onHost = staging || host;
            copy(base + ".w1.weight", rec.w1, "U8", ExpertDim, Latent / 2, onHost);
            copy(base + ".w2.weight", rec.w2, "U8", Latent, ExpertDim / 2, onHost);
            copy(base + ".w1.weight_scale", rec.s1, "U8", ExpertDim, Latent / 32, onHost);
            copy(base + ".w2.weight_scale", rec.s2, "U8", Latent, ExpertDim / 32, onHost);
            if (!staging) continue;
            for (int r = 0; r < 2; ++r) {
                const auto &part = r ? l.peerShard : l.localShard;
                auto *target = host ? reinterpret_cast<unsigned char *>(host) + r * l.localShard.bytes()
                                    : part.at(i * l.expertStride);
                auto split = [&](auto &src, size_t bytes) {
                    const auto *from = src + (r ? sizeof(src) - bytes : 0);
                    if (host)
                        std::copy_n(from, bytes, target);
                    else
                        check(cudaMemcpy(target, from, bytes, cudaMemcpyDefault));
                    target += bytes;
                };
                split(rec.w1, part.up * Latent / 2);
                split(rec.w2, part.down * ExpertDim / 2);
                split(rec.s1, part.up * Latent / 32);
                split(rec.s2, part.down * ExpertDim / 32);
            }
        }
    }

    std::string pattern;

    Checkpoint(Storage &gpu, const std::string &dir) : gpu(gpu), buffer(Chunk) {
        std::ifstream file(dir + "/params.json", std::ios::ate | std::ios::binary);
        require(file.good() && file.tellg() > 0 && file.tellg() < 1000000, "invalid params.json");
        size_t size = file.tellg();
        file.seekg(0);
        auto cfg = parse(file, size);
        pattern = cfg["hybrid_layer_pattern"].string_value();
        require(pattern == "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" &&
                cfg["dim"].number_value() == Hidden && cfg["vocab_size"].number_value() == Vocab &&
                cfg["n_heads"].number_value() == AttnHeads && cfg["head_dim"].number_value() == Head &&
                cfg["n_kv_heads"].number_value() == 1 && cfg["norm_eps"].number_value() == 1.e-5 &&
                cfg["nope"].string_value() == "nope" && cfg["squared_relu_tanh_clamp_scale"].number_value() == 16 &&
                cfg["residual"]["wide_residual"]["num_residuals"].number_value() == Streams &&
                cfg["gdp"]["num_householder"].number_value() == Steps &&
                cfg["gdp"]["n_qk_heads"].number_value() == Heads && cfg["gdp"]["n_v_heads"].number_value() == Heads &&
                cfg["gdp"]["qk_head_dim"].number_value() == K && cfg["gdp"]["v_head_dim"].number_value() == V &&
                cfg["dsa"]["topk"].number_value() == Top && cfg["dsa"]["head_dim"].number_value() == Index &&
                cfg["dsa"]["n_heads"].number_value() == 4 && cfg["dsa"]["fp8_kv_cache"].bool_value() &&
                cfg["moe"]["routed_scale"].number_value() == 3.16 &&
                cfg["moe"]["renorm_strategy"].string_value() == "NORMALIZED_SIGMOID" &&
                cfg["quantization"]["block_size_in"].number_value() == 32 &&
                cfg["moe"]["num_experts_per_tok"].number_value() == Selected &&
                cfg["moe"]["num_experts"].number_value() == Experts &&
                cfg["converted"]["PackMxfp4RoutedExperts"].bool_value(),
                "expected NemoChonk Nano 95B A7B Preview consolidated weights");
        for (int i = 1; i <= 4; ++i)
            open(dir + "/consolidated-0000" + std::to_string(i) + "-of-00004.safetensors");
        scales = scratch.make<float>(DenseDim * Hidden / 32);
    }

    BF *bf(const std::string &name, int rows, int cols = 0) {
        auto x = gpu.make<BF>(size_t(rows) * (cols ? cols : 1));
        copy(name, x, "BF16", rows, cols);
        return x;
    }

    BF *draftProjection() {
        auto out = gpu.make<BF>(2 * Hidden * Hidden);
        matrix("mtp_linear", out, Hidden, 2 * Hidden, true);
        return out;
    }

    Layer load(int i, int capacity, int hot, int sparseLayers, int indexBatch = 1, Storage *denseOwner = nullptr,
               int other = -1) {
        Layer l{};
        bool draft = i == -1;
        std::string p = draft ? "mtp_layers.0." : "layers." + std::to_string(i) + ".";
        auto a = p + "attention.";
        if (draft) l.mixer.norm = bf(p + "attention_norm.weight", Hidden);
        else l.mixer = connection(p, "attention");
        bool delta = !draft && pattern[i] == 'M';
        l.project = gpu.make<BF>((delta ? GDP - (denseOwner ? Keys : 0) : Sparse) * Hidden);
        BF *next = l.project;
        auto proj = [&](const char *name, int n, bool mx = false) {
            matrix(a + name, next, n, Hidden, mx);
            next += n * Hidden;
        };
        if (delta) {
            proj("wq", Q);
            if (denseOwner) {
                DeviceGuard guard(other);
                l.peerKeys = denseOwner->make<BF>(Keys * Hidden);
                matrix(a + "wk", l.peerKeys, Keys, Hidden, false);
            } else
                proj("wk", Keys);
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
        char ffn = draft ? 'E' : pattern[i + 1];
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
            if (denseOwner) {
                ffnMatrix(base + "w1", d, Hidden, l.up, l.peerUp, *denseOwner, other);
                ffnMatrix(base + "w2", Hidden, d, l.down, l.peerDown, *denseOwner, other);
            } else {
                l.up = gpu.make<BF>(Hidden * d);
                l.down = gpu.make<BF>(Hidden * d);
                matrix(base + "w1", l.up, d, Hidden, true);
                matrix(base + "w2", l.down, Hidden, d, true);
            }
        }
        return l;
    }
};

} // namespace fastllm::mistral5
