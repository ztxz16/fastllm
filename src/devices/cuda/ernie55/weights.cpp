#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"
#include <cstring>

namespace fastllm::ernie55 {
namespace {
bool Ends(const std::string &name, const std::string &suffix) {
    return name.size() >= suffix.size() && !name.compare(name.size() - suffix.size(), suffix.size(), suffix);
}
int ShardAxis(const std::string &name, const CudaLayerBackend &rank) {
    if (Ends(name, "shared_experts.w2.weight")) return rank.ReplicateSharedExperts() ? -1 : 1;
    if (Ends(name, "shared_experts.w1.weight") || Ends(name, "shared_experts.w3.weight"))
        return rank.ReplicateSharedExperts() ? -1 : 0;
    for (const auto *s : {"lm_head.weight", "self_attn.gate_proj.weight", "linear_q_up_proj.weight", "linear_o_group_proj",
                          "self_attn.q_b_proj.weight", "kv_b_proj.weight", "vha_postmix_U", "vha_postmix_V",
                          "attn_sink", "softmax_offset", "mlp.gate_proj.weight", "mlp.up_proj.weight"})
        if (Ends(name, s))
            return 0;
    for (const auto *s : {"self_attn.o_proj.weight", "mlp.down_proj.weight"})
        if (Ends(name, s))
            return 1;
    return -1;
}
std::unique_ptr<Data> DenseShard(Data &src, int axis, const CudaLayerBackend &rank) {
    auto dims = src.dims;
    AssertInFastLLM(!dims.empty() && src.cpuData && src.unitSizeDiv == 1, "ERNIE dense weight storage");
    if (axis >= 0) {
        AssertInFastLLM(dims.at(axis) % rank.size == 0, "ERNIE TP shard alignment");
        dims[axis] /= rank.size;
    }
    auto out = std::make_unique<Data>(src.dataType, dims);
    out->Allocate(false);
    auto copyPlane = [&](void *dst, const void *src, int rows, size_t bytes) {
        auto *out = static_cast<uint8_t *>(dst);
        auto *in = static_cast<const uint8_t *>(src);
        if (axis == 1) {
            const size_t rowBytes = bytes / rows;
            for (int row = 0; row < rows; ++row)
                std::memcpy(out + row * rowBytes, in + (row * rank.size + rank.id) * rowBytes, rowBytes);
        } else {
            std::memcpy(out, in + (axis == 0 ? rank.id * bytes : 0), bytes);
        }
    };
    copyPlane(out->cpuData, src.cpuData, dims[0], out->GetBytes());
    if (src.dataType == FP8_E4M3) {
        out->blockK = src.blockK;
        out->blockM = src.blockM;
        AssertInFastLLM(src.dims.size() == 2 && src.blockK > 0 && src.blockM > 0 &&
                            (axis != 0 || dims[0] % src.blockK == 0) && (axis != 1 || dims[1] % src.blockM == 0),
                        "ERNIE TP boundary crosses an FP8 scale block");
        int rows = (dims[0] + src.blockK - 1) / src.blockK;
        int cols = (dims[1] + src.blockM - 1) / src.blockM;
        out->scales.resize(size_t(rows) * cols);
        AssertInFastLLM(src.scales.size() == out->scales.size() * (axis < 0 ? 1 : rank.size),
                        "ERNIE FP8 scale plane shape mismatch");
        copyPlane(out->scales.data(), src.scales.data(), rows, out->scales.size() * sizeof(float));
    }
    out->isModelWeight = true;
    out->weightType = src.weightType;
    out->ToDevice(CUDA, std::vector<int>{rank.device});
    return out;
}
// Join complete FP8 row blocks after TP sharding, keeping one copy of the weights.
bool CanJoinProjections(const Data &a, const Data &b) {
    return a.dataType == FP8_E4M3 && b.dataType == FP8_E4M3 && a.dims.size() == 2 &&
           b.dims.size() == 2 && a.dims[1] == b.dims[1] && a.blockM == b.blockM &&
           a.blockK == b.blockK && a.blockK > 0 && a.dims[0] % a.blockK == 0;
}
void JoinProjections(CudaLayerBackend &rank, const std::string &left, const std::string &right, const std::string &name) {
    auto &a = rank.W(left), &b = rank.W(right);
    auto joined = std::make_unique<Data>(FP8_E4M3, std::vector<int>{a.dims[0] + b.dims[0], a.dims[1]});
    joined->blockK = a.blockK;
    joined->blockM = a.blockM;
    joined->scales = a.scales;
    joined->scales.insert(joined->scales.end(), b.scales.begin(), b.scales.end());
    joined->isModelWeight = true;
    joined->weightType = a.weightType;
    joined->ToDevice(CUDA, {rank.device}, false);
    joined->Allocate(false);
    FastllmCudaCopyFromDeviceToDevice(joined->cudaData, a.cudaData, a.GetBytes());
    FastllmCudaCopyFromDeviceToDevice(static_cast<uint8_t *>(joined->cudaData) + a.GetBytes(), b.cudaData, b.GetBytes());
    rank.weights.emplace(name, std::move(joined));
    rank.weights.erase(left);
    rank.weights.erase(right);
}
// Store exact BF16 pairs in consecutive planes. The second weight is a view
// into the first weight's allocation, also used by the single-token GEMV.
void StageProjectionPair(WeightMap &source, const std::string &a, const std::string &b,
                         const std::vector<CudaLayerBackend *> &ranks) {
    auto &left = source.weight.at(a), &right = source.weight.at(b);
    if (left.dims.size() != 2 || left.dims != right.dims) return;
    const size_t elements = left.Count(0);
    Data packed(BFLOAT16, {2 * left.dims[0], left.dims[1]});
    packed.Allocate(false);
    auto *dst = reinterpret_cast<uint16_t *>(packed.cpuData);
    for (auto *src : {&left, &right}) {
        if (src->dataType == BFLOAT16) {
            std::memcpy(dst, src->cpuData, elements * sizeof(uint16_t));
        } else if (src->dataType == FLOAT32) {
            for (size_t i = 0; i < elements; ++i) {
                uint32_t bits;
                std::memcpy(&bits, src->cpuData + i * sizeof(float), sizeof(bits));
                if (bits & 0xffff) return;
                dst[i] = bits >> 16;
            }
        } else return;
        dst += elements;
    }
    for (auto *r : ranks) {
        FastllmCudaSetDevice(r->device);
        auto first = DenseShard(packed, -1, *r);
        first->Resize(left.dims);
        auto second = std::make_unique<Data>();
        second->FakeFrom(*first, elements * sizeof(uint16_t));
        second->Resize(right.dims);
        r->weights.emplace(a, std::move(first));
        r->weights.emplace(b, std::move(second));
    }
    left.FreeSpace();
    right.FreeSpace();
}
// The checkpoint stores separate E2M1 and E8M0 planes. Keep each gate/up
// half contiguous when TP slices the intermediate dimension.
std::unique_ptr<Data> ExpertShard(Data &w, Data *up, const CudaLayerBackend &rank) {
    const int rows = w.dims.at(0), cols = w.dims.at(1);
    const bool gate = up != nullptr;
    const int n = gate ? rows / rank.size : rows;
    const int k = gate ? cols : cols / rank.size;
    AssertInFastLLM(w.dataType == NVFP4 && w.blockK == 1 && w.blockM == 32 && rows % rank.size == 0 &&
                        k % 32 == 0 && (!up || up->dims == w.dims),
                    "ERNIE expert must be group-32 MXFP4");
    auto out = std::make_unique<Data>(NVFP4, std::vector<int>{gate ? 2 * n : n, k});
    out->blockK = 1;
    out->blockM = 32;
    out->Allocate(false);
    for (int half = 0; half < (gate ? 2 : 1); ++half) {
        const Data &src = half ? *up : w;
        auto scales = GetNVFP4ScaleData(src);
        AssertInFastLLM(scales, "ERNIE MXFP4 scale plane missing");
        for (int divisor : {2, 32}) {
            const uint8_t *from = divisor == 2 ? src.cpuData : scales;
            uint8_t *to = divisor == 2 ? out->cpuData : GetNVFP4ScaleData(*out);
            const size_t stride = k / divisor;
            if (gate) {
                std::memcpy(to + half * n * stride, from + rank.id * n * stride, n * stride);
            } else {
                for (int row = 0; row < n; ++row)
                    std::memcpy(to + row * stride, from + (row * rank.size + rank.id) * stride, stride);
            }
        }
    }
    out->isModelWeight = true;
    // Marlin repacks in place and takes ownership of these suballocations.
    // Share the model-weight slabs across experts to bound the CUDA allocation count.
    out->cudaRepackSource = true;
    out->ToDevice(CUDA, std::vector<int>{rank.device});
    return out;
}
} // namespace
void StageWeights(WeightMap &source, const std::vector<CudaLayerBackend *> &ranks, const DecoderLayers &target,
                  int draftLayers, bool groupedExperts) {
    if (groupedExperts) {
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
        const int tp = ranks.size();
        AssertInFastLLM(tp == 4, "ERNIE --moe_atype mxfp8 requires TP4.");
        for (auto *rank : ranks)
            rank->groupedMoe = FastllmCreateMxfp4GroupedTp(rank->device, 2048, 2048 / tp, 512, 10);
        fprintf(stderr, "[FastLLM] ERNIE TP4 routed experts: SM120 MXFP8 x MXFP4 grouped GEMM.\n");
#else
        throw std::runtime_error("ERNIE --moe_atype mxfp8 requires the compiled SM120 grouped GEMM.");
#endif
    }
    const int layers = int(target.size()) + draftLayers;
    auto hasExperts = [&](int layer) {
        return layer >= int(target.size()) || target[layer].feedForward == FeedForwardKind::Moe;
    };
    auto &weights = source.weight;
    // Marlin takes ownership of the GPU allocations at pack time. Keep the
    // staging descriptors local so no empty expert tensors survive loading.
    using Shards = std::vector<std::unique_ptr<Data>>;
    std::vector<std::vector<Shards>> experts(ranks.size());
    for (auto &rank : experts)
        rank.resize(layers);
    for (int layer = 0; layer < layers; ++layer) {
        if (!hasExperts(layer)) continue;
        std::string prefix = "model.layers." + std::to_string(layer) + ".block_sparse_moe.experts.";
        for (auto &rank : experts)
            rank[layer].resize(2 + 2 * 512);
        for (int e = 0; e < 512; ++e) {
            const auto p = prefix + std::to_string(e) + ".";
            Data &gate = weights.at(p + "w1.weight"), &down = weights.at(p + "w2.weight"),
                 &up = weights.at(p + "w3.weight");
            for (auto *r : ranks) {
                FastllmCudaSetDevice(r->device);
                auto &shards = experts[r->id][layer];
                shards[2 + 2 * e] = ExpertShard(gate, &up, *r);
                shards[3 + 2 * e] = ExpertShard(down, nullptr, *r);
            }
            gate.FreeSpace();
            down.FreeSpace();
            up.FreeSpace();
        }
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
        for (auto *r : ranks) {
            if (!r->groupedMoe) continue;
            FastllmCudaSetDevice(r->device);
            auto &shards = experts[r->id][layer];
            std::vector<uint64_t> pointers;
            pointers.reserve(shards.size() - 2);
            for (size_t slot = 2; slot < shards.size(); ++slot)
                pointers.push_back(reinterpret_cast<uint64_t>(shards[slot]->cudaData));
            FastllmBindMxfp4GroupedTp(*r->groupedMoe, layer, pointers);
            shards.clear();
        }
#endif
    }
    bool packPairs = true;
    for (auto *r : ranks) {
        FastllmCudaSetDevice(r->device);
        packPairs &= FastllmCudaRuntimeArch() >= 80;
    }
    for (int layer = 0; packPairs && layer < layers; ++layer) {
        const auto p = "model.layers." + std::to_string(layer) + ".";
        const auto c = p + "self_attn.core_attention.compressor.";
        if (weights.count(c + "linear_wkv.weight"))
            StageProjectionPair(source, c + "linear_wkv.weight", c + "linear_wgate.weight", ranks);
        if (hasExperts(layer))
            StageProjectionPair(source, p + "block_sparse_moe.gate.weight", p + "block_sparse_moe.gate.weight_1", ranks);
    }
    for (auto &entry : weights) {
        auto &name = entry.first;
        auto &src = entry.second;
        if (ranks.front()->weights.count(name) || name.find(".experts.") != std::string::npos || name == "model.embed_tokens.weight")
            continue;
        if (Ends(name, "mapping_proj.weight") || Ends(name, "hc_head_fn")) {
            const int n = src.dims.at(0), k = src.dims.at(1);
            std::vector<float> transposed((size_t)n * k);
            auto raw = (float *)src.cpuData;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < k; ++j)
                    transposed[(size_t)j * n + i] = raw[(size_t)i * k + j];
            std::memcpy(raw, transposed.data(), transposed.size() * sizeof(float));
            src.Reshape({k, n});
        }
        if (Ends(name, "markov_w1.weight")) {
            AssertInFastLLM(src.dataType == BFLOAT16 && src.dims[0] == 256, "ERNIE Markov embedding shape");
            const int vocab = src.dims[1];
            auto in = reinterpret_cast<const uint16_t *>(src.cpuData);
            std::vector<uint16_t> rows(size_t(vocab) * 256);
            for (int k = 0; k < 256; ++k)
                for (int t = 0; t < vocab; ++t) rows[size_t(t) * 256 + k] = in[size_t(k) * vocab + t];
            std::memcpy(src.cpuData, rows.data(), rows.size() * sizeof(uint16_t));
            src.Reshape({vocab, 256});
        }
        for (auto *r : ranks) {
            if (r->id && (name.find(".markov_head.") != name.npos || name.find(".confidence_head.") != name.npos)) continue;
            FastllmCudaSetDevice(r->device);
            auto shard = DenseShard(src, ShardAxis(name, *r), *r);
            if (Ends(name, "self_attn.kv_b_proj.weight") && r->size == 4 && FastllmCudaRuntimeArch() == 120 &&
                SupportsDsaPrefill()) {
                auto mapping = std::make_unique<Data>();
                if (PrepareDsaMapping(*shard, *mapping))
                    r->weights.emplace(name + ".bf16", std::move(mapping));
            }
            r->weights.emplace(name, std::move(shard));
        }
        src.FreeSpace();
    }
    for (auto *r : ranks) {
        FastllmCudaSetDevice(r->device);
        for (int i = 0; i < layers; ++i)
            for (const auto *kind : {"mlp_hyper_connection.", "self_attention_hyper_connection."}) {
                auto p = "model.layers." + std::to_string(i) + "." + kind;
                std::vector<float> a;
                for (auto suffix : {"alpha_pre", "alpha_post", "alpha_res"}) {
                    auto &s = r->W(p + suffix);
                    float v;
                    FastllmCudaCopyFromDeviceToHost(&v, s.cudaData, sizeof(v));
                    a.push_back(v);
                }
                auto scales = std::make_unique<Data>(FLOAT32, std::vector<int>{3}, a);
                scales->ToDevice(CUDA, std::vector<int>{r->device});
                r->weights.emplace(p + "scales", std::move(scales));
            }
        if (r->size == 4 && FastllmCudaRuntimeArch() == 120) {
            for (int i = 0; i < layers; ++i) {
                const auto p = "model.layers." + std::to_string(i) + ".self_attn.";
                if (!r->weights.count(p + "core_attention.compressor.linear_wkv.weight")) continue;
                const auto q = p + "linear_q_down_proj.weight", kv = p + "linear_kv_proj.weight";
                const auto up = p + "linear_q_up_proj.weight", gate = p + "gate_proj.weight";
                if (CanJoinProjections(r->W(q), r->W(kv)) && CanJoinProjections(r->W(up), r->W(gate))) {
                    JoinProjections(*r, q, kv, p + "q_down_kv.weight");
                    JoinProjections(*r, up, gate, p + "q_up_gate.weight");
                }
            }
        }
        if (r->groupedMoe) continue;
        std::vector<std::vector<Data *>> table(layers);
        for (int l = 0; l < layers; ++l)
            for (const auto &shard : experts[r->id][l])
                table[l].push_back(shard.get());
        r->marlin = PrepareMxfp4MarlinRank(r->device, table, 2048, 512, 10);
        AssertInFastLLM(bool(r->marlin), "ERNIE MXFP4 Marlin could not initialize TP shards");
        PackMxfp4MarlinRank(*r->marlin, table);
        experts[r->id].clear();
        FastllmCudaSyncCurrentThreadStream();
    }
}
} // namespace fastllm::ernie55
