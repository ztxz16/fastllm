#include <chrono>
#include "../devices/multicuda/naive-draft-state.h"
namespace fastllm {
using namespace naive_draft_detail;
namespace {
#ifdef USE_CUDA
    int CheckedDraftToken(float token, int vocab) {
        AssertInFastLLM(token >= 0 && token < vocab && token == int(token), "Invalid graph draft token.");
        return int(token);
    }
#endif

    bool DraftIsGreedy(const GenerationConfig &config) {
        if (!config.tool_call_token_mask) return config.IsSimpleGreedy();
        auto unmasked = config;
        unmasked.tool_call_token_mask.reset();
        return unmasked.IsSimpleGreedy();
    }

    void CheckDraftPD(bool ok, const char *message) {
        if (!ok) throw std::runtime_error(std::string("FastKV Naive draft: ") + message);
    }

#ifdef USE_CUDA
    // Both receive paths keep these addresses stable for subsequent verify graphs.
    void ReserveDraftCache(Data &cache, int device, const std::vector<int> &shape, int capacity) {
        cache.dataType = BFLOAT16;
        cache.UpdateUnitSize();
        cache.ToDevice(CUDA, std::vector<int>{device}, false);
        if (cache.expansionDims.empty() || cache.expansionDims[1] < capacity)
            cache.Expansion({1, capacity, shape.back()});
        cache.Resize(shape);
        cache.SetKVCache();
    }

#endif
}

void NaiveN05FlashModel::ConfigureDraftParallel(int ranks, bool replicas) {
    if (ranks < 1 || tpPrepared || !draftContexts.empty())
        throw std::invalid_argument("configure a positive draft group size before warmup");
    draftParallelLayout = (replicas ? "dp:" : "") + std::to_string(ranks);
}

#ifdef USE_CUDA

void NaiveN05FlashModel::PrepareDraftContextTP(DraftContext &context) {
    auto &tp = *draftTP;
    if (tp.dataParallel && context.deviceRank < 0)
        context.deviceRank = tp.nextContextRank++ % tp.devices.size();
    if (!context.workspace) {
        context.workspace = std::make_shared<DraftWorkspace>();
        context.workspace->device = tp.devices.front();
        for (int device : tp.devices) {
            auto rank = std::make_shared<DraftWorkspace>();
            rank->device = device;
            if (!tp.dataParallel && device != tp.devices.front()) rank->tpKV.resize(draftLayers);
            context.workspace->tpRanks.push_back(std::move(rank));
        }
    }
    context.kv.resize(draftLayers);
}



#endif

struct NaiveN05FlashModel::DraftContextFence {
    NaiveN05FlashModel &model;
    ~DraftContextFence() { model.DrainPendingDraftContext(); }
};
std::string NaiveN05FlashModel::DraftPDLayout(bool localReplica) const {
    if (!draftEnabled) return {};
    int ranks = 1, divisor = 1;
#ifdef USE_CUDA
    if (draftTP) {
        if (attentionDP > 1) {
            CheckDraftPD(AttentionTPSize() == 1 && draftTP->dataParallel && draftTP->devices == tpDevices,
                "Group PD requires a full draft replica on each attention owner.");
        } else {
            CheckDraftPD(!draftTP->dataParallel, "Draft DP requires group-local PD placement.");
            ranks = draftTP->devices.size(); divisor = draftTP->attentionDivisor;
        }
        // The generic PD placement map is the target's device group. Draft
        // subgroups use its first N ranks, including nonzero physical devices.
        CheckDraftPD(tpDevices.size() >= size_t(ranks) &&
            std::equal(draftTP->devices.begin(), draftTP->devices.end(), tpDevices.begin()),
            "Naive PD draft TP requires a subgroup of target TP.");
    }
#endif
    std::string layout = ":draft-v2";
    if (localReplica) {
        ranks = divisor = 1;
        CheckDraftPD(attentionDP == 1 || bool(draftTP), "Group PD requires initialized draft replicas.");
        auto checkpoint = weight.dicts.find("dspark.model_path");
        layout += ":local:" + (checkpoint == weight.dicts.end() ? std::string() : checkpoint->second);
    }
    // P transfers committed KV only. Keep the v2 signature identical when D
    // extrapolates the proposal width using the same checkpoint.
    const auto trained = weight.dicts.find("dspark.block_size");
    const int checkpointBlock = trained == weight.dicts.end() ? draftBlock : std::stoi(trained->second);
    for (int value : {draftLayers, checkpointBlock, draftHeads, draftKvHeads, draftHeadDim,
                      draftWindow, ranks, divisor}) layout += ":" + std::to_string(value);
    return layout;
}

void NaiveN05FlashModel::ExportDraftPDState(PDStateWriter &writer, const DraftContext &context, int length, bool planning) {
#ifdef USE_CUDA
    CheckDraftPD(context.pending.empty() && context.committed == length,
        "Naive PD requires a committed draft prefix.");
    const int ranks = draftTP && !draftTP->dataParallel ? draftTP->devices.size() : 1;
    const int divisor = draftTP ? draftTP->attentionDivisor : 1;
    const int width = std::max(1, draftKvHeads / divisor) * draftHeadDim;
    const std::vector<int> shape{1, std::min(length, draftWindow - 1), width};
    CheckDraftPD(!draftTP || (context.workspace && context.workspace->tpRanks.size() == draftTP->devices.size()),
        "Naive PD draft rank state is missing.");
    // Finish all owner streams before FastKV snapshots their committed KV.
    if (!planning) {
        if (draftTP) draftTP->Run([](int) { FastllmCudaSyncCurrentThreadStream(); });
        else FastllmCudaSyncCurrentThreadStream();
        writer.metadata.U32(context.committed);
        writer.metadata.U32(draftLayers); writer.metadata.U32(ranks);
    }
    auto tensor = [&](const Data &value) {
        if (planning) writer.PlanTensor(value);
        else writer.Tensor(value);
    };
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &kv = rank ? context.workspace->tpRanks[rank]->tpKV : context.kv;
        CheckDraftPD(kv.size() == size_t(draftLayers), "Naive PD draft layer state is missing.");
        for (const auto &pair : kv) for (const Data *cache : {&pair.first, &pair.second}) {
            CheckDraftPD(cache->dataType == BFLOAT16 && cache->dims == shape,
                "Naive PD draft KV shape mismatch.");
            tensor(*cache);
        }
    }
    // Normalized prefill tails are needed by aligned prefix checkpoints on D.
    // Proposal distributions, RNG and graph workspaces are local to decode.
    if (!planning) writer.metadata.U32(!context.prefixHidden.dims.empty());
    if (!context.prefixHidden.dims.empty()) tensor(context.prefixHidden);
#endif
}

std::shared_ptr<NaiveN05FlashModel::DraftContext> NaiveN05FlashModel::ImportDraftPDState(
        PDStateReader &reader, int length, int device) {
    auto context = CreateDraftContext({device});
#ifdef USE_CUDA
    ApplyDraftDevice();
    if (draftTP) PrepareDraftContextTP(*context);
    const auto devices = draftTP && draftTP->dataParallel ? std::vector<int>{draftTP->devices.at(context->deviceRank)} :
        draftTP ? draftTP->devices : std::vector<int>{FastllmCudaGetDevice()};
    const int divisor = draftTP ? draftTP->attentionDivisor : 1;
    const int width = std::max(1, draftKvHeads / divisor) * draftHeadDim;
    const std::vector<int> shape{1, std::min(length, draftWindow - 1), width};
    const int committed = reader.metadata.U32();
    const auto layers = reader.metadata.U32(), ranks = reader.metadata.U32();
    CheckDraftPD(committed == length && layers == size_t(draftLayers) && ranks == devices.size(),
        "Naive PD draft prefix or TP size mismatch.");
    if (!draftTP) context->kv.resize(draftLayers);
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        auto &kv = rank ? context->workspace->tpRanks[rank]->tpKV : context->kv;
        FastllmCudaSetDevice(devices[rank]);
        for (auto &pair : kv) for (Data *cache : {&pair.first, &pair.second}) {
            Data value;
            reader.Tensor(value, true);
            CheckDraftPD(value.dataType == BFLOAT16 && value.dims == shape && !value.kvCacheFp8Indexer,
                "Naive PD draft KV shape mismatch.");
            value.ToDevice(CUDA, std::vector<int>{devices[rank]});
            ReserveDraftCache(*cache, devices[rank], shape, draftWindow + draftBlock);
            // Retain warmup/recycled addresses and copy directly from the
            // borrowed transport tensor into its final draft allocation.
            const bool copied = FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                cache->cudaData, value.cudaData, value.GetBytes());
            FastllmCudaSyncCurrentThreadStream();
            CheckDraftPD(copied, "KV restore copy failed.");
        }
    }
    FastllmCudaSetDevice(devices.front());
    if (reader.metadata.U32()) reader.Tensor(context->prefixHidden);
    const auto &tail = context->prefixHidden;
    CheckDraftPD(tail.dims.empty() || (tail.dataType == BFLOAT16 && tail.dims.size() == 3 &&
        tail.dims[0] == 1 && tail.dims[1] > 0 && tail.dims[1] <= std::min(length, draftWindow + GetPageLen() - 1) &&
        tail.dims[2] == embed_dim), "Naive PD draft prefix tail shape mismatch.");
    if (!tail.dims.empty()) context->prefixHidden.ToDevice(CUDA, std::vector<int>{devices.front()});
    reader.End();
    context->committed = length;
#endif
    return context;
}

#ifdef USE_CUDA
// Prefix snapshots and the bounded continuation tail share the request's DP device.
Data &NaiveN05FlashModel::PrepareDraftPrefixStorage(DraftContext &context, int rows) {
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { FastllmCudaSetDevice(previous); }
    } restore{FastllmCudaGetDevice()};
    const int device = draftTP ? draftTP->devices.at(draftTP->dataParallel ? context.deviceRank : 0) : restore.previous;
    FastllmCudaSetDevice(device);
    Data &storage = context.workspace->prefixStorage;
    storage.dataType = BFLOAT16;
    storage.UpdateUnitSize();
    storage.Resize({1, rows, embed_dim});
    storage.ToDevice(CUDA, {device}, false);
    storage.Allocate(false);
    return storage;
}

std::shared_ptr<NaiveN05FlashModel::DraftContext> NaiveN05FlashModel::ReservePDDraft(int length, int device, bool keepTail) {
    auto draft = CreateDraftContext({device});
    PrepareDraftContextTP(*draft);
    const std::vector<int> shape{1, std::min(length, draftWindow - 1), draftKvHeads * draftHeadDim};
    for (auto &pair : draft->kv) {
        ReserveDraftCache(pair.first, device, shape, draftWindow + draftBlock);
        ReserveDraftCache(pair.second, device, shape, draftWindow + draftBlock);
    }
    if (keepTail) {
        Data &tail = PrepareDraftPrefixStorage(*draft, std::min(length, draftWindow + GetPageLen() - 1));
        draft->prefixHidden.FakeFrom(tail, 0); draft->prefixHidden.Resize(tail.dims);
    }
    draft->committed = length;
    return draft;
}
#endif

std::shared_ptr<NaiveN05FlashModel::DraftContext> NaiveN05FlashModel::TakeIdleDraftContext(int rank) {
    std::lock_guard<std::mutex> guard(draftPoolMutex);
    auto range = rank < 0 ? std::make_pair(idleDraftContexts.begin(), idleDraftContexts.end())
                          : idleDraftContexts.equal_range(rank);
    auto selected = idleDraftContexts.end();
    for (auto it = range.second; it != range.first;) {
        const auto &entry = (--it)->second;
        if (entry.context->retiringReaders.load(std::memory_order_acquire) != 0) continue;
        if (selected == idleDraftContexts.end() || entry.order > selected->second.order) selected = it;
        // Equal keys retain insertion order. An unbound request can use any rank.
        if (rank >= 0) break;
    }
    if (selected == idleDraftContexts.end()) return {};
    auto context = std::move(selected->second.context);
    idleDraftContexts.erase(selected);
    return context;
}

void NaiveN05FlashModel::RecycleDraftContext(std::shared_ptr<DraftContext> context, bool replaceWhenFull) {
    const size_t limit = maxBatch > 0 ? size_t(maxBatch) : 512;
    const int rank = context->deviceRank;
    std::shared_ptr<DraftContext> displaced;
    std::lock_guard<std::mutex> guard(draftPoolMutex);
    auto victim = idleDraftContexts.end();
    if (idleDraftContexts.size() >= limit) {
        if (!replaceWhenFull) return;
        victim = std::max_element(idleDraftContexts.begin(), idleDraftContexts.end(),
            [](const auto &a, const auto &b) { return a.second.order < b.second.order; });
    }
    idleDraftContexts.emplace(rank, IdleDraft{++draftPoolOrder, std::move(context)});
    if (victim != idleDraftContexts.end()) {
        displaced = std::move(victim->second.context);
        idleDraftContexts.erase(victim);
    }
}

void NaiveN05FlashModel::SetIdleDraftContexts(std::vector<std::shared_ptr<DraftContext>> contexts) {
    decltype(idleDraftContexts) warmed;
    uint64_t order = 0;
    for (auto &context : contexts) {
        const int rank = context->deviceRank;
        warmed.emplace(rank, IdleDraft{++order, std::move(context)});
    }
    std::lock_guard<std::mutex> guard(draftPoolMutex);
    idleDraftContexts.swap(warmed);
    draftPoolOrder = order;
}

std::shared_ptr<NaiveN05FlashModel::DraftContext> NaiveN05FlashModel::CreateDraftContext(const std::vector<int> &devices) {
    // Transfer only idle allocations. Logical prefix and sampling state belong to the new request.
    auto context = std::make_shared<DraftContext>();
    int owner = -1;
#ifdef USE_CUDA
    if (devices.size() == 1 && draftTP && draftTP->dataParallel) {
        auto it = std::find(draftTP->devices.begin(), draftTP->devices.end(), devices.front());
        if (it != draftTP->devices.end()) owner = int(it - draftTP->devices.begin());
    }
#endif
    context->deviceRank = owner;
    auto idle = TakeIdleDraftContext(owner);
    if (!idle) return context;
    context->deviceRank = idle->deviceRank;
    auto &storage = idle->kvBacking.empty() ? idle->kv : idle->kvBacking;
    context->kv.swap(storage);
    idle->kv.clear(); // Drop retired views before reusing their backing storage.
    context->workspace.swap(idle->workspace);
    auto reset = [](auto &kv) {
        for (auto &pair : kv) for (Data *cache : {&pair.first, &pair.second})
            if (cache->dims.size() == 3) cache->Resize({1, 0, cache->dims[2]});
    };
    reset(context->kv);
#ifdef USE_CUDA
    if (context->workspace)
        for (auto &rank : context->workspace->tpRanks) reset(rank->tpKV);
#endif
    return context;
}

bool NaiveN05FlashModel::RunDraftGraph(int anchor, DraftContext &context, Data &output) {
#ifdef USE_CUDA
    if (draftExperts || !preparingGraphs) return false;
    if (!GetFastllmEnv().cudaGraph || !GetCudaEmbedding() || GetLowMemMode() ||
        draftBlock < 2 || draftBlock >= 32 || draftHeadDim % 4 || draftHeadDim > 256 ||
        context.kv.size() != (size_t)draftLayers) return false;
    ApplyDraftDevice();
#ifndef USE_ROCM
    FastllmCudaLinearGraphScope linearScope(draftLinearGraphWorkspaces[FastllmCudaGetDevice()]);
#endif
    const int device = FastllmCudaGetDevice();
    Data &embedding = DraftWeight("model.embed_tokens.weight");
    Data &mask = weight["dspark.mask_embedding"];
    if (embedding.dataType != BFLOAT16 || mask.dataType != BFLOAT16 ||
        mask.Count(0) != embed_dim) return false;
    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    mask.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    std::vector<void *> inputs{embedding.cudaData, mask.cudaData};
    for (auto &pair : context.kv) for (Data *cache : {&pair.first, &pair.second}) {
        if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
            cache->dataDeviceIds != std::vector<int>{device} || cache->expansionDims.empty() ||
            cache->expansionDims[1] < draftWindow + draftBlock) return false;
        inputs.push_back(cache->cudaData);
    }
    if (context.workspace && (context.workspace->device != device || context.workspace->inputs != inputs))
        context.workspace.reset();
    if (!context.workspace) {
        context.workspace = std::make_shared<DraftWorkspace>();
        context.workspace->device = device;
        context.workspace->inputs = std::move(inputs);
        context.workspace->layers.resize(draftLayers);
        context.workspace->contextLayers.resize(draftLayers);
    }
    auto &state = *context.workspace;
    if (state.disabled) return false;
    auto upload = [&](Data &target, DataType type, void *value) {
        if (target.dims.empty()) {
            target.dataType = type;
            target.UpdateUnitSize();
            target.dataDevice = DataDevice::CUDA;
            target.dataDeviceIds = {device};
            target.Resize({1});
            target.Allocate();
        }
        FastllmCudaCopyFromHostToDevice(target.cudaData, value, sizeof(int));
    };
    float token = anchor;
    int live = context.committed + 1;
    upload(state.id, FLOAT32, &token);
    upload(state.live, INT32, &live);
    const bool shortAttention = std::min(context.committed, draftWindow - 1) + draftBlock <= 256;
    auto &graph = state.graphs[shortAttention ? 0 : 1];
    auto body = [&]() {
        FastllmCudaNaiveDraftInput(state.id, embedding, mask, state.live, draftBlock,
                                  state.hidden, state.positions);
        for (int i = 0; i < draftLayers; ++i) {
            const std::string layer = "dspark.layers." + std::to_string(i) + ".";
            auto &b = state.layers[i];
            KimiK3RMSNorm(state.hidden, weight[layer + "input_layernorm.weight"], draftEps, b.normed);
            auto &cache = context.kv[i];
            const bool mergedQKV = weight.weight.count(layer + "self_attn.mergeqkv.weight");
            if (mergedQKV) DraftLinear(b.normed, weight[layer + "self_attn.mergeqkv.weight"], b.qkv);
            if (!mergedQKV || !FastllmCudaNaiveDraftQKV(b.qkv,
                    weight[layer + "self_attn.q_norm.weight"], weight[layer + "self_attn.k_norm.weight"],
                    state.positions, state.live, cache.first, cache.second, b.q,
                    draftHeads, draftKvHeads, draftHeadDim, draftWindow, draftEps, draftTheta)) {
                if (mergedQKV) {
                    const int qw = draftHeads * draftHeadDim, kw = draftKvHeads * draftHeadDim;
                    Split(b.qkv, -1, 0, qw, b.q);
                    Split(b.qkv, -1, qw, qw + kw, b.k);
                    Split(b.qkv, -1, qw + kw, qw + 2 * kw, b.v);
                } else {
                    DraftLinear(b.normed, weight[layer + "self_attn.q_proj.weight"], b.q);
                    DraftLinear(b.normed, weight[layer + "self_attn.k_proj.weight"], b.k);
                    DraftLinear(b.normed, weight[layer + "self_attn.v_proj.weight"], b.v);
                }
                b.q.Reshape({1, draftBlock * draftHeads, draftHeadDim});
                b.k.Reshape({1, draftBlock * draftKvHeads, draftHeadDim});
                KimiK3RMSNorm(b.q, weight[layer + "self_attn.q_norm.weight"], draftEps, b.q);
                KimiK3RMSNorm(b.k, weight[layer + "self_attn.k_norm.weight"], draftEps, b.k);
                b.q.Reshape({1, draftBlock, draftHeads * draftHeadDim});
                b.k.Reshape({1, draftBlock, draftKvHeads * draftHeadDim});
                FastllmCudaNaiveRope(b.q, state.positions, draftHeads, draftHeadDim, draftHeadDim, draftTheta);
                FastllmCudaNaiveRope(b.k, state.positions, draftKvHeads, draftHeadDim, draftHeadDim, draftTheta);
                FastllmCudaNaiveAppendVerifyCache(cache.first, cache.second, b.k, b.v, state.live, draftWindow);
            }
            FastllmCudaNaiveDraftAttention(b.q, cache.first, cache.second, state.live,
                draftHeads, draftKvHeads, draftHeadDim, draftWindow, shortAttention, b.scores, b.attention);
            DraftLinear(b.attention, weight[layer + "self_attn.o_proj.weight"], b.output);
            AddTo(state.hidden, b.output);
            KimiK3RMSNorm(state.hidden, weight[layer + "post_attention_layernorm.weight"], draftEps, b.normed);
            if (weight.weight.count(layer + "mlp.gateup_proj.weight")) {
                DraftLinear(b.normed, weight[layer + "mlp.gateup_proj.weight"], b.gateUp);
                FastllmCudaNaiveDraftSwiGLU(b.gateUp, b.gate);
            } else {
                DraftLinear(b.normed, weight[layer + "mlp.gate_proj.weight"], b.gate);
                DraftLinear(b.normed, weight[layer + "mlp.up_proj.weight"], b.up);
                Silu(b.gate, b.gate);
                MulTo(b.gate, b.up);
            }
            DraftLinear(b.gate, weight[layer + "mlp.down_proj.weight"], b.output);
            AddTo(state.hidden, b.output);
        }
        KimiK3RMSNorm(state.hidden, weight["dspark.norm.weight"], draftEps, state.normalized);
    };
    if (graph.exec) {
        AssertInFastLLM(FastllmCudaGraphLaunch(graph.exec), "Naive draft graph launch failed.");
    } else {
        body();
        // Warmup resolves weights, cuBLAS and all persistent workspaces. Capture
        // does not commit any KV metadata or advance the proposal RNG.
        if (!graph.Capture(body, state.disabled)) {
            fprintf(stderr, "[Fastllm] Naive draft graph capture failed; using eager.\n");
            return false;
        }
    }
    Copy(state.normalized, output);
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::RunDraftProposalGraph(int anchor, const Data &baseLogits,
        DraftContext &context, std::vector<int> &proposed) {
#ifdef USE_CUDA
    if (!preparingGraphs) return false;
    if (!GetFastllmEnv().cudaGraph || !context.workspace ||
        baseLogits.dataType != BFLOAT16 || baseLogits.dims.size() != 3 ||
        baseLogits.dims[0] != 1 || baseLogits.dims[1] != draftBlock ||
        draftBlock < 2 || draftBlock >= 32 || baseLogits.dims[2] >= (1 << 24)) return false;
    ApplyDraftDevice();
#ifndef USE_ROCM
    FastllmCudaLinearGraphScope linearScope(draftLinearGraphWorkspaces[FastllmCudaGetDevice()]);
#endif
    auto &state = *context.workspace;
    const int device = FastllmCudaGetDevice(), vocab = baseLogits.dims.back();
    if (state.device != device || baseLogits.dataDevice != DataDevice::CUDA ||
        baseLogits.dataDeviceIds != std::vector<int>{device}) return false;
    Data &w1 = weight["dspark.markov_head.markov_w1.weight"];
    Data &w2 = weight["dspark.markov_head.markov_w2.weight"];
    if (w1.dataType != BFLOAT16 || w2.dataType != BFLOAT16 || w1.dims.size() != 2 ||
        w1.dims[0] != vocab || w2.dims != w1.dims || anchor < 0 || anchor >= vocab) return false;
    w1.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    w2.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    auto &p = state.proposal;
    std::vector<void *> weights{w1.cudaData, w2.cudaData};
    if (p.weights != weights || p.logits.dims != baseLogits.dims) {
        p.graph.Clear();
        p.weights = std::move(weights);
        p.disabled = false;
    }
    if (p.disabled) return false;
    // The graph owns stable buffers, not RunDraftHead's temporary return value.
    Copy(baseLogits, p.logits);
    p.ids.dataType = FLOAT32;
    p.ids.Resize({draftBlock + 1});
    p.ids.ToDevice(DataDevice::CUDA, std::vector<int>{device}, false);
    p.ids.Allocate(false);
    float token = anchor;
    FastllmCudaCopyFromHostToDevice(p.ids.cudaData, &token, sizeof(token));
    auto body = [&]() {
        for (int step = 0; step < draftBlock; ++step) {
            FastllmCudaNaiveDraftEmbedding(p.ids, step, w1, p.latent);
            DraftLinear(p.latent, w2, p.bias);
            FastllmCudaNaiveDraftArgmax(p.logits, p.bias, step, p.partial, p.ids);
        }
    };
    if (p.graph.exec) {
        AssertInFastLLM(FastllmCudaGraphLaunch(p.graph.exec), "Naive draft proposal graph launch failed.");
    } else {
        body();
        if (!p.graph.Capture(body, p.disabled)) return false;
    }
    std::vector<float> ids(draftBlock + 1);
    FastllmCudaCopyFromDeviceToHost(ids.data(), p.ids.cudaData, ids.size() * sizeof(float));
    proposed.assign(ids.begin() + 1, ids.end());
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::RunDraftSamplingStep(int previous, int step, const Data &baseLogits,
        DraftContext &context, const GenerationConfig &config, int &token) {
#ifdef USE_CUDA
    if (!preparingGraphs) return false;
    if (!GetFastllmEnv().cudaGraph || !context.workspace || baseLogits.dataType != BFLOAT16 ||
        baseLogits.dims.size() != 3 || baseLogits.dims[0] != 1 ||
        baseLogits.dims[1] <= 0 || baseLogits.dims[1] > draftBlock ||
        step < 0 || step >= baseLogits.dims[1] || baseLogits.dims[2] >= (1 << 24))
        return false;
    ApplyDraftDevice();
#ifndef USE_ROCM
    FastllmCudaLinearGraphScope linearScope(draftLinearGraphWorkspaces[FastllmCudaGetDevice()]);
#endif
    const int device = FastllmCudaGetDevice(), vocab = baseLogits.dims.back();
    const int rows = baseLogits.dims[1], words = (vocab + 31) / 32;
    const auto &devices = baseLogits.dataDeviceIds;
    if (context.workspace->device != device || baseLogits.dataDevice != DataDevice::CUDA ||
        (devices.size() != 1 || devices.front() != device) || previous < 0 || previous >= vocab ||
        context.proposalProbs.dims != std::vector<int>({rows, vocab}) ||
        context.proposalProbs.dataDevice != DataDevice::CUDA ||
        context.proposalProbs.dataDeviceIds != devices)
        return false;
    Data &w1 = weight["dspark.markov_head.markov_w1.weight"];
    Data &w2 = weight["dspark.markov_head.markov_w2.weight"];
    if (w1.dataType != BFLOAT16 || w2.dataType != BFLOAT16 || w1.dims.size() != 2 ||
        w1.dims[0] != vocab || w2.dims != w1.dims) return false;
    w1.ToDevice(DataDevice::CUDA, devices);
    w2.ToDevice(DataDevice::CUDA, devices);
    auto &p = context.workspace->sampling;
    const std::array<void *, 3> inputs{w1.cudaData, w2.cudaData, context.proposalProbs.cudaData};
    if (p.inputs != inputs || p.logits.dims != baseLogits.dims ||
        p.temperature != config.temperature || p.topK != config.top_k || p.topP != config.top_p) {
        p.Clear(); p.disabled = false;
        p.inputs = inputs;
        p.temperature = config.temperature; p.topK = config.top_k; p.topP = config.top_p;
    }
    if (p.disabled || (step > 0 && !p.sampler)) return false;
    if (step == 0) {
        Copy(baseLogits, p.logits);
        for (auto item : {std::make_pair(&p.ids, rows + 1), std::make_pair(&p.mask, words)}) {
            item.first->dataType = item.first == &p.ids ? FLOAT32 : INT32;
            item.first->Resize({item.second});
            item.first->ToDevice(DataDevice::CUDA, devices, false);
            item.first->Allocate(false);
        }
        p.graphs.resize(rows);
        if (!p.sampler)
            p.sampler = FastllmCudaMtpCreateDraftSampler(vocab, config.temperature, config.top_k, config.top_p);
        if (!p.sampler) { p.disabled = true; return false; }
    }
    if (config.tool_call_token_mask) {
        AssertInFastLLM(config.tool_call_token_mask->size() >= (size_t)words, "Invalid draft sampling mask.");
        FastllmCudaCopyFromHostToDevice(p.mask.cudaData, const_cast<uint32_t *>(config.tool_call_token_mask->data()), words * sizeof(uint32_t));
    } else if (step == 0) {
        std::vector<uint32_t> mask(words, ~uint32_t(0));
        FastllmCudaCopyFromHostToDevice(p.mask.cudaData, mask.data(), words * sizeof(uint32_t));
    }
    float id = previous;
    FastllmCudaCopyFromHostToDevice((float *)p.ids.cudaData + step, &id, sizeof(id));
    AssertInFastLLM(FastllmCudaMtpDraftSamplerSetSeed(p.sampler), "Cannot update draft sampling seed.");
    auto body = [&] {
        FastllmCudaNaiveDraftEmbedding(p.ids, step, w1, p.latent);
        DraftLinear(p.latent, w2, p.bias);
        FastllmCudaNaiveDraftSamplingLogits(p.logits, p.bias, p.mask, step, p.row);
        AssertInFastLLM(FastllmCudaMtpDraftSamplerRun(p.sampler, (float *)p.row.cudaData,
            (float *)context.proposalProbs.cudaData + (size_t)step * vocab,
            (float *)p.ids.cudaData + step + 1), "Draft graph sampling failed.");
    };
    auto &graph = p.graphs[step];
    if (graph.exec) {
        AssertInFastLLM(FastllmCudaGraphLaunch(graph.exec), "Draft sampling graph replay failed.");
    } else {
        body();
        if (!graph.Capture(body, p.disabled)) return false;
    }
    FastllmCudaCopyFromDeviceToHost(&id, (float *)p.ids.cudaData + step + 1, sizeof(id));
    token = (int)id;
    AssertInFastLLM(token >= 0 && token < vocab, "Draft sampling graph produced an invalid token.");
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::ApplyDraftDevice() {
    if (tpDevices.empty()) ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
    else {
        ApplyDeviceMap({{"cuda:" + std::to_string(tpDevices.front()), 1}}, 1, 1);
#ifdef USE_CUDA
        // The dispatcher does not select the CUDA context. Events and raw
        // stream operations must use the draft owner's device as well.
        FastllmCudaSetDevice(tpDevices.front());
#endif
    }
}

#ifdef USE_CUDA
void NaiveN05FlashModel::RunDraftMoe(int layer, int rank, const Data &input, Data &output,
        DraftMoeScratch &s, int collectiveRows, bool communicate) {
    const int device = FastllmCudaGetDevice();
    const std::string mlp = "dspark.layers." + std::to_string(layer) + ".mlp.";
    auto local = [&](const std::string &suffix) -> Data & {
        auto &w = weight[mlp + suffix];
        return w.multiDeviceData ? *w.multiDeviceDatas.at(device) : w;
    };
    const int rows = input.Count(0) / embed_dim;
    Data flat(input.dataType, {rows, embed_dim});
    if (rows) {
        flat.FakeFrom(input, 0);
        ToDataType(flat, s.fp32, FLOAT32);
        Linear(s.fp32, local("gate.weight"), Data(), s.logits);
        AssertInFastLLM(FastllmCudaDeepSeekV4RouteScoreTransform(s.logits, 2),
                        "DSpark sqrtsoftplus router failed.");
        SelectExpert(s.logits, s.index, s.score, draftTopK, true, draftRouteScale);
        Linear(flat, local("shared_experts.gateup_proj.weight"), Data(), s.gateUp);
        FastllmCudaNaiveDraftSwiGLU(s.gateUp, s.gate);
        Linear(s.gate, local("shared_experts.down_proj.weight"), Data(), output);
    } else {
        s.index.Resize({0, draftTopK}); s.score.Resize({0, draftTopK});
    }
    if (draftTP && draftTP->moe) {
        if (!communicate) {
            s.routed.dataType = BFLOAT16; s.routed.UpdateUnitSize();
            s.routed.Resize({std::max(1, rows), embed_dim});
            s.routed.ToDevice(CUDA, {device}, false); s.routed.Allocate(false);
            if (rows) output.Reshape(input.dims);
            return;
        }
        FastllmCudaRunMimoEp8MegaLocal(*draftTP->moe, rank, layer, flat, s.index, s.score,
                                      s.routed, collectiveRows);
    } else {
        auto &experts = s.experts[layer];
        if (experts.empty()) {
            experts.resize(2 + 2 * draftExperts);
            s.biases.resize(experts.size());
            for (int e = 0; e < draftExperts; ++e) {
                const auto p = "experts." + std::to_string(e) + ".";
                experts[2 + 2 * e] = &local(p + "gateup_proj.weight");
                experts[3 + 2 * e] = &local(p + "down_proj.weight");
            }
        }
        MergeMOE(flat, s.index, s.score, experts, s.biases, s.w1, s.w2, s.w3,
                 s.currentInput, s.currentOutput, 0.0f, s.routed, layer);
    }
    if (rows) {
        AddTo(output, s.routed);
        output.Reshape(input.dims);
    }
}
#endif

Data &NaiveN05FlashModel::DraftWeight(const std::string &name) {
    Data &data = weight[name];
    return tpDevices.empty() || !data.multiDeviceData ? data :
        *data.multiDeviceDatas.at(tpDevices.front());
}

Data NaiveN05FlashModel::RunDraftTarget(const Data &inputIds, const Data &positions,
        std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config,
        TargetCapture &capture, const TargetBatch *batch) {
    if (!batch && capture.verifying && !tpDevices.empty() && tpSwaRingCache) {
        std::vector<std::pair<Data *, Data *>> caches;
        for (auto &pair : kv) caches.emplace_back(&pair.first, &pair.second);
        std::vector<GenerationConfig> configs{config};
        std::vector<int> lengths{inputIds.dims[1]};
        TargetBatch single{caches, configs, lengths, block_cnt};
        return ForwardTensorParallel(inputIds, positions, kv, config, &capture, capture.selection, &single);
    }
    return tpDevices.empty() ? RunTarget(inputIds, positions, kv, config, &capture, -1, nullptr, nullptr, batch) :
        ForwardTensorParallel(inputIds, positions, kv, config, &capture, capture.selection, batch);
}

void NaiveN05FlashModel::CommitTargetCache(std::vector<std::pair<Data, Data>> &kv,
        int past, int count, bool ringVerify) {
#ifdef USE_CUDA
    // Use the same per-request descriptors and launch tiling for a single
    // verification round as for a batch. Non-ring layouts retain their path.
    if (ringVerify) {
        CommitTargetCaches({&kv}, {past}, {count}, true);
        return;
    }
    auto commit = [&](int device) {
        if (device >= 0 && !kv.front().first.multiDeviceDatas.count(device)) return;
        for (int layer = 0; layer < block_cnt; ++layer) {
            const int length = (slidingLayers[layer] ? std::min(past, window - 1) : past) + count;
            auto &pair = kv[layer];
            Data &key = device < 0 ? pair.first : *pair.first.multiDeviceDatas.at(device);
            Data &value = device < 0 ? pair.second : *pair.second.multiDeviceDatas.at(device);
            key.Resize({1, length, key.dims[2]});
            value.Resize({1, length, value.dims[2]});
            for (Data *cache : {&key, &value})
                if (cache->isPagedKVCache) cache->lastPageLen = length ? (length - 1) % cache->pageLen + 1 : 0;
            if (slidingLayers[layer]) {
                FastllmCudaSetDevice(key.dataDeviceIds.at(0));
                FastllmCudaNaiveTrimCache(key, value, window - 1);
                if (device >= 0 && tpSwaRingCache)
                    FastllmCudaNaiveSwaCacheLayout(key, value, past + count, true);
            }
        }
    };
    if (tpDevices.empty()) commit(-1);
    else {
        std::vector<std::exception_ptr> errors(tpDevices.size());
        tpWorkers.Run(tpDevices, [&](int rank) {
            const int device = tpDevices[rank];
            FastllmCudaSetDevice(device);
            commit(device);
            ForceDeviceSync();
        }, errors);
        for (auto error : errors) if (error) std::rethrow_exception(error);
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto &pair = kv[layer];
            const int length = (slidingLayers[layer] ? std::min(past, window - 1) : past) + count;
            int kept = slidingLayers[layer] ? std::min(length, window - 1) : length;
            pair.first.Resize({1, kept, pair.first.dims[2]});
            pair.second.Resize({1, kept, pair.second.dims[2]});
        }
    }
#endif
}

void NaiveN05FlashModel::CommitTargetCaches(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
        const std::vector<int> &past, const std::vector<int> &counts, bool ringVerify, const std::vector<char> *written) {
    AssertInFastLLM(caches.size() == past.size() && caches.size() == counts.size(), "Invalid target commit batch.");
#ifdef USE_CUDA
    if (!ringVerify) {
        for (size_t i = 0; i < caches.size(); ++i) CommitTargetCache(*caches[i], past[i], counts[i], false);
        return;
    }
    if (CommitBoundVerifyCaches(caches, past, counts, written)) return;
    if (tpDevices.empty()) {
        ApplyDraftDevice();
        std::map<int, std::vector<FastllmNaiveCacheCommit>> updates;
        for (size_t i = 0; i < caches.size(); ++i) for (int layer = 0; layer < block_cnt; ++layer) {
            auto &pair = caches[i]->at(layer);
            Data &key = pair.first, &value = pair.second;
            if (slidingLayers[layer] && (!written || !written->at(i)))
                updates[key.dataDeviceIds.at(0)].push_back({&key, &value, past[i], counts[i]});
            else for (Data *cache : {&key, &value}) {
                const int length = slidingLayers[layer] ? std::min(past[i] + counts[i], window - 1) : past[i] + counts[i];
                FastllmNaiveResizeKVLength(*cache, length, cache->dims[2]);
                if (cache->isPagedKVCache) cache->lastPageLen = length ? (length - 1) % cache->pageLen + 1 : 0;
            }
        }
        for (auto &entry : updates) { FastllmCudaSetDevice(entry.first); FastllmCudaNaiveBatchCommitSwaVerify(entry.second); }
    } else {
        const size_t ranks = tpDevices.size();
        std::vector<std::vector<size_t>> rankRows(ranks);
        bool disjointOwners = true;
        for (size_t r = 0; r < ranks; ++r) rankRows[r].reserve((caches.size() + ranks - 1) / ranks + 1);
        for (size_t i = 0; i < caches.size(); ++i) {
            const auto &ids = caches[i]->front().first.dataDeviceIds;
            if (ids.size() != 1) disjointOwners = false;
            for (int device : ids) {
                for (size_t r = 0; r < ranks; ++r) {
                    if (tpDevices[r] == device) { rankRows[r].push_back(i); break; }
                }
            }
        }
        auto commitRootRow = [&](size_t i) {
            auto &kv = *caches[i];
            for (int layer = 0; layer < block_cnt; ++layer) {
                int kept = slidingLayers[layer] ? std::min(past[i] + counts[i], window - 1) : past[i] + counts[i];
                auto &pair = kv[layer];
                FastllmNaiveResizeKVLength(pair.first, kept, pair.first.dims[2]);
                FastllmNaiveResizeKVLength(pair.second, kept, pair.second.dims[2]);
            }
        };
        std::vector<std::exception_ptr> errors(ranks);
        tpWorkers.Run(tpDevices, [&](int rank) {
            const int device = tpDevices[rank];
            FastllmCudaSetDevice(device);
            const auto &rows = rankRows[rank];
            if (rows.empty()) return;
            std::vector<FastllmNaiveCacheCommit> localUpdates;
            localUpdates.reserve(rows.size() * block_cnt);
            std::map<int, std::vector<FastllmNaiveCacheCommit>> otherUpdates;
            for (size_t i : rows) {
                auto &kv = *caches[i];
                const int p = past[i], c = counts[i];
                const bool skipSwa = written && written->at(i);
                for (int layer = 0; layer < block_cnt; ++layer) {
                    auto &pair = kv[layer];
                    Data &key = pair.first.multiDeviceDatas.size() == 1 && pair.first.dataDeviceIds[0] == device
                        ? *pair.first.multiDeviceDatas.begin()->second : *pair.first.multiDeviceDatas.at(device);
                    Data &value = pair.second.multiDeviceDatas.size() == 1 && pair.second.dataDeviceIds[0] == device
                        ? *pair.second.multiDeviceDatas.begin()->second : *pair.second.multiDeviceDatas.at(device);
                    if (slidingLayers[layer] && !skipSwa) {
                        const int targetDevice = key.dataDeviceIds.at(0);
                        if (targetDevice == device) localUpdates.push_back({&key, &value, p, c});
                        else otherUpdates[targetDevice].push_back({&key, &value, p, c});
                    } else for (Data *cache : {&key, &value}) {
                        const int length = slidingLayers[layer] ? std::min(p + c, window - 1) : p + c;
                        FastllmNaiveResizeKVLength(*cache, length, cache->dims[2]);
                        if (cache->isPagedKVCache) cache->lastPageLen = length ? (length - 1) % cache->pageLen + 1 : 0;
                    }
                }
            }
            bool launched = false;
            if (!localUpdates.empty()) {
                FastllmCudaNaiveBatchCommitSwaVerify(localUpdates);
                launched = true;
            }
            for (auto &entry : otherUpdates) {
                FastllmCudaSetDevice(entry.first);
                FastllmCudaNaiveBatchCommitSwaVerify(entry.second);
                FastllmCudaSyncCurrentThreadStream();
            }
            if (!otherUpdates.empty()) FastllmCudaSetDevice(device);
            // Overlap disjoint root metadata updates with the in-flight SWA commit kernel.
            if (disjointOwners) {
                for (size_t i : rows) commitRootRow(i);
            }
            if (launched) FastllmCudaSyncCurrentThreadStream();
        }, errors);
        for (auto error : errors) if (error) std::rethrow_exception(error);
        if (!disjointOwners) {
            auto commitRoots = [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) commitRootRow(i);
            };
            if (caches.size() < 32) commitRoots(0, caches.size());
            else {
                tpWorkers.Run(tpDevices, [&](int rank) {
                    commitRoots(caches.size() * rank / ranks,
                        caches.size() * (rank + 1) / ranks);
                }, errors);
                for (auto error : errors) if (error) std::rethrow_exception(error);
            }
        }
    }
    RememberVerifyCommit(caches, past, counts);
#endif
}

void NaiveN05FlashModel::SubmitTargetCacheUpdates(
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
        const std::vector<int> &past, const std::vector<int> &counts, int device) {
#ifdef USE_CUDA
        std::map<int, std::vector<FastllmNaiveCacheCommit>> updates;
        for (size_t i = 0; i < caches.size(); ++i) for (int layer = 0; layer < block_cnt; ++layer) {
            auto &pair = caches[i]->at(layer);
            if (device >= 0 && !pair.first.multiDeviceDatas.count(device)) continue;
            Data &key = device < 0 ? pair.first : *pair.first.multiDeviceDatas.at(device);
            Data &value = device < 0 ? pair.second : *pair.second.multiDeviceDatas.at(device);
            if (slidingLayers[layer]) updates[key.dataDeviceIds.at(0)].push_back({&key, &value, past[i], counts[i]});
            else for (Data *cache : {&key, &value}) {
                const int length = past[i] + counts[i];
                FastllmNaiveResizeKVLength(*cache, length, cache->dims[2]);
                if (cache->isPagedKVCache) cache->lastPageLen = length ? (length - 1) % cache->pageLen + 1 : 0;
            }
        }
        for (auto &entry : updates) { FastllmCudaSetDevice(entry.first); FastllmCudaNaiveBatchCommitSwaVerify(entry.second); }
#endif
}

void NaiveN05FlashModel::PublishTargetCacheLengths(
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
        const std::vector<int> &past, const std::vector<int> &counts) {
#ifdef USE_CUDA
    if (!tpDevices.empty()) {
        // Both target and draft producers have completed before roots publish.
        auto commitRoots = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) for (int layer = 0; layer < block_cnt; ++layer) {
                int kept = slidingLayers[layer] ? std::min(past[i] + counts[i], window - 1) : past[i] + counts[i];
                auto &pair = caches[i]->at(layer);
                FastllmNaiveResizeKVLength(pair.first, kept, pair.first.dims[2]);
                FastllmNaiveResizeKVLength(pair.second, kept, pair.second.dims[2]);
            }
        };
        if (caches.size() < 32) commitRoots(0, caches.size());
        else {
            std::vector<std::exception_ptr> errors(tpDevices.size());
            tpWorkers.Run(tpDevices, [&](int rank) {
                commitRoots(caches.size() * rank / tpDevices.size(),
                    caches.size() * (rank + 1) / tpDevices.size());
            }, errors);
            for (auto error : errors) if (error) std::rethrow_exception(error);
        }
    }
#endif
}

std::set<std::string> NaiveN05FlashModel::PDDraftContextWeightNames() const {
    if (!draftKVOnly) return {};
    std::set<std::string> names{"fc.weight", "hidden_norm.weight"};
    for (int layer = 0; layer < draftLayers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".self_attn.";
        for (const char *part : {"k_proj.weight", "v_proj.weight", "k_norm.weight"})
            names.insert(prefix + part);
    }
    return names;
}

void NaiveN05FlashModel::InitDraft() {
    draftEnabled = weight.dicts.count("dspark.model_path") != 0;
    draftKVOnly = draftEnabled && pdPrefillOnly;
    if (!draftEnabled) return;
    auto number = [&](const std::string &name) {
        return std::stof(weight.dicts.at("dspark." + name));
    };
    draftLayers = number("num_hidden_layers");
    draftBlock = number("block_size");
    if (weight.dicts.count("dspark.moe_config.n_routed_experts")) {
        draftExperts = number("moe_config.n_routed_experts");
        draftTopK = number("moe_config.num_experts_per_tok");
        draftRouteScale = number("moe_config.routed_scaling_factor");
        draftExpertWidth = number("moe_config.moe_intermediate_size");
        AssertInFastLLM(draftExperts > 0 && draftTopK > 0 && draftTopK <= draftExperts &&
            draftExpertWidth > 0 && number("moe_config.n_shared_experts") == 1 &&
            weight.dicts.at("dspark.moe_config.scoring_func") == "sqrtsoftplus",
            "Unsupported DSpark MoE router/shared expert configuration.");
    }
    draftHeads = number("num_attention_heads");
    draftKvHeads = number("num_key_value_heads");
    draftHeadDim = number("head_dim");
    draftWindow = number("sliding_window");
    draftEps = number("rms_norm_eps");
    draftTheta = number("rope_parameters.rope_theta");
    std::string error;
    auto layers = json11::Json::parse(weight.dicts.at("dspark.dflash_config.target_layer_ids"), error);
    AssertInFastLLM(error.empty(), "Invalid DSpark target_layer_ids.");
    draftTargetLayers.clear();
    for (auto &layer : layers.array_items()) draftTargetLayers.push_back(layer.int_value());
    AssertInFastLLM(draftLayers > 0 && draftBlock > 1 && draftWindow > 1 && draftKvHeads > 0 &&
                    draftHeads > 0 && draftHeadDim > 0 && draftHeadDim <= 256 &&
                    draftHeads % draftKvHeads == 0 && number("hidden_size") == embed_dim &&
                    number("num_target_layers") == block_cnt &&
                    number("vocab_size") == std::stof(weight.dicts.at("vocab_size")) &&
                    !draftTargetLayers.empty() &&
                    weight.dicts.at("dspark.markov_head_type") == "vanilla" &&
                    weight.dicts.at("dspark.dflash_config.use_mask_embedding") == "true",
                    "Unsupported Naive DSpark configuration.");
    auto layerTypes = json11::Json::parse(weight.dicts.at("dspark.layer_types"), error);
    AssertInFastLLM(error.empty() && (int)layerTypes.array_items().size() == draftLayers &&
                    weight.dicts["dspark.attention_bias"] != "true" &&
                    weight.dicts["dspark.dflash_config.use_target_kv"] != "true" &&
                    weight.dicts["dspark.dflash_config.use_target_kv_inject"] != "true" &&
                    weight.dicts["dspark.dflash_config.use_target_kv_fuse"] != "true",
                    "Unsupported Naive DSpark attention/context mode.");
    for (const auto &type : layerTypes.array_items())
        AssertInFastLLM(type.string_value() == "sliding_attention", "Naive DSpark expects sliding draft layers.");
    for (int layer : draftTargetLayers)
        AssertInFastLLM(layer >= 0 && layer < block_cnt, "DSpark target layer out of range.");
    draftTokens = draftBlock;
    if (const char *value = std::getenv("FASTLLM_DSPARK_TOKENS")) {
        adaptiveDraft = std::string(value) == "auto";
#ifndef USE_CUDA
        AssertInFastLLM(!adaptiveDraft, "Adaptive DSpark requires CUDA.");
#endif
        const int requested = adaptiveDraft ? NaiveDraftWidth::narrow : std::stoi(value);
        AssertInFastLLM(requested > 0 && requested <= std::max(draftBlock, 15),
                        "Naive DSpark supports extrapolation up to 15 candidates.");
        // A narrower verify consumes a prefix of the trained noncausal block.
        // Extrapolation needs more MASK positions in that same backbone pass.
        draftBlock = std::max(draftBlock, requested);
        draftTokens = requested;
    }
    if (const char *value = std::getenv("FASTLLM_DSPARK_CONFIDENCE_THRESHOLD"))
        draftConfidenceThreshold = std::stof(value);
    AssertInFastLLM(draftConfidenceThreshold >= 0 && draftConfidenceThreshold <= 1,
                    "Invalid DSpark confidence threshold.");
    AssertInFastLLM(!adaptiveDraft || (draftBlock >= NaiveDraftWidth::wide && draftConfidenceThreshold == 0),
                    "Adaptive DSpark needs a block of at least 7 and confidence threshold zero.");
    weight.embeddingNames.insert("dspark.markov_head.markov_w1.weight");
    for (auto name : {"dspark.fc.weight", "dspark.markov_head.markov_w2.weight",
                      "dspark.confidence_head.proj.weight", "dspark.layers.*.self_attn.*_proj.weight",
                      "dspark.layers.*.mlp.*_proj.weight"}) weight.linearNames.insert(name);
    // Use the loader's normal merge lifecycle: each merged weight owns its
    // storage, and the original entries are erased before inference begins.
    for (int i = 0; i < draftLayers; ++i) {
        const std::string layer = "dspark.layers." + std::to_string(i) + ".";
        const std::string attn = layer + "self_attn.", mlp = layer + "mlp.";
        if (draftKVOnly) {
            weightMergeRules.push_back(WeightMergeRule({WeightMergeRuleSingle(
                {attn + "k_proj.weight", attn + "v_proj.weight"}, attn + DraftKVProjectionName(), "linear")}));
            continue;
        }
        weightMergeRules.push_back(WeightMergeRule({WeightMergeRuleSingle(
            {attn + "q_proj.weight", attn + "k_proj.weight", attn + "v_proj.weight"},
            attn + "mergeqkv.weight", "linear")}));
        auto mergeExpert = [&](const std::string &base) {
            weightMergeRules.push_back(WeightMergeRule({WeightMergeRuleSingle(
                {base + "gate_proj.weight", base + "up_proj.weight"},
                base + "gateup_proj.weight", "linear")}));
        };
        mergeExpert(draftExperts ? mlp + "shared_experts." : mlp);
        for (int e = 0; e < draftExperts; ++e)
            mergeExpert(mlp + "experts." + std::to_string(e) + ".");
    }
}

bool NaiveN05FlashModel::AppendDraftContextFused(Data &hidden, int start, DraftContext &context) {
#ifdef USE_CUDA
    const std::vector<int> devices{FastllmCudaGetDevice()};
    // Avoid a prefill-sized intermediate and preserve the original low-memory path.
    if (GetLowMemMode() || draftLayers <= 0 || draftKvHeads <= 0 ||
        draftHeadDim <= 0 || draftHeadDim > 256 || draftHeadDim % 2 ||
        hidden.dims.size() != 3 || hidden.dims[0] != 1 || hidden.dims[1] <= 0 ||
        (int64_t)hidden.dims[1] > (int64_t)draftBlock + 1 || hidden.dims[1] >= draftWindow ||
        hidden.dataType != BFLOAT16 || hidden.dataDevice != DataDevice::CUDA ||
        !hidden.cudaData || hidden.multiDeviceData ||
        hidden.dataDeviceIds != devices ||
        hidden.strides.size() != 3 || hidden.strides[2] != 1 ||
        hidden.strides[1] != hidden.dims[2] ||
        hidden.strides[0] != (uint64_t)hidden.dims[1] * hidden.dims[2]) return false;
    const int64_t width64 = (int64_t)draftKvHeads * draftHeadDim;
    if (width64 > INT_MAX / 2 / draftLayers || hidden.dims[2] <= 0 ||
        (int64_t)draftWindow + draftBlock > INT_MAX) return false;
    const int width = (int)width64;
    std::vector<Data> local(context.workspace ? 0 : draftLayers);
    std::vector<const Data *> raw, norms;
    // K/V are row views into the loader-owned QKV matrix. Never pack a second
    // copy of the weights, even when all layers share the context input.
    for (int i = 0; i < draftLayers; ++i) {
        const auto name = "dspark.layers." + std::to_string(i) + ".self_attn.";
        auto merged = weight.weight.find(name + DraftKVProjectionName());
        if (merged == weight.weight.end()) return false;
        const Data &qkv = merged->second;
        if (qkv.dataType != BFLOAT16 || qkv.multiDeviceData ||
            qkv.dims != std::vector<int>{(DraftContextQueryHeads() + 2 * draftKvHeads) * draftHeadDim, hidden.dims[2]} ||
            qkv.strides != std::vector<uint64_t>{(uint64_t)hidden.dims[2], 1} ||
            qkv.dataDevice != DataDevice::CUDA || qkv.dataDeviceIds != devices || !qkv.cudaData)
            return false;
        Data &norm = weight[name + "k_norm.weight"];
        if (norm.dataType != FLOAT32 || norm.multiDeviceData ||
            norm.dims != std::vector<int>{draftHeadDim} || norm.strides != std::vector<uint64_t>{1} ||
            norm.dataDevice != DataDevice::CUDA || norm.dataDeviceIds != devices || !norm.cudaData)
            return false;
        norms.push_back(&norm);
    }
    for (int i = 0; i < draftLayers; ++i) {
        Data &qkv = weight["dspark.layers." + std::to_string(i) + ".self_attn." + DraftKVProjectionName()];
        Data view;
        view.FakeFrom(qkv, (size_t)DraftContextQueryHeads() * draftHeadDim * hidden.dims[2] * sizeof(uint16_t));
        view.Resize({2 * width, hidden.dims[2]});
        Data &output = context.workspace ? context.workspace->contextLayers[i].raw : local[i];
        DraftLinear(hidden, view, output);
        raw.push_back(&output);
    }
    if (!FastllmCudaNaiveDraftKV(raw, norms, start, context.kv,
            draftKvHeads, draftHeadDim, draftWindow,
            draftWindow + draftBlock, draftEps, draftTheta)) return false;
    context.committed = start + hidden.dims[1];
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::AppendDraftContext(Data &hidden, int start, DraftContext &context) {
    context.continuationSerial = 0;
#ifdef USE_CUDA
    ApplyDraftDevice();
    if (AppendDraftContextTP(hidden, start, context)) return;
    if (AppendDraftContextFused(hidden, start, context)) return;
    int length = hidden.dims[1];
    // Only the last window - 1 context positions can be visible to the next block.
    int begin = std::max(0, length - draftWindow + 1);
    // Retain only small decode/verification workspaces, never a prefill-sized
    // hidden feature matrix. The request already owns their graph lifetime.
    auto *buffers = context.workspace && length <= draftBlock + 1
        ? context.workspace.get() : nullptr;
    Data localSelected;
    Data &selected = buffers ? buffers->contextSelected : localSelected;
    Split(hidden, 1, begin, length, selected);
    length -= begin;
    std::vector<float> positions(length);
    for (int i = 0; i < length; ++i) positions[i] = start + begin + i;
    Data pos(FLOAT32, {1, length}, positions);
    context.kv.resize(draftLayers);
    for (int i = 0; i < draftLayers; ++i) {
        std::string layer = "dspark.layers." + std::to_string(i) + ".self_attn.";
        Data localKey, localValue;
        Data &key = buffers ? buffers->contextLayers[i].key : localKey;
        Data &value = buffers ? buffers->contextLayers[i].value : localValue;
        auto merged = weight.weight.find(layer + DraftKVProjectionName());
        if (merged != weight.weight.end()) {
            Data &qkvWeight = merged->second;
            qkvWeight.ToDevice(DataDevice::CUDA, std::vector<int>{FastllmCudaGetDevice()});
            Data keyWeight, valueWeight;
            const int qw = DraftContextQueryHeads() * draftHeadDim, kw = draftKvHeads * draftHeadDim;
            keyWeight.FakeFrom(qkvWeight, (size_t)qw * embed_dim * sizeof(uint16_t));
            valueWeight.FakeFrom(qkvWeight, (size_t)(qw + kw) * embed_dim * sizeof(uint16_t));
            keyWeight.Resize({kw, embed_dim});
            valueWeight.Resize({kw, embed_dim});
            DraftLinear(selected, keyWeight, key);
            DraftLinear(selected, valueWeight, value);
        } else {
            DraftLinear(selected, weight[layer + "k_proj.weight"], key);
            DraftLinear(selected, weight[layer + "v_proj.weight"], value);
        }
        key.Reshape({1, length * draftKvHeads, draftHeadDim});
        KimiK3RMSNorm(key, weight[layer + "k_norm.weight"], draftEps, key);
        key.Reshape({1, length, draftKvHeads * draftHeadDim});
        pos.ToDevice(key.dataDevice, key.dataDeviceIds);
        FastllmCudaNaiveRope(key, pos, draftKvHeads, draftHeadDim, draftHeadDim, draftTheta);
        // Draft KV is bounded per request and retains its existing allocation
        // path; the target pool reserves only target pages and SWA slots.
        AppendCache(context.kv[i].first, key, BFLOAT16, draftWindow + draftBlock, false);
        AppendCache(context.kv[i].second, value, BFLOAT16, draftWindow + draftBlock, false);
        // Retain bounded draft KV storage between proposal/commit rounds.
        // Copying the suffix discards capacity and reallocates ten buffers
        // on every round once the draft window is full.
        FastllmCudaNaiveTrimCache(context.kv[i].first, context.kv[i].second, draftWindow - 1);
    }
    context.committed = start + begin + length;
#endif
}

#ifdef USE_CUDA
bool NaiveN05FlashModel::StageOwnerRestore(PDResidentRestore &job, std::function<void()> windowCopy,
        const std::shared_ptr<PrefixSnapshot> &snapshot, const std::shared_ptr<DraftContext> &context, int rank) {
    if (!draftKVOnly || !draftTP || !draftTP->dataParallel || draftTP->devices != tpDevices ||
        !draftContextStorage || !context->workspace || context->deviceRank != rank ||
        context->kv.size() != size_t(draftLayers) || !snapshot->draftReady ||
        !FastllmCudaPeerAccessInit(draftTP->devices)) return false;
    const auto &storage = context->workspace->prefixStorage;
    const int rows = std::min(snapshot->length, draftWindow - 1);
    const size_t bytes = size_t(rows) * embed_dim * sizeof(uint16_t);
    const auto &shard = snapshot->pool->DraftShard(snapshot->slot);
    if (rows <= 0 || shard.dataType != BFLOAT16 || !shard.cudaData ||
        shard.dataDeviceIds != std::vector<int>{tpDevices[rank]} || storage.dataType != BFLOAT16 ||
        storage.dataDeviceIds != std::vector<int>{tpDevices[rank]} || !storage.cudaData ||
        storage.expansionBytes < bytes) return false;
    job.runRanks = [this](const std::function<void(int)> &run) {
        draftTP->Run([&](int rank) {
            try { run(rank); }
            catch (...) { FastllmCudaSyncCurrentThreadStream(); throw; }
            FastllmCudaSyncCurrentThreadStream();
        });
    };
    job.work = [this, windowCopy = std::move(windowCopy), snapshot, context, rank, rows, bytes] {
        windowCopy();
        Data hidden;
        hidden.FakeFrom(snapshot->pool->DraftShard(snapshot->slot), snapshot->pool->DraftOffset(snapshot->slot));
        hidden.Resize({1, rows, embed_dim});
        AppendDraftKVOnRank(hidden, snapshot->length - rows, *context, rank);
        // Both the input checkpoint and per-request prefixStorage live on the draft owner.
        Data &storage = context->workspace->prefixStorage;
        AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(storage.cudaData, hidden.cudaData, bytes),
                        "Cannot restore draft prefix features.");
        ClearDraftPrefixHidden(context->prefixHidden);
        context->prefixHidden.FakeFrom(storage, 0);
        context->prefixHidden.Resize(hidden.dims);
        context->committed = snapshot->length;
    };
    return true;
}
#endif

void NaiveN05FlashModel::RestoreDraftPrefix(const PrefixSnapshot &snapshot, int length, DraftContext &context) {
#ifdef USE_CUDA
    ApplyDraftDevice();
    if (draftTP) PrepareDraftContextTP(context);
    const int rows = std::min(length, draftWindow - 1);
    Data &shard = snapshot.pool->DraftShard(snapshot.slot);
    Data local, hidden;
    Data &storage = context.workspace ? PrepareDraftPrefixStorage(context, draftWindow + GetPageLen() - 1) : local;
    if (!context.workspace) {
        local.dataType = BFLOAT16; local.UpdateUnitSize();
        local.Resize({1, rows, embed_dim});
        local.ToDevice(CUDA, {FastllmCudaGetDevice()}, false); local.Allocate(false);
    }
    FastllmCudaSetDevice(storage.dataDeviceIds.front());
    void *src = (uint8_t *)shard.cudaData + snapshot.pool->DraftOffset(snapshot.slot);
    const size_t bytes = (size_t)rows * embed_dim * sizeof(uint16_t);
    if (shard.dataDeviceIds.front() == storage.dataDeviceIds.front()) {
        AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(storage.cudaData, src, bytes),
                       "Draft prefix restore failed.");
    } else {
        // The snapshot pins the published source. The new context owns the destination.
        FastllmCudaCopyOrderedPeer(storage.dataDeviceIds.front(), storage.cudaData,
            shard.dataDeviceIds.front(), src, bytes);
    }
    hidden.FakeFrom(storage, 0); hidden.Resize({1, rows, embed_dim});
    AppendDraftContext(hidden, length - rows, context);
    if (context.workspace) {
        context.prefixHidden.FreeSpace();
        context.prefixHidden.FakeFrom(storage, 0); context.prefixHidden.Resize(hidden.dims);
    } else Copy(hidden, context.prefixHidden);
    FastllmCudaSyncCurrentThreadStream();
    ApplyDraftDevice();
#endif
}

void NaiveN05FlashModel::ProjectDraftContext(Data &combined, Data &projected, Data &hidden) {
    Data &fc = weight["dspark.fc.weight"], &norm = weight["dspark.hidden_norm.weight"];
#ifdef USE_CUDA
    const int rows = combined.dims[1], width = combined.dims[2];
    const int ranks = draftTP ? draftTP->devices.size() : 1;
#ifndef USE_ROCM
    if (draftTP && !draftTP->dataParallel && ranks == 8 && draftContextStorage &&
        draftContextStorage->tpRanks.size() == size_t(ranks) && rows >= 2 && rows <= 8 && embed_dim == 4096) {
        auto &ws = *draftContextStorage;
        std::vector<FastllmDraftProjectionRank> buffers;
        for (auto &r : ws.tpRanks) buffers.push_back({&r->combined, &r->projected, r->done});
        if (FastllmCudaProjectDraftFeatures(draftTP->devices, buffers, combined, fc, norm, projected, hidden, draftEps,
                [&](const auto &body) { draftTP->Run(body); }, [&] { ws.RecordPeerEvent(ws.ready); return ws.ready; }))
            return;
    }
#endif
    if (draftTP && draftContextStorage && fc.IsTensorParallelReplicated() &&
        rows >= ranks * 16 && combined.dataType == BFLOAT16 &&
        combined.dataDevice == DataDevice::CUDA && !combined.multiDeviceData) {
        auto &ws = *draftContextStorage;
        const int root = draftTP->devices.front();
        hidden.dataType = BFLOAT16; hidden.UpdateUnitSize(); hidden.Resize({1, rows, embed_dim});
        hidden.ToDevice(DataDevice::CUDA, {root}, false); hidden.Allocate(false);
        // Let each peer wait on the actual producer stream of this invocation.
        FastllmCudaEventRecordCurrentThread(ws.done);
        draftTP->Run([&](int rank) {
            auto &r = *ws.tpRanks[rank];
            const int first = int(int64_t(rows) * rank / ranks);
            const int count = int(int64_t(rows) * (rank + 1) / ranks) - first;
            Data view; view.FakeFrom(combined, size_t(first) * width * sizeof(uint16_t));
            view.Resize({1, count, width});
            Data *input = &view;
            if (rank) {
                auto &local = r.combined;
                local.dataType = BFLOAT16; local.UpdateUnitSize(); local.Resize(view.dims);
                local.ToDevice(DataDevice::CUDA, {r.device}, false); local.Allocate(false);
                FastllmCudaCurrentThreadStreamWaitEvent(ws.done);
                AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(r.device, local.cudaData,
                    root, view.cudaData, view.GetBytes()), "Draft context row transfer failed.");
                input = &local;
            }
            DraftLinear(*input, *fc.multiDeviceDatas.at(r.device), r.projected);
            KimiK3RMSNorm(r.projected, *norm.multiDeviceDatas.at(r.device), draftEps, r.committedHidden);
            void *destination = (uint16_t *)hidden.cudaData + size_t(first) * embed_dim;
            bool copied = rank ? FastllmCudaMemcpyPeerAsyncCurrentThread(root, destination,
                    r.device, r.committedHidden.cudaData, r.committedHidden.GetBytes()) :
                FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(destination,
                    r.committedHidden.cudaData, r.committedHidden.GetBytes());
            AssertInFastLLM(copied, "Draft context result transfer failed.");
            FastllmCudaEventRecordCurrentThread(r.done);
        });
        for (int rank = 1; rank < ranks; ++rank)
            FastllmCudaCurrentThreadStreamWaitEvent(ws.tpRanks[rank]->done);
        return;
    }
    const int root = draftTP ? draftTP->devices.front() : FastllmCudaGetDevice();
    Data &localFC = fc.IsTensorParallelReplicated() ? *fc.multiDeviceDatas.at(root) : fc;
    Data &localNorm = norm.IsTensorParallelReplicated() ? *norm.multiDeviceDatas.at(root) : norm;
    DraftLinear(combined, localFC, projected);
    KimiK3RMSNorm(projected, localNorm, draftEps, hidden);
#else
    DraftLinear(combined, fc, projected);
    KimiK3RMSNorm(projected, norm, draftEps, hidden);
#endif
}

bool NaiveN05FlashModel::NeedsDraftPrefillHidden(const Data &key, int end, int promptLength) const {
    const int keep = draftWindow + GetPageLen() - 1;
    if (end > promptLength - keep) return true;
    // An early PD fork needs the same normalized draft window as the prompt tail.
    const int fork = PDBranchCheckpointEnd(key);
    return fork > 0 && end <= fork && end > fork - keep;
}

void NaiveN05FlashModel::CommitDraftContext(TargetCapture &capture, int tokens,
        DraftContext &context, std::vector<std::pair<Data, Data>> &kv, int nextAnchor, bool onOwner) {
    if (!onOwner) {
        ApplyDraftDevice();
        if (TryCommitDraftContexts(capture,{tokens},{tokens},{&context},nextAnchor)) return;
    }
#ifdef USE_CUDA
    if (CommitPackedDraftContext(capture, tokens, context, kv, nextAnchor, onOwner)) return;
#endif
    Data localCombined, localProjected, localHidden;
#ifdef USE_CUDA
    auto *buffers = draftContextStorage ? draftContextStorage.get() :
        context.workspace && tokens <= draftBlock + 1 ? context.workspace.get() : nullptr;
    Data &combined = buffers ? buffers->combined : localCombined;
    Data &projected = buffers ? buffers->projected : localProjected;
    Data &hidden = buffers ? buffers->committedHidden : localHidden;
    // Only the sliding draft window and the preceding aligned checkpoint can
    // survive a prefill. Discard earlier rows before concatenation/projection.
    const int firstRow = capture.verifying ? 0 : std::max(0, tokens - draftWindow - GetPageLen() + 1);
    const int rowsToCommit = tokens - firstRow, oldCommitted = context.committed;
    std::vector<Data> views(draftTargetLayers.size());
    std::vector<const Data *> inputs;
    for (size_t i = 0; i < draftTargetLayers.size(); ++i) {
        const Data &source = capture.hidden.at(draftTargetLayers[i]);
        if (firstRow) {
            views[i].FakeFrom(source, (size_t)firstRow * embed_dim * source.unitSize);
            views[i].Resize({1, rowsToCommit, embed_dim}); inputs.push_back(&views[i]);
        } else inputs.push_back(&source);
    }
    bool joinedOnDevice = FastllmCudaNaiveDraftConcat(inputs, rowsToCommit, combined);
#else
    Data &combined = localCombined, &projected = localProjected, &hidden = localHidden;
    const int firstRow = 0, oldCommitted = context.committed;
    bool joinedOnDevice = false;
#endif
    if (!joinedOnDevice) {
        bool first = true;
        for (int layer : draftTargetLayers) {
            Data selected, joined;
            Split(capture.hidden.at(layer), 1, firstRow, tokens, selected);
            if (first) { Copy(selected, combined); first = false; }
            else { Cat(combined, selected, -1, joined); Copy(joined, combined); }
        }
    }
#ifdef USE_CUDA
    // Place the retained projections before their first use on the root device.
    if (draftKVOnly && !draftTP) PrepareDraftTP();
#endif
    ProjectDraftContext(combined, projected, hidden);
    AppendDraftContext(hidden, oldCommitted + firstRow, context);
#ifdef USE_CUDA
    if (!capture.verifying && tokens > 1 && saveHistoryChat && prefixPool && prefixPool->draftSlotBytes) {
        // Keep enough normalized prefill input for an aligned checkpoint's
        // complete draft window, even when the final chunk is very short.
        const int keep = draftWindow + GetPageLen() - 1;
        const int hiddenDevice = hidden.dataDeviceIds.front();
        const int tailDevice = draftTP && draftTP->dataParallel && context.deviceRank >= 0
            ? draftTP->devices.at(context.deviceRank) : hiddenDevice;
        Data joined, prevLocal;
        if (hidden.dims[1] < keep && !context.prefixHidden.dims.empty()) {
            Data *prev = &context.prefixHidden;
            if (prev->dataDeviceIds != std::vector<int>{hiddenDevice}) {
                FastllmCudaSetDevice(hiddenDevice);
                prevLocal.dataType = prev->dataType; prevLocal.UpdateUnitSize();
                prevLocal.Resize(prev->dims);
                prevLocal.ToDevice(DataDevice::CUDA, {hiddenDevice}, false); prevLocal.Allocate(false);
                FastllmCudaCopyOrderedPeer(hiddenDevice, prevLocal.cudaData,
                    prev->dataDeviceIds.front(), prev->cudaData, prev->GetBytes());
                prev = &prevLocal;
            }
            Cat(*prev, hidden, 1, joined);
        } else { joined.Resize(hidden.dims); joined.FakeFrom(hidden, 0); }
        const int rows = std::min(keep, joined.dims[1]);
        void *tailSrc = (uint16_t *)joined.cudaData + (size_t)(joined.dims[1] - rows) * embed_dim;
        const size_t tailBytes = (size_t)rows * embed_dim * sizeof(uint16_t);
        if (context.workspace) {
            Data &storage = PrepareDraftPrefixStorage(context, keep);
            context.prefixHidden.FreeSpace();
            context.prefixHidden.FakeFrom(storage, 0); context.prefixHidden.Resize({1, rows, embed_dim});
            if (tailDevice == hiddenDevice) {
                FastllmCudaCopyFromDeviceToDevice(context.prefixHidden.cudaData, tailSrc, tailBytes);
            } else {
                FastllmCudaCopyOrderedPeer(tailDevice, context.prefixHidden.cudaData,
                    hiddenDevice, tailSrc, tailBytes);
            }
        } else {
            Data tail;
            Split(joined, 1, joined.dims[1] - rows, joined.dims[1], tail);
            context.prefixHidden.CopyFrom(tail);
            if (tailDevice != hiddenDevice)
                context.prefixHidden.ToDevice(DataDevice::CUDA, std::vector<int>{tailDevice});
        }
        const int start = context.committed - rows;
        FastllmCudaSetDevice(tailDevice);
        if (!capture.prefixes.empty()) for (const auto &snapshot : capture.prefixes.front()) {
            const int count = std::min(snapshot->length, draftWindow - 1);
            const int begin = snapshot->length - count - start;
            if (begin < 0 || begin + count > rows) continue;
            Data &storage = prefixPool->DraftShard(snapshot->slot);
            void *dst = (uint8_t *)storage.cudaData + prefixPool->DraftOffset(snapshot->slot);
            void *src = (uint16_t *)context.prefixHidden.cudaData + (size_t)begin * embed_dim;
            const size_t bytes = (size_t)count * embed_dim * sizeof(uint16_t);
            if (storage.dataDeviceIds.front() == tailDevice) {
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(dst, src, bytes),
                               "Draft prefix copy failed.");
            } else {
                // The new slot is exclusive until publication. Complete the
                // producer-stream copy before making the checkpoint visible.
                FastllmCudaCopyOrderedPeer(storage.dataDeviceIds.front(), dst,
                    tailDevice, src, bytes);
            }
            snapshot->draftReady = true;
        }
        if (tailDevice != hiddenDevice) {
            FastllmCudaSyncCurrentThreadStream();
            FastllmCudaSetDevice(hiddenDevice);
        }
    } else ClearDraftPrefixHidden(context.prefixHidden);
    // TP workers use other per-thread streams but share the allocation pool.
    // Finish draft KV writes before retiring captured features/temporaries:
    // the next prefill chunk may immediately reuse their storage on a worker.
    if (tpDevices.size() > 1) FastllmCudaSyncCurrentThreadStream();
#endif
}

#ifdef USE_CUDA
// The dynamic draft graph binds request KV addresses at replay. Slide the
// chronological view into the existing rounded allocation; when its spare
// rows run out, let the ordinary batched trim compact the suffix to row zero.
int NaiveN05FlashModel::DraftContext::SlidingCapacity(int reserve, int width) const {
    if (kv.empty() || kv.front().first.dims.size() != 3) return 0;
    const int old = kv.front().first.dims[1];
    auto &storage = kvBacking.empty() ? kv : kvBacking;
    int capacity = INT_MAX;
    for (size_t layer = 0; layer < kv.size(); ++layer) {
        const Data *live[] = {&kv[layer].first, &kv[layer].second};
        const Data *base[] = {&storage[layer].first, &storage[layer].second};
        for (int i = 0; i < 2; ++i) {
            if (live[i]->dims.size() != 3 || live[i]->dims[1] != old || !base[i]->cudaData ||
                base[i]->dataType != BFLOAT16 || base[i]->dataDevice != CUDA || base[i]->isFake || base[i]->cudaDataBorrowed ||
                !base[i]->isKVCache || !FastllmNaiveCanResizeKVLength(*base[i], reserve, width) ||
                live[i]->cudaData != (uint16_t *)base[i]->cudaData + size_t(kvOffset) * width) return 0;
            capacity = std::min(capacity, base[i]->expansionDims[1]);
        }
    }
    return capacity;
}

void NaiveN05FlashModel::DraftContext::BindKVView(int next, int length, int width) {
    if (kvBacking.empty()) {
        std::vector<std::pair<Data, Data>> views(kv.size());
        kvBacking.swap(kv);
        kv.swap(views);
        for (size_t layer = 0; layer < kv.size(); ++layer) {
            auto init = [](Data &view, const Data &owner) {
                view.dataType = owner.dataType; view.UpdateUnitSize();
                view.dataDevice = owner.dataDevice; view.dataDeviceIds = owner.dataDeviceIds;
                view.dims = owner.dims; view.strides = owner.strides;
                view.expansionDims = owner.expansionDims;
                view.isKVCache = view.cudaDataBorrowed = true;
            };
            init(kv[layer].first, kvBacking[layer].first);
            init(kv[layer].second, kvBacking[layer].second);
        }
    }
    for (size_t layer = 0; layer < kv.size(); ++layer) {
        auto bind = [&](Data &view, const Data &owner) {
            view.cudaData = (uint16_t *)owner.cudaData + size_t(next) * width;
            view.dims[1] = length;
            view.expansionDims[1] = owner.expansionDims[1] - next;
            view.expansionSize = view.strides[0] = size_t(view.expansionDims[1]) * width;
            view.expansionBytes = view.expansionSize * sizeof(uint16_t);
        };
        bind(kv[layer].first, kvBacking[layer].first);
        bind(kv[layer].second, kvBacking[layer].second);
    }
    kvOffset = next;
}

void NaiveN05FlashModel::DraftContext::SlideKV(int count, int window, int reserve, int width) {
    const int old = kv.front().first.dims[1];
    const int drop = std::max(0, old + count - (window - 1));
    if (!drop) return;
    const int capacity = SlidingCapacity(reserve, width);
    if (capacity <= reserve) return;
    const int next = drop <= capacity - reserve - kvOffset ? kvOffset + drop : 0;
    BindKVView(next, old + kvOffset - next, width);
}

bool NaiveN05FlashModel::DraftContext::PrepareKVAppend(int maxCount, int window, int reserve, int width,
        std::vector<FastllmNaiveTrimItem> *pendingTrims) {
    const int capacity = SlidingCapacity(reserve, width);
    if (capacity <= reserve) return false;
    const int old = kv.front().first.dims[1];
    if (old < 0 || old > window - 1) return false;
    const int maxDrop = std::max(0, old + maxCount - (window - 1));
    if (maxDrop > capacity - reserve) return false;
    if (maxDrop > capacity - reserve - kvOffset) {
        // Compact only the live prefix, before sampling. Every legal accepted
        // length can now append in place and advance the view without copying.
        BindKVView(0, old + kvOffset, width);
        if (pendingTrims) {
            for (auto &pair : kv) pendingTrims->push_back({&pair.first, &pair.second, old});
        } else {
            for (auto &pair : kv) FastllmCudaNaiveTrimCache(pair.first, pair.second, old);
        }
    }
    return true;
}
#endif

#ifdef USE_CUDA
// Shifted cache views require a dynamic pointer table on every draft rank.
bool NaiveN05FlashModel::CanSlideDraftKV() const {
    return draftTP && draftTP->dataParallel && (!GetFastllmEnv().cudaGraph ||
        (draftBatchStorage && draftBatchStorage->tpRanks.size() == draftTP->devices.size() &&
         std::all_of(draftBatchStorage->tpRanks.begin(), draftBatchStorage->tpRanks.end(),
                     [](const auto &rank) { return !rank->batchGraphs.empty(); })));
}

bool NaiveN05FlashModel::ProjectDraftKVWeights(Data &input, int device, int heads, int width,
                                                Data &output, Data &pointers) {
    std::vector<Data> weightViews(draftLayers);
    std::vector<const Data *> weights;
    for (int layer = 0; layer < draftLayers; ++layer) {
        const auto name = "dspark.layers." + std::to_string(layer) + ".self_attn." + DraftKVProjectionName();
        const auto merged = weight.weight.find(name);
        if (merged == weight.weight.end()) return false;
        Data &w = draftTP ? *merged->second.multiDeviceDatas.at(device) : merged->second;
        if (w.dataType != BFLOAT16 || w.dims != std::vector<int>{heads * draftHeadDim + 2 * width, embed_dim})
            return false;
        w.ToDevice(CUDA, std::vector<int>{device});
        auto &view = weightViews[layer];
        view.Resize({2 * width, embed_dim});
        view.FakeFrom(w, (size_t)heads * draftHeadDim * embed_dim * sizeof(uint16_t));
        weights.push_back(&view);
    }
    return FastllmCudaNaiveDraftKVProject(input, weights, output, pointers);
}
#endif

void NaiveN05FlashModel::UnpackDraftFeatures(TargetCapture &capture, const std::vector<int> &lengths) {
#ifdef USE_CUDA
    if (capture.packedRows.empty()) return;
    ApplyDraftDevice();
    const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
    const size_t bytes = (size_t)embed_dim * sizeof(uint16_t);
    std::vector<void *> dst;
    std::vector<const void *> src;
    std::vector<size_t> sourcePitch, destPitch, widths, heights;
    for (size_t l = 0; l < draftTargetLayers.size(); ++l) {
        auto &out = capture.hidden[draftTargetLayers[l]];
        out.dataType = BFLOAT16; out.UpdateUnitSize(); out.Resize({1, rows, embed_dim});
        out.ToDevice(CUDA, {FastllmCudaGetDevice()}, false); out.Allocate(false);
        size_t offset = 0;
        for (size_t i = 0; i < lengths.size(); ++i) {
            dst.push_back((uint16_t *)out.cudaData + offset * embed_dim);
            src.push_back(capture.packedRows.at(i).data + l * embed_dim);
            sourcePitch.push_back(bytes * draftTargetLayers.size()); destPitch.push_back(bytes);
            widths.push_back(bytes); heights.push_back(lengths[i]); offset += lengths[i];
        }
    }
    AssertInFastLLM(FastllmCudaBatchCopy2DAsyncCurrentThread(dst.data(), src.data(), destPitch.data(),
        sourcePitch.data(), widths.data(), heights.data(), dst.size()), "Cannot restore draft feature layout");
    FastllmCudaSyncCurrentThreadStream();
    capture.packedRows.clear();
#endif
}

// Each P rank projects and commits the bounded tails of its own requests on one stream,
// including short continuations that retain rows from a previous prefixHidden window.
bool NaiveN05FlashModel::CommitPrefillDraftOwners(TargetCapture &capture,
        const std::vector<int> &lengths, const std::vector<bool> &collect,
        const std::vector<std::shared_ptr<DraftContext>> &owners) {
#ifdef USE_CUDA
    if (!draftKVOnly || !draftTP || !draftTP->dataParallel || !draftContextStorage ||
        !saveHistoryChat || !prefixPool || !prefixPool->draftSlotBytes || GetLowMemMode() ||
        !FastllmCudaPeerAccessInit(draftTP->devices)) return false;
    const auto &devices = draftTP->devices;
    const int keep = draftWindow + GetPageLen() - 1, kvRows = draftWindow - 1;
    const int width = int(draftTargetLayers.size()) * embed_dim;
    const size_t rowBytes = size_t(embed_dim) * sizeof(uint16_t);
    Data &fc = weight["dspark.fc.weight"], &norm = weight["dspark.hidden_norm.weight"];
    if (!fc.IsTensorParallelReplicated() || !norm.IsTensorParallelReplicated() || fc.dataType != BFLOAT16 ||
        keep < kvRows || kvRows <= 0 || draftTargetLayers.empty() ||
        draftHeadDim <= 0 || draftHeadDim > 256 || draftHeadDim % 2) return false;
    const int heads = DraftContextQueryHeads() / draftTP->attentionDivisor;
    const int kvHeads = std::max(1, draftKvHeads / draftTP->attentionDivisor);
    const int kvWidth = kvHeads * draftHeadDim;
    // Validate all local projection views before changing any owner's KV.
    std::vector<std::vector<const Data *>> packedWeights(devices.size()), keyNorms(devices.size());
    for (int layer = 0; layer < draftLayers; ++layer) {
        const auto prefix = "dspark.layers." + std::to_string(layer) + ".self_attn.";
        const auto w = weight.weight.find(prefix + DraftKVProjectionName());
        const auto n = weight.weight.find(prefix + "k_norm.weight");
        if (w == weight.weight.end() || n == weight.weight.end()) return false;
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            const auto qkv = w->second.multiDeviceDatas.find(devices[rank]);
            const auto norm = n->second.multiDeviceDatas.find(devices[rank]);
            if (qkv == w->second.multiDeviceDatas.end() || !qkv->second ||
                qkv->second->dataType != BFLOAT16 || !qkv->second->cudaData ||
                qkv->second->dims != std::vector<int>{heads * draftHeadDim + 2 * kvWidth, embed_dim} ||
                norm == n->second.multiDeviceDatas.end() || !norm->second ||
                norm->second->dataType != FLOAT32 || !norm->second->cudaData ||
                norm->second->dims != std::vector<int>{draftHeadDim}) return false;
            packedWeights[rank].push_back(qkv->second);
            keyNorms[rank].push_back(norm->second);
        }
    }
    std::vector<std::vector<int>> groups(devices.size());
    std::vector<int> ends, takeRows(owners.size(), 0), oldPrefixRows(owners.size(), 0), keepPrevRows(owners.size(), 0);
    int total = 0;
    for (size_t i = 0; i < owners.size(); ++i) {
        total += lengths[i]; ends.push_back(total);
        if (!collect[i]) continue;
        const auto &context = *owners[i];
        if (lengths[i] <= 0 || context.deviceRank < 0 || size_t(context.deviceRank) >= devices.size() ||
            !context.workspace || context.kv.size() != size_t(draftLayers)) return false;
        const int ownerDevice = devices[context.deviceRank];
        for (int l = 0; l < draftLayers; ++l)
            for (const Data *c : {&context.kv[l].first, &context.kv[l].second})
                if (!c->dims.empty() && (c->dataType != BFLOAT16 || c->dataDevice != DataDevice::CUDA ||
                    c->dataDeviceIds != std::vector<int>{ownerDevice} || !c->cudaData || c->multiDeviceData))
                    return false;
        const int take = std::min(lengths[i], keep);
        takeRows[i] = take;
        const bool needPrev = lengths[i] < keep && !context.prefixHidden.dims.empty();
        if (needPrev) {
            if (context.prefixHidden.dataType != BFLOAT16 || context.prefixHidden.multiDeviceData ||
                !context.prefixHidden.cudaData || context.prefixHidden.dataDevice != DataDevice::CUDA ||
                context.prefixHidden.dataDeviceIds != std::vector<int>{ownerDevice} ||
                context.prefixHidden.dims.size() != 3 || context.prefixHidden.dims[0] != 1 ||
                context.prefixHidden.dims[2] != embed_dim || context.prefixHidden.dims[1] <= 0 ||
                context.prefixHidden.dims[1] > keep) return false;
            oldPrefixRows[i] = context.prefixHidden.dims[1];
            keepPrevRows[i] = std::min(oldPrefixRows[i], keep - take);
        }
        auto &storage = context.workspace->prefixStorage;
        if (storage.cudaData && (storage.dataDeviceIds != std::vector<int>{ownerDevice} ||
            storage.dataType != BFLOAT16 || storage.expansionBytes < size_t(keep) * rowBytes)) return false;
        groups[context.deviceRank].push_back(int(i));
    }
    const bool directOwner = capture.ownerHidden.size() == devices.size() &&
        capture.ownerTailOffset.size() == owners.size();
    if (directOwner) {
        for (size_t i = 0; i < owners.size(); ++i) {
            if (!collect[i]) continue;
            const int rank = owners[i]->deviceRank;
            const int first = capture.ownerTailOffset[i];
            for (int layer : draftTargetLayers) {
                const auto &features = capture.ownerHidden[rank];
                auto it = features.find(layer);
                if (it == features.end()) return false;
                const Data &x = it->second;
                if (!x.cudaData || x.multiDeviceData || x.dataType != BFLOAT16 ||
                    x.dataDeviceIds != std::vector<int>{devices[rank]} || x.dims.size() != 3 ||
                    x.dims[0] != 1 || x.dims[2] != embed_dim || first < 0 ||
                    int64_t(first) + takeRows[i] > x.dims[1]) return false;
            }
        }
    } else for (int layer : draftTargetLayers) {
        auto found = capture.hidden.find(layer);
        if (found == capture.hidden.end()) return false;
        const Data &feature = found->second;
        if (!feature.cudaData || feature.dataType != BFLOAT16 || feature.multiDeviceData ||
            feature.dataDeviceIds != std::vector<int>{devices.front()} ||
            feature.dims != std::vector<int>{1,total,embed_dim} ||
            feature.strides != std::vector<uint64_t>{uint64_t(total) * embed_dim, uint64_t(embed_dim), 1}) return false;
    }
    for (size_t i = 0; i < owners.size(); ++i)
        if (collect[i] && !owners[i]->workspace->prefixStorage.cudaData)
            PrepareDraftPrefixStorage(*owners[i], keep);
    // Flatten tails in owner order. Both the direct and balanced projection use
    // this layout so a consumer always retrieves a contiguous range of rows.
    const int ranks = int(devices.size());
    std::vector<int> ownerBegin(ranks + 1), tailBegin(owners.size());
    int maxOwnerRows = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        int offset = ownerBegin[rank];
        for (int i : groups[rank]) {
            tailBegin[i] = offset;
            offset += takeRows[i];
        }
        ownerBegin[rank + 1] = offset;
        maxOwnerRows = std::max(maxOwnerRows, offset - ownerBegin[rank]);
    }
    const int tailRows = ownerBegin.back();
    if (!tailRows) return true;
    std::vector<int> split(ranks + 1);
    for (int rank = 1; rank <= ranks; ++rank)
        split[rank] = directOwner ? int(int64_t(tailRows) * rank / ranks) :
            int(int64_t(tailRows) * (2 * rank + 1) / (2 * ranks + 1));
    // The root already owns the layer features, so give it a larger local slice.
    const bool balanceFc = ranks > 1 && tailRows >= ranks * 64 &&
        (maxOwnerRows > split[2] - split[1] + 32 || ownerBegin[1] + 64 < split[1]);
    const auto &cuts = balanceFc ? split : ownerBegin;
    const size_t layers = draftTargetLayers.size();
    FastllmCudaEventRecordCurrentThread(draftContextStorage->done);
    auto projectTails = [&](int rank) {
        const int begin = cuts[rank], end = cuts[rank + 1];
        if (begin == end) return;
        auto &r = *draftContextStorage->tpRanks[rank];
        if (rank) FastllmCudaCurrentThreadStreamWaitEvent(draftContextStorage->done);
        r.combined.dataType = BFLOAT16; r.combined.UpdateUnitSize();
        r.combined.Resize({1, end - begin, width});
        r.combined.ToDevice(CUDA, {r.device}, false); r.combined.Allocate(false);
        std::vector<void *> dst;
        std::vector<const void *> src;
        std::vector<size_t> heights;
        for (size_t i = 0; i < owners.size(); ++i) {
            const int lo = std::max(begin, tailBegin[i]);
            const int hi = std::min(end, tailBegin[i] + takeRows[i]);
            if (lo >= hi) continue;
            const auto &features = directOwner ? capture.ownerHidden[owners[i]->deviceRank] : capture.hidden;
            const int inputRow = (directOwner ? capture.ownerTailOffset[i] : ends[i] - takeRows[i]) + lo - tailBegin[i];
            for (size_t l = 0; l < layers; ++l) {
                dst.push_back((uint8_t *)r.combined.cudaData + (size_t(lo - begin) * layers + l) * rowBytes);
                src.push_back((const uint8_t *)features.at(draftTargetLayers[l]).cudaData + size_t(inputRow) * rowBytes);
                heights.push_back(hi - lo);
            }
        }
        const std::vector<size_t> sourcePitch(dst.size(), rowBytes), destPitch(dst.size(), layers * rowBytes);
        AssertInFastLLM(FastllmCudaBatchCopy2DAsyncCurrentThread(dst.data(), src.data(), destPitch.data(),
            sourcePitch.data(), sourcePitch.data(), heights.data(), int(dst.size())), "Cannot gather draft prefill tails.");
        DraftLinear(r.combined, *fc.multiDeviceDatas.at(r.device), r.projected);
        KimiK3RMSNorm(r.projected, *norm.multiDeviceDatas.at(r.device), draftEps, r.committedHidden);
        if (balanceFc) FastllmCudaEventRecordCurrentThread(r.done);
    };
    if (balanceFc) {
        try { draftTP->Run(projectTails); }
        catch (...) {
            draftTP->Run([](int) { FastllmCudaSyncCurrentThreadStream(); });
            throw;
        }
    }
    draftTP->Run([&](int rank) {
        auto &r = *draftContextStorage->tpRanks[rank];
        if (groups[rank].empty()) {
            if (balanceFc) FastllmCudaSyncCurrentThreadStream();
            return;
        }
        try {
            const auto &reqs = groups[rank];
            const int startRow = ownerBegin[rank], totalTake = ownerBegin[rank + 1] - startRow;
            Data *ownerHidden = &r.committedHidden;
            if (balanceFc) {
                r.contextSelected.dataType = BFLOAT16; r.contextSelected.UpdateUnitSize();
                r.contextSelected.Resize({1, totalTake, embed_dim});
                r.contextSelected.ToDevice(CUDA, {r.device}, false); r.contextSelected.Allocate(false);
                const int oLo = startRow, oHi = startRow + totalTake;
                for (int p = 0; p < ranks; ++p) {
                    const int lo = std::max(oLo, split[p]);
                    const int hi = std::min(oHi, split[p + 1]);
                    if (lo >= hi) continue;
                    auto &prod = *draftContextStorage->tpRanks[p];
                    if (p != rank) FastllmCudaCurrentThreadStreamWaitEvent(prod.done);
                    void *dstPtr = (uint8_t *)r.contextSelected.cudaData + size_t(lo - oLo) * rowBytes;
                    const void *srcPtr = (const uint8_t *)prod.committedHidden.cudaData +
                        size_t(lo - split[p]) * rowBytes;
                    const size_t bytes = size_t(hi - lo) * rowBytes;
                    const bool ok = (p == rank)
                        ? FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(dstPtr, srcPtr, bytes)
                        : FastllmCudaMemcpyPeerAsyncCurrentThread(r.device, dstPtr, prod.device, srcPtr, bytes);
                    AssertInFastLLM(ok, "Cannot gather balanced draft hidden rows.");
                }
                ownerHidden = &r.contextSelected;
            } else {
                projectTails(rank);
            }

            // Batch K/V projection and RoPE/trim across all local requests and draft layers.
            std::vector<Data> views(draftLayers), parts(draftLayers);
            std::vector<const Data *> weights;
            for (int l = 0; l < draftLayers; ++l) {
                views[l].FakeFrom(*packedWeights[rank][l], size_t(heads) * draftHeadDim * embed_dim * sizeof(uint16_t));
                views[l].Resize({2 * kvWidth, embed_dim});
                weights.push_back(&views[l]);
            }
            const bool batchedKV = FastllmCudaNaiveDraftKVProject(*ownerHidden, weights, r.contextRaw, r.contextPointers);
            std::vector<FastllmNaiveDraftKVUpdate> updates;
            updates.reserve(reqs.size() * draftLayers);
            for (int l = 0; l < draftLayers; ++l) {
                const Data *layerRaw = nullptr;
                if (batchedKV) {
                    parts[l].FakeFrom(r.contextRaw, (size_t)l * totalTake * 2 * kvWidth * sizeof(uint16_t));
                    parts[l].Resize({1, totalTake, 2 * kvWidth});
                    layerRaw = &parts[l];
                } else {
                    DraftLinear(*ownerHidden, views[l], r.contextLayers[l].raw);
                    layerRaw = &r.contextLayers[l].raw;
                }
                for (size_t k = 0; k < reqs.size(); ++k) {
                    const int i = reqs[k];
                    auto &context = *owners[i];
                    const int take = takeRows[i];
                    const int kvTake = std::min(lengths[i], kvRows);
                    const int start = context.committed + lengths[i] - kvTake;
                    updates.push_back({layerRaw, keyNorms[rank][l], &context.kv[l].first, &context.kv[l].second,
                        start, (tailBegin[i] - startRow) + (take - kvTake), kvTake});
                }
            }
            AssertInFastLLM(FastllmCudaNaiveBatchDraftKV(updates, kvHeads, draftHeadDim,
                draftWindow, draftWindow + draftBlock, draftEps, draftTheta), "Draft owner batch KV update failed.");

            // Stage any overlapping prefixHidden shifts on r.device before writing the owner-local tail.
            int totalShift = 0;
            std::vector<int> shiftOffsets(reqs.size(), -1);
            for (size_t k = 0; k < reqs.size(); ++k) {
                const int i = reqs[k];
                const int keepPrev = keepPrevRows[i];
                if (keepPrev > 0 && (owners[i]->prefixHidden.cudaData != owners[i]->workspace->prefixStorage.cudaData ||
                    oldPrefixRows[i] > keepPrev)) {
                    shiftOffsets[k] = totalShift;
                    totalShift += keepPrev;
                }
            }
            if (totalShift > 0) {
                r.projected.dataType = BFLOAT16; r.projected.UpdateUnitSize();
                r.projected.Resize({1, totalShift, embed_dim});
                r.projected.ToDevice(CUDA, {r.device}, false); r.projected.Allocate(false);
                PrefixWindowCopies stageCopies;
                for (size_t k = 0; k < reqs.size(); ++k) {
                    if (shiftOffsets[k] < 0) continue;
                    const int i = reqs[k];
                    const int keepPrev = keepPrevRows[i];
                    stageCopies.destinations.push_back((uint8_t *)r.projected.cudaData + size_t(shiftOffsets[k]) * rowBytes);
                    stageCopies.sources.push_back((const uint8_t *)owners[i]->prefixHidden.cudaData +
                        size_t(oldPrefixRows[i] - keepPrev) * rowBytes);
                    stageCopies.bytes.push_back(size_t(keepPrev) * rowBytes);
                }
                stageCopies.Submit();
            }
            PrefixWindowCopies copies, shortSnapCopies;
            for (size_t k = 0; k < reqs.size(); ++k) {
                const int i = reqs[k];
                auto &context = *owners[i];
                const int take = takeRows[i], keepPrev = keepPrevRows[i];
                const int newRows = keepPrev + take;
                auto *storageBase = (uint8_t *)context.workspace->prefixStorage.cudaData;
                const auto *newBase = (const uint8_t *)ownerHidden->cudaData + size_t((tailBegin[i] - startRow)) * rowBytes;
                if (shiftOffsets[k] >= 0) {
                    copies.destinations.push_back(storageBase);
                    copies.sources.push_back((const uint8_t *)r.projected.cudaData + size_t(shiftOffsets[k]) * rowBytes);
                    copies.bytes.push_back(size_t(keepPrev) * rowBytes);
                }
                copies.destinations.push_back(storageBase + size_t(keepPrev) * rowBytes);
                copies.sources.push_back(newBase);
                copies.bytes.push_back(size_t(take) * rowBytes);
                const int end = context.committed + lengths[i];
                if (size_t(i) < capture.prefixes.size()) for (const auto &snapshot : capture.prefixes[i]) {
                    const int rows = std::min(snapshot->length, kvRows);
                    const int begin = snapshot->length - rows - (end - newRows);
                    if (begin < 0 || begin + rows > newRows) continue;
                    Data &shard = prefixPool->DraftShard(snapshot->slot);
                    void *snapDst = (uint8_t *)shard.cudaData + prefixPool->DraftOffset(snapshot->slot);
                    auto &pending = keepPrev ? shortSnapCopies : copies;
                    pending.destinations.push_back(snapDst);
                    pending.sources.push_back((keepPrev ? storageBase : newBase) + size_t(begin) * rowBytes);
                    pending.bytes.push_back(size_t(rows) * rowBytes);
                }
            }
            if (!copies.bytes.empty()) copies.Submit();
            if (!shortSnapCopies.bytes.empty()) shortSnapCopies.Submit();
        } catch (...) { FastllmCudaSyncCurrentThreadStream(); throw; }
        FastllmCudaSyncCurrentThreadStream();
    });
    // All owner writes completed, including remote checkpoint and request storage.
    for (size_t i = 0; i < owners.size(); ++i) {
        if (!collect[i]) continue;
        auto &context = *owners[i];
        const int newRows = keepPrevRows[i] + takeRows[i];
        context.committed += lengths[i];
        ClearDraftPrefixHidden(context.prefixHidden);
        context.prefixHidden.FakeFrom(context.workspace->prefixStorage, 0);
        context.prefixHidden.Resize({1, newRows, embed_dim});
        if (i < capture.prefixes.size()) for (const auto &snapshot : capture.prefixes[i]) {
            const int rows = std::min(snapshot->length, kvRows);
            const int begin = snapshot->length - rows - (context.committed - newRows);
            if (begin >= 0 && begin + rows <= newRows) snapshot->draftReady = true;
        }
    }
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::CommitDraftContexts(TargetCapture &capture, const std::vector<int> &lengths,
        const std::vector<int> &counts, const std::vector<DraftContext *> &contexts, int nextAnchor, int ownerRank,
        const std::function<void()> &overlapTarget) {
    if (ownerRank < 0 && TryCommitDraftContexts(capture,lengths,counts,contexts,nextAnchor)) return true;
#ifdef USE_CUDA
    if (GetLowMemMode() || (draftTP && !draftContextStorage) ||
        (contexts.size() < 2 && ownerRank < 0) || contexts.empty() || contexts.size() != counts.size() ||
        lengths.size() != counts.size() || draftHeadDim <= 0 || draftHeadDim > 256 || draftHeadDim % 2) return false;
    if (ownerRank < 0) ApplyDraftDevice();
    else if (!draftTP || !draftTP->dataParallel || ownerRank >= (int)draftTP->devices.size() ||
             capture.packedRows.size() != contexts.size()) return false;
    const std::vector<int> devices{FastllmCudaGetDevice()};
    const int ranks = draftTP ? draftTP->devices.size() : 1;
    const bool dataParallel = draftTP && draftTP->dataParallel;
    const int divisor = draftTP ? draftTP->attentionDivisor : 1;
    const int heads = DraftContextQueryHeads() / divisor, kvHeads = std::max(1, draftKvHeads / divisor);
    const int width = kvHeads * draftHeadDim;
    auto weightAt = [&](const std::string &name, int rank) -> Data & {
        return draftTP ? *weight[name].multiDeviceDatas.at(draftTP->devices[rank]) : weight[name];
    };
    auto cacheAt = [&](DraftContext &context, int rank, int layer) -> std::pair<Data, Data> & {
        return rank && !dataParallel ? context.workspace->tpRanks[rank]->tpKV[layer] : context.kv[layer];
    };
    int total = 0, captured = 0;
    for (size_t i = 0; i < contexts.size(); ++i) {
        auto *context = contexts[i];
        if (!context || counts[i] < 1 || counts[i] > lengths[i] || counts[i] >= draftWindow ||
            (dataParallel && (context->deviceRank < 0 || context->deviceRank >= ranks)) ||
            context->kv.size() != (size_t)draftLayers ||
            (draftTP && (!context->workspace || context->workspace->tpRanks.size() != (size_t)ranks))) return false;
        if (ownerRank >= 0 && (context->deviceRank != ownerRank || !capture.packedRows[i].data ||
            capture.packedRows[i].device != draftTP->devices[ownerRank])) return false;
        total += counts[i]; captured += lengths[i];
        for (int rank = 0; rank < ranks; ++rank) if (!dataParallel || rank == context->deviceRank)
        for (int layer = 0; layer < draftLayers; ++layer)
        for (Data *cache : {&cacheAt(*context, rank, layer).first, &cacheAt(*context, rank, layer).second})
            if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
                cache->dataDeviceIds.size() != 1 ||
                cache->dataDeviceIds.front() != (draftTP ? draftTP->devices[rank] : devices.front()) ||
                cache->dims.size() != 3 || cache->dims[0] != 1 || cache->dims[2] != width || !cache->cudaData) return false;
    }
    for (int rank = ownerRank < 0 ? 0 : ownerRank; rank < (ownerRank < 0 ? ranks : ownerRank + 1); ++rank)
    for (int i = 0; i < draftLayers; ++i) {
        const auto name = "dspark.layers." + std::to_string(i) + ".self_attn.";
        auto merged = weight.weight.find(name + DraftKVProjectionName());
        if (merged != weight.weight.end()) {
            const Data &w = weightAt(name + DraftKVProjectionName(), rank);
            if (w.dataType != BFLOAT16 || w.multiDeviceData || w.dims !=
                std::vector<int>{(heads + 2 * kvHeads) * draftHeadDim, embed_dim}) return false;
        } else for (auto part : {"k_proj.weight", "v_proj.weight"}) {
            const Data &w = weightAt(name + part, rank);
            if (w.dataType != BFLOAT16 || w.multiDeviceData || w.dims != std::vector<int>{width, embed_dim}) return false;
        }
        const Data &norm = weightAt(name + "k_norm.weight", rank);
        if (norm.dataType != FLOAT32 || norm.multiDeviceData || norm.dims != std::vector<int>{draftHeadDim}) return false;
    }
    Data localCombined, localProjected, localHidden;
    auto *scratch = draftContextStorage.get();
    Data &combined = scratch ? scratch->combined : localCombined;
    Data &projected = scratch ? scratch->projected : localProjected;
    Data &hidden = scratch ? scratch->committedHidden : localHidden;
    Data &contextFC = weight["dspark.fc.weight"], &contextNorm = weight["dspark.hidden_norm.weight"];
    const bool localProjection = dataParallel && contextFC.IsTensorParallelReplicated() &&
        contextNorm.IsTensorParallelReplicated() && contextFC.dataType == BFLOAT16;
    if (ownerRank >= 0 && !localProjection) return false;
    if (!localProjection) UnpackDraftFeatures(capture, lengths);
    if (capture.packedRows.empty()) {
        std::vector<const Data *> inputs;
        for (int layer : draftTargetLayers) inputs.push_back(&capture.hidden.at(layer));
        std::vector<int> selected;
        if (total != captured) {
            selected.reserve(total);
            int sourceRow = 0;
            for (size_t i = 0; i < contexts.size(); ++i) {
                for (int j = 0; j < counts[i]; ++j) selected.push_back(sourceRow + j);
                sourceRow += lengths[i];
            }
        }
        if (!FastllmCudaNaiveDraftConcatRows(inputs, captured, selected, combined)) return false;
    }
    if (!localProjection) ProjectDraftContext(combined, projected, hidden);
    std::vector<std::vector<int>> rankRequests(ranks);
    std::vector<int> rowOffsets(contexts.size());
    int offset = 0;
    for (size_t i = 0; i < contexts.size(); ++i) {
        rowOffsets[i] = offset; offset += counts[i];
        if (dataParallel) rankRequests[contexts[i]->deviceRank].push_back(i);
        else for (auto &requests : rankRequests) requests.push_back(i);
    }
    const bool slideViews = CanSlideDraftKV();
    auto project = [&](int rank, Data &input) {
        const auto &requests = rankRequests[rank];
        const int total = input.dims[1];
        if (slideViews)
            for (int i : requests) contexts[i]->SlideKV(counts[i], draftWindow, draftWindow + draftBlock, width);
        const std::vector<int> localDevices{draftTP ? draftTP->devices[rank] : devices.front()};
        std::vector<Data> raw(draftLayers);
        std::vector<FastllmNaiveDraftKVUpdate> updates;
        updates.reserve(requests.size() * draftLayers);
        // Every layer projects the same committed hidden rows. Reuse the existing
        // batched GEMM and keep the per-layer path for split or unsupported weights.
        Data localKV, localPointers;
        auto *rankScratch = draftTP ? draftContextStorage->tpRanks[rank].get() : nullptr;
        Data &projectedKV = rankScratch ? rankScratch->contextRaw : localKV;
        Data &pointers = rankScratch ? rankScratch->contextPointers : localPointers;
        const bool batched = ProjectDraftKVWeights(input, localDevices.front(), heads, width, projectedKV, pointers);
        for (int layer = 0; layer < draftLayers; ++layer) {
            const auto name = "dspark.layers." + std::to_string(layer) + ".self_attn.";
            auto merged = weight.weight.find(name + DraftKVProjectionName());
            if (batched) {
                raw[layer].Resize({1, total, 2 * width});
                raw[layer].FakeFrom(projectedKV, (size_t)layer * total * 2 * width * sizeof(uint16_t));
            } else if (merged != weight.weight.end()) {
                Data &w = weightAt(name + DraftKVProjectionName(), rank);
                w.ToDevice(DataDevice::CUDA, localDevices);
                Data view; view.Resize({2 * width, embed_dim});
                view.FakeFrom(w, (size_t)heads * draftHeadDim * embed_dim * sizeof(uint16_t));
                DraftLinear(input, view, raw[layer]);
            } else {
                Data key, value;
                DraftLinear(input, weightAt(name + "k_proj.weight", rank), key);
                DraftLinear(input, weightAt(name + "v_proj.weight", rank), value);
                Cat(key, value, -1, raw[layer]);
            }
            Data &norm = weightAt(name + "k_norm.weight", rank); norm.ToDevice(DataDevice::CUDA, localDevices);
            int offset = 0;
            for (int i : requests) {
                auto &pair = cacheAt(*contexts[i], rank, layer);
                updates.push_back({&raw[layer], &norm, &pair.first, &pair.second,
                    contexts[i]->committed, offset, counts[i]});
                offset += counts[i];
            }
        }
        AssertInFastLLM(FastllmCudaNaiveBatchDraftKV(updates, kvHeads, draftHeadDim, draftWindow,
            draftWindow + draftBlock, draftEps, draftTheta), "Invalid draft context batch.");
    };
    if (draftTP) {
        auto &ws = *draftContextStorage;
        const bool waitForRoot = capture.packedRows.empty() && std::any_of(rankRequests.begin() + 1,
            rankRequests.end(), [](const auto &requests) { return !requests.empty(); });
        // Peers read the root's packed features only on this fallback path.
        // Publish them from a stable stream even when the caller changes threads.
        if (waitForRoot) ws.RecordPeerEvent(ws.done);
        auto commitRank = [&](int rank) {
            auto &r = *ws.tpRanks[rank];
            const auto &requests = rankRequests[rank];
            if (requests.empty()) { FastllmCudaEventRecordCurrentThread(r.done); return; }
            if (rank && waitForRoot) FastllmCudaCurrentThreadStreamWaitEvent(ws.done);
            Data &source = localProjection ? combined : hidden;
            const int width = capture.packedRows.empty() ? source.dims.back() : embed_dim * draftTargetLayers.size();
            Data *input = &source;
            Data view;
            const uint16_t *first = nullptr;
            int contiguousRows = 0;
            if (localProjection && !capture.packedRows.empty()) {
                first = capture.packedRows[requests.front()].data;
                for (int i : requests) {
                    const auto &feature = capture.packedRows[i];
                    if (!first || feature.device != r.device ||
                        uintptr_t(feature.data) != uintptr_t(first) + size_t(contiguousRows) * width * sizeof(uint16_t)) {
                        first = nullptr;
                        break;
                    }
                    contiguousRows += counts[i];
                }
            }
            if (first) {
                view.dataType = BFLOAT16; view.UpdateUnitSize(); view.Resize({1, contiguousRows, width});
                view.cudaDataBorrowed = true; view.cudaData = const_cast<uint16_t *>(first);
                view.dataDevice = CUDA; view.dataDeviceIds = {r.device};
                input = &view;
            } else if (dataParallel || rank) {
                auto &local = localProjection ? r.combined : r.contextSelected;
                int rows = 0; for (int i : requests) rows += counts[i];
                local.dataType = BFLOAT16; local.UpdateUnitSize(); local.Resize({1, rows, width});
                local.ToDevice(DataDevice::CUDA, {r.device}, false); local.Allocate(false);
                if (dataParallel) {
                    size_t offset = 0;
                    std::vector<void *> destinations;
                    std::vector<const void *> sources;
                    std::vector<size_t> sizes;
                    for (int i : requests) {
                        destinations.push_back((uint16_t *)local.cudaData + offset * width);
                        sources.push_back(capture.packedRows.empty()
                            ? (const uint16_t *)source.cudaData + size_t(rowOffsets[i]) * width
                            : capture.packedRows.at(i).data);
                        sizes.push_back(size_t(counts[i]) * width * sizeof(uint16_t));
                        offset += counts[i];
                    }
                    AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(destinations.data(),
                        sources.data(), sizes.data(), sizes.size()), "Draft DP context transfer failed.");
                } else AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(r.device, local.cudaData,
                    devices.front(), source.cudaData, source.GetBytes()), "Draft TP batch context transfer failed.");
                input = &local;
            }
            if (localProjection) {
                DraftLinear(*input, *contextFC.multiDeviceDatas.at(r.device), r.projected);
                KimiK3RMSNorm(r.projected, *contextNorm.multiDeviceDatas.at(r.device), draftEps, r.committedHidden);
                input = &r.committedHidden;
            }
            project(rank, *input);
            if (ownerRank < 0) FastllmCudaEventRecordCurrentThread(r.done);
        };
        if (ownerRank >= 0) commitRank(ownerRank);
        else {
            draftTP->Run(commitRank);
            struct DraftCommitSyncGuard {
                DraftWorkspace &ws;
                int ranks, rootDevice;
                ~DraftCommitSyncGuard() {
                    for (int rank = 1; rank < ranks; ++rank)
                        FastllmCudaEventSynchronize(ws.tpRanks[rank]->done);
                    FastllmCudaSetDevice(rootDevice);
                    FastllmCudaSyncCurrentThreadStream();
                }
            } syncGuard{ws, ranks, devices.front()};
            if (overlapTarget) overlapTarget();
        }
    } else project(0, hidden);
    for (size_t i = 0; i < contexts.size(); ++i) {
        contexts[i]->committed += counts[i];
        ClearDraftPrefixHidden(contexts[i]->prefixHidden);
    }
    if (draftTP ? ownerRank >= 0 : tpDevices.size() > 1) FastllmCudaSyncCurrentThreadStream();
    return true;
#else
    return false;
#endif
}

Data NaiveN05FlashModel::RunDraft(int anchor, DraftContext &context) {
    GraphCaptureScope capturePolicy(preparingGraphs);
    Data normalized;
#ifdef USE_CUDA
    if (draftTP && RunDraftBatch({anchor}, {&context}, normalized)) return normalized;
    AssertInFastLLM(!draftTP || !draftTP->moe, "DSpark EP requires owner-local draft KV.");
#endif
    if (RunDraftGraph(anchor, context, normalized)) return normalized;
#ifdef USE_CUDA
    ApplyDraftDevice();
    Data id(FLOAT32, {1, 1}, {(float)anchor}), hidden;
    Embedding(id, DraftWeight("model.embed_tokens.weight"), hidden);
    ToDataType(hidden, BFLOAT16);
    Data &mask = weight["dspark.mask_embedding"];
    AssertInFastLLM(mask.Count(0) == embed_dim, "Invalid DSpark mask embedding.");
    mask.Reshape({1, 1, embed_dim});
    for (int i = 1; i < draftBlock; ++i) {
        Data joined;
        Cat(hidden, mask, 1, joined);
        Copy(joined, hidden);
    }
    std::vector<float> positions(draftBlock);
    for (int i = 0; i < draftBlock; ++i) positions[i] = context.committed + i;
    Data pos(FLOAT32, {1, draftBlock}, positions);
    for (int i = 0; i < draftLayers; ++i) {
        const std::string layer = "dspark.layers." + std::to_string(i) + ".";
        Data normed, q, k, v, qkv, attention, output;
        KimiK3RMSNorm(hidden, weight[layer + "input_layernorm.weight"], draftEps, normed);
        auto &cache = context.kv[i];
        const int past = cache.first.dims[1];
        const bool mergedQKV = weight.weight.count(layer + "self_attn.mergeqkv.weight");
        if (mergedQKV) DraftLinear(normed, weight[layer + "self_attn.mergeqkv.weight"], qkv);
        pos.ToDevice(DataDevice::CUDA, std::vector<int>{FastllmCudaGetDevice()});
        if (mergedQKV && FastllmCudaNaiveDraftQKV(qkv,
                weight[layer + "self_attn.q_norm.weight"], weight[layer + "self_attn.k_norm.weight"],
                pos, Data(), cache.first, cache.second, q,
                draftHeads, draftKvHeads, draftHeadDim, draftWindow, draftEps, draftTheta)) {
            cache.first.Resize({1, past + draftBlock, draftKvHeads * draftHeadDim});
            cache.second.Resize({1, past + draftBlock, draftKvHeads * draftHeadDim});
        } else {
            if (mergedQKV) {
                const int qw = draftHeads * draftHeadDim, kw = draftKvHeads * draftHeadDim;
                Split(qkv, -1, 0, qw, q);
                Split(qkv, -1, qw, qw + kw, k);
                Split(qkv, -1, qw + kw, qw + 2 * kw, v);
            } else {
                DraftLinear(normed, weight[layer + "self_attn.q_proj.weight"], q);
                DraftLinear(normed, weight[layer + "self_attn.k_proj.weight"], k);
                DraftLinear(normed, weight[layer + "self_attn.v_proj.weight"], v);
            }
            q.Reshape({1, draftBlock * draftHeads, draftHeadDim});
            k.Reshape({1, draftBlock * draftKvHeads, draftHeadDim});
            KimiK3RMSNorm(q, weight[layer + "self_attn.q_norm.weight"], draftEps, q);
            KimiK3RMSNorm(k, weight[layer + "self_attn.k_norm.weight"], draftEps, k);
            q.Reshape({1, draftBlock, draftHeads * draftHeadDim});
            k.Reshape({1, draftBlock, draftKvHeads * draftHeadDim});
            pos.ToDevice(q.dataDevice, q.dataDeviceIds);
            FastllmCudaNaiveRope(q, pos, draftHeads, draftHeadDim, draftHeadDim, draftTheta);
            FastllmCudaNaiveRope(k, pos, draftKvHeads, draftHeadDim, draftHeadDim, draftTheta);
            AppendCache(cache.first, k, BFLOAT16);
            AppendCache(cache.second, v, BFLOAT16);
        }
        FastllmCudaNaiveAttention(q, cache.first, cache.second, Data(), Data(),
            draftHeads, draftKvHeads, draftHeadDim, draftHeadDim, past, draftWindow, attention, false);
        cache.first.Resize({1, past, draftKvHeads * draftHeadDim});
        cache.second.Resize({1, past, draftKvHeads * draftHeadDim});
        DraftLinear(attention, weight[layer + "self_attn.o_proj.weight"], output);
        AddTo(hidden, output);
        KimiK3RMSNorm(hidden, weight[layer + "post_attention_layernorm.weight"], draftEps, normed);
        if (draftExperts) {
            DraftMoeScratch scratch;
            RunDraftMoe(i, 0, normed, output, scratch, 0, true);
        } else {
            Data gate;
            if (weight.weight.count(layer + "mlp.gateup_proj.weight")) {
                Data gateUp;
                DraftLinear(normed, weight[layer + "mlp.gateup_proj.weight"], gateUp);
                FastllmCudaNaiveDraftSwiGLU(gateUp, gate);
            } else {
                Data up;
                DraftLinear(normed, weight[layer + "mlp.gate_proj.weight"], gate);
                DraftLinear(normed, weight[layer + "mlp.up_proj.weight"], up);
                Silu(gate, gate);
                MulTo(gate, up);
            }
            DraftLinear(gate, weight[layer + "mlp.down_proj.weight"], output);
        }
        AddTo(hidden, output);
    }
    KimiK3RMSNorm(hidden, weight["dspark.norm.weight"], draftEps, normalized);
#endif
    return normalized;
}

bool NaiveN05FlashModel::CanShardDraftHead() const {
#ifdef USE_CUDA
    return draftTP && draftTP->dataParallel && draftTP->devices == tpDevices;
#else
    return false;
#endif
}

void NaiveN05FlashModel::PrepareDraftRound(DraftRound &round, const Data *preparedLogits, const Data *preparedHidden) {
    auto &context = round.context;
    const auto &config = round.config;
    const int anchor = round.anchor, limit = round.limit, oldLength = round.oldLength;
    if (!preparedLogits && !preparedHidden && round.standalone && TryDraftProposal(round)) return;
    Data borrowedHidden;
    const bool borrowed = !preparedLogits && !preparedHidden && round.standalone &&
        BorrowDraftLookahead({anchor}, {&context}, borrowedHidden);
    Data ownedHidden = preparedLogits || preparedHidden || borrowed ? Data() : RunDraft(anchor, context);
    Data &draftHidden = borrowed ? borrowedHidden : ownedHidden;
    if (preparedHidden) {
        draftHidden.FakeFrom(*preparedHidden, 0); draftHidden.Resize(preparedHidden->dims);
    }
    // Only a standalone round can borrow the shared arena until verification consumes q.
    const bool useSharedProposal = round.standalone && !preparedLogits;
    if (useSharedProposal && TryDraftProposal({&round}, draftHidden)) return;
    Data baseLogits = [&]() {
        if (preparedLogits) {
            Data view(preparedLogits->dataType, preparedLogits->dims);
            view.FakeFrom(*preparedLogits, 0);
            return view;
        }
        Data selected;
        // DSpark predicts after the anchor at slot 0, unlike DFlash's masked-slot-only head.
        Split(draftHidden, 1, 0, limit, selected);
        return RunDraftHead(selected);
    }();
    const int vocab = round.vocab = baseLogits.dims.back();
#ifdef USE_CUDA
    if (useSharedProposal && draftProposalStorage && !draftProposalStorage->proposals.empty() &&
        PrepareLowLatencyProposalGraph({&round}, baseLogits, &draftHidden)) return;
    const bool localSampling = draftTP && draftTP->dataParallel && !draftSamplingRanks.empty() &&
        draftSamplingRanks.front() && draftSamplingRanks.front()->samplingW1.cudaData;
    if (round.standalone && (config.tool_call_grammar || localSampling) && draftConfidenceThreshold == 0 && baseLogits.dataDevice == DataDevice::CUDA &&
            baseLogits.dataType == BFLOAT16 && baseLogits.dims.size() == 3) {
        std::vector<std::unique_ptr<DraftRound>> batch;
        batch.emplace_back(new DraftRound(*this, context, config, anchor, limit));
        batch.front()->lastTokens = round.lastTokens;
        if (PrepareDraftBatchGraph({batch.front().get()}, baseLogits, localSampling ? 0 : -1)) {
            auto &r = *batch.front();
            round.greedy = r.greedy; round.selection = r.selection; round.proposed = std::move(r.proposed);
            round.proposalOwner = r.proposalOwner;
            round.proposalOffset = r.proposalOffset;
            return;
        }
    }
#endif
    bool canMaskStops = config.output_token_least <= 0;
#ifdef USE_CUDA
    canMaskStops |= baseLogits.dataDevice == CUDA;
#endif
    const bool greedy = round.greedy = DraftIsGreedy(config) && canMaskStops;
    LastTokensUnit samplingTokens = round.CopyHistory();
    auto &selection = round.selection;
    selection = SelectLogits(config, true);
#ifdef USE_CUDA
    // Grammar masks are applied per verification row. Greedy verification also
    // keeps full logits on the device, then transfers only the masked argmax.
    if (baseLogits.dataDevice == DataDevice::CUDA &&
        ((greedy && (config.tool_call_grammar || config.output_token_least > 0)) ||
         (!greedy && SupportsCudaRejectionSampling(config)))) {
        if (!greedy) {
            context.proposalProbs.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds, false);
            context.proposalProbs.Resize({limit, vocab});
            context.proposalProbs.Allocate(false);
        }
        selection.count = 0; // Even a vocabulary fitting compact top-k needs full device logits.
        selection.cudaLogits = true;
    }
#endif
    Data proposalPartial, proposalTop;
    std::vector<float> proposalCandidates(selection.count * 2);
    auto &proposed = round.proposed;
    auto &q = round.q;
    int previous = anchor;
    GenerationConfig proposalConfig = config;
    // Rejection sampling only requires q to match the proposal's actual law.
    // Keep temperature and grammar masks, but omit q's expensive nucleus sort;
    // target p still applies the user's complete sampling configuration.
    if (!greedy && selection.cudaLogits) {
        proposalConfig.top_k = 0;
        proposalConfig.top_p = 1.f;
    }
    bool gpuProposal = !config.tool_call_grammar && greedy && draftConfidenceThreshold == 0 &&
        RunDraftProposalGraph(anchor, baseLogits, context, proposed);
    for (int step = 0; !gpuProposal && step < limit; ++step) {
        if (config.tool_call_grammar) {
            PrepareToolCallConstraint(proposalConfig);
        }
        bool sampled = false;
#ifdef USE_CUDA
        if (!greedy && selection.cudaLogits && draftConfidenceThreshold == 0)
            sampled = RunDraftSamplingStep(previous, step, baseLogits, context, proposalConfig, previous);
#endif
        if (!sampled) {
            Data previousId(FLOAT32, {1, 1}, {(float)previous}), latent, bias, logits;
            Embedding(previousId, weight["dspark.markov_head.markov_w1.weight"], latent);
            ToDataType(latent, BFLOAT16);
            if (step > 0 && draftConfidenceThreshold > 0) {
                Data h, features, confidence;
                Split(draftHidden, 1, step, step + 1, h);
                Cat(h, latent, -1, features);
                ToDataType(features, FLOAT32);
                Linear(features, weight["dspark.confidence_head.proj.weight"],
                       weight["dspark.confidence_head.proj.bias"], confidence);
                confidence.ToDevice(DataDevice::CPU);
                float probability = 1.0f / (1.0f + std::exp(-((float *)confidence.cpuData)[0]));
                if (probability < draftConfidenceThreshold) break;
            }
            DraftLinear(latent, weight["dspark.markov_head.markov_w2.weight"], bias);
            Split(baseLogits, 1, step, step + 1, logits);
            AddTo(logits, bias);
            ToDataType(logits, FLOAT32);
            if (config.tool_call_grammar) {
                ApplyToolTokenMask(logits, 0, proposalConfig);
            }
            if (greedy) {
                Data top;
                TopK(logits, top, 1);
                top.ToDevice(DataDevice::CPU);
                previous = (int)((float *)top.cpuData)[0];
            }
#ifdef USE_CUDA
            else if (selection.cudaLogits) {
                FastllmCudaSetDevice(logits.dataDeviceIds.at(0));
                AssertInFastLLM(FastllmCudaMtpSampleDraft((float *)logits.cudaData,
                    (float *)context.proposalProbs.cudaData + (size_t)step * vocab,
                    &proposalConfig.temperature, &proposalConfig.top_k, &proposalConfig.top_p, &previous, 1, vocab),
                    "Naive CUDA proposal sampling failed.");
            }
#endif
            else {
#ifdef USE_CUDA
                if (logits.dataDevice == DataDevice::CUDA &&
                    FastllmNaiveCanSelectLogits(vocab, 0, selection.count, false)) {
                    int count = std::min(selection.count, vocab);
                    FastllmCudaNaiveLogitsSelect(logits, 0, count, false, 1.0f, proposalPartial, proposalTop);
                    FastllmCudaCopyFromDeviceToHost(proposalCandidates.data(), proposalTop.cudaData, proposalTop.GetBytes());
                    q.push_back(SpeculativeTopKDistribution(proposalCandidates.data(), count, vocab, config));
                } else
#endif
                    q.push_back(round.Distribution(logits, 0, oldLength + step + 1, samplingTokens, proposalConfig));
                previous = SampleSpeculativeDistribution(q.back(), context.Uniform());
            }
        }
        proposed.push_back(previous);
        samplingTokens.Push(previous);
        if (config.tool_call_grammar) AdvanceToolCallGrammar(proposalConfig, previous);
    }
}

void NaiveN05FlashModel::PrepareDraftSamplingMemory(int count, int steps, int vocab, int latentWidth, int rank) {
#ifdef USE_CUDA
    if (rank < 0) ApplyDraftDevice();
    else FastllmCudaSetDevice(draftTP->devices.at(rank));
    auto &storage = rank < 0 ? draftProposalStorage : draftSamplingRanks.at(rank);
    const int device = FastllmCudaGetDevice(), words = (vocab + 31) / 32;
    if (!storage) {
        storage = std::make_shared<DraftWorkspace>();
        storage->device = device;
    }
    auto &shared = storage->sampling;
    const int rows = std::max(count, maxBatch > 0 ? maxBatch : 512);
    steps = std::max({1, steps, draftTokens});
    if (shared.rows >= rows && shared.steps >= steps && !shared.probabilities.dims.empty()) return;
    // Graph and eager/masked proposals execute serially and share this bounded
    // arena. Ragged verification groups have their own packing buffers.
    for (auto *variants : {&storage->proposals, &storage->bucketProposals}) {
        for (auto &entry : *variants) entry->sampling.Clear();
        variants->clear();
    }
    shared.Clear();
    shared.rows = rows; shared.steps = steps;
    auto allocate = [&](Data &data, DataType type, const std::vector<int> &dims) {
        data.dataType = type; data.UpdateUnitSize(); data.Resize(dims);
        data.ToDevice(DataDevice::CUDA, {device}, false); data.Allocate(false);
    };
    std::vector<float> temperatures(rows, 1.f), topPs(rows, 1.f);
    std::vector<int> topKs(rows, 0);
    shared.sampler = FastllmCudaMtpCreateDraftSamplerBatch(rows, vocab,
        temperatures.data(), topKs.data(), topPs.data());
    allocate(shared.ids, FLOAT32, {steps + 1, rows});
    allocate(shared.probabilities, FLOAT32, {rows, steps, vocab});
    allocate(shared.stepProbabilities, FLOAT32, {rows, vocab});
    allocate(shared.logits, FLOAT32, {rows, vocab});
    allocate(shared.base, BFLOAT16, {1, rows * steps, vocab});
    allocate(shared.hidden, BFLOAT16, {1, rows * draftBlock, embed_dim});
    allocate(shared.confidence, FLOAT32, {steps, rows});
    allocate(shared.bias, BFLOAT16, {1, rows, vocab});
    allocate(shared.latent, BFLOAT16, {1, rows, latentWidth});
    allocate(shared.mask, INT32, {rows, words});
    allocate(shared.plainMask, INT32, {rows, words});
    shared.constraints = FastllmCudaCreateTokenConstraintBatch(rows, steps);
    if (rank >= 0 && DeviceContinuationEnabled() && !pdPrefillOnly) {
        FastllmCudaReserveTokenConstraintPrograms(shared.constraints.get());
        if (draftTP->dataParallel && GetFastllmEnv().cudaGraph) {
            // The owner can fill its spare SWA slots as well as its even share.
            // Reserve before sizing KV, so growing a live verify batch never
            // replaces both full-vocabulary arrays on the sampler stream.
            const int ownerLimit = WindowRequestsPerGroup(rows, draftTP->devices.size());
            if (ownerLimit >= 1)
                FastllmCudaMtpReserveRelay(storage->acceptTicket, ownerLimit, steps, vocab);
        }
    }
    allocate(shared.target, FLOAT32, {rows * (steps + 1), vocab});
    allocate(shared.verifyProposal, FLOAT32, {rows * steps, vocab});
    if (rank >= 0) {
        allocate(storage->samplingInput, BFLOAT16, {1, rows * steps, vocab});
        allocate(storage->samplingTarget, FLOAT32, {rows * (steps + 1), vocab});
    }
    std::vector<uint32_t> mask((size_t)rows * words, ~uint32_t(0));
    FastllmCudaCopyFromHostToDevice(shared.plainMask.cudaData, mask.data(), mask.size() * sizeof(uint32_t));
#endif
}

#ifdef USE_CUDA
void NaiveN05FlashModel::DraftWorkspace::SamplingProposal::PrepareConstraintRows(
        const std::vector<DraftRound *> &rounds, int vocab) {
    // Replay replaces the entire bucket, including unrestricted and padding rows.
    std::vector<std::shared_ptr<const TokenConstraintProgram>> programs(rows);
    std::vector<int> states(rows);
    for (size_t i = 0; i < rounds.size(); ++i) {
        const auto &round = *rounds[i];
        if (!round.config.tool_call_grammar) continue;
        try {
            std::tie(programs[i], states[i]) = round.config.tool_call_grammar->Compile(
                round.config.tool_call_grammar_state);
        } catch (const std::logic_error &) {
            auto config = round.config;
            round.model.PrepareToolCallConstraint(config);
            std::tie(programs[i], states[i]) = config.tool_call_grammar->Compile(
                config.tool_call_grammar_state);
        }
    }
    FastllmCudaPrepareTokenConstraintBatch(constraints.get(), programs, states, vocab);
}
#endif

bool NaiveN05FlashModel::PrepareDraftBatchGraph(
        const std::vector<DraftRound *> &rounds, const Data &baseLogits, int rank, int reserveRows, bool warmGrammar) {
#ifdef USE_CUDA
    const int live = rounds.size(), vocab = baseLogits.dims.back();
    const bool bucketed = draftTP && draftTP->dataParallel && !draftConfidenceThreshold;
    const int count = bucketed ? NaiveSpeculativeGraphBucket(std::max(reserveRows, live),
        WindowRequestsPerGroup(maxBatch > 0 ? maxBatch : 512, draftTP->devices.size())) : live;
    const int steps = bucketed ? std::min(draftTokens, draftBlock) : rounds.front()->limit;
    int baseRows = 0;
    for (const auto *r : rounds) baseRows += r->limit;
    if (!GetFastllmEnv().cudaGraph || steps < 1 || vocab <= 0 || steps > INT_MAX / vocab ||
        baseLogits.dims[1] != baseRows || vocab >= (1 << 24)) return false;
    std::vector<float> temperatures;
    bool constrained = warmGrammar;
    for (auto &owner : rounds) {
        const auto &r = *owner;
        if ((bucketed ? (r.limit <= 0 || r.limit > steps) : r.limit != steps) || DraftIsGreedy(r.config) || r.config.output_token_least > 0 ||
            (r.config.tool_call_token_mask && !r.config.tool_call_grammar) ||
            !SupportsCudaRejectionSampling(r.config)) return false;
        temperatures.push_back(r.config.temperature);
        constrained |= bool(r.config.tool_call_grammar);
    }
    PrepareDraftSamplingMemory(count, steps, vocab, weight["dspark.markov_head.markov_w1.weight"].dims.back(), rank);
    auto &storage = rank < 0 ? draftProposalStorage : draftSamplingRanks.at(rank);
#ifndef USE_ROCM
    FastllmCudaLinearGraphScope linearScope(storage->samplingLinear);
#endif
    const int device = FastllmCudaGetDevice(), words = (vocab + 31) / 32;
    Data &w1 = rank < 0 ? weight["dspark.markov_head.markov_w1.weight"] : storage->samplingW1;
    Data &w2 = rank < 0 ? weight["dspark.markov_head.markov_w2.weight"] : storage->samplingW2;
    w1.ToDevice(DataDevice::CUDA, std::vector<int>{device}); w2.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    auto &shared = storage->sampling;
    // Acceptance reuses this FP32 packing buffer after the proposal has
    // finished. A BF16 view gives the captured head a stable replay address.
    Data staged;
    const Data *base = &baseLogits;
    if (bucketed) {
        staged.FakeFrom(shared.verifyProposal, 0); staged.dataType = BFLOAT16; staged.UpdateUnitSize();
        staged.Resize({1, count * steps, vocab});
        const size_t bytes = size_t(vocab) * sizeof(uint16_t);
        if (baseRows == live * steps) {
            if (baseLogits.cudaData != staged.cudaData)
                FastllmCudaCopyFromDeviceToDevice(staged.cudaData, baseLogits.cudaData, size_t(baseRows) * bytes);
        } else {
            AssertInFastLLM(baseLogits.cudaData != staged.cudaData, "Ragged proposal input aliases its packed output");
            std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> sizes;
            int source = 0;
            for (int row = 0; row < live; ++row) {
                dst.push_back((char *)staged.cudaData + size_t(row) * steps * bytes);
                src.push_back((const char *)baseLogits.cudaData + size_t(source) * bytes);
                sizes.push_back(size_t(rounds[row]->limit) * bytes); source += rounds[row]->limit;
                if (rounds[row]->limit < steps)
                    FastllmCudaMemset0((char *)dst.back() + sizes.back(), (steps - rounds[row]->limit) * bytes);
            }
            AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                dst.data(), src.data(), sizes.data(), dst.size()), "Cannot pack ragged proposal logits");
        }
        if (live < count) FastllmCudaMemset0((char *)staged.cudaData + size_t(live) * steps * bytes,
            size_t(count - live) * steps * bytes);
        base = &staged;
    }
    std::vector<void *> inputs{w1.cudaData, w2.cudaData, base->cudaData};
    std::shared_ptr<DraftWorkspace> state;
    auto &variants = bucketed ? storage->bucketProposals : storage->proposals;
    auto found = std::find_if(variants.begin(), variants.end(),
        [&](const std::shared_ptr<DraftWorkspace> &s) {
            const auto &p = s->sampling;
            return s->device == device && s->inputs == inputs && p.rows == count && p.steps == steps && p.constrained == constrained &&
                p.base.dims == base->dims;
        });
    if (found == variants.end() && !preparingGraphs) return false;
    if (found != variants.end()) {
        state = *found; variants.erase(found);
    } else {
        state = std::make_shared<DraftWorkspace>(); state->device = device; state->inputs = inputs;
        auto &p = state->sampling;
#ifndef USE_ROCM
        if (count == 1) p.BindMarkovCache(shared, w1, w2);
#endif
        p.rows = count; p.steps = steps;
        p.constrained = constrained; p.constraints = shared.constraints;
        auto view = [](Data &dst, Data &src, const std::vector<int> &dims) {
            dst.FakeFrom(src, 0); dst.Resize(dims);
        };
        view(p.ids, shared.ids, {steps + 1, count});
        view(p.probabilities, shared.probabilities, {count, steps, vocab});
        view(p.logits, shared.logits, {count, vocab});
        view(p.bias, shared.bias, {1, count, vocab});
        view(p.latent, shared.latent, {1, count, w1.dims.back()});
        view(p.mask, constrained ? shared.mask : shared.plainMask, {count, words});
        // Proposals retain the full temperature-softmax distribution for rejection sampling.
        p.sampler = shared.sampler;
        p.ownsSampler = false;
        p.disabled = !p.sampler;
        p.graphs.resize(1);
    }
    variants.push_back(state);
    if (!bucketed && variants.size() > 4) variants.erase(variants.begin());
    auto &p = state->sampling;
    if (p.disabled || (!p.graphs.front().exec && !preparingGraphs)) return false;
    if (constrained) p.PrepareConstraintRows(rounds, vocab);
    temperatures.resize(count, 1.0f);
    p.base.FakeFrom(*base, 0); p.base.Resize(base->dims);
    auto prepareReplay = [&] {
        std::vector<float> anchors(count, 0);
        for (int row = 0; row < live; ++row) anchors[row] = rounds[row]->anchor;
        return FastllmCudaMtpPrepareDraftReplay(p.sampler, static_cast<float *>(p.ids.cudaData),
            count, anchors.data(), temperatures.data());
    };
    auto body = [&]() {
        if (p.TryProjectedHead(w1, w2)) return;
        for (int step = 0; step < steps; ++step) {
            p.ProjectMarkovStep(step, w1, w2, false);
            p.SampleMarkovStep(step);
        }
    };
    auto &graph = p.graphs.front();
    if (!graph.exec) {
        if (!prepareReplay()) return false;
        body();
        if (!graph.Capture(body, p.disabled)) return false;
    }
    // A captured bucket may first be used for a newly admitted request while
    // the preceding verification is still running. Prepare its host mirror at
    // capture time so the first lookahead has the same resources as later ones.
    if (preparingGraphs && bucketed && rank >= 0 && DeviceContinuationEnabled() && !p.idsReady &&
        !FastllmCudaMtpReadDraftIdsAsync(static_cast<const float *>(p.ids.cudaData) + count,
            size_t(steps) * count, p.hostIds, p.idsReady)) return false;
    // The private verified frame also checks grammar ownership. A fallback
    // replays constrained draws from its authoritative host cursors.
    if (constrained || !rounds.front()->gatheredHead ||
        !draftBatchStorage->tpRanks[rank]->ownerReplay.ConsumeHead(graph.exec, temperatures)) {
        if (!prepareReplay()) return false;
        AssertInFastLLM(FastllmCudaGraphLaunch(graph.exec), "Cannot replay batch draft sampling graph.");
    }
    for (int row = 0; row < live; ++row) {
        auto &r = *rounds[row]; r.vocab = vocab; r.greedy = false;
        r.selection = SelectLogits(r.config, true); r.selection.count = 0; r.selection.cudaLogits = true;
        r.proposalOwner = state;
        r.proposalOffset = size_t(row) * steps * vocab;
    }
    // Proposal width is known before sampling finishes. Keep a host mirror
    // for publication and eager fallback without blocking target preparation.
    const bool deferred = rank >= 0 && rounds.front()->deferIds;
    if (deferred) draftSamplingRanks[rank]->RecordPeerEvent(state->done);
    if (deferred && FastllmCudaMtpReadDraftIdsAsync(
            (float *)p.ids.cudaData + count, size_t(steps) * count, p.hostIds, p.idsReady)) {
        for (int row = 0; row < live; ++row) {
            rounds[row]->proposalRow = row;
            rounds[row]->proposed.resize(rounds[row]->limit);
        }
        return true;
    }
    std::vector<float> tokens((size_t)steps * count);
    FastllmCudaCopyFromDeviceToHost(tokens.data(), (float *)p.ids.cudaData + count, tokens.size() * sizeof(float));
    for (int step = 0; step < steps; ++step) for (int row = 0; row < live; ++row) {
        if (step >= rounds[row]->limit) continue;
        const float token = tokens[(size_t)step * count + row];
        rounds[row]->proposed.push_back(CheckedDraftToken(token, vocab));
    }
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::PrepareLowLatencyProposalGraph(
        const std::vector<DraftRound *> &rounds, const Data &baseLogits, const Data *hidden, int rank) {
#ifdef USE_CUDA
    if (rounds.empty() || !GetCudaEmbedding() || GetLowMemMode() ||
        baseLogits.dataType != BFLOAT16 || baseLogits.dataDevice != DataDevice::CUDA ||
        baseLogits.dims.size() != 3 || baseLogits.dims[0] != 1) return false;
    const bool confidence = draftConfidenceThreshold > 0;
    if (confidence && (!hidden || hidden->dataType != BFLOAT16 || hidden->dataDevice != DataDevice::CUDA ||
        hidden->dims != std::vector<int>{1, (int)rounds.size() * draftBlock, embed_dim})) return false;
    const int count = rounds.size(), steps = rounds.front()->limit, vocab = baseLogits.dims.back();
    if (!GetFastllmEnv().cudaGraph || steps < 1 || vocab <= 0 || steps > INT_MAX / vocab ||
        baseLogits.dims[1] != count * steps || vocab >= (1 << 24)) return false;
    std::vector<float> temperatures;
    bool constrained = false;
    for (auto &owner : rounds) {
        const auto &r = *owner;
        auto samplingConfig = r.config; samplingConfig.tool_call_token_mask.reset();
        if (r.limit != steps || samplingConfig.IsSimpleGreedy() || r.config.output_token_least > 0 ||
            (r.config.tool_call_token_mask && !r.config.tool_call_grammar) ||
            !SupportsCudaRejectionSampling(r.config)) return false;
        temperatures.push_back(r.config.temperature);
        constrained |= bool(r.config.tool_call_grammar);
    }
    PrepareDraftSamplingMemory(count, steps, vocab, weight["dspark.markov_head.markov_w1.weight"].dims.back(), rank);
    auto &storage = rank < 0 ? draftProposalStorage : draftSamplingRanks.at(rank);
#ifndef USE_ROCM
    FastllmCudaLinearGraphScope linearScope(storage->samplingLinear);
#endif
    const int device = FastllmCudaGetDevice(), words = (vocab + 31) / 32;
    Data &w1 = rank < 0 ? weight["dspark.markov_head.markov_w1.weight"] : storage->samplingW1;
    Data &w2 = rank < 0 ? weight["dspark.markov_head.markov_w2.weight"] : storage->samplingW2;
    if (w1.dataType != BFLOAT16 || w2.dataType != BFLOAT16 || w1.dims.size() != 2 ||
        w1.dims[0] != vocab || w2.dims != w1.dims || baseLogits.dataDeviceIds != std::vector<int>{device} ||
        (confidence && hidden->dataDeviceIds != baseLogits.dataDeviceIds)) return false;
    w1.ToDevice(DataDevice::CUDA, std::vector<int>{device}); w2.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    std::vector<void *> inputs{w1.cudaData, w2.cudaData};
    auto &shared = storage->sampling;
    std::shared_ptr<DraftWorkspace> state;
    auto found = std::find_if(storage->proposals.begin(), storage->proposals.end(),
        [&](const std::shared_ptr<DraftWorkspace> &s) {
            const auto &p = s->sampling;
            return s->device == device && s->inputs == inputs && p.rows == count && p.steps == steps && p.constrained == constrained &&
                p.base.dims == baseLogits.dims && p.confidenceEnabled == confidence;
        });
    if (found != storage->proposals.end()) {
        state = *found;
    } else {
        if (!preparingGraphs) return false;
        state = std::make_shared<DraftWorkspace>(); state->device = device; state->inputs = inputs;
        auto &p = state->sampling;
#ifndef USE_ROCM
        if (count == 1 && !confidence) p.BindMarkovCache(shared, w1, w2);
#endif
        p.rows = count; p.steps = steps; p.confidenceEnabled = confidence;
        p.constrained = constrained; p.constraints = shared.constraints;
        auto view = [](Data &dst, Data &src, const std::vector<int> &dims) {
            dst.FakeFrom(src, 0); dst.Resize(dims);
        };
        view(p.base, shared.base, baseLogits.dims);
        view(p.hidden, shared.hidden, {1, count * draftBlock, embed_dim});
        view(p.confidence, shared.confidence, {steps, count});
        view(p.ids, shared.ids, {steps + 1, count});
        view(p.probabilities, shared.probabilities, {count, steps, vocab});
        view(p.logits, shared.logits, {count, vocab});
        view(p.bias, shared.bias, {1, count, vocab});
        view(p.latent, shared.latent, {1, count, w1.dims.back()});
        view(p.mask, constrained ? shared.mask : shared.plainMask, {count, words});
        // Proposals retain the full temperature-softmax distribution for rejection sampling.
        p.sampler = shared.sampler;
        p.ownsSampler = false;
        p.disabled = !p.sampler;
        p.graphs.resize(1);
        storage->proposals.push_back(state);
    }
    auto &p = state->sampling;
    if (p.disabled || (!p.graphs.front().exec && !preparingGraphs)) return false;
    if (constrained) p.PrepareConstraintRows(rounds, vocab);
    std::vector<int> topKs(count, 0);
    std::vector<float> topPs(count, 1.f);
    // Temperatures are replay inputs; only the shape selects a graph variant.
    if (!FastllmCudaMtpDraftSamplerSetParameters(p.sampler, count, temperatures.data(), topKs.data(), topPs.data()))
        return false;
    // Stable activation storage makes the graph independent of request lifetime
    // and of the head's temporary output address. No weights are copied.
    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
        p.base.cudaData, baseLogits.cudaData, baseLogits.GetBytes()), "Cannot stage draft logits.");
    if (confidence) AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
        p.hidden.cudaData, hidden->cudaData, hidden->GetBytes()), "Cannot stage draft features.");
    std::vector<float> anchors;
    for (auto &r : rounds) anchors.push_back(r->anchor);
    FastllmCudaCopyFromHostToDevice(p.ids.cudaData, anchors.data(), count * sizeof(float));
    auto body = [&]() {
        for (int step = 0; step < steps; ++step) {
            p.ProjectMarkovStep(step, w1, w2, confidence);
            if (confidence && step > 0) {
                // Evaluate the same FP32 confidence projection as eager decode.
                // Later draws may execute, but are discarded after the first
                // rejected confidence score. No extra proposal can be committed.
                Data h(BFLOAT16), features, score;
                h.Resize({1, count, embed_dim}); h.ToDevice(DataDevice::CUDA, {device}, false); h.Allocate(false);
                for (int row = 0; row < count; ++row)
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        (uint16_t *)h.cudaData + (size_t)row * embed_dim,
                        (uint16_t *)p.hidden.cudaData + ((size_t)row * draftBlock + step) * embed_dim,
                        (size_t)embed_dim * sizeof(uint16_t)), "Cannot select confidence features.");
                Cat(h, p.latent, -1, features); ToDataType(features, FLOAT32);
                Linear(features, weight["dspark.confidence_head.proj.weight"],
                       weight["dspark.confidence_head.proj.bias"], score);
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    (float *)p.confidence.cudaData + (size_t)step * count, score.cudaData,
                    count * sizeof(float)), "Cannot retain confidence scores.");
            }
            p.SampleMarkovStep(step);
        }
    };
    auto &graph = p.graphs.front();
    if (!graph.exec) {
        AssertInFastLLM(FastllmCudaMtpDraftSamplerSetSeed(p.sampler), "Cannot seed batch draft warmup.");
        body();
        if (!draftCapturing) return false;
        if (!graph.Capture(body, p.disabled)) return false;
        // Warmup wrote later ID rows; only the first row is an external input.
        FastllmCudaCopyFromHostToDevice(p.ids.cudaData, anchors.data(), count * sizeof(float));
    }
    AssertInFastLLM(FastllmCudaMtpDraftSamplerSetSeed(p.sampler) && FastllmCudaGraphLaunch(graph.exec),
        "Cannot replay batch draft sampling graph.");
    for (int row = 0; row < count; ++row) {
        auto &r = *rounds[row]; r.vocab = vocab; r.greedy = false;
        r.selection = SelectLogits(r.config, true); r.selection.count = 0; r.selection.cudaLogits = true;
        r.proposalOwner = state;
        r.proposalOffset = size_t(row) * steps * vocab;
    }
    std::vector<float> tokens((size_t)steps * count);
    FastllmCudaCopyFromDeviceToHost(tokens.data(), (float *)p.ids.cudaData + count, tokens.size() * sizeof(float));
    std::vector<float> scores;
    if (confidence) {
        scores.resize(size_t(steps) * count);
        FastllmCudaCopyFromDeviceToHost(scores.data(), p.confidence.cudaData, scores.size() * sizeof(float));
    }
    for (int row = 0; row < count; ++row) for (int step = 0; step < steps; ++step) {
        if (confidence && step > 0 && 1.f / (1.f + std::exp(-scores[(size_t)step * count + row])) < draftConfidenceThreshold)
            break;
        const float token = tokens[(size_t)step * count + row];
        AssertInFastLLM(std::isfinite(token) && token >= 0 && token < vocab && token == (int)token,
            "Invalid graph draft token.");
        rounds[row]->proposed.push_back((int)token);
    }
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::PrepareDraftBatch(std::vector<std::unique_ptr<DraftRound>> &rounds,
        Data &baseLogits, int reserveRows, bool *backboneReady, const std::function<void()> &prepareVerify) {
#ifdef USE_CUDA
    if (rounds.size() == 1 && TryDraftProposal(*rounds.front())) {
        if (!preparingGraphs) {
            if (backboneReady) *backboneReady = true;
            return true;
        }
        // Also warm the ordinary head for shortened requests and constrained sampling.
        rounds.front()->proposed.clear();
        rounds.front()->proposalOwner.reset();
    }
    std::vector<int> anchors, limits;
    std::vector<DraftContext *> contexts;
    bool distributed = draftTP && draftTP->dataParallel &&
        (rounds.size() > 1 || (rounds.size() == 1 && CanRunSingleOwnerProposal())) &&
        draftConfidenceThreshold == 0 && GetCudaEmbedding();
    int total = 0, steps = 0;
    for (const auto &round : rounds) {
        anchors.push_back(round->anchor); limits.push_back(round->limit); contexts.push_back(&round->context);
        distributed = distributed && round->context.deviceRank >= 0 &&
            round->context.deviceRank < (int)draftTP->devices.size() && round->limit > 0 &&
            (DraftIsGreedy(round->config) || SupportsCudaRejectionSampling(round->config));
        total += round->limit; steps = std::max(steps, round->limit);
    }
    if (distributed) {
        const auto &w1 = weight["dspark.markov_head.markov_w1.weight"];
        const auto &w2 = weight["dspark.markov_head.markov_w2.weight"];
        distributed = w1.dataType == BFLOAT16 && w2.dataType == BFLOAT16 && w1.dims.size() == 2 &&
            w1.dims[0] == weight["lm_head.weight"].dims[0] && w2.dims == w1.dims;
    }
    const bool sharded = distributed && CanShardDraftHead();
    Data hidden;
    DraftHeadShards headShards{limits, tpDraftHeadInputs, tpDraftHeadLogits};
    if (sharded && rounds.size() == 1) headShards.ownerLogits = DraftOwnerLogits(*rounds.front(), steps);
    const bool ready = (!distributed && BorrowDraftLookahead(anchors, contexts, hidden)) ||
        RunDraftBatch(anchors, contexts, hidden, reserveRows, sharded ? &headShards : nullptr);
    if (ready && sharded && headShards.ownerBodies)
        for (auto &round : rounds) round->singleOwnerBody = true;
    if (backboneReady) *backboneReady = ready;
    if (!ready) return false;
    if (!distributed && TryDraftProposal(rounds, hidden)) return true;
    if (!sharded) {
        Data headInput;
        GatherDraftHeadInput(hidden, limits, draftBlock, headInput);
        RunDraftHead(headInput, baseLogits);
        if (baseLogits.dims.empty()) return false;
        if (!distributed || baseLogits.dataType != BFLOAT16 || baseLogits.dataDevice != CUDA ||
            baseLogits.dims != std::vector<int>{1, total, weight["lm_head.weight"].dims[0]}) {
            std::vector<DraftRound *> local;
            local.reserve(rounds.size());
            for (auto &round : rounds) local.push_back(round.get());
            return PrepareDraftBatchLocal(local, baseLogits, -1);
        }
    }
    auto &w1 = weight["dspark.markov_head.markov_w1.weight"];
    auto &w2 = weight["dspark.markov_head.markov_w2.weight"];
    const int vocab = weight["lm_head.weight"].dims[0], ranks = draftTP->devices.size();
    ApplyDraftDevice();
    const std::vector<int> rootDevice{draftTP->devices.front()};
    w1.ToDevice(CUDA, rootDevice); w2.ToDevice(CUDA, rootDevice);
    // Joined logits and the first replication of Markov weights originate on the root stream.
    if (!sharded || draftSamplingRanks.empty()) FastllmCudaSyncCurrentThreadStream();
    draftSamplingRanks.resize(ranks);
    std::vector<std::vector<DraftRound *>> groups(ranks);
    std::vector<std::vector<int>> offsets(ranks);
    int offset = 0;
    for (size_t row = 0; row < rounds.size(); ++row) {
        auto &round = rounds[row];
        round->collectiveDynamicKV = headShards.collectiveDynamicKV;
        const int rank = round->context.deviceRank;
        groups[rank].push_back(round.get());
        offsets[rank].push_back(headShards.sourceOffsets.empty() ? offset : headShards.sourceOffsets[row]);
        offset += round->limit;
    }
    std::vector<const Data *> shards;
    if (sharded) for (auto &logits : tpDraftHeadLogits) shards.push_back(&logits);
    draftTP->Run([&](int rank) {
        // Reserve the configured worst-case batch on each owner: cancellation
        // or replacement may leave all live requests on a single device.
        PrepareDraftSamplingMemory(groups[rank].size(), steps, vocab, w1.dims.back(), rank);
        auto &storage = *draftSamplingRanks[rank];
        auto replicate = [&](Data &out, const Data &source) {
            if (out.cudaData) return;
            out.dataType = source.dataType; out.Resize(source.dims);
            if (source.dataDeviceIds == std::vector<int>{draftTP->devices[rank]}) {
                out.FakeFrom(source, 0);
                return;
            }
            out.ToDevice(CUDA, {draftTP->devices[rank]}, false); out.Allocate(false);
            const size_t bytes = source.GetBytes();
            AssertInFastLLM(FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
                out.cudaData, bytes, source.cudaData, bytes, bytes, 1), "Cannot copy draft sampling weights.");
        };
        const bool initializing = !storage.samplingW1.cudaData || !storage.samplingW2.cudaData;
        replicate(storage.samplingW1, w1); replicate(storage.samplingW2, w2);
        // Only the sampling owner reads vocabulary shards. Other workers may
        // return as soon as their producer event has been submitted.
        if (groups[rank].empty()) {
            if (initializing) FastllmCudaSyncCurrentThreadStream();
            return;
        }
        const void *gathered = headShards.gatheredBuffers.empty() ? nullptr : headShards.gatheredBuffers[rank];
        if (gathered) FastllmCudaCurrentThreadStreamWaitEvent(draftBatchStorage->tpRanks[rank]->gatheredHeadReady);
        else if (sharded) for (int peer = 0; peer < ranks; ++peer) if (peer != rank || !headShards.gatheredBuffers.empty())
            FastllmCudaCurrentThreadStreamWaitEvent(draftBatchStorage->tpRanks[peer]->done);
        std::vector<int> sourceRows;
        if (sharded) sourceRows.reserve(groups[rank].size() * size_t(steps));
        int rows = 0;
        for (size_t i = 0; i < groups[rank].size(); ++i) {
            const int n = groups[rank][i]->limit;
            if (sharded) for (int j = 0; j < n; ++j) sourceRows.push_back(offsets[rank][i] + j);
            rows += n;
        }
        const bool fixed = GetFastllmEnv().cudaGraph && std::all_of(groups[rank].begin(), groups[rank].end(),
            [&](const DraftRound *r) { return r->limit == std::min(draftTokens, draftBlock) &&
                !DraftIsGreedy(r->config) && r->config.output_token_least <= 0 &&
                !(r->config.tool_call_token_mask && !r->config.tool_call_grammar) &&
                SupportsCudaRejectionSampling(r->config); });
        Data &input = fixed ? storage.sampling.verifyProposal : storage.samplingInput;
        Data local;
        local.FakeFrom(input, 0); local.dataType = BFLOAT16; local.UpdateUnitSize(); local.Resize({1, rows, vocab});
        if (sharded && !headShards.ownerLogits && gathered != local.cudaData && !FastllmCudaNaiveGatherDraftLogits(
                shards, tpDevices, headShards.sourceRows ? headShards.sourceRows : total, sourceRows, local)) {
            // Unequal vocabulary shards and wider topologies keep the pitched copies.
            std::vector<void *> dst;
            std::vector<const void *> src;
            std::vector<size_t> dstPitch, srcPitch, heights;
            for (int shard = 0; shard < (int)tpDevices.size(); ++shard) {
                const auto range = tpVocabRanges[shard];
                const size_t width = range.second - range.first;
                int destRow = 0;
                for (size_t i = 0; i < groups[rank].size(); ++i) {
                    int n = groups[rank][i]->limit;
                    src.push_back((const uint16_t *)tpDraftHeadLogits[shard].cudaData +
                        size_t(offsets[rank][i]) * width);
                    dst.push_back((uint16_t *)input.cudaData + size_t(destRow) * vocab + range.first);
                    srcPitch.push_back(width * sizeof(uint16_t));
                    dstPitch.push_back(size_t(vocab) * sizeof(uint16_t));
                    heights.push_back(n);
                    destRow += n;
                }
            }
            AssertInFastLLM(FastllmCudaBatchCopy2DAsyncCurrentThread(dst.data(), src.data(),
                dstPitch.data(), srcPitch.data(), srcPitch.data(), heights.data(), dst.size()),
                "Cannot assemble draft logits on their sampling owner.");
        } else if (!sharded) {
            int destRow = 0;
            std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
            for (size_t i = 0; i < groups[rank].size(); ++i) {
                auto &r = *groups[rank][i];
                dst.push_back((uint16_t *)input.cudaData + (size_t)destRow * vocab);
                src.push_back((const uint16_t *)baseLogits.cudaData + (size_t)offsets[rank][i] * vocab);
                bytes.push_back((size_t)r.limit * vocab * sizeof(uint16_t)); destRow += r.limit;
            }
            AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                dst.data(), src.data(), bytes.data(), dst.size()), "Cannot distribute draft proposal logits.");
        }
        groups[rank].front()->gatheredHead = gathered && gathered == local.cudaData;
        AssertInFastLLM(PrepareDraftBatchLocal(groups[rank], local, rank), "Cannot sample local draft batch.");
        // All consumers finish before this owner prepares another batch.
        // Allocate a fresh descriptor array on growth to avoid copying CUDA views.
        auto &views = storage.samplingTargetViews;
        if (views.size() < groups[rank].size()) views = std::vector<Data>(groups[rank].size());
        if (groups[rank].front()->proposalRow >= 0 && !storage.verifyLogitsReady)
            storage.verifyLogitsReady = FastllmCudaEventCreate();
        int targetRow = 0;
        for (size_t i = 0; i < groups[rank].size(); ++i) {
            auto *round = groups[rank][i];
            round->targetLogits = &views[i];
            round->samplingRank = rank;
            round->targetLogits->FakeFrom(storage.samplingTarget, (size_t)targetRow * vocab * sizeof(float));
            round->targetLogits->Resize({(int)round->proposed.size() + 1, vocab});
            targetRow += round->proposed.size() + 1;
        }
        if (rank == 0 && prepareVerify) prepareVerify();
        if (groups[rank].front()->proposalRow < 0) FastllmCudaSyncCurrentThreadStream();
    });
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::PrepareDraftBatchLocal(const std::vector<DraftRound *> &rounds,
        const Data &baseLogits, int rank) {
#ifdef USE_CUDA
    if (rounds.empty() || (rank < 0 && rounds.size() < 2) || draftConfidenceThreshold != 0 || baseLogits.dataType != BFLOAT16 ||
        baseLogits.dataDevice != DataDevice::CUDA || baseLogits.dims.size() != 3 || baseLogits.dims[0] != 1)
        return false;
    Data &w1 = rank < 0 ? weight["dspark.markov_head.markov_w1.weight"] : draftSamplingRanks.at(rank)->samplingW1;
    Data &w2 = rank < 0 ? weight["dspark.markov_head.markov_w2.weight"] : draftSamplingRanks.at(rank)->samplingW2;
    const int vocab = baseLogits.dims.back(), words = (vocab + 31) / 32;
    if (w1.dataType != BFLOAT16 || w2.dataType != BFLOAT16 || w1.dims.size() != 2 ||
        w1.dims[0] != vocab || w2.dims != w1.dims || !GetCudaEmbedding()) return false;
    if (PrepareDraftBatchGraph(rounds, baseLogits, rank)) return true;
    int total = 0, steps = 0;
    std::vector<int> offsets;
    std::vector<GenerationConfig> configs;
    for (auto &owner : rounds) {
        auto &r = *owner;
        if (r.limit < 1 ||
            (!DraftIsGreedy(r.config) && !SupportsCudaRejectionSampling(r.config))) return false;
        offsets.push_back(total); total += r.limit; steps = std::max(steps, r.limit);
        configs.push_back(r.config);
    }
    if (total != baseLogits.dims[1]) return false;
    PrepareDraftSamplingMemory(rounds.size(), steps, vocab, w1.dims.back(), rank);
    auto &storage = rank < 0 ? draftProposalStorage : draftSamplingRanks.at(rank);
    w1.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds); w2.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds);
    auto allocate = [&](Data &data, DataType type, std::vector<int> dims) {
        data.dataType = type; data.UpdateUnitSize(); data.Resize(dims);
        data.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds, false); data.Allocate(false);
    };
    auto &shared = storage->sampling;
    for (size_t row = 0; row < rounds.size(); ++row) {
        auto &r = *rounds[row];
        r.vocab = vocab; r.greedy = DraftIsGreedy(r.config);
        r.selection = SelectLogits(r.config, true); r.selection.count = 0; r.selection.cudaLogits = true;
        if (!r.greedy) {
            r.proposalOwner = storage;
            r.proposalOffset = size_t(row) * shared.steps * vocab;
        }
    }
    Data &base = shared.base, &latent = shared.latent, &bias = shared.bias;
    Data &logits = shared.logits, &probs = shared.stepProbabilities;
    for (int step = 0; step < steps; ++step) {
        std::vector<int> active;
        std::vector<float> ids, temperatures, topPs;
        std::vector<int> topKs;
        bool sampling = false, greedy = false;
        for (int i = 0; i < (int)rounds.size(); ++i) if (step < rounds[i]->limit) {
            auto &r = *rounds[i]; active.push_back(i);
            ids.push_back(step ? r.proposed.back() : r.anchor);
            temperatures.push_back(r.greedy ? 1.f : r.config.temperature);
            topPs.push_back(1.f); topKs.push_back(r.greedy ? 1 : 0);
            sampling |= !r.greedy; greedy |= r.greedy;
        }
        const int count = active.size();
        Data input(FLOAT32, {1, count}, ids), mask(INT32, {count, words});
        input.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds);
        // Keep the reused Markov buffer in BF16. Embedding's default FP32
        // output would widen it on the next step without growing its capacity.
        EmbeddingDirect(input, w1, latent);
        DraftLinear(latent, w2, bias);
        allocate(base, BFLOAT16, {1, count, vocab});
        std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
        mask.Allocate(); std::fill_n((uint32_t *)mask.cpuData, (size_t)count * words, ~uint32_t(0));
        for (int row = 0; row < count; ++row) {
            const int i = active[row]; auto &config = configs[i];
            if (config.tool_call_grammar) PrepareToolCallConstraint(config);
            if (config.tool_call_token_mask) {
                AssertInFastLLM(config.tool_call_token_mask->size() >= (size_t)words, "Invalid batch draft mask.");
                std::copy_n(config.tool_call_token_mask->data(), words, (uint32_t *)mask.cpuData + (size_t)row * words);
            }
            dst.push_back((uint16_t *)base.cudaData + (size_t)row * vocab);
            src.push_back((const uint16_t *)baseLogits.cudaData + (size_t)(offsets[i] + step) * vocab);
            bytes.push_back((size_t)vocab * sizeof(uint16_t));
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(dst.data(), src.data(), bytes.data(), count),
            "Cannot gather batch draft logits.");
        mask.ToDevice(DataDevice::CUDA, baseLogits.dataDeviceIds);
        FastllmCudaNaiveBatchDraftSamplingLogits(base, bias, mask, logits);
        std::vector<int> tokens(count);
        // Compute greedy IDs before sampling: normalization may reuse logits.
        std::vector<int> greedyIds;
        if (greedy) {
            Data top; TopK(logits, top, 1); top.ToDevice(DataDevice::CPU);
            for (int row = 0; row < count; ++row) greedyIds.push_back((int)((float *)top.cpuData)[row * 2]);
        }
        if (sampling) {
            allocate(probs, FLOAT32, {count, vocab});
            AssertInFastLLM(FastllmCudaMtpSampleDraft((float *)logits.cudaData, (float *)probs.cudaData,
                temperatures.data(), topKs.data(), topPs.data(), tokens.data(), count, vocab), "Batch draft sampling failed.");
        }
        dst.clear(); src.clear(); bytes.clear();
        for (int row = 0; row < count; ++row) {
            const int i = active[row]; auto &r = *rounds[i];
            if (r.greedy) tokens[row] = greedyIds[row];
            else {
                dst.push_back(r.ProposalData() + (size_t)step * vocab);
                src.push_back((const float *)probs.cudaData + (size_t)row * vocab);
                bytes.push_back((size_t)vocab * sizeof(float));
            }
            r.proposed.push_back(tokens[row]);
            if (configs[i].tool_call_grammar) AdvanceToolCallGrammar(configs[i], tokens[row]);
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(dst.data(), src.data(), bytes.data(), dst.size()),
            "Cannot retain batch proposal probabilities.");
    }
    return true;
#else
    return false;
#endif
}

#ifdef USE_CUDA
bool NaiveN05FlashModel::ProjectVerifyDraftRows(const std::vector<DraftRound *> &rounds,
        const std::vector<int> &group, int rank, int rows) {
    if (rank < 0 || !draftTP || !draftTP->dataParallel || !draftContextStorage ||
        group.empty() || rows < 2 || rows >= draftWindow || draftHeadDim % 2 || draftHeadDim > 256)
        return false;
    const int device = draftTP->devices[rank], width = embed_dim * draftTargetLayers.size();
    Data &fc = weight["dspark.fc.weight"], &norm = weight["dspark.hidden_norm.weight"];
    if (!fc.IsTensorParallelReplicated() || !norm.IsTensorParallelReplicated() || fc.dataType != BFLOAT16) return false;
    const auto &first = rounds[group[0]]->feature;
    bool contiguous = first.device == device;
    const size_t block = (size_t)rows * width;
    for (size_t i = 0; i < group.size(); ++i) {
        const auto &r = *rounds[group[i]];
        if (!r.feature.data || r.context.deviceRank != rank || r.context.kv.size() != (size_t)draftLayers)
            return false;
        contiguous &= r.feature.device == device && (uintptr_t)r.feature.data == (uintptr_t)first.data + i * block * sizeof(uint16_t);
    }
    auto &ws = *draftContextStorage->tpRanks.at(rank);
    const std::vector<int> shape{1, int(group.size()) * rows, width};
    Data view(BFLOAT16, shape);
    Data &input = contiguous ? view : ws.combined;
    if (contiguous) {
        view.cudaDataBorrowed = true;
        view.cudaData = const_cast<uint16_t *>(first.data);
        view.dataDevice = CUDA; view.dataDeviceIds = {device};
    } else {
        input.dataType = BFLOAT16; input.UpdateUnitSize(); input.Resize(shape);
        input.ToDevice(CUDA, std::vector<int>{device}, false); input.Allocate(false);
        std::vector<void *> dst;
        std::vector<const void *> src;
        std::vector<size_t> sizes(group.size(), block * sizeof(uint16_t));
        for (size_t i = 0; i < group.size(); ++i) {
            dst.push_back((uint16_t *)input.cudaData + i * block);
            src.push_back(rounds[group[i]]->feature.data);
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(dst.data(), src.data(),
            sizes.data(), group.size()), "Cannot gather local verification features");
    }
    DraftLinear(input, *fc.multiDeviceDatas.at(device), ws.projected);
    KimiK3RMSNorm(ws.projected, *norm.multiDeviceDatas.at(device), draftEps, ws.committedHidden);
    return ProjectDraftKVWeights(ws.committedHidden, device, draftHeads, draftKvHeads * draftHeadDim,
                                 ws.contextRaw, ws.contextPointers);
}
#endif

void NaiveN05FlashModel::PrepareDraftAcceptance(std::vector<std::unique_ptr<DraftRound>> &rounds, Data &logits,
        const std::vector<int> *verifyLengths, TargetCapture *capture) {
    if (AcceptDraftOnOwners(rounds, logits, verifyLengths, capture)) return;
    std::vector<DraftRound *> all;
    for (auto &round : rounds) all.push_back(round.get());
    PrepareDraftAcceptanceLocal(all, logits, -1, verifyLengths, capture);
}

void NaiveN05FlashModel::PrepareDraftAcceptanceLocal(const std::vector<DraftRound *> &rounds, Data &logits, int rank,
        const std::vector<int> *verifyLengths, TargetCapture *capture, std::function<void()> *collect, void *featureReady,
        bool rawBf16Logits, bool directBf16Logits) {
#ifdef USE_CUDA
    if (logits.dataDevice != DataDevice::CUDA || (logits.dataType != FLOAT32 && !(directBf16Logits && logits.dataType == BFLOAT16)) || rounds.empty()) return;
    const int vocab = logits.dims.back();
    int steps = 0;
    for (const auto &round : rounds) steps = std::max(steps, (int)round->proposed.size());
    PrepareDraftSamplingMemory(rounds.size(), steps, vocab,
        weight["dspark.markov_head.markov_w1.weight"].dims.back(), rank);
    auto &storage = rank < 0 ? draftProposalStorage : draftSamplingRanks.at(rank);
    auto &packing = storage->sampling;
    std::vector<int> offsets;
    std::map<std::pair<bool, int>, std::vector<int>> groups;
    auto owner = rounds.front()->proposalOwner;
    const bool deviceMasks = owner && owner->sampling.constrained &&
        std::all_of(rounds.begin(), rounds.end(), [&](const auto *r) { return r->proposalOwner == owner; });
    if (rawBf16Logits) {
        const bool needExpand = deviceMasks || std::any_of(rounds.begin(), rounds.end(), [&](const DraftRound *r) {
            return r->greedy || bool(r->config.tool_call_grammar);
        });
        if (needExpand) {
            AssertInFastLLM(FastllmCudaExpandStridedBf16RowsToFp32(
                static_cast<float *>(logits.cudaData), logits.dims[0], vocab),
                "Cannot expand raw BF16 verification logits.");
            rawBf16Logits = false;
        }
    }
    int maskedUntil = 0;
    int offset = 0;
    for (int i = 0; i < (int)rounds.size(); ++i) {
        auto &r = *rounds[i]; offsets.push_back(offset); offset += verifyLengths ? verifyLengths->at(i) : r.proposed.size() + 1;
        if (r.vocab != vocab || (!r.greedy && !r.selection.cudaLogits)) continue;
        r.MaskGreedyStops(logits, offsets.back());
        if (deviceMasks && i >= maskedUntil) {
            // Target logits are packed by live widths, grammar cursors by proposal slot.
            // A contiguous run of equal widths needs one launch even for a partially filled bucket.
            const int width = r.proposed.size() + 1;
            const size_t stride = size_t(owner->sampling.steps) * vocab;
            const int first = r.proposalOffset / stride;
            maskedUntil = i + 1;
            while (maskedUntil < (int)rounds.size() &&
                   (!verifyLengths || verifyLengths->at(maskedUntil - 1) == width) &&
                   (int)rounds[maskedUntil]->proposed.size() + 1 == width &&
                   rounds[maskedUntil]->proposalOffset == rounds[maskedUntil - 1]->proposalOffset + stride)
                ++maskedUntil;
            FastllmCudaTokenConstraintApplySpan(owner->sampling.constraints.get(),
                (float *)logits.cudaData + size_t(offsets[i]) * vocab, width - 1, first, maskedUntil - i);
        }
        if (r.config.tool_call_grammar && !deviceMasks) {
            auto config = r.config;
            for (int row = 0; row <= (int)r.proposed.size(); ++row) {
                PrepareToolCallConstraint(config); ApplyToolTokenMask(logits, offsets[i] + row, config);
                if (row < (int)r.proposed.size()) AdvanceToolCallGrammar(config, r.proposed[row]);
            }
        }
        groups[{r.greedy, (int)r.proposed.size()}].push_back(i);
    }
    for (const auto &entry : groups) {
        const bool greedy = entry.first.first;
        const int drafts = entry.first.second, rows = drafts + 1, count = entry.second.size();
        // Collective graphs reload KV pointers from the binding table on each replay.
        const bool smallReject = FastllmMtpUsesSmallRejection(count, drafts, vocab) &&
            !(FastllmCudaRuntimeArch() == 103 && verifiedResultConsumer && DeviceContinuationEnabled());
        bool masked = !greedy && rank >= 0 && rounds[entry.second.front()]->feature.data &&
            (!smallReject || (verifiedResultConsumer && DeviceContinuationEnabled())) && draftContextStorage &&
            (rounds[entry.second.front()]->collectiveDynamicKV || CanSlideDraftKV());
        // Launch the two shape-only projections on a helper stream so they
        // overlap on GPU with logit gather and rejection sampling.
        bool asyncProjected = false;
        DraftWorkspace *projWs = nullptr;
        struct AsyncProjectGuard {
            DraftWorkspace *ws = nullptr;
            bool active = false;
            ~AsyncProjectGuard() { if (active && ws) { try { ws->asyncProject.Join(); } catch (...) {} } }
        } asyncGuard;
        if (masked) {
            if (groups.size() == 1 && verifiedResultConsumer && draftTP && draftTP->dataParallel &&
                rank >= 0 && draftContextStorage) {
                projWs = draftContextStorage->tpRanks.at(rank).get();
                void *waitEv = featureReady;
                if (!waitEv) {
                    if (!projWs->asyncProject.startEvent) projWs->asyncProject.startEvent = FastllmCudaEventCreate();
                    FastllmCudaEventRecordCurrentThread(projWs->asyncProject.startEvent);
                    waitEv = projWs->asyncProject.startEvent;
                }
                projWs->asyncProject.Start(draftTP->devices[rank], waitEv, [&, rank, rows]() {
                    return ProjectVerifyDraftRows(rounds, entry.second, rank, rows);
                });
                asyncProjected = true;
                asyncGuard.ws = projWs;
                asyncGuard.active = true;
            } else {
                masked = ProjectVerifyDraftRows(rounds, entry.second, rank, rows);
            }
        }
        Data target(FLOAT32, {count * rows, vocab}), proposal(FLOAT32, {count * drafts, vocab});
        const int first = entry.second.front();
        bool useTargetSlotMap = !greedy && DeviceContinuationEnabled() &&
            !smallReject &&
            count <= kFastllmMtpMaxTargetSlotMap && vocab >= 16384 &&
            std::all_of(entry.second.begin(), entry.second.end(), [&](int idx) {
                return rounds[idx]->targetLogitSlot >= 0;
            });
        std::vector<int> targetSlots;
        if (useTargetSlotMap) {
            targetSlots.reserve(count);
            bool identity = true;
            for (int b = 0; b < count; ++b) {
                const int s = rounds[entry.second[b]]->targetLogitSlot;
                targetSlots.push_back(s);
                if (s != b) identity = false;
            }
            if (identity) useTargetSlotMap = false;
        }
        bool targetView = !useTargetSlotMap;
        bool proposalView = !greedy && rounds[first]->proposalOwner;
        for (int b = 0; b < count; ++b) {
            const int i = entry.second[b];
            targetView = targetView && offsets[i] == offsets[first] + b * rows;
            proposalView = proposalView && rounds[i]->proposalOwner == rounds[first]->proposalOwner &&
                rounds[i]->ProposalData() ==
                    rounds[first]->ProposalData() + (size_t)b * drafts * vocab;
        }
        auto borrow = [](Data &data, Data &backing) {
            auto shape = data.dims; data.FakeFrom(backing, 0); data.Resize(shape);
        };
        if (useTargetSlotMap) {
            target.FakeFrom(logits, 0);
            target.Resize({count * rows, vocab});
        } else if (targetView) {
            target.FakeFrom(logits, (size_t)offsets[first] * vocab * (directBf16Logits ? sizeof(uint16_t) : sizeof(float)));
            target.Resize({count * rows, vocab});
        } else borrow(target, packing.target);
        if (proposalView) {
            proposal.FakeFrom(rounds[first]->ProposalStorage(), rounds[first]->proposalOffset * sizeof(float));
            proposal.Resize({count * drafts, vocab});
        } else if (!greedy) borrow(proposal, packing.verifyProposal);
        std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
        std::vector<int> ids, ks, output(count * rows), accepted(count);
        std::vector<float> temperatures, ps;
        for (int b = 0; b < count; ++b) {
            const int i = entry.second[b]; auto &r = *rounds[i];
            if (!targetView && !useTargetSlotMap) {
                dst.push_back((float *)target.cudaData + (size_t)b * rows * vocab);
                src.push_back((const float *)logits.cudaData + (size_t)offsets[i] * vocab);
                bytes.push_back((size_t)rows * vocab * sizeof(float));
            }
            if (!greedy) {
                if (!proposalView) {
                    dst.push_back((float *)proposal.cudaData + (size_t)b * drafts * vocab);
                    src.push_back(r.ProposalData()); bytes.push_back((size_t)drafts * vocab * sizeof(float));
                }
                ids.insert(ids.end(), r.proposed.begin(), r.proposed.end());
                temperatures.insert(temperatures.end(), rows, r.config.temperature);
                ps.insert(ps.end(), rows, r.config.top_p); ks.insert(ks.end(), rows, r.config.top_k);
            }
        }
        AssertInFastLLM(dst.empty() || FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(dst.data(), src.data(), bytes.data(), dst.size()),
            "Cannot pack verification sampling batch.");
        const int kvWidth = draftKvHeads * draftHeadDim;
        std::vector<FastllmNaiveTrimItem> pendingTrims;
        if (masked) {
            pendingTrims.reserve(entry.second.size() * size_t(draftLayers));
            for (int i : entry.second) {
                auto &r = *rounds[i];
                if (!r.context.PrepareKVAppend(rows, draftWindow, draftWindow + draftBlock, kvWidth, &pendingTrims)) {
                    masked = false;
                    break;
                }
            }
            if (!pendingTrims.empty()) FastllmCudaNaiveTrimCacheBatch(pendingTrims);
        }
        struct Write {
            Data *raw = nullptr;
            void *slots = nullptr;
            void *targetGraph = nullptr;
            void *projectDone = nullptr;
            int count, rows, layers, heads, dim;
            float eps, theta;
            std::function<void(const int *, const int *)> submit;
            std::shared_ptr<std::function<void(bool)>> bindTarget;
            void Append(const int *emitted, const int *output) {
                if (projectDone) FastllmCudaCurrentThreadStreamWaitEvent(projectDone);
                FastllmCudaNaiveWriteAcceptedDraftKV(*raw, slots, emitted, count, rows, layers, heads, dim, eps, theta);
                if (targetGraph) {
                    if (bindTarget) (*bindTarget)(true);
                    const bool launched = FastllmCudaGraphLaunch(targetGraph);
                    if (bindTarget) (*bindTarget)(false);
                    AssertInFastLLM(launched, "Cannot replay accepted SWA commit.");
                }
                if (submit) submit(emitted, output);
            }
        } write{nullptr, nullptr, nullptr, nullptr, count, rows, draftLayers, draftKvHeads, draftHeadDim, draftEps, draftTheta};
        std::vector<FastllmNaiveDraftKVSlot> slots;
        if (masked) {
            auto &ws = *draftContextStorage->tpRanks[rank];
            const auto &first = rounds[entry.second.front()]->feature;
            if (first.targetCommit && (first.targetRows == count || first.sparseTargetTable) &&
                std::all_of(entry.second.begin(), entry.second.end(), [&](int i) {
                    const auto &r = *rounds[i];
                    return r.feature.device == draftTP->devices[rank] && r.feature.targetCommit == first.targetCommit &&
                           r.feature.bindTargetCommit == first.bindTargetCommit &&
                           r.oldLength == r.context.committed;
                })) {
                if (first.sparseTargetTable) {
                    std::vector<int> zeros(size_t(2) * first.sparseTargetRows);
                    AssertInFastLLM(FastllmCudaUploadHostSnapshot(first.sparseTargetTable, zeros.data(),
                        zeros.size() * sizeof(int)), "Cannot clear retired SWA rows.");
                }
                write.targetGraph = first.targetCommit;
                write.bindTarget = first.bindTargetCommit;
            }
            slots.reserve((size_t)draftLayers * count);
            for (int l = 0; l < draftLayers; ++l) {
                auto name = "dspark.layers." + std::to_string(l) + ".self_attn.k_norm.weight";
                const auto &norm = *weight[name].multiDeviceDatas.at(draftTP->devices[rank]);
                if (norm.dataType != FLOAT32 || norm.dims != std::vector<int>{draftHeadDim} || !norm.cudaData) {
                    masked = false; break;
                }
                for (int i : entry.second) {
                    auto &c = rounds[i]->context;
                    const auto &pair = c.kv[l];
                    const size_t offset = (size_t)pair.first.dims[1] * kvWidth;
                    slots.push_back({(uint16_t *)pair.first.cudaData + offset, (uint16_t *)pair.second.cudaData + offset,
                                     (const float *)norm.cudaData, c.committed, write.targetGraph ? rounds[i]->feature.targetPair : nullptr,
                                     rounds[i]->feature.paddingAfter, pair.first.dims[1], rounds[i]->continuationSlot});
                }
            }
            // Keep slot descriptors in a tiny dedicated buffer so they never alias
            // ws.projected while ProjectVerifyDraftRows runs on the helper stream.
            if (masked && verifiedResultConsumer) {
                const size_t bytes = slots.size() * sizeof(slots.front());
                if (bytes) {
                    const int words = int((bytes + sizeof(int) - 1) / sizeof(int));
                    if (ws.kvSlots.GetBytes() < bytes || ws.kvSlots.dataDevice != CUDA) {
                        ws.kvSlots.dataType = INT32; ws.kvSlots.UpdateUnitSize();
                        ws.kvSlots.Resize({words});
                        ws.kvSlots.ToDevice(CUDA, std::vector<int>{draftTP->devices[rank]}, false);
                        ws.kvSlots.Allocate(false);
                    }
                    masked = ws.kvSlots.GetBytes() >= bytes &&
                        FastllmCudaUploadHostSnapshot(ws.kvSlots.cudaData, slots.data(), bytes);
                } else masked = false;
            } else masked = masked && FastllmCudaNaivePrepareDraftKVSlots(slots, ws.kvSlots);
            write.raw = &ws.contextRaw; write.slots = ws.kvSlots.cudaData;
        }
        if (asyncProjected) {
            const bool projOk = projWs->asyncProject.Join();
            asyncGuard.active = false;
            if (!projOk) masked = false;
            else write.projectDone = projWs->asyncProject.doneEvent;
        }
        auto publish = [this, group = [&] {
            std::vector<DraftRound *> group;
            for (int i : entry.second) group.push_back(rounds[i]);
            return group;
        }(), rows, masked, kvWidth, written = write.targetGraph != nullptr]
                (const std::vector<int> &tokens, const std::vector<int> &prefix,
                 const std::vector<unsigned char> &recovered) {
            for (size_t b = 0; b < group.size(); ++b) {
                auto &r = *group[b];
                r.sampledAccepted = std::min(prefix[b], r.maxAccepted);
                r.sampledNext = tokens[b * rows + r.sampledAccepted];
                r.recoveredAnchor = !recovered.empty() && recovered[b];
                if (!masked) continue;
                const int n = r.sampledAccepted + 1;
                r.context.SlideKV(n, draftWindow, draftWindow + draftBlock, kvWidth);
                for (auto &pair : r.context.kv) {
                    pair.first.dims[1] += n;
                    pair.second.dims[1] += n;
                }
                r.context.committed += n;
                r.draftCommitted = true;
                r.targetPayloadWritten = written;
                ClearDraftPrefixHidden(r.context.prefixHidden);
            }
        };
        std::vector<int> caps;
        for (int i : entry.second) caps.push_back(std::min(drafts, rounds[i]->maxAccepted));
        const bool capped = std::any_of(caps.begin(), caps.end(), [=](int cap) { return cap < drafts; });
        std::vector<unsigned char> recovered(count);
        if (greedy) {
            Data top; TopK(target, top, 1); top.ToDevice(DataDevice::CPU);
            for (int b = 0; b < count; ++b) {
                auto &r = *rounds[entry.second[b]];
                int &keep = accepted[b];
                while (keep < drafts && r.proposed[keep] == (int)((float *)top.cpuData)[(b * rows + keep) * 2]) ++keep;
                output[b * rows + keep] = (int)((float *)top.cpuData)[(b * rows + keep) * 2];
            }
        } else if (masked) {
            if (count == int(rounds.size()) && verifiedResultConsumer) {
                write.submit = [&](const int *prefix, const int *output) {
                    for (auto *r : rounds) r->targetPayloadWritten = write.targetGraph != nullptr;
                    if (SubmitAcceptedDraftBody(rounds, rank, write.slots, prefix, output, rows, vocab))
                        for (auto *r : rounds) r->submittedBody = true;
                };
            }
            if (DeviceContinuationEnabled()) {
                auto append = [](void *w, const int *prefix, const int *output) {
                    static_cast<Write *>(w)->Append(prefix, output);
                };
                // Draft KV and its successor body are private to this owner. They
                // can run while the host collects a target without a bound SWA commit.
                if (collect && count == int(rounds.size()) && write.submit &&
                    FastllmCudaMtpReserveRelay(storage->acceptTicket, count, drafts, vocab)) {
                    void *&ticket = storage->acceptTicket;
                    if (!FastllmCudaMtpSubmitRelay(ticket, (float *)target.cudaData, (float *)proposal.cudaData,
                        temperatures.data(), ks.data(), ps.data(), ids.data(), count, drafts, vocab, append, &write, capped ? caps.data() : nullptr,
                        rawBf16Logits, useTargetSlotMap ? targetSlots.data() : nullptr, directBf16Logits))
                        throw std::runtime_error("Cannot submit owner rejection.");
                    std::shared_ptr<void> outstanding(ticket, FastllmCudaMtpDiscardRelay);
                    *collect = [outstanding, publish = std::move(publish), count, rows] {
                        std::vector<int> output(size_t(count) * rows), accepted(count);
                        if (!FastllmCudaMtpResolveRelay(outstanding.get(), output.data(), accepted.data()))
                            throw std::runtime_error("Cannot collect owner rejection.");
                        publish(output, accepted, {});
                    };
                    continue;
                }
                if (!FastllmCudaMtpRejectionWithRelay((float *)target.cudaData, (float *)proposal.cudaData,
                    temperatures.data(), ks.data(), ps.data(), ids.data(), output.data(), accepted.data(),
                    count, drafts, vocab, append, &write, recovered.data(), capped ? caps.data() : nullptr, rawBf16Logits,
                    useTargetSlotMap ? targetSlots.data() : nullptr, directBf16Logits))
                    throw std::runtime_error("Device draft continuation sampling failed.");
            } else {
                if (rawBf16Logits)
                    AssertInFastLLM(FastllmCudaExpandStridedBf16RowsToFp32(
                        static_cast<float *>(target.cudaData), count * rows, vocab),
                        "Cannot expand raw BF16 verification logits.");
                auto append = [](void *w, const int *prefix) { static_cast<Write *>(w)->Append(prefix, nullptr); };
                AssertInFastLLM(FastllmCudaMtpRejectionWithAccepted((float *)target.cudaData, (float *)proposal.cudaData,
                    temperatures.data(), ks.data(), ps.data(), ids.data(), output.data(), accepted.data(),
                    count, drafts, vocab, append, &write), "Device draft KV acceptance failed.");
            }
        } else if (capture && FastllmMtpUsesSmallRejection(count, drafts, vocab) &&
                   std::all_of(ks.begin(), ks.end(), [&](int k) { return k <= 0 || k >= vocab; })) {
            if (rawBf16Logits)
                AssertInFastLLM(FastllmCudaExpandStridedBf16RowsToFp32(
                    static_cast<float *>(target.cudaData), count * rows, vocab),
                    "Cannot expand raw BF16 verification logits.");
            std::function<void(const int *)> ready;
            if (!capped && capture && count == (int)rounds.size()) ready = [&](const int *deviceAccepted) {
                std::lock_guard<std::mutex> guard(historyMutex);
                std::vector<DraftContext *> contexts;
                std::vector<int> lengths;
                for (int i : entry.second) {
                    contexts.push_back(&rounds[i]->context);
                    lengths.push_back(verifyLengths ? verifyLengths->at(i) : rows);
                }
                TryCommitDraftContexts(*capture,lengths,std::vector<int>(count,rows),contexts,-1,deviceAccepted);
            };
            auto enqueue = [](const int *counts,void *context) { (*static_cast<std::function<void(const int *)> *>(context))(counts); };
            AssertInFastLLM(FastllmCudaMtpRejectionSamplingWithConsumer((float *)target.cudaData, (float *)proposal.cudaData,
                temperatures.data(), ks.data(), ps.data(), ids.data(), output.data(), accepted.data(), count, drafts, vocab,
                ready ? +enqueue : nullptr,&ready),"Batch rejection sampling failed.");
        }
        else {
            if (useTargetSlotMap) {
                borrow(target, packing.target);
                std::vector<void *> cDst(count);
                std::vector<const void *> cSrc(count);
                std::vector<size_t> cBytes(count, (size_t)rows * vocab * sizeof(float));
                for (int b = 0; b < count; ++b) {
                    cDst[b] = (float *)target.cudaData + (size_t)b * rows * vocab;
                    cSrc[b] = (const float *)logits.cudaData + (size_t)targetSlots[b] * rows * vocab;
                }
                AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    cDst.data(), cSrc.data(), cBytes.data(), count),
                    "Cannot compact slot-mapped verification logits.");
            }
            if (rawBf16Logits)
                AssertInFastLLM(FastllmCudaExpandStridedBf16RowsToFp32(
                    static_cast<float *>(target.cudaData), count * rows, vocab),
                    "Cannot expand raw BF16 verification logits.");
            AssertInFastLLM(FastllmCudaMtpRejectionSamplingTopKFirst((float *)target.cudaData, (float *)proposal.cudaData,
                temperatures.data(), ks.data(), ps.data(), ids.data(), output.data(), accepted.data(), count, drafts, vocab),
                "Batch rejection sampling failed.");
        }
        publish(output, accepted, recovered);
    }
#endif
}

void NaiveN05FlashModel::JoinDraftVerification(TargetCapture &capture) {
#ifdef USE_CUDA
    if (capture.outputReady.empty()) return;
    ApplyDraftDevice();
    for (auto event : capture.outputReady) FastllmCudaCurrentThreadStreamWaitEvent(event);
    capture.outputReady.clear();
#endif
}

int NaiveN05FlashModel::FinishDraftRound(DraftRound &round, Data &logits,
        TargetCapture &capture, std::vector<std::pair<Data, Data>> &kv) {
    DraftContextFence contextFence{*this};
    JoinDraftVerification(capture);
    auto &context = round.context;
    const auto &config = round.config;
    auto &proposed = round.proposed;
    auto &q = round.q;
    auto &selection = round.selection;
    const int oldLength = round.oldLength, vocab = round.vocab;
    const bool greedy = round.greedy;
    // Row i predicts after the emitted anchor and proposals [0, i). Never
    // publish a speculative state: the scheduler advances only emitted tokens.
    std::vector<GenerationConfig> verifyConfigs;
    bool deviceMasks = false;
#ifdef USE_CUDA
    if (round.sampledAccepted < 0) round.MaskGreedyStops(logits, 0);
    if (round.sampledAccepted < 0 && round.proposalOwner && round.proposalOwner->sampling.constrained &&
            round.proposalOwner->sampling.rows == 1 && logits.dataDevice == DataDevice::CUDA && logits.dataType == FLOAT32) {
        ApplyDraftDevice();
        FastllmCudaTokenConstraintApply(round.proposalOwner->sampling.constraints.get(),
            (float *)logits.cudaData, proposed.size());
        deviceMasks = true;
    }
#endif
    if (round.sampledAccepted < 0 && config.tool_call_grammar && !deviceMasks) {
        verifyConfigs.resize(proposed.size() + 1);
        GenerationConfig stepConfig = config;
        for (int row = 0; row <= (int)proposed.size(); ++row) {
            PrepareToolCallConstraint(stepConfig);
            verifyConfigs[row] = stepConfig;
            ApplyToolTokenMask(logits, row, stepConfig);
            if (row < (int)proposed.size()) AdvanceToolCallGrammar(stepConfig, proposed[row]);
        }
    }
    ApplyDraftDevice();
    int accepted = round.sampledAccepted, next = round.sampledNext;
    if (accepted < 0) {
        accepted = 0;
#ifdef USE_CUDA
        if (!greedy && selection.cudaLogits) {
            AssertInFastLLM(logits.dataDevice == DataDevice::CUDA && logits.dataType == FLOAT32 &&
                logits.dataDeviceIds == round.ProposalStorage().dataDeviceIds,
                "Naive CUDA verification logits are on the wrong device.");
            FastllmCudaSetDevice(logits.dataDeviceIds.at(0));
            const int rows = proposed.size() + 1;
            std::vector<float> temperatures(rows, config.temperature), topPs(rows, config.top_p);
            std::vector<int> topKs(rows, config.top_k), sampled(rows);
            std::function<void(const int *)> ready = [&](const int *deviceAccepted) {
                std::lock_guard<std::mutex> guard(historyMutex);
                TryCommitDraftContexts(capture,{rows},{rows},{&context},-1,deviceAccepted);
            };
            const bool fused = DraftDeviceVerification() && config.top_k >= vocab && round.maxAccepted >= int(proposed.size());
            auto consume = [](const int *counts, void *arg) { (*static_cast<std::function<void(const int *)> *>(arg))(counts); };
            AssertInFastLLM(fused ? FastllmCudaMtpRejectionSamplingWithConsumer((float *)logits.cudaData,
                round.ProposalData(), temperatures.data(), topKs.data(), topPs.data(),
                proposed.data(), sampled.data(), &accepted, 1, proposed.size(), vocab, consume, &ready) :
                FastllmCudaMtpRejectionSamplingTopKFirst((float *)logits.cudaData, round.ProposalData(),
                    temperatures.data(), topKs.data(), topPs.data(), proposed.data(), sampled.data(), &accepted, 1, proposed.size(), vocab),
                "Naive CUDA rejection sampling failed.");
            next = sampled[accepted];
        } else
#endif
        if (greedy) {
            // For point-mass p and q, standard rejection sampling reduces exactly
            // to matching argmax tokens and emitting the target argmax on rejection.
            Data top;
            const float *values;
            if (!selection.candidates.dims.empty()) values = (float *)selection.candidates.cpuData;
            else {
                TopK(logits, top, 1);
                top.ToDevice(DataDevice::CPU);
                values = (float *)top.cpuData;
            }
            while (accepted < (int)proposed.size() && proposed[accepted] == (int)values[accepted * 2])
                ++accepted;
            next = (int)values[accepted * 2];
        } else {
            LastTokensUnit samplingTokens = round.CopyHistory();
            auto targetDistribution = [&](int row) {
                if (!selection.candidates.dims.empty())
                    return SpeculativeTopKDistribution((float *)selection.candidates.cpuData +
                        (size_t)row * selection.count * 2, selection.count, vocab, config);
                return round.Distribution(logits, row, oldLength + row + 1, samplingTokens, verifyConfigs.empty() ? config : verifyConfigs[row]);
            };
            while (accepted < (int)proposed.size()) {
                auto p = targetDistribution(accepted);
                if (!AcceptSpeculativeToken(proposed[accepted], p, q[accepted], context.Uniform())) {
                    next = SampleSpeculativeResidual(p, q[accepted], context.Uniform());
                    break;
                }
                samplingTokens.Push(proposed[accepted++]);
            }
            if (next < 0) {
                auto p = targetDistribution(accepted);
                next = SampleSpeculativeDistribution(p, context.Uniform());
            }
        }
    }
    if (accepted > round.maxAccepted) {
        accepted = round.maxAccepted;
        next = proposed.at(accepted);
    }
    int committed = accepted + 1;
    const int nextAnchor = round.NextBackboneAnchor(accepted, next);
    if (!round.targetCommitted && !round.draftCommitted &&
        CommitSpeculativeCaches(capture, {committed}, {committed}, {&context}, {&kv}, {oldLength},
                                {nextAnchor}))
        round.targetCommitted = round.draftCommitted = true;
    if (!round.targetCommitted) CommitTargetCache(kv, oldLength, committed, capture.ringVerify);
    if (!round.draftCommitted) CommitDraftContext(capture, committed, context, kv, nextAnchor);
    return round.Publish(accepted, next);
}

// The scheduler owns the request configs and KV dictionary until collection.
struct NaiveN05FlashModel::SubmittedDraftBatch {
    std::vector<std::shared_ptr<DraftContext>> owners;
    std::vector<std::vector<std::pair<Data, Data>> *> caches;
    std::vector<std::unique_ptr<DraftRound>> rounds;
    std::deque<GenerationConfig> grammarConfigs;
    std::vector<int> selected, lengths, pending;
    TargetCapture capture;
    LogitsSelection selection;
    Data logits;
    bool inFlight = false, accepted = false;
    const std::vector<int> &devices;
    explicit SubmittedDraftBatch(const std::vector<int> &devices) : devices(devices) {}
    ~SubmittedDraftBatch() {
#ifdef USE_CUDA
        if (inFlight) {
            const int saved = FastllmCudaGetDevice();
            for (int device : devices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
            FastllmCudaSetDevice(saved);
        }
#endif
    }
};

std::vector<int> NaiveN05FlashModel::ForwardDraftBatch(int batch, const Data &inputIds,
        const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
        std::vector<std::pair<Data *, Data *>> &pastKeyValues,
        const std::vector<GenerationConfig> &configs, const LastTokensManager &lastTokens,
        std::vector<std::vector<float> *> *retLogits) {
    std::shared_ptr<SubmittedDraftBatch> ticket;
    auto result = SubmitDraftBatch(batch, inputIds, positionIds, seqLens, pastKeyValues,
                                   configs, lastTokens, retLogits, ticket);
    if (!ticket) return result;
    return ReceiveDraftBatch(ticket);
}

std::vector<int> NaiveN05FlashModel::ReceiveDraftBatch(const std::shared_ptr<SubmittedDraftBatch> &ticket) {
    // The target is in flight. Retire the preceding ticket and prepare PD arrivals
    // while the device executes; input descriptors remain immutable until collection.
    if (verifiedResultConsumer) {
#ifdef USE_CUDA
        // Sampling stays on the original producer, including rank zero's CUDA
        // stream and RNG. Only prior output and private PD receivers use the
        // other lane. Their unopened contexts own independent KV descriptors.
        const bool privatePD = IsPDDecode() && AttentionTPSize() == 1 && !HasPDResidentPrefixCache() &&
            draftTP && draftTP->dataParallel && !draftExperts && ticket->capture.packedRows.size() == ticket->rounds.size() &&
            std::all_of(ticket->rounds.begin(), ticket->rounds.end(), [](const auto &r) { return r->samplingRank >= 0; });
        if (privatePD) {
            static thread_local PersistentWorkerGroup publication;
            static const std::vector<int> lanes{0, 1};
            std::vector<std::exception_ptr> errors(2);
            std::vector<int> result;
            publication.RunWithCaller(lanes, [&](int lane) {
                if (lane) (*verifiedResultConsumer)();
                else result = CollectDraftBatch(*ticket);
            }, errors);
            for (const auto &error : errors) if (error) std::rethrow_exception(error);
            return result;
        } else
#endif
            (*verifiedResultConsumer)();
    }
    return CollectDraftBatch(*ticket);
}

std::vector<int> NaiveN05FlashModel::SubmitDraftBatch(int batch, const Data &inputIds,
        const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
        std::vector<std::pair<Data *, Data *>> &pastKeyValues,
        const std::vector<GenerationConfig> &configs, const LastTokensManager &lastTokens,
        std::vector<std::vector<float> *> *retLogits,
        std::shared_ptr<SubmittedDraftBatch> &ticket, const std::vector<ResponseContext *> *roster) {
    AssertInFastLLM(batch > 0 && (int)seqLens.size() == batch &&
        (int)configs.size() == batch && (int)positionIds.size() == batch &&
        (int)pastKeyValues.size() == batch * block_cnt &&
        std::all_of(seqLens.begin(), seqLens.end(), [](int n) { return n > 0; }),
        "DSpark batch expects complete nonempty request descriptors.");
    auto state = std::make_shared<SubmittedDraftBatch>(tpDevices);
    auto &caches = state->caches;
    auto &owners = state->owners;
    caches.resize(batch);
    owners.resize(batch);
    {
        std::lock_guard<std::mutex> guard(historyMutex);
        std::unordered_map<const Data *, decltype(draftContexts)::iterator> byFirstKey;
        if (!roster) {
            byFirstKey.reserve(draftContexts.size());
            for (auto it = draftContexts.begin(); it != draftContexts.end(); ++it)
                if (!it->first->empty()) byFirstKey.emplace(&it->first->front().first, it);
        }
        for (int i = 0; i < batch; ++i) {
            auto item = draftContexts.end();
            if (roster) item = draftContexts.find(&roster->at(i)->pastKeyValues);
            else {
                auto found = byFirstKey.find(pastKeyValues[i * block_cnt].first);
                if (found != byFirstKey.end()) item = found->second;
            }
            if (item == draftContexts.end()) continue;
            auto &entry = *item;
            caches[i] = const_cast<std::vector<std::pair<Data, Data>> *>(entry.first);
            if (!entry.second) entry.second = CreateDraftContext(entry.first->front().first.dataDeviceIds);
            owners[i] = entry.second;
        }
    }
    // A warm one-token PD/chunked-prefill tail is still prefill. Its target
    // intentionally omits logits, so it must never enter speculative decode.
    bool prefill = draftKVOnly || isIntermediateChunkedPrefill;
    for (int i = 0; i < batch; ++i) {
        AssertInFastLLM(caches[i] && owners[i] && positionIds[i],
                       "DSpark request has no registered draft context.");
        const auto &cache = *caches[i];
        const auto first = pastKeyValues.begin() + size_t(i) * block_cnt;
        // The private scheduler copies every layer from the same owner and
        // compacts complete rows. Other callers supply arbitrary layer lists.
        AssertInFastLLM(cache.size() == size_t(block_cnt) && (roster ?
            first->first == &cache.front().first && (first + block_cnt - 1)->second == &cache.back().second :
            std::equal(cache.begin(), cache.end(), first, [](const auto &layer, const auto &binding) {
                return binding.first == &layer.first && binding.second == &layer.second;
            })), "DSpark batch mixed request KV descriptors.");
        prefill |= configs[i].prefill_chunk_remaining >= 0 || seqLens[i] != 1 || owners[i]->committed == 0 || owners[i]->kv.empty();
    }
    if (prefill) {
        DrainContinuedVerification();
        // Preserve the scheduler's coalescing target while reusing KVMem's
        // existing bounded prefill workspace. All projections/MoE still batch
        // within each group; oversized single requests use the normal path.
        if (kvMemConfig.enabled && batch > 1 && inputIds.Count(0) > (size_t)GetChunkedPrefillSize()) {
            std::vector<int> tokens;
            int offset = 0;
            for (int first = 0; first < batch;) {
                int end = first + 1, count = seqLens[first];
                while (end < batch && count + seqLens[end] <= GetChunkedPrefillSize())
                    count += seqLens[end++];
                Data input;
                Split(inputIds, 1, offset, offset + count, input);
                std::vector<Data *> positions(positionIds.begin() + first, positionIds.begin() + end);
                std::vector<int> lengths(seqLens.begin() + first, seqLens.begin() + end);
                std::vector<GenerationConfig> groupConfigs(configs.begin() + first, configs.begin() + end);
                std::vector<std::pair<Data *, Data *>> groupKV(pastKeyValues.begin() + first * block_cnt,
                    pastKeyValues.begin() + end * block_cnt);
                LastTokensManager history;
                std::vector<std::vector<float> *> outputs;
                for (int i = first; i < end; ++i) {
                    history.units.push_back(i < (int)lastTokens.units.size()
                        ? lastTokens.units[i] : LastTokensUnit(configs[i].last_n));
                    outputs.push_back(retLogits && i < (int)retLogits->size() ? (*retLogits)[i] : nullptr);
                }
                auto result = ForwardDraftBatch(end - first, input, positions, lengths, groupKV,
                    groupConfigs, history, retLogits ? &outputs : nullptr);
                tokens.insert(tokens.end(), result.begin(), result.end());
                offset += count; first = end;
            }
            return tokens;
        }

        if (batch == 1) {
            LastTokensManager history;
            history.units.push_back(lastTokens.units.empty()
                ? LastTokensUnit(configs[0].last_n) : lastTokens.units[0]);
            return {ForwardDraft(inputIds, *positionIds[0], *caches[0], configs[0],
                history, retLogits && !retLogits->empty() ? (*retLogits)[0] : nullptr)};
        }
        // A one-token cold prompt is also prefill. The scheduler separates
        // phases; direct callers with queued speculative output retain the
        // ordinary per-request path instead of overwriting pending state.
        if (tpDevices.size() <= 1 || std::any_of(owners.begin(), owners.end(),
                [](const auto &owner) { return !owner->pending.empty(); })) {
            std::vector<int> tokens(batch);
            int offset = 0;
            for (int i = 0; i < batch; offset += seqLens[i++]) {
                Data input;
                Split(inputIds, 1, offset, offset + seqLens[i], input);
                LastTokensManager history;
                history.units.push_back(i < (int)lastTokens.units.size()
                    ? lastTokens.units[i] : LastTokensUnit(configs[i].last_n));
                tokens[i] = ForwardDraft(input, *positionIds[i], *caches[i], configs[i], history,
                    retLogits && i < (int)retLogits->size() ? (*retLogits)[i] : nullptr);
            }
            return tokens;
        }
        TargetCapture capture;
        capture.borrowOutputs = true;
        capture.collectHidden = false;
        capture.tailRows.resize(batch);
        std::vector<bool> collect(batch);
#ifdef USE_CUDA
        bool canDirectOwner = draftTP && draftContextStorage && saveHistoryChat &&
            prefixPool && prefixPool->draftSlotBytes && !GetLowMemMode() &&
            draftTP->devices == tpDevices && !draftTargetLayers.empty() &&
            weight.weight.count("dspark.fc.weight") && weight.weight.count("dspark.hidden_norm.weight") &&
            weight["dspark.fc.weight"].IsTensorParallelReplicated() &&
            weight["dspark.hidden_norm.weight"].IsTensorParallelReplicated() &&
            weight["dspark.fc.weight"].dataType == BFLOAT16;
#else
        constexpr bool canDirectOwner = false;
#endif
        const int directKeep = draftWindow + GetPageLen() - 1;
        for (int i = 0; i < batch; ++i) {
            const auto &key = caches[i]->front().first;
            const int past = key.dims.empty() ? 0 : key.dims[1];
            AssertInFastLLM(owners[i]->committed == past, "Naive target/draft cache length mismatch.");
            collect[i] = NeedsDraftPrefillHidden(key, past + seqLens[i], configs[i].input_token_length);
            capture.collectHidden |= collect[i];
            if (collect[i]) {
                capture.tailRows[i] = std::min(seqLens[i], directKeep);
#ifdef USE_CUDA
                const auto &ctx = *owners[i];
                if (canDirectOwner && (ctx.deviceRank < 0 || size_t(ctx.deviceRank) >= tpDevices.size() ||
                    !ctx.workspace || ctx.kv.size() != size_t(draftLayers) ||
                    ctx.workspace->prefixStorage.dataDeviceIds != std::vector<int>{tpDevices.front()} ||
                    !ctx.workspace->prefixStorage.cudaData ||
                    ctx.workspace->prefixStorage.expansionBytes < size_t(directKeep) * size_t(embed_dim) * sizeof(uint16_t) ||
                    ctx.workspace->prefixStorage.dataType != BFLOAT16))
                    canDirectOwner = false;
#endif
            }
        }
        if (canDirectOwner && capture.collectHidden) {
            capture.tailDevices.assign(batch, -1);
            for (int i = 0; i < batch; ++i)
                if (collect[i]) capture.tailDevices[i] = owners[i]->deviceRank;
        }
        auto tokens = ForwardTargetBatch(batch, inputIds, {}, positionIds, seqLens,
            pastKeyValues, configs, lastTokens, retLogits, &capture);
        // Keep single-token continuation semantics and bound per-owner scratch space.
        std::vector<bool> committed(batch, false);
        const int keep = draftWindow + GetPageLen() - 1;
        for (int first = 0; first < batch;) {
            std::vector<int> rankRows(tpDevices.size(), 0);
            std::vector<bool> ownerRows(batch, false);
            bool hasShort = false, hasLong = false;
            int end = first;
            for (; end < batch; ++end) {
                if (!collect[end] || seqLens[end] <= 1) continue;
                const int rank = owners[end]->deviceRank;
                if (rank < 0 || size_t(rank) >= rankRows.size()) continue;
                const int take = std::min(keep, seqLens[end]);
                if (rankRows[rank] && rankRows[rank] + take > 4096) break;
                rankRows[rank] += take;
                ownerRows[end] = true;
                hasShort |= seqLens[end] < keep;
                hasLong |= seqLens[end] >= keep;
            }
            bool done = (hasShort || hasLong) && CommitPrefillDraftOwners(capture, seqLens, ownerRows, owners);
            if (!done && hasShort && hasLong) {
                for (int i = first; i < end; ++i) ownerRows[i] = ownerRows[i] && seqLens[i] >= keep;
                done = CommitPrefillDraftOwners(capture, seqLens, ownerRows, owners);
            }
            if (done) for (int i = first; i < end; ++i) committed[i] = ownerRows[i];
            first = end;
        }
        int offset = 0;
        for (int i = 0; i < batch; offset += seqLens[i++]) {
            if (committed[i]) continue;
            if (!collect[i]) {
                owners[i]->committed += seqLens[i];
                ClearDraftPrefixHidden(owners[i]->prefixHidden);
                continue;
            }
            // Reuse the bounded single-request commit, including normalized
            // prefix checkpoints and the generic draft projection fallback.
            // Views borrow this prefill's features until all commits finish.
            TargetCapture features;
            for (int layer : draftTargetLayers) {
                auto &view = features.hidden[layer];
                if (capture.ownerHidden.empty()) {
                    const Data &source = capture.hidden.at(layer);
                    view.FakeFrom(source, size_t(offset) * embed_dim * source.unitSize);
                    view.Resize({1, seqLens[i], embed_dim});
                }
#ifdef USE_CUDA
                else {
                    // Generic commit consumes only the bounded tail. Restore its root layout
                    // if this request could not use the batched owner path.
                    const int rank = owners[i]->deviceRank, rows = capture.tailRows[i];
                    const Data &source = capture.ownerHidden.at(rank).at(layer);
                    view.dataType = BFLOAT16; view.UpdateUnitSize();
                    view.Resize({1, seqLens[i], embed_dim});
                    view.ToDevice(CUDA, {tpDevices.front()}, false); view.Allocate(false);
                    const size_t pitch = size_t(embed_dim) * sizeof(uint16_t);
                    FastllmCudaCopyOrderedPeer(tpDevices.front(),
                        (uint8_t *)view.cudaData + size_t(seqLens[i] - rows) * pitch, tpDevices[rank],
                        static_cast<uint8_t *>(source.cudaData) + size_t(capture.ownerTailOffset[i]) * pitch, size_t(rows) * pitch);
                }
#endif
            }
            if (i < (int)capture.prefixes.size()) features.prefixes = {capture.prefixes[i]};
            CommitDraftContext(features, seqLens[i], *owners[i], *caches[i]);
        }
        return tokens;
    }
    Data downloaded;
    if (inputIds.dataDevice != DataDevice::CPU) {
        downloaded.CopyFrom(inputIds);
        downloaded.ToDevice(DataDevice::CPU);
    }
    const auto &ids = inputIds.dataDevice == DataDevice::CPU ? inputIds : downloaded;
    AssertInFastLLM(ids.dataType == FLOAT32 && ids.Count(0) == (size_t)batch,
                   "DSpark batch token count mismatch.");
    std::vector<int> anchors(batch), result(batch);
    for (int i = 0; i < batch; ++i) {
        anchors[i] = (int)((float *)ids.cpuData)[i];
        if (!owners[i]->pending.empty())
            AssertInFastLLM(anchors[i] == owners[i]->pending.front().first,
                           "DSpark batch output queue is out of sync.");
    }
    auto history = [&](int i) {
        return i < (int)lastTokens.units.size() ? lastTokens.units[i] : LastTokensUnit(configs[i].last_n);
    };
    auto single = [&](int i) {
        Data input(FLOAT32, {1, 1}, {(float)anchors[i]});
        LastTokensManager tokens;
        tokens.units.push_back(history(i));
        if (configs[i].tool_call_grammar && !configs[i].tool_call_token_mask) {
            auto cfg = configs[i];
            PrepareToolCallConstraint(cfg);
            return ForwardDraft(input, *positionIds[i], *caches[i], cfg, tokens,
                retLogits && i < (int)retLogits->size() ? (*retLogits)[i] : nullptr, false);
        }
        return ForwardDraft(input, *positionIds[i], *caches[i], configs[i], tokens,
            retLogits && i < (int)retLogits->size() ? (*retLogits)[i] : nullptr, false);
    };
    const bool needRound = std::any_of(owners.begin(), owners.end(),
        [](const auto &owner) { return owner->pending.empty(); });
    auto &selected = state->selected;
    std::vector<int> limits, acceptedCaps;
    const bool padOutputTails = verifiedResultConsumer && IsPDDecode() &&
        !saveHistoryChat && !HasPDResidentPrefixCache();
    // Requests drain one token per scheduler turn but accept different amounts
    // per round. Allow one batch worth of bounded lookahead to absorb that
    // skew, while retaining the existing two-round limit for small batches.
    if (needRound && adaptiveDraft) SelectDraftWidth(batch);
    const size_t pendingLimit = (size_t)draftTokens * std::max(2, batch);
    if (needRound && tpDevices.size() > 1 && draftConfidenceThreshold == 0) {
        for (int i = 0; i < batch; ++i) {
            const auto &config = configs[i];
            const auto &context = *owners[i];
            bool terminal = std::any_of(context.pending.begin(), context.pending.end(), [&](const auto &item) {
                return item.second == eos_token_id || eos_token_ids.count(item.second) ||
                    config.stop_token_ids.count(item.second);
            });
            // Bound lookahead before queued tokens are emitted. A grammar owns
            // immutable transitions, so only its request-local cursor advances.
            if (!context.committed || context.kv.empty() || terminal ||
                context.pending.size() > pendingLimit ||
                config.output_logits ||
                (!config.tool_call_grammar && (config.tool_call_token_mask ||
                    config.tool_call_name_constraint_enabled ||
                    config.tool_call_parameter_name_constraint_enabled ||
                    config.tool_call_content_sampling_enabled)) ||
                (!DraftIsGreedy(config) && !SupportsCudaRejectionSampling(config))) continue;
            int limit = std::min(draftTokens, max_positions - context.committed - 1);
            if (config.output_token_limit > 0)
                limit = std::min(limit, config.output_token_limit -
                    (context.committed - config.input_token_length) - 1);
            int physical = limit;
            // Keep a near-terminal PD row in the single combined target graph.
            // Its output budget clips the accepted prefix before both KV writes.
            if (padOutputTails && !DraftIsGreedy(config) && config.output_token_limit > 0 && limit >= 0 && context.pending.empty() &&
                max_positions - context.committed - 1 >= draftTokens)
                physical = draftTokens;
            if (physical > 0) {
                selected.push_back(i); limits.push_back(physical); acceptedCaps.push_back(limit);
            }
        }
    }
    if (selected.empty() || (selected.size() == 1 && !CanRunSingleOwnerProposal())) {
        DrainContinuedVerification();
        for (int i = 0; i < batch; ++i) result[i] = single(i);
        return result;
    }
    auto &rounds = state->rounds;
    rounds.reserve(selected.size());
#ifdef USE_CUDA
    const bool deferIds = attentionDP > 1 && tpServingState && !GetLowMemMode() &&
        draftTP && draftTP->dataParallel && draftTP->devices == tpDevices;
#endif
    // Only grammar cursors advance privately. Other rounds borrow the caller's config.
    auto &grammarConfigs = state->grammarConfigs;
    const bool fullBatch = selected.size() == size_t(batch);
    auto &pending = state->pending;
    auto &lengths = state->lengths;
    std::vector<float> verifyIds, verifyPositions;
    verifyIds.reserve(selected.size() * size_t(draftTokens + 1));
    verifyPositions.reserve(selected.size() * size_t(draftTokens + 1));
    pending.reserve(selected.size());
    std::vector<GenerationConfig> verifyConfigs;
    std::vector<std::pair<Data *, Data *>> verifyCaches;
    if (!fullBatch) {
        verifyConfigs.reserve(selected.size());
        verifyCaches.reserve(selected.size() * block_cnt);
    }
    for (size_t row = 0; row < selected.size(); ++row) {
        const int i = selected[row];
        auto &context = *owners[i];
        const GenerationConfig *config = &configs[i];
        if (config->tool_call_grammar && (!verifiedResultConsumer || !context.pending.empty())) {
            auto &cursor = grammarConfigs.emplace_back(*config);
            for (const auto &item : context.pending) AdvanceToolCallGrammar(cursor, item.second);
            PrepareToolCallConstraint(cursor);
            config = &cursor;
        }
        int anchor = context.pending.empty() ? anchors[i] : context.pending.back().second;
        rounds.emplace_back(new DraftRound(*this, context, *config, anchor, limits[row]));
        rounds.back()->maxAccepted = acceptedCaps[row];
#ifdef USE_CUDA
        rounds.back()->deferIds = deferIds;
#endif
        if (config->NeedsTokenHistory()) {
            auto &tokens = rounds.back()->lastTokens.emplace(history(i));
            for (const auto &item : context.pending) tokens.Push(item.second);
        }
    }
    const int verifyRows = draftTokens + 1;
    const bool fullVerificationBudget = std::all_of(limits.begin(), limits.end(), [&](int n) { return n == draftTokens; });
    auto &capture = state->capture;
    auto &selection = state->selection;
    selection.cudaLogits = true;
    capture.verifying = capture.borrowOutputs = true;
    capture.selection = &selection;
#ifdef USE_CUDA
    if (fullBatch && verifiedResultConsumer &&
        AdoptContinuedVerification(rounds, caches, capture)) {
        state->inFlight = true;
        lengths.assign(rounds.size(), verifyRows);
        pending.assign(rounds.size(), 0);
        ticket = std::move(state);
        return {};
    }
    DrainContinuedVerification();
#endif
    Data earlyLogits;
    bool earlyVerified = false;
    if (DraftDeviceVerification() && !preparingGraphs && fullVerificationBudget && HasVerificationGraph(selected.size(),verifyRows)) {
        rounds.front()->earlyCapture = &capture;
        rounds.front()->enqueueVerification = [&](const std::vector<TargetCapture::DraftInput> &inputs,
                                                  const std::function<void()> &prepare) {
            capture.deferOutputWait = true; capture.draftInputs = inputs;
            capture.prepareDraft=prepare; capture.draftFused=inputs.front().fused;
            std::vector<float> ids, positions;
            std::vector<std::pair<Data *,Data *>> keys;
            std::vector<GenerationConfig> configs;
            std::vector<int> lengths(selected.size(),verifyRows);
            for (size_t row = 0; row < selected.size(); ++row) {
                for (int j = 0; j < verifyRows; ++j) {
                    ids.push_back(rounds[row]->anchor); positions.push_back(rounds[row]->oldLength+j);
                }
                configs.push_back(rounds[row]->config);
                for (auto &pair : *caches[selected[row]]) keys.emplace_back(&pair.first,&pair.second);
            }
            Data input(FLOAT32,{1,(int)ids.size()},ids), pos(FLOAT32,{1,(int)positions.size()},positions);
            TargetBatch batch{keys,configs,lengths,block_cnt};
            std::vector<std::pair<Data,Data>> unused;
            Data output = RunDraftTarget(input,pos,unused,configs.front(),capture,&batch);
            earlyLogits.FakeFrom(output,0); earlyLogits.Resize(output.dims);
            earlyVerified = true;
        };
    }
    Data headLogits;
    // Positions and KV ownership depend only on committed lengths. Stage them
    // on the caller while the draft workers finish their device submissions.
    auto preparePositions = [&](const std::vector<int> &widths) {
        verifyPositions.clear();
        for (size_t row = 0; row < selected.size(); ++row) {
            const int start = owners[selected[row]]->committed;
            for (int j = 0; j < widths[row]; ++j) verifyPositions.push_back(float(start + j));
        }
    };
    auto prepareVerify = [&] {
        lengths.reserve(selected.size());
        for (int n : limits) lengths.push_back(n + 1);
        preparePositions(lengths);
        if (!fullBatch) for (int i : selected) {
            verifyConfigs.push_back(configs[i]);
            auto first = pastKeyValues.begin() + size_t(i) * block_cnt;
            verifyCaches.insert(verifyCaches.end(), first, first + block_cnt);
        }
    };
    const bool preparedBatch = PrepareDraftBatch(rounds, headLogits, 0, nullptr, prepareVerify);
    if (lengths.empty()) prepareVerify();
    bool changedWidths = false;
    size_t headOffset = 0;
    for (size_t row = 0; row < selected.size(); ++row) {
        const int i = selected[row];
        auto &context = *owners[i];
        auto &round = *rounds[row];
        if (!preparedBatch) {
            Data head;
            if (!headLogits.dims.empty()) {
                head.dataType = headLogits.dataType;
                head.Resize({1, limits[row], headLogits.dims.back()});
                head.FakeFrom(headLogits, headOffset);
                headOffset += head.GetBytes();
            }
            PrepareDraftRound(round, head.dims.empty() ? nullptr : &head);
        }
        // Keep full per-row logits for each request's own rejection sampler.
        round.selection.count = 0;
        round.selection.cudaSampling = false;
        round.selection.cudaLogits = true;
        pending.push_back(context.pending.size());
        const int width = int(round.proposed.size()) + 1;
        changedWidths |= lengths[row] != width;
        lengths[row] = width;
        verifyIds.push_back((float)round.anchor);
        for (int token : round.proposed) verifyIds.push_back((float)token);
    }
    if (changedWidths) preparePositions(lengths);
    Data input(FLOAT32, {1, (int)verifyIds.size()}, verifyIds);
    Data positions(FLOAT32, {1, (int)verifyPositions.size()}, verifyPositions);
    // Selection preserves scheduler order. Full batches can borrow the validated
    // descriptors for this forward, including after requests have changed slots.
    TargetBatch requests{fullBatch ? pastKeyValues : verifyCaches,
                         fullBatch ? configs : verifyConfigs, lengths, block_cnt};
#ifdef USE_CUDA
    DraftVerifyInput proposals;
    proposals.rows.reserve(rounds.size());
    proposals.strides.reserve(rounds.size());
    bool materialized = false;
    for (const auto &round : rounds) {
        if (round->proposalRow < 0) continue;
        const auto &p = round->proposalOwner->sampling;
        // Each sampling owner records one event for its whole group.
        if (round->proposalRow == 0) proposals.ready.push_back(round->proposalOwner->done);
        proposals.rows.push_back((const float *)p.ids.cudaData + round->proposalRow);
        proposals.strides.push_back(p.rows);
    }
    if (!proposals.ready.empty()) {
        proposals.materialize = [&] {
            if (materialized) return;
            for (const auto &r : rounds)
                if (r->proposalRow == 0) FastllmCudaEventSynchronize(r->proposalOwner->sampling.idsReady);
            size_t offset = 0;
            auto *ids = (float *)input.cpuData;
            for (auto &r : rounds) {
                if (r->proposalRow >= 0) {
                    const auto &p = r->proposalOwner->sampling;
                    for (size_t step = 0; step < r->proposed.size(); ++step) {
                        const float id = p.hostIds[step * p.rows + r->proposalRow];
                        r->proposed[step] = CheckedDraftToken(id, r->vocab);
                        ids[offset + 1 + step] = id;
                    }
                }
                offset += r->proposed.size() + 1;
            }
            materialized = true;
        };
        // Draft DP established peer access for this device domain. Target DP
        // consumes global scheduler order even when owners are interleaved.
        if (proposals.rows.size() != rounds.size()) proposals.rows.clear();
        if (verifiedResultConsumer && proposals.rows.size() == rounds.size()) {
            proposals.continuationRows.reserve(rounds.size());
            proposals.promptPositions.reserve(rounds.size());
            std::set<void *> ready;
            for (size_t i = 0; i < rounds.size(); ++i) {
                const auto &r = *rounds[i];
                const auto &saved = r.context.verifyContinuation;
                const auto &key = caches[selected[i]]->front().first;
                const bool valid = saved.deviceRow && saved.round == r.context.rounds &&
                    saved.position == r.oldLength && saved.anchor == r.anchor &&
                    key.kvStorageOwner && saved.lease.lock() == key.kvStorageOwner;
                proposals.continuationRows.push_back(valid ? saved.deviceRow : nullptr);
                proposals.promptPositions.push_back(r.oldLength);
                if (valid) ready.insert(saved.ready);
            }
            proposals.ready.insert(proposals.ready.end(), ready.begin(), ready.end());
        }
        requests.proposals = &proposals;
    }
#endif
    capture.consumePacked = true;
#ifdef USE_CUDA
    if (attentionDP > 1 && std::all_of(rounds.begin(), rounds.end(),
            [](const auto &r) { return r->samplingRank >= 0; })) {
        capture.logitsDestinations.reserve(rounds.size());
        for (auto &round : rounds) capture.logitsDestinations.push_back(round->targetLogits);
        const int vocab = weight["lm_head.weight"].dims[0];
        if (!earlyVerified && vocab >= 16384 && (vocab & 7) == 0) {
            std::vector<int> perRank(tpDevices.size(), 0);
            for (const auto &r : rounds)
                if (r->samplingRank >= 0 && r->samplingRank < int(perRank.size()))
                    ++perRank[r->samplingRank];
            const int smallLimit = (FastllmCudaRuntimeArch() == 103 && verifiedResultConsumer && DeviceContinuationEnabled())
                ? 0 : kFastllmMtpSmallRejectionMaxBatch;
            const bool noSmallOwner = std::all_of(perRank.begin(), perRank.end(), [&](int n) {
                return n == 0 || n > smallLimit;
            });
            capture.rawBf16Logits = noSmallOwner && std::all_of(rounds.begin(), rounds.end(), [&](const auto &r) {
                return !r->greedy && !r->config.tool_call_grammar &&
                       (r->config.top_k <= 0 || r->config.top_k >= vocab);
            });
        }
    }
    if (!earlyVerified && requests.proposals && CanShardDraftHead() &&
        capture.logitsDestinations.size() == rounds.size() && proposals.rows.size() == rounds.size()) {
        proposals.logitsReady.resize(tpDevices.size(), nullptr);
        for (const auto &round : rounds) {
            const int rank = round->samplingRank;
            auto *event = draftSamplingRanks.at(rank)->verifyLogitsReady;
            const auto &devIds = round->targetLogits->dataDeviceIds;
            if (!event || devIds.size() != 1 || devIds[0] != tpDevices.at(rank)) {
                proposals.logitsReady.clear();
                break;
            }
            proposals.logitsReady[rank] = event;
        }
    }
    state->inFlight = !proposals.logitsReady.empty() || earlyVerified;
#endif
    std::vector<std::pair<Data, Data>> unused;
    auto &logits = state->logits;
    if (earlyVerified) {
        JoinDraftVerification(capture);
        logits.FakeFrom(earlyLogits, 0); logits.Resize(earlyLogits.dims);
    } else {
        logits = RunDraftTarget(input, positions, unused, requests.configs.front(), capture, &requests);
    }
    if (requests.proposals) requests.proposals->materialize();
    // Target submission consumed all temporary input descriptors. Only the
    // captured outputs, owners, config cursors and proposal values cross this boundary.
    capture.prepareDraft = {};
    for (auto &round : rounds) {
        round->earlyCapture = nullptr;
        round->enqueueVerification = {};
    }
    if (fullBatch) {
        ticket = std::move(state);
        return {};
    }
    if (verifiedResultConsumer) (*verifiedResultConsumer)();
    result = CollectDraftBatch(*state);
    for (int i = 0; i < batch; ++i) if (result[i] < 0) result[i] = single(i);
    return result;
}

void NaiveN05FlashModel::AcceptSubmittedDraftBatch(SubmittedDraftBatch &state) {
    auto &rounds = state.rounds;
    auto &capture = state.capture;
    auto &lengths = state.lengths;
    auto &caches = state.caches;
    auto &selected = state.selected;
    const bool fullBatch = selected.size() == state.owners.size();
#ifdef USE_CUDA
    // The sampler checks the entire local group before submitting its commit graph.
    if (fullBatch && capture.packedRows.size() == rounds.size()) {
        int minOwnerRows = INT_MAX;
        for (size_t i = 0; i < rounds.size(); ++i) {
            const auto &f = capture.packedRows[i];
            if (f.targetCommit && f.targetRows > 0) minOwnerRows = std::min(minOwnerRows, f.targetRows);
        }
        const bool allOwnersBatched = minOwnerRows >= 1 && minOwnerRows != INT_MAX;
        for (size_t i = 0; i < rounds.size(); ++i) {
            const auto &feature = capture.packedRows[i];
            auto &r = *rounds[i];
            if (!r.greedy && r.samplingRank >= 0 && r.samplingRank == r.context.deviceRank &&
                feature.data && ((feature.targetCommit && (allOwnersBatched || feature.targetRows > kFastllmMtpSmallRejectionMaxBatch)) ||
                    (verifiedResultConsumer && !feature.targetCommit)) &&
                r.oldLength == r.context.committed && feature.device == tpDevices.at(r.samplingRank)) {
                r.feature = feature;
                r.bodyOwnerKey = caches[selected[i]];
                const auto &key = r.bodyOwnerKey->front().first;
                if (activeWindowSlots && key.kvStorageOwner && attentionDP == int(tpDevices.size())) {
                    const auto lease = std::static_pointer_cast<WindowLease>(key.kvStorageOwner);
                    if (lease->slots == activeWindowSlots && lease->id >= 0 && lease->id % attentionDP == r.samplingRank)
                        r.continuationSlot = lease->id / attentionDP;
                }
            }
        }
    }
    if (capture.packedRows.size() == rounds.size() && draftContextStorage && draftTP && draftTP->dataParallel &&
        weight["dspark.fc.weight"].IsTensorParallelReplicated() && weight["dspark.hidden_norm.weight"].IsTensorParallelReplicated()) {
        for (size_t i = 0; i < rounds.size(); ++i) {
            auto &r = *rounds[i];
            const auto &feature = capture.packedRows[i];
            if (r.singleOwnerBody && feature.data && r.samplingRank >= 0 && r.samplingRank == r.context.deviceRank &&
                feature.device == draftTP->devices.at(r.samplingRank) && lengths[i] < draftWindow) {
                r.feature = feature;
                r.ownerCommitKV = caches[selected[i]];
            }
        }
    }
#endif
    PrepareDraftAcceptance(rounds, state.logits, &lengths, &capture);
#ifdef USE_CUDA
    state.inFlight = false;
#endif
    state.accepted = true;
}

std::vector<int> NaiveN05FlashModel::CollectDraftBatch(SubmittedDraftBatch &state) {
    auto &rounds = state.rounds;
    auto &capture = state.capture;
    auto &lengths = state.lengths;
    auto &owners = state.owners;
    auto &caches = state.caches;
    auto &selected = state.selected;
    auto &logits = state.logits;
    const auto &pending = state.pending;
    std::vector<int> result(owners.size(), -1);
    const int vocab = rounds.front()->vocab;
    int offset = 0;
    DraftContextFence contextFence{*this};
    if (!state.accepted) AcceptSubmittedDraftBatch(state);
    const bool singlePacked = rounds.size() == 1 && capture.packedRows.size() == 1;
    if (std::all_of(rounds.begin(), rounds.end(), [](const auto &r) { return r->sampledAccepted >= 0; })) {
        std::vector<int> past, counts;
        std::vector<char> written;
        std::vector<std::vector<std::pair<Data, Data>> *> commitCaches;
        past.reserve(selected.size()); counts.reserve(selected.size());
        written.reserve(selected.size()); commitCaches.reserve(selected.size());
        for (size_t row = 0; row < selected.size(); ++row) {
            past.push_back(rounds[row]->oldLength); counts.push_back(rounds[row]->sampledAccepted + 1);
            commitCaches.push_back(caches[selected[row]]);
            written.push_back(rounds[row]->targetPayloadWritten);
        }
        std::vector<DraftContext *> draftContexts;
        std::vector<int> nextAnchors;
        if (DraftDeviceVerification()) {
            draftContexts.reserve(rounds.size());
            nextAnchors.reserve(rounds.size());
            for (auto &round : rounds) {
            draftContexts.push_back(&round->context);
            nextAnchors.push_back(round->NextBackboneAnchor(round->sampledAccepted, round->sampledNext));
            }
        }
        if (!draftContexts.empty() && CommitSpeculativeCaches(capture, lengths, counts, draftContexts, commitCaches, past, nextAnchors)) {
            for (auto &round : rounds) { round->targetCommitted = true; round->draftCommitted = true; }
        } else {
            // Target ring bookkeeping and the next draft backbone consume disjoint caches.
            // Submit the owner body while the packed features still belong to this replay.
            if (singlePacked && rounds.front()->singleOwnerBody && !rounds.front()->draftCommitted) {
                auto &round = *rounds.front();
                CommitDraftContext(capture, counts.front(), round.context, *commitCaches.front(),
                    round.NextBackboneAnchor(round.sampledAccepted, round.sampledNext));
                round.draftCommitted = true;
            }
            std::vector<DraftContext *> contexts;
            for (auto &round : rounds)
                if (!round->draftCommitted) contexts.push_back(&round->context);
            const int nextAnchor = rounds.size()==1 ? rounds[0]->NextBackboneAnchor(rounds[0]->sampledAccepted,rounds[0]->sampledNext) : -1;
            bool targetCommitted = false;
            auto commitTarget = [&] {
                CommitTargetCaches(commitCaches, past, counts, capture.ringVerify, &written);
                targetCommitted = true;
                for (auto &round : rounds) round->targetCommitted = true;
            };
            if (singlePacked || contexts.size() != rounds.size()) commitTarget();
            if (contexts.size() == rounds.size() &&
                CommitDraftContexts(capture, lengths, counts, contexts, nextAnchor, -1,
                    singlePacked ? std::function<void()>{} : std::function<void()>{commitTarget})) {
                for (auto &round : rounds) round->draftCommitted = true;
            }
            if (!targetCommitted) commitTarget();
        }
    }
    if (!singlePacked && std::any_of(rounds.begin(), rounds.end(), [](const auto &r) { return !r->draftCommitted; }))
        UnpackDraftFeatures(capture, lengths);
    for (size_t row = 0; row < selected.size(); ++row) {
        const int i = selected[row], count = lengths[row];
        auto &context = *owners[i];
        auto &round = *rounds[row];
        int token;
        if (round.sampledAccepted >= 0 && round.targetCommitted && round.draftCommitted) {
            token = round.Publish(round.sampledAccepted, round.sampledNext);
#ifdef USE_CUDA
            if (round.submittedBody && !round.recoveredAnchor) {
                const auto &worker = *draftBatchStorage->tpRanks.at(round.samplingRank);
                context.verifyContinuation = {
                    static_cast<const int *>(worker.continuation.cudaData) + 2 * round.continuationSlot,
                    round.continuationReady, caches[i]->front().first.kvStorageOwner,
                    context.rounds, round.sampledNext, context.committed};
            }
#endif
        } else {
            Data rows(FLOAT32, {count, vocab});
            if (rounds[row]->samplingRank >= 0) rows.FakeFrom(*rounds[row]->targetLogits, 0);
            else rows.FakeFrom(logits, (size_t)offset * vocab * sizeof(float));
            TargetCapture features;
            features.verifying = true;
            features.ringVerify = capture.ringVerify;
            if (singlePacked) features.packedRows = capture.packedRows;
            else if (!rounds[row]->draftCommitted) for (int layer : draftTargetLayers)
                Split(capture.hidden.at(layer), 1, offset, offset + count, features.hidden[layer]);
            token = FinishDraftRound(*rounds[row], rows, features, *caches[i]);
        }
        if (pending[row]) {
            // Bridge the old queue's final token to the freshly prepared block.
            context.pending.insert(context.pending.begin() + pending[row],
                                   {rounds[row]->anchor, token});
            token = context.pending.front().second;
            context.pending.pop_front();
        }
        result[i] = token;
        offset += count;
    }
    if (adaptiveDraft && (++adaptiveRound % 128 == 0 || adaptiveRound == 1)) {
        int emitted = 0;
        for (const auto &r : rounds) emitted += r->context.committed - r->oldLength;
        const auto wallMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        printf("[DSpark round] unix_ms=%lld round=%llu width=%d batch=%zu verify_rows=%d emitted=%d\n",
               (long long)wallMs, (unsigned long long)adaptiveRound, draftTokens, rounds.size(), offset, emitted);
    }
    return result;
}

bool NaiveN05FlashModel::TakeVerifiedSuffixes(const std::vector<ResponseContext *> &contexts,
        const std::vector<int> &first, int totalLimit, std::vector<std::vector<int>> &suffixes) {
    if (!draftEnabled || first.size() != contexts.size()) return false;
    suffixes.resize(contexts.size());
    std::lock_guard<std::mutex> guard(historyMutex);
    for (size_t row = 0; row < contexts.size(); ++row) {
        auto &block = suffixes[row];
        block.clear();
        const auto &ctx = *contexts[row];
        if (ctx.generationConfig.output_logits || ctx.isEnding) continue;
        auto owner = draftContexts.find(&ctx.pastKeyValues);
        if (owner == draftContexts.end() || !owner->second) continue;
        auto &pending = owner->second->pending;
        int budget = (totalLimit > 0 ? std::min(totalLimit, max_positions) : max_positions)
                     - (int)ctx.allTokens.size() - 1;
        const auto &config = ctx.generationConfig;
        if (config.output_token_limit > 0)
            budget = std::min(budget, config.output_token_limit - ctx.curTokens - 1);
        int previous = first[row];
        while (!pending.empty() && budget-- > 0 && previous != eos_token_id &&
               !eos_token_ids.count(previous) && !config.stop_token_ids.count(previous)) {
            AssertInFastLLM(pending.front().first == previous, "DSpark published token chain is out of sync.");
            previous = pending.front().second;
            block.push_back(previous);
            pending.pop_front();
        }
    }
    return true;
}

bool NaiveN05FlashModel::PopPendingResponseToken(ResponseContext *response,
        int previousToken, int &token) {
    if (!draftEnabled || !response || response->generationConfig.output_logits) return false;
    std::lock_guard<std::mutex> guard(historyMutex);
    auto it = draftContexts.find(&response->pastKeyValues);
    if (it == draftContexts.end() || !it->second || it->second->pending.empty()) return false;
    auto &pending = it->second->pending;
    AssertInFastLLM(pending.front().first == previousToken,
                   "DSpark published token chain is out of sync.");
    token = pending.front().second;
    pending.pop_front();
    return true;
}

int NaiveN05FlashModel::ForwardDraft(
        const Data &inputIds, const Data &positions, std::vector<std::pair<Data, Data>> &kv,
        const GenerationConfig &config, const LastTokensManager &lastTokens,
        std::vector<float> *retLogits, bool allowOwnerProposal) {
    std::shared_ptr<DraftContext> owner;
    {
        std::lock_guard<std::mutex> guard(historyMutex);
        auto &entry = draftContexts[&kv];
        if (!entry) entry = kv.empty() ? CreateDraftContext() : CreateDraftContext(kv.front().first.dataDeviceIds);
        owner = entry;
    }
    auto &context = *owner;
    Data ids;
    ids.CopyFrom(inputIds);
    ids.ToDevice(DataDevice::CPU);
    const int anchor = (int)((float *)ids.cpuData)[0];
    if (isIntermediateChunkedPrefill && !context.pending.empty())
        throw std::logic_error("Naive prefill cannot consume pending speculative output.");
    if (!context.pending.empty()) {
        AssertInFastLLM(inputIds.dims[1] == 1 && anchor == context.pending.front().first,
                        "Naive speculative output queue is out of sync.");
        int token = context.pending.front().second;
        context.pending.pop_front();
        return token;
    }
    int oldLength = kv[0].first.dims.empty() ? 0 : kv[0].first.dims[1];
    AssertInFastLLM(context.committed == oldLength, "Naive target/draft cache length mismatch.");
    // Legacy name/content constraints retain their single-token fallback.
    // MiMo grammar below advances a private state for every proposal/verify row.
    bool constrained = config.tool_call_name_constraint_enabled ||
                       config.tool_call_parameter_name_constraint_enabled ||
                       config.tool_call_content_sampling_enabled;
    int limit = std::min(draftTokens, max_positions - oldLength - 1);
    if (config.output_token_limit > 0)
        limit = std::min(limit, config.output_token_limit - (oldLength - config.input_token_length) - 1);
    if (draftKVOnly || isIntermediateChunkedPrefill || config.prefill_chunk_remaining >= 0 || context.committed == 0 || context.kv.empty() ||
        inputIds.dims[1] != 1 || config.output_logits || constrained || limit <= 0) {
        TargetCapture capture;
        capture.collectHidden = NeedsDraftPrefillHidden(kv.front().first, oldLength + inputIds.dims[1],
                                                       config.input_token_length);
        capture.borrowOutputs = true;
        auto selection = SelectLogits(config);
        capture.selection = &selection;
        Data logits = RunDraftTarget(inputIds, positions, kv, config, capture);
        if (capture.collectHidden) CommitDraftContext(capture, inputIds.dims[1], context, kv);
        else {
            context.committed += inputIds.dims[1];
            ClearDraftPrefixHidden(context.prefixHidden);
        }
        if (isIntermediateChunkedPrefill || config.prefill_chunk_remaining > 0) return 0;
        return SampleTarget(logits, kv, config, lastTokens, retLogits, &selection);
    }
    // The scalar serving entry also uses the request owner's proposal and
    // acceptance graphs. ForwardDraftBatch owns eligibility and scalar fallback.
    if (allowOwnerProposal && CanRunSingleOwnerProposal()) {
        std::vector<std::pair<Data *,Data *>> bindings;
        for (auto &layer : kv) bindings.emplace_back(&layer.first, &layer.second);
        Data positionView; positionView.FakeFrom(positions, 0); positionView.Resize(positions.dims);
        std::vector<std::vector<float> *> outputs{retLogits};
        return ForwardDraftBatch(1, inputIds, {&positionView}, {1}, bindings, {config}, lastTokens,
                                 retLogits ? &outputs : nullptr).front();
    }
    DraftRound round(*this, context, config, anchor, limit);
    if (config.NeedsTokenHistory() && !lastTokens.units.empty())
        round.lastTokens.emplace(lastTokens.units[0]);
    TargetCapture earlyCapture;
    Data earlyLogits;
    bool earlyVerified = false;
    if (!preparingGraphs && limit == draftTokens && HasVerificationGraph(1,limit+1)) {
        round.earlyCapture = &earlyCapture;
        round.enqueueVerification = [&](const std::vector<TargetCapture::DraftInput> &inputs,
                                         const std::function<void()> &prepare) {
            earlyCapture.verifying = earlyCapture.borrowOutputs = earlyCapture.deferOutputWait = true;
            earlyCapture.selection = &round.selection; earlyCapture.draftInputs = inputs;
            earlyCapture.prepareDraft=prepare; earlyCapture.draftFused=inputs.front().fused;
            const int rows = limit+1;
            std::vector<float> ids(rows,(float)anchor), positions(rows);
            for (int row = 0; row < rows; ++row) positions[row] = oldLength+row;
            Data input(FLOAT32,{1,rows},ids), pos(FLOAT32,{1,rows},positions);
            Data output = RunDraftTarget(input,pos,kv,config,earlyCapture);
            earlyLogits.FakeFrom(output,0); earlyLogits.Resize(output.dims);
            earlyVerified = true;
        };
    }
    round.standalone = true;
    PrepareDraftRound(round);
    if (earlyVerified) return FinishDraftRound(round,earlyLogits,earlyCapture,kv);
    auto &proposed = round.proposed;
    auto &selection = round.selection;
    std::vector<float> verifyIds{(float)anchor}, verifyPositions;
    for (int token : proposed) verifyIds.push_back((float)token);
    // Confidence may shorten proposals while a full-budget graph is ready.
    // Causal padding preserves every useful logit. Acceptance/commit below
    // remain bounded by proposed.size(), and limit already checks both the
    // remaining context and output budget. Unsupported backends stay eager.
    // Prefer the already-prepared exact prefix. Padding was needed when only
    // the full-budget graph was retained; startup now prepares every single-row
    // tail, so confidence truncation can avoid unnecessary target computation.
    if (limit == draftTokens && !HasVerificationGraph(1, verifyIds.size()) && HasVerificationGraph(1,limit+1))
        verifyIds.resize(limit+1, (float)anchor);
    for (int i = 0; i < (int)verifyIds.size(); ++i) verifyPositions.push_back(oldLength + i);
    Data verifyInput(FLOAT32, {1, (int)verifyIds.size()}, verifyIds);
    Data verifyPos(FLOAT32, {1, (int)verifyIds.size()}, verifyPositions);
    TargetCapture capture;
    capture.verifying = true;
    capture.selection = &selection;
    // FinishDraftRound consumes logits/features and joins all commits before
    // another target replay can overwrite these stable serving buffers.
    capture.borrowOutputs = true;
    Data logits = RunDraftTarget(verifyInput, verifyPos, kv, config, capture);
    return FinishDraftRound(round, logits, capture, kv);
}

}
