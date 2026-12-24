#include <unordered_set>
#include "naive-draft-state.h"
#include "models/mimo_tool_grammar.h"
#include "../../models/naive_n05_tp.h"
#include "../../models/naive_n05_parallel.h"
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
#include "devices/cuda/naive-n05-draft-fused.h"
#endif

namespace fastllm {
using namespace naive_draft_detail;

#ifdef USE_CUDA
namespace {
    template<class Weight, class LinearOp, class FinishOp, class Scratch>
    void RunDenseDraftMlp(const DraftLayerParallel &parallel, int requests, bool packed, const std::string &layer,
            Weight &weight, LinearOp &linear, FinishOp finish, Data &normalized, Data &hidden,
            Data &gamma, float eps, Scratch &l, Data &output, const DraftCollectiveLayer *collective = nullptr) {
        Data &down = weight(layer + "mlp.down_proj.weight");
        if (packed) {
            Data &gateUp = weight(layer + "mlp.gateup_proj.weight");
            if (TryCudaDraftMlp(parallel, requests, normalized, {&gateUp, down}, hidden, gamma,
                    eps, l.gate, l.output, output, collective)) return;
            linear(normalized, gateUp, l.gateUp);
            FastllmCudaNaiveDraftSwiGLU(l.gateUp, l.gate);
        } else {
            linear(normalized, weight(layer + "mlp.gate_proj.weight"), l.gate);
            linear(normalized, weight(layer + "mlp.up_proj.weight"), l.up);
            Silu(l.gate, l.gate);
            MulTo(l.gate, l.up);
        }
        linear(l.gate, down, l.output);
        finish();
    }
}
#endif

#ifdef USE_CUDA
NaiveN05FlashModel::DraftWorkspace::~DraftWorkspace() {
    int previous = FastllmCudaGetDevice();
    if (device >= 0) FastllmCudaSetDevice(device);
    asyncProject.Stop();
    retirements.reset();
    ownerReplay.Join();
    FastllmCudaMtpDestroyRelay(acceptTicket);
    if (continuationStream) FastllmCudaStreamDestroy(continuationStream);
    if (continuationReady) FastllmCudaEventDestroy(continuationReady);
    DrainProjectedHead();
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    JoinLookahead();
    if (prefetchSubmitted) FastllmCudaEventSynchronize(prefetchReady);
    if (prefetchStream) FastllmCudaStreamDestroy(prefetchStream);
    if (prefetchReady) FastllmCudaEventDestroy(prefetchReady);
#endif
    for (auto &graph : graphs) graph.Clear();
    proposal.graph.Clear();
    proposals.clear(); bucketProposals.clear(); batchGraphs.clear();
    sampling.Clear();
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    FastllmDraftFusedDestroy(fused);
    if (pinnedHeadOutput) FastllmCudaHostFree(pinnedHeadOutput);
#endif
    if (verifyLogitsReady) FastllmCudaEventDestroy(verifyLogitsReady);
    if (ownerPacket) FastllmCudaHostFree(ownerPacket);
    if (gatheredHeadReady) FastllmCudaEventDestroy(gatheredHeadReady);
    if (readyStream) FastllmCudaStreamDestroy(readyStream);
    if (readySource) FastllmCudaEventDestroy(readySource);
    if (ready) FastllmCudaEventDestroy(ready);
    if (done) FastllmCudaEventDestroy(done);
    if (inputUploaded) {
        if (inputInFlight) FastllmCudaEventSynchronize(inputUploaded);
        FastllmCudaEventDestroy(inputUploaded);
    }
    if (pinnedInput) FastllmCudaHostFree(pinnedInput);
    // Data frees use their recorded device; restore the caller's selection.
    FastllmCudaSetDevice(previous);
}

#endif

// All draft graph implementations bind the same serving operations. Feature placement is
// chosen before sharding the FC weights and stays fixed across eager execution and graph replay.
struct NaiveN05FlashModel::DraftExecution {
    decltype(&NaiveN05FlashModel::RunLayerDraftBatch) body;
    decltype(&NaiveN05FlashModel::TryDraftHeadProposal) beforeBody;
    decltype(&NaiveN05FlashModel::PrepareFusedDraftProposal) afterBody;
    decltype(&NaiveN05FlashModel::TryCommitDraftContexts) commit;
    decltype(&NaiveN05FlashModel::PrepareLayerDraftServingMemory) warm;
    bool rankFeatures, deviceVerification;

    static const DraftExecution &Select(bool rankFeatures) {
        using M = NaiveN05FlashModel;
        static const DraftExecution layered{&M::RunLayerDraftBatch, &M::TryDraftHeadProposal, nullptr, &M::CommitRootDraftRows,
                                            &M::PrepareLayerDraftServingMemory, false, false};
        static const DraftExecution grouped{&M::RunDraftLowLatencyBatch, nullptr, &M::PrepareFusedDraftProposal, &M::CommitRankDraftRows,
                                            &M::PrepareLowLatencyDraftServingMemory, true, true};
        return rankFeatures ? grouped : layered;
    }
};
const NaiveN05FlashModel::DraftExecution &NaiveN05FlashModel::DraftOps() const {
    return draftExecution ? *draftExecution : DraftExecution::Select(false);
}
bool NaiveN05FlashModel::RankDraftFeatures() const { return DraftOps().rankFeatures; }

#ifdef USE_CUDA
bool NaiveN05FlashModel::PrepareDraftTP() {
    if (draftTP) return true;
    const char *option = draftParallelLayout.empty() ? std::getenv("FASTLLM_DSPARK_TP") : draftParallelLayout.c_str();
    const bool automatic = !option || !*option;
    const std::string setting = automatic ? (draftExperts ? "dp:" : "") +
        std::to_string(std::max<size_t>(1, tpDevices.size())) : option;
    auto singleDevice = [&]() {
        if (!draftSingleDeviceLogged) {
            printf("[Naive draft] backbone_tp=1 attention_tp=1 mode=%s\n",
                   automatic ? "auto-fallback" : "explicit");
            draftSingleDeviceLogged = true;
        }
        return false;
    };
    const bool oneDevice = setting == "1" || setting == "dp:1";
    if (oneDevice && (tpDevices.size() != 1 || !GetFastllmEnv().cudaGraph || draftExperts || draftKVOnly))
        return singleDevice();
    const bool mlpOnly = setting.compare(0, 4, "mlp:") == 0;
    const bool replica = setting.compare(0, 3, "dp:") == 0;
    const bool dataParallel = replica || oneDevice;
    const std::string count = replica ? setting.substr(3) : mlpOnly ? setting.substr(4) : setting;
    const int available = FastllmCudaGetDeviceCount();
    AssertInFastLLM(!count.empty() && count.size() <= 9 &&
        std::all_of(count.begin(), count.end(), [](char c) { return c >= '0' && c <= '9'; }),
        "FASTLLM_DSPARK_TP must be a rank count, mlp:<rank count> or dp:<rank count>.");
    const int ranks = std::stoi(count);
    AssertInFastLLM((ranks > 1 || oneDevice) && ranks <= available, "Invalid number of draft CUDA devices.");
    const bool supported = GetCudaEmbedding() && !GetLowMemMode() && draftHeads > 0 &&
        draftKvHeads > 0 && draftHeads % draftKvHeads == 0 && draftHeadDim > 0 &&
        draftHeadDim <= 256 && draftHeadDim % 4 == 0 && draftBlock > 1 && draftBlock < 32 &&
        draftLayers > 0 && embed_dim > 0 && draftWindow > 1 &&
        (int64_t)draftWindow + draftBlock <= INT_MAX &&
        (draftHeads + 2LL * draftKvHeads) * draftHeadDim <= INT_MAX &&
        (dataParallel || mlpOnly || (draftHeads % ranks == 0 && (draftKvHeads % ranks == 0 || ranks % draftKvHeads == 0)));
    if ((automatic || oneDevice) && !supported) return singleDevice();
    AssertInFastLLM(supported,
        "Draft TP requires dense BF16 weights, supported Q/KV heads and CUDA embedding.");
    auto state = std::make_shared<DraftTPState>();
    state->dataParallel = dataParallel;
    state->attentionDivisor = dataParallel || mlpOnly ? 1 : ranks;
    AssertInFastLLM(tpDevices.empty() || tpDevices.size() >= (size_t)ranks,
                    "Draft TP needs enough target devices.");
    if (!tpDevices.empty()) {
        state->devices.assign(tpDevices.begin(), tpDevices.begin() + ranks);
    } else {
        ApplyDraftDevice();
        state->devices.push_back(FastllmCudaGetDevice());
        for (int device = 0; device < available && (int)state->devices.size() < ranks; ++device)
            if (device != state->devices.front()) state->devices.push_back(device);
    }
    state->executors.resize(ranks);
    // Reject unsupported projections before transferring ownership of any weight.
    auto projection = [&](const std::string &name, const std::vector<int> &dims) {
        auto it = weight.weight.find(name);
        const bool valid = it != weight.weight.end() && it->second.dataType == BFLOAT16 &&
            !it->second.multiDeviceData && it->second.dims == dims;
        if (automatic || oneDevice) return valid;
        AssertInFastLLM(valid,
            "Draft TP needs a dense BF16 projection with matching shape: " + name);
        return true;
    };
    const int kvWidth = draftKvHeads * draftHeadDim;
    const std::vector<int> widths = draftKVOnly ? std::vector<int>{kvWidth, kvWidth} :
        std::vector<int>{draftHeads * draftHeadDim, kvWidth, kvWidth};
    for (int i = 0; i < draftLayers; ++i) {
        const std::string p = "dspark.layers." + std::to_string(i) + ".";
        if (!projection(p + "self_attn." + DraftKVProjectionName(),
                        {(DraftContextQueryHeads() + 2 * draftKvHeads) * draftHeadDim, embed_dim})) return singleDevice();
        if (draftKVOnly) continue;
        const std::string mlp = p + (draftExperts ? "mlp.shared_experts." : "mlp.");
        auto down = weight.weight.find(mlp + "down_proj.weight");
        const bool valid = down != weight.weight.end() && down->second.dims.size() == 2 &&
            down->second.dims[1] > 0 && down->second.dims[1] <= INT_MAX / 2 &&
            (draftExperts || dataParallel || down->second.dims[1] % ranks == 0);
        if ((automatic || oneDevice) && !valid) return singleDevice();
        AssertInFastLLM(valid, "Draft MLP width must be divisible by its TP size.");
        const int mid = down->second.dims[1];
        if (!projection(p + "self_attn.o_proj.weight", {embed_dim, draftHeads * draftHeadDim}) ||
            !projection(mlp + "gateup_proj.weight", {2 * mid, embed_dim}) ||
            !projection(mlp + "down_proj.weight", {embed_dim, mid})) return singleDevice();
    }
    const bool peerAccess = FastllmCudaPeerAccessInit(state->devices);
    if (automatic && !peerAccess) return singleDevice();
    AssertInFastLLM(peerAccess, "Draft TP requires peer access.");
    auto split = [&](const std::string &name, int axis, const std::vector<int> &widths, bool replicated = false, bool qkv = false) {
        Data &w = weight[name], bias;
        AssertInFastLLM(w.dataType == BFLOAT16 && w.dims.size() == 2 && !w.multiDeviceData,
                        "Draft TP needs unsharded BF16 projection " + name);
        replicated = replicated || dataParallel;
        DivisionScheme scheme;
        int offset = 0;
        for (size_t part = 0; part < widths.size(); ++part) {
            const int width = widths[part];
            // When TP exceeds the KV-head count, neighboring query shards
            // share one whole KV head. Never split a head's RoPE channels.
            const int copies = qkv && part + 2 >= widths.size() && !replicated ? std::max(1, ranks / draftKvHeads) : 1;
            const int divisions = ranks / copies;
            AssertInFastLLM(width > 0 && (replicated || width % divisions == 0), "Draft TP projection cannot be split.");
            for (int rank = 0; rank < ranks; ++rank) {
                const int shard = rank / copies;
                scheme[state->devices[rank]].push_back(replicated ? std::make_pair(offset, offset + width) :
                    std::make_pair(offset + shard * width / divisions, offset + (shard + 1) * width / divisions));
            }
            offset += width;
        }
        AssertInFastLLM(offset == w.dims[axis], "Draft TP projection shape mismatch.");
        w.tpLinearType = replicated ? TP_LINEAR_NONE : axis == 0 ? TP_LINEAR_ROW : TP_LINEAR_COLUMN;
        AssertInFastLLM(SplitMultiCudaWeight(w, bias, state->devices, scheme, axis, true), "Draft TP split failed.");
        AssertInFastLLM(!w.cudaData && !w.cpuData, "Draft TP retained an unsplit weight copy.");
        if (replicated) {
            w.tpLayout = TP_LAYOUT_REPLICATED;
            w.tpAxis = -1;
            w.tpRanges.clear();
        }
    };
    auto replicate = [&](const std::string &name) {
        Data &w = weight[name];
        if (w.multiDeviceData) {
            AssertInFastLLM(w.IsTensorParallelReplicated(), "Draft input must be replicated: " + name);
            for (int device : state->devices) AssertInFastLLM(w.multiDeviceDatas.count(device), "Missing replicated draft input.");
        } else PrepareMultiCudaReplicatedData(w, state->devices, true);
    };
    bool nativeMoe = false;
    if (draftExperts && dataParallel && draftExperts % ranks == 0) {
        FastllmCudaSetDevice(state->devices.front());
        const auto &first = weight["dspark.layers.0.mlp.experts.0.down_proj.weight"];
        const bool sm90Shape = embed_dim == 4096 && draftExpertWidth == 2048 &&
                               draftExperts == 128 && draftTopK == 3;
        nativeMoe = FastllmCudaMimoIsMxfp4Expert(first) && embed_dim % 128 == 0 &&
            draftExpertWidth % 128 == 0 && (FastllmGenericEpSupported(state->devices) ||
                (sm90Shape && FastllmCudaRuntimeArch() == 90 && FastllmCudaMimoEp8MegaSupported(state->devices)));
    }
    std::vector<std::vector<std::vector<Data *>>> tables(nativeMoe ? ranks : 0);
    for (auto &rank : tables) rank.resize(draftLayers);
    for (int i = 0; i < draftLayers; ++i) {
        const std::string p = "dspark.layers." + std::to_string(i) + ".";
        // MLP-only TP replicates attention using the same ownership transfer
        // as shards; neither strategy retains a second source weight payload.
        split(p + "self_attn." + DraftKVProjectionName(), 0, widths, mlpOnly, true);
        if (draftKVOnly) {
            replicate(p + "self_attn.k_norm.weight");
            continue;
        }
        split(p + "self_attn.o_proj.weight", mlpOnly ? 0 : 1,
              {mlpOnly ? embed_dim : draftHeads * draftHeadDim}, mlpOnly);
        const std::string mlp = p + (draftExperts ? "mlp.shared_experts." : "mlp.");
        const int mid = weight[mlp + "down_proj.weight"].dims.at(1);
        split(mlp + "gateup_proj.weight", 0, {mid, mid}, draftExperts != 0);
        split(mlp + "down_proj.weight", 1, {mid}, draftExperts != 0);
        if (draftExperts) {
            replicate(p + "mlp.gate.weight");
            for (auto &rank : tables) rank[i].resize(2 + 2 * draftExperts);
            for (int e = 0; e < draftExperts; ++e) {
                const auto expert = p + "mlp.experts." + std::to_string(e) + ".";
                for (int part = 0; part < 2; ++part) {
                    const auto name = expert + (part ? "down_proj.weight" : "gateup_proj.weight");
                    if (!nativeMoe) { replicate(name); continue; }
                    auto &w = weight[name];
                    const int rank = e / (draftExperts / ranks), gpu = state->devices[rank];
                    w.directMemory = true;
                    AssertInFastLLM(PlaceMultiCudaWeightOnDevice(w, state->devices, gpu),
                                    "Cannot place DSpark expert on its owner.");
                    tables[rank][i][2 + 2 * e + part] = w.multiDeviceDatas.at(gpu);
                }
            }
        }
        for (const char *name : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"}) replicate(p + name);
    }
    if (!draftKVOnly) {
        replicate("dspark.norm.weight");
        replicate("dspark.mask_embedding");
        replicate("model.embed_tokens.weight");
    }
    // Context rows are independent. Replicate this dense projection
    // so high-concurrency commits can divide their rows across draft workers.
    auto fc = weight.weight.find("dspark.fc.weight");
    auto contextNorm = weight.weight.find("dspark.hidden_norm.weight");
    const bool contextWeights = fc != weight.weight.end() && fc->second.dataType == BFLOAT16 &&
        fc->second.dims == std::vector<int>{embed_dim, (int)draftTargetLayers.size() * embed_dim} &&
        contextNorm != weight.weight.end() && contextNorm->second.dims == std::vector<int>{embed_dim};
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    // The fused context partitions one source matrix itself. Replicating it
    // would disable that path and its dependent next-round draft submission.
    const bool rankFeatures = !draftExperts && !draftKVOnly && !dataParallel && attentionDP == 1 &&
        !mlpOnly && state->devices == tpDevices && contextWeights &&
        CudaDraftCanShardContext(state->devices, draftTargetLayers.size(), draftLayers, embed_dim,
            draftHeadDim, draftWindow, fc->second, contextNorm->second);
#else
    constexpr bool rankFeatures = false;
#endif
    draftExecution = &DraftExecution::Select(rankFeatures);
    // Other layouts keep the replicated projection for parallel context rows.
    if (contextWeights && !RankDraftFeatures()) {
        if (draftKVOnly) split("dspark.fc.weight", 0, {embed_dim}, true);
        else replicate("dspark.fc.weight");
        replicate("dspark.hidden_norm.weight");
    }
    if (nativeMoe) state->moe = FastllmCudaCreateMimoEp8Mega(state->devices, tables, draftTopK);
    if (ranks > 1) {
        state->group = FastllmCudaNaiveDraftTPCreate(state->devices);
        AssertInFastLLM(state->group, "Draft TP communicator creation failed.");
    }
    draftTP = std::move(state);
    printf("[Naive draft] backbone_tp=%d backbone_dp=%d attention_tp=%d mode=%s\n",
           dataParallel ? 1 : ranks, dataParallel ? ranks : 1,
           draftTP->attentionDivisor, automatic ? "auto" : "explicit");
    ApplyDraftDevice();
    return true;
}
#endif

#ifdef USE_CUDA
bool NaiveN05FlashModel::AppendDraftKVOnRank(Data &input, int start, DraftContext &context, int rank, DraftWorkspace *body) {
    auto &r = *draftContextStorage->tpRanks.at(rank);
    const int heads = DraftContextQueryHeads() / draftTP->attentionDivisor;
    const int kvHeads = std::max(1, draftKvHeads / draftTP->attentionDivisor);
    const int rows = input.dims[1], width = kvHeads * draftHeadDim;
    std::vector<Data> views(draftLayers), parts(draftLayers);
    std::vector<const Data *> raw, norms, weights;
    for (int i = 0; i < draftLayers; ++i) {
        const std::string p = "dspark.layers." + std::to_string(i) + ".self_attn.";
        Data &qkv = *weight[p + DraftKVProjectionName()].multiDeviceDatas.at(r.device);
        views[i].FakeFrom(qkv, (size_t)heads * draftHeadDim * embed_dim * sizeof(uint16_t));
        views[i].Resize({2 * width, embed_dim});
        weights.push_back(&views[i]);
        norms.push_back(weight[p + "k_norm.weight"].multiDeviceDatas.at(r.device));
    }
    // Batch the K/V row views without packing or copying the weights.
    bool batched = FastllmCudaNaiveDraftKVProject(input, weights, r.contextRaw, r.contextPointers);
    for (int i = 0; i < draftLayers; ++i) {
        if (batched) {
            parts[i].FakeFrom(r.contextRaw, (size_t)i * rows * 2 * width * sizeof(uint16_t));
            parts[i].Resize({1, rows, 2 * width});
            raw.push_back(&parts[i]);
        } else {
            DraftLinear(input, views[i], r.contextLayers[i].raw);
            raw.push_back(&r.contextLayers[i].raw);
        }
    }
    auto &kv = rank && !draftTP->dataParallel ? context.workspace->tpRanks[rank]->tpKV : context.kv;
    bool submitted = false;
    AssertInFastLLM(FastllmCudaNaiveDraftKVWithBody(raw, norms, start, kv, kvHeads,
        draftHeadDim, draftWindow, draftWindow + draftBlock, draftEps, draftTheta,
        body ? &body->graphs[0].kvBody : nullptr, submitted), "Draft TP KV append failed.");
    return submitted;
}
#endif

#ifdef USE_CUDA
bool NaiveN05FlashModel::AppendDraftContextTP(Data &hidden, int start, DraftContext &context,
        int nextAnchor, bool projectFeatures, bool onOwner) {
    if (!PrepareDraftTP()) return false;
    auto &tp = *draftTP;
    if (!onOwner) ApplyDraftDevice();
    PrepareDraftContextTP(context);
    if (!draftContextStorage) {
        draftContextStorage = std::make_shared<DraftWorkspace>();
        draftContextStorage->device = tp.devices.front();
        draftContextStorage->done = FastllmCudaEventCreate();
        for (int device : tp.devices) {
            auto rank = std::make_shared<DraftWorkspace>(); rank->device = device;
            rank->contextLayers.resize(draftLayers);
            FastllmCudaSetDevice(device); rank->done = FastllmCudaEventCreate();
            draftContextStorage->tpRanks.push_back(std::move(rank));
        }
        FastllmCudaSetDevice(tp.devices.front());
    }
    auto &ws = *draftContextStorage;
    const int begin = std::max(0, hidden.dims[1] - draftWindow + 1);
    const bool contiguous = hidden.dataDevice == DataDevice::CUDA && !hidden.multiDeviceData &&
        hidden.strides == std::vector<uint64_t>{uint64_t(hidden.dims[1]) * hidden.dims[2], uint64_t(hidden.dims[2]), 1};
    const bool ownerResident = !projectFeatures && contiguous && tp.dataParallel &&
        hidden.dataDeviceIds == std::vector<int>{tp.devices.at(context.deviceRank)};
    Data *selected = &hidden;
    Data ownerSlice;
    if (ownerResident && begin) {
        ownerSlice.FakeFrom(hidden, size_t(begin) * hidden.dims[2] * hidden.unitSize);
        ownerSlice.Resize({1, hidden.dims[1] - begin, hidden.dims[2]});
        selected = &ownerSlice;
    } else if (!ownerResident && !projectFeatures && (begin || !contiguous ||
               hidden.dataDeviceIds != std::vector<int>{tp.devices.front()})) {
        Split(hidden, 1, begin, hidden.dims[1], ws.contextSelected);
        ws.contextSelected.ToDevice(DataDevice::CUDA, std::vector<int>{tp.devices.front()});
        selected = &ws.contextSelected;
    }
    // The caller and a non-root worker have distinct PTDS even on the same GPU.
    void *ready = nullptr;
    if (!onOwner && (!tp.dataParallel || context.deviceRank != 0)) {
        auto &source = ownerResident ? *ws.tpRanks.at(context.deviceRank) : ws;
        FastllmCudaSetDevice(source.device);
        source.RecordPeerEvent(source.ready);
        ready = source.ready;
        FastllmCudaSetDevice(tp.devices.front());
    }
    auto append = [&](int rank) {
        if (tp.dataParallel && rank != context.deviceRank) return;
        auto &r = *ws.tpRanks[rank];
        Data *input = selected;
        if (rank && ready) FastllmCudaCurrentThreadStreamWaitEvent(ready);
        if (projectFeatures) {
            DraftLinear(*selected, *weight["dspark.fc.weight"].multiDeviceDatas.at(r.device), r.projected);
            KimiK3RMSNorm(r.projected, *weight["dspark.hidden_norm.weight"].multiDeviceDatas.at(r.device),
                          draftEps, r.committedHidden);
            input = &r.committedHidden;
        } else if (rank && !ownerResident) {
            r.contextSelected.dataType = BFLOAT16;
            r.contextSelected.UpdateUnitSize();
            r.contextSelected.Resize(selected->dims);
            r.contextSelected.ToDevice(DataDevice::CUDA, std::vector<int>{r.device}, false);
            r.contextSelected.Allocate(false);
            AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(r.device, r.contextSelected.cudaData,
                tp.devices.front(), selected->cudaData, selected->GetBytes()), "Draft TP context transfer failed.");
            input = &r.contextSelected;
        }
        auto *bucket = nextAnchor >= 0 ? draftBatchStorage->tpRanks[rank].get() : nullptr;
        const int length = start + hidden.dims[1] + 1;
        std::shared_ptr<DraftWorkspace> entry;
        if (bucket) {
            auto it = bucket->batchGraphs.find(1);
            const int width = std::max(1, draftKvHeads / tp.attentionDivisor) * draftHeadDim;
            auto stable = [&](const Data &kv) {
                return kv.isKVCache && !kv.isFake && !kv.isPagedKVCache &&
                    FastllmNaiveCanResizeKVLength(kv, draftWindow + draftBlock, width);
            };
            if (it != bucket->batchGraphs.end() && it->second->graphs[0].kvBody.exec &&
                std::all_of(context.kv.begin(), context.kv.end(),
                    [&](const auto &pair) { return stable(pair.first) && stable(pair.second); }) &&
                it->second->UploadOwner(context, nextAnchor, length, bucket->batchKV)) {
                entry = it->second;
            }
        }
        if (AppendDraftKVOnRank(*input, start + begin, context, rank, entry.get())) {
            auto &queued = bucket->ownerReplay;
            try {
                bucket->RecordPeerEvent(entry->done);
            } catch (...) {
                FastllmCudaSyncCurrentThreadStream();
                throw;
            }
            queued.bucket = entry;
            queued.slots.front().length = length;
            // Finish the public KV commit and release its inputs while the
            // private draft body continues. Cancellation joins the latter.
            FastllmCudaEventSynchronize(entry->graphs[0].kvBody.kvReady);
            return;
        }
        if (!tp.dataParallel) FastllmCudaEventRecordCurrentThread(r.done);
        else if (rank) FastllmCudaSyncCurrentThreadStream();
    };
    if (onOwner) append(context.deviceRank);
    else tp.Run(append);
    if (!tp.dataParallel)
        for (size_t rank = 1; rank < tp.devices.size(); ++rank)
            FastllmCudaCurrentThreadStreamWaitEvent(ws.tpRanks[rank]->done);
    context.committed = start + hidden.dims[1];
    return true;
}
#endif

#ifdef USE_CUDA
bool NaiveN05FlashModel::CommitPackedDraftContext(TargetCapture &capture, int tokens,
        DraftContext &context, std::vector<std::pair<Data, Data>> &kv, int nextAnchor, bool onOwner) {
    if (!capture.verifying || capture.packedRows.size() != 1) return false;
    const auto &feature = capture.packedRows.front();
    if (!feature.data || tokens <= 0) return false;
    const bool local = draftTP && draftTP->dataParallel && context.deviceRank >= 0 &&
        context.deviceRank < int(draftTP->devices.size()) && draftTP->devices[context.deviceRank] == feature.device &&
        tokens < draftWindow && weight["dspark.fc.weight"].IsTensorParallelReplicated() &&
        weight["dspark.hidden_norm.weight"].IsTensorParallelReplicated();
    const int width = embed_dim * draftTargetLayers.size();
    const int start = context.committed;
    context.continuationSerial = 0;
    Data features(BFLOAT16, {1, tokens, width});
    if (!local) {
        const int device = FastllmCudaGetDevice();
        features.ToDevice(CUDA, {device}, false);
        features.Allocate(false);
        AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(device, features.cudaData, feature.device,
            feature.data, size_t(tokens) * width * sizeof(uint16_t)), "Cannot transfer accepted draft features");
        Data projected, hidden;
        ProjectDraftContext(features, projected, hidden);
        AppendDraftContext(hidden, start, context);
        FastllmCudaSyncCurrentThreadStream();
    } else {
        features.cudaDataBorrowed = true;
        features.cudaData = const_cast<uint16_t *>(feature.data);
        features.dataDevice = CUDA;
        features.dataDeviceIds = {feature.device};
        DraftWorkspace::OwnerReplay *replay = nullptr;
        std::unique_lock<std::mutex> ownerGuard;
        if (nextAnchor >= 0 && draftBatchStorage && !preparingGraphs && GetFastllmEnv().cudaGraph) {
            std::lock_guard<std::mutex> history(historyMutex);
            auto owner = draftContexts.find(&kv);
            if (owner != draftContexts.end() && owner->second.get() == &context) {
                replay = &draftBatchStorage->tpRanks.at(context.deviceRank)->ownerReplay;
                ownerGuard = std::unique_lock<std::mutex>(replay->mutex);
                replay->Join();
                replay->slots.push_back({owner->second, nextAnchor, 0});
            }
        }
        AssertInFastLLM(AppendDraftContextTP(features, start, context, replay ? nextAnchor : -1, true, onOwner),
                        "Cannot append owner-local draft features");
        const bool queued = replay && replay->bucket;
        if (ownerGuard.owns_lock()) {
            if (!queued) replay->slots.clear();
            ownerGuard.unlock();
        }
        if (!queued) FastllmCudaSyncCurrentThreadStream();
    }
    ClearDraftPrefixHidden(context.prefixHidden);
    return true;
}
#endif

Data *NaiveN05FlashModel::DraftOwnerLogits(const DraftRound &round, int steps) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    // All shards can write disjoint columns directly into the fixed proposal arena.
    // On the first call or after growth the ordinary gather initializes that arena.
    if (steps > 1 && steps == std::min(draftTokens, draftBlock) &&
        GetFastllmEnv().cudaGraph && !round.config.tool_call_grammar &&
        !round.config.IsSimpleGreedy() && weight["lm_head.weight"].dataType == BFLOAT16) {
        const int owner = round.context.deviceRank;
        if (owner >= 0 && owner < (int)draftSamplingRanks.size() && draftSamplingRanks[owner]) {
            auto &arena = draftSamplingRanks[owner]->sampling;
            if (arena.rows >= std::max(1, maxBatch > 0 ? maxBatch : 512) && arena.steps >= draftTokens &&
                arena.verifyProposal.cudaData && arena.verifyProposal.dims.back() == weight["lm_head.weight"].dims[0])
                return &arena.verifyProposal;
        }
    }
#endif
    return nullptr;
}

#ifdef USE_CUDA
// Called on the owner worker, with the history and replay locks held. A body
// graph reads committed KV and writes only rank scratch. Preserve the rows
// that match, run the smallest available graph for arrivals, then restore order.
bool NaiveN05FlashModel::RepairDraftBodyRows(int rank, const std::vector<int> &requests,
        const std::vector<DraftContext *> &contexts, const std::vector<int> &anchors) {
    auto &worker = *draftBatchStorage->tpRanks.at(rank);
    auto &queued = worker.ownerReplay;
    const int count = requests.size();
    auto final = worker.batchGraphs.find(count);
    if (!queued.bucket || queued.consumed || final == worker.batchGraphs.end() || !final->second->ownerPacket)
        return false;
    std::unordered_map<const DraftContext *, int> source;
    for (size_t row = 0; row < queued.slots.size(); ++row) {
        const auto &s = queued.slots[row];
        if (s.owner && s.anchor >= 0) source.emplace(s.owner.get(), row);
    }
    std::vector<int> from(count, -1), missing;
    for (int row = 0; row < count; ++row) {
        int i = requests[row];
        auto it = source.find(contexts[i]);
        if (it != source.end()) {
            const auto &s = queued.slots[it->second];
            if (s.anchor == anchors[i] && s.length == contexts[i]->committed + 1)
                from[row] = it->second;
        }
        if (from[row] < 0) missing.push_back(row);
    }
    if (missing.size() * 2 >= requests.size()) return false;
    const int small = std::max(2, int(missing.size()));
    auto newcomer = worker.batchGraphs.find(small);
    if (!missing.empty() && (newcomer == worker.batchGraphs.end() ||
        !newcomer->second->ownerPacket || !newcomer->second->graphs[0].exec)) return false;
    const int capacity = WindowRequestsPerGroup(maxBatch, draftTP->devices.size());
    auto &staging = worker.reorderedBody;
    if (!staging.cudaData) {
        staging.dataType = BFLOAT16;
        staging.UpdateUnitSize();
        staging.Resize({capacity, draftBlock, embed_dim});
        staging.ToDevice(DataDevice::CUDA, {worker.device}, false);
        staging.Allocate(false);
    }
    const size_t width = size_t(draftBlock) * embed_dim * sizeof(uint16_t);
    auto *original = static_cast<unsigned char *>(worker.normalized.cudaData);
    auto *ordered = static_cast<unsigned char *>(staging.cudaData);
    FastllmCudaCurrentThreadStreamWaitEvent(queued.bucket->done);
    auto copyRows = [&](bool arrivals) {
        std::vector<void *> dst;
        std::vector<const void *> src;
        std::vector<size_t> bytes;
        int compact = 0;
        for (int row = 0; row < count; ++row) {
            if ((from[row] < 0) != arrivals) continue;
            const int start = arrivals ? compact++ : from[row];
            auto *in = original + start * width;
            auto *out = ordered + row * width;
            if (!bytes.empty() && static_cast<const unsigned char *>(src.back()) + bytes.back() == in &&
                static_cast<unsigned char *>(dst.back()) + bytes.back() == out) bytes.back() += width;
            else { src.push_back(in); dst.push_back(out); bytes.push_back(width); }
        }
        AssertInFastLLM(dst.empty() || FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
            dst.data(), src.data(), bytes.data(), dst.size()), "Cannot reorder continued draft rows.");
    };
    copyRows(false);
    if (!missing.empty()) {
        // A private pinned upload can follow the old body on the GPU without
        // blocking this worker on its preceding D2D copies or on the body itself.
        const size_t slots = 2 * size_t(draftLayers) * small;
        std::vector<uint64_t> packet(slots + small);
        auto *tokens = reinterpret_cast<float *>(packet.data() + slots);
        auto *lengths = reinterpret_cast<int *>(tokens + small);
        for (size_t j = 0; j < missing.size(); ++j) {
            int i = requests[missing[j]];
            tokens[j] = anchors[i];
            lengths[j] = contexts[i]->committed + 1;
            for (int layer = 0; layer < draftLayers; ++layer) {
                const auto &kv = contexts[i]->kv[layer];
                size_t pos = 2 * (size_t(layer) * small + j);
                packet[pos] = reinterpret_cast<uintptr_t>(kv.first.cudaData);
                packet[pos + 1] = reinterpret_cast<uintptr_t>(kv.second.cudaData);
            }
        }
        AssertInFastLLM(FastllmCudaUploadHostSnapshot(worker.batchKV.cudaData,
            packet.data(), packet.size() * sizeof(uint64_t)), "Cannot upload new draft rows.");
        AssertInFastLLM(FastllmCudaGraphLaunch(newcomer->second->graphs[0].exec),
                        "Cannot run draft body for arriving requests.");
        copyRows(true);
    }
    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(original, ordered, count * width),
                    "Cannot restore continued draft rows.");
    worker.RecordPeerEvent(final->second->done);
    queued.bucket = final->second;
    queued.previewExec = nullptr;
    return true;
}

bool NaiveN05FlashModel::SubmitAcceptedDraftBody(const std::vector<DraftRound *> &group, int rank,
        const void *descriptors, const int *prefix, const int *output, int rows, int vocab) {
    const int count = group.size();
    if (!verifiedResultConsumer || preparingGraphs || draftExperts || !activeWindowSlots ||
        !draftBatchStorage || !draftTP || !draftTP->dataParallel || count < 1) return false;
    auto &worker = *draftBatchStorage->tpRanks.at(rank);
    auto found = worker.batchGraphs.find(count);
    if (found == worker.batchGraphs.end() || !found->second->ownerPacket || !found->second->graphs[0].exec)
        return false;
    const int capacity = WindowRequestsPerGroup(maxBatch, draftTP->devices.size());
    std::unique_lock<std::mutex> history(historyMutex);
    std::vector<DraftWorkspace::OwnerReplay::Slot> slots;
    slots.reserve(count);
    for (auto *r : group) {
        if (r->continuationSlot < 0 || r->continuationSlot >= capacity || !r->bodyOwnerKey ||
            r->oldLength != r->context.committed || r->context.deviceRank != rank) return false;
        const auto owner = draftContexts.find(r->bodyOwnerKey);
        if (owner == draftContexts.end() || owner->second.get() != &r->context) return false;
        slots.push_back({owner->second, -1, 0, r->bodyOwnerKey->front().first.kvStorageOwner});
    }
    // A published private handoff already has its first anchor and draft KV. Append it
    // to the same owner graph that consumes GPU futures for the continuing requests.
    std::vector<uint64_t> arrivalPacket;
    if (rank < int(verifiedDraftArrivals.size()) && !verifiedDraftArrivals[rank].empty()) {
        for (const auto &a : verifiedDraftArrivals[rank]) {
            if (int(slots.size()) >= capacity) break;
            if (a.anchor < 0 || a.anchor >= vocab || !a.lease || a.owner->deviceRank != rank ||
                a.length != a.owner->committed + 1 || int(a.owner->kv.size()) != draftLayers ||
                std::any_of(slots.begin(), slots.end(), [&](const auto &s) { return s.owner == a.owner; })) continue;
            const int width = draftKvHeads * draftHeadDim;
            bool bound = true;
            for (const auto &kv : a.owner->kv) for (const auto *p : {&kv.first, &kv.second})
                bound &= p->cudaData && p->dataType == BFLOAT16 && p->dataDevice == CUDA &&
                    p->dataDeviceIds.size() == 1 && p->dataDeviceIds[0] == worker.device && !p->isPagedKVCache &&
                    p->dims.size() == 3 && p->dims[0] == 1 && p->dims[2] == width && p->strides.size() == 3 &&
                    p->strides[1] == width && p->strides[2] == 1 && p->dims[1] == std::min(draftWindow - 1, a.length - 1);
            if (bound) slots.push_back({a.owner, a.anchor, a.length, a.lease, a.temperature, a.grammar, a.grammarState});
        }
        const int next = slots.size();
        const size_t words = size_t(next) * (2 * draftLayers + 1);
        auto mixed = worker.batchGraphs.find(next);
        if (next > count && mixed != worker.batchGraphs.end() && mixed->second->ownerPacket &&
            mixed->second->graphs[0].exec && worker.batchKV.expansionBytes >= words * sizeof(uint64_t)) {
            found = mixed;
            arrivalPacket.resize(words);
            auto *tail = reinterpret_cast<unsigned char *>(arrivalPacket.data() + 2 * draftLayers * next);
            for (int row = count; row < next; ++row) {
                const auto &s = slots[row];
                for (int layer = 0; layer < draftLayers; ++layer) {
                    const auto &kv = s.owner->kv[layer];
                    const int dst = 2 * (layer * next + row);
                    arrivalPacket[dst] = reinterpret_cast<uintptr_t>(kv.first.cudaData);
                    arrivalPacket[dst + 1] = reinterpret_cast<uintptr_t>(kv.second.cudaData);
                }
                const float token = s.anchor;
                std::memcpy(tail + row * sizeof(float), &token, sizeof(token));
                std::memcpy(tail + next * sizeof(float) + row * sizeof(int), &s.length, sizeof(s.length));
            }
        } else slots.resize(count);
    }
    auto &queued = worker.ownerReplay;
    std::lock_guard<std::mutex> guard(queued.mutex);
    history.unlock();
    // The new ticket owns all continuing KV. A retired slot has its own
    // completion lease. Order scratch reuse on the device in the common case.
    if (queued.bucket && worker.continuationStream &&
        std::all_of(queued.slots.begin(), queued.slots.end(), [](const auto &s) { return !s.owner || s.lease; })) {
        FastllmCudaCurrentThreadStreamWaitEvent(queued.bucket->done);
        std::unordered_set<const DraftContext *> retained;
        for (const auto &s : slots) retained.insert(s.owner.get());
        std::shared_ptr<void> lastRead;
        for (auto &old : queued.slots) if (old.owner && !retained.count(old.owner.get())) {
            if (!worker.retirements) worker.retirements = std::make_unique<DraftWorkspace::RetirementQueue>();
            if (!lastRead) lastRead = worker.RecordRetirement(queued.bucket->done);
            worker.retirements->Add(worker.device, lastRead, old);
        }
        queued.Reset();
    } else queued.Join();
    if (!worker.continuationStream) {
        worker.continuationStream = FastllmCudaStreamCreate();
        worker.continuationReady = FastllmCudaEventCreate();
    }
    if (worker.continuation.dims != std::vector<int>{capacity, 2}) {
        worker.continuation.dataType = INT32;
        worker.continuation.UpdateUnitSize();
        worker.continuation.Resize({capacity, 2});
        worker.continuation.ToDevice(DataDevice::CUDA, {worker.device}, false);
        worker.continuation.Allocate(false);
    }
    auto &entry = *found->second;
    try {
        if (!arrivalPacket.empty())
            AssertInFastLLM(FastllmCudaUploadHostSnapshot(worker.batchKV.cudaData, arrivalPacket.data(),
                arrivalPacket.size() * sizeof(uint64_t)), "Cannot bind incoming PD draft rows.");
        FastllmCudaNaiveBindAcceptedBody(descriptors, prefix, output, (int *)worker.continuation.cudaData,
            worker.batchKV.cudaData, count, rows, draftLayers, draftKvHeads * draftHeadDim, draftWindow, vocab, slots.size());
        FastllmCudaEventRecordCurrentThread(worker.continuationReady);
        FastllmCudaStreamWaitEvent(worker.continuationStream, worker.continuationReady);
        AssertInFastLLM(FastllmCudaGraphLaunchOnStream(entry.graphs[0].exec, worker.continuationStream),
                        "Cannot submit continued draft body.");
        FastllmCudaEventRecord(entry.done, worker.continuationStream);
    } catch (...) {
        FastllmCudaStreamSynchronize(worker.continuationStream);
        FastllmCudaSyncCurrentThreadStream();
        throw;
    }
    const auto &prior = group.front()->proposalOwner;
    if (prior && prior->sampling.constrained &&
        std::all_of(group.begin(), group.end(), [&](const auto *r) { return r->proposalOwner == prior; })) {
        std::vector<int> source;
        for (const auto *r : group) source.push_back(r->proposalRow);
        queued.stagedConstraints = FastllmCudaStageAcceptedConstraintRows(prior->sampling.constraints.get(),
            source, prefix, output, rows);
    }
    queued.bucket = found->second;
    queued.slots = std::move(slots);
    for (auto *r : group) r->continuationReady = entry.done;
    return true;
}
#endif

#ifdef USE_CUDA
struct NaiveN05FlashModel::QueuedVerification {
    struct Row {
        const Data *key;
        std::shared_ptr<DraftContext> owner;
        std::shared_ptr<void> lease;
        std::shared_ptr<DraftWorkspace> proposal;
        int rank, local;
        float temperature;
        int physical, targetSlot, promptAnchor = -1, promptLength = -1;
        std::shared_ptr<MimoToolGrammar> grammar;
        int promptGrammarState = 0;
    };
    std::vector<Row> rows;
    std::vector<void *> done;
    std::vector<void *> featuresReady;
    std::vector<uint64_t> seeds;
    std::vector<uint8_t> hasSeed;
    std::vector<TargetCapture::FeatureRows> features;
    std::shared_ptr<TPDecodeState> graph, bindingGraph;
    uint64_t epoch = 0;
    int vocab = 0;
    bool privateLayout = false;
    bool rawBf16Logits = false;
    bool directBf16Logits = false;
};

// Append to preallocated device page tables without moving the pages read by an
// in-flight verification. The caller publishes every successful append, including
// partial ones when another cache is out of space.
bool NaiveN05FlashModel::ExtendPrivateVerifyPages(const std::pair<Data, Data> &kv, int rank,
        int end, int spare, std::vector<PageTableUpdate> &updates) {
    for (const Data *root : {&kv.first, &kv.second}) {
        const auto it = root->multiDeviceDatas.find(tpDevices[rank]);
        if (it == root->multiDeviceDatas.end() || !it->second) return false;
        auto &local = *it->second;
        auto *pool = local.pagedKVCacheData;
        if (!local.isPagedKVCache || !local.cudaData || !pool || local.pageLen <= 0 ||
            local.expansionDims.size() != 3 || end > local.expansionDims[1]) return false;
        const int needed = (end - 1) / local.pageLen + 1;
        if (needed <= int(local.pageIndex.size())) continue;
        updates.push_back({&local, local.pageIndex.size()});
        if (!pool->TryExtendFreePages(local.pageIndex, needed, spare)) {
            updates.pop_back();
            return false;
        }
    }
    return true;
}

// Called with historyMutex held, after every owner has submitted its real next
// proposal on the device. Only private, already-reserved positions may be written.
// Full KV stays beyond the logical end. SWA writes to its verification staging area.
void NaiveN05FlashModel::QueueContinuedVerification(const std::vector<std::unique_ptr<DraftRound>> &rounds,
        TargetCapture &capture) {
    if (!canQueueAnotherVerify ||
        saveHistoryChat || HasPDResidentPrefixCache() || sparseKv ||
        !attentionParallel || AttentionTPSize() != 1 || tpPagedCaches.size() != tpDevices.size() ||
        !capture.ringVerify || capture.packedRows.size() != rounds.size()) return;
    std::lock_guard<std::mutex> lock(queuedVerificationMutex);
    auto &dp = *attentionParallel;
    const auto &plan = dp.servingPlan;
    auto graph = plan.graph.lock();
    const int ranks = tpDevices.size(), width = draftTokens + 1;
    const bool inherited = !capture.ownerVerifySlots.empty();
    const uint64_t epoch = tpCacheEpoch.load();
    if (queuedVerification || !graph || !graph->captured || graph->disabled ||
        (inherited ? capture.verifyLayoutEpoch != epoch || capture.ownerVerifySlots.size() != rounds.size() :
         !plan.valid || plan.epoch != epoch || plan.requests.size() != rounds.size()) ||
        graph->sequenceRows.empty() || graph->sequenceRows.front() != width ||
        capture.ownerLogitsReady.size() != size_t(ranks) ||
        draftBatchStorage->gatheredHeadBuffers.size() != size_t(ranks)) return;
    int requiredOwners = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &worker = *draftBatchStorage->tpRanks[rank];
        const int nSlots = int(worker.ownerReplay.slots.size());
        if (nSlots > 0 && !draftBatchStorage->gatheredHeadBuffers[rank]) return;
        requiredOwners = std::max(requiredOwners, nSlots);
    }
    if (requiredOwners <= 0) return;
    const auto bindingGraph = graph;
    const int originalSlots = graph->rows / width;
    if (originalSlots % ranks || !tpServingState || !dp.servingTransfer) return;
    int requiredLength = 0;
    for (const auto &r : rounds) {
        if (r->oldLength < 0 || r->oldLength > max_positions - 2 * width) return;
        requiredLength = std::max(requiredLength, r->oldLength + 2 * width);
    }
    for (const auto &arrivals : verifiedDraftArrivals) for (const auto &r : arrivals) {
        if (r.length < 1 || r.length - 1 > max_positions - width) return;
        requiredLength = std::max(requiredLength, r.length - 1 + width);
    }
    const auto shape = DecodeGraphBatch::Select(requiredOwners * ranks, tpServingState->batchBuckets);
    if (!shape) return;
    if (shape.graphRows != originalSlots || requiredLength > graph->capacity) {
        auto next = tpServingState->FindGraph(shape.graphRows, requiredLength);
        if (!next || !bindingGraph->SharesServingBindings(*next)) return;
        graph = next;
    }
    const int slots = graph->rows / width;
    const bool resized = slots != originalSlots;
    std::vector<std::vector<int>> privateSlots;
    std::vector<int> tokenOwners;
    if (resized) {
        privateSlots.resize(ranks);
        tokenOwners.resize(graph->rows);
        for (int rank = 0; rank < ranks; ++rank) {
            auto &seqs = privateSlots[rank];
            for (int seq = rank; seq < slots; seq += ranks) {
                seqs.push_back(seq);
                std::fill_n(tokenOwners.begin() + seq * width, width, rank);
            }
        }
    }
    const auto sequencesFor = [&](int rank) -> const std::vector<int> & {
        return resized ? privateSlots[rank] : dp.servingGroups[rank].sequenceIndices;
    };
    auto frame = std::make_shared<QueuedVerification>();
    frame->graph = graph;
    frame->bindingGraph = bindingGraph;
    frame->epoch = epoch;
    frame->privateLayout = inherited || graph != bindingGraph;
    frame->features = capture.packedRows;
    frame->done = capture.ownerLogitsReady;
    frame->featuresReady.resize(ranks);
    for (int rank = 0; rank < ranks; ++rank) frame->featuresReady[rank] = graph->ranks[rank]->storage->gatherReady;
    const int vocab = frame->vocab = rounds.front()->vocab;
    std::vector<FastllmMtpVerifyRow> sources(slots, {nullptr, nullptr, 0, 0, 0, -1});
    std::vector<void *> ready;
    std::vector<FastllmCudaLogitShard> shards;
    std::vector<std::vector<FastllmCudaLogitRows>> destinations(ranks);
    std::vector<std::vector<FastllmNaiveBindingPatch>> patches(ranks);
    std::vector<std::vector<FastllmNaiveBindingPatch>> restore(ranks);
    std::vector<std::vector<int>> retiringSlots(ranks);
    struct CacheRow { const std::vector<std::pair<Data, Data>> *kv; int past, width; };
    std::vector<int> originalLocal(originalSlots, -1), rowForPhysical(slots, -1);
    std::vector<std::vector<CacheRow>> bindRows(ranks);
    std::vector<std::shared_ptr<DraftWorkspace>> proposals(ranks);
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &r = *graph->ranks[rank];
        const auto &worker = *draftBatchStorage->tpRanks[rank];
        const auto &scratch = *r.storage;
        const auto range = tpVocabRanges[rank];
        const size_t localBytes = sequencesFor(rank).size() * width * sizeof(int);
        const auto &sequences = sequencesFor(rank);
        bindRows[rank].resize(sequences.size());
        const auto &original = dp.servingGroups[rank].sequenceIndices;
        for (size_t local = 0; local < original.size(); ++local) originalLocal.at(original[local]) = local;
        const int predicted = worker.ownerReplay.slots.size();
        if (dp.runtime.Layout().AttentionOwner(rank) != rank || sequencesFor(rank).empty() ||
            !frame->done[rank] ||
            !r.exec || r.draftVerification || !scratch.gatherReady || !scratch.buffers.logitsBf16.cudaData ||
            scratch.buffers.logitsBf16.expansionBytes < (graph->replicatedLmHead
                ? size_t(sequencesFor(rank).size() * width) * vocab * 2
                : size_t(graph->rows) * (range.second - range.first) * 2) ||
            scratch.cacheDirty || scratch.mapsDirty || !dp.servingRanks[rank].positions.cudaData ||
            !dp.servingRanks[rank].liveKeys.cudaData || dp.servingRanks[rank].positions.expansionBytes < localBytes ||
            dp.servingRanks[rank].liveKeys.expansionBytes < localBytes) return;
        shards.push_back({static_cast<const uint16_t *>(scratch.buffers.logitsBf16.cudaData), range.first,
                          range.second - range.first});
        if (predicted == 0) {
            frame->seeds.push_back(0);
            frame->hasSeed.push_back(0);
            continue;
        }
        if (!worker.ownerReplay.previewExec || !worker.gatheredHeadReady) return;
        const auto &sampler = *draftSamplingRanks[rank];
        if (!sampler.samplingTarget.cudaData ||
            sampler.samplingTarget.expansionBytes < size_t(predicted) * width * vocab * sizeof(float)) return;
        for (const auto &variant : sampler.bucketProposals) {
            const auto &p = variant->sampling;
            if (p.rows == predicted && p.steps == draftTokens && p.idsReady && p.hostIds &&
                !p.graphs.empty() && p.graphs.front().exec == worker.ownerReplay.previewExec) {
                proposals[rank] = variant;
                break;
            }
        }
        if (!proposals[rank]) return;
        ready.push_back(worker.gatheredHeadReady);
        frame->seeds.push_back(worker.ownerReplay.previewSeed);
        frame->hasSeed.push_back(1);
    }
    // Preserve surviving owner-local KV slots. On shrink, move only the
    // survivors beyond the new graph boundary into holes on the same GPU.
    std::vector<int> placement(rounds.size(), -1), freeSlot(ranks);
    std::vector<std::vector<char>> occupied(ranks, std::vector<char>(slots / ranks));
    for (size_t i = 0; i < rounds.size(); ++i) {
        const int rank = rounds[i]->samplingRank;
        const int previous = inherited ? capture.ownerVerifySlots[i] : originalLocal.at(i);
        if (rank < 0 || rank >= ranks || previous < 0) return;
        if (previous >= slots / ranks) continue;
        if (occupied[rank][previous]) return;
        placement[i] = previous;
        occupied[rank][previous] = true;
    }
    for (size_t i = 0; i < rounds.size(); ++i) if (placement[i] < 0) {
        int rank = rounds[i]->samplingRank;
        int &slot = freeSlot[rank];
        while (slot < slots / ranks && occupied[rank][slot]) ++slot;
        if (slot == slots / ranks) return;
        occupied[rank][slot] = true;
        placement[i] = slot;
    }
    std::vector<int> nextOwnerRow(ranks);
    for (size_t i = 0; i < rounds.size(); ++i) {
        auto &r = *rounds[i];
        if (!r.targetPayloadWritten || !r.submittedBody || !r.continuationReady || !r.proposalOwner || r.proposalRow < 0 ||
            r.config.output_token_least > 0 || !r.bodyOwnerKey ||
            r.oldLength < 0 || r.oldLength > std::min(graph->capacity, max_positions) - 2 * width ||
            r.limit != draftTokens || r.samplingRank < 0 || r.continuationSlot < 0 ||
            r.bodyOwnerKey->empty() || !r.targetLogits || !r.targetLogits->cudaData) return;
        const auto *key = &r.bodyOwnerKey->front().first;
        if (!key->kvStorageOwner || key->dims.size() != 3 || key->dims[1] != r.oldLength ||
            (!inherited && (plan.requests[i].key != key || plan.requests[i].length != r.oldLength))) return;
        auto &worker = *draftBatchStorage->tpRanks[r.samplingRank];
        const int local = nextOwnerRow[r.samplingRank]++;
        const int targetSlot = placement[i];
        const auto &sequences = sequencesFor(r.samplingRank);
        if (!proposals[r.samplingRank] || local >= int(worker.ownerReplay.slots.size()) ||
            targetSlot < 0 || targetSlot >= int(sequences.size())) return;
        auto &p = proposals[r.samplingRank]->sampling;
        const int physical = sequences[targetSlot];
        if (physical < 0 || physical >= slots || sources[physical].ids) return;
        const auto &slot = worker.ownerReplay.slots[local];
        if (r.maxAccepted == 0) retiringSlots[r.samplingRank].push_back(targetSlot);
        if (slot.owner.get() != &r.context || slot.lease != key->kvStorageOwner ||
            p.steps != draftTokens || p.rows != int(worker.ownerReplay.slots.size()) ||
            !p.hostIds || !p.idsReady || !r.targetLogits->cudaData) return;
        frame->rows.push_back({key, slot.owner, slot.lease, proposals[r.samplingRank], r.samplingRank,
                               local, r.config.temperature, physical, targetSlot, -1, -1, r.config.tool_call_grammar});
        rowForPhysical[physical] = i;
        bindRows[r.samplingRank][targetSlot] = {r.bodyOwnerKey, r.oldLength, 2 * width};
        sources[physical] = {static_cast<const float *>(p.ids.cudaData) + local,
            static_cast<const int *>(worker.continuation.cudaData) + size_t(2) * r.continuationSlot,
            p.rows, width, 0, -1};
        destinations[r.samplingRank].push_back({static_cast<float *>(r.targetLogits->cudaData),
                                                (graph->replicatedLmHead ? targetSlot : physical) * width, width});
    }
    // A spare or retiring physical slot already has its collective row mapping.
    // The temporary target and its subsequent SWA commit both restore the caller's table.
    bool arrivalsRawBf16Ok = true;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &worker = *draftBatchStorage->tpRanks[rank];
        const auto &slots = worker.ownerReplay.slots;
        if (int(slots.size()) == nextOwnerRow[rank]) continue;
        if (rank >= int(verifiedDraftArrivals.size()) || tpPagedCaches.empty()) return;
        const auto &newcomers = verifiedDraftArrivals[rank];
        frame->privateLayout = true;
        int spare = 0;
        const auto &p = proposals[rank]->sampling;
        for (int local = nextOwnerRow[rank]; local < int(slots.size()); ++local) {
            const auto &slot = slots[local];
            auto it = std::find_if(newcomers.begin(), newcomers.end(), [&](const auto &a) { return a.owner == slot.owner; });
            if (it == newcomers.end() || it->lease != slot.lease || it->temperature <= 0 ||
                it->cache->size() != size_t(block_cnt) || it->cache->empty()) return;
            const auto &key = it->cache->front().first;
            const int past = it->length - 1;
            const auto &sequence = sequencesFor(rank);
            while (spare < int(sequence.size()) && bindRows[rank][spare].kv) ++spare;
            int targetSlot = spare;
            if (targetSlot == int(sequence.size())) {
                if (retiringSlots[rank].empty()) return;
                targetSlot = retiringSlots[rank].back();
                retiringSlots[rank].pop_back();
                // If the predicted retirement is wrong the live identity check rejects the frame.
                frame->rows.at(rowForPhysical.at(sequence[targetSlot])).key = nullptr;
            }
            const int physical = sequence[targetSlot];
            if (key.kvStorageOwner != slot.lease || key.dims.size() != 3 || key.dims[1] != past ||
                past < 0 || past > std::min(max_positions, graph->capacity) - width) return;
            bindRows[rank][targetSlot] = {it->cache, past, width};
            arrivalsRawBf16Ok = arrivalsRawBf16Ok && !it->grammar && (it->topK <= 0 || it->topK >= vocab);
            frame->rows.push_back({&key, slot.owner, slot.lease, proposals[rank], rank, local,
                it->temperature, physical, targetSlot, it->anchor, past, it->grammar, it->grammarState});
            frame->features.emplace_back();
            sources[physical] = {static_cast<const float *>(p.ids.cudaData) + local, nullptr, p.rows, width, past, -1};
            auto *output = static_cast<float *>(draftSamplingRanks[rank]->samplingTarget.cudaData);
            destinations[rank].push_back({output + size_t(local) * width * vocab,
                                          (graph->replicatedLmHead ? targetSlot : physical) * width, width});
        }
    }
    if (maxBatch > 0 && std::count_if(frame->rows.begin(), frame->rows.end(),
            [](const auto &row) { return row.key != nullptr; }) > maxBatch) return;
    for (const auto *key : deferredVerifyKeys)
        if (std::none_of(frame->rows.begin() + rounds.size(), frame->rows.end(),
                [&](const auto &row) { return row.key == key; })) return;
    std::vector<int> reserve(rounds.size(), 2 * width);
    const bool originalFits = !inherited && !resized && plan.CanAppend(&reserve);
    if (!inherited && !originalFits) frame->privateLayout = true;
    if (frame->privateLayout) {
        std::vector<char> canonical(slots);
        if (!originalFits && plan.valid && plan.epoch == epoch) {
            std::lock_guard<std::mutex> guard(tpRequestMutex);
            for (const auto &row : frame->rows) {
                const auto &original = dp.servingGroups[row.rank].sequenceIndices;
                if (!row.key || row.targetSlot >= int(original.size()) ||
                    original[row.targetSlot] >= int(plan.requests.size())) continue;
                const auto &saved = plan.requests[original[row.targetSlot]];
                const auto &binding = bindRows[row.rank][row.targetSlot];
                auto id = tpRequestIds.find(row.key);
                canonical[row.physical] = saved.key == row.key && id != tpRequestIds.end() &&
                    saved.identity == id->second && saved.ownerDevice == tpDevices[row.rank] &&
                    saved.reservedUntil >= binding.past + binding.width;
            }
        }
        std::vector<char> bound(ranks);
        std::vector<std::vector<PageTableUpdate>> appended(ranks);
        auto bindRank = [&](int rank) {
            const auto &r = *graph->ranks[rank];
            const auto &s = *r.storage;
            if (!r.features.packedOutput || !r.features.packedOutput->cudaData ||
                s.buffers.cacheTable != s.cacheTable.cudaData || !s.inputStorage.cudaData) return;
            bool shared = false;
            for (const auto &pool : tpPagedCaches.at(rank)) if (pool) {
                std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                if (pool->HasSharedPages()) { shared = true; break; }
            }
            std::vector<FastllmNaiveBindingPatch> swaPatches, swaRestore;
            int last = 0;
            for (int local = 0; local < int(bindRows[rank].size()); ++local) {
                const auto &row = bindRows[rank][local];
                if (row.kv) last = local + 1;
                if (originalFits && (!row.kv || row.width == 2 * width)) continue;
                if (!shared && canonical[sequencesFor(rank)[local]]) continue;
                for (int layer = 0; layer < block_cnt; ++layer) {
                    const int columns = HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4;
                    const int offset = layer * s.buffers.tableRows * (HasSeparateIndexer() ? 8 : 4) + local * columns;
                    if (offset < 0 || size_t(offset + columns) > s.hostCache.size()) return;
                    FastllmNaiveBindingPatch patch{offset, columns, {}};
                    if (row.kv) {
                        const auto &kv = row.kv->at(layer);
                        const int reserve = slidingLayers[layer] ? width : row.width;
                        auto read = [&] {
                            return ReadServingCacheBindings(kv.first, kv.second, rank, layer, row.past, reserve,
                                                            width, true, false, shared, patch.pointers);
                        };
                        if (!read() && (slidingLayers[layer] || !ExtendPrivateVerifyPages(kv, rank,
                                row.past + reserve, int(bindRows[rank].size()), appended[rank]) || !read())) return;
                    }
                    if (std::equal(patch.pointers, patch.pointers + columns, s.hostCache.begin() + offset)) continue;
                    FastllmNaiveBindingPatch previous{offset, columns, {}};
                    std::copy_n(s.hostCache.begin() + offset, columns, previous.pointers);
                    patches[rank].push_back(patch);
                    restore[rank].push_back(previous);
                    if (slidingLayers[layer]) {
                        swaPatches.push_back(patch);
                        swaRestore.push_back(previous);
                    }
                }
            }
            if (!last) {
                bound[rank] = true;
                return;
            }
            auto node = s.commitGraphs.lower_bound(last);
            if (node == s.commitGraphs.end()) return;
            std::shared_ptr<std::function<void(bool)>> apply;
            if (!swaPatches.empty()) {
                apply = std::make_shared<std::function<void(bool)>>(
                    [table = s.cacheTable.cudaData, active = std::move(swaPatches), original = std::move(swaRestore)](bool install) {
                        FastllmCudaNaivePatchKVSlots(table, install ? active : original);
                    });
            }
            const auto *packed = static_cast<const uint16_t *>(r.features.packedOutput->cudaData);
            auto *pairs = static_cast<int *>(s.inputStorage.cudaData);
            for (size_t i = 0; i < frame->rows.size(); ++i) {
                const auto &row = frame->rows[i];
                if (row.rank != rank || !row.key) continue;
                auto &f = frame->features[i];
                f.data = packed + size_t(row.targetSlot) * width * draftTargetLayers.size() * embed_dim;
                f.device = tpDevices[rank]; f.targetRows = last; f.paddingAfter = 0;
                f.targetPair = pairs + 2 * row.targetSlot; f.targetCommit = node->second;
                f.sparseTargetTable = pairs; f.sparseTargetRows = node->first; f.bindTargetCommit = apply;
            }
            bound[rank] = true;
        };
        // These workers own a separate stream. Publish newly appended indices even
        // if another row requires fallback, without waiting on the active draft stream.
        std::vector<std::exception_ptr> errors(ranks);
        tpWorkers.Run(tpDevices, [&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            try {
                bindRank(rank);
            } catch (...) {
                UploadPagedCacheTables(appended[rank]);
                throw;
            }
            UploadPagedCacheTables(appended[rank]);
        }, errors);
        for (auto error : errors) if (error) std::rethrow_exception(error);
        if (std::find(bound.begin(), bound.end(), 0) != bound.end()) return;
    }
    try {
        // The previous proposal has already been materialized into its CPU round.
        // Snapshot the next proposal independently of when the target completes.
        draftTP->Run([&](int rank) {
            if (!proposals[rank]) return;
            auto &p = proposals[rank]->sampling;
            AssertInFastLLM(FastllmCudaMtpReadDraftIdsAsync(static_cast<const float *>(p.ids.cudaData) + p.rows,
                size_t(draftTokens) * p.rows, p.hostIds, p.idsReady), "Cannot snapshot continued proposals.");
        });
        if (resized) dp.servingTransfer->ResetForReplay(parallel::RowPartition(ranks, tokenOwners));
        dp.runtime.Enqueue([&](int rank, int) {
            if (resized) dp.servingTransfer->PublishReplayRows(rank);
            auto &r = *graph->ranks[rank];
            auto &buf = r.storage->buffers;
            auto &local = dp.servingRanks[rank];
            auto map = sources;
            const auto &seqs = sequencesFor(rank);
            for (size_t i = 0; i < seqs.size(); ++i) map.at(seqs[i]).localSlot = i;
            for (auto event : ready) FastllmCudaCurrentThreadStreamWaitEvent(event);
            FastllmCudaNaivePatchKVSlots(r.storage->cacheTable.cudaData, patches[rank]);
            AssertInFastLLM(FastllmCudaMtpGatherVerifyInputs(static_cast<float *>(buf.inputIds.cudaData),
                static_cast<float *>(buf.positions.cudaData), static_cast<int *>(buf.liveKeys.cudaData),
                static_cast<float *>(local.positions.cudaData), static_cast<int *>(local.liveKeys.cudaData),
                map.data(), slots, seqs.size(), width, vocab), "Cannot bind continued target.");
            AssertInFastLLM(FastllmCudaGraphLaunch(r.exec), "Cannot enqueue continued target.");
            FastllmCudaNaivePatchKVSlots(r.storage->cacheTable.cudaData, restore[rank]);
            FastllmCudaEventRecordCurrentThread(r.storage->gatherReady);
        });
        if (resized) dp.servingTransfer->ResetForReplay(dp.servingRows);
        const int smallLimit = (FastllmCudaRuntimeArch() == 103 && DeviceContinuationEnabled())
            ? 0 : kFastllmMtpSmallRejectionMaxBatch;
        const bool noSmallOwner = std::all_of(destinations.begin(), destinations.end(), [&](const auto &d) {
            return d.empty() || int(d.size()) > smallLimit;
        });
        frame->rawBf16Logits = noSmallOwner && vocab >= 16384 && (vocab & 7) == 0 &&
            arrivalsRawBf16Ok &&
            std::all_of(rounds.begin(), rounds.end(), [&](const auto &r) {
                return !r->greedy && !r->config.tool_call_grammar &&
                       (r->config.top_k <= 0 || r->config.top_k >= vocab);
            });
        const bool gatherRaw = frame->rawBf16Logits;
        const bool replicatedHead = graph->replicatedLmHead;
        const bool directBf16 = replicatedHead && gatherRaw && DeviceContinuationEnabled() &&
            std::all_of(destinations.begin(), destinations.end(), [](const auto &d) {
                return d.empty() || int(d.size()) <= kFastllmMtpMaxTargetSlotMap;
            }) &&
            std::all_of(proposals.begin(), proposals.end(), [](const auto &p) {
                return !p || !p->sampling.constrained;
            });
        frame->directBf16Logits = directBf16;
        dp.runtime.Enqueue([&](int rank, int) {
            if (resized) dp.servingTransfer->PublishReplayRows(rank);
            const auto &dst = destinations[rank];
            if (replicatedHead) {
                FastllmCudaCurrentThreadStreamWaitEvent(graph->ranks[rank]->storage->gatherReady);
                if (!directBf16 && !dst.empty()) {
                    const FastllmCudaLogitShard localShard{
                        static_cast<const uint16_t *>(graph->ranks[rank]->storage->buffers.logitsBf16.cudaData),
                        0, vocab};
                    AssertInFastLLM((gatherRaw ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                                        &localShard, 1, dst.data(), dst.size(), vocab),
                                    "Cannot gather continued replicated verification.");
                }
            } else {
                for (const auto &r : graph->ranks) FastllmCudaCurrentThreadStreamWaitEvent(r->storage->gatherReady);
                if (!dst.empty()) {
                    std::vector<FastllmCudaLogitShard> rotated(ranks);
                    for (int i = 0; i < ranks; ++i) rotated[i] = shards[(rank + i) % ranks];
                    AssertInFastLLM((gatherRaw ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                                        rotated.data(), ranks, dst.data(), dst.size(), vocab),
                                    "Cannot gather continued verification.");
                }
            }
            FastllmCudaEventRecordCurrentThread(frame->done[rank]);
        });
    } catch (...) {
        if (resized) dp.servingTransfer->ResetForReplay(dp.servingRows);
        dp.servingPlan.valid = false;
        for (int rank = 0; rank < ranks; ++rank)
            if (!patches[rank].empty()) graph->ranks[rank]->storage->cacheDirty = true;
        for (int device : tpDevices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
        FastllmCudaSetDevice(tpDevices.front());
        throw;
    }
    queuedVerification = std::move(frame);
}

// Runs before the next forward can reuse proposal scratch or change target bindings.
bool NaiveN05FlashModel::AdoptContinuedVerification(const std::vector<std::unique_ptr<DraftRound>> &rounds,
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches, TargetCapture &capture) {
    std::lock_guard<std::mutex> history(historyMutex);
    std::lock_guard<std::mutex> lock(queuedVerificationMutex);
    const auto &frame = queuedVerification;
    if (!frame) return false;
    auto discard = [&] {
        for (auto e : frame->done) FastllmCudaEventSynchronize(e);
        queuedVerification.reset();
        return false;
    };
    if (frame->graph->sequenceRows.empty() || frame->graph->sequenceRows.front() != draftTokens + 1 ||
        frame->rows.size() < rounds.size() || caches.size() != rounds.size() ||
        (!attentionParallel->servingPlan.valid && !frame->privateLayout) ||
        attentionParallel->servingPlan.graph.lock() != frame->bindingGraph) return discard();
    std::unordered_map<const Data *, int> byKey;
    for (size_t i = 0; i < frame->rows.size(); ++i)
        if (frame->rows[i].key) byKey.emplace(frame->rows[i].key, i);
    std::vector<int> sources;
    bool compact = frame->rows.size() != rounds.size();
    for (size_t i = 0; i < rounds.size(); ++i) {
        const auto &r = *rounds[i];
        auto it = byKey.find(&caches[i]->front().first);
        if (it == byKey.end()) return discard();
        const auto &saved = frame->rows[it->second];
        sources.push_back(it->second);
        compact |= it->second != int(i) || saved.physical != int(i);
        const auto &ctx = r.context;
        const bool matchesAnchor = saved.promptAnchor >= 0 ?
            saved.promptAnchor == r.anchor && saved.promptLength == r.oldLength :
            ctx.verifyContinuation.round == ctx.rounds && ctx.verifyContinuation.position == r.oldLength &&
            ctx.verifyContinuation.anchor == r.anchor;
        if (&ctx != saved.owner.get() || saved.key != &caches[i]->front().first ||
            saved.lease != saved.key->kvStorageOwner || r.limit != draftTokens || !r.deferIds ||
            r.config.tool_call_grammar != saved.grammar || (saved.promptAnchor >= 0 && saved.grammar &&
             r.config.tool_call_grammar_state != saved.promptGrammarState) ||
            r.config.output_token_least > 0 || r.config.temperature != saved.temperature ||
            r.config.IsSimpleGreedy() || !matchesAnchor ||
            saved.key->dims[1] != r.oldLength || !ctx.pending.empty()) return discard();
    }
    std::vector<int> rankActive(tpDevices.size());
    for (int index : sources) ++rankActive[frame->rows[index].rank];
    std::vector<int> valid(tpDevices.size());
    draftTP->Run([&](int rank) {
        if (!frame->hasSeed[rank]) {
            valid[rank] = (rankActive[rank] == 0);
            return;
        }
        const auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
        valid[rank] = queued.bucket && !queued.consumed && frame->seeds[rank] == FastllmCudaPeekDraftSamplingSeed();
    });
    if (std::find(valid.begin(), valid.end(), 0) != valid.end()) return discard();
    // The current target graph is already running. Give page-table updates this
    // full compute window, so crossing a page in the next few rounds does not
    // make the proposal and verification wait for host-to-device copies.
    const auto firstFull = std::find(slidingLayers.begin(), slidingLayers.end(), 0);
    if (firstFull != slidingLayers.end()) {
        const int layer = firstFull - slidingLayers.begin();
        const int limit = std::min(max_positions, tokensLimit > 0 ? tokensLimit : INT_MAX);
        struct PendingRow { size_t row; int end; };
        std::vector<std::vector<PendingRow>> pending(tpDevices.size());
        bool any = false;
        for (size_t i = 0; i < rounds.size(); ++i) {
            const int rank = frame->rows[sources[i]].rank;
            const auto &key = caches[i]->at(layer).first;
            auto it = key.multiDeviceDatas.find(tpDevices[rank]);
            if (it == key.multiDeviceDatas.end() || !it->second || !it->second->isPagedKVCache) continue;
            const auto &cache = *it->second;
            const int end = int(std::min<int64_t>(limit, int64_t(rounds[i]->oldLength) + 4 * (draftTokens + 1)));
            if (cache.pageLen > 0 && int64_t(cache.pageIndex.size()) * cache.pageLen < end) {
                pending[rank].push_back({i, end});
                any = true;
            }
        }
        if (any) {
            const int spare = WindowRequestsPerGroup(maxBatch);
            std::vector<std::exception_ptr> errors(tpDevices.size());
            tpWorkers.Run(tpDevices, [&](int rank) {
                if (pending[rank].empty()) return;
                FastllmCudaSetDevice(tpDevices[rank]);
                std::vector<PageTableUpdate> updates;
                try {
                    for (const auto &p : pending[rank])
                        for (int l = layer; l < block_cnt; ++l)
                            if (!slidingLayers[l])
                                ExtendPrivateVerifyPages(caches[p.row]->at(l), rank, p.end, spare, updates);
                } catch (...) {
                    UploadPagedCacheTables(updates);
                    throw;
                }
                UploadPagedCacheTables(updates);
            }, errors);
            for (auto error : errors) if (error) std::rethrow_exception(error);
        }
    }
    std::vector<int> counts(tpDevices.size());
    for (int index : sources) ++counts[frame->rows[index].rank];
    for (size_t rank = 0; rank < counts.size(); ++rank) {
        auto &views = draftSamplingRanks[rank]->samplingTargetViews;
        if (views.size() < size_t(counts[rank])) views = std::vector<Data>(counts[rank]);
    }
    // Determine per-rank eligibility for zero-copy target slot indirection / direct replicated BF16.
    std::vector<char> rankSlotMapOk(counts.size(), 0);
    std::vector<char> rankDirectOk(counts.size(), 0);
    if ((compact || frame->directBf16Logits) && DeviceContinuationEnabled() && frame->vocab >= 16384) {
        const bool sm103Direct = FastllmCudaRuntimeArch() == 103 && DeviceContinuationEnabled();
        for (size_t rank = 0; rank < counts.size(); ++rank) {
            const char ok = counts[rank] > 0 && counts[rank] <= kFastllmMtpMaxTargetSlotMap &&
                (sm103Direct || !FastllmMtpUsesSmallRejection(counts[rank], draftTokens, frame->vocab));
            if (compact) rankSlotMapOk[rank] = ok;
            if (frame->directBf16Logits) rankDirectOk[rank] = ok;
        }
        for (size_t i = 0; i < rounds.size(); ++i) {
            const auto &r = *rounds[i];
            const auto &saved = frame->rows[sources[i]];
            if (r.greedy || r.config.tool_call_grammar ||
                (r.config.top_k > 0 && r.config.top_k < frame->vocab)) {
                rankSlotMapOk[saved.rank] = 0;
                rankDirectOk[saved.rank] = 0;
            }
            if (saved.proposal && saved.proposal->sampling.constrained)
                rankDirectOk[saved.rank] = 0;
        }
    }
    std::fill(counts.begin(), counts.end(), 0);
    std::vector<std::vector<FastllmCudaLogitRows>> selected(tpDevices.size());
    std::vector<TargetCapture::FeatureRows> features;
    if ((frame->privateLayout || compact) && frame->epoch == tpCacheEpoch.load()) {
        capture.verifyLayoutEpoch = frame->epoch;
        for (int index : sources) capture.ownerVerifySlots.push_back(frame->rows[index].targetSlot);
    }
    for (size_t i = 0; i < rounds.size(); ++i) {
        auto &r = *rounds[i];
        const auto &saved = frame->rows[sources[i]];
        const auto &p = saved.proposal->sampling;
        const int local = counts[saved.rank]++;
        if (!local) FastllmCudaEventSynchronize(p.idsReady);
        // The gather above is still in flight. Only the small proposal mirror
        // is needed to publish tokens and to stage the next rejection sampler.
        r.proposed.resize(draftTokens);
        r.vocab = frame->vocab;
        for (int step = 0; step < draftTokens; ++step) {
            float id = p.hostIds[step * p.rows + saved.local];
            AssertInFastLLM(id >= 0 && id < r.vocab && id == int(id), "Invalid continued proposal.");
            r.proposed[step] = int(id);
        }
        r.proposalOwner = saved.proposal;
        r.proposalRow = saved.local;
        r.proposalOffset = size_t(saved.local) * draftTokens * r.vocab;
        r.samplingRank = saved.rank;
        const bool useDirect = rankDirectOk[saved.rank] != 0;
        const bool useSlotMap = !useDirect && rankSlotMapOk[saved.rank] != 0;
        const int targetSlot = useDirect ? saved.targetSlot : (useSlotMap ? saved.local : local);
        r.targetLogitSlot = useDirect ? saved.targetSlot : (useSlotMap ? saved.local : -1);
        r.targetLogits = &draftSamplingRanks[saved.rank]->samplingTargetViews.at(local);
        if (useDirect) {
            r.targetLogits->FakeFrom(frame->graph->ranks[saved.rank]->storage->buffers.logitsBf16,
                                     size_t(saved.targetSlot) * (draftTokens + 1) * r.vocab * sizeof(uint16_t));
        } else {
            r.targetLogits->FakeFrom(draftSamplingRanks[saved.rank]->samplingTarget,
                                     size_t(targetSlot) * (draftTokens + 1) * r.vocab * sizeof(float));
        }
        r.targetLogits->Resize({draftTokens + 1, r.vocab});
        if (!useDirect && !useSlotMap && (frame->directBf16Logits || local != saved.local))
            selected[saved.rank].push_back({static_cast<float *>(r.targetLogits->cudaData),
                                            (frame->graph->replicatedLmHead ? saved.targetSlot : saved.physical) * (draftTokens + 1),
                                            draftTokens + 1});
        auto f = frame->features[sources[i]];
        if (compact && f.targetCommit && frame->epoch == tpCacheEpoch.load()) {
            // Keep the original slot for each survivor. Count zero makes the
            // commit kernel return before touching a retired row's KV pointer.
            const auto &storage = *frame->graph->ranks[saved.rank]->storage;
            const auto graph = storage.commitGraphs.lower_bound(f.targetRows);
            AssertInFastLLM(graph != storage.commitGraphs.end() && graph->second == f.targetCommit,
                            "Continued SWA commit table changed.");
            f.sparseTargetTable = static_cast<int *>(storage.inputStorage.cudaData);
            f.sparseTargetRows = graph->first;
            f.paddingAfter = 0;
        } else if (frame->epoch != tpCacheEpoch.load()) {
            f.targetPair = nullptr;
            f.targetCommit = nullptr;
            f.targetRows = f.paddingAfter = 0;
            f.bindTargetCommit.reset();
        }
        features.push_back(f);
        r.selection = SelectLogits(r.config, true);
        r.selection.count = 0; r.selection.cudaSampling = false; r.selection.cudaLogits = true;
    }
    const bool anyRepairGather = std::any_of(selected.begin(), selected.end(), [](const auto &v) { return !v.empty(); });
    if (compact || anyRepairGather) {
        // A terminal row can disappear from the scheduler before its deferred
        // publication releases the actual KV. Preserve its last device use even
        // after ownership of the rest of this frame passes to the next ticket.
        std::vector<char> live(frame->rows.size());
        for (int row : sources) live[row] = true;
        std::vector<std::shared_ptr<void>> fences(tpDevices.size());
        for (size_t i = 0; i < live.size(); ++i) {
            const auto &row = frame->rows[i];
            if (live[i] || !row.key) continue;
            auto &fence = fences[row.rank];
            if (!fence) {
                auto &worker = *draftBatchStorage->tpRanks[row.rank];
                fence = worker.RecordRetirement(frame->graph->ranks[row.rank]->storage->gatherReady);
            }
            retiringVerificationReads[row.key] = fence;
        }
        std::vector<FastllmCudaLogitShard> shards;
        for (size_t i = 0; i < tpDevices.size(); ++i) {
            const auto range = tpVocabRanges[i];
            shards.push_back({static_cast<const uint16_t *>(frame->graph->ranks[i]->storage->buffers.logitsBf16.cudaData),
                              range.first, range.second - range.first});
        }
        const bool repairRaw = frame->rawBf16Logits;
        const bool replicatedRepair = frame->graph->replicatedLmHead;
        attentionParallel->runtime.Enqueue([&](int rank, int) {
            if (selected[rank].empty()) return;
            const auto &rows = selected[rank];
            if (replicatedRepair) {
                const FastllmCudaLogitShard localShard{
                    static_cast<const uint16_t *>(frame->graph->ranks[rank]->storage->buffers.logitsBf16.cudaData),
                    0, rounds.front()->vocab};
                AssertInFastLLM((repairRaw ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                    &localShard, 1, rows.data(), rows.size(),
                    rounds.front()->vocab), "Cannot gather continued replicated verification after compaction.");
            } else {
                AssertInFastLLM((repairRaw ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                    shards.data(), shards.size(), rows.data(), rows.size(),
                    rounds.front()->vocab), "Cannot gather continued verification after compaction.");
            }
            FastllmCudaEventRecordCurrentThread(frame->done[rank]);
        });
    }
    capture.rawBf16Logits = frame->rawBf16Logits;
    capture.ownerDirectBf16Logits.assign(tpDevices.size(), nullptr);
    if (frame->directBf16Logits) {
        for (size_t rank = 0; rank < tpDevices.size(); ++rank)
            if (rankDirectOk[rank])
                capture.ownerDirectBf16Logits[rank] = &frame->graph->ranks[rank]->storage->buffers.logitsBf16;
    }
    draftTP->Run([&](int rank) {
        if (!frame->hasSeed[rank]) return;
        auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
        queued.consumed = true;
        queued.previewExec = nullptr;
        FastllmCudaNextDraftSamplingSeed();
    });
    draftBatchStorage->projectedHeadRows.clear();
    draftBatchStorage->gatheredHeadBuffers.clear();
    draftBatchStorage->replicatedHeadProjected = false;
    capture.consumePacked = capture.ringVerify = true;
    capture.packedRows = std::move(features);
    capture.ownerLogitsReady = frame->done;
    capture.ownerFeaturesReady = frame->featuresReady;
    queuedVerification.reset();
    return true;
}
#endif

void NaiveN05FlashModel::DrainContinuedVerification(const Data *key) {
#ifdef USE_CUDA
    // An already submitted GPU read must drain even if graph mode was disabled.
    std::lock_guard<std::mutex> lock(queuedVerificationMutex);
    if (key) {
        auto it = retiringVerificationReads.find(key);
        if (it != retiringVerificationReads.end()) {
            FastllmCudaEventSynchronize(it->second.get());
            retiringVerificationReads.erase(it);
        }
    }
    if (!queuedVerification) return;
    if (key) {
        for (auto &row : queuedVerification->rows) if (row.key == key) {
            // Only this owner can read this request's KV. Peers gather its
            // graph-owned logits and can finish after the slot has been released.
            FastllmCudaEventSynchronize(queuedVerification->graph->ranks[row.rank]->storage->gatherReady);
            row.key = nullptr;
            row.owner.reset();
            row.lease.reset();
            return;
        }
        return;
    }
    for (auto event : queuedVerification->done) FastllmCudaEventSynchronize(event);
    queuedVerification.reset();
#endif
}

// Remove only the scheduler's references. The physical pages and SWA slot travel
// together to the owner that waits for their last target read.
bool NaiveN05FlashModel::RetireVerifiedWindow(ResponseContext &context) {
#ifdef USE_CUDA
    if (!DeviceContinuationEnabled() || (!context.isEnding && !context.isAbort) ||
        context.pastKeyValues.empty() || !IsPDDecode() || !draftBatchStorage ||
        context.pastKeyValues.front().first.kvStorageOwner == nullptr || sparseKv ||
        HasPDResidentPrefixCache()) return false;
    const auto *key = &context.pastKeyValues.front().first;
    std::lock_guard<std::mutex> lock(queuedVerificationMutex);
    auto prior = retiringVerificationReads.find(key);
    auto *row = static_cast<QueuedVerification::Row *>(nullptr);
    if (queuedVerification) for (auto &r : queuedVerification->rows) if (r.key == key) { row = &r; break; }
    if (!row && prior == retiringVerificationReads.end()) return false;
    const auto window = std::static_pointer_cast<WindowLease>(key->kvStorageOwner);
    if (!window || window->slots != activeWindowSlots || window->id < 0 || attentionDP != int(tpDevices.size()))
        return false;
    const int rank = window->id % attentionDP;
    if (row && row->rank != rank) return false;
    auto &worker = *draftBatchStorage->tpRanks.at(rank);
    if (!worker.continuationStream) return false;
    void *done = row ? queuedVerification->graph->ranks[rank]->storage->gatherReady : prior->second.get();
    // A request key belongs to at most one outstanding target generation.
    if (row && prior != retiringVerificationReads.end()) return false;
    struct Pages {
        std::shared_ptr<void> window;
        std::vector<Data *> leaves;
        ~Pages() { for (Data *leaf : leaves) delete leaf; }
    };
    auto pages = std::make_shared<Pages>();
    std::lock_guard<std::mutex> guard(worker.ownerReplay.mutex);
    if (!worker.retirements) worker.retirements = std::make_unique<DraftWorkspace::RetirementQueue>();
    pages->window = DetachWindowStorage(context, pages->leaves);
    DraftWorkspace::OwnerReplay::Slot hold{nullptr, -1, 0, pages};
    try {
        // A compacted row already owns the completion for this exact read.
        auto fence = row ? worker.RecordRetirement(done) : prior->second;
        worker.retirements->Add(worker.device, std::move(fence), hold);
    } catch (...) {
        FastllmCudaEventSynchronize(done);
        throw;
    }
    if (row) {
        row->key = nullptr;
        row->owner.reset();
        row->lease.reset();
    } else retiringVerificationReads.erase(prior);
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::FinishVerificationRetirements() {
#ifdef USE_CUDA
    DrainContinuedVerification();
    std::lock_guard<std::mutex> guard(queuedVerificationMutex);
    for (const auto &item : retiringVerificationReads) FastllmCudaEventSynchronize(item.second.get());
    retiringVerificationReads.clear();
    if (draftBatchStorage) {
        for (auto &worker : draftBatchStorage->tpRanks) if (worker) worker->retirements.reset();
        draftBatchStorage->retirements.reset();
    }
#endif
}

bool NaiveN05FlashModel::HasQueuedVerification(std::set<const Data *> &arrivals) {
    std::lock_guard<std::mutex> lock(queuedVerificationMutex);
#ifdef USE_CUDA
    if (queuedVerification) for (const auto &row : queuedVerification->rows)
        if (row.promptAnchor >= 0 && row.key) arrivals.insert(row.key);
#endif
    return bool(queuedVerification);
}

bool NaiveN05FlashModel::AcceptDraftOnOwners(std::vector<std::unique_ptr<DraftRound>> &rounds, Data &logits,
        const std::vector<int> *verifyLengths, TargetCapture *capture) {
#ifdef USE_CUDA
    if (draftTP && draftTP->dataParallel && !rounds.empty() &&
        std::all_of(rounds.begin(), rounds.end(), [](const auto &r) { return r->samplingRank >= 0; })) {
        const int ranks = draftTP->devices.size(), vocab = rounds.front()->vocab;
        std::vector<std::vector<DraftRound *>> groups(ranks);
        std::vector<std::vector<int>> offsets(ranks), indices(ranks);
        int offset = 0;
        for (size_t i = 0; i < rounds.size(); ++i) {
            auto &round = rounds[i];
            indices[round->samplingRank].push_back(i);
            groups[round->samplingRank].push_back(round.get());
            offsets[round->samplingRank].push_back(offset); offset += round->proposed.size() + 1;
        }
        // Attention DP writes directly to these destinations. Other target
        // layouts retain their normal gather and redistribute only at this boundary.
        if (!logits.dims.empty()) { ApplyDraftDevice(); FastllmCudaSyncCurrentThreadStream(); }
        // Replay the owner's existing graph after its masked KV write and before
        // the scheduler publishes target cache lengths. No sampling is advanced.
        std::vector<void *> bodyDone(ranks);
        auto queueNextBody = [&](int rank) {
            const auto &group = groups[rank];
            const int count = group.size();
            if (count < 1 || !draftBatchStorage || preparingGraphs || draftExperts || !GetFastllmEnv().cudaGraph)
                return false;
            auto &worker = *draftBatchStorage->tpRanks[rank];
            auto found = worker.batchGraphs.find(count);
            if (found == worker.batchGraphs.end() || !found->second->ownerPacket || !found->second->graphs[0].exec)
                return false;
            std::vector<DraftWorkspace::OwnerReplay::Slot> slots;
            slots.reserve(count);
            // Retirement takes these locks in the same order. Hold the replay lock
            // until its completion event protects every request in this group.
            std::unique_lock<std::mutex> history(historyMutex);
            for (auto *r : group) {
                // The next backbone reads only this owner's committed draft KV. The
                // target may still need its separate padded-rank cache bookkeeping.
                if (!r->draftCommitted || (!r->targetPayloadWritten && !verifiedResultConsumer) ||
                    r->context.deviceRank != rank ||
                    r->context.committed != r->oldLength + r->sampledAccepted + 1) return false;
                auto it = draftContexts.find(r->bodyOwnerKey);
                if (it == draftContexts.end() || it->second.get() != &r->context) return false;
                int anchor = r->NextBackboneAnchor(r->sampledAccepted, r->sampledNext);
                if (anchor < 0 && !DeviceContinuationEnabled()) return false;
                slots.push_back({it->second, anchor, r->context.committed + 1,
                                 r->bodyOwnerKey->front().first.kvStorageOwner});
            }
            if (std::none_of(slots.begin(), slots.end(), [](const auto &slot) { return slot.anchor >= 0; })) return false;
            auto &queued = worker.ownerReplay;
            std::lock_guard<std::mutex> guard(queued.mutex);
            history.unlock();
            queued.Join();
            auto &entry = *found->second;
            auto *bindings = static_cast<uint64_t *>(entry.ownerPacket);
            const size_t pointerCount = size_t(draftLayers) * count * 2;
            auto *tail = reinterpret_cast<unsigned char *>(bindings + pointerCount);
            for (int row = 0; row < count; ++row) {
                const auto &ctx = *slots[row].owner;
                for (int layer = 0; layer < draftLayers; ++layer) {
                    const size_t slot = (size_t(layer) * count + row) * 2;
                    bindings[slot] = slots[row].anchor < 0 ? 0 : reinterpret_cast<uintptr_t>(ctx.kv[layer].first.cudaData);
                    bindings[slot + 1] = slots[row].anchor < 0 ? 0 : reinterpret_cast<uintptr_t>(ctx.kv[layer].second.cudaData);
                }
                const float token = std::max(0, slots[row].anchor);
                const int length = slots[row].anchor < 0 ? 0 : slots[row].length;
                std::memcpy(tail + row * sizeof(float), &token, sizeof(token));
                std::memcpy(tail + count * sizeof(float) + row * sizeof(int), &length, sizeof(length));
            }
            queued.slots = std::move(slots);
            try {
                AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(worker.batchKV.cudaData,
                    bindings, (pointerCount + count) * sizeof(uint64_t)), "Cannot bind next owner draft body.");
                AssertInFastLLM(FastllmCudaGraphLaunch(entry.graphs[0].exec), "Cannot replay next owner draft body.");
                worker.RecordPeerEvent(entry.done);
                queued.bucket = found->second;
                bodyDone[rank] = entry.done;
            } catch (...) {
                FastllmCudaSyncCurrentThreadStream();
                queued.Join();
                throw;
            }
            return true;
        };
        std::vector<std::function<void()>> collect(ranks);
        auto finishOwner = [&](int rank) {
            if (collect[rank]) {
                collect[rank]();
                collect[rank] = {};
            }
            for (auto *r : groups[rank]) AssertInFastLLM(r->sampledAccepted >= 0, "Local rejection sampling incomplete.");
            if (groups[rank].front()->submittedBody) {
                auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                std::lock_guard<std::mutex> guard(queued.mutex);
                if (queued.bucket && queued.slots.size() >= groups[rank].size()) {
                    bool useful = false;
                    for (size_t row = 0; row < groups[rank].size(); ++row) {
                        const auto &r = *groups[rank][row];
                        auto &slot = queued.slots[row];
                        slot.anchor = r.recoveredAnchor ? -1 : r.NextBackboneAnchor(r.sampledAccepted, r.sampledNext);
                        slot.length = r.context.committed + 1;
                        useful |= slot.anchor >= 0;
                    }
                    if (useful) bodyDone[rank] = queued.bucket->done;
                }
                return;
            }
            if (queueNextBody(rank)) return;
            auto &first = *groups[rank].front();
            if (first.ownerCommitKV && !first.draftCommitted) {
                TargetCapture localFeatures;
                localFeatures.verifying = true;
                localFeatures.packedRows.push_back(first.feature);
                CommitDraftContext(localFeatures, first.sampledAccepted + 1, first.context, *first.ownerCommitKV,
                    first.NextBackboneAnchor(first.sampledAccepted, first.sampledNext), true);
                first.draftCommitted = true;
                if (draftBatchStorage) {
                    auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                    std::lock_guard<std::mutex> lock(queued.mutex);
                    if (queued.bucket) bodyDone[rank] = queued.bucket->done;
                }
            } else {
                // Each owner already has the accepted lengths. Batch its live rows on
                // the sampler stream while the other owners finish independently.
                if (capture && rounds.size() > 1 && capture->packedRows.size() == rounds.size()) {
                    TargetCapture accepted;
                    accepted.verifying = true;
                    std::vector<DraftContext *> contexts;
                    std::vector<int> lengths, counts;
                    for (int i : indices[rank]) {
                        auto &r = *rounds[i];
                        if (r.draftCommitted) continue;
                        accepted.packedRows.push_back(capture->packedRows[i]);
                        contexts.push_back(&r.context);
                        lengths.push_back(r.proposed.size() + 1);
                        counts.push_back(r.sampledAccepted + 1);
                    }
                    if (!contexts.empty() && CommitDraftContexts(accepted, lengths, counts, contexts, -1, rank)) {
                        for (auto *r : groups[rank]) r->draftCommitted = true;
                        return;
                    }
                }
                FastllmCudaSyncCurrentThreadStream();
            }
        };
        draftTP->Run([&](int rank) {
            if (groups[rank].empty()) return;
            int rows = 0;
            std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
            for (size_t i = 0; i < groups[rank].size(); ++i) {
                auto &r = *groups[rank][i]; rows += r.proposed.size() + 1;
                if (!logits.dims.empty()) {
                    dst.push_back(r.targetLogits->cudaData);
                    src.push_back((const float *)logits.cudaData + (size_t)offsets[rank][i] * vocab);
                    bytes.push_back(r.targetLogits->GetBytes());
                }
            }
            AssertInFastLLM(dst.empty() || FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                dst.data(), src.data(), bytes.data(), dst.size()), "Cannot distribute target verification logits.");
            const bool directBf16 = capture && size_t(rank) < capture->ownerDirectBf16Logits.size() &&
                capture->ownerDirectBf16Logits[rank] != nullptr;
            Data local;
            local.FakeFrom(directBf16 ? *capture->ownerDirectBf16Logits[rank]
                                      : draftSamplingRanks[rank]->samplingTarget, 0);
            local.Resize({rows, vocab});
            if (capture && !capture->ownerLogitsReady.empty())
                FastllmCudaCurrentThreadStreamWaitEvent(capture->ownerLogitsReady.at(rank));
            else if (capture && rounds.size() == 1)
                for (void *event : capture->outputReady) FastllmCudaCurrentThreadStreamWaitEvent(event);
            void *featureReady = (capture && size_t(rank) < capture->ownerFeaturesReady.size())
                ? capture->ownerFeaturesReady[rank] : nullptr;
            PrepareDraftAcceptanceLocal(groups[rank], local, rank, nullptr, nullptr,
                verifiedResultConsumer ? &collect[rank] : nullptr, featureReady,
                capture && capture->rawBf16Logits, directBf16);
            if (!collect[rank]) {
                finishOwner(rank);
                return;
            }
            if (groups[rank].front()->submittedBody) {
                auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                std::lock_guard<std::mutex> guard(queued.mutex);
                if (queued.bucket) bodyDone[rank] = queued.bucket->done;
            }
        });
        auto submitHead = [&] {
            if (CanShardDraftHead() && std::any_of(bodyDone.begin(), bodyDone.end(), [](void *event) { return event; })) {
                std::lock_guard<std::mutex> guard(historyMutex);
                // A ragged or retiring owner does not prevent projection of the
                // other owners' completed backbone rows on all vocabulary shards.
                auto projected = indices;
                int available = 0;
                bool appended = false;
                for (int rank = 0; rank < ranks; ++rank) {
                    const auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                    if (!bodyDone[rank] || !queued.bucket)
                        projected[rank].clear();
                    else if (queued.slots.size() > projected[rank].size()) {
                        projected[rank].resize(queued.slots.size());
                        appended = true;
                    }
                    available += int(projected[rank].size());
                }
                const bool partial = appended || available != int(rounds.size()) ||
                    std::any_of(projected.begin(), projected.end(), [](const auto &rows) { return rows.empty(); });
                const bool singleton = rounds.size() == 1 && available == 1 && !appended;
                if (!available || (partial && !verifiedResultConsumer && !singleton)) return;
                if (partial) {
                    int offset = 0;
                    for (auto &rankRows : projected) for (int &row : rankRows) row = offset++;
                }
                const std::vector<int> limits(available, draftTokens);
                DraftHeadShards head{limits, tpDraftHeadInputs, tpDraftHeadLogits};
                if (singleton) head.ownerLogits = DraftOwnerLogits(*rounds.front(), draftTokens);
                const int total = available * draftTokens;
                if (head.inputs.size() != ranks || head.logits.size() != ranks) return;
                for (int rank = 0; rank < ranks; ++rank) {
                    const size_t columns = tpVocabRanges[rank].second - tpVocabRanges[rank].first;
                    if (!head.inputs[rank].cudaData || head.inputs[rank].expansionBytes < size_t(total) * embed_dim * 2 ||
                        (!head.ownerLogits && (!head.logits[rank].cudaData || head.logits[rank].expansionBytes < size_t(total) * columns * 2)))
                        return;
                }
                const bool useReplicatedDraftHead = tpReplicatedLmHead.size() == size_t(ranks) && draftTP->devices == tpDevices &&
                    !head.ownerLogits && draftTokens == draftBlock && available >= 160;
                try {
                    if (!useReplicatedDraftHead) RunDraftShardedHead(head, projected, bodyDone, true);
                    // A rank's proposal distribution depends only on its own
                    // ordered requests. Another attention owner's admission does
                    // not invalidate this draw or its base vocabulary rows.
                    std::vector<const Data *> shards;
                    if (!useReplicatedDraftHead)
                        for (const auto &logits : head.logits) shards.push_back(&logits);
                    std::vector<const void *> buffers(ranks);
                    draftTP->Run([&](int rank) {
                        auto &output = draftSamplingRanks[rank]->sampling.verifyProposal;
                        const auto &selectedOwner = projected[rank];
                        if (selectedOwner.empty() || (verifiedResultConsumer &&
                            !groups[rank].front()->submittedBody && std::any_of(groups[rank].begin(), groups[rank].end(),
                                [](const auto *r) { return r->maxAccepted < r->limit; }))) return;
                        const int rows = selectedOwner.size() * draftTokens;
                        if (!output.cudaData || output.expansionBytes < size_t(rows) * vocab * 2) return;
                        Data view;
                        view.FakeFrom(output, 0); view.dataType = BFLOAT16; view.UpdateUnitSize();
                        view.Resize({1, rows, vocab});
                        if (useReplicatedDraftHead) {
                            FastllmCudaCurrentThreadStreamWaitEvent(bodyDone[rank]);
                            auto &w = *draftBatchStorage->tpRanks[rank];
                            int projRows = rows;
                            if (rows >= 160 && (rows < 224 || (rows & 31) != 0)) {
                                const int padded = rows < 224 ? 224 : ((rows + 31) & ~31);
                                if (w.normalized.expansionBytes >= size_t(padded) * embed_dim * 2 &&
                                    output.expansionBytes >= size_t(padded) * vocab * 2)
                                    projRows = padded;
                            }
                            Data normView;
                            normView.FakeFrom(w.normalized, 0);
                            normView.dataType = BFLOAT16; normView.UpdateUnitSize();
                            normView.Resize({1, projRows, embed_dim});
#ifndef USE_ROCM
                            if (!FastllmCudaTryBf16ColumnProjection(normView, tpReplicatedLmHead[rank],
                                    static_cast<uint16_t *>(output.cudaData), vocab)) return;
#else
                            return;
#endif
                            w.RecordPeerEvent(w.done);
                        } else {
                            std::vector<int> selected;
                            selected.reserve(rows);
                            for (int row : selectedOwner)
                                for (int step = 0; step < draftTokens; ++step) selected.push_back(row * draftTokens + step);
                            for (const auto &worker : draftBatchStorage->tpRanks)
                                FastllmCudaCurrentThreadStreamWaitEvent(worker->done);
                            if (!head.ownerLogits && !FastllmCudaNaiveGatherDraftLogits(shards, tpDevices, total, selected, view)) return;
                        }
                        auto &worker = *draftBatchStorage->tpRanks[rank];
                        auto &queued = worker.ownerReplay;
                        // Current rejection was submitted on this stream. Its host mirror is independent
                        // of the proposal buffers used by the next owner batch.
                        const auto &group = groups[rank];
                        const auto &prior = group.front()->proposalOwner;
                        const bool constrained = std::any_of(group.begin(), group.end(),
                            [](const auto *r) { return bool(r->config.tool_call_grammar); }) ||
                            std::any_of(queued.slots.begin() + group.size(), queued.slots.end(),
                                [](const auto &slot) { return bool(slot.grammar); });
                        const auto compatible = [&](const std::shared_ptr<DraftWorkspace> &owner) {
                            return owner && owner->sampling.constrained == constrained && owner->sampling.rows == int(selectedOwner.size()) &&
                                owner->sampling.steps == draftTokens && owner->sampling.base.cudaData == view.cudaData &&
                                !owner->sampling.graphs.empty() && owner->sampling.graphs.front().exec;
                        };
                        auto owner = prior;
                        if (!compatible(owner)) {
                            const auto &variants = draftSamplingRanks[rank]->bucketProposals;
                            auto it = std::find_if(variants.begin(), variants.end(), compatible);
                            owner = it != variants.end() ? *it : nullptr;
                        }
                        if (prior && compatible(owner) && (!constrained || !prior->sampling.constrained || queued.stagedConstraints) &&
                            std::all_of(queued.slots.begin() + group.size(), queued.slots.end(),
                                [](const auto &s) { return s.arrivalTemperature > 0; }) &&
                            std::all_of(group.begin(), group.end(), [&](const auto *r) {
                                return r->proposalOwner == prior && r->deferIds && r->proposalRow >= 0;
                            })) {
                            std::lock_guard<std::mutex> lock(queued.mutex);
                            auto &p = owner->sampling;
                            std::vector<float> anchors;
                            queued.previewTemperatures.clear();
                            for (const auto *r : group) queued.previewTemperatures.push_back(r->config.temperature);
                            for (size_t i = group.size(); i < selectedOwner.size(); ++i)
                                queued.previewTemperatures.push_back(queued.slots[i].arrivalTemperature);
                            const float *continued = nullptr;
                            if (group.front()->submittedBody) {
                                // The accepted anchor lives after the layer pointer table.
                                const auto *packet = static_cast<const uint64_t *>(worker.batchKV.cudaData);
                                continued = reinterpret_cast<const float *>(packet + size_t(2) * draftLayers * selectedOwner.size());
                            } else for (const auto &s : queued.slots) anchors.push_back(s.anchor);
                            if (constrained) {
                                std::vector<std::shared_ptr<const TokenConstraintProgram>> programs(p.rows);
                                std::vector<int> states(p.rows), sources;
                                for (size_t i = 0; i < group.size(); ++i) {
                                    const auto &cfg = group[i]->config;
                                    if (cfg.tool_call_grammar) {
                                        if (!prior->sampling.constrained) return;
                                        std::tie(programs[i], states[i]) = cfg.tool_call_grammar->Compile(cfg.tool_call_grammar_state);
                                    }
                                    if (prior->sampling.constrained) sources.push_back(group[i]->proposalRow);
                                }
                                for (size_t i = group.size(); i < queued.slots.size(); ++i) {
                                    const auto &slot = queued.slots[i];
                                    if (slot.grammar) std::tie(programs[i], states[i]) = slot.grammar->Compile(slot.grammarState);
                                }
                                if (!FastllmCudaBindContinuedConstraints(p.constraints.get(), programs, states, sources, vocab))
                                    return;
                            }
                            queued.previewSeed = FastllmCudaPeekDraftSamplingSeed();
                            AssertInFastLLM(FastllmCudaMtpPreviewDraftReplay(p.sampler, static_cast<float *>(p.ids.cudaData),
                                p.rows, continued ? nullptr : anchors.data(), queued.previewTemperatures.data(), queued.previewSeed, continued) &&
                                FastllmCudaGraphLaunch(p.graphs.front().exec), "Cannot preview the next owner proposal.");
                            if (constrained) FastllmCudaSealContinuedConstraints(p.constraints.get());
                            queued.previewExec = p.graphs.front().exec;
                        }
                        auto &event = worker.gatheredHeadReady;
                        if (!event) event = FastllmCudaEventCreate();
                        worker.RecordPeerEvent(event);
                        buffers[rank] = view.cudaData;
                    });
                    draftBatchStorage->gatheredHeadBuffers = std::move(buffers);
                    draftBatchStorage->projectedHeadRows = std::move(projected);
                    draftBatchStorage->replicatedHeadProjected = useReplicatedDraftHead;
                    bool activeCollected = std::any_of(collect.begin(), collect.end(), [](const auto &f) { return bool(f); });
                    for (int r = 0; r < ranks; ++r) {
                        if (!groups[r].empty() && (!collect[r] || draftBatchStorage->projectedHeadRows[r].empty())) {
                            activeCollected = false;
                            break;
                        }
                    }
                    if ((available == int(rounds.size()) || appended) && activeCollected && capture && verifiedResultConsumer)
                        QueueContinuedVerification(rounds, *capture);
                } catch (...) {
                    for (int device : draftTP->devices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
                    FastllmCudaSetDevice(draftTP->devices.front());
                    throw;
                }
            }
        };
        submitHead();
        if (std::any_of(collect.begin(), collect.end(), [](const auto &f) { return bool(f); }))
            draftTP->Run([&](int rank) { if (collect[rank]) finishOwner(rank); });
        return true;
    }
#endif
    return false;
}

void NaiveN05FlashModel::DrainPendingDraftContext() {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (!draftBatchStorage || !draftBatchStorage->pendingContext) return;
    draftBatchStorage->DrainPendingBackbone();
    const int previous = FastllmCudaGetDevice();
    for (size_t rank = 0; rank < draftTP->devices.size(); ++rank) {
        FastllmCudaSetDevice(draftTP->devices[rank]);
        FastllmCudaEventSynchronize(draftContextStorage->tpRanks[rank]->done);
    }
    FastllmCudaSetDevice(previous);
    draftBatchStorage->pendingContext = nullptr;
    draftBatchStorage->pendingContextOwners.clear();
#endif
}

void NaiveN05FlashModel::JoinDraftHeadLookahead() {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> guard(historyMutex);
    if (draftBatchStorage) draftBatchStorage->DrainProjectedHead();
#endif
}

bool NaiveN05FlashModel::TargetWaitsForDraftOnDevice(const TargetCapture *capture, const TargetBatch *batch) {
#ifdef USE_CUDA
    if (!verifiedResultConsumer || !capture || !capture->verifying ||
        !batch || !batch->proposals || batch->proposals->ready.empty() ||
        batch->proposals->rows.size() != size_t(batch->Size()) || !draftBatchStorage ||
        !draftTP || !draftTP->dataParallel || draftTP->devices != tpDevices || draftExperts) return false;
    std::lock_guard<std::mutex> guard(historyMutex);
    if (!draftBatchStorage->projectedHeadRows.empty()) return false;
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (draftBatchStorage->nextInFlight || draftBatchStorage->pendingContext) return false;
#endif
    for (const auto &worker : draftBatchStorage->tpRanks) {
        auto &replay = worker->ownerReplay;
        std::lock_guard<std::mutex> lock(replay.mutex);
        if (replay.bucket && !replay.consumed) return false;
    }
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::JoinDraftLookahead(DraftContext *context) {
#ifdef USE_CUDA
#ifndef FASTLLM_ENABLE_DRAFT_FUSED
    if (!draftTP || !draftTP->dataParallel) return;
#endif
    // Request removal already owns historyMutex. Other entry points acquire
    // it here so removal cannot race publication/retirement of lookahead.
    std::unique_lock<std::mutex> guard(historyMutex,std::defer_lock);
    if (!context) guard.lock();
    if (draftBatchStorage && draftTP && draftTP->dataParallel) {
        // A shard projection reads normalized workspace, not request KV.
        // Retiring one owner leaves the independent projected rows usable.
        if (!context || !DeviceContinuationEnabled()) draftBatchStorage->DrainProjectedHead();
        for (auto &rank : draftBatchStorage->tpRanks) {
            auto &replay = rank->ownerReplay;
            std::lock_guard<std::mutex> lock(replay.mutex);
            if (!context || (!DeviceContinuationEnabled() && replay.Contains(context))) replay.Join();
            else if (replay.Contains(context)) {
                // Keep row offsets intact for the surviving requests. After this
                // fence no kernel from this preview can touch the outgoing KV.
                for (auto &slot : replay.slots) if (slot.owner.get() == context) {
                    if (slot.lease && rank->continuationStream && replay.bucket &&
                        !FastllmCudaEventComplete(replay.bucket->done)) {
                        auto &queue = draftBatchStorage->retirements;
                        if (!queue) queue = std::make_unique<DraftWorkspace::RetirementQueue>();
                        queue->Add(rank->device, rank->RecordRetirement(replay.bucket->done), slot);
                    } else {
                        if (replay.bucket) FastllmCudaEventSynchronize(replay.bucket->done);
                        slot.owner.reset();
                        slot.lease.reset();
                    }
                    slot.anchor = -1;
                }
                replay.previewExec = nullptr;
            }
        }
    }
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (draftBatchStorage && draftBatchStorage->pendingContext &&
        (!context || std::find(draftBatchStorage->pendingContextOwners.begin(),
            draftBatchStorage->pendingContextOwners.end(),context) != draftBatchStorage->pendingContextOwners.end()))
        DrainPendingDraftContext();
    if (!draftBatchStorage || !draftBatchStorage->nextInFlight) return;
    if (context && std::none_of(draftBatchStorage->nextRetained.begin(),
            draftBatchStorage->nextRetained.end(),
            [&](const auto &owner) { return owner.get() == context; })) return;
    draftBatchStorage->JoinLookahead();
#endif
#endif
}

bool NaiveN05FlashModel::CommitSpeculativeCaches(TargetCapture &capture,
        const std::vector<int> &lengths, const std::vector<int> &counts,
        const std::vector<DraftContext *> &contexts,
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches, const std::vector<int> &past,
        const std::vector<int> &nextAnchors) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    std::lock_guard<std::mutex> lookaheadGuard(historyMutex);
    auto *storage = draftBatchStorage.get();
    // A short-tail fallback may commit another request after a preceding
    // subgroup queued lookahead. Acceptance only joins the body consumed by
    // this exact group; never discard an unrelated in-flight producer.
    if (storage && storage->nextInFlight) {
        bool consumed = storage->nextConsumed && storage->nextRetained.size() == contexts.size();
        for (size_t row = 0; consumed && row < contexts.size(); ++row)
            consumed = storage->nextRetained[row].get() == contexts[row];
        if (!consumed) storage->JoinLookahead();
    }
    if (!capture.ringVerify || !draftTP || draftTP->devices != tpDevices ||
        caches.size() != contexts.size() || past.size() != contexts.size() || counts.size() != contexts.size()) return false;
    for (size_t row = 0; row < contexts.size(); ++row)
        if (!contexts[row] || !caches[row] || contexts[row]->committed != past[row]) return false;
    auto graph = storage ? storage->nextGraph : nullptr;
    bool prepareNext = !preparingGraphs && GetFastllmEnv().cudaGraph && storage &&
        nextAnchors.size() == contexts.size() && storage->CanPrefetch(contexts.size());
    std::vector<int> nextLengths;
    std::vector<std::weak_ptr<DraftContext>> nextOwners;
    std::vector<std::shared_ptr<DraftContext>> nextRetained;
    if (prepareNext) {
        for (size_t row = 0; row < contexts.size(); ++row) {
            auto owner = draftContexts.find(caches[row]);
            const int committed = past[row] + counts[row];
            if (nextAnchors[row] < 0 || owner == draftContexts.end() || owner->second.get() != contexts[row]) {
                prepareNext = false; break;
            }
            nextLengths.push_back(committed+1); nextOwners.push_back(owner->second);
            nextRetained.push_back(owner->second);
        }
    }
    const bool prefetched = prepareNext && storage->pendingBackbone &&
        storage->pendingContext == &capture && storage->pendingContextOwners == contexts;
    if (storage && !prefetched) storage->DrainPendingBackbone();
    if (storage) {
        // Acceptance has already joined the previous head and its backbone.
        // No host event wait is needed on this normal consumption path.
        if (!prefetched) storage->nextProposed = false;
        storage->nextReady = storage->nextInFlight = storage->nextConsumed = false;
        storage->nextRetained.clear();
        for (auto &rank : storage->tpRanks) rank->prefetchSubmitted = false;
    }
    std::function<void(int)> enqueueNext;
    if (prepareNext) {
        storage->nextRetained = std::move(nextRetained);
        storage->nextInFlight = true;
        if (prefetched) {
            // The sampling callback queued exactly these owners' token rows.
            // The host has now checked stop tokens, lengths and the next budget.
            storage->pendingBackbone = false;
            for (auto &local : storage->tpRanks) local->prefetchSubmitted = true;
        } else enqueueNext = [&](int rank) {
            auto &local = *storage->tpRanks[rank];
            local.UploadInputs(nextAnchors,nextLengths,maxBatch > 0 ? maxBatch : 512);
            // inputUploaded follows this rank's context/KV commit on its
            // ordinary stream. The public commit only waits for that stream.
            FastllmCudaStreamWaitEvent(local.prefetchStream,local.inputUploaded);
            AssertInFastLLM(FastllmCudaGraphLaunchOnStream(graph->tpRanks[rank]->graphs[0].exec,
                local.prefetchStream),"Next draft backbone launch failed.");
            FastllmCudaEventRecord(local.prefetchReady,local.prefetchStream);
            local.prefetchSubmitted = true;
            local.backboneReady = local.prefetchReady;
        };
    }
    // The common context capability check runs before enqueueTarget is invoked.
    // Each rank queues both KV updates on its existing stream; the context
    // done event covers both, while the next backbone may still be running.
    const bool committed = TryCommitDraftContexts(capture, lengths, counts, contexts, -1, nullptr,
        [&](int rank) { SubmitTargetCacheUpdates(caches, past, counts, tpDevices[rank]); }, enqueueNext);
    if (committed) PublishTargetCacheLengths(caches, past, counts);
    if (committed && prepareNext) {
        storage->nextAnchors = nextAnchors;
        storage->nextLengths = std::move(nextLengths);
        storage->nextOwners = std::move(nextOwners);
        storage->nextReady = true;
    } else if (storage && prepareNext) storage->JoinLookahead();
    return committed;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::TryCommitDraftContexts(TargetCapture &capture,
        const std::vector<int> &lengths, const std::vector<int> &counts,
        const std::vector<DraftContext *> &contexts, int nextAnchor, const int *accepted,
        const std::function<void(int)> &enqueueTarget, const std::function<void(int)> &enqueueNext) {
    return (this->*DraftOps().commit)(capture, lengths, counts, contexts, nextAnchor, accepted, enqueueTarget, enqueueNext);
}

bool NaiveN05FlashModel::CommitRootDraftRows(TargetCapture &capture,
        const std::vector<int> &lengths, const std::vector<int> &counts,
        const std::vector<DraftContext *> &contexts, int nextAnchor, const int *accepted,
        const std::function<void(int)> &enqueueTarget, const std::function<void(int)> &enqueueNext) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (accepted || enqueueTarget || enqueueNext || contexts.size() != 1 || !contexts.front() ||
        counts.size() != 1 || lengths.size() != 1 || counts[0] > lengths[0]) return false;
    auto &context = *contexts.front();
    const int count = counts.front();
    const auto issued = context.continuationSerial;
    context.continuationSerial = 0;
    if (!capture.verifying || !draftTP || draftTP->dataParallel || draftTP->devices != tpDevices ||
        draftExperts || draftKVOnly || !draftContextStorage || !context.workspace ||
        draftTargetLayers.size() != tpDevices.size() || context.workspace->tpRanks.size() != tpDevices.size() ||
        draftContextStorage->tpRanks.size() != tpDevices.size()) return false;
    auto &state = *draftContextStorage;
    if (!state.contextKernel.handle && !preparingGraphs) return false;
    FastllmDraftContinuation next{draftBatchStorage && maxBatch == 1 && !preparingGraphs ? &draftBatchStorage->replay : nullptr,
        issued, context.continuationSerial, draftProposalStorage ? draftProposalStorage->proposalHead.handle.get() : nullptr,
        draftProposalStorage ? draftProposalStorage->sampling.probabilities.cudaData : nullptr};
    std::vector<FastllmDraftContextRank> ranks;
    for (size_t r = 0; r < tpDevices.size(); ++r) {
        auto it = capture.hidden.find(draftTargetLayers[r]);
        ranks.push_back({it == capture.hidden.end() ? nullptr : &it->second,
                         r ? &context.workspace->tpRanks[r]->tpKV : &context.kv, state.tpRanks[r]->done});
    }
    ApplyDraftDevice();
    if (!FastllmCudaCommitDraftFeatures(tpDevices, ranks, weight, state.contextKernel,
            {draftLayers, int(draftTargetLayers.size()), embed_dim, draftHeadDim, draftBlock, draftWindow,
             draftTP->attentionDivisor}, preparingGraphs, count, context.committed, draftEps, draftTheta,
            nextAnchor, next, [&](const auto &body) { draftTP->Run(body); },
            [&] { state.RecordPeerEvent(state.ready); return state.ready; })) return false;
    context.committed += count;
    ClearDraftPrefixHidden(context.prefixHidden);
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::CommitRankDraftRows(TargetCapture &capture,
        const std::vector<int> &lengths, const std::vector<int> &counts,
        const std::vector<DraftContext *> &contexts, int, const int *deviceAccepted,
        const std::function<void(int)> &enqueueTarget, const std::function<void(int)> &enqueueNext) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    const int count = contexts.size();
    if (deviceAccepted && preparingGraphs) return false;
    if (attentionDP > 1 || !capture.verifying || count < 1 || count > 64 || lengths.size() != contexts.size() ||
        counts.size() != contexts.size() || !draftTP || !draftBatchStorage || !draftBatchStorage->fused ||
        !draftBatchStorage->fusedContextReady || !draftContextStorage || draftContextStorage->tpRanks.size() != 8 ||
        capture.rankHidden.size() != 8 || draftBatchStorage->fusedContexts.size() != contexts.size()) return false;
    const bool queued = draftBatchStorage->pendingContext != nullptr;
    if (queued) AssertInFastLLM(!deviceAccepted && draftBatchStorage->pendingContext == &capture &&
        draftBatchStorage->pendingContextOwners == contexts,"Pending draft context belongs to another batch.");
    std::vector<int> old(count), offsets(count);
    int captured = 0;
    for (int row = 0; row < count; ++row) {
        auto *ctx = contexts[row];
        if (!ctx || draftBatchStorage->fusedContexts[row] != ctx || counts[row] < 1 || counts[row] > 8 ||
            counts[row] > lengths[row] || ctx->committed < 0 || ctx->kv.size() != 5 ||
            ctx->kv[0].first.dims.size() != 3 || !ctx->workspace || ctx->workspace->tpRanks.size() != 8) return false;
        old[row] = ctx->kv[0].first.dims[1]; offsets[row] = captured; captured += lengths[row];
        if (old[row] < 0 || old[row] > 1023) return false;
    }
    std::vector<const Data *> features(8);
    // A queued update already validated these stable bindings. Only its
    // accepted lengths are new when the host returns to publish the commit.
    if (!queued) for (int rank = 0; rank < 8; ++rank) {
        auto &map = rank ? capture.rankHidden[rank] : capture.hidden;
        auto it = map.find(draftTargetLayers[rank]);
        if (it == map.end()) return false;
        const Data &x = it->second;
        if (x.dataType != BFLOAT16 || x.dataDevice != DataDevice::CUDA || !x.cudaData ||
            x.dataDeviceIds != std::vector<int>{draftTP->devices[rank]} ||
            x.dims.size() != 3 || x.dims[0] != 1 || x.dims[1] < captured || x.dims[2] != 4096 ||
            x.strides.size() != 3 || x.strides[1] != 4096 || x.strides[2] != 1) return false;
        features[rank] = &x;
        for (int row = 0; row < count; ++row) {
            auto &cache = rank ? contexts[row]->workspace->tpRanks[rank]->tpKV : contexts[row]->kv;
            if (cache.size() != 5) return false;
            for (auto &pair : cache) for (Data *t : {&pair.first,&pair.second})
                if (!t->cudaData || t->dataType != BFLOAT16 || t->isPagedKVCache ||
                    t->dims != std::vector<int>({1,old[row],128}) || t->expansionDims.size() != 3 ||
                    t->expansionDims[1] < 1031 || t->strides.size() != 3 || t->strides[1] != 128 ||
                    t->dataDeviceIds != std::vector<int>{draftTP->devices[rank]}) return false;
        }
    }
    ApplyDraftDevice();
    // Acceptance is ordered after target completion. Device-count submissions
    // retain borrowed features until the matching host commit or scope fence.
    const bool shared = FastllmDraftFusedContextSharedSupported(draftBatchStorage->fused,count);
    if (deviceAccepted && !shared) return false;
    std::vector<FastllmDraftContextRequest> requests;
    if (shared && !queued) requests.reserve(8*count);
    if (shared && !queued) for (int rank = 0; rank < 8; ++rank) {
        auto &scratch = *draftBatchStorage->tpRanks[rank];
        for (int row = 0; row < count; ++row)
            requests.push_back({(const uint16_t*)features[rank]->cudaData+(size_t)offsets[row]*4096,
                (const void *const *)scratch.cacheTable.cudaData,counts[row],contexts[row]->committed,
                old[row],count,row});
    }
    auto &storage = *draftBatchStorage;
    const int *sampled = nullptr;
    if (deviceAccepted && GetFastllmEnv().cudaGraph &&
        (!storage.nextInFlight || storage.nextConsumed) && storage.CanPrefetch(count) &&
        std::all_of(lengths.begin(),lengths.end(),[&](int n) { return n == draftTokens+1; }) &&
        std::all_of(contexts.begin(),contexts.end(),[&](const auto *c) {
            return c->committed < max_positions - draftTokens - 2;
        })) {
        sampled = FastllmCudaMtpSmallResultRows(deviceAccepted,count,draftTokens);
    }
    const bool propose = sampled && count==1 && draftTokens==7 && storage.lastHeadTemperature>0 &&
        std::isfinite(storage.lastHeadTemperature) &&
        std::all_of(storage.nextGraph->tpRanks.begin(),storage.nextGraph->tpRanks.end(),
            [](const auto &rank) { return rank->graphs[0].acceptedExec != nullptr; });
    if (propose) {
        auto random=contexts.front()->random;
        storage.predictedSeed=random();  // Commit the RNG only on actual consumption.
        storage.predictedTemperature=storage.lastHeadTemperature;
    }
    const bool targetFirst = enqueueTarget && !draftBatchStorage->targetCommitReady;
    if (deviceAccepted) {
        draftBatchStorage->pendingContext = &capture;
        draftBatchStorage->pendingContextOwners = contexts;
    }
    try {
        if (shared && !queued) {
            bool uploaded;
            if (sampled) {
                FastllmDraftNextInputs next{};
                next.tokens = sampled;
                next.stride = draftTokens + 1;
                for (int rank = 0; rank < 8; ++rank) {
                    next.anchors[rank] = static_cast<float *>(storage.tpRanks[rank]->id.cudaData);
                    next.lengths[rank] = static_cast<int *>(storage.tpRanks[rank]->live.cudaData);
                }
                if (propose) {
                    next.seed = storage.predictedSeed;
                    next.temperature = storage.predictedTemperature;
                }
                uploaded = FastllmDraftFusedContextUploadNext(storage.fused,requests.data(),count,deviceAccepted,next,nullptr);
            } else if (deviceAccepted)
                uploaded = FastllmDraftFusedContextSharedUploadAccepted(storage.fused,requests.data(),count,deviceAccepted,nullptr);
            else
                uploaded = FastllmDraftFusedContextSharedUpload(storage.fused,requests.data(),count);
            AssertInFastLLM(uploaded,"Shared context descriptor upload failed.");
        }
        draftTP->Run([&](int rank) {
            // Preserve first-use loading before any peer can enter a resident
            // collective. Subsequent commits may overlap host preparation.
            if (targetFirst) enqueueTarget(rank);
            auto &scratch = *draftBatchStorage->tpRanks[rank];
            if (propose) {
                auto &body=storage.nextGraph->tpRanks[rank]->graphs[0];
                auto *kvDone=draftContextStorage->tpRanks[rank]->done;
                FastllmCudaEventRecordCurrentThread(kvDone);
                FastllmCudaStreamWaitEvent(scratch.prefetchStream,kvDone);
                AssertInFastLLM(FastllmDraftFusedAcceptedBodyRun(storage.fused,body.acceptedExec,scratch.prefetchStream),
                    "Cannot replay accepted context and draft body.");
                FastllmCudaEventRecord(scratch.prefetchReady,scratch.prefetchStream);
                FastllmCudaCurrentThreadStreamWaitEvent(kvDone);
                scratch.backboneReady=scratch.prefetchReady;
                return;
            }
            if (queued) {
                // This rank's stream already owns the accepted context update.
                // Append KV commit/lookahead without submitting it twice.
            } else if (shared) {
                AssertInFastLLM(FastllmDraftFusedContextSharedRun(draftBatchStorage->fused,rank,count,nullptr),
                               "Shared draft context launch failed.");
            } else for (int row = 0; row < count; ++row)
                AssertInFastLLM(FastllmDraftFusedContextRun(draftBatchStorage->fused,rank,row,
                    (const uint16_t*)features[rank]->cudaData+(size_t)offsets[row]*4096,
                    counts[row],contexts[row]->committed,old[row],
                    (const void *const *)scratch.cacheTable.cudaData,count,row,nullptr),
                    "Fused draft context launch failed.");
            // The draft body reads its own KV. Release it before submitting the
            // independent target cache update; the public event still covers both.
            if (enqueueNext) enqueueNext(rank);
            if (enqueueTarget && !targetFirst) enqueueTarget(rank);
            FastllmCudaEventRecordCurrentThread(draftContextStorage->tpRanks[rank]->done);
            if (sampled) {
                auto &body = storage.nextGraph->tpRanks[rank]->graphs[0];
                FastllmCudaStreamWaitEvent(scratch.prefetchStream,draftContextStorage->tpRanks[rank]->done);
                AssertInFastLLM(FastllmCudaGraphLaunchOnStream(body.exec,scratch.prefetchStream),
                    "Cannot launch sampled draft backbone.");
                FastllmCudaEventRecord(scratch.prefetchReady,scratch.prefetchStream);
                scratch.backboneReady = scratch.prefetchReady;
            }
        });
    } catch (...) {
        // A partial submission cannot fall back. Retain borrowed request/cache
        // storage until every producer stream has drained, then propagate.
        draftTP->Run([&](int) { FastllmCudaSyncCurrentThreadStream(); });
        if (sampled) draftTP->Run([&](int rank) {
            auto &local = *storage.tpRanks[rank];
            FastllmCudaEventRecord(local.prefetchReady,local.prefetchStream);
            FastllmCudaEventSynchronize(local.prefetchReady);
        });
        // The lookahead callback is only supplied by CommitSpeculativeCaches,
        // which holds historyMutex across submission and exception cleanup.
        if (enqueueNext) draftBatchStorage->JoinLookahead();
        throw;
    }
    if (deviceAccepted) {
        storage.pendingBackbone = sampled != nullptr;
        storage.nextProposed = propose;
        return true;
    }
    storage.DrainPendingBackbone();
    for (int rank = 1; rank < 8; ++rank)
        FastllmCudaCurrentThreadStreamWaitEvent(draftContextStorage->tpRanks[rank]->done);
    FastllmCudaSyncCurrentThreadStream();
    if (enqueueTarget) draftBatchStorage->targetCommitReady = true;
    draftBatchStorage->pendingContext = nullptr;
    draftBatchStorage->pendingContextOwners.clear();
    for (int row = 0; row < count; ++row) {
        const int length = std::min(old[row],1023-counts[row])+counts[row];
        for (int rank = 0; rank < 8; ++rank) {
            auto &cache = rank ? contexts[row]->workspace->tpRanks[rank]->tpKV : contexts[row]->kv;
            for (auto &pair : cache) for (Data *t : {&pair.first,&pair.second}) FastllmNaiveResizeKVLength(*t,length,128);
        }
        contexts[row]->committed += counts[row];
        ClearDraftPrefixHidden(contexts[row]->prefixHidden);
    }
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::RunDraftBatch(const std::vector<int> &anchors,
        const std::vector<DraftContext *> &contexts, Data &normalized, int reserveRows,
        DraftHeadShards *headShards, const FastllmDraftHeadCall *headCall) {
#ifdef USE_CUDA
    if (draftBatchStorage) draftBatchStorage->replay.Begin(headCall != nullptr);
#endif
    const auto run = headShards ? &NaiveN05FlashModel::RunLayerDraftBatch : DraftOps().body;
    return (this->*run)(anchors, contexts, normalized, reserveRows, headShards, headCall);
}

void NaiveN05FlashModel::SelectDraftWidth(int batch) {
#ifdef USE_CUDA
    if (preparingGraphs || pdPrefillOnly || !tpServingState || !tpServingState->sealed) return;
    const int next = draftWidthPolicy.Next(draftTokens, batch);
    if (next == draftTokens) return;
    // A queued target is speculative and has not committed KV. Finish its reads,
    // then discard its private row layout and any width-dependent proposal preview.
    DrainContinuedVerification();
    JoinDraftLookahead();
    attentionParallel->servingPlan.valid = false;
    tpServingState->verifyWidth = next + 1;
    printf("[DSpark switch] round=%llu batch=%d from=%d to=%d\n",
           (unsigned long long)adaptiveRound, batch, draftTokens, next);
    fflush(stdout);
    draftTokens = next;
#endif
}

bool NaiveN05FlashModel::CanRunSingleOwnerProposal() const {
    return attentionDP > 1 && CanShardDraftHead() && !draftConfidenceThreshold &&
        GetCudaEmbedding() && !GetLowMemMode() && GetFastllmEnv().cudaGraph;
}

#ifdef USE_CUDA
void NaiveN05FlashModel::RunDraftShardedHead(DraftHeadShards &head,
        const std::vector<std::vector<int>> &rankRequests, const std::vector<void *> &done, bool waitForOwner) {
    const auto &devices = draftTP->devices;
    const int batch = head.limits.size(), ranks = devices.size();
    auto scratch = [&](int rank) -> DraftWorkspace & { return *draftBatchStorage->tpRanks[rank]; };
    // Each vocabulary shard reads the live prefix directly from each DP owner.
    // Source rows are owner-local and can be reordered or padded by the backbone graph.
    std::vector<int> offsets(batch + 1);
    std::partial_sum(head.limits.begin(), head.limits.end(), offsets.begin() + 1);
    std::vector<const void *> sources(batch);
    std::vector<size_t> bytes(batch);
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &requests = rankRequests[rank];
        const auto *source = static_cast<const uint16_t *>(scratch(rank).normalized.cudaData);
        for (size_t row = 0; row < requests.size(); ++row) {
            const int i = requests[row];
            sources[i] = source + row * draftBlock * embed_dim;
            bytes[i] = size_t(head.limits[i]) * embed_dim * sizeof(uint16_t);
        }
    }
    const auto runs = PlanCudaDraftHiddenGather(rankRequests, head.limits, offsets, sources, embed_dim);
    head.inputs.resize(ranks);
    head.logits.resize(ranks);
    draftTP->Run([&](int rank) {
        for (int peer = 0; peer < ranks; ++peer) if ((waitForOwner || peer != rank) && !rankRequests[peer].empty())
            FastllmCudaCurrentThreadStreamWaitEvent(done[peer]);
        auto &projection = *weight["lm_head.weight"].multiDeviceDatas.at(devices[rank]);
        ProjectCudaDraftHeadShard({devices[rank], tpVocabRanges[rank], projection, head.inputs[rank],
            head.logits[rank], head.ownerLogits}, scratch(rank).normalized, embed_dim, sources, offsets, bytes, runs, draftBlock);
        // Separate from the backbone event: a slower peer can still be enqueueing its input reads.
        scratch(rank).RecordPeerEvent(scratch(rank).done);
    });
}

bool NaiveN05FlashModel::RepairDraftHeadRows(DraftHeadShards &head,
        const std::vector<std::vector<int>> &requests, const std::vector<void *> &done,
        const std::vector<int> &retained) {
    // Each projection consumes one request's normalized rows. Compact only
    // newcomers into a small GEMM and leave survivors in their original shard slots.
    int slots = retained.size();
    for (int row : retained) slots = std::max(slots, row + 1);
    std::vector<int> freeSlots, destinations(retained);
    std::vector<bool> used(slots);
    for (int row : retained) if (row >= 0) used.at(row) = true;
    for (int row = slots - 1; row >= 0; --row) if (!used[row]) freeSlots.push_back(row);
    std::vector<int> targets, offsets{0};
    std::vector<const void *> sources;
    std::vector<size_t> bytes;
    const auto &devices = draftTP->devices;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const auto *normalized = static_cast<const uint16_t *>(draftBatchStorage->tpRanks[rank]->normalized.cudaData);
        for (size_t local = 0; local < requests[rank].size(); ++local) {
            const int seq = requests[rank][local];
            if (retained[seq] >= 0) continue;
            destinations[seq] = freeSlots.back();
            freeSlots.pop_back();
            targets.push_back(destinations[seq]);
            sources.push_back(normalized + local * draftBlock * embed_dim);
            bytes.push_back(size_t(head.limits[seq]) * embed_dim * sizeof(uint16_t));
            offsets.push_back(offsets.back() + head.limits[seq]);
        }
    }
    if (targets.size() * 2 >= retained.size()) return false;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const int columns = tpVocabRanges[rank].second - tpVocabRanges[rank].first;
        if (head.logits[rank].expansionBytes < size_t(slots) * draftTokens * columns * sizeof(uint16_t))
            return false;
    }
    head.sourceOffsets = destinations;
    for (int &offset : head.sourceOffsets) offset *= draftTokens;
    head.sourceRows = slots * draftTokens;
    draftTP->Run([&](int rank) {
        auto &worker = *draftBatchStorage->tpRanks[rank];
        auto &shard = head.logits[rank];
        const auto range = tpVocabRanges[rank];
        const int columns = range.second - range.first;
        shard.Resize({1, head.sourceRows, columns});
        if (targets.empty()) return;
        for (void *event : done) if (event) FastllmCudaCurrentThreadStreamWaitEvent(event);
        auto &weightShard = *weight["lm_head.weight"].multiDeviceDatas.at(devices[rank]);
        ProjectCudaDraftHeadShard({devices[rank], range, weightShard, head.inputs[rank],
            worker.repairedHead, nullptr}, worker.normalized, embed_dim, sources, offsets, bytes, {}, draftBlock);
        std::vector<void *> dst;
        std::vector<const void *> src;
        std::vector<size_t> sizes;
        for (size_t i = 0; i < targets.size(); ++i) {
            dst.push_back(static_cast<uint16_t *>(shard.cudaData) + size_t(targets[i]) * draftTokens * columns);
            src.push_back(static_cast<uint16_t *>(worker.repairedHead.cudaData) + size_t(offsets[i]) * columns);
            sizes.push_back(size_t(offsets[i + 1] - offsets[i]) * columns * sizeof(uint16_t));
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(dst.data(), src.data(), sizes.data(),
            dst.size()), "Cannot restore vocabulary rows for new requests.");
        worker.RecordPeerEvent(worker.done);
    });
    return true;
}

#endif

bool NaiveN05FlashModel::RunLayerDraftBatch(const std::vector<int> &anchors,
        const std::vector<DraftContext *> &contexts, Data &normalized, int reserveRows,
        DraftHeadShards *headShards, const FastllmDraftHeadCall *headCall) {
#ifdef USE_CUDA
    GraphCaptureScope capturePolicy(preparingGraphs);

    if (contexts.size() < (draftTP ? 1 : 2) || anchors.size() != contexts.size() ||
        !GetCudaEmbedding() || GetLowMemMode() || draftBlock < 2 || draftBlock >= 32 ||
        draftHeadDim % 4 || draftHeadDim > 256) return false;
    ApplyDraftDevice();
    const std::vector<int> devices = draftTP ? draftTP->devices : std::vector<int>{FastllmCudaGetDevice()};
    const int ranks = devices.size(), device = devices.front();
    const bool dataParallel = draftTP && draftTP->dataParallel;
    const int divisor = draftTP ? draftTP->attentionDivisor : 1;
    const int batch = contexts.size();
    // Keep each request's KV on a stable DP owner, including cancellation,
    // replacement and reordered batches. Only feature rows cross devices.
    std::vector<std::vector<int>> rankRequests(ranks);
    for (size_t i = 0; i < contexts.size(); ++i) {
        if (!contexts[i]) return false;
        if (dataParallel) {
            const int rank = contexts[i]->deviceRank;
            if (rank < 0 || rank >= ranks) return false;
            rankRequests[rank].push_back(i);
        } else for (auto &requests : rankRequests) requests.push_back(i);
    }
    if (headShards && (!CanShardDraftHead() || headShards->limits.size() != contexts.size() ||
        std::any_of(headShards->limits.begin(), headShards->limits.end(), [&](int n) { return n < 1 || n > draftBlock; })))
        return false;
    std::vector<std::shared_ptr<DraftWorkspace>> reusableOwnerBodies;
    std::vector<int> retained;
    if (dataParallel && draftBatchStorage && !preparingGraphs) {
        std::vector<void *> done(ranks);
        bool ready = headShards != nullptr;
        bool headRepaired = false;
        {
            std::lock_guard<std::mutex> guard(historyMutex);
            for (int rank = 0; rank < ranks; ++rank) {
                const auto &requests = rankRequests[rank];
                if (requests.empty()) continue;
                auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                std::lock_guard<std::mutex> lock(queued.mutex);
                if (reserveRows <= static_cast<int>(requests.size()) && queued.Matches(requests, contexts, anchors))
                    done[rank] = queued.bucket->done;
                else ready = false;
            }
            bool ownerLogitsMatch = headShards && !headShards->ownerLogits;
            if (headShards && !ownerLogitsMatch && contexts.size() == 1 &&
                draftBatchStorage->gatheredHeadBuffers.size() == size_t(ranks)) {
                const int ownerRank = contexts.front()->deviceRank;
                ownerLogitsMatch = ownerRank >= 0 && ownerRank < ranks &&
                    draftBatchStorage->gatheredHeadBuffers[ownerRank] == headShards->ownerLogits->cudaData;
            }
            const auto &previous = draftBatchStorage->projectedHeadRows;
            if ((!ready || previous != rankRequests) && verifiedResultConsumer && headShards &&
                !headShards->ownerLogits && previous.size() == size_t(ranks) && !reserveRows) {
                if (!draftBatchStorage->replicatedHeadProjected) retained.assign(batch, -1);
                std::vector<const void *> gathered(ranks);
                for (int rank = 0; rank < ranks; ++rank) {
                    auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                    if (!queued.bucket || queued.consumed || queued.slots.size() != previous[rank].size()) continue;
                    if (done[rank] && std::all_of(rankRequests[rank].begin(), rankRequests[rank].end(),
                            [&](int row) { return headShards->limits[row] == draftTokens; }))
                        gathered[rank] = draftBatchStorage->gatheredHeadBuffers[rank];
                    std::unordered_map<const DraftContext *, size_t> source;
                    for (size_t i = 0; i < queued.slots.size(); ++i)
                        if (queued.slots[i].anchor >= 0) source.emplace(queued.slots[i].owner.get(), i);
                    for (int seq : rankRequests[rank]) {
                        auto it = source.find(contexts[seq]);
                        if (it == source.end()) continue;
                        const auto &s = queued.slots[it->second];
                        if (!retained.empty() && s.anchor == anchors[seq] && s.length == contexts[seq]->committed + 1)
                            retained[seq] = previous[rank][it->second];
                    }
                }
                if (std::any_of(gathered.begin(), gathered.end(), [](const void *p) { return p; }))
                    headShards->gatheredBuffers = std::move(gathered);
                // All old readers must be submitted before any completion event
                // is recorded again or any owner overwrites normalized rows.
                draftTP->Run([&](int) {
                    for (int peer = 0; peer < ranks; ++peer) {
                        const auto &worker = *draftBatchStorage->tpRanks[peer];
                        FastllmCudaCurrentThreadStreamWaitEvent(draftBatchStorage->gatheredHeadBuffers[peer] ?
                            worker.gatheredHeadReady : worker.done);
                    }
                });
                draftBatchStorage->projectedHeadRows.clear();
                draftBatchStorage->gatheredHeadBuffers.clear();
                draftBatchStorage->replicatedHeadProjected = false;
            } else if (ready && ownerLogitsMatch && draftBatchStorage->projectedHeadRows == rankRequests &&
                std::all_of(headShards->limits.begin(), headShards->limits.end(), [&](int n) { return n == draftTokens; })) {
                headShards->gatheredBuffers = std::move(draftBatchStorage->gatheredHeadBuffers);
                draftBatchStorage->projectedHeadRows.clear();
                draftBatchStorage->replicatedHeadProjected = false;
                headRepaired = true;
            } else draftBatchStorage->DrainProjectedHead();
            if (!ready && headShards && verifiedResultConsumer && !draftExperts && !reserveRows) {
                draftTP->Run([&](int rank) {
                    if (done[rank] || rankRequests[rank].empty()) return;
                    auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                    std::lock_guard<std::mutex> lock(queued.mutex);
                    if (RepairDraftBodyRows(rank, rankRequests[rank], contexts, anchors))
                        done[rank] = queued.bucket->done;
                });
                ready = true;
                for (int rank = 0; rank < ranks; ++rank)
                    if (!rankRequests[rank].empty() && !done[rank]) ready = false;
            }
            if (ready && !retained.empty())
                headRepaired = RepairDraftHeadRows(*headShards, rankRequests, done, retained);
            // A different owner can admit or retire a request independently. Keep
            // the normalized backbone outputs of the owner batches that still match.
            // Recompute the vocabulary head over the final row order in this case.
            if (!ready && headShards && verifiedResultConsumer && !draftExperts &&
                std::any_of(done.begin(), done.end(), [](void *event) { return event != nullptr; }))
                reusableOwnerBodies.resize(ranks);
            for (int rank = 0; rank < ranks; ++rank) {
                auto &queued = draftBatchStorage->tpRanks[rank]->ownerReplay;
                std::lock_guard<std::mutex> lock(queued.mutex);
                if (ready && done[rank]) queued.consumed = true;
                else {
                    if (!reusableOwnerBodies.empty() && done[rank])
                        reusableOwnerBodies[rank] = queued.bucket;
                    queued.Join();
                }
            }
        }
        if (ready) {
            headShards->ownerBodies = std::all_of(rankRequests.begin(), rankRequests.end(),
                [](const auto &rows) { return rows.size() <= 1; });
            if (!headRepaired && (headShards->gatheredBuffers.empty() ||
                std::any_of(headShards->gatheredBuffers.begin(), headShards->gatheredBuffers.end(),
                    [](const void *p) { return !p; })))
                RunDraftShardedHead(*headShards, rankRequests, done, true);
            return true;
        }
    }
    const int heads = draftHeads / divisor, kvHeads = std::max(1, draftKvHeads / divisor);
#ifndef USE_ROCM
    const auto fusion = draftTP && !dataParallel && devices == tpDevices
        ? FastllmCudaDraftLayerSupport(ranks, batch, draftBlock, heads, kvHeads, draftHeadDim, draftWindow)
        : FastllmDraftLayerSupport{};
#endif
    auto weightAt = [&](const std::string &name, int rank) -> Data & {
        return draftTP ? *weight[name].multiDeviceDatas.at(devices[rank]) : DraftWeight(name);
    };
    auto cacheAt = [&](DraftContext &context, int rank, int layer) -> std::pair<Data, Data> & {
        return rank && !dataParallel ? context.workspace->tpRanks[rank]->tpKV[layer] : context.kv[layer];
    };
    Data &embedding = weightAt("model.embed_tokens.weight", 0), &mask = weightAt("dspark.mask_embedding", 0);
    if (embedding.dataType != BFLOAT16 || mask.dataType != BFLOAT16 || mask.Count(0) != embed_dim) return false;
    bool bindableCaches = true;
    for (auto *context : contexts) {
        if (context->kv.size() != (size_t)draftLayers ||
            (draftTP && (!context->workspace || context->workspace->tpRanks.size() != devices.size()))) return false;
        for (int rank = 0; rank < ranks; ++rank) if (!dataParallel || rank == context->deviceRank)
        for (int layer = 0; layer < draftLayers; ++layer)
        for (Data *cache : {&cacheAt(*context, rank, layer).first, &cacheAt(*context, rank, layer).second}) {
            if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
                cache->dataDeviceIds.size() != 1 || cache->dataDeviceIds.front() != devices[rank] ||
                cache->dims.size() != 3 ||
                cache->dims[2] != kvHeads * draftHeadDim || cache->expansionDims.size() != 3 ||
                cache->expansionDims[1] < draftWindow + draftBlock) return false;
            if (!cache->cudaData || cache->isPagedKVCache || cache->multiDeviceData ||
                cache->dims[0] != 1 || cache->expansionDims[0] != 1 ||
                cache->expansionDims[2] != kvHeads * draftHeadDim || cache->strides.size() != 3 ||
                cache->strides[1] != kvHeads * draftHeadDim || cache->strides[2] != 1)
                bindableCaches = false;
        }
    }
    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    mask.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    for (auto *context : contexts) if (!context->workspace) {
        context->workspace = std::make_shared<DraftWorkspace>();
        auto &state = *context->workspace;
        state.device = device; state.inputs = {embedding.cudaData, mask.cudaData};
        for (auto &pair : context->kv) for (Data *cache : {&pair.first, &pair.second}) state.inputs.push_back(cache->cudaData);
        state.layers.resize(draftLayers); state.contextLayers.resize(draftLayers);
    }
    // The fused kernel also accepts null KV bindings for padded slots.
    bool dynamicKV = bindableCaches;
    std::vector<int> rankRows;
    for (int rank = 0; rank < ranks; ++rank) {
        rankRows.push_back(rankRequests[rank].size());
        if (!rankRows.back()) continue;
        FastllmCudaSetDevice(devices[rank]);
        dynamicKV = (dataParallel || rankRows.back() >= 8) &&
            FastllmCudaNaiveDraftCacheBindingsSupported(rankRows.back(), draftBlock,
            heads, kvHeads, draftHeadDim, draftWindow) && dynamicKV;
    }
    FastllmCudaSetDevice(device);
    if (!draftBatchStorage || draftBatchStorage->device != device) {
        draftBatchStorage = std::make_shared<DraftWorkspace>();
        draftBatchStorage->device = device;
        for (int gpu : devices) {
            auto scratch = std::make_shared<DraftWorkspace>(); scratch->device = gpu;
            if (draftExperts) scratch->moe = std::make_unique<DraftMoeScratch>();
            draftBatchStorage->tpRanks.push_back(std::move(scratch));
        }
    }
    auto scratch = [&](int rank) -> DraftWorkspace & { return *draftBatchStorage->tpRanks.at(rank); };
    const bool collective = draftTP && draftTP->moe;
    int collectiveRows = 0;
    if (collective) {
        int rows = *std::max_element(rankRows.begin(), rankRows.end());
        if (dynamicKV && GetFastllmEnv().cudaGraph) {
            const int bound = WindowRequestsPerGroup(maxBatch > 0 ? maxBatch : 512, ranks);
            rows = NaiveSpeculativeGraphBucket(std::max(rows, reserveRows), bound);
            for (auto &n : rankRows) if (n) n = rows;
        }
        collectiveRows = draftBlock * rows;
        FastllmCudaPrepareMimoEp8Mega(*draftTP->moe, collectiveRows);
    }
    const bool graphEnabled = GetFastllmEnv().cudaGraph && bindableCaches && (!draftExperts || collective);
    const bool bucketedDP = dataParallel && dynamicKV && graphEnabled && !collective;
    std::shared_ptr<DraftWorkspace> state;
    if (bucketedDP) {
        const int maxLocal = WindowRequestsPerGroup(maxBatch > 0 ? maxBatch : 512, ranks);
        for (int rank = 0; rank < ranks; ++rank) {
            if (!rankRows[rank]) continue;
            rankRows[rank] = NaiveSpeculativeGraphBucket(std::max(rankRows[rank], reserveRows), maxLocal);
            auto &entry = scratch(rank).batchGraphs[rankRows[rank]];
            if (entry) continue;
            FastllmCudaSetDevice(devices[rank]);
            entry = std::make_shared<DraftWorkspace>();
            entry->device = devices[rank];
            entry->done = FastllmCudaEventCreate();
            entry->batchDescriptors.resize(draftLayers);
        }
    } else {
        std::vector<void *> inputs{embedding.cudaData, mask.cudaData};
        if (headCall) inputs.push_back(headCall->state);
        if (graphEnabled) {
            auto found = std::find_if(draftBatchWorkspaces.begin(), draftBatchWorkspaces.end(),
                [&](const std::shared_ptr<DraftWorkspace> &entry) {
                    return entry->device == device && entry->inputs == inputs && !entry->lowLatencyBody &&
                        entry->rankRows == rankRows;
                });
            if (found != draftBatchWorkspaces.end()) {
                state = *found;
                draftBatchWorkspaces.erase(found);
            }
        }
        if (!state) {
            state = std::make_shared<DraftWorkspace>();
            state->device = device;
            state->inputs = std::move(inputs);
            state->rankRows = rankRows;
            if (draftTP) for (int gpu : devices) {
                FastllmCudaSetDevice(gpu);
                auto local = std::make_shared<DraftWorkspace>();
                local->device = gpu;
                local->done = FastllmCudaEventCreate();
                state->tpRanks.push_back(std::move(local));
            }
        }
        if (graphEnabled) {
            draftBatchWorkspaces.push_back(state);
            if (draftBatchWorkspaces.size() > 8) draftBatchWorkspaces.erase(draftBatchWorkspaces.begin());
        }
    }
    FastllmCudaSetDevice(device);
    auto localState = [&](int rank) -> DraftWorkspace & {
        if (bucketedDP) return *scratch(rank).batchGraphs.at(rankRows[rank]);
        return draftTP ? *state->tpRanks[rank] : *state;
    };
    // Install map entries on the caller before rank workers read them.
    for (int gpu : devices) draftLinearGraphWorkspaces[gpu];
    auto run = [&](const std::function<void(int)> &fn) {
        if (draftTP) draftTP->Run(fn); else fn(0);
    };
    // Store token IDs and live lengths after this bucket's KV bindings when
    // the existing descriptor allocation has room. Views depend only on the
    // captured bucket; each replay uploads fresh request data, including padding.
    auto packedInputs = [&](int count) {
        return headCall || (bucketedDP && size_t(count) * (2 * draftLayers + 1) <=
            size_t(std::max(maxBatch, count)) * 2 * draftLayers + 1);
    };
    auto upload = [&](int rank) {
        auto &r = scratch(rank);
        const auto &requests = rankRequests[rank];
        if (requests.empty()) return;
        const int count = rankRows[rank];
        auto copy = [&](Data &target, DataType type, const void *host, const std::vector<int> &dims) {
            target.dataType = type; target.UpdateUnitSize(); target.Resize(dims);
            target.ToDevice(DataDevice::CUDA, {devices[rank]}, false); target.Allocate(false);
            const size_t bytes = target.GetBytes();
            FastllmCudaCopyMtpHostInput(target.cudaData, host, bytes);
        };
        std::vector<float> localTokens(count);
        std::vector<int> localLengths(count);
        for (size_t row = 0; row < requests.size(); ++row) {
            const int seq = requests[row];
            localTokens[row] = anchors[seq];
            localLengths[row] = contexts[seq]->committed + 1;
        }
        const bool packed = packedInputs(count);
        if (!packed) {
            copy(r.id, FLOAT32, localTokens.data(), {1, count});
            copy(r.live, INT32, localLengths.data(), {count});
        }
        if (dynamicKV || graphEnabled || headCall) {
            const size_t slots = size_t(draftLayers) * count * 2;
            std::vector<uint64_t> bindings(slots + (packed ? count : 0));
            if (headCall && rank == 0) headCall->request.AppendTo(bindings);
            for (int layer = 0; layer < draftLayers; ++layer) for (size_t row = 0; row < requests.size(); ++row) {
                auto &cache = cacheAt(*contexts[requests[row]], rank, layer);
                const size_t slot = (size_t(layer) * count + row) * 2;
                bindings[slot] = (uint64_t)cache.first.cudaData;
                bindings[slot + 1] = (uint64_t)cache.second.cudaData;
            }
            if (packed) {
                auto *tail = reinterpret_cast<unsigned char *>(bindings.data() + slots);
                std::memcpy(tail, localTokens.data(), count * sizeof(float));
                std::memcpy(tail + count * sizeof(float), localLengths.data(), count * sizeof(int));
            }
            r.batchKV.dataType = INT32; r.batchKV.UpdateUnitSize();
            if (headCall) r.batchKV.Resize({int(bindings.size() * 2)});
            else r.batchKV.Resize({draftLayers * std::max(maxBatch, count) * 4 + (bucketedDP ? 2 : 0)});
            r.batchKV.ToDevice(DataDevice::CUDA, {devices[rank]}, false); r.batchKV.Allocate(false);
            const size_t bytes = bindings.size() * sizeof(uint64_t);
            FastllmCudaCopyMtpHostInput(r.batchKV.cudaData, bindings.data(), bytes);
        }
    };
    auto body = [&](int rank, bool reduce = true) {
        const auto &selected = rankRequests[rank];
        if (selected.empty()) {
            if (collective) {
                Data empty(BFLOAT16, {0, embed_dim}), unused;
                for (int layer = 0; layer < draftLayers; ++layer)
                    RunDraftMoe(layer, rank, empty, unused, *scratch(rank).moe, collectiveRows, reduce);
            }
            return;
        }
        std::vector<DraftContext *> localContexts;
        for (int i : selected) localContexts.push_back(contexts[i]);
        // Only geometry is captured. Padded slots bind null in the replay table.
        if (bucketedDP || collective) localContexts.resize(rankRows[rank], localContexts.front());
#ifndef USE_ROCM
        FastllmCudaLinearGraphScope linearScope(draftLinearGraphWorkspaces.at(devices[rank]));
#endif
        auto w = [&](const std::string &name) -> Data & { return weightAt(name, rank); };
        auto linear = [&](Data &input, Data &weight, Data &output) {
            // TP uses the existing cached Lt/GEMV dispatch. The strided-GEMM
            // API can lazily change CUDA kernel attributes between collectives.
            if (!draftTP || (dataParallel && PreferCudaDraftReplicaMatMul(input, weight))) DraftLinear(input, weight, output);
            else Linear(input, weight, Data(), output);
        };
        auto allReduce = [&](Data &value, Data &reduced) {
            if (!draftTP || dataParallel) return;
            // Keep both typed allocations stable across graph variants.
            // In-place conversion replaces the shared BF16 pointer during
            // capture/replay transitions and defeats workspace reuse.
            ToDataType(value, reduced, FLOAT32);
            if (reduce) FastllmCudaNaiveDraftTPReduce(draftTP->group, rank, reduced);
            ToDataType(reduced, value, BFLOAT16);
        };
        auto &r = scratch(rank);
        if (r.layers.empty()) r.layers.resize(draftLayers);
        Data packedIds, packedLive;
        const int count = rankRows[rank];
        const bool packed = packedInputs(count);
        if (packed) {
            const size_t tail = size_t(draftLayers) * count * 2 * sizeof(uint64_t);
            packedIds.FakeFrom(r.batchKV, tail);
            packedIds.dataType = FLOAT32; packedIds.UpdateUnitSize(); packedIds.Resize({1, count});
            packedLive.FakeFrom(r.batchKV, tail + count * sizeof(float)); packedLive.Resize({count});
        }
        Data &ids = packed ? packedIds : r.id, &live = packed ? packedLive : r.live;
        Data &result = r.normalized;
        auto addNorm = [&](Data &hidden, Data &branch, Data &gamma, Data &output) {
            gamma.ToDevice(DataDevice::CUDA, std::vector<int>{devices[rank]});
            if (hidden.dataType == BFLOAT16 && branch.dataType == BFLOAT16 &&
                    gamma.dataType == FLOAT32 && gamma.Count(0) == hidden.dims.back()) {
                FastllmCudaNaiveAddDecodeRMSNorm(hidden, branch, gamma, draftEps, output);
            } else {
                AddTo(hidden, branch);
                KimiK3RMSNorm(hidden, gamma, draftEps, output);
            }
        };
        auto reduceAddNorm = [&](Data &hidden, Data &branch, Data &reduced, Data &gamma,
                                 Data &output, bool needsReduce) {
#ifndef USE_ROCM
            if (needsReduce && reduce && fusion.reduceNorm &&
                FastllmCudaTryDraftReduceAddNorm(devices[rank], draftEps, hidden, branch, gamma, output))
                return;
#endif
            if (needsReduce) allReduce(branch, reduced);
            addNorm(hidden, branch, gamma, output);
        };
        Data &embedding = w("model.embed_tokens.weight"), &mask = w("dspark.mask_embedding");
        struct Request { Data positions, live; };
        std::vector<Request> requests(localContexts.size());
        auto append = [](Data &batch, Data &part, bool first) {
            if (first) Copy(part, batch);
            else { Data joined; Cat(batch, part, 1, joined); Copy(joined, batch); }
        };
        Data &hidden = r.hidden, &positions = r.positions, &normed = r.combined;
        bool preparedEmbedding = false;
#ifndef USE_ROCM
        if (headCall)
            preparedEmbedding = FastllmCudaPrepareDraftEmbedding(
                ids, live, embedding, mask, w("dspark.layers.0.input_layernorm.weight"), hidden, positions,
                normed, draftEps, devices[rank]);
#endif
        if (!preparedEmbedding)
            FastllmCudaNaiveDraftInput(ids, embedding, mask, live, draftBlock, hidden, positions);
        for (size_t row = 0; row < localContexts.size(); ++row) {
            requests[row].positions.Resize({1, draftBlock});
            requests[row].positions.FakeFrom(positions, row * draftBlock * sizeof(float));
            requests[row].live.Resize({1}); requests[row].live.FakeFrom(live, row * sizeof(int));
        }
        if (!preparedEmbedding) KimiK3RMSNorm(hidden, w("dspark.layers.0.input_layernorm.weight"), draftEps, normed);
        for (int layer = 0; layer < draftLayers; ++layer) {
            const std::string p = "dspark.layers." + std::to_string(layer) + ".";
            auto &l = r.layers[layer];
            Data &qkv = l.qkv, &qs = l.q, &ks = l.k, &vs = l.v, &attention = l.attention;
            Data &output = l.output;
            const bool merged = weight.weight.count(p + "self_attn.mergeqkv.weight");
            std::vector<FastllmNaiveDraftRow> descriptors;
            for (size_t row = 0; row < localContexts.size(); ++row) {
                auto *context = localContexts[row];
                auto &cache = cacheAt(*context, rank, layer);
                const auto *table = static_cast<const void *const *>(r.batchKV.cudaData);
                const auto *pair = graphEnabled && !dynamicKV ? table + 2 * (layer * localContexts.size() + row) : nullptr;
                descriptors.push_back({&cache.first, &cache.second, &requests[row].positions,
                    &requests[row].live, !dynamicKV && std::min(context->committed, draftWindow - 1) + draftBlock <= 256, pair});
            }
            Data &packed = l.packed, &query = l.query, &scores = l.scores;
            Data bindings(INT32, {(int)localContexts.size(), 4});
            if (dynamicKV) bindings.FakeFrom(r.batchKV, (size_t)layer * localContexts.size() * 2 * sizeof(uint64_t));
            DraftCollectiveLayer collectiveAttention{};
#ifndef USE_ROCM
            collectiveAttention = {fusion.attention && reduce && bindableCaches && (dynamicKV || graphEnabled),
                &l.attentionProjection, &live, &r.batchKV, layer};
#endif
            const DraftLayerParallel attentionPlacement{devices, rank, divisor};
            bool fusedAttention = false;
            if (merged) {
                const DraftAttentionWeights weights{&w(p + "self_attn.mergeqkv.weight"),
                    w(p + "self_attn.o_proj.weight"), w(p + "self_attn.q_norm.weight"),
                    w(p + "self_attn.k_norm.weight"), w(p + "post_attention_layernorm.weight")};
                fusedAttention = TryCudaDraftAttention(attentionPlacement,
                    {heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta}, descriptors,
                    dynamicKV ? &bindings : nullptr, normed, weights, hidden, qkv, attention, output, r.layers.front().scores, &collectiveAttention);
            }
            if (!fusedAttention) {
                if (merged) linear(normed, w(p + "self_attn.mergeqkv.weight"), qkv);
                else {
                    linear(normed, w(p + "self_attn.q_proj.weight"), qs);
                    linear(normed, w(p + "self_attn.k_proj.weight"), ks);
                    linear(normed, w(p + "self_attn.v_proj.weight"), vs);
                    Data qk;
                    Cat(qs, ks, -1, qk); Cat(qk, vs, -1, packed);
                }
                const bool batchedAttention = FastllmCudaNaiveBatchDraftQKV(merged ? qkv : packed,
                        w(p + "self_attn.q_norm.weight"), w(p + "self_attn.k_norm.weight"),
                        descriptors, query, heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta,
                        &localState(rank).batchDescriptors[layer], dynamicKV ? &bindings : nullptr) &&
                    FastllmCudaNaiveBatchDraftAttention(query, descriptors, heads, kvHeads,
                        draftHeadDim, draftWindow, scores, attention, dynamicKV ? &bindings : nullptr);
                if (!batchedAttention) {
                    // Scalar attention embeds the current request's KV addresses.
                    localState(rank).disabled = true;
                    Data part;
                    for (size_t row = 0; row < selected.size(); ++row) {
                        auto &r = requests[row]; auto &cache = cacheAt(*localContexts[row], rank, layer);
                        Data raw, q, k, v, scores;
                        const int begin = row * draftBlock, end = begin + draftBlock;
                        if (merged) Split(qkv, 1, begin, end, raw);
                        if (!merged || !FastllmCudaNaiveDraftQKV(raw,
                                w(p + "self_attn.q_norm.weight"), w(p + "self_attn.k_norm.weight"),
                                r.positions, r.live, cache.first, cache.second, q,
                                heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta)) {
                            if (merged) {
                                const int qw = heads * draftHeadDim, kw = kvHeads * draftHeadDim;
                                Split(raw, -1, 0, qw, q); Split(raw, -1, qw, qw + kw, k);
                                Split(raw, -1, qw + kw, qw + 2 * kw, v);
                            } else {
                                Split(qs, 1, begin, end, q); Split(ks, 1, begin, end, k); Split(vs, 1, begin, end, v);
                            }
                            q.Reshape({1, draftBlock * heads, draftHeadDim});
                            k.Reshape({1, draftBlock * kvHeads, draftHeadDim});
                            KimiK3RMSNorm(q, w(p + "self_attn.q_norm.weight"), draftEps, q);
                            KimiK3RMSNorm(k, w(p + "self_attn.k_norm.weight"), draftEps, k);
                            q.Reshape({1, draftBlock, heads * draftHeadDim});
                            k.Reshape({1, draftBlock, kvHeads * draftHeadDim});
                            FastllmCudaNaiveRope(q, r.positions, heads, draftHeadDim, draftHeadDim, draftTheta);
                            FastllmCudaNaiveRope(k, r.positions, kvHeads, draftHeadDim, draftHeadDim, draftTheta);
                            FastllmCudaNaiveAppendVerifyCache(cache.first, cache.second, k, v, r.live, draftWindow);
                        }
                        const bool shortAttention = std::min(localContexts[row]->committed, draftWindow - 1) + draftBlock <= 256;
                        FastllmCudaNaiveDraftAttention(q, cache.first, cache.second, r.live,
                            heads, kvHeads, draftHeadDim, draftWindow, shortAttention, scores, part);
                        append(attention, part, row == 0);
                    }
                    // Padding has no KV owner. Only extend the projection input.
                    for (size_t row = selected.size(); row < localContexts.size(); ++row)
                        append(attention, part, false);
                }
                linear(attention, w(p + "self_attn.o_proj.weight"), output);
                reduceAddNorm(hidden, output, l.reduced, w(p + "post_attention_layernorm.weight"), normed,
                              draftTP && draftTP->attentionDivisor > 1);
            }
            const bool last = layer + 1 == draftLayers;
            Data &gamma = last ? w("dspark.norm.weight") :
                w("dspark.layers." + std::to_string(layer + 1) + ".input_layernorm.weight");
            Data &next = last ? result : normed;
            if (draftExperts) {
                RunDraftMoe(layer, rank, normed, output, *r.moe, collectiveRows, reduce);
                reduceAddNorm(hidden, output, l.reduced, gamma, next, false);
            } else {
                DraftCollectiveLayer collectiveMlp{};
#ifndef USE_ROCM
                collectiveMlp = {fusion.mlp && reduce, &l.mlpProjection};
#endif
                auto finish = [&] { reduceAddNorm(hidden, output, l.reduced, gamma, next, true); };
                RunDenseDraftMlp({devices, rank, dataParallel ? 1 : ranks}, count,
                    weight.weight.count(p + "mlp.gateup_proj.weight"), p, w, linear, finish,
                    normed, hidden, gamma, draftEps, l, next, &collectiveMlp);
            }
        }
#ifndef USE_ROCM
        if (headCall && reduce)
            FastllmCudaLaunchDraftProposal(headCall->state, rank, result, r.batchKV, draftLayers);
#endif
    };
    if (bucketedDP) {
        std::vector<bool> needsWarm(ranks, false);
        bool anyWarm = false;
        for (int rank = 0; rank < ranks; ++rank) {
            if (!rankRequests[rank].empty() && !localState(rank).graphs[0].exec) {
                needsWarm[rank] = true;
                anyWarm = true;
            }
        }
        if (anyWarm) {
            // Warm up all uncaptured ranks first so no thread runs allocations or
            // stream syncs concurrently with the process-wide graph memory pool.
            run([&](int rank) {
                if (!needsWarm[rank]) return;
                auto &entry = localState(rank);
                const auto before = scratch(rank).Pointers();
                upload(rank);
                body(rank);
                FastllmCudaSyncCurrentThreadStream();
                if (before != scratch(rank).Pointers())
                    for (auto &other : scratch(rank).batchGraphs)
                        if (other.second.get() != &entry) other.second->graphs[0].Clear();
            });
            if (preparingGraphs) {
                for (int target = 0; target < ranks; ++target) {
                    if (!needsWarm[target] || localState(target).disabled) continue;
                    run([&](int rank) {
                        if (rank != target) return;
                        auto &entry = localState(rank);
                        auto &graph = entry.graphs[0];
                        if (graph.Capture([&] { body(rank); }, entry.disabled) &&
                            !draftExperts && packedInputs(rankRows[rank]) &&
                            (rankRows[rank] > 1 || FastllmCudaNaivePrepareKVBody(graph.graph, draftLayers, graph.kvBody)) &&
                            !entry.ownerPacket)
                            entry.ownerPacket = FastllmCudaHostMalloc(size_t(rankRows[rank]) * (2 * draftLayers + 1) * sizeof(uint64_t));
                    });
                }
            }
        }
        run([&](int rank) {
            if (rankRequests[rank].empty()) return;
            auto &entry = localState(rank);
            if (!reusableOwnerBodies.empty() && reusableOwnerBodies[rank].get() == &entry) return;
            if (!needsWarm[rank]) upload(rank);
            if (entry.graphs[0].exec) AssertInFastLLM(FastllmCudaGraphLaunch(entry.graphs[0].exec), "Cannot replay draft DP graph");
            if (ranks > 1) scratch(rank).RecordPeerEvent(entry.done);
            else FastllmCudaEventRecordCurrentThread(entry.done);
        });
        if (!headShards) for (int rank = 1; rank < ranks; ++rank) if (!rankRequests[rank].empty())
            FastllmCudaCurrentThreadStreamWaitEvent(localState(rank).done);
    } else {
        for (int rank = 0; rank < ranks; ++rank) localState(rank).batchDescriptors.resize(draftLayers);
        std::vector<std::vector<void *>> before;
        for (int rank = 0; rank < ranks; ++rank) before.push_back(scratch(rank).Pointers());
        auto invalidateMoved = [&]() {
            bool changed = false;
            for (int rank = 0; rank < ranks; ++rank) changed = changed || before[rank] != scratch(rank).Pointers();
            if (!changed) return;
            for (auto &other : draftBatchWorkspaces) if (other != state) {
                other->graphs[0].Clear();
                for (auto &rank : other->tpRanks) rank->graphs[0].Clear();
            }
        };
        run(upload);
        if (draftTP && !state->warmed) {
            // Initialize every GEMM plan/kernel before any rank enters NCCL.
            // Only speculative scratch is written; committed KV is unchanged.
            // A CUDA lazy-load/attribute update while another rank is already
            // waiting in a collective can otherwise deadlock the driver.
            run([&](int rank) { body(rank, false); ForceDeviceSync(); });
            state->warmed = true;
        }
        bool useGraph = graphEnabled && !state->disabled &&
            (preparingGraphs || localState(0).graphs[0].exec);
        if (useGraph && !localState(0).graphs[0].exec) {
            run([&](int rank) { body(rank); ForceDeviceSync(); });
            invalidateMoved();
            if (std::any_of(state->tpRanks.begin(), state->tpRanks.end(),
                            [](const auto &rank) { return rank->disabled; }) || state->disabled) {
                state->disabled = true;
                useGraph = false;
            } else if (!draftTP) useGraph = state->graphs[0].Capture([&] { body(0); }, state->disabled);
            else {
                std::vector<int> ready(ranks);
                auto allReady = [&] { return std::all_of(ready.begin(), ready.end(), [](int n) { return n != 0; }); };
                run([&](int rank) { ready[rank] = FastllmCudaGraphPrepareCaptureDevice(); });
                bool pool = allReady() && FastllmCudaGraphMemoryPoolBegin(), ok = pool;
                if (pool) {
                    run([&](int rank) { FastllmCudaClearThreadError(); ready[rank] = FastllmCudaGraphBeginCapture(); });
                    ok = allReady();
                    run([&](int rank) {
                        if (!ready[rank]) return;
                        if (ok) body(rank);
                        ready[rank] = FastllmCudaGraphEndCapture(&localState(rank).graphs[0].graph) &&
                                      !FastllmCudaGetThreadError() && !localState(rank).disabled;
                    });
                    ok = FastllmCudaGraphMemoryPoolEnd(state->graphs[0].reserved) && ok && allReady();
                    if (ok) {
                        run([&](int rank) { auto &g = localState(rank).graphs[0]; ready[rank] = FastllmCudaGraphInstantiate(g.graph, &g.exec); });
                        ok = allReady();
                    }
                }
                if (!ok) {
                    run([&](int rank) { localState(rank).graphs[0].Clear(); FastllmCudaClearLastError(); FastllmCudaClearThreadError(); });
                    state->graphs[0].Clear(); state->disabled = true; useGraph = false;
                }
            }
        }
        // Capture can also materialize operator-owned buffers after warmup.
        // Retire other variants before replay if any shared address moved.
        invalidateMoved();
        run([&](int rank) {
            auto &r = localState(rank);
#ifndef USE_ROCM
            auto &g=r.graphs[0];
            if (headCall && preparingGraphs && maxBatch==1 && useGraph && !g.canContinue)
                g.canContinue = FastllmCudaCanContinueDraftGraph(g.graph);
#endif
            if (useGraph) AssertInFastLLM(FastllmCudaGraphLaunch(r.graphs[0].exec), "Naive batch draft graph launch failed.");
            else body(rank);
            if (ranks > 1) scratch(rank).RecordPeerEvent(r.done);
            else if (draftTP) FastllmCudaEventRecordCurrentThread(r.done);
        });
#ifndef USE_ROCM
        if (headCall && useGraph && maxBatch == 1) {
            draftBatchStorage->replay.Bind(state, headCall->state,
                [graph = state.get(), scratch = draftBatchStorage.get()](int rank) {
                    auto &g = graph->tpRanks[rank]->graphs[0];
                    return FastllmDraftGraphRank{g.canContinue ? g.exec : nullptr, scratch->tpRanks[rank]->batchKV.cudaData};
                });
        }
#endif
        if (!useGraph) invalidateMoved();
        if (draftTP && !headShards && !headCall) for (int rank = 1; rank < ranks; ++rank)
            FastllmCudaCurrentThreadStreamWaitEvent(localState(rank).done);
        if (!useGraph) invalidateMoved();
    }
    if (headCall) {
        FastllmCudaCurrentThreadStreamWaitEvent(localState(0).done);
        return true;
    }
    if (headShards) {
        headShards->collectiveDynamicKV = collective && dynamicKV;
        headShards->ownerBodies = bucketedDP;
        for (int rank = 0; rank < ranks && headShards->ownerBodies; ++rank)
            if (!rankRequests[rank].empty())
                headShards->ownerBodies = rankRows[rank] == 1 && localState(rank).graphs[0].kvBody.exec;
        std::vector<void *> done(ranks);
        for (int rank = 0; rank < ranks; ++rank)
            if (!rankRequests[rank].empty()) done[rank] = localState(rank).done;
        if (retained.empty() || !RepairDraftHeadRows(*headShards, rankRequests, done, retained))
            RunDraftShardedHead(*headShards, rankRequests, done, false);
        return true;
    }
    if (dataParallel) {
        normalized.dataType = BFLOAT16; normalized.UpdateUnitSize();
        normalized.Resize({1, batch * draftBlock, embed_dim});
        normalized.ToDevice(DataDevice::CUDA, {device}, false); normalized.Allocate(false);
        std::vector<void *> destinations;
        std::vector<const void *> sources;
        std::vector<size_t> sizes;
        const size_t width = size_t(draftBlock) * embed_dim;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto &requests = rankRequests[rank];
            for (size_t row = 0; row < requests.size(); ++row) {
                destinations.push_back((uint16_t *)normalized.cudaData + size_t(requests[row]) * width);
                sources.push_back((const uint16_t *)scratch(rank).normalized.cudaData + row * width);
                sizes.push_back(width * sizeof(uint16_t));
            }
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(destinations.data(),
            sources.data(), sizes.data(), sizes.size()), "Draft DP output gathering failed.");
        // Workers may reuse their scratch on the next round. Complete the
        // root-stream peer reads before returning ownership to the scheduler.
        FastllmCudaSyncCurrentThreadStream();
    } else {
        scratch(0).normalized.Resize({1, batch * draftBlock, embed_dim});
        Copy(scratch(0).normalized, normalized);
    }
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::BorrowDraftLookahead(const std::vector<int> &anchors,
        const std::vector<DraftContext *> &contexts, Data &hidden) {
#if defined(USE_CUDA) && defined(FASTLLM_ENABLE_DRAFT_FUSED)
    std::lock_guard<std::mutex> guard(historyMutex);
    if (!draftBatchStorage || !draftBatchStorage->ConsumeLookahead(anchors, contexts)) return false;
    ApplyDraftDevice();
    // The view is consumed within this forward. Keep the cross-rank join for
    // consumers which fall back after inspecting the request's sampling mode.
    for (const auto &rank : draftBatchStorage->tpRanks)
        FastllmCudaCurrentThreadStreamWaitEvent(rank->prefetchReady);
    const auto &source = draftBatchStorage->tpRanks.front()->normalized;
    hidden.FakeFrom(source, 0);
    hidden.Resize(source.dims);
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::RunDraftLowLatencyBatch(const std::vector<int> &anchors,
        const std::vector<DraftContext *> &contexts, Data &normalized, int, DraftHeadShards *, const FastllmDraftHeadCall *) {
    GraphCaptureScope capturePolicy(preparingGraphs);
#ifdef USE_CUDA
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    std::lock_guard<std::mutex> lookaheadGuard(historyMutex);

    if (draftBatchStorage) {
        auto &storage = *draftBatchStorage;
        if (storage.ConsumeLookahead(anchors, contexts)) {
            ApplyDraftDevice();
            for (const auto &rank : storage.tpRanks)
                FastllmCudaCurrentThreadStreamWaitEvent(rank->prefetchReady);
            Copy(storage.tpRanks.front()->normalized, normalized);
            return true;
        }
        storage.nextReady = false;
        storage.JoinLookahead();
        storage.nextGraph.reset(); storage.nextOwners.clear();
        storage.fusedContexts.clear();
    }
#endif
    if (contexts.empty() || anchors.size() != contexts.size() ||
        !GetCudaEmbedding() || GetLowMemMode() || draftBlock < 2 || draftBlock >= 32 ||
        draftHeadDim % 4 || draftHeadDim > 256) return false;
    ApplyDraftDevice();
    const std::vector<int> devices = draftTP ? draftTP->devices : std::vector<int>{FastllmCudaGetDevice()};
    const int ranks = devices.size(), device = devices.front();
    const bool dataParallel = draftTP && draftTP->dataParallel;
    const int divisor = draftTP ? draftTP->attentionDivisor : 1;
    const int batch = contexts.size();
    // Keep each request's KV on a stable DP owner, including cancellation,
    // replacement and reordered batches. Only feature rows cross devices.
    std::vector<std::vector<int>> rankRequests(ranks);
    for (size_t i = 0; i < contexts.size(); ++i) {
        if (!contexts[i]) return false;
        if (dataParallel) {
            const int rank = contexts[i]->deviceRank;
            if (rank < 0 || rank >= ranks) return false;
            rankRequests[rank].push_back(i);
        } else for (auto &requests : rankRequests) requests.push_back(i);
    }
    const int heads = draftHeads / divisor, kvHeads = std::max(1, draftKvHeads / divisor);
    auto weightAt = [&](const std::string &name, int rank) -> Data & {
        return draftTP ? *weight[name].multiDeviceDatas.at(devices[rank]) : DraftWeight(name);
    };
    auto cacheAt = [&](DraftContext &context, int rank, int layer) -> std::pair<Data, Data> & {
        return rank && !dataParallel ? context.workspace->tpRanks[rank]->tpKV[layer] : context.kv[layer];
    };
    Data &embedding = weightAt("model.embed_tokens.weight", 0), &mask = weightAt("dspark.mask_embedding", 0);
    if (embedding.dataType != BFLOAT16 || mask.dataType != BFLOAT16 || mask.Count(0) != embed_dim) return false;
    for (auto *context : contexts) {
        if (!context || context->kv.size() != (size_t)draftLayers ||
            (draftTP && (!context->workspace || context->workspace->tpRanks.size() != devices.size()))) return false;
        for (int rank = 0; rank < ranks; ++rank) if (!dataParallel || rank == context->deviceRank)
        for (int layer = 0; layer < draftLayers; ++layer)
        for (Data *cache : {&cacheAt(*context, rank, layer).first, &cacheAt(*context, rank, layer).second})
            if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
                cache->dataDeviceIds != std::vector<int>{devices[rank]} || !cache->cudaData ||
                cache->isPagedKVCache || cache->multiDeviceData || cache->dims.size() != 3 ||
                cache->dims[0] != 1 || cache->dims[2] != kvHeads * draftHeadDim ||
                cache->expansionDims.size() != 3 || cache->expansionDims[0] != 1 ||
                cache->expansionDims[1] < draftWindow + draftBlock ||
                cache->expansionDims[2] != kvHeads * draftHeadDim || cache->strides.size() != 3 ||
                cache->strides[1] != kvHeads * draftHeadDim || cache->strides[2] != 1) return false;
    }
    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    mask.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    for (auto *context : contexts) if (!context->workspace) {
        context->workspace = std::make_shared<DraftWorkspace>();
        auto &state = *context->workspace;
        state.device = device; state.inputs = {embedding.cudaData, mask.cudaData};
        for (auto &pair : context->kv) for (Data *cache : {&pair.first, &pair.second}) state.inputs.push_back(cache->cudaData);
        state.layers.resize(draftLayers); state.contextLayers.resize(draftLayers);
    }
    // A stable device table decouples graph lifetime from request KV lifetime.
    // Graph-capable attention reads each row's live length and KV pointers on device.
    // Scalar attention with embedded request addresses is rejected before capture.
    bool dynamicKV = true;
    std::vector<int> rankRows;
    for (int rank = 0; rank < ranks; ++rank) {
        rankRows.push_back(rankRequests[rank].size());
        if (!rankRows.back()) continue;
        FastllmCudaSetDevice(devices[rank]);
        dynamicKV = FastllmCudaNaiveDraftCacheBindingsSupported(rankRows.back(), draftBlock,
            heads, kvHeads, draftHeadDim, draftWindow) && dynamicKV;
    }
    FastllmCudaSetDevice(device);
    std::vector<void *> inputs{embedding.cudaData, mask.cudaData};
    std::shared_ptr<DraftWorkspace> state;
    if (GetFastllmEnv().cudaGraph) {
        auto found = std::find_if(draftBatchWorkspaces.begin(), draftBatchWorkspaces.end(),
            [&](const std::shared_ptr<DraftWorkspace> &entry) {
                return entry->device == device && entry->inputs == inputs && entry->lowLatencyBody &&
                    entry->rankRows == rankRows;
            });
        if (found != draftBatchWorkspaces.end()) {
            state = *found; draftBatchWorkspaces.erase(found);
        }
    }
    if (!state) {
        state = std::make_shared<DraftWorkspace>();
        state->device = device; state->inputs = std::move(inputs); state->lowLatencyBody = true;
        // Dynamic KV bindings may reuse a graph across owners, but each rank's
        // row count still determines its captured projection/attention shapes.
        state->rankRows = std::move(rankRows);
        if (draftTP) for (int gpu : devices) {
            auto local = std::make_shared<DraftWorkspace>(); local->device = gpu;
            FastllmCudaSetDevice(gpu); local->done = FastllmCudaEventCreate();
            state->tpRanks.push_back(std::move(local));
        }
        FastllmCudaSetDevice(device);
    }
    if (GetFastllmEnv().cudaGraph) {
        draftBatchWorkspaces.push_back(state);
        // Keep a small eager cache as well: unsupported ragged shapes must not
        // repeat GEMM preparation on every round. Never evict a prepared graph.
        if (!preparingGraphs) {
            auto eager = [](const auto &entry) {
                return !entry->graphs[0].exec && std::none_of(entry->tpRanks.begin(), entry->tpRanks.end(),
                    [](const auto &rank) { return rank->graphs[0].exec != nullptr; });
            };
            if (std::count_if(draftBatchWorkspaces.begin(), draftBatchWorkspaces.end(), eager) > 8)
                draftBatchWorkspaces.erase(std::find_if(draftBatchWorkspaces.begin(), draftBatchWorkspaces.end(), eager));
        }
    }
    auto localState = [&](int rank) -> DraftWorkspace & { return draftTP ? *state->tpRanks[rank] : *state; };
    if (!draftBatchStorage || draftBatchStorage->device != device) {
        draftBatchStorage = std::make_shared<DraftWorkspace>();
        draftBatchStorage->device = device;
        for (int gpu : devices) {
            auto scratch = std::make_shared<DraftWorkspace>(); scratch->device = gpu;
            draftBatchStorage->tpRanks.push_back(std::move(scratch));
        }
    }
    auto scratch = [&](int rank) -> DraftWorkspace & { return *draftBatchStorage->tpRanks.at(rank); };
    // Install map entries on the caller before rank workers read them.
    for (int gpu : devices) draftLinearGraphWorkspaces[gpu];
    auto run = [&](const std::function<void(int)> &fn) {
        if (draftTP) draftTP->Run(fn); else fn(0);
    };
    std::vector<int> lengths(contexts.size());
    for (size_t row = 0; row < contexts.size(); ++row) lengths[row] = contexts[row]->committed + 1;
    auto upload = [&](int rank) {
        auto &r = scratch(rank);
        const auto &requests = rankRequests[rank];
        if (requests.empty()) return;
        std::vector<int> localAnchors, localLengths;
        for (int row : requests) {
            localAnchors.push_back(anchors[row]);
            localLengths.push_back(lengths[row]);
        }
        r.UploadInputs(localAnchors, localLengths, maxBatch > 0 ? maxBatch : 512);
        std::vector<const void *> bindings;
        for (int layer = 0; layer < draftLayers; ++layer)
        for (int row : requests) {
            auto &pair = cacheAt(*contexts[row], rank, layer);
            bindings.push_back(pair.first.cudaData); bindings.push_back(pair.second.cudaData);
        }
        r.cacheTable.dataType = INT32; r.cacheTable.UpdateUnitSize();
        r.cacheTable.Resize({(int)(bindings.size() * sizeof(void *) / sizeof(int))});
        r.cacheTable.ToDevice(DataDevice::CUDA, {devices[rank]}, false); r.cacheTable.Allocate(false);
        if (bindings != r.uploadedCacheBindings || r.cacheTable.cudaData != r.uploadedCacheTable) {
            FastllmCudaCopyFromHostToDevice(r.cacheTable.cudaData, bindings.data(), r.cacheTable.GetBytes());
            r.uploadedCacheBindings = bindings; r.uploadedCacheTable = r.cacheTable.cudaData;
        }

        };
    std::vector<int> rebindable(ranks, 1);
    bool fusedBackbone = false;
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    // Capability dispatch precedes every collective. All ranks either use
    // this path or the original one, including unsupported batch shapes.
    const DraftBodyShape shape{divisor, heads, kvHeads, draftHeadDim, draftBlock, embed_dim, draftLayers, draftWindow};
    if (draftTP && !dataParallel && !draftBatchStorage->fusedUnavailable &&
        CudaDraftBodySupportsShape(ranks, shape, contexts.size())) {
        if (!draftBatchStorage->fused) {
            std::vector<DraftBodyWeights> layers;
            layers.reserve(ranks * draftLayers);
            for (int gpu : devices) {
                for (int layer = 0; layer < draftLayers; ++layer) {
                    const std::string p = "dspark.layers." + std::to_string(layer) + ".";
                    auto tensor = [&](const char *name) -> const Data * {
                        auto it = weight.weight.find(p + name);
                        if (it == weight.weight.end()) return nullptr;
                        auto shard = it->second.multiDeviceDatas.find(gpu);
                        return shard == it->second.multiDeviceDatas.end() ? nullptr : shard->second;
                    };
                    layers.push_back({tensor("self_attn.mergeqkv.weight"), tensor("self_attn.o_proj.weight"),
                        tensor("input_layernorm.weight"), tensor("self_attn.q_norm.weight"),
                        tensor("self_attn.k_norm.weight"), tensor("mlp.gateup_proj.weight"),
                        tensor("mlp.down_proj.weight"), tensor("post_attention_layernorm.weight")});
                }
            }
            draftBatchStorage->fused = CreateCudaDraftBody(devices, shape, layers, draftEps, draftTheta);
            draftBatchStorage->fusedUnavailable = !draftBatchStorage->fused;
            if (draftBatchStorage->fused && RankDraftFeatures()) {
                auto &fc = weight["dspark.fc.weight"], &norm = weight["dspark.hidden_norm.weight"];
                draftBatchStorage->fusedContextReady = PrepareCudaDraftContext(draftBatchStorage->fused, device, fc, norm);
            }
            FastllmCudaSetDevice(device);
        }
        if (draftBatchStorage->fused) {
            // Reserve the configured serving capacity on first use, including the
            // single-request bootstrap that can precede serving graph preparation.
            fusedBackbone = FastllmDraftFusedPrepare(draftBatchStorage->fused,
                CudaDraftBodyCapacity(contexts.size(), maxBatch));
        }
        if (!fusedBackbone && draftBatchStorage->fused) {
            // Existing graphs borrow this domain. Retire them before freeing
            // a partially grown workspace and selecting the original path.
            run([&](int rank) { ForceDeviceSync(); });
            for (auto &entry : draftBatchWorkspaces) {
                entry->graphs[0].Clear();
                for (auto &local : entry->tpRanks) local->graphs[0].Clear();
            }
            FastllmDraftFusedDestroy(draftBatchStorage->fused);
            draftBatchStorage->fused = nullptr;
            draftBatchStorage->fusedContextReady = false;
            draftBatchStorage->fusedHeadReady = false;
            draftBatchStorage->fusedHeadUnavailable = true;
            draftBatchStorage->fusedContexts.clear();
            draftBatchStorage->fusedUnavailable = true;
            FastllmCudaSetDevice(device);
        }
    }
#endif
    auto body = [&](int rank, bool reduce = true) {
        const auto &selected = rankRequests[rank];
        if (selected.empty()) return;
        std::vector<DraftContext *> localContexts;
        for (int i : selected) localContexts.push_back(contexts[i]);
#ifndef USE_ROCM
        FastllmCudaLinearGraphScope linearScope(draftLinearGraphWorkspaces.at(devices[rank]));
#endif
        auto w = [&](const std::string &name) -> Data & { return weightAt(name, rank); };
        auto linear = [&](Data &input, Data &weight, Data &output) {
            // TP uses the existing cached Lt/GEMV dispatch. The strided-GEMM
            // API can lazily change CUDA kernel attributes between collectives.
            if (draftTP) Linear(input, weight, Data(), output);
            else DraftLinear(input, weight, output);
        };
        auto allReduce = [&](Data &value, Data &reduced) {
            if (!draftTP || dataParallel) return;
            // Keep both typed allocations stable across graph variants.
            // In-place conversion replaces the shared BF16 pointer during
            // capture/replay transitions and defeats workspace reuse.
            ToDataType(value, reduced, FLOAT32);
            if (reduce) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
                if (fusedBackbone && !CudaDraftUseBody(contexts.size()) &&
                    FastllmDraftFusedReduceSupported(draftBatchStorage->fused,contexts.size())) {
                    AssertInFastLLM(FastllmDraftFusedReduce(draftBatchStorage->fused,rank,contexts.size(),
                        reduced.cudaData,reduced.Count(0),nullptr),"Batched draft reduction failed.");
                } else
#endif
                    FastllmCudaNaiveDraftTPReduce(draftTP->group, rank, reduced);
            }
            ToDataType(reduced, value, BFLOAT16);
        };
        auto &r = scratch(rank);
        if (r.layers.empty()) r.layers.resize(draftLayers);
        Data &ids = r.id, &live = r.live, &result = r.normalized;
        auto addNorm = [&](Data &hidden, Data &branch, Data &gamma, Data &output) {
            gamma.ToDevice(DataDevice::CUDA, std::vector<int>{devices[rank]});
            if (hidden.dataType == BFLOAT16 && branch.dataType == BFLOAT16 &&
                    gamma.dataType == FLOAT32 && gamma.Count(0) == hidden.dims.back()) {
                FastllmCudaNaiveAddDecodeRMSNorm(hidden, branch, gamma, draftEps, output);
            } else {
                AddTo(hidden, branch);
                KimiK3RMSNorm(hidden, gamma, draftEps, output);
            }
        };
        Data &embedding = w("model.embed_tokens.weight"), &mask = w("dspark.mask_embedding");
        auto append = [](Data &batch, Data &part, bool first) {
            if (first) Copy(part, batch);
            else { Data joined; Cat(batch, part, 1, joined); Copy(joined, batch); }
        };
        Data &hidden = r.hidden, &positions = r.positions, &normed = r.combined;
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
        if (fusedBackbone && CudaDraftUseBody(contexts.size())) {
            // Configure/pack has already completed on every GPU. The legacy
            // no-collective warmup must not enter a fused peer wait.
            if (!reduce) return;
            RunPreparedCudaDraftBody(draftBatchStorage->fused, rank, devices[rank], localContexts.size(),
                draftBlock, ids, embedding, mask, live, r.cacheTable, w("dspark.norm.weight"), draftEps,
                hidden, positions, result);
            return;
        }
#endif
        struct Request { Data positions, live; };
        std::vector<Request> requests(localContexts.size());
        FastllmCudaNaiveDraftInput(ids, embedding, mask, live, draftBlock, hidden, positions);
        for (size_t row = 0; row < localContexts.size(); ++row) {
            requests[row].positions.Resize({1, draftBlock});
            requests[row].positions.FakeFrom(positions, row * draftBlock * sizeof(float));
            requests[row].live.Resize({1}); requests[row].live.FakeFrom(live, row * sizeof(int));
        }
        KimiK3RMSNorm(hidden, w("dspark.layers.0.input_layernorm.weight"), draftEps, normed);
        for (int layer = 0; layer < draftLayers; ++layer) {
            const std::string p = "dspark.layers." + std::to_string(layer) + ".";
            // Layers execute sequentially on this stream; reuse their matrix scratch.
            auto &l = r.layers.front();
            Data &qkv = l.qkv, &qs = l.q, &ks = l.k, &vs = l.v, &attention = l.attention;
            Data &output = l.output;
            const bool merged = weight.weight.count(p + "self_attn.mergeqkv.weight");
            std::vector<FastllmNaiveDraftRow> descriptors;
            for (size_t row = 0; row < localContexts.size(); ++row) {
                auto *context = localContexts[row];
                auto &cache = cacheAt(*context, rank, layer);
                descriptors.push_back({&cache.first, &cache.second, &requests[row].positions,
                    &requests[row].live, std::min(context->committed, draftWindow - 1) + draftBlock <= 256,
                    (const void *const *)r.cacheTable.cudaData + ((size_t)layer * localContexts.size() + row) * 2});
            }
            Data &packed = l.packed, &query = l.query, &scores = l.scores;
            Data bindings(INT32, {(int)localContexts.size(), 4});
            if (dynamicKV) bindings.FakeFrom(r.cacheTable, (size_t)layer * localContexts.size() * 2 * sizeof(uint64_t));
            const DraftAttentionWeights weights{merged ? &w(p + "self_attn.mergeqkv.weight") : nullptr,
                w(p + "self_attn.o_proj.weight"),
                w(p + "self_attn.q_norm.weight"), w(p + "self_attn.k_norm.weight"), w(p + "post_attention_layernorm.weight")};
            if (!TryCudaDraftAttention({devices, rank, divisor},
                    {heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta}, descriptors,
                    dynamicKV ? &bindings : nullptr, normed, weights, hidden, qkv, attention, output, r.layers.front().scores)) {
                if (merged) linear(normed, *weights.qkv, qkv);
                else {
                    linear(normed, w(p + "self_attn.q_proj.weight"), qs);
                    linear(normed, w(p + "self_attn.k_proj.weight"), ks);
                    linear(normed, w(p + "self_attn.v_proj.weight"), vs);
                    Data qk;
                    Cat(qs, ks, -1, qk); Cat(qk, vs, -1, packed);
                }
                const bool batchedAttention = FastllmCudaNaiveBatchDraftQKV(merged ? qkv : packed,
                        weights.qNorm, weights.kNorm,
                        descriptors, query, heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta,
                        &localState(rank).batchDescriptors[layer], dynamicKV ? &bindings : nullptr) &&
                    FastllmCudaNaiveBatchDraftAttention(query, descriptors, heads, kvHeads,
                        draftHeadDim, draftWindow, scores, attention, dynamicKV ? &bindings : nullptr);
                if (!batchedAttention) {
                    // This fallback embeds request KV addresses. It may execute
                    // eagerly, but must never enter a request-independent graph.
                    rebindable[rank] = 0;
                    for (size_t row = 0; row < localContexts.size(); ++row) {
                        auto &r = requests[row]; auto &cache = cacheAt(*localContexts[row], rank, layer);
                        Data raw, q, k, v, scores, part;
                        const int begin = row * draftBlock, end = begin + draftBlock;
                        if (merged) Split(qkv, 1, begin, end, raw);
                        if (!merged || !FastllmCudaNaiveDraftQKV(raw,
                                weights.qNorm, weights.kNorm,
                                r.positions, r.live, cache.first, cache.second, q,
                                heads, kvHeads, draftHeadDim, draftWindow, draftEps, draftTheta)) {
                            if (merged) {
                                const int qw = heads * draftHeadDim, kw = kvHeads * draftHeadDim;
                                Split(raw, -1, 0, qw, q); Split(raw, -1, qw, qw + kw, k);
                                Split(raw, -1, qw + kw, qw + 2 * kw, v);
                            } else {
                                Split(qs, 1, begin, end, q); Split(ks, 1, begin, end, k); Split(vs, 1, begin, end, v);
                            }
                            q.Reshape({1, draftBlock * heads, draftHeadDim});
                            k.Reshape({1, draftBlock * kvHeads, draftHeadDim});
                            KimiK3RMSNorm(q, weights.qNorm, draftEps, q);
                            KimiK3RMSNorm(k, weights.kNorm, draftEps, k);
                            q.Reshape({1, draftBlock, heads * draftHeadDim});
                            k.Reshape({1, draftBlock, kvHeads * draftHeadDim});
                            FastllmCudaNaiveRope(q, r.positions, heads, draftHeadDim, draftHeadDim, draftTheta);
                            FastllmCudaNaiveRope(k, r.positions, kvHeads, draftHeadDim, draftHeadDim, draftTheta);
                            FastllmCudaNaiveAppendVerifyCache(cache.first, cache.second, k, v, r.live, draftWindow);
                        }
                        const bool shortAttention = std::min(localContexts[row]->committed, draftWindow - 1) + draftBlock <= 256;
                        FastllmCudaNaiveDraftAttention(q, cache.first, cache.second, r.live,
                            heads, kvHeads, draftHeadDim, draftWindow, shortAttention, scores, part);
                        append(attention, part, row == 0);
                    }
                }
                linear(attention, weights.o, output);
                if (draftTP && draftTP->attentionDivisor > 1) allReduce(output, l.reduced);
                addNorm(hidden, output, weights.postNorm, normed);
            }
            Data &nextGamma = w(layer + 1 == draftLayers ? "dspark.norm.weight" :
                "dspark.layers." + std::to_string(layer + 1) + ".input_layernorm.weight");
            Data &nextInput = layer + 1 == draftLayers ? result : normed;
            auto finish = [&] {
                allReduce(l.output, l.reduced);
                addNorm(hidden, l.output, nextGamma, nextInput);
            };
            RunDenseDraftMlp({devices, rank, dataParallel ? 1 : ranks}, int(localContexts.size()),
                weight.weight.count(p + "mlp.gateup_proj.weight"), p, w, linear, finish,
                normed, hidden, nextGamma, draftEps, l, nextInput);
        }

    };
    for (int rank = 0; rank < ranks; ++rank) localState(rank).batchDescriptors.resize(draftLayers);
    std::vector<std::vector<void *>> before;
    for (int rank = 0; rank < ranks; ++rank) before.push_back(scratch(rank).Pointers());
    auto invalidateMoved = [&]() {
        bool changed = false;
        for (int rank = 0; rank < ranks; ++rank) changed = changed || before[rank] != scratch(rank).Pointers();
        if (!changed) return;
        for (auto &other : draftBatchWorkspaces) if (other != state) {
            other->graphs[0].Clear();
            for (auto &rank : other->tpRanks) rank->graphs[0].Clear();
        }
    };
    const bool uploaded = preparingGraphs || !state->warmed;
    if (uploaded) run(upload);
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (fusedBackbone) draftBatchStorage->fusedContexts.assign(contexts.begin(), contexts.end());
#endif
    if (draftTP && !state->warmed) {
        // Initialize every GEMM plan/kernel before any rank enters NCCL.
        // Only speculative scratch is written; committed KV is unchanged.
        // A CUDA lazy-load/attribute update while another rank is already
        // waiting in a collective can otherwise deadlock the driver.
        run([&](int rank) { body(rank, false); ForceDeviceSync(); });
        state->warmed = true;
    }
    bool useGraph = GetFastllmEnv().cudaGraph && !state->disabled;
    if (useGraph && !localState(0).graphs[0].exec && !draftCapturing) useGraph = false;
    if (useGraph && !localState(0).graphs[0].exec) {
        run([&](int rank) { body(rank); ForceDeviceSync(); });
        invalidateMoved();
        if (std::any_of(rebindable.begin(), rebindable.end(), [](int value) { return !value; })) {
            state->disabled = true; useGraph = false;
        } else if (!draftTP) useGraph = state->graphs[0].Capture([&] { body(0); }, state->disabled);
        else {
            std::vector<int> ready(ranks);
            auto allReady = [&] { return std::all_of(ready.begin(), ready.end(), [](int n) { return n != 0; }); };
            run([&](int rank) { ready[rank] = FastllmCudaGraphPrepareCaptureDevice(); });
            bool pool = allReady() && FastllmCudaGraphMemoryPoolBegin(), ok = pool;
            if (pool) {
                run([&](int rank) { FastllmCudaClearThreadError(); ready[rank] = FastllmCudaGraphBeginCapture(); });
                ok = allReady();
                run([&](int rank) {
                    if (!ready[rank]) return;
                    if (ok) body(rank);
                    ready[rank] = FastllmCudaGraphEndCapture(&localState(rank).graphs[0].graph) && !FastllmCudaGetThreadError();
                });
                ok = FastllmCudaGraphMemoryPoolEnd(state->graphs[0].reserved) && ok && allReady();
                if (ok) {
                    run([&](int rank) { auto &g = localState(rank).graphs[0]; ready[rank] = FastllmCudaGraphInstantiate(g.graph, &g.exec); });
                    ok = allReady();
                }
            }
            if (!ok) {
                run([&](int rank) { localState(rank).graphs[0].Clear(); FastllmCudaClearLastError(); FastllmCudaClearThreadError(); });
                state->graphs[0].Clear(); state->disabled = true; useGraph = false;
            }
        }
    }
    // Capture can also materialize operator-owned buffers after warmup.
    // Retire other variants before replay if any shared address moved.
    invalidateMoved();
    run([&](int rank) {
        if (!uploaded) upload(rank);
        auto &r = localState(rank);
        if (useGraph) AssertInFastLLM(FastllmCudaGraphLaunch(r.graphs[0].exec), "Naive batch draft graph launch failed.");
        else body(rank);
        if (draftTP) FastllmCudaEventRecordCurrentThread(r.done);
    });
    if (draftTP) for (int rank = 1; rank < ranks; ++rank)
        FastllmCudaCurrentThreadStreamWaitEvent(localState(rank).done);
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (draftTP) for (int rank=0; rank<ranks; ++rank) scratch(rank).backboneReady=localState(rank).done;
#endif
    if (!useGraph) invalidateMoved();
    if (dataParallel) {
        normalized.dataType = BFLOAT16; normalized.UpdateUnitSize();
        normalized.Resize({1, batch * draftBlock, embed_dim});
        normalized.ToDevice(DataDevice::CUDA, {device}, false); normalized.Allocate(false);
        std::vector<void *> destinations;
        std::vector<const void *> sources;
        std::vector<size_t> sizes;
        const size_t width = size_t(draftBlock) * embed_dim;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto &requests = rankRequests[rank];
            for (size_t row = 0; row < requests.size(); ++row) {
                destinations.push_back((uint16_t *)normalized.cudaData + size_t(requests[row]) * width);
                sources.push_back((const uint16_t *)scratch(rank).normalized.cudaData + row * width);
                sizes.push_back(width * sizeof(uint16_t));
            }
        }
        AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(destinations.data(),
            sources.data(), sizes.data(), sizes.size()), "Draft DP output gathering failed.");
        // Workers may reuse their scratch on the next round. Complete the
        // root-stream peer reads before returning ownership to the scheduler.
        FastllmCudaSyncCurrentThreadStream();
    } else {
        // Graph replay updates device values, not Data's host shape. Publish the
        // actual dense result on every rank before a sharded downstream consumer.
        const std::vector<int> resultDims{1, (int)contexts.size() * draftBlock, embed_dim};
        for (int rank = 0; rank < ranks; ++rank)
            if (scratch(rank).normalized.dims != resultDims) scratch(rank).normalized.Resize(resultDims);
        Copy(scratch(0).normalized, normalized);
    }
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (!preparingGraphs && useGraph && fusedBackbone) draftBatchStorage->nextGraph = state;
#endif
    return true;
#else
    return false;
#endif
}

bool NaiveN05FlashModel::PrepareFusedDraftProposal(
        const std::vector<DraftRound *> &rounds, const Data &hidden) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (attentionDP > 1) return false;
    const int count = rounds.size(), ranks = tpDevices.size();
    auto &head = weight["lm_head.weight"];
    if (!count || !ranks || !draftTP || draftTP->devices != tpDevices ||
        !draftBatchStorage || !draftBatchStorage->fused || draftBatchStorage->fusedHeadUnavailable ||
        draftBatchStorage->tpRanks.size() != tpDevices.size() || head.dims.empty() ||
        draftBatchStorage->fusedContexts.size() != rounds.size() ||
        !CudaDraftHeadSupportsShard(hidden, tpDevices.front(), ranks, count, draftBlock, embed_dim, head.dims[0]))
        return false;
    const int vocab = head.dims[0];
    for (int row = 0; row < count; ++row) {
        const auto &r = *rounds[row];
        if (draftBatchStorage->fusedContexts[row] != &r.context || r.limit < 1 || r.limit > draftBlock ||
            r.anchor < 0 || r.anchor >= vocab || r.config.IsSimpleGreedy() || r.config.output_token_least > 0 ||
            r.config.tool_call_grammar || r.config.tool_call_token_mask || !SelectLogits(r.config).cudaSampling ||
            !std::isfinite(r.config.temperature) || r.config.temperature <= 0) return false;
    }
    for (int rank = 0; rank < ranks; ++rank) {
        const auto &x = draftBatchStorage->tpRanks[rank]->normalized;
        if (!CudaDraftHeadSupportsShard(x, tpDevices[rank], ranks, count, draftBlock, embed_dim, vocab)) return false;
    }
    ApplyDraftDevice();
    const int owner = tpDevices[0];
    if (!draftBatchStorage->fusedHeadReady) {
        // Packing and the immutable bias table are startup work. Requests only
        // reuse this domain; unsupported geometry or memory keeps the old path.
        if (!preparingGraphs) return false;
        // Give the configured KV capacity first claim on device memory. The
        // early workspace warmup will retry after the physical pool exists.
        if (!GetKVCacheInCPU() && tpKVPool.empty() && !sparseKv) return false;
        auto &w1 = weight["dspark.markov_head.markov_w1.weight"], &w2 = weight["dspark.markov_head.markov_w2.weight"];
        auto &cw = weight["dspark.confidence_head.proj.weight"], &cb = weight["dspark.confidence_head.proj.bias"];
        const bool supported = PrepareCudaDraftShardedHead(draftBatchStorage->fused, tpDevices, tpVocabRanges,
            head, w1, w2, cw, cb, GetGpuMemRatio());
        draftBatchStorage->fusedHeadReady = supported;
        draftBatchStorage->fusedHeadUnavailable = !supported;
        if (!supported) { FastllmCudaSetDevice(owner); return false; }
        const int capacity = CudaDraftBodyCapacity(count, maxBatch > 0 ? maxBatch : 64);
        draftBatchStorage->pinnedHeadOutput = FastllmCudaHostMalloc(size_t(capacity) * draftBlock * (sizeof(int64_t) + sizeof(float)));
        draftBatchStorage->pinnedHeadCapacity = capacity;
        for (int rank = 0; rank < ranks; ++rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            auto &local = *draftBatchStorage->tpRanks[rank];
            if (!local.done) local.done = FastllmCudaEventCreate();
        }
        FastllmCudaSetDevice(owner);
    }
    if (!draftBatchStorage->pinnedHeadOutput || count > draftBatchStorage->pinnedHeadCapacity) return false;
    PrepareDraftSamplingMemory(count, draftBlock, vocab, weight["dspark.markov_head.markov_w1.weight"].dims.back());
    auto &probabilities = draftProposalStorage->sampling.probabilities;
    std::vector<uint64_t> seeds;
    for (auto *r : rounds) seeds.push_back(r->context.random());
    auto &draftStorage=*draftBatchStorage;
    const bool hasProposal=count==1 && rounds.front()->limit==draftBlock && draftStorage.nextInFlight &&
        draftStorage.nextConsumed && draftStorage.nextOwners.size()==1 &&
        draftStorage.nextOwners.front().lock().get()==&rounds.front()->context &&
        draftStorage.nextLengths.front()==rounds.front()->oldLength+1 &&
        draftStorage.nextAnchors.front()==rounds.front()->anchor &&
        draftStorage.predictedSeed==seeds.front() && draftStorage.predictedTemperature==rounds.front()->config.temperature &&
        draftStorage.nextProposed;
    if (count==1) draftStorage.lastHeadTemperature=rounds.front()->config.temperature;
    auto launchHead = [&]() { draftTP->Run([&](int rank) {
        auto &local = *draftBatchStorage->tpRanks[rank];
        if (local.backboneReady) FastllmCudaCurrentThreadStreamWaitEvent(local.backboneReady);
        if (!hasProposal) for (int row = 0; row < count; ++row)
            AssertInFastLLM(TryCudaDraftHead(DraftShardedHead{draftBatchStorage->fused, rank, row, rounds[row]->anchor,
                (const uint16_t*)local.normalized.cudaData + size_t(row) * draftBlock * embed_dim,
                seeds[row], rounds[row]->config.temperature}, rounds[row]->limit),
                "Fused draft proposal launch failed.");
        FastllmCudaEventRecordCurrentThread(local.done);
    }); };
    for (int row = 0; row < count; ++row) {
        auto &r = *rounds[row];
        r.vocab = vocab; r.greedy = false;
        r.selection = SelectLogits(r.config,true); r.selection.count = 0; r.selection.cudaLogits = true;
        r.proposalOwner = draftProposalStorage;
        r.proposalOffset = size_t(row) * draftBlock * vocab;
    }
    try {
    bool submitted=false;
    if (rounds.front()->enqueueVerification && HasVerificationGraph(count,draftTokens+1) &&
        std::all_of(rounds.begin(),rounds.end(),[&](const auto *r) { return r->limit == draftTokens; })) {
        std::vector<TargetCapture::DraftInput> inputs;
        bool supported = true;
        for (int rank = 0; rank < ranks; ++rank) for (int row = 0; row < count; ++row) {
            const auto *ids = FastllmDraftFusedHeadTokens(draftBatchStorage->fused,rank,row);
            supported = supported && ids;
            inputs.push_back({ids,draftBatchStorage->tpRanks[rank]->done,rounds[row]->oldLength,
                rounds[row]->anchor,seeds[row],rounds[row]->config.temperature,
                draftBatchStorage->tpRanks[rank]->normalized.cudaData,
                draftBatchStorage->tpRanks[rank]->backboneReady,draftBatchStorage->fused,rounds[row]->limit+1,
                hasProposal});
        }
        if (supported) {
            rounds.front()->enqueueVerification(inputs,launchHead); submitted=true;
        }
        ApplyDraftDevice();
    }
    if (!submitted) launchHead();
    // Composite graphs publish this event after their head/input prefix. It
    // covers rank zero too: its producer is now the target worker's stream.
    for (int rank = 0; rank < ranks; ++rank)
        FastllmCudaCurrentThreadStreamWaitEvent(draftBatchStorage->tpRanks[rank]->done);
    auto *allTokens = static_cast<int64_t *>(draftBatchStorage->pinnedHeadOutput);
    auto *allConfidence = reinterpret_cast<float *>(allTokens + draftBatchStorage->pinnedHeadCapacity * draftBlock);
    std::vector<float> temperatures;
    std::vector<int> limits;
    for (const auto *round : rounds) {
        temperatures.push_back(round->config.temperature);
        limits.push_back(round->limit);
    }
    AssertInFastLLM(ExportCudaDraftShardedHead(draftBatchStorage->fused, hidden, draftBlock, vocab,
        temperatures, limits, probabilities, allTokens, draftConfidenceThreshold > 0 ? allConfidence : nullptr),
        "Fused draft probability export failed.");
    // One host completion boundary per batch; each request retains its own
    // probabilities, confidence, seed and accepted prefix.
    FastllmCudaSyncCurrentThreadStream();
    for (int row = 0; row < count; ++row) {
        auto &r = *rounds[row];
        const int64_t *tokens = allTokens + row * draftBlock;
        const float *confidence = allConfidence + row * draftBlock;
        for (int step = 0; step < r.limit; ++step) {
            if (step && draftConfidenceThreshold > 0 &&
                1.f/(1.f+std::exp(-confidence[step])) < draftConfidenceThreshold) break;
            AssertInFastLLM(tokens[step] >= 0 && tokens[step] < vocab,"Invalid fused draft token.");
            r.proposed.push_back(tokens[step]);
        }
    }
    return true;
    } catch (...) {
        // A submitted target borrows request caches and graph outputs. Drain
        // both producers before any caller can retire them on an error path.
        if (rounds.front()->earlyCapture) {
            try {
                std::vector<std::exception_ptr> errors(tpDevices.size());
                tpWorkers.Run(tpDevices,[&](int rank) {
                    FastllmCudaSetDevice(tpDevices[rank]); FastllmCudaSyncCurrentThreadStream();
                },errors);
                ApplyDraftDevice(); FastllmCudaSyncCurrentThreadStream();
            } catch (...) {}
        }
        throw;
    }
#else
    return false;
#endif
}

bool NaiveN05FlashModel::TryDraftHeadProposal(DraftRound &round) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!draftTP || draftTP->dataParallel || draftTP->devices != tpDevices ||
        draftExperts || draftConfidenceThreshold != 0 || !GetCudaEmbedding() || !GetFastllmEnv().cudaGraph ||
        GetLowMemMode() || round.config.output_token_least > 0 || round.config.tool_call_grammar ||
        round.config.tool_call_token_mask || !SupportsCudaRejectionSampling(round.config) || round.config.IsSimpleGreedy())
        return false;
    ApplyDraftDevice();
    if (!draftProposalStorage) {
        if (!preparingGraphs) return false;
        draftProposalStorage = std::make_shared<DraftWorkspace>();
        draftProposalStorage->device = FastllmCudaGetDevice();
    }
    if (!FastllmCudaProposeDraft(tpDevices, tpVocabRanges, weight, draftProposalStorage->proposalHead,
            embed_dim, draftBlock, round.limit, round.anchor, round.config.temperature, preparingGraphs,
            round.context.continuationSerial, round.context.committed, round.vocab, round.proposed,
            [&](int steps, int vocab, int latent) {
                PrepareDraftSamplingMemory(1, steps, vocab, latent);
                return static_cast<float *>(draftProposalStorage->sampling.probabilities.cudaData);
            }, [&] { return draftBatchStorage && maxBatch == 1 ? &draftBatchStorage->replay : nullptr; },
            [&](const FastllmDraftHeadCall &call) {
                Data unused;
                return RunDraftBatch({round.anchor}, {&round.context}, unused, 0, nullptr, &call);
            })) return false;
    round.greedy = false;
    round.selection = SelectLogits(round.config, true);
    round.selection.count = 0;
    round.selection.cudaLogits = true;
    round.proposalOwner = draftProposalStorage;
    round.proposalOffset = 0;
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::PrepareDraftServingMemory(bool history) {
#ifdef USE_CUDA
    if (!draftEnabled || !PrepareDraftTP()) return;
    if (adaptiveDraft && !pdPrefillOnly) {
        // Grow shared arenas before capturing either sampler. The backbone block
        // is identical at both widths, while the sampler graph key includes steps.
        const auto tiers = NaiveDraftWidth::Tiers(1);
        for (int k : tiers) {
            draftTokens = k;
            (this->*DraftOps().warm)(history);
            if (k != tiers.Min()) SetIdleDraftContexts({});
        }
        return;
    }
    (this->*DraftOps().warm)(history);
#endif
}

void NaiveN05FlashModel::PrepareLayerDraftServingMemory(bool history) {
#ifdef USE_CUDA
    const int batch = tpDevices.size() == 1 ? 1 : (maxBatch > 0 ? maxBatch : 512);
    const int steps = std::max(1, std::min(draftTokens, draftBlock)), verifyRows = steps + 1;
    ApplyDraftDevice();
    Data hidden(BFLOAT16, {1, draftWindow - 1, embed_dim});
    hidden.ToDevice(DataDevice::CUDA, {draftTP->devices.front()}, false); hidden.Allocate(true);
    std::vector<std::shared_ptr<DraftContext>> owners;
    std::vector<DraftContext *> contexts;
    for (int i = 0; i < batch; ++i) {
        auto context = CreateDraftContext();
        AppendDraftContext(hidden, 0, *context);
        if (history) PrepareDraftPrefixStorage(*context, draftWindow + GetPageLen() - 1);
        contexts.push_back(context.get()); owners.push_back(std::move(context));
    }
    auto warmPrefillCommit = [&]() {
        TargetCapture capture;
        for (int layer : draftTargetLayers) {
            Data &feature = capture.hidden[layer];
            feature.dataType = BFLOAT16; feature.Resize({1, draftWindow + GetPageLen() - 1, embed_dim});
            feature.ToDevice(DataDevice::CUDA, {draftTP->devices.front()}, false); feature.Allocate(true);
        }
        std::vector<std::pair<Data, Data>> unused;
        CommitDraftContext(capture, draftWindow + GetPageLen() - 1, *contexts.front(), unused);
    };
    if (pdPrefillOnly) {
        warmPrefillCommit();
        if (history && draftTP->dataParallel && draftContextStorage && !GetLowMemMode() &&
            FastllmCudaPeerAccessInit(draftTP->devices) && weight["dspark.fc.weight"].dataType == BFLOAT16 &&
            weight["dspark.fc.weight"].IsTensorParallelReplicated() &&
            weight["dspark.hidden_norm.weight"].IsTensorParallelReplicated()) {
            const int keep = draftWindow + GetPageLen() - 1;
            draftTP->Run([&](int rank) {
                auto &r = *draftContextStorage->tpRanks[rank];
                r.combined.dataType = BFLOAT16; r.combined.UpdateUnitSize();
                r.combined.Resize({1, keep, int(draftTargetLayers.size()) * embed_dim});
                r.combined.ToDevice(CUDA, {r.device}, false); r.combined.Allocate(true);
                DraftLinear(r.combined, *weight["dspark.fc.weight"].multiDeviceDatas.at(r.device), r.projected);
                KimiK3RMSNorm(r.projected, *weight["dspark.hidden_norm.weight"].multiDeviceDatas.at(r.device),
                              draftEps, r.committedHidden);
                FastllmCudaSyncCurrentThreadStream();
            });
        }
        SetIdleDraftContexts(std::move(owners));
        return;
    }
    const int ranks = draftTP->devices.size();
    const int localLimit = draftTP->dataParallel ? WindowRequestsPerGroup(batch, ranks) : 0;
    const auto buckets = localLimit && GetFastllmEnv().cudaGraph ? SpeculativeGraphBuckets(localLimit) : std::vector<int>{};
    if (!buckets.empty() && NaiveAllSpeculativeGraphBatches() && DeviceContinuationEnabled() &&
        draftContextStorage && weight["dspark.fc.weight"].dataType == BFLOAT16 &&
        weight["dspark.fc.weight"].IsTensorParallelReplicated() &&
        weight["dspark.hidden_norm.weight"].IsTensorParallelReplicated()) {
        // Rejection can commit any number of feature rows on an owner,
        // independently of the captured target batch. cuBLAS initializes some
        // GEMMs on their first use on that device. Run the actual projections
        // on their serving streams before accepting requests.
        const int featureWidth = embed_dim * draftTargetLayers.size();
        const int maxRows = localLimit * verifyRows;
        draftTP->Run([&](int rank) {
            auto &ws = *draftContextStorage->tpRanks[rank];
            Data &features = ws.combined;
            features.dataType = BFLOAT16;
            features.UpdateUnitSize();
            features.Resize({1, maxRows, featureWidth});
            features.ToDevice(CUDA, {ws.device}, false);
            features.Allocate(false);
            FastllmCudaMemset0(features.cudaData, features.GetBytes());
            for (int n = maxRows; n > 0; --n) {
                features.Resize({1, n, featureWidth});
                DraftLinear(features, *weight["dspark.fc.weight"].multiDeviceDatas.at(ws.device), ws.projected);
                KimiK3RMSNorm(ws.projected, *weight["dspark.hidden_norm.weight"].multiDeviceDatas.at(ws.device),
                              draftEps, ws.committedHidden);
                if (!ProjectDraftKVWeights(ws.committedHidden, ws.device, draftHeads,
                        draftKvHeads * draftHeadDim, ws.contextRaw, ws.contextPointers)) break;
            }
            FastllmCudaSyncCurrentThreadStream();
        });
        ApplyDraftDevice();
    }
    bool backboneReady = false;
    const int vocab = weight["lm_head.weight"].dims[0];
    Data head;
    std::vector<GenerationConfig> configs(batch);
    std::vector<std::unique_ptr<DraftRound>> rounds;
    for (int i = 0; i < batch; ++i) {
        configs[i].temperature = 1.0f; configs[i].top_p = 0.95f;
        configs[i].top_k = vocab;
        rounds.emplace_back(new DraftRound(*this, *contexts[i], configs[i], 1, steps));
    }
    if (PrepareDraftBatch(rounds, head, localLimit, &backboneReady)) {
        tpSamplingLogits.Resize({batch * verifyRows, vocab});
        tpSamplingLogits.ToDevice(DataDevice::CUDA, {draftTP->devices.front()}, false);
        tpSamplingLogits.Allocate(false);
        FastllmCudaMemset0(tpSamplingLogits.cudaData, tpSamplingLogits.GetBytes());
        PrepareDraftAcceptance(rounds, tpSamplingLogits);
    }
    if (backboneReady && (!draftTP->dataParallel || ranks == 1) && GetFastllmEnv().cudaGraph &&
        head.dims == std::vector<int>{1, batch * steps, vocab} && !draftConfidenceThreshold) {
        // The standalone path stages its logits into this graph's stable buffer.
        Data first;
        first.FakeFrom(head, 0); first.Resize({1, steps, vocab});
        DraftRound single(*this, *contexts.front(), configs.front(), 1, steps);
        PrepareLowLatencyProposalGraph({&single}, first, nullptr);
    }
    if (backboneReady) {
        if (!buckets.empty() && DeviceContinuationEnabled() && draftBatchStorage &&
            draftBatchStorage->tpRanks.size() == draftTP->devices.size()) {
            draftTP->Run([&](int rank) {
                draftBatchStorage->tpRanks.at(rank)->retirementEvents.Reserve(localLimit);
                const size_t descriptorBytes = sizeof(FastllmNaiveDraftKVSlot) * draftLayers;
                const size_t bindingBytes = sizeof(uint64_t) * (2 * size_t(draftLayers) + 1);
                AssertInFastLLM(FastllmCudaMtpReserveHostSnapshots(
                    size_t(localLimit) * std::max(descriptorBytes, bindingBytes)),
                    "Cannot reserve pinned draft metadata.");
                if (FastllmMtpUsesSmallRejection(1, steps, vocab))
                    AssertInFastLLM(FastllmCudaMtpReserveSmallRejection(vocab), "Cannot reserve small rejection readback.");
            });
        }
        if (!buckets.empty() && !draftConfidenceThreshold && !draftSamplingRanks.empty()) {
            // Materialize each owner's stable proposal graphs while the weights
            // and pools are warm. Subsequent admission only uploads live inputs.
            std::vector<std::vector<DraftRound *>> groups(ranks);
            for (auto &round : rounds) groups.at(round->context.deviceRank).push_back(round.get());
            draftTP->Run([&](int rank) {
                auto &rows = groups[rank];
                // A later request can land on any owner even with max_batch=1.
                // Proposal capture only needs a sampler config and a dummy anchor.
                DraftRound warm(*this, *contexts.front(), configs.front(), 1, steps);
                if (rows.empty()) rows.push_back(&warm);
                auto &storage = *draftSamplingRanks[rank];
                for (int bucket : buckets) {
                    const int n = std::min<int>(rows.size(), bucket);
                    std::vector<DraftRound *> selected(rows.begin(), rows.begin() + n);
                    Data staged;
                    staged.FakeFrom(storage.samplingInput, 0); staged.Resize({1, n * steps, vocab});
                    FastllmCudaMemset0(staged.cudaData, staged.GetBytes());
                    PrepareDraftBatchGraph(selected, staged, rank, bucket);
                    PrepareDraftBatchGraph(selected, staged, rank, bucket, true);
                }
            });
            ApplyDraftDevice();
        }
        TargetCapture capture;
        capture.verifying = true;
        for (int layer : draftTargetLayers) {
            Data &feature = capture.hidden[layer];
            feature.dataType = BFLOAT16; feature.Resize({1, batch * verifyRows, embed_dim});
            feature.ToDevice(DataDevice::CUDA, {draftTP->devices.front()}, false); feature.Allocate(true);
        }
        CommitDraftContexts(capture, std::vector<int>(batch, verifyRows), std::vector<int>(batch, verifyRows), contexts);
        capture.hidden.clear();
        warmPrefillCommit();
    }
    if (!buckets.empty()) {
        std::vector<std::vector<DraftContext *>> groups(ranks);
        for (auto *context : contexts) groups.at(context->deviceRank).push_back(context);
        // A single live request can move to any attention owner. Capture the
        // missing owner buckets at startup using transient KV. Replays bind
        // their own request pointers through the existing device table.
        if (!draftExperts && backboneReady && draftBatchStorage &&
            std::any_of(draftBatchStorage->tpRanks.begin(), draftBatchStorage->tpRanks.end(),
                [](const auto &rank) { return !rank->batchGraphs.empty(); })) {
            for (int rank = 0; rank < ranks; ++rank) {
                if (!groups[rank].empty()) continue;
                DraftContext warm;
                warm.deviceRank = rank;
                Data token;
                token.FakeFrom(hidden, 0); token.Resize({1, 1, embed_dim});
                AppendDraftContext(token, 0, warm);
                Data result;
                for (auto it = buckets.rbegin(); it != buckets.rend(); ++it)
                    RunDraftBatch({1}, {&warm}, result, *it);
            }
        }
        auto warmBucket = [&](int bound) {
            const bool alreadyCaptured = backboneReady && draftBatchStorage &&
                std::all_of(draftBatchStorage->tpRanks.begin(), draftBatchStorage->tpRanks.end(), [&](const auto &r) {
                    auto it = r->batchGraphs.find(bound);
                    return it != r->batchGraphs.end() && it->second->graphs[0].exec != nullptr;
                });
            if (alreadyCaptured) return;
            std::vector<DraftContext *> sample;
            for (const auto &group : groups)
                sample.insert(sample.end(), group.begin(), group.begin() + std::min<size_t>(bound, group.size()));
            if (!sample.empty()) {
                Data result;
                RunDraftBatch(std::vector<int>(sample.size(), 1), sample, result,
                              NaiveAllSpeculativeGraphBatches() ? bound : 0);
            }
        };
        // Pre-size ReplicaAttentionBatch scratch (peak at bound<=3) before capturing
        // descending buckets so subsequent scratch growth cannot invalidate smaller buckets.
        const int replicaPeak = std::min(3, localLimit);
        if (std::find(buckets.begin(), buckets.end(), replicaPeak) != buckets.end())
            warmBucket(replicaPeak);
        for (int pass = 0; pass < 2; ++pass) {
            for (auto it = buckets.rbegin(); it != buckets.rend(); ++it)
                warmBucket(*it);
        }
    }
    SetIdleDraftContexts(std::move(owners));
#endif
}

void NaiveN05FlashModel::PrepareLowLatencyDraftServingMemory(bool history) {
#ifdef USE_CUDA
    const int batch = maxBatch > 0 ? maxBatch : 512;
    if (!GetCudaEmbedding() || GetLowMemMode() ||
        draftBlock < 2 || draftBlock >= 32 || draftHeadDim % 4 || draftHeadDim > 256) return;
    const int owner = draftTP->devices.front();
    const int steps = std::max(1, std::min(draftTokens, draftBlock)), verifyRows = steps + 1;
    ApplyDraftDevice();
    Data hidden(BFLOAT16, {1, draftWindow - 1, embed_dim});
    hidden.ToDevice(DataDevice::CUDA, {owner}, false); hidden.Allocate(true);
    std::vector<std::shared_ptr<DraftContext>> owners;
    std::vector<DraftContext *> contexts;
    std::vector<int> anchors(batch, 1);
    for (int i = 0; i < batch; ++i) {
        auto context = CreateDraftContext();
        AppendDraftContext(hidden, 0, *context);
        contexts.push_back(context.get()); owners.push_back(std::move(context));
    }
    Data normalized;
    if (RunDraftBatch(anchors, contexts, normalized)) {
        // The backbone always keeps its trained block. Only the proposed
        // prefix and its verification distributions need vocabulary buffers.
        Data headInput;
        GatherDraftHeadInput(normalized, std::vector<int>(batch, steps), draftBlock, headInput);
        Data head = RunDraftHead(headInput);
        std::vector<GenerationConfig> configs(batch);
        std::vector<std::unique_ptr<DraftRound>> rounds;
        for (int i = 0; i < batch; ++i) {
            configs[i].temperature = 1.0f; configs[i].top_p = 0.95f;
            configs[i].top_k = head.dims.back();
            rounds.emplace_back(new DraftRound(*this, *contexts[i], configs[i], 1, steps));
        }
        std::vector<DraftRound *> fusedRounds;
        for (auto &round : rounds) fusedRounds.push_back(round.get());
        TryDraftProposal(fusedRounds, normalized);
        for (auto &round : rounds) round->proposed.clear();
        if (PrepareLowLatencyProposalGraph(fusedRounds, head, &normalized)) {
            tpSamplingLogits.Resize({batch * verifyRows, head.dims.back()});
            tpSamplingLogits.ToDevice(DataDevice::CUDA, {owner}, false);
            tpSamplingLogits.Allocate(false);
            FastllmCudaMemset0(tpSamplingLogits.cudaData, tpSamplingLogits.GetBytes());
            PrepareDraftAcceptance(rounds, tpSamplingLogits);
        }
        TargetCapture capture;
        capture.verifying = true;
        for (int layer : draftTargetLayers) {
            Data &feature = capture.hidden[layer];
            feature.dataType = BFLOAT16; feature.Resize({1, batch * verifyRows, embed_dim});
            feature.ToDevice(DataDevice::CUDA, {owner}, false); feature.Allocate(true);
        }
        CommitDraftContexts(capture, std::vector<int>(batch, verifyRows), std::vector<int>(batch, verifyRows), contexts);
        capture.hidden.clear(); capture.verifying = false;
        for (int layer : draftTargetLayers) {
            Data &feature = capture.hidden[layer];
            feature.dataType = BFLOAT16; feature.Resize({1, draftWindow + GetPageLen() - 1, embed_dim});
            feature.ToDevice(DataDevice::CUDA, {owner}, false); feature.Allocate(true);
        }
        std::vector<std::pair<Data, Data>> unused;
        CommitDraftContext(capture, draftWindow + GetPageLen() - 1, *contexts.front(), unused);
    }
    if (GetFastllmEnv().cudaGraph && preparingGraphs) {
        // Warm the largest activation shapes before capturing any variant.
        // Exercise both eager attention paths; one captured shape reads all lengths.
        auto buckets = DecodeGraphBatchBuckets(batch, 8, 8);
        buckets.back() = batch;
        const bool finalCapture = draftCapturing;
        for (int pass = 0; pass < (finalCapture ? 2 : 1); ++pass) {
            draftCapturing = finalCapture && pass == 1;
            for (auto it = buckets.rbegin(); it != buckets.rend(); ++it) {
                const int count = *it;
                std::vector<DraftContext *> selected(contexts.begin(), contexts.begin() + count);
                std::vector<int> ids(count, 1);
                for (bool shortAttention : {false, true}) {
                    if (shortAttention && draftCapturing) break;
                    for (auto *ctx : selected) ctx->committed = shortAttention ? 2 : draftWindow - 1;
                    Data features;
                    if (!RunDraftBatch(ids, selected, features)) continue;
                    // Full blocks serve ordinary rounds; single-request tails
                    // prepare every legal output/context-limit length as well.
                    for (int limit = steps; limit >= (count == 1 ? 1 : steps); --limit) {
                        Data input; GatherDraftHeadInput(features, std::vector<int>(count, limit), draftBlock, input);
                        Data logits = RunDraftHead(input);
                        std::vector<GenerationConfig> configs(count);
                        std::vector<std::unique_ptr<DraftRound>> rounds;
                        std::vector<DraftRound *> views;
                        for (int row = 0; row < count; ++row) {
                            configs[row].temperature = 1.f; configs[row].top_p = .95f;
                            configs[row].top_k = logits.dims.back();
                            rounds.emplace_back(new DraftRound(*this, *selected[row], configs[row], 1, limit));
                            views.push_back(rounds.back().get());
                        }
                        PrepareLowLatencyProposalGraph(views, logits, &features);
                    }
                }
            }
        }
        draftCapturing = finalCapture;
    }
    if (history) for (auto *context : contexts)
        if (context->workspace) PrepareDraftPrefixStorage(*context, draftWindow + GetPageLen() - 1);
    SetIdleDraftContexts(std::move(owners));
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (draftBatchStorage && draftBatchStorage->fusedHeadReady) {
        std::vector<const void *> hidden; std::vector<void *> ready;
        for (const auto &rank : draftBatchStorage->tpRanks) {
            FastllmCudaSetDevice(rank->device);
            if (!rank->prefetchStream) rank->prefetchStream = FastllmCudaStreamCreate();
            if (!rank->prefetchReady) rank->prefetchReady = FastllmCudaEventCreate();
            hidden.push_back(rank->normalized.cudaData); ready.push_back(rank->done);
        }
        ApplyDraftDevice();
        if (draftContextStorage && draftContextStorage->tpRanks.size() == 8) {
            for (auto &state : draftBatchWorkspaces) {
                if (!state->lowLatencyBody || state->rankRows != std::vector<int>(8,1) ||
                    state->tpRanks.size() != 8) continue;
                for (int rank=0; rank<8; ++rank) {
                    auto &local = *state->tpRanks[rank];
                    auto &body = local.graphs[0];
                    if (!body.exec || body.acceptedExec) continue;
                    FastllmCudaSetDevice(local.device);
                    body.acceptedExec = FastllmDraftFusedAcceptedBodyCreate(draftBatchStorage->fused,rank,
                        body.graph,draftContextStorage->tpRanks[rank]->done);
                }
            }
            ApplyDraftDevice();
        }
        PrepareDraftVerificationGraphs(draftBatchStorage->fused,hidden,ready);
    }
#endif
#endif
}

bool NaiveN05FlashModel::TryDraftProposal(DraftRound &round) {
    auto propose = DraftOps().beforeBody;
    return propose && (this->*propose)(round);
}

bool NaiveN05FlashModel::TryDraftProposal(const std::vector<DraftRound *> &rounds, const Data &normalized) {
    auto propose = DraftOps().afterBody;
    return propose && (this->*propose)(rounds, normalized);
}

bool NaiveN05FlashModel::TryDraftProposal(const std::vector<std::unique_ptr<DraftRound>> &rounds,
        const Data &normalized) {
    auto propose = DraftOps().afterBody;
    if (!propose) return false;
    std::vector<DraftRound *> views;
    views.reserve(rounds.size());
    for (const auto &round : rounds) views.push_back(round.get());
    return (this->*propose)(views, normalized);
}

bool NaiveN05FlashModel::DraftDeviceVerification() const {
    return DraftOps().deviceVerification;
}
void NaiveN05FlashModel::UploadDraftVerifyInputs(const TargetCapture &capture, void *graph, Data &storage,
        int stride, int rows) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (capture.compositeDraft) {
        std::vector<FastllmDraftHeadRequest> requests;
        for (const auto &input : capture.draftInputs)
            requests.push_back({input.anchor, input.position, input.seed, input.temperature});
        AssertInFastLLM(!requests.empty() && FastllmDraftFusedVerificationUpload(graph, requests.data(),
            requests.size(), nullptr), "Cannot upload composite draft verification inputs.");
        FastllmCudaCurrentThreadStreamWaitEvent(capture.draftInputs.front().inputReady);
        return;
    }
    int total = 0;
    for (const auto &input : capture.draftInputs) {
        AssertInFastLLM(input.rows >= 2 && input.rows <= 8, "Invalid draft verification prefix.");
        total += input.rows;
    }
    AssertInFastLLM(total == rows && !storage.dims.empty(), "Invalid device draft verification inputs.");
    int offset = 0;
    for (size_t row = 0; row < capture.draftInputs.size(); ++row) {
        const auto &input = capture.draftInputs[row];
        if (!row || input.ready != capture.draftInputs[row - 1].ready)
            FastllmCudaCurrentThreadStreamWaitEvent(input.ready);
        AssertInFastLLM(FastllmDraftFusedVerificationInput(input.tokens, storage.cudaData, stride, offset,
                        input.position, input.rows, nullptr), "Cannot prepare device verification inputs.");
        offset += input.rows;
    }
#else
    AssertInFastLLM(false, "Device verification input requires a prepared draft backend.");
#endif
}
void *NaiveN05FlashModel::DraftVerificationExec(void *graph, const TargetCapture *capture) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    return FastllmDraftFusedVerificationExecReady(graph, capture && capture->compositeDraft,
        capture && !capture->draftInputs.empty() && capture->draftInputs.front().proposed);
#else
    return nullptr;
#endif
}

void NaiveN05FlashModel::PrepareDraftVerificationGraphs(void *fused,
        const std::vector<const void *> &hidden,const std::vector<void *> &ready) {
#ifdef FASTLLM_ENABLE_DRAFT_FUSED
    if (!preparingGraphs || !draftCapturing || !fused || hidden.size()!=tpDevices.size() || ready.size()!=tpDevices.size()) return;
    const int verifyRows = draftTokens+1;
    if (verifyRows < 2 || verifyRows > draftBlock+1 || verifyRows > 8) return;
    for (auto &state : tpBatchVerifyGraphs) {
        const int count=state->sequenceRows.size();
        if (!state->captured || state->disabled || count<1 || count>64 || state->rows!=count*verifyRows ||
            !std::all_of(state->sequenceRows.begin(),state->sequenceRows.end(),[&](int rows) { return rows==verifyRows; })) continue;
        bool complete=true;
        std::vector<std::shared_ptr<void>> plans(tpDevices.size());
        for (size_t rank=0; rank<tpDevices.size(); ++rank) {
            auto &r=*state->ranks[rank]; auto &storage=*r.storage;
            FastllmCudaSetDevice(tpDevices[rank]);
            const int stride=storage.maxRows?storage.maxRows:state->rows;
            void *plan=FastllmDraftFusedVerificationCreate(fused,rank,count,hidden[rank],
                storage.inputStorage.cudaData,stride,ready[rank],r.graph,verifyRows);
            plans[rank]=std::shared_ptr<void>(plan,FastllmDraftFusedVerificationDestroy);
            complete=complete && plan;
        }
        if (complete) for (size_t rank=0;rank<tpDevices.size();++rank) {
            auto &r=*state->ranks[rank];
            FastllmCudaSetDevice(tpDevices[rank]);
            r.draftVerification=std::move(plans[rank]);
            r.draftFused=fused;r.draftHidden=hidden[rank];
            // The prefix can be disabled on this same executable for fallback.
            // Do not retain a second copy of the complete target execution plan.
            FastllmCudaGraphExecDestroy(r.exec);r.exec=nullptr;
        }
    }
    ApplyDraftDevice();
#endif
}

}
