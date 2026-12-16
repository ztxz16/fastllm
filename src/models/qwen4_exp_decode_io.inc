// Single-device decode I/O owned by BatchGraph. The caller retains its
// request state and the ordinary embedding/sampler remain valid fallbacks.
static thread_local void *qwen4DeferredAsyncProposalEvent = nullptr;
static inline void Qwen4WaitDeferredAsyncProposalEvent() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (qwen4DeferredAsyncProposalEvent) {
        FastllmCudaCurrentThreadStreamWaitEvent(qwen4DeferredAsyncProposalEvent);
        qwen4DeferredAsyncProposalEvent = nullptr;
    }
#endif
}

struct Qwen4ExpModel::BatchGraph::DecodeEmbedding {
    struct DeviceProposalRow {
        const void *tokensCuda = nullptr;
        int32_t anchor = 0;
        int startRow = 0;
        int slots = 0;
    };
    Data *weight = nullptr;
    std::vector<int32_t> tokens;
    std::vector<DeviceProposalRow> deviceProposalRows;

    bool Prepare(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        const bool staged = frames.size() == 1 && !frames.front()->work->verificationCapture &&
            BatchGraph::StagedDecode(model);
        const bool localHybrid = staged || Qwen4ResidentExperts::Get(&model) || (BatchGraph::LocalHybridTarget(model) &&
            std::all_of(frames.begin(), frames.end(), [](auto *frame) { return frame->work->verificationCapture != nullptr; }));
        if (frames.empty() || (!localHybrid && model.executionMode != ExecutionMode::Gpu) ||
            model.threadTpState || GetKVCacheInCPU() ||
            !GetFastllmEnv().cudaGraph || !model.HasDeviceEmbedding() ||
            Qwen4TensorDumpDirectory()) return false;
        const bool nativeMtp = model.UsesNativeMtpServingGraphs();
        const bool verify = model.dflash || (model.threadTpOwner && model.threadTpOwner->hasDFlash) || nativeMtp;
        for (auto *frame : frames) {
            const auto &f = *frame->work;
            if (f.prefill || f.precomputedEmbedding || !f.hostInputTokens ||
                f.inputIds.dims.size() != 2 || f.inputIds.dims[0] != 1 || f.inputIds.dims[1] < 1 ||
                f.hostInputTokens->size() != size_t(f.inputIds.dims[1])) return false;
            // Both verifiers supply the anchor followed by proposals in target row order.
            if (f.verificationCapture) {
                if (!verify) return false;
                // Preserve the existing KVMem path for ordered verification.
                if (model.kvMemConfig.enabled && (!nativeMtp || Qwen4NeedsOrderedDecode(f.generationConfig))) return false;
            } else if (f.inputIds.dims[1] != 1) return false;
        }
        ApplyDeviceMap(model.deviceMap, 1, model.block_cnt);
        const int device = FastllmCudaGetDevice();
        auto &table = model.weight[model.languagePrefix + "embed_tokens.weight"];
        if (!qwen4::DenseOn(table, {device}) || table.lockInCPU ||
            (table.dataType != BFLOAT16 && table.dataType != FLOAT32 && table.dataType != FLOAT16) ||
            table.dims.size() != 2 || table.dims[1] != model.embed_dim) return false;
        const std::string local = "cuda:" + std::to_string(device);
        auto localPlacement = [&](const auto &entry) { return entry.first == "cuda" || entry.first == local; };
        if (model.deviceMap.empty() || !std::all_of(model.deviceMap.begin(), model.deviceMap.end(), localPlacement) ||
            (!localHybrid && !std::all_of(model.moeDeviceMap.begin(), model.moeDeviceMap.end(), localPlacement)) ||
            model.targetMoePlans.size() != size_t(model.block_cnt) ||
            (!localHybrid && !std::all_of(model.targetMoePlans.begin(), model.targetMoePlans.end(),
                [](const auto &plan) { return plan.backend == ExecutionMode::Gpu; }))) return false;
        for (auto *frame : frames) {
            auto &f = *frame->work;
            RequestState *reqState = f.requestState;
            if (!reqState && !f.pastKeyValues.empty()) {
                std::lock_guard<std::mutex> guard(model.stateMutex);
                auto it = model.requestStates.find(&f.pastKeyValues[0].first);
                if (it != model.requestStates.end()) reqState = &it->second;
            }
            const int rowStart = int(tokens.size());
            if (reqState && reqState->activeDeviceProposalTokens && f.inputIds.dims[1] > 1) {
                deviceProposalRows.push_back({
                    reqState->activeDeviceProposalTokens,
                    reqState->activeDeviceProposalAnchor,
                    rowStart,
                    f.inputIds.dims[1] - 1
                });
            }
            tokens.insert(tokens.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
            auto &view = f.hiddenBuffers[0];
            view.FreeSpace();
            view.dataDevice = CUDA;
            view.dataDeviceIds = {device};
            view.dataType = FLOAT32;
            view.UpdateUnitSize();
            view.Resize({1, f.inputIds.dims[1], model.hcCount * model.embed_dim});
            f.packedEmbeddingReady = true;
        }
        weight = &table;
        return true;
    }

    void Stage(BatchGraph *graph, Data &hidden, int groups, int tpRank = -1, bool allowPeerBcast = false) {
        if (!weight) return;
        if (graph) {
            if (!deviceProposalRows.empty()) {
                if (deviceProposalRows.size() == 1 && deviceProposalRows[0].startRow == 0 &&
                    int(tokens.size()) == deviceProposalRows[0].slots + 1) {
                    const auto &row = deviceProposalRows[0];
#if defined(USE_CUDA) && !defined(USE_ROCM)
                    if (allowPeerBcast && row.slots >= 1 && row.slots <= 7) {
                        void *savedEv = qwen4DeferredAsyncProposalEvent;
                        if (tpRank == 0) {
                            Qwen4WaitDeferredAsyncProposalEvent();
                        } else {
                            qwen4DeferredAsyncProposalEvent = nullptr;
                        }
                        if (qwen4::TrySyncPeerProposals(
                                graph->device, tpRank, row.anchor, row.tokensCuda,
                                graph->tokenUpload.storage.cudaData, row.slots)) {
                            return;
                        }
                        if (tpRank != 0) qwen4DeferredAsyncProposalEvent = savedEv;
                    }
#endif
                    graph->tokenUpload.Upload(graph->tokenUpload.storage, &row.anchor, sizeof(int32_t));
                    Qwen4WaitDeferredAsyncProposalEvent();
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        static_cast<int32_t *>(graph->tokenUpload.storage.cudaData) + 1,
                        row.tokensCuda, size_t(row.slots) * sizeof(int32_t)),
                        "Qwen async proposal token upload failed");
                } else {
                    graph->tokenUpload.Upload(graph->tokenUpload.storage, tokens.data(), tokens.size() * sizeof(int32_t));
                    Qwen4WaitDeferredAsyncProposalEvent();
                    auto *dstBase = static_cast<int32_t *>(graph->tokenUpload.storage.cudaData);
                    std::vector<void *> dsts;
                    std::vector<const void *> srcs;
                    std::vector<size_t> bytes;
                    dsts.reserve(deviceProposalRows.size());
                    srcs.reserve(deviceProposalRows.size());
                    bytes.reserve(deviceProposalRows.size());
                    for (const auto &row : deviceProposalRows) {
                        dsts.push_back(dstBase + row.startRow + 1);
                        srcs.push_back(row.tokensCuda);
                        bytes.push_back(size_t(row.slots) * sizeof(int32_t));
                    }
                    AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                        dsts.data(), srcs.data(), bytes.data(), int(dsts.size())),
                        "Qwen batched async proposal token upload failed");
                }
                return;
            }
            graph->tokenUpload.Upload(graph->tokenUpload.storage, tokens.data(), tokens.size()*sizeof(int32_t));
            return;
        }
        if (!deviceProposalRows.empty()) {
            Qwen4WaitDeferredAsyncProposalEvent();
            FastllmCudaSyncCurrentThreadStream();
            for (const auto &row : deviceProposalRows) {
                if (row.startRow + row.slots + 1 <= int(tokens.size())) {
                    tokens[row.startRow] = row.anchor;
                    FastllmCudaCopyFromDeviceToHost(tokens.data() + row.startRow + 1,
                        const_cast<void *>(row.tokensCuda), size_t(row.slots) * sizeof(int32_t));
                }
            }
        }
        const int rows = int(tokens.size()), dim = weight->dims[1];
        Data ids(FLOAT32, {1, rows}, std::vector<float>(tokens.begin(), tokens.end())), embedding;
        Embedding(ids, *weight, embedding);
        if (embedding.dataType != FLOAT32) ToDataType(embedding, FLOAT32);
        embedding.Reshape({1, rows, 1, dim});
        Repeat(embedding, 2, groups, hidden);
        hidden.Reshape({1, rows, groups * dim});
        weight = nullptr;
    }
};

bool Qwen4ExpModel::BatchGraph::CanUseCandidates(const ForwardWorkspace &f) {
    const auto &cfg = f.generationConfig;
    const float inv = 1.f / cfg.temperature;
    return !f.allVerificationTokens && !cfg.IsSimpleGreedy() &&
        !cfg.output_logits && cfg.top_k > 0 && cfg.top_k <= FastllmCudaLogitsTopKCapacity &&
        std::isfinite(inv) && inv > 0.f && cfg.repeat_penalty == 1.f &&
        !cfg.tool_call_token_mask && cfg.tool_call_allowed_token_ids.empty();
}

void Qwen4ExpModel::BatchGraph::PrepareCandidates(const std::vector<ForwardState*> &frames, int vocab) {
    candidateInvTemperatures.clear();
    if (frames.empty() || frames.size() > 64 || vocab < FastllmCudaLogitsTopKCapacity) return;
    std::vector<float> invTemps;
    invTemps.reserve(frames.size());
    for (const auto *frame : frames) {
        const auto &f = *frame->work;
        if (f.inputIds.dims.size() != 2 || f.inputIds.dims[1] != 1 || !CanUseCandidates(f)) return;
        invTemps.push_back(1.f / f.generationConfig.temperature);
    }
    const int batch = int(frames.size());
    const size_t bytes = FastllmCudaLogitsTopKWorkspaceBytes(batch, vocab);
    const size_t candWords = size_t(batch) * 2 * FastllmCudaLogitsTopKCapacity;
    if (bytes && bytes <= size_t(INT_MAX) * 4 && candWords <= size_t(INT_MAX) &&
        Qwen4PrepareDecodeGraphWorkspace(sampler.scratch, INT32, {int((bytes + 3) / 4)}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(sampler.candidates, INT32, {int(candWords)}, device)) {
        candidateInvTemperatures.swap(invTemps);
    }
}

void Qwen4ExpModel::BatchGraph::CollectCandidates() {
    if (candidateInvTemperatures.empty()) return;
    const int batch = int(candidateInvTemperatures.size());
    const int vocab = logits.dims.back();
    std::vector<FastllmCudaTopKRow> rows(batch);
    const float *base = static_cast<const float*>(logits.cudaData);
    for (int i = 0; i < batch; ++i) {
        rows[i] = FastllmCudaTopKRow{base + size_t(i) * vocab, candidateInvTemperatures[i]};
    }
    AssertInFastLLM(FastllmCudaLogitsTopK(rows.data(), batch, vocab,
        static_cast<FastllmCudaTopKCandidate*>(sampler.candidates.cudaData), sampler.scratch.cudaData,
        sampler.scratch.GetBytes()), "Qwen graph candidate selection failed");
}

void Qwen4ExpModel::BatchGraph::SampleCandidates(const std::vector<ForwardState*> &frames) {
    if (candidateInvTemperatures.empty() || candidateInvTemperatures.size() != frames.size()) return;
    const size_t batch = frames.size();
    auto eligible = [&](size_t b) {
        const auto &f = *frames[b]->work;
        const auto &cfg = f.generationConfig;
        if (cfg.IsSimpleGreedy()) return !f.allVerificationTokens && !cfg.output_logits;
        return CanUseCandidates(f) && candidateInvTemperatures[b] == 1.f / cfg.temperature;
    };
    bool anyEligible = false;
    for (size_t b = 0; b < batch && !anyEligible; ++b) anyEligible = eligible(b);
    if (!anyEligible) return;
    const size_t totalCands = batch * FastllmCudaLogitsTopKCapacity;
    struct PinnedDecodeTopKHost {
        FastllmCudaTopKCandidate *ptr = nullptr;
        size_t cap = 0;
        ~PinnedDecodeTopKHost() { if (ptr) FastllmCudaHostFree(ptr); }
        FastllmCudaTopKCandidate *Get(size_t n) {
            if (n > cap) {
                if (ptr) { FastllmCudaHostFree(ptr); ptr = nullptr; cap = 0; }
                ptr = static_cast<FastllmCudaTopKCandidate *>(
                    FastllmCudaTryHostMalloc(n * sizeof(FastllmCudaTopKCandidate)));
                if (ptr) cap = n;
            }
            return ptr;
        }
    };
    static thread_local PinnedDecodeTopKHost pinnedHost;
    std::vector<FastllmCudaTopKCandidate> fallbackHost;
    const size_t copyBytes = totalCands * sizeof(FastllmCudaTopKCandidate);
    FastllmCudaTopKCandidate *hostPtr = pinnedHost.Get(totalCands);
    if (hostPtr && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(hostPtr, sampler.candidates.cudaData, copyBytes)) {
        FastllmCudaSyncCurrentThreadStream();
    } else {
        fallbackHost.resize(totalCands);
        FastllmCudaCopyFromDeviceToHost(fallbackHost.data(), sampler.candidates.cudaData, copyBytes);
        hostPtr = fallbackHost.data();
    }
    std::vector<std::pair<float,int>> scores;
    for (size_t b = 0; b < batch; ++b) {
        auto &f = *frames[b]->work;
        const float invTemp = candidateInvTemperatures[b];
        if (!eligible(b)) continue;
        const auto *candidates = hostPtr + b * FastllmCudaLogitsTopKCapacity;
        // Positive scaling preserves a strict maximum. Leave ties and masked
        // winners to the ordinary logits path, including its tie-breaking rule.
        const bool greedy = f.generationConfig.IsSimpleGreedy();
        if (greedy && !(candidates[0].score > candidates[1].score)) continue;
        const int k = greedy ? 1 : f.generationConfig.top_k;
        scores.clear();
        scores.reserve(k);
        bool ok = true;
        for (int i = 0; i < k; ++i) {
            const auto &candidate = candidates[i];
            if (candidate.token < 0 || !std::isfinite(candidate.score)) { ok = false; break; }
            if (f.generationConfig.thinking && f.generationConfig.thinking->Blocks(candidate.token)) { ok = false; break; }
            if (f.generationConfig.output_token_least > 0 &&
                (candidate.token == f.model.eos_token_id || f.model.eos_token_ids.count(candidate.token) ||
                 f.generationConfig.stop_token_ids.count(candidate.token) ||
                 candidate.score <= -1.0e30f * invTemp)) { ok = false; break; }
            scores.emplace_back(candidate.score, candidate.token);
        }
        if (ok) {
            f.batchSampledToken = greedy ? candidates[0].token :
                LLMSamplingSortedCandidates(scores, k, f.generationConfig.top_p);
        }
    }
}
