// Single-device decode I/O owned by BatchGraph. The caller retains its
// request state and the ordinary embedding/sampler remain valid fallbacks.
struct Qwen4ExpModel::BatchGraph::DecodeEmbedding {
    Data *weight = nullptr;
    std::vector<int32_t> tokens;
    const void *deviceProposalTokens = nullptr;
    int32_t deviceProposalAnchor = 0;
    int deviceProposalSlots = 0;

    bool Prepare(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        const bool tpHasDFlash = model.threadTpOwner && model.threadTpOwner->hasDFlash;
        if (frames.empty() || model.executionMode != ExecutionMode::Gpu ||
            model.threadTpState || model.kvMemConfig.enabled || GetKVCacheInCPU() ||
            !GetFastllmEnv().cudaGraph || !GetCudaEmbedding() || GetLowMemMode() ||
            Qwen4TensorDumpDirectory()) return false;
        for (auto *frame : frames) {
            const auto &f = *frame->work;
            if (f.prefill || f.precomputedEmbedding || !f.hostInputTokens ||
                f.inputIds.dims.size() != 2 || f.inputIds.dims[0] != 1 || f.inputIds.dims[1] < 1 ||
                f.hostInputTokens->size() != size_t(f.inputIds.dims[1])) return false;
            // DFlash supplies the anchor followed by proposals in the verifier's row order.
            if (f.verificationCapture ? !(model.dflash || tpHasDFlash) : f.inputIds.dims[1] != 1) return false;
        }
        ApplyDeviceMap(model.deviceMap, 1, model.block_cnt);
        const int device = FastllmCudaGetDevice();
        auto &table = model.weight[model.languagePrefix + "embed_tokens.weight"];
        if (!qwen4::DenseOn(table, {device}) || table.lockInCPU || table.dataType != BFLOAT16 ||
            table.dims.size() != 2 || table.dims[1] != model.embed_dim) return false;
        const std::string local = "cuda:" + std::to_string(device);
        auto localPlacement = [&](const auto &entry) { return entry.first == "cuda" || entry.first == local; };
        if (model.deviceMap.empty() || !std::all_of(model.deviceMap.begin(), model.deviceMap.end(), localPlacement) ||
            !std::all_of(model.moeDeviceMap.begin(), model.moeDeviceMap.end(), localPlacement) ||
            model.targetMoePlans.size() != size_t(model.block_cnt) ||
            !std::all_of(model.targetMoePlans.begin(), model.targetMoePlans.end(),
                [](const auto &plan) { return plan.backend == ExecutionMode::Gpu; })) return false;
        for (auto *frame : frames) {
            auto &f = *frame->work;
            RequestState *reqState = f.requestState;
            if (!reqState && !f.pastKeyValues.empty()) {
                std::lock_guard<std::mutex> guard(model.stateMutex);
                auto it = model.requestStates.find(&f.pastKeyValues[0].first);
                if (it != model.requestStates.end()) reqState = &it->second;
            }
            if (frames.size() == 1 && reqState && reqState->activeDeviceProposalTokens &&
                f.inputIds.dims[1] > 1) {
                deviceProposalTokens = reqState->activeDeviceProposalTokens;
                deviceProposalAnchor = reqState->activeDeviceProposalAnchor;
                deviceProposalSlots = f.inputIds.dims[1] - 1;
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

    void Stage(BatchGraph *graph, Data &hidden, int groups) {
        if (!weight) return;
        if (graph) {
            if (deviceProposalTokens) {
                graph->tokenUpload.Upload(graph->tokenUpload.storage, &deviceProposalAnchor, sizeof(int32_t));
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    static_cast<int32_t *>(graph->tokenUpload.storage.cudaData) + 1,
                    deviceProposalTokens, size_t(deviceProposalSlots) * sizeof(int32_t)),
                    "Qwen async proposal token upload failed");
                return;
            }
            graph->tokenUpload.Upload(graph->tokenUpload.storage, tokens.data(), tokens.size()*sizeof(int32_t));
            return;
        }
        if (deviceProposalTokens && int(tokens.size()) == deviceProposalSlots + 1) {
            tokens[0] = deviceProposalAnchor;
            FastllmCudaSyncCurrentThreadStream();
            FastllmCudaCopyFromDeviceToHost(tokens.data() + 1, const_cast<void *>(deviceProposalTokens),
                size_t(deviceProposalSlots) * sizeof(int32_t));
        }
        const int rows = int(tokens.size()), dim = weight->dims[1];
        Data ids(FLOAT32, {1, rows}, std::vector<float>(tokens.begin(), tokens.end())), embedding;
        Embedding(ids, *weight, embedding);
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
    candidateInvTemperature = 0.f;
    if (frames.size() != 1 || !CanUseCandidates(*frames.front()->work) ||
        vocab < FastllmCudaLogitsTopKCapacity) return;
    const size_t bytes = FastllmCudaLogitsTopKWorkspaceBytes(1, vocab);
    if (bytes && bytes <= size_t(INT_MAX) * 4 &&
        Qwen4PrepareDecodeGraphWorkspace(samplingScratch, INT32, {int((bytes + 3) / 4)}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(samplingTopK, INT32, {2 * FastllmCudaLogitsTopKCapacity}, device))
        candidateInvTemperature = 1.f / frames.front()->work->generationConfig.temperature;
}

void Qwen4ExpModel::BatchGraph::CollectCandidates() {
    if (!candidateInvTemperature) return;
    FastllmCudaTopKRow row{static_cast<const float*>(logits.cudaData), candidateInvTemperature};
    AssertInFastLLM(FastllmCudaLogitsTopK(&row, 1, logits.dims.back(),
        static_cast<FastllmCudaTopKCandidate*>(samplingTopK.cudaData), samplingScratch.cudaData,
        samplingScratch.GetBytes()), "Qwen graph candidate selection failed");
}

void Qwen4ExpModel::BatchGraph::SampleCandidates(ForwardWorkspace &f) {
    if (!candidateInvTemperature || !CanUseCandidates(f) ||
        candidateInvTemperature != 1.f / f.generationConfig.temperature) return;
    std::array<FastllmCudaTopKCandidate, FastllmCudaLogitsTopKCapacity> candidates;
    FastllmCudaCopyFromDeviceToHost(candidates.data(), samplingTopK.cudaData, sizeof(candidates));
    const int k = f.generationConfig.top_k;
    std::vector<std::pair<float,int>> scores;
    scores.reserve(k);
    for (int i = 0; i < k; ++i) {
        const auto &candidate = candidates[i];
        if (candidate.token < 0 || !std::isfinite(candidate.score)) return;
        // A minimum-length mask can affect this list only if a stop id is
        // present or its replacement score could enter the top k. In either
        // case let the regular sampler apply the live mask to the full logits.
        if (f.generationConfig.output_token_least > 0 &&
            (candidate.token == f.model.eos_token_id || f.model.eos_token_ids.count(candidate.token) ||
             f.generationConfig.stop_token_ids.count(candidate.token) ||
             candidate.score <= -1.0e30f * candidateInvTemperature)) return;
        scores.emplace_back(candidate.score, candidate.token);
    }
    f.batchSampledToken = LLMSamplingSortedCandidates(scores, k, f.generationConfig.top_p);
}
