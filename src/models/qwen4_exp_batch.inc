// Request orchestration shares stateless math across concatenated row segments.
// Attention, rejection sampling and recurrent checkpoints keep request ownership.
    void Qwen4BatchView(Data &view, const Data &source, int start, int rows) {
        AssertInFastLLM(source.dims.size() == 3 && source.dims[0] == 1 &&
            start >= 0 && rows > 0 && rows <= source.dims[1] && start <= source.dims[1] - rows,
            "Qwen4 batch row view is out of range.");
        view.FakeFrom(source, (size_t)start * source.dims.back() * source.unitSize);
        view.Resize({1, rows, source.dims.back()});
    }

    void Qwen4BatchPack(const std::vector<Data*> &parts, Data &output) {
        AssertInFastLLM(!parts.empty(), "Qwen4 cannot concatenate an empty batch.");
        int rows = 0;
        for (auto *part : parts) {
            AssertInFastLLM(part->dims.size() == 3 && part->dims[0] == 1 &&
                part->dims.back() == parts.front()->dims.back() &&
                part->dataType == parts.front()->dataType,
                "Qwen4 batch tensors have incompatible shapes.");
            AssertInFastLLM(part->dims[1] > 0 && rows <= std::numeric_limits<int>::max() - part->dims[1],
                "Qwen4 batch row count exceeds tensor indexing capacity.");
            rows += part->dims[1];
        }
        output.CopyFrom(*parts.front());
        if (parts.size() == 1) return;
        output.Expansion({1, rows, output.dims.back()});
        for (size_t i = 1; i < parts.size(); ++i) CatDirect(output, *parts[i], 1);
    }

namespace {
#ifdef USE_CUDA
#ifndef USE_ROCM
    // A pending DFlash block may be wider than this verification. Both local
    // and sharded sampling must consume exactly the same prefix of tokens and q.
    bool Qwen4ReadDraftPrefix(const DFlashDeviceProposalView &view, int count, int topK,
                              QwenDFlashSession &session, const std::vector<int> *input, bool poll) {
        if (!view.hostTokens || !view.hostIds || !view.hostProbs || view.slots < count ||
            count <= 0 || topK <= 0 || view.topK != topK || !input || int(input->size()) != count + 1)
            return false;
        if (view.readyEvent) {
            if (poll) {
                for (int i = 0; !FastllmCudaEventComplete(view.readyEvent); ++i) {
                    if (i > 2000000) { FastllmCudaEventSynchronize(view.readyEvent); break; }
#if defined(__x86_64__) || defined(_M_X64)
                    for (int p = 0; p < 32; ++p) __builtin_ia32_pause();
#endif
                }
            } else {
                FastllmCudaEventSynchronize(view.readyEvent);
            }
        }
        auto &q = session.proposal;
        q.proposalTokens.assign(view.hostTokens, view.hostTokens + count);
        q.proposalCandidateIds.assign(view.hostIds, view.hostIds + size_t(count) * topK);
        q.proposalCandidateProbs.assign(view.hostProbs, view.hostProbs + size_t(count) * topK);
        // The batch owns the host rows. The anchor at offset zero stays intact.
        std::copy_n(view.hostTokens, count, const_cast<std::vector<int> &>(*input).begin() + 1);
        return true;
    }
#endif

    bool Qwen4HasExchangeExperts(const std::vector<std::vector<Data *>> &weights) {
        return !weights.empty() && weights.front().size() > 2 && IsMoeExchangeWeight(weights.front()[2]);
    }
#endif

    std::vector<int> Qwen4HostInts(const Data &input) {
        Data converted;
        const Data *host = &input;
        if (input.dataDevice != CPU || input.dataType != FLOAT32 || !input.cpuData ||
            input.multiDeviceData || input.strides.empty() || input.strides.back() != 1 ||
            input.Count(0) != uint64_t(input.dims.back())) {
            ToDataType(input, converted, FLOAT32);
            converted.ToDevice(CPU);
            host = &converted;
        }
        std::vector<int> values(host->Count(0));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = int(reinterpret_cast<const float*>(host->cpuData)[i] + .01f);
        return values;
    }
}

#include "qwen4_exp_batch_graph.inc"
struct Qwen4ExpModel::RequestBatchState {
    std::map<int, AdaptiveDraftWindow> draftWindows;
#ifdef USE_CUDA
    Data draftEmbeddingIds;
    Data draftPeaks;
    BatchGraph::PinnedBuffer hostDraftPeaks;
    static constexpr uint64_t kIndirectKeyTag = 0xfeedfacecafebeefULL;
    // Keep both QSA topologies in one LRU entry. They share the rank's target
    // workspace, but own their graph executables and request upload buffers.
    struct Entry {
        // Kernel choices are frozen at capture. Allocate each combination
        // lazily, sharing the target workspace and the shape's LRU slot.
        std::shared_ptr<BatchGraph> graphs[2][2]; // [short QSA][atomic reductions]
        std::shared_ptr<BatchGraph> &Select(bool shortQsa) {
#ifdef USE_ROCM
            return graphs[shortQsa][0];
#else
            return graphs[shortQsa][!qwen4::Sm75ReductionScope::Ordered()];
#endif
        }
        uint64_t used = 0;
        size_t rows = 0;
    };
    static bool SupportsIndirectKvMem(const Qwen4ExpModel &m) {
        return m.UsesNativeMtpServingGraphs() && m.dataType == FLOAT16 &&
            (m.kvCacheDataType == FP8_E4M3 || m.kvCacheDataType == FLOAT16) &&
            m.head_dim == 256 && m.num_attention_heads == 8 * m.num_key_value_heads &&
            FastllmCudaRuntimeArch() == 75;
    }
    // A single-lane serving pool owns the refill tables for the graph's lifetime.
    static bool CanRebindKvMem(const Qwen4ExpModel &m) {
        return m.maxBatch == 1 && !m.threadTpOwner && !m.threadTpState && m.threadTpRank < 0 &&
            m.deviceMap.size() == 1 && m.PrefixCacheEnabled() && m.servingCache &&
            m.servingCache->kvMemStorage.count(m.block_cnt) && SupportsIndirectKvMem(m);
    }
    static bool CanCaptureDraftEmbedding(const Data &table, int device) {
        return !table.lockInCPU && !table.multiDeviceData && table.dataDevice == CUDA &&
            table.cudaData && table.dataType == BFLOAT16 && table.dataDeviceIds.size() == 1 &&
            table.dataDeviceIds.front() == device;
    }
    // Fully resident storage cannot launch a refill, even at the end of
    // lookahead. The indirect QSA pack supplies every request-owned address.
    // Sharded TP indices still require the direct graph's ID exchange.
    static bool ResidentQsa(const Qwen4ExpModel &m, const Data &key, const RequestState &state) {
        const auto *store = Qwen4GetKvMem(key);
        return store && store->resident == store->capacity && state.kvMemTokens > 0 &&
            (!m.threadTpOwner || state.kvMemTokens <= m.threadTpOwner->replicatedIndexTokens);
    }
    static bool UseIndirectQsa(const Qwen4ExpModel &m, const std::vector<ForwardState*> &frames,
                              const std::vector<BatchedRequest*> &drafts = {});
    static bool ShortQsa(const Qwen4ExpModel &m, size_t batch, int rows) {
        return rows > 0 && rows <= 8 && batch <= size_t(65535 / rows) &&
            m.dataType == FLOAT16 && !m.kvMemConfig.enabled &&
            !(m.servingCache && m.servingCache->preCapturingIndexedQsa) &&
            qwen4::SupportsShortQsa(m.num_key_value_heads, m.head_dim, m.indexerHeadDim, m.indexerCompressRatio);
    }
    using Key = std::vector<uint64_t>;
    static Key IndirectKey(size_t batch, int rowsPerRequest) {
        return {kIndirectKeyTag, uint64_t(batch), uint64_t(rowsPerRequest)};
    }
    static bool IsIndirect(const Key &key) { return key.size() >= 3 && key.front() == kIndirectKeyTag; }
    std::map<int, std::shared_ptr<BatchGraph::TargetWorkspace>> targetWorkspaces;
    std::map<int, std::map<Key, Entry>> graphs;
    std::map<int, size_t> peakRows;
    size_t tieredBatch = 0;
    uint64_t clock = 0;
    static size_t IndirectCapacity(int capacity) {
        return std::max<size_t>(64, size_t(std::max(1, capacity)) * 2);
    }
    std::shared_ptr<BatchGraph> &Select(int phase, const Key &key, int capacity,
                                       const ServingCache *cache = nullptr, bool shortQsa = false,
                                       size_t tieredWidths = 0) {
        auto &variants = graphs[phase];
        const bool isIndirect = IsIndirect(key);
        size_t rows = 0;
        if (isIndirect) {
            rows = size_t(key[1]) * size_t(key[2]);
        } else {
            for (size_t i = 1; i < key.size(); i += 2) rows += key[i];
        }
        peakRows[phase] = std::max(peakRows[phase], rows);
        // Tiered MTP shares target scratch across widths. Bound the entire
        // set of direct owner combinations, not each combination separately.
        if (isIndirect || tieredWidths > 0) {
            const size_t maxEntries = isIndirect ? IndirectCapacity(capacity) : tieredWidths;
            if (!variants.count(key)) {
                while (variants.size() >= maxEntries) {
                    auto oldest = variants.end();
                    for (auto it = variants.begin(); it != variants.end(); ++it) {
                        const auto &k = it->first;
                        if (cache && cache->graphBatchStride && k.size() == 3 && IsIndirect(k) &&
                            (k[2] == 1 || k[2] == uint64_t(cache->verifyLookahead + 1)) &&
                            ServingCache::GraphBatchPrefix(int(k[1]), capacity, cache->graphBatchStride) == int(k[1])) continue;
                        if (oldest == variants.end() || it->second.used < oldest->second.used) oldest = it;
                    }
                    if (oldest == variants.end()) break;
                    variants.erase(oldest);
                }
            }
            auto &entry = variants[key]; entry.used = ++clock; entry.rows = rows;
            return entry.Select(shortQsa);
        }
        // Cache reuse must not restore the old quadratic graph-memory budget.
        // Keep at most two largest observed row worksets per stage, with an
        // entry bound tied to admitted requests. This limits retention only;
        // every valid shape can still capture and run.
        size_t retained = 0;
        auto largest = variants.end();
        for (auto it = variants.begin(); it != variants.end(); ++it) {
            if (IsIndirect(it->first)) continue;
            retained += it->second.rows;
            if (it->second.rows == peakRows[phase] &&
                (largest == variants.end() || it->second.used > largest->second.used)) largest = it;
        }
        // Draining requests create many smaller slot combinations. Retain the
        // most recently used largest batch so those tails do not evict the
        // steady serving graph before the next wave. Keep the same bounds.
        const bool retainLargest = rows < peakRows[phase] && capacity > 1;
        if (!variants.count(key)) while (!variants.empty() &&
                (variants.size() >= size_t(std::max(1, capacity)) ||
                 retained + rows > 2 * peakRows[phase])) {
            auto oldest = variants.end();
            for (auto it = variants.begin(); it != variants.end(); ++it) {
                if (IsIndirect(it->first)) continue;
                if (retainLargest && it == largest) continue;
                if (oldest == variants.end() || it->second.used < oldest->second.used) oldest = it;
            }
            if (oldest == variants.end()) break;
            retained -= oldest->second.rows; variants.erase(oldest);
        }
        auto &entry = variants[key]; entry.used = ++clock; entry.rows = rows;
        return entry.Select(false);
    }
    // Direct refill tables bind a graph to the exact active owners. As
    // prefill admits another lane, release the old group's pins before
    // preparing the next draft, keeping all widths for the current group.
    void RetainTieredBatch(size_t batch) {
        if (batch == tieredBatch) return;
        tieredBatch = batch;
        for (auto &phase : graphs) {
            auto &variants = phase.second;
            for (auto it = variants.begin(); it != variants.end();) {
                if (!IsIndirect(it->first) && it->first.size() != 2 * batch)
                    it = variants.erase(it);
                else
                    ++it;
            }
        }
    }
    void Remove(const RequestState *state) {
        for (auto &phase : graphs) for (auto it = phase.second.begin(); it != phase.second.end();) {
            if (IsIndirect(it->first)) {
                ++it;
                continue;
            }
            bool owns = false;
            for (size_t i = 0; i < it->first.size(); i += 2)
                owns |= it->first[i] == uint64_t(uintptr_t(state));
            if (owns) it = phase.second.erase(it); else ++it;
        }
        for (auto &ws : targetWorkspaces)
            if (ws.second) ws.second->scores.erase(state);
    }
#endif
    std::map<int, HybridMoeBatch> experts;
};

void Qwen4ExpModel::InvalidateServingBatchGraphs(const Data *key) {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> guard(stateMutex);
    auto state = requestStates.find(key);
    if (state != requestStates.end() && state->second.batchState)
        state->second.batchState->Remove(&state->second);
#endif
}

void Qwen4ExpModel::ClearServingBatchGraphs() {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> guard(stateMutex);
    servingBatchState.reset();
#endif
}

bool Qwen4ExpModel::HasCapturedIndirectGraph(int batch, int rowsPerRequest, bool draft) const {
#ifdef USE_CUDA
    if (!servingBatchState || batch <= 0 || rowsPerRequest <= 0) return false;
    auto ph = servingBatchState->graphs.find(draft ? 0 : -1);
    if (ph == servingBatchState->graphs.end()) return false;
    auto it = ph->second.find(RequestBatchState::IndirectKey(batch, rowsPerRequest));
    if (it == ph->second.end()) return false;
    const auto &entry = it->second;
    const bool shortQsa = RequestBatchState::ShortQsa(*this, batch, rowsPerRequest);
    for (const auto &graph : entry.graphs[shortQsa])
        if (graph && graph->CanReplay()) return true;
    return false;
#else
    (void)batch; (void)rowsPerRequest; (void)draft;
    return false;
#endif
}

bool Qwen4ExpModel::HasPendingOutputTokens(const Data *cacheKey) const {
    if (!cacheKey) return false;
    if (threadTpState) return threadTpState->ReadMtpOutput(cacheKey, false).pendingToken >= 0;
    std::lock_guard<std::mutex> guard(const_cast<std::mutex&>(stateMutex));
    auto it = requestStates.find(cacheKey);
    return it != requestStates.end() && it->second.mtpState &&
           !it->second.mtpState->pendingOutputTokens.empty();
}

struct Qwen4ExpModel::BatchedRequest {
    std::vector<std::pair<Data, Data>> *cache = nullptr;
    const GenerationConfig *config = nullptr;
    RequestState *state = nullptr;
    LastTokensManager lastTokens;
    std::vector<std::vector<float>*> logits;
    Data input, mask, position, hidden;
    std::vector<int> tokens, positions, output, verified;
    std::vector<unsigned char> accepted;
    bool verify = false;
    bool outputEnd = false;
    bool overlapDraft = false;
    int resultIndex = 0;

    // Native MTP and DFlash can stage IDs on device before the host prefix
    // is available. Only the PLE owner advances the n-gram history.
    void PublishProposalPrefix(int eos, bool ownsPleHistory = true) {
        const auto &ids = state->mtpState->proposals;
        AssertInFastLLM(tokens.size() >= ids.size() + 1, "Qwen4 proposal prefix length mismatch.");
        std::copy(ids.begin(), ids.end(), tokens.begin() + 1);
        if (input.cpuData)
            std::copy(ids.begin(), ids.end(), reinterpret_cast<float *>(input.cpuData) + 1);
        if (!state->deferredPinnedPleAdvance) return;
        if (ownsPleHistory) {
            int p1 = state->previousToken1 < 0 ? eos : state->previousToken1;
            int p2 = state->previousToken2 < 0 ? eos : state->previousToken2;
            for (int tok : tokens) AdvancePLEHistory(tok, eos, p1, p2);
            state->previousToken1 = p1;
            state->previousToken2 = p2;
        }
        state->processedTokens.insert(state->processedTokens.end(), tokens.begin(), tokens.end());
        state->deferredPinnedPleAdvance = false;
    }

#if defined(USE_CUDA) && !defined(USE_ROCM)
    bool TryResidentDecode(Qwen4ExpModel &model, Qwen4ResidentExperts &resident) const {
        if (model.servingCache->residentPlan == ResidentPlan::Fixed)
            return model.EnterResidentExperts(resident);
        ApplyDeviceMap(model.deviceMap, 1, model.block_cnt);
        const bool ready = state->servingCache == model.servingCache &&
            (!verify || (model.dataType == FLOAT16 && state->mtpState)) &&
            FastllmCudaResidentExpertsReady(model.weights, model.block_cnt);
        if (!model.ThreadTpAllTrue(ready)) return false;

        // Reserve both the verifier and the draft continuation first.
        // KV growth on any rank may invalidate captured expert addresses.
        Qwen4PagedAppendBatch pages;
        const int rows = 1 + (verify ? int(state->mtpState->proposals.size()) : 0);
        model.PlanServingPages(pages, *cache, *state, rows);
        model.CommitServingPages(pages);
        if (!model.EnterResidentExperts(resident)) return false;
        if (verify && !model.HasDFlashDraft() && model.servingCache->nativeMtpVerifiers.empty())
            model.servingCache->nativeMtpVerifiers.resize(1);
        return true;
    }
#endif

    int DraftGraphRows(int validRows) const {
        return std::max(validRows, state->mtpState->proposals.empty() ? Qwen4MtpDraftsPerStep() + 1 : 1);
    }
};

#ifdef USE_CUDA
bool Qwen4ExpModel::RequestBatchState::UseIndirectQsa(const Qwen4ExpModel &m,
        const std::vector<ForwardState*> &frames, const std::vector<BatchedRequest*> &drafts) {
    if (!m.kvMemConfig.enabled || CanRebindKvMem(m)) return true;
    const bool resident = m.maxBatch > 1 && SupportsIndirectKvMem(m);
    if (!drafts.empty()) return resident && std::all_of(drafts.begin(), drafts.end(), [&](const auto *r) {
        const auto &mtp = *r->state->mtpState;
        return ResidentQsa(m, mtp.key, mtp.attentionState);
    });
    return !frames.empty() && std::all_of(frames.begin(), frames.end(), [&](const auto *frame) {
        const auto &f = *frame->work;
        if (size_t(m.kvCacheId) >= f.pastKeyValues.size()) return false;
        const auto &key = f.pastKeyValues[m.kvCacheId].first;
        return Qwen4IsPagedKV(key) ||
            (resident && f.verificationCapture && ResidentQsa(m, key, *f.requestState));
    });
}
#endif

#include "qwen4_exp_batch_graph_prepare.inc"

#ifdef USE_CUDA
#ifndef USE_ROCM
// Each rank prepares its own softmax mass. GatherLogits synchronizes the
// peers before calling rank zero's verifier. An empty shard selects dense
// verification before any remote candidate memory is read.
std::function<bool()> Qwen4ExpModel::ThreadTpState::PrepareShardVerification(
        int rank, const ForwardWorkspace &f, BatchGraph *graph, const Data &logits, int rows) {
    auto &shard = verifyShards[rank];
    shard = {};
    const auto &cfg = f.generationConfig;
    const auto range = qwen4_tp::VocabRange(vocabSize, devices.size(), rank);
    const int width = range.second - range.first;
    if (!graph || !graph->inGraphTopKValid || graph->inGraphTopKBounded ||
        graph->inGraphTopKInv != 1.f || graph->inGraphTopKRows != rows || graph->inGraphTopKWidth != width ||
        logits.Count(0) != uint64_t(rows) * width || cfg.temperature != 1.f ||
        cfg.thinking || cfg.output_token_least > 0 || cfg.output_logits || cfg.repeat_penalty != 1.f ||
        cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty() ||
        !FastllmCudaMtpCanVerifyShards(devices.size(), rows, cfg.top_k, cfg.top_p) ||
        !qwen4::CanSampleMtpShards(devices, rank)) return {};
    if (rank == 0) {
        const auto &q = *f.requestState->mtpState;
        if (!q.MatchesSampledPrefix(*f.hostInputTokens, rows - 1, vocabSize)) return {};
        for (const Data *data : {&q.proposalLogits, &q.proposalLogsumexp, &q.sampledTokenIds})
            if (data->dataDevice != CUDA || !data->cudaData || data->dataDeviceIds.empty() ||
                data->dataDeviceIds.front() != devices.front()) return {};
    }
    auto &sampling = graph->Sampling();
    if (!FastllmCudaMtpPrepareVerifyShard(shard, static_cast<const float *>(logits.cudaData),
            range.first, width, rows, static_cast<const FastllmCudaTopKCandidate *>(sampling.candidates.cudaData),
            sampling.scratch.cudaData, sampling.scratch.GetBytes()) || rank != 0) return {};
    return [this, &f, rows] {
        const auto &cfg = f.generationConfig;
        sharedVerifiedTokens.assign(1, std::vector<int>(rows, -1));
        int accepted = 0;
        if (!FastllmCudaMtpVerifyShards(verifyShards.data(), verifyShards.size(), f.ProposalView(),
                vocabSize, rows, cfg.top_k, cfg.top_p, sharedVerifiedTokens.front().data(), accepted)) return false;
        sharedAcceptedFlags.assign(1, std::vector<unsigned char>(rows - 1, 0));
        std::fill_n(sharedAcceptedFlags.front().begin(), accepted, 1);
        return true;
    };
}
#endif

// Each rank selects the same scaled scores as the dense sampler. The global
// top-k is contained in the union of shard top-k lists, including ties.
void Qwen4ExpModel::SampleIndependentTpBatch(BatchGraph &graph,
        const std::vector<ForwardState*> &frames) {
    auto &tp = *threadTpOwner;
    auto &logits = graph.logits;
    const int rows = frames.size(), capacity = FastllmCudaLogitsTopKCapacity;
    if (!tp.vocabSize || Qwen4TensorDumpDirectory()) return;
    const auto range = qwen4_tp::VocabRange(tp.vocabSize, tp.devices.size(), threadTpRank);
    const int width = range.second - range.first;
    std::vector<FastllmCudaTopKRow> inputs;
    for (int i = 0; i < rows; ++i) {
        const auto &config = frames[i]->work->generationConfig;
        const float inv = 1.f / config.temperature;
        if (config.output_logits || config.IsSimpleGreedy() || config.top_k > capacity ||
            !std::isfinite(inv) || inv <= 0 || std::fabs(config.repeat_penalty - 1.f) > 1e-6 ||
            config.tool_call_token_mask || !config.tool_call_allowed_token_ids.empty()) return;
        inputs.push_back({static_cast<const float*>(logits.cudaData) + size_t(i) * width, inv});
    }
    const size_t scratch = FastllmCudaLogitsTopKWorkspaceBytes(rows, width);
    const size_t count = size_t(rows) * capacity;
    const int device = tp.devices[threadTpRank];
    auto &sampling = graph.Sampling();
    bool ready = logits.dims == std::vector<int>({1, rows, width}) && width >= capacity &&
        scratch && (scratch+3)/4 <= INT_MAX && count <= INT_MAX/2 &&
        Qwen4PrepareDecodeGraphWorkspace(sampling.scratch, INT32, {int((scratch+3)/4)}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(sampling.candidates, INT32, {int(count*2)}, device);
    if (!ThreadTpAllTrue(ready)) return;

    // Coalesce adjacent rows with the same mask into one launch.
    auto maskedIds = [&](int row) {
        const auto &f = *frames[row]->work;
        auto ids = f.MinOutputRows() ? f.MinimumIds(width, range.first) : std::vector<int>{};
        f.AppendThinkingIds(ids, width, range.first);
        return ids;
    };
    auto ids = maskedIds(0);
    for (int start = 0, next = 1; next <= rows; ++next) {
        auto following = next < rows ? maskedIds(next) : std::vector<int>{};
        if (next < rows && following == ids) continue;
        if (!ids.empty()) {
            Data span;
            Qwen4BatchView(span, logits, start, next-start);
            FastllmResetLogitsOfEOSAll(next-start, &span, ids);
        }
        start = next;
        ids = std::move(following);
    }

    auto *selected = static_cast<FastllmCudaTopKCandidate*>(sampling.candidates.cudaData);
    ready = FastllmCudaLogitsTopK(inputs.data(), rows, width, selected,
        sampling.scratch.cudaData, scratch);
    auto &shard = tp.topCandidates[threadTpRank];
    if (ready) {
        std::vector<FastllmCudaTopKCandidate> host(count);
        FastllmCudaCopyFromDeviceToHost(host.data(), selected, count * sizeof(*selected));
        shard.resize(count);
        for (size_t i = 0; i < count; ++i) {
            if (host[i].token < 0) { ready = false; break; }
            shard[i] = {range.first + host[i].token, host[i].score};
        }
    }
    if (!ThreadTpAllTrue(ready)) return;
    std::vector<std::pair<float,int>> merged;
    for (int row = 0; row < rows; ++row) {
        auto &f = *frames[row]->work;
        f.batchSampledToken = -1;
        if (threadTpRank != 0) continue;
        const int k = std::max(1, f.generationConfig.top_k);
        merged.clear();
        for (const auto &part : tp.topCandidates) for (int j = 0; j < k; ++j) {
            const auto &candidate = part[size_t(row)*capacity+j];
            merged.emplace_back(candidate.second, candidate.first);
        }
        std::partial_sort(merged.begin(), merged.begin()+k, merged.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        f.batchSampledToken = LLMSamplingSortedCandidates(merged, k, f.generationConfig.top_p);
    }
    tp.Barrier(); // Every shard remains live until rank zero finishes merging.
}

// The parent owns scheduler order and each rank owns its recurrent and KV state.
// Both ranks must use the same row ordering for reductions and vocabulary gather.
bool Qwen4ExpModel::TryThreadTpDecodeBatch(const std::vector<BatchedRequest*> &requests) {
    if (!threadTpState || requests.empty() ||
        !GetFastllmEnv().cudaGraph || GetKVCacheInCPU() || !CanBatchKvMem() ||
        (dataType != FLOAT16 && dataType != BFLOAT16)) return false;
    // DFlash can replay a hybrid graph after KV reclaims pages. Its NVFP4
    // records stay read-only and all EP ranks must switch together.
    auto &tp = *threadTpState;
    const auto *cache = RequestAdmissionCache();
    const bool fixed = cache && cache->residentPlan == ResidentPlan::Fixed;
    // Fixed placement was validated on all ranks at startup. Only a
    // revocable cache needs the single-request path and a fresh eligibility check.
    const bool tryResident = fixed || (requests.size() == 1 && tp.hybrid.hostMoe && !tp.ranks.empty() &&
        (!tp.hasDFlash || (tp.hybrid.hybridEp && cache && cache->residentPlan == ResidentPlan::Elastic)) &&
        std::all_of(tp.ranks.begin(), tp.ranks.end(), [](const auto &rank) {
            return rank->CanUseResidentExperts();
        }));
    if (!tp.hasDFlash && Qwen4MtpDraftsPerStep() > 0 &&
        (tp.ranks.empty() || (!tryResident && !tp.ranks.front()->UsesNativeMtpServingGraphs()) ||
         !std::all_of(requests.begin(), requests.end(), [](const auto *r) { return r->verify; }))) return false;
    std::lock_guard<std::mutex> guard(tp.forwardMutex);
    std::vector<ThreadTpState::RequestCache*> slots;
    for (const auto *r : requests) {
        auto it = tp.caches.find(&r->cache->front().first);
        if (it == tp.caches.end() || !it->second || it->second->failed || r->state->UsesMediaPositions())
            return false;
        slots.push_back(it->second.get());
    }
    // Rank zero owns these views. Publish their committed lengths while the
    // device is still executing; the scheduler observes them after RunRanks.
    std::function<void()> publishKv = [&] {
        for (size_t i = 0; i < requests.size(); ++i) {
            if (!slots[i]->ownsRankZero) continue;
            for (int layer = 0; layer < block_cnt; ++layer) {
                auto &kv = slots[i]->ranks[0][layer], &view = requests[i]->cache->at(layer);
                Qwen4BorrowCudaTensor(kv.first, view.first, IsLinearAttentionLayer(layer), false);
                Qwen4BorrowCudaTensor(kv.second, view.second, IsLinearAttentionLayer(layer), false);
            }
        }
    };
    bool fallback = false;
    try {
        tp.RunRanks([&](int rank) {
            auto &model = *tp.ranks[rank];
            std::vector<BatchedRequest> local(requests.size());
            std::vector<BatchedRequest*> batch;
            for (size_t i = 0; i < requests.size(); ++i) {
                auto &r = local[i];
                auto &source = *requests[i];
                r.cache = rank == 0 && !slots[i]->ownsRankZero ? source.cache : &slots[i]->ranks[rank];
                r.state = &model.requestStates.at(&r.cache->front().first);
                r.input.CopyFrom(source.input); r.position.CopyFrom(source.position);
                if (!source.mask.dims.empty()) r.mask.CopyFrom(source.mask);
                r.config = source.config; r.lastTokens = source.lastTokens;
                r.verify = source.verify;
                if (rank == 0) r.logits = source.logits;
                batch.push_back(&r);
            }
#ifndef USE_ROCM
            Qwen4ResidentExperts resident;
            // DFlash already has a batched hybrid verifier for incomplete ranks.
            const bool bound = tryResident && local.front().TryResidentDecode(model, resident);
            if (tryResident && !bound && (!tp.hasDFlash || kvMemConfig.enabled)) {
                if (rank == 0) fallback = true;
                return;
            }
#endif
            model.ForwardMtpBatch(batch, rank == 0 ? publishKv : std::function<void()>{});
            if (rank == 0) for (size_t i = 0; i < requests.size(); ++i)
                requests[i]->output = std::move(local[i].output);
        }, !tp.hasDFlash && Qwen4MtpDraftsPerStep() == 0,
           tp.pendingDraft.Active() && requests.size() == 1 && requests[0]->verify && tp.caches.size() == 1);
    } catch (...) {
        for (auto *slot : slots) slot->failed = true;
        throw;
    }
    return !fallback;
}
#endif

bool Qwen4ExpModel::TryForwardDecodeBatch(const Data &inputIds, const Data &attentionMask,
        const Data &positionIds, std::vector<std::pair<Data, Data>> &cache,
        RequestState &state, const GenerationConfig &config,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits,
        int &token) {
#ifndef USE_CUDA
    return false;
#else
    if (executionMode == ExecutionMode::Cpu || !GetFastllmEnv().cudaGraph ||
        threadTpRank >= 0 || !CanBatchKvMem() ||
        state.UsesMediaPositions() || GetKVCacheInCPU() ||
        !Qwen4CudaOnlyDeviceMap(deviceMap) || inputIds.dims != std::vector<int>({1, 1}) ||
        cache.empty() || cache.front().first.dims.empty()) return false;
    const bool mtp = !state.mtpDisabled && MtpSupportsGenerationConfig(config);
    if (mtp) {
        const bool hasProposals = threadTpState ? threadTpState->ReadMtpOutput(&cache.front().first, false).hasProposals
                                               : state.mtpState && !state.mtpState->proposals.empty();
        if (!hasProposals) return false;
    }
    BatchedRequest request;
    request.cache = &cache;
    request.state = &state;
    request.verify = mtp;
    Qwen4ResidentExperts resident;
#ifndef USE_ROCM
    if (CanUseResidentExperts() && HasDeviceEmbedding() &&
        (!mtp || !dflash || servingCache->residentPlan != ResidentPlan::None)) {
        request.TryResidentDecode(*this, resident);
    }
#endif
    if (Qwen4ResidentExperts::Mode(this) == ExecutionMode::Hybrid) {
        if (kvMemConfig.enabled && !threadTpState) return false;
        const bool tpGraph = threadTpState && (threadTpState->hybrid.hybridEp ||
            (threadTpState->hybrid.hostMoe && !threadTpState->hasDFlash && !threadTpState->ranks.empty() &&
             threadTpState->ranks.front()->CanUseResidentExperts()) ||
            (mtp && BatchGraph::HostTpVerify(*this)));
        const bool singleVerify = mtp && dflash && attentionDpRank < 0 && deviceMap.size() == 1;
        const bool exchangeGraph = !threadTpState && (hybridOwnedPp || singleVerify) && Qwen4HasExchangeExperts(weights);
        const bool singleDecode = !mtp && BatchGraph::StagedDecode(*this);
        if (!tpGraph && !exchangeGraph && !singleDecode &&
            !(singleVerify && BatchGraph::LocalHybridTarget(*this))) return false;
    }
    if (!mtp && state.mtpState) {
        if (dflash && state.mtpState->dflashSession) dflash->ClearPendingProposal(*state.mtpState->dflashSession);
        state.mtpState->proposals.clear();
        state.mtpState->targetCheckpointPrepared = false;
    }
    request.config = &config;
    request.input.CopyFrom(inputIds);
    request.mask.CopyFrom(attentionMask);
    request.position.CopyFrom(positionIds);
    request.lastTokens = lastTokens;
    if (logits) request.logits = *logits;
    if (threadTpState) {
        if (!TryThreadTpDecodeBatch({&request})) return false;
    } else ForwardMtpBatch({&request});
    token = request.output.front();
    return true;
#endif
}

bool Qwen4ExpModel::PopPendingResponseToken(ResponseContext *context, int, int &token) {
    if (!context || context->pastKeyValues.empty() || threadTpRank >= 0)
        return false;
    if (threadTpState) {
        const auto output = threadTpState->ReadMtpOutput(&context->pastKeyValues.front().first, true);
        if (output.pendingToken < 0) return false;
        token = output.pendingToken;
        return true;
    }
    // Match serving-slot lock order. The scheduler checks stop tokens, output
    // limits and grammar after every published token and advances its position
    // once for each extra result. The next batch therefore sees one new anchor
    // per request, regardless of how many proposals each request accepted.
    std::lock_guard<std::mutex> servingGuard(decodeServingMutex);
    std::lock_guard<std::mutex> stateGuard(stateMutex);
    const Data *key = &context->pastKeyValues.front().first;
    const auto slot = decodeServingSlots.find(key);
    if (slot != decodeServingSlots.end()) key = &slot->second->cache.front().first;
    const auto found = requestStates.find(key);
    if (found == requestStates.end() || !found->second.mtpState ||
        found->second.mtpState->pendingOutputTokens.empty()) return false;
    auto &pending = found->second.mtpState->pendingOutputTokens;
    token = pending.front(); pending.pop_front();
    return true;
}

std::vector<int> Qwen4ExpModel::ForwardBatch(int batch, const Data &inputIds,
        const std::vector<Data*> &attentionMasks, const std::vector<Data*> &positionIds,
        const std::vector<int> &seqLens, std::vector<std::pair<Data*, Data*>> &pastKeyValues,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits) {
    AssertInFastLLM(batch > 0 && batch == int(seqLens.size()) &&
        pastKeyValues.size() == size_t(batch) * block_cnt,
        "Qwen4 batched cache pointer count is invalid.");
    std::vector<std::vector<std::pair<Data, Data>>*> owners;
    {
        std::lock_guard<std::mutex> guard(stateMutex);
        for (int i = 0; i < batch; ++i) {
            auto found = requestStates.find(pastKeyValues[i * block_cnt].first);
            AssertInFastLLM(found != requestStates.end() && found->second.cacheOwner,
                "Qwen4 pointer batches require registered request caches; use ForwardRequests for owned cache vectors.");
            auto *owner = found->second.cacheOwner;
            for (int layer = 0; layer < block_cnt; ++layer)
                AssertInFastLLM(&owner->at(layer).first == pastKeyValues[i * block_cnt + layer].first &&
                    &owner->at(layer).second == pastKeyValues[i * block_cnt + layer].second,
                    "Qwen4 batched cache pointers do not belong to the same request.");
            owners.push_back(owner);
        }
    }
    return ForwardRequests(inputIds, attentionMasks, positionIds, seqLens, owners,
                           generationConfigs, lastTokens, logits);
}

std::vector<int> Qwen4ExpModel::ForwardRequests(
        const Data &inputIds, const std::vector<Data*> &attentionMasks,
        const std::vector<Data*> &positionIds, const std::vector<int> &seqLens,
        const std::vector<std::vector<std::pair<Data, Data>>*> &caches,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits) {
#ifdef USE_CUDA
    CudaPrefillReservationScope reservation(&prefillReservation);
#endif
    const size_t count = seqLens.size();
    AssertInFastLLM(count > 0 && caches.size() == count &&
        attentionMasks.size() == count && positionIds.size() == count &&
        generationConfigs.size() == count &&
        inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
        inputIds.Count(0) == std::accumulate(seqLens.begin(), seqLens.end(), uint64_t(0)),
        "Qwen4 received an invalid request batch.");
    if (SupportsPrefillBatching())
        return ForwardDpRequests(inputIds, attentionMasks, positionIds, seqLens, caches,
                                 generationConfigs, lastTokens, logits);
    PrepareWeights();
    std::lock_guard<std::mutex> servingGuard(decodeServingMutex);
    std::vector<std::vector<std::pair<Data, Data>>*> bound;
    struct FailureGuard {
        Qwen4ExpModel &model;
        const std::vector<std::vector<std::pair<Data, Data>>*> &caches;
        bool completed = false;
        ~FailureGuard() {
            if (completed) return;
            for (auto *cache : caches) if (cache && !cache->empty()) {
                auto slot = model.decodeServingSlots.find(&cache->front().first);
                if (slot != model.decodeServingSlots.end() && slot->second) slot->second->failed = true;
            }
        }
    } failure{*this, caches};
    std::vector<std::unique_ptr<BatchedRequest>> storage;
    std::vector<BatchedRequest*> ready;
    const bool batchDecode = threadTpRank < 0 && CanBatchKvMem();
    // Nonresident experts cannot bind a GPU graph, but a local MTP verifier
    // can pack the target rows while each lane keeps its own KV and rollback.
#if defined(USE_CUDA) && !defined(USE_ROCM)
    const bool hybridKvVerify = !batchDecode && kvMemConfig.enabled && !threadTpState &&
        threadTpRank < 0 && executionMode == ExecutionMode::Hybrid && !HasDFlashDraft() &&
        !hybridOwnedPp && attentionDpRank < 0 && deviceMap.size() == 1 &&
        Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU();
#else
    constexpr bool hybridKvVerify = false;
#endif
    std::vector<int> result(count, -1);
    int offset = 0;
    std::set<const void*> owners;
    for (size_t i = 0; i < count; ++i) {
        AssertInFastLLM(seqLens[i] > 0 && caches[i] &&
            caches[i]->size() >= (size_t)block_cnt && positionIds[i] && owners.insert(caches[i]).second,
            "Qwen4 request batch has missing or duplicate request storage.");
        storage.emplace_back(new BatchedRequest);
        auto &r = *storage.back();
        r.cache = &BindDecodeServingCache(*caches[i]); bound.push_back(r.cache); r.config = &generationConfigs[i]; r.resultIndex = i;
        if (inputIds.dataDevice == CPU && inputIds.dataType == FLOAT32 && inputIds.cpuData &&
            !inputIds.multiDeviceData && inputIds.strides.back() == 1) {
            r.input.dataType = FLOAT32;
            r.input.Resize({1, seqLens[i]});
            r.input.Allocate(false);
            std::memcpy(r.input.cpuData, inputIds.cpuData + size_t(offset)*sizeof(float), r.input.GetBytes());
        } else {
            Split(inputIds, 1, offset, offset + seqLens[i], r.input);
        }
        offset += seqLens[i];
        r.position.CopyFrom(*positionIds[i]);
        if (attentionMasks[i]) r.mask.CopyFrom(*attentionMasks[i]);
        if (i < lastTokens.units.size()) r.lastTokens.units.push_back(lastTokens.units[i]);
        if (logits && i < logits->size()) r.logits.push_back((*logits)[i]);
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            r.state = &requestStates[&r.cache->front().first];
            requestStates[&caches[i]->front().first].cacheOwner = caches[i];
        }
        const bool usesMtp = !r.state->mtpDisabled && MtpSupportsGenerationConfig(*r.config);
        if (threadTpState) {
            const auto output = threadTpState->ReadMtpOutput(&r.cache->front().first, true);
            if (output.pendingToken >= 0) {
                result[i] = output.pendingToken;
                continue;
            }
            r.verify = usesMtp && output.hasProposals;
        } else if (auto *mtp = r.state->mtpState.get()) {
            if (!mtp->pendingOutputTokens.empty()) {
                result[i] = mtp->pendingOutputTokens.front();
                mtp->pendingOutputTokens.pop_front();
                continue;
            }
            if (!usesMtp) {
                mtp->proposals.clear();
                mtp->targetCheckpointPrepared = false;
            }
            r.verify = usesMtp && !mtp->proposals.empty();
        }
        const bool scalarTpMtp = threadTpState && !threadTpState->hasDFlash && Qwen4MtpDraftsPerStep() > 0 &&
            !r.verify;
        // Decode requests may have different positions and accepted prefix lengths.
        if (!(batchDecode || (hybridKvVerify && r.verify)) || seqLens[i] != 1 || scalarTpMtp ||
            r.state->UsesMediaPositions() || (usesMtp && !r.verify)) {
            result[i] = ForwardBatchInternal(1, r.input, r.mask, r.position, *r.cache,
                *r.config, r.lastTokens, r.logits.empty() ? nullptr : &r.logits)[0];
        } else {
            ready.push_back(&r);
        }
    }
    // Preserve row bindings when scheduler handle order changes or slots serve
    // new clients. Sampling/results still use each request's resultIndex.
    std::sort(ready.begin(), ready.end(), [](const auto *a, const auto *b) {
        return std::less<const Data*>()(&a->cache->front().first, &b->cache->front().first);
    });
    bool batched = false;
    if (threadTpState && !ready.empty()) {
#ifdef USE_CUDA
        batched = TryThreadTpDecodeBatch(ready);
#endif
    } else if (ready.size() > 1) {
        batched = true;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        Qwen4ResidentExperts resident;
        if (servingCache && servingCache->residentPlan == ResidentPlan::Fixed)
            batched = EnterResidentExperts(resident);
#endif
        if (batched) ForwardMtpBatch(ready);
    }
    for (auto *r : ready) {
        result[r->resultIndex] = batched ? r->output.front() :
            ForwardBatchInternal(1, r->input, r->mask, r->position, *r->cache,
                *r->config, r->lastTokens, r->logits.empty() ? nullptr : &r->logits)[0];
    }
    for (size_t i = 0; i < count; ++i) PublishDecodeServingCache(*caches[i], *bound[i]);
    failure.completed = true;
    return result;
}

std::vector<std::vector<int>> Qwen4ExpModel::ForwardTargetBatch(
        const std::vector<ForwardState*> &frames, const std::function<void()> &publishKv) {
    AssertInFastLLM(!frames.empty(), "Qwen4 target batch is empty.");
    std::vector<Data*> initial;
    std::vector<int> starts;
    int rows = 0;
    Data hidden[2], carriedInput, carriedInjection, finalHidden, logits;
    bool packedEmbedding = false;
#ifdef USE_CUDA
    const auto *resident = Qwen4ResidentExperts::Get(this);
    const auto targetMode = resident ? ExecutionMode::Gpu : executionMode;
#ifndef USE_ROCM
    // A mixed batch can follow a previously all-resident single request.
    if (targetMode == ExecutionMode::Hybrid && CanUseResidentExperts())
        FastllmCudaRestoreHybridExperts(weights, block_cnt);
#endif
    BatchGraph::DecodeEmbedding decodeEmbedding;
    const bool dpVerify = attentionDpRank >= 0 && dflash && frames.front()->work->verificationCapture;
    packedEmbedding = decodeEmbedding.Prepare(*this, frames);
    // The GPU can stage native proposals exactly as DFlash does. The host
    // needs the IDs only for rollback and checking the sampled prefix.
    auto resolveMtpInput = [&] {
        auto &f = *frames.front()->work;
        auto *r = f.pendingMtpInput;
        if (!r) return;
        auto &p = threadTpOwner->pendingDraft;
        FastllmCudaEventSynchronize(p.slots.front().done);
        p.Publish(threadTpRank);
        r->PublishProposalPrefix(eosToken, threadTpRank == 0);
        r->state->activeDeviceProposalTokens = nullptr;
        f.pendingMtpInput = nullptr;
        decodeEmbedding.deviceProposalRows.clear();
        decodeEmbedding.tokens.assign(r->tokens.begin(), r->tokens.end());
    };
#ifndef USE_ROCM
    if (frames.front()->work->pendingMtpInput &&
        !ThreadTpAllTrue(packedEmbedding && !pleDiskReader && (threadTpRank != 0 ||
            (pinnedPleCtx && int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim)))) resolveMtpInput();
#endif
    // Keep one contiguous CUDA residual from token lookup through graph staging.
    // Individual frames still own KV reservation, PLE history and prefix state.
    if (!packedEmbedding && frames.size() > 1 && targetMode == ExecutionMode::Gpu && HasDeviceEmbedding() &&
        !Qwen4TensorDumpDirectory() && Qwen4CudaOnlyDeviceMap(deviceMap) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            const auto &f = *frame->work;
            return !f.prefill && !f.precomputedEmbedding && !f.verificationCapture &&
                f.hostInputTokens && f.hostInputTokens->size() == 1 && f.inputIds.dims[1] == 1;
        })) {
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        auto &w = weight[languagePrefix + "embed_tokens.weight"];
        if (w.dataDevice == CUDA && !w.lockInCPU && !w.multiDeviceData &&
            w.dataDeviceIds == std::vector<int>{FastllmCudaGetDevice()} && w.dataType == BFLOAT16) {
            std::vector<float> tokens;
            for (auto *frame : frames) tokens.push_back(frame->work->hostInputTokens->front());
            Data ids(FLOAT32, {1, int(tokens.size())}, tokens), embedding;
            Embedding(ids, w, embedding);
            embedding.Reshape({1, int(tokens.size()), 1, embed_dim});
            Repeat(embedding, 2, hcCount, hidden[0]);
            hidden[0].Reshape({1, int(tokens.size()), hcCount * embed_dim});
            for (size_t i = 0; i < frames.size(); ++i) {
                Qwen4BatchView(frames[i]->work->hiddenBuffers[0], hidden[0], i, 1);
                frames[i]->work->packedEmbeddingReady = true;
            }
            packedEmbedding = true;
        }
    }
#endif
    bool allVerifying = true;
    Qwen4PagedAppendBatch pages;
    for (auto *frame : frames) {
        PrepareForward(*frame->work, &pages);
        auto &f = *frame->work;
        AssertInFastLLM(f.firstLayer == 0 && f.endLayer == block_cnt && !f.prefill,
            "Qwen4 target batch requires complete request segments.");
        allVerifying = allVerifying && f.allVerificationTokens != nullptr;
        starts.push_back(rows); rows += f.inputIds.dims[1];
        initial.push_back(f.hiddenStates);
    }
    CommitServingPages(pages);
    if (!packedEmbedding) Qwen4BatchPack(initial, hidden[0]);
    HybridMoeDecodeGroup expertSteps;
#ifdef USE_CUDA
    const bool independentDecode = rows == int(frames.size()) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            return frame->work->inputIds.dims[1] == 1 && !frame->work->verificationCapture;
        });
    BatchGraph *lastGraph = nullptr;
    const bool nativeMtp = UsesNativeMtpServingGraphs();
    const int uniformVerifyRows = frames.front()->work->inputIds.dims[1];
    const bool verifyShape = uniformVerifyRows >= 2 && qwen4MtpDecodeEquivalentTarget &&
        uniformVerifyRows <= (nativeMtp ? 9 : 8);
    // TP with host embeddings and single-device Exchange can both stage the
    // residual before replay and bind request state independently of the graph.
    const bool stagedTpVerify = verifyShape && threadTpRank >= 0 && attentionDpRank < 0 &&
        threadTpOwner && (threadTpOwner->hasDFlash || nativeMtp) && !decodeEmbedding.weight;
    const bool localHybridVerify = verifyShape && BatchGraph::LocalHybridTarget(*this);
    const bool stagedDecode = independentDecode && rows == 1 && BatchGraph::StagedDecode(*this);
    // Exchange also supports formats that cannot use the fused local MoE tail.
    const bool hybridVerify = localHybridVerify || (verifyShape && targetMode == ExecutionMode::Hybrid && dflash &&
        threadTpRank < 0 && attentionDpRank < 0 && deviceMap.size() == 1 && Qwen4HasExchangeExperts(weights));
    const bool tpHybridRankGraph = targetMode == ExecutionMode::Hybrid && threadTpRank >= 0 &&
        (hybridEpWorld > 1 || (verifyShape && BatchGraph::HostTpVerify(*this, rows)));
    bool useIndirectVerifyGraph = (independentDecode ||
        (verifyShape && (decodeEmbedding.weight || dpVerify || stagedTpVerify || hybridVerify))) &&
        (targetMode == ExecutionMode::Gpu || tpHybridRankGraph || hybridVerify || stagedDecode) &&
        !GetKVCacheInCPU() &&
        (dataType == FLOAT16 || (targetMode == ExecutionMode::Gpu && dataType == BFLOAT16)) &&
        linearConvKernel == 4 && head_k_dim == 128 && head_v_dim == 128 &&
        frames.size() <= 65535 && Qwen4CudaOnlyDeviceMap(deviceMap);
    bool shortQsa = useIndirectVerifyGraph && RequestBatchState::ShortQsa(*this, frames.size(), uniformVerifyRows);
    for (size_t i = 0; useIndirectVerifyGraph && i < frames.size(); ++i) {
        const auto &f = *frames[i]->work;
        shortQsa &= qwen4::QsaFitsIndexBudget(f.qsaPreviousLength, uniformVerifyRows, indexerBudget);
        if (f.inputIds.dims[1] != uniformVerifyRows || !f.qsaDeviceCompatibleMask ||
            f.pastKeyValues.size() < size_t(block_cnt) ||
            (!independentDecode && (!f.verificationCapture || !f.verificationCapture->runtimeCheckpoint))) {
            useIndirectVerifyGraph = false;
        }
    }
    RequestBatchState::Key graphKey;
    if (useIndirectVerifyGraph && RequestBatchState::UseIndirectQsa(*this, frames)) {
        graphKey = RequestBatchState::IndirectKey(frames.size(), uniformVerifyRows);
    } else {
        for (auto *frame : frames) {
            graphKey.push_back(uint64_t(uintptr_t(frame->work->requestState)));
            graphKey.push_back(frame->work->inputIds.dims[1]);
        }
    }
    const bool dpWave = dpVerify && attentionDpExpertGroup->dpVerifyWave;
    if (dpWave) {
        // Peer row count determines both the collective and its payload.
        graphKey.push_back(0);
        graphKey.push_back(attentionDpExpertGroup->dpRows[1 - attentionDpRank]);
    }
#else
    constexpr bool independentDecode = false;
#endif
    Qwen4MtpGdnModeGuard mtpMode(true, independentDecode);
#ifdef USE_CUDA
    GgufVerifyScope ggufVerification(allVerifying && frames.size() > 1);
#endif
    // Captured pointers never migrate between devices. Each PP stage owns its
    // input/output and cache capture; only the residual crosses stage boundaries.
    std::vector<std::unique_ptr<Data>> stageInputs;
    for (int firstLayer = 0; firstLayer < block_cnt;) {
        const auto placement = SelectDeviceFromMap(deviceMap, firstLayer + 1, block_cnt);
        int endLayer = firstLayer + 1;
        while (endLayer < block_cnt &&
            SelectDeviceFromMap(deviceMap, endLayer + 1, block_cnt) == placement) ++endLayer;
        ApplyDeviceMap(deviceMap, firstLayer + 1, block_cnt);
        Data *stageInput = &hidden[0];
#ifdef USE_CUDA
        // Executor placement and CUDA's current device are separate state.
        const bool cudaStage = placement.empty() ? (decodeEmbedding.weight || hidden[0].dataDevice == CUDA)
            : placement == "cuda" || placement.rfind("cuda:", 0) == 0;
        const int stageDevice = placement.rfind("cuda:", 0) == 0
            ? std::stoi(placement.substr(5)) : FastllmCudaGetDevice();
        if (!decodeEmbedding.weight && cudaStage && (hidden[0].dataDevice != CUDA ||
            hidden[0].dataDeviceIds != std::vector<int>{stageDevice})) {
            if (hidden[0].dataDevice == CUDA && !hidden[0].dataDeviceIds.empty()) {
                FastllmCudaSetDevice(hidden[0].dataDeviceIds.front());
                FastllmCudaSyncCurrentThreadStream();
            }
            // Graph outputs are borrowed views. Give the peer transfer owned
            // storage without moving or invalidating the preceding graph.
            stageInputs.emplace_back(new Data);
            stageInput = stageInputs.back().get();
            stageInput->CopyFrom(hidden[0]);
            stageInput->ToDevice(CUDA, std::vector<int>{stageDevice});
        }
        if (cudaStage) FastllmCudaSetDevice(stageDevice);
#endif
        std::vector<Data> parts(frames.size());
        initial.clear();
#ifdef USE_CUDA
        if (decodeEmbedding.weight) {
            for (auto *frame : frames) initial.push_back(frame->work->hiddenStates);
        } else
#endif
        for (size_t i = 0; i < frames.size(); ++i) {
            Qwen4BatchView(parts[i], *stageInput, starts[i], frames[i]->work->inputIds.dims[1]);
            initial.push_back(&parts[i]);
        }
#ifdef USE_CUDA
        const bool stageIndirectVerify = useIndirectVerifyGraph && firstLayer == 0 && endLayer == block_cnt;
        auto materializeRecurrent = [&](ForwardWorkspace &f) {
            auto *checkpoint = f.verificationCapture ? f.verificationCapture->runtimeCheckpoint : nullptr;
            if (checkpoint && checkpoint->deferredRecurrentStorage) {
                FlushDeferredLinearCommit(*f.requestState, f.pastKeyValues);
                EnsureTargetRecurrentStorage(f.pastKeyValues, *checkpoint);
            }
        };
        if (!stageIndirectVerify)
            for (auto *frame : frames) materializeRecurrent(*frame->work);
        const size_t tieredWidths = stageIndirectVerify && kvMemConfig.enabled && nativeMtp
            ? servingCache->verifyLookahead + 1 : 0;
        auto &ownedGraph = frames.front()->work->requestState->batchState->Select(
            -1 - firstLayer, graphKey, maxBatch, servingCache.get(), shortQsa, tieredWidths);
        BatchGraph *graph = PrepareBatchGraph(ownedGraph, frames, {}, initial, firstLayer, endLayer, stageInput,
                decodeEmbedding.weight != nullptr, stageIndirectVerify)
            ? ownedGraph.get() : nullptr;
        if (dpWave && !AgreeGraph(graph != nullptr)) graph = nullptr;
        if (threadTpRank >= 0) {
            // Whole and segmented graphs issue different TP collectives. If a
            // peer cannot use the same mode, all ranks take the eager path.
            if (!ThreadTpAllTrue(graph && decodeEmbedding.weight) &&
                !ThreadTpAllTrue(graph && !decodeEmbedding.weight)) graph = nullptr;
            if (graph && !ThreadTpAllTrue(!graph->changed) && !graph->changed) graph->Reset();
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            auto &f = *frames[i]->work;
            const bool graphWillConsumeDeferred = graph && graph->indirectVerify && !independentDecode &&
                i < graph->requests.size() && graph->requests[i]->attention.verification.usedDeferredLinearCommit;
            if (!graphWillConsumeDeferred) materializeRecurrent(f);
            if (!graphWillConsumeDeferred && f.requestState && f.requestState->deferredLinearCommitted > 0) {
                FlushDeferredLinearCommit(*f.requestState, f.pastKeyValues);
            }
        }
        if (frames.front()->work->pendingMtpInput &&
            !ThreadTpAllTrue(graph && graph->indirectVerify)) resolveMtpInput();
        if (!graph) {
            decodeEmbedding.Stage(graph, hidden[0], hcCount);
            Qwen4WaitDeferredAsyncProposalEvent();
        }
        bool independentPinnedPle = false;
        DiskEmbeddingRowReader::Ticket pendingDiskPleTicket;
        bool hasPendingDiskPle = false;
        float pendingDiskPleTable[256];
        size_t pendingDiskPleBytes = 0;
        auto finishPendingDiskPle = [&](bool runDecode) {
            if (!hasPendingDiskPle) return;
            const auto &raw = pendingDiskPleTicket.values.get();
            AssertInFastLLM(raw.size() == pendingDiskPleBytes, "Qwen packed disk PLE size mismatch");
            std::memcpy(graph->rawPle.host, raw.data(), pendingDiskPleBytes);
            graph->rawPle.Submit(graph->rawPle.storage, pendingDiskPleBytes);
            if (runDecode) {
                AssertInFastLLM(FastllmCudaDecodeFp8Lookup(
                    static_cast<uint8_t *>(graph->rawPle.storage.cudaData),
                    static_cast<float *>(graph->pleEmbeddings.cudaData),
                    int(pendingDiskPleBytes), pendingDiskPleTable),
                    "Qwen packed disk PLE FP8 decode failed");
            }
            hasPendingDiskPle = false;
        };
#if !defined(USE_ROCM)
        if (graph && pleLayer >= firstLayer && pleLayer < endLayer &&
            independentDecode && threadTpRank <= 0) {
            graph->usePinnedPle = false;
            if (!frames.empty() && decodeEmbedding.weight && !pleDiskReader &&
                int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim &&
                EnsurePinnedPleContext(stageDevice)) {
                const int batch = int(frames.size());
                AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(graph->pleEmbeddings, FLOAT32,
                    {1, batch, pleEmbedDim}, stageDevice), "Qwen pinned independent PLE staging failed");
                std::vector<int32_t> hists(size_t(batch) * 2);
                for (int b = 0; b < batch; ++b) {
                    auto &f = *frames[b]->work;
                    int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                    int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                    hists[size_t(b) * 2] = p1;
                    hists[size_t(b) * 2 + 1] = p2;
                    int tok = -1;
                    bool hasTok = false;
                    if (f.hostInputTokens && !f.hostInputTokens->empty()) {
                        tok = f.hostInputTokens->front();
                        hasTok = true;
                    } else if (f.inputIds.dataDevice == CPU && f.inputIds.cpuData &&
                               f.inputIds.dataType == FLOAT32 && !f.inputIds.dims.empty()) {
                        tok = int(reinterpret_cast<const float *>(f.inputIds.cpuData)[0]);
                        hasTok = true;
                    }
                    if (hasTok) {
                        f.requestState->processedTokens.push_back(tok);
                        AdvancePLEHistory(tok, eosToken, p1, p2);
                        f.requestState->previousToken1 = p1;
                        f.requestState->previousToken2 = p2;
                    }
                }
                graph->pleHistoryUpload.Upload(graph->pleHistoryUpload.storage, hists.data(), hists.size() * sizeof(int32_t));
                graph->usePinnedPle = true;
                independentPinnedPle = true;
            }
            if (graph->usePinnedPle != graph->capturedPinnedPle) {
                if (!graph->changed) graph->Reset();
                graph->capturedPinnedPle = graph->usePinnedPle;
            }
        }
#endif
        if (graph && pleLayer >= firstLayer && pleLayer < endLayer && !independentPinnedPle &&
            !(independentDecode && threadTpRank <= 0 && (graph->ConsumeSampledPLE(frames, eosToken) ||
                (decodeEmbedding.weight && graph->PrepareCurrentPle(*this, frames))))) {
            std::vector<float> pleRows;
            if (independentDecode && threadTpRank <= 0) pleRows.reserve(size_t(rows) * pleEmbedDim);
            bool batchPinnedPle = false;
#if !defined(USE_ROCM)
            if (!independentDecode && threadTpRank <= 0) {
                    graph->usePinnedPle = false;
                bool canPinned = decodeEmbedding.weight &&
                    !pleDiskReader && int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim &&
                    EnsurePinnedPleContext(stageDevice);
                if (canPinned && frames.size() > 1) {
                    for (auto *frame : frames) {
                        const auto &f = *frame->work;
                        if (!f.hostInputTokens || int(f.hostInputTokens->size()) != f.inputIds.dims[1]) {
                            canPinned = false;
                            break;
                        }
                    }
                }
                if (canPinned) {
                    std::vector<int32_t> hists(frames.size() * 2);
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        Data &embedding = graph->requests[i]->ple;
                        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32,
                            {1, f.inputIds.dims[1], ngramHeads * ngramHeadDim}, stageDevice),
                            "Qwen batch PLE staging allocation failed");
                        int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                        int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                        hists[2 * i] = p1;
                        hists[2 * i + 1] = p2;
                        if (f.requestState->activeDeviceProposalTokens) {
                            f.requestState->deferredPinnedPleAdvance = true;
                        } else if (f.hostInputTokens && int(f.hostInputTokens->size()) == f.inputIds.dims[1]) {
                            for (int tok : *f.hostInputTokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                            f.requestState->previousToken1 = p1;
                            f.requestState->previousToken2 = p2;
                            f.requestState->processedTokens.insert(f.requestState->processedTokens.end(),
                                f.hostInputTokens->begin(), f.hostInputTokens->end());
                        }
                    }
                    if (frames.size() > 1 || graph->indirectVerify) {
                        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(
                            graph->pleEmbeddings, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                            "Qwen batch PLE combined staging allocation failed");
                    }
                    graph->pleHistoryUpload.Upload(graph->pleHistoryUpload.storage,
                        hists.data(), hists.size() * sizeof(int32_t));
                    graph->usePinnedPle = true;
                    batchPinnedPle = true;
                }
                const bool pinnedPleChanged = graph->usePinnedPle != graph->capturedPinnedPle;
                if (pinnedPleChanged) {
                    if (!graph->changed) graph->Reset();
                    graph->capturedPinnedPle = graph->usePinnedPle;
                }
                if (threadTpRank == 0 && !ThreadTpAllTrue(!pinnedPleChanged)) {
                    // Peer ranks reset in the matching branch below.
                }
            } else if (!independentDecode && threadTpRank > 0) {
                if (!ThreadTpAllTrue(true) && !graph->changed) graph->Reset();
            }
#endif
            graph->usePackedDiskPle = false;
            if (!batchPinnedPle && !independentDecode && threadTpRank <= 0 && pleDiskReader && !frames.empty() &&
                int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim) {
                const std::string pleEmbPrefix = languagePrefix + "layers." + std::to_string(pleLayer) +
                    ".ple.ple_embedding.ngram_embedding.";
                auto shardIt = weight.weight.find(pleEmbPrefix + "shard_0.weight");
                auto scaleIt = weight.weight.find(pleEmbPrefix + "weight_scale");
                bool canPackDiskPle = shardIt != weight.weight.end() && scaleIt != weight.weight.end() &&
                    shardIt->second.isDiskWeight && shardIt->second.dataType == DataType::FP8_E4M3 &&
                    pleNgramDiskWeight.isDiskWeight && pleNgramDiskWeight.dataType == DataType::FP8_E4M3 &&
                    scaleIt->second.cpuData != nullptr && size_t(rows) * size_t(pleEmbedDim) <= size_t(INT_MAX);
                for (size_t i = 0; i < frames.size() && canPackDiskPle; ++i) {
                    const auto &f = *frames[i]->work;
                    if (!f.hostInputTokens || int(f.hostInputTokens->size()) != f.inputIds.dims[1] ||
                        f.plePrefetch.values.valid()) {
                        canPackDiskPle = false;
                    }
                }
                if (canPackDiskPle) {
                    if (scaleIt->second.dataDevice != DataDevice::CPU) scaleIt->second.ToDevice(DataDevice::CPU);
                    if (scaleIt->second.dataType != DataType::FLOAT32) ToDataType(scaleIt->second, DataType::FLOAT32);
                    const float pleScaleVal = *reinterpret_cast<const float *>(scaleIt->second.cpuData);
                    static const FP8E4M3ToFP32Manager fp8Decoder;
                    for (int t = 0; t < 256; ++t) pendingDiskPleTable[t] = fp8Decoder.dict[t] * pleScaleVal;
                    std::shared_ptr<MtpRuntimeState::DiskPlePrefetchBatch> matchedPrefetch;
                    if (!frames.empty() && frames[0]->work->requestState->mtpState &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch->ticket.values.valid() &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch->requests == frames.size()) {
                        matchedPrefetch = frames[0]->work->requestState->mtpState->plePrefetchBatch;
                        for (size_t i = 0; i < frames.size(); ++i) {
                            const auto &f = *frames[i]->work;
                            const auto *mtp = f.requestState->mtpState.get();
                            const int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                            const int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                            if (!mtp || mtp->plePrefetchBatch != matchedPrefetch ||
                                mtp->plePrefetchSlot != i ||
                                mtp->plePrefetchP1 != p1 || mtp->plePrefetchP2 != p2 ||
                                mtp->plePrefetchTokens != *f.hostInputTokens) {
                                matchedPrefetch.reset();
                                break;
                            }
                        }
                    }
                    std::vector<int32_t> allDiskRows;
                    if (!matchedPrefetch) allDiskRows.reserve(size_t(rows) * ngramHeads);
                    for (auto *frame : frames) {
                        auto &f = *frame->work;
                        auto &state = *f.requestState;
                        if (state.mtpState) state.mtpState->plePrefetchBatch.reset();
                        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                        for (int token : *f.hostInputTokens) {
                            if (matchedPrefetch) AdvancePLEHistory(token, eosToken, p1, p2);
                            else AppendPLEDiskRows(token, p1, p2, allDiskRows);
                        }
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                    pendingDiskPleTicket = matchedPrefetch ? std::move(matchedPrefetch->ticket)
                                                          : pleDiskReader->ReadAsync(allDiskRows);
                    pendingDiskPleBytes = size_t(rows) * size_t(pleEmbedDim);
                    graph->rawPle.device = stageDevice;
                    graph->rawPle.ReserveHost(pendingDiskPleBytes);
                    AssertInFastLLM(
                        Qwen4PrepareDecodeGraphWorkspace(graph->rawPle.storage, INT8, {int(pendingDiskPleBytes)}, stageDevice) &&
                        Qwen4PrepareDecodeGraphWorkspace(graph->pleEmbeddings, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                        "Qwen packed disk PLE workspace allocation failed");
                    graph->usePackedDiskPle = true;
                    hasPendingDiskPle = true;
                }
            }
            if (graph->usePackedDiskPle != graph->capturedPackedDiskPle) {
                if (!graph->changed) graph->Reset();
                graph->capturedPackedDiskPle = graph->usePackedDiskPle;
            }
            if (!batchPinnedPle && !hasPendingDiskPle) for (size_t i = 0; i < frames.size(); ++i) {
                auto &f = *frames[i]->work;
                if (threadTpRank > 0) {
                    if (f.requestState->activeDeviceProposalTokens) {
                        f.requestState->deferredPinnedPleAdvance = true;
                    } else {
                        auto &history = f.requestState->processedTokens;
                        history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                    continue;
                }
                if (independentDecode) {
                    auto row = PLEEmbeddingRows(f.inputIds, *f.requestState, f.hostInputTokens, &f.plePrefetch);
                    pleRows.insert(pleRows.end(), row.begin(), row.end());
                    continue;
                }
                Data &embedding = graph->requests[i]->ple;
                AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32,
                    {1, f.inputIds.dims[1], ngramHeads * ngramHeadDim}, stageDevice),
                    "Qwen batch PLE staging allocation failed");
                bool stagedPle = false;
                if (!stagedPle && frames.size() == 1 && !pleDiskReader && f.hostInputTokens &&
                    int(f.hostInputTokens->size()) == f.inputIds.dims[1] &&
                    int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim) {
                    std::vector<std::array<int, 3>> keys;
                    keys.reserve(f.hostInputTokens->size());
                    int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                    int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                    for (int tok : *f.hostInputTokens) {
                        keys.push_back({tok, p1, p2});
                        AdvancePLEHistory(tok, eosToken, p1, p2);
                    }
                    stagedPle = StagePackedPLE(keys, graph->rawPle, embedding,
                        {1, int(keys.size()), pleEmbedDim}, stageDevice, false);
                    if (stagedPle) {
                        f.requestState->previousToken1 = p1;
                        f.requestState->previousToken2 = p2;
                        f.requestState->processedTokens.insert(f.requestState->processedTokens.end(),
                            f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                }
                if (!stagedPle) {
                    PreparePLEEmbedding(*initial[i], f.inputIds, *f.requestState, embedding,
                        f.hostInputTokens, &f.plePrefetch);
                }
            }
            if (!pleRows.empty()) {
                auto &embedding = graph->pleEmbeddings;
                AssertInFastLLM(pleRows.size() == size_t(rows) * pleEmbedDim &&
                    Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                    "Qwen batch PLE embedding shape mismatch.");
                graph->pleUpload.device = stageDevice;
                graph->pleUpload.Upload(embedding, pleRows.data(), embedding.GetBytes());
            }
        }
        // A peer must not submit a graph with collectives if rank zero's disk
        // lookup failed. The packed path normally consumes its ticket at layer 1.
        if (graph && threadTpRank >= 0 && ngramDevice == "disk" &&
            pleLayer >= firstLayer && pleLayer < endLayer) {
            if (hasPendingDiskPle) pendingDiskPleTicket.values.get();
            threadTpOwner->Barrier();
        }
        if (dpWave && graph) BindDpGraphPair(*graph);
        lastGraph = graph;
#else
        constexpr bool graph = false;
#endif
        if (!graph && stageInput != &hidden[0]) {
            hidden[0].FreeSpace();
            hidden[0].CopyFrom(*stageInput);
        }
    auto captureDraftRows = [&](int layer, Data &input, bool borrow = false) {
        for (size_t i = 0; i < frames.size(); ++i) {
            auto &f = *frames[i]->work;
            if (!f.verificationCapture) continue;
            Data part;
            Qwen4BatchView(part, input, starts[i], f.inputIds.dims[1]);
            dflash->Capture(*f.requestState->mtpState->dflashSession, layer, part,
                            borrow);
        }
    };
#ifdef USE_CUDA
    const auto fusion = qwen4::DecodeFusion::Current();
    const bool stagedVerifyGraph = graph && (graph->indirectVerify || kvMemConfig.enabled) && stagedTpVerify;
    if (graph) {
#if !defined(USE_ROCM)
        const bool allowPeerBcast =
            (threadTpRank >= 0 && threadTpOwner &&
             (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
             (threadTpOwner->sharedAsyncActive || frames.front()->work->pendingMtpInput) &&
             targetMode == ExecutionMode::Gpu &&
             frames.size() == 1 && fusion.peerTransport() &&
             qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, true));
        decodeEmbedding.Stage(graph, hidden[0], hcCount, threadTpRank, allowPeerBcast);
#else
        decodeEmbedding.Stage(graph, hidden[0], hcCount);
#endif
        Qwen4WaitDeferredAsyncProposalEvent();
    }
    if (graph && graph->CanReplay()) {
        if (!stagedDecode && !resident) {
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                auto &table = weights[layer];
                if (expertSteps.Begin(graph->device, table.data(), table.size(), num_experts_per_tok)) break;
            }
        }
        if (graph->HasSplitPleGraph() && hasPendingDiskPle) {
            AssertInFastLLM(FastllmCudaGraphLaunch(graph->residentExec),
                "Qwen cross-request target graph part0 replay failed");
            finishPendingDiskPle(false);
            AssertInFastLLM(FastllmCudaGraphLaunch(graph->residentExecPart1),
                "Qwen cross-request target graph part1 replay failed");
        } else {
            finishPendingDiskPle(true);
            AssertInFastLLM(graph->Replay(), "Qwen cross-request target graph replay failed");
        }
    } else
#endif
    {
#ifdef USE_CUDA
    bool doPrecomputeDFlash = false;
    bool doTp4DFlashFc = false;
    if (graph) {
        graph->dflashPreValid = false;
        graph->dflashPreRows = 0;
        const bool preAllowedRank = (threadTpRank < 0) || (threadTpRank == 0);
        bool allVerifyWithDFlash = preAllowedRank && (decodeEmbedding.weight || stagedVerifyGraph) && dflash &&
            !frames.empty() && firstLayer == 0 && endLayer == block_cnt &&
            rows >= 1 && rows <= (threadTpRank < 0 && frames.size() == 1 ? 8 : 64);
        for (size_t i = 0; i < frames.size() && allVerifyWithDFlash; ++i) {
            const auto *w = frames[i]->work.get();
            if (!w->verificationCapture || !w->requestState || !w->requestState->mtpState ||
                !w->requestState->mtpState->dflashSession) {
                allVerifyWithDFlash = false;
            }
        }
        if (allVerifyWithDFlash) {
            dflash->EnsureBound(*this, graph->device);
            doPrecomputeDFlash = dflash->PreparePrecomputeScratch(
                graph->device, rows,
                graph->dflashPreComb, graph->dflashPreProj, graph->dflashPreProjBf16,
                graph->dflashPreCtx, graph->dflashPreHalf, graph->dflashPreAllKvFp16,
                graph->dflashPreAllKv);
        }
        if (threadTpOwner && (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
            fusion.peerTransport() &&
            firstLayer == 0 && endLayer == block_cnt) {
            bool localOk = (rows == 8 && !frames.empty() && !Qwen4TensorDumpDirectory());
            if (threadTpRank == 0) {
                localOk = localOk && doPrecomputeDFlash && dflash &&
                    !dflash->Captures(0) && (pleLayer < 0 || !dflash->Captures(pleLayer)) &&
                    dflash->PrepareSm70Tp4Fc(graph->device);
                threadTpOwner->votes[0] = localOk ? 1 : 0;
            }
            threadTpOwner->Barrier();
            doTp4DFlashFc = localOk && (threadTpOwner->votes[0] != 0);
            threadTpOwner->Barrier();
        }
        const bool verifyingBatch = std::any_of(frames.begin(), frames.end(),
            [](const ForwardState *frame) { return frame->work->verificationCapture != nullptr; });
        int graphMinWarmups = 1;
        if (verifyingBatch && !graph->indirectVerify) {
            size_t peak = peakVerifyBatch.load(std::memory_order_relaxed);
            while (peak < frames.size() && !peakVerifyBatch.compare_exchange_weak(
                    peak, frames.size(), std::memory_order_relaxed)) {}
            if (frames.size() < peak) graphMinWarmups = 12;
        }
        graph->Begin(graphMinWarmups);
#ifndef USE_ROCM
        if (stagedDecode && !graph->staged) graph->staged = std::make_unique<HostNVFP4Graph>();
#endif
    }
#endif
    int current = 0;
    bool hasCarriedRead = false;
    std::vector<AttentionBatchRow> attentionRows;
    attentionRows.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        attentionRows.push_back({starts[i], f.inputIds.dims[1], f.pastKeyValues, *f.requestState,
            f.attentionMask, f.positionIds, f.qsaDeviceCompatibleMask, f.decodeReserveTokens,
            f.verificationCapture});
#ifdef USE_CUDA
        if (graph) {
            auto &row = attentionRows.back();
            auto &request = *graph->requests[i];
            row.graph = &request.attention;
            row.graphDevice = graph->device;
            row.width = request.width;
            if (row.capture) row.capture = &row.graph->verification;
        }
#endif
    }
    // DP ranks capture the same EP collective sequence inside their local target graphs.
#ifdef USE_CUDA
    const bool flatWholeGraph = graph && targetMode != ExecutionMode::Hybrid && (decodeEmbedding.weight || dpWave || stagedVerifyGraph);
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
    const int graphHeadWidth = [&]() -> int {
        if (!graph || endLayer != block_cnt || !allVerifying || Qwen4TensorDumpDirectory() ||
            !fusion.graphHead(rows, threadTpRank < 0)) return 0;
        if (threadTpOwner) {
            if (threadTpOwner->vocabSize <= 0) return 0;
            const auto range = qwen4_tp::VocabRange(
                threadTpOwner->vocabSize, int(threadTpOwner->devices.size()), threadTpRank);
            return range.second - range.first;
        }
        if (!fusion.boundedHead()) return 0;
        const auto &dims = weight["lm_head.weight"].dims;
        return dims.size() == 2 ? dims[0] : 0;
    }();
#endif
    auto runLayerRange = [&](int rangeBegin, int rangeEnd, bool runHead) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    const int tokensPerRequest = frames.empty() ? 0 : frames.front()->work->inputIds.dims[1];
    const bool uniformHistory = graph && graph->reuseLayerScratch && graph->indirectVerify &&
        threadTpRank < 0 && fusion.groupedPle(tokensPerRequest) &&
        std::all_of(frames.begin(), frames.end(), [&](const auto &frame) {
            return frame->work->inputIds.dims[1] == tokensPerRequest;
        });
    int pleGatherRegion = 0;
    bool pleGatherPrelaunched = false;
    if (rangeBegin == 0 && pleLayer == 1 && rangeEnd > 1 && graph && flatWholeGraph &&
        threadTpRank <= 0 && !independentDecode && graph->indirectVerify && (frames.size() == 1 || uniformHistory) &&
        graph->usePinnedPle && graph->pleEmbeddings.cudaData &&
        graph->pleEmbeddings.dims == std::vector<int>({1, rows, pleEmbedDim})) {
        pleGatherRegion = FastllmCudaGraphBeginIndependentRegion();
    }
#endif
#ifdef USE_CUDA
    // With host-routed TP there is one real host boundary per layer. Capture
    // everything after it up to the next route publication in one segment.
    const bool joinSegments = graph && graph->hostTpVerify && !flatWholeGraph && attentionDpRank < 0;
#ifndef USE_ROCM
    // Put the last residual and mixer on the vocabulary branch. These small
    // kernels let the cache transfer start before a full-device head GEMV.
    const bool stageFinalMix = graph && graph->staged && runHead && rangeEnd == block_cnt &&
        rangeEnd > rangeBegin && endLayer == block_cnt && !flatWholeGraph;
    bool finalFusedMix = false;
#endif
    auto nextMixPrefix = [&](int layer) {
        return layer + 1 == block_cnt
            ? languagePrefix + "hyper_connection_mixer."
            : languagePrefix + "layers." + std::to_string(layer + 1) + ".attn_hyper_connection.";
    };
    auto graphTail = [&](int layer, bool deferMoeReduce, bool fuseLocalMoeTailHyperMix) {
        auto *scratch = &graph->LayerScratch(layer);
        auto &next = scratch->afterAttention;
        auto &mlpOutput = scratch->output;
        auto &mlpInjection = scratch->injection;
        const bool joinInMixer = fuseLocalMoeTailHyperMix && !scratch->moe.result.sharedOutput.dims.empty();
        if (attentionDpRank < 0 && !joinInMixer) graph->Join(*scratch);
        if (threadTpRank >= 0 && attentionDpRank < 0 && !flatWholeGraph) ThreadTpAllReduce(mlpOutput);
        if (layer + 1 == pleLayer || (layer + 1 == endLayer && endLayer < block_cnt)) {
            HyperCombine(next, mlpOutput, mlpInjection, scratch->residual);
            return;
        }
        const bool isFinal = layer + 1 == block_cnt;
        const std::string prefix = nextMixPrefix(layer);
#if !defined(USE_ROCM)
        const int hyperMixDev = graph->device;
        const bool w2Prepushed = qwen4::ConsumeExpertDownPush();
        if (deferMoeReduce || fuseLocalMoeTailHyperMix) {
            if (qwen4::TryFusedDecodeHyperMix(
                    next, &mlpOutput, nullptr, &mlpInjection,
                    weight[prefix + "hc_norm.weight"],
                    weight[prefix + "input_mix_weight_down.weight"],
                    weight[prefix + "input_mix_weight_up.weight"],
                    isFinal ? nullptr : &weight[prefix + "block_inject_weight.weight"],
                    &scratch->residual, graph->layers[layer].readInput,
                    isFinal ? nullptr : &graph->layers[layer].readInjection,
                    isFinal ? FLOAT32 : dataType, hcCount, rms_norm_eps, hyperMixDev,
                    deferMoeReduce, deferMoeReduce && w2Prepushed,
                    joinInMixer ? &scratch->moe.result.sharedOutput : nullptr)) {
                return;
            }
            if (joinInMixer) graph->Join(*scratch);
            if (deferMoeReduce) ThreadTpAllReduce(mlpOutput);
        }
#endif
        HyperRead(next, prefix, graph->layers[layer].readInput,
                  isFinal ? nullptr : &graph->layers[layer].readInjection,
                  &mlpOutput, &mlpInjection, &scratch->residual, isFinal ? FLOAT32 : dataType);
    };
#endif
    for (int layer = rangeBegin; layer < rangeEnd; ++layer) {
        ApplyDeviceMap(deviceMap, layer + 1, block_cnt);
        Data localInput, localInjection, localOutput, fusedMlpInput;
        bool fusedAttnHyperMix = false;
#ifdef USE_CUDA
        auto *scratch = graph ? &graph->LayerScratch(layer) : nullptr;
        auto &residual = graph ? (layer > firstLayer ? graph->LayerScratch(layer-1).residual : graph->hidden) : hidden[current];
        auto &next = scratch ? scratch->afterAttention : hidden[1-current];
        auto &mlpInput = scratch ? scratch->input : localInput;
        auto &mlpInjection = scratch ? scratch->injection : localInjection;
        auto &mlpOutput = scratch ? scratch->output : localOutput;
#ifndef USE_ROCM
        auto *const localExperts = flatWholeGraph && threadTpRank < 0 && attentionDpRank < 0
            ? (resident ? resident->layers[layer] : targetMoePlans[layer].weights) : nullptr;
        // A segmented hybrid graph may replay the attention subgraph but
        // still need to decide how to consume the output of the expert stage.
        const int hyperMixDev = graph ? graph->device
            : (residual.dataDeviceIds.empty() ? FastllmCudaGetDevice() : residual.dataDeviceIds.front());
        auto canLocalMix = [&] {
            return qwen4::CanFuseDecodeHyperMix(hyperMixDev, dataType, rows, hcCount, embed_dim,
                                              hcLowRank, false, localExperts);
        };
        auto canPeerMix = [&] {
            return threadTpRank >= 0 && threadTpOwner && targetMode == ExecutionMode::Gpu &&
                qwen4::CanFuseDecodeHyperMix(hyperMixDev, dataType, rows, hcCount, embed_dim, hcLowRank, true);
        };
#endif
#else
        auto &residual = hidden[current]; auto &next = hidden[1-current];
        auto &mlpInput = localInput; auto &mlpInjection = localInjection; auto &mlpOutput = localOutput;
#endif
        auto dense = [&] {
#ifdef USE_CUDA
        if (joinSegments && layer > rangeBegin) graphTail(layer - 1, false, false);
        if (layer == firstLayer && graph && !flatWholeGraph && decodeEmbedding.weight)
            AssertInFastLLM(qwen4::RepeatDecodeEmbedding(graph->tokenUpload.storage,
                *decodeEmbedding.weight, graph->hidden, hcCount), "Qwen graph embedding failed");
#endif
        bool shardedPleDone = false;
        bool peerMixAfterPle = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (layer == pleLayer && pleGatherRegion) {
            auto &f0 = *frames[0]->work;
            FastllmCudaGraphMarkParallelFirstDone(pleGatherRegion);
            FastllmCudaGraphMarkParallelSecondBegin(pleGatherRegion);
            AssertInFastLLM(FastllmCudaQwen4GatherPinnedPle(
                pinnedPleCtx,
                static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[0],
                static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData),
                static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[0]) * pleEmbedDim,
                f0.inputIds.dims[1], int(frames.size())),
                "Qwen batched pinned GPU PLE gather failed");
            FastllmCudaGraphMarkParallelJoin(pleGatherRegion);
            pleGatherRegion = 0;
            pleGatherPrelaunched = true;
        }
#endif
        if (layer == pleLayer) {
            bool grouped = false;
#ifdef USE_CUDA
#if !defined(USE_ROCM)
            if (threadTpRank <= 0 && independentDecode && graph && graph->usePinnedPle) {
                AssertInFastLLM(FastllmCudaQwen4GatherPinnedPleIndependent(
                    pinnedPleCtx, graph->tokenUpload.storage.cudaData,
                    graph->pleHistoryUpload.storage.cudaData,
                    graph->pleEmbeddings.cudaData, int(frames.size())),
                    "Qwen pinned GPU PLE gather failed");
            }
#endif
            if (graph) graph->pleHistoryInPlace = false;
            if (threadTpRank <= 0 && independentDecode && graph) {
                std::vector<const Data *> states;
                states.reserve(frames.size());
                for (size_t i = 0; i < frames.size(); ++i) {
                    if (graph->indirectVerify) {
                        states.push_back(&graph->requests[i]->pleConvHistoryIn);
                    } else {
                        auto &state = *frames[i]->work->requestState;
                        const int slot = state.pleConvHistoryIndex;
                        states.push_back(slot == 0 || slot == 1 ? state.pleConvHistoryTensors[slot].get() : nullptr);
                    }
                }
                const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                auto &conv = weight[prefix + "conv1d.weight"];
                grouped = qwen4::TryBatchPle(residual, weight[prefix + "key_proj.weight"],
                    weight[prefix + "value_proj.weight"], conv, weight[prefix + "norm_conv.weight"], states,
                    pleEmbedDim, hcCount, pleConvKernel, ngramSize, rms_norm_eps,
                    [&](Data &key, Data &query, Data &value) {
                        ProjectPLEInputs(prefix, graph->pleEmbeddings, residual, key, query, value);
                    });
                graph->pleHistoryInPlace = grouped;
            }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
            auto projectPle = [&](const std::string &prefix, Data &embedding, Data &key, Data &value) {
                Data *weights[] = {&weight[prefix + "key_proj.weight"], &weight[prefix + "value_proj.weight"]};
                Data *outputs[] = {&key, &value};
                if (!qwen4::TryFusedDecodeProjections(embedding, weights, outputs, 2)) {
                    Linear(embedding, *weights[0], Data(), key);
                    Linear(embedding, *weights[1], Data(), value);
                }
            };
            if (!grouped && graph && !independentDecode && graph->indirectVerify &&
                frames.size() == 1 && threadTpRank >= 0 && threadTpOwner && targetMode == ExecutionMode::Gpu &&
                fusion.shardedPle(dataType, rows, hcCount, pleConvKernel, ngramSize, pleEmbedDim)) {
                const std::string plePrefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                Data &kpW = weight[plePrefix + "key_proj.weight"];
                Data &vpW = weight[plePrefix + "value_proj.weight"];
                const auto plan = qwen4::SelectPleSharding(kpW, vpW, residual, graph->device, rows, pleEmbedDim);
                bool localOk = plan != qwen4::PleSharding::None &&
                    qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, true);
                Data *source = nullptr;
                if (localOk && threadTpRank == 0) {
                    if (graph->usePinnedPle || graph->usePackedDiskPle) source = &graph->pleEmbeddings;
                    else if (plan == qwen4::PleSharding::Direct) source = &graph->requests[0]->ple;
                    localOk = (source && source->cudaData && source->dataType == FLOAT32 &&
                        source->dims == std::vector<int>({1, rows, pleEmbedDim}) &&
                        graph->requests[0]->pleConvHistoryIn.cudaData &&
                        graph->requests[0]->pleConvHistoryOut.cudaData);
                }
                if (ThreadTpAllTrue(localOk)) {
                    if (threadTpRank == 0) {
                        auto &f0 = *frames[0]->work;
                        if (graph->usePinnedPle && !pleGatherPrelaunched) {
                            AssertInFastLLM(FastllmCudaQwen4GatherPinnedPle(
                                pinnedPleCtx,
                                static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[0],
                                static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData),
                                static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[0]) * pleEmbedDim,
                                f0.inputIds.dims[1]),
                                "Qwen batched pinned GPU PLE gather failed");
                        }
                        auto *cap0 = f0.verificationCapture ? &graph->requests[0]->attention.verification : nullptr;
                        if (cap0) cap0->pleInput.CopyFrom(residual);
                        Data &convW = weight[plePrefix + "conv1d.weight"];
                        if (convW.dataType != FLOAT32) {
                            convW.ToDevice(DataDevice::CPU);
                            ToDataType(convW, FLOAT32);
                        }
                        convW.ToDevice(CUDA, residual.dataDeviceIds);
                        Data &nkW = weight[plePrefix + "norm_key.weight"];
                        Data &nqW = weight[plePrefix + "norm_query.weight"];
                        Data &ncW = weight[plePrefix + "norm_conv.weight"];
                        nkW.ToDevice(CUDA, residual.dataDeviceIds);
                        nqW.ToDevice(CUDA, residual.dataDeviceIds);
                        ncW.ToDevice(CUDA, residual.dataDeviceIds);
                        Data preKey, preVal;
                        AssertInFastLLM(qwen4::TryShardedPle(
                            source, kpW, vpW, residual,
                            &preKey, &preVal, &nkW, &nqW, &ncW, &convW,
                            &graph->requests[0]->pleConvHistoryIn,
                            &graph->requests[0]->pleConvHistoryOut,
                            cap0 ? &cap0->pleNormalized : nullptr,
                            hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device),
                            "Qwen sharded PLE rank 0 failed");
                    } else {
                        AssertInFastLLM(qwen4::TryShardedPle(
                            nullptr, kpW, vpW, residual,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr,
                            hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device),
                            "Qwen sharded PLE peer rank failed");
                    }
                    grouped = true;
                    shardedPleDone = true;
                    peerMixAfterPle = plan == qwen4::PleSharding::Staged;
                }
            }
            if (threadTpRank <= 0 && !grouped && graph && !independentDecode &&
                ((graph->usePinnedPle && (frames.size() > 1 || graph->indirectVerify)) || graph->usePackedDiskPle) &&
                graph->pleEmbeddings.cudaData &&
                graph->pleEmbeddings.dims == std::vector<int>({1, rows, pleEmbedDim})) {
                if (graph->usePinnedPle && !pleGatherPrelaunched) {
                    const size_t lanes = uniformHistory ? frames.size() : 1;
                    for (size_t i = 0; i < frames.size(); i += lanes) {
                        auto &f = *frames[i]->work;
                        AssertInFastLLM(FastllmCudaQwen4GatherPinnedPle(
                            pinnedPleCtx,
                            static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[i],
                            static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData) + 2 * i,
                            static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[i]) * pleEmbedDim,
                            f.inputIds.dims[1], int(lanes)),
                            "Qwen batched pinned GPU PLE gather failed");
                    }
                }
                const std::string plePrefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                bool ranGroupedPle = false;
                Data preKey, preVal;
                bool hasPreProj = false;
                if ((frames.size() == 1 || uniformHistory) && graph->indirectVerify && fusion.groupedPleTail(dataType)) {
                    auto *cap0 = frames[0]->work->verificationCapture ? &graph->requests[0]->attention.verification : nullptr;
                    if (frames.size() > 1) graph->fusedPleInput.CopyFrom(residual);
                    else if (cap0) cap0->pleInput.CopyFrom(residual);
                    Data &convW = weight[plePrefix + "conv1d.weight"];
                    if (convW.dataType != FLOAT32) {
                        convW.ToDevice(DataDevice::CPU);
                        ToDataType(convW, FLOAT32);
                    }
                    convW.ToDevice(CUDA, residual.dataDeviceIds);
                    Data &nkW = weight[plePrefix + "norm_key.weight"];
                    Data &nqW = weight[plePrefix + "norm_query.weight"];
                    Data &ncW = weight[plePrefix + "norm_conv.weight"];
                    nkW.ToDevice(CUDA, residual.dataDeviceIds);
                    nqW.ToDevice(CUDA, residual.dataDeviceIds);
                    ncW.ToDevice(CUDA, residual.dataDeviceIds);
                    projectPle(plePrefix, graph->pleEmbeddings, preKey, preVal);
                    hasPreProj = true;
                    if (qwen4::TryFusedPleTail(
                            preKey, residual, preVal,
                            nkW, nqW, ncW, convW,
                            graph->requests[0]->pleConvHistoryIn,
                            graph->requests[0]->pleConvHistoryOut,
                            frames.size() > 1 ? &graph->fusedPleNorm : (cap0 ? &cap0->pleNormalized : nullptr),
                            nullptr, hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device, int(frames.size()))) {
                        if (frames.size() > 1) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &capture = graph->requests[i]->attention.verification;
                                Qwen4BatchView(capture.pleInput, graph->fusedPleInput, starts[i], tokensPerRequest);
                                Qwen4BatchView(capture.pleNormalized, graph->fusedPleNorm, starts[i], tokensPerRequest);
                            }
                        }
                        ranGroupedPle = true;
                        grouped = true;
                    }
                }
                if (!ranGroupedPle) {
                Data allKey, allQuery, allVal;
                if (hasPreProj) {
                    allVal.FakeFrom(preVal, 0);
                    allVal.Resize(preVal.dims);
                    GroupedRMSNorm(preKey, weight[plePrefix + "norm_key.weight"], allKey);
                    GroupedRMSNorm(residual, weight[plePrefix + "norm_query.weight"], allQuery);
                } else {
                    ProjectPLEInputs(plePrefix, graph->pleEmbeddings, residual, allKey, allQuery, allVal);
                }
                ToDataType(allQuery, allKey.dataType);
                ToDataType(allVal, allKey.dataType);
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    const int n = f.inputIds.dims[1];
                    Data part, kPart, qPart, vPart, ple;
                    Qwen4BatchView(part, residual, starts[i], n);
                    Qwen4BatchView(kPart, allKey, starts[i], n);
                    Qwen4BatchView(qPart, allQuery, starts[i], n);
                    Qwen4BatchView(vPart, allVal, starts[i], n);
                    auto *capture = f.verificationCapture ? &graph->requests[i]->attention.verification : nullptr;
                    if (capture) capture->pleInput.CopyFrom(part);
                    RunPLEFromProjected(kPart, qPart, vPart, part, *f.requestState, ple,
                        capture ? &capture->pleNormalized : nullptr, true,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryIn : nullptr,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryOut : nullptr);
                    AddTo(part, ple);
                }
                grouped = true;
                }
            }
#endif
            if (threadTpRank <= 0 && !grouped) for (size_t i = 0; i < frames.size(); ++i) {
                auto &f = *frames[i]->work;
                Data part, ple;
                Qwen4BatchView(part, residual, starts[i], f.inputIds.dims[1]);
#ifdef USE_CUDA
                auto *capture = graph && f.verificationCapture
                    ? &graph->requests[i]->attention.verification : f.verificationCapture;
                if (capture) capture->pleInput.CopyFrom(part);
                if (graph) {
                    Data row;
                    if (independentDecode) {
                        Qwen4BatchView(row, graph->pleEmbeddings, starts[i], 1);
                    }
#if !defined(USE_ROCM)
                    else if (graph->usePinnedPle) {
                        AssertInFastLLM(FastllmCudaQwen4GatherPinnedPle(
                            pinnedPleCtx,
                            static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[i],
                            static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData) + 2 * i,
                            graph->requests[i]->ple.cudaData, f.inputIds.dims[1]),
                            "Qwen pinned GPU PLE gather failed");
                    }
#endif
                    bool ranFusedPle = false;
#if !defined(USE_ROCM)
                    if (!independentDecode && graph->indirectVerify && fusion.pleTail()) {
                        const std::string plePrefix = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
                        Data &convW = weight[plePrefix + "conv1d.weight"];
                        if (convW.dataType != FLOAT32) {
                            convW.ToDevice(DataDevice::CPU);
                            ToDataType(convW, FLOAT32);
                        }
                        convW.ToDevice(CUDA, part.dataDeviceIds);
                        Data pleKey, pleVal;
                        projectPle(plePrefix, graph->requests[i]->ple, pleKey, pleVal);
                        if (qwen4::TryFusedPleTail(
                                pleKey, part, pleVal,
                                weight[plePrefix + "norm_key.weight"],
                                weight[plePrefix + "norm_query.weight"],
                                weight[plePrefix + "norm_conv.weight"],
                                convW,
                                graph->requests[i]->pleConvHistoryIn,
                                graph->requests[i]->pleConvHistoryOut,
                                capture ? &capture->pleNormalized : nullptr,
                                nullptr, hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device)) {
                            ranFusedPle = true;
                        }
                    }
#endif
                    if (ranFusedPle) continue;
                    RunPLEProjection(independentDecode ? row : graph->requests[i]->ple, part, *f.requestState, ple,
                        capture ? &capture->pleNormalized : nullptr, true,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryIn : nullptr,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryOut : nullptr);
                }
                else
#else
                auto *capture = f.verificationCapture;
                if (capture) capture->pleInput.CopyFrom(part);
#endif
                RunPLE(part, f.inputIds, *f.requestState, ple, f.hostInputTokens,
                    &f.plePrefetch, capture ? &capture->pleNormalized : nullptr);
                AddTo(part, ple);
            }
#ifdef USE_CUDA
            if (threadTpRank >= 0 && !shardedPleDone) {
                if (!graph && threadTpRank > 0) for (auto *frame : frames) {
                    auto &f = *frame->work;
                    auto &history = f.requestState->processedTokens;
                    history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
                }
                FastllmNcclBroadcast(residual.cudaData, residual.Count(0), residual.dataType,
                    threadTpOwner->devices.front(), threadTpOwner->devices[threadTpRank]);
            }
#endif
            hasCarriedRead = false;
        }
        const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".";
        const std::string attn = prefix + "attn_hyper_connection.";
        const std::string mlp = prefix + "mlp_hyper_connection.";
        Data attentionInput, injection, attentionOutput;
        auto borrow = [](Data &out, Data &in) {out.FakeFrom(in,0);out.Resize(in.dims);};
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool canReadMix = fusion.hyperRead(rows, graph && graph->indirectVerify &&
            allVerifying && threadTpRank < 0) && canLocalMix();
        const bool peerMix = canPeerMix();
#endif
#ifdef USE_CUDA
        if (graph && layer > firstLayer && layer != pleLayer) {
            borrow(attentionInput, graph->layers[layer-1].readInput);
            borrow(injection, graph->layers[layer-1].readInjection);
        } else
#endif
        if (hasCarriedRead) {
            borrow(attentionInput,carriedInput); borrow(injection,carriedInjection);
        } else {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!canReadMix || !qwen4::TryFusedDecodeHyperMix(
                    residual, nullptr, nullptr, nullptr,
                    weight[attn + "hc_norm.weight"],
                    weight[attn + "input_mix_weight_down.weight"],
                    weight[attn + "input_mix_weight_up.weight"],
                    &weight[attn + "block_inject_weight.weight"],
                    nullptr, attentionInput, &injection, dataType, hcCount, rms_norm_eps, hyperMixDev,
                    peerMix && (layer != pleLayer || peerMixAfterPle)))
#endif
            HyperRead(residual,attn,attentionInput,&injection,nullptr,nullptr,nullptr,dataType);
        }
        if (dflash && dflash->Captures(layer)) {
#ifdef USE_CUDA
            if (graph) {
                if (layer == firstLayer || layer == pleLayer)
                    graph->layers[layer].dflashBoundaryInput.CopyFrom(attentionInput);
            } else
#endif
                captureDraftRows(layer, attentionInput);
        }
        hasCarriedRead = false;
        Data deferredAttnCore;
        const bool isLinear = IsLinearAttentionLayer(layer);
        Data &attnOutProjW = weight[prefix + (isLinear ? "linear_attn.out_proj.weight" : "self_attn.o_proj.weight")];
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool tryDeferAttnProj = (peerMix || (threadTpRank < 0 && canReadMix)) &&
            fusion.deferAttention(attnOutProjW.dataType, rows, threadTpRank < 0) &&
            (!isLinear || !GdnOutputUsesTiledLayout(attnOutProjW));
#else
        constexpr bool tryDeferAttnProj = false;
#endif
        if (isLinear) {
#ifdef USE_CUDA
            RunBatchGdn(layer, attentionInput, attentionRows, independentDecode, attentionOutput,
                graph ? graph->ConvSpecDevice(layer) : nullptr,
                graph ? graph->GdnSpecDevice(layer) : nullptr,
                tryDeferAttnProj ? &deferredAttnCore : nullptr);
#else
            RunBatchGdn(layer, attentionInput, attentionRows, independentDecode, attentionOutput);
#endif
        } else {
            Data *pagedMeta = nullptr;
#ifdef USE_CUDA
            if (graph) pagedMeta = &graph->layers[layer].pagedQsaMeta;
            RunBatchQsa(layer, attentionInput, attentionRows, pagedMeta, attentionOutput,
                graph ? graph->QsaPackDevice(layer) : nullptr,
                graph ? graph->QsaMaxCap(layer) : 0,
                tryDeferAttnProj ? &deferredAttnCore : nullptr);
#else
            RunBatchQsa(layer, attentionInput, attentionRows, pagedMeta, attentionOutput);
#endif
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        fusedAttnHyperMix = false;
        if (tryDeferAttnProj && deferredAttnCore.cudaData) {
            DataType mlpHyperMixOutType = FLOAT32;
            if (graph && flatWholeGraph && targetMode == ExecutionMode::Gpu) {
                const auto &shared = weight[targetMoePlans[layer].mlpPrefix + "shared_expert.gateup_proj.weight"];
                mlpHyperMixOutType = qwen4::SelectMoeInput(localExperts, shared.dataType, dataType, embed_dim,
                                                          rows, allVerifying, hyperMixDev);
            }
            Data &hyperMixMixedDst = mlpHyperMixOutType == FLOAT32 ? mlpInput : fusedMlpInput;
            fusedAttnHyperMix = qwen4::TryFusedDecodeHyperMix(
                residual, &deferredAttnCore, &attnOutProjW, &injection,
                weight[mlp + "hc_norm.weight"],
                weight[mlp + "input_mix_weight_down.weight"],
                weight[mlp + "input_mix_weight_up.weight"],
                &weight[mlp + "block_inject_weight.weight"],
                &next, hyperMixMixedDst, &mlpInjection, mlpHyperMixOutType, hcCount, rms_norm_eps, hyperMixDev,
                peerMix);
            if (!fusedAttnHyperMix) {
                Linear(deferredAttnCore, attnOutProjW, Data(), attentionOutput);
                if (threadTpRank >= 0) ThreadTpAllReduce(attentionOutput);
            }
        }
        if (!fusedAttnHyperMix)
#endif
        HyperRead(residual,mlp,mlpInput,&mlpInjection,&attentionOutput,&injection,&next);
#ifdef USE_CUDA
        if (graph && attentionDpRank < 0) graph->Route(*this, targetMoePlans[layer], *scratch);
#endif
        };
#ifdef USE_CUDA
        if (graph && !flatWholeGraph) graph->Dense(layer*3, dense); else
#endif
        dense();
        current = 1 - current;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (targetMode == ExecutionMode::Hybrid && !(graph && graph->staged) && mlpInput.dataDevice == CUDA)
            expertSteps.Begin(FastllmCudaGetDevice(), weights[layer].data(),
                weights[layer].size(), num_experts_per_tok);
#endif
        // One route and expert invocation for every request segment. Cache
        // admission, dynamic routing and NUMA small-batch dispatch see all rows.
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool carryMix = graph && attentionDpRank < 0 && layer + 1 != pleLayer &&
            !(layer + 1 == endLayer && endLayer < block_cnt);
        const bool deferMoeReduce = carryMix && flatWholeGraph && canPeerMix() &&
            (!nativeMtp || fusion.deferMtpMoeReduce(weight[nextMixPrefix(layer) + "input_mix_weight_down.weight"].dataType));
        const bool fuseLocalMoeTailHyperMix = carryMix && threadTpRank < 0 &&
            (flatWholeGraph || stagedDecode || (localHybridVerify && graph->indirectVerify)) && canLocalMix();
#else
        constexpr bool deferMoeReduce = false;
        constexpr bool fuseLocalMoeTailHyperMix = false;
#endif
#ifdef USE_CUDA
        if (graph && attentionDpRank >= 0) {
            // Reduce-scatter can swap its output allocation. The residual reads a stable address.
            Data reduced;
            RunDpExperts(layer, &mlpInput, reduced);
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(mlpOutput, reduced.dataType, reduced.dims, graph->device) &&
                FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(mlpOutput.cudaData, reduced.cudaData, reduced.GetBytes()),
                "Qwen4 DP graph could not publish expert output.");
        } else if (graph && flatWholeGraph) {
#if !defined(USE_ROCM)
            if (deferMoeReduce) qwen4::ArmExpertDownPush(true);
#endif
            Data &moeIn = (fusedAttnHyperMix && fusedMlpInput.cudaData) ? fusedMlpInput : mlpInput;
            RunMoE(targetMoePlans[layer], moeIn, mlpOutput, !(deferMoeReduce || fuseLocalMoeTailHyperMix));
        } else if (graph) graph->Experts(*this, layer*3+1, targetMoePlans[layer], *scratch,
            frames.front()->work->requestState->batchState->experts[layer]); else
#endif
        RunMoE(layer, mlpInput, mlpOutput, true, nullptr, nullptr, {},
            &frames.front()->work->requestState->batchState->experts[layer]);
        auto tail = [&] {
#ifdef USE_CUDA
        if (graph) {
            graphTail(layer, deferMoeReduce, fuseLocalMoeTailHyperMix);
            return;
        }
#endif
        if (layer + 1 == block_cnt) {
            HyperRead(hidden[current],languagePrefix+"hyper_connection_mixer.",finalHidden,nullptr,
                &mlpOutput,&mlpInjection,&hidden[1-current]);
        } else if (layer + 1 != pleLayer &&
            SelectDeviceFromMap(deviceMap, layer + 1, block_cnt) ==
            SelectDeviceFromMap(deviceMap, layer + 2, block_cnt)) {
            HyperRead(hidden[current],languagePrefix+"layers."+std::to_string(layer+1)+".attn_hyper_connection.",
                carriedInput,&carriedInjection,&mlpOutput,&mlpInjection,&hidden[1-current],dataType);
            hasCarriedRead = true;
        } else {
            HyperCombine(hidden[current], mlpOutput, mlpInjection, hidden[1 - current]);
        }
        };
#ifdef USE_CUDA
        if (graph && !flatWholeGraph) {
#ifndef USE_ROCM
            if (stageFinalMix && layer + 1 == block_cnt) finalFusedMix = fuseLocalMoeTailHyperMix;
            else
#endif
            if (!joinSegments || layer + 1 == rangeEnd) graph->Dense(layer*3+2, tail);
        } else
#endif
        tail();
        current = 1 - current;
    }
    auto head = [&] {
#ifdef USE_CUDA
        Data &headInput = graph ? graph->layers[block_cnt - 1].readInput : finalHidden;
        Data &output = graph ? graph->logits : logits;
        const int dflashPreRegion = (graph && doPrecomputeDFlash && fusion.separateDraftRegion())
            ? FastllmCudaGraphBeginIndependentRegion() : 0;
#else
        Data &headInput = finalHidden, &output = logits;
#endif
        bool boundedHeadDone = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (graph) {
            graph->inGraphTopKValid = false;
            graph->inGraphTopKBounded = false;
            graph->inGraphTopKCertK = 0;
            graph->inGraphTopKEventValid = false;
            if (graphHeadWidth > 0 && output.dataDevice == CUDA && output.dataType == FLOAT32 && output.cudaData && !output.dims.empty()) {
                const int width = graphHeadWidth;
                const int capacity = FastllmCudaLogitsTopKCapacity;
                const bool okIg = (width >= capacity && output.dims.back() == width &&
                                   output.Count(0) == uint64_t(rows) * width);
                const size_t igCandCount = size_t(rows) * capacity;
                const size_t igCopyBytes = igCandCount * sizeof(FastllmCudaTopKCandidate);
                auto &igSampling = graph->Sampling();
                if (okIg && igSampling.candidates.cudaData &&
                    igSampling.candidates.GetBytes() >= igCopyBytes &&
                    igSampling.pinnedHost && igSampling.pinnedBytes >= igCopyBytes) {
                    auto *igSel = static_cast<FastllmCudaTopKCandidate *>(igSampling.candidates.cudaData);
                    constexpr int kCertK = 32;
                    if (qwen4::TryBoundedExactHeadTopK(headInput, weight["lm_head.weight"], igSel,
                            rows, width, kCertK, graph->device) &&
                        FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(igSampling.pinnedHost, igSel, igCopyBytes)) {
                        graph->inGraphTopKValid = true;
                        graph->inGraphTopKBounded = true;
                        graph->inGraphTopKCertK = kCertK;
                        graph->inGraphTopKInv = 1.0f;
                        graph->inGraphTopKRows = rows;
                        graph->inGraphTopKWidth = width;
                        boundedHeadDone = true;
                        if ((doPrecomputeDFlash || doTp4DFlashFc) && graph->inGraphTopKReadyEvent &&
                            FastllmCudaEventRecordExternalCurrentThread(graph->inGraphTopKReadyEvent)) {
                            graph->inGraphTopKEventValid = true;
                        }
                    }
                }
            }
        }
#endif
        if (!boundedHeadDone) {
            const auto headType = weight["lm_head.weight"].dataType;
            if (headInput.dataType == FLOAT32 &&
                (headType == FLOAT16 || headType == BFLOAT16 || (allVerifying && headType == FP8_E4M3))) {
                ProjectTargetLogits(headInput, output, allVerifying);
            } else {
                Data projected;
                Linear(headInput, weight["lm_head.weight"], Data(), projected);
                ToDataType(projected, output, FLOAT32);
            }
        }
#ifdef USE_CUDA
        if (graph && !boundedHeadDone) {
            graph->inGraphTopKValid = false;
            graph->inGraphTopKEventValid = false;
            if (fusion.peerTopK(rows) && threadTpOwner && threadTpOwner->vocabSize > 0 &&
                allVerifying && !Qwen4TensorDumpDirectory() &&
                output.dataDevice == CUDA && output.dataType == FLOAT32 && output.cudaData && !output.dims.empty()) {
                const int worldSize = int(threadTpOwner->devices.size());
                const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize, worldSize, threadTpRank);
                const int width = range.second - range.first;
                const int capacity = FastllmCudaLogitsTopKCapacity;
                const bool okIg = (width >= capacity && output.dims.back() == width &&
                                   output.Count(0) == uint64_t(rows) * width);
                const size_t igScratchBytes = okIg ? FastllmCudaLogitsTopKWorkspaceBytes(rows, width) : 0;
                const size_t igCandCount = size_t(rows) * capacity;
                const size_t igCopyBytes = igCandCount * sizeof(FastllmCudaTopKCandidate);
                auto &igSampling = graph->Sampling();
                if (okIg && igScratchBytes > 0 && igSampling.scratch.cudaData &&
                    igSampling.scratch.GetBytes() >= igScratchBytes &&
                    igSampling.candidates.cudaData &&
                    igSampling.candidates.GetBytes() >= igCopyBytes &&
                    igSampling.pinnedHost && igSampling.pinnedBytes >= igCopyBytes) {
                    std::vector<FastllmCudaTopKRow> igRows(rows);
                    for (int r = 0; r < rows; ++r) {
                        igRows[r] = {static_cast<const float *>(output.cudaData) + size_t(r) * width, 1.0f};
                    }
                    auto *igSel = static_cast<FastllmCudaTopKCandidate *>(igSampling.candidates.cudaData);
                    if (FastllmCudaLogitsTopK(igRows.data(), rows, width, igSel,
                            igSampling.scratch.cudaData, igScratchBytes) &&
                        FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(igSampling.pinnedHost, igSel, igCopyBytes)) {
                        graph->inGraphTopKValid = true;
                        graph->inGraphTopKInv = 1.0f;
                        graph->inGraphTopKRows = rows;
                        graph->inGraphTopKWidth = width;
                        if ((doPrecomputeDFlash || doTp4DFlashFc) && graph->inGraphTopKReadyEvent &&
                            FastllmCudaEventRecordExternalCurrentThread(graph->inGraphTopKReadyEvent)) {
                            graph->inGraphTopKEventValid = true;
                        }
                    }
                }
            }
        }
        if (graph && doPrecomputeDFlash) {
            if (dflashPreRegion) {
                FastllmCudaGraphMarkParallelFirstDone(dflashPreRegion);
                FastllmCudaGraphMarkParallelSecondBegin(dflashPreRegion);
            }
            std::vector<Data> preFeatures;
            preFeatures.reserve(16);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!dflash->Captures(layer)) continue;
                Data &src = (layer == firstLayer || layer == pleLayer)
                    ? graph->layers[layer].dflashBoundaryInput
                    : graph->layers[layer - 1].readInput;
                preFeatures.emplace_back();
                Qwen4BatchView(preFeatures.back(), src, starts[0], rows);
            }
            const bool preOk = dflash->PrecomputeAllKv(
                graph->device, rows, preFeatures,
                graph->dflashPreComb, graph->dflashPreProj, graph->dflashPreProjBf16,
                graph->dflashPreCtx, graph->dflashPreHalf, graph->dflashPreAllKvFp16,
                graph->dflashPreAllKv, doTp4DFlashFc);
            if (dflashPreRegion) {
                FastllmCudaGraphMarkParallelJoin(dflashPreRegion);
            }
            if (preOk) {
                graph->dflashPreValid = true;
                graph->dflashPreRows = rows;
            }
        }
#ifndef USE_ROCM
        else if (graph && doTp4DFlashFc && threadTpRank > 0 && threadTpOwner && threadTpOwner->ranks[0]->dflash) {
            auto *rootDflash = threadTpOwner->ranks[0]->dflash.get();
            std::vector<Data> preFeatures;
            preFeatures.reserve(16);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!rootDflash->Captures(layer)) continue;
                Data &src = graph->layers[layer - 1].readInput;
                preFeatures.emplace_back();
                Qwen4BatchView(preFeatures.back(), src, starts[0], rows);
            }
            AssertInFastLLM(qwen4::TryDraftFcPeerShard(graph->device, rows, preFeatures,
                                                        rootDflash->sm70FcPeerShards[graph->device]),
                            "Qwen DFlash FC peer shard failed");
        }
#endif
#endif
    };
#ifdef USE_CUDA
    if (graph && !flatWholeGraph) {
        if (runHead && endLayer == block_cnt) graph->Dense(block_cnt*3, [&] {
#ifndef USE_ROCM
            if (graph->staged) return graph->staged->OverlapCacheUpdate([&] {
                if (stageFinalMix) graphTail(block_cnt-1, false, finalFusedMix);
                head();
            });
#endif
            head();
        });
    } else
#endif
    if (runHead && endLayer == block_cnt) head();
    };
#ifdef USE_CUDA
#ifndef USE_ROCM
    if (graph && graphHeadWidth > 0 && !graph->residentExec) {
        const int width = graphHeadWidth;
        const int capacity = FastllmCudaLogitsTopKCapacity;
        // A captured D2H node retains both addresses. Allocate the shared
        // sampler for the whole serving pool before the first shape captures.
        auto &igSampling = graph->Sampling();
        const int samplerRows = std::max(rows, igSampling.reservedRows);
        const size_t igScratchBytes = FastllmCudaLogitsTopKWorkspaceBytes(samplerRows, width);
        const size_t igCandCount = size_t(samplerRows) * capacity;
        if (igScratchBytes > 0 && (igScratchBytes + 3) / 4 <= INT_MAX && igCandCount <= INT_MAX / 2) {
            Qwen4PrepareDecodeGraphWorkspace(igSampling.scratch, INT32, {int((igScratchBytes + 3) / 4)}, graph->device);
            Qwen4PrepareDecodeGraphWorkspace(igSampling.candidates, INT32, {int(igCandCount * 2)}, graph->device);
            igSampling.EnsurePinnedHost(igCandCount * sizeof(FastllmCudaTopKCandidate));
            if ((doPrecomputeDFlash || doTp4DFlashFc) && !graph->inGraphTopKReadyEvent) {
                Qwen4CudaDeviceGuard eg({graph->device});
                graph->inGraphTopKReadyEvent = FastllmCudaEventCreate();
            }
        }
    }
#endif
    const bool splitFlatPle = flatWholeGraph && !dpWave && hasPendingDiskPle && pleLayer > firstLayer && pleLayer < endLayer;
    auto embedGraphTokens = [&] {
        if (decodeEmbedding.weight)
            AssertInFastLLM(qwen4::RepeatDecodeEmbedding(graph->tokenUpload.storage,
                *decodeEmbedding.weight, graph->hidden, hcCount), "Qwen graph embedding failed");
    };
#if !defined(USE_ROCM)
    if (graph && threadTpOwner && targetMode == ExecutionMode::Gpu &&
        fusion.peerPrepack(rows, embed_dim) && !FastllmCudaGraphIsCapturingFast()) {
        const int dev = graph->device;
        const bool wantIndirectQsa = (graph->QsaPackDevice(firstLayer) != nullptr ||
            [&]() {
                for (int l = firstLayer; l < endLayer; ++l) {
                    if (!IsLinearAttentionLayer(l) && graph->QsaPackDevice(l) != nullptr) return true;
                }
                return false;
            }());
        // A rank owns its weights and executes one layer range at a time.
        auto &doneBits = prepackedPeerLayerRanges[{firstLayer, endLayer}];
        const uint32_t needBits = 1u | (wantIndirectQsa ? 2u : 4u);
        if ((doneBits & needBits) != needBits) {
            if ((doneBits & 1u) == 0) {
                qwen4::PreparePeerDecodeWorkspace(dev);
                for (int l = firstLayer; l < endLayer; ++l) {
                    const std::string pfx = languagePrefix + "layers." + std::to_string(l) + ".";
                    const std::string attnPfx = pfx + "attn_hyper_connection.";
                    const std::string mlpPfx = pfx + "mlp_hyper_connection.";
                    const bool isLin = IsLinearAttentionLayer(l);
                    const Data &outProjW = weight[pfx + (isLin ? "linear_attn.out_proj.weight" : "self_attn.o_proj.weight")];
                    const bool canDeferOp = fusion.deferAttention(outProjW.dataType, rows, false) &&
                        (!isLin || !GdnOutputUsesTiledLayout(outProjW));
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[attnPfx + "input_mix_weight_down.weight"],
                        weight[attnPfx + "input_mix_weight_up.weight"],
                        &weight[attnPfx + "block_inject_weight.weight"],
                        nullptr);
                    if (l == pleLayer) {
                        qwen4::PreparePeerHyperMixWeights(
                            dev, false,
                            weight[attnPfx + "input_mix_weight_down.weight"],
                            weight[attnPfx + "input_mix_weight_up.weight"],
                            &weight[attnPfx + "block_inject_weight.weight"],
                            nullptr);
                    }
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[mlpPfx + "input_mix_weight_down.weight"],
                        weight[mlpPfx + "input_mix_weight_up.weight"],
                        &weight[mlpPfx + "block_inject_weight.weight"],
                        canDeferOp ? &outProjW : nullptr);
                    qwen4::PreparePeerMoeWeights(
                        dev,
                        weight[pfx + "mlp.gate.weight"],
                        weight[pfx + "mlp.shared_expert.gateup_proj.weight"],
                        weight[pfx + "mlp.shared_expert.down_proj.weight"]);
                    if (isLin) {
                        const Data *gdnW[4] = {
                            &weight[pfx + "linear_attn.in_proj_qkv.weight"],
                            &weight[pfx + "linear_attn.in_proj_z.weight"],
                            &weight[pfx + "linear_attn.in_proj_b.weight"],
                            &weight[pfx + "linear_attn.in_proj_a.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, gdnW, 4);
                    }
                }
                if (endLayer == block_cnt) {
                    const std::string mixPfx = languagePrefix + "hyper_connection_mixer.";
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[mixPfx + "input_mix_weight_down.weight"],
                        weight[mixPfx + "input_mix_weight_up.weight"],
                        nullptr, nullptr);
                    qwen4::PrewarmBoundedHead(weight["lm_head.weight"], dev);
                }
            }
            if ((wantIndirectQsa && (doneBits & 2u) == 0) || (!wantIndirectQsa && (doneBits & 4u) == 0)) {
                for (int l = firstLayer; l < endLayer; ++l) {
                    if (IsLinearAttentionLayer(l)) continue;
                    const std::string attnPfx = languagePrefix + "layers." + std::to_string(l) + ".self_attn.";
                    if (wantIndirectQsa) {
                        const Data *qsaW[4] = {
                            &weight[attnPfx + "q_proj.weight"],
                            &weight[attnPfx + "k_proj.weight"],
                            &weight[attnPfx + "v_proj.weight"],
                            &weight[attnPfx + "indexer.index_qk_proj.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, qsaW, 4);
                    } else {
                        const Data *qsaW[3] = {
                            &weight[attnPfx + "q_proj.weight"],
                            &weight[attnPfx + "k_proj.weight"],
                            &weight[attnPfx + "v_proj.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, qsaW, 3);
                    }
                }
            }
            doneBits |= needBits;
            threadTpOwner->Barrier();
        }
    }
#endif
    if (splitFlatPle) {
        if (threadTpRank < 0) graph->PrepareCandidates(frames, weight["lm_head.weight"].dims.front());
        graph->Dense(0, [&] {
            embedGraphTokens();
            runLayerRange(firstLayer, pleLayer, false);
        });
        finishPendingDiskPle(false);
        graph->Dense(1, [&] {
            AssertInFastLLM(FastllmCudaDecodeFp8Lookup(
                static_cast<uint8_t *>(graph->rawPle.storage.cudaData),
                static_cast<float *>(graph->pleEmbeddings.cudaData),
                int(pendingDiskPleBytes), pendingDiskPleTable),
                "Qwen packed disk PLE FP8 decode failed");
            runLayerRange(pleLayer, endLayer, true);
            if (threadTpRank < 0) graph->CollectCandidates();
        });
    } else if (flatWholeGraph) {
        finishPendingDiskPle(true);
#ifndef USE_ROCM
        if (endLayer == block_cnt && fusion.boundedHead()) {
            qwen4::PrewarmBoundedHead(weight["lm_head.weight"], graph->device);
        }
#endif
        if (threadTpRank < 0) graph->PrepareCandidates(frames, weight["lm_head.weight"].dims.front());
        graph->Dense(0, [&] {
            embedGraphTokens();
            runLayerRange(firstLayer, endLayer, true);
            if (threadTpRank < 0) graph->CollectCandidates();
        });
    } else {
        finishPendingDiskPle(true);
        runLayerRange(firstLayer, endLayer, true);
    }
#else
    runLayerRange(firstLayer, endLayer, true);
#endif
#ifdef USE_CUDA
    if (graph) {
        const bool verifying = std::any_of(frames.begin(), frames.end(),
            [](const ForwardState *frame) { return frame->work->verificationCapture != nullptr; });
        if (attentionDpRank < 0 || dpWave) graph->Seal(verifying ? "verify" : "decode", rows, flatWholeGraph, splitFlatPle);
    }
#endif
    }
#ifdef USE_CUDA
    if (graph) {
#ifndef USE_ROCM
        if (graph->staged) graph->staged->Finish();
#endif
        // Retire the expert mailbox before sampling, as the single-request
        // graph does. Admissions retain their reader/event dependencies and
        // may overlap host sampling and preparation of the next request batch.
        const bool sampledVerification = std::any_of(frames.begin(), frames.end(), [](const ForwardState *frame) {
            return frame->work->verificationAccepted && !frame->work->generationConfig.IsSimpleGreedy();
        });
        if (sampledVerification && endLayer == block_cnt) {
            for (auto *frame : frames)
                frame->work->samplingSubmitted = [&expertSteps, device = graph->device] { expertSteps.Finish(device); };
        } else expertSteps.Finish(graph->device);
        if (dflash) {
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (dflash->Captures(layer))
                    captureDraftRows(layer, layer == firstLayer || layer == pleLayer ?
                        graph->layers[layer].dflashBoundaryInput : graph->layers[layer - 1].readInput, true);
            }
            if (dflash && !frames.empty()) {
                const bool preOkAll = graph->dflashPreValid && graph->dflashPreRows == rows;
                for (size_t i = 0; i < frames.size(); ++i) {
                    const auto *w = frames[i]->work.get();
                    if (w->verificationCapture && w->requestState && w->requestState->mtpState &&
                        w->requestState->mtpState->dflashSession) {
                        auto &sess = *w->requestState->mtpState->dflashSession;
                        if (preOkAll) dflash->SetPrecomputedAllKv(sess, graph->dflashPreAllKv, graph->dflashPreRows);
                        else dflash->ClearPrecomputedAllKv(sess);
                    }
                }
            }
        }
        qwen4DeferredPleCommit.deferRequested = (threadTpOwner != nullptr && endLayer == block_cnt &&
            !frames.empty() && frames.front()->work->verificationCapture != nullptr);
        FinishBatchGraph(*graph, frames, {});
        qwen4DeferredPleCommit.deferRequested = false;
        if (endLayer == block_cnt) Qwen4BorrowCudaStorage(logits, graph->logits);
        hidden[0].FreeSpace();
        Qwen4BorrowCudaStorage(hidden[0], graph->LayerScratch(endLayer - 1).residual);
    }
#endif
        firstLayer = endLayer;
    }
#ifdef USE_CUDA
    auto *graph = lastGraph;
    resolveMtpInput();
    if (publishKv) publishKv();
    if (graph && independentDecode && (graph->residentExec || (threadTpOwner && graph->complete)))
        graph->StageNextInputs(frames, indexerBudget, indexerCompressRatio);
    if (graph && independentDecode && threadTpOwner) {
        SampleIndependentTpBatch(*graph, frames);
        if (!graph->usePinnedPle) graph->StageSampledPLE(*this, frames);
    } else if (graph && independentDecode && !frames.empty()) {
        graph->SampleCandidates(frames);
    }
#endif
#ifdef USE_CUDA
    if (threadTpOwner && threadTpOwner->vocabSize > 0 && !frames.empty() &&
        frames.front()->work->verificationCapture &&
        logits.dataDevice == CUDA && logits.dataType == FLOAT32 && !logits.multiDeviceData &&
        logits.cudaData != nullptr && !logits.dims.empty() && logits.dims.back() > 0 &&
        !Qwen4TensorDumpDirectory()) {
        auto &tp = *threadTpOwner;
        const int commonSeq = frames[0]->work->inputIds.dims[1];
        const bool allSampled = std::all_of(frames.begin(), frames.end(), [](const auto *frame) {
            return !frame->work->generationConfig.IsSimpleGreedy();
        });
        const bool nativeSampled = !tp.hasDFlash && allSampled;
        bool allVerifying = commonSeq > 1 && rows == int(frames.size()) * commonSeq && commonSeq <= 32;
        for (size_t i = 0; i < frames.size() && allVerifying; ++i) {
            const auto &f = *frames[i]->work;
            if (f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                !f.allVerificationTokens || !f.hostInputTokens || int(f.hostInputTokens->size()) != commonSeq ||
                !f.requestState || !f.requestState->mtpState) {
                allVerifying = false;
            } else if (!f.generationConfig.IsSimpleGreedy()) {
                // Mixed native batches use each lane's verifier. DFlash owns its session on rank zero.
                const bool canVerify = tp.hasDFlash ? threadTpRank != 0 || f.requestState->mtpState->dflashSession
                                                    : nativeSampled;
                allVerifying = f.verificationAccepted && canVerify;
            }
        }
        const int worldSize = int(tp.devices.size());
        const auto range = qwen4_tp::VocabRange(tp.vocabSize, worldSize, threadTpRank);
        const int width = range.second - range.first;
        const int capacity = FastllmCudaLogitsTopKCapacity;
        const int device = tp.devices[threadTpRank];
        bool canSparse = graph != nullptr && allVerifying && !nativeSampled && width >= capacity &&
            logits.dims.back() == width && logits.Count(0) == uint64_t(rows) * width;
        std::vector<FastllmCudaTopKRow> topkInputs;
        if (canSparse) topkInputs.reserve(rows);
        for (size_t i = 0; i < frames.size() && canSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            const bool greedy = cfg.IsSimpleGreedy();
            const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
            const int reserved = f.CandidateMaskSize(false);
            if (cfg.output_logits || (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity - reserved || !f.verificationAccepted)) ||
                !std::isfinite(inv) || inv <= 0.0f || std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty()) {
                canSparse = false;
                break;
            }
            for (int r = 0; r < commonSeq; ++r) {
                topkInputs.push_back({static_cast<const float *>(logits.cudaData) + size_t(starts[i] + r) * width, inv});
            }
        }
        const size_t scratchBytes = canSparse ? FastllmCudaLogitsTopKWorkspaceBytes(rows, width) : 0;
        const size_t candCount = size_t(rows) * capacity;
        auto *sampling = graph ? &graph->Sampling() : nullptr;
        canSparse = canSparse && sampling != nullptr && scratchBytes > 0 && (scratchBytes + 3) / 4 <= INT_MAX &&
            candCount <= INT_MAX / 2 &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->scratch, INT32, {int((scratchBytes + 3) / 4)}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->candidates, INT32, {int(candCount * 2)}, device);

        bool sparseDone = false;
        bool logitsMaterialized = !(graph && graph->inGraphTopKBounded);
        auto ensureMaterializedLogits = [&]() {
            if (!logitsMaterialized) {
                Qwen4CudaDeviceGuard vguard({device});
                ProjectTargetLogits(graph->layers[block_cnt - 1].readInput, logits, allVerifying);
                logitsMaterialized = true;
            }
        };
        const bool doSparse = ThreadTpAllTrue(canSparse);
        if (doSparse || ThreadTpAllTrue(allVerifying)) {
            if (doSparse) {
                Qwen4CudaDeviceGuard vguard({device});
                bool usedInGraphTopK = false;
                auto &igSampling = graph->Sampling();
                if (graph && graph->inGraphTopKValid && graph->inGraphTopKRows == rows &&
                    graph->inGraphTopKWidth == width && graph->inGraphTopKInv == 1.0f &&
                    igSampling.pinnedHost &&
                    igSampling.pinnedBytes >= candCount * sizeof(FastllmCudaTopKCandidate)) {
                    bool match = true;
                    for (size_t i = 0; i < frames.size() && match; ++i) {
                        const auto &cfg = frames[i]->work->generationConfig;
                        const bool greedy = cfg.IsSimpleGreedy();
                        const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
                        const int needCert = (greedy ? 1 : cfg.top_k) + frames[i]->work->CandidateMaskSize(true);
                        const int available = graph->inGraphTopKBounded ? capacity - 2 : capacity;
                        if (needCert > available || !std::isfinite(inv) || inv <= 0.0f) {
                            match = false;
                        }
                    }
                    usedInGraphTopK = match;
                }
                bool usedInGraphAll = ThreadTpAllTrue(usedInGraphTopK);
                bool commitPlanPrepared = false;
                for (int sparseAttempt = 0; sparseAttempt < 2 && !sparseDone; ++sparseAttempt) {
                bool okTopK = false;
                std::vector<FastllmCudaTopKCandidate> fallbackHost;
                if (usedInGraphAll) {
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                        if (!commitPlanPrepared && f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    }
                    commitPlanPrepared = true;
                    if (graph->inGraphTopKEventValid && graph->inGraphTopKReadyEvent) {
                        for (int sp = 0; !FastllmCudaEventComplete(graph->inGraphTopKReadyEvent); ++sp) {
                            if (sp > 2000000) { FastllmCudaEventSynchronize(graph->inGraphTopKReadyEvent); break; }
#if defined(__x86_64__) || defined(_M_X64)
                            for (int p = 0; p < 32; ++p) __builtin_ia32_pause();
#endif
                        }
                    } else {
                        FastllmCudaSyncCurrentThreadStream();
                    }
                    bool localCertified = true;
                    auto *igHost = static_cast<FastllmCudaTopKCandidate *>(igSampling.pinnedHost);
                    if (graph->inGraphTopKBounded) {
                        for (int r = 0; r < rows; ++r) {
                            if (igHost[size_t(r) * capacity + capacity - 1].token != -3) {
                                localCertified = false;
                                break;
                            }
                        }
                    }
                    if (ThreadTpAllTrue(localCertified)) {
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                        tp.verifyTopKHostPtrs[threadTpRank] = igHost;
                        tp.verifyTopKBaseOffsets[threadTpRank] = range.first;
                        okTopK = true;
                    } else {
                        usedInGraphAll = false;
                    }
                }
                if (!okTopK) {
                ensureMaterializedLogits();
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    // Rank zero handles the thinking boundary after merging the sparse candidates.
                    f.MaskMinimumLogits(static_cast<float *>(logits.cudaData) + size_t(starts[i]) * width,
                                        width, range.first);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
                auto *selected = static_cast<FastllmCudaTopKCandidate *>(sampling->candidates.cudaData);
                okTopK = FastllmCudaLogitsTopK(topkInputs.data(), rows, width, selected,
                    sampling->scratch.cudaData, scratchBytes);
                if (okTopK) {
                    static thread_local BatchGraph::PinnedBuffer pinnedHost;
                    const size_t copyBytes = candCount * sizeof(FastllmCudaTopKCandidate);
                    auto *hostPtr = static_cast<FastllmCudaTopKCandidate *>(pinnedHost.EnsurePinnedHost(copyBytes));
                    if (hostPtr && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(hostPtr, selected, copyBytes)) {
                        if (!commitPlanPrepared) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &f = *frames[i]->work;
                                if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                            }
                            commitPlanPrepared = true;
                        }
                        FastllmCudaSyncCurrentThreadStream();
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                    } else {
                        if (!commitPlanPrepared) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &f = *frames[i]->work;
                                if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                            }
                            commitPlanPrepared = true;
                        }
                        fallbackHost.resize(candCount);
                        FastllmCudaCopyFromDeviceToHost(fallbackHost.data(), selected, copyBytes);
                        hostPtr = fallbackHost.data();
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                    }
                    {
                        tp.verifyTopKHostPtrs[threadTpRank] = hostPtr;
                        tp.verifyTopKBaseOffsets[threadTpRank] = range.first;
                    }
                } else {
                    if (!commitPlanPrepared) {
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                        }
                        commitPlanPrepared = true;
                    }
                    qwen4DeferredPleCommit.Flush();
                }
                }
                if (ThreadTpAllTrue(okTopK)) {
                    if (threadTpRank == 0) {
                        bool exactOk = true;
                        bool allAsyncSynced = tp.sharedAsyncActive && !frames.empty();
                        tp.sharedProposalsSynced = false;
                        tp.sharedMaterializedProposals.resize(frames.size());
                        tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                        tp.sharedAcceptedFlags.assign(frames.size(), {});
                        static thread_local std::mt19937_64 tpRng([] {
                            std::random_device rd;
                            return (uint64_t(rd()) << 32) ^ uint64_t(rd());
                        }());
                        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                        static thread_local std::vector<std::pair<float, int>> merged;
                        if (merged.capacity() < size_t(worldSize) * capacity) {
                            merged.reserve(size_t(worldSize) * capacity);
                        }
                        const int draftTokens = commonSeq - 1;
                        const int selectorTopK = dflash ? dflash->SelectorTopK() : 0;

                        for (size_t b = 0; b < frames.size() && exactOk; ++b) {
                            const auto &f = *frames[b]->work;
                            const auto &cfg = f.generationConfig;
                            const int minRows = usedInGraphAll ? f.MinOutputRows() : 0;
                            auto isMasked = [&](int step, int tok) { return f.MaskedCandidate(step, tok, minRows); };
                            if (cfg.IsSimpleGreedy()) {
                                allAsyncSynced = false;
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    int bestTok = -1;
                                    float bestScore = -std::numeric_limits<float>::infinity();
                                    bool tied = false;
                                    for (int r = 0; r < worldSize; ++r) {
                                        const auto *shard = tp.verifyTopKHostPtrs[r] + rIdx;
                                        const int baseTok = tp.verifyTopKBaseOffsets[r];
                                        int j = 0;
                                        while (j < capacity && shard[j].token >= 0 && isMasked(step, baseTok + shard[j].token)) ++j;
                                        if (j >= capacity || shard[j].token < 0) { exactOk = false; break; }
                                        if (shard[j].score > bestScore || bestTok < 0) {
                                            bestTok = baseTok + shard[j].token;
                                            bestScore = shard[j].score;
                                            int j2 = j + 1;
                                            while (j2 < capacity && shard[j2].token >= 0 && isMasked(step, baseTok + shard[j2].token)) ++j2;
                                            tied = j2 < capacity && shard[j2].token >= 0 && shard[j2].score == bestScore;
                                        } else if (shard[j].score == bestScore) {
                                            tied = true;
                                        }
                                    }
                                    // The dense argmax has its own tie order. Replay it for ambiguous rows.
                                    if (!exactOk || bestTok < 0 || tied) { exactOk = false; break; }
                                    if (usedInGraphAll && graph->inGraphTopKBounded) {
                                        float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                        for (int r = 0; r < worldSize; ++r) {
                                            const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                            maxPrunedUb = std::max(maxPrunedUb, meta.score);
                                        }
                                        if (!exactOk || bestScore < maxPrunedUb + 1e-3f) { exactOk = false; break; }
                                    }
                                    tp.sharedVerifiedTokens[b][step] = bestTok;
                                }
                            } else {
                                auto &q = f.requestState->mtpState->dflashSession->proposal;
#if !defined(USE_ROCM)
                                if (dflash) {
                                    auto &session = *f.requestState->mtpState->dflashSession;
                                    const auto pv = dflash->PendingProposal(session);
                                    if (pv.pending) {
                                        if (Qwen4ReadDraftPrefix(pv, draftTokens, selectorTopK, session,
                                                                 f.hostInputTokens, true)) {
                                            tp.sharedMaterializedProposals[b] = q.proposalTokens;
                                        } else {
                                            allAsyncSynced = false;
                                            exactOk = false;
                                            break;
                                        }
                                    } else {
                                        allAsyncSynced = false;
                                    }
                                } else {
                                    allAsyncSynced = false;
                                }
#else
                                allAsyncSynced = false;
#endif
                                if (selectorTopK <= 0 || q.proposalTokens.size() < size_t(draftTokens) ||
                                    q.proposalCandidateIds.size() < size_t(draftTokens) * selectorTopK ||
                                    q.proposalCandidateProbs.size() != q.proposalCandidateIds.size() ||
                                    !std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + draftTokens, f.hostInputTokens->begin() + 1)) {
                                    exactOk = false;
                                    break;
                                }
                                const int k = std::max(1, std::min(cfg.top_k, capacity));
                                const float topP = std::max(1.0e-6f, std::min(1.0f, cfg.top_p));
                                const float scoreScale = usedInGraphAll ? (1.0f / cfg.temperature) : 1.0f;
                                auto scaledScore = [scoreScale](float raw) -> float {
                                    return scoreScale == 1.0f ? raw : (raw * scoreScale);
                                };
                                int keptCount[32];
                                int keptTok[32][FastllmCudaLogitsTopKCapacity];
                                float keptProb[32][FastllmCudaLogitsTopKCapacity];

                                const int maskedCount = f.CandidateMaskSize(usedInGraphAll);
                                const int perShardScan = std::min(capacity, k + maskedCount + 4);
                                const bool orderedShards = (worldSize == 4 &&
                                    tp.verifyTopKBaseOffsets[0] < tp.verifyTopKBaseOffsets[1] &&
                                    tp.verifyTopKBaseOffsets[1] < tp.verifyTopKBaseOffsets[2] &&
                                    tp.verifyTopKBaseOffsets[2] < tp.verifyTopKBaseOffsets[3]);
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    if (orderedShards) {
                                        // Exact 4-way merge over 4 already-sorted shards (picks ~20 items vs 96-elem partial_sort!)
                                        const FastllmCudaTopKCandidate *sh[4] = {
                                            tp.verifyTopKHostPtrs[0] + rIdx,
                                            tp.verifyTopKHostPtrs[1] + rIdx,
                                            tp.verifyTopKHostPtrs[2] + rIdx,
                                            tp.verifyTopKHostPtrs[3] + rIdx
                                        };
                                        int pos[4] = {0, 0, 0, 0};
                                        float mScore[FastllmCudaLogitsTopKCapacity];
                                        int mTok[FastllmCudaLogitsTopKCapacity];
                                        int validK = 0;
                                        float cutS = -std::numeric_limits<float>::infinity();
                                        bool tieOverflow = false;
                                        while (true) {
                                            int bestR = -1;
                                            float bestS = -std::numeric_limits<float>::infinity();
                                            for (int r = 0; r < 4; ++r) {
                                                while (pos[r] < capacity && sh[r][pos[r]].token >= 0 &&
                                                       isMasked(step, tp.verifyTopKBaseOffsets[r] + sh[r][pos[r]].token)) {
                                                    ++pos[r];
                                                }
                                                const int p = pos[r];
                                                if (p >= capacity) continue;
                                                const auto &c = sh[r][p];
                                                const float cs = scaledScore(c.score);
                                                if (c.token < 0 || !std::isfinite(cs)) continue;
                                                if (bestR < 0 || cs > bestS) {
                                                    bestR = r;
                                                    bestS = cs;
                                                }
                                            }
                                            if (bestR < 0) break;
                                            if (validK >= k && bestS < cutS) break;
                                            if (validK >= capacity) { tieOverflow = true; break; }
                                            mScore[validK] = bestS;
                                            mTok[validK] = tp.verifyTopKBaseOffsets[bestR] + sh[bestR][pos[bestR]].token;
                                            ++pos[bestR];
                                            ++validK;
                                            if (validK == k) cutS = bestS;
                                        }
                                        // Check if any shard exhausted its capacity at a score >= cutS (potential hidden tie beyond capacity)
                                        if (!tieOverflow) {
                                            for (int r = 0; r < 4; ++r) {
                                                if (pos[r] >= capacity && sh[r][capacity - 1].token >= 0 &&
                                                    scaledScore(sh[r][capacity - 1].score) >= cutS) {
                                                    tieOverflow = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (tieOverflow || validK < k) { exactOk = false; break; }
                                        if (usedInGraphAll && graph->inGraphTopKBounded) {
                                            float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                            for (int r = 0; r < worldSize; ++r) {
                                                const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                                if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                                maxPrunedUb = std::max(maxPrunedUb, scaledScore(meta.score));
                                            }
                                            if (!exactOk || cutS < maxPrunedUb + 1e-3f * scoreScale) { exactOk = false; break; }
                                        }
                                        const float maxS = mScore[0];
                                        if (!std::isfinite(maxS) || !std::isfinite(cutS)) { exactOk = false; break; }
                                        for (int i = 0; i < validK; ++i) keptTok[step][i] = mTok[i];
                                        keptCount[step] = fastllm::dflash::FilterTopP(validK, topP,
                                            [&](int i) { return mScore[i]; }, keptProb[step]);
                                        if (!keptCount[step]) { exactOk = false; break; }
                                        continue;
                                    }
                                    merged.clear();
                                    for (int r = 0; r < worldSize; ++r) {
                                        {
                                            const auto *sh = tp.verifyTopKHostPtrs[r] + rIdx;
                                            const int baseTok = tp.verifyTopKBaseOffsets[r];
                                            int limit = perShardScan;
                                            if (k > 0 && k < capacity && limit < capacity) {
                                                const float kthScore = scaledScore(sh[std::min(capacity - 1, k + maskedCount - 1)].score);
                                                while (limit < capacity && scaledScore(sh[limit].score) == kthScore) ++limit;
                                            }
                                            for (int j = 0; j < limit; ++j) {
                                                const auto &c = sh[j];
                                                const float cs = scaledScore(c.score);
                                                if (c.token >= 0 && std::isfinite(cs) && !isMasked(step, baseTok + c.token)) {
                                                    merged.emplace_back(cs, baseTok + c.token);
                                                }
                                            }
                                        }
                                    }
                                    if (int(merged.size()) < k) { exactOk = false; break; }
                                    const int sortN = std::min(int(merged.size()), capacity);
                                    std::partial_sort(merged.begin(), merged.begin() + sortN, merged.end(),
                                        [](const auto &a, const auto &b) {
                                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                                        });
                                    if (sortN == capacity && !(merged[k - 1].first > merged[capacity - 1].first)) {
                                        exactOk = false; break;
                                    }
                                    const float maxS = merged[0].first;
                                    const float cutS = merged[k - 1].first;
                                    if (usedInGraphAll && graph->inGraphTopKBounded) {
                                        float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                        for (int r = 0; r < worldSize; ++r) {
                                            const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                            maxPrunedUb = std::max(maxPrunedUb, scaledScore(meta.score));
                                        }
                                        if (!exactOk || cutS < maxPrunedUb + 1e-3f * scoreScale) { exactOk = false; break; }
                                    }
                                    if (!std::isfinite(maxS) || !std::isfinite(cutS)) { exactOk = false; break; }
                                    int validK = k;
                                    while (validK < sortN && merged[validK].first == cutS) ++validK;
                                    for (int i = 0; i < validK; ++i) keptTok[step][i] = merged[i].second;
                                    keptCount[step] = fastllm::dflash::FilterTopP(validK, topP,
                                        [&](int i) { return merged[i].first; }, keptProb[step]);
                                    if (!keptCount[step]) { exactOk = false; break; }
                                }
                                if (!exactOk) break;
                                const int length = fastllm::dflash::RejectProposals(draftTokens, selectorTopK,
                                    q.proposalTokens.data(), q.proposalCandidateIds.data(),
                                    q.proposalCandidateProbs.data(), keptCount, keptTok, keptProb,
                                    tp.sharedVerifiedTokens[b].data(), [&]() { return uniform(tpRng); });
                                tp.sharedAcceptedFlags[b].assign(draftTokens, 0);
                                std::fill_n(tp.sharedAcceptedFlags[b].begin(), length, 1);
                            }
                        }
                        tp.sharedProposalsSynced = exactOk && allAsyncSynced;
                        tp.votes[0] = exactOk ? 1 : 0;
                    }
                    tp.Barrier();
                    if (tp.votes[0] != 0) {
                        for (size_t b = 0; b < frames.size(); ++b) {
                            auto &f = *frames[b]->work;
                            *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                            if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                                *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                            }
                            f.verificationPrecomputed = true;
                        }
                        sparseDone = true;
                    } else if (usedInGraphAll && graph->inGraphTopKBounded && sparseAttempt == 0) {
                        // Retry with exact dense Top-K before falling back to full GatherLogits.
                        usedInGraphAll = false;
                        continue;
                    }
                }
                break;
                }
            }
            if (!sparseDone) {
                ensureMaterializedLogits();
                qwen4DeferredPleCommit.Flush();
                std::function<bool()> verifyCandidates;
                bool commitPrepared = false;
#ifndef USE_ROCM
                if (nativeSampled && tp.peerMtp && frames.size() == 1) {
                    auto &f = *frames.front()->work;
                    // Overlap descriptor preparation with the verification graph.
                    PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    commitPrepared = true;
                    verifyCandidates = tp.PrepareShardVerification(threadTpRank, f, graph, logits, rows);
                }
#endif
                tp.GatherLogits(threadTpRank, logits, [&] {
                    tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                    tp.sharedAcceptedFlags.assign(frames.size(), {});
                    for (size_t i = 0; i < frames.size(); ++i) {
                        frames[i]->work->MaskVerificationLogits(
                            static_cast<float *>(tp.gatheredLogits.cudaData) + size_t(starts[i]) * tp.vocabSize,
                            tp.vocabSize);
                    }
                    if (nativeSampled) {
                        std::vector<ForwardWorkspace*> lanes;
                        for (auto *frame : frames) lanes.push_back(frame->work.get());
                        VerifyNativeMtpLogits(lanes, tp.gatheredLogits);
                        for (size_t i = 0; i < lanes.size(); ++i) {
                            tp.sharedVerifiedTokens[i] = *lanes[i]->allVerificationTokens;
                            tp.sharedAcceptedFlags[i] = *lanes[i]->verificationAccepted;
                        }
                    } else if (allSampled) {
                        std::vector<const QwenDFlashSession*> vSessions(frames.size());
                        std::vector<const std::vector<int>*> vInputs(frames.size());
                        std::vector<const GenerationConfig*> vConfigs(frames.size());
                        std::vector<std::vector<int>*> vOuts(frames.size());
                        std::vector<std::vector<unsigned char>*> vAccs(frames.size());
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            vSessions[i] = f.requestState->mtpState->dflashSession.get();
                            vInputs[i] = f.hostInputTokens;
                            vConfigs[i] = &f.generationConfig;
                            vOuts[i] = &tp.sharedVerifiedTokens[i];
                            vAccs[i] = &tp.sharedAcceptedFlags[i];
                        }
                        dflash->VerifyBatch(vSessions, tp.gatheredLogits, vInputs, vConfigs, vOuts, vAccs);
                    } else {
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            Data slice;
                            Qwen4BatchView(slice, tp.gatheredLogits, starts[i], commonSeq);
                            if (f.generationConfig.IsSimpleGreedy()) {
                                Data top;
                                TopK(slice, top, 1);
                                top.ToDevice(CPU);
                                const float *vals = reinterpret_cast<const float *>(top.cpuData);
                                for (int r = 0; r < commonSeq; ++r)
                                    tp.sharedVerifiedTokens[i][r] = int(vals[r * 2] + 1e-3f);
                            } else {
                                dflash->Verify(*f.requestState->mtpState->dflashSession, slice,
                                    *f.hostInputTokens, f.generationConfig,
                                    tp.sharedVerifiedTokens[i], tp.sharedAcceptedFlags[i]);
                            }
                        }
                    }
                }, verifyCandidates);
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    if (!commitPrepared && f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                    *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                    if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                        *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                    }
                    f.verificationPrecomputed = true;
                }
                tp.Barrier();
            }
        } else {
            ensureMaterializedLogits();
        }
    } else if (graph && graph->inGraphTopKBounded && logits.dataDevice == CUDA && logits.cudaData) {
        bool singleSparseDone = false;
#if !defined(USE_ROCM)
        if (!threadTpOwner && graph->inGraphTopKValid && !frames.empty() &&
            frames.front()->work->verificationCapture && !Qwen4TensorDumpDirectory()) {
            const int commonSeq = frames[0]->work->inputIds.dims[1];
            const int capacity = FastllmCudaLogitsTopKCapacity;
            const int width = graph->inGraphTopKWidth;
            auto &igSampling = graph->Sampling();
            bool canSingleSparse = (commonSeq > 1 && commonSeq <= 32 &&
                rows == int(frames.size()) * commonSeq &&
                graph->inGraphTopKRows == rows && width >= capacity &&
                logits.dims.back() == width && igSampling.pinnedHost != nullptr &&
                igSampling.pinnedBytes >= size_t(rows) * capacity * sizeof(FastllmCudaTopKCandidate));
            for (size_t b = 0; b < frames.size() && canSingleSparse; ++b) {
                const auto &f = *frames[b]->work;
                const auto &cfg = f.generationConfig;
                const bool greedy = cfg.IsSimpleGreedy();
                const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
                if (f.inputIds.dims[1] != commonSeq || starts[b] != int(b) * commonSeq ||
                    !f.allVerificationTokens || !f.hostInputTokens || int(f.hostInputTokens->size()) != commonSeq ||
                    !f.requestState || !f.requestState->mtpState ||
                    cfg.output_logits || !std::isfinite(inv) || inv <= 0.0f ||
                    std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                    cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty() ||
                    (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity || !f.verificationAccepted ||
                                 !dflash || !f.requestState->mtpState->dflashSession))) {
                    canSingleSparse = false;
                }
            }
            if (canSingleSparse) {
                Qwen4CudaDeviceGuard vguard({graph->device});
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
                if (graph->inGraphTopKEventValid && graph->inGraphTopKReadyEvent) {
                    FastllmCudaEventSynchronize(graph->inGraphTopKReadyEvent);
                } else {
                    FastllmCudaSyncCurrentThreadStream();
                }
                const auto *hostCands = static_cast<const FastllmCudaTopKCandidate *>(igSampling.pinnedHost);
                bool exactOk = true;
                std::vector<std::vector<int>> verifiedToks(frames.size(), std::vector<int>(commonSeq, -1));
                std::vector<std::vector<unsigned char>> acceptedFlags(frames.size());
                static thread_local std::mt19937_64 s1Rng([] {
                    std::random_device rd;
                    return (uint64_t(rd()) << 32) ^ uint64_t(rd());
                }());
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                const int draftTokens = commonSeq - 1;
                const int selectorTopK = dflash ? dflash->SelectorTopK() : 0;
                for (size_t b = 0; b < frames.size() && exactOk; ++b) {
                    const auto &f = *frames[b]->work;
                    const auto &cfg = f.generationConfig;
                    const int minRows = f.MinOutputRows();
                    auto isMasked = [&](int step, int tok) { return f.MaskedCandidate(step, tok, minRows); };
                    if (cfg.IsSimpleGreedy()) {
                        for (int step = 0; step < commonSeq; ++step) {
                            const size_t rIdx = size_t(starts[b] + step) * capacity;
                            const auto *sh = hostCands + rIdx;
                            int j = 0;
                            while (j < capacity - 1 && sh[j].token >= 0 && isMasked(step, sh[j].token)) ++j;
                            if (j >= capacity - 1 || sh[j].token < 0 || !std::isfinite(sh[j].score)) { exactOk = false; break; }
                            const int bestTok = sh[j].token;
                            const float bestScore = sh[j].score;
                            int j2 = j + 1;
                            while (j2 < capacity - 1 && sh[j2].token >= 0 && isMasked(step, sh[j2].token)) ++j2;
                            const bool tied = (j2 < capacity - 1 && sh[j2].token >= 0 && sh[j2].score == bestScore);
                            const auto &meta = sh[capacity - 1];
                            if (tied || meta.token != -3 || !std::isfinite(meta.score) ||
                                bestScore < meta.score + 1e-3f) { exactOk = false; break; }
                            verifiedToks[b][step] = bestTok;
                        }
                    } else {
                        auto &q = f.requestState->mtpState->dflashSession->proposal;
                        if (dflash) {
                            auto &session = *f.requestState->mtpState->dflashSession;
                            const auto pv = dflash->PendingProposal(session);
                            if (pv.pending && !Qwen4ReadDraftPrefix(pv, draftTokens, selectorTopK, session,
                                                                   f.hostInputTokens, false)) {
                                exactOk = false;
                                break;
                            }
                        }
                        if (selectorTopK <= 0 || q.proposalTokens.size() < size_t(draftTokens) ||
                            q.proposalCandidateIds.size() < size_t(draftTokens) * selectorTopK ||
                            q.proposalCandidateProbs.size() != q.proposalCandidateIds.size() ||
                            !std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + draftTokens, f.hostInputTokens->begin() + 1)) {
                            exactOk = false;
                            break;
                        }
                        const int k = std::max(1, std::min(cfg.top_k, capacity - 1));
                        const float topP = std::max(1.0e-6f, std::min(1.0f, cfg.top_p));
                        const float scoreScale = 1.0f / cfg.temperature;
                        int keptCount[32];
                        int keptTok[32][FastllmCudaLogitsTopKCapacity];
                        float keptProb[32][FastllmCudaLogitsTopKCapacity];
                        for (int step = 0; step < commonSeq; ++step) {
                            const size_t rIdx = size_t(starts[b] + step) * capacity;
                            const auto *sh = hostCands + rIdx;
                            const auto &meta = sh[capacity - 1];
                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                            float mScore[FastllmCudaLogitsTopKCapacity];
                            int mTok[FastllmCudaLogitsTopKCapacity];
                            int validK = 0;
                            float cutS = -std::numeric_limits<float>::infinity();
                            bool tieOverflow = false;
                            for (int j = 0; j < capacity - 1; ++j) {
                                const auto &c = sh[j];
                                if (c.token < 0) break;
                                if (isMasked(step, c.token)) continue;
                                const float cs = c.score * scoreScale;
                                if (!std::isfinite(cs)) continue;
                                if (validK >= k && cs < cutS) break;
                                if (validK >= capacity - 1) { tieOverflow = true; break; }
                                mScore[validK] = cs;
                                mTok[validK] = c.token;
                                ++validK;
                                if (validK == k) cutS = cs;
                            }
                            if (tieOverflow || validK < k || !std::isfinite(mScore[0]) || !std::isfinite(cutS) ||
                                cutS < meta.score * scoreScale + 1e-3f * scoreScale) {
                                exactOk = false;
                                break;
                            }
                            for (int i = 0; i < validK; ++i) keptTok[step][i] = mTok[i];
                            keptCount[step] = fastllm::dflash::FilterTopP(validK, topP,
                                [&](int i) { return mScore[i]; }, keptProb[step]);
                            if (!keptCount[step]) { exactOk = false; break; }
                        }
                        if (!exactOk) break;
                        const int length = fastllm::dflash::RejectProposals(draftTokens, selectorTopK,
                            q.proposalTokens.data(), q.proposalCandidateIds.data(),
                            q.proposalCandidateProbs.data(), keptCount, keptTok, keptProb,
                            verifiedToks[b].data(), [&]() { return uniform(s1Rng); });
                        acceptedFlags[b].assign(draftTokens, 0);
                        std::fill_n(acceptedFlags[b].begin(), length, 1);
                    }
                }
                if (exactOk) {
                    for (size_t b = 0; b < frames.size(); ++b) {
                        auto &f = *frames[b]->work;
                        *f.allVerificationTokens = std::move(verifiedToks[b]);
                        if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                            *f.verificationAccepted = std::move(acceptedFlags[b]);
                        }
                        f.verificationPrecomputed = true;
                    }
                    singleSparseDone = true;
                }
            }
        }
#endif
        if (!singleSparseDone) {
            Qwen4CudaDeviceGuard vguard({graph->device});
            ProjectTargetLogits(graph->layers[block_cnt - 1].readInput, logits, false);
        }
    }
    if (!(threadTpOwner && threadTpOwner->hasDFlash)) qwen4DeferredPleCommit.Flush();
#endif
#ifdef USE_CUDA
    if (!threadTpOwner && frames.size() > 1 &&
        logits.dataDevice == CUDA && logits.dataType == FLOAT32 && !logits.multiDeviceData &&
        logits.cudaData != nullptr && !logits.dims.empty() && logits.dims.back() > 0 &&
        !Qwen4TensorDumpDirectory()) {
        const int commonSeq = frames[0]->work->inputIds.dims[1];
        bool canBatchVerify = commonSeq > 1 && logits.Count(0) == uint64_t(rows) * logits.dims.back() &&
            rows == int(frames.size()) * commonSeq;
        for (size_t i = 0; i < frames.size() && canBatchVerify; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            // A certified candidate set has already completed rejection sampling.
            // Its full logits buffer was intentionally never materialized.
            if (f.verificationPrecomputed || f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                commonSeq > 32 ||
                !f.allVerificationTokens || !f.verificationAccepted || !f.hostInputTokens ||
                int(f.hostInputTokens->size()) != commonSeq || cfg.IsSimpleGreedy() ||
                cfg.output_logits ||
                cfg.repeat_penalty != 1.0f || cfg.tool_call_token_mask ||
                !cfg.tool_call_allowed_token_ids.empty() ||
                !f.requestState || !f.requestState->mtpState ||
                (dflash && !f.requestState->mtpState->dflashSession)) {
                canBatchVerify = false;
            }
        }
        if (canBatchVerify) {
            const int vdev = logits.dataDeviceIds.empty() ? FastllmCudaGetDevice() : logits.dataDeviceIds[0];
            Qwen4CudaDeviceGuard vguard({vdev});
            const int vocab = logits.dims.back();
            for (size_t i = 0; i < frames.size(); ++i) {
                frames[i]->work->MaskVerificationLogits(
                    static_cast<float *>(logits.cudaData) + size_t(starts[i]) * vocab, vocab);
            }
            auto prepareCommit = [&] {
                for (auto *frame : frames) {
                    auto &f = *frame->work;
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
            };
            if (dflash) {
                prepareCommit();
                std::vector<const QwenDFlashSession*> vSessions(frames.size());
                std::vector<const std::vector<int>*> vInputs(frames.size());
                std::vector<const GenerationConfig*> vConfigs(frames.size());
                std::vector<std::vector<int>*> vOuts(frames.size());
                std::vector<std::vector<unsigned char>*> vAccs(frames.size());
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    vSessions[i] = f.requestState->mtpState->dflashSession.get();
                    vInputs[i] = f.hostInputTokens;
                    vConfigs[i] = &f.generationConfig;
                    vOuts[i] = f.allVerificationTokens;
                    vAccs[i] = f.verificationAccepted;
                }
                dflash->VerifyBatch(vSessions, logits, vInputs, vConfigs, vOuts, vAccs);
            } else {
                std::vector<ForwardWorkspace*> lanes;
                lanes.reserve(frames.size());
                for (auto *frame : frames) lanes.push_back(frame->work.get());
                VerifyNativeMtpLogits(lanes, logits, prepareCommit);
            }
            for (auto *frame : frames) frame->work->verificationPrecomputed = true;
        }
    }
#endif
    std::vector<std::vector<int>> results;
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        const int sequence = f.inputIds.dims[1];
#ifdef USE_CUDA
        if (graph) {
            // Each sampler owns its metadata and optional CPU copy. The graph
            // owns the CUDA allocation until all rows have been consumed;
            // sampling/resetting EOS cannot touch another request's slice.
            Qwen4BorrowCudaStorage(f.logits, logits);
            f.logits.cudaData = static_cast<uint8_t*>(logits.cudaData) +
                size_t(starts[i]) * logits.dims.back() * logits.unitSize;
            f.logits.expansionDims.clear();
            f.logits.Resize({1, sequence, logits.dims.back()});
            f.logits.expansionSize = f.logits.Count(0);
            f.logits.expansionBytes = f.logits.GetBytes();
        } else
#endif
        Split(logits, 1, starts[i], starts[i] + sequence, f.logits);
        if (f.targetMultiHidden) {
#ifdef USE_CUDA
            // A single peer draft reads the verifier's persistent graph storage
            // before its next replay. Draft and target use separate graph pools.
            if (graph && graph->indirectVerify && threadTpOwner && threadTpOwner->peerMtp &&
                frames.size() == 1 && sequence == rows && starts[i] == 0 &&
                hidden[0].cudaDataBorrowed && hidden[0].dims[1] == sequence) {
                Qwen4BorrowCudaStorage(*f.targetMultiHidden, hidden[0]);
            } else
#endif
            Split(hidden[0], 1, starts[i], starts[i] + sequence, *f.targetMultiHidden);
        }
        // Share sampling/EOS handling without running a second projection.
        f.logitsReady = true;
        results.push_back(frames[i]->Finish());
        if (threadTpOwner && !threadTpOwner->hasDFlash && f.allVerificationTokens &&
            !f.generationConfig.IsSimpleGreedy() && !f.verificationPrecomputed) {
            threadTpOwner->ShareVerification(threadTpRank, *f.allVerificationTokens, *f.verificationAccepted);
            results.back().front() = f.allVerificationTokens->front();
        }
        f.samplingSubmitted = {};
    }
    return results;
}

AdaptiveDraftWindow *Qwen4ExpModel::DraftWindow(int batch) {
    const int limit = KvMemLookahead();
    if (limit <= 1) return nullptr;
    if (!servingBatchState) servingBatchState = std::make_shared<RequestBatchState>();
    auto &window = servingBatchState->draftWindows[batch];
    window.Reset(limit);
    return &window;
}

void Qwen4ExpModel::ForwardMtpBatch(const std::vector<BatchedRequest*> &requests,
                                    const std::function<void()> &publishKv) {
    Qwen38ForwardScope dispatch;
#if defined(USE_CUDA) && !defined(USE_ROCM)
    // A mixed batch shares the verification kernels. Preserve greedy order
    // for the whole batch if any request needs it.
    qwen4::Sm75ReductionScope reductions(std::any_of(requests.begin(), requests.end(), [](const auto *r) {
        return Qwen4NeedsOrderedDecode(*r->config);
    }));
#endif
    const bool persistent = std::all_of(requests.begin(), requests.end(),
        [](const auto *r) { return r->state->servingSlot != nullptr; });
    auto &pool = persistent || threadTpRank >= 0 || (servingCache != nullptr)
        ? servingBatchState : requests.front()->state->batchState;
    if (!pool) pool = std::make_shared<RequestBatchState>();
    auto batchState = pool;
    for (auto *r : requests) r->state->batchState = batchState;
#ifdef USE_CUDA
    if (kvMemConfig.enabled && maxBatch > 1 && UsesNativeMtpServingGraphs())
        batchState->RetainTieredBatch(requests.size());
#endif
    // All frames are stack-like RAII scopes. Destroy in reverse construction
    // order, including on exceptions, to restore thread-local dispatch state.
    struct Frames {
        std::vector<std::unique_ptr<ForwardState>> owned;
        ~Frames() { while (!owned.empty()) owned.pop_back(); }
    } storage;
    std::vector<ForwardState*> frames;
    std::vector<BatchedRequest*> drafts;
    std::vector<bool> usedAsyncProposal(requests.size(), false);
    std::vector<DFlashDeviceProposalView> asyncViews(requests.size());
#if defined(USE_CUDA) && !defined(USE_ROCM)
    std::set<void *> waitedProposalEvents;
#endif
    bool adaptive;
    const float minP = DraftMinProbability(&adaptive);
    const bool blockDraft = HasDFlashDraft();
    auto *window = adaptive && std::all_of(requests.begin(), requests.end(), [](const auto *r) {
        return r->verify && !r->config->IsSimpleGreedy();
    }) ? DraftWindow(int(requests.size())) : nullptr;
    const double verifyStart = window && threadTpRank <= 0 ? Qwen4DraftClock() : 0;
    auto *greedyWindow = adaptive && blockDraft && std::all_of(requests.begin(), requests.end(), [](const auto *r) {
        return r->verify && r->config->IsSimpleGreedy();
    }) ? DraftWindow(int(requests.size())) : nullptr;
    if ((minP > 0.f || window || greedyWindow) && (!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave)) {
        // A common prefix keeps all lanes in a single rectangular verification
        // graph. Each position depends only on the preceding proposal prefix.
        int width = std::numeric_limits<int>::max();
        for (auto *r : requests) {
            if (!r->verify) continue;
            auto &mtp = *r->state->mtpState;
            width = greedyWindow ? std::min(width, int(mtp.proposals.size())) :
                ConfidentDrafts(mtp, width, minP, window && blockDraft ? &mtp.draftPeaks : nullptr);
        }
        if (greedyWindow && threadTpRank <= 0 && std::all_of(requests.begin(), requests.end(),
                [](const auto *r) { return bool(r->state->mtpState->dflashSession); })) {
            width = greedyWindow->SelectWidth(int(requests.size()), DraftWidths::Block(width),
                [&](int lane) -> const DraftHistory & {
                    return requests[lane]->state->mtpState->dflashSession->history;
                }, true);
        }
        if (window && blockDraft && threadTpRank <= 0 && std::all_of(requests.begin(), requests.end(),
                [&](const auto *r) { return int(r->state->mtpState->draftPeaks.size()) >= width; })) {
            width = window->BlockWidth(int(requests.size()), width, [&](int lane, int pos) {
                return requests[lane]->state->mtpState->draftPeaks[pos];
            });
        }
#ifdef USE_CUDA
        if (threadTpOwner && threadTpOwner->hasDFlash && attentionDpRank < 0)
            width = threadTpOwner->BroadcastToken(threadTpRank, width);
#endif
        for (auto *r : requests) {
            if (r->verify) r->state->mtpState->proposals.resize(width);
        }
    }
    for (size_t i = 0; i < requests.size(); ++i) {
        auto *r = requests[i];
        r->tokens = Qwen4HostInts(r->input);
        r->positions = Qwen4HostInts(r->position);
        r->state->activeDeviceProposalTokens = nullptr;
        r->state->deferredPinnedPleAdvance = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool pendingInput = threadTpOwner && threadTpOwner->peerMtp &&
            threadTpOwner->pendingDraft.slots[threadTpRank].owner != nullptr;
        if (pendingInput) {
            auto &p = threadTpOwner->pendingDraft;
            const auto &slot = p.slots[threadTpRank];
            AssertInFastLLM(r->verify && requests.size() == 1 && slot.owner == r->state->mtpState,
                "Qwen4 MTP pending proposal belongs to a different request.");
            FastllmCudaCurrentThreadStreamWaitEvent(slot.done);
            if (threadTpRank != 0) FastllmCudaCurrentThreadStreamWaitEvent(p.slots.front().done);
            r->state->activeDeviceProposalTokens = p.deviceTokens;
            r->state->activeDeviceProposalAnchor = r->tokens.front();
        }
#endif
        if (r->verify) {
            auto &mtp = *r->state->mtpState;
            // Capture the requested verifier prefix without shrinking the draft graph.
            if (servingCache && servingCache->preCapturingRows > 1) {
                const size_t width = servingCache->preCapturingRows - 1;
                if (mtp.proposals.size() > width) mtp.proposals.resize(width);
            }
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (dflash && mtp.dflashSession) {
                auto pv = dflash->PendingProposal(*mtp.dflashSession);
                if (pv.pending) {
                    const bool okAsync = HasDeviceEmbedding() && !r->config->IsSimpleGreedy() &&
                        pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && pv.tokensCuda != nullptr &&
                        pv.hostTokens != nullptr && pv.hostIds != nullptr && pv.hostProbs != nullptr &&
                        pv.slots >= int(mtp.proposals.size());
                    if (okAsync) {
                        usedAsyncProposal[i] = true;
                        asyncViews[i] = pv;
                        asyncViews[i].slots = int(mtp.proposals.size());
                        if (pv.readyEvent && waitedProposalEvents.insert(pv.readyEvent).second) {
                            if (requests.size() == 1 && !qwen4DeferredAsyncProposalEvent) {
                                qwen4DeferredAsyncProposalEvent = pv.readyEvent;
                            } else {
                                Qwen4WaitDeferredAsyncProposalEvent();
                                FastllmCudaCurrentThreadStreamWaitEvent(pv.readyEvent);
                            }
                        }
                        if (r->state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                            mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                        }
                        r->state->activeDeviceProposalTokens = pv.tokensCuda;
                        r->state->activeDeviceProposalAnchor = r->tokens.front();
                    } else {
                        if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
                        dflash->MaterializePendingPrefix(*mtp.dflashSession, mtp.proposals);
                    }
                } else {
                    if (!mtp.proposals.empty() && mtp.proposals[0] < 0 &&
                        !mtp.dflashSession->proposal.proposalTokens.empty()) {
                        const auto &tokens = mtp.dflashSession->proposal.proposalTokens;
                        AssertInFastLLM(tokens.size() >= mtp.proposals.size(), "Incomplete DFlash token prefix.");
                        std::copy_n(tokens.begin(), mtp.proposals.size(), mtp.proposals.begin());
                    }
                }
            } else if (threadTpOwner && threadTpRank > 0 && threadTpOwner->sharedAsyncActive &&
                       i < threadTpOwner->sharedAsyncProposals.size() &&
                       threadTpOwner->sharedAsyncProposals[i].pending &&
                       !mtp.proposals.empty() && mtp.proposals[0] < 0) {
                const auto &spv = threadTpOwner->sharedAsyncProposals[i];
                const bool okPeerAsync = !r->config->IsSimpleGreedy() &&
                    spv.tokensCuda != nullptr && spv.slots >= int(mtp.proposals.size());
                if (okPeerAsync) {
                    usedAsyncProposal[i] = true;
                    if (spv.readyEvent && waitedProposalEvents.insert(spv.readyEvent).second) {
                        if (requests.size() == 1 && !qwen4DeferredAsyncProposalEvent) {
                            qwen4DeferredAsyncProposalEvent = spv.readyEvent;
                        } else {
                            Qwen4WaitDeferredAsyncProposalEvent();
                            FastllmCudaCurrentThreadStreamWaitEvent(spv.readyEvent);
                        }
                    }
                    if (r->state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                    r->state->activeDeviceProposalTokens = spv.tokensCuda;
                    r->state->activeDeviceProposalAnchor = r->tokens.front();
                }
            }
#endif
            r->tokens.insert(r->tokens.end(), mtp.proposals.begin(), mtp.proposals.end());
            const int start = r->positions.front();
            r->positions.resize(r->tokens.size());
            std::iota(r->positions.begin(), r->positions.end(), start);
            r->input.CopyFrom(Data(FLOAT32, {1, int(r->tokens.size())},
                std::vector<float>(r->tokens.begin(), r->tokens.end())));
            r->position.CopyFrom(Data(FLOAT32, {1, int(r->positions.size())},
                std::vector<float>(r->positions.begin(), r->positions.end())));
            if (!mtp.targetCheckpointPrepared) {
                const bool deferred = servingCache && servingCache->graphBatchStride > 0;
                CaptureTargetRuntimeCheckpoint(*r->cache, *r->state, mtp.targetCheckpoint, true, !deferred);
                mtp.targetCheckpoint.deferredRecurrentStorage = deferred;
            }
#ifdef USE_CUDA
            if (dflash && requests.size() > 1 && !mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
#endif
            mtp.targetCheckpointPrepared = false;
            mtp.targetCapture.runtimeCheckpoint = &mtp.targetCheckpoint;
        }
        storage.owned.emplace_back(new ForwardState(*this, Qwen4ResidentExperts::Mode(this), 1,
            r->input, r->mask, r->position, *r->cache, *r->config, r->lastTokens, &r->logits,
            r->verify && !blockDraft ? &r->hidden : nullptr, r->verify ? &r->verified : nullptr,
            r->verify ? &r->accepted : nullptr,
            r->verify ? &r->state->mtpState->targetCapture : nullptr,
            !r->verify, false, r->verify, &r->tokens, r->verify, nullptr, nullptr));
        frames.push_back(storage.owned.back().get());
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (pendingInput) frames.back()->work->pendingMtpInput = r;
#endif
        if (servingCache && i < servingCache->nativeMtpVerifiers.size()) {
            frames.back()->work->mtpVerifierSlot = &servingCache->nativeMtpVerifiers[i];
        }
    }
    const int batch = int(frames.size());
    int first = batch;
    // A DP verification wave pairs one target invocation with its peer.
    if ((!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave) &&
        servingCache && servingCache->graphBatchStride > 1 && batch <= maxBatch) {
        const int rows = requests.front()->input.dims[1];
        const bool verify = requests.front()->verify;
        const bool planned = (rows == (verify ? servingCache->verifyLookahead + 1 : 1) ||
            ((minP > 0 || window || greedyWindow) && verify && rows >= 2 && rows <= servingCache->verifyLookahead + 1)) &&
            std::all_of(requests.begin(), requests.end(), [&](const BatchedRequest *request) {
                return request->verify == verify && request->input.dims[1] == rows;
            });
        if (planned) first = ServingCache::GraphBatchPrefix(batch, maxBatch, servingCache->graphBatchStride);
    }
    std::vector<std::vector<int>> outputs;
    if (first == batch) {
        outputs = ForwardTargetBatch(frames, publishKv);
    } else {
        // Commit the two exact target batches in original request order.
        // Publish the parent's KV views after both groups have updated them.
        // The draft below still receives all requests together.
        outputs = ForwardTargetBatch({frames.begin(), frames.begin() + first}, {});
#ifdef USE_CUDA
        qwen4DeferredPleCommit.Flush();
#endif
        auto tail = ForwardTargetBatch({frames.begin() + first, frames.end()}, publishKv);
        for (auto &out : tail) outputs.push_back(std::move(out));
    }
    // Restore the target's exact-projection/GDN scopes before draft execution,
    // just as the single-request ForwardTarget call does.
    frames.clear();
    if (window && threadTpRank <= 0) {
        const int width = int(requests.front()->state->mtpState->proposals.size());
        if (!blockDraft) window->ObserveTime(width, Qwen4DraftClock() - verifyStart);
        for (const auto *r : requests) {
            const auto &accepted = r->accepted;
            const auto n = std::find(accepted.begin(), accepted.end(), 0) - accepted.begin();
            window->ObservePrefix(r->state->mtpState->draftPeaks, int(accepted.size()), int(n));
        }
    }
    auto commitDFlash = [&](BatchedRequest &r) {
        const int committed = int(r.output.size());
        FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
        r.tokens = r.output;
        r.positions.resize(committed);
        r.state->mtpState->pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
    };
    bool anyAsyncDFlash = false;
#ifdef USE_CUDA
    bool ranBatchedDFlash = false;
    if (threadTpOwner && threadTpOwner->hasDFlash) {
        auto &tp = *threadTpOwner;
        if (tp.sharedAsyncActive) {
            const bool alreadySynced = (first == batch) && tp.sharedProposalsSynced &&
                tp.sharedMaterializedProposals.size() == requests.size();
            if (alreadySynced) {
                for (size_t i = 0; i < requests.size(); ++i) {
                    if (!usedAsyncProposal[i]) continue;
                    auto &r = *requests[i];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = tp.sharedMaterializedProposals[i];
                    r.PublishProposalPrefix(eosToken, threadTpRank == 0);
                    if (threadTpRank == 0 && dflash && mtp.dflashSession) {
                        dflash->ClearPendingProposal(*mtp.dflashSession);
                    }
                }
            } else {
                if (threadTpRank == 0) {
                    tp.sharedMaterializedProposals.resize(requests.size());
                    std::set<void *> syncedEvents;
                    for (size_t i = 0; i < requests.size(); ++i) {
                        if (!usedAsyncProposal[i]) continue;
                        auto &r = *requests[i];
                        auto &mtp = *r.state->mtpState;
                        const auto &pv = asyncViews[i];
                        if (pv.readyEvent && syncedEvents.insert(pv.readyEvent).second) {
                            FastllmCudaEventSynchronize(pv.readyEvent);
                        }
                        mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
                        r.PublishProposalPrefix(eosToken);
                        if (dflash && mtp.dflashSession) dflash->ClearPendingProposal(*mtp.dflashSession);
                        tp.sharedMaterializedProposals[i] = mtp.proposals;
                    }
                }
                tp.Barrier();
                if (threadTpRank > 0) {
                    for (size_t i = 0; i < requests.size(); ++i) {
                        if (!usedAsyncProposal[i] || i >= tp.sharedMaterializedProposals.size()) continue;
                        auto &r = *requests[i];
                        auto &mtp = *r.state->mtpState;
                        mtp.proposals = tp.sharedMaterializedProposals[i];
                        r.PublishProposalPrefix(eosToken, false);
                    }
                }
            }
        }
        std::vector<BatchedRequest*> verifyReqs;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &r = *requests[i];
            r.state->activeDeviceProposalTokens = nullptr;
            if (!r.verify) { r.output = outputs[i]; continue; }
            verifyReqs.push_back(&r);
        }
        if (!verifyReqs.empty()) {
            ranBatchedDFlash = true;
            std::vector<QwenDFlashSession*> verifySessions;
            std::vector<int> verifyCommitted;
            std::vector<int> verifyAnchors;
            std::vector<const GenerationConfig*> verifyConfigs;
            verifyCommitted.reserve(verifyReqs.size());
            verifyAnchors.reserve(verifyReqs.size());
            verifyConfigs.reserve(verifyReqs.size());
            int commonDev = tp.devices[threadTpRank];
            for (auto *rp : verifyReqs) {
                auto &r = *rp;
                auto &mtp = *r.state->mtpState;
                r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output, greedyWindow);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                verifyCommitted.push_back(int(r.output.size()));
                verifyAnchors.push_back(r.output.back());
                verifyConfigs.push_back(r.config);
                if (threadTpRank == 0 && dflash) {
                    verifySessions.push_back(mtp.dflashSession.get());
                }
            }
            QwenDFlashRuntime::DraftBatchAsync asyncDraft;
            std::vector<std::vector<int>> batchProposals;
            const bool tp2DraftHead = (tp.devices.size() == 2 || tp.devices.size() == 4) &&
                                      tp.ranks[0]->dflash &&
                                      tp.ranks[0]->dflash->UsesTp2PeerDraftHead(verifyConfigs) &&
                                      !tp.ranks[0]->dflash->UsesGraphTpBackbone();
            const bool canUseWorkerSplitPeers =
                tp.sharedSplitPeerDraftReady && verifyReqs.size() == 1 &&
                !verifyConfigs.empty() && verifyConfigs[0] && !verifyConfigs[0]->IsSimpleGreedy() &&
                !tp2DraftHead && tp.ranks[0]->dflash &&
                tp.ranks[0]->dflash->UsesGraphTpBackbone();
            // Terminal lanes no longer launch a draft. Publish the same active
            // count to every peer before launching either split graph.
            int draftable = 0;
            if (tp2DraftHead || canUseWorkerSplitPeers) {
                const int count = threadTpRank == 0 ? dflash->DraftableAfterCommit(verifySessions, verifyCommitted) : 0;
                draftable = tp.BroadcastToken(threadTpRank, count);
            }
            const bool useWorkerSplitPeers = canUseWorkerSplitPeers && draftable > 0;
            if (!useWorkerSplitPeers) {
                for (auto *rp : verifyReqs) {
                    rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                }
            }
            const uint64_t nextDraftEpoch = useWorkerSplitPeers
                ? (++tp.rankDraftEpoch[threadTpRank]) : 0;
            bool finishedVerifyEarly = false;
            if (threadTpRank == 0 && dflash) {
                {
                    struct EpochGuard {
                        std::atomic<uint64_t> *ep;
                        uint64_t val;
                        ~EpochGuard() { if (ep) ep->store(val, std::memory_order_release); }
                    } draftRel{useWorkerSplitPeers ? &tp.draftLaunchEpoch : nullptr, nextDraftEpoch};
                    Qwen4DraftCaptureScope allowDraft;
                    const int dflashDev = dflash->AppendBatch(*this, verifySessions, verifyCommitted);
                    dflash->SetTp2PeerHeadActive(tp2DraftHead && draftable > 0);
                    dflash->SetSplitPeersLaunched(useWorkerSplitPeers);
                    batchProposals = dflash->DraftBatch(*this, dflashDev, verifySessions, verifyAnchors, verifyConfigs, &asyncDraft);
                    dflash->SetSplitPeersLaunched(false);
                    dflash->SetTp2PeerHeadActive(false);
                }
                if (useWorkerSplitPeers) {
                    for (auto *rp : verifyReqs) {
                        rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                    }
                }
            } else if (threadTpRank > 0 && tp2DraftHead && draftable > 0) {
                const int totalRows = draftable * tp.ranks[0]->dflash->Lookahead();
                tp.ranks[0]->dflash->LaunchTp2PeerDraftHead(tp.devices[threadTpRank], totalRows);
            } else if (threadTpRank > 0 && useWorkerSplitPeers) {
                // Launch peer Draft graph immediately on peerStream (ordered after peer's target
                // verify stream via startEv, and TagU64-synchronized on Layer 0 broadcast).
                const int peerDev = tp.devices[threadTpRank];
                tp.ranks[0]->dflash->LaunchSplitPeerDraftRank(peerDev);
                for (auto *rp : verifyReqs) {
                    rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(peerDev);
                }
                void *l0Ev = tp.ranks[0]->dflash->GetSplitPeerL0DoneEvent(peerDev);
                if (l0Ev) {
                    FastllmCudaSetDevice(peerDev);
                    FastllmCudaCurrentThreadStreamWaitEvent(l0Ev);
                }
                for (auto *r : verifyReqs) {
                    auto &transfer = r->state->mtpState->targetCheckpoint.transfer;
                    if (l0Ev && transfer) transfer->AddStreamWaitEvent(peerDev, l0Ev);
                    commitDFlash(*r);
                }
                finishedVerifyEarly = true;
            }
            qwen4DeferredPleCommit.Flush();
            while (!storage.owned.empty()) storage.owned.pop_back();
            if (!finishedVerifyEarly) {
                for (auto *r : verifyReqs) commitDFlash(*r);
            }
            bool nextSplitPeerDraftReady = tp.sharedSplitPeerDraftReady;
            if (threadTpRank == 0 && dflash) {
                nextSplitPeerDraftReady = dflash->HasSplitPeerDraftReady();
                bool allowAsyncTp = false;
#if !defined(USE_ROCM)
                allowAsyncTp = asyncDraft.active &&
                    asyncDraft.resultsCuda != nullptr && asyncDraft.slots > 0 &&
                    pinnedPleCtx != nullptr &&
                    Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) &&
                    executionMode == ExecutionMode::Gpu &&
                    !kvMemConfig.enabled && !GetKVCacheInCPU() &&
                    GetFastllmEnv().cudaGraph && HasDeviceEmbedding() &&
                    verifyReqs.size() == requests.size() &&
                    std::all_of(verifyReqs.begin(), verifyReqs.end(), [](const BatchedRequest *br) {
                        return br->config && !br->config->IsSimpleGreedy();
                    });
#endif
                if (allowAsyncTp) {
                    dflash->SetBatchPendingProposals(asyncDraft);
                    tp.sharedAsyncProposals.resize(verifyReqs.size());
                    for (size_t k = 0; k < verifyReqs.size(); ++k) {
                        const auto pv = dflash->PendingProposal(*verifySessions[k]);
                        tp.sharedAsyncProposals[k] = {pv.pending, pv.slots, pv.tokensCuda, pv.readyEvent};
                    }
                    tp.sharedAsyncActive = true;
                } else {
                    tp.sharedAsyncActive = false;
                    tp.sharedAsyncProposals.clear();
                    if (asyncDraft.active) {
                        batchProposals = dflash->FinishDraftBatch(asyncDraft);
                    }
                    tp.sharedBatchProposals = std::move(batchProposals);
                }
            }
            tp.Barrier();
            if (threadTpRank == 0 && dflash) {
                tp.sharedSplitPeerDraftReady = nextSplitPeerDraftReady;
            }
            if (tp.sharedAsyncActive) {
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals.assign(tp.sharedAsyncProposals[k].slots, -1);
                }
                anyAsyncDFlash = true;
            } else {
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = tp.sharedBatchProposals[k];
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                }
            }

        } else {
            if (threadTpRank == 0) {
                tp.sharedAsyncActive = false;
                tp.sharedAsyncProposals.clear();
            }
            qwen4DeferredPleCommit.Flush();
        }
    }
#ifndef USE_ROCM
    const bool canAsyncSingleDFlash = pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim);
#else
    const bool canAsyncSingleDFlash = false;
#endif
    if (!ranBatchedDFlash && !threadTpOwner && dflash &&
        (requests.size() > 1 ||
         (requests.size() == 1 &&
          (!canAsyncSingleDFlash ||
           (qwen4::DecodeFusion::Current().groupSingleDraft() && requests[0]->config && !requests[0]->config->IsSimpleGreedy()))))) {
        std::vector<BatchedRequest*> verifyReqs;
        std::vector<QwenDFlashSession*> verifySessions;
        std::vector<int> verifyCommitted;
        std::vector<int> verifyAnchors;
        std::vector<const GenerationConfig*> verifyConfigs;
        bool allSameDev = true;
        int commonDev = -1;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &r = *requests[i];
            if (!r.verify) continue;
            auto &mtp = *r.state->mtpState;
            if (!mtp.dflashSession || mtp.dflashSession->features.empty() ||
                mtp.dflashSession->features.front().dataDevice != CUDA) {
                allSameDev = false;
                break;
            }
            const int d = mtp.dflashSession->features.front().dataDeviceIds.empty()
                ? FastllmCudaGetDevice() : mtp.dflashSession->features.front().dataDeviceIds.front();
            if (commonDev < 0) commonDev = d;
            else if (commonDev != d) { allSameDev = false; break; }
            verifyReqs.push_back(&r);
        }
        if (allSameDev &&
            (verifyReqs.size() > 1 ||
             (verifyReqs.size() == 1 &&
              (!canAsyncSingleDFlash ||
               (qwen4::DecodeFusion::Current().groupSingleDraft() && verifyReqs[0]->config && !verifyReqs[0]->config->IsSimpleGreedy()))))) {
            ranBatchedDFlash = true;
            std::set<void *> syncedProposalEvents;
            for (size_t i = 0; i < requests.size(); ++i) {
                auto &r = *requests[i];
                r.state->activeDeviceProposalTokens = nullptr;
                if (!r.verify) { r.output = outputs[i]; continue; }
#if !defined(USE_ROCM)
                if (usedAsyncProposal[i]) {
                    const auto &pv = asyncViews[i];
                    auto &mtp = *r.state->mtpState;
                    if (pv.readyEvent && syncedProposalEvents.insert(pv.readyEvent).second) {
                        FastllmCudaEventSynchronize(pv.readyEvent);
                    }
                    mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
                    r.PublishProposalPrefix(eosToken);
                    dflash->ClearPendingProposal(*mtp.dflashSession);
                }
#endif
            }
            verifySessions.reserve(verifyReqs.size());
            verifyCommitted.reserve(verifyReqs.size());
            verifyAnchors.reserve(verifyReqs.size());
            verifyConfigs.reserve(verifyReqs.size());
            for (auto *rp : verifyReqs) {
                auto &r = *rp;
                auto &mtp = *r.state->mtpState;
                r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output, greedyWindow);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                mtp.targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                verifySessions.push_back(mtp.dflashSession.get());
                verifyCommitted.push_back(int(r.output.size()));
                verifyAnchors.push_back(r.output.back());
                verifyConfigs.push_back(r.config);
            }
            // 1. Append accepted target hidden features to DFlash KV in one batched GPU step.
            std::optional<Qwen4DraftCaptureScope> dpDraftCapture;
            if (attentionDpRank >= 0) dpDraftCapture.emplace();
            const int dflashDev = dflash->AppendBatch(*this, verifySessions, verifyCommitted);
            // 2. Launch ONE batched DFlash Draft CUDA graph asynchronously BEFORE CPU target
            //    commit prep so Draft runs on GPU while CPU submits FinishTargetVerification
            //    and side-stream linear updates/copies overlap completely behind Draft!
            QwenDFlashRuntime::DraftBatchAsync asyncDraft;
            auto batchProposals = dflash->DraftBatch(*this, dflashDev, verifySessions, verifyAnchors, verifyConfigs, &asyncDraft);
            // 3. Submit all requests' target commits/linear updates onto side streams (waiting
            //    only on verifyReady) while the batched Draft CUDA graph executes on GPU.
            for (auto *r : verifyReqs) commitDFlash(*r);
            // 4. Leave batched Draft in flight asynchronously when next verify can
            //    read proposal tokens directly on GPU, overlapping all CPU scheduler
            //    + PrepareBatchGraph work behind DraftGraph!
            bool allowAsyncBatchOut = false;
#if !defined(USE_ROCM)
            allowAsyncBatchOut = asyncDraft.active &&
                asyncDraft.resultsCuda != nullptr && asyncDraft.slots > 0 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && threadTpRank < 0 && !threadTpState &&
                (executionMode == ExecutionMode::Gpu || BatchGraph::LocalHybridTarget(*this)) && !kvMemConfig.enabled &&
                !GetKVCacheInCPU() && GetFastllmEnv().cudaGraph && HasDeviceEmbedding() && verifyReqs.size() == requests.size() &&
                std::all_of(verifyReqs.begin(), verifyReqs.end(), [](const BatchedRequest *br) {
                    return br->config && !br->config->IsSimpleGreedy();
                });
#endif
            if (allowAsyncBatchOut) {
                const int slots = asyncDraft.slots;
                dflash->SetBatchPendingProposals(asyncDraft);
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &mtp = *verifyReqs[k]->state->mtpState;
                    mtp.proposals.assign(slots, -1);
                }
                anyAsyncDFlash = true;
            } else {
                if (asyncDraft.active) {
                    batchProposals = dflash->FinishDraftBatch(asyncDraft);
                }
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = std::move(batchProposals[k]);
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->Synchronize();
                    }
                }
            }
            if (pleDiskReader != nullptr && pleLayer >= 0 && !verifyReqs.empty() &&
                pleNgramDiskWeight.isDiskWeight && pleNgramDiskWeight.dataType == DataType::FP8_E4M3) {
                std::vector<int32_t> prefetchRows;
                size_t totalToks = 0;
                for (auto *rp : verifyReqs) totalToks += 1 + rp->state->mtpState->proposals.size();
                prefetchRows.reserve(totalToks * ngramHeads);
                auto batchPrefetch = std::make_shared<MtpRuntimeState::DiskPlePrefetchBatch>();
                batchPrefetch->requests = verifyReqs.size();
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.plePrefetchTokens.clear();
                    mtp.plePrefetchTokens.reserve(1 + mtp.proposals.size());
                    mtp.plePrefetchTokens.push_back(r.output.back());
                    mtp.plePrefetchTokens.insert(mtp.plePrefetchTokens.end(),
                        mtp.proposals.begin(), mtp.proposals.end());
                    int p1 = r.state->previousToken1 < 0 ? eosToken : r.state->previousToken1;
                    int p2 = r.state->previousToken2 < 0 ? eosToken : r.state->previousToken2;
                    mtp.plePrefetchP1 = p1;
                    mtp.plePrefetchP2 = p2;
                    mtp.plePrefetchSlot = k;
                    for (int tok : mtp.plePrefetchTokens) {
                        AppendPLEDiskRows(tok, p1, p2, prefetchRows);
                    }
                    mtp.plePrefetchBatch = batchPrefetch;
                }
                batchPrefetch->ticket = pleDiskReader->ReadAsync(prefetchRows);
            }
        }
    }
    if (!ranBatchedDFlash)
#endif
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &r = *requests[i];
        r.state->activeDeviceProposalTokens = nullptr;
        if (!r.verify) { r.output = outputs[i]; continue; }
        auto &mtp = *r.state->mtpState;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (usedAsyncProposal[i]) {
            const auto &pv = asyncViews[i];
            mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
            r.PublishProposalPrefix(eosToken);
            dflash->ClearPendingProposal(*mtp.dflashSession);
        }
#endif
        r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output, greedyWindow);
        const int committed = int(r.output.size());
        if (dflash) {
            bool allowAsyncDraft = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            allowAsyncDraft = requests.size() == 1 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && !r.config->IsSimpleGreedy() &&
                threadTpRank < 0 && !threadTpState && executionMode == ExecutionMode::Gpu &&
                !kvMemConfig.enabled && !GetKVCacheInCPU() && GetFastllmEnv().cudaGraph &&
                HasDeviceEmbedding();
#endif
            // Record verify completion BEFORE Draft so target linear updates & full-accept
            // copies run immediately on the side stream overlapped with Draft!
#ifdef USE_CUDA
            if (!mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            mtp.targetCheckpoint.transfer->MarkVerifyReady(FastllmCudaGetDevice());
#endif
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committed, r.output.back(), *r.config, allowAsyncDraft);
            commitDFlash(r);
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const auto pv = dflash->PendingProposal(*mtp.dflashSession);
            if (pv.pending && pv.slots > 0) {
                mtp.proposals.assign(pv.slots, -1);
                anyAsyncDFlash = true;
            } else if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
#endif
        } else {
            const int length = mtp.targetCheckpoint.keyLengths[kvCacheId] + committed;
            const bool due = r.outputEnd || (!kvMemConfig.enabled && r.config->causalServingCache &&
                length - r.state->lastPrefixSnapshotLen >= RecurrentPrefixInterval(GetPageLen()) && CanRecordPrefixSnapshot());
            // Only a common boundary can change the TP draft collective sequence.
            const bool save = ThreadTpAllTrue(due);
#if defined(USE_CUDA) && !defined(USE_ROCM)
            // The native draft owns independent KV. Submit it from the accepted
            // hidden rows while the CPU restores the target checkpoint.
            const bool overlap = !save && requests.size() == 1 && threadTpOwner && threadTpOwner->peerMtp &&
                !r.config->IsSimpleGreedy() && minP == 0.f && !window && Qwen4MtpDraftsPerStep() >= 3 &&
                UsesNativeMtpServingGraphs() && GetFastllmEnv().cudaGraph &&
                ThreadTpAllTrue(r.hidden.cudaDataBorrowed && executionMode == ExecutionMode::Gpu &&
                    !threadTpOwner->hybrid.hostMoe && mtp.key.dims.size() == 3 &&
                    !r.state->UsesMediaPositions() && !kvMemConfig.enabled);
            if (overlap) {
                auto &capture = mtp.targetCapture;
                if (committed < int(r.tokens.size()) && !capture.usedDeferredLinearCommit && capture.commitPlan)
                    capture.commitPlan->SubmitLocalPrefix(&mtp.targetCheckpoint, committed);
                BatchedRequest draft;
                draft.state = r.state;
                draft.config = r.config;
                draft.tokens = r.output;
                draft.positions.assign(r.positions.begin(), r.positions.begin() + committed);
                Qwen4BatchView(draft.hidden, r.hidden, 0, committed);
                draft.overlapDraft = true;
                GenerateMtpProposalBatch({&draft});
            }
#endif
            FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
            r.tokens = r.output;
            r.positions.resize(committed);
            if (save) {
                r.hidden.Resize({1, committed, r.hidden.dims.back()});
                RecordMtpBoundary(*r.cache, *r.state, *r.config, r.hidden, r.tokens, r.positions, r.outputEnd);
            }
            mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
            if (save && r.outputEnd) continue;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (overlap) {
                auto &slot = threadTpOwner->pendingDraft.slots[threadTpRank];
                if (slot.owner) {
                    if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    FastllmCudaEventRecordCurrentThread(slot.done);
                }
                return;
            }
#endif
            if (committed < r.hidden.dims[1]) {
                Data prefix;
                Split(r.hidden, 1, 0, committed, prefix);
                r.hidden.CopyFrom(prefix);
            }
            drafts.push_back(&r);
        }
    }
    if (blockDraft) {
        for (auto *r : requests) {
            if (r->verify)
                MaybeRecordPrefixSnapshot(*r->cache, *r->state, r->config->input_token_length, r->outputEnd);
        }
    }
    bool batchDraft = !threadTpOwner;
#ifdef USE_CUDA
    // Mapped embeddings can feed the single-lane TP draft graph. Keep
    // the same full-vocabulary argmax for greedy sampling.
    const bool singleTpDraft = drafts.size() == 1 && threadTpOwner && threadTpOwner->fusedMtp &&
        UsesNativeMtpServingGraphs() && GetFastllmEnv().cudaGraph;
    if (threadTpOwner && (drafts.size() > 1 || singleTpDraft)) {
        const bool greedyGraph = singleTpDraft && drafts.front()->config->IsSimpleGreedy() &&
            kvMemConfig.enabled && embeddingRegistration &&
            threadTpOwner->vocabSize > 0 && mtpDraftSubsetIds.empty() && minP == 0.f &&
            !Qwen4TensorDumpDirectory() && RequestBatchState::UseIndirectQsa(*this, {}, drafts);
        batchDraft = ThreadTpAllTrue(Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu &&
            std::all_of(drafts.begin(), drafts.end(), [&](const auto *r) {
                return (greedyGraph || !r->config->IsSimpleGreedy()) && r->positions.size() == r->tokens.size() &&
                       r->state->mtpState->key.dims.size() == 3;
            }));
    }
#endif
    if (!batchDraft) {
        for (auto *r : drafts)
            GenerateMtpProposals(*r->state->mtpState, *r->config, r->hidden, r->tokens, r->positions,
                                 drafts.size() == 1 ? window : nullptr);
    } else if (!drafts.empty()) GenerateMtpProposalBatch(drafts, window);
#ifdef USE_CUDA
    // PrepareForward consumes a per-request ticket before the verifier is
    // batched. Reuse that path so shortened proposals and reordered lanes
    // are checked against the actual hashed rows before use.
    if (batchDraft && threadTpOwner && threadTpRank == 0 && kvMemConfig.enabled && pleDiskReader && pleLayer > 0) {
        for (auto *r : drafts) {
            auto &state = *r->state;
            const auto &ids = state.mtpState->proposals;
            if (r->outputEnd || r->output.empty() || ids.empty() || !state.pleHint.tokens.empty()) continue;
            int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
            int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
            std::vector<int32_t> rows;
            rows.reserve((1 + ids.size()) * ngramHeads);
            AppendPLEDiskRows(r->output.back(), p1, p2, rows);
            for (int token : ids) AppendPLEDiskRows(token, p1, p2, rows);
            state.pleHint.read = pleDiskReader->ReadAsync(rows);
        }
    }
    // Publish request state, including speculative rollback, without draining
    // the independent expert-admission stream. When async DFlash drafting is in
    // flight on GPU, PublishDecodeServingCache records a lightweight event so
    // the next Verify overlaps cleanly behind Draft with zero CPU wait.
    if (!anyAsyncDFlash && threadTpRank < 0) {
        FastllmCudaSyncCurrentThreadStream();
    }
#endif
    // A round whose incoming draft finished synchronously during prefill while
    // its outgoing draft stays asynchronous omits the draft pass latency.
    if (window && blockDraft && threadTpRank <= 0) {
        const bool asyncHalfRound = anyAsyncDFlash &&
            std::none_of(usedAsyncProposal.begin(), usedAsyncProposal.end(), [](bool used) { return used; });
        if (!asyncHalfRound)
            window->ObserveTime(int(requests.front()->accepted.size()), Qwen4DraftClock() - verifyStart);
    }
}

std::vector<int> Qwen4ExpModel::RunMtpDraftBatch(
        const std::vector<BatchedRequest*> &requests, const std::vector<Data*> &hidden,
        std::vector<Data> &nextHidden, std::vector<float> &probabilities,
        const Data *deviceIds, float *nextEmbeddingIds, float *peaks, BatchGraph *&continuation) {
    ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
    Data localHidden, localEmbeddings;
#ifdef USE_CUDA
    auto sampleTp = [&](Data &logits) {
        probabilities.assign(requests.size(), 1);
        if (requests.size() == 1 && !requests.front()->state->mtpState->sampleProposal) {
            int token = -1;
            AssertInFastLLM(threadTpOwner->TrySampleLogits(threadTpRank, logits, GenerationConfig(), 0, token),
                "Qwen4 TP greedy draft selection failed.");
            return std::vector<int>{token};
        }
        std::vector<MtpRuntimeState*> states;
        states.reserve(requests.size());
        for (auto *request : requests) states.push_back(request->state->mtpState.get());
        return SampleThreadTpMtpBatch(states, logits, peaks);
    };
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (continuation) {
        // The previous sampling readback has completed. The same one-row graph
        // owns its inputs for the rest of this proposal. Only the coordinates,
        // sampled ID and feedback activation change between launches.
        auto &g = *continuation;
        auto &lane = *g.requests.front();
        auto &a = lane.attention;
        auto &mtp = *requests.front()->state->mtpState;
        lane.previous = mtp.key.dims[1];
        const float pos = requests.front()->positions.back();
        lane.posUpload.Upload(a.positionIds, &pos, sizeof(pos));
        BatchGraph::FillDecodeMeta(a.pinnedDecodeMeta, false, lane.previous, 1, indexerBudget, indexerCompressRatio);
        if (threadTpOwner) {
            const float token = requests.front()->tokens.front();
            g.tokenUpload.Upload(g.tokenUpload.storage, &token, sizeof(token));
        } else {
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.tokenUpload.storage.cudaData, deviceIds->cudaData, sizeof(float)), "Qwen4 MTP token staging failed.");
        }
        AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                a.decodeMeta.cudaData, a.pinnedDecodeMeta, 2 * sizeof(int32_t)) &&
            FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.hidden.cudaData, g.finalHidden.cudaData, g.hidden.GetBytes()) &&
            g.complete.Launch(), "Qwen4 MTP continuation replay failed.");
        FinishBatchGraph(g, {}, requests);
        nextHidden.resize(1);
        Qwen4BatchView(nextHidden.front(), g.finalHidden, 0, 1);
        if (threadTpOwner) return sampleTp(g.logits);
        probabilities.resize(1);
        SampleMtpDraftLogits(mtp, g.logits, true, mtp.proposalCount, nextEmbeddingIds, peaks);
        return {-1};
    }
#endif
#ifdef USE_CUDA
    for (auto *r : requests) {
        Data position(FLOAT32, {1, (int)r->positions.size()},
            std::vector<float>(r->positions.begin(), r->positions.end()));
        r->position.CopyFrom(position);
    }
    const auto draftRows = [&](size_t i) {
        return requests[i]->DraftGraphRows(hidden[i]->dims[1]);
    };
    auto &pool = *requests.front()->state->batchState;
    const int rowsPerRequest = draftRows(0);
    bool indirect = UsesNativeMtpServingGraphs() && RequestBatchState::UseIndirectQsa(*this, {}, requests) &&
        requests.size() <= size_t(qwen4::BatchQsaPackCapacity()) &&
        qwen4::CanBatchQsa(*hidden.front(), dataType, indexerKvHeads, head_dim);
    for (size_t i = 1; indirect && i < requests.size(); ++i) indirect = draftRows(i) == rowsPerRequest;
    BatchGraph *graph = nullptr;
    if (ThreadTpAllTrue(indirect)) {
        // All draft steps with this shape execute the same layer. The sampler owns
        // the per-step RNG and proposal slot outside the graph.
        const bool shortQsa = RequestBatchState::ShortQsa(*this, requests.size(), rowsPerRequest) &&
            std::all_of(requests.begin(), requests.end(), [&](const auto *r) {
                const auto &key = r->state->mtpState->key;
                return key.dims.size() == 3 && qwen4::QsaFitsIndexBudget(key.dims[1], rowsPerRequest, indexerBudget);
            });
        auto &owned = pool.Select(0, RequestBatchState::IndirectKey(requests.size(), rowsPerRequest),
                                  maxBatch, nullptr, shortQsa);
        if (ThreadTpAllTrue(PrepareBatchGraph(owned, {}, requests, hidden, 0, -1, nullptr, false, true)))
            graph = owned.get();
    }
    if (!graph) {
        RequestBatchState::Key key;
        for (size_t i = 0; i < requests.size(); ++i) {
            key.push_back(uint64_t(uintptr_t(requests[i]->state)));
            key.push_back(draftRows(i));
        }
        // The proposal destination and RNG are outside the graph. KVMem needs
        // the request addresses in the key, but all continuation steps can
        // replay the same one-row graph for this set of refill tables.
        const bool tiered = kvMemConfig.enabled && UsesNativeMtpServingGraphs();
        const int phase = tiered ? 0 : int(requests.front()->state->mtpState->proposals.size());
        auto &owned = pool.Select(phase, key, maxBatch, nullptr, false,
                                  tiered ? servingCache->verifyLookahead + 1 : 0);
        if (ThreadTpAllTrue(PrepareBatchGraph(owned, {}, requests, hidden))) graph = owned.get();
    }
    if (graph && threadTpOwner && !ThreadTpAllTrue(!graph->changed) && !graph->changed) graph->Reset();
    auto &targetHidden = graph ? graph->hidden : localHidden;
    auto &embeddings = graph ? graph->embeddings : localEmbeddings;
#else
    constexpr bool graph = false;
    auto &targetHidden = localHidden; auto &embeddings = localEmbeddings;
#endif
    std::vector<int> starts(requests.size());
    std::vector<float> tokens;
    int rows = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto &source = requests[i]->tokens;
        starts[i] = rows;
        int span = int(source.size());
#ifdef USE_CUDA
        if (graph) span = graph->requests[i]->rows;
#endif
        rows += span;
        if (!deviceIds) {
            tokens.insert(tokens.end(), source.begin(), source.end());
            if (span > int(source.size())) tokens.resize(rows, source.back());
        }
    }
    if (!graph) Qwen4BatchPack(hidden, targetHidden);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    const bool fusedDraft = graph && threadTpOwner && threadTpOwner->fusedMtp && requests.size() == 1;
    const bool peerDraft = fusedDraft && threadTpOwner->peerMtp;
    const bool localDraft = graph && !threadTpOwner && threadTpRank < 0 && deviceMap.size() == 1 &&
        Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu;
    const auto *table = (localDraft || (fusedDraft && !deviceIds)) && HasDeviceEmbedding()
        ? &weight[languagePrefix + "embed_tokens.weight"] : nullptr;
    const bool captureEmbedding = table && RequestBatchState::CanCaptureDraftEmbedding(*table, graph->device);
    if (captureEmbedding) {
        auto &upload = graph->tokenUpload;
        upload.device = graph->device;
        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(upload.storage, FLOAT32, {1, rows}, graph->device),
            "Qwen draft token staging failed");
        if (deviceIds) {
            AssertInFastLLM(deviceIds->Count(0) == rows && deviceIds->dataType == FLOAT32 &&
                deviceIds->dataDevice == CUDA && deviceIds->dataDeviceIds == table->dataDeviceIds &&
                FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    upload.storage.cudaData, deviceIds->cudaData, rows * sizeof(float)),
                "Qwen draft device token staging failed");
        } else {
            upload.Upload(upload.storage, tokens.data(), rows * sizeof(float));
        }
    } else
#endif
    {
        if (deviceIds) {
            AssertInFastLLM(deviceIds->Count(0) == rows, "Qwen MTP device token shape mismatch");
            RunMtpEmbedding(*deviceIds, localEmbeddings);
        } else {
            Data tokenIds(FLOAT32, {1, rows}, tokens);
            RunMtpEmbedding(tokenIds, localEmbeddings);
        }
#ifdef USE_CUDA
        if (graph && localEmbeddings.dataDevice == CPU)
            localEmbeddings.ToDevice(CUDA, std::vector<int>{graph->device});
        if (graph) AssertInFastLLM(Qwen4PrepareDecodeGraphTensor(embeddings, localEmbeddings, graph->device),
            "Qwen batch draft embedding staging failed");
#endif
    }
    Data localAfter, localInput, localInjection, localOutput, localMultiHidden, localLogits;
#ifdef USE_CUDA
    auto &afterAttention = graph ? graph->layers[block_cnt].afterAttention : localAfter;
    auto &mlpInput = graph ? graph->layers[block_cnt].input : localInput;
    auto &mlpInjection = graph ? graph->layers[block_cnt].injection : localInjection;
    auto &mlpOutput = graph ? graph->layers[block_cnt].output : localOutput;
    auto &multiHidden = graph ? graph->finalHidden : localMultiHidden;
    auto &logits = graph ? graph->logits : localLogits;
#else
    auto &afterAttention = localAfter; auto &mlpInput = localInput;
    auto &mlpInjection = localInjection; auto &mlpOutput = localOutput;
    auto &multiHidden = localMultiHidden; auto &logits = localLogits;
#endif
    if (!threadTpOwner) PrepareMtpDraftSubsetHead();
    const bool useSubset = !threadTpOwner && !mtpDraftSubsetIds.empty();
    if (!useSubset) PrepareMtpDraftLmHeadWeight();
    HybridMoeDecodeGroup expertStep;
#ifdef USE_CUDA
    if (graph && graph->complete) {
        expertStep.Begin(graph->device, draftMoePlan.weights->data(), draftMoePlan.weights->size(), num_experts_per_tok);
        AssertInFastLLM(graph->complete.Launch(), "Qwen cross-request draft graph replay failed");
    } else
#endif
    {
#ifdef USE_CUDA
    if (graph) graph->Begin();
#ifndef USE_ROCM
    const bool fuseDraftHc = (fusedDraft || localDraft) &&
        qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, fusedDraft);
#endif
#endif
    auto prefixBody = [&] {
    Data normalizedEmbeds, projectedEmbeds, normalizedHidden, projectedHidden;
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!(captureEmbedding && (peerDraft || localDraft) && rows == 1 && hcCount == 4 &&
          qwen4::TryFusedMtpInput(graph->tokenUpload.storage, *table, targetHidden,
              weight["mtp.pre_fc_norm_embedding.weight"], weight["mtp.pre_fc_norm_hidden.weight"],
              weight["mtp.fc_embedding.weight"], weight["mtp.fc_hidden.weight"], rms_norm_eps,
              normalizedHidden, projectedHidden))) {
    if (captureEmbedding) RunMtpEmbedding(graph->tokenUpload.storage, embeddings);
#endif
    RMSNorm(embeddings, weight["mtp.pre_fc_norm_embedding.weight"], rms_norm_eps, normalizedEmbeds);
    Linear(normalizedEmbeds, weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
    RMSNorm(targetHidden, weight["mtp.pre_fc_norm_hidden.weight"], rms_norm_eps, normalizedHidden);
    normalizedHidden.Reshape({1, rows * hcCount, embed_dim});
    Linear(normalizedHidden, weight["mtp.fc_hidden.weight"], Data(), projectedHidden);
    projectedHidden.Reshape({1, rows, hcCount, embed_dim});
    projectedEmbeds.Reshape({1, rows, 1, embed_dim});
    Qwen4CastLike(projectedEmbeds, projectedHidden);
    RepeatAddTo(projectedHidden, projectedEmbeds, 2, hcCount);
    projectedHidden.Reshape({1, rows, hcCount * embed_dim});
#if defined(USE_CUDA) && !defined(USE_ROCM)
    }
#endif
    const std::string prefix = "mtp.layers.0.";
    Data attentionInput, attentionInjection;
    const std::string attnHc = prefix + "attn_hyper_connection.";
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!fuseDraftHc || !qwen4::TryFusedDecodeHyperMix(
            projectedHidden, nullptr, nullptr, nullptr,
            weight[attnHc + "hc_norm.weight"], weight[attnHc + "input_mix_weight_down.weight"],
            weight[attnHc + "input_mix_weight_up.weight"], &weight[attnHc + "block_inject_weight.weight"],
            nullptr, attentionInput, &attentionInjection, dataType, hcCount, rms_norm_eps, graph->device, fusedDraft))
#endif
        HyperRead(projectedHidden, attnHc, attentionInput, &attentionInjection, nullptr, nullptr, nullptr, dataType);
    Data typedAttention, projectionValues[3];
    Qwen4AttentionInput(attentionInput, typedAttention, dataType);
    FullAttentionProjections projections{&projectionValues[0], &projectionValues[1], &projectionValues[2]};
    std::vector<Data> projectedParts(requests.size()), attentionParts(requests.size()), injectionParts(requests.size());
    std::vector<Data*> projectedPointers, attentionPointers, injectionPointers;
    Data packedAttention;
    bool batchedQsa = false;
#ifdef USE_CUDA
    if (graph) {
        std::vector<FullAttentionGraphRequest> batch;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &mtp = *requests[i]->state->mtpState;
            auto &a = *graph->requests[i];
            batch.push_back({&mtp.key,&mtp.value,&mtp.attentionState,&a.attention,
                &a.attention.verification,a.rows});
        }
        batchedQsa = RunFullAttentionBatchGraph(block_cnt, prefix + "self_attn.", typedAttention,
            batch, projections, packedAttention, false, nullptr,
            graph->QsaPackDevice(block_cnt), graph->QsaMaxCap(block_cnt));
        AssertInFastLLM(batchedQsa || !graph->indirectVerify, "Qwen indirect MTP draft QSA failed");
    }
#endif
    if (!batchedQsa) ProjectFullAttention(prefix+"self_attn.",typedAttention,projections);
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &r = *requests[i];
        auto &mtp = *r.state->mtpState;
#ifdef USE_CUDA
        const int sequence = graph ? graph->requests[i]->rows : r.tokens.size();
#else
        const int sequence = r.tokens.size();
#endif
        Data part, output;
        Qwen4BatchView(part, attentionInput, starts[i], sequence);
        Data position;
        if (!graph) {
            Data hostPosition(FLOAT32, {1, sequence}, std::vector<float>(r.positions.begin(), r.positions.end()));
            position.CopyFrom(hostPosition); position.ToDevice(part.dataDevice, part.dataDeviceIds);
        }
        Data mask;
        Data slices[3], unprojected;
        for (int j = 0; j < 3; ++j)
            Qwen4BatchView(slices[j], projectionValues[j], starts[i], sequence);
        FullAttentionProjections prepared{&slices[0], &slices[1], &slices[2]};
#ifdef USE_CUDA
        if (batchedQsa) {
            Qwen4BatchView(unprojected,packedAttention,starts[i],sequence);
        } else if (graph) {
            auto &a = *graph->requests[i];
            AssertInFastLLM(RunFullAttentionGraph(block_cnt, prefix + "self_attn.", part,
                mtp.key, mtp.value, mtp.attentionState, &a.attention, graph->device, a.width,
                false, true, &a.attention.verification, output, &prepared, &unprojected),
                "Qwen batch draft graph attention failed");
        } else
#endif
        RunFullAttentionWithPrefix(block_cnt, prefix + "self_attn.", part, mask, position,
            true, mtp.key, mtp.value, mtp.attentionState, output, nullptr, 0, &prepared, &unprojected);
#ifdef USE_CUDA
#ifndef USE_ROCM
        if ((fusedDraft || localDraft) && sequence == 1 && batchedQsa) {
            // A continuation has no padding. All three owners live through the pack below.
            Qwen4BatchView(projectedParts[i], projectedHidden, starts[i], 1);
            Qwen4BatchView(injectionParts[i], attentionInjection, starts[i], 1);
            Qwen4BatchView(attentionParts[i], packedAttention, starts[i], 1);
        } else
#endif
        if (graph) {
            const auto *validRows = (const int32_t*)graph->requests[i]->attention.decodeMeta.cudaData + 1;
            Data projectedView, injectionView;
            Qwen4BatchView(projectedView, projectedHidden, starts[i], sequence);
            Qwen4BatchView(injectionView, attentionInjection, starts[i], sequence);
            AssertInFastLLM(FastllmCudaQwen4LastValidRow(projectedView, validRows, projectedParts[i]) &&
                FastllmCudaQwen4LastValidRow(injectionView, validRows, injectionParts[i]) &&
                FastllmCudaQwen4LastValidRow(unprojected, validRows, attentionParts[i]),
                "Qwen batch draft last-row gather failed");
        } else
#endif
        {
        Qwen4BatchView(projectedParts[i], projectedHidden, starts[i] + sequence - 1, 1);
        Qwen4BatchView(injectionParts[i], attentionInjection, starts[i] + sequence - 1, 1);
        Split(unprojected, 1, sequence - 1, sequence, attentionParts[i]);
        }
        projectedPointers.push_back(&projectedParts[i]);
        attentionPointers.push_back(&attentionParts[i]);
        injectionPointers.push_back(&injectionParts[i]);
    }
    Data projected, attention, injection;
    Qwen4BatchPack(projectedPointers, projected);
    Data unprojected;
    Qwen4BatchPack(attentionPointers, unprojected);
    Data &outProj = weight[prefix + "self_attn.o_proj.weight"];
    const std::string mlpHc = prefix + "mlp_hyper_connection.";
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (fuseDraftHc) Qwen4BatchPack(injectionPointers, injection);
    if (!fuseDraftHc || !qwen4::TryFusedDecodeHyperMix(
            projected, &unprojected, &outProj, &injection,
            weight[mlpHc + "hc_norm.weight"], weight[mlpHc + "input_mix_weight_down.weight"],
            weight[mlpHc + "input_mix_weight_up.weight"], &weight[mlpHc + "block_inject_weight.weight"],
            &afterAttention, mlpInput, &mlpInjection, FLOAT32, hcCount, rms_norm_eps, graph->device, fusedDraft))
#endif
    {
        Linear(unprojected, outProj, Data(), attention);
        ThreadTpAllReduce(attention);
        if (injection.dims.empty()) Qwen4BatchPack(injectionPointers, injection);
        HyperRead(projected, mlpHc, mlpInput, &mlpInjection, &attention, &injection, &afterAttention);
    }
#ifdef USE_CUDA
    if (graph) graph->Route(*this, draftMoePlan, graph->layers[block_cnt]);
#endif
    };
#ifdef USE_CUDA
    if (graph) graph->Dense(0, prefixBody); else
#endif
    prefixBody();
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (mlpInput.dataDevice == CUDA)
        expertStep.Begin(FastllmCudaGetDevice(), draftMoePlan.weights->data(), draftMoePlan.weights->size(), num_experts_per_tok);
#endif
#ifdef USE_CUDA
    if (graph) graph->Experts(*this, 1, draftMoePlan, graph->layers[block_cnt],
        requests.front()->state->batchState->experts[block_cnt]); else
#endif
    RunMoE(draftMoePlan, mlpInput, mlpOutput, true, nullptr, nullptr, {},
        &requests.front()->state->batchState->experts[block_cnt]);
    auto tail = [&] {
#ifdef USE_CUDA
    if (graph) graph->Join(graph->layers[block_cnt]);
#endif
    Data sampleHidden;
    const std::string mixer = "mtp.hyper_connection_mixer.";
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!fuseDraftHc || mlpOutput.dataType != FLOAT32 || !qwen4::TryFusedDecodeHyperMix(
            afterAttention, &mlpOutput, nullptr, &mlpInjection,
            weight[mixer + "hc_norm.weight"], weight[mixer + "input_mix_weight_down.weight"],
            weight[mixer + "input_mix_weight_up.weight"], nullptr, &multiHidden,
            sampleHidden, nullptr, FLOAT32, hcCount, rms_norm_eps, graph->device, false))
#endif
        HyperRead(afterAttention, mixer, sampleHidden, nullptr, &mlpOutput, &mlpInjection, &multiHidden);
    ProjectMtpDraftLogits(sampleHidden, useSubset, logits);
    };
#ifdef USE_CUDA
    if (graph) { graph->Dense(2, tail); graph->Seal("draft", rows); } else
#endif
    tail();
    }
#ifdef USE_CUDA
    if (graph) FinishBatchGraph(*graph, {}, requests);
#ifndef USE_ROCM
    if (peerDraft && graph->indirectVerify && requests.front()->state->mtpState->sampleProposal &&
        UsesNativeMtpServingGraphs() &&
        requests[0]->state->mtpState->proposalCount == 0 && !requests[0]->state->mtpState->collectDraftPeak &&
        Qwen4MtpDraftsPerStep() >= 3 &&
        threadTpOwner->TryDraftChain(*this, requests, *graph, Qwen4MtpDraftsPerStep())) return {};
    // Never retain a graph across proposal windows. The first (padded)
    // step establishes the rollback checkpoint. Arm the continuation only
    // after a real single-row step with a fixed, fully reserved KVMem index.
    const bool localContinuation = localDraft && peaks && deviceIds && RequestBatchState::CanRebindKvMem(*this);
    const bool tpContinuation = peerDraft && !requests.front()->state->mtpState->proposals.empty();
    if (rows == 1 && captureEmbedding && (localContinuation || tpContinuation) && graph->complete &&
        graph->indirectVerify && kvMemConfig.enabled && graph->requests.front()->attention.pinnedDecodeMeta &&
        graph->finalHidden.dims == graph->hidden.dims && graph->finalHidden.dataType == graph->hidden.dataType &&
        graph->requests.front()->attention.decodeMeta.Count(0) == 2) {
        auto &mtp = *requests.front()->state->mtpState;
        const int64_t end = int64_t(mtp.key.dims[1]) + Qwen4MtpDraftsPerStep() - int(mtp.proposals.size()) - 1;
        const auto blocks = mtp.attentionState.indexerBlockKeyTensors.find(block_cnt);
        if (UsesDirectKvMemIndex(mtp.attentionState) && !mtp.attentionState.UsesMediaPositions() &&
            blocks != mtp.attentionState.indexerBlockKeyTensors.end() && blocks->second &&
            mtp.key.kvMemCache && mtp.value.kvMemCache && end <= Qwen4AxisCapacity(mtp.key, 1) &&
            end <= Qwen4AxisCapacity(mtp.value, 1) &&
            end <= int64_t(Qwen4AxisCapacity(*blocks->second, 0)) * indexerCompressRatio) continuation = graph;
    }
#endif
#endif
    nextHidden.resize(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        Split(multiHidden, 1, i, i + 1, nextHidden[i]);
    }
#ifdef USE_CUDA
    if (threadTpOwner && kvMemConfig.enabled && requests.size() == 1 && !requests.front()->state->mtpState->proposals.empty() &&
        !ThreadTpAllTrue(continuation != nullptr)) continuation = nullptr;
    if (threadTpOwner) return sampleTp(logits);
#endif
    probabilities.assign(requests.size(), 1);
    std::vector<int> result(requests.size(), -1);
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &mtp = *requests[i]->state->mtpState;
        Data row;
        Qwen4BatchView(row, logits, i, 1);
#ifdef USE_CUDA
        if (mtp.sampleProposal) {
            SampleMtpDraftLogits(mtp, row, true, mtp.proposalCount,
                nextEmbeddingIds ? nextEmbeddingIds + i : nullptr, peaks ? peaks + i : nullptr);
            continue;
        }
#endif
        Data top;
        TopK(row, top, 1); top.ToDevice(CPU);
        auto *values = reinterpret_cast<float*>(top.cpuData);
        result[i] = int(values[0] + 1e-3f);
        if (useSubset) result[i] = mtpDraftSubsetIds.at(result[i]);
        if (mtp.collectDraftPeak) probabilities[i] = Qwen4TopProbability(row, values[1]);
    }
#ifdef USE_CUDA
    // Queue sampling for the whole batch before any host readback.
    if (!nextEmbeddingIds) {
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &mtp = *requests[i]->state->mtpState;
            if (mtp.sampleProposal)
                FastllmCudaCopyFromDeviceToHost(&result[i],
                    static_cast<int*>(mtp.sampledTokenIds.cudaData) + mtp.proposalCount - 1, sizeof(int));
        }
    }
#endif
    return result;
}

#if defined(USE_CUDA) && !defined(USE_ROCM)
// The first proposal consumes all accepted rows and establishes the rollback
// checkpoint. The remaining proposals share one single-row QSA graph. Reserve
// the full suffix once so no page table or graph input moves between launches.
bool Qwen4ExpModel::ThreadTpState::TryDraftChain(Qwen4ExpModel &model,
        const std::vector<BatchedRequest*> &requests, BatchGraph &first, int count) {
    auto &r = *requests.front();
    auto &mtp = *r.state->mtpState;
    const int rank = model.threadTpRank, device = devices[rank], layer = model.block_cnt;
    auto &pool = *r.state->batchState;
    // The continuation replays one graph for the entire suffix. Do not replay
    // a short-only graph past the index budget, even for its final proposal.
    const bool shortQsa = RequestBatchState::ShortQsa(model, 1, 1) && mtp.key.dims.size() == 3 &&
        qwen4::QsaFitsIndexBudget(mtp.key.dims[1], 1, model.indexerBudget);
    auto &owned = pool.Select(0, RequestBatchState::IndirectKey(1, 1), model.maxBatch, nullptr, shortQsa);
    const int world = int(devices.size());
    const auto range = qwen4_tp::VocabRange(vocabSize, world, rank);
    const auto blocks = mtp.attentionState.indexerBlockKeyTensors.find(layer);
    auto eligible = [&] {
        if (!owned || !owned->complete || !owned->indirectVerify || owned->device != device ||
            owned->requests.size() != 1 || !owned->tokenUpload.storage.cudaData ||
            owned->tokenUpload.storage.Count(0) != 1 || owned->logits.dataType != FLOAT32 ||
            owned->logits.Count(0) != size_t(range.second - range.first) || !owned->logits.cudaData ||
            !first.complete || first.logits.dims != owned->logits.dims || first.logits.dataType != FLOAT32 ||
            !mtp.sampleProposal || !mtp.proposals.empty() || r.positions.empty() ||
            r.tokens.size() != r.positions.size() || mtp.attentionState.UsesMediaPositions() ||
            !Qwen4IsPagedKV(mtp.key) || !Qwen4IsPagedKV(mtp.value) ||
            blocks == mtp.attentionState.indexerBlockKeyTensors.end() || !blocks->second ||
            !Qwen4IsPagedIndex(*blocks->second) || mtp.key.dims.size() != 3 ||
            (shortQsa && !qwen4::QsaFitsIndexBudget(mtp.key.dims[1], count - 1, model.indexerBudget)) ||
            int64_t(mtp.key.dims[1]) + count - 1 > int64_t(Qwen4AxisCapacity(*blocks->second, 0)) * model.indexerCompressRatio)
            return false;
        return qwen4::CanSampleMtpShards(devices, rank);
    };
    if (!AllTrue(rank, eligible())) return false;

    const int previous = mtp.key.dims[1];
    const int position = r.positions.back();
    // Reserve the proposal slots before staging the continuation. DraftGraphRows
    // uses an empty proposal vector to identify a padded first step.
    mtp.proposals.resize(count);
    r.position.CopyFrom(Data(FLOAT32, {1, 1}, {float(position + 1)}));
    auto &g = *owned;
    if (!AllTrue(rank, model.PrepareBatchGraph(owned, {}, requests, {&first.finalHidden}, 0, -1, nullptr, false, true) &&
                       !g.changed && g.complete && g.finalHidden.dims == g.hidden.dims &&
                       g.requests[0]->attention.decodeMeta.Count(0) == 2)) {
        mtp.proposals.clear();
        g.Reset();
        return false;
    }
    Qwen4ReservePagedAppend(mtp.key, previous + count - 1);
    Qwen4ReservePagedAppend(mtp.value, previous + count - 1);
    // Paged QSA writes full blocks only beyond the committed prefix. Only
    // the incomplete block needs a backup. Its logical length stays fixed.
    auto &attn = g.requests[0]->attention;
    const int tail = previous % model.indexerCompressRatio;
    auto copyTail = [&](bool save) {
        if (!tail) return;
        auto transfer = [&](Data &backup, Data &live, int width) {
            if (save) AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(backup, FLOAT32,
                {model.indexerCompressRatio, width}, device), "Qwen4 MTP tail allocation failed.");
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                save ? backup.cudaData : live.cudaData, save ? live.cudaData : backup.cudaData,
                size_t(tail) * width * sizeof(float)), "Qwen4 MTP tail transfer failed.");
        };
        transfer(attn.qsaTailKeySnapshots[layer], *mtp.attentionState.indexerTailKeyTensors.at(layer),
                 model.indexerHeadDim);
        transfer(attn.qsaTailPositionSnapshots[layer], *mtp.attentionState.indexerTailPositionTensors.at(layer), 1);
    };
    copyTail(true);
    if (!g.draftReady) g.draftReady = FastllmCudaEventCreate();
    draftGraphs[rank] = &g;
    shardLogits[rank] = &first.logits;
    Barrier();

    if (rank == 0) {
        for (int i = 0; i < world; ++i) {
            auto &other = *draftGraphs[i];
            auto &attention = other.requests.front()->attention;
            draftShards[i] = {nullptr, qwen4_tp::VocabRange(vocabSize, world, i).first,
                static_cast<float *>(other.tokenUpload.storage.cudaData),
                static_cast<float *>(attention.positionIds.cudaData),
                static_cast<int *>(attention.decodeMeta.cudaData)};
        }
    }
    for (int step = 0; step < count; ++step) {
        if (step > 1) {
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.hidden.cudaData, g.finalHidden.cudaData, g.hidden.GetBytes()), "Qwen4 MTP hidden feedback failed.");
        }
        if (step > 0) AssertInFastLLM(g.complete.Launch(), "Qwen4 MTP continuation graph replay failed.");
        // Barriers order event submissions only. GPU 0 reads every completed
        // shard, then publishes the token and the next QSA coordinates to all peers.
        if (rank != 0) FastllmCudaEventRecordCurrentThread(g.draftReady);
        Barrier();
        if (rank == 0) {
            for (int i = 0; i < world; ++i) {
                if (i) FastllmCudaCurrentThreadStreamWaitEvent(draftGraphs[i]->draftReady);
                draftShards[i].logits = static_cast<const float *>(step ? draftGraphs[i]->logits.cudaData : shardLogits[i]->cudaData);
            }
            const auto out = mtp.PrepareDraftOutput(vocabSize, device);
            const FastllmMtpDraftStep next{position + step + 1, previous + step};
            AssertInFastLLM(FastllmCudaMtpSampleDraftShards(draftShards.data(), world, out,
                mtp.proposalTemperature, vocabSize, nullptr, step + 1 < count ? &next : nullptr),
                "Qwen4 MTP chained sampling failed.");
            if (step + 1 < count) FastllmCudaEventRecordCurrentThread(g.draftReady);
        }
        ++mtp.proposalCount;
        if (step + 1 < count) {
            Barrier();
            if (rank != 0) FastllmCudaCurrentThreadStreamWaitEvent(draftGraphs[0]->draftReady);
        }
    }
    copyTail(false);
    // A page released here may be given to another request immediately.
    // Keep the blocking publication for page crossings and multiple owners.
    auto samePages = [previous](const Data &kv) {
        return kv.pageLen > 0 && int(kv.pageIndex.size()) == (previous + kv.pageLen - 1) / kv.pageLen;
    };
    auto &p = pendingDraft;
    if (r.overlapDraft && rank == 0 && !p.tokens)
        p.tokens = static_cast<int *>(FastllmCudaTryHostMalloc(Qwen4MaxMtpDrafts * sizeof(int)));
    const bool async = r.overlapDraft && AllTrue(rank, caches.size() == 1 && (rank || p.tokens) &&
        !model.pleDiskReader && (rank || model.pinnedPleCtx) &&
        samePages(mtp.key) && samePages(mtp.value));
    if (async) {
        auto &slot = p.slots[rank];
        if (!slot.done) slot.done = FastllmCudaEventCreate();
        if (!rank) {
            p.deviceTokens = mtp.sampledTokenIds.cudaData;
            AssertInFastLLM(FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                p.tokens, p.deviceTokens, count * sizeof(int)), "Qwen4 MTP token readback failed.");
        }
        slot.owner = r.state->mtpState;
    } else {
        if (rank == 0) {
            sharedProposals.resize(count);
            FastllmCudaCopyFromDeviceToHost(sharedProposals.data(), mtp.sampledTokenIds.cudaData, count * sizeof(int));
        }
        Barrier();
        mtp.proposals = sharedProposals;
        r.tokens = {mtp.proposals.back()};
        r.positions = {position + count};
    }
    Qwen4ResizeKVCache(mtp.key, previous);
    Qwen4ResizeKVCache(mtp.value, previous);
    draftGraphs[rank] = nullptr;
    Barrier();
    return true;
}
#endif

void Qwen4ExpModel::GenerateMtpProposalBatch(const std::vector<BatchedRequest*> &requests, AdaptiveDraftWindow *window) {
    const int count = Qwen4MtpDraftsPerStep();
    const float minP = DraftMinProbability();
    std::vector<BatchedRequest*> active = requests;
    std::vector<Data*> hidden;
    std::map<BatchedRequest*, RequestRuntimeCheckpoint> checkpoints;
    std::map<BatchedRequest*, std::pair<int, int>> lengths;
    for (auto *r : active) {
        auto &mtp = *r->state->mtpState;
        mtp.proposals.clear(); mtp.proposalCount = 0;
        mtp.sampleProposal = !r->config->IsSimpleGreedy();
        mtp.collectDraftPeak = minP > 0.f || window;
        if (window) mtp.draftPeaks.clear();
        mtp.proposalTemperature = r->config->temperature;
        hidden.push_back(&r->hidden);
    }
    if (active.empty() || count <= 0) return;
    Data *deviceTokens = nullptr;
#ifdef USE_CUDA
    const Data &embedding = weight[languagePrefix + "embed_tokens.weight"];
    const int device = FastllmCudaGetDevice();
    const auto draftDevice = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
    if (!threadTpOwner && !threadTpState && threadTpRank < 0 &&
        (draftDevice == "cuda:" + std::to_string(device) || (draftDevice == "cuda" && device == 0)) &&
        HasDeviceEmbedding() &&
        !embedding.lockInCPU && !embedding.multiDeviceData && embedding.dataDevice == CUDA && embedding.cudaData &&
        (embedding.dataType == BFLOAT16 || embedding.dataType == FLOAT16 || embedding.dataType == FLOAT32) &&
        embedding.dataDeviceIds.size() == 1 && embedding.dataDeviceIds.front() == device &&
        embedding.dims.size() == 2 && embedding.dims[0] <= (1 << 24) &&
        std::all_of(active.begin(), active.end(), [&](const auto *r) {
            return r->state->mtpState->sampleProposal && r->hidden.dataDevice == CUDA &&
                r->hidden.dataDeviceIds == embedding.dataDeviceIds;
        })) {
        auto &ids = active.front()->state->batchState->draftEmbeddingIds;
        // Sampling keeps every lane active. Step-major IDs feed the next GPU
        // embedding directly and are read back together for target verification.
        if (Qwen4PrepareDecodeGraphWorkspace(ids, FLOAT32, {count, int(active.size())}, device)) deviceTokens = &ids;
    }
#endif
    std::vector<Data> previous;
    float *peaks = nullptr;
#ifdef USE_CUDA
    float *hostPeaks = nullptr;
    if ((minP > 0.f || window) && threadTpRank <= 0 && std::all_of(active.begin(), active.end(),
            [](const auto *r) { return r->state->mtpState->sampleProposal; })) {
        auto &pool = *active.front()->state->batchState;
        // TP already waits for the sampled IDs before returning each step.
        // Publish FP32 confidence with them, avoiding a second stream drain.
        if (threadTpOwner) {
            hostPeaks = static_cast<float*>(pool.hostDraftPeaks.EnsurePinnedHost(active.size() * sizeof(float)));
            if (hostPeaks) peaks = static_cast<float*>(FastllmCudaHostDevicePointer(hostPeaks));
        }
        if (!peaks) {
            hostPeaks = nullptr;
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(pool.draftPeaks, FLOAT32, {int(active.size())}, device),
                "Qwen4 batched MTP confidence buffer allocation failed.");
            peaks = static_cast<float*>(pool.draftPeaks.cudaData);
        }
    }
#endif
    if (window && threadTpRank <= 0) window->BeginSequence(int(active.size()), Qwen4DraftClock());
    BatchGraph *continuation = nullptr;
    for (int step = 0; step < count && !active.empty(); ++step) {
        std::vector<Data> next;
        std::vector<float> probabilities;
        Data inputIds;
        float *nextIds = nullptr;
        if (deviceTokens) {
            const size_t offset = size_t(step) * active.size();
            nextIds = static_cast<float*>(deviceTokens->cudaData) + offset;
            if (step > 0) {
                inputIds.FakeFrom(*deviceTokens, (offset - active.size()) * sizeof(float));
                inputIds.Resize({1, int(active.size())});
            }
        }
        auto tokens = RunMtpDraftBatch(active, hidden, next, probabilities,
            deviceTokens && step > 0 ? &inputIds : nullptr, nextIds, peaks, continuation);
        // A chained TP draft has already committed the complete proposal vector.
        if (tokens.empty()) {
            AssertInFastLLM(step == 0 && active.size() == 1 &&
                active.front()->state->mtpState->proposals.size() == size_t(count), "Qwen4 incomplete draft chain.");
            return;
        }
        bool stop = false;
#ifdef USE_CUDA
        if (hostPeaks)
            std::copy_n(hostPeaks, probabilities.size(), probabilities.begin());
        else if (peaks)
            FastllmCudaCopyFromDeviceToHost(probabilities.data(), peaks, probabilities.size() * sizeof(float));
        if (window) {
            using Action = AdaptiveDraftWindow::Action;
            Action choice = Action::Finish;
            if (threadTpRank <= 0) {
                choice = window->Step(step, probabilities.data(), Qwen4DraftClock());
                if (choice != Action::Discard) {
                    for (size_t i = 0; i < active.size(); ++i)
                        active[i]->state->mtpState->draftPeaks.push_back(probabilities[i]);
                }
            }
            if (threadTpOwner) choice = Action(threadTpOwner->BroadcastToken(threadTpRank, int(choice)));
            if (choice == Action::Discard) break;
            stop = choice == Action::Finish;
        } else if (minP > 0.f) {
            bool confident = true;
            if (peaks) {
                confident = std::all_of(probabilities.begin(), probabilities.end(), [minP](float p) { return p >= minP; });
            } else if (threadTpRank <= 0) {
                confident = std::all_of(active.begin(), active.end(), [&](const auto *r) {
                    const auto &mtp = *r->state->mtpState;
                    return !mtp.sampleProposal || mtp.LastProposalPeak() >= minP;
                });
            }
            stop = !ThreadTpAllTrue(confident);
            if (stop && step > 0) break;
        }
#endif
        std::vector<BatchedRequest*> remaining;
        hidden.clear();
        for (size_t i = 0; i < active.size(); ++i) {
            auto *r = active[i]; auto &mtp = *r->state->mtpState;
            if (step == 0 && count > 1 && !stop) {
                lengths[r] = {mtp.key.dims[1], mtp.value.dims[1]};
                CaptureRequestRuntimeCheckpoint(mtp.attentionState,
                    {{block_cnt, mtp.key.dims[1]}}, checkpoints[r]);
            }
            if (!mtp.sampleProposal && probabilities[i] < minP) {
                if (step == 0) mtp.targetCheckpointPrepared = false;
                continue;
            }
            mtp.proposals.push_back(tokens[i]);
            r->tokens = {tokens[i]}; r->positions = {r->positions.back() + 1};
            remaining.push_back(r); hidden.push_back(&next[i]);
        }
        // Moving the vector preserves each Data object's address; views in
        // hidden remain valid until the next complete draft call has consumed it.
        previous = std::move(next);
        active = std::move(remaining);
        if (stop) break;
    }
    for (auto &entry : checkpoints) {
        auto &mtp = *entry.first->state->mtpState;
        Qwen4ResizeKVCache(mtp.key, lengths[entry.first].first);
        Qwen4ResizeKVCache(mtp.value, lengths[entry.first].second);
        RestoreRequestRuntimeCheckpoint(mtp.attentionState, entry.second);
    }
#ifdef USE_CUDA
    if (deviceTokens) {
        const int kept = int(requests.front()->state->mtpState->proposals.size());
        std::vector<float> ids(size_t(kept) * requests.size());
        FastllmCudaCopyFromDeviceToHost(ids.data(), deviceTokens->cudaData, ids.size() * sizeof(float));
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &proposals = requests[i]->state->mtpState->proposals;
            for (int step = 0; step < kept; ++step)
                proposals[step] = int(ids[size_t(step) * requests.size() + i]);
            requests[i]->tokens.front() = proposals.back();
        }
    }
#endif
}
