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
#ifdef USE_CUDA
    Data draftEmbeddingIds;
    Data draftPeaks;
    static constexpr uint64_t kIndirectKeyTag = 0xfeedfacecafebeefULL;
    struct Entry { std::shared_ptr<BatchGraph> graph; uint64_t used = 0; size_t rows = 0; };
    using Key = std::vector<uint64_t>;
    static Key IndirectKey(size_t batch, int rowsPerRequest) {
        return {kIndirectKeyTag, uint64_t(batch), uint64_t(rowsPerRequest)};
    }
    static bool IsIndirect(const Key &key) { return key.size() >= 3 && key.front() == kIndirectKeyTag; }
    std::map<int, std::shared_ptr<BatchGraph::TargetWorkspace>> targetWorkspaces;
    mutable std::mutex mutex;
    std::map<int, std::map<Key, Entry>> graphs;
    std::map<int, size_t> peakRows;
    uint64_t clock = 0;
    std::shared_ptr<BatchGraph> Select(int phase, const Key &key, int capacity, const ServingCache *cache = nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        auto &variants = graphs[phase];
        const bool isIndirect = IsIndirect(key);
        size_t rows = 0;
        if (isIndirect) {
            rows = size_t(key[1]) * size_t(key[2]);
        } else {
            for (size_t i = 1; i < key.size(); i += 2) rows += key[i];
        }
        peakRows[phase] = std::max(peakRows[phase], rows);
        if (isIndirect) {
            // Retain batch=1 alongside at most two recently-used multi-request batch
            // sizes (e.g. bs=4 and bs=3 during MTP pending-token alternation) so waves
            // avoid ping-pong recaptures without pinning all batch sizes simultaneously.
            const uint64_t reqBatch = key[1];
            if (!variants.count(key)) {
                bool evicted = false;
                if (reqBatch > 1) {
                    std::map<uint64_t, uint64_t> batchLastUsed;
                    for (const auto &kv : variants) {
                        const auto &k = kv.first;
                        if (k.size() == 3 && k[0] == kIndirectKeyTag &&
                            k[1] > 1 && k[1] != reqBatch) {
                            if (cache && cache->graphBatchStride > 1 &&
                                (k[2] >= 1 && k[2] <= uint64_t(cache->verifyLookahead + 1)) &&
                                ServingCache::GraphBatchPrefix(int(k[1]), capacity, cache->graphBatchStride) == int(k[1])) {
                                continue;
                            }
                            auto &lu = batchLastUsed[k[1]];
                            lu = std::max(lu, kv.second.used);
                        }
                    }
                    const size_t maxMultiBatches = std::max<size_t>(3, size_t(std::max(1, capacity)));
                    while (batchLastUsed.size() >= maxMultiBatches) {
                        auto victim = batchLastUsed.begin();
                        for (auto it = batchLastUsed.begin(); it != batchLastUsed.end(); ++it) {
                            if (it->second < victim->second) victim = it;
                        }
                        const uint64_t evictBatch = victim->first;
                        batchLastUsed.erase(victim);
                        for (auto it = variants.begin(); it != variants.end();) {
                            if (it->first.size() == 3 && it->first[0] == kIndirectKeyTag &&
                                it->first[1] == evictBatch) {
                                if (!evicted) {
                                    FastllmCudaSyncCurrentThreadStream();
                                    evicted = true;
                                }
                                it = variants.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                }
                const size_t maxEntries = std::max<size_t>(64, size_t(std::max(1, capacity)) * 2);
                while (!variants.empty() && variants.size() >= maxEntries) {
                    auto oldest = variants.end();
                    for (auto it = variants.begin(); it != variants.end(); ++it) {
                        const auto &k = it->first;
                        if (cache && cache->graphBatchStride && k.size() == 3 && IsIndirect(k) &&
                            (k[2] >= 1 && k[2] <= uint64_t(cache->verifyLookahead + 1)) &&
                            ServingCache::GraphBatchPrefix(int(k[1]), capacity, cache->graphBatchStride) == int(k[1])) continue;
                        if (k.size() == 3 && k[0] == kIndirectKeyTag && k[1] == 1) continue;
                        if (oldest == variants.end() || it->second.used < oldest->second.used) oldest = it;
                    }
                    if (oldest == variants.end()) break;
                    if (!evicted) {
                        FastllmCudaSyncCurrentThreadStream();
                        evicted = true;
                    }
                    variants.erase(oldest);
                }
                if (evicted) {
                    FastllmCudaTrimBigBufferCurrentDevice();
                }
            }
            auto &entry = variants[key]; entry.used = ++clock; entry.rows = rows;
            return entry.graph;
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
        return entry.graph;
    }
    void Store(int phase, const Key &key, const std::shared_ptr<BatchGraph> &graph) {
        std::lock_guard<std::mutex> lock(mutex);
        auto ph = graphs.find(phase);
        if (ph == graphs.end()) return;
        auto it = ph->second.find(key);
        if (it != ph->second.end()) {
            it->second.graph = graph;
        }
    }
    bool HasCapturedIndirect(int batch, int rowsPerRequest, bool draft) const {
        if (batch <= 0 || rowsPerRequest <= 0) return false;
        std::lock_guard<std::mutex> lock(mutex);
        const auto key = IndirectKey(batch, rowsPerRequest);
        auto checkPhase = [&](int p) {
            auto ph = graphs.find(p);
            if (ph == graphs.end()) return false;
            auto it = ph->second.find(key);
            return it != ph->second.end() && it->second.graph && it->second.graph->CanReplay();
        };
        if (!draft) return checkPhase(-1);
        if (checkPhase(0)) return true;
        if (rowsPerRequest > 1) return checkPhase(30) || checkPhase(20) || checkPhase(10);
        return (checkPhase(31) && checkPhase(32)) || (checkPhase(21) && checkPhase(22)) || (checkPhase(11) && checkPhase(12));
    }
    void Remove(const RequestState *state) {
        std::lock_guard<std::mutex> lock(mutex);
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
    }
    bool EvictMultiBatch() {
        std::lock_guard<std::mutex> lock(mutex);
        std::set<int> touchedDevices;
        bool evicted = false;
        for (auto &phase : graphs) {
            for (auto it = phase.second.begin(); it != phase.second.end();) {
                const bool isInd = it->first.size() == 3 && it->first[0] == kIndirectKeyTag;
                const bool multiBatch = isInd ? (it->first[1] > 1) : (it->first.size() > 2);
                if (multiBatch) {
                    const int dev = (it->second.graph && it->second.graph->device >= 0)
                        ? it->second.graph->device : FastllmCudaGetDevice();
                    if (touchedDevices.insert(dev).second) {
                        Qwen4CudaDeviceGuard g({dev});
                        ForceDeviceSync();
                    }
                    {
                        Qwen4CudaDeviceGuard g({dev});
                        it = phase.second.erase(it);
                    }
                    evicted = true;
                } else {
                    ++it;
                }
            }
        }
        for (int dev : touchedDevices) {
            Qwen4CudaDeviceGuard g({dev});
            FastllmCudaTrimBigBufferCurrentDevice();
        }
        return evicted;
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

void Qwen4ExpModel::EvictMultiBatchServingGraphs() {
#ifdef USE_CUDA
    std::shared_ptr<RequestBatchState> batchState;
    {
        std::lock_guard<std::mutex> guard(stateMutex);
        batchState = servingBatchState;
    }
    if (batchState) {
        batchState->EvictMultiBatch();
    }
#endif
}

bool Qwen4ExpModel::HasCapturedIndirectGraph(int batch, int rowsPerRequest, bool draft) const {
#ifdef USE_CUDA
    std::shared_ptr<RequestBatchState> batchState;
    {
        std::lock_guard<std::mutex> guard(const_cast<std::mutex&>(stateMutex));
        batchState = servingBatchState;
    }
    if (!batchState) return false;
    return batchState->HasCapturedIndirect(batch, rowsPerRequest, draft);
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
    int resultIndex = 0;

    int DraftGraphRows(int validRows) const {
        return std::max(validRows, state->mtpState->proposals.empty() ? Qwen4MtpDraftsPerStep() + 1 : 1);
    }
};

#include "qwen4_exp_batch_graph_prepare.inc"

#ifdef USE_CUDA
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

    // Minimum output lengths and request-specific stop tokens apply before
    // selection. Coalesce adjacent rows with the same mask into one launch.
    auto maskedIds = [&](int row) {
        std::vector<int> ids;
        const auto &f = *frames[row]->work;
        const auto &config = f.generationConfig;
        if (config.output_token_least > 0 &&
            config.output_token_least > f.qsaPreviousLength + 1 - config.input_token_length) {
            auto append = [&](int id) {
                if (id >= range.first && id < range.second) ids.push_back(id - range.first);
            };
            append(eos_token_id);
            for (int id : eos_token_ids) append(id);
            for (int id : config.stop_token_ids) append(id);
        }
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
        !GetFastllmEnv().cudaGraph || GetKVCacheInCPU() || kvMemConfig.enabled ||
        (dataType != FLOAT16 && dataType != BFLOAT16)) return false;
    if (!threadTpState->hasDFlash && Qwen4MtpDraftsPerStep() > 0 &&
        (threadTpState->ranks.empty() || !threadTpState->ranks.front()->UsesNativeMtpServingGraphs() ||
         !std::all_of(requests.begin(), requests.end(), [](const auto *r) {
             return r->verify;
         }))) return false;
    auto &tp = *threadTpState;
    std::lock_guard<std::mutex> guard(tp.forwardMutex);
    std::vector<ThreadTpState::RequestCache*> slots;
    for (const auto *r : requests) {
        auto it = tp.caches.find(&r->cache->front().first);
        if (it == tp.caches.end() || !it->second || it->second->failed ||
            r->state->UsesMediaPositions())
            return false;
        slots.push_back(it->second.get());
    }
    // Rank zero owns these views. Publish their committed lengths while the
    // device is still executing; the scheduler observes them after RunRanks.
    std::function<void()> publishKv = [&] {
        for (size_t i = 0; i < requests.size(); ++i) {
            if (!slots[i]->ownsRankZero) continue;
            for (int layer = 0; layer < block_cnt; ++layer) {
                const bool linear = IsLinearAttentionLayer(layer);
                if (!linear && !tp.ranks[0]->IsActiveFullAttentionLayer(layer)) continue;
                auto &kv = slots[i]->ranks[0][layer], &view = requests[i]->cache->at(layer);
                Qwen4BorrowCudaTensor(kv.first, view.first, linear, false);
                Qwen4BorrowCudaTensor(kv.second, view.second, linear, false);
            }
        }
    };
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
            model.ForwardMtpBatch(batch, rank == 0 ? publishKv : std::function<void()>{});
            if (rank == 0) for (size_t i = 0; i < requests.size(); ++i)
                requests[i]->output = std::move(local[i].output);
        }, !tp.hasDFlash && Qwen4MtpDraftsPerStep() == 0);
    } catch (...) {
        for (auto *slot : slots) slot->failed = true;
        throw;
    }
    return true;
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
    // Hybrid scalar decode already owns its cache/NUMA graph lifecycle.
    // Resident decode previously missed that entry; share the batch backend.
    const bool tpHybridSingleGraph = executionMode == ExecutionMode::Hybrid &&
        threadTpState && threadTpState->hybrid.hybridEp;
    const bool ppExchangeSingleGraph = executionMode == ExecutionMode::Hybrid &&
        !threadTpState && threadTpRank < 0 && hybridOwnedPp &&
        !weights.empty() && weights[0].size() > 2 && IsMoeExchangeWeight(weights[0][2]);
    if ((executionMode != ExecutionMode::Gpu && !tpHybridSingleGraph && !ppExchangeSingleGraph) || !GetFastllmEnv().cudaGraph ||
        threadTpRank >= 0 || kvMemConfig.enabled ||
        state.UsesMediaPositions() || GetKVCacheInCPU() ||
        !Qwen4CudaOnlyDeviceMap(deviceMap) || inputIds.dims != std::vector<int>({1, 1}) ||
        cache.empty() || cache.front().first.dims.empty()) return false;
    const bool mtp = !state.mtpDisabled && MtpSupportsGenerationConfig(config);
    if (mtp) {
        const bool hasProposals = threadTpState ? threadTpState->ReadMtpOutput(&cache.front().first, false).hasProposals
                                               : state.mtpState && !state.mtpState->proposals.empty();
        if (!hasProposals) return false;
    }
    if (!mtp && state.mtpState) {
        if (dflash && state.mtpState->dflashSession) dflash->ClearPendingProposal(*state.mtpState->dflashSession);
        state.mtpState->proposals.clear();
        state.mtpState->targetCheckpointPrepared = false;
    }
    BatchedRequest request;
    request.cache = &cache;
    request.config = &config;
    request.state = &state;
    request.input.CopyFrom(inputIds);
    request.mask.CopyFrom(attentionMask);
    request.position.CopyFrom(positionIds);
    request.lastTokens = lastTokens;
    if (logits) request.logits = *logits;
    request.verify = mtp;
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
        // Prefill, TP and multimodal/KVMem preserve their existing
        // admission/ownership path. Decode requests can have different positions,
        // accepted prefix lengths and sampling configurations in the same batch.
        if (seqLens[i] != 1 || threadTpRank >= 0 ||
            scalarTpMtp ||
            r.state->UsesMediaPositions() || kvMemConfig.enabled || (usesMtp && !r.verify)) {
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
    if (threadTpState && !ready.empty()) {
#ifdef USE_CUDA
        if (TryThreadTpDecodeBatch(ready)) {
            for (auto *r : ready) result[r->resultIndex] = r->output.front();
        } else
#endif
        for (auto *r : ready)
            result[r->resultIndex] = ForwardBatchInternal(1, r->input, r->mask, r->position, *r->cache,
                *r->config, r->lastTokens, r->logits.empty() ? nullptr : &r->logits)[0];
    } else if (ready.size() == 1) {
        auto &r = *ready.front();
        result[r.resultIndex] = ForwardBatchInternal(1, r.input, r.mask, r.position, *r.cache,
            *r.config, r.lastTokens, r.logits.empty() ? nullptr : &r.logits)[0];
    } else if (!ready.empty()) {
        ForwardMtpBatch(ready);
        for (auto *r : ready) result[r->resultIndex] = r->output.front();
    }
    for (size_t i = 0; i < count; ++i) PublishDecodeServingCache(*caches[i], *bound[i]);
    failure.completed = true;
    return result;
}

std::vector<std::vector<int>> Qwen4ExpModel::ForwardTargetBatchRank4(
        const std::vector<ForwardState*> &frames) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    AssertInFastLLM(!frames.empty() && threadTpOwner != nullptr && threadTpRank == 4,
        "Qwen4 SplitPlane5 Rank4 target batch invalid state.");
    auto &tp = *threadTpOwner;
    const int device = tp.devices[4];
    FastllmCudaSetDevice(device);
    std::vector<int> starts;
    starts.reserve(frames.size());
    int rows = 0;
    bool allVerifyingFlag = true;
    for (auto *frame : frames) {
        auto &f = *frame->work;
        if (!f.requestState && !f.pastKeyValues.empty()) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            f.requestState = &this->requestStates[&f.pastKeyValues[0].first];
        }
        if (f.positionIds.dataDevice == DataDevice::CPU && f.positionIds.cpuData &&
            f.positionIds.dataType == DataType::FLOAT32 && !f.positionIds.dims.empty()) {
            f.qsaPreviousLength = int(reinterpret_cast<const float *>(f.positionIds.cpuData)[0] + 0.5f);
        }
        allVerifyingFlag = allVerifyingFlag && (f.allVerificationTokens != nullptr);
        starts.push_back(rows);
        rows += f.inputIds.dims[1];
    }
    const bool independentDecode = !frames.empty() && rows == int(frames.size()) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            return frame->work->inputIds.dims[1] == 1 && !frame->work->verificationCapture;
        });
    const int worldSize = int(tp.devices.size());
    const auto range = qwen4_tp::VocabRange(tp.vocabSize, worldSize, 4);
    const int width = range.second - range.first;

    auto &entryPtr = tp.rank4Graphs[{rows, allVerifyingFlag ? 1 : 0}];
    if (!entryPtr) entryPtr = std::make_unique<ThreadTpState::Rank4GraphEntry>();
    auto &e = *entryPtr;
    e.rows = rows;
    e.verifying = allVerifyingFlag;
    const bool sp5FastMoEScatter = [&]() {
        static const bool en = []() {
            const char *env = std::getenv("FASTLLM_SP5_FP16_ROUTE_SCATTER");
            return !(env && env[0] == '0');
        }();
        return en && rows >= 1 && rows <= 64 && num_experts_per_tok == 8 &&
            FastllmCudaRuntimeArch() == 75 &&
            !targetMoePlans.empty() && targetMoePlans[0].weights &&
            targetMoePlans[0].weights->size() >= 3 && (*targetMoePlans[0].weights)[2] &&
            (*targetMoePlans[0].weights)[2]->dataType == DataType::NVFP4_BLOCK_16_E4M3;
    }();
    AssertInFastLLM(
        Qwen4PrepareDecodeGraphWorkspace(e.mlpIn, sp5FastMoEScatter ? FLOAT16 : FLOAT32, {1, rows, embed_dim}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(e.mlpOut, FLOAT16, {1, rows, embed_dim}, device) &&
        (!sp5FastMoEScatter || (
            Qwen4PrepareDecodeGraphWorkspace(e.routeIdx, INT32, {rows, num_experts_per_tok}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(e.routeScore, FLOAT32, {rows, num_experts_per_tok}, device))) &&
        Qwen4PrepareDecodeGraphWorkspace(e.headIn, FLOAT32, {1, rows, embed_dim}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(e.logits, FLOAT32, {1, rows, width}, device),
        "Qwen4 SplitPlane5 Rank4 target workspace alloc failed.");

    const bool allowGraph = GetFastllmEnv().cudaGraph && !e.failed && rows >= 1 && rows <= 64 &&
        !Qwen4TensorDumpDirectory();
    const bool myCanReplay = allowGraph && (e.exec != nullptr);
    const bool sp5FastReplay = ThreadTpAllTrue(myCanReplay);
    bool sp5Lockstep = false;

    auto runBody = [&]() {
        const bool lockstep = sp5Lockstep && !FastllmCudaGraphIsCapturingFast();
        uint64_t expectedRouteSeq = (sp5FastMoEScatter && lockstep)
            ? tp.sp5RouteSeq.load(std::memory_order_acquire) : 0;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (lockstep) tp.Barrier();
            if (sp5FastMoEScatter) {
                AssertInFastLLM(FastllmCudaCustomScatter4to1Fp32ToFp16(
                    nullptr, e.mlpIn.cudaData, rows, embed_dim, device),
                    "Qwen4 SplitPlane5 Rank4 Scatter4to1Fp16 MoE recv failed.");
                if (lockstep) {
                    ++expectedRouteSeq;
                    while (tp.sp5RouteSeq.load(std::memory_order_acquire) < expectedRouteSeq) {
                        if (tp.rankFailed.load(std::memory_order_acquire)) {
                            throw std::runtime_error("Qwen4 TP peer rank failed");
                        }
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#endif
                    }
                }
                AssertInFastLLM(FastllmCudaCustomPushRoute0to4(
                    nullptr, nullptr, e.routeIdx.cudaData, e.routeScore.cudaData, rows, device),
                    "Qwen4 SplitPlane5 Rank4 PushRoute0to4 recv failed.");
                RunGpuMoE(targetMoePlans[layer], e.mlpIn, e.mlpOut, false, nullptr, nullptr, {}, nullptr,
                          &e.routeIdx, &e.routeScore);
            } else {
                AssertInFastLLM(FastllmCudaCustomScatter4to1(
                    nullptr, e.mlpIn.cudaData, rows, embed_dim, int(DataType::FLOAT32), device),
                    "Qwen4 SplitPlane5 Rank4 Scatter4to1 MoE recv failed.");
                RunGpuMoE(targetMoePlans[layer], e.mlpIn, e.mlpOut, false, nullptr, nullptr, {}, nullptr);
            }
            AssertInFastLLM(FastllmCudaCustomPush16BMoeRank4(e.mlpOut.cudaData, rows, device),
                "Qwen4 SplitPlane5 Rank4 Push16BMoeRank4 failed.");
            if (lockstep) {
                FastllmCudaSyncCurrentThreadStream();
                tp.Barrier();
            }
        }
        if (lockstep) tp.Barrier();
        AssertInFastLLM(FastllmCudaCustomScatter4to1(
            nullptr, e.headIn.cudaData, rows, embed_dim, int(DataType::FLOAT32), device),
            "Qwen4 SplitPlane5 Rank4 Scatter4to1 head recv failed.");
        const auto headType = weight["lm_head.weight"].dataType;
        if (e.headIn.dataType == FLOAT32 &&
            (headType == FLOAT16 || headType == FP8_E4M3_BLOCK_128 || (allVerifyingFlag && headType == FP8_E4M3))) {
            ProjectTargetLogits(e.headIn, e.logits, allVerifyingFlag);
        } else {
            Data projected;
            Linear(e.headIn, weight["lm_head.weight"], Data(), projected);
            ToDataType(projected, e.logits, FLOAT32);
        }
    };

    if (sp5FastReplay) {
        AssertInFastLLM(FastllmCudaGraphLaunch(e.exec),
            "Qwen4 SplitPlane5 Rank4 graph replay failed.");
    } else {
        const bool myNeedsWarmup = !allowGraph || (!e.exec && e.warmups < 1);
        const bool anyNeedsWarmup = !ThreadTpAllTrue(!myNeedsWarmup);
        // Lockstep whenever any rank needs cold warmup and all 5 ranks can run eager.
        // Prevents CUDA UVA/P2P cudaMalloc/cudaFree deadlocks against peer spin-wait kernels.
        sp5Lockstep = ThreadTpAllTrue(anyNeedsWarmup);
        // Phase 1: Rank 4 captures alone while Ranks 0..3 wait at Barrier #1.
        if (!sp5Lockstep && allowGraph && !e.exec && e.warmups >= 1 && !FastllmCudaGraphMemoryPoolActive()) {
            FastllmCudaGraphScratchGroup scratchGroup(&tp.rank4Graphs);
            bool pool = false;
            void *capGraph = nullptr;
            void *capExec = nullptr;
            bool ok = FastllmCudaGraphPrepareCaptureDevice();
            if (ok) {
                ForceDeviceSync();
                ok = !FastllmCudaGetThreadError() && FastllmCudaReserveGraphWorkspace(e.allocs);
            }
            if (ok) {
                pool = FastllmCudaGraphMemoryPoolBegin();
                ok = pool;
            }
            if (ok) {
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                if (FastllmCudaGraphBeginCapture()) {
                    bool threw = false;
                    try {
                        runBody();
                    } catch (...) {
                        threw = true;
                    }
                    ok = FastllmCudaGraphEndCapture(&capGraph) && capGraph && !threw &&
                        !FastllmCudaGetThreadError() && !FastllmCudaGetGraphError() &&
                        !FastllmCudaGraphCaptureInvalidated();
                } else {
                    ok = false;
                }
            }
            if (ok && pool) {
                ok = FastllmCudaGraphMemoryPoolEnd(e.reserved);
                pool = false;
            }
            if (pool) FastllmCudaGraphMemoryPoolAbort();
            if (ok) ok = FastllmCudaGraphInstantiate(capGraph, &capExec) && capExec;
            if (ok) {
                e.graph = capGraph;
                e.exec = capExec;
            } else {
                if (capExec) FastllmCudaGraphExecDestroy(capExec);
                if (capGraph) FastllmCudaGraphDestroy(capGraph);
                if (!e.reserved.empty()) {
                    FastllmCudaGraphMemoryPoolRelease(e.reserved);
                    e.reserved.clear();
                }
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                if (e.warmups >= 4) e.failed = true;
                ++e.warmups;
            }
        }
        // Barrier #1: Rank 4 capture finished; global memory pool is now free for Ranks 0..3.
        tp.Barrier();
        // Barrier #2: Ranks 0..3 capture finished; launch all 5 GPUs simultaneously.
        tp.Barrier();
        if (!sp5Lockstep && allowGraph && e.exec) {
            AssertInFastLLM(FastllmCudaGraphLaunch(e.exec),
                "Qwen4 SplitPlane5 Rank4 initial graph launch failed.");
        } else {
            if (!e.exec) {
                e.allocs.clear();
                FastllmCudaAllocationRecorder rec(&e.allocs);
                FastllmCudaGraphPreparation prep;
                runBody();
                ++e.warmups;
            } else {
                runBody();
            }
        }
    }

    Data &logits = e.logits;
    if (independentDecode) {
        const bool doIndTpSample = ThreadTpAllTrue(true);
        if (doIndTpSample && tp.vocabSize > 0 && !Qwen4TensorDumpDirectory()) {
            const int capacity = FastllmCudaLogitsTopKCapacity;
            bool eligible = true;
            std::vector<FastllmCudaTopKRow> inputs;
            inputs.reserve(rows);
            for (int i = 0; i < rows; ++i) {
                const auto &config = frames[i]->work->generationConfig;
                const float inv = 1.f / config.temperature;
                if (config.output_logits || config.IsSimpleGreedy() || config.top_k > capacity ||
                    !std::isfinite(inv) || inv <= 0 || std::fabs(config.repeat_penalty - 1.f) > 1e-6 ||
                    config.tool_call_token_mask || !config.tool_call_allowed_token_ids.empty()) {
                    eligible = false;
                    break;
                }
                inputs.push_back({static_cast<const float *>(logits.cudaData) + size_t(i) * width, inv});
            }
            if (eligible) {
                const size_t scratch = FastllmCudaLogitsTopKWorkspaceBytes(rows, width);
                const size_t count = size_t(rows) * capacity;
                bool ready = logits.dims == std::vector<int>({1, rows, width}) && width >= capacity &&
                    scratch && (scratch + 3) / 4 <= INT_MAX && count <= INT_MAX / 2 &&
                    Qwen4PrepareDecodeGraphWorkspace(e.sparseScratch, INT32, {int((scratch + 3) / 4)}, device) &&
                    Qwen4PrepareDecodeGraphWorkspace(e.sparseCandidates, INT32, {int(count * 2)}, device);
                if (ThreadTpAllTrue(ready)) {
                    auto maskedIds = [&](int row) {
                        std::vector<int> ids;
                        const auto &f = *frames[row]->work;
                        const auto &config = f.generationConfig;
                        if (config.output_token_least > 0 &&
                            config.output_token_least > f.qsaPreviousLength + 1 - config.input_token_length) {
                            auto append = [&](int id) {
                                if (id >= range.first && id < range.second) ids.push_back(id - range.first);
                            };
                            append(eos_token_id);
                            for (int id : eos_token_ids) append(id);
                            for (int id : config.stop_token_ids) append(id);
                        }
                        return ids;
                    };
                    auto ids = maskedIds(0);
                    for (int start = 0, next = 1; next <= rows; ++next) {
                        auto following = next < rows ? maskedIds(next) : std::vector<int>{};
                        if (next < rows && following == ids) continue;
                        if (!ids.empty()) {
                            Data span;
                            Qwen4BatchView(span, logits, start, next - start);
                            FastllmResetLogitsOfEOSAll(next - start, &span, ids);
                        }
                        start = next;
                        ids = std::move(following);
                    }
                    auto *selected = static_cast<FastllmCudaTopKCandidate *>(e.sparseCandidates.cudaData);
                    ready = FastllmCudaLogitsTopK(inputs.data(), rows, width, selected,
                        e.sparseScratch.cudaData, scratch);
                    auto &shard = tp.topCandidates[4];
                    if (ready) {
                        std::vector<FastllmCudaTopKCandidate> host(count);
                        FastllmCudaCopyFromDeviceToHost(host.data(), selected, count * sizeof(*selected));
                        shard.resize(count);
                        for (size_t i = 0; i < count; ++i) {
                            if (host[i].token < 0) { ready = false; break; }
                            shard[i] = {range.first + host[i].token, host[i].score};
                        }
                    }
                    if (ThreadTpAllTrue(ready)) {
                        for (int row = 0; row < rows; ++row) {
                            frames[row]->work->batchSampledToken = -1;
                        }
                        tp.Barrier();
                    }
                }
            }
        }
    }

    if (tp.vocabSize > 0 && !frames.empty() &&
        frames.front()->work->verificationCapture &&
        logits.dataDevice == CUDA && logits.dataType == FLOAT32 && !logits.multiDeviceData &&
        logits.cudaData != nullptr && !logits.dims.empty() && logits.dims.back() > 0 &&
        !Qwen4TensorDumpDirectory()) {
        const int commonSeq = frames[0]->work->inputIds.dims[1];
        const bool allSampled = std::all_of(frames.begin(), frames.end(), [](const auto *frame) {
            return !frame->work->generationConfig.IsSimpleGreedy();
        });
        const bool nativeSampled = !tp.hasDFlash && allSampled;
        bool allVerifying = commonSeq > 1 && rows == int(frames.size()) * commonSeq && commonSeq <= 32;
        for (size_t i = 0; i < frames.size() && allVerifying; ++i) {
            const auto &f = *frames[i]->work;
            const size_t eosCount = 1 + this->eos_token_ids.size() + f.generationConfig.stop_token_ids.size();
            if (f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                (f.generationConfig.output_token_least > 0 && eosCount > 16) ||
                !f.allVerificationTokens || !f.hostInputTokens || int(f.hostInputTokens->size()) != commonSeq ||
                !f.requestState || !f.requestState->mtpState) {
                allVerifying = false;
            } else if (!f.generationConfig.IsSimpleGreedy()) {
                const bool canVerify = tp.hasDFlash ? true : nativeSampled;
                allVerifying = f.verificationAccepted && canVerify;
            }
        }
        const int capacity = FastllmCudaLogitsTopKCapacity;
        bool fastVerifyTop1Done = false;
        static const bool useFastVerifyTop1 = []() {
            const char *e = std::getenv("FASTLLM_SM75_VERIFY_GRAPH_TOP1");
            return !(e && e[0] == '0');
        }();
        bool canFastVerifyTop1 = useFastVerifyTop1 && allVerifying && worldSize == 5 &&
            rows > 0 && rows <= 64 && logits.dims.back() == width &&
            logits.Count(0) == uint64_t(rows) * width &&
            FastllmCudaCustomPushTop1Merge5Ready(device);
        for (size_t i = 0; i < frames.size() && canFastVerifyTop1; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            if (!cfg.IsSimpleGreedy() || cfg.output_logits || cfg.output_token_least > 0 ||
                std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty()) {
                canFastVerifyTop1 = false;
                break;
            }
        }
        if (canFastVerifyTop1) {
            Qwen4CudaDeviceGuard vguard({device});
            AssertInFastLLM(
                Qwen4PrepareDecodeGraphWorkspace(e.samplingTopK, INT32, {rows, 64}, device) &&
                Qwen4PrepareDecodeGraphWorkspace(e.samplingScratch, INT32, {rows}, device),
                "Qwen4 SplitPlane5 Rank4 fast verify Top-1 workspace alloc failed");
            AssertInFastLLM(
                FastllmCudaCustomPushFastTop1Verify5(
                    static_cast<const float *>(logits.cudaData), width, range.first, rows,
                    e.samplingTopK.cudaData, e.samplingScratch.cudaData, device),
                "Qwen4 SplitPlane5 Rank4 fast verify Top-1 merge failed");
            struct PinnedVerifyTop1HostR4 {
                int32_t *ptr = nullptr;
                ~PinnedVerifyTop1HostR4() { if (ptr) FastllmCudaHostFree(ptr); }
                int32_t *Get() {
                    if (!ptr) ptr = static_cast<int32_t *>(FastllmCudaTryHostMalloc(64 * sizeof(int32_t)));
                    return ptr;
                }
            };
            static thread_local PinnedVerifyTop1HostR4 pinnedTop1;
            int32_t stackIds[64];
            int32_t *hostIds = pinnedTop1.Get();
            const size_t copyBytes = size_t(rows) * sizeof(int32_t);
            if (hostIds && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    hostIds, e.samplingScratch.cudaData, copyBytes)) {
                FastllmCudaSyncCurrentThreadStream();
            } else {
                FastllmCudaCopyFromDeviceToHost(stackIds, e.samplingScratch.cudaData, copyBytes);
                hostIds = stackIds;
            }
            for (size_t b = 0; b < frames.size(); ++b) {
                auto &f = *frames[b]->work;
                f.allVerificationTokens->resize(commonSeq);
                for (int step = 0; step < commonSeq; ++step) {
                    (*f.allVerificationTokens)[step] = hostIds[starts[b] + step];
                }
                f.verificationPrecomputed = true;
            }
            fastVerifyTop1Done = true;
        }
        bool allNativeSparse = !fastVerifyTop1Done && nativeSampled;
        for (size_t i = 0; i < frames.size() && allNativeSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto *mtp = f.requestState ? f.requestState->mtpState.get() : nullptr;
            if (!mtp || !mtp->sparseProposal || mtp->proposalCount != commonSeq - 1) {
                allNativeSparse = false;
            }
        }
        bool canSparse = !fastVerifyTop1Done && allVerifying && (!nativeSampled || allNativeSparse) && width >= capacity &&
            logits.dims.back() == width && logits.Count(0) == uint64_t(rows) * width;
        std::vector<FastllmCudaTopKRow> topkInputs;
        if (canSparse) topkInputs.reserve(rows);
        for (size_t i = 0; i < frames.size() && canSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            const bool greedy = cfg.IsSimpleGreedy();
            const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
            if (cfg.output_logits || (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity || !f.verificationAccepted)) ||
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
        canSparse = canSparse && scratchBytes > 0 && (scratchBytes + 3) / 4 <= INT_MAX &&
            candCount <= INT_MAX / 2 &&
            Qwen4PrepareDecodeGraphWorkspace(e.sparseScratch, INT32, {int((scratchBytes + 3) / 4)}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(e.sparseCandidates, INT32, {int(candCount * 2)}, device);

        bool sparseDone = false;
        const bool doSparse = !fastVerifyTop1Done && ThreadTpAllTrue(canSparse);
        if (!fastVerifyTop1Done && (doSparse || ThreadTpAllTrue(allVerifying))) {
            if (doSparse) {
                Qwen4CudaDeviceGuard vguard({device});
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    const auto &cfg = f.generationConfig;
                    if (cfg.output_token_least > 0) {
                        uint32_t rowMask = 0u;
                        for (int r = 0; r < commonSeq; ++r) {
                            const int rowCacheLength = f.qsaPreviousLength + r + 1;
                            if (cfg.output_token_least - rowCacheLength + cfg.input_token_length > 0) rowMask |= (1u << r);
                        }
                        if (rowMask != 0u) {
                            std::vector<int> localEos;
                            auto addEos = [&](int id) {
                                if (id >= range.first && id < range.second) localEos.push_back(id - range.first);
                            };
                            addEos(this->eos_token_id);
                            for (int id : this->eos_token_ids) addEos(id);
                            for (int id : cfg.stop_token_ids) addEos(id);
                            if (!localEos.empty() && localEos.size() <= 16) {
                                AssertInFastLLM(::FastllmCudaQwen4MaskEosLogits(
                                    static_cast<float *>(logits.cudaData) + size_t(starts[i]) * width,
                                    commonSeq, width, localEos.data(), int(localEos.size()), rowMask),
                                    "Qwen4 SplitPlane5 Rank4 batch EOS masking failed.");
                            } else if (!localEos.empty()) {
                                for (int r = 0; r < commonSeq; ++r) {
                                    if (!(rowMask & (1u << r))) continue;
                                    Data span;
                                    Qwen4BatchView(span, logits, starts[i] + r, 1);
                                    FastllmResetLogitsOfEOSAll(1, &span, localEos);
                                }
                            }
                        }
                    }
                }
                auto *selected = static_cast<FastllmCudaTopKCandidate *>(e.sparseCandidates.cudaData);
                bool okTopK = FastllmCudaLogitsTopK(topkInputs.data(), rows, width, selected,
                    e.sparseScratch.cudaData, scratchBytes);
                std::vector<FastllmCudaTopKCandidate> fallbackHost;
                if (okTopK) {
                    struct PinnedTopKHostR4 {
                        FastllmCudaTopKCandidate *ptr = nullptr;
                        size_t cap = 0;
                        ~PinnedTopKHostR4() { if (ptr) FastllmCudaHostFree(ptr); }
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
                    static thread_local PinnedTopKHostR4 pinnedHost;
                    const size_t copyBytes = candCount * sizeof(FastllmCudaTopKCandidate);
                    FastllmCudaTopKCandidate *hostPtr = pinnedHost.Get(candCount);
                    if (hostPtr && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(hostPtr, selected, copyBytes)) {
                        FastllmCudaSyncCurrentThreadStream();
                    } else {
                        fallbackHost.resize(candCount);
                        FastllmCudaCopyFromDeviceToHost(fallbackHost.data(), selected, copyBytes);
                        hostPtr = fallbackHost.data();
                    }
                    tp.verifyTopKHostPtrs[4] = hostPtr;
                    tp.verifyTopKBaseOffsets[4] = range.first;
                }
                if (ThreadTpAllTrue(okTopK)) {
                    tp.Barrier();
                    const bool sparseExactOk = (tp.votes[0] != 0);
                    if (sparseExactOk) {
                        for (size_t b = 0; b < frames.size(); ++b) {
                            auto &f = *frames[b]->work;
                            *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                            if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                                *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                            }
                            f.verificationPrecomputed = true;
                        }
                        sparseDone = true;
                    }
                    tp.Barrier();
                }
            }
            if (!sparseDone) {
                tp.GatherLogits(4, logits);
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                    if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                        *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                    }
                    f.verificationPrecomputed = true;
                }
                tp.Barrier();
            }
        }
    }

    std::vector<std::vector<int>> results;
    results.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        const int sequence = f.inputIds.dims[1];
        if (f.batchSampledToken) {
            results.push_back({*f.batchSampledToken});
            continue;
        }
        if (f.verificationPrecomputed && f.allVerificationTokens && !f.allVerificationTokens->empty()) {
            results.push_back({f.allVerificationTokens->front()});
            continue;
        }
        Data slice;
        Qwen4BorrowCudaStorage(slice, logits);
        slice.cudaData = static_cast<uint8_t *>(logits.cudaData) +
            size_t(starts[i]) * logits.dims.back() * logits.unitSize;
        slice.expansionDims.clear();
        slice.Resize({1, sequence, logits.dims.back()});
        slice.expansionSize = slice.Count(0);
        slice.expansionBytes = slice.GetBytes();
        int tpToken = 0;
        tp.TrySampleLogits(4, slice, f.generationConfig, f.qsaPreviousLength + sequence,
            tpToken, f.allVerificationTokens);
        results.push_back({tpToken});
        if (!tp.hasDFlash && f.allVerificationTokens &&
            !f.generationConfig.IsSimpleGreedy() && !f.verificationPrecomputed) {
            tp.ShareVerification(4, *f.allVerificationTokens, *f.verificationAccepted);
            results.back().front() = f.allVerificationTokens->front();
        }
    }
    return results;
#else
    (void)frames;
    return {};
#endif
}

std::vector<std::vector<int>> Qwen4ExpModel::ForwardTargetBatch(
        const std::vector<ForwardState*> &frames, const std::function<void()> &publishKv) {
    AssertInFastLLM(!frames.empty(), "Qwen4 target batch is empty.");
    if (IsSplitPlane5Rank4()) {
        return ForwardTargetBatchRank4(frames);
    }
    struct InTargetBatchGuard {
        bool &flag;
        bool prev;
        explicit InTargetBatchGuard(bool &f) : flag(f), prev(f) { flag = true; }
        ~InTargetBatchGuard() { flag = prev; }
    } inTargetBatchGuard(inTargetBatchForward);
    std::vector<Data*> initial;
    std::vector<int> starts;
    int rows = 0;
    Data hidden[2], carriedInput, carriedInjection, finalHidden, logits;
    bool packedEmbedding = false;
#ifdef USE_CUDA
    BatchGraph::DecodeEmbedding decodeEmbedding;
    const bool dpVerify = attentionDpRank >= 0 && dflash && frames.front()->work->verificationCapture;
    packedEmbedding = decodeEmbedding.Prepare(*this, frames);
    // Keep one contiguous CUDA residual from token lookup through graph staging.
    // Individual frames still own KV reservation, PLE history and prefix state.
    if (!packedEmbedding && frames.size() > 1 && executionMode == ExecutionMode::Gpu && GetCudaEmbedding() &&
        !Qwen4TensorDumpDirectory() && !GetLowMemMode() && Qwen4CudaOnlyDeviceMap(deviceMap) &&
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
    const bool independentDecode = !frames.empty() && rows == int(frames.size()) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            return frame->work->inputIds.dims[1] == 1 && !frame->work->verificationCapture;
        });
    BatchGraph *lastGraph = nullptr;
    // PrepareBatchGraph copies the already embedded residual into graph-owned
    // storage before each replay when TP keeps its embedding table on the host.
    const bool stagedTpVerify = !independentDecode && threadTpRank >= 0 && attentionDpRank < 0 &&
        threadTpOwner && threadTpOwner->hasDFlash && !decodeEmbedding.weight;
    int uniformVerifyRows = (!frames.empty() ? frames.front()->work->inputIds.dims[1] : 0);
    const bool tpHybridRankGraph = executionMode == ExecutionMode::Hybrid &&
        threadTpRank >= 0 && hybridEpWorld > 1;
    bool useIndirectVerifyGraph = (executionMode == ExecutionMode::Gpu || tpHybridRankGraph) &&
        !GetKVCacheInCPU() && !kvMemConfig.enabled && (dataType == FLOAT16 || (executionMode == ExecutionMode::Gpu && dataType == BFLOAT16)) &&
        linearConvKernel == 4 && head_k_dim == 128 && head_v_dim == 128 &&
        !frames.empty() && frames.size() <= 65535 &&
        Qwen4CudaOnlyDeviceMap(deviceMap) &&
        ((!independentDecode && (decodeEmbedding.weight != nullptr || dpVerify || stagedTpVerify) && qwen4MtpDecodeEquivalentTarget &&
          uniformVerifyRows >= 2 && uniformVerifyRows <= (UsesNativeMtpServingGraphs() ? 9 : 8)) ||
         (independentDecode && uniformVerifyRows == 1));
    for (size_t i = 0; useIndirectVerifyGraph && i < frames.size(); ++i) {
        const auto &f = *frames[i]->work;
        if (f.inputIds.dims[1] != uniformVerifyRows ||
            !f.qsaDeviceCompatibleMask || f.pastKeyValues.size() < size_t(block_cnt)) {
            useIndirectVerifyGraph = false;
        }
        if (!independentDecode && (!f.verificationCapture || !f.verificationCapture->runtimeCheckpoint)) {
            useIndirectVerifyGraph = false;
        }
        if (independentDecode && f.verificationCapture) {
            useIndirectVerifyGraph = false;
        }
    }
    RequestBatchState::Key graphKey;
    if (useIndirectVerifyGraph) {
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
        auto &stageBatchState = *frames.front()->work->requestState->batchState;
        const int stagePhase = -1 - firstLayer;
        auto ownedGraph = stageBatchState.Select(stagePhase, graphKey, maxBatch, servingCache.get());
        const auto prevOwnedGraph = ownedGraph;
        BatchGraph *graph = PrepareBatchGraph(ownedGraph, frames, {}, initial, firstLayer, endLayer, stageInput,
                decodeEmbedding.weight != nullptr, stageIndirectVerify)
            ? ownedGraph.get() : nullptr;
        if (ownedGraph != prevOwnedGraph) {
            stageBatchState.Store(stagePhase, graphKey, ownedGraph);
        }
        if (dpWave && !AgreeGraph(graph != nullptr)) graph = nullptr;
        if (threadTpRank >= 0) {
            // Whole and segmented graphs issue different TP collectives. If a
            // peer cannot use the same mode, all ranks take the eager path.
            if (!ThreadTpAttnAllTrue(graph && decodeEmbedding.weight) &&
                !ThreadTpAttnAllTrue(graph && !decodeEmbedding.weight)) graph = nullptr;
            if (graph && !ThreadTpAttnAllTrue(!graph->changed) && !graph->changed) graph->Reset();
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
        decodeEmbedding.Stage(graph, hidden[0], hcCount);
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
                if (threadTpRank == 0 && !ThreadTpAttnAllTrue(!pinnedPleChanged)) {
                    // Peer ranks reset in the matching branch below.
                }
            } else if (!independentDecode && threadTpRank > 0) {
                if (!ThreadTpAttnAllTrue(true) && !graph->changed) graph->Reset();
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
                    auto &history = f.requestState->processedTokens;
                    history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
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
    const bool stagedVerifyGraph = graph && graph->indirectVerify && stagedTpVerify;
    const bool sp5Target = threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5;
    if (sp5Target) {
        AssertInFastLLM(firstLayer == 0 && endLayer == block_cnt,
            "Qwen4 SplitPlane5 requires single-stage TP execution.");
        const bool flatCandidate = graph && (decodeEmbedding.weight || dpWave || stagedVerifyGraph);
        if (graph && !flatCandidate) graph = nullptr;
    }
    const bool sp5FastReplay = sp5Target ? ThreadTpAllTrue(graph != nullptr && graph->CanReplay()) : false;
    bool sp5Lockstep = false;
    if (sp5Target && !sp5FastReplay) {
        bool myNeedsWarmup = !graph;
        if (graph && !graph->CanReplay()) {
            auto segIt = graph->recorder.segments.find(0);
            myNeedsWarmup = (segIt == graph->recorder.segments.end()) || !segIt->second.warmed || segIt->second.disabled;
        }
        const bool anyNeedsWarmup = !ThreadTpAllTrue(!myNeedsWarmup);
        // Only lockstep if Ranks 0..3 will run eager (not replaying an already-captured graph).
        const bool myCanLockstep = anyNeedsWarmup && !(graph && graph->CanReplay());
        sp5Lockstep = ThreadTpAllTrue(myCanLockstep);
        // Barrier #1: Wait for Rank 4's isolated Phase-1 capture before Ranks 0..3 touch the pool or GPU.
        threadTpOwner->Barrier();
    }
    if (graph && graph->CanReplay()) {
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            auto &table = weights[layer];
            if (expertSteps.Begin(graph->device, table.data(), table.size(), num_experts_per_tok)) break;
        }
        if (graph->HasSplitPleGraph() && hasPendingDiskPle && !sp5Target) {
            AssertInFastLLM(FastllmCudaGraphLaunch(graph->residentExec),
                "Qwen cross-request target graph part0 replay failed");
            finishPendingDiskPle(false);
            AssertInFastLLM(FastllmCudaGraphLaunch(graph->residentExecPart1),
                "Qwen cross-request target graph part1 replay failed");
        } else {
            finishPendingDiskPle(true);
            if (sp5Target && !sp5FastReplay) {
                // Barrier #2: Ranks 0..3 already have a captured graph; release Rank 4 to launch simultaneously.
                threadTpOwner->Barrier();
            }
            AssertInFastLLM(graph->Replay(), "Qwen cross-request target graph replay failed");
        }
    } else
#endif
    {
#ifdef USE_CUDA
    bool doPrecomputeDFlash = false;
    if (graph) {
        graph->dflashPreValid = false;
        graph->dflashPreRows = 0;
        const bool preAllowedRank = (threadTpRank < 0) || (threadTpRank == 0);
        bool allVerifyWithDFlash = preAllowedRank && (decodeEmbedding.weight || stagedVerifyGraph) && dflash &&
            (dflash->BoundDevice() < 0 || dflash->BoundDevice() == graph->device) &&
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
    }
#endif
    int current = 0;
    bool hasCarriedRead = false;
    std::vector<AttentionBatchRow> attentionRows;
    attentionRows.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        attentionRows.push_back({starts[i], f.inputIds.dims[1], f.pastKeyValues, *f.requestState,
            f.attentionMask, f.positionIds, f.qsaDeviceCompatibleMask, f.qsaPreviousLength,
            f.decodeReserveTokens, f.verificationCapture});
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
    const bool flatWholeGraph = graph && executionMode != ExecutionMode::Hybrid && (decodeEmbedding.weight || dpWave || stagedVerifyGraph);
#endif
    auto runLayerRange = [&](int rangeBegin, int rangeEnd, bool runHead) {
    for (int layer = rangeBegin; layer < rangeEnd; ++layer) {
        ApplyDeviceMap(deviceMap, layer + 1, block_cnt);
        Data localInput, localInjection, localOutput;
#ifdef USE_CUDA
        auto *scratch = graph ? &graph->LayerScratch(layer) : nullptr;
        auto &residual = graph ? (layer > firstLayer ? graph->LayerScratch(layer-1).residual : graph->hidden) : hidden[current];
        auto &next = scratch ? scratch->afterAttention : hidden[1-current];
        auto &mlpInput = scratch ? scratch->input : localInput;
        auto &mlpInjection = scratch ? scratch->injection : localInjection;
        auto &mlpOutput = scratch ? scratch->output : localOutput;
#else
        auto &residual = hidden[current]; auto &next = hidden[1-current];
        auto &mlpInput = localInput; auto &mlpInjection = localInjection; auto &mlpOutput = localOutput;
#endif
        auto dense = [&] {
        const bool lockstep = sp5Lockstep && !FastllmCudaGraphIsCapturingFast();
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
            if (threadTpRank <= 0 && !grouped && graph && !independentDecode &&
                ((graph->usePinnedPle && (frames.size() > 1 || graph->indirectVerify)) || graph->usePackedDiskPle) &&
                graph->pleEmbeddings.cudaData &&
                graph->pleEmbeddings.dims == std::vector<int>({1, rows, pleEmbedDim})) {
                if (graph->usePinnedPle) {
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        AssertInFastLLM(FastllmCudaQwen4GatherPinnedPle(
                            pinnedPleCtx,
                            static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[i],
                            static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData) + 2 * i,
                            static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[i]) * pleEmbedDim,
                            f.inputIds.dims[1]),
                            "Qwen batched pinned GPU PLE gather failed");
                    }
                }
                const std::string plePrefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                Data allKey, allQuery, allVal;
                ProjectPLEInputs(plePrefix, graph->pleEmbeddings, residual, allKey, allQuery, allVal);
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
            if (threadTpRank >= 0) {
                if (!graph && threadTpRank > 0) for (auto *frame : frames) {
                    auto &f = *frame->work;
                    auto &history = f.requestState->processedTokens;
                    history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
                }
                if (lockstep) {
                    FastllmCudaSyncCurrentThreadStream();
                    threadTpOwner->AttnBarrier();
                }
                if (!FastllmCudaCustomP2PBroadcast4(residual.cudaData, int(residual.Count(0)), residual.dataType,
                        threadTpOwner->devices.front(), threadTpOwner->devices[threadTpRank])) {
                    if (threadTpOwner->splitPlane5) {
                        auto attnBar = [](void *ctx) { static_cast<ThreadTpState *>(ctx)->AttnBarrier(); };
                        AssertInFastLLM(FastllmCudaQwen4Tp4P2PBroadcastFromRank(
                            threadTpRank, 0, threadTpOwner->devices.data(),
                            residual.cudaData, residual.cudaData, residual.GetBytes(),
                            attnBar, threadTpOwner),
                            "Qwen4 SplitPlane5 batch PLE P2P broadcast failed.");
                    } else {
                        FastllmNcclBroadcast(residual.cudaData, residual.Count(0), residual.dataType,
                            threadTpOwner->devices.front(), threadTpOwner->devices[threadTpRank]);
                    }
                }
            }
#endif
            hasCarriedRead = false;
        }
        const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".";
        const std::string attn = prefix + "attn_hyper_connection.";
        const std::string mlp = prefix + "mlp_hyper_connection.";
        Data attentionInput, injection, attentionOutput;
        auto borrow = [](Data &out, Data &in) {out.FakeFrom(in,0);out.Resize(in.dims);};
#ifdef USE_CUDA
        if (graph && layer > firstLayer && layer != pleLayer) {
            borrow(attentionInput, graph->layers[layer-1].readInput);
            borrow(injection, graph->layers[layer-1].readInjection);
        } else
#endif
        if (hasCarriedRead) {
            borrow(attentionInput,carriedInput); borrow(injection,carriedInjection);
        } else HyperRead(residual,attn,attentionInput,&injection,nullptr,nullptr,nullptr,dataType);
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
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool sp5 = threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5;
        const bool canDeferDecodeAr = graph && flatWholeGraph && threadTpRank >= 0 && threadTpOwner &&
            threadTpOwner->AttnWidth() == 4 &&
            (FastllmCudaGraphIsCapturingFast() || sp5) &&
            rows >= 1 && rows <= 64 && !Qwen4TensorDumpDirectory();
        allowDeferPrefillAllReduce = canDeferDecodeAr;
        deferredPrefillAllReduceData = nullptr;
        deferredPrefillAllReduceIsMoe = false;
#endif
        if (lockstep) {
            FastllmCudaSyncCurrentThreadStream();
            threadTpOwner->AttnBarrier();
        }
        if (IsLinearAttentionLayer(layer)) {
#ifdef USE_CUDA
            RunBatchGdn(layer, attentionInput, attentionRows, independentDecode, attentionOutput,
                graph ? graph->ConvSpecDevice(layer) : nullptr,
                graph ? graph->GdnSpecDevice(layer) : nullptr);
#else
            RunBatchGdn(layer, attentionInput, attentionRows, independentDecode, attentionOutput);
#endif
        } else {
            Data *pagedMeta = nullptr;
#ifdef USE_CUDA
            if (graph) pagedMeta = &graph->layers[layer].pagedQsaMeta;
            RunBatchQsa(layer, attentionInput, attentionRows, pagedMeta, attentionOutput,
                graph ? graph->QsaPackDevice(layer) : nullptr,
                graph ? graph->QsaMaxCap(layer) : 0);
#else
            RunBatchQsa(layer, attentionInput, attentionRows, pagedMeta, attentionOutput);
#endif
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        allowDeferPrefillAllReduce = false;
#endif
        HyperRead(residual,mlp,mlpInput,&mlpInjection,&attentionOutput,&injection,&next);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (deferredPrefillAllReduceData != nullptr) {
            Data *pendingAr = deferredPrefillAllReduceData;
            deferredPrefillAllReduceData = nullptr;
            ThreadTpAllReduce(*pendingAr);
        }
        if (sp5) {
            static const bool sp5FastScatterEn = []() {
                const char *env = std::getenv("FASTLLM_SP5_FP16_ROUTE_SCATTER");
                return !(env && env[0] == '0');
            }();
            const bool sp5FastMoEScatter = sp5FastScatterEn && rows >= 1 && rows <= 64 &&
                num_experts_per_tok == 8 && FastllmCudaRuntimeArch() == 75 &&
                !targetMoePlans.empty() && targetMoePlans[0].weights &&
                targetMoePlans[0].weights->size() >= 3 && (*targetMoePlans[0].weights)[2] &&
                (*targetMoePlans[0].weights)[2]->dataType == DataType::NVFP4_BLOCK_16_E4M3;
            if (lockstep) {
                FastllmCudaSyncCurrentThreadStream();
                threadTpOwner->Barrier();
            }
            if (sp5FastMoEScatter && mlpInput.dataType == DataType::FLOAT32) {
                AssertInFastLLM(FastllmCudaCustomScatter4to1Fp32ToFp16(
                    mlpInput.cudaData, nullptr, rows, embed_dim,
                    threadTpOwner->devices[threadTpRank]),
                    "Qwen4 SplitPlane5 Scatter4to1Fp16 MoE input push failed.");
            } else {
                AssertInFastLLM(FastllmCudaCustomScatter4to1(
                    mlpInput.cudaData, nullptr, rows, embed_dim, int(mlpInput.dataType),
                    threadTpOwner->devices[threadTpRank]),
                    "Qwen4 SplitPlane5 Scatter4to1 MoE input push failed.");
            }
        }
#endif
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
        if (executionMode == ExecutionMode::Hybrid && mlpInput.dataDevice == CUDA)
            expertSteps.Begin(FastllmCudaGetDevice(), weights[layer].data(),
                weights[layer].size(), num_experts_per_tok);
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool sp5PushRouteNow = [&]() {
            static const bool en = []() {
                const char *env = std::getenv("FASTLLM_SP5_FP16_ROUTE_SCATTER");
                return !(env && env[0] == '0');
            }();
            return en && threadTpRank == 0 && threadTpOwner && threadTpOwner->splitPlane5 &&
                rows >= 1 && rows <= 64 && num_experts_per_tok == 8 &&
                FastllmCudaRuntimeArch() == 75 &&
                !targetMoePlans.empty() && targetMoePlans[0].weights &&
                targetMoePlans[0].weights->size() >= 3 && (*targetMoePlans[0].weights)[2] &&
                (*targetMoePlans[0].weights)[2]->dataType == DataType::NVFP4_BLOCK_16_E4M3;
        }();
        struct Sp5RouteScope {
            bool &flag, &lockFlag;
            bool prevFlag, prevLock;
            Sp5RouteScope(bool &f, bool &lf, bool v, bool lv)
                : flag(f), lockFlag(lf), prevFlag(f), prevLock(lf) { flag = v; lockFlag = lv; }
            ~Sp5RouteScope() { flag = prevFlag; lockFlag = prevLock; }
        } sp5RouteScope(sp5PushRoute, sp5PushRouteLockstep, sp5PushRouteNow,
                        sp5Lockstep && !FastllmCudaGraphIsCapturingFast());
#endif
        // One route and expert invocation for every request segment. Cache
        // admission, dynamic routing and NUMA small-batch dispatch see all rows.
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
            const bool sp5Moe = threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5;
            const bool canDeferMoeAr = threadTpRank >= 0 && threadTpOwner &&
                threadTpOwner->AttnWidth() == 4 &&
                (FastllmCudaGraphIsCapturingFast() || sp5Moe) &&
                rows >= 1 && rows <= 64 && !Qwen4TensorDumpDirectory() &&
                layer + 1 != pleLayer && !(layer + 1 == endLayer && endLayer < block_cnt);
            allowDeferPrefillAllReduce = canDeferMoeAr;
            deferredPrefillAllReduceData = nullptr;
            deferredPrefillAllReduceIsMoe = sp5Moe;
#endif
            RunMoE(targetMoePlans[layer], mlpInput, mlpOutput);
#if !defined(USE_ROCM)
            allowDeferPrefillAllReduce = false;
#endif
        } else if (graph) {
#if !defined(USE_ROCM)
            deferredPrefillAllReduceIsMoe = (threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5);
#endif
            graph->Experts(*this, layer*3+1, targetMoePlans[layer], *scratch,
                frames.front()->work->requestState->batchState->experts[layer]);
        } else {
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
            deferredPrefillAllReduceIsMoe = (threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5);
#endif
            RunMoE(layer, mlpInput, mlpOutput, true, nullptr, nullptr, {},
                &frames.front()->work->requestState->batchState->experts[layer]);
#ifdef USE_CUDA
        }
#endif
        auto tail = [&] {
#ifdef USE_CUDA
        if (graph) {
            if (attentionDpRank < 0) graph->Join(*scratch);
            if (threadTpRank >= 0 && attentionDpRank < 0 && !flatWholeGraph) ThreadTpAllReduce(mlpOutput);
            if (layer + 1 == pleLayer || (layer + 1 == endLayer && endLayer < block_cnt)) {
#if !defined(USE_ROCM)
                if (deferredPrefillAllReduceData != nullptr) {
                    Data *pendingAr = deferredPrefillAllReduceData;
                    deferredPrefillAllReduceData = nullptr;
                    ThreadTpAllReduce(*pendingAr);
                }
#endif
                HyperCombine(next, mlpOutput, mlpInjection, scratch->residual);
                return;
            }
            const std::string prefix = layer + 1 == block_cnt
                ? languagePrefix + "hyper_connection_mixer."
                : languagePrefix + "layers." + std::to_string(layer + 1) + ".attn_hyper_connection.";
            HyperRead(next,prefix,graph->layers[layer].readInput,
                layer+1==block_cnt?nullptr:&graph->layers[layer].readInjection,
                &mlpOutput,&mlpInjection,&scratch->residual,layer+1==block_cnt?FLOAT32:dataType);
#if !defined(USE_ROCM)
            if (deferredPrefillAllReduceData != nullptr) {
                Data *pendingAr = deferredPrefillAllReduceData;
                deferredPrefillAllReduceData = nullptr;
                ThreadTpAllReduce(*pendingAr);
            }
#endif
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
        if (graph && !flatWholeGraph) graph->Dense(layer*3+2, tail); else
#endif
        tail();
        if (sp5Lockstep && !FastllmCudaGraphIsCapturingFast()) {
            FastllmCudaSyncCurrentThreadStream();
            threadTpOwner->Barrier();
        }
        current = 1 - current;
    }
    auto head = [&] {
#ifdef USE_CUDA
        Data &headInput = graph ? graph->layers[block_cnt - 1].readInput : finalHidden;
        Data &output = graph ? graph->logits : logits;
        const int dflashPreRegion = (graph && doPrecomputeDFlash) ? FastllmCudaGraphBeginIndependentRegion() : 0;
#else
        Data &headInput = finalHidden, &output = logits;
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5) {
            if (sp5Lockstep && !FastllmCudaGraphIsCapturingFast()) {
                FastllmCudaSyncCurrentThreadStream();
                threadTpOwner->Barrier();
            }
            AssertInFastLLM(FastllmCudaCustomScatter4to1(
                headInput.cudaData, nullptr, rows, embed_dim, int(headInput.dataType),
                threadTpOwner->devices[threadTpRank]),
                "Qwen4 SplitPlane5 Scatter4to1 head input push failed.");
        }
#endif
        const auto headType = weight["lm_head.weight"].dataType;
        if (headInput.dataType == FLOAT32 &&
            (headType == FLOAT16 || headType == BFLOAT16 || headType == FP8_E4M3_BLOCK_128 || (allVerifying && headType == FP8_E4M3))) {
            ProjectTargetLogits(headInput, output, allVerifying);
        } else {
            Data projected;
            Linear(headInput, weight["lm_head.weight"], Data(), projected);
            ToDataType(projected, output, FLOAT32);
        }
#ifdef USE_CUDA
        if (graph && doPrecomputeDFlash) {
            if (dflashPreRegion) {
                FastllmCudaGraphMarkParallelFirstDone(dflashPreRegion);
                FastllmCudaGraphMarkParallelSecondBegin(dflashPreRegion);
            }
            std::vector<Data> preFeatures;
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!dflash->Captures(layer)) continue;
                Data &src = (layer == firstLayer || layer == pleLayer)
                    ? graph->layers[layer].dflashBoundaryInput
                    : graph->layers[layer - 1].readInput;
                Data part;
                Qwen4BatchView(part, src, starts[0], rows);
                preFeatures.push_back(std::move(part));
            }
            const bool preOk = dflash->PrecomputeAllKv(
                graph->device, rows, preFeatures,
                graph->dflashPreComb, graph->dflashPreProj, graph->dflashPreProjBf16,
                graph->dflashPreCtx, graph->dflashPreHalf, graph->dflashPreAllKvFp16,
                graph->dflashPreAllKv);
            if (dflashPreRegion) {
                FastllmCudaGraphMarkParallelJoin(dflashPreRegion);
            }
            if (preOk) {
                graph->dflashPreValid = true;
                graph->dflashPreRows = rows;
            }
        }
#endif
    };
#ifdef USE_CUDA
    if (graph && !flatWholeGraph) {
        if (runHead && endLayer == block_cnt) graph->Dense(block_cnt*3, head);
    } else
#endif
    if (runHead && endLayer == block_cnt) head();
    };
#ifdef USE_CUDA
    const bool splitFlatPle = flatWholeGraph && !dpWave && !sp5Target && hasPendingDiskPle && pleLayer > firstLayer && pleLayer < endLayer;
    auto embedGraphTokens = [&] {
        if (decodeEmbedding.weight)
            AssertInFastLLM(qwen4::RepeatDecodeEmbedding(graph->tokenUpload.storage,
                *decodeEmbedding.weight, graph->hidden, hcCount), "Qwen graph embedding failed");
    };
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
        if (threadTpRank < 0) graph->PrepareCandidates(frames, weight["lm_head.weight"].dims.front());
        graph->Dense(0, [&] {
            embedGraphTokens();
            runLayerRange(firstLayer, endLayer, true);
            if (threadTpRank < 0) graph->CollectCandidates();
        }, sp5Target && !sp5FastReplay);
    } else {
        finishPendingDiskPle(true);
        if (sp5Target && !sp5FastReplay) {
            // Barrier #2: Eager fallback on Ranks 0..3; release Rank 4 simultaneously.
            threadTpOwner->Barrier();
        }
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
        FinishBatchGraph(*graph, frames, {});
        if (endLayer == block_cnt) Qwen4BorrowCudaStorage(logits, graph->logits);
        hidden[0].FreeSpace();
        Qwen4BorrowCudaStorage(hidden[0], graph->LayerScratch(endLayer - 1).residual);
    }
#endif
        firstLayer = endLayer;
    }
#ifdef USE_CUDA
    auto *graph = lastGraph;
    if (publishKv) publishKv();
    if (graph && independentDecode && (graph->residentExec || (threadTpOwner && graph->complete)))
        graph->StageNextInputs(frames, indexerBudget, indexerCompressRatio);
    if (independentDecode && threadTpOwner) {
        const bool doIndTpSample = threadTpOwner->splitPlane5
            ? ThreadTpAllTrue(graph != nullptr)
            : (graph != nullptr);
        if (doIndTpSample && graph) {
            SampleIndependentTpBatch(*graph, frames);
            if (!graph->usePinnedPle) graph->StageSampledPLE(*this, frames);
        }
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
            const size_t eosCount = 1 + this->eos_token_ids.size() + f.generationConfig.stop_token_ids.size();
            if (f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                (f.generationConfig.output_token_least > 0 && eosCount > 16) ||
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
        bool fastVerifyTop1Done = false;
#if !defined(USE_ROCM)
        static const bool useFastVerifyTop1 = []() {
            const char *e = std::getenv("FASTLLM_SM75_VERIFY_GRAPH_TOP1");
            return !(e && e[0] == '0');
        }();
        bool canFastVerifyTop1 = useFastVerifyTop1 && allVerifying &&
            ((worldSize == 4 && graph != nullptr && FastllmCudaCustomPushTop1Merge4Ready(device)) ||
             (worldSize == 5 && FastllmCudaCustomPushTop1Merge5Ready(device))) &&
            rows > 0 && rows <= 64 && logits.dims.back() == width &&
            logits.Count(0) == uint64_t(rows) * width;
        for (size_t i = 0; i < frames.size() && canFastVerifyTop1; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            if (!cfg.IsSimpleGreedy() || cfg.output_logits || cfg.output_token_least > 0 ||
                std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty()) {
                canFastVerifyTop1 = false;
                break;
            }
        }
        if (canFastVerifyTop1) {
            Qwen4CudaDeviceGuard vguard({device});
            Data localTopK, localScratch;
            Data &topKBuf = graph ? graph->samplingTopK : localTopK;
            Data &scratchBuf = graph ? graph->samplingScratch : localScratch;
            AssertInFastLLM(
                Qwen4PrepareDecodeGraphWorkspace(topKBuf, INT32, {rows, 64}, device) &&
                Qwen4PrepareDecodeGraphWorkspace(scratchBuf, INT32, {rows}, device),
                "Qwen4 TP fast verify Top-1 workspace alloc failed");
            for (size_t i = 0; i < frames.size(); ++i) {
                auto &f = *frames[i]->work;
                if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
            }
            const bool mergeOk = (worldSize == 5)
                ? FastllmCudaCustomPushFastTop1Verify5(
                    static_cast<const float *>(logits.cudaData), width, range.first, rows,
                    topKBuf.cudaData, scratchBuf.cudaData, device)
                : FastllmCudaCustomPushFastTop1Verify4(
                    static_cast<const float *>(logits.cudaData), width, range.first, rows,
                    topKBuf.cudaData, scratchBuf.cudaData, device);
            AssertInFastLLM(mergeOk, "Qwen4 TP fast vectorized verify Top-1 merge failed");
            struct PinnedVerifyTop1Host {
                int32_t *ptr = nullptr;
                ~PinnedVerifyTop1Host() { if (ptr) FastllmCudaHostFree(ptr); }
                int32_t *Get() {
                    if (!ptr) ptr = static_cast<int32_t *>(FastllmCudaTryHostMalloc(64 * sizeof(int32_t)));
                    return ptr;
                }
            };
            static thread_local PinnedVerifyTop1Host pinnedTop1;
            int32_t stackIds[64];
            int32_t *hostIds = pinnedTop1.Get();
            const size_t copyBytes = size_t(rows) * sizeof(int32_t);
            if (hostIds && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    hostIds, scratchBuf.cudaData, copyBytes)) {
                FastllmCudaSyncCurrentThreadStream();
            } else {
                FastllmCudaCopyFromDeviceToHost(stackIds, scratchBuf.cudaData, copyBytes);
                hostIds = stackIds;
            }
            for (size_t b = 0; b < frames.size(); ++b) {
                auto &f = *frames[b]->work;
                f.allVerificationTokens->resize(commonSeq);
                for (int step = 0; step < commonSeq; ++step) {
                    (*f.allVerificationTokens)[step] = hostIds[starts[b] + step];
                }
                f.verificationPrecomputed = true;
            }
            fastVerifyTop1Done = true;
        }
#endif
        bool allNativeSparse = !fastVerifyTop1Done && nativeSampled;
        for (size_t i = 0; i < frames.size() && allNativeSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto *mtp = f.requestState ? f.requestState->mtpState.get() : nullptr;
            if (!mtp || !mtp->sparseProposal || mtp->proposalCount != commonSeq - 1) {
                allNativeSparse = false;
            }
        }
        bool canSparse = !fastVerifyTop1Done && allVerifying && (!nativeSampled || allNativeSparse) && width >= capacity &&
            logits.dims.back() == width && logits.Count(0) == uint64_t(rows) * width;
        std::vector<FastllmCudaTopKRow> topkInputs;
        if (canSparse) topkInputs.reserve(rows);
        for (size_t i = 0; i < frames.size() && canSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            const bool greedy = cfg.IsSimpleGreedy();
            const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
            if (cfg.output_logits || (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity || !f.verificationAccepted)) ||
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
        BatchGraph::SamplerWorkspace fallbackSampling;
        auto *sampling = graph ? &graph->Sampling() : &fallbackSampling;
        canSparse = canSparse && sampling != nullptr && scratchBytes > 0 && (scratchBytes + 3) / 4 <= INT_MAX &&
            candCount <= INT_MAX / 2 &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->scratch, INT32, {int((scratchBytes + 3) / 4)}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->candidates, INT32, {int(candCount * 2)}, device);

        bool sparseDone = false;
        const bool doSparse = !fastVerifyTop1Done && ThreadTpAllTrue(canSparse);
        if (!fastVerifyTop1Done && (doSparse || ThreadTpAllTrue(allVerifying))) {
            if (doSparse) {
                Qwen4CudaDeviceGuard vguard({device});
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    const auto &cfg = f.generationConfig;
                    if (cfg.output_token_least > 0) {
                        uint32_t rowMask = 0u;
                        for (int r = 0; r < commonSeq; ++r) {
                            const int rowCacheLength = f.qsaPreviousLength + r + 1;
                            if (cfg.output_token_least - rowCacheLength + cfg.input_token_length > 0) rowMask |= (1u << r);
                        }
                        if (rowMask != 0u) {
                            std::vector<int> localEos;
                            auto addEos = [&](int id) {
                                if (id >= range.first && id < range.second) localEos.push_back(id - range.first);
                            };
                            addEos(this->eos_token_id);
                            for (int id : this->eos_token_ids) addEos(id);
                            for (int id : cfg.stop_token_ids) addEos(id);
                            if (!localEos.empty() && localEos.size() <= 16) {
                                AssertInFastLLM(::FastllmCudaQwen4MaskEosLogits(
                                    static_cast<float *>(logits.cudaData) + size_t(starts[i]) * width,
                                    commonSeq, width, localEos.data(), int(localEos.size()), rowMask),
                                    "Qwen4 TP batch EOS masking failed.");
                            } else if (!localEos.empty()) {
                                for (int r = 0; r < commonSeq; ++r) {
                                    if (!(rowMask & (1u << r))) continue;
                                    Data span;
                                    Qwen4BatchView(span, logits, starts[i] + r, 1);
                                    FastllmResetLogitsOfEOSAll(1, &span, localEos);
                                }
                            }
                        }
                    }
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
                auto *selected = static_cast<FastllmCudaTopKCandidate *>(sampling->candidates.cudaData);
                bool okTopK = FastllmCudaLogitsTopK(topkInputs.data(), rows, width, selected,
                    sampling->scratch.cudaData, scratchBytes);
                std::vector<FastllmCudaTopKCandidate> fallbackHost;
                if (okTopK) {
                    struct PinnedTopKHost {
                        FastllmCudaTopKCandidate *ptr = nullptr;
                        size_t cap = 0;
                        ~PinnedTopKHost() { if (ptr) FastllmCudaHostFree(ptr); }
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
                    static thread_local PinnedTopKHost pinnedHost;
                    const size_t copyBytes = candCount * sizeof(FastllmCudaTopKCandidate);
                    FastllmCudaTopKCandidate *hostPtr = pinnedHost.Get(candCount);
                    if (hostPtr && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(hostPtr, selected, copyBytes)) {
                        FastllmCudaSyncCurrentThreadStream();
                    } else {
                        fallbackHost.resize(candCount);
                        FastllmCudaCopyFromDeviceToHost(fallbackHost.data(), selected, copyBytes);
                        hostPtr = fallbackHost.data();
                    }
                    {
                        tp.verifyTopKHostPtrs[threadTpRank] = hostPtr;
                        tp.verifyTopKBaseOffsets[threadTpRank] = range.first;
                    }
                }
                if (ThreadTpAllTrue(okTopK)) {
                    if (threadTpRank == 0) {
                        bool exactOk = true;
                        tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                        tp.sharedAcceptedFlags.assign(frames.size(), {});
                        static thread_local std::mt19937_64 tpRng([] {
                            std::random_device rd;
                            return (uint64_t(rd()) << 32) ^ uint64_t(rd());
                        }());
                        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                        std::vector<std::pair<float, int>> merged;
                        merged.reserve(size_t(worldSize) * capacity);
                        const int draftTokens = commonSeq - 1;
                        const int selectorTopK = dflash ? dflash->SelectorTopK() : 0;

                        for (size_t b = 0; b < frames.size() && exactOk; ++b) {
                            const auto &f = *frames[b]->work;
                            const auto &cfg = f.generationConfig;
                            if (cfg.IsSimpleGreedy()) {
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    int bestTok = -1;
                                    float bestScore = -std::numeric_limits<float>::infinity();
                                    bool tied = false;
                                    for (int r = 0; r < worldSize; ++r) {
                                        const auto *shard = tp.verifyTopKHostPtrs[r] + rIdx;
                                        if (shard[0].token < 0) { exactOk = false; break; }
                                        if (shard[0].score > bestScore || bestTok < 0) {
                                            bestTok = tp.verifyTopKBaseOffsets[r] + shard[0].token;
                                            bestScore = shard[0].score;
                                            tied = shard[1].token >= 0 && shard[1].score == bestScore;
                                        } else if (shard[0].score == bestScore) {
                                            tied = true;
                                        }
                                    }
                                    // The dense argmax has its own tie order. Replay it for ambiguous rows.
                                    if (!exactOk || bestTok < 0 || tied) { exactOk = false; break; }
                                    tp.sharedVerifiedTokens[b][step] = bestTok;
                                }
                            } else {
                                int proposalWidth = 0;
                                const int *propTokens = nullptr;
                                const int *propCandIds = nullptr;
                                const float *propCandProbs = nullptr;
                                if (nativeSampled) {
                                    const auto &mtp = *f.requestState->mtpState;
                                    proposalWidth = FastllmCudaLogitsTopKCapacity;
                                    if (!mtp.sparseProposal || mtp.proposals.size() != size_t(draftTokens) ||
                                        mtp.sparseProposalIds.size() != size_t(draftTokens) * proposalWidth ||
                                        mtp.sparseProposalProbs.size() != size_t(draftTokens) * proposalWidth ||
                                        !std::equal(mtp.proposals.begin(), mtp.proposals.end(), f.hostInputTokens->begin() + 1)) {
                                        exactOk = false;
                                        break;
                                    }
                                    propTokens = mtp.proposals.data();
                                    propCandIds = mtp.sparseProposalIds.data();
                                    propCandProbs = mtp.sparseProposalProbs.data();
                                } else {
                                    const auto &q = f.requestState->mtpState->dflashSession->proposal;
                                    proposalWidth = selectorTopK;
                                    if (selectorTopK <= 0 || q.proposalTokens.size() < size_t(draftTokens) ||
                                        q.proposalCandidateIds.size() < size_t(draftTokens) * selectorTopK ||
                                        q.proposalCandidateProbs.size() != q.proposalCandidateIds.size() ||
                                        !std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + draftTokens, f.hostInputTokens->begin() + 1) ||
                                        dflash->PendingProposal(*f.requestState->mtpState->dflashSession).pending) {
                                        exactOk = false;
                                        break;
                                    }
                                    propTokens = q.proposalTokens.data();
                                    propCandIds = q.proposalCandidateIds.data();
                                    propCandProbs = q.proposalCandidateProbs.data();
                                }
                                const int k = std::max(1, std::min(cfg.top_k, capacity));
                                const float topP = std::max(1.0e-6f, std::min(1.0f, cfg.top_p));
                                int keptCount[32];
                                int keptTok[32][FastllmCudaLogitsTopKCapacity];
                                float keptProb[32][FastllmCudaLogitsTopKCapacity];

                                const int perShardScan = std::min(capacity, k + 4);
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    merged.clear();
                                    for (int r = 0; r < worldSize; ++r) {
                                        {
                                            const auto *sh = tp.verifyTopKHostPtrs[r] + rIdx;
                                            const int baseTok = tp.verifyTopKBaseOffsets[r];
                                            int limit = perShardScan;
                                            if (k > 0 && k < capacity && limit < capacity) {
                                                const float kthScore = sh[k - 1].score;
                                                while (limit < capacity && sh[limit].score == kthScore) ++limit;
                                            }
                                            for (int j = 0; j < limit; ++j) {
                                                const auto &c = sh[j];
                                                if (c.token >= 0 && std::isfinite(c.score)) {
                                                    merged.emplace_back(c.score, baseTok + c.token);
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
                                    if (!std::isfinite(maxS)) { exactOk = false; break; }
                                    // Exact top-k (ascending token ID tie-break), matching LLMSampling & MaskTopKFirstLogits.
                                    const int validK = k;
                                    for (int i = 0; i < validK; ++i) keptTok[step][i] = merged[i].second;
                                    keptCount[step] = fastllm::dflash::FilterTopP(validK, topP,
                                        [&](int i) { return merged[i].first; }, keptProb[step]);
                                    if (!keptCount[step]) { exactOk = false; break; }
                                }
                                if (!exactOk) break;
                                const int length = fastllm::dflash::RejectProposals(draftTokens, proposalWidth,
                                    propTokens, propCandIds, propCandProbs,
                                    keptCount, keptTok, keptProb,
                                    tp.sharedVerifiedTokens[b].data(), [&]() { return uniform(tpRng); });
                                tp.sharedAcceptedFlags[b].assign(draftTokens, 0);
                                std::fill_n(tp.sharedAcceptedFlags[b].begin(), length, 1);
                            }
                        }
                        tp.votes[0] = exactOk ? 1 : 0;
                    }
                    tp.Barrier();
                    const bool sparseExactOk = (tp.votes[0] != 0);
                    if (sparseExactOk) {
                        for (size_t b = 0; b < frames.size(); ++b) {
                            auto &f = *frames[b]->work;
                            *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                            if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                                *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                            }
                            f.verificationPrecomputed = true;
                        }
                        sparseDone = true;
                    }
                    // Keep tp.votes[0] and shared verification buffers intact until
                    // every rank finishes reading them before any later ThreadTpAllTrue.
                    tp.Barrier();
                }
            }
            if (!sparseDone) {
                tp.GatherLogits(threadTpRank, logits, [&] {
                    tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                    tp.sharedAcceptedFlags.assign(frames.size(), {});
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        const auto &cfg = f.generationConfig;
                        if (cfg.output_token_least > 0) {
                            uint32_t rowMask = 0u;
                            for (int r = 0; r < commonSeq; ++r) {
                                const int rowCacheLength = f.qsaPreviousLength + r + 1;
                                if (cfg.output_token_least - rowCacheLength + cfg.input_token_length > 0) rowMask |= (1u << r);
                            }
                            if (rowMask != 0u) {
                                std::vector<int> eosIds = {this->eos_token_id};
                                eosIds.insert(eosIds.end(), this->eos_token_ids.begin(), this->eos_token_ids.end());
                                eosIds.insert(eosIds.end(), cfg.stop_token_ids.begin(), cfg.stop_token_ids.end());
                                AssertInFastLLM(::FastllmCudaQwen4MaskEosLogits(
                                    static_cast<float *>(tp.gatheredLogits.cudaData) + size_t(starts[i]) * tp.vocabSize,
                                    commonSeq, tp.vocabSize, eosIds.data(), int(eosIds.size()), rowMask),
                                    "Qwen4 TP full gather EOS masking failed.");
                            }
                        }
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
                });
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                    *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                    if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                        *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                    }
                    f.verificationPrecomputed = true;
                }
                tp.Barrier();
            }
        }
    }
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
            const size_t nEos = 1 + this->eos_token_ids.size() + cfg.stop_token_ids.size();
            if (f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                commonSeq > 32 || (cfg.output_token_least > 0 && nEos > 16) ||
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
                auto &f = *frames[i]->work;
                const auto &cfg = f.generationConfig;
                if (cfg.output_token_least > 0) {
                    uint32_t rowMask = 0u;
                    for (int row = 0; row < commonSeq; ++row) {
                        const int rowCacheLength = f.qsaPreviousLength + row + 1;
                        if (cfg.output_token_least - rowCacheLength + cfg.input_token_length > 0) {
                            rowMask |= (1u << row);
                        }
                    }
                    if (rowMask != 0u) {
                        std::vector<int> eosIds = {this->eos_token_id};
                        eosIds.insert(eosIds.end(), this->eos_token_ids.begin(), this->eos_token_ids.end());
                        eosIds.insert(eosIds.end(), cfg.stop_token_ids.begin(), cfg.stop_token_ids.end());
                        AssertInFastLLM(::FastllmCudaQwen4MaskEosLogits(
                            static_cast<float *>(logits.cudaData) + size_t(starts[i]) * vocab,
                            commonSeq, vocab, eosIds.data(), int(eosIds.size()), rowMask),
                            "Qwen4 batch EOS masking failed.");
                    }
                }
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
        if (f.targetMultiHidden)
            Split(hidden[0], 1, starts[i], starts[i] + sequence, *f.targetMultiHidden);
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

void Qwen4ExpModel::ForwardMtpBatch(const std::vector<BatchedRequest*> &requests,
                                    const std::function<void()> &publishKv) {
    Qwen38ForwardScope dispatch;
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (threadTpOwner && threadTpOwner->hasDFlash) {
        threadTpOwner->FlushPendingDFlash(threadTpRank);
    }
#endif
    const bool persistent = std::all_of(requests.begin(), requests.end(),
        [](const auto *r) { return r->state->servingSlot != nullptr; });
    auto &pool = persistent || threadTpRank >= 0 || (servingCache != nullptr)
        ? servingBatchState : requests.front()->state->batchState;
    if (!pool) pool = std::make_shared<RequestBatchState>();
    auto batchState = pool;
    for (auto *r : requests) r->state->batchState = batchState;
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
    const int verifyBatchCount = int(std::count_if(requests.begin(), requests.end(),
        [](const BatchedRequest *br) { return br && br->verify; }));
    const int adaptiveLookahead = (threadTpOwner && threadTpOwner->hasDFlash &&
        !threadTpOwner->ranks.empty() && threadTpOwner->ranks[0]->dflash && verifyBatchCount >= 4)
        ? threadTpOwner->ranks[0]->dflash->EffectiveLookahead(verifyBatchCount)
        : 0;
#endif
    const float minP = DraftMinProbability();
    if (minP > 0.f && (!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave)) {
        // A common prefix keeps all lanes in a single rectangular verification
        // graph. Each position depends only on the preceding proposal prefix.
        int width = std::numeric_limits<int>::max();
        for (auto *r : requests) {
            if (r->verify) width = ConfidentDrafts(*r->state->mtpState, width, minP);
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
        if (r->verify) {
            auto &mtp = *r->state->mtpState;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const bool needTrimProposal = adaptiveLookahead > 0 && int(mtp.proposals.size()) > adaptiveLookahead;
            if (dflash && mtp.dflashSession) {
                auto pv = dflash->PendingProposal(*mtp.dflashSession);
                if (pv.pending) {
                    const bool okAsync = !needTrimProposal && GetCudaEmbedding() && !GetLowMemMode() &&
                        !r->config->IsSimpleGreedy() &&
                        pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && pv.tokensCuda != nullptr &&
                        pv.hostTokens != nullptr && pv.hostIds != nullptr && pv.hostProbs != nullptr &&
                        pv.slots >= int(mtp.proposals.size());
                    if (okAsync) {
                        usedAsyncProposal[i] = true;
                        asyncViews[i] = pv;
                        asyncViews[i].slots = int(mtp.proposals.size());
                        if (pv.readyEvent && waitedProposalEvents.insert(pv.readyEvent).second) {
                            FastllmCudaCurrentThreadStreamWaitEvent(pv.readyEvent);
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
            }
            if (needTrimProposal && !usedAsyncProposal[i]) {
                // Exact prefix truncation so freshly prefilled requests joining a batch>=4
                // immediately hit the pre-captured adaptive (bs * 6) CUDA graph on step 1.
                mtp.proposals.resize(adaptiveLookahead);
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
            if (!mtp.targetCheckpointPrepared && !IsSplitPlane5Rank4()) {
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
        storage.owned.emplace_back(new ForwardState(*this, executionMode, 1,
            r->input, r->mask, r->position, *r->cache, *r->config, r->lastTokens, &r->logits,
            r->verify && !dflash ? &r->hidden : nullptr, r->verify ? &r->verified : nullptr,
            r->verify ? &r->accepted : nullptr,
            r->verify ? &r->state->mtpState->targetCapture : nullptr,
            !r->verify, false, r->verify, &r->tokens, r->verify, nullptr, nullptr));
        frames.push_back(storage.owned.back().get());
        if (servingCache && i < servingCache->nativeMtpVerifiers.size()) {
            frames.back()->work->mtpVerifierSlot = &servingCache->nativeMtpVerifiers[i];
        }
    }
    static const bool batchMtpProf = std::getenv("FASTLLM_QWEN4_MTP_PROFILE") != nullptr;
    const bool doBatchMtpProf = batchMtpProf && (threadTpRank <= 0) &&
        std::any_of(requests.begin(), requests.end(), [](const BatchedRequest *br) { return br && br->verify; });
    auto bmNow = [&]() {
        if (doBatchMtpProf) ForceDeviceSync();
        return std::chrono::steady_clock::now();
    };
    const auto bmT0 = bmNow();
    const int batch = int(frames.size());
    int first = batch;
    // A DP verification wave pairs one target invocation with its peer.
    if ((!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave) &&
        servingCache && servingCache->graphBatchStride > 1 && batch <= maxBatch) {
        const int rows = requests.front()->input.dims[1];
        const bool verify = requests.front()->verify;
        const bool planned = (verify ? (rows >= 2 && rows <= servingCache->verifyLookahead + 1) : rows == 1) &&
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
        auto tail = ForwardTargetBatch({frames.begin() + first, frames.end()}, publishKv);
        for (auto &out : tail) outputs.push_back(std::move(out));
    }
    const auto bmT1 = bmNow();
    // Restore the target's exact-projection/GDN scopes before draft execution,
    // just as the single-request ForwardTarget call does.
    frames.clear();
    while (!storage.owned.empty()) storage.owned.pop_back();
    bool anyAsyncDFlash = false;
#ifdef USE_CUDA
    bool ranBatchedDFlash = false;
    if (threadTpOwner && threadTpOwner->hasDFlash) {
        auto &tp = *threadTpOwner;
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
                int accepted = 0;
                AssertInFastLLM(r.config->IsSimpleGreedy() || r.accepted.size() == mtp.proposals.size(),
                    "Qwen4 TP batched verifier returned an invalid acceptance shape.");
                while (accepted < (int)mtp.proposals.size() &&
                    (r.config->IsSimpleGreedy() ? r.verified[accepted] == mtp.proposals[accepted]
                                               : r.accepted[accepted] != 0)) ++accepted;
                const int committed = accepted + 1;
                r.output.assign(mtp.proposals.begin(), mtp.proposals.begin() + accepted);
                r.output.push_back(r.verified[accepted]);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                mtp.targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                verifyCommitted.push_back(committed);
                verifyAnchors.push_back(r.output.back());
                verifyConfigs.push_back(r.config);
                if (threadTpRank == 0 && dflash) {
                    verifySessions.push_back(mtp.dflashSession.get());
                }
            }
            QwenDFlashRuntime::DraftBatchAsync asyncDraft;
            std::vector<std::vector<int>> batchProposals;
            const bool tpDraftHead = (tp.devices.size() == 2 || tp.devices.size() == 4 || tp.devices.size() == 5) &&
                                      tp.ranks[0]->dflash && tp.ranks[0]->dflash->HasTp2DraftHeads();
            const auto dfT0 = bmNow();
            bool allDraftReady = true;
            const int draftBatch = int(verifyReqs.size());
            const int totalDraftRows = tpDraftHead
                ? draftBatch * tp.ranks[0]->dflash->EffectiveLookahead(draftBatch) : 0;
            if (tpDraftHead) {
                const bool myDraftReady = (threadTpRank == 0 && dflash)
                    ? dflash->HasDraftBatchExec(tp.devices[0], draftBatch)
                    : (threadTpRank > 0
                           ? tp.ranks[0]->dflash->HasTp2PeerDraftHeadExec(tp.devices[threadTpRank], totalDraftRows)
                           : true);
                allDraftReady = ThreadTpAllTrue(myDraftReady);
                if (!allDraftReady) {
                    // Serialize peer draft-head captures one rank at a time so global CUDA graph
                    // memory pool capture never contends across peers or with Rank 0.
                    for (int capRank = 1; capRank < int(tp.devices.size()); ++capRank) {
                        if (threadTpRank == capRank) {
                            tp.ranks[0]->dflash->CaptureTp2PeerDraftHeadOnly(tp.devices[threadTpRank], totalDraftRows);
                        }
                        tp.Barrier();
                    }
                }
            }
            if (threadTpRank == 0 && dflash) {
                Qwen4DraftCaptureScope allowDraft;
                const int dflashDev = dflash->AppendBatch(*this, verifySessions, verifyCommitted);
                dflash->SetTp2PeerHeadActive(tpDraftHead);
                std::function<void()> beforeLaunch;
                if (tpDraftHead && !allDraftReady) {
                    beforeLaunch = [&]() { tp.Barrier(); };
                }
                batchProposals = dflash->DraftBatch(*this, dflashDev, verifySessions, verifyAnchors, verifyConfigs,
                                                    &asyncDraft, beforeLaunch);
                dflash->SetTp2PeerHeadActive(false);
            } else if (threadTpRank > 0 && tpDraftHead) {
                if (!allDraftReady) {
                    tp.Barrier();
                }
                tp.ranks[0]->dflash->LaunchTp2PeerDraftHead(tp.devices[threadTpRank], totalDraftRows, false);
            }
            const auto dfT1 = bmNow();
            for (size_t k = 0; k < verifyReqs.size(); ++k) {
                auto &r = *verifyReqs[k];
                auto &mtp = *r.state->mtpState;
                const int committed = verifyCommitted[k];
                if (!IsSplitPlane5Rank4()) {
                    FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
                }
                r.tokens = r.output;
                r.positions.resize(committed);
                mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
            }
#if !defined(USE_ROCM)
            static const bool enableTpAsyncDFlash = []() {
                const char *e = std::getenv("FASTLLM_TP_ASYNC_DFLASH");
                return !(e && e[0] == '0');
            }();
            const bool canDeferDraft = enableTpAsyncDFlash && allDraftReady && !batchMtpProf &&
                pleDiskReader == nullptr && tp.ranks.size() <= 8 &&
                (threadTpRank != 0 || asyncDraft.active);
            const bool deferDraft = (enableTpAsyncDFlash && allDraftReady && !batchMtpProf &&
                pleDiskReader == nullptr && tp.ranks.size() <= 8)
                ? ThreadTpAllTrue(canDeferDraft) : false;
            if (deferDraft) {
                const int slotsPerReq = tp.ranks[0]->dflash->EffectiveLookahead(draftBatch);
                if (threadTpRank == 0) {
                    tp.pendingDFlashDraft = std::make_shared<QwenDFlashRuntime::DraftBatchAsync>(std::move(asyncDraft));
                    tp.pendingDFlashActive.store(true, std::memory_order_release);
                }
                if (threadTpRank >= 0 && threadTpRank < 8) {
                    tp.pendingDFlashRankKeys[threadTpRank].clear();
                    tp.pendingDFlashRankKeys[threadTpRank].reserve(verifyReqs.size());
                }
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals.assign(slotsPerReq, -1);
                    if (threadTpRank >= 0 && threadTpRank < 8 && r.cache && !r.cache->empty()) {
                        tp.pendingDFlashRankKeys[threadTpRank].push_back(&r.cache->front().first);
                    }
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                }
            } else
#endif
            {
                if (threadTpRank == 0 && dflash) {
                    if (asyncDraft.active) {
                        batchProposals = dflash->FinishDraftBatch(asyncDraft);
                    }
                    tp.sharedBatchProposals = std::move(batchProposals);
                }
                tp.Barrier();
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = tp.sharedBatchProposals[k];
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                }
            }
#if !defined(USE_ROCM)
            if (threadTpRank == 0 && pleDiskReader != nullptr && pleLayer >= 0 && !verifyReqs.empty() &&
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
#endif
            if (doBatchMtpProf && !verifyReqs.empty()) {
                const auto dfT2 = bmNow();
                auto bmMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                static int dfSteps = 0, dfToks = 0;
                static double dfVer = 0, dfDrf = 0, dfFin = 0;
                dfSteps++;
                dfToks += verifyCommitted[0];
                dfVer += bmMs(bmT0, bmT1);
                dfDrf += bmMs(dfT0, dfT1);
                dfFin += bmMs(dfT1, dfT2);
                if (dfSteps % 20 == 0) {
                    const double avgStep = (dfVer + dfDrf + dfFin) / dfSteps;
                    const double avgTok = double(dfToks) / dfSteps;
                    printf("[Qwen4BatchDFlashProf] steps=%d avgAccept=%.2f/%d | verify=%.2fms draft=%.2fms finish=%.2fms total=%.2fms => %.1f tok/s\n",
                           dfSteps, avgTok, int(verifyReqs[0]->state->mtpState->proposals.size()) + 1,
                           dfVer / dfSteps, dfDrf / dfSteps, dfFin / dfSteps, avgStep,
                           avgStep > 0 ? (avgTok * 1000.0 / avgStep) : 0.0);
                    fflush(stdout);
                }
            }

        }
    }
    const bool canAsyncSingleDFlash = pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim);
    if (!ranBatchedDFlash && !threadTpOwner && dflash &&
        (requests.size() > 1 || (requests.size() == 1 && !canAsyncSingleDFlash))) {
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
        if (allSameDev && (verifyReqs.size() > 1 || (verifyReqs.size() == 1 && !canAsyncSingleDFlash))) {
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
                    auto *idFloats = reinterpret_cast<float *>(r.input.cpuData);
                    for (int k = 0; k < pv.slots; ++k) {
                        r.tokens[k + 1] = mtp.proposals[k];
                        if (idFloats) idFloats[k + 1] = float(mtp.proposals[k]);
                    }
                    if (r.state->deferredPinnedPleAdvance) {
                        int p1 = r.state->previousToken1 < 0 ? eosToken : r.state->previousToken1;
                        int p2 = r.state->previousToken2 < 0 ? eosToken : r.state->previousToken2;
                        for (int tok : r.tokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                        r.state->previousToken1 = p1;
                        r.state->previousToken2 = p2;
                        r.state->processedTokens.insert(r.state->processedTokens.end(),
                            r.tokens.begin(), r.tokens.end());
                        r.state->deferredPinnedPleAdvance = false;
                    }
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
                int accepted = 0;
                AssertInFastLLM(r.config->IsSimpleGreedy() || r.accepted.size() == mtp.proposals.size(),
                    "Qwen4 batched verifier returned an invalid acceptance shape.");
                while (accepted < (int)mtp.proposals.size() &&
                    (r.config->IsSimpleGreedy() ? r.verified[accepted] == mtp.proposals[accepted]
                                               : r.accepted[accepted] != 0)) ++accepted;
                const int committed = accepted + 1;
                r.output.assign(mtp.proposals.begin(), mtp.proposals.begin() + accepted);
                r.output.push_back(r.verified[accepted]);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                mtp.targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                verifySessions.push_back(mtp.dflashSession.get());
                verifyCommitted.push_back(committed);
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
            for (size_t k = 0; k < verifyReqs.size(); ++k) {
                auto &r = *verifyReqs[k];
                auto &mtp = *r.state->mtpState;
                const int committed = verifyCommitted[k];
                FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
                r.tokens = r.output;
                r.positions.resize(committed);
                mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
            }
            // 4. Leave batched Draft in flight asynchronously when next verify can
            //    read proposal tokens directly on GPU, overlapping all CPU scheduler
            //    + PrepareBatchGraph work behind DraftGraph!
            bool allowAsyncBatchOut = false;
#if !defined(USE_ROCM)
            allowAsyncBatchOut = asyncDraft.active &&
                asyncDraft.resultsCuda != nullptr && asyncDraft.slots > 0 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && threadTpRank < 0 && !threadTpState &&
                executionMode == ExecutionMode::Gpu && !kvMemConfig.enabled &&
                !GetKVCacheInCPU() && GetFastllmEnv().cudaGraph && GetCudaEmbedding() &&
                !GetLowMemMode() && verifyReqs.size() == requests.size() &&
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
            auto *idFloats = reinterpret_cast<float *>(r.input.cpuData);
            for (int k = 0; k < pv.slots; ++k) {
                r.tokens[k + 1] = mtp.proposals[k];
                if (idFloats) idFloats[k + 1] = float(mtp.proposals[k]);
            }
            if (r.state->deferredPinnedPleAdvance) {
                int p1 = r.state->previousToken1 < 0 ? eosToken : r.state->previousToken1;
                int p2 = r.state->previousToken2 < 0 ? eosToken : r.state->previousToken2;
                for (int tok : r.tokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                r.state->previousToken1 = p1;
                r.state->previousToken2 = p2;
                r.state->processedTokens.insert(r.state->processedTokens.end(),
                    r.tokens.begin(), r.tokens.end());
                r.state->deferredPinnedPleAdvance = false;
            }
            dflash->ClearPendingProposal(*mtp.dflashSession);
        }
#endif
        int accepted = 0;
        AssertInFastLLM(r.config->IsSimpleGreedy() || r.accepted.size() == mtp.proposals.size(),
            "Qwen4 batched verifier returned an invalid acceptance shape.");
        while (accepted < (int)mtp.proposals.size() &&
            (r.config->IsSimpleGreedy() ? r.verified[accepted] == mtp.proposals[accepted]
                                       : r.accepted[accepted] != 0)) ++accepted;
        const int committed = accepted + 1;
        r.output.assign(mtp.proposals.begin(), mtp.proposals.begin() + accepted);
        r.output.push_back(r.verified[accepted]);
        if (dflash) {
            bool allowAsyncDraft = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            allowAsyncDraft = requests.size() == 1 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && !r.config->IsSimpleGreedy() &&
                threadTpRank < 0 && !threadTpState && executionMode == ExecutionMode::Gpu &&
                !kvMemConfig.enabled && !GetKVCacheInCPU() && GetFastllmEnv().cudaGraph &&
                GetCudaEmbedding() && !GetLowMemMode();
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
            FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
            r.tokens = r.output;
            r.positions.resize(committed);
            mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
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
            if (!IsSplitPlane5Rank4()) {
                FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
                if (committed < r.hidden.dims[1]) {
                    if (r.hidden.dims.size() == 3 && r.hidden.dims[0] == 1 && r.hidden.strides.size() == 3 &&
                        r.hidden.strides[1] == (uint64_t)r.hidden.dims[2] && r.hidden.strides[2] == 1 &&
                        r.hidden.dataDevice == DataDevice::CUDA && r.hidden.cudaData != nullptr) {
                        const uint64_t w = r.hidden.dims[2];
                        r.hidden.dims[1] = committed;
                        r.hidden.strides[0] = uint64_t(committed) * w;
                        r.hidden.expansionDims.clear();
                        r.hidden.expansionSize = uint64_t(committed) * w;
                        r.hidden.expansionBytes = r.hidden.expansionSize * r.hidden.unitSize;
                    } else {
                        Data prefix;
                        Split(r.hidden, 1, 0, committed, prefix);
                        r.hidden.CopyFrom(prefix);
                    }
                }
            }
            r.tokens = r.output;
            r.positions.resize(committed);
            mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
            drafts.push_back(&r);
        }
    }
    const auto bmT2 = bmNow();
    bool batchDraft = !threadTpOwner;
#ifdef USE_CUDA
    if (threadTpOwner && !drafts.empty()) {
        batchDraft = ThreadTpAllTrue(executionMode == ExecutionMode::Gpu && !threadTpOwner->hybrid.hostMoe &&
            (IsSplitPlane5Rank4() || std::all_of(drafts.begin(), drafts.end(), [](const auto *r) {
                return r->positions.size() == r->tokens.size() &&
                       r->state->mtpState->key.dims.size() == 3;
            })));
    }
#endif
    if (!batchDraft) {
        for (auto *r : drafts)
            GenerateMtpProposals(*r->state->mtpState, *r->config, r->hidden, r->tokens, r->positions);
    } else if (!drafts.empty()) {
        GenerateMtpProposalBatch(drafts);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // M10C: Prefetch next verify step's disk-backed PLE ngram rows asynchronously while
        // the scheduler prepares the next batch (same overlap as DFlash!).
        if (pleDiskReader != nullptr && pleLayer >= 0 &&
            pleNgramDiskWeight.isDiskWeight && pleNgramDiskWeight.dataType == DataType::FP8_E4M3) {
            std::vector<int32_t> prefetchRows;
            size_t totalToks = 0;
            for (auto *rp : drafts) totalToks += 1 + rp->state->mtpState->proposals.size();
            prefetchRows.reserve(totalToks * ngramHeads);
            auto batchPrefetch = std::make_shared<MtpRuntimeState::DiskPlePrefetchBatch>();
            batchPrefetch->requests = drafts.size();
            const int eosToken = this->eos_token_id;
            for (size_t k = 0; k < drafts.size(); ++k) {
                auto &r = *drafts[k];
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
#endif
    }
    if (doBatchMtpProf && !drafts.empty()) {
        const auto bmT3 = bmNow();
        auto bmMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        static int bmSteps = 0, bmToks = 0, bmProp = 0, bmAcc = 0;
        static double bmVer = 0, bmFin = 0, bmDrf = 0;
        bmSteps++;
        const int curToks = int(drafts[0]->output.size());
        const int curProp = int(drafts[0]->state->mtpState->proposals.size());
        bmToks += curToks;
        bmAcc += std::max(0, curToks - 1);
        bmProp += curProp;
        bmVer += bmMs(bmT0, bmT1);
        bmFin += bmMs(bmT1, bmT2);
        bmDrf += bmMs(bmT2, bmT3);
        if (bmSteps % 20 == 0) {
            const double avgStep = (bmVer + bmFin + bmDrf) / bmSteps;
            const double avgTok = double(bmToks) / bmSteps;
            const double avgK = double(bmProp) / bmSteps;
            const double hitPct = bmProp > 0 ? (100.0 * double(bmAcc) / double(bmProp)) : 0.0;
            printf("[Qwen4BatchMtpProf] steps=%d avgAccept=%.2f avgK=%.2f hit=%.1f%% | verify=%.2fms finish=%.2fms draft=%.2fms total=%.2fms => %.1f tok/s\n",
                   bmSteps, avgTok, avgK, hitPct, bmVer / bmSteps, bmFin / bmSteps, bmDrf / bmSteps, avgStep,
                   avgStep > 0 ? (avgTok * 1000.0 / avgStep) : 0.0);
            fflush(stdout);
        }
    }
#ifdef USE_CUDA
    // Publish request state, including speculative rollback, without draining
    // the independent expert-admission stream. When async DFlash drafting is in
    // flight on GPU, PublishDecodeServingCache records a lightweight event so
    // the next Verify overlaps cleanly behind Draft with zero CPU wait.
    if (!anyAsyncDFlash && threadTpRank < 0) {
        FastllmCudaSyncCurrentThreadStream();
    }
#endif
}

#ifdef USE_CUDA
namespace {
struct MtpDraftDeviceChainState {
    int step = 0;
    bool sampled = false;
    bool sparseSampled = false;
    const Data *prevTokenFloat = nullptr;
    int32_t *outTokenIdDest = nullptr;
    float *rank0SavedRow = nullptr;
    float *rank0LseOut = nullptr;
    int32_t *rank0TokOut = nullptr;
    int32_t *rank0SparseIds = nullptr;
    float *rank0SparseProbs = nullptr;
    float temperature = 1.0f;
    float topP = 1.0f;
    int32_t topK = 0;
    float temperatures[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float topPs[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    int32_t topKs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t batchSize = 1;
    Data *outHiddenPtr = nullptr;
    const Data *outTokenFloatPtr = nullptr;
    bool succeeded = false;
};
static thread_local MtpDraftDeviceChainState *g_mtpDraftDeviceChain = nullptr;
} // namespace
#endif

std::vector<int> Qwen4ExpModel::RunMtpDraftBatch(
        const std::vector<BatchedRequest*> &requests, const std::vector<Data*> &hidden,
        std::vector<Data> &nextHidden, std::vector<float> &probabilities,
        const Data *deviceIds, float *nextEmbeddingIds, float *peaks) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (IsSplitPlane5Rank4()) {
        auto &tp = *threadTpOwner;
        const int dev4 = tp.devices[4];
        FastllmCudaSetDevice(dev4);
        if (!mtpDraftLmHeadReady && !mtpDraftLmHeadAttempted) PrepareMtpDraftLmHeadWeight();
        if (!cachedAllDraftHeadChecked) {
            cachedAllDraftHeadReady = ThreadTpAllTrue(mtpDraftLmHeadReady);
            cachedAllDraftHeadChecked = true;
        }
        const bool useDraftLmHead = cachedAllDraftHeadReady;
        const int batchB = int(requests.size());
        Data sampleHidden, halfHeadInput, headLogits, logits;
        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(sampleHidden, FLOAT32, {1, batchB, embed_dim}, dev4),
            "Qwen4 SplitPlane5 Rank4 MTP draft hidden alloc failed.");
        tp.Barrier();
        AssertInFastLLM(FastllmCudaCustomScatter4to1(
            nullptr, sampleHidden.cudaData, batchB, embed_dim, int(DataType::FLOAT32), dev4),
            "Qwen4 SplitPlane5 Rank4 MTP draft Scatter4to1 recv failed.");
        if (!useDraftLmHead && sampleHidden.dataType == FLOAT32 &&
            (weight["lm_head.weight"].dataType == FLOAT16 ||
             weight["lm_head.weight"].dataType == FP8_E4M3_BLOCK_128)) {
            Linear(sampleHidden, weight["lm_head.weight"], Data(), logits);
        } else {
            Data *headInput = &sampleHidden;
            if (useDraftLmHead && sampleHidden.dataType == FLOAT32) {
                ToDataType(sampleHidden, halfHeadInput, FLOAT16);
                headInput = &halfHeadInput;
            }
            Linear(*headInput, useDraftLmHead ? mtpDraftLmHeadWeight : weight["lm_head.weight"], Data(), headLogits);
            ToDataType(headLogits, logits, FLOAT32);
        }
        nextHidden.resize(requests.size());
        probabilities.assign(requests.size(), 1);
        if (requests.size() > 1 &&
            std::all_of(requests.begin(), requests.end(), [](const auto *r) {
                return r->state->mtpState->sampleProposal;
            })) {
            std::vector<MtpRuntimeState*> states;
            states.reserve(requests.size());
            for (auto *request : requests) states.push_back(request->state->mtpState.get());
            return SampleThreadTpMtpBatch(states, logits, peaks);
        }
        std::vector<int> result(requests.size(), -1);
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &mtp = *requests[i]->state->mtpState;
            Data row;
            Qwen4BatchView(row, logits, i, 1);
            if (mtp.sampleProposal) {
                result[i] = SampleMtpDraftLogits(mtp, row, false, mtp.proposalCount);
                continue;
            }
            Data top;
            TopK(row, top, 1);
            top.ToDevice(CPU);
            auto *values = reinterpret_cast<float *>(top.cpuData);
            const auto range = qwen4_tp::VocabRange(tp.vocabSize, tp.devices.size(), 4);
            auto &local = tp.topCandidates[4];
            local.resize(1);
            local[0] = {int(values[0] + 1e-3f) + range.first, values[1]};
            if (mtp.proposalMinProbability > 0.f) {
                tp.topProbabilities[4] = {values[1], Qwen4TopProbability(row, values[1])};
            }
            tp.Barrier();
            auto best = tp.topCandidates.front()[0];
            for (size_t r = 1; r < tp.topCandidates.size(); ++r) {
                const auto &cand = tp.topCandidates[r][0];
                if (qwen4_tp::Top1Before(cand.first, cand.second, best.first, best.second)) best = cand;
            }
            result[i] = best.first;
            if (mtp.proposalMinProbability > 0.f) {
                probabilities[i] = qwen4_tp::MergeTopProbability(tp.topProbabilities);
            }
            tp.Barrier();
        }
        return result;
    }
#endif
    ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
    Data localHidden, localEmbeddings;
#ifdef USE_CUDA
    MtpDraftDeviceChainState *dc = g_mtpDraftDeviceChain;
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
    Qwen4MtpGdnModeGuard decodeScope(true, rowsPerRequest == 1);
    bool sameRowsLocal = true;
    for (size_t i = 1; sameRowsLocal && i < requests.size(); ++i)
        sameRowsLocal = (draftRows(i) == rowsPerRequest);
    bool indirect = (dc != nullptr) ? sameRowsLocal : ThreadTpAttnAllTrue(UsesNativeMtpServingGraphs() &&
        sameRowsLocal &&
        requests.size() <= size_t(qwen4::BatchQsaPackCapacity()) &&
        qwen4::CanBatchQsa(*hidden.front(), dataType, indexerKvHeads, head_dim));
    BatchGraph *graph = nullptr;
    std::shared_ptr<BatchGraph> ownedDraftGraph;
    if (indirect) {
        // All draft steps with this shape execute the same layer. The sampler owns
        // the per-step RNG and proposal slot outside the graph.
        const int phaseId = dc ? ((dc->sparseSampled ? 30 : (dc->sampled ? 20 : 10)) + dc->step) : 0;
        const auto indKey = RequestBatchState::IndirectKey(requests.size(), rowsPerRequest);
        ownedDraftGraph = pool.Select(phaseId, indKey, maxBatch, servingCache.get());
        const auto prevOwned = ownedDraftGraph;
        if (PrepareBatchGraph(ownedDraftGraph, {}, requests, hidden, 0, -1, nullptr, false, true)) graph = ownedDraftGraph.get();
        if (ownedDraftGraph != prevOwned) pool.Store(phaseId, indKey, ownedDraftGraph);
        static const bool useFastDraftChain = []() {
            const char *e = std::getenv("FASTLLM_SM75_DRAFT_FAST_CHAIN");
            return !(e && e[0] == '0');
        }();
        if ((dc == nullptr || !useFastDraftChain) && threadTpRank >= 0 && !ThreadTpAttnAllTrue(graph != nullptr)) graph = nullptr;
    }
    if (!graph && dc == nullptr) {
        RequestBatchState::Key key;
        for (size_t i = 0; i < requests.size(); ++i) {
            key.push_back(uint64_t(uintptr_t(requests[i]->state)));
            key.push_back(draftRows(i));
        }
        const int draftPhase = int(requests.front()->state->mtpState->proposals.size());
        ownedDraftGraph = pool.Select(draftPhase, key, maxBatch);
        const auto prevOwned = ownedDraftGraph;
        if (PrepareBatchGraph(ownedDraftGraph, {}, requests, hidden)) graph = ownedDraftGraph.get();
        if (ownedDraftGraph != prevOwned) pool.Store(draftPhase, key, ownedDraftGraph);
    }
    if (threadTpRank >= 0) {
        const int gState = (graph == nullptr) ? 0 : (graph->changed ? 1 : 2);
        if (dc != nullptr) {
            if (!ThreadTpAttnAllTrue(gState == 2)) {
                if (!ThreadTpAttnAllTrue(gState != 0)) {
                    graph = nullptr;
                } else if (gState == 2) {
                    graph->Reset();
                }
            }
        } else {
            if (!ThreadTpAttnAllTrue(gState != 0)) {
                graph = nullptr;
            } else {
                const bool allUnchanged = ThreadTpAttnAllTrue(gState == 2);
                if (gState == 2 && !allUnchanged) graph->Reset();
            }
        }
    }
    if (dc != nullptr && graph == nullptr) dc = nullptr;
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
    const bool useDc = (dc != nullptr && graph != nullptr && threadTpRank >= 0 &&
                        executionMode == ExecutionMode::Gpu &&
                        requests.size() >= 1 && requests.size() <= 8 &&
                        (requests.size() == 1 || !dc->sampled || dc->sparseSampled));
    if (useDc) {
        const int batchB = static_cast<int>(requests.size());
        graph->draftTokenUpload.device = graph->device;
        AssertInFastLLM(
            Qwen4PrepareDecodeGraphWorkspace(graph->draftTokenIds, FLOAT32, {1, rows}, graph->device) &&
            Qwen4PrepareDecodeGraphWorkspace(graph->embeddings, FLOAT32, {1, rows, embed_dim}, graph->device) &&
            Qwen4PrepareDecodeGraphWorkspace(graph->samplingTopK, FLOAT32, {1, 1, 2}, graph->device) &&
            Qwen4PrepareDecodeGraphWorkspace(graph->draftOutId, INT32, {batchB}, graph->device) &&
            Qwen4PrepareDecodeGraphWorkspace(graph->draftOutFloat, FLOAT32, {std::max(4, batchB)}, graph->device),
            "Qwen4 TP4 draft device-chain workspace alloc failed");
        if (!dc->sampled && batchB > 1) {
            AssertInFastLLM(
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSampleScratch, INT32, {batchB * 64}, graph->device),
                "Qwen4 TP4 multi-request draft device-chain scratch alloc failed");
        }
        if (dc->prevTokenFloat != nullptr) {
            AssertInFastLLM(rows <= 8 && FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                graph->draftTokenIds.cudaData, dc->prevTokenFloat->cudaData, size_t(rows) * sizeof(float)),
                "Qwen4 TP4 draft device-chain token copy failed");
        } else {
            graph->draftTokenUpload.Upload(graph->draftTokenIds, tokens.data(), size_t(rows) * sizeof(float));
        }
        if (dc->sparseSampled) {
            const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize, 4, threadTpRank);
            const int shardVocab = range.second - range.first;
            const size_t scratchBytes = FastllmCudaLogitsTopKWorkspaceBytes(batchB, shardVocab);
            graph->draftSampleCtrlUpload.device = graph->device;
            const int ctrlInts = (batchB == 1) ? 10 : 32;
            AssertInFastLLM(
                scratchBytes > 0 &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSampleCtrl, INT32, {ctrlInts}, graph->device) &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSamplePartial, INT32, {batchB * FastllmCudaLogitsTopKCapacity * 2}, graph->device) &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSampleScratch, INT32, {int((scratchBytes + 3) / 4)}, graph->device),
                "Qwen4 TP4 sparse sampled draft device-chain workspace alloc failed");
            if (batchB == 1) {
                struct SparseSampleCtrlPacket {
                    int32_t *rank0SparseIds;
                    float *rank0SparseProbs;
                    int32_t *rank0TokOut;
                    float temperature;
                    float topP;
                    int32_t topK;
                    int32_t _pad;
                } ctrlPkt{dc->rank0SparseIds, dc->rank0SparseProbs, dc->rank0TokOut,
                          dc->temperature, dc->topP, dc->topK, 0};
                static_assert(sizeof(SparseSampleCtrlPacket) == 40, "SparseSampleCtrlPacket size mismatch");
                graph->draftSampleCtrlUpload.Upload(graph->draftSampleCtrl, &ctrlPkt, sizeof(ctrlPkt));
            } else {
                struct SparseSampleCtrlPacket4 {
                    int32_t *rank0SparseIds;
                    float *rank0SparseProbs;
                    int32_t *rank0TokOut;
                    float temperature[8];
                    float topP[8];
                    int32_t topK[8];
                    int32_t batchSize;
                    int32_t _pad;
                } ctrlPkt{
                    dc->rank0SparseIds, dc->rank0SparseProbs, dc->rank0TokOut,
                    {dc->temperatures[0], dc->temperatures[1], dc->temperatures[2], dc->temperatures[3],
                     dc->temperatures[4], dc->temperatures[5], dc->temperatures[6], dc->temperatures[7]},
                    {dc->topPs[0], dc->topPs[1], dc->topPs[2], dc->topPs[3],
                     dc->topPs[4], dc->topPs[5], dc->topPs[6], dc->topPs[7]},
                    {dc->topKs[0], dc->topKs[1], dc->topKs[2], dc->topKs[3],
                     dc->topKs[4], dc->topKs[5], dc->topKs[6], dc->topKs[7]},
                    batchB, 0
                };
                static_assert(sizeof(SparseSampleCtrlPacket4) == 128, "SparseSampleCtrlPacket4 size mismatch");
                graph->draftSampleCtrlUpload.Upload(graph->draftSampleCtrl, &ctrlPkt, sizeof(ctrlPkt));
            }
        } else if (dc->sampled) {
            const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize, 4, threadTpRank);
            const int shardVocab = range.second - range.first;
            const int blocks = (shardVocab + 1023) / 1024;
            graph->draftSampleCtrlUpload.device = graph->device;
            AssertInFastLLM(
                FastllmCudaMtpReserveDraftCounter() &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSampleCtrl, INT32, {8}, graph->device) &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSamplePartial, INT32, {4}, graph->device) &&
                Qwen4PrepareDecodeGraphWorkspace(graph->draftSampleScratch, INT32, {blocks * 4}, graph->device),
                "Qwen4 TP4 sampled draft device-chain workspace alloc failed");
            struct SampleCtrlPacket {
                float *rank0SavedRow;
                float *rank0LseOut;
                int32_t *rank0TokOut;
                float temperature;
                int32_t _pad;
            } ctrlPkt{dc->rank0SavedRow, dc->rank0LseOut, dc->rank0TokOut, dc->temperature, 0};
            static_assert(sizeof(SampleCtrlPacket) == 32, "SampleCtrlPacket size mismatch");
            graph->draftSampleCtrlUpload.Upload(graph->draftSampleCtrl, &ctrlPkt, sizeof(ctrlPkt));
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
    if (!mtpDraftLmHeadReady && !mtpDraftLmHeadAttempted) PrepareMtpDraftLmHeadWeight();
    if (!cachedAllDraftHeadChecked) {
        cachedAllDraftHeadReady = ThreadTpAllTrue(mtpDraftLmHeadReady);
        cachedAllDraftHeadChecked = true;
    }
    const bool useDraftLmHead = cachedAllDraftHeadReady;
    HybridMoeDecodeGroup expertStep;
#ifdef USE_CUDA
    const bool isSp5Draft = threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5;
    const bool flatDraft = graph && threadTpRank >= 0 && executionMode == ExecutionMode::Gpu;
    if (graph && graph->CanReplay()) {
        if (!graph->residentExec) {
            expertStep.Begin(graph->device, draftMoePlan.weights->data(), draftMoePlan.weights->size(), num_experts_per_tok);
        }
        if (isSp5Draft) threadTpOwner->Barrier();
        AssertInFastLLM(graph->Replay(), "Qwen cross-request draft graph replay failed");
    } else
#endif
    {
#ifdef USE_CUDA
    if (graph) graph->Begin();
#endif
    auto prefixBody = [&] {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (useDc) {
        Embedding(graph->draftTokenIds, weight[languagePrefix + "embed_tokens.weight"], embeddings);
    }
#endif
    Data normalizedEmbeds, projectedEmbeds, normalizedHidden, projectedHidden;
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
    const std::string prefix = "mtp.layers.0.";
    Data attentionInput, attentionInjection;
    HyperRead(projectedHidden,prefix+"attn_hyper_connection.",attentionInput,&attentionInjection,nullptr,nullptr,nullptr,dataType);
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
        const int previous = mtp.key.dims.empty() ? 0 : mtp.key.dims[1];
        Data mask;
        if (!graph && sequence > 1 && !(executionMode == ExecutionMode::Hybrid &&
            part.dataDevice == CUDA && previous + sequence > indexerBudget))
            mask.CopyFrom(Qwen4BuildCausalMask(previous, sequence));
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
        if (graph && (sequence > 1 || !batchedQsa)) {
            const auto *validRows = (const int32_t*)graph->requests[i]->attention.decodeMeta.cudaData + 1;
            Data projectedView, injectionView;
            Qwen4BatchView(projectedView, projectedHidden, starts[i], sequence);
            Qwen4BatchView(injectionView, attentionInjection, starts[i], sequence);
            AssertInFastLLM(FastllmCudaQwen4LastValidRow(projectedView, validRows, projectedParts[i]) &&
                FastllmCudaQwen4LastValidRow(injectionView, validRows, injectionParts[i]) &&
                FastllmCudaQwen4LastValidRow(unprojected, validRows, attentionParts[i]),
                "Qwen batch draft last-row gather failed");
        } else if (graph) {
            Qwen4BatchView(projectedParts[i], projectedHidden, starts[i], 1);
            Qwen4BatchView(injectionParts[i], attentionInjection, starts[i], 1);
            Qwen4BatchView(attentionParts[i], unprojected, 0, 1);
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
    Data unprojected;
    if (requests.size() == 1) {
        projected.FakeFrom(projectedParts[0], 0); projected.Resize(projectedParts[0].dims);
        unprojected.FakeFrom(attentionParts[0], 0); unprojected.Resize(attentionParts[0].dims);
        injection.FakeFrom(injectionParts[0], 0); injection.Resize(injectionParts[0].dims);
    } else {
        Qwen4BatchPack(projectedPointers, projected);
        Qwen4BatchPack(attentionPointers, unprojected);
        Qwen4BatchPack(injectionPointers, injection);
    }
    Linear(unprojected, weight[prefix + "self_attn.o_proj.weight"], Data(), attention);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    const bool canDeferDraftAr = flatDraft && graph && threadTpRank >= 0 && threadTpOwner &&
        threadTpOwner->AttnWidth() == 4 && FastllmCudaGraphIsCapturingFast() &&
        requests.size() >= 1 && requests.size() <= 8 && !Qwen4TensorDumpDirectory();
    allowDeferPrefillAllReduce = canDeferDraftAr;
    deferredPrefillAllReduceData = nullptr;
    deferredPrefillAllReduceIsMoe = false;
#endif
    ThreadTpAllReduce(attention);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    allowDeferPrefillAllReduce = false;
#endif
    HyperRead(projected,prefix+"mlp_hyper_connection.",mlpInput,&mlpInjection,
        &attention,&injection,&afterAttention);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (deferredPrefillAllReduceData != nullptr) {
        Data *pendingAr = deferredPrefillAllReduceData;
        deferredPrefillAllReduceData = nullptr;
        ThreadTpAllReduce(*pendingAr);
    }
#endif
#ifdef USE_CUDA
    if (graph && !flatDraft) graph->Route(*this, draftMoePlan, graph->layers[block_cnt]);
#endif
    };
    auto tail = [&] {
#ifdef USE_CUDA
    if (graph && !flatDraft) graph->Join(graph->layers[block_cnt]);
#endif
    Data sampleHidden, halfHeadInput, headLogits;
    HyperRead(afterAttention,"mtp.hyper_connection_mixer.",sampleHidden,nullptr,
        &mlpOutput,&mlpInjection,&multiHidden);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (deferredPrefillAllReduceData != nullptr) {
        Data *pendingAr = deferredPrefillAllReduceData;
        deferredPrefillAllReduceData = nullptr;
        ThreadTpAllReduce(*pendingAr);
    }
    if (threadTpRank >= 0 && threadTpOwner && threadTpOwner->splitPlane5) {
        if (sampleHidden.dataType != FLOAT32) {
            ToDataType(sampleHidden, FLOAT32);
        }
        AssertInFastLLM(FastllmCudaCustomScatter4to1(
            sampleHidden.cudaData, nullptr, int(requests.size()), embed_dim,
            int(sampleHidden.dataType), threadTpOwner->devices[threadTpRank]),
            "Qwen4 SplitPlane5 MTP draft Scatter4to1 push failed.");
    }
#endif
    if (!useDraftLmHead && sampleHidden.dataType == FLOAT32 &&
        (weight["lm_head.weight"].dataType == FLOAT16 ||
         weight["lm_head.weight"].dataType == FP8_E4M3_BLOCK_128)) {
        Linear(sampleHidden, weight["lm_head.weight"], Data(), logits);
    } else {
        Data *headInput = &sampleHidden;
        if (useDraftLmHead && sampleHidden.dataType == FLOAT32) {
            ToDataType(sampleHidden, halfHeadInput, FLOAT16); headInput = &halfHeadInput;
        }
        Linear(*headInput, useDraftLmHead ? mtpDraftLmHeadWeight : weight["lm_head.weight"], Data(), headLogits);
        ToDataType(headLogits, logits, FLOAT32);
    }
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (useDc) {
        Data row;
        Qwen4BatchView(row, logits, 0, 1);
        const int vocabOffset = qwen4_tp::VocabRange(threadTpOwner->vocabSize, 4, threadTpRank).first;
        if (dc->sparseSampled) {
            const int batchB = static_cast<int>(requests.size());
            const int shardVocab = logits.dims.back();
            const size_t scratchBytes = FastllmCudaLogitsTopKWorkspaceBytes(batchB, shardVocab);
            const float *logitsBase = static_cast<const float *>(logits.cudaData);
            FastllmCudaTopKRow rowDescs[8];
            for (int bi = 0; bi < batchB; ++bi) {
                rowDescs[bi] = {logitsBase + size_t(bi) * shardVocab, 1.0f};
            }
            AssertInFastLLM(
                FastllmCudaLogitsTopK(
                    rowDescs, batchB, shardVocab,
                    static_cast<FastllmCudaTopKCandidate *>(graph->draftSamplePartial.cudaData),
                    graph->draftSampleScratch.cudaData, scratchBytes) &&
                FastllmCudaCustomPushTop64SampleMerge4(
                    graph->draftSamplePartial.cudaData,
                    vocabOffset,
                    graph->draftSampleCtrl.cudaData,
                    graph->draftOutId.cudaData,
                    graph->draftOutFloat.cudaData,
                    graph->device,
                    batchB),
                "Qwen4 TP4 sparse sampled draft device-chain merge failed");
        } else if (dc->sampled) {
            const int shardVocab = row.dims.back();
            AssertInFastLLM(
                FastllmCudaMtpSampleDraftShard(
                    static_cast<const float *>(row.cudaData),
                    graph->draftSampleCtrl.cudaData,
                    graph->draftSampleScratch.cudaData,
                    graph->draftSamplePartial.cudaData,
                    shardVocab, vocabOffset) &&
                FastllmCudaCustomPushSampleMerge4(
                    graph->draftSamplePartial.cudaData,
                    graph->draftSampleCtrl.cudaData,
                    graph->draftOutId.cudaData,
                    graph->draftOutFloat.cudaData,
                    graph->device),
                "Qwen4 TP4 sampled draft device-chain merge failed");
        } else if (requests.size() > 1) {
            const int shardVocab = logits.dims.back();
            AssertInFastLLM(FastllmCudaCustomPushFastTop1Verify4(
                static_cast<const float *>(logits.cudaData), shardVocab, vocabOffset, int(requests.size()),
                graph->draftSampleScratch.cudaData, graph->draftOutId.cudaData,
                graph->device, graph->draftOutFloat.cudaData),
                "Qwen4 TP4 multi-request draft device-chain PushFastTop1 failed");
        } else {
            TopK(row, graph->samplingTopK, 1);
            AssertInFastLLM(FastllmCudaCustomPushTop1Merge4(
                graph->samplingTopK.cudaData, vocabOffset, graph->draftOutId.cudaData,
                graph->draftOutFloat.cudaData, graph->device),
                "Qwen4 TP4 draft device-chain PushTop1Merge failed");
        }
    }
#endif
    };
#ifdef USE_CUDA
    if (flatDraft) {
        graph->Dense(0, [&] {
            prefixBody();
#if !defined(USE_ROCM)
            const bool canDeferDraftMoeAr = threadTpRank >= 0 && threadTpOwner &&
                threadTpOwner->AttnWidth() == 4 && FastllmCudaGraphIsCapturingFast() &&
                requests.size() >= 1 && requests.size() <= 8 && !Qwen4TensorDumpDirectory();
            allowDeferPrefillAllReduce = canDeferDraftMoeAr;
            deferredPrefillAllReduceData = nullptr;
            deferredPrefillAllReduceIsMoe = false;
#endif
            RunMoE(draftMoePlan, mlpInput, mlpOutput, true, nullptr, nullptr, {},
                &requests.front()->state->batchState->experts[block_cnt]);
#if !defined(USE_ROCM)
            allowDeferPrefillAllReduce = false;
#endif
            tail();
        }, isSp5Draft);
        graph->Seal("draft", rows, /*resident=*/true);
    } else
#endif
    {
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
#ifdef USE_CUDA
    if (graph) { graph->Dense(2, tail, isSp5Draft); graph->Seal("draft", rows); } else {
        if (isSp5Draft) threadTpOwner->Barrier();
        tail();
    }
#else
    tail();
#endif
    }
    }
#ifdef USE_CUDA
    if (graph) FinishBatchGraph(*graph, {}, requests);
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (useDc) {
        AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
            dc->outTokenIdDest, graph->draftOutId.cudaData, requests.size() * sizeof(int32_t)),
            "Qwen4 TP4 draft device-chain token store failed");
        dc->outHiddenPtr = &graph->finalHidden;
        dc->outTokenFloatPtr = &graph->draftOutFloat;
        dc->succeeded = true;
        return std::vector<int>(requests.size(), -1);
    }
#endif
    nextHidden.resize(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        Split(multiHidden, 1, i, i + 1, nextHidden[i]);
    }
    probabilities.assign(requests.size(), 1);
#ifdef USE_CUDA
    if (threadTpOwner && requests.size() > 1 &&
        std::all_of(requests.begin(), requests.end(), [](const auto *r) {
            return r->state->mtpState->sampleProposal;
        })) {
        std::vector<MtpRuntimeState*> states;
        states.reserve(requests.size());
        for (auto *request : requests) states.push_back(request->state->mtpState.get());
        return SampleThreadTpMtpBatch(states, logits, peaks);
    }
#endif
    std::vector<int> result(requests.size(), -1);
    const bool tpShardedVocab = threadTpOwner != nullptr && threadTpOwner->vocabSize > 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &mtp = *requests[i]->state->mtpState;
        Data row;
        Qwen4BatchView(row, logits, i, 1);
#ifdef USE_CUDA
        if (mtp.sampleProposal) {
            if (tpShardedVocab) {
                result[i] = SampleMtpDraftLogits(mtp, row, false, mtp.proposalCount);
            } else {
                SampleMtpDraftLogits(mtp, row, true, mtp.proposalCount,
                    nextEmbeddingIds ? nextEmbeddingIds + i : nullptr, peaks ? peaks + i : nullptr);
            }
            continue;
        }
#endif
        Data top;
        TopK(row, top, 1); top.ToDevice(CPU);
        auto *values = reinterpret_cast<float*>(top.cpuData);
        if (tpShardedVocab) {
            auto &tp = *threadTpOwner;
            const auto range = qwen4_tp::VocabRange(tp.vocabSize, tp.devices.size(), threadTpRank);
            auto &local = tp.topCandidates[threadTpRank];
            local.resize(1);
            local[0] = {int(values[0] + 1e-3f) + range.first, values[1]};
            if (mtp.proposalMinProbability > 0.f) {
                tp.topProbabilities[threadTpRank] = {values[1], Qwen4TopProbability(row, values[1])};
            }
            tp.Barrier();
            auto best = tp.topCandidates.front()[0];
            for (size_t r = 1; r < tp.topCandidates.size(); ++r) {
                const auto &cand = tp.topCandidates[r][0];
                if (qwen4_tp::Top1Before(cand.first, cand.second, best.first, best.second)) best = cand;
            }
            result[i] = best.first;
            if (mtp.proposalMinProbability > 0.f) {
                probabilities[i] = qwen4_tp::MergeTopProbability(tp.topProbabilities);
            }
            tp.Barrier();
        } else {
            result[i] = int(values[0] + 1e-3f);
            if (mtp.proposalMinProbability > 0.f) probabilities[i] = Qwen4TopProbability(row, values[1]);
        }
    }
#ifdef USE_CUDA
    // Queue sampling for the whole batch before any host readback.
    if (!tpShardedVocab && !nextEmbeddingIds) {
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

void Qwen4ExpModel::GenerateMtpProposalBatch(const std::vector<BatchedRequest*> &requests) {
    const int count = Qwen4MtpDraftsPerStep();
    const float minP = DraftMinProbability();
    std::vector<BatchedRequest*> active = requests;
    std::vector<Data*> hidden;
    std::map<BatchedRequest*, RequestRuntimeCheckpoint> checkpoints;
    std::map<BatchedRequest*, std::pair<int, int>> lengths;
    for (auto *r : active) {
        auto &mtp = *r->state->mtpState;
        mtp.proposals.clear(); mtp.proposalCount = 0;
        mtp.sparseProposal = false;
        mtp.sampleProposal = !r->config->IsSimpleGreedy();
        mtp.proposalMinProbability = minP;
        mtp.proposalTemperature = r->config->temperature;
        hidden.push_back(&r->hidden);
    }
    if (active.empty() || count <= 0) return;
#if defined(USE_CUDA) && !defined(USE_ROCM)
    static const bool enableMtpDeviceChain = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MTP_DEVICE_CHAIN");
        return !(e && e[0] == '0');
    }();
    bool useDeviceChain = false;
    static const bool enableSampledDeviceChain = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MTP_SAMPLED_DEVICE_CHAIN");
        return !(e && e[0] == '0');
    }();
    static const bool enableSparseSampled = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MTP_SPARSE_SAMPLED");
        return !(e && e[0] == '0');
    }();
    static const bool enableMultiDeviceChain = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_MTP_MULTI_DEVICE_CHAIN");
        return !(e && e[0] == '0');
    }();
    auto isSparseSampleEligible = [&](const BatchedRequest *r) -> bool {
        const auto &rmtp = *r->state->mtpState;
        const auto &rcfg = *r->config;
        return rmtp.sampleProposal && enableSampledDeviceChain && enableSparseSampled &&
            std::isfinite(rmtp.proposalTemperature) && rmtp.proposalTemperature > 0.0f &&
            rcfg.top_k > 0 && rcfg.top_k <= FastllmCudaLogitsTopKCapacity &&
            !rcfg.output_logits && std::fabs(rcfg.repeat_penalty - 1.0f) <= 1e-6f &&
            !rcfg.tool_call_token_mask && rcfg.tool_call_allowed_token_ids.empty() &&
            std::isfinite(rcfg.top_p) && rcfg.top_p > 0.0f;
    };
    const bool allGreedyChain = !active.empty() && std::all_of(active.begin(), active.end(),
        [](const BatchedRequest *r) { return !r->state->mtpState->sampleProposal; });
    const bool allSparseSampledChain = !active.empty() && std::all_of(active.begin(), active.end(), isSparseSampleEligible);
    const bool batchOkChain = (active.size() == 1) ||
        (enableMultiDeviceChain && active.size() >= 2 && active.size() <= 8 &&
         (allGreedyChain || allSparseSampledChain));
    if (enableMtpDeviceChain && count > 1 && batchOkChain &&
        threadTpRank >= 0 && threadTpOwner != nullptr &&
        threadTpOwner->devices.size() == 4 && threadTpOwner->vocabSize > 0 &&
        executionMode == ExecutionMode::Gpu && GetFastllmEnv().cudaGraph &&
        std::all_of(active.begin(), active.end(), [](const BatchedRequest *r) { return r->state->mtpState->proposalMinProbability <= 0.f; }) &&
        (active.size() > 1 || !active[0]->state->mtpState->sampleProposal ||
         (enableSampledDeviceChain &&
          std::isfinite(active[0]->state->mtpState->proposalTemperature) &&
          active[0]->state->mtpState->proposalTemperature > 0.0f)) &&
        UsesNativeMtpServingGraphs() &&
        std::all_of(hidden.begin(), hidden.end(), [&](const Data *h) {
            return qwen4::CanBatchQsa(*h, dataType, indexerKvHeads, head_dim);
        }) &&
        FastllmCudaCustomPushTop1Merge4Ready(threadTpOwner->devices[threadTpRank])) {
        const Data &embW = weight[languagePrefix + "embed_tokens.weight"];
        if (embW.dataDevice == DataDevice::CUDA && embW.cudaData && !embW.multiDeviceData) {
            useDeviceChain = true;
        }
    }
    if (threadTpRank >= 0) {
        useDeviceChain = ThreadTpAllTrue(useDeviceChain);
    }
    if (useDeviceChain) {
        const int batchB = static_cast<int>(active.size());
        auto *r0 = active[0];
        auto &mtp = *r0->state->mtpState;
        const int device = threadTpOwner->devices[threadTpRank];
        const int fullVocab = threadTpOwner->vocabSize;
        FastllmCudaSetDevice(device);
        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(mtp.sampledTokenIds, INT32, {count * batchB}, device),
            "Qwen4 TP4 draft device-chain sampledTokenIds alloc failed");
        const auto &cfg = *r0->config;
        const bool useSparseSampled = allSparseSampledChain;
        if (useSparseSampled) {
            if (threadTpRank == 0) {
                AssertInFastLLM(
                    Qwen4PrepareDecodeGraphWorkspace(mtp.proposalSparseIds, INT32, {count * batchB, FastllmCudaLogitsTopKCapacity}, device) &&
                    Qwen4PrepareDecodeGraphWorkspace(mtp.proposalSparseProbs, FLOAT32, {count * batchB, FastllmCudaLogitsTopKCapacity}, device),
                    "Qwen4 TP4 sparse sampled draft device-chain proposal alloc failed");
                threadTpOwner->sharedSparseIdsPtr = static_cast<int32_t *>(mtp.proposalSparseIds.cudaData);
                threadTpOwner->sharedSparseProbsPtr = static_cast<float *>(mtp.proposalSparseProbs.cudaData);
                threadTpOwner->sharedSampledTokPtr = static_cast<int32_t *>(mtp.sampledTokenIds.cudaData);
            }
            threadTpOwner->Barrier();
        } else if (batchB == 1 && mtp.sampleProposal) {
            if (threadTpRank == 0) {
                AssertInFastLLM(
                    Qwen4PrepareDecodeGraphWorkspace(mtp.proposalLogits, FLOAT32, {count, fullVocab}, device) &&
                    Qwen4PrepareDecodeGraphWorkspace(mtp.proposalLogsumexp, FLOAT32, {count}, device),
                    "Qwen4 TP4 sampled draft device-chain proposal alloc failed");
                threadTpOwner->sharedProposalLogitsPtr = static_cast<float *>(mtp.proposalLogits.cudaData);
                threadTpOwner->sharedProposalLsePtr = static_cast<float *>(mtp.proposalLogsumexp.cudaData);
                threadTpOwner->sharedSampledTokPtr = static_cast<int32_t *>(mtp.sampledTokenIds.cudaData);
            }
            threadTpOwner->Barrier();
        }
        const Data *prevTokFloat = nullptr;
        bool chainOk = true;
        int completedSteps = 0;
        std::vector<Data> chainHiddenViews(batchB);
        for (int step = 0; step < count; ++step) {
            MtpDraftDeviceChainState dc;
            dc.step = step;
            dc.sampled = useSparseSampled || ((batchB == 1) && mtp.sampleProposal);
            dc.sparseSampled = useSparseSampled;
            dc.batchSize = batchB;
            dc.prevTokenFloat = prevTokFloat;
            dc.outTokenIdDest = static_cast<int32_t*>(mtp.sampledTokenIds.cudaData) + step * batchB;
            if (useSparseSampled) {
                dc.rank0SparseIds = threadTpOwner->sharedSparseIdsPtr + size_t(step) * batchB * FastllmCudaLogitsTopKCapacity;
                dc.rank0SparseProbs = threadTpOwner->sharedSparseProbsPtr + size_t(step) * batchB * FastllmCudaLogitsTopKCapacity;
                dc.rank0TokOut = threadTpOwner->sharedSampledTokPtr + step * batchB;
                dc.temperature = mtp.proposalTemperature;
                dc.topP = cfg.top_p;
                dc.topK = cfg.top_k;
                for (int bi = 0; bi < batchB; ++bi) {
                    dc.temperatures[bi] = active[bi]->state->mtpState->proposalTemperature;
                    dc.topPs[bi] = active[bi]->config->top_p;
                    dc.topKs[bi] = active[bi]->config->top_k;
                }
            } else if (batchB == 1 && mtp.sampleProposal) {
                dc.rank0SavedRow = threadTpOwner->sharedProposalLogitsPtr + size_t(step) * fullVocab;
                dc.rank0LseOut = threadTpOwner->sharedProposalLsePtr + step;
                dc.rank0TokOut = threadTpOwner->sharedSampledTokPtr + step;
                dc.temperature = mtp.proposalTemperature;
            }
            g_mtpDraftDeviceChain = &dc;
            std::vector<Data> next;
            std::vector<float> probabilities;
            auto tokens = RunMtpDraftBatch(active, hidden, next, probabilities, nullptr, nullptr, nullptr);
            g_mtpDraftDeviceChain = nullptr;
            if (step == 0 && count > 1) {
                Qwen4RuntimeTensorCopies step0Copies;
                for (auto *ar : active) {
                    auto &amtp = *ar->state->mtpState;
                    lengths[ar] = {amtp.key.dims[1], amtp.value.dims[1]};
                    CaptureRequestRuntimeCheckpoint(amtp.attentionState,
                        {{block_cnt, amtp.key.dims[1]}}, checkpoints[ar], &step0Copies);
                }
                step0Copies.Copy(/*synchronize=*/false);
            }
            if (!dc.succeeded) {
                chainOk = false;
                const bool sampledMode = useSparseSampled || (batchB == 1 && mtp.sampleProposal);
                if (step == 0 && !sampledMode) {
                    for (int bi = 0; bi < batchB; ++bi) {
                        if (bi < (int)tokens.size() && tokens[bi] >= 0) {
                            active[bi]->state->mtpState->proposals.push_back(tokens[bi]);
                        }
                    }
                }
                break;
            }
            completedSteps = step + 1;
            for (auto *ar : active) {
                ar->state->mtpState->proposals.push_back(0);
                ar->tokens = {0};
                ar->positions = {ar->positions.back() + 1};
            }
            prevTokFloat = dc.outTokenFloatPtr;
            if (batchB == 1) {
                hidden = {dc.outHiddenPtr};
            } else {
                hidden.resize(batchB);
                for (int bi = 0; bi < batchB; ++bi) {
                    Qwen4BatchView(chainHiddenViews[bi], *dc.outHiddenPtr, bi, 1);
                    hidden[bi] = &chainHiddenViews[bi];
                }
            }
        }
        const bool sampledMode = useSparseSampled || (batchB == 1 && mtp.sampleProposal);
        if (!chainOk && sampledMode) {
            // Discard partial sampled device-chain proposals so the dense verifier
            // never sees proposals without matching proposalCount/sparseProposal distributions.
            for (auto *ar : active) {
                ar->state->mtpState->proposals.clear();
                ar->state->mtpState->proposalCount = 0;
                ar->state->mtpState->sparseProposal = false;
            }
        }
        const int copySteps = chainOk ? count : (sampledMode ? 0 : completedSteps);
        if (copySteps > 0) {
            const int totalToks = copySteps * batchB;
            for (auto *ar : active) {
                ar->state->mtpState->proposals.resize(copySteps);
            }
            if (chainOk && useSparseSampled) {
                for (auto *ar : active) {
                    ar->state->mtpState->sparseProposal = true;
                    ar->state->mtpState->proposalCount = count;
                }
            } else if (batchB == 1 && chainOk && mtp.sampleProposal) {
                mtp.proposalCount = count;
            }
            static const bool useFastDraftChain = []() {
                const char *e = std::getenv("FASTLLM_SM75_DRAFT_FAST_CHAIN");
                return !(e && e[0] == '0');
            }();
            std::vector<int32_t> tmpHost(totalToks);
            const size_t sparseTotal = size_t(count) * batchB * FastllmCudaLogitsTopKCapacity;
            const bool copySparseRank0 = (useSparseSampled && chainOk && threadTpRank == 0);
            struct PinnedDraftReadbackHost {
                int32_t *tokPtr = nullptr;
                int32_t *sparseIdPtr = nullptr;
                float *sparseProbPtr = nullptr;
                size_t sparseCap = 0;
                ~PinnedDraftReadbackHost() {
                    if (tokPtr) FastllmCudaHostFree(tokPtr);
                    if (sparseIdPtr) FastllmCudaHostFree(sparseIdPtr);
                    if (sparseProbPtr) FastllmCudaHostFree(sparseProbPtr);
                }
                int32_t *GetTok() {
                    if (!tokPtr) tokPtr = static_cast<int32_t *>(FastllmCudaTryHostMalloc(64 * sizeof(int32_t)));
                    return tokPtr;
                }
                bool EnsureSparse(size_t elems) {
                    if (sparseCap >= elems && sparseIdPtr && sparseProbPtr) return true;
                    if (sparseIdPtr) { FastllmCudaHostFree(sparseIdPtr); sparseIdPtr = nullptr; }
                    if (sparseProbPtr) { FastllmCudaHostFree(sparseProbPtr); sparseProbPtr = nullptr; }
                    sparseCap = 0;
                    const size_t cap = std::max<size_t>(elems, size_t(4) * 8 * FastllmCudaLogitsTopKCapacity);
                    sparseIdPtr = static_cast<int32_t *>(FastllmCudaTryHostMalloc(cap * sizeof(int32_t)));
                    sparseProbPtr = static_cast<float *>(FastllmCudaTryHostMalloc(cap * sizeof(float)));
                    if (!sparseIdPtr || !sparseProbPtr) return false;
                    sparseCap = cap;
                    return true;
                }
            };
            static thread_local PinnedDraftReadbackHost pinnedDraftHost;
            std::vector<int32_t> tmpSparseIds;
            std::vector<float> tmpSparseProbs;
            bool pinnedAsyncOk = false;
            if (useFastDraftChain && totalToks <= 64) {
                int32_t *hostPtr = pinnedDraftHost.GetTok();
                const size_t copyBytes = size_t(totalToks) * sizeof(int32_t);
                if (hostPtr && FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                        hostPtr, mtp.sampledTokenIds.cudaData, copyBytes)) {
                    if (copySparseRank0) {
                        if (pinnedDraftHost.EnsureSparse(sparseTotal) &&
                            FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                                pinnedDraftHost.sparseIdPtr, mtp.proposalSparseIds.cudaData, sparseTotal * sizeof(int32_t)) &&
                            FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                                pinnedDraftHost.sparseProbPtr, mtp.proposalSparseProbs.cudaData, sparseTotal * sizeof(float))) {
                            FastllmCudaSyncCurrentThreadStream();
                            tmpSparseIds.assign(pinnedDraftHost.sparseIdPtr, pinnedDraftHost.sparseIdPtr + sparseTotal);
                            tmpSparseProbs.assign(pinnedDraftHost.sparseProbPtr, pinnedDraftHost.sparseProbPtr + sparseTotal);
                        } else {
                            tmpSparseIds.resize(sparseTotal);
                            tmpSparseProbs.resize(sparseTotal);
                            FastllmCudaCopyFromDeviceToHost(
                                tmpSparseIds.data(), mtp.proposalSparseIds.cudaData, sparseTotal * sizeof(int32_t));
                            FastllmCudaCopyFromDeviceToHost(
                                tmpSparseProbs.data(), mtp.proposalSparseProbs.cudaData, sparseTotal * sizeof(float));
                        }
                    } else {
                        FastllmCudaSyncCurrentThreadStream();
                    }
                    std::memcpy(tmpHost.data(), hostPtr, copyBytes);
                    pinnedAsyncOk = true;
                }
            }
            if (!pinnedAsyncOk) {
                FastllmCudaCopyFromDeviceToHost(
                    tmpHost.data(), mtp.sampledTokenIds.cudaData, size_t(totalToks) * sizeof(int32_t));
                if (copySparseRank0) {
                    tmpSparseIds.resize(sparseTotal);
                    tmpSparseProbs.resize(sparseTotal);
                    FastllmCudaCopyFromDeviceToHost(
                        tmpSparseIds.data(), mtp.proposalSparseIds.cudaData, sparseTotal * sizeof(int32_t));
                    FastllmCudaCopyFromDeviceToHost(
                        tmpSparseProbs.data(), mtp.proposalSparseProbs.cudaData, sparseTotal * sizeof(float));
                }
            }
            for (int s = 0; s < copySteps; ++s) {
                for (int bi = 0; bi < batchB; ++bi) {
                    active[bi]->state->mtpState->proposals[s] = tmpHost[s * batchB + bi];
                }
            }
            if (copySparseRank0) {
                const size_t perReqElems = size_t(count) * FastllmCudaLogitsTopKCapacity;
                for (int bi = 0; bi < batchB; ++bi) {
                    auto &amtp = *active[bi]->state->mtpState;
                    amtp.sparseProposalIds.resize(perReqElems);
                    amtp.sparseProposalProbs.resize(perReqElems);
                    for (int s = 0; s < count; ++s) {
                        const size_t srcOff = (size_t(s) * batchB + bi) * FastllmCudaLogitsTopKCapacity;
                        const size_t dstOff = size_t(s) * FastllmCudaLogitsTopKCapacity;
                        std::memcpy(amtp.sparseProposalIds.data() + dstOff,
                                    tmpSparseIds.data() + srcOff,
                                    FastllmCudaLogitsTopKCapacity * sizeof(int32_t));
                        std::memcpy(amtp.sparseProposalProbs.data() + dstOff,
                                    tmpSparseProbs.data() + srcOff,
                                    FastllmCudaLogitsTopKCapacity * sizeof(float));
                    }
                }
            }
        }
        for (auto &entry : checkpoints) {
            auto &cmtp = *entry.first->state->mtpState;
            Qwen4ResizeKVCache(cmtp.key, lengths[entry.first].first);
            Qwen4ResizeKVCache(cmtp.value, lengths[entry.first].second);
            RestoreRequestRuntimeCheckpoint(cmtp.attentionState, entry.second, /*restoreQsa=*/true, /*synchronize=*/false);
        }
        return;
    }
#endif
    Data *deviceTokens = nullptr;
#ifdef USE_CUDA
    const Data &embedding = weight[languagePrefix + "embed_tokens.weight"];
    const int device = FastllmCudaGetDevice();
    const auto draftDevice = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
    if (!threadTpOwner && !threadTpState && threadTpRank < 0 &&
        (draftDevice == "cuda:" + std::to_string(device) || (draftDevice == "cuda" && device == 0)) &&
        GetCudaEmbedding() && !GetLowMemMode() &&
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
    if (minP > 0.f && threadTpRank <= 0 && std::all_of(active.begin(), active.end(),
            [](const auto *r) { return r->state->mtpState->sampleProposal; })) {
        auto &buf = active.front()->state->batchState->draftPeaks;
        AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(buf, FLOAT32, {int(active.size())}, device),
            "Qwen4 batched MTP confidence buffer allocation failed.");
        peaks = static_cast<float*>(buf.cudaData);
    }
#endif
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
            deviceTokens && step > 0 ? &inputIds : nullptr, nextIds, peaks);
        bool stop = false;
#ifdef USE_CUDA
        if (minP > 0.f) {
            bool confident = true;
            if (peaks) {
                // One compact read for the entire batch, after every lane's sampler.
                FastllmCudaCopyFromDeviceToHost(probabilities.data(), peaks, probabilities.size() * sizeof(float));
                confident = std::all_of(probabilities.begin(), probabilities.end(), [minP](float p) { return p >= minP; });
            } else if (threadTpRank <= 0) {
                confident = std::all_of(active.begin(), active.end(), [&](const auto *r) {
                    const auto &mtp = *r->state->mtpState;
                    return !mtp.sampleProposal || mtp.LastProposalMeetsThreshold(minP);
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
            if (step == 0 && count > 1 && !stop && !IsSplitPlane5Rank4()) {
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
    if (!IsSplitPlane5Rank4()) {
        for (auto &entry : checkpoints) {
            auto &mtp = *entry.first->state->mtpState;
            Qwen4ResizeKVCache(mtp.key, lengths[entry.first].first);
            Qwen4ResizeKVCache(mtp.value, lengths[entry.first].second);
            RestoreRequestRuntimeCheckpoint(mtp.attentionState, entry.second);
        }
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
