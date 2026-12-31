#ifdef USE_CUDA
// Graph storage belongs to persistent serving slots or caller-owned requests.
// The stage cache retains bounded shape/slot combinations across Forward calls.
// Slot release invalidates compositions before captured storage is destroyed.
struct Qwen4ExpModel::BatchGraph {
    // TP with a shared host table has a collective expert dispatcher, not
    // an independent native expert graph per rank. Keep that boundary eager.
    static bool HostTpVerify(const Qwen4ExpModel &m, int rows = 1) {
#if defined(USE_NUMAS) && !defined(USE_ROCM)
        const auto *tp = m.threadTpOwner ? m.threadTpOwner : m.threadTpState.get();
        return rows > 0 && rows <= FASTLLM_CUDA_MOE_FP8_EP_MAX_ROWS && tp && tp->hasDFlash &&
            tp->hybrid.expertParallel && !tp->hybrid.hybridEp &&
            !m.kvMemConfig.enabled && m.dataType == FLOAT16 && HybridGraphEnabled() &&
            int(m.weights.size()) >= m.block_cnt &&
            std::all_of(tp->hybrid.hostMoeLayers.begin(), tp->hybrid.hostMoeLayers.end(), [](bool v) { return v; }) &&
            std::all_of(m.weights.begin(), m.weights.begin() + m.block_cnt, FastllmCudaMoePackedFp8Candidate);
#else
        return false;
#endif
    }
    bool hostTpVerify = false;
    static bool HybridGraphEnabled() {
        const char *value = std::getenv("FASTLLM_QWEN38_HYBRID_GRAPH");
        return !value || std::strcmp(value, "1") == 0;
    }
    static bool LocalHybridGraphEnabled(const Qwen4ExpModel &m) {
        return m.executionMode == ExecutionMode::Hybrid && !m.threadTpState && m.threadTpRank < 0 &&
            !m.hybridOwnedPp && m.dataType == FLOAT16 && !m.kvMemConfig.enabled &&
            GetFastllmEnv().cudaGraph && !GetKVCacheInCPU() && m.deviceMap.size() == 1 &&
            Qwen4CudaOnlyDeviceMap(m.deviceMap) && HybridGraphEnabled();
    }
    // Single-row Exchange keeps its adaptive CPU/GPU split. Only the dense
    // graph and request descriptors are shared with device-only decoding.
    static bool StagedDecode(const Qwen4ExpModel &m) {
#ifndef USE_ROCM
        return LocalHybridGraphEnabled(m) && !m.dflash && m.attentionDpRank < 0 &&
            m.linearConvKernel == 4 && m.head_k_dim == 128 && m.head_v_dim == 128 &&
            m.HasDeviceEmbedding() &&
            m.stagedNVFP4Layers.size() == size_t(m.block_cnt) && Qwen4HasExchangeExperts(m.weights) &&
            std::all_of(m.stagedNVFP4Layers.begin(), m.stagedNVFP4Layers.end(), [](bool v) { return v; });
#else
        return false;
#endif
    }
    // Only the dense backbone is resident. Keep the native expert graphs
    // between dense segments so the host dispatcher still owns each route.
    static bool LocalHybridTarget(const Qwen4ExpModel &m) {
#if defined(USE_NUMAS) && !defined(USE_ROCM)
        if (!LocalHybridGraphEnabled(m) || m.autoWarmupRunning.load() || !m.dflash ||
            !m.MoeCudaCacheRequested() || m.targetMoePlans.size() != size_t(m.block_cnt))
            return false;
        return std::all_of(m.targetMoePlans.begin(), m.targetMoePlans.end(), [](const auto &p) {
            return p.backend == ExecutionMode::Hybrid && p.weights && Qwen4HasNvfp4Experts(*p.weights);
        });
#else
        return false;
#endif
    }
    // Per-rank target batches execute serially. Verification records have
    // additional asynchronous readers; DFlash features remain graph-owned.
    struct Records { Data conv, alpha, beta, rawKeys, updates; };
    struct PinnedBuffer {
        void *pinnedHost = nullptr;
        size_t pinnedBytes = 0;
        PinnedBuffer() = default;
        PinnedBuffer(const PinnedBuffer &) = delete;
        PinnedBuffer &operator=(const PinnedBuffer &) = delete;
        ~PinnedBuffer() { if (pinnedHost) FastllmCudaHostFree(pinnedHost); }
        void *EnsurePinnedHost(size_t bytes) {
            if (bytes > pinnedBytes) {
                if (FastllmCudaGraphIsCapturingFast()) return nullptr;
                if (pinnedHost) FastllmCudaHostFree(pinnedHost);
                pinnedHost = FastllmCudaTryHostMalloc(bytes);
                pinnedBytes = pinnedHost ? bytes : 0;
            }
            return pinnedHost;
        }
    };
    struct SamplerWorkspace : PinnedBuffer {
        Data scratch, candidates;
        int reservedRows = 0;
    };
    struct TargetWorkspace {
        Data logits, hidden, afterAttention, residual, input, injection, readInjection;
        Data readInput, finalRead;
        // Paged indices use a common slab (null owner). Direct KVMem
        // indices can have a different capacity for every active request.
        std::map<const RequestState *, std::map<int, Data>> scores;
        Data selected, pleHistoryIn, pleHistoryOut, pleEmbeddings;
        SamplerWorkspace sampler;
        const BatchGraph *pleHistoryOwner = nullptr;
        std::map<int, Records> records;
        std::vector<std::weak_ptr<Qwen4RuntimeTensorTransfer>> readers;
        void WaitForRecords(int device) {
            for (auto &reader : readers) {
                if (auto transfer = reader.lock()) {
                    const auto it = transfer->devices.find(device);
                    if (it != transfer->devices.end()) {
                        it->second->RecordLaunchedUpdates();
                        FastllmCudaCurrentThreadStreamWaitEvent(it->second->done);
                    }
                }
            }
            readers.clear();
        }

        static bool Bind(Data &view, Data &owner, DataType dtype, int device,
                         int maxRows, int start, const std::vector<int> &dims) {
            // [rows, width], [1, rows, width] or [1, rows, heads, width] for GDN.
            if (dims.size() < 2 || dims.size() > 4 || (dims.size() > 2 && dims.front() != 1)) return false;
            const int rows = dims[dims.size() == 2 ? 0 : 1];
            const int64_t elements = int64_t(dims.back()) * (dims.size() == 4 ? dims[2] : 1);
            if (elements <= 0 || elements > INT_MAX) return false;
            const int width = int(elements);
            if (rows <= 0 || start < 0 || rows > maxRows - start) return false;
            if (!owner.cudaData && !qwen4::PrepareOutput(owner, dtype, {maxRows, width}, device)) return false;
            // Never grow or move storage referenced by an existing graph.
            if (owner.dims[0] != maxRows || owner.dims[1] != width || owner.dataType != dtype) return false;
            auto *ptr = static_cast<uint8_t *>(owner.cudaData) + size_t(start) * width * owner.unitSize;
            if (view.cudaDataBorrowed && view.cudaData == ptr && view.dims == dims) return true;
            view.FreeSpace();
            Qwen4BorrowCudaStorage(view, owner);
            view.cudaData = ptr;
            view.Resize(dims);
            view.expansionSize = view.Count(0);
            view.expansionBytes = view.GetBytes();
            return true;
        }
    };
    std::shared_ptr<TargetWorkspace> targetWorkspace;
    struct Request {
        DecodeCudaGraphState attention;
        Data ple;
        Data pleConvHistoryIn, pleConvHistoryOut;
        PinnedInputStaging posUpload;
        int previous = 0, rows = 0, validRows = 0, width = 0;
        const RequestState *pleSyncedState = nullptr;
        const void *pleSyncedTensor = nullptr;
        size_t pleSyncedTokenCount = 0;
        int pleSyncedPrev1 = -2, pleSyncedPrev2 = -2;
    };
    struct Layer {
        Data input, injection, output, afterAttention, residual, readInput, readInjection, pagedQsaMeta;
        Data dflashBoundaryInput;
        // Verification records survive target execution. One slab per output and
        // layer keeps lane addresses stable without separate allocations per lane.
        Records records;
        MoEPrepared moe;
        bool stagingUnavailable = false;
    };
    int device = -1, firstLayer = 0, endLayer = 0;
    std::vector<uint64_t> signature;
    std::vector<std::unique_ptr<Request>> requests;
    std::map<int, Layer> layers;
    // A whole indirect target graph consumes these before the following
    // layer. Keep readInput (DFlash features) and recurrent state per layer.
    Layer serialLayer;
    Layer &LayerScratch(int layer) { return reuseLayerScratch ? serialLayer : layers[layer]; }
    Data hidden, logits, finalHidden, embeddings, pleEmbeddings;
    SamplerWorkspace sampler;
    // TP top-k is submitted after graph execution. Candidate readback finishes
    // before the next batch, so its scratch and output may span all shapes.
    SamplerWorkspace &Sampling() { return targetWorkspace ? targetWorkspace->sampler : sampler; }
    PinnedInputStaging pleUpload, decodeUpload, tokenUpload, pleHistoryUpload;
    bool usePinnedPle = false;
    bool capturedPinnedPle = false;
    bool usePackedDiskPle = false;
    bool capturedPackedDiskPle = false;
    bool indirectVerify = false;
    Data fusedPleInput, fusedPleNorm;
    bool pleHistoryInPlace = false;
    bool indirectSpecIsDecode = false;
    size_t indirectSpecCount = 0;
    PinnedInputStaging indirectSpecUpload;
    std::vector<size_t> convSpecOffsets, gdnSpecOffsets, qsaPackOffsets;
    std::vector<int> qsaMaxCaps;
    std::vector<int> cachedQsaCacheLayouts, cachedQsaMaxPageLens;
    std::vector<uint8_t> cachedQsaAllowTC;
    std::vector<uint64_t> indirectSpecFingerprint, indirectSpecScratchFp;
    size_t indirectSpecTotalBytes = 0;
    size_t gdnSpecBaseOffset = 0, gdnSpecTotalBytes = 0;
    std::vector<uint64_t> indirectSpecCacheKey, indirectSpecTmpKey, indirectSpecQsaSig;
    std::vector<uint64_t> indirectGdnCacheKey, indirectGdnTmpKey;
    std::vector<int> indirectSpecQsaCaps;
    bool indirectSpecValid = false;
    bool inGraphTopKValid = false;
    bool inGraphTopKBounded = false;
    int inGraphTopKCertK = 0;
    bool inGraphTopKEventValid = false;
    void *inGraphTopKReadyEvent = nullptr;
    float inGraphTopKInv = 0.0f;
    int inGraphTopKRows = 0;
    int inGraphTopKWidth = 0;
    const void *ConvSpecDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(convSpecOffsets.size()) ||
            convSpecOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + convSpecOffsets[layer];
    }
    const void *GdnSpecDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(gdnSpecOffsets.size()) ||
            gdnSpecOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + gdnSpecOffsets[layer];
    }
    const void *QsaPackDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(qsaPackOffsets.size()) ||
            qsaPackOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + qsaPackOffsets[layer];
    }
    int QsaMaxCap(int layer) const {
        return (indirectVerify && layer >= 0 && layer < int(qsaMaxCaps.size())) ? qsaMaxCaps[layer] : 0;
    }
    Data dflashPreComb, dflashPreProj, dflashPreProjBf16, dflashPreCtx, dflashPreHalf, dflashPreAllKvFp16, dflashPreAllKv;
    int dflashPreRows = 0;
    bool dflashPreValid = false;
    static constexpr int packetWords = 1 + FastllmQwen4PagedDecodeMeta::words;
    std::vector<int32_t> stagedNextInputs;

    static void FillDecodeMeta(int32_t *meta, bool paged, int previous, int rows, int budget, int ratio) {
        if (paged) {
            const auto params = FastllmQwen4PagedDecodeMeta::ForToken(previous, budget, ratio);
            std::memcpy(meta, &params, sizeof(params));
        } else {
            meta[0] = previous;
            meta[1] = rows;
        }
    }

    void StageNextInputs(const std::vector<ForwardState*> &frames, int budget, int ratio) {
        if (decodeUpload.device < 0) return;
        stagedNextInputs.assign(requests.size()*packetWords, 0);
        for (size_t i = 0; i < frames.size(); ++i) {
            const auto &position = frames[i]->work->positionIds;
            if (position.dataDevice != CPU || !position.cpuData || position.multiDeviceData) {
                stagedNextInputs.clear();
                return;
            }
            const auto &a = *requests[i];
            const float nextPosition = *reinterpret_cast<const float*>(position.cpuData) + 1.f;
            auto *packet = stagedNextInputs.data() + i*packetWords;
            std::memcpy(packet, &nextPosition, sizeof(nextPosition));
            FillDecodeMeta(packet+1, a.attention.decodeMeta.Count(0) == FastllmQwen4PagedDecodeMeta::words,
                           a.previous+1, 1, budget, ratio);
        }
        // Same stream as the graph and its host-mirror transfers. Only scratch
        // is updated: EOS, cancellation or another batch commits no extra KV.
        decodeUpload.Upload(decodeUpload.storage, stagedNextInputs.data(), stagedNextInputs.size()*sizeof(int32_t));
    }
    // The graph owns the preview, never the request. A later wave with
    // different tokens or a rolled-back history just fills pleEmbeddings anew.
    PinnedInputStaging rawPle;
    std::vector<std::array<int,3>> nextPleKeys;

    static std::array<int,3> PleKey(const RequestState &state, int token, int eos) {
        return {token, state.previousToken1 < 0 ? eos : state.previousToken1,
                       state.previousToken2 < 0 ? eos : state.previousToken2};
    }

    void StageSampledPLE(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        if (model.threadTpRank != 0 || !complete || !pleEmbeddings.cudaData ||
            frames.empty() || !frames.front()->work->batchSampledToken ||
            int64_t(model.ngramHeads)*model.ngramHeadDim != model.pleEmbedDim) return;
        std::vector<std::array<int,3>> keys;
        keys.reserve(frames.size());
        for (const auto *frame : frames) {
            const auto &f = *frame->work;
            if (!f.batchSampledToken || *f.batchSampledToken < 0) return;
            keys.push_back(PleKey(*f.requestState, *f.batchSampledToken, model.eosToken));
        }
        if (!model.StagePackedPLE(keys, rawPle, pleEmbeddings, pleEmbeddings.dims, device)) return;
        nextPleKeys.swap(keys);
    }

    bool ConsumeSampledPLE(const std::vector<ForwardState*> &frames, int eos) {
        std::vector<std::array<int,3>> keys;
        keys.swap(nextPleKeys);
        if (keys.size() != frames.size()) return false;
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto &f = *frames[i]->work;
            if (keys[i] != PleKey(*f.requestState, f.hostInputTokens->front(), eos)) return false;
        }
        CommitPleHistory(frames, keys, eos);
        return true;
    }

    bool PrepareCurrentPle(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        std::vector<std::array<int,3>> keys;
        for (const auto *frame : frames) {
            const auto &f = *frame->work;
            keys.push_back(PleKey(*f.requestState, f.hostInputTokens->front(), model.eosToken));
        }
        if (!model.StagePackedPLE(keys, rawPle, pleEmbeddings,
                {1, int(keys.size()), model.pleEmbedDim}, device)) return false;
        CommitPleHistory(frames, keys, model.eosToken);
        return true;
    }

    static void CommitPleHistory(const std::vector<ForwardState*> &frames,
            std::vector<std::array<int,3>> &keys, int eos) {
        for (size_t i = 0; i < keys.size(); ++i) {
            auto &s = *frames[i]->work->requestState;
            s.processedTokens.push_back(keys[i][0]);
            AdvancePLEHistory(keys[i][0], eos, keys[i][1], keys[i][2]);
            s.previousToken1 = keys[i][1];
            s.previousToken2 = keys[i][2];
        }
    }
    struct DecodeEmbedding;
    static bool CanUseCandidates(const ForwardWorkspace &f);
    void PrepareCandidates(const std::vector<ForwardState*> &frames, int vocab);
    void CollectCandidates();
    void SampleCandidates(const std::vector<ForwardState*> &frames);
    bool reuseLayerScratch = false;
    MtpDraftCudaGraphState recorder;
#ifndef USE_ROCM
    std::unique_ptr<HostNVFP4Graph> staged;
#endif
    HybridMoeGraph complete;
    void *residentExec = nullptr; // Borrowed from recorder until Reset().
    void *residentExecPart1 = nullptr; // Optional post-PLE segment for overlapped disk PLE.
    bool CanReplay() const { return residentExec || complete; }
    bool HasSplitPleGraph() const { return residentExec != nullptr && residentExecPart1 != nullptr; }
    bool Replay() {
#ifndef USE_ROCM
        if (staged) staged->WakeForReplay();
#endif
        return residentExec ? FastllmCudaGraphLaunch(residentExec) : complete.Launch();
    }
    // Candidate scores are optional. Incompatible requests sample the full
    // logits without changing captured addresses or the graph signature.
    std::vector<float> candidateInvTemperatures;
    std::vector<const void*> children;
    std::vector<void*> handles;
    using TransferRef = std::weak_ptr<Qwen4RuntimeTensorTransfer>;
    std::set<TransferRef, std::owner_less<TransferRef>> activeTransfers;
    bool ready = true, changed = false;
    int minWarmups = 1;
    uint64_t dpGeneration = 0;
    Qwen4ExpModel *tpModel = nullptr;
    void *draftReady = nullptr;
    ~BatchGraph() { Reset(); }
    void Reset() {
        if (targetWorkspace && targetWorkspace->pleHistoryOwner == this)
            targetWorkspace->pleHistoryOwner = nullptr;
        for (auto &w : activeTransfers) {
            if (auto t = w.lock()) t->Synchronize();
        }
        activeTransfers.clear();
        dpGeneration = 0;
        residentExec = nullptr;
        residentExecPart1 = nullptr;
        complete.Reset();
#ifndef USE_ROCM
        staged.reset();
#endif
        candidateInvTemperatures.clear();
        stagedNextInputs.clear(); nextPleKeys.clear();
        indirectSpecValid = false;
        indirectGdnCacheKey.clear();
        indirectSpecFingerprint.clear();
        for (auto &req : requests) if (req) req->pleSyncedState = nullptr;
        for (void *h : handles) FastllmCudaReleaseNativeMoeFullGraph(h);
        handles.clear(); children.clear();
        recorder.Reset(device);
        inGraphTopKValid = false;
        inGraphTopKBounded = false;
        inGraphTopKCertK = 0;
        inGraphTopKEventValid = false;
        if (draftReady) {
            Qwen4CudaDeviceGuard g({device});
            FastllmCudaEventDestroy(draftReady);
            draftReady = nullptr;
        }
        if (inGraphTopKReadyEvent) {
            Qwen4CudaDeviceGuard g({device});
            FastllmCudaEventDestroy(inGraphTopKReadyEvent);
            inGraphTopKReadyEvent = nullptr;
        }
    }
    void Begin(int warmups = 1) { children.clear(); ready = true; minWarmups = std::max(1, warmups); }
    template<class F> void Dense(int key, F &&body) {
        auto &segment = recorder.segments[key];
        // Rank zero pins scratch on behalf of all TP participants.
        const void *family = tpModel && tpModel->threadTpOwner
            ? static_cast<const void *>(tpModel->threadTpOwner) : targetWorkspace.get();
        // Local verification has different live temporaries for each captured shape.
        // Keep the explicit target slabs shared, and pin transient buffers to their own graph.
        const bool privateTemps = indirectVerify && (!tpModel || !tpModel->threadTpOwner) && qwen4::DecodeFusion::Current().privateGraphTemps();
        // Consecutive draft steps run serially on each TP rank. Share their
        // transient allocations, separately from the target's live outputs.
        const bool tieredDraft = tpModel && tpModel->threadTpOwner && firstLayer == tpModel->block_cnt &&
            tpModel->kvMemConfig.enabled && tpModel->UsesNativeMtpServingGraphs();
        const void *scratch = reuseLayerScratch && !privateTemps ? family : nullptr;
        if (tieredDraft) scratch = &tpModel->threadTpOwner->draftShards;
        recorder.RunPrefix(segment, body, true, tpModel, minWarmups, scratch);
        ready &= segment.captured;
        if (segment.captured) children.push_back(segment.graph);
    }
    static void SharedExpert(Qwen4ExpModel &m, const MoEExecutionPlan &plan, Layer &layer) {
        Data x, gate, mid, scale, projected;
        x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        m.RunSharedExpert(plan.mlpPrefix, x, gate, mid, scale, projected);
        ToDataType(projected, layer.moe.result.sharedOutput, FLOAT32);
    }
    void Experts(Qwen4ExpModel &m, int key, const MoEExecutionPlan &plan, Layer &layer,
                 HybridMoeBatch &eager) {
        if (hostTpVerify) {
            Data result;
            // The activation scratch can be shared by every layer, but the
            // readback was captured (or declined) independently per segment.
            layer.moe.readbackPrepared = layers[plan.deviceLayer].moe.readbackPrepared;
            const auto previous = layer.output.cudaData;
            layer.moe.outputTarget = &layer.output;
            m.RunMoE(plan, layer.input, result, false, nullptr, &layer.moe, [] {});
            AssertInFastLLM(Qwen4PrepareDecodeGraphTensor(layer.output, result, device) &&
                (!previous || previous == layer.output.cudaData), "Qwen TP expert graph boundary changed storage.");
            ready = false;
            return;
        }
        const auto runWholeExpert = [&] {
            Data output;
            m.RunMoE(plan, layer.input, output);
            AssertInFastLLM(Qwen4PrepareDecodeGraphTensor(layer.output, output, device),
                "Qwen batch expert staging failed");
        };
#ifndef USE_ROCM
        if (staged) {
            // Prepare may decline a layout or a device allocation. Decide once,
            // before capturing the shared branch or exposing its result to HC.
            if (layer.stagingUnavailable ||
                !staged->Prepare(plan.deviceLayer, *plan.weights, layer.input,
                                 layer.moe.index, layer.moe.score, layer.output)) {
                if (!layer.stagingUnavailable) {
                    FastllmCudaClearLastError();
                    layer.moe.result.sharedOutput.Resize({});
                }
                layer.stagingUnavailable = true;
                ready = false;
                runWholeExpert();
                return;
            }
        } else
#endif
        if (Qwen4ResidentExperts::Get(&m) ||
            !FastllmCudaNativeMoeGraphOwner(plan.weights->data(), plan.weights->size(), layer.input.dims[1])) {
            // Host routing needs synchronous readback. Only capture the
            // whole expert when RunMoE actually executes it on the GPU.
            if (!m.UsesGpuMoE(plan)) {
                ready = false;
                runWholeExpert();
                return;
            }
            Dense(key, runWholeExpert);
            return;
        }
        auto &shared = recorder.segments[key];
        auto sharedBody = [&] { SharedExpert(m, plan, layer); };
        recorder.RunPrefix(shared, sharedBody, true, tpModel, minWarmups);
#ifndef USE_ROCM
        if (staged) {
            const int id = plan.deviceLayer;
            AssertInFastLLM(staged->Launch(id), "Qwen staged expert launch failed");
            ready &= shared.captured;
            if (shared.captured) staged->AppendChildren(children, id, shared.graph);
            return;
        }
#endif
        Data x; x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        AssertInFastLLM(eager.Run(x, layer.moe.index, layer.moe.score, layer.output,
            plan.weights->data(), plan.weights->size(), plan.deviceLayer), "Qwen batch graph expert warmup failed");
        ready &= shared.captured;
        if (shared.captured) {
            void *child = nullptr;
            const auto *storage = layer.output.cudaData;
            void *handle = FastllmCudaCreateNativeMoeFullGraph(x, layer.moe.index, layer.moe.score,
                layer.output, plan.weights->data(), plan.weights->size(), plan.deviceLayer, shared.graph, &child);
            AssertInFastLLM(storage == layer.output.cudaData, "Qwen batch graph expert storage changed");
            if (handle) handles.push_back(handle);
            if (child) children.push_back(child);
            ready &= handle && child;
        }
        layer.output.Reshape({1, layer.input.dims[1], m.embed_dim});
    }
    void Route(Qwen4ExpModel &m, const MoEExecutionPlan &plan, Layer &layer) {
#ifndef USE_ROCM
        // Segmented KVMem graphs still reference the original host plan.
        // A resident target runs both routing and experts in RunGpuMoE.
        if (Qwen4ResidentExperts::Get(&m)) return;
        if (hostTpVerify) {
            m.PrepareMoERouting(plan.deviceLayer, layer.input, layer.moe);
            // Put routing, its mapped readback and the local shared expert
            // into the same dense graph. EP still fences the producer before
            // inspecting the routes and owns all host-side cache decisions.
            layers[plan.deviceLayer].moe.readbackPrepared =
                m.TryPipelineMoeReadback(layer.input, layer.moe.index, layer.moe.score);
            SharedExpert(m, plan, layer);
            return;
        }
        if (!staged && !FastllmCudaCanRunMoeHybrid(plan.weights->data(), plan.weights->size())) return;
        Data x, logits;
        x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        Linear(x, m.weight[plan.mlpPrefix + "gate.weight"], Data(), logits);
        ToDataType(logits, FLOAT32); m.SelectMoEExperts(logits, layer.moe.index, layer.moe.score);
#endif
    }
    void Join(Layer &layer) {
        if ((!hostTpVerify || layer.moe.result.sharedDeferred) && !layer.moe.result.sharedOutput.dims.empty()) {
            layer.moe.result.sharedOutput.Reshape(layer.output.dims);
            AddTo(layer.output, layer.moe.result.sharedOutput);
        }
    }
    void Seal(const char *phase, int rows, bool resident = false, bool splitPle = false) {
        if (resident && ready) {
            residentExec = recorder.segments.at(0).exec;
            if (splitPle) residentExecPart1 = recorder.segments.at(1).exec;
        }
        bool sealed = resident ? (residentExec != nullptr && (!splitPle || residentExecPart1 != nullptr))
                               : ready && complete.Compose(children, std::move(handles));
        if (tpModel && !tpModel->AgreeGraph(sealed)) { complete.Reset(); residentExec = nullptr; sealed = false; }
        if (sealed)
            std::fprintf(stderr, "[Fastllm] Qwen cross-request %s full graph ready: requests=%zu rows=%d cuda:%d.\n",
                phase, requests.size(), rows, device);
        for (void *h : handles) FastllmCudaReleaseNativeMoeFullGraph(h);
        handles.clear();
    }
};
#include "qwen4_exp_decode_io.inc"
#endif
