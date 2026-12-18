#ifdef USE_CUDA
bool Qwen4ExpModel::PrepareBatchGraph(std::shared_ptr<BatchGraph> &owned,
        const std::vector<ForwardState*> &frames, const std::vector<BatchedRequest*> &drafts,
        const std::vector<Data*> &hidden, int firstLayer, int endLayer, const Data *packedHidden,
        bool embedTokens, bool indirectVerify) {
    const auto mode = Qwen4ResidentExperts::Mode(this);
    const bool dpVerify = attentionDpRank >= 0 && dflash && drafts.empty() && !frames.empty() &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) { return frame->work->verificationCapture != nullptr; });
    const bool hostTpVerify = indirectVerify && drafts.empty() && threadTpRank >= 0 &&
        mode == ExecutionMode::Hybrid && BatchGraph::HostTpVerify(*this);
    if (!GetFastllmEnv().cudaGraph || GetKVCacheInCPU() || threadTpState || (attentionDpRank >= 0 && !dpVerify) ||
        (threadTpRank >= 0 && mode != ExecutionMode::Gpu && !hostTpVerify && !(mode == ExecutionMode::Hybrid && hybridEpWorld > 1)) ||
        (kvMemConfig.enabled && mode != ExecutionMode::Gpu) || !Qwen4CudaOnlyDeviceMap(deviceMap) || hidden.empty()) return false;
    const bool localHybridVerify = indirectVerify && drafts.empty() && BatchGraph::LocalHybridTarget(*this);
    const bool fullHybridGraph = mode == ExecutionMode::Hybrid &&
        ((threadTpRank >= 0 && hybridEpWorld > 1) || Qwen4HasExchangeExperts(weights) || localHybridVerify);
    if (mode == ExecutionMode::Hybrid) {
#ifdef USE_ROCM
        // Batched hybrid graphs require the CUDA native expert child graph.
        return false;
#else
        if (!BatchGraph::HybridGraphEnabled()) return false;
        if (localHybridVerify) {
            if (!hidden.front() || hidden.front()->dims.size() != 3 || hidden.front()->dims[1] <= 0 ||
                hidden.size() > size_t(INT_MAX / hidden.front()->dims[1])) return false;
            const int rows = int(hidden.size()) * hidden.front()->dims[1];
            for (const auto &plan : targetMoePlans) {
                if (!FastllmCudaNativeMoeGraphOwner(plan.weights->data(), plan.weights->size(), rows)) return false;
            }
        }
        if (drafts.empty() && !fullHybridGraph) {
            int totalRows = 0;
            for (const Data *part : hidden) {
                if (part && part->dims.size() >= 2) totalRows += part->dims[1];
            }
            // Ordinary hybrid verification uses the eager grouped experts for wide batches.
            if (totalRows >= 8 && !weights.empty() && weights[0].size() > 2 && weights[0][2] &&
                weights[0][2]->dataType == DataType::NVFP4_BLOCK_16_E4M3) return false;
        }
#endif
    }
    const bool draft = !drafts.empty();
    // KVMem changes QSA addressing only. Keep the GDN kernels and speculative
    // state updates independent of the KV storage tier.
    const bool indirectQsa = indirectVerify && RequestBatchState::UseIndirectQsa(*this, frames, drafts);
    const bool rebindKv = indirectQsa && kvMemConfig.enabled &&
        (maxBatch == 1 || draft || frames.front()->work->pastKeyValues[kvCacheId].first.kvMemCache);
    // Bucket launch bounds, not token counts. The device descriptor retains
    // the exact stride and valid length. Include the speculative lookahead.
    auto scoreCapacity = [&](int cap) {
        if (!rebindKv) return cap;
        int bucket = 2048;
        while (bucket < cap - 16 && bucket <= (INT_MAX - 16) / 2) bucket *= 2;
        return std::max(cap, bucket + 16);
    };
    if (draft) { firstLayer = block_cnt; endLayer = block_cnt + 1; }
    else if (endLayer < 0) endLayer = block_cnt;
    const int device = FastllmCudaGetDevice();
    const std::string cudaDevName = "cuda:" + std::to_string(device);
    for (int layer = firstLayer; layer < endLayer; ++layer) {
        auto name = SelectDeviceFromMap(deviceMap, std::min(layer + 1, block_cnt), block_cnt);
        if (name != "cuda" && name != cudaDevName) return false;
    }
    const size_t count = draft ? drafts.size() : frames.size();
    AssertInFastLLM(hidden.size() == count, "Qwen batch graph input count mismatch");
    const bool hasDFlash = dflash || (threadTpOwner && threadTpOwner->hasDFlash);
    bool hasShortContext = false;
    for (size_t i = 0; i < count; ++i) {
        const auto &part = *hidden[i];
        if (part.dataDevice != CUDA || part.dims.size() != 3 || part.dims[0] != 1 ||
            part.dims[1] <= 0 || part.dims.back() != hidden.front()->dims.back() ||
            part.dataType != hidden.front()->dataType || (!embedTokens && !part.cudaData) ||
            (!part.dataDeviceIds.empty() && part.dataDeviceIds != std::vector<int>{device})) return false;
        if (!draft && !frames[i]->work->qsaDeviceCompatibleMask) return false;
        const int previous = draft ? drafts[i]->state->mtpState->key.dims[1] : frames[i]->work->qsaPreviousLength;
        hasShortContext |= previous < indexerBudget;
        // Batched QSA emits all causally visible positions while they fit in the
        // index budget, including each row of a speculative verifier.
        if (previous < indexerBudget) {
            if ((mode != ExecutionMode::Gpu && !fullHybridGraph && !hostTpVerify) ||
                !qwen4::CanBatchQsa(part, dataType, indexerKvHeads, head_dim)) return false;
            if (!indirectVerify && (draft ||
                (frames[i]->work->verificationCapture ? !hasDFlash : part.dims[1] != 1))) return false;
        }
    }
    // One graph-stable packet contains each independent row's position and
    // live paging parameters. Views can be reused as page boundaries change.
    const bool packedDecode = !draft && (count > 1 || embedTokens) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            const auto &f = *frame->work;
            return !f.verificationCapture && f.inputIds.dims[1] == 1 &&
                f.positionIds.dataType == FLOAT32 && f.positionIds.Count(0) == 1;
        });
    int verifyPosWords = 0;
    bool packedVerify = !draft && !packedDecode && (count > 1 || indirectVerify) &&
        std::all_of(frames.begin(), frames.end(), [&](auto *frame) {
            const auto &f = *frame->work;
            const auto &pos = f.positionIds;
            const int r = f.inputIds.dims[1];
            verifyPosWords = std::max(verifyPosWords, r);
            return f.verificationCapture != nullptr && pos.dataDevice == CPU &&
                pos.dataType == FLOAT32 && pos.cpuData && !pos.multiDeviceData &&
                !pos.dims.empty() && !pos.strides.empty() && pos.strides.back() == 1 &&
                pos.Count(0) == pos.dims.back() && pos.Count(0) > 0 && pos.Count(0) <= r;
        });
    const int verifyPosAligned = ((verifyPosWords + 3) / 4) * 4;
    const int verifyWordsPerReq = verifyPosAligned + 4;
    const bool usesPackedUpload = packedDecode || packedVerify;
    if (owned && usesPackedUpload != (owned->decodeUpload.device >= 0)) owned.reset();
    if (!owned) owned = std::make_shared<BatchGraph>();
    auto &g = *owned;
    g.hostTpVerify = hostTpVerify;
    using TargetWorkspace = BatchGraph::TargetWorkspace;
    const bool countChanged = g.requests.size() != count;
    if (countChanged || g.indirectVerify != indirectVerify) {
        g.Reset(); g.signature.clear(); g.indirectVerify = indirectVerify;
        g.convSpecOffsets.clear(); g.gdnSpecOffsets.clear(); g.qsaPackOffsets.clear(); g.qsaMaxCaps.clear();
        g.indirectSpecTotalBytes = 0; g.indirectSpecCount = 0;
        if (countChanged) {
            g.requests.clear();
            for (size_t i = 0; i < count; ++i) g.requests.emplace_back(new BatchGraph::Request);
        }
    }
    g.device = device; g.recorder.device = device;
    const int64_t plannedRows = servingCache ? int64_t(maxBatch) * (1LL + servingCache->verifyLookahead) : 0;
    const bool stagedVerify = attentionDpRank < 0 && packedVerify && (threadTpRank >= 0 || fullHybridGraph);
    // Native MTP consumes the final residual before the next target batch.
    // Its draft graph has a separate lifetime and must not borrow this storage.
    const bool wholeVerify = packedVerify && firstLayer == 0 && endLayer == block_cnt;
    const bool nativeVerify = wholeVerify && attentionDpRank < 0 && UsesNativeMtpServingGraphs();
    g.reuseLayerScratch = indirectVerify && (embedTokens || localHybridVerify || stagedVerify) && !draft &&
        (hasDFlash || nativeVerify) && plannedRows > 0 && plannedRows <= INT_MAX &&
        count * hidden.front()->dims[1] <= size_t(plannedRows);
    g.firstLayer = firstLayer; g.endLayer = endLayer;
    std::vector<uint64_t> signature;
    signature.reserve(160);
    signature = {uint64_t(device), uint64_t(count), uint64_t(draft), uint64_t(firstLayer), uint64_t(endLayer), uint64_t(embedTokens), uint64_t(packedVerify), uint64_t(indirectVerify)};
    if (!draft) {
        if (const auto *resident = Qwen4ResidentExperts::Get(this))
            signature.push_back(resident->generation);
    }
    std::vector<uint64_t> discardSig;
    discardSig.reserve(32);
    auto address = [&](const void *p) { signature.push_back(uint64_t(uintptr_t(p))); };
    if (draft && !threadTpOwner && mode == ExecutionMode::Gpu) {
        // The local draft graph may read the embedding table directly. A
        // change of placement must invalidate that capture, even for one row.
        const auto &table = weight[languagePrefix + "embed_tokens.weight"];
        address(table.cudaData);
        signature.push_back(table.dataType);
        signature.push_back(HasDeviceEmbedding() && RequestBatchState::CanCaptureDraftEmbedding(table, device));
    }
    constexpr int packetWords = BatchGraph::packetWords;
    std::vector<int32_t> packets;
    if (packedDecode) {
        g.decodeUpload.device = device;
        if (count > size_t(INT_MAX / packetWords) || !Qwen4PrepareDecodeGraphWorkspace(
                g.decodeUpload.storage, INT32, {int(count)*packetWords}, device)) return false;
        packets.resize(count * packetWords);
    } else if (packedVerify) {
        g.decodeUpload.device = device;
        if (count > size_t(INT_MAX / verifyWordsPerReq) || !Qwen4PrepareDecodeGraphWorkspace(
                g.decodeUpload.storage, INT32, {int(count) * verifyWordsPerReq}, device)) return false;
        packets.resize(count * verifyWordsPerReq, 0);
    }
    FastllmCudaSetDevice(device);
    auto prepareGraphWs = [&](Data &workspace, DataType dt, const std::vector<int> &dims) {
        if (workspace.dataDevice == DataDevice::CUDA && workspace.cudaData && !workspace.multiDeviceData &&
            !workspace.isFake && workspace.dataType == dt && workspace.dims == dims &&
            workspace.dataDeviceIds.size() == 1 && workspace.dataDeviceIds[0] == device) {
            return true;
        }
        return qwen4::PrepareOutput(workspace, dt, dims, device);
    };
    auto prepareGraphWs2D = [&](Data &workspace, DataType dt, int d0, int d1) {
        if (workspace.dataDevice == DataDevice::CUDA && workspace.cudaData && !workspace.multiDeviceData &&
            !workspace.isFake && workspace.dataType == dt && workspace.dims.size() == 2 &&
            workspace.dims[0] == d0 && workspace.dims[1] == d1 &&
            workspace.dataDeviceIds.size() == 1 && workspace.dataDeviceIds[0] == device) {
            return true;
        }
        return qwen4::PrepareOutput(workspace, dt, {d0, d1}, device);
    };
    // A split target can retain its first group's records until after the second
    // launch. Such graphs keep their records private. Whole targets can reuse
    // them once the preceding requests' asynchronous commit streams are done.
    const bool shareRecords = g.reuseLayerScratch && wholeVerify &&
        (nativeVerify || servingCache->graphBatchStride == 1);
    bool pleHistoryCurrent = true;
    if (g.reuseLayerScratch) {
        const int laneRows = hidden.front()->dims[1];
        const int maxRows = int(plannedRows);
        // This is a whole-rank indirect graph with uniform rows per lane.
        auto &ws = frames.front()->work->requestState->batchState->targetWorkspaces[device];
        if (!ws) ws = std::make_shared<TargetWorkspace>();
        g.targetWorkspace = ws;
        ws->sampler.reservedRows = int(plannedRows);
        if (shareRecords) ws->WaitForRecords(device);
        pleHistoryCurrent = ws->pleHistoryOwner == &g;
        ws->pleHistoryOwner = &g;
        const int rows = int(count) * laneRows;
        const std::vector<int> hcDims{1, rows, hcCount * embed_dim};
        const int vocab = weight["lm_head.weight"].dims.front();
        if (!TargetWorkspace::Bind(g.serialLayer.afterAttention, ws->afterAttention, FLOAT32, device, maxRows, 0, hcDims) ||
            !TargetWorkspace::Bind(g.serialLayer.residual, ws->residual, FLOAT32, device, maxRows, 0, hcDims) ||
            !TargetWorkspace::Bind(g.logits, ws->logits, FLOAT32, device, maxRows, 0, {1, rows, vocab}) ||
            !TargetWorkspace::Bind(g.hidden, ws->hidden, hidden.front()->dataType, device, maxRows, 0, hcDims) ||
            !TargetWorkspace::Bind(g.serialLayer.input, ws->input, FLOAT32, device, maxRows, 0, {1, rows, embed_dim}) ||
            !TargetWorkspace::Bind(g.serialLayer.injection, ws->injection, FLOAT32, device, maxRows, 0, {1, rows, hcCount})) return false;
        if (packedVerify && threadTpRank <= 0 && pleLayer >= firstLayer && pleLayer < endLayer &&
            !TargetWorkspace::Bind(g.pleEmbeddings, ws->pleEmbeddings, FLOAT32, device,
                maxRows, 0, {1, rows, pleEmbedDim})) return false;
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            const int next = layer + 1;
            if (next == pleLayer || (next == endLayer && endLayer < block_cnt)) continue;
            auto &out = g.layers[layer];
            const bool last = next == block_cnt;
            // DFlash reads selected hidden states after the last layer (on all TP ranks when TP4 FC is active).
            const QwenDFlashRuntime *capDflash = dflash ? dflash.get()
                : (threadTpOwner && !threadTpOwner->ranks.empty() ? threadTpOwner->ranks[0]->dflash.get() : nullptr);
            if ((last || !capDflash || !capDflash->Captures(next)) &&
                !TargetWorkspace::Bind(out.readInput, last ? ws->finalRead : ws->readInput,
                    last ? FLOAT32 : dataType, device, maxRows, 0, {1, rows, embed_dim})) return false;
            if (!last && !TargetWorkspace::Bind(out.readInjection, ws->readInjection, FLOAT32,
                    device, maxRows, 0, {1, rows, hcCount})) return false;
        }
    }
    Qwen4PageTableBatch pageTables;
    std::vector<void*> tailDestinations;
    std::vector<const void*> tailSources;
    std::vector<size_t> tailSizes;
    for (size_t i = 0; i < count; ++i) {
        auto &a = *g.requests[i]; auto &graph = a.attention;
        RequestState &state = draft ? drafts[i]->state->mtpState->attentionState : *frames[i]->work->requestState;
        const Data &position = draft ? drafts[i]->position : frames[i]->work->positionIds;
        a.validRows = hidden[i]->dims[1];
        a.rows = draft ? drafts[i]->DraftGraphRows(a.validRows) : a.validRows;
        a.previous = draft ? drafts[i]->state->mtpState->key.dims[1] : frames[i]->work->qsaPreviousLength;
        a.width = indexerBudget + indexerCompressRatio - 1;
        if (!indirectQsa) address(&state);
        signature.push_back(a.rows);
        graph.verification.linearConvInputs.resize(block_cnt);
        graph.verification.linearAlphas.resize(block_cnt);
        graph.verification.linearBetas.resize(block_cnt);
        graph.verification.linearUpdates.resize(block_cnt);
        // Ordinary decode has no speculative rollback. Keep QSA graph storage
        // in both modes, but only attach checkpoints for actual verification.
        auto *capture = draft ? nullptr : frames[i]->work->verificationCapture;
        signature.push_back(capture != nullptr);
        constexpr int pagedWords = FastllmQwen4PagedDecodeMeta::words;
        // Keep the original sparse implementation for batches that start long.
        // A graph captured for short or mixed contexts keeps its paging plan
        // as its last short request crosses the selection budget.
        const bool indexedDecode = embedTokens && qwen4::PreferIndexedQsaDecode(
            count, head_dim, int64_t(indexerBudget) + indexerCompressRatio - 1);
        bool pagedDecode = !draft && !capture && !indirectVerify && a.rows == 1 && !indexedDecode &&
            (hasShortContext || graph.decodeMeta.Count(0) == pagedWords) &&
            (mode == ExecutionMode::Gpu || fullHybridGraph) &&
            FastllmCudaFlashInferSupported();
        graph.verification.runtimeCheckpoint = capture ? capture->runtimeCheckpoint : nullptr;
        if (shareRecords && graph.verification.runtimeCheckpoint) {
            auto &transfer = graph.verification.runtimeCheckpoint->transfer;
            if (!transfer) transfer = std::make_shared<Qwen4RuntimeTensorTransfer>();
            g.targetWorkspace->readers.emplace_back(transfer);
        }

        // A single-device native verifier uses the same sequenced GDN kernel.
        // Its next launch can apply the accepted prefix before reading state.
        const bool localNative = nativeVerify && kvMemConfig.enabled && !threadTpOwner &&
            threadTpRank < 0 && deviceMap.size() == 1 && head_k_dim == 128 && head_v_dim == 128 &&
            dataType == FLOAT16 && FastllmCudaRuntimeArch() == 75;
        const bool deferLinear = indirectVerify && (hasDFlash || localNative) && capture &&
            firstLayer == 0 && endLayer == block_cnt;
        graph.verification.usedDeferredLinearCommit = deferLinear;
        graph.verification.usedDeferredLinearSlot = deferLinear ? state.deferredLinearSlot : 0;
        if (deferLinear && int(state.deferredLinearUpdates[state.deferredLinearSlot].size()) != block_cnt) {
            state.deferredLinearUpdates[state.deferredLinearSlot].resize(block_cnt);
        }
        const int recordRows = shareRecords ? int(plannedRows) : int(count) * a.rows;
        const int gdnConvChannels = (num_k_heads * 2 + num_v_heads) * head_k_dim;
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            auto &key = draft ? drafts[i]->state->mtpState->key : frames[i]->work->pastKeyValues[layer].first;
            auto &value = draft ? drafts[i]->state->mtpState->value : frames[i]->work->pastKeyValues[layer].second;
            if (!draft && IsLinearAttentionLayer(layer)) {
                if (indirectVerify) {
                    if (capture != nullptr) {
                        if (!graph.verification.runtimeCheckpoint ||
                            layer >= int(graph.verification.runtimeCheckpoint->linearSecond.size())) return false;
                        Data &updTarget = deferLinear
                            ? state.deferredLinearUpdates[graph.verification.usedDeferredLinearSlot][layer]
                            : graph.verification.linearUpdates[layer];
                        auto bindRecord = [&](Data &view, Data *slab, DataType type, const std::vector<int> &dims) {
                            if (!g.reuseLayerScratch || !slab) return prepareGraphWs(view, type, dims);
                            return TargetWorkspace::Bind(view, *slab, type, device, recordRows, int(i) * a.rows, dims);
                        };
                        auto &slabs = shareRecords ? g.targetWorkspace->records[layer] : g.layers[layer].records;
                        // Deferred GDN updates must survive the next verification.
                        Data *updates = shareRecords && !deferLinear ? &slabs.updates : nullptr;
                        auto &v = graph.verification;
                        if (!bindRecord(v.linearConvInputs[layer], &slabs.conv, dataType, {1, a.rows, gdnConvChannels}) ||
                            !bindRecord(v.linearAlphas[layer], &slabs.alpha, dataType, {1, a.rows, num_v_heads}) ||
                            !bindRecord(v.linearBetas[layer], &slabs.beta, dataType, {1, a.rows, num_v_heads}) ||
                            !bindRecord(updTarget, updates, FLOAT32,
                                {1, a.rows, num_v_heads, head_k_dim + head_v_dim + 1})) return false;
                    }
                } else {
                    address(key.cudaData); address(value.cudaData);
                    if (graph.verification.runtimeCheckpoint) address(graph.verification.runtimeCheckpoint->linearSecond[layer].cudaData);
                }
                continue;
            }
            discardSig.clear();
            auto &layerSig = indirectQsa ? discardSig : signature;
            if (g.reuseLayerScratch) {
                auto &records = shareRecords ? g.targetWorkspace->records[layer] : g.layers[layer].records;
                if (!TargetWorkspace::Bind(graph.verification.qsaRawKeys[layer], records.rawKeys, FLOAT32, device,
                        recordRows, int(i) * a.rows, {a.rows, indexerHeadDim})) return false;
            }
            if (!PrepareFullAttentionGraphStorage(layer, key, value, state, a.rows, device,
                    &graph.verification, layerSig, packedDecode ? &pageTables : nullptr)) return false;
            if (indirectQsa && key.kvMemCache && maxBatch > 1) {
                if (!RequestBatchState::ResidentQsa(*this, key, state)) return false;
            } else if (indirectQsa && key.kvMemCache) {
                // The descriptor points at the current index and request
                // buffers. Refill kernels still capture the serving pool.
                auto *store = Qwen4GetKvMem(key);
                if (!store || !servingCache || !servingCache->kvMemStorage.count(layer) ||
                    servingCache->kvMemStorage.at(layer).get() != store) return false;
                address(store->pageSlots);
                address(store->mappedKey);
                address(store->mappedValue);
                address(store->deviceKey);
                address(store->deviceValue);
                signature.push_back(store->resident);
                signature.push_back(store->capacity);
            }
            const bool supportedKV = (key.dataType == FLOAT16 || key.dataType == BFLOAT16 || key.dataType == FP8_E4M3 || key.dataType == FP4_E2M1) &&
                value.dataType == key.dataType;
            pagedDecode = pagedDecode && supportedKV && Qwen4IsPagedKV(key) && Qwen4IsPagedKV(value) &&
                key.pageLen == value.pageLen && key.pageLen % indexerCompressRatio == 0 &&
                key.pageIndex == value.pageIndex;
            if (a.previous < indexerBudget && !supportedKV) return false;
            if (graph.verification.qsaRawKeys[layer].dims.size() != 2 ||
                graph.verification.qsaRawKeys[layer].dims[0] != a.rows ||
                graph.verification.qsaRawKeys[layer].dims[1] != indexerHeadDim) {
                graph.verification.qsaRawKeys[layer].Resize({a.rows, indexerHeadDim});
            }
            const int capacity = scoreCapacity(Qwen4AxisCapacity(*state.indexerBlockKeyTensors[layer], 0));
            const int selected = indexerBudget / indexerCompressRatio;
            auto &scores = graph.qsaScoreWorkspaces[layer];
            auto &indices = graph.qsaSelectedWorkspaces[layer];
            if (g.reuseLayerScratch && (key.kvMemCache || Qwen4IsPagedIndex(*state.indexerBlockKeyTensors[layer]))) {
                auto &ws = *g.targetWorkspace;
                const int start = int(i) * a.rows;
                const auto *owner = key.kvMemCache && maxBatch > 1 && !indirectQsa ? &state : nullptr;
                const int scoreRows = owner ? servingCache->verifyLookahead + 1 : int(plannedRows);
                if (!TargetWorkspace::Bind(scores, ws.scores[owner][capacity], FLOAT32, device,
                        scoreRows, owner ? 0 : start, {a.rows, capacity}) ||
                    !TargetWorkspace::Bind(indices, ws.selected, INT32, device,
                        int(plannedRows), start, {a.rows, selected})) return false;
            } else if (!prepareGraphWs2D(scores, FLOAT32, a.rows, capacity) ||
                       !prepareGraphWs2D(indices, INT32, a.rows, selected)) return false;
            const int tail = a.previous % indexerCompressRatio;
            // Only completed blocks are copied into the host mirror after
            // replay. An incomplete tail remains in its original device
            // storage, so snapshotting it every token serves no reader.
            if (tail && a.validRows >= indexerCompressRatio - tail && !UsesDirectKvMemIndex(state) &&
                !Qwen4IsPagedIndex(*state.indexerBlockKeyTensors[layer])) {
                auto &keys = graph.qsaTailKeySnapshots[layer], &positions = graph.qsaTailPositionSnapshots[layer];
                prepareGraphWs(keys, FLOAT32, {indexerCompressRatio, indexerHeadDim});
                prepareGraphWs(positions, FLOAT32, {indexerCompressRatio});
                tailDestinations.push_back(keys.cudaData);
                tailSources.push_back(state.indexerTailKeyTensors[layer]->cudaData);
                tailSizes.push_back(size_t(tail) * indexerHeadDim * sizeof(float));
                tailDestinations.push_back(positions.cudaData);
                tailSources.push_back(state.indexerTailPositionTensors[layer]->cudaData);
                tailSizes.push_back(size_t(tail) * sizeof(float));
            }
        }
        if (!draft && pleLayer >= firstLayer && pleLayer < endLayer) {
            if (indirectVerify) {
                if (threadTpRank <= 0) {
                    const int pleChannels = this->hcCount * this->embed_dim;
                    const int pleHistLen = std::max(1, (this->pleConvKernel - 1) * this->ngramSize);
                    const std::vector<int> histDims{pleHistLen, pleChannels};
                    const std::vector<int> devVec{device};
                    auto ensureHist = [&](std::shared_ptr<Data> &slot, bool initFromHost) {
                        if (!slot || slot->dataDevice != DataDevice::CUDA || slot->dataDeviceIds != devVec ||
                            slot->dataType != DataType::FLOAT32 || slot->dims != histDims || !slot->cudaData) {
                            if (initFromHost) {
                                if (state.convHistory.size() != size_t(pleHistLen) * pleChannels)
                                    state.convHistory.assign(size_t(pleHistLen) * pleChannels, 0.0f);
                                slot = std::make_shared<Data>(DataType::FLOAT32, histDims, state.convHistory);
                                slot->ToDevice(DataDevice::CUDA, devVec);
                            } else {
                                slot = std::make_shared<Data>(DataType::FLOAT32, histDims);
                                slot->ToDevice(DataDevice::CUDA, devVec, false);
                                slot->Allocate(false);
                            }
                        }
                    };
                    if (state.pleConvHistoryIndex != 0 && state.pleConvHistoryIndex != 1)
                        state.pleConvHistoryIndex = 0;
                    ensureHist(state.pleConvHistoryTensors[state.pleConvHistoryIndex], true);
                    ensureHist(state.pleConvHistoryTensors[1 - state.pleConvHistoryIndex], false);
                    if (g.reuseLayerScratch && int64_t(maxBatch) * pleHistLen <= INT_MAX) {
                        auto &ws = *g.targetWorkspace;
                        if (!TargetWorkspace::Bind(a.pleConvHistoryIn, ws.pleHistoryIn, FLOAT32, device,
                                maxBatch * pleHistLen, int(i) * pleHistLen, histDims) ||
                            !TargetWorkspace::Bind(a.pleConvHistoryOut, ws.pleHistoryOut, FLOAT32, device,
                                maxBatch * pleHistLen, int(i) * pleHistLen, histDims)) return false;
                    } else if (!prepareGraphWs(a.pleConvHistoryIn, FLOAT32, histDims) ||
                        !prepareGraphWs(a.pleConvHistoryOut, FLOAT32, histDims)) return false;

                    const void *srcPlePtr = state.pleConvHistoryTensors[state.pleConvHistoryIndex]->cudaData;
                    const bool pleInSync = pleHistoryCurrent && capture == nullptr && g.pleHistoryInPlace &&
                        state.pleConvHistoryIndex == 0 && a.pleSyncedState == &state &&
                        a.pleSyncedTensor == srcPlePtr &&
                        a.pleSyncedTokenCount == state.processedTokens.size() &&
                        a.pleSyncedPrev1 == state.previousToken1 &&
                        a.pleSyncedPrev2 == state.previousToken2;
                    if (!pleInSync) {
                        a.pleSyncedState = nullptr;
                        tailDestinations.push_back(a.pleConvHistoryIn.cudaData);
                        tailSources.push_back(srcPlePtr);
                        tailSizes.push_back(a.pleConvHistoryIn.GetBytes());
                    }
                    signature.push_back(uint64_t(pleHistLen));
                    signature.push_back(uint64_t(pleChannels));
                }
            } else {
                // Rollback can select either history buffer. Normalize the active
                // address so accepted prefixes do not invalidate the whole graph.
                if (state.pleConvHistoryIndex == 1 && state.pleConvHistoryTensors[0] && state.pleConvHistoryTensors[1]) {
                    auto &dst = *state.pleConvHistoryTensors[0], &src = *state.pleConvHistoryTensors[1];
                    {
                        tailDestinations.push_back(dst.cudaData);
                        tailSources.push_back(src.cudaData);
                        tailSizes.push_back(src.GetBytes());
                    }
                    state.pleConvHistoryIndex = 0;
                }
                for (auto &history : state.pleConvHistoryTensors) address(history ? history->cudaData : nullptr);
                signature.push_back(state.pleConvHistoryIndex);
            }
        }
        auto *packet = packedDecode ? packets.data() + i*packetWords : nullptr;
        auto *vpacket = packedVerify ? packets.data() + i*verifyWordsPerReq : nullptr;
        if (packedDecode) {
            graph.positionIds.FakeFrom(g.decodeUpload.storage, i*packetWords*sizeof(int32_t));
            graph.positionIds.dataType = FLOAT32;
            graph.positionIds.Resize({1, 1});
            if (position.dataDevice == CPU && position.cpuData && !position.multiDeviceData)
                std::memcpy(packet, position.cpuData, sizeof(float));
            else {
                Data host;
                host.CopyFrom(position);
                host.ToDevice(CPU);
                std::memcpy(packet, host.cpuData, sizeof(float));
            }
        } else if (packedVerify) {
            graph.positionIds.FakeFrom(g.decodeUpload.storage, i * verifyWordsPerReq * sizeof(int32_t));
            graph.positionIds.dataType = FLOAT32;
            graph.positionIds.UpdateUnitSize();
            graph.positionIds.Resize({1, a.rows});
            const auto *source = reinterpret_cast<const float*>(position.cpuData);
            const int available = position.Count(0);
            auto *dstPos = reinterpret_cast<float*>(vpacket);
            for (int row = 0; row < a.rows; ++row) dstPos[row] = source[std::min(row, available - 1)];
        } else if (position.dataDevice == CPU && position.dataType == FLOAT32 &&
            position.cpuData && !position.multiDeviceData &&
            !position.dims.empty() && !position.strides.empty() && position.strides.back() == 1 &&
            position.Count(0) == position.dims.back() && position.Count(0) > 0 && position.Count(0) <= a.rows) {
            // Upload into the stable graph input directly. A transient CUDA
            // tensor followed by D2D adds no ownership or ordering protection.
            if (!Qwen4PrepareDecodeGraphWorkspace(graph.positionIds, FLOAT32, {1, a.rows}, device)) return false;
            const auto *source = reinterpret_cast<const float*>(position.cpuData);
            const int available = position.Count(0);
            const size_t posBytes = size_t(a.rows) * sizeof(float);
            a.posUpload.device = device;
            a.posUpload.ReserveHost(posBytes);
            auto *dstPos = static_cast<float*>(a.posUpload.host);
            for (int row = 0; row < a.rows; ++row) dstPos[row] = source[std::min(row, available - 1)];
            a.posUpload.Submit(graph.positionIds, posBytes);
        } else {
            Data devicePosition;
            if (draft) {
                auto values = Qwen4HostInts(position);
                values.resize(a.rows, values.back());
                devicePosition.CopyFrom(Data(FLOAT32, {1, a.rows}, std::vector<float>(values.begin(), values.end())));
            } else devicePosition.CopyFrom(position);
            devicePosition.ToDevice(CUDA, std::vector<int>{device});
            if (!Qwen4PrepareDecodeGraphTensor(graph.positionIds, devicePosition, device)) return false;
        }
        const int metaWords = pagedDecode ? pagedWords : 2;
        signature.push_back(metaWords);
        int32_t *meta;
        if (packedDecode) {
            graph.decodeMeta.FakeFrom(g.decodeUpload.storage, (i*packetWords+1)*sizeof(int32_t));
            graph.decodeMeta.Resize({metaWords});
            meta = packet+1;
        } else if (packedVerify) {
            graph.decodeMeta.FakeFrom(g.decodeUpload.storage, (i * verifyWordsPerReq + verifyPosAligned) * sizeof(int32_t));
            graph.decodeMeta.dataType = INT32;
            graph.decodeMeta.UpdateUnitSize();
            graph.decodeMeta.Resize({metaWords});
            meta = vpacket + verifyPosAligned;
        } else {
            if (!Qwen4PrepareDecodeGraphWorkspace(graph.decodeMeta, INT32, {metaWords}, device)) return false;
            if (!graph.pinnedDecodeMeta)
                graph.pinnedDecodeMeta = (int32_t*)FastllmCudaHostMalloc(sizeof(FastllmQwen4PagedDecodeMeta));
            if (!graph.pinnedDecodeMeta) return false;
            meta = graph.pinnedDecodeMeta;
        }
        BatchGraph::FillDecodeMeta(meta, pagedDecode, a.previous, a.validRows, indexerBudget, indexerCompressRatio);
        if (!packedDecode && !packedVerify) FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(graph.decodeMeta.cudaData,
            meta, metaWords * sizeof(int32_t));
    }
    if (packedDecode) {
        if (packets != g.stagedNextInputs)
            g.decodeUpload.Upload(g.decodeUpload.storage, packets.data(), packets.size()*sizeof(int32_t));
        g.stagedNextInputs.clear();
    } else if (packedVerify) {
        g.decodeUpload.Upload(g.decodeUpload.storage, packets.data(), packets.size() * sizeof(int32_t));
    }
    if (!tailDestinations.empty() &&
        !FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
            tailDestinations.data(), tailSources.data(), tailSizes.data(),
            int(tailDestinations.size()))) return false;
    auto fillQsaPack = [&](int layer, void *host, std::vector<uint64_t> &qsaSig) {
        std::vector<FastllmCudaQwen4QSARequest> qsaReqs;
        qsaReqs.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto &a = *g.requests[i];
            auto &state = draft ? drafts[i]->state->mtpState->attentionState : *frames[i]->work->requestState;
            auto &key = draft ? drafts[i]->state->mtpState->key : frames[i]->work->pastKeyValues[layer].first;
            auto &value = draft ? drafts[i]->state->mtpState->value : frames[i]->work->pastKeyValues[layer].second;
            qsaReqs.push_back({
                &key, &value,
                state.indexerTailKeyTensors[layer].get(),
                state.indexerTailPositionTensors[layer].get(),
                state.indexerBlockKeyTensors[layer].get(),
                &a.attention.positionIds, &a.attention.decodeMeta,
                &a.attention.qsaScoreWorkspaces[layer],
                &a.attention.qsaSelectedWorkspaces[layer],
                &a.attention.verification.qsaRawKeys[layer],
                a.rows
            });
        }
        int maxCap = 0, cacheLayouts = 0, maxPageLen = 0;
        bool allowTC = false;
        if (!qwen4::FillBatchQsaPack(host, qsaReqs,
                num_key_value_heads, head_dim, indexerHeadDim, indexerCompressRatio, indexerBudget,
                device, maxCap, cacheLayouts, maxPageLen, allowTC,
                servingCache && servingCache->preCapturingIndexedQsa)) return false;
        maxCap = scoreCapacity(maxCap);
        g.qsaMaxCaps[layer] = maxCap;
        qsaSig.push_back(uint64_t(maxCap));
        qsaSig.push_back(uint64_t(cacheLayouts));
        qsaSig.push_back(uint64_t(maxPageLen));
        qsaSig.push_back(uint64_t(allowTC));
        return true;
    };
    if (indirectVerify && draft) {
        // The draft only touches its own QSA layer. Rebind KV, index and capture pointers
        // before every replay. The graph retains just the address of this device table.
        const size_t bytes = qwen4::BatchQsaPackBytes(int(count));
        if (!bytes || bytes > INT_MAX) return false;
        g.indirectSpecUpload.device = device;
        if (!Qwen4PrepareDecodeGraphWorkspace(g.indirectSpecUpload.storage, INT8, {int(bytes)}, device)) return false;
        g.qsaPackOffsets.resize(endLayer, SIZE_MAX);
        g.qsaPackOffsets[firstLayer] = 0;
        g.qsaMaxCaps.resize(endLayer);
        g.indirectSpecUpload.ReserveHost(bytes);
        if (!fillQsaPack(firstLayer, g.indirectSpecUpload.host, signature)) return false;
        g.indirectSpecUpload.Submit(g.indirectSpecUpload.storage, bytes);
    } else if (indirectVerify) {
        int totalVerifyRows = 0;
        std::vector<int> reqStarts(count, 0);
        for (size_t i = 0; i < count; ++i) {
            reqStarts[i] = totalVerifyRows;
            totalVerifyRows += g.requests[i]->rows;
        }
        const bool isDecodeIndirect = (frames[0]->work->verificationCapture == nullptr);
        const size_t convBytes = isDecodeIndirect
            ? qwen4::BatchDecodePtrTableBytes(int(count))
            : qwen4::BatchConv1DSpecBytes(int(count));
        const size_t gdnBytes = isDecodeIndirect
            ? qwen4::BatchDecodePtrTableBytes(int(count))
            : qwen4::BatchGdnSeqSpecBytes(int(count));
        const size_t qsaBytes = qwen4::BatchQsaPackBytes(int(count));
        if (g.convSpecOffsets.size() != size_t(block_cnt) ||
            g.indirectSpecCount != count || g.indirectSpecIsDecode != isDecodeIndirect) {
            g.convSpecOffsets.assign(block_cnt, SIZE_MAX);
            g.gdnSpecOffsets.assign(block_cnt, SIZE_MAX);
            g.qsaPackOffsets.assign(block_cnt, SIZE_MAX);
            g.qsaMaxCaps.assign(block_cnt, 0);
            g.cachedQsaCacheLayouts.assign(block_cnt, 0);
            g.cachedQsaMaxPageLens.assign(block_cnt, 0);
            g.cachedQsaAllowTC.assign(block_cnt, 0);
            g.indirectSpecFingerprint.clear();
            size_t off = 0;
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    g.convSpecOffsets[layer] = off; off += convBytes;
                } else if (indirectQsa) {
                    g.qsaPackOffsets[layer] = off; off += qsaBytes;
                }
            }
            g.gdnSpecBaseOffset = off;
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    g.gdnSpecOffsets[layer] = off; off += gdnBytes;
                }
            }
            g.gdnSpecTotalBytes = off - g.gdnSpecBaseOffset;
            g.indirectSpecTotalBytes = off;
            g.indirectSpecCount = count;
            g.indirectSpecIsDecode = isDecodeIndirect;
            g.indirectSpecValid = false;
            g.indirectGdnCacheKey.clear();
        }
        g.indirectSpecUpload.device = device;
        if (!Qwen4PrepareDecodeGraphWorkspace(g.indirectSpecUpload.storage, INT8,
                {int(g.indirectSpecTotalBytes)}, device)) return false;

        bool specCacheHit = false;
        bool gdnOnlyDirty = false;
        bool keyValid = (g.indirectSpecUpload.storage.cudaData != nullptr);
        if (keyValid) {
            auto &key = g.indirectSpecTmpKey;
            auto &gdnKey = g.indirectGdnTmpKey;
            key.clear();
            gdnKey.clear();
            key.push_back(uint64_t(device));
            key.push_back(uint64_t(count));
            key.push_back(uint64_t(firstLayer));
            key.push_back(uint64_t(endLayer));
            key.push_back(uint64_t(isDecodeIndirect));
            key.push_back(uint64_t(totalVerifyRows));
            key.push_back(uint64_t(g.indirectSpecTotalBytes));
            key.push_back(uint64_t(uintptr_t(g.indirectSpecUpload.storage.cudaData)));
            for (int layer = firstLayer; layer < endLayer && keyValid; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    for (size_t i = 0; i < count; ++i) {
                        auto &kv = frames[i]->work->pastKeyValues[layer];
                        key.push_back(uint64_t(uintptr_t(kv.first.cudaData)));
                        key.push_back(uint64_t(uintptr_t(kv.second.cudaData)));
                        if (!isDecodeIndirect) {
                            auto &a = *g.requests[i];
                            auto &st = *frames[i]->work->requestState;
                            const bool deferLin = a.attention.verification.usedDeferredLinearCommit;
                            const int wSlot = a.attention.verification.usedDeferredLinearSlot;
                            auto *ckpt = a.attention.verification.runtimeCheckpoint;
                            const Data *nextPtr = deferLin ? nullptr : (ckpt ? &ckpt->linearSecond[layer] : nullptr);
                            const Data *updPtr = deferLin ? &st.deferredLinearUpdates[wSlot][layer]
                                                          : &a.attention.verification.linearUpdates[layer];
                            const Data *pendPtr = (deferLin && st.deferredLinearCommitted > 0)
                                ? &st.deferredLinearUpdates[st.deferredLinearPendingSlot][layer] : nullptr;
                            const int pendCnt = deferLin ? st.deferredLinearCommitted : 0;
                            key.push_back(uint64_t(reqStarts[i]));
                            key.push_back(uint64_t(a.rows));
                            key.push_back(uint64_t(uintptr_t(a.attention.verification.linearConvInputs[layer].cudaData)));
                            gdnKey.push_back(uint64_t(uintptr_t(nextPtr ? nextPtr->cudaData : nullptr)));
                            gdnKey.push_back(uint64_t(uintptr_t(updPtr ? updPtr->cudaData : nullptr)));
                            gdnKey.push_back(uint64_t(uintptr_t(a.attention.verification.linearAlphas[layer].cudaData)));
                            gdnKey.push_back(uint64_t(uintptr_t(a.attention.verification.linearBetas[layer].cudaData)));
                            gdnKey.push_back(uint64_t(uintptr_t(pendPtr ? pendPtr->cudaData : nullptr)));
                            gdnKey.push_back(uint64_t(pendCnt));
                        }
                    }
                } else if (indirectQsa) {
                    for (size_t i = 0; i < count; ++i) {
                        auto &a = *g.requests[i];
                        auto &state = *frames[i]->work->requestState;
                        auto &kv = frames[i]->work->pastKeyValues[layer];
                        auto *tk = state.indexerTailKeyTensors[layer].get();
                        auto *tp = state.indexerTailPositionTensors[layer].get();
                        auto *bk = state.indexerBlockKeyTensors[layer].get();
                        if (!bk || bk->dims.size() != 2 || !tk || !tp ||
                            kv.first.dims.size() != 3 || kv.first.strides.empty() || kv.second.strides.empty()) {
                            keyValid = false;
                            break;
                        }
                        const int cap = bk->expansionDims.size() == 2 ? bk->expansionDims[0] : bk->dims[0];
                        if (cap < (int64_t(kv.first.dims[1]) + a.rows) / indexerCompressRatio) {
                            keyValid = false;
                            break;
                        }
                        key.push_back(uint64_t(a.rows));
                        // The same KV pages can cross the dense/sparse boundary.
                        // Cache the layout class, never the changing token position.
                        key.push_back(qwen4::QsaFitsIndexBudget(kv.first.dims[1], a.rows, indexerBudget));
                        key.push_back(uint64_t(reqStarts[i]));
                        key.push_back(uint64_t(uintptr_t(kv.first.cudaData)));
                        key.push_back(uint64_t(uintptr_t(kv.second.cudaData)));
                        if (auto *store = Qwen4GetKvMem(kv.first)) {
                            key.push_back(uint64_t(uintptr_t(store->pageSlots)));
                            key.push_back(uint64_t(uintptr_t(store->mappedKey)));
                            key.push_back(uint64_t(uintptr_t(store->mappedValue)));
                        }
                        key.push_back((uint64_t(kv.first.isPagedKVCache) << 32) | (uint64_t(kv.first.pageLen) << 8) | uint64_t(kv.first.dataType));
                        key.push_back(uint64_t(uintptr_t(kv.first.pagedKVCacheData ? kv.first.pagedKVCacheData->cudaData : nullptr)));
                        key.push_back(uint64_t(uintptr_t(kv.second.pagedKVCacheData ? kv.second.pagedKVCacheData->cudaData : nullptr)));
                        key.push_back(uint64_t(kv.first.strides[0]));
                        key.push_back(uint64_t(kv.second.strides[0]));
                        key.push_back(uint64_t(uintptr_t(tk->cudaData)));
                        key.push_back(uint64_t(uintptr_t(tp->cudaData)));
                        key.push_back(uint64_t(uintptr_t(bk->cudaData)));
                        key.push_back((uint64_t(bk->isFake) << 33) |
                                      (uint64_t(bk->isPagedKVCache) << 32) | uint64_t(bk->pageLen));
                        key.push_back(uint64_t(uintptr_t((bk->pagedKVCacheData && bk->pagedKVCacheData->auxiliaryPages)
                            ? bk->pagedKVCacheData->auxiliaryPages->cudaData : nullptr)));
                        key.push_back(uint64_t(cap));
                        key.push_back(uint64_t(uintptr_t(a.attention.positionIds.cudaData)));
                        key.push_back(uint64_t(uintptr_t(a.attention.decodeMeta.cudaData)));
                        key.push_back(uint64_t(a.attention.decodeMeta.Count(0)));
                        key.push_back(uint64_t(uintptr_t(a.attention.qsaScoreWorkspaces[layer].cudaData)));
                        key.push_back(uint64_t(uintptr_t(a.attention.qsaSelectedWorkspaces[layer].cudaData)));
                        key.push_back(uint64_t(uintptr_t(a.attention.verification.qsaRawKeys[layer].cudaData)));
                    }
                }
            }
            if (keyValid && g.indirectSpecValid && key == g.indirectSpecCacheKey) {
                specCacheHit = true;
                gdnOnlyDirty = (!isDecodeIndirect && gdnKey != g.indirectGdnCacheKey);
                g.qsaMaxCaps = g.indirectSpecQsaCaps;
                signature.insert(signature.end(), g.indirectSpecQsaSig.begin(), g.indirectSpecQsaSig.end());
            }
        }
        if (specCacheHit && gdnOnlyDirty) {
            // Fast path: conv + QSA specs are unchanged; patch ONLY the contiguous GDN tail!
            g.indirectSpecUpload.ReserveHost(g.indirectSpecTotalBytes);
            uint8_t *hostBase = static_cast<uint8_t *>(g.indirectSpecUpload.host);
            const qwen4::GdnHeads gdnHeads{num_k_heads, num_v_heads, head_k_dim, head_v_dim};
            std::vector<qwen4::GdnSeqCaptureRow> gdnRows;
            gdnRows.reserve(count);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!IsLinearAttentionLayer(layer)) continue;
                gdnRows.clear();
                for (size_t i = 0; i < count; ++i) {
                    auto &a = *g.requests[i];
                    auto &st = *frames[i]->work->requestState;
                    auto &kv = frames[i]->work->pastKeyValues[layer];
                    const bool deferLin = a.attention.verification.usedDeferredLinearCommit;
                    const int wSlot = a.attention.verification.usedDeferredLinearSlot;
                    gdnRows.push_back({
                        &kv.second,
                        deferLin ? nullptr : &a.attention.verification.runtimeCheckpoint->linearSecond[layer],
                        deferLin ? &st.deferredLinearUpdates[wSlot][layer] : &a.attention.verification.linearUpdates[layer],
                        &a.attention.verification.linearAlphas[layer],
                        &a.attention.verification.linearBetas[layer],
                        reqStarts[i], a.rows,
                        (deferLin && st.deferredLinearCommitted > 0)
                            ? &st.deferredLinearUpdates[st.deferredLinearPendingSlot][layer] : nullptr,
                        deferLin ? st.deferredLinearCommitted : 0
                    });
                }
                if (!qwen4::FillBatchGdnSeqSpec(hostBase + g.gdnSpecOffsets[layer],
                        gdnRows, totalVerifyRows, gdnHeads, dataType, device)) return false;
            }
            if (g.gdnSpecTotalBytes > 0) {
                FastllmCudaSetDevice(device);
                AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    static_cast<uint8_t *>(g.indirectSpecUpload.storage.cudaData) + g.gdnSpecBaseOffset,
                    hostBase + g.gdnSpecBaseOffset, g.gdnSpecTotalBytes),
                    "Qwen4 indirect GDN spec delta upload failed.");
            }
            g.indirectGdnCacheKey = g.indirectGdnTmpKey;
        }
        if (!specCacheHit) {
            g.indirectSpecUpload.ReserveHost(g.indirectSpecTotalBytes);
            uint8_t *hostBase = static_cast<uint8_t *>(g.indirectSpecUpload.host);
            const int gdnConvChannels = (num_k_heads * 2 + num_v_heads) * head_k_dim;
            const qwen4::GdnHeads gdnHeads{num_k_heads, num_v_heads, head_k_dim, head_v_dim};
            std::vector<uint64_t> qsaSig;
            qsaSig.reserve(48);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    if (isDecodeIndirect) {
                        std::vector<Data*> convHistories, gdnStates;
                        convHistories.reserve(count); gdnStates.reserve(count);
                        for (size_t i = 0; i < count; ++i) {
                            auto &kv = frames[i]->work->pastKeyValues[layer];
                            convHistories.push_back(&kv.first);
                            gdnStates.push_back(&kv.second);
                        }
                        if (!qwen4::FillBatchDecodeConv1DSpec(hostBase + g.convSpecOffsets[layer],
                                convHistories, gdnConvChannels, linearConvKernel, device) ||
                            !qwen4::FillBatchDecodeGdnSpec(hostBase + g.gdnSpecOffsets[layer],
                                gdnStates, num_v_heads, device)) return false;
                    } else {
                        std::vector<qwen4::GdnSeqConvRow> convRows;
                        std::vector<qwen4::GdnSeqCaptureRow> gdnRows;
                        convRows.reserve(count); gdnRows.reserve(count);
                        for (size_t i = 0; i < count; ++i) {
                            auto &a = *g.requests[i];
                            auto &st = *frames[i]->work->requestState;
                            auto &kv = frames[i]->work->pastKeyValues[layer];
                            const bool deferLin = a.attention.verification.usedDeferredLinearCommit;
                            const int wSlot = a.attention.verification.usedDeferredLinearSlot;
                            convRows.push_back({&kv.first, &a.attention.verification.linearConvInputs[layer],
                                                reqStarts[i], a.rows});
                            gdnRows.push_back({
                                &kv.second,
                                deferLin ? nullptr : &a.attention.verification.runtimeCheckpoint->linearSecond[layer],
                                deferLin ? &st.deferredLinearUpdates[wSlot][layer] : &a.attention.verification.linearUpdates[layer],
                                &a.attention.verification.linearAlphas[layer],
                                &a.attention.verification.linearBetas[layer],
                                reqStarts[i], a.rows,
                                (deferLin && st.deferredLinearCommitted > 0)
                                    ? &st.deferredLinearUpdates[st.deferredLinearPendingSlot][layer] : nullptr,
                                deferLin ? st.deferredLinearCommitted : 0
                            });
                        }
                        if (!qwen4::FillBatchConv1DSpec(hostBase + g.convSpecOffsets[layer],
                                convRows, totalVerifyRows, gdnConvChannels, device) ||
                            !qwen4::FillBatchGdnSeqSpec(hostBase + g.gdnSpecOffsets[layer],
                                gdnRows, totalVerifyRows, gdnHeads, dataType, device)) return false;
                    }
                } else if (indirectQsa) {
                    if (!fillQsaPack(layer, hostBase + g.qsaPackOffsets[layer], qsaSig)) return false;
                }
            }
            signature.insert(signature.end(), qsaSig.begin(), qsaSig.end());
            g.indirectSpecUpload.Submit(g.indirectSpecUpload.storage, g.indirectSpecTotalBytes);
            if (keyValid) {
                g.indirectSpecCacheKey = g.indirectSpecTmpKey;
                g.indirectGdnCacheKey = g.indirectGdnTmpKey;
                g.indirectSpecQsaCaps = g.qsaMaxCaps;
                g.indirectSpecQsaSig = std::move(qsaSig);
                g.indirectSpecValid = true;
            } else {
                g.indirectSpecValid = false;
                g.indirectGdnCacheKey.clear();
            }
        }
    }
    g.changed = signature != g.signature;
    if (g.changed) { g.Reset(); g.signature = signature; }
    g.tpModel = threadTpRank >= 0 ? this : nullptr;
    int totalRows = 0;
    for (auto &request : g.requests) {
        AssertInFastLLM(totalRows <= std::numeric_limits<int>::max() - request->rows,
            "Qwen batch graph row count exceeds tensor indexing capacity");
        totalRows += request->rows;
    }
    AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(g.hidden, hidden.front()->dataType,
        {1, totalRows, hidden.front()->dims.back()}, device), "Qwen batch hidden staging failed");
    if (embedTokens) {
        g.tokenUpload.device = device;
        g.pleHistoryUpload.device = device;
        return Qwen4PrepareDecodeGraphWorkspace(g.tokenUpload.storage, INT32, {totalRows}, device) &&
               Qwen4PrepareDecodeGraphWorkspace(g.pleHistoryUpload.storage, INT32, {std::max(2, int(g.requests.size()) * 2)}, device);
    }
    if (packedHidden && !draft && packedHidden->dims == g.hidden.dims) {
        return FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
            g.hidden.cudaData, packedHidden->cudaData, g.hidden.GetBytes());
    }
    size_t offset = 0;
    for (size_t i = 0; i < hidden.size(); ++i) {
        auto *part = hidden[i];
        const size_t rowBytes = size_t(part->dims.back()) * part->unitSize;
        const size_t bytes = size_t(part->dims[1]) * part->dims.back() * part->unitSize;
        if (draft && (drafts[i]->overlapDraft || mode == ExecutionMode::Gpu) &&
            g.requests[i]->rows > part->dims[1]) {
            // Upload the prefix and repeat its last row in one submission.
            Qwen4CudaCopyBatch copies;
            for (int row = 0; row < g.requests[i]->rows; ++row) {
                const int source = std::min(row, part->dims[1] - 1);
                copies.destinations.push_back(static_cast<uint8_t*>(g.hidden.cudaData) + offset + row * rowBytes);
                copies.sources.push_back(static_cast<const uint8_t*>(part->cudaData) + source * rowBytes);
                copies.sizes.push_back(rowBytes);
            }
            AssertInFastLLM(copies.Copy(), "Qwen MTP hidden upload failed");
            offset += g.requests[i]->rows * rowBytes;
            continue;
        }
        AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
            static_cast<uint8_t*>(g.hidden.cudaData) + offset, part->cudaData, bytes),
            "Qwen batch hidden upload failed");
        // Padding is graph storage, not additional logical tokens. Copy a
        // finite input row; only valid rows may update persistent QSA state.
        for (int row = part->dims[1]; row < g.requests[i]->rows; ++row)
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                static_cast<uint8_t*>(g.hidden.cudaData) + offset + row * rowBytes,
                static_cast<uint8_t*>(part->cudaData) + bytes - rowBytes, rowBytes),
                "Qwen batch padding upload failed");
        offset += g.requests[i]->rows * rowBytes;
    }
    return true;
}

struct Qwen4DeferredPleCommitState {
    bool deferRequested = false;
    int device = -1;
    std::vector<void*> dests;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    void Flush() {
        if (!dests.empty()) {
            if (device >= 0) FastllmCudaSetDevice(device);
            AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                dests.data(), srcs.data(), sizes.data(), int(dests.size())),
                "Qwen deferred indirect PLE history commit failed");
            dests.clear(); srcs.clear(); sizes.clear();
        }
        deferRequested = false;
    }
};
static thread_local Qwen4DeferredPleCommitState qwen4DeferredPleCommit;

void Qwen4ExpModel::FinishBatchGraph(BatchGraph &g, const std::vector<ForwardState*> &frames,
                                    const std::vector<BatchedRequest*> &drafts) {
    const bool draft = !drafts.empty();
    for (auto it = g.activeTransfers.begin(); it != g.activeTransfers.end();) {
        if (it->expired()) it = g.activeTransfers.erase(it);
        else ++it;
    }
    if (g.indirectVerify && !draft && pleLayer >= g.firstLayer && pleLayer < g.endLayer && threadTpRank <= 0) {
        std::vector<void*> pleDests;
        std::vector<const void*> pleSrcs;
        std::vector<size_t> pleSizes;
        pleDests.reserve(g.requests.size());
        pleSrcs.reserve(g.requests.size());
        pleSizes.reserve(g.requests.size());
        for (size_t i = 0; i < g.requests.size(); ++i) {
            auto &a = *g.requests[i];
            auto &state = *frames[i]->work->requestState;
            const Data &pleSrc = g.pleHistoryInPlace ? a.pleConvHistoryIn : a.pleConvHistoryOut;
            if (state.pleConvHistoryTensors[0] && state.pleConvHistoryTensors[0]->cudaData &&
                pleSrc.cudaData) {
                pleDests.push_back(state.pleConvHistoryTensors[0]->cudaData);
                pleSrcs.push_back(pleSrc.cudaData);
                pleSizes.push_back(pleSrc.GetBytes());
                state.pleConvHistoryIndex = 0;
                if (g.pleHistoryInPlace && frames[i]->work->verificationCapture == nullptr) {
                    a.pleSyncedState = &state;
                    a.pleSyncedTensor = state.pleConvHistoryTensors[0]->cudaData;
                    a.pleSyncedTokenCount = state.processedTokens.size();
                    a.pleSyncedPrev1 = state.previousToken1;
                    a.pleSyncedPrev2 = state.previousToken2;
                } else {
                    a.pleSyncedState = nullptr;
                }
            }
        }
        if (!pleDests.empty()) {
            if (qwen4DeferredPleCommit.deferRequested) {
                qwen4DeferredPleCommit.device = g.device;
                qwen4DeferredPleCommit.dests = std::move(pleDests);
                qwen4DeferredPleCommit.srcs = std::move(pleSrcs);
                qwen4DeferredPleCommit.sizes = std::move(pleSizes);
            } else {
                AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    pleDests.data(), pleSrcs.data(), pleSizes.data(), int(pleDests.size())),
                    "Qwen indirect PLE history commit failed");
            }
        }
    }
    QsaHostMirrorTransfer::Batch mirrorBatch;
    for (size_t i = 0; i < g.requests.size(); ++i) {
        auto &a = *g.requests[i]; auto &graph = a.attention;
        auto &state = draft ? drafts[i]->state->mtpState->attentionState : *frames[i]->work->requestState;
        const int length = a.previous + a.validRows, oldTail = a.previous % indexerCompressRatio;
        const int completed = (oldTail + a.validRows) / indexerCompressRatio * indexerCompressRatio;
        for (int layer = g.firstLayer; layer < g.endLayer; ++layer) {
            if (!draft && IsLinearAttentionLayer(layer)) continue;
            auto &key = draft ? drafts[i]->state->mtpState->key : frames[i]->work->pastKeyValues[layer].first;
            auto &value = draft ? drafts[i]->state->mtpState->value : frames[i]->work->pastKeyValues[layer].second;
            if (completed && !UsesDirectKvMemIndex(state) &&
                !Qwen4IsPagedIndex(*state.indexerBlockKeyTensors[layer])) {
                int queued = a.previous - oldTail;
                auto &transfer = state.indexerHostMirrorTransfers[layer];
                if (oldTail) {
                    Data keys, positions;
                    keys.FakeFrom(graph.qsaTailKeySnapshots[layer], 0); keys.Resize({oldTail, indexerHeadDim});
                    positions.FakeFrom(graph.qsaTailPositionSnapshots[layer], 0); positions.Resize({oldTail});
                    transfer->Queue(keys, positions, queued, oldTail, indexerHeadDim, &mirrorBatch); queued += oldTail;
                }
                if (completed > oldTail) {
                    Data keys, positions;
                    keys.FakeFrom(graph.verification.qsaRawKeys[layer], 0); keys.Resize({completed - oldTail, indexerHeadDim});
                    positions.FakeFrom(graph.positionIds, 0); positions.Resize({completed - oldTail});
                    transfer->Queue(keys, positions, queued, completed - oldTail, indexerHeadDim, &mirrorBatch);
                }
            }
            Qwen4ResizeKVCache(key, length); Qwen4ResizeKVCache(value, length);
            if (auto *storage = Qwen4GetKvMem(key)) storage->NoteGraphAppend(length);
            state.geometricCacheGrowthReadyLayers.insert(layer);
            state.indexerTailKeyTensors[layer]->Resize({length % indexerCompressRatio, indexerHeadDim});
            state.indexerTailPositionTensors[layer]->Resize({length % indexerCompressRatio});
            state.indexerBlockKeyTensors[layer]->Resize({length / indexerCompressRatio, indexerHeadDim});
        }
        if (!draft && frames[i]->work->verificationCapture) {
            auto &dst = *frames[i]->work->verificationCapture;
            // A request may leave the shared graph while retaining its last
            // verification capture. Register transfer handles so Reset/dtor waits
            // before releasing graph.verification buffers.
            if (frames.size() > 1 && frames[i]->work->requestState &&
                frames[i]->work->requestState->mtpState &&
                frames[i]->work->requestState->mtpState->targetCheckpoint.transfer) {
                g.activeTransfers.insert(frames[i]->work->requestState->mtpState->targetCheckpoint.transfer);
            }
            auto copy = [&](Data &dst, const Data &src) {
                if (src.dataDevice == CUDA && src.cudaData && !src.multiDeviceData) {
                    dst.FreeSpace();
                    Qwen4BorrowCudaStorage(dst, src);
                } else {
                    if (dst.cudaDataBorrowed) dst.FreeSpace();
                    dst.CopyFrom(src);
                }
            };
            if (pleLayer >= g.firstLayer && pleLayer < g.endLayer) {
                copy(dst.pleInput, graph.verification.pleInput); copy(dst.pleNormalized, graph.verification.pleNormalized);
            }
            auto &st = *frames[i]->work->requestState;
            const bool deferLin = graph.verification.usedDeferredLinearCommit;
            const int wSlot = graph.verification.usedDeferredLinearSlot;
            dst.usedDeferredLinearCommit = deferLin;
            dst.usedDeferredLinearSlot = wSlot;
            if (deferLin) {
                // Any prior deferred recurrent commit has now been applied in-place
                // into pastKeyValues[layer].second by the verify graph.
                st.deferredLinearCommitted = 0;
            }
            for (int layer = g.firstLayer; layer < g.endLayer; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    copy(dst.linearConvInputs[layer], graph.verification.linearConvInputs[layer]);
                    copy(dst.linearAlphas[layer], graph.verification.linearAlphas[layer]);
                    copy(dst.linearBetas[layer], graph.verification.linearBetas[layer]);
                    const Data &updSrc = deferLin ? st.deferredLinearUpdates[wSlot][layer]
                                                  : graph.verification.linearUpdates[layer];
                    if (updSrc.dims.size() == 4)
                        copy(dst.linearUpdates[layer], updSrc);
                    else dst.linearUpdates[layer].Resize({0});
                } else copy(dst.qsaRawKeys[layer], graph.verification.qsaRawKeys[layer]);
            }
        }
    }
}
#endif
