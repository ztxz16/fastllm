#ifdef USE_CUDA
bool Qwen4ExpModel::PrepareBatchGraph(std::shared_ptr<BatchGraph> &owned,
        const std::vector<ForwardState*> &frames, const std::vector<BatchedRequest*> &drafts,
        const std::vector<Data*> &hidden, int firstLayer, int endLayer, const Data *packedHidden, bool embedTokens) {
    if (!GetFastllmEnv().cudaGraph || GetKVCacheInCPU() || threadTpState ||
        (threadTpRank >= 0 && (!drafts.empty() || executionMode != ExecutionMode::Gpu)) ||
        kvMemConfig.enabled || !Qwen4CudaOnlyDeviceMap(deviceMap) || hidden.empty()) return false;
    if (executionMode == ExecutionMode::Hybrid) {
#ifdef USE_ROCM
        // Batched hybrid graphs require the CUDA native expert child graph.
        return false;
#else
        const char *hybridGraph = std::getenv("FASTLLM_QWEN38_HYBRID_GRAPH");
        if (hybridGraph && std::strcmp(hybridGraph, "1") != 0) return false;
#endif
    }
    const bool draft = !drafts.empty();
    if (draft) { firstLayer = block_cnt; endLayer = block_cnt + 1; }
    else if (endLayer < 0) endLayer = block_cnt;
    const int device = FastllmCudaGetDevice();
    for (int layer = firstLayer; layer < endLayer; ++layer) {
        auto name = SelectDeviceFromMap(deviceMap, std::min(layer + 1, block_cnt), block_cnt);
        if (name != "cuda" && name != "cuda:" + std::to_string(device)) return false;
    }
    const size_t count = draft ? drafts.size() : frames.size();
    AssertInFastLLM(hidden.size() == count, "Qwen batch graph input count mismatch");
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
        // Packed QSA reads each request's live length, including before its
        // first full indexer budget. Verification and draft keep their reference.
        if (previous < indexerBudget && (draft || executionMode != ExecutionMode::Gpu ||
            frames[i]->work->verificationCapture || part.dims[1] != 1 ||
            dataType != FLOAT16 || indexerKvHeads != 1 || (head_dim != 128 && head_dim != 256)))
            return false;
    }
    // One graph-stable packet contains each independent row's position and
    // live paging parameters. Views can be reused as page boundaries change.
    const bool packedDecode = !draft && (count > 1 || embedTokens) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            const auto &f = *frame->work;
            return !f.verificationCapture && f.inputIds.dims[1] == 1 &&
                f.positionIds.dataType == FLOAT32 && f.positionIds.Count(0) == 1;
        });
    if (owned && packedDecode != (owned->decodeUpload.device >= 0)) owned.reset();
    if (!owned) owned = std::make_shared<BatchGraph>();
    auto &g = *owned;
    if (g.requests.size() != count) {
        g.Reset(); g.requests.clear(); g.signature.clear();
        for (size_t i = 0; i < count; ++i) g.requests.emplace_back(new BatchGraph::Request);
    }
    g.device = device; g.recorder.device = device;
    g.firstLayer = firstLayer; g.endLayer = endLayer;
    std::vector<uint64_t> signature{uint64_t(device), uint64_t(count), uint64_t(draft), uint64_t(firstLayer), uint64_t(endLayer), uint64_t(embedTokens)};
    auto address = [&](const void *p) { signature.push_back(uint64_t(uintptr_t(p))); };
    constexpr int packetWords = BatchGraph::packetWords;
    std::vector<int32_t> packets;
    if (packedDecode) {
        g.decodeUpload.device = device;
        if (count > size_t(INT_MAX / packetWords) || !Qwen4PrepareDecodeGraphWorkspace(
                g.decodeUpload.storage, INT32, {int(count)*packetWords}, device)) return false;
        packets.resize(count * packetWords);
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
        a.rows = draft ? std::max(a.validRows, drafts[i]->state->mtpState->proposals.empty()
            ? Qwen4MtpDraftsPerStep() + 1 : 1) : a.validRows;
        a.previous = draft ? drafts[i]->state->mtpState->key.dims[1] : frames[i]->work->qsaPreviousLength;
        a.width = indexerBudget + indexerCompressRatio - 1;
        address(&state); signature.push_back(a.rows);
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
        bool pagedDecode = !draft && !capture && a.rows == 1 && !indexedDecode &&
            (hasShortContext || graph.decodeMeta.Count(0) == pagedWords) &&
            executionMode == ExecutionMode::Gpu &&
            FastllmCudaFlashInferSupported();
        graph.verification.runtimeCheckpoint = capture ? capture->runtimeCheckpoint : nullptr;
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            auto &key = draft ? drafts[i]->state->mtpState->key : frames[i]->work->pastKeyValues[layer].first;
            auto &value = draft ? drafts[i]->state->mtpState->value : frames[i]->work->pastKeyValues[layer].second;
            if (!draft && IsLinearAttentionLayer(layer)) {
                address(key.cudaData); address(value.cudaData);
                if (graph.verification.runtimeCheckpoint) address(graph.verification.runtimeCheckpoint->linearSecond[layer].cudaData);
                continue;
            }
            if (!PrepareFullAttentionGraphStorage(layer, key, value, state, a.rows, device,
                    &graph.verification, signature, packedDecode ? &pageTables : nullptr)) return false;
            pagedDecode = pagedDecode && Qwen4IsPagedKV(key) && Qwen4IsPagedKV(value) &&
                key.dataType == FLOAT16 && value.dataType == FLOAT16 &&
                key.pageLen == value.pageLen && key.pageLen % indexerCompressRatio == 0 &&
                key.pageIndex == value.pageIndex;
            if (a.previous < indexerBudget && (key.dataType != FLOAT16 || value.dataType != FLOAT16)) return false;
            graph.verification.qsaRawKeys[layer].Resize({a.rows, indexerHeadDim});
            const int capacity = Qwen4AxisCapacity(*state.indexerBlockKeyTensors[layer], 0);
            if (!Qwen4PrepareDecodeGraphWorkspace(graph.qsaScoreWorkspaces[layer], FLOAT32, {a.rows, capacity}, device) ||
                !Qwen4PrepareDecodeGraphWorkspace(graph.qsaSelectedWorkspaces[layer], INT32,
                    {a.rows, indexerBudget / indexerCompressRatio}, device)) return false;
            const int tail = a.previous % indexerCompressRatio;
            // Only completed blocks are copied into the host mirror after
            // replay. An incomplete tail remains in its original device
            // storage, so snapshotting it every token serves no reader.
            if (tail && a.validRows >= indexerCompressRatio - tail) {
                auto &keys = graph.qsaTailKeySnapshots[layer], &positions = graph.qsaTailPositionSnapshots[layer];
                Qwen4PrepareDecodeGraphWorkspace(keys, FLOAT32, {indexerCompressRatio, indexerHeadDim}, device);
                Qwen4PrepareDecodeGraphWorkspace(positions, FLOAT32, {indexerCompressRatio}, device);
                tailDestinations.push_back(keys.cudaData);
                tailSources.push_back(state.indexerTailKeyTensors[layer]->cudaData);
                tailSizes.push_back(size_t(tail) * indexerHeadDim * sizeof(float));
                tailDestinations.push_back(positions.cudaData);
                tailSources.push_back(state.indexerTailPositionTensors[layer]->cudaData);
                tailSizes.push_back(size_t(tail) * sizeof(float));
            }
        }
        if (!draft && pleLayer >= firstLayer && pleLayer < endLayer) {
            // Rollback can select either history buffer. Normalize the active
            // address so accepted prefixes do not invalidate the whole graph.
            if (state.pleConvHistoryIndex == 1 && state.pleConvHistoryTensors[0] && state.pleConvHistoryTensors[1]) {
                auto &dst = *state.pleConvHistoryTensors[0], &src = *state.pleConvHistoryTensors[1];
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(dst.cudaData, src.cudaData, src.GetBytes()),
                    "Qwen batch PLE history staging failed");
                state.pleConvHistoryIndex = 0;
            }
            for (auto &history : state.pleConvHistoryTensors) address(history ? history->cudaData : nullptr);
            signature.push_back(state.pleConvHistoryIndex);
        }
        auto *packet = packedDecode ? packets.data() + i*packetWords : nullptr;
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
        } else if (position.dataDevice == CPU && position.dataType == FLOAT32 &&
            position.cpuData && !position.multiDeviceData &&
            !position.dims.empty() && !position.strides.empty() && position.strides.back() == 1 &&
            position.Count(0) == position.dims.back() && position.Count(0) > 0 && position.Count(0) <= a.rows) {
            // Upload into the stable graph input directly. A transient CUDA
            // tensor followed by D2D adds no ownership or ordering protection.
            if (!Qwen4PrepareDecodeGraphWorkspace(graph.positionIds, FLOAT32, {1, a.rows}, device)) return false;
            std::vector<float> values(a.rows);
            const auto *source = reinterpret_cast<const float*>(position.cpuData);
            const int available = position.Count(0);
            for (int row = 0; row < a.rows; ++row) values[row] = source[std::min(row, available - 1)];
            FastllmCudaCopyFromHostToDevice(graph.positionIds.cudaData, values.data(), values.size() * sizeof(float));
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
        } else {
            if (!Qwen4PrepareDecodeGraphWorkspace(graph.decodeMeta, INT32, {metaWords}, device)) return false;
            if (!graph.pinnedDecodeMeta)
                graph.pinnedDecodeMeta = (int32_t*)FastllmCudaHostMalloc(sizeof(FastllmQwen4PagedDecodeMeta));
            if (!graph.pinnedDecodeMeta) return false;
            meta = graph.pinnedDecodeMeta;
        }
        BatchGraph::FillDecodeMeta(meta, pagedDecode, a.previous, a.validRows, indexerBudget, indexerCompressRatio);
        if (!packedDecode) FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(graph.decodeMeta.cudaData,
            meta, metaWords * sizeof(int32_t));
    }
    if (packedDecode) {
        if (packets != g.stagedNextInputs)
            g.decodeUpload.Upload(g.decodeUpload.storage, packets.data(), packets.size()*sizeof(int32_t));
        g.stagedNextInputs.clear();
    }
    if (!tailDestinations.empty() &&
        !FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
            tailDestinations.data(), tailSources.data(), tailSizes.data(),
            int(tailDestinations.size()))) return false;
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
        return Qwen4PrepareDecodeGraphWorkspace(g.tokenUpload.storage, INT32, {totalRows}, device);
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

void Qwen4ExpModel::FinishBatchGraph(BatchGraph &g, const std::vector<ForwardState*> &frames,
                                    const std::vector<BatchedRequest*> &drafts) {
    const bool draft = !drafts.empty();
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
            if (completed) {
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
            state.geometricCacheGrowthReadyLayers.insert(layer);
            state.indexerTailKeyTensors[layer]->Resize({length % indexerCompressRatio, indexerHeadDim});
            state.indexerTailPositionTensors[layer]->Resize({length % indexerCompressRatio});
            state.indexerBlockKeyTensors[layer]->Resize({length / indexerCompressRatio, indexerHeadDim});
        }
        if (!draft && frames[i]->work->verificationCapture) {
            auto &dst = *frames[i]->work->verificationCapture;
            // A request may leave the shared graph while retaining its last
            // verification capture. Give rollback outputs request ownership.
            auto copy = [](Data &dst, const Data &src) {
                if (dst.cudaDataBorrowed) dst.FreeSpace();
                dst.CopyFrom(src);
            };
            if (pleLayer >= g.firstLayer && pleLayer < g.endLayer) {
                copy(dst.pleInput, graph.verification.pleInput); copy(dst.pleNormalized, graph.verification.pleNormalized);
            }
            for (int layer = g.firstLayer; layer < g.endLayer; ++layer) {
                if (IsLinearAttentionLayer(layer)) {
                    copy(dst.linearConvInputs[layer], graph.verification.linearConvInputs[layer]);
                    copy(dst.linearAlphas[layer], graph.verification.linearAlphas[layer]);
                    copy(dst.linearBetas[layer], graph.verification.linearBetas[layer]);
                    if (graph.verification.linearUpdates[layer].dims.size() == 4)
                        copy(dst.linearUpdates[layer], graph.verification.linearUpdates[layer]);
                    else dst.linearUpdates[layer].Resize({0});
                } else copy(dst.qsaRawKeys[layer], graph.verification.qsaRawKeys[layer]);
            }
        }
    }
}
#endif
