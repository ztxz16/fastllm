#ifdef USE_CUDA
bool Qwen4ExpModel::PrepareBatchGraph(std::shared_ptr<BatchGraph> &owned,
        const std::vector<ForwardState*> &frames, const std::vector<BatchedRequest*> &drafts,
        const std::vector<Data*> &hidden, int firstLayer, int endLayer, const Data *packedHidden,
        bool embedTokens, bool indirectVerify) {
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
        // Batched QSA emits all causally visible positions while they fit in the
        // index budget, including the individual rows of a DFlash verifier.
        if (previous < indexerBudget) {
            if (draft || executionMode != ExecutionMode::Gpu ||
                !qwen4::CanBatchQsa(part, dataType, indexerKvHeads, head_dim)) return false;
            const bool verify = frames[i]->work->verificationCapture != nullptr;
            const bool hasDFlash = dflash != nullptr || (threadTpOwner && threadTpOwner->hasDFlash);
            if (verify ? !hasDFlash : part.dims[1] != 1) return false;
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
    if (g.requests.size() != count) {
        g.Reset(); g.requests.clear(); g.signature.clear();
        g.convSpecOffsets.clear(); g.gdnSpecOffsets.clear(); g.qsaPackOffsets.clear(); g.qsaMaxCaps.clear();
        g.indirectSpecTotalBytes = 0; g.indirectSpecCount = 0;
        for (size_t i = 0; i < count; ++i) g.requests.emplace_back(new BatchGraph::Request);
    }
    g.device = device; g.recorder.device = device;
    g.firstLayer = firstLayer; g.endLayer = endLayer;
    if (g.indirectVerify != indirectVerify) {
        g.Reset(); g.signature.clear(); g.indirectVerify = indirectVerify;
        g.convSpecOffsets.clear(); g.gdnSpecOffsets.clear(); g.qsaPackOffsets.clear(); g.qsaMaxCaps.clear();
        g.indirectSpecTotalBytes = 0; g.indirectSpecCount = 0;
    }
    std::vector<uint64_t> signature{uint64_t(device), uint64_t(count), uint64_t(draft), uint64_t(firstLayer), uint64_t(endLayer), uint64_t(embedTokens), uint64_t(packedVerify), uint64_t(indirectVerify)};
    auto address = [&](const void *p) { signature.push_back(uint64_t(uintptr_t(p))); };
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
        return qwen4::PrepareOutput(workspace, dt, dims, device);
        return Qwen4PrepareDecodeGraphWorkspace(workspace, dt, dims, device);
    };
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
        if (!indirectVerify) address(&state);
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
            executionMode == ExecutionMode::Gpu &&
            FastllmCudaFlashInferSupported();
        graph.verification.runtimeCheckpoint = capture ? capture->runtimeCheckpoint : nullptr;
        const int gdnConvChannels = (num_k_heads * 2 + num_v_heads) * head_k_dim;
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            auto &key = draft ? drafts[i]->state->mtpState->key : frames[i]->work->pastKeyValues[layer].first;
            auto &value = draft ? drafts[i]->state->mtpState->value : frames[i]->work->pastKeyValues[layer].second;
            if (!draft && IsLinearAttentionLayer(layer)) {
                if (indirectVerify) {
                    if (capture != nullptr) {
                        if (!graph.verification.runtimeCheckpoint ||
                            layer >= int(graph.verification.runtimeCheckpoint->linearSecond.size())) return false;
                        if (!prepareGraphWs(graph.verification.linearConvInputs[layer], FLOAT16, {1, a.rows, gdnConvChannels}) ||
                            !prepareGraphWs(graph.verification.linearAlphas[layer], dataType, {1, a.rows, num_v_heads}) ||
                            !prepareGraphWs(graph.verification.linearBetas[layer], dataType, {1, a.rows, num_v_heads}) ||
                            !prepareGraphWs(graph.verification.linearUpdates[layer], FLOAT32,
                                {1, a.rows, num_v_heads, head_k_dim + head_v_dim + 1})) return false;
                    }
                } else {
                    address(key.cudaData); address(value.cudaData);
                    if (graph.verification.runtimeCheckpoint) address(graph.verification.runtimeCheckpoint->linearSecond[layer].cudaData);
                }
                continue;
            }
            std::vector<uint64_t> discardSig;
            auto &layerSig = indirectVerify ? discardSig : signature;
            if (!PrepareFullAttentionGraphStorage(layer, key, value, state, a.rows, device,
                    &graph.verification, layerSig, packedDecode ? &pageTables : nullptr)) return false;
            const bool supportedKV = (key.dataType == FLOAT16 || key.dataType == FP8_E4M3) &&
                value.dataType == key.dataType;
            pagedDecode = pagedDecode && supportedKV && Qwen4IsPagedKV(key) && Qwen4IsPagedKV(value) &&
                key.pageLen == value.pageLen && key.pageLen % indexerCompressRatio == 0 &&
                key.pageIndex == value.pageIndex;
            if (a.previous < indexerBudget && !supportedKV) return false;
            graph.verification.qsaRawKeys[layer].Resize({a.rows, indexerHeadDim});
            const int capacity = Qwen4AxisCapacity(*state.indexerBlockKeyTensors[layer], 0);
            if (!prepareGraphWs(graph.qsaScoreWorkspaces[layer], FLOAT32, {a.rows, capacity}) ||
                !prepareGraphWs(graph.qsaSelectedWorkspaces[layer], INT32,
                    {a.rows, indexerBudget / indexerCompressRatio})) return false;
            const int tail = a.previous % indexerCompressRatio;
            // Only completed blocks are copied into the host mirror after
            // replay. An incomplete tail remains in its original device
            // storage, so snapshotting it every token serves no reader.
            if (tail && a.validRows >= indexerCompressRatio - tail) {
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
                    if (!prepareGraphWs(a.pleConvHistoryIn, FLOAT32, histDims) ||
                        !prepareGraphWs(a.pleConvHistoryOut, FLOAT32, histDims)) return false;
                    tailDestinations.push_back(a.pleConvHistoryIn.cudaData);
                    tailSources.push_back(state.pleConvHistoryTensors[state.pleConvHistoryIndex]->cudaData);
                    tailSizes.push_back(a.pleConvHistoryIn.GetBytes());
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
    if (indirectVerify) {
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
                    g.gdnSpecOffsets[layer] = off; off += gdnBytes;
                } else {
                    g.qsaPackOffsets[layer] = off; off += qsaBytes;
                }
            }
            g.indirectSpecTotalBytes = off;
            g.indirectSpecCount = count;
            g.indirectSpecIsDecode = isDecodeIndirect;
        }
        g.indirectSpecUpload.device = device;
        if (!Qwen4PrepareDecodeGraphWorkspace(g.indirectSpecUpload.storage, INT8,
                {int(g.indirectSpecTotalBytes)}, device)) return false;

        auto &curFp = g.indirectSpecScratchFp;
        curFp.clear();
        curFp.push_back(uint64_t(count));
        curFp.push_back(uint64_t(isDecodeIndirect));
        curFp.push_back(uint64_t(device));
        curFp.push_back(uint64_t(firstLayer));
        curFp.push_back(uint64_t(endLayer));
        curFp.push_back(uint64_t(totalVerifyRows));
        curFp.push_back(uint64_t(g.indirectSpecTotalBytes));
        curFp.push_back(uint64_t(uintptr_t(g.indirectSpecUpload.storage.cudaData)));
        bool fpValid = (g.indirectSpecUpload.storage.cudaData != nullptr);
        for (int layer = firstLayer; layer < endLayer && fpValid; ++layer) {
            if (IsLinearAttentionLayer(layer)) {
                for (size_t i = 0; i < count; ++i) {
                    auto &a = *g.requests[i];
                    auto &kv = frames[i]->work->pastKeyValues[layer];
                    curFp.push_back(uint64_t(a.rows));
                    curFp.push_back(uint64_t(reqStarts[i]));
                    curFp.push_back(uint64_t(uintptr_t(kv.first.cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(kv.second.cudaData)));
                    if (!isDecodeIndirect) {
                        curFp.push_back(uint64_t(uintptr_t(a.attention.verification.linearConvInputs[layer].cudaData)));
                        curFp.push_back(uint64_t(uintptr_t(a.attention.verification.runtimeCheckpoint->linearSecond[layer].cudaData)));
                        curFp.push_back(uint64_t(uintptr_t(a.attention.verification.linearUpdates[layer].cudaData)));
                        curFp.push_back(uint64_t(uintptr_t(a.attention.verification.linearAlphas[layer].cudaData)));
                        curFp.push_back(uint64_t(uintptr_t(a.attention.verification.linearBetas[layer].cudaData)));
                    }
                }
            } else {
                for (size_t i = 0; i < count; ++i) {
                    auto &a = *g.requests[i];
                    auto &state = *frames[i]->work->requestState;
                    auto &kv = frames[i]->work->pastKeyValues[layer];
                    const Data *blocks = state.indexerBlockKeyTensors[layer].get();
                    const Data *tailKeys = state.indexerTailKeyTensors[layer].get();
                    const Data *tailPositions = state.indexerTailPositionTensors[layer].get();
                    if (!blocks || blocks->dims.size() != 2 || !tailKeys || !tailPositions ||
                        kv.first.dims.size() != 3 || kv.first.strides.empty() || kv.second.strides.empty()) {
                        fpValid = false;
                        break;
                    }
                    const int cap = blocks->expansionDims.size() == 2 ? blocks->expansionDims[0] : blocks->dims[0];
                    if (cap < (int64_t(kv.first.dims[1]) + a.rows) / indexerCompressRatio) {
                        fpValid = false;
                        break;
                    }
                    curFp.push_back(uint64_t(a.rows));
                    curFp.push_back(uint64_t(reqStarts[i]));
                    curFp.push_back(uint64_t(uintptr_t(kv.first.cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(kv.second.cudaData)));
                    curFp.push_back((uint64_t(kv.first.isPagedKVCache) << 32) | (uint64_t(kv.first.pageLen) << 8) | uint64_t(kv.first.dataType));
                    curFp.push_back(uint64_t(uintptr_t(kv.first.pagedKVCacheData ? kv.first.pagedKVCacheData->cudaData : nullptr)));
                    curFp.push_back(uint64_t(uintptr_t(kv.second.pagedKVCacheData ? kv.second.pagedKVCacheData->cudaData : nullptr)));
                    curFp.push_back(uint64_t(kv.first.strides[0]));
                    curFp.push_back(uint64_t(kv.second.strides[0]));
                    curFp.push_back(uint64_t(uintptr_t(tailKeys->cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(tailPositions->cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(blocks->cudaData)));
                    curFp.push_back((uint64_t(blocks->isFake) << 33) |
                                    (uint64_t(blocks->isPagedKVCache) << 32) | uint64_t(blocks->pageLen));
                    curFp.push_back(uint64_t(uintptr_t((blocks->pagedKVCacheData && blocks->pagedKVCacheData->auxiliaryPages)
                        ? blocks->pagedKVCacheData->auxiliaryPages->cudaData : nullptr)));
                    curFp.push_back(uint64_t(cap));
                    curFp.push_back(uint64_t(uintptr_t(a.attention.positionIds.cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(a.attention.decodeMeta.cudaData)));
                    curFp.push_back(uint64_t(a.attention.decodeMeta.Count(0)));
                    curFp.push_back(uint64_t(uintptr_t(a.attention.qsaScoreWorkspaces[layer].cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(a.attention.qsaSelectedWorkspaces[layer].cudaData)));
                    curFp.push_back(uint64_t(uintptr_t(a.attention.verification.qsaRawKeys[layer].cudaData)));
                }
            }
        }
        const bool indirectSpecCacheHit = fpValid && !g.indirectSpecFingerprint.empty() &&
            curFp == g.indirectSpecFingerprint;
        if (!indirectSpecCacheHit) {
            g.indirectSpecUpload.ReserveHost(g.indirectSpecTotalBytes);
            uint8_t *hostBase = static_cast<uint8_t *>(g.indirectSpecUpload.host);
            const int gdnConvChannels = (num_k_heads * 2 + num_v_heads) * head_k_dim;
            const qwen4::GdnHeads gdnHeads{num_k_heads, num_v_heads, head_k_dim, head_v_dim};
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
                            auto &kv = frames[i]->work->pastKeyValues[layer];
                            convRows.push_back({&kv.first, &a.attention.verification.linearConvInputs[layer],
                                                reqStarts[i], a.rows});
                            gdnRows.push_back({&kv.second,
                                               &a.attention.verification.runtimeCheckpoint->linearSecond[layer],
                                               &a.attention.verification.linearUpdates[layer],
                                               &a.attention.verification.linearAlphas[layer],
                                               &a.attention.verification.linearBetas[layer],
                                               reqStarts[i], a.rows});
                        }
                        if (!qwen4::FillBatchConv1DSpec(hostBase + g.convSpecOffsets[layer],
                                convRows, totalVerifyRows, gdnConvChannels, device) ||
                            !qwen4::FillBatchGdnSeqSpec(hostBase + g.gdnSpecOffsets[layer],
                                gdnRows, totalVerifyRows, gdnHeads, dataType, device)) return false;
                    }
                } else {
                    std::vector<FastllmCudaQwen4QSARequest> qsaReqs;
                    qsaReqs.reserve(count);
                    for (size_t i = 0; i < count; ++i) {
                        auto &a = *g.requests[i];
                        auto &state = *frames[i]->work->requestState;
                        auto &kv = frames[i]->work->pastKeyValues[layer];
                        qsaReqs.push_back({
                            &kv.first, &kv.second,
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
                    if (!qwen4::FillBatchQsaPack(hostBase + g.qsaPackOffsets[layer], qsaReqs,
                            num_key_value_heads, head_dim, indexerHeadDim, indexerCompressRatio, indexerBudget,
                            device, maxCap, cacheLayouts, maxPageLen, allowTC)) return false;
                    g.qsaMaxCaps[layer] = maxCap;
                    g.cachedQsaCacheLayouts[layer] = cacheLayouts;
                    g.cachedQsaMaxPageLens[layer] = maxPageLen;
                    g.cachedQsaAllowTC[layer] = allowTC ? 1 : 0;
                }
            }
            g.indirectSpecUpload.Submit(g.indirectSpecUpload.storage, g.indirectSpecTotalBytes);
            if (fpValid) g.indirectSpecFingerprint = curFp;
            else g.indirectSpecFingerprint.clear();
        }
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            if (!IsLinearAttentionLayer(layer)) {
                signature.push_back(uint64_t(g.qsaMaxCaps[layer]));
                signature.push_back(uint64_t(g.cachedQsaCacheLayouts[layer]));
                signature.push_back(uint64_t(g.cachedQsaMaxPageLens[layer]));
                signature.push_back(uint64_t(g.cachedQsaAllowTC[layer]));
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
    if (!g.activeTransfers.empty()) {
        g.activeTransfers.erase(
            std::remove_if(g.activeTransfers.begin(), g.activeTransfers.end(),
                [](const auto &w) { return w.expired(); }),
            g.activeTransfers.end());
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
            }
        }
        if (!pleDests.empty()) {
            AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                pleDests.data(), pleSrcs.data(), pleSizes.data(), int(pleDests.size())),
                "Qwen indirect PLE history commit failed");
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
            if (completed && !Qwen4IsPagedIndex(*state.indexerBlockKeyTensors[layer])) {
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
            // verification capture. Register transfer handles so Reset/dtor waits
            // before releasing graph.verification buffers.
            if (frames.size() > 1 && frames[i]->work->requestState &&
                frames[i]->work->requestState->mtpState &&
                frames[i]->work->requestState->mtpState->targetCheckpoint.transfer) {
                g.activeTransfers.push_back(frames[i]->work->requestState->mtpState->targetCheckpoint.transfer);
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
