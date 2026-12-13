} // namespace fastllm
#if defined(USE_CUDA) && !defined(USE_ROCM)
extern "C" int cudaPeekAtLastError(void);
bool FastllmCudaQwen4GdnPackedProj(
        const void *inputHalf,
        const fastllm::Data &qkvWeight, const fastllm::Data &zWeight,
        const fastllm::Data &betaWeight, const fastllm::Data &alphaWeight,
        void *packedOutHalf, int rows, int width);
bool FastllmCudaCausalDepthwiseConv1DPrefillHalfStrided(
        const void *inputHalf, int inRowStride,
        const fastllm::Data &weight, fastllm::Data &state, fastllm::Data &output,
        int sequence, int channels, bool initializeState);
bool FastllmCudaGatedDeltaRuleSequenceHalfStrided(
        const fastllm::Data &qkv, const void *alphaHalf, const void *betaHalf, int gateRowStride,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, float recurrentEps);
bool FastllmCudaQwen4GdnOutputGateExactHalfStridedInPlace(
        void *coreHalfInOut, const fastllm::Data &normWeight,
        const void *zHalfBase, int zRowStride,
        int sequence, int valueHeads, float eps);
#endif
namespace fastllm {

int Qwen4ExpModel::GetPackedPrefillMaxBatch() const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (threadTpRank >= 0 || !threadTpState || threadTpState->AttnWidth() != 4 ||
        threadTpState->splitPlane5 || threadTpState->hybrid.hostMoe || threadTpState->hasDFlash ||
        executionMode != ExecutionMode::Gpu || dataType != DataType::FLOAT16 ||
        GetKVCacheInCPU() || kvMemConfig.enabled || maxBatch <= 1 ||
        FastllmCudaRuntimeArch() != 75) {
        return 0;
    }
    const char *env = std::getenv("FASTLLM_QWEN4_PACKED_PREFILL_MAX_BATCH");
    int v = 4;
    if (env && *env) {
        v = std::atoi(env);
    }
    if (v <= 1) return 0;
    return std::min(std::min(v, 8), std::max(1, maxBatch));
#else
    return 0;
#endif
}

int Qwen4ExpModel::GetPackedPrefillMaxTokens() const {
    if (GetPackedPrefillMaxBatch() <= 1) return 0;
    const char *env = std::getenv("FASTLLM_QWEN4_PACKED_PREFILL_MAX_TOKENS");
    int v = 3072;
    if (env && *env) {
        v = std::atoi(env);
    }
    return std::clamp(v, 256, 8192);
}

int Qwen4ExpModel::GetPackedPrefillWaitMs() const {
    if (GetPackedPrefillMaxBatch() <= 1) return 0;
    const char *env = std::getenv("FASTLLM_QWEN4_PACKED_PREFILL_WAIT_MS");
    int v = 120;
    if (env && *env) {
        v = std::atoi(env);
    }
    return std::clamp(v, 0, 2000);
}

int Qwen4ExpModel::GetPackedPrefillMinDecode() const {
    const char *env = std::getenv("FASTLLM_QWEN4_PACKED_PREFILL_MIN_DECODE");
    int v = 4;
    if (env && *env) {
        v = std::atoi(env);
    }
    return std::clamp(v, 1, 64);
}

bool Qwen4ExpModel::TryForwardPackedPrefill(
        const std::vector<ResponseContext *> &contexts,
        const Data &inputIds,
        const std::vector<Data *> &attentionMasks,
        const std::vector<Data *> &positionIds,
        const std::vector<int> &seqLens,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens,
        std::vector<std::vector<float> *> *logits,
        std::vector<int> &outTokens) {
#if !defined(USE_CUDA) || defined(USE_ROCM)
    (void)contexts; (void)inputIds; (void)attentionMasks; (void)positionIds;
    (void)seqLens; (void)generationConfigs; (void)lastTokens; (void)logits; (void)outTokens;
    return false;
#else
    const int B = int(contexts.size());
    const int maxPackedB = GetPackedPrefillMaxBatch();
    const int maxPackedT = GetPackedPrefillMaxTokens();
    if (B < 2 || B > maxPackedB || maxPackedT <= 0 ||
        int(seqLens.size()) != B || int(positionIds.size()) != B ||
        int(attentionMasks.size()) != B || int(generationConfigs.size()) != B ||
        autoWarmupRunning.load() || Qwen4TensorDumpDirectory() != nullptr) {
        return false;
    }
    if (!threadTpState || threadTpState->AttnWidth() != 4 ||
        threadTpState->splitPlane5 || threadTpState->hybrid.hostMoe || threadTpState->hasDFlash ||
        this->hcCount != 4 || (this->embed_dim & 7) != 0 || this->qsaLayerSplitTp4 ||
        this->head_k_dim != 128 || this->head_v_dim != 128 || this->linearConvKernel != 4) {
        return false;
    }
    if (inputIds.dataDevice != DataDevice::CPU || inputIds.dataType != DataType::FLOAT32 ||
        !inputIds.cpuData || inputIds.dims.size() != 2 || inputIds.dims[0] != 1) {
        return false;
    }

    auto &tp = *threadTpState;
    PrepareThreadTp();
    auto &embOwner = *tp.ranks.front();
    Data &embW0 = embOwner.weight[languagePrefix + "embed_tokens.weight"];
    if (!embW0.isFake || embW0.lockInCPU || embW0.dataDevice != DataDevice::CUDA ||
        embW0.dataType != DataType::BFLOAT16) {
        return false;
    }

    const int chunkCap = GetChunkedPrefillSize() > 0 ? GetChunkedPrefillSize() : maxPackedT;
    const int minContextTokens = []() -> int {
        const char *value = std::getenv("FASTLLM_PREFIX_CACHE_MIN_CONTEXT_TOKENS");
        if (!value || !*value) return 0;
        char *end = nullptr;
        long parsed = std::strtol(value, &end, 10);
        if (end == value || *end) return 0;
        return int(std::max(0L, std::min(long(std::numeric_limits<int>::max()), parsed)));
    }();
    int totalRows = 0;
    std::vector<int> offsets(B, 0);
    std::set<const void *> uniqueCaches;
    for (int i = 0; i < B; ++i) {
        ResponseContext *ctx = contexts[i];
        const int L = seqLens[i];
        if (!ctx || L < 128 || L > chunkCap || ctx->cacheLen != 0 || ctx->replayingKV ||
            ctx->pastKeyValues.size() < size_t(block_cnt) ||
            !positionIds[i] || generationConfigs[i].output_logits ||
            generationConfigs[i].prefill_chunk_remaining > 0) {
            return false;
        }
        if (PrefixCacheEnabled() && (minContextTokens <= 0 || L >= minContextTokens)) {
            return false;
        }
        if (attentionMasks[i] != nullptr && !attentionMasks[i]->dims.empty() &&
            !Qwen4IsContiguousCausalMask(*attentionMasks[i], 0, L)) {
            return false;
        }
        if (!uniqueCaches.insert(&ctx->pastKeyValues.front().first).second) {
            return false;
        }
        if (!ctx->multimodalInput.empty()) {
            auto vf = ctx->multimodalInput.find("video_frames");
            if (vf != ctx->multimodalInput.end() && !vf->second.empty()) return false;
            auto ve = ctx->multimodalInput.find("video_embeds");
            if (ve != ctx->multimodalInput.end() && !ve->second.empty()) return false;
            auto imgF = ctx->multimodalInput.find("image_frames");
            if (imgF == ctx->multimodalInput.end() || imgF->second.empty()) return false;
        }
        offsets[i] = totalRows;
        totalRows += L;
    }
    if (totalRows != inputIds.dims[1] || totalRows > maxPackedT) {
        return false;
    }

    // Verify all 30 GDN layers support packed FP8 projection on rank 0 (same on all 4 ranks).
    for (int layer = 0; layer < block_cnt; ++layer) {
        if (!IsLinearAttentionLayer(layer)) continue;
        const std::string lin = languagePrefix + "layers." + std::to_string(layer) + ".linear_attn.";
        const auto &r0w = tp.ranks[0]->weight.weight;
        auto itQkv = r0w.find(lin + "in_proj_qkv.weight");
        auto itZ = r0w.find(lin + "in_proj_z.weight");
        auto itB = r0w.find(lin + "in_proj_b.weight");
        auto itA = r0w.find(lin + "in_proj_a.weight");
        if (itQkv == r0w.end() || itZ == r0w.end() ||
            itB == r0w.end() || itA == r0w.end() ||
            itQkv->second.dataType != DataType::FP8_E4M3_BLOCK_128 ||
            itZ->second.dataType != DataType::FP8_E4M3_BLOCK_128 ||
            itB->second.dataType != DataType::FLOAT16 ||
            itA->second.dataType != DataType::FLOAT16) {
            return false;
        }
    }

    // Build per-request host IDs, multimodal visual patches, and 1D/3D positions.
    struct PackedReqMeta {
        ResponseContext *ctx = nullptr;
        const Data *key = nullptr;
        int len = 0;
        int offset = 0;
        bool hasMedia = false;
        int mediaEnd = 0;
        float mropeDelta = 0.0f;
        std::string prefixSessionKey;
        std::vector<ResponseContext::PrefixImage> prefixImages;
        std::vector<int> hostTokens;
        Data idsCpu;
        Data posCpu;
        GenerationConfig cfg;
        ThreadTpState::RequestCache *entry = nullptr;
        bool resetRequest = false;
    };
    std::vector<PackedReqMeta> reqs(B);
    Qwen4VisualPatch packedPatch;
    packedPatch.hiddenSize = this->embed_dim;

    const float *allIdsF = reinterpret_cast<const float *>(inputIds.cpuData);
    for (int i = 0; i < B; ++i) {
        auto &rm = reqs[i];
        rm.ctx = contexts[i];
        rm.key = &rm.ctx->pastKeyValues.front().first;
        rm.len = seqLens[i];
        rm.offset = offsets[i];
        rm.cfg = generationConfigs[i];
        rm.cfg.causalServingCache = true;
        rm.cfg.input_token_length = std::max(rm.len, rm.cfg.input_token_length);

        rm.idsCpu = Data(DataType::FLOAT32, {1, rm.len});
        rm.idsCpu.Allocate(false);
        std::memcpy(rm.idsCpu.cpuData, allIdsF + rm.offset, size_t(rm.len) * sizeof(float));
        rm.hostTokens.resize(rm.len);
        for (int s = 0; s < rm.len; ++s) {
            rm.hostTokens[s] = int(allIdsF[rm.offset + s] + 0.01f);
        }

        if (!rm.ctx->multimodalInput.empty()) {
            rm.hasMedia = true;
            auto &mutableInputs = rm.ctx->multimodalInput;
            auto imageFrames = mutableInputs.find("image_frames");
            auto imageGrid = mutableInputs.find("image_grid_thw");
            auto keys = mutableInputs.find("image_cache_keys");
            Data imageFeatures;
            std::vector<std::vector<int>> imageGrids, videoGrids;
            EncodeVisualItems(
                imageFrames->second,
                (imageGrid != mutableInputs.end() && !imageGrid->second.empty()) ? imageGrid->second[0] : nullptr,
                false, imageFeatures, imageGrids,
                (keys != mutableInputs.end() && keys->second.size() == 1) ? keys->second[0] : nullptr, 0);

            Data computedTypes, computedPositions, computedDelta;
            BuildMultimodalPositionData(rm.idsCpu, imageGrids, videoGrids,
                                        computedTypes, computedPositions, computedDelta);
            auto publish = [&](const char *name, Data &value) {
                auto &slot = mutableInputs[name];
                if (slot.empty()) slot.push_back(new Data());
                slot[0]->CopyFrom(value);
            };
            publish("mm_token_type_ids", computedTypes);
            publish("mrope_position_ids", computedPositions);
            publish("mrope_position_delta", computedDelta);

            if (computedDelta.dataDevice == DataDevice::CPU && computedDelta.dataType == DataType::FLOAT32 &&
                computedDelta.cpuData && computedDelta.Count(0) >= 1) {
                rm.mropeDelta = reinterpret_cast<const float *>(computedDelta.cpuData)[0];
            }
            computedTypes.ToDevice(DataDevice::CPU);
            ToDataTypeForceCPU(computedTypes, DataType::FLOAT32);
            const float *tags = reinterpret_cast<const float *>(computedTypes.cpuData);
            int imgTokenCount = 0;
            for (int t = 0; t < rm.len; ++t) {
                if (tags[t] != 0.0f) rm.mediaEnd = t + 1;
                if (tags[t] == 1.0f) ++imgTokenCount;
            }
            if (imgTokenCount > 0) {
                Data imgCpu(imageFeatures);
                imgCpu.ToDevice(DataDevice::CPU);
                ToDataTypeForceCPU(imgCpu, DataType::FLOAT32);
                const int imgRows = (imgCpu.dims.size() >= 2) ? imgCpu.dims[imgCpu.dims.size() - 2] : 0;
                AssertInFastLLM(imgRows == imgTokenCount && imgCpu.dims.back() == this->embed_dim && imgCpu.cpuData != nullptr,
                                "Qwen4 packed prefill image feature count mismatch.");
                const float *imgPtr = reinterpret_cast<const float *>(imgCpu.cpuData);
                const size_t baseFloats = packedPatch.visualFp32.size();
                packedPatch.visualFp32.resize(baseFloats + size_t(imgTokenCount) * this->embed_dim);
                int curImg = 0;
                for (int t = 0; t < rm.len; ++t) {
                    if (tags[t] == 1.0f) {
                        packedPatch.tokenOffsets.push_back(rm.offset + t);
                        std::memcpy(packedPatch.visualFp32.data() + baseFloats + size_t(curImg) * this->embed_dim,
                                    imgPtr + size_t(curImg) * this->embed_dim,
                                    size_t(this->embed_dim) * sizeof(float));
                        ++curImg;
                    }
                }
            }
            rm.posCpu.CopyFrom(computedPositions);
            rm.posCpu.ToDevice(DataDevice::CPU);
            ToDataTypeForceCPU(rm.posCpu, DataType::FLOAT32);
            {
                std::lock_guard<std::mutex> lock(stateMutex);
                auto &st = requestStates[rm.key];
                st.hasMultimodalInput = true;
                st.mediaEnd = rm.mediaEnd;
                st.mropePositionDelta = rm.mropeDelta;
                rm.prefixSessionKey = st.prefixSessionKey;
                rm.prefixImages = st.prefixImages;
            }
        } else {
            rm.posCpu.CopyFrom(*positionIds[i]);
            rm.posCpu.ToDevice(DataDevice::CPU);
            ToDataTypeForceCPU(rm.posCpu, DataType::FLOAT32);
            {
                std::lock_guard<std::mutex> lock(stateMutex);
                auto it = requestStates.find(rm.key);
                if (it != requestStates.end()) {
                    rm.prefixSessionKey = it->second.prefixSessionKey;
                }
            }
        }
    }

    const bool allowMmMtp = Qwen4MmMtpEnabled() && Qwen4MtpDraftsPerStep() > 0;
    std::lock_guard<std::mutex> guard(tp.forwardMutex);
    tp.FlushPendingDFlashFromHost();
    for (int i = 0; i < B; ++i) {
        auto &rm = reqs[i];
        auto &entry = tp.caches[rm.key];
        if (!entry) {
            tp.ReleaseCache(nullptr, tp.idleCache);
            entry = std::make_unique<ThreadTpState::RequestCache>();
            entry->ownsRankZero = false;
            entry->reuseMtpGraphs = false;
            entry->ranks.resize(tp.devices.size());
            for (size_t r = 1; r < tp.devices.size(); ++r) {
                entry->ranks[r].resize(block_cnt);
            }
        }
        rm.entry = entry.get();
        rm.resetRequest = false;
    }

    std::vector<int> sharedSampledTokens(B, -1);
    outTokens.assign(B, -1);
    try {
        tp.RunRanks([&](int r) {
            Qwen4ExpModel &rankModel = *tp.ranks[r];
            const int dev = tp.devices[r];
            FastllmCudaSetDevice(dev);
            rankModel.autoWarmupRunning.store(false);

            std::vector<std::vector<std::pair<Data, Data>> *> rankCaches(B, nullptr);
            std::vector<RequestState *> rankStates(B, nullptr);
            std::vector<Data> rankIdsCpu(B), rankPosCpu(B);
            for (int i = 0; i < B; ++i) {
                rankIdsCpu[i].CopyFrom(reqs[i].idsCpu);
                rankPosCpu[i].CopyFrom(reqs[i].posCpu);
                auto &rm = reqs[i];
                auto &cache = (r == 0 && !rm.entry->ownsRankZero) ? rm.ctx->pastKeyValues : rm.entry->ranks[r];
                rankCaches[i] = &cache;
                auto &state = rankModel.requestStates[&cache.front().first];
                state.causalServingCache = true;
                state.prefixSessionKey = rm.prefixSessionKey;
                if (rm.hasMedia) {
                    state.hasMultimodalInput = true;
                    state.mediaEnd = rm.mediaEnd;
                    state.mropePositionDelta = rm.mropeDelta;
                    if (!rm.prefixImages.empty()) state.prefixImages = rm.prefixImages;
                    if (!allowMmMtp) {
                        state.mtpDisabled = true;
                        state.mtpState.reset();
                    } else {
                        state.mtpDisabled = false;
                    }
                }
                if (Qwen4MtpDraftsPerStep() > 0 && !state.mtpDisabled) {
                    if (!state.mtpState) {
                        state.mtpState = std::make_shared<MtpRuntimeState>();
                    }
                    state.mtpState->attentionState.causalServingCache = true;
                    state.mtpState->attentionState.hasMultimodalInput = state.hasMultimodalInput;
                    state.mtpState->attentionState.scalarMediaDecode = state.scalarMediaDecode;
                    state.mtpState->proposals.clear();
                    state.mtpState->targetCheckpointPrepared = false;
                }
                rankModel.AcquireServingCache(cache, state, rm.len, nullptr);
                rankStates[i] = &state;
            }

            // 1. Packed BF16 Embedding + VisualPatch scatter + NCCL broadcast -> hiddenA [1, totalRows, 4*embed_dim] FP32
            Data hiddenA, hiddenB;
            {
                Data embBf16;
                if (r == 0) {
                    auto &embW = rankModel.weight[languagePrefix + "embed_tokens.weight"];
                    AssertInFastLLM(FastllmCudaQwen4GatherBf16Embed(inputIds, embW, embBf16),
                                    "Qwen4 packed prefill BF16 embedding gather failed.");
                    if (!packedPatch.tokenOffsets.empty()) {
                        AssertInFastLLM(FastllmCudaQwen4ScatterVisualFp32ToBf16(
                            embBf16, packedPatch.tokenOffsets.data(), packedPatch.visualFp32.data(),
                            int(packedPatch.tokenOffsets.size()), packedPatch.hiddenSize),
                            "Qwen4 packed prefill visual feature scatter failed.");
                    }
                } else {
                    embBf16.dataType = DataType::BFLOAT16;
                    embBf16.UpdateUnitSize();
                    embBf16.Resize({1, totalRows, this->embed_dim});
                    embBf16.ToDevice(DataDevice::CUDA, {dev}, false);
                    embBf16.Allocate(false);
                }
                FastllmNcclBroadcast(embBf16.cudaData, int(embBf16.Count(0)), DataType::FLOAT16,
                                     tp.devices.front(), dev);
                AssertInFastLLM(FastllmCudaQwen4Bf16ToFp32Repeat4(embBf16, hiddenA),
                                "Qwen4 packed prefill BF16->FP32 repeat4 failed.");
                hiddenA.Reshape({1, totalRows, this->hcCount * this->embed_dim});
            }

            auto makeRowSlice = [&](Data &view, const Data &src, int rowOff, int rowLen) {
                const int cols = src.dims.back();
                view.FakeFrom(src, size_t(rowOff) * size_t(cols) * src.unitSize);
                view.Resize({1, rowLen, cols});
            };


            // 2. 40-layer Packed Transformer Loop (isolated per-request PLE/GDN-state/QSA-attn; packed GEMMs + 40-layer MoE + AllReduce!)
            Data carriedAttnIn, carriedAttnInj;
            bool hasCarried = false;
            const Data emptyMask;

            for (int layer = 0; layer < block_cnt; ++layer) {
                Data attnInput, attnInjection, attnOutput;
                Data mlpInput, mlpInjection, mlpOutput;
                if (layer == this->pleLayer) {
                    hasCarried = false;
                    for (int i = 0; i < B; ++i) {
                        Data hSlice, pleOut;
                        makeRowSlice(hSlice, hiddenA, reqs[i].offset, reqs[i].len);
                        rankModel.RunThreadTpPLE(hSlice, rankIdsCpu[i], *rankStates[i], pleOut,
                                                 &reqs[i].hostTokens, nullptr, true);
                        AddTo(hSlice, pleOut);
                    }
                }

                const std::string layerPrefix = languagePrefix + "layers." + std::to_string(layer) + ".";
                const std::string attnHcPrefix = layerPrefix + "attn_hyper_connection.";
                const std::string mlpHcPrefix = layerPrefix + "mlp_hyper_connection.";

                if (hasCarried) {
                    std::swap(attnInput, carriedAttnIn);
                    std::swap(attnInjection, carriedAttnInj);
                    carriedAttnIn = Data();
                    carriedAttnInj = Data();
                    hasCarried = false;
                } else {
                    rankModel.HyperRead(hiddenA, attnHcPrefix, attnInput, &attnInjection,
                                        nullptr, nullptr, nullptr, DataType::FLOAT16);
                }

                if (rankModel.IsLinearAttentionLayer(layer)) {
                    const std::string lin = layerPrefix + "linear_attn.";
                    Data &qkvW = rankModel.weight[lin + "in_proj_qkv.weight"];
                    Data &zW = rankModel.weight[lin + "in_proj_z.weight"];
                    Data &bW = rankModel.weight[lin + "in_proj_b.weight"];
                    Data &aW = rankModel.weight[lin + "in_proj_a.weight"];
                    Data &convW = rankModel.weight[lin + "conv1d.weight"];
                    Data &aLogW = rankModel.weight[lin + "A_log"];
                    Data &dtBiasW = rankModel.weight[lin + "dt_bias"];
                    Data &normW = rankModel.weight[lin + "norm.weight"];
                    const int qkvCols = (2 * rankModel.num_k_heads + rankModel.num_v_heads) * 128;
                    const int zCols = rankModel.num_v_heads * 128;
                    const int bCols = rankModel.num_v_heads;
                    const int aCols = rankModel.num_v_heads;
                    const int totalCols = qkvCols + zCols + bCols + aCols;
                    Data packed, core;
                    const bool okPackBuf = qwen4::PrepareOutput(packed, DataType::FLOAT16, {1, totalRows, totalCols}, dev);
                    const bool okProj = okPackBuf && ::FastllmCudaQwen4GdnPackedProj(
                        attnInput.cudaData, qkvW, zW, bW, aW, packed.cudaData, totalRows, this->embed_dim);
                    const bool okCoreBuf = okProj && qwen4::PrepareOutput(core, DataType::FLOAT16, {1, totalRows, zCols}, dev);
                    if (!okCoreBuf) {
                        int ce = ::cudaPeekAtLastError();
                        fprintf(stderr, "[PackedPrefillDiag] GDN PROJ FAIL r=%d dev=%d curDev=%d layer=%d okPack=%d okProj=%d okCore=%d ce=%d totalRows=%d totalCols=%d inDt=%d inDev=%d qkvDt=%d qkvDev=%d qkvDims=%dx%d\n",
                                r, dev, FastllmCudaGetDevice(), layer, int(okPackBuf), int(okProj), int(okCoreBuf), ce,
                                totalRows, totalCols, int(attnInput.dataType), int(attnInput.dataDevice),
                                int(qkvW.dataType), int(qkvW.dataDevice),
                                qkvW.dims.size()>0?qkvW.dims[0]:-1, qkvW.dims.size()>1?qkvW.dims[1]:-1);
                        fflush(stderr);
                    }
                    AssertInFastLLM(okCoreBuf, "Qwen4 packed prefill GDN projection failed.");
                    attnInput.FreeSpace();

                    const uint16_t *packedBase = static_cast<const uint16_t *>(packed.cudaData);
                    for (int i = 0; i < B; ++i) {
                        const int off = reqs[i].offset;
                        const int L = reqs[i].len;
                        Data &pastConv = (*rankCaches[i])[layer].first;
                        Data &pastRecurrent = (*rankCaches[i])[layer].second;
                        pastConv.isKVCache = true;
                        pastConv.isLinearAttention = true;
                        bool initConv = false;
                        if (pastConv.dims.empty()) {
                            pastConv.dataType = DataType::FLOAT32;
                            pastConv.UpdateUnitSize();
                            pastConv.Resize({1, qkvCols, 4});
                            pastConv.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                            pastConv.Allocate(false);
                            initConv = true;
                        } else if (pastConv.dataDevice != DataDevice::CUDA || pastConv.dataDeviceIds != std::vector<int>{dev}) {
                            pastConv.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                        }
                        Data convOut;
                        AssertInFastLLM(
                            qwen4::PrepareOutput(convOut, DataType::FLOAT16, {1, L, qkvCols}, dev) &&
                            ::FastllmCudaCausalDepthwiseConv1DPrefillHalfStrided(
                                packedBase + size_t(off) * totalCols, totalCols, convW, pastConv, convOut, L, qkvCols, initConv),
                            "Qwen4 packed prefill GDN strided conv1d failed.");
                        pastConv.expansionDims = pastConv.dims;

                        pastRecurrent.isKVCache = true;
                        pastRecurrent.isLinearAttention = true;
                        if (pastRecurrent.dims.empty()) {
                            pastRecurrent.dataType = DataType::FLOAT32;
                            pastRecurrent.UpdateUnitSize();
                            pastRecurrent.Resize({1, rankModel.num_v_heads, rankModel.head_k_dim, rankModel.head_v_dim});
                            pastRecurrent.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                            pastRecurrent.Allocate(0.0f);
                        } else if (pastRecurrent.dataDevice != DataDevice::CUDA || pastRecurrent.dataDeviceIds != std::vector<int>{dev}) {
                            pastRecurrent.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                        }
                        Data coreSlice;
                        makeRowSlice(coreSlice, core, off, L);
                        const uint16_t *rowPacked = packedBase + size_t(off) * totalCols;
                        AssertInFastLLM(
                            ::FastllmCudaGatedDeltaRuleSequenceHalfStrided(
                                convOut, rowPacked + qkvCols + zCols + bCols, rowPacked + qkvCols + zCols, totalCols,
                                aLogW, dtBiasW, pastRecurrent, coreSlice, rankModel.num_k_heads, rankModel.num_v_heads, 1e-6f),
                            "Qwen4 packed prefill GDN strided recurrence failed.");
                    }
                    AssertInFastLLM(
                        ::FastllmCudaQwen4GdnOutputGateExactHalfStridedInPlace(
                            core.cudaData, normW, packedBase + qkvCols, totalCols,
                            totalRows, rankModel.num_v_heads, rankModel.rms_norm_eps),
                        "Qwen4 packed prefill GDN output gate failed.");
                    packed.FreeSpace();
                    rankModel.RunGdnOutputProjection(core, rankModel.weight[lin + "out_proj.weight"], attnOutput);
                    core.FreeSpace();
                    rankModel.ThreadTpAllReduce(attnOutput);
                } else {
                    const std::string selfAttn = layerPrefix + "self_attn.";
                    Data qGateAll, keyAll, valAll;
                    FullAttentionProjections packedProj{&qGateAll, &keyAll, &valAll};
                    rankModel.ProjectFullAttention(selfAttn, attnInput, packedProj);

                    Data &oProjW = rankModel.weight[selfAttn + "o_proj.weight"];
                    const int oInCols = oProjW.dims[1];
                    Data oProjInAll;
                    AssertInFastLLM(
                        qwen4::PrepareOutput(oProjInAll, DataType::FLOAT16, {1, totalRows, oInCols}, dev),
                        "Qwen4 packed prefill QSA oProj buffer alloc failed.");

                    for (int i = 0; i < B; ++i) {
                        const int off = reqs[i].offset;
                        const int L = reqs[i].len;
                        Data inSlice, qSlice, kSlice, vSlice, dummyOut, oPart;
                        makeRowSlice(inSlice, attnInput, off, L);
                        makeRowSlice(qSlice, qGateAll, off, L);
                        makeRowSlice(kSlice, keyAll, off, L);
                        makeRowSlice(vSlice, valAll, off, L);
                        FullAttentionProjections sliceProj{&qSlice, &kSlice, &vSlice};
                        rankModel.RunFullAttentionWithPrefix(
                            layer, selfAttn, inSlice, emptyMask, rankPosCpu[i], true,
                            (*rankCaches[i])[layer].first, (*rankCaches[i])[layer].second,
                            *rankStates[i], dummyOut, nullptr, 0, &sliceProj, &oPart, false);
                        AssertInFastLLM(oPart.dataDevice == DataDevice::CUDA && oPart.cudaData != nullptr &&
                                        oPart.dataType == DataType::FLOAT16 &&
                                        oPart.Count(0) == size_t(L) * size_t(oInCols),
                                        "Qwen4 packed prefill QSA output shape mismatch.");
                        FastllmCudaSetDevice(dev);
                        FastllmCudaCopyFromDeviceToDevice(
                            static_cast<uint8_t *>(oProjInAll.cudaData) + size_t(off) * size_t(oInCols) * sizeof(uint16_t),
                            oPart.cudaData, size_t(L) * size_t(oInCols) * sizeof(uint16_t));
                    }
                    attnInput.FreeSpace();
                    qGateAll.FreeSpace();
                    keyAll.FreeSpace();
                    valAll.FreeSpace();
                    Linear(oProjInAll, oProjW, Data(), attnOutput);
                    oProjInAll.FreeSpace();
                    rankModel.ThreadTpAllReduce(attnOutput);
                }

                // Fused Attention HyperCombine + MLP HyperRead across all N rows!
                rankModel.HyperRead(hiddenA, mlpHcPrefix, mlpInput, &mlpInjection,
                                    &attnOutput, &attnInjection, &hiddenB, DataType::FLOAT16);
                attnOutput.FreeSpace();
                attnInjection.FreeSpace();

                // Packed 40-layer MoE across ALL N rows (reads 4.53 GB NVFP4 experts ONCE for all B requests!)
                rankModel.RunGpuMoE(rankModel.targetMoePlans[layer], mlpInput, mlpOutput, true, nullptr, nullptr, {}, nullptr, nullptr, nullptr);
                mlpInput.FreeSpace();

                if (layer + 1 < block_cnt && layer + 1 != this->pleLayer) {
                    const std::string nextAttnHc = languagePrefix + "layers." + std::to_string(layer + 1) + ".attn_hyper_connection.";
                    carriedAttnIn = Data();
                    carriedAttnInj = Data();
                    rankModel.HyperRead(hiddenB, nextAttnHc, carriedAttnIn, &carriedAttnInj,
                                        &mlpOutput, &mlpInjection, &hiddenA, DataType::FLOAT16);
                    hasCarried = true;
                } else {
                    rankModel.HyperCombine(hiddenB, mlpOutput, mlpInjection, hiddenA);
                }
                mlpOutput.FreeSpace();
                mlpInjection.FreeSpace();
            }
            hiddenB.FreeSpace();

            // 3. Gather ONLY the B final rows -> Final HyperRead -> LM Head -> Exact Per-Request Sampling
            const int hcWidth = this->hcCount * this->embed_dim;
            Data lastRowsHidden;
            AssertInFastLLM(qwen4::PrepareOutput(lastRowsHidden, DataType::FLOAT32, {1, B, hcWidth}, dev),
                            "Qwen4 packed prefill final rows alloc failed.");
            const size_t hcRowBytes = size_t(hcWidth) * sizeof(float);
            FastllmCudaSetDevice(dev);
            for (int i = 0; i < B; ++i) {
                const int lastIdx = reqs[i].offset + reqs[i].len - 1;
                FastllmCudaCopyFromDeviceToDevice(
                    static_cast<uint8_t *>(lastRowsHidden.cudaData) + size_t(i) * hcRowBytes,
                    static_cast<uint8_t *>(hiddenA.cudaData) + size_t(lastIdx) * hcRowBytes,
                    hcRowBytes);
            }
            Data lastMixed, logitsAll;
            rankModel.HyperRead(lastRowsHidden, languagePrefix + "hyper_connection_mixer.", lastMixed,
                                nullptr, nullptr, nullptr, nullptr, DataType::FLOAT32);
            lastRowsHidden.FreeSpace();
            rankModel.ProjectTargetLogits(lastMixed, logitsAll, false);
            lastMixed.FreeSpace();
            ToDataType(logitsAll, DataType::FLOAT32);

            const int shardVocab = logitsAll.dims.back();
            for (int i = 0; i < B; ++i) {
                Data rowLogit;
                rowLogit.isFake = false;
                rowLogit.cudaDataBorrowed = true;
                rowLogit.multiDeviceData = false;
                rowLogit.dataDevice = DataDevice::CUDA;
                rowLogit.dataDeviceIds = {dev};
                rowLogit.dataType = logitsAll.dataType;
                rowLogit.UpdateUnitSize();
                rowLogit.dims = {1, 1, shardVocab};
                rowLogit.strides = {size_t(shardVocab), size_t(shardVocab), 1};
                rowLogit.expansionDims.clear();
                rowLogit.expansionSize = size_t(shardVocab);
                rowLogit.expansionBytes = rowLogit.expansionSize * rowLogit.unitSize;
                rowLogit.cudaData = static_cast<uint8_t *>(logitsAll.cudaData) + size_t(i) * size_t(shardVocab) * rowLogit.unitSize;
                int tok = -1;
                if (!tp.TrySampleLogits(r, rowLogit, reqs[i].cfg, reqs[i].len, tok)) {
                    rankModel.ResetLogitsOfEOS(1, &rowLogit, *rankCaches[i], reqs[i].cfg);
                    const LastTokensUnit &unit = (i < int(lastTokens.units.size())) ? lastTokens.units[i] : LastTokensUnit();
                    tok = LLMSampling(rowLogit, 0, reqs[i].cfg, unit);
                }
                if (r == 0) {
                    sharedSampledTokens[i] = tok;
                    outTokens[i] = tok;
                }
            }
            logitsAll.FreeSpace();
            tp.Barrier();

            // 4. Per-Request MTP Draft Prefill (1 MTP layer + 3 proposals per request, strictly isolated!)
            if (Qwen4MtpDraftsPerStep() > 0) {
                for (int i = 0; i < B; ++i) {
                    auto &state = *rankStates[i];
                    if (state.mtpDisabled || !state.mtpState) continue;
                    const int L = reqs[i].len;
                    const int sampled = sharedSampledTokens[i];
                    Data targetSlice;
                    makeRowSlice(targetSlice, hiddenA, reqs[i].offset, L);

                    std::vector<int> mtpTokens(L);
                    for (int t = 0; t + 1 < L; ++t) mtpTokens[t] = reqs[i].hostTokens[t + 1];
                    mtpTokens[L - 1] = sampled;

                    const int axes = state.UsesMediaPositions() ? 3 : 1;
                    const float *posF = reinterpret_cast<const float *>(reqs[i].posCpu.cpuData);
                    const size_t posCount = reqs[i].posCpu.Count(0);
                    std::vector<int> mtpPositions;
                    mtpPositions.reserve(size_t(L) * size_t(axes));
                    for (int t = 0; t < L; ++t) {
                        for (int ax = 0; ax < axes; ++ax) {
                            const size_t idx = (posCount == size_t(L)) ? size_t(t) : (size_t(ax) * size_t(L) + size_t(t));
                            mtpPositions.push_back(int(posF[idx] + 0.01f));
                        }
                    }
                    rankModel.GenerateMtpProposals(*state.mtpState, reqs[i].cfg, targetSlice, mtpTokens, mtpPositions);
                }
            }
            ForceDeviceSync();
        });
    } catch (...) {
        for (int i = 0; i < B; ++i) {
            if (reqs[i].entry) reqs[i].entry->failed = true;
        }
        throw;
    }

    // 5. Post-RunRanks metadata sync (mirrors ForwardThreadTp lines 2489-2519)
    for (int i = 0; i < B; ++i) {
        auto &rm = reqs[i];
        auto *entry = rm.entry;
        if (entry->ownsRankZero) {
            for (int layer = 0; layer < block_cnt; ++layer) {
                const bool linear = IsLinearAttentionLayer(layer);
                if (!linear && !tp.ranks[0]->IsActiveFullAttentionLayer(layer)) continue;
                Qwen4BorrowCudaTensor(entry->ranks[0][layer].first, rm.ctx->pastKeyValues[layer].first, linear, false);
                Qwen4BorrowCudaTensor(entry->ranks[0][layer].second, rm.ctx->pastKeyValues[layer].second, linear, false);
            }
        }
        entry->startupReserved = true;
        for (size_t rank = 0; rank < size_t(tp.AttnWidth()); ++rank) {
            const Data *localKey = (rank == 0 && !entry->ownsRankZero) ? rm.key : &entry->ranks[rank].front().first;
            const auto st = tp.ranks[rank]->requestStates.find(localKey);
            if (st == tp.ranks[rank]->requestStates.end() || !st->second.servingCache) {
                entry->startupReserved = false;
            }
        }
        if (rm.hasMedia) {
            const Data *rank0Key = !entry->ownsRankZero ? rm.key : &entry->ranks[0].front().first;
            auto it0 = tp.ranks[0]->requestStates.find(rank0Key);
            if (it0 != tp.ranks[0]->requestStates.end() && it0->second.scalarMediaDecode) {
                std::lock_guard<std::mutex> lock(stateMutex);
                requestStates[rm.key].scalarMediaDecode = true;
            }
        }
    }
    return true;
#endif
}
