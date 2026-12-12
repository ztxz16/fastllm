    void Qwen4ExpModel::ConfigureAttentionParallel(int size) {
        if (size == 1) {
            if (SupportsPrefillBatching()) throw std::invalid_argument("Cannot change a configured Qwen4 attention DP layout");
            return;
        }
        if (size != 2 || !threadTpState || threadTpState->devices.size() != 2 ||
            !threadTpState->routedExpertEp2 || threadTpState->hybrid.hostMoe || !threadTpState->ranks.empty())
            throw std::invalid_argument("Qwen4 attention DP2 requires two GPU EP ranks before warmup");
        if (kvMemConfig.enabled || GetKVCacheInCPU())
            throw std::invalid_argument("Qwen4 attention DP2 requires device-local KV");
        const char *dspark = std::getenv("FASTLLM_DSPARK_MODEL_PATH");
        if (Qwen4MtpDraftsPerStep() > 0 || (dspark && *dspark) || Qwen4EnvInt("FASTLLM_DSPARK_TOKENS", 0) > 0)
            throw std::invalid_argument("Qwen4 attention DP2 supports ordinary or DFlash2 decoding only");
        if (saveHistoryChat) throw std::invalid_argument("History caching is not supported with Qwen4 attention DP2");
        if (const char *flag = std::getenv("FASTLLM_PREFIX_CACHE")) {
            std::string value(flag);
            const auto start = value.find_first_not_of(" \t\r\n");
            if (start != std::string::npos) {
                value = value.substr(start, value.find_last_not_of(" \t\r\n") - start + 1);
                std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
                if (value != "0" && value != "false" && value != "off" && value != "no")
                    throw std::invalid_argument("Prefix cache is not supported with Qwen4 attention DP2");
            }
        }
        threadTpState->attentionDp2 = true;
    }

    const char *Qwen4ExpModel::AttentionParallelMediaError() const {
        return SupportsPrefillBatching() ? "Qwen4 attention DP2 supports text-only requests"
                                        : nullptr;
    }

    bool Qwen4ExpModel::SetSaveHistoryChat(bool save) {
        return !(save && SupportsPrefillBatching()) && basellm::SetSaveHistoryChat(save);
    }

    bool Qwen4ExpModel::SupportsPrefillBatching() const {
        return threadTpState && threadTpState->attentionDp2;
    }

#ifdef USE_CUDA
    bool Qwen4ExpModel::AgreeGraph(bool value) {
        return attentionDpRank >= 0 ? attentionDpExpertGroup->AllTrue(attentionDpRank, value)
                                    : ThreadTpAttnAllTrue(value);
    }

    void Qwen4ExpModel::BindDpGraphPair(BatchGraph &graph) {
        auto &tp = *attentionDpExpertGroup;
        const int rank = attentionDpRank;
        tp.dpGraphIds[rank] = graph.dpGeneration;
        if (rank == 0) ++tp.dpGraphClock;
        tp.Barrier();
        // NCCL captures are collective. Eviction or a pointer change on one
        // rank invalidates the other half even when its local shape is unchanged.
        if (!graph.dpGeneration || tp.dpGraphIds[1 - rank] != graph.dpGeneration) {
            graph.Reset();
            graph.dpGeneration = tp.dpGraphClock;
        }
        graph.tpModel = this;
    }

    void Qwen4ExpModel::RunDpPeerExperts() {
        auto &tp = *attentionDpExpertGroup;
        Qwen4MtpGdnModeGuard verifyMode(tp.dpVerifyWave);
        auto experts = [&] {
            Data unused;
            for (int layer = 0; layer < block_cnt; ++layer) RunDpExperts(layer, nullptr, unused);
        };
        if (!tp.dpVerifyWave || !AgreeGraph(GetFastllmEnv().cudaGraph)) {
            experts();
            return;
        }
        const int rows = tp.dpRows[1 - attentionDpRank];
        if (!servingBatchState) servingBatchState = std::make_shared<RequestBatchState>();
        const auto dpKey = RequestBatchState::IndirectKey(1, rows);
        auto entry = servingBatchState->Select(1, dpKey, maxBatch);
        if (!entry) {
            entry = std::make_shared<BatchGraph>();
            servingBatchState->Store(1, dpKey, entry);
        }
        auto &graph = *entry;
        graph.device = graph.recorder.device = tp.devices[attentionDpRank];
        BindDpGraphPair(graph);
        if (graph.CanReplay()) {
            AssertInFastLLM(graph.Replay(), "Qwen4 DP peer expert graph replay failed");
        } else {
            graph.Begin();
            graph.Dense(0, experts);
            graph.Seal("peer verify", rows, true);
        }
    }
#endif

    void Qwen4ExpModel::RunDpExperts(int layer, const Data *input, Data &output) {
#ifdef USE_CUDA
        auto &tp = *attentionDpExpertGroup;
        const int r = attentionDpRank;
        struct Restore {
            int &rank;
            ThreadTpState *&owner;
            ThreadTpState *previousOwner;
            int previousRank;
            ~Restore() { rank = previousRank; owner = previousOwner; }
        } restore{threadTpRank, threadTpOwner, threadTpOwner, threadTpRank};
        threadTpOwner = &tp;
        threadTpRank = r;
        Data full;
        // Experts are partitioned by expert ID; the shared expert stays tensor-parallel.
        // Both ranks evaluate their partial MoE for the same row order. Reduce-scatter
        // returns just the rows belonging to the next rank-local attention layer.
        const bool paired = tp.dpRows[0] && tp.dpRows[1];
        const bool ragged = paired && tp.dpRows[0] != tp.dpRows[1];
        Qwen4ReduceScatterScope scatter(paired && !ragged);
        if (ragged) {
            const int total = tp.dpRows[0] + tp.dpRows[1];
            AssertInFastLLM(input && input->dims == std::vector<int>({1, tp.dpRows[r], embed_dim}) &&
                int64_t(total) * embed_dim <= INT_MAX &&
                qwen4::PrepareOutput(full, input->dataType, {1, total, embed_dim}, tp.devices[r]),
                "Qwen4 DP ragged expert input shape mismatch");
            const size_t offset = r ? size_t(tp.dpRows[0]) * embed_dim * full.unitSize : 0;
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                static_cast<uint8_t *>(full.cudaData) + offset, input->cudaData, input->GetBytes()) &&
                FastllmNcclAllGatherVInplace(full.cudaData, {tp.dpRows[0] * embed_dim, tp.dpRows[1] * embed_dim},
                                             full.dataType, tp.devices[r]), "Qwen4 DP ragged all-gather failed");
        } else if (paired) {
            AssertInFastLLM(input && ThreadTpAllGatherRows(*input, full), "DP2 expert input all-gather failed.");
        } else {
            const int root = tp.dpRows[0] ? 0 : 1;
            // The peer records this layer's actual dtype. Replay uses the
            // captured broadcast buffers without executing this host exchange.
            if (input) tp.dpInputType[r] = input->dataType;
            tp.Barrier();
            full.dataType = tp.dpInputType[root];
            full.UpdateUnitSize();
            full.dataDevice = DataDevice::CUDA;
            full.dataDeviceIds = {tp.devices[r]};
            full.Resize({1, tp.dpRows[root], embed_dim});
            full.Allocate(false);
            if (input) {
                AssertInFastLLM(input->GetBytes() == full.GetBytes() &&
                    FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(full.cudaData, input->cudaData, full.GetBytes()),
                    "Qwen4 DP expert input copy failed.");
            }
            ThreadTpBroadcastFromRank(full, root);
        }
        Data world;
        RunGpuMoE(targetMoePlans[layer], full, ragged ? world : output, true, nullptr, nullptr, {});
        if (ragged) {
            Data local;
            Qwen4BatchView(local, world, r ? tp.dpRows[0] : 0, tp.dpRows[r]);
            output.CopyFrom(local);
        }
#else
        ErrorInFastLLM("Qwen4 DP2 requires CUDA.");
#endif
    }

    std::vector<int> Qwen4ExpModel::ForwardDpRequests(const Data &ids, const std::vector<Data*> &masks,
            const std::vector<Data*> &positions, const std::vector<int> &lengths,
            const std::vector<DpCache*> &caches, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &last, std::vector<std::vector<float>*> *logits) {
#ifdef USE_CUDA
        auto &tp = *threadTpState;
        std::lock_guard<std::mutex> lock(tp.forwardMutex);
        PrepareThreadTp();
        AssertInFastLLM(ids.dataDevice == CPU && ids.dataType == FLOAT32 && ids.cpuData,
                        "Qwen4 DP2 expects packed CPU token ids.");
        std::vector<int> result(lengths.size(), -1);
        std::vector<int> queues[2];
        std::vector<int> offsets(lengths.size());
        std::vector<int> proposals(lengths.size(), 0);
        int load[2] = {};
        for (const auto &entry : tp.dpOwners) ++load[entry.second];
        int offset = 0;
        for (size_t i = 0; i < lengths.size(); ++i) {
            const auto *key = &caches.at(i)->front().first;
            auto owner = tp.dpOwners.find(key);
            if (owner == tp.dpOwners.end()) {
                int rank = load[0] == load[1] ? tp.nextDpOwner : (load[0] < load[1] ? 0 : 1);
                ++load[rank];
                tp.nextDpOwner = 1 - rank;
                owner = tp.dpOwners.emplace(key, rank).first;
            }
            offsets[i] = offset;
            offset += lengths[i];
            if (tp.hasDFlash && lengths[i] == 1) {
                auto &model = *tp.ranks[owner->second];
                const auto state = model.requestStates.find(key);
                if (state != model.requestStates.end() && state->second.mtpState) {
                    auto &mtp = *state->second.mtpState;
                    if (!mtp.pendingOutputTokens.empty()) {
                        result[i] = mtp.pendingOutputTokens.front();
                        mtp.pendingOutputTokens.pop_front();
                        continue;
                    }
                    if (!state->second.mtpDisabled && model.MtpSupportsGenerationConfig(configs[i]))
                        proposals[i] = int(mtp.proposals.size());
                }
            }
            queues[owner->second].push_back((int)i);
        }
        auto runBatch = [&](int r, size_t first, size_t count) {
            auto &model = *tp.ranks[r];
            std::vector<BatchedRequest> local(count);
            std::vector<BatchedRequest*> batch;
            batch.reserve(count);
            for (size_t row = 0; row < count; ++row) {
                const int i = queues[r][first + row];
                auto &req = local[row];
                req.cache = caches[i];
                req.state = &model.requestStates.at(&req.cache->front().first);
                req.config = &configs[i];
                req.resultIndex = i;
                req.verify = proposals[i] > 0;
                req.input.CopyFrom(Data(FLOAT32, {1, 1},
                    std::vector<float>{reinterpret_cast<const float*>(ids.cpuData)[offsets[i]]}));
                req.position.CopyFrom(*positions[i]);
                if (masks[i]) req.mask.CopyFrom(*masks[i]);
                if (i < int(last.units.size())) req.lastTokens.units.push_back(last.units[i]);
                if (logits && i < int(logits->size())) req.logits.push_back((*logits)[i]);
                batch.push_back(&req);
            }
            model.ForwardMtpBatch(batch);
            for (const auto &req : local) result[req.resultIndex] = req.output.at(0);
        };
        size_t next[2] = {};
        while (next[0] < queues[0].size() || next[1] < queues[1].size()) {
            size_t verifyCount[2] = {};
            for (int r = 0; r < 2; ++r) {
                while (next[r] + verifyCount[r] < queues[r].size()) {
                    const int i = queues[r][next[r] + verifyCount[r]];
                    if (proposals[i] == 0 ||
                        proposals[i] != proposals[queues[r][next[r]]]) break;
                    ++verifyCount[r];
                }
            }
            tp.dpVerifyWave = verifyCount[0] || verifyCount[1];
            if (tp.dpVerifyWave) {
                for (int r = 0; r < 2; ++r) {
                    int width = verifyCount[r] ? proposals[queues[r][next[r]]] : 0;
                    auto &model = *tp.ranks[r];
                    if (const float minP = model.DraftMinProbability(); minP > 0.f && verifyCount[r]) {
                        auto stateAt = [&](size_t j) -> MtpRuntimeState& {
                            const int i = queues[r][next[r] + j];
                            return *model.requestStates.at(&caches[i]->front().first).mtpState;
                        };
                        for (size_t j = 0; j < verifyCount[r]; ++j)
                            width = model.ConfidentDrafts(stateAt(j), width, minP);
                        for (size_t j = 0; j < verifyCount[r]; ++j)
                            stateAt(j).proposals.resize(width);
                    }
                    tp.dpRows[r] = int(verifyCount[r]) * (1 + width);
                }
                tp.RunRanks([&](int r) {
                    if (verifyCount[r]) runBatch(r, next[r], verifyCount[r]);
                    else tp.ranks[r]->RunDpPeerExperts();
                });
                next[0] += verifyCount[0];
                next[1] += verifyCount[1];
                continue;
            }
            // Verification above consumes every queue head that has proposals.
            // Ordinary decode batches equal numbers of continuations on both ranks.
            size_t pairs = 0;
            while (!tp.hasDFlash && next[0] + pairs < queues[0].size() && next[1] + pairs < queues[1].size()) {
                bool decode = true;
                for (int r = 0; r < 2; ++r) {
                    const int i = queues[r][next[r] + pairs];
                    decode &= lengths[i] == 1 && tp.ranks[r]->requestStates.count(&caches[i]->front().first) != 0;
                }
                if (!decode) break;
                ++pairs;
            }
            if (pairs > 1) {
                tp.dpRows[0] = tp.dpRows[1] = int(pairs);
                tp.RunRanks([&](int r) {
                    runBatch(r, next[r], pairs);
                });
                next[0] += pairs;
                next[1] += pairs;
                continue;
            }
            int slot[2] = {-1, -1};
            for (int r = 0; r < 2; ++r)
                if (next[r] < queues[r].size()) slot[r] = queues[r][next[r]];
            // The existing pairwise collectives require equal row counts. Unequal
            // chunks run separately without padding requests or migrating their KV.
            if (slot[0] >= 0 && slot[1] >= 0 && lengths[slot[0]] != lengths[slot[1]]) slot[1] = -1;
            for (int r = 0; r < 2; ++r) {
                tp.dpRows[r] = slot[r] >= 0 ? lengths[slot[r]] : 0;
                if (slot[r] >= 0) ++next[r];
            }
            tp.RunRanks([&](int r) {
                auto &model = *tp.ranks[r];
                const int i = slot[r];
                if (i < 0) {
                    model.RunDpPeerExperts();
                    return;
                }
                const float *first = reinterpret_cast<const float*>(ids.cpuData) + offsets[i];
                std::vector<float> values(first, first + lengths[i]);
                Data localIds(FLOAT32, {1, lengths[i]}, values);
                Data mask, pos;
                if (masks.at(i)) mask.CopyFrom(*masks[i]);
                pos.CopyFrom(*positions.at(i));
                LastTokensManager history;
                if (i < (int)last.units.size()) history.units.push_back(last.units[i]);
                std::vector<std::vector<float>*> out{logits && i < (int)logits->size() ? (*logits)[i] : nullptr};
                if (tp.hasDFlash) {
                    result[i] = model.ForwardBatchInternal(1, localIds, mask, pos,
                        *caches.at(i), configs.at(i), history, &out).at(0);
                } else {
                    std::vector<int> host(values.begin(), values.end());
                    result[i] = model.ForwardTarget(1, localIds, mask, pos, *caches.at(i), configs.at(i), history,
                        &out, nullptr, nullptr, nullptr, nullptr, false, false, false, &host).at(0);
                }
            });
        }
        return result;
#else
        ErrorInFastLLM("Qwen4 DP2 requires CUDA.");
        return {};
#endif
    }
