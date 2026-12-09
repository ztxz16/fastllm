    void Qwen4ExpModel::ConfigureAttentionParallel(int size) {
        if (size == 1) return;
        AssertInFastLLM(size == 2 && threadTpState && threadTpState->devices.size() == 2 &&
                        threadTpState->routedExpertEp2 && !threadTpState->hybrid.hostMoe &&
                        threadTpState->ranks.empty(), "Qwen4 attention DP2 requires two GPU EP ranks before warmup.");
        threadTpState->attentionDp2 = true;
    }

    bool Qwen4ExpModel::SupportsPrefillBatching() const {
        return threadTpState && threadTpState->attentionDp2;
    }

    void Qwen4ExpModel::RunDpExperts(int layer, const Data *input, Data &output) {
#ifdef USE_CUDA
        auto &tp = *attentionDpExpertGroup;
        const int r = attentionDpRank;
        struct Restore {
            int &rank;
            ThreadTpState *&owner;
            ThreadTpState *previousOwner;
            bool previous;
            ~Restore() { rank = -1; owner = previousOwner; qwen4SpReduceScatter = previous; }
        } restore{threadTpRank, threadTpOwner, threadTpOwner, qwen4SpReduceScatter};
        threadTpOwner = &tp;
        threadTpRank = r;
        Data full;
        // Experts are partitioned by expert ID; the shared expert stays tensor-parallel.
        // Both ranks evaluate their partial MoE for the same row order. Reduce-scatter
        // returns just the rows belonging to the next rank-local attention layer.
        const bool paired = tp.dpRows[0] && tp.dpRows[1];
        qwen4SpReduceScatter = paired;
        if (paired) {
            AssertInFastLLM(input && ThreadTpAllGatherRows(*input, full), "DP2 expert input all-gather failed.");
        } else {
            const int root = tp.dpRows[0] ? 0 : 1;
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
        RunGpuMoE(targetMoePlans[layer], full, output, true, nullptr, nullptr, {});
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
        std::vector<std::vector<int>> queues(2);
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
            // Pack one-token continuations on each attention owner. Identical
            // row counts let the existing EP collectives preserve rank/row order.
            size_t pairs = 0;
            while (next[0] + pairs < queues[0].size() && next[1] + pairs < queues[1].size()) {
                bool decode = true;
                for (int r = 0; r < 2; ++r) {
                    const int i = queues[r][next[r] + pairs];
                    decode &= lengths[i] == 1 &&
                              proposals[i] == proposals[queues[0][next[0]]] &&
                              (!tp.hasDFlash || proposals[i] > 0) &&
                              tp.ranks[r]->requestStates.count(&caches[i]->front().first) != 0;
                }
                if (!decode) break;
                ++pairs;
            }
            if (pairs > 1 || (pairs == 1 && proposals[queues[0][next[0]]] > 0)) {
                tp.dpRows[0] = tp.dpRows[1] = int(pairs) * (1 + proposals[queues[0][next[0]]]);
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
            if (slot[0] >= 0 && slot[1] >= 0 && (lengths[slot[0]] != lengths[slot[1]] ||
                proposals[slot[0]] != proposals[slot[1]])) slot[1] = -1;
            for (int r = 0; r < 2; ++r) {
                tp.dpRows[r] = slot[r] >= 0 ? lengths[slot[r]] + proposals[slot[r]] : 0;
                if (slot[r] >= 0) ++next[r];
            }
            if (lengths[slot[0] >= 0 ? slot[0] : slot[1]] > 1)
                std::fprintf(stderr, "[Qwen4 DP2/EP2] attention rows per owner [%d,%d]\n", tp.dpRows[0], tp.dpRows[1]);
            tp.RunRanks([&](int r) {
                auto &model = *tp.ranks[r];
                const int i = slot[r];
                if (i < 0) {
                    Qwen4MtpGdnModeGuard verifyMode(proposals[slot[1 - r]] > 0);
                    Data unused;
                    for (int layer = 0; layer < block_cnt; ++layer) model.RunDpExperts(layer, nullptr, unused);
                    return;
                }
                if (proposals[i] > 0) {
                    runBatch(r, next[r] - 1, 1);
                    return;
                }
                const float *first = reinterpret_cast<const float*>(ids.cpuData) + offsets[i];
                std::vector<float> values(first, first + lengths[i]);
                std::vector<int> host(values.begin(), values.end());
                Data localIds(FLOAT32, {1, lengths[i]}, values);
                Data mask, pos;
                if (masks.at(i)) mask.CopyFrom(*masks[i]);
                pos.CopyFrom(*positions.at(i));
                LastTokensManager history;
                if (i < (int)last.units.size()) history.units.push_back(last.units[i]);
                std::vector<std::vector<float>*> out{logits && i < (int)logits->size() ? (*logits)[i] : nullptr};
                auto tokens = tp.hasDFlash ? model.ForwardBatchInternal(1, localIds, mask, pos,
                    *caches.at(i), configs.at(i), history, &out) : model.ForwardTarget(1, localIds, mask, pos, *caches.at(i), configs.at(i), history,
                    &out, nullptr, nullptr, nullptr, nullptr, false, false, false, &host);
                result[i] = tokens.at(0);
            });
        }
        return result;
#else
        ErrorInFastLLM("Qwen4 DP2 requires CUDA.");
        return {};
#endif
    }
