// Naive adapter for the shared group runtime. Included within namespace fastllm.
void NaiveN05FlashModel::ConfigureAttentionParallel(int dp) {
    if (dp < 1) throw std::invalid_argument("attention DP must be positive");
    if (tpPrepared || !draftContexts.empty() || !responseContextDict.dicts.empty())
        throw std::invalid_argument("configure attention DP before warmup or requests");
    if (dp == 1) { attentionDP = 1; return; }
#ifdef USE_CUDA
    if (indexerLayerSharding)
        throw std::invalid_argument("Naive attention DP supports replicated or context-sharded Indexer storage");
    parallel::Topology topology(tpDevices, dp, tpEp8Mega ? tpDevices.size() : 1);
    if (GetKVCacheInCPU() || dataType != BFLOAT16 || !FastllmNaiveAttentionKVType(kvCacheDataType))
        throw std::invalid_argument("Naive attention DP requires BF16 compute and BF16/FP8/FP4 GPU KV");
    for (auto cfg : {full, sliding})
        if (cfg.heads % topology.attentionTP ||
            (cfg.kvHeads % topology.attentionTP && topology.attentionTP % cfg.kvHeads))
            throw std::invalid_argument("Naive attention TP requires complete Q and KV head groups");
    const int previous = attentionDP;
    attentionDP = dp;
    try { if (kvMemConfig.enabled) ConfigureKvMem(kvMemConfig); }
    catch (...) { attentionDP = previous; throw; }
#else
    throw std::invalid_argument("Naive attention DP requires CUDA");
#endif
}

void NaiveN05FlashModel::InitAttentionParallelCache(
        const std::vector<std::pair<Data *, Data *>> &roots, int group) {
#ifdef USE_CUDA
    if (attentionDP == 1) return;
    AssertInFastLLM(attentionParallel && roots.size() == (size_t)block_cnt,
        "Naive attention DP cache requires initialized topology");
    if (group < 0) {
        if (roots.front().first->multiDeviceData) return;
        group = AllocatePrefillGroup();
    }
    const auto &topology = attentionParallel->runtime.Layout();
    std::vector<int> devices;
    for (int rank : topology.groups[topology.attention.at(group)].ranks) devices.push_back(tpDevices[rank]);
    for (int layer = 0; layer < block_cnt; ++layer)
        for (Data *root : {roots[layer].first, roots[layer].second}) {
            if (root->multiDeviceData) {
                AssertInFastLLM(root->dataDeviceIds == devices && root->multiDeviceDatas.size() == devices.size(),
                    "Naive attention DP cache group changed during a request");
                continue;
            }
            AssertInFastLLM(root->dims.empty(), "Naive attention DP cannot import an unpartitioned cache");
            root->kvCacheFp8Indexer = !HasSeparateIndexer() && !slidingLayers[layer] &&
                root == roots[layer].first && fp8IndexerCache;
            root->multiDeviceData = true; root->dataDevice = CUDA;
            root->dataDeviceIds = devices; root->isKVCache = true;
            for (int device : devices) {
                auto *local = new Data(LayerKVType(layer));
                local->kvCacheFp8Indexer = root->kvCacheFp8Indexer;
                local->isKVCache = true; local->dataDevice = CUDA; local->dataDeviceIds = {device};
                root->multiDeviceDatas[device] = local;
            }
        }
#endif
}

void NaiveN05FlashModel::PrepareAttentionParallelSampling() {
#ifdef USE_CUDA
    if (!attentionParallel || draftEnabled || kvMemConfig.enabled ||
        !FastllmCudaPeerAccessInit(tpDevices)) return;
    auto &state = *attentionParallel;
    const auto &topology = state.runtime.Layout();
    const int rows = maxBatch > 0 ? maxBatch : 256;
    state.samplingLogits.resize(attentionDP);
    const int shards = tpDevices.size();
    constexpr int shardWords = sizeof(FastllmCudaTopKShard) / sizeof(int);
    size_t scratch = 0;
#ifndef USE_ROCM
    scratch = FastllmCudaLogitsTopKWorkspaceBytes(rows,
        (weight["lm_head.weight"].dims[0] + int64_t(shards) - 1) / shards);
    if (scratch && scratch <= INT_MAX && int64_t(rows) * shards * shardWords <= INT_MAX &&
        weight["lm_head.weight"].dims[0] / shards > 2 * FastllmCudaLogitsTopKCapacity)
        state.samplingShards.resize(shards);
#endif
    state.runtime.Run([&](int rank, int device) {
        if (!state.samplingShards.empty()) {
            auto &s = state.samplingShards[rank];
            auto reserve = [&](Data &d, DataType type, std::vector<int> dims) {
                d.dataType = type; d.UpdateUnitSize(); d.Resize(dims);
                d.ToDevice(CUDA, {device}, false); d.Allocate(false);
            };
            reserve(s.workspace, INT8, {int(scratch)});
            reserve(s.selected, INT32, {rows, shardWords});
            if (topology.AttentionRank(rank) == 0) {
                reserve(s.received, INT32, {rows, shards, shardWords});
                // Padding rows initially map to token zero and have no NaNs.
                FastllmCudaMemset0(s.received.cudaData, s.received.GetBytes());
            }
        }
        if (topology.AttentionRank(rank) != 0) return;
        auto &logits = state.samplingLogits[topology.AttentionOwner(rank)];
        logits.dataType = FLOAT32; logits.Resize({rows, weight["lm_head.weight"].dims[0]});
        logits.ToDevice(CUDA, {device}, false); logits.Allocate(true);
        // Reserve mask and sampler scratch on the same persistent worker that
        // serves this group, before sizing KV pools or accepting requests.
        auto mask = std::make_shared<std::vector<uint32_t>>((logits.dims.back() + 31) / 32, 0);
        (*mask)[0] = 1;
        GenerationConfig config; config.top_k = 1; config.tool_call_token_mask = mask;
        SampleCudaLogits(logits, std::vector<GenerationConfig>(rows, config));
    });
    state.samplingCapacity = rows;
#endif
}

Data NaiveN05FlashModel::ForwardAttentionParallel(const Data &inputIds, const Data &positions,
        std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config,
        TargetCapture *capture, LogitsSelection *selection, const TargetBatch *batch) {
#ifndef USE_CUDA
    throw std::invalid_argument("Naive attention DP requires CUDA");
#else
    // Reject unsupported layouts rather than replicating request KV across groups.
    AssertInFastLLM(!indexerLayerSharding,
        "Naive attention DP: use replicated or context-sharded Indexer storage.");
    auto &state = *attentionParallel;
    std::vector<std::pair<Data *, Data *>> singleKV;
    std::vector<GenerationConfig> singleConfigs;
    std::vector<int> singleLengths;
    TargetBatch singleBatch{singleKV, singleConfigs, singleLengths, block_cnt};
    if (tpServingState && !batch && ((!capture && inputIds.dims == std::vector<int>({1, 1})) ||
        (tpServingState->verifyWidth && capture && capture->verifying))) {
        for (auto &pair : kv) singleKV.emplace_back(&pair.first, &pair.second);
        singleConfigs.push_back(config); singleLengths.push_back(inputIds.dims.at(1)); batch = &singleBatch;
    }
    // Use the same return object for graph and eager results. Data's copy
    // constructor materializes device storage, including for graph views.
    Data output;
    if (!capture || capture->verifying || !capture->collectHidden) {
        if (ForwardAttentionParallelServing(inputIds, positions, kv, config, selection, batch, output, capture))
            return output;
        AssertInFastLLM(state.servingPadded || !tpServingState || tpServingState->pipelineOutputSlot < 0,
            "Naive DP pipeline lost its admitted serving graph");
    }
    // An intervening prefill, verification or eager fallback may change cache
    // descriptors or shared graph storage. Revalidate on the next serving step.
    if (!state.servingPadded) {
        if (batch && batch->proposals) batch->proposals->materialize();
        state.servingPlan.valid = false;
    }
    const auto &topology = state.runtime.Layout();
    const int sequences = batch ? batch->Size() : 1;
    const int total = inputIds.dims.at(1);
    const bool verifying = capture && capture->verifying;
    const int outputRows = verifying ? total : sequences;
    const int vocab = weight["lm_head.weight"].dims[0];
    auto key = [&](int seq, int layer) -> Data & { return batch ? batch->Key(seq, layer) : kv[layer].first; };
    auto value = [&](int seq, int layer) -> Data & { return batch ? batch->Value(seq, layer) : kv[layer].second; };
    Data downloadedPositions;
    if (positions.dataDevice != CPU) {
        downloadedPositions.CopyFrom(positions);
        downloadedPositions.ToDevice(CPU);
    }
    const Data &hostPositions = positions.dataDevice == CPU ? positions : downloadedPositions;
    AssertInFastLLM(hostPositions.dataType == FLOAT32 && hostPositions.Count(0) == (size_t)total,
        "Naive attention DP requires one position per input row");
    const int liveRows = state.servingPadded ? state.servingLiveRows : sequences;
    const bool ownedVerify = verifying && state.servingPadded && state.verifyLengths;
    const bool ownedDecode = batch && (ownedVerify || (batch->Decode() && !verifying)) && !sparseKv &&
        !(tpServingState && tpServingState->preparing) &&
        mainLoop && mainLoop->get_id() == std::this_thread::get_id();
    auto matchesPlan = [&] {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        return state.plan.Matches(*batch, tpCacheEpoch.load(std::memory_order_relaxed), tpRequestIds, liveRows);
    };
    const auto previousGraph = state.plan.graph.lock();
    const bool compatiblePlan = ownedDecode && state.plan.valid && state.plan.kvType == kvCacheDataType &&
        (!state.servingPadded || (previousGraph && tpDecodeState && (previousGraph == tpDecodeState ||
            previousGraph->SharesServingBindings(*tpDecodeState))));
    const bool sameRequests = compatiblePlan && matchesPlan();
    std::vector<int> continuationReserve;
    const std::vector<int> *reserveCounts = state.verifyLengths;
    if (ownedVerify && verifiedResultConsumer &&
        !saveHistoryChat && !HasPDResidentPrefixCache() && !sparseKv && AttentionTPSize() == 1) {
        continuationReserve = *state.verifyLengths;
        for (int seq = 0; seq < liveRows; ++seq) {
            const int past = key(seq, 0).dims[1];
            const int limit = std::min(max_positions, tokensLimit > 0 ? tokensLimit : INT_MAX);
            if (continuationReserve[seq] == tpServingState->verifyWidth && limit - past >= 2 * continuationReserve[seq])
                continuationReserve[seq] *= 2;
        }
        reserveCounts = &continuationReserve;
    }
    const bool reserveCached = sameRequests && state.servingPadded && state.plan.CanAppend(reserveCounts);
    const bool eagerVerifyCandidate = !state.servingPadded && verifying && batch && !sparseKv &&
        !(tpServingState && tpServingState->preparing) &&
        (verifiedResultConsumer != nullptr || (mainLoop && mainLoop->get_id() == std::this_thread::get_id()));
    std::vector<int> eagerRetained;
    bool eagerVerifyHit = false;
    if (eagerVerifyCandidate && state.eagerVerify.valid && state.eagerVerify.kvType == kvCacheDataType &&
        state.transfer && state.rows.Rows() == total) {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        eagerVerifyHit = state.eagerVerify.Matches(*batch,
            tpCacheEpoch.load(std::memory_order_relaxed), tpRequestIds);
        if (eagerVerifyHit && !tpPagedCaches.empty())
            eagerRetained = state.eagerVerify.RetainInOrder(*batch);
    }
    const bool eagerRingVerified = eagerVerifyHit && state.eagerVerify.ringVerify;
    // Do not publish a partially rebuilt plan after an exception.
    state.plan.valid = false;
    state.eagerVerify.valid = false;
    std::vector<int> retained;
    state.previousBindingRows.clear();
    const bool eagerReserveCached = eagerVerifyHit &&
        std::all_of(eagerRetained.begin(), eagerRetained.end(), [](int row) { return row >= 0; });
    if (compatiblePlan && state.servingPadded && !reserveCached) {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        if (state.plan.epoch == tpCacheEpoch.load(std::memory_order_relaxed)) {
            std::vector<int> localRows(state.plan.requests.size(), -1);
            for (const auto &group : state.groups)
                for (size_t i = 0; i < group.sequenceIndices.size(); ++i) {
                    const int seq = group.sequenceIndices[i];
                    if (seq < (int)localRows.size()) localRows[seq] = i;
                }
            // Recheck under this lock before retaining cached descriptor pointers.
            if (sameRequests && !state.plan.Matches(*batch, state.plan.epoch, tpRequestIds, liveRows))
                throw AttentionParallelState::UnsupportedServingLayout{};
            retained = sameRequests ? state.plan.RetainInOrder(reserveCounts) :
                state.plan.Reorder(*batch, liveRows, tpRequestIds, reserveCounts);
            state.previousBindingRows = retained;
            for (int &row : state.previousBindingRows) if (row >= 0) row = localRows[row];
        } else if (sameRequests) throw AttentionParallelState::UnsupportedServingLayout{};
    }
    state.reuseBindings = false;
    if (sameRequests) {
        const int width = ownedVerify ? tpServingState->verifyWidth : 1;
        AssertInFastLLM(total == sequences * width, "Naive attention DP decode row count changed");
        const float *pos = (const float *)hostPositions.cpuData;
        const bool resizePadding = state.servingPadded && previousGraph->rows != tpDecodeState->rows;
        std::vector<int> owners(resizePadding ? total : 0);
        int nextPadding = liveRows;
        for (int owner = 0; owner < attentionDP; ++owner) {
            auto &group = state.groups[owner];
            if (resizePadding) {
                // Live slots keep their layer descriptors even across page growth.
                // Only the owner-local padding suffix changes with graph size.
                const int slots = sequences / attentionDP;
                const int oldSlots = group.sequenceIndices.size();
                const int live = std::lower_bound(group.sequenceIndices.begin(), group.sequenceIndices.end(),
                                                  liveRows) - group.sequenceIndices.begin();
                AssertInFastLLM(live <= slots, "Naive graph does not cover its live owner slots");
                group.kv.resize(size_t(slots) * block_cnt);
                group.lengths.resize(slots, width);
                group.positions.resize(size_t(slots) * width);
                group.sequenceIndices.resize(slots);
                std::iota(group.sequenceIndices.begin() + live, group.sequenceIndices.end(), nextPadding);
                for (int row = oldSlots; row < slots; ++row)
                    std::copy_n(batch->kv.begin() + size_t(group.sequenceIndices[row]) * block_cnt,
                                block_cnt, group.kv.begin() + size_t(row) * block_cnt);
                nextPadding += slots - live;
            }
            for (size_t row = 0; row < group.sequenceIndices.size(); ++row) {
                const int seq = group.sequenceIndices[row];
                std::copy_n(pos + seq * width, width, group.positions.begin() + row * width);
                if (resizePadding) std::fill_n(owners.begin() + seq * width, width, owner);
            }
        }
        if (resizePadding) {
            state.rows = parallel::RowPartition(attentionDP, owners);
            state.transfer->ResetForReplay(state.rows);
        }
    } else if (eagerVerifyHit) {
        const float *pos = (const float *)hostPositions.cpuData;
        for (int owner = 0; owner < attentionDP; ++owner) {
            auto &group = state.groups[owner];
            size_t dstOffset = 0;
            for (size_t row = 0; row < group.sequenceIndices.size(); ++row) {
                const int seq = group.sequenceIndices[row];
                const int count = group.lengths[row];
                std::copy_n(pos + state.eagerVerify.seqOffsets[seq], count, group.positions.begin() + dstOffset);
                dstOffset += count;
            }
        }
        state.transfer->Reserve(size_t(embed_dim) * sizeof(uint16_t));
    } else {
        for (auto &group : state.groups) {
            group.kv.clear();
            group.lengths.clear(); group.positions.clear(); group.sequenceIndices.clear();
        }
        std::vector<int> sequenceOwners;
        sequenceOwners.reserve(sequences);
        std::vector<size_t> localOffsets(attentionDP);
        std::vector<std::pair<Data *, Data *>> roots;
        roots.reserve(block_cnt);
        std::vector<int> validateExisting;
        const bool deferValidate = batch && !sparseKv && sequences >= 32;
        if (deferValidate) validateExisting.reserve(sequences);
        bool sameRows = state.transfer && state.rows.Rows() == total;
        int offset = 0;
        for (int seq = 0; seq < sequences; ++seq) {
            Data &first = key(seq, 0);
            const int count = batch ? batch->lengths[seq] : total;
            int group;
            if (first.multiDeviceData) {
                auto it = std::find(tpDevices.begin(), tpDevices.end(), first.dataDeviceIds.at(0));
                AssertInFastLLM(it != tpDevices.end(), "Naive attention DP cache belongs to a different device domain");
                group = topology.AttentionOwner(it - tpDevices.begin());
            } else {
                AssertInFastLLM(first.dims.empty(), "Naive attention DP cannot import an unpartitioned cache");
                group = AllocatePrefillGroup();
            }
            auto &local = state.groups[group];
            const bool reuse = !retained.empty() && (seq >= liveRows || retained[seq] >= 0);
            // Only fully initialized roots can be validated concurrently. A partially
            // initialized cache must be completed on the caller before sharing its views.
            auto initialized = [&] {
                auto begin = batch->kv.begin() + (size_t)seq * block_cnt;
                return std::all_of(begin, begin + block_cnt, [](const auto &kv) {
                    return kv.first->multiDeviceData && kv.second->multiDeviceData;
                });
            };
            if (reuse || (deferValidate && first.multiDeviceData && initialized())) {
                auto begin = batch->kv.begin() + (size_t)seq * block_cnt;
                local.kv.insert(local.kv.end(), begin, begin + block_cnt);
                if (!reuse) validateExisting.push_back(seq);
            } else {
                roots.clear();
                for (int layer = 0; layer < block_cnt; ++layer) roots.emplace_back(&key(seq, layer), &value(seq, layer));
                InitAttentionParallelCache(roots, group);
                if (sparseKv) AttachSparseKv(roots);
                local.kv.insert(local.kv.end(), roots.begin(), roots.end());
            }
            local.lengths.push_back(count);
            local.sequenceIndices.push_back(seq);
            const float *pos = (const float *)hostPositions.cpuData;
            local.positions.insert(local.positions.end(), pos + offset, pos + offset + count);
            sequenceOwners.push_back(group);
            if (sameRows && count > 0) {
                // localToGlobal is strictly increasing. Matching both ends of a
                // contiguous request proves that every row in the range matches.
                const auto &previous = state.rows.localToGlobal[group];
                const size_t first = localOffsets[group];
                sameRows = first + count <= previous.size() && previous[first] == offset &&
                    previous[first + count - 1] == offset + count - 1;
            }
            localOffsets[group] += count;
            offset += count;
        }
        if (!validateExisting.empty()) {
            ForSequenceRanges(tpWorkers, tpDevices, (int)validateExisting.size(), true, [&](int begin, int end) {
                std::vector<std::pair<Data *, Data *>> seqRoots;
                seqRoots.reserve(block_cnt);
                for (int idx = begin; idx < end; ++idx) {
                    const int seq = validateExisting[idx];
                    seqRoots.clear();
                    for (int layer = 0; layer < block_cnt; ++layer)
                        seqRoots.emplace_back(&key(seq, layer), &value(seq, layer));
                    InitAttentionParallelCache(seqRoots, sequenceOwners[seq]);
                }
            });
        }
        AssertInFastLLM(offset == total, "Naive attention DP row lengths do not match the input");
        if (!sameRows) {
            std::vector<int> owners;
            owners.reserve(total);
            for (int seq = 0; seq < sequences; ++seq)
                owners.insert(owners.end(), batch ? batch->lengths[seq] : total, sequenceOwners[seq]);
            parallel::RowPartition nextRows(attentionDP, owners);
            if (!state.servingPadded && state.rows.localToGlobal != nextRows.localToGlobal)
                tpDecodeState.reset();
            state.rows = std::move(nextRows);
            if (!state.transfer) {
                state.transfer = std::make_unique<parallel::CudaRowTransfer>(state.runtime, state.rows);
                if (state.servingPadded)
                    state.transfer->ReserveFixed(tpServingState->maxTokenRows, size_t(embed_dim) * 2);
            } else if (state.servingPadded && tpDecodeState->captured && !tpServingState->preparing)
                state.transfer->ResetForReplay(state.rows);
            else state.transfer->Reset(state.rows);
        }
        state.transfer->Reserve(size_t(embed_dim) * sizeof(uint16_t));
    }
    if (tpEp8MegaState) {
        const int ranks = tpDevices.size();
        int maxRows = total < ranks ? total : int((int64_t(total) + ranks - 1) / ranks);
        for (const auto &local : state.rows.localToGlobal)
            maxRows = std::max(maxRows, (int)local.size());
        FastllmCudaPrepareMimoEp8Mega(*tpEp8MegaState, maxRows);
        if (verifying && state.servingPadded) FastllmCudaPrepareMimoEp8Verify(*tpEp8MegaState, maxRows);
    }
    // Stable owned requests reuse physical capacity after checking shared tails.
    // Identity/epoch checks cover rebinding and rollback; capacity bounds cover
    // page growth. Shared history tails still trigger copy-on-write; direct
    // forwards retain full reservation checks.
    std::vector<int> reservationLimits;
    std::atomic<bool> anyDescriptorChanged{false};
    const bool asyncTableUpload = sameRequests && tpDecodeState && tpDecodeState->captured && !preparingGraphs;
    if (!tpPagedCaches.empty() && !(tpServingState && tpServingState->preparing) && !reserveCached && !eagerReserveCached) {
        // Reserve on every owner before any attention/world collective. Pool
        // exhaustion must fail the step before peers enter NCCL.
        std::vector<std::exception_ptr> errors(tpDevices.size());
        tpWorkers.Run(tpDevices, [&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            const auto &group = state.groups[topology.AttentionOwner(rank)];
            std::vector<PageTableUpdate> pending;
            bool rankDescriptorChanged = false;
            try {
                for (size_t row = 0; row < group.lengths.size(); ++row) {
                    const int seq = group.sequenceIndices[row];
                    if ((state.servingPadded && seq >= liveRows) ||
                        (!retained.empty() && retained[seq] >= 0) ||
                        (!eagerRetained.empty() && eagerRetained[seq] >= 0)) continue;
                    const int count = state.verifyLengths ? state.verifyLengths->at(seq) : group.lengths[row];
                    bool invalidated = false;
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        const auto &cfg = slidingLayers[layer] ? sliding : full;
                        for (int part = 0; part < 2; ++part) {
                            Data &root = part ? value(seq, layer) : key(seq, layer);
                            Data &local = *root.multiDeviceDatas.at(tpDevices[rank]);
                            if (slidingLayers[layer]) {
                                if (sparseKv) continue;
                                const int capacity = tpSwaCacheCapacity;
                                bool swaInvalidated = invalidated;
                                ReserveCache(local, capacity, std::max(1, cfg.kvHeads / AttentionTPSize()) *
                                    (part ? cfg.valueDim : cfg.headDim), true, &key(seq, 0), swaInvalidated);
                                if (swaInvalidated && !invalidated) { invalidated = true; rankDescriptorChanged = true; }
                            } else {
                                const int past = root.dims.empty() ? 0 : root.dims[1];
                                auto &pool = *tpPagedCaches[rank][layer * 2 + part];
                                int end = past + count;
                                if (!continuationReserve.empty() && continuationReserve[seq] > count &&
                                    past + continuationReserve[seq] <= int64_t(pool.maxPages) * pool.pageLen) {
                                    // An optional lookahead cannot take the last pages
                                    // needed by this rank's currently admitted batch.
                                    std::lock_guard<std::mutex> lock(pool.pageIndexLocker);
                                    if (pool.FreePageCount() > int(group.lengths.size()) * 2)
                                        end = past + std::min<int64_t>(
                                            std::max(pool.pageLen, continuationReserve[seq]),
                                            std::min<int64_t>({max_positions, tokensLimit > 0 ? tokensLimit : INT_MAX,
                                                int64_t(pool.maxPages) * pool.pageLen}) - past);
                                }
                                PreparePagedCache(local, pool, end, &pending, &key(seq, 0), &invalidated, &rankDescriptorChanged);
                            }
                        }
                    }
                }
            } catch (...) { UploadPagedCacheTables(pending, true); throw; }
            if (rankDescriptorChanged) anyDescriptorChanged.store(true, std::memory_order_relaxed);
            UploadPagedCacheTables(pending, !asyncTableUpload || rankDescriptorChanged);
        }, errors);
        for (auto error : errors) if (error) std::rethrow_exception(error);
        if (ownedDecode && state.servingPadded) {
            reservationLimits.assign(liveRows, max_positions);
            const bool keepPageTails = sameRequests && !anyDescriptorChanged.load(std::memory_order_relaxed) &&
                !state.plan.pageTails.empty();
            if (retained.empty() && !keepPageTails) state.plan.pageTails.clear();
            for (int seq = 0; seq < liveRows; ++seq) {
                if (!retained.empty() && retained[seq] >= 0) {
                    reservationLimits[seq] = state.plan.requests[seq].reservedUntil;
                    continue;
                }
                for (int layer = 0; layer < block_cnt; ++layer) if (!slidingLayers[layer])
                    for (const Data *root : {&key(seq, layer), &value(seq, layer)})
                        for (const auto &entry : root->multiDeviceDatas) {
                            const auto &local = *entry.second;
                            const int64_t capacity = local.isPagedKVCache ?
                                int64_t(local.pageIndex.size()) * local.pageLen : 0;
                            reservationLimits[seq] = std::min<int64_t>(reservationLimits[seq],
                                std::min<int64_t>(capacity, local.expansionDims.at(1)));
                            if (local.isPagedKVCache && !keepPageTails && (!sameRequests || retained.empty()))
                                state.plan.pageTails[local.pagedKVCacheData].emplace_back(&local, seq);
                        }
            }
        } else if (eagerVerifyCandidate) {
            reservationLimits.assign(liveRows, max_positions);
            if (!eagerVerifyHit) state.eagerVerify.pageTails.clear();
            for (int seq = 0; seq < liveRows; ++seq) {
                if (eagerVerifyHit && !eagerRetained.empty() && eagerRetained[seq] >= 0) {
                    reservationLimits[seq] = state.eagerVerify.entries[seq].reservedUntil;
                    continue;
                }
                for (int layer = 0; layer < block_cnt; ++layer) if (!slidingLayers[layer])
                    for (const Data *root : {&key(seq, layer), &value(seq, layer)})
                        for (const auto &entry : root->multiDeviceDatas) {
                            const auto &local = *entry.second;
                            const int64_t capacity = local.isPagedKVCache ?
                                int64_t(local.pageIndex.size()) * local.pageLen : 0;
                            reservationLimits[seq] = std::min<int64_t>(reservationLimits[seq],
                                std::min<int64_t>(capacity, local.expansionDims.at(1)));
                            if (local.isPagedKVCache && !eagerVerifyHit)
                                state.eagerVerify.pageTails[local.pagedKVCacheData].emplace_back(&local, seq);
                        }
            }
        }
    }
    if (!verifying && !tpSwaPrefillWorkspaces.empty() && (!batch || !batch->Decode())) {
        const int length = batch ? *std::max_element(batch->lengths.begin(), batch->lengths.end()) : total;
        state.runtime.Run([&](int rank, int) { PrepareSwaPrefillWorkspace(rank, length); });
    }
    Data embedding;
    if (!GetCudaEmbedding() || GetLowMemMode()) Embedding(inputIds, weight["model.embed_tokens.weight"], embedding);
    const bool distributedSampling = !isIntermediateChunkedPrefill && !capture && !sparseKv &&
        !(tpServingState && tpServingState->preparing) && state.samplingCapacity >= liveRows &&
        selection && selection->cudaSampling && !selection->cudaLogits;
    const bool preparingVerify = verifying && tpServingState && tpServingState->preparing && state.servingPadded;
    const bool distributedVerification = verifying && capture && !capture->logitsDestinations.empty();
    if (distributedVerification) {
        AssertInFastLLM(batch && capture->logitsDestinations.size() == (size_t)liveRows,
            "Invalid distributed verification destinations.");
        for (int seq = 0; seq < liveRows; ++seq) {
            const Data *out = capture->logitsDestinations[seq];
            AssertInFastLLM(out && out->dataDevice == CUDA && out->dataType == FLOAT32 && out->cudaData &&
                out->dims.size() == 2 && out->dims[0] == (state.verifyLengths ? state.verifyLengths->at(seq) : batch->lengths[seq]) &&
                out->dims[1] == vocab, "Invalid local verification logits.");
        }
    }
    std::vector<std::vector<int>> samplingRows;
    if (distributedSampling) {
        samplingRows.resize(attentionDP);
        for (int group = 0; group < attentionDP; ++group) {
            for (int seq : state.groups[group].sequenceIndices)
                if (seq < liveRows && (!batch || batch->Config(seq).prefill_chunk_remaining <= 0))
                    samplingRows[group].push_back(seq);
            state.samplingLogits[group].Resize({(int)samplingRows[group].size(), vocab});
        }
    }
    Data &joined = tpSamplingLogits;
    if (!isIntermediateChunkedPrefill && !distributedSampling && !distributedVerification && !preparingVerify) {
        FastllmCudaSetDevice(tpDevices.front());
        joined.dataType = FLOAT32; joined.UpdateUnitSize(); joined.Resize({outputRows, vocab});
        joined.ToDevice(CUDA, {tpDevices.front()}, false); joined.Allocate(false);
    }
    std::vector<PrefixSnapshots> prefixes(sequences);
    bool recording = false;
    if (saveHistoryChat && !verifying && (!draftEnabled ||
        (capture && capture->collectHidden && total > 1))) {
        for (int seq = 0; seq < sequences; ++seq) {
            if (state.servingPadded && seq >= state.servingLiveRows) continue;
            const Data &first = key(seq, 0);
            prefixes[seq] = BeginPrefixSnapshots(first, first.dims.empty() ? 0 : first.dims[1],
                batch ? batch->lengths[seq] : total);
            recording = recording || !prefixes[seq].empty();
        }
    }
    std::vector<TargetCapture> captures(tpDevices.size());
    for (auto &feature : captures) {
        feature.collectHidden = capture && capture->collectHidden;
        feature.verifying = verifying;
        feature.borrowOutputs = capture && capture->borrowOutputs;
        if (recording) feature.prefixes = prefixes;
    }
    std::vector<int *> cacheLengths;
    LogitsSelection fullLogits;
    // Shared-tail COW or newly allocated page tables invalidate bindings.
    // Pure page-index append into existing cudaData preserves every graph binding.
    const bool bindingsUnchanged = sameRequests && (!state.servingPadded || reserveCached ||
        ((tpPagedCaches.empty() || !anyDescriptorChanged.load(std::memory_order_relaxed)) &&
         previousGraph == tpDecodeState)) && matchesPlan();
    if (reserveCached && !bindingsUnchanged) throw AttentionParallelState::UnsupportedServingLayout{};
    state.reuseBindings = bindingsUnchanged;
    // Other rows can grow/COW during reservation. Never reuse a descriptor
    // whose request identity was invalidated while reserving those rows.
    if (!retained.empty()) {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        for (int seq = 0; seq < liveRows; ++seq) if (retained[seq] >= 0) {
            const auto &r = state.plan.requests[seq];
            auto id = tpRequestIds.find(r.key);
            if (state.plan.epoch != tpCacheEpoch.load(std::memory_order_relaxed) ||
                id == tpRequestIds.end() || id->second != r.identity)
                throw AttentionParallelState::UnsupportedServingLayout{};
        }
    }
    bool graphDecode = PrepareTensorParallelDecode(inputIds, kv, verifying, fullLogits,
        cacheLengths, batch, capture && capture->collectHidden);
    state.reuseBindings = false;
    if (state.servingPadded && !graphDecode)
        throw AttentionParallelState::UnsupportedServingLayout{};
    if (!graphDecode && tpServingState && tpServingState->preparing) return output;
    // Each local MoE owner writes its own draft rows. The ordinary runtime.Run
    // joins all producer streams before the scheduler consumes the root views.
    if (!graphDecode && !verifying && batch && !batch->Decode() && total > 64 &&
        capture && capture->borrowOutputs && capture->collectHidden &&
        capture->tailRows.size() == size_t(sequences) && AttentionTPSize() == 1 &&
        tpEp8MegaState && block_cnt > 1 && !moeLayers.front() &&
        std::all_of(moeLayers.begin() + 1, moeLayers.end(), [](bool m) { return m; }) &&
        std::find(draftTargetLayers.begin(), draftTargetLayers.end(), 0) == draftTargetLayers.end() &&
        FastllmCudaPeerAccessInit(tpDevices)) {
        const bool directOwner = capture->tailDevices.size() == size_t(sequences) &&
            std::any_of(capture->tailDevices.begin(), capture->tailDevices.end(),
                        [&](int d) { return d >= 0 && size_t(d) < tpDevices.size(); });
        if (directOwner) {
            std::vector<int> rankTailRows(tpDevices.size(), 0);
            capture->ownerTailOffset.assign(sequences, 0);
            for (int seq = 0; seq < sequences; ++seq) {
                const int count = capture->tailRows[seq];
                const int destRank = capture->tailDevices[seq];
                if (count > 0 && destRank >= 0 && size_t(destRank) < tpDevices.size()) {
                    capture->ownerTailOffset[seq] = rankTailRows[destRank];
                    rankTailRows[destRank] += count;
                }
            }
            capture->ownerHidden.assign(tpDevices.size(), {});
            std::vector<const std::map<int, Data> *> peerPtrs(tpDevices.size(), nullptr);
            for (size_t r = 0; r < tpDevices.size(); ++r) {
                auto &rFeatures = state.ranks[r].workspace.features;
                peerPtrs[r] = &rFeatures;
                if (rankTailRows[r] <= 0) continue;
                FastllmCudaSetDevice(tpDevices[r]);
                for (int layer : draftTargetLayers) {
                    auto &backing = rFeatures[layer];
                    backing.dataType = BFLOAT16;
                    backing.UpdateUnitSize();
                    backing.Resize({1, rankTailRows[r], embed_dim});
                    backing.ToDevice(CUDA, {tpDevices[r]}, false);
                    backing.Allocate(false);
                    auto &view = capture->ownerHidden[r][layer];
                    view.FakeFrom(backing, 0);
                    view.Resize(backing.dims);
                }
            }
            FastllmCudaSetDevice(tpDevices.front());
            for (size_t rank = 0; rank < captures.size(); ++rank) {
                auto &out = captures[rank];
                out.peerFeatures = &state.ranks.front().workspace.features;
                out.peerFeaturesByRank = peerPtrs;
                const auto &group = state.groups[rank];
                int localEnd = 0;
                for (size_t i = 0; i < group.lengths.size(); ++i) {
                    localEnd += group.lengths[i];
                    const int seq = group.sequenceIndices[i];
                    const int count = capture->tailRows[seq];
                    const int destRank = capture->tailDevices[seq];
                    if (count > 0 && destRank >= 0 && size_t(destRank) < tpDevices.size()) {
                        const int first = localEnd - count;
                        out.featureSlices.push_back({first, capture->ownerTailOffset[seq], count, destRank});
                    }
                }
            }
        } else {
            auto &features = state.ranks.front().workspace.features;
            for (int layer : draftTargetLayers) {
                auto &backing = features[layer];
                backing.dataType = BFLOAT16;
                backing.UpdateUnitSize();
                backing.Resize({1, total, embed_dim});
                backing.ToDevice(CUDA, {tpDevices.front()}, false);
                backing.Allocate(false);
                auto &view = captures.front().hidden[layer];
                view.FakeFrom(backing, 0);
                view.Resize(backing.dims);
            }
            for (size_t rank = 0; rank < captures.size(); ++rank) {
                auto &out = captures[rank];
                out.peerFeatures = &features;
                const auto &group = state.groups[rank];
                int localEnd = 0;
                for (size_t i = 0; i < group.lengths.size(); ++i) {
                    localEnd += group.lengths[i];
                    const int count = capture->tailRows[group.sequenceIndices[i]];
                    if (count) {
                        const int first = localEnd - count;
                        out.featureSlices.push_back({first, state.rows.localToGlobal[rank][first], count, 0});
                    }
                }
            }
        }
    }
    std::vector<std::vector<CudaDecodeSampling::Request>> samplingRequests;
    bool asyncSampling = graphDecode && state.servingPadded && ownedDecode &&
        distributedSampling && tpServingState && tpServingState->pipelineReady &&
        state.sampling.size() == (size_t)attentionDP;
    if (asyncSampling) {
        samplingRequests.resize(attentionDP);
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        for (int group = 0; group < attentionDP && asyncSampling; ++group) {
            if (samplingRows[group].empty()) continue;
            const bool constrained = std::any_of(samplingRows[group].begin(), samplingRows[group].end(),
                [&](int seq) { return bool(batch->Config(seq).tool_call_grammar); });
            if (!state.sampling[group] || !state.sampling[group]->Supports(samplingRows[group].size(), constrained)) {
                asyncSampling = false; break;
            }
            for (int seq : samplingRows[group]) {
                const auto &cfg = batch->Config(seq);
                auto identity = tpSamplingRequestIds.find(&key(seq, 0));
                if (identity == tpSamplingRequestIds.end() || (cfg.tool_call_token_mask && !cfg.tool_call_grammar) ||
                    cfg.tool_call_name_constraint_enabled || cfg.tool_call_parameter_name_constraint_enabled ||
                    !cfg.tool_call_allowed_token_ids.empty()) {
                    asyncSampling = false; break;
                }
                samplingRequests[group].push_back({identity->second, (uint64_t)key(seq, 0).dims[1] + 1,
                    cfg.top_k <= 1 ? 1.0f : cfg.temperature, cfg.top_p, std::max(1, cfg.top_k)});
                if (cfg.tool_call_grammar) {
                    const auto compiled = cfg.tool_call_grammar->Compile(cfg.tool_call_grammar_state);
                    samplingRequests[group].back().constraint = compiled.first;
                    samplingRequests[group].back().constraintState = compiled.second;
                }
            }
        }
    }
    bool shardedSampling = asyncSampling && !state.samplingShards.empty();
    for (int group = 0; group < attentionDP && shardedSampling; ++group) {
        const auto &requests = samplingRequests[group];
        if (!requests.empty()) shardedSampling = state.sampling[group]->SupportsShardedTopK(requests.size()) &&
            std::all_of(requests.begin(), requests.end(), [](const CudaDecodeSampling::Request &r) {
                return !r.constraint && r.topK > 0 && r.topK <= FastllmCudaLogitsTopKCapacity &&
                    r.temperature > 0.f && std::isfinite(1.f / r.temperature);
            });
    }
    const int samplingSlot = std::max(0, tpServingState ? tpServingState->pipelineOutputSlot : -1);
    const bool pipelined = tpServingState && tpServingState->pipelineOutputSlot >= 0;
    AssertInFastLLM(!pipelined || asyncSampling,
        "Naive DP pipeline sampling admission changed");
    // Ring candidates use the same batched SWA/commit kernels as world TP.
    // A cache without the candidate tail retains chronological verification;
    // CommitTargetCaches restores its ring after accepting the chosen rows.
    bool ringVerify = verifying && tpSwaRingCache &&
        (batch ? std::all_of(batch->lengths.begin(), batch->lengths.end(),
            [](int count) { return count > 0 && count <= 8; }) : total > 0 && total <= 8);
    if (!state.servingPadded && ringVerify && !eagerRingVerified) {
        std::atomic<bool> ringOk{true};
        ForSequenceRanges(tpWorkers, tpDevices, liveRows, true, [&](int begin, int end) {
            for (int seq = begin; seq < end && ringOk.load(std::memory_order_relaxed); ++seq)
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (slidingLayers[layer])
                        for (const Data *root : {&key(seq, layer), &value(seq, layer)})
                            for (const auto &entry : root->multiDeviceDatas)
                                if (entry.second->expansionDims.size() != 3 ||
                                    entry.second->expansionDims[1] < window + (batch ? batch->lengths[seq] : total)) {
                                    ringOk.store(false, std::memory_order_relaxed);
                                    return;
                                }
        });
        ringVerify = ringOk.load(std::memory_order_relaxed);
    }
    if (verifying && tpSwaRingCache && !ringVerify)
        state.runtime.Run([&](int rank, int device) {
            for (int seq : state.groups[topology.AttentionOwner(rank)].sequenceIndices) {
                const int past = key(seq, 0).dims.empty() ? 0 : key(seq, 0).dims[1];
                for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer])
                    FastllmCudaNaiveSwaCacheLayout(*key(seq, layer).multiDeviceDatas.at(device),
                        *value(seq, layer).multiDeviceDatas.at(device), past, false);
            }
        });
    for (auto &feature : captures) feature.ringVerify = ringVerify;
    if (graphDecode && verifying)
        for (auto &rank : tpDecodeState->ranks) rank->features.ringVerify = ringVerify;
    std::vector<FastllmCudaLogitShard> logitShards;
    std::vector<std::vector<FastllmCudaLogitRows>> gatherRows;
    bool eagerBf16Gather = false;
    if (batch && batch->proposals && state.servingPadded &&
        (batch->proposals->rows.empty() || !graphDecode || !tpDecodeState->captured))
        batch->proposals->materialize();
    auto forwardRank = [&](int rank, int device) {
        struct ManagedCaptureScope {
            bool previous = FastllmCudaGraphSetManagedCaptureOnly(true);
            ~ManagedCaptureScope() { FastllmCudaGraphSetManagedCaptureOnly(previous); }
        } managedCapture;
        if (graphDecode && state.servingPadded && tpDecodeState->captured && !tpServingState->preparing)
            state.transfer->PublishReplayRows(rank);
#ifndef USE_ROCM
        TransientAllReduceInputs transient(tpServingState && !tpServingState->preparing && !state.servingPadded);
#endif
        const int group = topology.AttentionOwner(rank);
        auto &local = state.ranks[rank];
        Data logits;
        if (graphDecode) {
            std::optional<FastllmCudaAllocationRecorder> recorder;
            if (state.servingPadded && tpServingState->preparing && tpDecodeState->mode == TPDecodeState::Warm) {
                auto &requests = tpDecodeState->ranks[rank]->captureAllocations;
                requests.clear();
                recorder.emplace(&requests);
            }
            logits = ForwardTensorParallelDecode(rank, inputIds, positions, kv, config,
                nullptr, &captures[rank], nullptr, batch, true);
            if (tpDecodeState->mode == TPDecodeState::Prepare ||
                tpDecodeState->mode == TPDecodeState::Capture) return;
        } else {
            const auto &groupPos = state.groups[group].positions;
            local.positions.dataType = FLOAT32;
            local.positions.UpdateUnitSize();
            local.positions.Resize({1, (int)groupPos.size()});
            local.positions.ToDevice(CUDA, {device}, false);
            if (!groupPos.empty()) {
                local.positions.Allocate(false);
                const size_t posBytes = groupPos.size() * sizeof(float);
                FastllmCudaCopyMtpHostInput(local.positions.cudaData, groupPos.data(), posBytes);
            }
            Data ids;
            Data *input = &ids;
            if (verifying && inputIds.dataDevice == CPU && inputIds.dataType == FLOAT32 &&
                GetCudaEmbedding() && !GetLowMemMode()) {
                input = &local.workspace.inputIds;
                input->dataType = FLOAT32;
                input->UpdateUnitSize();
                input->Resize(inputIds.dims);
                input->ToDevice(CUDA, {device}, false);
                if (inputIds.Count(0)) {
                    input->Allocate(false);
                    FastllmCudaCopyMtpHostInput(input->cudaData, inputIds.cpuData, inputIds.GetBytes());
                }
            } else {
                ids.CopyFrom(inputIds);
            }
            logits = RunTarget(*input, positions, kv, config, &captures[rank], rank,
                embedding.dims.empty() ? nullptr : &embedding, &local.workspace, batch, eagerBf16Gather);
        }
        if (preparingVerify) {
            FastllmCudaSyncCurrentThreadStream();
            return;
        }
        if (!isIntermediateChunkedPrefill) {
            const auto range = tpVocabRanges[rank];
            const size_t bytes = size_t(range.second - range.first) * sizeof(float);
            if (distributedVerification) {
                if (!gatherRows.empty()) {
                    // Each consumer waits for all producers before reading peer logits.
                    if (graphDecode) {
                        FastllmCudaEventRecordCurrentThread(tpDecodeState->ranks[rank]->storage->gatherReady);
                    } else {
                        if (!local.gatherReady) local.gatherReady = FastllmCudaEventCreate();
                        FastllmCudaEventRecordCurrentThread(local.gatherReady);
                    }
                    return;
                }
                if (graphDecode && verifying && weight["lm_head.weight"].dataType == BFLOAT16 &&
                    tpDecodeState->ranks[rank]->storage->buffers.logitsBf16.cudaData) {
                    auto &bufs = tpDecodeState->ranks[rank]->storage->buffers;
                    Data srcView;
                    srcView.FakeFrom(bufs.logitsBf16, 0);
                    srcView.Resize({1, outputRows, range.second - range.first});
                    ToDataType(srcView, bufs.logits, DataType::FLOAT32);
                    logits.FakeFrom(bufs.logits, 0);
                    logits.Resize(srcView.dims);
                }
                std::vector<void *> dst(liveRows);
                std::vector<const void *> src(liveRows);
                std::vector<size_t> dstPitch(liveRows, size_t(vocab) * sizeof(float));
                std::vector<size_t> widths(liveRows, bytes), heights(liveRows);
                int row = 0;
                for (int seq = 0; seq < liveRows; ++seq) {
                    const auto &out = *capture->logitsDestinations[seq];
                    dst[seq] = static_cast<float *>(out.cudaData) + range.first;
                    src[seq] = static_cast<const char *>(logits.cudaData) + size_t(row) * bytes;
                    heights[seq] = out.dims[0];
                    row += batch->lengths[seq];
                }
                AssertInFastLLM(FastllmCudaBatchCopy2DAsyncCurrentThread(dst.data(), src.data(),
                    dstPitch.data(), widths.data(), widths.data(), heights.data(), liveRows),
                    "Naive verification logits redistribution failed");
            } else if (shardedSampling) {
                const int shards = tpDevices.size();
                std::vector<FastllmCudaTopKRow> inputs;
                std::vector<FastllmCudaTopKShard *> destinations;
                inputs.reserve(liveRows); destinations.reserve(liveRows);
                for (int owner = 0; owner < attentionDP; ++owner) {
                    const int leader = topology.groups[topology.attention.at(owner)].ranks.front();
                    auto *inbox = (FastllmCudaTopKShard *)state.samplingShards[leader].received.cudaData;
                    for (size_t row = 0; row < samplingRows[owner].size(); ++row) {
                        inputs.push_back({(float *)logits.cudaData + size_t(samplingRows[owner][row]) *
                            (range.second - range.first), 1.f / samplingRequests[owner][row].temperature});
                        destinations.push_back(inbox + row * shards + rank);
                    }
                }
                auto &s = state.samplingShards[rank];
                AssertInFastLLM(FastllmCudaDispatchLogitsTopK(inputs.data(), destinations.data(), inputs.size(),
                    range.second - range.first, range.first, (FastllmCudaTopKShard *)s.selected.cudaData,
                    s.workspace.cudaData, s.workspace.GetBytes()), "Naive sharded top-k dispatch failed");
            } else if (distributedSampling) {
                std::vector<void *> destinations;
                std::vector<const void *> sources;
                std::vector<size_t> sizes;
                for (int owner = 0; owner < attentionDP; ++owner)
                    for (size_t row = 0; row < samplingRows[owner].size(); ++row) {
                        destinations.push_back((float *)state.samplingLogits[owner].cudaData + row * vocab + range.first);
                        sources.push_back((char *)logits.cudaData + size_t(samplingRows[owner][row]) * bytes);
                        sizes.push_back(bytes);
                    }
                AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    destinations.data(), sources.data(), sizes.data(), sizes.size()),
                    "Naive attention DP logits redistribution failed");
            } else {
                if (graphDecode && verifying && weight["lm_head.weight"].dataType == BFLOAT16 &&
                    tpDecodeState->ranks[rank]->storage->buffers.logitsBf16.cudaData) {
                    auto &bufs = tpDecodeState->ranks[rank]->storage->buffers;
                    Data srcView;
                    srcView.FakeFrom(bufs.logitsBf16, 0);
                    srcView.Resize({1, outputRows, range.second - range.first});
                    ToDataType(srcView, bufs.logits, DataType::FLOAT32);
                    logits.FakeFrom(bufs.logits, 0);
                    logits.Resize(srcView.dims);
                }
                AssertInFastLLM(FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
                    (float *)joined.cudaData + range.first, size_t(vocab) * sizeof(float),
                    logits.cudaData, bytes, bytes, outputRows), "Naive attention DP logits gather failed");
            }
            if (asyncSampling)
                FastllmCudaEventRecordCurrentThread(tpDecodeState->ranks[rank]->storage->gatherReady);
            else FastllmCudaSyncCurrentThreadStream();
        } else if (!captures[rank].peerFeaturesByRank.empty()) {
            FastllmCudaSyncCurrentThreadStream();
        }
    };
    if (graphDecode && tpDecodeState->warmed && !tpDecodeState->captured && !tpDecodeState->disabled &&
        (!tpServingState || !tpServingState->preparing || tpServingState->capturing)) {
        auto &graph = *tpDecodeState;
        // These prewarmed variants share rank buffers and replay serially. Use
        // the same family identity for reservation, capture and pool pinning.
        const void *family = state.servingPadded ? graph.ranks.front()->storage.get() : nullptr;
        FastllmCudaGraphScratchGroup group(family);
        graph.mode = TPDecodeState::Prepare;
        state.runtime.Run(forwardRank);
        state.runtime.Run([&](int rank, int) {
            FastllmCudaGraphScratchGroup group(family);
            auto &r = *graph.ranks[rank];
            r.ok = FastllmCudaGraphPrepareCaptureDevice() &&
                (r.captureAllocations.empty() || FastllmCudaReserveGraphWorkspace(r.captureAllocations));
            r.captureAllocations.clear();
        });
        bool ok = std::all_of(graph.ranks.begin(), graph.ranks.end(), [](const auto &r) { return r->ok; });
        bool pool = ok && FastllmCudaGraphMemoryPoolBegin();
        if (pool) {
            graph.mode = TPDecodeState::Capture;
            // Begin and end on each fixed worker within one dispatch. Runtime
            // completion events must never join an unfinished rank capture.
            std::mutex barrierMutex;
            std::condition_variable barrier;
            int arrived = 0;
            std::vector<int> begun(tpDevices.size(), 0);
            state.runtime.Run([&](int rank, int device) {
                FastllmCudaGraphScratchGroup group(family);
                FastllmCudaClearThreadError();
                begun[rank] = FastllmCudaGraphBeginCapture();
                {
                    std::unique_lock<std::mutex> lock(barrierMutex);
                    if (++arrived == (int)tpDevices.size()) barrier.notify_all();
                    else barrier.wait(lock, [&] { return arrived == (int)tpDevices.size(); });
                }
                // No rank may enter NCCL unless every participant captured.
                if (std::all_of(begun.begin(), begun.end(), [](int value) { return value; }))
                    forwardRank(rank, device);
                else {
                    if (begun[rank]) FastllmCudaGraphEndCapture(&graph.ranks[rank]->graph);
                    graph.ranks[rank]->ok = false;
                }
                FastllmCudaClearThreadError(); FastllmCudaClearLastError();
            });
            ok = FastllmCudaGraphMemoryPoolEnd(graph.reservedPointers);
            ok = ok && std::all_of(graph.ranks.begin(), graph.ranks.end(),
                [](const auto &r) { return r->ok && r->graph; });
            if (ok) {
                state.runtime.Run([&](int rank, int) {
                    auto &r = *graph.ranks[rank];
                    r.ok = FastllmCudaGraphInstantiate(r.graph, &r.exec);
                });
                ok = std::all_of(graph.ranks.begin(), graph.ranks.end(),
                    [](const auto &r) { return r->ok && r->exec; });
            }
        } else ok = false;
        if (!ok) {
            graph.ClearGraphs(); graph.disabled = true;
            graphDecode = false;
            fprintf(stderr, "[Fastllm] Naive attention DP graph unavailable; using eager.\n");
        } else {
            graph.captured = true;
            graph.replicatedLmHead = !graph.ranks.empty() && std::all_of(graph.ranks.begin(), graph.ranks.end(),
                [](const auto &r) { return r->replicatedLmHead; });
        }
    }
    if (state.servingPadded && !graphDecode)
        throw AttentionParallelState::UnsupportedServingLayout{};
    if (graphDecode)
        tpDecodeState->mode = tpDecodeState->captured ? TPDecodeState::Replay : TPDecodeState::Warm;
    if (auto *trace = inference_trace::CurrentForward()) {
        trace->mode = graphDecode && !tpDecodeState->preparedEager
            ? (tpDecodeState->captured ? "cuda_graph" : "graph_warmup") : "eager";
        trace->Mark("graph_capture_reserve_ms");
    }
    struct PendingSampling {
        const std::vector<int> &devices;
        const std::vector<std::shared_ptr<CudaDecodeSampling>> &samplers;
        bool active = false;
        ~PendingSampling() {
            // A partially submitted forward must finish before the scheduler
            // can retire its KV or reuse logits after an exception.
            if (active) {
                for (int device : devices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
                for (const auto &sampler : samplers) if (sampler) sampler->Discard();
            }
        }
    } pendingSampling{tpDevices, state.sampling};
    // Graph-bound and persistent eager verify heads stay live through sampling.
    // Pull each BF16 shard from its producer into the owner's FP32 rows,
    // retaining the FP32 scatter for other layouts.
    if (distributedVerification && !preparingVerify && FastllmCudaPeerAccessInit(tpDevices)) {
        auto buildGatherRows = [&] {
            gatherRows.assign(tpDevices.size(), {});
            int row = 0;
            for (int seq = 0; seq < liveRows; ++seq) {
                const auto &dst = *capture->logitsDestinations[seq];
                const auto owner = dst.dataDeviceIds.size() == 1
                    ? std::find(tpDevices.begin(), tpDevices.end(), dst.dataDeviceIds.front()) : tpDevices.end();
                if (owner == tpDevices.end()) { gatherRows.clear(); break; }
                gatherRows[owner - tpDevices.begin()].push_back({static_cast<float *>(dst.cudaData), row, dst.dims[0]});
                row += batch->lengths[seq];
            }
        };
        const bool replicatedGraphHead = graphDecode && tpDecodeState->captured && tpDecodeState->replicatedLmHead;
        if (replicatedGraphHead) {
            bool ok = true;
            gatherRows.assign(tpDevices.size(), {});
            for (size_t rank = 0; rank < tpDevices.size() && ok; ++rank) {
                const auto &storage = *tpDecodeState->ranks[rank]->storage;
                const auto &head = storage.buffers.logitsBf16;
                const auto &grp = state.groups[rank];
                int localRow = 0;
                for (size_t s = 0; s < grp.sequenceIndices.size(); ++s) {
                    const int seq = grp.sequenceIndices[s];
                    const int len = grp.lengths[s];
                    if (seq < liveRows) {
                        const auto &dst = *capture->logitsDestinations[seq];
                        if (dst.dataDeviceIds.size() != 1 || dst.dataDeviceIds.front() != tpDevices[rank]) { ok = false; break; }
                        gatherRows[rank].push_back({static_cast<float *>(dst.cudaData), localRow, dst.dims[0]});
                    }
                    localRow += len;
                }
                if (!storage.gatherReady || head.dataType != BFLOAT16 || !head.cudaData ||
                    head.expansionBytes < size_t(localRow) * vocab * sizeof(uint16_t)) ok = false;
            }
            if (!ok) gatherRows.clear();
        } else if (graphDecode && tpDecodeState->captured) {
            for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
                const auto &storage = *tpDecodeState->ranks[rank]->storage;
                const auto &head = storage.buffers.logitsBf16;
                const auto range = tpVocabRanges[rank];
                const int width = range.second - range.first;
                if (!storage.gatherReady || head.dataType != BFLOAT16 || !head.cudaData ||
                    head.expansionBytes < size_t(total) * width * sizeof(uint16_t)) break;
                logitShards.push_back({static_cast<const uint16_t *>(head.cudaData), range.first, width});
            }
            if (logitShards.size() == tpDevices.size()) buildGatherRows();
        } else if (!graphDecode && weight["lm_head.weight"].dataType == BFLOAT16) {
            buildGatherRows();
            eagerBf16Gather = !gatherRows.empty();
        }
    }
    if (asyncSampling) {
        pendingSampling.active = true;
        state.runtime.Enqueue(forwardRank);
        state.runtime.Enqueue([&](int rank, int) {
            if (topology.AttentionRank(rank) != 0) return;
            const int group = topology.AttentionOwner(rank);
            if (samplingRows[group].empty()) return;
            // All producers must finish their dense or candidate writes before the owner samples.
            // Waiting only for this owner's model would race peer stores.
            for (const auto &producer : tpDecodeState->ranks)
                FastllmCudaCurrentThreadStreamWaitEvent(producer->storage->gatherReady);
            AssertInFastLLM(state.sampling[group]->Submit(samplingRequests[group], samplingSlot, shardedSampling),
                "Naive attention DP sampling admission changed after submission");
        });
    } else if (!gatherRows.empty()) {
        const auto *events = (state.servingPadded || eagerBf16Gather) && batch && batch->proposals
            ? &batch->proposals->logitsReady : nullptr;
        bool deferred = events && events->size() == gatherRows.size();
        for (size_t rank = 0; deferred && rank < gatherRows.size(); ++rank)
            deferred = gatherRows[rank].empty() || (*events)[rank];
        state.runtime.Enqueue(forwardRank);
        if (eagerBf16Gather) {
            logitShards.reserve(tpDevices.size());
            for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
                const auto &head = state.ranks[rank].workspace.logitsBf16;
                const auto range = tpVocabRanges[rank];
                const int width = range.second - range.first;
                AssertInFastLLM(state.ranks[rank].gatherReady && head.dataType == BFLOAT16 && head.cudaData &&
                    head.expansionBytes >= size_t(total) * width * sizeof(uint16_t),
                    "Naive eager verification BF16 logits unavailable");
                logitShards.push_back({static_cast<const uint16_t *>(head.cudaData), range.first, width});
            }
        }
        const bool replicatedGraphHead = graphDecode && tpDecodeState->captured && tpDecodeState->replicatedLmHead;
        auto gather = [&](int rank, int) {
            const auto &rows = gatherRows[rank];
            if (rows.empty()) return;
            const bool rawBf16 = capture && capture->rawBf16Logits;
            if (replicatedGraphHead) {
                FastllmCudaCurrentThreadStreamWaitEvent(tpDecodeState->ranks[rank]->storage->gatherReady);
                const FastllmCudaLogitShard localShard{
                    static_cast<const uint16_t *>(tpDecodeState->ranks[rank]->storage->buffers.logitsBf16.cudaData),
                    0, vocab};
                AssertInFastLLM((rawBf16 ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                    &localShard, 1, rows.data(), rows.size(), vocab),
                    "Naive replicated verification logits gather failed");
            } else {
                if (graphDecode) {
                    for (const auto &producer : tpDecodeState->ranks)
                        FastllmCudaCurrentThreadStreamWaitEvent(producer->storage->gatherReady);
                } else {
                    for (const auto &producer : state.ranks)
                        FastllmCudaCurrentThreadStreamWaitEvent(producer.gatherReady);
                }
                // Rotate shards by rank so each GPU starts on its local shard and
                // traverses peers in a conflict-free ring without NVLink incast.
                std::vector<FastllmCudaLogitShard> rotated(logitShards.size());
                const size_t nShards = logitShards.size();
                for (size_t i = 0; i < nShards; ++i)
                    rotated[i] = logitShards[(size_t(rank) + i) % nShards];
                AssertInFastLLM((rawBf16 ? FastllmCudaGatherBf16LogitsRaw : FastllmCudaGatherBf16Logits)(
                    rotated.data(), rotated.size(), rows.data(), rows.size(), vocab),
                    "Naive verification logits gather failed");
            }
            if (deferred) FastllmCudaEventRecordCurrentThread((*events)[rank]);
        };
        if (deferred) {
            state.runtime.Enqueue(gather);
            capture->ownerLogitsReady = *events;
            if (graphDecode) {
                capture->ownerFeaturesReady.resize(tpDecodeState->ranks.size());
                for (size_t r = 0; r < tpDecodeState->ranks.size(); ++r)
                    capture->ownerFeaturesReady[r] = tpDecodeState->ranks[r]->storage->gatherReady;
            }
        } else state.runtime.Run(gather);
    } else if (pdPrefillOnly && !graphDecode && !verifying && batch && !batch->Decode() &&
               AttentionTPSize() == 1 && !sparseKv && !hostPrefixCache && !tpPagedCaches.empty()) {
        auto run = [&] { state.runtime.Run(forwardRank); };
        RunWithPDPrefillLookahead(run, [&](const auto &rows, int spare) { PreparePDPrefillTables(rows, spare); },
                                  !HasSeparateIndexer() && !kvMemConfig.enabled);
    } else state.runtime.Run(forwardRank);
    if (graphDecode) {
        tpDecodeState->warmed = true;
        if (!std::all_of(tpDecodeState->ranks.begin(), tpDecodeState->ranks.end(),
            [](const auto &r) { return r->ok; })) tpDecodeState->disabled = true;
    }
    // Commit local and root metadata together, before recording prefix windows.
    // Each worker owns whole requests; no root can race another rank's update.
    // A graph verification writes candidate payload only. Its consumer publishes
    // the accepted length once, after the acceptance decision.
    const bool deferredVerify = ownedVerify && graphDecode && ringVerify && !preparingVerify;
    const bool committedMetadata = deferredVerify || (!verifying && graphDecode && bindingsUnchanged &&
        state.plan.AdvanceMetadata(window));
    if (!committedMetadata) ForSequenceRanges(tpWorkers, tpDevices, sequences, true, [&](int begin, int end) {
        for (int seq = begin; seq < end; ++seq) {
            if (state.servingPadded && seq >= state.servingLiveRows) continue;
            if (!verifying && graphDecode && !retained.empty() && retained[seq] >= 0 &&
                state.plan.requests[seq].length >= window - 1 && !state.plan.lengthFields[seq].empty()) {
                state.plan.AdvanceRow(seq);
                continue;
            }
            const int oldLength = graphDecode ? key(seq, 0).dims[1] : 0;
            const int count = state.verifyLengths ? state.verifyLengths->at(seq) : batch ? batch->lengths[seq] : total;
            for (int layer = 0; layer < block_cnt; ++layer) {
                // A saturated sliding window keeps its descriptor shape. Only
                // skip it when the owned plan survived reservation unchanged.
                if (graphDecode && bindingsUnchanged && slidingLayers[layer] && oldLength >= window - 1)
                    continue;
                const auto &cfg = slidingLayers[layer] ? sliding : full;
                const int length = slidingLayers[layer] ?
                    (verifying ? std::min(oldLength, window - 1) + count :
                        std::min(oldLength + count, window - 1)) : oldLength + count;
                for (int part = 0; part < 2; ++part) {
                    Data &root = part ? value(seq, layer) : key(seq, layer);
                    if (graphDecode) for (auto &entry : root.multiDeviceDatas) {
                        FastllmNaiveResizeKVLength(*entry.second, length, entry.second->dims[2]);
                        if (entry.second->isPagedKVCache)
                            entry.second->lastPageLen = length ? (length - 1) % entry.second->pageLen + 1 : 0;
                    }
                    const auto &local = root.multiDeviceDatas.size() == 1
                        ? *root.multiDeviceDatas.begin()->second
                        : *root.multiDeviceDatas.at(root.dataDeviceIds.front());
                    const int width = cfg.kvHeads * (part ? cfg.valueDim : cfg.headDim) +
                        (!part && !slidingLayers[layer] ? PackedIndexerWidth() : 0);
                    FastllmNaiveResizeKVLength(root, local.dims[1], width);
                    if (root.expansionDims.size() == 3) {
                        root.expansionDims[0] = 1;
                        root.expansionDims[1] = local.expansionDims[1];
                        root.expansionDims[2] = width;
                    } else root.expansionDims = {1, local.expansionDims[1], width};
                }
            }
        }
    });
    if (graphDecode && recording) {
        state.runtime.Run([&](int rank, int device) {
            PrefixWindowCopies copies;
            for (int seq : state.groups[topology.AttentionOwner(rank)].sequenceIndices)
                for (const auto &snapshot : prefixes[seq])
                    for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer]) {
                        Data &k = *key(seq, layer).multiDeviceDatas.at(device);
                        Data &v = *value(seq, layer).multiDeviceDatas.at(device);
                        int rows = std::min(snapshot->length, window - 1);
                        AppendPrefixWindowCopies(copies, *snapshot, rank, layer, k, v,
                            tpSwaRingCache ? snapshot->length - rows : k.dims[1] - rows, tpSwaRingCache);
                    }
            copies.Submit();
            FastllmCudaSyncCurrentThreadStream();
        });
    }
    if (recording) for (int seq = 0; seq < liveRows; ++seq)
        FinishPrefixSnapshots(key(seq, 0), prefixes[seq], (batch ? batch->lengths[seq] : total) > 1);
    if (ownedDecode) {
        if ((!bindingsUnchanged && retained.empty()) || !graphDecode) state.plan.lengthFields.clear();
        if (graphDecode && (!verifying || deferredVerify) && (state.plan.lengthFields.empty() || !retained.empty())) {
            state.plan.lengthFields.resize(liveRows);
            bool safe = true;
            for (int seq = 0; seq < liveRows; ++seq) {
                if (!state.plan.lengthFields[seq].empty()) continue;
                for (int layer = 0; layer < block_cnt; ++layer) if (!slidingLayers[layer])
                    for (Data *root : {&key(seq, layer), &value(seq, layer)}) {
                        auto remember = [&](Data &data) {
                            if (data.dims.size() != 3 ||
                                !FastllmNaiveCanResizeKVLength(data, data.dims[1], data.dims[2]) ||
                                (data.isPagedKVCache && data.pageLen <= 0)) { safe = false; return; }
                            state.plan.lengthFields[seq].push_back({&data.dims[1],
                                data.isPagedKVCache ? &data.lastPageLen : nullptr, data.pageLen});
                        };
                        remember(*root);
                        for (auto &entry : root->multiDeviceDatas) remember(*entry.second);
                    }
            }
            if (!safe) state.plan.lengthFields.clear();
        }
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        state.plan.kvType = kvCacheDataType;
        state.plan.valid = state.plan.Remember(*batch,
            tpCacheEpoch.load(std::memory_order_relaxed), tpRequestIds, liveRows,
            reservationLimits.empty() ? nullptr : &reservationLimits);
        state.plan.graph = graphDecode && tpDecodeState->captured && !tpDecodeState->disabled
            ? tpDecodeState : std::shared_ptr<TPDecodeState>();
    } else if (eagerVerifyCandidate && !graphDecode) {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        auto &cache = state.eagerVerify;
        cache.kvType = kvCacheDataType;
        cache.epoch = tpCacheEpoch.load(std::memory_order_relaxed);
        cache.ringVerify = ringVerify;
        cache.lengths = batch->lengths;
        cache.seqOffsets.resize(liveRows);
        int off = 0;
        for (int seq = 0; seq < liveRows; ++seq) {
            cache.seqOffsets[seq] = off;
            off += batch->lengths[seq];
        }
        bool ok = true;
        cache.entries.resize(liveRows);
        for (int seq = 0; seq < liveRows; ++seq) {
            const Data &root = key(seq, 0);
            auto id = tpRequestIds.find(&root);
            if (id == tpRequestIds.end() || root.dims.size() != 3 || !root.multiDeviceData) {
                ok = false; break;
            }
            const int owner = AttentionParallelState::RequestPlan::Request::Owner(root);
            const int limit = !reservationLimits.empty() ? reservationLimits[seq] :
                (eagerVerifyHit ? cache.entries[seq].reservedUntil : max_positions);
            cache.entries[seq] = {&root, id->second, owner, limit};
        }
        cache.valid = ok;
    }
    if (capture) {
        capture->ringVerify = ringVerify;
        capture->hidden = std::move(captures.front().hidden);
        capture->prefixes = std::move(prefixes);
    }
    if (isIntermediateChunkedPrefill || distributedVerification || preparingVerify) return output;
    if (distributedSampling) {
        if (asyncSampling) {
            if (!pipelined) {
                selection->sampledTokens.resize(liveRows);
                for (int group = 0; group < attentionDP; ++group) {
                    if (samplingRows[group].empty()) continue;
                    auto tokens = state.sampling[group]->Collect(samplingSlot);
                    for (size_t row = 0; row < tokens.size(); ++row)
                        selection->sampledTokens[samplingRows[group][row]] = tokens[row];
                }
            }
            // In pipeline mode TargetDecodePipeline owns collection/draining;
            // do not allocate an unused host result on each submitted step.
            pendingSampling.active = false;
            return output;
        }
        selection->sampledTokens.resize(liveRows);
        state.runtime.Run([&](int rank, int) {
            if (topology.AttentionRank(rank) != 0) return;
            const int group = topology.AttentionOwner(rank);
            const auto &rows = samplingRows[group];
            if (rows.empty()) return;
            std::vector<GenerationConfig> configs;
            for (int seq : rows) configs.push_back(batch ? batch->Config(seq) : config);
            auto tokens = SampleCudaLogits(state.samplingLogits[group], configs);
            for (size_t row = 0; row < rows.size(); ++row) selection->sampledTokens[rows[row]] = tokens[row];
        });
        return output;
    }
    FastllmCudaSetDevice(tpDevices.front());
    if (selection && selection->cudaSampling && !selection->cudaLogits) {
        Data logits;
        logits.FakeFrom(joined, 0); logits.Resize({liveRows, vocab});
        selection->sampledTokens = SampleCudaLogits(logits, batch
            ? std::vector<GenerationConfig>(batch->configs.begin(), batch->configs.begin() + liveRows)
            : std::vector<GenerationConfig>{config});
        return output;
    }
    if (state.servingPadded) {
        output.FakeFrom(joined, 0); output.Resize(joined.dims);
    } else output.CopyFrom(joined);
    if (!(selection && selection->cudaLogits)) output.ToDevice(CPU);
    return output;
#endif
}
