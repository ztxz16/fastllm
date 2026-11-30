#include "models/naive_n05_flash.h"
#include "models/mimo_tool_grammar.h"
#include "pd.h"
#include "utils/decode_graph.h"
#include "utils/utils.h"
#include <array>
#include <cstdlib>
#include <unordered_set>
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#endif

namespace fastllm {

bool NaiveN05FlashModel::DeviceContinuationEnabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FASTLLM_DSPARK_DEVICE_CONTINUATION");
        return value && std::string(value) == "1";
    }();
    return enabled;
}

int NaiveN05FlashModel::VerifiedDecodeWidth() const {
#ifdef USE_CUDA
    static const bool enabled = [] {
        const char *value = std::getenv("FASTLLM_DSPARK_DECODE_OVERLAP");
        return value && std::string(value) == "1";
    }();
    if (enabled && draftEnabled && attentionDP > 1 && GetFastllmEnv().cudaGraph &&
        draftConfidenceThreshold == 0 && tpServingState && !isIntermediateChunkedPrefill)
        return draftTokens + 1;
#endif
    return 0;
}

bool NaiveN05FlashModel::RunVerifiedDecode(const std::vector<ResponseContext *> &contexts,
        std::unique_lock<std::mutex> &lock, int totalLimit, long long budget,
        long long *generated, std::chrono::system_clock::time_point *lastLog) {
    // A warm decode row has stable KV ownership until this scheduler publishes
    // its terminal status. Prefill, first handoff, history-dependent sampling and
    // special output modes retain the normal scheduler's admission/commit path.
    const int width = VerifiedDecodeWidth();
    if (!width || contexts.size() < 2) return false;
    const bool prepareReceives = IsPDDecode() && attentionParallel && !sparseKv && !tpPagedCaches.empty();
    bool hasTransfer = std::any_of(responseContextDict.dicts.begin(), responseContextDict.dicts.end(),
        [](const auto &entry) { return !entry.second->isEnding && entry.second->HasPendingPD(); });
    if (hasTransfer && !prepareReceives) return false;
    GraphCaptureScope capturePolicy(false);
    auto canJoin = [](const ResponseContext &ctx) {
        const auto &cfg = ctx.generationConfig;
        const bool receivedPrompt = !ctx.replayingKV && !ctx.curTokens && ctx.pdPending &&
            !ctx.HasPendingPD() && ctx.preTokens > 0;
        return (!ctx.NeedsPrefill() || receivedPrompt) && ctx.currentTokens.size() == 1 && ctx.multimodalInput.empty() &&
            ctx.intParams.count("promptLen") && ctx.intParams.count("index") && !cfg.NeedsTokenHistory() &&
            !cfg.output_logits && cfg.prefill_chunk_remaining < 0 && cfg.tool_call_allowed_token_ids.empty() &&
            (cfg.tool_call_grammar || (!cfg.tool_call_token_mask && !cfg.tool_call_name_constraint_enabled &&
             !cfg.tool_call_parameter_name_constraint_enabled && !cfg.tool_call_content_sampling_enabled));
    };
    for (const auto *ctx : contexts) if (!canJoin(*ctx)) return false;

    struct Ticket {
        std::vector<ResponseContext *> owners;
        std::vector<int> first, grammarState;
        std::vector<std::vector<int>> suffix;
    };
    std::array<Ticket, 2> tickets;
    // Positions are borrowed by Data views. Reserve the entire allowed batch so
    // an arriving row cannot invalidate the pointers of existing graph rows.
    const size_t capacity = prepareReceives && maxBatch > 0 ? std::max(contexts.size(), size_t(maxBatch)) : contexts.size();
    std::vector<ResponseContext *> active;
    std::vector<GenerationConfig> configs;
    std::vector<float> ids, positions;
    std::vector<Data> positionStorage;
    std::vector<Data *> positionViews;
    std::vector<std::pair<Data *, Data *>> kv;
    std::vector<int> lengths;
    std::vector<size_t> vacated;
    active.reserve(capacity);
    configs.reserve(capacity);
    ids.reserve(capacity);
    positions.reserve(capacity);
    positionStorage.reserve(capacity);
    positionViews.reserve(capacity);
    kv.reserve(capacity * block_cnt);
    lengths.reserve(capacity);
    auto appendRow = [&](ResponseContext *ctx) {
        const size_t row = active.size();
        active.push_back(ctx);
        configs.push_back(ctx->generationConfig);
        if (configs.back().tool_call_grammar) PrepareToolCallConstraint(ctx, configs.back());
        ids.push_back(ctx->currentTokens.front());
        positions.push_back(ctx->intParams.at("promptLen") + ctx->intParams.at("index"));
        if (row == positionStorage.size())
            positionStorage.emplace_back(FLOAT32, std::vector<int>{1, 1}, DataDevice::CPU, &positions[row]);
        positionViews.push_back(&positionStorage[row]);
        lengths.push_back(1);
        for (auto &pair : ctx->pastKeyValues) kv.emplace_back(&pair.first, &pair.second);
    };
    for (auto *ctx : contexts) appendRow(ctx);
    struct FinishedRow {
        ResponseContext *owner;
        int first;
        std::vector<int> suffix;
    };
    // An unpublished terminal request is still owned by the dictionary. Its
    // row has left the next forward, so release its pages while that forward runs.
    std::vector<FinishedRow> finished;
    auto publishFinished = [&] {
        for (auto &row : finished) {
            auto *ctx = row.owner;
            if (ctx->isAbort) continue;
            auto commit = [&](int token) {
                ++ctx->intParams.at("index");
                ++ctx->preTokens;
                if (generated) ++*generated;
                CommitGeneratedToken(*ctx, token, totalLimit);
            };
            commit(row.first);
            for (int token : row.suffix) commit(token);
            ctx->pdPending.reset();
            OnResponseContextFinished(ctx);
        }
        if (!finished.empty()) NotifyResponseReady();
        finished.clear();
    };
    auto publish = [&](Ticket &ticket) {
        publishFinished();
        if (ticket.owners.empty()) return;
        for (size_t i = 0; i < ticket.owners.size(); ++i) {
            auto *ctx = ticket.owners[i];
            if (!ctx || ctx->isAbort) continue;
            const auto &tail = ticket.suffix[i];
            const int count = 1 + (int)tail.size();
            ctx->allTokens.push_back(ticket.first[i]);
            ctx->allTokens.insert(ctx->allTokens.end(), tail.begin(), tail.end());
            ctx->resultTokenQueue.push(ticket.first[i]);
            for (int token : tail) ctx->resultTokenQueue.push(token);
            ctx->currentTokens.front() = ctx->allTokens.back();
            ctx->preTokens += count;
            ctx->curTokens += count;
            ctx->intParams.at("index") += count;
            if (ctx->generationConfig.tool_call_grammar) {
                ctx->generationConfig.tool_call_grammar_state = ticket.grammarState[i];
                ctx->generationConfig.tool_call_token_mask.reset();
            }
            if (generated) *generated += count;
        }
        ticket.owners.clear();
        NotifyResponseReady();
    };

    const bool privateRoster = DeviceContinuationEnabled() && prepareReceives &&
        AttentionTPSize() == 1 && !HasPDResidentPrefixCache();
    if (hasTransfer && !privateRoster) budget = std::min(budget, 16LL * width);
    int lastPrivateReceive = -1;
    int lastPrivateSubmission = -1;
    static const bool traceScheduler = std::getenv("FASTLLM_DSPARK_TRACE_SCHEDULER") != nullptr;
    bool running = !isFree;
    auto observedGeneration = responseContextDict.nextGeneration;
    lock.unlock();
    std::unique_lock<std::mutex> forward(forwardLocker);
    std::vector<int> staged;
    std::vector<std::pair<int, uint64_t>> admitted;
    std::vector<std::pair<int, uint64_t>> pendingAdmission;
    std::shared_ptr<SubmittedDraftBatch> submitted;
    std::vector<int> synchronousResult;
    auto noteOwner = [&](const ResponseContext &ctx) {
        if (!privateRoster || ctx.pastKeyValues.empty()) return;
        auto lease = std::static_pointer_cast<WindowLease>(ctx.pastKeyValues.front().first.kvStorageOwner);
        if (!lease || lease->slots != activeWindowSlots || lease->id < 0) return;
        const int rank = lease->id % attentionDP;
        std::lock_guard<std::mutex> guard(historyMutex);
        const auto it = draftContexts.find(&ctx.pastKeyValues);
        if (it == draftContexts.end() || !it->second || it->second->deviceRank != rank ||
            it->second->committed <= 0 || !it->second->pending.empty() || ctx.currentTokens.size() != 1) return;
        if (verifiedDraftArrivals.empty()) verifiedDraftArrivals.resize(attentionDP);
        auto &arrivals = verifiedDraftArrivals[rank];
        auto cfg = ctx.generationConfig;
        if (cfg.tool_call_grammar) PrepareToolCallConstraint(cfg);
        const float temperature = !cfg.IsSimpleGreedy() && !cfg.output_token_least &&
            SupportsCudaRejectionSampling(cfg) ? cfg.temperature : -1.f;
        arrivals.push_back({&ctx.pastKeyValues, it->second, lease, int(ctx.currentTokens.front()), it->second->committed + 1, temperature,
                            cfg.tool_call_grammar, cfg.tool_call_grammar_state});
    };
    bool nextSubmitted = false;
    int slot = 0;
    try {
        for (;;) {
            Ticket &previous = tickets[1 - slot], &result = tickets[slot];
            const char *schedulerReason = nullptr;
            bool stagedDuringVerify = false, haveRoster = false, retirePendingAbort = false;
            std::vector<char> aborted;
            std::vector<ResponseContext *> available;
            staged.clear();
            admitted.clear();
            std::function<void()> collectPrevious = [&] {
                if (haveRoster || (previous.owners.empty() && !prepareReceives)) return;
                std::unique_lock<std::mutex> publication(*lock.mutex());
                publish(previous);
                // The target has submitted all ranks. Private receiver storage can
                // now be adopted without submitting work to its active workers.
                if (prepareReceives && (hasTransfer || observedGeneration != responseContextDict.nextGeneration)) {
                    auto prepare = [&] {
                        if (privateRoster) {
                            ReapPDReceiversLocked();
                            FlushPDAnnouncements();
                        }
                        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
                        if (privateRoster) {
                            // Consume completed transfers first. Reservation retries on a full
                            // owner must not hide the completions that release its staging space.
                            // Rotate both cursors independently while the target graph runs.
                            using Clock = std::chrono::steady_clock;
                            auto &entries = responseContextDict.dicts;
                            auto visitPending = [&](int &cursor, Clock::time_point until, auto visit) {
                                auto it = entries.upper_bound(cursor);
                                for (size_t left = entries.size(); left; --left) {
                                    if (it == entries.end()) it = entries.begin();
                                    auto [handle, ctx] = *it++;
                                    cursor = handle;
                                    if (!ctx->isEnding && !ctx->isAbort && ctx->HasPendingPD())
                                        visit(handle, *ctx);
                                    if (Clock::now() >= until) break;
                                }
                            };
                            visitPending(lastPrivateReceive, deadline - std::chrono::milliseconds(2),
                                [&](int handle, ResponseContext &ctx) {
                                    if (StageReadyPDReceive(ctx)) staged.push_back(handle);
                                });
                            visitPending(lastPrivateSubmission, deadline, [&](int, ResponseContext &ctx) {
                                if (ctx.NeedsPDSubmission()) PreparePendingPD(&ctx);
                            });
                            std::sort(staged.begin(), staged.end());
                        } else if (stagedDuringVerify) {
                            for (const auto &entry : responseContextDict.dicts)
                                if (!entry.second->isEnding && !entry.second->isAbort &&
                                    StageReadyPDReceive(*entry.second))
                                    staged.push_back(entry.first);
                            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
                        }
                        bool pending = false;
                        for (const auto &entry : responseContextDict.dicts) {
                            auto *c = entry.second;
                            if (c->isEnding) continue;
                            if (privateRoster && CanRetireAbortedPDReceive(*c)) {
                                retirePendingAbort = true;
                                continue;
                            }
                            if (c->isAbort && DeviceContinuationEnabled() && !c->HasPendingPD() &&
                                !HasPDResidentPrefixCache()) continue;
                            if (c->isAbort || (c->generation > observedGeneration && !c->HasPendingPD())) {
                                schedulerReason = "abort or non-PD arrival";
                                continue;
                            }
                            if (!c->HasPendingPD()) continue;
                            pending = true;
                            if (!privateRoster && c->NeedsPDSubmission() && std::chrono::steady_clock::now() < deadline)
                                PreparePendingPD(c);
                            if (c->isEnding || (privateRoster && !c->NeedsPDSubmission() &&
                                !c->IsPDTransferPending() && !CanStageNextVerify(*c) &&
                                !std::binary_search(staged.begin(), staged.end(), entry.first))) schedulerReason = "receive needs general import";
                        }
                        hasTransfer = pending;
                    };
                    stagedDuringVerify = AttentionTPSize() == 1;
                    if (stagedDuringVerify) {
                        // The scheduler's per-thread stream may already wait on
                        // target verification. New page-table uploads and private
                        // SWA copies complete on a separate per-thread stream.
                        // The scheduler still owns both model locks until Run joins.
                        static thread_local PersistentWorkerGroup receiverLane;
                        static const std::vector<int> workerKey{0};
                        std::vector<std::exception_ptr> errors(1);
                        receiverLane.Run(workerKey, [&](int) { prepare(); }, errors);
                        if (errors.front()) std::rethrow_exception(errors.front());
                    } else {
                        prepare();
                    }
                    for (int handle : staged) {
                        auto *ctx = responseContextDict.dicts.at(handle);
                        if (!PublishStagedPDReceive(*this, *ctx, totalLimit, forward)) continue;
                        if (ctx->isEnding) {
                            // A first token can finish this request before any target uses its
                            // slot. Its normal retirement leaves the running cohort intact.
                            OnResponseContextFinished(ctx);
                        } else if (!canJoin(*ctx)) schedulerReason = "ineligible published arrival";
                        else {
                            noteOwner(*ctx);
                            admitted.emplace_back(handle, ctx->generation);
                        }
                    }
                    observedGeneration = responseContextDict.nextGeneration;
                }
                if (privateRoster) {
                    // A client can mark a live request aborted, but only the
                    // scheduler makes it terminal. Snapshot cancellation under
                    // the dictionary lock; a later cancel is collected next turn.
                    aborted.reserve(active.size());
                    for (const auto *ctx : active) aborted.push_back(ctx->isAbort);
                    auto resolve = [&](const auto &items) {
                        for (const auto &[handle, gen] : items) {
                            auto it = responseContextDict.dicts.find(handle);
                            if (it == responseContextDict.dicts.end() || it->second->generation != gen) continue;
                            if (it->second->isEnding || it->second->isAbort) schedulerReason = "cancelled admitted arrival";
                            else available.push_back(it->second);
                        }
                    };
                    resolve(pendingAdmission);
                    resolve(admitted);
                    running = !isFree;
                    haveRoster = true;
                }
            };
            // An arrival may miss the device submission in its first round. The next
            // submitted frame must include that identity or use normal mixed admission.
            deferredVerifyKeys.clear();
            if (!pendingAdmission.empty() && privateRoster)
                for (const auto &rank : verifiedDraftArrivals) for (const auto &r : rank)
                    deferredVerifyKeys.insert(&r.cache->front().first);
            canQueueAnotherVerify = running && budget >= 2LL * width && deferredVerifyKeys.size() == pendingAdmission.size();
            verifiedResultConsumer = &collectPrevious;
            if (nextSubmitted) {
                if (submitted) {
                    result.first = ReceiveDraftBatch(submitted);
                    submitted.reset();
                } else {
                    collectPrevious();
                    result.first = std::move(synchronousResult);
                }
                nextSubmitted = false;
            } else {
                Data input(FLOAT32, {1, (int)active.size()}, ids);
                result.first = ForwardDraftBatch((int)active.size(), input, positionViews, lengths,
                                                 kv, configs, LastTokensManager(), nullptr);
            }
            verifiedResultConsumer = nullptr;
            canQueueAnotherVerify = false;
            if (!haveRoster) {
                lock.lock();
                publish(previous);
                running = !isFree;
            }
            result.owners = active;
            if (!TakeVerifiedSuffixes(active, result.first, totalLimit, result.suffix))
                throw std::runtime_error("DSpark verification returned an incomplete batch.");
            result.grammarState.resize(active.size());
            size_t live = 0;
            bool retired = false, sawAbort = false;
            std::unordered_set<ResponseContext *> cancelled;
            vacated.clear();
            for (size_t row = 0; row < active.size(); ++row) {
                auto *ctx = active[row];
                if (haveRoster ? aborted[row] : ctx->isAbort) {
                    if (DeviceContinuationEnabled() && !ctx->HasPendingPD() && !HasPDResidentPrefixCache())
                        cancelled.insert(ctx);
                    else sawAbort = true;
                    result.owners[row] = nullptr;
                    active[row] = nullptr;
                    vacated.push_back(row);
                    retired = true;
                    continue;
                }
                const auto &tail = result.suffix[row];
                const int count = 1 + (int)tail.size();
                const int last = tail.empty() ? result.first[row] : tail.back();
                auto &cfg = configs[row];
                const bool terminal = last == eos_token_id || eos_token_ids.count(last) ||
                    cfg.stop_token_ids.count(last) ||
                    (cfg.output_token_limit > 0 && ctx->curTokens + count >= cfg.output_token_limit) ||
                    ctx->allTokens.size() + count >= size_t(totalLimit > 0 ? std::min(totalLimit, max_positions) : max_positions);
                if (terminal) {
                    finished.push_back({ctx, result.first[row], std::move(result.suffix[row])});
                    if (!prepareReceives || HasPDResidentPrefixCache()) publishFinished();
                    result.owners[row] = nullptr;
                    active[row] = nullptr;
                    vacated.push_back(row);
                    retired = true;
                    continue;
                }
                if (cfg.tool_call_grammar) {
                    AdvanceToolCallGrammar(cfg, result.first[row]);
                    for (int token : tail) AdvanceToolCallGrammar(cfg, token);
                    result.grammarState[row] = cfg.tool_call_grammar_state;
                    cfg.tool_call_token_mask = cfg.tool_call_grammar->Mask(cfg.tool_call_grammar_state);
                }
                ids[row] = last;
                positions[row] += count;
                ++live;
            }
            // Keep other rows at the same host indices. Moving only tail survivors
            // preserves the bindings and KV pointer lists of the untouched rows.
            size_t donor = active.size();
            for (size_t hole : vacated) {
                if (hole >= live) break;
                do { --donor; } while (!active[donor]);
                active[hole] = active[donor];
                ids[hole] = ids[donor];
                positions[hole] = positions[donor];
                configs[hole] = std::move(configs[donor]);
                std::copy_n(kv.begin() + donor * block_cnt, block_cnt, kv.begin() + hole * block_cnt);
            }
            active.resize(live);
            ids.resize(live);
            positions.resize(live);
            configs.resize(live);
            lengths.resize(live);
            kv.resize(live * block_cnt);
            positionViews.resize(live);
            auto retireCancelled = [&] {
                if (cancelled.empty() && !retirePendingAbort) return;
                // Recheck live handles under the dictionary lock after submitting the
                // next target. Published rows retain their GPU fence. An unopened
                // receive drops its context here; FastKV still owns its storage and
                // admission credit until the transfer completes or drains.
                std::vector<int> handles;
                for (const auto &entry : responseContextDict.dicts)
                    if (cancelled.count(entry.second) ||
                        (retirePendingAbort && CanRetireAbortedPDReceive(*entry.second)))
                        handles.push_back(entry.first);
                for (int handle : handles) {
                    auto *ctx = responseContextDict.dicts.at(handle);
                    ctx->TryRecord(this);
                    RemoveResponseContext(handle);
                }
            };
            budget -= width;
            if (retired) NotifyResponseReady();
            if (!haveRoster && prepareReceives && responseContextDict.nextGeneration != observedGeneration) {
                for (const auto &entry : responseContextDict.dicts) {
                    const auto *ctx = entry.second;
                    if (ctx->isEnding || ctx->generation <= observedGeneration) continue;
                    if (privateRoster && CanRetireAbortedPDReceive(*ctx)) retirePendingAbort = true;
                    else if (ctx->isAbort || !ctx->HasPendingPD()) schedulerReason = "arrival without private roster";
                    else hasTransfer = true;
                }
                observedGeneration = responseContextDict.nextGeneration;
            }
            if (hasTransfer && !privateRoster) budget = std::min(budget, 16LL * width);
            // Private admission and completed transfers both receive a fair poll on
            // each target. Capacity pressure alone needs no global admission pass.
            // Non-private imports, cancellation, and failed transfers still yield.
            // The last GPU forward is complete. Import ready private receivers
            // with the existing PD commit path, keeping the warm row table alive.
            // The dictionary lock protects membership across the forward-lock handoff.
            // A cancellation may arrive after publication and before verify ends.
            // Resolve the dictionary handle again before including it in a graph.
            pendingAdmission.insert(pendingAdmission.end(), admitted.begin(), admitted.end());
            // A target already on the device has an immutable row table. An
            // arrival goes into the first unsubmitted batch, with all survivors.
            // A waiting arrival prevents submitting a second generation ahead.
            std::set<const Data *> queuedArrivals;
            const bool alreadySubmitted = DeviceContinuationEnabled() && HasQueuedVerification(queuedArrivals);
            if (haveRoster) for (auto *ctx : available) {
                if (alreadySubmitted && !queuedArrivals.count(&ctx->pastKeyValues.front().first)) continue;
                if (active.size() == capacity) { schedulerReason = "full roster"; break; }
                appendRow(ctx);
            }
            if (!alreadySubmitted && !haveRoster) for (const auto &[handle, generation] : pendingAdmission) {
                auto it = responseContextDict.dicts.find(handle);
                if (it == responseContextDict.dicts.end() || it->second->generation != generation) continue;
                auto *ctx = it->second;
                if (ctx->isEnding || ctx->isAbort || active.size() == capacity) {
                    schedulerReason = "ineligible deferred arrival";
                    continue;
                }
                appendRow(ctx);
            }
            if (!alreadySubmitted) {
                pendingAdmission.clear();
                if (privateRoster) {
                    std::lock_guard<std::mutex> guard(historyMutex);
                    verifiedDraftArrivals.clear();
                }
            } else if (!queuedArrivals.empty()) {
                // Later handoffs stay pending. Only the identities captured by the submitted graph enter this frame.
                std::lock_guard<std::mutex> guard(historyMutex);
                std::set<uint64_t> consumed;
                for (const auto *ctx : available)
                    if (queuedArrivals.count(&ctx->pastKeyValues.front().first)) consumed.insert(ctx->generation);
                pendingAdmission.erase(std::remove_if(pendingAdmission.begin(), pendingAdmission.end(),
                    [&](const auto &id) { return consumed.count(id.second); }), pendingAdmission.end());
                for (size_t rank = 0; rank < verifiedDraftArrivals.size(); ++rank) {
                    auto &rows = verifiedDraftArrivals[rank];
                    rows.erase(std::remove_if(rows.begin(), rows.end(),
                        [&](const auto &a) { return queuedArrivals.count(&a.cache->front().first); }), rows.end());
                }
            }
            if (!haveRoster && hasTransfer && !isFree && !sawAbort && budget >= width && !schedulerReason) {
                forward.unlock();
                ReapPDReceivers();
                for (auto &entry : responseContextDict.dicts) {
                    auto *ctx = entry.second;
                    if (ctx->isEnding || !ctx->HasPendingPD() || ctx->NeedsPDSubmission() || ctx->IsPDTransferPending()) continue;
                    // A direct transfer completed after the verify callback. Keep
                    // the warm cohort running and stage it at the next callback.
                    // General admission still runs at the bounded chain deadline.
                    if (stagedDuringVerify && CanStageNextVerify(*ctx) && !ctx->isAbort) continue;
                    if (active.size() == capacity && !ctx->isAbort) break;
                    if (privateRoster && CanRetireAbortedPDReceive(*ctx)) {
                        retirePendingAbort = true;
                        continue;
                    }
                    if (ctx->isAbort) {
                        schedulerReason = "cancelled general arrival";
                        break;
                    }
                    if (!PollPendingPD(ctx, totalLimit) || ctx->isEnding || !canJoin(*ctx)) {
                        schedulerReason = "general import or eligibility";
                        break;
                    }
                    if (alreadySubmitted) pendingAdmission.emplace_back(entry.first, ctx->generation);
                    else appendRow(ctx);
                }
                forward.lock();
            }
            const bool continueChain = running && active.size() >= 2 && budget >= width && !sawAbort &&
                !schedulerReason && (haveRoster || responseContextDict.nextGeneration == observedGeneration);
            if (DeviceContinuationEnabled() && prepareReceives && continueChain) {
                // Membership is authoritative here, including this turn's new PD
                // rows. Submit their single combined target before processing client
                // output or statistics. Receive it on the next scheduler iteration.
                // The response dictionary still owns every active context.
                std::function<void()> deferPublication = [] {};
                verifiedResultConsumer = &deferPublication;
                if (lock.owns_lock()) lock.unlock();
                Data input(FLOAT32, {1, (int)active.size()}, ids);
                synchronousResult = SubmitDraftBatch((int)active.size(), input, positionViews, lengths,
                    kv, configs, LastTokensManager(), nullptr, submitted, &active);
                verifiedResultConsumer = nullptr;
                nextSubmitted = true;
            }
            if (!lock.owns_lock()) lock.lock();
            running = !isFree;
            retireCancelled();
            if (verbose && generated && lastLog) {
                const auto now = std::chrono::system_clock::now();
                const double seconds = GetSpan(*lastLog, now);
                if (seconds > 1) {
                    publish(result);
                    int alive = 0, pending = 0;
                    long long contextTokens = 0;
                    for (const auto &entry : responseContextDict.dicts) {
                        const auto *c = entry.second;
                        if (c->isEnding) continue;
                        if (c->curTokens && !c->HasPendingPD()) {
                            ++alive;
                            contextTokens += c->allTokens.size();
                        } else ++pending;
                    }
                    printf("[Decode] alive = %d, pending = %d, contextLen = %lld, Speed: %f tokens / s.\n",
                           alive, pending, contextTokens, *generated / seconds);
                    *generated = 0;
                    *lastLog = now;
                }
            }
            if (!continueChain) {
                if (traceScheduler) {
                    const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    fprintf(stderr, "[DSpark scheduler] %lld live=%zu budget=%lld generation_changed=%d abort=%d reason=%s\n",
                        (long long)stamp, active.size(), budget, int(responseContextDict.nextGeneration != observedGeneration),
                        int(sawAbort), schedulerReason ? schedulerReason : "chain boundary");
                }
                // A saturated receiver or an uncalled continuation must get a full
                // admission pass even if warm decoders could start another chain.
                pollPDBeforeVerifiedDecode = hasTransfer || responseContextDict.nextGeneration != observedGeneration;
                publish(result);
                break;
            }
            slot = 1 - slot;
            lock.unlock();
        }
    } catch (const std::exception &error) {
        verifiedResultConsumer = nullptr;
        canQueueAnotherVerify = false;
        if (!lock.owns_lock()) lock.lock();
        if (!forward.owns_lock()) forward.lock();
#ifdef USE_CUDA
        const int savedDevice = FastllmCudaGetDevice();
        for (int device : tpDevices) {
            FastllmCudaSetDevice(device);
            ForceDeviceSync();
        }
        FastllmCudaSetDevice(savedDevice);
#endif
        publishFinished();
        fprintf(stderr, "[Fastllm] DSpark decode pipeline failed: %s\n", error.what());
        // A submitted forward may have updated KV. Close the affected requests
        // once, without replaying a partially published ticket.
        for (auto *ctx : active) if (ctx && !ctx->isEnding) {
            ctx->isEnding = true;
            ctx->error = ResponseContextErrorRuntime;
        }
        NotifyResponseReady();
    }
    deferredVerifyKeys.clear();
    if (privateRoster) {
        std::lock_guard<std::mutex> guard(historyMutex);
        verifiedDraftArrivals.clear();
    }
    DrainContinuedVerification();
    return true;
}
} // namespace fastllm
