#include "muse_glimmer.h"
#include "devices/cuda/fastllm-cuda-lt-policy.h"
#include "qwen_dflash_runtime.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include "json11.hpp"
#include "blocks/baseblock.h"
#include <algorithm>
#include <cstring>

namespace fastllm {
    struct MuseDraftRequest {
        QwenDFlashSession session;
        ResponseContext *owner;
        int device = -1;
        std::deque<int> suffix;
        uint64_t proposed = 0, accepted = 0, rounds = 0;
        int peakBatch = 0;
        int minDraft = 0, maxDraft = 0;
        uint64_t plainRounds = 0;
    };

    MuseGlimmerModel::~MuseGlimmerModel() = default;

    std::shared_ptr<MuseDraftRequest> MuseGlimmerModel::DraftRequest(Data *key) {
        std::lock_guard<std::mutex> lock(draftMutex);
        auto it = draftRequests.find(key);
        return it == draftRequests.end() ? nullptr : it->second;
    }

    void MuseGlimmerModel::OnResponseContextCreated(ResponseContext *ctx) {
        if (!draft || !ctx || ctx->pastKeyValues.empty() || !ctx->multimodalInput.empty()) return;
        auto req = std::make_shared<MuseDraftRequest>();
        req->owner = ctx;
        std::lock_guard<std::mutex> lock(draftMutex);
        draftRequests[&ctx->pastKeyValues[0].first] = std::move(req);
    }

    void MuseGlimmerModel::OnResponseContextFinished(ResponseContext *ctx) {
        if (!draft || !ctx || ctx->pastKeyValues.empty()) return;
        std::shared_ptr<MuseDraftRequest> done;
        {
            std::lock_guard<std::mutex> lock(draftMutex);
            auto it = draftRequests.find(&ctx->pastKeyValues[0].first);
            if (it == draftRequests.end()) return;
            done = std::move(it->second);
            draftRequests.erase(it);
        }
        if (verbose && (done->rounds || done->plainRounds)) {
            printf("[Muse DFlash2] rounds=%llu proposed=%llu accepted=%llu peak_batch=%d\n",
                   (unsigned long long)done->rounds, (unsigned long long)done->proposed,
                   (unsigned long long)done->accepted, done->peakBatch);
            if (adaptiveDraft)
                printf("[Muse auto] min_k=%d max_k=%d plain=%llu\n", done->minDraft, done->maxDraft,
                       (unsigned long long)done->plainRounds);
            fflush(stdout);
        }
    }

    void MuseGlimmerModel::OnResponseContextRemoved(ResponseContext *ctx) {
        OnResponseContextFinished(ctx);
    }

    bool MuseGlimmerModel::PopPendingResponseToken(ResponseContext *ctx, int, int &token) {
        if (!draft || ctx->pastKeyValues.empty()) return false;
        auto req = DraftRequest(&ctx->pastKeyValues[0].first);
        if (!req || req->suffix.empty()) return false;
        token = req->suffix.front();
        req->suffix.pop_front();
        return true;
    }

    // A reusable target prefix also needs the corresponding draft feature history.
    int MuseGlimmerModel::QueryPagedPrefixCacheExtra(ResponseContext *, int length) const {
        return draft || kvMemConfig.nativePaged ? 0 : length;
    }

    bool MuseGlimmerModel::UseGenericHistoryCache() const {
        return !draft && !kvMemConfig.nativePaged && Qwen3Model::UseGenericHistoryCache();
    }

    DraftWidths MuseGlimmerModel::AllowedDrafts(int batch) const {
        const int limit = draft->DFlashBatchBlockSize(batch) - 1;
        if (!adaptiveDraft) return {limit, {limit}};
        // Keep the wide shape available for streams with high acceptance.
        if (batch <= 8) return {limit, {limit, 7, 4, 2, 1}};
        return {limit, {7, 3, 2, 1}};
    }

    long long MuseGlimmerModel::GetAutoWarmupCudaRuntimeReserveBytes(int device, int batch) const {
        long long bytes = Qwen3Model::GetAutoWarmupCudaRuntimeReserveBytes(device, batch);
        if (!draft || batch <= 0) return bytes;
        const int prefill = kvMemConfig.nativePaged ? kvMemConfig.prefillTokens :
                            (chunkedPrefillSize > 0 ? chunkedPrefillSize : defaultChunkedPrefillSize);
        const int rows = std::max(batch * (1 + draft->Lookahead()), prefill);
        bytes += draft->DFlashWindowReserveBytes(batch, rows) + draft->PrefillFeatureBytes(rows, BFLOAT16);
        const long long logitsBytes = 6LL * weight.weight.at("lm_head.weight").dims[0];
        bytes += batch * draft->Lookahead() * logitsBytes;
        if (GetFastllmEnv().cudaGraph) {
            for (int b = 1; b <= std::min(batch, 32); ++b) {
                if (!GatedCapture::CacheBatch(b, maxBatch)) continue;
                for (int k : AllowedDrafts(b)) {
                    const int graphRows = b * (k + 1);
                    bytes += graphRows * logitsBytes + draft->PrefillFeatureBytes(graphRows, BFLOAT16);
                    if (adaptiveDraft) bytes += b * k * logitsBytes;
                }
            }
        }
        for (auto &entry : weight.weight) {
            if (entry.first.rfind("dflash.", 0) == 0 && !entry.second.cudaData) bytes += entry.second.GetBytes();
        }
        return bytes;
    }

#ifdef USE_CUDA
    // Each row has its own page chain, even when its proposal batch was packed.
    // Discard only the uncommitted suffix, including new pages crossed by the draft.
    static void MuseRewind(Data &kv, int discard) {
        if (!discard) return;
        auto *pool = kv.pagedKVCacheData;
        AssertInFastLLM(pool && !kv.pageIndex.empty() && kv.pageLen > 0, "Invalid Muse verify cache.");
        const int n = (int(kv.pageIndex.size()) - 1) * kv.pageLen + kv.lastPageLen - discard;
        AssertInFastLLM(n > 0, "Cannot discard committed KV.");
        const int keep = (n + kv.pageLen - 1) / kv.pageLen;
        while (int(kv.pageIndex.size()) > keep) {
            pool->ReleasePageIndex(kv.pageIndex.back());
            kv.pageIndex.pop_back();
        }
        kv.lastPageLen = n - (keep - 1) * kv.pageLen;
    }

    // The scheduler has reserved one decode token per row. Check the extra
    // pages required by the whole tentative block before writing any of them.
    static bool MuseVerifyFits(const std::vector<std::pair<Data *, Data *>> &cache,
                               int batch, int layers, int width) {
        for (int l = 0; l < layers; ++l) {
            int pages = 0;
            for (int b = 0; b < batch; ++b) {
                auto &kv = cache[b * layers + l];
                if (!kv.first->pagedKVCacheData || !kv.second->pagedKVCacheData) return false;
                pages += (kv.first->lastPageLen + width - 1) / kv.first->pageLen;
            }
            if (pages > cache[l].first->pagedKVCacheData->FreePageCount() ||
                pages > cache[l].second->pagedKVCacheData->FreePageCount()) return false;
        }
        return true;
    }
#endif

    void MuseGlimmerModel::ConfigureKvMem(const KvMemConfig &config) {
        if (mainLoop || autoWarmupRunning.load() || kvMemLocked || GetPagedKVCacheManager(kvCacheId, true))
            throw std::invalid_argument("Configure Muse KVMem before warmup.");
        if (!config.enabled) {
            kvMemConfig = {};
            gated.fullLayer = -1;
            kvCacheId = 0;
            if (originalContext) max_positions = originalContext;
            return;
        }
        if (!CanUseGPUForward() || IsThreadTensorParallelEnabled() || !use_new_engine ||
            dataType != BFLOAT16 || kvCacheDataType != BFLOAT16)
            throw std::invalid_argument("Muse KVMem requires single-device CUDA with BF16 activations and KV.");
        const int page = GetPageLen();
        const int limit = originalContext ? originalContext : max_positions;
        if (page <= 0 || config.maxTokens < 2 || config.maxTokens > limit ||
            config.prefillTokens < 1 || config.prefillTokens > limit || config.residentTokens <= 0 ||
            config.residentTokens > config.maxTokens || config.slidingHostTokens)
            throw std::invalid_argument("Invalid Muse KVMem context, window or prefill budget.");
        auto full = std::find(gated.windowLeft.begin(), gated.windowLeft.end(), -1);
        if (full == gated.windowLeft.end() || full == gated.windowLeft.begin())
            throw std::invalid_argument("Muse KVMem requires sliding and global attention groups.");
        const int window = gated.windowLeft[0] + 1;
        if (config.residentTokens < std::min(window, config.maxTokens))
            throw std::invalid_argument("Muse KVMem cannot shorten the native sliding window.");
        originalContext = limit;
        max_positions = config.maxTokens;
        kvCacheId = gated.fullLayer = int(full - gated.windowLeft.begin());
        kvMemConfig = config;
        kvMemConfig.nativePaged = true;
        kvMemConfig.hostBytes = 0;
        if (maxBatch <= 0) maxBatch = 4;
        const int dense = int(std::count(gated.windowLeft.begin(), gated.windowLeft.end(), -1));
        printf("[Muse KVMem] GPU full history=%d layers, sliding=%d layers x %d, chunk=%d, batch=%d\n",
               dense, block_cnt - dense, window, config.prefillTokens, maxBatch);
    }

    void MuseGlimmerModel::OnAutoWarmupFinished() {
        Qwen3Model::OnAutoWarmupFinished();
        if (!kvMemConfig.nativePaged) return;
        auto *local = GetPagedKVCacheManager(0, true);
        auto *full = GetPagedKVCacheManager(kvCacheId, true);
        if (local && full) {
            uint64_t bytes = 0;
            for (int i = 0; i < block_cnt; ++i)
                for (bool key : {false, true})
                    if (auto *pool = GetPagedKVCacheManager(i, key)) bytes += pool->GetBytes();
            printf("[Muse KVMem] sliding_pages=%d global_pages=%d page_len=%d pool_bytes=%llu\n",
                   local->maxPages, full->maxPages, full->pageLen, (unsigned long long)bytes);
        }
    }

    int MuseGlimmerModel::GetKVCacheRetainedTokens(int layer) const {
        if (!kvMemConfig.nativePaged || layer < 0 || layer >= block_cnt || gated.windowLeft[layer] < 0)
            return -1;
        // Admission already adds a partial page for whole-page eviction.
        return gated.windowLeft[layer] + 1;
    }

    void MuseGlimmerModel::TrimWindow(int batch, const std::vector<std::pair<Data *, Data *>> &cache) {
        // Recycle only after attention and the speculative rollback have both
        // finished. The first query in a prefill chunk still reads the old tail.
        for (int b = 0; b < batch; ++b) {
            const auto &key = *cache[b * block_cnt].first;
            if (key.pageIndex.empty()) continue;
            const int keep = gated.windowLeft[0] + 1;
            const int length = (int(key.pageIndex.size()) - 1) * key.pageLen + key.lastPageLen;
            const int drop = (length - keep) / key.pageLen;
            if (drop <= 0) continue;
            for (int l = 0; l < block_cnt; ++l) {
                if (gated.windowLeft[l] < 0) continue;
                const auto &kv = cache[b * block_cnt + l];
                for (auto *p : {kv.first, kv.second}) {
                    AssertInFastLLM(p->pagedKVCacheData && int(p->pageIndex.size()) > drop,
                                    "Incomplete Muse sliding-window KV pages.");
                    for (int j = 0; j < drop; ++j) p->pagedKVCacheData->ReleasePageIndex(p->pageIndex[j]);
                    p->pageIndex.erase(p->pageIndex.begin(), p->pageIndex.begin() + drop);
                }
            }
        }
    }

    std::vector<int> MuseGlimmerModel::ForwardGPU(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        auto out = ForwardMuse(batch, inputIds, masks, positions, lengths, cache, configs, history, logits);
        if (kvMemConfig.nativePaged) TrimWindow(batch, cache);
        return out;
    }

    std::vector<int> MuseGlimmerModel::ForwardMuse(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        auto normal = [&] {
            return Qwen3Model::ForwardGPU(batch, inputIds, masks, positions, lengths, cache, configs, history, logits);
        };
#ifndef USE_CUDA
        return normal();
#else
        if (!draft || batch <= 0 || inputIds.dims.size() != 2 || inputIds.dataDevice != CPU ||
            inputIds.dataType != FLOAT32 || int(cache.size()) < batch * block_cnt) return normal();
        CudaLtHeuristicScope skipTiming;
        std::vector<std::shared_ptr<MuseDraftRequest>> requests;
        std::vector<QwenDFlashSession *> sessions;
        std::vector<const GenerationConfig *> sampling;
        std::vector<int> anchors;
        const int block = draft->DFlashBatchBlockSize(batch);
        int width = block;
        std::vector<int> remaining(batch, width);
        const bool greedy = configs.front().IsSimpleGreedy();
        bool decode = true;
        for (int b = 0; b < batch; ++b) {
            auto req = DraftRequest(cache[b * block_cnt].first);
            if (!req) return normal(); // warmup, manual forward, or media
            const auto &cfg = configs[b];
            auto *ctx = req->owner;
            if (ctx->NeedsPrefill() || lengths[b] != 1) decode = false;
            const bool simple = cfg.IsSimpleGreedy();
            // The rejection sampler filters the entire target vocabulary. Its
            // top-k is independent of the selector's draft candidate count.
            const bool canSample = cfg.top_k > 1 && std::isfinite(cfg.temperature) && cfg.temperature > 0 &&
                                   cfg.top_p > 0 && cfg.top_p <= 1;
            if (cfg.output_logits || cfg.thinking || cfg.tool_call_grammar || cfg.tool_call_token_mask ||
                !cfg.tool_call_allowed_token_ids.empty() || cfg.NeedsTokenHistory() ||
                simple != greedy || (!simple && !canSample)) {
                width = 1;
            }
            if (cfg.output_token_limit > 0) {
                remaining[b] = std::max(1, cfg.output_token_limit - ctx->curTokens);
            }
            width = std::min(width, max_positions - req->session.proposal.committedTokens);
            sessions.push_back(&req->session);
            requests.push_back(std::move(req));
            sampling.push_back(&cfg);
        }
        // Only a request's own output budget can truncate its accepted prefix.
        // Other requests keep the full verification shape even on the last step.
        if (decode && *std::max_element(remaining.begin(), remaining.end()) == 1) return normal();
        DraftStats *stats = nullptr;
        using Clock = std::chrono::steady_clock;
        Clock::time_point started;
        if (decode && width >= 2) {
            if (draft->DraftableAfterCommit(sessions, std::vector<int>(batch)) != batch) {
                width = 1;
            } else if (adaptiveDraft) {
                const auto allowed = AllowedDrafts(batch);
                auto &state = draftStats[{batch, greedy}];
                // A single dense forward is dominated by weight reads. At
                // K=7..15 on SM120 we measured ~0.5% extra per verify row.
                state.window.Reset(allowed.Max(), std::min(0.15, 0.005 * batch));
                int chosen = state.window.SelectWidth(batch, allowed, [&](int lane) -> const DraftHistory & {
                    return sessions[lane]->history;
                }, greedy);
                // Never create a graph for an arbitrary tail width. Try a
                // smaller legal shape before falling back to ordinary decode.
                const int cap = std::min(chosen, width - 1);
                width = 1 + allowed.Fitting(cap, [&](int k) {
                    return MuseVerifyFits(cache, batch, block_cnt, k + 1);
                });
                if (width > 1) {
                    stats = &state;
                    // Avoid an initial detour through ordinary decode on
                    // easy prompts. Start pricing it if acceptance collapses.
                    if (chosen == 1 && state.cost.usePlain(batch == 1))
                        width = 1;
                    started = Clock::now();
                }
            } else if (!MuseVerifyFits(cache, batch, block_cnt, width)) {
                width = 1;
            }
        }

        // Capture the residual stream following each requested layer, before
        // its successor's RMSNorm. Retain a packed buffer per feature so the
        // draft runtime can gather different accepted lengths in one pass.
        GatedCapture pass;
        pass.blockSize = adaptiveDraft ? width : block;
        pass.inputs.resize(block_cnt, nullptr);
        std::vector<Data> features(block_cnt);
        for (int i = 0; i < block_cnt; ++i) {
            if (draft->Captures(i)) pass.inputs[i] = &features[i];
        }
        struct CaptureGuard {
            GatedCapture *&slot;
            ~CaptureGuard() { slot = nullptr; }
        } guard{gatedCapture};
        gatedCapture = &pass;
        std::vector<int> result, committed = lengths, rows = lengths;
        if (!decode || width == 1) {
            result = normal();
        } else {
            std::vector<std::vector<int>> inputs(batch);
            std::vector<const std::vector<int> *> inputPtrs(batch);
            for (int b = 0; b < batch; ++b) {
                anchors.push_back(int(((const float *)inputIds.cpuData)[b]));
                AssertInFastLLM(requests[b]->device >= 0 && requests[b]->suffix.empty(),
                                "Missing Muse draft context or unconsumed suffix.");
            }
            // Only retain several proposal graphs for the same bounded batch
            // buckets as the target. Other batches share one full draft shape.
            const int maxDrafts = stats && GatedCapture::CacheBatch(batch, maxBatch) ? width - 1 : 0;
            auto proposed = draft->DraftBatch(*this, requests.front()->device, sessions, anchors, sampling,
                                              nullptr, maxDrafts);
            AssertInFastLLM(int(proposed.size()) == batch, "Incomplete Muse draft batch.");
            std::vector<float> packed;
            std::vector<Data> pos(batch);
            std::vector<Data *> posPtrs(batch);
            std::vector<Data *> causal(batch, nullptr);
            for (int b = 0; b < batch; ++b) {
                AssertInFastLLM(int(proposed[b].size()) >= width - 1, "Incomplete Muse DFlash proposal.");
                inputs[b].push_back(anchors[b]);
                inputs[b].insert(inputs[b].end(), proposed[b].begin(), proposed[b].begin() + width - 1);
                inputPtrs[b] = &inputs[b];
                packed.insert(packed.end(), inputs[b].begin(), inputs[b].end());
                std::vector<float> p(width);
                std::iota(p.begin(), p.end(), ((const float *)positions[b]->cpuData)[0]);
                pos[b].CopyFrom(Data(FLOAT32, {1, width}, p));
                posPtrs[b] = &pos[b];
            }
            rows.assign(batch, width);
            pass.verify = [&](Data &scores) {
                const int total = batch * width;
                const int vocab = scores.dims.back();
                AssertInFastLLM(scores.Count(0) == size_t(total) * vocab && scores.dataType == FLOAT32 &&
                                scores.dataDevice == CUDA, "Unexpected Muse verification logits.");
                if (std::any_of(configs.begin(), configs.end(), [](const auto &c) { return c.output_token_least > 0; })) {
                    std::vector<GenerationConfig> rowConfigs;
                    std::vector<std::pair<Data *, Data *>> rowCache;
                    rowConfigs.reserve(total);
                    rowCache.reserve(size_t(total) * block_cnt);
                    for (int b = 0; b < batch; ++b) {
                        auto begin = cache.begin() + b * block_cnt;
                        for (int j = 0; j < width; ++j) {
                            rowConfigs.push_back(configs[b]);
                            if (rowConfigs.back().output_token_least > 0)
                                rowConfigs.back().output_token_least += width - 1 - j;
                            rowCache.insert(rowCache.end(), begin, begin + block_cnt);
                        }
                    }
                    ResetLogitsOfEOS(total, &scores, rowCache, rowConfigs);
                }
                std::vector<int> first(batch);
                std::vector<std::vector<int>> output(batch);
                std::vector<std::vector<unsigned char>> accepted(batch);
                if (greedy) {
                    Data ids(INT32);
                    ids.ToDevice(CUDA, {requests.front()->device}, false);
                    ids.Resize({total});
                    ids.Allocate();
                    std::vector<int> cpu(total);
                    AssertInFastLLM(FastllmCudaGreedySampling((float *)scores.cudaData, (int *)ids.cudaData,
                                                             total, vocab), "Muse batched argmax failed.");
                    FastllmCudaCopyFromDeviceToHost(cpu.data(), ids.cudaData, total * sizeof(int));
                    for (int b = 0; b < batch; ++b) {
                        output[b].assign(cpu.begin() + b * width, cpu.begin() + (b + 1) * width);
                        for (int j = 0; j + 1 < width && output[b][j] == proposed[b][j]; ++j)
                            accepted[b].push_back(1);
                    }
                } else {
                    std::vector<const QwenDFlashSession *> read(sessions.begin(), sessions.end());
                    std::vector<std::vector<int> *> out(batch);
                    std::vector<std::vector<unsigned char> *> accept(batch);
                    for (int b = 0; b < batch; ++b) {
                        out[b] = &output[b];
                        accept[b] = &accepted[b];
                    }
                    draft->VerifyBatch(read, scores, inputPtrs, sampling, out, accept);
                }
                for (int b = 0; b < batch; ++b) {
                    const int valid = std::min(width, remaining[b]);
                    const int acceptedCount = int(std::count(accepted[b].begin(), accepted[b].end(), 1));
                    const int keep = std::min(valid, 1 + acceptedCount);
                    AssertInFastLLM(keep <= width && int(output[b].size()) >= keep,
                                    "Incomplete Muse verification output.");
                    committed[b] = keep;
                    first[b] = output[b].at(0);
                    auto &req = *requests[b];
                    req.suffix.assign(output[b].begin() + 1, output[b].begin() + keep);
                    req.peakBatch = std::max(req.peakBatch, batch);
                    req.rounds++;
                    req.proposed += valid - 1;
                    req.accepted += keep - 1;
                    if (stats) {
                        req.session.history.Observe(valid - 1, keep - 1);
                        if (!req.minDraft || width - 1 < req.minDraft) req.minDraft = width - 1;
                        req.maxDraft = std::max(req.maxDraft, width - 1);
                    }
                }
                return first;
            };
            Data ids(FLOAT32, {1, batch * width}, packed);
            result = Qwen3Model::ForwardGPU(batch, ids, causal, posPtrs, rows, cache, configs, history, logits);
            for (int b = 0; b < batch; ++b) {
                for (int i = 0; i < block_cnt; ++i) {
                    auto &pair = cache[b * block_cnt + i];
                    MuseRewind(*pair.first, width - committed[b]);
                    MuseRewind(*pair.second, width - committed[b]);
                }
            }
        }
        int offset = 0;
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < block_cnt; ++i) {
                if (!pass.inputs[i]) continue;
                auto &f = features[i];
                AssertInFastLLM(f.dataDevice == CUDA && f.cudaData && f.dataType == BFLOAT16,
                                "Missing Muse DFlash2 target features.");
                Data view;
                view.FakeFrom(f, size_t(offset) * embed_dim * sizeof(uint16_t));
                view.Resize({1, rows[b], embed_dim});
                draft->Capture(*sessions[b], i, view, true);
            }
            offset += rows[b];
        }
        int device = draft->AppendBatch(*this, sessions, committed);
        for (auto &req : requests) req->device = device;
        if (stats) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            if (width == 1) {
                for (auto &req : requests) ++req->plainRounds;
                stats->cost.plain.observe(ms, batch, batch == 1);
            } else {
                stats->window.ObserveTime(width - 1, ms);
                const int tokens = std::accumulate(committed.begin(), committed.end(), 0);
                stats->cost.speculative.observe(ms, tokens, batch == 1);
            }
        }
        return result;
#endif
    }

    MuseGlimmerModel::MuseGlimmerModel() {
        model_type = model_struct = "muse_glimmer";
        weight.linearNames.insert("model.layers.*.self_attn.gate_proj.weight");
        pre_prompt = "";
        user_role = "<|start|>user<|message|>";
        bot_role = "<|eot|><|start|>assistant";
        history_sep = "<|eot|>";
    }

    void MuseGlimmerModel::InitParams() {
        auto &d = weight.dicts;
        const std::string prefix = "text_config.";
        for (const auto &item : d) {
            if (item.first.compare(0, prefix.size(), prefix) == 0) {
                auto key = item.first.substr(prefix.size());
                if (key != "model_type") d[key] = item.second;
            }
        }
        std::string err;
        auto types = json11::Json::parse(d.at("layer_types"), err);
        auto theta = json11::Json::parse(d.at("layer_rope_theta"), err);
        const int layers = std::stoi(d.at("num_hidden_layers"));
        int window = std::stoi(d.at("sliding_window"));
        AssertInFastLLM(layers > 0 && window > 0 && types.array_items().size() == layers &&
                        theta.array_items().size() == layers, "Invalid Muse Glimmer attention configuration.\n");
        const int dim = std::stoi(d.at("head_dim"));
        double ropeBase = 0;
        gated.windowLeft.clear();
        gated.rotaryDims.clear();
        for (int i = 0; i < layers; ++i) {
            auto type = types[i].string_value();
            AssertInFastLLM(type == "sliding_attention" || type == "full_attention",
                            "Unsupported Muse Glimmer attention type.\n");
            gated.windowLeft.push_back(type == "sliding_attention" ? window - 1 : -1);
            const double base = theta[i].number_value();
            AssertInFastLLM(theta[i].is_number() && base >= 0 && (base == 0 || ropeBase == 0 || base == ropeBase),
                            "Muse Glimmer requires a single nonzero RoPE base.\n");
            if (base > 0) ropeBase = base;
            gated.rotaryDims.push_back(base > 0 ? dim : 0);
        }
        if (ropeBase > 0) d["rope_theta"] = std::to_string(ropeBase);
        gated.postNormEps = std::stof(d.at("post_norm_eps"));
        gated.outputMultiplier = std::stof(d.at("output_multiplier"));
        gated.softcap = std::stof(d.at("final_logit_softcapping"));
        queryScale = std::stof(d.at("qk_scale_factor"));
        if (d.count("image_token_id")) imageToken = std::stoi(d.at("image_token_id"));
        if (d.count("video_token_id")) videoToken = std::stoi(d.at("video_token_id"));
        AssertInFastLLM(gated.softcap > 0 && queryScale > 0, "Invalid Muse Glimmer logit scales.\n");
        Qwen3Model::InitParams();
        if (d.count("vision_config.hidden_size")) {
            auto dim = [&](const char *key) { return std::stoi(d.at(std::string("vision_config.") + key)); };
            visionWidth = dim("hidden_size");
            visionHeads = dim("num_attention_heads");
            visionSide = dim("pos_emb_height");
            const auto ij = d.find("vision_config.use_ij_pos_encoding");
            ijPositions = ij != d.end() && ij->second == "true";
            visionEps = std::stof(d.at("vision_config.layer_norm_eps"));
            patchWidth = 3 * dim("patch_temporal") * dim("patch_size") * dim("patch_size");
            auto layout = json11::Json::parse(d.at("vision_config.layer_types"), err);
            AssertInFastLLM(visionWidth > 0 && visionHeads > 0 && visionWidth % (4 * visionHeads) == 0 &&
                            visionSide > 0 && visionSide == dim("pos_emb_width") && dim("merge_size") == 2 &&
                            layout.array_items().size() == dim("num_hidden_layers") &&
                            std::stof(d.at("vision_config.rope_parameters.rope_theta")) == 10000.f,
                            "Invalid Muse Glimmer vision configuration.");
            windowedVision.clear();
            for (const auto &kind : layout.array_items()) {
                const auto p = "model.vision_tower.layers." + std::to_string(windowedVision.size()) + ".attn.";
                AssertInFastLLM(kind.string_value() == "window_attention" || kind.string_value() == "full_attention",
                                "Unsupported Muse Glimmer vision attention.");
                windowedVision.push_back(kind.string_value() == "window_attention");
                weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle({p + "q_proj.weight", p + "k_proj.weight", p + "v_proj.weight"},
                                          p + "qkv.weight", std::string("linear")),
                    WeightMergeRuleSingle({p + "q_proj.bias", p + "k_proj.bias", p + "v_proj.bias"},
                                          p + "qkv.bias", std::string("bias"))
                }));
            }
        }
        embed_dim = std::stoi(d.at("hidden_size"));
        if (d.count("quantization_config.quant_method") && d.at("quantization_config.quant_method") == "fractional_q4") {
            AssertInFastLLM(d["quantization_config.group_size"] == "256" &&
                            d["quantization_config.bits"] == "4",
                            "Muse fractional_q4 requires 4-bit groups of 256 weights.");
            if (d.count("dflash.model_path")) {
                AssertInFastLLM(d["dflash.quantization_config.quant_method"] == "fractional_q4" &&
                                d["dflash.quantization_config.group_size"] == "256",
                                "Use the matching Muse INT4 assistant.");
            }
        }
        if (d.count("dflash.model_path")) {
            AssertInFastLLM(std::stoi(d.at("dflash.num_target_layers")) == block_cnt &&
                            std::stoi(d.at("dflash.dflash_config.mask_token_id")) < std::stoi(d.at("vocab_size")),
                            "Incompatible Muse Glimmer DFlash2 checkpoint.");
            draft = std::make_unique<QwenDFlashRuntime>(*this);
            const char *mode = std::getenv("FASTLLM_DFLASH_ADAPTIVE");
            adaptiveDraft = mode && std::strcmp(mode, "1") == 0;
        }
        eos_token_ids.insert(eos_token_id);
        eos_token_ids.insert(200008); // ATEM end of turn, distinct from end of text.
    }

    std::map<std::string, std::vector<std::pair<std::string, DataType>>>
    MuseGlimmerModel::GetTensorMap(const std::vector<std::string> &names) {
        // Keep vision independent of the language decoder's FP8 conversion.
        // Only the first media request moves its matrices to the vision device.
        std::vector<std::string> text;
        const std::string prefix = "model.language_model.";
        for (const auto &name : names) {
            if (name.find("model.vision_") == 0) continue;
            text.push_back(name.find(prefix) == 0 ? "model." + name.substr(prefix.size()) : name);
        }
        auto mapped = basellm::GetTensorMap(text);
        decltype(mapped) result;
        if (draft) result = draft->MapExternalWeights(names);
        size_t i = 0;
        for (const auto &name : names) {
            if (name.find("model.vision_") == 0) {
                const bool matrix = name.find(".bias") == std::string::npos &&
                                    name.find(".norm") == std::string::npos && name.find(".ln_") == std::string::npos &&
                                    name.find(".position_embedding_table.") == std::string::npos;
                result[name].push_back({name, matrix ? FLOAT16 : FLOAT32});
                continue;
            }
            auto &targets = mapped.at(text[i++]);
            // The published block FP8 checkpoint excludes both vocabulary matrices.
            if (name == "lm_head.weight") targets.front().second = DataType::BFLOAT16;
            result.emplace(name, std::move(targets));
        }
        return result;
    }

    void MuseGlimmerModel::Prepare() {
        if (prepared) return;
        AssertInFastLLM(weight.weight.count("lm_head.weight"), "Muse Glimmer requires an untied lm_head.\n");
        if (draft) {
            AssertInFastLLM(CanUseGPUForward() && !IsThreadTensorParallelEnabled() &&
                            (weight["lm_head.weight"].dataType == BFLOAT16 ||
                             weight["lm_head.weight"].dataType == DATA_GGUF_FORMAT ||
                             weight["lm_head.weight"].dataType == NVFP4_BLOCK_16_E4M3_PACKED ||
                             weight["lm_head.weight"].dataType == FRACTIONAL_Q4),
                            "Muse DFlash2 requires single CUDA with the native vocabulary head.");
        }
        auto scale = [&](const std::string &name, int size, float value) {
            weight[name].CopyFrom(Data(DataType::FLOAT32, {size}, std::vector<float>(size, value)));
        };
        scale("model.embed_norm.weight", embed_dim, 1.0f);
        const bool folded = weight.dicts.count("gguf_architecture") != 0;
        for (int i = 0; i < block_cnt; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            // The final model.norm is an ordinary RMSNorm. Only layer norms store offsets.
            for (const char *n : {"input", "post_attention", "pre_feedforward", "post_feedforward"}) {
                auto &w = weight.weight.at(p + n + "_layernorm.weight");
                w.ToDevice(DataDevice::CPU);
                ToDataTypeForceCPU(w, DataType::FLOAT32);
                AssertInFastLLM(w.Count(0) == embed_dim, "Invalid Muse Glimmer norm width.\n");
                if (!folded)
                    for (int j = 0; j < embed_dim; ++j) ((float *)w.cpuData)[j] += 1.0f;
            }
            if (folded) {
                for (const char *name : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"})
                    AssertInFastLLM(weight.weight.at(p + name).Count(0) == head_dim, "Invalid Muse GGUF Q/K scale.");
                continue;
            }
            scale(p + "self_attn.q_norm.weight", head_dim, queryScale);
            scale(p + "self_attn.k_norm.weight", head_dim, 1.0f);
        }
        prepared = true;
    }

    static void EnsureMuseCache(std::vector<std::pair<Data, Data>> &pastKeyValues, size_t count, DataType kvCacheDataType) {
        pastKeyValues.reserve(count);
        while (pastKeyValues.size() < count) {
            pastKeyValues.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }
    }

    std::vector<int> MuseGlimmerModel::ForwardBatch(
            int batch, const Data &inputIds, const Data &attentionMask, const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        // ResponseBatch supplies left-padded rows. Remove padding before
        // assigning one independent paged cache per request and layer.
        AssertInFastLLM(batch > 0 && inputIds.dims.size() == 2 && inputIds.dims[0] == batch &&
                        inputIds.dims[1] > 0 && positionIds.dims == inputIds.dims &&
                        inputIds.dataType == FLOAT32 && positionIds.dataType == FLOAT32 &&
                        inputIds.dataDevice == DataDevice::CPU && positionIds.dataDevice == DataDevice::CPU,
                        "Invalid Muse Glimmer padded batch.\n");
        const int width = inputIds.dims[1];
        const auto *ids = (const float *)inputIds.cpuData;
        const auto *pos = (const float *)positionIds.cpuData;
        std::vector<float> packed;
        std::vector<int> lengths;
        std::vector<Data> rows(batch);
        std::vector<Data *> positions(batch), masks(batch, nullptr);
        for (int i = 0; i < batch; ++i) {
            const int end = (i + 1) * width;
            const int n = std::min(width, (int)pos[end - 1] + 1);
            AssertInFastLLM(n > 0, "Invalid Muse Glimmer position.\n");
            packed.insert(packed.end(), ids + end - n, ids + end);
            lengths.push_back(n);
            rows[i].CopyFrom(Data(FLOAT32, {1, n}, std::vector<float>(pos + end - n, pos + end)));
            positions[i] = &rows[i];
        }
        EnsureMuseCache(pastKeyValues, size_t(batch) * block_cnt, kvCacheDataType);
        std::vector<std::pair<Data *, Data *>> cache;
        for (auto &kv : pastKeyValues) cache.emplace_back(&kv.first, &kv.second);
        return ForwardBatch(batch, Data(FLOAT32, {1, (int)packed.size()}, packed), masks, positions, lengths,
                            cache, std::vector<GenerationConfig>(batch, config), history, logits);
    }

    std::vector<int> MuseGlimmerModel::ForwardBatch(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        if (CanUseGPUForward()) {
            return ForwardGPU(batch, inputIds, masks, positions, lengths, cache, configs, history, logits);
        }
        return ForwardV2(batch, inputIds, masks, positions, lengths, cache, configs, history, logits);
    }

    std::vector<int> MuseGlimmerModel::ForwardMultimodal(
            const Data &inputIds, const Data &attentionMask, const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const std::map<std::string, std::vector<Data *>> &inputs, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        EnsureMuseCache(pastKeyValues, block_cnt, kvCacheDataType);
        auto next = [&](const Data &data) {
            auto *out = logits && !logits->empty() ? logits->front() : nullptr;
            return std::vector<int>{Forward(data, attentionMask, positionIds, pastKeyValues, config, history, out)};
        };
        if (inputIds.Count(0) == 1 || inputs.empty()) return next(inputIds);
        Data ids(inputIds);
        ids.ToDevice(DataDevice::CPU);
        AssertInFastLLM(ids.dataType == FLOAT32 && ids.dims.size() == 2 && ids.dims[0] == 1,
                        "Invalid Muse Glimmer media prompt.\n");
        std::vector<int> patches;
        for (int i = 0; i < ids.dims[1]; ++i) {
            int token = (int)((const float *)ids.cpuData)[i];
            if (token == imageToken || token == videoToken) patches.push_back(i);
        }
        if (patches.empty()) return next(inputIds); // teacher-forced continuation
        auto frames = inputs.find("pixel_values"), device = inputs.find("vision_device");
        AssertInFastLLM(frames != inputs.end() && device != inputs.end() && device->second.size() == 1 &&
                        device->second[0]->dataType == INT32 && device->second[0]->Count(0) == 1,
                        "Missing Muse Glimmer media payload.");
        Data features;
        EncodeVision(frames->second, *(const int *)device->second[0]->cpuData, features);
        AssertInFastLLM(features.dims == std::vector<int>({(int)patches.size(), embed_dim}),
                        "Muse Glimmer requires one feature row per image or video token.");
        // The scheduler passes the complete media payload even when the
        // prompt exceeds the prefill budget. Slice features by absolute
        // placeholder index, including when a chunk ends inside an image.
        Data positions(positionIds);
        positions.ToDevice(DataDevice::CPU);
        AssertInFastLLM(positions.dataType == FLOAT32 && positions.Count(0) == ids.Count(0),
                        "Invalid Muse Glimmer media positions.\n");
        features.ToDevice(DataDevice::CPU);
        const int chunk = std::max(1, GetChunkedPrefillSize());
        size_t patch = 0;
        int result = -1;
        for (int start = 0; start < ids.dims[1]; start += chunk) {
            const int end = std::min(start + chunk, ids.dims[1]);
            Data tokens(FLOAT32, {1, end - start}, DataDevice::CPU, ids.cpuData + start * sizeof(float));
            Data pos(FLOAT32, {1, end - start}, DataDevice::CPU, positions.cpuData + start * sizeof(float));
            Data embeddings;
            const Data *input = &tokens;
            if (patch < patches.size() && patches[patch] < end) {
                auto &table = weight["model.embed_tokens.weight"];
                auto *local = table.multiDeviceDatas.empty() ? &table : table.multiDeviceDatas.begin()->second;
                EmbeddingBlock(&tokens, local, &embeddings, dataType);
                embeddings.ToDevice(DataDevice::CPU);
                ToDataTypeForceCPU(features, embeddings.dataType);
                const size_t bytes = (size_t)embed_dim * embeddings.unitSize;
                while (patch < patches.size() && patches[patch] < end) {
                    memcpy(embeddings.cpuData + (patches[patch] - start) * bytes, features.cpuData + patch * bytes, bytes);
                    ++patch;
                }
                input = &embeddings;
            }
            auto *out = end == ids.dims[1] && logits && !logits->empty() ? logits->front() : nullptr;
            result = Forward(*input, Data(), pos, pastKeyValues, config, history, out);
        }
        return {result};
    }
}
