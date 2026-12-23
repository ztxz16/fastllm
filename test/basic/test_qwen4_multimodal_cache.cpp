#include "models/qwen4_exp.h"
#include "models/qwen4_paged_cache.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

namespace fastllm {
// Supply small, valid CPU KV/QSA state to exercise the actual snapshot store
// without loading model weights or running the visual encoder.
struct Qwen4PrefixCacheTestAccess {
    static bool TestServingSlotAdmission() {
        Qwen4ExpModel model;
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        model.servingCache->requestOwners.resize(2);
        ResponseContext a, b, queued;
        if (!model.TryAdmitResponseContext(&a) || !model.TryAdmitResponseContext(&a) ||
            !model.TryAdmitResponseContext(&b) || model.TryAdmitResponseContext(&queued)) return false;
        model.OnResponseContextRemoved(&queued);
        if (model.TryAdmitResponseContext(&queued)) return false;
        model.OnResponseContextRemoved(&a);
        return model.TryAdmitResponseContext(&queued) && !model.TryAdmitResponseContext(&a);
    }
    static bool TestPageLoans() {
        PagedCacheManager pool;
        pool.SetMaxPages(8);
        std::vector<int> first, second, active;
        if (!pool.TryTakeFreePageRun(first, 3, 5) || first != std::vector<int>({0, 1, 2}) ||
            pool.TryTakeFreePageRun(second, 3, 3) || !second.empty()) return false;
        pool.ExtendPageIndices(active, 3);
        for (int id : active) if (id < 3) return false;
        pool.ReleasePageIndex(first[0]);
        pool.ReleasePageIndex(first[2]);
        // Four free pages, but no run of four. A failed loan must be atomic.
        if (pool.TryTakeFreePageRun(second, 4, 0) || pool.FreePageCount() != 4) return false;
        pool.ReleasePageIndex(first[1]);
        if (!pool.TryTakeFreePageRun(second, 5, 0) || pool.FreePageCount()) return false;
        pool.ReleasePageIndices(second);
        pool.ReleasePageIndices(active);
        return pool.FreePageCount() == 8 &&
            std::all_of(pool.pageRefCount.begin(), pool.pageRefCount.end(), [](int n) { return !n; });
    }
    static bool TestPageAdmission() {
        Qwen4ExpModel model;
        model.max_positions = model.tokensLimit = 1024;
        model.kvCacheId = 0;
        model.linearLayers = {false};
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        model.servingCache->requestOwners.resize(3);
        model.servingCache->layers.resize(1);
        auto &pool = model.servingCache->layers[0].first;
        pool = std::make_shared<PagedCacheManager>();
        pool->pageLen = 128;
        pool->SetMaxPages(8);
        ResponseContext a, b, queued;
        for (auto *ctx : {&a, &b, &queued}) {
            ctx->inputTokens = 255;
            ctx->generationConfig.output_token_limit = 130;
        }
        if (!model.ManagesPagedKVAdmission() || !model.TryAdmitResponseContext(&a) ||
            !model.TryAdmitResponseContext(&b) || !model.CanAdmitResponseContext(&a) ||
            model.CanAdmitResponseContext(&queued) || model.TryAdmitResponseContext(&queued)) return false;
        model.OnResponseContextRemoved(&a);
        return model.CanAdmitResponseContext(&queued) && model.TryAdmitResponseContext(&queued) &&
               pool->FreePageCount() == 8;
    }
    static bool TestNumaWeightsPrepared() {
#ifdef USE_NUMAS
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.num_experts = 2;
        model.linearLayers = {true};
        model.pleLayer = -1;
        model.deviceMap = {{"cpu", 1}};
        model.moeDeviceMap = {{"numa", 1}};
        std::vector<Data *> experts;
        for (int e = 0; e < model.num_experts; ++e) {
            const std::string prefix = model.languagePrefix +
                "layers.0.mlp.experts." + std::to_string(e) + ".";
            for (const auto &part : {std::make_pair("gateup_proj.weight", "linearSwiglu"),
                                     std::make_pair("down_proj.weight", "linearColumn")}) {
                const std::string name = prefix + part.first;
                Data &weight = model.weight[name];
                weight.CopyFrom(Data(FLOAT32, {64, 16}, std::vector<float>(1024, 1.0f)));
                model.moeLinears.insert(name);
                model.AddSpecialWeight(name, part.second, 0);
                experts.push_back(&weight);
            }
        }
        // No Forward/AutoWarmup or GPU expert cache: source buffers must
        // already be released before a request can visit individual experts.
        model.PrepareWeights();
        for (Data *weight : experts) {
            if (weight->cpuData != nullptr || weight->numasData.empty()) return false;
            for (const uint8_t *shard : weight->numasData)
                if (!shard || reinterpret_cast<const float *>(shard)[0] != 1.0f) return false;
        }
        const auto shards = experts[0]->numasData;
        model.PrepareWeights();
        return experts[0]->numasData == shards;
#else
        return true;
#endif
    }

    static void Configure(Qwen4ExpModel &model) {
        model.block_cnt = model.embed_dim = 1;
        model.deviceMap = {{"cpu", 1}};
        model.linearLayers = {false};
        model.indexerKvHeads = model.indexerHeadDim = 1;
        model.indexerCompressRatio = 2;
    }

    static void Fill(Qwen4ExpModel &model, ResponseContext &context,
                     int length, int firstToken) {
        context.allTokens.resize(length);
        std::iota(context.allTokens.begin(), context.allTokens.end(), firstToken);
        std::vector<float> values(length, 3.0f);
        for (Data *data : {&context.pastKeyValues[0].first,
                          &context.pastKeyValues[0].second}) {
            data->CopyFrom(Data(FLOAT32, {1, length, 1}, values));
        }
        auto &state = model.requestStates[&context.pastKeyValues[0].first];
        state.processedTokens = context.allTokens;
        state.indexerRawKeys[0] = values;
        state.indexerPositions[0].resize(length);
        std::iota(state.indexerPositions[0].begin(), state.indexerPositions[0].end(), 0.0f);
        state.indexerBlockKeys[0].assign(length / 2, 3.0f);
    }

    static size_t Record(Qwen4ExpModel &model,
                         std::vector<std::pair<Data, Data>> &kv) {
        model.MaybeRecordPrefixSnapshot(kv, model.requestStates[&kv[0].first]);
        return model.prefixSnapshots.size();
    }

    static bool RestoreFirst(Qwen4ExpModel &model, ResponseContext &context) {
        return model.RestorePrefixSnapshot(&context, model.prefixSnapshots.at(0));
    }

    static bool TestExactPromptBoundary() {
        Qwen4ExpModel model;
        Configure(model);
        ResponseContext context;
        context.Init(1, FLOAT32, FLOAT32);
        const int n = 17;
        Fill(model, context, n - 1, 11);
        auto &state = model.requestStates[&context.pastKeyValues[0].first];
        model.MaybeRecordPrefixSnapshot(context.pastKeyValues, state, n);
        Fill(model, context, n, 11);
        model.MaybeRecordPrefixSnapshot(context.pastKeyValues, state, n);
        auto tokens = context.allTokens;
        int cached = 0;
        return model.prefixSnapshots.size() == 1 &&
               model.prefixSnapshots[0]->priority == Qwen4ExpModel::PrefixSnapshot::Priority::LatestPrompt &&
               model.TryRestoreHistoryCache(tokens, cached) && cached == n - 1 &&
               tokens == std::vector<int>{context.allTokens.back()};
    }

    static bool TestDecodeBoundary() {
        Qwen4ExpModel model;
        Configure(model);
        model.eos_token_id = 99;
        model.kvCacheId = 0;
        GenerationConfig config;
        config.causalServingCache = true;
        config.input_token_length = 17;
        config.output_token_limit = 6;
        config.stop_token_ids.insert(98);
        Qwen4ExpModel::MtpRuntimeState mtp;
        mtp.targetCheckpoint.keyLengths = {20};
        // Four outputs are already visible. A full verification would overrun
        // the output limit by two tokens. Stop IDs can end the round earlier.
        mtp.proposals = {31, 32, 33};
        std::vector<int> output;
        const std::vector<int> verified{31, 32, 33, 34};
        if (!model.FinishVerifiedOutput(config, mtp, verified, {}, output) ||
            output != std::vector<int>{31, 32}) return false;
        config.output_token_limit = 64;
        if (model.FinishVerifiedOutput(config, mtp, {31, 35, 33, 34}, {}, output) ||
            output != std::vector<int>{31, 35}) return false;
        for (int stop : {98, 99}) {
            if (!model.FinishVerifiedOutput(config, mtp, {31, stop, 33, 34}, {}, output) ||
                output != std::vector<int>{31, stop}) return false;
        }
        // Non-greedy verification uses the rejection flags, not token equality.
        config.top_k = 20;
        if (model.FinishVerifiedOutput(config, mtp, {40, 41, 42, 43}, {1, 0, 0}, output) ||
            output != std::vector<int>{31, 41}) return false;
        config.output_token_limit = 6;
        if (!model.FinishVerifiedOutput(config, mtp, verified, {1, 1, 1}, output) ||
            output != std::vector<int>{31, 32}) return false;
        config.causalServingCache = false;
        if (model.FinishVerifiedOutput(config, mtp, verified, {1, 1, 1}, output) || output != verified) return false;

        ResponseContext context;
        context.Init(1, FLOAT32, FLOAT32);
        Fill(model, context, 16, 11);
        auto &state = model.requestStates[&context.pastKeyValues[0].first];
        model.MaybeRecordPrefixSnapshot(context.pastKeyValues, state, 17);
        Fill(model, context, 22, 11);
        model.MaybeRecordPrefixSnapshot(context.pastKeyValues, state, 17);
        if (model.prefixSnapshots.size() != 1) return false;
        state.previousToken1 = 42;
        state.pleHint.tokens = {1, 2};
#ifdef USE_CUDA
        state.deferredLinearUpdates[0].resize(1);
#endif
        model.MaybeRecordPrefixSnapshot(context.pastKeyValues, state, 17, true);
        if (model.prefixSnapshots.size() != 2) return false;
        const auto &saved = model.prefixSnapshots.back()->state;
        if (saved.previousToken1 != 42 || !saved.pleHint.tokens.empty() ||
            !saved.processedTokens.empty() || state.pleHint.tokens.size() != 2) return false;
#ifdef USE_CUDA
        if (!saved.deferredLinearUpdates[0].empty() || state.deferredLinearUpdates[0].size() != 1) return false;
#endif
        auto input = context.allTokens;
        input.push_back(33);
        int cached = 0;
        return model.prefixSnapshots.front()->priority == Qwen4ExpModel::PrefixSnapshot::Priority::LatestPrompt &&
            model.TryRestoreHistoryCache(input, cached) && cached == 22 && input == std::vector<int>{33};
    }

    static bool TestPagedSnapshotBudget() {
        PagedCacheManager pool;
        const int length = 256, dim = 2048;
        pool.pageLen = 128;
        pool.dataType = FLOAT16;
        pool.UpdateUnitSize();
        pool.Resize({4, pool.pageLen, 1, dim});
        pool.SetMaxPages(4);
        Qwen4ExpModel model;
        Configure(model);
        ResponseContext ctx;
        ctx.Init(1, FLOAT32, FLOAT32);
        Fill(model, ctx, length, 10);
        for (Data *kv : {&ctx.pastKeyValues[0].first, &ctx.pastKeyValues[0].second}) {
            kv->FreeSpace();
            *kv = Data();
            Qwen4AttachPagedCache(pool, *kv);
            Qwen4ReservePagedAppend(*kv, length);
            kv->Resize({1, length, dim});
        }
        // 2 MiB of logical KV in a shared pool, under a 1 MiB snapshot limit.
        if (Record(model, ctx.pastKeyValues) != 1) return false;
        const auto &s = *model.prefixSnapshots[0];
        if (s.tensorBytes != 4 * sizeof(int) || s.layers[0].first.pageIndex !=
            ctx.pastKeyValues[0].first.pageIndex || !pool.HasSharedPages()) return false;
        ResponseContext dense;
        dense.Init(1, FLOAT32, FLOAT32);
        Fill(model, dense, length, 20);
        for (Data *kv : {&dense.pastKeyValues[0].first, &dense.pastKeyValues[0].second}) {
            kv->Resize({1, length, dim});
            kv->Allocate();
        }
        // An equally long dense history really would need a private copy.
        return Record(model, dense.pastKeyValues) == 1 &&
            !model.FindPrefixSnapshotLocked(dense.allTokens, length, length);
    }

    static bool TestToolContinuations(int length) {
        Qwen4ExpModel model;
        Configure(model);
        ResponseContext chats[4];
        for (int i = 0; i < 4; ++i) {
            chats[i].Init(1, FLOAT32, FLOAT32);
            Fill(model, chats[i], length, 1000 * i);
            if (Record(model, chats[i].pastKeyValues) != size_t(i + 1)) return false;
        }
        // B continues while A, C and D wait for tools. Its new request has
        // a different ID and the uncached suffix is shorter than the interval.
        ResponseContext next;
        next.Init(1, FLOAT32, FLOAT32);
        Fill(model, next, length + 1, 1000);
        auto &state = model.requestStates[&next.pastKeyValues[0].first];
        state.lastPrefixSnapshotLen = length;
        model.MaybeRecordPrefixSnapshot(next.pastKeyValues, state, length + 1);
        if (model.prefixSnapshots.size() != 4) return false;
        for (int i = 0; i < 4; ++i) {
            const auto &prompt = i == 1 ? next.allTokens : chats[i].allTokens;
            if (!model.FindPrefixSnapshotLocked(prompt, prompt.size(), prompt.size())) return false;
        }
        return true;
    }

    static bool TestConcurrentPromptBoundaries() {
        Qwen4ExpModel model;
        Configure(model);
        model.maxBatch = 32;
        for (int turn = 0; turn < 2; ++turn) {
            for (int i = 0; i < model.maxBatch; ++i) {
                ResponseContext ctx;
                ctx.Init(1, FLOAT32, FLOAT32);
                int length = 33 + turn;
                Fill(model, ctx, length, 1000 * i);
                auto &state = model.requestStates[&ctx.pastKeyValues[0].first];
                if (turn && !model.FindPrefixSnapshotLocked(ctx.allTokens, length - 1, length - 1))
                    return false;
                model.MaybeRecordPrefixSnapshot(ctx.pastKeyValues, state, length);
                if (!model.FindPrefixSnapshotLocked(ctx.allTokens, length, length)) return false;
                model.OnResponseContextRemoved(&ctx);
            }
        }
        return true;
    }

    static bool TestSharedSessionEndpoint() {
        Qwen4ExpModel model;
        Configure(model);
        auto prompt = [&](const char *session, int start, int length) {
            ResponseContext ctx;
            ctx.Init(1, FLOAT32, FLOAT32);
            ctx.requestMetadata.sessionKey = session;
            model.OnResponseContextCreated(&ctx);
            Fill(model, ctx, length, start);
            auto &state = model.requestStates.at(&ctx.pastKeyValues.front().first);
            model.MaybeRecordPrefixSnapshot(ctx.pastKeyValues, state, length);
            model.OnResponseContextRemoved(&ctx);
            return ctx.allTokens;
        };
        auto shared = prompt("A", 100, 32);
        prompt("B", 100, 32);
        auto other = prompt("C", 200, 32);
        auto superseded = prompt("B", 100, 34);
        auto latest = prompt("B", 100, 36);
        auto fourth = prompt("D", 300, 32);  // Four slots: reclaim B's earlier turn.
        for (const auto *tokens : {&shared, &other, &latest, &fourth}) {
            if (!model.FindPrefixSnapshotLocked(*tokens, tokens->size(), tokens->size())) return false;
        }
        if (model.FindPrefixSnapshotLocked(superseded, superseded.size(), superseded.size())) return false;

        model.prefixSnapshots.clear();
        other = prompt("C", 200, 32);
        prompt("B", 400, 32);
        prompt("B", 500, 32);
        latest = prompt("B", 600, 32);
        prompt("D", 700, 32);
        return model.FindPrefixSnapshotLocked(other, 32, 32) && model.FindPrefixSnapshotLocked(latest, 32, 32);
    }

    static bool TestAtomicPromptReplacement() {
        using Snapshot = Qwen4ExpModel::PrefixSnapshot;
        Qwen4ExpModel a, b;
        std::vector<Qwen4ExpModel *> ranks{&a, &b};
        for (auto *rank : ranks) {
            auto previous = std::make_shared<Snapshot>();
            previous->tokens = {1, 2};
            previous->cachedLen = 2;
            rank->OfferPrefixSnapshotLocked({previous, "chat", true, false, {}});
        }
        auto stage = [](Qwen4ExpModel &rank, int tail, uint64_t bytes = 0) {
            auto next = std::make_shared<Snapshot>();
            next->tokens = {1, 2, tail};
            next->cachedLen = 3;
            next->tensorBytes = bytes;
            rank.stagedTpPrompt = {next, "chat", true, false, {}};
        };
        auto intact = [&] {
            for (auto *rank : ranks) {
                if (rank->prefixSnapshots.size() != 1 || rank->stagedTpPrompt.snapshot ||
                    rank->prefixSnapshots.front()->priority != Snapshot::Priority::LatestPrompt) return false;
            }
            return true;
        };
        stage(a, 3);
        Qwen4ExpModel::PublishTpPrompt(ranks);
        if (!intact()) return false;
        stage(a, 3); stage(b, 4);
        Qwen4ExpModel::PublishTpPrompt(ranks);
        if (!intact()) return false;
        stage(a, 3); stage(b, 3, 1ULL << 40);
        Qwen4ExpModel::PublishTpPrompt(ranks);
        if (!intact()) return false;
        stage(a, 3); stage(b, 3);
        Qwen4ExpModel::PublishTpPrompt(ranks);
        for (auto *rank : ranks) {
            if (rank->prefixSnapshots.size() != 2 ||
                rank->prefixSnapshots.front()->priority != Snapshot::Priority::PreviousPrompt ||
                rank->prefixSnapshots.back()->priority != Snapshot::Priority::LatestPrompt) return false;
        }
        return true;
    }

    static bool TestPromptPriority(int length) {
        Qwen4ExpModel model;
        Configure(model);
        ResponseContext ctx;
        ctx.Init(1, FLOAT32, FLOAT32);
        auto save = [&](int first, int size, bool promptEnd) {
            model.OnResponseContextRemoved(&ctx);
            Fill(model, ctx, size, first);
            auto &state = model.requestStates[&ctx.pastKeyValues[0].first];
            model.MaybeRecordPrefixSnapshot(ctx.pastKeyValues, state, promptEnd ? size : 0);
        };
        for (int chat = 0; chat < 4; ++chat) save(1000 * chat, length, true);
        // A long prefill in progress and a decode boundary must not displace
        // the only prompt of a conversation waiting for its tool result.
        save(9000, length * 2, false);
        save(1000, length * 2, false);
        save(1000, length + 1, true);
        for (int chat = 0; chat < 4; ++chat) {
            const int end = length + (chat == 1);
            Fill(model, ctx, end + 1, 1000 * chat);
            if (!model.FindPrefixSnapshotLocked(ctx.allTokens, end, end)) return false;
        }
        if (model.prefixSnapshots.size() != 4) return false;

        model.prefixSnapshots.clear();
        save(1000, length, true);
        save(2000, length, true);
        save(9000, length * 2, false);
        save(3000, length, true);
        save(1000, length + 1, true);
        // An exact replay needs to run the final token again. The preceding
        // prompt should survive while there is an expendable intermediate.
        auto retry = ctx.allTokens;
        int cached = 0;
        return model.prefixSnapshots.size() == 4 &&
               model.TryRestoreHistoryCache(retry, cached) && cached == length &&
               retry == std::vector<int>{1000 + length};
    }

    static bool TestColdMediaAdmission() {
        Qwen4ExpModel model;
        Configure(model);
        model.imageTokenId = 10;
        model.videoTokenId = 20;
        ResponseContext ctx;
        ctx.Init(1, FLOAT32, FLOAT32);
        ctx.allTokens = {1, model.imageTokenId, model.imageTokenId, 2, 3};
        ctx.inputTokens = static_cast<int>(ctx.allTokens.size());
        ctx.generationConfig.input_token_length = 1;
        ctx.multimodalInput["image_frames"] = {new Data(FLOAT32)};
        Data *digest = new Data(INT32, {1, 8});
        digest->Allocate();
        std::fill_n(reinterpret_cast<int *>(digest->cpuData), 8, 42);
        ctx.multimodalInput["image_cache_keys"] = {digest};

        model.OnResponseContextCreated(&ctx);
        const auto &state = model.requestStates.at(&ctx.pastKeyValues.front().first);
        const bool valid = ctx.generationConfig.input_token_length == ctx.inputTokens &&
            ctx.prefixImages.size() == 1 && ctx.prefixImages.front().first == 1 &&
            state.prefixImages == ctx.prefixImages && state.hasMultimodalInput;
        model.OnResponseContextRemoved(&ctx);
        return valid;
    }

    static bool TestVideoPrefixKeys() {
        ResponseContext ctx;
        // Two timestamp groups in the first clip, then one image and a second clip.
        ctx.allTokens = {1, 20, 20, 2, 20, 20, 3, 10, 10, 4, 20, 20, 5};
        ctx.multimodalInput["video_frames"] = {new Data(FLOAT32), new Data(FLOAT32)};
        ctx.multimodalInput["image_frames"] = {new Data(FLOAT32)};
        auto add = [&](const char *name, int n, int width) {
            auto *tensor = new Data(INT32, {n, width});
            tensor->Allocate();
            ctx.multimodalInput[name] = {tensor};
            auto *values = reinterpret_cast<int *>(tensor->cpuData);
            std::fill_n(values, n * width, 1);
            return values;
        };
        int *grid = add("video_grid_thw", 2, 3);
        grid[0] = 2;
        add("image_cache_keys", 1, 8);
        ctx.SetMediaPrefixKeys(10, 20);
        if (!ctx.prefixImages.empty()) return false;
        int *keys = add("video_cache_keys", 2, 8);
        keys[8] = 7;
        ctx.SetMediaPrefixKeys(10, 20);
        if (ctx.prefixImages.size() != 3 || ctx.prefixImages[0].first != 1 ||
            ctx.prefixImages[1].first != 7 || ctx.prefixImages[2].first != 10 ||
            ctx.prefixImages[2].second[0] != 7) return false;
        ctx.SetImagePrefixKeys(10);
        if (!ctx.prefixImages.empty()) return false;
        ctx.allTokens.insert(ctx.allTokens.begin(), {10, 20, 3});
        int *quoted = add("media_literal_positions", 2, 1);
        quoted[0] = 0;
        quoted[1] = 1;
        ctx.SetMediaPrefixKeys(10, 20);
        if (ctx.prefixImages.size() != 3 || ctx.prefixImages[0].first != 4 ||
            ctx.prefixImages[1].first != 10 || ctx.prefixImages[2].first != 13) return false;
        // A quoted video pad immediately preceding a real one ends its own run.
        ctx.allTokens[3] = 20;
        quoted[1] = 3;
        ctx.allTokens[1] = 1;
        ctx.SetMediaPrefixKeys(10, 20);
        if (ctx.prefixImages.size() != 3 || ctx.prefixImages[0].first != 4) return false;
        quoted[1] = 0;
        ctx.SetMediaPrefixKeys(10, 20);
        if (!ctx.prefixImages.empty()) return false;
        quoted[1] = 3;
        grid[0] = 3;
        ctx.SetMediaPrefixKeys(10, 20);
        return ctx.prefixImages.empty();
    }

    static bool TestMediaTextTail() {
        Qwen4ExpModel::RequestState state;
        state.hasMultimodalInput = true;
        state.mtpState = std::make_shared<Qwen4ExpModel::MtpRuntimeState>();
        state.mtpState->hasDeferredTargetHidden = true;
        state.mtpState->deferredPosition = {9, 9, 9};
        auto &draft = state.mtpState->attentionState;
        draft.hasMultimodalInput = true;
        const std::vector<float> triples{7, 7, 7, 8, 8, 8};
        for (auto *owner : {&state, &draft})
            owner->indexerTailPositionTensors[0] =
                std::make_shared<Data>(FLOAT32, std::vector<int>{2, 3}, triples);
        for (bool scalar : {true, false}) {
            using Layout = Qwen4ExpModel::PositionLayout;
            Qwen4ExpModel::SetPositionLayout(state, scalar ? Layout::CompactMedia : Layout::Media);
            if (state.mtpState->deferredPosition != std::vector<int>(scalar ? 1 : 3, 9)) return false;
            for (auto *owner : {&state, &draft}) {
                const Data &tail = *owner->indexerTailPositionTensors.at(0);
                const auto expected = scalar ? std::vector<float>{7, 8} : triples;
                if (!owner->hasMultimodalInput || owner->UsesMediaPositions() == scalar ||
                    tail.dims != (scalar ? std::vector<int>{2} : std::vector<int>{2, 3}) ||
                    !std::equal(expected.begin(), expected.end(), reinterpret_cast<const float *>(tail.cpuData)))
                    return false;
            }
        }
        return true;
    }

    static bool TestDraftPositionRollback() {
        Qwen4ExpModel model;
        Configure(model);
        Qwen4ExpModel::RequestState state;
        state.hasMultimodalInput = true;
        state.indexerRawKeys[0] = {1, 2, 3};
        state.indexerPositions[0] = {1, 1, 1, 2, 4, 5, 2, 4, 6};
        state.indexerBlockKeys[0] = {10};
        Qwen4ExpModel::RequestRuntimeCheckpoint checkpoint;
        model.CaptureRequestRuntimeCheckpoint(state, {{0, 3}}, checkpoint);
        state.indexerRawKeys[0].push_back(4);
        state.indexerPositions[0].insert(state.indexerPositions[0].end(), {7, 7, 7});
        state.indexerBlockKeys[0].push_back(20);
        model.RestoreRequestRuntimeCheckpoint(state, checkpoint);
        return state.indexerRawKeys[0] == std::vector<float>{1, 2, 3} &&
            state.indexerPositions[0] == std::vector<float>{1, 1, 1, 2, 4, 5, 2, 4, 6} &&
            state.indexerBlockKeys[0] == std::vector<float>{10};
    }

    static bool TestTextMediaBoundary(int length) {
        Qwen4ExpModel model;
        Configure(model);
        ResponseContext ctx;
        ctx.Init(1, FLOAT32, FLOAT32);
        Fill(model, ctx, length, 1200);
        auto &state = model.requestStates[&ctx.pastKeyValues[0].first];
        const auto positions = state.indexerPositions[0];
        using Layout = Qwen4ExpModel::PositionLayout;
        Qwen4ExpModel::SetPositionLayout(state, Layout::Media);
        if (state.indexerPositions[0].size() != 3 * positions.size()) return false;
        for (int i = 0; i < 3 * length; ++i)
            if (state.indexerPositions[0][i] != positions[i / 3]) return false;
        const int start = length + std::max(2, GetPageLen());
        state.prefixImages = {{start, {42}}};
        state.mediaEnd = start + 16;
        // An intermediate patch must not become a checkpoint.
        state.prefixImages.front().first = length - 1;
        model.MaybeRecordPrefixSnapshot(ctx.pastKeyValues, state, state.mediaEnd + 10);
        if (!model.prefixSnapshots.empty()) return false;
        state.prefixImages.front().first = start;
        model.MaybeRecordPrefixSnapshot(ctx.pastKeyValues, state, state.mediaEnd + 10);
        if (model.prefixSnapshots.size() != 1) return false;
        const auto &snapshot = model.prefixSnapshots.front();
        if (!snapshot->MatchesPrefix(ctx.allTokens, {}) ||
            !snapshot->MatchesPrefix(ctx.allTokens, {{start, {17}}}) ||
            snapshot->MatchesPrefix(ctx.allTokens, {{length - 1, {17}}})) return false;
        ResponseContext image;
        image.Init(1, FLOAT32, FLOAT32);
        image.cacheLen = length;
        image.prefixImages = {{start, {17}}};
        if (!RestoreFirst(model, image)) return false;
        const auto &reused = model.requestStates.at(&image.pastKeyValues[0].first);
        if (!reused.UsesMediaPositions() || reused.indexerPositions.at(0).size() != 3 * positions.size())
            return false;
        ResponseContext text;
        text.Init(1, FLOAT32, FLOAT32);
        text.cacheLen = length;
        if (!RestoreFirst(model, text)) return false;
        const auto &restored = model.requestStates.at(&text.pastKeyValues[0].first);
        return !restored.hasMultimodalInput && restored.indexerPositions.at(0) == positions;
    }

    static bool TestImageIdentity(int length) {
        Qwen4ExpModel model;
        Configure(model);
        ++length; // Leave one uncompressed QSA row at the image boundary.
        ResponseContext context;
        context.Init(1, FLOAT32, FLOAT32);
        Fill(model, context, length, 1200);
        auto &state = model.requestStates[&context.pastKeyValues[0].first];
        state.hasMultimodalInput = true;
        state.mediaEnd = length;
        state.indexerPositions[0].resize(3 * length);
        state.indexerTailKeyTensors[0] = std::make_shared<Data>(
            FLOAT32, std::vector<int>{1, 1}, std::vector<float>{3.0f});
        state.indexerTailPositionTensors[0] = std::make_shared<Data>(
            FLOAT32, std::vector<int>{1, 3}, std::vector<float>{0, 1, 2});
        state.indexerBlockKeyTensors[0] = std::make_shared<Data>(
            FLOAT32, std::vector<int>{length / 2, 1}, state.indexerBlockKeys[0]);
        const ResponseContext::PrefixImage first{1, {42}};
        state.prefixImages = {first};
        if (Record(model, context.pastKeyValues) != 1) return false;
        const auto &snapshot = *model.prefixSnapshots.front();
        const auto &layer = snapshot.layers[0];
        if (!layer.qsaDeviceCache || snapshot.tensorBytes != layer.first.GetBytes() + layer.second.GetBytes() +
            layer.qsaBlockKeys.GetBytes() + layer.qsaTailKeys.GetBytes() + layer.qsaTailPositions.GetBytes()) return false;
        const auto &tokens = context.allTokens;
        return model.FindPrefixSnapshotLocked(tokens, length, length, {first}) &&
               model.FindPrefixSnapshotLocked(tokens, length, length, {first, {length, {84}}}) &&
               !model.FindPrefixSnapshotLocked(tokens, length, length, {{1, {84}}}) &&
               !model.FindPrefixSnapshotLocked(tokens, length, length, {{2, {42}}}) &&
               !model.FindPrefixSnapshotLocked(tokens, length, length, {});
    }

    static bool TestRankSnapshots(int length) {
        Qwen4ExpModel rank0, rank1;
        Configure(rank0);
        Configure(rank1);
        rank0.threadTpRank = 0;
        rank1.threadTpRank = 1;
        struct ResetRanks {
            int &a, &b;
            ~ResetRanks() { a = b = -1; }
        } resetRanks{rank0.threadTpRank, rank1.threadTpRank};
        ResponseContext a, b;
        a.Init(1, FLOAT32, FLOAT32);
        b.Init(1, FLOAT32, FLOAT32);
        Fill(rank0, a, length, 1200);
        Fill(rank1, b, length, 1200);
        // The shards deliberately differ: restoring rank 0 on both ranks
        // would pass token-boundary checks but silently corrupt attention.
        reinterpret_cast<float *>(b.pastKeyValues[0].second.cpuData)[0] = 7.0f;
        auto &state1 = rank1.requestStates[&b.pastKeyValues[0].first];
        state1.previousToken1 = 91;
        state1.convHistory = {8.0f, 9.0f};
        if (Record(rank0, a.pastKeyValues) != 1) return false;
        const std::vector<Qwen4ExpModel *> models{&rank0, &rank1};
        auto tokens = a.allTokens;
        tokens.push_back(99);
        if (Qwen4ExpModel::FindCommonPrefixSnapshot(models, tokens, length)) return false;
        if (Record(rank1, b.pastKeyValues) != 1) return false;
        auto pinned = Qwen4ExpModel::FindCommonPrefixSnapshot(models, tokens, length);
        if (!pinned || pinned->ranks.size() != 2 || pinned->cachedLen != length) return false;

        // A newer snapshot on one rank must fall back to the older complete
        // set. Divergent token histories must never match by length alone.
        Fill(rank0, a, length * 2, 1200);
        if (Record(rank0, a.pastKeyValues) != 2) return false;
        auto common = Qwen4ExpModel::FindCommonPrefixSnapshot(models, a.allTokens, length * 2);
        if (!common || common->cachedLen != length) return false;
        auto divergent = a.allTokens;
        divergent[0] = -1;
        if (Qwen4ExpModel::FindCommonPrefixSnapshot(models, divergent, length * 2)) return false;
        rank1.prefixSnapshots.clear();
        if (Qwen4ExpModel::FindCommonPrefixSnapshot(models, tokens, length)) return false;

        // Pending hits pin every shard even if the store evicts them. A new
        // request receives independent writable CPU tensors and PLE history.
        ResponseContext restored0, restored1, again;
        for (auto *context : {&restored0, &restored1, &again}) context->Init(1, FLOAT32, FLOAT32);
        if (!rank0.RestorePrefixSnapshot(restored0.pastKeyValues, GenerationConfig(), pinned->ranks[0]) ||
            !rank1.RestorePrefixSnapshot(restored1.pastKeyValues, GenerationConfig(), pinned->ranks[1])) return false;
        if (reinterpret_cast<float *>(restored0.pastKeyValues[0].second.cpuData)[0] != 3.0f ||
            reinterpret_cast<float *>(restored1.pastKeyValues[0].second.cpuData)[0] != 7.0f) return false;
        auto &restoredState = rank1.requestStates[&restored1.pastKeyValues[0].first];
        if (restoredState.previousToken1 != 91 || restoredState.convHistory != std::vector<float>({8, 9}) ||
            restoredState.indexerRawKeys[0].size() != (size_t)length) return false;
        reinterpret_cast<float *>(restored1.pastKeyValues[0].second.cpuData)[0] = -1.0f;
        if (!rank1.RestorePrefixSnapshot(again.pastKeyValues, GenerationConfig(), pinned->ranks[1]) ||
            reinterpret_cast<float *>(again.pastKeyValues[0].second.cpuData)[0] != 7.0f) return false;

        rank1.autoWarmupRunning.store(true);
        Fill(rank1, b, length * 3, 1200);
        if (Record(rank1, b.pastKeyValues) != 0) return false;
        rank1.autoWarmupRunning.store(false);
        state1.hasMultimodalInput = true;
        if (Record(rank1, b.pastKeyValues) != 0) return false;
        return true;
    }
};
}

using namespace fastllm;

class DirectDecodeFixture : public Qwen4ExpModel {
public:
    size_t records = 0;
    int Forward(const Data &, const Data &, const Data &,
                std::vector<std::pair<Data, Data>> &kv,
                const GenerationConfig &, const LastTokensManager &,
                std::vector<float> *) override {
        records = Qwen4PrefixCacheTestAccess::Record(*this, kv);
        return 7;
    }
};

static void SetEnv(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int main() {
    SetEnv("FASTLLM_PREFIX_CACHE", "1");
    SetEnv("FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", "1");
    SetEnv("FASTLLM_QWEN4_ENABLE_MTP", "0");
    SetEnv("FT_NUMAS", "1");
    SetMoeCudaCacheBytes(0);
    SetDeviceMap({{"cpu", 1}});
    const int length = std::max(2, GetPageLen() * 2);
    int failures = 0;
    auto check = [&](bool condition, const char *message) {
        if (!condition) { std::cerr << message << '\n'; ++failures; }
    };
    check(Qwen4PrefixCacheTestAccess::TestColdMediaAdmission(), "cold image prompt lost its length or cache identity");
    check(Qwen4PrefixCacheTestAccess::TestVideoPrefixKeys(), "incorrect mixed image/video prefix keys");
    check(Qwen4PrefixCacheTestAccess::TestMediaTextTail(), "text positions changed after compact/restore");
    check(Qwen4PrefixCacheTestAccess::TestDraftPositionRollback(), "draft rollback lost image coordinates");
    check(Qwen4PrefixCacheTestAccess::TestTextMediaBoundary(length), "invalid text/media checkpoint");
    check(Qwen4PrefixCacheTestAccess::TestImageIdentity(length),
          "image digest, positions or boundary not enforced");
    check(Qwen4PrefixCacheTestAccess::TestServingSlotAdmission(),
          "GDN slot admission exceeded capacity or failed to reuse a released slot");
    check(Qwen4PrefixCacheTestAccess::TestPageLoans(), "KV page run leaked, overlapped or lost its reserve");
    check(Qwen4PrefixCacheTestAccess::TestExactPromptBoundary(), "exact prompt did not leave one logits token");
    check(Qwen4PrefixCacheTestAccess::TestDecodeBoundary(), "decode endpoint or prompt snapshot was lost");
    check(Qwen4PrefixCacheTestAccess::TestPageAdmission(),
          "physical KV growth credits did not queue or release the waiting request");
    check(Qwen4PrefixCacheTestAccess::TestRankSnapshots(length),
          "TP snapshot completeness, shard isolation or eviction recovery failed");
    check(Qwen4PrefixCacheTestAccess::TestNumaWeightsPrepared(),
          "NUMA expert source storage survived preparation without a GPU cache");

    Qwen4ExpModel model;
    Qwen4PrefixCacheTestAccess::Configure(model);
    ResponseContext text;
    text.Init(1, FLOAT32, FLOAT32);
    model.OnResponseContextCreated(&text);
    Qwen4PrefixCacheTestAccess::Fill(model, text, length, 11);
    check(Qwen4PrefixCacheTestAccess::Record(model, text.pastKeyValues) == 1,
          "text snapshot was not recorded");

    ResponseContext restored;
    restored.Init(1, FLOAT32, FLOAT32);
    restored.allTokens = text.allTokens;
    restored.allTokens.push_back(99);
    restored.currentTokens = restored.allTokens;
    check(model.TryRestoreHistoryCache(restored.currentTokens, restored.cacheLen),
          "text snapshot lookup failed");
    model.OnResponseContextCreated(&restored);
    check(restored.cacheLen == length && restored.currentTokens == std::vector<int>{99} &&
          restored.pastKeyValues[0].second.dims == std::vector<int>({1, length, 1}) &&
          restored.pastKeyValues[0].second.cpuData != nullptr &&
          reinterpret_cast<float *>(restored.pastKeyValues[0].second.cpuData)[0] == 3.0f,
          "text snapshot KV was not restored");

    int firstToken = 211;
    for (const char *media : {"image_frames", "video_frames"}) {
        ResponseContext context;
        context.Init(1, FLOAT32, FLOAT32);
        context.multimodalInput[media] = {new Data(FLOAT32)};
        model.OnResponseContextCreated(&context);
        Qwen4PrefixCacheTestAccess::Fill(model, context, length, firstToken);
        const size_t before = Qwen4PrefixCacheTestAccess::Record(model, text.pastKeyValues);
        check(Qwen4PrefixCacheTestAccess::Record(model, context.pastKeyValues) == before,
              "media prefill polluted the independent snapshot store");
        context.cacheLen = length;
        check(!Qwen4PrefixCacheTestAccess::RestoreFirst(model, context),
              "media context accepted a text snapshot");
        context.cacheLen = 0;

        // Simulate later decode with only the persistent request state left.
        delete context.multimodalInput[media][0];
        context.multimodalInput.clear();
        Qwen4PrefixCacheTestAccess::Fill(model, context, length * 2, firstToken);
        check(Qwen4PrefixCacheTestAccess::Record(model, context.pastKeyValues) == before,
              "media decode resumed token-only snapshot recording");

        // Reusing storage for a new text request must not retain the media flag.
        model.OnResponseContextRemoved(&context);
        model.OnResponseContextCreated(&context);
        Qwen4PrefixCacheTestAccess::Fill(model, context, length * 3, firstToken + 200);
        check(Qwen4PrefixCacheTestAccess::Record(model, context.pastKeyValues) > before,
              "new text request retained the previous media restriction");
        model.OnResponseContextRemoved(&context);
        firstToken += 1000;
    }
    model.OnResponseContextRemoved(&text);
    model.OnResponseContextRemoved(&restored);

    DirectDecodeFixture direct;
    Qwen4PrefixCacheTestAccess::Configure(direct);
    ResponseContext context;
    context.Init(1, FLOAT32, FLOAT32);
    Qwen4PrefixCacheTestAccess::Fill(direct, context, length, 611);
    context.multimodalInput["image_frames"] = {new Data(FLOAT32)};
    Data token(FLOAT32, {1, 1}, {99}), position(FLOAT32, {1, 1}, {(float)length}), mask;
    const auto result = direct.ForwardMultimodal(
        token, mask, position, context.pastKeyValues, context.multimodalInput);
    check(result == std::vector<int>{7} && direct.records == 0,
          "direct multimodal decode bypassed snapshot isolation");
    direct.OnResponseContextRemoved(&context);
    check(Qwen4PrefixCacheTestAccess::TestConcurrentPromptBoundaries(), "32 short tool prefixes did not survive");
    SetEnv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "4");
    check(Qwen4PrefixCacheTestAccess::TestSharedSessionEndpoint(), "one session displaced a shared prompt endpoint");
    check(Qwen4PrefixCacheTestAccess::TestAtomicPromptReplacement(), "partial TP update displaced a recoverable prompt");
    check(Qwen4PrefixCacheTestAccess::TestPromptPriority(length), "intermediate boundary displaced a tool prefix");
    SetEnv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_MB", "1");
    check(Qwen4PrefixCacheTestAccess::TestPagedSnapshotBudget(), "shared KV charged as a dense snapshot");
    check(Qwen4PrefixCacheTestAccess::TestToolContinuations(length), "tool continuation displaced an unrelated chat");
    if (failures) return 1;
    std::cout << "Qwen4 multimodal snapshot isolation and text reuse: PASS\n";
    return 0;
}
