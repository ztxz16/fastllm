// Host-only descriptor regression. Fake device addresses are never submitted
// to CUDA; exercise the real validation, rebinding and request lifecycle code.
#include "devices/multicuda/fastllm-naive-context-indexer.h"
#include "naive_n05_tp.h"
#include "naive_n05_parallel.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace fastllm;
static void Check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

namespace fastllm {
struct NaiveN05PrefixCacheTestAccess : NaiveN05FlashModel {
    static void CheckAttentionPlan() {
        Check(FastllmCudaStablePrefillReduction({120, 120}),
              "SM120 ranks must share the stable prefill reduction");
        for (const std::vector<int> &archs : std::vector<std::vector<int>>{
                 {120, 90}, {90, 120}, {120, 121}, {120, 0}, {90, 90}, {}}) {
            Check(!FastllmCudaStablePrefillReduction(archs),
                  "unsupported rank must disable stable prefill for the whole group");
        }
        const NaiveVerifyAttentionPlan packed{true, false, false}, whole{false, true, true};
        Check(packed.ForLayer(true, false, false, true, true, false).packed &&
              !packed.ForLayer(true, true, false, true, false, false),
              "packed SWA requires the ring cache");
        Check(packed.ForLayer(false, false, true, true, false, true).packed &&
              !packed.ForLayer(false, true, true, true, false, true) &&
              !packed.ForLayer(false, false, false, true, false, true),
              "packed DSA requires local context indices and a materialized residual");
        Check(whole.ForLayer(true, true, false, false, true, false).swa &&
              !whole.ForLayer(true, false, false, false, true, false) &&
              whole.ForLayer(false, false, true, false, false, false).dsa,
              "whole-layer SWA and DSA accept their own producer state");
        for (int arch : {90, 100, 103, 120}) {
            NaiveVerifyAttentionPlan replica{};
            replica.replicaArch = arch;
            for (int requests : {0, 1, 2, 8, 16}) {
                const bool supported = requests == 1 || (arch != 120 && requests > 1);
                Check(replica.ForLayer(true, false, false, requests, true, false).replica == supported,
                      "replicated SWA must respect the cache request count on each architecture");
            }
        }
        // The plan must also track large batches and arbitrary request order.
        {
            TPDecodeState a, b;
            a.captured = b.captured = a.verifying = b.verifying = true;
            a.devices = b.devices = {0, 1};
            a.rows = 512; b.rows = 520; a.capacity = 2047; b.capacity = 200000;
            a.sequenceRows.assign(64, 8); b.sequenceRows.assign(65, 8);
            for (int i = 0; i < 2; ++i) {
                a.ranks.emplace_back(new TPDecodeState::Rank());
                b.ranks.emplace_back(new TPDecodeState::Rank(a.ranks[i]->storage));
            }
            Check(a.SharesServingBindings(b), "batch/context switch lost shared KV table");
            b.sequenceRows.assign(130, 4);
            Check(!a.SharesServingBindings(b), "incompatible verification widths shared a binding");
            b.sequenceRows.assign(65, 8);
            ++b.ncclGeneration;
            Check(!a.SharesServingBindings(b), "reused KV plan across communicator generations");
            --b.ncclGeneration;
            b.ranks.back().reset(new TPDecodeState::Rank());
            Check(!a.SharesServingBindings(b), "reused a different rank's KV table");
        }
        {
            AttentionParallelState::RequestPlan plan;
            PagedCacheManager pool;
            pool.SetMaxPages(8);
            std::vector<Data> keys(3);
            std::vector<std::pair<Data *, Data *>> kv;
            std::unordered_map<const Data *, uint64_t> live;
            for (int row = 0; row < 3; ++row) {
                Data &key = keys[row];
                key.Resize({1, 13, 1});
                kv.emplace_back(&key, &key);
                live[&key] = row + 1;
                key.pagedKVCacheData = &pool; key.pageLen = 16;
                key.pageIndex = {pool.GetUnusedPageIndex(true)};
                plan.pageTails[&pool].emplace_back(&key, row);
                plan.requests.push_back({&key, uint64_t(row + 1), 13, row == 1 ? 14 : 16});
            }
            std::vector<int> counts(3, 2);
            pool.Pick(keys[2].pageIndex);
            Check(plan.RetainInOrder(&counts) == std::vector<int>({0, -1, -1}), "stable batch missed growth or shared tail");
            pool.ReleasePageIndices(keys[2].pageIndex);
            Check(plan.RetainInOrder(&counts) == std::vector<int>({0, -1, 2}), "stable batch retained stale sharing");
            std::vector<GenerationConfig> configs(3);
            TargetBatch batch{kv, configs, counts, 1};
            std::swap(kv.front(), kv.back());
            pool.Pick(keys[2].pageIndex);
            Check(plan.Reorder(batch, 3, live, &counts) == std::vector<int>({-1, -1, 0}),
                  "compaction lost a valid source slot or reused growth/COW rows");
            Check(plan.pageTails.at(&pool).size() == 1 && plan.pageTails.at(&pool).front().second == 2,
                  "stale page tail survived reordering");
            pool.ReleasePageIndices(keys[2].pageIndex);
            for (auto &key : keys) { pool.ReleasePageIndices(key.pageIndex); key.pagedKVCacheData = nullptr; }
        }
        for (int count : {1, 256, 512, 513, 1024, 1025}) {
            std::vector<Data> roots(count);
            std::vector<std::pair<Data *, Data *>> kv;
            std::vector<GenerationConfig> configs(count);
            std::vector<int> lengths(count, 1);
            std::unordered_map<const Data *, uint64_t> live;
            for (int row = 0; row < count; ++row) {
                roots[row].Resize({1, 4096 + row, 16});
                kv.emplace_back(&roots[row], &roots[row]);
                live[&roots[row]] = row + 1;
            }
            TargetBatch batch{kv, configs, lengths, 1};
            AttentionParallelState::RequestPlan plan;
            Check(plan.Remember(batch, 7, live, batch.Size()), "DP plan capture failed");
            Check(plan.Matches(batch, 7, live, batch.Size()), "stable DP plan rejected");
            Check(!plan.CanAppend(), "unreserved DP plan allowed append");
            std::vector<int> limits;
            for (auto &root : roots) limits.push_back(root.dims[1] + 1);
            Check(plan.Remember(batch, 7, live, batch.Size(), &limits) && plan.CanAppend(),
                  "reserved DP plan rejected");
            ++roots.back().dims[1];
            Check(plan.Remember(batch, 7, live, batch.Size()) && !plan.CanAppend(),
                  "DP physical capacity boundary missed");
            --roots.back().dims[1];
            Check(plan.Remember(batch, 8, live, batch.Size()) && !plan.CanAppend(),
                  "DP epoch change retained stale capacity");
            Check(plan.Remember(batch, 7, live, batch.Size(), &limits) && plan.CanAppend(),
                  "DP capacity rebind failed");
            Check(!plan.Matches(batch, 8, live, batch.Size()), "DP global invalidation missed");
            const Data *last = &roots.back();
            ++live[last];
            Check(!plan.Matches(batch, 7, live, batch.Size()), "DP cache mutation/ABA missed");
            --live[last];
            live.erase(last);
            Check(!plan.Matches(batch, 7, live, batch.Size()), "DP removed request reused");
            live[last] = count;
            ++roots.back().dims[1];
            Check(!plan.Matches(batch, 7, live, batch.Size()), "DP length/rollback mismatch missed");
            --roots.back().dims[1];
            if (count > 1) {
                std::swap(kv.front(), kv.back());
                Check(!plan.Matches(batch, 7, live, batch.Size()), "DP reorder missed");
                roots.back().dataDeviceIds = {1};
                const auto retained = plan.Reorder(batch, count, live, nullptr);
                Check(retained.front() == -1 && retained.back() == 0, "moved owner retained a physical binding");
                for (int i = 1; i + 1 < count; ++i)
                    Check(retained[i] == i, "one owner change discarded an unrelated binding");
                roots.back().dataDeviceIds.clear();
                std::swap(kv.front(), kv.back());
                Check(plan.Remember(batch, 7, live, count, &limits), "failed to restore test batch");
            }
            kv.pop_back(); lengths.pop_back(); configs.pop_back();
            Check(!plan.Matches(batch, 7, live, batch.Size()), "DP compaction missed");
            Check(plan.Remember(batch, 7, live, batch.Size()) && plan.Matches(batch, 7, live, batch.Size()),
                "DP compacted plan not reusable");
            if (batch.Size()) {
                plan.lengthFields.resize(batch.Size());
                for (int row = 0; row < batch.Size(); ++row)
                    plan.lengthFields[row].push_back({&roots[row].dims[1], &roots[row].lastPageLen, 128});
                Check(plan.AdvanceMetadata(128), "DP cached metadata update rejected");
                for (int row = 0; row < batch.Size(); ++row) {
                    Check(roots[row].dims[1] == plan.requests[row].length + 1,
                          "DP cached metadata length mismatch");
                    Check(roots[row].lastPageLen == plan.requests[row].length % 128 + 1,
                          "DP cached metadata page boundary mismatch");
                }
            }
        }
    }
    std::vector<std::unique_ptr<ResponseContext>> contexts;
    std::vector<std::shared_ptr<TPDecodeState::Storage>> storage;
    NaiveN05PrefixCacheTestAccess() {
        const std::vector<int> verifyBucketsAbove16 = {
            18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48,
            56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 256, 512, 1024, 2048, 4096, 8192
        };
        for (int groups : {1, 2, 4, 8}) {
            attentionDP = groups;
            for (int requests : {1, 17, 73, 75, 77, 513, 769, 1024, 1025, 1536, 2048, 2049, 3072, 4097}) {
                const int peak = (requests + groups - 1) / groups;
                draftEnabled = false;
                const auto buckets = LocalServingGraphBuckets(requests);
                for (int live = 1; live <= peak; ++live) {
                    const auto shape = DecodeGraphBatch::Select(live, buckets);
                    Check(shape && shape.graphRows >= live && shape.graphRows - live < 8,
                          "decode graph must cover every admitted owner batch");
                }
                draftEnabled = true;
                const int window = std::min(requests, peak + (peak + 3) / 4);
                const auto verify = LocalServingGraphBuckets(requests);
                for (int live = 1; live <= window; ++live) {
                    int expected = live;
                    if (live > 16 && !NaiveAllSpeculativeGraphBatches()) {
                        const auto next = std::lower_bound(verifyBucketsAbove16.begin(), verifyBucketsAbove16.end(), live);
                        Check(next != verifyBucketsAbove16.end(), "missing expected verification bucket");
                        expected = std::min(*next, window);
                    }
                    Check(DecodeGraphBatch::Select(live, verify).graphRows == expected,
                          "verification graph selected the wrong owner batch size");
                }
            }
        }
        draftEnabled = false;
        attentionDP = 1;
        block_cnt = 48;
        maxBatch = 352;
        max_positions = 200000;
        window = 128;
        tpDevices = {0, 1, 2, 3};
        dataType = kvCacheDataType = moeAtype = BFLOAT16;
        full = {16, 4, 32, 16, 10000.f};
        sliding = {16, 8, 32, 16, 10000.f};
        slidingLayers.resize(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer)
            slidingLayers[layer] = layer % 2;
        SetSaveHistoryChat(false);
        SetCudaEmbedding(true);
        auto s = std::make_shared<TPServingState>();
        tpServingState = s;
        s->sealed = true;
        s->generation = FastllmGetNcclGeneration();
        s->batchBuckets = DecodeGraphBatchBuckets(maxBatch);
        for (int rank = 0; rank < 4; ++rank) {
            auto v = std::make_shared<TPDecodeState::Storage>();
            v->maxRows = s->batchBuckets.back();
            v->hostCache.resize((size_t)v->maxRows * block_cnt * 4);
            storage.push_back(v);
        }
        for (int rows : s->batchBuckets) {
            auto state = std::make_shared<TPDecodeState>();
            state->captured = true;
            state->capacity = 131072;
            state->rows = rows;
            for (auto &v : storage)
                state->ranks.emplace_back(new TPDecodeState::Rank(v));
            s->graphs[{rows, 131072}] = state;
        }
        for (int row = 0; row < maxBatch; ++row) {
            auto context = std::make_unique<ResponseContext>();
            context->Init(block_cnt, BFLOAT16, BFLOAT16);
            OnResponseContextCreated(context.get());
            for (int layer = 0; layer < block_cnt; ++layer)
                for (int part = 0; part < 2; ++part) {
                    auto &cfg = slidingLayers[layer] ? sliding : full;
                    auto &pair = context->pastKeyValues[layer];
                    Data &root = part ? pair.second : pair.first;
                    const int width = cfg.kvHeads * (part ? cfg.valueDim : cfg.headDim) +
                                      (!part && !slidingLayers[layer] ? PackedIndexerWidth() : 0);
                    const int length = slidingLayers[layer] ? 127 : 81920 + row % 97;
                    const int capacity = slidingLayers[layer] ? 128 : 200000;
                    root.Resize({1, length, width});
                    root.expansionDims = {1, capacity, width};
                    root.dataDevice = DataDevice::CUDA;
                    root.multiDeviceData = true;
                    root.dataDeviceIds = tpDevices;
                    for (int rank = 0; rank < 4; ++rank) {
                        auto *local = new Data(BFLOAT16);
                        const int localWidth =
                            std::max(1, cfg.kvHeads / 4) * (part ? cfg.valueDim : cfg.headDim) +
                            (!part ? LocalIndexerCacheWidth(layer, rank) : 0);
                        local->Resize({1, length, localWidth});
                        local->expansionDims = {1, capacity, localWidth};
                        local->strides = {(size_t)capacity * localWidth, (size_t)localWidth, 1};
                        local->dataDevice = DataDevice::CUDA;
                        local->dataDeviceIds = {rank};
                        local->isFake = true;
                        local->cudaData =
                            (void *)(uintptr_t(0x100000) +
                                     (((size_t)row * block_cnt + layer) * 8 + rank * 2 + part) * 256);
                        root.multiDeviceDatas[rank] = local;
                    }
                }
            contexts.push_back(std::move(context));
        }
    }
    ~NaiveN05PrefixCacheTestAccess() override {
        // These are CPU-only mock graph records, never CUDA graph handles.
        for (auto &entry : tpServingState->graphs)
            entry.second->ranks.clear();
        tpDecodeState.reset();
        tpServingState.reset();
        storage.clear();
    }
    struct Batch {
        std::vector<std::pair<Data *, Data *>> kv;
        std::vector<GenerationConfig> configs;
        std::vector<int> lengths;
        TargetBatch target;
        Data ids;
        Batch(NaiveN05PrefixCacheTestAccess &model, const std::vector<int> &order)
            : configs(order.size()), lengths(order.size(), 1), target{kv, configs, lengths, model.block_cnt},
              ids(FLOAT32, {1, (int)order.size()}) {
            for (int row : order)
                for (auto &pair : model.contexts[row]->pastKeyValues)
                    kv.emplace_back(&pair.first, &pair.second);
        }
    };
    void Prepare(Batch &batch, bool force) {
        if (force)
            ++tpCacheEpoch;
        ReorderTensorParallelServingCache(&batch.target);
        std::vector<int *> lengths;
        LogitsSelection selection;
        const auto oldExpected = tpServingState->expectedLengths;
        const auto oldBindings = tpServingState->cachePointers;
        const auto oldActive = tpDecodeState;
        std::shared_ptr<TPDecodeState> preview;
        Check(PrepareTensorParallelServingDecode(batch.ids, selection, lengths, &batch.target, false, &preview),
              "graph admission preview failed");
        Check(preview && tpServingState->expectedLengths == oldExpected &&
              tpServingState->cachePointers == oldBindings && tpDecodeState == oldActive && lengths.empty(),
              "admission preview changed live KV bindings or advanced a token");
        Check(PrepareTensorParallelServingDecode(batch.ids, selection, lengths, &batch.target, false),
              "graph preparation failed");
        const int rows = batch.target.Size();
        for (int rank = 0; rank < 4; ++rank)
            for (int layer = 0; layer < block_cnt; ++layer) {
                auto &v = *storage[rank];
                for (int row = 0; row < v.maxRows; ++row)
                    for (int part = 0; part < 2; ++part) {
                        void *wanted = nullptr;
                        if (row < rows) {
                            Data &root = part ? batch.target.Value(row, layer) : batch.target.Key(row, layer);
                            wanted = root.multiDeviceDatas.at(rank)->cudaData;
                        }
                        Check(v.hostCache[((size_t)layer * v.maxRows + row) * 4 + part] == wanted,
                              "stale/reordered graph pointer");
                    }
            }
        // Simulate a successful graph's metadata commit, preserving SWA rings.
        for (int row = 0; row < rows; ++row) {
            const int next = batch.target.Key(row, 0).dims[1] + 1;
            for (int layer = 0; layer < block_cnt; ++layer)
                for (int part = 0; part < 2; ++part) {
                    const int length = slidingLayers[layer] ? 127 : next;
                    size_t slot = ((size_t)row * block_cnt + layer) * 8 + part;
                    for (int rank = 0; rank < 4; ++rank)
                        *lengths[slot + rank * 2] = length;
                    *lengths[(size_t)rows * block_cnt * 8 + ((size_t)row * block_cnt + layer) * 2 + part] =
                        length;
                }
        }
    }
    void Run() {
        std::vector<int> order(maxBatch);
        std::iota(order.begin(), order.end(), 0);
        // Model a live decode batch interrupted by prefill on twelve other
        // requests, including rows inserted ahead of surviving graph bindings.
        std::vector<int> initial(order.begin() + 12, order.end());
        Batch beforePrefill(*this, initial);
        Prepare(beforePrefill, false);
        for (int i = 0; i < 12; ++i)
            InvalidateTensorParallelCache(&contexts[i]->pastKeyValues.front().first);
        Batch first(*this, order);
        ReorderTensorParallelServingCache(&first.target);
        auto retainedRows = ReusableTensorParallelServingRows(&first.target);
        Check(std::count(retainedRows.begin(), retainedRows.end(), 1) == maxBatch - 12,
              "new prefill invalidated surviving rows");
        Prepare(first, false);
        // An owned layout mutation revalidates only that request and binds its
        // actual replacement addresses, even if the row order did not change.
        InvalidateTensorParallelCache(&first.target.Key(7, 0));
        for (int layer = 0; layer < block_cnt; ++layer)
            for (Data *root : {&first.target.Key(7, layer), &first.target.Value(7, layer)})
                for (auto &entry : root->multiDeviceDatas)
                    entry.second->cudaData = (void *)(uintptr_t(entry.second->cudaData) + 16);
        ReorderTensorParallelServingCache(&first.target);
        retainedRows = ReusableTensorParallelServingRows(&first.target);
        Check(std::count(retainedRows.begin(), retainedRows.end(), 1) == maxBatch - 1,
              "owned mutation invalidated unrelated rows");
        // A failed dirty-row validation must not publish stale descriptors.
        auto *local = first.target.Key(7, 0).multiDeviceDatas.at(0);
        void *address = local->cudaData;
        local->cudaData = nullptr;
        std::vector<int *> rejectedLengths;
        LogitsSelection selection;
        Check(!PrepareTensorParallelServingDecode(first.ids, selection, rejectedLengths, &first.target, false),
              "invalid new row accepted");
        Check(rejectedLengths.empty(), "failed validation published cache lengths");
        local->cudaData = address;
        Prepare(first, false);
        InvalidateTensorParallelCache();
        retainedRows = ReusableTensorParallelServingRows(&first.target);
        Check(std::count(retainedRows.begin(), retainedRows.end(), 1) == 0,
              "unknown layout mutation did not invalidate all rows");
        Prepare(first, false);
        Check(CanReuseTensorParallelServingCache(&first.target), "stable batch not reusable");
        // A retired row is physically destroyed; surviving cache lengths must
        // never dereference it, even when its row is in the middle of the batch.
        OnResponseContextRemoved(contexts[173].get());
        contexts[173].reset();
        order.erase(order.begin() + 173);
        Batch smaller(*this, order);
        ReorderTensorParallelServingCache(&smaller.target);
        Check(CanReuseTensorParallelServingCache(&smaller.target), "surviving requests invalidated");
        Prepare(smaller, false);
        std::reverse(order.begin(), order.end());
        Batch reversed(*this, order);
        Prepare(reversed, false);
        Check(CanReuseTensorParallelServingCache(&reversed.target), "reordered plan not reusable");
        auto *ctx = contexts[order[7]].get();
        OnResponseContextRemoved(ctx);
        OnResponseContextCreated(ctx);
        Check(!CanReuseTensorParallelServingCache(&reversed.target), "ABA identity revived an old plan");
        Prepare(reversed, false);
        ++tpCacheEpoch;
        Check(!CanReuseTensorParallelServingCache(&reversed.target), "layout epoch ignored");
        Prepare(reversed, false);
        const int row = 5;
        auto &root = reversed.target.Key(row, 0);
        root.dims[1]++;
        Check(!CanReuseTensorParallelServingCache(&reversed.target), "unexpected length accepted");
        root.dims[1]--;
        const int limit = tpServingState->capacityLimits[row];
        tpServingState->capacityLimits[row] = root.dims[1];
        Check(!CanReuseTensorParallelServingCache(&reversed.target), "capacity boundary ignored");
        Check(CanReuseTensorParallelServingCache(&reversed.target, false),
              "growth preparation must retain descriptors");
        tpServingState->capacityLimits[row] = limit;
        std::thread lifecycle([&] {
            for (int i = 0; i < 1000; ++i) {
                ResponseContext unrelated;
                unrelated.Init(block_cnt, BFLOAT16, BFLOAT16);
                OnResponseContextCreated(&unrelated);
                OnResponseContextRemoved(&unrelated);
            }
        });
        bool retained = true;
        for (int i = 0; i < 2000; ++i)
            retained &= CanReuseTensorParallelServingCache(&reversed.target);
        lifecycle.join();
        Check(retained, "unrelated request lifecycle invalidated survivors");
        // Check both full validation and incremental rebinding for permutations.
        for (bool force : {true, false}) {
            for (int step = 0; step < 8; ++step) {
                std::rotate(order.begin(), order.begin() + 1, order.end());
                Batch batch(*this, order);
                Prepare(batch, force);
            }
        }
        // Exercise in-place compaction repeatedly, including the shifted root
        // length suffix, with the removed Data objects already freed.
        for (int i = 0; i < 40; ++i) {
            size_t slot = (size_t)(i * 37) % order.size();
            int removed = order[slot];
            OnResponseContextRemoved(contexts[removed].get());
            contexts[removed].reset();
            order.erase(order.begin() + slot);
            Batch b(*this, order);
            Prepare(b, false);
            Check(CanReuseTensorParallelServingCache(&b.target), "compacted plan not reusable");
        }
    }
};
} // namespace fastllm
int main() {
    try {
        SetDeviceMap({{"cpu", 1}});
        SetThreads(1);
        NaiveN05PrefixCacheTestAccess::CheckAttentionPlan();
        NaiveN05PrefixCacheTestAccess model;
        std::promise<void> ready;
        auto readyFuture = ready.get_future();
        std::exception_ptr error;
        model.mainLoop = new std::thread([&] {
            readyFuture.wait();
            try {
                model.Run();
            } catch (...) {
                error = std::current_exception();
            }
        });
        ready.set_value();
        model.mainLoop->join();
        delete model.mainLoop;
        model.mainLoop = nullptr;
        if (error)
            std::rethrow_exception(error);
        std::cout << "SERVING METADATA PASS\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
