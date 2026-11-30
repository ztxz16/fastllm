#include "models/naive_n05_flash.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-event.h"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "utils/utils.h"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cmath>
#include <climits>
#include <stdexcept>
#include <algorithm>
#include <condition_variable>
#include <thread>
using namespace fastllm;
static int device = 0;
void Check(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
Data BF(std::vector<int> dims, int seed) {
    Data x(BFLOAT16, dims);
    x.Allocate();
    for (int i = 0; i < x.Count(0); i++)
        ((uint16_t *)x.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + seed) * .137f));
    x.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    return x;
}
std::vector<uint16_t> Bits(const Data &x) {
    Data host(x);
    host.ToDevice(DataDevice::CPU);
    size_t count = 1;
    for (int dim : x.dims)
        count *= dim;
    return {(uint16_t *)host.cpuData, (uint16_t *)host.cpuData + count};
}
void Append(Data &cache, Data &input, int reserve) {
    cache.dataType = BFLOAT16;
    cache.UpdateUnitSize();
    cache.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    if (cache.expansionDims.empty())
        cache.Expansion({1, reserve, input.dims[2]});
    CatDirect(cache, input, 1);
    cache.isKVCache = true;
}
// Construct independent layer inputs from the packed test reference.
struct LayerInputs {
    std::vector<Data> parts, normViews;
    std::vector<const Data *> raw, norm;
    LayerInputs(Data &input, Data &weights) : parts(weights.dims[0]), normViews(parts.size()) {
        const int width = input.dims[2] / parts.size(), dim = weights.dims[1];
        for (size_t i = 0; i < parts.size(); ++i) {
            Split(input, 2, i * width, (i + 1) * width, parts[i]);
            normViews[i].FakeFrom(weights, i * dim * sizeof(float));
            normViews[i].Resize({dim});
            raw.push_back(&parts[i]);
            norm.push_back(&normViews[i]);
        }
    }
};
class ProjectionFixture : public NaiveN05FlashModel {
  public:
    using NaiveN05FlashModel::DraftContext;
    ProjectionFixture(int seed) {
        draftLayers = 3;
        embed_dim = 256;
        draftHeads = 4;
        draftKvHeads = 2;
        draftHeadDim = 64;
        draftWindow = 17;
        draftBlock = 7;
        for (int i = 0; i < draftLayers; ++i) {
            auto name = "dspark.layers." + std::to_string(i) + ".self_attn.";
            Data x = BF({512, 256}, seed + i);
            weight[name + "mergeqkv.weight"].CopyFrom(x);
            Data norm(FLOAT32, {64}, std::vector<float>(64, 1.0f));
            norm.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            weight[name + "k_norm.weight"].CopyFrom(norm);
        }
    }
    bool Fused(Data &x, int start, DraftContext &ctx) { return AppendDraftContextFused(x, start, ctx); }
    void Reference(Data &x, int start, DraftContext &ctx) {
        int saved = draftBlock;
        // Force the original path even for a single input row.
        draftBlock = -1;
        AppendDraftContext(x, start, ctx);
        draftBlock = saved;
    }
    Data &FirstNorm() { return weight["dspark.layers.0.self_attn.k_norm.weight"]; }
    std::shared_ptr<DraftContext> Reuse(std::shared_ptr<DraftContext> ctx, bool history = false) {
        SetSaveHistoryChat(history);
        ResponseContext response;
        draftContexts[&response.pastKeyValues] = std::move(ctx);
        OnResponseContextRemoved(&response);
        Check(draftContexts.empty(), "removed request remained registered");
        return CreateDraftContext();
    }
};
static void CheckOwnerKVBody() {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11010
    constexpr int heads = 2, dim = 64, width = heads * dim, window = 17;
    std::vector<std::pair<Data, Data>> caches[2], reference[2];
    Data norm(FLOAT32, {dim}, std::vector<float>(dim, 1.25f));
    norm.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    Data prefix = BF({1, 13, 2 * width}, 17);
    Data observed[2] = {BF({1, 16, width}, 0), BF({1, 16, width}, 0)};
    for (int i = 0; i < 2; ++i) for (auto *kv : {&caches[i], &reference[i]})
        Check(FastllmCudaNaiveDraftKV({&prefix}, {&norm}, 0, *kv, heads, dim, window, 24, 1e-5f, 10000.f),
            "seed graph KV");
    cudaGraph_t body = nullptr;
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
        "capture owner body");
    for (int i = 0; i < 2; ++i)
        Check(cudaMemcpyAsync(observed[i].cudaData, caches[i][0].first.cudaData, observed[i].GetBytes(),
            cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess, "capture KV consumer");
    Check(cudaStreamEndCapture(cudaStreamPerThread, &body) == cudaSuccess, "end owner body capture");
    FastllmNaiveKVBodyGraph plan;
    Check(FastllmCudaNaivePrepareKVBody(body, 1, plan), "prepare KV/body graph");
    cudaStream_t observer = nullptr;
    Check(cudaStreamCreateWithFlags(&observer, cudaStreamNonBlocking) == cudaSuccess, "KV observer");
    Data committed = BF({1, 16, width}, 0);
    int pos[2] = {13, 13};
    for (int turn = 0; turn < 4; ++turn) {
        int owner = turn % 2, rows = turn == 1 ? 1 : 7;
        Data raw = BF({1, rows, 2 * width}, 101 + turn);
        bool submitted = false;
        Check(FastllmCudaNaiveDraftKVWithBody({&raw}, {&norm}, pos[owner], caches[owner], heads, dim,
            window, 24, 1e-5f, 10000.f, &plan, submitted) && submitted, "rebind KV/body graph");
        Check(cudaEventSynchronize(static_cast<cudaEvent_t>(plan.kvReady)) == cudaSuccess &&
            cudaMemcpyAsync(committed.cudaData, caches[owner][0].first.cudaData, committed.GetBytes(),
                cudaMemcpyDeviceToDevice, observer) == cudaSuccess &&
            cudaStreamSynchronize(observer) == cudaSuccess, "read published KV on another stream");
        Check(FastllmCudaNaiveDraftKV({&raw}, {&norm}, pos[owner], reference[owner], heads, dim,
            window, 24, 1e-5f, 10000.f), "reference append");
        for (int i = 0; i < 2; ++i) {
            const auto key = Bits(reference[i][0].first), copy = Bits(observed[i]);
            Check(Bits(caches[i][0].first) == key && std::equal(key.begin(), key.end(), copy.begin()) &&
                Bits(caches[i][0].second) == Bits(reference[i][0].second), "child saw stale KV");
        }
        const auto expected = Bits(reference[owner][0].first), published = Bits(committed);
        Check(std::equal(expected.begin(), expected.end(), published.begin()), "published KV differs");
        pos[owner] += rows;
    }
    cudaStreamDestroy(observer);
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(plan.exec));
    cudaGraphDestroy(static_cast<cudaGraph_t>(plan.graph));
    cudaGraphDestroy(body);
    cudaEventDestroy(static_cast<cudaEvent_t>(plan.kvReady));
#endif
}
static void CheckSlidingCommit() {
    ProjectionFixture model(81);
    auto actual = std::make_shared<ProjectionFixture::DraftContext>();
    ProjectionFixture::DraftContext reference;
    int start = 0, wraps = 0;
    bool moved = false;
    for (int turn = 0; turn < 54; ++turn) {
        const int count = turn % 3 == 0 ? 2 : 7;
        Data hidden = BF({1, count, 256}, start);
        int previous = actual->kvOffset;
        // Occasionally use the ordinary append on a shifted cache.
        if (start && turn % 9) actual->SlideKV(count, 17, 24, 128);
        wraps += previous > 0 && actual->kvOffset == 0;
        moved |= actual->kvOffset > 0;
        Check(model.Fused(hidden, start, *actual) && model.Fused(hidden, start, reference), "sliding append rejected");
        for (size_t i = 0; i < actual->kv.size(); ++i) {
            Check(Bits(actual->kv[i].first) == Bits(reference.kv[i].first), "shifted draft K differs");
            Check(Bits(actual->kv[i].second) == Bits(reference.kv[i].second), "shifted draft V differs");
        }
        start += count;
    }
    Check(moved && wraps >= 2, "sliding commit did not cross two physical boundaries");
    void *base = actual->kvBacking[0].first.cudaData;
    if (const char *enabled = std::getenv("FASTLLM_DSPARK_DEVICE_CONTINUATION"); enabled && std::string(enabled) == "1") {
        actual->retiringReaders.store(1);
        auto fresh = model.Reuse(actual);
        Check(fresh->kv.empty() && !actual->kv.empty(), "outstanding GPU reader lost its draft KV");
        actual->retiringReaders.store(0);
        actual = model.Reuse(fresh);
        Check(!actual->kv.empty() && actual->kv.front().first.cudaData == base, "retired draft KV was not recycled");
    }
    auto reused = model.Reuse(actual);
    Check(actual->kv.empty() && reused->kv[0].first.cudaData == base && !reused->kv[0].first.cudaDataBorrowed &&
        reused->kv[0].first.dims[1] == 0, "recycled request lost its KV allocation");
}
static void CheckTemporaryTargetBindings() {
    // Cover more layers than one parameter packet. Neighbouring live rows must
    // remain readable across install, captured work, and retirement of the added row.
    constexpr int layers = 39;
    Data storage(INT32, {layers * 16 * int(sizeof(void *) / sizeof(int))});
    storage.Allocate();
    storage.ToDevice(CUDA, std::vector<int>{device});
    auto **table = static_cast<void **>(storage.cudaData);
    std::vector<void *> initial(layers * 16), expected, actual(initial.size());
    for (int layer = 0; layer < layers; ++layer) initial[layer * 16] = table + layer;
    for (int layer = 1; layer < layers; layer += 2) initial[16 * layer + 8] = table + layer;
    expected = initial;
    std::vector<FastllmNaiveBindingPatch> patches, restore;
    for (int layer = 0; layer < layers; ++layer) {
        FastllmNaiveBindingPatch p{16 * layer + 8, layer % 2 ? 4 : 8, {}};
        for (int j = 0; j < p.columns; ++j) expected[p.offset + j] = p.pointers[j] = table + p.offset + j;
        patches.push_back(p);
        std::copy_n(initial.begin() + p.offset, p.columns, p.pointers);
        restore.push_back(p);
    }
    const size_t bytes = initial.size() * sizeof(void *);
    Check(cudaMemcpy(table, initial.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "seed target bindings");
    Data observed(INT32, storage.dims);
    observed.Allocate(); observed.ToDevice(CUDA, std::vector<int>{device});
    FastllmCudaNaivePatchKVSlots(table, restore);
    Check(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "warm target binding kernel");
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
          cudaMemcpyAsync(observed.cudaData, table, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess &&
          cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess &&
          cudaGraphInstantiateWithFlags(&replay, graph, 0) == cudaSuccess, "capture target binding reader");
    cudaEvent_t complete;
    Check(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming) == cudaSuccess, "create binding fence");
    FastllmCudaRetirementEvents fences;
    fences.Reserve(3);
    cudaStream_t retirement;
    Check(cudaStreamCreateWithFlags(&retirement, cudaStreamNonBlocking) == cudaSuccess, "create retirement stream");
    // The owner may move to a different CPU thread. Both PTDS uploads must
    // keep their own host data even while the first transfer is blocked.
    constexpr int packetWords = 121 * 11 * 2;
    Data packets(INT32, {2, packetWords});
    // Both streams write their entire packet. A host initialization copy could race the second writer.
    packets.ToDevice(CUDA, std::vector<int>{device}, false);
    packets.Allocate(false);
    Check(FastllmCudaMtpReserveHostSnapshots(packetWords * sizeof(int)), "reserve owner snapshots");
    std::vector<int> source(packetWords, 41);
    struct Gate {
        std::mutex mutex;
        std::condition_variable changed;
        bool release = false, expired = false;
        void Open() {
            { std::lock_guard<std::mutex> lock(mutex); release = true; }
            changed.notify_one();
        }
        ~Gate() { Open(); cudaStreamSynchronize(cudaStreamPerThread); }
    } gate;
    Check(cudaLaunchHostFunc(cudaStreamPerThread, [](void *p) {
        auto &g = *static_cast<Gate *>(p);
        std::unique_lock<std::mutex> lock(g.mutex);
        g.expired = !g.changed.wait_for(lock, std::chrono::seconds(10), [&] { return g.release; });
    }, &gate) == cudaSuccess, "delay previous result");
    Check(FastllmCudaUploadHostSnapshot(packets.cudaData, source.data(), source.size() * sizeof(int)),
          "upload on gated stream");
    std::fill(source.begin(), source.end(), 73);
    bool uploaded = false;
    std::thread other([&] {
        FastllmCudaSetDevice(device);
        uploaded = FastllmCudaUploadHostSnapshot(static_cast<int *>(packets.cudaData) + packetWords,
                                                  source.data(), source.size() * sizeof(int));
    });
    other.join();
    Check(uploaded, "upload on second owner thread");
    std::fill(source.begin(), source.end(), -1);
    FastllmCudaNaivePatchKVSlots(table, patches);
    Check(cudaGraphLaunch(replay, cudaStreamPerThread) == cudaSuccess, "enqueue target binding consumer");
    FastllmCudaNaivePatchKVSlots(table, restore);
    Check(cudaEventRecord(complete, cudaStreamPerThread) == cudaSuccess, "enqueue binding retirement");
    const auto pending = cudaEventQuery(complete);
    auto first = fences.Record(retirement, complete);
    auto shared = first;
    void *original = first.get();
    first.reset();
    auto second = fences.Record(retirement, complete);
    shared.reset();
    auto third = fences.Record(retirement, complete);
    gate.Open();
    Check(cudaStreamSynchronize(retirement) == cudaSuccess && second.get() != original &&
          third.get() != original && second != third, "retirement reused a leased or pending generation");
    auto reused = fences.Record(retirement, complete);
    Check(reused.get() == original && cudaStreamSynchronize(retirement) == cudaSuccess &&
          cudaStreamDestroy(retirement) == cudaSuccess, "completed retirement fence was not recycled");
    Check(cudaEventSynchronize(complete) == cudaSuccess && cudaEventDestroy(complete) == cudaSuccess &&
          pending == cudaErrorNotReady && !gate.expired, "target submission waited for previous output");
    Check(cudaMemcpy(actual.data(), observed.cudaData, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
          actual == expected, "mixed target bindings");
    Check(cudaMemcpyAsync(actual.data(), table, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread) == cudaSuccess &&
          cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && actual == initial, "restored target bindings");
    std::vector<int> received(2 * packetWords);
    Check(cudaDeviceSynchronize() == cudaSuccess &&
          cudaMemcpy(received.data(), packets.cudaData, received.size() * sizeof(int),
                     cudaMemcpyDeviceToHost) == cudaSuccess &&
          std::all_of(received.begin(), received.begin() + packetWords, [](int v) { return v == 41; }) &&
          std::all_of(received.begin() + packetWords, received.end(), [](int v) { return v == 73; }),
          "pinned packet was reused before DMA completion");
    Check(cudaGraphExecDestroy(replay) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess, "release test graph");
}

static void CheckMaskedCommit() {
    // Distinct owner, layer and row values catch cross-request aliasing as well
    // as off-by-one writes after a first-token rejection.
    constexpr int batch = 4, layers = 3, heads = 2, dim = 64, width = heads * dim;
    constexpr int rows = 4, window = 17, reserve = 24;
    std::vector<ProjectionFixture::DraftContext> live(batch), reference(batch);
    Data norm(FLOAT32, {dim}, std::vector<float>(dim, 0.75f));
    norm.ToDevice(CUDA, std::vector<int>{device});
    Data scratch = BF({1, 512}, 123);
    constexpr int bucket = batch + 3;
    Data state(INT32, {bucket, 2}), packet(INT32, {2 * bucket * (2 * layers + 1)});
    for (auto *buf : {&state, &packet}) {
        buf->Allocate();
        buf->ToDevice(CUDA, std::vector<int>{device});
    }
    Data targetPairs(INT32, {bucket, 2}); targetPairs.Allocate();
    targetPairs.ToDevice(CUDA, std::vector<int>{device});
    for (int i = 0; i < batch; ++i) {
        Data initial = BF({1, window - 1, width}, i * 71);
        for (auto *ctx : {&live[i], &reference[i]}) {
            ctx->kv.resize(layers);
            for (auto &pair : ctx->kv) for (auto cache : {&pair.first, &pair.second})
                Append(*cache, initial, 128);
            ctx->committed = window - 1;
        }
    }
    int compactions = 0;
    for (int turn = 0; turn < 96; ++turn) {
        Data raw = BF({layers, batch * rows, 2 * width}, turn * 451);
        std::vector<int> emitted;
        for (int i = 0; i < batch; ++i) {
            emitted.push_back((turn + i) % rows);
            int old = live[i].kvOffset;
            Check(live[i].PrepareKVAppend(rows, window, reserve, width), "masked append preflight");
            compactions += old > live[i].kvOffset;
        }
        Data counts(INT32, {batch}); counts.Allocate();
        std::copy(emitted.begin(), emitted.end(), (int *)counts.cpuData);
        counts.ToDevice(CUDA, std::vector<int>{device});
        std::vector<Data> slices(layers);
        std::vector<FastllmNaiveDraftKVSlot> slots;
        std::vector<FastllmNaiveDraftKVUpdate> updates;
        uint16_t guard = 0, after = 0;
        uint16_t *probe = nullptr;
        for (int l = 0; l < layers; ++l) {
            slices[l].FakeFrom(raw, size_t(l) * batch * rows * 2 * width * sizeof(uint16_t));
            slices[l].Resize({1, batch * rows, 2 * width});
            for (int i = 0; i < batch; ++i) {
                auto &pair = live[i].kv[l];
                auto off = (size_t)pair.first.dims[1] * width;
                auto *v = (uint16_t *)pair.second.cudaData + off;
                slots.push_back({(uint16_t *)pair.first.cudaData + off, v, (float *)norm.cudaData,
                                 live[i].committed, (int *)targetPairs.cudaData + 2 * i, i + 1 == batch ? bucket - batch : 0,
                                 pair.first.dims[1], (turn + i) % bucket});
                if (emitted[i] == 0 && !l) probe = v + width;
                auto &ref = reference[i].kv[l];
                updates.push_back({&slices[l], &norm, &ref.first, &ref.second, live[i].committed,
                                   i * rows, emitted[i] + 1});
            }
        }
        Check(cudaMemcpy(&guard, probe, sizeof(guard), cudaMemcpyDeviceToHost) == cudaSuccess, "read tail guard");
        Check(cudaMemset(targetPairs.cudaData, 0xff, targetPairs.GetBytes()) == cudaSuccess, "seed unused rows");
        Check(FastllmCudaNaivePrepareDraftKVSlots(slots, scratch), "masked slots upload");
        FastllmCudaNaiveWriteAcceptedDraftKV(raw, scratch.cudaData, (const int *)counts.cudaData, batch,
            rows, layers, heads, dim, 1e-5f, 10000.0f);
        Data sampled(INT32, {batch, rows});
        sampled.Allocate();
        auto *tokens = (int *)sampled.cpuData;
        std::fill_n(tokens, batch * rows, -1);
        for (int i = 0; i < batch; ++i)
            tokens[i * rows + emitted[i]] = i == turn % batch ? -1 : turn * batch + i;
        sampled.ToDevice(CUDA, std::vector<int>{device});
        const int nextBatch = batch + turn % (bucket - batch + 1);
        std::vector<uint64_t> seeded(size_t(nextBatch) * (2 * layers + 1));
        for (size_t i = 0; i < seeded.size(); ++i) seeded[i] = 0xbadd00000000ULL + i + turn;
        auto *seedTail = reinterpret_cast<unsigned char *>(seeded.data() + 2 * layers * nextBatch);
        for (int i = batch; i < nextBatch; ++i) {
            const float token = 900 + i;
            const int position = 2000 + turn + i;
            std::memcpy(seedTail + i * sizeof(float), &token, sizeof(token));
            std::memcpy(seedTail + nextBatch * sizeof(float) + i * sizeof(int), &position, sizeof(position));
        }
        Check(FastllmCudaUploadHostSnapshot(packet.cudaData, seeded.data(), seeded.size() * sizeof(uint64_t)),
              "stage private incoming rows");
        FastllmCudaNaiveBindAcceptedBody(scratch.cudaData, (const int *)counts.cudaData,
            (const int *)sampled.cudaData, (int *)state.cudaData, packet.cudaData,
            batch, rows, layers, width, window, 1024, nextBatch);
        std::vector<uint64_t> bindings(seeded.size());
        int published[bucket][2];
        Check(cudaMemcpy(bindings.data(), packet.cudaData, bindings.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(published, state.cudaData, sizeof(published), cudaMemcpyDeviceToHost) == cudaSuccess,
              "read next-round bindings");
        std::vector<float> nextToken(nextBatch);
        std::vector<int> nextLength(nextBatch);
        auto *tail = reinterpret_cast<const unsigned char *>(bindings.data() + 2 * layers * nextBatch);
        std::memcpy(nextToken.data(), tail, nextBatch * sizeof(float));
        std::memcpy(nextLength.data(), tail + nextBatch * sizeof(float), nextBatch * sizeof(int));
        for (int i = batch; i < nextBatch; ++i) {
            Check(nextToken[i] == 900 + i && nextLength[i] == 2000 + turn + i, "overwrote incoming anchor or length");
            for (int l = 0; l < layers; ++l) {
                const size_t at = 2 * (l * nextBatch + i);
                Check(bindings[at] == seeded[at] && bindings[at + 1] == seeded[at + 1], "overwrote incoming KV");
            }
        }
        Check(cudaMemcpy(&after, probe, sizeof(after), cudaMemcpyDeviceToHost) == cudaSuccess && guard == after,
              "rejected row overwritten");
        Check(FastllmCudaNaiveBatchDraftKV(updates, heads, dim, window, reserve, 1e-5f, 10000.0f),
              "masked reference append");
        int pairs[bucket * 2];
        Check(cudaMemcpy(pairs, targetPairs.cudaData, sizeof(pairs), cudaMemcpyDeviceToHost) == cudaSuccess,
              "read target commit pairs");
        for (int i = batch * 2; i < bucket * 2; ++i) Check(pairs[i] == 0, "stale padding commit");
        for (int i = 0; i < batch; ++i)
            Check(pairs[2 * i] == live[i].committed && pairs[2 * i + 1] == emitted[i] + 1,
                  "target cache acceptance differs from draft");
        for (int i = 0; i < batch; ++i) {
            const int n = emitted[i] + 1;
            live[i].SlideKV(n, window, reserve, width); live[i].committed += n;
            for (int l = 0; l < layers; ++l) {
                auto &a = live[i].kv[l]; auto &b = reference[i].kv[l];
                a.first.dims[1] += n; a.second.dims[1] += n;
                const int slot = (turn + i) % bucket;
                const int token = i == turn % batch ? 0 : turn * batch + i;
                Check(published[slot][0] == token && published[slot][1] == live[i].committed &&
                      nextToken[i] == token && nextLength[i] == live[i].committed + 1,
                      "next round read a stale lease or token");
                Check(bindings[2 * (l * nextBatch + i)] == reinterpret_cast<uintptr_t>(a.first.cudaData) &&
                      bindings[2 * (l * nextBatch + i) + 1] == reinterpret_cast<uintptr_t>(a.second.cudaData),
                      "next round did not follow the CPU sliding KV view");
                Check(Bits(a.first) == Bits(b.first) && Bits(a.second) == Bits(b.second), "masked KV bits differ");
            }
        }
    }
    Check(compactions >= batch, "masked commit missed physical compaction");
}

static double Relative(const Data &a, const Data &b) {
    auto ah = Bits(a), bh = Bits(b);
    Check(ah.size() == bh.size(), "relative error shape mismatch");
    double error = 0, power = 0;
    for (size_t i = 0; i < ah.size(); ++i) {
        double x = BFloat16BitsToFloat32(ah[i]), y = BFloat16BitsToFloat32(bh[i]);
        error += (x - y) * (x - y);
        power += y * y;
    }
    return std::sqrt(error / std::max(power, 1e-30));
}
// Exercise row views, changing row counts, multiple pointer-table groups,
// reuse with different weights, and graph replay against separate GEMMs.
int ProjectTests(int layers, int inner, int columns,
                 const std::vector<int> &rowCounts = {1, 2, 3, 4, 5, 6, 7, 8, 2, 1}) {
    std::vector<Data> owners(layers), views(layers);
    std::vector<const Data *> weights;
    for (int i = 0; i < layers; ++i) {
        Data source = BF({columns + 16, inner}, i * 71 + 3);
        owners[i].CopyFrom(source);
        views[i].FakeFrom(owners[i], (size_t)16 * inner * sizeof(uint16_t));
        views[i].Resize({columns, inner});
        weights.push_back(&views[i]);
    }
    Data output, pointers;
    int checks = 0;
    for (int rows : rowCounts) {
        Data input = BF({1, rows, inner}, rows * 101);
        std::reverse(weights.begin(), weights.end());
        Check(FastllmCudaNaiveDraftKVProject(input, weights, output, pointers), "batched projection rejected");
        Check(output.dims == std::vector<int>({layers, rows, columns}), "batched output shape");
        for (int i = 0; i < layers; ++i) {
            Data actual, expected;
            actual.FakeFrom(output, (size_t)i * rows * columns * sizeof(uint16_t));
            actual.Resize({1, rows, columns});
            MatMulTransB(input, *const_cast<Data *>(weights[i]), expected);
            Check(Relative(actual, expected) < .01, "batched projection error");
            ++checks;
        }
        auto before = Bits(output);
        auto last = weights.back();
        weights.back() = nullptr;
        Check(!FastllmCudaNaiveDraftKVProject(input, weights, output, pointers), "null weight accepted");
        weights.back() = last;
        views.back().strides[0]++;
        Check(!FastllmCudaNaiveDraftKVProject(input, weights, output, pointers), "padded weight accepted");
        views.back().strides[0]--;
        Check(!FastllmCudaNaiveDraftKVProject(input, weights, input, pointers), "input/output alias accepted");
        Check(!FastllmCudaNaiveDraftKVProject(input, weights, output, output), "scratch/output alias accepted");
        Check(Bits(output) == before, "rejected projection changed output");
        if (rows == 7) {
            Check(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "projection sync");
            cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                  "projection capture begin");
            bool captured = FastllmCudaNaiveDraftKVProject(input, weights, output, pointers);
            Check(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess && captured,
                  "projection capture end");
            Check(cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess, "projection instantiate");
            for (int repeat = 0; repeat < 3; ++repeat) {
                Check(cudaMemsetAsync(output.cudaData, 0, output.Count(0) * sizeof(uint16_t), cudaStreamPerThread) == cudaSuccess,
                      "projection clear");
                Check(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess, "projection replay");
                Check(Bits(output) == before, "projection graph bits differ");
            }
            cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
            checks += 3;
        }
        checks += 6;
    }
    return checks;
}
static void MixedBatch(int count, int window, bool mixedStorage = false, int appendedRows = 0) {
    constexpr int heads = 2, dim = 64, width = heads * dim;
    std::vector<Data> raw(count), norms(count), packed(count);
    std::vector<std::pair<Data, Data>> actual(count), expected(count);
    std::vector<std::pair<Data, Data>> views(count);
    std::vector<FastllmNaiveDraftKVUpdate> updates;
    std::vector<void *> original(count);
    for (int i = 0; i < count; ++i) {
        int rows = appendedRows ? appendedRows + i % 3 : 1 + i % 8;
        int old = i % 3 == 0 ? 3 : window - 1, start = i % 3 == 0 ? 3 : 32767 + i;
        raw[i].CopyFrom(BF({1, rows, 2 * width}, 91 + i));
        norms[i].CopyFrom(Data(FLOAT32, {dim}, std::vector<float>(dim, 1.0f)));
        norms[i].ToDevice(DataDevice::CUDA, std::vector<int>{device});
        for (int part = 0; part < 2; ++part) {
            Data initial = BF({1, old, width}, i * 71 + part);
            Append(part ? actual[i].second : actual[i].first, initial,
                   mixedStorage && i % 4 == 2 ? old : window + 16);
            Append(part ? expected[i].second : expected[i].first, initial, window + std::max(16, rows));
        }
        updates.push_back({&raw[i], &norms[i], &actual[i].first, &actual[i].second, start});
        if (mixedStorage && i % 3) {
            auto padding = BF({1, 2, 2 * width}, 41);
            Cat(padding, raw[i], 1, packed[i]);
            updates.back().raw = &packed[i];
            updates.back().firstRow = 2;
            updates.back().rowCount = i % 3 == 1 ? rows : -1;
        }
        original[i] = actual[i].first.cudaData;
        if (mixedStorage && i % 4 == 1) {
            actual[i].first.isKVCache = actual[i].second.isKVCache = false;
        } else if (mixedStorage && i % 4 == 3) {
            for (int part = 0; part < 2; ++part) {
                Data &owner = part ? actual[i].second : actual[i].first;
                Data &view = part ? views[i].second : views[i].first;
                view.FakeFrom(owner, 0);
                view.Resize(owner.dims);
                view.expansionDims = owner.expansionDims;
                view.strides = owner.strides;
                view.isKVCache = true;
            }
            updates.back().key = &views[i].first;
            updates.back().value = &views[i].second;
        }
        Data key, value; Split(raw[i], 2, 0, width, key); Split(raw[i], 2, width, 2 * width, value);
        key.Reshape({1, rows * heads, dim}); KimiK3RMSNorm(key, norms[i], 1e-5f, key); key.Reshape({1, rows, width});
        std::vector<float> positions(rows); for (int r = 0; r < rows; ++r) positions[r] = start + r;
        Data pos(FLOAT32, {1, rows}, positions); pos.ToDevice(DataDevice::CUDA, std::vector<int>{device});
        FastllmCudaNaiveRope(key, pos, heads, dim, dim, 10000.f);
        Append(expected[i].first, key, window + 16); Append(expected[i].second, value, window + 16);
        FastllmCudaNaiveTrimCache(expected[i].first, expected[i].second, window - 1);
    }
    Check(FastllmCudaNaiveBatchDraftKV(updates, heads, dim, window, window + 16, 1e-5f, 10000.f), "mixed KV batch rejected");
    for (int i = 0; i < count; ++i) {
        const auto &u = updates[i];
        Check(u.key->dims == expected[i].first.dims && u.value->dims == expected[i].second.dims,
              "mixed KV metadata differs");
        Check(Bits(*u.key) == Bits(expected[i].first) && Bits(*u.value) == Bits(expected[i].second), "mixed KV differs bitwise");
        Check(u.key->isKVCache && u.value->isKVCache, "cache flag missing");
        if (i % 4 == 0) Check(u.key->cudaData == original[i], "warm cache reallocated");
        if (appendedRows) {
            Check(u.key->cudaData == original[i] && u.key->expansionDims[1] == window + 16,
                  "long append grew the bounded draft KV cache");
        }
        if (mixedStorage && i % 4 == 2)
            Check(u.key->expansionDims[1] >= window + 16, "cache reserve did not grow");
        if (mixedStorage && i % 4 == 3)
            Check(u.key->isFake && u.key->cudaData == original[i], "view ownership changed");
    }
    auto before = Bits(actual.front().first);
    const int first = updates.back().firstRow;
    updates.back().firstRow = updates.back().raw->dims[1];
    Check(!FastllmCudaNaiveBatchDraftKV(updates, heads, dim, window, window + 16, 1e-5f, 10000.f),
          "invalid packed KV row offset accepted");
    updates.back().firstRow = first;
    updates.back().norm = nullptr;
    Check(!FastllmCudaNaiveBatchDraftKV(updates, heads, dim, window, window + 16, 1e-5f, 10000.f), "invalid mixed KV accepted");
    Check(Bits(actual.front().first) == before, "mixed KV preflight altered earlier request");
}
int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        ApplyDeviceMap({{"cuda:0", 1}}, 1, 1);
        CheckTemporaryTargetBindings();
        CheckOwnerKVBody();
        for (int n : {2, 8, 80, 81, 640}) for (int window : {17, 1024, 1152}) MixedBatch(n, window);
        for (int n : {81, 256, 380, 1280, 1900}) MixedBatch(n, 17, true);
        for (int window : {17, 1024, 1152})
            for (int rows : {128, 1023, 1100, 4096}) MixedBatch(81, window, false, rows);
        int checks = 0;
        for (int dim : {64, 128, 256})
            for (int rows : {1, 2, 3, 4, 5, 6, 7, 8})
                for (int start : {0, 80, 1019, 1023, 20000}) {
                    int layers = 5, heads = 4, width = heads * dim, old = std::min(start, 1023);
                    Data raw = BF({1, rows, layers * 2 * width}, 71), norm(FLOAT32, {layers, dim});
                    norm.Allocate();
                    for (int i = 0; i < layers * dim; i++)
                        ((float *)norm.cpuData)[i] = .5f + std::sin(i * .07f);
                    norm.ToDevice(DataDevice::CUDA, std::vector<int>{device});
                    std::vector<std::pair<Data, Data>> a(layers), b(layers);
                    for (int i = 0; i < layers; i++)
                        if (old) {
                            Data k = BF({1, old, width}, i + 81), v = BF({1, old, width}, i + 89);
                            Append(a[i].first, k, 1152);
                            Append(b[i].first, k, 1152);
                            Append(a[i].second, v, 1152);
                            Append(b[i].second, v, 1152);
                        }
                    LayerInputs input(raw, norm);
                    Check(FastllmCudaNaiveDraftKV(input.raw, input.norm, start, a,
                          heads, dim, 1024, 1031, 1e-5f, 10000), "valid per-layer fusion rejected");
                    auto before = Bits(a[0].first);
                    auto last = input.raw.back();
                    input.raw.back() = nullptr;
                    Check(!FastllmCudaNaiveDraftKV(input.raw, input.norm, start, a,
                          heads, dim, 1024, 1031, 1e-5f, 10000), "invalid per-layer fusion accepted");
                    Check(Bits(a[0].first) == before, "invalid per-layer call wrote cache");
                    input.raw.back() = last;
                    checks += 3;
                    std::vector<float> positions(rows);
                    for (int j = 0; j < rows; j++)
                        positions[j] = start + j;
                    Data pos(FLOAT32, {1, rows}, positions);
                    pos.ToDevice(DataDevice::CUDA, std::vector<int>{device});
                    for (int i = 0; i < layers; i++) {
                        Data k, v, w;
                        Split(raw, 2, i * 2 * width, (i * 2 + 1) * width, k);
                        Split(raw, 2, (i * 2 + 1) * width, (i * 2 + 2) * width, v);
                        Split(norm, 0, i, i + 1, w);
                        w.Reshape({dim});
                        k.Reshape({1, rows * heads, dim});
                        KimiK3RMSNorm(k, w, 1e-5f, k);
                        k.Reshape({1, rows, width});
                        FastllmCudaNaiveRope(k, pos, heads, dim, dim, 10000);
                        Append(b[i].first, k, 1152);
                        Append(b[i].second, v, 1152);
                        FastllmCudaNaiveTrimCache(b[i].first, b[i].second, 1023);
                        Check(a[i].first.dims == b[i].first.dims, "shape mismatch");
                        Check(Bits(a[i].first) == Bits(b[i].first), "K bits differ");
                        Check(Bits(a[i].second) == Bits(b[i].second), "V bits differ");
                        checks += 3;
                    }
                }
        // Scalar tails, multiple launch groups, and a nonzero device.
        for (device = 0; device < std::min(devices, 2); ++device) {
            ApplyDeviceMap({{"cuda:" + std::to_string(device), 1}}, 1, 1);
            for (int layers : {1, 17})
                for (int dim : {2, 6, 96}) {
                    int rows = 3, heads = 1, width = dim;
                    Data raw = BF({1, rows, layers * 2 * width}, 33);
                    Data norm(FLOAT32, {layers, dim}, std::vector<float>(layers * dim, 1));
                    norm.ToDevice(DataDevice::CUDA, std::vector<int>{device});
                    std::vector<std::pair<Data, Data>> kv;
                    LayerInputs input(raw, norm);
                    Check(FastllmCudaNaiveDraftKV(input.raw, input.norm, 91, kv, heads, dim, 8, 8, 1e-5f, 12345),
                          "general shape rejected");
                    Data pos(FLOAT32, {1, rows}, {91, 92, 93});
                    pos.ToDevice(DataDevice::CUDA, std::vector<int>{device});
                    for (int i = 0; i < layers; ++i) {
                        Data k, v, w;
                        Split(raw, 2, i * 2 * width, (i * 2 + 1) * width, k);
                        Split(raw, 2, (i * 2 + 1) * width, (i * 2 + 2) * width, v);
                        Split(norm, 0, i, i + 1, w);
                        w.Reshape({dim});
                        KimiK3RMSNorm(k, w, 1e-5f, k);
                        FastllmCudaNaiveRope(k, pos, heads, dim, dim, 12345);
                        Check(Bits(k) == Bits(kv[i].first), "general shape K bits differ");
                        Check(Bits(v) == Bits(kv[i].second), "general shape V bits differ");
                        ++checks;
                    }
                    auto before = Bits(kv[0].first);
                    auto dims = kv[0].first.dims;
                    // Reject a bad layer at the end before touching the first layer.
                    kv.back().second.dims[1]++;
                    Check(!FastllmCudaNaiveDraftKV(input.raw, input.norm, 94, kv, heads, dim, 8, 8, 1e-5f, 12345),
                          "bad cache accepted");
                    Check(kv[0].first.dims == dims && Bits(kv[0].first) == before, "fallback mutated cache");
                    kv.back().second.dims[1]--;
                    input.parts.back().strides[1]++;
                    Check(!FastllmCudaNaiveDraftKV(input.raw, input.norm, 94, kv, heads, dim, 8, 8, 1e-5f, 12345),
                          "padded raw accepted");
                    input.parts.back().strides[1]--;
                    Check(!FastllmCudaNaiveDraftKV(input.raw, input.norm, INT_MAX, kv, heads, dim, 8, 8, 1e-5f, 12345),
                          "overflowing position accepted");
                    Check(!FastllmCudaNaiveDraftKV(input.raw, input.norm, 94, kv, INT_MAX, dim, 8, 8, 1e-5f, 12345),
                          "overflowing projection shape accepted");
                    Check(kv[0].first.dims == dims && Bits(kv[0].first) == before, "rejection changed cache");
                    checks += 6;
                }
            checks += ProjectTests(3, 256, 128);
            // Ragged committed batches at the real TP8 K/V projection width.
            checks += ProjectTests(5, 4096, 256, {40, 127, 384, 511, 768, 1280, 7, 1});
            checks += ProjectTests(17, 64, 32);
            checks += ProjectTests(5, 4096, 512);
            checks += ProjectTests(5, 4096, 256);
            if (device == 0) checks += ProjectTests(5, 4096, 1024);
            for (int seed : {17, 99}) {
                ProjectionFixture model(seed);
                auto actual = std::make_shared<ProjectionFixture::DraftContext>();
                ProjectionFixture::DraftContext reference;
                int start = 0;
                for (int rows : {1, 2, 4, 8, 1, 8, 2}) {
                    Data hidden = BF({1, rows, 256}, start + seed);
                    Check(model.Fused(hidden, start, *actual), "model fusion rejected");
                    model.Reference(hidden, start, reference);
                    Check(!actual->workspace, "fusion requires graph workspace");
                    for (int layer = 0; layer < 3; ++layer) {
                        Check(actual->kv[layer].first.dims == reference.kv[layer].first.dims,
                              "model cache shape differs");
                        Check(Relative(actual->kv[layer].first, reference.kv[layer].first) < .01, "merged K error");
                        Check(Relative(actual->kv[layer].second, reference.kv[layer].second) < .01, "merged V error");
                        checks += 3;
                    }
                    start += rows;
                    Check(actual->committed == start, "committed count differs");
                    ++checks;
                }
                auto scratch = actual->kv[0].first.cudaData;
                auto reused = model.Reuse(actual);
                Check(reused->committed == 0 && reused->kv[0].first.cudaData == scratch, "request storage not recycled");
                for (auto &p : reused->kv)
                    Check(p.first.dims[1] == 0 && p.second.dims[1] == 0, "request prefix leaked");
                Data hidden = BF({1, 2, 256}, seed);
                ProjectionFixture::DraftContext independent;
                Check(model.Fused(hidden, 0, *reused) && model.Fused(hidden, 0, independent), "reused fusion rejected");
                Check(reused->kv[0].first.cudaData != independent.kv[0].first.cudaData, "requests share mutable scratch");
                Check(Bits(reused->kv[0].first) == Bits(independent.kv[0].first), "reuse changed output");
                Data longHidden = BF({1, 9, 256}, seed);
                Check(!model.Fused(longHidden, 2, *reused) && reused->committed == 2,
                      "long input fallback changed state");
                auto before = Bits(reused->kv[0].first);
                bool lowMemory = GetLowMemMode();
                SetLowMemMode(true);
                bool fused = model.Fused(hidden, 2, *reused);
                SetLowMemMode(lowMemory);
                Check(!fused, "low-memory mode did not fall back");
                hidden.dataType = FLOAT16;
                Check(!model.Fused(hidden, 2, *reused), "non-BF16 input did not fall back");
                hidden.dataType = BFLOAT16;
                hidden.strides[1]++;
                Check(!model.Fused(hidden, 2, *reused), "padded input did not fall back");
                hidden.strides[1]--;
                model.FirstNorm().ToDevice(DataDevice::CPU);
                Check(!model.Fused(hidden, 2, *reused), "CPU weight did not fall back");
                Check(reused->committed == 2 && Bits(reused->kv[0].first) == before,
                      "fallback changed committed context");
                model.FirstNorm().ToDevice(DataDevice::CUDA, std::vector<int>{device});
                auto historyStorage = reused->kv[0].first.cudaData;
                auto archived = model.Reuse(reused, true);
                Check(archived->committed == 0 && !archived->kv.empty() &&
                      archived->kv[0].first.cudaData == historyStorage,
                      "history request did not recycle cleared storage");
                for (const auto &pair : archived->kv)
                    Check(pair.first.dims[1] == 0 && pair.second.dims[1] == 0,
                          "history request retained a draft prefix");
                auto incomplete = std::make_shared<ProjectionFixture::DraftContext>();
                incomplete->kv.resize(3);
                auto recovered = model.Reuse(incomplete);
                Check(model.Fused(hidden, 0, *recovered), "partially initialized request storage failed reuse");
                Check(Bits(recovered->kv[0].first) == before, "recovered context differs");
                checks += 13;
            }
            CheckSlidingCommit();
            CheckMaskedCommit();
        }
        Check(cudaDeviceSynchronize() == cudaSuccess, "CUDA failed");
        printf("PASS %d checks (postprocessing exact; merged GEMM relative L2 < 1%%)\n", checks);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
