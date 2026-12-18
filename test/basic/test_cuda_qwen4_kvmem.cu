#include "devices/cuda/fastllm-cuda.cuh"
#include "models/qwen4_kvmem.h"
#include "models/qwen4_paged_cache.h"
#include "models/qwen4_exp.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace fastllm;
static void Check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
static void C(cudaError_t e) { Check(e == cudaSuccess, cudaGetErrorString(e)); }
static void CheckSparseWorkspace() {
    alignas(256) uint8_t arena[1024];
    void *tail = qwen4::QsaValueTail(arena, sizeof(arena), 257);
    Check(tail == arena + 512 && qwen4::QsaPlanFits(arena, 512, tail) &&
          !qwen4::QsaPlanFits(arena, 513, tail), "page plan overlaps aligned V tail");
    Check(qwen4::QsaValueTail(arena, sizeof(arena), 1024) == arena &&
          !qwen4::QsaPlanFits(arena, 1, arena), "full V tail must disable page plan");
    Check(!qwen4::QsaValueTail(arena, sizeof(arena), 1025) &&
          !qwen4::QsaValueTail(nullptr, sizeof(arena), 256), "insufficient V arena");
}
namespace fastllm {
struct Qwen4PrefixCacheTestAccess {
    static void CheckKvPrefill(Qwen4ExpModel &model) {
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        auto &slots = model.servingCache->kvPrefillWorkspaces;
        model.ReserveKvMemPrefill(0, 4096);
        Check(slots.empty(), "hot KV allocated staging memory");
        const int oldPage = GetPageLen();
        const int arch = FastllmCudaRuntimeArch();
        const bool borrow = model.kvCacheDataType == FP8_E4M3 && (arch == 70 || arch >= 75);
        if (borrow) {
            FastllmCudaSetDevice(0);
            size_t size = 0;
            Check(FastllmCudaGetFlashInferFloatWorkspace(&size) && size >= 16384 * 128,
                  "missing sparse prefill workspace");
            model.num_key_value_heads = 1;
            model.head_dim = 128;
            SetPageLen(1);
        }
        model.ReserveKvMemPrefill(0, 8193);
        SetPageLen(oldPage);
        if (model.kvCacheDataType == FP4_E2M1) {
            Check(slots.empty(), "FP4 must keep its native cache addressing");
            return;
        }
        auto &arena = slots.at(0).workspace;
        const size_t stride = GetDataBytes(model.kvCacheDataType, 1,
                                            model.num_key_value_heads * model.head_dim);
        Check(arena && arena->Capacity() >= 8193 * stride, "short KV workspace");
        const size_t capacity = arena->Capacity();
        if (borrow) Check(capacity == 8194 * stride, "expected one aligned K plane with borrowed V");
        auto lease = arena;
        model.ReserveKvMemPrefill(0, 16384);
        Check(arena == lease, "replaced an active prefill workspace");
        lease.reset();
        model.ReserveKvMemPrefill(0, 16384);
        Check(arena && arena->Capacity() >= 16384 * stride && arena->Capacity() >= capacity,
              "KV workspace did not grow");
        auto *base = arena.get();
        model.ReserveKvMemPrefill(0, 8192);
        Check(arena.get() == base, "smaller prompt replaced the workspace");
        model.ReserveKvMemPrefill(0, Qwen4KvMem::stageTokens);
        const size_t plane = size_t(Qwen4KvMem::stageTokens) * stride;
        Check(arena && arena->Capacity() >= plane && arena->Capacity() <= 2 * plane,
              "unexpected staged KV capacity");
        // Force both sides of the optional full-layer staging decision.
        const float saved = GetGpuMemRatio();
        model.kvMemConfig.maxTokens = 3 * Qwen4KvMem::stageTokens;
        SetGpuMemRatio(0.f);
        model.ReserveKvMemPrefill(0, 2 * Qwen4KvMem::stageTokens);
        SetGpuMemRatio(saved);
        Check(arena && arena->Capacity() >= plane && arena->Capacity() <= 2 * plane,
              "low-memory prefill did not fall back to tiled staging");
        uint64_t free = 0, total = 0;
        if (FastllmCudaGetMemoryInfo(0, free, total) && free > 6 * plane + (2ULL << 30)) {
            SetGpuMemRatio(1.f);
            model.ReserveKvMemPrefill(0, model.kvMemConfig.maxTokens);
            SetGpuMemRatio(saved);
            Check(arena && arena->Capacity() >= 3 * plane && arena->Capacity() <= 6 * plane,
                  "long prefill did not stage a full layer");
        }
    }
};
}
static void ModelPolicy(DataType cacheType = FLOAT16) {
    setenv("FASTLLM_EXECUTION_MODE", "auto", 1);
    const auto oldDevices = GetDeviceMap(), oldMoe = GetMoeDeviceMap();
    for (int placement = 0; placement < 3; ++placement) {
        SetDeviceMap({{placement == 2 ? "cpu" : "cuda:0", 1}});
        SetMoeDeviceMap({{placement == 0 ? "cuda:0" : "cpu", 1}});
        Qwen4ExpModel model;
        model.weight.dicts = {{"num_hidden_layers", "4"}, {"num_experts", "2"},
                             {"num_experts_per_tok", "1"}};
        model.InitParams();
        model.dataType = FLOAT16;
        model.kvCacheDataType = cacheType;
        model.maxBatch = 1;
        KvMemConfig cfg;
        cfg.enabled = true; cfg.maxTokens = 16384; cfg.residentTokens = 4096;
        cfg.hostBytes = 1ULL << 30;
        basellm &base = model;
        bool accepted = false;
        try { base.ConfigureKvMem(cfg); accepted = true; }
        catch (const std::invalid_argument &) {}
        Check(accepted == (placement != 2), "KVMem requires CUDA Qwen4 attention");
        Check(model.SupportsKvMem() == (placement != 2), "KVMem capability disagrees with execution mode");
        if (accepted) {
            Check(model.kvMemConfig.enabled && !model.saveHistoryChat && model.tokensLimit == 16384,
                  "native QSA configuration did not reach KVMem adapter");
            const int oldTokens = GetMaxTokens();
            model.maxBatch = 2;
            SetMaxTokens(24576);
            base.ConfigureKvMem(cfg);
            Check(model.SupportsKvMemBatch() && model.maxBatch == 2 &&
                  model.promptLimit == cfg.maxTokens && model.tokensLimit == 24576,
                  "Qwen4 concurrent KVMem must distinguish per-request and shared limits");
            KvMemConfig automatic = cfg;
            automatic.hostBytes = UINT64_MAX;
            base.ConfigureKvMem(automatic);
            const uint64_t needed = model.kvMemConfig.hostBytes;
            Check(needed > 0 && needed < cfg.hostBytes && model.tokensLimit == 24576 &&
                  model.kvMemConfig.residentTokens == 4096,
                  "automatic host budget changed the shared or per-request limit");
            automatic.hostBytes = needed;
            base.ConfigureKvMem(automatic);
            automatic.hostBytes--;
            bool belowBudget = false;
            try { base.ConfigureKvMem(automatic); } catch (const std::invalid_argument &) { belowBudget = true; }
            Check(belowBudget, "automatic KVMem budget must match native validation");
            // A smaller provisional configuration must not shrink the model's
            // native context before the caller finishes configuring the pool.
            KvMemConfig shorter = cfg;
            shorter.maxTokens /= 2;
            base.ConfigureKvMem(shorter);
            base.ConfigureKvMem(cfg);
            SetMaxTokens(cfg.maxTokens - 1);
            bool tooSmall = false;
            try { base.ConfigureKvMem(cfg); } catch (const std::invalid_argument &) { tooSmall = true; }
            Check(tooSmall, "accepted a pool smaller than one max_tokens request");
            SetMaxTokens(-1);
            base.ConfigureKvMem(cfg);
            Check(model.tokensLimit == 2 * cfg.maxTokens, "Qwen4 default KVMem pool size");
            cfg.hostBytes = 1;
            bool tooLittleHost = false;
            try { base.ConfigureKvMem(cfg); } catch (const std::invalid_argument &) { tooLittleHost = true; }
            Check(tooLittleHost, "accepted insufficient aggregate pinned host memory");
            SetMaxTokens(oldTokens);
            model.kvMemLocked = true;
            cfg.enabled = false;
            bool rejected = false;
            try { base.ConfigureKvMem(cfg); } catch (const std::invalid_argument &) { rejected = true; }
            Check(rejected, "KVMem allowed reconfiguration after warmup");
            if (placement == 0) Qwen4PrefixCacheTestAccess::CheckKvPrefill(model);
        }
    }
    SetDeviceMap(oldDevices); SetMoeDeviceMap(oldMoe);
    unsetenv("FASTLLM_EXECUTION_MODE");
    puts("PASS Qwen4 GPU/Hybrid KVMem configuration and lifecycle guard");
}
static void GPU(Data &d, int device) {
    d.dataDevice = CUDA; d.dataDeviceIds = {device}; d.Allocate(false);
}
static void Equal(Data &a, Data &b) {
    Check(a.dataType == b.dataType && a.dims == b.dims, "KVMem reference shape mismatch");
    std::vector<unsigned char> x(a.GetBytes()), y(x.size());
    C(cudaMemcpy(x.data(), a.cudaData, x.size(), cudaMemcpyDeviceToHost));
    C(cudaMemcpy(y.data(), b.cudaData, y.size(), cudaMemcpyDeviceToHost));
    Check(x == y, "KVMem differs from full GPU reference");
}

static void CheckIndexPlacement() {
    constexpr int blocks = 128, dim = 128;
    constexpr size_t bytes = blocks * dim * sizeof(float);
    auto workspace = std::make_shared<CudaWorkspace>(0, 2 * bytes);
    // Simulate no unreserved driver memory, without filling the GPU.
    const float saved = GetGpuMemRatio();
    SetGpuMemRatio(0.f);
    Check(!Qwen4KvMem::TryCreateDeviceIndex(0, blocks, dim),
          "optional QSA device reservation must not fall back to mapped host memory");
    auto arena = std::make_shared<CudaWorkspace>(0, 2 * bytes);
    auto first = Qwen4KvMem::TryCreateDeviceIndex(0, blocks, dim, workspace, arena);
    auto second = Qwen4KvMem::TryCreateDeviceIndex(0, blocks, dim, workspace, arena);
    Check(first && second && first->cudaData != second->cudaData &&
          arena->LiveBytes() == 2 * bytes && workspace->LiveBytes() == 0,
          "concurrent indices should use the reserved pool before prefill scratch");
    Check(!Qwen4KvMem::TryCreateDeviceIndex(0, blocks, dim, {}, arena), "QSA pool capacity");
    first.reset();
    second.reset();
    Check(arena->LiveBytes() == 0, "concurrent QSA index leak");
    // Leave the second short request alive while admitting the long one.
    // Neither the graph bounds nor the fallback allocation should be padded.
    first = Qwen4KvMem::TryCreateDeviceIndex(0, blocks / 3, dim, {}, arena, blocks);
    second = Qwen4KvMem::TryCreateDeviceIndex(0, blocks / 2, dim, {}, arena, blocks);
    Check(first && second && arena->LiveBytes() == 2 * bytes &&
          second->expansionDims[0] == blocks / 2 && second->expansionBytes == bytes / 2,
          "reserved QSA pitch changed the logical graph capacity");
    first.reset();
    first = Qwen4KvMem::TryCreateDeviceIndex(0, blocks, dim, {}, arena, blocks);
    Check(first && first->cudaData != second->cudaData, "short QSA turn fragmented the last full slot");
    auto fallback = Qwen4KvMem::TryCreateDeviceIndex(0, blocks / 2, dim, workspace, arena, blocks);
    Check(fallback && workspace->LiveBytes() == bytes / 2, "oversized fallback QSA allocation");
    fallback.reset();
    first.reset();
    second.reset();
    auto hot = Qwen4KvMem::CreateIndex(0, blocks, dim, true, workspace);
    auto spill = Qwen4KvMem::CreateIndex(0, blocks, dim, true, workspace);
    SetGpuMemRatio(saved);
    Check(!hot->cudaDataBorrowed && IsCudaWorkspacePointer(hot->cudaData) &&
          spill->cudaDataBorrowed && workspace->LiveBytes() == bytes, "QSA index workspace reserve");
    hot.reset();
    Check(workspace->LiveBytes() == 0, "QSA index workspace leak");
}

static void CheckMappedIndex() {
    constexpr int dim = 128, rows = 1025;
    auto a = Qwen4KvMem::CreateIndex(0, 4 * rows, dim);
    auto b = Qwen4KvMem::CreateIndex(0, 2 * rows, dim);
    Data temp(FLOAT32, {rows, dim});
    GPU(temp, 0);
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> expected(rows * dim), actual(expected.size());
    for (float &v : expected) v = random(rng);
    C(cudaMemcpy(temp.cudaData, expected.data(), temp.GetBytes(), cudaMemcpyHostToDevice));
    Qwen4KvMem::StageIndex(temp, a->cudaData);
    C(cudaMemsetAsync(temp.cudaData, 0, temp.GetBytes(), cudaStreamPerThread));
    Qwen4KvMem::StageIndex(temp, b->cudaData);
    for (const auto &index : {b, a}) {
        index->Resize({rows, dim});
        Qwen4KvMem::StageIndex(*index, temp.cudaData);
        C(cudaStreamSynchronize(cudaStreamPerThread));
        C(cudaMemcpy(actual.data(), temp.cudaData, temp.GetBytes(), cudaMemcpyDeviceToHost));
        if (index == b) Check(std::all_of(actual.begin(), actual.end(), [](float x) { return x == 0; }),
                              "QSA zero index was overwritten");
        else Check(expected == actual, "QSA requests must keep independent mapped indices");
    }

    // Compare identical prefill arithmetic with and without borrowed scratch.
    // Include the TP range selector as well as expanded token IDs.
    constexpr int n = 65, heads = 4, budget = 2048, ratio = 4, length = rows * ratio;
    size_t capacity = 0;
    void *arena = FastllmCudaGetFlashInferFloatWorkspace(&capacity);
    Data staged;
    staged.FakeFrom(*a, 0);
    staged.Resize(a->dims);
    staged.cudaData = qwen4::QsaValueTail(arena, capacity, a->GetBytes());
    Check(staged.cudaData && qwen4::QsaPlanFits(arena, n * rows * sizeof(float), staged.cudaData),
          "QSA score and index scratch overlap");
    Qwen4KvMem::StageIndex(*a, staged.cudaData);
    std::vector<float> queries(n * heads * dim);
    for (float &v : queries) v = random(rng);
    Data query(FLOAT16, {n, 1, heads, dim}, queries);
    query.ToDevice(CUDA, {0});
    for (bool range : {false, true}) {
        auto select = [&](Data &keys, Data &output) {
            GPU(output, 0);
            if (range) return FastllmCudaQwen4QSASelectBlocksRange(query, keys, output,
                length, heads, dim, budget, ratio, length - n, 0, n);
            return FastllmCudaQwen4QSASelect(query, keys, output, length, heads, dim, budget, ratio, length - n);
        };
        Data reference(INT32, {n, range ? budget / ratio : budget + ratio - 1}), result(INT32, reference.dims);
        Check(select(temp, reference) && select(staged, result), "QSA staged score dispatch");
        C(cudaStreamSynchronize(cudaStreamPerThread));
        Equal(reference, result);
    }
}

// Exercise the streaming selector with unaligned row strides, a saturated
// histogram and many more ties than shared memory can hold. For equal
// scores the smallest logical IDs win, followed by the visible partial page.
static void CheckStreamingTies() {
    constexpr int blocks = 16387, rows = 17, dim = 128, heads = 4;
    constexpr int ratio = 4, length = blocks * ratio + 3;
    Data query(FLOAT16, {rows, 1, heads, dim}), keys(FLOAT32, {blocks, dim});
    GPU(query, 0);
    GPU(keys, 0);
    C(cudaMemset(query.cudaData, 0, query.GetBytes()));
    C(cudaMemset(keys.cudaData, 0, keys.GetBytes()));
    for (int budget : {68, 2048}) {
        const int width = budget + ratio - 1;
        Data ids(INT32, {rows, width});
        GPU(ids, 0);
        Check(FastllmCudaQwen4QSASelect(query, keys, ids, length, heads, dim, budget, ratio,
                                       length - rows), "streaming QSA tie dispatch");
        std::vector<int> out(rows * width);
        C(cudaMemcpy(out.data(), ids.cudaData, ids.GetBytes(), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            const int end = length - rows + r + 1, tail = end / ratio * ratio;
            for (int col = 0; col < width; ++col) {
                const int id = col < budget ? col : tail + col - budget;
                Check(out[r * width + col] == (id < end ? id : -1), "unstable streaming QSA tie");
            }
        }
    }
}

static void CheckHostBatch(DataType type) {
    KvMemConfig cfg;
    cfg.maxTokens = 257;
    cfg.residentTokens = 128;
    Qwen4KvHostBatch batch(3);
    std::vector<std::shared_ptr<Qwen4KvMem>> stores;
    for (int i = 0; i < 3; ++i) {
        auto kv = std::make_shared<Qwen4KvMem>(cfg, type, 1, 256, 0, &batch);
        const size_t bytes = kv->Stats().hostBytes / 2;
        std::memset(kv->hostKey, 2 * i + 1, bytes);
        std::memset(kv->hostValue, 2 * i + 2, bytes);
        stores.push_back(kv);
    }
    Check(!batch.remaining && !batch.storage, "unconsumed KV backing");
    stores[1].reset();
    for (int i : {0, 2}) {
        auto &kv = stores[i];
        Check(kv->StagePrefix(kv->deviceKey, kv->deviceValue, cfg.residentTokens), "shared KV restore");
        std::vector<uint8_t> data(GetDataBytes(type, cfg.residentTokens, 256));
        for (int v = 0; v < 2; ++v) {
            C(cudaMemcpy(data.data(), v ? kv->deviceValue : kv->deviceKey, data.size(), cudaMemcpyDeviceToHost));
            for (auto byte : data) Check(byte == 2 * i + 1 + v, "KV layer or plane alias");
        }
    }
}

static void PrefillAcrossHotWindow(DataType type) {
    constexpr int rows = 64, heads = 2, dim = 256;
    const std::vector<int> shape{heads, rows, dim};
    Data q(FLOAT16, {1, rows, 4 * dim * 2}), k(FLOAT16, {1, rows, heads * dim}), v(FLOAT16, k.dims);
    std::mt19937 rng(42);
    for (auto *input : {&q, &k, &v}) {
        GPU(*input, 0);
        std::vector<half> data(input->Count(0));
        for (auto &x : data) x = __float2half_rn(float(int(rng() % 1001) - 500) / 256);
        C(cudaMemcpy(input->cudaData, data.data(), data.size() * sizeof(half), cudaMemcpyHostToDevice));
    }
    std::vector<float> pos(rows);
    for (int i = 0; i < rows; ++i) pos[i] = float(i);
    Data positions(FLOAT32, {1, rows}, pos), norm(FLOAT32, {dim}, std::vector<float>(dim, 1));
    positions.ToDevice(CUDA, {0}); norm.ToDevice(CUDA, {0});
    KvMemConfig cfg;
    cfg.enabled = true; cfg.maxTokens = rows; cfg.residentTokens = rows / 2;
    auto owner = std::make_shared<Qwen4KvMem>(cfg, type, heads, dim, 0);
    Data hotK(type), hotV(type), fullK(type, shape), fullV(type, shape);
    for (auto *cache : {&fullK, &fullV}) { GPU(*cache, 0); cache->expansionDims = shape; }
    owner->Attach(hotK, hotV, owner);
    Data query, gate, hotQuery, hotGate;
    auto prepare = [&](Data &key, Data &value, Data &out, Data &side) {
        Check(FastllmCudaQwen4AttentionPrepare(q, k, v, norm, norm, positions, out, side,
              key, value, dim, 64, 0, 0, 1e-6f, 10000, 0, false), "QSA fused KV prefill");
    };
    prepare(fullK, fullV, query, gate);
    prepare(hotK, hotV, hotQuery, hotGate);
    Equal(query, hotQuery); Equal(gate, hotGate);
    Qwen4ResizeKVCache(hotK, rows); Qwen4ResizeKVCache(hotV, rows);
    Data indices(INT32, {1, rows});
    GPU(indices, 0);
    std::vector<int> ids(rows);
    for (int i = 0; i < rows; ++i) ids[i] = i;
    C(cudaMemcpy(indices.cudaData, ids.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    Data a(FLOAT16, shape), b(FLOAT16, shape), c(FLOAT16, shape), d(FLOAT16, shape);
    for (auto *data : {&a, &b, &c, &d}) GPU(*data, 0);
    Check(FastllmCudaQwen4GatherKV(fullK, fullV, indices, a, b) &&
          FastllmCudaQwen4GatherKV(hotK, hotV, indices, c, d), "QSA fused prefill KV gather");
    Equal(a, c); Equal(b, d);
    // Exercise the copy stream and a partial final page. Poison the host
    // suffix so the gather fails if only the device staging area was updated.
    const int begin = cfg.residentTokens, count = rows - begin - 1;
    Check(!owner->CanStageAppend(begin - 1, count) &&
          !owner->CanStageAppend(begin, rows), "staged append outside cold KV");
    if (owner->CanStageAppend(begin, count)) {
        Data stagedK(type, shape), stagedV(type, shape);
        GPU(stagedK, 0); GPU(stagedV, 0);
        cudaStream_t copy;
        C(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        C(cudaStreamSynchronize(cudaStreamPerThread));
        Check(owner->StagePrefix(stagedK.cudaData, stagedV.cudaData, rows, copy), "KV async prefix");
        C(cudaStreamSynchronize(copy));
        C(cudaStreamDestroy(copy));
        const size_t stride = GetDataBytes(type, heads, dim);
        for (void *host : {owner->hostKey, owner->hostValue})
            std::memset(static_cast<uint8_t *>(host) + begin * stride, 0xa5, count * stride);
        Check(owner->StoreStagedAppend(stagedK.cudaData, stagedV.cudaData, begin, count), "KV staged writeback");
        Check(FastllmCudaQwen4GatherKV(hotK, hotV, indices, c, d), "KV gather after writeback");
        Equal(a, c); Equal(b, d);
    }
}
static void Run(int device, int heads, int dim, int rows, int resident, int group = 4, int length = 16384,
                bool causal = false, DataType cacheType = FLOAT16) {
    FastllmCudaSetDevice(device);
    printf("START gpu=%d heads=%d dim=%d rows=%d length=%d group=%d\n",
           device, heads, dim, rows, length, group);
    constexpr int width = 2051;
    KvMemConfig cfg;
    // A fully resident prompt can still occupy only part of the configured cache.
    cfg.enabled = true; cfg.maxTokens = std::max(length, 2 * resident); cfg.residentTokens = resident;
    auto owner = std::make_shared<Qwen4KvMem>(cfg, cacheType, heads, dim, device);
    Check(owner->gpuBytes < size_t(2) * cfg.maxTokens * heads * dim * 2, "unbounded device KV allocation");
    Data k(FLOAT16, {heads, length, dim}), v(FLOAT16, k.dims),
         hk(cacheType, {heads, 0, dim}), hv(cacheType, hk.dims);
    GPU(k, device); GPU(v, device);
    k.expansionDims = k.dims; v.expansionDims = v.dims;
    owner->Attach(hk, hv, owner);
    Check(owner->Stats().hostBytes == 2 * GetDataBytes(cacheType, owner->capacity, heads * dim), "host KV payload");
    Check(hk.expansionBytes == GetDataBytes(cacheType, resident, heads * dim), "resident KV payload");
    Data refK(cacheType), refV(cacheType);
    Data &fullK = cacheType == FLOAT16 ? k : refK;
    Data &fullV = cacheType == FLOAT16 ? v : refV;
    if (cacheType != FLOAT16) {
        for (Data *ref : {&refK, &refV}) {
            ref->Resize(k.dims); ref->expansionDims = k.dims; GPU(*ref, device);
        }
    }
    std::mt19937 rng(73);
    std::vector<half> input(k.Count(0));
    for (Data *tensor : {&k, &v}) {
        for (auto &x : input) x = __float2half_rn(float(int(rng() % 2001) - 1000) / 1000);
        C(cudaMemcpy(tensor->cudaData, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    }
    if (cacheType != FLOAT16)
        Check(FastllmCudaQwen4KVAppend(k, v, 0, fullK, fullV), "reference conversion");
    Check(FastllmCudaQwen4KVAppend(k, v, 0, hk, hv), "host append rejected");
    Qwen4ResizeKVCache(hk, length); Qwen4ResizeKVCache(hv, length);
    Data q(FLOAT16, {heads * group, rows, dim}), ids(INT32, {rows, width});
    GPU(q, device); GPU(ids, device);
    input.resize(q.Count(0));
    for (auto &x : input) x = __float2half_rn(float(int(rng() % 1001) - 500) / 1000);
    C(cudaMemcpy(q.cudaData, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    Data a(FLOAT16, q.dims), b(FLOAT16, q.dims);
    GPU(a, device); GPU(b, device);
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<int> selected(rows * width);
    auto select = [&](int active, int seed) {
        if (causal) {
            std::fill(selected.begin(), selected.end(), -1);
            for (int row = 0; row < rows; ++row) {
                const int visible = length - rows + row + 1, count = std::min(visible, width);
                for (int j = 0; j < count; ++j)
                    selected[size_t(row) * width + j] = int(int64_t(j) * visible / count);
            }
            C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
            return;
        }
        std::mt19937 random(seed);
        for (int row = 0; row < rows; ++row) {
            for (int t = 0; t < width; t += 4) {
                int block = random() % (active / 4);
                for (int j = 0; j < 4 && t + j < width; ++j)
                    selected[row * width + t + j] = block * 4 + j;
            }
            selected[row * width] = -1;
            selected[row * width + 1] = active;
        }
        C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
    };
    const bool gatherDecode = rows == 1 && FastllmCudaRuntimeArch() == 70;
    Data compactK(FLOAT16, {heads, width, dim}), compactV(FLOAT16, compactK.dims), mask;
    if (gatherDecode) { GPU(compactK, device); GPU(compactV, device); }
    auto run = [&](Data &key, Data &value, Data &out, const int *meta = nullptr) {
        if (gatherDecode) {
            Check(meta ? FastllmCudaQwen4GatherKVGraph(key, value, ids, meta, compactK, compactV)
                       : FastllmCudaQwen4GatherKV(key, value, ids, compactK, compactV), "Volta KV gather");
            Check(FastllmCudaHalfAttention(q, compactK, compactV, mask, out, group, scale, 1),
                  "Volta gathered attention");
            return;
        }
        if (causal) {
            Check(FastllmCudaQwen4CausalPrefill(q, key, value, ids, out, group, scale,
                                             length - rows, 4096), "causal host KV dispatch");
            return;
        }
        Check(rows == 1
            ? FastllmCudaQwen4SparseDecode(q, key, value, ids, out, group, scale, meta)
            : FastllmCudaQwen4SparsePrefill(q, key, value, ids, out, group, scale), "sparse dispatch");
    };
    if (rows == 1 && !gatherDecode && cacheType == FP4_E2M1) {
        // A row with one valid token must return exactly that token's decoded value.
        // Empty sparse entries must not receive probability mass.
        std::fill(selected.begin(), selected.end(), -1);
        selected[0] = length - 1;
        C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * sizeof(int), cudaMemcpyHostToDevice));
        run(hk, hv, b);
        Data oneId(INT32, {1, 1}), ck(FLOAT16, {heads, 1, dim}), cv(FLOAT16, ck.dims);
        GPU(oneId, device); GPU(ck, device); GPU(cv, device);
        C(cudaMemcpy(oneId.cudaData, selected.data(), sizeof(int), cudaMemcpyHostToDevice));
        Check(FastllmCudaQwen4GatherKV(hk, hv, oneId, ck, cv), "single-token reference");
        std::vector<half> reference(cv.Count(0)), actual(b.Count(0));
        C(cudaMemcpy(reference.data(), cv.cudaData, reference.size() * sizeof(half), cudaMemcpyDeviceToHost));
        C(cudaMemcpy(actual.data(), b.cudaData, actual.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (int h = 0; h < heads * group; ++h)
            for (int d = 0; d < dim; ++d)
                Check(float(actual[h * dim + d]) == float(reference[(h / group) * dim + d]),
                      "invalid FP4 tokens received probability");
    }
    for (int round = 0; round < 6; ++round) {
        select(length, round + 5);
        run(fullK, fullV, a); run(hk, hv, b); Equal(a, b);
    }
    // SM80+ can choose a different reduction order for the union kernel.
    const bool unionShape = FastllmCudaRuntimeArch() >= 80 && dim == 256 && group == 8;
    if (!causal && rows >= 32 && cacheType != FP4_E2M1 && !unionShape) {
        // Force several tiles, including a final partial tile, with the
        // same duplicated and noncontiguous IDs as the full-cache reference.
        constexpr int tile = 7 * width;
        Data table(INT32, {length});
        GPU(table, device);
        PagedCacheManager pools[2];
        Data views[2];
        for (int i = 0; i < 2; ++i) {
            auto &p = pools[i];
            p.dataType = cacheType;
            p.pageLen = 1;
            p.maxPages = std::max(tile, length);
            p.Resize({p.maxPages, 1, heads, dim});
            GPU(p, device);
            Qwen4AttachPagedCache(p, views[i], table.cudaData);
            views[i].Resize({heads, length, dim});
        }
        // Compare with the same paged attention kernel over an identity
        // table. Dense attention can use a different reduction order.
        std::vector<int> identity(length);
        for (int i = 0; i < length; ++i) identity[i] = i;
        if (rows >= 2048 && length >= 3 * resident && resident >= Qwen4KvMem::minPrefillResident) {
            // Alternate groups whose working sets fit in the resident slots
            // with groups that overflow. A different subset is reused at
            // each distance, exercising planned eviction and the retry path
            // in the same window. Keep the final partial group random.
            for (int start = 0; start + 64 <= rows; start += 64) {
                if ((start / 64) % 5 == 4) continue;
                for (int i = 20; i < 64; ++i)
                    std::copy_n(selected.data() + size_t(start + i % 20) * width, width,
                                selected.data() + size_t(start + i) * width);
            }
            C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        C(cudaMemcpy(table.cudaData, identity.data(), length * sizeof(int), cudaMemcpyHostToDevice));
        Check(owner->StagePrefix(pools[0].cudaData, pools[1].cudaData, length), "paged reference copy");
        run(views[0], views[1], a);
        for (auto &p : pools) p.maxPages = width - 1;
        Check(!Qwen4KvMem::SparsePrefill(q, views[0], views[1], ids, b, group, scale, owner.get()),
              "accepted a tile smaller than one query row");
        for (auto &p : pools) p.maxPages = tile;
        Check(Qwen4KvMem::SparsePrefill(q, views[0], views[1], ids, b, group, scale, owner.get()),
              "tiled KVMem sparse prefill rejected");
        Equal(a, b);
        if (resident >= Qwen4KvMem::minPrefillResident && length > resident && rows >= 128 &&
            dim == 256 && FastllmCudaRuntimeArch() >= 75) {
            Check(owner->Stats().restoredPages > 0, "sparse prefill did not refill cold pages");
            // Check a short append against the same rows in the bulk identity
            // run. Both use the same MMA/softmax order, despite page eviction.
            const int append = cacheType == FLOAT16 ? 17 : 76;
            Data prefixQ(FLOAT16, {heads * group, append, dim}), expected(FLOAT16, prefixQ.dims),
                 actual(FLOAT16, prefixQ.dims), prefixIds(INT32);
            GPU(prefixQ, device); GPU(expected, device); GPU(actual, device);
            prefixIds.FakeFrom(ids, 0);
            prefixIds.Resize({append, width});
            const size_t pitch = append * dim * sizeof(half);
            for (auto pair : {std::make_pair(&q, &prefixQ), std::make_pair(&a, &expected)})
                C(cudaMemcpy2D(pair.second->cudaData, pitch, pair.first->cudaData, rows * dim * sizeof(half),
                               pitch, heads * group, cudaMemcpyDeviceToDevice));
            for (auto &view : views) {
                view.cudaData = owner->pageSlots;
                view.pageLen = Qwen4KvMem::pageTokens;
                view.pagedKVCacheData->maxPages = resident / view.pageLen;
            }
            Check(Qwen4KvMem::SparsePrefill(prefixQ, views[0], views[1], prefixIds, actual, group, scale, owner.get()),
                  "short KVMem slot prefill rejected");
            Equal(expected, actual);
            for (auto &view : views) {
                view.cudaData = table.cudaData;
                view.pageLen = 1;
            }
            // Repeat one working set across tiles and check both the result and reuse.
            for (int i = 1; i < rows; ++i)
                std::copy_n(selected.data(), width, selected.data() + size_t(i) * width);
            C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * sizeof(int), cudaMemcpyHostToDevice));
            C(cudaMemcpy(table.cudaData, identity.data(), length * sizeof(int), cudaMemcpyHostToDevice));
            for (auto &p : pools) p.maxPages = length;
            run(views[0], views[1], a);
            for (auto &p : pools) p.maxPages = tile;
            uint64_t restored = 0;
            for (int pass = 0; pass < 2; ++pass) {
                Check(Qwen4KvMem::SparsePrefill(q, views[0], views[1], ids, b, group, scale, owner.get()),
                      "repeated KVMem sparse prefill rejected");
                Equal(a, b);
                const auto now = owner->Stats().restoredPages;
                Check(pass == 0 || restored == now, "prefill copied a resident page again");
                restored = now;
            }
        }
    }
    const auto &stats = owner->Stats();
    Check(stats.tokens == length && stats.residentPages == resident / 4, "incorrect cache length stats");
    if (rows == 1) Check(stats.restoredPages > 0 && stats.evictedPages == stats.restoredPages,
                         "refill stats not updated");
    if (rows == 1) {
        Data ik(FLOAT16, {heads, 1, dim}), iv(FLOAT16, ik.dims), meta(INT32, {1});
        GPU(ik, device); GPU(iv, device); GPU(meta, device);
        C(cudaMemset(ik.cudaData, 0, ik.Count(0) * 2));
        C(cudaMemset(iv.cudaData, 0x3c, iv.Count(0) * 2));
        int previous = length - 1;
        C(cudaMemcpy(meta.cudaData, &previous, 4, cudaMemcpyHostToDevice));
        run(hk, hv, b, (int *)meta.cudaData);
        C(cudaDeviceSynchronize());
        Check(FastllmCudaGraphPrepareCaptureDevice(), "graph prepare");
        Check(FastllmCudaGraphBeginCapture(), "graph begin");
        Check(FastllmCudaQwen4KVAppendGraph(ik, iv, (int *)meta.cudaData, hk, hv), "graph append");
        run(hk, hv, b, (int *)meta.cudaData);
        void *graph = nullptr, *exec = nullptr;
        Check(FastllmCudaGraphEndCapture(&graph), "graph end");
        Check(FastllmCudaGraphInstantiate(graph, &exec), "graph instantiate");
        for (int active : {length, 8001, 8002, 4097, 8193, 16383}) {
            previous = active - 1;
            select(active, active);
            selected[2] = previous; // Verify overwrites of a cached partial page.
            C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
            C(cudaMemcpy(meta.cudaData, &previous, 4, cudaMemcpyHostToDevice));
            Check(FastllmCudaGraphLaunch(exec), "graph replay");
            Check(FastllmCudaQwen4KVAppend(ik, iv, previous, fullK, fullV), "reference overwrite");
            fullK.Resize({heads, active, dim}); fullV.Resize(fullK.dims);
            run(fullK, fullV, a); Equal(a, b);
        }
        FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
    }
    owner->Reset();
    Check(owner->Stats().tokens == 0 && owner->Stats().restoredPages == 0,
          "reset retained cache stats");
    fullK.Resize({heads, length, dim}); fullV.Resize(fullK.dims);
    if (cacheType != FLOAT16)
        Check(FastllmCudaQwen4KVAppend(k, v, 0, fullK, fullV), "reference conversion");
    Check(FastllmCudaQwen4KVAppend(k, v, 0, hk, hv), "reused backing append");
    Qwen4ResizeKVCache(hk, length); Qwen4ResizeKVCache(hv, length);
    select(length, 91);
    run(fullK, fullV, a); run(hk, hv, b); Equal(a, b);
    printf("PASS GPU=%d KV=%d heads=%d dim=%d rows=%d resident=%d GPU_KV=%.3f MiB host_KV=%.3f MiB\n",
           device, (int)cacheType, heads, dim, rows, resident, owner->gpuBytes / 1048576., owner->Stats().hostBytes / 1048576.);
}
int main(int argc, char **argv) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    puts("FASTLLM_TEST_SKIP_NO_DEVICE: QSA KVMem requires CUDA tensor cores");
    return 0;
#else
    try {
        int devices = 0;
        cudaDeviceProp properties{};
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
            cudaGetDeviceProperties(&properties, 0) != cudaSuccess ||
            properties.major * 10 + properties.minor < 70) {
            puts("FASTLLM_TEST_SKIP_NO_DEVICE: QSA KVMem requires SM70+");
            return 0;
        }
        setvbuf(stdout, nullptr, _IONBF, 0);
        SetThreads(2);
        const int arch = FastllmCudaRuntimeArch();
        auto fp4Tests = [&] {
            ModelPolicy(FP4_E2M1);
            Run(0, 2, 128, 1, 4, 4, 16384, false, FP4_E2M1);
            Run(0, 2, 128, 32, 1024, 4, 8192, false, FP4_E2M1);
            Run(0, 2, 128, 256, 1024, 4, 4225, true, FP4_E2M1);
            if (arch == 70 || arch >= 80) {
                for (auto type : {FP8_E4M3, FP4_E2M1}) {
                    Run(0, 2, 256, 32, 1024, 8, 8192, false, type);
                    Run(0, 2, 256, 32, 2048, 8, 2048, false, type);
                }
            }
        };
        if ((arch < 75 && argc == 1) || (argc == 2 && std::strcmp(argv[1], "--fp4") == 0)) {
            fp4Tests();
            if (arch == 70 && argc == 1) {
                Run(0, 2, 256, 32, 1024, 4, 8192);
                Run(0, 2, 256, 32, 2048, 4, 2048);
            }
            puts("PASS exact QSA host/device storage including FP4 KV");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--pin-recovery") == 0) {
            // Each K/V allocation crosses several bounded registrations.
            // Random sparse selection, eviction, rollback and graph replay
            // must remain byte-identical to the full device reference.
            Run(0, 2, 256, 1, 4096, 12, 65536);
            Run(0, 2, 256, 32, 4096, 12, 65536);
            puts("PASS exact QSA host/device storage with split pinned backing");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--pin-failure") == 0) {
            KvMemConfig cfg; cfg.enabled=true; cfg.maxTokens=65536; cfg.residentTokens=4096;
            bool failed=false;
            try { Qwen4KvMem owner(cfg,FLOAT16,2,256,0); }
            catch(const std::runtime_error &) { failed=true; }
            Check(failed, "permanent pin failure was ignored");
            Check(cudaGetLastError()==cudaSuccess, "failed registration left a stale CUDA error");
            puts("PASS exact QSA host/device storage allocation failure cleanup");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--causal-only") == 0) {
            Run(0, 2, 256, 8192, 1024, 12, 8192, true);
            Run(0, 2, 128, 6144, 1024, 4, 8192, true);
            puts("PASS causal split with host-tiered KV and repeated reset");
            return 0;
        }
        CheckSparseWorkspace();
        for (auto type : {FLOAT16, FP8_E4M3, FP4_E2M1}) CheckHostBatch(type);
        CheckIndexPlacement();
        CheckMappedIndex();
        CheckStreamingTies();
        ModelPolicy();
        ModelPolicy(FP8_E4M3);
        PrefillAcrossHotWindow(FLOAT16);
        PrefillAcrossHotWindow(FP8_E4M3);
        fp4Tests();
        Run(0, 2, 256, 1, 4, 4, 16384, false, FP8_E4M3);
        Run(0, 2, 256, 32, 1024, 4, 16384, false, FP8_E4M3);
        for (int device = 0; device < std::min(devices, 2); ++device)
            for (int heads : {1, 2})
                for (int dim : {128, 256})
                    for (int rows : {1, 32, 128})
                        Run(device, heads, dim, rows, rows == 1 ? 4096 : 1024);
        Run(0, 2, 256, 128, 1024, 24);
        Run(0, 2, 256, 1, 4);
        Run(0, 2, 256, 1, 4096, 4, 262144);
        Run(0, 2, 256, 32, 4096, 4, 262144);
        for (auto type : {FLOAT16, FP8_E4M3})
            Run(0, 1, 256, 257, Qwen4KvMem::stageTokens, 4, 196608, false, type);
        // Random groups overflow; the repeated-ID pass fits. Cross a plan
        // window and leave a partial final group in both paths.
        Run(0, 1, 256, 2053, Qwen4KvMem::minPrefillResident, 8, 196608, false, FP8_E4M3);
        puts("PASS exact QSA host/device storage, overflow, eviction, graph append and rollback");
        return 0;
    } catch (const std::exception &e) { fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
#endif
}
