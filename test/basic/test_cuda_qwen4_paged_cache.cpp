#include "models/qwen4_paged_cache.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "models/qwen4_exp.h"
#include "../../src/models/qwen4_exp_qsa.h"
#include "../../src/models/qwen4_exp_tp.h"
#include <future>
#include "executor.h"
#include <cmath>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace fastllm;
namespace {
void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void TestPrefillWorkspace(int device) {
    // Capture a warm block and let two request-owned states outlive the scope.
    FastllmCudaFree(FastllmCudaMalloc(4ULL << 20));
    ForceDeviceSync();
    auto arena = TakeIdleCudaPrefillWorkspace(257);
    Check(arena && arena->Device() == device && arena->Capacity() >= (4ULL << 20), "warm block unavailable");
    void *first, *second;
    {
        CudaPrefillReservationScope scope(&arena);
        first = FastllmCudaDirectMalloc(1ULL << 20);
        second = FastllmCudaDirectMalloc(1ULL << 20);
        Check(first && second && first != second && arena->LiveBytes() == (2ULL << 20),
            "prefill allocations did not share warm backing");
        void *fallback = FastllmCudaDirectMalloc(arena->Capacity());
        Check(fallback && !IsCudaReservationPointer(fallback), "optional workspace fallback");
        FastllmCudaDirectFree(fallback);
    }
    void *unscoped = FastllmCudaDirectMalloc(4096);
    Check(unscoped && !IsCudaReservationPointer(unscoped), "prefill scope leaked");
    FastllmCudaDirectFree(unscoped);
    FastllmCudaDirectFree(first);
    FastllmCudaDirectFree(second);
    Check(!arena->LiveBytes(), "request storage leaked");

}

std::unique_ptr<PagedCacheManager> Pool(DataType type, int device, int pages,
                                        int pageLen, int heads, int dim) {
    auto p = std::make_unique<PagedCacheManager>();
    p->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
    p->dataType = type;
    p->UpdateUnitSize();
    p->dataDevice = DataDevice::CUDA;
    p->dataDeviceIds = {device};
    p->directMemory = true;
    p->pageLen = pageLen;
    p->Resize({pages, pageLen, heads, dim});
    p->Allocate();
    p->SetMaxPages(pages);
    return p;
}
void Tensor(Data &out, DataType type, const std::vector<int> &dims,
            const std::vector<float> &values, int device) {
    Data raw(FLOAT32, dims, values);
    ToDataType(raw, out, type);
    out.ToDevice(DataDevice::CUDA, std::vector<int>{device});
}
void Allocate(Data &out, DataType type, const std::vector<int> &dims, int device) {
    out.dataType = type;
    out.UpdateUnitSize();
    out.Resize(dims);
    out.ToDevice(DataDevice::CUDA, {device}, false);
    out.Allocate();
}
void Indices(Data &out, const std::vector<int> &values, int rows, int device) {
    out.dataType = INT32;
    out.UpdateUnitSize();
    out.Resize({rows, (int)values.size() / rows});
    out.Allocate();
    std::memcpy(out.cpuData, values.data(), values.size() * sizeof(int));
    out.ToDevice(DataDevice::CUDA, std::vector<int>{device});
}
void Equal(Data &a, Data &b, const char *message) {
    Data x, y;
    ToDataType(a, x, FLOAT32);
    ToDataType(b, y, FLOAT32);
    x.ToDevice(DataDevice::CPU); y.ToDevice(DataDevice::CPU);
    Check(x.dims == y.dims && x.GetBytes() == y.GetBytes(), "comparison shape mismatch");
    Check(std::memcmp(x.cpuData, y.cpuData, x.GetBytes()) == 0, message);
}
DataType ActivationType(DataType cacheType) {
    return cacheType == FP8_E4M3 ? FLOAT16 : cacheType;
}
void Input(Data &k, Data &v, DataType type, int heads, int count, int offset, int device, bool reference = false) {
    std::vector<float> x(heads * count * 128), y(x.size());
    for (int h = 0; h < heads; ++h) for (int t = 0; t < count; ++t) for (int d = 0; d < 128; ++d) {
        int i = (h * count + t) * 128 + d;
        x[i] = ((h * 19 + (offset + t) * 7 + d) % 127 - 63) / 64.0f;
        y[i] = ((h * 13 + (offset + t) * 3 + d) % 113 - 56) / 64.0f;
    }
    if (reference && type == FP8_E4M3) {
        for (auto *values : {&x, &y})
            for (float &element : *values) element = float(__nv_fp8_e4m3(element));
    }
    Tensor(k, ActivationType(type), {heads, count, 128}, x, device);
    Tensor(v, ActivationType(type), {heads, count, 128}, y, device);
}
void Gather(Data &k, Data &v, Data &outK, Data &outV, int device) {
    std::vector<int> ids(k.dims[1]); std::iota(ids.begin(), ids.end(), 0);
    Data indices; Indices(indices, ids, 1, device);
    Allocate(outK, ActivationType(k.dataType), k.dims, device);
    Allocate(outV, ActivationType(v.dataType), v.dims, device);
    Check(FastllmCudaQwen4GatherKV(k, v, indices, outK, outV), "paged gather failed");
}
void Verify(Data &k, Data &v, int device) {
    Data actualK, actualV, expectedK, expectedV;
    Gather(k, v, actualK, actualV, device);
    Input(expectedK, expectedV, k.dataType, k.dims[0], k.dims[1], 0, device, true);
    Equal(actualK, expectedK, "K token address mismatch");
    Equal(actualV, expectedV, "V token address mismatch");
}
void Append(Data &k, Data &v, int count, int device) {
    const int previous = k.dims[1];
    Qwen4ReservePagedAppend(k, previous + count);
    Qwen4ReservePagedAppend(v, previous + count);
    Data x, y; Input(x, y, k.dataType, k.dims[0], count, previous, device);
    Check(FastllmCudaQwen4KVAppend(x, y, previous, k, v), "paged append failed");
    Qwen4ResizeKVCache(k, previous + count); Qwen4ResizeKVCache(v, previous + count);
}
void TestCache(int device, DataType cacheType, int heads) {
    const auto type = ActivationType(cacheType);
    auto kp = Pool(cacheType, device, 16, 128, heads, 128);
    auto vp = Pool(cacheType, device, 16, 128, heads, 128);
    if (cacheType == FP8_E4M3) Check(kp->GetBytes() == size_t(16 * 128 * heads * 128), "FP8 pool byte size");
    // K and V deliberately use different, nonconsecutive physical pages.
    std::vector<int> heldK, heldV;
    for (int i = 0; i < 5; ++i) heldK.push_back(kp->GetUnusedPageIndex(true));
    for (int i = 0; i < 3; ++i) heldV.push_back(vp->GetUnusedPageIndex(true));
    kp->ReleasePageIndex(heldK.back()); heldK.pop_back();
    Data k, v, snapshotK, snapshotV;
    Qwen4AttachPagedCache(*kp, k); Qwen4AttachPagedCache(*vp, v);
    void *table = k.cudaData, *payload = kp->cudaData;
    Append(k, v, 127, device);
    Qwen4SharePagedCache(k, snapshotK); Qwen4SharePagedCache(v, snapshotV);
    Append(k, v, 132, device);
    Check(k.pageIndex[0] != snapshotK.pageIndex[0], "shared partial page was overwritten");
    Check(k.pageIndex != v.pageIndex, "fragmented K/V fixture failed");
    Check(k.cudaData == table && kp->cudaData == payload, "cache reallocated during append");
    Verify(k, v, device); Verify(snapshotK, snapshotV, device);
    Qwen4ResizeKVCache(k, 129); Qwen4ResizeKVCache(v, 129);
    Check(k.pageIndex.size() == 2 && k.lastPageLen == 1, "rollback did not return pages");
    Append(k, v, 128, device); Verify(k, v, device);

    Data query, ids, packed, compactK, compactV, mask;
    Tensor(query, type, {heads * 2, 3, 128}, std::vector<float>(heads * 2 * 3 * 128, 0.5f), device);
    Indices(ids, {0, 127, 128, -1, 256, 12, -1, -1, 129, 255, 1, -1}, 3, device);
    Allocate(packed, type, {3 * heads * 2, 1, 128}, device);
    Allocate(compactK, type, {3 * heads, 4, 128}, device);
    Allocate(compactV, type, {3 * heads, 4, 128}, device);
    Allocate(mask, type, {3, 1, 4}, device);
    Check(FastllmCudaQwen4PrepareSparseBatch(query, k, v, ids, packed, compactK, compactV, mask, 0, 3),
          "paged prefill gather failed");
    Data denseK, denseV, expectedPacked, expectedK, expectedV, expectedMask;
    Gather(k, v, denseK, denseV, device);
    Allocate(expectedPacked, type, packed.dims, device);
    Allocate(expectedK, type, compactK.dims, device);
    Allocate(expectedV, type, compactV.dims, device);
    Allocate(expectedMask, type, mask.dims, device);
    Check(FastllmCudaQwen4PrepareSparseBatch(query, denseK, denseV, ids, expectedPacked,
          expectedK, expectedV, expectedMask, 0, 3), "reference gather failed");
    Equal(compactK, expectedK, "prefill K mismatch"); Equal(compactV, expectedV, "prefill V mismatch");
    Equal(mask, expectedMask, "prefill causal/padding mask mismatch");
    kp->ReleasePageIndices(heldK); vp->ReleasePageIndices(heldV);
    std::cout << "CACHE_PASS device=" << device << " type=" << cacheType << " heads=" << heads << '\n';
}
// Compare the real CUDA writer to dense full-group compression, including
// three-axis rotary and a partially filled page shared by two continuations.
void TestPagedIndex(int device) {
    constexpr int dim = 128, page = 16, ratio = 4, total = 36;
    auto pool = Pool(FLOAT16, device, 12, page, 1, dim);
    pool->auxiliaryPages = std::make_unique<Data>();
    Allocate(*pool->auxiliaryPages, FLOAT32, {12, page / ratio, dim}, device);
    Data key, norm, tail, positions;
    Qwen4AttachPagedCache(*pool, key);
    Tensor(norm, FLOAT32, {dim}, std::vector<float>(dim, 1.f), device);
    Allocate(tail, FLOAT32, {ratio, dim}, device);
    Allocate(positions, FLOAT32, {ratio, 3}, device);
    auto flat = Qwen4KvMem::CreateIndex(device, total / ratio, dim);
    Data flatTail, flatPositions;
    Allocate(flatTail, FLOAT32, {ratio, dim}, device);
    Allocate(flatPositions, FLOAT32, {ratio, 3}, device);
    std::shared_ptr<Data> index;
    std::vector<float> raw(total * dim);
    for (int i = 0; i < total * dim; ++i) raw[i] = std::sin(float(i) * 0.071f);
    auto write = [&](Data &k, int begin, int n) {
        Qwen4ReservePagedAppend(k, begin + n);
        Qwen4BindPagedIndex(k, begin, total, index);
        Check(index->strides == std::vector<uint64_t>{dim, 1}, "paged QSA graph descriptor strides");
        std::vector<float> pos(3 * n);
        for (int axis = 0; axis < 3; ++axis)
            for (int t = 0; t < n; ++t) pos[axis * n + t] = begin + t + axis * 11;
        Data keys, pid;
        Tensor(keys, FLOAT32, {n, dim}, {raw.begin() + begin * dim, raw.begin() + (begin+n)*dim}, device);
        Tensor(pid, FLOAT32, {3, n}, pos, device);
        FastllmCudaQwen4AppendPagedIndex(keys, pid, norm, begin, 3, 11, 10, 1e-6f, 10000.f,
                                         tail, positions, *index);
        FastllmCudaQwen4AppendPagedIndex(keys, pid, norm, begin, 3, 11, 10, 1e-6f, 10000.f,
                                         flatTail, flatPositions, *flat);
        flat->Resize({(begin + n) / ratio, dim});
        Qwen4ResizeKVCache(k, begin + n);
    };
    write(key, 0, 11);
    auto *const poolAddress = pool->auxiliaryPages->cudaData;
    auto *const originalTable = key.cudaData;
    std::vector<float> original(2 * dim);
    const size_t base = size_t(key.pageIndex.front()) * (page / ratio) * dim;
    FastllmCudaCopyFromDeviceToHost(original.data(), static_cast<float*>(poolAddress) + base, original.size() * sizeof(float));
    Data fork;
    Qwen4SharePagedCache(key, fork);
    write(fork, 11, 2);
    Check(fork.pageIndex[0] != key.pageIndex[0], "QSA partial page was not detached");
    auto *const forkTable = fork.cudaData;
    write(fork, 13, total - 13);
    Check(index->cudaData == forkTable && key.cudaData == originalTable && pool->auxiliaryPages->cudaData == poolAddress,
          "growing the fork moved a graph-visible address");
    std::vector<float> retained(original.size());
    FastllmCudaCopyFromDeviceToHost(retained.data(), static_cast<float*>(poolAddress) + base, retained.size() * sizeof(float));
    Check(original == retained, "fork overwrote the original QSA prefix");
    Data all;
    Tensor(all, FLOAT32, {total, dim}, raw, device);
    std::vector<float> pages(pool->auxiliaryPages->Count(0));
    FastllmCudaCopyFromDeviceToHost(pages.data(), pool->auxiliaryPages->cudaData, pages.size() * sizeof(float));
    FastllmCudaSyncCurrentThreadStream();
    const auto *mapped = static_cast<const float *>(Qwen4KvMem::HostIndex(*flat));
    Check(mapped != nullptr, "expected a mapped KVMem index");
    for (int axis = 0; axis < 3; ++axis) {
        Data pid, dense;
        std::vector<float> pos(total);
        std::iota(pos.begin(), pos.end(), float(axis * 11));
        Tensor(pid, FLOAT32, {total}, pos, device);
        Check(FastllmCudaQwen4CompressPrefillGroups(all, pid, norm, ratio, 64, 1e-6f, 10000.f, dense),
              "dense QSA reference rejected valid group");
        dense.ToDevice(CPU);
        const float *expected = (const float*)dense.cpuData;
        for (int b = 0; b < total / ratio; ++b) {
            int physical = fork.pageIndex[b / (page/ratio)] * (page/ratio) + b % (page/ratio);
            for (int d = 0; d < dim; ++d) {
                int c = d % 32;
                int a = d >= 64 ? 0 : c % 3 == 1 && c < 33 ? 1 : c % 3 == 2 && c < 30 ? 2 : 0;
                if (a == axis) Check(pages[physical * dim+d] == expected[b * dim+d], "paged M-RoPE QSA differs");
                if (a == axis) Check(mapped[b * dim+d] == expected[b * dim+d], "KVMem M-RoPE QSA differs");
            }
        }
    }
}
void TestTiledSelection(int device) {
    constexpr int chunk = 8192, context = 1 << 20;
    const auto bound = qwen4::QsaPrefillWorkspaceBound(chunk, context, 2048, 4);
    constexpr int64_t scoreBytes = int64_t(qwen4::QsaScoreTileElements) * sizeof(float);
    Check(qwen4::QsaScoreTileRows(chunk, context / 4) == qwen4::QsaScoreTileElements / (context / 4) &&
          bound == qwen4::QsaPrefillWorkspaceBound(chunk, 2 * context, 2048, 4) &&
          bound == scoreBytes + int64_t(chunk) * (512 + 2051) * sizeof(int32_t),
          "long context was charged for all query rows of QSA scores");
    constexpr int longChunk = 32768;
    Check(qwen4::QsaPrefillWorkspaceBound(longChunk, context, 2048, 4, true) ==
          scoreBytes + int64_t(longChunk) * (512 + 2051) * sizeof(int32_t),
          "sharded QSA did not reserve the gathered block IDs for every query row");
    Check(qwen4::QsaPrefillWorkspaceBound(chunk, 2048, 2048, 4) == 0,
          "dense short context was charged for QSA selection");
    constexpr int wideBlocks = qwen4::QsaScoreTileElements + 1;
    Check(qwen4::QsaPrefillWorkspaceBound(1, 4 * wideBlocks, 2048, 4) ==
          int64_t(wideBlocks) * sizeof(float) + (512 + 2051) * sizeof(int32_t),
          "a single score row wider than one tile was underbudgeted");
    constexpr int blocks = 2048, ratio = 4, rows = 1027, dim = 16, budget = 32;
    constexpr int length = blocks * ratio, firstPos = length - rows, width = budget + ratio - 1;
    std::vector<float> keys(blocks * dim), queries(rows * dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = std::sin(i * .071);
    for (size_t i = 0; i < queries.size(); ++i) queries[i] = std::cos(i * .023);
    Data k, q, full;
    Tensor(k, FLOAT32, {blocks, dim}, keys, device);
    Tensor(q, FLOAT16, {rows, dim}, queries, device);
    Allocate(full, INT32, {rows, width}, device);
    Check(FastllmCudaQwen4QSASelect(q, k, full, length, 1, dim, budget, ratio, firstPos),
          "tiled QSA select failed");
    full.ToDevice(CPU);
#ifndef USE_ROCM
    Data selected, expanded;
    Allocate(selected, INT32, {rows, budget / ratio}, device);
    constexpr int split = rows / 3;
    Check(FastllmCudaQwen4QSASelectBlocksRange(q, k, selected, length, 1, dim, budget, ratio, firstPos, split, rows - split) &&
          FastllmCudaQwen4QSASelectBlocksRange(q, k, selected, length, 1, dim, budget, ratio, firstPos, 0, split),
          "QSA failed to fill disjoint query slices");
    Check(FastllmCudaQwen4ExpandSelectedBlocks(selected, length, firstPos, ratio, expanded, nullptr, 0),
          "sharded QSA expansion failed");
    expanded.ToDevice(CPU);
    Check(expanded.dims == full.dims && std::memcmp(expanded.cpuData, full.cpuData, full.GetBytes()) == 0,
          "QSA row sharding changed causal Top-K indices");
#endif
    for (int first : {0, 512}) {
        const int n = first ? rows - first : 512;
        Data input, part;
        Tensor(input, FLOAT16, {n, dim}, {queries.begin() + first * dim, queries.begin() + (first+n)*dim}, device);
        Allocate(part, INT32, {n, width}, device);
        Check(FastllmCudaQwen4QSASelect(input, k, part, length, 1, dim, budget, ratio, firstPos + first),
              "QSA comparison failed");
        part.ToDevice(CPU);
        Check(std::memcmp(full.cpuData + size_t(first) * width * sizeof(int), part.cpuData, part.GetBytes()) == 0,
              "QSA tiles changed selected indices");
    }
}
void TestBatchedPageTableAppend(int device) {
    constexpr int requests = 211;
    auto pool = Pool(FLOAT16, device, requests * 3, 4, 1, 8);
    std::vector<Data> active(requests), snapshots(requests);
    std::vector<void*> tables(requests);
    for (int i = 0; i < requests; ++i) {
        Qwen4AttachPagedCache(*pool, active[i]);
        Qwen4ReservePagedAppend(active[i], 3);
        Qwen4ResizeKVCache(active[i], 3);
        Qwen4SharePagedCache(active[i], snapshots[i]);
        tables[i] = active[i].cudaData;
    }
    {
        Qwen4PageTableBatch updates;
        for (auto &cache : active) Qwen4ReservePagedAppend(cache, 5, &updates);
    }
    for (int i = 0; i < requests; ++i) {
        int updated[2], shared;
        FastllmCudaCopyFromDeviceToHost(updated, active[i].cudaData, sizeof(updated));
        FastllmCudaCopyFromDeviceToHost(&shared, snapshots[i].cudaData, sizeof(shared));
        Check(active[i].cudaData == tables[i], "batched append moved the device page table");
        Check(shared == snapshots[i].pageIndex[0] && updated[0] != shared,
              "batched append overwrote a shared partial page");
        Check(std::equal(updated, updated + 2, active[i].pageIndex.begin()),
              "batched append did not publish the detached and appended pages");
    }
    std::cout << "BATCHED_PAGE_TABLE_PASS device=" << device << '\n';
}
void TestPrefillPageReservation(int device) {
    auto pool = Pool(FLOAT16, device, 16, 128, 1, 128);
    std::vector<std::pair<Data, Data>> layers(3);
    for (int layer : {0, 2}) {
        auto &kv = layers[layer];
        Qwen4AttachPagedCache(*pool, kv.first);
        Qwen4AttachPagedCache(*pool, kv.second);
        Append(kv.first, kv.second, 127, device);
    }
    auto &kv = layers[2];
    Data sharedK, sharedV;
    Qwen4SharePagedCache(kv.first, sharedK);
    Qwen4SharePagedCache(kv.second, sharedV);
    Qwen4ReservePrefillPages(layers, 1, 3, 2);
    Check(layers[0].first.pageIndex.size() == 1 && layers[0].second.pageIndex.size() == 1,
          "prefill reserved pages outside its layer range");
    for (Data *cache : {&kv.first, &kv.second}) {
        int entries[2];
        FastllmCudaCopyFromDeviceToHost(entries, cache->cudaData, sizeof(entries));
        Check(cache->dims[1] == 127 && cache->pageIndex.size() == 2 &&
              std::equal(entries, entries + 2, cache->pageIndex.begin()),
              "prefill failed to publish pages ahead of logical append");
    }
    const auto keys = kv.first.pageIndex, values = kv.second.pageIndex;
    Append(kv.first, kv.second, 2, device);
    Check(kv.first.pageIndex == keys && kv.second.pageIndex == values,
          "layer append replaced pages reserved for the chunk");
    Verify(kv.first, kv.second, device);
    Verify(sharedK, sharedV, device);
}
void TestPagePressure(int device) {
    auto kpool = Pool(FLOAT16, device, 8, 128, 1, 128);
    auto vpool = Pool(FLOAT16, device, 8, 128, 1, 128);
    Data a, av, b, bv, prefixA, prefixAv, prefixB, prefixBv;
    for (auto *x : {&a, &b}) Qwen4AttachPagedCache(*kpool, *x);
    for (auto *x : {&av, &bv}) Qwen4AttachPagedCache(*vpool, *x);
    Append(a, av, 255, device); Append(b, bv, 383, device);
    Qwen4SharePagedCache(a, prefixA); Qwen4SharePagedCache(av, prefixAv);
    Qwen4SharePagedCache(b, prefixB); Qwen4SharePagedCache(bv, prefixBv);
    // Both rows need one private tail. Leave two K pages but only one V page.
    const int heldK = kpool->GetUnusedPageIndex(true);
    const int heldV = vpool->GetUnusedPageIndex(true);
    const int extraV = vpool->GetUnusedPageIndex(true);
    // This append needs both a private tail and a new page. Neither may
    // change when only one page is free.
    bool refused = false;
    try {
        Qwen4ReservePagedAppend(av, 257);
    } catch (const CudaWorkspaceExhausted &) {
        refused = true;
    }
    Check(refused && av.pageIndex == prefixAv.pageIndex && vpool->FreePageCount() == 1,
          "failed eager append modified the shared tail");
    Qwen4PagedAppendBatch pages;
    for (auto *x : {&a, &av, &b, &bv}) pages.Add(*x, 1);
    Check(!pages.TryReserve() && kpool->FreePageCount() == 2 && vpool->FreePageCount() == 1,
          "failed batch retained a partial page reservation");
    Check(a.pageIndex == prefixA.pageIndex && bv.pageIndex == prefixBv.pageIndex,
          "failed batch modified a live page table");
    vpool->ReleasePageIndex(extraV);
    Check(pages.TryReserve(), "recovered batch failed to reserve both rows");
    pages.Commit();
    Append(a, av, 1, device); Append(b, bv, 1, device);
    Verify(a,av,device); Verify(b,bv,device); Verify(prefixA,prefixAv,device); Verify(prefixB,prefixBv,device);
    Check(a.pageIndex.back() != prefixA.pageIndex.back() && b.pageIndex.back() != prefixB.pageIndex.back(),
          "batch overwrote a shared partial page");
    kpool->ReleasePageIndex(heldK); vpool->ReleasePageIndex(heldV);
}
void TestAttention(int device, DataType cacheType) {
    auto kp = Pool(cacheType, device, 8, 128, 2, 128), vp = Pool(cacheType, device, 8, 128, 2, 128);
    Data k, v; Qwen4AttachPagedCache(*kp, k); Qwen4AttachPagedCache(*vp, v);
    Append(k, v, 259, device);
    for (int sequence : {1, 7, 129}) {
        Data query, out, expected, denseK, denseV, qs, ps, pages, last, mask;
        std::vector<float> values(4 * sequence * 128);
        for (int i = 0; i < (int)values.size(); ++i) values[i] = (i % 97 - 48) / 128.0f;
        Tensor(query, FLOAT16, {4, sequence, 128}, values, device);
        GeneratePagedBatchParams(query, {&k}, 1, qs, ps, pages, last, {sequence});
        AttentionPagedBatch(query, k, v, qs, ps, pages, last, out, 2, 1.0f / std::sqrt(128.0f), 1);
        Check(out.dims == std::vector<int>({sequence, 4, 128}), "unexpected paged attention layout");
        PermuteSelf(out, {1, 0, 2});
        Gather(k, v, denseK, denseV, device);
        Attention(query, denseK, denseV, mask, expected, 2, 1.0f / std::sqrt(128.0f), 1);
        Data a, b; ToDataType(out, a, FLOAT32); ToDataType(expected, b, FLOAT32);
        a.ToDevice(DataDevice::CPU); b.ToDevice(DataDevice::CPU);
        Check(a.dims == b.dims, "attention shape mismatch");
        float error = 0;
        for (size_t i = 0; i < a.Count(0); ++i) error = std::max(error, std::abs(((float*)a.cpuData)[i] - ((float*)b.cpuData)[i]));
        Check(error < 0.005f, "paged attention differs from dense causal attention");
        std::cout << "ATTENTION_PASS device=" << device << " tokens=" << sequence << " max_error=" << error << '\n';
    }
}
void TestFused(int device, DataType type) {
    constexpr int heads = 2, qHeads = 4, sequence = 7, previous = 127;
    auto kp = Pool(type, device, 8, 128, heads, 128), vp = Pool(type, device, 8, 128, heads, 128);
    Data k, v, denseK(type), denseV(type);
    Qwen4AttachPagedCache(*kp, k); Qwen4AttachPagedCache(*vp, v);
    Append(k, v, previous, device);
    for (Data *tensor : {&denseK, &denseV}) {
        tensor->ToDevice(DataDevice::CUDA, std::vector<int>{device}, false);
        tensor->Expansion({heads, 1024, 128});
        tensor->Resize({heads, previous, 128});
    }
    Data initialK, initialV; Input(initialK, initialV, type, heads, previous, 0, device);
    Check(FastllmCudaQwen4KVAppend(initialK, initialV, 0, denseK, denseV), "dense fixture append failed");
    Data qg, rawK, rawV, norm, positions, query, gate, expectedQuery, expectedGate;
    std::vector<float> qvalues(sequence * qHeads * 256), values(sequence * heads * 128);
    for (int i = 0; i < (int)qvalues.size(); ++i) qvalues[i] = (i % 67 - 33) / 64.0f;
    for (int i = 0; i < (int)values.size(); ++i) values[i] = (i % 83 - 41) / 64.0f;
    Tensor(qg, type, {1, sequence, qHeads * 256}, qvalues, device);
    Tensor(rawK, type, {1, sequence, heads * 128}, values, device);
    std::reverse(values.begin(), values.end());
    Tensor(rawV, type, {1, sequence, heads * 128}, values, device);
    Tensor(norm, FLOAT32, {128}, std::vector<float>(128, 1.0f), device);
    std::vector<float> pos(sequence); std::iota(pos.begin(), pos.end(), previous);
    Tensor(positions, FLOAT32, {1, sequence}, pos, device);
    Qwen4ReservePagedAppend(k, previous + sequence); Qwen4ReservePagedAppend(v, previous + sequence);
    Check(FastllmCudaQwen4AttentionPrepare(qg, rawK, rawV, norm, norm, positions,
          query, gate, k, v, 128, 64, 0, 0, 1e-6f, 10000.0f, previous), "paged fused prepare failed");
    Check(FastllmCudaQwen4AttentionPrepare(qg, rawK, rawV, norm, norm, positions,
          expectedQuery, expectedGate, denseK, denseV, 128, 64, 0, 0, 1e-6f, 10000.0f, previous),
          "dense fused prepare failed");
    for (Data *tensor : {&k, &v, &denseK, &denseV}) Qwen4ResizeKVCache(*tensor, previous + sequence);
    Equal(query, expectedQuery, "paged fused Q mismatch"); Equal(gate, expectedGate, "paged fused gate mismatch");
    Data a, b, c, d; Gather(k, v, a, b, device); Gather(denseK, denseV, c, d, device);
    Equal(a, c, "paged fused K mismatch"); Equal(b, d, "paged fused V mismatch");
    std::cout << "FUSED_PASS device=" << device << " type=" << type << '\n';
}
void TestRouterCaptureAfterHostRead(int device) {
    Data logits, index, score;
    Allocate(logits, FLOAT32, {1, 256}, device);
    float input[256] = {};
    FastllmCudaCopyFromHostToDevice(logits.cudaData, input, sizeof(input));
    auto route = [&] { FusedSoftmaxSelectExpert(logits, index, score, 8, true); };
    route();
    auto *ids = index.cudaData, *weights = score.cudaData;
    // A host MoE reads both outputs before the next dense segment is captured.
    index.ToDevice(CPU);
    score.ToDevice(CPU);
    void *graph = nullptr, *exec = nullptr;
    Check(FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaGraphBeginCapture(), "router capture start");
    route();
    Check(FastllmCudaGraphEndCapture(&graph) && FastllmCudaGraphInstantiate(graph, &exec), "router capture");
    Check(ids && weights && ids == index.cudaData && weights == score.cudaData, "router buffers moved");
    for (int expert : {17, 213}) {
        input[expert] = 12.f;
        FastllmCudaCopyFromHostToDevice(logits.cudaData, input, sizeof(input));
        Check(FastllmCudaGraphLaunch(exec), "router graph replay failed");
        FastllmCudaSyncCurrentThreadStream();
        int first;
        float weight;
        FastllmCudaCopyFromDeviceToHost(&first, ids, sizeof(first));
        FastllmCudaCopyFromDeviceToHost(&weight, weights, sizeof(weight));
        Check(first == expert && weight > .99f, "router graph reused stale outputs");
        input[expert] = 0.f;
    }
    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);
}
void TestGraph(int device, DataType type) {
    auto kp = Pool(type, device, 8, 128, 2, 128), vp = Pool(type, device, 8, 128, 2, 128);
    Data k, v; Qwen4AttachPagedCache(*kp, k); Qwen4AttachPagedCache(*vp, v);
    Append(k, v, 127, device);
    Data inK, inV, meta, indices, outK, outV;
    Input(inK, inV, FLOAT16, 2, 1, 127, device);
    Indices(meta, {127}, 1, device); Indices(indices, {0, 126, 127}, 1, device);
    Allocate(outK, FLOAT16, {2, 3, 128}, device); Allocate(outV, FLOAT16, outK.dims, device);
    Qwen4ReservePagedAppend(k, 128); Qwen4ReservePagedAppend(v, 128);
    Check(FastllmCudaGraphPrepareCaptureDevice(), "graph prepare failed");
    Check(FastllmCudaGraphBeginCapture(), "graph begin failed");
    Check(FastllmCudaQwen4KVAppendGraph(inK, inV, (int32_t*)meta.cudaData, k, v), "graph append failed");
    Check(FastllmCudaQwen4GatherKVGraph(k, v, indices, (int32_t*)meta.cudaData, outK, outV), "graph gather failed");
    void *graph = nullptr, *exec = nullptr;
    Check(FastllmCudaGraphEndCapture(&graph), "graph end failed");
    Check(FastllmCudaGraphInstantiate(graph, &exec), "graph instantiate failed");
    void *table = k.cudaData;
    for (int previous : {127, 128, 129}) {
        Qwen4ReservePagedAppend(k, previous + 1); Qwen4ReservePagedAppend(v, previous + 1);
        Data nextK, nextV; Input(nextK, nextV, FLOAT16, 2, 1, previous, device);
        FastllmCudaCopyFromDeviceToDevice(inK.cudaData, nextK.cudaData, nextK.GetBytes());
        FastllmCudaCopyFromDeviceToDevice(inV.cudaData, nextV.cudaData, nextV.GetBytes());
        FastllmCudaCopyFromHostToDevice(meta.cudaData, &previous, sizeof(previous));
        Check(FastllmCudaGraphLaunch(exec), "graph replay failed");
        FastllmCudaSyncCurrentThreadStream();
        Qwen4ResizeKVCache(k, previous + 1); Qwen4ResizeKVCache(v, previous + 1);
        Verify(k, v, device);
        Check(k.cudaData == table, "graph page table address changed");
    }
    FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
    std::cout << "GRAPH_PASS device=" << device << '\n';
}
void TestSlots(int device) {
    auto pool = Pool(FLOAT32, device, 2, 1, 2, 128);
    pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE;
    Data a, b, restored;
    const std::vector<int> dims{1, 2, 128};
    Qwen4AttachLinearSlot(*pool, a, dims, false); Qwen4AttachLinearSlot(*pool, b, dims, false);
    Check(a.cudaData != b.cudaData && pool->FreePageCount() == 0, "linear slots overlap");
    a.Allocate(3.0f); b.Allocate(7.0f);
    Data snapshot; snapshot.CopyFrom(a);
    void *pointer = a.cudaData;
    Qwen4ReleasePagedReference(a); a.FreeSpace();
    Qwen4AttachLinearSlot(*pool, restored, dims, false);
    Check(restored.cudaData == pointer, "linear slot not recycled");
    Data zeros; Tensor(zeros, FLOAT32, dims, std::vector<float>(256, 0), device);
    Equal(restored, zeros, "recycled linear slot not zeroed");
    Qwen4CopyLinearState(snapshot, restored);
    Equal(restored, snapshot, "linear state restore failed");
    Check(restored.cudaData == pointer, "linear restore detached slot");
    std::cout << "SLOTS_PASS device=" << device << '\n';
}
}
namespace fastllm {
struct Qwen4PrefixCacheTestAccess {
    static void TestPrefillConvInput(int device) {
        constexpr int width = 64;
        Data weight;
        std::vector<float> taps(width * 4);
        for (size_t i = 0; i < taps.size(); ++i) taps[i] = (int(i % 7) - 3) * 0.125f;
        Tensor(weight, FLOAT32, {width, 1, 4}, taps, device);
        for (DataType type : {FLOAT16, BFLOAT16}) {
            Data oldState(FLOAT32), newState(FLOAT32);
            for (int rows : {129, 3}) {
                Data compact, wide, actual, reference;
                std::vector<float> values(rows * width);
                for (size_t i = 0; i < values.size(); ++i) values[i] = (int(i % 71) - 35) / 23.0f;
                Tensor(compact, type, {1, rows, width}, values, device);
                ToDataType(compact, wide, FLOAT32);
                CausalDepthwiseConv1DPrefill(wide, weight, oldState, 4, true, reference, FLOAT32);
                CausalDepthwiseConv1DPrefill(compact, weight, newState, 4, true, actual, FLOAT32);
                // Fused SiLU can preserve a negative zero. Compare FP32 values exactly.
                reference.ToDevice(CPU);
                actual.ToDevice(CPU);
                const auto *expected = reinterpret_cast<const float *>(reference.cpuData);
                Check(actual.dataType == FLOAT32 && reference.dataType == FLOAT32 && actual.dims == reference.dims &&
                      std::equal(expected, expected + reference.Count(0), reinterpret_cast<const float *>(actual.cpuData)),
                      "GDN compact input changed convolution");
                Equal(oldState, newState, "GDN compact input changed next state");
            }
        }
    }

    static void TestTiledPLE(int device) {
        Qwen4ExpModel model;
        model.executionMode = ExecutionMode::Gpu;
        model.embed_dim = 32; model.hcCount = 4; model.pleLayer = 1;
        model.pleConvKernel = 4; model.ngramSize = 3;
        const int width = model.hcCount * model.embed_dim;
        const std::string prefix = model.languagePrefix + "layers.1.ple.";
        auto put = [&](const std::string &name, const std::vector<int> &dims, int pattern) {
            size_t n = 1;
            for (int d : dims) n *= d;
            std::vector<float> values(n);
            for (size_t i = 0; i < n; ++i) values[i] = pattern ? (int(i % 13) - 6) * 0.0625f : 1.0f;
            Tensor(model.weight[prefix + name], FLOAT32, dims, values, device);
        };
        put("key_proj.weight", {width, 32}, 1);
        put("value_proj.weight", {32, 32}, 1);
        for (const char *name : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"})
            put(name, {width}, 0);
        put("conv1d.weight", {width, 1, 4}, 1);
        Qwen4ExpModel::RequestState full, tiled;
        for (int rows : {1027, 5}) {
            Data embedding, hidden, reference, result, normalized;
            std::vector<float> input(rows * width);
            for (size_t i = 0; i < input.size(); ++i) input[i] = (int(i % 17) - 8) * 0.125f;
            Tensor(hidden, FLOAT32, {1, rows, width}, input, device);
            input.resize(rows * 32);
            Tensor(embedding, FLOAT32, {1, rows, 32}, input, device);
            model.RunPLEProjection(embedding, hidden, full, reference, &normalized);
            model.RunPLEProjection(embedding, hidden, tiled, result, nullptr);
            Equal(reference, result, "tiled PLE output differs");
            Equal(*full.pleConvHistoryTensors[full.pleConvHistoryIndex],
                  *tiled.pleConvHistoryTensors[tiled.pleConvHistoryIndex], "tiled PLE history differs");
        }
        std::cout << "TILED_PLE_PASS device=" << device << '\n';
    }

    static void TestPrefillMirrorReservation(int device) {
        constexpr int width = 8;
        for (int prompt : {512, 4093, 4096, 8192, 32768}) {
            for (int output : {1, 512, 0, 1000000}) {
                Qwen4ExpModel::QsaHostMirrorTransfer mirror;
                mirror.ReserveForPrefill(prompt, output, width);
                const int extra = output > 0 ? std::min(output - 1, 8192) : 8192;
                Check(mirror.rowCapacity >= prompt + extra &&
                      mirror.rowCapacity < prompt + extra + 4096,
                      "QSA prefill reservation is missing or unbounded");
                if (prompt == 512 && output == 512)
                    Check(mirror.rowCapacity == 4096, "short request over-reserved pinned history");
                auto *rawStorage = mirror.rawStorage;
                auto *positionStorage = mirror.positionStorage;
                std::vector<float> keys((size_t)prompt * width), positions(prompt);
                std::iota(keys.begin(), keys.end(), 0.0f);
                std::iota(positions.begin(), positions.end(), 0.0f);
                mirror.Prepare(keys, positions, prompt, width);
                // Cross the old 4K/32K boundary with real asynchronous copies.
                const int count = std::min(extra, 508);
                if (count > 0) {
                    std::vector<float> newKeys((size_t)count * width), newPositions(count);
                    std::iota(newKeys.begin(), newKeys.end(), (float)keys.size());
                    std::iota(newPositions.begin(), newPositions.end(), (float)prompt);
                    Data key, position;
                    Tensor(key, FLOAT32, {count, width}, newKeys, device);
                    Tensor(position, FLOAT32, {count}, newPositions, device);
                    mirror.Queue(key, position, prompt, count, width);
                    keys.insert(keys.end(), newKeys.begin(), newKeys.end());
                    positions.insert(positions.end(), newPositions.begin(), newPositions.end());
                    std::vector<float> actualKeys, actualPositions;
                    mirror.Materialize(actualKeys, actualPositions);
                    Check(actualKeys == keys && actualPositions == positions,
                          "reserved QSA append changed history values");
                }
                Check(mirror.rawStorage == rawStorage && mirror.positionStorage == positionStorage,
                      "decode reallocated a reserved QSA mirror");
                mirror.Rollback(prompt);
                std::vector<float> restoredKeys, restoredPositions;
                mirror.Materialize(restoredKeys, restoredPositions);
                keys.resize((size_t)prompt * width); positions.resize(prompt);
                Check(restoredKeys == keys && restoredPositions == positions,
                      "QSA rollback changed reserved history");
            }
        }
        std::cout << "PREFILL_MIRROR_RESERVATION_PASS device=" << device << '\n';
    }

    static void TestWarmupMirrors(int device) {
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.maxBatch = 2;
        model.max_positions = model.tokensLimit = 1024;
        model.kvCacheLimit = 0;
        model.dataType = FLOAT32;
        model.indexerHeads = model.indexerKvHeads = 1;
        model.indexerHeadDim = 128;
        model.indexerCompressRatio = 4;
        const std::string prefix = "model.language_model.layers.0.self_attn.";
        Tensor(model.weight[prefix + "indexer.index_qk_proj.weight"],
               FLOAT32, {256, 4}, std::vector<float>(256 * 4, 0.25f), device);
        for (const auto *name : {"q_layernorm.weight", "k_layernorm.weight"}) {
            Tensor(model.weight[prefix + "indexer." + name], FLOAT32,
                   {128}, std::vector<float>(128, 1.0f), device);
        }
        model.qsaKeyNormValues[0].assign(128, 1.0f);
        auto append = [&](Qwen4ExpModel::RequestState &state, int previous,
                          int count, float value) {
            Data input, positions, mask, indices;
            std::vector<float> pos(count);
            std::iota(pos.begin(), pos.end(), (float)previous);
            Tensor(input, FLOAT32, {1, count, 4}, std::vector<float>(count * 4, value), device);
            Tensor(positions, FLOAT32, {1, count}, pos, device);
            model.BuildQSAMask(0, prefix, input, Data(), positions, previous,
                               true, state, mask, indices);
        };
        auto checkHistory = [&](Qwen4ExpModel::RequestState &state,
                                const std::vector<float> &values) {
            model.MaterializeQsaHostHistory(0, (int)values.size(), state);
            const auto &keys = state.indexerRawKeys.at(0);
            const auto &positions = state.indexerPositions.at(0);
            Check(keys.size() == values.size() * 128 && positions.size() == values.size(),
                  "reused QSA mirror retained warmup history length");
            for (size_t row = 0; row < values.size(); ++row) {
                Check(positions[row] == (float)row, "reused QSA positions differ");
                for (int column = 0; column < 128; ++column)
                    Check(keys[row * 128 + column] == values[row],
                          "QSA mirror contains another request's history");
            }
        };
        std::vector<std::pair<Data, Data>> warmup(1);
        Input(warmup[0].first, warmup[0].second, FLOAT16, 1, 8, 0, device);
        auto &warmupState = model.requestStates[&warmup[0].first];
        append(warmupState, 0, 8, 99.0f);
        std::weak_ptr<Qwen4ExpModel::QsaHostMirrorTransfer> warmed =
            warmupState.indexerHostMirrorTransfers.at(0);
        model.ReserveServingCache(warmup);
        Check(warmup.empty() && !warmed.expired(), "warmup QSA allocation was released");
        Check(model.servingCache->qsaHostMirrors.size() == 1,
              "startup retained more than one QSA mirror per layer");
        {
            Qwen4ExpModel::RequestState first, peer;
            append(first, 0, 7, 3.0f);
            Check(first.indexerHostMirrorTransfers.at(0) == warmed.lock(),
                  "first request did not consume warmup QSA storage");
            Check(model.servingCache->qsaHostMirrors.empty(), "startup kept an extra QSA owner");
            append(peer, 0, 8, 7.0f);
            Check(first.indexerHostMirrorTransfers.at(0) != peer.indexerHostMirrorTransfers.at(0),
                  "active requests share a mutable QSA mirror");
            checkHistory(first, std::vector<float>(7, 3.0f));
            checkHistory(peer, std::vector<float>(8, 7.0f));
            append(first, 7, 1, 5.0f);
            std::vector<float> expected(8, 3.0f); expected.back() = 5.0f;
            checkHistory(first, expected);
            checkHistory(peer, std::vector<float>(8, 7.0f));
        }
        Check(warmed.expired(), "unpooled warmup owner outlived its request");
        Data k1, k2, k3;
        auto &first = model.requestStates[&k1];
        auto &peer = model.requestStates[&k2];
        append(first, 0, 8, 3.f);
        append(peer, 0, 8, 7.f);
        std::weak_ptr<Qwen4ExpModel::QsaHostMirrorTransfer> old = first.indexerHostMirrorTransfers.at(0);
        model.RecycleQsaHostMirrors(&k1);
        model.RecycleQsaHostMirrors(&k2);
        model.requestStates.erase(&k1);
        model.requestStates.erase(&k2);
        Check(model.servingCache->qsaHostMirrors.size() == 1, "spare QSA ownership is unbounded");
        auto &next = model.requestStates[&k3];
        append(next, 0, 6, 11.f);
        Check(next.indexerHostMirrorTransfers.at(0) == old.lock(), "returned QSA mirror was not reused");
        checkHistory(next, std::vector<float>(6, 11.f));
        auto &mirror = next.indexerHostMirrorTransfers.at(0);
        mirror->ReserveForPrefill(16384, 1, 128);
        model.RecycleQsaHostMirrors(&k3);
        Check(model.servingCache->qsaHostMirrors.empty(), "oversized mirror retained");
        std::cout << "WARMUP_MIRRORS_PASS device=" << device << '\n';
    }

    static void TestTightAutoCapacity(int device) {
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.maxBatch = 1;
        model.max_positions = 1 << 20;
        model.indexerBudget = 2048;
        model.indexerCompressRatio = 4;
        model.SetChunkedPrefillSize(8192);
        std::vector<std::pair<Data, Data>> warmup(1);
        Input(warmup[0].first, warmup[0].second, FLOAT16, 1, 1, 0, device);

        // Simulate a small KV budget without allocating filler on the GPU.
        // 2048 dense tokens fit. The next token needs >16 MiB of QSA output.
        const auto free = FastllmCudaGetFreeSizes().at(device);
        const auto total = FastllmCudaGetTotalSizes().at(device);
        struct RestoreRatio {
            float old = GetGpuMemRatio();
            ~RestoreRatio() { SetGpuMemRatio(old); }
        } restore;
        SetGpuMemRatio(1.0 - double(free - (10LL << 20)) / total);
        model.ReserveServingCache(warmup);
        Check(model.tokensLimit == 2048, "long-context QSA scratch displaced a valid short KV pool");
    }

    static void TestPagedAdmission(int device) {
        const int page = GetPageLen();
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.maxBatch = 2;
        model.max_positions = 2 * page;
        model.tokensLimit = 2 * (page + 1);
        model.kvCacheLimit = 0;
        std::vector<std::pair<Data, Data>> warmup(1);
        Input(warmup[0].first, warmup[0].second, FLOAT16, 1, 1, 0, device);
        model.ReserveServingCache(warmup);

        ResponseContext first, second;
        first.inputTokens = second.inputTokens = page;
        first.generationConfig.output_token_limit = second.generationConfig.output_token_limit = 2;
        Check(model.TryAdmitResponseContext(&first), "first paged request was rejected");
        Check(model.CanAdmitResponseContext(&second), "second request requires its own partial page");
        ++second.generationConfig.output_token_limit;
        Check(!model.CanAdmitResponseContext(&second), "page padding increased the logical token budget");

        model.executionMode = ExecutionMode::Gpu;
        model.max_positions = 1 << 20;
        first.inputTokens = second.inputTokens = 1;
        first.generationConfig.output_token_limit = second.generationConfig.output_token_limit = -1;
        second.prefixImages.resize(1);
        Check(!model.CanAdmitResponseContext(&second), "image keys alone cannot reconstruct the prompt");
        second.multimodalInput["image_frames"].push_back(new Data());
        Check(model.CanAdmitResponseContext(&second), "retained image frames did not receive replay credit");
        delete second.multimodalInput["image_frames"].front();
        second.multimodalInput.clear();
        second.prefixImages.clear();
        second.generationConfig.output_token_limit = 4096;
        Check(model.CanAdmitResponseContext(&second), "a long output allowance blocked a short text prompt");
        second.generationConfig.output_token_limit = -1;
        Check(model.TryAdmitResponseContext(&second), "unbounded requests reserved the whole pool at admission");
        first.allTokens.resize(page + 1);
        second.allTokens.resize(page + 1);
        Check(model.HasKVForNextStep(), "a fitting decode step was retracted");
        second.allTokens.push_back(1);
        Check(!model.HasKVForNextStep(), "decode growth crossed the aggregate token limit");
    }

    static void TestPeerPressure() {
        Qwen4ExpModel::ThreadTpState tp;
        tp.devices = {0, 1};
        tp.hybrid.hostMoeLayers = {false};
        tp.votes.resize(2);
        auto attempt = [&](int rank) {
            FastllmCudaSetDevice(rank);
            Qwen4ExpModel model;
            model.threadTpOwner = &tp;
            model.threadTpRank = rank;
            model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
            auto pool = Pool(FLOAT16, rank, 2, 128, 1, 128);
            Data kv;
            Qwen4AttachPagedCache(*pool, kv);
            Qwen4ReservePagedAppend(kv, 128);
            Qwen4ResizeKVCache(kv, 128);
            const auto before = kv.pageIndex;
            const int pinned = rank ? pool->GetUnusedPageIndex(true) : -1;
            bool refused = false;
            try {
                Qwen4PagedAppendBatch pages;
                pages.Add(kv, 1);
                model.CommitServingPages(pages);
            } catch (const CudaWorkspaceExhausted &) {
                refused = true;
            }
            Check(model.ThreadTpAllTrue(refused && before == kv.pageIndex && pool->FreePageCount() == (rank ? 0 : 1)),
                  "peer shortage published pages or leaked a grant on the ready rank");
            if (pinned >= 0) pool->ReleasePageIndex(pinned);
            Qwen4PagedAppendBatch retry;
            retry.Add(kv, 1);
            model.CommitServingPages(retry);
            Check(kv.pageIndex.size() == 2 && kv.dims[1] == 128, "peer retry did not publish pages");
        };
        auto peer = std::async(std::launch::async, attempt, 1);
        attempt(0);
        peer.get();
    }

    static void TestTpMtpBudget() {
        using TP = Qwen4ExpModel::ThreadTpState;
        constexpr int vocab = 248320, slots = 4, drafts = 7;
        constexpr int64_t rows = slots * (drafts + 1);
        const int64_t local = rows * (vocab / 2) * sizeof(float);
        const int64_t gathered = rows * vocab * sizeof(float);
        const int64_t proposed = slots * drafts * vocab * sizeof(float);
        Check(TP::MtpLogitBytes(vocab, 2, 0, slots, drafts) == local + 9 * gathered + proposed,
              "TP sampler budget missed retained verifier shapes or proposals");
        Check(TP::MtpLogitBytes(vocab, 2, 1, slots, drafts) == local &&
              TP::MtpLogitBytes(vocab + 1, 2, 1, slots, drafts) == local + rows * sizeof(float),
              "TP peer must only budget its aligned vocabulary shard");
        Check(TP::MtpLogitBytes(vocab, 2, 0, slots, 0) == 0, "charged inactive MTP verifier");
    }

    static void TestTieredMtpSlots(int device, bool graphs) {
#if !defined(USE_ROCM)
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.maxBatch = 4;
        model.dataType = FLOAT16;
        model.executionMode = ExecutionMode::Gpu;
        model.max_positions = model.tokensLimit = model.kvMemConfig.maxTokens = 4096;
        model.kvMemConfig.enabled = true;
        model.kvMemConfig.residentTokens = 128;
        model.indexerHeadDim = model.head_dim = 128;
        model.indexerCompressRatio = 4;
        model.indexerKvHeads = 1;
        std::vector<std::pair<Data, Data>> warmup(1);
        Input(warmup[0].first, warmup[0].second, FLOAT16, 1, 8, 0, device);
        auto &mtp = model.requestStates[&warmup[0].first].mtpState;
        mtp = std::make_shared<Qwen4ExpModel::MtpRuntimeState>();
        Input(mtp->key, mtp->value, FLOAT16, 1, 1, 0, device);
        const bool previous = GetFastllmEnv().cudaGraph;
        SetCudaGraph(graphs);
        model.ReserveServingCache(warmup);
        SetCudaGraph(previous);
        Check(model.servingCache && model.servingCache->requestOwners.size() == 4,
              "KVMem failed to reserve concurrent slots");
        Check(model.UsesNativeMtpServingGraphs() == graphs &&
              model.servingCache->nativeMtpVerifiers.size() == (graphs ? 4u : 0u),
              "KVMem must bind one native MTP verifier per active lane with graphs enabled");
#endif
    }
    static void TestTieredPromptRewrite() {
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        model.kvMemConfig.enabled = true;
        const int chunk = model.kvMemConfig.prefillTokens = 4 * GetPageLen();
        std::vector<std::pair<Data, Data>> kv(1);
        Qwen4ExpModel::RequestState state;
        state.causalServingCache = true;
        for (int turn : {1, 2}) {
            const int prompt = 4 * turn * chunk + 10, anchor = prompt - chunk - 10;
            auto due = [&](int n) {
                state.processedTokens.resize(n, 11);
                kv.front().first.Resize({1, n, 1});
                kv.front().second.Resize({1, n, 1});
                int length = 0;
                return model.ShouldRecordPrefixSnapshot(kv, state, length, prompt, false);
            };
            model.maxBatch = 2;
            Check(!due(anchor), "shared lanes would duplicate KV for an intermediate checkpoint");
            model.maxBatch = 1;
            Check(!due(anchor - chunk) && due(anchor) && !due(anchor + chunk),
                  "wrong checkpoint for a rewritten chat tail");
            // Exercise eviction across two turns without allocating the KV planes.
            for (int n : {anchor, prompt - 1, prompt + 16}) {
                auto s = std::make_shared<Qwen4ExpModel::PrefixSnapshot>();
                s->requestId = turn;
                s->cachedLen = n;
                s->tokens.resize(n, 11);
                model.OfferPrefixSnapshotLocked({s, "session", n == prompt - 1, false, {}});
            }
            std::vector<int> tokens(prompt + 32, 11);
            auto match = [&] { return model.FindPrefixSnapshotLocked(tokens, tokens.size(), -1); };
            Check(model.prefixSnapshots.size() == 3 && match() && match()->cachedLen == prompt + 16,
                  "lost the output checkpoint");
            tokens[prompt - 1] = 22;
            Check(match() && match()->cachedLen == prompt - 1, "lost the exact prompt checkpoint");
            tokens[prompt - 7] = 33;
            Check(match() && match()->cachedLen == anchor, "lost the checkpoint before the template tail");
            tokens[anchor - 1] = 44;
            Check(!match(), "accepted a mismatch inside the checkpoint");
        }
    }

    static void TestTieredPrefix(int device, DataType type, int batch, bool image, bool direct = false,
                                 bool exclusive = false) {
        Qwen4ExpModel model;
        model.block_cnt = 1;
        model.linearLayers = {false};
        model.maxBatch = batch;
        model.kvCacheDataType = type;
        model.head_dim = model.indexerHeadDim = 128;
        if (direct) {
            model.executionMode = ExecutionMode::Gpu;
            model.rotary_dim = 64;
        }
        model.indexerKvHeads = 1;
        model.indexerCompressRatio = 4;
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        auto &cfg = model.kvMemConfig;
        cfg.enabled = true;
        cfg.maxTokens = 65536;
        cfg.residentTokens = 4;
        if (image) {
            model.executionMode = batch == 1 ? ExecutionMode::Hybrid : ExecutionMode::Gpu;
            Check(model.MultimodalRequestError() != nullptr, "KVMem allowed a text-only model");
            model.visionDepth = 1;
            Check(model.MultimodalRequestError() == nullptr, "KVMem rejected a vision model");
            model.indexerCompressRatio = 8;
            Check(model.MultimodalRequestError() != nullptr, "KVMem accepted unsupported visual index geometry");
            model.indexerCompressRatio = 4;
        }
        Check(model.SupportsKvMemPrefixCache() && !model.SupportsSharedPagedKVPool() &&
              model.DeferHistoryCacheRestore(), "tiered prefix must stay request-local until admission");

        constexpr int rows = 12, width = 128;
        auto backing = std::make_shared<Qwen4KvMem>(cfg, type, 1, width, device);
        std::vector<std::pair<Data, Data>> original(1), target(1);
        auto &kv = original.front();
        backing->Attach(kv.first, kv.second, backing);
        const size_t bytes = GetDataBytes(type, rows, width);
        std::memset(backing->hostKey, 17, bytes);
        std::memset(backing->hostValue, 43, bytes);
        Check(backing->StagePrefix(backing->deviceKey, backing->deviceValue, cfg.residentTokens),
              "tiered prefix staging failed");
        Qwen4ResizeKVCache(kv.first, rows);
        Qwen4ResizeKVCache(kv.second, rows);

        Qwen4ExpModel::RequestState state;
        state.causalServingCache = true;
        state.processedTokens.resize(rows, 11);
        auto &idx = state.indexerBlockKeyTensors[0];
        idx = Qwen4KvMem::CreateIndex(device, rows / 4, width);
        idx->Resize({rows / 4, width});
        std::vector<float> index(rows / 4 * width, 17.f), raw(rows * width, 3.f), pos(rows, 4.f);
        std::memcpy(Qwen4KvMem::HostIndex(*idx), index.data(), idx->GetBytes());
        if (image) {
            state.hasMultimodalInput = true;
            state.mediaEnd = 8;
            state.prefixImages.push_back({2, {42}});
        } else if (!direct) {
            // Speculation can have materialized a group past the committed boundary.
            auto extended = raw, extendedPos = pos;
            extended.resize((rows + 4) * width, 5.f);
            extendedPos.resize(rows + 4, 6.f);
            model.GetQsaHostMirror(state, 0)->Prepare(extended, extendedPos, rows + 4, width);
        }
        if (exclusive) {
            Check(model.KvMemPrefixCapacity(4608) == 4608, "rounded a shared KV reservation");
            model.servingCache->kvPrefixOwners.resize(batch);
            Check(model.KvMemPrefixCapacity(4608) >= 6800 && model.KvMemPrefixCapacity(4608) <= cfg.maxTokens,
                  "first short turn left no headroom for a cached continuation");
            Check(model.ClaimKvMemPrefixLane(&kv.first, nullptr), "failed to take cold lane");
        }
        model.MaybeRecordPrefixSnapshot(original, state, rows + 1);
        Check(model.prefixSnapshots.size() == 1, "missing tiered checkpoint");
        auto snapshot = model.prefixSnapshots.front();
        Check(snapshot->tiered && snapshot->layers.front().first.dims.empty(),
              "tiered checkpoint tried to copy a dense tensor");
        if (exclusive) {
            auto *key = &target.front().first;
            Check(!model.ClaimKvMemPrefixLane(key, snapshot), "rewound a still active KV lane");
            model.ReleaseKvMemPrefixLane(&kv.first, false);
            Check(model.ClaimKvMemPrefixLane(key, snapshot), "failed to claim idle KV lane");
            Check(!model.ClaimKvMemPrefixLane(&kv.first, snapshot), "concurrent fork reused a writable KV lane");
            Check(model.ClaimKvMemPrefixLane(&kv.first, nullptr), "sibling did not get a private KV lane");
        } else if (batch > 1) {
            std::memset(backing->hostKey, 0, bytes);
            std::memset(backing->hostValue, 0, bytes);
            std::memset(Qwen4KvMem::HostIndex(*idx), 0, idx->GetBytes());
            if (!image && !direct) state.indexerHostMirrorTransfers.at(0)->Rollback(0);
        }
        const float savedRatio = GetGpuMemRatio();
        std::weak_ptr<Data> oldIndex = idx;
        if (batch == 1) {
            // Simulate a tight GPU during growth without allocating filler.
            idx.reset();
            SetGpuMemRatio(0.f);
        }
        if (image) {
            Check(!model.RestorePrefixSnapshot(target, GenerationConfig(), snapshot, 32769, false, false),
                  "text request restored an image prefix");
        }
        Check(model.RestorePrefixSnapshot(target, GenerationConfig(), snapshot, 32769, false, image),
              "failed to restore tiered prefix across index growth");
        SetGpuMemRatio(savedRatio);
        auto *copy = Qwen4GetKvMem(target.front().first);
        Check(copy && (copy == backing.get()) == (batch == 1 || exclusive) &&
              copy == Qwen4GetKvMem(target.front().second), "incorrect writable tier ownership");
        auto filled = [](void *p, size_t n, uint8_t value) {
            auto *b = static_cast<uint8_t *>(p);
            return std::all_of(b, b + n, [value](uint8_t v) { return v == value; });
        };
        Check(filled(copy->hostKey, bytes, 17) && filled(copy->hostValue, bytes, 43),
              "restoring the prefix lost packed host rows");
        std::vector<uint8_t> hot(GetDataBytes(type, cfg.residentTokens, width));
        FastllmCudaCopyFromDeviceToHost(hot.data(), copy->deviceValue, hot.size());
        Check(filled(hot.data(), hot.size(), 43), "restored resident pages differ from host rows");
        auto &restored = model.requestStates.at(&target.front().first);
        auto &blocks = *restored.indexerBlockKeyTensors.at(0);
        std::vector<float> saved(index.size()), keys, positions;
        if (void *host = Qwen4KvMem::HostIndex(blocks)) std::memcpy(saved.data(), host, blocks.GetBytes());
        else FastllmCudaCopyFromDeviceToHost(saved.data(), blocks.cudaData, blocks.GetBytes());
        Check(saved == index, "tiered QSA checkpoint changed");
        if (image) {
            auto swapped = state.prefixImages;
            ++swapped.front().second.front();
            Check(restored.UsesMediaPositions() && snapshot->MatchesPrefix(state.processedTokens, state.prefixImages) &&
                  !snapshot->MatchesPrefix(state.processedTokens, swapped) &&
                  !snapshot->MatchesPrefix(state.processedTokens, {}), "tiered image prefix identity lost");
        } else if (direct) {
            Check(restored.indexerHostMirrorTransfers.empty(), "causal restore duplicated raw index history");
        } else {
            restored.indexerHostMirrorTransfers.at(0)->Materialize(keys, positions);
            Check(keys == raw && positions == pos, "tiered raw QSA checkpoint changed");
        }
        if (batch == 1) {
            Check(oldIndex.expired() && Qwen4KvMem::HostIndex(blocks), "expanded index still owns its old storage");
            std::weak_ptr<Data> mapped = restored.indexerBlockKeyTensors.at(0);
            model.requestStates.erase(&target.front().first);
            std::vector<std::pair<Data, Data>> hotTurn(1);
            Check(model.RestorePrefixSnapshot(hotTurn, GenerationConfig(), snapshot, 32769, false, image),
                  "failed to restore after mapped growth");
            auto &promoted = *model.requestStates.at(&hotTurn.front().first).indexerBlockKeyTensors.at(0);
            Check(mapped.expired() && !Qwen4KvMem::HostIndex(promoted), "same-capacity index did not return to GPU");
            FastllmCudaCopyFromDeviceToHost(saved.data(), promoted.cudaData, promoted.GetBytes());
            Check(saved == index, "promoting an index changed compressed keys");
            // A rewind may keep every address but change which rank selects
            // the QSA rows. A captured broadcast must not survive that change.
            Qwen4ExpModel::ThreadTpState tp;
            model.threadTpOwner = &tp;
            model.threadTpRank = 0;
            tp.replicatedIndexTokens = Qwen4KvMem::deviceIndexTokens;
            auto signature = [&](int reservation) {
                auto &state = model.requestStates.at(&hotTurn.front().first);
                state.kvMemTokens = reservation;
                std::vector<uint64_t> sig;
                auto &kv = hotTurn.front();
                Check(model.PrepareFullAttentionGraphStorage(0, kv.first, kv.second, state,
                      8, device, nullptr, sig), "tiered graph storage unavailable");
                return sig;
            };
            auto local = signature(32769);
            tp.indexOwners = {1};
            auto receive = signature(32769);
            Check(local != receive && receive == signature(32769) && local == signature(32768),
                  "graph signature failed to distinguish local selection from receive");
            tp.indexOwners[0] = 0;
            auto send = signature(32769);
            Check(send != receive && send != local, "graph signature missed broadcast root");
            model.threadTpOwner = nullptr;
            model.threadTpRank = -1;
            model.requestStates.erase(&hotTurn.front().first);
        }
        model.RetireKvMemSuffix(rows - 1);
        Check(model.prefixSnapshots.empty() == (batch == 1), "incorrect suffix invalidation on rewind");
        if (exclusive) {
            // A full set of prompt records must not block the new output
            // boundary when an older turn on this very lane can be retired.
            using Record = Qwen4ExpModel::PrefixSnapshot;
            snapshot->priority = Record::Priority::LatestPrompt;
            auto next = std::make_shared<Record>();
            next->tiered = snapshot->tiered;
            next->requestId = snapshot->requestId + 1;
            next->cachedLen = rows + 4;
            for (int i = 1; i < 2 * batch; ++i) {
                auto other = std::make_shared<Record>();
                other->priority = Record::Priority::LatestPrompt;
                model.prefixSnapshots.push_back(other);
            }
            restored.borrowedPrefixSnapshot.reset(); // first append has detached the borrowed state
            snapshot.reset();
            model.OfferPrefixSnapshotLocked({next, {}, false, false, {}});
            Check(model.prefixSnapshots.size() == 2 * batch && model.prefixSnapshots.back() == next,
                  "previous turn displaced the latest output boundary");
            model.prefixSnapshots.erase(model.prefixSnapshots.begin(), model.prefixSnapshots.end() - 1);
            model.ReleaseKvMemPrefixLane(&target.front().first, true);
            Check(model.prefixSnapshots.empty() && !model.ClaimKvMemPrefixLane(&target.front().first, next),
                  "cancelled KV lane remained visible");
        } else if (batch > 1) {
            std::memset(copy->hostValue, 0, bytes);
            std::vector<std::pair<Data, Data>> other(1);
            Check(model.RestorePrefixSnapshot(other, GenerationConfig(), snapshot, rows, false, image),
                  "failed to fork a second request");
            auto *fork = Qwen4GetKvMem(other.front().first);
            Check(fork && fork != copy && filled(fork->hostValue, bytes, 43),
                  "sibling request inherited writes to a private KV cache");
        }
    }

    static void TestPools(int device) {
        Qwen4ExpModel model;
        model.block_cnt = 2;
        model.linearLayers = {true, false};
        model.maxBatch = 2;
        model.max_positions = 512;
        model.tokensLimit = 1024;
        model.kvCacheLimit = 0;
        model.indexerHeadDim = 128;
        model.indexerKvHeads = 1;
        model.indexerCompressRatio = 4;
        model.rotary_dim = 64;
        std::vector<std::pair<Data, Data>> warmup(2);
        for (Data *t : {&warmup[0].first, &warmup[0].second}) {
            Tensor(*t, FLOAT32, {1, 2, 128}, std::vector<float>(256, 0), device);
            t->isLinearAttention = true;
        }
        Input(warmup[1].first, warmup[1].second, FLOAT16, 1, 1, 0, device);
        model.ReserveServingCache(warmup);
        Check(warmup.empty() && model.servingCache, "startup pool reservation failed");
        Check(model.tokensLimit == 1024, "shared KV capacity was capped to one request");
        Check(model.servingCache->layers[1].first->maxPages * GetPageLen() >= 1024,
              "shared KV pool cannot hold both request contexts");
        Check(model.servingCache->layers[0].first->maxPages == 2, "linear slot budget mismatch");
        ResponseContext request, restored;
        request.Init(2, FLOAT16, FLOAT16); restored.Init(2, FLOAT16, FLOAT16);
        auto &cache = request.pastKeyValues;
        auto &state = model.requestStates[&cache[0].first];
        state.causalServingCache = true;
        model.servingCache->verifyLookahead = 7;
        model.AcquireServingCache(cache, state, 131);
        Append(cache[1].first, cache[1].second, 131, device);
        cache[0].first.Allocate(5.0f);
        state.processedTokens.resize(131); std::iota(state.processedTokens.begin(), state.processedTokens.end(), 0);
        model.AcquireServingCache(cache, state, 0);
        constexpr int indexRows = (512 + 7 + 3) / 4; // 512 context tokens, 7 lookahead, 4 tokens per block.
        Check(state.indexerBlockKeyTensors.at(1)->expansionDims[0] == indexRows,
              "paged QSA did not reserve the verification window");
        state.indexerTailKeyTensors.at(1)->Resize({3, 128});
        state.indexerTailPositionTensors.at(1)->Resize({3});
        for (const auto &tail : {state.indexerTailKeyTensors.at(1), state.indexerTailPositionTensors.at(1)})
            Check(cudaMemset(tail->cudaData, 0, tail->GetBytes()) == cudaSuccess, "initialize QSA tail");
        // Track ownership of opaque upload scratch independently of its storage.
        state.pleStaging = {std::make_shared<int>(0), nullptr};
        state.pleRawFp8Staging = state.pleStaging;
        model.MaybeRecordPrefixSnapshot(cache, state);
        Check(model.prefixSnapshots.size() == 1, "paged prefix snapshot missing");
        auto &snapshot = model.prefixSnapshots[0];
        Check(snapshot->state.pleStaging.use_count() == 0 && snapshot->state.pleRawFp8Staging.use_count() == 0,
              "prefix snapshot retained request-local PLE upload buffers");
        Check(snapshot->layers[1].first.pageIndex == cache[1].first.pageIndex,
              "prefix snapshot copied nonlinear KV instead of sharing pages");
        const auto &full = snapshot->layers[1];
        Check(full.first.pagedKVCacheData == cache[1].first.pagedKVCacheData &&
              full.second.pagedKVCacheData == cache[1].second.pagedKVCacheData &&
              !full.first.cpuData && !full.second.cpuData && !full.first.cudaData && !full.second.cudaData,
              "serving snapshot must share K/V pools without copying payloads or allocating page tables");
        Check(full.pagedIndex && full.qsaTailKeys.dataDevice == CUDA && !full.qsaTailKeys.cpuData &&
              full.qsaTailPositions.dataDevice == CUDA && !full.qsaTailPositions.cpuData &&
              snapshot->state.indexerRawKeys.empty() && snapshot->state.indexerHostMirrorTransfers.empty(),
              "paged QSA snapshot created host history");
        Check(snapshot->layers[0].first.dataDeviceIds == std::vector<int>{device} &&
              snapshot->layers[0].first.cudaData && !snapshot->layers[0].first.cpuData,
              "recurrent snapshot must stay on its source GPU");
        Check(!snapshot->layers[0].first.isPagedKVCache, "prefix snapshot retained mutable linear slot");
        Check(model.RestorePrefixSnapshot(restored.pastKeyValues, GenerationConfig(), snapshot), "paged prefix restore failed");
        auto &restoreState = model.requestStates[&restored.pastKeyValues[0].first];
        Check(restoreState.indexerBlockKeyTensors.at(1)->expansionDims[0] == indexRows,
              "restored QSA view lost its verification window");
        model.AcquireServingCache(restored.pastKeyValues, restoreState, 1);
        Check(restoreState.indexerBlockKeyTensors.at(1)->cudaData == restored.pastKeyValues[1].first.cudaData,
              "restored QSA view is not using the request page table");
        Check(restored.pastKeyValues[0].first.cudaData != cache[0].first.cudaData, "restored request shares linear slot");
        Equal(restored.pastKeyValues[0].first, cache[0].first, "restored linear slot contents differ");
        Append(restored.pastKeyValues[1].first, restored.pastKeyValues[1].second, 1, device);
        Verify(restored.pastKeyValues[1].first, restored.pastKeyValues[1].second, device);
        Verify(cache[1].first, cache[1].second, device);
        Check(restored.pastKeyValues[1].first.pageIndex[0] == cache[1].first.pageIndex[0] &&
              restored.pastKeyValues[1].first.pageIndex[1] != cache[1].first.pageIndex[1],
              "prefix COW copied more than the shared partial page");
        // A retained snapshot must keep its pools alive after the model drops
        // its own references, then release page references before the pool dies.
        auto survivor = model.prefixSnapshots.front();
        std::weak_ptr<PagedCacheManager> pool = model.servingCache->layers[1].first;
        for (auto *context : {&request, &restored}) {
            for (auto &kv : context->pastKeyValues) for (Data *tensor : {&kv.first, &kv.second}) {
                Qwen4ReleasePagedReference(*tensor); tensor->FreeSpace();
            }
        }
        model.requestStates.clear();
        model.prefixSnapshots.clear();
        model.servingCache.reset();
        Check(!pool.expired(), "snapshot lost its pool owner");
        survivor.reset();
        Check(pool.expired(), "snapshot leaked its pool owner");
        std::cout << "MODEL_POOLS_PASS device=" << device << '\n';
    }
};
}
int main() {
    try {
        setenv("FASTLLM_PREFIX_CACHE", "1", 1);
        setenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", "1", 1);
        setenv("FASTLLM_QWEN4_ENABLE_MTP", "0", 1);
        auto devices = FastllmCudaGetTotalSizes();
        Check(!devices.empty(), "CUDA device required");
        Qwen4PrefixCacheTestAccess::TestTieredPromptRewrite();
        for (int device = 0; device < std::min(2, (int)devices.size()); ++device) {
            FastllmCudaSetDevice(device);
            Executor executor;
            executor.SetFirstDevice("cuda:" + std::to_string(device));
            struct RestoreExecutor { void *previous; ~RestoreExecutor() { SetCurrentThreadExecutor(previous); } } restore{GetExecutor()};
            SetCurrentThreadExecutor(&executor);
            TestPrefillWorkspace(device);
            for (DataType type : {FLOAT32, FLOAT16, BFLOAT16}) {
                for (int heads : {1, 2}) TestCache(device, type, heads);
                TestFused(device, type);
            }
            TestPagedIndex(device); TestTiledSelection(device); TestBatchedPageTableAppend(device);
            TestPrefillPageReservation(device);
            TestPagePressure(device);
            TestSlots(device);
            TestRouterCaptureAfterHostRead(device);
            TestCache(device, FP8_E4M3, 2);
            for (DataType type : {FLOAT16, FP8_E4M3}) {
                TestGraph(device, type);
                TestAttention(device, type);
            }
            Qwen4PrefixCacheTestAccess::TestPrefillMirrorReservation(device);
            Qwen4PrefixCacheTestAccess::TestPrefillConvInput(device);
            Qwen4PrefixCacheTestAccess::TestTiledPLE(device);
            Qwen4PrefixCacheTestAccess::TestWarmupMirrors(device);
            Qwen4PrefixCacheTestAccess::TestTightAutoCapacity(device);
            Qwen4PrefixCacheTestAccess::TestPagedAdmission(device);
            Qwen4PrefixCacheTestAccess::TestPools(device);
            Qwen4PrefixCacheTestAccess::TestTpMtpBudget();
            for (bool graphs : {false, true})
                Qwen4PrefixCacheTestAccess::TestTieredMtpSlots(device, graphs);
            for (DataType type : {FLOAT16, FP8_E4M3, FP4_E2M1})
                for (int batch : {1, 2}) {
                    Qwen4PrefixCacheTestAccess::TestTieredPrefix(device, type, batch, false, true);
                    if (batch > 1)
                        Qwen4PrefixCacheTestAccess::TestTieredPrefix(device, type, batch, false, true, true);
                    for (bool image : {false, true})
                        Qwen4PrefixCacheTestAccess::TestTieredPrefix(device, type, batch, image);
                }
        }
        if (devices.size() >= 2) Qwen4PrefixCacheTestAccess::TestPeerPressure();
        std::cout << "ALL_PASS\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
