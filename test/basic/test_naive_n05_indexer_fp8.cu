#include "../../src/devices/cuda/models/naive-n05-indexer.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/naive-n05-indexer-attention.cuh"
#include "fastllm.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdio>
#include <cstring>
#include <cuda_fp8.h>
#include <set>
#include <stdexcept>
using namespace fastllm;
static void Check(bool x, const char *s) {
    if (!x)
        throw std::runtime_error(s);
}
static void Case(int rows, int past, int part, int gap, bool scaled, bool zero, int padding = 3) {
    const int keys = past + rows + gap + padding, stride = scaled ? 144 : 128;
    unsigned seed = 127;
    auto rnd = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return (int(seed >> 16) - 32768) / 32768.f;
    };
    std::vector<float> qv(size_t(rows) * 2048), wv(size_t(rows) * 16), sv(size_t(rows) * 16);
    std::vector<uint8_t> kv(size_t(keys) * stride);
    std::vector<float> keyscale(keys, 1);
    for (auto &v : qv)
        v = zero ? 0 : float(__nv_fp8_e4m3(rnd() * 4));
    for (auto &v : wv)
        v = float(__float2bfloat16(rnd()));
    for (auto &v : sv)
        v = exp2f(int(fabs(rnd()) * 5) - 3);
    for (int r = 0; r < keys; ++r) {
        for (int d = 0; d < 128; ++d)
            kv[size_t(r) * stride + d] = __nv_fp8_e4m3(rnd() * 3).__x;
        if (scaled) {
            keyscale[r] = exp2f(r % 5 - 3);
            memcpy(kv.data() + size_t(r) * stride + 128, &keyscale[r], 4);
        }
    }
    Data q(BFLOAT16, {rows, 16, 128}, qv), w(BFLOAT16, {rows, 16}, wv), scale(FLOAT32, {rows, 16}, sv),
        key(FP8_E4M3, {1, keys, stride}), scores(FLOAT32, {rows, keys});
    key.kvCacheFp8Indexer = scaled;
    for (Data *d : {&q, &w, &scale})
        d->ToDevice(DataDevice::CUDA, {0}, true);
    for (Data *d : {&key, &scores}) {
        d->ToDevice(DataDevice::CUDA, {0}, false);
        d->Allocate(false);
    }
    cudaMemcpy(key.cudaData, kv.data(), kv.size(), cudaMemcpyHostToDevice);
    naive_indexer::FP8Entry e{FastllmNaiveKV(key),
                              (const __nv_bfloat16 *)q.cudaData,
                              (const __nv_bfloat16 *)w.cudaData,
                              (float *)scale.cudaData,
                              (float *)scores.cudaData,
                              rows,
                              keys,
                              past,
                              stride,
                              part,
                              gap};
    Data staging(FP8_E4M3);
    naive_indexer::FP8Entry stagedEntry{};
    auto launch = [&](const naive_indexer::FP8Entry &entry) {
        return naive_indexer::LaunchFP8(&entry, 1, staging, &stagedEntry);
    };
    Check(launch(e) == 1, "native FP8 did not launch");
    FastllmCudaSyncCurrentThreadStream();
    std::vector<float> actual(size_t(rows) * keys);
    Check(cudaMemcpy(actual.data(), scores.cudaData, actual.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
          "score copy");
    // The coarse matrix is scratch: only consumed rows may be reused.
    Check(!naive_indexer::StageRefinementKeys(e, 1), "undersized score-prefix scratch must fall back");
    const int consumed = std::min(512, part ? part : rows), expandedRows = past + rows + gap;
    const size_t expandedBytes = size_t(expandedRows) * 128 * 2;
    const bool eligible = scaled && expandedRows <= int64_t(rows) * 192 &&
                          expandedBytes <= (size_t(32) << 20) && expandedBytes <= size_t(consumed) * keys * 4;
    Check(naive_indexer::StageRefinementKeys(e, consumed) == eligible, "refinement staging eligibility");
    if (eligible) {
        std::vector<unsigned char> staged(actual.size() * 4);
        Check(cudaMemcpy(staged.data(), scores.cudaData, staged.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
              "staging copy");
        Check(std::memcmp(staged.data() + expandedBytes, (const unsigned char *)actual.data() + expandedBytes,
                          staged.size() - expandedBytes) == 0,
              "staging overwrote unconsumed scores");
        for (int r = 0; r < expandedRows; ++r)
            for (int d = 0; d < 128; ++d) {
                __nv_fp8_e4m3 v;
                v.__x = kv[size_t(r) * stride + d];
                __nv_bfloat16 expected = __float2bfloat16(float(v));
                Check(std::memcmp(staged.data() + (size_t(r) * 128 + d) * 2, &expected, 2) == 0,
                      "FP8 expansion changed BF16 bits");
            }
    }
    double err = 0, norm = 0, maxabs = 0;
    for (int r : {0, 1, rows / 2, rows - 1})
        for (int k = 0; k < keys; k += std::max(1, keys / 131)) {
            int end = past + r + (part && r >= part ? gap : 0);
            if (k > end) {
                Check(actual[size_t(r) * keys + k] == -INFINITY, "causal mask");
                continue;
            }
            float sum = 0;
            for (int h = 0; h < 16; ++h) {
                double dot = 0;
                for (int d = 0; d < 128; ++d) {
                    __nv_fp8_e4m3 v;
                    v.__x = kv[size_t(k) * stride + d];
                    dot += double(qv[(size_t(r) * 16 + h) * 128 + d]) * float(v);
                }
                sum += fmaxf(float(dot) * sv[r * 16 + h], 0.f) * wv[r * 16 + h];
            }
            float ref = sum * keyscale[k], got = actual[size_t(r) * keys + k];
            Check(std::isfinite(got), "nonfinite score");
            err += double(got - ref) * (got - ref);
            norm += double(ref) * ref;
            maxabs = fmax(maxabs, fabs(got - ref));
        }
    double nrmse = sqrt(err / std::max(norm, 1.e-30));
    printf("SCORE rows=%d past=%d nrmse=%g maxabs=%g\n", rows, past, nrmse,
           maxabs); // Hopper FP8 MMA has reduced product-accumulation precision, with FP32 output.
    Check(nrmse < 2.e-4, "score math mismatch");
    if (!part && (rows == 65 || past == 0)) {
        // Score the exact quantized model query, then independently sort its causal prefix on CPU.
        Data values, scales;
        Check(FastllmCudaNaiveQuantizeIndexer(q, values, scales, false), "quantize direct reference query");
        auto entry = e;
        entry.q = (const __nv_bfloat16 *)values.cudaData;
        entry.scales = (const float *)scales.cudaData;
        Check(launch(entry) == 1, "score direct reference");
        FastllmCudaSyncCurrentThreadStream();
        q.Reshape({1, rows, 2048});
        w.Reshape({1, rows, 16});
        Data direct;
        FastllmCudaNaiveIndexer(q, w, key, 16, 128, past, 2048, true, direct, false, nullptr,
                                NaiveIndexerCompute::FP8Direct);
        FastllmCudaSyncCurrentThreadStream();
        for (int row : {0, rows / 2, rows - 1}) {
            const int visible = past + row + 1;
            std::vector<float> coarse(visible);
            std::vector<int> expected(visible), got(2048);
            Check(cudaMemcpy(coarse.data(), (const float *)scores.cudaData + size_t(row) * keys,
                             visible * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "copy direct scores");
            Check(cudaMemcpy(got.data(), (const int *)direct.cudaData + size_t(row) * 2048,
                             2048 * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess, "copy direct TopK");
            std::iota(expected.begin(), expected.end(), 0);
            std::partial_sort(expected.begin(), expected.begin() + std::min(visible, 2048), expected.end(),
                              [&](int a, int b) { return coarse[a] == coarse[b] ? a < b : coarse[a] > coarse[b]; });
            expected.resize(2048, -1);
            Check(got == expected, "direct TopK differs from ordered causal FP8 scores");
        }
    }
    if (!part) {
        q.Reshape({1, rows, 2048});
        w.Reshape({1, rows, 16});
        Data a, b;
        FastllmCudaNaiveIndexer(q, w, key, 16, 128, past, 2048, true, a, false, nullptr, false);
        FastllmCudaNaiveIndexer(q, w, key, 16, 128, past, 2048, true, b, false, nullptr, true);
        FastllmCudaSyncCurrentThreadStream();
        std::vector<int> av(size_t(rows) * 2048), bv(av.size());
        cudaMemcpy(av.data(), a.cudaData, av.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(bv.data(), b.cudaData, bv.size() * 4, cudaMemcpyDeviceToHost);
        int same = 0, overlap = 0;
        for (size_t i = 0; i < av.size(); ++i)
            same += av[i] == bv[i];
        for (int r = 0; r < rows; ++r) {
            std::set<int> expected(av.begin() + size_t(r) * 2048, av.begin() + size_t(r + 1) * 2048);
            for (int k = 0; k < 2048; ++k)
                overlap += expected.count(bv[size_t(r) * 2048 + k]);
        }
        printf("TopK ordered=%g set=%g\n", double(same) / av.size(), double(overlap) / av.size());
        Check(zero ? same == av.size() : double(overlap) / av.size() >= .999, "FP8 TopK overlap/ties differ");
    }
    auto bad = e;
    bad.rows = 1;
    Check(launch(bad) == 0, "small fallback");
    void *g = nullptr;
    Check(FastllmCudaGraphBeginCapture(), "capture");
    auto mask = launch(e);
    Check(FastllmCudaGraphEndCapture(&g), "capture end");
    if (g)
        FastllmCudaGraphDestroy(g);
    Check(mask == 0, "graph fallback");
    printf("rows=%d keys=%d part=%d gap=%d scaled=%d zero=%d nrmse=%.9g maxabs=%.9g\n", rows, keys, part, gap,
           scaled, zero, nrmse, maxabs);
}
static void BalancedCase() {
    const int rows = 1024, past = 65536, keys = past + rows, stride = 144;
    std::vector<float> qv(size_t(rows) * 2048), wv(size_t(rows) * 16);
    unsigned seed = 41;
    auto rnd = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return (int(seed >> 16) - 32768) / 32768.f;
    };
    for (auto &v : qv)
        v = rnd();
    for (auto &v : wv)
        v = rnd();
    std::vector<unsigned char> kv(size_t(keys) * stride);
    for (int r = 0; r < keys; ++r) {
        for (int d = 0; d < 128; ++d)
            kv[size_t(r) * stride + d] = __nv_fp8_e4m3(rnd() * 4).__x;
        float scale = exp2f(r % 5 - 3);
        memcpy(kv.data() + size_t(r) * stride + 128, &scale, 4);
    }
    Data q(BFLOAT16, {1, rows, 2048}, qv), w(BFLOAT16, {1, rows, 16}, wv), key(FP8_E4M3, {1, keys, stride});
    key.kvCacheFp8Indexer = true;
    q.ToDevice(DataDevice::CUDA, {0}, true);
    w.ToDevice(DataDevice::CUDA, {0}, true);
    key.ToDevice(DataDevice::CUDA, {0}, false);
    key.Allocate(false);
    cudaMemcpy(key.cudaData, kv.data(), kv.size(), cudaMemcpyHostToDevice);
    for (int rank = 0; rank < 2; ++rank) {
        Data reference, actual, batch0, batch1;
        Check(FastllmCudaNaiveBalancedIndexer(q, w, key, past, rank, 2, true, true, reference, nullptr, false),
              "balanced reference dispatch");
        Check(FastllmCudaNaiveBalancedIndexer(q, w, key, past, rank, 2, true, true, actual, nullptr, true),
              "balanced native dispatch");
        std::vector<FastllmNaivePrefillIndexerItem> items{{&q, &w, &key, &batch0, past},
                                                          {&q, &w, &key, &batch1, past}};
        Check(FastllmCudaNaiveBatchBalancedIndexer(items, rank, 2, true, true, nullptr, true),
              "batch native dispatch");
        FastllmCudaSyncCurrentThreadStream();
        std::vector<int> a(size_t(rows / 2) * 2048), b(a.size());
        cudaMemcpy(a.data(), reference.cudaData, a.size() * 4, cudaMemcpyDeviceToHost);
        for (Data *out : {&actual, &batch0, &batch1}) {
            cudaMemcpy(b.data(), out->cudaData, b.size() * 4, cudaMemcpyDeviceToHost);
            size_t overlap = 0;
            for (int row = 0; row < rows / 2; ++row) {
                std::set<int> expected(a.begin() + size_t(row) * 2048, a.begin() + size_t(row + 1) * 2048);
                for (int col = 0; col < 2048; ++col)
                    overlap += expected.count(b[size_t(row) * 2048 + col]);
            }
            Check(double(overlap) / a.size() >= .999, "balanced/batched FP8 TopK overlap differs");
        }
    }
    puts("PASS balanced two-part and multi-entry FP8 TopK overlap");
}
// Compare the online WGMMA reduction to independently dispatched ordinary attention.
static void SparsePrefillCase(DataType kvType, int rows, int topK, int past, int batch, bool withSink) {
    constexpr int heads = 32, kvHeads = 2, dim = 192, valueDim = 128;
    const int keys = past + rows;
    unsigned seed = 37;
    auto random = [&] {
        seed = 1664525u * seed + 1013904223u;
        return float(int(seed >> 16) - 32768) / 16384.f;
    };
    auto upload = [&](Data &data) {
        data.Allocate();
        for (size_t i = 0; i < data.Count(0); ++i) {
            if (data.dataType == FP8_E4M3) data.cpuData[i] = __nv_fp8_e4m3(random()).__x;
            else reinterpret_cast<__nv_bfloat16 *>(data.cpuData)[i] = __float2bfloat16(random());
        }
        data.ToDevice(DataDevice::CUDA, {0}, true);
    };
    Data q(BFLOAT16, {1, rows, heads * dim}), k(kvType, {1, keys, kvHeads * dim + 8});
    Data v(kvType, {1, keys, kvHeads * valueDim}), idx(INT32, {rows, topK}), sink, reference;
    upload(q); upload(k); upload(v);
    if (withSink) {
        sink.dataType = FLOAT32; sink.UpdateUnitSize(); sink.Resize({heads}); sink.Allocate();
        for (int h = 0; h < heads; ++h) reinterpret_cast<float *>(sink.cpuData)[h] = random();
        sink.ToDevice(DataDevice::CUDA, {0}, true);
    }
    idx.Allocate();
    auto *indices = reinterpret_cast<int *>(idx.cpuData);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < topK; ++j)
            indices[r * topK + j] = r == 0 || j % 17 == 0 ? -1 : (31 * r + 13 * j) % keys;
    idx.ToDevice(DataDevice::CUDA, {0}, true);
    std::vector<Data> outputs(batch);
    std::vector<FastllmNaivePrefillAttentionItem> items;
    for (auto &out : outputs) items.push_back({&q, &k, &v, &idx, &out, past});
    Check(FastllmCudaTrySm90FlashDsaPrefill(items, sink, heads, kvHeads, dim, valueDim), "SM90 prefill unavailable");
    FastllmCudaNaiveBatchAttention({{&q, &k, &v, &idx, &reference, past}}, sink, heads, kvHeads, dim, valueDim);
    reference.ToDevice(CPU);
    for (auto &out : outputs) {
        out.ToDevice(CPU);
        double error = 0, norm = 0;
        for (size_t i = 0; i < reference.Count(0); ++i) {
            const float expected = float(reinterpret_cast<const __nv_bfloat16 *>(reference.cpuData)[i]);
            const float actual = float(reinterpret_cast<const __nv_bfloat16 *>(out.cpuData)[i]);
            Check(std::abs(actual - expected) < 0.04f, "SM90 prefill element error");
            error += (actual - expected) * (actual - expected);
            norm += expected * expected;
        }
        Check(error < 0.0001 * norm, "SM90 prefill relative L2 exceeds one percent");
    }
}

// Eager verification can omit whole query groups and mix histories beyond 256K
// with short rows. Equal scores must still resolve in ascending logical position.
static void LongEagerVerifyCase() {
    constexpr int width = 4, rows = width * 3, keys = 262144 + width + 1, dim = 128, top = 2048;
    Data q(BFLOAT16, {1, rows, 2048}, std::vector<float>(rows * 2048, 1.f));
    Data w(BFLOAT16, {1, rows, 16}, std::vector<float>(rows * 16, 1.f));
    Data key(FP8_E4M3, {1, keys, dim});
    auto bucket = [](int i) { return i % 257 == 0 ? 2 : (i % 257 <= 2 ? 1 : 0); };
    std::vector<uint8_t> packed(size_t(keys) * dim);
    for (int i = 0; i < keys; ++i)
        std::fill_n(packed.data() + size_t(i) * dim, dim, __nv_fp8_e4m3(1.f + bucket(i)).__x);
    for (Data *d : {&q, &w}) d->ToDevice(DataDevice::CUDA, {0}, true);
    key.ToDevice(DataDevice::CUDA, {0}, false);
    key.Allocate(false);
    Check(cudaMemcpy(key.cudaData, packed.data(), packed.size(), cudaMemcpyHostToDevice) == cudaSuccess,
          "copy long eager indexer keys");

    FastllmNaiveDecodeScratch scratch;
    Data live, longIndices, shortIndices;
    const std::vector<FastllmNaiveVerifyIndexerItem> items = {
        {&key, &longIndices, 0, width, keys - width},
        {&key, &shortIndices, 2 * width, width, 4095}
    };
    Check(FastllmCudaNaiveBatchVerifyIndexer(q, w, items, true, scratch, live), "long eager dispatch");
    FastllmCudaSyncCurrentThreadStream();
    for (const auto &item : items) {
        item.indices->ToDevice(CPU);
        for (int r = 0; r < width; ++r) {
            const int *actual = reinterpret_cast<const int *>(item.indices->cpuData) + r * top;
            int k = 0;
            for (int b = 2; b >= 0 && k < top; --b)
                for (int i = 0; i <= item.past + r && k < top; ++i)
                    if (bucket(i) == b) Check(actual[k++] == i, "long eager TopK order mismatch");
        }
    }
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n)
        return 77;
    FastllmCudaSetDevice(0);
    if (FastllmCudaRuntimeArch() != 90)
        return 77;
    try {
        Case(4097, 0, 0, 0, true, false);
        Case(33, 4096, 0, 0, false, false);
        Case(65, 65536, 0, 0, true, false);
        Case(65, 65536, 0, 0, true, false, 4096);
        Case(33, 65536, 0, 0, true, true);
        Case(960, 65536, 0, 0, true, false);
        Case(32, 8192, 0, 0, true, true);
        Case(65, 65536, 0, 0, true, true);
        Case(64, 4096, 32, 3072, true, false);
        BalancedCase();
        LongEagerVerifyCase();
        for (auto kv : {BFLOAT16, FP8_E4M3}) {
            SparsePrefillCase(kv, 7, 77, 40, 17, true);
            SparsePrefillCase(kv, 32, 2048, 2100, 1, false);
        }
        puts("PASS native FP8 Indexer scores TopK causal ties fallback");
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
