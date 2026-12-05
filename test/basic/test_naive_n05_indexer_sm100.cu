#include "../../src/devices/cuda/models/naive-n05-dsa-mma.cuh"
#include <algorithm>
#include "../../src/devices/cuda/models/naive-n05-indexer-batch.cuh"
#include "../../src/devices/cuda/models/naive-n05-indexer-sortpack.cuh"
#include "../../src/devices/cuda/models/naive-n05-indexer-sm100.cuh"
#include "../../src/devices/cuda/models/naive-n05-indexer-ordered-topk.cuh"
#include "../../src/devices/cuda/models/naive-n05-indexer-wide-select.cuh"
#include "../../src/devices/cuda/models/naive-n05-indexer-staged.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace b = naive_indexer_batch;
static void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void Cuda(cudaError_t code) { Check(code == cudaSuccess, cudaGetErrorString(code)); }
template <class T> struct Buffer {
    T *p = nullptr;
    size_t n;
    explicit Buffer(size_t n) : n(n) { Cuda(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void Put(const std::vector<T> &v) {
        Check(v.size() == n, "upload size");
        Cuda(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> Get() {
        std::vector<T> v(n);
        Cuda(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
static float Decode(unsigned bits) {
    unsigned raw = bits & 0x80000000u ? bits ^ 0x80000000u : ~bits;
    float value;
    std::memcpy(&value, &raw, 4);
    return value;
}
static void Case(int count, int capacity, int stride, int page, bool fp8 = true, bool scaled = true, int queryGroup = 1) {
    const int rowStride = stride / (fp8 ? 1 : 2);
    const int pages = capacity / page;
    unsigned seed = 171117;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 16) - 32768) / 16384.f;
    };
    Buffer<unsigned char> pool0(size_t(count) * capacity * stride), pool1(pool0.n);
    std::vector<unsigned char> pool(pool0.n, 0);
    for (auto *dst : {&pool0, &pool1}) {
        for (size_t i = 0; i < size_t(count) * capacity; ++i) {
            if (scaled) {
                for (int d = 0; d < 128; ++d)
                    pool[i * stride + stride - 144 + d] = __nv_fp8_e4m3(rnd()).__x;
                float scale = std::fabs(rnd()) + .05f;
                std::memcpy(pool.data() + i * stride + stride - 16, &scale, 4);
            } else if (fp8) {
                for (int d = 0; d < 128; ++d)
                    pool[i * stride + stride - 128 + d] = __nv_fp8_e4m3(rnd()).__x;
            } else
                for (int d = 0; d < 128; ++d) {
                    auto value = __float2bfloat16(rnd());
                    std::memcpy(pool.data() + i * stride + stride - 256 + d * 2, &value, 2);
                }
        }
        dst->Put(pool);
    }
    Buffer<int> table0(count * pages), table1(count * pages), live(count);
    std::vector<int> table(table0.n), lengths(count);
    for (size_t i = 0; i < table.size(); ++i)
        table[i] = table.size() - 1 - i;
    table0.Put(table);
    for (size_t i = 0; i < table.size(); ++i)
        table[i] = (i + 17) % table.size();
    table1.Put(table);
    Buffer<__nv_bfloat16> q(count * 2048), w(count * 16);
    Buffer<float> scale(count * 16);
    std::vector<__nv_bfloat16> query(q.n), weights(w.n);
    std::vector<float> scales(scale.n);
    for (auto &v : query)
        v = __float2bfloat16(float(__nv_fp8_e4m3(rnd())));
    for (auto &v : scales)
        v = std::fabs(rnd()) + .05f;
    q.Put(query);
    scale.Put(scales);
    Buffer<unsigned> ref(size_t(count) * capacity), out(ref.n);
    Buffer<naive_topk::Workspace> workspace0(count), workspace1(count);
    Buffer<int> indices0(count * 2048), indices1(count * 2048);
    Buffer<const void *> binding(count * 4);
    std::vector<const void *> bindings(binding.n, nullptr);
    b::Batch original{}, compact{};
    naive_indexer_sm100::Row native[naive_indexer_sm100::BatchLimit];
    for (int i = 0; i < count; ++i) {
        auto key = FastllmNaiveKV(pool0.p, table0.p + (i / queryGroup) * pages, page, fp8);
        key.scaledIndexer = scaled;
        original.rows[i] = {key,
                            live.p + i,
                            q.p + i * 2048,
                            scale.p + i * 16,
                            ref.p + size_t(i) * capacity,
                            workspace0.p + i,
                            indices0.p + i * 2048,
                            i,
                            rowStride,
                            binding.p + i * 4};
        compact.rows[i] = original.rows[i];
        compact.rows[i].workspace = workspace1.p + i;
        compact.rows[i].indices = indices1.p + i * 2048;
        native[i] = {key, live.p + i, q.p + i * 2048,   scale.p + i * 16, out.p + size_t(i) * capacity,
                     i,   rowStride,  binding.p + i * 4};
    }
    auto fused = naive_indexer_sortpack::SelectSort<4096, true>;
    constexpr size_t sortBytes = naive_indexer_sortpack::SortBytes<256, 5, true, false, 4096>();
    Cuda(cudaFuncSetAttribute(fused, cudaFuncAttributeMaxDynamicSharedMemorySize, sortBytes));
    namespace ordered = naive_indexer_ordered_topk;
    b::LocalTopKBatch local{};
    local.ranks = 1;
    if (queryGroup > 1) {
        Cuda(cudaFuncSetAttribute(ordered::OrderedTopK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  ordered::SharedBytes));
        for (int i = 0; i < count; ++i) {
            const auto &row = compact.rows[i];
            local.rows[i] = {row.live, row.scores, row.workspace, row.indices};
        }
    }
    if (queryGroup == naive_indexer_sm100::WideVerifyQueries) {
        Cuda(cudaFuncSetAttribute(ordered::OrderedTopK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  ordered::SharedBytes));
        Cuda(cudaFuncSetAttribute(ordered::OrderedTopKMultiSort<b::LocalTopKBatch, false>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, ordered::SharedBytes));
    }
    auto topk = [&]() {
        b::Select<><<<count, 256, 0, cudaStreamPerThread>>>(original);
        b::Sort<><<<count, 256, 0, cudaStreamPerThread>>>(original);
        if (queryGroup > 1) {
            ordered::OrderedTopK<true><<<count, ordered::Threads, ordered::SharedBytes, cudaStreamPerThread>>>(local);
        } else {
            fused<<<count, 256, sortBytes, cudaStreamPerThread>>>(compact);
        }
    };
    auto checkTopK = [&](const char *message) {
        const auto expected = indices0.Get();
        Check(expected == indices1.Get(), message);
        auto checkSelectedIds = [&](const char *error) {
            auto actual = indices1.Get(), reference = expected;
            for (int row = 0; row < count; ++row) {
                const int first = row * naive_topk::kTopK, end = first + naive_topk::kTopK;
                std::sort(actual.begin() + first, actual.begin() + end);
                std::sort(reference.begin() + first, reference.begin() + end);
            }
            Check(actual == reference, error);
        };
        if (queryGroup > 1) {
            auto kernel = ordered::BalancedOrderedTopK<false>;
            int sms = 0, active = 0;
            Cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
            Cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, ordered::Threads, 0));
            int blocks = std::min(ordered::kMaxBalancedBlocks, sms * std::min(active, 3));
            if (blocks >= count) {
                void *args[] = {&local, &count};
                Cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(kernel), blocks,
                    ordered::Threads, args, 0, cudaStreamPerThread));
                Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                checkSelectedIds("cooperative TopK selected different token IDs at cutoff");
            }
            if (queryGroup == naive_indexer_sm100::WideVerifyQueries) {
                constexpr int splits = ordered::kMaxSplits;
                const dim3 grid(splits, count);
                cudaStream_t stream = cudaStreamPerThread;
                ordered::OrderedTopK<false><<<count, ordered::Threads, ordered::SharedBytes, stream>>>(local);
                Cuda(cudaStreamSynchronize(stream));
                const auto expectedPositions = indices1.Get();
                ordered::OrderedTopKMultiHist<<<grid, ordered::Threads, 0, stream>>>(local, splits);
                ordered::OrderedTopKMultiCutoff<b::LocalTopKBatch, false><<<count, ordered::Threads, 0, stream>>>(local, splits);
                ordered::OrderedTopKMultiCompact<b::LocalTopKBatch, false><<<grid, ordered::Threads, 0, stream>>>(local, splits);
                ordered::OrderedTopKMultiSort<b::LocalTopKBatch, false><<<count, ordered::Threads, ordered::SharedBytes, stream>>>(local);
                Cuda(cudaStreamSynchronize(stream));
                Check(expectedPositions == indices1.Get(), "partitioned verification changed the selected positions or their order");
            }
            if (!scaled) {
                // Give both production block sizes identical maxima and check their selected IDs.
                const int tileStride = (capacity + 7) / 8;
                const auto scores = ref.Get();
                Buffer<unsigned> maxima(size_t(count) * tileStride);
                std::vector<unsigned> tiles(maxima.n, 0);
                for (int i = 0; i < count; ++i) {
                    auto start = scores.begin() + size_t(i) * capacity;
                    for (int key = 0; key < lengths[i]; key += 8) {
                        tiles[size_t(i) * tileStride + key / 8] =
                            *std::max_element(start + key, start + std::min(key + 8, lengths[i]));
                    }
                }
                maxima.Put(tiles);
                auto checkSelection = [&](auto kernel, int threads, size_t bytes) {
                    Cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
                    kernel<<<count, threads, bytes, cudaStreamPerThread>>>(local, maxima.p, tileStride);
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                    checkSelectedIds("hierarchical TopK selected different token IDs");
                };
                checkSelection(ordered::HierBlockTopK<8, 256, 3072, b::LocalTopKBatch>, 256,
                               ordered::HierBlockSmemBytes<8, 256, 3072>());
                checkSelection(ordered::HierBlockTopK<8, 512, 3072, b::LocalTopKBatch>, 512,
                               ordered::HierBlockSmemBytes<8, 512, 3072>());
            }
            naive_indexer_wide_select::SelectWide<<<count, 1024, 0, cudaStreamPerThread>>>(compact);
            b::Sort<><<<count, 256, 0, cudaStreamPerThread>>>(compact);
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Check(expected == indices1.Get(), "wide fallback TopK order differs");
        }
    };
    auto update = [&](int step) {
        const int sizes[] = {0, 1, 63, 64, 65, 127, 128, 129, 2048, 2049, 8191, capacity};
        for (int i = 0; i < count; ++i) {
            lengths[i] = sizes[(i + step) % 12];
            bindings[i * 4] = step % 2 ? pool1.p : pool0.p;
            bindings[i * 4 + 2] = (step % 2 ? table1.p : table0.p) + (i / queryGroup) * pages;
        }
        for (auto &v : weights)
            v = __float2bfloat16(step == 2 ? 0.f : rnd());
        live.Put(lengths);
        binding.Put(bindings);
        w.Put(weights);
    };
    update(0);
    Check(!FastllmCudaNaiveIndexerSm100(native, 1, capacity, w.p, cudaStreamPerThread), "small-batch fallback");
    b::Batch staged = original;
    for (int i = 0; i < count; ++i)
        staged.rows[i].scores = out.p + size_t(i) * capacity;
    auto score = [&] {
        const bool launched = FastllmCudaNaiveIndexerSm100(native, count, capacity, w.p, cudaStreamPerThread);
        Check(launched == (scaled || fp8), "native FP8 / BF16 fallback dispatch");
        if (!launched)
            b::HopperScores<false>
                <<<dim3((148 * 7 + count - 1) / count, count), 128, 0, cudaStreamPerThread>>>(w.p, staged);
    };
    // Warm host descriptor/support caches before graph capture.
    score();
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    b::Scores<<<dim3(8, count), 256, 0, cudaStreamPerThread>>>(w.p, original);
    score();
    topk();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    double worst = 0;
    for (int step = 0; step < 6; ++step) {
        update(step);
        Cuda(cudaGraphLaunch(executable, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        auto a = ref.Get(), z = out.Get();
        b::Batch staged = original;
        for (int i = 0; i < count; ++i)
            staged.rows[i].scores = out.p + size_t(i) * capacity;
        if (scaled || fp8)
            b::HopperScoresSharedHead<><<<dim3(8, count), 128, 0, cudaStreamPerThread>>>(w.p, staged);
        else
            b::HopperScores<false><<<dim3(8, count), 128, 0, cudaStreamPerThread>>>(w.p, staged);
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        auto fallback = out.Get();
        double error = 0, norm = 0;
        for (int row = 0; row < count; ++row)
            for (int i = 0; i < lengths[row]; ++i) {
                size_t j = size_t(row) * capacity + i;
                if (!scaled && !fp8) Check(a[j] == z[j], "BF16 score bits changed");
                double x = Decode(a[j]), y = Decode(z[j]);
                Check(std::fabs(Decode(fallback[j]) - x) <= 1.e-4 * std::max(1., std::fabs(x)),
                      "staged FP8 fallback mismatch");
                Check(std::isfinite(y), "nonfinite score");
                error += (x - y) * (x - y);
                norm += x * x;
            }
        double l2 = std::sqrt(error / std::max(norm, 1.e-30));
        worst = std::max(worst, l2);
        Check(l2 < 3.e-4, "score mismatch after graph replay");
        checkTopK("stable TopK order differs");
    }
    // A partially tied threshold must use bounded compaction, not overflow it.
    std::vector<unsigned> ties(ref.n);
    for (size_t i = 0; i < ties.size(); ++i)
        ties[i] = 0x80000000u + unsigned(i % 3);
    ref.Put(ties);
    topk();
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    checkTopK("threshold ties differ");
    if (queryGroup > 1) {
        // For a full row, 2016 scores win outright and 64 tie for the last 32
        // slots. Scramble their positions so ordering the cutoff bucket matters.
        for (int row = 0; row < count; ++row) {
            for (int i = 0; i < capacity; ++i) {
                const int rank = (4051 * i + row) % capacity;
                ties[size_t(row) * capacity + i] = rank < 2016 ? 0xc0800000u :
                    rank < 2080 ? 0xbf800000u : 0x3fffffffu;
            }
        }
        ref.Put(ties);
        topk();
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        checkTopK("stable cutoff bucket order differs");

        if (queryGroup == naive_indexer_sm100::WideVerifyQueries) {
            // More than 2048 tokens share the cutoff bucket, interleaved with outright winners.
            for (int row = 0; row < count; ++row) for (int i = 0; i < capacity; ++i) {
                const int rank = (4051 * i + row) % capacity;
                ties[size_t(row) * capacity + i] = rank < 800 ? 0xc0800000u :
                    rank < 4600 ? 0xbf800000u + unsigned(rank % 128) : 0x3fffffffu;
            }
            ref.Put(ties);
            topk();
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            checkTopK("refining a compacted cutoff bucket changed a tie");
        }

        // Repeat the fixture's owners in a different order in each block of rows.
        // Compare full output spans, including empty, padded and partially live tiles.
        using namespace naive_indexer_sm100;
        VerifyBatch batch{};
        Buffer<unsigned> wide(size_t(VerifyLimit) * capacity);
        const int tileStride = (capacity + 7) / 8;
        Buffer<unsigned> tileMax(scaled ? 1 : size_t(VerifyLimit) * tileStride);
        bool wroteTileMax = false;
        Buffer<__nv_bfloat16> input(q.n), packed(size_t(VerifyLimit) * 2048);
        Buffer<float> packedScales(size_t(VerifyLimit) * 16);
        for (auto &value : query) value = __float2bfloat16(rnd());
        input.Put(query);
        auto sourceRow = [&](int row) {
            const int group = (row / queryGroup + row / count) % (count / queryGroup);
            return group * queryGroup + row % queryGroup;
        };
        for (int i = 0; i < VerifyLimit; ++i) {
            const int source = sourceRow(i);
            batch.rows[i] = native[source];
            batch.rows[i].cache = native[source / queryGroup * queryGroup].cache;
            batch.rows[i].query = packed.p + size_t(i) * 2048;
            batch.rows[i].scale = packedScales.p + size_t(i) * 16;
            batch.rows[i].scores = wide.p + size_t(i) * capacity;
        }
        const auto stream = cudaStreamPerThread;
        constexpr size_t scratchBytes = sizeof(naive_topk::Workspace::partials);
        auto wideScore = [&](int n, size_t bytes) {
            return FastllmCudaNaiveVerifyIndexerSm100(batch, n, capacity, input.p, w.p,
                                                       workspace1.p->partials, bytes, stream, queryGroup,
                                                       scaled ? nullptr : tileMax.p, tileStride, &wroteTileMax);
        };
        Check(!wideScore(VerifyLimit - 1, scratchBytes) && !wideScore(VerifyLimit + queryGroup, scratchBytes),
              "invalid shared-query group");
        Check(!wideScore(VerifyLimit, 0), "missing verification scratch must fall back");
        Check(wideScore(VerifyLimit, scratchBytes), "wide scorer warmup");
        Cuda(cudaStreamSynchronize(stream));
        cudaGraph_t verifyGraph;
        cudaGraphExec_t verifyExec;
        Cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        Cuda(cudaMemsetAsync(out.p, 0xff, out.n * sizeof(unsigned), stream));
        Cuda(cudaMemsetAsync(wide.p, 0xff, wide.n * sizeof(unsigned), stream));
        b::Quantize<<<dim3(16, count), 128, 0, stream>>>(input.p, original);
        score();
        Check(wideScore(VerifyLimit, scratchBytes), "wide scorer declined capture");
        Check(wroteTileMax == !scaled, "unexpected tile maxima dispatch");
        Cuda(cudaStreamEndCapture(stream, &verifyGraph));
        Cuda(cudaGraphInstantiate(&verifyExec, verifyGraph, nullptr, nullptr, 0));
        for (int step = 0; step < 5; ++step) {
            update(step);
            if (step >= 3) {
                std::fill(lengths.begin(), lengths.end(), step == 3 ? capacity : 0);
                live.Put(lengths);
            }
            Cuda(cudaGraphLaunch(verifyExec, stream));
            Cuda(cudaStreamSynchronize(stream));
            const auto expected = out.Get(), actual = wide.Get(), maxima = tileMax.Get();
            for (int i = 0; i < VerifyLimit; ++i) {
                auto row = expected.begin() + size_t(sourceRow(i)) * capacity;
                const auto got = actual.begin() + size_t(i) * capacity;
                const int liveKeys = lengths[sourceRow(i)];
                if (scaled) {
                    Check(std::equal(row, row + capacity, got), "wide verification scores changed after graph replay");
                } else {
                    for (int k = 0; k < liveKeys; ++k) {
                        const double x = Decode(row[k]), y = Decode(got[k]);
                        Check(std::fabs(y - x) <= 3.e-4 * std::max(1., std::fabs(x)), "wide raw FP8 score mismatch");
                    }
                    Check(std::equal(row + liveKeys, row + capacity, got + liveKeys), "inactive score overwritten");
                    for (int k = 0; k < liveKeys; k += 8) {
                        Check(maxima[size_t(i) * tileStride + k / 8] ==
                              *std::max_element(got + k, got + std::min(k + 8, liveKeys)), "fused tile maximum mismatch");
                    }
                }
            }
        }
        Cuda(cudaGraphExecDestroy(verifyExec));
        Cuda(cudaGraphDestroy(verifyGraph));
    }
    Cuda(cudaGraphExecDestroy(executable));
    Cuda(cudaGraphDestroy(graph));
    printf("PASS batch=%d capacity=%d stride=%d page=%d scaled=%d L2=%.9g graph/rebinding/TopK\n", count,
           capacity, stride, page, int(scaled), worst);
}
static void PrefillCase(int rows, int keys, bool paged, bool scaled, int keep, int rowBytes, int page = 64) {
    Check(keep <= keys - rows + 1, "TopK must fit every reference row");
    const int pages = (keys + page - 1) / page;
    const int stride = scaled ? rowBytes / 2 : rowBytes;
    const int past = keys - rows;
    unsigned seed = 718913;
    auto sample = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return (int(seed >> 16) - 32768) / 16384.f;
    };
    Buffer<unsigned char> pool(size_t(pages) * page * rowBytes);
    std::vector<unsigned char> hostPool(pool.n);
    for (size_t i = 0; i < size_t(pages) * page; ++i) {
        auto *p = hostPool.data() + (i + 1) * rowBytes - (scaled ? FastllmNaiveIndexerBytes : 128);
        for (int d = 0; d < 128; ++d) p[d] = __nv_fp8_e4m3(sample()).__x;
        if (scaled) {
            float scale = .05f + std::fabs(sample());
            std::memcpy(p + 128, &scale, sizeof(scale));
        }
    }
    pool.Put(hostPool);
    Buffer<int> table(pages);
    std::vector<int> map(pages);
    for (int p = 0; p < pages; ++p) map[p] = pages - 1 - p;
    table.Put(map);
    FastllmNaiveKV cache(pool.p, paged ? table.p : nullptr, paged ? page : 0, !scaled);
    cache.scaledIndexer = scaled;
    Buffer<__nv_bfloat16> query(size_t(rows) * 16 * 128), weights(size_t(rows) * 16), rounded(query.n);
    std::vector<__nv_bfloat16> input(query.n), weight(weights.n);
    for (auto &x : input) x = __float2bfloat16(sample());
    for (auto &x : weight) x = __float2bfloat16(sample());
    query.Put(input);
    weights.Put(weight);
    Buffer<float> scales(weights.n), ref(size_t(rows) * keys), actual(ref.n);
    const auto stream = cudaStreamPerThread;
    naive_dsa_mma::QuantizeIndexer<<<rows * 16, 128, 0, stream>>>(query.p, rounded.p, scales.p, 128, 0);
    naive_dsa_mma::IndexerScores<true><<<dim3((keys + 63) / 64, (rows + 31) / 32), 128, 0, stream>>>(
        rounded.p, cache, scales.p, weights.p, ref.p, rows, keys, past, stride, 0, 0);
    Cuda(cudaGetLastError());
    auto run = [&](size_t bytesAvailable) {
        return FastllmCudaNaivePrefillIndexerSm100(query.p, weights.p, cache, stride, rows, keys, past,
            rounded.p, bytesAvailable, scales.p, actual.p, stream);
    };
    Check(!run(1), "prefill scorer accepted undersized scratch");
    const size_t scratchBytes = paged && page % 128 == 0 ? rounded.n : rounded.n * sizeof(__nv_bfloat16);
    Check(run(scratchBytes), "prefill scorer declined supported layout");
    Cuda(cudaStreamSynchronize(stream));
    auto old = ref.Get(), now = actual.Get();
    double error = 0, norm = 0;
    size_t matched = 0;
    std::vector<int> original(keys), selected(keys);
    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * keys;
        const int live = past + row + 1;
        for (int k = 0; k < keys; ++k) {
            if (k >= live) {
                Check(now[base + k] == -INFINITY, "noncausal score escaped the mask");
                continue;
            }
            const double d = now[base + k] - old[base + k];
            error += d * d;
            norm += double(old[base + k]) * old[base + k];
            original[k] = selected[k] = k;
        }
        auto select = [&](std::vector<int> &ids, const std::vector<float> &values) {
            std::partial_sort(ids.begin(), ids.begin() + keep, ids.begin() + live, [&](int a, int b) {
                return values[base + a] == values[base + b] ? a < b : values[base + a] > values[base + b];
            });
            std::sort(ids.begin(), ids.begin() + keep);
        };
        select(original, old);
        select(selected, now);
        for (int i = 0; i < keep; ++i)
            matched += std::binary_search(original.begin(), original.begin() + keep, selected[i]);
    }
    if (paged && page % 128 == 0 && keep == 2048 && past >= 16384) {
        Buffer<int> ids(size_t(rows) * keep);
        Buffer<float> workspace(ref.n + size_t(rows) * (keys / 32 + 20000));
        auto index = [&](size_t bytes, bool sortOutput) {
            return FastllmCudaNaivePrefillSetSm100(query.p, weights.p, cache, stride, rows, keys, past,
                rounded.p, rounded.n * sizeof(__nv_bfloat16), scales.p, workspace.p, bytes, ids.p, stream, sortOutput);
        };
        Check(!index(1, true), "attention TopK accepted undersized workspace");
        for (bool ties : {false, true}) {
            if (ties) Cuda(cudaMemsetAsync(weights.p, 0, weights.n * sizeof(__nv_bfloat16), stream));
            Check(index(workspace.n * sizeof(float), true), "attention TopK declined paged prefill");
            Cuda(cudaStreamSynchronize(stream));
            const auto result = ids.Get();
            Check(index(workspace.n * sizeof(float), false), "unsorted attention TopK declined paged prefill");
            Cuda(cudaStreamSynchronize(stream));
            auto unsorted = ids.Get();
            std::vector<unsigned char> seen(keys);
            for (int r = 0; r < rows; ++r) {
                const size_t offset = size_t(r) * keep;
                auto first = unsorted.begin() + offset;
                std::sort(first, first + keep);
                Check(std::equal(first, first + keep, result.begin() + offset),
                    "unsorted attention TopK selected different positions");
                std::fill(seen.begin(), seen.end(), 0);
                const int live = past + r + 1;
                const float *score = now.data() + size_t(r) * keys;
                float lowest = INFINITY;
                for (int j = 0; j < keep; ++j) {
                    int id = result[size_t(r) * keep + j];
                    Check(id >= 0 && id < live && !seen[id], "invalid or duplicate attention position");
                    if (j) Check(result[size_t(r) * keep + j - 1] < id, "unordered attention positions");
                    if (ties) Check(id == j, "boundary tie did not keep lowest positions");
                    seen[id] = 1;
                    lowest = std::min(lowest, score[id]);
                }
                if (!ties) for (int j = 0; j < live; ++j)
                    Check(seen[j] || score[j] <= lowest, "attention TopK omitted a higher score");
            }
        }
    }
    const double l2 = std::sqrt(error / norm), overlap = double(matched) / (rows * keep);
    printf("Prefill rows=%d keys=%d paged=%d scaled=%d topK=%d score L2=%.9g TopK overlap=%.9f\n",
        rows, keys, paged, scaled, keep, l2, overlap);
    Check(l2 < .003 && overlap >= .999, "prefill scores or TopK differ from reference");
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    cudaDeviceProp prop{};
    Cuda(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 10 || (prop.minor != 0 && prop.minor != 3)) return 77;
    try {
        PrefillCase(131, 2053, true, false, 128, 896, 128);
        PrefillCase(131, 2053, true, true, 128, 400, 256);
        PrefillCase(129, 65539, true, true, 2048, 400);
        PrefillCase(131, 32773, true, true, 2048, 400, 128);
        PrefillCase(129, 65539, true, false, 2048, 896, 256);
        PrefillCase(137, 1109, false, false, 128, 128);
        PrefillCase(259, 2053, true, true, 128, 400);
        PrefillCase(259, 2053, true, true, 128, FastllmNaiveIndexerBytes);
        PrefillCase(1025, 8192, true, true, 2048, 400);
        Case(32, 8704, 128, 128, true, false);
        Case(64, 8704, 896, 128, true, false);
        Case(32, 8704, 144, 128);
        Case(64, 8704, 400, 256);
        Case(128, 20480, 144, 128);
        Case(32, 32768, 144, 128, true, true, 4);
        Case(32, 98304, 144, 128, true, true, 4);
        Case(32, 32768, 144, 128, true, true, 8);
        Case(32, 32768, 128, 128, true, false, 4);
        Case(32, 32768, 128, 128, true, false, 8);
        Case(64, 8704, 1680, 128, false);
        Case(8, 8704, 1792, 128, false, false);
        Case(16, 8704, 1792, 128, false, false);
        Case(64, 8704, 1792, 128, false, false);
        Case(128, 8704, 1792, 128, false, false);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
