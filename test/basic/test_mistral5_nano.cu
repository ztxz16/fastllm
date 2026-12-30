// Standalone checks for the fused Nano kernels, without a model checkpoint.
#include "attention.cuh"
#include "batch.cuh"
#include "selection.cuh"
#include "sparse_down.cuh"
#include "grouped_up.cuh"
#include <cstring>
#include "grouped.cuh"
#include "routes.cuh"
#include "lru.cuh"
#ifdef FASTLLM_NANO_SM7X
#include "sm75.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm::mistral5;

static void expect(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

struct Buffers {
    std::vector<void *> blocks;
    template<typename T> T *make(size_t n) {
        T *p;
        check(cudaMallocManaged(&p, n * sizeof(T)));
        blocks.push_back(p);
        return p;
    }
    ~Buffers() { for (auto p : blocks) cudaFree(p); }
};

#ifdef FASTLLM_NANO_SM7X
namespace {
constexpr int M = 1040, N = 133, Width = 512, Pitch = Width + 16;

__global__ void checkRepair(const BF *w, const BF *x, const float *c, int *errors) {
    int i = rowId(), j = blockIdx.y;
    float ref = dot<Width>(w + i * Width, x + j * Pitch);
    if (i % 13 && j % 2) ref = -123.f;
    if (!(threadIdx.x & 31) && c[j * M + i] != ref) atomicAdd(errors, 1);
}

static void testRepair() {
    Buffers b;
    auto w = b.make<BF>(M * Width), x = b.make<BF>(N * Pitch);
    auto c = b.make<float>(M * N);
    auto mask = b.make<unsigned>((M + 31) / 32 + (N + 31) / 32);
    auto tokens = mask + (M + 31) / 32;
    auto rows = b.make<unsigned>(M + 1), cols = b.make<unsigned>(N + 1);
    auto errors = b.make<int>(1);
    *errors = 0;
    std::fill(mask, tokens + (N + 31) / 32, 0u);
    std::fill_n(c, M * N, -123.f);
    std::mt19937 rng(138);
    for (int i = 0; i < M * Width; ++i) w[i] = BF(float(int(rng() % 4096) - 2048) / 511);
    for (int j = 0; j < N * Pitch; ++j) x[j] = BF(float(int(rng() % 4096) - 2048) / 997);
    // Cross the 1024-row scan boundary and the last partial tile on
    // both axes. Untouched elements must retain the original GEMM value.
    for (int i = 0; i < M; i += 13) mask[i >> 5] |= 1u << (i & 31);
    for (int j = 0; j < N; j += 2) tokens[j >> 5] |= 1u << (j & 31);
    ListExceptions<<<1, 64>>>(mask, tokens, M, N, rows, cols);
    RepairProjection<<<11, 128>>>(c, M, N, mask, rows, cols, w, x, Width, Pitch);
    checkRepair<<<dim3(M / 4, N), 128>>>(w, x, c, errors);
    check(cudaDeviceSynchronize());
    expect(!*errors && *rows == 80 && *cols == 67, "BF16 projection repair changed exact dot products");
}
} // namespace
#endif

// Exhaust BF16 bit patterns at representative scales. Probe both sides of
// every E4M3 half-way point in FP32 as well as exact ties and signed zero.
__global__ void checkE4M3(int *errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = float(__ushort_as_bfloat16(i));
    float scale = __uint_as_float((127 + int(blockIdx.y) * 8 - 16) << 23);
    if (i >= 65536) {
        i -= 65536;
        if (i >= 126 * 3) return;
        __nv_fp8_e4m3 a{}, b{};
        a.__x = i / 3;
        b.__x = i / 3 + 1;
        unsigned mid = __float_as_uint((float(a) + float(b)) * .5f);
        x = __uint_as_float(mid + (i % 3) - 1) * scale;
    }
    BF ref = BF(float(__nv_fp8_e4m3(x / scale)) * scale);
    BF got = fp8(x, scale);
    if (__bfloat16_as_ushort(ref) != __bfloat16_as_ushort(got)) atomicAdd(errors, 1);
}

static void testE4M3() {
    Buffers b;
    auto *errors = b.make<int>(1);
    *errors = 0;
    checkE4M3<<<dim3(258, 5), 256>>>(errors);
    check(cudaDeviceSynchronize());
    expect(*errors == 0, "E4M3 saturation and rounding");
}

static void testSelection() {
    Buffers b;
    Work w{};
    w.position = b.make<int>(1);
    w.indices = b.make<int>(Top);
    w.scores = b.make<unsigned>(8193);
    std::mt19937 rng(71);
    for (int n : {Top, Top + 1, 2113, 4096, 8193}) {
        for (unsigned mask : {0u, 127u, 0xffffffffu}) {
            *w.position = n - 1;
            std::fill_n(w.indices, Top, -1);
            for (int j = 0; j < n; ++j) w.scores[j] = rng() & mask;
            std::vector<int> ref(n);
            std::iota(ref.begin(), ref.end(), 0);
            std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) { return w.scores[a] > w.scores[b]; });
            ref.resize(Top);
            std::sort(ref.begin(), ref.end());
            SelectPositions<<<1, 256>>>(w);
            check(cudaDeviceSynchronize());
            for (int j = 0; j < Top; ++j)
                expect(w.indices[j] == (n > Top ? ref[j] : -1), "incorrect sparse selection or tie order");
        }
    }
}

static void testParallelSelection() {
    constexpr int width = 2, rows = 4, capacity = MaxRanges * RangeKeys;
    Buffers b;
    Work w{};
    w.capacity = capacity;
    w.indices = b.make<int>(rows * Top);
    w.scores = b.make<unsigned>(rows * capacity);
    w.parts = b.make<float>(rows * AttnHeads * Splits * (Head + 2));
    AttentionBatch batch{};
    batch.width = width;
    int *pos = b.make<int>(2);
    pos[0] = Top - 1;
    pos[1] = capacity - width;
    for (int i = 0; i < 2; ++i) batch.spans[i].position = pos + i;
    std::mt19937 rng(72);
    for (unsigned mask : {0u, 255u, 0xffff0000u, 0xffffffffu}) {
        std::fill_n(w.indices, rows * Top, -1);
        for (int i = 0; i < rows * capacity; ++i) w.scores[i] = rng() & mask;
        selectTiles(w, capacity, nullptr, 0, rows, batch);
        check(cudaDeviceSynchronize());
        std::vector<int> selected(w.indices, w.indices + rows * Top);
        std::fill_n(w.indices, rows * Top, -1);
        selectTiles<true>(w, capacity, nullptr, 0, rows, batch);
        check(cudaDeviceSynchronize());
        expect(std::equal(selected.begin(), selected.end(), w.indices), "compacted top-k with ties");
        for (int i = 0; i < rows; ++i) {
            int n = pos[i / width] + i % width + 1;
            const auto *keys = w.scores + size_t(i) * capacity;
            std::vector<int> ref(n);
            std::iota(ref.begin(), ref.end(), 0);
            std::partial_sort(ref.begin(), ref.begin() + Top, ref.end(), [&](int x, int y) {
                return keys[x] == keys[y] ? x < y : keys[x] > keys[y];
            });
            std::sort(ref.begin(), ref.begin() + Top);
            for (int j = 0; j < Top; ++j)
                expect(w.indices[i * Top + j] == (n > Top ? ref[j] : -1), "parallel causal top-k");
        }
    }
}

static void testPackedIndex() {
    constexpr int width = 3, rows = 6, cap = Top + 113;
    Buffers b;
    Work w{};
    w.capacity = cap;
    w.position = b.make<int>(1);
    w.projected = b.make<BF>(rows * GDP);
    w.scores = b.make<unsigned>(rows * cap);
    AttentionBatch batch{};
    batch.width = width;
    int *pos = b.make<int>(2);
    pos[0] = Top - 1;
    pos[1] = cap - width;
    std::mt19937 rng(730);
    auto value = [&] { return BF(float(int(rng() % 65536) - 32768) / 32768.f); };
    for (int i = 0; i < rows * GDP; ++i) w.projected[i] = value();
    BF *packed[2], *plain[2];
    for (int i = 0; i < 2; ++i) {
        auto *keys = b.make<BF>(cap * Index);
        plain[i] = keys;
        packed[i] = b.make<BF>(cap * Index);
        batch.spans[i] = {pos + i, keys, nullptr};
        for (int j = 0; j < cap * Index; ++j) {
            int a = j % Index;
            int offset = (a % 8) * 16 + a % 32 / 8 * 4 + a / 32;
            packed[i][j - a + offset] = keys[j] = value();
        }
    }
    check(cudaMemset(w.scores, 0, rows * cap * sizeof(unsigned)));
    IndexScores<<<dim3(16, 1, rows), 128>>>(w, nullptr, 0, batch);
    check(cudaDeviceSynchronize());
    std::vector<unsigned> reference(w.scores, w.scores + rows * cap);
    check(cudaMemset(w.scores, 0, rows * cap * sizeof(unsigned)));
    TiledIndex<1><<<dim3(width, 32, 2), 128>>>(w, nullptr, 0, width, batch);
    check(cudaDeviceSynchronize());
    expect(std::equal(reference.begin(), reference.end(), w.scores), "multi-lane index scores");
    for (int i = 0; i < 2; ++i) batch.spans[i].index = packed[i];
    check(cudaMemset(w.scores, 0, rows * cap * sizeof(unsigned)));
    TiledIndex<2, GDP, true><<<dim3(2, 32, 2), 128>>>(w, nullptr, 0, width, batch);
    check(cudaDeviceSynchronize());
    expect(std::equal(reference.begin(), reference.end(), w.scores), "packed multi-lane index scores");
    // The same grid handles different per-request prefix lengths. Compare
    // with independently launched, uncompressed single-request lookups.
    auto *plan = b.make<VerifyPlan>(1);
    batch.width = 1;
    batch.plan = plan;
    for (int split : {3, 5, 4}) {
        // On Windows the CPU cannot read managed memory during a launch.
        VerifyPlan local{};
        local.offsets[1] = split;
        local.offsets[2] = rows;
        for (int j = 0; j < rows; ++j) local.owner[j] = int(j >= split);
        *plan = local;
        check(cudaMemset(w.scores, 0, rows * cap * sizeof(unsigned)));
        for (int j = 0; j < 2; ++j) {
            Work part = w;
            part.position = pos + j;
            part.projected += local.offsets[j] * GDP;
            part.scores += local.offsets[j] * cap;
            IndexScores<<<dim3(16, 1, local.size(j)), 128>>>(part, plain[j], 0);
        }
        check(cudaDeviceSynchronize());
        std::copy_n(w.scores, rows * cap, reference.begin());
        check(cudaMemset(w.scores, 0, rows * cap * sizeof(unsigned)));
        TiledIndex<1, GDP, true><<<dim3(1, 32, rows), 128>>>(w, nullptr, 0, 1, batch);
        check(cudaDeviceSynchronize());
        expect(std::equal(reference.begin(), reference.end(), w.scores), "variable-width index scores");
    }
}
template<int N, int Dim>
__global__ void checkPackedDot(BF *w, unsigned char *packed, BF *out, int rows) {
    int r = rowId();
    if (r >= rows) return;
    denseDot<N, Dim>(w, nullptr, r, rows, w, Dim, out, rows);
    denseDot<N, Dim>(w, packed, r, rows, w, Dim, out + N * rows, rows);
}

static void testDensePack() {
    // Include a partial 128-row tile, zero blocks and all finite E4M3 magnitudes.
    constexpr int rows = 193, cols = 768;
    Buffers b;
    BF *x = b.make<BF>(rows * cols);
    auto *packed = b.make<unsigned char>(packedBytes(rows, cols));
    for (int i = 0; i < rows * cols; ++i) {
        __nv_fp8_e4m3 q;
        q.__x = (i % 127) | ((i / 127 % 2) << 7);
        float s = std::ldexp(1.f, (i / 32) % 22 - 16);
        x[i] = i / 32 % 13 ? BF(float(q) * s) : BF(0.f);
    }
    PackDense<<<(rows * cols / 8 + 255) / 256, 256>>>(x, packed, rows, cols);
    auto compare = [&]<int N>() {
        BF *out = b.make<BF>(2 * N * rows);
        checkPackedDot<N, cols><<<(rows + 3) / 4, 128>>>(x, packed, out, rows);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < rows * N; ++i)
            expect(float(out[i]) == float(out[rows * N + i]), "packed decode projection");
    };
    compare.operator()<1>();
    compare.operator()<6>();
    compare.operator()<8>();
    compare.operator()<9>();
    compare.operator()<12>();
    compare.operator()<16>();
    check(cudaDeviceSynchronize());
    for (int i = 0; i < rows * cols; ++i) {
        int r = i / cols, k = i % cols / 32;
        int tile = r / 128 * (cols / 128) + k / 4;
        int pos = ((tile * 32 + r % 32) * 4 + r % 128 / 32) * 4 + k % 4;
        __nv_fp8_e4m3 q;
        q.__x = packed[i];
        expect(std::ldexp(float(q), packed[rows * cols + pos] - 127) == float(x[i]), "MXFP8 round trip");
    }
    auto *bad = b.make<int>(1);
    *bad = 0;
    constexpr int blocks = (rows * cols / 8 + 255) / 256;
    ExpandDense<true><<<blocks, 256>>>(packed, x, rows, cols, 0, rows, bad);
    auto *slice = b.make<BF>((rows - 97) * cols);
    ExpandDense<<<blocks, 256>>>(packed, slice, rows, cols, 97, rows - 97);
    check(cudaDeviceSynchronize());
    expect(!*bad && std::equal(slice, slice + (rows - 97) * cols, x + 97 * cols),
           "lossless dense slice");
    x[0] = BF(1.f);
    ExpandDense<true><<<blocks, 256>>>(packed, x, rows, cols, 0, rows, bad);
    check(cudaDeviceSynchronize());
    expect(*bad, "reject inexact dense packing");
}

static void testPeerPrefix() {
    // Replay the same two transfer kernels without requiring a second GPU.
    // A logit comparison alone cannot detect copies of unused suffix rows.
    constexpr int rows = 640, limit = rows + 65, width = 2 * Head;
    Buffers b;
    Layer l{};
    l.hot = rows + 3;
    l.kvStride = 2 * width;
    l.kv = b.make<BF>(l.hot * l.kvStride) + (l.hot - 1) * l.kvStride;
    l.cold = b.make<BF>((limit - l.hot) * width);
    l.index = b.make<BF>(limit * Index);
    auto kvRow = [&](int i) {
        return i < l.hot ? l.kv - i * l.kvStride : l.cold + (i - l.hot) * width;
    };
    for (int i = 0; i < limit; ++i) {
        std::fill_n(kvRow(i), width, BF(1 + i % 251));
        std::fill_n(l.index + i * Index, Index, BF(-1 - i % 251));
    }
    auto position = b.make<int>(1);
    auto data = b.make<BF>(limit * CacheRow);
    auto keys = b.make<BF>(limit * Index);
    cudaStream_t s = cudaStreamPerThread;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    pullAttention<true>(data, l, limit, position, rows, s);
    pullAttention<false>(keys, l, limit, position, rows, s);
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int prefix : {limit - rows, 0, 7}) {
        *position = prefix;
        std::fill_n(data, limit * CacheRow, BF(0));
        std::fill_n(keys, limit * Index, BF(0));
        check(cudaGraphLaunch(exec, s));
        check(cudaStreamSynchronize(s));
        for (int i = 0; i < limit; ++i) {
            auto verify = [&](const BF *dst, const BF *src, int count) {
                if (i < prefix + rows) return std::equal(src, src + count, dst);
                return std::all_of(dst, dst + count, [](BF x) { return float(x) == 0.f; });
            };
            expect(verify(data + (limit - 1 - i) * width, kvRow(i), width), "peer KV prefix");
            expect(verify(data + limit * width + i * Index, l.index + i * Index, Index), "peer index prefix");
            expect(verify(keys + i * Index, l.index + i * Index, Index), "index-only prefix");
        }
    }
    check(cudaGraphExecDestroy(exec));
}

static void testPrefillAttention() {
    // Cross the Top boundary mid-warp, then leave an incomplete query group.
    constexpr int n = 7, capacity = Top + n;
    Buffers b;
    Work w{};
    Layer l{};
    w.position = b.make<int>(1);
    *w.position = Top - 2;
    w.capacity = capacity;
    w.projected = b.make<BF>(n * GDP);
    w.indices = b.make<int>(n * Top);
    w.scores = b.make<unsigned>(n * capacity);
    w.parts = b.make<float>(n * AttnHeads * Splits * (Head + 2));
    w.mix = b.make<BF>(n * Queries);
    l.index = b.make<BF>(capacity * Index);
    l.kvStride = 4 * Head;
    l.hot = capacity;
    l.kv = b.make<BF>(capacity * l.kvStride) + (capacity - 1) * l.kvStride;
    std::mt19937 rng(503);
    auto fill = [&](BF *p, int size) {
        for (int i = 0; i < size; ++i) p[i] = BF(float(int(rng() % 9) - 4) / 8.f);
    };
    fill(w.projected, n * GDP);
    fill(l.index, capacity * Index);
    fill(l.kv - (capacity - 1) * l.kvStride, capacity * l.kvStride);
    auto run = [&](bool tensor) {
        check(cudaMemset(w.scores, 0, n * capacity * sizeof(unsigned)));
#ifdef FASTLLM_NANO_SM7X
        if (tensor) TiledIndex<3><<<dim3((n + 2) / 3, 128), 128>>>(w, l.index, 0, n);
#else
        if (tensor) PrefillIndex<<<dim3(5, indexGroups(n)), 128>>>(w, l.index, 0, n);
#endif
        else IndexScores<<<dim3(5, 1, n), 128>>>(w, l.index, 0);
        SelectPositions<<<dim3(1, 1, n), 256>>>(w);
#ifdef FASTLLM_NANO_SM7X
        if (tensor) SharedAttention<8><<<dim3(Splits, AttnHeads / 8, n), SharedThreads>>>(w, l, 0);
#else
        if (tensor) PrefillAttention<false><<<dim3(Splits, 1, n), 128>>>(w, l, 0);
#endif
        else AttentionTiles<<<dim3(Splits, AttnHeads, n), Head>>>(w, l, 0);
        AttentionMerge<<<dim3(AttnHeads, 1, n), Head>>>(w, 0);
        check(cudaDeviceSynchronize());
    };
    run(false);
    std::vector<unsigned> scores(w.scores, w.scores + n * capacity);
    std::vector<BF> mix(w.mix, w.mix + n * Queries);
#ifndef FASTLLM_NANO_SM7X
    // Production Decode uses one CTA for all heads on wide batches.
    // Compare the FP32 partials, before the final BF16 and E4M3 rounds.
    {
        constexpr int size = n * AttnHeads * Splits * (Head + 2);
        std::vector<float> parts(w.parts, w.parts + size);
        check(cudaMemset(w.parts, 0xff, size * sizeof(float)));
        SharedAttention<AttnHeads, 128><<<dim3(Splits, 1, n), 128>>>(w, l, 0);
        check(cudaDeviceSynchronize());
        expect(!std::memcmp(parts.data(), w.parts, size * sizeof(float)), "wide attention partials");
    }
#endif
    run(true);
    expect(std::equal(scores.begin(), scores.end(), w.scores), "tensor index or causal mask");
    double error = 0, power = 0;
    for (int i = 0; i < n * Queries; ++i) {
        double delta = float(mix[i]) - float(w.mix[i]);
        error += delta * delta;
        power += double(float(mix[i])) * float(mix[i]);
    }
    std::cout << "Sparse attention relative L2 " << std::sqrt(error / power) << '\n';
    expect(power > 0 && error < 1.e-5 * power, "tensor sparse attention");

#ifndef FASTLLM_NANO_SM7X
    // Replay a partially filled bucket with two untouched rows. Compare
    // every FP32 tile before merging, including both sides of Top.
    Layer packed = l;
    BF *scratch = b.make<BF>(capacity * 2 * Head);
    check(cudaMemset(scratch, 0, capacity * 2 * Head * sizeof(BF)));
    packed.kvStride = 2 * Head;
    packed.kv = scratch + (capacity - 1) * packed.kvStride;
    std::vector<float> parts(w.parts, w.parts + n * AttnHeads * Splits * (Head + 2));
    check(cudaMemset(w.parts, 0xff, parts.size() * sizeof(float)));
    CompactKV<<<capacity, 2 * Head / 8>>>(scratch, l, capacity, w.position, n);
    PrefillAttention<true><<<dim3(Splits, 1, n), 256>>>(w, packed, 0);
    check(cudaDeviceSynchronize());
    expect(!std::memcmp(parts.data(), w.parts, parts.size() * sizeof(float)), "compact attention partials");
    for (int i = 0; i < capacity; ++i) {
        BF *row = packed.kv - i * packed.kvStride;
        if (i < *w.position + n)
            expect(!std::memcmp(row, l.kv - i * l.kvStride, 2 * Head * sizeof(BF)), "compact KV row");
        else
            for (int j = 0; j < 2 * Head; ++j) expect(float(row[j]) == 0.f, "compact KV causal bound");
    }
#endif

    // Reuse the selection plane without clearing it. Several rows reference
    // the same cold positions on either side of the top-k boundary.
    l.hot = Top / 2;
    l.cold = b.make<BF>((capacity - l.hot) * 2 * Head);
    for (int i = l.hot; i < capacity; ++i)
        std::copy_n(l.kv - i * l.kvStride, 2 * Head, l.cold + (i - l.hot) * 2 * Head);
    w.stage = b.make<BF>(n * Top * 2 * Head);
    MarkCold<<<dim3((Top + 255) / 256, n), 256>>>(w, l.hot);
    GatherCold<<<dim3(Top, 1, n), 2 * Head / 8>>>(w, l, 0, w.scores);
    AttentionTiles<<<dim3(Splits, AttnHeads, n), Head>>>(w, l, 0, {}, w.scores);
    AttentionMerge<<<dim3(AttnHeads, 1, n), Head>>>(w, 0);
    check(cudaDeviceSynchronize());
    expect(std::equal(mix.begin(), mix.end(), w.mix), "shared cold attention");

    // Far positions alias the same slots as the most recent ones. Only
    // the latter are eligible for promotion across verification graphs.
    constexpr int window = 37;
    l.recent = {b.make<BF>(window * 2 * Head), b.make<int>(window), window};
    std::fill_n(l.recent.tags, window, 0);
    for (int pass = 0; pass < 2; ++pass) {
        GatherCold<<<dim3(Top, 1, n), 2 * Head / 8>>>(w, l, 0, w.scores);
        AttentionTiles<<<dim3(Splits, AttnHeads, n), Head>>>(w, l, 0, {}, w.scores);
        AttentionMerge<<<dim3(AttnHeads, 1, n), Head>>>(w, 0);
        check(cudaDeviceSynchronize());
        expect(std::equal(mix.begin(), mix.end(), w.mix), "recent vs staged attention");
    }
    // Rejected proposals leave a stale suffix. A rewrite at the same
    // position must replace the cached data even on a previous tag hit.
    int pos = *w.position;
    expect(l.recent.tags[pos % window] == pos + 1, "promote selected KV");
    for (float x : {1.f, -2.f}) {
        std::fill_n(w.projected + Queries, 2 * Head, BF(x));
        SparseCache<<<4, Experts>>>(w, l);
        check(cudaDeviceSynchronize());
        auto recent = l.recent.data + (pos % window) * 2 * Head;
        auto cold = l.cold + (pos - l.hot) * 2 * Head;
        expect(float(recent[0]) == x && std::equal(cold, cold + 2 * Head, recent), "rewrite after rollback");
    }
}

static void testColdBatch() {
    // Four lanes of three rows need two passes through the eight-row stage.
    // The lanes cross the hot and top-k boundaries at different positions.
    constexpr int width = 3, rows = 4 * width, capacity = Top + 32, hot = Top - 4;
    Buffers b;
    Layer l{};
    l.hot = capacity;
    l.kvStride = 2 * Head;
    Work w{};
    w.capacity = capacity;
    w.indices = b.make<int>(rows * Top);
    w.scores = b.make<unsigned>(rows * capacity);
    w.parts = b.make<float>(rows * AttnHeads * Splits * (Head + 2));
    w.mix = b.make<BF>(rows * Queries);
    w.projected = b.make<BF>(rows * GDP);
    w.stage = b.make<BF>(StageRows * Top * 2 * Head);
    AttentionBatch lanes{};
    lanes.width = width;
    auto pos = b.make<int>(4);
    std::mt19937 rng(357);
    auto fill = [&](BF *p, int count) {
        for (int i = 0; i < count; ++i) p[i] = BF(float(int(rng() % 17) - 8) / 8.f);
    };
    fill(w.projected, rows * GDP);
    for (int j = 0; j < 4; ++j) {
        pos[j] = hot - 1 + j * 9;
        auto &span = lanes.spans[j];
        span.position = pos + j;
        auto base = b.make<BF>(capacity * l.kvStride);
        fill(base, capacity * l.kvStride);
        span.kv = base + (capacity - 1) * l.kvStride;
        span.cold = b.make<BF>((capacity - hot) * l.kvStride);
        for (int i = hot; i < capacity; ++i)
            std::copy_n(span.kv - i * l.kvStride, l.kvStride, span.cold + (i - hot) * l.kvStride);
        if (j % 2) {
            span.recent = {b.make<BF>(7 * l.kvStride), b.make<int>(7), 7};
            std::fill_n(span.recent.tags, 7, 0);
        }
        for (int i = 0; i < width; ++i)
            std::iota(w.indices + (j * width + i) * Top, w.indices + (j * width + i + 1) * Top,
                      std::max(0, pos[j] + i + 1 - Top));
    }
    AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head>>>(w, l, 0, lanes);
    AttentionMerge<<<dim3(AttnHeads, 1, rows), Head>>>(w, 0, lanes);
    check(cudaDeviceSynchronize());
    std::vector<BF> reference(w.mix, w.mix + rows * Queries);
    l.hot = hot;
    for (int pass = 0; pass < 2; ++pass) {
        MarkCold<<<dim3(Top / 256, rows), 256>>>(w, hot, lanes);
        constexpr int step = StageRows / width * width;
        for (int i = 0; i < rows; i += step) {
            GatherCold<<<dim3(Top, 1, step), 2 * Head / 8>>>(w, l, i, w.scores, lanes);
            SharedAttention<4><<<dim3(Splits, AttnHeads / 4, step), SharedThreads>>>(w, l, i, lanes, w.scores);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, rows), Head>>>(w, 0, lanes);
        check(cudaDeviceSynchronize());
        expect(std::equal(reference.begin(), reference.end(), w.mix), "isolated cold batch attention");
    }
}

static void testIndexBatch() {
    // Compare a wide score plane with the original 64-row scratch reuse,
    // including a nonzero offset, uneven tail and the first indexed query.
    constexpr int first = ProjectionRows, span = 2 * ProjectionRows + 3, capacity = Top + span;
    Buffers b;
    Work w{};
    w.position = b.make<int>(1);
    *w.position = Top - first - 2;
    w.capacity = capacity;
    w.projected = b.make<BF>((first + span) * GDP);
    w.indices = b.make<int>((first + span) * Top);
    w.scores = b.make<unsigned>(span * capacity);
    BF *keys = b.make<BF>(capacity * Index);
    std::mt19937 rng(101);
    for (int i = 0; i < capacity * Index; ++i) keys[i] = BF(float(int(rng() % 7) - 3));
    for (int t = first; t < first + span; ++t)
        for (int i = QKV; i < Sparse; ++i) w.projected[t * GDP + i] = BF(float(int(rng() % 9) - 4));
#ifndef FASTLLM_NANO_SM7X
    // Compare both halves of the warp tile with four-token launches.
    // With all-negative mixing weights, a zero ReLU output produces
    // negative zero in the MMA path. Preserve its exact score key.
    int negative = first + IndexTokens;
    std::fill_n(w.projected + negative * GDP + QKV, 4 * Index, BF(0.f));
    std::fill_n(w.projected + negative * GDP + QKV + 5 * Index, 4, BF(-1.f));
    auto score = [&](int group) {
        check(cudaMemset(w.scores, 0, span * capacity * sizeof(unsigned)));
        for (int offset = 0; offset < span; offset += group) {
            Work part = w;
            part.scores += offset * capacity;
            int n = std::min(group, span - offset);
            PrefillIndex<<<dim3(8, indexGroups(n)), 128>>>(part, keys, first + offset, n);
        }
        check(cudaDeviceSynchronize());
    };
    score(4);
    std::vector<unsigned> scores(w.scores, w.scores + span * capacity);
    score(span);
    expect(std::equal(scores.begin(), scores.end(), w.scores), "index scores across warp tiles");
#endif
    auto run = [&](int group) {
        check(cudaMemset(w.indices, 0xff, (first + span) * Top * sizeof(int)));
        for (int at = first; at < first + span; at += group) {
            int n = std::min(group, first + span - at);
#ifdef FASTLLM_NANO_SM7X
            TiledIndex<3><<<dim3((n + 2) / 3, 128), 128>>>(w, keys, at, n);
#else
            PrefillIndex<<<dim3(8, indexGroups(n)), 128>>>(w, keys, at, n);
#endif
            SelectPositions<<<dim3(1, 1, n), 256>>>(w, at);
        }
        check(cudaDeviceSynchronize());
    };
    run(ProjectionRows);
    std::vector<int> ref(w.indices, w.indices + (first + span) * Top);
    run(span);
    expect(std::equal(ref.begin(), ref.end(), w.indices), "wide sparse index selection");
    constexpr int pitch = IndexPitch;
    BF *queries = b.make<BF>((first + span) * pitch);
    for (int i = first; i < first + span; ++i)
        std::copy_n(w.projected + i * GDP + QKV, Sparse - QKV, queries + i * pitch);
    check(cudaMemset(w.indices, 0xff, (first + span) * Top * sizeof(int)));
#ifdef FASTLLM_NANO_SM7X
    BF *packed = b.make<BF>(capacity * Index);
    for (int r = 0; r < capacity; ++r)
        for (int i = 0; i < Index; ++i)
            packed[r * Index + i % 8 * 16 + i % 32 / 8 * 4 + i / 32] = keys[r * Index + i];
    check(cudaMemset(w.indices, 0xff, (first + span) * Top * sizeof(int)));
    TiledIndex<1, GDP, true, 4><<<dim3(span, 256), 96>>>(w, packed, first, span);
    SelectPositions<<<dim3(1, 1, span), 256>>>(w, first);
    check(cudaDeviceSynchronize());
    expect(std::equal(ref.begin(), ref.end(), w.indices), "four-lane sparse index selection");
    check(cudaMemset(w.indices, 0xff, (first + span) * Top * sizeof(int)));
    w.projected = queries;
    TiledIndex<2, pitch, true><<<dim3((span + 1) / 2, 128), 128>>>(w, packed, first, span);
#else
    w.projected = queries;
    PrefillIndex<pitch><<<dim3(8, indexGroups(span)), 128>>>(w, keys, first, span);
#endif
    SelectPositions<<<dim3(1, 1, span), 256>>>(w, first);
    check(cudaDeviceSynchronize());
    expect(std::equal(ref.begin(), ref.end(), w.indices), "peer index query pitch and odd tail");
}

static void testRouterAndCache() {
    Buffers b;
    Work w{};
    Layer l{};
    w.routes = b.make<int>(Selected);
    w.weights = b.make<float>(Selected);
    w.router = b.make<float>(Experts);
    l.routerBias = b.make<float>(Experts);
    w.position = b.make<int>(1);
    *w.position = 0;
    w.projected = b.make<BF>(Sparse);
    std::fill_n(w.projected, Sparse, BF(1.f));
    l.kv = b.make<BF>(CacheRow);
    l.index = l.kv + 2 * Head;
    l.hot = 1;
    l.indexKNorm = b.make<BF>(Index);
    l.indexKBias = b.make<BF>(Index);
    std::fill_n(l.indexKNorm, Index, BF(1.f));
    std::fill_n(l.indexKBias, Index, BF(-.5f));
    std::vector<int> order(Experts);
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) {
        w.router[i] = float(i % 13) - 7.f;
        l.routerBias[i] = (i % 19 == 0) ? .45f : 0.f;
    }
    auto prob = [&](int i) { return 1.f / (1.f + std::exp(-w.router[i])); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return prob(a) + l.routerBias[a] > prob(b) + l.routerBias[b];
    });
    SparseCache<<<10, Experts>>>(w, l);
    check(cudaDeviceSynchronize());
    float total = 0.f;
    for (int j = 0; j < Selected; ++j) total += prob(order[j]);
    for (int j = 0; j < Selected; ++j) {
        expect(w.routes[j] == order[j], "biased routing");
        expect(std::abs(w.weights[j] - 3.16f * prob(order[j]) / total) < 1.e-6f, "unbiased routing weights");
    }
    for (int i = 0; i < CacheRow; ++i)
        expect(float(l.kv[i]) == (i < 2 * Head ? 1.f : -.5f), "sparse KV or normalized index key");

    // Two zero scores in different warps, followed by tied negative
    // scores. Non-finite corrected scores are excluded from both groups.
    std::fill_n(w.router, Experts, 0.f);
    std::fill_n(l.routerBias, Experts, -1.5f);
    l.routerBias[0] = NAN;
    l.routerBias[1] = INFINITY;
    l.routerBias[8] = l.routerBias[137] = -.5f;
    SparseCache<<<10, Experts>>>(w, l);
    check(cudaDeviceSynchronize());
    int expected[] = {8, 137, 2, 3, 4, 5, 6, 7, 9, 10};
    for (int j = 0; j < Selected; ++j) {
        expect(w.routes[j] == expected[j], "negative router scores and ties");
        expect(std::abs(w.weights[j] - 3.16f / Selected) < 1.e-6f, "tied router weights");
    }
}

__global__ void expertRow(const unsigned char *w, const unsigned char *s, const BF *x, float *y) {
    float value = expertDot<Latent>(w, s, x, 0);
    if (!threadIdx.x) *y = value;
}

static void testExpert() {
    Buffers b;
    auto w = b.make<unsigned char>(Latent / 2);
    auto s = b.make<unsigned char>(Latent / 32);
    auto x = b.make<BF>(Latent);
    auto y = b.make<float>(1);
    const float lut[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float ref = 0.f;
    for (int i = 0; i < Latent; ++i) {
        if (!(i % 32)) s[i / 32] = 125 + (i / 32) % 5;
        if (!(i % 2)) w[i / 2] = (i * 37 + i / 2) % 256;
        int nibble = (w[i / 2] >> (4 * (i % 2))) & 15;
        x[i] = BF(float(i % 11 - 5));
        ref += float(x[i]) * std::ldexp(lut[nibble & 7], int(s[i / 32]) - 127) * (nibble < 8 ? 1.f : -1.f);
    }
    expertRow<<<1, 32>>>(w, s, x, y);
    check(cudaDeviceSynchronize());
    expect(*y == ref, "MXFP4 packing or scale");
}

// Mirror both launch widths used by the cache. The tile is updated in
// place, including duplicates and cache hits that must not be evicted.
template<int Threads, int Queries>
__global__ void resolve(fastllm::mistral5::cuda::ExpertCacheView v, int *routes, int *out, int count = Queries) {
    fastllm::mistral5::cuda::expert_cache_detail::LruEnsureBlock<Threads, Queries>(
        v, routes, count, out, out + Experts, out + 2 * Experts);
}

static void testExpertLRU() {
    Buffers b;
    auto *keys = b.make<int>(Experts), *slots = b.make<int>(Experts);
    auto *age = b.make<unsigned long long>(Experts + 1);
    auto *routes = b.make<int>(Experts), *out = b.make<int>(2 * Experts + 1);
    auto *active = b.make<int>(1);
    std::fill_n(keys, Experts, -1);
    std::fill_n(slots, Experts, -1);
    std::fill_n(age, Experts + 1, 0);
    fastllm::mistral5::cuda::ExpertCacheView v{keys, slots, age, age + Experts, nullptr, nullptr, Experts, active};
    *active = Selected;
    for (int i = 0; i < Selected; ++i) keys[i] = slots[i] = i;
    std::fill_n(routes, Selected, 0);
    routes[1] = routes[2] = Experts - 1;
    resolve<128, Selected><<<1, 128>>>(v, routes, out);
    check(cudaDeviceSynchronize());
    expect(out[2 * Experts] == 1 && out[0] == Experts - 1 && out[Experts] == 1, "LRU victim");
    expect(routes[1] == 1 && routes[2] == 1 && keys[1] == -1 && keys[0] == 0, "LRU duplicate");
    *active = Experts;
    std::iota(routes, routes + Experts, 0);
    resolve<256, Experts><<<1, 256>>>(v, routes, out);
    check(cudaDeviceSynchronize());
    expect(out[2 * Experts] == Experts - Selected, "LRU elastic expansion");
    for (int i = 0; i < Experts; ++i)
        expect(unsigned(routes[i]) < Experts && slots[routes[i]] == i && keys[i] == routes[i], "LRU mapping");
}

static void testPlacement() {
    for (int slots : {Selected, 73, 347, Experts - 1, Experts}) {
        for (int local : {0, 1, slots / 2, slots - 1, slots}) {
            Placement p{local, slots, slots + 9, 37};
            int here = 0, peer = 0;
            for (int i = 0; i < slots; ++i) {
                int id = p.locate(i);
                if (id < 0) expect(~id == peer++, "contiguous peer expert records");
                else expect(id == here++, "contiguous local expert records");
            }
            expect(here == local && peer == slots - local, "expert placement split");
            for (int i = slots; i < Experts; ++i)
                expect(p.locate(i) == p.firstLoan + (i - slots) * p.stride, "local interleaved loan");
        }
    }
}

static void testHybridRoutes() {
    Buffers b;
    constexpr int rows = 4096 * Selected, slots = 73, unique = 215;
    Work w{};
    w.routes = b.make<int>(rows);
    w.order = b.make<int>(rows);
    w.jobs = b.make<Job>(maxJobs(rows));
    w.numJobs = b.make<int>(1);
    w.sorted = b.make<int>(3 * Experts);
    auto *keys = b.make<int>(Experts), *ids = b.make<int>(slots);
    auto *age = b.make<unsigned long long>(slots + 3);
    auto *out = b.make<int>(2 * Experts + 1);
    std::fill_n(keys, Experts, -1);
    std::fill_n(age, slots + 3, 0);
    for (int i = 0; i < slots; ++i) keys[ids[i] = 2 * i] = i;
    fastllm::mistral5::cuda::ExpertCacheView view{keys, ids, age, age + slots, age + slots + 1, age + slots + 2, slots};
    // One very long expert plus small tails, hits and unused padding.
    for (int i = 0; i < rows; ++i) w.routes[i] = i < unique ? i : 1;
    SortRoutes<<<1, Experts>>>(w, rows, keys, view.hitCount);
    std::vector<int> seen(rows);
    for (int start = 0; start < Experts; start += slots) {
        int n = std::min(slots, Experts - start);
        resolve<256, Experts><<<1, 256>>>(view, w.sorted + start, out, n);
        GroupRoutes<<<1, Experts>>>(w.sorted + start, n, w.jobs, w.numJobs);
        check(cudaDeviceSynchronize());
        expect(*w.numJobs <= maxJobs(rows, n), "hybrid job overflow");
        for (int j = 0; j < *w.numJobs; ++j) {
            Job job = w.jobs[j];
            expect(unsigned(job.expert) < slots && job.count > 0 && job.count <= TensorGroup &&
                   job.first >= 0 && job.first + job.count <= rows, "invalid hybrid tile");
            for (int i = 0; i < job.count; ++i) {
                int route = w.order[job.first + i];
                expect(unsigned(route) < rows && w.routes[route] == ids[job.expert] && !seen[route]++,
                       "wrong expert or duplicate hybrid route");
            }
        }
    }
    expect(std::count(seen.begin(), seen.end(), 1) == rows, "missing hybrid route");
    expect(*view.missCount == unique - slots && *view.hitCount + *view.missCount == rows,
           "hybrid duplicate and padding accounting");
}
__global__ void resolveWave(fastllm::mistral5::cuda::ExpertCacheView v, int *routes, int count, int *out) {
    fastllm::mistral5::cuda::expert_cache_detail::LruEnsureBlock<256, Experts>(
        v, routes, count, out, out + Experts, out + 2 * Experts);
}

static void testExpertWaves() {
    Buffers b;
    Work w{};
    constexpr int rows = MaxPrefill * Selected;
    w.routes = b.make<int>(rows);
    w.order = b.make<int>(rows);
    w.sorted = b.make<int>(2 * Experts);
    w.jobs = b.make<Job>(maxJobs(rows));
    w.numJobs = b.make<int>(1);
    auto *keys = b.make<int>(Experts), *slots = b.make<int>(Experts);
    auto *age = b.make<unsigned long long>(Experts + 1);
    auto *stats = b.make<unsigned long long>(2);
    auto *out = b.make<int>(2 * Experts + 1);
    for (int active : {Selected, 109}) {
        for (int n : {2 * Selected, rows}) {
            std::fill_n(keys, Experts, -1);
            std::fill_n(slots, Experts, -1);
            std::fill_n(age, Experts + 1, 0);
            std::fill_n(stats, 2, 0);
            for (int i = 0; i < active; ++i) keys[i] = slots[i] = i;
            fastllm::mistral5::cuda::ExpertCacheView v{keys, slots, age, age + Experts, stats, stats + 1, active};
            std::vector<int> ids(n), seen(n);
            for (int i = 0; i < n; ++i) w.routes[i] = ids[i] = i < Experts ? i : i % Selected;
            const int wave = active / 3;
            SortRoutes<true><<<1, Experts>>>(w, n, keys, stats, age, wave);
            std::vector<std::pair<int, int>> previous;
            for (int first = 0; first < std::min(n, Experts); first += wave) {
                int count = std::min(wave, std::min(n, Experts) - first);
                resolveWave<<<1, 256>>>(v, w.routes + first, count, out);
                ExpertJobs<<<1, Experts>>>(w, first, count);
                check(cudaDeviceSynchronize());
                for (auto [slot, key] : previous) expect(slots[slot] == key, "evicted in-flight expert");
                previous.clear();
                expect(*w.numJobs <= maxJobs(n, count), "wave job bound");
                for (int j = 0; j < *w.numJobs; ++j) {
                    auto job = w.jobs[j];
                    for (int i = 0; i < job.count; ++i) {
                        int row = w.order[job.first + i];
                        expect(!seen[row]++ && slots[job.expert] == ids[row], "expert wave permutation");
                    }
                    previous.emplace_back(job.expert, slots[job.expert]);
                }
            }
            expect(std::count(seen.begin(), seen.end(), 1) == n, "missing expert routes");
            for (int i = n - std::min(n, wave); i < n; ++i)
                expect(keys[ids[i]] >= 0, "suffix expert lost");
            for (int i = 0; i < active; ++i)
                expect(age[i] <= *v.step, "suffix expert still protected");
            expect(stats[0] + stats[1] == n && stats[1] == std::max(0, std::min(n, Experts) - active),
                   "expert wave accounting");
            // Temporary slots can serve early misses without evicting hits.
            // In particular, keep all the experts from the final token.
            for (int hits : {0, wave, active}) {
                for (int i = 0; i < Experts; ++i) keys[i] = i < hits ? i : -1;
                for (int i = 0; i < n; ++i) w.routes[i] = ids[i] = i % Experts;
                SortRoutes<true><<<1, Experts>>>(w, n, keys, nullptr, nullptr, wave, wave);
                check(cudaDeviceSynchronize());
                std::fill(seen.begin(), seen.end(), 0);
                int transient = 0, count = std::min(n, Experts);
                for (int i = 0; i < count; ++i) {
                    int id = w.routes[i];
                    expect(id >= 0 && id < 2 * Experts, "invalid staged route");
                    if (id >= Experts) {
                        ++transient;
                        expect(id - Experts >= hits, "staged a resident expert");
                    }
                    for (int j = 0; j < w.sorted[Experts + i]; ++j) {
                        int row = w.order[w.sorted[i] + j];
                        expect(row >= 0 && row < n && !seen[row]++ && ids[row] == id % Experts,
                               "staged expert permutation");
                        if (row >= n - std::min(wave, Selected)) expect(id < Experts, "staged suffix");
                    }
                }
                expect(transient == std::max(0, count - hits - wave) &&
                       std::count(seen.begin(), seen.end(), 1) == n, "staged expert count");
            }
        }
    }
}

static void testJobCapacity() {
    // The worst case puts one row on every expert and all extras on one.
    Buffers b;
    constexpr int rows = MaxPrefill * Selected;
    Work w{};
    w.routes = b.make<int>(rows);
    w.order = b.make<int>(rows);
    w.jobs = b.make<Job>(maxJobs(rows));
    w.numJobs = b.make<int>(1);
    std::iota(w.routes, w.routes + Experts, 0);
    std::fill(w.routes + Experts, w.routes + rows, 0);
    for (int n : {1, Experts - 1, Experts, Experts + TensorGroup - 1, Experts + TensorGroup, rows}) {
        SortRoutes<<<1, Experts>>>(w, n, nullptr);
        check(cudaDeviceSynchronize());
        expect(*w.numJobs == maxJobs(n), "expert job capacity");
    }
}

__global__ void referenceUp(Work w, Layer l) {
    int id = blockIdx.y, row = rowId();
    const auto &rec = l.expert(w.routes[id]);
    float v = expertDot<Latent>(rec.w1, rec.s1, w.latent + id / Selected * Latent, row);
    if (!(threadIdx.x & 31)) w.expertUp[id * ExpertDim + row] = clampRelu2(v);
}

static void testGroupedUp(Buffers &b, Work w, Layer l) {
    // Use a copy of the work view. Prefill still needs the original W1
    // activations and the tensor-tile permutation after this test.
    constexpr int routes = MaxVerifyRows * Selected;
    const size_t count = size_t(routes) * ExpertDim;
    w.routes = b.make<int>(routes);
    w.order = b.make<int>(routes);
    w.latent = b.make<BF>(MaxVerifyRows * Latent);
    for (int i = 0; i < MaxVerifyRows * Latent; ++i) w.latent[i] = BF(float(i % 137 - 68) / 39.f);
    w.expertUp = b.make<BF>(count);
    w.jobs = b.make<Job>(routes);
    w.numJobs = b.make<int>(1);
    // Maximize the number of jobs without dereferencing the two-expert
    // fixture. The permutation must cover the routes beyond thread 511.
    static_assert(routes >= Experts);
    for (int i = 0; i < routes; ++i) w.routes[i] = i < Experts ? i : 0;
    UpJobs<<<1, upThreads(routes)>>>(w, routes, l.expertStride);
    check(cudaDeviceSynchronize());
    expect(*w.numJobs == Experts + (routes - Experts) / 4, "maximum grouped W1 job count");

    // The two experts get complementary tails of one and three or two
    // and two. The final routes no longer fit in an unsigned byte.
    for (int tail : {1, 2}) {
        for (int i = 0; i < routes; ++i) w.routes[i] = i < 2 * tail ? 1 : i % 2;
        referenceUp<<<dim3(ExpertDim / 4, routes), 128>>>(w, l);
        check(cudaDeviceSynchronize());
        std::vector<BF> reference(w.expertUp, w.expertUp + count);
        check(cudaMemset(w.expertUp, 0xff, count * sizeof(BF)));
        UpJobs<<<1, upThreads(routes)>>>(w, routes, l.expertStride);
        if (tail == 1) GroupedUp<32><<<dim3(ExpertDim, 2), 128>>>(w, l.records);
        else GroupedUp<><<<dim3(ExpertDim / 16, 12), 128>>>(w, l.records);
        check(cudaDeviceSynchronize());
        expect(*w.numJobs == routes / 4 + 1, "grouped W1 job count");
        bool seen[routes]{};
        int groups = 0;
        for (int i = 0; i < routes; ++i) {
            int id = w.order[i];
            expect(id >= 0 && id < routes && !seen[id], "decode route permutation");
            seen[id] = true;
            if (!i || w.routes[id] != w.routes[w.order[i - 1]]) ++groups;
        }
        expect(groups == 2, "W2 visits each expert in a single group");
        expect(!std::memcmp(reference.data(), w.expertUp, count * sizeof(BF)), "grouped decode W1");
    }
}

__global__ void referenceDown(Work w, Layer l) {
    int id = blockIdx.y, row = rowId();
    const auto &rec = l.expert(w.routes[id]);
    float value = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + id * ExpertDim, row);
    if (!(threadIdx.x & 31)) w.expertDown[id * Latent + row] = BF(value);
}

static void testGrouped(bool direct, bool sparse = false) {
    Buffers b;
    // Two distinct experts, a full tile plus a tail, and non-contiguous slots.
    constexpr int n = 13, routes = n * Selected;
    Work w{};
    Layer l{};
    w.routes = b.make<int>(routes);
    w.jobs = b.make<Job>(maxJobs(routes));
    w.numJobs = b.make<int>(1);
    w.latent = b.make<BF>(n * Latent);
    w.expertUp = b.make<BF>(routes * ExpertDim);
    w.expertDown = b.make<BF>(routes * Latent);
    l.records = b.make<Expert>(sparse ? 3 : 2);
    l.expertStride = sparse ? 2 : 1;
    w.order = b.make<int>(routes);
    w.sorted = b.make<int>(3 * Experts);
    auto *resident = b.make<int>(Experts);
    std::fill_n(resident, Experts, -1);
    resident[1] = 0;
    std::mt19937 rng(321);
    // 33 and 97 rows give both full and short tensor tiles on SM120.
    for (int i = 0; i < routes; ++i) w.routes[i] = sparse ? i % 4 == 0 : rng() % 2;
    for (int i = 0; i < n * Latent; ++i) w.latent[i] = BF(float(int(rng() % 7) - 3) / 8.f);
    auto weightsRng = rng;
    for (int e = 0; e < 2; ++e) {
        auto &rec = l.expert(e);
        for (auto &v : rec.w1) v = rng();
        for (auto &v : rec.w2) v = rng();
        for (auto &v : rec.s1) v = 120 + rng() % 3;
        for (auto &v : rec.s2) v = 120 + rng() % 3;
    }
    SortRoutes<<<1, Experts>>>(w, routes, direct ? nullptr : resident);
    if (!direct) GroupRoutes<<<1, Experts>>>(w.sorted, routes, w.jobs, w.numJobs);
    TensorExpert<true><<<dim3(ExpertDim / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    TensorExpert<false><<<dim3(Latent / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    check(cudaDeviceSynchronize());
    if (!direct) {
        expect(w.sorted[0] == 1 && w.sorted[1] == 0 && w.sorted[2] == -1, "cache hit ordering");
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < w.sorted[2 * Experts + j]; ++i)
                expect(w.sorted[j] == w.routes[w.order[w.sorted[Experts + j] + i]], "route permutation");
    }
    const float lut[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    for (int slot = 0; slot < routes; ++slot) {
        for (bool up : {true, false}) {
            int k = up ? Latent : ExpertDim, rows = up ? ExpertDim : Latent;
            auto *x = up ? w.latent + slot / Selected * k : w.expertUp + slot * k;
            auto *y = (up ? w.expertUp : w.expertDown) + slot * rows;
            for (int j = 0; j < rows; j += 113) {
                auto &rec = l.expert(w.routes[slot]);
                int start = j * k;
                double ref = 0;
                for (int i = 0; i < k; ++i) {
                    int v = ((up ? rec.w1 : rec.w2)[(start+i)/2] >> (4*(i%2))) & 15;
                    int s = (up ? rec.s1 : rec.s2)[(start+i)/32] - 127;
                    ref += float(x[i]) * std::ldexp(lut[v&7], s) * (v < 8 ? 1 : -1);
                }
                if (up) ref = std::pow(16.f * std::tanh(std::max(0.f, float(BF(float(ref)))) / 16.f), 2);
                float expected = float(BF(float(ref)));
                expect(std::abs(expected - float(y[j])) <= 1.e-5f + .008f * std::abs(expected),
                       "grouped MXFP4 expert, scale or scatter");
            }
        }
    }
    if (sparse) {
        testGroupedUp(b, w, l);
        constexpr int count = routes * Latent;
        std::vector<BF> tensor(w.expertDown, w.expertDown + count);
        // Exact zero, isolated nonzero halves of a pair, and very small
        // activations must all follow the original FP32 reduction.
        std::fill_n(w.expertUp, ExpertDim, BF(0.f));
        w.expertUp[0] = BF(0x1p-40f);
        w.expertUp[ExpertDim - 1] = BF(3.5f);
        referenceDown<<<dim3(Latent / 4, routes), 128>>>(w, l);
        check(cudaDeviceSynchronize());
        std::vector<BF> reference(w.expertDown, w.expertDown + count);
        auto *records = l.records;
        prepareDownWeights(l, 2);
        check(cudaDeviceSynchronize());
        expect(l.pairDown && records == l.records, "W2 storage changed");
        // Regenerate checkpoint bytes without keeping a second weight matrix.
        // Check all nibbles and scales, including inactive columns and strip edges.
        for (int e = 0; e < 2; ++e) {
            const auto &rec = l.expert(e);
            for (auto v : rec.w1) expect(v == (weightsRng() & 255), "W2 packing changed W1");
            auto packedRow = [](int row) {
                return row / 64 * 64 + row % 8 * 8 + row % 64 / 32 * 4 + row % 16 / 8 * 2 + row % 32 / 16;
            };
            for (int r = 0; r < Latent; ++r) {
                int p = packedRow(r);
                auto *data = rec.w2 + (p / 256) * (256 * ExpertDim / 2) + (p % 256) / 2;
                for (int k = 0; k < ExpertDim; k += 2) {
                    int lo = data[k * 128] >> (4 * (p % 2));
                    int hi = data[(k + 1) * 128] >> (4 * (p % 2));
                    expect(((lo & 15) | ((hi & 15) << 4)) == (weightsRng() & 255), "W2 packing");
                }
            }
            for (auto v : rec.s1) expect(v == 120 + weightsRng() % 3, "W2 packing changed W1 scales");
            for (int r = 0; r < Latent; ++r) {
                int p = packedRow(r);
                for (int k = 0; k < ExpertDim / 32; ++k)
                    expect(rec.s2[(p / 256 * 128 + k) * 256 + p % 256] == 120 + weightsRng() % 3, "W2 scale");
            }
        }
        auto compareDown = [&]<int Outputs>() {
            check(cudaMemset(w.expertDown, 0xff, count * sizeof(BF)));
            SparseDown<Outputs><<<dim3(Latent / (Outputs * 32), routes), 512>>>(w, l.records, l.expertStride);
            check(cudaDeviceSynchronize());
            expect(!std::memcmp(reference.data(), w.expertDown, count * sizeof(BF)), "sparse decode W2");
        };
        compareDown.operator()<4>();
        compareDown.operator()<8>();
        TensorExpert<true><<<dim3(ExpertDim / TensorColumns, maxJobs(routes)), 128>>>(w, l);
        TensorExpert<false, true><<<dim3(Latent / PairColumns, maxJobs(routes)), 128>>>(w, l);
        check(cudaDeviceSynchronize());
        expect(!std::memcmp(tensor.data(), w.expertDown, count * sizeof(BF)), "transposed prefill W2");
        // Split one full tile into a long and a short tail, leaving
        // other full tiles intact. The route permutation is unchanged.
        int j = 0;
        while (j < *w.numJobs && w.jobs[j].count != TensorGroup) ++j;
        expect(j < *w.numJobs && *w.numJobs < maxJobs(routes), "full expert tile");
        Job &job = w.jobs[j];
        job.count = 23;
        w.jobs[(*w.numJobs)++] = {job.expert, TensorGroup - job.count, job.first + job.count};
        std::vector<BF> up(w.expertUp, w.expertUp + routes * ExpertDim);
        check(cudaMemset(w.expertUp, 0xff, up.size() * sizeof(BF)));
        check(cudaMemset(w.expertDown, 0xff, count * sizeof(BF)));
        WideExpert<true><<<dim3(ExpertDim / PairColumns, maxJobs(routes)), 128>>>(w, l);
        WideExpert<false><<<dim3(Latent / PairColumns, maxJobs(routes)), 128>>>(w, l);
        check(cudaDeviceSynchronize());
        expect(!std::memcmp(up.data(), w.expertUp, up.size() * sizeof(BF)), "wide prefill W1");
        expect(!std::memcmp(tensor.data(), w.expertDown, count * sizeof(BF)), "wide prefill W2");
        check(cudaMemset(w.expertUp, 0xff, up.size() * sizeof(BF)));
        check(cudaMemset(w.expertDown, 0xff, count * sizeof(BF)));
        WideExpert<true, true><<<dim3(ExpertDim / PairColumns, maxJobs(routes)), 128>>>(w, l);
        WideExpert<false, true><<<dim3(Latent / PairColumns, maxJobs(routes)), 128>>>(w, l);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < routes * ExpertDim; ++i)
            expect(!std::memcmp(&up[i], w.expertUp + interleavedColumn(i), sizeof(BF)), "interleaved W1");
        expect(!std::memcmp(tensor.data(), w.expertDown, count * sizeof(BF)), "interleaved W2");
    }
#if FASTLLM_NANO_SM7X == 75
    // Exercise the single-GPU exact fallback with mixed and partial
    // tiles, including a scale that cannot use the half fast path.
    std::vector<BF> reference(w.expertDown, w.expertDown + routes * Latent);
    for (int i = 0; i < routes; i += 3) w.expertUp[i * ExpertDim + 17] = BF(0x1p-40f);
    auto &scale = l.expert(0).s2[0];
    auto savedScale = scale;
    scale = 132;
    TensorExpert<false><<<dim3(Latent / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    check(cudaDeviceSynchronize());
    std::vector<BF> exact(w.expertDown, w.expertDown + routes * Latent);
    w.corrections = b.make<short>(routes * FixStride);
    IndexTiny<<<maxJobs(routes), 256>>>(w, true);
    TensorExpert<false><<<dim3(Latent / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < routes; i += 3)
        expect(w.corrections[i * FixStride] < 0, "inexact W2 input preserved");
    for (int i = 0; i < routes * Latent; ++i)
        expect(float(w.expertDown[i]) == float(exact[i]), "packed W2 fallback");
    scale = savedScale;
    // P2P uses the correction list instead. Rebuild W1 from the original input.
    PackLatent<<<n, Latent / 8>>>(w);
    TensorExpert<true><<<dim3(ExpertDim / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    IndexTiny<<<maxJobs(routes), 256>>>(w);
    TensorExpert<false><<<dim3(Latent / TensorColumns, maxJobs(routes)), 128>>>(w, l);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < routes * Latent; ++i) {
        float x = float(reference[i]);
        expect(std::abs(x - float(w.expertDown[i])) <= 1.e-5f + .008f * std::abs(x), "packed MXFP4");
    }
#endif
}

// Compare the paired scan with the per-row scan for uneven sequences,
// including nonzero initial states and a one-token tail.
static void testBatchedGDP(int lanes) {
    constexpr int counts[] = {3, 7, 1, 8};
    constexpr int stateSize = Heads * V * K;
    int tokens = std::accumulate(counts, counts + lanes, 0);
    Buffers b;
    auto inputs = b.make<GdpInputs>(tokens * Heads);
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> sample(-0.0625f, 0.0625f);
    for (int i = 0; i < tokens * Heads; ++i) {
        for (auto &vec : inputs[i].vectors)
            for (auto &v : vec) v = make_float4(sample(rng), sample(rng), sample(rng), sample(rng));
        for (auto &row : inputs[i].values)
            for (auto &v : row) v = BF(sample(rng));
        inputs[i].factors = make_float4(0.63f, 0.38f, 0.71f, 0.97f);
    }
    int outputs = tokens * Heads * V;
    Work ref{}, paired{};
    ref.expertUp = paired.expertUp = reinterpret_cast<BF *>(inputs);
    ref.parts = b.make<float>(outputs);
    paired.parts = b.make<float>(outputs);
    auto original = b.make<float>(lanes * stateSize);
    auto state = b.make<float>(lanes * stateSize);
    for (int i = 0; i < lanes * stateSize; ++i) state[i] = original[i] = sample(rng);
    GdpBatch a{}, d{};
    for (int i = 0, first = 0; i < lanes; first += counts[i++]) {
        a.spans[i] = {original + i * stateSize, first, counts[i]};
        d.spans[i] = {state + i * stateSize, first, counts[i]};
    }
    dim3 grid(Heads, V / RowsPerBlock, lanes);
    constexpr int threads = RowsPerBlock * GdpLanes;
    if (lanes == 4) RecurrentGDP<1><<<grid, threads>>>(ref, Layer{}, tokens, a);
    else RecurrentGDP<><<<grid, threads>>>(ref, Layer{}, tokens, a);
    grid.y /= 2;
    RecurrentGDP<2, 2><<<grid, threads>>>(paired, Layer{}, tokens, d);
    check(cudaDeviceSynchronize());
    expect(!std::memcmp(ref.parts, paired.parts, outputs * sizeof(float)), "paired GDP output");
    expect(!std::memcmp(original, state, lanes * stateSize * sizeof(float)), "paired GDP state");
}

template<int Width>
__global__ void checkConvolution(const BF *projected, Layer l, int *errors) {
    int token = blockIdx.y;
    int first = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (first >= Conv) return;
    const BF *p = projected + token * GDP;
    auto result = convolved<Width>(p, l, token, first);
    for (int j = 0; j < Width; ++j) {
        int i = first + j;
        const BF *h = l.history + i * 3;
        BF ref = convolve4(l.filter + i * 4, token < 3 ? h[token] : p[i - 3 * GDP],
                           token < 2 ? h[token + 1] : p[i - 2 * GDP], token < 1 ? h[token + 2] : p[i - GDP], p[i]);
        if (__bfloat16_as_ushort(ref) != __bfloat16_as_ushort(result.data[j])) atomicAdd(errors, 1);
    }
}

static void testConvolution() {
    Buffers b;
    constexpr int tokens = 7;
    std::mt19937 rng(571);
    auto data = [&](int n) {
        auto *p = b.make<BF>(n);
        for (int i = 0; i < n; ++i) p[i] = BF(float(int(rng() % 2048) - 1024) / 512.f);
        return p;
    };
    Layer l{};
    l.history = data(Conv * 3);
    l.filter = data(Conv * 4);
    auto *projected = data(tokens * GDP);
    auto *errors = b.make<int>(1);
    *errors = 0;
    checkConvolution<2><<<dim3((Conv / 2 + 255) / 256, tokens), 256>>>(projected, l, errors);
    checkConvolution<4><<<dim3((Conv / 4 + 255) / 256, tokens), 256>>>(projected, l, errors);
    check(cudaDeviceSynchronize());
    expect(!*errors, "vectorized GDP convolution");
}

static void testRecurrence() {
    // Orthogonal one-hot keys turn the three updates into independent scalar
    // recurrences. Compare single-token Decode with whole and split Prefill.
    constexpr int tokens = 4;
    Buffers b;
    Work w{};
    Layer l{};
    w.projected = b.make<BF>(tokens * GDP);
    w.mix = b.make<BF>(tokens * Queries);
    w.parts = b.make<float>(tokens * Heads * V);
    w.expertUp = b.make<BF>(tokens * Selected * ExpertDim);
    l.history = b.make<BF>(Conv * 3);
    l.filter = b.make<BF>(Conv * 4);
    // All projected samples are 0 or 1. The final tap maps both to
    // themselves after SiLU and BF16 rounding.
    std::fill_n(l.filter, Conv * 4, BF(0.f));
    for (int i = 0; i < Conv; ++i) l.filter[i * 4 + 3] = BF(1.28125f);
    l.aLog = b.make<BF>(Heads);
    l.bias = b.make<BF>(Heads);
    l.oNorm = b.make<BF>(Heads * V);
    l.state = b.make<float>(Heads * V * K);
    std::fill_n(w.projected, tokens * GDP, BF(0.f));
    std::fill_n(l.aLog, Heads, BF(0.f));
    std::fill_n(l.bias, Heads, BF(0.f));
    for (int i = 0; i < Heads * V; ++i) l.oNorm[i] = BF(i % 2 ? -1.f : 1.f);
    for (int i = 0; i < tokens; ++i) {
        auto p = w.projected + i * GDP;
        for (int h = 0; h < Heads; ++h) {
            p[h * K + i % Steps] = BF(1.f);
            for (int j = 0; j < Steps; ++j) {
                p[Q + (h * Steps + j) * K + j] = BF(1.f);
                for (int v = 0; v < V; ++v) {
                    p[Q + Keys + (h * Steps + j) * V + v] = BF(1.f);
                    p[Conv + h * V + v] = BF(1.f);
                }
            }
        }
    }
    for (int n : {tokens, 2, 1}) {
        std::fill_n(l.history, Conv * 3, BF(0.f));
        std::fill_n(l.state, Heads * V * K, 0.f);
        for (int i = 0; i < tokens; i += n) {
            Work row{};
            row.projected = w.projected + i * GDP;
            row.mix = w.mix + i * Queries;
            if (n == 1) {
                DeltaProduct<false><<<Heads, Experts>>>(row, l, n);
            } else {
                row.parts = w.parts;
                row.expertUp = w.expertUp;
                PrepareGDP<<<dim3(Heads, n), 32 * (Steps + 1)>>>(row, l);
                AdvanceHistory<<<(Conv + 255) / 256, 256>>>(row, l, n);
                RecurrentGDP<<<dim3(Heads, V / RowsPerBlock), RowsPerBlock * GdpLanes>>>(row, l, n);
                NormalizeHeads<true><<<dim3(Heads / 4, n), 128>>>(row, l.oNorm);
            }
        }
        check(cudaDeviceSynchronize());
        if (n > 1) {
            for (int c = 0; c < Conv; ++c)
                for (int t = 0; t < 3; ++t)
                    expect(float(l.history[c * 3 + t]) == float(w.projected[(tokens - 3 + t) * GDP + c]),
                           "convolution history");
        }
        float state = 0.f;
        for (int i = 0; i < tokens; ++i) {
            state = .25f * state + .5f;
            float x = float(BF(state / std::sqrt(float(K)))) / (1.f + std::exp(-1.f));
            float y = float(BF(x / std::sqrt(x * x + Eps)));
            for (int j = 0; j < Heads * V; ++j)
                expect(float(w.mix[i * Queries + j]) == (j % 2 ? -y : y), "GDP readout, gate or norm");
        }
        for (int j = 0; j < Heads * V; ++j)
            for (int k = 0; k < K; ++k) {
                float ref = k < Steps ? state : 0.f;
                expect(std::abs(l.state[j * K + k] - ref) < 5.e-6f, "GDP state");
            }
    }
}

// Check every index in every byte position, including negative codes
// next to zero. The sign plane must never carry into an adjacent byte.
static __global__ void checkHeadCodes(int *errors) {
    __shared__ unsigned packed[HeadBounds::GroupWords];
    int lane = threadIdx.x;
    uint4 codes{};
    int expected[16];
    for (int j = 0; j < 16; ++j) {
        int index = (lane + 7 * j) % 32;
        int value = headLevel(index % 16) * (index < 16 ? 1 : -1);
        int q = 0;
        int code = encodeMagnitude(float(value), q);
        if (q != value || (value == 0 && code)) atomicExch(errors, 1);
        reinterpret_cast<unsigned char *>(&codes)[j] = code;
        expected[j] = value;
    }
    storeCodes5(packed, codes, lane);
    __syncwarp();
    int4 values = loadCodes5(packed, lane);
    for (int j = 0; j < 16; ++j)
        if (reinterpret_cast<signed char *>(&values)[j] != expected[j]) atomicExch(errors, 1);
}

// The tiled layout interleaves eight rows. Check the integer scores and
// stripe maxima directly, so a wrong bound cannot hide behind a rescan.
template<int Dense>
static void testHeadBounds(bool checkTiles) {
    constexpr int rows = 1024, batch = HeadBounds::Rows;
    Buffers b;
    auto *weight = b.make<BF>(rows * Hidden);
    Work ref{}, out{};
    ref.input = out.input = b.make<BF>(batch * Hidden);
    ref.logits = b.make<float>(batch * Vocab);
    out.logits = b.make<float>(batch * Vocab);
    HeadBounds bounds;
    bounds.codes = b.make<int>(headCodeWords(rows, Dense) + 2 * batch * (Hidden / 4));
    bounds.stats = b.make<float4>(rows + batch);
    bounds.best = b.make<unsigned>(batch * HeadBounds::Stripes);
    std::mt19937 gen(633);
    std::normal_distribution<float> normal(0.f, .013f);
    for (int i = 0; i < rows * Hidden; ++i) weight[i] = BF(normal(gen));
    for (int i = 0; i < batch * Hidden; ++i) ref.input[i] = BF(normal(gen));
    // Two tied winners in distinct warps, one nearly identical candidate,
    // a zero vector and a tiny vector outside the supported scale range.
    for (int row : {7, 35, 771}) std::copy_n(ref.input, Hidden, weight + row * Hidden);
    weight[35 * Hidden] = BF(0.f);
    std::fill_n(ref.input + 2 * Hidden, Hidden, BF(0.f));
    std::fill_n(ref.input + 3 * Hidden, Hidden, BF(1.e-15f));
    weight[500 * Hidden] = BF(1.e-14f);
    std::fill_n(weight + 678 * Hidden, Hidden, BF(0.f));
    BoundVectors<Dense><<<rows, 256>>>(weight, bounds, 0);
    BatchVocabulary<batch><<<rows / 4, 128>>>(ref, weight, Vocab);
    check(cudaDeviceSynchronize());
    // A proposal only reads a prefix. Activation scratch must not
    // overwrite the unscored suffix used by the next target verification.
    constexpr int prefix = rows / 2;
    auto *suffix = bounds.codes + prefix * (Hidden / 4);
    std::vector<int> saved(suffix, suffix + 2 * (Hidden / 4));
    BoundVectors<Dense><<<1, 256>>>(ref.input, bounds, rows);
    BoundScores<1, rows, true, Dense><<<prefix / 4, 128>>>(bounds, out.logits);
    check(cudaDeviceSynchronize());
    expect(std::equal(saved.begin(), saved.end(), suffix), "draft overwrote target codes");
    expect(std::max_element(out.logits, out.logits + prefix) == out.logits + 7, "draft scores");
    auto checkSplit = [&](HeadBounds h) {
        constexpr int blocks = rows * Hidden / (256 * 8);
        auto *status = b.make<unsigned>(1);
        h.starts = b.make<unsigned>(rows * Hidden / 256);
        *status = 0;
        PackRemainder<Dense, true><<<blocks, 256>>>(h, weight, status);
        check(cudaDeviceSynchronize());
        h.high = b.make<unsigned char>(*status + HeadBounds::Padding);
        check(cudaMemset(h.high + *status, 0, HeadBounds::Padding));
        h.delta = b.make<uint2>(rows * Hidden / 8);
        PackRemainder<Dense, false><<<blocks, 256>>>(h, weight, nullptr);
        check(cudaMemset(status, 0, sizeof(unsigned)));
        CheckRemainder<Dense><<<blocks, 256>>>(h, weight, status);
        SplitVocabulary<batch, Dense><<<rows / 4, 128>>>(out, h, Vocab);
        check(cudaDeviceSynchronize());
        expect(!*status, "vocabulary remainder");
        for (int j = 0; j < batch; ++j)
            expect(!std::memcmp(ref.logits + j * Vocab, out.logits + j * Vocab, rows * sizeof(float)),
                   "lossless vocabulary logits");
        for (int k : {1, 20, HeadBounds::MaxK}) {
            boundedScores<batch, rows, Dense>(out, h, k, nullptr);
            check(cudaDeviceSynchronize());
            for (int j = 0; j < batch; ++j) {
                float *raw = ref.logits + j * Vocab, *scores = out.logits + j * Vocab;
                std::vector<float> sorted(raw, raw + rows);
                std::sort(sorted.begin(), sorted.end());
                float cutoff = sorted[rows - k];
                int skipped = 0;
                for (int i = 0; i < rows; ++i) {
                    if (scores[i] == -INFINITY) {
                        ++skipped;
                        expect(raw[i] < cutoff, "filter lost a possible top-k token");
                    } else expect(scores[i] == raw[i], "candidate must use the exact dot");
                }
                if (j == 0 && k == 1)
                    expect(skipped > 0 && scores[7] == cutoff && scores[771] == cutoff, "greedy ties");
                if (j == 2 || j == 3) expect(skipped == 0, "fallback for out-of-range vectors");
            }
        }
    };
    checkSplit(bounds);
    if (checkTiles) {
        HeadBounds tiled = bounds;
        tiled.tiled = true;
        tiled.codes = b.make<int>(headCodeWords(rows, Dense) + 2 * batch * (Hidden / 4));
        tiled.best = b.make<unsigned>(batch * HeadBounds::Stripes);
        auto *scores = b.make<float>(batch * Vocab);
        BoundVectors<Dense><<<rows, 256>>>(weight, tiled, 0);
        auto compare = [&]<int N, bool draft>() {
            constexpr int n = draft ? prefix : rows;
            constexpr int stripes = N * HeadBounds::Stripes;
            for (auto h : {bounds, tiled}) {
                BoundVectors<Dense><<<N, 256>>>(ref.input, h, rows);
                check(cudaMemset(h.best, 0, stripes * sizeof(unsigned)));
                scoreBounds<N, rows, draft, Dense>(h, h.tiled ? scores : out.logits, n, nullptr);
            }
            check(cudaDeviceSynchronize());
            expect(std::equal(bounds.best, bounds.best + stripes, tiled.best), "tiled stripe maxima");
            for (int j = 0; j < N; ++j)
                expect(std::equal(scores + j * Vocab, scores + j * Vocab + n, out.logits + j * Vocab),
                       "tiled integer scores");
        };
        compare.template operator()<1, true>();
        compare.template operator()<6, true>();
        compare.template operator()<9, false>();
        compare.template operator()<15, false>();
        compare.template operator()<16, false>();
        compare.template operator()<33, false>();
        compare.template operator()<MaxDecodeBatch, false>();
        checkSplit(tiled);
    }
}

template<int Dim, int Pitch>
__global__ void compareProjection(const BF *input, const BF *weights, PackedRows packed, float *out) {
    int row = rowId(), rows = gridDim.x * 4;
    dotRows<4, Dim>(weights + row * Dim, input, Pitch, out + row, rows);
    packedDot<4, Dim, Pitch>(input, packed, row, out + 4 * rows + row, rows);
}

template<int N>
__global__ void comparePaired(const BF *input, const BF *weights, PackedRows packed, float *out) {
    int row = rowId();
    dotRows<N, Hidden>(weights + row * Hidden, input, 2 * Hidden, out + row, 4);
    constexpr int tile = ProjectionTile<N>;
    if (row >= 4 / tile) return;
    row *= tile;
    pairedRows<N, Hidden, 2 * Hidden, false, false, tile>(weights, nullptr, row, 4, input, out + 4 * N + row, 4);
    pairedRows<N, Hidden, 2 * Hidden, false, true, tile>(nullptr, nullptr, row, 4, input, out + 8 * N + row, 4, packed);
}

// A distinct input and shortcut per lane expose wrong offsets in both
// branches of WideProject. Poison the unused tail to catch extra stores.
static void testWideProject() {
    Buffers b;
    auto data = [&](int count) {
        auto *p = b.make<BF>(count);
        for (int i = 0; i < count; ++i) p[i] = BF(float(int(i * 2654435769u >> 22) - 512) / 327.f);
        return p;
    };
    Layer l{};
    l.project = data(GDP * Hidden);
    l.gateDown = data((Experts + Latent) * Hidden);
    Work ref{}, w{};
    ref.input = w.input = data(MaxVerifyRows * Hidden);
    ref.shortcut = w.shortcut = data(MaxVerifyRows * 2 * Hidden);
    for (Work *v : {&ref, &w}) {
        v->projected = b.make<BF>(MaxVerifyRows * GDP);
        v->latent = b.make<BF>(MaxVerifyRows * Latent);
        v->router = b.make<float>(MaxVerifyRows * Experts);
    }
    for (int i = 0; i < MaxVerifyRows; i += 16) {
        Work row = ref;
        row.input += i * Hidden;
        row.shortcut += i * 2 * Hidden;
        row.projected += i * GDP;
        row.latent += i * Latent;
        row.router += i * Experts;
        PairedProject<16, false><<<(GDP + Experts + Latent) / 16, 128>>>(row, l);
    }
    check(cudaDeviceSynchronize());
    for (int n : {32, 33, 36, 37, 42, 43, 48, 49, 56, 57, 63, 64, 80, 96}) {
        check(cudaMemset(w.projected, 0xff, MaxVerifyRows * GDP * sizeof(BF)));
        check(cudaMemset(w.latent, 0xff, MaxVerifyRows * Latent * sizeof(BF)));
        check(cudaMemset(w.router, 0xff, MaxVerifyRows * Experts * sizeof(float)));
        wideProject(w, l, n, nullptr);
        check(cudaDeviceSynchronize());
        auto compare = [&](auto *actual, auto *expected, int width) {
            size_t size = size_t(width) * sizeof(*actual);
            expect(!std::memcmp(actual, expected, n * size), "wide projection bits");
            auto *bytes = reinterpret_cast<unsigned char *>(actual);
            expect(std::all_of(bytes + n * size, bytes + MaxVerifyRows * size,
                               [](unsigned char x) { return x == 0xff; }), "wide projection tail");
        };
        compare(w.projected, ref.projected, GDP);
        compare(w.latent, ref.latent, Latent);
        compare(w.router, ref.router, Experts);
    }

    // Use the largest verification grid for the packed FFN. Check
    // the padding after each shared row as well as the activations.
    constexpr int n = MaxVerifyRows, tiles = n / 16;
    static_assert(GDP >= DenseDim + Heads * V);
    l.output = l.project;
    l.raise = l.gateDown;
    ref.mix = w.mix = data(n * Queries);
    ref.latent = w.latent = data(n * Latent);
    for (Work *v : {&ref, &w}) {
        v->update = b.make<BF>(n * Hidden);
        v->extra = b.make<BF>(n * Hidden);
        v->sharedUp = b.make<BF>(n * DenseDim);
    }
    auto slice = [&](int i) {
        Work row = ref;
        row.input += i * Hidden;
        row.mix += i * Queries;
        row.update += i * Hidden;
        row.extra += i * Hidden;
        row.latent += i * Latent;
        row.sharedUp += i * DenseDim;
        return row;
    };
    for (int i = 0; i < n; i += 16)
        PairedOutput<16, Heads * V><<<Hidden / 16, 128>>>(slice(i), l);
    WideOutput<<<Hidden / 32 * tiles, 128>>>(w, l, tiles);
    check(cudaDeviceSynchronize());
    expect(!std::memcmp(w.update, ref.update, n * Hidden * sizeof(BF)), "wide GDP output bits");

    l.up8 = b.make<unsigned char>(packedBytes(DenseDim, Hidden));
    l.down8 = b.make<unsigned char>(packedBytes(Hidden, DenseDim));
    auto ffn = [&]<int Dim>() {
        constexpr int rows = Dim == ExpertDim ? 2 * Hidden : Hidden;
        constexpr int blocks = Dim * Hidden / (8 * 256);
        PackDense<<<blocks, 256>>>(l.project, l.up8, Dim, Hidden);
        PackDense<<<blocks, 256>>>(l.project + Heads * V * Hidden, l.down8, Hidden, Dim);
        check(cudaMemset(ref.sharedUp, 0xff, n * DenseDim * sizeof(BF)));
        check(cudaMemset(w.sharedUp, 0xff, n * DenseDim * sizeof(BF)));
        for (int i = 0; i < n; i += 16) {
            PairedUp<16, Dim><<<Dim / 16, 128>>>(slice(i), l);
            PairedFinish<16, Dim><<<rows / 16, 128>>>(slice(i), l);
        }
        WideUp<Dim><<<Dim / 16 * tiles, 64>>>(w, l, tiles);
        WideFinish<Dim><<<rows / 16 * tiles, 64>>>(w, l, tiles);
        check(cudaDeviceSynchronize());
        expect(!std::memcmp(w.sharedUp, ref.sharedUp, n * DenseDim * sizeof(BF)), "wide FFN activation bits");
        expect(!std::memcmp(w.update, ref.update, n * Hidden * sizeof(BF)), "wide FFN output bits");
        if constexpr (Dim == ExpertDim)
            expect(!std::memcmp(w.extra, ref.extra, n * Hidden * sizeof(BF)), "wide expert output bits");
    };
    ffn.template operator()<ExpertDim>();
    ffn.template operator()<DenseDim>();
}

// Exercise all 65,536 BF16 patterns, including subnormals, infinities
// and NaNs, as raw bits. Also check the guard against corrupt payloads.
static void testPackedRows() {
    constexpr int rows = (65536 + Hidden - 1) / Hidden;
    constexpr int threads = PackedRows::Blocks * 32;
    Buffers b;
    auto *bits = b.make<unsigned short>(rows * Hidden);
    auto *restored = b.make<unsigned short>(rows * Hidden);
    auto *layout = b.make<PackedRows::Row>(rows);
    auto *failed = b.make<unsigned>(1);
    for (int i = 0; i < rows * Hidden; ++i) bits[i] = static_cast<unsigned short>(i * 257);
    InspectVocab<<<rows, 256>>>(bits, layout);
    check(cudaDeviceSynchronize());
    unsigned units = 0;
    for (int i = 0; i < rows; ++i) units = layout[i].place(units);
    auto *data = b.make<unsigned>(32 * units);
    PackedRows packed{nullptr, layout, data};
    *failed = 0;
    PackVocab<<<rows, threads>>>(bits, layout, data);
    CheckRows<<<rows, threads>>>(bits, packed, failed);
    ExpandRows<<<rows, threads>>>(packed, 0, reinterpret_cast<BF *>(restored));
    check(cudaDeviceSynchronize());
    expect(!*failed && std::equal(bits, bits + rows * Hidden, restored), "BF16 bit patterns");
    data[32 * units - 1] ^= 1;
    CheckRows<<<rows, threads>>>(bits, packed, failed);
    check(cudaDeviceSynchronize());
    expect(*failed == 1, "corrupt packed rows");

    // Include rows with zero, one and twelve corrections in the same grid.
    for (int i = 0; i < 2 * Hidden; ++i) bits[i] = 0x3b00u | (i & 255);
    bits[Hidden + 257] = 0x8000;
    std::copy_n(bits, rows * Hidden, restored);
    InspectVocab<true><<<rows, 256>>>(restored, layout);
    auto *words = reinterpret_cast<unsigned *>(restored);
    PackedRows fixed{nullptr, layout, words};
    check(cudaMemset(failed, 0, sizeof(unsigned)));
    for (int i = 0; i < 4; ++i) {
        PackVocab<true><<<rows, threads>>>(restored, layout, words);
        CheckRows<<<rows, threads>>>(bits, fixed, failed);
        ExpandRows<true><<<rows, threads>>>(fixed, 0, reinterpret_cast<BF *>(restored));
        check(cudaDeviceSynchronize());
        expect(!*failed && std::equal(bits, bits + rows * Hidden, restored), "in-place GDP round trip");
    }
}

static void testVocabulary() {
    constexpr int rows = 4, stride = 9;
    Buffers b;
    auto *bits = b.make<unsigned short>(rows * Hidden);
    for (int i = 0; i < rows * Hidden; ++i)
        bits[i] = (VocabHead::MinExponent << 7) + (i % 2048) + ((i & 4) << 13);
    bits[Hidden] = 0;
    bits[2 * Hidden + 257] = 0x3f80;
    std::fill_n(bits + 3 * Hidden, Hidden, 0x8000);
    auto *layout = b.make<VocabHead::Row>(rows);
    InspectVocab<<<rows, 256>>>(bits, layout);
    check(cudaDeviceSynchronize());
    expect(!layout[0].exceptions && layout[1].exceptions == 1 && layout[2].exceptions == 2 &&
           layout[3].exceptions == (1u << VocabHead::Blocks) - 1, "BF16 block masks");
    unsigned units = 0;
    for (int r = 0; r < rows; ++r) units = layout[r].place(units);
    auto *data = b.make<unsigned>(32 * units);
    Work ref{}, packed{};
    ref.input = packed.input = b.make<BF>(4 * Hidden);
    ref.logits = b.make<float>(stride * 4);
    packed.logits = b.make<float>(stride * 4);
    for (int i = 0; i < 4 * Hidden; ++i) ref.input[i] = BF(float(i % 109 - 54) / 32);
    PackVocab<<<rows, VocabHead::Blocks * 32>>>(bits, layout, data);
    auto *restored = b.make<unsigned short>(rows * Hidden);
    ExpandRows<<<rows, VocabHead::Blocks * 32>>>({nullptr, layout, data}, 0, reinterpret_cast<BF *>(restored));
    check(cudaDeviceSynchronize());
    expect(std::equal(bits, bits + rows * Hidden, restored), "lossless projection including signed zeros");
    auto projection = [&]<int Dim, int Pitch>() {
        constexpr int count = rows * Hidden / Dim;
        auto *input = b.make<BF>(4 * Pitch);
        auto *out = b.make<float>(8 * count);
        for (int i = 0; i < 4 * Pitch; ++i) input[i] = BF(float(i % 73 - 36) / 32);
        compareProjection<Dim, Pitch><<<count / 4, 128>>>(input, reinterpret_cast<BF *>(bits),
                                                         {nullptr, layout, data}, out);
        check(cudaDeviceSynchronize());
        expect(std::equal(out, out + 4 * count, out + 4 * count), "packed verification projection");
    };
    projection.operator()<Heads * V, Queries>();
    projection.operator()<Hidden, 2 * Hidden>();
    projection.operator()<Latent, Latent>();
    auto wide = [&]<int N>() {
        auto *input = b.make<BF>(N * 2 * Hidden);
        auto *out = b.make<float>(N * 3 * rows);
        for (int i = 0; i < N * 2 * Hidden; ++i) input[i] = BF(float(i % 167 - 83) / 63);
        comparePaired<N><<<1, 128>>>(input, reinterpret_cast<BF *>(bits), {nullptr, layout, data}, out);
        check(cudaDeviceSynchronize());
        for (int j : {1, 2})
            expect(!std::memcmp(out, out + j * rows * N, rows * N * sizeof(float)), "paired projection tree");
    };
    wide.operator()<8>();
    wide.operator()<9>();
    wide.operator()<12>();
    wide.operator()<15>();
    wide.operator()<16>();
    wide.operator()<17>();
    wide.operator()<24>();
    wide.operator()<31>();
    wide.operator()<32>();
    auto compare = [&]<int N>() {
        BatchVocabulary<N><<<1, rows * 32>>>(ref, reinterpret_cast<BF *>(bits), stride);
        PackedVocabulary<N><<<1, rows * 32>>>(packed, {nullptr, layout, data}, stride);
        check(cudaDeviceSynchronize());
        for (int j = 0; j < N; ++j)
            expect(std::equal(ref.logits + j * stride, ref.logits + j * stride + rows,
                              packed.logits + j * stride), "packed vocabulary logits");
    };
    compare.operator()<1>();
    compare.operator()<2>();
    compare.operator()<3>();
    compare.operator()<4>();

    // The high IDs in a P2P shortlist are relative to the second shard.
    auto *list = b.make<Candidates>(1);
    list->size = rows;
    for (int i = 0; i < rows; ++i) list->ids[i] = Vocab / 2 + i;
    packed.logits = b.make<float>(DraftCommon + rows);
    for (int common : {Common, DraftCommon}) {
        RecentVocabulary<<<1, rows * 32>>>(packed, {}, list, {nullptr, layout, data}, false, common);
        check(cudaDeviceSynchronize());
        expect(std::equal(ref.logits, ref.logits + rows, packed.logits + common), "peer draft row mapping");
    }
    // Sampled proposals use full-vocabulary coordinates, including on the
    // second shard. A stale high logit outside the list must be invisible.
    packed.logits = b.make<float>(Vocab);
    std::fill_n(packed.logits, Vocab, 99.f);
    MaskDraft<<<(Vocab - Common) / 256, 256>>>(packed.logits);
    RecentVocabulary<<<1, rows * 32>>>(packed, {}, list, {nullptr, layout, data}, true);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < Vocab; ++i) {
        int j = i - Vocab / 2;
        float expected = i < Common ? 99.f : j >= 0 && j < rows ? ref.logits[j] : -INFINITY;
        expect(packed.logits[i] == expected, "sampled peer candidate or stale masked logit");
    }
}

static void testCandidates() {
    Buffers buffers;
    auto *tokens = buffers.make<int>(Recent + 2);
    auto *position = buffers.make<int>(1);
    auto *list = buffers.make<Candidates>(1);
    auto collect = [&](int last, int common = Common) {
        *position = last;
        CollectCandidates<<<1, 512>>>(tokens, position, list, common);
        check(cudaDeviceSynchronize());
    };
    int inputs[] = {-1, Common - 1, Vocab, Common + 19, Common, Vocab - 1, Common};
    std::copy_n(inputs, 7, tokens);
    collect(2);
    expect(list->size == 0, "exclude image, invalid and common IDs");
    collect(6);
    expect(list->size == 3 && list->ids[0] == Common && list->ids[1] == Common + 19 &&
           list->ids[2] == Vocab - 1, "distinct draft candidates in token order");
    tokens[2] = DraftCommon - 1;
    tokens[3] = DraftCommon;
    collect(6, DraftCommon);
    expect(list->size == 2 && list->ids[0] == DraftCommon && list->ids[1] == Vocab - 1,
           "expanded shortlist excludes duplicate recent IDs");
    tokens[0] = Common;
    tokens[1] = Vocab - 1;
    for (int i = 0; i < Recent; ++i) tokens[i + 2] = Common + (Recent - i) * 53;
    collect(Recent + 1);
    expect(list->size == Recent, "draft candidate capacity");
    for (int i = 0; i < Recent; ++i)
        expect(list->ids[i] == Common + (i + 1) * 53, "draft history window");
}

int main() try {
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    check(status);
    cudaDeviceProp prop{};
    if (!count) return 77;
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 7) return 77;
    testE4M3();
    testSelection();
    testParallelSelection();
#ifdef FASTLLM_NANO_SM7X
    testRepair();
#endif
    testPackedIndex();
    testExpertWaves();
    testDensePack();
    testCandidates();
    {
        Buffers b;
        auto *errors = b.make<int>(1);
        *errors = 0;
        checkHeadCodes<<<1, 32>>>(errors);
        check(cudaDeviceSynchronize());
        expect(!*errors, "five-bit vocabulary index");
    }
    testPackedRows();
    testWideProject();
    testVocabulary();
    testHeadBounds<DraftCommon>(prop.major >= 8);
    testHeadBounds<512>(prop.major >= 8);
    testPeerPrefix();
    testPrefillAttention();
    testColdBatch();
    testIndexBatch();
    testRouterAndCache();
    testExpert();
    testExpertLRU();
    testPlacement();
    testHybridRoutes();
    testJobCapacity();
    testGrouped(false);
    testGrouped(true, prop.major == 12);
    testConvolution();
    testRecurrence();
    testBatchedGDP(3);
    testBatchedGDP(4);
    std::cout << "PASS Nano\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
