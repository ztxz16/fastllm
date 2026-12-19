// Standalone checks for the fused Nano kernels, without a model checkpoint.
#include "attention.cuh"
#include "batch.cuh"
#include "grouped.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm::mistral5;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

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
    check(cudaDeviceSynchronize());
    for (int i = 0; i < rows * cols; ++i) {
        int r = i / cols, k = i % cols / 32;
        int tile = r / 128 * (cols / 128) + k / 4;
        int pos = ((tile * 32 + r % 32) * 4 + r % 128 / 32) * 4 + k % 4;
        __nv_fp8_e4m3 q;
        q.__x = packed[i];
        expect(std::ldexp(float(q), packed[rows * cols + pos] - 127) == float(x[i]), "MXFP8 round trip");
    }
}

static void testVocabulary() {
    constexpr int rows = 4, n = 4, stride = rows * 2;
    Buffers b;
    BF *weight = b.make<BF>(rows * Hidden);
    auto bits = reinterpret_cast<unsigned short *>(weight);
    auto layout = b.make<VocabHead::Row>(rows);
    // Cover both signs, the full mantissa and both edges of the exponent window.
    std::mt19937 rng(214);
    for (int i = 0; i < rows * Hidden; ++i)
        bits[i] = (rng() & 0x87ff) + (VocabHead::MinExponent << 7);
    bits[Hidden] = 0;
    bits[2 * Hidden - 1] = (VocabHead::MinExponent + 16) << 7;
    bits[2 * Hidden + 256] = (VocabHead::MinExponent << 7) - 1;
    std::fill_n(bits + 3 * Hidden, Hidden, 1);
    InspectVocab<<<rows, 256>>>(bits, layout);
    check(cudaDeviceSynchronize());
    expect(!layout[0].raw && layout[1].raw == (1u | (1u << (VocabHead::Blocks - 1))) &&
           layout[2].raw == 2 && layout[3].raw == (1u << VocabHead::Blocks) - 1, "BF16 block masks");
    unsigned units = 0;
    for (int r = 0; r < rows; ++r) units = layout[r].place(units);
    auto data = b.make<unsigned>(units * 32);
    Work w{};
    w.input = b.make<BF>(n * Hidden);
    w.logits = b.make<float>(n * stride);
    for (int i = 0; i < n * Hidden; ++i) w.input[i] = BF(float(int(rng() % 129) - 64) / 64.f);
    PackVocab<<<rows, VocabHead::Blocks * 32>>>(bits, layout, data);
    BatchVocabulary<n><<<1, 32 * rows>>>(w, weight, stride);
    w.logits += rows;
    PackedVocabulary<n><<<1, 32 * rows>>>(w, layout, data, stride);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < n; ++j) {
        auto out = w.logits + j * stride;
        expect(!std::memcmp(out - rows, out, rows * sizeof(float)), "lossless vocabulary logits");
    }
}

static void testPrefillAttention(bool tensorCores) {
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
    l.kvStride = 2 * Head;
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
        if (tensor) PrefillIndex<<<dim3(5, (n + 3) / 4), 128>>>(w, l.index, 0, n);
        else IndexScores<<<dim3(5, 1, n), 128>>>(w, l.index, 0);
        SelectPositions<<<dim3(1, 1, n), 256>>>(w);
        if (tensor) PrefillAttention<<<dim3(Splits, 1, n), 128>>>(w, l, 0);
        else AttentionTiles<<<dim3(Splits, AttnHeads, n), Head>>>(w, l, 0, nullptr);
        AttentionMerge<<<dim3(AttnHeads, 1, n), Head>>>(w, 0);
        check(cudaDeviceSynchronize());
    };
    run(false);
    std::vector<unsigned> scores(w.scores, w.scores + n * capacity);
    std::vector<BF> mix(w.mix, w.mix + n * Queries);
    // Adjacent queries select overlapping cold rows before and after Top.
    Layer cold = l;
    cold.hot = Top / 2;
    cold.cold = b.make<BF>((capacity - cold.hot) * 2 * Head);
    for (int pos = cold.hot; pos < capacity; ++pos)
        std::copy_n(l.kv - pos * l.kvStride, 2 * Head, cold.cold + (pos - cold.hot) * 2 * Head);
    w.stage = b.make<BF>(n * Top * 2 * Head);
    check(cudaMemset(w.scores, 0, capacity * sizeof(unsigned)));
    GatherCold<<<dim3(Top, 1, n), 2 * Head / 8>>>(w, cold, 0, w.scores);
    AttentionTiles<<<dim3(Splits, AttnHeads, n), Head>>>(w, cold, 0, w.scores);
    AttentionMerge<<<dim3(AttnHeads, 1, n), Head>>>(w, 0);
    check(cudaDeviceSynchronize());
    expect(!std::memcmp(mix.data(), w.mix, mix.size() * sizeof(BF)), "shared cold KV rows");
    if (!tensorCores) return;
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

static void testGrouped(bool direct, int columns) {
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
    l.records = b.make<Expert>(2);
    l.expertStride = 1;
    w.order = b.make<int>(routes);
    w.sorted = b.make<int>(routes);
    auto *resident = b.make<int>(Experts);
    std::fill_n(resident, Experts, -1);
    resident[1] = 0;
    std::mt19937 rng(321);
    for (int i = 0; i < routes; ++i) w.routes[i] = rng() % 2;
    for (int i = 0; i < n * Latent; ++i) w.latent[i] = BF(float(int(rng() % 7) - 3) / 8.f);
    for (int e = 0; e < 2; ++e) {
        auto &rec = l.expert(e);
        for (auto &v : rec.w1) v = rng();
        for (auto &v : rec.w2) v = rng();
        for (auto &v : rec.s1) v = 120 + rng() % 3;
        for (auto &v : rec.s2) v = 120 + rng() % 3;
    }
    SortRoutes<<<1, Experts>>>(w, routes, direct ? nullptr : resident);
    if (!direct) GroupRoutes<<<1, Experts>>>(w.sorted, routes, w.jobs, w.numJobs, 0);
    TensorExpert<true><<<dim3(ExpertDim / columns, maxJobs(routes)), 128>>>(w, l);
    TensorExpert<false><<<dim3(Latent / columns, maxJobs(routes)), 128>>>(w, l);
    check(cudaDeviceSynchronize());
    if (!direct) {
        expect(std::is_sorted(w.sorted, w.sorted + routes, std::greater<int>()), "cache hit ordering");
        for (int i = 0; i < routes; ++i)
            expect(w.sorted[i] == w.routes[w.order[i]], "route permutation");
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

int main() try {
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    check(status);
    cudaDeviceProp prop{};
    if (!count) return 77;
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major * 10 + prop.minor < 75) return 77;
    testSelection();
    testDensePack();
    testVocabulary();
    testPrefillAttention(prop.major >= 8);
    testRouterAndCache();
    testExpert();
    testJobCapacity();
    int columns = prop.major == 7 ? TuringColumns : TensorColumns;
    testGrouped(false, columns);
    testGrouped(true, columns);
    testRecurrence();
    std::cout << "PASS Mistral 5 Nano\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
