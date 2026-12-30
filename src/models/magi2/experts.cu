#include "device.cuh"
#include "expert_gemm.cuh"
#include "host.h"
#include "tensor_plan.h"
#include <climits>
#include <cuda_fp8.h>
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif
namespace fastllm::magi2 {
namespace {
struct Packed {
    const U *w, *s;
    const float *g;
    int rows, in;
};
#if CUDART_VERSION < 12080 || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ inline float e2m1(int a) {
    const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return a & 8 ? -v[a & 7] : v[a & 7];
}
#endif
__device__ inline float scale8(U x) {
    return __half2float(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3));
}
// The Comfy NVFP4 encoding has even columns in the high nibble. Scale
// blocks are tiled separately for each matrix, including each expert.
// A thread expands one complete group of sixteen values. This reuses
// the block scale and issues two aligned 128-bit stores per group.
template <bool masked = false, bool gateUp = false>
__global__ void unpack(Packed p, int start, B *y, size_t pairs, const U *active = nullptr) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs / 8)
        return;
    const unsigned groups = p.in / 16;
    unsigned j = i + unsigned(start) * p.rows * groups;
    unsigned row = j / groups, col = j % groups;
    if constexpr (masked)
        if (!active[row / p.rows])
            return;
    unsigned tile = row / 128 * (groups / 4) + col / 4;
    unsigned offset = tile * 512 + (row % 32) * 16 + (row / 32 % 4) * 4 + col % 4;
    float s = scale8(p.s[offset]) * p.g[row / p.rows];
    uint2 bytes = reinterpret_cast<const uint2 *>(p.w)[j];
#pragma unroll
    for (int halfIndex = 0; halfIndex < 2; ++halfIndex) {
        unsigned raw = halfIndex ? bytes.y : bytes.x;
        alignas(16) __nv_bfloat162 block[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            U v = raw >> (8 * t);
#if CUDART_VERSION >= 12080 && __CUDA_ARCH__ >= 1000
            auto vals = __half22float2(__nv_cvt_fp4x2_to_halfraw2(v, __NV_E2M1));
            block[t] = __floats2bfloat162_rn(s * vals.y, s * vals.x);
#else
            block[t] = __floats2bfloat162_rn(s * e2m1(v >> 4), s * e2m1(v & 15));
#endif
        }
        unsigned dst = gateUp ? expert::gateVector(i, halfIndex) : i * 2 + halfIndex;
        reinterpret_cast<uint4 *>(y)[dst] = *reinterpret_cast<const uint4 *>(block);
    }
}
template <bool gateUp> void expandExperts(Packed weights, int start, Buf<B> &out, const U *active) {
    if (active)
        unpack<true, gateUp><<<grid(out.n / 16), 256>>>(weights, start, out.p, out.n / 2, active);
    else
        unpack<false, gateUp><<<grid(out.n / 16), 256>>>(weights, start, out.p, out.n / 2);
}
Buf<B> expandProjection(const Checkpoint &ck, const string &name, int n, int k, int used) {
    const auto &w = ck.at(name + ".weight");
    const auto &scale = ck.at(name + ".weight_scale");
    require(w.shape == vector<int>{n, k / 2} && n % 128 == 0 && k % 64 == 0, "NVFP4 matrix shape " + name);
    w.check("U8", size_t(n) * k / 2);
    scale.check("F8_E4M3", size_t(n) * k / 16);
    // Video-only ranks do not need the audio and text panels. A complete
    // panel ends on a scale tile boundary, so its prefix is contiguous.
    auto prefix = [&](const Tensor &t) { return t.resident ? upload<U>(t) : Buf<U>(t.bytes / n * used, t.data); };
    auto data = prefix(w), scales = prefix(scale);
    auto global = read<float>(ck, name + ".weight_scale_2", 1);
    Buf<B> result(size_t(used) * k);
    unpack<<<grid(result.n / 16), 256>>>({data.p, scales.p, global.p, used, k}, 0, result.p, result.n / 2);
    return result;
}
constexpr int E = 256, D = expert::input, K = 8, F = expert::hidden, Heads = 16;
__global__ void toRouter(const B *x, float *y, int head, int stride, size_t size) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < size)
        y[i] = float(x[(i / D * stride + head) * D + i % D]);
}
__global__ void route(const float *score, const float *bias, float *prob, int *ids, int *counts) {
    int i = threadIdx.x, r = blockIdx.x;
    __shared__ int winners[E / 32];
    float p = sigmoid(score[r * E + i]), b = p + bias[i];
    // Map finite float scores to signed integer order for warp reduction.
    // Treat both zeros equally and break ties by the original expert ID.
    int bits = b == 0.f ? 0 : __float_as_int(b);
    int key = bits ^ ((bits >> 31) & 0x7fffffff);
    for (int k = 0; k < K; ++k) {
        int local = __reduce_max_sync(0xffffffff, key);
        if (!(i % 32))
            winners[i / 32] = local;
        __syncthreads();
        int candidate = winners[i % (E / 32)];
        int best = __reduce_max_sync(0xffffffff, candidate);
        int warp = __ffs(__ballot_sync(0xffffffff, candidate == best)) - 1;
        int lane = __ffs(__ballot_sync(0xffffffff, key == best)) - 1;
        if (i / 32 == warp && i % 32 == lane) {
            ids[r * K + k] = i;
            prob[r * K + k] = p;
            key = INT_MIN;
            if (counts)
                atomicAdd(counts + i, 1);
        }
        __syncthreads();
    }
    if (i == 0) {
        float den = 0;
        for (int k = 0; k < K; k++)
            den += prob[r * K + k];
        for (int k = 0; k < K; k++)
            prob[r * K + k] = prob[r * K + k] / fmaxf(den, 1e-12f) * 5.16f;
    }
}
struct Router {
    Buf<float> weights, bias;
    Router(const Checkpoint &ck, const string &p)
        : weights(read<float>(ck, p + "router.weight", Heads * E * D)),
          bias(read<float>(ck, p + "router.expert_bias", Heads * E)) {}
    struct Result {
        Buf<float> probs;
        Buf<int> ids;
    };
    Result run(const B *x, int n, int h, int *counts = nullptr, int stride = Heads, int first = 0) const {
        Buf<float> input(n * D), scores(n * E);
        Result result{Buf<float>(n * K), Buf<int>(n * K)};
        toRouter<<<grid(input.n), 256>>>(x, input.p, h - first, stride, input.n);
        mm(input.p, weights.p + h * E * D, scores.p, n, D, E);
        route<<<n, E>>>(scores.p, bias.p + h * E, result.probs.p, result.ids.p, counts);
        return result;
    }
};
__global__ void reorder(const B *x, B *packed, int *ids, int *offsets, int h, int stride) {
    int r = blockIdx.x;
    __shared__ int pos;
    if (!threadIdx.x) {
        pos = atomicAdd(offsets + ids[r], 1);
        ids[r] = pos;
    }
    __syncthreads();
    reinterpret_cast<uint4 *>(packed + size_t(pos) * D)[threadIdx.x] =
        reinterpret_cast<const uint4 *>(x + (size_t(r / K) * stride + h) * D)[threadIdx.x];
}
__global__ void combine(const B *result, B *y, const float *prob, const int *ids, int h, int stride) {
    int r = blockIdx.x, i = threadIdx.x;
    float a = 0;
    for (int k = 0; k < K; ++k)
        a += prob[r * K + k] * float(result[size_t(ids[r * K + k]) * D + i]);
    y[(size_t(r) * stride + h) * D + i] = B(a);
}
} // namespace
__global__ void swiglu7(const B *x, B *y, int dim, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        size_t t = (i / dim) * 2 * dim + i % dim;
        y[i] = B(expert::activate(x[t], x[t + dim]));
    }
}
// cuBLAS can split K differently for a narrow audio/text projection. Keep
// the original output width for those two small GEMMs. Only this rank's
// Q/K/V columns carry data, all the other columns are zero padding.
static void modalityQKV(const B *x, const B *w, B *y, int n, int rank) {
    constexpr int k = 6144, full = tp::qkv, local = full / tp::ranks;
    Buf<B> padded(size_t(full) * k), tmp(size_t(n) * full);
    padded.clear();
    tp::qkvPanels(rank, tp::ranks, [&](int a, int b, int count) {
        GPU(cudaMemcpyAsync(padded.p + a * k, w + b * k, count * k * sizeof(B), cudaMemcpyDeviceToDevice));
    });
    mm(x, padded.p, tmp.p, n, k, full);
    tp::qkvPanels(rank, tp::ranks, [&](int a, int b, int count) {
        GPU(cudaMemcpy2DAsync(y + b, local * sizeof(B), tmp.p + a, full * sizeof(B), count * sizeof(B), n,
                              cudaMemcpyDeviceToDevice));
    });
}
Buf<B> projection(const Checkpoint &ck, const string &name, const B *x, int rows, int in, int out,
                  const int *sizes, int qkvRank) {
    int m = sizes ? 3 : 1;
    int active = m;
    while (active > 1 && !sizes[active - 1])
        --active;
    auto w = expandProjection(ck, name, m * out, in, active * out);
    Buf<B> y(size_t(rows) * out);
    size_t pos = 0;
    for (int i = 0; i < active; ++i) {
        int n = sizes ? sizes[i] : rows;
        auto weights = w.p + size_t(i) * out * in;
        if (i && qkvRank >= 0) {
            require(in == 6144 && out == tp::qkv / tp::ranks && qkvRank < tp::ranks, "invalid TP QKV");
            modalityQKV(x + pos * in, weights, y.p + pos * out, n, qkvRank);
        } else
            mm(x + pos * in, weights, y.p + pos * out, n, in, out);
        pos += n;
    }
    return y;
}
void expertHeads(const Checkpoint &ck, const string &prefix, const ExpertSlice &bank, const B *x, B *out,
                 int rows, ExpertUse *used, const BeforeExperts &before) {
    Router router(ck, prefix);
    const int first = bank.inputHeads == Heads ? 0 : bank.first;
    struct Routes {
        Router::Result result;
        vector<int> counts;
    };
    auto plan = [&](int i, int start) {
        Buf<int> counts(E);
        counts.clear();
        auto result = router.run(x + size_t(start) * bank.inputHeads * D, std::min(rows - start, expertChunk),
                                 bank.first + i, counts.p, bank.inputHeads, first);
        auto cnt = counts.host();
        if (used)
            for (int e = 0; e < E; ++e)
                (*used)[i * E + e] |= cnt[e] != 0;
        return Routes{std::move(result), std::move(cnt)};
    };
    // A single chunk gives an exact activity mask at bounded cost. Skip
    // unpacking unused experts even when all weights are already resident.
    // Disk prefetch also needs the union of all chunks before the first GEMM.
    const bool preplan = before || rows <= expertChunk;
    ExpertUse local{};
    vector<Routes> planned;
    Buf<U> active;
    if (preplan) {
        require(!before || used, "missing expert activity mask");
        if (!used)
            used = &local;
        for (int i = 0; i < bank.count; ++i)
            for (int start = 0; start < rows; start += expertChunk)
                planned.push_back(plan(i, start));
        if (before)
            before(*used);
        active = Buf<U>(bank.count * E, used->data());
    }
    size_t next = 0;
    // Only a single head's weights are widened during a GEMM. Bounded
    // groups of rows limit scratch space independently of clip duration.
    for (int iHead = 0; iHead < bank.count; ++iHead) {
        int h = bank.first + iHead;
        Buf<B> gw(size_t(E) * 2 * F * D), dw(size_t(E) * D * F);
        expandExperts<true>({bank.gate, bank.gateScale, bank.gateGlobal, 2 * F, D}, iHead * E, gw, active.p);
        expandExperts<false>({bank.down, bank.downScale, bank.downGlobal, D, F}, iHead * E, dw, active.p);
        for (int start = 0; start < rows; start += expertChunk) {
            int n = std::min(rows - start, expertChunk);
            size_t base = size_t(start) * bank.inputHeads * D;
            auto routes = preplan ? std::move(planned[next++]) : plan(iHead, start);
            auto &[probs, ids] = routes.result;
            auto &cnt = routes.counts;
            vector<int> prefixSum(E + 1);
            for (int i = 0; i < E; ++i)
                prefixSum[i + 1] = prefixSum[i] + cnt[i];
            require(prefixSum[E] == n * K, "invalid route count");
            Buf<int> offsets(prefixSum);
            expert::Plan schedule(prefixSum);
            Buf<B> packed(n * K * D), hidden(size_t(n) * K * F), result(n * K * D);
            reorder<<<n * K, D / 8>>>(x + base, packed.p, ids.p, offsets.p, h - first, bank.inputHeads);
            schedule.gateUp(packed.p, gw.p, hidden.p);
            schedule.down(hidden.p, dw.p, result.p);
            int stride = bank.outputHeads;
            combine<<<n, D>>>(result.p, out + size_t(start) * stride * D, probs.p, ids.p,
                              stride == Heads ? h : iHead, stride);
        }
    }
}
void routeHost(const Checkpoint &ck, const string &prefix, const B *x, HostBatch &batch) {
    int first = Heads - batch.heads;
    size_t pitch = batch.heads * D * sizeof(B);
    GPU(cudaMemcpy2D(batch.input.data(), pitch, x + first * D, Heads * D * sizeof(B), pitch, batch.rows,
                     cudaMemcpyDeviceToHost));
    Router router(ck, prefix);
    for (int h = first; h < Heads; h++) {
        for (int start = 0; start < batch.rows; start += expertChunk) {
            int n = std::min(batch.rows - start, expertChunk);
            size_t pos = (size_t(h - first) * batch.rows + start) * K;
            auto [probs, ids] = router.run(x + size_t(start) * Heads * D, n, h);
            GPU(cudaMemcpy(batch.probs.data() + pos, probs.p, probs.n * sizeof(float), cudaMemcpyDeviceToHost));
            GPU(cudaMemcpy(batch.ids.data() + pos, ids.p, ids.n * sizeof(int), cudaMemcpyDeviceToHost));
        }
    }
}
void validateNV(const Checkpoint &ck) {
    for (int i = 0; i < 40; ++i) {
        string p = "block.layers." + std::to_string(i) + ".";
        ck.at(p + "attention.linear_qkv.weight").check("U8", size_t(i < 2 || i >= 38 ? 3 : 1) * 10240 * 3072);
        if (i >= 2 && i < 38) {
            for (auto name : {"W_gate_up", "W_down"}) {
                string k = p + "mlp.moe_mlp." + name;
                size_t n = size_t(4096) * D * F * (name == string("W_down") ? 1 : 2);
                ck.at(k + ".weight").check("U8", n / 2);
                ck.at(k + ".weight_scale").check("F8_E4M3", n / 16);
                ck.at(k + ".weight_scale_2").check("F32", 4096);
            }
        }
    }
}
#ifdef MAGI_SELF_TESTS
namespace {
Buf<B> testData(size_t size, unsigned seed) {
    vector<B> v(size);
    for (auto &value : v) {
        seed = seed * 1664525u + 1013904223u;
        value = B((int(seed >> 27) - 16) / 24.f);
    }
    return Buf<B>(v);
}
void testGateUp() {
    // Exercise a nonzero bank offset, an empty expert and partial row tiles.
    const vector<int> offsets{0, 3, 3, 134, 262};
    int n = offsets.back();
    auto x = testData(n * D, 7);
    constexpr size_t matrix = 2 * F * D;
    vector<U> raw(5 * matrix / 2), scale(5 * matrix / 16);
    unsigned seed = 13;
    for (auto &v : raw) {
        seed = seed * 1664525u + 1013904223u;
        v = seed >> 24;
    }
    for (size_t i = 0; i < scale.size(); ++i)
        scale[i] = 48 + i % 16;
    Buf<U> bytes(raw), scales(scale), mask(vector<U>{0, 1, 0, 1, 1});
    Buf<float> global(vector<float>{0, .025f, 0, .04f, .07f});
    Packed weights{bytes.p, scales.p, global.p, 2 * F, D};
    Buf<B> w(4 * matrix), tiled(w.n);
    expandExperts<false>(weights, 1, w, nullptr);
    Buf<B> ref(n * F), actual(n * F), tmp(n * 2 * F);
    for (int e = 0; e + 1 < int(offsets.size()); ++e) {
        // The fused W1 uses one unsplit K=512 dot product. CUDA 13.5 can
        // choose split-K for a 128-row reference GEMM. Keep this oracle's
        // reduction schedule fixed even for the partial and empty experts.
        for (int r = offsets[e]; r < offsets[e + 1]; ++r)
            mm(x.p + r * D, w.p + e * 2 * F * D, tmp.p + r * 2 * F, 1, D, 2 * F);
    }
    swiglu7<<<grid(ref.n), 256>>>(tmp.p, ref.p, F, ref.n);
    expert::Plan plan(offsets);
    auto expected = ref.host();
    for (auto active : {mask.p, static_cast<U *>(nullptr)}) {
        tiled.clear();
        expandExperts<true>(weights, 1, tiled, active);
        plan.gateUp(x.p, tiled.p, actual.p);
        auto result = actual.host();
        require(!std::memcmp(result.data(), expected.data(), actual.n * sizeof(B)), "tiled W1 activation");
    }
}
void testDown() {
    // Include GEMV, empty experts, split-K and full tiles, and a large
    // expert just outside the calibration range. Compare before routing sums.
    vector<int> offsets{0};
    for (int n : {1, 0, 3, 17, 29, 42, 65, 128, 159, 201, 262, 347, 403, 420, 1024, expert::probeRows + 1})
        offsets.push_back(offsets.back() + n);
    auto x = testData(size_t(offsets.back()) * F, 111), w = testData((offsets.size() - 1) * F * D, 39);
    Buf<B> ref(size_t(offsets.back()) * D), actual(ref.n);
    for (int e = 0; e + 1 < int(offsets.size()); ++e) {
        int start = offsets[e];
        mm(x.p + start * F, w.p + e * F * D, ref.p + start * D, offsets[e + 1] - start, F, D);
    }
    expert::Plan plan(offsets);
    require(plan.fallback.size() >= 2, "single-row and uncalibrated W2 fallback");
    plan.down(x.p, w.p, actual.p);
    auto a = actual.host(), b = ref.host();
    require(!std::memcmp(a.data(), b.data(), actual.n * sizeof(B)), "W2 accumulation order");
}
} // namespace
void selftest() {
    testGateUp();
    testDown();
    vector<U> w(256 * 128 / 2, 0x2a), s(256 * 128 / 16);
    for (int i = 0; i < 256; i++)
        for (int j = 0; j < 8; j++)
            s[(((i / 128 * 2 + j / 4) * 32 + i % 32) * 4 + i / 32 % 4) * 4 + j % 4] = 56 + ((i * 3 + j) % 8);
    Buf<U> a(w), b(s);
    Buf<float> g(vector<float>{1, 2});
    Buf<B> y(256 * 128);
    unpack<<<grid(w.size() / 8), 256>>>({a.p, b.p, g.p, 128, 128}, 0, y.p, w.size());
    auto v = download(y);
    for (int i = 0; i < 256 * 128; ++i) {
        float ref = (1 + ((i / 128 * 3 + i % 128 / 16) % 8) * .125f) * (i < 128 * 128 ? 1 : 2) * (i % 2 ? -1 : 1);
        require(ref == v[i], "NVFP4 nibble/scale test");
    }
    Buf<float> z(256), bias(256), prob(8);
    Buf<int> ids(8), count(256);
    z.clear();
    bias.clear();
    count.clear();
    route<<<1, 256>>>(z.p, bias.p, prob.p, ids.p, count.p);
    auto ii = ids.host();
    auto pp = prob.host();
    for (int k = 0; k < 8; k++)
        require(ii[k] == k && fabsf(pp[k] - .645f) < 1e-6f, "routing test");
    vector<float> offsets(256, -2.f);
    vector<int> expected{201, 78, 110, 1, 32, 97, 128, 253};
    for (int i : expected)
        offsets[i] = -1.f;
    offsets[201] = 0.f;
    offsets[78] = offsets[110] = -.5f;
    bias = Buf<float>(offsets);
    route<<<1, 256>>>(z.p, bias.p, prob.p, ids.p, nullptr);
    require(ids.host() == expected, "cross-warp routing ties and negative scores");
}
#endif
} // namespace fastllm::magi2
