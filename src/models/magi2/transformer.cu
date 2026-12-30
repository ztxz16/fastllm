#include "device.cuh"
#include "tensor_plan.h"
#include <random>
#include <chrono>
#include <cstring>
#include <optional>

namespace fastllm::magi2 {
namespace {
constexpr int C = 6144, S = 4 * C;
struct Sequence {
    int sizes[3]{}, n = 0, clean = 0;
    Buf<float> rope;
    VideoBlocks blocks;
    Sequence() = default;
    Sequence(const Layout &l, const Options &o)
        : sizes{l.video(), l.audio, l.text}, n(l.total()), rope(l.angles()), blocks(videoBlocks(l, o)) {}
};
__global__ void inject(const float *x, const float *b, B *y, float t, size_t n, int clean) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n)
        return;
    int c = i % S;
    float z = x[i] + b[c];
    if (c < 64) {
        if (i / S < size_t(clean))
            t = 0;
        float a = t * 1000.f * powf(10000.f, -float(c % 32) / 32);
        z = c < 32 ? cosf(a) : sinf(a);
    }
    y[i] = B(z);
}
__global__ void advance(float *x, const float *v, float dt, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n)
        x[i] -= dt * v[i];
}
struct Adapters {
    Buf<float> w[3], b[3], post[2];
    int dims[3] = {48, 64, 5120};
    Adapters(const Checkpoint &ck) {
        const string names[] = {"video", "audio", "text"};
        for (int i = 0; i < 3; i++) {
            string p = "pre_adapter." + names[i] + "_embedder.";
            w[i] = read<float>(ck, p + "weight", S * dims[i]);
            b[i] = read<float>(ck, p + "bias", S);
            if (i < 2)
                post[i] = read<float>(ck, "post_adapter.final_linear_" + names[i] + ".weight", S * dims[i]);
        }
    }
    Buf<B> embed(const Sequence &seq, Buf<float> *x, float *t) {
        Buf<B> streams(size_t(seq.n) * S);
        size_t first = 0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < seq.sizes[i]; j += 4096) {
                int n = std::min(4096, seq.sizes[i] - j);
                Buf<float> z(n * S);
                mm(x[i].p + j * dims[i], w[i].p, z.p, n, dims[i], S);
                inject<<<grid(z.n), 256>>>(z.p, b[i].p, streams.p + (first + j) * S, t[i], z.n,
                                           i == 0 ? std::max(0, seq.clean - j) : 0);
            }
            first += seq.sizes[i];
        }
        return streams;
    }
    void update(const Sequence &seq, Buf<float> *x, const B *streams, const float *dt) {
        size_t first = 0;
        for (int i = 0; i < 2; i++) {
            for (int j = i == 0 ? seq.clean : 0; j < seq.sizes[i]; j += 4096) {
                int n = std::min(4096, seq.sizes[i] - j);
                Buf<float> z(n * S), v(n * dims[i]);
                normKernel<<<n, 256>>>(streams + (first + j) * S, z.p, (float *)nullptr, S, 0, 1e-6f);
                mm(z.p, post[i].p, v.p, n, S, dims[i]);
                advance<<<grid(v.n), 256>>>(x[i].p + j * dims[i], v.p, dt[i], v.n);
            }
            first += seq.sizes[i];
        }
    }
};
void linearF32(const float *x, const float *w, float *y, const Sequence &seq, int k, int d, bool multi) {
    size_t base = 0;
    for (int i = 0; i < (multi ? 3 : 1); i++) {
        int rows = multi ? seq.sizes[i] : seq.n;
        mm(x + base * k, w + size_t(i) * k * d, y + base * d, rows, k, d);
        base += rows;
    }
}
__global__ void sinkhorn(const float *logits, const float *bias, B *coeff, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    float z[24];
    B *w = coeff + 24 * t;
    for (int i = 0; i < 24; i++)
        z[i] = logits[t * 24 + i] + bias[i];
    for (int i = 0; i < 8; ++i)
        w[i] = B((i < 4 ? 1.f : 2.f) * sigmoid(z[i]));
    float *m = z + 8;
    constexpr float eps = 1e-12f;
    for (int r = 0; r < 4; r++) {
        float a = -INFINITY, s = 0;
        for (int c = 0; c < 4; c++)
            a = fmaxf(a, m[r * 4 + c]);
        for (int c = 0; c < 4; c++)
            s += m[r * 4 + c] = expf(m[r * 4 + c] - a);
        for (int c = 0; c < 4; c++)
            m[r * 4 + c] = m[r * 4 + c] / s + eps;
    }
    for (int it = 0; it < 20; it++) {
        for (int c = 0; c < 4; c++) {
            float den = eps;
            for (int r = 0; r < 4; r++)
                den += m[r * 4 + c];
            for (int r = 0; r < 4; r++)
                m[r * 4 + c] /= den;
        }
        for (int r = 0; r < 4; r++) {
            float den = eps;
            for (int c = 0; c < 4; c++)
                den += m[r * 4 + c];
            for (int c = 0; c < 4; c++)
                m[r * 4 + c] /= den;
        }
    }
    for (int i = 8; i < 24; ++i)
        w[i] = B(z[i]);
}
template <bool Post> __global__ void mixStreams(B *s, const B *coeff, B *x) {
    size_t t = blockIdx.x / (C / 256), j = (blockIdx.x % (C / 256)) * 256 + threadIdx.x;
    s += t * S + j;
    coeff += t * 24;
    x += t * C + j;
    float a[4];
    for (int i = 0; i < 4; ++i)
        a[i] = float(s[i * C]);
    if (Post) {
        float y = float(*x);
        for (int i = 0; i < 4; ++i) {
            float v = 0;
            for (int k = 0; k < 4; k++)
                v += a[k] * float(coeff[8 + i * 4 + k]);
            s[i * C] = B(v + float(coeff[4 + i]) * y);
        }
    } else {
        float v = 0;
        for (int i = 0; i < 4; ++i)
            v += float(coeff[i]) * a[i];
        *x = B(v);
    }
}
struct Branch {
    Buf<B> coeff, inp;
    Branch(const Checkpoint &ck, const string &p, bool multi, const string &norm, int m, B *state,
           const Sequence &seq)
        : coeff(24 * seq.n), inp(size_t(seq.n) * C) {
        auto w = read<float>(ck, p + ".proj.weight", S * 24 * (multi ? 3 : 1));
        auto b = read<float>(ck, p + ".bias", 24);
        auto gamma = read<float>(ck, norm + ".weight", C * m);
        Buf<float> u(24 * seq.n);
        size_t pos = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < seq.sizes[i]; j += tp::alignment) {
                int rows = std::min(tp::alignment, seq.sizes[i] - j);
                Buf<float> z(rows * S);
                normKernel<<<rows, 256>>>(state + (pos + j) * S, z.p, (float *)nullptr, S, 0, 1e-6f);
                mm(z.p, w.p + (multi ? i : 0) * S * 24, u.p + 24 * (pos + j), rows, S, 24);
            }
            pos += seq.sizes[i];
        }
        sinkhorn<<<grid(seq.n), 256>>>(u.p, b.p, coeff.p, seq.n);
        mixStreams<false><<<grid(inp.n), 256>>>(state, coeff.p, inp.p);
        pos = 0;
        for (int i = 0; i < 3; ++i) {
            if (!seq.sizes[i])
                continue;
            normKernel<<<seq.sizes[i], 256>>>(inp.p + pos * C, inp.p + pos * C, gamma.p + (m == 1 ? 0 : i * C), C,
                                              0, 1e-6f);
            pos += seq.sizes[i];
        }
    }
    void finish(B *state, Buf<B> y) {
        require(y.n == inp.n, "branch shape");
        mixStreams<true><<<grid(inp.n), 256>>>(state, coeff.p, y.p);
    }
};
template <int Parts = 1>
__global__ void qkRope(B *qkv, const float *qw, const float *kw, const float *angles, int nv, int na,
                       bool multi) {
    int t = blockIdx.x / (72 / Parts), h = blockIdx.x % (72 / Parts), d = threadIdx.x;
    B *ptr = qkv + size_t(t) * (tp::qkv / Parts) + h * 128;
    float a = float(ptr[d]);
    int m = multi ? int(t >= nv) + int(t >= nv + na) : 0;
    float v = a * rsqrtf(blockSum(a * a) / 128 + 1e-6f) * (h < 64 / Parts ? qw : kw)[m * 128 + d];
    __shared__ float u[128];
    u[d] = v;
    __syncthreads();
    if (d < 96) {
        const float *r = angles + t * 96;
        v = v * r[48 + d % 48] + r[d % 48] * (d < 48 ? -u[d + 48] : u[d - 48]);
    }
    ptr[d] = B(v);
}
struct alignas(8) GatePack {
    B values[4];
};
__global__ void gateSink(B *y, const float *lse, const float *sinks, const float *g, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n / 4)
        return;
    // One warp per 128-wide head. Preserve both BF16 roundings.
    int j = i / 32;
    float mass = sigmoid(lse[j] * .69314718056f - sinks[j % 64]);
    float gate = sigmoid(g[j]);
    auto *packs = reinterpret_cast<GatePack *>(y);
    auto pack = packs[i];
    for (auto &v : pack.values)
        v = B(float(B(float(v) * mass)) * gate);
    packs[i] = pack;
}
template <int Parts>
Buf<B> projectQKV(const Checkpoint &ck, const string &k, bool multi, const Sequence &seq, const B *x,
                  const float *angles, int rank = -1) {
    auto qkv = projection(ck, k + "linear_qkv", x, seq.n, C, tp::qkv / Parts, multi ? seq.sizes : nullptr, rank);
    auto qw = read<float>(ck, k + "q_norm.weight", 128 * (multi ? 3 : 1)),
         kw = read<float>(ck, k + "k_norm.weight", qw.n);
    qkRope<Parts><<<seq.n * (72 / Parts), 128>>>(qkv.p, qw.p, kw.p, angles, seq.sizes[0], seq.sizes[1], multi);
    return qkv;
}
Buf<float> attentionGate(const Checkpoint &ck, const string &k, bool multi, const Sequence &seq, const B *x) {
    Buf<float> g(size_t(seq.n) * 64);
    auto gw = read<float>(ck, k + "linear_g.weight", C * 64 * (multi ? 3 : 1));
    auto input = convert<float>(x, size_t(seq.n) * C);
    linearF32(input.p, gw.p, g.p, seq, C, 64, multi);
    return g;
}
void finishAttention(const Checkpoint &ck, const string &k, bool multi, const Sequence &seq, B *state, Branch &a,
                     Buf<B> y, Buf<float> lse, const float *gate) {
    auto sinks = read<float>(ck, k + "sinks", 64);
    gateSink<<<grid(y.n / 4), 256>>>(y.p, lse.p, sinks.p, gate, y.n);
    a.finish(state, projection(ck, k + "linear_proj", y.p, seq.n, tp::query, C, multi ? seq.sizes : nullptr));
}
void attnBlock(const Checkpoint &ck, const string &p, bool multi, const Sequence &seq, B *state,
               ExpertPipeline &pipeline) {
    Branch a(ck, p + "mhc_attn", multi, p + "attention.pre_norm", multi ? 3 : 1, state, seq);
    string k = p + "attention.";
    auto qkv = projectQKV<1>(ck, k, multi, seq, a.inp.p, seq.rope.p);
    Buf<B> y(size_t(seq.n) * tp::query);
    Buf<float> lse(size_t(seq.n) * 64);
    pipeline.attend(qkv.p, y.p, lse.p, seq.blocks);
    qkv = {};
    auto gate = attentionGate(ck, k, multi, seq, a.inp.p);
    finishAttention(ck, k, multi, seq, state, a, std::move(y), std::move(lse), gate.p);
}
void finishMLP(const Checkpoint &ck, const string &k, bool dense, const Sequence &seq, B *state, Branch &a,
               Buf<B> h) {
    int n = seq.n;
    auto ffn = [&](string key, int dim, const int *sizes) {
        auto gu = projection(ck, k + key + "gate_up_proj", a.inp.p, n, C, dim * 2, sizes);
        Buf<B> hidden(size_t(n) * dim);
        swiglu7<<<grid(hidden.n), 256>>>(gu.p, hidden.p, dim, hidden.n);
        gu = {};
        return projection(ck, k + key + "down_proj", hidden.p, n, dim, C, sizes);
    };
    if (dense)
        a.finish(state, ffn("", 16384, seq.sizes));
    else {
        auto routed = projection(ck, k + "merge_linear", h.p, n, 8192, C, nullptr);
        h = {};
        auto shared = ffn("shared_", 2048, nullptr);
        add(shared, ffn("modality_", 2048, seq.sizes));
        add(routed, shared);
        a.finish(state, std::move(routed));
    }
}
void mlpBlock(const Checkpoint &ck, const string &p, bool dense, const Sequence &seq, B *state,
              ExpertPipeline &pipeline, int layer) {
    Branch a(ck, p + "mhc_mlp", dense, p + "mlp.pre_norm", 3, state, seq);
    string k = p + "mlp.";
    Buf<B> h;
    if (!dense) {
        auto split = projection(ck, k + "split_linear", a.inp.p, seq.n, C, 8192, nullptr);
        h = Buf<B>(split.n);
        pipeline.run(layer, split.p, h.p);
    }
    finishMLP(ck, k, dense, seq, state, a, std::move(h));
}

// The residual streams stay sequence-sharded for the entire denoising step.
// Gather the normalized input for the two column-parallel projections. After
// attention or routing, transpose the head partition back to a row partition.
// This avoids summing independently rounded partial dot products across GPUs.
struct TransformerStep {
    struct Part {
        Sequence seq;
        int begin = 0;
        Buf<B> state, heads;
        Buf<float> lse, gate;
        std::optional<Branch> branch;
    };
    std::array<Part, tp::ranks> parts;
    ExpertPipeline &pipeline;
    const Sequence &seq;
    int base;
    B *state;

    TransformerStep(ExpertPipeline &p, const Sequence &s, int device, B *x)
        : pipeline(p), seq(s), base(device), state(x) {}
    ~TransformerStep() {
        if (!pipeline.tensorParallel())
            return;
        // Also release partially constructed ranks on their owning device.
        for (int r = tp::ranks - 1; r >= 0; --r) {
            cudaSetDevice(base + r);
            parts[r] = {};
        }
    }
    void scatter() {
        if (!pipeline.tensorParallel())
            return;
        pipeline.eachRank([&](int r, const Checkpoint &) {
            auto &a = parts[r];
            a.begin = tp::boundary(r, seq.sizes[0]);
            a.seq.n = tp::rows(r, seq.sizes[0], seq.n);
            a.seq.sizes[0] = tp::boundary(r + 1, seq.sizes[0]) - a.begin;
            if (r == tp::ranks - 1) {
                a.seq.sizes[1] = seq.sizes[1];
                a.seq.sizes[2] = seq.sizes[2];
            }
            if (!r) {
                a.state.p = state;
                a.seq.rope = seq.rope;
            } else {
                a.state = Buf<B>(size_t(a.seq.n) * S);
                a.seq.rope = Buf<float>(seq.rope.n);
                GPU(cudaMemcpyPeerAsync(a.state.p, base + r, state + size_t(a.begin) * S, base,
                                        a.state.n * sizeof(B)));
                GPU(cudaMemcpyPeerAsync(a.seq.rope.p, base + r, seq.rope.p, base, seq.rope.n * sizeof(float)));
            }
        });
    }
    void gather() {
        if (!pipeline.tensorParallel())
            return;
        pipeline.eachRank([&](int r, const Checkpoint &) {
            auto &a = parts[r];
            if (r)
                GPU(cudaMemcpyPeerAsync(state + size_t(a.begin) * S, base, a.state.p, base + r,
                                        a.state.n * sizeof(B)));
        });
    }
    Buf<B> inputs(int r) const {
        Buf<B> all(size_t(seq.n) * C);
        for (int i = 0; i < tp::ranks; ++i) {
            int src = (r + i) % tp::ranks;
            const auto &a = parts[src];
            B *dst = all.p + size_t(a.begin) * C;
            const auto &x = a.branch->inp;
            if (src == r)
                GPU(cudaMemcpyAsync(dst, x.p, x.n * sizeof(B), cudaMemcpyDeviceToDevice));
            else
                GPU(cudaMemcpyPeerAsync(dst, base + r, x.p, base + src, x.n * sizeof(B)));
        }
        return all;
    }
    template <class T> Buf<T> collect(int r, int width, Buf<T> Part::*field) const {
        const int rows = parts[r].seq.n, cols = width / tp::ranks;
        Buf<T> y(size_t(rows) * width), tmp(size_t(rows) * cols);
        for (int i = 0; i < tp::ranks; ++i) {
            int src = (r + i) % tp::ranks;
            const T *x = (parts[src].*field).p + size_t(parts[r].begin) * cols;
            if (src != r) {
                GPU(cudaMemcpyPeerAsync(tmp.p, base + r, x, base + src, tmp.n * sizeof(T)));
                x = tmp.p;
            }
            size_t pitch = cols * sizeof(T);
            GPU(cudaMemcpy2DAsync(y.p + src * cols, width * sizeof(T), x, pitch, pitch, rows,
                                  cudaMemcpyDeviceToDevice));
        }
        return y;
    }
    void attentionLayer(const string &p, bool multi) {
        string k = p + "attention.";
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto &a = parts[r];
            a.heads = {};
            a.branch.emplace(ck, p + "mhc_attn", multi, k + "pre_norm", multi ? 3 : 1, a.state.p, a.seq);
        });
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto &a = parts[r];
            auto input = inputs(r);
            // The narrow FP32 GEMM uses different reductions at different
            // row counts. Preserve the full shape and distribute its 64 logits.
            if (!r)
                a.gate = attentionGate(ck, k, multi, seq, input.p);
            auto qkv = projectQKV<tp::ranks>(ck, k, multi, seq, input.p, a.seq.rope.p, r);
            input = {};
            constexpr int q = tp::query / tp::ranks, kv = tp::kv / tp::ranks;
            a.heads = Buf<B>(size_t(seq.n) * q);
            a.lse = Buf<float>(size_t(seq.n) * (q / 128));
            attention(qkv.p, qkv.p + q, qkv.p + q + kv, a.heads.p, a.lse.p, seq.n, q / 128, kv / 128, q + 2 * kv,
                      seq.blocks);
        });
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto &a = parts[r];
            auto y = collect(r, tp::query, &Part::heads);
            auto lse = collect(r, 64, &Part::lse);
            if (r) {
                a.gate = Buf<float>(lse.n);
                GPU(cudaMemcpyPeerAsync(a.gate.p, base + r, parts[0].gate.p + size_t(a.begin) * 64, base,
                                        lse.n * sizeof(float)));
            }
            finishAttention(ck, k, multi, a.seq, a.state.p, *a.branch, std::move(y), std::move(lse), a.gate.p);
            a.branch.reset();
        });
    }
    void mlpLayer(const string &p, bool dense, int layer) {
        string k = p + "mlp.";
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto &a = parts[r];
            a.heads = {};
            a.lse = {};
            a.gate = {};
            if (dense)
                return mlpBlock(ck, p, true, a.seq, a.state.p, pipeline, layer);
            a.branch.emplace(ck, p + "mhc_mlp", false, k + "pre_norm", 3, a.state.p, a.seq);
        });
        if (dense)
            return;
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto split = projection(ck, k + "split_linear", inputs(r).p, seq.n, C, 8192 / tp::ranks, nullptr);
            parts[r].heads = Buf<B>(split.n);
            pipeline.localExperts(r, layer, split.p, parts[r].heads.p);
        });
        pipeline.eachRank([&](int r, const Checkpoint &ck) {
            auto &a = parts[r];
            finishMLP(ck, k, false, a.seq, a.state.p, *a.branch, collect(r, 8192, &Part::heads));
            a.branch.reset();
        });
    }
    void run(const Checkpoint &ck, int layer) {
        string p = "block.layers." + std::to_string(layer) + ".";
        bool dense = layer < 2 || layer >= 38;
        if (pipeline.tensorParallel()) {
            attentionLayer(p, dense);
            mlpLayer(p, dense, layer);
        } else {
            attnBlock(ck, p, dense, seq, state, pipeline);
            mlpBlock(ck, p, dense, seq, state, pipeline, layer);
        }
        GPU(cudaGetLastError());
    }
};
} // namespace
#ifdef MAGI_SELF_TESTS
// Include a short text panel, a partial page and a nonuniform last rank.
// The two layers exercise both projection layouts and both attention modes.
bool testTensorParallel(Checkpoint &ck, Options o) {
    o.width = 640;
    o.height = 400;
    o.fps = 12.5;
    o.seconds = 5.44;
    o.steps = 1;
    o.videoKeep = 20;
    Layout layout(o, 96);
    Sequence seq(layout, o);
    auto run = [&](bool split) {
        Options config = o;
        config.expertGpus = split ? tp::ranks : 1;
        ExpertPipeline pipeline(ck, config, seq.n, seq.sizes[0]);
        if (split && !pipeline.tensorParallel())
            return vector<B>{};
        Adapters adapter(ck);
        std::mt19937 gen(21);
        std::normal_distribution<float> normal;
        Buf<float> inputs[3];
        for (int i = 0; i < 3; ++i) {
            vector<float> x(seq.sizes[i] * adapter.dims[i]);
            for (auto &v : x)
                v = normal(gen);
            inputs[i] = Buf<float>(x);
        }
        float t[] = {1, 1, 0};
        auto state = adapter.embed(seq, inputs, t);
        TransformerStep step(pipeline, seq, o.device, state.p);
        step.scatter();
        seq.blocks = {};
        step.run(ck, 0);
        seq.blocks = videoBlocks(layout, o);
        step.run(ck, 2);
        step.gather();
        return state.host();
    };
    auto actual = run(true);
    if (actual.empty())
        return false;
    auto ref = run(false);
    require(actual.size() == ref.size() && !std::memcmp(actual.data(), ref.data(), ref.size() * sizeof(B)),
            "TP4 residual streams differ");
    return true;
}

void testAttention() {
    // Non-power-of-two sequence, packed QKV stride, non-trivial GQA mapping.
    constexpr int n = 19;
    vector<float> src(n * 10240), rot(n * 96), weights(3 * 128);
    for (int m = 0; m < 3; ++m)
        for (int j = 0; j < 128; ++j)
            weights[m * 128 + j] = 1 + m + j % 4;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 48; ++j)
            rot[i * 96 + j] = 1;
        for (int j = 0; j < 10240; ++j)
            src[i * 10240 + j] = j < 9216 ? 1.f : (j % 2 ? -1.f : 1.f) * ((j - 9216) / 128 + i);
    }
    Buf<float> in(src), w(weights), a(rot), lse(n * 64);
    auto qkv = convert<B>(in.p, in.n);
    qkRope<<<n * 72, 128>>>(qkv.p, w.p, w.p, a.p, 5, 3, true);
    auto got = download(qkv);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 10240; ++j) {
            int d = j % 128, m = (i >= 5) + (i >= 8);
            float ref = j >= 9216 ? src[i * 10240 + j] : weights[m * 128 + d] * (d < 48 ? -1 : 1);
            require(got[i * 10240 + j] == ref, "QK norm and rotary");
        }
    Buf<B> out(n * 8192);
    // Zero queries produce the per-KV-head mean and log2(n) LSE.
    for (int i = 0; i < n; ++i)
        std::fill_n(src.data() + i * 10240, 8192, 0.f);
    in = Buf<float>(src);
    qkv = convert<B>(in.p, in.n);
    attention(qkv.p, qkv.p + 8192, qkv.p + 9216, out.p, lse.p, n, 64, 8, 10240);
    got = download(out);
    for (int i = 0; i < n * 8192; ++i)
        require(got[i] == (i % 2 ? -1 : 1) * (9 + (i / 1024) % 8), "packed GQA");
    for (float x : lse.host())
        require(std::abs(x - std::log2(float(n))) < 1e-4f, "log2 LSE");

    // Alternate signs within each pack and change gates at head boundaries.
    vector<float> gates(n * 64), sinks(64);
    for (int i = 0; i < n * 64; ++i)
        gates[i] = (i % 7 - 3) * .5f;
    for (int i = 0; i < 64; ++i)
        sinks[i] = (i % 5) * .75f;
    Buf<float> g(gates), sink(sinks);
    gateSink<<<grid(out.n / 4), 256>>>(out.p, lse.p, sink.p, g.p, out.n);
    auto result = download(out);
    for (int i = 0; i < n * 8192; ++i) {
        int j = i / 128;
        float mass = n / (n + std::exp(sinks[j % 64]));
        float gate = 1.f / (1.f + std::exp(-gates[j]));
        require(result[i] == float(B(float(B(got[i] * mass)) * gate)), "attention sink and gate");
    }
}
#endif
DeviceSession::DeviceSession(int device) : id(device) {
    GPU(cudaSetDevice(id));
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, id));
    require(prop.major >= 8, "native BF16 requires SM80+");
    cudaMemPool_t pool;
    GPU(cudaDeviceGetDefaultMemPool(&pool, id));
    uint64_t threshold = uint64_t(30) << 30;
    GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}
DeviceSession::~DeviceSession() {
    // Let all queued cudaFreeAsync operations finish before trimming the
    // pool. A retained pool skews cudaMemGetInfo on the next request.
    cudaMemPool_t pool;
    if (cudaStreamSynchronize(nullptr) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, id) == cudaSuccess)
        cudaMemPoolTrimTo(pool, 0);
}
Latents denoise(const fs::path &root, const Layout &l, const vector<float> &text, const Options &o) {
    Checkpoint ck;
    ck.index(root / "base");
    validateNV(ck);
    require(o.steps > 0 && o.steps <= 100 && text.size() == size_t(l.text) * 5120, "sampler inputs");
    Sequence seq(l, o);
    if (o.videoKeep != 100) {
        if (seq.blocks.active())
            fprintf(stderr, "experimental sparse attention, %d/%d video blocks per query head, %s\n",
                    seq.blocks.keep, seq.blocks.count, seq.blocks.sage ? "Sage INT8 QK / FP8 PV" : "BF16");
        else
            fprintf(stderr, "using full attention, all video blocks kept\n");
    }
    Adapters adapter(ck);
    ExpertPipeline pipeline(ck, o, seq.n, seq.sizes[0]);
    auto noise = [&](size_t n, uint64_t stream) {
        std::mt19937_64 gen(o.seed ^ stream);
        std::normal_distribution<float> normal;
        vector<float> v(n);
        for (auto &x : v)
            x = normal(gen);
        return Buf<float>(v);
    };
    Buf<float> x[] = {noise(l.video() * 48, 0x76), noise(l.audio * 64, 0x61), Buf<float>(text)};
    if (!o.image.empty()) {
        if (o.progress)
            o.progress("image", 0);
        auto frame = encodeImage(root, l, readImage(o));
        seq.clean = l.width * l.height;
        GPU(cudaMemcpy(x[0].p, frame.data(), frame.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    auto shift = [&](int i, float s) {
        float t = float(o.steps - i) / o.steps;
        return t * s / (1 + (s - 1) * t);
    };
    for (int step = 0; step < o.steps; step++) {
        if (o.progress)
            o.progress("denoise", step);
        auto start = std::chrono::steady_clock::now();
        float t[] = {shift(step, 7), shift(step, 3), 0};
        auto state = adapter.embed(seq, x, t);
        {
            TransformerStep blocks(pipeline, seq, o.device, state.p);
            blocks.scatter();
            for (int layer = 0; layer < 40; ++layer)
                blocks.run(ck, layer);
            blocks.gather();
        }
        float dt[] = {t[0] - shift(step + 1, 7), t[1] - shift(step + 1, 3)};
        adapter.update(seq, x, state.p, dt);
        GPU(cudaDeviceSynchronize());
        fprintf(stderr, "step %d/%d %.3f s\n", step + 1, o.steps,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return {x[0].host(), x[1].host()};
}
} // namespace fastllm::magi2
