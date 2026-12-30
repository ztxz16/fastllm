#include "device.cuh"
#include "tokenizer.h"
#include <cstring>
namespace fastllm::magi2 {
namespace {
constexpr int H = 5120, V = 6144, Q = 10240;
Buf<B> linear(const Checkpoint &ck, const string &key, const Buf<B> &x, int k, int n) {
    auto w = read<B>(ck, key + ".weight", size_t(n) * k);
    Buf<B> y(x.n / k * n);
    mm(x.p, w.p, y.p, x.n / k, k, n);
    return y;
}
Buf<B> normalized(const Checkpoint &ck, const string &key, const Buf<B> &x) {
    auto w = read<B>(ck, key + ".weight", H);
    Buf<B> y(x.n);
    normKernel<<<x.n / H, 256>>>(x.p, y.p, w.p, H, 1, 1e-6f);
    return y;
}
__global__ void ffn(B *g, const B *u, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        float x = float(g[i]);
        g[i] = B(float(B(x * sigmoid(x))) * float(u[i]));
    }
}
__global__ void convolution(const B *x, B *y, const B *w, int n) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float a = 0;
    for (int k = 0; k < 4; ++k)
        if (t + k >= 3)
            a += float(x[(t + k - 3) * Q + j]) * float(w[4 * j + k]);
    y[t * Q + j] = B(a * sigmoid(a));
}
__global__ void delta(const B *x, const B *a, const B *b, const float *alog, const B *dt, const B *z,
                      const float *norm, B *o, int n) {
    int h = blockIdx.x, d = threadIdx.x;
    float state[128] = {};
    __shared__ float q[128], k[128];
    for (int t = 0; t < n; ++t) {
        int j = t * Q + (h / 3) * 128 + d;
        float qi = float(x[j]), ki = float(x[j + 2048]);
        q[d] = qi * rsqrtf(blockSum(qi * qi) + 1e-6f) * 0.08838834765f;
        k[d] = ki * rsqrtf(blockSum(ki * ki) + 1e-6f);
        __syncthreads();
        float f = float(a[t * 48 + h]) + float(dt[h]);
        float decay = expf(-expf(alog[h]) * (f > 20 ? f : log1pf(expf(f))));
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 128; i++) {
            state[i] *= decay;
            dot += state[i] * k[i];
        }
        float v = float(x[t * Q + 4096 + h * 128 + d]);
        float r = (v - dot) * sigmoid(float(b[t * 48 + h])), sum = 0;
#pragma unroll
        for (int i = 0; i < 128; i++) {
            state[i] += k[i] * r;
            sum += state[i] * q[i];
        }
        sum = float(B(sum));
        float scale = rsqrtf(blockSum(sum * sum) / 128 + 1e-6f);
        int offset = t * V + h * 128 + d;
        float gate = float(z[offset]);
        o[offset] = B(sum * scale * norm[d] * gate * sigmoid(gate));
    }
}
Buf<B> recurrent(const Checkpoint &ck, const string &p, const Buf<B> &x) {
    int n = x.n / H;
    auto qkv = linear(ck, p + "in_proj_qkv", x, H, Q), z = linear(ck, p + "in_proj_z", x, H, V);
    auto a = linear(ck, p + "in_proj_a", x, H, 48), b = linear(ck, p + "in_proj_b", x, H, 48);
    auto w = read<B>(ck, p + "conv1d.weight", Q * 4), dt = read<B>(ck, p + "dt_bias", 48);
    auto al = read<float>(ck, p + "A_log", 48), norm = read<float>(ck, p + "norm.weight", 128);
    Buf<B> u(qkv.n), y(z.n);
    convolution<<<dim3(Q / 256, n), 256>>>(qkv.p, u.p, w.p, n);
    delta<<<48, 128>>>(u.p, a.p, b.p, al.p, dt.p, z.p, norm.p, y.p, n);
    return linear(ck, p + "out_proj", y, V, H);
}
__global__ void rope(B *x, const B *w, int stride) {
    int d = threadIdx.x, t = blockIdx.y;
    B *p = x + (t * gridDim.x + blockIdx.x) * stride;
    float v = float(p[d]);
    float r = rsqrtf(blockSum(v * v) / 256 + 1e-6f);
    __shared__ float u[256];
    u[d] = float(B(v * r * (1 + float(w[d]))));
    __syncthreads();
    float a = u[d];
    if (d < 64) {
        float angle = t * powf(1e7f, -float(d % 32) / 32);
        a = a * cosf(angle) + (d < 32 ? -1 : 1) * u[d ^ 32] * sinf(angle);
    }
    p[d] = B(a);
}
__global__ void causal(const B *q, const B *k, const B *v, B *y) {
    extern __shared__ float s[];
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    q += (t * 24 + h) * 512;
    k += h / 6 * 256;
    v += h / 6 * 256;
    float m = -INFINITY;
    for (int j = d; j <= t; j += 256) {
        float a = 0;
        for (int i = 0; i < 256; i++)
            a += float(q[i]) * float(k[j * 1024 + i]);
        s[j] = a * .0625f;
        m = fmaxf(m, s[j]);
    }
    m = blockMax256(m);
    float den = 0;
    for (int j = d; j <= t; j += 256) {
        s[j] = expf(s[j] - m);
        den += s[j];
    }
    den = blockSum(den);
    float out = 0;
    for (int j = 0; j <= t; ++j)
        out += s[j] * float(v[j * 1024 + d]);
    y[(t * 24 + h) * 256 + d] = B(float(B(out / den)) * sigmoid(float(q[256 + d])));
}
Buf<B> full(const Checkpoint &ck, const string &p, const Buf<B> &x) {
    int n = x.n / H;
    auto q = linear(ck, p + "q_proj", x, H, V * 2), k = linear(ck, p + "k_proj", x, H, 1024),
         v = linear(ck, p + "v_proj", x, H, 1024);
    auto qw = read<B>(ck, p + "q_norm.weight", 256), kw = read<B>(ck, p + "k_norm.weight", 256);
    rope<<<dim3(24, n), 256>>>(q.p, qw.p, 512);
    rope<<<dim3(4, n), 256>>>(k.p, kw.p, 256);
    Buf<B> output(size_t(n) * V);
    causal<<<dim3(n, 24), 256, n * sizeof(float)>>>(q.p, k.p, v.p, output.p);
    return linear(ck, p + "o_proj", output, V, H);
}
} // namespace
vector<float> encode(const fs::path &dir, const string &prompt) {
    QwenTokenizer tok(dir.string());
    // Qwen3.5 chat prefix used to train the MAGI-2 text adapter.
    const string prefix = "<|im_start|>user\n"
                          "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
                          "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
                          "请结合参考素材理解后面的 User Prompt。\n\nUser Prompt:";
    auto ids = tok.encode(prefix);
    auto append = [&](const string &s) {
        auto v = tok.encode(s);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    append("\n");
    size_t start = ids.size();
    append(prompt);
    append("<|im_end|>\n");
    require(!prompt.empty() && ids.size() <= 8192, "empty or long prompt");
    Checkpoint ck;
    ck.index(dir);
    string root = "model.language_model.";
    auto &embed = ck.at(root + "embed_tokens.weight");
    embed.check("BF16", size_t(248320) * H);
    vector<B> x(ids.size() * H);
    for (size_t j = 0; j < ids.size(); j++) {
        require(ids[j] >= 0 && ids[j] < 248320, "invalid text token");
        memcpy(x.data() + j * H, embed.data + size_t(ids[j]) * 2 * H, 2 * H);
    }
    Buf<B> h(x);
    for (int i = 0; i < 62; i++) {
        string p = root + "layers." + std::to_string(i) + ".";
        auto a = normalized(ck, p + "input_layernorm", h);
        add(h, (i % 4 == 3) ? full(ck, p + "self_attn.", a) : recurrent(ck, p + "linear_attn.", a));
        a = normalized(ck, p + "post_attention_layernorm", h);
        auto g = linear(ck, p + "mlp.gate_proj", a, H, 17408), u = linear(ck, p + "mlp.up_proj", a, H, 17408);
        ffn<<<grid(g.n), 256>>>(g.p, u.p, g.n);
        add(h, linear(ck, p + "mlp.down_proj", g, 17408, H));
        // No layer reuse during text encoding.
        for (auto it = ck.table.lower_bound(p); it != ck.table.end() && it->first.compare(0, p.size(), p) == 0;
             ++it)
            it->second.releasePages();
    }
    auto suffix = convert<float>(h.p + start * H, h.n - start * H).host();
    for (float v : suffix)
        require(std::isfinite(v), "nonfinite text feature");
    return suffix;
}
} // namespace fastllm::magi2
