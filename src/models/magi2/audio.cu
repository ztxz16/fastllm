#include "device.cuh"

namespace fastllm::magi2 {
namespace {
using F = Buf<float>;
__global__ void denorm(float *x, const float *avg, const float *sd, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] = x[i] * sd[i % 64] + avg[i % 64];
}
__global__ void layerNorm(const float *x, float *y, const float *gamma, const float *beta) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float a = x[i];
    a -= blockSum(a) / 64;
    y[i] = a * rsqrtf(blockSum(a * a) / 64 + 1e-5f) * gamma[threadIdx.x] + beta[threadIdx.x];
}
__global__ void rotate(float *x, const float *freq) {
    int d = threadIdx.x % 16, i = blockIdx.x * 192 + threadIdx.x / 16 * 32 + d;
    float s, c;
    sincosf(freq[d] * blockIdx.x, &s, &c);
    float a = x[i], b = x[i + 16];
    x[i] = a * c - b * s;
    x[i + 16] = b * c + a * s;
}
// One warp per head. Online softmax avoids a quadratic attention buffer.
__global__ void earAttention(const float *qkv, float *out, int n) {
    int t = blockIdx.x / 2, d = blockIdx.x % 2 * 32 + threadIdx.x;
    float q = qkv[t * 192 + d], v = 0, den = 0, m = -INFINITY;
    for (int i = 0; i < n; ++i) {
        float logit = warpSum(q * qkv[i * 192 + 64 + d]) * rsqrtf(32.f);
        float next = fmaxf(m, logit), a = expf(m - next), b = expf(logit - next);
        den = den * a + b;
        v = v * a + b * qkv[i * 192 + 128 + d];
        m = next;
    }
    out[t * 64 + d] = v / den;
}
__global__ void plusBias(float *x, const float *b, int c, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] += b[i % c];
}
__global__ void gated(const float *gu, float *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        int j = i / 256 * 512 + i % 256;
        float g = gu[j + 256];
        out[i] = gu[j] * g * sigmoid(g);
    }
}
void transform(const Checkpoint &ck, F &x, int n) {
    auto avg = read<float>(ck, "mean", 64), sd = read<float>(ck, "std", 64);
    denorm<<<grid(x.n), 256>>>(x.p, avg.p, sd.p, x.n);
    auto freq = read<float>(ck, "transformers.rotary_pos_emb.inv_freq", 16);
    for (int j = 0; j < 2; ++j) {
        string p = "transformers.layers." + std::to_string(j) + ".";
        auto norm = [&](string key) {
            auto gamma = read<float>(ck, p + key + ".gamma", 64), beta = read<float>(ck, p + key + ".beta", 64);
            F out(x.n);
            layerNorm<<<n, 64>>>(x.p, out.p, gamma.p, beta.p);
            return out;
        };
        auto linear = [&](string key, const F &src, int c, int d) {
            auto w = read<float>(ck, p + key + ".weight", c * d);
            F y(n * d);
            mm(src.p, w.p, y.p, n, c, d);
            if (ck.has(p + key + ".bias")) {
                auto b = read<float>(ck, p + key + ".bias", d);
                plusBias<<<grid(y.n), 256>>>(y.p, b.p, d, y.n);
            }
            return y;
        };
        auto qkv = linear("self_attn.to_qkv", norm("pre_norm"), 64, 192);
        rotate<<<n, 64>>>(qkv.p, freq.p);
        F attn(x.n);
        earAttention<<<n * 2, 32>>>(qkv.p, attn.p, n);
        add(x, linear("self_attn.to_out", attn, 64, 64));
        auto gu = linear("ff.ff.0.proj", norm("ff_norm"), 64, 512);
        F mid(n * 256);
        gated<<<grid(mid.n), 256>>>(gu.p, mid.p, mid.n);
        add(x, linear("ff.ff.2", mid, 256, 64));
    }
}
__global__ void snakeBeta(const float *x, float *y, const float *a, const float *b, int c, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = sinf(x[i] * expf(a[i % c]));
        y[i] = x[i] + v * v / (expf(b[i % c]) + 1e-9f);
    }
}
__global__ void filters1d(const float *v, const float *g, float *w, int rows, int cols, int kernel, bool up) {
    int r = blockIdx.x;
    float sum = 0;
    v += r * cols * kernel;
    for (int i = threadIdx.x; i < cols * kernel; i += 256)
        sum += v[i] * v[i];
    float scale = g[r] * rsqrtf(blockSum(sum));
    for (int i = threadIdx.x; i < cols * kernel; i += 256) {
        int j = (i % kernel) * cols + i / kernel;
        w[up ? j * rows + r : r * cols * kernel + j] = v[i] * scale;
    }
}
__global__ void patches1d(const float *x, float *dst, int c, int k, int dilation, int start, int rows, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int t = start + i / (c * k) + (i / c % k - k / 2) * dilation;
    dst[i] = t >= 0 && t < rows ? x[t * c + i % c] : 0;
}
__global__ void overlap(const float *x, float *y, int c, int stride, int n, int rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int t = i / c + stride / 2, j = t / stride, col = t % stride;
    float a = j < rows ? x[(j * 2 * stride + col) * c + i % c] : 0;
    if (j)
        a += x[((2 * j - 1) * stride + col) * c + i % c];
    y[i] = a;
}
struct Signal {
    int t, c;
    F x;
};
struct Oobleck {
    const Checkpoint &ck;
    Signal snake(const Signal &s, const string &p) const {
        F y(s.x.n);
        auto a = read<float>(ck, p + ".alpha", s.c), b = read<float>(ck, p + ".beta", s.c);
        snakeBeta<<<grid(y.n), 256>>>(s.x.p, y.p, a.p, b.p, s.c, y.n);
        return {s.t, s.c, y};
    }
    Signal conv(const Signal &s, const string &p, int dilation = 1, int stride = 1) const {
        auto &shape = ck.at(p + ".weight_v").shape;
        int r = shape[0], c = shape[1], k = shape[2], d = stride > 1 ? c : r;
        require((stride > 1 ? r : c) == s.c && (stride == 1 || k == stride * 2), "audio conv dimensions");
        F w(r * c * k), y(s.t * stride * d);
        {
            auto v = read<float>(ck, p + ".weight_v", w.n), g = read<float>(ck, p + ".weight_g", r);
            filters1d<<<r, 256>>>(v.p, g.p, w.p, r, c, k, stride > 1);
        }
        if (stride > 1) {
            F z(s.t * k * d);
            mm(s.x.p, w.p, z.p, s.t, s.c, k * d);
            overlap<<<grid(y.n), 256>>>(z.p, y.p, d, stride, y.n, s.t);
        } else if (k == 1)
            mm(s.x.p, w.p, y.p, s.t, c, d);
        else {
            int batch = std::min(s.t, 8192);
            F col(batch * k * c);
            for (int start = 0; start < s.t; start += batch) {
                int m = std::min(s.t - start, batch);
                patches1d<<<grid(m * c * k), 256>>>(s.x.p, col.p, c, k, dilation, start, s.t, m * c * k);
                mm(col.p, w.p, y.p + start * d, m, k * c, d);
            }
        }
        if (ck.has(p + ".bias")) {
            auto b = read<float>(ck, p + ".bias", d);
            plusBias<<<grid(y.n), 256>>>(y.p, b.p, d, y.n);
        }
        return {s.t * stride, d, y};
    }
    Signal forward(Signal x) const {
        string root = "decoder.layers.";
        x = conv(x, root + "0");
        int step[] = {8, 4, 4, 4, 2};
        for (int i = 0; i < 5; i++) {
            string p = root + std::to_string(i + 1) + ".layers.";
            x = conv(snake(x, p + "0"), p + "1", 1, step[i]);
            for (int j = 0, d = 1; j < 3; ++j, d *= 3) {
                string sub = p + std::to_string(j + 2) + ".layers.";
                auto z = conv(snake(x, sub + "0"), sub + "1", d);
                z = conv(snake(z, sub + "2"), sub + "3");
                add(x.x, z.x);
            }
        }
        return conv(snake(x, root + "6"), root + "7");
    }
};
} // namespace
vector<float> decodeAudio(const fs::path &root, const Layout &l, const vector<float> &latent) {
    require(latent.size() == size_t(l.audio) * 64, "invalid audio latents");
    auto ck = loadVae(root, false);
    F x(latent);
    transform(ck, x, l.audio);
    auto signal = Oobleck{ck}.forward({l.audio, 64, x});
    require(signal.c == 2 && signal.t == l.audio * 1024, "audio output geometry");
    auto samples = signal.x.host();
    for (float v : samples)
        require(std::isfinite(v), "non-finite audio");
    return samples;
}
} // namespace fastllm::magi2
