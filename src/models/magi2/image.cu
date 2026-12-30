#include "device.cuh"
#include "latent.h"

namespace fastllm::magi2 {
namespace {
// Wan causal encoder, specialized to the first frame. Earlier frames are
// zero, so only the last time slice of each causal filter participates.
struct Map {
    int h, w, c;
    Buf<float> x;
};
__global__ void normalizeImage(const float *x, const float *w, float *y, int c, bool act) {
    int offset = blockIdx.x * c;
    float ss = 0;
    for (int i = threadIdx.x; i < c; i += 256) {
        float a = x[offset + i];
        ss += a * a;
    }
    float r = sqrtf(float(c)) / fmaxf(1e-12f, sqrtf(blockSum(ss)));
    for (int i = threadIdx.x; i < c; i += 256) {
        float a = x[offset + i] * r * w[i];
        y[offset + i] = act ? a * sigmoid(a) : a;
    }
}
__global__ void lastSlice(const float *x, float *y, int c, int k, int kt, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        y[i] = x[(((i / (c * k * k)) * c + i % c) * kt + kt - 1) * k * k + i / c % (k * k)];
}
__global__ void im2col(const float *x, float *y, int h, int w, int c, int stride, int start, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int pixel = start + i / (c * 9), dx = i / c % 3, dy = i / (3 * c) % 3;
    int u = (pixel % (w / stride)) * stride + dx - (stride == 1);
    int v = (pixel / (w / stride)) * stride + dy - (stride == 1);
    y[i] = u >= 0 && u < w && v >= 0 && v < h ? x[(v * w + u) * c + i % c] : 0;
}
__global__ void addBias(float *x, const float *b, int c, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] += b[i % c];
}
__global__ void shortcut(float *x, const float *src, int width, int in, int out, int time, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int group = in * 4 * time / out, u = i / out % width, v = i / out / width;
    float a = 0;
    for (int j = 0; j < group; ++j) {
        int d = i % out * group + j;
        if (d / 4 % time == time - 1)
            a += src[((v * 2 + d / 2 % 2) * 2 * width + u * 2 + d % 2) * in + d / (4 * time)];
    }
    x[i] += a / group;
}
__global__ void softmax(float *x, int n, int c) {
    x += size_t(blockIdx.x) * n;
    float a = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256)
        a = fmaxf(a, x[i]);
    __shared__ float scratch[256];
    scratch[threadIdx.x] = a;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (threadIdx.x < k)
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + k]);
        __syncthreads();
    }
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += 256)
        sum += x[i] = expf((x[i] - scratch[0]) * rsqrtf(float(c)));
    float den = blockSum(sum);
    for (int i = threadIdx.x; i < n; i += 256)
        x[i] /= den;
}
struct Wan {
    Checkpoint ck;
    Map norm(const Map &m, string key, bool act = true) const {
        auto gamma = read<float>(ck, key + ".gamma", m.c);
        Buf<float> y(m.x.n);
        normalizeImage<<<m.h * m.w, 256>>>(m.x.p, gamma.p, y.p, m.c, act);
        return {m.h, m.w, m.c, y};
    }
    Map conv(const Map &m, string key, int stride = 1) const {
        auto &s = ck.at(key + ".weight").shape;
        int d = s[0], c = s[1], kt = s.size() == 5 ? s[2] : 1, k = s.back();
        require(c == m.c && (k == 3 || k == 1), "Wan image convolution shape");
        int h = m.h / stride, w = m.w / stride, rows = h * w, dim = k * k * c;
        Buf<float> filt(d * dim), y(rows * d);
        {
            auto raw = read<float>(ck, key + ".weight", kt * filt.n);
            lastSlice<<<grid(filt.n), 256>>>(raw.p, filt.p, c, k, kt, filt.n);
        }
        if (k == 1)
            mm(m.x.p, filt.p, y.p, rows, c, d);
        else {
            int batch = std::min(rows, 8192);
            Buf<float> col(batch * dim);
            for (int start = 0; start < rows; start += batch) {
                int count = std::min(rows - start, batch);
                im2col<<<grid(count * dim), 256>>>(m.x.p, col.p, m.h, m.w, c, stride, start, count * dim);
                mm(col.p, filt.p, y.p + start * d, count, dim, d);
            }
        }
        auto b = read<float>(ck, key + ".bias", d);
        addBias<<<grid(y.n), 256>>>(y.p, b.p, d, y.n);
        return {h, w, d, y};
    }
    Map residual(const Map &m, string p) const {
        auto a = conv(norm(m, p + ".residual.0"), p + ".residual.2");
        auto y = conv(norm(a, p + ".residual.3"), p + ".residual.6");
        if (m.c == y.c)
            add(y.x, m.x);
        else
            add(y.x, conv(m, p + ".shortcut").x);
        return y;
    }
    Map middle(const Map &m) const {
        string k = "encoder.middle.1.";
        auto a = conv(norm(m, k + "norm", false), k + "to_qkv");
        int c = m.c, n = m.h * m.w;
        Buf<float> score(size_t(n) * n);
        float alpha = 1, beta = 0;
        blas(cublasSgemm(handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, n, c, &alpha, a.x.p + c, 3 * c, a.x.p, 3 * c,
                         &beta, score.p, n));
        softmax<<<n, 256>>>(score.p, n, c);
        Map v{m.h, m.w, c, Buf<float>(n * c)};
        float one = 1, zero = 0;
        blas(cublasSgemm(handle(), CUBLAS_OP_N, CUBLAS_OP_N, c, n, n, &one, a.x.p + 2 * c, 3 * c, score.p, n,
                         &zero, v.x.p, c));
        auto y = conv(v, k + "proj");
        add(y.x, m.x);
        return y;
    }
    Map forward(Map m) const {
        m = conv(m, "encoder.conv1");
        for (int i = 0; i < 4; i++) {
            string p = "encoder.downsamples." + std::to_string(i) + ".downsamples.";
            auto skip = m;
            m = residual(m, p + "0");
            m = residual(m, p + "1");
            if (i < 3) {
                m = conv(m, p + "2.resample.1", 2);
                shortcut<<<grid(m.x.n), 256>>>(m.x.p, skip.x.p, m.w, skip.c, m.c, i ? 2 : 1, m.x.n);
            } else
                add(m.x, skip.x);
        }
        m = residual(middle(residual(m, "encoder.middle.0")), "encoder.middle.2");
        return conv(conv(norm(m, "encoder.head.0"), "encoder.head.2"), "conv1");
    }
};
} // namespace
vector<float> encodeImage(const fs::path &root, const Layout &l, const vector<U> &pixels) {
    int h = l.height * 8, w = l.width * 8;
    require(pixels.size() == size_t(h) * w * 12, "incorrect first frame size");
    vector<float> patches(pixels.size());
    for (int i = 0; i < h * 2; i++)
        for (int j = 0; j < w * 2; j++)
            for (int c = 0; c < 3; c++) {
                int a = ((i / 2) * w + j / 2) * 12 + c * 4 + j % 2 * 2 + i % 2;
                patches[a] = float(B(2.f * (pixels[(i * w * 2 + j) * 3 + c] / 255.f) - 1.f));
            }
    auto z = Wan{loadVae(root, true)}.forward({h, w, 12, Buf<float>(patches)});
    require(z.h == l.height && z.w == l.width && z.c == 96, "Wan first frame geometry");
    auto y = z.x.host();
    vector<float> result(y.size() / 2);
    for (size_t i = 0; i < result.size(); i++) {
        result[i] = (y[(i / 48) * 96 + i % 48] - stats[i % 48]) / stats[48 + i % 48];
        require(std::isfinite(result[i]), "non-finite first frame");
    }
    return result;
}
} // namespace fastllm::magi2
