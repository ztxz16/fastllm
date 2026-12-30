#include "device.cuh"
#include "latent.h"

namespace fastllm::magi2 {
namespace {

struct Vol {
    int t, h, w, c;
    Buf<B> a;
};
__global__ void normAct(const B *x, B *y, int channels, int mode) {
    size_t begin = size_t(blockIdx.x) * channels;
    float sum = 0;
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        float v = float(x[begin + i]);
        sum += v * v;
    }
    float r = rsqrtf(blockSum(sum) / channels + (mode ? 1e-8f : 1e-6f));
    for (int i = threadIdx.x; i < channels; i += blockDim.x) {
        float v = float(B(float(x[begin + i]) * r));
        y[begin + i] = B(mode == 1 ? v * sigmoid(v) : mode == 2 ? fmaxf(0, v) : v);
    }
}
Vol activated(const Vol &v, int mode = 1) {
    Vol z{v.t, v.h, v.w, v.c, Buf<B>(v.a.n)};
    normAct<<<v.t * v.h * v.w, 128>>>(v.a.p, z.a.p, v.c, mode);
    return z;
}
__global__ void packFilter(const float *w, B *dst, int channels, int kernel, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = B(w[(i / (channels * kernel) * channels + i % channels) * kernel + (i / channels) % kernel]);
}
// Gather a bounded slab of NDHWC patches. Fuse nearest upsampling with the
// gather and read interleaved time channels directly after temporal conv.
__global__ void gather(const B *src, B *dst, int T, int H, int W, int C, int kt, int k, int scale, int split,
                       int trim, int start, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int p = i / C;
    int dx = p % k - k / 2;
    p /= k;
    int dy = p % k - k / 2;
    p /= k;
    int dt = p % kt - kt / 2;
    p = p / kt + start;
    int x = p % (W * scale) + dx;
    p /= W * scale;
    int y = p % (H * scale) + dy;
    p /= H * scale;
    int f = min(T * split - 1, max(0, p + trim + dt));
    B v = B(0.f);
    if (x >= 0 && x < W * scale && y >= 0 && y < H * scale) {
        size_t offset = (size_t(f / split) * H + y / scale) * W + x / scale;
        v = src[(offset * split + f % split) * C + i % C];
    }
    dst[i] = v;
}
__global__ void biasAdd(B *dst, const B *b, int c, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n)
        dst[i] = B(float(dst[i]) + float(b[i % c]));
}
struct Filter {
    int in, out, kt, k;
    Buf<B> w, b;
    Filter(const Checkpoint &ck, const string &key) {
        auto &t = ck.at(key + ".weight");
        auto &s = t.shape;
        require((s.size() == 4 || s.size() == 5) && s.back() == s[s.size() - 2], "bad video filter " + key);
        in = s[1];
        out = s[0];
        kt = s.size() == 5 ? s[2] : 1;
        k = s.back();
        require(in <= 512 && out <= 1024 && (kt == 1 || kt == 3) && (k == 1 || k == 3),
                "unsupported video filter");
        int n = in * out * kt * k * k;
        auto raw = read<float>(ck, key + ".weight", n);
        w = Buf<B>(n);
        packFilter<<<grid(n), 256>>>(raw.p, w.p, in, kt * k * k, n);
        b = convert<B>(read<float>(ck, key + ".bias", out).p, out);
    }
    Vol operator()(const Vol &v, int scale = 1, int split = 1, int trim = 0) const {
        require(v.c == in * split, "video channel mismatch");
        int t = v.t * split - trim, h = v.h * scale, width = v.w * scale;
        int rows = t * h * width, dim = kt * k * k * in;
        Vol z{t, h, width, out, Buf<B>(size_t(rows) * out)};
        if (dim == in && split == 1 && scale == 1)
            mm(v.a.p, w.p, z.a.p, rows, in, out);
        else {
            int chunk = std::min(rows, 8192);
            Buf<B> col(size_t(chunk) * dim);
            for (int j = 0; j < rows; j += chunk) {
                int m = std::min(rows - j, chunk);
                gather<<<grid(m * dim), 256>>>(v.a.p, col.p, v.t, v.h, v.w, in, kt, k, scale, split, trim, j,
                                               m * dim);
                mm(col.p, w.p, z.a.p + size_t(j) * out, m, dim, out);
            }
        }
        biasAdd<<<grid(z.a.n), 256>>>(z.a.p, b.p, out, z.a.n);
        return z;
    }
};
struct Turbo {
    std::map<string, Filter> filters;
    explicit Turbo(const fs::path &root) {
        Checkpoint ck;
        ck.load(root / "turbo_vae/model.safetensors");
        for (auto &[key, t] : ck.table) {
            if (key.size() > 7 && key.substr(key.size() - 7) == ".weight") {
                string name = key.substr(0, key.size() - 7);
                filters.try_emplace(name, ck, name);
            }
        }
    }
    Vol res(const Vol &x, const string &p, bool relu = false) const {
        auto a = filters.at(p + "conv1.conv")(activated(x, relu ? 2 : 1));
        auto b = filters.at(p + "conv2.conv")(activated(a));
        if (x.c == b.c)
            add(b.a, x.a);
        else
            add(b.a, filters.at(p + "conv_shortcut.conv")(activated(x, 0)).a);
        return b;
    }
    Vol decode(Vol x, bool first) const {
        x = filters.at("decoder.conv_in.conv")(x);
        for (int j = 0; j < 3; ++j)
            x = res(x, "decoder.mid_block.resnets." + std::to_string(j) + ".");
        for (int i = 0; i < 4; ++i) {
            string p = "decoder.up_blocks." + std::to_string(i) + ".", up = p + "upsamplers.0.";
            if (i)
                x = res(x, p + "conv_in.");
            if (i < 2)
                x = filters.at(up + "time_conv.conv")(x);
            if (i < 3)
                x = filters.at(up + "resample.1")(x, 2, i < 2 ? 2 : 1, i < 2 && first);
            for (int j = 0; j < (i ? 2 : 3); ++j)
                x = res(x, p + "resnets." + std::to_string(j) + ".", i < 3);
        }
        return filters.at("decoder.conv_out.conv")(activated(x));
    }
};
__global__ void unpatch(const B *x, U *y, int h, int w, int start, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int j = i / 3, u = j % (w * 2), v = j / (w * 2) % (h * 2), t = j / (w * h * 4) + start;
    int channel = (i % 3) * 4 + u % 2 * 2 + v % 2;
    float z = float(x[((t * h + v / 2) * w + u / 2) * 12 + channel]);
    y[i] = U(fminf(255.f, fmaxf(0.f, (z + 1.f) * 127.5f)));
}
} // namespace
vector<U> decodeVideo(const fs::path &root, const Layout &l, const vector<float> &latent) {
    size_t frame = size_t(l.width) * l.height * 48, pixels = frame * 16;
    require(latent.size() == size_t(l.frames) * frame, "invalid video latents");
    Turbo model(root);
    vector<U> rgb(pixels * l.outputFrames());
    int done = 0;
    for (int s = 0; s < l.frames; s += 7) {
        // Decode seven new frames with one latent of context on either side.
        int left = s > 0, count = 7 + left + (s + 7 < l.frames);
        vector<B> input(frame * count);
        for (size_t i = 0; i < input.size(); i++) {
            int t = std::min(l.frames - 1, s - left + int(i / frame));
            float value = latent[t * frame + i % frame];
            require(std::isfinite(value), "non-finite video latents");
            input[i] = B(float(B(value)) * stats[48 + i % 48] + stats[i % 48]);
        }
        auto y = model.decode({count, l.height, l.width, 48, Buf<B>(input)}, !s);
        int take = std::min(s ? 28 : 25, l.outputFrames() - l.tail - done);
        require(y.c == 12 && y.h == l.height * 8 && y.w == l.width * 8 && y.t >= take + 4 * left,
                "video output geometry");
        Buf<U> chunk(pixels * take);
        unpatch<<<grid(chunk.n), 256>>>(y.a.p, chunk.p, y.h, y.w, 4 * left, int(chunk.n));
        GPU(cudaMemcpy(rgb.data() + pixels * done, chunk.p, chunk.n, cudaMemcpyDeviceToHost));
        done += take;
    }
    require(done + l.tail == l.outputFrames(), "wrong frame count");
    if (l.tail)
        std::copy_n(rgb.data() + pixels * (done - 1), pixels, rgb.data() + pixels * done);
    return rgb;
}
} // namespace fastllm::magi2
