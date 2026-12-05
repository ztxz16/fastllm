#include "../../src/devices/cuda/moe/fastllm-block16-experts.cuh"
#if CUDART_VERSION < 12080 || defined(CUDA_NO_TENSOR_CORE)
int main() { return 77; }
#else
#include <cuda_fp8.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

using namespace fastllm::cuda::block16;
static void check(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}
template <class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T> &v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};
static float halfRound(float x) { return __half2float(__float2half_rn(x)); }
static constexpr float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static float roundFp4(float x) {
    int best = 0;
    for (int i = 1; i < 8; ++i) {
        float a = fabsf(fabsf(x) - fp4[i]), b = fabsf(fabsf(x) - fp4[best]);
        if (a < b || (a == b && !(i & 1)))
            best = i;
    }
    return std::copysign(fp4[best], x);
}
static void quantizeRef(std::vector<float> &row, Arithmetic math) {
    float peak = 0;
    for (float v : row)
        peak = std::max(peak, fabsf(v));
    if (!peak)
        return;
    const float outer = peak / (math == Arithmetic::W4A8 ? 448.f : 1536.f);
    const float inv = 1.f / outer;
    if (math == Arithmetic::W4A8) {
        for (float &v : row)
            v = float(__nv_fp8_e4m3(v * inv)) * outer;
        return;
    }
    for (size_t g = 0; g < row.size(); g += 16) {
        float m = 0;
        for (int j = 0; j < 16; ++j)
            m = std::max(m, fabsf(row[g + j]));
        float scale = float(__nv_fp8_e4m3(m * inv / 6.f));
        for (int j = 0; j < 16; ++j)
            row[g + j] = scale ? roundFp4(row[g + j] * (inv / scale)) * scale * outer : 0.f;
    }
}
struct Matrix {
    int n, k;
    std::vector<float> decoded;
    Buffer<unsigned> q;
    Buffer<unsigned char> s;
    Buffer<float> global;
    Matrix(int e, int n, int k)
        : n(n), k(k), decoded(size_t(e) * n * k), q(decoded.size() / 8), s(decoded.size() / 16), global(e) {
        std::vector<unsigned> words(decoded.size() / 8);
        std::vector<unsigned char> scales(decoded.size() / 16);
        std::vector<float> globals(e);
        for (int z = 0; z < e; ++z) {
            float outer = .0101f * (1 + z % 4 * .25f);
            globals[z] = outer * 128;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < k; ++j) {
                    int g = j / 16, col = i % 64, row = j % 16;
                    int sb = (32 + ((g * 13 + i * 7 + z) % 54));
                    __nv_fp8_e4m3 scale;
                    scale.__x = sb;
                    unsigned hash = unsigned(z * n * k + i * k + j) * 2246822519u;
                    hash ^= hash >> 13;
                    unsigned v = hash & 15;
                    decoded[(z * n + i) * k + j] = outer * float(scale) * fp4[v & 7] * (v & 8 ? -1 : 1);
                    size_t base = size_t(z) * n * k / 8 + (g * (n / 64) + i / 64) * 128;
                    int word = 4 * (4 * (col % 8) + (row % 8) / 2) + col / 16;
                    int nibble = 2 * (col % 16 / 8) + row / 8 + (row % 2) * 4;
                    words[base + word] |= v << (nibble * 4);
                    int flat = g * n + i, t = (flat % 8) * 8 + (flat % 64) / 8;
                    int index = (flat & ~63) + (t & ~3) + 2 * (t & 1) + (t % 4) / 2;
                    scales[size_t(z) * n * k / 16 + index] = sb + 120;
                }
        }
        q.put(words);
        s.put(scales);
        global.put(globals);
    }
    Projection view() { return {q.p, s.p, global.p}; }
    float dot(int e, int out, const std::vector<float> &x) const {
        double sum = 0;
        for (int j = 0; j < k; ++j)
            sum += double(decoded[(e * n + out) * k + j]) * x[j];
        return float(sum);
    }
};
static void verify(Arithmetic m, bool f32, int e = 7) {
    const int h = 256, i = 320, rows = 17, top = 3, rs = rows * top;
    Matrix gate(e, 2 * i, h), down(e, h, i);
    Buffer<float> input(rows * h), output(rows * h), scores(rs);
    Buffer<half> gateOut(rs * std::max(h, 2 * i)), inputHalf(rows * h), outputHalf(rows * h);
    Buffer<unsigned char> quant(workspaceBytes(rows, top, h, i));
    Buffer<int> ids(rs), sorted(rs * 8), experts(rs), padded(1);
    Operation op{gate.view(),
                 down.view(),
                 {sorted.p, experts.p, padded.p, scores.p, rows, top, e},
                 ids.p,
                 f32 ? (void *)input.p : (void *)inputHalf.p,
                 gateOut.p,
                 quant.p,
                 f32 ? (void *)output.p : (void *)outputHalf.p,
                 h,
                 i,
                 f32,
                 1.3f};
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    execute(op, m);
    check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int run = 0; run < 2; ++run) {
        std::vector<int> ix(rs);
        std::vector<float> x(rows * h), sf(rs), expected(rows * h), got(rows * h);
        std::vector<half> xh(rows * h);
        for (int j = 0; j < rs; ++j) {
            ix[j] = (run + (j / top) % 3 + 2 * (j % top)) % e;
            if (e > 256) ix[j] = j % 7 == 0 ? 256 : (ix[j] + 37 * j) % e;
            if (run && j % 11 == 0)
                ix[j] = j % 2 ? -1 : e;
            sf[j] = .22f + .015f * (j % top);
        }
        for (int j = 0; j < rows * h; ++j) {
            x[j] = j < h ? 0.f : (.13f + .0041f * (j / h)) * std::sin(j * .01437f + run);
            xh[j] = f32 ? __float2half_rz(x[j]) : __float2half_rn(x[j]);
        }
        ids.put(ix);
        scores.put(sf);
        input.put(x);
        inputHalf.put(xh);
        check(cudaGraphLaunch(exec, cudaStreamPerThread));
        check(cudaStreamSynchronize(cudaStreamPerThread));
        if (f32)
            check(cudaMemcpy(got.data(), output.p, got.size() * 4, cudaMemcpyDeviceToHost));
        else {
            std::vector<half> a(got.size());
            check(cudaMemcpy(a.data(), outputHalf.p, a.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < a.size(); ++j)
                got[j] = __half2float(a[j]);
        }
        for (int r = 0; r < rows; ++r) {
            std::vector<float> a(h);
            for (int k = 0; k < h; ++k)
                a[k] = __half2float(xh[r * h + k]);
            quantizeRef(a, m);
            for (int t = 0; t < top; ++t) {
                int ex = ix[r * top + t];
                if (unsigned(ex) >= unsigned(e))
                    continue;
                std::vector<float> mid(i);
                for (int j = 0; j < i; ++j) {
                    float g = std::min(halfRound(gate.dot(ex, j, a)), op.limit);
                    float u = std::clamp(halfRound(gate.dot(ex, j + i, a)), -op.limit, op.limit);
                    mid[j] = halfRound(g / (1.f + expf(-g)) * u);
                }
                quantizeRef(mid, m);
                for (int j = 0; j < h; ++j)
                    expected[r * h + j] += halfRound(down.dot(ex, j, mid) * sf[r * top + t]);
            }
        }
        double norm = 0, error = 0;
        for (size_t j = 0; j < got.size(); ++j) {
            double v = f32 ? expected[j] : halfRound(expected[j]);
            norm += v * v;
            error += (got[j] - v) * (got[j] - v);
        }
        double l2 = std::sqrt(error / norm);
        std::printf("A%d FP%d replay=%d matched-activation L2=%.8g\n", m == Arithmetic::W4A8 ? 8 : 4,
                    f32 ? 32 : 16, run, l2);
        if (!std::isfinite(l2) || l2 > .003)
            throw std::runtime_error("block16 grouped projection disagrees with reference");
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
}
int main() {
    if (!supported())
        return 77;
    for (auto math : {Arithmetic::W4A4, Arithmetic::W4A8})
        for (bool f : {false, true})
            verify(math, f);
    verify(Arithmetic::W4A8, true, 257);
}
#endif
