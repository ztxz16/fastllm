#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "fastllm.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace fastllm {
void DoCudaAttention(Data &, Data &, Data &, Data &, Data &, int, float, int);
}
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace fastllm;
static void Check(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
static void C(cudaError_t e) { Check(e == cudaSuccess, cudaGetErrorString(e)); }
static void GPU(Data &d) {
    d.dataDevice = CUDA;
    d.dataDeviceIds = {0};
    d.Allocate(false);
}
static void Fill(Data &d, int seed, float scale = 1) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> r(-scale, scale);
    std::vector<half> x(d.expansionBytes / 2);
    for (auto &v : x)
        v = __float2half_rn(r(rng));
    C(cudaMemcpy(d.cudaData, x.data(), d.expansionBytes, cudaMemcpyHostToDevice));
}
template <class F> static float Time(F f, int n) {
    for (int i = 0; i < 2; ++i)
        f();
    C(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    C(cudaEventCreate(&a));
    C(cudaEventCreate(&b));
    C(cudaEventRecord(a, cudaStreamPerThread));
    for (int i = 0; i < n; ++i)
        f();
    C(cudaEventRecord(b, cudaStreamPerThread));
    C(cudaEventSynchronize(b));
    float ms;
    C(cudaEventElapsedTime(&ms, a, b));
    C(cudaEventDestroy(a));
    C(cudaEventDestroy(b));
    return ms / n;
}
static void CausalSplit(int previous, int rows, int dim = 64, int width = 129) {
    const int length = previous + rows, heads = 6, kvHeads = 2;
    Data q(FLOAT16, {heads, rows, dim}), k(FLOAT16, {kvHeads, length, dim}),
        v(FLOAT16, k.dims), ids(INT32, {rows, width});
    for (Data *p : {&q, &k, &v, &ids}) GPU(*p);
    Fill(q, 123); Fill(k, 127); Fill(v, 131);
    std::vector<int32_t> selected(size_t(rows) * width, -1);
    for (int row = 0; row < rows; ++row) {
        const int visible = previous + row + 1, count = std::min(visible, width);
        // Unique, noncontiguous positions with causal padding, like QSA selection.
        for (int j = 0; j < count; ++j)
            selected[size_t(row) * width + j] = int(int64_t(j) * visible / count);
    }
    C(cudaMemcpy(ids.cudaData, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
    Data reference(FLOAT16, q.dims), actual(FLOAT16, q.dims);
    GPU(reference); GPU(actual);
    const float scale = 1 / std::sqrt(float(dim));
    Check(FastllmCudaQwen4SparsePrefill(q, k, v, ids, reference, heads / kvHeads, scale),
          "causal sparse reference dispatch");
    Check(FastllmCudaQwen4CausalPrefill(q, k, v, ids, actual, heads / kvHeads, scale, previous, 4096),
          "causal split dispatch");
    std::vector<half> a(q.Count(0)), b(a.size());
    C(cudaMemcpy(a.data(), reference.cudaData, a.size() * 2, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(b.data(), actual.cudaData, b.size() * 2, cudaMemcpyDeviceToHost));
    float maximum = 0; double error = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = __half2float(a[i]), y = __half2float(b[i]), e = std::abs(x-y);
        maximum = std::max(maximum, e); error += double(e) * e;
        Check(std::isfinite(y) && e < .002f + .002f * std::abs(x), "causal split numerical mismatch");
    }
    Data untouched(FLOAT16, q.dims);
    Check(!FastllmCudaQwen4CausalPrefill(q, k, v, ids, untouched, heads / kvHeads,
        scale, previous + 1, 4096) && !untouched.cudaData, "inconsistent prefix accepted");
    printf("CAUSAL_SPLIT previous=%d rows=%d max=%g rmse=%g PASS\n", previous, rows,
           maximum, std::sqrt(error/a.size()));
}

static void Sparse(int rows, int kh, int group, int dim, int width, int length, int rounds,
                   bool decode = false, bool alternateDuplicateGroups = false) {
    int qh = kh * group;
    Data q(FLOAT16, {qh, rows, dim}), k(FLOAT16), v(FLOAT16), ids(INT32, {rows, width});
    GPU(q);
    GPU(ids);
    k.Expansion({kh, length + 17, dim});
    k.Resize({kh, length, dim});
    k.ToDevice(CUDA, {0}, true);
    v.Expansion({kh, length + 31, dim});
    v.Resize({kh, length, dim});
    v.ToDevice(CUDA, {0}, true);
    Fill(q, 71);
    Fill(k, 73);
    Fill(v, 79);
    std::vector<int> ix(rows * width);
    std::mt19937 rng(83);
    for (int row = 0; row < rows; ++row)
        for (int t = 0; t < width; ++t) {
            ix[row * width + t] = rng() % length;
            if (alternateDuplicateGroups) {
                const int offset = (row / 8) % 2 == 0 ? t : t / 2;
                ix[row * width + t] = (4 * row + offset) % length;
            }
            if (t % 17 == 0)
                ix[row * width + t] = -1;
            if (t % 31 == 0)
                ix[row * width + t] = length;
        }
    C(cudaMemcpy(ids.cudaData, ix.data(), ix.size() * 4, cudaMemcpyHostToDevice));
    Data a(FLOAT16, q.dims), b(FLOAT16, q.dims);
    GPU(a);
    GPU(b);
    float scale = 1 / std::sqrt(float(dim));
    auto old = [&] {
        if (decode) {
            Data ck(FLOAT16, {kh, width, dim}), cv(FLOAT16, ck.dims), mask;
            GPU(ck); GPU(cv);
            Check(FastllmCudaQwen4GatherKV(k, v, ids, ck, cv), "decode gather");
            DoCudaAttention(q, ck, cv, mask, a, group, scale, 1);
            return;
        }
        for (int start = 0; start < rows; start += 128) {
            int n = std::min(128, rows - start);
            Data pq(FLOAT16, {n * qh, 1, dim}), ck(FLOAT16, {n * kh, width, dim}),
                cv(FLOAT16, ck.dims), mask(FLOAT16, {n, 1, width}), o(FLOAT16, pq.dims);
            for (auto *p : {&pq, &ck, &cv, &mask, &o})
                GPU(*p);
            Check(FastllmCudaQwen4PrepareSparseBatch(q, k, v, ids, pq, ck, cv, mask, start, n),
                  "gather");
            DoCudaAttention(pq, ck, cv, mask, o, group, scale, 1);
            Check(FastllmCudaQwen4UnpackSparseBatch(o, a, start, n), "unpack");
        }
    };
    auto dispatch = [&](const Data &key, const Data &value, Data &out,
                        const int32_t *meta = nullptr) {
        return decode ? FastllmCudaQwen4SparseDecode(q, key, value, ids, out, group, scale, meta)
                      : FastllmCudaQwen4SparsePrefill(q, key, value, ids, out, group, scale);
    };
    if (!decode && group > 16 && FastllmCudaRuntimeArch() == 70) {
        Check(!dispatch(k, v, b), "Volta wide-group prefill must fall back");
        return;
    }
    auto now = [&] { Check(dispatch(k, v, b), "indexed sparse rejected"); };
    old();
    now();
    if (decode) {
        Data dispatched;
        Qwen4SparseAttention(q, k, v, ids, group, scale, dispatched);
        std::vector<half> direct(q.Count(0)), throughExecutor(direct.size());
        C(cudaMemcpy(direct.data(), b.cudaData, direct.size()*2, cudaMemcpyDeviceToHost));
        C(cudaMemcpy(throughExecutor.data(), dispatched.cudaData, throughExecutor.size()*2,
                     cudaMemcpyDeviceToHost));
        Check(std::memcmp(direct.data(), throughExecutor.data(), direct.size()*2) == 0,
              "decode dispatcher differs from direct kernel");
    }

    std::vector<half> av(q.Count(0)), bv(av.size());
    C(cudaMemcpy(av.data(), a.cudaData, av.size() * 2, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(bv.data(), b.cudaData, bv.size() * 2, cudaMemcpyDeviceToHost));
    double err2 = 0, ref2 = 0;
    float max = 0;
    int bad = 0;
    for (size_t i = 0; i < av.size(); ++i) {
        float x = __half2float(av[i]), y = __half2float(bv[i]), e = std::abs(x - y);
        max = std::max(max, e);
        err2 += double(e) * e;
        ref2 += double(x) * x;
        if (!std::isfinite(y) || e > 0.003f + 0.003f * std::abs(x))
            ++bad;
    }
    // Independent high-precision dot products with the framework's FP16
    // score and probability boundaries. Check every channel for smaller cases.
    // Large cases use sampled channels here and the full staged GPU result below.
    std::vector<half> hq(q.Count(0)), hk(k.expansionBytes / 2), hv(v.expansionBytes / 2);
    C(cudaMemcpy(hq.data(), q.cudaData, hq.size() * 2, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(hk.data(), k.cudaData, hk.size() * 2, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(hv.data(), v.cudaData, hv.size() * 2, cudaMemcpyDeviceToHost));
    double cpuOld2 = 0, cpuNew2 = 0, cpuRef2 = 0;
    float cpuMax = 0;
    const float hs = __half2float(__float2half_rn(scale));
    const bool fullCpuReference = av.size() <= 65536;
    const int samples = fullCpuReference ? rows * qh : 32;
    const int channels = fullCpuReference ? dim : 1;
    for (int sample = 0; sample < samples; ++sample) {
        const int row = fullCpuReference ? sample % rows : (sample * 97 + 3) % rows;
        const int head = fullCpuReference ? sample / rows : (sample * 11 + 1) % qh;
        const int firstChannel = fullCpuReference ? 0 : (sample * 17 + 5) % dim;
        std::vector<float> scores(width), p(width);
        float maximum = -INFINITY;
        for (int t = 0; t < width; ++t) {
            int token = ix[row * width + t];
            double dot = 0;
            if (token >= 0 && token < length)
                for (int c = 0; c < dim; ++c)
                    dot += double(__half2float(hq[(head * rows + row) * dim + c])) *
                           __half2float(hk[(head / group) * k.strides[0] + token * dim + c]);
            scores[t] = token >= 0 && token < length
                            ? __half2float(__float2half_rn(float(dot * hs)))
                            : (decode ? 0.f : -10000.f);
            maximum = std::max(maximum, scores[t]);
        }
        double denominator = 0;
        for (int t = 0; t < width; ++t) {
            p[t] = expf(scores[t] - maximum);
            denominator += p[t];
        }
        std::vector<double> expected(channels, 0.0);
        for (int t = 0; t < width; ++t) {
            int token = ix[row * width + t];
            if (token < 0 || token >= length) continue;
            const double probability = __half2float(__float2half_rn(float(p[t] / denominator)));
            const half *values = hv.data() + (head / group) * v.strides[0] + token * dim + firstChannel;
            for (int c = 0; c < channels; ++c)
                expected[c] += probability * __half2float(values[c]);
        }
        for (int c = 0; c < channels; ++c) {
            const float reference = __half2float(__float2half_rn(float(expected[c])));
            const size_t i = (head * rows + row) * dim + firstChannel + c;
            const float oldError = std::abs(__half2float(av[i]) - reference);
            const float newError = std::abs(__half2float(bv[i]) - reference);
            cpuOld2 += double(oldError) * oldError;
            cpuNew2 += double(newError) * newError;
            cpuRef2 += double(reference) * reference;
            cpuMax = std::max(cpuMax, newError);
            Check(newError < 0.0005f + 0.001f * std::abs(reference),
                  "independent sparse CPU oracle mismatch");
        }
    }
    const int checked = samples * channels;
    const double cpuNrms = std::sqrt(cpuNew2 / std::max(cpuRef2, 1e-30));
    printf("CPU_ORACLE rows=%d heads=%d dim=%d width=%d checked=%d new_max=%g old_rmse=%g new_rmse=%g new_nrms=%g PASS\n",
           rows, qh, dim, width, checked, cpuMax, std::sqrt(cpuOld2 / checked),
           std::sqrt(cpuNew2 / checked), cpuNrms);
    // Fragmented K and V page tables differ, including a partial final page.
    const int pageLen = 17, pages = (length + pageLen - 1) / pageLen;
    PagedCacheManager kp, vp;
    Data pk(FLOAT16, k.dims), pv(FLOAT16, v.dims), pagedOut(FLOAT16, q.dims);
    std::vector<int> kpages(pages), vpages(pages);
    for (int i = 0; i < pages; ++i) {
        kpages[i] = pages - 1 - i;
        vpages[i] = (i + 1) % pages;
    }
    for (int which = 0; which < 2; ++which) {
        auto &pool = which ? vp : kp;
        auto &view = which ? pv : pk;
        const auto &table = which ? vpages : kpages;
        const auto &raw = which ? hv : hk;
        const auto &dense = which ? v : k;
        pool.dataType = FLOAT16;
        pool.UpdateUnitSize();
        pool.Resize({pages, pageLen, kh, dim});
        GPU(pool);
        std::vector<half> payload(pool.Count(0));
        for (int token = 0; token < length; ++token)
            for (int head = 0; head < kh; ++head)
                std::copy_n(raw.data() + head * dense.strides[0] + token * dim, dim,
                            payload.data() +
                                ((table[token / pageLen] * pageLen + token % pageLen) * kh + head) *
                                    dim);
        C(cudaMemcpy(pool.cudaData, payload.data(), payload.size() * 2, cudaMemcpyHostToDevice));
        GPU(view);
        C(cudaMemcpy(view.cudaData, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
        view.isPagedKVCache = true;
        view.pagedKVCacheData = &pool;
        view.pageLen = pageLen;
    }
    GPU(pagedOut);
    Check(dispatch(pk, pv, pagedOut),
          "paged sparse rejected");
    std::vector<half> pagedValues(bv.size());
    C(cudaMemcpy(pagedValues.data(), pagedOut.cudaData, pagedValues.size() * 2,
                 cudaMemcpyDeviceToHost));
    if (!decode && ((FastllmCudaRuntimeArch() == 120 && rows >= 1024 && dim == 256 &&
        width >= 512 && group >= 8 && group <= 16) ||
        (FastllmCudaRuntimeArch() == 89 && alternateDuplicateGroups))) {
        Data gate(FLOAT16, {1, rows, qh * dim}), expected(FLOAT16), actual(FLOAT16);
        GPU(gate);
        Fill(gate, 97);
        Check(FastllmCudaQwen4AttentionOutput(pagedOut, gate, expected), "reference output gate");
        Check(FastllmCudaQwen4GatedSparsePrefill(q, pk, pv, ids, gate, actual, scale), "paged gated prefill");
        Check(actual.dims == expected.dims, "paged gated output shape");
        std::vector<half> reference(expected.Count(0)), result(reference.size());
        C(cudaMemcpy(reference.data(), expected.cudaData, reference.size() * 2, cudaMemcpyDeviceToHost));
        C(cudaMemcpy(result.data(), actual.cudaData, result.size() * 2, cudaMemcpyDeviceToHost));
        Check(std::memcmp(result.data(), reference.data(), result.size() * sizeof(half)) == 0,
              "paged gated output differs from the staged operators");
        printf("GATED rows=%d heads=%d width=%d EXACT PASS\n", rows, qh, width);
    }
    pk.isPagedKVCache = false;
    pv.isPagedKVCache = false;
    Check(std::memcmp(pagedValues.data(), bv.data(), bv.size() * 2) == 0,
          "paged sparse differs from dense");
    printf("PAGED rows=%d kh=%d group=%d dim=%d PASS\n", rows, kh, group, dim);
    // Reject unsupported alignment before allocating scratch or output.
    Data untouched(FLOAT16, q.dims);
    untouched.dataDevice = CUDA;
    untouched.dataDeviceIds = {0};
    void *savedKey = k.cudaData;
    k.cudaData = static_cast<char *>(savedKey) + sizeof(half);
    const bool unaligned = dispatch(k, v, untouched);
    k.cudaData = savedKey;
    Check(!unaligned && !untouched.cudaData, "unaligned fallback allocated output");
    // Unsupported decode size/type must leave the old dispatcher available.
    auto savedDims = q.dims;
    q.dims[1] = decode ? 2 : 1;
    Check(!dispatch(k, v, pagedOut),
          "decode fallback missing");
    q.dims = savedDims;
    q.dataType = FLOAT32;
    Check(!dispatch(k, v, pagedOut),
          "type fallback missing");
    q.dataType = FLOAT16;
    if (decode) {
        Data meta(INT32, {1, 1}), replay(FLOAT16, q.dims), eager(FLOAT16, q.dims);
        GPU(meta); GPU(replay); GPU(eager);
        int previous = length - 1;
        C(cudaMemcpy(meta.cudaData, &previous, 4, cudaMemcpyHostToDevice));
        Check(FastllmCudaGraphPrepareCaptureDevice(), "decode graph prepare");
        Check(FastllmCudaGraphBeginCapture(), "decode graph begin");
        Check(FastllmCudaQwen4SparseDecode(q, k, v, ids, replay, group, scale,
                                          (const int32_t *)meta.cudaData), "decode graph dispatch");
        void *graph = nullptr, *exec = nullptr;
        Check(FastllmCudaGraphEndCapture(&graph), "decode graph end");
        Check(FastllmCudaGraphInstantiate(graph, &exec), "decode graph instantiate");
        for (int active : {length, length / 2, 1, length - 1}) {
            previous = active - 1;
            C(cudaMemcpy(meta.cudaData, &previous, 4, cudaMemcpyHostToDevice));
            Check(FastllmCudaGraphLaunch(exec), "decode graph replay");
            k.Resize({kh, active, dim}); v.Resize(k.dims);
            Check(FastllmCudaQwen4SparseDecode(q, k, v, ids, eager, group, scale), "decode eager");
            std::vector<half> x(q.Count(0)), y(x.size());
            C(cudaMemcpy(x.data(), replay.cudaData, x.size()*2, cudaMemcpyDeviceToHost));
            C(cudaMemcpy(y.data(), eager.cudaData, y.size()*2, cudaMemcpyDeviceToHost));
            Check(std::memcmp(x.data(), y.data(), x.size()*2) == 0, "dynamic graph length mismatch");
        }
        k.Resize({kh, length, dim}); v.Resize(k.dims);
        FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
        printf("DECODE_GRAPH kh=%d group=%d dim=%d width=%d PASS\n", kh, group, dim, width);
    } else {
        Check(FastllmCudaGraphPrepareCaptureDevice(), "graph prepare");
        Check(FastllmCudaGraphBeginCapture(), "graph begin");
        bool dispatched = dispatch(k, v, pagedOut);
        void *graph = nullptr;
        bool ended = FastllmCudaGraphEndCapture(&graph);
        Check(!dispatched && ended, "graph fallback missing");
        FastllmCudaGraphDestroy(graph);
    }
    double nrms = std::sqrt(err2 / std::max(ref2, 1e-30));
    printf("SPARSE decode=%d rows=%d kh=%d group=%d dim=%d width=%d max=%g nrms=%g bad=%d", int(decode), rows, kh, group,
           dim, width, max, nrms, bad);
    fflush(stdout);
    Check(!bad && (fullCpuReference ? cpuNrms : nrms) < 0.003, "sparse numerical mismatch");
    float before = Time(old, rounds), after = Time(now, rounds);
    printf(" before_ms=%.5f after_ms=%.5f speedup=%.3f PASS\n", before, after, before / after);
    fflush(stdout);
}
__global__ void LegacyMix(const float *x, const half *l, float *y, unsigned long long count,
                          int channels) {
    int g = threadIdx.x % 4;
    unsigned long long i = (unsigned long long)blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
    float xx = 0, gate = 0;
    if (i < count) {
        auto at = (i / channels) * 4 * channels + g * channels + i % channels;
        xx = x[at];
        gate = 1.0 / (1.0 + expf(-__half2float(l[at])));
    }
    unsigned mask = __activemask();
    float x0 = __shfl_sync(mask, xx, 0, 4), x1 = __shfl_sync(mask, xx, 1, 4),
          x2 = __shfl_sync(mask, xx, 2, 4), x3 = __shfl_sync(mask, xx, 3, 4);
    float g0 = __shfl_sync(mask, gate, 0, 4), g1 = __shfl_sync(mask, gate, 1, 4),
          g2 = __shfl_sync(mask, gate, 2, 4), g3 = __shfl_sync(mask, gate, 3, 4);
    if (g == 0 && i < count) {
        float s = __fmul_rn(x0, g0);
        s = __fmaf_rn(x1, g1, s);
        s = __fmaf_rn(x2, g2, s);
        s = __fmaf_rn(x3, g3, s);
        y[i] = s / 4;
    }
}
static void Mix(int rows, int channels) {
    Data x(FLOAT32, {rows, 4 * channels}), l(FLOAT16, x.dims), a(FLOAT32, {rows, channels}),
        b(FLOAT32, a.dims);
    for (auto *d : {&x, &l, &a, &b})
        GPU(*d);
    std::vector<float> host(x.Count(0));
    for (size_t i = 0; i < host.size(); ++i)
        host[i] = sin(i * 1.13) * 4;
    C(cudaMemcpy(x.cudaData, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    Fill(l, 89, 12);
    if (rows == 65536 && channels == 1) {
        std::vector<unsigned short> bits(l.Count(0));
        for (size_t i = 0; i < bits.size(); ++i)
            bits[i] = i % 65536;
        C(cudaMemcpy(l.cudaData, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice));
    }
    auto old = [&] {
        LegacyMix<<<(a.Count(0) + 63) / 64, 256, 0, cudaStreamPerThread>>>(
            (float *)x.cudaData, (half *)l.cudaData, (float *)a.cudaData, a.Count(0), channels);
    };
    auto now = [&] {
        Check(FastllmCudaQwen4HyperMixPromotedFloatLogits(x, l, b, 4), "mix rejected");
    };
    old();
    now();
    std::vector<float> av(a.Count(0)), bv(av.size());
    C(cudaMemcpy(av.data(), a.cudaData, av.size() * 4, cudaMemcpyDeviceToHost));
    C(cudaMemcpy(bv.data(), b.cudaData, bv.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    float max = 0;
    for (size_t i = 0; i < av.size(); ++i) {
        bad += std::memcmp(&av[i], &bv[i], 4) != 0 && !(std::isnan(av[i]) && std::isnan(bv[i]));
        max = std::max(max, std::abs(av[i] - bv[i]));
    }
    printf("MIX rows=%d channels=%d bad=%d max=%g", rows, channels, bad, max);
    fflush(stdout);
    Check(!bad, "mix bitwise mismatch");
    float before = Time(old, 50), after = Time(now, 50);
    printf(" before_ms=%.5f after_ms=%.5f speedup=%.3f PASS\n", before, after, before / after);
}
int main(int argc, char **argv) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    puts("FASTLLM_TEST_SKIP_NO_DEVICE: indexed sparse prefill needs CUDA tensor cores");
    return 0;
#else
    try {
        int devices = 0;
        cudaDeviceProp properties{};
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
            cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
            puts("FASTLLM_TEST_SKIP_NO_DEVICE: no CUDA device");
            return 0;
        }
        const int arch = properties.major * 10 + properties.minor;
        if (arch != 70 && arch < 75) {
            puts("FASTLLM_TEST_SKIP_NO_DEVICE: sparse prefill requires SM70 or SM75+");
            return 0;
        }
        FastllmCudaSetDevice(0);
        SetThreads(2);
        const auto policy = qwen4::DecodeFusion::Current();
        const bool strict = qwen4::Sm70StrictReduction();
        Check(!strict || arch == 70, "SM70 reduction policy leaked to another architecture");
        Check(policy.deferMtpMoeReduce(FLOAT16) && policy.deferMtpMoeReduce(FP8_E4M3) == (arch != 75),
              "wrong MTP HyperConnection reduction policy");
        Check(!qwen4::DecodeFusion::NeedsHalfProjections({}, FP8_E4M3) &&
              !qwen4::DecodeFusion::NeedsHalfProjections({0}, FLOAT16), "invalid projection layout override");
        Check(qwen4::DecodeFusion::NeedsHalfProjections({0}, FP8_E4M3) == (arch == 70),
              "unexpected FP8 projection layout");
        for (int world : {1, 2, 3, 4}) {
            const bool supported = arch == 70 && (world == 2 || world == 4);
            Check(policy.parallelPrefill(world) == (supported && !strict), "wrong prefill dispatch");
            const bool turingTp2 = arch == 75 && world == 2;
            Check(policy.fusedMtp(world) == ((supported && !strict) || turingTp2), "wrong MTP dispatch");
            Check(policy.peerDraftHead(world) == supported, "wrong draft head transport");
            Check(policy.peerMtpSampling(world) == ((arch == 70 && world == 4) || turingTp2),
                  "wrong peer sampling dispatch");
        }
        if (arch == 89 && (argc == 1 || std::string(argv[1]) == "--sm89")) {
            // Partial last query group and alternating union / repeated-index fallback.
            Sparse(33, 2, 8, 256, 129, 511, 2, false, true);
            Sparse(8192, 2, 8, 256, 129, 8192, 1, false, true);
            if (argc > 1) return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--causal-only") {
            CausalSplit(0, 8192);
            CausalSplit(1024, 4097);
            CausalSplit(0, 8192, 256, 2051);
            return 0;
        }
        for (int n : {1, 8, 128, 2048})
            for (int c : {513, 2560})
                Mix(n, c);
        Mix(65536, 1);
        Sparse(32, 1, 1, 16, 1, 37, 3);
        Sparse(33, 2, 7, 48, 129, 171, 3);
        // Exercise both page-plan and repeated-index groups in the same launch.
        if (arch == 70) {
            for (int group : {4, 8}) Sparse(33, 2, group, 256, 129, 511, 2, false, true);
        }
        Sparse(65, 2, 24, 128, 257, 1024, 3);
        // Partial GQA head and index tiles, with independently permuted K/V pages.
        Sparse(1024, 1, 12, 256, 2051, 8192, 2);
        Sparse(1024, 2, 8, 256, 1025, 2048, 2);
        Sparse(2048, 2, 8, 256, 2051, 8192, 3);
        Sparse(128, 1, 16, 256, 2064, 16384, 5);
        Sparse(2048, 1, 16, 256, 2064, 16384, 3);
        Sparse(2048, 1, 32, 256, 2064, 16384, 3);
        Sparse(33, 1, 17, 80, 3071, 4096, 3);
        if (arch >= 75) {
            Sparse(1, 1, 1, 16, 128, 171, 10, true);
            Sparse(1, 2, 7, 48, 129, 171, 10, true);
            Sparse(1, 2, 24, 128, 257, 1024, 10, true);
            Sparse(1, 2, 12, 256, 2050, 4096, 10, true);
            Sparse(1, 2, 16, 256, 2064, 65536, 10, true);
            Sparse(1, 1, 32, 256, 2064, 4096, 10, true);
            Sparse(1, 1, 17, 80, 3071, 4096, 10, true);
        }
        puts("PASS Qwen4 indexed sparse prefill and HyperMix");
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
#endif
}
