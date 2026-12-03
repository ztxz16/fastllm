#include "fastllm.h"
#include "devices/cuda/attention/fastllm-paged-attention-native.cuh"
#include "utils/utils.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastllm;
namespace {
bool benchmark = false, capture = false;
constexpr int dim = 256, pageLen = 128, group = 6;
void Check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void Require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
float Half(float x) {
    return half_to_float(float_to_half(x));
}
float Key(int h, int t, int d) {
    return Half(float((t % 31 * 13 + d * 17 + h * 19) % 31 - 15) / 32);
}
float Value(int h, int t, int d) {
    return Half(.25f + float((t % 61 * 7 + d * 11 + h * 23) % 61 - 30) / 256);
}
float Query(int h, int r, int d) {
    return Half(float((h * 23 + r * 13 + d * 37) % 127 - 63) / 64);
}
void Init(Data &a, const std::vector<int> &shape) {
    a.dataDevice = DataDevice::CUDA;
    a.dataDeviceIds = {0};
    a.Resize(shape);
    a.Allocate();
}
void Ints(Data &a, const std::vector<int> &v) {
    Init(a, {int(v.size())});
    a.cpuIntDatas = v;
    Check(cudaMemcpy(a.cudaData, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
}
struct CacheView : Data {
    CacheView(PagedCacheManager &pool, int length, const std::vector<int> &pages) : Data(FLOAT16) {
        Resize({pool.dims[2], length, dim});
        isPagedKVCache = true;
        pagedKVCacheData = &pool;
        pageLen = ::pageLen;
        pageIndex = pages;
        lastPageLen = (length - 1) % pageLen + 1;
    }
    ~CacheView() { isPagedKVCache = false; } // Synthetic pages have no allocator refs.
};

void Run(int kvHeads, int length, int rows, int layout, bool tail, std::vector<int> parts = {}) {
    if (parts.empty()) parts.push_back(rows);
    const int heads = group * kvHeads;
    int pages = (length + pageLen - 1) / pageLen;
    std::vector<int> ids(pages);
    std::iota(ids.begin(), ids.end(), 0);
    if (layout == 1)
        std::reverse(ids.begin(), ids.end());
    if (layout == 2)
        for (int i = 0; i < pages; ++i)
            ids[i] += i * 9 / pages;
    if (layout >= 3) {
        // Logical fragmentation can still coalesce physically (layout 3).
        // Isolated physical pages (layout 4) must retain the gather fallback.
        if (layout == 4)
            for (int &p : ids)
                p *= 2;
        std::mt19937 random(1234);
        std::shuffle(ids.begin(), ids.end(), random);
    }
    int capacity = *std::max_element(ids.begin(), ids.end()) + 1;
    PagedCacheManager kp, vp;
    kp.dataType = vp.dataType = FLOAT16;
    kp.UpdateUnitSize();
    vp.UpdateUnitSize();
    Init(kp, {capacity * int(parts.size()), pageLen, kvHeads, dim});
    Init(vp, kp.dims);
    std::vector<uint16_t> buffer(kp.Count(0), float_to_half(std::numeric_limits<float>::quiet_NaN()));
    for (int which = 0; which < 2; ++which) {
        // Materialize each input period once, keeping long tests dominated
        // by the attention operation rather than repeated host conversion.
        int period = which == 0 ? 31 : 61;
        std::vector<uint16_t> pattern(period * kvHeads * dim);
        for (int t = 0; t < period; ++t)
            for (int h = 0; h < kvHeads; ++h)
                for (int d = 0; d < dim; ++d) {
                    pattern[(t * kvHeads + h) * dim + d] =
                        float_to_half(which == 0 ? Key(h, t, d) : Value(h, t, d));
                }
        for (int t = 0; t < length; ++t) {
            auto *dst = buffer.data() + (size_t(ids[t / pageLen]) * pageLen + t % pageLen) * kvHeads * dim;
            if (!tail) {
                std::copy_n(pattern.data() + t % period * kvHeads * dim, kvHeads * dim, dst);
            } else {
                for (int h = 0; h < kvHeads; ++h) {
                    float v = which == 1 && t >= length - rows
                                  ? float((t - (length - rows) + 1) * 4000 + h * 500)
                                  : 0.f;
                    std::fill_n(dst + h * dim, dim, float_to_half(v));
                }
            }
        }
        // Each request owns physical pages with distinct values. Reusing a peer's
        // page list would be visible even if both requests have identical lengths.
        const size_t perRequest = size_t(capacity) * pageLen * kvHeads * dim;
        for (size_t req = 1; req < parts.size(); ++req) {
            auto dst = buffer.data() + req * perRequest;
            std::copy_n(buffer.data(), perRequest, dst);
            if (which == 1) {
                for (size_t i = 0; i < perRequest; ++i)
                    dst[i] = float_to_half(half_to_float(dst[i]) + .125f * req);
            }
        }
        Data &pool = which == 0 ? static_cast<Data &>(kp) : static_cast<Data &>(vp);
        Check(cudaMemcpy(pool.cudaData, buffer.data(), pool.GetBytes(), cudaMemcpyHostToDevice));
    }
    buffer.clear();
    buffer.shrink_to_fit();
    CacheView k(kp, length, ids), v(vp, length, ids);
    Data q(FLOAT16), out(FLOAT16), qs(INT32), ps(INT32), pi(INT32), ls(INT32);
    Init(q, {heads, rows, dim});
    Init(out, {rows, heads, dim});
    std::vector<uint16_t> queries(q.Count(0));
    for (int h = 0; h < heads; ++h)
        for (int r = 0; r < rows; ++r)
            for (int d = 0; d < dim; ++d)
                queries[(h * rows + r) * dim + d] = float_to_half(tail ? 0.f : Query(h, r, d));
    Check(cudaMemcpy(q.cudaData, queries.data(), q.GetBytes(), cudaMemcpyHostToDevice));
    std::vector<int> offsets{0}, pageOffsets{0}, table, lengths;
    for (int i = 0; i < int(parts.size()); ++i) {
        // Different prefix lengths also exercise requests ending on different pages.
        const int end = length - (parts.size() == 1 ? 0 : i % 3 * (pageLen / 2));
        const int nPages = (end + pageLen - 1) / pageLen;
        offsets.push_back(offsets.back() + parts[i]);
        pageOffsets.push_back(pageOffsets.back() + nPages);
        for (int j = 0; j < nPages; ++j) table.push_back(i * capacity + ids[j]);
        lengths.push_back((end - 1) % pageLen + 1);
    }
    Require(offsets.back() == rows, "packed query shape");
    Ints(qs, offsets);
    Ints(ps, pageOffsets);
    Ints(pi, table);
    Ints(ls, lengths);
    Require(FastllmCudaHalfPagedAttentionBatchFastllmFallback(q, k, v, qs, ps, pi, ls, out, group, 1.f / 16),
            "attention failed");
    Check(cudaDeviceSynchronize());
    auto launch = [&]() {
        Require(FastllmCudaHalfPagedAttentionBatchFastllmFallback(q,k,v,qs,ps,pi,ls,out,group,1.f/16), "attention failed");
    };
    if (capture) {
        cudaGraph_t graph; cudaGraphExec_t exec;
        Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        launch();
        Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        Check(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        if (parts.size() > 1) {
            for (int req = 0; req < int(parts.size()); ++req) {
                int peer = int(parts.size()) - 1 - req;
                for (int i = pageOffsets[req]; i < pageOffsets[req + 1]; ++i)
                    table[i] += (peer - req) * capacity;
            }
            Check(cudaMemcpy(pi.cudaData, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        Check(cudaGraphExecDestroy(exec)); Check(cudaGraphDestroy(graph));
    }
    if (benchmark) {
        cudaEvent_t start, end; Check(cudaEventCreate(&start)); Check(cudaEventCreate(&end));
        Check(cudaEventRecord(start,cudaStreamPerThread));
        for(int i=0;i<32;++i) launch();
        Check(cudaEventRecord(end,cudaStreamPerThread)); Check(cudaEventSynchronize(end));
        float ms=0; Check(cudaEventElapsedTime(&ms,start,end));
        printf("BENCH kv_heads=%d len=%d T=%d layout=%d us=%.3f\n",kvHeads,length,rows,layout,ms*1000/32);
        Check(cudaEventDestroy(start)); Check(cudaEventDestroy(end));
    }
    std::vector<uint16_t> actual(out.Count(0));
    Check(cudaMemcpy(actual.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
    double maxError = 0;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            const int req = int(std::upper_bound(offsets.begin(), offsets.end(), r) - offsets.begin()) - 1;
            const int end = (pageOffsets[req + 1] - pageOffsets[req] - 1) * pageLen + lengths[req];
            const int visible = end - offsets[req + 1] + r + 1;
            double weights[61] = {}, denominator = 0;
            if (!tail) {
                double scores[31], maximum = -std::numeric_limits<double>::infinity();
                for (int t = 0; t < 31; ++t) {
                    scores[t] = 0;
                    for (int d = 0; d < dim; ++d)
                        scores[t] += double(Query(h, r, d)) * Key(h / group, t, d) / 16;
                    maximum = std::max(maximum, scores[t]);
                }
                // Independent double reference, using only the input periods to
                // count repeated keys/values; no dependence on the page planner.
                for (int t = 0; t < 31 * 61; ++t) {
                    int count = visible / (31 * 61) + (t < visible % (31 * 61));
                    double weight = count * std::exp(scores[t % 31] - maximum);
                    weights[t % 61] += weight;
                    denominator += weight;
                }
            }
            for (int d = 0; d < dim; ++d) {
                double expected = 0;
                if (tail) {
                    for (int i = 0; i <= r; ++i)
                        expected += Half(float((i + 1) * 4000 + h / group * 500));
                    expected /= visible;
                } else {
                    for (int t = 0; t < 61; ++t)
                        expected += weights[t] * Value(h / group, t, d);
                    expected /= denominator;
                }
                expected += .125 * (capture ? int(parts.size()) - 1 - req : req);
                double value = half_to_float(actual[(r * heads + h) * dim + d]);
                double error = std::abs(value - expected);
                maxError = std::max(maxError, error);
                if (!std::isfinite(value) || error > .0015 + .003 * std::abs(expected)) {
                    std::fprintf(
                        stderr,
                        "FAIL kv_heads=%d len=%d rows=%d layout=%d tail=%d r=%d h=%d d=%d actual=%.9g expected=%.9g\n",
                        kvHeads, length, rows, layout, tail, r, h, d, value, expected);
                    throw std::runtime_error("paged attention differs from independent reference");
                }
            }
        }
    std::printf("PASS kv_heads=%d len=%d rows=%d layout=%d tail=%d max_abs=%.9g\n", kvHeads, length, rows, layout, tail, maxError);
    std::fflush(stdout);
}
} // namespace
int main(int argc, char **argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    Check(cudaSetDevice(0));
    // Exercise SM70's direct-KV path even when the test GPU is newer.
    setenv("FASTLLM_PAGED_CUBLAS_LINEAR_KV", "1", 1);
    try {
        std::string mode = argc > 1 ? argv[1] : "";
        benchmark = mode == "--bench";
        if (mode == "--sm70-graph") {
            int major, minor;
            Check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
            Check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
            if (major != 7 || minor != 0) return 77;
        }
        capture = mode == "--graph" || mode == "--sm70-graph";
        if (!benchmark) {
            Run(1, 257, 16, 4, false, {1, 3, 0, 8, 4});
            Run(2, 271, 24, 2, false, {0, 8, 8, 8, 0});
            Run(1, 769, 128, 4, false, std::vector<int>(16, 8));
        }
        bool quick = mode == "--quick" || capture;
        // Local KV head counts for TP1/2/3/4; this does not simulate collectives.
        for (int kvHeads : benchmark ? std::vector<int>{4} : std::vector<int>{1, 2, 4})
            for (int length : benchmark ? std::vector<int>{1024,8192} : quick ? std::vector<int>{129} : std::vector<int>{9,127,129,1024,4096,4099})
                for (int rows : benchmark ? std::vector<int>{2,6} : quick ? std::vector<int>{2,6} : std::vector<int>{1,2,3,4,5,6,8,9})
                    for (int layout = 0; layout < (benchmark ? 1 : 5); ++layout)
                        for (bool tail : benchmark ? std::vector<bool>{false} : std::vector<bool>{false,true})
                            Run(kvHeads, length, rows, layout, tail);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
