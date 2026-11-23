#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#define CUDA_API_PER_THREAD_DEFAULT_STREAM 1
#endif
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "utils/utils.h"
#include "naive_n05_mxfp8_test.h"
#include <cuda_runtime_api.h>
#include <tuple>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace fastllm;
namespace {
void Require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void Cuda(cudaError_t e) { Require(e == cudaSuccess, cudaGetErrorString(e)); }
template <class F> void Parallel(F fn) {
    std::vector<std::thread> workers;
    for (int r = 0; r < 8; ++r)
        workers.emplace_back([&, r] {
            try {
                FastllmCudaSetDevice(r);
                fn(r);
            } catch (const std::exception &e) {
                // Peers may already be inside the next collective.
                std::fprintf(stderr, "Hopper verification rank %d: %s\n", r, e.what());
                std::_Exit(EXIT_FAILURE);
            }
        });
    for (auto &worker : workers)
        worker.join();
}
void Init(Data &x, const std::vector<int> &shape, int rank) {
    x.Resize(shape);
    x.ToDevice(DataDevice::CUDA, {rank}, false);
    x.Allocate(false);
}
void Fill(Data &x, unsigned seed, float scale = 1.f, float bias = 0.f) {
    std::vector<uint8_t> bytes(x.GetBytes());
    for (size_t i = 0; i < x.Count(0); ++i) {
        seed = seed * 1664525u + 1013904223u;
        float value = (int(seed >> 16) - 32768) / 32768.f * scale + bias;
        if (x.dataType == BFLOAT16) {
            uint16_t bits = Float32ToBFloat16RNEBits(value);
            std::memcpy(bytes.data() + i * 2, &bits, 2);
        } else
            std::memcpy(bytes.data() + i * 4, &value, 4);
    }
    Cuda(cudaMemcpy(x.cudaData, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
}
std::vector<uint8_t> Read(const Data &x) {
    std::vector<uint8_t> bytes(x.GetBytes());
    Cuda(cudaMemcpy(bytes.data(), x.cudaData, bytes.size(), cudaMemcpyDeviceToHost));
    return bytes;
}
void CopyDevice(Data &dst, const Data &src) {
    Cuda(cudaMemcpy(dst.cudaData, src.cudaData, src.GetBytes(), cudaMemcpyDeviceToDevice));
}
void CheckRow(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, size_t first, size_t width,
              double tolerance, const char *name) {
    double error = 0, magnitude = 0;
    auto bf16 = [](const uint8_t *p) {
        uint16_t u;
        std::memcpy(&u, p, 2);
        uint32_t bits = uint32_t(u) << 16;
        float x;
        std::memcpy(&x, &bits, 4);
        return double(x);
    };
    for (size_t i = first; i < first + width; ++i) {
        const double x = bf16(a.data() + i * 2), y = bf16(b.data() + i * 2);
        Require(std::isfinite(x) && std::isfinite(y), "non-finite BF16 output");
        error += (x - y) * (x - y);
        magnitude += y * y;
    }
    if (std::sqrt(error) > tolerance * std::sqrt(magnitude) + 1.e-7)
        throw std::runtime_error(std::string(name) +
                                 " relative L2=" + std::to_string(std::sqrt(error / (magnitude + 1.e-30))));
}
struct Sample {
    Data q{BFLOAT16}, attn{BFLOAT16}, projected{BFLOAT16}, hidden{BFLOAT16}, normed{BFLOAT16};
    Data key, value;
    explicit Sample(DataType type) : key(type), value(type) {}
};
void Test(int gpu, int rows, bool ring, DataType cacheType = FP8_E4M3) {
    const bool sharded = !ring;
    Data input(BFLOAT16), qw(FP8_E4M3), ow(FP8_E4M3), bias, gamma(FLOAT32), sink(FLOAT32), pos(FLOAT32),
        live(INT32), tmp(FLOAT32), qkv(BFLOAT16), k(BFLOAT16), v(BFLOAT16), sel(INT32);
    const int requests = (rows + 7) / 8, cap = ring ? 136 : 4224, stride = ring ? 128 : 2048;
    const bool fp8Cache = cacheType == FP8_E4M3;
    const int cacheBytes = fp8Cache ? 1 : 2;
    Sample real(cacheType), ref(cacheType);
    Init(input, {1, rows, 4096}, gpu);
    Init(qw, {1856, 4096}, gpu);
    Init(ow, {4096, 1024}, gpu);
    Init(gamma, {4096}, gpu);
    Init(sink, {8}, gpu);
    Init(pos, {1, rows}, gpu);
    Init(live, {rows}, gpu);
    Init(qkv, {1, rows, 1856}, gpu);
    Init(k, {1, rows, 192}, gpu);
    Init(v, {1, rows, 128}, gpu);
    Init(sel, {rows, stride}, gpu);
    Fill(input, 13);
    Fill(gamma, 31, .2, 1);
    Fill(sink, 53);
    FillVerifyMxWeight(qw, 71 + gpu);
    FillVerifyMxWeight(ow, 73 + gpu);
    auto alloc = [&](Sample &s) {
        for (auto *x : {&s.projected, &s.hidden, &s.normed})
            Init(*x, {1, rows, 4096}, gpu);
        Init(s.q, {1, rows, 1536}, gpu);
        Init(s.attn, {1, rows, 1024}, gpu);
        Init(s.key, {requests, cap, 192}, gpu);
        Init(s.value, {requests, cap, 128}, gpu);
    };
    alloc(real);
    alloc(ref);
    Data alternateK(cacheType), alternateV(cacheType);
    Init(alternateK, real.key.dims, gpu);
    Init(alternateV, real.value.dims, gpu);
    std::vector<int> ids(rows * stride), length(rows);
    std::vector<float> positions(rows);
    std::vector<const void *> cpuTable(requests * 8);
    const void **table = nullptr;
    Cuda(cudaMalloc(&table, cpuTable.size() * sizeof(void *)));
    std::vector<FastllmNaiveDSARow> bind(rows);
    for (int r = 0; r < rows; ++r) {
        auto &b = bind[r];
        b.key = real.key.cudaData;
        b.value = real.value.cudaData;
        b.keyStride = 192;
        b.capacity = ring ? 8192 : cap;
        b.cache = table + r / 8 * 8;
        b.fp8 = fp8Cache;
        b.verifyOffset = ring ? r % 8 : -1;
        b.liveKeys = (const int *)live.cudaData + r;
        b.indices = ring ? nullptr : (const int *)sel.cudaData + size_t(r) * stride;
        b.selectedCount = ring ? 0 : stride;
    }

    Data iwq(BFLOAT16), iwk(BFLOAT16), iww(BFLOAT16), gammaI(FLOAT32), biasI(FLOAT32), indices(INT32),
        pages(INT32), indexPool(FP8_E4M3);
    FastllmNaiveHopperIndexer idx{&iwq, &iwk, &iww, &gammaI, &biasI, &indices, gpu};
    if (sharded) {
        Init(iwq, {2048, 4096}, gpu);
        Init(iwk, {128, 4096}, gpu);
        Init(iww, {16, 4096}, gpu);
        for (auto *x : {&iwq, &iwk, &iww})
            Cuda(cudaMemset(x->cudaData, 0, x->GetBytes()));
        auto set = [&](Data &v, int offset, float f) {
            auto bit = Float32ToBFloat16RNEBits(f);
            Cuda(cudaMemcpy((char *)v.cudaData + offset * 2, &bit, 2, cudaMemcpyHostToDevice));
        };
        // One nonrotary query channel and one nonzero head give an independent
        // CPU score oracle. Repeated FP8 key values exercise ties across owners.
        set(iwq, 64 * 4096 + 4094, 1.f);
        set(iww, 4095, 4.f);
        Init(gammaI, {128}, gpu);
        Init(biasI, {128}, gpu);
        Fill(gammaI, 13, 0, 1);
        float one = 1;
        Cuda(cudaMemset(biasI.cudaData, 0, 512));
        Cuda(cudaMemcpy((float *)biasI.cudaData + 64, &one, 4, cudaMemcpyHostToDevice));
        Init(pages, {cap / 128}, gpu);
        Init(indexPool, {requests, cap / 8, 144}, gpu);
        for (auto &r : bind)
            r.pageLen = 128;
    }
    Data routeWeight(FLOAT32), route(FLOAT32), referenceRoute(FLOAT32);
    if (rows == 8) {
        Init(routeWeight, {256, 4096}, gpu);
        Fill(routeWeight, 73, .05f);
    }
    auto run = [&](bool invalid = false) {
        return FastllmCudaNaiveHopperVerifyLayer(input, qw, (invalid && gpu == 3 ? sink : bias), ow, gamma,
                                                 (ring ? sink : bias), pos, real.q, real.attn, real.projected,
                                                 real.hidden, real.normed, tmp, bind, stride, ring, 10000.f,
                                                 .75f, 1.e-5f, gpu, sharded ? &idx : nullptr,
                                                 rows == 8 ? &routeWeight : nullptr, rows == 8 ? &route : nullptr);
    };

    cudaGraphExec_t graph = nullptr;
    for (int iter = 0; iter < (ring ? 3 : 2); ++iter) {
        auto &key = iter ? alternateK : real.key;
        auto &value = iter ? alternateV : real.value;
        for (int seq = 0; seq < requests; ++seq) {
            cpuTable[seq * 8] = (char *)key.cudaData + seq * cap * 192 * cacheBytes;
            cpuTable[seq * 8 + 1] = (char *)value.cudaData + seq * cap * 128 * cacheBytes;
        }
        std::vector<int> pageOrder(cap / 128);
        std::iota(pageOrder.begin(), pageOrder.end(), 0);
        if (sharded) {
            if (iter)
                for (int i = 0; i < cap / 128; ++i)
                    pageOrder[i] = (i * 2 + 5) % (cap / 128);
            Cuda(cudaMemcpy(pages.cudaData, pageOrder.data(), pageOrder.size() * 4, cudaMemcpyHostToDevice));
            std::vector<uint8_t> encoded(indexPool.GetBytes(), 0);
            for (int seq = 0; seq < requests; ++seq) {
                cpuTable[seq * 8 + 2] = cpuTable[seq * 8 + 3] = pages.cudaData;
                cpuTable[seq * 8 + 4] = (char *)indexPool.cudaData + seq * cap / 8 * 144;
                for (int k = 0; k < cap / 8; ++k) {
                    int token = k / 16 * 128 + gpu * 16 + k % 16;
                    auto *dst = encoded.data() + (seq * cap / 8 + pageOrder[k / 16] * 16 + k % 16) * 144;
                    float scale = .5f + float((token * 53) % 193) / 128.f;
                    dst[64] = 0x38;
                    std::memcpy(dst + 128, &scale, 4);
                }
            }
            Cuda(cudaMemcpy(indexPool.cudaData, encoded.data(), encoded.size(), cudaMemcpyHostToDevice));
        }
        Cuda(cudaMemcpy(table, cpuTable.data(), cpuTable.size() * sizeof(void *), cudaMemcpyHostToDevice));
        for (int r = 0; r < rows; ++r) {
            const int past = ring ? (iter == 2 ? 0 : 127 + iter) : (iter ? 2045 : 4089);
            const int n = past + r % 8 + 1;
            length[r] = (r == rows - 1 && iter) ? 0 : n;
            positions[r] = n - 1;
            if (sharded) {
                std::vector<int> expected(length[r]);
                for (int j = 0; j < length[r]; ++j)
                    expected[j] = j;
                auto score = [&](int k) {
                    return k >= past ? ((448.f * 448.f) * (1.f / 448.f)) * (1.f / 448.f)
                                     : .5f + float((k * 53) % 193) / 128.f;
                };
                std::stable_sort(expected.begin(), expected.end(),
                                 [&](int x, int y) { return score(x) > score(y); });
                for (int j = 0; j < stride; ++j)
                    ids[r * stride + j] = j < length[r] ? expected[j] : -1;
            }
        }
        Cuda(cudaMemcpy(sel.cudaData, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(pos.cudaData, positions.data(), rows * 4, cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(live.cudaData, length.data(), rows * 4, cudaMemcpyHostToDevice));
        auto cache = [&](Data &x, int seed) {
            if (!fp8Cache) {
                Fill(x, seed);
                return;
            }
            std::vector<unsigned char> buf(x.GetBytes());
            for (auto &v : buf) {
                seed = int(unsigned(seed) * 1664525u + 1013904223u);
                v = uint8_t((unsigned(seed) >> 24) % 52 + 16) | ((seed >> 14) & 128);
            }
            Cuda(cudaMemcpy(x.cudaData, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        };
        cache(key, 17 + gpu + iter);
        cache(value, 71 + gpu + iter);
        auto logicalCache = [&](const Data &cache) {
            auto physical = Read(cache);
            if (!sharded || !iter)
                return physical;
            auto logical = physical;
            const size_t bytes = 128 * cache.dims.back();
            for (int seq = 0; seq < requests; ++seq)
                for (int pg = 0; pg < cap / 128; ++pg)
                    std::memcpy(logical.data() + (seq * (cap / 128) + pg) * bytes,
                                physical.data() + (seq * (cap / 128) + pageOrder[pg]) * bytes, bytes);
            return logical;
        };
        for (auto [src, dst] : {std::pair{&key, &ref.key}, std::pair{&value, &ref.value}}) {
            auto logical = logicalCache(*src);
            Cuda(cudaMemcpy(dst->cudaData, logical.data(), logical.size(), cudaMemcpyHostToDevice));
        }
        Fill(real.hidden, 503 + iter);
        CopyDevice(ref.hidden, real.hidden);
        Fill(input, 91 + iter);
        if (sharded) {
            std::vector<uint16_t> ones(rows * 2, Float32ToBFloat16RNEBits(1.f));
            Cuda(cudaMemcpy2D((char *)input.cudaData + 4094 * 2, 4096 * 2, ones.data(), 4, 4, rows,
                              cudaMemcpyHostToDevice));
        }
        Require(FastllmCudaBFloat16MatMulFP8E4M3(input, qw, bias, qkv, rows, 4096, 1856), "reference QKV");
        std::vector<Data> ks(requests), vs(requests);
        for (int s = 0; s < requests; ++s) {
            ks[s].Resize({1, cap, 192});
            ks[s].FakeFrom(ref.key, size_t(s) * cap * 192 * cacheBytes);
            ks[s].expansionDims = ks[s].dims;
            vs[s].Resize({1, cap, 128});
            vs[s].FakeFrom(ref.value, size_t(s) * cap * 128 * cacheBytes);
            vs[s].expansionDims = vs[s].dims;
        }
        std::vector<FastllmNaiveRopeCacheRow> append;
        std::vector<FastllmNaiveSWARow> sr;
        std::vector<FastllmNaiveDSARow> dr;
        for (int r = 0; r < rows; ++r) {
            FastllmNaiveRopeCacheRow x{&ks[r / 8], &vs[r / 8], nullptr};
            x.verifyOffset = ring ? r % 8 : -1;
            append.push_back(x);
            sr.push_back({ks[r / 8].cudaData, vs[r / 8].cudaData, nullptr, fp8Cache, true, 0, r % 8});
            auto b = bind[r];
            b.key = ks[r / 8].cudaData;
            b.value = vs[r / 8].cudaData;
            b.cache = nullptr;
            b.pageLen = 0;
            dr.push_back(b);
        }
        Require(FastllmCudaNaiveBatchRopeAppendCache(ref.q, k, v, pos, append, live, 8, 1, 192, 128, 64,
                                                     10000.f, .75f, ring ? 128 : 0, &qkv, false),
                "reference append");
        FastllmNaiveDecodeScratch scratch;
        if (ring)
            FastllmCudaNaiveBatchSWADecode(ref.q, sink, sr, live, 8, 1, ref.attn);
        else
            FastllmCudaNaiveBatchDSADecode(ref.q, bias, dr, 8, 1, 192, 128, scratch, ref.attn);
        Require(FastllmCudaBFloat16MatMulFP8E4M3(ref.attn, ow, bias, ref.projected, rows, 1024, 4096),
                "reference O");
        Require(FastllmCudaCustomAllReduceAddRMSNorm(ref.projected.cudaData, ref.hidden.cudaData,
                                                     (const float *)gamma.cudaData, ref.normed.cudaData,
                                                     rows * 4096, 4096, 1.e-5f, BFLOAT16, gpu),
                "reference reduce/norm");
        if (!iter) {
            Require(run(), "Hopper verification rejected a supported case");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Fill(real.hidden, 503 + iter);
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            Require(run(), "Hopper verification rejected a supported case");
            cudaGraph_t g = nullptr;
            Cuda(cudaStreamEndCapture(cudaStreamPerThread, &g));
            size_t nodes = 0;
            Cuda(cudaGraphGetNodes(g, nullptr, &nodes));
            Require(nodes == 1, "expected one graph node");
            Cuda(cudaGraphInstantiate(&graph, g, 0));
            Cuda(cudaGraphDestroy(g));
        }
        if (ring && rows <= 8) {
            // Interleave an ordinary tagged collective of a different size with
            // SWA replay, and check that neither call consumes the other's tags.
            Data src(BFLOAT16), dst(BFLOAT16);
            const int width = 64 * (iter + 1);
            Init(src, {width}, gpu);
            Init(dst, {width}, gpu);
            Fill(src, 0, 0, float(gpu + iter + 1));
            Require(FastllmCudaCustomAllReduce(src.cudaData, dst.cudaData, width, BFLOAT16, gpu),
                    "tagged all-reduce rejected");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Fill(src, 0, 0, float(36 + iter * 8));
            Require(Read(src) == Read(dst), "ordinary reduction consumed stale SWA data");
        }
        Cuda(cudaGraphLaunch(graph, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        if (rows == 8) {
            int previous = FastllmCudaGetLinearExactBatchThreshold();
            FastllmCudaSetLinearExactBatchThreshold(16);
            Require(FastllmCudaNaiveRouterSigmoid(real.normed, routeWeight, referenceRoute), "reference router");
            FastllmCudaSetLinearExactBatchThreshold(previous);
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Require(Read(route) == Read(referenceRoute), "router probabilities differ");
        }
        if (sharded) {
            std::vector<int> got(ids.size());
            Cuda(cudaMemcpy(got.data(), indices.cudaData, got.size() * 4, cudaMemcpyDeviceToHost));
            Require(got == ids, "distributed TopK differs from stable score/position ordering");
        }
        for (auto [actual, expected, name] : std::initializer_list<std::tuple<Data *, Data *, const char *>>{
                 {&real.q, &ref.q, "query"},
                 {&real.attn, &ref.attn, "attention"},
                 {&real.projected, &ref.projected, "projection"},
                 {&real.hidden, &ref.hidden, "residual"},
                 {&real.normed, &ref.normed, "norm"}}) {
            auto x = Read(*actual), y = Read(*expected);
            const int width = actual->dims.back();
            // The two Tensor Core paths use different FP32 accumulation orders.
            // O also requantizes the rounded attention vector to FP8.
            const double tolerance = actual == &real.q ? .003 : actual == &real.projected ? .02 : .01;
            for (int r = 0; r < rows; ++r)
                CheckRow(x, y, r * width, width, tolerance, name);
        }
        for (auto [a, b] : {std::pair{&key, &ref.key}, std::pair{&value, &ref.value}}) {
            auto x = logicalCache(*a), y = Read(*b);
            auto fp8 = [](uint8_t bits) {
                const int e = (bits >> 3) & 15, m = bits & 7;
                float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
                return bits & 128 ? -v : v;
            };
            int width = a->dims.back();
            for (int seq = 0; seq < requests; ++seq)
                for (int slot = 0; slot < cap; ++slot) {
                    size_t offset = size_t(seq * cap + slot) * width;
                    if (!std::memcmp(x.data() + offset * cacheBytes, y.data() + offset * cacheBytes,
                                     width * cacheBytes))
                        continue;
                    bool written = false;
                    for (int r = 0; r < rows; ++r)
                        if (r / 8 == seq && length[r] > 0 && slot == (ring ? 128 + r % 8 : length[r] - 1))
                            written = true;
                    Require(written, "cache write outside live candidate rows");
                    if (!fp8Cache) {
                        CheckRow(x, y, offset, width, .003, "BF16 cache");
                        continue;
                    }
                    double error = 0, magnitude = 0;
                    for (int col = 0; col < width; ++col) {
                        double u = fp8(x[offset + col]), v = fp8(y[offset + col]);
                        error += (u - v) * (u - v);
                        magnitude += v * v;
                    }
                    double rel = std::sqrt(error / (magnitude + 1e-30));
                    if (rel > .025)
                        throw std::runtime_error("FP8 cache row relative L2=" + std::to_string(rel));
                }
        }
    }
    const auto saved = Read(real.hidden);
    Require(!run(true), "one invalid rank should reject the group");
    Require(Read(real.hidden) == saved, "rejected call updated the residual");
    Cuda(cudaGraphExecDestroy(graph));
    Cuda(cudaFree(table));
}
} // namespace
int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 8)
            return 77;
        for (int d = 0; d < 8; ++d) {
            cudaDeviceProp p{};
            Cuda(cudaGetDeviceProperties(&p, d));
            if (p.major != 9 || p.minor != 0)
                return 77;
        }
        std::vector<int> devices{0, 1, 2, 3, 4, 5, 6, 7};
        if (!FastllmInitNccl(devices) || !FastllmCudaCustomAllReduceInit(devices))
            return 77;
        for (bool ring : {false, true})
            for (int rows : {3, 8, 11, 32})
                Parallel([&](int gpu) { Test(gpu, rows, ring); });
        Parallel([](int gpu) { Test(gpu, 8, true, BFLOAT16); });
        FastllmCudaCustomAllReduceReset();
        puts("PASS");
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
