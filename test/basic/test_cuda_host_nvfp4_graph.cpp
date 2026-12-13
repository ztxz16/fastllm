#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

#include "devices/cuda/fastllm-cuda.cuh"
#include "executor.h"
#include "models/moe.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "utils.h"
#include "utils/host_moe_rows.h"
#include "utils/hybrid_moe.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-cuda-moe-cache-stats.h"
#include "devices/cuda/fastllm-nvfp4-split-policy.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/moe_exchange.h"
#include "devices/cpu/cpudevice.h"
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif

#include "utils/host_nvfp4.h"
#include "devices/cuda/host-nvfp4-graph.h"

using namespace fastllm;

static void Check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

static std::vector<float> Read(Data &data) {
    Data copy;
    copy.CopyFrom(data);
    copy.ToDevice(DataDevice::CPU);
    if(copy.dataType!=FLOAT32) ToDataTypeForceCPU(copy,FLOAT32);
    const float *values = reinterpret_cast<float *>(copy.cpuData);
    return std::vector<float>(values, values + copy.Count(0));
}

static void SetEnv(const char *key, const char *value) {
#ifdef _WIN32
    _putenv_s(key,value?value:"");
#else
    if(value) setenv(key,value,1); else unsetenv(key);
#endif
}static float ReferenceHostNVFP4Dot(const Data &w, const float *x, int row, float global) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    constexpr float codes[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                               -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const int cols = w.dims[1];
    const auto *packed = w.cpuData + row * (cols / 2);
    const auto *scales = w.cpuData + w.dims[0] * (cols / 2) + row * (cols / 16);
    auto weight = [&](int i) { return codes[(packed[i / 2] >> (4 * (i & 1))) & 15]; };
    float lanes[8] = {};
    for (int b = 0; b < cols / 16; ++b) {
        const float scale = e4m3.dict[scales[b]] * global;
        for (int l = 0; l < 8; ++l) {
            const int i = b * 16 + l;
            const float dot = std::fma(x[i + 8], weight(i + 8), x[i] * weight(i));
            lanes[l] = std::fma(dot, scale, lanes[l]);
        }
    }
    for (int k = 4; k; k /= 2)
        for (int i = 0; i < k; ++i) lanes[i] += lanes[i + k];
    return lanes[0];
}

static void TestHostMoeWakeup() {
    using Queue = HostMoeRows<4>;
    Queue rows;
    std::atomic<bool> entered{false}, resume{false}, stale{false}, finished{false};
    std::atomic<int> projected{0};
    auto waitFor = [](const std::atomic<bool> &signal) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!signal.load()) {
            if (std::chrono::steady_clock::now() >= until) return false;
            std::this_thread::yield();
        }
        return true;
    };
    const auto first = rows.Reset(3, 2, 128, 256);
    Queue::Helpers helpers;
    helpers.Start(1, [&](Queue::Batch batch) {
        if (batch.tag == first.tag) {
            entered.store(true);
            if (!waitFor(resume)) return;
            rows.Drain(batch, [&](int, bool, int, int) { stale.store(true); });
        } else {
            rows.Drain(batch, [&](int, bool, int from, int to) { projected.fetch_add(to - from); });
            finished.store(true);
        }
    });
    // Publish must wake an idle helper even without a replay notification.
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    helpers.Publish(first);
    const bool woke = waitFor(entered);
    rows.Drain(first, [](int, bool, int, int) {});
    rows.Wait();
    const auto next = rows.Reset(1, 2, 128, 256);
    helpers.Publish(next);
    resume.store(true);
    Check(woke && waitFor(finished) && !stale.load() && rows.Done() && projected.load() == 384,
          "parked helper missed work or claimed a superseded batch");
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    helpers.Stop();
    helpers.Start(3, [&](Queue::Batch b) {
        rows.Drain(b, [&](int, bool, int from, int to) { projected.fetch_add(to - from); });
    });
    for (int step = 0; step < 512; ++step) {
        const int count = step % 4 + 1;
        projected.store(0);
        helpers.Wake();
        const auto batch = rows.Reset(count, 4, 128, 256);
        helpers.Publish(batch);
        rows.Drain(batch, [&](int, bool, int from, int to) { projected.fetch_add(to - from); });
        rows.Wait();
        Check(projected.load() == count * 384, "lost or repeated a broadcast row");
    }
    helpers.Stop();
    std::puts("PASS MoE idle wakeup, delayed helper, shutdown and 512 consecutive batches");
}

static void TestHostMoeRows() {
    if (!HostNVFP4DecodeSupported(FLOAT16)) return;
    constexpr int n = 3, hidden = 2048, inter = 512;
    std::mt19937 rng(175);
    Data w[n * 2];
    for (int j = 0; j < n * 2; ++j) {
        auto &m = w[j];
        m.dataType = NVFP4_BLOCK_16_E4M3;
        m.UpdateUnitSize();
        m.blockK = 1;
        m.blockM = 16;
        m.Resize({j % 2 ? hidden : inter * 2, j % 2 ? inter : hidden});
        m.scales = j % 2 ? std::vector<float>{.03125f} : std::vector<float>{.025f, .04f};
        m.Allocate(false);
        for (size_t i = 0; i < m.GetBytes(); ++i)
            m.cpuData[i] = i < m.Count(0) / 2 ? uint8_t(rng()) : uint8_t(42 + rng() % 23);
    }
    HostMoeRows<n> queue;
    std::vector<float> x(hidden), mid(n * inter), out(n * hidden), ref, refMid;
    for (auto &v : x) v = (int(rng() % 1024) - 512) / 1024.f;
    for (auto type : {FLOAT16, FLOAT32}) {
        auto project = [&](int e, bool gate, int first, int last) {
            auto *h = mid.data() + e * inter;
            HostNVFP4DecodeRows(w[2 * e + !gate], gate ? x.data() : h, gate ? h : out.data() + e * hidden,
                                first, last, gate, type);
        };
        for (int i = 0; i < n; ++i) {
            project(i, true, 0, inter);
            project(i, false, 0, hidden);
        }
        ref = out;
        refMid = mid;
        // Exchange uses a separate payload pointer. Exercise a non-aligned
        // first vector, the final four blocks of each row and the odd tail.
        for (int part : {0, 1}) {
            const auto &weight = w[part];
            std::vector<uint8_t> bytes(weight.GetBytes() + 1);
            std::memcpy(bytes.data() + 1, weight.cpuData, weight.GetBytes());
            const int width = part ? hidden : inter;
            std::vector<float> dst(width, -1000.f);
            HostNVFP4DecodeRows(weight, part ? refMid.data() : x.data(), dst.data(), 1, width,
                                !part, type, bytes.data() + 1);
            const auto &expected = part ? ref : refMid;
            Check(dst[0] == -1000.f &&
                  !std::memcmp(dst.data() + 1, expected.data() + 1, (width - 1) * sizeof(float)),
                  "unaligned NVFP4 payload changed projection or row bounds");
        }
        if (type == FLOAT32) {
            for (int i = 0; i < inter; ++i) {
                const float a = ReferenceHostNVFP4Dot(w[0], x.data(), i, w[0].scales[0]);
                const float b = ReferenceHostNVFP4Dot(w[0], x.data(), i + inter, w[0].scales[1]);
                Check(refMid[i] == (a / (1.f + std::exp(-a))) * b, "paired Gate/Up changed FP32 output");
            }
            for (int i = 0; i < hidden; ++i)
                Check(ref[i] == ReferenceHostNVFP4Dot(w[1], mid.data(), i, w[1].scales[0]),
                      "paired Down changed FP32 output");
        }
        std::fill(out.begin(), out.end(), -1000.f);
        project(0, false, 1, hidden - 2);
        Check(out[0] == -1000.f && out[hidden - 2] == -1000.f &&
              !std::memcmp(ref.data() + 1, out.data() + 1, (hidden - 3) * sizeof(float)),
              "odd Down range changed row boundaries or values");
        for (int workers : {1, 3, 4, 8}) for (int count : {1, n}) {
            std::fill(mid.begin(), mid.end(), -1000.f);
            std::fill(out.begin(), out.end(), -1000.f);
            const auto batch = queue.Reset(count, workers, inter, hidden);
            std::vector<std::thread> team;
            for (int i = 1; i < workers; ++i) team.emplace_back([&] { queue.Drain(batch, project); });
            queue.Drain(batch, project);
            queue.Wait();
            const bool ready = !std::memcmp(ref.data(), out.data(), count * hidden * sizeof(float));
            for (auto &t : team) t.join();
            Check(ready, "host row completion published unfinished output");
            Check(!std::memcmp(refMid.data(), mid.data(), count * inter * sizeof(float)) &&
                  !std::memcmp(ref.data(), out.data(), count * hidden * sizeof(float)),
                  "host row queue changed NVFP4 projections");
        }
    }
    // Sweep every scale byte and a non-power-of-two global multiplier.
    // Deliberately leave one unpaired Down row at the end of the task.
    auto &down = w[1];
    down.scales[0] = .0197f;
    auto *scale = down.cpuData + down.Count(0) / 2;
    // Adjacent scale blocks share a vector load but must use distinct factors.
    for (int r = 0; r < 257; ++r)
        for (int b = 0; b < inter / 16; ++b) scale[r * (inter / 16) + b] = uint8_t(r + 137 * b);
    HostNVFP4DecodeRows(down, x.data(), out.data(), 0, 257, false, FLOAT32);
    for (int r = 0; r < 257; ++r) {
        const float expected = ReferenceHostNVFP4Dot(down, x.data(), r, down.scales[0]);
        Check(!std::memcmp(&expected, &out[r], sizeof(float)), "NVFP4 scale lookup changed Down");
    }
    // Exercise both sides of the six-pair prefetch distance with an odd
    // starting row, an unaligned payload and a partial final pair.
    std::vector<uint8_t> compact(down.GetBytes() + 1);
    std::memcpy(compact.data() + 1, down.cpuData, down.GetBytes());
    for (int count : {12, 13, 14, 15, 16}) {
        float dst[18];
        std::fill_n(dst, 18, -1000.f);
        HostNVFP4DecodeRows(down, x.data(), dst, 1, 1 + count, false, FLOAT32, compact.data() + 1);
        Check(dst[0] == -1000.f && dst[count + 1] == -1000.f &&
              !std::memcmp(dst + 1, out.data() + 1, count * sizeof(float)),
              "NVFP4 short Down task changed row bounds or result");
    }
    std::puts("PASS NVFP4 dynamic rows 2048x512, all scale bytes, 1/3/4/8 workers, FP16 and FP32 bitwise equal");
}

static void TestNVFP4SplitPolicy() {
    NVFP4SplitPolicy policy;
    Check(policy.CpuCount(0, 4) == 0 && policy.CpuCount(1, 4) == 0 &&
          policy.CpuCount(8, 4) == 4, "NVFP4 cold split or LRU admission");
    policy.Observe(0, 0, 0, 40, 40, false);
    policy.Finish();
    // Fixed GPU work takes 40 us, each upload 100 us, CPU work 60 us.
    // A 13 ms wakeup stall must not become an estimate of PCIe latency.
    // A first-poll hit taking 5 us must not charge the GPU path to CPU.
    for (int i = 0; i < 15; ++i)
        policy.Observe(4, 2, 120, 240, i == 0 ? 13240 : 245, i == 0);
    policy.Finish();
    Check(policy.CpuCount(4, 4) == 3 && policy.CpuCount(4, 1) == 1 &&
          policy.cpuUs == 60 && policy.transferUs == 100, "NVFP4 blocked join biased the split");
    Check(policy.CpuCount(1, 4) == 1 && policy.CpuCount(2, 4) == 2 &&
          policy.CpuCount(1, 4, 1) == 0 && policy.CpuCount(1, 4, 1, true) == 1 &&
          policy.CpuCount(1, 0) == 0, "NVFP4 single miss or all-CPU miss handling");
    for (int i = 0; i < 15; ++i) policy.Observe(4, 1, 60, 340, 1200, true);
    policy.Finish();
    Check(policy.CpuCount(4, 4) == 0 && policy.CpuCount(1, 4) == 0,
          "NVFP4 sustained CPU slowdown ignored");
    int probes = 0;
    for (int round = 0; round < 30 && policy.CpuCount(4, 4) == 0; ++round) {
        int pending = policy.probeCpu;
        int probesThisRound = 0;
        for (int i = 0; i < 18; ++i) {
            const int misses = (i + round) % 2 ? 4 : 0;
            const int cpu = policy.ApplyProbe(pending, misses, 0);
            probesThisRound += cpu;
            const double gpu = 40 + 100 * (misses - cpu);
            policy.Observe(misses, cpu, cpu * 60, gpu, gpu + 5, false);
        }
        Check(probesThisRound == int(policy.probeCpu), "NVFP4 probe missed a rotating layer or ran twice");
        probes += probesThisRound;
        policy.Finish();
    }
    Check(probes == 8 && policy.CpuCount(4, 4) == 3, "NVFP4 split did not recover within a short request");
    for (int i = 0; i < 15; ++i) policy.Observe(4, 1, 60, 70, 75, false);
    policy.Finish();
    Check(policy.CpuCount(4, 4) == 1, "NVFP4 faster link did not reduce CPU share");
    NVFP4SplitPolicy tie;
    for (int i = 0; i < 15; ++i) tie.Observe(3, 1, 80, 160, 161, false);
    tie.Finish();
    Check(tie.CpuCount(3, 4, 0) == 2 && tie.CpuCount(3, 4, 2) == 1,
          "NVFP4 recurring admission did not break a CPU/GPU tie");
    NVFP4SplitPolicy batched;
    for (int i = 0; i < 15; ++i) batched.Observe(3, 1, 100, 160, 161, false);
    for (int i = 0; i < 4; ++i) batched.Observe(3, 2, 155, 80, 155, true);
    batched.Finish();
    Check(batched.CpuCount(3, 4) == 2, "NVFP4 did not exploit lower batched CPU cost");
    NVFP4SplitPolicy singles;
    for (int sweep = 0; sweep < 16; ++sweep) {
        const int n = singles.CpuCount(1, 4);
        singles.Observe(0, 0, 0, 55, 55, false);
        singles.Observe(1, n, n * 75, n ? 55 : 275, n ? 75 : 275, n != 0);
        singles.Finish();
    }
    Check(singles.CpuCount(1, 4) == 1 && singles.CpuCount(2, 4) == 2 &&
          singles.transferUs == 220, "NVFP4 single-miss learning blocked");
    const NVFP4Reuse history{7, 0xB};
    Check(NVFP4Reuse::Sweep(1, 40) == 0 && NVFP4Reuse::Sweep(40, 40) == 0 &&
          NVFP4Reuse::Sweep(41, 40) == 1 && NVFP4Reuse::Sweep(80, 40) == 1,
          "last layer aged before the end of its sweep");
    Check(history.Recent(8) == 0x16 && history.Recent(23) == (0xBull << 16) &&
          history.Recent(70) == (1ull << 63) && history.Recent(71) == 0 &&
          NVFP4Reuse::Score(history.Recent(7)) == 12 &&
          NVFP4Reuse::Admit(1ull << 48, 0) && !NVFP4Reuse::Admit(1ull << 48, 1) &&
          !NVFP4Reuse::Admit(1, 0) && !NVFP4Reuse::Admit(3, 15) &&
          NVFP4Reuse::Admit(3, 0) && NVFP4Reuse::Admit(7, 0x7000),
          "NVFP4 frequency protection or aging failed");
    std::puts("PASS NVFP4 split policy, wakeup outlier, changed link rate and CPU recovery");
}

static void TestExpertExchange() {
    MoeExchangePlan plan;
    Check(!plan.Init(2, 32, 4, 4, 16), "no exchange scratch");
    Check(plan.Init(2, 32, 20, 4, 32) && plan.owners.size() == 16 &&
          plan.Valid(plan.homes, plan.owners), "exchange ownership initialization");
    auto broken = plan.homes;
    broken[12] = broken[13];
    Check(!plan.Valid(broken, plan.owners), "duplicate host location accepted");
    constexpr int layers = 2, experts = 32, hidden = 128, topk = 4;
    Data source[layers * experts * 2], original[layers * experts * 2];
    std::vector<std::vector<Data *>> tables(layers, std::vector<Data *>(2 + 2 * experts)), ref = tables;
    std::mt19937 rng(1919);
    for (int i = 0; i < layers * experts * 2; ++i) {
        const int layer = i / (2 * experts), pos = 2 + i % (2 * experts);
        for (auto *w : {&source[i], &original[i]}) {
            w->dataType = NVFP4_BLOCK_16_E4M3;
            w->UpdateUnitSize(); w->blockK = 1; w->blockM = 16;
            w->Resize({i % 2 ? hidden : hidden * 2, hidden});
            w->scales.assign(i % 2 ? 1 : 2, .02f + .0001f * i);
            w->Allocate(false);
        }
        for (size_t j = 0; j < source[i].GetBytes(); ++j)
            source[i].cpuData[j] = j < source[i].Count(0)/2 ? uint8_t(rng()) : uint8_t(42 + rng()%23);
        std::memcpy(original[i].cpuData, source[i].cpuData, source[i].GetBytes());
        tables[layer][pos] = &source[i]; ref[layer][pos] = &original[i];
    }
    SetMoeCudaCacheBytes(20 * 27776); // 20 compact records, of which four are scratch
    SetEnv("FASTLLM_MOE_EXCHANGE", "auto");
    SetEnv("FASTLLM_NVFP4_PIN_MB", "0");
    const std::vector<std::string> placement(layers, "cpu");
    auto stream = [&](int exclusive, bool downOnly) {
        auto load = BeginMoeExchangeLoad(placement, 0, experts, topk);
        Check(bool(load), "no exchange load plan");
        int moved = 0;
        for (int e = experts - 1; e >= 0; --e) for (int t = 0; t < layers; ++t) {
            for (int part = 1; part >= int(downOnly); --part) {
                auto &w = *tables[t][2 + e * 2 + part];
                bool uploaded = StageMoeExchangeWeight(*load, t, e, part != 0, w);
                Check(uploaded == (e * layers + t < exclusive) && uploaded == !w.cpuData,
                      "incorrect streamed ownership");
                moved += uploaded;
            }
        }
        Check(moved == exclusive * (downOnly ? 1 : 2), "streamed expert count");
        return load;
    };
    auto unsupported = placement;
    unsupported.back() = "disk";
    auto cancelled = stream(16, false);
    Check(HostNVFP4Graph::PrepareExchange(tables, unsupported, 0, topk, cancelled.get()).empty(),
          "mixed disk exchange");
    auto disabled = stream(16, true);
    SetEnv("FASTLLM_MOE_EXCHANGE", "0");
    Check(HostNVFP4Graph::PrepareExchange(tables, placement, 0, topk, disabled.get()).empty(),
          "disabled exchange mounted after staging");
    SetEnv("FASTLLM_MOE_EXCHANGE", "auto");
    auto rollback = stream(16, true);
    Check(!PrepareMoeExchange(tables, placement, 0, topk, rollback.get()), "unmapped exchange mounted");
    for (size_t i = 0; i < sizeof(source)/sizeof(Data); ++i)
        Check(source[i].cpuData && !IsMoeExchangeWeight(&source[i]) &&
              !std::memcmp(source[i].cpuData,original[i].cpuData,source[i].GetBytes()),
              "failed mount lost original expert bytes");
    SetEnv("FASTLLM_NVFP4_PIN_MB", "auto");
    const std::pair<const char *, bool> cases[] = {
        {"auto", true}, {"5", true}, {"5", false}, {"3", true}, {"16", true}};
    for (const auto &[limit, promptContainsRoute] : cases) {
        // With CPU routing disabled, every cold replay must swap the
        // specified experts, regardless of the measured service times.
        const bool gpuOnly = !std::strcmp(limit, "16");
        const bool promptCase = limit[0] == '5';
        SetEnv("FASTLLM_NVFP4_CPU_SPLIT", gpuOnly ? "0" : "1");
        SetEnv("FASTLLM_MOE_EXCHANGE", limit);
        auto load = limit[0] == 'a' ? stream(16, false) : limit[0] == '5' ? stream(5, true) : nullptr;
        Check(HostNVFP4Graph::PrepareExchange(tables, placement, 0, topk, load.get()) == std::vector<bool>(layers, true),
              "exchange preparation failed");
        for (auto &w : source) Check(!w.cpuData && IsMoeExchangeWeight(&w), "exchange still has CPU shadow");
        {
            Data x(FLOAT32, {1,hidden}, std::vector<float>(hidden,.25f));
            ToDataTypeForceCPU(x, FLOAT16);
            Data ids(fastllm::INT32,{1,topk}), scores(FLOAT32,{1,topk},std::vector<float>{.2f,.3f,.4f,.1f});
            ids.Allocate();
            for (auto *t : {&x,&ids,&scores}) t->ToDevice(CUDA,std::vector<int>{0});
            Data expected[layers], got[layers];
            HostNVFP4Graph baseline, exchange;
            if (promptCase) {
                // Two chunks before graph creation. The second layer touches
                // all 32 experts and evicts the first layer's four hot keys.
                constexpr int rows = 8;
                Data bx(FLOAT32, {rows, hidden}, std::vector<float>(rows * hidden, .25f));
                Data bi(fastllm::INT32, {rows, topk}), bs(FLOAT32, {rows, topk},
                    std::vector<float>(rows * topk, .25f)), out;
                ToDataTypeForceCPU(bx, FLOAT16);
                bi.Allocate();
                for (auto *u : {&bx, &bi, &bs}) u->ToDevice(CUDA, std::vector<int>{0});
                for (int chunk = 0; chunk < 2; ++chunk) for (int t = 0; t < layers; ++t) {
                    int32_t keys[rows * topk];
                    for (int i = 0; i < rows * topk; ++i)
                        keys[i] = t ? i : (chunk ? 8 : (promptContainsRoute ? 24 : 16)) + i % topk;
                    Check(cudaMemcpy(bi.cudaData, keys, sizeof(keys), cudaMemcpyHostToDevice) == cudaSuccess,
                          "prompt routing input");
                    Check(RunHybridMoe(bx, bi, bs, out, tables[t].data(), int(tables[t].size()), t),
                          "pre-graph prompt history");
                }
            }
            for (int t=0;t<layers;++t) {
                Check(baseline.Prepare(t,ref[t],x,ids,scores,expected[t]), "exchange reference graph");
                auto child = static_cast<cudaGraph_t>(exchange.Prepare(t,tables[t],x,ids,scores,got[t]));
                Check(child, "exchange capture");
                if (gpuOnly) {
                    size_t nodes = 0;
                    Check(cudaGraphGetNodes(child, nullptr, &nodes) == cudaSuccess && nodes <= 4,
                          "exchange needs an extra metadata launch");
                }
            }
            // Match a composed graph's final segment: an independent user of
            // the main stream, with all weight exchanges joined on return.
            int *marker = nullptr;
            cudaGraph_t sibling = nullptr;
            cudaGraphExec_t forked[layers]{};
            cudaGraph_t tail = nullptr;
            cudaGraphExec_t replay = nullptr;
            Check(cudaMalloc(reinterpret_cast<void **>(&marker), sizeof(int)) == cudaSuccess, "exchange marker");
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                  cudaMemsetAsync(marker, 0x27, sizeof(int), cudaStreamPerThread) == cudaSuccess &&
                  cudaStreamEndCapture(cudaStreamPerThread, &sibling) == cudaSuccess, "independent sibling capture");
            for (int t = 0; t < layers; ++t) {
                auto graph = static_cast<cudaGraph_t>(exchange.ParallelChild(t, sibling));
                size_t roots = 0;
                Check(graph && graph == exchange.ParallelChild(t, sibling) &&
                      cudaGraphGetRootNodes(graph, nullptr, &roots) == cudaSuccess && roots == 2 &&
                      cudaGraphInstantiateWithFlags(&forked[t], graph, 0) == cudaSuccess, "parallel expert roots");
            }
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                  "exchange tail capture");
            exchange.OverlapCacheUpdate([&]() {
                Check(cudaMemsetAsync(marker, 0x41, sizeof(int), cudaStreamPerThread) == cudaSuccess,
                      "independent graph tail");
            });
            Check(cudaStreamEndCapture(cudaStreamPerThread, &tail) == cudaSuccess && tail &&
                  cudaGraphInstantiateWithFlags(&replay, tail, 0) == cudaSuccess,
                  "exchange tail graph");
            for (int round=0; round<52; ++round) {
                int t=round%layers;
                int32_t route[topk];
                for (int i=0; i<topk; ++i) route[i]=((round/2)*7+5*i)%experts;
                // During calibration two of four misses run on CPU (scores
                // .1 and .2). Revisit both pairs in one layer. Two demand
                // refills and two promotions should make the next pass hot.
                const bool repeated = limit[0] == 'a' && round <= 6;
                const bool promptReplay = promptCase && round < 2;
                if (promptReplay) {
                    t = 0;
                    for (int i = 0; i < topk; ++i) route[i] = 24 + i;
                }
                if (repeated) {
                    const int32_t pairs[topk] = {8, 11, 12, 15};
                    for (int i = 0; i < topk; ++i)
                        route[i] = t ? 4 + i : round < 4 ? 8 + 2 * round + i : pairs[i];
                }
                // Alternate a full exchange with an all-hit replay on each
                // layer. Small payloads leave most of the copy CTAs idle.
                if (gpuOnly) for (int i=0; i<topk; ++i)
                    route[i] = (((round / (2 * layers)) * topk) + 16 + i) % experts;
                if (round==23) route[1]=route[0];
                Check(cudaMemcpy(ids.cudaData,route,sizeof(route),cudaMemcpyHostToDevice)==cudaSuccess,"exchange ids");
                Check(baseline.Launch(t),"exchange reference");
                baseline.Finish();
                uint64_t before[8], after[8];
                if ((repeated && !t) || promptReplay)
                    Check(fastllm_moe_cuda_cache_phase_stats(0, 0, before), "exchange route counters");
                if ((round / layers) % 2) {
                    exchange.WakeForReplay();
                    Check(cudaGraphLaunch(forked[t], cudaStreamPerThread) == cudaSuccess, "parallel expert replay");
                    int independent = 0;
                    Check(cudaMemcpyAsync(&independent, marker, sizeof(int), cudaMemcpyDeviceToHost,
                                          cudaStreamPerThread) == cudaSuccess &&
                          cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && independent == 0x27272727,
                          "parallel graph lost shared branch");
                } else Check(exchange.Launch(t),"exchange replay");
                Check(cudaGraphLaunch(replay, cudaStreamPerThread)==cudaSuccess, "exchange tail replay");
                exchange.Finish();
                if (promptReplay) {
                    Check(fastllm_moe_cuda_cache_phase_stats(0, 0, after), "prompt replay counters");
                    if (!round) {
                        Check(after[3] - before[3] == topk && after[5] - before[5] == 2,
                              "prompt did not force two CPU misses");
                    } else {
                        // With a full cache, first-touch demand uploads use
                        // nonresident scratch. Only recurring keys can stay.
                        Check(after[2] - before[2] == (promptContainsRoute ? topk : 0), "prompt history lost or leaked");
                    }
                }
                if (repeated && !t) {
                    Check(fastllm_moe_cuda_cache_phase_stats(0, 0, after), "exchange replay counters");
                    if (round < 6)
                        Check(after[5] - before[5] == 2 && after[3] - before[3] == topk,
                              "expected two CPU routes and two demand refills");
                    else
                        Check(after[2] - before[2] == topk, "missed a second promotion from the same layer");
                }
                auto a=Read(expected[t]), b=Read(got[t]);
                for (int j=0;j<hidden;++j)
                    Check(std::abs(a[j]-b[j])<.0005f,"exchange replay differs from immutable weights");
                if (round==12 || round==32) {
                    constexpr int rows = 11;
                    Data bx(FLOAT32,{rows,hidden},std::vector<float>(rows*hidden,.25f)), bi(fastllm::INT32,{rows,topk});
                    Data bs(FLOAT32,{rows,topk}), out;
                    ToDataTypeForceCPU(bx,FLOAT16); bi.Allocate(); bs.Allocate();
                    const float factors[] = {.2f,.3f,.4f,.1f};
                    for (int j=0;j<rows;++j) {
                        std::memcpy(bi.cpuData+j*sizeof(route),route,sizeof(route));
                        std::memcpy(bs.cpuData+j*sizeof(factors),factors,sizeof(factors));
                    }
                    for (auto *u : {&bx,&bi,&bs}) u->ToDevice(CUDA,std::vector<int>{0});
                    int callbacks = 0;
                    Check(RunHybridMoe(bx,bi,bs,out,tables[t].data(),int(tables[t].size()),t,
                                       [&] { ++callbacks; }) && callbacks == 1, "exchange prefill");
                    auto c=Read(out);
                    for (int j=0;j<rows*hidden;++j)
                        Check(c[j]==a[j%hidden],"exchange prefill differs from reference");
                }
            }
            int value = 0;
            Check(cudaMemcpy(&value, marker, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  value == 0x41414141, "lost tail work");
            cudaGraphExecDestroy(replay);
            cudaGraphDestroy(tail);
            for (auto exec : forked) cudaGraphExecDestroy(exec);
            cudaGraphDestroy(sibling);
            cudaFree(marker);
        }
        FastllmCudaReleaseMoeCache(tables[0].data(), int(tables[0].size()));
        for (size_t i=0;i<sizeof(source)/sizeof(Data);++i)
            Check(source[i].cpuData && !std::memcmp(source[i].cpuData,original[i].cpuData,source[i].GetBytes()),
                  "exchange release lost original expert bytes");
    }
    SetMoeCudaCacheBytes(0);
    SetEnv("FASTLLM_MOE_EXCHANGE", nullptr); SetEnv("FASTLLM_NVFP4_PIN_MB", nullptr);
    SetEnv("FASTLLM_NVFP4_CPU_SPLIT", nullptr);
    std::puts("PASS expert exchange, cross-layer graph replay, tiled prefill, rollback and byte-exact restore");
}

template<int topk = 4>
static void TestNVFP4SplitGraph(int hidden, int cacheMiB, const char *pinMiB, bool conflict = false,
                                int inter = 0, DataType activation = FLOAT16, bool offsetInput = false) {
    if (!HostNVFP4DecodeSupported(activation)) return;
    if (!inter) inter = hidden;
    constexpr int experts = 32;
    static_assert(topk == 4 || topk == 8);
    std::vector<uint8_t> sharedPage;
    Data storage[experts * 2];
    std::vector<Data *> weights(2 * (experts + 1), nullptr);
    std::mt19937 rng(719);
    for (int i = 0; i < experts * 2; ++i) {
        Data &w = storage[i];
        w.dataType = NVFP4_BLOCK_16_E4M3;
        w.UpdateUnitSize();
        w.blockK = 1;
        w.blockM = 16;
        w.Resize({i % 2 ? hidden : inter * 2, i % 2 ? inter : hidden});
        w.scales = i % 2 ? std::vector<float>{.03125f} : std::vector<float>{.025f, .04f};
        if (i == 0) {
            // The next ordinary upload starts on the weight's final page,
            // then crosses the page boundary. Registering trailing heap
            // padding would make this copy fail with cudaErrorInvalidValue.
            sharedPage.resize(w.GetBytes() + 16384);
            auto page = (reinterpret_cast<uintptr_t>(sharedPage.data()) + 4095) & ~uintptr_t(4095);
            w.cpuData = reinterpret_cast<uint8_t *>(page + 144);
            w.isFake = true;
        } else {
            w.Allocate(false);
        }
        const size_t packed = w.Count(0) / 2;
        for (size_t j = 0; j < packed; ++j) w.cpuData[j] = uint8_t(rng());
        for (size_t j = packed; j < w.GetBytes(); ++j) w.cpuData[j] = uint8_t(42 + rng() % 23);
        weights[2 + i] = &w;
    }
    std::vector<float> activations(hidden, .25f);
    // Vary signs and magnitudes across the eight nibbles in each word.
    if (activation == FLOAT32 && hidden == 2048 && inter == 512)
        for (float &v : activations) v = (int(rng() % 2049) - 1024) / 4096.f;
    if (offsetInput) activations.insert(activations.begin(), 4, 0.0f);
    Data source(FLOAT32, {1, int(activations.size())}, activations);
    if (activation != FLOAT32) ToDataTypeForceCPU(source, activation);
    const std::vector<float> routeWeights = topk == 4 ? std::vector<float>{.23f,.5f,.1f,.17f} :
        std::vector<float>{.21f,.19f,.15f,.14f,.12f,.09f,.06f,.04f};
    Data ids(fastllm::INT32, {1, topk}), scores(FLOAT32, {1, topk}, routeWeights);
    ids.Allocate();
    for (auto *t : {&source, &ids, &scores}) t->ToDevice(CUDA, std::vector<int>{0});
    Data view;
    if (offsetInput) {
        view.FakeFrom(source, 4 * sizeof(float));
        view.Resize({1, hidden});
        Check(activation == FLOAT32 && (uintptr_t(view.cudaData) & 31) == 16, "NVFP4 offset input alignment");
    }
    Data &x = offsetInput ? view : source;
    Data expected, got;
    HostNVFP4Graph gpu;
    Check(gpu.Prepare(0, weights, x, ids, scores, expected), "NVFP4 reference graph unavailable");
    struct ForeignRegistration {
        void *ptr = nullptr;
        ~ForeignRegistration() { if (ptr) cudaHostUnregister(ptr); }
    } foreign;
    if (conflict) {
        // The cache must leave this allocation alone and stage its expert.
        if (cudaHostRegister(storage[0].cpuData, storage[0].GetBytes(), cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            std::puts("SKIP NVFP4 registration conflict: host registration unavailable");
            return;
        }
        foreign.ptr = storage[0].cpuData;
    }
    SetEnv("FASTLLM_NVFP4_CPU_SPLIT", "1");
    SetEnv("FASTLLM_NVFP4_PIN_MB", pinMiB);
    SetMoeCudaCacheBytes(cacheMiB << 20);
    FastllmCudaMoeCacheLayer layer{weights.data(), int(weights.size())};
    if (hidden == 128 && !pinMiB) {
        Check(FastllmCudaCanBorrowHostMoeLayer(layer), "standard compact table was rejected");
        layer.swigluLimit = 10.f;
        Check(!FastllmCudaCanBorrowHostMoeLayer(layer), "clipped SwiGLU selected ordinary split");
        Check(FastllmCudaPrepareMoeCache(&layer, 1), "clipped cache registration");
        HostNVFP4Graph clipped;
        Check(!clipped.Prepare(0, weights, x, ids, scores, got), "unclipped child accepted clipped weights");
        FastllmCudaReleaseMoeCache(weights.data(), int(weights.size()));
        layer.swigluLimit = 0;
        storage[experts * 2 - 1].multiDeviceData = true;
        Check(!FastllmCudaCanBorrowHostMoeLayer(layer), "sharded final expert accepted");
        storage[experts * 2 - 1].multiDeviceData = false;

        int active[topk];
        for (int i = 0; i < topk; ++i) active[i] = i;
        Check(cudaMemcpy(ids.cudaData, active, sizeof(active), cudaMemcpyHostToDevice) == cudaSuccess,
              "copy snapshot routes");
        Check(gpu.Launch(0), "snapshot reference replay");
        gpu.Finish();
        const auto reference = Read(expected);
        layer.qwen38FlashNext = true;
        Check(FastllmCudaPrepareMoeCache(&layer, 1), "snapshot registration");
        Check(!FastllmCudaMoeCacheBorrowsCompactWeights(weights.data(), int(weights.size())),
              "snapshot claimed live storage");
        auto &gate = storage[0];
        std::vector<uint8_t> saved(gate.cpuData, gate.cpuData + gate.GetBytes());
        std::memset(gate.cpuData, 0, saved.size());
        Data activationBuffer, snapshotOutput;
        Check(FastllmCudaMergeMOECache(x, activationBuffer, snapshotOutput, weights.data(), int(weights.size()),
              static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk), "snapshot decode");
        const auto actual = Read(snapshotOutput);
        std::memcpy(gate.cpuData, saved.data(), saved.size());
        FastllmCudaReleaseMoeCache(weights.data(), int(weights.size()));
        layer.qwen38FlashNext = false;
        Check(actual == reference, "snapshot read modified source weights");
        std::puts("PASS NVFP4 layout eligibility and independent snapshot");
    }
    if (hidden == 2048) {
        MoeModel model;
        model.block_cnt = 1;
        model.moeDeviceMap = {{"cpu", 1}};
        Check(model.PrepareMoeCudaCache({weights}), "generic MoeModel host cache registration");
    } else {
#ifdef USE_NUMAS
        Check(FastllmCudaPrepareMoeCacheWithBudgets(&layer, 1, {}, true, {}, false,
              FastllmCompactHostWeights::BorrowImmutable), "immutable host cache registration");
#else
        HybridMoeCachePlan plan(conflict ? HybridMoeMath::Qwen38FlashNext : HybridMoeMath::Standard);
        plan.Add(weights, "cpu");
        Check(plan.Prepare({}, true), "hybrid planner host cache registration");
#endif
    }
    Check(FastllmCudaMoeCacheBorrowsCompactWeights(weights.data(), int(weights.size())), "host storage was copied");
#ifdef USE_NUMAS
    Check(!CanRunHostMoe({{"weights", reinterpret_cast<Data *>(weights.data())}},
                         {{"weights___batch", int(weights.size())}}),
          "CPU fallback may repack live graph weights");
#endif
    struct Release {
        std::vector<Data *> &w;
        ~Release() {
            FastllmCudaReleaseMoeCache(w.data(), int(w.size()));
            SetMoeCudaCacheBytes(0);
            SetEnv("FASTLLM_NVFP4_CPU_SPLIT", nullptr);
            SetEnv("FASTLLM_NVFP4_PIN_MB", nullptr);
        }
    } release{weights};
    HostNVFP4Graph hybrid;
    Check(hybrid.Prepare(0, weights, x, ids, scores, got), "NVFP4 hybrid graph unavailable");
    void *scratch = nullptr;
    Check(cudaMalloc(&scratch, 8192) == cudaSuccess, "neighbor upload workspace");
    auto *neighbor = storage[0].cpuData + storage[0].GetBytes() + 64;
    const auto upload = cudaMemcpy(scratch, neighbor, 8192, cudaMemcpyHostToDevice);
    cudaFree(scratch);
    Check(upload == cudaSuccess, "NVFP4 mapping captured adjacent host data");
    uint64_t before[8], after[8];
    Check(fastllm_moe_cuda_cache_phase_stats(0, 0, before), "initial split counters");
    uint64_t cpuRoutes = before[5];
    int exactReplays = 0;
    const bool wide = activation == FLOAT32 && hidden == 2048 && inter == 512;
    // Preserve the original six replays, then interleave one-shot and
    // recurring misses through a full cache.
    constexpr int rounds = 34;
    for (int n = 0; n < rounds; ++n) {
        int active[topk];
        const int group = n < 6 ? std::min(n, 3) :
            (n < 10 || (n - 6) % 4 == 0 ? 0 : 1 + (n - 7) % (experts / topk - 1));
        for (int j = 0; j < topk; ++j) active[j] = group * topk + j;
        Check(cudaMemcpy(ids.cudaData, active, sizeof(active), cudaMemcpyHostToDevice) == cudaSuccess, "copy routes");
        Check(gpu.Launch(0), "launch reference graph");
        gpu.Finish();
        Check(hybrid.Launch(0), "launch hybrid graph");
        hybrid.Finish();
        const auto a = Read(expected), b = Read(got);
        if (wide) {
            Check(fastllm_moe_cuda_cache_phase_stats(0, 0, after), "wide split replay counters");
            if (cpuRoutes == after[5]) {
                // The split graph's vectorized Gate/Up, Down and Join must
                // agree exactly with the ordinary GPU graph on GPU-only steps.
                Check(!std::memcmp(a.data(), b.data(), hidden * sizeof(float)), "wide NVFP4 GPU replay changed bits");
                ++exactReplays;
            }
            cpuRoutes = after[5];
        }
        double maxDiff = 0, energy = 0, error = 0;
        bool within = true;
        int worst = 0;
        for (int j = 0; j < hidden; ++j) {
            const double d = std::abs(a[j] - b[j]);
            Check(std::isfinite(d), "nonfinite NVFP4 replay");
            // CPU and GPU reduce the dot product in different orders.
            // Above magnitude 1 the spacing of FP16 exceeds 0.0005.
            const double magnitude = std::max(std::abs(a[j]), std::abs(b[j]));
            const double ulp = magnitude >= 1 ? std::ldexp(1., std::ilogb(magnitude) - 10) : 0;
            within &= d < .0005 || (activation == FLOAT16 && n >= 6 && d <= ulp);
            if (d > maxDiff) { maxDiff = d; worst = j; }
            energy += a[j] * a[j];
            error += d * d;
        }
        if (!within || error > energy * 3.6e-7)
            std::printf("NVFP4 mismatch hidden=%d round=%d group=%d idx=%d ref=%g got=%g max=%g rel=%g\n",
                hidden, n, group, worst, a[worst], b[worst], maxDiff, std::sqrt(error / energy));
        Check(within && error <= energy * 3.6e-7, "NVFP4 CPU/GPU graph result differs from GPU");
    }
    Check(fastllm_moe_cuda_cache_phase_stats(0, 0, after), "final split counters");
    if (wide) {
        Check(exactReplays > 0, "no GPU-only wide NVFP4 replay");
        std::printf("PASS NVFP4 2048x512 top-%d%s, %d GPU-only replays bitwise equal\n",
                    topk, offsetInput ? " +16B" : "", exactReplays);
    }
    Check(after[1] - before[1] == rounds * topk && after[5] > before[5] && after[4] > before[4] &&
          after[2] > before[2], "NVFP4 replay did not exercise CPU routes, GPU routes and cache hits");
    for (const auto &w : storage) Check(w.cpuNVFP4Scales.empty(), "NVFP4 split expanded host scales");
    std::puts("PASS NVFP4 split graph, cache hits, CPU/GPU routes and compact scale storage");
}
// Mount two independent caches before running either one. A prompt longer than
// the borrowed scratch capacity must tile without losing the evicted payloads.
static void TestExchangePromptOwners(int deviceCount) {
    constexpr int layers = 4, experts = 128, hidden = 128, topk = 4, rows = 197;
    struct Owner {
        std::vector<Data> weights;
        std::vector<std::vector<Data *>> tables;
        Owner() : weights(layers * experts * 2), tables(layers, std::vector<Data *>(2 + 2 * experts)) {}
    };
    std::vector<Owner> owners(std::min(2, deviceCount));
    SetEnv("FASTLLM_MOE_EXCHANGE", "auto");
    SetMoeCudaCacheBytes(160 * 27776);
    for (int d = 0; d < int(owners.size()); ++d) {
        FastllmCudaSetDevice(d);
        auto &owner = owners[d];
        for (int i = 0; i < int(owner.weights.size()); ++i) {
            auto &w = owner.weights[i];
            w.dataType = NVFP4_BLOCK_16_E4M3;
            w.UpdateUnitSize();
            w.blockK = 1;
            w.blockM = 16;
            w.Resize({i % 2 ? hidden : 2 * hidden, hidden});
            w.scales.assign(i % 2 ? 1 : 2, (1 + (i + d) % 5) / 1024.f);
            w.Allocate(false);
            std::memset(w.cpuData, 0x11 * (1 + (i + d) % 7), w.Count(0) / 2);
            std::memset(w.cpuData + w.Count(0) / 2, 0x38, w.GetBytes() - w.Count(0) / 2);
            owner.tables[i / (2 * experts)][2 + i % (2 * experts)] = &w;
        }
        Check(PrepareMoeExchange(owner.tables, std::vector<std::string>(layers, "cpu"), d, topk),
              "cannot mount independent exchange owner");
    }
    for (int d = int(owners.size()) - 1; d >= 0; --d) {
        FastllmCudaSetDevice(d);
        auto &owner = owners[d];
        for (auto dtype : {FLOAT32, FLOAT16}) {
            std::vector<float> values(rows * hidden);
            for (int i = 0; i < int(values.size()); ++i)
                values[i] = float(1 + i % 17) / 16;
            Data x(FLOAT32, {rows, hidden}, values), ids(INT32, {rows, topk}),
                scores(FLOAT32, {rows, topk}, std::vector<float>(rows * topk, .25f)), out;
            ToDataTypeForceCPU(x, dtype);
            ids.Allocate();
            auto keys = reinterpret_cast<int32_t *>(ids.cpuData);
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < topk; ++k) {
                    const int i = r * topk + k;
                    keys[i] = (r % 11 == 0 || i % 5 == 0) ? -1 : i % experts;
                }
            for (Data *v : {&x, &ids, &scores})
                v->ToDevice(CUDA, std::vector<int>{d});
            for (auto &table : owner.tables) {
                Check(RunMoeExchange(x, ids, scores, out, table.data(), int(table.size())),
                      "grouped exchange prompt");
                const auto got = Read(out);
                Data fallback;
                Check(RunCachedMoeRows(x, ids, scores, fallback, table.data(), int(table.size()), 0),
                      "rank-local prompt fallback");
                const auto ref = Read(fallback);
                double error = 0, energy = 0;
                for (int r = 0; r < rows; ++r) {
                    for (int h = 0; h < hidden; ++h) {
                        const int i = r * hidden + h;
                        if (r % 11 == 0)
                            Check(ref[i] == 0 && got[i] == 0, "nonlocal experts contributed to this rank");
                        const double diff = got[i] - ref[i];
                        error += diff * diff;
                        energy += double(ref[i]) * ref[i];
                    }
                }
                Check(energy > 0 && error < energy * (dtype == FLOAT32 ? 1.e-8 : 1.e-5),
                      "grouped exchange differs from row reference");
            }
        }
        FastllmCudaReleaseMoeCache(owner.tables[0].data(), int(owner.tables[0].size()));
        for (int i = 0; i < int(owner.weights.size()); ++i) {
            const auto &w = owner.weights[i];
            Check(w.cpuData && w.cpuData[0] == 0x11 * (1 + (i + d) % 7), "exchange restored wrong expert");
        }
    }
    SetMoeCudaCacheBytes(0);
    SetEnv("FASTLLM_MOE_EXCHANGE", nullptr);
    FastllmCudaSetDevice(0);
    std::printf("PASS grouped exchange prompt on %zu independent GPU owner(s)\n", owners.size());
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    SetThreads(4);
    TestHostMoeWakeup();
    TestHostMoeRows();
    TestNVFP4SplitPolicy();
    TestExpertExchange();
    TestExchangePromptOwners(devices);
    TestNVFP4SplitGraph(128, 1, nullptr);
    // Misaligned gate and a half-full last tile in the down matrix.
    TestNVFP4SplitGraph(128, 1, "auto");
    // Multi-chunk gate/down records with a partial last tile. Replaying
    // the last routes exercises the zero-miss path after staged refills.
    TestNVFP4SplitGraph(768, 16, "0");
    // A 2 MiB cap allows at most two of these ~972 KiB experts. Exercise
    // mixed requests as well as uncapped and staging-only replay.
    TestNVFP4SplitGraph(768, 16, "2");
    TestNVFP4SplitGraph(768, 16, "auto");
    TestNVFP4SplitGraph(768, 16, "64", true);
    // Aligned FP32 routed activations use the vectorized 2048x512
    // expert pair. The immutable reference uses the generic GPU path.
    TestNVFP4SplitGraph(2048, 28, "auto", false, 512, FLOAT32);
    TestNVFP4SplitGraph<8>(2048, 28, "auto", false, 512, FLOAT32);
    // A 16-byte offset is valid for float4, but not for ld.global.v8.b32.
    TestNVFP4SplitGraph<8>(2048, 28, "auto", false, 512, FLOAT32, true);
    std::puts("ALL_PASS host NVFP4 graph");
}
