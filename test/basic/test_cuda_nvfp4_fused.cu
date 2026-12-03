#include "fastllm.h"
#include "executor.h"
#include "devices/cuda/fastllm-awq-sm70.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-nvfp4-fused.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
using namespace fastllm;
static bool expectFused = true;
void Check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
void Require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
std::vector<half> Read(Data &d) {
    std::vector<half> v(d.Count(0));
    Check(cudaMemcpy(v.data(), d.cudaData, v.size() * 2, cudaMemcpyDeviceToHost));
    return v;
}
void Upload(Data &d, const std::vector<half> &v) {
    Check(cudaMemcpy(d.cudaData, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
}
uint16_t Bits(half h) {
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
half Half(uint16_t b) {
    half h;
    memcpy(&h, &b, 2);
    return h;
}
void Run(bool gate, int n, int k, bool profitable = true, int batch = 1, bool eagerOnly = false) {
    const bool useFusion = expectFused && profitable;
    int out = gate ? n / 2 : n, groups = k / 16;
    printf("SHAPE gate=%d N=%d K=%d batch=%d\n", gate, n, k, batch);
    const int outputCount = batch * out, inputCount = batch * k;
    const float common = .000371f;
    std::vector<uint8_t> raw(size_t(n) * groups * 12);
    for (int r = 0; r < n; ++r)
        for (int g = 0; g < groups; ++g) {
            auto p = raw.data() + (size_t(r) * groups + g) * 12;
            for (int j = 0; j < 8; ++j)
                p[j] = uint8_t((r * 31 + g * 43 + j * 59 + (r * g) % 113) & 255);
            __nv_fp8_e4m3 sc;
            sc.__x = uint8_t((r + g * 7) % 127);
            float effective = common * float(sc);
            memcpy(p + 8, &effective, 4);
        }
    Data w(NVFP4_BLOCK_16, {n, k});
    w.blockM = 16;
    w.blockK = 1;
    w.weightType = WeightType::LINEAR;
    w.scales = {common};
    w.Allocate();
    memcpy(w.cpuData, raw.data(), raw.size());
    Data x(FLOAT16, {batch, 1, k}, std::vector<float>(inputCount, .01f)),
        y(FLOAT16, {batch, 1, out}, std::vector<float>(outputCount, 0)),
        ref(FLOAT16, {batch, 1, out}, std::vector<float>(outputCount, 0)), middle(FLOAT16), empty;
    middle.dataDevice = DataDevice::CUDA;
    middle.dataDeviceIds = {0};
    for (Data *d : {&w, &x, &y, &ref})
        d->ToDevice(CUDA, std::vector<int>{0});
    auto can = [&]() { return FastllmCudaNvfp4FusedCanRun(x, w, empty, y, gate); };
    auto block = [&](Data &o) {
        return gate ? CudaNvfp4LinearSwigluBlock(x, w, empty, middle, o)
                    : CudaNvfp4LinearAddBlock(x, w, empty, middle, o);
    };
    Require(!can(), "unprepared weight admitted");
    FastllmCudaSetNcclForceSync(true);
    if (batch > 8) { x.Resize({1, 1, k}); y.Resize({1, 1, out}); }
    Require(!block(y), "cold weight unexpectedly fused");
    Check(cudaDeviceSynchronize());
    if (batch > 8) {
        x.Resize({batch, 1, k}); y.Resize({batch, 1, out});
        Require(!block(y), "large batch fused during warmup");
        Check(cudaDeviceSynchronize());
    }
    FastllmCudaSetNcclForceSync(false);
    Require(FastllmCudaHasNVFP4MarlinLayout(w), "repack failed");
    Require(can() == useFusion, "prepared weight availability incorrect");
    auto flag = gate ? "FASTLLM_CUDA_NVFP4_SWIGLU" : "FASTLLM_CUDA_NVFP4_ADD";
    setenv(flag, "0", 1);
    Require(!can(), "disable flag ignored");
    setenv(flag, "1", 1);
    if (gate && batch > 1 && useFusion) {
        unsetenv("FASTLLM_CUDA_NVFP4_SWIGLU_MULTIROW");
        Require(can(), "multirow fusion disabled by default");
        for (const char *disabled : {"0", "false"}) {
            setenv("FASTLLM_CUDA_NVFP4_SWIGLU_MULTIROW", disabled, 1);
            Require(!can(), "multirow disable ignored");
        }
        setenv("FASTLLM_CUDA_NVFP4_SWIGLU_MULTIROW", "1", 1);
    }
    auto old = x.dataType;
    x.dataType = BFLOAT16;
    Require(!can(), "BF16 admitted");
    x.dataType = old;
    x.Resize({9, k});
    Require(!can(), "batch9 admitted");
    x.Resize({batch, 1, k});
    w.blockM = 32;
    Require(!can(), "wrong block size admitted");
    w.blockM = 16;
    Data bias(FLOAT32, {n});
    Require(!FastllmCudaNvfp4FusedCanRun(x, w, bias, y, gate), "bias admitted");
    // CanRun must neither touch residual storage nor admit aliased buffers.
    auto before = Read(y);
    void *saved = y.cudaData;
    y.cudaData = x.cudaData;
    Require(!can(), "input/output alias admitted");
    y.cudaData = saved;
    if (batch > 1) {
        y.cudaData = static_cast<char *>(saved) + 2;
        Require(!can(), "unaligned residual admitted");
        y.cudaData = saved;
    }
    auto afterCan = Read(y);
    Require(memcmp(before.data(), afterCan.data(), outputCount * 2) == 0, "CanRun changed output");
    std::vector<uint8_t> packed(size_t(n) * k * 9 / 16), packedAfter(packed.size());
    Check(cudaMemcpy(packed.data(), w.cudaData, packed.size(), cudaMemcpyDeviceToHost));
    std::vector<half> hx(inputCount), res(outputCount);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (!eagerOnly) {
        Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        Require(block(y) == useFusion, "graph dispatch incorrect");
        Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < inputCount; ++i)
            hx[i] = half(.15f * sinf(i * .017f + step * .7f));
        for (int i = 0; i < outputCount; ++i)
            res[i] = half(.2f * cosf(i * .013f + step));
        Upload(x, hx);
        Upload(y, res);
        Upload(ref, res);
        setenv(flag, "0", 1);
        Require(!block(ref), "disabled block fused");
        setenv(flag, "1", 1);
        if (eagerOnly) Require(block(y) == useFusion, "eager dispatch incorrect");
        else Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaDeviceSynchronize());
        auto a = Read(y), b = Read(ref);
        double se = 0, sr = 0;
        float max = 0;
        int mismatches = 0;
        for (int i = 0; i < outputCount; ++i) {
            float av = float(a[i]), bv = float(b[i]);
            Require(std::isfinite(av) && std::isfinite(bv), "nonfinite output");
            se += (av - bv) * (av - bv);
            sr += bv * bv;
            max = fmaxf(max, fabsf(av - bv));
            mismatches += Bits(a[i]) != Bits(b[i]);
        }
        double rel = sqrt(se / (sr + 1e-30));
        printf("gate=%d replay=%d fallback_rel_rms=%.9g max_abs=%.9g\n", gate, step, rel, max);
        if (eagerOnly) printf("BITWISE mismatches=%d/%d\n", mismatches, outputCount);
        Require(rel < .003, "fallback disagreement");
        if (gate && batch > 1 && useFusion) {
            int major = 0, minor = 0;
            Check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
            Check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
            if (major * 10 + minor == 120) {
                // Gate/up pairing changes the SM120 split-K partition. Allow
                // its FP32 reduction rounding while keeping a tighter bound
                // than the independent CPU reference below. The separate
                // paired-partition oracle also checks FP16 post-ops exactly.
                Require(rel < .0001, "SM120 paired split-K disagreement");
            } else {
                Require(rel < .00002, "multirow fusion rounding disagreement");
                if (k == 5120 && (n == 17408 || n == 34816))
                    Require(mismatches == 0, "model-shape fixture changed bits");
            }
        }
        // Independently reconstruct selected logical rows from original bytes, using the
        // same representable normalized half weights as the Marlin conversion.
        auto dot = [&](int row, int r) {
            double sum = 0;
            for (int g = 0; g < groups; ++g) {
                auto p = raw.data() + (size_t(r) * groups + g) * 12;
                float eff;
                memcpy(&eff, p + 8, 4);
                half shifted = half(float(half(eff / common)) * 128);
                uint8_t enc = float(shifted) < 2 ? 0 : uint8_t(Bits(shifted) >> 7);
                half sc = Half(uint16_t(enc) << 7);
                for (int j = 0; j < 16; ++j) {
                    int code = (p[j / 2] >> ((j & 1) * 4)) & 15;
                    half v = Half(uint16_t(((code & 8) << 12) | ((code & 7) << 9)));
                    half weight = half(float(v) * float(sc));
                    sum += double(float(weight)) * float(hx[row * k + g * 16 + j]);
                }
            }
            return float(half(float(sum) * (common * 128)));
        };
        double ce = 0, cr = 0;
        for (int i = 0; i < 100; ++i) {
            int r = (i * 7919 + 7) % outputCount;
            float v = dot(r / out, r % out);
            if (gate) {
                float e = expf(-fabsf(v));
                v = (v >= 0 ? v : v * e) / (1 + e) * dot(r / out, r % out + n / 2);
            } else
                v += float(res[r]);
            float expected = float(half(v)), err = float(a[r]) - expected;
            ce += err * err;
            cr += expected * expected;
        }
        printf("gate=%d replay=%d cpu_rel_rms=%.9g\n", gate, step, sqrt(ce / (cr + 1e-30)));
        Require(sqrt(ce / (cr + 1e-30)) < .002, "CPU reference disagreement");
        if (!gate && n == 5120 && k == 8704) {
            setenv("FASTLLM_CUDA_NVFP4_SHAPE_TUNING", "0", 1);
            Upload(ref, res);
            Require(block(ref) == (useFusion && batch == 1), "shape tuning changed Block admission");
            Check(cudaDeviceSynchronize());
            auto generic = Read(ref);
            Require(batch > 1 || !memcmp(a.data(), generic.data(), outputCount * sizeof(half)),
                    "shape specialization changed rounding");
            setenv("FASTLLM_CUDA_NVFP4_SHAPE_TUNING", "1", 1);
            int major = 0, minor = 0;
            Check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
            Check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
            Require(FastllmCudaNvfp4ShapeGemvCanRun(x, w, empty, y) ==
                    (useFusion && batch == 1 && major * 10 + minor >= 75), "plain GEMV admission incorrect");
            Executor linear;
            linear.SetFirstDevice("cuda:0");
            auto runLinear = [&](Data &o) {
                linear.RunOnDevice("cuda", "Linear",
                    {{"input", &x}, {"weight", &w}, {"bias", &empty}, {"output", &o}}, {}, {});
            };
            setenv("FASTLLM_CUDA_NVFP4_SHAPE_TUNING", "0", 1);
            Require(!FastllmCudaNvfp4ShapeGemvCanRun(x, w, empty, y), "plain disable ignored");
            Upload(ref, res);
            runLinear(ref);
            Check(cudaDeviceSynchronize());
            setenv("FASTLLM_CUDA_NVFP4_SHAPE_TUNING", "1", 1);
            Upload(y, res); // Plain epilogue must overwrite these nonzero values.
            cudaGraph_t lg;
            cudaGraphExec_t le;
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            runLinear(y);
            Check(cudaStreamEndCapture(cudaStreamPerThread, &lg));
            Check(cudaGraphInstantiate(&le, lg, nullptr, nullptr, 0));
            Check(cudaGraphLaunch(le, cudaStreamPerThread));
            Check(cudaDeviceSynchronize());
            auto plain = Read(y), marlin = Read(ref);
            double pe = 0, pr = 0;
            for (int i = 0; i < outputCount; ++i) {
                float err = float(plain[i]) - float(marlin[i]);
                Require(std::isfinite(float(plain[i])), "plain GEMV nonfinite");
                pe += err * err;
                pr += float(marlin[i]) * float(marlin[i]);
            }
            printf("plain replay=%d fallback_rel_rms=%.9g\n", step, sqrt(pe / (pr + 1e-30)));
            Require(sqrt(pe / (pr + 1e-30)) < .003, "plain GEMV disagreement");
            Check(cudaGraphExecDestroy(le));
            Check(cudaGraphDestroy(lg));
        }
        auto after = Read(x);
        Require(memcmp(after.data(), hx.data(), inputCount * 2) == 0, "input changed");
    }
    if (exec) Check(cudaGraphExecDestroy(exec));
    if (graph) Check(cudaGraphDestroy(graph));
    Check(cudaMemcpy(packedAfter.data(), w.cudaData, packedAfter.size(), cudaMemcpyDeviceToHost));
    Require(packed == packedAfter, "packed weights or scales changed");
}
// Exercise the public block with TurboMind's packed operand. Holding the
// captured graph fixed while changing activations checks its pointer lifetime.
void RunSm70Gate(int batch, int n, int k, bool fused) {
    Data w(NVFP4_BLOCK_16, {n, k}), x(FLOAT16, {batch, k}), y(FLOAT16, {batch, n / 2}),
         ref(FLOAT16, {batch, n / 2}), middle(FLOAT16), empty;
    w.blockK = 1;
    w.blockM = 16;
    w.weightType = WeightType::LINEAR;
    w.Allocate();
    for (int b = 0; b < n * (k / 16); ++b) {
        auto *group = w.cpuData + size_t(b) * 12;
        for (int i = 0; i < 8; ++i)
            group[i] = uint8_t((b * 113 + i * 31 + b / 11) & 255);
        const float scale = .0007f * ((b * 31) % 97);
        memcpy(group + 8, &scale, sizeof(scale));
    }
    for (Data *d : {&w, &x, &y, &ref, &middle})
        d->ToDevice(CUDA, std::vector<int>{0});
    x.Allocate(false);
    y.Allocate(false);
    ref.Allocate(false);
    std::vector<half> hx(x.Count(0));
    Upload(x, hx);
    auto block = [&](Data &out) { return CudaNvfp4LinearSwigluBlock(x, w, empty, middle, out); };
    FastllmCudaSetNcclForceSync(true);
    if (batch > 8) { x.Resize({1, k}); y.Resize({1, n / 2}); }
    Require(!block(y), "cold SM70 weights admitted");
    if (batch > 8) {
        x.Resize({batch, k}); y.Resize({batch, n / 2});
        Require(block(y) == fused, "warm SM70 verify dispatch");
    }
    FastllmCudaSetNcclForceSync(false);
    Require(FastllmCudaHasNVFP4Sm70TurboMindLayout(w), "missing SM70 packed operand");
    Check(cudaDeviceSynchronize());
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    Require(block(y) == fused, "SM70 graph dispatch");
    Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    if (fused) {
        size_t nodes = 0;
        Check(cudaGraphGetNodes(graph, nullptr, &nodes));
        Require(nodes == 1, "SM70 gate must capture a single node");
    }
    Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int step = 0; step < 3; ++step) {
        for (size_t i = 0; i < hx.size(); ++i)
            hx[i] = half(.17f * sinf(i * .17f + step));
        Upload(x, hx);
        setenv("FASTLLM_CUDA_NVFP4_SWIGLU", "0", 1);
        Require(!block(ref), "SM70 opt-out ignored");
        unsetenv("FASTLLM_CUDA_NVFP4_SWIGLU");
        Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaDeviceSynchronize());
        const auto got = Read(y), expected = Read(ref);
        double error = 0, norm = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double v = float(expected[i]), delta = float(got[i]) - v;
            error += delta * delta;
            norm += v * v;
        }
        Require(norm > 0, "empty SM70 reference");
        const double rel = sqrt(error / norm);
        Require(rel < .001, "SM70 gate disagrees with unfused linear");
        // Decode the original checkpoint bytes independently of both GPU paths.
        auto dot = [&](int r, int column) {
            constexpr float magnitudes[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            double sum = 0;
            for (int j = 0; j < k; ++j) {
                int group = column * (k / 16) + j / 16;
                int byte = (uint32_t(group) * 113 + (j % 16) / 2 * 31 + group / 11) & 255;
                int code = (byte >> ((j & 1) * 4)) & 15;
                half scale = half(.0007f * ((group * 31) % 97));
                half weight = half((code & 8 ? -1.f : 1.f) * magnitudes[code & 7] * float(scale));
                sum += float(weight) * double(float(hx[size_t(r) * k + j]));
            }
            return float(half(static_cast<float>(sum)));
        };
        // The fallback left the ungated projection in middle. Check this as
        // well: down projections use the very same plain linear entry point.
        const auto ungated = Read(middle);
        double cpuError = 0, cpuNorm = 0, linearError = 0, linearNorm = 0;
        for (int j = 0; j < 256; ++j) {
            const int r = j % batch, col = (j * 7919) % (n / 2);
            float g = dot(r, col);
            float up = dot(r, col + n / 2);
            float expected = float(half((g / (1.f + expf(-g))) * up));
            for (int side = 0; side < 2; ++side) {
                float reference = side ? up : g;
                double diff = float(ungated[size_t(r) * n + col + side * (n / 2)]) - reference;
                linearError += diff * diff;
                linearNorm += double(reference) * reference;
            }
            double delta = float(got[r * (n / 2) + col]) - expected;
            cpuError += delta * delta;
            cpuNorm += double(expected) * expected;
        }
        Require(linearNorm > 0 && sqrt(linearError / linearNorm) < .001, "SM70 plain linear reference disagreement");
        Require(cpuNorm > 0 && sqrt(cpuError / cpuNorm) < .001, "SM70 CPU reference disagreement");
    }
    Check(cudaGraphExecDestroy(exec));
    Check(cudaGraphDestroy(graph));
}
int main(int argc, char **argv) {
    try {
        const char *flag = std::getenv("EXPECT_FUSED");
        expectFused = !flag || std::strcmp(flag, "0");
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
            return 77;
        int major = 0, minor = 0;
        Check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        Check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
        if (major * 10 + minor == 70 && argc == 1) {
            // A verification worker can first query TurboMind during graph capture.
            // Probing must neither invalidate capture nor record a diagnostic kernel.
            cudaGraph_t graph;
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
            const bool supported = awq_sm70::Supported();
            Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            size_t nodes = 0;
            Check(cudaGraphGetNodes(graph, nullptr, &nodes));
            Check(cudaGraphDestroy(graph));
            Require(nodes == 0, "cold SM70 capability query disturbed graph capture");
            if (!supported) return 77;
            Executor executor;
            executor.SetFirstDevice("cuda:0");
            for (int m = 1; m <= 9; ++m) RunSm70Gate(m, 256, 512, true);
            RunSm70Gate(3, 192, 496, true);
            RunSm70Gate(8, 128, 5120, true);
            RunSm70Gate(1, 160, 512, false);
            for (int m : {16, 24, 32, 40, 48, 56, 64, 96, 128}) RunSm70Gate(m, 320, 512, true);
            RunSm70Gate(24, 3456, 5120, true);
            RunSm70Gate(24, 320, 496, false);
            RunSm70Gate(2047, 320, 512, false);
            RunSm70Gate(2048, 320, 512, false);
            RunSm70Gate(2049, 3456, 5120, false); // crosses the FP16 scratch-panel boundary
            RunSm70Gate(8192, 320, 512, false);
            puts("PASS SM70 NVFP4 gate/up");
            return 0;
        }
        if (major * 10 + minor < 75) return 77;
        Executor executor;
        executor.SetFirstDevice("cuda:0");
        if (argc == 2 && std::strcmp(argv[1], "sm120-tiles") == 0) {
            if (major * 10 + minor != 120) return 77;
            for (auto shape : std::vector<std::pair<int, int>>{
                     {2048, 1024}, {4096, 4096}, {5120, 5120}, {5120, 17408},
                     {8192, 8192}, {9216, 5120}, {11264, 32768}, {16384, 4096}}) {
                for (int m = 1; m <= 8; ++m) {
                    const bool fused = m == 1 ||
                        (shape.first == 5120 && shape.second == 17408);
                    Run(false, shape.first, shape.second, fused, m);
                }
            }
            puts("PASS SM120 NVFP4 tiles: CPU reference and graph replay");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "sm120-swiglu") == 0) {
            if (major * 10 + minor != 120) return 77;
            for (auto shape : std::vector<std::pair<int, int>>{
                     {16384, 4096}, {17408, 5120}, {34816, 5120},
                     {32768, 8192}, {65536, 4096}, {16384, 32768}}) {
                for (int m = 1; m <= 8; ++m)
                    Run(true, shape.first, shape.second, true, m);
            }
            for (auto shape : std::vector<std::pair<int, int>>{
                     {16128, 4096}, {16384, 3968}, {65792, 4096},
                     {16384, 32896}, {16512, 4096}})
                Run(true, shape.first, shape.second, false, 8);
            Run(true, 34816, 5120, false, 9);
            puts("PASS SM120 SwiGLU: CPU reference, graph replay and shape fallback");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "sm75-swiglu") == 0) {
            if (major * 10 + minor != 75) return 77;
            setenv("FASTLLM_CUDA_NVFP4_SWIGLU_MULTIROW", "1", 1);
            Run(true, 4096, 1024, true, 4, true);
            for (int n : {17408, 34816}) {
                for (int batch = 2; batch <= 8; ++batch) Run(true, n, 5120, true, batch, true);
                Run(true, n, 5120, false, 9, true);
            }
            // Different slice counts and K reductions exercise the virtual
            // gate/up column mapping beyond the current model's two shapes.
            for (int batch : {2, 8}) Run(true, 1024, 8192, true, batch, true);
            for (int batch : {3, 7}) Run(true, 1536, 4096, true, batch, true);
            Run(true, 8704, 5120, true, 4, true);
            Run(true, 1408, 8192, false, 4, true); // gate/up split not aligned to 128 columns
            Run(true, 11776, 5120, false, 4, true);
            Run(true, 34816, 5120, true, 1, true);
            Run(false, 5120, 17408, true, 4, true);
            puts("PASS"); return 0;
        }
        for (int batch : {2, 3, 4, 5, 6, 7, 8}) Run(false, 5120, 17408, true, batch);
        Run(false, 5120, 17408, false, 9);
        for (int batch : {2, 3, 4, 5, 6, 7, 8}) Run(false, 5120, 8704, true, batch);
        Run(false, 5120, 8704, false, 9);
        for (int n : {34816, 17408, 8704, 1536}) Run(true, n, 5120);
        Run(true, 11776, 5120, false);
        Run(true, 11520, 5120, false);
        Run(true, 4096, 3072);
        Run(true, 8192, 4352);
        for (int k : {17408, 8704, 5888, 5760, 4352, 3072}) Run(false, 5120, k);
        puts("PASS");
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
