#include <cuda_runtime.h>
#include "fastllm.h"
#include "utils/utils.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastllm;

namespace {
void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void SetEnvVar(const char *name, const char *value) {
#ifdef _WIN32
    Require(_putenv_s(name, value ? value : "") == 0, "failed to set env var");
#else
    if (value != nullptr) Require(setenv(name, value, 1) == 0, "failed to set env var");
    else Require(unsetenv(name) == 0, "failed to unset env var");
#endif
}

struct EnvGuard {
    std::string name;
    bool hadValue = false;
    std::string oldValue;
    explicit EnvGuard(const char *envName) : name(envName) {
        if (const char *cur = std::getenv(envName)) {
            hadValue = true;
            oldValue = cur;
        }
    }
    ~EnvGuard() {
        if (hadValue) SetEnvVar(name.c_str(), oldValue.c_str());
        else SetEnvVar(name.c_str(), nullptr);
    }
};

uint16_t FloatToBf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float RoundToType(float x, DataType type) {
    if (type == FLOAT16) return half_to_float(float_to_half(x));
    if (type == BFLOAT16) return Bf16ToFloat(FloatToBf16(x));
    return x;
}

Data UploadTensor(DataType type, const std::vector<int> &dims, const std::vector<float> &host) {
    Data data(type, dims);
    data.Allocate(false);
    Require(data.Count(0) == host.size(), "host tensor size mismatch");
    if (type == FLOAT32) {
        std::memcpy(data.cpuData, host.data(), host.size() * sizeof(float));
    } else if (type == FLOAT16) {
        auto *dst = reinterpret_cast<uint16_t *>(data.cpuData);
        for (size_t i = 0; i < host.size(); ++i) dst[i] = float_to_half(host[i]);
    } else if (type == BFLOAT16) {
        auto *dst = reinterpret_cast<uint16_t *>(data.cpuData);
        for (size_t i = 0; i < host.size(); ++i) dst[i] = FloatToBf16(host[i]);
    } else {
        throw std::runtime_error("unsupported test tensor type");
    }
    data.ToDevice(CUDA, {0}, true);
    return data;
}

std::vector<float> DownloadTensor(const Data &data) {
    const size_t n = data.Count(0);
    std::vector<float> out(n);
    Require(cudaDeviceSynchronize() == cudaSuccess, "cuda sync failed");
    if (data.dataType == FLOAT32) {
        Require(cudaMemcpy(out.data(), data.cudaData, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                "cudaMemcpy float32 failed");
    } else if (data.dataType == FLOAT16) {
        std::vector<uint16_t> raw(n);
        Require(cudaMemcpy(raw.data(), data.cudaData, n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                "cudaMemcpy float16 failed");
        for (size_t i = 0; i < n; ++i) out[i] = half_to_float(raw[i]);
    } else if (data.dataType == BFLOAT16) {
        std::vector<uint16_t> raw(n);
        Require(cudaMemcpy(raw.data(), data.cudaData, n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                "cudaMemcpy bfloat16 failed");
        for (size_t i = 0; i < n; ++i) out[i] = Bf16ToFloat(raw[i]);
    } else {
        throw std::runtime_error("unsupported download tensor type");
    }
    return out;
}

std::vector<float> MakeDeterministic(size_t count, float low, float high, uint32_t seed, DataType quantType = FLOAT32) {
    std::vector<float> out(count);
    uint32_t state = seed;
    for (size_t i = 0; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
        out[i] = RoundToType(low + (high - low) * u, quantType);
    }
    return out;
}

struct ErrorStats {
    double maxAbs = 0.0;
    double nrmse = 0.0;
};

ErrorStats CompareVectors(const std::vector<float> &actual, const std::vector<float> &ref,
                          const char *label, double maxAbsLimit, double nrmseLimit) {
    Require(actual.size() == ref.size(), "compare size mismatch");
    double sumSqErr = 0.0;
    double sumSqRef = 0.0;
    double maxAbs = 0.0;
    size_t worstIdx = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "%s non-finite at %zu: actual=%g ref=%g\n", label, i, actual[i], ref[i]);
            throw std::runtime_error("non-finite value");
        }
        const double diff = std::abs(double(actual[i]) - double(ref[i]));
        if (diff > maxAbs) {
            maxAbs = diff;
            worstIdx = i;
        }
        sumSqErr += diff * diff;
        sumSqRef += double(ref[i]) * double(ref[i]);
    }
    const double nrmse = std::sqrt(sumSqErr) / std::max(std::sqrt(sumSqRef), 1e-12);
    if (maxAbs > maxAbsLimit || nrmse > nrmseLimit) {
        std::fprintf(stderr,
                     "%s mismatch: maxAbs=%.6g (limit %.6g) at %zu (actual=%.6g ref=%.6g), nrmse=%.6g (limit %.6g)\n",
                     label, maxAbs, maxAbsLimit, worstIdx, actual[worstIdx], ref[worstIdx], nrmse, nrmseLimit);
        throw std::runtime_error("numeric tolerance exceeded");
    }
    return {maxAbs, nrmse};
}

// Reference FP64 causal conv1d + SiLU + L2 norm + Gated Delta Rule recurrence + RMSNorm + Sigmoid gate.
void ReferenceGdnPrefill(const std::vector<float> &qkv, const std::vector<float> &convW,
                         std::vector<float> &history, bool hasHistory,
                         const std::vector<float> &decay, const std::vector<float> &beta,
                         const std::vector<float> &z, const std::vector<float> &normW,
                         std::vector<float> &state, std::vector<float> &output,
                         int tokens, int kHeads, int vHeads, int headDim,
                         float eps, bool tiledOutput, DataType actType) {
    const int channels = (2 * kHeads + vHeads) * headDim;
    const int group = vHeads / kHeads;
    const double qScale = 1.0 / std::sqrt(double(headDim));

    std::vector<double> convOut(size_t(tokens) * channels, 0.0);
    for (int ch = 0; ch < channels; ++ch) {
        const double w0 = convW[ch * 4 + 0];
        const double w1 = convW[ch * 4 + 1];
        const double w2 = convW[ch * 4 + 2];
        const double w3 = convW[ch * 4 + 3];
        auto getIn = [&](int t) -> double {
            if (t >= 0) return double(qkv[size_t(t) * channels + ch]);
            if (hasHistory) return double(history[ch * 4 + t + 4]);
            return 0.0;
        };
        for (int t = 0; t < tokens; ++t) {
            const double s = getIn(t - 3) * w0 + getIn(t - 2) * w1 + getIn(t - 1) * w2 + getIn(t) * w3;
            const double silu = s / (1.0 + std::exp(-s));
            convOut[size_t(t) * channels + ch] = double(RoundToType(float(silu), actType));
        }
    }

    history.assign(size_t(channels) * 4, 0.0f);
    for (int ch = 0; ch < channels; ++ch) {
        for (int i = 0; i < 4; ++i) {
            history[ch * 4 + i] = qkv[size_t(tokens - 4 + i) * channels + ch];
        }
    }

    std::vector<double> state64(state.begin(), state.end());
    output.assign(size_t(tokens) * vHeads * headDim, 0.0f);
    std::vector<double> qNorm(headDim), kNorm(headDim), pred(headDim), core(headDim);

    for (int t = 0; t < tokens; ++t) {
        for (int vh = 0; vh < vHeads; ++vh) {
            const int kh = vh / group;
            const size_t qBase = size_t(t) * channels + size_t(kh) * headDim;
            const size_t kBase = size_t(t) * channels + size_t(kHeads + kh) * headDim;
            const size_t vBase = size_t(t) * channels + size_t(2 * kHeads + vh) * headDim;
            double qSq = 0.0, kSq = 0.0;
            for (int d = 0; d < headDim; ++d) {
                qSq += convOut[qBase + d] * convOut[qBase + d];
                kSq += convOut[kBase + d] * convOut[kBase + d];
            }
            const double qInv = 1.0 / std::sqrt(qSq + 1e-6);
            const double kInv = 1.0 / std::sqrt(kSq + 1e-6);
            for (int d = 0; d < headDim; ++d) {
                qNorm[d] = double(RoundToType(float(convOut[qBase + d] * qInv), actType));
                kNorm[d] = double(RoundToType(float(convOut[kBase + d] * kInv), actType));
            }
            const double gDecay = std::exp(double(decay[size_t(t) * vHeads + vh]));
            const double bVal = double(beta[size_t(t) * vHeads + vh]);
            double *sHead = state64.data() + size_t(vh) * headDim * headDim;
            for (int i = 0; i < headDim * headDim; ++i) sHead[i] *= gDecay;

            std::fill(pred.begin(), pred.end(), 0.0);
            for (int k = 0; k < headDim; ++k) {
                const double kv = kNorm[k];
                const double *row = sHead + size_t(k) * headDim;
                for (int d = 0; d < headDim; ++d) pred[d] += kv * row[d];
            }
            for (int k = 0; k < headDim; ++k) {
                const double kv = kNorm[k];
                double *row = sHead + size_t(k) * headDim;
                for (int d = 0; d < headDim; ++d) {
                    const double delta = bVal * (convOut[vBase + d] - pred[d]);
                    row[d] += kv * delta;
                }
            }
            std::fill(core.begin(), core.end(), 0.0);
            for (int k = 0; k < headDim; ++k) {
                const double qv = qNorm[k];
                const double *row = sHead + size_t(k) * headDim;
                for (int d = 0; d < headDim; ++d) core[d] += qv * row[d];
            }
            double sumSq = 0.0;
            for (int d = 0; d < headDim; ++d) {
                core[d] = double(RoundToType(float(core[d] * qScale), actType));
                sumSq += core[d] * core[d];
            }
            const double rmsInv = 1.0 / std::sqrt(sumSq / double(headDim) + double(eps));
            const int outHead = tiledOutput ? (vh % group) * kHeads + (vh / group) : vh;
            const size_t zBase = (size_t(t) * vHeads + vh) * headDim;
            const size_t oBase = (size_t(t) * vHeads + outHead) * headDim;
            for (int d = 0; d < headDim; ++d) {
                const double gate = 1.0 / (1.0 + std::exp(-double(z[zBase + d])));
                const double val = core[d] * rmsInv * double(normW[d]) * gate;
                output[oBase + d] = RoundToType(float(val), actType);
            }
        }
    }
    for (size_t i = 0; i < state64.size(); ++i) state[i] = float(state64[i]);
}

void RunAccuracyAndContinuationCase(DataType actType, DataType gateType,
                                    int kHeads, int vHeads,
                                    int firstTokens, int secondTokens,
                                    bool firstTiled, bool secondTiled,
                                    double outMaxLimit, double outNrmseLimit,
                                    double stateMaxLimit, double stateNrmseLimit,
                                    uint32_t seedBase) {
    constexpr int headDim = 128;
    constexpr float eps = 1e-6f;
    const int channels = (2 * kHeads + vHeads) * headDim;
    const int hidden = vHeads * headDim;
    const qwen4::GdnHeads heads{kHeads, vHeads, headDim, headDim};

    auto convWHost = MakeDeterministic(size_t(channels) * 4, -0.35f, 0.35f, seedBase + 1);
    auto normWHost = MakeDeterministic(headDim, 0.6f, 1.4f, seedBase + 2);
    auto stateHost = MakeDeterministic(size_t(vHeads) * headDim * headDim, -0.04f, 0.04f, seedBase + 3);
    auto convW = UploadTensor(FLOAT32, {channels, 4}, convWHost);
    auto normW = UploadTensor(FLOAT32, {headDim}, normWHost);
    auto stateGpu = UploadTensor(FLOAT32, {1, vHeads, headDim, headDim}, stateHost);
    Data historyGpu;
    std::vector<float> historyRef;

    auto runSegment = [&](int tokens, bool tiled, bool hasHistory, uint32_t segSeed, const char *stage) {
        auto qkvHost = MakeDeterministic(size_t(tokens) * channels, -0.45f, 0.45f, segSeed + 10, actType);
        auto zHost = MakeDeterministic(size_t(tokens) * hidden, -1.5f, 1.5f, segSeed + 11, actType);
        auto decayHost = MakeDeterministic(size_t(tokens) * vHeads, -0.06f, -0.002f, segSeed + 12, gateType);
        auto betaHost = MakeDeterministic(size_t(tokens) * vHeads, 0.05f, 0.45f, segSeed + 13, gateType);

        auto qkvGpu = UploadTensor(actType, {1, tokens, channels}, qkvHost);
        auto zGpu = UploadTensor(actType, {1, tokens, hidden}, zHost);
        auto decayGpu = UploadTensor(gateType, {1, tokens, vHeads}, decayHost);
        auto betaGpu = UploadTensor(gateType, {1, tokens, vHeads}, betaHost);

        Require(qwen4::CanFuseGdnPrefill(qkvGpu, actType, heads, tokens),
                "CanFuseGdnPrefill unexpectedly returned false");
        Data outputGpu, projected;
        bool projectionDone = false;
        Require(qwen4::TryFusedGdnPrefill(qkvGpu, convW, historyGpu, decayGpu, betaGpu, zGpu, normW,
                                          stateGpu, outputGpu, tokens, eps, tiled,
                                          nullptr, projected, projectionDone),
                "TryFusedGdnPrefill failed");
        Require(!projectionDone, "projectionDone should be false without projection");

        std::vector<float> outputRef;
        ReferenceGdnPrefill(qkvHost, convWHost, historyRef, hasHistory,
                            decayHost, betaHost, zHost, normWHost,
                            stateHost, outputRef, tokens, kHeads, vHeads, headDim,
                            eps, tiled, actType);

        const auto outStats = CompareVectors(DownloadTensor(outputGpu), outputRef,
                                             "output", outMaxLimit, outNrmseLimit);
        const auto stateStats = CompareVectors(DownloadTensor(stateGpu), stateHost,
                                               "state", stateMaxLimit, stateNrmseLimit);
        const auto histStats = CompareVectors(DownloadTensor(historyGpu), historyRef,
                                              "history", 0.0, 0.0);
        std::printf("PASS %s type=%d heads=%d/%d tokens=%d tiled=%d "
                    "out(max=%.4g,nrmse=%.4g) state(max=%.4g,nrmse=%.4g) hist_max=%.4g\n",
                    stage, int(actType), kHeads, vHeads, tokens, int(tiled),
                    outStats.maxAbs, outStats.nrmse, stateStats.maxAbs, stateStats.nrmse, histStats.maxAbs);
    };

    runSegment(firstTokens, firstTiled, false, seedBase + 100, "initial");
    runSegment(secondTokens, secondTiled, true, seedBase + 200, "continued");
}

void RunLongAnalyticCase(int tokens) {
    // Zero conv weights & zero decay keep Q=K=V=0 after conv+SiLU? Wait: with conv_silu(0)=0,
    // Q=K=V=0 preserves state exactly while exercising full 8192/8193 chunk pipeline wrap-around.
    // We also run a non-zero finite smoke with non-aligned tail length.
    constexpr int kHeads = 16, vHeads = 32, headDim = 128;
    constexpr int channels = (2 * kHeads + vHeads) * headDim;
    constexpr int hidden = vHeads * headDim;
    const qwen4::GdnHeads heads{kHeads, vHeads, headDim, headDim};

    std::vector<float> qkvHost(size_t(tokens) * channels, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int ch = 0; ch < 8; ++ch) {
            qkvHost[size_t(t) * channels + ch] = RoundToType(0.01f * float((t + ch) % 13 - 6), FLOAT16);
        }
    }
    std::vector<float> convWHost(size_t(channels) * 4, 0.0f);
    std::vector<float> zHost(size_t(tokens) * hidden, 0.0f);
    std::vector<float> decayHost(size_t(tokens) * vHeads, 0.0f);
    std::vector<float> betaHost(size_t(tokens) * vHeads, 0.0f);
    std::vector<float> normWHost(headDim, 1.0f);
    auto initState = MakeDeterministic(size_t(vHeads) * headDim * headDim, -0.25f, 0.25f, 999);

    auto qkvGpu = UploadTensor(FLOAT16, {1, tokens, channels}, qkvHost);
    auto convW = UploadTensor(FLOAT32, {channels, 4}, convWHost);
    auto zGpu = UploadTensor(FLOAT16, {1, tokens, hidden}, zHost);
    auto decayGpu = UploadTensor(FLOAT16, {1, tokens, vHeads}, decayHost);
    auto betaGpu = UploadTensor(FLOAT16, {1, tokens, vHeads}, betaHost);
    auto normW = UploadTensor(FLOAT32, {headDim}, normWHost);
    auto stateGpu = UploadTensor(FLOAT32, {1, vHeads, headDim, headDim}, initState);
    Data historyGpu, outputGpu, projected;
    bool projectionDone = false;

    Require(qwen4::CanFuseGdnPrefill(qkvGpu, FLOAT16, heads, tokens),
            "CanFuseGdnPrefill rejected long prompt");
    Require(qwen4::TryFusedGdnPrefill(qkvGpu, convW, historyGpu, decayGpu, betaGpu, zGpu, normW,
                                      stateGpu, outputGpu, tokens, 1e-6f, false,
                                      nullptr, projected, projectionDone),
            "TryFusedGdnPrefill failed on long prompt");

    // Zero conv weights make Q=K=V=0 and zero decay keeps state bit-for-bit identical;
    // output is all zeros and history holds the last 4 raw qkv tokens.
    const auto gotState = DownloadTensor(stateGpu);
    CompareVectors(gotState, initState, "long_state_preserve", 0.0, 0.0);
    const auto gotOut = DownloadTensor(outputGpu);
    std::vector<float> zeros(gotOut.size(), 0.0f);
    CompareVectors(gotOut, zeros, "long_zero_out", 0.0, 0.0);
    std::vector<float> expectedHist(size_t(channels) * 4, 0.0f);
    for (int ch = 0; ch < channels; ++ch) {
        for (int i = 0; i < 4; ++i) {
            expectedHist[ch * 4 + i] = qkvHost[size_t(tokens - 4 + i) * channels + ch];
        }
    }
    CompareVectors(DownloadTensor(historyGpu), expectedHist, "long_history", 0.0, 0.0);
    std::printf("PASS long_pipeline tokens=%d\n", tokens);
}
}  // namespace

int main() {
    if (FastllmCudaGetDeviceCount() < 1) return 77;
    try {
        FastllmCudaSetDevice(0);
        const int arch = FastllmCudaRuntimeArch();
        const qwen4::GdnHeads qwen4Heads{16, 32, 128, 128};
        auto probeQkv = UploadTensor(FLOAT16, {1, 64, (2 * 16 + 32) * 128},
                                     std::vector<float>(size_t(64) * (2 * 16 + 32) * 128, 0.0f));

        bool expectEnabled = false;
#ifdef FASTLLM_ENABLE_QWEN4_GDN_SM89
        if (arch == 89) expectEnabled = true;
#endif
#ifdef FASTLLM_ENABLE_QWEN4_GDN_SM120
        if (arch == 120) expectEnabled = true;
#endif
        EnvGuard envGuard("FASTLLM_QWEN4_SM89_GDN_PREFILL");
        SetEnvVar("FASTLLM_QWEN4_SM89_GDN_PREFILL", nullptr);

        if (!expectEnabled) {
            Require(!qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, qwen4Heads, 64),
                    "resident GDN must stay disabled on unsupported or uncompiled arch");
            std::printf("SKIP resident GDN test on arch=%d (compiled_support=0)\n", arch);
            return 77;
        }

        // Guard checks: sequence < 64 and unsupported head dimensions must be rejected.
        Require(!qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, qwen4Heads, 63),
                "sequence < 64 must be rejected");
        Require(!qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, {16, 32, 64, 128}, 64),
                "non-128 headDim must be rejected");

        // SM89 runtime opt-out switch check.
        if (arch == 89) {
            Require(qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, qwen4Heads, 64),
                    "SM89 resident GDN should be enabled by default");
            SetEnvVar("FASTLLM_QWEN4_SM89_GDN_PREFILL", "0");
            Require(!qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, qwen4Heads, 64),
                    "FASTLLM_QWEN4_SM89_GDN_PREFILL=0 must disable resident GDN");
            Data emptyHist, out, proj;
            bool projDone = false;
            auto dummyConv = UploadTensor(FLOAT32, {(2 * 16 + 32) * 128, 4},
                                          std::vector<float>((2 * 16 + 32) * 128 * 4, 0.0f));
            auto dummyGate = UploadTensor(FLOAT16, {1, 64, 32}, std::vector<float>(64 * 32, 0.0f));
            auto dummyZ = UploadTensor(FLOAT16, {1, 64, 32 * 128}, std::vector<float>(64 * 32 * 128, 0.0f));
            auto dummyNorm = UploadTensor(FLOAT32, {128}, std::vector<float>(128, 1.0f));
            auto dummyState = UploadTensor(FLOAT32, {1, 32, 128, 128}, std::vector<float>(32 * 128 * 128, 0.0f));
            Require(!qwen4::TryFusedGdnPrefill(probeQkv, dummyConv, emptyHist, dummyGate, dummyGate,
                                               dummyZ, dummyNorm, dummyState, out, 64, 1e-6f, false,
                                               nullptr, proj, projDone),
                    "TryFusedGdnPrefill must return false when SM89 switch is 0");
            SetEnvVar("FASTLLM_QWEN4_SM89_GDN_PREFILL", "1");
            Require(qwen4::CanFuseGdnPrefill(probeQkv, FLOAT16, qwen4Heads, 64),
                    "FASTLLM_QWEN4_SM89_GDN_PREFILL=1 must re-enable resident GDN");
            SetEnvVar("FASTLLM_QWEN4_SM89_GDN_PREFILL", nullptr);
            std::puts("PASS SM89 opt-out switch");
        }

        // 1. Qwen4-35B-A3B FP16 (16/32 heads): aligned initial + non-aligned tiled continuation.
        RunAccuracyAndContinuationCase(FLOAT16, FLOAT16, 16, 32, 64, 83, false, true,
                                       1e-2, 2.5e-3, 5e-4, 2.5e-3, 1000);
        // 2. FP16 (8/16 heads): non-aligned initial + non-aligned continuation.
        RunAccuracyAndContinuationCase(FLOAT16, FLOAT16, 8, 16, 79, 65, true, false,
                                       1e-2, 2.5e-3, 5e-4, 2.5e-3, 2000);
        // 3. BF16 (16/32 heads, FP32 gates): non-aligned initial + aligned continuation.
        RunAccuracyAndContinuationCase(BFLOAT16, FLOAT32, 16, 32, 77, 64, false, true,
                                       5e-2, 8e-3, 1e-3, 5e-3, 3000);
        // 4. Long prompt pipeline wrap-around (8192 aligned & 8193 non-aligned tail).
        RunLongAnalyticCase(8192);
        RunLongAnalyticCase(8193);

        std::printf("ALL PASS Qwen4 resident GDN prefill (arch=%d)\n", arch);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "resident GDN test failed: %s\n", e.what());
        return 1;
    }
}
