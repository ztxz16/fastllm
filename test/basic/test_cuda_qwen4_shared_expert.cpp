#include "fastllm.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "utils/utils.h"
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm;

static void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void Init(Data &data, const std::vector<int> &shape, int seed, int device) {
    data.Resize(shape);
    data.Allocate();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> distribution(-.1f, .1f);
    for (uint64_t i = 0; i < data.Count(0); ++i) {
        const float value = distribution(rng);
        if (data.dataType == FLOAT16) {
            ((uint16_t *)data.cpuData)[i] = float_to_half(value);
        } else {
            ((float *)data.cpuData)[i] = value;
        }
    }
    data.ToDevice(DataDevice::CUDA, {device}, true);
}

static void Equal(const Data &actual, const Data &expected, bool exact) {
    Require(actual.dims == expected.dims, "shared expert output shape differs");
    std::vector<float> a(actual.Count(0)), b(expected.Count(0));
    Require(cudaMemcpy(a.data(), actual.cudaData, actual.GetBytes(),
                       cudaMemcpyDeviceToHost) == cudaSuccess, "read actual output");
    Require(cudaMemcpy(b.data(), expected.cudaData, expected.GetBytes(),
                       cudaMemcpyDeviceToHost) == cudaSuccess, "read reference output");
    if (exact) {
        Require(std::memcmp(a.data(), b.data(), actual.GetBytes()) == 0,
                "shared expert changed reference output bits");
    }
    for (size_t i = 0; i < a.size(); ++i) {
        Require(std::isfinite(a[i]) && std::isfinite(b[i]) &&
                    std::abs(a[i] - b[i]) <= 2e-6f + 2e-6f * std::abs(b[i]),
                "shared expert differs from separate operators");
    }
}

static void Run(int width, int intermediate, int rows, int device) {
    Data input(FLOAT32), upWeight(FLOAT16), downWeight(FLOAT16), gateWeight(FLOAT16);
    Init(input, {1, rows, width}, 1, device);
    Init(upWeight, {2 * intermediate, width}, 3, device);
    Init(downWeight, {width, intermediate}, 7, device);
    Init(gateWeight, {1, width}, 9, device);
    Data up(FLOAT32), hidden(FLOAT32), gate(FLOAT32), output(FLOAT32);
    Data refUp(FLOAT32), refHidden(FLOAT32), refGate(FLOAT32), refOutput(FLOAT32);
    Init(refUp, {1, rows, 2 * intermediate}, 0, device);
    Init(refHidden, {1, rows, intermediate}, 0, device);
    Init(refGate, {1, rows, 1}, 0, device);
    Init(refOutput, {1, rows, width}, 0, device);
    Data bias(FLOAT32);
    const bool exact = width == 2560 && (intermediate == 320 || intermediate == 640);
    if (exact && rows > 1 && FastllmCudaRuntimeArch() == 120) {
        // The fused 2560 projection uses compensated sums. The ordinary
        // batched SM120 GEMV uses a different warp reduction. Project the
        // two halves separately so each scalar reference uses the same tree.
        for (int part = 0; part < 2; ++part) {
            Data w;
            w.FakeFrom(upWeight, size_t(part) * intermediate * width * sizeof(uint16_t));
            w.Resize({intermediate, width});
            for (int r = 0; r < rows; ++r) {
                Data x, y;
                x.FakeFrom(input, size_t(r) * width * sizeof(float));
                y.FakeFrom(refUp, size_t(2 * r + part) * intermediate * sizeof(float));
                x.Resize({1, width});
                y.Resize({1, intermediate});
                Require(FastllmCudaMatMulFloat16(x, w, bias, y, 1, width, intermediate), "scalar gate/up");
            }
        }
    } else {
        Require(FastllmCudaMatMulFloat16(input, upWeight, bias, refUp,
                                       rows, width, 2 * intermediate), "reference up projection");
    }
    Require(FastllmCudaSwiglu(refUp, refHidden), "reference activation");
    Require(FastllmCudaMatMulFloat16(refHidden, downWeight, bias, refOutput,
                                   rows, intermediate, width), "reference down projection");
    Require(FastllmCudaMatMulFloat16(input, gateWeight, bias, refGate,
                                   rows, width, 1), "reference gate projection");
    Require(FastllmCudaSigmoidMulTo(refOutput, refGate), "reference output gate");
    // The MoE caller creates a view before dispatch. Its device must survive
    // even when no ordinary operator runs before the fused implementation.
    Data view;
    view.FakeFrom(input, 0);
    view.Resize(input.dims);
    Require(view.dataDeviceIds == input.dataDeviceIds, "view lost device placement");
    auto fused = [&] {
        Require(FastllmCudaQwen4SharedExpert(view, upWeight, downWeight,
                    gateWeight, up, hidden, gate, output), "valid fusion rejected");
    };
    fused();
    Equal(output, refOutput, exact);
    if (rows == 1 && width == 2048 && intermediate == 512 && FastllmCudaRuntimeArch() == 120) {
        Require(!up.cudaData && up.dims.empty(), "single-token SwiGLU allocated gate/up");
        // The fused single-token projection writes the post-SwiGLU tensor directly.
        Equal(hidden, refHidden, false);
    } else {
        Equal(up, refUp, exact);
    }

    // Reuse the same workspaces through capture and repeated replay.
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    Require(cudaStreamBeginCapture(cudaStreamPerThread,
                cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture");
    fused();
    Require(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess, "end capture");
    Require(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess, "instantiate graph");
    for (int repeat = 0; repeat < 3; ++repeat) {
        Require(cudaGraphLaunch(executable, cudaStreamPerThread) == cudaSuccess, "replay graph");
    }
    Require(cudaDeviceSynchronize() == cudaSuccess, "finish graph");
    Equal(output, refOutput, exact);
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    std::printf("PASS device=%d width=%d intermediate=%d rows=%d exact=%d\n",
                device, width, intermediate, rows, exact);
}

static void CheckFallbacks(int device) {
    Data input(FLOAT32), upWeight(FLOAT16), downWeight(FLOAT16), gateWeight(FLOAT16);
    Data up, hidden, gate, output;
    Init(input, {8, 64}, 1, device);
    Init(upWeight, {128, 64}, 2, device);
    Init(downWeight, {64, 64}, 3, device);
    Init(gateWeight, {1, 64}, 4, device);
    auto rejected = [&] {
        return !FastllmCudaQwen4SharedExpert(input, upWeight, downWeight,
                    gateWeight, up, hidden, gate, output);
    };
    Require(rejected(), "large batch must use ordinary operators");
    input.Resize({1, 64});
    input.strides[1] = 2;
    Require(rejected(), "strided input must use ordinary operators");
    input.strides[1] = 1;
    void *originalInput = input.cudaData;
    input.cudaData = (uint8_t *)originalInput + sizeof(float);
    const bool unalignedRejected = rejected();
    input.cudaData = originalInput;
    Require(unalignedRejected, "unaligned input must use ordinary operators");
    upWeight.dataType = FLOAT32;
    Require(rejected(), "unsupported weight dtype must use ordinary operators");
    upWeight.dataType = FLOAT16;
    output.isFake = true;
    Require(rejected(), "borrowed output must use ordinary operators");
    output.isFake = false;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// The scalar gate uses FP32 FMA on eight half values per lane, followed by
// a warp sum and one FP16 rounding. Reproduce it independently on the CPU.
static void ReferencePrefillGate(const Data &input, const Data &gate, Data &result) {
    const int rows = input.dims[0], width = input.dims[1];
    Require(input.dataType == FLOAT16 && gate.dataType == FLOAT16 && width % 8 == 0, "FP16 gate reference shape");
    std::vector<half> x(rows * width), w(width);
    Require(cudaMemcpy(x.data(), input.cudaData, input.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(w.data(), gate.cudaData, gate.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess, "gate inputs");
    std::vector<float> projected(rows);
    for (int r = 0; r < rows; ++r) {
        float sums[32]{};
        for (int i = 0; i < width; i += 2) {
            float &v = sums[(i / 8) % 32];
            v = std::fma(float(x[r * width + i]), float(w[i]),
                         std::fma(float(x[r * width + i + 1]), float(w[i + 1]), v));
        }
        for (int d = 16; d; d /= 2)
            for (int i = 0; i < d; ++i) sums[i] += sums[i + d];
        projected[r] = __half2float(__float2half_rn(sums[0]));
    }
    Require(cudaMemcpy(result.cudaData, projected.data(), result.GetBytes(), cudaMemcpyHostToDevice) == cudaSuccess,
            "write reference gate");
}

static void CheckSharedPrefill(int device, int rows, int width, int intermediate, int experts) {
    Data input(FLOAT32), router(FLOAT16), up(FLOAT16), down(FLOAT16), gate(FLOAT16);
    Init(input, {rows, width}, 1, device);
    Init(router, {experts, width}, 3, device);
    Init(up, {2 * intermediate, width}, 5, device);
    Init(down, {width, intermediate}, 7, device);
    Init(gate, {1, width}, 9, device);
    Data logits, shared, upRef, hiddenRef, gateRef, sharedRef, logitsRef, bias;
    auto workspace = [&](Data &d, int columns) {
        d.Resize({rows, columns});
        d.ToDevice(CUDA, {device}, false);
        d.Allocate(false);
    };
    workspace(upRef, 2 * intermediate);
    workspace(hiddenRef, intermediate);
    workspace(gateRef, 1);
    workspace(sharedRef, width);
    workspace(logitsRef, experts);
    Data halfInput, referenceHalf;
    ToDataType(input, referenceHalf, FLOAT16);
    ReferencePrefillGate(referenceHalf, gate, gateRef);
    Require(FastllmCudaMatMulFloat16(input, router, bias, logitsRef, rows, width, experts) &&
            FastllmCudaMatMulFloat16(input, up, bias, upRef, rows, width, 2 * intermediate) &&
            FastllmCudaSwiglu(upRef, hiddenRef) &&
            FastllmCudaMatMulFloat16(hiddenRef, down, bias, sharedRef, rows, intermediate, width) &&
            FastllmCudaSigmoidMulTo(sharedRef, gateRef), "shared prefill reference failed");
    Require(qwen4::TryRouterSharedPrefill(input, router, up, down, gate, logits, shared),
            "shared prefill rejected contiguous projections");
    Equal(logits, logitsRef, true);
    Equal(shared, sharedRef, true);
    Require(qwen4::TryRouterSharedPrefill(input, router, up, down, gate, logits, shared, &halfInput) &&
            halfInput.dims == input.dims && halfInput.dataType == FLOAT16, "shared prefill FP16 input reuse");
    Equal(logits, logitsRef, true);
    Equal(shared, sharedRef, true);
    qwen4::SharedExpertTerms terms;
    Data materialized;
    Require(qwen4::TryRouterSharedPrefill(input, router, up, down, gate, logits, materialized, &halfInput, &terms),
            "deferred shared gate declined");
    Require(!materialized.cudaData, "deferred gate materialized before its consumer");
    terms.Materialize(materialized);
    Equal(materialized, sharedRef, true);
    std::vector<uint16_t> actual(halfInput.Count(0)), expected(actual.size());
    Require(cudaMemcpy(actual.data(), halfInput.cudaData, halfInput.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(expected.data(), referenceHalf.cudaData, referenceHalf.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess &&
            actual == expected, "shared expert overwrote the routed FP16 input");
    Require(!qwen4::TryRouterSharedPrefill(input, router, up, down, gate, logits, shared, &input),
            "shared prefill accepted aliased FP16 workspace");
    Require(!qwen4::TryRouterSharedPrefill(input, router, up, down, gate, shared, shared),
            "shared prefill accepted aliased outputs");
    Require(!qwen4::TryRouterSharedPrefill(input, router, up, down, gate, logits, input),
            "shared prefill accepted an input as output");
}

// Batch and small-row dispatch must agree even when truncation splits a tie.
static void CheckBatchedRouter(int device, int experts, int top, int sliceRows) {
    constexpr int rows = 64;
    std::vector<float> values(rows * experts);
    for (int row = 0; row < rows; ++row) {
        for (int e = 0; e < experts; ++e) {
            int col = (e * 59 + row) % experts;
            values[row * experts + col] = row % 4 == 0 ? 0.f : e < row % 19 + 7 ? 5.f :
                                           -float(e % (11 + row));
            if (experts == 256 && row % 4 == 1) {
                // Distinct top scores, including adjacent representable floats.
                values[row * experts + col] = 1.0f + e * std::numeric_limits<float>::epsilon();
            }
            if (experts == 256 && row % 4 == 2 && e == experts - 1) {
                values[row * experts + col] = -std::numeric_limits<float>::infinity();
            }
        }
    }
    auto select = [&](int first, int count, bool normalize, int *ids, float *scores) {
        auto start = values.begin() + first * experts;
        Data input(FLOAT32, {count, experts}, std::vector<float>(start, start + count * experts));
        input.ToDevice(CUDA, {device}, true);
        Data index(INT32, {count, top}), score(FLOAT32, {count, top});
        for (Data *out : {&index, &score}) {
            out->ToDevice(CUDA, {device}, false);
            out->Allocate(false);
        }
        Require(FastllmCudaFusedSoftmaxSelectExpert(input, nullptr, index, score, top, normalize, 1.75f),
                "prefill softmax selector rejected inputs");
        Require(cudaMemcpy(ids, index.cudaData, index.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(scores, score.cudaData, score.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess,
                "prefill router readback failed");
    };
    for (bool normalize : {false, true}) {
        std::vector<int> ids(rows*top), expected(rows*top);
        std::vector<float> scores(rows*top), reference(rows*top);
        select(0, rows, normalize, ids.data(), scores.data());
        for (int r = 0; r < rows; r += sliceRows)
            select(r, std::min(sliceRows, rows - r), normalize, expected.data()+r*top, reference.data()+r*top);
        Require(ids == expected && scores == reference, "batched router changed expert order or score");
    }
}
#endif

static void CheckRowGate(int device) {
    for (int width : {127, 128, 2560}) {
        constexpr int rows = 35;
        Data x(FLOAT32), ref(FLOAT32), gates(FLOAT32), expanded(FLOAT32);
        Init(x, {rows, width}, 13, device);
        Init(ref, {rows, width}, 13, device);
        std::vector<float> g(rows), full(rows * width);
        for (int r = 0; r < rows; ++r) {
            g[r] = (r - rows / 2) * .73f;
            std::fill_n(full.begin() + r * width, width, g[r]);
        }
        gates.CopyFrom(Data(FLOAT32, {rows, 1}, g));
        expanded.CopyFrom(Data(FLOAT32, {rows, width}, full));
        gates.ToDevice(CUDA, {device}, true);
        expanded.ToDevice(CUDA, {device}, true);
        Require(FastllmCudaSigmoidMulTo(x, gates) && FastllmCudaSigmoidMulTo(ref, expanded),
                "broadcast sigmoid failed");
        Equal(x, ref, true);
    }
}

int main() {
    try {
        SetThreads(2);
        const int devices = std::min(2, FastllmCudaGetDeviceCount());
        if (devices == 0) return 77;
        for (int device = 0; device < devices; ++device) {
            FastllmCudaSetDevice(device);
            if (FastllmCudaRuntimeArch() == 120) Run(2048, 512, 1, device);
            for (int rows = 1; rows <= 7; ++rows) {
                for (auto shape : std::vector<std::pair<int, int>>{
                        {64, 64}, {320, 320}, {640, 640}, {2560, 320},
                        {2560, 640}, {2560, 1536}, {3072, 1024}}) {
                    Run(shape.first, shape.second, rows, device);
                }
            }
            CheckFallbacks(device);
            CheckRowGate(device);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
            CheckSharedPrefill(device, 33, 128, 32, 160);
            CheckSharedPrefill(device, 64, 2560, 320, 512);
            CheckBatchedRouter(device, 512, 10, 16);
            if (FastllmCudaRuntimeArch() == 75) {
                for (int rows = 1; rows <= 4; ++rows) {
                    CheckBatchedRouter(device, 256, 8, rows);
                    Run(2048, 512, rows, device);
                }
            }
#endif
        }
        std::puts("ALL_PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
