#include "runtime.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "utils/utils.h"
#include <random>

namespace fastllm::ernie55 {
void DecodeGraph::Init(int cudaDevice, int heads, int batch, int capacity, bool sparse) {
    device = cudaDevice;
    residual.dataType = BFLOAT16;
    residual.UpdateUnitSize();
    residual.Resize({1, batch, 4, 4096});
    residual.ToDevice(CUDA, {device}, false);
    residual.Allocate(true);
    InitAttentionBuffers(device, heads, batch, capacity, sparse);
}
DecodeGraph::~DecodeGraph() {
    if (device < 0)
        return;
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(device);
    FastllmCudaGraphExecDestroy(full);
    FastllmCudaGraphExecDestroy(sparse);
    FastllmCudaGraphExecDestroy(sample);
    for (auto exec : segments)
        FastllmCudaGraphExecDestroy(exec);
    FastllmCudaSetDevice(previous);
}

// Capture from one attention boundary to the next. Only position-dependent
// RoPE, history selection, attention and KV updates access request-owned state.
void Rank::GraphSegment(DecodeGraph &g, int segment, const DecoderLayers &decoderLayers, bool indexQueries) {
    const bool batched = g.residual.dims[1] > 1;
    if (segment > 0) {
        const int layer = segment - 1;
        auto &io = g.IO(decoderLayers[layer].attention);
        Data y;
        FinishAttention(layer, decoderLayers[layer].attention, io, y, batched);
        FinishLayer(g.residual, g.post, g.comb, y, layer, decoderLayers[layer].feedForward, g.residual, false, batched);
    }
    if (segment == int(decoderLayers.size())) {
        Head(g.residual, g.logits, false, batched, nullptr, batched);
        return;
    }
    Data x;
    HcPreNorm(g.residual, segment, HcBranch::Attention, x, g.post, g.comb, batched);
    auto &io = g.IO(decoderLayers[segment].attention);
    ProjectAttention(x, segment, decoderLayers[segment].attention, indexQueries, io);
}
void Rank::BindGraphStep(int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache) {
    auto step = PrepareGraphStep(start, decoderLayers, cache);
    FastllmCudaCopyFromHostToDevice(graph.step.cudaData, &step, sizeof(step));
}
void Rank::WarmGraph(const DecoderLayers &decoderLayers, int contextLimit) {
    graph.Init(device, 64 / size, 1, contextLimit, true);
    std::vector<LayerCache> dummy(decoderLayers.size());
    BindGraphStep(0, decoderLayers, dummy);
    FastllmCudaGraphPreparation prepare;
    std::vector<size_t> allocations;
    {
        FastllmCudaAllocationRecorder record(&allocations);
        for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
            GraphSegment(graph, layer, decoderLayers);
            GraphAttention(graph, layer, decoderLayers[layer].attention, false, 1);
            if ((layer == 0 || (decoderLayers[layer].attention == AttentionKind::Dsa && graph.indexScratch.dims.empty())) &&
                SupportsSparseDecode())
                GraphAttention(graph, layer, decoderLayers[layer].attention, true, 1);
        }
        GraphSegment(graph, decoderLayers.size(), decoderLayers);
    }
    FastllmCudaSyncCurrentThreadStream();
    AssertInFastLLM(FastllmCudaReserveGraphWorkspace(allocations) && FastllmCudaGraphPrepareCaptureDevice(),
                    "ERNIE graph workspace reservation failed");
}
template<class Body>
static bool Capture(int device, Body body, void *&exec, bool parallel = false) {
    void *captured = nullptr;
    FastllmCudaClearThreadError();
    if (!FastllmCudaGraphBeginCapture())
        return false;
    const bool previous = FastllmCudaGraphSetParallelMarkersEnabled(parallel);
    try {
        body();
    } catch (...) {
        FastllmCudaGraphSetParallelMarkersEnabled(previous);
        FastllmCudaGraphEndCapture(&captured);
        FastllmCudaGraphDestroy(captured);
        throw;
    }
    FastllmCudaGraphSetParallelMarkersEnabled(previous);
    bool ok = FastllmCudaGraphEndCapture(&captured) && !FastllmCudaGetThreadError();
    if (ok && parallel) ok = FastllmCudaGraphOptimizeParallelRegions(captured) >= 0;
    if (ok)
        ok = FastllmCudaGraphInstantiate(captured, &exec);
    FastllmCudaGraphDestroy(captured);
    if (!ok)
        fprintf(stderr, "ERNIE CUDA Graph capture on device %d: %s\n", device, FastllmCudaGraphLastError());
    return ok;
}
bool Rank::CaptureGraph(const DecoderLayers &decoderLayers) {
    for (int segment = 0; segment <= int(decoderLayers.size()); ++segment) {
        graph.segments.emplace_back(nullptr);
        if (!Capture(device, [&] { GraphSegment(graph, segment, decoderLayers); }, graph.segments.back()))
            return false;
    }
    auto full = [&](bool sparse, void *&exec) {
        Capture(device, [&] {
            for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
                GraphSegment(graph, layer, decoderLayers);
                GraphAttention(graph, layer, decoderLayers[layer].attention, sparse, 1);
            }
            GraphSegment(graph, decoderLayers.size(), decoderLayers);
        }, exec);
    };
    full(false, graph.full);
    if (SupportsSparseDecode())
        full(true, graph.sparse);
    return true;
}
namespace {
// The same layout is used for host parameters and captured device pointers.
struct BatchSamplingState {
    uint64_t *seeds, *offsets;
    float *temperatures, *topP;
    int *topK, *tokens;
    float *floatTokens;

    BatchSamplingState(void *buffer, int rows) {
        seeds = static_cast<uint64_t *>(buffer);
        offsets = seeds + rows;
        temperatures = reinterpret_cast<float *>(offsets + rows);
        topP = temperatures + rows;
        topK = reinterpret_cast<int *>(topP + rows);
        tokens = topK + rows;
        floatTokens = reinterpret_cast<float *>(tokens + rows);
    }
    static size_t Bytes(int rows) {
        const size_t bytes = size_t(rows) * (2 * sizeof(uint64_t) + 3 * sizeof(float) + 2 * sizeof(int));
        return (bytes + 7) & ~size_t(7); // float2 softmax scratch follows the parameters.
    }
};
}
void DecodeGraph::PrepareSampling() {
    const int rows = logits.dims[0], vocab = logits.dims.back();
    const size_t bytes = FastllmCudaSamplingSoftmaxWorkspaceSize(rows, vocab);
    samplingWorkspace.dataType = INT8;
    samplingWorkspace.UpdateUnitSize();
    samplingWorkspace.Resize({int(BatchSamplingState::Bytes(rows) + bytes)});
    samplingWorkspace.ToDevice(CUDA, {device}, false);
    samplingWorkspace.Allocate(false);
}
bool DecodeGraph::BindSampling(const std::vector<GenerationConfig> &configs) {
    if (!sample) return false;
    const int vocab = logits.dims.back(), rows = logits.dims[0];
    AssertInFastLLM(int(configs.size()) == rows, "ERNIE graph sampling row count");
    Data host(INT8, {int(BatchSamplingState::Bytes(rows))});
    host.Allocate(true);
    BatchSamplingState state(host.cpuData, rows);
    static thread_local std::mt19937_64 rng(std::random_device{}());
    for (int row = 0; row < rows; ++row) {
        const auto &cfg = configs[row];
        if (cfg.top_k < vocab || cfg.repeat_penalty != 1.f || cfg.tool_call_token_mask ||
            !cfg.tool_call_allowed_token_ids.empty()) return false;
        state.topK[row] = vocab;
        state.topP[row] = cfg.top_p;
        state.temperatures[row] = cfg.temperature;
        state.seeds[row] = rng();
    }
    FastllmCudaCopyFromHostToDevice(samplingWorkspace.cudaData, host.cpuData, host.GetBytes());
    return true;
}
void DecodeGraph::ReadSample(int *tokens) {
    const int count = logits.dims[0];
    BatchSamplingState state(samplingWorkspace.cudaData, count);
    FastllmCudaCopyFromDeviceToHost(tokens, state.tokens, size_t(count) * sizeof(int));
}
bool Rank::CaptureBatchGraph(DecodeGraph &g, const DecoderLayers &decoderLayers) {
    auto body = [&] { BatchBody(g, decoderLayers); };
    const int rows = g.residual.dims[1];
    // All TP ranks capture the same collectives once. The caller chooses eager
    // execution for the whole group if any rank cannot instantiate its graph.
    if (!Capture(device, body, g.full, ParallelDecodeBranches(rows))) return false;
    if (id == 0) {
        const int vocab = g.logits.dims.back();
        BatchSamplingState state(g.samplingWorkspace.cudaData, rows);
        auto *scratch = static_cast<uint8_t *>(g.samplingWorkspace.cudaData) + BatchSamplingState::Bytes(rows);
        const size_t bytes = g.samplingWorkspace.GetBytes() - BatchSamplingState::Bytes(rows);
        bool supported = false;
        Capture(device, [&] {
            auto *logits = static_cast<float *>(g.logits.cudaData);
            supported = FastllmCudaTopKTopPSamplingWithWorkspace(logits, logits, state.temperatures,
                state.topK, state.topP, nullptr, nullptr, 0, state.tokens, state.floatTokens, rows, vocab,
                state.seeds, state.offsets, scratch, bytes);
        }, g.sample);
        if (!supported) {
            FastllmCudaGraphExecDestroy(g.sample);
            g.sample = nullptr;
        }
    }
    return true;
}
void Rank::ReplayGraph(Data &h, int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache,
                       NcclSubmitRendezvous &submission, bool full) {
    FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(graph.residual.cudaData, h.cudaData, h.GetBytes());
    // A cache growth may synchronize any device while holding the pool lock.
    // No worker may enter that allocator with a peer collective half-submitted.
    auto launch = [&](int layer) {
        AssertInFastLLM(submission.Wait(id, NcclSubmitRendezvous::Before, layer, 0), submission.Error());
        AssertInFastLLM(FastllmCudaGraphLaunch(graph.segments[layer]), "ERNIE decode graph launch failed");
        AssertInFastLLM(submission.Wait(id, NcclSubmitRendezvous::After, layer, 0), submission.Error());
    };
    try {
        if (full) {
            BindGraphStep(start, decoderLayers, cache);
            AssertInFastLLM(submission.Wait(id, NcclSubmitRendezvous::Before, 1, 0), submission.Error());
            AssertInFastLLM(FastllmCudaGraphLaunch(start < 2048 ? graph.full : graph.sparse), "ERNIE full decode graph launch failed");
            AssertInFastLLM(submission.Wait(id, NcclSubmitRendezvous::After, 1, 0), submission.Error());
            return;
        }
        for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
            launch(layer);
            auto &io = graph.IO(decoderLayers[layer].attention);
            Attend(layer, decoderLayers[layer].attention, start, cache[layer], io);
        }
        launch(decoderLayers.size());
    } catch (...) {
        submission.Abort("ERNIE decode submission failed");
        throw;
    }
}
} // namespace fastllm::ernie55
