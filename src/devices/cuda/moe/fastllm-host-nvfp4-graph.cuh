#include "devices/cuda/host-nvfp4-graph.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/disk/diskdevice.h"

namespace fastllm {
static std::vector<bool> CheckHostGraphLayers(const std::vector<std::vector<Data *>> &layers,
        const std::vector<std::string> &placements, int device, const MoeExchangeLoad *load, bool exchange) {
    if (device < 0 || layers.empty() || layers.size() != placements.size() ||
        layers.front().size() < 4 || !layers.front()[2] || !layers.front()[3]) return {};
    const auto &gate = layers.front()[2]->dims, &down = layers.front()[3]->dims;
    if (gate.size() != 2 || down.size() != 2 || down[0] != gate[1] ||
        down[1] <= 0 || down[1] > INT_MAX / 2 || gate[0] != 2 * down[1] ||
        gate[1] <= 0 || gate[1] % 128 || down[1] % 128) return {};
    const std::vector<int> graphDevice{device};
    std::vector<bool> staged;
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        const auto &table = layers[layer];
        const auto &placement = placements[layer];
        const bool disk = placement == "disk";
        const bool numa = placement == "numa" || placement.rfind("numa:", 0) == 0;
        const bool host = disk || placement == "cpu" || (exchange && numa);
        if (!host && placement != "cuda") {
            std::map<int, int> ratios;
            if (placement.compare(0, 5, "cuda:") != 0 ||
                ParseDeviceIds(placement, "cuda", ratios) != graphDevice) return {};
        }
        if (table.size() != layers.front().size() || table.size() % 2 || table[0] || table[1]) return {};
        for (size_t i = 2; i < table.size(); ++i) {
            auto *w = table[i];
            if (!w || w->dims != (i % 2 ? down : gate) ||
                w->multiDeviceData || !w->numasData.empty() || w->isDiskWeight != disk) return {};
            if (w->dataType != NVFP4_BLOCK_16_E4M3 && (!exchange || disk || !ExchangeType(w->dataType))) return {};
            if (host && exchange && !disk && w->dataType != NVFP4_BLOCK_16_E4M3) {
                if (!w->cpuData || !ExchangeMatrix(*w)) return {};
            } else if (host) {
                if (w->dataDevice != CPU || w->blockK != 1 || w->blockM != 16 ||
                    w->scales.size() != (i % 2 ? 1 : 2) ||
                    (disk ? !CopyDiskNVFP4Record(*w, nullptr) :
                     !w->cpuData && (!load || !load->offsets.count(w)))) return {};
            } else if (w->dataDevice != CUDA || w->dataDeviceIds != graphDevice) {
                // Marlin can release the source cudaData after repacking. The
                // resident segment's own warmup/capture checks its GPU layout.
                return {};
            }
        }
        staged.push_back(host);
    }
    if (std::find(staged.begin(), staged.end(), true) == staged.end()) return {};
    return staged;
}

std::vector<bool> HostNVFP4Graph::PrepareExchange(const std::vector<std::vector<Data *>> &layers,
        const std::vector<std::string> &placements, int device, int topk, MoeExchangeLoad *load) {
    auto mask = ExchangeLimit() ? CheckHostGraphLayers(layers, placements, device, load, true) : std::vector<bool>{};
    if (mask.empty()) {
        if (load) CancelMoeExchangeLoad(*load);
        return {};
    }
    if (!PrepareMoeExchange(layers, placements, device, topk, load)) return {};
    return mask;
}

std::vector<bool> HostNVFP4Graph::StagedLayers(const std::vector<std::vector<Data *>> &layers,
        const std::vector<std::string> &placements, int device, const MoeExchangeLoad *load) {
    return CheckHostGraphLayers(layers, placements, device, load, false);
}

struct HostNVFP4Graph::Impl {
    struct Layer {
        Impl *workspace;
        const std::vector<Data *> *weights;
        cudaGraph_t graph = nullptr;
        cudaGraph_t parallel = nullptr, sibling = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~Layer() {
            if (exec) cudaGraphExecDestroy(exec);
            if (parallel) cudaGraphDestroy(parallel);
            if (graph) cudaGraphDestroy(graph);
        }
    };
    struct {
        int32_t *routeSlots = nullptr;
        uint8_t *records = nullptr;
    } deviceCache;
    int device = -1, topk = 0;
    bool ready = false;
    OffloadLayout layout;
    int32_t *ids = nullptr;
    uint8_t *records = nullptr;
    Data gateOutput;
    std::vector<std::shared_ptr<NVFP4Split>> splits;
#ifdef _WIN32
    std::vector<std::weak_ptr<PageableExpertSource>> producers;
#endif
    std::map<int, std::unique_ptr<Layer>> layers;
    std::exception_ptr failure;

    ~Impl() {
        if (device < 0) return;
        const int previous = FastllmCudaGetDevice();
        FastllmCudaSetDevice(device);
        cudaStreamSynchronize(cudaStreamPerThread);
        layers.clear();
        if (deviceCache.records) cudaFree(deviceCache.records);
        if (deviceCache.routeSlots) cudaFree(deviceCache.routeSlots);
        if (ids) cudaFreeHost(ids);
        if (records) cudaFreeHost(records);
        gateOutput.FreeSpace();
        FastllmCudaSetDevice(previous);
    }

    bool Allocate(const Data &gate, const Data &down, int routes, DataType type) {
        if (device >= 0) return ready && device == FastllmCudaGetDevice() && routes == topk &&
            gateOutput.dataType == type && layout.hidden == gate.dims[1] && layout.inter == down.dims[1];
        device = FastllmCudaGetDevice();
        topk = routes;
        layout.hidden = gate.dims[1]; layout.inter = down.dims[1];
        layout.gateBlockK = layout.downBlockK = 1;
        layout.gateBlockM = layout.downBlockM = 16;
        layout.gateScaleCols = layout.hidden / 16; layout.downScaleCols = layout.inter / 16;
        layout.gateBytes = gate.GetBytes(); layout.downBytes = down.GetBytes();
        layout.downOffset = AlignUp(layout.gateBytes, 16);
        layout.scalesOffset = AlignUp(layout.downOffset + layout.downBytes, 16);
        layout.recordStride = AlignUp(layout.scalesOffset + 3 * sizeof(float), 128);
        gateOutput.dataType = type;
        gateOutput.UpdateUnitSize();
        gateOutput.Resize({routes, layout.inter});
        gateOutput.ToDevice(CUDA, {device}, false);
        gateOutput.Allocate(false);
        ready = gateOutput.cudaData != nullptr;
        return ready;
    }

    bool PrepareGather() {
        const size_t bytes = layout.recordStride * topk;
        if (!ids && cudaMallocHost(&ids, topk * sizeof(int32_t)) != cudaSuccess) return false;
        if (!records) {
            if (cudaMallocHost(&records, bytes) != cudaSuccess) return false;
            std::memset(records, 0, bytes);
        }
        if (!deviceCache.records && cudaMalloc(&deviceCache.records, bytes) != cudaSuccess) return false;
        if (deviceCache.routeSlots) return true;
        if (cudaMalloc(&deviceCache.routeSlots, topk * sizeof(int32_t)) != cudaSuccess) return false;
        std::iota(ids, ids + topk, 0);
        if (cudaMemcpy(deviceCache.routeSlots, ids, topk * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess)
            return true;
        cudaFree(deviceCache.routeSlots);
        deviceCache.routeSlots = nullptr;
        return false;
    }

    static void CUDART_CB Gather(void *raw) noexcept {
        auto &layer = *static_cast<Layer *>(raw);
        auto &s = *layer.workspace;
        // No CUDA API (including allocators) is called by this host node.
        try {
            for (int r = 0; r < s.topk; ++r) {
                const int id = s.ids[r];
                if (id < 0 || size_t(id) >= layer.weights->size() / 2 - 1)
                    throw std::runtime_error("Host NVFP4 graph received an invalid expert ID");
                uint8_t *record = s.records + r * s.layout.recordStride;
                const auto &gate = *(*layer.weights)[2 + id * 2];
                const auto &down = *(*layer.weights)[3 + id * 2];
                auto copy = [](const Data &w, uint8_t *dst) {
                    if (w.isDiskWeight) {
                        if (!CopyDiskNVFP4Record(w, dst)) throw std::runtime_error("Invalid disk NVFP4 record");
                    } else {
                        if (!w.cpuData || w.dataType != NVFP4_BLOCK_16_E4M3)
                            throw std::runtime_error("Host NVFP4 graph lost its compact CPU source");
                        std::memcpy(dst, w.cpuData, w.GetBytes());
                    }
                };
                copy(gate, record); copy(down, record + s.layout.downOffset);
                std::memcpy(record + s.layout.scalesOffset, gate.scales.data(), 2 * sizeof(float));
                std::memcpy(record + s.layout.scalesOffset + 2 * sizeof(float), down.scales.data(), sizeof(float));
            }
        } catch (...) {
            if (!s.failure) s.failure = std::current_exception();
        }
    }
};

HostNVFP4Graph::HostNVFP4Graph() : impl(new Impl) {}
HostNVFP4Graph::~HostNVFP4Graph() = default;

void *HostNVFP4Graph::Child(int layer) const {
    auto it = impl->layers.find(layer);
    return it == impl->layers.end() ? nullptr : it->second->graph;
}

void *HostNVFP4Graph::ParallelChild(int layer, void *independent) {
    auto it = impl->layers.find(layer);
    if (!independent || it == impl->layers.end()) return nullptr;
    auto &l = *it->second;
    auto shared = static_cast<cudaGraph_t>(independent);
    if (l.parallel) return l.sibling == shared ? l.parallel : nullptr;
    // The staged branch owns gateOutput, routing scratch and its mailbox.
    // Neither branch uses the other's scratch. Launch the router side first
    // so the CPU can start while the shared projection is still running.
    cudaGraph_t fork = nullptr;
    cudaGraphNode_t node = nullptr;
    if (cudaGraphCreate(&fork, 0) != cudaSuccess ||
        cudaGraphAddChildGraphNode(&node, fork, nullptr, 0, l.graph) != cudaSuccess ||
        cudaGraphAddChildGraphNode(&node, fork, nullptr, 0, shared) != cudaSuccess) {
        if (fork) cudaGraphDestroy(fork);
        cudaGetLastError();
        return nullptr;
    }
    l.sibling = shared;
    return l.parallel = fork;
}

void *HostNVFP4Graph::Prepare(int layer, const std::vector<Data *> &table, const Data &input,
                              const Data &index, const Data &score, Data &output) {
    if (void *graph = Child(layer)) return graph;
    if (table.size() < 4 || !table[2] || !table[3]) return nullptr;
    int tableId = -1;
    auto *group = FindGroup(table.data(), static_cast<int>(table.size()), &tableId);
    if (table[2]->dataDevice != CPU || table[3]->dataDevice != CPU ||
        ((table[2]->dataType != NVFP4_BLOCK_16_E4M3 || table[3]->dataType != NVFP4_BLOCK_16_E4M3) &&
         (!group || !group->exchange || !group->exchange->active)) ||
        table[2]->dims.size() != 2 || table[3]->dims.size() != 2) return nullptr;
    const int routes = index.Count(0);
    if (!input.cudaData || !score.cudaData || !index.cudaData || routes < 1 || routes > kMaxTopK ||
        score.dataType != FLOAT32 || score.Count(0) != routes ||
        (index.dataType != INT32 && index.dataType != INT32PARAM) ||
        input.Count(0) != table[2]->dims[1] ||
        (input.dataType != FLOAT32 && input.dataType != FLOAT16 && input.dataType != BFLOAT16)) return nullptr;
    if (group && group->layout.swigluLimit != 0.f) return nullptr;
    auto &s = *impl;
    if (!s.Allocate(*table[2], *table[3], routes, input.dataType)) return nullptr;
    output.dataType = input.dataType;
    output.UpdateUnitSize();
    output.Resize(input.dims);
    output.ToDevice(CUDA, {s.device}, false);
    output.Allocate(false);
    auto child = std::make_unique<Impl::Layer>();
    child->workspace = &s; child->weights = &table;
    // Initialize the shared device cache outside capture. Its GPU lookup
    // runs on every replay, so only misses visit the pageable host source.
    auto *cache = group && !group->compactHostWeights.empty() ? GetDeviceCache(*group) : nullptr;
    if (group && group->exchange && (!cache || !group->exchange->active ||
        group->exchange->topk != routes || group->exchange->device != s.device)) return nullptr;
    if (!cache && !s.PrepareGather()) return nullptr;
    // Indexed FP8 only exposes per-expert partials for FP32 activations.
    const bool typedSplit = group && group->exchange &&
        HostExchangeProjectionSupported(*table[2]) && HostExchangeProjectionSupported(*table[3]) &&
        (table[2]->dataType != FP8_E4M3 || input.dataType == FLOAT32);
    const bool adaptive = cache && NVFP4CpuSplitEnabled() && routes > 1 &&
        HostNVFP4DecodeSupported(input.dataType) &&
        ((group->layout.weightType == NVFP4_BLOCK_16_E4M3 && SupportsNVFP4WideDecode(group->layout)) || typedSplit);
    if (adaptive && !cache->nvfp4Split) {
        try {
            auto plan = std::make_shared<NVFP4Split>(*group, *cache, routes, input.dataType);
            if (plan->Init()) cache->nvfp4Split = std::move(plan);
            else cudaGetLastError();
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[Fastllm] NVFP4 split unavailable: %s. Using GPU cache.\n", e.what());
        }
    }
    const bool split = adaptive && cache->nvfp4Split && cache->nvfp4Split->topk == routes &&
        cache->nvfp4Split->type == input.dataType;
    if (split && std::find(s.splits.begin(), s.splits.end(), cache->nvfp4Split) == s.splits.end())
        s.splits.push_back(cache->nvfp4Split);
    auto stream = cudaStreamPerThread;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;
    const float *scores = static_cast<const float *>(score.cudaData);
    // Indexed expert kernels take a two-dimensional token matrix. The model
    // graph may retain a batch/sequence axis on the same stable storage.
    Data x, y;
    x.FakeFrom(input, 0); x.Resize({1, s.layout.hidden});
    y.FakeFrom(output, 0); y.Resize(x.dims);
    bool ok;
    if (split) {
        const auto *ids = static_cast<const int32_t *>(index.cudaData);
        ok = input.dataType == FLOAT16
            ? cache->nvfp4Split->Capture<half>(*cache, tableId, x, ids, scores, s.gateOutput, y)
            : cache->nvfp4Split->Capture<float>(*cache, tableId, x, ids, scores, s.gateOutput, y);
    } else if (cache) {
        const auto &layout = group->LayerLayout(tableId);
        const auto *backend = FindExpertCacheBackend(layout.weightType);
        ok = backend && EnsureCachedExperts(group, cache, tableId,
                 static_cast<const int32_t *>(index.cudaData), routes, stream) &&
             backend->compute(x, s.gateOutput, y, layout, *cache, scores, routes, nullptr);
    } else {
        ok = cudaMemcpyAsync(s.ids, index.cudaData, routes * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaLaunchHostFunc(stream, Impl::Gather, child.get()) == cudaSuccess &&
            cudaMemcpyAsync(s.deviceCache.records, s.records, routes * s.layout.recordStride, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    if (ok && !cache) {
        if (input.dataType == FLOAT32)
            ok = LaunchNVFP4Cache<float>(input, s.gateOutput, output, s.layout, s.deviceCache, scores, routes);
        else if (input.dataType == FLOAT16)
            ok = LaunchNVFP4Cache<half>(input, s.gateOutput, output, s.layout, s.deviceCache, scores, routes);
        else
            ok = LaunchNVFP4Cache<__nv_bfloat16>(input, s.gateOutput, output, s.layout, s.deviceCache, scores, routes);
    }
    const auto ended = cudaStreamEndCapture(stream, &child->graph);
    if (!ok || ended != cudaSuccess || !child->graph ||
        cudaGraphInstantiate(&child->exec, child->graph, nullptr, nullptr, 0) != cudaSuccess) return nullptr;
    auto graph = child->graph;
#ifdef _WIN32
    if (cache && cache->pageableSource && cache->pageableSource->worker.joinable() &&
        std::none_of(s.producers.begin(), s.producers.end(), [&](const auto &p) {
            return p.lock() == cache->pageableSource;
        })) s.producers.emplace_back(cache->pageableSource);
#endif
    s.layers.emplace(layer, std::move(child));
    return graph;
}

void HostNVFP4Graph::WakeForReplay() {
    for (auto &split : impl->splits) split->WakeForReplay();
#ifdef _WIN32
    for (auto &p : impl->producers)
        if (auto source = p.lock()) source->WakeForReplay();
#endif
}

bool HostNVFP4Graph::Launch(int layer) {
    WakeForReplay();
    return cudaGraphLaunch(impl->layers.at(layer)->exec, cudaStreamPerThread) == cudaSuccess;
}
void HostNVFP4Graph::OverlapCacheUpdate(const std::function<void()> &tail) {
    if (impl->splits.empty()) { tail(); return; }
    for (size_t i = 1; i < impl->splits.size(); ++i) impl->splits[i]->OverlapCacheUpdate([] {});
    impl->splits.front()->OverlapCacheUpdate(tail);
}
void HostNVFP4Graph::Finish() {
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        throw std::runtime_error("Host NVFP4 graph execution failed");
    if (impl->failure) std::rethrow_exception(impl->failure);
    for (auto &split : impl->splits) split->Observe();
}
}
