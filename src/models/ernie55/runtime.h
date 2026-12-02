#pragma once
#include "../../devices/cuda/ernie55/backend.h"
#include "prefix.h"
#include "devices/multicuda/ncclsubmitrendezvous.h"
#include <deque>
#include <functional>
#include <tuple>

namespace fastllm::ernie55 {
struct Request {
    int length = 0;
    int inputRows = 0, reservedRows = 0;
    std::vector<std::shared_ptr<PageBank>> pageBanks;
    std::vector<int> prompt;
    uint64_t prefixParent = 0, historyGeneration = 0;
    void Track(const std::shared_ptr<PrefixPage> &page, const DecoderLayers &decoderLayers, int rows);
    std::shared_ptr<PrefixPage> partial, recordingTail;
    int forkPage = 0;
    bool NeedsCheckpoint(int page, int pages) const {
        // Stable interior points for forks plus the last complete prompt page.
        if (page == pages || page == forkPage) return true;
        // Pages 1, 4, 16, ... remain useful across different prompt lengths.
        while (page % 4 == 0) page /= 4;
        return page == 1;
    }
    std::vector<std::shared_ptr<PrefixPage>> restored;
    std::vector<RequestRankCache> ranks;
    std::vector<std::array<Data, 3>> draftKV;
    std::deque<std::pair<int, int>> pending;
    int rounds = 0, proposed = 0, accepted = 0;
    Request(int tp, int layers) : draftKV(tp) {
        ranks.reserve(tp);
        for (int i = 0; i < tp; ++i) ranks.emplace_back(layers);
    }
};
struct DecodeGraph : GraphAttentionBuffers {
    Data residual, post, comb, logits;
    std::vector<void *> segments;
    // A separate tail can be skipped when callers request raw logits, masks or penalties.
    void *full = nullptr, *sparse = nullptr, *sample = nullptr;
    Data samplingWorkspace;
    void Init(int cudaDevice, int heads, int batch, int capacity, bool sparse);
    void PrepareSampling();
    bool BindSampling(const std::vector<GenerationConfig> &configs);
    void ReadSample(int *tokens);
    int device = -1;
    ~DecodeGraph();
};
struct Rank : CudaLayerBackend {
    using CudaLayerBackend::CudaLayerBackend;
    DecodeGraph graph;
    // Serialized replays can share writable activations. Declare storage first
    // so graph executables and their borrowed views are destroyed before it.
    std::map<std::tuple<int, DataType, uint64_t>, std::unique_ptr<Data>> batchStorage;
    std::map<std::pair<int, bool>, std::unique_ptr<DecodeGraph>> batchGraphs, smallEagerBatches;
    void ShareBatchStorage(DecodeGraph &g);
    void BatchBody(DecodeGraph &g, const DecoderLayers &decoderLayers);
    void WarmBatchGraph(DecodeGraph &g, const DecoderLayers &decoderLayers);
    bool CaptureBatchGraph(DecodeGraph &g, const DecoderLayers &decoderLayers);

    void FinishLayer(Data &residual, Data &post, Data &comb, Data &y, int layer, FeedForwardKind kind,
                     Data &next, bool verifying = false, bool batchDecode = false);
    void Draft(Data &hidden, int start, std::array<Data,3> &kv, Data &logits, Data *contraction);
    void GraphSegment(DecodeGraph &g, int segment, const DecoderLayers &decoderLayers, bool indexQueries = true);
    void BindGraphStep(int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache);
    void WarmGraph(const DecoderLayers &decoderLayers, int contextLimit);
    bool CaptureGraph(const DecoderLayers &decoderLayers);
    void ReplayGraph(Data &h, int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache,
                     NcclSubmitRendezvous &submission, bool full);
    void Decode(Data &hidden, int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache,
                Data &logits, std::array<Data,3> *features = nullptr, bool verifying = false);
};
using RankTask = std::function<void(Rank &)>;
using RunRanks = std::function<void(const RankTask &)>;
uint64_t KvMemoryGuard(uint64_t total);
uint64_t KvShortfall(const Rank &rank, const PrefixUsage &usage, uint64_t free, uint64_t total,
                     uint64_t additional, uint64_t rankLimit);
// Bind immutable shared pages before reclaiming cold cache entries. Private
// backing is obtained on every rank before the request can enter a collective.
void BindKvBanks(Request &request, const std::vector<std::unique_ptr<Rank>> &ranks, const DecoderLayers &layers);
bool CanPrefillWithoutExpandedKv(const Request &request, int promptRows, int chunkRows,
                                 const std::vector<std::unique_ptr<Rank>> &ranks, const DecoderLayers &layers);
bool ReserveKvRows(Request &request, int end, int dsaLayers, uint64_t auxiliaryBytes,
                   uint64_t rankLimit, PrefixStore &prefixes, bool evictPacked,
                   const std::vector<std::unique_ptr<Rank>> &ranks, const RunRanks &run);
void EmbedTokens(const Data &embedding, const std::vector<int> &tokens, int device, Data &hidden);
std::vector<int> Speculate(const RunRanks &run, const Data &embedding, const DecoderLayers &decoderLayers,
                           Request &request, int anchor, int noise, int block, int limit, float confidence, const GenerationConfig &config);
} // namespace fastllm::ernie55
