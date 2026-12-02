#pragma once
#include "graph-step.h"
#include "prefix-cache.h"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-mxfp4-marlin-tp.h"
#include "devices/cuda/fastllm-mxfp4-ep-generic.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "dispatch.h"
#include <array>
#include <memory>
#include <unordered_map>

namespace fastllm::ernie55 {
inline constexpr std::array<int, 3> LatentWidths{512, 64, 128};
struct LayerCache {
    Data window, compressed, values, scores;
    Data key, value, index;
    Data latent, rope;
    std::array<std::unique_ptr<PagedRows>, 3> mappings;
    std::vector<std::weak_ptr<PrefixShard>> prefix;
    LayerCache() {
        // Request history outlives prefill scratch. Keep its exact allocation size:
        // the eager pool may otherwise lend a 1 MiB projection buffer to each short KV.
        for (Data *tensor : {&window, &compressed, &values, &scores, &key, &value, &index, &latent, &rope})
            tensor->directMemory = true;
    }
    // Absolute position in slot zero after a decode graph adopts the chronological window.
    int windowOrigin = -1;
    bool provisional = false;
};
struct CudaLayerBackend;
class RequestRankCache {
public:
    explicit RequestRankCache(int count) : layers(count) {}
    RequestRankCache(const RequestRankCache &) = delete;
    RequestRankCache &operator=(const RequestRankCache &) = delete;
    RequestRankCache(RequestRankCache &&) = default;
    std::vector<LayerCache> &MutableLayers() {
        // Prefill, single-row decode and verification may replace storage or change the ring origin.
        reuseEnd = 0;
        return layers;
    }
    const GraphStep &BindBatchStep(CudaLayerBackend &rank, int position, const DecoderLayers &decoderLayers);

private:
    std::vector<LayerCache> layers;
    GraphStep step{};
    int reuseEnd = 0;
    std::vector<int *> rawLengths, historyLengths;
};

// Fixed-address handoff across the request-dependent attention step.
struct AttentionIO {
    Data q, kv, pe, values, scores, gate, iq, iw, index, heads, latent;
};
struct GraphAttentionBuffers {
    AttentionIO hca, dsa;
    Data step, indexScratch, selected, attentionScores;
    int hcaBlocks = 0;
    FastllmNaiveDecodeScratch dsaScratch;
    void InitAttentionBuffers(int device, int heads, int batch, int capacity, bool sparse);
    int ContextCapacity() const { return hcaBlocks * 128; }
    AttentionIO &IO(AttentionKind kind) { return kind == AttentionKind::Hca ? hca : dsa; }
};

enum class HcBranch { Attention, FeedForward };

// Rank-local weights, tensor-parallel collectives and operator dispatch for the decoder.
struct CudaLayerBackend {
    int device, size, id;
    std::unordered_map<std::string, std::unique_ptr<Data>> weights;
    std::shared_ptr<Mxfp4MarlinRank> marlin;
    std::shared_ptr<FastllmMxfp4GroupedTp> groupedMoe;
    CudaLayerBackend(int dev, int count, int rank) : device(dev), size(count), id(rank) {}
    ~CudaLayerBackend();
    Data &W(const std::string &name) { return *weights.at(name); }
    void Project(Data &x, const std::string &name, Data &y) { Linear(x, W(name), Data(), y); }
    void Reduce(Data &x) const {
        if (size > 1)
            FastllmNcclAllReduceNoCustom(x.cudaData, x.cudaData, x.Count(0), x.dataType, device);
    }
    bool ReplicateSharedExperts() const { return size == 4; }
    std::shared_ptr<GpuPagePool> pagePool;
    const PrefixCapture *recording = nullptr;
    GraphStep PrepareGraphStep(int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache);
    static bool SupportsSparseDecode() { return FastllmCudaRuntimeArch() >= 80; }
    static bool ParallelDecodeBranches(int rows) { return rows >= 2 && rows <= 64; }
    ScopedDispatch DecodeProjections(int rows) const;
    void RestorePrefix(const PrefixLayout &layout, int nextRows, const DecoderLayers &decoderLayers,
                       const std::vector<std::shared_ptr<PrefixPage>> &pages, std::vector<LayerCache> &layers,
                       std::array<Data, 3> &draft);
    bool compactDsa = false;
    // In compact mode all three histories are per-token BF16 vectors shared by local heads.
    void ReserveLatent(LayerCache &cache, int rows);
    bool HasDsaMapping(int layer) const;
    void Attention(Data &x, int layer, AttentionKind kind, int start, LayerCache &cache, Data &out);
    void DraftWindowAttention(Data &x, int layer, int start, Data &history, Data &out);
    // The graph can capture projection and output separately from request-bound KV updates.
    void ProjectAttention(Data &x, int layer, AttentionKind kind, bool indexQueries, AttentionIO &io);
    void Attend(int layer, AttentionKind kind, int start, LayerCache &cache, AttentionIO &io);
    void GraphAttention(GraphAttentionBuffers &g, int layer, AttentionKind kind, bool sparse, int batch);
    void FinishAttention(int layer, AttentionKind kind, AttentionIO &io, Data &out, bool batchDecode = false);
    void HcPreNorm(Data &h, int layer, HcBranch branch, Data &x, Data &post, Data &comb, bool batchDecode = false);
    void HcPost(Data &input, Data &streams, Data &post, Data &comb, Data &out, bool batchDecode);
    void GatherLogits(const Data &local, int rows, Data &full) const;
    void Head(Data &residual, Data &logits, bool draft = false, bool allRows = false, Data *contraction = nullptr, bool gather = false);
    void CommitDraft(std::array<Data,3> &features, int position, int count, std::array<Data,3> &kv);
    void FeedForward(Data &x, int layer, FeedForwardKind kind, Data &out, bool verifying);
private:
    bool ReserveDsa(LayerCache &cache, int rows);
    void ExpandDsaHistory(int layer, LayerCache &cache);
    static bool UseLatentDsaPrefill(int rows) { return rows >= 64; }
    void *prefillComm = nullptr, *routedReady = nullptr, *routedReduced = nullptr;
    void ProjectHca(Data &x, int layer, AttentionIO &io, bool compressHistory);
    void ProjectDsa(Data &x, int layer, bool indexQueries, AttentionIO &io, bool absorbed);
    void AttendHca(int layer, int start, LayerCache &cache, AttentionIO &io);
    void AttendDsa(int layer, int start, LayerCache &cache, AttentionIO &io);
    void AbsorbedDsa(int layer, int start, LayerCache &cache, AttentionIO &io);
    void GraphHca(GraphAttentionBuffers &g, int layer, bool sparse, int batch);
    void GraphDsa(GraphAttentionBuffers &g, int layer, bool sparse, int batch);
};
void FinishVerification(LayerCache &cache, AttentionKind kind, int start, int count);
void StageWeights(WeightMap &source, const std::vector<CudaLayerBackend *> &ranks, const DecoderLayers &target,
                  int draftLayers, bool groupedExperts);
void Append(Data &cache, Data &rows, int axis);
} // namespace fastllm::ernie55
