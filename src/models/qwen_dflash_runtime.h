#pragma once

#include "models/qwen3_5.h"
#include "utils.h"
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#endif

namespace fastllm {
    struct QwenDFlashSession;

    // Preserve FASTLLM_CUDA_CUSTOM_ALLREDUCE across Qwen3_5Model() ctor so constructing
    // the DFlash helper runtime never disables graph-safe custom all-reduce for Qwen4.
    struct QwenDFlashEnvPreserve {
        bool hadCustomAr = false;
        std::string savedCustomAr;
        QwenDFlashEnvPreserve() {
            if (const char *v = std::getenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE")) {
                hadCustomAr = true;
                savedCustomAr = v;
            }
        }
        void Restore() const {
#if !defined(_WIN32)
            if (hadCustomAr) ::setenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE", savedCustomAr.c_str(), 1);
            else ::unsetenv("FASTLLM_CUDA_CUSTOM_ALLREDUCE");
#endif
        }
    };

    // The DFlash checkpoint owns its transformer and selector. The target supplies
    // feature rows, the embedding and the vocabulary projection at execution time.
    class QwenDFlashRuntime : private QwenDFlashEnvPreserve, private Qwen3_5Model {
    public:
        using Session = DFlashContext;
        explicit QwenDFlashRuntime(basellm &target) {
            QwenDFlashEnvPreserve::Restore();
            embed_dim = target.embed_dim;
            block_cnt = target.block_cnt;
            max_positions = target.max_positions;
            weight.dicts = target.weight.dicts;
            ConfigureDFlash();
            AssertInFastLLM(std::is_sorted(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end()) &&
                std::adjacent_find(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end()) == dflashTargetLayerIds.end() &&
                dflashTargetLayerIds.back() + 1 < block_cnt, "DFlash capture layers must precede an attention block.");
            target.weightMergeRules.insert(target.weightMergeRules.end(), weightMergeRules.begin(), weightMergeRules.end());
            target.weight.linearNames.insert(weight.linearNames.begin(), weight.linearNames.end());
        }

        auto MapExternalWeights(const std::vector<std::string> &names) {
            std::vector<std::string> external;
            for (const auto &name : names) {
                if (name.rfind("layers.", 0) == 0 || name.rfind("candidate_selector.", 0) == 0 ||
                    name == "fc.weight" || name == "hidden_norm.weight" || name == "norm.weight") {
                    external.push_back(name);
                }
            }
            return GetTensorMap(external);
        }
#ifdef USE_CUDA
        using Qwen3_5Model::ReserveDFlashProposalSlots;
#endif
        int Lookahead() const { return dflashRuntimeBlockSize - 1; }
        int EffectiveLookahead(int batch) const { return EffectiveDFlashBlockSize(batch) - 1; }
        using Qwen3_5Model::DFlashWindowReserveBytes;
        long long DraftGraphBytes(int device, bool root, long long vocab, int maxBatch, bool largestFirst) const {
            // Qwen4 runs the draft on the root, with an optional peer vocabulary
            // shard. Use the loaded shard width, including alignment padding.
            long long localVocab = root ? vocab : 0;
            if (HasTp2DraftHeads()) localVocab = DFlashTp2HeadRows(device);
            const long long graphLanes = int64_t(maxBatch) * (maxBatch + 1LL) / 2;
            long long scratchLanes = graphLanes;
            if (largestFirst) {
                // The serial proposal and peer-head graphs each share scratch.
                // The CUDA pool can reuse a block up to twice the requested
                // size. Allow a workset per size class and a separate scalar path.
                scratchLanes = maxBatch > 1 ? 1 : 0;
                for (int lanes = maxBatch; lanes > 0; lanes /= 2) scratchLanes += lanes;
            }
            const long long headRows = Lookahead();
            long long bytes = scratchLanes * headRows * localVocab * (sizeof(float) + sizeof(uint16_t));
            if (root) {
                const long long qkv = int64_t(dflashHeads + 2 * dflashKvHeads) * dflashHeadDim;
                const long long layerElements = 6LL * embed_dim + 2 * qkv + 3LL * dflashIntermediateSize;
                bytes += scratchLanes * dflashCheckpointBlockSize * dflashLayers * layerElements * sizeof(uint16_t);
                // Each batch owns the transition scores read by its selector.
                bytes += graphLanes * headRows * dflashSelectorTopK * dflashSelectorTopK * sizeof(float);
            }
            return bytes;
        }
        int SlidingWindow() const { return dflashSlidingWindow; }
        int BoundDevice() const { return bound ? boundDevice : -1; }
        int SelectorTopK() const { return dflashSelectorTopK; }
        int Layers() const { return dflashLayers; }
        int KvHeads() const { return dflashKvHeads; }
        int HeadDim() const { return dflashHeadDim; }
        size_t PrefillFeatureBytes(int rows, DataType activation) const {
            const int cappedRows = (dflashSlidingWindow > 1)
                ? std::min(rows, dflashSlidingWindow - 1) : rows;
            return dflashTargetLayerIds.size() * GetDataBytes(activation, cappedRows, embed_dim);
        }
        bool Captures(int layer) const {
            return std::binary_search(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end(), layer - 1);
        }
        void Capture(QwenDFlashSession &session, int layer, const Data &input, bool borrow = false, int skipRows = 0) const;
        void SkipTokens(QwenDFlashSession &session, int count) const;
        void EnsureBound(basellm &target, int device);
        void BindForTpRank0(basellm &parent, int device, bool deferHeadForTp2 = false,
                            const std::vector<int> &tpDevices = {});
        void BindTp2DraftHeads(const std::vector<int> &devices, const std::vector<Data*> &lmHeadShards) {
            PrepareDFlashTp2DraftHeads(devices, lmHeadShards);
        }
        int DraftableAfterCommit(const std::vector<QwenDFlashSession*> &sessions,
                                 const std::vector<int> &committed) const;
        bool HasTp2DraftHeads() const { return bool(dflashPeerHeadCache); }
        bool UsesTp2PeerDraftHead(const std::vector<const GenerationConfig*> &configs) const {
            if (!HasTp2DraftHeads() || configs.empty()) return false;
            // Peer GPU spin-wait draft head requires the allocation-free graphed sampled path;
            // eager greedy draft allocates temporary tensors on rank 0 which can deadlock with
            // rank 1 peer spin-wait kernels under CUDA peer-access/MPS.
            return GetFastllmEnv().cudaGraph && std::all_of(configs.begin(), configs.end(),
                [](const GenerationConfig *c) { return c && !c->IsSimpleGreedy(); });
        }
        bool UsesGraphTpBackbone() const { return dflashTpPairedMlpPrepared && boundTpDevices.size() > 1; }
        void SetTp2PeerHeadActive(bool active) { dflashTpPeerHeadActive = active; }
        bool HasDraftBatchExec(int device, int batch) const {
            return HasDFlashDraftBatchExec(device, batch);
        }
        bool HasTp2PeerDraftHeadExec(int peerDevice, int rows) const {
            return HasDFlashTp2PeerDraftHeadExec(peerDevice, rows);
        }
        void CaptureTp2PeerDraftHeadOnly(int peerDevice, int rows) {
            CaptureDFlashTp2PeerDraftHeadOnly(peerDevice, rows);
        }
        void LaunchTp2PeerDraftHead(int peerDevice, int rows, bool allowCapture = true) {
            LaunchDFlashTp2PeerDraftHead(peerDevice, rows, allowCapture);
        }
        bool HasSplitPeerDraftReady() const { return HasDFlashSplitPeerDraftReady(); }
        void LaunchSplitPeerDraftRank(int peerDevice) { LaunchDFlashSplitPeerDraftRank(peerDevice); }
        void *GetSplitPeerL0DoneEvent(int peerDevice) const { return GetDFlashSplitPeerL0DoneEvent(peerDevice); }
        void SetSplitPeersLaunched(bool launched) { dflashSplitPeersLaunched = launched; }
        void BindEmbedding(basellm &target, int device);
        bool PreparePrecomputeScratch(int device, int rows,
                                      Data &scComb, Data &scProj, Data &scProjBf16,
                                      Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                                      Data &outAllKv) {
            if (bound && boundDevice >= 0 && boundDevice != device) return false;
            return PrepareDFlashPrecomputeScratch(device, rows, scComb, scProj, scProjBf16,
                scCtx, scHalf, scAllKvFp16, outAllKv);
        }
        const void *sm70FcPeerShards[8] = {};
        bool PrepareSm70Tp4Fc(int device) {
            return PrepareDFlashSm70Tp4Fc(device, sm70FcPeerShards);
        }
        bool PrecomputeAllKv(int device, int rows, std::vector<Data> &features,
                             Data &scComb, Data &scProj, Data &scProjBf16,
                             Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                             Data &outAllKv,
                             bool tp4FcSharded = false) {
            return PrecomputeDFlashTargetAllKv(device, rows, features, scComb, scProj, scProjBf16,
                scCtx, scHalf, scAllKvFp16, outAllKv, tp4FcSharded);
        }
        void SetPrecomputedAllKv(QwenDFlashSession &session, const Data &allKv, int rows) const;
        void ClearPrecomputedAllKv(QwenDFlashSession &session) const;
        std::vector<int> Advance(basellm &target, QwenDFlashSession &session, int committed, int anchor,
                                 const GenerationConfig &config, bool allowDeviceProposal = false,
                                 int skipPrefix = 0);
        int AppendBatch(basellm &target, const std::vector<QwenDFlashSession*> &sessions,
                        const std::vector<int> &committed);
        using DraftBatchAsync = DFlashDraftBatchAsync;
        std::vector<std::vector<int>> DraftBatch(basellm &target, int device,
                                                 const std::vector<QwenDFlashSession*> &sessions,
                                                 const std::vector<int> &anchors,
                                                 const std::vector<const GenerationConfig*> &configs,
                                                 DraftBatchAsync *asyncOut = nullptr,
                                                 const std::function<void()> &beforeLaunch = {});
        std::vector<std::vector<int>> FinishDraftBatch(DraftBatchAsync &state);
        void SetBatchPendingProposals(DraftBatchAsync &state) const;
        DFlashDeviceProposalView PendingProposal(const QwenDFlashSession &session) const;
        void ClearPendingProposal(QwenDFlashSession &session) const;
        void MaterializePendingPrefix(QwenDFlashSession &session, std::vector<int> &tokens) const;
#ifdef USE_CUDA
        struct HostProposal {
            const int *tokens;
            const int *ids;
            const float *probs;
        };
        HostProposal ReadHostProposal(const QwenDFlashSession &session,
                                      const std::vector<int> &targetInputs) const;
        void Verify(const QwenDFlashSession &session, Data &logits, const std::vector<int> &targetInputs,
                    const GenerationConfig &config, std::vector<int> &output, std::vector<unsigned char> &accepted);
        void VerifyBatch(const std::vector<const QwenDFlashSession*> &sessions, Data &logits,
                         const std::vector<const std::vector<int>*> &targetInputs,
                         const std::vector<const GenerationConfig*> &configs,
                         std::vector<std::vector<int>*> &outputs,
                         std::vector<std::vector<unsigned char>*> &accepteds);
#endif
    private:
        bool bound = false;
        std::vector<int> boundTpDevices;
        int boundDevice = -1;
    };

    struct QwenDFlashSession {
        QwenDFlashRuntime::Session proposal;
        std::vector<Data> features;
        int prefillSkipPrefix = 0;
    };

    inline int QwenDFlashRuntime::DraftableAfterCommit(const std::vector<QwenDFlashSession*> &sessions,
                                                        const std::vector<int> &committed) const {
        int count = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int64_t next = int64_t(sessions[i]->proposal.committedTokens) + committed[i];
            if (Qwen35DFlashDraftFitsContext(max_positions, dflashCheckpointBlockSize, next)) ++count;
        }
        return count;
    }

    inline void QwenDFlashRuntime::SetBatchPendingProposals(DraftBatchAsync &state) const {
#ifdef USE_CUDA
        SetDFlashBatchPendingProposals(state);
        state.active = false;
        state.contexts.clear();
#else
        (void)state;
#endif
    }
    inline DFlashDeviceProposalView QwenDFlashRuntime::PendingProposal(const QwenDFlashSession &session) const {
        return GetDFlashDeviceProposalView(session.proposal);
    }
    inline void QwenDFlashRuntime::ClearPendingProposal(QwenDFlashSession &session) const {
        ClearDFlashDeviceProposalPending(session.proposal);
    }
    inline void QwenDFlashRuntime::MaterializePendingPrefix(QwenDFlashSession &session, std::vector<int> &tokens) const {
        const size_t width = tokens.size();
        MaterializeDFlashDeviceProposal(session.proposal, tokens);
        AssertInFastLLM(tokens.size() >= width, "Incomplete DFlash token prefix.");
        tokens.resize(width);
    }

    inline void QwenDFlashRuntime::SkipTokens(QwenDFlashSession &session, int count) const {
        if (count > 0) {
            if ((int)session.proposal.draftKeyValues.size() != dflashLayers) {
                session.proposal.draftKeyValues.resize(dflashLayers);
            }
            session.proposal.committedTokens += count;
        }
        session.features.clear();
    }

    inline void QwenDFlashRuntime::Capture(QwenDFlashSession &session, int layer, const Data &input, bool borrow, int skipRows) const {
        // Qwen HC features are read by the following layer's attention input mixer.
        auto it = std::lower_bound(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end(), layer - 1);
        if (it == dflashTargetLayerIds.end() || *it != layer - 1) return;
        const int totalRows = (input.dims.size() == 3) ? input.dims[1] : 0;
        if (skipRows > 0 && totalRows > 0 && skipRows >= totalRows) return;
        session.features.resize(dflashTargetLayerIds.size());
        auto &dst = session.features[it - dflashTargetLayerIds.begin()];
        if (skipRows > 0 && input.dims.size() == 3 && input.dims[0] == 1 &&
            input.dataDevice == CUDA && input.cudaData && !input.multiDeviceData) {
            const int tailRows = totalRows - skipRows;
            const int cols = input.dims[2];
            const size_t elemBytes = size_t(input.unitSize) / size_t(std::max(1, input.unitSizeDiv));
            const size_t rowBytes = size_t(cols) * elemBytes;
            const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds.front();
            if (dst.cudaDataBorrowed) dst.FreeSpace();
            dst.FreeSpace();
            dst.isFake = false;
            dst.cudaDataBorrowed = false;
            dst.multiDeviceData = false;
            dst.dataType = input.dataType;
            dst.UpdateUnitSize();
            dst.dataDevice = DataDevice::CUDA;
            dst.dataDeviceIds = {dev};
            dst.Resize({1, tailRows, cols});
            dst.Allocate(false);
            FastllmCudaCopyFromDeviceToDevice(
                dst.cudaData,
                static_cast<uint8_t *>(input.cudaData) + size_t(skipRows) * rowBytes,
                size_t(tailRows) * rowBytes);
            return;
        }
        if (borrow && input.dataDevice == CUDA && input.cudaData && !input.multiDeviceData) {
            dst.FreeSpace();
            dst.isFake = false;
            dst.dataType = input.dataType;
            dst.UpdateUnitSize();
            dst.dataDevice = DataDevice::CUDA;
            dst.dataDeviceIds = input.dataDeviceIds;
            dst.dims = input.dims;
            dst.strides = input.strides;
            dst.expansionDims = input.expansionDims;
            dst.expansionSize = input.expansionSize;
            dst.expansionBytes = input.expansionBytes;
            dst.cudaData = input.cudaData;
            dst.cudaDataBorrowed = true;
            dst.multiDeviceData = false;
        } else {
            if (dst.cudaDataBorrowed) dst.FreeSpace();
            dst.CopyFrom(input);
        }
    }

    inline void QwenDFlashRuntime::EnsureBound(basellm &target, int device) {
#ifdef USE_CUDA
        if (!bound) {
            auto &source = target.weight.weight;
            for (auto it = source.begin(); it != source.end();) {
                auto current = it++;
                if (current->first.rfind("dflash.", 0) == 0) weight.weight.insert(source.extract(current));
            }
            BindEmbedding(target, device);
            auto original = weight.weight.find(QwenDFlashCheckpointHead);
            Data &head = original == weight.weight.end() ? source.at("lm_head.weight") : original->second;
            head.ToDevice(CUDA, {device}, true);
            dflashTargetLmHead = &head;
            AssertInFastLLM(HasDFlashWeights(), "DFlash draft checkpoint is incomplete.");
            bound = true;
        }
#else
        (void)target; (void)device;
#endif
    }

    inline void QwenDFlashRuntime::BindForTpRank0(basellm &parent, int device, bool deferHeadForTp2,
                                                  const std::vector<int> &tpDevices) {
#ifdef USE_CUDA
        if (bound) return;
        const int prevDevice = FastllmCudaGetDevice();
        FastllmCudaSetDevice(device);
        this->boundDevice = device;
        const bool enableSm70Tp4Mlp =
            deferHeadForTp2 && tpDevices.size() >= 2 && FastllmCudaRuntimeArch() == 70 &&
            tpDevices.front() == device;
        if (enableSm70Tp4Mlp) {
            this->deviceMap.clear();
            for (int d : tpDevices) {
                this->deviceMap["cuda:" + std::to_string(d)] = 1;
            }
            this->dflashTpBackboneDecisionMade = false;
            this->boundTpDevices = tpDevices;
        } else {
            this->deviceMap = {{"cuda:" + std::to_string(device), 1}};
            this->dflashTpBackboneDecisionMade = true;
            this->boundTpDevices.clear();
        }
        auto &source = parent.weight.weight;
        for (auto it = source.begin(); it != source.end();) {
            auto current = it++;
            if (current->first.rfind("dflash.", 0) == 0) weight.weight.insert(source.extract(current));
        }
        auto original = weight.weight.find(QwenDFlashCheckpointHead);
        const bool independentHead = original != weight.weight.end();
        Data &parentHead = independentHead ? original->second : source.at("lm_head.weight");
        const bool wasCpu = parentHead.dataDevice == CPU;
        if (!deferHeadForTp2) {
            parentHead.ToDevice(CUDA, {device}, true);
        }
        {
            Data &view = weight["lm_head.weight"];
            if (deferHeadForTp2) {
                view.dataType = parentHead.dataType;
                view.UpdateUnitSize();
                view.Resize(parentHead.dims);
                view.name = "lm_head.weight";
                view.weightType = parentHead.weightType;
            } else {
                view.FakeFrom(parentHead, 0);
                view.Resize(parentHead.dims);
                view.blockK = parentHead.blockK;
                view.blockM = parentHead.blockM;
                view.scales = parentHead.scales;
                view.name = "lm_head.weight";
                view.weightType = parentHead.weightType;
            }
            const std::string embName = language_prefix + "embed_tokens.weight";
            Data &parentEmb = source.at(embName);
            Data &eview = weight[embName];
            eview.FakeFrom(parentEmb, 0);
            eview.Resize(parentEmb.dims);
            eview.name = embName;
            eview.weightType = parentEmb.weightType;
            if (parentEmb.dataDevice == CPU) {
                eview.lockInCPU = true;
            }
        }
        AssertInFastLLM(HasDFlashWeights(), "DFlash TP draft checkpoint is incomplete.");
        PrepareDFlashWeightsForDevice(device);
        if (!deferHeadForTp2) {
            if (!dflashNvfp4DraftLmHead.dims.empty()) {
                Data &view = weight["lm_head.weight"];
                view = Data();
                view.FakeFrom(dflashNvfp4DraftLmHead, 0);
                view.Resize(dflashNvfp4DraftLmHead.dims);
                view.name = "lm_head.weight";
                view.weightType = dflashNvfp4DraftLmHead.weightType;
                if (independentHead) weight.weight.erase(QwenDFlashCheckpointHead);
            } else if (independentHead) {
                weight.weight.erase("lm_head.weight");
                auto node = weight.weight.extract(QwenDFlashCheckpointHead);
                node.key() = node.mapped().name = "lm_head.weight";
                weight.weight.insert(std::move(node));
            } else {
                Data &owned = weight["lm_head.weight"];
                owned = Data();
                owned.CopyFrom(parentHead);
                owned.blockK = parentHead.blockK;
                owned.blockM = parentHead.blockM;
                owned.scales = parentHead.scales;
                owned.ToDevice(CUDA, {device}, true);
            }
            if (!independentHead && wasCpu) {
                parentHead.ToDevice(CPU);
            }
        }
        bound = true;
        FastllmCudaClearBigBufferAll();
        FastllmCudaReleaseIdleCachedBuffers(device);
        if (prevDevice >= 0 && prevDevice != device) {
            FastllmCudaSetDevice(prevDevice);
        }
#else
        (void)parent; (void)device; (void)deferHeadForTp2;
#endif
    }

    inline void QwenDFlashRuntime::BindEmbedding(basellm &target, int device) {
#ifdef USE_CUDA
        const std::string name = language_prefix + "embed_tokens.weight";
        Data &owner = target.weight.weight.at(name);
        if (owner.isFake && owner.dataDevice == CUDA && owner.cudaData != nullptr && !owner.lockInCPU) {
            // Shared host-pinned UVA embed_tokens: accessible from every GPU including draft GPU 4!
            Data &view = weight[name];
            view = Data();
            view.FakeFrom(owner, 0);
            view.Resize(owner.dims);
            view.name = name;
            view.weightType = owner.weightType;
            view.dataDevice = CUDA;
            view.dataDeviceIds = {device};
            view.cudaData = owner.cudaData;
            view.lockInCPU = false;
            return;
        }
        // Host TP ranks borrow the same table. Moving a rank's view to
        // CUDA can release the CPU storage still used by its peers.
        const bool hostLookup = owner.lockInCPU || GetLowMemMode() || !GetCudaEmbedding();
        const bool peerCuda = !hostLookup && owner.dataDevice == CUDA && owner.cudaData != nullptr &&
            !owner.dataDeviceIds.empty() && owner.dataDeviceIds[0] != device;
        if (!peerCuda) {
            owner.ToDevice(hostLookup ? CPU : CUDA, {device}, true);
        }
        Data &view = weight[name];
        view = Data();
        view.FakeFrom(owner, 0);
        view.Resize(owner.dims);
        view.name = name;
        view.weightType = owner.weightType;
        view.lockInCPU = hostLookup;
#else
        (void)target; (void)device;
#endif
    }

    inline void QwenDFlashRuntime::SetPrecomputedAllKv(QwenDFlashSession &session, const Data &allKv, int rows) const {
#ifdef USE_CUDA
        auto &dst = session.proposal.precomputedAllKv;
        if (!dst.cudaDataBorrowed) dst.FreeSpace();
        dst.dataType = allKv.dataType;
        dst.UpdateUnitSize();
        dst.dataDevice = CUDA;
        dst.dataDeviceIds = allKv.dataDeviceIds;
        dst.dims = allKv.dims;
        dst.strides = allKv.strides;
        dst.expansionDims = allKv.expansionDims;
        dst.expansionSize = allKv.expansionSize;
        dst.expansionBytes = allKv.expansionBytes;
        dst.cudaData = allKv.cudaData;
        dst.cudaDataBorrowed = true;
        dst.multiDeviceData = false;
        session.proposal.precomputedRows = rows;
        session.proposal.hasPrecomputedAllKv = true;
#else
        (void)session; (void)allKv; (void)rows;
#endif
    }

    inline void QwenDFlashRuntime::ClearPrecomputedAllKv(QwenDFlashSession &session) const {
        session.proposal.hasPrecomputedAllKv = false;
        session.proposal.precomputedRows = 0;
    }

    inline std::vector<int> QwenDFlashRuntime::Advance(basellm &target, QwenDFlashSession &session,
            int committed, int anchor, const GenerationConfig &config, bool allowDeviceProposal,
            int skipPrefix) {
#ifdef USE_CUDA
        const int clampedSkip = std::max(0, std::min(skipPrefix, committed));
        const int activeCommitted = committed - clampedSkip;
        if (clampedSkip > 0) {
            if ((int)session.proposal.draftKeyValues.size() != dflashLayers) {
                session.proposal.draftKeyValues.resize(dflashLayers);
            }
            session.proposal.committedTokens += clampedSkip;
        }
        if (activeCommitted <= 0) {
            session.features.clear();
            return {};
        }
        AssertInFastLLM(!session.features.empty() && session.features.front().dataDevice == CUDA,
                        "DFlash requires captured CUDA attention inputs.");
        const int srcDevice = session.features.front().dataDeviceIds.empty() ? FastllmCudaGetDevice() :
            session.features.front().dataDeviceIds.front();
        const int device = (bound && boundDevice >= 0) ? boundDevice : srcDevice;
        EnsureBound(target, device);
        AppendDFlashTargetHidden(device, activeCommitted, session.proposal, session.features);
        session.features.clear();
        std::vector<int> out;
        if (anchor >= 0) out = RunDFlashDraft(device, {device}, anchor, config, session.proposal, allowDeviceProposal);
        if (device != srcDevice) FastllmCudaSetDevice(srcDevice);
        return out;
#else
        (void)skipPrefix;
        ErrorInFastLLM("DFlash requires CUDA.");
#endif
        return {};
    }

    inline int QwenDFlashRuntime::AppendBatch(basellm &target,
            const std::vector<QwenDFlashSession*> &sessions,
            const std::vector<int> &committed) {
#ifdef USE_CUDA
        AssertInFastLLM(!sessions.empty() && sessions.size() == committed.size(),
                        "DFlash batch append input mismatch.");
        AssertInFastLLM(!sessions[0]->features.empty() && sessions[0]->features.front().dataDevice == CUDA,
                        "DFlash batch append requires captured CUDA attention inputs.");
        const int srcDevice = sessions[0]->features.front().dataDeviceIds.empty() ? FastllmCudaGetDevice() :
            sessions[0]->features.front().dataDeviceIds.front();
        const int device = (bound && boundDevice >= 0) ? boundDevice : srcDevice;
        EnsureBound(target, device);
        if (!(dflashWeightsPrepared && dflashWeightsPreparedDevice == device && dflashTpBackboneDecisionMade)) {
            PrepareDFlashWeightsForDevice(device);
        }
        const size_t batch = sessions.size();
        const size_t numFeat = dflashTargetLayerIds.size();
        bool packed = false;
        if (device == srcDevice && batch >= 1 && numFeat > 0) {
            bool contiguous = true;
            std::vector<int> offsets(batch, 0);
            int totalRows = 0;
            DataType featType = DataType::FLOAT32;
            for (size_t b = 0; b < batch && contiguous; ++b) {
                if (sessions[b]->features.size() != numFeat) { contiguous = false; break; }
                const auto &f0 = sessions[b]->features[0];
                if (f0.dataDevice != CUDA || !f0.cudaData || f0.dims.size() != 3 ||
                    f0.dims[0] != 1 || f0.dims[2] != embed_dim) { contiguous = false; break; }
                if (b == 0) featType = f0.dataType;
                offsets[b] = totalRows;
                totalRows += f0.dims[1];
            }
            const size_t elemBytes = (featType == DataType::FLOAT16 || featType == DataType::BFLOAT16) ? 2 : 0;
            if (contiguous && elemBytes > 0 && totalRows > 0) {
                for (size_t f = 0; f < numFeat && contiguous; ++f) {
                    const uint8_t *basePtr = static_cast<const uint8_t*>(sessions[0]->features[f].cudaData);
                    for (size_t b = 0; b < batch; ++b) {
                        const auto &df = sessions[b]->features[f];
                        const int devB = df.dataDeviceIds.empty() ? device : df.dataDeviceIds.front();
                        const uint8_t *expectPtr = basePtr + size_t(offsets[b]) * embed_dim * elemBytes;
                        if (df.dataDevice != CUDA || df.dataType != featType || devB != device ||
                            df.cudaData != expectPtr || df.dims.size() != 3 || df.dims[0] != 1 ||
                            df.dims[2] != embed_dim || df.strides.size() != 3 ||
                            df.strides[1] != size_t(embed_dim) || df.strides[2] != 1) {
                            contiguous = false;
                            break;
                        }
                    }
                }
            } else {
                contiguous = false;
            }
            if (contiguous) {
                bool allPre = sessions[0]->proposal.hasPrecomputedAllKv &&
                    sessions[0]->proposal.precomputedRows == totalRows &&
                    sessions[0]->proposal.precomputedAllKv.cudaData != nullptr;
                for (size_t b = 1; b < batch && allPre; ++b) {
                    if (!sessions[b]->proposal.hasPrecomputedAllKv ||
                        sessions[b]->proposal.precomputedRows != totalRows ||
                        sessions[b]->proposal.precomputedAllKv.cudaData != sessions[0]->proposal.precomputedAllKv.cudaData) {
                        allPre = false;
                    }
                }
                if (allPre) {
                    std::vector<DFlashContext*> contexts(batch);
                    for (size_t b = 0; b < batch; ++b) contexts[b] = &sessions[b]->proposal;
                    packed = AppendDFlashPrecomputedBatch(device, offsets, committed, contexts,
                        sessions[0]->proposal.precomputedAllKv);
                    for (size_t b = 0; b < batch; ++b) {
                        sessions[b]->proposal.hasPrecomputedAllKv = false;
                        sessions[b]->proposal.precomputedRows = 0;
                    }
                }
            }
            if (contiguous && !packed) {
                speculativeDFlashHiddenStates.clear();
                speculativeDFlashHiddenStates.resize(numFeat);
                for (size_t f = 0; f < numFeat; ++f) {
                    auto &view = speculativeDFlashHiddenStates[f];
                    const auto &src0 = sessions[0]->features[f];
                    view.dataType = featType;
                    view.UpdateUnitSize();
                    view.dataDevice = CUDA;
                    view.dataDeviceIds = {device};
                    view.dims = {1, totalRows, embed_dim};
                    view.strides = {size_t(totalRows) * embed_dim, size_t(embed_dim), 1};
                    view.expansionDims = view.dims;
                    view.expansionSize = size_t(totalRows) * embed_dim;
                    view.expansionBytes = view.expansionSize * elemBytes;
                    view.cudaData = src0.cudaData;
                    view.cudaDataBorrowed = true;
                    view.multiDeviceData = false;
                }
                std::vector<DFlashContext*> contexts(batch);
                for (size_t b = 0; b < batch; ++b) contexts[b] = &sessions[b]->proposal;
                Data packet, combined;
                packed = GatherDFlashAcceptedHidden(device, offsets, committed, contexts, packet, combined);
                speculativeDFlashHiddenStates.clear();
                if (packed) {
                    AppendDFlashAcceptedBatch(device, committed, contexts, packet, combined);
                }
            }
        }
        if (!packed) {
            for (size_t b = 0; b < batch; ++b) {
                AppendDFlashTargetHidden(device, committed[b], sessions[b]->proposal, sessions[b]->features);
            }
        }
        for (size_t b = 0; b < batch; ++b) sessions[b]->features.clear();
        if (device != srcDevice) FastllmCudaSetDevice(srcDevice);
        return device;
#else
        (void)target; (void)sessions; (void)committed;
        ErrorInFastLLM("DFlash requires CUDA.");
        return -1;
#endif
    }

    inline std::vector<std::vector<int>> QwenDFlashRuntime::DraftBatch(basellm &target, int device,
            const std::vector<QwenDFlashSession*> &sessions,
            const std::vector<int> &anchors,
            const std::vector<const GenerationConfig*> &configs,
            DraftBatchAsync *asyncOut,
            const std::function<void()> &beforeLaunch) {
#ifdef USE_CUDA
        if (sessions.empty()) {
            if (beforeLaunch) beforeLaunch();
            return {};
        }
        const int prevDevice = FastllmCudaGetDevice();
        const int targetDev = (bound && boundDevice >= 0) ? boundDevice : device;
        EnsureBound(target, targetDev);
        if (targetDev != prevDevice) FastllmCudaSetDevice(targetDev);
        std::vector<DFlashContext*> contexts(sessions.size());
        for (size_t b = 0; b < sessions.size(); ++b) contexts[b] = &sessions[b]->proposal;
        const std::vector<int> draftDevs =
            (dflashTpPairedMlpPrepared && boundTpDevices.size() > 1) ? boundTpDevices : std::vector<int>{targetDev};
        auto ret = RunDFlashDraftBatch(targetDev, draftDevs, anchors, configs, contexts, asyncOut, beforeLaunch);
        if (targetDev != prevDevice) FastllmCudaSetDevice(prevDevice);
        return ret;
#else
        (void)target; (void)device; (void)sessions; (void)anchors; (void)configs; (void)asyncOut; (void)beforeLaunch;
        ErrorInFastLLM("DFlash requires CUDA.");
        return {};
#endif
    }

    inline std::vector<std::vector<int>> QwenDFlashRuntime::FinishDraftBatch(DraftBatchAsync &state) {
#ifdef USE_CUDA
        const int prevDevice = FastllmCudaGetDevice();
        auto ret = FinishDFlashDraftBatchAsync(state);
        if (prevDevice >= 0 && FastllmCudaGetDevice() != prevDevice) FastllmCudaSetDevice(prevDevice);
        return ret;
#else
        (void)state;
        ErrorInFastLLM("DFlash requires CUDA.");
        return {};
#endif
    }

#ifdef USE_CUDA
    inline QwenDFlashRuntime::HostProposal QwenDFlashRuntime::ReadHostProposal(
            const QwenDFlashSession &session, const std::vector<int> &targetInputs) const {
        const int count = int(targetInputs.size()) - 1;
        const auto pv = PendingProposal(session);
        if (pv.pending) {
            AssertInFastLLM(count > 0 && pv.slots >= count && pv.topK == dflashSelectorTopK &&
                pv.hostTokens && pv.hostIds && pv.hostProbs && pv.readyEvent,
                "DFlash pending proposal is incomplete.");
            // Both sparse and dense verification may read proposal probabilities on the host.
            FastllmCudaEventSynchronize(pv.readyEvent);
            return {pv.hostTokens, pv.hostIds, pv.hostProbs};
        }
        const auto &q = session.proposal;
        AssertInFastLLM(count > 0 && q.proposalTokens.size() >= size_t(count) &&
            std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + count, targetInputs.begin() + 1) &&
            q.proposalCandidateIds.size() >= size_t(count) * dflashSelectorTopK &&
            q.proposalCandidateProbs.size() >= size_t(count) * dflashSelectorTopK,
            "DFlash proposal probabilities are missing.");
        return {q.proposalTokens.data(), q.proposalCandidateIds.data(), q.proposalCandidateProbs.data()};
    }

    inline void QwenDFlashRuntime::Verify(const QwenDFlashSession &session, Data &logits,
            const std::vector<int> &targetInputs, const GenerationConfig &config, std::vector<int> &output,
            std::vector<unsigned char> &accepted) {
        const int rows = int(targetInputs.size()), count = rows - 1;
        const auto proposal = ReadHostProposal(session, targetInputs);
        const std::vector<float> temps(rows, config.temperature), ps(rows, config.top_p);
        const std::vector<int> ks(rows, config.top_k);
        int length = 0;
        output.resize(rows);
        AssertInFastLLM(FastllmCudaDFlashRejectionSampling((float*)logits.cudaData, temps.data(), ks.data(), ps.data(),
            proposal.tokens, proposal.ids, proposal.probs, output.data(), &length,
            1, count, dflashSelectorTopK, logits.dims.back()) && length >= 0 && length <= count,
            "DFlash rejection sampling failed.");
        accepted.assign(count, 0);
        std::fill_n(accepted.begin(), length, 1);
    }

    inline void QwenDFlashRuntime::VerifyBatch(
            const std::vector<const QwenDFlashSession*> &sessions, Data &logits,
            const std::vector<const std::vector<int>*> &targetInputs,
            const std::vector<const GenerationConfig*> &configs,
            std::vector<std::vector<int>*> &outputs,
            std::vector<std::vector<unsigned char>*> &accepteds) {
        const int batch = int(sessions.size());
        AssertInFastLLM(batch > 0 && targetInputs.size() == size_t(batch) &&
                        configs.size() == size_t(batch) && outputs.size() == size_t(batch) &&
                        accepteds.size() == size_t(batch), "DFlash batch verify shape mismatch.");
        const int rows = int(targetInputs[0]->size());
        const int count = rows - 1;
        const int topK = dflashSelectorTopK;
        const int vocab = logits.dims.back();
        std::vector<float> temps(size_t(batch) * rows), ps(size_t(batch) * rows);
        std::vector<int> ks(size_t(batch) * rows);
        std::vector<int> draftToks(size_t(batch) * count);
        std::vector<int> candIds(size_t(batch) * count * topK);
        std::vector<float> candProbs(size_t(batch) * count * topK);
        for (int b = 0; b < batch; ++b) {
            AssertInFastLLM(int(targetInputs[b]->size()) == rows, "DFlash batch verify row mismatch.");
            const auto proposal = ReadHostProposal(*sessions[b], *targetInputs[b]);
            const int rowBase = b * rows;
            for (int r = 0; r < rows; ++r) {
                temps[rowBase + r] = configs[b]->temperature;
                ks[rowBase + r] = configs[b]->top_k;
                ps[rowBase + r] = configs[b]->top_p;
            }
            std::memcpy(draftToks.data() + size_t(b) * count, proposal.tokens, size_t(count) * sizeof(int));
            std::memcpy(candIds.data() + size_t(b) * count * topK, proposal.ids,
                        size_t(count) * topK * sizeof(int));
            std::memcpy(candProbs.data() + size_t(b) * count * topK, proposal.probs,
                        size_t(count) * topK * sizeof(float));
        }
        std::vector<int> allOut(size_t(batch) * rows, -1);
        std::vector<int> lengths(batch, 0);
        AssertInFastLLM(FastllmCudaDFlashRejectionSampling((float*)logits.cudaData,
            temps.data(), ks.data(), ps.data(), draftToks.data(), candIds.data(), candProbs.data(),
            allOut.data(), lengths.data(), batch, count, topK, vocab),
            "DFlash batch rejection sampling failed.");
        for (int b = 0; b < batch; ++b) {
            AssertInFastLLM(lengths[b] >= 0 && lengths[b] <= count,
                            "DFlash batch rejection sampling invalid accepted length.");
            outputs[b]->assign(allOut.begin() + size_t(b) * rows, allOut.begin() + size_t(b + 1) * rows);
            accepteds[b]->assign(count, 0);
            std::fill_n(accepteds[b]->begin(), lengths[b], 1);
        }
    }
#endif
}
