#pragma once

#include "qwen3.h"
#include "utils/adaptive_draft.h"

namespace fastllm {
    class QwenDFlashRuntime;
    struct MuseDraftRequest;
    class MuseGlimmerModel final : public Qwen3Model {
    public:
        MuseGlimmerModel();
        ~MuseGlimmerModel() override;
        void OnResponseContextCreated(ResponseContext *ctx) override;
        void OnResponseContextFinished(ResponseContext *ctx) override;
        void OnResponseContextRemoved(ResponseContext *ctx) override;
        bool PopPendingResponseToken(ResponseContext *ctx, int previous, int &token) override;
        int QueryPagedPrefixCacheExtra(ResponseContext *ctx, int length) const override;
        bool UseGenericHistoryCache() const override;
        long long GetAutoWarmupCudaRuntimeReserveBytes(int device, int batch) const override;
        std::vector<int> ForwardGPU(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) override;
        void InitParams() override;
        void Prepare() override;
        ModelContextSpec GetContextSpec() const override { return {false, false, "text_config."}; }
        bool SupportsKvMem() const override { return true; }
        bool SupportsKvMemBatch() const override { return true; }
        void ConfigureKvMem(const KvMemConfig &config) override;
        void OnAutoWarmupFinished() override;
        int GetKVCacheRetainedTokens(int layer) const override;
        // Media requests skip the text-only draft session and use the target's
        // native window eviction, just like media on a server without a draft.
        bool SupportsKvMemVision() const override { return true; }
        std::vector<int> ForwardBatch(
            int batch, const Data &inputIds, const Data &attentionMask, const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) override;
        std::vector<int> ForwardBatch(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) override;
        std::vector<int> ForwardMultimodal(const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const std::map<std::string, std::vector<Data *>> &inputs, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) override;
        std::map<std::string, std::vector<std::pair<std::string, DataType>>>
            GetTensorMap(const std::vector<std::string> &names) override;

    private:
        int originalContext = 0;
        void TrimWindow(int batch, const std::vector<std::pair<Data *, Data *>> &cache);
        std::vector<int> ForwardMuse(
            int batch, const Data &inputIds, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &cache, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits);
        std::unique_ptr<QwenDFlashRuntime> draft;
        struct DraftStats {
            AdaptiveDraftWindow window;
            DraftPathCost cost;
        };
        bool adaptiveDraft = false;
        std::map<std::pair<int, bool>, DraftStats> draftStats;
        DraftWidths AllowedDrafts(int batch) const;
        std::mutex draftMutex;
        std::map<Data *, std::shared_ptr<MuseDraftRequest>> draftRequests;
        std::shared_ptr<MuseDraftRequest> DraftRequest(Data *key);
        void EncodeVision(const std::vector<Data *> &frames, int device, Data &features);
        std::vector<bool> windowedVision;
        bool ijPositions = false;
        int visionDevice = -2;
        int visionWidth = 0, visionHeads = 0, visionSide = 0, patchWidth = 0;
        float visionEps = 1e-5f;
        int imageToken = -1, videoToken = -1;
        float queryScale = 1;
        bool prepared = false;
    };
}
