#pragma once
#include "basellm.h"
#include "ernie55-layers.h"

namespace fastllm {
class Ernie55Model final : public basellm {
  public:
    Ernie55Model();
    ~Ernie55Model() override;
    std::string MakeInput(const std::string &history, int round, const std::string &input) override;
    std::string MakeHistory(const std::string &history, int round, const std::string &input,
                            const std::string &output) override;
    void InitParams() override;
    void WarmUp() override;
    bool SetSaveHistoryChat(bool save) override;
    // ERNIE's physical pages belong to its TP ranks, outside the global dense KV managers.
    PagedCacheManager *GetPagedKVCacheManager(int, bool) const override { return nullptr; }
    bool DeferHistoryCacheRestore() const override { return saveHistoryChat; }
    bool TryRestoreRequestHistory(ResponseContext *) override;
    void AddPromptCache(const std::vector<int> &) override;
    bool PopPendingResponseToken(ResponseContext *, int previous, int &token) override;
    bool CanAdmitResponseContext(const ResponseContext *) const override;
    bool TryAdmitResponseContext(ResponseContext *) override;
    void OnResponseContextRemoved(ResponseContext *) override;
    void OnResponseContextFinished(ResponseContext *) override;
    void SetDataType(DataType type) override;
    void SetMoeAtype(DataType type) override;
    void SetKVCacheDataType(DataType type) override;
    std::map<std::string, std::vector<std::pair<std::string, DataType>>>
    GetTensorMap(const std::vector<std::string> &names) override;
    bool UseGenericHistoryCache() const override { return false; }
    bool NeedAttentionMask(int, int) override { return false; }
    bool CanUseGPUForward() const override { return false; }
    bool ShouldDelaySpecialWeightCudaMove(const std::string &) const override { return true; }
    int Forward(const Data &, const Data &, const Data &, std::vector<std::pair<Data, Data>> &,
                const GenerationConfig &, const LastTokensManager &, std::vector<float> *) override;
    std::vector<int> ForwardBatch(int, const Data &, const std::vector<Data *> &, const std::vector<Data *> &,
                                  const std::vector<int> &, std::vector<std::pair<Data *, Data *>> &,
                                  const std::vector<GenerationConfig> &, const LastTokensManager &,
                                  std::vector<std::vector<float> *> *) override;

  private:
    void PrepareRuntime();
    struct Runtime;
    std::unique_ptr<Runtime> runtime;
    ernie55::DecoderLayers decoderLayers;
    int proposals = 0, draftBlock = 0, noiseToken = -1;
    float draftConfidence = 0;
    std::vector<int> ForwardDecodeBatch(const Data &, const std::vector<int> &, std::vector<std::pair<Data *, Data *>> &,
                                        const std::vector<GenerationConfig> &, const LastTokensManager &,
                                        std::vector<std::vector<float> *> *);
    int ForwardSequence(const Data &ids, int offset, int length, int start, Data &cache, const GenerationConfig &,
                        const LastTokensUnit &, std::vector<float> *);
};
} // namespace fastllm
