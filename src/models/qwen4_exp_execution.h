#pragma once
#include "qwen4_exp.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
namespace fastllm {
    inline constexpr int kQwen4DenseCacheMaxGrowth = 8192;
    inline const std::string kQwen4MtpExpertPrefix = "mtp.layers.0.mlp.experts.";
    inline bool Qwen4HasNvfp4Experts(const std::vector<Data *> &weights) {
        return weights.size() > 2 && weights[2] &&
            (weights[2]->dataType == NVFP4_BLOCK_16_E4M3 || weights[2]->dataType == NVFP4_BLOCK_16_E4M3_PACKED);
    }
    // A forward may borrow a full elastic cache without changing the model's
    // configured placement or any concurrent worker's execution plan.
    struct Qwen4ResidentExperts : FastllmCudaResidentExperts {
        Qwen4ResidentExperts() = default;
        Qwen4ResidentExperts(const Qwen4ResidentExperts &) = delete;
        Qwen4ResidentExperts &operator=(const Qwen4ResidentExperts &) = delete;
        const Qwen4ExpModel *owner = nullptr;
        static inline thread_local const Qwen4ResidentExperts *active = nullptr;
        static const Qwen4ResidentExperts *Get(const Qwen4ExpModel *model) {
            return active && active->owner == model ? active : nullptr;
        }
        static ExecutionMode Mode(const Qwen4ExpModel *model) {
            return Get(model) ? ExecutionMode::Gpu : model->GetExecutionMode();
        }
        void Enter(const Qwen4ExpModel *model) { owner = model; previous = active; active = this; }
        ~Qwen4ResidentExperts() { if (owner) active = previous; }
    private:
        const Qwen4ResidentExperts *previous = nullptr;
    };
    extern thread_local bool qwen4MtpDecodeEquivalentTarget;
    extern thread_local bool qwen4IndependentDecode;
    extern thread_local bool qwen4ThreadTpExecution;
    extern thread_local bool qwen4SpReduceScatter;
    void Qwen4BatchView(Data &view, const Data &source, int start, int rows);
    void Qwen4BatchPack(const std::vector<Data*> &parts, Data &output);
    void Qwen4AttentionInput(const Data &input, Data &output, DataType type);
    void Qwen4PrefillTemporaries(std::initializer_list<Data *> tensors);
    int Qwen4MtpDraftsPerStep();
    const char *Qwen4TensorDumpDirectory();
    bool Qwen4StartsWith(const std::string &value, const std::string &prefix);
    bool Qwen4EndsWith(const std::string &value, const std::string &suffix);
    bool Qwen4ParsePackedExpertName(const std::string &name, const std::string &languagePrefix,
                                    int blockCnt, int &layer, bool &isGate);
    bool Qwen4CudaOnlyDeviceMap(const std::map<std::string, int> &deviceMap);
    bool Qwen4CudaOrNumaOnlyDeviceMap(const std::map<std::string, int> &deviceMap);
    void Qwen4EnsureAppendCapacity(Data &cache, const Data &append, int axis, int quantum,
                                   int maxGrowth, bool geometricGrowth, int reserveTokens = 0);
    int Qwen4AxisCapacity(const Data &data, int axis);
    int Qwen4RoundUpCacheCapacity(int requiredCapacity, int quantum);
    bool Qwen4TpDecodeFitsCapacityClass(const GenerationConfig &config, int indexerBudget);
    Data Qwen4BuildCausalMask(int previousLength, int sequence);
    float Qwen4TopProbability(Data &logits, float maxLogit);
#ifdef USE_CUDA
    bool Qwen4RemoteResidentExpert(const std::vector<Data *> &weights, int device);
    bool Qwen4ReusePrefillWorkspace(int sequence);
    bool Qwen4PrepareDecodeGraphTensor(Data &destination, const Data &source, int device);
    bool Qwen4PrepareDecodeGraphWorkspace(Data &workspace, DataType dataType,
                                          const std::vector<int> &dims, int device);
    void Qwen4BorrowCudaStorage(Data &destination, const Data &source);
    bool Qwen4BorrowCudaTensor(const Data &source, Data &destination, bool linear,
                               bool sharePages = true);
#endif
    // Forward orchestration depends on this interface, not on graph/KV internals.
    struct Qwen4ExpModel::ForwardState {
        enum Action { Skip, Continue, Complete };
        std::unique_ptr<ForwardWorkspace> work;
        ForwardState(Qwen4ExpModel &model, ExecutionMode graphMode, int batch, const Data &inputIds,
                     const Data &attentionMask, const Data &positionIds,
                     std::vector<std::pair<Data, Data>> &pastKeyValues,
                     const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                     std::vector<std::vector<float> *> *retLogits, Data *targetMultiHidden,
                     std::vector<int> *allVerificationTokens,
                     std::vector<unsigned char> *verificationAccepted,
                     TargetVerificationCapture *verificationCapture, bool recordPrefixSnapshot,
                     bool allowDecodeCudaGraph, bool decodeEquivalentGdn,
                     const std::vector<int> *hostInputTokens,
                     bool materializeCausalMaskOnGraphFallback, const Data *precomputedEmbedding,
                     PrefillStageContext *prefill);
        ~ForwardState();
        int FirstLayer() const;
        int EndLayer() const;
        int BeginLayer(int &layer);
        Action RunAttention(int layer);
        void EndLayer(int layer);
        void RunExperts(int layer);
        void BeginHybridStep();
        void Prepare();
        void PrefetchExperts(int layer);
        std::vector<int> Finish();
    };
} // namespace fastllm
