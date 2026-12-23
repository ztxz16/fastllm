//
// Created by huangyuyang on 4/29/25.
//

#ifndef FASTLLM_QWEN3_H
#define FASTLLM_QWEN3_H

#include "basellm.h"
#include "cmath"
#include "utils/persistent_worker_group.h"

#include <atomic>
#include <iostream>
#include <map>
#include <mutex>
#include <unordered_map>

namespace fastllm {
    class Qwen3Model: public basellm {
    public:
        Qwen3Model (); // 构造函数

        virtual ~Qwen3Model() override;

        virtual void InitParams(); // 初始化参数信息
        ModelContextSpec GetContextSpec() const override { return {true, false, ""}; }

        // 推理
        virtual int Forward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <float> *logits = nullptr);

        std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);
        
        virtual std::vector <int> ForwardV2(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector <int> ForwardGPU(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);
        
        // 是否需要生成AttentionMask
        virtual bool NeedAttentionMask(int qlen, int klen);

        // 根据输入的tokens生成LLM推理的输入
        virtual void FillLLMInputsBatch(std::vector <std::vector <float> > &inputTokens,
                                        const std::vector <std::map <std::string, int> > &params,
                                        Data &inputIds, Data &attentionMask, Data &positionIds);

        virtual void Prepare(); // 预处理

        virtual void WarmUp(); // 预热

        bool SupportsKvMem() const override { return true; }
        uint64_t KvMemLayerBytesPerToken(int) const override { return 2 * GetDataBytes(kvCacheDataType, num_key_value_heads, head_dim); }
        virtual bool CanUseGPUForward() const override;

        virtual void OnAutoWarmupFinished() override;

        virtual long long GetAutoWarmupCudaRuntimeReserveBytes(int deviceId, int batch) const override;

        virtual void WarmupCudaRuntimeBuffers(int batch) override;

        virtual PagedCacheManager* GetPagedKVCacheManager(int layerIndex, bool isKey) const override;
        virtual std::vector<std::pair<int, PagedCacheManager*> > GetPagedKVCacheManagers(int layerIndex, bool isKey) const override;

        virtual std::string MakeInput(const std::string &history, int round, const std::string &input); // 根据历史信息和当前输入生成prompt

        virtual std::string MakeHistory(const std::string &history, int round, const std::string &input, const std::string &output); // 根据当前回复更新history

        std::pair<std::vector<float>, std::vector<float>> UpdateRotaryPosEmb(float base, float factor, int seqLen = 0); // 更新位置编码

    protected:
        // Optional post-normalized, gated decoder. Empty for ordinary Qwen3.
        struct GatedDecoder {
            std::vector<int> windowLeft, rotaryDims;
            int fullLayer = -1;
            bool fullTable(int layer) const { return fullLayer >= 0 && windowLeft[layer] < 0; }
            float postNormEps = 0, outputMultiplier = 1, softcap = 0;
            bool enabled() const { return !windowLeft.empty(); }
        } gated;
        // Optional hooks for a packed speculative pass on one CUDA device.
        // The caller owns the feature buffers for the duration of ForwardGPU.
        struct GatedCapture {
            std::vector<Data *> inputs;
            std::function<std::vector<int>(Data &)> verify;
            int blockSize = 0;
            // Per-shape graph storage includes full-vocabulary logits. Bound
            // total resident rows as active requests enter and leave a batch.
            static bool CacheBatch(int batch, int peak) {
                return batch > 0 && batch <= 32 &&
                    (batch <= 4 || batch == peak || (batch & (batch - 1)) == 0);
            }
        };
        GatedCapture *gatedCapture = nullptr;
        bool IsThreadTensorParallelEnabled() const;

        std::vector <int> ForwardV2ThreadTensorParallel(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits = nullptr);

        void ForwardSingleGPU(
                int gpuId,
                std::map <int, int> ratios,
                int batch,
                const Data &inputIds,
                const Data &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                bool all1,
                bool isPrefill,
                bool tensorParallel,
                bool firstTensorParallelRank,
                int pagedCacheLayerOffset,
                Data &logits,
                Data *precomputedHiddenStates = nullptr);

        bool ForwardSingleGPUDecodeGraph(
                int gpuId,
                std::map <int, int> ratios,
                int batch,
                const Data &inputIds,
                const Data &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                bool all1,
                bool isPrefill,
                bool tensorParallel,
                bool firstTensorParallelRank,
                int pagedCacheLayerOffset,
                Data &logits);

        void PreCaptureCudaGraphAfterWarmup();

        Data &GetThreadTensorParallelBias(const std::string &name);

        RoPEType rope_type = RoPEType::BASE;

        float rope_base = 10000.f;

        float rope_factor = 1.f;

        int num_key_value_heads = num_attention_heads;

        float rms_norm_eps = 1e-6;

        bool mergeQKV = false;
        bool mergeSwiglu = false;

        std::unordered_map <std::string, Data> threadTpEmptyBiases;
        int threadTpPagedCacheBase = -1;
        std::mutex threadTpWeightPrepareLock;
        std::atomic<bool> singleGpuWeightsPrepared{false};
        std::atomic<bool> threadTpWeightsPrepared{false};
        std::atomic<bool> cudaGraphPreCaptureRunning{false};
        std::vector <int> threadTpPreparedDevices;
        std::map <int, int> threadTpPreparedRatios;
        std::vector <std::map <int, std::vector <std::pair <int, int> > > > threadTpKVHeadSchemes;
        std::map <int, std::vector <std::pair <int, int> > > threadTpLmHeadScheme;
        PersistentWorkerGroup threadTpWorkerGroup;
    };
}

#endif //FASTLLM_QWEN3_H
