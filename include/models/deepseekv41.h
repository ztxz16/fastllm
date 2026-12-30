//
// DeepSeek-V4.1 系列模型（DeepSeek-V4.1-Flash）。
//
// 相对 DeepSeek-V4 的架构变化（参考 hfmodels/DeepSeek-V4.1-Flash/inference/model.py）：
//   1. Hyper-Connections 的 pre/post/comb 系数由"上一个子层"计算、"下一个子层"使用：
//      attention 使用上一层 FFN 产出的 pre，FFN 使用本层 attention 产出的 pre，
//      最后一层 FFN 产出的 pre 用于 lm_head 前的 hc_pre。第一层 attention 使用 one-hot pre。
//   2. 跨层共享压缩 KV：compress_ratios 取值 0 / 1 / 2。只有 kv_source_layer_ids 中的层
//      拥有 compressor 与 compress_kv_cache，其后（直到下一个 source 之前）的层直接读取
//      该 cache；index_source_layer_ids 中的层运行 indexer，其它层复用最近 index source
//      的 top-k 结果。ratio 1 的 compressor 是纯投影（无 gate），ratio 2 做 softmax 池化。
//   3. 两级 indexer：candidate_source_layer_id 层先按 candidate_block_size 分块选出
//      candidate_topk_blocks 个块，之后的 index source 只在这些块内部做 top-k。
//      indexer 的 key 由 compressor 的 latent 经 wk + k_norm 派生，不再有独立 compressor。
//   4. Engram：在 engram_layer_ids 层之前，对 residual stream 做 n-gram 哈希查表
//      （embed 为 FP8 + 逐行 32 列一组的 UE8M0 scale），经 wkv 得到 key/value 并做门控写回。
//      哈希基于 tokenizer 归一化后的压缩 token id（engram_token_map，由 Python 侧生成）。
//   5. 无 hash 路由层；gate 使用 bias（noaux_tc），图像 token 使用 bias_vl。
//   6. 稠密权重 FP8 块大小 32x32，专家 FP4（沿 K 每 32 个一组 UE8M0 scale）。
//   7. mtp.* 为 DSpark 草稿模型（本实现暂不加载）；vision.* / aligner.* / image_* 为视觉编码器
//      （ViT + 3x3 下采样 aligner，实现见 src/models/deepseekv41_vision.cpp），图像 token 的嵌入
//      由 ForwardMultimodal 写入 input_ids 中 image_token_id 的位置。
//
// 权重、注意力和 KV 实现共用；GPU 与混合专家执行分别维护，初始化时选择后端。
// Engram 表可常驻 CPU 内存或按行从 disk 读取，独立于专家执行模式。
//

#ifndef FASTLLM_DEEPSEEKV41_H
#define FASTLLM_DEEPSEEKV41_H

#include "utils/execution_mode.h"
#include "deepseekv4.h"
#include "parallel/model.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace fastllm {
    namespace parallel { class CudaRuntime; }
    // Per image: absolute start, ViT height/width, span length, SHA-256 (8 words)
    // of the normalized FLOAT32 patches, computed by the native Python adapter.
    using DeepSeekV41ImageCacheKeys = std::vector<std::vector<int>>;
    struct DeepSeekV41DecodeWorkspace;
    struct CudaAppendOnlyRows;
    // 单层的推理缓存
    struct DeepSeekV41LayerCache {
        int totalLen = 0;             // 已经进入本层的 token 数
        Data windowKV;                // [windowSize, headDim] BF16 环形滑窗 KV，row = pos % windowSize

        // 以下仅 kv source 层使用
        Data compressedKV;            // [capacity, headDim] BF16，已加 RoPE 与 FP4 伪量化
        int compressedBlocks = 0;     // 已经写入的压缩块数
        Data indexK;                  // [capacity, indexHeadDim] BF16，indexer 的 key
        Data rawTailKV;               // FP32 [rawTail, headDim]，尚未凑满一组的 compressor 原始输入
        Data rawTailScore;            // FP32 [rawTail, headDim]
        int rawTail = 0;
        // Request-local read replicas; canonical caches stay on their writer GPU.
        std::shared_ptr<CudaAppendOnlyRows> compressedReaders, indexReaders;
    };

    // 一张图在 prompt 中占据的 span（含 image_start / image_newline / image_end）及其嵌入
    struct DeepSeekV41ImageSpan {
        int start = 0;
        int length = 0;
        Data embeds;                      // CPU FLOAT32 [length, dim]
    };

    // ==================== DSpark 投机解码 ====================
    //
    // mtp.0/1/2 是三个与主干同构的草稿层（compress_ratio 0，纯滑窗注意力，128 专家 top-3）。
    // 它们的滑窗 KV 不来自草稿 token 自身，而来自目标模型 dspark_target_layer_ids 各层
    // attention 输入（对 hc 份取均值）拼接后经 main_proj / main_norm 得到的 main_x，
    // 因此每个已提交位置在草稿侧只有一行 KV。一次 proposal 用 noise token 填满
    // block_size 个位置，逐位置产出候选 token（markov head 做 bigram 修正）与置信度。
    //
    // 贪心请求逐个比较目标 argmax；采样请求用实际草稿 q 和目标 p 做链式拒绝采样。
    // 分布保证以相同的目标条件概率为前提，不保证不同 batch/kernel 的 logits 逐 bit 相等。

    // 草稿层的每层缓存
    struct DeepSeekV41DsparkLayerCache {
        Data windowKV;                // [1, windowSize, headDim] BF16 环形缓冲，row = pos % windowSize
    };

    struct DeepSeekV41DsparkWorkspace;
    struct DeepSeekV41BatchProposal;
    struct DeepSeekV41SpecScratch;
    struct DeepSeekV41DsparkState {
        ~DeepSeekV41DsparkState();
        void Reset(int startPos);
        void ClearProposal();
        std::shared_ptr<DeepSeekV41DsparkWorkspace> workspace;
        std::shared_ptr<void> nextVerifyPages; // request-private CUDA descriptor packet
        int nextVerifyPosition = -1;
        std::map<int, std::shared_ptr<DeepSeekV41DsparkWorkspace>> contextWorkspaces;
        // Only model-owned batched storage uses this immediate handoff list.
        std::vector<DeepSeekV41DsparkState *> contextRequests;
        std::vector<DeepSeekV41DsparkLayerCache> layers;
        int committed = 0;            // 已写入草稿滑窗的位置数（== 目标模型的 totalLen）
        int filled = 0;               // 滑窗中连续有效的位置数（前缀缓存恢复后从 0 开始重新累积）
        bool disabled = false;        // 该请求不适合投机（约束 / 图文 / 出错）
        // 下一轮的候选：drafts[j] 是位置 committed + 1 + j 的候选 token，
        // 只有下一次前向的起始位置为 committed 且首个 token 为 anchor 时才可用
        std::vector<int> drafts;
        std::vector<float> confidence;
        // 与 drafts 同步发布，保留实际采样的完整 q，直到本轮 verify 完成。
        bool sampledProposal = false;
        std::vector<int> proposalTokens;
        Data proposalProbs;           // CUDA FP32 [block, vocab]；确定性候选在 verify 构造 one-hot
        int anchor = -1;
        int anchorPos = -1;
        // 已经校验通过、等待调度器逐个取走的 token：(期望的输入 token, 应返回的 token)
        std::deque<std::pair<int, int> > pending;
        uint64_t rounds = 0, proposed = 0, accepted = 0;
        std::shared_ptr<DeepSeekV41BatchProposal> batchProposal;
        int proposalRow = -1;
    };

    // 一次"校验前向"里需要额外记录的信息：延后的滑窗写入、压缩缓存的回滚点、
    // 目标层的 main hidden，以及目标 token / 采样接受前缀
    struct DeepSeekV41SpecScratch {
        bool captureMain = false;     // 采集 dspark_target_layer_ids 各层的 main hidden
        bool deferWindow = false;     // 滑窗写入延后到接受长度确定之后
        bool verifyPadding = false;   // Synthetic KV must not consume RNG or publish decisions.
        bool wantAllTokens = false;   // head 对本片段的每个位置计算目标 logits
        int mainHiddenStartPos = -1;  // bounded prefill 只采集末尾窗口，记录其绝对起点
        const void *packedMainOwner = nullptr;
        Data packedMainHidden; // Optional owner-written [1, rows, features * dim] graph view.
        std::vector<Data> mainHidden;         // [目标层数]，每个 [1, seqlen, dim]
        std::vector<Data> windowKV;           // [block_cnt]，本次前向的滑窗 KV（延后写入）
        std::vector<Data> rawKV, rawScore;    // kv source 层：压缩器的原始输入流（含旧 rawTail）
        // Full verifier graphs retain their own buffers and request descriptors.
        // This callback commits an accepted prefix without materializing per-layer views.
        std::function<void(int)> commitKV;
        const void *commitGroup = nullptr;
        std::function<void(const std::vector<std::pair<int, int>> &)> commitBatchKV;
        // Producer-owned until sampling completes. The host mirrors the proposal only
        // after graph submission, or before the ordinary frontend on a fallback.
        std::function<void()> resolveDraftIds;
        const void *verifyPacket = nullptr;
        size_t verifyPacketBytes = 0;
        int verifyProducer = -1;
        void *verifyReady = nullptr, *deviceCommitReady = nullptr;
        std::function<bool(std::shared_ptr<void> &, int)> stageNextPages;
        std::function<bool(int, const int *)> commitDeviceSpan;
        bool deviceDecision = false, earlyContext = false, earlyDraft = false;
        bool kvCommitted = false;
        bool targetRowsReady = false; // Full verify joined all producers before sampling readback.
        // Attention DP: target KV and rollback scratch belong to the request's
        // TP ranks. The parent alone owns sampling and draft/main features.
        std::vector<std::shared_ptr<DeepSeekV41SpecScratch>> attentionRanks;
        std::vector<int> prevRawTail;         // kv source 层：前向之前的 rawTail 行数
        std::vector<int> prevBlocks;          // kv source 层：前向之前的压缩块数
        std::vector<int> tokens, draftTokens;
        int acceptedDrafts = -1;      // 采样校验给出接受前缀长度；-1 表示按 greedy token 比较
        const int *ownerDraftIds = nullptr; // Five device candidates, excluding the scheduler anchor.
        int ownerAnchor = -1;
    };

    struct DeepSeekV41EngramPrefetch;

    struct DeepSeekV41RequestState {
        // Released after layer views; the lease owns a bounded serving KV slot.
        std::shared_ptr<void> storageLease;
        uint64_t storageRevision = 0;
        // MLA state is replicated only inside this request's attention TP group.
        int attentionGroup = -1;
        std::vector<std::shared_ptr<DeepSeekV41RequestState>> attentionRanks;
        std::vector<DeepSeekV41LayerCache> layers;
        std::vector<int> engramHistory;   // 每个已处理 token 的压缩 id（图像 token 为 -1）
        // Known text prompt only; never append speculative tokens to live history.
        std::vector<int> engramPrompt;
        std::shared_ptr<DeepSeekV41EngramPrefetch> engramPrefetch;
        int totalLen = 0;
        int restoredLen = 0;              // 由前缀缓存恢复的 token 数（0 表示全新请求）
        // 图文请求：由 OnResponseContextCreated / ForwardMultimodal 记录，首个 prefill 块编码为 imageSpans
        const std::map <std::string, std::vector <Data*> > *pendingMultimodal = nullptr;
        bool imagesEncoded = false;
        std::vector<DeepSeekV41ImageSpan> imageSpans;
        // DSpark 草稿状态（首次 decode 时创建），随请求一起释放
        std::shared_ptr<DeepSeekV41DsparkState> dspark;
    };

    // 前缀缓存的一条记录：某段 token 序列处理完后的完整请求状态（张量放在 CPU）
    struct DeepSeekV41HistoryMemory {
        std::vector<int> tokens;          // 已经进入模型的 token（长度 == totalLen）
        DeepSeekV41ImageCacheKeys imageKeys;
        int totalLen = 0;
        std::vector<DeepSeekV41LayerCache> layers;
        std::vector<int> engramHistory;
        long long flushTime = 0;
        int recordTimes = 0;
    };

    struct DeepSeekV41HistoryCacheManager {
        std::mutex locker;
        int maxRecordNum = 8;
        long long flushTime = 0;
        // Data 没有深拷贝赋值，记录一律通过 shared_ptr 持有，避免隐式拷贝造成别名
        std::map<std::pair<std::vector<int>, DeepSeekV41ImageCacheKeys>,
                 std::shared_ptr<DeepSeekV41HistoryMemory>> memorys;

        void Record(const std::shared_ptr<DeepSeekV41HistoryMemory> &memory);
        // 按公共前缀长度从长到短列出候选（相同长度时记录更短的在前，更容易满足截断约束）；
        // 可截断性由模型侧检查
        std::vector<std::pair<std::shared_ptr<DeepSeekV41HistoryMemory>, int> > GetCandidates(
                const std::vector<int> &inputTokens, const DeepSeekV41ImageCacheKeys &imageKeys = {});
    };

    // 一次前向中的一个序列片段：属于哪个请求、从哪个位置开始、多少个 token、在拼接输入中的偏移
    struct DeepSeekV41Segment {
        std::shared_ptr<DeepSeekV41RequestState> state;
        int startPos = 0;
        int seqlen = 0;
        int offset = 0;
        // 非空时本片段处于 DSpark 校验 / 采集模式（见 DeepSeekV41SpecScratch）
        DeepSeekV41SpecScratch *spec = nullptr;
        // Internal chunked-prefill step: update KV sources, defer the decoder tail/head.
        bool prefillCacheOnly = false;
        int verifyReserveTokens = 0; // Optional first-allocation headroom for this request.
    };

    // Engram 哈希元数据（由 tokenizer 归一化派生，Python 侧生成 JSON，此处加载）
    struct DeepSeekV41EngramMeta {
        bool loaded = false;
        std::vector<int> tokenMap;                       // 原始 token id -> 压缩 id
        int compressedVocabSize = 0;
        int padCompressedId = 0;                         // engram_pad_token_id 映射后的压缩 id
        std::vector<std::vector<int64_t> > multipliers;  // [engramLayer][maxNgram]
        std::vector<std::vector<int64_t> > primes;       // [engramLayer][(maxNgram-1)*heads]
        std::vector<std::vector<int64_t> > offsets;      // [engramLayer][(maxNgram-1)*heads]
        bool AppendVerifyHashParameters(int layer, int ngram, int heads, int64_t tableRows,
                                        std::vector<int64_t> &parameters) const;
    };

    struct DeepSeekV41MoeContext;
    class HybridMoeDecodeStep;
    struct DeepSeekV41GraphSegmentMeta;

    class DeepSeekV41Model : public DeepSeekV4Model, public parallel::AttentionParallelModel {
    public:
        DeepSeekV41Model();

        ~DeepSeekV41Model() override;

        void InitParams() override;
        void ConfigureAttentionParallel(int attentionDP) override;
        std::string SelectSpecialWeightDevice(const std::string &weightName, int layerId) const override;

        std::map<std::string, std::vector<std::pair<std::string, DataType> > >
                GetTensorMap(const std::vector<std::string> &tensorNames) override;

        void OnModelWeightsLoaded() override;

        bool MoveSpecialWeightToCudaIfNeeded(const std::string &weightName, Data &data) const override;
        bool SupportsPDMedia(const ResponseContext *context = nullptr) const override {
            return !context || (!context->allTokens.empty() && context->allTokens.back() != image_token_id);
        }
        std::string PDLayout() const override;
        std::vector<int> PDDevices() const override;
        fastkv::Message ExportPDState(ResponseContext &context) override;
        void ImportPDState(ResponseContext &context, const fastkv::Message &state) override;

        // Reuse prefill scratch through decode. The existing pool bounds idle
        // storage per device and reclaims it on allocation pressure.
        bool RetainCudaWorkspace() const override {
            return executionMode == ExecutionMode::Gpu || executionMode == ExecutionMode::Hybrid;
        }

        // V4.1 的 mtp.* 由本类自行解析（结构与 DeepSeek-V4 Flash 的内置 DSpark 不同）
        bool UsesEmbeddedV4Dspark() const override { return false; }

        int Forward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <float> *logits = nullptr) override;

        std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr) override;

        // 图文前向：multimodalInput 由 Python 侧的 deepseek_v41_multimodal.py 构造：
        //   "pixel_values": 每张图一个 FLOAT32 [nPatches, 3 * patch * patch]
        //   "image_grid":   INT32 [numImages, 3]，每行 (span 起始位置, nVitH, nVitW)
        // 图像 span 的嵌入在请求的第一个 prefill 块编码并缓存在请求状态里，之后每个块（无论由调度器
        // 还是本函数切分）按位置重叠写入，因此 span 可以跨块；decode 步骤退化为普通 Forward。
        std::vector <int> ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const std::map <std::string, std::vector <Data*> > &multimodalInput,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr) override;

        std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr) override;

        bool TryForwardChunkedPrefill(
                const Data &inputIds, const Data &attentionMask, const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                std::vector<float> *logits, int &outputToken) override;

        void WarmUp() override;
        void OnAutoWarmupFinished() override;
        bool SupportsPrefillBatching() const override { return executionMode == ExecutionMode::Gpu; }

        // 每个 token 的长期 KV 缓存字节数（压缩 KV + indexer key），随 kvCacheDataType 变化
        long long KVCacheBytesPerToken() const;

        bool TryRestoreHistoryCache(std::vector<int> &inputTokens, int &cacheLen) override;
        bool TryRestoreMultimodalHistoryCache(ResponseContext *context) override;
        bool ReadImageCacheKeys(const std::map<std::string, std::vector<Data*>> &input,
                                DeepSeekV41ImageCacheKeys &keys) const;
        bool TryRestoreHistoryCacheImpl(std::vector<int> &inputTokens, int &cacheLen,
                                        const DeepSeekV41ImageCacheKeys &imageKeys);
        void TryRecordHistoryCache(const std::vector<int> &allTokens) override;
        void TryRecordResponseContext(ResponseContext *context) override;
        void OnResponseContextCreated(ResponseContext *context) override;
        void OnResponseContextRemoved(ResponseContext *context) override;
        void OnResponseContextFinished(ResponseContext *context) override;
        bool PopPendingResponseToken(ResponseContext *context, int previousToken, int &token) override;
        bool TryAdmitResponseContext(ResponseContext *context) override;
        bool UseGenericHistoryCache() const override { return false; }
        bool UseModelSpecificScheduler() const override { return false; }

        bool SupportsDirectHostMoeImport(bool) const override { return executionMode == ExecutionMode::Hybrid; }
        ExecutionMode GetExecutionMode() const { return executionMode; }
        bool UseGpuToolCallConstraints() const override { return executionMode == ExecutionMode::Gpu; }

    protected:
        void PrepareServingMemory();
        bool HasFreeRequestStorage() const;
        std::shared_ptr<void> ReserveRequestStorage();
        void PrepareRequestStorage(const std::shared_ptr<DeepSeekV41RequestState> &state,
                                   std::shared_ptr<void> reservation = {});
        std::shared_ptr<void> v41RequestStorage;
        std::vector<std::shared_ptr<void>> v41ServingReservations;
        struct AttentionParallel;
        struct AttentionParallelFrame;
        std::shared_ptr<AttentionParallel> v41AttentionParallel;
        int v41AttentionDP = 1;
        parallel::CudaRuntime *v41AttentionRankRuntime = nullptr;
        std::map<std::pair<int, bool>, std::shared_ptr<Data>> v41OutputWeights;
        int v41AttentionRank = -1;
        int v41AttentionLogicalRows = 0;
        void PrepareAttentionParallel();
        void PrepareAttentionState(const std::shared_ptr<DeepSeekV41RequestState> &state);
        ExecutionMode executionMode = ExecutionMode::Cpu;
        bool v41MoeCudaGraphCompatible = true;
        void InitExecutionMode();
        void BeginHybridMoeStep(HybridMoeDecodeStep &, bool tp, bool single, int seqlen, bool verifying, int firstLayer = -1, int endLayer = -1);
        bool RunGpuMoe(DeepSeekV41MoeContext &);
        bool RunHybridMoe(DeepSeekV41MoeContext &, HybridMoeDecodeStep *);
        bool moeExpertCacheAttempted = false;
        std::vector<int> hybridMoeDevices;
        bool hybridMoeStageOwned = false;
        // Source FP8/FP4 linears still require block-32 FP8 activations after
        // their weights have been decoded into the requested storage dtype.
        std::set<std::string> quantizedLinearNames;
        void LinearWithActivationQuant(Data &input, const std::string &weightName,
                                       Data &output, bool replicated = false, Data *scratch = nullptr,
                                       bool inputQuantized = false, Data *reductionScratch = nullptr,
                                       bool preserveQuantizedInput = false, bool decodeProjection = false);

        // -------- 跨层共享 --------
        std::vector<int> kv_source_layer_ids;
        std::vector<int> index_source_layer_ids;
        int decoderSwaTailLayer = -1; // 可选近似 prefill：此层起只计算各片段的末尾窗口
        int candidate_source_layer_id = -1;
        int candidate_topk_blocks = 0;
        int candidate_block_size = 0;
        float gate_temp = 1.0f;
        int image_token_id = -1;

        // -------- 视觉编码器（deepseekv41_vision.cpp）--------
        int vision_n_layers = 0;          // 0 表示没有视觉塔
        int vision_dim = 1024;
        int vision_n_heads = 16;
        int vision_inter_dim = 2816;
        int vision_patch_size = 14;
        int vision_downsample_ratio = 3;
        float vision_rope_theta = 10000.0f;
        float vision_norm_eps = 1e-6f;
        bool VisionEnabled() const { return vision_n_layers > 0; }
        void InitVisionParams();
        bool IsVisionTensor(const std::string &name) const;
        // ViT + aligner：patches FLOAT32 [nVitH * nVitW, 3 * patch * patch]，
        // 输出 CPU FLOAT32 [ceil(nVitH / r) * ceil(nVitW / r), dim]
        void EncodeImage(const Data &patches, int nVitH, int nVitW, Data &output, const std::string &dumpPrefix = "");
        // 编码 multimodalInput 中的全部图像，得到每个 span 的嵌入（分隔符 + aligner 输出）并存入 state
        void EncodeImageSpans(const std::map <std::string, std::vector <Data*> > &multimodalInput,
                              DeepSeekV41RequestState &state);
        // 若本块 [startPos, startPos + seqlen) 与某个图像 span 重叠：embeds = 文本嵌入并写入图像嵌入
        //（CPU FLOAT32 [1, seqlen, dim]），imageMask[i] = 1 表示图像 token；返回是否有重叠
        bool PrepareImageEmbeds(const Data &inputIds, int startPos, DeepSeekV41RequestState &state,
                                Data &embeds, std::vector<int> &imageMask);

        // 每层派生信息
        std::vector<int> kvSourceOf;      // 本层读取哪一层的压缩 KV（-1 表示纯滑窗）
        std::vector<int> indexSourceOf;   // 本层复用哪一层的 top-k
        std::vector<char> isKvSource;
        std::vector<char> isIndexSource;

        // -------- Engram --------
        std::vector<int> engram_layer_ids;
        std::vector<int64_t> engram_num_embeddings;
        int engram_max_ngram_size = 4;
        int engram_vocab_size = 0;
        int engram_n_heads = 0;
        int engram_head_dim = 0;
        int engram_pad_token_id = 2;
        int engram_compressed_vocab_size = 0;
        DeepSeekV41EngramMeta engramMeta;
        std::vector<std::shared_ptr<void> > engramTables;   // 每个 engram 层一张表（实现见 cpp）

        // -------- 请求状态 --------
        // 状态同时按 &pastKeyValues（单请求 Forward）与 &pastKeyValues[0].first（调度器的多请求
        // ForwardBatch 只传每层 Data 指针）两把 key 索引；两者指向同一个 shared_ptr。
        std::mutex v41StateMutex;
        std::map<const void*, std::shared_ptr<DeepSeekV41RequestState> > v41States;
        std::map<const void*, std::shared_ptr<DeepSeekV41RequestState> > v41StatesByFirstKey;
        std::shared_ptr<DeepSeekV41RequestState> v41PendingRestoredState;   // TryRestoreHistoryCache 产生，
                                                                             // OnResponseContextCreated 接管
        DeepSeekV41HistoryCacheManager v41HistoryCache;

        // -------- decode / DSpark 校验的 CUDA Graph --------
        // Geometric warm shapes plus one transient shape bound retained storage
        // linearly in maxBatch, without evicting the common graphs during drain.
        // 捕获和回放共用互斥量，抢不到锁的前向退回逐算子。
        std::mutex v41CudaGraphMutex;
        std::map<int64_t, std::shared_ptr<void>> v41CudaGraphSlots;
        std::mutex v41PpDecodeMutex;
        bool v41CudaGraphWarmingUp = false;
        bool RetainDsparkBatch(int batch) const {
            return batch > 0 && batch <= std::max(1, maxBatch) &&
                ((batch & (batch - 1)) == 0 || batch == maxBatch);
        }
        // One bounded eager verifier workspace, protected by v41CudaGraphMutex.
        // No graph captures these buffers, so candidate counts can share them.
        std::shared_ptr<DeepSeekV41DecodeWorkspace> v41TpVerifyWorkspace;
        std::vector<int> v41TpVerifyDevices;

        // Retain tensor storage until this scope drains all TP ranks.
        class ScopedTpDispatch {
            bool enabled, previous = false, deviceWorkComplete = false;
            const std::vector<int> &devices;
        public:
            ScopedTpDispatch(bool enabled, const std::vector<int> &devices);
            ~ScopedTpDispatch();
            void MarkDeviceWorkComplete() { deviceWorkComplete = true; }
            ScopedTpDispatch(const ScopedTpDispatch &) = delete;
            ScopedTpDispatch &operator=(const ScopedTpDispatch &) = delete;
        };

        std::shared_ptr<DeepSeekV41RequestState> GetOrCreateState(
                std::vector<std::pair<Data, Data> > &pastKeyValues, bool reset);
        std::shared_ptr<DeepSeekV41RequestState> GetStateByFirstKey(const Data *firstKey);
        void RegisterState(const void *vectorKey, const void *firstKey,
                           const std::shared_ptr<DeepSeekV41RequestState> &state);

        // 前缀缓存：把请求状态快照到 CPU / 从快照恢复前 hitLen 个 token 的状态
        std::shared_ptr<DeepSeekV41HistoryMemory> SnapshotState(const DeepSeekV41RequestState &state,
                                                                const std::vector<int> &allTokens);
        std::shared_ptr<DeepSeekV41RequestState> RestoreState(const DeepSeekV41HistoryMemory &memory, int hitLen);
        // 检查快照能否截断到 len 个 token（滑窗环形缓存与压缩尾块的约束）
        bool CanTruncateHistory(const DeepSeekV41HistoryMemory &memory, int len) const;

        // 实际的前向：多个序列片段拼接成一个 token 流，Linear / MoE / Engram 查表按整批执行，
        // RoPE、压缩、indexer、稀疏注意力按片段分别执行。
        // inputEmbeds 非空时直接作为嵌入（[1, tokens, dim]，供视觉输入使用）；
        // imageMask 非空时标记每个 token 是否为图像 token（Engram 历史置 -1，路由改用 gate.bias_vl）。
        struct HybridPrefillStage;
        struct HybridDecodeStage;
        void PrepareForwardWeights();
        void PrepareHybridPrefill();
        bool TryForwardHybridChunkedPrefill(const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<float> *logits, int &outputToken);
        using EngramPrefetch = DeepSeekV41EngramPrefetch;
        struct ForwardWorkspace;
        void RunAttentionParallel(ForwardWorkspace &, int layer);
        bool CommitAttentionParallelBatch(const std::vector<DeepSeekV41Segment> &segments);
        void CommitAttentionParallel(DeepSeekV41RequestState &, DeepSeekV41SpecScratch &,
                                     int startPos, int accept, int forwarded);
        struct ForwardState;
        void PrepareForward(ForwardWorkspace &);
        void PrepareTokenHistory(ForwardWorkspace &);
        void StageDsparkVerify(DeepSeekV41RequestState &, const DeepSeekV41SpecScratch &);
        bool ReadPublishedDsparkIds(const DeepSeekV41Segment &);
        void PublishDsparkDecision(const DeepSeekV41Segment &, const GenerationConfig &, const Data &);
        void PrepareForwardInputs(ForwardWorkspace &);
#ifdef USE_CUDA
        bool TryFullDecodeGraph(ForwardWorkspace &, bool inputsPrepared);
        void BuildFullDecodeGraph(int batch, const std::vector<DeepSeekV41Segment> &segments,
                                  int firstLayer = -1, int endLayer = -1);
        bool TryPaddedDecode(const std::vector<DeepSeekV41Segment> &segments, const Data &ids,
                const std::vector<GenerationConfig> &configs, const LastTokensManager &last,
                std::vector<std::vector<float>*> *logits,
                std::vector<std::pair<Data*, Data*>> &past, std::vector<int> &result);
#endif
        void TrimForwardPrefill(ForwardWorkspace &, int layer, bool inputsTrimmed = false);
        void BeginForwardLayer(ForwardWorkspace &, int layer);
        void EndForwardLayer(ForwardWorkspace &, int layer);
        void RunForwardSharedExpert(ForwardWorkspace &, int layer);
        DeepSeekV41MoeContext MakeForwardMoeContext(ForwardWorkspace &, int layer);
        std::vector<int> FinishForward(ForwardWorkspace &);
        void FinishForwardGraphs(ForwardWorkspace &);
        void GiveUpForwardGraph(ForwardWorkspace &, const char *stage);
        void CollectForwardGraphPointers(ForwardWorkspace &, std::vector<const void*> &out);
        void ReleaseForwardPrefill(ForwardWorkspace &, std::initializer_list<Data *> tensors);
        void RunForwardGraphSegment(ForwardWorkspace &, const std::function<void()> &body, int index, bool capturable,
            const std::function<void(DeepSeekV41GraphSegmentMeta&)> &record,
            const std::function<void(const DeepSeekV41GraphSegmentMeta&)> &restore);
        std::vector<int> ForwardGpu(const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues);
        std::vector<int> ForwardHybrid(const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues);

        std::vector<int> ForwardSegments(
                const std::vector<DeepSeekV41Segment> &inputSegments,
                const Data &inputIds,
                const Data *inputEmbeds,
                const std::vector<int> *imageMask,
                const std::vector<GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues);

        // ForwardSegments 的 DSpark 包装：打开 main hidden 采集，单片段且 allowSpeculate
        // 时把候选拼进输入做一次校验，返回后按接受长度提交 / 回滚，并生成下一轮候选。
        // DSpark 关闭（或请求不支持）时等价于直接调用 ForwardSegments。
        std::vector<int> ForwardSegmentsWithDspark(
                std::vector<DeepSeekV41Segment> &segments,
                const Data &inputIds,
                const Data *inputEmbeds,
                const std::vector<int> *imageMask,
                const std::vector<GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues,
                bool allowSpeculate);

        // 单序列前向：构造单个片段调用 ForwardSegments。inputEmbeds 非空时代替 embedding 查表，
        // imageMask 非空时（长度 seqlen，1 = 图像 token）Engram 置 -1 且路由改用 gate.bias_vl；
        // 两者为空且请求带多模态输入时，在此按位置编码 / 写入图像嵌入。
        std::vector <int> ForwardSingle(
                const Data &inputIds,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits,
                const Data *inputEmbeds,
                const std::vector<int> *imageMask, bool prefillCacheOnly = false);

        // -------- DSpark 投机解码（src/models/deepseekv41_dspark.cpp）--------
        bool v41DsparkEnabled = false;
        int v41DsparkTokens = 0;              // 每轮最多校验的 draft token 数（<= block size）
        int v41DsparkBlockSize = 0;           // 运行时草稿长度：max(checkpoint block, 校验候选数)
        int v41DsparkLayers = 0;              // mtp.* 的层数（num_nextn_predict_layers）
        int v41DsparkNoiseTokenId = -1;
        int v41DsparkMarkovRank = 0;
        int v41DsparkExperts = 0;             // dspark_n_routed_experts
        int v41DsparkTopk = 0;                // dspark_num_experts_per_tok
        float v41DsparkConfidenceThreshold = 0.0f;
        std::vector<int> v41DsparkTargetLayerIds;
        std::vector<int> v41DsparkTpDevices;
        std::shared_ptr<void> v41DsparkHeadWorkspace;
        // Bounded common shapes plus one transient. Request KV and proposal
        // probabilities remain private after each replay.
        std::map<int, std::shared_ptr<DeepSeekV41DsparkState>> v41DsparkBatches;
        std::shared_ptr<DeepSeekV41DsparkState> v41DsparkContextReady;
        std::shared_ptr<DeepSeekV41DsparkState> GetDsparkBatch(int batch, int device);
        // Scheduler-owned free slots retain KV addresses and context graphs.
        // Only logical request state is reset when a slot is acquired again.
        std::vector<std::shared_ptr<DeepSeekV41DsparkState>> v41DsparkFreeStates;
        void RetireDsparkState(std::shared_ptr<DeepSeekV41DsparkState> state);
        std::shared_ptr<void> v41DsparkVerifier;
        bool DsparkSampleVerifyBatch(Data &logits, const std::vector<DeepSeekV41Segment> &segments,
                                    const std::vector<GenerationConfig> &configs);
        std::vector<char> v41IsDsparkTarget;  // [block_cnt]
        std::vector<std::vector<Data*> > v41DsparkMoeWeights, v41DsparkMoeBiass;
        std::atomic<long long> v41DsparkRounds{0};
        std::atomic<long long> v41DsparkProposedTokens{0};
        std::atomic<long long> v41DsparkAcceptedTokens{0};
        std::atomic<long long> v41DsparkVerifyRounds{0};

        void InitDsparkParams();
        void ApplyDsparkDevice(bool targetComplete = false);
        void DsparkEmbedInput(const Data &inputIds, Data &hiddenStates);
        // The verifier's full graph gathers TP vocabulary shards itself.
        void DsparkProjectHead(Data &input, Data &output, bool persistent = false, bool sharded = false);
        std::map<int, Data> v41DsparkContextWeights;
        bool DsparkProjectContext(Data &main, DeepSeekV41DsparkState &state, int batch, int rows, const int *positions);
        bool DsparkPrepareQkv(int stage, const Data &input, Data &inputQuant,
                              Data &raw, Data &qNorm, Data &qQuant, Data &kv, bool inputQuantized = false,
                              Data *joinedWeight = nullptr);
        bool DsparkTensorNeeded(const std::string &name) const;
        // 支持贪心 / CUDA 采样及逐位置工具名、参数名约束
        bool DsparkSupportsRequest(const GenerationConfig &config,
                                   const DeepSeekV41RequestState &state) const;
        static GenerationConfig DsparkSamplingConfig(const GenerationConfig &config);
        void DsparkMaskToolLogits(Data &logits, const GenerationConfig &config,
                                  const std::vector<int> &prefixTokens);
        int DsparkAcceptedDraftCount(const DeepSeekV41SpecScratch &scratch,
                                     const GenerationConfig &config, int startPos = -1) const;
        GenerationConfig DsparkDraftConfig(const GenerationConfig &config,
                                          const DeepSeekV41SpecScratch &scratch, int anchorToken);
        void DsparkSampleVerify(Data &logits, const DeepSeekV41DsparkState &proposal,
                                DeepSeekV41SpecScratch &scratch, const GenerationConfig &config);
        std::shared_ptr<DeepSeekV41DsparkState> GetOrCreateDsparkState(
                DeepSeekV41RequestState &state, int startPos);
        // 若队首的候选与本次输入一致，直接返回已经校验过的 token（不做前向），否则返回 -1
        int DsparkTakePending(DeepSeekV41RequestState &state, const Data &inputIds, int seqlen);
        int DsparkTakePending(DeepSeekV41RequestState &state, int previousToken);
        // 若 state 有可用的候选，把 inputIds 扩展成 [anchor, draft...]，返回 draft 个数
        int DsparkBuildVerifyInput(DeepSeekV41RequestState &state, int anchor,
                                   int startPos, std::vector<int> &drafts);
        // 把本次前向的前 accept 个位置提交进各层缓存，其余回滚
        bool DsparkCommitBatch(const std::vector<DeepSeekV41Segment> &segments);
        void DsparkCommitPrefix(DeepSeekV41RequestState &state, DeepSeekV41SpecScratch &scratch,
                                int startPos, int accept, int forwarded);
        // 用已提交的 main hidden 更新草稿滑窗；所有请求更新后再合批生成候选
        void DsparkAdvance(DeepSeekV41RequestState &state, DeepSeekV41SpecScratch &scratch,
                           int startPos, int committed);
        bool DsparkAdvanceBatch(const std::vector<DeepSeekV41Segment> &segments);
        void DsparkGenerateDrafts(const std::vector<DeepSeekV41DsparkState*> &states,
                                 const std::vector<int> &anchors,
                                 const std::vector<GenerationConfig> &configs);
        // 单请求和合批共用三层草稿前向、Markov head 和 confidence head。
        bool DsparkRunDraft(DeepSeekV41DsparkState &storage,
                           const std::vector<int> &positions, const std::vector<int> &anchors,
                           const std::vector<int> &validRows, std::vector<int> &tokens,
                           std::vector<float> &confidence, const GenerationConfig &config, bool deferGreedy = false);
        void DsparkBuildMoeWeights();
        void DsparkReportStats();

        void LoadEngramMeta();
        void BuildEngramPrimes();

        // 计算 [tokens, (maxNgram-1)*heads] 的哈希行号
        void ComputeEngramHashes(int engramLayerIndex,
                                 const std::vector<int> &history, int startPos, int seqlen,
                                 std::vector<int64_t> &rows) const;

        // 从 FP8 表中取行，输出 BF16 [tokens, cols * headDim]
        // prepMs 非空时回填"准备输出 Data"那一段的耗时（计时用，见 FASTLLM_DSV41_ENGRAM_PROFILE）
        void GatherEngramRows(int layer, const std::vector<int64_t> &rows, int tokens, Data &output,
                              double *prepMs = nullptr);

        // 对一批片段做 Engram：各片段分别算哈希行号，查表 / wkv / 门控按整批执行
        void RunEngram(int layer, int engramLayerIndex, const std::vector<DeepSeekV41Segment> &segments,
                       Data &hiddenStates, EngramPrefetch *prefetch);

        // Exact BF16 copies of immutable target-head vocabulary shards. Keep
        // FP32 accumulation/logits and the original FP32 fallback checkpoint.
        std::shared_ptr<void> v41TargetHeadWeights;
        // Immutable draft attention shards are shared by request graphs.
        std::map<int, std::shared_ptr<void>> v41DsparkAttentionWeights;
        bool TryBFloat16HeadLinear(Data &input, Data &output);

        // Consumer threads only detach states. Graphs and device buffers must
        // retire on the inference thread, outside another request's capture.
        std::vector<std::shared_ptr<DeepSeekV41RequestState>> v41RetiredStates;
        void ReleaseRetiredStates();
    };
}

#endif //FASTLLM_DEEPSEEKV41_H
