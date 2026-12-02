#include "models/ernie55.h"
#include "utils/utils.h"
#include "json11.hpp"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <climits>
#ifdef FASTLLM_ERNIE55_CUDA
#include "runtime.h"
#include "utils/recurrent_prefix_cache.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/cudaworkspace.h"
#include "utils/cuda_row_sampling.h"
#include "executor.h"
#include "utils/persistent_worker_group.h"
#endif

namespace fastllm {
struct Ernie55Model::Runtime {
#ifdef FASTLLM_ERNIE55_CUDA
    std::mutex mutex;
    std::exception_ptr initializationFailure;
    std::vector<int> devices;
    std::vector<std::unique_ptr<ernie55::Rank>> ranks;
    PersistentWorkerGroup workers;
    std::unique_ptr<ernie55::PrefixLayout> prefixLayout;
    ernie55::PrefixStore prefixes;
    uint64_t historyGeneration = 0;
    int dsaLayers = 0;
    bool pageAdmission = false;
    uint64_t auxiliaryBytes = 0, rankKvLimit = UINT64_MAX;
    std::map<const ResponseContext *, uint64_t> admitted;
    std::set<const ResponseContext *> waiting;
    ResponseContext *exclusive = nullptr;

    uint64_t AuxiliaryBytes(int end) const {
        // Compact DSA/index history and HCA compressed rows may coexist with
        // the expanded pages. Each HCA request also owns BF16/FP32 ring buffers.
        const auto &layout = *prefixLayout;
        if (ranks.front()->compactDsa) {
            // All three DSA vectors are physically reserved in the page bank.
            const size_t hcaBytes = layout.historyBytes / layout.rows - dsaLayers * (512 + 64 + 128) * 2;
            return ((uint64_t(end) + 127) / 128 * 128) * hcaBytes + 5 * layout.checkpointBytes +
                   (end <= 128 ? uint64_t(128) * dsaLayers * (512 + 64 + 128) * 2 : 0);
        }
        const uint64_t shortKv = end <= 128 && end < layout.rows ? uint64_t(128) * layout.width * 4 * dsaLayers : 0;
        return shortKv + ((uint64_t(end) + layout.rows - 1) / layout.rows) * layout.historyBytes +
               5 * layout.checkpointBytes;
    }
    bool Reserve(ernie55::Request &req, int end, uint64_t totalAuxiliary) {
        return ernie55::ReserveKvRows(req, end, dsaLayers, totalAuxiliary, rankKvLimit,
            prefixes, admitted.empty() || exclusive, ranks, [&](const ernie55::RankTask &task) { Run(task); });
    }

    bool graphAttempted = false, graphReady = false, fullReady = false, sparseReady = false;
    bool replayReported[2] = {};
    std::vector<void *> graphScratch;
    struct BatchCapture {
        bool attempted = false;
        bool ready = false;
        std::vector<void *> scratch;
    };
    std::map<std::pair<int, bool>, BatchCapture> batches;
    void Run(const ernie55::RankTask &task) {
        std::vector<std::exception_ptr> errors(ranks.size());
        workers.Run(
            devices,
            [&](int r) {
                auto &rank = *ranks[r];
                FastllmCudaSetDevice(rank.device);
                // A rank-local cache must never migrate to another backend during operator fallback.
                static thread_local Executor exec(Executor::Scope::CudaOnly);
                struct Restore {
                    void *old;
                    ~Restore() { SetCurrentThreadExecutor(old); }
                } restore{GetExecutor()};
                SetCurrentThreadExecutor(&exec);
                exec.SetFirstDevice("cuda:" + std::to_string(rank.device));
                ernie55::ScopedDispatch dispatch;
                task(rank);
            },
            errors);
        for (auto &err : errors)
            if (err)
                std::rethrow_exception(err);
    }
    ~Runtime() {
        ranks.clear();
        for (auto &entry : batches) FastllmCudaGraphMemoryPoolRelease(entry.second.scratch);
        FastllmCudaGraphMemoryPoolRelease(graphScratch);
    }
#endif
};
Ernie55Model::Ernie55Model() : runtime(new Runtime) {
    if (const char *value = std::getenv("FASTLLM_DSPARK_TOKENS"); value && *value)
        proposals = std::max(0, std::stoi(value));
    if (proposals > 0) {
        if (const char *value = std::getenv("FASTLLM_DSPARK_CONFIDENCE_THRESHOLD"); value && *value)
            draftConfidence = std::stof(value);
    }
    model_type = model_struct = "ernie5_5_moe";
    dataType = kvCacheDataType = BFLOAT16;
    weight.embeddingNames.insert("model.embed_tokens.weight");
}
Ernie55Model::~Ernie55Model() { ShutdownRuntime(); }
std::string Ernie55Model::MakeInput(const std::string &history, int, const std::string &input) {
    const std::string prefix = history.empty() ? "<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:global_setting>"
                                                 "\n</ernie:global_setting><|ernie:im_end|>\n"
                                               : history;
    return prefix + "<|ernie:im_start|>user\n" + input + "<|ernie:im_end|>\n<|ernie:im_start|>assistant\n";
}
std::string Ernie55Model::MakeHistory(const std::string &history, int round, const std::string &input,
                                      const std::string &output) {
    return MakeInput(history, round, input) + output + "<|ernie:im_end|>\n";
}
void Ernie55Model::InitParams() {
    basellm::InitParams();
    if (weight.dicts.empty())
        return;
    std::string error;
    auto config = json11::Json::parse(weight.dicts.at("compress_ratios"), error);
    AssertInFastLLM(error.empty() && config.array_items().size() == 43 && embed_dim == 4096,
                    "Unsupported ERNIE 5.5 Flash decoder configuration");
    // Older serialized checkpoints can omit the default dense prefix.
    const auto firstDense = weight.dicts.find("first_k_dense_replace");
    const int denseLayers = firstDense == weight.dicts.end() ? 1 : std::stoi(firstDense->second);
    const auto freq = weight.dicts.find("moe_layer_freq");
    AssertInFastLLM(denseLayers >= 0 && denseLayers <= int(config.array_items().size()) &&
                    (freq == weight.dicts.end() || std::stoi(freq->second) == 1),
                    "Unsupported ERNIE 5.5 Flash feed-forward layout");
    decoderLayers.clear();
    for (const auto &value : config.array_items()) {
        const int ratio = value.int_value();
        AssertInFastLLM(ratio == 128 || ratio == -2, "Unsupported ERNIE 5.5 Flash attention type");
        const auto attention = ratio == 128 ? ernie55::AttentionKind::Hca : ernie55::AttentionKind::Dsa;
        const auto ffn = int(decoderLayers.size()) < denseLayers ? ernie55::FeedForwardKind::Dense
                                                                : ernie55::FeedForwardKind::Moe;
        decoderLayers.push_back({attention, ffn});
    }
    for (const auto &[key, expected] : std::map<std::string, int>{{"n_routed_experts", 512},
                                                                  {"num_experts_per_tok", 10},
                                                                  {"moe_latent_size", 2048},
                                                                  {"num_attention_heads", 64},
                                                                  {"o_groups", 8},
                                                                  {"hc_mult", 4},
                                                                  {"index_topk", 2048},
                                                                  {"index_head_dim", 128}}) {
        AssertInFastLLM(std::stoi(weight.dicts.at(key)) == expected, "Unsupported ERNIE 5.5 Flash " + key);
    }
    block_cnt = decoderLayers.size();
    if (proposals > 0) {
        draftBlock = std::stoi(weight.dicts.at("dspark_block_size"));
        noiseToken = std::stoi(weight.dicts.at("dspark_noise_token_id"));
        auto ids = json11::Json::parse(weight.dicts.at("dspark_target_layer_ids"), error);
        AssertInFastLLM(draftBlock == 7 && proposals <= draftBlock && noiseToken >= 0 &&
                        std::stoi(weight.dicts.at("dspark_markov_rank")) == 256 &&
                        ids == json11::Json(json11::Json::array{40, 41, 42}),
                        "Unsupported ERNIE DSpark configuration");
    }
}
std::map<std::string, std::vector<std::pair<std::string, DataType>>>
Ernie55Model::GetTensorMap(const std::vector<std::string> &names) {
    decltype(GetTensorMap(names)) map;
    std::set<std::string> scaled;
    for (const auto &name : names)
        if (StringEndWith(name, "_scale_inv"))
            scaled.insert(name.substr(0, name.size() - 10));
    for (const auto &n : names) {
        const bool draft = n.rfind("model.mtp.", 0) == 0;
        if ((draft && (!proposals || (!draftConfidence && n.find(".confidence_head.") != n.npos))) || StringEndWith(n, "_scale_inv"))
            continue;
        DataType type = BFLOAT16;
        if (n.find(".experts.") != std::string::npos)
            type = NVFP4;
        else if (scaled.count(n))
            type = FP8_E4M3;
        else if (n.find(".confidence_head.") != n.npos || n.find("compressor.linear_") != std::string::npos ||
                 n.find("hyper_connection.") != std::string::npos ||
                 n.find("mhc_contract.") != std::string::npos || n.find("norm.") != std::string::npos ||
                 n.find("layernorm.") != std::string::npos || n.find("attn_sink") != std::string::npos ||
                 n.find("softmax_offset") != std::string::npos || n.find("vha_postmix_") != std::string::npos ||
                 n.find("multimax_") != std::string::npos ||
                 n.find(".block_sparse_moe.gate.") != std::string::npos ||
                 n.find("e_score_correction_bias") != std::string::npos || StringEndWith(n, ".ape"))
            type = FLOAT32;
        std::string dest = n;
        if (draft && n.size() > 12 && n[10] >= '0' && n[10] <= '2' && n[11] == '.')
            dest = "model.layers." + std::to_string(43 + n[10] - '0') + n.substr(11);
        map[n].push_back({dest, type});
    }
    return map;
}
void Ernie55Model::SetDataType(DataType type) {
    AssertInFastLLM(type == BFLOAT16, "ERNIE 5.5 Flash uses --atype bfloat16");
    basellm::SetDataType(type);
}
void Ernie55Model::SetMoeAtype(DataType type) {
#ifdef FASTLLM_ERNIE55_CUDA
    std::lock_guard<std::mutex> lock(runtime->mutex);
    AssertInFastLLM(runtime->ranks.empty() || (type == FP8_E4M3) == (moeAtype == FP8_E4M3),
                    "Reload ERNIE to change the routed expert weight layout.");
#endif
    if (type == FP8_E4M3) {
        moeAtype = type;
        useCustomMoeAtype = true;
    } else {
        basellm::SetMoeAtype(type);
    }
}
void Ernie55Model::SetKVCacheDataType(DataType type) {
    AssertInFastLLM(type == BFLOAT16, "ERNIE 5.5 Flash supports BF16 KV storage");
    basellm::SetKVCacheDataType(type);
}
void Ernie55Model::WarmUp() {
#ifdef FASTLLM_ERNIE55_CUDA
    std::lock_guard<std::mutex> lock(runtime->mutex);
#endif
    PrepareRuntime();
}
void Ernie55Model::PrepareRuntime() {
#ifndef FASTLLM_ERNIE55_CUDA
    throw std::runtime_error("ERNIE 5.5 Flash requires an NVIDIA CUDA build");
#else
    auto &rt = *runtime;
    if (rt.initializationFailure)
        std::rethrow_exception(rt.initializationFailure);
    if (!rt.ranks.empty())
        return;
    try {
        const char *spec = std::getenv("FASTLLM_TP");
        std::map<int, int> shares;
        if (spec && *spec) {
            std::string s(spec);
            if (s == "1" || s == "auto" || s == "true" || s == "on") {
                for (int d = 0; d < FastllmCudaGetDeviceCount(); ++d)
                    rt.devices.push_back(d);
            } else {
                if (s.find(':') == s.npos)
                    s = "cuda:" + s;
                rt.devices = ParseDeviceIds(s, s.substr(0, s.find(':')), shares);
            }
        } else {
            for (const auto &placement : deviceMap) {
                if (placement.second <= 0)
                    continue;
                const auto &s = placement.first;
                AssertInFastLLM(s == "cuda" || s.rfind("cuda:", 0) == 0 || s.rfind("multicuda:", 0) == 0,
                                "ERNIE 5.5 Flash requires CUDA placements");
                if (s.find(':') != s.npos)
                    rt.devices = ParseDeviceIds(s, s.substr(0, s.find(':')), shares);
            }
            if (rt.devices.empty())
                rt.devices.push_back(0);
        }
        const int count = rt.devices.size();
        AssertInFastLLM(count > 0 && 8 % count == 0 &&
                            std::set<int>(rt.devices.begin(), rt.devices.end()).size() == count,
                        "ERNIE TP requires distinct CUDA devices and a degree dividing eight output groups");
        for (auto d : rt.devices)
            AssertInFastLLM(d >= 0 && d < FastllmCudaGetDeviceCount() && (!shares.count(d) || shares[d] == 1),
                            "ERNIE TP requires equal valid CUDA ranks");
        AssertInFastLLM(count == 1 || FastllmInitNccl(rt.devices), "ERNIE could not initialize NCCL");
        for (int i = 0; i < count; ++i)
            rt.ranks.emplace_back(new ernie55::Rank(rt.devices[i], count, i));
        std::vector<ernie55::CudaLayerBackend *> backends;
        for (auto &rank : rt.ranks) backends.push_back(rank.get());
        ernie55::StageWeights(weight, backends, decoderLayers, proposals ? 3 : 0,
                              useCustomMoeAtype && moeAtype == FP8_E4M3);
        // Select one layout for every layer and TP rank, including short prompts
        // and speculative verification. A request never converts its history at decode.
        const bool compact = std::all_of(rt.ranks.begin(), rt.ranks.end(), [&](const auto &rank) {
            for (int i = 0; i < int(decoderLayers.size()); ++i)
                if (decoderLayers[i].attention == ernie55::AttentionKind::Dsa && !rank->HasDsaMapping(i))
                    return false;
            return true;
        });
        rt.Run([&](ernie55::Rank &rank) {
            rank.compactDsa = compact;
            rank.pagePool = ernie55::GpuPagePool::Create(rank.device, compact ? 512 * 2 : size_t(64 / count) * 256 * 2);
        });
        int pageRows = rt.ranks.front()->pagePool ? rt.ranks.front()->pagePool->Rows() : 128;
        for (auto &rank : rt.ranks)
            AssertInFastLLM((rank->pagePool ? rank->pagePool->Rows() : 128) == pageRows, "ERNIE TP KV page size mismatch");
        rt.pageAdmission = std::all_of(rt.ranks.begin(), rt.ranks.end(), [](const auto &rank) { return bool(rank->pagePool); });
        // Prefix checkpoints are independent of the driver allocation granularity.
        if (compact) pageRows = pageRows % 256 == 0 ? 256 : 128;
        rt.prefixLayout = std::make_unique<ernie55::PrefixLayout>(decoderLayers, pageRows, 64 / count * 256, proposals > 0);
        rt.dsaLayers = std::count_if(decoderLayers.begin(), decoderLayers.end(), [](const auto &l) {
            return l.attention == ernie55::AttentionKind::Dsa;
        });
        if (kvCacheLimit > 0) rt.rankKvLimit = uint64_t(kvCacheLimit) / count;
        uint64_t perRank = UINT64_MAX;
        for (int device : rt.devices) {
            uint64_t free, total;
            if (!FastllmCudaGetMemoryInfo(device, free, total)) { perRank = 0; break; }
            // Active KV and graph workspaces grow outside the history allocator.
            const uint64_t reserve = ernie55::KvMemoryGuard(total);
            perRank = std::min(perRank, std::min(free / 2, free > reserve ? free - reserve : 0));
        }
        perRank = std::min(perRank, rt.rankKvLimit);
        for (int r = 0; r < count; ++r) rt.prefixes.rankUsage.push_back(std::make_shared<ernie55::PrefixUsage>(perRank));
        rt.prefixes.limit = std::min<size_t>(perRank / rt.prefixLayout->historyBytes,
            RecurrentPrefixLimit("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", INT_MAX));
        if (GetMaxTokens() > 0) rt.prefixes.limit = std::min(rt.prefixes.limit, size_t(GetMaxTokens() / pageRows));
        if (rt.ranks.front()->groupedMoe)
            fprintf(stderr, "[FastLLM] ERNIE TP4 routed experts: SM120 MXFP8 x MXFP4 grouped GEMM.\n");
    } catch (...) {
        rt.initializationFailure = std::current_exception();
        throw;
    }
#endif
}
#ifdef FASTLLM_ERNIE55_CUDA
static void Advance(ernie55::Request &request, Data &cache, int count) {
    request.length += count;
    // The scheduler reads only the length and reservation. The root owns no KV payload.
    if (cache.expansionDims.empty() || cache.expansionDims[1] < request.length) {
        const int cap = (request.length + 127) / 128 * 128;
        cache.expansionDims = {1, cap, 1};
        cache.strides = {uint64_t(cap), 1, 1};
    }
    cache.Resize({1, request.length, 1});
}
static bool DeviceSampling(const GenerationConfig &config, std::vector<float> *retLogits) {
    return !retLogits && !config.output_logits && config.output_token_least <= 0 &&
           std::isfinite(config.temperature) && config.temperature > 0 && std::isfinite(1.f / config.temperature) &&
           config.top_p > 0 && config.top_p <= 1 && std::isfinite(config.repeat_penalty) && config.repeat_penalty > 0;
}
#endif
int Ernie55Model::ForwardSequence(const Data &input, int offset, int length, int start, Data &cache,
                                  const GenerationConfig &config, const LastTokensUnit &last,
                                  std::vector<float> *retLogits) {
#ifndef FASTLLM_ERNIE55_CUDA
    throw std::runtime_error("ERNIE 5.5 Flash requires an NVIDIA CUDA build");
#else
    auto &rt = *runtime;
    std::lock_guard<std::mutex> lock(rt.mutex);
    PrepareRuntime();
    auto req = std::static_pointer_cast<ernie55::Request>(cache.kvStorageOwner);
    if (start == 0 && (!req || req->length)) {
        req = std::make_shared<ernie55::Request>(rt.ranks.size(), block_cnt);
        cache.kvStorageOwner = req;
    }
    int limit = std::min(proposals, max_positions - start - 1);
    const int promptLength = config.input_token_length > 0 ? config.input_token_length : (req ? req->inputRows : 0);
    if (promptLength > 0 && config.output_token_limit > 0)
        limit = std::min(limit, config.output_token_limit - (start - promptLength) - 2);
    // An exclusive request can extend its bank before decode or speculative verification.
    if (rt.exclusive && req && rt.exclusive->pastKeyValues.front().first.kvStorageOwner == req && req->pending.empty()) {
        const int ahead = length == 1 && start >= promptLength ? std::max(0, limit) : 0;
        const int end = start + length + ahead;
        if (end > req->reservedRows) {
            auto &previous = rt.admitted.at(rt.exclusive);
            const auto next = rt.AuxiliaryBytes(end);
            const auto total = rt.auxiliaryBytes - previous + next;
            if (!rt.Reserve(*req, end, total))
                throw CudaWorkspaceExhausted("ERNIE request reached its physical KV capacity");
            previous = next;
            rt.auxiliaryBytes = total;
        }
    }
    std::shared_ptr<ernie55::PrefixPage> terminal;
    if (req && !req->restored.empty()) {
        if (start + 1 == int(req->restored.size()) * rt.prefixLayout->rows) {
            AssertInFastLLM(length == 1, "ERNIE cached terminal position mismatch");
            terminal = req->restored.back();
        }
        rt.Run([&](ernie55::Rank &rank) {
            rank.RestorePrefix(*rt.prefixLayout, length, decoderLayers, req->restored,
                                   req->ranks[rank.id].MutableLayers(), req->draftKV[rank.id]);
        });
        req->restored.clear();
    }
    Data ids(input);
    ids.ToDevice(CPU);
    ToDataType(ids, FLOAT32);
    auto &embedding = weight.weight.at("model.embed_tokens.weight");
    auto runRanks = [&](const ernie55::RankTask &task) { rt.Run(task); };
    AssertInFastLLM(req && length > 0, "ERNIE missing KV request");
    const int anchor = int(reinterpret_cast<float *>(ids.cpuData)[offset]);
    if (!req->pending.empty()) {
        auto next = req->pending.front();
        AssertInFastLLM(length == 1 && anchor == next.first, "ERNIE DSpark pending token mismatch");
        req->pending.pop_front();
        return next.second;
    }
    AssertInFastLLM(req->length == start, "ERNIE KV continuation position mismatch");
    const bool supported = !config.NeedsTokenHistory() && !config.output_logits && !retLogits &&
                           !config.tool_call_grammar && !config.tool_call_token_mask &&
                           config.tool_call_allowed_token_ids.empty() && config.output_token_least <= 0;
    const bool promptRow = promptLength > start || start < int(req->prompt.size());
    if (!terminal && !promptRow && limit > 0 && supported && length == 1 && start > 0 &&
        !isIntermediateChunkedPrefill && config.prefill_chunk_remaining < 0) {
        auto tokens = ernie55::Speculate(runRanks, embedding, decoderLayers, *req, anchor, noiseToken, draftBlock, limit, draftConfidence, config);
        Advance(*req, cache, tokens.size());
        for (size_t i = 1; i < tokens.size(); ++i) req->pending.emplace_back(tokens[i - 1], tokens[i]);
        return tokens.front();
    }
    // Upload each prompt embedding once per rank. The four initial mHC streams
    // have identical values and can be expanded in device memory.
    const int hostStreams = length >= 64 ? 1 : 4;
    Data host(BFLOAT16, {1, length, hostStreams, embed_dim});
    if (!terminal) host.Allocate(false);
    for (int t = 0; !terminal && t < length; ++t) {
        int token = int(((float *)ids.cpuData)[offset + t]);
        AssertInFastLLM(token >= 0 && token < embedding.dims[0], "ERNIE input token out of vocabulary");
        auto src = embedding.cpuData + size_t(token) * embed_dim * 2;
        for (int c = 0; c < hostStreams; ++c)
            std::memcpy(host.cpuData + size_t(hostStreams * t + c) * embed_dim * 2, src, embed_dim * 2);
    }
    const bool greedy = config.IsSimpleGreedy() && config.temperature > 0 &&
                        config.output_token_least <= 0 && !retLogits;
    const bool deviceSampling = !greedy && DeviceSampling(config, retLogits);
    int sampledToken = -1;
    struct Candidate {
        int id;
        float score;
    };
    // ABI of FastllmCudaGreedySamplingPackedCandidateWithIdOffset.
    static_assert(sizeof(Candidate) == 2 * sizeof(int));
    std::vector<Candidate> candidates(rt.ranks.size());
    Data logits(FLOAT32, {1, embedding.dims[0]});
    if (!greedy && !deviceSampling)
        logits.Allocate(false);
    const auto &layout = *rt.prefixLayout;
    const int firstPage = start / layout.rows;
    const int cacheEnd = std::min<int>(start + length, req->prompt.size() / layout.rows * layout.rows);
    std::vector<std::shared_ptr<ernie55::PrefixPage>> pages;
    if (!terminal && cacheEnd > start && req->historyGeneration == rt.historyGeneration) {
        const int endPage = (cacheEnd + layout.rows - 1) / layout.rows;
        size_t bytes = 0;
        for (int i = firstPage; i < endPage; ++i) {
            if (i == firstPage && req->partial) {
                pages.push_back(std::move(req->partial));
                continue;
            }
            const bool checkpoint = req->NeedsCheckpoint(i + 1, req->prompt.size() / layout.rows);
            pages.push_back(std::make_shared<ernie55::PrefixPage>(checkpoint, rt.prefixes.rankUsage));
            bytes += layout.historyBytes + (checkpoint ? layout.checkpointBytes : 0);
        }
        bool room = rt.prefixes.MakeRoom(req->prefixParent, pages.size(), bytes);
        for (const auto &rank : rt.ranks) {
            uint64_t free, total;
            while (room && FastllmCudaGetMemoryInfo(rank->device, free, total)) {
                const auto missing = ernie55::KvShortfall(*rank, *rt.prefixes.rankUsage[rank->id], free, total,
                                                          bytes + rt.auxiliaryBytes, rt.rankKvLimit);
                if (!missing) break;
                room = rt.prefixes.Reclaim(rank->id, req->prefixParent, missing);
            }
        }
        if (!room) {
            pages.clear();
            req->prompt.clear();
        }
    }
    if (!pages.empty()) {
        // Optional history storage must succeed on every rank before any rank enters NCCL.
        std::vector<int> ready(rt.ranks.size());
        runRanks([&](ernie55::Rank &rank) {
            ready[rank.id] = std::all_of(pages.begin(), pages.end(), [&](const auto &page) {
                return page->ranks[rank.id]->TryAllocate(rank.device, layout, page->checkpoint);
            });
        });
        if (std::find(ready.begin(), ready.end(), 0) != ready.end()) {
            pages.clear();
            req->prompt.clear();
        }
    }
    const bool decodeGraph = !terminal && pages.empty() && !proposals && length == 1 && start > 0 && GetFastllmEnv().cudaGraph;
    if (decodeGraph && !rt.graphAttempted && GraphCaptureScope::Allowed()) {
        rt.graphAttempted = true;
        const int contextLimit = tokensLimit > 0 ? std::min(max_positions, tokensLimit) : max_positions;
        runRanks([&](ernie55::Rank &rank) { rank.WarmGraph(decoderLayers, contextLimit); });
        if (FastllmCudaGraphMemoryPoolBegin()) {
            std::vector<int> ok(rt.ranks.size());
            try {
                runRanks([&](ernie55::Rank &rank) { ok[rank.id] = rank.CaptureGraph(decoderLayers); });
            } catch (...) {
                FastllmCudaGraphMemoryPoolAbort();
                throw;
            }
            rt.graphReady = FastllmCudaGraphMemoryPoolEnd(rt.graphScratch) &&
                            std::all_of(ok.begin(), ok.end(), [](int v) { return v; });
        }
        rt.fullReady = rt.graphReady && std::all_of(rt.ranks.begin(), rt.ranks.end(),
                                                    [](const auto &r) { return r->graph.full != nullptr; });
        rt.sparseReady = rt.graphReady && std::all_of(rt.ranks.begin(), rt.ranks.end(),
                                                     [](const auto &r) { return r->graph.sparse != nullptr; });
        if (!rt.graphReady)
            fprintf(stderr, "[Fastllm] ERNIE decode graph unavailable, using eager decode.\n");
    }
    const bool replay = decodeGraph && rt.graphReady;
    // Short compression boundaries retain the eager attention arithmetic.
    const bool full = replay && start < rt.ranks.front()->graph.ContextCapacity() &&
                      (start < 2048 ? rt.fullReady && (start + 1) % 128 != 0 : rt.sparseReady);
    NcclSubmitRendezvous submission(rt.ranks.size());
    runRanks([&](ernie55::Rank &rank) {
        ernie55::PrefixCapture capture{layout, firstPage, start, cacheEnd, rank.id, pages};
        struct ResetRecording {
            ernie55::Rank &rank;
            ~ResetRecording() { rank.recording = nullptr; }
        } reset{rank};
        rank.recording = pages.empty() ? nullptr : &capture;
        Data uploaded(BFLOAT16, host.dims), streams, result;
        Data *output = &result;
        if (!terminal) {
            uploaded.ToDevice(CUDA, {rank.device}, false);
            uploaded.Allocate(false);
            FastllmCudaCopyFromHostToDevice(uploaded.cudaData, host.cpuData, host.GetBytes());
            if (hostStreams == 1) Repeat(uploaded, 2, 4, streams);
        }
        Data &h = hostStreams == 1 ? streams : uploaded;
        if (terminal) {
            Data lastRow;
            lastRow.FakeFrom(terminal->ranks[rank.id]->packed, layout.terminalOffset);
            lastRow.dataType = BFLOAT16;
            lastRow.Resize({1, 1, 4, embed_dim});
            rank.Head(lastRow, result);
        } else if (replay) {
            rank.ReplayGraph(h, start, decoderLayers, req->ranks[rank.id].MutableLayers(), submission, full);
            output = &rank.graph.logits;
        } else {
            std::array<Data,3> features;
            rank.Decode(h, start, decoderLayers, req->ranks[rank.id].MutableLayers(), result, proposals ? &features : nullptr);
            if (proposals) {
                int captured = features[0].dims[1];
                rank.CommitDraft(features, start + length - captured, captured, req->draftKV[rank.id]);
            }
        }
        int shard = output->Count(0);
        AssertInFastLLM(shard * rank.size == embedding.dims[0], "ERNIE vocabulary shard mismatch");
        if (greedy) {
            Data candidate(INT32, {2});
            candidate.ToDevice(CUDA, {rank.device}, false);
            candidate.Allocate(false);
            AssertInFastLLM(FastllmCudaGreedySamplingPackedCandidateWithIdOffset(
                                (float *)output->cudaData, candidate.cudaData, 1, shard, rank.id * shard),
                            "ERNIE greedy candidate failed");
            FastllmCudaSyncCurrentThreadStream();
            FastllmCudaCopyFromDeviceToHost(&candidates[rank.id], candidate.cudaData, sizeof(Candidate));
        } else if (deviceSampling) {
            Data full(FLOAT32);
            rank.GatherLogits(*output, 1, full);
            if (rank.id == 0)
                SampleCudaLogitsRows(full, &config, 1, &last, 1, &sampledToken);
            FastllmCudaSyncCurrentThreadStream();
        } else {
            FastllmCudaSyncCurrentThreadStream();
            FastllmCudaCopyFromDeviceToHost((float *)logits.cpuData + rank.id * shard,
                                            output->cudaData, output->GetBytes());
        }
    });
    for (int i = 0; i < int(pages.size()); ++i) {
        const int pos = (firstPage + i) * layout.rows;
        if (pos + layout.rows > cacheEnd) { req->partial = pages[i]; break; }
        ernie55::PrefixKey key{req->prefixParent, {req->prompt.begin() + pos, req->prompt.begin() + pos + layout.rows}};
        pages[i]->previous = std::move(req->recordingTail);
        rt.prefixes.Publish(key, pages[i]);
        req->recordingTail = pages[i];
        req->Track(pages[i], decoderLayers, layout.rows);
    }
    if (start + length >= int(req->prompt.size())) {
        std::vector<int>().swap(req->prompt);
        req->recordingTail.reset();
    }
    if (replay && !rt.replayReported[full]) {
        rt.replayReported[full] = true;
        fprintf(stderr, "[Fastllm] ERNIE %s decode replayed %zu CUDA Graph launches per rank on %zu devices.\n",
                full ? "full" : "segmented", full ? size_t(1) : rt.ranks[0]->graph.segments.size(),
                rt.ranks.size());
    }
    Advance(*req, cache, length);
    if (deviceSampling) return sampledToken;
    if (greedy) {
        auto best = std::max_element(candidates.begin(), candidates.end(), [](auto a, auto b) {
            return a.score < b.score || (a.score == b.score && a.id > b.id);
        });
        return best->id;
    }
    if (config.output_token_least > 0) {
        std::vector<std::pair<Data *, Data *>> kv{{&cache, &cache}};
        ResetLogitsOfEOS(1, &logits, kv, {config});
    }
    if (retLogits)
        retLogits->assign((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
    return LLMSampling(logits, 0, config, last);
#endif
}
bool Ernie55Model::PopPendingResponseToken(ResponseContext *ctx, int previous, int &token) {
#ifdef FASTLLM_ERNIE55_CUDA
    if (proposals && ctx && !ctx->pastKeyValues.empty()) {
        std::lock_guard<std::mutex> lock(runtime->mutex);
        auto req = std::static_pointer_cast<ernie55::Request>(ctx->pastKeyValues.front().first.kvStorageOwner);
        if (req && !req->pending.empty()) {
            auto next = req->pending.front();
            AssertInFastLLM(next.first == previous, "ERNIE DSpark publication mismatch");
            token = next.second;
            req->pending.pop_front();
            return true;
        }
    }
#endif
    return false;
}
bool Ernie55Model::SetSaveHistoryChat(bool save) {
#ifdef FASTLLM_ERNIE55_CUDA
    std::lock_guard<std::mutex> contextGuard(dictLocker);
    std::lock_guard<std::mutex> lock(runtime->mutex);
    save = save && RecurrentPrefixCacheEnabled();
    if (!save) {
        runtime->prefixes.Clear();
        ++runtime->historyGeneration;
    }
#endif
    return basellm::SetSaveHistoryChat(save);
}
void Ernie55Model::AddPromptCache(const std::vector<int> &tokens) {
    if (tokens.empty() || !saveHistoryChat) return;
    GenerationConfig config;
    config.output_token_limit = 1;
    config.add_special_tokens = false;
    int handle = LaunchResponseTokens(tokens, config);
    while (FetchResponseTokens(handle) >= 0) {}
}
bool Ernie55Model::TryRestoreRequestHistory(ResponseContext *ctx) {
#ifdef FASTLLM_ERNIE55_CUDA
    if (!ctx || ctx->pastKeyValues.empty()) return false;
    std::lock_guard<std::mutex> lock(runtime->mutex);
    auto &rt = *runtime;
    auto &root = ctx->pastKeyValues.front().first;
    if (rt.waiting.count(ctx) || rt.exclusive || rt.admitted.count(ctx)) return false;
    if (!ctx->cacheLen) root.kvStorageOwner.reset();
    if (!saveHistoryChat || !rt.prefixLayout || !rt.prefixes.limit || ctx->cacheLen ||
        !ctx->multimodalInput.empty() || IsPDDecode()) return false;
    int rows = rt.prefixLayout->rows;
    if (ctx->currentTokens.size() < size_t(rows)) return false;
    auto req = std::make_shared<ernie55::Request>(rt.ranks.size(), block_cnt);
    req->historyGeneration = rt.historyGeneration;
    const auto &tokens = ctx->currentTokens;
    // Bound both the retained pages and one request's unpublished recording.
    int cap = std::min<size_t>(tokens.size(), rt.prefixes.limit * rows);
    req->prompt.assign(tokens.begin(), tokens.begin() + cap);
    uint64_t parent = 0;
    for (int pos = 0; pos + rows <= cap; pos += rows) {
        ernie55::PrefixKey key{parent, {tokens.begin() + pos, tokens.begin() + pos + rows}};
        auto page = rt.prefixes.Find(key);
        if (!page) break;
        req->forkPage = pos / rows + 1;
        parent = page->id;
        if (page->checkpoint) req->recordingTail = page;
    }
    for (auto page = req->recordingTail; page; page = page->previous)
        req->restored.push_back(page);
    std::reverse(req->restored.begin(), req->restored.end());
    for (const auto &page : req->restored) req->Track(page, decoderLayers, rows);
    // Keep one scheduler input slot for sampling. On an exact hit its cached
    // residual feeds the vocabulary head; attention and experts are already complete.
    ctx->cacheLen = std::min(int(req->restored.size()) * rows, int(tokens.size()) - 1);
    if (ctx->cacheLen) {
        ctx->currentTokens.erase(ctx->currentTokens.begin(), ctx->currentTokens.begin() + ctx->cacheLen);
        Advance(*req, root, ctx->cacheLen);
    }
    root.kvStorageOwner = std::move(req);
    return ctx->cacheLen > 0;
#else
    return false;
#endif
}
bool Ernie55Model::CanAdmitResponseContext(const ResponseContext *ctx) const {
#ifdef FASTLLM_ERNIE55_CUDA
    auto &rt = *runtime;
    std::lock_guard<std::mutex> lock(rt.mutex);
    return rt.admitted.count(ctx) || (!rt.exclusive && !rt.waiting.count(ctx));
#else
    return true;
#endif
}
bool Ernie55Model::TryAdmitResponseContext(ResponseContext *ctx) {
#ifdef FASTLLM_ERNIE55_CUDA
    auto &rt = *runtime;
    std::lock_guard<std::mutex> lock(rt.mutex);
    PrepareRuntime();
    if (!rt.pageAdmission || rt.admitted.count(ctx)) return true;
    if (rt.exclusive || rt.waiting.count(ctx)) return false;
    auto &root = ctx->pastKeyValues.front().first;
    auto req = std::static_pointer_cast<ernie55::Request>(root.kvStorageOwner);
    if (!req) req = std::make_shared<ernie55::Request>(rt.ranks.size(), block_cnt);
    ernie55::BindKvBanks(*req, rt.ranks, decoderLayers, rt.prefixLayout->rows);
    const int input = int(ctx->allTokens.size());
    req->inputRows = input;
    const int limit = tokensLimit > 0 ? std::min(max_positions, tokensLimit) : max_positions;
    const int output = ctx->generationConfig.output_token_limit;
    int end = output > 0 ? int(std::min<int64_t>(limit, int64_t(input) + output - 1)) : limit;
    end = std::max(input, end);
    auto auxiliary = rt.AuxiliaryBytes(end);
    bool ready = rt.Reserve(*req, end, rt.auxiliaryBytes + auxiliary);
    if (!ready && rt.admitted.empty() && end > input) {
        // An oversized output allowance need not prevent a short answer.
        // With no peers, grow one block at a time up to actual GPU capacity.
        end = input;
        auxiliary = rt.AuxiliaryBytes(end);
        ready = rt.Reserve(*req, end, auxiliary);
        if (ready) rt.exclusive = ctx;
    }
    if (ready) {
        rt.admitted.emplace(ctx, auxiliary);
        rt.auxiliaryBytes += auxiliary;
        root.kvStorageOwner = std::move(req);
        return true;
    }
    // Deferred restore may already have pinned complete prefix pages. Return
    // them before waiting so the active decoders keep their forward progress.
    root.kvStorageOwner.reset();
    if (ctx->cacheLen) {
        ctx->currentTokens = ctx->allTokens;
        ctx->cacheLen = 0;
        root.dims.clear();
        root.expansionDims.clear();
        root.strides.clear();
    }
    if (rt.admitted.empty()) {
        ctx->error = ResponseContextErrorPromptTooLong;
        ctx->isEnding = true;
        fprintf(stderr, "[Fastllm] ERNIE prompt of %d tokens exceeds available KV capacity.\n", input);
        NotifyResponseReady();
    } else {
        // The scheduler checks deferred history once. This tentative restore was
        // rolled back, so retry the trie after a slot opens (even after a cold miss).
        ctx->intParams.erase("deferred_history_checked");
        rt.waiting.insert(ctx);
        if (verbose) fprintf(stderr, "[Fastllm] ERNIE KV admission deferred %d input tokens (%zu active).\n", input, rt.admitted.size());
    }
    return false;
#else
    return true;
#endif
}
void Ernie55Model::OnResponseContextRemoved(ResponseContext *ctx) {
#ifdef FASTLLM_ERNIE55_CUDA
    auto &rt = *runtime;
    std::lock_guard<std::mutex> lock(rt.mutex);
    rt.waiting.erase(ctx);
    auto it = rt.admitted.find(ctx);
    if (it == rt.admitted.end()) return;
    rt.auxiliaryBytes -= it->second;
    rt.admitted.erase(it);
    auto &root = ctx->pastKeyValues.front().first;
    root.kvStorageOwner.reset();
    root.expansionDims.clear();
    root.dims.clear();
    rt.waiting.clear();
    if (rt.exclusive == ctx) rt.exclusive = nullptr;
#endif
}
void Ernie55Model::OnResponseContextFinished(ResponseContext *ctx) {
#ifdef FASTLLM_ERNIE55_CUDA
    if (proposals && ctx && !ctx->pastKeyValues.empty()) {
        auto req = std::static_pointer_cast<ernie55::Request>(ctx->pastKeyValues.front().first.kvStorageOwner);
        if (req && req->rounds && verbose)
            fprintf(stderr, "[Fastllm] ERNIE DSpark rounds=%d proposed=%d accepted=%d\n",
                    req->rounds, req->proposed, req->accepted);
    }
    OnResponseContextRemoved(ctx);
#endif
}
static int Position(const Data &positions) {
    if (positions.dataDevice == CPU && positions.dataType == FLOAT32 && positions.cpuData)
        return int(*reinterpret_cast<const float *>(positions.cpuData));
    Data p(positions);
    p.ToDevice(CPU);
    ToDataType(p, FLOAT32);
    return int(((float *)p.cpuData)[0]);
}
int Ernie55Model::Forward(const Data &ids, const Data &, const Data &pos, std::vector<std::pair<Data, Data>> &kv,
                          const GenerationConfig &cfg, const LastTokensManager &last, std::vector<float> *logits) {
    return ForwardSequence(ids, 0, ids.Count(0), Position(pos), kv.at(0).first, cfg,
                           last.units.empty() ? LastTokensUnit() : last.units[0], logits);
}
std::vector<int> Ernie55Model::ForwardBatch(int batch, const Data &ids, const std::vector<Data *> &,
                                            const std::vector<Data *> &pos, const std::vector<int> &lengths,
                                            std::vector<std::pair<Data *, Data *>> &kv,
                                            const std::vector<GenerationConfig> &cfg,
                                            const LastTokensManager &last,
                                            std::vector<std::vector<float> *> *logits) {
#ifdef FASTLLM_ERNIE55_CUDA
    if (batch > 1 && !proposals && std::all_of(lengths.begin(), lengths.end(), [](int n) { return n == 1; })) {
        std::vector<int> positions;
        positions.reserve(batch);
        for (auto *p : pos) positions.push_back(Position(*p));
        const int capacity = std::min(1 << 20, tokensLimit > 0 ? std::min(tokensLimit, max_positions) : max_positions);
        bool ready = true;
        for (int i = 0; i < batch && ready; ++i) {
            auto *req = static_cast<ernie55::Request *>(kv.at(i * block_cnt).first->kvStorageOwner.get());
            ready = req && req->restored.empty() && positions[i] >= int(req->prompt.size());
        }
        if (ready && std::all_of(positions.begin(), positions.end(), [capacity](int n) { return n > 0 && n < capacity; }))
            return ForwardDecodeBatch(ids, positions, kv, cfg, last, logits);
    }
#endif
    std::vector<int> out;
    int offset = 0;
    for (int b = 0; b < batch; ++b) {
        out.push_back(ForwardSequence(ids, offset, lengths[b], Position(*pos[b]), *kv.at(b * block_cnt).first,
                                      cfg[b], b < int(last.units.size()) ? last.units[b] : LastTokensUnit(),
                                      logits ? logits->at(b) : nullptr));
        offset += lengths[b];
    }
    return out;
}
#ifdef FASTLLM_ERNIE55_CUDA
std::vector<int> Ernie55Model::ForwardDecodeBatch(const Data &input, const std::vector<int> &positions,
        std::vector<std::pair<Data *, Data *>> &kv, const std::vector<GenerationConfig> &cfg,
        const LastTokensManager &last, std::vector<std::vector<float> *> *retLogits) {
    // Each exact forward graph covers up to 256 real rows. Keep a batch's
    // expert GEMM shape independent of other shapes that have already run.
    constexpr int maxGraphRows = 256;
    const int batch = positions.size();
    if (GetFastllmEnv().cudaGraph && batch > maxGraphRows) {
        std::vector<int> result;
        result.reserve(batch);
        for (int first = 0; first < batch;) {
            int count = std::min(maxGraphRows, batch - first);
            if (batch - first - count == 1) --count;
            const int end = first + count;
            Data slice;
            slice.FakeFrom(input, size_t(first) * input.unitSize);
            slice.Resize({1, count});
            std::vector<std::pair<Data *, Data *>> caches(kv.begin() + first * block_cnt, kv.begin() + end * block_cnt);
            LastTokensManager history;
            if (first < int(last.units.size()))
                history.units.assign(last.units.begin() + first, last.units.begin() + std::min(end, int(last.units.size())));
            std::vector<std::vector<float> *> logits;
            if (retLogits) logits.assign(retLogits->begin() + first, retLogits->begin() + end);
            auto ids = ForwardDecodeBatch(slice, {positions.begin() + first, positions.begin() + end}, caches,
                                          {cfg.begin() + first, cfg.begin() + end}, history, retLogits ? &logits : nullptr);
            result.insert(result.end(), ids.begin(), ids.end());
            first = end;
        }
        return result;
    }
    auto &rt = *runtime;
    std::lock_guard<std::mutex> lock(rt.mutex);
    PrepareRuntime();
    auto &embedding = weight.weight.at("model.embed_tokens.weight");
    Data ids(input);
    ids.ToDevice(CPU);
    ToDataType(ids, FLOAT32);
    std::vector<int> tokens(batch), out(batch);
    std::vector<ernie55::Request *> requests(batch);
    bool gpuSampling = true;
    for (int r = 0; r < batch; ++r) {
        tokens[r] = int(reinterpret_cast<const float *>(ids.cpuData)[r]);
        requests[r] = static_cast<ernie55::Request *>(kv.at(r * block_cnt).first->kvStorageOwner.get());
        AssertInFastLLM(requests[r] && requests[r]->length == positions[r], "ERNIE batch KV position mismatch");
        gpuSampling &= DeviceSampling(cfg[r], retLogits ? retLogits->at(r) : nullptr);
    }
    const bool sparse = *std::max_element(positions.begin(), positions.end()) >= 2048;
    const bool useGraph = GetFastllmEnv().cudaGraph;
    const auto shape = std::make_pair(batch, sparse);
    const int capacity = tokensLimit > 0 ? std::min(max_positions, tokensLimit) : max_positions;
    Runtime::BatchCapture eager;
    auto &capture = useGraph ? rt.batches[shape] : eager;
    if (useGraph && !capture.attempted && GraphCaptureScope::Allowed()) {
        rt.Run([&](ernie55::Rank &rank) {
            auto &g = rank.batchGraphs[shape];
            if (!g) {
                auto state = std::make_unique<ernie55::DecodeGraph>();
                state->Init(rank.device, 64 / rank.size, batch, capacity, sparse);
                g = std::move(state);
            }
            FastllmCudaGraphScratchGroup scratch(&rt);
            rank.WarmBatchGraph(*g, decoderLayers);
        });
        FastllmCudaGraphScratchGroup scratch(&rt);
        if (FastllmCudaGraphMemoryPoolBegin()) {
            capture.attempted = true;
            std::vector<int> ok(rt.ranks.size());
            try {
                rt.Run([&](ernie55::Rank &rank) {
                    FastllmCudaGraphScratchGroup rankScratch(&rt);
                    ok[rank.id] = rank.CaptureBatchGraph(*rank.batchGraphs.at(shape), decoderLayers);
                });
            } catch (...) {
                FastllmCudaGraphMemoryPoolAbort();
                throw;
            }
            capture.ready = FastllmCudaGraphMemoryPoolEnd(capture.scratch) &&
                            std::all_of(ok.begin(), ok.end(), [](int x) { return x; });
        }
        if (capture.ready)
            fprintf(stderr, "[Fastllm] ERNIE captured one full decode graph per rank, batch=%d, sparse=%d.\n", batch, int(sparse));
    }
    const int vocab = embedding.dims[0];
    Data hostLogits(FLOAT32, {batch, vocab});
    if (!gpuSampling) hostLogits.Allocate(false);
    NcclSubmitRendezvous submission(rt.ranks.size());
    rt.Run([&](ernie55::Rank &rank) {
        try {
            ernie55::DecodeGraph temporary;
            Data hidden;
            ernie55::EmbedTokens(embedding, tokens, rank.device, hidden);
            const bool replay = useGraph && capture.ready;
            auto *gptr = &temporary;
            if (replay || batch <= 8) {
                // Eager operators can resize outputs. Keep them away from captured addresses.
                auto &cached = (replay ? rank.batchGraphs : rank.smallEagerBatches)[shape];
                if (!cached) cached = std::make_unique<ernie55::DecodeGraph>();
                gptr = cached.get();
            }
            auto &g = *gptr;
            if (g.device < 0) g.Init(rank.device, 64 / rank.size, batch, capacity, sparse);
            std::vector<ernie55::GraphStep> steps(batch);
            for (int r = 0; r < batch; ++r)
                steps[r] = requests[r]->ranks[rank.id].BindBatchStep(rank, positions[r], decoderLayers);
            FastllmCudaCopyFromHostToDevice(g.step.cudaData, steps.data(), steps.size() * sizeof(steps[0]));
            FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(g.residual.cudaData, hidden.cudaData, hidden.GetBytes());
            const bool sampled = rank.id == 0 && gpuSampling && replay && g.BindSampling(cfg);
            AssertInFastLLM(submission.Wait(rank.id, NcclSubmitRendezvous::Before, 0, 0), submission.Error());
            if (replay) {
                AssertInFastLLM(FastllmCudaGraphLaunch(g.full), "ERNIE batch graph launch failed");
            } else {
                rank.BatchBody(g, decoderLayers);
            }
            AssertInFastLLM(submission.Wait(rank.id, NcclSubmitRendezvous::After, 0, 0), submission.Error());
            if (rank.id == 0) {
                if (sampled) {
                    AssertInFastLLM(FastllmCudaGraphLaunch(g.sample), "ERNIE sampler graph launch failed");
                    g.ReadSample(out.data());
                } else if (gpuSampling)
                    SampleCudaLogitsRows(g.logits, cfg.data(), batch, last.units.data(), std::min(batch, int(last.units.size())), out.data());
                else {
                    FastllmCudaSyncCurrentThreadStream();
                    FastllmCudaCopyFromDeviceToHost(hostLogits.cpuData, g.logits.cudaData, g.logits.GetBytes());
                }
            }
            FastllmCudaSyncCurrentThreadStream();
        } catch (...) {
            submission.Abort("ERNIE batched decode submission failed");
            throw;
        }
    });
    for (int r = 0; r < batch; ++r) {
        Data &cache = *kv.at(r * block_cnt).first;
        Advance(*requests[r], cache, 1);
        if (gpuSampling) continue;
        Data row;
        row.FakeFrom(hostLogits, size_t(r) * vocab * sizeof(float));
        row.Resize({1, vocab});
        if (cfg[r].output_token_least > 0) {
            std::vector<std::pair<Data *, Data *>> cacheRow{{&cache, &cache}};
            ResetLogitsOfEOS(1, &row, cacheRow, {cfg[r]});
        }
        if (retLogits && retLogits->at(r)) {
            auto values = reinterpret_cast<float *>(row.cpuData);
            retLogits->at(r)->assign(values, values + vocab);
        }
        out[r] = LLMSampling(row, 0, cfg[r], r < int(last.units.size()) ? last.units[r] : LastTokensUnit());
    }
    return out;
}
#endif
} // namespace fastllm
