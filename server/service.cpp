#include "service.h"
#include "protocol.h"
#include "input.h"
#include "media.h"
#include "vectors.h"
#include "model.h"
#include "parallel/model.h"
#include "models/naive_n05_flash.h"
#include <string_view>
#include "models/mimo_tool_grammar.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <set>
#include <sstream>
#include <mutex>
#include <thread>
#include <limits>
#ifdef __linux__
#include <sched.h>
#endif

namespace serving {
using namespace fastllm;
namespace {
bool isQwen4(const Json &cfg) {
    static const std::set<std::string> types = {"qwen4_exp", "qwen4_exp_text", "qwen4_moe",
        "qwen4_moe_text", "qwen3_8_flash_next", "qwen3_8_flash_next_text"};
    const auto text = cfg.find("text_config");
    if (types.count(cfg.value("model_type", "")) ||
        (text != cfg.end() && text->is_object() && types.count(text->value("model_type", "")))) return true;
    for (const auto &arch : cfg.value("architectures", std::vector<std::string>{}))
        if (arch == "Qwen4ExpForConditionalGeneration" || arch == "Qwen4MoeForConditionalGeneration" ||
            arch == "Qwen3_8FlashNextForConditionalGeneration") return true;
    return false;
}

void configureDraft(const Options &o, bool qwenDp) {
    if (qwenDp && o.values.contains("dspark") && o.get("dspark") != "0")
        throw std::invalid_argument("Qwen4 attention DP2 supports ordinary or DFlash2 decoding only");
    if (qwenDp && o.values.contains("draft")) {
        const auto draft = readJson(o.get("draft") + "/config.json");
        const auto architectures = draft.value("architectures", std::vector<std::string>{});
        if (std::find(architectures.begin(), architectures.end(), "DFlash2DraftModel") == architectures.end())
            throw std::invalid_argument("Qwen4 attention DP2 requires a DFlash2 draft checkpoint");
        const int block = draft.value("dflash_config", Json::object()).value("block_size", 0);
        const int tokens = o.number("draft_tokens", block - 1);
        if (tokens < 1 || tokens >= block)
            throw std::invalid_argument("DFlash2 --draft_tokens must be between 1 and checkpoint block_size - 1");
        setenv("FASTLLM_DFLASH_MODEL_PATH", o.get("draft").c_str(), 1);
        setenv("FASTLLM_DFLASH_BLOCK_SIZE", std::to_string(tokens + 1).c_str(), 1);
    } else if (o.values.contains("draft"))
        setenv("FASTLLM_DSPARK_MODEL_PATH", o.get("draft").c_str(), 1);
    if (o.values.contains("speculative_dspark_confidence_threshold"))
        setenv("FASTLLM_DSPARK_CONFIDENCE_THRESHOLD",
               o.get("speculative_dspark_confidence_threshold").c_str(), 1);
    if (o.values.contains("dspark") || (o.values.contains("draft_tokens") && !qwenDp))
        setenv("FASTLLM_DSPARK_TOKENS", o.get("dspark", o.get("draft_tokens")).c_str(), 1);
    if (qwenDp && !o.values.contains("draft") && o.values.contains("draft_tokens"))
        throw std::invalid_argument("Qwen4 attention DP2 --draft_tokens requires a DFlash2 draft checkpoint");
}

DataType dtype(const std::string &value) {
    static const std::map<std::string, DataType> types = {
        {"auto", DATA_AUTO_SOURCE}, {"float16", FLOAT16},   {"fp16", FLOAT16}, {"float32", FLOAT32},
        {"bf16", BFLOAT16},         {"bfloat16", BFLOAT16}, {"fp8", FP8_E4M3}, {"fp8_e4m3", FP8_E4M3},
        {"half", FLOAT16},          {"float8", FP8_E4M3},   {"int8", INT8},    {"int4", INT4_NOZERO},
        {"int4g", INT4_GROUP},      {"int2g", INT2_GROUP}};
    auto it = types.find(value);
    if (it == types.end())
        throw std::invalid_argument("Unsupported dtype: " + value);
    return it->second;
}
std::pair<DataType, int> weightType(std::string value) {
    int group = 128;
    if (value.size() > 5 && (value.rfind("int4g", 0) == 0 || value.rfind("int2g", 0) == 0)) {
        size_t end = 0;
        group = std::stoi(value.substr(5), &end);
        if (group < 1 || end != value.size() - 5)
            throw std::invalid_argument("Invalid quantization group size");
        value.resize(5);
    }
    return {dtype(value), group};
}
int defaultThreads() {
    int available = std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0)
        available = CPU_COUNT(&cpus);
#endif
    return std::clamp(available - 2, 1, 32);
}
std::string tpSpec(std::string tp) {
    if (tp.empty() || tp == "false" || tp == "off" || tp == "none" || tp == "disable")
        return {};
    if (tp.rfind("cuda:", 0) == 0)
        tp.erase(0, 5);
    else if (tp.find(',') == std::string::npos) {
        size_t n = 0;
        int count = std::stoi(tp, &n);
        if (n != tp.size() || count < 0 || count > 256)
            throw std::invalid_argument("Invalid --tp");
        std::string result = "cuda:0";
        for (int i = 1; i < count; ++i)
            result += "," + std::to_string(i);
        return result;
    }
    std::istringstream list(tp);
    std::set<int> seen;
    std::string s;
    while (std::getline(list, s, ',')) {
        size_t n = 0;
        int id = std::stoi(s, &n);
        if (id < 0 || n != s.size() || !seen.insert(id).second)
            throw std::invalid_argument("Invalid CUDA device list");
    }
    if (seen.empty() || tp.back() == ',')
        throw std::invalid_argument("Empty CUDA device");
    return "cuda:" + tp;
}
struct Active {
    int handle = -1, limit = 0, count = 0;
    uint64_t generation = 0;
    std::atomic<bool> abortRequested{false};
    bool hasStop = false;
    ClientPtr client;
    std::string conversation;
    std::unique_ptr<Output> output;
};
} // namespace
struct Service::Impl {
    Options opt;
    Json generation = Json::object(), cfg;
    std::unique_ptr<ModelInput> input;
    std::unique_ptr<VectorEncoder> encoder;
    std::unique_ptr<basellm> model;
    std::mutex mu, embeddingMutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> queue;
    std::vector<std::shared_ptr<Active>> active;
    std::vector<std::thread> workers;
    std::thread collector;
    bool stopping = false;
    int admitted = 0, vectorContext = 0;

    explicit Impl(const Options &o) : opt(o) {
        cfg = readJson(o.model + "/config.json");
        if (std::ifstream(o.model + "/generation_config.json"))
            generation = readJson(o.model + "/generation_config.json");
        auto tp = tpSpec(o.get("tp"));
        const auto type = cfg.value("model_type", "");
        const auto first = tp.substr(0, tp.find(','));
        const bool dsv = type == "deepseek_v41";
        bool multi = tp.find(',') != std::string::npos;
        if (multi && (type == "mimo_v2" || type == "naive_n05_flash"))
            SetCudaSlabMB(16);
        else if (multi && dsv)
            SetCudaSlabMB(256);
        auto place = o.get(
            "device", tp.empty()
                          ? "cpu"
                          : (dsv && multi ? "multicuda:" + tp.substr(5) : first));
        SetDeviceMap({{place, 1}});
        SetMoeDeviceMap({{o.get("moe_device", dsv || tp.empty() ? place : tp), 1}});
        if (!tp.empty())
            setenv("FASTLLM_TP", tp.c_str(), 1);
        if (o.values.contains("ep"))
            setenv("FASTLLM_EP", o.get("ep").c_str(), 1);
        const int dp = o.number("attn_dp_size", 1);
        const bool qwenDp = dp > 1 && isQwen4(cfg);
        configureDraft(o, qwenDp);
        const char *draftWidth = std::getenv("FASTLLM_DSPARK_TOKENS");
        const bool autoDraft = draftWidth && std::string_view(draftWidth) == "auto";
        if (autoDraft) {
            if (o.role != "decode")
                throw std::invalid_argument("--dspark auto requires the PD decode role");
            const char *draft = std::getenv("FASTLLM_DSPARK_MODEL_PATH");
            if (!draft || !*draft)
                throw std::invalid_argument("--dspark auto requires a draft model (--draft PATH)");
        }
        SetNgramDevice(o.get("ngram_device", "cpu"));
        if (o.values.contains("gpu_mem_ratio"))
            SetGpuMemRatio(std::stof(o.get("gpu_mem_ratio")));
        if (dsv)
            setenv("FASTLLM_DSV41_DECODER_SWA_BOUNDED_REPLAY",
                   boolean(o.get("fast_prefill", "false")) && !boolean(o.get("no_fast_prefill", "false"))
                       ? "1"
                       : "0",
                   1);
        for (auto key : {"temperature", "top_p", "repeat_penalty"})
            if (o.values.contains(key))
                generation[std::string(key) == "repeat_penalty" ? "repetition_penalty" : key] =
                    std::stod(o.get(key));
        if (o.values.contains("top_k"))
            generation["top_k"] = o.number("top_k", 50);
        int threads = o.number("threads", -1);
        if (threads < 1 && threads != -1)
            throw std::invalid_argument("Invalid thread count");
        SetThreads(threads < 0 ? defaultThreads() : threads);
        SetLowMemMode(boolean(o.get("low", "false")));
        if (int n = o.number("tokens", -1); n > 0)
            SetMaxTokens(n);
        if (int n = o.number("page_size", dsv && multi ? 16 : -1); n > 0)
            SetPageLen(n);
        SetCudaSharedExpert(boolean(o.get("cuda_shared_expert", "true")));
        const char *graphEnv = std::getenv("FASTLLM_CUDA_GRAPH");
        SetCudaGraph(boolean(o.get("cuda_graph", graphEnv ? graphEnv : "true")));
        if (o.values.contains("prefix_cache"))
            setenv("FASTLLM_PREFIX_CACHE", o.get("prefix_cache").c_str(), 1);
        SetCudaEmbedding(boolean(o.get("cuda_embedding", "false")));
        setenv("FASTLLM_CUDA_SERVING_WARMUP", "1", 1);
        ContextOptions context;
        int maxContext = o.number("max_context_length", -1);
        context.maxLength = maxContext;
        // Legacy adapters enforce a shorter serving window after loading.
        auto weights = weightType(o.get("dtype", "auto"));
        const auto moeValue = o.get("moe_dtype");
        auto moeWeights = moeValue.empty() ? std::make_pair(FLOAT32, 128) : weightType(moeValue);

        model = CreateLLMModelFromHF(
            o.model, weights.first, weights.second, type != "bert" && type != "xlm-roberta", "", "", false,
            !moeValue.empty(), moeWeights.first, moeWeights.second, "", context, o.role == "prefill");
        if (!model)
            throw std::runtime_error("Model load failed");
        auto *naive = dynamic_cast<NaiveN05FlashModel *>(model.get());
        if (autoDraft && !naive)
            throw std::invalid_argument("--dspark auto requires a Naive DSpark model");
        auto atype = o.get("atype", "auto");
        if (atype != "auto")
            model->SetDataType(dtype(atype));
        else if (dsv)
            model->SetDataType(FLOAT32);
        else if (naive || !tp.empty())
            model->SetDataType(BFLOAT16);
        if (o.values.contains("moe_atype")) {
            auto ma = o.get("moe_atype");
            model->SetMoeAtype((ma == "nvfp4" || ma == "fp4") ? FP4_E2M1 : dtype(ma));
        }
        auto kv = o.get("kv_cache_dtype", "auto");
        if (kv != "auto")
            model->SetKVCacheDataType(kv == "fp4" || kv == "fp4_e2m1" ? FP4_E2M1 : dtype(kv));
        if (auto index = o.get("indexer_dtype", "auto"); index != "auto") {
            if (index != "fp8" && index != "fp8_e4m3")
                throw std::invalid_argument("Invalid indexer_dtype");
            model->SetIndexerDataType(FP8_E4M3);
        }
        if (o.values.contains("indexer_compute_dtype") || o.values.contains("indexer_tp_storage")) {
            if (!naive)
                throw std::invalid_argument("The selected model does not support Naive indexer controls");
            auto mode = o.get("indexer_compute_dtype", "auto"),
                 store = o.get("indexer_tp_storage", "replicated");
            if (mode != "auto" && mode != "fp8" && mode != "fp8_direct")
                throw std::invalid_argument("Invalid indexer_compute_dtype");
            if (store != "replicated" && store != "layer_shard" && store != "context_shard")
                throw std::invalid_argument("Invalid indexer_tp_storage");
            naive->SetIndexerCompute(mode == "auto"  ? NaiveIndexerCompute::Auto
                                     : mode == "fp8" ? NaiveIndexerCompute::FP8
                                                     : NaiveIndexerCompute::FP8Direct);
            naive->SetIndexerTPStorage(store != "replicated", store == "context_shard");
        }
        if (dp > 1) {
            auto *layout = dynamic_cast<parallel::AttentionParallelModel *>(model.get());
            if (!layout)
                throw std::invalid_argument("Model has no attention DP adapter");
            layout->ConfigureAttentionParallel(dp);
        }
        if (o.values.contains("dspark_tp_size") || o.values.contains("dspark_dp_size")) {
            if (!naive)
                throw std::invalid_argument("Model has no external DSpark layout adapter");
            bool replicas = o.values.contains("dspark_dp_size");
            naive->ConfigureDraftParallel(o.number(replicas ? "dspark_dp_size" : "dspark_tp_size", 1),
                                          replicas);
        }
        if (auto b = o.number("max_batch", -1); b > 0)
            model->maxBatch = model->canDoBatchForward || model->canDoConcurrentForward ? b : 1;
        if (maxContext > model->max_positions)
            throw std::invalid_argument("Requested context exceeds the checkpoint window");
        if (maxContext > 0)
            model->max_positions = maxContext;
        if (int n = o.number("tokens", -1); n > 0)
            model->tokensLimit = n;
        if (int n = o.number("chunked_prefill_size", -1); n > 0)
            model->SetChunkedPrefillSize(n);
        bool history =
            boolean(o.get("prefix_cache", o.get("cache_history", naive && !tp.empty() ? "true" : "false")));
        const bool historyConfigured = model->SetSaveHistoryChat(history && o.role != "decode");
        if (qwenDp && !historyConfigured)
            throw std::invalid_argument("History caching is not supported with Qwen4 attention DP2");
        if (o.values.contains("kv_admission_reserve") &&
            !model->SetKVAdmissionReserve(o.number("kv_admission_reserve", 0)))
            throw std::invalid_argument("Invalid KV admission reserve");
        int prefillBudget = o.number("prefill_batch_tokens", 0);
        if (dp > 1 && !o.values.contains("prefill_batch_tokens")) {
            int batch = o.number("max_batch", -1);
            int64_t total = int64_t(model->GetChunkedPrefillSize()) * (batch > 0 ? std::min(dp, batch) : dp);
            if (total < 1 || total > std::numeric_limits<int>::max())
                throw std::invalid_argument("Invalid DP prefill budget");
            prefillBudget = int(total);
        }
        if ((prefillBudget != 0 || o.values.contains("prefill_batch_tokens")) &&
            !model->SetPrefillBatching(
                prefillBudget, o.number("prefill_max_wait_ms", 0), o.number("prefill_batch_requests", 0),
                o.number("prefill_max_requests", 0), o.number("prefill_min_decode_requests", 0)))
            throw std::invalid_argument("Unsupported prefill batching configuration");
        if ((o.values.contains("prefill_dp_balance") || o.values.contains("prefill_chunked") ||
             o.values.contains("prefill_adaptive_requests") ||
             o.values.contains("prefill_chunk_max_wait_ms") || o.values.contains("prefill_fairness_ms")) &&
            !model->SetPrefillScheduling(
                boolean(o.get("prefill_dp_balance", "false")), o.number("prefill_adaptive_requests", 0),
                boolean(o.get("prefill_chunked", "false")), o.number("prefill_chunk_max_wait_ms", 0),
                o.number("prefill_fairness_ms", 0)))
            throw std::invalid_argument("Unsupported prefill scheduling configuration");
        std::string parseError;
        auto pd = json11::Json::parse(o.pd.dump(), parseError);
        if (o.role == "prefill")
            model->PlanPDPrefillMemory(model->GetPDPrefillLimits(pd));
        if (o.role != "prefill") {
            if (auto *bert = dynamic_cast<BertModel *>(model.get())) {
                encoder = std::make_unique<VectorEncoder>(o.model);
                // XLM-R position IDs begin at two in FillBertInputsBatch.
                int table = cfg.value("max_position_embeddings", bert->max_positions);
                vectorContext = std::min(model->max_positions, table - (type == "xlm-roberta" ? 2 : 0));
                auto tc = readJson(o.model + "/tokenizer_config.json");
                if (tc.contains("model_max_length") && tc["model_max_length"].is_number()) {
                    double limit = tc["model_max_length"].get<double>();
                    if (limit > 0 && limit < vectorContext)
                        vectorContext = static_cast<int>(limit);
                }
                if (vectorContext < 3)
                    throw std::invalid_argument("Invalid encoder position table");
            } else
                input = std::make_unique<ModelInput>(o.model, size_t(o.tokenizerCacheMiB) << 20);
        }
        model->AutoWarmup();
        if (o.role == "prefill" || o.role == "decode")
            model->ConfigurePD(pd);
        for (int i = 0; i < opt.workers; ++i)
            workers.emplace_back([this] { work(); });
        collector = std::thread([this] { collect(); });
    }
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        cv.notify_all();
        model->WakeResponseOutput();
        for (auto &t : workers)
            t.join();
        if (collector.joinable())
            collector.join();
        for (auto &a : active)
            model->AbortResponse(a->handle, a->generation);
        model->StopPD();
    }
    void work() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return stopping || !queue.empty(); });
                if (stopping)
                    return;
                task = std::move(queue.front());
                queue.pop_front();
            }
            task();
        }
    }
    void remove(const std::shared_ptr<Active> &a, bool abort) {
        if (abort)
            model->AbortResponse(a->handle, a->generation);
        std::lock_guard<std::mutex> lock(mu);
        active.erase(std::remove(active.begin(), active.end(), a), active.end());
        --admitted;
    }
    void collect() {
        uint64_t version = 0;
        for (;;) {
            std::vector<std::shared_ptr<Active>> requests;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return stopping || !active.empty(); });
                if (stopping)
                    return;
                requests = active;
            }
            std::vector<int> handles;
            std::vector<uint64_t> generations;
            std::vector<std::shared_ptr<Active>> live;
            for (auto &a : requests) {
                if (a->client->cancelled) {
                    remove(a, true);
                    continue;
                }
                if (a->abortRequested) {
                    a->output->fail("Generation cancelled");
                    remove(a, true);
                    continue;
                }
                handles.push_back(a->handle);
                generations.push_back(a->generation);
                live.push_back(a);
            }
            if (live.empty())
                continue;
            std::vector<int> tokens(live.size() * 64), records(live.size() * 7);
            int n =
                model->FetchResponses(handles.data(), generations.data(), int(live.size()), 64, tokens.data(),
                                      int(tokens.size()), records.data(), int(live.size()), 100, version);
            if (n < 0) {
                for (auto &a : live) {
                    a->output->fail("Inference engine unavailable");
                    remove(a, true);
                }
                continue;
            }
            for (int i = 0; i < n; ++i) {
                int *rec = &records[i * 7];
                auto &a = live.at(rec[0]);
                try {
                    if (rec[3] < -1) {
                        a->output->fail(rec[3] == -2 ? "Context limit exceeded" : "Generation failed");
                        remove(a, false);
                        continue;
                    }
                    bool stop = false;
                    if (a->hasStop && rec[2]) {
                        for (int j = 0; j < rec[2] && !stop; ++j) {
                            ++a->count;
                            stop = a->output->append(input->decode(tokens.at(rec[1] + j)), 1, rec[4]);
                        }
                    } else {
                        std::string piece;
                        for (int j = 0; j < rec[2]; ++j)
                            piece += input->decode(tokens.at(rec[1] + j));
                        a->count += rec[2];
                        stop = a->output->append(std::move(piece), rec[2], rec[4]);
                    }
                    if (stop || rec[3]) {
                        a->output->finish(!stop && a->count >= a->limit ? "length" : "stop");
                        remove(a, stop && !rec[3]);
                    }
                } catch (const std::exception &e) {
                    a->output->fail(e.what());
                    remove(a, true);
                }
            }
        }
    }
    void submit(Api api, const Json &body, const ClientPtr &client, bool countOnly = false) {
        if (!input || opt.role == "prefill")
            throw Error(422, "This endpoint requires a generation replica");
        auto r = parseRequest(api, body, opt, generation);
        std::string prompt = input->render(r.vars);
        if (client->session.size() > 512)
            throw Error(400, "Session ID is too long");
        auto ids = input->encode(prompt, client->session);
        auto media = prepareMedia(cfg, r.vars.at("messages"), ids, client, opt.get("media_host"));
        if (countOnly) {
            client->send({200, Json({{"input_tokens", ids.size()}}).dump()});
            return;
        }
        if (ids.empty() || ids.size() >= size_t(model->max_positions))
            throw Error(400, "Prompt too long: input exceeds the context window");
        auto a = std::make_shared<Active>();
        a->client = client;
        a->limit = r.maxTokens;
        a->hasStop = !r.stops.empty();
        a->conversation = body.value("conversation_id", r.id);
        auto pos = prompt.find_last_not_of(" \t\r\n");
        bool think = pos != std::string::npos && pos >= 6 && prompt.compare(pos - 6, 7, "<think>") == 0;
        a->output = std::make_unique<Output>(r, client, int(ids.size()), think);
        GenerationConfig cfg;
        cfg.input_token_length = int(ids.size());
        cfg.add_special_tokens = false;
        cfg.output_token_limit = r.maxTokens;
        cfg.output_token_least = r.minTokens;
        cfg.temperature = r.temperature > 0 ? r.temperature : 1;
        cfg.do_sample = r.temperature > 0;
        cfg.top_k =
            cfg.do_sample
                ? (r.topK > 0
                       ? r.topK
                       : std::max(1, this->cfg.value("vocab_size",
                                                     int(model->weight.tokenizer.tokenToStringDict.size()))))
                : 1;
        cfg.top_p = cfg.do_sample ? r.topP : 1;
        cfg.repeat_penalty = r.repetition;
        const auto &modelType = model->model_type;
        if ((modelType == "naive_n05_flash" || modelType == "naive_n05") &&
            r.vars.contains("tools") && !r.vars.at("tools").empty()) {
            std::map<std::string, std::vector<std::string>> parameters;
            for (const auto &tool : r.vars.at("tools")) {
                const auto &function = tool.at("function");
                auto &names = parameters[function.at("name").get<std::string>()];
                if (function.contains("parameters") && function.at("parameters").contains("properties")) {
                    for (const auto &property : function.at("parameters").at("properties").items())
                        names.push_back(property.key());
                }
            }
            bool single = body.contains("parallel_tool_calls") && body.at("parallel_tool_calls") == false;
            if (body.contains("tool_choice") && body.at("tool_choice").is_object())
                single |= body.at("tool_choice").value("disable_parallel_tool_use", false);
            try {
                cfg.tool_call_grammar = std::make_shared<MimoToolGrammar>(parameters, false, single);
            } catch (const std::invalid_argument &e) {
                throw Error(400, e.what());
            }
        }
        RequestMetadata meta;
        meta.sessionKey = client->session;

        if (client->cancelled)
            return;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (admitted >= opt.queue)
                throw Error(429, "Generation capacity exhausted");
            ++admitted;
        }
        try {
            a->handle = model->LaunchResponseTokens(ids, cfg, media.view(), meta);
            media.transfer();
            a->generation = model->GetResponseGeneration(a->handle);
            if (!a->generation)
                throw std::runtime_error("Generation submission failed");
            {
                std::lock_guard<std::mutex> lock(mu);
                a->output->openStream();
                active.push_back(a);
            }
            cv.notify_all();
            model->WakeResponseOutput();
        } catch (...) {
            if (a->generation)
                model->AbortResponse(a->handle, a->generation);
            std::lock_guard<std::mutex> lock(mu);
            --admitted;
            throw;
        }
    }
    Json vectorApi(const std::string &path, const Json &body) {
        auto *bert = dynamic_cast<BertModel *>(model.get());
        if (!bert || !encoder)
            throw Error(422, "This model does not provide embeddings or reranking");
        std::lock_guard<std::mutex> lock(embeddingMutex);
        const int maxLength = vectorContext;
        if (path == "/v1/embed") {
            auto tokens = encoder->encode(body.at("inputs").get<std::string>(), nullptr, maxLength);
            return bert->EmbeddingSentence(tokens, body.value("normalize", false));
        }
        if (path == "/v1/embeddings") {
            if (body.value("model", opt.name) != opt.name)
                throw Error(404, "Unknown embedding model");
            if (body.value("encoding_format", "float") != "float" || body.contains("dimensions"))
                throw Error(422, "Only full-length float embeddings are supported");
            auto inputs = body.at("input");
            if (inputs.is_string())
                inputs = Json::array({inputs});
            if (!inputs.is_array() || inputs.empty() || inputs.size() > 2048)
                throw Error(400, "Expected one to 2048 input strings");
            Json rows = Json::array();
            size_t used = 0;
            for (const auto &item : inputs) {
                auto tokens = encoder->encode(item.get<std::string>(), nullptr, maxLength);
                used += tokens.size();
                auto values = bert->EmbeddingSentence(tokens, body.value("normalize", true));
                rows.push_back(
                    {{"object", "embedding"}, {"index", rows.size()}, {"embedding", std::move(values)}});
            }
            return {{"object", "list"},
                    {"data", std::move(rows)},
                    {"model", opt.name},
                    {"usage", {{"prompt_tokens", used}, {"total_tokens", used}}}};
        }
        auto query = body.at("query").get<std::string>();
        auto texts = body.at("texts").get<std::vector<std::string>>();
        if (texts.size() > 4096)
            throw Error(400, "Too many documents to rerank");
        std::vector<std::vector<int>> pairs;
        for (const auto &t : texts)
            pairs.push_back(encoder->encode(query, &t, maxLength));
        Json rows = Json::array();
        if (!pairs.empty()) {
            auto scores = bert->ComputeScore(std::move(pairs));
            for (size_t i = 0; i < scores.size(); ++i) {
                Json row = {{"index", i}, {"score", scores[i]}};
                if (body.value("return_text", false))
                    row["text"] = texts[i];
                rows.push_back(std::move(row));
            }
            std::stable_sort(rows.begin(), rows.end(),
                             [](const Json &a, const Json &b) { return a.at("score") > b.at("score"); });
        }
        return rows;
    }
    void route(const std::string &method, const std::string &path, const std::string &data,
               const ClientPtr &client) {
        if (method == "GET" && (path == "/health" || path == "/healthz" || path == "/ready")) {
            client->send({200, R"({"status":"ok"})"});
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            client->send(
                {200,
                 Json({{"object", "list"},
                       {"data",
                        Json::array({{{"object", "model"}, {"id", opt.name}, {"owned_by", "fastllm"}}})}})
                     .dump()});
            return;
        }
        if (method == "GET" && path == "/v1/active_conversations") {
            if (!boolean(opt.get("dev_mode", "false")))
                throw Error(403, "Development mode is required");
            Json rows = Json::array();
            {
                std::lock_guard<std::mutex> lock(mu);
                for (const auto &a : active)
                    rows.push_back({{"conversation_id", a->conversation}, {"handle", a->handle}});
            }
            client->send({200, Json({{"active_conversations", rows}, {"count", rows.size()}}).dump()});
            return;
        }
        if (method != "POST")
            throw Error(404, "Unknown endpoint");
        Json j = Json::parse(data);
        if (!j.is_object())
            throw Error(400, "Expected a JSON object");
        // SDKs may serialize an unset optional field as null.
        for (auto it = j.begin(); it != j.end();) {
            if (it->is_null())
                it = j.erase(it);
            else
                ++it;
        }
        if (path == "/v1/chat/completions")
            submit(Api::Chat, j, client);
        else if (path == "/v1/messages")
            submit(Api::Messages, j, client);
        else if (path == "/v1/messages/count_tokens")
            submit(Api::Messages, j, client, true);
        else if (path == "/v1/responses" || path == "/v1/response")
            submit(Api::Responses, j, client);
        else if (path == "/v1/embed" || path == "/v1/embeddings" || path == "/v1/rerank")
            client->send({200, vectorApi(path, j).dump()});
        else if (path == "/v1/cancel") {
            if (!boolean(opt.get("dev_mode", "false")))
                throw Error(403, "Development mode is required");
            auto id = j.at("conversation_id").get<std::string>();
            std::lock_guard<std::mutex> lock(mu);
            for (auto &a : active)
                if (a->conversation == id) {
                    a->abortRequested = true;
                    model->WakeResponseOutput();
                    client->send(
                        {200, Json({{"message", "Conversation " + id + " cancelled successfully"}}).dump()});
                    return;
                }
            throw Error(404, "Unknown conversation");
        } else
            throw Error(404, "Unknown endpoint");
    }
};
Service::Service(const Options &o) : impl(new Impl(o)) {}
Service::~Service() = default;
void Service::handle(std::string method, std::string path, std::string body, ClientPtr client) {
    auto *s = impl.get();
    std::lock_guard<std::mutex> lock(s->mu);
    if (s->queue.size() >= size_t(s->opt.queue)) {
        client->send(requestError(path, 429, "Input queue is full"));
        return;
    }
    s->queue.emplace_back(
        [s, method = std::move(method), path = std::move(path), body = std::move(body), client] {
            if (client->cancelled)
                return;
            try {
                s->route(method, path, body, client);
            } catch (const Error &e) {
                client->send(requestError(path, e.status, e.what()));
            } catch (const Json::exception &e) {
                client->send(requestError(path, 400, e.what()));
            } catch (const std::exception &e) {
                client->send(requestError(path, 500, e.what()));
            }
        });
    s->cv.notify_all();
}
} // namespace serving
