#include "shared.h"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace serving {
Reply requestError(const std::string &path, int status, const std::string &reason) {
    bool messages = path == "/v1/messages";
    std::string type = "invalid_request_error";
    if (status == 401)
        type = "authentication_error";
    else if (status == 404)
        type = "not_found_error";
    else if (status == 429)
        type = "rate_limit_error";
    else if (status >= 500)
        type = messages ? "api_error" : "server_error";
    Json value = {{"error", {{"type", type}, {"message", reason}}}};
    if (messages)
        value["type"] = "error";
    else
        value["error"]["code"] = status;
    return {status, value.dump()};
}
std::string readFile(const std::string &file) {
    std::ifstream in(file, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open " + file);
    std::ostringstream buf;
    buf << in.rdbuf();
    return buf.str();
}
Json readJson(const std::string &file) {
    return Json::parse(readFile(file));
}
std::string Options::get(const std::string &key, std::string fallback) const {
    return values.value(key, fallback);
}
int Options::number(const std::string &key, int fallback) const {
    auto s = get(key);
    if (s.empty())
        return fallback;
    size_t end = 0;
    int value = std::stoi(s, &end);
    if (end != s.size())
        throw std::invalid_argument("Invalid --" + key);
    return value;
}
bool boolean(const std::string &s) {
    if (s == "1" || s == "on" || s == "true")
        return true;
    if (s == "0" || s == "off" || s == "false")
        return false;
    throw std::invalid_argument("Invalid boolean: " + s);
}
int pdReplicaCapacity(const Json &replica) {
    auto cap = replica.value("max_inflight", Json(64));
    if (!cap.is_number_integer() || cap < 1 || cap > Options::maxQueue)
        throw std::invalid_argument("Invalid Decode max_inflight");
    return cap.get<int>();
}
Options deploymentOptions(const Json &config, const std::string &node) {
    if (config.at("version") != 1 || config.value("model_id", "").empty())
        throw std::invalid_argument("Invalid PD deployment version or model_id");
    auto producers = config.at("prefill"), decoders = config.at("decode");
    if (!producers.is_array() || producers.empty() || !decoders.is_array() || decoders.empty())
        throw std::invalid_argument("PD deployment requires P and D nodes");
    Json peers = Json::array();
    std::set<std::string> names{"gateway"};
    for (const auto &p : producers)
        peers.push_back(p.at("endpoint"));
    for (const auto &nodes : {producers, decoders})
        for (const auto &n : nodes)
            if (!names.insert(n.at("name")).second)
                throw std::invalid_argument("Duplicate PD node name");
    auto router = config.value("router", Json::object());
    auto timeout = router.value("request_timeout_seconds", Json(Options::pdRequestTimeoutSeconds));
    if (!timeout.is_number_integer() || timeout < 1 || timeout > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid router.request_timeout_seconds");
    if (node == "gateway") {
        Options o;
        o.role = "gateway";
        o.replicas = decoders;
        o.requestTimeoutSeconds = timeout.get<int>();
        o.host = router.value("host", o.host);
        int port = router.value("port", 8000);
        if (port < 1 || port > 65535)
            throw std::invalid_argument("Invalid gateway port");
        o.port = port;
        o.key = config.value("api_key", "");
        if (o.key.empty())
            o.key = router.value("api_key", "");
        return o;
    }
    auto transport = config.value("transport", Json::object());
    for (const std::string role : {"prefill", "decode"})
        for (const auto &n : config.at(role)) {
            if (n.at("name") != node)
                continue;
            Json pd = {{"role", role},
                       {"model_id", config.at("model_id")},
                       {"transport", transport.value("type", "tcp")}};
            for (auto k : {"rdma_devices", "max_inflight_bytes", "transfer_workers"}) {
                if (n.contains(k))
                    pd[k] = n.at(k);
                else if (transport.contains(k))
                    pd[k] = transport.at(k);
            }
            const auto payloadLimit = n.value("max_payload_bytes", transport.value("max_payload_bytes", Json(nullptr)));
            if (!payloadLimit.is_null()) {
                if (!payloadLimit.is_number_integer() || payloadLimit < (1 << 20) || payloadLimit > (int64_t{1} << 40))
                    throw std::invalid_argument("max_payload_bytes must be an integer in [1 MiB, 1 TiB]");
                pd["max_payload_bytes"] = payloadLimit;
            }
            if (role == "decode") {
                pd["prefill"] = n.value("prefill", peers);
                pd["queue_depth"] = pdReplicaCapacity(n);
                for (const auto &peer : pd["prefill"])
                    if (std::find(peers.begin(), peers.end(), peer) == peers.end())
                        throw std::invalid_argument("Unknown prefill endpoint");
            } else {
                pd["listen"] = n.value("listen", n.at("endpoint").get<std::string>());
                int64_t depth = 0;
                for (const auto &d : decoders) {
                    auto targets = d.value("prefill", peers);
                    if (std::find(targets.begin(), targets.end(), n.at("endpoint")) != targets.end())
                        depth += pdReplicaCapacity(d);
                }
                if (depth > std::numeric_limits<int>::max())
                    throw std::invalid_argument("PD queue_depth exceeds supported range");
                pd["queue_depth"] = std::max(1, int(depth));
                for (auto k : {"chunk_tokens", "chunk_requests", "batch_tokens", "batch_requests",
                               "cache_bytes", "cache_kv_bytes", "cache_swa_bytes", "cache_pinned_bytes"})
                    if (n.contains(k))
                        pd[k] = n.at(k);
                auto copyLimit = [&](const char *key, int64_t low, int64_t high) {
                    auto it = n.find(key);
                    if (it == n.end())
                        return;
                    if (!it->is_number_integer() || *it < low || *it > high)
                        throw std::invalid_argument(std::string("Invalid prefill.") + key);
                    pd[key] = *it;
                };
                for (auto k : {"max_requests_per_rank", "max_new_tokens_per_rank", "max_workspace_mib_per_rank"})
                    copyLimit(k, 1, std::numeric_limits<int>::max());
                copyLimit("device_cache_bytes", 0, int64_t{1} << 40);
                copyLimit("cache_workers", 1, 64);
            }
            auto args = n.at("command").get<std::vector<std::string>>();
            if (args.size() < 3 || (args[1] != "serve" && args[1] != "server"))
                throw std::invalid_argument("Expected an ftllm server command");
            for (auto &a : args)
                if (a == "--pd" || a == "--pd_config" || a == "--deployment")
                    throw std::invalid_argument("PD deployment owns backend routing");
            auto env = n.value("env", Json::object());
            for (auto &[k, v] : env.items())
                if (setenv(k.c_str(), v.get<std::string>().c_str(), 1) != 0)
                    throw std::runtime_error("Cannot set node environment");
            args.push_back("--pd");
            args.push_back(pd.dump());
            std::vector<char *> argv;
            for (auto &a : args)
                argv.push_back(a.data());
            auto opt = parseOptions(int(argv.size()), argv.data());
            if (router.contains("request_timeout_seconds"))
                opt.requestTimeoutSeconds = timeout.get<int>();
            return opt;
        }
    throw std::invalid_argument("Unknown deployment node: " + node);
}
Options parseOptions(int argc, char **argv) {
    Options opt;
    if (argc == 5 && std::string(argv[1]) == "--deployment" && std::string(argv[3]) == "--node")
        return deploymentOptions(readJson(argv[2]), argv[4]);
    const std::set<std::string> known = {"path",
                                         "model",
                                         "model_name",
                                         "host",
                                         "port",
                                         "tp",
                                         "ep",
                                         "device",
                                         "moe_device",
                                         "dtype",
                                         "atype",
                                         "moe_dtype",
                                         "low",
                                         "kv_admission_reserve",
                                         "prefill_dp_balance",
                                         "prefill_adaptive_requests",
                                         "prefill_chunked",
                                         "prefill_chunk_max_wait_ms",
                                         "prefill_fairness_ms",
                                         "prefill_min_decode_requests",
                                         "indexer_dtype",
                                         "indexer_compute_dtype",
                                         "indexer_tp_storage",
                                         "moe_atype",
                                         "kv_cache_dtype",
                                         "threads",
                                         "max_batch",
                                         "max_context_length",
                                         "tokens",
                                         "chunked_prefill_size",
                                         "cuda_embedding",
                                         "page_size",
                                         "cuda_shared_expert",
                                         "cuda_graph",
                                         "cache_history",
                                         "prefix_cache",
                                         "enable_thinking",
                                         "draft",
                                         "draft_tokens",
                                         "dspark",
                                         "dspark_tp_size",
                                         "dspark_dp_size",
                                         "speculative_dspark_confidence_threshold",
                                         "attn_dp_size",
                                         "ngram_device",
                                         "fast_prefill",
                                         "no_fast_prefill",
                                         "temperature",
                                         "top_k",
                                         "top_p",
                                         "repeat_penalty",
                                         "gpu_mem_ratio",
                                         "pd",
                                         "pd_config",
                                         "role",
                                         "replicas",
                                         "api_key",
                                         "api_threads",
                                         "queue_limit",
                                         "tokenizer_cache_mib",
                                         "prefill_batch_tokens",
                                         "prefill_batch_requests",
                                         "prefill_max_requests",
                                         "prefill_max_wait_ms",
                                         "dev_mode",
                                         "request_timeout_seconds",
                                         "media_host"};
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (i == 1 && (arg == "server" || arg == "serve"))
            continue;
        if (arg == "-l")
            arg = "--low";
        if (arg == "-t")
            arg = "--threads";
        if (arg == "-p")
            arg = "--path";
        if (arg == "--repetition_penalty")
            arg = "--repeat_penalty";
        if (arg.rfind("--", 0) != 0) {
            if (!opt.model.empty())
                throw std::invalid_argument("Unexpected positional argument: " + arg);
            opt.model = arg;
            continue;
        }
        auto eq = arg.find('=');
        auto key = arg.substr(2, eq == std::string::npos ? eq : eq - 2);
        std::replace(key.begin(), key.end(), '-', '_');
        if (!known.count(key))
            throw std::invalid_argument("Unknown option: " + arg);
        std::string value;
        if (eq != std::string::npos)
            value = arg.substr(eq + 1);
        else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
            value = argv[++i];
        else if (key == "low" || key == "fast_prefill" || key == "no_fast_prefill" ||
                 key == "cuda_embedding" || key == "cuda_graph" || key == "dev_mode")
            value = "true";
        else
            throw std::invalid_argument("Missing value for " + arg);
        opt.values[key] = value;
    }
    opt.model = opt.get("path", opt.get("model", opt.model));
    while (opt.model.size() > 1 && opt.model.back() == '/')
        opt.model.pop_back();
    opt.name = opt.get("model_name", opt.model);
    opt.host = opt.get("host", opt.host);
    int port = opt.number("port", opt.port);
    if (port < 1 || port > 65535)
        throw std::invalid_argument("Invalid --port");
    opt.port = static_cast<unsigned short>(port);
    opt.key = opt.get("api_key");
    if (opt.values.contains("enable_thinking"))
        opt.thinking = boolean(opt.get("enable_thinking"));
    opt.workers = opt.number("api_threads", opt.workers);
    opt.tokenizerCacheMiB = opt.number("tokenizer_cache_mib", opt.tokenizerCacheMiB);
    if (opt.tokenizerCacheMiB < 0 || size_t(opt.tokenizerCacheMiB) > (std::numeric_limits<size_t>::max() >> 20))
        throw std::invalid_argument("Invalid --tokenizer_cache_mib");
    if (opt.values.contains("pd"))
        opt.pd = Json::parse(opt.get("pd"));
    if (opt.values.contains("pd_config") && !opt.pd.is_null())
        throw std::invalid_argument("Specify one PD configuration");
    if (opt.values.contains("pd_config"))
        opt.pd = readJson(opt.get("pd_config"));
    opt.role = opt.get("role", opt.pd.is_object() ? opt.pd.value("role", "standalone") : "standalone");
    if (opt.role == "gateway") {
        opt.replicas = readJson(opt.get("replicas"));
    } else if (opt.role == "prefill" || opt.role == "decode") {
        if (!opt.pd.is_object() || opt.pd.value("role", "") != opt.role)
            throw std::invalid_argument("PD role must match --pd_config");
    } else if (opt.role != "standalone")
        throw std::invalid_argument("Unknown role: " + opt.role);
    int capacity = opt.number("max_batch", 0);
    if (opt.role == "decode")
        capacity = std::max(capacity, opt.pd.value("queue_depth", 0));
    opt.queue = opt.number("queue_limit", std::clamp(capacity, opt.queue, Options::maxQueue));
    if (opt.workers < 1 || opt.workers > 256 || opt.queue < 1 || opt.queue > Options::maxQueue)
        throw std::invalid_argument("Invalid worker or queue limit");
    opt.requestTimeoutSeconds = opt.number("request_timeout_seconds",
        opt.role == "standalone" ? opt.requestTimeoutSeconds : Options::pdRequestTimeoutSeconds);
    if (opt.requestTimeoutSeconds < 1)
        throw std::invalid_argument("Invalid --request_timeout_seconds");
    if (opt.role != "gateway" && opt.model.empty())
        throw std::invalid_argument("Supply the model checkpoint path");
    return opt;
}
} // namespace serving
