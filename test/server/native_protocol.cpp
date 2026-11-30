#include "protocol.h"
#include <iostream>

using namespace serving;

static void expect(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

static Options options(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    return parseOptions(int(argv.size()), argv.data());
}

static void testDeploymentOptions() {
    auto config = Json::parse(R"({
        "version": 1, "model_id": "fixture", "api_key": "cluster-key",
        "prefill": [{"name": "p", "endpoint": "p:1", "command": ["ftllm", "server", "model"],
                     "max_requests_per_rank": 2, "max_new_tokens_per_rank": 3072,
                     "device_cache_bytes": 0, "cache_workers": 2}],
        "decode": [{"name": "d", "command": ["ftllm", "server", "model"]}]
    })");
    auto gateway = deploymentOptions(config, "gateway");
    expect(gateway.port == 8000 && gateway.key == "cluster-key", "PD gateway defaults");
    config["router"] = {{"port", 9000}, {"api_key", "legacy-key"}};
    gateway = deploymentOptions(config, "gateway");
    expect(gateway.port == 9000 && gateway.key == "cluster-key", "explicit port and primary gateway key");
    config.erase("api_key");
    expect(deploymentOptions(config, "gateway").key == "legacy-key", "legacy gateway key");
    auto &node = config["prefill"].at(0);
    auto prefill = deploymentOptions(config, "p").pd;
    auto decode = deploymentOptions(config, "d").pd;
    for (auto key : {"max_requests_per_rank", "max_new_tokens_per_rank", "device_cache_bytes", "cache_workers"})
        expect(prefill.at(key) == node.at(key) && !decode.contains(key), std::string("Prefill option ") + key);
    node["device_cache_bytes"] = int64_t{8} << 30;
    expect(deploymentOptions(config, "p").pd.at("device_cache_bytes") == node.at("device_cache_bytes"),
           "64-bit device cache budget");
    node.erase("cache_workers");
    expect(!deploymentOptions(config, "p").pd.contains("cache_workers"), "engine default for omitted option");
    node["cache_workers"] = 0;
    try {
        deploymentOptions(config, "p");
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid cache_workers accepted");
}

int main() {
    try {
        testDeploymentOptions();
        auto defaults = options({"fastllm-server", "model"});
        expect(defaults.tokenizerCacheMiB == 256 && defaults.requestTimeoutSeconds == 3600 &&
               defaults.queue == 256 && defaults.port == 8080, "standalone defaults");
        auto batch = options({"fastllm-server", "model", "--max_batch", "400"});
        expect(batch.queue == 400, "admission for large batches");
        auto pd = options({"fastllm-server", "model", "--pd", R"({"role":"decode","queue_depth":512})"});
        expect(pd.queue == 512 && pd.requestTimeoutSeconds == 10800, "PD defaults");
        expect(pdReplicaCapacity(Json::object()) == 64 &&
               pdReplicaCapacity(Json{{"max_inflight", 400}}) == 400, "PD replica capacity");
        auto overridden = options({"fastllm-server", "model", "--max_batch", "400", "--queue_limit", "20",
                                   "--request_timeout_seconds", "35", "--tokenizer-cache-mib", "0"});
        expect(overridden.queue == 20 && overridden.requestTimeoutSeconds == 35 &&
               overridden.tokenizerCacheMiB == 0, "explicit overrides");
        for (auto api : {Api::Chat, Api::Messages, Api::Responses}) {
            for (bool stream : {false, true}) {
                for (size_t width : {1, 2, 7, 64}) {
                    Options options;
                    options.name = "fixture";
                    Json body = {
                        {"stream", stream},
                        {"stop", "[STOP]"},
                        {"model", "fixture"},
                        {"tools",
                         Json::array(
                             {{{"type", "function"},
                               {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}}}}}}})}};
                    body[api == Api::Responses ? "input" : "messages"] =
                        Json::array({{{"role", "user"}, {"content", "Call lookup."}}});
                    auto request = parseRequest(api, body, options, Json::object());
                    auto client = std::make_shared<Client>();
                    std::string wire;
                    int finishes = 0;
                    client->send = [&](Reply reply) {
                        expect(reply.status == 200, "unexpected error");
                        wire += reply.data;
                        finishes += reply.final;
                    };
                    for (bool dsml : {false, true}) {
                        wire.clear();
                        finishes = 0;
                        Output output(request, client, 10, false);
                        std::string emitted = "<think>考虑</"
                                              "think>答🦊<tool_call>{\"name\":\"lookup\",\"arguments\":{"
                                              "\"id\":3}}</tool_call>[STOP]hidden";
                        if (dsml)
                            emitted =
                                R"(<think>考虑</think>答🦊<｜DSML｜ calls><｜DSML｜ invoke name="lookup"><｜DSML｜ parameter name="id" string="false">3</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>[STOP]hidden)";
                        bool stopped = false;
                        for (size_t i = 0; i < emitted.size() && !stopped; i += width)
                            stopped = output.append(emitted.substr(i, width), 1, 7);
                        expect(stopped, "stop marker was missed");
                        output.finish("stop");
                        expect(finishes == 1 && wire.find("hidden") == std::string::npos &&
                                   wire.find("[STOP]") == std::string::npos,
                               "bad termination");
                        expect(wire.find("lookup") != std::string::npos &&
                                   wire.find("🦊") != std::string::npos,
                               "tool or Unicode lost");
                        expect(wire.find("�") == std::string::npos, "invalid UTF-8 boundary");
                        if (api == Api::Messages) {
                            Json usage;
                            if (stream) {
                                auto first = wire.find("data: ");
                                expect(first != std::string::npos, "missing message_start");
                                auto start = Json::parse(wire.substr(first + 6, wire.find('\n', first) - first - 6));
                                usage = start.at("message").at("usage");
                                expect(usage.at("output_tokens") == 0, "message_start output count");
                            } else {
                                usage = Json::parse(wire).at("usage");
                            }
                            expect(usage.at("cache_read_input_tokens") == 7 && usage.at("input_tokens") == 3 &&
                                   usage.at("cache_creation_input_tokens") == 0, "incorrect prompt cache usage");
                        }
                        if (!stream) {
                            auto result = Json::parse(wire);
                            if (api == Api::Chat) {
                                auto choice = result.at("choices").at(0);
                                expect(choice.at("finish_reason") == "tool_calls" &&
                                           choice.at("message").at("reasoning_content") == "考虑",
                                       "chat tool result");
                                expect(choice.at("message").at("content") == "答🦊", "chat visible content");
                            } else if (api == Api::Messages)
                                expect(result.at("stop_reason") == "tool_use" &&
                                           result.at("content").size() == 3,
                                       "message blocks");
                            else
                                expect(result.at("output").size() == 3 &&
                                           result.at("output").back().at("type") == "function_call",
                                       "response items");
                        }
                    }
                }
            }
        }
        Options opt;
        opt.name = "fixture";
        Json msg = {{"role", "user"}, {"content", "Call lookup."}};
        Json call = {{"name", "lookup"}, {"arguments", Json::object()}};
        Json body = {{"messages", Json::array({msg})},
                     {"tools", Json::array({{{"type", "function"}, {"function", {{"name", "lookup"}}}}})}};
        auto req = parseRequest(Api::Chat, body, opt, Json::object());
        auto client = std::make_shared<Client>();
        Json result;
        client->send = [&](Reply reply) { result = Json::parse(reply.data); };
        Output output(req, client, 1, false);
        output.append("<tool_call>" + call.dump() + "</tool_call>", 1, 0);
        output.finish("stop");
        const auto &assistant = result.at("choices").at(0).at("message");
        expect(assistant.at("content").is_null() && assistant.at("tool_calls").size() == 1,
               "a tool-only message must preserve null content");
        body["messages"].push_back(assistant);
        auto history = parseRequest(Api::Chat, body, opt, Json::object());
        expect(history.vars.at("messages").back().at("content").is_null(), "tool history lost null content");
        std::cout << "48 protocol, stop, tool, reasoning and split UTF-8 combinations passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
