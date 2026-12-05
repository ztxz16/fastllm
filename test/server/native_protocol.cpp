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

static void testDeploymentPayloadLimit(Json config) {
    const char *limit = "max_payload_bytes";
    expect(!deploymentOptions(config, "p").pd.contains(limit) && !deploymentOptions(config, "d").pd.contains(limit),
           "omitted payload limit preserves the engine default");
    config["transport"][limit] = int64_t{1} << 40;
    config["prefill"].at(0)[limit] = 1 << 20;
    expect(deploymentOptions(config, "p").pd.value(limit, int64_t{0}) == (1 << 20),
           "prefill payload override");
    expect(deploymentOptions(config, "d").pd.value(limit, int64_t{0}) == (int64_t{1} << 40),
           "inherited decode payload limit");
    config["prefill"].at(0).erase(limit);
    config["decode"].at(0)[limit] = int64_t{6} << 30;
    expect(deploymentOptions(config, "p").pd.value(limit, int64_t{0}) == (int64_t{1} << 40),
           "inherited prefill payload limit");
    expect(deploymentOptions(config, "d").pd.value(limit, int64_t{0}) == (int64_t{6} << 30),
           "64-bit decode payload override");
    config["decode"].at(0)[limit] = nullptr;
    expect(!deploymentOptions(config, "d").pd.contains(limit), "null payload override uses the engine default");
    for (const auto &bad : Json::array({true, "1048576", 1048576.5, (1 << 20) - 1, (int64_t{1} << 40) + 1})) {
        config["transport"][limit] = bad;
        try {
            deploymentOptions(config, "p");
        } catch (const std::invalid_argument &error) {
            expect(std::string(error.what()).find(limit) != std::string::npos, "invalid payload limit diagnostic");
            continue;
        }
        throw std::runtime_error("invalid payload limit accepted");
    }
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
    testDeploymentPayloadLimit(config);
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

static void testLiveArguments() {
    Options options;
    options.name = "fixture";
    Json body = {
        {"stream", true},
        {"messages", Json::array({{{"role", "user"}, {"content", "Write."}}})},
        {"tools",
         Json::array(
             {{{"name", "Write"},
               {"input_schema",
                {{"type", "object"},
                 {"properties", {{"content", {{"type", "string"}}}, {"meta", {{"type", "object"}}}}}}}}})}};
    auto req = parseRequest(Api::Messages, body, options, Json::object());
    auto client = std::make_shared<Client>();
    std::string wire;
    client->send = [&](Reply reply) { wire += reply.data; };
    for (bool truncate : {false, true}) {
        wire.clear();
        Output out(req, client, 1, false);
        std::string raw, expected;
        out.append("<tool_call><function=Write><parameter=content>", 1, 0);
        for (int i = 0; i < 32; ++i) {
            const auto before = wire.size();
            auto part = std::string(132, 'a') + "🦊&amp;&amp;&amp;lt;\n";
            expected += std::string(132, 'a') + "🦊&&&lt;\n";
            for (char c : part)
                out.append(std::string(1, c), 1, 0);
            expect(wire.substr(before).find("aaaa") != std::string::npos,
                   "long string stopped producing argument data");
        }
        if (!truncate)
            out.append("</parameter><parameter=meta>{}</parameter><parameter=meta>{&quot;cmd&quot;:&quot;a &amp; "
                       "b&quot;}</parameter>"
                       "</function></tool_call>",
                       1, 0);
        out.finish(truncate ? "length" : "stop");
        for (size_t pos = 0; (pos = wire.find("data: ", pos)) != wire.npos;) {
            pos += 6;
            auto end = wire.find('\n', pos);
            auto event = Json::parse(wire.substr(pos, end - pos));
            pos = end;
            if (event.value("type", "") == "content_block_delta")
                raw += event.at("delta").at("partial_json").get<std::string>();
            if (event.value("type", "") == "message_delta")
                expect(event.at("delta").at("stop_reason") == (truncate ? "max_tokens" : "tool_use"),
                       "wrong stop reason for streamed tool");
        }
        if (!truncate)
            expect(Json::parse(raw) == Json{{"content", expected}, {"meta", {{"cmd", "a & b"}}}},
                   "long argument lost, double decoded, or reordered");
        else
            expect(Json::parse(raw, nullptr, false).is_discarded(), "truncated tool was presented as executable");
    }
}

static void testAnthropicSystem() {
    Options opt;
    const Json user = {{"role", "user"}, {"content", "question"}};
    const Json inlineSystem = {{"role", "system"}, {"content", "later"}};
    const Json history = Json::array({user, inlineSystem});
    Json body = {{"messages", history}};
    auto messages = [&] { return parseRequest(Api::Messages, body, opt, Json::object()).vars.at("messages"); };
    auto block = [](const std::string &text) { return Json{{"type", "text"}, {"text", text}}; };
    auto header = block("x-anthropic-billing-header: cc_version=fixture; cch=123");
    auto cached = block("first\nline");
    cached["cache_control"] = {{"type", "ephemeral"}};
    body["system"] = Json::array({header, cached, block(""), block(" second")});
    const auto multi = messages();
    body["system"] = "first\nline\n second";
    expect(multi == messages() && multi.size() == 3 && multi[0].at("content") == body["system"] &&
           multi[1] == user && multi[2] == inlineSystem, "Anthropic system block boundaries and inline order");
    for (const auto &empty : {Json(nullptr), Json(" \t"), Json::array(), Json::array({header, block("")})}) {
        body["system"] = empty;
        expect(messages() == history, "empty Anthropic system created a role");
    }
    const auto literal = header.at("text").get<std::string>() + "\nkeep this instruction";
    body["system"] = Json::array({block(literal)});
    expect(messages()[0].at("content") == literal, "multiline system instruction lost");
    body["system"] = header.at("text");
    expect(messages()[0].at("content") == body["system"], "literal system string lost");
    body["system"] = Json::array({header, cached});
    expect(parseRequest(Api::Chat, body, opt, Json::object()).vars.at("messages")[0].at("content") ==
           body["system"], "OpenAI system content changed");
    body["input"] = history;
    expect(parseRequest(Api::Responses, body, opt, Json::object()).vars.at("messages")[0].at("content") ==
           body["system"], "Responses system content changed");
    body["system"] = Json::array({cached, {{"type", "image_url"}, {"image_url", {{"url", "fixture.png"}}}}});
    expect(messages()[0].at("content") == body["system"], "multimodal system blocks lost");
}

int main() {
    try {
        testDeploymentOptions();
        testLiveArguments();
        testAnthropicSystem();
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
                    body["tools"][0]["function"]["parameters"]["properties"] = Json::parse(R"({
                        "flag":{"type":"boolean"}, "enabled":{"type":["boolean","null"]},
                        "bad":{"type":"boolean"}, "source":{"type":"string"}, "count":{"type":"integer"},
                        "ambiguous":{"type":["boolean","string"]}
                    })");
                    auto request = parseRequest(api, body, options, Json::object());
                    auto client = std::make_shared<Client>();
                    std::string wire;
                    int finishes = 0;
                    client->send = [&](Reply reply) {
                        expect(reply.status == 200, "unexpected error");
                        wire += reply.data;
                        finishes += reply.final;
                    };
                    const std::string xmlValue = "a &amp;&amp; b 2>&amp;1; &apos;&quot;&lt;T&gt; &#38; &#x1F98A; &ne; "
                                                 "&amp;amp; &notReady &unknown; &#0; &#xD800;";
                    const std::string decoded = "a && b 2>&1; '\"<T> & 🦊 ≠ &amp; &notReady &unknown; &#0; &#xD800;";
                    for (const std::string format : {"json", "dsml", "xml"}) {
                        wire.clear();
                        finishes = 0;
                        Output output(request, client, 10, false);
                        Json expected = {{"value", format == "xml" ? decoded : xmlValue + "<function=literal>"}};
                        std::string generatedCall;
                        if (format == "xml") {
                            expected.update(Json{{"flag", false}, {"enabled", true}, {"bad", "maybe"},
                                                 {"source", "False"}, {"count", 3}, {"ambiguous", "False"}});
                            generatedCall = "<tool_call><function=lookup><parameter=value>" + xmlValue +
                                            "</parameter><parameter=flag>False</parameter>"
                                            "<parameter=enabled> \nTrUe\t</parameter><parameter=bad>maybe</parameter>"
                                            "<parameter=source>False</parameter><parameter=count>3</parameter>"
                                            "<parameter=ambiguous>False</parameter>"
                                            "</function></tool_call>";
                        } else if (format == "dsml")
                            generatedCall = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter "
                                            "name=\"value\" string=\"true\">" + expected.at("value").get<std::string>() +
                                            "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
                        else
                            generatedCall = "<tool_call>" + Json{{"name", "lookup"}, {"arguments", expected}}.dump() +
                                            "</tool_call>";
                        std::string emitted = "<think>考虑</think>答🦊" + generatedCall + "[STOP]hidden";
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
                        if (stream) {
                            // Reassemble argument deltas, which may span multiple SSE events.
                            std::string arguments;
                            for (size_t pos = 0; (pos = wire.find("data: ", pos)) != wire.npos;) {
                                pos += 6;
                                const auto end = wire.find('\n', pos);
                                auto event = Json::parse(wire.substr(pos, end - pos), nullptr, false);
                                pos = end;
                                if (event.is_discarded())
                                    continue;
                                if (api == Api::Chat && !event.at("choices").empty()) {
                                    const auto &delta = event.at("choices").front().at("delta");
                                    if (delta.contains("tool_calls"))
                                        arguments += delta.at("tool_calls").front().at("function").value("arguments", "");
                                } else if (api == Api::Messages && event.value("type", "") == "content_block_delta")
                                    arguments += event.at("delta").value("partial_json", "");
                                else if (api == Api::Responses && event.value("type", "") == "response.function_call_arguments.delta")
                                    arguments += event.at("delta").get<std::string>();
                            }
                            expect(Json::parse(arguments) == expected, format + " streamed tool arguments");
                        } else {
                            auto result = Json::parse(wire);
                            auto args = api == Api::Messages ? result.at("content").back().at("input") :
                                Json::parse((api == Api::Chat ? result.at("choices").front().at("message").at("tool_calls").front().at("function") :
                                             result.at("output").back()).at("arguments").get<std::string>());
                            expect(args == expected, format + " tool arguments");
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
        Json adaptive = {{"messages", Json::array({msg})}, {"thinking", {{"type", "adaptive"}}},
                         {"output_config", {{"effort", "high"}}}};
        const auto promptVars = parseRequest(Api::Messages, adaptive, opt, Json::object()).vars;
        expect(promptVars.at("reasoning_effort") == "high" && promptVars.at("enable_thinking") == true,
               "Anthropic output_config.effort must reach the generation template");
        adaptive.erase("output_config");
        expect(!parseRequest(Api::Messages, adaptive, opt, Json::object()).vars.contains("reasoning_effort"),
               "omitted effort must preserve the model default");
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
        std::cout << "72 protocol, stop, tool, reasoning and split UTF-8 combinations passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
