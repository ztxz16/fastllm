#include "protocol.h"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <unicode/utf8.h>

namespace serving {
namespace {
std::string id() {
    static std::atomic<unsigned long long> next{0};
    static const auto epoch = std::chrono::system_clock::now().time_since_epoch().count();
    return std::to_string(epoch) + "-" + std::to_string(++next);
}
Json contentParts(const Json &parts) {
    if (parts.is_string() || parts.is_null())
        return parts;
    if (!parts.is_array())
        throw Error(400, "Expected a content string or content blocks");
    Json out = Json::array();
    for (auto p : parts) {
        const auto type = p.at("type").get<std::string>();
        if (type == "input_text" || type == "output_text" || type == "text") {
            p["type"] = "text";
            p.at("text").get_ref<const std::string &>();
        } else if (type == "input_image") {
            p = {{"type", "image_url"}, {"image_url", {{"url", p.at("image_url")}}}};
        } else if (type == "image" && p.contains("source")) {
            auto s = p.at("source");
            std::string url = s.value("type", "") == "base64"
                                  ? "data:" + s.at("media_type").get<std::string>() + ";base64," +
                                        s.at("data").get<std::string>()
                                  : s.at("url").get<std::string>();
            p = {{"type", "image_url"}, {"image_url", {{"url", url}}}};
        } else if (type != "image_url")
            throw Error(422, "Unsupported content block: " + type);
        out.push_back(std::move(p));
    }
    return out;
}
Json anthropicSystem(Json parts) {
    if (!parts.is_array()) {
        if (parts.is_string() &&
            parts.get_ref<const std::string &>().find_first_not_of(" \t\r\n\f\v") == std::string::npos)
            return nullptr;
        return parts;
    }
    std::string system;
    for (const auto &part : parts) {
        if (part.at("type") != "text")
            return parts; // Preserve the existing multimodal extension.
        const auto &text = part.at("text").get_ref<const std::string &>();
        // Claude Code sends per-request billing metadata as a separate text block.
        if (text.empty() || (text.rfind("x-anthropic-billing-header:", 0) == 0 &&
                             text.find_first_of("\r\n") == std::string::npos))
            continue;
        if (!system.empty())
            system += '\n';
        system += text;
    }
    return system.empty() ? Json(nullptr) : Json(std::move(system));
}
size_t utf8End(const std::string &s) {
    if (s.empty())
        return 0;
    size_t i = s.size() - 1;
    while (i && (uint8_t(s[i]) & 0xc0) == 0x80)
        --i;
    unsigned c = uint8_t(s[i]);
    size_t width = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
    return i + width > s.size() ? i : s.size();
}

// Tool parameters contain source code. Require the entire reference, including
// its semicolon, so a raw address expression such as &notReady stays literal.
std::string decodeXmlParameter(std::string_view value) {
    static constexpr std::pair<std::string_view, std::string_view> names[] = {
#include "utils/html_entities.inc"
    };
    std::string out;
    size_t copied = 0;
    for (auto amp = value.find('&'); amp != value.npos; amp = value.find('&', amp + 1)) {
        auto end = value.find_first_of("&;", amp + 1);
        if (end == value.npos)
            break;
        if (value[end] != ';' || end == amp + 1)
            continue;
        const auto entity = value.substr(amp + 1, end - amp);
        if (entity.front() == '#') {
            const bool hex = entity.size() > 2 && (entity[1] == 'x' || entity[1] == 'X');
            const auto first = entity.data() + (hex ? 2 : 1);
            const auto last = entity.data() + entity.size() - 1;
            uint32_t code = 0;
            const auto parsed = std::from_chars(first, last, code, hex ? 16 : 10);
            if (parsed.ec != std::errc() || parsed.ptr != last || code == 0 ||
                code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
                continue;
            uint8_t bytes[4];
            int length = 0;
            U8_APPEND_UNSAFE(bytes, length, code);
            out.append(value.substr(copied, amp - copied));
            out.append(reinterpret_cast<const char *>(bytes), length);
        } else {
            const auto it = std::lower_bound(std::begin(names), std::end(names), entity,
                                             [](const auto &entry, auto key) { return entry.first < key; });
            if (it == std::end(names) || it->first != entity)
                continue;
            out.append(value.substr(copied, amp - copied));
            out.append(it->second);
        }
        copied = end + 1;
        amp = end;
    }
    out.append(value.substr(copied));
    return out;
}
} // namespace
Request parseRequest(Api api, const Json &j, const Options &opt, const Json &defaults) {
    Request r{};
    r.api = api;
    r.model = j.value("model", opt.name);
    if (r.model != opt.name)
        throw Error(404, "Unknown model: " + r.model);
    if (j.value("n", 1) != 1 || j.value("logprobs", false) ||
        (j.contains("previous_response_id") && !j["previous_response_id"].is_null()) ||
        (api == Api::Responses &&
         j.value("text", Json::object()).value("format", Json::object()).value("type", "text") != "text") ||
        (j.contains("response_format") && j["response_format"].value("type", "text") != "text"))
        throw Error(422, "Unsupported generation option");
    r.id = (api == Api::Chat ? "chatcmpl-" : api == Api::Messages ? "msg_" : "resp_") + id();
    r.stream = j.value("stream", false);
    r.includeUsage = j.value("stream_options", Json::object()).value("include_usage", false);
    r.maxTokens = j.value("max_completion_tokens", j.value("max_tokens", j.value("max_output_tokens", 1024)));
    r.minTokens = j.contains("min_tokens") && !j.at("min_tokens").is_null() ? j.at("min_tokens").get<int>() : 0;
    r.topK = j.value("top_k", defaults.value("top_k", 50));
    r.topP = j.value("top_p", defaults.value("top_p", 1.0));
    r.temperature = j.value("temperature", defaults.value("temperature", 1.0));
    r.repetition = j.value("repetition_penalty", defaults.value("repetition_penalty", 1.0));
    if (r.maxTokens < 1 || r.minTokens < 0 || r.minTokens > r.maxTokens || r.topP < 0 || r.topP > 1 || r.temperature < 0 || r.repetition <= 0)
        throw Error(400, "Invalid generation parameters");
    auto stops = j.value("stop", j.value("stop_sequences", Json()));
    if (stops.is_string())
        stops = Json::array({stops});
    if (!stops.is_null())
        r.stops = stops.get<std::vector<std::string>>();
    for (auto &stop : r.stops)
        if (stop.empty())
            throw Error(400, "Empty stop string");
    Json msgs = Json::array();
    if (j.contains("system")) {
        auto system = contentParts(j.at("system"));
        if (api == Api::Messages)
            system = anthropicSystem(std::move(system));
        if (api != Api::Messages || !system.is_null())
            msgs.push_back({{"role", "system"}, {"content", std::move(system)}});
    }
    if (j.contains("instructions"))
        msgs.push_back({{"role", "system"}, {"content", j.at("instructions")}});
    auto input = api == Api::Responses ? j.at("input") : j.at("messages");
    if (api == Api::Responses && input.is_string())
        input = Json::array({{{"role", "user"}, {"content", input}}});
    if (!input.is_array() || input.empty())
        throw Error(400, "Expected at least one message");
    for (auto m : input) {
        if (m.value("type", "") == "function_call_output") {
            msgs.push_back(
                {{"role", "tool"}, {"tool_call_id", m.at("call_id")}, {"content", m.at("output")}});
            continue;
        }
        if (m.value("type", "") == "function_call") {
            auto args = m.at("arguments");
            if (args.is_string())
                args = Json::parse(args.get<std::string>());
            msgs.push_back({{"role", "assistant"},
                            {"content", ""},
                            {"tool_calls",
                             Json::array({{{"id", m.at("call_id")},
                                           {"type", "function"},
                                           {"function", {{"name", m.at("name")}, {"arguments", args}}}}})}});
            continue;
        }
        auto role = m.at("role").get<std::string>();
        if (api == Api::Messages && m.contains("content") && m["content"].is_array()) {
            Json parts = Json::array(), calls = Json::array();
            std::string reasoning;
            auto flush = [&] {
                if (parts.empty() && calls.empty() && reasoning.empty())
                    return;
                Json converted = {{"role", role}, {"content", contentParts(parts)}};
                if (!calls.empty())
                    converted["tool_calls"] = calls;
                if (!reasoning.empty())
                    converted["reasoning_content"] = reasoning;
                msgs.push_back(std::move(converted));
                parts = Json::array();
                calls = Json::array();
                reasoning.clear();
            };
            for (const auto &p : m["content"]) {
                const auto type = p.at("type").get<std::string>();
                if (type == "tool_result") {
                    flush();
                    msgs.push_back({{"role", "tool"},
                                    {"tool_call_id", p.at("tool_use_id")},
                                    {"content", contentParts(p.at("content"))}});
                } else if (type == "tool_use") {
                    calls.push_back({{"id", p.at("id")},
                                     {"type", "function"},
                                     {"function", {{"name", p.at("name")}, {"arguments", p.at("input")}}}});
                } else if (type == "thinking")
                    reasoning += p.at("thinking").get<std::string>();
                else
                    parts.push_back(p);
            }
            flush();
            continue;
        }
        if (role == "developer")
            m["role"] = "system";
        else if (role != "user" && role != "assistant" && role != "tool" && role != "system")
            throw Error(400, "Unknown message role");
        if (m.contains("content"))
            m["content"] = contentParts(m.at("content"));
        else if (!m.contains("tool_calls"))
            throw Error(400, "Missing message content");
        if (m.contains("tool_calls"))
            for (auto &call : m["tool_calls"]) {
                auto &args = call.at("function").at("arguments");
                if (args.is_string())
                    args = Json::parse(args.get<std::string>());
            }
        msgs.push_back(std::move(m));
    }
    r.vars = j.value("chat_template_kwargs", Json::object());
    if (!r.vars.is_object())
        throw Error(400, "Invalid chat_template_kwargs");
    r.vars["messages"] = std::move(msgs);
    r.vars["add_generation_prompt"] = true;
    if (!r.vars.contains("enable_thinking"))
        r.vars["enable_thinking"] = j.value("enable_thinking", opt.thinking);
    if (j.contains("thinking"))
        r.vars["enable_thinking"] = j.at("thinking").value("type", "enabled") != "disabled";
    if (j.contains("reasoning_effort"))
        r.vars["reasoning_effort"] = j.at("reasoning_effort");
    if (api == Api::Messages && j.contains("output_config") && !j.at("output_config").is_null()) {
        const auto &config = j.at("output_config");
        if (!config.is_object())
            throw Error(400, "output_config must be an object");
        if (config.contains("effort") && !config.at("effort").is_null()) {
            if (!config.at("effort").is_string())
                throw Error(400, "output_config.effort must be a string");
            r.vars["reasoning_effort"] = config.at("effort");
        }
    }
    auto choice = j.value("tool_choice", Json("auto"));
    if (choice.is_object() && choice.value("type", "") == "auto")
        choice = "auto";
    if (choice.is_object() && choice.value("type", "") == "none")
        choice = "none";
    if (choice != "auto" && choice != "none")
        throw Error(422, "This model adapter supports automatic or disabled tool selection");
    if (j.contains("tools") && choice != "none") {
        auto tools = j.at("tools");
        for (auto &t : tools) {
            if (t.contains("function"))
                continue;
            Json f = {{"name", t.at("name")},
                      {"parameters", t.value("input_schema", t.value("parameters", Json::object()))}};
            if (t.contains("description"))
                f["description"] = t.at("description");
            t = {{"type", "function"}, {"function", std::move(f)}};
        }
        r.vars["tools"] = tools;
    }
    return r;
}

Output::Output(Request r, ClientPtr c, int n, bool think)
    : req(std::move(r)), client(std::move(c)), prompt(n), reasoning(think),
      created(std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())) {}
void Output::openStream() {
    if (req.stream)
        client->send({200, {}, true, false});
}
void Output::event(const std::string &name, Json obj) {
    if (!req.stream)
        return;
    if (!name.empty()) {
        obj["type"] = name;
        if (req.api == Api::Responses)
            obj["sequence_number"] = sequence++;
        batch += "event: " + name + "\n";
    }
    batch += "data: " + obj.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
}
Json Output::envelope(const std::string &status) const {
    if (req.api == Api::Chat)
        return {{"id", req.id},
                {"model", req.model},
                {"created", created},
                {"object", req.stream ? "chat.completion.chunk" : "chat.completion"}};
    if (req.api == Api::Messages)
        return {{"id", req.id},
                {"model", req.model},
                {"type", "message"},
                {"role", "assistant"},
                {"content", items},
                {"stop_reason", nullptr},
                {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", prompt - cached}, {"cache_read_input_tokens", cached},
                           {"cache_creation_input_tokens", 0}, {"output_tokens", generated}}}};
    return {{"id", req.id},
            {"model", req.model},
            {"object", "response"},
            {"created_at", created},
            {"status", status},
            {"output", items},
            {"usage",
             {{"input_tokens", prompt}, {"output_tokens", generated}, {"total_tokens", prompt + generated}}}};
}
void Output::start() {
    if (started)
        return;
    started = true;
    if (req.api == Api::Chat) {
        auto obj = envelope("");
        obj["choices"] =
            Json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}});
        event("", obj);
    } else if (req.api == Api::Messages) {
        auto message = envelope("");
        message["usage"]["output_tokens"] = 0;
        event("message_start", {{"message", std::move(message)}});
    } else {
        event("response.created", {{"response", envelope("in_progress")}});
        event("response.in_progress", {{"response", envelope("in_progress")}});
    }
}
void Output::openBlock(const std::string &type) {
    if (kind == type)
        return;
    closeBlock();
    kind = type;
    ++block;
    if (req.api == Api::Chat)
        return;
    if (req.api == Api::Messages) {
        Json part = type == "text" ? Json{{"type", "text"}, {"text", ""}}
                                   : Json{{"type", "thinking"}, {"thinking", ""}};
        items.push_back(part);
        event("content_block_start", {{"index", block}, {"content_block", part}});
        return;
    }
    Json item;
    const std::string itemId = req.id + "_" + std::to_string(block);
    if (type == "text")
        item = {{"id", itemId},
                {"type", "message"},
                {"role", "assistant"},
                {"status", "in_progress"},
                {"content", Json::array()}};
    else
        item = {{"id", itemId}, {"type", "reasoning"}, {"summary", Json::array()}};
    items.push_back(item);
    event("response.output_item.added", {{"output_index", block}, {"item", item}});
    Json part = type == "text" ? Json{{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}}
                               : Json{{"type", "summary_text"}, {"text", ""}};
    items.back()[type == "text" ? "content" : "summary"].push_back(part);
    event(type == "text" ? "response.content_part.added" : "response.reasoning_summary_part.added",
          {{"output_index", block},
           {"item_id", itemId},
           {type == "text" ? "content_index" : "summary_index", 0},
           {"part", part}});
}
void Output::closeBlock() {
    if (kind.empty())
        return;
    if (req.api == Api::Messages)
        event("content_block_stop", {{"index", block}});
    else if (req.api == Api::Responses) {
        bool visible = kind == "text";
        auto &item = items.back();
        auto part = item.at(visible ? "content" : "summary").at(0);
        Json pos = {{"output_index", block},
                    {"item_id", item.at("id")},
                    {visible ? "content_index" : "summary_index", 0}};
        auto arg = pos;
        arg["text"] = part.at("text");
        event(visible ? "response.output_text.done" : "response.reasoning_summary_text.done", arg);
        pos["part"] = part;
        event(visible ? "response.content_part.done" : "response.reasoning_summary_part.done", pos);
        if (visible)
            item["status"] = "completed";
        event("response.output_item.done", {{"output_index", block}, {"item", item}});
    }
    kind.clear();
}
void Output::delta(const std::string &type, const std::string &value) {
    if (value.empty())
        return;
    start();
    openBlock(type);
    bool visible = type == "text";
    if (req.api == Api::Chat) {
        if (!req.stream)
            (visible ? text : thought) += value;
        Json obj = envelope("");
        obj["choices"] = Json::array({{{"index", 0},
                                       {"delta", {{visible ? "content" : "reasoning_content", value}}},
                                       {"finish_reason", nullptr}}});
        event("", obj);
    } else if (req.api == Api::Messages) {
        auto key = visible ? "text" : "thinking";
        items.back()[key].get_ref<std::string &>() += value;
        event("content_block_delta",
              {{"index", block},
               {"delta", {{"type", visible ? "text_delta" : "thinking_delta"}, {key, value}}}});
    } else {
        auto &item = items.back();
        item[visible ? "content" : "summary"][0]["text"].get_ref<std::string &>() += value;
        event(visible ? "response.output_text.delta" : "response.reasoning_summary_text.delta",
              {{"item_id", item["id"]},
               {"output_index", block},
               {visible ? "content_index" : "summary_index", 0},
               {"delta", value}});
    }
}
Output::XmlPhase Output::xmlValuePhase(const std::string &name, const std::string &key) const {
    for (const auto &t : req.vars.at("tools")) {
        const auto &f = t.at("function");
        if (f.at("name") != name || !f.contains("parameters"))
            continue;
        const auto &params = f.at("parameters");
        const auto props = params.find("properties");
        if (props == params.end() || !props->contains(key))
            continue;
        const auto &schema = props->at(key);
        const auto type = schema.find("type");
        if (type == schema.end() || !(type->is_string() || type->is_array()))
            return XmlPhase::String;
        const auto allows = [&](const char *kind) {
            return *type == kind || (type->is_array() && std::find(type->begin(), type->end(), kind) != type->end());
        };
        // A union that permits strings can contain literal source text such as "False".
        if (allows("string"))
            return XmlPhase::String;
        return allows("boolean") ? XmlPhase::Boolean : XmlPhase::Typed;
    }
    return XmlPhase::String;
}

Json Output::xmlParameterValue(std::string_view raw, XmlPhase phase) {
    auto text = decodeXmlParameter(raw);
    if (phase == XmlPhase::String)
        return text;
    auto value = Json::parse(text, nullptr, false);
    if (value.is_discarded())
        value = std::move(text);
    if (phase != XmlPhase::Boolean || !value.is_string())
        return value;
    const auto &s = value.get_ref<const std::string &>();
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == s.npos)
        return value;
    const auto size = s.find_last_not_of(" \t\r\n") - first + 1;
    if (size != 4 && size != 5)
        return value;
    auto word = s.substr(first, size);
    for (auto &c : word)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (word == "true" || word == "false")
        return word == "true";
    return value;
}

namespace {
size_t partialSuffix(std::string_view text, std::string_view marker) {
    for (auto n = std::min(text.size(), marker.size() - 1); n > 0; --n)
        if (text.substr(text.size() - n) == marker.substr(0, n))
            return n;
    return 0;
}

// An unfinished named or numeric reference at a chunk boundary needs more bytes.
size_t entityTail(std::string_view text) {
    const auto amp = text.rfind('&');
    if (amp == text.npos)
        return 0;
    auto name = text.substr(amp + 1);
    if (!name.empty() && name.front() == '#') {
        name.remove_prefix(1);
        if (!name.empty() && (name.front() == 'x' || name.front() == 'X')) {
            name.remove_prefix(1);
            if (name.find_first_not_of("0123456789abcdefABCDEF") != name.npos)
                return 0;
        } else if (name.find_first_not_of("0123456789") != name.npos)
            return 0;
    } else if (name.size() > 31 || name.find_first_not_of(
                   "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") != name.npos)
        return 0;
    return text.size() - amp;
}
}

void Output::streamXml() {
    constexpr std::string_view function = "<function=", param = "<parameter=", endParam = "</parameter>";
    while (xmlPhase != XmlPhase::Off && xmlPhase != XmlPhase::Closed) {
        std::string_view rest(tool.data() + xmlCursor, tool.size() - xmlCursor);
        if (xmlPhase == XmlPhase::Function || xmlPhase == XmlPhase::Parameter) {
            const auto first = rest.find_first_not_of(" \t\r\n");
            if (first == rest.npos) {
                xmlCursor = tool.size();
                return;
            }
            xmlCursor += first;
            rest.remove_prefix(first);
            const bool header = xmlPhase == XmlPhase::Function;
            auto prefix = header ? function : param;
            if (rest.substr(0, prefix.size()) != prefix.substr(0, rest.size())) {
                // JSON calls and the XML closing function tag need no preview.
                xmlPhase = header ? XmlPhase::Off : XmlPhase::Closed;
                return;
            }
            const auto end = rest.find('>');
            if (end == rest.npos)
                return;
            const std::string name(rest.substr(prefix.size(), end - prefix.size()));
            xmlCursor += end + 1;
            if (header) {
                beginTool(name);
                toolDelta("{");
                xmlPhase = XmlPhase::Parameter;
            } else {
                xmlPhase = xmlValuePhase(activeTool, name);
                toolDelta((streamedArgs.size() == 1 ? "" : ",") + Json(name).dump() +
                          (xmlPhase == XmlPhase::String ? ":\"" : ":"));
                xmlScan = xmlCursor;
            }
            continue;
        }
        const auto end = tool.find(endParam, xmlScan);
        if (end == tool.npos && tool.size() < xmlScan + 128)
            return; // Coalesce long values, without waiting for the whole parameter.
        const bool complete = end != tool.npos;
        auto safe = complete ? end : tool.size() - partialSuffix(rest, endParam);
        xmlScan = safe;
        if (xmlPhase != XmlPhase::String) {
            if (!complete)
                return;
            toolDelta(xmlParameterValue(rest.substr(0, safe - xmlCursor), xmlPhase).dump());
        } else {
            auto piece = rest.substr(0, safe - xmlCursor);
            if (!complete)
                piece.remove_suffix(entityTail(piece));
            if (!piece.empty()) {
                auto quoted = Json(decodeXmlParameter(piece)).dump();
                toolDelta(quoted.substr(1, quoted.size() - 2));
                xmlCursor += piece.size();
            }
            if (!complete)
                return;
            toolDelta("\"");
        }
        xmlCursor = end + endParam.size();
        xmlPhase = XmlPhase::Parameter;
    }
}

void Output::toolCall() {
    std::string name;
    Json args;
    if (toolBegin != "<tool_call>") {
        const std::string prefix = toolBegin.substr(1, toolBegin.size() - 8);
        const auto invoke = "<" + prefix + " invoke ", endInvoke = "</" + prefix + " invoke>";
        const auto parameter = "<" + prefix + " parameter ", endParameter = "</" + prefix + " parameter>";
        auto attribute = [](const std::string &tag, const std::string &key) {
            auto field = " " + key + "=\"";
            auto at = tag.find(field);
            if (at == std::string::npos)
                throw Error(500, "Missing DSML attribute: " + key);
            at += field.size();
            auto end = tag.find('"', at);
            if (end == std::string::npos)
                throw Error(500, "Incomplete DSML attribute");
            return tag.substr(at, end - at);
        };
        size_t pos = 0;
        while ((pos = tool.find(invoke, pos)) != std::string::npos) {
            auto first = tool.find('>', pos), end = tool.find(endInvoke, first);
            if (first == std::string::npos || end == std::string::npos)
                throw Error(500, "Incomplete DSML invocation");
            auto name = attribute(tool.substr(pos, first - pos), "name");
            Json args = Json::object();
            for (auto at = tool.find(parameter, first); at < end;) {
                auto tagEnd = tool.find('>', at), valueEnd = tool.find(endParameter, tagEnd);
                if (tagEnd >= end || valueEnd >= end)
                    throw Error(500, "Incomplete DSML parameter");
                auto tag = tool.substr(at, tagEnd - at),
                     value = tool.substr(tagEnd + 1, valueEnd - tagEnd - 1);
                auto key = attribute(tag, "name");
                args[key] = attribute(tag, "string") == "true" ? Json(value) : Json::parse(value);
                at = tool.find(parameter, valueEnd + endParameter.size());
            }
            emitTool(name, args);
            pos = end + endInvoke.size();
        }
        tool.clear();
        return;
    }
    auto pos = tool.find_first_not_of(" \t\r\n");
    if (pos != std::string::npos && tool.compare(pos, 10, "<function=") == 0) {
        auto end = tool.find('>', pos + 10);
        if (end == std::string::npos)
            throw Error(500, "Malformed tool name");
        name = tool.substr(pos + 10, end - pos - 10);
        args = Json::object();
        for (pos = tool.find("<parameter=", end); pos != std::string::npos;
             pos = tool.find("<parameter=", end)) {
            auto mid = tool.find('>', pos + 11);
            end = tool.find("</parameter>", mid);
            if (mid == std::string::npos || end == std::string::npos)
                throw Error(500, "Malformed tool parameter");
            auto key = tool.substr(pos + 11, mid - pos - 11);
            const auto raw = std::string_view(tool).substr(mid + 1, end - mid - 1);
            args[key] = xmlParameterValue(raw, xmlValuePhase(name, key));
            end += 12;
        }
    } else {
        auto j = Json::parse(tool);
        name = j.at("name");
        args = j.at("arguments");
    }
    emitTool(name, args);
    tool.clear();
}
void Output::beginTool(const std::string &name) {
    start();
    closeBlock();
    ++block;
    activeTool = name;
    activeId = "call_" + req.id + "_" + std::to_string(calls.size());
    if (req.api == Api::Chat) {
        Json call = {{"index", calls.size()},
                     {"id", activeId},
                     {"type", "function"},
                     {"function", {{"name", name}, {"arguments", ""}}}};
        auto obj = envelope("");
        obj["choices"] = Json::array(
            {{{"index", 0}, {"delta", {{"tool_calls", Json::array({call})}}}, {"finish_reason", nullptr}}});
        event("", obj);
    } else if (req.api == Api::Messages) {
        event("content_block_start",
              {{"index", block},
               {"content_block",
                {{"type", "tool_use"}, {"id", activeId}, {"name", name}, {"input", Json::object()}}}});
    } else {
        Json item = {{"type", "function_call"}, {"id", "fc_" + activeId}, {"name", name},
                     {"call_id", activeId},     {"arguments", ""},        {"status", "in_progress"}};
        event("response.output_item.added", {{"output_index", block}, {"item", item}});
    }
}
void Output::toolDelta(const std::string &fragment) {
    if (!req.stream || fragment.empty())
        return;
    streamedArgs += fragment;
    if (req.api == Api::Messages)
        event("content_block_delta",
              {{"index", block}, {"delta", {{"type", "input_json_delta"}, {"partial_json", fragment}}}});
    else if (req.api == Api::Responses)
        event("response.function_call_arguments.delta",
              {{"output_index", block}, {"item_id", "fc_" + activeId}, {"delta", fragment}});
    else {
        auto obj = envelope("");
        Json call = {{"index", calls.size()}, {"function", {{"arguments", fragment}}}};
        obj["choices"] = Json::array(
            {{{"index", 0}, {"delta", {{"tool_calls", Json::array({call})}}}, {"finish_reason", nullptr}}});
        event("", obj);
    }
}
void Output::emitTool(const std::string &name, const Json &args) {
    if (activeId.empty())
        beginTool(name);
    auto arguments = args.dump();
    if (name != activeTool)
        throw Error(500, "Inconsistent tool call name");
    if (arguments.compare(0, streamedArgs.size(), streamedArgs) != 0) {
        // Repeated XML parameters keep their last value, just like a non-streamed call.
        // Preserve the spelling already delivered to the client when the values agree.
        auto delivered = streamedArgs + "}";
        if (Json::parse(delivered, nullptr, false) != args)
            throw Error(500, "Inconsistent tool call arguments");
        arguments = std::move(delivered);
    }
    if (req.stream)
        toolDelta(arguments.substr(streamedArgs.size()));
    calls.push_back(
        {{"id", activeId}, {"type", "function"}, {"function", {{"name", name}, {"arguments", arguments}}}});
    if (req.api == Api::Messages) {
        event("content_block_stop", {{"index", block}});
        items.push_back({{"type", "tool_use"}, {"id", activeId}, {"name", name}, {"input", args}});
    } else if (req.api == Api::Responses) {
        Json item = {{"type", "function_call"}, {"id", "fc_" + activeId}, {"call_id", activeId}, {"name", name},
                     {"arguments", arguments},  {"status", "completed"}};
        event("response.function_call_arguments.done",
              {{"output_index", block}, {"item_id", item.at("id")}, {"arguments", arguments}});
        items.push_back(item);
        event("response.output_item.done", {{"output_index", block}, {"item", item}});
    }
    activeId.clear();
    activeTool.clear();
    streamedArgs.clear();
}
void Output::drain(bool final) {
    while (!pending.empty() && !done) {
        std::vector<std::string> markers = req.stops;
        if (inTool)
            markers.push_back(toolEnd);
        else {
            markers.push_back("<think>");
            markers.push_back("</think>");
            if (!reasoning && req.vars.contains("tools")) {
                markers.push_back("<tool_call>");
                markers.push_back("<｜DSML｜ calls>");
                markers.push_back(R"(<\DSML\ calls>)");
            }
        }
        std::string marker;
        size_t found = std::string::npos, keep = 0;
        for (const auto &m : markers) {
            size_t pos = pending.find(m);
            if (pos < found) {
                found = pos;
                marker = m;
            }
            if (!final)
                for (size_t n = std::min(pending.size(), m.size() - 1); n > keep; --n)
                    if (!pending.compare(pending.size() - n, n, m, 0, n)) {
                        keep = n;
                        break;
                    }
        }
        size_t take = found == std::string::npos ? pending.size() - keep : found;
        if (!final)
            take = std::min(take, utf8End(pending));
        auto piece = pending.substr(0, take);
        if (inTool) {
            tool += piece;
            if (xmlPhase != XmlPhase::Off)
                streamXml();
        } else
            delta(reasoning ? "reasoning" : "text", piece);
        pending.erase(0, take);
        if (found == std::string::npos || take != found)
            return;
        pending.erase(0, marker.size());
        if (std::find(req.stops.begin(), req.stops.end(), marker) != req.stops.end()) {
            matchedStop = marker;
            done = true;
            return;
        }
        if (inTool && marker == toolEnd) {
            toolCall();
            inTool = false;
        } else if (marker != "<think>" && marker != "</think>") {
            inTool = true;
            xmlCursor = 0;
            xmlPhase = req.stream && marker == "<tool_call>" ? XmlPhase::Function : XmlPhase::Off;
            toolBegin = marker;
            toolEnd = marker;
            toolEnd.insert(1, "/");
        } else
            reasoning = marker == "<think>";
    }
}
bool Output::append(std::string bytes, int n, int cacheHits) {
    generated += n;
    cached = std::clamp(cacheHits, 0, prompt);
    pending += bytes;
    drain(false);
    if (!batch.empty()) {
        client->send({200, std::move(batch), true, false});
        batch.clear();
    }
    return done;
}
void Output::finish(const std::string &reason) {
    drain(true);
    const bool incompleteTool = !activeId.empty();
    if (inTool) {
        if (!incompleteTool)
            delta("text", toolBegin + tool);
        else if (req.api == Api::Messages)
            event("content_block_stop", {{"index", block}});
        else if (req.api == Api::Responses) {
            Json item = {{"type", "function_call"}, {"id", "fc_" + activeId},    {"call_id", activeId},
                         {"name", activeTool},      {"arguments", streamedArgs}, {"status", "incomplete"}};
            items.push_back(item);
            event("response.output_item.done", {{"output_index", block}, {"item", item}});
        }
        inTool = false;
    }
    start();
    closeBlock();
    auto stop = !incompleteTool && !calls.empty() ? "tool_calls" : reason;
    Json usage = {{"prompt_tokens", prompt},
                  {"completion_tokens", generated},
                  {"total_tokens", prompt + generated},
                  {"prompt_tokens_details",
                   {{"cached_tokens", cached}, {"missed_tokens", std::max(0, prompt - cached)}}}};
    Json obj = envelope(stop == "length" ? "incomplete" : "completed");
    if (req.api == Api::Chat) {
        Json choice = {{"index", 0}, {"finish_reason", stop}};
        if (req.stream)
            choice["delta"] = Json::object();
        else {
            Json msg = {{"role", "assistant"}, {"content", text}};
            if (!thought.empty())
                msg["reasoning_content"] = thought;
            if (!calls.empty()) {
                if (text.empty())
                    msg["content"] = nullptr;
                msg["tool_calls"] = calls;
            }
            choice["message"] = msg;
        }
        obj["choices"] = Json::array({choice});
        if (req.stream) {
            event("", obj);
            if (req.includeUsage) {
                obj["choices"] = Json::array();
                obj["usage"] = usage;
                event("", obj);
            }
            batch += "data: [DONE]\n\n";
        } else
            obj["usage"] = usage;
    } else if (req.api == Api::Messages) {
        obj["stop_reason"] = stop == "length"       ? "max_tokens"
                             : stop == "tool_calls" ? "tool_use"
                             : matchedStop.empty()  ? "end_turn"
                                                    : "stop_sequence";
        if (obj["stop_reason"] == "stop_sequence")
            obj["stop_sequence"] = matchedStop;
        event("message_delta",
              {{"delta", {{"stop_reason", obj["stop_reason"]}, {"stop_sequence", obj["stop_sequence"]}}},
               {"usage", {{"output_tokens", generated}}}});
        event("message_stop", Json::object());
    } else {
        std::string visible;
        for (const auto &item : items)
            if (item.value("type", "") == "message")
                for (const auto &part : item.at("content"))
                    if (part.value("type", "") == "output_text")
                        visible += part.at("text").get_ref<const std::string &>();
        obj["output_text"] = std::move(visible);
        if (stop == "length")
            obj["incomplete_details"] = {{"reason", "max_output_tokens"}};
        event(stop == "length" ? "response.incomplete" : "response.completed", {{"response", obj}});
    }
    client->send({200,
                  req.stream ? std::move(batch) : obj.dump(-1, ' ', false, Json::error_handler_t::replace),
                  req.stream, true});
}
void Output::fail(const std::string &why) {
    auto reply = requestError(req.api == Api::Messages ? "/v1/messages" : "", 500, why);
    if (req.stream) {
        if (req.api == Api::Responses) {
            auto response = envelope("failed");
            response["error"] = {{"code", "server_error"}, {"message", why}};
            event("response.failed", {{"response", response}});
        } else {
            event(req.api == Api::Chat ? "" : "error", Json::parse(reply.data));
            if (req.api == Api::Chat)
                batch += "data: [DONE]\n\n";
        }
        client->send({200, std::move(batch), true, true});
    } else
        client->send(std::move(reply));
}
} // namespace serving
