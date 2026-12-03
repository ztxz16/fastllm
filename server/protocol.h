#pragma once
#include "shared.h"
#include <string_view>
namespace serving {
enum class Api { Chat, Responses, Messages };
struct Request {
    Api api;
    Json vars;
    std::string model, id;
    std::vector<std::string> stops;
    bool stream = false, includeUsage = false;
    int maxTokens, minTokens, topK;
    double topP, temperature, repetition;
};
Request parseRequest(Api, const Json &, const Options &, const Json &generation);
class Output {
    Request req;
    ClientPtr client;
    int prompt, generated = 0, cached = 0, block = -1, sequence = 0;
    bool started = false, done = false, reasoning = false, inTool = false;
    std::string pending, tool, toolBegin, toolEnd, matchedStop, kind, text, thought;
    Json calls = Json::array(), items = Json::array();
    std::string batch;
    long long created;
    void event(const std::string &name, Json obj);
    void start();
    void delta(const std::string &type, const std::string &value);
    void closeBlock();
    Json envelope(const std::string &status) const;
    void openBlock(const std::string &type);
    // Off also covers wire formats whose arguments are buffered as a unit.
    enum class XmlPhase { Off, Function, Parameter, String, Typed, Boolean, Closed };
    XmlPhase xmlPhase = XmlPhase::Off;
    size_t xmlCursor = 0, xmlScan = 0;
    std::string activeTool, activeId, streamedArgs;
    void streamXml();
    XmlPhase xmlValuePhase(const std::string &name, const std::string &key) const;
    static Json xmlParameterValue(std::string_view raw, XmlPhase phase);
    void beginTool(const std::string &name);
    void toolDelta(const std::string &fragment);
    void toolCall();
    void emitTool(const std::string &name, const Json &args);
    void drain(bool final);

  public:
    Output(Request, ClientPtr, int prompt, bool reasoning);
    void openStream();
    bool append(std::string bytes, int tokenCount, int cacheHits);
    void finish(const std::string &reason);
    void fail(const std::string &why);
};
} // namespace serving
