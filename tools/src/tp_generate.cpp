#include "distributed/qwen3_generation.h"
#include "json11.hpp"
#include "tp_graph_report.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cerrno>
#include <arpa/inet.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <sys/socket.h>
#include <unistd.h>

using namespace fastllm::distributed;
using json11::Json;
namespace fs = std::filesystem;
namespace {
/** 将 JSON 字段读取为 uint32；拒绝隐式类型转换和截断。 */
uint32_t Integer(const Json &value) {
    double x = value.number_value();
    if (!value.is_number() || !std::isfinite(x) || x < 0 || x > 4294967295.0 || x != std::floor(x)) {
        throw std::runtime_error("generation field must be uint32");
    }
    return uint32_t(x);
}

/** 读取有限浮点采样参数；范围由公开采样接口统一验证。 */
double Number(const Json &value) {
    if (!value.is_number() || !std::isfinite(value.number_value())) {
        throw std::runtime_error("generation field must be finite number");
    }
    return value.number_value();
}

/** 读取 token ID 数组；只负责 JSON 类型，词表范围由模型接口检查。 */
std::vector<uint32_t> Ids(const Json &value) {
    if (!value.is_array()) {
        throw std::runtime_error("generation IDs must be array");
    }
    std::vector<uint32_t> ids;
    for (const auto &item : value.array_items()) {
        ids.push_back(Integer(item));
    }
    return ids;
}

/**
 * 读取内部候选观测开关；默认关闭，非法类型在执行模型前拒绝。
 * @param request 本地生成或 PD step 请求；trace_top5 仅接受布尔值。
 * @return 是否导出同一步实际采样使用的 Top5，不影响采样参数。
 */
bool TraceTop5(const Json &request) {
    if (!request.object_items().count("trace_top5")) return false;
    if (!request["trace_top5"].is_bool()) throw std::runtime_error("trace_top5 must be boolean");
    return request["trace_top5"].bool_value();
}

/**
 * 从实际采样的完整 FP32 词表生成有界候选证据，不修改 logits 或随机状态。
 *
 * Top5 按分数降序、同分 Token ID 升序选择；全词表使用 FP64 补偿求和
 * 计算稳定 log-softmax 的归一化项。每步返回五项、实际采样 Token 及归一化证据，
 * 不保留完整词表历史；非法形状或非有限分数直接失败。
 * @param logits 当前自由生成步骤使用的完整一维 FP32 词表。
 * @param token 已由正式采样器选中的 Token；额外记录其分数，不进行二次采样。
 * @return 原始候选分数、最大值与 log(sum(exp(logit-max)))，供两侧统一比较。
 */
Json Top5Evidence(const std::vector<float> &logits, uint32_t token) {
    if (logits.size() < 5 || logits.size() > std::numeric_limits<uint32_t>::max() || token >= logits.size())
        throw std::runtime_error("invalid Top5 vocabulary size");
    for (float value : logits)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Top5 logits");

    std::vector<uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), uint32_t(0));
    std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const double maximum = logits[order[0]];
    double sum = 0, correction = 0;
    for (float value : logits) {
        const double adjusted = std::exp(double(value) - maximum) - correction;
        const double next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    Json::array candidates;
    for (size_t i = 0; i < 5; ++i)
        candidates.push_back(Json::object{{"token_id", static_cast<long long>(order[i])},
                                         {"logit", double(logits[order[i]])}});
    return Json::object{{"format", "native_top5_v1"}, {"vocab_size", static_cast<long long>(logits.size())},
                        {"logits_max", maximum}, {"log_sum_exp", std::log(sum)},
                        {"candidates", std::move(candidates)},
                        {"sampled_token", Json::object{{"token_id", static_cast<long long>(token)},
                                                       {"logit", double(logits[token])}}}};
}

/** 读取真实 KV 状态，生成完成和卸载后都要求完全释放。 */
Json::array EmptyCache(ProcessGroup &group) {
    Json::array states;
    for (const auto &info : group.Qwen3Requests()) {
        if (info.active || info.tokens || info.capacity || info.positionBegin || info.deviceBytes ||
            info.graph.active || info.graph.workspaceBytes) {
            throw std::runtime_error("generation leaked request KV");
        }
        states.push_back(Json::object{{"active", info.active}, {"tokens", int(info.tokens)},
            {"capacity", int(info.capacity)}, {"device_bytes", double(info.deviceBytes)}});
    }
    return states;
}

/**
 * 通过正式生成接口处理单个请求；单次命令与常驻会话共用采样和 KV 生命周期。
 * @param group 已加载模型、无活动 KV 的进程组。
 * @param request JSON 对象，token_ids 为一维无符号整数数组。
 * @param trace 是否记录有界 FP32 [vocab] logits。
 * @param report 写入实际输出和缓存状态，失败时保留已完成步骤。
 * @param cancelled 可选取消探针，沿用正式生成接口的同步边界和 KV 清理。
 * @param onToken 可选同步 Token 通知，仅发送已采样的 ID；异常沿用 KV 清理路径。
 * @return 正常返回表示生成及 KV 释放成功；非法输入或执行失败抛异常。
 */
void Generate(ProcessGroup &group, const Json &request, bool trace, Json::object &report,
              const std::function<bool()> &cancelled = {},
              const std::function<void(uint32_t)> &onToken = {}) {
    if (!request.is_object()) throw std::runtime_error("generation request must be object");
    const std::set<std::string> fields{"token_ids", "max_new_tokens", "temperature", "top_k", "top_p", "seed", "eos_token_ids", "trace_top5"};
    for (const auto &item : request.object_items()) {
        if (!fields.count(item.first)) throw std::runtime_error("unknown generation field: " + item.first);
    }
    const bool traceTop5 = TraceTop5(request);
    auto prompt = Ids(request["token_ids"]);
    Qwen3GenerationOptions sampling;
    const auto &object = request.object_items();
    if (object.count("max_new_tokens")) sampling.maxNewTokens = Integer(request["max_new_tokens"]);
    if (object.count("temperature")) sampling.temperature = Number(request["temperature"]);
    if (object.count("top_k")) sampling.topK = Integer(request["top_k"]);
    if (object.count("top_p")) sampling.topP = Number(request["top_p"]);
    if (object.count("seed")) sampling.seed = Integer(request["seed"]);
    if (object.count("eos_token_ids")) sampling.eosTokenIds = Ids(request["eos_token_ids"]);
    report["request"] = request;
    report["trace_logits"] = trace;

    Json::array steps;
    uint64_t recorded = 0;
    try {
        auto result = GenerateQwen3(group, prompt, sampling, [&](uint32_t token, const std::vector<float> &logits) {
            Json::object step{{"token_id", static_cast<long long>(token)}};
            if (traceTop5) step["top5"] = Top5Evidence(logits, token);
            if (trace) {
                if (logits.size() > 8388608ULL - recorded) {
                    throw std::runtime_error("generation trace exceeds 8M logit elements");
                }
                Json::array values;
                values.reserve(logits.size());
                for (auto value : logits) values.push_back(value);
                step["logits"] = std::move(values);
                recorded += logits.size();
            }
            steps.push_back(std::move(step));
            if (onToken) onToken(token);
        }, cancelled);
        Json::array ids;
        for (auto token : result.tokenIds) ids.push_back(static_cast<long long>(token));
        report["token_ids"] = std::move(ids);
        report["finish_reason"] = result.finishReason;
        report["cache_after_generate"] = EmptyCache(group);
        report["graph"] = GraphState(group);
    } catch (...) {
        report["steps"] = std::move(steps);
        throw;
    }
    report["steps"] = std::move(steps);
}

/**
 * 常驻协调器的独立控制 socket；stdout/stderr 只承载日志，避免 NCCL 输出污染协议。
 * 每条 JSON 前置网络字节序 uint32 长度；输入上限 1 MiB，断连触发整组关闭。
 */
class SessionSocket {
    int fd;
public:
    /** 接管父进程传入的 socket，并禁止 worker 继承；描述符非法时拒绝启动。 */
    explicit SessionSocket(const std::string &value) : fd(-1) {
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("invalid session fd");
        }
        int candidate = std::stoi(value), type = 0;
        socklen_t size = sizeof(type);
        if (candidate < 3 || getsockopt(candidate, SOL_SOCKET, SO_TYPE, &type, &size) != 0 ||
            type != SOCK_STREAM || fcntl(candidate, F_SETFD, FD_CLOEXEC) != 0) {
            throw std::runtime_error("session fd must be a stream socket");
        }
        fd = candidate;
    }
    ~SessionSocket() { if (fd >= 0) close(fd); }

    /** 非阻塞检查控制端是否退出；不消费下一条消息，也不改变 socket 阻塞模式。 */
    bool Disconnected() const {
        char byte;
        ssize_t count;
        do { count = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT); } while (count < 0 && errno == EINTR);
        if (count < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            throw std::runtime_error("session connection check failed");
        }
        return count == 0;
    }

    /** 精确读取指定字节数；仅帧头起始处允许干净 EOF，其余断连均拒绝。 */
    bool ReadBytes(char *buffer, size_t size, bool allowEof = false) {
        size_t offset = 0;
        while (offset < size) {
            ssize_t count = recv(fd, buffer + offset, size - offset, 0);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) throw std::runtime_error("session receive failed");
            if (count == 0) {
                if (offset == 0 && allowEof) return false;
                throw std::runtime_error("truncated session request");
            }
            offset += size_t(count);
        }
        return true;
    }

    /** 读取有界 JSON 对象；干净 EOF 返回 false，截断帧和非法 JSON 抛异常。 */
    bool Read(Json &message) {
        uint32_t header = 0;
        if (!ReadBytes(reinterpret_cast<char*>(&header), sizeof(header), true)) return false;
        uint32_t length = ntohl(header);
        if (!length || length > 1024 * 1024) throw std::runtime_error("session request exceeds 1 MiB or is empty");
        std::string text(length, '\0'), error;
        ReadBytes(&text[0], text.size());
        message = Json::parse(text, error);
        if (!error.empty() || !message.is_object()) throw std::runtime_error("invalid session JSON");
        return true;
    }

    /** 完整发送缓冲区，禁用 SIGPIPE；客户端断连由外层统一回收所有 worker。 */
    void WriteBytes(const char *data, size_t size) {
        size_t offset = 0;
        while (offset < size) {
            ssize_t count = send(fd, data + offset, size - offset, MSG_NOSIGNAL);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::runtime_error("session send failed");
            offset += size_t(count);
        }
    }

    /** 发送带长度头的 JSON，兼容仓库 json11 的多行输出；响应最多 512 MiB。 */
    void Write(const Json &message) {
        std::string text = message.dump();
        if (text.size() > 512ULL * 1024 * 1024) throw std::runtime_error("session response exceeds 512 MiB");
        uint32_t header = htonl(uint32_t(text.size()));
        WriteBytes(reinterpret_cast<const char*>(&header), sizeof(header));
        WriteBytes(text.data(), text.size());
    }
};

/**
 * 独立数据报取消通道；消息只携带网络字节序 uint32 请求 ID。
 * 旧请求的迟到取消直接丢弃，不能取消下一请求；消息格式错误使整组失败。
 */
class SessionCancellation {
    int fd = -1;
    bool valid = true;
public:
    /** 接管父进程传入的 datagram socket，禁止 worker 继承。 */
    explicit SessionCancellation(const std::string &value) {
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("invalid cancellation fd");
        }
        int candidate = std::stoi(value), type = 0;
        socklen_t size = sizeof(type);
        if (candidate < 3 || getsockopt(candidate, SOL_SOCKET, SO_TYPE, &type, &size) != 0 ||
            type != SOCK_DGRAM || fcntl(candidate, F_SETFD, FD_CLOEXEC) != 0) {
            throw std::runtime_error("cancellation fd must be a datagram socket");
        }
        fd = candidate;
    }
    ~SessionCancellation() { if (fd >= 0) close(fd); }

    /** 协议损坏后不可继续复用会话。 */
    bool Valid() const { return valid; }

    /** 消费已到达的取消 ID；只有当前 ID 命中时返回 true，未来 ID 属于协议错误。 */
    bool Requested(uint32_t id) {
        bool cancelled = false;
        for (;;) {
            uint32_t message = 0;
            ssize_t count = recv(fd, &message, sizeof(message), MSG_DONTWAIT | MSG_TRUNC);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return cancelled;
            if (count != static_cast<ssize_t>(sizeof(message)) || ntohl(message) > id || ntohl(message) == 0) {
                valid = false;
                throw std::runtime_error("invalid cancellation message");
            }
            cancelled = cancelled || ntohl(message) == id;
        }
    }
};

/** 汇总各worker最紧张页池的计数；计算步外仅读CPU状态，不触发GPU同步。 */
Json::object LoadState(ProcessGroup &group) {
    Json::array workers;
    double usage = 0;
    auto states = group.Qwen3KVUsages();
    for (size_t rank = 0; rank < states.size(); ++rank) {
        const auto &state = states[rank];
        if (state.totalPages) usage = std::max(usage, 1.0 - double(state.freePages) / state.totalPages);
        workers.push_back(Json::object{{"rank", int(rank)}, {"total_pages", int(state.totalPages)},
                                      {"free_pages", int(state.freePages)}});
    }
    return {{"workers", workers}, {"kv_cache_usage", usage}};
}

/**
 * 在同一进程组串行处理多次生成；权重只加载一次，每次生成独立释放 KV。
 * @param group 已加载模型的进程组；退出时卸载并停止。
 * @param socket 独立控制通道，id 必须从 1 开始连续递增。
 * @param trace 是否记录与单请求入口相同的 logits。
 * @param report 会话启动信息与最终清理状态。
 * @param cancellation 可选取消通道；不与控制帧混用，迟到取消按请求 ID 隔离。
 * @return 正常返回表示 EOF 或 shutdown 已完成清理；致命错误抛异常并交由 main 回收。
 */
/** 将实际 IPC 字节编码为十六进制；仅在内部 JSON 控制流使用。 */
std::string PDHex(const uint8_t *bytes, size_t count) {
    static const char alphabet[] = "0123456789abcdef";
    std::string result;
    for (size_t i = 0; i < count; ++i) {
        result += alphabet[bytes[i] >> 4]; result += alphabet[bytes[i] & 15];
    }
    return result;
}

/**
 * 处理独立 PD 控制请求；计算仍使用正式 Begin/Decode 和同一采样函数。
 * @param request 本地服务已校验的操作；key 使用字符串避免 JSON double 截断。
 * @param generators 每次交接独立的 D 随机状态；本地抢占重算不会重置。
 * @return 存储 region 或单个实际输出 Token；协议或执行失败交由外层终止会话。
 */
Json PDOperation(ProcessGroup &group, const Json &request, std::map<std::string, std::mt19937_64> &generators) {
    const auto op = request["action"].string_value();
    if (op == "usage") {
        PDCommand initialize;
        initialize.action = PDAction::Initialize;
        initialize.key = 1;
        group.PDStorage(initialize);
        return LoadState(group);
    }
    if (op == "cache") return GraphState(group);
    if (op == "prepared_prefill") {
        const auto key = request["key"].string_value();
        if (key.empty() || key.size() > 16 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("invalid PD Prefill key");
        group.PDPrefill(Ids(request["token_ids"]), std::stoull(key, nullptr, 16), request["notify_path"].string_value());
        return Json::object{{"prefill_done", true}};
    }
    if (op == "prefill") {
        group.BeginQwen3Request(Ids(request["token_ids"]), Integer(request["capacity"]));
        return Json::object{{"prefill_done", true}};
    }
    if (op == "end") {
        group.EndQwen3Request();
        return Json::object{{"ended", true}};
    }
    if (op == "step" || op == "sampling_end") {
        const auto context = request["context"].string_value();
        if (context.size() != 32 || context.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("invalid PD sampling context");
        if (op == "sampling_end") {
            generators.erase(context);
            return Json::object{{"released", true}};
        }
        const bool traceTop5 = TraceTop5(request);
        const auto &options = request["sampling"];
        Qwen3GenerationOptions sampling;
        sampling.temperature = Number(options["temperature"]);
        sampling.topK = Integer(options["top_k"]);
        sampling.topP = Number(options["top_p"]);
        if (!request["first"].is_bool()) throw std::runtime_error("PD first must be boolean");
        if (request["first"].bool_value()) {
            if (generators.count(context)) throw std::runtime_error("PD sampling context already started");
            generators.emplace(context, std::mt19937_64(Integer(options["seed"])));
        }
        auto found = generators.find(context);
        if (found == generators.end()) throw std::runtime_error("PD sampling context is missing");
        auto logits = group.DecodeQwen3(Integer(request["input"]));
        const double uniform = double(found->second() >> 11) * (1.0 / 9007199254740992.0);
        const auto token = SampleQwen3(logits, sampling, uniform);
        Json::object result{{"token", static_cast<long long>(token)}};
        if (traceTop5) result["top5"] = Top5Evidence(logits, token);
        return result;
    }
    PDCommand command;
    if (op == "prepare") command.action = PDAction::Prepare;
    else if (op == "export") command.action = PDAction::Export;
    else if (op == "commit") command.action = PDAction::Commit;
    else if (op == "release") command.action = PDAction::Release;
    else if (op == "restore_prefix") command.action = PDAction::RestorePrefix;
    else if (op == "restore_local") {
        command.action = PDAction::RestoreLocal;
        command.tokenIds = Ids(request["token_ids"]);
    }
    else throw std::runtime_error("unknown PD operation");
    const auto key = request["key"].string_value();
    if (key.empty() || key.size() > 16 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid PD key");
    command.key = std::stoull(key, nullptr, 16);
    command.tokens = Integer(request["tokens"]);
    command.capacity = Integer(request["capacity"]);
    command.position = Integer(request["position"]);
    auto results = group.PDStorage(command);
    if (op == "restore_local") return Json::object{{"restored_tokens", int(group.Qwen3Requests().front().tokens)}};
    Json::array regions;
    for (size_t rank = 0; rank < results.size(); ++rank) for (const auto &r : results[rank]) {
        regions.push_back(Json::object{{"rank", int(rank)}, {"layer", int(r.layer)},
            {"component", r.component ? "v" : "k"}, {"token_begin", int(r.tokenBegin)}, {"token_end", int(r.tokenEnd)},
            {"head_begin", int(r.headBegin)}, {"head_end", int(r.headEnd)}, {"head_dim", int(r.headDim)},
            {"page_size", int(r.pageSize)}, {"memory_hex", PDHex(r.memory.data(), r.memory.size())},
            {"device", PDHex(r.device.data(), r.device.size())}, {"allocation_bytes", double(r.allocationBytes)},
            {"offset", double(r.offset)}, {"token_stride", double(r.tokenStride)}, {"head_stride", double(r.headStride)}});
    }
    return Json::object{{"regions", regions}};
}

void Serve(ProcessGroup &group, SessionSocket &socket, bool trace, Json::object &report,
           SessionCancellation *cancellation) {
    auto ready = report;
    ready["event"] = "ready";
    ready["protocol"] = 1;
    ready["status"] = "PASS";
    ready["model_load_count"] = 1;
    ready["cache"] = EmptyCache(group);
    ready["graph"] = GraphState(group);
    ready["cancellation"] = cancellation ? "request_id_datagram" : "none";
    ready["token_events"] = true;
    ready["load_stats"] = 1;
    ready["pd_storage_protocol"] = 1;
    ready["load"] = LoadState(group);
    socket.Write(ready);
    uint64_t expected = 1;
    bool shutdown = false;
    Json message;
    std::map<std::string, std::mt19937_64> pdRandom;
    while (socket.Read(message)) {
        uint32_t id = Integer(message["id"]);
        if (id != expected++) throw std::runtime_error("out-of-order session request id");
        const auto op = message["op"].string_value();
        const std::set<std::string> fields = op == "generate" ?
            std::set<std::string>{"id", "op", "request", "stream_tokens", "stream_load"} :
            op == "pd" ? std::set<std::string>{"id", "op", "request"} : std::set<std::string>{"id", "op"};
        for (const auto &item : message.object_items()) {
            if (!fields.count(item.first)) throw std::runtime_error("unknown session field");
        }
        if (op == "shutdown") { shutdown = true; break; }
        if (op == "pd") {
            auto response = PDOperation(group, message["request"], pdRandom);
            socket.Write(Json::object{{"event", "pd_result"}, {"id", static_cast<long long>(id)},
                {"status", "PASS"}, {"result", response}});
            continue;
        }
        if (op == "clear_prefix_cache") {
            group.ClearQwen3PrefixCache();
            socket.Write(Json::object{{"event", "prefix_cache_cleared"}, {"id", static_cast<long long>(id)},
                {"status", "PASS"}, {"execution", report["execution"]}, {"cache", EmptyCache(group)},
                {"graph", GraphState(group)}});
            continue;
        }
        if (op != "generate") throw std::runtime_error("unknown session operation");
        if (message.object_items().count("stream_tokens") && !message["stream_tokens"].is_bool()) {
            throw std::runtime_error("stream_tokens must be boolean");
        }
        bool streamTokens = message["stream_tokens"].bool_value();
        if (message.object_items().count("stream_load") && !message["stream_load"].is_bool())
            throw std::runtime_error("stream_load must be boolean");
        const bool streamLoad = message["stream_load"].bool_value();
        uint32_t tokenIndex = 0;
        uint32_t loadSequence = 0;
        auto lastLoad = std::chrono::steady_clock::time_point{};
        auto emitLoad = [&](bool complete) {
            if (!streamLoad) return;
            const auto now = std::chrono::steady_clock::now();
            if (!complete && loadSequence && now - lastLoad < std::chrono::milliseconds(100)) return;
            auto event = LoadState(group);
            event["event"] = "load";
            event["id"] = static_cast<long long>(id);
            event["sequence"] = static_cast<long long>(loadSequence++);
            event["phase"] = complete ? "complete" : "running";
            socket.Write(event);
            lastLoad = now;
        };

        Json::object result{{"event", "result"}, {"id", static_cast<long long>(id)},
            {"status", "FAIL"}, {"backend", report["backend"]}, {"workers", report["workers"]},
            {"execution", report["execution"]}};
        try {
            Generate(group, message["request"], trace, result, [&]() {
                if (socket.Disconnected()) throw std::runtime_error("session client disconnected");
                return cancellation && cancellation->Requested(id);
            }, [&](uint32_t token) {
                emitLoad(false);
                if (streamTokens) {
                    socket.Write(Json::object{{"event", "token"}, {"id", static_cast<long long>(id)},
                        {"index", static_cast<long long>(tokenIndex++)}, {"token_id", static_cast<long long>(token)}});
                }
            });
            result["status"] = "PASS";
            result["reusable"] = true;
        } catch (const std::exception &error) {
            result["error"] = error.what();
            if (dynamic_cast<const Qwen3GenerationCancelled*>(&error)) result["cancelled"] = true;
            bool reusable = false;
            if (group.State() == ProcessGroupState::Ready && (!cancellation || cancellation->Valid())) {
                try {
                    result["cache_after_error"] = EmptyCache(group);
                    result["graph"] = GraphState(group);
                    reusable = true;
                } catch (...) {}
            }
            result["reusable"] = reusable;
            if (reusable) emitLoad(true);
            socket.Write(result);
            if (!reusable) throw;
            continue;
        }
        emitLoad(true);
        socket.Write(result);
    }

    group.UnloadQwen3();
    report["cache_after_unload"] = EmptyCache(group);
    report["graph_after_unload"] = GraphState(group);
    group.Stop();
    if (!group.LastError().empty() || !group.Workers().empty()) {
        throw std::runtime_error("session shutdown failed: " + group.LastError());
    }
    report["shutdown_complete"] = true;
    report["status"] = "PASS";
    if (shutdown) {
        auto reply = report;
        reply["event"] = "shutdown";
        reply["id"] = static_cast<long long>(expected - 1);
        socket.Write(reply);
    }
}
}

/**
 * 从 token ID 文件或常驻控制通道执行真实生成；文本和聊天模板由 Python 前端负责。
 * @param argc/argv --worker、--model 必填，--request 与 --session-fd 二选一，--devices 默认 0,1；
 *                 --trace-logits 1 开启有界诊断，默认不保留词表历史。
 *                 --max-tensor-bytes 指定每个 rank 单张量的读取上限，默认 1 GiB。
 * @return 0 表示生成、KV 释放和 worker 回收均成功；否则 JSON 含错误及部分输出。
 */
int main(int argc, char **argv) {
    ProcessGroup group;
    Json::object report{{"status", "FAIL"}, {"backend", "qwen3_process_generate_cublas_nccl"}};
    std::unique_ptr<SessionSocket> session;
    std::unique_ptr<SessionCancellation> cancellation;
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            const std::string key = argv[i];
            if (i + 1 == argc || (key != "--worker" && key != "--model" && key != "--request" &&
                key != "--devices" && key != "--trace-logits" && key != "--session-fd" &&
                key != "--cancel-fd" && key != "--cuda-graph" && key != "--custom-allreduce" && key != "--prefix-cache" &&
                key != "--page-size" && key != "--tokens" && key != "--max-tensor-bytes") ||
                !args.emplace(key, argv[i+1]).second) {
                throw std::runtime_error("invalid/duplicate generation argument");
            }
        }

        // 只扩大显式指定的每 rank 单张量读取上限。未设置时沿用 ProcessGroup 的默认值。
        uint64_t maxTensorBytes = 0;
        if (args.count("--max-tensor-bytes")) {
            const auto &value = args.at("--max-tensor-bytes");
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            try {
                maxTensorBytes = std::stoull(value);
            } catch (const std::out_of_range &) {
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            }
            if (!maxTensorBytes)
                throw std::invalid_argument("--max-tensor-bytes must be a positive uint64");
            report["max_tensor_bytes"] = std::to_string(maxTensorBytes);
        }

        bool trace = false;
        if (args.count("--trace-logits")) {
            if (args.at("--trace-logits") != "1" && args.at("--trace-logits") != "0") {
                throw std::runtime_error("trace-logits must be 0 or 1");
            }
            trace = args.at("--trace-logits") == "1";
        }
        if (args.count("--request") == args.count("--session-fd")) {
            throw std::runtime_error("specify exactly one of --request or --session-fd");
        }
        if (args.count("--cancel-fd")) {
            if (!args.count("--session-fd")) throw std::runtime_error("cancel-fd requires session-fd");
            cancellation.reset(new SessionCancellation(args.at("--cancel-fd")));
        }
        Json request;
        if (args.count("--session-fd")) {
            session.reset(new SessionSocket(args.at("--session-fd")));
        } else {
            auto path = fs::path(args.at("--request"));
            if (fs::file_size(path) > 1024 * 1024) {
                throw std::runtime_error("generation request exceeds 1 MiB");
            }
            std::ifstream file(path);
            std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>()), error;
            request = Json::parse(text, error);
            if (!file || !error.empty() || !request.is_object()) {
                throw std::runtime_error("invalid generation JSON: " + error);
            }
        }

        ProcessGroupOptions options;
        options.cudaGraph = args.count("--cuda-graph") && ParseCudaGraph(args.at("--cuda-graph"));
        options.customAllReduce = args.count("--custom-allreduce") && ParseCustomAllReduce(args.at("--custom-allreduce"));
        options.prefixCache = args.count("--prefix-cache") && ParsePrefixCache(args.at("--prefix-cache"));
        options.pageSize = ParsePagedSize(args, "--page-size");
        options.cacheTokens = ParsePagedSize(args, "--tokens");
        report["execution"] = options.cudaGraph ? "decode_cuda_graph" : "eager";
        options.workerPath = fs::absolute(args.at("--worker")).string();
        options.operationTimeoutMs = options.shutdownTimeoutMs = 30000;
        auto devices = args.count("--devices") ? args.at("--devices") : "0,1";
        if (devices.empty() || devices.back() == ',') throw std::runtime_error("invalid devices");
        std::istringstream stream(devices);
        for (std::string item; std::getline(stream, item, ',');) {
            if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos) {
                throw std::runtime_error("invalid device index");
            }
            options.devices.push_back(std::stoi(item));
        }
        group.Start(options);
        Json::array workers;
        for (const auto &worker : group.Workers()) {
            workers.push_back(Json::object{{"rank", worker.rank}, {"device", worker.device}, {"pid", worker.pid},
                {"gpu", worker.deviceName}, {"cuda_runtime_version", worker.cudaRuntimeVersion}, {"nccl_version", worker.ncclVersion}});
        }
        report["workers"] = workers;
        const auto model = fs::absolute(args.at("--model")).string();
        if (maxTensorBytes)
            group.LoadQwen3(model, maxTensorBytes);
        else
            group.LoadQwen3(model);
        if (session) {
            Serve(group, *session, trace, report, cancellation.get());
        } else {
            Generate(group, request, trace, report);
            group.UnloadQwen3();
            report["cache_after_unload"] = EmptyCache(group);
            report["graph_after_unload"] = GraphState(group);
            group.Stop();
            if (!group.LastError().empty() || !group.Workers().empty()) {
                throw std::runtime_error("generation shutdown failed: " + group.LastError());
            }
            report["shutdown_complete"] = true;
            report["status"] = "PASS";
        }
    } catch (const std::exception &error) {
        report["status"] = "FAIL";
        report["error"] = error.what();
        report["group_failed"] = group.State() == ProcessGroupState::Failed;
        auto previous = group.LastError();
        try {
            bool cacheClean = true;
            if (group.State() == ProcessGroupState::Ready) {
                try {
                    report["cache_after_error"] = EmptyCache(group);
                } catch (const std::exception &cleanup) {
                    cacheClean = false;
                    report["request_cleanup_error"] = cleanup.what();
                }
            }
            group.Stop();
            if (!cacheClean || group.State() != ProcessGroupState::Stopped || !group.Workers().empty() || group.LastError() != previous) {
                throw std::runtime_error("generation cleanup failed: " + group.LastError());
            }
            report["shutdown_complete"] = true;
        } catch (const std::exception &cleanup) {
            report["shutdown_complete"] = false;
            report["cleanup_error"] = cleanup.what();
        }
    }
    if (!report.count("steps")) report["steps"] = Json::array{};
    std::cout << Json(report).dump() << std::endl;
    return report["status"].string_value() == "PASS" ? 0 : 1;
}
