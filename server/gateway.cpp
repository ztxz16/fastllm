#include "service.h"
#include <curl/curl.h>
#include <algorithm>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace serving {
namespace {
struct Replica {
    std::string url;
    size_t capacity, active = 0;
    bool healthy = false, probing = false;
};
struct Control {
    ClientPtr client;
    bool cancel = false, matched = false;
    size_t remaining = 0;
    int failure = 0;
    Json rows = Json::array(), answer;
    void received(int code, const std::string &data) {
        auto object = Json::parse(data, nullptr, false);
        if (code == 200 && object.is_object()) {
            if (cancel) {
                matched = true;
                answer = object;
            } else if (object.contains("active_conversations") && object["active_conversations"].is_array())
                for (auto &row : object["active_conversations"])
                    rows.push_back(std::move(row));
            else
                failure = 502;
        } else if (!cancel || code != 404)
            failure = code >= 400 ? code : 502;
        if (--remaining || client->cancelled)
            return;
        if (matched)
            client->send({200, answer.dump()});
        else if (failure)
            client->send({failure, R"({"error":"Decode control request failed"})"});
        else if (cancel)
            client->send({404, R"({"error":"Unknown conversation"})"});
        else
            client->send({200, Json({{"count", rows.size()}, {"active_conversations", rows}}).dump()});
    }
};
struct Transfer {
    CURL *easy = nullptr;
    curl_slist *headers = nullptr;
    ClientPtr client;
    std::string path, method, body, received;
    size_t replica = 0;
    bool probe = false, stream = false, sent = false;
    std::shared_ptr<Control> control;
    ~Transfer() {
        if (easy)
            curl_easy_cleanup(easy);
        curl_slist_free_all(headers);
    }
    int status() const {
        long code = 0;
        curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &code);
        return int(code);
    }
};
size_t header(char *ptr, size_t size, size_t n, void *data) {
    auto &t = *static_cast<Transfer *>(data);
    std::string line(ptr, size * n);
    std::transform(line.begin(), line.end(), line.begin(), [](unsigned char c) { return std::tolower(c); });
    if (line.rfind("http/", 0) == 0)
        t.stream = false;
    else if (line.rfind("content-type:", 0) == 0)
        t.stream = !t.probe && !t.control && t.status() >= 200 && t.status() < 300 &&
                   line.find("text/event-stream") != std::string::npos;
    else if (line == "\r\n" && t.stream && !t.sent && !t.client->cancelled) {
        t.client->send({t.status(), {}, true, false});
        t.sent = true;
    }
    return size * n;
}
size_t bytes(char *ptr, size_t size, size_t n, void *data) {
    auto &t = *static_cast<Transfer *>(data);
    size_t count = size * n;
    if (t.probe)
        return count;
    if (t.client->cancelled)
        return 0;
    if (t.stream) {
        t.client->send({t.status(), std::string(ptr, count), true, false});
        t.sent = true;
    } else {
        if (t.received.size() + count > 32 * 1024 * 1024)
            return 0;
        t.received.append(ptr, count);
    }
    return count;
}
class Router {
    std::vector<Replica> replicas;
    std::deque<std::unique_ptr<Transfer>> incoming;
    std::map<CURL *, std::unique_ptr<Transfer>> active;
    std::mutex mutex;
    std::atomic<bool> stopping{false};
    CURLM *multi;
    std::thread worker;
    size_t limit;
    long requestTimeoutSeconds;
    void start(std::unique_ptr<Transfer> t) {
        auto &rep = replicas[t->replica];
        t->easy = curl_easy_init();
        if (!t->easy)
            throw std::runtime_error("curl initialization failed");
        auto *easy = t->easy;
        curl_easy_setopt(easy, CURLOPT_URL, (rep.url + t->path).c_str());
        curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT_MS, 2000L);
        curl_easy_setopt(easy, CURLOPT_TIMEOUT, t->probe ? 2L : requestTimeoutSeconds);
        curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, bytes);
        curl_easy_setopt(easy, CURLOPT_WRITEDATA, t.get());
        curl_easy_setopt(easy, CURLOPT_HEADERFUNCTION, header);
        curl_easy_setopt(easy, CURLOPT_HEADERDATA, t.get());
        if (!t->probe) {
            t->headers = curl_slist_append(t->headers, "Content-Type: application/json");
            for (auto &kv :
                 std::vector<std::pair<std::string, std::string>>{{"X-Session-ID", t->client->session},
                                                                  {"Authorization", t->client->authorization},
                                                                  {"X-API-Key", t->client->apiKey}})
                if (!kv.second.empty())
                    t->headers = curl_slist_append(t->headers, (kv.first + ": " + kv.second).c_str());
            curl_easy_setopt(easy, CURLOPT_HTTPHEADER, t->headers);
            if (t->method == "POST") {
                curl_easy_setopt(easy, CURLOPT_POSTFIELDS, t->body.data());
                curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(t->body.size()));
            }
        }
        if (curl_multi_add_handle(multi, easy) != CURLM_OK)
            throw std::runtime_error("Cannot start upstream request");
        if (t->probe)
            rep.probing = true;
        else if (!t->control)
            ++rep.active;
        active.emplace(easy, std::move(t));
    }
    void finish(CURL *easy, CURLcode result) {
        auto it = active.find(easy);
        if (it == active.end())
            return;
        auto &t = *it->second;
        auto &rep = replicas[t.replica];
        if (t.probe) {
            rep.healthy = result == CURLE_OK && t.status() == 200;
            rep.probing = false;
        } else {
            if (!t.control)
                --rep.active;
            if (!t.client->cancelled) {
                if (t.control)
                    t.control->received(result == CURLE_OK ? t.status() : 502, t.received);
                else if (result != CURLE_OK) {
                    if (t.sent)
                        t.client->send({200,
                                        "event: error\ndata: {\"error\":{\"message\":\"Upstream stream "
                                        "interrupted\"}}\n\n",
                                        true, true});
                    else
                        t.client->send({502, R"({"error":"Upstream transfer failed"})"});
                } else
                    t.client->send({t.status(), std::move(t.received), t.stream, true});
            }
        }
        curl_multi_remove_handle(multi, easy);
        active.erase(it);
    }
    void run() {
        auto probeAt = std::chrono::steady_clock::time_point{};
        while (!stopping) {
            auto now = std::chrono::steady_clock::now();
            if (now >= probeAt) {
                for (size_t i = 0; i < replicas.size(); ++i)
                    if (!replicas[i].probing) {
                        auto t = std::make_unique<Transfer>();
                        t->replica = i;
                        t->path = "/health";
                        t->probe = true;
                        start(std::move(t));
                    }
                probeAt = now + std::chrono::seconds(2);
            }
            std::deque<std::unique_ptr<Transfer>> work;
            {
                std::lock_guard<std::mutex> lock(mutex);
                work.swap(incoming);
            }
            for (auto &t : work) {
                if (t->client->cancelled)
                    continue;
                auto startAt = std::hash<std::string>{}(t->client->session) % replicas.size();
                size_t best = replicas.size();
                for (size_t k = 0; k < replicas.size(); ++k) {
                    size_t i = (startAt + k) % replicas.size();
                    auto &r = replicas[i];
                    if (!r.healthy || r.active >= r.capacity)
                        continue;
                    if (best == replicas.size() ||
                        r.active * replicas[best].capacity < replicas[best].active * r.capacity)
                        best = i;
                    if (!t->client->session.empty())
                        break;
                }
                if (t->path == "/health" || t->path == "/ready" || t->path == "/healthz") {
                    bool healthy = std::any_of(replicas.begin(), replicas.end(),
                                               [](const Replica &r) { return r.healthy; });
                    t->client->send({healthy ? 200 : 503,
                                     healthy ? R"({"status":"ok"})" : R"({"status":"unavailable"})"});
                    continue;
                }
                if ((t->path == "/v1/active_conversations" && t->method == "GET") ||
                    (t->path == "/v1/cancel" && t->method == "POST")) {
                    auto group = std::make_shared<Control>();
                    group->client = t->client;
                    group->cancel = t->method == "POST";
                    if (active.size() + replicas.size() > limit + 2 * replicas.size()) {
                        t->client->send({429, R"({"error":"Control queue full"})"});
                        continue;
                    }
                    for (size_t i = 0; i < replicas.size(); ++i) {
                        if (!replicas[i].healthy)
                            continue;
                        auto copy = std::make_unique<Transfer>();
                        copy->replica = i;
                        copy->method = t->method;
                        copy->client = t->client;
                        copy->path = t->path;
                        copy->body = t->body;
                        copy->control = group;
                        ++group->remaining;
                        start(std::move(copy));
                    }
                    if (!group->remaining)
                        t->client->send({503, R"({"error":"No healthy decode replica"})"});
                    continue;
                }
                if (best == replicas.size()) {
                    t->client->send({503, R"({"error":"No available decode replica"})"});
                    continue;
                }
                t->replica = best;
                start(std::move(t));
            }
            int running = 0;
            curl_multi_perform(multi, &running);
            int left = 0;
            while (auto *msg = curl_multi_info_read(multi, &left))
                if (msg->msg == CURLMSG_DONE)
                    finish(msg->easy_handle, msg->data.result);
            std::vector<CURL *> cancelled;
            for (auto &kv : active)
                if (!kv.second->probe && kv.second->client->cancelled)
                    cancelled.push_back(kv.first);
            for (auto *easy : cancelled)
                finish(easy, CURLE_ABORTED_BY_CALLBACK);
            curl_multi_poll(multi, nullptr, 0, 100, nullptr);
        }
        while (!active.empty())
            finish(active.begin()->first, CURLE_ABORTED_BY_CALLBACK);
    }

  public:
    explicit Router(const Options &opt) : multi(curl_multi_init()), limit(opt.queue), requestTimeoutSeconds(opt.requestTimeoutSeconds) {
        if (!multi)
            throw std::runtime_error("Cannot create gateway");
        for (const auto &r : opt.replicas) {
            auto url = r.at("url").get<std::string>();
            while (!url.empty() && url.back() == '/')
                url.pop_back();
            auto cap = pdReplicaCapacity(r);
            if (!(url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0))
                throw std::invalid_argument("Invalid decode endpoint");
            replicas.push_back({url, size_t(cap)});
        }
        if (replicas.empty())
            throw std::invalid_argument("Gateway requires decode replicas");
        worker = std::thread([this] { run(); });
    }
    ~Router() {
        stopping = true;
        curl_multi_wakeup(multi);
        worker.join();
        curl_multi_cleanup(multi);
    }
    void route(std::string method, std::string path, std::string body, ClientPtr c) {
        auto t = std::make_unique<Transfer>();
        t->method = std::move(method);
        t->path = std::move(path);
        t->body = std::move(body);
        t->client = c;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (incoming.size() >= limit) {
                c->send({429, R"({"error":"Gateway queue full"})"});
                return;
            }
            incoming.emplace_back(std::move(t));
        }
        curl_multi_wakeup(multi);
    }
};
} // namespace
Handler gateway(const Options &opt) {
    auto router = std::make_shared<Router>(opt);
    return [router](auto method, auto path, auto body, auto client) {
        router->route(std::move(method), std::move(path), std::move(body), std::move(client));
    };
}
} // namespace serving
