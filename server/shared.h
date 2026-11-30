#pragma once
#include <nlohmann/json.hpp>
#include <atomic>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace serving {
using Json = nlohmann::ordered_json;
struct Error : std::runtime_error {
    int status;
    Error(int status, std::string message) : std::runtime_error(std::move(message)), status(status) {}
};
struct Reply {
    // A stream starts with a successful first write and ends with a final write.
    int status = 200;
    std::string data;
    bool stream = false, final = true;
};
Reply requestError(const std::string &path, int status, const std::string &reason);
struct Client {
    std::atomic<bool> cancelled{false};
    std::function<void(Reply)> send;
    std::string session, authorization, apiKey;
};
using ClientPtr = std::shared_ptr<Client>;
Json readJson(const std::string &file);
std::string readFile(const std::string &file);
struct Options {
    std::string model, name, role = "standalone", host = "0.0.0.0", key;
    Json values = Json::object(), pd, replicas;
    unsigned short port = 8080;
    bool thinking = true;
    static constexpr int pdRequestTimeoutSeconds = 10800, maxQueue = 65536;
    int workers = 4, queue = 256, requestTimeoutSeconds = 3600, tokenizerCacheMiB = 256;
    std::string get(const std::string &key, std::string fallback = {}) const;
    int number(const std::string &key, int fallback) const;
};
int pdReplicaCapacity(const Json &replica);
Options deploymentOptions(const Json &config, const std::string &node);
Options parseOptions(int argc, char **argv);
bool boolean(const std::string &s);
using Handler = std::function<void(std::string, std::string, std::string, ClientPtr)>;
void listen(const Options &, Handler);
} // namespace serving
