#include "fastkv/fastkv.h"

// Keep ordinary FastLLM builds available on platforms without the POSIX
// transport implementation. Selecting PD fails explicitly at configuration.
namespace fastkv {
struct Service::Impl {};
Service::Service(Options) {
    throw std::runtime_error("FastKV networking currently requires a POSIX platform");
}
Service::~Service() = default;
void Service::Start(const std::string &, Handler) {
    throw std::runtime_error("FastKV transport unavailable");
}
void Service::StartAsync(const std::string &, AsyncHandler) {
    throw std::runtime_error("FastKV transport unavailable");
}
void Service::StartAsync(const std::string &, CancellableHandler, ControlHandler) {
    throw std::runtime_error("FastKV transport unavailable");
}
void Service::Stop() {}
std::string Service::Address() const {
    return {};
}
Message Service::Call(const std::string &, const Message &) {
    throw std::runtime_error("FastKV transport unavailable");
}
std::future<Message> Service::Submit(const std::string &, Message) {
    throw std::runtime_error("FastKV transport unavailable");
}
bool Service::TrySubmit(const std::string &, Message &, std::future<Message> &,
                        std::shared_ptr<Cancellation>, std::shared_ptr<void>, ReceiveTarget, ReceivePlacement) {
    throw std::runtime_error("FastKV transport unavailable");
}
bool Service::TrySubmit(const std::string &, Message &, std::future<Message> &,
                        std::shared_ptr<Cancellation>, std::shared_ptr<void>, ReceiveTarget, ReceivePlacement,
                        std::function<void()>) {
    throw std::runtime_error("FastKV transport unavailable");
}
bool Service::TrySubmit(const std::string &, Message &, std::future<Message> &,
                        std::shared_ptr<Cancellation>, std::shared_ptr<void>, ReceiveTarget, ReceivePlacement,
                        std::function<void()>, TargetReply) {
    throw std::runtime_error("FastKV transport unavailable");
}
Metrics Service::Stats() const {
    return {};
}
bool Service::HasRdma() {
    return false;
}
} // namespace fastkv
