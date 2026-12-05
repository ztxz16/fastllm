#pragma once
#include "fastkv/fastkv.h"
#include <condition_variable>
#include <deque>
#include <thread>

namespace fastkv {
using Deadline = std::chrono::steady_clock::time_point;
struct Socket {
    int fd = -1;
    const std::atomic<bool> *stopped = nullptr;
    std::shared_ptr<Cancellation> cancellation;
    explicit Socket(int fd = -1, const std::atomic<bool> *stopped = nullptr) : fd(fd), stopped(stopped) {}
    ~Socket();
    Socket(Socket &&s) noexcept : fd(s.fd), stopped(s.stopped), cancellation(std::move(s.cancellation)) { s.fd = -1; }
    Socket &operator=(Socket &&s) noexcept;
    Socket(const Socket &) = delete;
    void Send(const void *p, size_t n, Deadline deadline) const;
    void Receive(void *p, size_t n, Deadline deadline) const;
    void SendFrame(const Bytes &bytes, Deadline deadline) const;
    Bytes ReceiveFrame(size_t limit, Deadline deadline) const;
    void CheckRunning(Deadline deadline) const;
};

class Pool {
  public:
    Pool(int count, int capacity);
    ~Pool();
    bool TryEnqueue(std::function<void()> task);
    void Stop();

  private:
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> queue;
    std::vector<std::thread> workers;
    size_t capacity;
    bool stop = false;
};

class RdmaConnection {
  public:
    virtual ~RdmaConnection() = default;
    virtual void Send(const Socket &, const std::vector<Buffer> &payloads,
                      const std::vector<size_t> &spanSizes, BufferPool &windows, Deadline) = 0;
    virtual void Receive(const Socket &, const std::vector<Buffer> &, Deadline,
                         const std::function<std::shared_ptr<void>(uint64_t)> &acquireDevice = {}) = 0;
    // Only after payload ACK and all writes are complete; errors tear down QPs.
    virtual void Complete() = 0;
};
enum class RdmaWire { Classic, Mesh };
// Only a recognized peer preamble can request a new connection. No payload has been sent.
struct RdmaWireMismatch : std::runtime_error {
    explicit RdmaWireMismatch(RdmaWire wire) : std::runtime_error("FastKV: RDMA wire format changed"), wire(wire) {}
    RdmaWire wire;
};
std::unique_ptr<RdmaConnection> ConnectRdma(const Socket &, const Options &, Deadline, bool server, RdmaWire);
bool RdmaAvailable();
void Require(bool condition, const char *message);
size_t CheckedAdd(size_t a, size_t b);
size_t CheckedMul(size_t a, size_t b);
} // namespace fastkv
