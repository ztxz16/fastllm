#pragma once

#include "mapped.h"
#include "shape.h"
#include "nano.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastllm::mistral5 {

inline void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

inline void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
inline void require(bool value, const std::string &message) {
    if (!value) throw std::runtime_error("Nano: " + message);
}

class DeviceGuard {
    int original;
public:
    explicit DeviceGuard(int device) {
        check(cudaGetDevice(&original));
        check(cudaSetDevice(device));
    }
    ~DeviceGuard() { cudaSetDevice(original); }
};

// A null destination binds lazy launch stubs without executing the probe.
template<class Submit>
void captureGraph(cudaStream_t stream, cudaGraphExec_t *out, Submit submit) {
    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        submit();
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
    }
    check(cudaStreamEndCapture(stream, &graph));
    auto status = out ? cudaGraphInstantiate(out, graph, 0) : cudaSuccess;
    auto cleanup = cudaGraphDestroy(graph);
    check(status);
    check(cleanup);
}

struct Graph {
    cudaGraphExec_t executable = nullptr;
    Graph() = default;
    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    Graph(Graph &&other) noexcept : executable(other.executable) { other.executable = nullptr; }
    ~Graph() { if (executable) cudaGraphExecDestroy(executable); }
};

struct SideStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;

    SideStream() = default;
    SideStream(const SideStream &) = delete;
    SideStream &operator=(const SideStream &) = delete;
    // TP transfer streams share the owning rank's ready event.
    void initTransfer() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    void init() {
        initTransfer();
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    template<class Fn>
    void fork(cudaStream_t s, Fn submit) {
        check(cudaEventRecord(ready, s));
        check(cudaStreamWaitEvent(stream, ready));
        submit(stream);
        check(cudaEventRecord(done, stream));
    }
    void join(cudaStream_t s) const { check(cudaStreamWaitEvent(s, done)); }
    void close() {
        if (stream) cudaStreamDestroy(stream);
        if (ready) cudaEventDestroy(ready);
        if (done) cudaEventDestroy(done);
        stream = nullptr;
        ready = done = nullptr;
    }
    ~SideStream() { close(); }
};

struct Storage {
    std::vector<void *> allocations;
    std::vector<std::unique_ptr<cuda::MappedHostBuffer>> mapped;
    size_t bytes = 0, hostBytes = 0;

    cuda::MappedHostBuffer &host(size_t n, int fd = -1, size_t offset = 0, bool defer = false) {
        auto buf = std::make_unique<cuda::MappedHostBuffer>();
        auto status = buf->Allocate(n, fd, offset, defer);
        if (defer && status == cudaErrorMemoryAllocation) status = buf->Allocate(n, fd, offset);
        check(status);
        mapped.push_back(std::move(buf));
        hostBytes += n;
        return *mapped.back();
    }

    void *hostAddress(const void *device) {
        for(auto &buf : mapped) {
            if (!buf->Device()) continue;
            uintptr_t delta=uintptr_t(device)-uintptr_t(buf->Device());
            if(delta<buf->Size()) return static_cast<unsigned char *>(buf->Host())+delta;
        }
        throw std::runtime_error("unmapped host pointer");
    }

    template<class T>
    T *make(size_t count) {
        allocations.push_back(nullptr);
        check(cudaMalloc(&allocations.back(), count * sizeof(T)));
        bytes += count * sizeof(T);
        return static_cast<T *>(allocations.back());
    }

    Storage() = default;
    template<class T>
    void release(T *&ptr, size_t count) {
        for (auto &p : allocations) if (p == ptr) {
            check(cudaFree(p));
            p = nullptr;
            ptr = nullptr;
            bytes -= count * sizeof(T);
            return;
        }
        throw std::runtime_error("unknown device allocation");
    }
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    void clear() {
        for (auto p : allocations) if (p) cudaFree(p);
        allocations.clear();
        mapped.clear();
    }
    ~Storage() { clear(); }
};

} // namespace fastllm::mistral5
