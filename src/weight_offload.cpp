#include "weight_offload.h"
#include "weight_trace.h"
#include "json11.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace fastllm {
namespace {
void Check(cudaError_t result, const std::string &operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(operation + ": " + cudaGetErrorString(result));
}

bool Matches(const std::string &name, const std::string &filter) {
    return ("." + name + ".").find("." + filter + ".") != std::string::npos;
}

/** 一个已卸载参数的 CPU 原件及本模块可见的 GPU 地址。仅 copy 路径拥有临时 GPU 副本。 */
struct Entry {
    size_t bytes = 0;     // 此 rank 参数的大小。
    void *host = nullptr; // 本对象持有的锁页 CPU 原件。
    void *gpu = nullptr;  // UVA 映射或本轮 copy 副本。
    std::string slotKey;  // 分组预取按层内参数名、布局分池。
};

/** 同一序号上的所有布局共享事件；ready 表示本轮所有复制完成，used 保护最后一次读取。 */
struct Slot {
    int layer = -1; // 当前已入队复制的层号。
    cudaEvent_t ready = nullptr, used = nullptr; // 复制流记录 ready，计算流在最后读取后记录 used。
    std::map<std::string, void *> buffers; // 按布局分配的固定显存地址。
};
} // namespace

int WeightOffload::Layer(const std::string &name) {
    const auto parts = "." + name;
    for (const char *tag : {".layers.", ".blocks.", ".h."}) {
        size_t pos = parts.find(tag);
        if (pos == std::string::npos)
            continue;
        pos = parts.find('.', pos + 1) + 1;
        const size_t end = parts.find('.', pos);
        if (end != std::string::npos && end > pos && parts.find_first_not_of("0123456789", pos) == end)
            return std::stoi(parts.substr(pos, end - pos));
    }
    return -1;
}

/** 每个模型独占的运行状态。所有推理调用使用同一计算流，复制流仅操作固定预取槽。 */
struct WeightOffload::Impl {
    int device = 0, rank = 0; // CUDA 设备号与诊断用的本地 rank。
    size_t step = 1;          // 沿实际卸载层序列的预取距离。
    uint64_t poolBytes = 0;   // 固定槽的实际显存占用。
    bool trace = false;       // 环境显式启用时记录复制证据。
    std::string mode; // 经过校验的 copy、uva 或 prefetch。
    cudaStream_t compute = nullptr, copy = nullptr;
    std::map<std::string, Entry> entries;          // 原件从加载到模型销毁保持不变。
    std::map<int, std::vector<std::string>> names; // 每个本地层对应的权重；-1 是层外模块。
    std::vector<int> layers;                       // 升序的有效预取层。
    std::map<int, size_t> indices;                 // 层号到预取序号。
    std::vector<Slot> slots; // 启动期固定容量，推理只更新槽归属和事件。

    ~Impl() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        if (copy)
            cudaStreamSynchronize(copy);
        // 线程执行器可能由另一个线程销毁，per-thread 流句柄在析构线程上会解析为不同的流。
        if (compute == cudaStreamPerThread)
            cudaDeviceSynchronize();
        else
            cudaStreamSynchronize(compute);
        for (auto &slot : slots) {
            for (auto &pair : slot.buffers)
                if (pair.second)
                    cudaFree(pair.second);
            if (slot.used)
                cudaEventDestroy(slot.used);
            if (slot.ready)
                cudaEventDestroy(slot.ready);
        }
        for (auto &pair : entries) {
            if (mode == "copy" && pair.second.gpu)
                cudaFree(pair.second.gpu);
            if (pair.second.host)
                cudaFreeHost(pair.second.host);
        }
        if (copy)
            cudaStreamDestroy(copy);
        cudaSetDevice(previous);
    }

    void Log(const char *event, const std::string &name, const Entry &entry, void *ptr) const {
        if (trace)
            WriteWeightTrace("[weight-offload] rank=%d mode=%s event=%s name=%s bytes=%zu ptr=%p\n", rank,
                             mode.c_str(), event, name.c_str(), entry.bytes, ptr);
    }

    void Schedule(size_t index) {
        const int layer = layers.at(index);
        auto &slot = slots.at(index % step);
        if (slot.layer == layer)
            return;
        if (slot.layer >= 0)
            Check(cudaStreamWaitEvent(copy, slot.used, 0), "prefetch wait for reader");
        for (const auto &name : names.at(layer)) {
            auto &entry = entries.at(name);
            void *ptr = slot.buffers.at(entry.slotKey);
            Check(cudaMemcpyAsync(ptr, entry.host, entry.bytes, cudaMemcpyHostToDevice, copy), name);
            Log("h2d", name, entry, ptr);
        }
        Check(cudaEventRecord(slot.ready, copy), "prefetch ready");
        slot.layer = layer;
    }
};

WeightOffload::WeightOffload(const std::string &config, const std::vector<OffloadParameter> &parameters,
                             const std::vector<std::string> &globalNames, int rank, void *computeStream)
    : impl(new Impl) {
    auto &s = *impl;
    std::string error;
    const auto cfg = json11::Json::parse(config, error);
    s.mode = cfg["mode"].string_value();
    if (!error.empty() || (s.mode != "copy" && s.mode != "uva" && s.mode != "prefetch"))
        throw std::invalid_argument("unknown CPU weight offload configuration");
    Check(cudaGetDevice(&s.device), "weight offload device");
    s.compute = static_cast<cudaStream_t>(computeStream);
    s.rank = rank;
    const char *trace = std::getenv("FASTLLM_WEIGHT_OFFLOAD_TRACE");
    s.trace = trace && std::string(trace) == "1";
    int n = cfg["group"].int_value(), m = cfg["count"].int_value();
    uint64_t total = 0, budget = 0;
    std::vector<std::string> filters;
    if (s.mode == "prefetch") {
        int step = cfg["step"].int_value();
        if (n <= 0 || m <= 0 || m > n || step <= 0)
            throw std::invalid_argument("invalid offload group/step");
        s.step = step;
    } else {
        const auto value = cfg["budget"].string_value();
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("invalid CPU offload byte budget");
        budget = std::stoull(value);
        for (const auto &item : cfg["params"].array_items()) {
            const auto &filter = item.string_value();
            if (filter.empty() || std::none_of(globalNames.begin(), globalNames.end(),
                                               [&](const std::string &name) { return Matches(name, filter); }))
                throw std::invalid_argument("--cpu-offload-params has no match: " + filter);
            filters.push_back(filter);
        }
    }
    if (s.mode == "uva") {
        cudaDeviceProp properties{};
        Check(cudaGetDeviceProperties(&properties, s.device), "--offload-backend uva device");
        if (!properties.unifiedAddressing || !properties.canMapHostMemory)
            throw std::runtime_error("--offload-backend uva requires mapped host memory");
    }

    std::map<std::string, size_t> layouts;
    for (const auto &p : parameters) {
        const int layer = Layer(p.name);
        if (s.mode == "prefetch") {
            if (layer < 0 || layer % n < n - m)
                continue;
        } else if (total >= budget ||
                   (!filters.empty() && std::none_of(filters.begin(), filters.end(),
                                                     [&](const std::string &f) { return Matches(p.name, f); })))
            continue;
        if (!p.bytes || s.entries.count(p.name))
            continue;
        if (p.bytes > std::numeric_limits<size_t>::max() || total > UINT64_MAX - p.bytes)
            throw std::overflow_error("CPU weight offload size overflow");
        auto &entry = s.entries[p.name];
        entry.bytes = p.bytes;
        Check(
            cudaHostAlloc(&entry.host, entry.bytes, s.mode == "uva" ? cudaHostAllocMapped : cudaHostAllocDefault),
            (s.mode == "uva" ? "--offload-backend uva" : s.mode) + " host allocation: " + p.name);
        if (s.mode == "uva") {
            Check(cudaHostGetDevicePointer(&entry.gpu, entry.host, 0), "--offload-backend uva: " + p.name);
            s.Log("mapped", p.name, entry, entry.gpu);
        }
        if (s.mode == "prefetch") {
            auto pos = p.name.find("." + std::to_string(layer) + ".");
            entry.slotKey = p.name.substr(pos + std::to_string(layer).size() + 2) + ":" + p.layout + ":" +
                            std::to_string(p.bytes);
            layouts[entry.slotKey] = entry.bytes;
        }
        s.names[layer].push_back(p.name);
        total += p.bytes;
        s.Log("host", p.name, entry, entry.host);
    }
    if (s.mode != "prefetch" || s.names.empty())
        return;
    Check(cudaStreamCreateWithFlags(&s.copy, cudaStreamNonBlocking), "create prefetch stream");
    for (auto &item : s.names) {
        s.indices[item.first] = s.layers.size();
        s.layers.push_back(item.first);
    }
    size_t freeBytes = 0, totalBytes = 0;
    Check(cudaMemGetInfo(&freeBytes, &totalBytes), "prefetch GPU capacity");
    size_t slotBytes = 0;
    for (const auto &layout : layouts) {
        if (layout.second > freeBytes - slotBytes)
            throw std::runtime_error("prefetch GPU slot: out of memory");
        slotBytes += layout.second;
    }
    if (s.trace)
        WriteWeightTrace("[weight-capacity] rank=%d mode=prefetch step=%zu slot_bytes=%zu free=%zu\n",
                         s.rank, s.step, slotBytes, freeBytes);
    if (slotBytes && s.step > freeBytes / slotBytes)
        throw std::runtime_error("prefetch GPU slots: out of memory for step=" + std::to_string(s.step));

    s.slots.resize(s.step);
    for (auto &slot : s.slots) {
        Check(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming), "create prefetch event");
        Check(cudaEventCreateWithFlags(&slot.used, cudaEventDisableTiming), "create consumed event");
        for (auto &layout : layouts) {
            Check(cudaMalloc(&slot.buffers[layout.first], layout.second), "prefetch GPU slot: " + layout.first);
            s.poolBytes += layout.second;
        }
    }
    if (s.trace)
        WriteWeightTrace("[weight-pool] rank=%d bytes=%llu\n", s.rank,
                         static_cast<unsigned long long>(s.poolBytes));
}

WeightOffload::~WeightOffload() = default;
uint64_t WeightOffload::PoolBytes() const { return impl->poolBytes; }

void *WeightOffload::Host(const std::string &name) const {
    auto it = impl->entries.find(name);
    return it == impl->entries.end() ? nullptr : it->second.host;
}

void WeightOffload::Start() {
    for (size_t i = 0; i < std::min(impl->step, impl->layers.size()); ++i)
        impl->Schedule(i);
}

void WeightOffload::Begin(int layer) {
    auto &s = *impl;
    auto it = s.indices.find(layer);
    if (it == s.indices.end())
        return;
    s.Schedule(it->second);
    if (s.trace)
        WriteWeightTrace("[weight-layer] rank=%d begin=%d slot=%zu\n", s.rank, layer, it->second % s.step);
    Check(cudaStreamWaitEvent(s.compute, s.slots[it->second % s.step].ready, 0), "wait for prefetched layer");
}

void *WeightOffload::Acquire(const std::string &name) {
    auto &s = *impl;
    auto it = s.entries.find(name);
    if (it == s.entries.end())
        return nullptr;
    auto &e = it->second;
    void *ptr = e.gpu;
    // 仅在诊断时采集当前模块的实际余量，包含此前已分配的常驻权重和工作区。
    if (s.trace && (s.mode == "uva" || (s.mode == "copy" && !ptr))) {
        size_t freeBytes = 0, totalBytes = 0;
        Check(cudaMemGetInfo(&freeBytes, &totalBytes), "weight capacity: " + name);
        WriteWeightTrace("[weight-capacity] rank=%d mode=%s name=%s bytes=%zu free=%zu\n",
                         s.rank, s.mode.c_str(), name.c_str(), e.bytes, freeBytes);
    }
    if (s.mode == "prefetch") {
        auto &slot = s.slots[s.indices.at(Layer(name)) % s.step];
        if (slot.layer != Layer(name))
            throw std::logic_error("wrong prefetch slot: " + name);
        ptr = slot.buffers.at(e.slotKey);
    } else if (s.mode == "copy" && !ptr) {
        const auto allocated = cudaMalloc(&e.gpu, e.bytes);
        if (s.trace)
            WriteWeightTrace("[weight-allocation] rank=%d name=%s bytes=%zu result=%d\n",
                             s.rank, name.c_str(), e.bytes, static_cast<int>(allocated));
        Check(allocated, "copy GPU allocation: " + name);
        const auto copied = cudaMemcpyAsync(e.gpu, e.host, e.bytes, cudaMemcpyHostToDevice, s.compute);
        if (copied != cudaSuccess) {
            cudaFree(e.gpu);
            e.gpu = nullptr;
            Check(copied, "copy GPU transfer: " + name);
        }
        ptr = e.gpu;
        s.Log("h2d", name, e, ptr);
    }
    s.Log("use", name, e, ptr);
    return ptr;
}

void WeightOffload::Finish(int layer) {
    auto &s = *impl;
    auto names = s.names.find(layer);
    if (names == s.names.end())
        return;
    if (s.mode == "copy") {
        for (const auto &name : names->second) {
            auto &entry = s.entries.at(name);
            if (!entry.gpu)
                continue;
            Check(cudaFree(entry.gpu), "release copy: " + name);
            entry.gpu = nullptr;
        }
    } else if (s.mode == "prefetch") {
        size_t index = s.indices.at(layer);
        auto &slot = s.slots[index % s.step];
        Check(cudaEventRecord(slot.used, s.compute), "prefetch last use");
        if (s.trace)
            WriteWeightTrace("[weight-layer] rank=%d end=%d slot=%zu\n", s.rank, layer, index % s.step);
        size_t next = index + s.step;
        // 跨轮按槽回到第一个拥有者。同一层独占槽时也重新准备下一轮。
        if (next >= s.layers.size())
            next = index % s.step;
        if (s.layers[next] == layer) {
            Check(cudaStreamWaitEvent(s.copy, slot.used, 0), "wait before same-layer prefetch");
            slot.layer = -1;
        }
        s.Schedule(next);
    }
}
} // namespace fastllm
