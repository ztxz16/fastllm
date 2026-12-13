#include "paged_expert_weights.h"
#include "weight_trace.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fastllm {
namespace {
namespace fs = std::filesystem;
void Cuda(cudaError_t err, const char *what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
uint64_t Add(uint64_t a, uint64_t b) {
    if (b > uint64_t(INT64_MAX) || a > uint64_t(INT64_MAX) - b)
        throw std::overflow_error("paged expert storage size");
    return a + b;
}
uint64_t Mul(uint64_t a, uint64_t b) {
    if (b && a > uint64_t(INT64_MAX) / b)
        throw std::overflow_error("paged expert storage size");
    return a * b;
}
uint64_t AvailableHost(bool audit) {
    std::ifstream info("/proc/meminfo");
    std::string key, line;
    uint64_t available = 0;
    while (info >> key) {
        if (key == "MemAvailable:") {
            info >> available;
            break;
        }
        std::getline(info, line);
    }
    if (!available)
        throw std::runtime_error("set --paged-experts-host-memory-gb: missing MemAvailable");
    available = Mul(available, 1024);
    if (audit)
        WriteWeightTrace("[page-audit] host available=%llu\n", static_cast<unsigned long long>(available));
    // 容器的限制可能位于本 cgroup 的任一祖先。读取 v2 和 v1 的剩余额度。
    std::ifstream groups("/proc/self/cgroup");
    if (!groups)
        throw std::runtime_error("set --paged-experts-host-memory-gb: missing /proc/self/cgroup");
    while (std::getline(groups, line)) {
        size_t a = line.find(':'), b = line.find(':', a + 1);
        if (a == std::string::npos || b == std::string::npos)
            continue;
        auto controllers = line.substr(a + 1, b - a - 1);
        bool v2 = controllers.empty();
        if (!v2 && ("," + controllers + ",").find(",memory,") == std::string::npos)
            continue;
        fs::path root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        fs::path dir = root / fs::path(line.substr(b + 1)).lexically_normal().relative_path();
        // cgroup namespace 可能只挂载当前容器的根，宿主路径在挂载点内不可见。
        if (!fs::is_directory(dir))
            dir = root;
        if (!fs::is_directory(root))
            throw std::runtime_error("set --paged-experts-host-memory-gb: missing cgroup mount");
        for (;;) {
            std::string limit;
            auto limitPath = dir / (v2 ? "memory.max" : "memory.limit_in_bytes");
            if (!fs::exists(limitPath) && (!v2 || dir != root))
                throw std::runtime_error("set --paged-experts-host-memory-gb: missing " + limitPath.string());
            if (fs::exists(limitPath) && !(std::ifstream(limitPath) >> limit))
                throw std::runtime_error("set --paged-experts-host-memory-gb: cannot read " + limitPath.string());
            if (!limit.empty() && limit != "max") {
                uint64_t used;
                if (!(std::ifstream(dir / (v2 ? "memory.current" : "memory.usage_in_bytes")) >> used))
                    throw std::runtime_error("set --paged-experts-host-memory-gb: missing cgroup usage");
                uint64_t max = std::stoull(limit);
                if (audit)
                    WriteWeightTrace("[page-audit] cgroup limit=%llu used=%llu\n",
                                     static_cast<unsigned long long>(max), static_cast<unsigned long long>(used));
                available = std::min(available, max > used ? max - used : 0);
            }
            if (dir == root || dir == dir.root_path())
                break;
            dir = dir.parent_path();
        }
    }
    return available;
}
void Transfer(int fd, bool write, uint64_t offset, void *data, size_t bytes) {
    auto p = static_cast<char *>(data);
    while (bytes) {
        size_t chunk = std::min<size_t>(bytes, 1u << 30);
        ssize_t done = write ? ::pwrite(fd, p, chunk, offset) : ::pread(fd, p, chunk, offset);
        if (done < 0 && errno == EINTR)
            continue;
        if (done <= 0)
            throw std::runtime_error(std::string("expert disk ") + (write ? "write" : "read") + " failed at " +
                                     std::to_string(offset));
        offset += done;
        p += done;
        bytes -= done;
    }
}
/** 缓存行只含一个专家的全部权重，id 为 -1 表示尚未填入。age 由本层使用序列更新。 */
struct Row {
    void *ptr = nullptr; // 构造时取得的 CPU 锁页行或 GPU 槽地址。
    int id = -1;         // 当前专家编号，-1 表示空槽。
    uint64_t age = 0;    // 最近访问的层内序号，用于 LRU。
};
/** 每层相同布局的专家共用 rowBytes 字节。diskBase 是该层在缓存文件内的起点。 */
struct LayerCache {
    uint64_t rowBytes = 0; // 单个专家的完整推理布局字节数。
    uint64_t diskBase = 0; // 专家 0 在缓存文件内的起始字节。
    uint64_t clock = 0;    // 访问或装入时递增的层内序号。
    std::vector<Row> cpu;  // 本层锁页主机行，容量由 CPU 总预算确定。
    std::vector<Row> gpu;  // 初始化时固定容量和设备地址，推理中只替换内容。
};
/** 专家参数在连续行中的位置，初始化完成后不可变。 */
struct Slice {
    int layer, expert;    // 此参数所属模型层和逻辑专家编号。
    size_t offset, bytes; // 参数在完整专家行中的起始字节和长度。
};
Row *Find(std::vector<Row> &rows, int id) {
    for (auto &r : rows)
        if (r.id == id)
            return &r;
    return nullptr;
}
Row &Victim(std::vector<Row> &rows, const std::vector<int> &keep, size_t begin, size_t end) {
    Row *best = nullptr;
    for (auto &r : rows) {
        if (r.id < 0)
            return r;
        if (end > begin && std::find(keep.begin() + begin, keep.begin() + end, r.id) != keep.begin() + end)
            continue;
        if (!best || r.age < best->age)
            best = &r;
    }
    if (!best)
        throw std::logic_error("no replaceable expert slot");
    return *best;
}
} // namespace

/** 单卡模型拥有的分页状态。构造失败及正常退出都回收缓冲区、文件和发布锁。 */
struct PagedExpertWeights::Impl {
    cudaStream_t stream = nullptr;        // 所有推理和搬运使用同一计算流。
    int device = 0, experts = 0;          // 所属 CUDA 设备和每层的逻辑专家数。
    uint64_t gpuBytes = 0, fileBytes = 0; // 固定 GPU 槽和完整专家集合的字节数。
    bool disk = false;                    // 只对启用磁盘层的实例打开缓存文件。
    bool restored = false;                // 完整缓存命中后跳过源专家 payload 读取。
    bool trace = false;                   // 显式启用时记录路由、换入和淘汰事件。
    bool audit = false;                   // 仅诊断时同步读回实际槽内容和路由索引，默认关闭。
    std::vector<LayerCache> layers;       // 以模型层号索引每层缓存。
    std::map<std::string, Slice> slices;  // 最终参数名到只读行内布局的映射。
    fs::path path, temp;                  // 发布路径和构建时的私有文件。
    int fd = -1, lock = -1;               // 只在首次构建/发布期间持有排他锁。

    ~Impl() {
        int prev = 0;
        if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
            cudaStreamSynchronize(stream);
            for (auto &l : layers) {
                for (auto &r : l.gpu)
                    if (r.ptr)
                        cudaFree(r.ptr);
                for (auto &r : l.cpu)
                    if (r.ptr)
                        cudaFreeHost(r.ptr);
            }
            cudaSetDevice(prev);
        }
        if (fd >= 0)
            close(fd);
        if (!temp.empty())
            unlink(temp.c_str());
        if (lock >= 0)
            close(lock);
    }

    /**
     * 对完整专家行计算 FNV-1a 摘要。设备行分块读回，复用计算流等待写入完成。
     * @param stage 初始化 cpu/gpu、磁盘补入 fill 或计算前 use。
     * @param layer 当前层号。
     * @param row 指向本层主机行或设备槽的引用，调用期间不可复用。
     * @param gpu 为真时从设备槽读回，否则直接读取锁页主机行。
     */
    void TraceRow(const char *stage, int layer, const Row &row, bool gpu) const {
        const auto &l = layers.at(layer);
        const auto &rows = gpu ? l.gpu : l.cpu;
        const auto *src = static_cast<const unsigned char *>(row.ptr);
        constexpr size_t chunk = 1u << 20;
        std::vector<unsigned char> host(gpu ? std::min<size_t>(chunk, l.rowBytes) : 0);
        uint64_t hash = 14695981039346656037ull;
        for (size_t offset = 0; offset < l.rowBytes; offset += chunk) {
            size_t bytes = std::min<size_t>(chunk, l.rowBytes - offset);
            const auto *part = src + offset;
            if (gpu) {
                Cuda(cudaMemcpyAsync(host.data(), part, bytes, cudaMemcpyDeviceToHost, stream), "audit expert row");
                Cuda(cudaStreamSynchronize(stream), "audit expert contents");
                part = host.data();
            }
            for (size_t i = 0; i < bytes; ++i)
                hash = (hash ^ part[i]) * 1099511628211ull;
        }
        WriteWeightTrace("[page-audit] %s layer=%d slot=%zu expert=%d bytes=%llu ptr=%p fnv=%016llx\n",
                         stage, layer, size_t(&row - rows.data()), row.id,
                         static_cast<unsigned long long>(l.rowBytes), row.ptr, static_cast<unsigned long long>(hash));
    }

    void DiskRead(int layer, int expert, void *ptr) {
        auto &l = layers[layer];
        Transfer(fd, false, l.diskBase + expert * l.rowBytes, ptr, l.rowBytes);
        if (audit)
            WriteWeightTrace("[page-audit] read layer=%d expert=%d dst=%p\n", layer, expert, ptr);
        if (trace)
            std::fprintf(stderr, "[paged-experts] disk layer=%d expert=%d bytes=%llu\n", layer, expert,
                         static_cast<unsigned long long>(l.rowBytes));
    }
    void Upload(int layer, int id, Row &dst, const void *src) {
        auto &l = layers[layer];
        Cuda(cudaMemcpyAsync(dst.ptr, src, l.rowBytes, cudaMemcpyHostToDevice, stream), "expert H2D");
        dst.id = id;
        dst.age = ++l.clock;
        if (audit)
            WriteWeightTrace("[page-audit] upload layer=%d expert=%d src=%p dst=%p\n", layer, id, src, dst.ptr);
        if (trace)
            std::fprintf(stderr, "[paged-experts] h2d layer=%d expert=%d bytes=%llu ptr=%p\n", layer, id,
                         static_cast<unsigned long long>(l.rowBytes), dst.ptr);
    }
};

PagedExpertWeights::PagedExpertWeights(const std::string &config, const std::vector<OffloadParameter> &params,
                                       int layers, int experts, int topK, uint64_t kvReserve, void *stream)
    : impl(new Impl) {
    auto &s = *impl;
    if (layers < 1 || experts < 1 || topK < 1 || topK > experts)
        throw std::invalid_argument("expert paging requires routed MoE experts");
    s.layers.resize(layers);
    s.experts = experts;
    s.stream = static_cast<cudaStream_t>(stream);
    Cuda(cudaGetDevice(&s.device), "paged experts device");
    std::string error;
    auto cfg = json11::Json::parse(config, error);
    if (!error.empty() || cfg["mode"].string_value() != "paged" || !cfg["disk"].is_bool())
        throw std::invalid_argument("invalid paged expert configuration");
    s.disk = cfg["disk"].bool_value();
    s.trace = std::getenv("FASTLLM_WEIGHT_OFFLOAD_TRACE") &&
              std::string(std::getenv("FASTLLM_WEIGHT_OFFLOAD_TRACE")) == "1";
    s.audit = s.trace && std::getenv("FASTLLM_PAGED_EXPERT_AUDIT") &&
              std::string(std::getenv("FASTLLM_PAGED_EXPERT_AUDIT")) == "1";
    uint64_t nonpaged = 0;
    // 先按专家内参数名排序，磁盘布局独立于 checkpoint 和装载线程顺序。
    std::vector<std::map<int, std::map<std::string, OffloadParameter>>> parts(layers);
    for (auto &p : params) {
        auto marker = p.name.find(".mlp.experts.");
        if (marker == std::string::npos) {
            nonpaged = Add(nonpaged, p.bytes);
            continue;
        }
        size_t start = marker + std::string(".mlp.experts.").size(), end = p.name.find('.', start);
        int layer = WeightOffload::Layer(p.name), expert = std::stoi(p.name.substr(start, end - start));
        if (layer < 0 || layer >= layers || expert < 0 || expert >= experts || end == std::string::npos)
            throw std::invalid_argument("invalid routed expert: " + p.name);
        parts[layer][expert][p.name.substr(end + 1)] = p;
    }
    uint64_t minGPU = 0;
    for (int i = 0; i < layers; ++i) {
        auto &l = s.layers[i];
        if (parts[i].empty())
            continue;
        if (parts[i].size() != size_t(experts))
            throw std::invalid_argument("incomplete paged expert layer");
        for (auto &expert : parts[i]) {
            size_t offset = 0;
            for (auto &part : expert.second) {
                if (parts[i].at(0).at(part.first).layout != part.second.layout ||
                    parts[i].at(0).at(part.first).bytes != part.second.bytes)
                    throw std::invalid_argument("inconsistent expert layout");
                s.slices.emplace(part.second.name, Slice{i, expert.first, offset, size_t(part.second.bytes)});
                offset = Add(offset, part.second.bytes);
            }
            if (l.rowBytes && l.rowBytes != offset)
                throw std::invalid_argument("incomplete expert row");
            l.rowBytes = offset;
        }
        l.diskBase = s.fileBytes;
        s.fileBytes = Add(s.fileBytes, Mul(l.rowBytes, experts));
        minGPU = Add(minGPU, Mul(l.rowBytes, topK));
    }
    if (s.slices.empty())
        throw std::invalid_argument("no paged experts in model");
    uint64_t budget = s.fileBytes;
    if (cfg["budget"].is_string())
        budget = std::stoull(cfg["budget"].string_value());
    else if (s.disk) {
        uint64_t available = AvailableHost(s.audit);
        constexpr uint64_t reserve = 10ull << 30;
        budget = available >= s.fileBytes ? s.fileBytes : (available > reserve ? available - reserve : 0);
    }
    if (s.trace)
        std::fprintf(stderr, "[paged-experts] budget bytes=%llu full_bytes=%llu disk=%d\n",
                     static_cast<unsigned long long>(budget), static_cast<unsigned long long>(s.fileBytes),
                     int(s.disk));
    if (!s.disk && budget < s.fileBytes)
        throw std::runtime_error("insufficient --paged-experts-host-memory-gb");
    size_t free = 0, total = 0;
    Cuda(cudaMemGetInfo(&free, &total), "paged experts capacity");
    if (s.audit)
        WriteWeightTrace("[page-audit] capacity free=%zu nonpaged=%llu minimum=%llu kv=%llu\n", free,
                         static_cast<unsigned long long>(nonpaged), static_cast<unsigned long long>(minGPU),
                         static_cast<unsigned long long>(kvReserve));
    if (free < nonpaged || free - nonpaged < minGPU)
        throw std::runtime_error("insufficient GPU expert slots");
    uint64_t spare = free - nonpaged - minGPU;
    bool automatic = cfg["resident"].string_value() == "auto";
    if (automatic) {
        if (spare < kvReserve)
            throw std::runtime_error("insufficient GPU memory for KV and minimum experts");
        spare -= kvReserve;
    }
    std::vector<size_t> limits(layers);
    for (int i = 0; i < layers; ++i) {
        auto &l = s.layers[i];
        if (!l.rowBytes)
            continue;
        size_t rows = budget >= s.fileBytes ? experts : std::min<uint64_t>(experts, budget / layers / l.rowBytes);
        int k = automatic ? topK : std::min(experts, cfg["resident"].int_value());
        if (k < topK || size_t(k) > rows)
            throw std::runtime_error("expert slots exceed CPU budget or are below top_k");
        l.cpu.resize(rows);
        l.gpu.resize(k);
        limits[i] = rows;
    }
    if (automatic) {
        bool grew;
        do {
            grew = false;
            for (int i = 0; i < layers; ++i) {
                auto &l = s.layers[i];
                if (l.gpu.size() < limits[i] && spare >= l.rowBytes) {
                    l.gpu.emplace_back();
                    spare -= l.rowBytes;
                    grew = true;
                }
            }
        } while (grew);
    }
    for (auto &l : s.layers) {
        for (auto &r : l.cpu)
            Cuda(cudaHostAlloc(&r.ptr, l.rowBytes, cudaHostAllocDefault), "paged experts host row");
        for (auto &r : l.gpu)
            Cuda(cudaMalloc(&r.ptr, l.rowBytes), "paged experts GPU slot");
        s.gpuBytes = Add(s.gpuBytes, Mul(l.rowBytes, l.gpu.size()));
    }
    if (s.disk) {
        s.path = cfg["file"].string_value();
        if (s.path.empty())
            throw std::invalid_argument("missing expert cache file");
        fs::create_directories(s.path.parent_path());
        s.lock = open((s.path.string() + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (s.lock < 0 || flock(s.lock, LOCK_EX) < 0)
            throw std::runtime_error("cannot lock expert cache");
        s.fd = open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (s.fd >= 0 && fstat(s.fd, &st) == 0 && uint64_t(st.st_size) == s.fileBytes) {
            s.restored = true;
            close(s.lock);
            s.lock = -1;
        } else {
            if (s.fd >= 0)
                close(s.fd);
            s.temp = s.path.string() + ".tmp." + std::to_string(getpid());
            s.fd = open(s.temp.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0600);
            if (s.fd < 0)
                throw std::runtime_error("cannot create expert cache");
        }
    }
}

PagedExpertWeights::~PagedExpertWeights() = default;
bool PagedExpertWeights::Contains(const std::string &name) const { return impl->slices.count(name); }
bool PagedExpertWeights::Restored() const { return impl->restored; }
uint64_t PagedExpertWeights::DeviceBytes() const { return impl->gpuBytes; }
size_t PagedExpertWeights::Capacity(int layer) const { return impl->layers.at(layer).gpu.size(); }

void PagedExpertWeights::Store(const std::string &name, size_t offset, const void *src, size_t bytes) {
    auto &s = *impl;
    const auto &p = s.slices.at(name);
    auto &l = s.layers.at(p.layer);
    if (offset > p.bytes || bytes > p.bytes - offset)
        throw std::out_of_range(name);
    offset += p.offset;
    if (s.disk) {
        if (!s.restored)
            Transfer(s.fd, true, l.diskBase + p.expert * l.rowBytes + offset, const_cast<void *>(src), bytes);
    } else
        std::memcpy(static_cast<char *>(l.cpu.at(p.expert).ptr) + offset, src, bytes);
}

void PagedExpertWeights::Start() {
    auto &s = *impl;
    if (s.disk && !s.restored) {
        struct stat st{};
        if (fstat(s.fd, &st) < 0 || uint64_t(st.st_size) != s.fileBytes || fsync(s.fd) < 0 ||
            rename(s.temp.c_str(), s.path.c_str()) < 0)
            throw std::runtime_error("cannot publish expert cache");
        s.temp.clear();
        close(s.lock);
        s.lock = -1;
    }
    if (s.trace)
        std::fprintf(stderr, "[paged-experts] initialize restored=%d\n", int(s.restored));
    for (size_t i = 0; i < s.layers.size(); ++i) {
        auto &l = s.layers[i];
        if (l.gpu.empty())
            continue;
        std::vector<unsigned char> scratch;
        for (size_t row = 0; row < l.cpu.size(); ++row) {
            int id = s.disk && l.cpu.size() < size_t(s.experts) ? (row + l.gpu.size()) % s.experts : row;
            l.cpu[row].id = id;
            if (s.trace)
                std::fprintf(stderr, "[paged-experts] cpu-init layer=%zu row=%zu expert=%d\n", i, row, id);
            if (s.disk)
                s.DiskRead(i, id, l.cpu[row].ptr);
        }
        for (size_t id = 0; id < l.gpu.size(); ++id) {
            auto r = Find(l.cpu, id);
            if (r)
                s.Upload(i, id, l.gpu[id], r->ptr);
            else {
                scratch.resize(l.rowBytes);
                s.DiskRead(i, id, scratch.data());
                s.Upload(i, id, l.gpu[id], scratch.data());
                Cuda(cudaStreamSynchronize(s.stream), "initialize expert slot");
            }
        }
    }
    Cuda(cudaStreamSynchronize(s.stream), "initialize expert slots");
    if (s.audit) {
        for (size_t i = 0; i < s.layers.size(); ++i) {
            for (const auto &row : s.layers[i].cpu)
                s.TraceRow("cpu", i, row, false);
            for (const auto &row : s.layers[i].gpu)
                s.TraceRow("gpu", i, row, true);
        }
    }
    if (s.trace)
        std::fprintf(stderr, "[paged-experts] ready\n");
}

std::vector<int> PagedExpertWeights::Order(int layer, const std::vector<int> &counts) const {
    auto &l = impl->layers.at(layer);
    std::vector<int> order;
    for (bool hit : {true, false})
        for (size_t i = 0; i < counts.size(); ++i)
            if (counts[i] && bool(Find(l.gpu, i)) == hit)
                order.push_back(i);
    return order;
}

void PagedExpertWeights::Prepare(int layer, const std::vector<int> &order, size_t begin, size_t end) {
    auto &s = *impl;
    auto &l = s.layers.at(layer);
    for (size_t j = begin; j < end; ++j) {
        int id = order[j];
        auto *dst = Find(l.gpu, id);
        if (s.trace)
            std::fprintf(stderr, "[paged-experts] route layer=%d wave=%zu expert=%d gpu_hit=%d\n", layer, begin,
                         id, int(dst != nullptr));
        if (dst) {
            dst->age = ++l.clock;
            continue;
        }
        auto *src = Find(l.cpu, id);
        if (!src) {
            if (!s.disk)
                throw std::logic_error("missing resident CPU expert without disk");
            src = &Victim(l.cpu, {}, 0, 0);
            // 之前的 H2D 可能仍使用这个锁页行；覆盖前等待同一流的读者。
            Cuda(cudaStreamSynchronize(s.stream), "wait before reusing CPU expert row");
            if (s.trace)
                std::fprintf(stderr, "[paged-experts] cpu-replace layer=%d old=%d expert=%d ptr=%p\n", layer,
                             src->id, id, src->ptr);
            s.DiskRead(layer, id, src->ptr);
            src->id = id;
            if (s.audit)
                s.TraceRow("fill", layer, *src, false);
        }
        src->age = ++l.clock;
        dst = &Victim(l.gpu, order, begin, end);
        s.Upload(layer, id, *dst, src->ptr);
    }
}

void PagedExpertWeights::TraceUse(int layer, int expert, const int *indices, int count, int topK,
                                  const void *gateUp, const void *down) const {
    auto &s = *impl;
    if (!s.audit)
        return;
    auto *row = Find(s.layers.at(layer).gpu, expert);
    if (!row || count <= 0 || topK <= 0)
        throw std::logic_error("invalid expert audit input");
    size_t free = 0, total = 0;
    Cuda(cudaMemGetInfo(&free, &total), "audit expert memory");
    WriteWeightTrace("[page-audit] memory layer=%d expert=%d free=%zu gateup=%p down=%p\n",
                     layer, expert, free, gateUp, down);
    s.TraceRow("use", layer, *row, true);

    std::vector<int> map(count);
    Cuda(cudaMemcpyAsync(map.data(), indices, map.size() * sizeof(int), cudaMemcpyDeviceToHost, s.stream),
         "audit expert indices");
    Cuda(cudaStreamSynchronize(s.stream), "audit expert routes");
    for (int index : map)
        WriteWeightTrace("[page-audit] token layer=%d expert=%d token=%d choice=%d\n",
                         layer, expert, index / topK, index % topK);
}

const void *PagedExpertWeights::Device(const std::string &name) const {
    auto &p = impl->slices.at(name);
    auto r = Find(impl->layers[p.layer].gpu, p.expert);
    if (!r)
        throw std::logic_error("expert was not paged in: " + name);
    return static_cast<char *>(r->ptr) + p.offset;
}
void PagedExpertWeights::Read(const std::string &name, size_t offset, void *dst, size_t bytes) const {
    auto &s = *impl;
    auto &p = s.slices.at(name);
    if (offset > p.bytes || bytes > p.bytes - offset)
        throw std::out_of_range(name);
    auto &l = s.layers[p.layer];
    auto r = Find(l.cpu, p.expert);
    if (r)
        std::memcpy(dst, static_cast<char *>(r->ptr) + p.offset + offset, bytes);
    else
        Transfer(s.fd, false, l.diskBase + p.expert * l.rowBytes + p.offset + offset, dst, bytes);
}
} // namespace fastllm
