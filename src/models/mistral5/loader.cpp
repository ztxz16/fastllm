#include "loader.h"
#include "replicas.h"
#include "storage.cuh"
#include "json11.hpp"
#include <cmath>
#include <climits>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <iterator>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#undef GetObject // RapidJSON's GetObject()
#else
#include <unistd.h>
#endif

namespace fastllm::mistral5 {
#ifdef _WIN32
ReplicaWeights::ReplicaWeights(int file, size_t bytes) : fd(file), requested(bytes) {
    require(file < 0, "shared replica weights require Linux");
}
void ReplicaWeights::publish() {}
ReplicaWeights::~ReplicaWeights() = default;
#else
// POSIX record locks belong to a process, even when the file descriptor
// was inherited from a common parent. A partial load is never published.
// The last byte marks a published file. Its payload grows by whole
// expert layers, so an interrupted writer cannot leave a valid marker.
ReplicaWeights::ReplicaWeights(int file, size_t bytes) : fd(file), requested(bytes) {
    if (fd < 0) return;
    while (lockf(fd, F_LOCK, 0) < 0) require(errno == EINTR, "cannot lock replica weights");
    locked = true;
    struct stat st{};
    require(fstat(fd, &st) == 0, "cannot inspect replica weights");
    if (st.st_size) {
        require(st.st_size % (ExpertBytes * Experts) == 1, "incomplete replica weights");
        ready = st.st_size - 1;
    }
    if (ready < requested) require(ftruncate(fd, requested) == 0, "cannot size replica weights");
    else publish();
}

void ReplicaWeights::publish() {
    if (!locked) return;
    if (ready < requested) require(ftruncate(fd, requested + 1) == 0, "cannot publish replica weights");
    require(lockf(fd, F_ULOCK, 0) == 0, "cannot unlock replica weights");
    locked = false;
}

ReplicaWeights::~ReplicaWeights() {
    if (locked && lockf(fd, F_ULOCK, 0) < 0) perror("replica weights unlock");
}
#endif

namespace {
constexpr size_t chunk = 8u << 20;
struct File {
    int fd = -1;
    File() = default;
    File(const File &) = delete;
    File &operator=(const File &) = delete;
#ifdef _WIN32
    ~File() { if (fd >= 0) _close(fd); }
    size_t open(const std::string &path) {
        fd = _open(path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
        struct _stat64 info{};
        require(fd >= 0 && _fstat64(fd, &info) == 0 && info.st_size > 8, "cannot open " + path);
        return size_t(info.st_size);
    }
#else
    ~File() { if (fd >= 0) ::close(fd); }
    size_t open(const std::string &path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat info{};
        require(fd >= 0 && fstat(fd, &info) == 0 && info.st_size > 8, "cannot open " + path);
        return size_t(info.st_size);
    }
#endif
};

void readAll(int fd, size_t offset, char *p, size_t count) {
    while (count) {
#ifdef _WIN32
        // Readers share descriptors. Supply the 64-bit position in the
        // read itself so concurrent readers never race a seek on the file.
        OVERLAPPED pos{};
        pos.Offset = DWORD(offset);
        pos.OffsetHigh = DWORD(offset >> 32);
        DWORD got = 0;
        require(ReadFile(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), p,
                         DWORD(std::min(count, chunk)), &got, &pos) != 0, "tensor read failed");
#else
        ssize_t got = pread(fd, p, count, offset);
        if (got < 0 && errno == EINTR) continue;
#endif
        require(got > 0, "truncated tensor or read failure");
        count -= got;
        offset += got;
        p += got;
    }
}
using Json = json11::Json;
template<class... Keys>
const Json &field(const Json &root, Keys... keys) {
    const Json *v = &root;
    for (const char *key : {keys...}) {
        require(v->is_object(), "invalid checkpoint object");
        v = &(*v)[key];
        require(!v->is_null(), "missing checkpoint field");
    }
    return *v;
}
double number(const Json &v) {
    require(v.is_number(), "expected numeric parameter");
    return v.number_value();
}
uint64_t natural(const Json &v) {
    const double n = number(v);
    require(n >= 0 && n <= 9007199254740991. && std::floor(n) == n, "invalid offset or dimension");
    return uint64_t(n);
}
const std::string &textField(const Json &v) {
    require(v.is_string(), "expected string parameter");
    return v.string_value();
}
void validate(const std::string &dir) {
    std::ifstream file(dir + "/params.json", std::ios::ate | std::ios::binary);
    require(file.good() && file.tellg() > 0 && file.tellg() < 1000000, "invalid params.json");
    std::string text(size_t(file.tellg()), ' ');
    file.seekg(0);
    require(bool(file.read(text.data(),text.size())), "truncated params.json");
    std::string error;
    const auto cfg = Json::parse(text, error);
    require(error.empty() && cfg.is_object(), "invalid params.json");
    require(textField(field(cfg,"hybrid_layer_pattern")) == Pattern &&
            number(field(cfg,"dim")) == Hidden && number(field(cfg,"vocab_size")) == Vocab &&
            number(field(cfg,"n_heads")) == AttnHeads && number(field(cfg,"head_dim")) == Head &&
            number(field(cfg,"n_kv_heads")) == 1 && number(field(cfg,"norm_eps")) == 1.e-5 &&
            textField(field(cfg,"nope")) == "nope" && number(field(cfg,"squared_relu_tanh_clamp_scale")) == 16 &&
            number(field(cfg,"residual","wide_residual","num_residuals")) == Streams &&
            number(field(cfg,"gdp","num_householder")) == Steps &&
            number(field(cfg,"gdp","n_qk_heads")) == Heads && number(field(cfg,"gdp","n_v_heads")) == Heads &&
            number(field(cfg,"gdp","qk_head_dim")) == K && number(field(cfg,"gdp","v_head_dim")) == V &&
            number(field(cfg,"dsa","topk")) == Top && number(field(cfg,"dsa","head_dim")) == Index &&
            number(field(cfg,"dsa","n_heads")) == 4 && field(cfg,"dsa","fp8_kv_cache").bool_value() &&
            number(field(cfg,"moe","routed_scale")) == 3.16 &&
            textField(field(cfg,"moe","renorm_strategy")) == "NORMALIZED_SIGMOID" &&
            number(field(cfg,"quantization","block_size_in")) == 32 &&
            number(field(cfg,"moe","num_experts_per_tok")) == Selected &&
            number(field(cfg,"moe","num_experts")) == Experts &&
            field(cfg,"converted","PackMxfp4RoutedExperts").bool_value(),
            "expected NemoChonk Nano 95B A7B Preview consolidated weights");
}
struct Slice {
    int fd;
    size_t offset, bytes;
    char *dest;
    int device;
};
struct Entry {
    int fd;
    size_t offset, bytes;
    std::string type;
    std::vector<int> dims;
};
struct Stage {
    cudaStream_t stream = nullptr;
    char *ptr = nullptr;
    void init(size_t bytes) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMallocHost(&ptr, bytes));
    }
    ~Stage() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (ptr) cudaFreeHost(ptr);
    }
};
}
struct Reader::State {
    File files[4];
    std::unordered_map<std::string,Entry> table;
    std::vector<Slice> jobs;
    Slice slice(const std::string &name, void *dst, const char *type, int rows, int cols,
                int dev, int part = -1) const {
        auto found = table.find(name);
        require(found != table.end(), "missing " + name);
        auto &e = found->second;
        size_t bytes = size_t(rows) * (cols ? cols : 1) * (type[0]=='U' ? 1 : type[0]=='B' ? 2 : 4);
        bool shape = e.dims.size() == (cols ? 2 : 1) && e.dims[0] == rows && (!cols || e.dims[1] == cols);
        if (name=="vision_encoder.patch_conv.weight")
            shape=e.dims==std::vector<int>{2048,3,14,14} && rows==2048 && cols==588;
        require(e.bytes == bytes && e.type == type && shape && part >= -1 && part <= 1 &&
                (part < 0 || !(rows % 2)), "wrong type, offset or shape " + name);
        size_t start = e.offset;
        if (part >= 0) {
            bytes /= 2;
            if (part == 1) start += bytes;
        }
        return {e.fd, start, bytes, static_cast<char *>(dst), dev};
    }
    void index(int i, const std::string &path) {
        const size_t bytes = files[i].open(path);
        const int fd = files[i].fd;
        uint64_t n;
        readAll(fd, 0, reinterpret_cast<char *>(&n), sizeof(n));
        require(n <= 100000000 && n + 8 <= bytes, "bad safetensors header");
        std::string json(n, ' ');
        readAll(fd, 8, json.data(), n);
        std::string error;
        const auto meta = Json::parse(json, error);
        require(error.empty() && meta.is_object(), "invalid checkpoint metadata");
        for (const auto &entry : meta.object_items()) {
            const auto &name = entry.first;
            if (name == "__metadata__") continue;
            const auto &value = entry.second;
            const auto &range = field(value, "data_offsets").array_items();
            const auto &dtype = field(value, "dtype");
            const auto &shape = field(value, "shape");
            require(range.size() == 2 && shape.is_array(), "invalid tensor description");
            const uint64_t a = natural(range[0]), b = natural(range[1]);
            require(a <= b && b <= bytes - 8 - n, "invalid tensor extent");
            Entry e{fd, size_t(8 + n + a), size_t(b - a), textField(dtype), {}};
            for (const auto &dim : shape.array_items()) {
                const auto d = natural(dim);
                require(d > 0 && d <= INT_MAX, "bad tensor shape");
                e.dims.push_back(static_cast<int>(d));
            }
            require(table.emplace(name, std::move(e)).second, "duplicate " + name);
        }
    }
};
Reader::Reader(const std::string &dir) : state(new State) {
    validate(dir);
    state->table.reserve(62000);
    for (int i = 0; i < 4; ++i)
        state->index(i, dir + "/consolidated-0000" + std::to_string(i+1) + "-of-00004.safetensors");
}
Reader::~Reader() = default;
void Reader::tensor(const std::string &name, void *dst, const char *type, int rows, int cols,
                    int dev, int part) {
    auto s = state->slice(name, dst, type, rows, cols, dev, part);
    for (size_t pos = 0; pos < s.bytes; pos += chunk)
        state->jobs.push_back({s.fd, s.offset + pos, std::min(chunk, s.bytes - pos), s.dest + pos, dev});
}

void Reader::expert(const std::string &base, Expert *row, int device) {
    // Validate the entire record before queuing any reads. Never merge
    // adjacent records, which may belong to separate CUDA allocations.
    static_assert(sizeof(Expert) <= chunk);
    Slice parts[] = {
        state->slice(base + ".w1.weight", row->w1, "U8", ExpertDim, Latent / 2, device),
        state->slice(base + ".w1.weight_scale", row->s1, "U8", ExpertDim, Latent / 32, device),
        state->slice(base + ".w2.weight", row->w2, "U8", Latent, ExpertDim / 2, device),
        state->slice(base + ".w2.weight_scale", row->s2, "U8", Latent, ExpertDim / 32, device)
    };
    auto *dest = reinterpret_cast<char *>(row);
    size_t offset = 0;
    for (const auto &p : parts) {
        if (p.fd != parts[0].fd || p.offset != parts[0].offset + offset || p.dest != dest + offset) {
            state->jobs.insert(state->jobs.end(), std::begin(parts), std::end(parts));
            return;
        }
        offset += p.bytes;
    }
    state->jobs.push_back({parts[0].fd, parts[0].offset, offset, dest, device});
}

void Reader::finish(int threads) {
    flush(threads);
    state.reset();
}

void Reader::flush(int threads) {
    require(threads >= 1 && threads <= 64, "expected 1..64 readers");
    auto &jobs = state->jobs;
    if (jobs.empty()) return;
    std::sort(jobs.begin(), jobs.end(), [](const Slice &a,const Slice &b) {
        if (a.device != b.device) return a.device < b.device;
        return a.fd == b.fd ? a.offset < b.offset : a.fd < b.fd;
    });
    // One independent work queue per destination. A CPU tensor is read
    // directly into its mapped location. Each GPU reader overlaps pread
    // with DMA to the final address, reusing two bounded pinned buffers.
    struct Queue { size_t first, end, maxBytes; std::atomic<size_t> next{0}; };
    std::vector<std::unique_ptr<Queue>> queues;
    for (size_t i=0, j; i<jobs.size(); i=j) {
        size_t maxBytes = jobs[i].bytes;
        for (j=i+1; j<jobs.size() && jobs[i].device==jobs[j].device; ++j)
            maxBytes = std::max(maxBytes, jobs[j].bytes);
        queues.emplace_back(new Queue{i,j,maxBytes});
    }
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    std::mutex lock;
    std::vector<std::thread> workers;
    workers.reserve(threads);
    struct Join {
        std::vector<std::thread> &threads;
        ~Join() { for (auto &worker : threads) if (worker.joinable()) worker.join(); }
    } join{workers};
    for (int w=0; w<threads; ++w) workers.emplace_back([&,w] {
        try {
            for (size_t j=0; j<queues.size() && !stop; ++j) {
                auto &queue=*queues[(w+j)%queues.size()];
                const int device=jobs[queue.first].device;
                if (queue.next.load()>=queue.end-queue.first) continue;
                if (device>=0) check(cudaSetDevice(device));
                Stage stages[2];
                int phase=0;
                while (!stop) {
                    size_t i=queue.first+queue.next.fetch_add(1);
                    if (i>=queue.end) break;
                    const Slice &job=jobs[i];
                    if (device<0) readAll(job.fd, job.offset, job.dest, job.bytes);
                    else {
                        auto &buf=stages[phase++ & 1];
                        if (!buf.ptr) buf.init(queue.maxBytes);
                        check(cudaStreamSynchronize(buf.stream));
                        readAll(job.fd, job.offset, buf.ptr, job.bytes);
                        check(cudaMemcpyAsync(job.dest, buf.ptr, job.bytes, cudaMemcpyHostToDevice, buf.stream));
                    }
                }
                for (auto &buf : stages) if (buf.ptr) check(cudaStreamSynchronize(buf.stream));
            }
        } catch (...) {
            stop=true;
            std::lock_guard guard(lock);
            if (!failure) failure=std::current_exception();
        }
    });
    for (auto &worker : workers) worker.join();
    if (failure) std::rethrow_exception(failure);
    jobs.clear();
}
}
