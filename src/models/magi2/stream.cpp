#include "device.cuh"
#include "host.h"
#include "placement.h"
#include "disk_reader.h"
#include "tensor_plan.h"
#include <array>
#include <optional>
#include <set>
#include <sched.h>
#include <chrono>
#include <fstream>
#include <future>
#include <utility>
#include <unistd.h>
#include <sys/mman.h>

namespace fastllm::magi2 {
namespace {
constexpr int heads = 16, width = 512;
using stream::Clock;
using stream::DiskReader;
using stream::Event;
using stream::GiB;
using stream::hostBudget;
using stream::layers;
constexpr size_t gateBytes = 256ULL * 4096 * 512 / 2, downBytes = gateBytes / 2;
constexpr size_t globalBytes = 256 * sizeof(float);
constexpr size_t perHead = (gateBytes + downBytes) * 9 / 8 + 2 * globalBytes;
constexpr const char *expertMatrices[] = {"W_gate_up.weight", "W_gate_up.weight_scale", "W_down.weight",
                                          "W_down.weight_scale"};
string prefix(int i) {
    return "block.layers." + std::to_string(i + 2) + ".mlp.moe_mlp.";
}
// Register the existing read-only file mapping once per shard. No extra
// CPU copy of the checkpoint. Drivers without read-only support use pageable H2D.
struct Registrations {
    vector<void *> ranges;
    void prepare(const Checkpoint &ck, int device, int steps) {
        int ro = 0;
        GPU(cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, device));
        if (!ro || steps < 3)
            return;
        auto start = Clock::now();
        const size_t page = sysconf(_SC_PAGESIZE);
        size_t budget = hostBudget() / 5 * 2, bytes = 0;
        // CUDA copies must not straddle a registered and a pageable range.
        // Register the complete backing mapping, including adjacent non-expert tensors.
        std::map<void *, size_t> lengths;
        for (auto &[key, t] : ck.table) {
            auto base = t.file.get();
            auto len = size_t(t.data - static_cast<const char *>(base)) + t.bytes;
            lengths[base] = std::max(lengths[base], len);
        }
        ranges.reserve(layers);
        for (int i = 0; i < layers; i++) {
            auto base = ck.at(prefix(i) + "W_down.weight").file.get();
            size_t len = (lengths.at(base) + page - 1) / page * page;
            if (len > budget - bytes || std::find(ranges.begin(), ranges.end(), base) != ranges.end())
                continue;
            auto result = cudaHostRegister(base, len, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
            if (result != cudaSuccess) {
                if (result != cudaErrorMemoryAllocation && result != cudaErrorNotSupported &&
                    result != cudaErrorInvalidValue)
                    GPU(result);
                cudaGetLastError();
                break;
            }
            bytes += len;
            ranges.push_back(base);
        }
        fprintf(stderr, "registered %zu/%d expert shards %.2f GiB in %.3f s\n", ranges.size(), layers,
                double(bytes) / GiB, std::chrono::duration<double>(Clock::now() - start).count());
    }
    ~Registrations() {
        for (auto p : ranges)
            cudaHostUnregister(p);
    }
};

struct Transfer {
    cudaStream_t stream{};
    Transfer() { GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Transfer() { cudaStreamDestroy(stream); }
};
struct Shard;
using Worker = stream::TaskThread<Shard>;

struct Slot {
    Buf<U> bytes;
    Event ready, consumed;
    int layer = -1;
    ExpertSlice slice{};
};
size_t workspaceBytes(int rows) {
    // Eight routes per row, each with BF16 input, activated W1 and W2 output.
    // Leave another 8 KiB per row for routing and temporary buffers.
    constexpr size_t perRow = 8 * (512 + 2048 + 512) * sizeof(B) + 8192;
    return 5 * GiB + size_t(rows) * 160000 + size_t(std::min(rows, expertChunk)) * perRow;
}
void uploadHeads(const Checkpoint &ck, int layer, int first, int n, Slot &s, cudaStream_t stream,
                 DiskReader *disk, bool resident = false, const ExpertUse *repair = nullptr) {
    U *dst = s.bytes.p;
    auto batch = disk ? disk->begin(layer, resident, repair) : DiskReader::Batch{};
    const auto p = prefix(layer);
    auto copy = [&](const string &name, size_t len, size_t expertStride = 0) {
        auto &t = ck.at(p + name);
        require(t.bytes == len * heads, "bad expert slice " + name);
        auto start = dst;
        dst += len * n;
        if (disk)
            disk->copy(batch, t, first * len, n * len, start, start - s.bytes.p, expertStride);
        else
            GPU(cudaMemcpyAsync(start, t.data + first * len, n * len, cudaMemcpyHostToDevice, stream));
        return start;
    };
    auto &a = s.slice;
    a.first = first;
    a.count = n;
    // The host tier covers the prefix of the bank. Give precedence to
    // scales (always required), then to the finer-grained W2 reads.
    a.gateScale = copy("W_gate_up.weight_scale", gateBytes / 8);
    a.downScale = copy("W_down.weight_scale", downBytes / 8);
    a.down = copy("W_down.weight", downBytes, downBytes / 256);
    a.gate = copy("W_gate_up.weight", gateBytes, gateBytes / 256);
    a.gateGlobal = reinterpret_cast<float *>(copy("W_gate_up.weight_scale_2", globalBytes));
    a.downGlobal = reinterpret_cast<float *>(copy("W_down.weight_scale_2", globalBytes));
    require(dst == s.bytes.p + s.bytes.n, "weight bank size");
    if (disk)
        disk->flush(batch, stream);
}
bool isBackbone(const string &key) {
    return key.rfind("block.layers.", 0) == 0 && key.find(".moe_mlp.W_") == string::npos &&
           key.find(".comfy_quant") == string::npos;
}

// The NVFP4 scale tiles span 128 output rows. Each sliced Q, K, V and
// expert input panel is a multiple of that size, including multimodal banks.
void tensorWeights(const Checkpoint &ck, Checkpoint &local, int rank) {
    for (const auto &[key, src] : ck.table) {
        if (!isBackbone(key) || key.find(".moe_mlp.router.") != string::npos)
            continue;
        auto &t = local.table.emplace(key, src).first->second;
        t.resident.reset();
        bool qkv = key.find(".attention.linear_qkv.") != string::npos;
        if ((!qkv && key.find(".mlp.split_linear.") == string::npos) || (t.type != "U8" && t.type != "F8_E4M3") ||
            t.shape.size() != 2)
            continue;
        int span = qkv ? tp::qkv : 8192;
        require((t.shape[0] == span || (qkv && t.shape[0] == 3 * span)) &&
                    t.shape[1] == (t.type == "U8" ? 3072 : 384) && t.bytes == size_t(t.shape[0]) * t.shape[1],
                "invalid projection " + key);
        Buf<U> shard(t.bytes / tp::ranks);
        size_t pitch = t.shape[1];
        for (int i = 0; i < t.shape[0]; i += span) {
            auto copy = [&](int srcRow, int dstRow, int count) {
                GPU(cudaMemcpy(shard.p + (i / tp::ranks + dstRow) * pitch, t.data + (i + srcRow) * pitch,
                               count * pitch, cudaMemcpyHostToDevice));
            };
            if (qkv)
                tp::qkvPanels(rank, tp::ranks, copy);
            else
                copy(rank * (span / tp::ranks), 0, span / tp::ranks);
        }
        t.shape[0] /= tp::ranks;
        t.bytes = shard.n;
        t.resident = shard.owner;
    }
}

struct Shard {
    std::unique_ptr<DeviceSession> secondary;
    const Checkpoint &ck;
    Checkpoint local;
    int rows, owner, device;
    int first = 0, n = 0, cached = 0, slots = 0;
    Transfer upload, peer;
    std::unique_ptr<Slot[]> banks;
    Buf<B> input, partial;
    std::unique_ptr<DiskReader> disk;
    std::future<void> pending;
    int iteration = 0;
    size_t active = 0, sparseLayers = 0, repairs = 0;
    Shard(const Checkpoint &ck, int owner, int rank, int rows)
        : secondary(rank ? std::make_unique<DeviceSession>(owner + rank) : nullptr), ck(ck), rows(rows),
          owner(owner), device(owner + rank) {}
    void configureExperts(const Options &o, int video) {
        int rank = device - owner;
        n = (heads - o.cpuHeads) / o.expertGpus;
        first = rank * n;
        size_t free, total;
        GPU(cudaMemGetInfo(&free, &total));
        if (video)
            tensorWeights(ck, local, rank);
        if (rank || video) {
            // Secondary devices must never follow a resident pointer on the
            // primary GPU. Keep local router tensors off the expert DMA path.
            for (int i = 0; i < layers; i++) {
                for (auto suffix : {"router.weight", "router.expert_bias"}) {
                    auto key = prefix(i) + suffix;
                    auto &t = local.table.emplace(key, ck.at(key)).first->second;
                    t.resident.reset();
                    if (o.steps > 1 && free >= 6 * GiB)
                        t.resident = Buf<U>(t.bytes, t.data).owner;
                }
            }
            GPU(cudaMemGetInfo(&free, &total));
        }
        // Reserve room for the mHC streams, QKV/FFN, expert workspace and CUDA.
        // Peers outside TP need only their compact input/output, local expert
        // workspace and possibly a slice of GQA. They never run the adapters.
        size_t routed = size_t(rows) * n * width * 2 * sizeof(B);
        size_t gqa = size_t(rows) * (tp::qkv + tp::query + 128) * sizeof(B) / o.expertGpus;
        size_t reserve = rank ? 6 * GiB + routed + gqa : workspaceBytes(rows);
        if (video)
            reserve = tp::workspace(rank, video, rows);
        size_t bank = n * perHead;
        int available = free > reserve ? int((free - reserve) / bank) : 0;
        slots = available >= 2 ? 2 : 1;
        cached = o.steps > 1 ? std::clamp(available - slots, 0, layers) : 0;
        if (o.steps > 1 && available >= layers) {
            cached = layers;
            slots = 0;
        }
        if (o.streamWeights)
            disk = std::make_unique<DiskReader>(device, o.expertGpus);
        banks = std::make_unique<Slot[]>(cached + slots);
        for (int i = 0; i < cached + slots; i++) {
            banks[i].bytes = Buf<U>(bank);
            if (rank || video)
                banks[i].slice.inputHeads = banks[i].slice.outputHeads = n;
        }
        if (rank && !video) {
            input = Buf<B>(size_t(rows) * n * width);
            partial = Buf<B>(size_t(rows) * n * width);
        }
        GPU(cudaStreamSynchronize(nullptr));
        fprintf(stderr, "GPU %d heads [%d,%d), %d cached layers, %d transfer slots\n", device, first, first + n,
                cached, slots);
        if (!disk)
            stage(0);
    }
    ~Shard() {
        if (pending.valid())
            pending.wait();
        cudaStreamSynchronize(upload.stream);
        cudaStreamSynchronize(nullptr);
    }
    Slot &slot(int layer) {
        // Spread resident layers throughout the loop. Only streamed layers
        // alternate between transfer slots.
        int pos = layer * cached / layers;
        if (stream::resident(layer, cached, layers))
            return banks[pos];
        return banks[cached + (layer - pos) % slots];
    }
    void stage(int layer) {
        auto &s = slot(layer);
        if (s.layer == layer)
            return;
        if (disk) {
            pending = disk->prefetch.submit([this, layer] {
                GPU(cudaSetDevice(device));
                load(layer);
            });
        } else
            load(layer);
    }
    void load(int layer) {
        auto &s = slot(layer);
        auto stream = upload.stream;
        GPU(cudaStreamWaitEvent(stream, s.consumed.ev));
        uploadHeads(ck, layer, first, n, s, stream, disk.get(), stream::resident(layer, cached, layers));
        s.layer = layer;
        GPU(cudaEventRecord(s.ready.ev, stream));
    }
    void run(int layer, const B *x, B *y, int steps) {
        auto &s = slot(layer);
        if (pending.valid())
            pending.get();
        require(s.layer == layer, "out-of-order expert prefetch");
        int next = (layer + 1) % layers;
        bool more = ++iteration < steps * layers;
        GPU(cudaStreamWaitEvent(nullptr, s.ready.ev));
        ExpertUse used{};
        const bool endStep = iteration % layers == 0;
        size_t reads = 0, hits = 0;
        auto startNext = [&] {
            // Snapshot the completed step before another thread starts reading the next.
            if (disk && endStep) {
                reads = std::exchange(disk->diskBytes, 0);
                hits = std::exchange(disk->ramBytes, 0);
            }
            if (more && &slot(next) != &s)
                stage(next);
        };
        BeforeExperts before;
        if (disk && disk->banks[layer].sparse) {
            ++sparseLayers;
            before = [&](const ExpertUse &exact) {
                ExpertUse missing{};
                if (size_t count = disk->banks[layer].missing(exact, missing, n * 256)) {
                    repairs += count;
                    uploadHeads(ck, layer, first, n, s, upload.stream, disk.get(), false, &missing);
                    GPU(cudaEventRecord(s.ready.ev, upload.stream));
                    GPU(cudaStreamWaitEvent(nullptr, s.ready.ev));
                }
                startNext();
            };
        } else
            startNext();
        // Only expert-parallel peers need staging. TP ranks already own
        // their local activations and synchronize in eachRank().
        if (input.p) {
            // Peer copies also work via the runtime's host staging on machines
            // without peer access. No kernels dereference another GPU's pointers.
            GPU(cudaMemcpyPeerAsync(input.p, device, x, owner, input.n * sizeof(B), peer.stream));
            GPU(cudaStreamSynchronize(peer.stream));
            x = input.p;
        }
        expertHeads(local.table.empty() ? ck : local, prefix(layer), s.slice, x, partial.p ? partial.p : y, rows,
                    disk ? &used : nullptr, before);
        if (partial.p)
            GPU(cudaMemcpyPeerAsync(y, owner, partial.p, device, partial.n * sizeof(B), nullptr));
        if (disk) {
            auto &b = disk->banks[layer];
            bool canSkip = !stream::resident(layer, cached, layers) &&
                           (!b.ready || disk->capacity < n * (perHead - 2 * globalBytes));
            active += b.observe(used, n * 256, canSkip);
            if (endStep) {
                fprintf(stderr,
                        "GPU %d step %d expert reads %.3f GiB, RAM hits %.3f GiB, "
                        "routed %.2f%%, %zu sparse layers, %zu new experts\n",
                        device, iteration / layers, double(reads) / GiB, double(hits) / GiB,
                        100. * active / (layers * n * 256), sparseLayers, repairs);
                active = sparseLayers = repairs = 0;
            }
        }
        GPU(cudaEventRecord(s.consumed.ev, nullptr));
        if (more && &slot(next) == &s)
            stage(next);
        if (partial.p)
            GPU(cudaStreamSynchronize(nullptr));
    }
};

int physicalCores() {
    cpu_set_t mask;
    int limit = 256;
    std::set<string> cores;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        limit = std::min(limit, CPU_COUNT(&mask));
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &mask))
                continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(i) +
                               "/topology/thread_siblings_list");
            string s;
            if (file >> s)
                cores.insert(s);
        }
    }
    long long quota, period;
    auto cap = [&] {
        if (quota > 0 && period > 0)
            limit = std::min<long long>(limit, std::max(1LL, quota / period));
    };
    if (std::ifstream("/sys/fs/cgroup/cpu.max") >> quota >> period)
        cap();
    if ((std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota) &&
        (std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period))
        cap();
    return std::min(limit, cores.empty() ? 32 : int(cores.size()));
}
bool cpuSupported() {
#ifdef MAGI_CPU_BF16
    return __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
// Run one real routed head on both devices. The sample is deliberately
// discarded so every layer of this request uses the same head partition.
int tune(const Checkpoint &ck, const Options &o, int rows, const B *x, Worker &worker, HostBatch &batch) {
    auto start = Clock::now();
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    size_t reserve = workspaceBytes(rows);
    double cacheHeads = o.steps > 1 && free > reserve ? double(free - reserve) / perHead / layers : 0.;
    Slot bank;
    bank.slice.outputHeads = 1;
    bank.bytes = Buf<U>(perHead);
    Buf<B> scratch(size_t(rows) * width);
    auto evaluate = [](auto fn) {
        auto t = Clock::now();
        fn();
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    auto upload = [&] {
        uploadHeads(ck, 0, heads - 1, 1, bank, nullptr, nullptr);
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto device = [&] {
        expertHeads(ck, prefix(0), bank.slice, x, scratch.p, rows);
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto routes = [&] {
        routeHost(ck, prefix(0), x, batch);
        size_t pitch = width * sizeof(B);
        GPU(cudaMemcpy2D(scratch.p, pitch, batch.output.data(), pitch, pitch, rows, cudaMemcpyHostToDevice));
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto host = [&] { batch.compute(ck, prefix(0)); };
    upload();
    device();
    routes();
    worker.submit(host).get();
    HeadCost costs{};
    std::array<double, 3> cpu, gpu, link, route;
    for (int i = 0; i < 3; i++) {
        link[i] = evaluate(upload);
        route[i] = evaluate(routes);
        auto done = worker.submit([&] { cpu[i] = evaluate(host); });
        try {
            gpu[i] = evaluate(device);
        } catch (...) {
            done.wait();
            throw;
        }
        done.get();
    }
    auto median = [](auto a) {
        std::sort(a.begin(), a.end());
        return a[1];
    };
    costs = {median(cpu), median(gpu), median(link), median(route)};
    int h = costs.choose(o.expertGpus, cacheHeads);
    fprintf(stderr,
            "auto rows %d threads %d CPU %.3f GPU %.3f transfer %.3f ms/head (%.2f GB/s) routing+return %.3f "
            "ms/head, cpu-heads %d, probe %.3f s\n",
            rows, o.cpuThreads, costs.cpu, costs.gpu, costs.link, double(perHead) / 1e6 / costs.link, costs.route,
            h, std::chrono::duration<double>(Clock::now() - start).count());
    return h;
}
} // namespace
void validatePlacement(const Options &o) {
    require(o.ssdCacheGiB >= -1, "invalid SSD cache budget");
    int devices = 0;
    GPU(cudaGetDeviceCount(&devices));
    require(o.device >= 0 && o.device < devices && o.expertGpus >= 1 && o.expertGpus <= devices - o.device &&
                heads % o.expertGpus == 0,
            "expert GPU count must divide 16 and fit the visible devices");
    require(o.cpuHeads >= 0 && o.cpuHeads <= heads && (heads - o.cpuHeads) % o.expertGpus == 0 &&
                (o.cpuHeads < heads || o.expertGpus == 1),
            "invalid CPU/GPU expert head split");
    if (!o.cpuHeads && !o.autoHeads)
        return;
    require(o.cpuThreads >= 0 && o.cpuThreads <= 256, "--cpu-threads must be 0..256");
    if (!o.autoHeads)
        require(cpuSupported(), "CPU experts require x86-64, GCC 12+, OpenMP and AVX-512 BF16, VL, BW and FMA");
}

static bool bidirectionalPeer(int a, int b) {
    int ab = 0, ba = 0;
    GPU(cudaDeviceCanAccessPeer(&ab, a, b));
    GPU(cudaDeviceCanAccessPeer(&ba, b, a));
    return ab && ba;
}

// Split GQA has already checked the links from the primary to each peer.
// TP additionally needs a common SM version and links among all peers.
static bool tensorAvailable(const Options &o, int video) {
    if (o.expertGpus != tp::ranks || o.autoHeads || o.cpuHeads || o.streamWeights ||
        video < tp::ranks * tp::alignment)
        return false;
    cudaDeviceProp base{};
    GPU(cudaGetDeviceProperties(&base, o.device));
    for (int i = 1; i < tp::ranks; ++i) {
        int dev = o.device + i;
        cudaDeviceProp prop{};
        GPU(cudaGetDeviceProperties(&prop, dev));
        if (prop.major != base.major || prop.minor != base.minor)
            return false;
        for (int j = 1; j < i; ++j)
            if (!bidirectionalPeer(dev, o.device + j))
                return false;
    }
    return true;
}

static void cacheBackbone(Checkpoint &ck, const Options &o, int rows) {
    if (o.steps < 2)
        return;
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    size_t reserved = workspaceBytes(rows) + 2 * perHead * ((heads - o.cpuHeads) / o.expertGpus);
    size_t bytes = 0;
    for (auto &[name, t] : ck.table)
        if (isBackbone(name))
            bytes += t.bytes;
    if (bytes + reserved > free)
        return;
    for (auto &[name, t] : ck.table)
        if (isBackbone(name)) {
            t.resident = Buf<U>(t.bytes, t.data).owner;
            if (o.streamWeights)
                t.releasePages();
        }
    fprintf(stderr, "resident backbone %.2f GiB (plus adapters)\n", double(bytes) / GiB);
}

struct ExpertPipeline::Impl {
    const Checkpoint &weights;
    int rows;
    std::unique_ptr<HostBatch> host;
    std::unique_ptr<Worker> cpu;
    Registrations pinned;
    std::unique_ptr<Shard> primary;
    vector<Buf<B>> received;
    vector<std::unique_ptr<Worker>> workers;
    bool splitAttention = false, streaming = false;
    int video = 0;
    int steps;
    Impl(Checkpoint &ck, Options o, int rows, int videoRows) : weights(ck), rows(rows), steps(o.steps) {
        if (o.autoHeads)
            o.cpuHeads = 0;
        validatePlacement(o);
        if (!o.cpuThreads)
            o.cpuThreads = o.autoHeads ? physicalCores() : 32;
        size_t budget = hostBudget();
        streaming = o.streamWeights || o.ssdCacheGiB >= 0 || budget < layers * heads * perHead + stream::reserve;
        o.streamWeights = streaming;
        if (streaming)
            fprintf(stderr, "streaming weights, available host %.2f GiB\n", double(budget) / GiB);
        if (!streaming && o.cpuHeads < heads)
            pinned.prepare(ck, o.device, o.steps);

        // GQA groups are independent of the CPU expert split. Start the GPU
        // workers before the first attention, even when calibration is pending.
        if (o.cpuHeads < heads) {
            primary = std::make_unique<Shard>(ck, o.device, 0, rows);
            splitAttention = rows >= 12288 && o.expertGpus > 1 && o.expertGpus <= 8;
            for (int rank = 1; rank < o.expertGpus; rank++) {
                splitAttention = splitAttention && bidirectionalPeer(o.device, o.device + rank);
                auto &w = workers.emplace_back(std::make_unique<Worker>());
                w->submit([&, rank] { w->state = std::make_unique<Shard>(ck, o.device, rank, rows); }).get();
            }
        }
        if (splitAttention && tensorAvailable(o, videoRows)) {
            // Probe on the owning threads, after all device contexts exist.
            std::array<bool, tp::ranks> fits{};
            parallel([&](Shard &, int rank) {
                size_t free, total;
                GPU(cudaMemGetInfo(&free, &total));
                fits[rank] =
                    free >= tp::workspace(rank, videoRows, rows) + 2 * GiB + (heads / tp::ranks) * perHead;
            });
            if (std::find(fits.begin(), fits.end(), false) == fits.end()) {
                video = videoRows;
                fprintf(stderr, "TP4 head-sharded QKV and MoE, sequence-parallel output and FFN\n");
            }
        }
        if (!video)
            cacheBackbone(ck, o, rows);
        if (o.autoHeads) {
            if (!streaming && cpuSupported() && o.expertGpus < heads) {
                pending = o;
                cpu = std::make_unique<Worker>();
                return;
            }
            fprintf(stderr, "auto cpu-heads 0 (%s)\n", streaming ? "streaming weights" : "CPU split unavailable");
        }
        configure(o);
    }
    std::optional<Options> pending;
    void configure(const Options &o) {
        if (o.cpuHeads) {
            if (!cpu)
                cpu = std::make_unique<Worker>();
            if (host)
                host->resize(o.cpuHeads);
            else
                host = std::make_unique<HostBatch>(rows, o.cpuHeads, o.cpuThreads);
            fprintf(stderr, "CPU heads [%d,16), %d threads, AVX-512 BF16\n", heads - o.cpuHeads, o.cpuThreads);
        }
        if (o.cpuHeads == heads)
            return;
        for (int rank = 1; !video && rank < o.expertGpus; rank++)
            received.emplace_back(size_t(rows) * width * ((heads - o.cpuHeads) / o.expertGpus));
        parallel([&](Shard &s, int) { s.configureExperts(o, video); });
        if (streaming) {
            size_t count = layers - primary->cached;
            for (auto &w : workers)
                count += layers - w->state->cached;
            size_t budget = stream::cacheBudget(hostBudget(), o.ssdCacheGiB, steps);
            size_t bytes = stream::perBank(budget, count, primary->n * perHead);
            fprintf(stderr, "expert RAM cache %.3f GiB across %zu streamed banks\n", double(count * bytes) / GiB,
                    count);
            parallel([&](Shard &s, int) {
                s.disk->capacity = bytes;
                s.stage(0);
            });
        }
    }
    template <typename F> void parallel(F fn) {
        GPU(cudaStreamSynchronize(nullptr));
        vector<std::future<void>> ready;
        ready.reserve(workers.size());
        std::exception_ptr error;
        try {
            for (size_t j = 0; j < workers.size(); j++)
                ready.emplace_back(workers[j]->submit([this, j, &fn] { fn(*workers[j]->state, j + 1); }));
            fn(*primary, 0);
        } catch (...) {
            error = std::current_exception();
        }
        for (auto &r : ready)
            try {
                r.get();
            } catch (...) {
                error = std::current_exception();
            }
        if (error)
            std::rethrow_exception(error);
    }
    void run(int l, const B *x, B *y) {
        if (pending) {
            auto o = *pending;
            pending.reset();
            require(l == 0, "auto placement expects first MoE layer");
            host = std::make_unique<HostBatch>(rows, 1, o.cpuThreads);
            o.cpuHeads = tune(weights, o, rows, x, *cpu, *host);
            if (!o.cpuHeads) {
                host.reset();
                cpu.reset();
            }
            GPU(cudaStreamSynchronize(nullptr));
            configure(o);
        }
        if (!host)
            return gpu(l, x, y);
        routeHost(weights, prefix(l), x, *host);
        auto done = cpu->submit([this, l] {
            auto p = prefix(l);
            // On cold weights, let the kernel perform sequential readahead
            // before OpenMP begins dynamically scheduled random tile reads.
            if (pinned.ranges.size() < layers) {
                static const size_t page = sysconf(_SC_PAGESIZE);
                for (auto suffix : expertMatrices) {
                    auto &t = weights.at(p + suffix);
                    size_t bytes = t.bytes / heads * host->heads;
                    auto end = uintptr_t(t.data + t.bytes), begin = (end - bytes) / page * page;
#ifdef MADV_POPULATE_READ
                    if (!madvise(reinterpret_cast<void *>(begin), end - begin, MADV_POPULATE_READ))
                        continue;
#endif
                    madvise(reinterpret_cast<void *>(begin), end - begin, MADV_WILLNEED);
                }
            }
            host->compute(weights, p);
        });
        try {
            if (primary)
                gpu(l, x, y);
        } catch (...) {
            done.wait();
            throw;
        }
        done.get();
        if (streaming)
            for (auto suffix : expertMatrices)
                weights.at(prefix(l) + suffix).releasePages();
        size_t pitch = host->heads * width * sizeof(B);
        GPU(cudaMemcpy2D(y + (heads - host->heads) * width, heads * width * sizeof(B), host->output.data(), pitch,
                         pitch, rows, cudaMemcpyHostToDevice));
    }
    void gpu(int l, const B *x, B *y) {
        if (workers.empty())
            return primary->run(l, x, y, steps);
        const size_t stride = width * primary->n;
        // Each peer consumes its slice before sending back an equally sized
        // result. Reuse its receive buffer as the outbound staging area.
        for (size_t j = 0; j < workers.size(); ++j)
            GPU(cudaMemcpy2DAsync(received[j].p, stride * sizeof(B), x + (j + 1) * stride,
                                  heads * width * sizeof(B), stride * sizeof(B), rows, cudaMemcpyDeviceToDevice));
        parallel([&](Shard &s, int rank) {
            auto buf = rank ? received[rank - 1].p : nullptr;
            s.run(l, rank ? buf : x, rank ? buf : y, steps);
        });
        for (size_t j = 0; j < workers.size(); ++j)
            GPU(cudaMemcpy2DAsync(y + (j + 1) * stride, heads * width * sizeof(B), received[j].p,
                                  stride * sizeof(B), stride * sizeof(B), primary->rows,
                                  cudaMemcpyDeviceToDevice));
    }
    // Split whole GQA groups so each local head sees every key/value row.
    // The batch/sequence axis stays intact, including non-tile-aligned tails.
    void attend(B *qkv, B *y, float *lse, VideoBlocks blocks) {
        int n = rows;
        if (!splitAttention)
            return attention(qkv, qkv + tp::query, qkv + tp::query + tp::kv, y, lse, n, 64, 8, tp::qkv, blocks);
        int parts = workers.size() + 1, q = tp::query / parts, kv = tp::kv / parts, stride = q + 2 * kv;
        size_t act = size_t(n) * q, logits = act / 128;
        Buf<B> packed(size_t(n) * stride * (parts - 1)), out(act * parts);
        Buf<float> logsum(logits * parts);
        for (int rank = 1; rank < parts; ++rank) {
            B *buf = packed.p + size_t(rank - 1) * n * stride;
            tp::qkvPanels(rank, parts, [&](int start, int target, int dim) {
                GPU(cudaMemcpy2DAsync(buf + target, stride * sizeof(B), qkv + start, tp::qkv * sizeof(B),
                                      dim * sizeof(B), n, cudaMemcpyDeviceToDevice));
            });
        }
        parallel([&](Shard &s, int rank) {
            if (!rank)
                return attention(qkv, qkv + tp::query, qkv + tp::query + tp::kv, out.p, logsum.p, n, 64 / parts,
                                 8 / parts, tp::qkv, blocks);
            Buf<B> data(size_t(n) * stride), z(act);
            Buf<float> denom(logits);
            // A default-stream peer copy can wait on the primary GPU's
            // attention kernel, serializing otherwise independent head groups.
            GPU(cudaStreamSynchronize(nullptr));
            GPU(cudaMemcpyPeerAsync(data.p, s.device, packed.p + size_t(rank - 1) * data.n, s.owner,
                                    data.n * sizeof(B), s.peer.stream));
            GPU(cudaStreamSynchronize(s.peer.stream));
            attention(data.p, data.p + q, data.p + q + kv, z.p, denom.p, n, 64 / parts, 8 / parts, stride,
                      blocks);
            GPU(cudaMemcpyPeerAsync(out.p + act * rank, s.owner, z.p, s.device, act * sizeof(B)));
            GPU(cudaMemcpyPeerAsync(logsum.p + logits * rank, s.owner, denom.p, s.device,
                                    logits * sizeof(float)));
            GPU(cudaStreamSynchronize(nullptr));
        });
        for (int rank = 0; rank < parts; ++rank) {
            GPU(cudaMemcpy2DAsync(y + rank * q, tp::query * sizeof(B), out.p + rank * act, q * sizeof(B),
                                  q * sizeof(B), n, cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpy2DAsync(lse + rank * (q / 128), 64 * sizeof(float), logsum.p + rank * logits,
                                  q / 128 * sizeof(float), q / 128 * sizeof(float), n, cudaMemcpyDeviceToDevice));
        }
    }
};
ExpertPipeline::ExpertPipeline(Checkpoint &ck, const Options &o, int n, int video)
    : impl(std::make_unique<Impl>(ck, o, n, video)) {}
ExpertPipeline::~ExpertPipeline() = default;
bool ExpertPipeline::tensorParallel() const {
    return impl->video != 0;
}
void ExpertPipeline::eachRank(const std::function<void(int, const Checkpoint &)> &fn) {
    impl->parallel([&](Shard &s, int rank) {
        fn(rank, s.local);
        GPU(cudaStreamSynchronize(nullptr));
    });
}
void ExpertPipeline::localExperts(int rank, int layer, const B *input, B *out) {
    auto &s = rank ? impl->workers[rank - 1]->state : impl->primary;
    s->run(layer - 2, input, out, impl->steps);
}
void ExpertPipeline::attend(B *qkv, B *y, float *lse, VideoBlocks blocks) {
    impl->attend(qkv, y, lse, blocks);
}
void ExpertPipeline::run(int layer, const B *input, B *out) {
    impl->run(layer - 2, input, out);
}
} // namespace fastllm::magi2
