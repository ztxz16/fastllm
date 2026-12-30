#pragma once
#include "device.cuh"
#include "stream_plan.h"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <mutex>
#include <new>
#include <thread>
#include <unistd.h>

namespace fastllm::magi2::stream {
constexpr int layers = 36;
using Clock = std::chrono::steady_clock;

inline size_t counter(const char *file, const string &target) {
    std::ifstream f(file);
    string k;
    size_t n;
    while (f >> k >> n) {
        if (k == target)
            return n;
        f.ignore(4096, '\n');
    }
    return 0;
}
inline size_t hostBudget() {
    size_t avail = counter("/proc/meminfo", "MemAvailable:") * 1024;
    // Respect both v1 and v2 memory limits. The mapped file cache is reclaimable.
    for (bool v2 : {true, false}) {
        std::ifstream f(v2 ? "/sys/fs/cgroup/memory.max" : "/sys/fs/cgroup/memory/memory.limit_in_bytes");
        size_t limit;
        if (f >> limit) {
            auto used = v2 ? counter("/sys/fs/cgroup/memory.stat", "anon")
                           : counter("/sys/fs/cgroup/memory/memory.stat", "total_rss");
            avail = std::min(avail, limit - std::min(limit, used));
        }
    }
    return avail;
}

struct Event {
    cudaEvent_t ev{};
    Event() { GPU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(ev); }
};

// Keep CUDA work on the same thread across layers, including destruction
// of any thread-owned device buffers and handles.
template <class State> struct TaskThread {
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    std::packaged_task<void()> task;
    std::unique_ptr<State> state;
    std::thread worker;
    TaskThread()
        : worker([this] {
              std::unique_lock lock(mutex);
              for (;;) {
                  cv.wait(lock, [&] { return stop || task.valid(); });
                  if (!task.valid())
                      break;
                  auto fn = std::move(task);
                  lock.unlock();
                  fn();
                  lock.lock();
              }
              state.reset();
          }) {}
    std::future<void> submit(std::function<void()> fn) {
        std::lock_guard lock(mutex);
        require(!task.valid(), "busy expert worker");
        task = std::packaged_task<void()>(std::move(fn));
        auto result = task.get_future();
        cv.notify_one();
        return result;
    }
    ~TaskThread() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

// One disk reader per GPU. The RAM tier holds packed bytes for nonresident
// banks only. DMA uses a bounded staging ring, never the pageable RAM tier.
struct DiskReader {
    static constexpr size_t block = 4096, chunk = 4 * MiB;
    struct File {
        int buffered, direct;
        std::atomic<bool> fallback{false};
        explicit File(const fs::path &path)
            : buffered(open(path.c_str(), O_RDONLY | O_CLOEXEC)),
              direct(buffered < 0 ? -1 : open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)) {
            require(buffered >= 0, "cannot reopen " + path.string());
            if (direct < 0)
                useBuffered();
        }
        void useBuffered() {
            if (!fallback.exchange(true))
                fprintf(stderr, "direct I/O unavailable, using bounded buffered reads\n");
        }
        ~File() {
            if (direct >= 0)
                close(direct);
            close(buffered);
        }
        void read(U *data, size_t pos, size_t bytes, size_t need) {
            size_t done = 0;
            while (done < need) {
                bool plain = fallback || done;
                ssize_t got = pread(plain ? buffered : direct, data + done, bytes - done, pos + done);
                if (got < 0 && errno == EINTR)
                    continue;
                if (got < 0 && !plain && (errno == EINVAL || errno == EOPNOTSUPP)) {
                    useBuffered();
                    continue;
                }
                require(got > 0, "short expert read");
                done += got;
            }
        }
    };
    struct Page {
        Event free;
        U *storage = nullptr;
        Page() { GPU(cudaMallocHost(&storage, chunk + block)); }
        ~Page() { cudaFreeHost(storage); }
        U *data() { return reinterpret_cast<U *>((uintptr_t(storage) + block - 1) & ~(block - 1)); }
    };
    struct Job {
        File *file;
        size_t pos, bytes;
        U *dst, *cache;
    };
    struct Queue {
        vector<Job> jobs;
        std::atomic<size_t> next{0};
        void clear() {
            jobs.clear();
            next = 0;
        }
    };
    struct Lane {
        Page pages[2];
        size_t index = 0;
        void drain(Queue &queue, cudaStream_t stream) {
            for (;;) {
                size_t i = queue.next.fetch_add(1);
                if (i >= queue.jobs.size())
                    break;
                auto &j = queue.jobs[i];
                Page &page = pages[index++ % 2];
                GPU(cudaEventSynchronize(page.free.ev));
                size_t pad = j.pos % block;
                U *data = page.data() + pad;
                if (j.file) {
                    size_t len = (j.bytes + pad + block - 1) / block * block;
                    j.file->read(page.data(), j.pos - pad, len, j.bytes + pad);
                } else
                    std::memcpy(data, j.cache, j.bytes);
                GPU(cudaMemcpyAsync(j.dst, data, j.bytes, cudaMemcpyHostToDevice, stream));
                GPU(cudaEventRecord(page.free.ev, stream));
                if (j.file && j.cache)
                    std::memcpy(j.cache, data, j.bytes);
            }
        }
    };
    struct Bank {
        std::unique_ptr<U[]> bytes;
        bool ready = false;
        ExpertUse predicted{}, heat{};
        bool sparse = false;
        SparsePolicy policy;
        double seconds = 0, sequential = 0;

        size_t missing(const ExpertUse &exact, ExpertUse &out, int count) const {
            size_t misses = 0;
            for (int i = 0; i < count; ++i) {
                out[i] = exact[i] && !predicted[i];
                misses += out[i];
            }
            return misses;
        }
        size_t observe(const ExpertUse &used, int count, bool canSkip) {
            size_t active = 0, forecast = 0;
            for (int i = 0; i < count; ++i) {
                active += used[i];
                predicted[i] = predict(heat[i], used[i]);
                forecast += predicted[i];
            }
            sparse = canSkip && policy.choose(forecast, count, sparse ? seconds : 0, sequential);
            return active;
        }
    };
    // A repair reuses the original RAM prefix and fills only holes on disk.
    // Never reallocate or free the prefix between a prefetch and its repair.
    struct Batch {
        Bank *bank;
        const ExpertUse *mask;
        bool repair;
    };
    std::map<fs::path, File> files;
    std::array<Bank, layers> banks;
    Queue reads, hits;
    static constexpr int maxLanes = 8;
    std::unique_ptr<TaskThread<Lane>[]> lanes;
    ReadDepth depth;
    double sequential = 0;
    TaskThread<Lane> prefetch;
    size_t capacity = 0, diskBytes = 0, ramBytes = 0;
    bool stopGrowing = false;
    int device, limit;
    DiskReader(int device, int gpus) : device(device), limit(std::max(2, maxLanes / gpus)) {
        lanes = std::make_unique<TaskThread<Lane>[]>(limit);
        for (int i = 0; i < limit; ++i)
            lanes[i].state = std::make_unique<Lane>();
    }
    void reservePrefix(Bank &b, size_t available) {
        if (available < reserve / 2) {
            b.bytes.reset();
            b.ready = false;
            stopGrowing = true;
        }
        if (b.bytes || stopGrowing)
            return;
        if (available >= capacity + reserve)
            b.bytes.reset(new (std::nothrow) U[capacity]);
        if (!b.bytes) {
            fprintf(stderr, "GPU %d: limiting RAM cache due to memory pressure\n", device);
            stopGrowing = true;
        }
    }
    Batch begin(int layer, bool resident, const ExpertUse *missing = nullptr) {
        reads.clear();
        hits.clear();
        auto &b = banks[layer];
        if (!missing && !resident && capacity)
            reservePrefix(b, hostBudget());
        return {&b, missing ? missing : (b.sparse ? &b.predicted : nullptr), missing != nullptr};
    }
    void copy(const Batch &batch, const Tensor &t, size_t skip, size_t bytes, U *dst, size_t offset,
              size_t stride) {
        if (batch.repair && !stride)
            return;
        auto &bank = *batch.bank;
        size_t pos = t.data - static_cast<const char *>(t.file.get()) + skip;
        size_t keep = bank.bytes && offset < capacity ? std::min(capacity - offset, bytes) : 0;
        auto &file = files.try_emplace(t.path, t.path).first->second;
        auto enqueue = [&](size_t i, size_t end) {
            bool hit = i < keep && bank.ready;
            auto &queue = hit ? hits : reads;
            (hit ? ramBytes : diskBytes) += end - i;
            while (i < end) {
                size_t n = std::min(chunk - (pos + i) % block, end - i);
                U *cache = i < keep ? bank.bytes.get() + offset + i : nullptr;
                queue.jobs.push_back({hit ? nullptr : &file, pos + i, n, dst + i, cache});
                i += n;
            }
        };
        if (!batch.repair)
            enqueue(0, keep);
        if (batch.mask && stride)
            runs(batch.mask->data(), stride, keep, bytes, enqueue);
        else
            enqueue(keep, bytes);
    }
    void flush(const Batch &batch, cudaStream_t stream) {
        auto start = Clock::now();
        std::array<std::future<void>, maxLanes> tasks;
        auto &b = *batch.bank;
        size_t n = 0;
        try {
            size_t jobs = reads.jobs.size() + hits.jobs.size();
            size_t width = std::min<size_t>(b.sparse ? limit : depth.width(limit), jobs);
            // Engage both tiers at once. Any lane that runs dry helps the other queue.
            size_t host = hits.jobs.empty() ? 0 : std::max<size_t>(1, width * hits.jobs.size() / jobs / 2);
            for (size_t i = 0; i < width; ++i)
                tasks[n++] = lanes[i].submit([this, i, host, stream] {
                    GPU(cudaSetDevice(device));
                    auto &lane = *lanes[i].state;
                    lane.drain(i < host ? hits : reads, stream);
                    lane.drain(i < host ? reads : hits, stream);
                });
            for (size_t i = 0; i < n; ++i)
                tasks[i].get();
        } catch (...) {
            for (auto &task : tasks)
                if (task.valid())
                    task.wait();
            throw;
        }
        b.ready = bool(b.bytes);
        double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        if (batch.repair) {
            b.seconds += elapsed;
        } else {
            b.seconds = elapsed;
            if (!b.sparse) {
                depth.observe(elapsed);
                if (!hits.jobs.empty() || !capacity)
                    sequential = sequential ? 0.8 * sequential + 0.2 * elapsed : elapsed;
            }
            b.sequential = sequential;
        }
    }
};
} // namespace fastllm::magi2::stream
