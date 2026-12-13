#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif

namespace fastllm {
// One producer. A batch ends when the last Down tile finishes. An idle
// helper may still be returning from Drain, or may not have started yet.
// Only a successful claim permits access to the batch's buffers.
template<int MaxExperts>
class HostMoeRows {
    static constexpr uint64_t pending = 0xffff;
    static_assert(MaxExperts > 0 && MaxExperts < pending);
    static constexpr uint64_t tagMask = ~pending;
    struct alignas(64) Expert {
        std::atomic<int> remaining{0};
        std::atomic<uint64_t> down{0};
    };
    Expert experts[MaxExperts];
    alignas(64) std::atomic<uint64_t> gate{0};
    alignas(64) std::atomic<int> unfinished{0};
    alignas(64) uint64_t generation = 0;
    int gateRows, downRows, gateChunk, downChunk, gateParts, downParts;

    // Return a one-based ticket. Zero means exhausted or superseded.
    // Stale helpers can only inspect atomics, even during the next Reset.
    static int Claim(std::atomic<uint64_t> &head, uint64_t tag) {
        auto h = head.load(std::memory_order_acquire);
        while ((h & tagMask) == tag && (h & pending)) {
            if ((h & pending) == pending) return -1;
            if (head.compare_exchange_weak(h, h - 1, std::memory_order_acquire,
                                           std::memory_order_acquire))
                return int(h & pending);
        }
        return 0;
    }

public:
    struct Batch { uint64_t tag; int count; };

    // One producer publishes the same batch to every helper. A lagging
    // thread can skip completed batches because Claim validates the tag.
    class Helpers {
        alignas(64) std::atomic<uint64_t> message{0};
        alignas(64) std::atomic<int> sleeping{0};
        std::mutex mutex;
        std::condition_variable wake;
        unsigned warmup = 0;
        std::vector<std::thread> threads;

        template<class Run>
        void Loop(Run run) {
            using Clock = std::chrono::steady_clock;
            uint64_t seen = 0;
            auto active = Clock::now();
            unsigned spins = 0;
            for (;;) {
                const auto next = message.load(std::memory_order_acquire);
                if (next != seen) {
                    if (next == pending) return;
                    seen = next;
                    run(Batch{next & tagMask, int(next & pending)});
                    active = Clock::now();
                    continue;
                }
                Relax(spins++);
                if ((spins & 255) || Clock::now() - active < std::chrono::milliseconds(20)) continue;
                std::unique_lock<std::mutex> lock(mutex);
                const auto prior = warmup;
                // Pair with the publisher's store-then-load. It sees the
                // sleeper or the predicate sees the message before parking.
                sleeping.fetch_add(1, std::memory_order_seq_cst);
                wake.wait(lock, [&] {
                    return message.load(std::memory_order_seq_cst) != seen || warmup != prior;
                });
                sleeping.fetch_sub(1, std::memory_order_relaxed);
                active = Clock::now();
            }
        }

    public:
        template<class Run>
        void Start(int count, Run run) {
            message.store(0, std::memory_order_relaxed);
            threads.reserve(count);
            for (int i = 0; i < count; ++i)
                threads.emplace_back([this, run] { Loop(run); });
        }

        std::thread &Thread(int i) { return threads[i]; }

        void Wake() {
            if (!sleeping.load(std::memory_order_seq_cst)) return;
            std::lock_guard<std::mutex> lock(mutex);
            ++warmup;
            wake.notify_all();
        }

        void Publish(Batch batch) {
            message.store(batch.tag | batch.count, std::memory_order_seq_cst);
            Wake();
        }

        void Stop() {
            if (threads.empty()) return;
            message.store(pending, std::memory_order_seq_cst);
            Wake();
            for (auto &thread : threads) thread.join();
            threads.clear();
        }

        ~Helpers() { Stop(); }
    };

    Batch Reset(int n, int workers, int intermediate, int hidden) {
        gateRows = intermediate;
        downRows = hidden;
        // Each row has a single writer. Round to whole FP32 cache lines.
        auto chunk = [](int rows, int parts) {
            return ((rows - 1) / parts / 16 + 1) * 16;
        };
        // Leave 48 bits for the generation, even with many workers.
        constexpr int maxParts = int(pending - 1) / MaxExperts;
        const int parts = workers == 1 ? 1 : std::min(maxParts, 4 * workers);
        gateChunk = chunk(gateRows, parts);
        gateParts = 1 + (gateRows - 1) / gateChunk;
        // Down reads one matrix, versus two for Gate/Up. Avoid turning
        // the shorter dot products into more queue traffic. Keep enough
        // work for the whole team even when there is just one expert.
        const int downBudget = std::max(gateParts, 1 + (workers - 1) / std::max(1, n));
        downChunk = chunk(downRows, std::min(parts, downBudget));
        downParts = 1 + (downRows - 1) / downChunk;
        generation += pending + 1;
        for (int i = 0; i < n; ++i) {
            experts[i].remaining.store(gateParts, std::memory_order_relaxed);
            experts[i].down.store(generation | pending, std::memory_order_relaxed);
        }
        unfinished.store(n * downParts, std::memory_order_relaxed);
        gate.store(generation | (gateParts * n), std::memory_order_release);
        return {generation, n};
    }

    template<class Project>
    void Drain(Batch batch, Project project) {
        while (int ticket = Claim(gate, batch.tag)) {
            const int i = batch.count * gateParts - ticket;
            const int e = i / gateParts, first = (i % gateParts) * gateChunk;
            project(e, true, first, std::min(first + gateChunk, gateRows));
            auto &job = experts[e];
            // Publish this expert's Down tiles only after all its Gate/Up
            // writers have released their partial results.
            if (job.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
                job.down.store(batch.tag | downParts, std::memory_order_release);
        }
        for (unsigned spins = 0;; ++spins) {
            bool waiting = false;
            int completed = 0;
            for (int e = 0; e < batch.count; ++e) {
                int ticket;
                while ((ticket = Claim(experts[e].down, batch.tag)) > 0) {
                    const int first = (downParts - ticket) * downChunk;
                    project(e, false, first, std::min(first + downChunk, downRows));
                    ++completed;
                }
                waiting |= ticket < 0;
            }
            if (completed) unfinished.fetch_sub(completed, std::memory_order_release);
            if (!waiting) return;
            Relax(spins);
        }
    }

    bool Done() const { return unfinished.load(std::memory_order_acquire) == 0; }

    void Wait() const {
        for (unsigned spins = 0; !Done(); ++spins) Relax(spins);
    }

private:
    static void Relax(unsigned spins) {
#if defined(_M_X64) || defined(_M_IX86)
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
        if ((spins & 4095) == 4095) std::this_thread::yield();
    }
};
} // namespace fastllm
