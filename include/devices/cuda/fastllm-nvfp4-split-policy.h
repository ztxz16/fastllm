#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace fastllm {

// One bit per token, including prompt routes and routes that ran on the CPU.
// Aging is lazy so unused experts never require a table-wide update.
struct NVFP4Reuse {
    using Mask = uint64_t;
    uint32_t epoch;
    Mask mask;
#ifdef __CUDACC__
    __host__ __device__
#endif
    static uint32_t Sweep(unsigned long long step, int layers) {
        // LRU steps start at one. All layers in a sweep must see the same
        // age, including the final layer and the graph-tail planner.
        return uint32_t((step ? step - 1 : 0) / layers);
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    Mask Recent(uint32_t now) const {
        const uint32_t delta = now - epoch;
        return delta >= 64 ? 0 : mask << delta;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static unsigned Score(Mask bits) {
        // Retain recurring experts across short gaps, but favor the latest four sweeps.
#ifdef __CUDA_ARCH__
        return __popcll(bits) + 3 * __popc(unsigned(bits) & 15u);
#else
        unsigned score = 0;
        for (unsigned i = 0; bits; ++i, bits >>= 1) if (bits & 1) score += i < 4 ? 4 : 1;
        return score;
#endif
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static bool Admit(Mask incoming, Mask victim) {
        return incoming > 1 && Score(incoming) >= Score(victim);
    }
};

// A graph shares one set of CPU workers and one refill path across the
// homogeneous NVFP4 layers. Estimate those two resources independently:
// time waiting for CPU completion is not time spent transferring weights.
class NVFP4SplitPolicy {
    struct Window {
        std::array<double, 15> values{};
        unsigned next = 0, size = 0;
        void Add(double us) {
            if (!(us > 0)) return;
            values[next] = us;
            next = (next + 1) % values.size();
            if (size < values.size()) ++size;
        }
        double Median() const {
            if (!size) return 0;
            auto ordered = values;
            std::sort(ordered.begin(), ordered.begin() + size);
            return (ordered[(size - 1) / 2] + ordered[size / 2]) * .5;
        }
    };
    Window cpu, bus, resident;
    // CPU workers split rows within a batch. Waking the pool once for
    // three experts does not cost three single-expert dispatches.
    struct Batch {
        Window service;
        uint64_t last = 0;
        double estimate = 0;
    };
    std::array<Batch, 9> batches{};
    uint64_t round = 0;
    unsigned quiet = 0;
    bool usedCpu = false;

public:
    double cpuUs = 0, transferUs = 0, baseUs = 0;
    bool probeCpu = false;

    void Observe(int misses, int onCpu, double workUs, double gpuUs, double totalUs, bool waited) {
        const int uploads = misses - onCpu;
        if (!misses) resident.Add(gpuUs);
        if (uploads > 0) bus.Add((gpuUs - baseUs) / uploads);
        if (onCpu > 0) {
            // The worker measures its service time even if the GPU hides it.
            // A mapped flag read can take several us even when it returns
            // ready on the first poll. Only a failed poll proves a late CPU.
            const double elapsed = waited ? std::max(totalUs, workUs) : workUs;
            cpu.Add(elapsed / onCpu);
            if (onCpu < int(batches.size())) {
                auto &b = batches[onCpu];
                if (round - b.last > 8) b.service = {};
                b.last = round;
                b.service.Add(elapsed);
            }
            usedCpu = true;
        }
    }

    // Called once after replay, never from the GPU wait path. A single
    // slow worker sample cannot permanently disable every hybrid split.
    void Finish() {
        cpuUs = cpu.Median();
        transferUs = bus.Median();
        baseUs = resident.Median();
        for (auto &b : batches) {
            b.estimate = (round - b.last <= 8 && b.service.size >= 3) ? b.service.Median() : 0;
        }
        ++round;
        quiet = usedCpu ? 0 : std::min(quiet + 1, 2u);
        probeCpu = quiet == 2;
        usedCpu = false;
    }

    // The next real miss may be in a different layer. All layers in a
    // replay share this flag and are ordered on the same inference stream.
#ifdef __CUDACC__
    __host__ __device__
#endif
    static int ApplyProbe(int &pending, int misses, int planned) {
        if (!pending || !misses) return planned;
        pending = 0;
        return planned ? planned : 1;
    }

    int CpuCount(int misses, int workers, int reusable = 0, bool background = false) const {
        if (misses <= 0 || workers <= 0) return 0;
        // A cold miss can finish on the CPU while CUDA computes the hits.
        // Without a background admission path, retain an upload opportunity
        // for recurring experts. Collect both timings even on single misses.
        const int limit = std::min(workers, misses - int(reusable > 0 && !background));
        if (cpu.size < 5 || bus.size < 5) {
            if (misses == 1) return bus.size >= 5 ? limit : 0;
            return std::min(limit, misses / 2);
        }
        const auto cost = [&](int n) {
            const int uploads = misses - n;
            double service = n * cpuUs;
            if (n < int(batches.size()) && batches[n].estimate > 0) {
                // Bound old batch estimates when system load changes.
                service = std::clamp(batches[n].estimate, service * .75, service * 1.25);
            }
            const double critical = std::max(service, baseUs + uploads * transferUs);
            // Recurring misses go to GPU first. Only charge for the
            // opportunities actually lost by reducing the upload count.
            const int deferred = background ? 0 : std::max(0, reusable - uploads);
            return critical + deferred * transferUs * .25;
        };
        int best = 0;
        double minUs = cost(0);
        for (int n = 1; n <= limit; ++n) {
            const double us = cost(n);
            // For near ties avoid transferring another low-score expert
            // and evicting an existing cache entry.
            minUs = std::min(minUs, us);
            if (us <= minUs * 1.03) best = n;
        }
        return best;
    }
};

} // namespace fastllm
