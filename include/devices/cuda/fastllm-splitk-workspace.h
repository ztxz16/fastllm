#pragma once

#include <cstddef>

// One bank per executable graph. Warmup measures the number of arrival
// counters; capture assigns disjoint slices, including to parallel branches.
class FastllmCudaSplitKGraphCounters {
public:
    FastllmCudaSplitKGraphCounters() = default;
    ~FastllmCudaSplitKGraphCounters();
    FastllmCudaSplitKGraphCounters(const FastllmCudaSplitKGraphCounters &) = delete;
    FastllmCudaSplitKGraphCounters &operator=(const FastllmCudaSplitKGraphCounters &) = delete;
    void Reserve();
    void Release();

    class Scope {
    public:
        enum Mode { Measure, Capture };
        Scope(FastllmCudaSplitKGraphCounters &bank, Mode mode);
        ~Scope();
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        static int *Take(std::size_t words);
    private:
        static thread_local Scope *current;
        Scope *previous;
        FastllmCudaSplitKGraphCounters &bank;
        Mode mode;
        std::size_t used = 0;
    };
private:
    int *data = nullptr;
    std::size_t required = 0, capacity = 0;
};
