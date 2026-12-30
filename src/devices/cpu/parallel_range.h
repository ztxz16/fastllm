#pragma once

#include "fastllm.h"
#include "devices/cpu/alivethreadpool.h"
#include <algorithm>
#include <functional>
#include <vector>

namespace fastllm {
// Dispatch a contiguous range to the currently active interval in the shared
// pool. Complete every task before releasing the closure or its input buffers.
inline void CpuParallelFor(int count, const std::function<void(int, int)> &function) {
    if (count <= 0) return;
    auto *pool = GetAlivePool();
    const int first = pool->curActivateThreadInterval.first;
    const int threads = std::min(count, pool->curActivateThreadInterval.second - first);
    if (threads <= 1) {
        function(0, count);
        return;
    }
    struct Task final : MultiThreadBaseOp {
        int begin, end;
        const std::function<void(int, int)> &fn;
        Task(int begin, int end, const std::function<void(int, int)> &fn) : begin(begin), end(end), fn(fn) {}
        void Run() override { fn(begin, end); }
    };
    std::vector<Task> tasks;
    tasks.reserve(threads);
    for (int t = 0; t < threads; ++t) {
        tasks.emplace_back(int64_t(count) * t / threads, int64_t(count) * (t + 1) / threads, function);
    }
    for (int t = 0; t < threads; ++t) pool->PushOp(first + t, &tasks[t]);
    for (int t = 0; t < threads; ++t) pool->Wait(first + t);
}
}
