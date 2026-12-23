#pragma once

namespace fastllm {
    // Speculative batches encounter many small row counts during a request.
    // Permit CUDA Graph capture while skipping first-use GEMM timing trials.
    class CudaLtHeuristicScope {
        inline static thread_local bool active = false;
        bool previous = active;
    public:
        CudaLtHeuristicScope() { active = true; }
        ~CudaLtHeuristicScope() { active = previous; }
        CudaLtHeuristicScope(const CudaLtHeuristicScope &) = delete;
        CudaLtHeuristicScope &operator=(const CudaLtHeuristicScope &) = delete;
        static bool Active() { return active; }
    };
}
