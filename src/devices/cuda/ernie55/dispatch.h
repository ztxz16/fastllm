#pragma once

namespace fastllm {
bool CudaCutlassFp8Allowed(int rows);
bool CudaCutlassFp8Allowed(int rows, int defaultMinBatch);
}

namespace fastllm::ernie55 {
// Only rank workers opt into ERNIE's projection and attention tuning.
// A nested batch forward can lower the FP8 threshold for its own shape.
class ScopedDispatch {
public:
    explicit ScopedDispatch(int minBatch = 8) : previous(current) { current = minBatch; }
    ~ScopedDispatch() { current = previous; }
    ScopedDispatch(const ScopedDispatch &) = delete;
    ScopedDispatch &operator=(const ScopedDispatch &) = delete;
    static bool Active() { return current != 0; }
    static int CutlassMinBatch() { return current ? current : 8; }
private:
    inline static thread_local int current = 0;
    int previous;
};
} // namespace fastllm::ernie55
