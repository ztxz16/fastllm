#pragma once

#include <cstddef>
#include <functional>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace fastllm {
class CudaWorkspaceExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
class CudaRequestWorkspaceExhausted : public CudaWorkspaceExhausted {
public:
    using CudaWorkspaceExhausted::CudaWorkspaceExhausted;
};

// The scheduler installs this only inside a request cleanup handler.
// Never propagate that permission to GPU worker threads.
class CudaRequestWorkspaceScope {
    inline static thread_local bool active = false;
    bool previous;
public:
    explicit CudaRequestWorkspaceScope(bool enabled) : previous(active) { active = enabled; }
    ~CudaRequestWorkspaceScope() { active = previous; }
    static bool Enabled() { return active; }
    CudaRequestWorkspaceScope(const CudaRequestWorkspaceScope &) = delete;
    CudaRequestWorkspaceScope &operator=(const CudaRequestWorkspaceScope &) = delete;
};

class PagedKVExhausted : public CudaWorkspaceExhausted {
public:
    using CudaWorkspaceExhausted::CudaWorkspaceExhausted;
};
// A bounded CUDA arena. Allocate/release outside graph capture and order device
// work before reusing freed storage. Outstanding allocations retain their owner.
class CudaWorkspace {
public:
    CudaWorkspace(int device, size_t bytes);
    // A growable pool can reduce a new slab under memory pressure, down to
    // the actual allocation size. Fixed-budget arenas keep the two-arg API.
    CudaWorkspace(int device, size_t bytes, size_t minimumBytes);
    struct Region { void *data; size_t bytes; };
    // Borrow immutable-address storage. The release callback restores its
    // owner only after every allocation and CUDA completion fence retires.
    CudaWorkspace(int device, std::vector<Region> regions, std::function<void()> release);
    ~CudaWorkspace();
    CudaWorkspace(const CudaWorkspace&) = delete;
    CudaWorkspace &operator=(const CudaWorkspace&) = delete;
    int Device() const { return device; }
    size_t Capacity() const { return capacity; }
    size_t PeakBytes() const;
    size_t LiveBytes() const;
    void *Allocate(size_t bytes);
    void Free(void *pointer);
    void FreeAfterStream(void *pointer, void *stream, bool currentThread = false);
    bool Borrowed() const { return bool(release); }
private:
    int device;
    size_t capacity;
    void *base = nullptr;
    std::function<void()> release;
    struct PendingEvent {
        void *threadTag;
        int device;
        void *event;
    };
    std::vector<PendingEvent> pending;
    void FreeLocked(void *pointer);
    mutable std::mutex mutex;
    std::map<size_t, size_t> available, allocated;
    size_t liveBytes = 0, peakBytes = 0;
};

// Lease only completed, unpinned big buffers from the eager pool. May fail without allocating.
std::shared_ptr<CudaWorkspace> BorrowIdleCudaWorkspace(int device, size_t bytes);

std::shared_ptr<CudaWorkspace> SetCudaWorkspace(std::shared_ptr<CudaWorkspace> workspace);
bool TryAllocateCudaWorkspace(int device, size_t bytes, void **pointer);
// Explicit allocation for persistent storage, without redirecting scratch
// allocations on the calling thread. The allocation retains its arena owner.
void *AllocateCudaWorkspace(const std::shared_ptr<CudaWorkspace> &workspace, size_t bytes);
void *AllocateCudaWorkspace(const std::shared_ptr<CudaWorkspace> &workspace, size_t bytes,
                            bool reportExhaustion);
bool IsCudaWorkspacePointer(void *pointer);
bool TryFreeCudaWorkspace(void *pointer);
bool TryFreeCudaWorkspaceAfterStream(void *pointer, void *stream);

// Device-wide backing storage for the ordinary CUDA allocator. Unlike a
// WorkspaceScope, this sits below the cache/graph pool: graph pins and deferred
// reuse keep their existing semantics. No driver allocation is attempted when
// the reservation is exhausted. Destroying the reservation disables admission;
// outstanding cached blocks retain the backing storage until their last free.
class CudaMemoryReservation {
public:
    CudaMemoryReservation(int device, size_t bytes);
    // Publish an arena already charged to the model before KV sizing.
    explicit CudaMemoryReservation(std::shared_ptr<CudaWorkspace> backing);
    ~CudaMemoryReservation();
    CudaMemoryReservation(const CudaMemoryReservation&) = delete;
    CudaMemoryReservation &operator=(const CudaMemoryReservation&) = delete;
private:
    std::shared_ptr<CudaWorkspace> workspace;
};
bool HasCudaReservation(int device);
bool TryAllocateCudaReservation(int device, size_t bytes, void **pointer);
bool IsCudaReservationPointer(void *pointer);
// Caller provides cudaFree-equivalent completion ordering before release.
bool TryFreeCudaReservation(void *pointer);

class CudaWorkspaceScope {
public:
    explicit CudaWorkspaceScope(std::shared_ptr<CudaWorkspace> workspace)
        : previous(SetCudaWorkspace(std::move(workspace))) {}
    ~CudaWorkspaceScope() { SetCudaWorkspace(std::move(previous)); }
    CudaWorkspaceScope(const CudaWorkspaceScope&) = delete;
    CudaWorkspaceScope &operator=(const CudaWorkspaceScope&) = delete;
private:
    std::shared_ptr<CudaWorkspace> previous;
};
}
