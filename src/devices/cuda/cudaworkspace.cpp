#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-prefill-workspace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace fastllm {
namespace {
struct WorkspaceOwners {
    std::mutex mutex;
    std::unordered_map<void*, std::shared_ptr<CudaWorkspace>> allocations;
};
WorkspaceOwners &Owners(const void *pointer) {
    // CUDA tensors in other translation units can be destroyed during process
    // shutdown. Keep the registry available regardless of static teardown order.
    static auto *owners = new std::array<WorkspaceOwners, 64>;
    // Every ordinary CUDA free also checks this registry. A single mutex
    // serializes TP ranks even when none of their scratch tensors are arena
    // slices. Mix high address bits: CUDA allocations are heavily aligned.
    uint64_t bits = reinterpret_cast<std::uintptr_t>(pointer);
    bits ^= bits >> 33;
    bits *= 0xff51afd7ed558ccdULL;
    bits ^= bits >> 33;
    return (*owners)[bits % owners->size()];
}
thread_local std::shared_ptr<CudaWorkspace> currentWorkspace;
thread_local const std::shared_ptr<CudaWorkspace> *prefillReservation = nullptr;
std::atomic<size_t> workspacePointers{0};
constexpr size_t alignment = 256;

struct Reservations {
    std::mutex mutex;
    std::map<int, std::weak_ptr<CudaWorkspace>> devices;
    std::unordered_map<void *, std::shared_ptr<CudaWorkspace>> allocations;
    std::atomic<size_t> count{0};
};
Reservations &Reserved() {
    static auto *state = new Reservations;
    return *state;
}
}

CudaMemoryReservation::CudaMemoryReservation(int device, size_t bytes) {
    auto &state = Reserved();
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        if (!state.devices[device].expired())
            throw std::runtime_error("CUDA device already has a serving reservation");
    }
    // Allocate before publication so the reservation cannot allocate from itself.
    workspace = std::make_shared<CudaWorkspace>(device, bytes);
    std::lock_guard<std::mutex> guard(state.mutex);
    if (!state.devices[device].expired())
        throw std::runtime_error("Concurrent CUDA serving reservation");
    state.devices[device] = workspace;
}

CudaMemoryReservation::CudaMemoryReservation(std::shared_ptr<CudaWorkspace> backing)
    : workspace(std::move(backing)) {
    if (!workspace) throw std::invalid_argument("CUDA reservation requires a backing arena");
    auto &state = Reserved();
    std::lock_guard<std::mutex> guard(state.mutex);
    auto &device = state.devices[workspace->Device()];
    if (!device.expired()) throw std::runtime_error("CUDA device already has a serving reservation");
    device = workspace;
}

CudaMemoryReservation::~CudaMemoryReservation() {
    auto &state = Reserved();
    std::lock_guard<std::mutex> guard(state.mutex);
    auto it = state.devices.find(workspace->Device());
    if (it != state.devices.end() && it->second.lock() == workspace)
        state.devices.erase(it);
}

CudaPrefillReservationScope::CudaPrefillReservationScope(const std::shared_ptr<CudaWorkspace> *workspace)
    : previous(std::exchange(prefillReservation, workspace)) {}
CudaPrefillReservationScope::~CudaPrefillReservationScope() { prefillReservation = previous; }

void *TryAllocatePrefillTemporary(int device, size_t bytes) {
    if (!prefillReservation || !*prefillReservation || (*prefillReservation)->Device() != device)
        return nullptr;
    return AllocateCudaWorkspace(*prefillReservation, bytes, false);
}

bool HasCudaReservation(int device) {
    auto &state = Reserved();
    std::lock_guard<std::mutex> guard(state.mutex);
    auto it = state.devices.find(device);
    return it != state.devices.end() && !it->second.expired();
}

bool TryAllocateCudaReservation(int device, size_t bytes, void **pointer) {
    auto &state = Reserved();
    std::shared_ptr<CudaWorkspace> owner;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        auto it = state.devices.find(device);
        if (it != state.devices.end()) owner = it->second.lock();
    }
    const bool required = bool(owner);
    if (!owner && prefillReservation && *prefillReservation &&
            (*prefillReservation)->Device() == device)
        owner = *prefillReservation;
    if (!owner) return false;
    *pointer = owner->Allocate(bytes);
    if (*pointer) {
        std::lock_guard<std::mutex> guard(state.mutex);
        state.allocations.emplace(*pointer, std::move(owner));
        state.count.fetch_add(1, std::memory_order_release);
    }
    // Hard serving budgets reclaim idle cache and retry. A scoped prefill
    // block merely supplies misses, so larger shapes keep the normal fallback.
    return required || *pointer;
}

bool IsCudaReservationPointer(void *pointer) {
    auto &state = Reserved();
    if (!state.count.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> guard(state.mutex);
    return state.allocations.count(pointer) != 0;
}

bool TryFreeCudaReservation(void *pointer) {
    auto &state = Reserved();
    if (!state.count.load(std::memory_order_acquire)) return false;
    std::shared_ptr<CudaWorkspace> owner;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        auto it = state.allocations.find(pointer);
        if (it == state.allocations.end()) return false;
        owner = std::move(it->second);
        state.allocations.erase(it);
        state.count.fetch_sub(1, std::memory_order_release);
    }
    owner->Free(pointer);
    return true;
}

CudaWorkspace::CudaWorkspace(int device, size_t bytes)
    : CudaWorkspace(device, bytes, 0) {}

CudaWorkspace::CudaWorkspace(int device, size_t bytes, size_t minimumBytes)
    : device(device), capacity(bytes - bytes % alignment) {
    if (capacity == 0) throw std::invalid_argument("CUDA workspace must contain at least 256 bytes");
    if (minimumBytes > capacity) throw std::invalid_argument("Invalid CUDA workspace minimum");
    const size_t minimum = minimumBytes ? (minimumBytes + alignment - 1) / alignment * alignment : capacity;
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(device);
    if (minimumBytes) {
        for (;;) {
            const auto result = FastllmCudaTryDirectMalloc(&base, capacity);
            if (result != FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) break;
            if (capacity == minimum) {
                FastllmCudaSetDevice(previous);
                throw CudaWorkspaceExhausted("Insufficient memory for CUDA workspace");
            }
            capacity = std::max(minimum, capacity / 2 / alignment * alignment);
        }
    } else {
        base = FastllmCudaDirectMalloc(capacity);
    }
    FastllmCudaSetDevice(previous);
    if (!base) throw std::runtime_error("Cannot allocate CUDA workspace");
    available.emplace(reinterpret_cast<std::uintptr_t>(base), capacity);
}

CudaWorkspace::CudaWorkspace(int device, std::vector<Region> regions,
                             std::function<void()> release)
    : device(device), capacity(0), release(std::move(release)) {
    if (!this->release || regions.empty()) throw std::invalid_argument("invalid borrowed CUDA workspace");
    for (const auto &region : regions) {
        const auto address = reinterpret_cast<std::uintptr_t>(region.data);
        if (!address || address % alignment || !region.bytes || region.bytes % alignment ||
            region.bytes > std::numeric_limits<size_t>::max() - address)
            throw std::invalid_argument("unaligned borrowed CUDA workspace");
        auto next = available.lower_bound(address);
        if ((next != available.end() && address + region.bytes > next->first) ||
            (next != available.begin() && std::prev(next)->first + std::prev(next)->second > address))
            throw std::invalid_argument("overlapping borrowed CUDA workspace");
        available.emplace(address, region.bytes);
        capacity += region.bytes;
    }
}

CudaWorkspace::~CudaWorkspace() {
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(device);
    for (auto &fence : streamFences) {
        if (fence.seq > 0 && fence.event) FastllmCudaEventSynchronize(fence.event);
        if (fence.event) FastllmCudaEventDestroy(fence.event);
    }
    streamFences.clear();
    if (release) {
        if (GetFastllmEnv().printProfile) std::fprintf(stderr,
            "[Fastllm] Borrowed workspace cuda:%d: peak %.2f MiB / %.2f MiB.\n",
            device, peakBytes / 1048576.0, capacity / 1048576.0);
        release();
    } else {
        ForceDeviceSync();
        FastllmCudaDirectFree(base);
    }
    FastllmCudaSetDevice(previous);
}

size_t CudaWorkspace::PeakBytes() const {
    std::lock_guard<std::mutex> guard(mutex);
    return peakBytes;
}
size_t CudaWorkspace::LiveBytes() const {
    std::lock_guard<std::mutex> guard(mutex);
    return liveBytes;
}

namespace {
void *CurrentThreadStreamTag() {
    static std::atomic<std::uintptr_t> nextId{1};
    thread_local std::uintptr_t tag = (nextId.fetch_add(1, std::memory_order_relaxed) << 1) | 1u;
    return reinterpret_cast<void *>(tag);
}
}

void *CudaWorkspace::Allocate(size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - alignment + 1) return nullptr;
    bytes = std::max(alignment, (bytes + alignment - 1) / alignment * alignment);
    std::lock_guard<std::mutex> guard(mutex);
    // Reuse across host/GPU worker streams with O(streams) device-side fences;
    // same-thread per-thread default stream on this->device is FIFO so no
    // redundant self-waits or per-free event creation/query storms occur.
    if (!streamFences.empty()) {
        void *callerTag = CurrentThreadStreamTag();
        auto &waited = waitedFenceSeq[callerTag];
        if (waited.size() < streamFences.size()) waited.resize(streamFences.size(), 0);
        int previous = -1;
        bool switched = false;
        for (size_t i = 0; i < streamFences.size(); ++i) {
            const auto &fence = streamFences[i];
            if (fence.seq == 0) continue;
            if (fence.isCurrentThread && fence.threadTag == callerTag) continue;
            if (waited[i] < fence.seq) {
                if (!switched) {
                    previous = FastllmCudaGetDevice();
                    if (previous != device) {
                        FastllmCudaSetDevice(device);
                        switched = true;
                    }
                }
                FastllmCudaCurrentThreadStreamWaitEvent(fence.event);
                waited[i] = fence.seq;
            }
        }
        if (switched) FastllmCudaSetDevice(previous);
    }
    auto best = available.end();
    for (auto it = available.begin(); it != available.end(); ++it) {
        if (it->second >= bytes && (best == available.end() || it->second < best->second)) best = it;
    }
    if (best == available.end()) return nullptr;
    const size_t offset = best->first, remaining = best->second - bytes;
    allocated.emplace(offset, bytes);
    available.erase(best);
    if (remaining) available.emplace(offset + bytes, remaining);
    liveBytes += bytes;
    peakBytes = std::max(peakBytes, liveBytes);
    return reinterpret_cast<void *>(offset);
}

void CudaWorkspace::Free(void *pointer) {
    std::lock_guard<std::mutex> guard(mutex);
    FreeLocked(pointer);
}

void CudaWorkspace::FreeAfterStream(void *pointer, void *stream, bool currentThread) {
    // An explicit stream may be cudaStreamPerThread (0x2) or default stream on
    // several host threads; key sentinel streams per calling thread as well,
    // and always keep this->device active for event creation and recording.
    const bool perThreadKey = currentThread || reinterpret_cast<std::uintptr_t>(stream) <= 2;
    void *tag = perThreadKey ? CurrentThreadStreamTag() : nullptr;
    void *keyStream = currentThread ? nullptr : stream;
    std::lock_guard<std::mutex> guard(mutex);
    FreeLocked(pointer);
    size_t idx = streamFences.size();
    for (size_t i = 0; i < streamFences.size(); ++i) {
        if (streamFences[i].isCurrentThread == currentThread &&
            streamFences[i].threadTag == tag &&
            streamFences[i].stream == keyStream) {
            idx = i;
            break;
        }
    }
    const int previous = FastllmCudaGetDevice();
    if (previous != device) FastllmCudaSetDevice(device);
    if (idx == streamFences.size()) {
        StreamFence fence;
        fence.isCurrentThread = currentThread;
        fence.threadTag = tag;
        fence.stream = keyStream;
        fence.event = FastllmCudaEventCreate();
        streamFences.push_back(fence);
    }
    StreamFence &fence = streamFences[idx];
    if (currentThread) FastllmCudaEventRecordCurrentThread(fence.event);
    else FastllmCudaEventRecord(fence.event, stream);
    if (previous != device) FastllmCudaSetDevice(previous);
    ++fence.seq;
}

void CudaWorkspace::FreeLocked(void *pointer) {
    size_t offset = reinterpret_cast<std::uintptr_t>(pointer);
    auto live = allocated.find(offset);
    if (live == allocated.end()) throw std::logic_error("Invalid CUDA workspace release");
    size_t bytes = live->second;
    liveBytes -= bytes;
    allocated.erase(live);
    auto next = available.lower_bound(offset);
    if (next != available.begin()) {
        auto previous = std::prev(next);
        if (previous->first + previous->second == offset) {
            offset = previous->first;
            bytes += previous->second;
            available.erase(previous);
        }
    }
    if (next != available.end() && offset + bytes == next->first) {
        bytes += next->second;
        available.erase(next);
    }
    available.emplace(offset, bytes);
}

std::shared_ptr<CudaWorkspace> SetCudaWorkspace(std::shared_ptr<CudaWorkspace> workspace) {
    auto previous = std::move(currentWorkspace);
    currentWorkspace = std::move(workspace);
    return previous;
}

bool TryAllocateCudaWorkspace(int device, size_t bytes, void **pointer) {
    auto owner = currentWorkspace;
    if (!owner || owner->Device() != device) return false;
    *pointer = AllocateCudaWorkspace(owner, bytes);
    return true;
}

void *AllocateCudaWorkspace(const std::shared_ptr<CudaWorkspace> &owner, size_t bytes) {
    return AllocateCudaWorkspace(owner, bytes, true);
}

void *AllocateCudaWorkspace(const std::shared_ptr<CudaWorkspace> &owner, size_t bytes,
                            bool reportExhaustion) {
    void *pointer = owner->Allocate(bytes);
    if (pointer) {
        auto &owners = Owners(pointer);
        std::lock_guard<std::mutex> guard(owners.mutex);
        owners.allocations.emplace(pointer, owner);
        workspacePointers.fetch_add(1, std::memory_order_release);
    } else if (reportExhaustion) {
        fprintf(stderr, "[Fastllm] CUDA arena exhausted: request %.2f MiB, live %.2f MiB, capacity %.2f MiB.\n",
                bytes / 1048576.0, owner->LiveBytes() / 1048576.0, owner->Capacity() / 1048576.0);
    }
    return pointer;
}

bool IsCudaWorkspacePointer(void *pointer) {
    if (workspacePointers.load(std::memory_order_acquire) == 0) return false;
    auto &owners = Owners(pointer);
    std::lock_guard<std::mutex> guard(owners.mutex);
    return owners.allocations.count(pointer) != 0;
}

static bool ReleaseWorkspacePointer(void *pointer, void *stream, bool afterStream) {
    if (workspacePointers.load(std::memory_order_acquire) == 0) return false;
    std::shared_ptr<CudaWorkspace> owner;
    {
        auto &owners = Owners(pointer);
        std::lock_guard<std::mutex> guard(owners.mutex);
        auto it = owners.allocations.find(pointer);
        if (it == owners.allocations.end()) return false;
        owner = std::move(it->second);
        owners.allocations.erase(it);
        workspacePointers.fetch_sub(1, std::memory_order_release);
    }
    if (owner->Borrowed()) owner->FreeAfterStream(pointer, stream, !afterStream);
    else {
        if (afterStream) FastllmCudaStreamSynchronize(stream);
        owner->Free(pointer);
    }
    return true;
}
bool TryFreeCudaWorkspace(void *pointer) {
    return ReleaseWorkspacePointer(pointer, nullptr, false);
}
bool TryFreeCudaWorkspaceAfterStream(void *pointer, void *stream) {
    return ReleaseWorkspacePointer(pointer, stream, true);
}
}
