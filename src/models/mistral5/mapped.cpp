#include "mapped.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#ifdef _WIN32
#include <climits>
#include <system_error>
#include <thread>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <cstdio>
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace fastllm::mistral5::cuda {
namespace {
size_t pageBytes() {
#ifdef _WIN32
    static const size_t bytes = [] {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize;
    }();
#else
    static const long bytes = sysconf(_SC_PAGESIZE);
#endif
    return bytes > 0 ? size_t(bytes) : 0;
}

// Apply a policy to this range only, before the readers or CUDA fault it in.
// Keep the caller's CPU affinity, explicit policy and memory cpuset intact.
struct NumaPolicy {
    int count = 0;
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_mbind)
    static constexpr unsigned long maxNodes = 1024;
    static constexpr int bits = 8 * sizeof(unsigned long);
    unsigned long mask[maxNodes / bits]{};

    NumaPolicy() {
        int mode = MPOL_DEFAULT;
        cpu_set_t cpus;
        if (syscall(SYS_get_mempolicy, &mode, nullptr, 0UL, nullptr, 0UL) ||
            mode != MPOL_DEFAULT || sched_getaffinity(0, sizeof(cpus), &cpus) ||
            syscall(SYS_get_mempolicy, nullptr, mask, maxNodes, nullptr, MPOL_F_MEMS_ALLOWED))
            return;
        // Physical node IDs may be sparse. Only use nodes on which the
        // process has both a CPU and permission to allocate memory.
        for (unsigned node = 0; node < maxNodes; ++node) {
            const auto bit = 1UL << (node % bits);
            if (!(mask[node / bits] & bit)) continue;
            bool local = false;
            for (int cpu = 0; cpu < CPU_SETSIZE && !local; ++cpu) {
                if (!CPU_ISSET(cpu, &cpus)) continue;
                char path[96];
                std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%d", node, cpu);
                local = access(path, F_OK) == 0;
            }
            if (local) ++count;
            else mask[node / bits] &= ~bit;
        }
    }
    void apply(void *ptr, size_t bytes) const {
        // A restricted container can allow discovery but deny mbind. The
        // mapping remains usable with ordinary first-touch allocation.
        if (count > 1) syscall(SYS_mbind, ptr, bytes, MPOL_INTERLEAVE, mask, maxNodes, 0UL);
    }
#elif defined(_WIN32)
    std::vector<PROCESSOR_NUMBER> processors;

    NumaPolicy() {
        ULONG last = 0;
        if (!GetNumaHighestNodeNumber(&last) || !last || last > USHRT_MAX) return;
        const auto process = GetCurrentProcess();
        USHORT groups = GetActiveProcessorGroupCount();
        std::vector<USHORT> allowed(groups);
        if (!GetProcessGroupAffinity(process, &groups, allowed.data())) return;
        allowed.resize(groups);
        DWORD_PTR affinity = ~DWORD_PTR(0), system = 0;
        if (groups == 1 && !GetProcessAffinityMask(process, &affinity, &system)) return;
        for (ULONG node = 0; node <= last; ++node) {
            GROUP_AFFINITY a{};
            if (!GetNumaNodeProcessorMaskEx(USHORT(node), &a) ||
                std::find(allowed.begin(), allowed.end(), a.Group) == allowed.end())
                continue;
            auto mask = a.Mask & affinity;
            if (!mask) continue;
            BYTE index = 0;
            while (!(mask & 1)) { ++index; mask >>= 1; }
            processors.push_back({a.Group, index, 0});
        }
        count = int(processors.size());
    }
    void apply(void *ptr, size_t bytes) const {
        if (count < 2) return;
        // VirtualAlloc uses the ideal processor of the thread first touching
        // each page. Temporary workers leave the caller's affinity intact.
        const size_t page = pageBytes();
        const size_t stripe = std::min(size_t(2) << 20, bytes / count / page * page);
        if (!stripe) return;
        std::vector<std::jthread> workers;
        workers.reserve(count);
        try {
            for (int i = 0; i < count; ++i) {
                workers.emplace_back([=, ideal = processors[i], step = stripe * count]() mutable {
                    if (!SetThreadIdealProcessorEx(GetCurrentThread(), &ideal, nullptr)) return;
                    for (size_t start = stripe * i; start < bytes; start += step)
                        for (size_t p = start; p < std::min(bytes, start + stripe); p += page)
                            static_cast<volatile unsigned char *>(ptr)[p] = 0;
                });
            }
        } catch (const std::system_error &) {
            // The loader or CUDA first-touches any remaining pages.
        }
    }
#else
    void apply(void *, size_t) const {}
#endif
};
} // namespace

void MappedHostBuffer::Reset() {
    if (!host_) return;
    if (mappedBytes_) {
        for (void *ptr : registrations_) cudaHostUnregister(ptr);
#ifdef _WIN32
        VirtualFree(host_, 0, MEM_RELEASE);
#else
        munmap(host_, mappedBytes_);
#endif
    } else cudaFreeHost(host_);
    host_ = device_ = nullptr;
    mappedBytes_ = size_ = 0;
    registrations_.clear();
}

cudaError_t MappedHostBuffer::allocatePinned(size_t bytes) {
    auto status = cudaHostAlloc(&host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (status == cudaSuccess) {
        status = cudaHostGetDevicePointer(&device_, host_, 0);
        if (status == cudaSuccess && device_) {
            size_ = bytes;
            return cudaSuccess;
        }
        Reset();
    }
    cudaGetLastError();
    host_ = nullptr;
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
}

cudaError_t MappedHostBuffer::Allocate(size_t bytes, int fd, size_t fileOffset, bool defer) {
    Reset();
    if (!bytes || (defer && fd >= 0)) return cudaErrorInvalidValue;
#ifdef _WIN32
    if (fd >= 0) return cudaErrorNotSupported; // Linux shared replica file
#endif
    const size_t page = pageBytes();
    if (!page || bytes > std::numeric_limits<size_t>::max() - (page - 1)) return cudaErrorMemoryAllocation;
    const size_t extent = (bytes + page - 1) / page * page;
    const NumaPolicy policy;
    // Only private, immediate buffers can fall back to cudaHostAlloc.
    // Try it first on a single node, last when we can place the pages.
    const bool canPin = !defer && fd < 0;
    if (canPin && policy.count < 2 && allocatePinned(bytes) == cudaSuccess) return cudaSuccess;
    const bool tryPinnedLast = canPin && policy.count > 1;
#ifdef _WIN32
    void *mapping = VirtualAlloc(nullptr, extent, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void *mapping = mmap(nullptr, extent, PROT_READ | PROT_WRITE,
                         fd < 0 ? (MAP_PRIVATE | MAP_ANONYMOUS) : MAP_SHARED, fd, fileOffset);
    if (mapping == MAP_FAILED) mapping = nullptr;
#endif
    if (!mapping) return tryPinnedLast ? allocatePinned(bytes) : cudaErrorMemoryAllocation;
    host_ = mapping;
    mappedBytes_ = extent;
    size_ = bytes;
    policy.apply(mapping, extent);
#ifdef MADV_HUGEPAGE
    if (defer) madvise(mapping, extent, MADV_HUGEPAGE);
#endif
    if (defer) return cudaSuccess;
    auto state = Register(size_t(32) << 20);
    if (state != cudaSuccess && tryPinnedLast) return allocatePinned(bytes);
    return state;
}

// Bound the driver's page list. A successful prefix of registrations
// does not guarantee that the whole region has contiguous device VAs.
cudaError_t MappedHostBuffer::Register(size_t limit) {
    if (!mappedBytes_ || device_) return cudaErrorInvalidValue;
    const size_t extent = mappedBytes_;
    const size_t page = pageBytes();
    limit = std::max(page, limit / page * page);
    for (size_t offset = 0; offset < extent;) {
        size_t count = std::min(limit, extent - offset);
        void *ptr = static_cast<uint8_t *>(host_) + offset;
        registrations_.push_back(ptr);
        auto state = cudaHostRegister(ptr, count, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (state != cudaSuccess) {
            registrations_.pop_back();
            cudaGetLastError();
            if (count > page && state != cudaErrorNotSupported) {
                limit = std::max(page, (count / 2 / page) * page);
                continue;
            }
            Reset();
            return state;
        }
        void *mapped = nullptr;
        state = cudaHostGetDevicePointer(&mapped, ptr, 0);
        if (offset == 0) device_ = mapped;
        if (state != cudaSuccess || !mapped ||
            reinterpret_cast<uintptr_t>(mapped) != reinterpret_cast<uintptr_t>(device_) + offset) {
            cudaGetLastError();
            Reset();
            return state == cudaSuccess ? cudaErrorInvalidValue : state;
        }
        offset += count;
    }
    return cudaSuccess;
}

} // namespace fastllm::mistral5::cuda
