#pragma once

// Included after the cache/source layouts. Each device cache serializes its
// forwards and reuses one bounded source in graph order. Host admissions use
// independent upload rings, including while a full graph is running.
// The CPU producer copies bytes only: CUDA calls during a graph's acquire
// wait could synchronize with that same graph and deadlock.
struct PageableExpertRequest {
    alignas(64) unsigned published = 0;
    alignas(64) unsigned ready = 0;
    alignas(64) unsigned secondReady = 0;
    int table = 0, count = 0;
    int32_t experts[kMaxTopK]{}, identity[kMaxTopK]{};
};

__global__ void PublishPageableExperts(PageableExpertRequest *box, int table,
        const int32_t *experts, const int32_t *count) {
    const int n = *count;
    if (threadIdx.x == 0) {
        box->ready = box->secondReady = 0;
        box->table = table; box->count = n;
    }
    if (threadIdx.x < n && threadIdx.x < kMaxTopK) box->experts[threadIdx.x] = experts[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0 && n) {
        // Only this lane publishes. A release store pairs with LoadHostSignal
        // without requiring native system atomics on mapped host memory.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&box->published), "r"(1u) : "memory");
#else
        __threadfence_system();
        *reinterpret_cast<volatile unsigned *>(&box->published) = 1u;
#endif
    }
}

__device__ __forceinline__ unsigned WaitPageablePrefix(const unsigned *signal, unsigned needed) {
    unsigned ready;
    do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ready) : "l"(signal) : "memory");
        if (ready < needed) __nanosleep(128);
#else
        ready = *reinterpret_cast<const volatile unsigned *>(signal);
        __threadfence_system();
#endif
    } while (ready < needed);
    return ready;
}

__global__ void WaitPageableExperts(const PageableExpertRequest *box, const int32_t *count) {
    if (*count) WaitPageablePrefix(&box->ready, 1);
}

// The two CPU producers own disjoint halves of every compact record. Each
// publishes a monotonically increasing end offset in uint4 units. A CTA only
// waits for its own tile, so it can drain PCIe while later tiles are staged.
__global__ void CopyPageableNVFP4Tiles(const PageableExpertRequest *box,
        const uint4 *source, uint8_t *destination, const int32_t *slots,
        const int32_t *count, const uint64_t *slotOffsets, unsigned units) {
    const int n = *count;
    if (n <= 0 || n > kMaxTopK) return;
    const bool second = (blockIdx.x & 1) != 0;
    const unsigned halfUnits = units / 2;
    const unsigned begin = second ? halfUnits : 0;
    const unsigned step = (gridDim.x / 2) * blockDim.x;
    unsigned seen = 0;
    for (int i = 0; i < n; ++i) {
        const unsigned base = unsigned(i) * units + begin;
        const int slot = slots[i];
        auto *dst = reinterpret_cast<uint4 *>(destination +
            (slotOffsets ? slotOffsets[slot] : size_t(slot) * units * sizeof(uint4))) + begin;
        for (unsigned tile = (blockIdx.x / 2) * blockDim.x; tile < halfUnits; tile += step) {
            const unsigned needed = base + min(tile + blockDim.x, halfUnits);
            if (!threadIdx.x && seen < needed)
                seen = WaitPageablePrefix(second ? &box->secondReady : &box->ready, needed);
            if (__syncthreads_or(seen == UINT_MAX)) return;
            const unsigned j = tile + threadIdx.x;
            if (j < halfUnits) dst[j] = source[base + j];
        }
    }
}

// Canonical raw matrices need no repacking. If their existing host pages can
// be registered, the graph reads them directly instead of waking a producer
// to duplicate the same bytes into mapped staging. No CUDA calls run from the
// graph's CPU producer, and registration failure retains the bounded path.
template<class Unit>
__global__ void CopyRawMappedExperts(const void *const *sources, uint8_t *destination,
        const int32_t *experts, const int32_t *slots, const int32_t *count,
        size_t gateUnits, size_t downUnits, size_t downOffset, size_t stride,
        const uint64_t *slotOffsets) {
    const size_t units = gateUnits + downUnits;
    const size_t total = size_t(*count) * units;
    for (size_t flat = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         flat < total; flat += size_t(gridDim.x) * blockDim.x) {
        const size_t record = flat / units, offset = flat % units;
        const int part = offset >= gateUnits;
        const auto *src = static_cast<const Unit *>(sources[2 * experts[record] + part]);
        auto *dst = reinterpret_cast<Unit *>(destination +
            (slotOffsets ? slotOffsets[slots[record]] : size_t(slots[record]) * stride) + (part ? downOffset : 0));
        const size_t at = part ? offset - gateUnits : offset;
        dst[at] = src[at];
    }
}

#if defined(__linux__)
// A cold model load can leave most reclaimable memory in the file cache.
static size_t LinuxExpertAvailableMemory() {
    FILE *memory = std::fopen("/proc/meminfo", "r");
    if (!memory) return 0;
    char line[256];
    unsigned long long kib;
    size_t bytes = 0;
    while (std::fgets(line, sizeof(line), memory)) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            bytes = size_t(kib) * 1024;
            break;
        }
    }
    std::fclose(memory);
    return bytes;
}
#endif

#include "fastllm-moe-raw-dma.cuh"
#ifndef USE_ROCM
#include "fastllm-moe-nvfp4-mapped.cuh"
#endif

struct PageableExpertSource {
    OffloadGroup &group;
#ifndef USE_ROCM
    MappedNVFP4Source compact;
#endif
    fastllm::cuda::MappedHostBuffer storage;
    PageableExpertRequest *host = nullptr, *mapped = nullptr;
    uint8_t *records = nullptr, *mappedRecords = nullptr, *auxiliary = nullptr, *mappedAuxiliary = nullptr;
    void **pointers = nullptr, **mappedPointers = nullptr;
    size_t stride = 0;
    bool tiled = false;
    int capacity = 0;
    std::shared_ptr<fastllm::cuda::HostCopyPool> copies;
    std::unique_ptr<RawExpertDmaSource> rawDma;
    std::vector<void *> directRegistrations;
    void **directPointers = nullptr;
    void ResetDirect() {
        cudaFree(directPointers); directPointers = nullptr;
        for (void *p : directRegistrations) cudaHostUnregister(p);
        directRegistrations.clear();
    }
    bool InitDirect(int device) {
#if defined(__linux__)
        if (group.rawHostWeights.empty()) return false;
        const size_t budget = LinuxExpertAvailableMemory() / 2;
        const long pageValue = sysconf(_SC_PAGESIZE);
        if (!budget || pageValue <= 0) return false;
        const size_t page = size_t(pageValue);
        struct Range { uintptr_t begin, end, mapped = 0; };
        std::vector<Range> ranges;
        for (const auto *w : group.rawHostWeights) {
            const auto base = reinterpret_cast<uintptr_t>(w->cpuData);
            const size_t bytes = w->GetBytes();
            if (!base || !bytes || (base | bytes) & 15u || base + bytes < base ||
                base + bytes > std::numeric_limits<uintptr_t>::max() - page + 1) return false;
            ranges.push_back({base / page * page, (base + bytes + page - 1) / page * page});
        }
        std::sort(ranges.begin(), ranges.end(), [](const Range &a, const Range &b) { return a.begin < b.begin; });
        std::vector<Range> merged;
        for (const auto &v : ranges) {
            if (!merged.empty() && (v.begin < merged.back().end || (v.begin == merged.back().end && v.end - merged.back().begin <= (size_t(64) << 20)))) merged.back().end = std::max(merged.back().end, v.end);
            else merged.push_back(v);
        }
        size_t bytes = 0;
        for (const auto &v : merged) bytes += v.end - v.begin;
        if (bytes > budget) return false;
        // A registration must contain each complete matrix so its CUDA mapping
        // remains contiguous. Adjacent allocations share one page registration.
        for (auto &v : merged) {
            void *base = reinterpret_cast<void *>(v.begin), *mapped = nullptr;
            auto state = cudaHostRegister(base, v.end - v.begin, cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (state == cudaSuccess) {
                directRegistrations.push_back(base);
                state = cudaHostGetDevicePointer(&mapped, base, 0);
            }
            if (state != cudaSuccess || !mapped) { cudaGetLastError(); ResetDirect(); return false; }
            v.mapped = reinterpret_cast<uintptr_t>(mapped);
        }
        std::vector<void *> pointers;
        for (const auto *w : group.rawHostWeights) {
            const auto address = reinterpret_cast<uintptr_t>(w->cpuData);
            auto it = std::upper_bound(merged.begin(), merged.end(), address,
                [](uintptr_t value, const Range &v) { return value < v.begin; });
            --it;
            pointers.push_back(reinterpret_cast<void *>(it->mapped + address - it->begin));
        }
        if (cudaMalloc(&directPointers, pointers.size() * sizeof(void *)) != cudaSuccess ||
            cudaMemcpy(directPointers, pointers.data(), pointers.size() * sizeof(void *), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError(); ResetDirect(); return false;
        }
        std::fprintf(stderr, "[Fastllm] Raw expert direct mapping on cuda:%d: %.3f GiB, %zu registrations; original host weights retained.\n",
            device, double(bytes) / (size_t(1) << 30), directRegistrations.size());
        return true;
#else
        return false;
#endif
    }
    std::thread worker;
    std::atomic<bool> stopping{false}, invalid{false};
#ifdef _WIN32
    // GPU writes to the mapped mailbox cannot notify a condition variable.
    // Wake ahead of a graph replay, but retain timed polling for other callers.
    using Clock = std::chrono::steady_clock;
    std::mutex wakeMutex;
    std::condition_variable wake;
    Clock::time_point lastReplay{};

    void WakeForReplay() {
        {
            std::lock_guard<std::mutex> lock(wakeMutex);
            lastReplay = Clock::now();
        }
        wake.notify_one();
    }

    void WaitForWork(unsigned &idle, Clock::time_point &lastActive, Clock::time_point &nextYield) {
#if defined(_M_X64) || defined(_M_IX86)
        _mm_pause();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
        if (++idle < 64) return;
        idle = 0;
        const auto now = Clock::now();
        // A resident GPU prefix routinely leaves >5 ms between cache refills.
        // Even a 50 us sleep here can stall the next GPU wait for a Windows tick.
        if (now - lastActive >= std::chrono::milliseconds(20)) {
            std::unique_lock<std::mutex> lock(wakeMutex);
            wake.wait_for(lock, std::chrono::milliseconds(1), [&] {
                return lastReplay > lastActive || stopping.load(std::memory_order_acquire) ||
                       fastllm::cuda::LoadHostSignal(&host->published);
            });
            lastActive = std::max(lastActive, lastReplay);
        } else if (now >= nextYield) {
            nextYield = now + std::chrono::microseconds(50);
            std::this_thread::yield();
        }
    }
#endif

    explicit PageableExpertSource(OffloadGroup &g) : group(g) {}
    ~PageableExpertSource() {
        stopping.store(true, std::memory_order_release);
#ifdef _WIN32
        WakeForReplay();
#endif
        if (worker.joinable()) worker.join();
        rawDma.reset();
        ResetDirect();
    }
    bool Init(int device) {
        if (InitDirect(device)) {
            auto candidate = std::make_unique<RawExpertDmaSource>(group);
            if (candidate->Init(device)) {
                rawDma = std::move(candidate);
                std::fprintf(stderr, "[Fastllm] Raw expert full-graph DMA enabled on cuda:%d; mapped-kernel fallback retained.\n", device);
            }
            return true;
        }
        capacity = std::min(kMaxTopK, group.layout.experts);
        int shards = group.sharedLayout.shards;
        if (!group.compactHostWeights.empty()) {
#ifndef USE_ROCM
            try {
                compact.Init(group, device);
            } catch (const std::bad_alloc &) {
                compact.Reset();
            }
            if (group.exchange) {
                return compact.deviceTable && compact.mappedExperts + group.exchange->plan.owners.size()
                    == group.compactHostWeights.size() / 2;
            }
            if (compact.mappedExperts == group.compactHostWeights.size() / 2) return true;
#endif
            shards = 1;
            stride = group.layout.recordStride;
            // The midpoint lies in gate/up. Leave small or irregular records
            // on the one-shot path, including any heterogeneous layouts.
            const auto eligible = [&](const OffloadLayout &l) {
                return l.recordStride == stride && l.gateBytes >= stride / 2 &&
                       l.downOffset + l.downBytes <= l.scalesOffset;
            };
            tiled = stride >= (512u << 10) &&
                    stride % 128 == 0 && stride / 16 < UINT_MAX / kMaxTopK &&
                    eligible(group.layout) && std::all_of(group.layerLayouts.begin(), group.layerLayouts.end(), eligible);
        } else if (!group.rawHostWeights.empty()) {
            shards=1; for (const auto &l:group.layerLayouts) stride=std::max(stride,l.recordStride);
        } else if (!group.ggufSources.empty()) {
            for (const auto &s : group.ggufSources) { stride = std::max(stride, s.stride); shards = std::max(shards, s.shards); }
        } else stride = size_t(group.sharedLayout.sourceBytes[0]) + group.sharedLayout.sourceBytes[1];
        if (!stride || !shards) return false;
        stride = (stride + 63) & ~size_t(63);
        const size_t pointerOffset = (sizeof(PageableExpertRequest) + 63) & ~size_t(63);
        const size_t dataOffset = (pointerOffset + capacity * 2 * shards * sizeof(void *) + 63) & ~size_t(63);
        const size_t auxiliaryOffset = dataOffset + capacity * stride;
        const size_t bytes = auxiliaryOffset + capacity * group.sharedLayout.auxiliaryBytes;
        auto status = storage.Allocate(bytes);
#ifndef USE_ROCM
        // A partial registration must never starve the fallback workspace.
        if (status != cudaSuccess && compact.deviceTable) {
            cudaGetLastError();
            compact.Reset();
            std::fprintf(stderr, "[Fastllm] NVFP4 mapping released for staging space.\n");
            status = storage.Allocate(bytes);
        }
#endif
        if (status != cudaSuccess) {
            std::fprintf(stderr, "[Fastllm] Pageable expert graph staging needs %.2f MiB of mapped host memory on cuda:%d: %s.\n",
                double(bytes) / (1 << 20), device, cudaGetErrorString(status));
            cudaGetLastError(); return false;
        }
        auto *h = static_cast<uint8_t *>(storage.Host()), *d = static_cast<uint8_t *>(storage.Device());
        memset(h, 0, bytes);
        host = new (h) PageableExpertRequest{}; mapped = reinterpret_cast<PageableExpertRequest *>(d);
        pointers = reinterpret_cast<void **>(h + pointerOffset); mappedPointers = reinterpret_cast<void **>(d + pointerOffset);
        records = h + dataOffset; mappedRecords = d + dataOffset;
        auxiliary = h + auxiliaryOffset; mappedAuxiliary = d + auxiliaryOffset;
        for (int i = 0; i < kMaxTopK; ++i) host->identity[i] = i;
        std::vector<int> cpus;
#ifdef USE_NUMAS
        fastllm::HostMoePlacementScope placement(group.tableKeys.empty() ? nullptr : group.tableKeys.front());
        const auto sets = fastllm::GetNumasCudaWorkerCpuSets({device});
        if (sets.size() == 1) cpus = sets.front();
#endif
        copies = fastllm::cuda::GetHostCopyPool(device, cpus);
        worker = std::thread([this, cpus] {
#ifdef USE_NUMAS
            fastllm::BindNumasWorkerCpuSet(cpus);
#endif
            unsigned idle = 0;
            auto lastActive = std::chrono::steady_clock::now();
#ifdef _WIN32
            auto nextYield = lastActive + std::chrono::microseconds(50);
#endif
            while (!stopping.load(std::memory_order_acquire)) {
                if (!fastllm::cuda::LoadHostSignal(&host->published)) {
#ifdef _WIN32
                    WaitForWork(idle, lastActive, nextYield);
#else
                    if (++idle == 512) {
                        idle = 0;
                        const auto quiet = std::chrono::steady_clock::now() - lastActive;
                        if (quiet > std::chrono::milliseconds(100)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        else if (quiet > std::chrono::milliseconds(5)) std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
#if defined(__x86_64__)
                    else __builtin_ia32_pause();
#else
                    else std::this_thread::yield();
#endif
#endif
                    continue;
                }
                idle = 0;
                const int table = host->table, count = host->count;
                bool valid = table >= 0 && table < int(group.tableKeys.size()) && count > 0 && count <= capacity;
                for (int i = 0; valid && i < count; ++i)
                    valid = host->experts[i] >= 0 && host->experts[i] < group.layout.experts;
                unsigned complete = 1;
                if (valid && tiled) {
                    complete = unsigned(count) * unsigned(stride / sizeof(uint4));
                    copies->Submit([](const void *arg) noexcept {
                        const auto *self = static_cast<const PageableExpertSource *>(arg);
                        self->StageHalf(true);
                    }, this);
                    StageHalf(false);
                    // The helper's final release also retires its descriptor.
                    while (fastllm::cuda::LoadHostSignal(&host->secondReady) != complete)
                        std::this_thread::yield();
                } else if (valid) {
                    for (int i = 0; i < count; ++i) Stage(table, host->experts[i], i);
                } else {
                    host->count = 0;
                    invalid.store(true, std::memory_order_release);
                    if (tiled) {
                        fastllm::cuda::StoreHostSignal(&host->secondReady, UINT_MAX);
                        complete = UINT_MAX;
                    }
                }
                lastActive = std::chrono::steady_clock::now();
                fastllm::cuda::StoreHostSignal(&host->published, 0u);
                fastllm::cuda::StoreHostSignal(&host->ready, complete);
            }
        });
        std::fprintf(stderr, "[Fastllm] Pageable expert source on cuda:%d: %.2f MiB bounded mapped staging%s.\n",
            device, double(bytes) / (1 << 20), tiled ? ", pipelined NVFP4 upload" : "");
        return true;
    }
    void StageHalf(bool second) const noexcept {
        const int table = host->table, count = host->count;
        const auto &l = group.LayerLayout(table);
        const size_t halfBytes = stride / 2;
        auto *signal = second ? &host->secondReady : &host->ready;
        for (int i = 0; i < count; ++i) {
            const size_t key = 2 * (size_t(table) * l.experts + host->experts[i]);
            const auto *gate = group.compactHostWeights[key];
            const auto *down = group.compactHostWeights[key + 1];
            auto *dst = records + size_t(i) * stride;
            const auto publish = [&](size_t end) {
                fastllm::cuda::StoreHostSignal(signal, unsigned((size_t(i) * stride + end) / sizeof(uint4)));
            };
            const auto stage = [&](size_t pos, const uint8_t *src, size_t bytes) {
                constexpr size_t chunk = 128u << 10;
                while (bytes > chunk) {
                    std::memcpy(dst + pos, src, chunk);
                    pos += chunk; src += chunk; bytes -= chunk;
                    publish(pos);
                }
                if (bytes) std::memcpy(dst + pos, src, bytes);
            };
            if (second) {
                stage(halfBytes, gate->cpuData + halfBytes, l.gateBytes - halfBytes);
                stage(l.downOffset, down->cpuData, l.downBytes);
                std::memcpy(dst + l.scalesOffset, gate->scales.data(), l.gateScaleBytes);
                std::memcpy(dst + l.scalesOffset + l.gateScaleBytes, down->scales.data(), l.downScaleBytes);
            } else {
                stage(0, gate->cpuData, halfBytes);
            }
            // Keep the last tile private until the producer has cleared
            // published. Only then may the next graph node reuse this box.
            if (i + 1 < count) publish(second ? stride : halfBytes);
        }
        if (second) fastllm::cuda::StoreHostSignal(signal, unsigned(count) * unsigned(stride / sizeof(uint4)));
    }
    void Stage(int table, int expert, int slot) {
        const bool compact = !group.compactHostWeights.empty();
        if (compact || !group.rawHostWeights.empty()) {
            const auto &weights = compact ? group.compactHostWeights : group.rawHostWeights;
            const auto &layout = group.LayerLayout(table);
            const size_t key = (size_t(table) * layout.experts + expert) * 2;
            const auto &gate = *weights[key], &down = *weights[key + 1];
            auto *dst = records + size_t(slot) * stride;
            copies->Copy(dst, gate.cpuData, layout.gateBytes);
            copies->Copy(dst + layout.downOffset, down.cpuData, layout.downBytes);
            if (compact) {
                memcpy(dst + layout.scalesOffset, gate.scales.data(), layout.gateScaleBytes);
                memcpy(dst + layout.scalesOffset + layout.gateScaleBytes, down.scales.data(), layout.downScaleBytes);
            }
            return;
        }
        const bool gguf = !group.ggufSources.empty();
        const int shards = gguf ? group.ggufSources[table].shards : group.sharedLayout.shards;
        const size_t key = size_t(table) * group.layout.experts + expert;
        size_t offset = 0;
        for (int part = 0; part < 2; ++part) {
            const size_t bytes = gguf ? group.ggufSources[table].weights[part].Bytes() / shards : group.sharedLayout.weights[part].shardBytes;
            if (gguf && part) offset = group.ggufSources[table].downOffset;
            for (int node = 0; node < shards; ++node) {
                copies->Copy(records + size_t(slot) * stride + offset,
                    group.numaPointers[(key * 2 + part) * shards + node], bytes);
                pointers[(slot * 2 + part) * shards + node] = mappedRecords + size_t(slot) * stride + offset;
                offset += bytes;
            }
        }
        const size_t aux = group.sharedLayout.auxiliaryBytes;
        if (aux) memcpy(auxiliary + size_t(slot) * aux, group.hostRecords + key * aux, aux);
    }
    void Check() const {
        fastllm::AssertInFastLLM(!invalid.load(std::memory_order_acquire), "Invalid pageable expert graph request");
        if (rawDma) rawDma->Check();
    }
    bool Copy(int table, uint8_t *destination, const int32_t *experts,
            const int32_t *slots, const int32_t *count, const uint64_t *slotOffsets,
            int maxRecords, fastllm::cuda::RecordCopyLaunch launch, cudaStream_t stream, bool fullGraph = false, bool temporary = false) {
        Check();
        if (fullGraph && rawDma) return rawDma->Copy(table, destination, experts, slots, count, slotOffsets, stream);
        if (directPointers) {
            const auto &l = group.LayerLayout(table);
            CopyRawMappedExperts<uint4><<<launch.blocks, launch.threads, 0, stream>>>(
                const_cast<const void *const *>(directPointers) + size_t(table) * l.experts * 2,
                destination, experts, slots, count, l.gateBytes / 16, l.downBytes / 16,
                l.downOffset, l.recordStride, slotOffsets);
            return cudaGetLastError() == cudaSuccess;
        }
#ifndef USE_ROCM
        if (group.exchange) {
            const auto &l = group.layout;
            const auto view = group.exchange->view;
            const int base = table * l.experts;
            if (temporary) {
                CopyMappedNVFP4Experts<true, false><<<kMappedBlocks, kMappedThreads, 0, stream>>>(
                    compact.deviceTable, destination, experts, slots, count, slotOffsets, l.recordStride,
                    l.downOffset, l.scalesOffset, unsigned(l.gateBytes / 16), unsigned(l.downBytes / 16), view, base,
                    compact.blockScales, unsigned((l.gateScaleBytes + l.downScaleBytes) / sizeof(float)));
            } else {
                CopyMappedNVFP4Experts<true, true><<<kMappedBlocks, kMappedThreads, 0, stream>>>(
                    compact.deviceTable, destination, experts, slots, count, slotOffsets, l.recordStride,
                    l.downOffset, l.scalesOffset, unsigned(l.gateBytes / 16), unsigned(l.downBytes / 16), view, base,
                    compact.blockScales, unsigned((l.gateScaleBytes + l.downScaleBytes) / sizeof(float)));
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (const int direct = compact.Mapped(table)) {
            const auto &l = group.LayerLayout(table);
            const auto *sources = compact.deviceTable + size_t(table) * l.experts;
            const bool mixed = direct < l.experts;
            auto *stage = compact.pending;
            if (mixed) {
                SelectPageableNVFP4<<<1, 32, 0, stream>>>(sources, experts, slots, count, stage);
                PublishPageableExperts<<<1, 32, 0, stream>>>(mapped, table, stage->experts, &stage->count);
            }
            CopyMappedNVFP4Experts<false><<<kMappedBlocks, kMappedThreads, 0, stream>>>(
                sources, destination, experts, slots, count, slotOffsets, l.recordStride,
                l.downOffset, l.scalesOffset, unsigned(l.gateBytes / 16), unsigned(l.downBytes / 16));
            if (!mixed) return cudaGetLastError() == cudaSuccess;
            // Only pageable misses use the mailbox. A zero-length list skips
            // both waits even if every route on this replay mapped directly.
            slots = stage->slots;
            count = &stage->count;
        } else
#endif
        {
            PublishPageableExperts<<<1, 32, 0, stream>>>(mapped, table, experts, count);
        }
        WaitPageableExperts<<<1, 1, 0, stream>>>(mapped, count);
        if (tiled) {
            CopyPageableNVFP4Tiles<<<launch.blocks * 2, launch.threads / 2, 0, stream>>>(
                mapped, reinterpret_cast<const uint4 *>(mappedRecords), destination,
                slots, count, slotOffsets, unsigned(stride / sizeof(uint4)));
            return cudaGetLastError() == cudaSuccess;
        }
        if (!group.rawHostWeights.empty() || !group.compactHostWeights.empty()) {
            const auto &l=group.LayerLayout(table);
            return fastllm::cuda::CopyRecords({mappedRecords,destination,stride,l.recordStride,l.recordStride,slotOffsets},
                mapped->identity,slots,&mapped->count,maxRecords,launch,stream);
        }
        if (!group.ggufSources.empty()) {
            const auto &s = group.ggufSources[table];
            return (NativeStandardGGUFRecords(group)
                ? fastllm_gguf_restore::CopyNativeRecords(s, mappedPointers, destination, stream,
                    mapped->identity, slots, &mapped->count, slotOffsets)
                : fastllm_gguf_restore::CopyRecords(s, mappedPointers, destination, stream,
                    mapped->identity, slots, &mapped->count, slotOffsets)) == cudaSuccess;
        }
        return fastllm::cuda::CopySharedExpertRecords(group.sharedLayout, mappedPointers,
            group.sharedLayout.auxiliaryBytes ? mappedAuxiliary : nullptr, destination,
            mapped->identity, slots, &mapped->count, maxRecords, launch, stream);
    }
};
