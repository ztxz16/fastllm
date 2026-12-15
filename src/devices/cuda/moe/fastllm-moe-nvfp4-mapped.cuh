#pragma once

// The CPU decode backend owns the planar E4M3 matrices. Only the small
// per-matrix scale vectors need a snapshot; they can live on unrelated pages.
struct MappedNVFP4Expert {
    const uint4 *gate = nullptr, *down = nullptr;
    float scale[3]{};
};

struct PageableNVFP4Misses {
    int32_t count, experts[kMaxTopK], slots[kMaxTopK];
};

// Filtering happens on every replay, after LRU slot assignment. The original
// arrays remain intact for the direct copy and the cache's route accounting.
__global__ void SelectPageableNVFP4(const MappedNVFP4Expert *table, const int32_t *experts,
        const int32_t *slots, const int32_t *count, PageableNVFP4Misses *out) {
    const int i = threadIdx.x;
    const bool stage = i < *count && !table[experts[i]].gate;
    const unsigned mask = __ballot_sync(0xffffffffu, stage);
    if (stage) {
        const int j = __popc(mask & ((1u << i) - 1));
        out->experts[j] = experts[i];
        out->slots[j] = slots[i];
    }
    if (!i) out->count = __popc(mask);
}

// A two-vector pipeline targets 64 KiB of reads per pass across the grid.
// A full device-sized grid can oversubscribe the host link.
constexpr unsigned kMappedBlocks = 32, kMappedThreads = 64;
constexpr unsigned kMappedTile = kMappedThreads * 2;

template<bool Exchange = false, bool Swap = Exchange>
__global__ void CopyMappedNVFP4Experts(const MappedNVFP4Expert *__restrict__ table, uint8_t *destination,
        const int32_t *experts, const int32_t *slots, const int32_t *count,
        const uint64_t *slotOffsets, size_t stride, size_t downOffset, size_t scalesOffset,
        unsigned gateUnits, unsigned downUnits, ExchangeView view = {}, int base = 0,
        const float *blockScales = nullptr, unsigned scaleCount = 3) {
    const unsigned gateTiles = (gateUnits + kMappedTile - 1) / kMappedTile;
    const unsigned tiles = gateTiles + (downUnits + kMappedTile - 1) / kMappedTile;
    const unsigned total = unsigned(*count) * tiles;
    // Tile the entire miss list. Each CTA works on a single matrix, even
    // when gate and down have different alignments or the last tile is short.
    for (unsigned t = blockIdx.x; t < total; t += gridDim.x) {
        const unsigned i = t / tiles, tile = t - i * tiles;
        const int key = base + experts[i];
        const int home = Exchange ? view.homes[key] : key;
        if (home < 0) continue;
        const auto &source = table[home];
        if (!source.gate) continue;
        const int slot = slots[i];
        auto *dst = destination + (slotOffsets ? slotOffsets[slot] : size_t(slot) * stride);
        const bool down = tile >= gateTiles;
        const uint4 *src = down ? source.down : source.gate;
        auto *out = reinterpret_cast<uint4 *>(dst + (down ? downOffset : 0));
        const unsigned len = down ? downUnits : gateUnits;
        const unsigned first = (down ? tile - gateTiles : tile) * kMappedTile + threadIdx.x;
        // Borrowed host allocations are only 16-byte aligned. Rotate the
        // indices so each full warp requests aligned 128-byte lines. Wrap
        // the first few lanes to the tail, never read before a registration.
        const unsigned shift = len >= 8 ? (reinterpret_cast<uintptr_t>(src) >> 4) & 7 : 0;
        unsigned index[2];
        uint4 data[2];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned x = first + j * kMappedThreads;
            index[j] = (x < shift ? x + len : x) - shift;
            if (x < len) data[j] = src[index[j]];
        }
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            if (first + j * kMappedThreads >= len) continue;
            // One thread owns both ends of this vector. The incoming bytes
            // are already in registers before the evictee reuses their home.
            if constexpr (Swap) {
                if (slot < view.exclusive)
                    const_cast<uint4 *>(src)[index[j]] = out[index[j]];
            }
            out[index[j]] = data[j];
        }
        if (!tile) {
            const float *scales = blockScales ? blockScales + size_t(key) * scaleCount : table[key].scale;
            for (unsigned s = threadIdx.x; s < scaleCount; s += blockDim.x)
                reinterpret_cast<float *>(dst + scalesOffset)[s] = scales[s];
        }
    }
    if constexpr (Swap) {
        if (!total) return;
        // Every thread must finish using the old homes before the last
        // arriving CTA publishes the new mapping. No CTA waits for another.
        // atomicInc wraps to zero for the next serialized cache operation.
        __shared__ int last;
        __threadfence_system();
        __syncthreads();
        if (!threadIdx.x) last = atomicInc(view.Arrivals(), gridDim.x - 1) == gridDim.x - 1;
        __syncthreads();
        if (last) CommitExpertExchange(view, base, experts, slots, count);
    }
}

struct MappedNVFP4Source {
    struct Segment {
        uintptr_t begin, end;
        size_t pageBytes = 0;
        void *alias = nullptr;
        bool tried = false, used = false;
        size_t Bytes() const { return end - begin; }
    };
    std::vector<Segment> segments;
    std::vector<int> mappedByLayer;
    MappedNVFP4Expert *deviceTable = nullptr;
    PageableNVFP4Misses *pending = nullptr;
    float *blockScales = nullptr; // FP8 scales follow the logical expert across physical swaps.
    size_t mappedExperts = 0;

    MappedNVFP4Source() = default;
    MappedNVFP4Source(const MappedNVFP4Source &) = delete;
    MappedNVFP4Source &operator=(const MappedNVFP4Source &) = delete;
    ~MappedNVFP4Source() { Reset(); }

    void Reset() {
        if (blockScales) cudaFree(blockScales);
        blockScales = nullptr;
        if (pending) cudaFree(pending);
        if (deviceTable) cudaFree(deviceTable);
        pending = nullptr;
        deviceTable = nullptr;
        for (auto &s : segments) if (s.alias) cudaHostUnregister(reinterpret_cast<void *>(s.begin));
        segments.clear();
        mappedByLayer.clear();
        mappedExperts = 0;
    }

    void Init(const OffloadGroup &group, int device) {
        const auto &weights = group.compactHostWeights;
        const int experts = group.layout.experts;
        if (weights.empty() || experts <= 0 || weights.size() != group.tableKeys.size() * experts * 2) return;
        // Opt in: locking the entire CPU expert set can increase both system
        // memory pressure and refill latency on discrete GPUs.
        const char *cap = std::getenv("FASTLLM_NVFP4_PIN_MB");
        if (group.exchange && (!cap || !*cap)) cap = "auto";
        if (!cap || !*cap) return;
        size_t limit = SIZE_MAX;
        if (std::strcmp(cap, "auto") != 0) {
            char *end = nullptr;
            const auto mb = std::strtoull(cap, &end, 10);
            if (*cap < '0' || *cap > '9' || *end || mb > (SIZE_MAX >> 20)) {
                std::fprintf(stderr, "[Fastllm] Invalid FASTLLM_NVFP4_PIN_MB, using staged uploads.\n");
                return;
            }
            if (!mb) return;
            limit = size_t(mb) << 20;
        }
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, device) != cudaSuccess || !props.canMapHostMemory) {
            cudaGetLastError();
            return;
        }
        size_t page = 0;
        size_t budget = fastllm::HostExpertPinBudget(props.luid, props.luidDeviceNodeMask, page);
#if defined(__linux__)
        // The exchange owns already loaded, anonymous host matrices. Registering
        // them locks those pages in place rather than allocating a second copy.
        // Limit this pool to half of RAM and keep checking reclaimable memory.
        if (group.exchange) {
            const long pageSize = sysconf(_SC_PAGESIZE), pages = sysconf(_SC_PHYS_PAGES);
            if (pageSize > 0 && pages > 0) {
                page = size_t(pageSize);
                budget = std::min(LinuxExpertAvailableMemory(), size_t(pages) / 2 * page);
            }
        }
#endif
        budget = std::min(limit, budget);
        if (!budget || !page) {
            std::fprintf(stderr, "[Fastllm] NVFP4 host mapping: zero budget, using staged uploads.\n");
            return;
        }

        // Budget physical pages, but only expose the actual byte interval
        // to CUDA. Registering heap padding can accidentally include the
        // start of an unrelated H2D source. CUDA rejects copies which start
        // inside a registration and extend beyond it.
        struct Range { uintptr_t begin, end; size_t index; };
        std::vector<Range> ranges;
        std::vector<size_t> owner(weights.size(), SIZE_MAX), last(weights.size(), SIZE_MAX);
        ranges.reserve(weights.size());
        // Reserve complete experts before coalescing pages. Otherwise one
        // long run of gates can consume a small cap before any down matrix
        // fits. Shared edge pages are conservatively charged to both here.
        size_t remaining = budget;
        for (size_t a = 0; a < weights.size(); a += 2) {
            if (group.exchange && group.exchange->plan.homes[a/2] < 0) continue;
            const auto &l = group.LayerLayout(int(a / 2 / experts));
            if (!group.exchange && (l.gateScaleBytes != 2 * sizeof(float) || l.downScaleBytes != sizeof(float))) continue;
            size_t cost = 0;
            const size_t start = ranges.size();
            for (size_t i : {a, a + 1}) {
                const auto *w = weights[i];
                const auto p = reinterpret_cast<uintptr_t>(w->cpuData);
                const size_t bytes = (i & 1) ? l.downBytes : l.gateBytes;
                if (!p || !bytes || ((p | bytes | l.downOffset | l.recordStride) & 15) ||
                    bytes != w->GetBytes() || bytes > UINT32_MAX || p > UINTPTR_MAX - bytes - (page - 1)) break;
                size_t pages = (p + bytes + page - 1) / page * page - p / page * page;
                if (pages > remaining - cost) break;
                cost += pages;
                ranges.push_back({p, p + bytes, i});
            }
            if (ranges.size() == start + 2) remaining -= cost;
            else ranges.resize(start);
        }
        std::sort(ranges.begin(), ranges.end(), [](const Range &a, const Range &b) { return a.begin < b.begin; });
        const size_t chunk = std::min<size_t>(64u << 20, budget) / page * page;
        if (!chunk) return;
        // Canonical Exchange prefill copies whole matrices. Only the NVFP4
        // uploader can split a copy across registrations. The page budget
        // above still applies to matrices larger than the chunk target.
        const bool wholeMatrix = group.exchange && group.layout.weightType != fastllm::NVFP4_BLOCK_16_E4M3;
        size_t first = 0;
        for (const auto &r : ranges) {
            if (segments.empty() || r.begin / page >= (segments.back().end + page - 1) / page ||
                (wholeMatrix && r.begin >= segments.back().end && r.end - segments.back().begin > chunk)) {
                segments.push_back({r.begin, r.begin});
            }
            while (segments.back().end < r.end) {
                auto &s = segments.back();
                const auto pageBegin = s.begin / page * page;
                if (wholeMatrix) s.end = r.end;
                else s.end += std::min<size_t>(r.end - s.end, chunk - (s.end - pageBegin));
                s.pageBytes = (s.end + page - 1) / page * page - pageBegin;
                if (s.end < r.end) segments.push_back({s.end, s.end});
            }
            while (segments[first].end <= r.begin) ++first;
            size_t end = first;
            while (segments[end].end < r.end) ++end;
            owner[r.index] = first;
            last[r.index] = end;
        }
        std::vector<MappedNVFP4Expert> table(weights.size() / 2);
        mappedByLayer.assign(group.tableKeys.size(), 0);
        size_t pinned = 0, covered = 0, checkAt = 0;
        int failures = 0, consecutive = 0;
        cudaError_t lastError = cudaSuccess;
        bool lowMemory = false;
        const auto pin = [&](Segment &s) {
            if (s.tried) return s.alias != nullptr;
            s.tried = true;
            if (s.pageBytes > budget - pinned) return false;
            if (pinned >= checkAt) {
                const bool enough =
#if defined(__linux__)
                    group.exchange ? LinuxExpertAvailableMemory() > (2ull << 30) :
#endif
                    fastllm::HostExpertPinHeadroom();
                if (!enough) { lowMemory = true; return false; }
                checkAt = pinned + (32u << 20);
            }
            auto *base = reinterpret_cast<void *>(s.begin);
            auto rc = cudaHostRegister(base, s.Bytes(), cudaHostRegisterMapped);
            if (rc == cudaSuccess) {
                rc = cudaHostGetDevicePointer(&s.alias, base, 0);
                if (rc != cudaSuccess || !s.alias) {
                    cudaHostUnregister(base);
                    s.alias = nullptr;
                    if (rc == cudaSuccess) rc = cudaErrorInvalidDevicePointer;
                }
            }
            if (rc != cudaSuccess) {
                lastError = rc;
                cudaGetLastError();
                ++failures; ++consecutive;
                return false;
            }
            consecutive = 0;
            pinned += s.pageBytes;
            return true;
        };
        const auto resolve = [&](size_t k) -> const uint4 * {
            auto &base = segments[owner[k]];
            for (size_t j = owner[k]; j <= last[k]; ++j) {
                auto &s = segments[j];
                if (!pin(s)) return nullptr;
                // Across a slice boundary an ordinary pointer is usable only
                // when the CUDA aliases are contiguous as well.
                if (reinterpret_cast<uintptr_t>(s.alias) !=
                    reinterpret_cast<uintptr_t>(base.alias) + (s.begin - base.begin)) return nullptr;
            }
            return reinterpret_cast<const uint4 *>(reinterpret_cast<uintptr_t>(base.alias) +
                (reinterpret_cast<uintptr_t>(weights[k]->cpuData) - base.begin));
        };
        // Pair by expert, not by virtual address. A partial budget should buy
        // usable gate/down pairs even when the loader interleaves layers.
        if (group.exchange && group.layout.weightType == fastllm::FP8_E4M3) {
            std::vector<float> scales;
            for (const auto *weight : weights)
                scales.insert(scales.end(), weight->scales.begin(), weight->scales.end());
            if (cudaMalloc(&blockScales, scales.size() * sizeof(float)) != cudaSuccess ||
                cudaMemcpy(blockScales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError(); Reset(); return;
            }
        }
        for (size_t i = 0; i < table.size() && !lowMemory && consecutive < 4; ++i) {
            const size_t a = 2 * i, b = a + 1;
            auto &d = table[i];
            if (group.layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3) {
                d.scale[0] = weights[a]->scales[0];
                d.scale[1] = weights[a]->scales[1];
                d.scale[2] = weights[b]->scales[0];
            }
            if (owner[a] == SIZE_MAX || owner[b] == SIZE_MAX) continue;
            const auto *gate = resolve(a);
            if (!gate) continue;
            const auto *down = resolve(b);
            if (!down) continue;
            d.gate = gate;
            d.down = down;
            for (size_t k : {a, b})
                for (size_t j = owner[k]; j <= last[k]; ++j) segments[j].used = true;
            ++mappedByLayer[i / experts];
            ++mappedExperts;
            covered += weights[a]->GetBytes() + weights[b]->GetBytes();
        }
        size_t registrations = 0;
        for (auto &s : segments) {
            if (s.used) ++registrations;
            else if (s.alias) {
                cudaHostUnregister(reinterpret_cast<void *>(s.begin));
                s.alias = nullptr;
                pinned -= s.pageBytes;
            }
        }
        const bool mixed = !group.exchange && std::any_of(mappedByLayer.begin(), mappedByLayer.end(),
            [=](int n) { return n > 0 && n < experts; });
        const size_t bytes = table.size() * sizeof(MappedNVFP4Expert);
        if (mappedExperts && (cudaMalloc(&deviceTable, bytes) != cudaSuccess ||
            cudaMemcpy(deviceTable, table.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            (mixed && cudaMalloc(&pending, sizeof(PageableNVFP4Misses)) != cudaSuccess))) {
            cudaGetLastError();
            Reset();
            std::fprintf(stderr, "[Fastllm] NVFP4 mapping metadata unavailable, using staged uploads.\n");
            return;
        }
        std::fprintf(stderr, "[Fastllm] Expert host mapping cuda:%d: %zu/%zu experts, %zu segments, "
            "pinned=%zu bytes, weights=%zu bytes, budget=%zu bytes, failures=%d, lowRAM=%d, last=%s.\n",
            device, mappedExperts, table.size() - (group.exchange ? group.exchange->plan.owners.size() : 0),
            registrations, pinned, covered, budget,
            failures, int(lowMemory), cudaGetErrorString(lastError));
    }

    int Mapped(int layer) const { return deviceTable ? mappedByLayer[layer] : 0; }

    // Split H2D DMA at cudaHostRegister segment boundaries (CUDA permits direct
    // GPU loads across adjacent registrations, but cudaMemcpyAsync must stay
    // within a single registration).
    cudaError_t CopyToDeviceAsync(void *destination, const void *source, size_t bytes,
                                  cudaStream_t stream) const {
        if (!bytes) return cudaSuccess;
        auto *dst = static_cast<uint8_t *>(destination);
        auto *src = static_cast<const uint8_t *>(source);
        auto addr = reinterpret_cast<uintptr_t>(src);
        auto it = std::upper_bound(segments.begin(), segments.end(), addr,
            [](uintptr_t v, const Segment &s) { return v < s.end; });
        if (it == segments.end() || !it->alias || addr < it->begin)
            return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
        while (bytes) {
            if (it == segments.end() || !it->alias || addr < it->begin || addr >= it->end)
                return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
            const size_t chunk = std::min(bytes, size_t(it->end - addr));
            const cudaError_t rc = cudaMemcpyAsync(dst, src, chunk, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) return rc;
            dst += chunk; src += chunk; addr += chunk; bytes -= chunk;
            if (addr == it->end) ++it;
        }
        return cudaSuccess;
    }
};
