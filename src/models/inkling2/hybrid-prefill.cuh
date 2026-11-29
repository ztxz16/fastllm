// Included after HybridExpertRecords. The staging area belongs to this forward's
// cache lease. Decode's permanent slots always retain their original layout.
constexpr size_t promptDmaAlignment = 128;
struct PromptSlot {
    int resident;
    int rawPadding = 0;
};

#ifdef FASTLLM_INKLING_GROUPED_SM120
struct CachedFp4Blocks {
    const uint32_t *blocks;
    float outer;
    __device__ uint32_t word(size_t i) const { return blocks[i / 2 * 3 + i % 2]; }
    __device__ uint32_t factors(size_t i) const {
        unsigned result = 0;
        for (int j = 0; j < 4; ++j) {
            const float scale = __uint_as_float(blocks[(i * 4 + j) * 3 + 2]);
            result |= unsigned(__nv_fp8_e4m3(outer > 0 ? scale / outer : 0.f).__x) << (8 * j);
        }
        return result;
    }
};

template<bool Fp4>
__global__ void packPromptSlots(const uint8_t *raw, uint8_t *packed, const float *outer,
        const PromptSlot *slots, int groups, const uint8_t *cache, size_t stride, size_t offset,
        int n, int k, bool up, int guard) {
    const int e = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t values = size_t(n) * k, codes = Fp4 ? values / 2 : values;
    const size_t scales = values / (Fp4 ? 16 : 32);
    const auto slot = slots[e];
    const auto *src = raw + e * codes + slot.rawPadding;
    const auto *sf = raw + groups * (codes + guard) + e * scales + slot.rawPadding;
    const auto *hit = slot.resident >= 0 ? cache + size_t(slot.resident) * stride + offset : nullptr;
    auto *dst = packed + e * codes;
    auto *ds = packed + groups * codes + e * scales;
    if constexpr (Fp4) {
        if (i >= codes / 16) return;
        if (hit) native::packWeightTile(CachedFp4Blocks{reinterpret_cast<const uint32_t *>(hit), outer[e]},
                reinterpret_cast<uint4 *>(dst), reinterpret_cast<uint32_t *>(ds), n, k, false, i);
        else native::packWeightTile(native::RowMajorFp4{reinterpret_cast<const uint32_t *>(src),
                reinterpret_cast<const uint32_t *>(sf)}, reinterpret_cast<uint4 *>(dst),
                reinterpret_cast<uint32_t *>(ds), n, k, up, i);
    } else {
        if (i >= codes / 16) return;
        const int row = i / (k / 16), col = i % (k / 16);
        const int r = !hit && up ? 2 * (row % (n / 2)) + row / (n / 2) : row;
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(hit ? hit : src)[size_t(r) * (k / 16) + col];
        if (!(col % 2)) {
            const size_t j = size_t(r) * (k / 32) + col / 2;
            ds[cuda::grouped_sm120::scaleOffset(row, col / 2, k / 32)] =
                hit ? uint8_t(__float_as_uint(reinterpret_cast<const float *>(hit + codes)[j]) >> 23) : sf[j];
        }
    }
}

// Convert both projections atomically. Only one expert's input/output is on
// the device at a time. The same pack kernel serves loading and raw fallback.
bool preparePromptTiles(Projection &gate, Projection &down) {
    PromptWeightPlane codes[2], scales[2];
    Projection *weights[] = {&gate, &down};
    size_t maximum = 0;
    for (int i = 0; i < 2; ++i) {
        const auto &w = *weights[i];
        const size_t values = size_t(w.rows) * w.cols, n = w.host.size();
        const size_t code = values / (w.fp4 ? 2 : 1), scale = values / w.group;
        if (!codes[i].allocatePinned(n * code, true) || !scales[i].allocatePinned(n * scale, true)) return false;
        maximum = std::max(maximum, code + scale);
    }
    uint8_t *raw = nullptr;
    const auto status = cudaMalloc(&raw, 2 * maximum + sizeof(PromptSlot));
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    check(status);
    std::unique_ptr<uint8_t, decltype(&cudaFree)> owner(raw, cudaFree);
    auto *packed = raw + maximum;
    auto *slot = reinterpret_cast<PromptSlot *>(packed + maximum);
    const PromptSlot cold{-1};
    auto stream = cudaStreamPerThread;
    check(cudaMemcpyAsync(slot, &cold, sizeof(cold), cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < 2; ++i) {
        auto &w = *weights[i];
        const size_t n = w.host.size(), code = codes[i].bytes / n, scale = scales[i].bytes / n;
        auto kernel = w.fp4 ? packPromptSlots<true> : packPromptSlots<false>;
        for (size_t e = 0; e < n; ++e) {
            check(cudaMemcpyAsync(raw, w.promptCodes.data + e * code, code, cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(raw + code, w.promptScales.data + e * scale, scale, cudaMemcpyHostToDevice, stream));
            kernel<<<(code / 16 + 255) / 256, 256, 0, stream>>>(raw, packed, nullptr, slot, 1,
                nullptr, 0, 0, w.rows, w.cols, i == 0, 0);
            check(cudaMemcpyAsync(static_cast<uint8_t *>(codes[i].base) + e * code, packed, code, cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(static_cast<uint8_t *>(scales[i].base) + e * scale, packed + code, scale, cudaMemcpyDeviceToHost, stream));
        }
    }
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < 2; ++i) {
        weights[i]->promptCodes.swap(codes[i]);
        weights[i]->promptScales.swap(scales[i]);
    }
    return true;
}

#endif

std::vector<int> promptExpertOrder(const HybridMoeRoutes &plan) {
    auto order = plan.hits;
    order.insert(order.end(), plan.misses.begin(), plan.misses.end());
    std::sort(order.begin() + plan.hits.size(), order.end());
    return order;
}

struct PromptWeightStage {
    uint8_t *ptr = nullptr, *packed = nullptr;
    PrefillExpertUploads *uploads = nullptr;
    unsigned pending = 0;
    const bool separate;
    int capacity = 0, guard = promptDmaAlignment;
    std::shared_ptr<void> lease;
    PromptWeightStage(HybridExpertRecords &cache, const Projection &gate, int experts, bool rawLanes = false)
        : separate(rawLanes || gate.promptCodes.tiled) {
        const size_t values = size_t(gate.rows) * gate.cols;
        const size_t payload = gate.fp4 ? values / 2 + values / 16 : values + values / 32;
        const size_t suffix = cache.staging.keys.size() * cache.stride;
        // Keep the unpadded path when the suffix only just fits one expert.
        if (separate || (suffix >= 2 * payload && suffix < 2 * (payload + guard))) guard = 0;
        const size_t bytes = 2 * (payload + guard);
        capacity = std::min<size_t>(experts, suffix / bytes);
        if (capacity) ptr = cache.data.p + size_t(cache.resident) * cache.stride;
        if (auto arena = CurrentPrefillWorkspace()) {
            for (int n = experts; n > capacity; n /= 2) {
                if (auto p = arena->Allocate(n * bytes)) {
                    ptr = static_cast<uint8_t *>(p);
                    lease = std::shared_ptr<void>(p, [arena](void *v) { arena->FreeAfterStream(v, cudaStreamPerThread); });
                    capacity = n;
                    break;
                }
            }
        }
        if (ptr) packed = ptr + capacity * (payload + 2 * guard);
    }
    template<class Group>
    void begin(HybridExpertRecords &cache, PrefillExpertUploads &pool, const Projection &gate,
               const Projection &down, const Group &first, bool misses) {
        cache.publication.wait(cudaStreamPerThread, false);
        if (!lease) std::fill(cache.staging.keys.begin(), cache.staging.keys.end(), -1);
        if (!misses || !gate.promptCodes.pinned || !gate.promptScales.pinned ||
            !down.promptCodes.pinned || !down.promptScales.pinned) return;
        pool.begin(separate ? 2 : 1);
        uploads = &pool;
        upload(gate, true, first.experts, first.slots);
    }
    ~PromptWeightStage() {
        // Also protect the workspace lease if a partially queued upload throws.
        if (pending) cudaStreamSynchronize(uploads->stream);
    }
    uint8_t *destination(bool up) const { return up ? ptr : packed; }
    void upload(const Projection &w, bool up, const std::vector<int> &ids, const std::vector<PromptSlot> &slots) {
        const auto stream = uploads ? uploads->stream : cudaStreamPerThread;
        const int lane = separate && !up;
        auto *target = separate ? destination(up) : ptr;
        if (uploads) {
            pending |= 1u << lane;
            check(cudaStreamWaitEvent(stream, uploads->consumed[lane], 0));
        }
        const int groups = ids.size();
        const size_t values = size_t(w.rows) * w.cols;
        const size_t codes = w.fp4 ? values / 2 : values, scales = values / w.group;
        auto copy = [&](uint8_t *dst, const uint8_t *src, size_t bytes) {
            // Include the preceding file bytes in the run's private guard. The
            // copy engine reads an aligned source and pack still sees aligned quants.
            const size_t head = uploads && guard ? reinterpret_cast<uintptr_t>(src) % promptDmaAlignment : 0;
            check(cudaMemcpyAsync(dst - head, src - head, bytes + head, cudaMemcpyHostToDevice, stream));
        };
        // Copies for consecutive missing experts can be coalesced in each plane.
        for (int i = 0; i < groups;) {
            if (slots[i].resident >= 0) { ++i; continue; }
            int end = i + 1;
            while (end < groups && slots[end].resident < 0 && ids[end] == ids[end - 1] + 1) ++end;
            const int padding = slots[i].rawPadding;
            copy(target + i * codes + padding, w.promptCodes.data + ids[i] * codes, (end - i) * codes);
            copy(target + groups * (codes + guard) + i * scales + padding, w.promptScales.data + ids[i] * scales, (end - i) * scales);
            i = end;
        }
        if (uploads) check(cudaEventRecord(uploads->ready[lane], stream));
    }
    void wait(bool up) {
        if (uploads) {
            const int lane = separate && !up;
            check(cudaStreamWaitEvent(cudaStreamPerThread, uploads->ready[lane], 0));
            pending &= ~(1u << lane);
        }
    }
#ifdef FASTLLM_INKLING_GROUPED_SM120
    uint8_t *pack(const Projection &w, int groups, int hits, const PromptSlot *deviceSlots, const float *outer,
                  const HybridExpertRecords &cache, bool up) {
        const size_t codes = size_t(w.rows) * w.cols / (w.fp4 ? 2 : 1);
        wait(up);
        const auto kernel = w.fp4 ? packPromptSlots<true> : packPromptSlots<false>;
        auto *output = separate ? destination(up) : packed;
        const int count = separate ? hits : groups;
        if (count) kernel<<<dim3((codes / 16 + 255) / 256, count), 256, 0, cudaStreamPerThread>>>(
            ptr, output, outer, deviceSlots, groups, cache.data.p, cache.stride, up ? 0 : cache.gateBytes, w.rows, w.cols, up, guard);
        if (uploads && !separate) check(cudaEventRecord(uploads->consumed[0], cudaStreamPerThread));
        return output;
    }
#endif
    void projected(bool up) const {
        // A prepared weight buffer remains live until its GEMM has read it.
        if (uploads && separate) check(cudaEventRecord(uploads->consumed[!up], cudaStreamPerThread));
    }
};

// Build all route tables on the host, then stage them in a single transfer. The
// pinned upload ring owns its copy until DMA completes.
struct PromptTables {
    std::vector<uint8_t> host;
    Buffer<uint8_t> device;
    template<class T> size_t append(const std::vector<T> &values) {
        const size_t at = (host.size() + alignof(T) - 1) & ~(alignof(T) - 1);
        host.resize(at + values.size() * sizeof(T));
        std::memcpy(host.data() + at, values.data(), values.size() * sizeof(T));
        return at;
    }
    void upload() {
        device = Buffer<uint8_t>(host.size());
        check(cuda::UploadHostWeight(device.p, host.data(), host.size(), false, cudaStreamPerThread));
    }
    template<class T> T *get(size_t offset) const { return reinterpret_cast<T *>(device.p + offset); }
};
#ifdef FASTLLM_INKLING_GROUPED_SM120
struct PromptGroup {
    static constexpr int tileRows = 32;
    std::vector<int> experts;
    std::vector<PromptSlot> slots;
    size_t slotOffset, tasks, used, map, offsets, positions, factors[2]{};
    int tiles = 0, rows = 0, hits = 0;
    void prepare(PromptTables &tables, const HybridMoeRoutes &routes, const Projection &gate, const Projection &down, int guard) {
        int padding = 0;
        for (size_t i = 0; i < experts.size(); ++i) {
            if (slots[i].resident >= 0) {
                padding = 0;
                ++hits;
            } else if (i == 0 || slots[i - 1].resident >= 0 || experts[i] != experts[i - 1] + 1) {
                padding = (i + 1) * guard;
            }
            slots[i].rawPadding = padding;
        }
        slotOffset = tables.append(slots);
        if (gate.fp4) {
            std::vector<float> outer(experts.size());
            for (int i = 0; i < 2; ++i) {
                const auto &values = i ? down.hostOuter : gate.hostOuter;
                for (size_t j = 0; j < experts.size(); ++j) outer[j] = values[experts[j]];
                factors[i] = tables.append(outer);
            }
            std::vector<native::RouteGroup<tileRows>> host;
            for (int e = 0; e < int(experts.size()); ++e) {
                const auto &r = routes.grouped[experts[e]];
                for (int i = 0; i < int(r.size()); i += tileRows) {
                    host.emplace_back();
                    auto &tile = host.back();
                    tile.expert = e;
                    tile.first = rows + i;
                    tile.count = std::min(tileRows, int(r.size()) - i);
                    std::copy_n(r.data() + i, tile.count, tile.routes);
                }
                rows += r.size();
            }
            tiles = host.size();
            tasks = tables.append(host);
            used = tables.append(std::vector<native::PlanSize>{{tiles, rows}});
        } else {
            std::vector<int> local(routes.grouped.size(), -1), starts{0}, order;
            for (int e = 0; e < int(experts.size()); ++e) {
                local[experts[e]] = e;
                const auto &r = routes.grouped[experts[e]];
                order.insert(order.end(), r.begin(), r.end());
                starts.push_back(order.size());
            }
            rows = order.size();
            map = tables.append(local);
            offsets = tables.append(starts);
            positions = tables.append(order);
        }
    }
};

__global__ void promptLocalRoutes(const int *ids, const int *map, int *local, int routes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) local[i] = map[ids[i]];
}

__global__ void scatterPromptExperts(const __nv_bfloat16 *src, __nv_bfloat16 *dst, const int *order, int k) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < k / 8; j += blockDim.x)
        reinterpret_cast<uint4 *>(dst)[size_t(order[row]) * (k / 8) + j] =
            reinterpret_cast<const uint4 *>(src)[size_t(row) * (k / 8) + j];
}

// All groups execute on the compute stream. Reuse one scratch allocation for
// the whole layer and return it to the borrowed arena after the last consumer.
struct PromptBatchScratch {
    Buffer<uint8_t> storage;
    size_t input, scales, output, local = 0, metadata = 0, gemm = 0;
    PromptBatchScratch(const Projection &gate, const Projection &down, const std::vector<PromptGroup> &groups,
                       int routes, int sms) {
        int rows = 0, tiles = 0, experts = 0;
        for (const auto &g : groups) {
            rows = std::max(rows, g.rows);
            tiles = std::max(tiles, g.tiles);
            experts = std::max(experts, int(g.experts.size()));
        }
        size_t bytes = 0;
        auto reserve = [&](size_t n) {
            const size_t offset = (bytes + 255) & ~size_t(255);
            bytes = offset + n;
            return offset;
        };
        const int width = std::max(gate.cols, down.cols);
        if (gate.fp4) {
            input = reserve(sizeof(native::InputTile) * tiles * (PromptGroup::tileRows / 8) * (width / 64));
            scales = reserve(sizeof(float) * rows);
            output = reserve(sizeof(__nv_bfloat16) * rows * gate.rows);
        } else {
            input = reserve(size_t(rows) * width);
            scales = reserve(cuda::grouped_sm120::scaleRows(rows, experts) * (width / 32));
            output = reserve(sizeof(__nv_bfloat16) * rows * std::max(gate.rows, down.rows));
            local = reserve(sizeof(int) * routes);
            const auto work = mx::scratchSize(experts, sms);
            metadata = reserve(work.metadata);
            gemm = reserve(work.gemm);
        }
        storage = Buffer<uint8_t>(bytes, CurrentPrefillWorkspace());
    }
    template<class T> T *at(size_t offset) const { return reinterpret_cast<T *>(storage.p + offset); }
};

struct PromptExpertBatch {
    const Config &c;
    const Matrix &x;
    const float *scores;
    const Projection &gate, &down;
    const HybridExpertRecords &cache;
    PromptWeightStage &stage;
    const PromptGroup &group;
    const PromptGroup *next;
    const PromptTables &tables;
    const PromptBatchScratch &scratch;

    uint8_t *pack(const Projection &p, bool up) const {
        if (!stage.uploads) stage.upload(p, up, group.experts, group.slots);
        auto *packed = stage.pack(p, group.experts.size(), group.hits, tables.get<PromptSlot>(group.slotOffset),
                                  p.fp4 ? tables.get<float>(group.factors[!up]) : nullptr, cache, up);
        // Upload the next projection while GEMM reads its own buffer.
        if (stage.uploads) {
            if (up) stage.upload(down, false, group.experts, group.slots);
            else if (next) stage.upload(gate, true, next->experts, next->slots);
        }
        return packed;
    }
    void fp4(const native::Block16 *input, __nv_bfloat16 *result) const {
        constexpr int tileRows = PromptGroup::tileRows, warps = 8;
        const int tiles = group.tiles;
        const native::CompactRouteTiles<tileRows> plan{tables.get<native::RouteGroup<tileRows>>(group.tasks),
                                                      tables.get<native::PlanSize>(group.used)};
        auto *packed = scratch.at<native::InputTile>(scratch.input);
        auto *scales = scratch.at<float>(scratch.scales);
        auto *pair = scratch.at<__nv_bfloat16>(scratch.output);
        const auto stream = cudaStreamPerThread;
        native::packInput<<<dim3((gate.cols / 64 + 7) / 8, tiles, tileRows / 8), 256, 0, stream>>>(
            plan, input, packed, gate.cols, c.topK);
        auto project = [&](const Projection &w, auto up, __nv_bfloat16 *output) {
            auto *codes = pack(w, up);
            auto *sf = codes + size_t(group.experts.size()) * w.rows * w.cols / 2;
            native::Weights view{reinterpret_cast<uint4 *>(codes), reinterpret_cast<unsigned *>(sf), tables.get<float>(group.factors[!up])};
            native::groupedProject<warps, 1, decltype(up)::value><<<dim3((w.rows + 127) / 128, tiles), warps * 32, 0, stream>>>(
                view, up ? input : nullptr, up ? nullptr : scales, packed, plan, output, w.rows, w.cols, up ? c.topK : 1);
            stage.projected(up);
        };
        project(gate, std::true_type{}, pair);
        native::launchPackedActivation(RoutedSiTU<__nv_bfloat16>{pair, scores, c.gateCap, c.upCap},
            plan.tasks, plan.used, tiles, down.cols, packed, scales);
        project(down, std::false_type{}, result);
    }
    void mxfp8(const int *ids, const int *ranks, int sms, __nv_bfloat16 *result) const {
        const int groups = group.experts.size(), total = x.rows * c.topK;
        const int rows = group.rows;
        const int *deviceMap = tables.get<int>(group.map);
        int *starts = tables.get<int>(group.offsets);
        auto *local = scratch.at<int>(scratch.local);
        auto stream = cudaStreamPerThread;
        promptLocalRoutes<<<(total + 255) / 256, 256, 0, stream>>>(ids, deviceMap, local, total);
        auto *codes = scratch.at<uint8_t>(scratch.input), *scales = scratch.at<uint8_t>(scratch.scales);
        auto *sorted = scratch.at<__nv_bfloat16>(scratch.output);
        auto project = [&](const Projection &w, bool up, auto source) {
            packMxfp8Routes<true><<<up ? x.rows : total, 128, 0, stream>>>(
                source, codes, scales, local, starts, ranks, w.cols);
            mx::Buffers buffers{codes, scales, pack(w, up), sorted, scratch.at<uint8_t>(scratch.metadata), scratch.at<uint8_t>(scratch.gemm)};
            check(mx::projectPacked(buffers, starts, w.rows, w.cols, groups, sms, stream));
            stage.projected(up);
        };
        project(gate, true, InputRow{x.p});
        project(down, false, RoutedSiTU<__nv_bfloat16>{sorted, scores, c.gateCap, c.upCap});
        scatterPromptExperts<<<rows, 256, 0, stream>>>(sorted, result, tables.get<int>(group.positions), down.rows);
    }
};

#endif
