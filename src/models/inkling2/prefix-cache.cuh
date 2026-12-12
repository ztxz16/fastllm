// Only bounded, mutable state is copied. Full attention and global draft KV
// stay in the shared page trie. Each TP rank owns its snapshot storage.
struct PrefixCopies {
    struct Range { void *live; size_t offset, bytes; };
    std::vector<Range> ranges;
    size_t bytes = 0;

    void add(void *live, size_t offset, size_t length) {
        if (!length) return;
        ranges.push_back({live, offset, length});
        bytes = std::max(bytes, offset + length);
    }

    void submit(const fastkv::Buffer &buffer, bool restore) const {
        auto *base = static_cast<uint8_t *>(buffer.MutableData());
        if (bytes > buffer.Size()) throw std::logic_error("Inkling prefix exceeds its snapshot");
        if (buffer.Device() < 0) {
            for (const auto &r : ranges) {
                void *host = base + r.offset;
                auto status = cudaMemcpyAsync(restore ? r.live : host, restore ? host : r.live, r.bytes,
                    restore ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, cudaStreamPerThread);
                if (status != cudaSuccess) {
                    cudaStreamSynchronize(cudaStreamPerThread);
                    check(status);
                }
            }
        } else {
            std::vector<void *> destinations;
            std::vector<const void *> sources;
            std::vector<size_t> lengths;
            for (const auto &r : ranges) {
                destinations.push_back(restore ? r.live : base + r.offset);
                sources.push_back(restore ? base + r.offset : r.live);
                lengths.push_back(r.bytes);
            }
            if (!FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    destinations.data(), sources.data(), lengths.data(), int(lengths.size()))) {
                check(cudaStreamSynchronize(cudaStreamPerThread));
                throw std::runtime_error("Inkling batched prefix copy failed");
            }
        }
        // Lookup and eviction can run on another worker. Publish / release the
        // lease only after the writing / reading stream has finished with it.
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
};

struct PrefixWindow {
    struct Side { size_t offset = 0, bytes = 0; };
    std::array<Side, 2> sides;

    void transfer(VisitCache &visit, PrefixCopies &copies, bool restore) {
        int index = 0;
        for (auto *side : {visit.key, visit.value}) {
            auto &range = sides[index++];
            auto *pool = side->pagedKVCacheData;
            const size_t pageBytes = pool->GetBytes() / pool->maxPages;
            const size_t length = side->pageIndex.size() * pageBytes;
            if (!restore) range = {copies.bytes, length};
            if (range.bytes != length) throw std::logic_error("Inkling prefix window geometry changed");
            for (size_t i = 0; i < side->pageIndex.size(); ++i) {
                auto *gpu = static_cast<uint8_t *>(pool->cudaData) + size_t(side->pageIndex[i]) * pageBytes;
                copies.add(gpu, range.offset + i * pageBytes, pageBytes);
            }
        }
    }
};

struct PrefixState {
    int rows = 0, cols = 0;
    size_t offset = 0;

    void save(const Matrix &src, PrefixCopies &copies) {
        rows = src.rows;
        cols = src.cols;
        offset = copies.bytes;
        copies.add(src.p, offset, size_t(rows) * cols * sizeof(float));
    }

    Matrix load(PrefixCopies &copies) const {
        Matrix dst(rows, cols);
        copies.add(dst.p, offset, size_t(rows) * cols * sizeof(float));
        return dst;
    }
};

// Rebinding an ancestor in the shared page trie can leave an older recurrent
// snapshot indexed by the same tokens. Check the physical generations before
// pairing the private state with a trie path. These references do not pin KV.
struct PrefixPageGenerations {
    PagedCacheManager *pool;
    int slot, last;
    std::vector<long long> generations;
    PrefixPageGenerations(PagedCacheManager *pool, int slot, const std::vector<int> &pages)
        : pool(pool), slot(slot), last(pages.empty() ? -1 : pages.back()) {
        if (last < 0) return;
        {
            std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
            generations.reserve(pages.size());
            for (int id : pages) generations.push_back(pool->pageTimestamp.at(id));
        }
        pool->RegisterPrefixCheckpoint(last, generations.back());
    }
    PrefixPageGenerations(PrefixPageGenerations &&other) noexcept
        : pool(other.pool), slot(other.slot), last(std::exchange(other.last, -1)),
          generations(std::move(other.generations)) {}
    ~PrefixPageGenerations() {
        if (last >= 0 && GetPagedCacheManager(slot) == pool)
            pool->ReleasePrefixCheckpoint(last, generations.back());
    }

    bool current() const {
        if (last < 0 || GetPagedCacheManager(slot) != pool) return false;
        std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
        auto *node = last < pool->maxPages ? pool->FindTrieNodeLocked(last) : nullptr;
        for (auto it = generations.rbegin(); it != generations.rend(); ++it) {
            if (!node || node->pageId < 0 || node->timestamp != *it ||
                pool->pageTimestamp[node->pageId] != *it) return false;
            node = node->parent;
        }
        return node == pool->trieRoot;
    }
};

struct InklingPrefix : RecurrentPrefixKey {
    // A tail between regular prefill cuts was evaluated with a shorter GEMM.
    // Only a prompt ending in the same partial page reproduces that partition.
    int tail = 0, chunk = 0, interval = 0;
    bool decoded = false;
    std::vector<PrefixPageGenerations> targetPages, draftPages;
    bool pagesCurrent(bool draft) const {
        auto current = [](const PrefixPageGenerations &p) { return p.current(); };
        return std::all_of(targetPages.begin(), targetPages.end(), current) &&
               (!draft || std::all_of(draftPages.begin(), draftPages.end(), current));
    }
    fastkv::Buffer storage;
    std::vector<PrefixWindow> windows, draftWindows;
    std::vector<std::array<PrefixState, 4>> conv;
    PrefixState draftContext;
    bool hasDraft() const { return draftContext.rows && draftContext.cols; }
};

// The same token prefix may be recomputed on fresh pages. Preserve the existing
// tree binding only when its KV is bit-identical, including across GEMM shapes.
struct PrefixPagePair {
    const uint32_t *live, *cached;
    size_t words;
};
__global__ void comparePrefixPages(const PrefixPagePair *pairs, int *equal) {
    const auto pair = pairs[blockIdx.x];
    bool differs = false;
    for (size_t i = threadIdx.x; i < pair.words; i += blockDim.x)
        differs |= pair.live[i] != pair.cached[i];
    const bool any = __syncthreads_or(differs);
    if (!threadIdx.x) equal[blockIdx.x] = !any;
}

class PrefixPublication {
    struct Chain {
        PagedCacheManager *pool;
        int slot;
        std::vector<int> pages;
        std::vector<PrefixPageGenerations> *saved;
    };
    struct Candidate { size_t chain, at; int cached; };
    std::vector<Chain> chains;
    std::vector<Candidate> candidates;
    std::vector<PrefixPagePair> pairs;
public:
    void Add(const std::vector<uint64_t> &hashes, const Data &side, int slot,
             std::vector<PrefixPageGenerations> &saved) {
        auto *pool = side.pagedKVCacheData;
        if (side.pageIndex.size() < hashes.size()) throw std::logic_error("Incomplete Inkling global KV");
        const size_t index = chains.size();
        chains.push_back({pool, slot, {side.pageIndex.begin(), side.pageIndex.begin() + hashes.size()}, &saved});
        PagedPrefixMatch match;
        std::vector<int> resident;
        pool->QueryPrefix(hashes, match, resident);
        const size_t stride = pool->GetBytes() / pool->maxPages;
        if (stride % sizeof(uint32_t)) return;
        const auto *base = static_cast<const uint8_t *>(pool->cudaData);
        for (size_t i = 0; i < resident.size(); ++i) {
            const int live = side.pageIndex[i], cached = resident[i];
            if (live == cached) continue;
            candidates.push_back({index, i, cached});
            pairs.push_back({reinterpret_cast<const uint32_t *>(base + size_t(live) * stride),
                             reinterpret_cast<const uint32_t *>(base + size_t(cached) * stride),
                             stride / sizeof(uint32_t)});
        }
    }
    void Commit(const std::vector<uint64_t> &hashes) {
        // The decoder owns these rank-local pools throughout this scheduler forward.
        if (!pairs.empty()) {
            Buffer<PrefixPagePair> devicePairs(pairs.size());
            Buffer<int> deviceEqual(pairs.size());
            std::vector<int> equal(pairs.size());
            check(cudaMemcpyAsync(devicePairs.p, pairs.data(), pairs.size() * sizeof(PrefixPagePair),
                                  cudaMemcpyHostToDevice, cudaStreamPerThread));
            comparePrefixPages<<<pairs.size(), 128, 0, cudaStreamPerThread>>>(devicePairs.p, deviceEqual.p);
            check(cudaMemcpyAsync(equal.data(), deviceEqual.p, equal.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost, cudaStreamPerThread));
            check(cudaStreamSynchronize(cudaStreamPerThread));
            for (size_t i = 0; i < equal.size(); ++i) if (equal[i]) {
                const auto &c = candidates[i];
                chains[c.chain].pages[c.at] = c.cached;
            }
        }
        for (auto &chain : chains) {
            chain.pool->RecordPrefix(hashes, chain.pages);
            chain.saved->emplace_back(chain.pool, chain.slot, chain.pages);
        }
    }
};
