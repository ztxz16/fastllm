// Included inside namespace fastllm at the end of src/models/qwen4_exp.cpp.
// Persistent SSD PrefixCache adapter for Qwen4ExpModel (reuses V5/V4 DiskPrefixCache).

#if defined(FASTLLM_DISK_PREFIX_CACHE) && defined(USE_CUDA)
struct Qwen4ExpModel::Qwen4PersistentCache {
    using Json = json11::Json;
    using Clock = std::chrono::steady_clock;

    static constexpr size_t kStagingBytes = size_t(8) << 20;
    static constexpr size_t kImportRankStagingBytes = size_t(8) << 20;
    static constexpr size_t kMaxWriteQueue = 16;
    static constexpr int kDefaultDrainTimeoutMs = 60000;

    static uint64_t SteadyNowNs() {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
    }

    static uint64_t ReadMemAvailableBytes() {
        FILE *f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char line[256];
        uint64_t availKb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long val = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
                availKb = uint64_t(val);
                break;
            }
        }
        std::fclose(f);
        return availKb * 1024ULL;
    }

    static std::string Env(const char *name, const char *fallback = "") {
        const char *v = std::getenv(name);
        return (v && v[0] != '\0') ? std::string(v) : std::string(fallback);
    }

    static void Check(bool cond, const char *reason) {
        if (!cond) throw std::runtime_error(reason);
    }

    static std::string DtypeName(DataType dt) {
        switch (dt) {
            case DataType::FLOAT32: return "float32";
            case DataType::FLOAT16: return "float16";
            case DataType::BFLOAT16: return "bfloat16";
            case DataType::FP8_E4M3: return "fp8_e4m3";
            case DataType::INT8: return "int8";
            default: return "unknown";
        }
    }

    static std::string PageIdentityHex(uint64_t value) {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)value);
        return std::string(buf);
    }

    static int EnvInt(const char *name, int fallback) {
        const char *v = std::getenv(name);
        if (!v || !v[0]) return fallback;
        int parsed = std::atoi(v);
        return parsed > 0 ? parsed : fallback;
    }

    static uint64_t EnvU64(const char *name, uint64_t fallback) {
        const char *v = std::getenv(name);
        if (!v || !v[0]) return fallback;
        char *end = nullptr;
        unsigned long long parsed = std::strtoull(v, &end, 10);
        return (end != v && parsed > 0) ? uint64_t(parsed) : fallback;
    }

    // RAII page lease for background GPU D2H export.
    struct PageLease {
        PagedCacheManager *pool = nullptr;
        int device = 0;
        int rank = 0;
        int layer = 0; // 0..block_cnt-1 for target QSA, block_cnt for MTP
        int side = 0;  // 0=K, 1=V
        int kvHeadStart = 0;
        int localKvHeads = 0;
        int kvShardHalf = -1; // -1=full, 0=first half, 1=second half
        int pageLen = 0;
        int physPageLen = 0;
        int lastPageLen = 0; // only for MTP partial last page; 0 means full pages
        size_t physPageBytes = 0;
        size_t auxPageBytes = 0;
        bool hasAux = false;
        std::vector<int> ids;
        size_t released = 0;
        bool picked = false;

        ~PageLease() { Release(); }
        void ReleaseUpTo(size_t endIndex) {
            if (!picked || !pool) return;
            const size_t clamped = std::min(endIndex, ids.size());
            if (clamped <= released) return;
            std::vector<int> slice(ids.begin() + released, ids.begin() + clamped);
            pool->ReleasePageIndices(slice);
            released = clamped;
            if (released >= ids.size()) {
                picked = false;
                ids.clear();
                released = 0;
            }
        }
        void Release() {
            ReleaseUpTo(ids.size());
            picked = false;
            ids.clear();
            released = 0;
        }
    };

    // RAII rollback guard for GPU pages allocated during Import().
    struct PageAllocGuard {
        struct Entry {
            PagedCacheManager *pool = nullptr;
            std::vector<int> ids;
        };
        std::vector<Entry> entries;
        bool committed = false;
        ~PageAllocGuard() {
            if (!committed) {
                for (auto &e : entries) {
                    if (e.pool && !e.ids.empty()) {
                        e.pool->ReleasePageIndices(e.ids);
                    }
                }
            }
        }
        void Track(PagedCacheManager *pool, const std::vector<int> &ids) {
            if (pool && !ids.empty()) entries.push_back({pool, ids});
        }
        void Commit() { committed = true; }
    };

    // 4 KiB-aligned reusable buffer for zero-copy O_DIRECT V5 streaming reads (avoids zero-init).
    struct AlignedBuf {
        char *ptr = nullptr;
        size_t cap = 0;
        size_t sz = 0;
        AlignedBuf() = default;
        ~AlignedBuf() { Reset(); }
        AlignedBuf(const AlignedBuf &) = delete;
        AlignedBuf &operator=(const AlignedBuf &) = delete;
        AlignedBuf(AlignedBuf &&o) noexcept : ptr(o.ptr), cap(o.cap), sz(o.sz) {
            o.ptr = nullptr; o.cap = 0; o.sz = 0;
        }
        AlignedBuf &operator=(AlignedBuf &&o) noexcept {
            if (this != &o) { Reset(); ptr = o.ptr; cap = o.cap; sz = o.sz; o.ptr = nullptr; o.cap = 0; o.sz = 0; }
            return *this;
        }
        void Reset() {
            if (ptr) std::free(ptr);
            ptr = nullptr; cap = 0; sz = 0;
        }
        void Ensure(size_t bytes) {
            sz = bytes;
            if (bytes == 0) return;
            const size_t need = (bytes + 4095u) & ~size_t(4095u);
            if (need <= cap && ptr) return;
            void *mem = nullptr;
            if (posix_memalign(&mem, 4096, need) != 0 || !mem) {
                throw std::bad_alloc();
            }
            if (ptr) std::free(ptr);
            ptr = static_cast<char *>(mem);
            cap = need;
        }
        char *data() { return ptr; }
        const char *data() const { return ptr; }
        size_t size() const { return sz; }
        size_t capacity() const { return cap; }
    };

    struct ExportState {
        int issued = 0;
        int mtpIssued = 0;
        Json::array kv;
        std::string parentKey;
        int parentLen = 0;
        bool parentAdopted = false;
        std::atomic<bool> failed{false};
    };

    struct WriteJob {
        bool isImage = false;
        std::string imageKey;
        std::shared_ptr<std::vector<float>> imageData;

        ResponseContext *ctx = nullptr;
        std::shared_ptr<ExportState> exportState;
        std::string key;
        std::string prefixDigest;
        std::string provenance;
        int length = 0;
        bool promptEnd = false;
        std::vector<int> tokens;
        std::vector<ResponseContext::PrefixImage> images;
        std::shared_ptr<PrefixSnapshot> commonSnap;
        std::vector<std::shared_ptr<PageLease>> targetLeases;
        std::vector<std::shared_ptr<PageLease>> mtpLeases;
        int mtpKvTokens = 0;
        Clock::time_point enqueuedAt;
    };

    struct ReadTicket {
        enum class State { Queued, Reading, Ready, Consumed, Failed };
        std::atomic<int> state{int(State::Queued)};
        std::atomic<bool> cancelled{false};
        DiskPrefixCache::Checkpoint candidate;
        std::shared_ptr<DiskPrefixCache::ReadSession> reader;
        Json loadedState;
        std::string error;
        Clock::time_point startedAt;
        double readMs = 0.0;
        bool streaming = false;
    };

    Qwen4ExpModel *model = nullptr;
    std::string directory;
    std::string configuredIdentity;
    std::string storeIdentity;
    std::string family;
    std::string encoderIdentity;
    std::string draftIdentity;
    std::string policy;
    std::string runtimeIndexerDtype = "none";
    uint64_t diskLimit = uint64_t(256) << 30;
    int restoreTimeoutMs = 100000;

    std::mutex initMutex;
    bool initialized = false;
    bool failedInit = false;
    std::atomic<bool> admissionClosed{false};
    std::atomic<bool> stopping{false};
    std::atomic<bool> shutdownStarted{false};
    std::atomic<bool> abortExport{false};
    int reclaimWaiters = 0;

    std::shared_ptr<DiskPrefixCache> store;
    std::shared_ptr<DiskPrefixCache> imageStore;

    // Reusable pinned staging buffers + lowest-priority copy streams.
    void *exportPinned = nullptr;
    void *importPinned = nullptr;
    std::vector<void *> rankImportPinned;
    std::vector<std::array<void *, 2>> rankImportEvents;
    std::vector<void *> copyStreams;
    std::vector<int> copyStreamDevices;

    // Decode-yield scheduling state (keeps background D2H off PLX PCIe during active MTP3 decode).
    bool exportYieldDecode = true;
    int exportYieldMaxMs = 30000;
    std::atomic<uint64_t> lastDecodeActivityNs{0};
    std::atomic<bool> decodeBusy{false};

    // Write thread state.
    std::mutex writeMutex;
    std::condition_variable writeCv;
    std::condition_variable writeIdleCv;
    std::deque<WriteJob> writeQueue;
    std::set<std::string> pendingKeys;
    std::map<ResponseContext *, std::shared_ptr<ExportState>> exportStates;
    std::map<ResponseContext *, std::pair<std::string, int>> restoredParents;
    bool writeWorkerBusy = false;
    std::thread writeThread;

    // Read thread state.
    std::mutex readMutex;
    std::condition_variable readCv;
    std::deque<std::pair<ResponseContext *, std::shared_ptr<ReadTicket>>> readQueue;
    std::map<ResponseContext *, std::shared_ptr<ReadTicket>> readTickets;
    std::map<ResponseContext *, std::shared_ptr<DiskPrefixCache::ReadSession>> requestHolds;
    std::thread readThread;

    // Counters.
    std::atomic<uint64_t> commitsSubmitted{0};
    std::atomic<uint64_t> commitsDurable{0};
    std::atomic<uint64_t> commitsFailed{0};
    std::atomic<uint64_t> commitsInflight{0};
    std::atomic<uint64_t> writesSkipped{0};
    std::atomic<uint64_t> restoreHits{0};
    std::atomic<uint64_t> restoreMisses{0};
    std::atomic<uint64_t> restoreFailures{0};
    std::atomic<uint64_t> imageHits{0};
    std::atomic<uint64_t> imageSaves{0};
    std::atomic<uint64_t> totalWrittenBytes{0};
    std::atomic<uint64_t> totalReadBytes{0};

    explicit Qwen4PersistentCache(Qwen4ExpModel *owner) : model(owner) {
        directory = Env("FASTLLM_PREFIX_CACHE_DIR");
        configuredIdentity = Env("FASTLLM_PREFIX_CACHE_IDENTITY");
        family = Env("FASTLLM_PREFIX_CACHE_FAMILY_IDENTITY");
        encoderIdentity = Env("FASTLLM_PREFIX_CACHE_ENCODER_IDENTITY");
        draftIdentity = Env("FASTLLM_PREFIX_CACHE_DRAFT_IDENTITY", "none");
        policy = Env("FASTLLM_PREFIX_CACHE_RESTORE_POLICY", "auto");
        diskLimit = EnvU64("FASTLLM_PREFIX_CACHE_DISK_BYTES", uint64_t(256) << 30);
        restoreTimeoutMs = EnvInt("FASTLLM_PREFIX_CACHE_RESTORE_TIMEOUT_MS", 100000);
        const std::string yieldEnv = Env("FASTLLM_PREFIX_EXPORT_YIELD_DECODE", "1");
        exportYieldDecode = (yieldEnv != "0" && yieldEnv != "false" && yieldEnv != "off");
        exportYieldMaxMs = EnvInt("FASTLLM_PREFIX_EXPORT_YIELD_MAX_MS", 180000);
    }

    void NotifyDecodeActivity(bool active) {
        if (active) {
            lastDecodeActivityNs.store(SteadyNowNs(), std::memory_order_relaxed);
            decodeBusy.store(true, std::memory_order_release);
        } else {
            decodeBusy.store(false, std::memory_order_release);
            lastDecodeActivityNs.store(0, std::memory_order_release);
            writeCv.notify_all();
        }
    }

    void MarkPromptEndGrace() {
        if (!exportYieldDecode) return;
        lastDecodeActivityNs.store(SteadyNowNs(), std::memory_order_relaxed);
    }

    bool HasLowKvFreeHeadroom() const {
        const auto ranks = Ranks();
        if (ranks.empty() || !ranks[0] || !ranks[0]->servingCache) return false;
        for (int l = 0; l < model->block_cnt; ++l) {
            if (model->IsLinearAttentionLayer(l)) continue;
            if (!ranks[0]->IsActiveFullAttentionLayer(l)) continue;
            auto &kPool = ranks[0]->servingCache->layers[l].first;
            if (!kPool || kPool->maxPages <= 0) continue;
            std::unique_lock<std::mutex> lock(kPool->pageIndexLocker, std::try_to_lock);
            if (!lock.owns_lock()) return false;
            return kPool->FreePageCount() * 4 < kPool->maxPages;
        }
        return false;
    }

    bool ShouldYieldToDecode(Clock::time_point waitStart) const {
        if (!exportYieldDecode) return false;
        if (admissionClosed.load(std::memory_order_acquire) ||
            stopping.load(std::memory_order_acquire) ||
            abortExport.load(std::memory_order_acquire)) {
            return false;
        }
        const auto waitedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - waitStart).count();
        if (waitedMs >= exportYieldMaxMs) return false;
        if (HasLowKvFreeHeadroom()) return false;
        const uint64_t nowNs = SteadyNowNs();
        const uint64_t lastNs = lastDecodeActivityNs.load(std::memory_order_acquire);
        const bool busy = decodeBusy.load(std::memory_order_acquire);
        if (busy) {
            // Safety cap: if decodeBusy was not explicitly cleared for >2s, resume export.
            if (lastNs > 0 && nowNs > lastNs && (nowNs - lastNs) > 2000000000ULL) return false;
            return true;
        }
        return lastNs > 0 && nowNs > lastNs && (nowNs - lastNs) < 80000000ULL;
    }

    void WaitForDecodeIdle(Clock::time_point waitStart) {
        if (!exportYieldDecode) return;
        while (ShouldYieldToDecode(waitStart)) {
            std::unique_lock<std::mutex> lock(writeMutex);
            if (writeQueue.size() >= 4 || reclaimWaiters > 0 ||
                admissionClosed.load(std::memory_order_acquire) ||
                stopping.load(std::memory_order_acquire) ||
                abortExport.load(std::memory_order_acquire)) {
                return;
            }
            writeCv.wait_for(lock, std::chrono::milliseconds(20), [this]() {
                return admissionClosed.load(std::memory_order_acquire) ||
                       stopping.load(std::memory_order_acquire) ||
                       abortExport.load(std::memory_order_acquire) ||
                       reclaimWaiters > 0 ||
                       writeQueue.size() >= 4 ||
                       (!decodeBusy.load(std::memory_order_acquire) &&
                        lastDecodeActivityNs.load(std::memory_order_acquire) == 0);
            });
        }
    }

    ~Qwen4PersistentCache() {
        Stop();
    }

    // Rank helpers: unify TP (ranks[0..N-1]) and single-GPU ({model}).
    std::vector<Qwen4ExpModel *> Ranks() const {
        if (model->threadTpState && !model->threadTpState->ranks.empty()) {
            std::vector<Qwen4ExpModel *> out;
            out.reserve(model->threadTpState->ranks.size());
            for (const auto &r : model->threadTpState->ranks) out.push_back(r.get());
            return out;
        }
        return {model};
    }

    int RankDevice(size_t rankIdx, Qwen4ExpModel *rankModel) const {
        if (model->threadTpState && rankIdx < model->threadTpState->devices.size()) {
            return model->threadTpState->devices[rankIdx];
        }
        if (rankModel->servingCache) {
            for (const auto &p : rankModel->servingCache->layers) {
                if (p.first && !p.first->dataDeviceIds.empty()) return p.first->dataDeviceIds.front();
            }
        }
        return 0;
    }

    void ComputeKvHeadSpan(size_t rankIdx, size_t rankCount, int layer,
                           const PagedCacheManager *pool, int &kvHeadStart, int &localKvHeads) const {
        localKvHeads = (pool && pool->dims.size() >= 3) ? pool->dims[2] : model->num_key_value_heads;
        if (rankCount <= 1) {
            kvHeadStart = 0;
            return;
        }
        if (model->qsaLayerSplitTp4 && layer < model->block_cnt) {
            kvHeadStart = int(rankIdx & 1) * localKvHeads;
            return;
        }
        const int groupRatio = std::max(1, model->num_attention_heads / std::max(1, model->num_key_value_heads));
        kvHeadStart = (int(rankIdx) * model->num_attention_heads / int(rankCount)) / groupRatio;
    }

    std::string DetectRuntimeIndexerDtype() const {
        const auto ranks = Ranks();
        for (int l = 0; l < model->block_cnt; ++l) {
            if (model->IsLinearAttentionLayer(l)) continue;
            for (auto *r : ranks) {
                if (!r->IsActiveFullAttentionLayer(l)) continue;
                if (!r->servingCache || l >= int(r->servingCache->layers.size())) continue;
                auto &kPool = r->servingCache->layers[l].first;
                if (!kPool || !kPool->auxiliaryPages) return "none";
                const auto &aux = *kPool->auxiliaryPages;
                if (aux.dataType == DataType::INT8 && aux.dims.size() >= 3 && aux.dims[2] == 132) {
                    return "int8_q128_f32";
                }
                if (aux.dataType == DataType::FLOAT16) return "float16";
                if (aux.dataType == DataType::FLOAT32) return "float32";
                return DtypeName(aux.dataType);
            }
        }
        return "none";
    }

    std::string MediaDigest(const std::vector<ResponseContext::PrefixImage> &images, int length) const {
        std::string raw;
        for (const auto &img : images) {
            if (img.first >= length) continue;
            if (raw.empty()) {
                raw = encoderIdentity;
                raw.push_back('|');
            }
            raw += std::to_string(img.first);
            raw.push_back(':');
            for (int k = 0; k < 8; ++k) {
                if (k) raw.push_back(',');
                raw += std::to_string(img.second[k]);
            }
            raw.push_back(';');
        }
        return raw.empty() ? std::string() : DiskPrefixCache::Digest(raw);
    }

    std::string MakePrefixKey(const std::vector<int> &tokens, int length,
                              const std::vector<ResponseContext::PrefixImage> &images) const {
        return DiskPrefixCache::PrefixKey(tokens, length, MediaDigest(images, length));
    }

    std::vector<std::string> ComputePageIdentities(
            const std::vector<int> &tokens, int length, int pageLen,
            const std::vector<ResponseContext::PrefixImage> &images) const {
        Check(length >= 0 && pageLen > 0 && length <= int(tokens.size()) && (length % pageLen) == 0,
              "qwen4_ssd_page_identity_shape");
        const size_t pages = size_t(length / pageLen);
        std::vector<std::string> pageKeys(pages);
        for (const auto &img : images) {
            if (img.first < 0 || img.first >= length) continue;
            const size_t pg = size_t(img.first / pageLen);
            if (pageKeys[pg].empty()) {
                pageKeys[pg] = encoderIdentity;
                pageKeys[pg].push_back('|');
            }
            pageKeys[pg] += std::to_string(img.first % pageLen);
            pageKeys[pg].push_back(':');
            for (int k = 0; k < 8; ++k) {
                if (k) pageKeys[pg].push_back(',');
                pageKeys[pg] += std::to_string(img.second[k]);
            }
            pageKeys[pg].push_back(';');
        }
        std::vector<std::string> out;
        out.reserve(pages);
        uint64_t chain = 0;
        for (size_t p = 0; p < pages; ++p) {
            chain = PagedCacheManager::HashTokenPrefixPage(
                chain, tokens.data() + p * size_t(pageLen), pageLen, pageKeys[p]);
            out.push_back(PageIdentityHex(chain));
        }
        return out;
    }

    Json BuildRuntimeLayout(const std::string &specKind) const {
        Json::array linearFlags;
        for (int l = 0; l < model->block_cnt; ++l) {
            linearFlags.push_back(model->IsLinearAttentionLayer(l));
        }
        return Json::object{
            {"model_family", "qwen4_exp"},
            {"block_cnt", model->block_cnt},
            {"num_kv_heads", model->num_key_value_heads},
            {"head_dim", model->head_dim},
            {"num_k_heads", model->num_k_heads},
            {"num_v_heads", model->num_v_heads},
            {"head_k_dim", model->head_k_dim},
            {"head_v_dim", model->head_v_dim},
            {"linear_conv_kernel", model->linearConvKernel},
            {"hc_count", model->hcCount},
            {"embed_dim", model->embed_dim},
            {"indexer_head_dim", model->indexerHeadDim},
            {"indexer_compress_ratio", model->indexerCompressRatio},
            {"indexer_dtype", runtimeIndexerDtype},
            {"kv_dtype", DtypeName(model->kvCacheDataType)},
            {"linear", linearFlags},
            {"speculative", specKind},
        };
    }

    bool Ensure() {
        std::lock_guard<std::mutex> lock(initMutex);
        if (initialized) return true;
        if (failedInit || stopping.load() || directory.empty()) return false;
        try {
            Check(DiskPrefixCache::IsDigest(configuredIdentity) &&
                  DiskPrefixCache::IsDigest(family) &&
                  DiskPrefixCache::IsDigest(encoderIdentity),
                  "qwen4_ssd_invalid_identity");
            const auto ranks = Ranks();
            Check(!ranks.empty(), "qwen4_ssd_no_ranks");
            for (auto *r : ranks) {
                Check(r->servingCache != nullptr, "qwen4_ssd_no_serving_cache");
            }
            runtimeIndexerDtype = DetectRuntimeIndexerDtype();
            storeIdentity = DiskPrefixCache::Digest(configuredIdentity + ":" + runtimeIndexerDtype);
            const int ioThreads = EnvInt("FASTLLM_PREFIX_V5_READ_THREADS", 4);
            store = std::make_shared<DiskPrefixCache>(directory, storeIdentity, diskLimit, family, ioThreads);
            imageStore = std::make_shared<DiskPrefixCache>(directory, encoderIdentity, diskLimit, encoderIdentity, 1);

            const std::string startupRaw = DiskPrefixCache::StartupManifest();
            if (!startupRaw.empty()) {
                std::string parseErr;
                Json startup = Json::parse(startupRaw, parseErr);
                if (parseErr.empty() && startup.is_object()) {
                    store->PutMetadata("identity:" + family, startup);
                }
            }
            if (std::getenv("FASTLLM_PREFIX_CACHE_SELFCHECK") != nullptr) {
                store->SelfCheckStorage();
            }

            // Preallocate reusable pinned staging buffers & copy streams ONCE before disable_cuda_malloc().
            Qwen4CudaDeviceGuard devGuard;
            exportPinned = FastllmCudaHostMalloc(kStagingBytes);
            importPinned = FastllmCudaHostMalloc(kStagingBytes);
            Check(exportPinned != nullptr && importPinned != nullptr, "qwen4_ssd_pinned_alloc_failed");
            copyStreams.resize(ranks.size(), nullptr);
            copyStreamDevices.resize(ranks.size(), 0);
            rankImportPinned.resize(ranks.size(), nullptr);
            rankImportEvents.resize(ranks.size(), {nullptr, nullptr});
            for (size_t r = 0; r < ranks.size(); ++r) {
                const int dev = RankDevice(r, ranks[r]);
                copyStreamDevices[r] = dev;
                FastllmCudaSetDevice(dev);
                copyStreams[r] = FastllmCudaStreamCreateLowestPriority();
                Check(copyStreams[r] != nullptr, "qwen4_ssd_copy_stream_failed");
                rankImportPinned[r] = FastllmCudaHostMalloc(kImportRankStagingBytes);
                Check(rankImportPinned[r] != nullptr, "qwen4_ssd_rank_pinned_alloc_failed");
                rankImportEvents[r][0] = FastllmCudaEventCreate();
                rankImportEvents[r][1] = FastllmCudaEventCreate();
                Check(rankImportEvents[r][0] != nullptr && rankImportEvents[r][1] != nullptr,
                      "qwen4_ssd_rank_event_alloc_failed");
            }

            if (model->threadTpState) {
                model->threadTpState->hasPersistentPrefixCache = true;
                model->threadTpState->reclaimPersistentLeases = [this]() { return ReclaimWriteLeases(); };
            }
            writeThread = std::thread([this]() { WriteLoop(); });
            readThread = std::thread([this]() { ReadLoop(); });
            initialized = true;
            PrefixCacheInfo("[Prefix SSD] Qwen4 persistent cache ready: dir=%s store=%s identity=%s indexer=%s kv=%s policy=%s.\n",
                            directory.c_str(),
                            DiskPrefixV5Enabled() ? "v5" : "v4",
                            storeIdentity.substr(0, 12).c_str(),
                            runtimeIndexerDtype.c_str(),
                            DtypeName(model->kvCacheDataType).c_str(),
                            policy.c_str());
            return true;
        } catch (const std::exception &e) {
            failedInit = true;
            std::fprintf(stderr, "[Prefix SSD] Qwen4 init failed (disabled): %s\n", e.what());
            return false;
        }
    }

    // ---- Request Lifecycle ----
    void Created(ResponseContext *ctx) {
        if (!ctx) return;
        std::lock_guard<std::mutex> lock(writeMutex);
        exportStates[ctx] = std::make_shared<ExportState>();
    }

    void Restored(ResponseContext *ctx) {
        if (!ctx || ctx->cacheLen <= 0) return;
        if (ctx->prefixRestore.phase == PrefixCacheRestoreStatus::Ready) {
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Adopted;
            ctx->prefixRestore.cachedTokens = ctx->cacheLen;
        }
        std::lock_guard<std::mutex> lock(writeMutex);
        auto &st = exportStates[ctx];
        if (!st) st = std::make_shared<ExportState>();
        auto it = restoredParents.find(ctx);
        if (it != restoredParents.end() && it->second.second == ctx->cacheLen) {
            st->parentKey = it->second.first;
            st->parentLen = it->second.second;
            st->parentAdopted = false;
            restoredParents.erase(it);
        } else if (st->parentKey.empty()) {
            // Restored from RAM L1 snapshot (possibly non-page-aligned at prompt end):
            // adopt the largest page-aligned prefix already persisted on SSD for delta export.
            const int pageLen = std::max(1, GetPageLen());
            const int alignedParent = (ctx->cacheLen / pageLen) * pageLen;
            if (alignedParent > 0 && int(ctx->allTokens.size()) >= alignedParent) {
                st->parentKey = MakePrefixKey(ctx->allTokens, alignedParent, ctx->prefixImages);
                st->parentLen = alignedParent;
                st->parentAdopted = false;
            }
        }
    }

    void ReleaseHold(ResponseContext *ctx) {
        if (!ctx) return;
        std::shared_ptr<DiskPrefixCache::ReadSession> hold;
        {
            std::lock_guard<std::mutex> lock(readMutex);
            auto it = requestHolds.find(ctx);
            if (it != requestHolds.end()) {
                hold = std::move(it->second);
                requestHolds.erase(it);
            }
        }
        // Destroy outside lock.
        hold.reset();
    }

    void ResetRestore(ResponseContext *ctx) {
        if (!ctx) return;
        ctx->prefixRestore = PrefixCacheRestoreStatus{};
        std::shared_ptr<DiskPrefixCache::ReadSession> hold;
        {
            std::lock_guard<std::mutex> lock(readMutex);
            auto it = readTickets.find(ctx);
            if (it != readTickets.end()) {
                it->second->cancelled.store(true, std::memory_order_release);
                readTickets.erase(it);
            }
            auto hit = requestHolds.find(ctx);
            if (hit != requestHolds.end()) {
                hold = std::move(hit->second);
                requestHolds.erase(hit);
            }
        }
        hold.reset();
        {
            std::lock_guard<std::mutex> lock(writeMutex);
            restoredParents.erase(ctx);
        }
    }

    void Removed(ResponseContext *ctx) {
        if (!ctx) return;
        ResetRestore(ctx);
        {
            std::lock_guard<std::mutex> lock(writeMutex);
            exportStates.erase(ctx);
        }
    }

    // ---- Image Embedding SSD Cache ----
    size_t LoadImage(const std::string &key, size_t expected, std::vector<float> &output) {
        if (policy == "never" || !Ensure() || !imageStore || expected == 0) return 0;
        try {
            const auto t0 = Clock::now();
            auto reader = imageStore->BeginRead();
            auto state = reader.Load(DiskPrefixCache::Digest(encoderIdentity + key));
            Check(state["count"].number_value() == double(expected), "qwen4_ssd_image_shape");
            std::vector<float> data(expected);
            reader.ReadBytes(state["chunks"], expected * sizeof(float),
                             [&](size_t offset, const char *p, size_t n) {
                                 std::memcpy(reinterpret_cast<char *>(data.data()) + offset, p, n);
                             });
            output.insert(output.end(), data.begin(), data.end());
            totalReadBytes.fetch_add(reader.ReadBytesCount(), std::memory_order_relaxed);
            imageHits.fetch_add(1, std::memory_order_relaxed);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            PrefixCacheInfo("[Vision] Image SSD cache hit (%zu bytes, %.1f ms).\n",
                            expected * sizeof(float), ms);
            return expected;
        } catch (const std::exception &) {
            return 0;
        }
    }

    void SaveImage(const std::string &key, const float *data, size_t count) {
        if (!data || count == 0 || admissionClosed.load() || stopping.load() || !Ensure()) return;
        std::lock_guard<std::mutex> lock(writeMutex);
        if (stopping.load() || admissionClosed.load() || writeQueue.size() >= kMaxWriteQueue) {
            writesSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        WriteJob job;
        job.isImage = true;
        job.imageKey = DiskPrefixCache::Digest(encoderIdentity + key);
        job.imageData = std::make_shared<std::vector<float>>(data, data + count);
        job.enqueuedAt = Clock::now();
        writeQueue.push_back(std::move(job));
        writeCv.notify_one();
    }

    // ---- Capture (Non-blocking enqueue from prefill path) ----
    void Capture(ResponseContext *ctx, const std::shared_ptr<PrefixSnapshot> &common, bool promptEnd) {
        if (!ctx || !common || common->cachedLen <= 0) return;
        if (admissionClosed.load() || stopping.load() || !Ensure()) return;
        const int pageLen = std::max(1, GetPageLen());
        const int length = common->cachedLen;
        if (length % pageLen != 0 || int(common->tokens.size()) < length) return;

        const auto ranks = Ranks();
        const bool isTp = (ranks.size() > 1);
        if (isTp && common->ranks.size() != ranks.size()) return;
        auto snapOf = [&](size_t r) -> const std::shared_ptr<PrefixSnapshot> & {
            return isTp ? common->ranks[r] : common;
        };
        for (size_t r = 0; r < ranks.size(); ++r) {
            if (!snapOf(r) || snapOf(r)->cachedLen != length ||
                int(snapOf(r)->layers.size()) < model->block_cnt) return;
        }

        const std::string prefixKey = MakePrefixKey(common->tokens, length, common->state.prefixImages);
        std::shared_ptr<ExportState> expState;
        {
            std::lock_guard<std::mutex> lock(writeMutex);
            if (stopping.load() || admissionClosed.load()) return;
            if (pendingKeys.count(prefixKey)) return;
            if (writeQueue.size() >= kMaxWriteQueue) {
                writesSkipped.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            auto &slot = exportStates[ctx];
            if (!slot || slot->failed.load(std::memory_order_acquire)) {
                slot = std::make_shared<ExportState>();
            }
            expState = slot;
            if (length <= expState->issued) return;
            pendingKeys.insert(prefixKey);
        }

        WriteJob job;
        job.ctx = ctx;
        job.exportState = expState;
        job.key = prefixKey;
        job.prefixDigest = prefixKey;
        job.length = length;
        job.promptEnd = promptEnd;
        job.tokens.assign(common->tokens.begin(), common->tokens.begin() + length);
        job.images = common->state.prefixImages;
        job.commonSnap = common;
        job.enqueuedAt = Clock::now();

        const int totalPages = length / pageLen;
        // Pick GPU pages for all active (rank, QSA layer, side) so background D2H is safe from eviction.
        try {
            for (int layer = 0; layer < model->block_cnt; ++layer) {
                if (model->IsLinearAttentionLayer(layer)) continue;
                for (size_t r = 0; r < ranks.size(); ++r) {
                    if (!ranks[r]->IsActiveFullAttentionLayer(layer)) continue;
                    const auto &ls = snapOf(r)->layers[layer];
                    for (int side = 0; side < 2; ++side) {
                        const Data &kv = (side == 0) ? ls.first : ls.second;
                        Check(Qwen4IsPagedKV(kv) && kv.pagedKVCacheData != nullptr &&
                              int(kv.pageIndex.size()) >= totalPages,
                              "qwen4_ssd_capture_paged_kv");
                        auto *pool = kv.pagedKVCacheData;
                        auto lease = std::make_shared<PageLease>();
                        lease->pool = pool;
                        lease->device = RankDevice(r, ranks[r]);
                        lease->rank = int(r);
                        lease->layer = layer;
                        lease->side = side;
                        ComputeKvHeadSpan(r, ranks.size(), layer, pool, lease->kvHeadStart, lease->localKvHeads);
                        lease->kvShardHalf = pool->kvShardHalf;
                        lease->pageLen = pool->pageLen;
                        lease->physPageLen = pool->dims[1];
                        lease->physPageBytes = size_t(pool->dims[1]) * pool->dims[2] * pool->dims[3] * pool->unitSize;
                        if (side == 0 && pool->auxiliaryPages) {
                            lease->hasAux = true;
                            lease->auxPageBytes = pool->auxiliaryPages->GetBytes() / pool->maxPages;
                        }
                        lease->ids.assign(kv.pageIndex.begin(), kv.pageIndex.begin() + totalPages);
                        pool->Pick(lease->ids);
                        lease->picked = true;
                        job.targetLeases.push_back(std::move(lease));
                    }
                }
            }

            // Pick MTP KV pages if native MTP state is present on all ranks.
            const auto &r0Mtp = snapOf(0)->state.mtpState;
            if (r0Mtp && !r0Mtp->dflashSession) {
                bool allHaveMtp = true;
                const int mtpKvLen = std::max(0, length - 1);
                const int mtpPages = mtpKvLen > 0 ? (mtpKvLen + pageLen - 1) / pageLen : 0;
                for (size_t r = 0; r < ranks.size(); ++r) {
                    const auto &m = snapOf(r)->state.mtpState;
                    if (!m || m->dflashSession || !m->hasDeferredTargetHidden ||
                        !Qwen4IsPagedKV(m->key) || !Qwen4IsPagedKV(m->value) ||
                        int(m->key.pageIndex.size()) < mtpPages ||
                        int(m->value.pageIndex.size()) < mtpPages) {
                        allHaveMtp = false;
                        break;
                    }
                }
                if (allHaveMtp && mtpPages > 0) {
                    job.mtpKvTokens = mtpKvLen;
                    const int lastLen = mtpKvLen - (mtpPages - 1) * pageLen;
                    for (size_t r = 0; r < ranks.size(); ++r) {
                        const auto &m = snapOf(r)->state.mtpState;
                        for (int side = 0; side < 2; ++side) {
                            const Data &kv = (side == 0) ? m->key : m->value;
                            auto *pool = kv.pagedKVCacheData;
                            auto lease = std::make_shared<PageLease>();
                            lease->pool = pool;
                            lease->device = RankDevice(r, ranks[r]);
                            lease->rank = int(r);
                            lease->layer = model->block_cnt;
                            lease->side = side;
                            ComputeKvHeadSpan(r, ranks.size(), model->block_cnt, pool,
                                              lease->kvHeadStart, lease->localKvHeads);
                            lease->kvShardHalf = pool->kvShardHalf;
                            lease->pageLen = pool->pageLen;
                            lease->physPageLen = pool->dims[1];
                            lease->lastPageLen = lastLen;
                            lease->physPageBytes = size_t(pool->dims[1]) * pool->dims[2] * pool->dims[3] * pool->unitSize;
                            if (side == 0 && pool->auxiliaryPages) {
                                lease->hasAux = true;
                                lease->auxPageBytes = pool->auxiliaryPages->GetBytes() / pool->maxPages;
                            }
                            lease->ids.assign(kv.pageIndex.begin(), kv.pageIndex.begin() + mtpPages);
                            pool->Pick(lease->ids);
                            lease->picked = true;
                            job.mtpLeases.push_back(std::move(lease));
                        }
                    }
                    job.provenance = "qwen4:mtp";
                } else {
                    job.provenance = "qwen4:target";
                }
            } else if (r0Mtp && r0Mtp->dflashSession) {
                job.provenance = "qwen4:dflash2:" + draftIdentity.substr(0, std::min<size_t>(16, draftIdentity.size()));
            } else {
                job.provenance = "qwen4:target";
            }
        } catch (const std::exception &e) {
            std::lock_guard<std::mutex> lock(writeMutex);
            pendingKeys.erase(prefixKey);
            writesSkipped.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[Prefix SSD] Qwen4 capture skipped: %s\n", e.what());
            return;
        }

        {
            std::lock_guard<std::mutex> lock(writeMutex);
            writeQueue.push_back(std::move(job));
        }
        if (promptEnd) {
            MarkPromptEndGrace();
        }
        writeCv.notify_one();
    }

    // Reclaim GPU KV page leases held by background SSD exports so foreground
    // prefill or SSD restore never OOMs under tight KV pressure (e.g. 512K -> 1M).
    bool ReclaimWriteLeases() {
        if (!initialized) return false;
        std::vector<WriteJob> dropped;
        bool wasBusy = false;
        {
            std::lock_guard<std::mutex> lock(writeMutex);
            ++reclaimWaiters;
            std::deque<WriteJob> kept;
            while (!writeQueue.empty()) {
                WriteJob job = std::move(writeQueue.front());
                writeQueue.pop_front();
                if (job.isImage) {
                    kept.push_back(std::move(job));
                } else {
                    pendingKeys.erase(job.key);
                    writesSkipped.fetch_add(1, std::memory_order_relaxed);
                    dropped.push_back(std::move(job));
                }
            }
            writeQueue = std::move(kept);
            wasBusy = writeWorkerBusy;
            if (wasBusy) {
                abortExport.store(true, std::memory_order_release);
                writeIdleCv.notify_all();
                writeCv.notify_all();
            }
        }
        const bool hadQueued = !dropped.empty();
        // Release queued GPU leases and snapshots outside writeMutex.
        dropped.clear();
        if (wasBusy) {
            std::unique_lock<std::mutex> lock(writeMutex);
            writeIdleCv.wait_for(lock, std::chrono::milliseconds(5000), [this]() {
                return !writeWorkerBusy;
            });
            --reclaimWaiters;
            if (reclaimWaiters == 0) {
                abortExport.store(false, std::memory_order_release);
                writeCv.notify_all();
            }
        } else {
            std::lock_guard<std::mutex> lock(writeMutex);
            --reclaimWaiters;
            if (reclaimWaiters == 0) {
                abortExport.store(false, std::memory_order_release);
                writeCv.notify_all();
            }
        }
        if (hadQueued || wasBusy) {
            PrefixCacheInfo("[Prefix SSD] Qwen4 reclaimed background export GPU leases (queued=%d active=%d).\n",
                            hadQueued ? 1 : 0, wasBusy ? 1 : 0);
        }
        return hadQueued || wasBusy;
    }

    // ---- Background Write Worker ----
    void WriteLoop() {
        while (true) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lock(writeMutex);
                writeCv.wait(lock, [this]() {
                    return stopping.load() || (!writeQueue.empty() && reclaimWaiters == 0);
                });
                if (writeQueue.empty()) {
                    if (stopping.load()) break;
                    continue;
                }
                if (reclaimWaiters > 0) continue;
                job = std::move(writeQueue.front());
                writeQueue.pop_front();
                writeWorkerBusy = true;
            }
            try {
                if (job.isImage) {
                    ExportImage(job);
                } else if (!abortExport.load(std::memory_order_acquire)) {
                    ExportCheckpoint(job);
                } else {
                    writesSkipped.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (const std::exception &e) {
                if (!job.isImage) {
                    if (job.exportState) job.exportState->failed.store(true, std::memory_order_release);
                    commitsFailed.fetch_add(1, std::memory_order_relaxed);
                }
                std::fprintf(stderr, "[Prefix SSD] Qwen4 export error (len=%d): %s\n", job.length, e.what());
            }
            // Ensure GPU leases are released before marking idle.
            job.targetLeases.clear();
            job.mtpLeases.clear();
            job.commonSnap.reset();
            {
                std::lock_guard<std::mutex> lock(writeMutex);
                if (!job.isImage) pendingKeys.erase(job.key);
                writeWorkerBusy = false;
            }
            writeIdleCv.notify_all();
        }
    }

    void ExportImage(const WriteJob &job) {
        if (!imageStore || !job.imageData || job.imageData->empty()) return;
        const size_t bytes = job.imageData->size() * sizeof(float);
        auto writer = imageStore->BeginWrite(bytes + (size_t(1) << 20));
        auto chunks = writer.StoreBytes(bytes, [&](size_t off, char *out, size_t n) {
            std::memcpy(out, reinterpret_cast<const char *>(job.imageData->data()) + off, n);
        });
        Json state = Json::object{
            {"kind", "encoder"},
            {"length", 0},
            {"count", double(job.imageData->size())},
            {"chunks", chunks},
        };
        if (writer.Commit(job.imageKey, state, true)) {
            imageSaves.fetch_add(1, std::memory_order_relaxed);
            totalWrittenBytes.fetch_add(writer.WrittenBytes(), std::memory_order_relaxed);
            PrefixCacheInfo("[Vision] Image SSD cache saved (%zu bytes).\n", bytes);
        }
    }

    void CopyGpuPageToHost(int rankIdx, int device, const void *srcGpu, void *dstHost, size_t bytes) {
        Check(bytes <= kStagingBytes, "qwen4_ssd_page_exceeds_staging");
        FastllmCudaSetDevice(device);
        void *stream = copyStreams[rankIdx];
        Check(FastllmCudaCopyFromDeviceToPinnedHostAsync(exportPinned, srcGpu, bytes, stream),
              "qwen4_ssd_d2h_async_failed");
        FastllmCudaStreamSynchronize(stream);
        std::memcpy(dstHost, exportPinned, bytes);
    }

    // Batch multiple GPU pages from the same rank into exportPinned with a single stream sync.
    void CopyGpuPagesBatchToHost(int rankIdx, int device, const uint8_t *baseGpu,
                                 const int *pageIds, int count, size_t pageBytes, uint8_t *dstContig) {
        if (count <= 0 || pageBytes == 0) return;
        FastllmCudaSetDevice(device);
        void *stream = copyStreams[rankIdx];
        int done = 0;
        while (done < count) {
            const int batchMax = std::max(1, int(kStagingBytes / pageBytes));
            const int take = std::min(count - done, batchMax);
            for (int i = 0; i < take; ++i) {
                const uint8_t *src = baseGpu + size_t(pageIds[done + i]) * pageBytes;
                uint8_t *pinDst = static_cast<uint8_t *>(exportPinned) + size_t(i) * pageBytes;
                Check(FastllmCudaCopyFromDeviceToPinnedHostAsync(pinDst, src, pageBytes, stream),
                      "qwen4_ssd_d2h_batch_failed");
            }
            FastllmCudaStreamSynchronize(stream);
            std::memcpy(dstContig + size_t(done) * pageBytes, exportPinned, size_t(take) * pageBytes);
            done += take;
        }
    }

    // De-planar GPU INT8 indexer page [rowsPerPage*128 | rowsPerPage*4] -> canonical rowsPerPage x 132B.
    void DeplanarInt8AuxPage(const uint8_t *planar, int rowsPerPage, uint8_t *canonicalOut) const {
        const size_t quantBytes = size_t(rowsPerPage) * 128;
        for (int b = 0; b < rowsPerPage; ++b) {
            std::memcpy(canonicalOut + size_t(b) * 132, planar + size_t(b) * 128, 128);
            std::memcpy(canonicalOut + size_t(b) * 132 + 128, planar + quantBytes + size_t(b) * 4, 4);
        }
    }

    // Re-planar canonical rowsPerPage x 132B -> GPU INT8 indexer page [rowsPerPage*128 | rowsPerPage*4].
    void ReplanarInt8AuxPage(const uint8_t *canonical, int rowsPerPage, uint8_t *planarOut) const {
        const size_t quantBytes = size_t(rowsPerPage) * 128;
        for (int b = 0; b < rowsPerPage; ++b) {
            std::memcpy(planarOut + size_t(b) * 128, canonical + size_t(b) * 132, 128);
            std::memcpy(planarOut + quantBytes + size_t(b) * 4, canonical + size_t(b) * 132 + 128, 4);
        }
    }

    void TryAdoptParent(ExportState &st) {
        if (st.parentAdopted || st.issued > 0 || st.parentKey.empty() || st.parentLen <= 0) return;
        st.parentAdopted = true;
        try {
            const int pageLen = std::max(1, GetPageLen());
            auto reader = store->BeginRead();
            Json parent = reader.LoadManifest(st.parentKey, storeIdentity);
            if (!parent.is_object() || parent["length"].int_value() != st.parentLen ||
                parent["kv_dtype"].string_value() != DtypeName(model->kvCacheDataType) ||
                parent["layout"]["indexer_dtype"].string_value() != runtimeIndexerDtype ||
                !parent["kv"].is_array()) {
                return;
            }
            int qsaCovered = 0;
            int mtpCovered = 0;
            bool hasMtpBundles = false;
            for (const auto &b : parent["kv"].array_items()) {
                const std::string bKind = b["kind"].is_string() ? b["kind"].string_value() : "";
                const int bBegin = b["begin"].int_value();
                const int bTok = b["tokens"].int_value();
                if (bTok <= 0 || (bTok % pageLen) != 0) return;
                if (bKind == "mtp") {
                    if (bBegin != mtpCovered) return;
                    mtpCovered += bTok;
                    hasMtpBundles = true;
                } else {
                    if (bBegin != qsaCovered) return;
                    qsaCovered += bTok;
                }
            }
            if (qsaCovered != st.parentLen) return;
            if (hasMtpBundles) {
                const Json &sp = parent["speculative"];
                if (!sp.is_object() || sp["kind"].string_value() != "mtp" ||
                    sp["draft_identity"].string_value() != draftIdentity ||
                    mtpCovered > st.parentLen) {
                    return;
                }
            }
            st.kv = parent["kv"].array_items();
            st.issued = st.parentLen;
            st.mtpIssued = mtpCovered;
            PrefixCacheDebug("[Prefix SSD] Qwen4 adopted parent KV manifest: len=%d mtp_len=%d bundles=%zu.\n",
                             st.parentLen, st.mtpIssued, st.kv.size());
        } catch (const std::exception &) {
            // Parent not yet on SSD or evicted; export full KV range cleanly.
        }
    }

    void ExportCheckpoint(WriteJob &job) {
        const auto exportWaitStart = Clock::now();
        WaitForDecodeIdle(exportWaitStart);
        const auto tStart = Clock::now();
        auto checkAborted = [&]() -> bool {
            return abortExport.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire);
        };
        if (checkAborted()) {
            writesSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        Qwen4CudaDeviceGuard devGuard;
        auto &st = *job.exportState;
        if (st.failed.load(std::memory_order_acquire)) {
            st.issued = 0;
            st.mtpIssued = 0;
            st.kv.clear();
            st.parentAdopted = false;
            st.failed.store(false, std::memory_order_release);
        }
        if (!st.parentAdopted && st.issued == 0 && !st.parentKey.empty() && st.parentLen > 0 &&
            commitsInflight.load(std::memory_order_acquire) > 0) {
            const int waitParentMs = EnvInt("FASTLLM_PREFIX_PARENT_WAIT_MS", 5000);
            const auto parentDeadline = Clock::now() + std::chrono::milliseconds(waitParentMs);
            while (commitsInflight.load(std::memory_order_acquire) > 0 && Clock::now() < parentDeadline) {
                if (checkAborted()) {
                    writesSkipped.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                std::unique_lock<std::mutex> lock(writeMutex);
                writeIdleCv.wait_for(lock, std::chrono::milliseconds(25), [this]() {
                    return commitsInflight.load(std::memory_order_acquire) == 0 ||
                           abortExport.load(std::memory_order_acquire) ||
                           stopping.load(std::memory_order_acquire);
                });
            }
        }
        TryAdoptParent(st);

        const auto ranks = Ranks();
        const size_t rankCount = ranks.size();
        const bool isTp = (rankCount > 1);
        auto snapOf = [&](size_t r) -> const std::shared_ptr<PrefixSnapshot> & {
            return isTp ? job.commonSnap->ranks[r] : job.commonSnap;
        };
        const int pageLen = std::max(1, GetPageLen());
        const int globalKvHeads = model->num_key_value_heads;
        const int headDim = model->head_dim;
        const int ratio = std::max(1, model->indexerCompressRatio);
        const int rowsPerPage = pageLen / ratio;
        const bool int8Idx = (runtimeIndexerDtype == "int8_q128_f32");
        const size_t idxBlockBytes = int8Idx ? 132 :
            (runtimeIndexerDtype == "float16" ? size_t(model->indexerHeadDim) * 2 :
             (runtimeIndexerDtype == "float32" ? size_t(model->indexerHeadDim) * 4 : 0));
        const size_t kvElemBytes = (model->kvCacheDataType == DataType::FP8_E4M3) ? 1 :
            ((model->kvCacheDataType == DataType::FLOAT32) ? 4 : 2);
        const size_t headBytes = size_t(headDim) * kvElemBytes;

        const int startPage = st.issued / pageLen;
        const int endPage = job.length / pageLen;
        const bool useMtpDelta = DiskPrefixV5Enabled() && !job.mtpLeases.empty() && job.mtpKvTokens > 0 &&
                                 st.mtpIssued <= (job.mtpKvTokens / pageLen) * pageLen &&
                                 (st.mtpIssued % pageLen) == 0;
        // Release already-persisted parent KV & MTP pages immediately so they never pin VRAM.
        if (startPage > 0) {
            for (auto &l : job.targetLeases) l->ReleaseUpTo(size_t(startPage));
        }
        if (useMtpDelta && st.mtpIssued > 0) {
            const int mtpStartPage = st.mtpIssued / pageLen;
            for (auto &l : job.mtpLeases) l->ReleaseUpTo(size_t(mtpStartPage));
        }

        // For large deltas (>=32K tokens), wait for any prior async V5 commit to flush to disk
        // so two multi-GB V5 staging payloads never coexist in host RAM.
        const int deltaTokens = std::max(0, job.length - st.issued);
        if (deltaTokens >= 32768) {
            while (commitsInflight.load(std::memory_order_acquire) > 0) {
                if (checkAborted()) {
                    writesSkipped.fetch_add(1, std::memory_order_relaxed);
                    PrefixCacheInfo("[Prefix SSD] Qwen4 export yielded before start (len=%d).\n", job.length);
                    return;
                }
                std::unique_lock<std::mutex> lock(writeMutex);
                writeIdleCv.wait_for(lock, std::chrono::milliseconds(50), [this]() {
                    return commitsInflight.load(std::memory_order_acquire) == 0 ||
                           abortExport.load(std::memory_order_acquire) ||
                           stopping.load(std::memory_order_acquire);
                });
            }
        }
        if (checkAborted()) {
            writesSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // Host RAM OOM guard: V5 stages all newly written bundles + state in RAM until Commit().
        // Skip cleanly if MemAvailable lacks the estimated staging bytes + 3 GiB safety headroom.
        {
            int qsaLayers = 0;
            for (int l = 0; l < model->block_cnt; ++l) {
                if (!model->IsLinearAttentionLayer(l)) ++qsaLayers;
            }
            const uint64_t estKvBytes = uint64_t(deltaTokens) * uint64_t(qsaLayers) *
                (2ULL * uint64_t(globalKvHeads) * headBytes + uint64_t(idxBlockBytes) / uint64_t(ratio));
            const int mtpDeltaTokens = (!job.mtpLeases.empty() && job.mtpKvTokens > 0)
                ? (useMtpDelta ? std::max(0, job.mtpKvTokens - st.mtpIssued) : job.mtpKvTokens)
                : 0;
            const uint64_t estMtpBytes = uint64_t(mtpDeltaTokens) *
                (2ULL * uint64_t(globalKvHeads) * headBytes + uint64_t(idxBlockBytes) / uint64_t(ratio));
            const uint64_t estTotal = estKvBytes + estMtpBytes + (uint64_t(256) << 20);
            const uint64_t reserveBytes = uint64_t(3) << 30;
            const uint64_t avail = ReadMemAvailableBytes();
            if (avail > 0 && avail < estTotal + reserveBytes) {
                writesSkipped.fetch_add(1, std::memory_order_relaxed);
                PrefixCacheInfo("[Prefix SSD] Qwen4 export skipped (low host RAM: len=%d need=%.2f GiB avail=%.2f GiB).\n",
                                job.length, estTotal / 1073741824.0, avail / 1073741824.0);
                return;
            }
        }

        // Index target leases by (layer, side).
        std::map<std::pair<int, int>, std::vector<std::shared_ptr<PageLease>>> leaseMap;
        for (const auto &l : job.targetLeases) {
            leaseMap[{l->layer, l->side}].push_back(l);
        }

        auto writer = store->BeginWrite();

        // 1. Export incremental target QSA KV + Indexer bundles [st.issued .. job.length).
        const int origIssued = st.issued;
        const int origMtpIssued = st.mtpIssued;
        const size_t origKvSize = st.kv.size();
        auto rollbackSt = [&]() {
            st.issued = origIssued;
            st.mtpIssued = origMtpIssued;
            st.kv.resize(origKvSize);
        };
        const int bundlePages = std::max(1, 2048 / pageLen);
        std::vector<uint8_t> tmpPage;
        for (int pBegin = startPage; pBegin < endPage; pBegin += bundlePages) {
            WaitForDecodeIdle(exportWaitStart);
            if (checkAborted()) {
                rollbackSt();
                writesSkipped.fetch_add(1, std::memory_order_relaxed);
                PrefixCacheInfo("[Prefix SSD] Qwen4 export yielded for foreground KV pressure (len=%d at=%d).\n",
                                job.length, pBegin * pageLen);
                return;
            }
            const int pCount = std::min(bundlePages, endPage - pBegin);
            const int tokBegin = pBegin * pageLen;
            const int tokCount = pCount * pageLen;
            std::vector<char> bundlePayload;
            Json::array segments;

            for (int layer = 0; layer < model->block_cnt; ++layer) {
                if (model->IsLinearAttentionLayer(layer)) continue;
                for (int side = 0; side < 2; ++side) {
                    const auto &ls = leaseMap[{layer, side}];
                    Check(!ls.empty(), "qwen4_ssd_missing_qsa_lease");
                    const size_t segOff = bundlePayload.size();
                    const size_t segBytes = size_t(tokCount) * globalKvHeads * headBytes;
                    bundlePayload.resize(segOff + segBytes, 0);
                    uint8_t *dstBase = reinterpret_cast<uint8_t *>(bundlePayload.data() + segOff);

                    // Track covered (kvHead, halfFlag) to skip replicated ranks cleanly.
                    std::set<std::pair<int, int>> covered;
                    for (const auto &lease : ls) {
                        const std::pair<int, int> keyCov{lease->kvHeadStart, lease->kvShardHalf};
                        if (!covered.insert(keyCov).second) continue;
                        const int tokOffInPage = (lease->kvShardHalf == 1) ? (pageLen / 2) : 0;
                        tmpPage.resize(size_t(pCount) * lease->physPageBytes);
                        CopyGpuPagesBatchToHost(lease->rank, lease->device,
                                                static_cast<const uint8_t *>(lease->pool->cudaData),
                                                lease->ids.data() + pBegin, pCount,
                                                lease->physPageBytes, tmpPage.data());
                        for (int pi = 0; pi < pCount; ++pi) {
                            const uint8_t *pageData = tmpPage.data() + size_t(pi) * lease->physPageBytes;
                            for (int tp = 0; tp < lease->physPageLen; ++tp) {
                                const int logTok = pi * pageLen + tokOffInPage + tp;
                                const size_t srcOff = size_t(tp) * lease->localKvHeads * headBytes;
                                const size_t dstOff = (size_t(logTok) * globalKvHeads + lease->kvHeadStart) * headBytes;
                                std::memcpy(dstBase + dstOff, pageData + srcOff,
                                            size_t(lease->localKvHeads) * headBytes);
                            }
                        }
                    }
                    segments.push_back(Json::object{
                        {"layer", layer}, {"side", side},
                        {"offset", double(segOff)}, {"bytes", double(segBytes)},
                    });

                    // Side 2: Indexer auxiliary pages (read once from first active K lease).
                    if (side == 0 && idxBlockBytes > 0 && ls.front()->hasAux) {
                        const auto &kLease = ls.front();
                        const size_t auxOff = bundlePayload.size();
                        const size_t auxBytes = size_t(pCount) * rowsPerPage * idxBlockBytes;
                        bundlePayload.resize(auxOff + auxBytes, 0);
                        uint8_t *auxDst = reinterpret_cast<uint8_t *>(bundlePayload.data() + auxOff);
                        tmpPage.resize(size_t(pCount) * kLease->auxPageBytes);
                        CopyGpuPagesBatchToHost(kLease->rank, kLease->device,
                                                static_cast<const uint8_t *>(kLease->pool->auxiliaryPages->cudaData),
                                                kLease->ids.data() + pBegin, pCount,
                                                kLease->auxPageBytes, tmpPage.data());
                        for (int pi = 0; pi < pCount; ++pi) {
                            const uint8_t *pageData = tmpPage.data() + size_t(pi) * kLease->auxPageBytes;
                            if (int8Idx) {
                                DeplanarInt8AuxPage(pageData, rowsPerPage,
                                                    auxDst + size_t(pi) * rowsPerPage * 132);
                            } else {
                                std::memcpy(auxDst + size_t(pi) * kLease->auxPageBytes,
                                            pageData, kLease->auxPageBytes);
                            }
                        }
                        segments.push_back(Json::object{
                            {"layer", layer}, {"side", 2},
                            {"offset", double(auxOff)}, {"bytes", double(auxBytes)},
                        });
                    }
                }
            }
            // Incrementally release copied GPU pages immediately so VRAM pressure drops continuously.
            for (auto &l : job.targetLeases) l->ReleaseUpTo(size_t(pBegin + pCount));

            auto chunks = writer.StoreBytes(bundlePayload.size(), [&](size_t off, char *out, size_t n) {
                std::memcpy(out, bundlePayload.data() + off, n);
            });
            st.kv.push_back(Json::object{
                {"begin", tokBegin},
                {"tokens", tokCount},
                {"bytes", double(bundlePayload.size())},
                {"segments", segments},
                {"chunks", chunks},
            });
            st.issued = tokBegin + tokCount;
        }
        // Release target GPU page leases immediately once all bundles are staged.
        job.targetLeases.clear();

        // 2. Pack fixed state (30 GDN layers + PLE convHistory) into linearPacked.
        std::vector<char> linearPacked;
        Json::array linearMeta;
        const int globalKd = model->num_k_heads * model->head_k_dim;
        const int globalVd = model->num_v_heads * model->head_v_dim;
        const int globalConvCh = 2 * globalKd + globalVd;
        const int convK = model->linearConvKernel;

        for (int layer = 0; layer < model->block_cnt; ++layer) {
            if (!model->IsLinearAttentionLayer(layer)) continue;
            const auto &r0First = snapOf(0)->layers[layer].first;
            const auto &r0Second = snapOf(0)->layers[layer].second;
            Check(r0First.dataType == DataType::FLOAT32 && r0Second.dataType == DataType::FLOAT32,
                  "qwen4_ssd_gdn_dtype");
            const bool convTransposed = r0First.isLinearAttentionTransposed;
            const bool recTransposed = r0Second.isLinearAttentionTransposed;

            // Global conv: [1, globalConvCh, convK] FP32.
            const size_t convOff = linearPacked.size();
            const size_t convBytes = size_t(globalConvCh) * convK * sizeof(float);
            linearPacked.resize(convOff + convBytes, 0);
            float *dstConv = reinterpret_cast<float *>(linearPacked.data() + convOff);
            for (size_t r = 0; r < rankCount; ++r) {
                const Data &src = snapOf(r)->layers[layer].first;
                Check(src.dataDevice == DataDevice::CPU && src.cpuData != nullptr, "qwen4_ssd_gdn_conv_cpu");
                const int qStart = globalKd * int(r) / int(rankCount);
                const int qLen = globalKd * int(r + 1) / int(rankCount) - qStart;
                const int kStart = globalKd + qStart;
                const int kLen = qLen;
                const int vStart = 2 * globalKd + globalVd * int(r) / int(rankCount);
                const int vLen = globalVd * int(r + 1) / int(rankCount) - (globalVd * int(r) / int(rankCount));
                const int localCh = qLen + kLen + vLen;
                Check(src.Count(0) == uint64_t(localCh) * convK, "qwen4_ssd_gdn_conv_size");
                const float *sPtr = reinterpret_cast<const float *>(src.cpuData);
                if (src.dims.size() == 3 && src.dims[1] == convK && src.dims[2] == localCh) {
                    // [1, K, localCh] -> transpose to canonical [globalCh, K]
                    for (int t = 0; t < convK; ++t) {
                        for (int i = 0; i < qLen; ++i) dstConv[size_t(qStart + i) * convK + t] = sPtr[size_t(t) * localCh + i];
                        for (int i = 0; i < kLen; ++i) dstConv[size_t(kStart + i) * convK + t] = sPtr[size_t(t) * localCh + qLen + i];
                        for (int i = 0; i < vLen; ++i) dstConv[size_t(vStart + i) * convK + t] = sPtr[size_t(t) * localCh + qLen + kLen + i];
                    }
                } else {
                    // Standard [1, localCh, K]
                    std::memcpy(dstConv + size_t(qStart) * convK, sPtr, size_t(qLen) * convK * sizeof(float));
                    std::memcpy(dstConv + size_t(kStart) * convK, sPtr + size_t(qLen) * convK, size_t(kLen) * convK * sizeof(float));
                    std::memcpy(dstConv + size_t(vStart) * convK, sPtr + size_t(qLen + kLen) * convK, size_t(vLen) * convK * sizeof(float));
                }
            }

            // Global recurrent: [1, num_v_heads, head_k_dim, head_v_dim] FP32.
            const size_t recOff = linearPacked.size();
            const size_t recHeadElems = size_t(model->head_k_dim) * model->head_v_dim;
            const size_t recBytes = size_t(model->num_v_heads) * recHeadElems * sizeof(float);
            linearPacked.resize(recOff + recBytes, 0);
            float *dstRec = reinterpret_cast<float *>(linearPacked.data() + recOff);
            for (size_t r = 0; r < rankCount; ++r) {
                const Data &src = snapOf(r)->layers[layer].second;
                Check(src.dataDevice == DataDevice::CPU && src.cpuData != nullptr, "qwen4_ssd_gdn_rec_cpu");
                const int vhStart = model->num_v_heads * int(r) / int(rankCount);
                const int vhLen = model->num_v_heads * int(r + 1) / int(rankCount) - vhStart;
                Check(src.Count(0) == uint64_t(vhLen) * recHeadElems, "qwen4_ssd_gdn_rec_size");
                std::memcpy(dstRec + size_t(vhStart) * recHeadElems, src.cpuData,
                            size_t(vhLen) * recHeadElems * sizeof(float));
            }

            linearMeta.push_back(Json::object{
                {"layer", layer},
                {"conv_offset", double(convOff)}, {"conv_bytes", double(convBytes)},
                {"conv_transposed", convTransposed},
                {"rec_offset", double(recOff)}, {"rec_bytes", double(recBytes)},
                {"rec_transposed", recTransposed},
            });
        }

        // Pack PLE convHistory from rank 0 (D2H GPU pleConvHistoryTensors[0] when present!).
        const auto &r0State = snapOf(0)->state;
        const size_t pleOff = linearPacked.size();
        size_t pleBytes = 0;
        Json::array pleDimsJson;
        if (r0State.pleConvHistoryTensors[0] && r0State.pleConvHistoryTensors[0]->Count(0) > 0) {
            const Data &pleT = *r0State.pleConvHistoryTensors[0];
            pleBytes = pleT.GetBytes();
            for (int d : pleT.dims) pleDimsJson.push_back(d);
            linearPacked.resize(pleOff + pleBytes);
            if (pleT.dataDevice == DataDevice::CUDA && pleT.cudaData) {
                const int dev0 = !pleT.dataDeviceIds.empty() ? pleT.dataDeviceIds.front() : RankDevice(0, ranks[0]);
                CopyGpuPageToHost(0, dev0, pleT.cudaData, linearPacked.data() + pleOff, pleBytes);
            } else if (pleT.cpuData) {
                std::memcpy(linearPacked.data() + pleOff, pleT.cpuData, pleBytes);
            } else {
                Check(false, "qwen4_ssd_ple_null_data");
            }
        } else if (!r0State.convHistory.empty()) {
            pleBytes = r0State.convHistory.size() * sizeof(float);
            const int ch = model->hcCount * model->embed_dim;
            const int rows = ch > 0 ? int(r0State.convHistory.size()) / ch : 0;
            pleDimsJson.push_back(rows);
            pleDimsJson.push_back(ch);
            linearPacked.resize(pleOff + pleBytes);
            std::memcpy(linearPacked.data() + pleOff, r0State.convHistory.data(), pleBytes);
        }

        const size_t linearPackedBytes = linearPacked.size();
        auto linearChunks = writer.StoreBytes(linearPackedBytes, [&](size_t off, char *out, size_t n) {
            std::memcpy(out, linearPacked.data() + off, n);
        });
        std::vector<char>().swap(linearPacked);

        // 3. Pack speculative state (MTP or DFlash2).
        std::vector<char> specPacked;
        Json::object specObj{{"kind", "none"}};
        std::string specKind = "none";

        if (!job.mtpLeases.empty() && job.mtpKvTokens > 0) {
            specKind = "mtp";
            const int kvTok = job.mtpKvTokens;
            const int mtpPages = (kvTok + pageLen - 1) / pageLen;
            const int lastPageLen = kvTok - (mtpPages - 1) * pageLen;

            // 3a. deferredTargetHidden from rank 0 (replicated across ranks).
            const auto &r0Mtp = snapOf(0)->state.mtpState;
            const size_t hidOff = specPacked.size();
            const size_t hidBytes = r0Mtp->deferredTargetHidden.GetBytes();
            specPacked.resize(hidOff + hidBytes);
            if (r0Mtp->deferredTargetHidden.dataDevice == DataDevice::CUDA &&
                r0Mtp->deferredTargetHidden.cudaData) {
                const int dev0 = !r0Mtp->deferredTargetHidden.dataDeviceIds.empty()
                    ? r0Mtp->deferredTargetHidden.dataDeviceIds.front() : RankDevice(0, ranks[0]);
                CopyGpuPageToHost(0, dev0, r0Mtp->deferredTargetHidden.cudaData,
                                  specPacked.data() + hidOff, hidBytes);
            } else {
                Check(r0Mtp->deferredTargetHidden.cpuData != nullptr, "qwen4_ssd_mtp_hid_null");
                std::memcpy(specPacked.data() + hidOff, r0Mtp->deferredTargetHidden.cpuData, hidBytes);
            }

            std::vector<std::shared_ptr<PageLease>> mtpSide[2];
            for (const auto &l : job.mtpLeases) mtpSide[l->side].push_back(l);

            if (useMtpDelta) {
                // V5 incremental MTP KV+Idx bundles appended into st.kv (immutable append-only chain),
                // keeping per-turn stateBlobs constant (~64 MiB) so V5 ping-pong slots never spill!
                const int fullMtpPages = kvTok / pageLen;
                const int fullMtpTokens = fullMtpPages * pageLen;
                const int mtpStartPage = st.mtpIssued / pageLen;
                const int mtpBundlePages = std::max(1, 2048 / pageLen);
                std::vector<uint8_t> deplanared(size_t(rowsPerPage) * std::max<size_t>(1, idxBlockBytes));

                for (int pBegin = mtpStartPage; pBegin < fullMtpPages; pBegin += mtpBundlePages) {
                    WaitForDecodeIdle(exportWaitStart);
                    if (checkAborted()) {
                        rollbackSt();
                        writesSkipped.fetch_add(1, std::memory_order_relaxed);
                        PrefixCacheInfo("[Prefix SSD] Qwen4 export yielded during incremental MTP KV copy (len=%d).\n", job.length);
                        return;
                    }
                    const int pCount = std::min(mtpBundlePages, fullMtpPages - pBegin);
                    const int tokBegin = pBegin * pageLen;
                    const int tokCount = pCount * pageLen;
                    std::vector<char> bundlePayload;
                    Json::array segments;

                    for (int side = 0; side < 2; ++side) {
                        const size_t segOff = bundlePayload.size();
                        const size_t segBytes = size_t(tokCount) * globalKvHeads * headBytes;
                        bundlePayload.resize(segOff + segBytes, 0);
                        uint8_t *dstBase = reinterpret_cast<uint8_t *>(bundlePayload.data() + segOff);
                        std::set<std::pair<int, int>> covered;
                        for (const auto &lease : mtpSide[side]) {
                            const std::pair<int, int> keyCov{lease->kvHeadStart, lease->kvShardHalf};
                            if (!covered.insert(keyCov).second) continue;
                            const int tokOffInPage = (lease->kvShardHalf == 1) ? (pageLen / 2) : 0;
                            tmpPage.resize(size_t(pCount) * lease->physPageBytes);
                            CopyGpuPagesBatchToHost(lease->rank, lease->device,
                                                    static_cast<const uint8_t *>(lease->pool->cudaData),
                                                    lease->ids.data() + pBegin, pCount,
                                                    lease->physPageBytes, tmpPage.data());
                            for (int bi = 0; bi < pCount; ++bi) {
                                const uint8_t *pageData = tmpPage.data() + size_t(bi) * lease->physPageBytes;
                                for (int tp = 0; tp < lease->physPageLen; ++tp) {
                                    const int logTok = bi * pageLen + tokOffInPage + tp;
                                    const size_t srcOff = size_t(tp) * lease->localKvHeads * headBytes;
                                    const size_t dstOff = (size_t(logTok) * globalKvHeads + lease->kvHeadStart) * headBytes;
                                    std::memcpy(dstBase + dstOff, pageData + srcOff,
                                                size_t(lease->localKvHeads) * headBytes);
                                }
                            }
                        }
                        segments.push_back(Json::object{
                            {"side", side}, {"offset", double(segOff)}, {"bytes", double(segBytes)},
                        });

                        if (side == 0 && idxBlockBytes > 0 && !mtpSide[0].empty() && mtpSide[0].front()->hasAux) {
                            const auto &kLease = mtpSide[0].front();
                            const size_t auxOff = bundlePayload.size();
                            const size_t auxBytes = size_t(pCount) * rowsPerPage * idxBlockBytes;
                            bundlePayload.resize(auxOff + auxBytes, 0);
                            uint8_t *auxDst = reinterpret_cast<uint8_t *>(bundlePayload.data() + auxOff);
                            tmpPage.resize(size_t(pCount) * kLease->auxPageBytes);
                            CopyGpuPagesBatchToHost(kLease->rank, kLease->device,
                                                    static_cast<const uint8_t *>(kLease->pool->auxiliaryPages->cudaData),
                                                    kLease->ids.data() + pBegin, pCount,
                                                    kLease->auxPageBytes, tmpPage.data());
                            for (int bi = 0; bi < pCount; ++bi) {
                                const uint8_t *pageData = tmpPage.data() + size_t(bi) * kLease->auxPageBytes;
                                if (int8Idx) {
                                    DeplanarInt8AuxPage(pageData, rowsPerPage, auxDst + size_t(bi) * rowsPerPage * 132);
                                } else {
                                    std::memcpy(auxDst + size_t(bi) * kLease->auxPageBytes, pageData, kLease->auxPageBytes);
                                }
                            }
                            segments.push_back(Json::object{
                                {"side", 2}, {"offset", double(auxOff)}, {"bytes", double(auxBytes)},
                            });
                        }
                    }

                    for (auto &l : job.mtpLeases) l->ReleaseUpTo(size_t(pBegin + pCount));
                    auto chunks = writer.StoreBytes(bundlePayload.size(), [&](size_t off, char *out, size_t n) {
                        std::memcpy(out, bundlePayload.data() + off, n);
                    });
                    st.kv.push_back(Json::object{
                        {"kind", "mtp"},
                        {"begin", tokBegin},
                        {"tokens", tokCount},
                        {"bytes", double(bundlePayload.size())},
                        {"segments", segments},
                        {"chunks", chunks},
                    });
                    st.mtpIssued = tokBegin + tokCount;
                }

                // 3b. Partial final MTP page [fullMtpTokens .. kvTok) (<= pageLen-1 tokens, ~134 KiB).
                const int tailTokens = kvTok - fullMtpTokens;
                size_t tailKOff = 0, tailKBytes = 0, tailVOff = 0, tailVBytes = 0;
                size_t tailIdxOff = 0, tailIdxBytes = 0;
                if (tailTokens > 0) {
                    for (int side = 0; side < 2; ++side) {
                        const size_t segOff = specPacked.size();
                        const size_t segBytes = size_t(tailTokens) * globalKvHeads * headBytes;
                        specPacked.resize(segOff + segBytes, 0);
                        uint8_t *dstBase = reinterpret_cast<uint8_t *>(specPacked.data() + segOff);
                        std::set<std::pair<int, int>> covered;
                        for (const auto &lease : mtpSide[side]) {
                            const std::pair<int, int> keyCov{lease->kvHeadStart, lease->kvShardHalf};
                            if (!covered.insert(keyCov).second) continue;
                            const int tokOffInPage = (lease->kvShardHalf == 1) ? (pageLen / 2) : 0;
                            tmpPage.resize(lease->physPageBytes);
                            CopyGpuPagesBatchToHost(lease->rank, lease->device,
                                                    static_cast<const uint8_t *>(lease->pool->cudaData),
                                                    lease->ids.data() + fullMtpPages, 1,
                                                    lease->physPageBytes, tmpPage.data());
                            for (int tp = 0; tp < lease->physPageLen; ++tp) {
                                const int inPage = tokOffInPage + tp;
                                if (inPage >= tailTokens) break;
                                const size_t srcOff = size_t(tp) * lease->localKvHeads * headBytes;
                                const size_t dstOff = (size_t(inPage) * globalKvHeads + lease->kvHeadStart) * headBytes;
                                std::memcpy(dstBase + dstOff, tmpPage.data() + srcOff,
                                            size_t(lease->localKvHeads) * headBytes);
                            }
                        }
                        if (side == 0) { tailKOff = segOff; tailKBytes = segBytes; }
                        else { tailVOff = segOff; tailVBytes = segBytes; }

                        const int tailIdxBlocks = tailTokens / ratio;
                        if (side == 0 && tailIdxBlocks > 0 && idxBlockBytes > 0 &&
                            !mtpSide[0].empty() && mtpSide[0].front()->hasAux) {
                            const auto &kLease = mtpSide[0].front();
                            tailIdxOff = specPacked.size();
                            tailIdxBytes = size_t(tailIdxBlocks) * idxBlockBytes;
                            specPacked.resize(tailIdxOff + tailIdxBytes, 0);
                            tmpPage.resize(kLease->auxPageBytes);
                            CopyGpuPagesBatchToHost(kLease->rank, kLease->device,
                                                    static_cast<const uint8_t *>(kLease->pool->auxiliaryPages->cudaData),
                                                    kLease->ids.data() + fullMtpPages, 1,
                                                    kLease->auxPageBytes, tmpPage.data());
                            if (int8Idx) {
                                DeplanarInt8AuxPage(tmpPage.data(), rowsPerPage, deplanared.data());
                                std::memcpy(specPacked.data() + tailIdxOff, deplanared.data(),
                                            size_t(tailIdxBlocks) * 132);
                            } else {
                                std::memcpy(specPacked.data() + tailIdxOff, tmpPage.data(), tailIdxBytes);
                            }
                        }
                    }
                }
                job.mtpLeases.clear();

                // 3c. MTP QSA tail keys & positions ((kvTok % ratio) rows, always 3 for pageLen%4==0).
                const int mtpTailRows = kvTok % ratio;
                size_t tailKeyOff = 0, tailKeyBytes = 0, tailPosOff = 0, tailPosBytes = 0;
                Json::array tailPosDimsJson;
                if (mtpTailRows > 0) {
                    const auto &att = r0Mtp->attentionState;
                    auto itTk = att.indexerTailKeyTensors.find(model->block_cnt);
                    auto itTp = att.indexerTailPositionTensors.find(model->block_cnt);
                    Check(itTk != att.indexerTailKeyTensors.end() && itTk->second &&
                          itTp != att.indexerTailPositionTensors.end() && itTp->second,
                          "qwen4_ssd_mtp_tail_missing");
                    auto dumpSmallTensor = [&](const Data &t, size_t &outOff, size_t &outBytes) {
                        outOff = specPacked.size();
                        outBytes = t.GetBytes();
                        specPacked.resize(outOff + outBytes);
                        if (t.dataDevice == DataDevice::CUDA && t.cudaData) {
                            const int dev0 = !t.dataDeviceIds.empty() ? t.dataDeviceIds.front() : RankDevice(0, ranks[0]);
                            CopyGpuPageToHost(0, dev0, t.cudaData, specPacked.data() + outOff, outBytes);
                        } else {
                            Check(t.cpuData != nullptr, "qwen4_ssd_mtp_tail_cpu_null");
                            std::memcpy(specPacked.data() + outOff, t.cpuData, outBytes);
                        }
                    };
                    dumpSmallTensor(*itTk->second, tailKeyOff, tailKeyBytes);
                    dumpSmallTensor(*itTp->second, tailPosOff, tailPosBytes);
                    for (int d : itTp->second->dims) tailPosDimsJson.push_back(d);
                }

                specObj = Json::object{
                    {"kind", "mtp"},
                    {"format", "delta_v2"},
                    {"tokens", job.length},
                    {"kv_tokens", kvTok},
                    {"kv_bundle_tokens", fullMtpTokens},
                    {"draft_identity", draftIdentity},
                    {"deferred_position", r0Mtp->deferredPosition},
                    {"hidden_offset", double(hidOff)}, {"hidden_bytes", double(hidBytes)},
                    {"tail_begin", fullMtpTokens},
                    {"tail_tokens", tailTokens},
                    {"tail_k_offset", double(tailKOff)}, {"tail_k_bytes", double(tailKBytes)},
                    {"tail_v_offset", double(tailVOff)}, {"tail_v_bytes", double(tailVBytes)},
                    {"tail_idx_offset", double(tailIdxOff)}, {"tail_idx_bytes", double(tailIdxBytes)},
                    {"tail_rows", mtpTailRows},
                    {"tail_key_offset", double(tailKeyOff)}, {"tail_key_bytes", double(tailKeyBytes)},
                    {"tail_pos_offset", double(tailPosOff)}, {"tail_pos_bytes", double(tailPosBytes)},
                    {"tail_pos_dims", tailPosDimsJson},
                };
            } else {
                // Legacy flat MTP KV export (for V4 store compatibility).
                size_t mtpKOff = 0, mtpKBytes = 0, mtpVOff = 0, mtpVBytes = 0;
                size_t mtpIdxOff = 0, mtpIdxBytes = 0;

                for (int side = 0; side < 2; ++side) {
                    const size_t segOff = specPacked.size();
                    const size_t segBytes = size_t(kvTok) * globalKvHeads * headBytes;
                    specPacked.resize(segOff + segBytes, 0);
                    uint8_t *dstBase = reinterpret_cast<uint8_t *>(specPacked.data() + segOff);
                    std::set<std::pair<int, int>> covered;
                    for (const auto &lease : mtpSide[side]) {
                        const std::pair<int, int> keyCov{lease->kvHeadStart, lease->kvShardHalf};
                        if (!covered.insert(keyCov).second) continue;
                        const int tokOffInPage = (lease->kvShardHalf == 1) ? (pageLen / 2) : 0;
                        const int batchPages = 64;
                        for (int pStart = 0; pStart < mtpPages; pStart += batchPages) {
                            WaitForDecodeIdle(exportWaitStart);
                            if (checkAborted()) {
                                rollbackSt();
                                writesSkipped.fetch_add(1, std::memory_order_relaxed);
                                PrefixCacheInfo("[Prefix SSD] Qwen4 export yielded during MTP KV copy (len=%d).\n", job.length);
                                return;
                            }
                            const int take = std::min(batchPages, mtpPages - pStart);
                            tmpPage.resize(size_t(take) * lease->physPageBytes);
                            CopyGpuPagesBatchToHost(lease->rank, lease->device,
                                                    static_cast<const uint8_t *>(lease->pool->cudaData),
                                                    lease->ids.data() + pStart, take,
                                                    lease->physPageBytes, tmpPage.data());
                            for (int bi = 0; bi < take; ++bi) {
                                const int pi = pStart + bi;
                                const uint8_t *pageData = tmpPage.data() + size_t(bi) * lease->physPageBytes;
                                const int validPageTok = (pi + 1 == mtpPages) ? lastPageLen : pageLen;
                                for (int tp = 0; tp < lease->physPageLen; ++tp) {
                                    const int inPage = tokOffInPage + tp;
                                    if (inPage >= validPageTok) break;
                                    const int logTok = pi * pageLen + inPage;
                                    const size_t srcOff = size_t(tp) * lease->localKvHeads * headBytes;
                                    const size_t dstOff = (size_t(logTok) * globalKvHeads + lease->kvHeadStart) * headBytes;
                                    std::memcpy(dstBase + dstOff, pageData + srcOff,
                                                size_t(lease->localKvHeads) * headBytes);
                                }
                            }
                        }
                    }
                    if (side == 0) { mtpKOff = segOff; mtpKBytes = segBytes; }
                    else { mtpVOff = segOff; mtpVBytes = segBytes; }

                    // 3c. MTP Indexer completed blocks (kvTok / ratio).
                    if (side == 0 && idxBlockBytes > 0 && !mtpSide[0].empty() && mtpSide[0].front()->hasAux) {
                        const auto &kLease = mtpSide[0].front();
                        const int totalBlocks = kvTok / ratio;
                        mtpIdxOff = specPacked.size();
                        mtpIdxBytes = size_t(totalBlocks) * idxBlockBytes;
                        specPacked.resize(mtpIdxOff + mtpIdxBytes, 0);
                        uint8_t *auxDst = reinterpret_cast<uint8_t *>(specPacked.data() + mtpIdxOff);
                        std::vector<uint8_t> deplanared(size_t(rowsPerPage) * idxBlockBytes);
                        int writtenBlocks = 0;
                        const int batchPages = 64;
                        for (int pStart = 0; pStart < mtpPages && writtenBlocks < totalBlocks; pStart += batchPages) {
                            WaitForDecodeIdle(exportWaitStart);
                            if (checkAborted()) {
                                rollbackSt();
                                writesSkipped.fetch_add(1, std::memory_order_relaxed);
                                PrefixCacheInfo("[Prefix SSD] Qwen4 export yielded during MTP idx copy (len=%d).\n", job.length);
                                return;
                            }
                            const int take = std::min(batchPages, mtpPages - pStart);
                            tmpPage.resize(size_t(take) * kLease->auxPageBytes);
                            CopyGpuPagesBatchToHost(kLease->rank, kLease->device,
                                                    static_cast<const uint8_t *>(kLease->pool->auxiliaryPages->cudaData),
                                                    kLease->ids.data() + pStart, take,
                                                    kLease->auxPageBytes, tmpPage.data());
                            for (int bi = 0; bi < take && writtenBlocks < totalBlocks; ++bi) {
                                const uint8_t *pageData = tmpPage.data() + size_t(bi) * kLease->auxPageBytes;
                                const int takeBlocks = std::min(rowsPerPage, totalBlocks - writtenBlocks);
                                if (int8Idx) {
                                    DeplanarInt8AuxPage(pageData, rowsPerPage, deplanared.data());
                                    std::memcpy(auxDst + size_t(writtenBlocks) * 132, deplanared.data(),
                                                size_t(takeBlocks) * 132);
                                } else {
                                    std::memcpy(auxDst + size_t(writtenBlocks) * idxBlockBytes, pageData,
                                                size_t(takeBlocks) * idxBlockBytes);
                                }
                                writtenBlocks += takeBlocks;
                            }
                        }
                    }
                }
                job.mtpLeases.clear();

                // 3d. MTP QSA tail keys & positions ((kvTok % ratio) rows, always 3 for pageLen%4==0).
                const int mtpTailRows = kvTok % ratio;
                size_t tailKeyOff = 0, tailKeyBytes = 0, tailPosOff = 0, tailPosBytes = 0;
                Json::array tailPosDimsJson;
                if (mtpTailRows > 0) {
                    const auto &att = r0Mtp->attentionState;
                    auto itTk = att.indexerTailKeyTensors.find(model->block_cnt);
                    auto itTp = att.indexerTailPositionTensors.find(model->block_cnt);
                    Check(itTk != att.indexerTailKeyTensors.end() && itTk->second &&
                          itTp != att.indexerTailPositionTensors.end() && itTp->second,
                          "qwen4_ssd_mtp_tail_missing");
                    auto dumpSmallTensor = [&](const Data &t, size_t &outOff, size_t &outBytes) {
                        outOff = specPacked.size();
                        outBytes = t.GetBytes();
                        specPacked.resize(outOff + outBytes);
                        if (t.dataDevice == DataDevice::CUDA && t.cudaData) {
                            const int dev0 = !t.dataDeviceIds.empty() ? t.dataDeviceIds.front() : RankDevice(0, ranks[0]);
                            CopyGpuPageToHost(0, dev0, t.cudaData, specPacked.data() + outOff, outBytes);
                        } else {
                            Check(t.cpuData != nullptr, "qwen4_ssd_mtp_tail_cpu_null");
                            std::memcpy(specPacked.data() + outOff, t.cpuData, outBytes);
                        }
                    };
                    dumpSmallTensor(*itTk->second, tailKeyOff, tailKeyBytes);
                    dumpSmallTensor(*itTp->second, tailPosOff, tailPosBytes);
                    for (int d : itTp->second->dims) tailPosDimsJson.push_back(d);
                }

                specObj = Json::object{
                    {"kind", "mtp"},
                    {"tokens", job.length}, // V4 SelfCheckFunctional requires tokens == length
                    {"kv_tokens", kvTok},
                    {"draft_identity", draftIdentity},
                    {"deferred_position", r0Mtp->deferredPosition},
                    {"hidden_offset", double(hidOff)}, {"hidden_bytes", double(hidBytes)},
                    {"k_offset", double(mtpKOff)}, {"k_bytes", double(mtpKBytes)},
                    {"v_offset", double(mtpVOff)}, {"v_bytes", double(mtpVBytes)},
                    {"idx_offset", double(mtpIdxOff)}, {"idx_bytes", double(mtpIdxBytes)},
                    {"tail_rows", mtpTailRows},
                    {"tail_key_offset", double(tailKeyOff)}, {"tail_key_bytes", double(tailKeyBytes)},
                    {"tail_pos_offset", double(tailPosOff)}, {"tail_pos_bytes", double(tailPosBytes)},
                    {"tail_pos_dims", tailPosDimsJson},
                };
            }
        } else if (snapOf(0)->state.mtpState && snapOf(0)->state.mtpState->dflashSession) {
            const auto &draft = snapOf(0)->state.mtpState->dflashSession->proposal;
            if (draft.committedTokens == job.length && !draft.draftKeyValues.empty()) {
                specKind = "dflash2";
                const auto &kv0 = draft.draftKeyValues.front().first;
                const int dLayers = int(draft.draftKeyValues.size());
                const int dKvHeads = kv0.dims[0];
                const int dSavedTok = kv0.dims[1];
                const int dHeadDim = kv0.dims[2];
                const DataType dType = kv0.dataType;
                Json::array layerMeta;
                for (int l = 0; l < dLayers; ++l) {
                    const Data *pair[2] = {&draft.draftKeyValues[l].first, &draft.draftKeyValues[l].second};
                    size_t offs[2] = {0, 0}, szs[2] = {0, 0};
                    for (int s = 0; s < 2; ++s) {
                        offs[s] = specPacked.size();
                        szs[s] = pair[s]->GetBytes();
                        specPacked.resize(offs[s] + szs[s]);
                        if (pair[s]->dataDevice == DataDevice::CUDA && pair[s]->cudaData) {
                            const int dev0 = !pair[s]->dataDeviceIds.empty() ? pair[s]->dataDeviceIds.front() : RankDevice(0, ranks[0]);
                            FastllmCudaSetDevice(dev0);
                            FastllmCudaCopyFromDeviceToHost(specPacked.data() + offs[s], pair[s]->cudaData, szs[s]);
                        } else {
                            Check(pair[s]->cpuData != nullptr, "qwen4_ssd_dflash_null");
                            std::memcpy(specPacked.data() + offs[s], pair[s]->cpuData, szs[s]);
                        }
                    }
                    layerMeta.push_back(Json::object{
                        {"k_offset", double(offs[0])}, {"k_bytes", double(szs[0])},
                        {"v_offset", double(offs[1])}, {"v_bytes", double(szs[1])},
                    });
                }
                specObj = Json::object{
                    {"kind", "dflash2"},
                    {"tokens", job.length},
                    {"draft_identity", draftIdentity},
                    {"committed_tokens", draft.committedTokens},
                    {"saved_tokens", dSavedTok},
                    {"layers", dLayers},
                    {"kv_heads", dKvHeads},
                    {"head_dim", dHeadDim},
                    {"dtype", DtypeName(dType)},
                    {"kv_layers", layerMeta},
                };
            }
        }

        const size_t specPackedBytes = specPacked.size();
        Json::array specChunks;
        if (specPackedBytes > 0) {
            specChunks = writer.StoreBytes(specPackedBytes, [&](size_t off, char *out, size_t n) {
                std::memcpy(out, specPacked.data() + off, n);
            });
        }
        std::vector<char>().swap(specPacked);
        if (checkAborted()) {
            rollbackSt();
            writesSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // 4. Qwen4 extra state metadata (PLE + MM).
        Json::array imgsJson;
        for (const auto &img : job.images) {
            if (img.first >= job.length) continue;
            Json::array h;
            for (int k = 0; k < 8; ++k) h.push_back(img.second[k]);
            imgsJson.push_back(Json::object{{"pos", img.first}, {"hash", h}});
        }
        Json::object qwen4State{
            {"ple_offset", double(pleOff)},
            {"ple_bytes", double(pleBytes)},
            {"ple_dims", pleDimsJson},
            {"previous_token1", r0State.previousToken1},
            {"previous_token2", r0State.previousToken2},
            {"has_multimodal_input", r0State.hasMultimodalInput},
            {"mm_decode_scalar_ready", r0State.scalarMediaDecode},
            {"scalar_media_decode", r0State.scalarMediaDecode},
            {"mrope_position_delta", double(r0State.mropePositionDelta)},
            {"media_end", r0State.mediaEnd},
            {"prefix_images", imgsJson},
        };

        const auto pageIdentities = ComputePageIdentities(job.tokens, job.length, pageLen, job.images);
        Json::object commitState{
            {"kind", "prefix"},
            {"length", job.length},
            {"family_identity", family},
            {"kv_dtype", DtypeName(model->kvCacheDataType)},
            {"provenance", job.provenance},
            {"prefix", job.prefixDigest},
            {"layout", BuildRuntimeLayout(specKind)},
            {"kv", st.kv},
            {"linear", linearMeta},
            {"linear_bytes", double(linearPackedBytes)},
            {"linear_chunks", linearChunks},
            {"qwen4_state", qwen4State},
            {"speculative", specObj},
            {"speculative_bytes", double(specPackedBytes)},
            {"speculative_chunks", specChunks},
            {"page_identity", pageIdentities},
        };
        if (DiskPrefixV5Enabled()) {
            commitState["v5_prompt_end"] = job.promptEnd;
        }

        commitsSubmitted.fetch_add(1, std::memory_order_relaxed);
        commitsInflight.fetch_add(1, std::memory_order_acq_rel);
        std::weak_ptr<ExportState> weakState(job.exportState);
        const uint64_t writtenNow = writer.WrittenBytes();
        const int savedLen = job.length;
        const bool ok = writer.CommitTracked(job.key, Json(commitState), true,
            [this, weakState, writtenNow, savedLen](bool durable) {
                if (durable) {
                    commitsDurable.fetch_add(1, std::memory_order_relaxed);
                    totalWrittenBytes.fetch_add(writtenNow, std::memory_order_relaxed);
                } else {
                    commitsFailed.fetch_add(1, std::memory_order_relaxed);
                    if (auto locked = weakState.lock()) {
                        locked->failed.store(true, std::memory_order_release);
                    }
                }
                commitsInflight.fetch_sub(1, std::memory_order_acq_rel);
                writeIdleCv.notify_all();
                PrefixCacheDebug("[Prefix SSD] Qwen4 commit %s: tokens=%d written=%.2f MiB.\n",
                                 durable ? "durable" : "failed", savedLen, writtenNow / 1048576.0);
            });
        if (!ok) {
            commitsInflight.fetch_sub(1, std::memory_order_acq_rel);
            commitsFailed.fetch_add(1, std::memory_order_relaxed);
            st.failed.store(true, std::memory_order_release);
            writeIdleCv.notify_all();
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
            PrefixCacheInfo("[Prefix SSD] Qwen4 saved checkpoint: tokens=%d spec=%s written=%.2f MiB (%.1f ms).\n",
                            job.length, specKind.c_str(), writtenNow / 1048576.0, ms);
        }
    }

    // ---- Background Read Worker & Scheduler Prepare() ----
    void ReadLoop() {
        while (true) {
            ResponseContext *ctx = nullptr;
            std::shared_ptr<ReadTicket> ticket;
            {
                std::unique_lock<std::mutex> lock(readMutex);
                readCv.wait(lock, [this]() { return stopping.load() || !readQueue.empty(); });
                if (readQueue.empty()) {
                    if (stopping.load()) break;
                    continue;
                }
                ctx = readQueue.front().first;
                ticket = std::move(readQueue.front().second);
                readQueue.pop_front();
            }
            if (!ticket || ticket->cancelled.load(std::memory_order_acquire)) continue;
            ticket->state.store(int(ReadTicket::State::Reading), std::memory_order_release);
            const auto t0 = Clock::now();
            try {
                auto reader = std::make_shared<DiskPrefixCache::ReadSession>(store->BeginRead());
                const bool wantStream = DiskPrefixV5Enabled() && (Env("FASTLLM_PREFIX_V5_STREAM", "1") != "0");
                Json state;
                bool usedStream = false;
                if (wantStream && reader->OpenV5Stream(ticket->candidate.key, ticket->candidate.identity, state)) {
                    usedStream = true;
                } else {
                    auto progress = [ticket](uint64_t, uint64_t) -> bool {
                        return !ticket->cancelled.load(std::memory_order_acquire);
                    };
                    state = reader->Load(ticket->candidate.key, ticket->candidate.identity, true, progress);
                }
                if (ticket->cancelled.load(std::memory_order_acquire)) {
                    if (usedStream) reader->FinishV5Stream();
                    ticket->state.store(int(ReadTicket::State::Failed), std::memory_order_release);
                } else {
                    ticket->reader = std::move(reader);
                    ticket->loadedState = std::move(state);
                    ticket->streaming = usedStream;
                    ticket->readMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    ticket->state.store(int(ReadTicket::State::Ready), std::memory_order_release);
                }
            } catch (const std::exception &e) {
                ticket->error = e.what();
                ticket->state.store(int(ReadTicket::State::Failed), std::memory_order_release);
            }
            model->dictCV.notify_all();
        }
    }

    int CurrentL1PrefixLen(const ResponseContext *ctx) const {
        if (!ctx || ctx->allTokens.size() <= 1 || !Qwen4PrefixCacheEnabled()) return 0;
        const int maxLen = int(ctx->allTokens.size()) - 1;
        if (model->threadTpState && !model->threadTpState->ranks.empty()) {
            std::vector<Qwen4ExpModel *> models;
            for (const auto &r : model->threadTpState->ranks) models.push_back(r.get());
            auto snap = FindCommonPrefixSnapshot(models, ctx->allTokens, maxLen, ctx->prefixImages);
            return snap ? snap->cachedLen : 0;
        }
        std::lock_guard<std::mutex> guard(model->prefixCacheMutex);
        auto snap = model->FindPrefixSnapshotLocked(ctx->allTokens, maxLen, -1, ctx->prefixImages);
        return snap ? snap->cachedLen : 0;
    }

    bool CandidateCompatible(const DiskPrefixCache::Checkpoint &cp, const ResponseContext *ctx,
                             bool requireMtp, bool requireDFlash, int pageLen) const {
        if (cp.length <= 0 || (cp.length % pageLen) != 0) return false;
        if (cp.identity != storeIdentity) return false;
        if (cp.kvDtype != DtypeName(model->kvCacheDataType)) return false;
        if (requireMtp) {
            if (cp.provenance != "qwen4:mtp") return false;
        } else if (requireDFlash) {
            const std::string want = "qwen4:dflash2:" +
                draftIdentity.substr(0, std::min<size_t>(16, draftIdentity.size()));
            if (cp.provenance != want) return false;
        }
        (void)ctx;
        return true;
    }

    bool Pending(const ResponseContext *ctx) const {
        if (!ctx) return false;
        return ctx->prefixRestore.phase == PrefixCacheRestoreStatus::Reading;
    }

    void Prepare(ResponseContext *ctx) {
        if (!ctx || policy == "never" || ctx->allTokens.size() <= 1) return;
        const auto phase = ctx->prefixRestore.phase;
        if (phase == PrefixCacheRestoreStatus::Ready ||
            phase == PrefixCacheRestoreStatus::Adopted ||
            phase == PrefixCacheRestoreStatus::Miss ||
            phase == PrefixCacheRestoreStatus::Failed ||
            phase == PrefixCacheRestoreStatus::TimedOut) {
            return;
        }
        if (!Ensure()) {
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }
        if (!ctx->multimodalInput.empty() && ctx->prefixImages.empty()) {
            ctx->SetImagePrefixKeys(model->imageTokenId);
        }

        // Check if a background ReadTicket already exists for ctx.
        std::shared_ptr<ReadTicket> ticket;
        {
            std::lock_guard<std::mutex> lock(readMutex);
            auto it = readTickets.find(ctx);
            if (it != readTickets.end()) ticket = it->second;
        }

        if (ticket) {
            const auto st = ReadTicket::State(ticket->state.load(std::memory_order_acquire));
            if (st == ReadTicket::State::Queued || st == ReadTicket::State::Reading) {
                const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now() - ticket->startedAt).count();
                if (elapsedMs > restoreTimeoutMs) {
                    ticket->cancelled.store(true, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> lock(readMutex);
                        readTickets.erase(ctx);
                    }
                    restoreFailures.fetch_add(1, std::memory_order_relaxed);
                    ctx->prefixRestore.phase = PrefixCacheRestoreStatus::TimedOut;
                    ctx->prefixRestore.reason = "restore_timeout";
                    std::fprintf(stderr, "[Prefix SSD] Qwen4 restore timeout (%lld ms > %d ms), falling back.\n",
                                 (long long)elapsedMs, restoreTimeoutMs);
                }
                return;
            }
            if (st == ReadTicket::State::Failed) {
                const std::string err = ticket->error;
                const auto cp = ticket->candidate;
                {
                    std::lock_guard<std::mutex> lock(readMutex);
                    readTickets.erase(ctx);
                }
                if (DiskPrefixCache::ClassifyRestoreFailure(err) ==
                    DiskPrefixCache::RestoreFailureClass::STORED_REPRESENTATION) {
                    std::string retireErr;
                    store->RetireCorruptCheckpoint(cp.key, cp.identity, err, retireErr);
                }
                restoreFailures.fetch_add(1, std::memory_order_relaxed);
                ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Failed;
                ctx->prefixRestore.reason = err;
                std::fprintf(stderr, "[Prefix SSD] Qwen4 read failed (len=%d): %s\n", cp.length, err.c_str());
                return;
            }
            if (st == ReadTicket::State::Ready) {
                // Phase B: Only touch GPU pools when slot is admissible and model is idle.
                if (!model->CanAdmitResponseContext(ctx)) return;
                std::unique_lock<std::mutex> fwdLock(model->forwardLocker, std::try_to_lock);
                if (!fwdLock.owns_lock()) return;

                const auto tImp = Clock::now();
                std::string importErr;
                bool imported = false;
                try {
                    imported = Import(ctx, *ticket);
                } catch (const std::exception &e) {
                    importErr = e.what();
                    imported = false;
                }
                const uint64_t readBytesNow = ticket->reader ? ticket->reader->ReadBytesCount() : 0;
                {
                    std::lock_guard<std::mutex> lock(readMutex);
                    if (imported && ticket->reader) {
                        requestHolds[ctx] = ticket->reader;
                    }
                    readTickets.erase(ctx);
                }
                ticket->state.store(int(ReadTicket::State::Consumed), std::memory_order_release);

                if (imported) {
                    {
                        std::lock_guard<std::mutex> wLock(writeMutex);
                        restoredParents[ctx] = {ticket->candidate.key, ticket->candidate.length};
                    }
                    restoreHits.fetch_add(1, std::memory_order_relaxed);
                    const double impMs = std::chrono::duration<double, std::milli>(Clock::now() - tImp).count();
                    ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Ready;
                    ctx->prefixRestore.tier = PrefixCacheRestoreStatus::SSD;
                    ctx->prefixRestore.candidateTokens = ticket->candidate.length;
                    ctx->prefixRestore.cachedTokens = ticket->candidate.length;
                    ctx->prefixRestore.loadedBytes = readBytesNow;
                    ctx->prefixRestore.readMs = ticket->readMs;
                    ctx->prefixRestore.restoreMs = impMs;
                    ctx->prefixRestore.totalMs = ticket->readMs + impMs;
                    const double totalMs = ticket->readMs + impMs;
                    const double mib = readBytesNow / 1048576.0;
                    const double mibPerSec = (totalMs > 0.0) ? (mib / (totalMs / 1000.0)) : 0.0;
                    const double tokPerSec = (totalMs > 0.0) ? (double(ticket->candidate.length) / (totalMs / 1000.0)) : 0.0;
                    if (ticket->streaming) {
                        PrefixCacheInfo("[Prefix SSD] Qwen4 SSD prefix HIT (stream): tokens=%d open=%.1f ms stream_import=%.1f ms (%.2f MiB, %.1f MiB/s, %.0f tok/s).\n",
                                        ticket->candidate.length, ticket->readMs, impMs, mib, mibPerSec, tokPerSec);
                    } else {
                        PrefixCacheInfo("[Prefix SSD] Qwen4 SSD prefix HIT: tokens=%d read=%.1f ms import=%.1f ms (%.2f MiB, %.1f MiB/s, %.0f tok/s).\n",
                                        ticket->candidate.length, ticket->readMs, impMs, mib, mibPerSec, tokPerSec);
                    }
                } else {
                    if (!importErr.empty() && DiskPrefixCache::ClassifyRestoreFailure(importErr) ==
                        DiskPrefixCache::RestoreFailureClass::STORED_REPRESENTATION) {
                        std::string retireErr;
                        store->RetireCorruptCheckpoint(ticket->candidate.key, ticket->candidate.identity,
                                                       importErr, retireErr);
                    }
                    restoreFailures.fetch_add(1, std::memory_order_relaxed);
                    ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Failed;
                    ctx->prefixRestore.reason = importErr;
                    std::fprintf(stderr, "[Prefix SSD] Qwen4 import failed (len=%d): %s\n",
                                 ticket->candidate.length, importErr.empty() ? "unknown" : importErr.c_str());
                }
                return;
            }
            return;
        }

        // Phase A: First time seeing ctx -> check L1 vs SSD catalog.
        const int pageLen = std::max(1, GetPageLen());
        const int maxLen = int(ctx->allTokens.size()) - 1;
        if (maxLen < pageLen) {
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }
        const int l1Len = CurrentL1PrefixLen(ctx);
        std::vector<int> lengths;
        try {
            lengths = store->CheckpointLengths(family, maxLen, "prefix", true);
        } catch (const std::exception &) {
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }
        std::vector<std::pair<int, std::string>> wanted;
        for (int len : lengths) {
            if (len <= l1Len || (len % pageLen) != 0) continue;
            wanted.emplace_back(len, MakePrefixKey(ctx->allTokens, len, ctx->prefixImages));
        }
        if (wanted.empty()) {
            restoreMisses.fetch_add(1, std::memory_order_relaxed);
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }
        std::vector<DiskPrefixCache::Checkpoint> matches;
        try {
            matches = store->MatchPrefixes(family, wanted, "prefix", true);
        } catch (const std::exception &) {
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }

        const bool hasDFlash = model->dflash != nullptr ||
            (model->threadTpState && model->threadTpState->hasDFlash);
        const bool isMm = !ctx->multimodalInput.empty();
        const bool requireMtp = !hasDFlash && !isMm && Qwen4MtpDraftsPerStep() > 0 &&
            model->HasMtpWeights() && model->MtpSupportsGenerationConfig(ctx->generationConfig);
        const bool requireDFlash = hasDFlash && !isMm &&
            model->MtpSupportsGenerationConfig(ctx->generationConfig);

        const DiskPrefixCache::Checkpoint *best = nullptr;
        for (const auto &cp : matches) {
            if (cp.length <= l1Len) continue;
            if (!CandidateCompatible(cp, ctx, requireMtp, requireDFlash, pageLen)) continue;
            if (!best || cp.length > best->length) best = &cp;
        }
        if (!best) {
            restoreMisses.fetch_add(1, std::memory_order_relaxed);
            ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Miss;
            return;
        }

        auto newTicket = std::make_shared<ReadTicket>();
        newTicket->candidate = *best;
        newTicket->startedAt = Clock::now();
        {
            std::lock_guard<std::mutex> lock(readMutex);
            readTickets[ctx] = newTicket;
            readQueue.emplace_back(ctx, newTicket);
        }
        ctx->prefixRestore.phase = PrefixCacheRestoreStatus::Reading;
        ctx->prefixRestore.tier = PrefixCacheRestoreStatus::SSD;
        ctx->prefixRestore.candidateTokens = best->length;
        SetRequestStatusPhase(ctx->requestId, "cache_restore", "qwen4_ssd_restore_begin");
        readCv.notify_one();
    }

    bool AllocatePagesWithEviction(Qwen4ExpModel *rankModel, PagedCacheManager *pool,
                                   int pagesNeeded, std::vector<int> &outPages) {
        outPages.clear();
        if (pagesNeeded <= 0) return true;
        auto tryAlloc = [&]() -> bool {
            try {
                pool->ExtendPageIndices(outPages, pagesNeeded);
                return int(outPages.size()) == pagesNeeded;
            } catch (const std::length_error &) {
                outPages.clear();
                return false;
            }
        };
        if (tryAlloc()) return true;

        // Evict idle LRU snapshots (use_count == 1) across all ranks to make room.
        const auto ranks = Ranks();
        auto evictPass = [&]() -> bool {
            for (int attempt = 0; attempt < 64; ++attempt) {
                bool evictedAny = false;
                for (auto *r : ranks) {
                    std::lock_guard<std::mutex> pLock(r->prefixCacheMutex);
                    auto victim = r->prefixSnapshots.end();
                    for (auto it = r->prefixSnapshots.begin(); it != r->prefixSnapshots.end(); ++it) {
                        if (it->use_count() != 1) continue;
                        if (victim == r->prefixSnapshots.end() ||
                            std::tie((*it)->priority, (*it)->timestamp) <
                            std::tie((*victim)->priority, (*victim)->timestamp)) {
                            victim = it;
                        }
                    }
                    if (victim != r->prefixSnapshots.end()) {
                        r->prefixSnapshots.erase(victim);
                        evictedAny = true;
                    }
                }
                if (!evictedAny) break;
                if (tryAlloc()) return true;
            }
            return false;
        };
        if (evictPass()) return true;
        if (ReclaimWriteLeases()) {
            if (tryAlloc() || evictPass()) return true;
        }
        return false;
    }

    // ---- GPU Import (Caller holds model->forwardLocker) ----
    bool Import(ResponseContext *ctx, ReadTicket &ticket) {
        std::unique_lock<std::mutex> tpLock;
        if (model->threadTpState) {
            tpLock = std::unique_lock<std::mutex>(model->threadTpState->forwardMutex);
        }
        Qwen4CudaDeviceGuard devGuard;

        const Json &state = ticket.loadedState;
        auto *reader = ticket.reader.get();
        Check(reader != nullptr && state.is_object(), "qwen4_ssd_import_empty_state");
        struct StreamFinishGuard {
            DiskPrefixCache::ReadSession *r = nullptr;
            ~StreamFinishGuard() { if (r && r->IsV5Stream()) r->FinishV5Stream(); }
        } streamFinishGuard{reader};
        const int length = state["length"].int_value();
        const int pageLen = std::max(1, GetPageLen());
        Check(length > 0 && (length % pageLen) == 0 && length < int(ctx->allTokens.size()),
              "qwen4_ssd_import_length_mismatch");
        Check(state["kv_dtype"].string_value() == DtypeName(model->kvCacheDataType),
              "qwen4_ssd_import_kv_dtype_mismatch");
        Check(state["layout"]["indexer_dtype"].string_value() == runtimeIndexerDtype,
              "qwen4_ssd_import_indexer_dtype_mismatch");
        Check(state["layout"]["block_cnt"].int_value() == model->block_cnt,
              "qwen4_ssd_import_block_cnt_mismatch");

        // Verify page_identity chain matches ctx->allTokens + ctx->prefixImages!
        const Json &storedPageIds = state["page_identity"];
        if (storedPageIds.is_array() && !storedPageIds.array_items().empty()) {
            const auto expectedIds = ComputePageIdentities(ctx->allTokens, length, pageLen, ctx->prefixImages);
            Check(storedPageIds.array_items().size() == expectedIds.size(), "qwen4_ssd_page_id_count");
            for (size_t i = 0; i < expectedIds.size(); ++i) {
                Check(storedPageIds.array_items()[i].string_value() == expectedIds[i],
                      "qwen4_ssd_page_id_mismatch");
            }
        }

        const auto ranks = Ranks();
        const size_t rankCount = ranks.size();
        const int totalPages = length / pageLen;
        const int globalKvHeads = model->num_key_value_heads;
        const int headDim = model->head_dim;
        const int ratio = std::max(1, model->indexerCompressRatio);
        const int rowsPerPage = pageLen / ratio;
        const bool int8Idx = (runtimeIndexerDtype == "int8_q128_f32");
        const size_t idxBlockBytes = int8Idx ? 132 :
            (runtimeIndexerDtype == "float16" ? size_t(model->indexerHeadDim) * 2 :
             (runtimeIndexerDtype == "float32" ? size_t(model->indexerHeadDim) * 4 : 0));
        const size_t kvElemBytes = (model->kvCacheDataType == DataType::FP8_E4M3) ? 1 :
            ((model->kvCacheDataType == DataType::FLOAT32) ? 4 : 2);
        const size_t headBytes = size_t(headDim) * kvElemBytes;

        PageAllocGuard allocGuard;

        // Allocate target QSA pages on every active (rank, layer, side).
        struct TargetSlot {
            PagedCacheManager *pool = nullptr;
            int device = 0;
            int kvHeadStart = 0;
            int localKvHeads = 0;
            int kvShardHalf = -1;
            int physPageLen = 0;
            size_t physPageBytes = 0;
            size_t auxPageBytes = 0;
            std::vector<int> ids;
        };
        // indexed by [rank][layer][side]
        std::vector<std::vector<std::array<TargetSlot, 2>>> targetSlots(
            rankCount, std::vector<std::array<TargetSlot, 2>>(model->block_cnt));

        for (int layer = 0; layer < model->block_cnt; ++layer) {
            if (model->IsLinearAttentionLayer(layer)) continue;
            for (size_t r = 0; r < rankCount; ++r) {
                if (!ranks[r]->IsActiveFullAttentionLayer(layer)) continue;
                for (int side = 0; side < 2; ++side) {
                    auto &poolPtr = (side == 0) ? ranks[r]->servingCache->layers[layer].first
                                                : ranks[r]->servingCache->layers[layer].second;
                    Check(poolPtr != nullptr, "qwen4_ssd_import_null_pool");
                    auto &slot = targetSlots[r][layer][side];
                    slot.pool = poolPtr.get();
                    slot.device = RankDevice(r, ranks[r]);
                    ComputeKvHeadSpan(r, rankCount, layer, slot.pool, slot.kvHeadStart, slot.localKvHeads);
                    slot.kvShardHalf = slot.pool->kvShardHalf;
                    slot.physPageLen = slot.pool->dims[1];
                    slot.physPageBytes = size_t(slot.pool->dims[1]) * slot.pool->dims[2] *
                                         slot.pool->dims[3] * slot.pool->unitSize;
                    if (side == 0 && slot.pool->auxiliaryPages) {
                        slot.auxPageBytes = slot.pool->auxiliaryPages->GetBytes() / slot.pool->maxPages;
                    }
                    Check(AllocatePagesWithEviction(ranks[r], slot.pool, totalPages, slot.ids),
                          "qwen4_ssd_import_oom_kv_pages");
                    // freePages pops LIFO in descending order; sort ascending so coalesced H2D merges 2 MiB runs!
                    std::sort(slot.ids.begin(), slot.ids.end());
                    allocGuard.Track(slot.pool, slot.ids);
                }
            }
        }

        // Per-rank double-buffered pinned H2D staging (2 x 4 MiB per rank) with async CUDA events.
        // Eliminates cross-rank sync stalls and enables true CPU-pack || PCIe-H2D overlap.
        struct RankH2DRing {
            uint8_t *base = nullptr;
            size_t halfBytes = 0;
            void *stream = nullptr;
            void *events[2] = {nullptr, nullptr};
            bool inFlight[2] = {false, false};
            int active = 0;
            size_t cursor = 0;

            uint8_t *Alloc(size_t bytes) {
                const size_t aligned = (bytes + 255u) & ~size_t(255u);
                if (aligned > halfBytes) {
                    throw std::runtime_error("qwen4_ssd_import_staging_small");
                }
                if (cursor + aligned > halfBytes) {
                    Flip();
                }
                uint8_t *ptr = base + size_t(active) * halfBytes + cursor;
                cursor += aligned;
                return ptr;
            }
            void Flip() {
                if (cursor > 0) {
                    FastllmCudaEventRecord(events[active], stream);
                    inFlight[active] = true;
                }
                active ^= 1;
                cursor = 0;
                if (inFlight[active]) {
                    FastllmCudaEventSynchronize(events[active]);
                    inFlight[active] = false;
                }
            }
            void Drain() {
                if (cursor > 0) {
                    FastllmCudaEventRecord(events[active], stream);
                    inFlight[active] = true;
                    cursor = 0;
                }
                for (int h = 0; h < 2; ++h) {
                    if (inFlight[h]) {
                        FastllmCudaEventSynchronize(events[h]);
                        inFlight[h] = false;
                    }
                }
                FastllmCudaStreamSynchronize(stream);
            }
        };

        auto packKvPage = [&](uint8_t *dstPinned, const uint8_t *srcBase,
                              int pageInBundle, int validPageTok,
                              int physPageLen, int tokOffInPage,
                              int kvHeadStart, int localKvHeads) {
            if (validPageTok >= pageLen && localKvHeads == 1 && globalKvHeads == 2 && headBytes == 256) {
                const uint8_t *srcTok = srcBase + (size_t(pageInBundle * pageLen + tokOffInPage) * 2 + size_t(kvHeadStart)) * 256;
                uint8_t *dstTok = dstPinned;
                for (int tp = 0; tp < physPageLen; ++tp) {
                    std::memcpy(dstTok, srcTok, 256);
                    dstTok += 256;
                    srcTok += 512;
                }
                return;
            }
            if (validPageTok < pageLen) {
                std::memset(dstPinned, 0, size_t(physPageLen) * size_t(localKvHeads) * headBytes);
            }
            const size_t copyBytes = size_t(localKvHeads) * headBytes;
            const size_t tokStride = size_t(globalKvHeads) * headBytes;
            for (int tp = 0; tp < physPageLen; ++tp) {
                const int inPage = tokOffInPage + tp;
                if (inPage >= validPageTok) break;
                const int logTok = pageInBundle * pageLen + inPage;
                const size_t srcOff = size_t(logTok) * tokStride + size_t(kvHeadStart) * headBytes;
                std::memcpy(dstPinned + size_t(tp) * copyBytes, srcBase + srcOff, copyBytes);
            }
        };

        // 1. Partition state["kv"] into Target QSA bundles and optional V5 incremental MTP bundles.
        const auto &allKvBundles = state["kv"].array_items();
        std::vector<const Json *> qsaBundles;
        std::vector<const Json *> mtpBundles;
        qsaBundles.reserve(allKvBundles.size());
        int coveredTokens = 0;
        int mtpBundleCoveredTokens = 0;
        for (const auto &bundle : allKvBundles) {
            const std::string bKind = bundle["kind"].is_string() ? bundle["kind"].string_value() : "";
            const int tokBegin = bundle["begin"].int_value();
            const int tokCount = bundle["tokens"].int_value();
            Check(tokCount > 0 && (tokCount % pageLen) == 0, "qwen4_ssd_import_bundle_range");
            if (bKind == "mtp") {
                Check(tokBegin == mtpBundleCoveredTokens && tokBegin + tokCount <= length,
                      "qwen4_ssd_import_mtp_bundle_range");
                mtpBundleCoveredTokens += tokCount;
                mtpBundles.push_back(&bundle);
            } else {
                Check(tokBegin == coveredTokens && tokBegin + tokCount <= length,
                      "qwen4_ssd_import_bundle_range");
                coveredTokens += tokCount;
                qsaBundles.push_back(&bundle);
            }
        }
        Check(coveredTokens == length, "qwen4_ssd_import_kv_incomplete");

        // Build 16-bundle (~80 MiB, balanced 2 bundles/thread across 8 NVMe O_DIRECT workers) windows
        // and pipeline streaming ReadManyDirect concurrently with 4-rank coalesced contiguous-page H2D!
        std::vector<int> qsaLayers;
        for (int l = 0; l < model->block_cnt; ++l) {
            if (!model->IsLinearAttentionLayer(l)) qsaLayers.push_back(l);
        }
        struct QsaWindowItem {
            int pBegin = 0;
            int pCount = 0;
            AlignedBuf data;
            // indexed by [layer][side(0=K, 1=V, 2=Idx)]
            std::vector<std::array<const uint8_t *, 3>> segPtrs;
        };
        struct QsaPageRef {
            int itemIdx = 0;
            int pageInItem = 0;
            int globalPage = 0;
        };
        struct QsaWindow {
            std::vector<QsaWindowItem> items;
            std::vector<QsaPageRef> pages;
        };

        std::vector<std::pair<size_t, size_t>> qsaWinRanges;
        {
            const size_t kWindowMaxBytes = size_t(88) << 20;
            const size_t kWindowMaxBundles = 16;
            size_t bi = 0;
            while (bi < qsaBundles.size()) {
                size_t end = bi;
                size_t acc = 0;
                while (end < qsaBundles.size() && (end - bi) < kWindowMaxBundles) {
                    const size_t bBytes = size_t((*qsaBundles[end])["bytes"].number_value());
                    if (end > bi && acc + bBytes > kWindowMaxBytes) break;
                    acc += bBytes;
                    ++end;
                }
                qsaWinRanges.push_back({bi, end});
                bi = end;
            }
        }

        auto loadQsaWindow = [&](size_t wIdx, QsaWindow &out) {
            Check(!ticket.cancelled.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire),
                  "qwen4_ssd_read_cancelled");
            const auto [bStart, bEnd] = qsaWinRanges[wIdx];
            const size_t count = bEnd - bStart;
            if (out.items.size() < count) out.items.resize(count);
            out.pages.clear();
            std::vector<DiskPrefixCache::ReadSession::DirectRequest> directReqs;
            directReqs.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                const Json &bundle = *qsaBundles[bStart + i];
                const int tokBegin = bundle["begin"].int_value();
                const int tokCount = bundle["tokens"].int_value();
                const size_t bundleBytes = size_t(bundle["bytes"].number_value());
                auto &item = out.items[i];
                item.pBegin = tokBegin / pageLen;
                item.pCount = tokCount / pageLen;
                item.data.Ensure(bundleBytes);
                directReqs.push_back({bundle["chunks"], bundleBytes, item.data.data(), item.data.capacity()});
            }
            reader->ReadManyDirect(directReqs);
            for (size_t i = 0; i < count; ++i) {
                const Json &bundle = *qsaBundles[bStart + i];
                const int tokCount = bundle["tokens"].int_value();
                const size_t bundleBytes = size_t(bundle["bytes"].number_value());
                auto &item = out.items[i];
                item.segPtrs.assign(model->block_cnt, {nullptr, nullptr, nullptr});
                for (const auto &seg : bundle["segments"].array_items()) {
                    const int layer = seg["layer"].int_value();
                    const int side = seg["side"].int_value();
                    const size_t segOff = size_t(seg["offset"].number_value());
                    const size_t segBytes = size_t(seg["bytes"].number_value());
                    Check(layer >= 0 && layer < model->block_cnt && !model->IsLinearAttentionLayer(layer) &&
                          side >= 0 && side <= 2 && segOff + segBytes <= bundleBytes,
                          "qwen4_ssd_import_segment_bounds");
                    if (side == 0 || side == 1) {
                        const size_t expectBytes = size_t(tokCount) * globalKvHeads * headBytes;
                        Check(segBytes == expectBytes, "qwen4_ssd_import_kv_seg_size");
                    } else if (side == 2 && idxBlockBytes > 0) {
                        const size_t expectBytes = size_t(item.pCount) * rowsPerPage * idxBlockBytes;
                        Check(segBytes == expectBytes, "qwen4_ssd_import_idx_seg_size");
                    }
                    item.segPtrs[layer][side] = reinterpret_cast<const uint8_t *>(item.data.data() + segOff);
                }
                for (int pi = 0; pi < item.pCount; ++pi) {
                    out.pages.push_back({int(i), pi, item.pBegin + pi});
                }
            }
        };

        std::vector<RankH2DRing> rings(rankCount);
        for (size_t r = 0; r < rankCount; ++r) {
            rings[r].base = static_cast<uint8_t *>(rankImportPinned[r]);
            rings[r].halfBytes = kImportRankStagingBytes / 2;
            rings[r].stream = copyStreams[r];
            rings[r].events[0] = rankImportEvents[r][0];
            rings[r].events[1] = rankImportEvents[r][1];
        }

        if (!qsaWinRanges.empty()) {
            const size_t maxRunBytes = size_t(2) << 20;
            QsaWindow winSlots[2];
            std::mutex winMu;
            std::condition_variable winCv;
            int activeGen = 0;
            int activeSlot = 0;
            size_t doneWorkers = 0;
            bool stopWorkers = false;
            std::exception_ptr workerErr;

            auto processQsaWindowRank = [&](size_t r, const QsaWindow &win) {
                auto &ring = rings[r];
                const size_t totalWinPages = win.pages.size();
                if (totalWinPages == 0) return;
                for (int layer : qsaLayers) {
                    if (!ranks[r]->IsActiveFullAttentionLayer(layer)) continue;
                    // K (side 0) & V (side 1) coalesced contiguous-page H2D runs.
                    for (int side = 0; side < 2; ++side) {
                        const auto &slot = targetSlots[r][layer][side];
                        const int tokOffInPage = (slot.kvShardHalf == 1) ? (pageLen / 2) : 0;
                        const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.physPageBytes));
                        size_t idx = 0;
                        while (idx < totalWinPages) {
                            const int firstPg = slot.ids[win.pages[idx].globalPage];
                            size_t runEnd = idx + 1;
                            while (runEnd < totalWinPages && (runEnd - idx) < maxRunPages &&
                                   slot.ids[win.pages[runEnd].globalPage] == firstPg + int(runEnd - idx)) {
                                ++runEnd;
                            }
                            const size_t runPages = runEnd - idx;
                            const size_t runBytes = runPages * slot.physPageBytes;
                            uint8_t *runPinned = ring.Alloc(runBytes);
                            for (size_t k = 0; k < runPages; ++k) {
                                const auto &pr = win.pages[idx + k];
                                const uint8_t *srcBase = win.items[pr.itemIdx].segPtrs[layer][side];
                                Check(srcBase != nullptr, "qwen4_ssd_import_missing_kv_seg");
                                packKvPage(runPinned + k * slot.physPageBytes, srcBase,
                                           pr.pageInItem, pageLen,
                                           slot.physPageLen, tokOffInPage,
                                           slot.kvHeadStart, slot.localKvHeads);
                            }
                            uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->cudaData) +
                                              size_t(firstPg) * slot.physPageBytes;
                            FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                            idx = runEnd;
                        }
                    }
                    // Indexer auxiliary pages (side 2) coalesced contiguous-page H2D runs.
                    if (idxBlockBytes > 0) {
                        const auto &slot = targetSlots[r][layer][0];
                        if (slot.pool->auxiliaryPages && slot.auxPageBytes > 0) {
                            const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.auxPageBytes));
                            size_t idx = 0;
                            while (idx < totalWinPages) {
                                const auto &pr0 = win.pages[idx];
                                if (win.items[pr0.itemIdx].segPtrs[layer][2] == nullptr) {
                                    ++idx;
                                    continue;
                                }
                                const int firstPg = slot.ids[pr0.globalPage];
                                size_t runEnd = idx + 1;
                                while (runEnd < totalWinPages && (runEnd - idx) < maxRunPages &&
                                       win.items[win.pages[runEnd].itemIdx].segPtrs[layer][2] != nullptr &&
                                       slot.ids[win.pages[runEnd].globalPage] == firstPg + int(runEnd - idx)) {
                                    ++runEnd;
                                }
                                const size_t runPages = runEnd - idx;
                                const size_t runBytes = runPages * slot.auxPageBytes;
                                uint8_t *runPinned = ring.Alloc(runBytes);
                                for (size_t k = 0; k < runPages; ++k) {
                                    const auto &pr = win.pages[idx + k];
                                    const uint8_t *srcBase = win.items[pr.itemIdx].segPtrs[layer][2];
                                    uint8_t *dstPage = runPinned + k * slot.auxPageBytes;
                                    if (int8Idx) {
                                        ReplanarInt8AuxPage(srcBase + size_t(pr.pageInItem) * rowsPerPage * 132,
                                                            rowsPerPage, dstPage);
                                    } else {
                                        std::memcpy(dstPage, srcBase + size_t(pr.pageInItem) * slot.auxPageBytes,
                                                    slot.auxPageBytes);
                                    }
                                }
                                uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->auxiliaryPages->cudaData) +
                                                  size_t(firstPg) * slot.auxPageBytes;
                                FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                                idx = runEnd;
                            }
                        }
                    }
                }
            };

            std::vector<std::thread> workers;
            workers.reserve(rankCount);
            for (size_t r = 0; r < rankCount; ++r) {
                workers.emplace_back([&, r]() {
                    try {
                        FastllmCudaSetDevice(copyStreamDevices[r]);
                        int seenGen = 0;
                        while (true) {
                            int slotNow = 0;
                            {
                                std::unique_lock<std::mutex> lock(winMu);
                                winCv.wait(lock, [&]() { return stopWorkers || activeGen != seenGen; });
                                if (stopWorkers) break;
                                seenGen = activeGen;
                                slotNow = activeSlot;
                            }
                            processQsaWindowRank(r, winSlots[slotNow]);
                            {
                                std::lock_guard<std::mutex> lock(winMu);
                                ++doneWorkers;
                                if (doneWorkers == rankCount) winCv.notify_all();
                            }
                        }
                        rings[r].Drain();
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(winMu);
                        if (!workerErr) workerErr = std::current_exception();
                        ++doneWorkers;
                        stopWorkers = true;
                        winCv.notify_all();
                    }
                });
            }

            std::exception_ptr mainErr;
            try {
                loadQsaWindow(0, winSlots[0]);
                for (size_t w = 0; w < qsaWinRanges.size(); ++w) {
                    const int curSlot = int(w & 1);
                    {
                        std::lock_guard<std::mutex> lock(winMu);
                        if (workerErr) break;
                        activeSlot = curSlot;
                        doneWorkers = 0;
                        ++activeGen;
                    }
                    winCv.notify_all();
                    if (w + 1 < qsaWinRanges.size()) {
                        loadQsaWindow(w + 1, winSlots[(w + 1) & 1]);
                    }
                    {
                        std::unique_lock<std::mutex> lock(winMu);
                        winCv.wait(lock, [&]() { return doneWorkers >= rankCount || stopWorkers; });
                        if (workerErr) break;
                    }
                }
            } catch (...) {
                mainErr = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(winMu);
                stopWorkers = true;
            }
            winCv.notify_all();
            for (auto &t : workers) {
                if (t.joinable()) t.join();
            }
            if (mainErr) std::rethrow_exception(mainErr);
            if (workerErr) std::rethrow_exception(workerErr);
        }

        // 2. Read fixed linear_chunks (GDN + PLE) via zero-copy O_DIRECT batch.
        const size_t linearBytes = size_t(state["linear_bytes"].number_value());
        AlignedBuf linearBuf;
        if (linearBytes > 0) {
            linearBuf.Ensure(linearBytes);
            reader->ReadManyDirect({DiskPrefixCache::ReadSession::DirectRequest{
                state["linear_chunks"], linearBytes, linearBuf.data(), linearBuf.capacity()}});
        }

        // Build per-rank PrefixSnapshot objects.
        std::vector<std::shared_ptr<PrefixSnapshot>> rankSnaps(rankCount);
        const Json &q4State = state["qwen4_state"];
        const int prevTok1 = q4State["previous_token1"].int_value();
        const int prevTok2 = q4State["previous_token2"].int_value();
        const bool mmScalar = q4State["mm_decode_scalar_ready"].bool_value();
        const float mropeDelta = float(q4State["mrope_position_delta"].number_value());
        const int mediaEnd = q4State["media_end"].int_value();

        std::vector<ResponseContext::PrefixImage> restoredImages;
        for (const auto &im : q4State["prefix_images"].array_items()) {
            ResponseContext::PrefixImage entry;
            entry.first = im["pos"].int_value();
            const auto &ha = im["hash"].array_items();
            Check(ha.size() == 8, "qwen4_ssd_import_image_hash");
            for (int k = 0; k < 8; ++k) entry.second[k] = ha[k].int_value();
            restoredImages.push_back(entry);
        }
        const bool hasMm = q4State["has_multimodal_input"].bool_value() && !restoredImages.empty();
        const bool scalarMediaDecode = q4State["scalar_media_decode"].is_bool()
            ? q4State["scalar_media_decode"].bool_value() : false;

        const int globalKd = model->num_k_heads * model->head_k_dim;
        const int globalVd = model->num_v_heads * model->head_v_dim;
        const int convK = model->linearConvKernel;
        const size_t recHeadElems = size_t(model->head_k_dim) * model->head_v_dim;

        // Index linear metadata by layer.
        std::map<int, Json> linearByLayer;
        for (const auto &lm : state["linear"].array_items()) {
            linearByLayer[lm["layer"].int_value()] = lm;
        }

        for (size_t r = 0; r < rankCount; ++r) {
            auto snap = std::make_shared<PrefixSnapshot>();
            snap->cachedLen = length;
            snap->priority = PrefixSnapshot::Priority::LatestPrompt;
            snap->tokens.assign(ctx->allTokens.begin(), ctx->allTokens.begin() + length);
            snap->layers.resize(model->block_cnt);

            RequestState &rs = snap->state;
            rs.servingCache = ranks[r]->servingCache;
            rs.causalServingCache = true;
            rs.previousToken1 = prevTok1;
            rs.previousToken2 = prevTok2;
            rs.hasMultimodalInput = hasMm;
            rs.scalarMediaDecode = scalarMediaDecode;
            rs.mropePositionDelta = mropeDelta;
            rs.mediaEnd = mediaEnd;
            rs.prefixImages = restoredImages;
            rs.processedTokens = snap->tokens;
            rs.lastPrefixSnapshotLen = length;
            rs.mtpDisabled = true;

            const int rankDev = RankDevice(r, ranks[r]);

            // Populate PLE on rank 0 (both convHistory AND GPU pleConvHistoryTensors[0] under reservation!).
            if (r == 0) {
                const size_t pleOff = size_t(q4State["ple_offset"].number_value());
                const size_t pleBytes = size_t(q4State["ple_bytes"].number_value());
                Check(pleOff + pleBytes <= linearBuf.size(), "qwen4_ssd_import_ple_bounds");
                if (pleBytes > 0) {
                    const size_t nFloats = pleBytes / sizeof(float);
                    rs.convHistory.resize(nFloats);
                    std::memcpy(rs.convHistory.data(), linearBuf.data() + pleOff, pleBytes);
                    std::vector<int> pleDims;
                    for (const auto &d : q4State["ple_dims"].array_items()) pleDims.push_back(d.int_value());
                    if (pleDims.size() != 2) {
                        const int ch = model->hcCount * model->embed_dim;
                        pleDims = {int(nFloats / std::max(1, ch)), ch};
                    }
                    FastllmCudaSetDevice(rankDev);
                    CudaPrefillReservationScope resScope(&ranks[0]->prefillReservation);
                    auto pleT = std::make_shared<Data>(DataType::FLOAT32, pleDims, rs.convHistory);
                    pleT->ToDevice(DataDevice::CUDA, std::vector<int>{rankDev});
                    rs.pleConvHistoryTensors[0] = std::move(pleT);
                    rs.pleConvHistoryIndex = 0;
                }
            }

            uint64_t tensorBytes = rs.pleConvHistoryTensors[0] ? rs.pleConvHistoryTensors[0]->GetBytes() : 0;
            uint64_t stateBytes = uint64_t(length) * 2 * sizeof(int) + rs.convHistory.size() * sizeof(float);

            for (int layer = 0; layer < model->block_cnt; ++layer) {
                PrefixLayerSnapshot &ls = snap->layers[layer];
                ls.linear = model->IsLinearAttentionLayer(layer);
                if (ls.linear) {
                    auto itL = linearByLayer.find(layer);
                    Check(itL != linearByLayer.end(), "qwen4_ssd_import_missing_gdn_layer");
                    const Json &lm = itL->second;
                    const size_t cOff = size_t(lm["conv_offset"].number_value());
                    const size_t cBytes = size_t(lm["conv_bytes"].number_value());
                    const size_t rOff = size_t(lm["rec_offset"].number_value());
                    const size_t rBytes = size_t(lm["rec_bytes"].number_value());
                    const bool recStoredTransposed = lm["rec_transposed"].bool_value();
                    Check(cOff + cBytes <= linearBuf.size() && rOff + rBytes <= linearBuf.size(),
                          "qwen4_ssd_import_gdn_bounds");

                    const int qStart = globalKd * int(r) / int(rankCount);
                    const int qLen = globalKd * int(r + 1) / int(rankCount) - qStart;
                    const int kStart = globalKd + qStart;
                    const int kLen = qLen;
                    const int vStart = 2 * globalKd + globalVd * int(r) / int(rankCount);
                    const int vLen = globalVd * int(r + 1) / int(rankCount) - (globalVd * int(r) / int(rankCount));
                    const int localCh = qLen + kLen + vLen;

                    // Slice canonical conv [globalCh, K] -> rank CPU Data [1, localCh, K].
                    const auto &convPool = ranks[r]->servingCache->layers[layer].first;
                    const bool targetConvTransposed = convPool ? convPool->isLinearAttentionTransposed : false;
                    ls.first.FreeSpace();
                    ls.first.dataType = DataType::FLOAT32;
                    ls.first.UpdateUnitSize();
                    ls.first.Resize({1, localCh, convK});
                    ls.first.Allocate();
                    ls.first.isKVCache = true;
                    ls.first.isLinearAttention = true;
                    ls.first.isLinearAttentionTransposed = targetConvTransposed;
                    const float *srcC = reinterpret_cast<const float *>(linearBuf.data() + cOff);
                    float *dstC = reinterpret_cast<float *>(ls.first.cpuData);
                    std::memcpy(dstC, srcC + size_t(qStart) * convK, size_t(qLen) * convK * sizeof(float));
                    std::memcpy(dstC + size_t(qLen) * convK, srcC + size_t(kStart) * convK, size_t(kLen) * convK * sizeof(float));
                    std::memcpy(dstC + size_t(qLen + kLen) * convK, srcC + size_t(vStart) * convK, size_t(vLen) * convK * sizeof(float));
                    ls.firstDevice = DataDevice::CUDA;
                    ls.firstDeviceIds = {rankDev};

                    // Slice canonical recurrent [num_v_heads, Dk, Dv] -> rank CPU Data [1, localVh, Dk, Dv].
                    const auto &recPool = ranks[r]->servingCache->layers[layer].second;
                    const bool targetRecTransposed = recPool ? recPool->isLinearAttentionTransposed : recStoredTransposed;
                    const int vhStart = model->num_v_heads * int(r) / int(rankCount);
                    const int vhLen = model->num_v_heads * int(r + 1) / int(rankCount) - vhStart;
                    ls.second.FreeSpace();
                    ls.second.dataType = DataType::FLOAT32;
                    ls.second.UpdateUnitSize();
                    ls.second.Resize({1, vhLen, model->head_k_dim, model->head_v_dim});
                    ls.second.Allocate();
                    ls.second.isKVCache = true;
                    ls.second.isLinearAttention = true;
                    ls.second.isLinearAttentionTransposed = targetRecTransposed;
                    const float *srcR = reinterpret_cast<const float *>(linearBuf.data() + rOff) +
                                        size_t(vhStart) * recHeadElems;
                    float *dstR = reinterpret_cast<float *>(ls.second.cpuData);
                    if (targetRecTransposed == recStoredTransposed) {
                        std::memcpy(dstR, srcR, size_t(vhLen) * recHeadElems * sizeof(float));
                    } else {
                        const int dk = model->head_k_dim, dv = model->head_v_dim;
                        for (int h = 0; h < vhLen; ++h) {
                            const float *sh = srcR + size_t(h) * recHeadElems;
                            float *dh = dstR + size_t(h) * recHeadElems;
                            for (int i = 0; i < dk; ++i)
                                for (int j = 0; j < dv; ++j)
                                    dh[size_t(j) * dk + i] = sh[size_t(i) * dv + j];
                        }
                    }
                    ls.secondDevice = DataDevice::CUDA;
                    ls.secondDeviceIds = {rankDev};
                    tensorBytes += ls.first.GetBytes() + ls.second.GetBytes();
                } else if (ranks[r]->IsActiveFullAttentionLayer(layer)) {
                    for (int side = 0; side < 2; ++side) {
                        const auto &slot = targetSlots[r][layer][side];
                        Data &dst = (side == 0) ? ls.first : ls.second;
                        dst.dataType = slot.pool->dataType;
                        dst.UpdateUnitSize();
                        dst.isFake = false;
                        dst.directMemory = false;
                        dst.isKVCache = true;
                        dst.isPagedKVCache = true;
                        dst.isLinearAttention = false;
                        dst.pagedKVCacheData = slot.pool;
                        dst.pageLen = slot.pool->pageLen;
                        dst.pageIndex = slot.ids;
                        dst.lastPageLen = pageLen;
                        dst.dataDevice = DataDevice::CUDA;
                        dst.dataDeviceIds = {slot.device};
                        dst.cudaData = nullptr;
                        dst.cudaDataBorrowed = false;
                        dst.Resize({slot.localKvHeads, slot.pool->maxPages * slot.pool->pageLen, headDim});
                        dst.expansionDims = dst.dims;
                        dst.expansionSize = slot.pool->Count(0);
                        dst.expansionBytes = slot.pool->GetBytes();
                        dst.Resize({slot.localKvHeads, length, headDim});
                    }
                    ls.firstDevice = DataDevice::CUDA;
                    ls.firstDeviceIds = {rankDev};
                    ls.secondDevice = DataDevice::CUDA;
                    ls.secondDeviceIds = {rankDev};
                    ls.qsaDeviceCache = true;
                    ls.pagedIndex = (targetSlots[r][layer][0].pool->auxiliaryPages != nullptr);
                }
            }
            snap->tensorBytes = tensorBytes;
            snap->stateBytes = stateBytes;
            rankSnaps[r] = std::move(snap);
        }
        linearBuf.Reset();

        // 3. Import speculative state (MTP or DFlash2) if compatible with current server mode.
        const Json &specObj = state["speculative"];
        const std::string specKind = specObj["kind"].string_value();
        const size_t specBytes = size_t(state["speculative_bytes"].number_value());
        const bool serverHasDFlash = model->dflash != nullptr ||
            (model->threadTpState && model->threadTpState->hasDFlash);
        const bool serverWantsMtp = !serverHasDFlash && Qwen4MtpDraftsPerStep() > 0 && model->HasMtpWeights();

        if (specKind == "mtp" && serverWantsMtp && specBytes > 0) {
            bool allPoolsReady = true;
            for (size_t r = 0; r < rankCount; ++r) {
                if (!ranks[r]->servingCache->mtp.first || !ranks[r]->servingCache->mtp.second) {
                    allPoolsReady = false;
                    break;
                }
            }
            if (allPoolsReady) {
                AlignedBuf specBuf;
                specBuf.Ensure(specBytes);
                reader->ReadManyDirect({DiskPrefixCache::ReadSession::DirectRequest{
                    state["speculative_chunks"], specBytes, specBuf.data(), specBuf.capacity()}});
                const int kvTok = specObj["kv_tokens"].int_value();
                Check(kvTok == length - 1 && kvTok > 0, "qwen4_ssd_import_mtp_kv_tokens");
                const int mtpPages = (kvTok + pageLen - 1) / pageLen;
                const int fullMtpPages = kvTok / pageLen;
                const int lastPageLen = kvTok - (mtpPages - 1) * pageLen;
                const bool mtpIsDeltaV2 = (specObj["format"].string_value() == "delta_v2");
                const size_t hidOff = size_t(specObj["hidden_offset"].number_value());
                const size_t hidBytes = size_t(specObj["hidden_bytes"].number_value());
                const int tailRows = specObj["tail_rows"].int_value();
                const size_t tkOff = size_t(specObj["tail_key_offset"].number_value());
                const size_t tkBytes = size_t(specObj["tail_key_bytes"].number_value());
                const size_t tpOff = size_t(specObj["tail_pos_offset"].number_value());
                const size_t tpBytes = size_t(specObj["tail_pos_bytes"].number_value());
                Check(hidOff + hidBytes <= specBuf.size() &&
                      tkOff + tkBytes <= specBuf.size() && tpOff + tpBytes <= specBuf.size(),
                      "qwen4_ssd_import_mtp_bounds");
                std::vector<int> tailPosDims;
                for (const auto &d : specObj["tail_pos_dims"].array_items()) tailPosDims.push_back(d.int_value());
                if (tailPosDims.empty() && tailRows > 0) tailPosDims = {tailRows};

                // Allocate MTP KV pages across all ranks on the main thread (single-threaded eviction & tracking).
                std::vector<std::array<TargetSlot, 2>> mtpSlots(rankCount);
                for (size_t r = 0; r < rankCount; ++r) {
                    const int rankDev = RankDevice(r, ranks[r]);
                    for (int side = 0; side < 2; ++side) {
                        auto *pool = (side == 0) ? ranks[r]->servingCache->mtp.first.get()
                                                 : ranks[r]->servingCache->mtp.second.get();
                        auto &slot = mtpSlots[r][side];
                        slot.pool = pool;
                        slot.device = rankDev;
                        ComputeKvHeadSpan(r, rankCount, model->block_cnt, pool, slot.kvHeadStart, slot.localKvHeads);
                        slot.kvShardHalf = pool->kvShardHalf;
                        slot.physPageLen = pool->dims[1];
                        slot.physPageBytes = size_t(slot.physPageLen) * slot.localKvHeads * headBytes;
                        if (side == 0 && pool->auxiliaryPages) {
                            slot.auxPageBytes = pool->auxiliaryPages->GetBytes() / pool->maxPages;
                        }
                        Check(AllocatePagesWithEviction(ranks[r], pool, mtpPages, slot.ids),
                              "qwen4_ssd_import_oom_mtp_pages");
                        std::sort(slot.ids.begin(), slot.ids.end());
                        allocGuard.Track(pool, slot.ids);
                    }
                }

                const size_t maxRunBytes = size_t(2) << 20;
                if (mtpIsDeltaV2) {
                    const int expectBundleTok = specObj["kv_bundle_tokens"].int_value();
                    Check(expectBundleTok == fullMtpPages * pageLen && mtpBundleCoveredTokens == expectBundleTok,
                          "qwen4_ssd_import_mtp_bundle_coverage");
                    const int tailBegin = specObj["tail_begin"].int_value();
                    const int tailTokens = specObj["tail_tokens"].int_value();
                    const size_t tailKOff = size_t(specObj["tail_k_offset"].number_value());
                    const size_t tailKBytes = size_t(specObj["tail_k_bytes"].number_value());
                    const size_t tailVOff = size_t(specObj["tail_v_offset"].number_value());
                    const size_t tailVBytes = size_t(specObj["tail_v_bytes"].number_value());
                    const size_t tailIdxOff = size_t(specObj["tail_idx_offset"].number_value());
                    const size_t tailIdxBytes = size_t(specObj["tail_idx_bytes"].number_value());
                    Check(tailBegin == expectBundleTok && tailBegin + tailTokens == kvTok &&
                          tailKOff + tailKBytes <= specBuf.size() &&
                          tailVOff + tailVBytes <= specBuf.size() &&
                          tailIdxOff + tailIdxBytes <= specBuf.size(),
                          "qwen4_ssd_import_mtp_tail_bounds");

                    // 3a. Parallel 4-rank double-buffered coalesced H2D for full MTP bundles.
                    if (!mtpBundles.empty()) {
                        struct MtpWindowItem {
                            int pBegin = 0;
                            int pCount = 0;
                            AlignedBuf data;
                            std::array<const uint8_t *, 3> segPtrs{nullptr, nullptr, nullptr};
                        };
                        struct MtpWindow {
                            std::vector<MtpWindowItem> items;
                            std::vector<QsaPageRef> pages;
                        };
                        std::vector<std::pair<size_t, size_t>> mtpWinRanges;
                        {
                            const size_t kWindowMaxBytes = size_t(88) << 20;
                            const size_t kWindowMaxBundles = 16;
                            size_t bi = 0;
                            while (bi < mtpBundles.size()) {
                                size_t end = bi;
                                size_t acc = 0;
                                while (end < mtpBundles.size() && (end - bi) < kWindowMaxBundles) {
                                    const size_t bBytes = size_t((*mtpBundles[end])["bytes"].number_value());
                                    if (end > bi && acc + bBytes > kWindowMaxBytes) break;
                                    acc += bBytes;
                                    ++end;
                                }
                                mtpWinRanges.push_back({bi, end});
                                bi = end;
                            }
                        }
                        auto loadMtpWindow = [&](size_t wIdx, MtpWindow &out) {
                            Check(!ticket.cancelled.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire),
                                  "qwen4_ssd_read_cancelled");
                            const auto [bStart, bEnd] = mtpWinRanges[wIdx];
                            const size_t count = bEnd - bStart;
                            if (out.items.size() < count) out.items.resize(count);
                            out.pages.clear();
                            std::vector<DiskPrefixCache::ReadSession::DirectRequest> directReqs;
                            directReqs.reserve(count);
                            for (size_t i = 0; i < count; ++i) {
                                const Json &bundle = *mtpBundles[bStart + i];
                                const int tokBegin = bundle["begin"].int_value();
                                const int tokCount = bundle["tokens"].int_value();
                                const size_t bundleBytes = size_t(bundle["bytes"].number_value());
                                auto &item = out.items[i];
                                item.pBegin = tokBegin / pageLen;
                                item.pCount = tokCount / pageLen;
                                item.data.Ensure(bundleBytes);
                                directReqs.push_back({bundle["chunks"], bundleBytes, item.data.data(), item.data.capacity()});
                            }
                            reader->ReadManyDirect(directReqs);
                            for (size_t i = 0; i < count; ++i) {
                                const Json &bundle = *mtpBundles[bStart + i];
                                const int tokCount = bundle["tokens"].int_value();
                                const size_t bundleBytes = size_t(bundle["bytes"].number_value());
                                auto &item = out.items[i];
                                item.segPtrs = {nullptr, nullptr, nullptr};
                                for (const auto &seg : bundle["segments"].array_items()) {
                                    const int side = seg["side"].int_value();
                                    const size_t segOff = size_t(seg["offset"].number_value());
                                    const size_t segBytes = size_t(seg["bytes"].number_value());
                                    Check(side >= 0 && side <= 2 && segOff + segBytes <= bundleBytes,
                                          "qwen4_ssd_import_mtp_seg_bounds");
                                    if (side == 0 || side == 1) {
                                        Check(segBytes == size_t(tokCount) * globalKvHeads * headBytes,
                                              "qwen4_ssd_import_mtp_kv_seg_size");
                                    } else if (side == 2 && idxBlockBytes > 0) {
                                        Check(segBytes == size_t(item.pCount) * rowsPerPage * idxBlockBytes,
                                              "qwen4_ssd_import_mtp_idx_seg_size");
                                    }
                                    item.segPtrs[side] = reinterpret_cast<const uint8_t *>(item.data.data() + segOff);
                                }
                                for (int pi = 0; pi < item.pCount; ++pi) {
                                    out.pages.push_back({int(i), pi, item.pBegin + pi});
                                }
                            }
                        };

                        MtpWindow winSlots[2];
                        std::mutex winMu;
                        std::condition_variable winCv;
                        int activeGen = 0;
                        int activeSlot = 0;
                        size_t doneWorkers = 0;
                        bool stopWorkers = false;
                        std::exception_ptr workerErr;

                        auto processMtpWindowRank = [&](size_t r, const MtpWindow &win) {
                            auto &ring = rings[r];
                            const size_t totalWinPages = win.pages.size();
                            if (totalWinPages == 0) return;
                            for (int side = 0; side < 2; ++side) {
                                const auto &slot = mtpSlots[r][side];
                                const int tokOffInPage = (slot.kvShardHalf == 1) ? (pageLen / 2) : 0;
                                const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.physPageBytes));
                                size_t idx = 0;
                                while (idx < totalWinPages) {
                                    const int firstPg = slot.ids[win.pages[idx].globalPage];
                                    size_t runEnd = idx + 1;
                                    while (runEnd < totalWinPages && (runEnd - idx) < maxRunPages &&
                                           slot.ids[win.pages[runEnd].globalPage] == firstPg + int(runEnd - idx)) {
                                        ++runEnd;
                                    }
                                    const size_t runPages = runEnd - idx;
                                    const size_t runBytes = runPages * slot.physPageBytes;
                                    uint8_t *runPinned = ring.Alloc(runBytes);
                                    for (size_t k = 0; k < runPages; ++k) {
                                        const auto &pr = win.pages[idx + k];
                                        const uint8_t *srcBase = win.items[pr.itemIdx].segPtrs[side];
                                        Check(srcBase != nullptr, "qwen4_ssd_import_missing_mtp_kv_seg");
                                        packKvPage(runPinned + k * slot.physPageBytes, srcBase,
                                                   pr.pageInItem, pageLen,
                                                   slot.physPageLen, tokOffInPage,
                                                   slot.kvHeadStart, slot.localKvHeads);
                                    }
                                    uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->cudaData) +
                                                      size_t(firstPg) * slot.physPageBytes;
                                    FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                                    idx = runEnd;
                                }
                            }
                            if (idxBlockBytes > 0) {
                                const auto &slot = mtpSlots[r][0];
                                if (slot.pool->auxiliaryPages && slot.auxPageBytes > 0) {
                                    const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.auxPageBytes));
                                    size_t idx = 0;
                                    while (idx < totalWinPages) {
                                        const auto &pr0 = win.pages[idx];
                                        if (win.items[pr0.itemIdx].segPtrs[2] == nullptr) {
                                            ++idx;
                                            continue;
                                        }
                                        const int firstPg = slot.ids[pr0.globalPage];
                                        size_t runEnd = idx + 1;
                                        while (runEnd < totalWinPages && (runEnd - idx) < maxRunPages &&
                                               win.items[win.pages[runEnd].itemIdx].segPtrs[2] != nullptr &&
                                               slot.ids[win.pages[runEnd].globalPage] == firstPg + int(runEnd - idx)) {
                                            ++runEnd;
                                        }
                                        const size_t runPages = runEnd - idx;
                                        const size_t runBytes = runPages * slot.auxPageBytes;
                                        uint8_t *runPinned = ring.Alloc(runBytes);
                                        for (size_t k = 0; k < runPages; ++k) {
                                            const auto &pr = win.pages[idx + k];
                                            const uint8_t *srcBase = win.items[pr.itemIdx].segPtrs[2];
                                            uint8_t *dstPage = runPinned + k * slot.auxPageBytes;
                                            if (int8Idx) {
                                                ReplanarInt8AuxPage(srcBase + size_t(pr.pageInItem) * rowsPerPage * 132,
                                                                    rowsPerPage, dstPage);
                                            } else {
                                                std::memcpy(dstPage, srcBase + size_t(pr.pageInItem) * slot.auxPageBytes,
                                                            slot.auxPageBytes);
                                            }
                                        }
                                        uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->auxiliaryPages->cudaData) +
                                                          size_t(firstPg) * slot.auxPageBytes;
                                        FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                                        idx = runEnd;
                                    }
                                }
                            }
                        };

                        std::vector<std::thread> workers;
                        workers.reserve(rankCount);
                        for (size_t r = 0; r < rankCount; ++r) {
                            workers.emplace_back([&, r]() {
                                try {
                                    FastllmCudaSetDevice(copyStreamDevices[r]);
                                    int seenGen = 0;
                                    while (true) {
                                        int slotNow = 0;
                                        {
                                            std::unique_lock<std::mutex> lock(winMu);
                                            winCv.wait(lock, [&]() { return stopWorkers || activeGen != seenGen; });
                                            if (stopWorkers) break;
                                            seenGen = activeGen;
                                            slotNow = activeSlot;
                                        }
                                        processMtpWindowRank(r, winSlots[slotNow]);
                                        {
                                            std::lock_guard<std::mutex> lock(winMu);
                                            ++doneWorkers;
                                            if (doneWorkers == rankCount) winCv.notify_all();
                                        }
                                    }
                                    rings[r].Drain();
                                } catch (...) {
                                    std::lock_guard<std::mutex> lock(winMu);
                                    if (!workerErr) workerErr = std::current_exception();
                                    ++doneWorkers;
                                    stopWorkers = true;
                                    winCv.notify_all();
                                }
                            });
                        }

                        std::exception_ptr mainErr;
                        try {
                            loadMtpWindow(0, winSlots[0]);
                            for (size_t w = 0; w < mtpWinRanges.size(); ++w) {
                                const int curSlot = int(w & 1);
                                {
                                    std::lock_guard<std::mutex> lock(winMu);
                                    if (workerErr) break;
                                    activeSlot = curSlot;
                                    doneWorkers = 0;
                                    ++activeGen;
                                }
                                winCv.notify_all();
                                if (w + 1 < mtpWinRanges.size()) {
                                    loadMtpWindow(w + 1, winSlots[(w + 1) & 1]);
                                }
                                {
                                    std::unique_lock<std::mutex> lock(winMu);
                                    winCv.wait(lock, [&]() { return doneWorkers >= rankCount || stopWorkers; });
                                    if (workerErr) break;
                                }
                            }
                        } catch (...) {
                            mainErr = std::current_exception();
                        }
                        {
                            std::lock_guard<std::mutex> lock(winMu);
                            stopWorkers = true;
                        }
                        winCv.notify_all();
                        for (auto &t : workers) {
                            if (t.joinable()) t.join();
                        }
                        if (mainErr) std::rethrow_exception(mainErr);
                        if (workerErr) std::rethrow_exception(workerErr);
                    }

                    // 3b. Upload tiny partial final MTP page [fullMtpTokens .. kvTok) on each rank.
                    if (tailTokens > 0) {
                        std::vector<uint8_t> pageCanon(size_t(rowsPerPage) * std::max<size_t>(1, idxBlockBytes), 0);
                        for (size_t r = 0; r < rankCount; ++r) {
                            FastllmCudaSetDevice(copyStreamDevices[r]);
                            auto &ring = rings[r];
                            for (int side = 0; side < 2; ++side) {
                                const auto &slot = mtpSlots[r][side];
                                const int tokOffInPage = (slot.kvShardHalf == 1) ? (pageLen / 2) : 0;
                                const uint8_t *srcKV = reinterpret_cast<const uint8_t *>(
                                    specBuf.data() + (side == 0 ? tailKOff : tailVOff));
                                uint8_t *dstPinned = ring.Alloc(slot.physPageBytes);
                                packKvPage(dstPinned, srcKV, 0, tailTokens,
                                           slot.physPageLen, tokOffInPage,
                                           slot.kvHeadStart, slot.localKvHeads);
                                uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->cudaData) +
                                                  size_t(slot.ids[fullMtpPages]) * slot.physPageBytes;
                                FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, dstPinned, slot.physPageBytes, ring.stream);
                            }
                            if (idxBlockBytes > 0 && tailIdxBytes > 0) {
                                const auto &slot = mtpSlots[r][0];
                                if (slot.pool->auxiliaryPages && slot.auxPageBytes > 0) {
                                    std::memset(pageCanon.data(), 0, pageCanon.size());
                                    std::memcpy(pageCanon.data(), specBuf.data() + tailIdxOff, tailIdxBytes);
                                    uint8_t *dstPinned = ring.Alloc(slot.auxPageBytes);
                                    if (int8Idx) ReplanarInt8AuxPage(pageCanon.data(), rowsPerPage, dstPinned);
                                    else std::memcpy(dstPinned, pageCanon.data(), slot.auxPageBytes);
                                    uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->auxiliaryPages->cudaData) +
                                                      size_t(slot.ids[fullMtpPages]) * slot.auxPageBytes;
                                    FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, dstPinned, slot.auxPageBytes, ring.stream);
                                }
                            }
                            ring.Drain();
                        }
                    }
                } else {
                    // Legacy flat MTP checkpoint: parallel 4-rank coalesced H2D directly from specBuf!
                    const size_t kOff = size_t(specObj["k_offset"].number_value());
                    const size_t kBytes = size_t(specObj["k_bytes"].number_value());
                    const size_t vOff = size_t(specObj["v_offset"].number_value());
                    const size_t vBytes = size_t(specObj["v_bytes"].number_value());
                    const size_t idxOff = size_t(specObj["idx_offset"].number_value());
                    const size_t idxBytes = size_t(specObj["idx_bytes"].number_value());
                    Check(kOff + kBytes <= specBuf.size() && vOff + vBytes <= specBuf.size() &&
                          idxOff + idxBytes <= specBuf.size(), "qwen4_ssd_import_mtp_bounds");

                    std::mutex errMu;
                    std::exception_ptr flatErr;
                    std::vector<std::thread> flatWorkers;
                    flatWorkers.reserve(rankCount);
                    for (size_t r = 0; r < rankCount; ++r) {
                        flatWorkers.emplace_back([&, r]() {
                            try {
                                FastllmCudaSetDevice(copyStreamDevices[r]);
                                auto &ring = rings[r];
                                for (int side = 0; side < 2; ++side) {
                                    const auto &slot = mtpSlots[r][side];
                                    const int tokOffInPage = (slot.kvShardHalf == 1) ? (pageLen / 2) : 0;
                                    const uint8_t *srcKV = reinterpret_cast<const uint8_t *>(
                                        specBuf.data() + (side == 0 ? kOff : vOff));
                                    const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.physPageBytes));
                                    int pi = 0;
                                    while (pi < mtpPages) {
                                        const int firstPg = slot.ids[pi];
                                        int runEnd = pi + 1;
                                        while (runEnd < mtpPages && size_t(runEnd - pi) < maxRunPages &&
                                               slot.ids[runEnd] == firstPg + (runEnd - pi)) {
                                            ++runEnd;
                                        }
                                        const size_t runPages = size_t(runEnd - pi);
                                        const size_t runBytes = runPages * slot.physPageBytes;
                                        uint8_t *runPinned = ring.Alloc(runBytes);
                                        for (size_t k = 0; k < runPages; ++k) {
                                            const int curPi = pi + int(k);
                                            const int validPageTok = (curPi + 1 == mtpPages) ? lastPageLen : pageLen;
                                            packKvPage(runPinned + k * slot.physPageBytes, srcKV,
                                                       curPi, validPageTok,
                                                       slot.physPageLen, tokOffInPage,
                                                       slot.kvHeadStart, slot.localKvHeads);
                                        }
                                        uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->cudaData) +
                                                          size_t(firstPg) * slot.physPageBytes;
                                        FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                                        pi = runEnd;
                                    }
                                }
                                if (idxBlockBytes > 0 && idxBytes > 0) {
                                    const auto &slot = mtpSlots[r][0];
                                    if (slot.pool->auxiliaryPages && slot.auxPageBytes > 0) {
                                        const int totalBlocks = kvTok / ratio;
                                        const uint8_t *srcIdx = reinterpret_cast<const uint8_t *>(specBuf.data() + idxOff);
                                        const size_t maxRunPages = std::max<size_t>(1, maxRunBytes / std::max<size_t>(1, slot.auxPageBytes));
                                        std::vector<uint8_t> pageCanon(size_t(rowsPerPage) * idxBlockBytes, 0);
                                        int pi = 0;
                                        while (pi < mtpPages) {
                                            const int firstPg = slot.ids[pi];
                                            int runEnd = pi + 1;
                                            while (runEnd < mtpPages && size_t(runEnd - pi) < maxRunPages &&
                                                   slot.ids[runEnd] == firstPg + (runEnd - pi)) {
                                                ++runEnd;
                                            }
                                            const size_t runPages = size_t(runEnd - pi);
                                            const size_t runBytes = runPages * slot.auxPageBytes;
                                            uint8_t *runPinned = ring.Alloc(runBytes);
                                            for (size_t k = 0; k < runPages; ++k) {
                                                const int curPi = pi + int(k);
                                                const int cursor = curPi * rowsPerPage;
                                                const int take = std::min(rowsPerPage, std::max(0, totalBlocks - cursor));
                                                uint8_t *dstPage = runPinned + k * slot.auxPageBytes;
                                                if (take == rowsPerPage) {
                                                    const uint8_t *srcP = srcIdx + size_t(cursor) * idxBlockBytes;
                                                    if (int8Idx) ReplanarInt8AuxPage(srcP, rowsPerPage, dstPage);
                                                    else std::memcpy(dstPage, srcP, slot.auxPageBytes);
                                                } else {
                                                    std::memset(pageCanon.data(), 0, pageCanon.size());
                                                    if (take > 0) {
                                                        std::memcpy(pageCanon.data(), srcIdx + size_t(cursor) * idxBlockBytes,
                                                                    size_t(take) * idxBlockBytes);
                                                    }
                                                    if (int8Idx) ReplanarInt8AuxPage(pageCanon.data(), rowsPerPage, dstPage);
                                                    else std::memcpy(dstPage, pageCanon.data(), slot.auxPageBytes);
                                                }
                                            }
                                            uint8_t *dstGpu = static_cast<uint8_t *>(slot.pool->auxiliaryPages->cudaData) +
                                                              size_t(firstPg) * slot.auxPageBytes;
                                            FastllmCudaCopyFromPinnedHostToDeviceAsync(dstGpu, runPinned, runBytes, ring.stream);
                                            pi = runEnd;
                                        }
                                    }
                                }
                                ring.Drain();
                            } catch (...) {
                                std::lock_guard<std::mutex> lock(errMu);
                                if (!flatErr) flatErr = std::current_exception();
                            }
                        });
                    }
                    for (auto &t : flatWorkers) {
                        if (t.joinable()) t.join();
                    }
                    if (flatErr) std::rethrow_exception(flatErr);
                }

                // Bind MTP Data wrappers, deferredTargetHidden, and 3-row QSA tail tensors per rank.
                for (size_t r = 0; r < rankCount; ++r) {
                    const int rankDev = RankDevice(r, ranks[r]);
                    FastllmCudaSetDevice(rankDev);
                    CudaPrefillReservationScope resScope(&ranks[r]->prefillReservation);

                    auto mtp = std::make_shared<MtpRuntimeState>();
                    mtp->attentionState.servingCache = ranks[r]->servingCache;
                    mtp->attentionState.causalServingCache = true;

                    for (int side = 0; side < 2; ++side) {
                        const auto &slot = mtpSlots[r][side];
                        Data &dst = (side == 0) ? mtp->key : mtp->value;
                        dst.dataType = slot.pool->dataType;
                        dst.UpdateUnitSize();
                        dst.isFake = false;
                        dst.directMemory = false;
                        dst.isKVCache = true;
                        dst.isPagedKVCache = true;
                        dst.isLinearAttention = false;
                        dst.pagedKVCacheData = slot.pool;
                        dst.pageLen = slot.pool->pageLen;
                        dst.pageIndex = slot.ids;
                        dst.lastPageLen = lastPageLen;
                        dst.dataDevice = DataDevice::CUDA;
                        dst.dataDeviceIds = {rankDev};
                        dst.cudaData = nullptr;
                        dst.cudaDataBorrowed = false;
                        dst.Resize({slot.localKvHeads, slot.pool->maxPages * slot.pool->pageLen, headDim});
                        dst.expansionDims = dst.dims;
                        dst.expansionSize = slot.pool->Count(0);
                        dst.expansionBytes = slot.pool->GetBytes();
                        dst.Resize({slot.localKvHeads, kvTok, headDim});
                    }

                    // deferredTargetHidden [1, 1, hcCount * embed_dim] FP32 on rankDev.
                    mtp->deferredTargetHidden.FreeSpace();
                    mtp->deferredTargetHidden.dataType = DataType::FLOAT32;
                    mtp->deferredTargetHidden.UpdateUnitSize();
                    mtp->deferredTargetHidden.Resize({1, 1, model->hcCount * model->embed_dim});
                    mtp->deferredTargetHidden.Allocate();
                    Check(mtp->deferredTargetHidden.GetBytes() == hidBytes, "qwen4_ssd_import_mtp_hid_bytes");
                    std::memcpy(mtp->deferredTargetHidden.cpuData, specBuf.data() + hidOff, hidBytes);
                    mtp->deferredTargetHidden.ToDevice(DataDevice::CUDA, std::vector<int>{rankDev});
                    mtp->deferredPosition.clear();
                    if (specObj["deferred_position"].is_array()) {
                        for (const auto &v : specObj["deferred_position"].array_items()) {
                            mtp->deferredPosition.push_back(v.int_value());
                        }
                    } else if (specObj["deferred_position"].is_number()) {
                        mtp->deferredPosition.push_back(specObj["deferred_position"].int_value());
                    }
                    if (hasMm && !scalarMediaDecode && mtp->deferredPosition.size() == 1) {
                        const int p = mtp->deferredPosition[0];
                        mtp->deferredPosition = {p, p, p};
                    } else if ((!hasMm || scalarMediaDecode) && mtp->deferredPosition.size() == 3) {
                        mtp->deferredPosition.resize(1);
                    }
                    mtp->hasDeferredTargetHidden = true;

                    // MTP 3-row QSA tail keys & positions.
                    if (tailRows > 0) {
                        std::vector<float> tkVec(tkBytes / sizeof(float));
                        std::memcpy(tkVec.data(), specBuf.data() + tkOff, tkBytes);
                        auto tk = std::make_shared<Data>(DataType::FLOAT32,
                                                         std::vector<int>{tailRows, model->indexerHeadDim}, tkVec);
                        tk->ToDevice(DataDevice::CUDA, std::vector<int>{rankDev});
                        mtp->attentionState.indexerTailKeyTensors[model->block_cnt] = std::move(tk);

                        std::vector<float> tpVec(tpBytes / sizeof(float));
                        std::memcpy(tpVec.data(), specBuf.data() + tpOff, tpBytes);
                        std::vector<int> effectiveTailPosDims = tailPosDims;
                        if (hasMm && !scalarMediaDecode && effectiveTailPosDims.size() == 1 && effectiveTailPosDims[0] == tailRows) {
                            std::vector<float> expanded(size_t(tailRows) * 3);
                            for (int row = 0; row < tailRows; ++row) {
                                expanded[row * 3 + 0] = tpVec[row];
                                expanded[row * 3 + 1] = tpVec[row];
                                expanded[row * 3 + 2] = tpVec[row];
                            }
                            tpVec.swap(expanded);
                            effectiveTailPosDims = {tailRows, 3};
                        }
                        auto tp = std::make_shared<Data>(DataType::FLOAT32, effectiveTailPosDims, tpVec);
                        tp->ToDevice(DataDevice::CUDA, std::vector<int>{rankDev});
                        mtp->attentionState.indexerTailPositionTensors[model->block_cnt] = std::move(tp);
                    }
                    mtp->attentionState.hasMultimodalInput = hasMm;
                    mtp->attentionState.scalarMediaDecode = scalarMediaDecode;
                    if (ranks[r]->servingCache->mtp.first->auxiliaryPages) {
                        Qwen4BindPagedIndex(mtp->key, kvTok,
                            int64_t(model->max_positions) + ranks[r]->servingCache->verifyLookahead,
                            mtp->attentionState.indexerBlockKeyTensors[model->block_cnt]);
                    }
                    rankSnaps[r]->state.mtpState = std::move(mtp);
                    rankSnaps[r]->state.mtpDisabled = false;
                }
            }
        } else if (specKind == "dflash2" && serverHasDFlash && specBytes > 0 &&
                   specObj["draft_identity"].string_value() == draftIdentity) {
            auto *dflashRt = ranks[0]->dflash.get();
            if (dflashRt && dflashRt->BoundDevice() >= 0) {
                AlignedBuf specBuf;
                specBuf.Ensure(specBytes);
                reader->ReadManyDirect({DiskPrefixCache::ReadSession::DirectRequest{
                    state["speculative_chunks"], specBytes, specBuf.data(), specBuf.capacity()}});
                const int dDev = dflashRt->BoundDevice();
                const int dLayers = specObj["layers"].int_value();
                const int dKvHeads = specObj["kv_heads"].int_value();
                const int dSavedTok = specObj["saved_tokens"].int_value();
                const int dHeadDim = specObj["head_dim"].int_value();
                const DataType dType = (specObj["dtype"].string_value() == "float32")
                    ? DataType::FLOAT32 : DataType::FLOAT16;
                FastllmCudaSetDevice(dDev);
                CudaPrefillReservationScope resScope(&ranks[0]->prefillReservation);
                auto mtp0 = std::make_shared<MtpRuntimeState>();
                mtp0->dflashSession = std::make_shared<QwenDFlashSession>();
                auto &dst = mtp0->dflashSession->proposal;
                dst.committedTokens = specObj["committed_tokens"].int_value();
                dst.draftKeyValues.resize(dLayers);
                const auto &lArr = specObj["kv_layers"].array_items();
                Check(int(lArr.size()) == dLayers, "qwen4_ssd_import_dflash_layers");
                for (int l = 0; l < dLayers; ++l) {
                    const size_t kOff = size_t(lArr[l]["k_offset"].number_value());
                    const size_t kBytes = size_t(lArr[l]["k_bytes"].number_value());
                    const size_t vOff = size_t(lArr[l]["v_offset"].number_value());
                    const size_t vBytes = size_t(lArr[l]["v_bytes"].number_value());
                    Check(kOff + kBytes <= specBuf.size() && vOff + vBytes <= specBuf.size(),
                          "qwen4_ssd_import_dflash_bounds");
                    auto loadD = [&](Data &t, size_t off, size_t bytes) {
                        t.FreeSpace();
                        t.dataType = dType;
                        t.UpdateUnitSize();
                        t.Resize({dKvHeads, dSavedTok, dHeadDim});
                        t.isKVCache = true;
                        t.ToDevice(DataDevice::CUDA, std::vector<int>{dDev}, false);
                        t.Allocate(false);
                        FastllmCudaCopyFromHostToDevice(t.cudaData, specBuf.data() + off, bytes);
                    };
                    loadD(dst.draftKeyValues[l].first, kOff, kBytes);
                    loadD(dst.draftKeyValues[l].second, vOff, vBytes);
                }
                rankSnaps[0]->state.mtpState = std::move(mtp0);
                rankSnaps[0]->state.mtpDisabled = false;
                for (size_t r = 1; r < rankCount; ++r) {
                    rankSnaps[r]->state.mtpState = std::make_shared<MtpRuntimeState>();
                    rankSnaps[r]->state.mtpDisabled = false;
                }
            }
        }

        // Sync every rank's copy stream and default stream before publishing snapshots.
        for (size_t r = 0; r < rankCount; ++r) {
            FastllmCudaSetDevice(RankDevice(r, ranks[r]));
            rings[r].Drain();
            FastllmCudaSyncCurrentThreadStream();
        }

        // Release V5 stream workers/FDs and log stream read throughput before publishing.
        if (reader->IsV5Stream()) reader->FinishV5Stream();

        // Commit page ownership (no rollback beyond this point) and publish atomically.
        allocGuard.Commit();
        totalReadBytes.fetch_add(reader->ReadBytesCount(), std::memory_order_relaxed);

        for (size_t r = 0; r < rankCount; ++r) {
            std::lock_guard<std::mutex> pLock(ranks[r]->prefixCacheMutex);
            rankSnaps[r]->timestamp = ++ranks[r]->prefixSnapshotTimestamp;
            // Replace any stale identical snapshot if present.
            auto existing = ranks[r]->FindPrefixSnapshotLocked(
                rankSnaps[r]->tokens, length, length, rankSnaps[r]->state.prefixImages);
            if (!existing) {
                ranks[r]->prefixSnapshots.push_back(rankSnaps[r]);
            }
        }
        return true;
    }

    // ---- Shutdown & Drain ----
    void CloseAdmission() {
        admissionClosed.store(true, std::memory_order_release);
        writeCv.notify_all();
    }

    bool Wait(int timeoutMs) {
        if (!initialized) return true;
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(1, timeoutMs));
        {
            std::unique_lock<std::mutex> lock(writeMutex);
            if (!writeIdleCv.wait_until(lock, deadline, [this]() {
                    return writeQueue.empty() && !writeWorkerBusy &&
                           commitsInflight.load(std::memory_order_acquire) == 0;
                })) {
                return false;
            }
        }
        std::string err;
        if (store && !store->DrainPending(err)) {
            std::fprintf(stderr, "[Prefix SSD] Qwen4 store drain error: %s\n", err.c_str());
            return false;
        }
        if (imageStore && !imageStore->DrainPending(err)) {
            std::fprintf(stderr, "[Prefix SSD] Qwen4 image store drain error: %s\n", err.c_str());
            return false;
        }
        if (admissionClosed.load(std::memory_order_acquire)) {
            PrefixCacheInfo(
                "[Prefix SSD] Qwen4 drain complete: state=SHUTDOWN_CLEAN submitted=%llu durable=%llu failed=%llu "
                "restore_hits=%llu restore_misses=%llu restore_failures=%llu image_hits=%llu image_saves=%llu.\n",
                (unsigned long long)commitsSubmitted.load(),
                (unsigned long long)commitsDurable.load(),
                (unsigned long long)commitsFailed.load(),
                (unsigned long long)restoreHits.load(),
                (unsigned long long)restoreMisses.load(),
                (unsigned long long)restoreFailures.load(),
                (unsigned long long)imageHits.load(),
                (unsigned long long)imageSaves.load());
        }
        return true;
    }

    void Stop() {
        bool expected = false;
        if (!shutdownStarted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
        if (model->threadTpState) {
            model->threadTpState->reclaimPersistentLeases = nullptr;
        }
        CloseAdmission();
        // Release all read pins before draining.
        std::map<ResponseContext *, std::shared_ptr<DiskPrefixCache::ReadSession>> holds;
        {
            std::lock_guard<std::mutex> lock(readMutex);
            for (auto &kv : readTickets) {
                if (kv.second) kv.second->cancelled.store(true, std::memory_order_release);
            }
            readTickets.clear();
            readQueue.clear();
            holds.swap(requestHolds);
        }
        holds.clear();

        // Drain queued writes BEFORE setting stopping=true so pending commits finish cleanly!
        const int drainMs = EnvInt("FASTLLM_PREFIX_CACHE_DRAIN_TIMEOUT_MS", kDefaultDrainTimeoutMs);
        const bool drained = Wait(drainMs);
        abortExport.store(true, std::memory_order_release);
        stopping.store(true, std::memory_order_release);
        writeCv.notify_all();
        readCv.notify_all();
        if (writeThread.joinable()) writeThread.join();
        if (readThread.joinable()) readThread.join();

        {
            std::lock_guard<std::mutex> lock(writeMutex);
            writeQueue.clear();
            exportStates.clear();
            restoredParents.clear();
            pendingKeys.clear();
        }

        if (initialized) {
            Qwen4CudaDeviceGuard devGuard;
            for (size_t r = 0; r < copyStreams.size(); ++r) {
                if (r < copyStreamDevices.size()) {
                    FastllmCudaSetDevice(copyStreamDevices[r]);
                }
                if (r < rankImportEvents.size()) {
                    for (int h = 0; h < 2; ++h) {
                        if (rankImportEvents[r][h]) {
                            FastllmCudaEventDestroy(rankImportEvents[r][h]);
                            rankImportEvents[r][h] = nullptr;
                        }
                    }
                }
                if (copyStreams[r]) {
                    FastllmCudaStreamDestroy(copyStreams[r]);
                    copyStreams[r] = nullptr;
                }
            }
            rankImportEvents.clear();
            copyStreams.clear();
            for (void *&ptr : rankImportPinned) {
                if (ptr) { FastllmCudaHostFreeSafe(ptr); ptr = nullptr; }
            }
            rankImportPinned.clear();
            if (exportPinned) { FastllmCudaHostFreeSafe(exportPinned); exportPinned = nullptr; }
            if (importPinned) { FastllmCudaHostFreeSafe(importPinned); importPinned = nullptr; }
            std::fprintf(stderr,
                "[Prefix SSD] Qwen4 write-shutdown: state=%s submitted=%llu durable=%llu failed=%llu "
                "restore_hits=%llu restore_misses=%llu image_hits=%llu image_saves=%llu.\n",
                drained ? "SHUTDOWN_CLEAN" : "SHUTDOWN_TIMEOUT",
                (unsigned long long)commitsSubmitted.load(),
                (unsigned long long)commitsDurable.load(),
                (unsigned long long)commitsFailed.load(),
                (unsigned long long)restoreHits.load(),
                (unsigned long long)restoreMisses.load(),
                (unsigned long long)imageHits.load(),
                (unsigned long long)imageSaves.load());
            std::fflush(stderr);
        }
        imageStore.reset();
        store.reset();
    }

    std::string Stats() const {
        Json obj = Json::object{
            {"model_family", "qwen4_exp"},
            {"enabled", initialized},
            {"store", DiskPrefixV5Enabled() ? "v5" : "v4"},
            {"identity", storeIdentity},
            {"indexer_dtype", runtimeIndexerDtype},
            {"commits_submitted", double(commitsSubmitted.load())},
            {"commits_durable", double(commitsDurable.load())},
            {"commits_failed", double(commitsFailed.load())},
            {"writes_skipped", double(writesSkipped.load())},
            {"restore_hits", double(restoreHits.load())},
            {"restore_misses", double(restoreMisses.load())},
            {"restore_failures", double(restoreFailures.load())},
            {"image_hits", double(imageHits.load())},
            {"image_saves", double(imageSaves.load())},
            {"written_bytes", double(totalWrittenBytes.load())},
            {"read_bytes", double(totalReadBytes.load())},
        };
        return obj.dump();
    }
};

void Qwen4ExpModel::InitPersistentPrefixCacheOnCreate() {
    if (threadTpRank >= 0) return;
    const char *dir = std::getenv("FASTLLM_PREFIX_CACHE_DIR");
    if (!dir || !dir[0]) return;
    persistentPrefixCache = std::make_shared<Qwen4PersistentCache>(this);
}

void Qwen4ExpModel::StopPersistentPrefixCache() {
    if (persistentPrefixCache) {
        persistentPrefixCache->Stop();
        persistentPrefixCache.reset();
    }
}

void Qwen4ExpModel::InitializePersistentPrefixCache() {
    if (persistentPrefixCache) persistentPrefixCache->Ensure();
}

void Qwen4ExpModel::PreparePersistentPrefixCache(ResponseContext *context) {
    if (persistentPrefixCache) persistentPrefixCache->Prepare(context);
}

bool Qwen4ExpModel::PersistentPrefixRestorePending(const ResponseContext *context) const {
    return persistentPrefixCache ? persistentPrefixCache->Pending(context) : false;
}

void Qwen4ExpModel::ResetPersistentPrefixRestore(ResponseContext *context) {
    basellm::ResetPersistentPrefixRestore(context);
    if (persistentPrefixCache) persistentPrefixCache->ResetRestore(context);
}

void Qwen4ExpModel::OnPersistentPrefixRestored(ResponseContext *context) {
    if (persistentPrefixCache) persistentPrefixCache->Restored(context);
}

bool Qwen4ExpModel::WaitPersistentPrefixCache(int timeoutMs) {
    return persistentPrefixCache ? persistentPrefixCache->Wait(timeoutMs) : true;
}

void Qwen4ExpModel::ClosePersistentPrefixAdmission() {
    if (persistentPrefixCache) persistentPrefixCache->CloseAdmission();
}

std::string Qwen4ExpModel::PersistentPrefixCacheStatistics() const {
    return persistentPrefixCache ? persistentPrefixCache->Stats() : "{}";
}

void Qwen4ExpModel::NotifyPersistentPrefixCreated(ResponseContext *context) {
    if (persistentPrefixCache) persistentPrefixCache->Created(context);
}

void Qwen4ExpModel::NotifyPersistentPrefixRemoved(ResponseContext *context) {
    if (persistentPrefixCache) {
        persistentPrefixCache->Removed(context);
        if (!threadTpState) {
            std::lock_guard<std::mutex> guard(stateMutex);
            if (requestStates.empty()) {
                persistentPrefixCache->NotifyDecodeActivity(false);
            }
        }
    }
}

void Qwen4ExpModel::NotifyPersistentPrefixDecodeActivity(bool active) {
    if (persistentPrefixCache) persistentPrefixCache->NotifyDecodeActivity(active);
}

void Qwen4ExpModel::ReleaseStalePersistentHold(ResponseContext *context) {
    if (persistentPrefixCache) persistentPrefixCache->ReleaseHold(context);
}

void Qwen4ExpModel::CapturePersistentPrefixSnapshot(
        ResponseContext *context, const std::shared_ptr<PrefixSnapshot> &snapshot, bool promptEnd) {
    if (persistentPrefixCache) persistentPrefixCache->Capture(context, snapshot, promptEnd);
}

size_t Qwen4ExpModel::LoadPersistentImageEmbedding(
        const std::string &key, size_t expected, std::vector<float> &output) {
    return persistentPrefixCache ? persistentPrefixCache->LoadImage(key, expected, output) : 0;
}

void Qwen4ExpModel::SavePersistentImageEmbedding(
        const std::string &key, const float *data, size_t count) {
    if (persistentPrefixCache) persistentPrefixCache->SaveImage(key, data, count);
}

bool Qwen4ExpModel::ReclaimPersistentPrefixWriteLeases() {
    return persistentPrefixCache ? persistentPrefixCache->ReclaimWriteLeases() : false;
}

#else
struct Qwen4ExpModel::Qwen4PersistentCache {};
void Qwen4ExpModel::InitPersistentPrefixCacheOnCreate() {}
void Qwen4ExpModel::StopPersistentPrefixCache() {}
void Qwen4ExpModel::InitializePersistentPrefixCache() {}
void Qwen4ExpModel::PreparePersistentPrefixCache(ResponseContext *) {}
bool Qwen4ExpModel::PersistentPrefixRestorePending(const ResponseContext *) const { return false; }
void Qwen4ExpModel::ResetPersistentPrefixRestore(ResponseContext *context) {
    basellm::ResetPersistentPrefixRestore(context);
}
void Qwen4ExpModel::OnPersistentPrefixRestored(ResponseContext *) {}
bool Qwen4ExpModel::WaitPersistentPrefixCache(int) { return true; }
void Qwen4ExpModel::ClosePersistentPrefixAdmission() {}
std::string Qwen4ExpModel::PersistentPrefixCacheStatistics() const { return "{}"; }
void Qwen4ExpModel::NotifyPersistentPrefixCreated(ResponseContext *) {}
void Qwen4ExpModel::NotifyPersistentPrefixRemoved(ResponseContext *) {}
void Qwen4ExpModel::ReleaseStalePersistentHold(ResponseContext *) {}
void Qwen4ExpModel::CapturePersistentPrefixSnapshot(
        ResponseContext *, const std::shared_ptr<PrefixSnapshot> &, bool) {}
size_t Qwen4ExpModel::LoadPersistentImageEmbedding(const std::string &, size_t, std::vector<float> &) { return 0; }
void Qwen4ExpModel::SavePersistentImageEmbedding(const std::string &, const float *, size_t) {}
bool Qwen4ExpModel::ReclaimPersistentPrefixWriteLeases() { return false; }
void Qwen4ExpModel::NotifyPersistentPrefixDecodeActivity(bool) {}
#endif

std::map<std::string, std::string> Qwen4ExpModel::GetCacheCapacityObservation() {
    RequestStatusFields fields;
    const auto stampBegin = [&](const std::string &tier) {
        fields[tier + "_sample_begin_ns"] = std::to_string(RequestStatusNowNs());
    };
    const auto stampEnd = [&](const std::string &tier) {
        fields[tier + "_sample_end_ns"] = std::to_string(RequestStatusNowNs());
        fields[tier + "_sample_unix_ns"] = std::to_string(RequestStatusWallNs());
    };
    fields["capacity_scope"] = "shared_model_pools";
    fields["capacity_consistency"] = "independent_tier_samples";

    // L1 GPU paged KV pool capacity across active TP ranks & full-attention layers.
    stampBegin("l1");
    std::vector<Qwen4ExpModel *> ranks;
    if (threadTpState && !threadTpState->ranks.empty()) {
        for (const auto &r : threadTpState->ranks) {
            if (r) ranks.push_back(r.get());
        }
    } else {
        ranks.push_back(this);
    }
    std::vector<PagedCacheManager *> managers;
    std::set<PagedCacheManager *> seen;
    bool layoutReady = !ranks.empty();
    for (int l = 0; l < block_cnt && layoutReady; ++l) {
        if (IsLinearAttentionLayer(l)) continue;
        for (auto *r : ranks) {
            if (!r->IsActiveFullAttentionLayer(l)) continue;
            if (!r->servingCache || l >= int(r->servingCache->layers.size()) ||
                !r->servingCache->layers[l].first || !r->servingCache->layers[l].second) {
                layoutReady = false;
                break;
            }
            for (PagedCacheManager *mgr : {r->servingCache->layers[l].first.get(),
                                           r->servingCache->layers[l].second.get()}) {
                if (mgr && seen.insert(mgr).second) managers.push_back(mgr);
            }
        }
    }
    if (!layoutReady || managers.empty()) {
        fields["l1_capacity_state"] = "unavailable";
    } else {
        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(managers.size());
        bool busy = false;
        for (auto *mgr : managers) {
            locks.emplace_back(mgr->pageIndexLocker, std::try_to_lock);
            if (!locks.back().owns_lock()) {
                busy = true;
                break;
            }
        }
        if (busy) {
            fields["l1_capacity_state"] = "busy";
        } else {
            std::vector<L1CapacityPageSample> samples;
            samples.reserve(managers.size());
            for (auto *mgr : managers) {
                L1CapacityPageSample sample;
                sample.total = std::max(0, mgr->maxPages);
                sample.ready = std::max(0, mgr->FreePageCount());
                sample.empty = mgr->freePages.size();
                sample.pageLen = std::max(0, mgr->pageLen);
                sample.bytes = mgr->GetBytes();
                samples.push_back(sample);
            }
            const auto capacity = L1CapacityFields(samples);
            fields.insert(capacity.begin(), capacity.end());
            fields["l1_snapshot_consistency"] = "all_required_pool_locks_held";
            fields["l1_used_scope"] = "allocated_or_retained_including_reserve";
            fields["l1_available_scope"] = "empty_pages_only";
        }
    }
    stampEnd("l1");

    // Qwen4 uses direct GPU L1 + persistent SSD V5 (no host L2 spill pool).
    stampBegin("l2");
    fields["l2_capacity_state"] = "disabled";
    stampEnd("l2");

    // SSD persistent prefix cache quota & real V5 physical usage.
    stampBegin("ssd");
#if defined(FASTLLM_DISK_PREFIX_CACHE) && defined(USE_CUDA)
    if (!persistentPrefixCache) {
        fields["ssd_capacity_state"] = "disabled";
    } else if (!persistentPrefixCache->initialized || !persistentPrefixCache->store) {
        fields["ssd_capacity_state"] = "initializing";
    } else {
        try {
            const auto capacity = persistentPrefixCache->store->CapacityObservation();
            fields["ssd_capacity_state"] = capacity["state"].string_value();
            if (fields["ssd_capacity_state"] == "ready" ||
                fields["ssd_capacity_state"] == "capacity_unavailable") {
                const uint64_t physical = std::stoull(capacity["physical_bytes"].string_value());
                const uint64_t limit = std::stoull(capacity["limit_bytes"].string_value());
                ByteCapacityFields(fields, "ssd", physical, limit);
                fields["ssd_accounting"] = capacity["accounting"].string_value();
                fields["ssd_inflight_bytes"] = capacity["inflight_bytes"].string_value();
            }
        } catch (const std::exception &) {
            fields["ssd_capacity_state"] = "unavailable";
        }
    }
#else
    fields["ssd_capacity_state"] = "disabled";
#endif
    stampEnd("ssd");
    return fields;
}
