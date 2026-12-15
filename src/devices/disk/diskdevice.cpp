#include "devices/disk/diskdevice.h"
#include "disk-weight-buffer-pool.h"
#include "disk-moe-replacement-cost.h"
#include "devices/cpu/deepseekv41-reference-math.h"
#include "blocks/baseblock.h"
#include "gguf.h"
#include "devices/cpu/computeutils.h"
#include "utils.h"
#include "utils/autotune.h"
#include "devices/moe_frequency_policy.h"
#include "devices/moe_decode_scheduler.h"
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <cctype>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#ifdef __aarch64__
#include <arm_neon.h>
#endif

#ifdef USE_CUDA
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/fastllm-cuda.cuh"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include "disk-moe-handoff.h"
#endif
#endif

namespace fastllm {
    static thread_local std::vector<int> diskMoeCudaDevices;
    DiskMoeCudaDeviceScope::DiskMoeCudaDeviceScope(const std::vector<int> &devices)
        : previous(std::move(diskMoeCudaDevices)) { diskMoeCudaDevices = devices; }
    DiskMoeCudaDeviceScope::~DiskMoeCudaDeviceScope() {
        diskMoeCudaDevices = std::move(previous);
    }
#ifdef USE_NUMAS
    static void ReleaseDiskCompact(const Data *weight);
    static void AddDiskCompactStats(DiskMoeCacheStats &stats);
    static void TrimDiskCompact();
#endif
#ifdef USE_CUDA
    extern void DoCudaMergeMOEFromCPU(Data &input, Data &output, Data &index, Data &score,
                                      Data &w1, Data &w2, Data &w3,
                                      Data **weights, Data **biass, float sharedScale,
                                      bool setZero, const std::unordered_set<int> &experts,
                                      bool isCrossSwiglu, MoeGateType gateType,
                                      bool deepSeekV4Mode = false,
                                      float swigluLimit = 0.0f,
                                      int activationQuantBlock = 128, bool quantizeSharedExpert = false,
                                      bool cacheAdmission = true);
#endif

    DiskDevice::DiskDevice() {
        this->deviceType = "disk";
        this->ops["Linear"] = (BaseOperator*)(new DiskLinearOp());
        this->ops["Embedding"] = (BaseOperator*)(new DiskEmbeddingOp(false));
        this->ops["EmbeddingDirect"] = (BaseOperator*)(new DiskEmbeddingOp(true));
        this->ops["MergeMOE"] = (BaseOperator*)(new DiskMergeMOE());
        this->ops["KimiK3RoutedExperts"] =
            (BaseOperator*)(new DiskKimiK3RoutedExpertsOp());
    }

    bool DiskDevice::Malloc(void **ret, size_t size) {
        *ret = (void*)new uint8_t[size];
        return true;
    }

    bool DiskDevice::Free(void *ret) {
        delete[] (uint8_t*)ret;
        return true;
    }

    bool DiskDevice::CopyDataToCPU(void *dst, void *src, size_t size) {
        if (dst != src && dst != nullptr && src != nullptr) {
            memcpy(dst, src, size);
        }
        return true;
    }

    bool DiskDevice::CopyDataFromCPU(void *dst, void *src, size_t size) {
        if (dst != src && dst != nullptr && src != nullptr) {
            memcpy(dst, src, size);
        }
        return true;
    }

    static size_t DiskPartCount(const DiskWeightPart &part) {
        size_t count = 1;
        for (int dim : part.dims) {
            count *= dim;
        }
        return count;
    }

    static bool ParseEnvFlag(const char *env, bool defaultValue) {
        if (env == nullptr) {
            return defaultValue;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (value == "0" || value == "false" || value == "off") {
            return false;
        }
        if (value == "1" || value == "true" || value == "on") {
            return true;
        }
        return defaultValue;
    }

    static bool DiskMoeGpuPrefillEnabled() {
        static const bool enabled = ParseEnvFlag(std::getenv("FT_GPU_PREFILL"), true);
        return enabled;
    }

    static int DiskMoeGpuPrefillMinTokens() {
        static int minTokens = []() {
            const char *env = std::getenv("FASTLLM_DISK_MOE_GPU_PREFILL_MIN_TOKENS");
            int v = env == nullptr ? 32 : atoi(env);
            return std::max(1, v);
        }();
        return minTokens;
    }

    static thread_local bool diskExpertRead = false;

    struct DiskExpertReadScope {
        bool previous = diskExpertRead;
        DiskExpertReadScope() { diskExpertRead = true; }
        ~DiskExpertReadScope() { diskExpertRead = previous; }
    };

    static bool DiskDirectIoEnabled() {
#ifndef O_DIRECT
        return false;
#else
        // A bounded expert cache should not create another unbounded copy in
        // the OS page cache. An explicit I/O override still takes precedence.
        return ParseEnvFlag(std::getenv("FASTLLM_DISK_DIRECT_IO"),
                           diskExpertRead && (GetMoeCpuCacheBytes() || GetMoeCudaCacheBytes()));
#endif
    }

    static int DiskMoeLoadThreads() {
        static int threads = []() {
            const char *env = std::getenv("FASTLLM_DISK_MOE_LOAD_THREADS");
            int v = env == nullptr ? (DiskDirectIoEnabled() ? 2 : 4) : atoi(env);
            return std::max(1, v);
        }();
        return threads;
    }

    enum class DiskReadKind { Weight, Embedding };

    static void DiskReadFailure(DiskReadKind kind, const std::string &message) {
        if (kind == DiskReadKind::Embedding) throw DiskEmbeddingReadError(message);
        ErrorInFastLLM(message);
    }

    class DiskFileCache {
    public:
        ~DiskFileCache() {
            for (auto &it : fds) {
                close(it.second);
            }
            for (auto &it : directFds) {
                close(it.second);
            }
        }

        int Get(const std::string &fileName, bool direct = false, DiskReadKind kind = DiskReadKind::Weight) {
            std::lock_guard<std::mutex> guard(locker);
            int flags = O_RDONLY;
#ifdef O_DIRECT
            if (direct) {
                flags |= O_DIRECT;
            }
#else
            direct = false;
#endif
            auto &cache = direct ? directFds : fds;
            auto it = cache.find(fileName);
            if (it != cache.end()) {
                return it->second;
            }
            int fd;
            do { fd = open(fileName.c_str(), flags); } while (fd < 0 && errno == EINTR);
            if (fd < 0) {
                const int err = errno;
                DiskReadFailure(kind, "Disk device can't open weight file: " + fileName +
                                      ", errno = " + std::to_string(err));
            }
            cache[fileName] = fd;
            return fd;
        }

    private:
        std::mutex locker;
        std::unordered_map<std::string, int> fds;
        std::unordered_map<std::string, int> directFds;
    };

    static DiskFileCache &GetDiskFileCache() {
        static DiskFileCache cache;
        return cache;
    }

    class DiskDirectScratch {
    public:
        ~DiskDirectScratch() {
            free(buffer);
        }

        uint8_t *Acquire(size_t bytes) {
            if (inUse || bytes > 4 * 1024 * 1024) {
                return nullptr;
            }
            if (bytes > capacity) {
                free(buffer);
                buffer = nullptr;
                capacity = 0;
                void *ptr = nullptr;
                if (posix_memalign(&ptr, 4096, bytes) != 0) {
                    return nullptr;
                }
                buffer = (uint8_t*)ptr;
                capacity = bytes;
            }
            inUse = true;
            return buffer;
        }

        void Release() {
            inUse = false;
        }

    private:
        uint8_t *buffer = nullptr;
        size_t capacity = 0;
        bool inUse = false;
    };

    static thread_local DiskDirectScratch diskDirectScratch;

    class DiskDirectRange {
    public:
        DiskDirectRange(const DiskWeightPart &part, uint64_t offset, uint64_t bytes,
                        bool allowScratch = true, uint8_t *readBuffer = nullptr,
                        DiskReadKind kind = DiskReadKind::Weight) {
            if (part.fileOffset < 0 || offset > part.bytes || !bytes || bytes > part.bytes - offset)
                DiskReadFailure(kind, "Disk direct read range is invalid: " + part.fileName);
            const uint64_t alignment = 4096;
            const uint64_t maxFileOffset = (uint64_t)std::numeric_limits<off_t>::max();
            if (uint64_t(part.fileOffset) > maxFileOffset || offset > maxFileOffset - part.fileOffset ||
                bytes > maxFileOffset - part.fileOffset - offset)
                DiskReadFailure(kind, "Disk direct read file offset is too large: " + part.fileName);
            uint64_t absoluteOffset = (uint64_t)part.fileOffset + offset;
            uint64_t alignedOffset = absoluteOffset / alignment * alignment;
            prefixBytes = (size_t)(absoluteOffset - alignedOffset);
            if (bytes > std::numeric_limits<size_t>::max() - prefixBytes - (alignment - 1))
                DiskReadFailure(kind, "Disk direct read range is too large: " + part.fileName);
            size_t requiredBytes = prefixBytes + (size_t)bytes;
            const int fd = GetDiskFileCache().Get(part.fileName, true, kind);
            bufferBytes = (requiredBytes + alignment - 1) / alignment * alignment;
            buffer = readBuffer ? readBuffer : (allowScratch ? diskDirectScratch.Acquire(bufferBytes) : nullptr);
            if (readBuffer) {
                usesExternalBuffer = true;
            } else if (buffer != nullptr) {
                usesScratch = true;
            } else {
                void *ptr = nullptr;
                if (posix_memalign(&ptr, alignment, bufferBytes) != 0 || !ptr)
                    DiskReadFailure(kind, "Disk direct read buffer allocation failed.");
                buffer = (uint8_t*)ptr;
            }

            size_t done = 0;
            while (done < requiredBytes) {
                ssize_t ret = pread(fd, buffer + done, bufferBytes - done,
                                    (off_t)(alignedOffset + done));
                if (ret < 0 && errno == EINTR) continue;
                if (ret <= 0) {
                    const int err = ret < 0 ? errno : 0;
                    ReleaseBuffer();
                    DiskReadFailure(kind, std::string(err ? "Disk direct read failed: " : "Disk direct read EOF: ") +
                        part.fileName + ", offset = " + std::to_string(alignedOffset + done) +
                        (err ? ", errno = " + std::to_string(err) : ""));
                }
                done += (size_t)ret;
            }
        }

        ~DiskDirectRange() {
            ReleaseBuffer();
        }

        uint8_t *Get() const {
            return buffer == nullptr ? nullptr : buffer + prefixBytes;
        }

    private:
        void ReleaseBuffer() {
            if (buffer == nullptr) {
                return;
            }
            if (usesScratch) {
                diskDirectScratch.Release();
            } else if (!usesExternalBuffer) {
                free(buffer);
            }
            buffer = nullptr;
        }

        uint8_t *buffer = nullptr;
        size_t bufferBytes = 0;
        size_t prefixBytes = 0;
        bool usesScratch = false;
        bool usesExternalBuffer = false;
    };

    class DiskExpertReadBatch;
    static thread_local DiskExpertReadBatch *diskExpertReadBatch = nullptr;

    // Gate/up and down may have different destination layouts while their
    // source payloads (or scales) are consecutive. Share only exact runs;
    // never bridge gaps or read other experts just to enlarge a request.
    class DiskExpertReadBatch {
        struct Run {
            DiskWeightPart part;
            std::unique_ptr<DiskDirectRange> data;
            size_t bufferOffset;
        };
        // A bounded, reusable mapping avoids both heap fragmentation among
        // cached weights and faulting a new large temporary for every expert.
        struct Scratch {
            uint8_t *buffer = nullptr;
            size_t capacity = 0;
            bool inUse = false;
            ~Scratch() { if (buffer) munmap(buffer, capacity); }
            uint8_t *Acquire(size_t bytes) {
                if (!bytes || inUse) return nullptr;
                if (bytes > capacity) {
                    if (buffer) munmap(buffer, capacity);
                    buffer = nullptr;
                    capacity = 0;
                    void *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (ptr == MAP_FAILED) return nullptr;
                    buffer = (uint8_t*)ptr;
                    capacity = bytes;
                }
                inUse = true;
                return buffer;
            }
        };
        static Scratch &GetScratch() { static thread_local Scratch scratch; return scratch; }
        std::vector<Run> runs;
        DiskExpertReadBatch *previous;
        uint8_t *readBuffer = nullptr;
    public:
        DiskExpertReadBatch(const Data &gate, const Data &down)
            : previous(diskExpertReadBatch) {
            if (DiskDirectIoEnabled()) {
                constexpr uint64_t limit = 32ULL << 20;
                std::vector<DiskWeightPart> parts;
                for (const Data *weight : {&gate, &down}) {
                    for (const auto &part : weight->diskWeightParts) {
                        if (part.fileOffset >= 0 && part.bytes && part.bytes <= limit &&
                            part.bytes <= uint64_t(std::numeric_limits<off_t>::max()) -
                                uint64_t(part.fileOffset)) parts.push_back(part);
                    }
                }
                std::sort(parts.begin(), parts.end(), [](const auto &a, const auto &b) {
                    return a.fileName != b.fileName ? a.fileName < b.fileName : a.fileOffset < b.fileOffset;
                });
                uint64_t stagedBytes = 0;
                for (size_t first = 0; first < parts.size();) {
                    DiskWeightPart run = parts[first];
                    size_t next = first + 1;
                    while (next < parts.size() && parts[next].fileName == run.fileName &&
                           uint64_t(parts[next].fileOffset) == uint64_t(run.fileOffset) + run.bytes &&
                           parts[next].bytes <= limit - run.bytes) {
                        run.bytes += parts[next++].bytes;
                    }
                    const uint64_t alignedBytes = (uint64_t(run.fileOffset) % 4096 + run.bytes + 4095) / 4096 * 4096;
                    if (next > first + 1 && alignedBytes <= limit - stagedBytes) {
                        runs.push_back({std::move(run), nullptr, (size_t)stagedBytes});
                        stagedBytes += alignedBytes;
                    }
                    first = next;
                }
                readBuffer = GetScratch().Acquire(stagedBytes);
                if (!readBuffer) runs.clear();
            }
            diskExpertReadBatch = this;
        }
        ~DiskExpertReadBatch() {
            diskExpertReadBatch = previous;
            if (readBuffer) GetScratch().inUse = false;
        }

        bool Read(const DiskWeightPart &part, uint64_t offset, uint64_t bytes, uint8_t *dst) {
            if (part.fileOffset < 0) return false;
            for (auto &run : runs) {
                if (part.fileName != run.part.fileName || part.fileOffset < run.part.fileOffset) continue;
                const uint64_t relative = uint64_t(part.fileOffset) - uint64_t(run.part.fileOffset);
                if (relative > run.part.bytes || offset > run.part.bytes - relative ||
                    bytes > run.part.bytes - relative - offset) continue;
                if (!run.data) run.data.reset(new DiskDirectRange(run.part, 0, run.part.bytes,
                                                                 false, readBuffer + run.bufferOffset));
                memcpy(dst, run.data->Get() + relative + offset, bytes);
                return true;
            }
            return false;
        }
    };

    static void ReadDiskPartRange(const DiskWeightPart &part, uint64_t offset,
                                  uint64_t bytes, uint8_t *dst, DiskReadKind kind = DiskReadKind::Weight,
                                  int cachedFd = -1) {
        const uint64_t maxOffset = std::numeric_limits<off_t>::max();
        if (offset > part.bytes || bytes > part.bytes - offset || part.fileOffset < 0 ||
            uint64_t(part.fileOffset) > maxOffset || offset > maxOffset - part.fileOffset ||
            bytes > maxOffset - part.fileOffset - offset)
            DiskReadFailure(kind, "Disk weight read range is out of bounds: " + part.fileName);
        if (bytes == 0) {
            return;
        }
        if (kind == DiskReadKind::Weight && diskExpertReadBatch && diskExpertReadBatch->Read(part, offset, bytes, dst)) return;
        if (DiskDirectIoEnabled()) {
            DiskDirectRange direct(part, offset, bytes, true, nullptr, kind);
            memcpy(dst, direct.Get(), bytes);
            return;
        }
        const int fd = cachedFd >= 0 ? cachedFd : GetDiskFileCache().Get(part.fileName, false, kind);
        uint64_t done = 0;
        while (done < bytes) {
            ssize_t ret = pread(fd, dst + done, bytes - done,
                                part.fileOffset + offset + done);
            if (ret < 0 && errno == EINTR) continue;
            if (ret <= 0) {
                const int err = ret < 0 ? errno : 0;
                DiskReadFailure(kind, std::string(err ? "Disk device read weight failed: " : "Disk device read EOF: ") +
                    part.fileName + ", offset = " + std::to_string(part.fileOffset + offset + done) +
                    (err ? ", errno = " + std::to_string(err) : ""));
            }
            done += ret;
        }
    }

    static void ReadDiskPartBytes(const DiskWeightPart &part, uint8_t *dst) {
        ReadDiskPartRange(part, 0, part.bytes, dst);
    }

    bool CopyDiskNVFP4Record(const Data &weight, uint8_t *destination) {
        if (!weight.isDiskWeight || weight.dataType != NVFP4_BLOCK_16_E4M3 ||
            weight.dims.size() != 2 || weight.blockK != 1 || weight.blockM != 16) return false;
        const size_t codes = GetNVFP4WeightBytes(weight.dims[0], weight.dims[1]);
        const size_t scales = GetNVFP4ScaleBytes(weight.dims[0], weight.dims[1], 1, 16);
        size_t dataBytes = 0, scaleBytes = 0;
        for (const auto &part : weight.diskWeightParts) {
            size_t offset;
            if (part.isScalePart) {
                if (part.scaleOffset != scaleBytes || part.bytes > scales - scaleBytes) return false;
                offset = codes + scaleBytes;
                scaleBytes += part.bytes;
            } else {
                if (part.sourceDataType != weight.dataType || part.bytes > codes - dataBytes) return false;
                offset = dataBytes;
                dataBytes += part.bytes;
            }
            if (!destination) continue;
            const int fd = GetDiskFileCache().Get(part.fileName);
            if (fd < 0) return false;
            for (size_t done = 0; done < part.bytes;) {
                const auto n = pread(fd, destination + offset + done, part.bytes - done,
                                         part.fileOffset + done);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) return false;
                done += n;
            }
        }
        return dataBytes == codes && scaleBytes == scales;
    }

    static float BF16ToFloat(uint16_t v) {
        uint32_t u = (uint32_t)v << 16;
        float ret;
        memcpy(&ret, &u, sizeof(ret));
        return ret;
    }

    static uint16_t FloatToBF16(float v) {
        uint32_t u;
        memcpy(&u, &v, sizeof(u));
        return (uint16_t)(u >> 16);
    }

    static void ConvertDiskPart(uint8_t *dst, DataType dstType,
                                const uint8_t *src, DataType srcType,
                                size_t count) {
        if (dstType == srcType) {
            size_t bytes = 0;
            if (dstType == DataType::FLOAT32) {
                bytes = count * sizeof(float);
            } else if (dstType == DataType::FLOAT16 || dstType == DataType::BFLOAT16) {
                bytes = count * sizeof(uint16_t);
            }
            if (bytes > 0) {
                memcpy(dst, src, bytes);
                return;
            }
        }

        if (dstType == DataType::FLOAT32) {
            float *out = (float*)dst;
            if (srcType == DataType::FLOAT16) {
                const uint16_t *in = (const uint16_t*)src;
                for (size_t i = 0; i < count; i++) {
                    out[i] = half_to_float(in[i]);
                }
                return;
            }
            if (srcType == DataType::BFLOAT16) {
                const uint16_t *in = (const uint16_t*)src;
                for (size_t i = 0; i < count; i++) {
                    out[i] = BF16ToFloat(in[i]);
                }
                return;
            }
        } else if (dstType == DataType::FLOAT16) {
            uint16_t *out = (uint16_t*)dst;
            if (srcType == DataType::FLOAT32) {
                const float *in = (const float*)src;
                for (size_t i = 0; i < count; i++) {
                    out[i] = float_to_half(in[i]);
                }
                return;
            }
            if (srcType == DataType::BFLOAT16) {
                const uint16_t *in = (const uint16_t*)src;
                size_t i = 0;
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
                for (; i + 7 < count; i += 8) {
                    uint16x8_t bf16 = vld1q_u16(in + i);
                    float32x4_t low = vreinterpretq_f32_u32(
                        vshll_n_u16(vget_low_u16(bf16), 16));
                    float32x4_t high = vreinterpretq_f32_u32(
                        vshll_n_u16(vget_high_u16(bf16), 16));
                    float16x8_t fp16 = vcombine_f16(vcvt_f16_f32(low),
                                                   vcvt_f16_f32(high));
                    vst1q_u16(out + i, vreinterpretq_u16_f16(fp16));
                }
#endif
                for (; i < count; i++) {
                    out[i] = float_to_half(BF16ToFloat(in[i]));
                }
                return;
            }
        } else if (dstType == DataType::BFLOAT16) {
            uint16_t *out = (uint16_t*)dst;
            if (srcType == DataType::FLOAT32) {
                const float *in = (const float*)src;
                for (size_t i = 0; i < count; i++) {
                    out[i] = FloatToBF16(in[i]);
                }
                return;
            }
            if (srcType == DataType::FLOAT16) {
                const uint16_t *in = (const uint16_t*)src;
                for (size_t i = 0; i < count; i++) {
                    out[i] = FloatToBF16(half_to_float(in[i]));
                }
                return;
            }
        }
        ErrorInFastLLM("Disk MoE unsupported weight dtype conversion.\n");
    }

    struct DiskWeightStorage {
        DiskWeightAllocation allocation;
        uint64_t paddingBytes = 0;
        size_t allocatedBytes = 0;
    };

    static uint64_t DiskWeightWorkspaceBudget(uint64_t budget = GetMoeCpuCacheBytes()) {
        // A full workspace costs at most 1/16 of the cache. Small caches
        // keep their original expert capacity and release buffers directly.
        return budget >= (1ULL << 30) ? (64ULL << 20) : 0;
    }

    static DiskWeightBufferPool &GetDiskWeightBufferPool() {
        static auto *pool = new DiskWeightBufferPool([] { return DiskWeightWorkspaceBudget(); });
        return *pool;
    }

    static size_t DiskHostPageSize() {
        static const long bytes = sysconf(_SC_PAGESIZE);
        return bytes > 0 ? static_cast<size_t>(bytes) : 4096;
    }

    static size_t DiskGGUFAllocationBytes(uint64_t payload) {
        constexpr size_t padding = 2 * 4096;
        const size_t page = DiskHostPageSize();
        AssertInFastLLM(payload <= std::numeric_limits<size_t>::max() - padding - (page - 1),
                        "Disk GGUF allocation is too large.\n");
        // mmap is already page aligned. One size for disk reads and GPU
        // demotions covers every file prefix and the final O_DIRECT sector.
        // Charge complete host pages, including on 16/64 KiB-page systems.
        return (payload + padding + page - 1) / page * page;
    }

    static DiskWeightAllocation AcquireDiskGGUFBuffer(size_t bytes) {
        auto buffer = GetDiskWeightBufferPool().Acquire(bytes, true);
        if (!buffer) {
            // Unpooled large records return pages directly, without leaving
            // megabytes in glibc arenas for a later global malloc_trim scan.
            // mmap already provides the alignment needed by direct I/O.
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            DiskWeightMappingCounters::maps.fetch_add(1, std::memory_order_relaxed);
#ifdef MADV_NOHUGEPAGE
            // Cache misses and GPU demotions allocate on the decode path.
            // Faulting THP here can synchronously compact memory for seconds,
            // including inside pread or MADV_POPULATE_WRITE. Keep these pooled
            // buffers on base pages even when the system THP policy is always;
            // long-lived NUMA weight allocations keep their own page policy.
            madvise(p, bytes, MADV_NOHUGEPAGE);
#endif
            buffer = DiskWeightAllocation(static_cast<uint8_t *>(p), DiskWeightDeleter{bytes});
        }
        return buffer;
    }

    static void PrepareDiskGGUFDownload(DiskWeightStorage &storage) {
        // Fault writable pages before entering CUDA. Faulting a fresh mmap
        // inside synchronous D2H can hold up unrelated tiny activation copies
        // in the driver's host-transfer path for several milliseconds.
#ifdef MADV_POPULATE_WRITE
        if (madvise(storage.allocation.get(), storage.allocatedBytes, MADV_POPULATE_WRITE) == 0) return;
#endif
        // Older kernels may reject MADV_POPULATE_WRITE. This storage is about
        // to be overwritten by the download, including these touched bytes.
        volatile uint8_t *p = storage.allocation.get();
        const size_t page = DiskHostPageSize();
        for (size_t i = 0; i < storage.allocatedBytes; i += page) p[i] = 0;
    }

    // The owning allocation includes aligned prefix/suffix space. Read the
    // complete O_DIRECT range into it. If file/destination prefixes differ,
    // shift the payload in-place instead of allocating another matrix-sized
    // scratch buffer. Preserve the previous projection's tail across either
    // kind of read when two projections share one destination tensor.
    static void ReadDiskPartToAlignedStorage(const DiskWeightPart &part, uint8_t *dst, bool preservePrefix) {
        constexpr size_t alignment = 4096;
        AssertInFastLLM(part.fileOffset >= 0 && part.bytes <=
            (uint64_t)std::numeric_limits<off_t>::max() - (uint64_t)part.fileOffset,
            "Disk expert aligned read range is invalid.\n");
        const size_t sourcePrefix = (uint64_t)part.fileOffset % alignment;
        const size_t prefix = (uintptr_t)dst % alignment;
        std::array<uint8_t, alignment> saved;
        if (preservePrefix && prefix) memcpy(saved.data(), dst - prefix, prefix);
        const size_t required = sourcePrefix + part.bytes;
        const size_t alignedBytes = (required + alignment - 1) / alignment * alignment;
        const int fd = GetDiskFileCache().Get(part.fileName, true);
        size_t done = 0;
        while (done < required) {
            ssize_t ret = pread(fd, dst - prefix + done, alignedBytes - done,
                part.fileOffset - sourcePrefix + done);
            if (ret < 0 && errno == EINTR) continue;
            AssertInFastLLM(ret > 0, "Disk expert aligned read failed: " + part.fileName + "\n");
            done += (size_t)ret;
        }
        if (sourcePrefix != prefix) memmove(dst, dst - prefix + sourcePrefix, part.bytes);
        if (preservePrefix && prefix) memcpy(dst - prefix, saved.data(), prefix);
    }

    static const uint8_t *ReadDiskGGUFPinned(const Data &weight, uint8_t *storage, size_t capacity) {
        DiskExpertReadScope scope;
        AssertInFastLLM(!weight.diskWeightParts.empty() && capacity >= weight.GetBytes() + 8192 &&
            uintptr_t(storage) % 4096 == 0, "Invalid disk GGUF pinned slot.\n");
        uint64_t total = 0;
        for (const auto &part : weight.diskWeightParts) {
            AssertInFastLLM(part.fileOffset >= 0 && total <= weight.GetBytes() &&
                part.bytes <= weight.GetBytes() - total, "Invalid disk GGUF part size.\n");
            total += part.bytes;
        }
        AssertInFastLLM(total == weight.GetBytes(), "Invalid disk GGUF record size.\n");
        const size_t prefix = uint64_t(weight.diskWeightParts[0].fileOffset) % 4096 / 2 * 2;
        auto *payload = storage + prefix;
        uint64_t offset = 0;
        for (const auto &part : weight.diskWeightParts) {
            if (DiskDirectIoEnabled()) ReadDiskPartToAlignedStorage(part, payload + offset, offset != 0);
            else ReadDiskPartBytes(part, payload + offset);
            offset += part.bytes;
        }
        return payload;
    }

    struct DiskNativeReadPlan {
        struct Range { const DiskWeightPart *part; uint64_t offset; };
        std::vector<Range> ranges;
        size_t prefix = 0, bytes = 0;

        explicit DiskNativeReadPlan(const Data &weight) {
            if (weight.dataType != NVFP4 || !weight.scales.empty() ||
                weight.dims.size() != 2 || weight.blockK <= 0 || weight.blockM <= 0 ||
                weight.GetBytes() < (1ULL << 20) || !DiskDirectIoEnabled()) return;
            const uint64_t payload = GetNVFP4WeightBytes(weight.dims[0], weight.dims[1]);
            uint64_t offset = 0;
            for (const auto &part : weight.diskWeightParts) {
                if (part.fileOffset < 0 || !part.bytes) { ranges.clear(); return; }
                if (part.bytes > weight.GetBytes() ||
                    (part.isScalePart ? part.scaleOffset > weight.GetBytes() - payload :
                                       offset > weight.GetBytes() - part.bytes)) {
                    ranges.clear(); return;
                }
                ranges.push_back({&part, part.isScalePart ? payload + part.scaleOffset : offset});
                if (!part.isScalePart) offset += part.bytes;
            }
            if (offset != payload && !(ranges.size() == 1 && offset == weight.GetBytes())) {
                ranges.clear(); return;
            }
            std::sort(ranges.begin(), ranges.end(), [](const auto &a, const auto &b) {
                return a.offset < b.offset;
            });
            uint64_t end = 0;
            for (const auto &range : ranges) {
                // Only a byte-for-byte, complete canonical record can bypass
                // the generic dtype conversion and split-part reader.
                if (range.offset != end || range.part->bytes > weight.GetBytes() - end ||
                    (!range.part->isScalePart && range.part->sourceDataType != NVFP4)) {
                    ranges.clear(); return;
                }
                end += range.part->bytes;
            }
            if (end != weight.GetBytes()) { ranges.clear(); return; }
            constexpr size_t alignment = 4096;
            prefix = uint64_t(ranges.front().part->fileOffset) % alignment;
            if (end > std::numeric_limits<size_t>::max() - 4 * alignment) {
                ranges.clear(); return;
            }
            bytes = (end + prefix + alignment - 1) / alignment * alignment + 2 * alignment - 1;
        }
    };

    static bool DiskGGUFUsesMappedStorage(const Data &weight) {
        if (weight.dataType != DATA_GGUF_FORMAT || weight.diskWeightParts.empty() ||
            weight.diskWeightParts[0].fileOffset < 0) return false;
        const int type = weight.ggmlType;
        return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K ||
            type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
            type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS ||
            type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
            type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q3_K;
    }

    static Data *LoadDiskWeight(const Data *weight, DiskWeightStorage *storage = nullptr) {
        AssertInFastLLM(weight != nullptr && weight->isDiskWeight,
                        "LoadDiskWeight expects a lazy disk weight.\n");
        auto guard = std::make_unique<Data>(weight->dataType);
        Data *loaded = guard.get();
        loaded->name = weight->name;
        loaded->isModelWeight = false;
        loaded->weightType = weight->weightType;
        loaded->tpLinearType = weight->tpLinearType;
        loaded->tpPackType = weight->tpPackType;
        loaded->perChannelAxis = weight->perChannelAxis;
        loaded->group = weight->group;
        loaded->groupCnt = weight->groupCnt;
        loaded->blockK = weight->blockK;
        loaded->blockM = weight->blockM;
        loaded->perChannelsConfigs = weight->perChannelsConfigs;
        loaded->scales = weight->scales;
        loaded->mins = weight->mins;
        loaded->zeros = weight->zeros;
        loaded->halfScales = weight->halfScales;
        loaded->isBasaltWeight = weight->isBasaltWeight;
        loaded->isGGUFData = weight->isGGUFData;
        loaded->ggmlType = weight->ggmlType;
        loaded->IsRepacked = weight->IsRepacked;
        loaded->disableGGUFRepack = weight->disableGGUFRepack;
        loaded->forceGGUFFp32Dequant = weight->forceGGUFFp32Dequant;
        if (weight->ggmlTensor != nullptr) {
            loaded->ggmlTensor = (void*)(new ggml_tensor());
            (*(ggml_tensor*)loaded->ggmlTensor) = (*(ggml_tensor*)weight->ggmlTensor);
        }
        loaded->Resize(weight->dims);

        if (weight->dataType == DataType::DATA_GGUF_FORMAT) {
            uint64_t bytes = 0;
            for (auto &part : weight->diskWeightParts) {
                bytes += part.bytes;
            }
            loaded->expansionSize = bytes;
            loaded->expansionBytes = bytes;
            DiskWeightAllocation allocation;
            if (storage && DiskGGUFUsesMappedStorage(*weight)) {
                constexpr uint64_t alignment = 4096;
                const uint64_t sourcePrefix = (uint64_t)weight->diskWeightParts[0].fileOffset % alignment;
                const uint64_t prefix = sourcePrefix / alignof(ggml_half) * alignof(ggml_half);
                const size_t allocatedBytes = DiskGGUFAllocationBytes(bytes);
                allocation = AcquireDiskGGUFBuffer(allocatedBytes);
                // The mapping is already page aligned; keep the payload
                // aligned for GGML halves even at an odd file offset.
                loaded->cpuData = allocation.get() + prefix;
                storage->paddingBytes = allocatedBytes - bytes;
                storage->allocatedBytes = allocatedBytes;
            } else loaded->cpuData = new uint8_t[bytes];
            try {
                uint64_t dstOffset = 0;
                for (auto &part : weight->diskWeightParts) {
                    if (allocation && DiskDirectIoEnabled()) ReadDiskPartToAlignedStorage(part, loaded->cpuData + dstOffset, dstOffset != 0);
                    else ReadDiskPartBytes(part, loaded->cpuData + dstOffset);
                    dstOffset += part.bytes;
                }
            } catch (...) {
                if (allocation) loaded->cpuData = nullptr;
                throw;
            }
            if (allocation) storage->allocation = std::move(allocation);
            loaded->IsRepacked = false;
            loaded->disableGGUFRepack = weight->disableGGUFRepack;
            loaded->forceGGUFFp32Dequant = weight->forceGGUFFp32Dequant;
            return guard.release();
        }

        const DiskNativeReadPlan direct(*weight);
        if (storage && direct.bytes) {
            auto allocation = GetDiskWeightBufferPool().Acquire(direct.bytes);
            if (!allocation) allocation.reset(new uint8_t[direct.bytes]);
            loaded->expansionSize = loaded->Count(0);
            loaded->expansionBytes = loaded->GetBytes();
            const auto aligned = ((uintptr_t)allocation.get() + 4095) / 4096 * 4096;
            loaded->cpuData = (uint8_t *)aligned + direct.prefix;
            try {
                for (const auto &range : direct.ranges)
                    ReadDiskPartToAlignedStorage(*range.part, loaded->cpuData + range.offset, range.offset != 0);
            } catch (...) {
                loaded->cpuData = nullptr;
                throw;
            }
            storage->paddingBytes = direct.bytes - loaded->GetBytes();
            storage->allocatedBytes = direct.bytes;
            storage->allocation = std::move(allocation);
            return guard.release();
        }
        const bool pooled = storage && weight->dataType == DataType::NVFP4 &&
            weight->dims.size() == 2 && weight->blockK > 0 && weight->blockM > 0 &&
            weight->scales.empty() && loaded->GetBytes() <= (16ULL << 20);
        if (pooled) {
            loaded->expansionSize = loaded->Count(0);
            loaded->expansionBytes = loaded->GetBytes();
            auto allocation = GetDiskWeightBufferPool().Acquire(loaded->expansionBytes);
            if (!allocation) allocation.reset(new uint8_t[loaded->expansionBytes]);
            loaded->cpuData = allocation.release();
        } else loaded->Allocate(false);

        uint64_t dstOffset = 0;
        std::vector<uint8_t> buffer;
        for (size_t partIndex = 0; partIndex < weight->diskWeightParts.size(); partIndex++) {
            const DiskWeightPart &part = weight->diskWeightParts[partIndex];
            if (part.isScalePart) {
                AssertInFastLLM((weight->dataType == DataType::NVFP4 ||
                                weight->dataType == DataType::NVFP4_BLOCK_16_E4M3) && weight->dims.size() == 2 &&
                                weight->blockK > 0 && weight->blockM > 0,
                                "Disk MoE compact NVFP4 scale metadata is invalid.\n");
                size_t scaleBytes = GetNVFP4ScaleBytes(weight->dims[0], weight->dims[1], weight->blockK, weight->blockM);
                AssertInFastLLM(part.scaleOffset + part.bytes <= scaleBytes &&
                                loaded->expansionBytes >= GetNVFP4WeightBytes(weight->dims[0], weight->dims[1]) + scaleBytes,
                                "Disk MoE compact NVFP4 scale bytes mismatch.\n");
                ReadDiskPartBytes(part, loaded->cpuData + GetNVFP4WeightBytes(weight->dims[0], weight->dims[1]) + part.scaleOffset);
                continue;
            }
            if (weight->dataType == DataType::NVFP4_BLOCK_16_E4M3) {
                const size_t bytes = GetNVFP4WeightBytes(part.dims[0], part.dims[1]);
                AssertInFastLLM(part.sourceDataType == weight->dataType && part.bytes == bytes &&
                    dstOffset + bytes <= GetNVFP4WeightBytes(weight->dims[0], weight->dims[1]),
                    "Disk compact E4M3 payload mismatch.\n");
                ReadDiskPartBytes(part, loaded->cpuData + dstOffset);
                dstOffset += bytes;
                continue;
            }
            if (weight->dataType == DataType::NVFP4 && weight->scales.empty() &&
                part.sourceDataType == DataType::NVFP4 && part.bytes == loaded->GetBytes()) {
                ReadDiskPartBytes(part, loaded->cpuData);
                dstOffset += GetNVFP4WeightBytes(weight->dims[0], weight->dims[1]);
                continue;
            }
            uint8_t *dst = loaded->cpuData + dstOffset;
            Data partData(weight->dataType, part.dims);
            uint64_t dstBytes = partData.GetBytes();
            if (part.sourceDataType == weight->dataType && part.bytes == dstBytes) {
                DiskWeightPart readPart = part;
                if (DiskDirectIoEnabled() && readPart.fileOffset >= 0) {
                    // Merged gate/up projections are consecutive both in the
                    // destination tensor and in safetensors files. Reading the
                    // run at once avoids a second unaligned O_DIRECT request.
                    while (partIndex + 1 < weight->diskWeightParts.size()) {
                        const DiskWeightPart &next = weight->diskWeightParts[partIndex + 1];
                        if (next.isScalePart || next.fileName != readPart.fileName ||
                            next.fileOffset < 0 ||
                            (uint64_t)next.fileOffset !=
                                (uint64_t)readPart.fileOffset + readPart.bytes ||
                            next.sourceDataType != weight->dataType) {
                            break;
                        }
                        Data nextData(weight->dataType, next.dims);
                        uint64_t nextBytes = nextData.GetBytes();
                        if (next.bytes != nextBytes ||
                            nextBytes > std::numeric_limits<uint64_t>::max() - readPart.bytes) {
                            break;
                        }
                        readPart.bytes += nextBytes;
                        dstBytes += nextBytes;
                        partIndex++;
                    }
                }
                ReadDiskPartBytes(readPart, dst);
            } else {
                buffer.resize(part.bytes);
                ReadDiskPartBytes(part, buffer.data());
                ConvertDiskPart(dst, weight->dataType, buffer.data(), part.sourceDataType, DiskPartCount(part));
            }
            dstOffset += dstBytes;
        }
        if (pooled) {
            storage->allocatedBytes = loaded->expansionBytes;
            storage->allocation.reset(loaded->cpuData);
        }
        return guard.release();
    }

    static size_t DiskLinearChunkBytes() {
        static size_t bytes = []() {
            const char *env = std::getenv("FASTLLM_DISK_LINEAR_CHUNK_MB");
            unsigned long long mb = env == nullptr ? 64ULL : std::strtoull(env, nullptr, 10);
            mb = std::max(1ULL, std::min(1024ULL, mb));
            return (size_t)mb * 1024 * 1024;
        }();
        return bytes;
    }

    class DiskMappedRange {
    public:
        DiskMappedRange(const DiskWeightPart &part, uint64_t offset, uint64_t bytes) {
            long long fileOffset = part.fileOffset + offset;
            AssertInFastLLM(offset <= part.bytes && bytes <= part.bytes - offset &&
                            fileOffset >= 0 && bytes > 0,
                            "Disk Linear mmap range is invalid: " + part.fileName + "\n");
            int fd = GetDiskFileCache().Get(part.fileName);
            const size_t pageSize = DiskHostPageSize();
            uint64_t alignedOffset = (uint64_t)fileOffset / pageSize * pageSize;
            size_t delta = (size_t)((uint64_t)fileOffset - alignedOffset);
            AssertInFastLLM(bytes <= std::numeric_limits<size_t>::max() - delta,
                            "Disk Linear mmap range is too large.\n");
            mappedBytes = (size_t)bytes + delta;
            mapped = mmap(nullptr, mappedBytes, PROT_READ, MAP_PRIVATE, fd, (off_t)alignedOffset);
            if (mapped == MAP_FAILED) {
                mapped = nullptr;
                mappedBytes = 0;
                return;
            }
            data = (uint8_t*)mapped + delta;
#ifdef MADV_SEQUENTIAL
            madvise(mapped, mappedBytes, MADV_SEQUENTIAL);
#endif
        }

        ~DiskMappedRange() {
            if (mapped == nullptr) {
                return;
            }
            munmap(mapped, mappedBytes);
        }

        uint8_t *Get() const {
            return data;
        }

    private:
        void *mapped = nullptr;
        size_t mappedBytes = 0;
        uint8_t *data = nullptr;
    };

    static void PrefetchDiskPartRange(const DiskWeightPart &part, uint64_t offset, uint64_t bytes) {
        if (DiskDirectIoEnabled() || bytes == 0 || offset > part.bytes || bytes > part.bytes - offset) {
            return;
        }
        int fd = GetDiskFileCache().Get(part.fileName);
        posix_fadvise(fd, (off_t)(part.fileOffset + offset), (off_t)bytes, POSIX_FADV_WILLNEED);
    }

    static size_t DiskPartRows(const DiskWeightPart &part) {
        if (part.dims.size() < 2) {
            return 0;
        }
        size_t rows = 1;
        for (int i = 0; i + 1 < (int)part.dims.size(); i++) {
            if (part.dims[i] <= 0 || rows > std::numeric_limits<size_t>::max() / part.dims[i]) {
                return 0;
            }
            rows *= part.dims[i];
        }
        return rows;
    }

    static size_t DiskTypeRowBytes(DataType type, int columns, const Data &weight) {
        if (type == DataType::DATA_GGUF_FORMAT) {
            return GetDataBytes((DataType)((int)DataType::DATA_GGUF_FORMAT + weight.ggmlType),
                                1, columns);
        }
        return GetDataBytes(type, 1, columns);
    }

    static bool IsDiskFloatStorageType(DataType type) {
        return type == DataType::FLOAT32 || type == DataType::FLOAT16 ||
               type == DataType::BFLOAT16;
    }

    static bool IsDiskEmbeddingStorageType(DataType type, bool direct) {
        return IsDiskFloatStorageType(type) ||
               type == DataType::DATA_GGUF_FORMAT ||
               (direct && (type == DataType::FP8_E4M3 || type == DataType::INT8));
    }

    static bool CanConvertDiskStorageType(DataType dst, DataType src) {
        return dst == src || (IsDiskFloatStorageType(dst) && IsDiskFloatStorageType(src));
    }

    static bool CanStreamDiskLinear(const Data &weight) {
        if (weight.dims.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0 ||
            weight.diskWeightParts.empty()) {
            return false;
        }
        size_t rows = 0;
        for (const auto &part : weight.diskWeightParts) {
            if (part.isScalePart) {
                continue;
            }
            size_t partRows = DiskPartRows(part);
            if (partRows == 0 || part.dims.back() != weight.dims[1] ||
                !CanConvertDiskStorageType(weight.dataType, part.sourceDataType)) {
                return false;
            }
            size_t sourceRowBytes = DiskTypeRowBytes(part.sourceDataType, weight.dims[1], weight);
            if (sourceRowBytes == 0 || partRows > std::numeric_limits<size_t>::max() / sourceRowBytes ||
                part.bytes != partRows * sourceRowBytes) {
                return false;
            }
            rows += partRows;
        }
        if (rows != (size_t)weight.dims[0]) {
            return false;
        }
        if (weight.dataType == DataType::NVFP4 && weight.scales.empty()) {
            if (weight.blockK <= 0 || weight.blockM <= 0) {
                return false;
            }
            bool hasScalePart = false;
            for (const auto &part : weight.diskWeightParts) {
                hasScalePart |= part.isScalePart;
            }
            return hasScalePart;
        }
        return true;
    }

    template <class T>
    static void SliceRowMetadata(const std::vector<T> &src, std::vector<T> &dst,
                                 int totalRows, int rowStart, int rows) {
        if (src.empty()) {
            dst.clear();
            return;
        }
        if (totalRows > 0 && src.size() % (size_t)totalRows == 0) {
            size_t stride = src.size() / totalRows;
            size_t begin = (size_t)rowStart * stride;
            size_t end = (size_t)(rowStart + rows) * stride;
            AssertInFastLLM(end <= src.size(), "Disk Linear row metadata is out of bounds.\n");
            dst.assign(src.begin() + begin, src.begin() + end);
        } else {
            dst = src;
        }
    }

    static void SliceDiskLinearMetadata(const Data &src, Data &dst,
                                        int rowStart, int rows) {
        dst.weightType = WeightType::LINEAR;
        dst.tpLinearType = src.tpLinearType;
        dst.tpPackType = src.tpPackType;
        dst.perChannelAxis = src.perChannelAxis;
        dst.group = src.group;
        dst.groupCnt = src.groupCnt;
        dst.blockK = src.blockK;
        dst.blockM = src.blockM;
        dst.isBasaltWeight = src.isBasaltWeight;
        dst.isGGUFData = src.isGGUFData;
        dst.ggmlType = src.ggmlType;
        dst.IsRepacked = src.IsRepacked;
        dst.disableGGUFRepack = src.disableGGUFRepack;
        dst.forceGGUFFp32Dequant = src.forceGGUFFp32Dequant;

        bool blockScales = (src.dataType == DataType::FP8_E4M3 ||
                            src.dataType == DataType::NVFP4) &&
                           !src.scales.empty() && src.blockK > 0 && src.blockM > 0;
        if (blockScales) {
            AssertInFastLLM(rowStart % src.blockK == 0,
                            "Disk Linear chunk must be aligned to blockK.\n");
            int ms = (src.dims[1] - 1) / src.blockM + 1;
            size_t begin = (size_t)(rowStart / src.blockK) * ms;
            size_t scaleRows = (rows - 1) / src.blockK + 1;
            size_t end = begin + scaleRows * ms;
            AssertInFastLLM(end <= src.scales.size(),
                            "Disk Linear block scale metadata is out of bounds.\n");
            dst.scales.assign(src.scales.begin() + begin, src.scales.begin() + end);
        } else {
            SliceRowMetadata(src.scales, dst.scales, src.dims[0], rowStart, rows);
        }
        SliceRowMetadata(src.mins, dst.mins, src.dims[0], rowStart, rows);
        SliceRowMetadata(src.zeros, dst.zeros, src.dims[0], rowStart, rows);
        SliceRowMetadata(src.halfScales, dst.halfScales, src.dims[0], rowStart, rows);
        SliceRowMetadata(src.perChannelsConfigs, dst.perChannelsConfigs,
                         src.dims[0], rowStart, rows);
        SliceRowMetadata(src.weightSum, dst.weightSum, src.dims[0], rowStart, rows);
    }

    static const DiskWeightPart *FindCompactScalePart(const Data &weight, size_t weightPartIndex) {
        for (size_t i = weightPartIndex + 1; i < weight.diskWeightParts.size(); i++) {
            if (!weight.diskWeightParts[i].isScalePart) {
                break;
            }
            return &weight.diskWeightParts[i];
        }
        return nullptr;
    }

    static void SetDiskGgmlChunkShape(ggml_tensor &tensor, int rows, int columns) {
        tensor.dims = {rows, columns};
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            tensor.ne[i] = 1;
        }
        tensor.ne[0] = columns;
        tensor.ne[1] = rows;
        tensor.nb[0] = ggml_type_size(tensor.type);
        tensor.nb[1] = tensor.nb[0] * (tensor.ne[0] / ggml_blck_size(tensor.type));
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            tensor.nb[i] = tensor.nb[i - 1] * tensor.ne[i - 1];
        }
    }

    static void RunDiskLinearChunk(Data &input, const Data &weight, const Data &bias,
                                   Data &output, uint8_t *weightData,
                                   uint64_t weightStorageBytes, int rowStart, int rows) {
        int columns = weight.dims[1];
        ggml_tensor ggmlChunk;
        Data chunkWeight(weight.dataType);
        chunkWeight.isFake = true;
        chunkWeight.name = weight.name;
        SliceDiskLinearMetadata(weight, chunkWeight, rowStart, rows);
        if (weight.dataType == DataType::DATA_GGUF_FORMAT) {
            AssertInFastLLM(weight.ggmlTensor != nullptr,
                            "Disk Linear GGUF metadata is missing.\n");
            ggmlChunk = *(ggml_tensor*)weight.ggmlTensor;
            SetDiskGgmlChunkShape(ggmlChunk, rows, columns);
            chunkWeight.ggmlTensor = &ggmlChunk;
            chunkWeight.disableGGUFRepack = true;
            chunkWeight.IsRepacked = false;
        }
        chunkWeight.Resize({rows, columns});
        chunkWeight.cpuData = weightData;
        chunkWeight.dataDevice = DataDevice::CPU;
        chunkWeight.expansionSize = chunkWeight.Count(0);
        chunkWeight.expansionBytes = weightStorageBytes;

        std::unique_ptr<Data> chunkBias;
        const Data *runBias = &bias;
        if (!bias.dims.empty()) {
            AssertInFastLLM(bias.dataType == DataType::FLOAT32 && bias.cpuData != nullptr &&
                            rowStart + rows <= bias.Count(0),
                            "Disk Linear bias metadata is invalid.\n");
            chunkBias.reset(new Data(DataType::FLOAT32, {rows}, DataDevice::CPU,
                                     bias.cpuData + (size_t)rowStart * sizeof(float)));
            runBias = chunkBias.get();
        }

        AssertInFastLLM(input.Count(0) == columns,
                        "Disk Linear chunked path expects one input row.\n");
        std::vector<int> chunkOutputDims = input.dims;
        chunkOutputDims.back() = rows;
        size_t outputOffset = GetDataBytes(output.dataType, 1, rowStart);
        AssertInFastLLM(GetDataBytes(output.dataType, 1, rows) > 0,
                        "Disk Linear output dtype is unsupported.\n");
        Data chunkOutput(output.dataType, chunkOutputDims, DataDevice::CPU,
                         output.cpuData + outputOffset);
        DoCpuLinear(input, chunkWeight, *runBias, chunkOutput);
    }

    void DiskLinearOp::Reshape(const std::string &opType, const DataDict &datas,
                               const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &weight = *(datas.find("weight")->second);
        AssertInFastLLM(weight.dims.size() == 2,
                        "Disk Linear weight shape should be 2D.\n");
        AssertInFastLLM(!input.dims.empty() && input.dims.back() == weight.dims[1],
                        "Disk Linear weight shape mismatch.\n");
        DoCpuLinearReshape(input, weight, output);
    }

    bool DiskLinearOp::CanRun(const std::string &opType, const DataDict &datas,
                              const FloatDict &floatParams, const IntDict &intParams) {
        if (intParams.find("exType") != intParams.end()) {
            return false;
        }
        auto it = datas.find("weight");
        return it != datas.end() && it->second != nullptr &&
               it->second->isDiskWeight && !it->second->diskWeightParts.empty();
    }

    void DiskLinearOp::Run(const std::string &opType, const DataDict &datas,
                           const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &weight = *(datas.find("weight")->second);
        Data &bias = *(datas.find("bias")->second);
        AssertInFastLLM(weight.isDiskWeight && weight.cpuData == nullptr,
                        "Disk Linear expects a lazy disk weight.\n");
        AssertInFastLLM(bias.dataType == DataType::FLOAT32,
                        "Disk Linear bias should be float32.\n");

        int columns = weight.dims[1];
        int inputRows = input.Count(0) / columns;
        if (inputRows > 1) {
            // Prefill benefits from the regular full-matrix CPU kernel. The
            // weight is materialized only for this call and released as soon
            // as the Linear finishes. Decode continues through the bounded
            // chunked path below.
            std::unique_ptr<Data> loaded(LoadDiskWeight(&weight));
            DoCpuLinear(input, *loaded, bias, output);
            return;
        }

        if (!CanStreamDiskLinear(weight)) {
            std::unique_ptr<Data> loaded(LoadDiskWeight(&weight));
            DoCpuLinear(input, *loaded, bias, output);
            return;
        }

        output.Allocate();
        int rowStart = 0;
        const size_t chunkBudget = DiskLinearChunkBytes();
        for (size_t partIndex = 0; partIndex < weight.diskWeightParts.size(); partIndex++) {
            const DiskWeightPart &part = weight.diskWeightParts[partIndex];
            if (part.isScalePart) {
                continue;
            }
            size_t partRows = DiskPartRows(part);
            size_t sourceRowBytes = DiskTypeRowBytes(part.sourceDataType, columns, weight);
            size_t targetRowBytes = DiskTypeRowBytes(weight.dataType, columns, weight);
            size_t maxRowBytes = std::max(sourceRowBytes, targetRowBytes);
            size_t rowsPerChunk = std::max((size_t)1, chunkBudget / std::max((size_t)1, maxRowBytes));
            int rowAlignment = (weight.blockK > 0 &&
                                (weight.dataType == DataType::FP8_E4M3 ||
                                 weight.dataType == DataType::NVFP4)) ? weight.blockK : 1;
            if (rowsPerChunk >= (size_t)rowAlignment) {
                rowsPerChunk = rowsPerChunk / rowAlignment * rowAlignment;
            }
            rowsPerChunk = std::max(rowsPerChunk, (size_t)rowAlignment);

            const DiskWeightPart *compactScalePart = nullptr;
            bool compactNVFP4 = weight.dataType == DataType::NVFP4 && weight.scales.empty();
            if (compactNVFP4) {
                compactScalePart = FindCompactScalePart(weight, partIndex);
                AssertInFastLLM(compactScalePart != nullptr,
                                "Disk Linear compact NVFP4 scale part is missing.\n");
            }

            // The vocabulary projection is typically the largest decode
            // matrix and may require dtype conversion. Overlap reading its
            // next bounded chunk with conversion and matvec of the current
            // chunk. Each chunk is still discarded immediately after use.
            bool pipelineConvertedChunks = DiskDirectIoEnabled() &&
                                           !compactNVFP4 &&
                                           part.sourceDataType != weight.dataType &&
                                           partRows > rowsPerChunk;
            if (pipelineConvertedChunks) {
                struct ConvertedChunk {
                    std::vector<uint8_t> storage;
                    std::vector<uint8_t> sourceStorage;
                    std::unique_ptr<DiskDirectRange> directStorage;
                    int rows = 0;
                    size_t localRow = 0;
                    uint64_t storageBytes = 0;

                    uint8_t *Data() {
                        return directStorage == nullptr ? storage.data() : directStorage->Get();
                    }
                };
                auto loadChunk = [&](size_t localRow) {
                    std::unique_ptr<ConvertedChunk> chunk(new ConvertedChunk());
                    chunk->localRow = localRow;
                    chunk->rows = (int)std::min(rowsPerChunk, partRows - localRow);
                    uint64_t sourceOffset = localRow * sourceRowBytes;
                    uint64_t sourceBytes = (uint64_t)chunk->rows * sourceRowBytes;
                    uint64_t targetBytes = (uint64_t)chunk->rows * targetRowBytes;
                    chunk->storageBytes = targetBytes;
                    if (targetBytes <= sourceBytes) {
                        chunk->directStorage.reset(new DiskDirectRange(
                            part, sourceOffset, sourceBytes, false));
                        ConvertDiskPart(chunk->directStorage->Get(), weight.dataType,
                                        chunk->directStorage->Get(), part.sourceDataType,
                                        (size_t)chunk->rows * columns);
                    } else {
                        chunk->storage.resize((size_t)targetBytes);
                        chunk->sourceStorage.resize((size_t)sourceBytes);
                        ReadDiskPartRange(part, sourceOffset, sourceBytes,
                                          chunk->sourceStorage.data());
                        ConvertDiskPart(chunk->storage.data(), weight.dataType,
                                        chunk->sourceStorage.data(), part.sourceDataType,
                                        (size_t)chunk->rows * columns);
                    }
                    return chunk;
                };

                std::unique_ptr<ConvertedChunk> current = loadChunk(0);
                while (current != nullptr) {
                    size_t nextRow = current->localRow + current->rows;
                    std::future<std::unique_ptr<ConvertedChunk>> next;
                    if (nextRow < partRows) {
                        next = std::async(std::launch::async, loadChunk, nextRow);
                    }
                    RunDiskLinearChunk(input, weight, bias, output,
                                       current->Data(), current->storageBytes,
                                       rowStart + (int)current->localRow, current->rows);
                    current.reset();
                    if (!next.valid()) {
                        break;
                    }
                    current = next.get();
                }
                rowStart += (int)partRows;
                continue;
            }

            for (size_t localRow = 0; localRow < partRows; localRow += rowsPerChunk) {
                int chunkRows = (int)std::min(rowsPerChunk, partRows - localRow);
                uint64_t sourceOffset = localRow * sourceRowBytes;
                uint64_t sourceBytes = (uint64_t)chunkRows * sourceRowBytes;
                uint64_t targetBytes = (uint64_t)chunkRows * targetRowBytes;

                size_t nextRow = localRow + chunkRows;
                if (nextRow < partRows) {
                    size_t nextRows = std::min(rowsPerChunk, partRows - nextRow);
                    PrefetchDiskPartRange(part, nextRow * sourceRowBytes,
                                          nextRows * sourceRowBytes);
                }

                std::unique_ptr<DiskMappedRange> mapped;
                std::unique_ptr<DiskDirectRange> direct;
                std::vector<uint8_t> storage;
                std::vector<uint8_t> sourceStorage;
                uint8_t *chunkData = nullptr;
                uint64_t chunkStorageBytes = targetBytes;

                bool canMap = !compactNVFP4 && part.sourceDataType == weight.dataType;
                if (canMap) {
                    if (DiskDirectIoEnabled()) {
                        direct.reset(new DiskDirectRange(part, sourceOffset, sourceBytes));
                        chunkData = direct->Get();
                    } else {
                        mapped.reset(new DiskMappedRange(part, sourceOffset, sourceBytes));
                        chunkData = mapped->Get();
                        if (chunkData == nullptr) {
                            mapped.reset();
                        }
                    }
                }
                if (chunkData == nullptr && compactNVFP4) {
                    int ms = (columns - 1) / weight.blockM + 1;
                    AssertInFastLLM(localRow % weight.blockK == 0,
                                    "Disk Linear compact NVFP4 chunk alignment mismatch.\n");
                    size_t scaleRows = (chunkRows - 1) / weight.blockK + 1;
                    size_t scaleBytes = scaleRows * ms;
                    storage.resize((size_t)targetBytes + scaleBytes);
                    ReadDiskPartRange(part, sourceOffset, sourceBytes, storage.data());
                    ReadDiskPartRange(*compactScalePart,
                                      (localRow / weight.blockK) * ms,
                                      scaleBytes, storage.data() + targetBytes);
                    chunkData = storage.data();
                    chunkStorageBytes += scaleBytes;
                } else if (chunkData == nullptr && part.sourceDataType == weight.dataType) {
                    storage.resize((size_t)sourceBytes);
                    ReadDiskPartRange(part, sourceOffset, sourceBytes, storage.data());
                    chunkData = storage.data();
                } else if (chunkData == nullptr) {
                    bool canConvertInPlace = targetBytes <= sourceBytes;
                    if (DiskDirectIoEnabled() && canConvertInPlace) {
                        direct.reset(new DiskDirectRange(part, sourceOffset,
                                                         sourceBytes, false));
                        ConvertDiskPart(direct->Get(), weight.dataType, direct->Get(),
                                        part.sourceDataType, (size_t)chunkRows * columns);
                        chunkData = direct->Get();
                    } else if (canConvertInPlace) {
                        storage.resize((size_t)sourceBytes);
                        ReadDiskPartRange(part, sourceOffset, sourceBytes, storage.data());
                        ConvertDiskPart(storage.data(), weight.dataType, storage.data(),
                                        part.sourceDataType, (size_t)chunkRows * columns);
                    } else {
                        storage.resize((size_t)targetBytes);
                        sourceStorage.resize((size_t)sourceBytes);
                        ReadDiskPartRange(part, sourceOffset, sourceBytes, sourceStorage.data());
                        ConvertDiskPart(storage.data(), weight.dataType, sourceStorage.data(),
                                        part.sourceDataType, (size_t)chunkRows * columns);
                    }
                    if (chunkData == nullptr) {
                        chunkData = storage.data();
                    }
                }

                RunDiskLinearChunk(input, weight, bias, output, chunkData,
                                   chunkStorageBytes, rowStart + (int)localRow, chunkRows);
            }
            rowStart += (int)partRows;
        }
        AssertInFastLLM(rowStart == weight.dims[0],
                        "Disk Linear row count mismatch.\n");
    }

    static float ReadDiskFloatValue(const uint8_t *data, DataType type, size_t index) {
        if (type == DataType::FLOAT32) {
            return ((const float*)data)[index];
        }
        if (type == DataType::FLOAT16) {
            return half_to_float(((const uint16_t*)data)[index]);
        }
        if (type == DataType::BFLOAT16) {
            return BF16ToFloat(((const uint16_t*)data)[index]);
        }
        ErrorInFastLLM("Disk Embedding unsupported dtype.\n");
        return 0.0f;
    }

    static void WriteDiskFloatValue(uint8_t *data, DataType type, size_t index, float value) {
        if (type == DataType::FLOAT32) {
            ((float*)data)[index] = value;
        } else if (type == DataType::FLOAT16) {
            ((uint16_t*)data)[index] = float_to_half(value);
        } else if (type == DataType::BFLOAT16) {
            ((uint16_t*)data)[index] = FloatToBF16(value);
        } else {
            ErrorInFastLLM("Disk Embedding unsupported output dtype.\n");
        }
    }

    static const DiskWeightPart *FindDiskRowPart(const Data &weight, int row,
                                                  size_t &localRow) {
        size_t start = 0;
        for (const auto &part : weight.diskWeightParts) {
            if (part.isScalePart) {
                continue;
            }
            size_t rows = DiskPartRows(part);
            if ((size_t)row < start + rows) {
                localRow = row - start;
                return &part;
            }
            start += rows;
        }
        return nullptr;
    }

    struct DiskEmbeddingRowReader::Impl {
        static constexpr size_t kCacheStripes = 64;
        struct Part {
            DiskWeightPart metadata;
            size_t first, count, rowBytes;
            int fd = -1;
        };
        struct Batch {
            std::vector<int32_t> rows;
            std::vector<uint8_t> bytes;
            std::vector<size_t> missIndices;
            std::vector<std::pair<size_t, size_t>> duplicates;
            std::promise<std::vector<uint8_t>> promise;
            std::atomic<size_t> nextMiss{0};
            std::atomic<size_t> remaining{0};
            std::mutex errorMutex;
            std::exception_ptr error;
            bool prepared = true;
            bool preparing = false;
        };
        std::vector<Part> parts;
        DataType type;
        size_t rowBytes, rows;
        int columns;
        std::vector<int32_t> tags;
        std::vector<uint8_t> cache;
        std::array<std::mutex, kCacheStripes> cacheMutexes;
        mutable std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::shared_ptr<Batch>> batchQueue;
        std::vector<std::thread> workers;
        bool stopping = false;
        std::atomic<size_t> statRequests{0};
        std::atomic<size_t> statHits{0};
        std::atomic<size_t> statReads{0};

        Impl(const Data &weight, size_t budget, int threads)
            : type(weight.dataType), rowBytes(DiskTypeRowBytes(type, weight.dims.at(1), weight)),
              rows(weight.dims.at(0)), columns(weight.dims.at(1)) {
            if (!weight.isDiskWeight || weight.dims.size() != 2 || !rowBytes || threads <= 0)
                throw DiskEmbeddingReadError("Disk embedding reader metadata is invalid.");
            size_t first = 0;
            for (const auto &part : weight.diskWeightParts) {
                if (part.isScalePart) continue;
                const size_t count = DiskPartRows(part);
                const size_t stride = DiskTypeRowBytes(part.sourceDataType, columns, weight);
                if (!count || count > rows - first || !stride || count > part.bytes / stride ||
                    !CanConvertDiskStorageType(type, part.sourceDataType))
                    throw DiskEmbeddingReadError("Invalid disk embedding shard: " + part.fileName);
                int fd = !DiskDirectIoEnabled() ? GetDiskFileCache().Get(part.fileName, false, DiskReadKind::Embedding) : -1;
                parts.push_back({part, first, count, stride, fd});
                first += count;
            }
            if (first != rows) throw DiskEmbeddingReadError("Disk embedding reader shard rows mismatch.");
            const size_t slots = std::min(rows, budget / (rowBytes + sizeof(int32_t)));
            tags.assign(slots, -1);
            cache.resize(slots * rowBytes);
            try {
                for (int i = 0; i < threads; ++i) workers.emplace_back([this] { Work(); });
            } catch (...) {
                Stop();
                throw;
            }
        }
        ~Impl() { Stop(); }
        void Stop() {
            { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
            ready.notify_all();
            for (auto &worker : workers) if (worker.joinable()) worker.join();
        }
        size_t Slot(int32_t row) const {
            return (size_t)row % tags.size();
        }
        const Part &FindPart(int32_t row) const {
            const size_t r = (size_t)row;
            size_t lo = 0, hi = parts.size();
            while (lo + 1 < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (parts[mid].first <= r) lo = mid;
                else hi = mid;
            }
            const Part &part = parts[lo];
            if (r >= part.first && r - part.first < part.count) return part;
            throw DiskEmbeddingReadError("Disk embedding reader row is out of bounds.");
        }
        void Read(int32_t row, uint8_t *dst) {
            const Part &part = FindPart(row);
            const uint64_t offset = ((size_t)row - part.first) * part.rowBytes;
            if (part.metadata.sourceDataType == type) {
                ReadDiskPartRange(part.metadata, offset, part.rowBytes, dst, DiskReadKind::Embedding, part.fd);
            } else {
                std::vector<uint8_t> source(part.rowBytes);
                ReadDiskPartRange(part.metadata, offset, part.rowBytes, source.data(), DiskReadKind::Embedding, part.fd);
                ConvertDiskPart(dst, type, source.data(), part.metadata.sourceDataType, columns);
            }
        }
        void Complete(Batch &batch) {
            if (batch.error) {
                batch.promise.set_exception(batch.error);
            } else {
                for (const auto &copy : batch.duplicates) {
                    memcpy(batch.bytes.data() + copy.first * rowBytes,
                           batch.bytes.data() + copy.second * rowBytes, rowBytes);
                }
                batch.promise.set_value(std::move(batch.bytes));
            }
        }
        void PrepareBatch(Batch &batch) {
            const auto &rlist = batch.rows;
            if (rlist.size() > std::numeric_limits<size_t>::max() / rowBytes)
                throw DiskEmbeddingReadError("Disk embedding reader batch is too large.");
            batch.bytes.resize(rlist.size() * rowBytes);
            for (int32_t row : rlist) if (row < 0 || size_t(row) >= rows)
                throw DiskEmbeddingReadError("Disk embedding reader invalid row: " + std::to_string(row));
            struct DedupSlot { int32_t key; uint32_t idx; };
            constexpr size_t kStackCap = 1024;
            constexpr size_t kMaxTlsCap = 65536;
            DedupSlot stackTable[kStackCap];
            static thread_local std::vector<DedupSlot> tlsHeapTable;
            std::vector<DedupSlot> heapTable;
            size_t cap = 16;
            while (cap < rlist.size() * 2) cap <<= 1;
            DedupSlot *table = stackTable;
            if (cap > kStackCap && cap <= kMaxTlsCap) {
                if (tlsHeapTable.size() < cap) tlsHeapTable.resize(cap);
                table = tlsHeapTable.data();
                std::memset(table, 0xff, cap * sizeof(DedupSlot));
            } else if (cap > kMaxTlsCap) {
                heapTable.assign(cap, {-1, 0});
                table = heapTable.data();
            } else {
                for (size_t s = 0; s < cap; ++s) stackTable[s].key = -1;
            }
            const size_t mask = cap - 1;
            batch.missIndices.reserve(rlist.size());
            statRequests.fetch_add(rlist.size(), std::memory_order_relaxed);
            size_t localHits = 0;
            for (size_t i = 0; i < rlist.size(); ++i) {
                const int32_t rowId = rlist[i];
                size_t h = (uint32_t(rowId) * 2654435761u) & mask;
                uint32_t prevIdx = UINT32_MAX;
                while (table[h].key != -1) {
                    if (table[h].key == rowId) { prevIdx = table[h].idx; break; }
                    h = (h + 1) & mask;
                }
                if (prevIdx != UINT32_MAX) {
                    batch.duplicates.emplace_back(i, size_t(prevIdx));
                } else {
                    table[h] = {rowId, uint32_t(i)};
                    if (!tags.empty()) {
                        const size_t slot = Slot(rowId);
                        std::lock_guard<std::mutex> clock(cacheMutexes[slot & (kCacheStripes - 1)]);
                        if (tags[slot] == rowId) {
                            memcpy(batch.bytes.data() + i * rowBytes,
                                   cache.data() + slot * rowBytes, rowBytes);
                            ++localHits;
                        } else {
                            batch.missIndices.push_back(i);
                        }
                    } else {
                        batch.missIndices.push_back(i);
                    }
                }
            }
            if (localHits) statHits.fetch_add(localHits, std::memory_order_relaxed);
            batch.remaining.store(batch.missIndices.size(), std::memory_order_release);
        }
        void Work() {
            while (true) {
                std::shared_ptr<Batch> batch;
                size_t missPos = 0;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    while (true) {
                        ready.wait(lock, [&] {
                            return batchQueue.empty() ? stopping : !batchQueue.front()->preparing;
                        });
                        if (batchQueue.empty()) return;
                        batch = batchQueue.front();
                        if (!batch->prepared) {
                            batch->preparing = true;
                            lock.unlock();
                            try { PrepareBatch(*batch); }
                            catch (...) { batch->error = std::current_exception(); }
                            lock.lock();
                            batch->preparing = false;
                            batch->prepared = true;
                            if (batch->error || batch->missIndices.empty()) {
                                batchQueue.pop_front();
                                Complete(*batch);
                                ready.notify_all();
                                continue;
                            }
                            ready.notify_all();
                        }
                        missPos = batch->nextMiss.fetch_add(1, std::memory_order_relaxed);
                        if (missPos < batch->missIndices.size()) {
                            if (missPos + 1 >= batch->missIndices.size()) batchQueue.pop_front();
                            break;
                        }
                        batchQueue.pop_front();
                    }
                }
                const size_t totalMisses = batch->missIndices.size();
                while (true) {
                    const size_t index = batch->missIndices[missPos];
                    uint8_t *dst = batch->bytes.data() + index * rowBytes;
                    std::exception_ptr error;
                    try { Read(batch->rows[index], dst); }
                    catch (...) { error = std::current_exception(); }
                    statReads.fetch_add(1, std::memory_order_relaxed);
                    if (error) {
                        std::lock_guard<std::mutex> elock(batch->errorMutex);
                        if (!batch->error) batch->error = error;
                    } else if (!tags.empty()) {
                        const size_t slot = Slot(batch->rows[index]);
                        std::lock_guard<std::mutex> clock(cacheMutexes[slot & (kCacheStripes - 1)]);
                        memcpy(cache.data() + slot * rowBytes, dst, rowBytes);
                        tags[slot] = batch->rows[index];
                    }
                    if (batch->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        Complete(*batch);
                    }
                    missPos = batch->nextMiss.fetch_add(1, std::memory_order_relaxed);
                    if (missPos >= totalMisses) break;
                }
            }
        }
    };

    DiskEmbeddingRowReader::DiskEmbeddingRowReader(const Data &weight, size_t cacheBytes, int threads)
        : impl(new Impl(weight, cacheBytes, threads)) {}
    DiskEmbeddingRowReader::~DiskEmbeddingRowReader() = default;
    size_t DiskEmbeddingRowReader::RowBytes() const { return impl->rowBytes; }
    DiskEmbeddingRowReader::Stats DiskEmbeddingRowReader::GetStats() const {
        Stats s;
        s.cacheBytes = impl->cache.size() + impl->tags.size() * sizeof(int32_t);
        s.requests = impl->statRequests.load(std::memory_order_relaxed);
        s.hits = impl->statHits.load(std::memory_order_relaxed);
        s.reads = impl->statReads.load(std::memory_order_relaxed);
        return s;
    }
    DiskEmbeddingRowReader::Ticket DiskEmbeddingRowReader::ReadAsync(const std::vector<int32_t> &rows) {
        auto batch = std::make_shared<Impl::Batch>();
        batch->rows = rows;
        Ticket ticket{rows, batch->promise.get_future().share()};
        batch->prepared = rows.size() <= 256;
        if (batch->prepared) {
            impl->PrepareBatch(*batch);
            if (batch->missIndices.empty()) {
                impl->Complete(*batch);
                return ticket;
            }
        }
        {
            std::lock_guard<std::mutex> lock(impl->mutex);
            impl->batchQueue.push_back(batch);
        }
        impl->ready.notify_all();
        return ticket;
    }

    void DiskEmbeddingOp::Reshape(const std::string &opType, const DataDict &datas,
                                  const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &weight = *(datas.find("weight")->second);
        AssertInFastLLM(weight.dims.size() == 2 &&
                            IsDiskEmbeddingStorageType(weight.dataType, direct),
                        "Disk Embedding expects a supported 2D weight.\n");
        AssertInFastLLM(input.dataType == DataType::FLOAT32 ||
                        input.dataType == DataType::FLOAT16 ||
                        input.dataType == DataType::INT32,
                        "Disk Embedding input should be float32, float16 or int32.\n");
        std::vector<int> dims = input.dims;
        dims.push_back(weight.dims[1]);
        output.dataType = direct ? weight.dataType : input.dataType;
        if (weight.dataType == DataType::DATA_GGUF_FORMAT) {
            output.dataType = DataType::FLOAT32;
        }
        if (!direct && weight.dataType == DataType::FLOAT16) {
            output.dataType = DataType::FLOAT16;
        }
        output.Resize(dims);
        weight.weightType = WeightType::EMBEDDING;
    }

    bool DiskEmbeddingOp::CanRun(const std::string &opType, const DataDict &datas,
                                 const FloatDict &floatParams, const IntDict &intParams) {
        auto it = datas.find("weight");
        return it != datas.end() && it->second != nullptr &&
               it->second->isDiskWeight && !it->second->diskWeightParts.empty() &&
               IsDiskEmbeddingStorageType(it->second->dataType, direct);
    }

    void DiskEmbeddingOp::Run(const std::string &opType, const DataDict &datas,
                              const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &weight = *(datas.find("weight")->second);
        output.Allocate();
        int vocabSize = weight.dims[0];
        int columns = weight.dims[1];
        int inputLen = input.Count(0);
        size_t targetRowBytes = DiskTypeRowBytes(weight.dataType, columns, weight);
        size_t outputRowBytes = GetDataBytes(output.dataType, 1, columns);
        std::vector<uint8_t> targetRow(targetRowBytes);
        std::vector<uint8_t> sourceRow;
        std::unordered_map<int, int> previousRows;

        for (int i = 0; i < inputLen; i++) {
            int token;
            if (input.dataType == DataType::INT32) {
                token = ((int32_t*)input.cpuData)[i];
            } else {
                float rawToken = input.dataType == DataType::FLOAT32 ?
                    ((float*)input.cpuData)[i] :
                    half_to_float(((uint16_t*)input.cpuData)[i]);
                AssertInFastLLM(std::isfinite(rawToken),
                                "Disk Embedding token is not finite.\n");
                token = (int)(rawToken + 1e-9f);
            }
            AssertInFastLLM(token >= 0 && token < vocabSize,
                            "Disk Embedding token is out of range: " + std::to_string(token) + "\n");
            auto previous = previousRows.find(token);
            if (previous != previousRows.end()) {
                memcpy(output.cpuData + (size_t)i * outputRowBytes,
                       output.cpuData + (size_t)previous->second * outputRowBytes,
                       outputRowBytes);
                continue;
            }

            size_t localRow = 0;
            const DiskWeightPart *part = FindDiskRowPart(weight, token, localRow);
            if (!part || !CanConvertDiskStorageType(weight.dataType, part->sourceDataType))
                throw DiskEmbeddingReadError("Disk embedding row metadata is invalid.");
            size_t sourceRowBytes = DiskTypeRowBytes(part->sourceDataType, columns, weight);
            if (part->sourceDataType == weight.dataType) {
                ReadDiskPartRange(*part, localRow * sourceRowBytes,
                                  sourceRowBytes, targetRow.data(), DiskReadKind::Embedding);
            } else {
                sourceRow.resize(sourceRowBytes);
                ReadDiskPartRange(*part, localRow * sourceRowBytes,
                                  sourceRowBytes, sourceRow.data(), DiskReadKind::Embedding);
                ConvertDiskPart(targetRow.data(), weight.dataType, sourceRow.data(),
                                part->sourceDataType, columns);
            }

            uint8_t *dst = output.cpuData + (size_t)i * outputRowBytes;
            if (weight.dataType == DataType::DATA_GGUF_FORMAT) {
                const auto toFloat = ggml_type_to_float((ggml_type)weight.ggmlType);
                AssertInFastLLM(toFloat != nullptr, "Disk Embedding GGUF type cannot be decoded.\n");
                toFloat(targetRow.data(), reinterpret_cast<float *>(dst), columns);
            } else if (output.dataType == weight.dataType) {
                memcpy(dst, targetRow.data(), outputRowBytes);
            } else {
                for (int column = 0; column < columns; column++) {
                    WriteDiskFloatValue(dst, output.dataType, column,
                                        ReadDiskFloatValue(targetRow.data(), weight.dataType, column));
                }
            }
            previousRows[token] = i;
        }
    }

    static bool CudaSupportsDiskMoeWeight(DataType inputType, DataType weightType) {
        if (inputType != DataType::FLOAT32 &&
            inputType != DataType::FLOAT16 &&
            inputType != DataType::BFLOAT16) {
            return false;
        }
        if (weightType == DataType::FLOAT32 ||
            weightType == DataType::FLOAT16 ||
            weightType == DataType::BFLOAT16 ||
            weightType == DataType::FP8_E4M3 ||
            weightType == DataType::FP8_E4M3_BLOCK_128 ||
            weightType == DataType::NVFP4 ||
            weightType == DataType::NVFP4_BLOCK_16) {
            return true;
        }
        return false;
    }

    static bool CanPrepareCudaGateWeight(const Data &weight) {
        if (weight.dataType == DataType::FP8_E4M3) {
            return weight.blockK > 0 && weight.blockM == 128;
        }
        if (weight.dataType == DataType::NVFP4) {
            if (weight.scales.empty()) {
                return weight.blockK > 0 && weight.blockM > 0;
            }
            return weight.blockK > 0 && weight.blockM >= 16 &&
                   (weight.blockM % 16 == 0 || weight.blockM == weight.dims[1]);
        }
        return weight.dataType == DataType::FLOAT32 ||
               weight.dataType == DataType::FLOAT16 ||
               weight.dataType == DataType::BFLOAT16 ||
               weight.dataType == DataType::FP8_E4M3_BLOCK_128 ||
               weight.dataType == DataType::NVFP4_BLOCK_16;
    }

    static bool CanPrepareCudaDownWeight(const Data &weight) {
        if (weight.dataType == DataType::FP8_E4M3) {
            return weight.blockK > 0 && weight.blockM > 0;
        }
        if (weight.dataType == DataType::NVFP4) {
            if (weight.scales.empty()) {
                return weight.blockK > 0 && weight.blockM > 0;
            }
            return weight.blockK > 0 && weight.blockM >= 16 &&
                   (weight.blockM % 16 == 0 || weight.blockM == weight.dims[1]);
        }
        return true;
    }

    static bool CanUseCudaDiskMoe(Data &input, Data **weights, int weightsBatch,
                                  const std::vector<int> &loadIndices,
                                  const std::set<int> &selectedExperts,
                                  MoeGateType gateType) {
#ifndef USE_CUDA
        (void)input;
        (void)weights;
        (void)weightsBatch;
        (void)loadIndices;
        (void)selectedExperts;
        (void)gateType;
        return false;
#else
        if (!DiskMoeGpuPrefillEnabled() || input.cudaData == nullptr ||
            input.dims.size() < 2 || input.dims[0] < DiskMoeGpuPrefillMinTokens()) {
            return false;
        }
        for (int expert : selectedExperts) {
            int gate = expert * 2;
            int down = gate + 1;
            if (gate >= weightsBatch || down >= weightsBatch ||
                weights[gate] == nullptr || weights[down] == nullptr) {
                continue;
            }
            bool gateLoaded = std::find(loadIndices.begin(), loadIndices.end(), gate) != loadIndices.end();
            bool downLoaded = std::find(loadIndices.begin(), loadIndices.end(), down) != loadIndices.end();
            if ((weights[gate]->dataType == DataType::NVFP4 && !gateLoaded) ||
                (weights[down]->dataType == DataType::NVFP4 && !downLoaded)) {
                return false;
            }
            if (gateType != MoeGateGeglu) {
                if (!gateLoaded || !CanPrepareCudaGateWeight(*weights[gate])) {
                    return false;
                }
            }
            if (!CanPrepareCudaDownWeight(*weights[down])) {
                return false;
            }
            if (!CudaSupportsDiskMoeWeight(input.dataType, weights[gate]->dataType) ||
                !CudaSupportsDiskMoeWeight(input.dataType, weights[down]->dataType)) {
                return false;
            }
        }
        return true;
#endif
    }

    static void CrossSwigluReorderRows(const uint8_t *src, int rows, size_t bytesPerRow,
                                       std::vector<uint8_t> &dst) {
        AssertInFastLLM(rows % 2 == 0, "Disk MoE CrossSwiglu weight rows should be even.\n");
        dst.resize((size_t)rows * bytesPerRow);
        int half = rows / 2;
        for (int i = 0; i < half; i++) {
            memcpy(dst.data() + (size_t)(2 * i) * bytesPerRow,
                   src + (size_t)i * bytesPerRow, bytesPerRow);
            memcpy(dst.data() + (size_t)(2 * i + 1) * bytesPerRow,
                   src + (size_t)(half + i) * bytesPerRow, bytesPerRow);
        }
    }

    static size_t DiskWeightCudaRowBytes(const Data &weight) {
        int m = weight.dims[1];
        if (weight.dataType == DataType::DATA_GGUF_FORMAT) {
            return GetDataBytes((DataType)((int)DataType::DATA_GGUF_FORMAT + weight.ggmlType), 1, m);
        }
        return GetDataBytes(weight.dataType, 1, m);
    }

    static void CrossSwigluReorderWeightInPlace(Data &weight) {
        if (weight.dims.size() != 2 || weight.cpuData == nullptr) {
            return;
        }
        size_t bytesPerRow = DiskWeightCudaRowBytes(weight);
        size_t reorderBytes = (size_t)weight.dims[0] * bytesPerRow;
        AssertInFastLLM(weight.expansionBytes == 0 || reorderBytes <= weight.expansionBytes,
                        "Disk MoE CrossSwiglu weight storage is not row-contiguous.\n");
        std::vector<uint8_t> reordered;
        CrossSwigluReorderRows(weight.cpuData, weight.dims[0], bytesPerRow, reordered);
        memcpy(weight.cpuData, reordered.data(), reordered.size());
        if (weight.dataType == DataType::NVFP4 && weight.scales.empty() &&
            weight.blockK > 0 && weight.blockM > 0) {
            AssertInFastLLM(weight.blockK == 1,
                            "Disk MoE compact NVFP4 CrossSwiglu reorder requires blockK = 1.\n");
            int scaleMs = (weight.dims[1] - 1) / weight.blockM + 1;
            uint8_t *scaleData = weight.cpuData + GetNVFP4WeightBytes(weight.dims[0], weight.dims[1]);
            CrossSwigluReorderRows(scaleData, weight.dims[0], scaleMs, reordered);
            memcpy(scaleData, reordered.data(), reordered.size());
        }
    }

    static void PackFp8ToCudaBlock128(Data &weight) {
        if (weight.dataType != DataType::FP8_E4M3) {
            return;
        }
        if (weight.blockM != 128) {
            return;
        }
        AssertInFastLLM(weight.dims.size() == 2 && weight.cpuData != nullptr &&
                        weight.blockK > 0,
                        "Disk MoE FP8 weight can't be prepared for CUDA.\n");
        int k = weight.dims[0], m = weight.dims[1];
        int scaleKs = (k - 1) / weight.blockK + 1;
        int scaleMs = (m - 1) / weight.blockM + 1;
        AssertInFastLLM((int)weight.scales.size() >= scaleKs * scaleMs,
                        "Disk MoE FP8 scale metadata is invalid.\n");

        size_t rawBytesPerRow = GetDataBytes(DataType::FP8_E4M3, 1, m);
        size_t packedBytesPerRow = GetDataBytes(DataType::FP8_E4M3_BLOCK_128, 1, m);
        int packedBlocks = (m - 1) / 128 + 1;
        std::vector<uint8_t> packed((size_t)k * packedBytesPerRow, 0);

        for (int row = 0; row < k; row++) {
            uint8_t *dst = packed.data() + (size_t)row * packedBytesPerRow;
            uint8_t *src = weight.cpuData + (size_t)row * rawBytesPerRow;
            for (int block = 0; block < packedBlocks; block++) {
                int blockStart = block * 128;
                int blockElems = std::min(128, m - blockStart);
                memcpy(dst, src + blockStart, blockElems);
                dst += blockElems;

                size_t scaleIdx = (size_t)(row / weight.blockK) * scaleMs + block;
                float scale = weight.scales[scaleIdx];
                memcpy(dst, &scale, sizeof(float));
                dst += sizeof(float);
            }
        }

        delete[] weight.cpuData;
        weight.cpuData = new uint8_t[packed.size()];
        memcpy(weight.cpuData, packed.data(), packed.size());
        weight.dataType = DataType::FP8_E4M3_BLOCK_128;
        weight.UpdateUnitSize();
        weight.expansionSize = weight.Count(0);
        weight.expansionBytes = packed.size();
    }

    static void PackNvfp4ToCudaBlock16(Data &weight) {
        if (weight.dataType != DataType::NVFP4) {
            return;
        }
        AssertInFastLLM(weight.dims.size() == 2 && weight.cpuData != nullptr &&
                        weight.blockK > 0 && weight.blockM >= 16 &&
                        (weight.blockM % 16 == 0 || weight.blockM == weight.dims[1]),
                        "Disk MoE NVFP4 weight can't be prepared for CUDA.\n");
        int k = weight.dims[0], m = weight.dims[1];
        int scaleKs = (k - 1) / weight.blockK + 1;
        int scaleMs = (m - 1) / weight.blockM + 1;
        AssertInFastLLM((int)weight.scales.size() >= scaleKs * scaleMs,
                        "Disk MoE NVFP4 scale metadata is invalid.\n");

        const int packBlockM = 16;
        const int fp4BytesPerBlock = packBlockM / 2;
        int packedBlocks = (m - 1) / packBlockM + 1;
        size_t rawBytesPerRow = GetDataBytes(DataType::NVFP4, 1, m);
        size_t packedBytesPerRow = GetDataBytes(DataType::NVFP4_BLOCK_16, 1, m);
        std::vector<uint8_t> packed((size_t)k * packedBytesPerRow, 0);

        for (int row = 0; row < k; row++) {
            uint8_t *dst = packed.data() + (size_t)row * packedBytesPerRow;
            uint8_t *src = weight.cpuData + (size_t)row * rawBytesPerRow;
            for (int block = 0; block < packedBlocks; block++) {
                int blockStart = block * packBlockM;
                int blockElems = std::min(packBlockM, m - blockStart);
                int blockBytes = blockElems / 2;
                memcpy(dst, src + blockStart / 2, blockBytes);
                dst += fp4BytesPerBlock;

                int scaleCol = blockStart / weight.blockM;
                size_t scaleIdx = (size_t)(row / weight.blockK) * scaleMs + scaleCol;
                float scale = weight.scales[scaleIdx];
                memcpy(dst, &scale, sizeof(float));
                dst += sizeof(float);
            }
        }

        delete[] weight.cpuData;
        weight.cpuData = new uint8_t[packed.size()];
        memcpy(weight.cpuData, packed.data(), packed.size());
        weight.dataType = DataType::NVFP4_BLOCK_16;
        weight.UpdateUnitSize();
        weight.expansionSize = weight.Count(0);
        weight.expansionBytes = packed.size();
    }

    static void PrepareDiskWeightsForCuda(const std::vector<int> &loadIndices,
                                          std::vector<Data*> &tempWeights,
                                          MoeGateType gateType) {
        std::set<Data*> prepared;
        for (int index : loadIndices) {
            if (index >= 0 && index < (int)tempWeights.size() && tempWeights[index] != nullptr &&
                prepared.insert(tempWeights[index]).second) {
                Data &weight = *tempWeights[index];
                PackFp8ToCudaBlock128(weight);
                if (weight.dataType == DataType::NVFP4 && !weight.scales.empty()) {
                    PackNvfp4ToCudaBlock16(weight);
                }
                if (gateType != MoeGateGeglu && index % 2 == 0) {
                    CrossSwigluReorderWeightInPlace(weight);
                }
            }
        }
    }

#ifdef USE_CUDA
    static void ReleaseDiskTempWeightCudaExtras(Data *weight) {
        if (weight == nullptr) {
            return;
        }
        std::set<void*> released;
        for (void *ptr : weight->extraCudaData) {
            if (ptr != nullptr && released.insert(ptr).second) {
                FastllmCudaFree(ptr);
            }
        }
        for (void *ptr : weight->extraCudaHalfData) {
            if (ptr != nullptr && released.insert(ptr).second) {
                FastllmCudaFree(ptr);
            }
        }
        weight->extraCudaData.clear();
        weight->extraCudaHalfData.clear();
    }
#endif

#ifdef USE_CUDA
    // Ordinary GGUF experts are smaller than CUDA's allocation granularity.
    // Pack them into disk-private blocks; independently reusable holes avoid
    // pinning dead records after promotion/demotion. Last ownership frees a block.
    struct DiskCudaBlock {
        int device;
        uint8_t *base;
        size_t bytes;
        std::mutex mutex;
        std::map<size_t, size_t> free;
        DiskCudaBlock(int device, void *base, size_t bytes)
            : device(device), base(static_cast<uint8_t *>(base)), bytes(bytes), free{{0, bytes}} {}
        ~DiskCudaBlock() {
            const int previous = FastllmCudaGetDevice();
            FastllmCudaSetDevice(device); FastllmCudaDirectFree(base); FastllmCudaSetDevice(previous);
        }
        uint8_t *Take(size_t bytes) {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = free.begin(); it != free.end(); ++it) if (it->second >= bytes) {
                const size_t offset = it->first, left = it->second - bytes;
                free.erase(it);
                if (left) free.emplace(offset + bytes, left);
                return base + offset;
            }
            return nullptr;
        }
        void Give(uint8_t *pointer, size_t bytes) {
            std::lock_guard<std::mutex> lock(mutex);
            size_t offset = pointer - base;
            auto next = free.lower_bound(offset);
            if (next != free.begin()) {
                auto previous = std::prev(next);
                if (previous->first + previous->second == offset) {
                    offset = previous->first; bytes += previous->second; free.erase(previous);
                }
            }
            if (next != free.end() && offset + bytes == next->first) {
                bytes += next->second; free.erase(next);
            }
            free.emplace(offset, bytes);
        }
    };
    struct DiskCudaArena {
        std::mutex mutex;
        std::vector<std::weak_ptr<DiskCudaBlock>> blocks;
        struct NegativeProbe {
            uint64_t observed = 0, reserved = 0, budget = 0;
            bool valid = false;
        };
        std::map<int, NegativeProbe> negativeProbes;
    };
    struct DiskCudaRecordDeleter {
        std::shared_ptr<DiskCudaBlock> block;
        size_t bytes;
        void operator()(uint8_t *pointer) const { block->Give(pointer, bytes); }
    };
    static DiskCudaArena &GetDiskCudaArena() {
        static auto *arena = new DiskCudaArena;
        return *arena;
    }
    // Probe without taking CPU ownership, allocating, or evicting a GPU
    // record that may still be in use. Packed arena holes can exhaust real
    // capacity while the logical payload counter still has room.
    static bool DiskCudaRecordAvailable(size_t bytes, int device, uint64_t clock) {
        auto &arena = GetDiskCudaArena();
        std::lock_guard<std::mutex> lock(arena.mutex);
        bytes = (bytes + 255) & ~size_t(255);
        size_t reserved = 0;
        for (const auto &weak : arena.blocks) if (auto block = weak.lock()) {
            if (block->device != device) continue;
            reserved += block->bytes;
            std::lock_guard<std::mutex> blockLock(block->mutex);
            for (const auto &hole : block->free) if (hole.second >= bytes) return true;
        }
        const uint64_t budget = GetMoeCudaCacheBytes();
        if (reserved > budget || bytes > budget - reserved) return false;
        const size_t allocation = std::min<uint64_t>(budget - reserved,
            std::max<size_t>(bytes, 64ULL << 20));
        auto &negative = arena.negativeProbes[device];
        // A full physical cache is stable across adjacent layers. Keep only
        // negative driver queries for 512 routing observations (about one
        // decode token here). Free holes are checked above; a changed arena
        // size or budget invalidates the observation immediately.
        if (negative.valid && negative.reserved == reserved && negative.budget == budget &&
            clock >= negative.observed && clock - negative.observed < 512) return false;
        uint64_t available = 0, total = 0;
        const bool room = FastllmCudaGetMemoryInfo(device, available, total) && allocation <= available;
        negative = {clock, reserved, budget, !room};
        return room;
    }
    static std::shared_ptr<uint8_t> AcquireDiskCudaRecord(size_t bytes, int device) {
        auto &arena = GetDiskCudaArena();
        auto &blocks = arena.blocks;
        std::lock_guard<std::mutex> lock(arena.mutex);
        bytes = (bytes + 255) & ~size_t(255);
        size_t reserved = 0;
        auto own = [&](const std::shared_ptr<DiskCudaBlock> &block, uint8_t *pointer) {
            return std::shared_ptr<uint8_t>(pointer, DiskCudaRecordDeleter{block, bytes});
        };
        for (auto it = blocks.begin(); it != blocks.end();) {
            auto block = it->lock();
            if (!block) { it = blocks.erase(it); continue; }
            ++it;
            if (block->device != device) continue;
            reserved += block->bytes;
            if (auto *pointer = block->Take(bytes)) return own(block, pointer);
        }
        const uint64_t budget = GetMoeCudaCacheBytes();
        if (reserved > budget || bytes > budget - reserved) return {};
        const size_t blockBytes = std::min<uint64_t>(budget - reserved, std::max<size_t>(bytes, 64ULL << 20));
        void *base = nullptr;
        if (FastllmCudaTryDirectMalloc(&base, blockBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return {};
        auto block = std::make_shared<DiskCudaBlock>(device, base, blockBytes);
        blocks.push_back(block);
        return own(block, block->Take(bytes));
    }
#endif

    // Own the two projections together: a half-resident expert cannot run.
    struct DiskCachedExpert {
        std::unique_ptr<Data> gate, down;
        DiskWeightStorage gateStorage, downStorage;
        int device = -1;
        void *cudaRecord = nullptr;
        bool packedCuda = false;
        // A planar FP8 host source can be restored losslessly from its packed
        // CUDA blocks, including the gate/up row permutation used at upload.
        bool restoreFp8 = false, interleavedGate = false;
#ifdef USE_CUDA
        std::shared_ptr<uint8_t> cudaAllocation;
#endif
        uint64_t Bytes() const {
            uint64_t bytes = gateStorage.paddingBytes + downStorage.paddingBytes;
            for (const Data *w : {gate.get(), down.get()}) {
                bytes += w->expansionBytes;
                if (device < 0) {
                    bytes += w->scales.capacity() * sizeof(float) +
                             w->mins.capacity() * sizeof(float) +
                             w->zeros.capacity() * sizeof(float) +
                             w->halfScales.capacity() * sizeof(uint16_t) +
                             w->perChannelsConfigs.capacity() * sizeof(LowBitConfig);
                }
            }
            return bytes;
        }
        uint64_t RecycleCpuStorage() {
            uint64_t reclaimed = 0;
            auto recycle = [&](DiskWeightStorage &storage, Data *weight) {
                if (!storage.allocation) return;
                if (weight) weight->cpuData = nullptr;
                const bool mapped = storage.allocation.get_deleter().mappedBytes != 0;
                const bool retained = GetDiskWeightBufferPool().Retain(storage.allocation, storage.allocatedBytes);
                // Both retained buffers and unmapped pages need no glibc trim.
                if (retained || mapped) reclaimed += storage.allocatedBytes;
                if (!retained) storage.allocation.reset();
                storage.paddingBytes = 0;
                storage.allocatedBytes = 0;
            };
            recycle(gateStorage, gate.get());
            recycle(downStorage, down.get());
            return reclaimed;
        }
        ~DiskCachedExpert() {
            // Data owns ordinary new[] buffers; these two views are owned by
            // the cache allocations instead.
            RecycleCpuStorage();
#ifdef USE_CUDA
            if (device >= 0) {
                int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(device);
                ReleaseDiskTempWeightCudaExtras(gate.get());
                ReleaseDiskTempWeightCudaExtras(down.get());
                gate.reset(); down.reset();
                if (cudaRecord && !cudaAllocation) FastllmCudaDirectFree(cudaRecord);
                cudaAllocation.reset();
                FastllmCudaSetDevice(previous);
            }
#endif
        }
    };

    struct DiskExpertEntry {
        bool standardFp8 = false; // Registered model weights can return packed GPU records to the RAM tier.
        std::unique_ptr<DiskCachedExpert> cpu;
        std::map<int, std::unique_ptr<DiskCachedExpert>> cuda;
        uint64_t lastUse = 0, epoch = 0;
        unsigned heat = 0, visits = 0;
        unsigned canonicalDecodeSteps = 0;
        uint64_t cudaAdmissionClock = 0, cudaEvictionClock = 0;
        float prefillFrequency = 0;
        size_t cpuHeapIndex = std::numeric_limits<size_t>::max();
        std::map<int, size_t> cudaHeapIndices;
        unsigned Heat(uint64_t currentEpoch) const {
            return heat >> std::min<uint64_t>(currentEpoch - epoch, 8);
        }
        DiskCachedExpert *Cuda(int device) const {
            auto it = cuda.find(device);
            return it == cuda.end() ? nullptr : it->second.get();
        }
    };

    static std::unique_ptr<DiskCachedExpert> ReadDiskExpert(const Data *gate, const Data *down, bool repackCpu) {
        AssertInFastLLM(gate != nullptr && down != nullptr, "Disk expert weights are missing.\n");
        std::unique_ptr<AutotuneSampleScope> tuning;
        if (AutotuneRecording()) tuning.reset(new AutotuneSampleScope("disk_load",
            {int(gate->dataType), gate->ggmlType, int(down->dataType), down->ggmlType},
            gate->GetBytes() + down->GetBytes()));
        DiskExpertReadScope scope;
        DiskExpertReadBatch reads(*gate, *down);
        std::unique_ptr<DiskCachedExpert> expert(new DiskCachedExpert);
        expert->gate.reset(LoadDiskWeight(gate, &expert->gateStorage));
        expert->down.reset(LoadDiskWeight(down, &expert->downStorage));
        // CPU-only GGML experts can be prepared by the SSD prefetch worker.
        // Repack is in-place and uses no compute-pool tasks or extra cache copy.
        if (repackCpu) {
            expert->gate->Repack();
            expert->down->Repack();
        }
        return expert;
    }

    class DiskExpertPrefetch {
        using Task = std::packaged_task<void()>;
        std::mutex mutex;
        std::condition_variable ready;
        std::array<std::thread, 8> workers;
        std::deque<Task> tasks;
        bool stopping = false;
        void Run() {
            for (;;) {
                Task current;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ready.wait(lock, [&] { return stopping || !tasks.empty(); });
                    if (tasks.empty()) return;
                    current = std::move(tasks.front());
                    tasks.pop_front();
                }
                current();
            }
        }
    public:
        ~DiskExpertPrefetch() {
            { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
            ready.notify_all();
            for (auto &worker : workers) if (worker.joinable()) worker.join();
        }
        std::future<std::unique_ptr<DiskCachedExpert>> Read(const Data *gate, const Data *down,
                                                          bool repackCpu, int parallelism,
                                                          bool parallelParts = false) {
            if (parallelParts && !repackCpu) {
                struct Parts {
                    std::unique_ptr<DiskCachedExpert> expert = std::make_unique<DiskCachedExpert>();
                    std::promise<std::unique_ptr<DiskCachedExpert>> ready;
                    std::atomic<int> left{2};
                    std::mutex mutex;
                    std::exception_ptr error;
                    void Finish() {
                        if (left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
                        if (error) ready.set_exception(error);
                        else ready.set_value(std::move(expert));
                    }
                };
                auto parts = std::make_shared<Parts>();
                auto future = parts->ready.get_future();
                std::array<std::future<void>, 2> jobs;
                try {
                    for (int part = 0; part < 2; ++part) {
                        const Data *weight = part ? down : gate;
                        jobs[part] = Submit(Task([parts, weight, part] {
                            try {
                                DiskExpertReadScope scope;
                                auto &record = *parts->expert;
                                auto &storage = part ? record.downStorage : record.gateStorage;
                                auto &target = part ? record.down : record.gate;
                                target.reset(LoadDiskWeight(weight, &storage));
                            } catch (...) {
                                std::lock_guard<std::mutex> lock(parts->mutex);
                                if (!parts->error) parts->error = std::current_exception();
                            }
                            parts->Finish();
                        }), parallelism);
                    }
                } catch (...) {
                    // A partially submitted record still borrows model
                    // weights; finish its readers before unwinding.
                    for (auto &job : jobs) if (job.valid()) job.wait();
                    throw;
                }
                return future;
            }
            std::packaged_task<std::unique_ptr<DiskCachedExpert>()> next(
                [=] { return ReadDiskExpert(gate, down, repackCpu); });
            auto future = next.get_future();
            Submit(Task([next = std::move(next)]() mutable { next(); }), parallelism);
            return future;
        }
        std::future<void> Submit(Task next, int parallelism = 1) {
            auto future = next.get_future();
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (int i = 0; i < parallelism; ++i)
                    if (!workers[i].joinable()) workers[i] = std::thread([this] { Run(); });
                tasks.push_back(std::move(next));
            }
            ready.notify_one();
            return future;
        }
    };

#if defined(USE_CUDA) && !defined(USE_ROCM)
    class DiskMxfp4Upload;
#endif

#ifdef USE_CUDA
    static bool CanDemoteDiskExpert(const DiskCachedExpert &expert) {
        if (expert.device < 0) return false;
        if (expert.restoreFp8) return expert.gate->cudaData && expert.down->cudaData;
        return expert.cudaRecord && expert.gate->dataType == DATA_GGUF_FORMAT &&
               expert.down->dataType == DATA_GGUF_FORMAT && !expert.gate->IsRepacked && !expert.down->IsRepacked;
    }

    static uint64_t DemotedHostBytes(const DiskCachedExpert &expert) {
        uint64_t bytes = 0;
        for (const Data *w : {expert.gate.get(), expert.down.get()}) {
            bytes += expert.restoreFp8 ? uint64_t(w->dims[0]) * w->dims[1] +
                                             uint64_t((w->dims[0] + w->blockK - 1) / w->blockK) *
                                                 (w->dims[1] / 128) * sizeof(float)
                                       : DiskGGUFAllocationBytes(w->GetBytes());
        }
        return bytes;
    }

    static std::unique_ptr<Data> DownloadPlanarFp8(const Data &src, bool interleaved) {
        const int rows = src.dims[0], columns = src.dims[1];
        const size_t pitch = GetDataBytes(FP8_E4M3_BLOCK_128, 1, columns);
        auto dst = std::make_unique<Data>(FP8_E4M3, src.dims);
        dst->blockK = src.blockK;
        dst->blockM = src.blockM;
        const int scaleCols = columns / 128;
        dst->scales.resize(size_t((rows + src.blockK - 1) / src.blockK) * scaleCols);
        dst->Allocate(false);
        const int tile = std::max<int>(1, std::min<size_t>(rows, (2u << 20) / pitch));
        std::vector<uint8_t> packed(size_t(tile) * pitch);
        for (int first = 0; first < rows; first += tile) {
            const int count = std::min(tile, rows - first);
            FastllmCudaCopyFromDeviceToHost(packed.data(),
                                            static_cast<uint8_t *>(src.cudaData) + size_t(first) * pitch,
                                            size_t(count) * pitch);
            for (int i = 0; i < count; ++i) {
                const int row = first + i;
                const int original = interleaved ? row / 2 + (row % 2) * (rows / 2) : row;
                const auto *from = packed.data() + size_t(i) * pitch;
                auto *to = dst->cpuData + size_t(original) * columns;
                for (int col = 0; col < columns; col += 128, from += 128 + sizeof(float)) {
                    memcpy(to + col, from, 128);
                    if (original % src.blockK == 0)
                        memcpy(&dst->scales[size_t(original / src.blockK) * scaleCols + col / 128],
                               from + 128, sizeof(float));
                }
            }
        }
        return dst;
    }

    static std::unique_ptr<Data> AllocateDiskGGUFHost(const Data &src, DiskWeightStorage &storage) {
        auto dst = std::make_unique<Data>(DATA_GGUF_FORMAT, src.ggmlType, src.dims);
        dst->isBasaltWeight = src.isBasaltWeight;
        dst->isGGUFData = src.isGGUFData;
        dst->disableGGUFRepack = true;
        dst->forceGGUFFp32Dequant = src.forceGGUFFp32Dequant;
        const size_t bytes = DiskGGUFAllocationBytes(src.GetBytes());
        storage.allocation = AcquireDiskGGUFBuffer(bytes);
        storage.allocatedBytes = bytes;
        storage.paddingBytes = bytes - src.GetBytes();
        dst->expansionSize = dst->Count(0);
        dst->expansionBytes = src.GetBytes();
        dst->cpuData = storage.allocation.get();
        return dst;
    }

    static std::unique_ptr<DiskCachedExpert> DownloadDiskExpert(const DiskCachedExpert &source) {
        struct DeviceGuard {
            int previous = FastllmCudaGetDevice();
            ~DeviceGuard() { FastllmCudaSetDevice(previous); }
        } guard;
        FastllmCudaSetDevice(source.device);
        auto result = std::make_unique<DiskCachedExpert>();
        if (source.restoreFp8) {
            result->gate = DownloadPlanarFp8(*source.gate, source.interleavedGate);
            result->down = DownloadPlanarFp8(*source.down, false);
            return result;
        }
        const auto copy = [](const Data &src, DiskWeightStorage &storage) {
            auto dst = AllocateDiskGGUFHost(src, storage);
            try {
                PrepareDiskGGUFDownload(storage);
                FastllmCudaCopyFromDeviceToHost(dst->cpuData, src.cudaData, src.GetBytes());
            } catch (...) {
                dst->cpuData = nullptr;
                throw;
            }
            return dst;
        };
        result->gate = copy(*source.gate, result->gateStorage);
        result->down = copy(*source.down, result->downStorage);
        return result;
    }
#endif

#if defined(USE_CUDA) && !defined(USE_ROCM)
    // Serialized by the disk cache lock; every batch drains before reuse.
    // Single-token metadata and activations share one pinned upload.
    struct DiskGGUFDecodeWorkspace {
        Data upload, scratch, activation, values;
        void *host = nullptr;
        void *done = nullptr;
        size_t resultOffset = 0;
        size_t capacity = 0;
        ~DiskGGUFDecodeWorkspace() {
            if (done) { FastllmCudaEventSynchronize(done); FastllmCudaEventDestroy(done); }
            if (host) FastllmCudaHostFree(host);
        }
    };

    struct DiskGGUFReadAhead {
        std::map<const Data *, std::shared_future<const uint8_t *>> items;
        const Data *layer = nullptr;
        uint8_t *storage = nullptr;
        size_t capacity = 0;
        void Clear() {
            for (const auto &item : items) if (item.second.valid()) item.second.wait();
            items.clear(); layer = nullptr;
        }
        void Release() {
            Clear();
            if (storage) FastllmCudaHostFree(storage);
            storage = nullptr; capacity = 0;
        }
        ~DiskGGUFReadAhead() { Release(); }
    };
#endif

    struct DiskMoeAsyncRuntime;
    static void ReleaseDiskMoeAsync(const Data *weight);
    struct DiskExpertCache {
        // Invocations and deferred jobs hold this lock while using entries.
        // Public access also drains pending jobs before eviction or unload.
        std::mutex mutex;
        std::unordered_map<const Data*, DiskExpertEntry> entries;
        std::map<const Data *, std::shared_ptr<DiskMoeAsyncRuntime>> asyncRuntimes;
        uint64_t clock = 0, cpuBytes = 0, cudaGeneration = 0;
        // Bounded notification log for ordinary disk mailboxes. An old reader
        // rebuilds its snapshot after wraparound; no cache entry is retained.
        std::array<DiskExpertEntry *, 4096> cudaChanges{};
        void RecordCudaChange(DiskExpertEntry &entry) {
            cudaChanges[++cudaGeneration % cudaChanges.size()] = &entry;
        }
        uint64_t retiredCpuBytes = 0;
        uint64_t maintenanceCpuBytes = 0, maintenanceGeneration = 0;
        std::shared_future<void> maintenance;
        std::map<int, uint64_t> cudaBytes;
        uint64_t cudaArenaBudget = std::numeric_limits<uint64_t>::max();
        DiskMoeCacheStats stats;
        MoeDecodeScheduler::Estimate canonicalCpuUsPerByte, canonicalUploadUsPerByte, canonicalDownloadUsPerByte;
        std::vector<DiskExpertEntry *> replacementVictims;
        std::vector<DiskMoeReplacementCost::Record> replacementCosts;
        DiskExpertPrefetch prefetch;
        DiskExpertPrefetch streamedPrefetch;
        bool CanonicalReplacementPays(const DiskExpertEntry &candidate, int device, uint64_t bytes,
                                      uint64_t physicalBudget = 0) {
            ++stats.canonicalPromotionChecks;
            const uint64_t budget = physicalBudget ? physicalBudget : GetMoeCudaCacheBytes();
            if (bytes <= budget && cudaBytes[device] <= budget - bytes) return true;
            if (!canonicalCpuUsPerByte.initialized || !canonicalUploadUsPerByte.initialized) return true;
            const auto reject = [&](bool residence = false) {
                ++stats.canonicalPromotionRejects;
                if (residence) ++stats.canonicalResidenceRejects;
                return false;
            };
            if (candidate.cudaEvictionClock && clock - candidate.cudaEvictionClock <
                    DiskMoeReplacementCost::residenceWindow) return reject(true);
            const auto record = [&](DiskExpertEntry *entry) {
                auto *slot = entry->Cuda(device);
                bool download = false;
#ifdef USE_CUDA
                download = !entry->cpu && CanDemoteDiskExpert(*slot) && bool(GetMoeCpuCacheBytes());
#endif
                return DiskMoeReplacementCost::Record{slot->Bytes(), entry->Heat(Epoch()), download};
            };
            // Price H2D and D2H separately using actual bytes and this disk
            // cache's heat window. Every displaced record contributes cost.
            const double download = canonicalDownloadUsPerByte.initialized
                ? canonicalDownloadUsPerByte.us : canonicalUploadUsPerByte.us;
            const DiskMoeReplacementCost::Record proposed{bytes, candidate.Heat(Epoch()), false};
            auto *weakest = Weakest(device, &candidate);
            if (bytes > budget || !weakest) return reject();
            // Usual equal-size replacement: no sorting or temporary allocation.
            if (weakest->Cuda(device)->Bytes() >= cudaBytes[device] - (budget - bytes)) {
                if (clock - weakest->cudaAdmissionClock < DiskMoeReplacementCost::residenceWindow)
                    return reject(true);
                const auto victim = record(weakest);
                if (!DiskMoeReplacementCost::Pays(proposed, &victim, 1,
                        canonicalCpuUsPerByte.us, canonicalUploadUsPerByte.us, download)) return reject();
                return true;
            }
            replacementVictims.clear(); replacementCosts.clear();
            for (auto *entry : Heap(device)) if (entry != &candidate) replacementVictims.push_back(entry);
            std::sort(replacementVictims.begin(), replacementVictims.end(),
                [&](auto *a, auto *b) { return Colder(a, b); });
            uint64_t used = cudaBytes[device];
            for (auto *entry : replacementVictims) {
                if (used <= budget - bytes) break;
                if (clock - entry->cudaAdmissionClock < DiskMoeReplacementCost::residenceWindow)
                    return reject(true);
                used -= entry->Cuda(device)->Bytes();
                replacementCosts.push_back(record(entry));
            }
            if (used > budget - bytes) return reject();
            if (!DiskMoeReplacementCost::Pays(proposed, replacementCosts,
                    canonicalCpuUsPerByte.us, canonicalUploadUsPerByte.us, download)) return reject();
            return true;
        }
        std::unique_lock<std::mutex> Lock() {
            std::unique_lock<std::mutex> lock(mutex);
            while (maintenance.valid()) {
                auto pending = maintenance;
                const auto generation = maintenanceGeneration;
                lock.unlock();
                pending.wait();
                lock.lock();
                if (generation == maintenanceGeneration) maintenance = {};
                // Clear a failed job before propagating, so unload can still
                // acquire the cache and retire its remaining entries.
                pending.get();
            }
            return lock;
        }
        uint64_t CpuBudget(uint64_t budget) const {
            const uint64_t reserve = DiskWeightWorkspaceBudget(budget);
            return budget - std::min(budget, reserve + maintenanceCpuBytes);
        }
        template<class Work> void Defer(Work work, uint64_t hostBytes = 0) {
            AssertInFastLLM(!maintenance.valid(), "Disk cache maintenance is already pending.\n");
            maintenanceCpuBytes = hostBytes;
            ++maintenanceGeneration;
            try {
                maintenance = prefetch.Submit(std::packaged_task<void()>([this, work = std::move(work)]() mutable {
                    std::lock_guard<std::mutex> lock(mutex);
                    struct ReleaseBudget {
                        uint64_t &bytes;
                        ~ReleaseBudget() { bytes = 0; }
                    } release{maintenanceCpuBytes};
                    work();
                })).share();
            } catch (...) {
                maintenanceCpuBytes = 0;
                throw;
            }
            ++stats.asyncMaintenance;
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        std::map<int, std::shared_ptr<DiskMxfp4Upload>> uploads;
        std::map<int, std::unique_ptr<FastllmCudaV41DiskStaging>> ggufStaging;
        std::map<int, Data> ggufWorkspace;
        std::map<int, std::unique_ptr<DiskGGUFDecodeWorkspace>> ggufDecodeWorkspace;
        DiskGGUFReadAhead ggufReadAhead;
#endif
        std::vector<DiskExpertEntry*> cpuHeap;
        uint64_t cpuHeapEpoch = 0;
        std::map<int, std::vector<DiskExpertEntry *>> cudaHeaps;
        std::map<int, uint64_t> cudaHeapEpochs;

        uint64_t Epoch() const { return clock / 4096; }
        bool Colder(const DiskExpertEntry *a, const DiskExpertEntry *b) const {
            unsigned ah = a->Heat(Epoch()), bh = b->Heat(Epoch());
            return ah != bh ? ah < bh : a->lastUse < b->lastUse;
        }
        std::vector<DiskExpertEntry *> &Heap(int device) {
            return device < 0 ? cpuHeap : cudaHeaps[device];
        }
        size_t &HeapIndex(DiskExpertEntry &entry, int device) {
            return device < 0 ? entry.cpuHeapIndex : entry.cudaHeapIndices[device];
        }
        uint64_t &HeapEpoch(int device) {
            return device < 0 ? cpuHeapEpoch : cudaHeapEpochs[device];
        }
        void SwapHeap(size_t a, size_t b, int device) {
            auto &heap = Heap(device);
            std::swap(heap[a], heap[b]);
            HeapIndex(*heap[a], device) = a;
            HeapIndex(*heap[b], device) = b;
        }
        void SiftDown(size_t index, int device) {
            auto &heap = Heap(device);
            while (index * 2 + 1 < heap.size()) {
                size_t child = index * 2 + 1;
                if (child + 1 < heap.size() && Colder(heap[child + 1], heap[child])) ++child;
                if (!Colder(heap[child], heap[index])) break;
                SwapHeap(index, child, device);
                index = child;
            }
        }
        void FixHeap(size_t index, int device) {
            auto &heap = Heap(device);
            if (index && Colder(heap[index], heap[(index - 1) / 2])) {
                do {
                    size_t parent = (index - 1) / 2;
                    SwapHeap(index, parent, device);
                    index = parent;
                } while (index && Colder(heap[index], heap[(index - 1) / 2]));
            } else SiftDown(index, device);
        }
        void RefreshHeap(int device) {
            if (HeapEpoch(device) == Epoch()) return;
            // Aging changes every resident key together. Rebuild once per
            // epoch, then maintain the exact heat/last-use order on touches.
            HeapEpoch(device) = Epoch();
            for (size_t i = Heap(device).size() / 2; i > 0; --i) SiftDown(i - 1, device);
        }
        void Admit(DiskExpertEntry &entry, std::unique_ptr<DiskCachedExpert> expert, int device) {
            RefreshHeap(device);
            const uint64_t bytes = expert->Bytes();
            auto &heap = Heap(device);
            const size_t index = heap.size();
            heap.push_back(&entry);
            HeapIndex(entry, device) = index;
            Slot(entry, device) = std::move(expert);
            (device < 0 ? cpuBytes : cudaBytes[device]) += bytes;
            if (device >= 0) { entry.cudaAdmissionClock = clock; RecordCudaChange(entry); }
            FixHeap(index, device);
        }
        void AdmitCpu(DiskExpertEntry &entry, std::unique_ptr<DiskCachedExpert> expert) {
            Admit(entry, std::move(expert), -1);
        }
        // A capacity miss leaves canonical CPU storage intact. Publish only
        // successful uploads, or return the source to the bounded RAM tier.
        void FinishPromotion(DiskExpertEntry &entry, std::unique_ptr<DiskCachedExpert> &expert,
                             int device, bool uploaded) {
            if (uploaded) {
                Admit(entry, std::move(expert), device);
                Evict(entry, -1);
                ++stats.uploads;
            } else if (expert && MakeRoom(&entry, -1, expert->Bytes(), GetMoeCpuCacheBytes())) {
                AdmitCpu(entry, std::move(expert));
            }
        }
        void RemoveHeap(DiskExpertEntry &entry, int device) {
            auto &heap = Heap(device);
            size_t index = HeapIndex(entry, device);
            AssertInFastLLM(index < heap.size() && heap[index] == &entry,
                            "Disk expert heap entry is invalid.\n");
            SwapHeap(index, heap.size() - 1, device);
            heap.pop_back();
            HeapIndex(entry, device) = std::numeric_limits<size_t>::max();
            if (index < heap.size()) FixHeap(index, device);
        }
        DiskExpertEntry *Weakest(int device, const DiskExpertEntry *except = nullptr) {
            RefreshHeap(device);
            auto &heap = Heap(device);
            auto *weakest = heap.empty() ? nullptr : heap.front();
            if (weakest && weakest == except) {
                weakest = heap.size() > 1 ? heap[1] : nullptr;
                if (heap.size() > 2 && (!weakest || Colder(heap[2], weakest))) weakest = heap[2];
            }
            return weakest;
        }
        void Touch(DiskExpertEntry &entry, int routes, int tokens) {
            ++clock;
            // Normalize by batch size: scanning a large prefill must not make
            // every expert hotter than an expert repeatedly used by decode.
            entry.heat = std::min(255u, entry.Heat(Epoch()) +
                (unsigned)std::max(1, std::min(8, (8 * routes + tokens - 1) / tokens)));
            entry.epoch = Epoch();
            entry.lastUse = clock;
            entry.visits = std::min(2u, entry.visits + 1);
            if (cpuHeapEpoch != Epoch()) RefreshHeap(-1);
            else if (entry.cpu) FixHeap(entry.cpuHeapIndex, -1);
            for (const auto &item : entry.cuda) if (item.second) {
                const int device = item.first;
                if (HeapEpoch(device) != Epoch()) RefreshHeap(device);
                else FixHeap(HeapIndex(entry, device), device);
            }
        }
        std::unique_ptr<DiskCachedExpert> &Slot(DiskExpertEntry &entry, int device) {
            return device < 0 ? entry.cpu : entry.cuda[device];
        }
        std::unique_ptr<DiskCachedExpert> TakeCpu(DiskExpertEntry &entry) {
            AssertInFastLLM(entry.cpu != nullptr, "Missing CPU promotion source.\n");
            RefreshHeap(-1);
            RemoveHeap(entry, -1);
            cpuBytes -= entry.cpu->Bytes();
            ++stats.cpuEvictions;
            return std::move(entry.cpu);
        }
        void Evict(DiskExpertEntry &entry, int device,
                   std::unique_ptr<DiskCachedExpert> *recycled = nullptr) {
            auto &slot = Slot(entry, device);
            if (!slot) return;
            const uint64_t bytes = slot->Bytes();
            RefreshHeap(device);
            RemoveHeap(entry, device);
            if (device < 0) retiredCpuBytes += bytes - slot->RecycleCpuStorage();
            (device < 0 ? cpuBytes : cudaBytes[device]) -= bytes;
            ++(device < 0 ? stats.cpuEvictions : stats.cudaEvictions);
            if (device >= 0) { entry.cudaEvictionClock = clock; RecordCudaChange(entry); }
            if (recycled) *recycled = std::move(slot);
            else slot.reset();
        }
        void DemoteExpert(DiskExpertEntry &victim, int device) {
#ifdef USE_CUDA
            auto &slot = Slot(victim, device);
            if (device < 0 || !slot || victim.cpu || !CanDemoteDiskExpert(*slot) ||
                !GetMoeCpuCacheBytes() || !MakeRoom(&victim, -1,
                    DemotedHostBytes(*slot), GetMoeCpuCacheBytes())) return;
            const auto started = std::chrono::steady_clock::now();
            auto host = DownloadDiskExpert(*slot);
            const uint64_t moved = slot->Bytes();
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - started).count();
            if (moved) canonicalDownloadUsPerByte.Observe(us / moved);
            stats.canonicalDownloadUs += uint64_t(us);
            AdmitCpu(victim, std::move(host));
            ++stats.cudaDemotions;
            stats.cudaDemotionBytes += moved;
#endif
        }
        bool MakeRoom(DiskExpertEntry *candidate, int device, uint64_t bytes, uint64_t budget,
                      std::unique_ptr<DiskCachedExpert> *recycled = nullptr, bool apply = true) {
            if (device < 0) budget = CpuBudget(budget);
            if (bytes > budget) return false;
            uint64_t used = device < 0 ? cpuBytes : cudaBytes[device];
            if (used <= budget - bytes) return true;
            const auto epoch = Epoch();
            auto colder = [&](auto *a, auto *b) {
                unsigned ah = a->Heat(epoch), bh = b->Heat(epoch);
                return ah != bh ? ah < bh : a->lastUse < b->lastUse;
            };
            DiskExpertEntry *weakest = Weakest(device, candidate);
            // Unused preload entries must not block the first real request's
            // working set. Ordinary scan-resistant admission stays unchanged.
            if (candidate && candidate->visits < 2 && (!weakest || weakest->visits)) return false;
            if (!weakest || (candidate &&
                candidate->Heat(epoch) <= weakest->Heat(epoch) + (device < 0 ? 0 : 16))) return false;
            // Equal-size routed experts need only one victim. Preserve the
            // admission order while avoiding sorting the whole resident cache.
            auto evict = [&](DiskExpertEntry &victim) {
                auto &slot = Slot(victim, device);
                // Hand one exact-size CUDA record straight to its replacement.
                // No idle allocator pool survives an admission or budget trim.
                bool reuse = recycled && !*recycled && device >= 0 &&
                    slot->cudaRecord && slot->Bytes() == bytes;
                DemoteExpert(victim, device);
                Evict(victim, device, reuse ? recycled : nullptr);
            };
            if (Slot(*weakest, device)->Bytes() >= used - (budget - bytes)) {
                if (apply) evict(*weakest);
                return true;
            }
            std::vector<DiskExpertEntry*> victims;
            for (auto *entry : Heap(device)) if (entry != candidate) victims.push_back(entry);
            std::sort(victims.begin(), victims.end(), colder);
            size_t count = 0;
            while (used > budget - bytes && count < victims.size()) {
                auto *victim = victims[count++];
                // Strict admission resists cyclic scans with a small cache.
                if (candidate && ((candidate->visits < 2 && victim->visits) ||
                    candidate->Heat(epoch) <= victim->Heat(epoch) + (device < 0 ? 0 : 16))) return false;
                used -= Slot(*victim, device)->Bytes();
            }
            if (used > budget - bytes) return false;
            if (apply) for (size_t i = 0; i < count; ++i) evict(*victims[i]);
            return true;
        }
        void TrimPackedCuda(int device, uint64_t budget) {
#ifdef USE_CUDA
            // Logical eviction can leave a few records pinning many 64-MiB
            // blocks. A changed budget must reclaim physical allocations too.
            // The cache lock has drained readers and deferred uploads here.
            struct Block {
                std::shared_ptr<DiskCudaBlock> storage;
                std::vector<DiskExpertEntry *> entries;
                uint64_t heat = 0;
            };
            std::vector<Block> blocks;
            std::unordered_map<DiskCudaBlock *, size_t> positions;
            uint64_t reserved = 0;
            {
                auto &arena = GetDiskCudaArena();
                std::lock_guard<std::mutex> guard(arena.mutex);
                for (const auto &weak : arena.blocks) if (auto block = weak.lock()) {
                    if (block->device != device) continue;
                    positions.emplace(block.get(), blocks.size());
                    reserved += block->bytes;
                    blocks.push_back({std::move(block), {}, 0});
                }
            }
            uint64_t separate = 0;
            for (auto *entry : Heap(device)) {
                auto *expert = entry->Cuda(device);
                auto *owner = std::get_deleter<DiskCudaRecordDeleter>(expert->cudaAllocation);
                if (!owner) { separate += expert->Bytes(); continue; }
                auto &block = blocks.at(positions.at(owner->block.get()));
                block.entries.push_back(entry);
                block.heat += entry->Heat(Epoch());
            }
            budget -= std::min(budget, separate);
            if (reserved <= budget) return;
            // Keep the blocks with the most heat per byte. Forced shrink can
            // drop an entire block; checkpoint weights remain reloadable, and
            // the existing bounded DDR tier receives eligible demotions.
            std::stable_sort(blocks.begin(), blocks.end(), [](const auto &a, const auto &b) {
                return double(a.heat) / a.storage->bytes < double(b.heat) / b.storage->bytes;
            });
            for (auto &block : blocks) {
                if (reserved <= budget) break;
                std::stable_sort(block.entries.begin(), block.entries.end(), [&](auto *a, auto *b) {
                    return Colder(b, a);
                });
                for (auto *entry : block.entries) {
                    DemoteExpert(*entry, device);
                    Evict(*entry, device);
                }
                reserved -= block.storage->bytes;
                block.storage.reset();
            }
#endif
        }
        void Trim() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!GetMoeCudaCacheBytes()) uploads.clear();
#endif
            MakeRoom(nullptr, -1, 0, GetMoeCpuCacheBytes());
            retiredCpuBytes += GetDiskWeightBufferPool().Trim();
            const uint64_t budget = GetMoeCudaCacheBytes();
            for (const auto &item : cudaBytes) {
                MakeRoom(nullptr, item.first, 0, budget);
                // Allocations already respect an unchanged arena budget.
                // Avoid scanning blocks on the ordinary per-layer path.
                if (cudaArenaBudget != budget) TrimPackedCuda(item.first, budget);
            }
            cudaArenaBudget = budget;
        }
        bool NeedsReclaimCpu() {
            retiredCpuBytes += GetDiskWeightBufferPool().Trim();
#if defined(__linux__) && defined(__GLIBC__)
            uint64_t threshold = std::min<uint64_t>(256ULL << 20,
                std::max<uint64_t>(1ULL << 20, GetMoeCpuCacheBytes() / 16));
            return retiredCpuBytes >= threshold;
#else
            return false;
#endif
        }
        void ReclaimCpu(bool force = false) {
#if defined(__linux__) && defined(__GLIBC__)
            // Freed expert buffers can otherwise remain in glibc arenas,
            // retaining gigabytes beyond the live RAM cache after replacement.
            const bool needed = NeedsReclaimCpu();
            if (retiredCpuBytes && (force || needed)) {
                malloc_trim(0);
                ++stats.cpuReclaims;
                retiredCpuBytes = 0;
            }
#endif
        }
    };

    static DiskExpertCache &GetDiskExpertCache() {
        // Data destructors retire their entries. Avoid static destruction order
        // dependencies between the executor, CUDA runtime and model weights.
        static auto *cache = new DiskExpertCache;
        return *cache;
    }

    uint64_t PreloadDiskMoeCache(const std::vector<std::vector<Data*>> &layers) {
        auto &cache = GetDiskExpertCache();
        auto guard = cache.Lock();
        cache.Trim();
        const uint64_t budget = cache.CpuBudget(GetMoeCpuCacheBytes());
        if (cache.cpuBytes >= budget) return 0;
        uint64_t remaining = budget - cache.cpuBytes;
        std::vector<std::pair<const Data*, const Data*>> selected;
        std::unordered_set<const Data*> seen;
        auto supported = [](const Data *w) {
            if (!w || !w->isDiskWeight || w->dims.size() != 2 ||
                !w->scales.empty() || !w->mins.empty() || !w->zeros.empty() ||
                !w->halfScales.empty() || !w->perChannelsConfigs.empty()) return false;
            if (w->dataType == NVFP4) return w->blockK == 1 && w->blockM == 32;
            if (w->dataType != DATA_GGUF_FORMAT || w->IsRepacked || w->diskWeightParts.empty()) return false;
            // Only complete canonical GGUF records have a predictable RAM
            // charge before reading. Reject partial/oversized metadata.
            uint64_t bytes = 0, payload = w->GetBytes();
            for (const auto &part : w->diskWeightParts) {
                if (part.fileOffset < 0 || part.isScalePart || part.bytes > payload - bytes) return false;
                bytes += part.bytes;
            }
            return bytes && bytes == payload;
        };
        size_t columns = 0;
        for (const auto &table : layers) columns = std::max(columns, table.size());
        // Spread cold entries across layers instead of filling only a prefix
        // of the model. Shared experts keep their own placement.
        for (size_t i = 2; i + 1 < columns; i += 2) {
            for (const auto &table : layers) {
                if (i + 1 >= table.size()) continue;
                const Data *gate = table[i], *down = table[i + 1];
                if (!supported(gate) || !supported(down) || !seen.insert(gate).second) continue;
                auto found = cache.entries.find(gate);
                if (found != cache.entries.end() && (found->second.cpu ||
                    std::any_of(found->second.cuda.begin(), found->second.cuda.end(),
                        [](const auto &item) { return bool(item.second); }))) continue;
                uint64_t bytes = 0;
                bool fits = true;
                for (const Data *w : {gate, down}) {
                    // Preload must reserve alignment padding before queuing a
                    // read, using the same direct-I/O policy as ReadDiskExpert.
                    DiskExpertReadScope scope;
                    const DiskNativeReadPlan direct(*w);
                    const uint64_t allocated = DiskGGUFUsesMappedStorage(*w)
                        ? DiskGGUFAllocationBytes(w->GetBytes()) : direct.bytes ? direct.bytes : w->GetBytes();
                    if (allocated > remaining - bytes) { fits = false; break; }
                    bytes += allocated;
                }
                if (!fits || !bytes) continue;
                remaining -= bytes;
                selected.emplace_back(gate, down);
            }
        }
        // Reserve every queued payload against the budget before allocation.
        // Two existing I/O workers suffice; no second copy or persistent pool.
        std::deque<std::future<std::unique_ptr<DiskCachedExpert>>> pending;
        struct WaitPending {
            decltype(pending) &reads;
            ~WaitPending() { for (auto &read : reads) if (read.valid()) read.wait(); }
        } waitPending{pending};
        size_t next = 0;
        auto enqueue = [&] {
            if (next == selected.size()) return;
            pending.emplace_back();
            const auto &pair = selected[next++];
            pending.back() = cache.prefetch.Read(pair.first, pair.second, false, 2);
        };
        enqueue();
        enqueue();
        uint64_t added = 0;
        for (const auto &pair : selected) {
            auto expert = pending.front().get();
            pending.pop_front();
            for (const Data *w : {pair.first, pair.second})
                for (const auto &part : w->diskWeightParts) cache.stats.diskBytes += part.bytes;
            const uint64_t bytes = expert->Bytes();
            AssertInFastLLM(bytes <= budget - cache.cpuBytes, "Disk expert preload exceeded RAM budget.\n");
            cache.AdmitCpu(cache.entries[pair.first], std::move(expert));
            added += bytes;
            enqueue();
        }
        return added;
    }

    DiskMoeCacheStats GetDiskMoeCacheStats() {
        auto &cache = GetDiskExpertCache();
        auto guard = cache.Lock();
        auto result = cache.stats;
        result.cpuBytes = cache.cpuBytes;
        GetDiskWeightBufferPool().Stats(result);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        result.decodeHandoffD2HCopies = DiskMoeHandoffCounters::downloads.load(std::memory_order_relaxed);
        result.decodeHandoffD2HBytes = DiskMoeHandoffCounters::downloadBytes.load(std::memory_order_relaxed);
        result.decodeHandoffWaitUs = DiskMoeHandoffCounters::waitUs.load(std::memory_order_relaxed);
        result.decodeOutputH2DCopies = DiskMoeHandoffCounters::uploads.load(std::memory_order_relaxed);
        result.decodeOutputH2DBytes = DiskMoeHandoffCounters::uploadBytes.load(std::memory_order_relaxed);
        result.residentReadbackCopies = DiskMoeHandoffCounters::readbacks.load(std::memory_order_relaxed);
        result.residentReadbackBytes = DiskMoeHandoffCounters::readbackBytes.load(std::memory_order_relaxed);
        result.residentReadbackWaitUs = DiskMoeHandoffCounters::readbackWaitUs.load(std::memory_order_relaxed);
#endif
        for (const auto &item : cache.cudaBytes) result.cudaBytes += item.second;
#ifdef USE_NUMAS
        AddDiskCompactStats(result);
#endif
        return result;
    }

    void TrimDiskMoeCache() {
        auto &cache = GetDiskExpertCache();
        auto guard = cache.Lock();
        cache.Trim();
        cache.ReclaimCpu(true);
#ifdef USE_NUMAS
        TrimDiskCompact();
#endif
    }

    void ReleaseDiskMoeCache(const Data *weight) {
#ifdef USE_NUMAS
        ReleaseDiskCompact(weight);
#endif
        auto &cache = GetDiskExpertCache();
        auto guard = cache.Lock();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (cache.ggufReadAhead.items.count(weight)) cache.ggufReadAhead.Clear();
#endif
        ReleaseDiskMoeAsync(weight);
        auto it = cache.entries.find(weight);
        if (it == cache.entries.end()) return;
        cache.Evict(it->second, -1);
        for (auto &item : it->second.cuda) cache.Evict(it->second, item.first);
        cache.entries.erase(it);
        if (cache.entries.empty()) {
            cache.canonicalCpuUsPerByte = {};
            cache.canonicalUploadUsPerByte = {};
            cache.canonicalDownloadUsPerByte = {};
            cache.replacementVictims.clear();
            cache.replacementCosts.clear();
            cache.retiredCpuBytes += GetDiskWeightBufferPool().Clear();
#if defined(USE_CUDA) && !defined(USE_ROCM)
            cache.uploads.clear();
            cache.ggufStaging.clear();
            cache.ggufWorkspace.clear();
            cache.ggufDecodeWorkspace.clear();
            cache.ggufReadAhead.Release();
#endif
        }
        cache.ReclaimCpu(cache.entries.empty());
    }

#ifdef USE_CUDA
    static bool DiskV41GGUFPair(const Data &gate, const Data &down);
#endif

    void PrefetchDiskMoeV41(const std::vector<Data *> &weights, int rows) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (rows <= 32 || weights.size() < 4 || !weights[2] ||
            !weights[2]->isDiskWeight || weights[2]->dataType != DATA_GGUF_FORMAT ||
            !DiskMoeGpuPrefillEnabled() || rows < DiskMoeGpuPrefillMinTokens()) return;
        auto &cache = GetDiskExpertCache();
        auto lock = cache.Lock();
        auto &ahead = cache.ggufReadAhead;
        if (ahead.layer == weights[2]) return;
        ahead.Clear();
        std::vector<int> selected;
        const int device = FastllmCudaGetDevice();
        for (size_t e = 2; e + 1 < weights.size(); e += 2) {
            if (!weights[e] || !weights[e + 1] || !weights[e]->isDiskWeight || !weights[e + 1]->isDiskWeight ||
                !DiskV41GGUFPair(*weights[e], *weights[e + 1])) return;
            const auto it = cache.entries.find(weights[e]);
            if (it == cache.entries.end() || it->second.cpu || it->second.Cuda(device)) continue;
            // Prior prefill frequency predicts use by any row, never the
            // router's selected IDs. A miss is discarded, not used for math.
            const float p = std::clamp(it->second.prefillFrequency, 0.f, 1.f);
            if (p > 0 && -std::expm1(rows * std::log1p(-p)) >= .9) selected.push_back(e);
        }
        std::stable_sort(selected.begin(), selected.end(), [&](int a, int b) {
            return cache.entries.at(weights[a]).prefillFrequency > cache.entries.at(weights[b]).prefillFrequency;
        });
        if (selected.size() > 8) selected.resize(8);
        if (selected.empty()) return;
        size_t bytes = 0;
        for (int e : selected) for (int part = 0; part < 2; ++part)
            bytes += (weights[e + part]->GetBytes() + 8192 + 4095) & ~size_t(4095);
        if (bytes > ahead.capacity) {
            if (ahead.storage) FastllmCudaHostFree(ahead.storage);
            ahead.storage = nullptr; ahead.capacity = 0;
            ahead.storage = static_cast<uint8_t *>(FastllmCudaHostMalloc(bytes));
            ahead.capacity = bytes;
        }
        ahead.layer = weights[2];
        size_t offset = 0;
        for (int e : selected) for (int part = 0; part < 2; ++part) {
            const auto *weight = weights[e + part];
            const size_t capacity = (weight->GetBytes() + 8192 + 4095) & ~size_t(4095);
            auto *storage = ahead.storage + offset;
            auto &ready = ahead.items[weight];
            std::packaged_task<const uint8_t *()> job([=] { return ReadDiskGGUFPinned(*weight, storage, capacity); });
            ready = job.get_future().share();
            cache.streamedPrefetch.Submit(std::packaged_task<void()>([job = std::move(job)]() mutable { job(); }), 8);
            for (const auto &p : weight->diskWeightParts) cache.stats.diskBytes += p.bytes;
            offset += capacity;
        }
#endif
    }

#ifdef USE_CUDA
    static DataType DiskCudaWeightType(const Data &source) {
#ifndef USE_ROCM
        if (source.dataType == DataType::DATA_GGUF_FORMAT && !source.IsRepacked &&
            source.dims.size() == 2 &&
            FastllmCudaMoeGGUFCacheSupported(source.ggmlType, source.dims[1]))
            return DataType::DATA_GGUF_FORMAT;
#endif
        if (source.dataType == DataType::NVFP4 && source.scales.empty() &&
            source.blockK == 1 && source.blockM == 32 && source.dims[1] % 32 == 0)
            return DataType::NVFP4_BLOCK_32_E8M0;
        if (source.dataType == DataType::FP8_E4M3 && source.blockK > 0 && source.blockM == 128)
            return DataType::FP8_E4M3_BLOCK_128;
        if (source.dataType == DataType::FLOAT32 || source.dataType == DataType::FLOAT16 ||
            source.dataType == DataType::BFLOAT16 || source.dataType == DataType::FP8_E4M3_BLOCK_128)
            return source.dataType;
        return DataType::DATA_AUTO_NONE;
    }

    static uint64_t DiskCudaExpertBytes(const DiskCachedExpert &expert) {
        uint64_t bytes = 0;
        for (const Data *weight : {expert.gate.get(), expert.down.get()}) {
            auto type = DiskCudaWeightType(*weight);
            if (type == DataType::DATA_AUTO_NONE) return 0;
            bytes += type == DataType::DATA_GGUF_FORMAT ? weight->GetBytes() :
                GetDataBytes(type, weight->dims[0], weight->dims[1]);
        }
        return bytes;
    }

    static std::unique_ptr<Data> DiskCudaWeight(const Data &source, bool cross) {
        auto type = DiskCudaWeightType(source);
        if (type == DataType::DATA_AUTO_NONE) return nullptr;
        auto result = std::make_unique<Data>(type);
        result->ggmlType = source.ggmlType;
        result->isBasaltWeight = source.isBasaltWeight;
        result->isGGUFData = source.isGGUFData;
        result->disableGGUFRepack = source.dataType == DataType::DATA_GGUF_FORMAT;
        result->forceGGUFFp32Dequant = source.forceGGUFFp32Dequant;
        result->Resize(source.dims);
        result->blockK = source.blockK;
        result->blockM = source.blockM;
        result->scales = source.scales;
        result->Allocate(false);
        if (type == DataType::NVFP4_BLOCK_32_E8M0 || source.dataType == DataType::FP8_E4M3) {
            // Pack blocks and interleave gate/up rows in one bounded pass.
            // The RAM cache keeps its original CPU layout; only the temporary
            // CUDA record changes layout, with no full-matrix reorder copy.
            const int rows = source.dims[0], columns = source.dims[1];
            AssertInFastLLM(!cross || rows % 2 == 0, "Disk MoE gate/up rows must be even.\n");
            const size_t pitch = GetDataBytes(type, 1, columns);
            const int scaleColumns = (columns + source.blockM - 1) / source.blockM;
            if (type == DataType::FP8_E4M3_BLOCK_128) {
                AssertInFastLLM(source.scales.size() >=
                    size_t((rows + source.blockK - 1) / source.blockK) * scaleColumns,
                    "Disk MoE FP8 scale metadata is invalid.\n");
            }
            const auto pack = [&](int first, int last) {
                for (int row = first; row < last; ++row) {
                    const int original = cross ? row / 2 + (row % 2) * (rows / 2) : row;
                    uint8_t *dst = result->cpuData + size_t(row) * pitch;
                    if (type == DataType::NVFP4_BLOCK_32_E8M0) {
                        const int blocks = columns / 32;
                        const size_t base = size_t(original) * blocks;
                        const uint8_t *scales = source.cpuData + source.Count(0) / 2;
                        for (int block = 0; block < blocks; ++block) {
                            memcpy(dst + size_t(block) * 17, source.cpuData + (base + block) * 16, 16);
                            dst[size_t(block) * 17 + 16] = scales[base + block];
                        }
                    } else {
                        if (columns % 128) memset(dst, 0, pitch);
                        for (int block = 0; block < scaleColumns; ++block) {
                            const int count = std::min(128, columns - block * 128);
                            memcpy(dst, source.cpuData + size_t(original) * columns + block * 128, count);
                            dst += count;
                            const float scale = source.scales[size_t(original / source.blockK) * scaleColumns + block];
                            memcpy(dst, &scale, sizeof(scale)); dst += sizeof(scale);
                        }
                    }
                }
            };
            struct PackOp : MultiThreadBaseOp {
                const decltype(pack) &run; int first, last;
                PackOp(const decltype(pack) &run, int first, int last) : run(run), first(first), last(last) {}
                void Run() override { run(first, last); }
            };
            auto *pool = GetAlivePool();
            const int first = pool->curActivateThreadInterval.first;
            const int threads = std::max(1, std::min({rows / 128,
                pool->curActivateThreadInterval.second - first, 16}));
            if (threads == 1 || result->GetBytes() < (1ULL << 20)) pack(0, rows);
            else {
                std::vector<std::unique_ptr<PackOp>> ops;
                for (int i = 0; i < threads; ++i) {
                    ops.emplace_back(new PackOp(pack, rows * i / threads, rows * (i + 1) / threads));
                    pool->PushOp(first + i, ops.back().get());
                }
                for (int i = 0; i < threads; ++i) pool->Wait(first + i);
            }
            result->scales.clear(); result->scales.shrink_to_fit();
        } else {
            memcpy(result->cpuData, source.cpuData, source.GetBytes());
            if (cross) CrossSwigluReorderWeightInPlace(*result);
        }
        return result;
    }

    static std::unique_ptr<DiskCachedExpert> DiskCudaExpert(const DiskCachedExpert &host,
                                                          MoeGateType gateType, bool canonicalGGUF = false, bool restoreFp8 = false) {
        std::unique_ptr<DiskCachedExpert> gpu(new DiskCachedExpert);
        gpu->restoreFp8 = restoreFp8 && host.gate->dataType == FP8_E4M3 && host.down->dataType == FP8_E4M3 &&
                          host.gate->blockM == 128 && host.down->blockM == 128 && host.gate->blockK > 0 && host.down->blockK > 0 &&
                          host.gate->dims[1] % 128 == 0 && host.down->dims[1] % 128 == 0;
        gpu->interleavedGate = !canonicalGGUF && gateType != MoeGateGeglu;
        gpu->gate = DiskCudaWeight(*host.gate, !canonicalGGUF && gateType != MoeGateGeglu);
        gpu->down = DiskCudaWeight(*host.down, false);
        if (!gpu->gate || !gpu->down) return nullptr;
        return gpu;
    }

    static uint64_t UploadDiskExpert(DiskCachedExpert &expert, int device, bool &uploaded,
                                 std::unique_ptr<DiskCachedExpert> recycled = nullptr,
                                 DiskExpertEntry *candidate = nullptr) {
        uploaded = false;
        struct RestoreDevice {
            int previous = FastllmCudaGetDevice();
            ~RestoreDevice() { FastllmCudaSetDevice(previous); }
        } restore;
        FastllmCudaSetDevice(device);
        const auto started = std::chrono::steady_clock::now();
        const uint64_t hostBytes = expert.Bytes();
        // Preserve separately aligned allocations for other layouts. Native
        // block-32 experts may share a record when down retains CUDA alignment.
        const bool combined = (expert.gate->dataType == DataType::DATA_GGUF_FORMAT &&
                               expert.down->dataType == DataType::DATA_GGUF_FORMAT) ||
            (expert.gate->dataType == DataType::NVFP4_BLOCK_32_E8M0 &&
             expert.down->dataType == DataType::NVFP4_BLOCK_32_E8M0 &&
             expert.gate->GetBytes() % 256 == 0);
        const size_t recordBytes = expert.gate->GetBytes() + expert.down->GetBytes();
        if (combined && recycled && recycled->device == device && recycled->cudaRecord &&
            recycled->gate->GetBytes() + recycled->down->GetBytes() == recordBytes) {
            expert.cudaRecord = recycled->cudaRecord;
            expert.cudaAllocation = std::move(recycled->cudaAllocation);
            recycled->cudaRecord = nullptr;
        }
        recycled.reset();
        if (combined && !expert.cudaRecord) {
            if (expert.packedCuda) {
                expert.cudaAllocation = AcquireDiskCudaRecord(recordBytes, device);
                if (!expert.cudaAllocation) {
                    // Free holes may be smaller than this record even when
                    // the payload counter has room. Apply the same heat-based
                    // admission to one eviction, then retry once. Otherwise a
                    // fragmented full arena would freeze its initial contents.
                    auto &cache = GetDiskExpertCache();
                    const uint64_t used = cache.cudaBytes[device];
                    if (candidate && used) {
                        std::unique_ptr<DiskCachedExpert> victim;
                        const uint64_t limit = std::min<uint64_t>(GetMoeCudaCacheBytes(), used + recordBytes - 1);
                        if (!cache.CanonicalReplacementPays(*candidate, device, recordBytes, limit)) return 0;
                        if (cache.MakeRoom(candidate, device, recordBytes, limit, &victim))
                            return UploadDiskExpert(expert, device, uploaded, std::move(victim));
                    }
                    return 0; // Capacity miss: keep the CPU expert valid.
                }
                expert.cudaRecord = expert.cudaAllocation.get();
            } else expert.cudaRecord = FastllmCudaDirectMalloc(recordBytes);
        }
        expert.device = device;
        size_t offset = 0;
        for (Data *weight : {expert.gate.get(), expert.down.get()}) {
            // Use dedicated storage so trims return VRAM to the driver; an
            // exact-size replacement can inherit its victim's record above.
            weight->directMemory = true;
            weight->cudaDataBorrowed = combined;
            weight->cudaData = combined ? static_cast<uint8_t *>(expert.cudaRecord) + offset :
                FastllmCudaDirectMalloc(weight->GetBytes());
            FastllmCudaCopyFromHostToDevice(weight->cudaData, weight->cpuData, weight->GetBytes());
            weight->dataDevice = DataDevice::CUDA;
            weight->dataDeviceIds = {device};
            const auto &storage = weight == expert.gate.get() ? expert.gateStorage : expert.downStorage;
            if (!storage.allocation) delete[] weight->cpuData;
            weight->cpuData = nullptr;
            offset += weight->GetBytes();
        }
        // Canonical GGUF promotions can transfer ownership of the original
        // disk/RAM allocation, avoiding a full host staging copy. Return its
        // aligned allocation to the bounded workspace pool only after H2D.
        const uint64_t retired = hostBytes - expert.RecycleCpuStorage();
        if (expert.gate->dataType == DATA_GGUF_FORMAT && recordBytes) {
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
            GetDiskExpertCache().canonicalUploadUsPerByte.Observe(us / recordBytes);
            GetDiskExpertCache().stats.canonicalUploadBytes += recordBytes;
            GetDiskExpertCache().stats.canonicalUploadUs += uint64_t(us);
        }
        uploaded = true;
        return retired;
    }

    static bool DiskOrdinaryGGUFPair(const Data &gate, const Data &down) {
#ifdef USE_ROCM
        return false;
#else
        return gate.dataType == DATA_GGUF_FORMAT && down.dataType == DATA_GGUF_FORMAT &&
            !gate.IsRepacked && !down.IsRepacked && gate.dims.size() == 2 && down.dims.size() == 2 &&
            gate.dims[0] == 2 * down.dims[1] && gate.dims[1] == down.dims[0] &&
            FastllmCudaMoeGGUFCacheSupported(gate.ggmlType, gate.dims[1]) &&
            FastllmCudaMoeGGUFCacheSupported(down.ggmlType, down.dims[1]);
#endif
    }

    static bool DiskGlmGGUFPair(const Data &gate, const Data &down) {
#ifdef USE_ROCM
        return false;
#else
        return gate.dataType == DataType::DATA_GGUF_FORMAT &&
            down.dataType == DataType::DATA_GGUF_FORMAT &&
            gate.dims.size() == 2 && down.dims.size() == 2 &&
            gate.dims[0] == 2 * down.dims[1] && gate.dims[1] == down.dims[0] &&
            FastllmCudaMoeGlm5GGUFCacheSupported(gate.ggmlType, down.ggmlType,
                gate.dims[1], down.dims[1]);
#endif
    }

    static bool DiskV41GGUFPair(const Data &gate, const Data &down) {
#ifdef USE_ROCM
        return false;
#else
        return gate.dataType == DATA_GGUF_FORMAT && down.dataType == DATA_GGUF_FORMAT &&
            !gate.IsRepacked && !down.IsRepacked && gate.dims.size() == 2 && down.dims.size() == 2 &&
            // Q2_K's existing disk contract uses Q8_K rather than native
            // CUDA's Q8_1 activations. Retain that path for either projection.
            gate.ggmlType != GGML_TYPE_Q2_K && down.ggmlType != GGML_TYPE_Q2_K &&
            gate.dims[0] == 2 * down.dims[1] && gate.dims[1] == down.dims[0] &&
            gate.dims[1] <= 24576 && down.dims[1] <= 24576 &&
            FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(gate.dims[1], down.dims[1]) &&
            FastllmCudaV41GGUFSupported(gate.ggmlType, down.ggmlType);
#endif
    }

#ifndef USE_ROCM
    // Bounded staging. Decode reuses one uploader per cache device under the
    // cache mutex; prefill owns its uploader for the invocation. The RAM cache
    // retains its canonical layout without a model-sized pinned copy.
    class DiskMxfp4Upload {
        struct DeviceGuard {
            int previous = FastllmCudaGetDevice();
            explicit DeviceGuard(int device) { FastllmCudaSetDevice(device); }
            ~DeviceGuard() { FastllmCudaSetDevice(previous); }
        };
        int device;
        void *host = nullptr, *stream = nullptr, *ready = nullptr;
        size_t capacity = 0;
        bool unavailable = false;
        Data raw{BFLOAT16};
        size_t gateBytes = 0, bytes = 0;
        std::vector<int> gateDims, downDims;
    public:
        explicit DiskMxfp4Upload(int device) : device(device) {}
        ~DiskMxfp4Upload() {
            if (!stream) return;
            DeviceGuard guard(device);
            FastllmCudaStreamSynchronize(stream);
            FastllmCudaSyncCurrentThreadStream();
            raw.FreeSpace();
            FastllmCudaHostFree(host);
            FastllmCudaEventDestroy(ready);
            FastllmCudaStreamDestroy(stream);
        }
        size_t Bytes() const { return bytes; }
        int Device() const { return device; }
        void Wait() {
            DeviceGuard guard(device);
            FastllmCudaStreamSynchronize(stream);
            AssertInFastLLM(!FastllmCudaGetThreadError(), "Disk expert upload failed.\n");
        }
        bool Prepare(const DiskCachedExpert &source) {
            gateBytes = source.gate->GetBytes();
            bytes = gateBytes + source.down->GetBytes();
            if (unavailable || bytes > (64ULL << 20) || gateBytes % 256) return false;
            gateDims = source.gate->dims;
            downDims = source.down->dims;
            DeviceGuard guard(device);
            if (!stream) {
                stream = FastllmCudaStreamCreate(true);
                ready = FastllmCudaEventCreate();
            } else FastllmCudaStreamSynchronize(stream);
            if (bytes > capacity) {
                FastllmCudaHostFree(host);
                host = FastllmCudaHostMalloc(bytes);
                capacity = host ? bytes : 0;
                if (!host) {
                    unavailable = true;
                    FastllmCudaClearThreadError();
                    return false;
                }
                raw.Resize({int((bytes + 1) / 2)});
                raw.ToDevice(CUDA, {device}, false); raw.Allocate(false);
            }
            const auto copy = [&](size_t first, size_t last) {
                if (first < gateBytes) {
                    const size_t end = std::min(last, gateBytes);
                    memcpy(static_cast<uint8_t *>(host) + first, source.gate->cpuData + first, end - first);
                }
                if (last > gateBytes) {
                    const size_t start = std::max(first, gateBytes);
                    memcpy(static_cast<uint8_t *>(host) + start,
                        source.down->cpuData + start - gateBytes, last - start);
                }
            };
            struct CopyOp : MultiThreadBaseOp {
                const decltype(copy) &run;
                size_t first, last;
                CopyOp(const decltype(copy) &run, size_t first, size_t last)
                    : run(run), first(first), last(last) {}
                void Run() override { run(first, last); }
            };
            auto *pool = GetAlivePool();
            const int first = pool->curActivateThreadInterval.first;
            const int threads = std::max(1, std::min({int(bytes >> 21), 8,
                pool->curActivateThreadInterval.second - first}));
            if (threads == 1) copy(0, bytes);
            else {
                std::vector<std::unique_ptr<CopyOp>> ops;
                for (int i = 0; i < threads; ++i)
                    ops.emplace_back(new CopyOp(copy, bytes * i / threads, bytes * (i + 1) / threads));
                for (int i = 0; i < threads; ++i) pool->PushOp(first + i, ops[i].get());
                for (int i = 0; i < threads; ++i) pool->Wait(first + i);
            }
            FastllmCudaCopyFromPinnedHostToDeviceAsync(raw.cudaData, host, bytes, stream);
            return true;
        }
        std::unique_ptr<DiskCachedExpert> Finish(std::unique_ptr<DiskCachedExpert> &recycled) {
            DeviceGuard guard(device);
            auto gpu = std::make_unique<DiskCachedExpert>();
            gpu->device = device;
            if (recycled && recycled->device == device && recycled->cudaRecord &&
                recycled->gate->GetBytes() + recycled->down->GetBytes() == bytes) {
                gpu->cudaRecord = recycled->cudaRecord;
                recycled->cudaRecord = nullptr;
            }
            recycled.reset();
            if (!gpu->cudaRecord) gpu->cudaRecord = FastllmCudaDirectMalloc(bytes);
            size_t offset = 0;
            for (const auto *dims : {&gateDims, &downDims}) {
                auto view = std::make_unique<Data>(NVFP4_BLOCK_32_E8M0, *dims, CUDA,
                    static_cast<uint8_t *>(gpu->cudaRecord) + offset);
                view->cudaDataBorrowed = true;
                view->directMemory = true;
                view->dataDeviceIds = {device};
                view->blockK = 1; view->blockM = 32;
                if (offset == 0) gpu->gate = std::move(view);
                else gpu->down = std::move(view);
                offset += dims == &gateDims ? gateBytes : bytes - gateBytes;
            }
            FastllmCudaPackDiskMxfp4(raw.cudaData, gpu->gate->cudaData,
                gateDims[0], gateDims[1], true, stream);
            FastllmCudaPackDiskMxfp4(static_cast<uint8_t *>(raw.cudaData) + gateBytes,
                gpu->down->cudaData, downDims[0], downDims[1], false, stream);
            FastllmCudaEventRecord(ready, stream);
            FastllmCudaCurrentThreadStreamWaitEvent(ready);
            return gpu;
        }
        std::unique_ptr<DiskCachedExpert> Upload(const DiskCachedExpert &source,
                std::unique_ptr<DiskCachedExpert> &recycled) {
            return Prepare(source) ? Finish(recycled) : nullptr;
        }
    };

    // Keep activations and the FP32 sum on the GPU for a whole streamed layer.
    // Projection/activation kernels and the 256-row arithmetic boundaries
    // match the host adapter; only gathers, transport and reduction move here.
    struct DiskMxfp4Prefill {
        Data input{BFLOAT16}, ids{INT32}, scores{FLOAT32}, sum{FLOAT32};
        Data x{BFLOAT16}, middle{BFLOAT16}, activation{BFLOAT16}, values{BFLOAT16};
        std::vector<int> offsets;
        int device, hidden;

        DiskMxfp4Prefill(const Data &source, int device, int maxMiddle,
                const std::vector<int> &indices, const std::vector<float> &scales,
                std::vector<int> offsets)
            : offsets(std::move(offsets)), device(device), hidden(source.dims[1]) {
            FastllmCudaSetDevice(device);
            input.CopyFrom(source); input.ToDevice(CUDA, {device}, true);
            ids.Resize({int(indices.size())}); ids.Allocate(false);
            scores.Resize(ids.dims); scores.Allocate(false);
            memcpy(ids.cpuData, indices.data(), indices.size() * sizeof(int));
            memcpy(scores.cpuData, scales.data(), scales.size() * sizeof(float));
            ids.ToDevice(CUDA, {device}, true); scores.ToDevice(CUDA, {device}, true);
            auto allocate = [&](Data &data, const std::vector<int> &dims) {
                data.Resize(dims); data.ToDevice(CUDA, {device}, false); data.Allocate(false);
            };
            allocate(sum, source.dims); FastllmCudaMemset0(sum.cudaData, sum.GetBytes());
            allocate(x, {256, hidden}); allocate(values, {256, hidden});
            allocate(middle, {256, maxMiddle}); allocate(activation, {256, maxMiddle / 2});
        }
        ~DiskMxfp4Prefill() {
            FastllmCudaSetDevice(device);
            FastllmCudaSyncCurrentThreadStream();
        }
        void Run(DiskCachedExpert &expert, int offset, int rows, bool shared,
                 float limit, bool quantShared) {
            FastllmCudaSetDevice(device);
            x.Resize({rows, hidden});
            FastllmCudaPickInput(static_cast<uint8_t *>(input.cudaData),
                static_cast<uint8_t *>(x.cudaData), rows, hidden * 2,
                static_cast<int *>(ids.cudaData) + offset);
            if (!shared || quantShared)
                AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeActivation(x, x),
                    "Disk V4.1 prefill input quantization failed.\n");
            FastllmCudaDiskMxfp4Scope scope(expert.gate.get(), expert.down.get());
            DoCudaLinearReshape(x, *expert.gate, middle);
            DoCudaLinear(x, *expert.gate, *GetEmptyData(), middle);
            AssertInFastLLM(FastllmCudaDeepSeekV4PrepareMoeDownInput(middle, activation,
                static_cast<float *>(scores.cudaData) + offset, limit, true, 32),
                "Disk V4.1 prefill down input failed.\n");
            DoCudaLinearReshape(activation, *expert.down, values);
            DoCudaLinear(activation, *expert.down, *GetEmptyData(), values);
            FastllmCudaReduceDiskMxfp4(values.cudaData, static_cast<float *>(sum.cudaData),
                static_cast<int *>(ids.cudaData) + offset, rows, hidden);
        }
        void Gather(std::vector<float> &destination) {
            FastllmCudaSetDevice(device);
            FastllmCudaCopyFromDeviceToHost(destination.data(), sum.cudaData, sum.GetBytes());
        }
    };
#endif

    // Ordinary (Qwen) records retain canonical gate/up row order. The ordinary
    // cache kernel returns unweighted per-expert values; apply routing once,
    // after down projection, as on the CPU path.
    static void RunDiskOrdinaryGGUFExpert(Data &input, Data &output, Data &scores,
                                         const DiskCachedExpert &expert) {
#ifndef USE_ROCM
        const int rows = input.dims[0], hidden = input.dims[1], inter = expert.down->dims[1];
        if (rows >= 9) {
            // A prefill can send many rows to one expert. Reuse the existing
            // GGUF MMQ dispatcher instead of rereading its weights per row.
            // Decode retains the fused Q8 GEMV and its rounding boundaries.
            Data gate(input.dataType), activation(input.dataType), values(input.dataType);
            for (Data *data : {&gate, &activation, &values})
                data->ToDevice(CUDA, {expert.device}, false);
            DoCudaLinearReshape(input, *expert.gate, gate);
            DoCudaLinear(input, *expert.gate, *GetEmptyData(), gate);
            DoCudaSwigluReshape(gate, activation);
            DoCudaSwiglu(gate, activation);
            DoCudaLinearReshape(activation, *expert.down, values);
            DoCudaLinear(activation, *expert.down, *GetEmptyData(), values);
            values.ToDevice(CPU);
            output.dataType = FLOAT32; output.UpdateUnitSize(); output.Allocate(false);
            for (int row = 0; row < rows; ++row) for (int col = 0; col < hidden; ++col)
                reinterpret_cast<float *>(output.cpuData)[size_t(row) * hidden + col] =
                    ReadDiskFloatValue(values.cpuData, values.dataType, size_t(row) * hidden + col) *
                    reinterpret_cast<const float *>(scores.cpuData)[row];
            return;
        }
        Data slots(INT32, {rows}), scratch(INT8, {int(FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, inter, rows, 1))});
        Data values(FLOAT32, {rows, hidden}), activation(input.dataType, {rows, 1, inter});
        for (Data *data : {&slots, &scratch, &values, &activation}) {
            data->ToDevice(CUDA, {expert.device}, false); data->Allocate(false);
        }
        FastllmCudaMemset0(slots.cudaData, slots.GetBytes());
        FastllmCudaMoeGGUFCacheView view{static_cast<const uint8_t *>(expert.cudaRecord),
            static_cast<const int32_t *>(slots.cudaData),
            expert.gate->GetBytes() + expert.down->GetBytes(), expert.gate->GetBytes(),
            expert.gate->ggmlType, expert.down->ggmlType, hidden, inter,
            scratch.cudaData, scratch.GetBytes()};
        scores.ToDevice(CUDA, {expert.device}, true);
        AssertInFastLLM(FastllmCudaMoeGGUFCacheCompute(input, activation, output, view,
            static_cast<const float *>(scores.cudaData), 1, static_cast<float *>(values.cudaData)),
            "Disk ordinary GGUF CUDA expert failed.\n");
        values.ToDevice(CPU); scores.ToDevice(CPU);
        output.dataType = FLOAT32; output.UpdateUnitSize(); output.Allocate(false);
        for (int row = 0; row < rows; ++row) for (int col = 0; col < hidden; ++col)
            reinterpret_cast<float *>(output.cpuData)[size_t(row) * hidden + col] =
                reinterpret_cast<const float *>(values.cpuData)[size_t(row) * hidden + col] *
                reinterpret_cast<const float *>(scores.cpuData)[row];
#endif
    }

    // Reuse GLM's existing Q8_K/BF16 arithmetic with canonical GGUF records.
    // Batched kernels retain each row's independent quantization boundaries.
    static void RunDiskGlmGGUFExpert(Data &input, Data &output, Data &scores,
                                     const DiskCachedExpert &expert, float limit) {
#ifndef USE_ROCM
        const int rows = input.dims[0], hidden = input.dims[1], inter = expert.down->dims[1];
        Data slots(DataType::INT32, {rows}), workspace(DataType::FLOAT32, {rows, hidden + inter});
        Data values(DataType::FLOAT32, {rows, hidden}), activation;
        slots.ToDevice(DataDevice::CUDA, {expert.device}, false); slots.Allocate();
        FastllmCudaMemset0(slots.cudaData, slots.GetBytes());
        workspace.ToDevice(DataDevice::CUDA, {expert.device}, false); workspace.Allocate(false);
        values.ToDevice(DataDevice::CUDA, {expert.device}, false); values.Allocate(false);
        scores.ToDevice(DataDevice::CUDA, {expert.device}, true);
        FastllmCudaMoeGGUFCacheView view{static_cast<const uint8_t *>(expert.cudaRecord),
            static_cast<const int32_t *>(slots.cudaData),
            expert.gate->GetBytes() + expert.down->GetBytes(), expert.gate->GetBytes(),
            expert.gate->ggmlType, expert.down->ggmlType, hidden, inter,
            workspace.cudaData, workspace.GetBytes()};
        AssertInFastLLM(FastllmCudaMoeGlm5GGUFCacheCompute(input, activation, view,
            static_cast<const float *>(scores.cudaData), 1, limit,
            static_cast<float *>(values.cudaData)),
            "Disk GLM GGUF CUDA expert failed.\n");
        values.ToDevice(DataDevice::CPU);
        output.dataType = DataType::FLOAT32; output.UpdateUnitSize(); output.Allocate(false);
        memcpy(output.cpuData, values.cpuData, values.GetBytes());
#endif
    }

    // Stream one canonical expert without a persistent pointer table. The
    // native V4.1 launcher preserves FP8 block-32 and BF16 boundaries, and
    // uses grouped MMQ when enough rows reach this expert during prefill.
    static void RunDiskV41GGUFExpert(Data &input, Data &output, Data &scores,
                                    const DiskCachedExpert &expert, float limit) {
#ifndef USE_ROCM
        const int rows = input.dims[0], hidden = input.dims[1], inter = expert.down->dims[1];
        Data pointers(INT8, {int(2 * sizeof(void *))}), ids(INT32, {rows, 1});
        pointers.Allocate(false);
        const void *weights[] = {expert.gate->cudaData, expert.down->cudaData};
        memcpy(pointers.cpuData, weights, sizeof(weights));
        pointers.ToDevice(CUDA, {expert.device}, true);
        ids.ToDevice(CUDA, {expert.device}, false); ids.Allocate(false);
        FastllmCudaMemset0(ids.cudaData, ids.GetBytes());
        scores.ToDevice(CUDA, {expert.device}, true);
        const size_t base = size_t(rows) * ((hidden + inter) / 32 * 36 + hidden * 2);
        const size_t bytes = ((base + 255) & ~size_t(255)) +
            FastllmCudaV41GGUFGroupedWorkspaceBytes(expert.gate->ggmlType, expert.down->ggmlType,
                rows, hidden, inter, 1, 1);
        Data workspace(INT8, {int(bytes)}), gate(BFLOAT16, {rows, 2 * inter});
        Data activation(BFLOAT16, {rows, inter}), values(FLOAT32, {rows, hidden});
        for (Data *data : {&workspace, &gate, &activation, &values}) {
            data->ToDevice(CUDA, {expert.device}, false); data->Allocate(false);
        }
        AssertInFastLLM(FastllmCudaRunV41GGUF(input, gate, activation, workspace, values,
            pointers.cudaData, static_cast<const int32_t *>(ids.cudaData),
            static_cast<const float *>(scores.cudaData), expert.gate->ggmlType, expert.down->ggmlType,
            hidden, inter, 1, 1, limit), "Disk V4.1 GGUF CUDA expert failed.\n");
        values.ToDevice(CPU);
        output.dataType = FLOAT32; output.UpdateUnitSize(); output.Allocate(false);
        memcpy(output.cpuData, values.cpuData, values.GetBytes());
#endif
    }

    // V4.1 decode keeps one BF16 output per route, including the shared
    // expert. Submit the existing projection kernels without the host MoE
    // adapter's per-expert synchronization. All views and weights remain live
    // until Gather (also on exceptions); reduction still happens on the CPU.
    struct DiskV41ResidentBatch {
        struct Expert { DiskCachedExpert *weight; int first, rows; bool shared; };
        Data input{BFLOAT16}, scores{FLOAT32}, middle{BFLOAT16}, activation{BFLOAT16}, values{BFLOAT16};
        std::vector<Expert> experts;
        std::vector<int> slots;
        std::vector<float> perRoute;
        int device, hidden;
        bool queued = false;

        DiskV41ResidentBatch(int device, int hidden, size_t routes)
            : device(device), hidden(hidden), perRoute(routes * hidden) {}
        ~DiskV41ResidentBatch() {
            if (queued) {
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
            }
        }
        void Launch(float limit, bool quantShared) {
            FastllmCudaSetDevice(device);
            input.ToDevice(CUDA, {device}, true);
            scores.ToDevice(CUDA, {device}, true);
            values.Resize(input.dims); values.ToDevice(CUDA, {device}, false); values.Allocate(false);
            int maxRows = 0, maxMiddle = 0;
            for (const auto &e : experts) {
                maxRows = std::max(maxRows, e.rows);
                maxMiddle = std::max(maxMiddle, e.weight->gate->dims[0]);
            }
            middle.Resize({maxRows, maxMiddle}); middle.ToDevice(CUDA, {device}, false); middle.Allocate(false);
            activation.Resize({maxRows, maxMiddle / 2}); activation.ToDevice(CUDA, {device}, false); activation.Allocate(false);
            queued = true;
            for (const auto &e : experts) {
                Data x(BFLOAT16, {e.rows, hidden}, CUDA, (uint8_t *)input.cudaData + size_t(e.first) * hidden * 2);
                Data y(BFLOAT16, {e.rows, hidden}, CUDA, (uint8_t *)values.cudaData + size_t(e.first) * hidden * 2);
                x.cudaDataBorrowed = y.cudaDataBorrowed = true;
                x.dataDeviceIds = y.dataDeviceIds = {device};
                if (!e.shared || quantShared)
                    AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeActivation(x, x),
                        "Disk V4.1 resident input quantization failed.\n");
                DoCudaLinearReshape(x, *e.weight->gate, middle);
                DoCudaLinear(x, *e.weight->gate, *GetEmptyData(), middle);
                AssertInFastLLM(FastllmCudaDeepSeekV4PrepareMoeDownInput(middle, activation,
                    (float *)scores.cudaData + e.first, limit, true, 32),
                    "Disk V4.1 resident down input failed.\n");
                DoCudaLinearReshape(activation, *e.weight->down, y);
                DoCudaLinear(activation, *e.weight->down, *GetEmptyData(), y);
            }
        }
        void Gather() {
            FastllmCudaSetDevice(device);
            values.ToDevice(CPU);
            queued = false;
            for (size_t row = 0; row < slots.size(); ++row)
                for (int col = 0; col < hidden; ++col)
                    perRoute[size_t(slots[row]) * hidden + col] =
                        ReadDiskFloatValue(values.cpuData, BFLOAT16, row * hidden + col);
        }
    };

    // Queue the resident experts for a bounded batch, then leave the stream
    // running while the caller computes CPU experts and prefetches SSD misses.
    // Cache replacement is deferred until Gather, keeping borrowed records live.
    struct DiskGGUFResidentBatch {
        static constexpr int maxTileRows = 32, maxTileTopK = 16;
        Data input, scores, slots, pointers, workspace, activation, values;
        std::vector<int> hostSlots;
        std::vector<float> perRoute, hostScores;
        int rows, topk, hidden, inter, device;
        bool v41, ordinary;
        bool queued = false;
        bool readbackQueued = false;
#ifndef USE_ROCM
        DiskGGUFDecodeWorkspace *reuse = nullptr;
#endif
        FastllmCudaMoeGGUFCacheView view{};

        DiskGGUFResidentBatch(const Data &x, const Data &s, const Data &ids,
                const std::vector<DiskCachedExpert *> &experts, int cudaDevice, bool v41, bool ordinary = false)
            : rows(x.dims[0]), topk(ids.dims[1]), hidden(x.dims[1]), device(cudaDevice), v41(v41), ordinary(ordinary) {
            FastllmCudaSetDevice(device);
            auto *first = *std::find_if(experts.begin(), experts.end(),
                [](auto *e) { return e != nullptr; });
            inter = first->down->dims[1];
#ifndef USE_ROCM
            if (ordinary) hostScores.assign(reinterpret_cast<const float *>(s.cpuData),
                reinterpret_cast<const float *>(s.cpuData) + size_t(rows) * topk);
            if ((v41 || ordinary) && rows == 1 && topk <= maxTileTopK &&
                    x.dataDevice == CPU && s.dataDevice == CPU && x.cpuData && s.cpuData) {
                auto &owned = GetDiskExpertCache().ggufDecodeWorkspace[device];
                if (!owned) owned = std::make_unique<DiskGGUFDecodeWorkspace>();
                reuse = owned.get();
                const auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
                const size_t scoreOffset = align(x.GetBytes());
                const size_t slotOffset = scoreOffset + align(topk * sizeof(float));
                const size_t pointerOffset = slotOffset + align(topk * sizeof(int32_t));
                const size_t bytes = pointerOffset + experts.size() * sizeof(void *);
                reuse->resultOffset = align(bytes);
                const size_t pinnedBytes = reuse->resultOffset + size_t(topk) * hidden * sizeof(float);
                if (pinnedBytes > reuse->capacity) {
                    if (reuse->host) FastllmCudaHostFree(reuse->host);
                    reuse->host = nullptr; reuse->capacity = 0;
                    reuse->host = FastllmCudaHostMalloc(pinnedBytes); reuse->capacity = pinnedBytes;
                }
                auto allocate = [&](Data &data, DataType type, const std::vector<int> &dims) {
                    if (data.dataType != type) data.FreeSpace();
                    data.dataType = type; data.UpdateUnitSize(); data.Resize(dims);
                    data.ToDevice(CUDA, {device}, false); data.Allocate(false);
                };
                allocate(reuse->upload, INT8, {int(bytes)});
                allocate(reuse->scratch, INT8,
                    {int(ordinary ? FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, inter, 1, topk) :
                        FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(hidden, inter))});
                if (ordinary) allocate(reuse->activation, x.dataType, {1, topk, inter});
                allocate(reuse->values, FLOAT32, {1, topk, hidden});
                auto *host = static_cast<uint8_t *>(reuse->host);
                memcpy(host, x.cpuData, x.GetBytes());
                memcpy(host + scoreOffset, s.cpuData, topk * sizeof(float));
                hostSlots.resize(topk);
                for (int r = 0; r < topk; ++r) {
                    const int e = std::clamp(reinterpret_cast<const int32_t *>(ids.cpuData)[r],
                        0, int(experts.size()) - 1);
                    hostSlots[r] = experts[e] ? e : -1;
                }
                memcpy(host + slotOffset, hostSlots.data(), topk * sizeof(int32_t));
                for (size_t e = 0; e < experts.size(); ++e) {
                    const void *record = experts[e] ? experts[e]->cudaRecord : nullptr;
                    memcpy(host + pointerOffset + e * sizeof(record), &record, sizeof(record));
                }
                auto borrow = [&](Data &data, DataType type, const std::vector<int> &dims, void *ptr) {
                    data.dataType = type; data.UpdateUnitSize(); data.Resize(dims);
                    data.dataDevice = CUDA; data.dataDeviceIds = {device};
                    data.cudaData = ptr; data.cudaDataBorrowed = true;
                };
                auto *gpu = static_cast<uint8_t *>(reuse->upload.cudaData);
                borrow(input, x.dataType, x.dims, gpu);
                borrow(scores, FLOAT32, {1, topk}, gpu + scoreOffset);
                borrow(values, FLOAT32, {1, topk, hidden}, reuse->values.cudaData);
                perRoute.resize(size_t(topk) * hidden);
                view = {nullptr, reinterpret_cast<const int32_t *>(gpu + slotOffset),
                    first->gate->GetBytes() + first->down->GetBytes(), first->gate->GetBytes(),
                    first->gate->ggmlType, first->down->ggmlType, hidden, inter,
                    reuse->scratch.cudaData, reuse->scratch.GetBytes()};
                view.recordPointers = reinterpret_cast<const uint8_t *const *>(gpu + pointerOffset);
                try {
                    if (!FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(gpu, host, bytes))
                        FastllmCudaCopyFromHostToDevice(gpu, host, bytes);
                } catch (...) { FastllmCudaSyncCurrentThreadStream(); throw; }
                queued = true;
                return;
            }
#endif
            input.CopyFrom(x); input.ToDevice(CUDA, {device}, true);
            scores.CopyFrom(s); scores.ToDevice(CUDA, {device}, true);
            slots.dataType = INT32; slots.Resize({rows, topk}); slots.Allocate(false);
            pointers.dataType = INT32;
            pointers.Resize({int(experts.size() * sizeof(void *) / sizeof(int32_t))}); pointers.Allocate(false);
            for (size_t i = 0; i < experts.size(); ++i) {
                const void *record = experts[i] ? experts[i]->cudaRecord : nullptr;
                memcpy(pointers.cpuData + i * sizeof(record), &record, sizeof(record));
            }
            hostSlots.resize(size_t(rows) * topk);
            for (size_t i = 0; i < hostSlots.size(); ++i) {
                int id = std::clamp(((int32_t *)ids.cpuData)[i], 0, int(experts.size()) - 1);
                hostSlots[i] = experts[id] ? id : -1;
            }
            memcpy(slots.cpuData, hostSlots.data(), hostSlots.size() * sizeof(int32_t));
            slots.ToDevice(CUDA, {device}, true); pointers.ToDevice(CUDA, {device}, true);
            // Keep batched scratch bounded independently of the prompt length.
            const int tileRows = topk <= maxTileTopK ? std::min(v41 ? 8 : maxTileRows, rows) : 1;
            workspace.dataType = FLOAT32; workspace.Resize({tileRows, hidden + maxTileTopK * inter});
#ifndef USE_ROCM
            if (v41) {
                workspace.dataType = INT8;
                workspace.Resize({int(FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(hidden, inter))});
            }
            if (ordinary) {
                workspace.dataType = INT8;
                workspace.UpdateUnitSize();
                workspace.Resize({int(FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(
                    hidden, inter, tileRows, std::min(topk, maxTileTopK)))});
                activation.dataType = x.dataType; activation.UpdateUnitSize();
                activation.Resize({tileRows, std::min(topk, maxTileTopK), inter});
                activation.ToDevice(CUDA, {device}, false); activation.Allocate(false);
            }
#endif
            workspace.ToDevice(CUDA, {device}, false); workspace.Allocate(false);
            values.dataType = FLOAT32; values.Resize({rows, topk, hidden});
            values.ToDevice(CUDA, {device}, false); values.Allocate(false);
            perRoute.resize(size_t(rows) * topk * hidden);
            view = {nullptr, static_cast<const int32_t *>(slots.cudaData),
                first->gate->GetBytes() + first->down->GetBytes(), first->gate->GetBytes(),
                first->gate->ggmlType, first->down->ggmlType, hidden, inter,
                workspace.cudaData, workspace.GetBytes()};
            view.recordPointers = static_cast<const uint8_t *const *>(pointers.cudaData);
        }
        ~DiskGGUFResidentBatch() {
            // Includes exception paths (e.g. failed SSD reads) before Gather.
            if (queued) {
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
            }
        }
        void Launch(float limit) {
#ifndef USE_ROCM
            FastllmCudaSetDevice(device);
            queued = true;
            // Multiple rows are contiguous only when a tile covers all routes.
            // Wider top-k uses one input row and several bounded route tiles.
            const int tileRows = topk <= maxTileTopK ? (v41 ? 8 : maxTileRows) : 1;
            for (int row = 0; row < rows; row += tileRows) for (int first = 0; first < topk; first += maxTileTopK) {
                const int count = std::min(tileRows, rows - row);
                const int n = std::min(maxTileTopK, topk - first);
                const size_t offset = size_t(row) * topk + first;
                if (std::none_of(hostSlots.begin() + offset, hostSlots.begin() + offset + size_t(count) * n,
                                 [](int slot) { return slot >= 0; })) continue;
                Data x(input.dataType, {count, hidden}, CUDA,
                    static_cast<uint8_t *>(input.cudaData) + GetDataBytes(input.dataType, row, hidden));
                x.cudaDataBorrowed = true; x.dataDeviceIds = {device};
                auto tile = view; tile.routeSlots += offset;
                const auto compute = v41 ? FastllmCudaMoeV41GGUFCacheCompute : FastllmCudaMoeGlm5GGUFCacheCompute;
                const bool ok = ordinary ? FastllmCudaMoeGGUFCacheCompute(
                    x, reuse ? reuse->activation : activation, values, tile,
                    static_cast<const float *>(scores.cudaData) + offset, n,
                    static_cast<float *>(values.cudaData) + offset * hidden) :
                    compute(x, reuse ? reuse->activation : activation, tile,
                    static_cast<const float *>(scores.cudaData) + offset, n, limit,
                    static_cast<float *>(values.cudaData) + offset * hidden);
                AssertInFastLLM(ok,
                    "Disk GGUF resident batch failed.\n");
            }
            if (reuse) {
                auto *host = static_cast<uint8_t *>(reuse->host) + reuse->resultOffset;
                // Queue the readback now, ahead of CPU experts and SSD waits.
                // Gather waits only for this event, not unrelated later work.
                readbackQueued = FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    host, values.cudaData, values.GetBytes());
                if (readbackQueued) {
                    if (!reuse->done) reuse->done = FastllmCudaEventCreate();
                    FastllmCudaEventRecordCurrentThread(reuse->done);
                } else {
                    FastllmCudaSyncCurrentThreadStream(); FastllmCudaClearThreadError();
                    FastllmCudaCopyFromDeviceToHost(host, values.cudaData, values.GetBytes());
                }
                DiskMoeHandoffCounters::readbacks.fetch_add(1, std::memory_order_relaxed);
                DiskMoeHandoffCounters::readbackBytes.fetch_add(values.GetBytes(), std::memory_order_relaxed);
            }
#endif
        }
        void Gather() {
            FastllmCudaSetDevice(device);
            const float *result;
#ifndef USE_ROCM
            if (reuse) {
                // Keep device storage resident. CPU contributions already in
                // perRoute must survive the sparse GPU result gather.
                if (readbackQueued) {
                    const auto begin = std::chrono::steady_clock::now();
                    FastllmCudaEventSynchronize(reuse->done);
                    DiskMoeHandoffCounters::readbackWaitUs.fetch_add(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - begin).count(), std::memory_order_relaxed);
                    readbackQueued = false;
                }
                result = reinterpret_cast<const float *>(static_cast<uint8_t *>(reuse->host) + reuse->resultOffset);
            } else
#endif
            {
                values.ToDevice(CPU);
                result = reinterpret_cast<const float *>(values.cpuData);
            }
            queued = false;
            for (size_t r = 0; r < hostSlots.size(); ++r) if (hostSlots[r] >= 0) {
                if (ordinary) for (int col = 0; col < hidden; ++col)
                    perRoute[r * hidden + col] = result[r * hidden + col] * hostScores[r];
                else memcpy(perRoute.data() + r * hidden, result + r * hidden, hidden * sizeof(float));
            }
        }
    };
#endif

} // namespace fastllm
#include "disk-moe-async.inc"
namespace fastllm {

#include "disk-moe-compact.inc"

    struct LoadDiskWeightsOp : MultiThreadBaseOp {
        Data **weights;
        std::vector<Data*> *tempWeights;
        const std::vector<int> *indices;
        std::atomic<int> *nextIndex;

        LoadDiskWeightsOp(Data **weights, std::vector<Data*> *tempWeights,
                          const std::vector<int> *indices, std::atomic<int> *nextIndex) :
            weights(weights), tempWeights(tempWeights), indices(indices), nextIndex(nextIndex) {}

        void Run() {
            while (true) {
                int i = nextIndex->fetch_add(1, std::memory_order_relaxed);
                if (i >= (int)indices->size()) {
                    break;
                }
                int index = (*indices)[i];
                (*tempWeights)[index] = LoadDiskWeight(weights[index]);
            }
        }
    };

    static const DiskWeightPart *FirstDiskPayloadPart(const Data *weight) {
        if (weight == nullptr) {
            return nullptr;
        }
        for (const auto &part : weight->diskWeightParts) {
            if (!part.isScalePart) {
                return &part;
            }
        }
        return nullptr;
    }

    static void LoadDiskWeightsInParallel(
            Data **weights, std::vector<Data*> &loadedWeights,
            std::vector<int> &loadIndices) {
        if (loadIndices.empty()) {
            return;
        }
        AssertInFastLLM(weights != nullptr &&
                            loadedWeights.size() >
                                (size_t)*std::max_element(
                                    loadIndices.begin(), loadIndices.end()),
                        "Disk weight load index is out of bounds.\n");
        if (DiskDirectIoEnabled()) {
            std::stable_sort(
                loadIndices.begin(), loadIndices.end(),
                [&](int left, int right) {
                    const DiskWeightPart *a =
                        FirstDiskPayloadPart(weights[left]);
                    const DiskWeightPart *b =
                        FirstDiskPayloadPart(weights[right]);
                    if (a == nullptr || b == nullptr) {
                        return a != nullptr;
                    }
                    if (a->fileName != b->fileName) {
                        return a->fileName < b->fileName;
                    }
                    return a->fileOffset < b->fileOffset;
                });
        }

        AliveThreadPool *pool = GetAlivePool();
        int threadCount = std::min(
            {(int)loadIndices.size(), DiskMoeLoadThreads(),
             (int)pool->threads.size()});
        if (threadCount <= 1) {
            for (int index : loadIndices) {
                loadedWeights[index] = LoadDiskWeight(weights[index]);
            }
            return;
        }

        std::vector<LoadDiskWeightsOp*> tasks;
        tasks.reserve(threadCount);
        std::atomic<int> nextIndex(0);
        for (int thread = 0; thread < threadCount; thread++) {
            tasks.push_back(new LoadDiskWeightsOp(
                weights, &loadedWeights, &loadIndices, &nextIndex));
            pool->PushOp(thread, tasks.back());
        }
        for (int thread = 0; thread < threadCount; thread++) {
            pool->Wait(thread);
            delete tasks[thread];
        }
    }

    bool DiskKimiK3RoutedExpertsOp::CanRun(
            const std::string &, const DataDict &datas,
            const FloatDict &, const IntDict &intParams) {
        auto inputIt = datas.find("input");
        auto weightsIt = datas.find("w1s");
        auto countIt = intParams.find("experts___batch");
        if (inputIt == datas.end() || weightsIt == datas.end() ||
            countIt == intParams.end() || countIt->second <= 0 ||
            inputIt->second == nullptr ||
            inputIt->second->dataType != DataType::BFLOAT16) {
            return false;
        }
        Data **weights = (Data**)weightsIt->second;
        return weights != nullptr && weights[0] != nullptr &&
               weights[0]->isDiskWeight;
    }

    void DiskKimiK3RoutedExpertsOp::Run(
            const std::string &opType, const DataDict &datas,
            const FloatDict &floatParams, const IntDict &intParams) {
        Data &index = *datas.find("index")->second;
        Data **w1s = (Data**)datas.find("w1s")->second;
        Data **w2s = (Data**)datas.find("w2s")->second;
        Data **w3s = (Data**)datas.find("w3s")->second;
        int expertCount = intParams.find("experts___batch")->second;
        AssertInFastLLM(
            index.dataType == DataType::INT32 && index.dims.size() == 2 &&
                index.cpuData != nullptr && expertCount > 0 &&
                w1s != nullptr && w2s != nullptr && w3s != nullptr,
            "KimiK3 disk routed-expert metadata is invalid.\n");

        std::set<int> selectedExperts;
        const int32_t *indexData = (const int32_t*)index.cpuData;
        for (uint64_t i = 0; i < index.Count(0); i++) {
            int expert = indexData[i];
            AssertInFastLLM(
                expert >= 0 && expert < expertCount,
                "KimiK3 disk routed-expert index is out of range.\n");
            selectedExperts.insert(expert);
        }

        std::vector<Data*> sourceWeights;
        std::vector<int> sourceKinds;
        std::vector<int> sourceExperts;
        sourceWeights.reserve(selectedExperts.size() * 3);
        sourceKinds.reserve(selectedExperts.size() * 3);
        sourceExperts.reserve(selectedExperts.size() * 3);
        for (int expert : selectedExperts) {
            for (int kind = 0; kind < 3; kind++) {
                Data *weight = kind == 0 ? w1s[expert] :
                               (kind == 1 ? w2s[expert] : w3s[expert]);
                AssertInFastLLM(
                    weight != nullptr,
                    "KimiK3 disk routed-expert weight is missing.\n");
                if (weight->isDiskWeight) {
                    sourceWeights.push_back(weight);
                    sourceKinds.push_back(kind);
                    sourceExperts.push_back(expert);
                }
            }
        }

        std::vector<Data*> loadedWeights(sourceWeights.size(), nullptr);
        std::vector<int> loadIndices(sourceWeights.size());
        for (int i = 0; i < (int)loadIndices.size(); i++) {
            loadIndices[i] = i;
        }
        LoadDiskWeightsInParallel(
            sourceWeights.data(), loadedWeights, loadIndices);

        std::vector<std::unique_ptr<Data>> ownedWeights;
        ownedWeights.reserve(loadedWeights.size());
        std::vector<Data*> tempW1s(w1s, w1s + expertCount);
        std::vector<Data*> tempW2s(w2s, w2s + expertCount);
        std::vector<Data*> tempW3s(w3s, w3s + expertCount);
        for (int i = 0; i < (int)loadedWeights.size(); i++) {
            AssertInFastLLM(
                loadedWeights[i] != nullptr,
                "KimiK3 disk routed-expert weight load failed.\n");
            Data *loaded = loadedWeights[i];
            if (sourceKinds[i] == 0) {
                tempW1s[sourceExperts[i]] = loaded;
            } else if (sourceKinds[i] == 1) {
                tempW2s[sourceExperts[i]] = loaded;
            } else {
                tempW3s[sourceExperts[i]] = loaded;
            }
            ownedWeights.emplace_back(loaded);
        }

        DataDict diskDatas = datas;
        diskDatas["w1s"] = (Data*)tempW1s.data();
        diskDatas["w2s"] = (Data*)tempW2s.data();
        diskDatas["w3s"] = (Data*)tempW3s.data();
        CpuKimiK3RoutedExpertsOp::Run(
            opType, diskDatas, floatParams, intParams);
    }

    static void ConvertInputToFloat32(const Data &input, Data &output) {
        output.dataType = DataType::FLOAT32;
        output.Resize(input.dims);
        output.Allocate(false);
        int len = input.Count(0);
        float *dst = (float*)output.cpuData;
        if (input.dataType == DataType::FLOAT32) {
            memcpy(dst, input.cpuData, input.GetBytes());
        } else if (input.dataType == DataType::FLOAT16) {
            uint16_t *src = (uint16_t*)input.cpuData;
            for (int i = 0; i < len; i++) {
                dst[i] = half_to_float(src[i]);
            }
        } else if (input.dataType == DataType::BFLOAT16) {
            uint16_t *src = (uint16_t*)input.cpuData;
            for (int i = 0; i < len; i++) {
                dst[i] = BF16ToFloat(src[i]);
            }
        } else {
            ErrorInFastLLM("Disk MoE only supports FLOAT32/FLOAT16/BFLOAT16 input for quantized weights.\n");
        }
    }

    static void ConvertFloat32ToOutput(const Data &input, Data &output, DataType outputType) {
        output.dataType = outputType;
        output.Resize(input.dims);
        output.Allocate(false);
        int len = input.Count(0);
        float *src = (float*)input.cpuData;
        if (outputType == DataType::FLOAT32) {
            memcpy(output.cpuData, input.cpuData, input.GetBytes());
        } else if (outputType == DataType::FLOAT16) {
            uint16_t *dst = (uint16_t*)output.cpuData;
            for (int i = 0; i < len; i++) {
                dst[i] = float_to_half(src[i]);
            }
        } else if (outputType == DataType::BFLOAT16) {
            uint16_t *dst = (uint16_t*)output.cpuData;
            for (int i = 0; i < len; i++) {
                dst[i] = FloatToBF16(src[i]);
            }
        } else {
            ErrorInFastLLM("Disk MoE only supports FLOAT32/FLOAT16/BFLOAT16 output for quantized weights.\n");
        }
    }

    bool DiskMergeMOE::CanRun(const std::string &opType, const DataDict &datas,
                              const FloatDict &floatParams, const IntDict &intParams) {
        auto weightIt = datas.find("weights");
        if (weightIt == datas.end()) {
            return false;
        }
        auto weightsBatchIt = intParams.find("weights___batch");
        if (weightsBatchIt == intParams.end() || weightsBatchIt->second <= 2) {
            return false;
        }
        Data **weights = (Data**)weightIt->second;
        if (weights == nullptr || weights[2] == nullptr) {
            return false;
        }
        auto biasIt = datas.find("biass");
        if (biasIt != datas.end()) {
            Data **biass = (Data**)biasIt->second;
            auto biassBatchIt = intParams.find("biass___batch");
            int biassBatch = biassBatchIt == intParams.end() ? 0 : biassBatchIt->second;
            if (biass != nullptr && biassBatch > 0 &&
                biass[0] != nullptr && biass[0]->dims.size() > 0) {
                return false;
            }
        }
        return weights[2]->isDiskWeight;
    }

    // GGML's generic MoE path has different activation boundaries from V4.1.
    // Keep the disk expert in its canonical gate/up layout and reuse the CPU
    // linear kernels, without creating a second NUMA copy outside the cache cap.
    static bool DiskV41CpuExpert(const Data &gate, const Data &down) {
        return (gate.dataType == DataType::DATA_GGUF_FORMAT && down.dataType == DataType::DATA_GGUF_FORMAT) ||
               (gate.dataType == DataType::FLOAT16 && down.dataType == DataType::FLOAT16);
    }

    static void RunDiskV41GgmlExpert(Data &input, Data &output, Data &gate, Data &down,
                                     const Data &scores, float swigluLimit,
                                     bool shared, bool quantizeShared) {
        int rows = input.dims[0], hidden = input.dims[1], middle = down.dims[1];
        Data x(DataType::FLOAT32, {rows, hidden});
        Data h(DataType::FLOAT32, {rows, middle});
        Data gateUp(DataType::FLOAT32), result(DataType::FLOAT32), bias;
        x.Allocate(false); h.Allocate(false);
        for (int row = 0; row < rows; ++row) {
            float *values = (float*)x.cpuData + (size_t)row * hidden;
            for (int col = 0; col < hidden; ++col)
                values[col] = RoundFloat32ToBFloat16RNE(
                    ReadDiskFloatValue(input.cpuData, input.dataType, (size_t)row * hidden + col));
            if (!shared || quantizeShared)
                QuantizeDequantizeFP8E4M3Blocks(values, hidden, 32);
        }
        auto project = [&](Data &activation, Data &weight, Data &target) {
            DoCpuLinearReshape(activation, weight, target);
            DoCpuLinear(activation, weight, bias, target);
        };
        project(x, gate, gateUp);
        for (int row = 0; row < rows; ++row) {
            float *values = (float*)h.cpuData + (size_t)row * middle;
            const float *projections = (float*)gateUp.cpuData + (size_t)row * middle * 2;
            float route = ((float*)scores.cpuData)[row];
            for (int col = 0; col < middle; ++col) {
                float g = RoundFloat32ToBFloat16RNE(projections[col]);
                float u = RoundFloat32ToBFloat16RNE(projections[middle + col]);
                if (!shared && swigluLimit > 0.f) {
                    g = std::min(g, swigluLimit);
                    u = std::max(-swigluLimit, std::min(u, swigluLimit));
                }
                float exponent = V41ReferenceMathEnabled() ? V41CPUMath().Exp(-g) : std::exp(-g);
                values[col] = RoundFloat32ToBFloat16RNE(
                    (shared ? 1.f : route) * (g / (1.f + exponent)) * u);
            }
            if (!shared || quantizeShared)
                QuantizeDequantizeFP8E4M3Blocks(values, middle, 32);
        }
        project(h, down, result);
        output.Allocate(false);
        for (size_t i = 0; i < (size_t)rows * hidden; ++i)
            WriteDiskFloatValue(output.cpuData, output.dataType, i,
                RoundFloat32ToBFloat16RNE(((float*)result.cpuData)[i]) *
                    (shared ? ((float*)scores.cpuData)[i / hidden] : 1.f));
    }

    static void RunDiskGlmGGUFCpuExpert(Data &input, Data &output, Data &gate, Data &down,
                                        const Data &scores, float limit) {
        const int rows = input.dims[0], hidden = input.dims[1], inter = down.dims[1];
        auto *pool = GetAlivePool();
        const int first = pool->curActivateThreadInterval.first;
        const int threads = pool->curActivateThreadInterval.second - first;
        // Both tiers retain the on-disk IQ layout. Native Q8_K dots read it
        // directly; cache hits must never copy or R4-repack expert weights.
        gate.disableGGUFRepack = down.disableGGUFRepack = true;
        std::vector<float> x(size_t(rows) * hidden), projections(size_t(rows) * inter * 2);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = BFloat16BitsToFloat32(reinterpret_cast<uint16_t *>(input.cpuData)[i]);
        RunLinearFloat32GGUF(x.data(), gate.cpuData, projections.data(), nullptr,
            &gate, rows, hidden, 2 * inter, pool, first, threads);
        std::vector<float> middle(size_t(rows) * inter), result(size_t(rows) * hidden);
        for (int row = 0; row < rows; ++row) for (int col = 0; col < inter; ++col) {
            const float *p = projections.data() + size_t(row) * inter * 2;
            float g = RoundFloat32ToBFloat16RNE(p[col]);
            float u = RoundFloat32ToBFloat16RNE(p[inter + col]);
            if (limit > 0) { g = std::min(g, limit); u = std::clamp(u, -limit, limit); }
            middle[size_t(row) * inter + col] = RoundFloat32ToBFloat16RNE(
                (g / (1.f + std::exp(-g))) * u * reinterpret_cast<const float *>(scores.cpuData)[row]);
        }
        if (down.ggmlType == GGML_TYPE_IQ4_XS) {
            std::vector<uint16_t> bf16(middle.size());
            for (size_t i = 0; i < bf16.size(); ++i) bf16[i] = Float32ToBFloat16RNEBits(middle[i]);
            std::vector<std::unique_ptr<MultiThreadGemmOp>> ops;
            for (int t = 0; t < threads; ++t) {
                ops.emplace_back(new MultiThreadGemmOp(reinterpret_cast<uint8_t *>(bf16.data()),
                    DataType::BFLOAT16, down.cpuData, DataType(DATA_GGUF_FORMAT + down.ggmlType),
                    reinterpret_cast<uint8_t *>(result.data()), DataType::FLOAT32,
                    rows, inter, hidden, hidden * t / threads, hidden * (t + 1) / threads));
                pool->PushOp(first + t, ops.back().get());
            }
            for (int t = 0; t < threads; ++t) pool->Wait(first + t);
        } else {
            RunLinearFloat32GGUF(middle.data(), down.cpuData, result.data(), nullptr,
                &down, rows, inter, hidden, pool, first, threads);
        }
        output.dataType = DataType::FLOAT32; output.UpdateUnitSize(); output.Allocate(false);
        for (size_t i = 0; i < result.size(); ++i)
            reinterpret_cast<float *>(output.cpuData)[i] = RoundFloat32ToBFloat16RNE(result[i]);
    }

    bool StageDiskMoeV41Inputs(const Data &input, const Data &index, const Data &score,
                               Data &hostInput, Data &hostIndex, Data &hostScore) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        return DiskMoeHandoffWorkspace::Get(FastllmCudaGetDevice()).Stage(
            input, index, score, hostInput, hostIndex, hostScore);
#else
        return false;
#endif
    }

    bool DiskMergeMOE::RunGpuDecode(Data &input, Data &index, Data &score, Data &output,
                                   std::vector<Data *> &weights, float swigluLimit) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (input.dataType != BFLOAT16 || input.dims.size() != 2 || input.dims[0] != 1 ||
                input.multiDeviceData || index.multiDeviceData || score.multiDeviceData ||
                output.isFake || output.cudaDataBorrowed || output.multiDeviceData ||
                (index.dataType != INT32 && index.dataType != INT32PARAM) || score.dataType != FLOAT32 ||
                index.dims != score.dims || index.dims.size() != 2 || index.dims[0] != 1 ||
                index.dims[1] < 1 || index.dims[1] > 16 ||
                weights.size() < 4 || weights.size() % 2 || weights[0] || weights[1]) return false;
        const int device = FastllmCudaGetDevice();
        if (output.cudaData && !output.dataDeviceIds.empty() && output.dataDeviceIds[0] != device) return false;
        // The adapter cannot accidentally execute resident CPU/NUMA/CUDA
        // weights. Unselected disk formats keep their existing fallback.
        for (size_t e = 2; e < weights.size(); e += 2)
            if (!weights[e] || !weights[e + 1] || !weights[e]->isDiskWeight || !weights[e + 1]->isDiskWeight)
                return false;
        auto &handoff = DiskMoeHandoffWorkspace::Get(device);
        Data *x = &input, *ids = &index, *scores = &score;
        if (input.dataDevice != CPU || index.dataDevice != CPU || score.dataDevice != CPU) {
            if (!handoff.Stage(input, index, score, handoff.cpuInput, handoff.cpuIndex, handoff.cpuScore)) return false;
            x = &handoff.cpuInput; ids = &handoff.cpuIndex; scores = &handoff.cpuScore;
        }
        if (!x->cpuData || !ids->cpuData || !scores->cpuData) return false;
        const int count = int(weights.size() / 2) - 1;
        for (int k = 0; k < ids->dims[1]; ++k) {
            const int e = std::clamp(reinterpret_cast<int32_t *>(ids->cpuData)[k], 0, count - 1) + 1;
            if (!DiskV41GGUFPair(*weights[2 * e], *weights[2 * e + 1]) ||
                    weights[2 * e]->dims[1] != x->dims[1]) return false;
        }
        // The exact same cache, expert kernels, stable ID-order FP32 sum and
        // BF16 boundary as RunCached. Only the handoff/output ownership differs.
        handoff.cpuOutput.Resize(x->dims);
        if (!RunCached({{"input", x}, {"index", ids}, {"score", scores},
                {"output", &handoff.cpuOutput}, {"weights", reinterpret_cast<Data *>(weights.data())}},
                {{"swigluLimit", swigluLimit}}, {{"weights___batch", int(weights.size())},
                {"deepSeekV4Mode", 1}, {"activationQuantBlock", 32}}, CachedMode::GpuDecode)) return false;
        handoff.Upload(handoff.cpuOutput, output);
        return true;
#else
        return false;
#endif
    }

    bool DiskMergeMOE::RunGpuGGUFDecode(Data &input, Data &index, Data &score, Data &output,
                                        std::vector<Data *> &weights,
                                        const std::function<void()> &sharedExpert) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!GetMoeCudaCacheBytes() ||
            (input.dataType != FLOAT32 && input.dataType != FLOAT16 && input.dataType != BFLOAT16) ||
            input.dims.size() != 2 || input.dims[0] != 1 || input.multiDeviceData ||
            index.multiDeviceData || score.multiDeviceData || output.multiDeviceData ||
            output.isFake || output.cudaDataBorrowed ||
            (index.dataType != INT32 && index.dataType != INT32PARAM) || score.dataType != FLOAT32 ||
            index.dims != score.dims || index.dims.size() != 2 || index.dims[0] != 1 ||
            index.dims[1] < 1 || index.dims[1] > 16 ||
            weights.size() < 4 || weights.size() % 2 || weights[0] || weights[1]) return false;
        const int device = FastllmCudaGetDevice();
        if (output.cudaData && !output.dataDeviceIds.empty() && output.dataDeviceIds[0] != device) return false;
        for (size_t e = 2; e < weights.size(); e += 2)
            if (!weights[e] || !weights[e + 1] || !weights[e]->isDiskWeight || !weights[e + 1]->isDiskWeight)
                return false;
        auto &handoff = DiskMoeHandoffWorkspace::Get(device);
        if (!handoff.Stage(input, index, score, handoff.cpuInput, handoff.cpuIndex, handoff.cpuScore)) return false;
        const int count = int(weights.size() / 2) - 1;
        for (int k = 0; k < handoff.cpuIndex.dims[1]; ++k) {
            const int e = std::clamp(reinterpret_cast<const int32_t *>(handoff.cpuIndex.cpuData)[k], 0, count - 1) + 1;
            if (!DiskOrdinaryGGUFPair(*weights[2 * e], *weights[2 * e + 1]) ||
                weights[2 * e]->dims[1] != input.dims[1]) return false;
        }
        // The callback can submit the shared branch while CPU experts run.
        // None of its work delays the input/routing readback above.
        if (sharedExpert) sharedExpert();
        auto &result = handoff.cpuOrdinaryOutput;
        result.Resize(input.dims);
        AssertInFastLLM(RunCached({{"input", &handoff.cpuInput}, {"index", &handoff.cpuIndex},
            {"score", &handoff.cpuScore}, {"output", &result},
            {"weights", reinterpret_cast<Data *>(weights.data())}}, {},
            {{"weights___batch", int(weights.size())}, {"gateType", int(MoeGateSwiglu)}}, CachedMode::GpuDecode),
            "Disk ordinary GGUF decode failed.\n");
        handoff.Upload(result, output);
        return true;
#else
        return false;
#endif
    }

    bool DiskMergeMOE::RunGpuPrefill(Data &input, Data &index, Data &score, Data &output,
                                     std::vector<Data *> &weights, float swigluLimit) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (input.dataType != BFLOAT16 || input.dataDevice != CUDA || !input.cudaData ||
            input.multiDeviceData || input.dims.size() != 2 ||
            input.dims[0] <= 32 ||
            !DiskMoeGpuPrefillEnabled() || input.dims[0] < DiskMoeGpuPrefillMinTokens() ||
            weights.size() < 4 || weights.size() % 2 || weights[0] || weights[1] ||
            index.dataType != INT32 || score.dataType != FLOAT32 ||
            index.dims.size() != 2 || index.dims != score.dims ||
            index.dims[0] != input.dims[0] || index.dims[1] <= 0 || index.dims[1] > 32 ||
            index.multiDeviceData || score.multiDeviceData || output.isFake || output.cudaDataBorrowed) return false;
        for (size_t e = 2; e < weights.size(); e += 2)
            if (!weights[e] || !weights[e + 1] || !weights[e]->isDiskWeight ||
                !weights[e + 1]->isDiskWeight || !DiskV41GGUFPair(*weights[e], *weights[e + 1])) return false;
        if (!FastllmCudaV41GGUFStreamedSupported(weights[2]->ggmlType, weights[3]->ggmlType,
                input.dims[0], input.dims[1], weights[3]->dims[1], weights.size() / 2 - 1,
                index.dims[1])) return false;
        // Only routing metadata needs host bucketing. Keep activation ownership
        // and the resident output independent of the CPU executor's placement.
        Data hostIndex, hostScore;
        hostIndex.CopyFrom(index); hostIndex.ToDevice(CPU);
        hostScore.CopyFrom(score); hostScore.ToDevice(CPU);
        return RunCached({{"input", &input}, {"index", &hostIndex}, {"score", &hostScore},
            {"output", &output}, {"weights", reinterpret_cast<Data *>(weights.data())}},
            {{"swigluLimit", swigluLimit}}, {{"weights___batch", int(weights.size())},
             {"deepSeekV4Mode", 1}, {"activationQuantBlock", 32}}, CachedMode::GpuPrefill);
#else
        return false;
#endif
    }

    bool DiskMergeMOE::RunCached(const DataDict &datas, const FloatDict &floatParams,
                                  const IntDict &intParams, CachedMode mode) {
        const bool gpuPrefillOnly = mode == CachedMode::GpuPrefill;
        auto &cache = GetDiskExpertCache();
        auto guard = cache.Lock();
        cache.Trim();
        Data &input = *datas.at("input"), &output = *datas.at("output");
        Data &index = *datas.at("index"), &score = *datas.at("score");
        ToDataType(score, DataType::FLOAT32);
        Data **weights = (Data**)datas.at("weights");
        int count = intParams.at("weights___batch") / 2 - 1;
        int tokens = input.dims[0], hidden = input.dims[1], topk = index.dims[1];
        bool v4 = intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode");
        int quantBlock = intParams.count("activationQuantBlock") ? intParams.at("activationQuantBlock") : 128;
        bool quantShared = intParams.count("quantizeSharedExpert") && intParams.at("quantizeSharedExpert");
        MoeGateType gateType = intParams.count("gateType") ? (MoeGateType)intParams.at("gateType") : MoeGateSwiglu;
        float sharedScale = floatParams.count("sharedScale") ? floatParams.at("sharedScale") : 1.0f;
        float limit = floatParams.count("swigluLimit") ? floatParams.at("swigluLimit") : 0.0f;
#ifdef USE_CUDA
        auto ordinaryGGUF = [&](const Data *gate, const Data *down) {
            return GetMoeCudaCacheBytes() && !v4 && limit == 0 && gateType == MoeGateSwiglu &&
                (input.dataType == FLOAT16 || input.dataType == BFLOAT16 || input.dataType == FLOAT32) &&
                DiskOrdinaryGGUFPair(*gate, *down);
        };
        auto glmGGUF = [&](const Data *gate, const Data *down) {
            return v4 && quantBlock == 128 && gateType == MoeGateSwiglu &&
                input.dataType == DataType::BFLOAT16 && DiskGlmGGUFPair(*gate, *down);
        };
#endif
        auto v41GGUF = [&](const Data *gate, const Data *down) {
#ifdef USE_CUDA
            // Shared experts have different quantization/score placement.
            return gate != weights[0] && v4 && quantBlock == 32 && gateType == MoeGateSwiglu &&
                (input.cudaData || GetMoeCudaCacheBytes() || mode == CachedMode::GpuDecode) &&
                input.dataType == BFLOAT16 && DiskV41GGUFPair(*gate, *down);
#else
            return false;
#endif
        };
        auto repackCpu = [&](const Data *gate, const Data *down) {
            return v4 && quantBlock == 32 && gateType == MoeGateSwiglu && !v41GGUF(gate, down) &&
                gate->dataType == DataType::DATA_GGUF_FORMAT && down->dataType == DataType::DATA_GGUF_FORMAT;
        };
        IntDict params = intParams;
        params["weights___batch"] = params["biass___batch"] = 4;
        params["diskMoeDecode"] = 1;
        struct Route { int token; float score; int slot; };
        std::vector<std::vector<Route>> routes(count + 1);
        for (int token = 0; token < tokens; ++token) {
            for (int j = 0; j < topk; ++j) {
                int id = std::max(0, std::min(((int32_t*)index.cpuData)[token * topk + j], count - 1));
                routes[id + 1].push_back({token, ((float*)score.cpuData)[token * topk + j], token * topk + j});
            }
            if (weights[0] && weights[1]) routes[0].push_back({token, sharedScale, -1});
        }
        std::vector<float> sum(gpuPrefillOnly ? 0 : (size_t)tokens * hidden, 0.0f);
        bool nativeGlm = false, nativeV41GGUF = false, nativeOrdinaryGGUF = false;
        bool routedV41GGUF = topk > 0;
#ifdef USE_CUDA
        nativeOrdinaryGGUF = routes[0].empty() && topk > 0;
        for (int e = 1; e <= count && nativeOrdinaryGGUF; ++e) if (!routes[e].empty()) {
            nativeOrdinaryGGUF = weights[2 * e] && weights[2 * e + 1] &&
                weights[2 * e]->isDiskWeight && weights[2 * e + 1]->isDiskWeight &&
                ordinaryGGUF(weights[2 * e], weights[2 * e + 1]);
        }
        nativeGlm = routes[0].empty() && topk > 0;
        for (int e = 1; e <= count && nativeGlm; ++e) if (!routes[e].empty()) {
            nativeGlm = weights[2 * e] && weights[2 * e + 1] &&
                weights[2 * e]->isDiskWeight && weights[2 * e + 1]->isDiskWeight &&
                glmGGUF(weights[2 * e], weights[2 * e + 1]);
        }

#endif
        for (int e = 1; e <= count && routedV41GGUF; ++e) if (!routes[e].empty()) {
            routedV41GGUF = weights[2 * e] && weights[2 * e + 1] &&
                weights[2 * e]->isDiskWeight && weights[2 * e + 1]->isDiskWeight &&
                v41GGUF(weights[2 * e], weights[2 * e + 1]);
        }
        // A shared expert has its own arithmetic, but must not disable the
        // canonical CPU batch for the independent routed experts.
        nativeV41GGUF = routedV41GGUF && routes[0].empty();
        bool changedPrefillRoutes = false;
        if (nativeV41GGUF && tokens > 32) {
            float change = 0;
            for (int e = 1; e <= count; ++e) if (weights[2 * e]) {
                auto &frequency = cache.entries[weights[2 * e]].prefillFrequency;
                const float next = float(routes[e].size()) / tokens;
                change += std::abs(next - frequency);
                frequency = next;
            }
            // Once decode has learned a working set, require >5% total
            // variation in the prompt's expert distribution before replacing
            // it. Small prompt edits must not reset the continuation cache.
            const bool learned = cache.entries[weights[2]].canonicalDecodeSteps >= 32;
            changedPrefillRoutes = change > (learned ? .1f * topk : 0.f);
        }
        if (nativeV41GGUF) {
            auto &steps = cache.entries[weights[2]].canonicalDecodeSteps;
            if (tokens == 1) steps = std::min(32u, steps + 1);
            else if (tokens <= 32 || changedPrefillRoutes) steps = 0;
        }
        int prefetchDepth = nativeGlm || nativeV41GGUF || (v4 && quantBlock == 32 && tokens <= 8) ? 2 : 1;
        // Workers may start the next queued read while the coordinator computes
        // or maintains the cache. Bound completed + in-flight payloads as well
        // as task count. GPU prefill may widen this after selecting an offloaded
        // expert; CPU-only execution keeps its existing streaming window.
        int prefetchWindow = nativeV41GGUF || (routedV41GGUF && tokens <= 32) ||
            (v4 && quantBlock == 32 && tokens == 1) ? 8 : prefetchDepth;
        auto readBytes = [&](int id) {
            uint64_t bytes = 0;
            for (const Data *w : {weights[id * 2], weights[id * 2 + 1]}) {
                uint64_t stored = 0;
                for (const auto &part : w->diskWeightParts) stored += part.bytes;
                bytes += std::max<uint64_t>(stored, w->GetBytes());
            }
            return bytes;
        };
        std::map<int, std::future<std::unique_ptr<DiskCachedExpert>>> pendingReads;
        std::vector<std::unique_ptr<DiskCachedExpert>> decodeLoaded(count + 1);
        // Unlike std::async, a packaged-task future does not wait on teardown.
        // Finish the read before the cache lock or model weight pointers expire.
        struct WaitPending {
            decltype(pendingReads) &reads;
            ~WaitPending() { for (auto &read : reads) if (read.second.valid()) read.second.wait(); }
        } waitPending{pendingReads};
        int device = -1;
#ifdef USE_CUDA
        if (GetMoeCudaCacheBytes() || mode == CachedMode::GpuDecode) device = FastllmCudaGetDevice();
        if (input.cudaData) {
            device = GetPointerDeviceId(input.cudaData);
            if (device >= 0) FastllmCudaSetDevice(device);
        }
        struct RestoreDevice {
            int device;
            ~RestoreDevice() { if (device >= 0) FastllmCudaSetDevice(device); }
        } restoreDevice{device};
        std::vector<int> cudaDevices{device};
        if (nativeGlm && !diskMoeCudaDevices.empty()) cudaDevices = diskMoeCudaDevices;
#endif
        int cudaCandidate = -1;
        auto cudaHit = [&](const DiskExpertEntry &entry) -> DiskCachedExpert * {
#ifdef USE_CUDA
            for (int d : cudaDevices) if (auto *hit = entry.Cuda(d)) return hit;
#endif
            return nullptr;
        };
#ifdef USE_CUDA
        auto promotionDevice = [&](uint64_t bytes) {
            int target = device;
            uint64_t least = std::numeric_limits<uint64_t>::max();
            bool room = false;
            for (int d : cudaDevices) if (d >= 0 && cache.cudaBytes[d] <= GetMoeCudaCacheBytes() &&
                bytes <= GetMoeCudaCacheBytes() - cache.cudaBytes[d] && cache.cudaBytes[d] < least) {
                target = d; least = cache.cudaBytes[d]; room = true;
            }
            if (!room) {
                DiskExpertEntry *weakest = nullptr;
                for (int d : cudaDevices) {
                    auto *entry = cache.Weakest(d);
                    if (entry && (!weakest || cache.Colder(entry, weakest))) {
                        weakest = entry; target = d;
                    }
                }
            }
            return target;
        };
#endif
        for (int expert = 0; expert <= count; ++expert) {
            Data *gate = weights[expert * 2], *down = weights[expert * 2 + 1];
            if (routes[expert].empty() || !gate || !down || !gate->isDiskWeight || !down->isDiskWeight) continue;
            auto &entry = cache.entries[gate];
            cache.Touch(entry, routes[expert].size(), tokens);
#ifdef USE_CUDA
            unsigned candidateHeat = cudaCandidate < 0 ? 0 :
                cache.entries.at(weights[cudaCandidate * 2]).Heat(cache.Epoch());
            if (device >= 0 && GetMoeCudaCacheBytes() && entry.visits >= 2 &&
                !cudaHit(entry) &&
                !(v4 && quantBlock == 32 && DiskV41CpuExpert(*gate, *down) && !v41GGUF(gate, down)) &&
                (gate->dataType != DataType::DATA_GGUF_FORMAT || ordinaryGGUF(gate, down) || glmGGUF(gate, down) || v41GGUF(gate, down)) &&
                DiskCudaWeightType(*gate) != DataType::DATA_AUTO_NONE &&
                DiskCudaWeightType(*down) != DataType::DATA_AUTO_NONE &&
                entry.Heat(cache.Epoch()) > candidateHeat) {
                cudaCandidate = expert;
            }
#endif
        }
        auto prefetch = [&](int firstOrder) {
            uint64_t queuedBytes = 0;
            for (const auto &pending : pendingReads) queuedBytes += readBytes(pending.first);
            for (int next = firstOrder; next <= count + 1 && (int)pendingReads.size() < prefetchWindow; ++next) {
                int id = next % (count + 1);
                Data *nextGate = weights[id * 2], *nextDown = weights[id * 2 + 1];
                if (routes[id].empty() || !nextGate || !nextDown ||
                    !nextGate->isDiskWeight || !nextDown->isDiskWeight || pendingReads.count(id) || decodeLoaded[id]) continue;
                auto it = cache.entries.find(nextGate);
                if (it != cache.entries.end() && (it->second.cpu || cudaHit(it->second))) continue;
                const uint64_t bytes = readBytes(id);
                // Always permit one expert even if it exceeds the window.
                if (!pendingReads.empty() && queuedBytes + bytes > (128ULL << 20)) break;
                // Allocate the future slot before starting work, so teardown
                // can wait for every queued read even if allocation throws.
                auto inserted = pendingReads.emplace(id, std::future<std::unique_ptr<DiskCachedExpert>>{});
                const bool parallelParts = nativeV41GGUF && tokens == 1;
                inserted.first->second = cache.prefetch.Read(nextGate, nextDown,
                    repackCpu(nextGate, nextDown), parallelParts ? 8 : prefetchDepth, parallelParts);
                queuedBytes += bytes;
            }
        };
        // Streamed prefill reads directly into pinned slots below. Do not
        // also queue anonymous expert records for the same misses.
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool ordinaryStream = nativeOrdinaryGGUF && input.dataType == FLOAT32;
        const bool v41Stream = nativeV41GGUF && device >= 0 &&
            FastllmCudaV41GGUFStreamedSupported(weights[2]->ggmlType, weights[3]->ggmlType,
                tokens, input.dims[1], weights[3]->dims[1], count, topk);
        if ((v41Stream || (ordinaryStream && tokens <= 4096)) && device >= 0 && tokens > 32 &&
            DiskMoeGpuPrefillEnabled() && tokens >= DiskMoeGpuPrefillMinTokens()) {
            FastllmCudaV41DiskExperts source;
            auto &staging = cache.ggufStaging[device];
            if (!staging) staging = std::make_unique<FastllmCudaV41DiskStaging>();
            source.staging = staging.get();
            source.residents.resize(2 * count, nullptr);
            uint64_t gpuRoutes = 0;
            for (int e = 1; e <= count; ++e) if (!routes[e].empty()) {
                auto *hit = cudaHit(cache.entries.at(weights[2 * e]));
                if (hit && hit->device == device) {
                    source.residents[2 * (e - 1)] = hit->gate->cudaData;
                    source.residents[2 * (e - 1) + 1] = hit->down->cudaData;
                    gpuRoutes += routes[e].size();
                }
            }
            // Choose this layer's RAM working set once, before any reader
            // borrows its records. Retain hot prompt experts as their existing
            // streamed reads complete, rather than rereading them at decode.
            // Keep the layer's byte allocation: a bulk scan must not evict
            // another layer's hot experts or churn the cache on every miss.
            const bool replaceHostProfile = changedPrefillRoutes || ordinaryStream;
            std::vector<bool> keepHost(count + 1, !replaceHostProfile);
            // An identical prompt distribution must not replace the working
            // set learned by its previous decode with the older prefill prior.
            if (replaceHostProfile) {
                const uint64_t hostBudget = cache.CpuBudget(GetMoeCpuCacheBytes());
                uint64_t layerBudget = hostBudget - std::min(hostBudget, cache.cpuBytes);
                std::vector<int> ranked;
                for (int e = 1; e <= count; ++e) {
                    if (!weights[2 * e] || !weights[2 * e + 1]) continue;
                    auto &entry = cache.entries[weights[2 * e]];
                    if (entry.cpu) layerBudget += entry.cpu->Bytes();
                    if (!cudaHit(entry) && (!routes[e].empty() || entry.cpu)) ranked.push_back(e);
                }
                std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                    if (routes[a].size() != routes[b].size()) return routes[a].size() > routes[b].size();
                    const auto &ea = cache.entries.at(weights[2 * a]), &eb = cache.entries.at(weights[2 * b]);
                    if (bool(ea.cpu) != bool(eb.cpu)) return bool(ea.cpu);
                    return ea.Heat(cache.Epoch()) > eb.Heat(cache.Epoch());
                });
                for (int e : ranked) {
                    const uint64_t bytes = DiskGGUFAllocationBytes(weights[2 * e]->GetBytes()) +
                        DiskGGUFAllocationBytes(weights[2 * e + 1]->GetBytes());
                    if (bytes <= layerBudget) { keepHost[e] = true; layerBudget -= bytes; }
                }
                for (int e = 1; e <= count; ++e) {
                    if (!weights[2 * e] || !weights[2 * e + 1]) continue;
                    auto &entry = cache.entries.at(weights[2 * e]);
                    if (entry.cpu && !keepHost[e]) {
                        // A routed victim still supplies this prefill. Consume
                        // it first, then recycle its RAM slot after the read,
                        // avoiding an otherwise unnecessary SSD reread.
                        if (!routes[e].empty() && !cudaHit(entry)) {
                            if (source.releaseFirst.empty()) source.releaseFirst.resize(count);
                            source.releaseFirst[e - 1] = true;
                        } else cache.Evict(entry, -1);
                    }
                }
            }
            std::vector<std::unique_ptr<DiskCachedExpert>> retained(count + 1);
            std::unique_ptr<DiskCachedExpert> promotion;
            uint64_t reservedHost = 0;
            source.read = [&](int e, int part, uint8_t *storage, size_t capacity) {
                auto &entry = cache.entries.at(weights[2 * e]);
                const Data *original = weights[2 * e + part];
                const Data *host = entry.cpu ? (part ? entry.cpu->down.get() : entry.cpu->gate.get()) : nullptr;
                if (!part) {
                    if (host) cache.stats.cpuHits += routes[e].size();
                    else {
                        cache.stats.misses += routes[e].size();
                        for (const auto *w : {weights[2 * e], weights[2 * e + 1]})
                            if (!cache.ggufReadAhead.items.count(w))
                                for (const auto &p : w->diskWeightParts) cache.stats.diskBytes += p.bytes;
                        const uint64_t bytes = DiskGGUFAllocationBytes(weights[2 * e]->GetBytes()) +
                            DiskGGUFAllocationBytes(weights[2 * e + 1]->GetBytes());
                        const uint64_t budget = cache.CpuBudget(GetMoeCpuCacheBytes());
                        if ((e == cudaCandidate || keepHost[e]) && bytes <= budget &&
                                cache.cpuBytes + reservedHost <= budget - bytes) {
                            auto record = std::make_unique<DiskCachedExpert>();
                            record->gate = AllocateDiskGGUFHost(*weights[2 * e], record->gateStorage);
                            record->down = AllocateDiskGGUFHost(*weights[2 * e + 1], record->downStorage);
                            reservedHost += record->Bytes();
                            retained[e] = std::move(record);
                        }
                    }
                }
                Data *keep = retained[e] ? (part ? retained[e]->down.get() : retained[e]->gate.get()) : nullptr;
                auto ahead = cache.ggufReadAhead.items.find(original);
                auto prefetched = ahead == cache.ggufReadAhead.items.end()
                    ? std::shared_future<const uint8_t *>() : ahead->second;
                std::packaged_task<const uint8_t *()> job([=] {
                    const uint8_t *payload;
                    if (host) { memcpy(storage, host->cpuData, original->GetBytes()); payload = storage; }
                    else payload = prefetched.valid() ? prefetched.get() : ReadDiskGGUFPinned(*original, storage, capacity);
                    if (keep) memcpy(keep->cpuData, payload, original->GetBytes());
                    return payload;
                });
                auto ready = job.get_future();
                cache.streamedPrefetch.Submit(std::packaged_task<void()>(
                    [job = std::move(job)]() mutable { job(); }), 8);
                return ready;
            };
            source.release = [&](int e) {
                auto &entry = cache.entries.at(weights[2 * e]);
                if (entry.cpu && !keepHost[e]) {
                    if (e == cudaCandidate) {
                        promotion = cache.TakeCpu(entry);
                        reservedHost += promotion->Bytes();
                    } else cache.Evict(entry, -1);
                }
                if (!retained[e]) return;
                if (e == cudaCandidate) promotion = std::move(retained[e]);
                else {
                    reservedHost -= retained[e]->Bytes();
                    cache.AdmitCpu(cache.entries.at(weights[2 * e]), std::move(retained[e]));
                }
            };
            Data x, result;
            if (input.cudaData && (!ordinaryStream || input.dataDevice == CUDA)) {
                x.dataType = input.dataType; x.Resize(input.dims);
                x.cudaData = input.cudaData; x.cudaDataBorrowed = true;
                x.dataDevice = CUDA; x.dataDeviceIds = {device};
            } else {
                // A CPU executor view may retain a stale CUDA allocation from
                // an earlier value or dtype. CPU placement is authoritative.
                x.CopyFrom(input); x.ToDevice(CUDA, {device}, true);
            }
            const auto *ids = reinterpret_cast<const int32_t *>(index.cpuData);
            const auto *scales = reinterpret_cast<const float *>(score.cpuData);
            std::vector<int32_t> orderedIds;
            std::vector<float> orderedScores;
            if (ordinaryStream) {
                // The ordinary stream reduces in route order. Supply stable
                // expert-ID order to match this disk path's FP32 accumulation,
                // including duplicate, signed and zero-weight routes.
                orderedIds.resize(size_t(tokens) * topk); orderedScores.resize(orderedIds.size());
                std::vector<int> order(topk);
                for (int row = 0; row < tokens; ++row) {
                    for (int k = 0; k < topk; ++k) order[k] = k;
                    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                        return ids[row * topk + a] < ids[row * topk + b];
                    });
                    for (int k = 0; k < topk; ++k) {
                        orderedIds[row * topk + k] = ids[row * topk + order[k]];
                        orderedScores[row * topk + k] = scales[row * topk + order[k]];
                    }
                }
                ids = orderedIds.data(); scales = orderedScores.data();
            }
            const bool computed = ordinaryStream ? FastllmCudaMergeMOEGGUFDisk(x,
                cache.ggufWorkspace[device], result, weights, count, ids, scales, topk, source) :
                FastllmCudaMergeMOEV41GGUFDisk(x, cache.ggufWorkspace[device], result, weights,
                    count, ids, scales, topk, limit, source);
            if (computed) {
                cache.stats.cudaHits += gpuRoutes;
                if (cache.ggufReadAhead.layer == weights[2]) cache.ggufReadAhead.Clear();
                if (cudaCandidate >= 0) {
                    auto &entry = cache.entries.at(weights[2 * cudaCandidate]);
                    const uint64_t bytes = weights[2 * cudaCandidate]->GetBytes() +
                        weights[2 * cudaCandidate + 1]->GetBytes();
                    std::unique_ptr<DiskCachedExpert> recycled;
                    if ((promotion || entry.cpu) &&
                            cache.MakeRoom(&entry, device, bytes, GetMoeCudaCacheBytes(), &recycled)) {
                        if (!promotion) promotion = cache.TakeCpu(entry);
                        promotion->packedCuda = ordinaryStream;
                        bool uploaded;
                        cache.retiredCpuBytes += UploadDiskExpert(*promotion, device, uploaded, std::move(recycled), &entry);
                        cache.FinishPromotion(entry, promotion, device, uploaded);
                    } else if (promotion && promotion->Bytes() <= cache.CpuBudget(GetMoeCpuCacheBytes()) &&
                            cache.cpuBytes <= cache.CpuBudget(GetMoeCpuCacheBytes()) - promotion->Bytes()) {
                        cache.AdmitCpu(entry, std::move(promotion));
                    }
                }
                if (gpuPrefillOnly) output.CopyFrom(result);
                else {
                    result.ToDevice(CPU); output.Allocate(false);
                    memcpy(output.cpuData, result.cpuData, result.GetBytes());
                }
                if (cache.NeedsReclaimCpu()) cache.Defer([&cache] { cache.ReclaimCpu(); });
                return true;
            }
        }
#endif
        if (gpuPrefillOnly) return false;
        prefetch(1);
#ifdef USE_CUDA
        std::unique_ptr<DiskV41ResidentBatch> v41Resident;
        std::vector<bool> v41Queued(count + 1, false);
        if (device >= 0 && tokens <= 8 && topk <= 16 && v4 && quantBlock == 32 &&
            gateType == MoeGateSwiglu && input.dataType == BFLOAT16) {
            auto batch = std::make_unique<DiskV41ResidentBatch>(device, hidden, size_t(tokens) * (topk + 1));
            std::vector<float> scales;
            std::vector<int> rows;
            for (int order = 1; order <= count + 1; ++order) {
                const int e = order % (count + 1);
                if (routes[e].empty() || !weights[2 * e]) continue;
                auto found = cache.entries.find(weights[2 * e]);
                if (found == cache.entries.end()) continue;
                auto *hit = cudaHit(found->second);
                if (!hit || hit->device != device ||
                    hit->gate->dataType != NVFP4_BLOCK_32_E8M0 || hit->down->dataType != NVFP4_BLOCK_32_E8M0) continue;
#ifndef USE_ROCM
                // Resident decode reads native 17-byte blocks. Restore once
                // when a prefill-prepared expert first enters this batch.
                FastllmCudaSetDiskMxfp4MarlinLayout(*hit->gate, false);
                FastllmCudaSetDiskMxfp4MarlinLayout(*hit->down, false);
#endif
                batch->experts.push_back({hit, int(rows.size()), int(routes[e].size()), e == 0});
                v41Queued[e] = true;
                for (const auto &task : routes[e]) {
                    rows.push_back(task.token); scales.push_back(task.score);
                    batch->slots.push_back(task.slot < 0 ? tokens * topk + task.token : task.slot);
                }
            }
            if (!rows.empty()) {
                batch->input.Resize({int(rows.size()), hidden}); batch->input.Allocate(false);
                batch->scores.Resize({int(rows.size())}); batch->scores.Allocate(false);
                for (size_t row = 0; row < rows.size(); ++row)
                    memcpy(batch->input.cpuData + row * hidden * 2, input.cpuData + size_t(rows[row]) * hidden * 2, hidden * 2);
                memcpy(batch->scores.cpuData, scales.data(), scales.size() * sizeof(float));
                // Own the batch before launching, including exception cleanup.
                v41Resident = std::move(batch);
                v41Resident->Launch(limit, quantShared);
            }
        }
#endif
        // Complete independent RAM-resident routes while disk misses load.
        // Each synthetic row keeps one route's score and BF16 boundary, while
        // the row index selects its expert. This avoids one full CpuMergeMOE
        // call per verify expert without changing the executed kernels.
        std::vector<int> cpuBatchStarts(count + 1, -1);
        Data cpuBatchOutput(DataType::BFLOAT16);
        if (tokens <= 8 && v4 && quantBlock == 32 && gateType == MoeGateSwiglu &&
            input.dataType == DataType::BFLOAT16) {
            std::vector<int> selected;
            std::vector<Data*> table{nullptr, nullptr};
            for (int id = 1; id <= count; ++id) {
                if (routes[id].empty() || routes[id].size() > 6 ||
                    id == cudaCandidate || !weights[id * 2]) continue;
                auto found = cache.entries.find(weights[id * 2]);
                if (found == cache.entries.end() || cudaHit(found->second) || !found->second.cpu) continue;
                auto *host = found->second.cpu.get();
                if (host->gate->dataType != DataType::NVFP4 ||
                    host->down->dataType != DataType::NVFP4 ||
                    host->gate->blockM != 32 || host->down->blockM != 32) continue;
                selected.push_back(id);
                table.push_back(host->gate.get()); table.push_back(host->down.get());
            }
            if (!selected.empty()) {
                int rows = 0;
                for (int id : selected) rows += (int)routes[id].size();
                Data x(input.dataType, {rows, hidden}), ids(DataType::INT32PARAM, {rows, 1});
                Data scales(DataType::FLOAT32, {rows, 1}), a, b, c;
                x.Allocate(false); ids.Allocate(false); scales.Allocate(false);
                cpuBatchOutput.Resize({rows, hidden});
                const size_t rowBytes = GetDataBytes(input.dataType, 1, hidden);
                int row = 0;
                for (int k = 0; k < (int)selected.size(); ++k) {
                    const int id = selected[k];
                    cpuBatchStarts[id] = row;
                    for (const auto &task : routes[id]) {
                        memcpy(x.cpuData + size_t(row) * rowBytes,
                            input.cpuData + size_t(task.token) * rowBytes, rowBytes);
                        ((int32_t*)ids.cpuData)[row] = k;
                        ((float*)scales.cpuData)[row] = task.score;
                        ++row;
                    }
                }
                std::vector<Data*> biases(table.size(), nullptr);
                DataDict batchData = {{"input", &x}, {"output", &cpuBatchOutput}, {"index", &ids},
                    {"score", &scales}, {"weights", (Data*)table.data()}, {"biass", (Data*)biases.data()},
                    {"w1", &a}, {"w2", &b}, {"w3", &c}};
                IntDict batchParams = params;
                batchParams["weights___batch"] = batchParams["biass___batch"] = table.size();
                CpuMergeMOE::Run("MergeMOE", batchData, floatParams, batchParams);
            }
        }

#ifdef USE_CUDA
        std::unique_ptr<DiskGGUFResidentBatch> resident;
        std::vector<std::unique_ptr<DiskGGUFResidentBatch>> assistResidents;
        std::set<int> residentDevices;
        std::unique_ptr<DiskCachedExpert> deferredPromotion;
        DiskExpertEntry *deferredEntry = nullptr;
#ifndef USE_ROCM
        DiskMxfp4Upload *deferredUpload = nullptr; // Owned by cache under its mutex.
#endif
        // Bound per-route result staging independently of prompt length. Large
        // chunks retain the streaming path; decode/verify batch all GPU hits.
        if ((nativeOrdinaryGGUF || nativeGlm || routedV41GGUF) && device >= 0 &&
            uint64_t(tokens) * (topk + !routes[0].empty()) * hidden * sizeof(float) <= (64ULL << 20)) {
            for (int d : cudaDevices) {
                std::vector<DiskCachedExpert *> selected(count, nullptr);
                bool any = false, uniform = true;
                const Data *layout = nullptr, *downLayout = nullptr;
                for (int e = 1; e <= count; ++e) if (!routes[e].empty()) {
                    auto *hit = cudaHit(cache.entries.at(weights[2 * e]));
                    if (!hit || hit->device != d) continue;
                    selected[e - 1] = hit; any = true;
                    if (!layout) { layout = hit->gate.get(); downLayout = hit->down.get(); }
                    uniform &= hit->gate->ggmlType == layout->ggmlType && hit->gate->dims == layout->dims &&
                        hit->down->ggmlType == downLayout->ggmlType && hit->down->dims == downLayout->dims;
                }
                if (any && uniform) {
                    auto batch = std::make_unique<DiskGGUFResidentBatch>(input, score, index, selected, d, routedV41GGUF, nativeOrdinaryGGUF);
                    // Shared experts retain their own arithmetic and are added
                    // last. Their CPU result must not alias a routed GPU slot.
                    if (!routes[0].empty())
                        batch->perRoute.resize(size_t(tokens) * (topk + 1) * hidden);
                    batch->Launch(limit);
                    residentDevices.insert(d);
                    if (!resident) resident = std::move(batch);
                    else assistResidents.push_back(std::move(batch));
                }
            }
            FastllmCudaSetDevice(device);
        }
#endif
        if (nativeOrdinaryGGUF && tokens == 1 && topk <= 16) {
            std::vector<Data *> table{nullptr, nullptr};
            std::vector<int32_t> ids;
            std::vector<float> scales;
            uint64_t bytes = 0;
            for (int e = 1; e <= count; ++e) if (!routes[e].empty()) {
                auto &entry = cache.entries.at(weights[2 * e]);
                if (cudaHit(entry) || !entry.cpu) continue;
                // A startup-preloaded expert may not have reached the normal
                // per-expert loop yet. Its bytes must stay canonical for CUDA.
                entry.cpu->gate->disableGGUFRepack = entry.cpu->down->disableGGUFRepack = true;
                const int local = int(table.size()) / 2 - 1;
                table.push_back(entry.cpu->gate.get()); table.push_back(entry.cpu->down.get());
                cpuBatchStarts[e] = ids.size();
                for (const auto &r : routes[e]) { ids.push_back(local); scales.push_back(r.score); }
                bytes += routes[e].size() * (weights[2 * e]->GetBytes() + weights[2 * e + 1]->GetBytes());
            }
            if (!ids.empty()) {
                Data index(INT32PARAM, {1, int(ids.size())}, CPU, ids.data());
                Data score(FLOAT32, {1, int(scales.size())}, CPU, scales.data()), a, b, c;
                cpuBatchOutput.dataType = FLOAT32; cpuBatchOutput.UpdateUnitSize();
                cpuBatchOutput.Resize({int(ids.size()), hidden});
                std::vector<Data *> biases(table.size(), nullptr);
                IntDict batchParams = params;
                batchParams["weights___batch"] = batchParams["biass___batch"] = table.size();
                batchParams["diskMoePerRoute"] = 1;
                const auto started = std::chrono::steady_clock::now();
                CpuMergeMOE::Run("MergeMOE", {{"input", &input}, {"output", &cpuBatchOutput},
                    {"index", &index}, {"score", &score}, {"weights", (Data *)table.data()},
                    {"biass", (Data *)biases.data()}, {"w1", &a}, {"w2", &b}, {"w3", &c}},
                    floatParams, batchParams);
                const double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - started).count();
                if (bytes) cache.canonicalCpuUsPerByte.Observe(us / bytes);
            }
        }
#ifdef USE_NUMAS
        if (routedV41GGUF && tokens <= 32 && !V41ReferenceMathEnabled() &&
                uint64_t(tokens) * topk * hidden * sizeof(float) <= (64ULL << 20)) {
            cpuBatchOutput.dataType = FLOAT32; cpuBatchOutput.UpdateUnitSize();
            cpuBatchOutput.Resize({tokens * topk, hidden}); cpuBatchOutput.Allocate(false);
            int outputOffset = 0;
            std::vector<float> x;
            std::vector<int> waiting;
            uint64_t coldBytes = 0;
            bool coldLimitReached = false;
            for (int e = 1; e <= count; ++e) if (!routes[e].empty()) {
                const auto &entry = cache.entries.at(weights[2 * e]);
                if (cudaHit(entry)) continue;
                if (!entry.cpu) {
                    const uint64_t bytes = readBytes(e);
                    // Results survive until ID-order reduction, so their cold
                    // weight leases also need a bound. Later misses retain the
                    // ordinary streaming path instead of accumulating a layer.
                    if (coldLimitReached || (coldBytes && coldBytes + bytes > (128ULL << 20))) {
                        coldLimitReached = true;
                        continue;
                    }
                    coldBytes += bytes;
                }
                waiting.push_back(e);
            }
            // Run RAM hits while SSD reads are in flight. Subsequently consume
            // every ready miss without a barrier on the rest of the read batch.
            // Store per-expert results; reduction below keeps expert-ID order.
            while (!waiting.empty()) {
                std::vector<Data *> table{nullptr, nullptr};
                std::vector<int32_t> ids;
                std::vector<float> scales;
                std::vector<int> selected, remaining;
                x.clear();
                for (int e : waiting) {
                    auto &entry = cache.entries.at(weights[2 * e]);
                    auto *host = entry.cpu.get();
                    if (!host) {
                        auto pending = pendingReads.find(e);
                        if (pending == pendingReads.end() ||
                                pending->second.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                            remaining.push_back(e); continue;
                        }
                        decodeLoaded[e] = pending->second.get(); pendingReads.erase(pending);
                        host = decodeLoaded[e].get();
                    }
                    for (const auto &r : routes[e]) {
                        ids.push_back(selected.size()); scales.push_back(r.score);
                        if (tokens > 1 || x.empty()) {
                            const size_t offset = x.size(); x.resize(offset + hidden);
                            for (int c = 0; c < hidden; ++c)
                                x[offset + c] = ReadDiskFloatValue(input.cpuData, input.dataType, size_t(r.token) * hidden + c);
                        }
                    }
                    selected.push_back(e);
                    table.push_back(host->gate.get()); table.push_back(host->down.get());
                }
                prefetch(1);
                if (!selected.empty()) {
                    const auto started = std::chrono::steady_clock::now();
                    auto *destination = reinterpret_cast<float *>(cpuBatchOutput.cpuData) + size_t(outputOffset) * hidden;
                    const bool computed = tokens == 1 ?
                        HostMoeCanonicalV41Decode(x.data(), destination, table.data(), table.size(),
                            ids.data(), scales.data(), ids.size(), limit) :
                        HostMoeCanonicalV41Batch(x.data(), destination, ids.size(), table.data(), table.size(),
                            ids.data(), scales.data(), limit);
                    if (computed) {
                        uint64_t bytes = 0;
                        for (size_t i = 2; i < table.size(); ++i) bytes += table[i]->GetBytes();
                        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
                        if (tokens == 1 && bytes) cache.canonicalCpuUsPerByte.Observe(us / bytes);
                        for (int e : selected) { cpuBatchStarts[e] = outputOffset; outputOffset += routes[e].size(); }
                    }
                } else {
                    // Do not block on an arbitrary expert: either reader may
                    // finish first. Yield when no CPU work is ready.
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
                waiting.swap(remaining);
            }
        }
#endif
        float *routeResults = nullptr;
#ifdef USE_CUDA
        if (v41Resident) routeResults = v41Resident->perRoute.data();
        else if (resident) routeResults = resident->perRoute.data();
#endif
        auto routeOutput = [&](const Route &task) {
            const size_t slot = task.slot < 0 ? tokens * topk + task.token : task.slot;
            return routeResults ? routeResults + slot * hidden : sum.data() + size_t(task.token) * hidden;
        };
#ifdef USE_CUDA
        // A streamed expert has finished before the next upload. Reuse its
        // record within this invocation, without adding persistent residency.
        std::unique_ptr<DiskCachedExpert> reusableGpu;
        const bool nativeGpuPrefill = device >= 0 && v4 && quantBlock == 32 &&
            gateType == MoeGateSwiglu && DiskMoeGpuPrefillEnabled() &&
            tokens >= std::max(128, DiskMoeGpuPrefillMinTokens());
#ifndef USE_ROCM
        std::unique_ptr<DiskMxfp4Prefill> streamedPrefill;
        bool batchPrefill = nativeGpuPrefill && input.dataType == BFLOAT16 && !routeResults &&
            uint64_t(tokens) * hidden * 6 <= (128ULL << 20);
        int maxMiddle = 0;
        for (int e = 0; e <= count && batchPrefill; ++e) if (!routes[e].empty()) {
            for (int part = 0; part < 2; ++part) {
                const auto *w = weights[e * 2 + part];
                batchPrefill &= w && w->isDiskWeight &&
                    DiskCudaWeightType(*w) == NVFP4_BLOCK_32_E8M0;
            }
            if (batchPrefill) {
                const auto &g = weights[e * 2]->dims, &d = weights[e * 2 + 1]->dims;
                batchPrefill = g[0] == 2 * d[1] && g[1] == hidden && d[0] == hidden;
                maxMiddle = std::max(maxMiddle, g[0]);
            }
        }
        if (batchPrefill) {
            std::vector<int> indices, offsets(count + 1);
            std::vector<float> scales;
            for (int order = 1; order <= count + 1; ++order) {
                const int e = order % (count + 1);
                offsets[e] = indices.size();
                for (const auto &r : routes[e]) { indices.push_back(r.token); scales.push_back(r.score); }
            }
            streamedPrefill = std::make_unique<DiskMxfp4Prefill>(
                input, device, maxMiddle, indices, scales, std::move(offsets));
        }
        struct StreamedRecords {
            int device, next = 0;
            std::unique_ptr<DiskCachedExpert> records[2];
            void *done[2]{};
            explicit StreamedRecords(int device) : device(device) {}
            ~StreamedRecords() {
                if (!done[0] && !done[1]) return;
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
                for (void *event : done) if (event) FastllmCudaEventDestroy(event);
            }
            std::unique_ptr<DiskCachedExpert> Take() {
                if (done[next]) FastllmCudaEventSynchronize(done[next]);
                return std::move(records[next]);
            }
            void Retain(std::unique_ptr<DiskCachedExpert> record) {
                if (!done[next]) done[next] = FastllmCudaEventCreate();
                FastllmCudaEventRecordCurrentThread(done[next]);
                records[next] = std::move(record);
                next ^= 1;
            }
        } streamedRecords(device);
        DiskMxfp4Upload uploader(device);
#endif
#endif
        // V4 reduces routed experts by ID, with the shared expert last. Keep
        // the FP32 sum across tiers; never add separately rounded tier totals.
        for (int order = 1; order <= count + 1; ++order) {
            int expert = order % (count + 1);
            const auto &tasks = routes[expert];
            if (tasks.empty()) continue;
            Data *gate = weights[expert * 2], *down = weights[expert * 2 + 1];
            if (!gate || !down) {
                ErrorInFastLLM("Disk MoE has a missing expert projection: layer=" +
                    std::to_string(intParams.count("layer") ? intParams.at("layer") : -1) +
                    " expert=" + std::to_string(expert - 1) +
                    " gate=" + (gate ? gate->name : "null") + " down=" + (down ? down->name : "null") + "\n");
            }
            const bool disk = gate->isDiskWeight && down->isDiskWeight;
            DiskExpertEntry *entry = disk ? &cache.entries[gate] : nullptr;
            DiskCachedExpert *host = nullptr, *gpu = nullptr;
            std::unique_ptr<DiskCachedExpert> loaded, transientGpu;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            // Local weights are destroyed before the outer streaming state
            // on an exception. Drain their users first in that case.
            struct DrainOnError {
                bool enabled;
                int exceptions = std::uncaught_exceptions();
                ~DrainOnError() {
                    if (enabled && std::uncaught_exceptions() > exceptions)
                        FastllmCudaSyncCurrentThreadStream();
                }
            } drainOnError{streamedPrefill != nullptr};
#endif
            if (entry) {
                gpu = cudaHit(*entry);
                host = entry->cpu.get();
                if (gpu) cache.stats.cudaHits += tasks.size();
                else if (host) cache.stats.cpuHits += tasks.size();
                else {
                    cache.stats.misses += tasks.size();
                    auto pending = pendingReads.find(expert);
                    if (decodeLoaded[expert]) loaded = std::move(decodeLoaded[expert]);
                    else if (pending != pendingReads.end()) {
                        loaded = pending->second.get();
                        pendingReads.erase(pending);
                    } else loaded = ReadDiskExpert(gate, down, repackCpu(gate, down));
                    host = loaded.get();
                    for (const Data *weight : {gate, down})
                        for (const auto &part : weight->diskWeightParts) cache.stats.diskBytes += part.bytes;
                }
            }
            // Refill before computation/cache work; consumption stays ordered.
            prefetch(order + 1);
            const bool cpuBatched = cpuBatchStarts[expert] >= 0;
            if (cpuBatched) {
                for (size_t route = 0; route < tasks.size(); ++route) {
                    const size_t row = cpuBatchStarts[expert] + route;
                    float *dst = routeOutput(tasks[route]);
                    for (int col = 0; col < hidden; ++col)
                        dst[col] += ReadDiskFloatValue(cpuBatchOutput.cpuData,
                            cpuBatchOutput.dataType, (size_t)row * hidden + col);
                }
                // Keep the common cache admission/recycling below: an earlier
                // expert may have evicted this precomputed RAM entry.
            }
            // Keep cold and RAM-cached V4.1 experts on the same GPU prefill
            // path. A large chunk can route only a few rows to each expert;
            // testing expert reuse would move most cache hits back to CPU.
#ifdef USE_CUDA
            const bool v41Canonical = v41GGUF(gate, down);
            const bool ordinaryCanonical = ordinaryGGUF(gate, down);
            const bool canonicalGGUF = ordinaryCanonical || glmGGUF(gate, down) || v41Canonical;
            if (canonicalGGUF && host) {
                host->gate->disableGGUFRepack = true;
                host->down->disableGGUFRepack = true;
            }
            const bool mxfp4 = DiskCudaWeightType(*gate) == DataType::NVFP4_BLOCK_32_E8M0 &&
                DiskCudaWeightType(*down) == DataType::NVFP4_BLOCK_32_E8M0;
            const bool offloadRam = (nativeGpuPrefill && mxfp4) || v41Canonical || ordinaryCanonical;
            if (!cpuBatched && !gpu && host && device >= 0 && DiskMoeGpuPrefillEnabled() &&
                tokens >= DiskMoeGpuPrefillMinTokens() && (loaded || offloadRam) &&
                (gate->dataType != DataType::DATA_GGUF_FORMAT || canonicalGGUF) &&
                !(v4 && quantBlock == 32 && DiskV41CpuExpert(*gate, *down) && !v41Canonical)) {
#ifndef USE_ROCM
                if (streamedPrefill) reusableGpu = streamedRecords.Take();
                if (offloadRam && mxfp4) transientGpu = uploader.Upload(*host, reusableGpu);
#endif
                if (!transientGpu) {
                    transientGpu = DiskCudaExpert(*host, gateType, canonicalGGUF, entry && entry->standardFp8);
                    if (transientGpu) {
                        transientGpu->packedCuda = ordinaryCanonical;
                        bool uploaded;
                        cache.retiredCpuBytes += UploadDiskExpert(*transientGpu, device, uploaded, std::move(reusableGpu));
                        if (!uploaded) transientGpu.reset();
                    }
                }
                if (transientGpu) {
                    gpu = transientGpu.get();
                    // Overlap the next expert's disk read with host preparation.
                    // Reuse the bounded queue; only widen GPU NVFP4 prefill.
                    if (tokens >= 128 && input.dataType == BFLOAT16 &&
                        gpu->gate->dataType == NVFP4_BLOCK_32_E8M0 &&
                        gpu->down->dataType == NVFP4_BLOCK_32_E8M0) {
                        prefetchDepth = prefetchWindow = 2;
                    }
                }
            }
#endif
            Data *activeGate = gpu ? gpu->gate.get() : host ? host->gate.get() : gate;
            Data *activeDown = gpu ? gpu->down.get() : host ? host->down.get() : down;
            // Bound activation staging as well as weight staging for large chunks.
            bool queuedResident = false;
#ifdef USE_CUDA
            queuedResident = v41Queued[expert] ||
                (expert > 0 && gpu && gpu != transientGpu.get() && residentDevices.count(gpu->device));
#endif
            for (size_t first = 0; !cpuBatched && !queuedResident && first < tasks.size(); first += 256) {
                int batch = std::min<size_t>(256, tasks.size() - first);
#if defined(USE_CUDA) && !defined(USE_ROCM)
                if (streamedPrefill) {
                    AssertInFastLLM(gpu != nullptr, "Disk prefill GPU expert is missing.\n");
                    streamedPrefill->Run(*gpu, streamedPrefill->offsets[expert] + first, batch,
                        expert == 0, limit, quantShared);
                    continue;
                }
#endif
                Data x(input.dataType, {batch, hidden}), y(v4 ? input.dataType : DataType::FLOAT32, {batch, hidden});
                Data ids(DataType::INT32PARAM, {batch, 1}), scales(DataType::FLOAT32, {batch, 1});
                x.Allocate(false); ids.Allocate(false); scales.Allocate(false);
                size_t rowBytes = GetDataBytes(input.dataType, 1, hidden);
                for (int row = 0; row < batch; ++row) {
                    memcpy(x.cpuData + row * rowBytes, input.cpuData + tasks[first + row].token * rowBytes, rowBytes);
                    ((int32_t*)ids.cpuData)[row] = 0;
                    ((float*)scales.cpuData)[row] = tasks[first + row].score;
                }
                std::vector<Data*> table{nullptr, nullptr, activeGate, activeDown};
                std::vector<Data*> biases(4, nullptr);
                // Represent the shared expert as shared, preserving its input
                // quantization exception and route-weight placement.
                if (expert == 0) {
                    table[0] = activeGate; table[1] = activeDown;
                    ids.Resize({batch, 0}); scales.Resize({batch, 0});
                }
                Data a, b, c;
#ifdef USE_CUDA
                if (gpu) {
                    y.dataType = input.dataType;
                    y.UpdateUnitSize();
                    FastllmCudaSetDevice(gpu->device);
                    x.ToDevice(DataDevice::CUDA, std::vector<int>{gpu->device}, true);
#ifndef USE_ROCM
                    FastllmCudaDiskMxfp4Scope marlinScope(activeGate, activeDown);
                    if (input.dataType != DataType::BFLOAT16) {
                        FastllmCudaSetDiskMxfp4MarlinLayout(*activeGate, false);
                        FastllmCudaSetDiskMxfp4MarlinLayout(*activeDown, false);
                    }
#endif
                    if (ordinaryCanonical) {
                        RunDiskOrdinaryGGUFExpert(x, y, scales, *gpu);
                    } else if (v41Canonical) {
                        RunDiskV41GGUFExpert(x, y, scales, *gpu, limit);
                    } else if (canonicalGGUF) {
                        RunDiskGlmGGUFExpert(x, y, scales, *gpu, limit);
                    } else {
                        y.ToDevice(DataDevice::CUDA, {gpu->device}, false);
                        DoCudaMergeMOEFromCPU(x, y, ids, scales, a, b, c, table.data(), biases.data(),
                            sharedScale, true, {expert == 0 ? 0 : 1}, true, gateType,
                            v4, limit, quantBlock, quantShared);
                        y.ToDevice(DataDevice::CPU);
                    }
                } else
#endif
                {
#ifdef USE_CUDA
                    const auto cpuStarted = ordinaryCanonical && tokens == 1 ?
                        std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (canonicalGGUF && !v41Canonical && !ordinaryCanonical) {
                        RunDiskGlmGGUFCpuExpert(x, y, *activeGate, *activeDown, scales, limit);
                    } else
#endif
                    if (v4 && quantBlock == 32 && gateType == MoeGateSwiglu &&
                        DiskV41CpuExpert(*activeGate, *activeDown)) {
                        y.dataType = DataType::FLOAT32;
                        y.UpdateUnitSize();
                        RunDiskV41GgmlExpert(x, y, *activeGate, *activeDown, scales, limit,
                            expert == 0, quantShared);
                    } else {
                        DataDict cpuDatas = {{"input", &x}, {"output", &y}, {"index", &ids}, {"score", &scales},
                            {"weights", (Data*)table.data()}, {"biass", (Data*)biases.data()},
                            {"w1", &a}, {"w2", &b}, {"w3", &c}};
                        Data promoted;
                        if (x.dataType == DataType::FLOAT16 &&
                            (activeGate->dataType == DataType::BFLOAT16 || activeGate->dataType == DataType::NVFP4 ||
                             activeGate->dataType == DataType::FP8_E4M3)) {
                            ConvertInputToFloat32(x, promoted);
                            cpuDatas["input"] = &promoted;
                        }
                        CpuMergeMOE::Run("MergeMOE", cpuDatas, floatParams, params);
                    }
#ifdef USE_CUDA
                    if (ordinaryCanonical && tokens == 1) {
                        const uint64_t bytes = gate->GetBytes() + down->GetBytes();
                        const double us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - cpuStarted).count();
                        if (bytes) cache.canonicalCpuUsPerByte.Observe(us / bytes);
                    }
#endif
                }
                for (int row = 0; row < batch; ++row) {
                    float *dst = routeOutput(tasks[first + row]);
                    for (int col = 0; col < hidden; ++col)
                        dst[col] += ReadDiskFloatValue(y.cpuData, y.dataType, (size_t)row * hidden + col);
                }
            }
            bool retainCpu = true;
#ifdef USE_CUDA
            auto preparePromotion = [&]() -> std::unique_ptr<DiskCachedExpert> {
                if (transientGpu) return std::move(transientGpu);
                if (canonicalGGUF) {
                    // Own the source until the upload finishes. A GPU eviction
                    // may demote another expert and reclaim an unrelated RAM
                    // entry, so a borrowed CPU pointer would be unsafe here.
                    auto promotion = loaded ? std::move(loaded) : cache.TakeCpu(*entry);
                    promotion->packedCuda = ordinaryCanonical;
                    return promotion;
                }
                return DiskCudaExpert(*host, gateType, canonicalGGUF, entry && entry->standardFp8);
            };
            // Limit transfer churn to the hottest eligible expert per invocation.
            // A promoted expert no longer needs to occupy the RAM tier too.
            if (expert == cudaCandidate && tokens == 1 && nativeOrdinaryGGUF) {
                const uint64_t bytes = gate->GetBytes() + down->GetBytes();
                uint64_t budget = GetMoeCudaCacheBytes();
                if (!DiskCudaRecordAvailable(bytes, device, cache.clock))
                    budget = std::min<uint64_t>(budget, cache.cudaBytes[device] + bytes - 1);
                // Apply the same physical-fragmentation replacement cost and
                // hysteresis used by UploadDiskExpert, before TakeCpu/Defer.
                // A rejected attempt keeps RAM storage and heap position intact.
                if (!cache.CanonicalReplacementPays(*entry, device, bytes, budget) ||
                    !cache.MakeRoom(entry, device, bytes, budget, nullptr, false))
                    cudaCandidate = -1;
            } else if (expert == cudaCandidate && tokens == 1 && nativeV41GGUF &&
                cache.entries.at(weights[2]).canonicalDecodeSteps >= 32 &&
                !cache.CanonicalReplacementPays(*entry, device, gate->GetBytes() + down->GetBytes()))
                cudaCandidate = -1;
            if (expert == cudaCandidate) {
#ifndef USE_ROCM
                // An admitted record can evict a previous GPU hit. Complete
                // its users before the cache is allowed to release storage.
                if (streamedPrefill) FastllmCudaSyncCurrentThreadStream();
#endif
                uint64_t bytes = transientGpu ? transientGpu->Bytes() : DiskCudaExpertBytes(*host);
                if ((resident || v41Resident) && bytes && bytes <= GetMoeCudaCacheBytes()) {
                    // Retain only the one candidate's upload buffer. Borrowed
                    // resident weights cannot be evicted while kernels run.
                    // Probe admission first: packing rejected candidates costs
                    // much more than the metadata decision itself.
                    const int target = transientGpu ? transientGpu->device : promotionDevice(bytes);
                    if (cache.MakeRoom(entry, target, bytes, GetMoeCudaCacheBytes(), nullptr, false)) {
#ifndef USE_ROCM
                        if (!transientGpu && gateType == MoeGateSwiglu &&
                            DiskCudaWeightType(*host->gate) == NVFP4_BLOCK_32_E8M0 &&
                            DiskCudaWeightType(*host->down) == NVFP4_BLOCK_32_E8M0) {
                            auto &upload = cache.uploads[target];
                            if (!upload) upload = std::make_shared<DiskMxfp4Upload>(target);
                            // Copy canonical bytes now, while resident GPU work
                            // and subsequent CPU experts can still run. Reuse a
                            // victim record only after all its users finish.
                            if (upload->Prepare(*host)) deferredUpload = upload.get();
                        }
                        if (!deferredUpload)
#endif
                        deferredPromotion = preparePromotion();
                        deferredEntry = entry;
                        // The packed promotion owns its staging. Admitting a
                        // temporary RAM copy would evict another CPU expert,
                        // only to discard this copy immediately after Gather.
                        retainCpu = false;
                    }
                } else if (bytes) {
                    int target = transientGpu ? transientGpu->device : promotionDevice(bytes);
                    std::unique_ptr<DiskCachedExpert> recycled;
                    // A concurrent budget setter waits for this cache lock to
                    // trim. Use one snapshot for the probe and its application.
                    const uint64_t budget = GetMoeCudaCacheBytes();
                    if (cache.MakeRoom(entry, target, bytes, budget, nullptr, false)) {
                        auto promotion = preparePromotion();
                        AssertInFastLLM(cache.MakeRoom(entry, target, bytes, budget,
                            promotion->device < 0 ? &recycled : nullptr), "Disk GPU admission changed under cache lock.\n");
                        bool uploaded = promotion->device >= 0;
                        if (!uploaded)
                            cache.retiredCpuBytes += UploadDiskExpert(*promotion, target, uploaded, std::move(recycled), entry);
                        cache.FinishPromotion(*entry, promotion, target, uploaded);
                    }
                }
            }
#endif
            if (retainCpu && entry && loaded && !cudaHit(*entry) &&
                cache.MakeRoom(entry, -1, loaded->Bytes(), GetMoeCpuCacheBytes())) {
                cache.AdmitCpu(*entry, std::move(loaded));
            }
            if (loaded) {
                const uint64_t bytes = loaded->Bytes();
                cache.retiredCpuBytes += bytes - loaded->RecycleCpuStorage();
            }
#ifdef USE_CUDA
            if (transientGpu) {
#ifndef USE_ROCM
                if (streamedPrefill) streamedRecords.Retain(std::move(transientGpu));
                else
#endif
                reusableGpu = std::move(transientGpu);
            }
#endif
        }
#ifdef USE_CUDA
#ifndef USE_ROCM
        if (streamedPrefill) streamedPrefill->Gather(sum);
#endif
        if (v41Resident) v41Resident->Gather();
        if (resident) {
            resident->Gather();
            for (auto &batch : assistResidents) {
                batch->Gather();
                for (size_t r = 0; r < batch->hostSlots.size(); ++r) if (batch->hostSlots[r] >= 0)
                    memcpy(resident->perRoute.data() + r * hidden,
                        batch->perRoute.data() + r * hidden, hidden * sizeof(float));
            }
        }
        if (routeResults) {
            // Preserve expert-ID order, duplicate routes and each expert's
            // BF16 rounding boundary; the shared expert is accumulated last.
            for (int order = 1; order <= count + 1; ++order) for (const auto &task : routes[order % (count + 1)]) {
                const float *src = routeOutput(task);
                float *dst = sum.data() + size_t(task.token) * hidden;
                for (int col = 0; col < hidden; ++col) dst[col] += src[col];
            }
        }
        uint64_t promotionBytes = deferredPromotion ? deferredPromotion->Bytes() : 0;
        if (deferredPromotion && deferredPromotion->device < 0 &&
            deferredPromotion->gate->dataType == DATA_GGUF_FORMAT)
            promotionBytes = deferredPromotion->gate->GetBytes() + deferredPromotion->down->GetBytes();
        int promotionTarget = deferredPromotion ? deferredPromotion->device : -1;
#ifndef USE_ROCM
        if (deferredUpload) {
            promotionBytes = deferredUpload->Bytes();
            promotionTarget = deferredUpload->Device();
        }
#endif
        if (promotionBytes) {
            const int target = promotionTarget < 0 ? promotionDevice(promotionBytes) : promotionTarget;
            const uint64_t hostBytes = deferredPromotion ? deferredPromotion->Bytes() : 0;
            const uint64_t cpuBudget = cache.CpuBudget(GetMoeCpuCacheBytes());
            if (deferredPromotion && deferredPromotion->device < 0 &&
                deferredPromotion->gate->dataType == DATA_GGUF_FORMAT &&
                hostBytes <= cpuBudget && cache.cpuBytes <= cpuBudget - hostBytes) {
                // Resident readers have been gathered. Cache maintenance can
                // overlap the next layer's attention without invalidating any
                // borrowed weights. The next cache operation, trim or unload
                // drains this single bounded job before observing its entries.
                cache.Defer([&cache, entry = deferredEntry, target, promotionBytes,
                             promotion = std::move(deferredPromotion)]() mutable {
                    struct DeviceGuard {
                        int previous = FastllmCudaGetDevice();
                        ~DeviceGuard() { FastllmCudaSetDevice(previous); }
                    } deviceGuard;
                    FastllmCudaSetDevice(target);
                    std::unique_ptr<DiskCachedExpert> recycled;
                    if (cache.MakeRoom(entry, target, promotionBytes, GetMoeCudaCacheBytes(), &recycled)) {
                        bool uploaded;
                        cache.retiredCpuBytes += UploadDiskExpert(*promotion, target, uploaded, std::move(recycled), entry);
                        // The next caller may use a different per-thread stream.
                        FastllmCudaSyncCurrentThreadStream();
                        AssertInFastLLM(!FastllmCudaGetThreadError(), "Disk GGUF cache transfer failed.\n");
                        cache.FinishPromotion(*entry, promotion, target, uploaded);
                    }
                    if (promotion) {
                        const uint64_t bytes = promotion->Bytes();
                        cache.retiredCpuBytes += bytes - promotion->RecycleCpuStorage();
                        promotion.reset();
                    }
                    cache.ReclaimCpu();
                }, hostBytes);
            } else {
                std::unique_ptr<DiskCachedExpert> recycled;
                if (cache.MakeRoom(deferredEntry, target, promotionBytes, GetMoeCudaCacheBytes(),
                                   deferredPromotion && deferredPromotion->device >= 0 ? nullptr : &recycled)) {
#ifndef USE_ROCM
                    if (deferredUpload) {
                        deferredPromotion = deferredUpload->Finish(recycled);
                        // Another request may use a different CUDA stream after
                        // the cache lock is released. Publish only ready weights.
                        deferredUpload->Wait();
                    }
#endif
                    bool uploaded = deferredPromotion->device >= 0;
                    if (!uploaded)
                        cache.retiredCpuBytes += UploadDiskExpert(*deferredPromotion, target, uploaded, std::move(recycled), deferredEntry);
                    cache.FinishPromotion(*deferredEntry, deferredPromotion, target, uploaded);
                }
            }
        }
#endif
        if (!cache.maintenance.valid() && cache.NeedsReclaimCpu())
            cache.Defer([&cache] { cache.ReclaimCpu(); });
        output.Allocate(false);
        for (size_t i = 0; i < sum.size(); ++i) {
            float value = v4 && output.dataType == DataType::BFLOAT16 ?
                RoundFloat32ToBFloat16RNE(sum[i]) : sum[i];
            WriteDiskFloatValue(output.cpuData, output.dataType, i, value);
        }
        return true;
    }

    void DiskMergeMOE::Run(const std::string &opType, const DataDict &datas,
                           const FloatDict &floatParams, const IntDict &intParams) {
#ifdef USE_CUDA
        const Data &source = *datas.at("input");
        if (!source.cpuData && source.cudaData && source.Count(0) > 0) {
            // Borrowed CUDA views have no allocation capacity. Executor's
            // ToDevice(CPU) changes their placement but cannot materialize a
            // host buffer. Disk experts need real host rows for CPU misses.
            Data host(source.dataType, source.dims);
            host.Allocate(false);
            const int previousDevice = FastllmCudaGetDevice();
            struct RestoreInputDevice {
                int device;
                ~RestoreInputDevice() { FastllmCudaSetDevice(device); }
            } restore{previousDevice};
            const int sourceDevice = GetPointerDeviceId(source.cudaData);
            if (sourceDevice >= 0) FastllmCudaSetDevice(sourceDevice);
            FastllmCudaCopyFromDeviceToHost(host.cpuData, source.cudaData, source.GetBytes());
            // Keep the GPU view for cache device selection; its owner outlives
            // this call. Only the host mirror is owned by this temporary.
            host.cudaData = source.cudaData;
            host.cudaDataBorrowed = true;
            host.dataDeviceIds = source.dataDeviceIds;
            DataDict mirrored = datas;
            mirrored["input"] = &host;
            Run(opType, mirrored, floatParams, intParams);
            return;
        }
#endif
        if (RunDiskCompact(datas, floatParams, intParams)) return;
        bool glmGGUF = false;
#ifdef USE_CUDA
        if (intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode") &&
            (!intParams.count("activationQuantBlock") || intParams.at("activationQuantBlock") == 128) &&
            intParams.at("weights___batch") >= 4) {
            auto weights = reinterpret_cast<Data **>(datas.at("weights"));
            glmGGUF = weights[2] && weights[3] && DiskGlmGGUFPair(*weights[2], *weights[3]);
        }
#endif
        if (glmGGUF || GetMoeCpuCacheBytes() || GetMoeCudaCacheBytes() ||
            (intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode") &&
             intParams.count("activationQuantBlock") && intParams.at("activationQuantBlock") == 32)) {
            RunCached(datas, floatParams, intParams);
            return;
        }
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &index = *(datas.find("index")->second);
        Data &score = *(datas.find("score")->second);
        Data &w1 = *(datas.find("w1")->second);
        Data &w2 = *(datas.find("w2")->second);
        Data &w3 = *(datas.find("w3")->second);
        Data **weights = (Data**)datas.find("weights")->second;
        Data **biass = (Data**)datas.find("biass")->second;
        float sharedScale = floatParams.find("sharedScale") != floatParams.end() ?
            floatParams.find("sharedScale")->second : 1.0f;
        MoeGateType gateType = intParams.find("gateType") != intParams.end() ?
            (MoeGateType)intParams.find("gateType")->second : MoeGateSwiglu;
        int topk = index.dims[1];
        int weightsBatch = intParams.find("weights___batch") != intParams.end() ?
            intParams.find("weights___batch")->second : (topk + 1) * 2;

        std::set<int> selectedExperts;
        int32_t *indexData = (int32_t*)index.cpuData;
        int routedExpertCount = std::max(0, weightsBatch / 2 - 1);
        for (int i = 0; i < index.dims[0] * topk; i++) {
            int expertIdx = routedExpertCount <= 0 ? 0 : std::max(0, std::min(indexData[i], routedExpertCount - 1));
            selectedExperts.insert(expertIdx + 1);
        }
        if (weights[0] != nullptr) {
            selectedExperts.insert(0);
        }

        std::vector<Data*> tempWeights(weightsBatch, nullptr);
        std::vector<Data*> ownedWeights;
        for (int i = 0; i < weightsBatch; i++) {
            tempWeights[i] = weights[i];
        }
        std::vector<int> loadIndices;
        for (int expert : selectedExperts) {
            int gate = expert * 2;
            int down = gate + 1;
            if (gate >= weightsBatch || down >= weightsBatch || weights[gate] == nullptr || weights[down] == nullptr) {
                continue;
            }
            if (weights[gate]->isDiskWeight) {
                loadIndices.push_back(gate);
            }
            if (weights[down]->isDiskWeight) {
                loadIndices.push_back(down);
            }
        }
        if (loadIndices.size() > 0) {
            LoadDiskWeightsInParallel(weights, tempWeights, loadIndices);
            for (int index : loadIndices) {
                ownedWeights.push_back(tempWeights[index]);
            }
        }
        auto releaseOwnedWeights = [&]() {
            std::set<Data*> releasedWeights;
            for (auto *weight : ownedWeights) {
                if (releasedWeights.insert(weight).second) {
#ifdef USE_CUDA
                    ReleaseDiskTempWeightCudaExtras(weight);
#endif
                    delete weight;
                }
            }
        };
        for (int i = 0; i < weightsBatch; i++) {
            if (tempWeights[i] != nullptr && tempWeights[i]->isDiskWeight) {
                tempWeights[i] = nullptr;
            }
        }
        if (tempWeights[2] == nullptr) {
            for (int expert : selectedExperts) {
                if (expert == 0) {
                    continue;
                }
                int gate = expert * 2;
                if (gate < weightsBatch && tempWeights[gate] != nullptr) {
                    // CpuMergeMOE uses weights[2] only as the representative dtype/shape
                    // when expert 0 is not selected. Avoid loading expert 0 just for that.
                    tempWeights[2] = tempWeights[gate];
                    break;
                }
            }
        }
        if (tempWeights[2] == nullptr) {
            ErrorInFastLLM("Disk MoE failed to load representative expert weight.\n");
        }

#ifdef USE_CUDA
        if (CanUseCudaDiskMoe(input, tempWeights.data(), weightsBatch, loadIndices, selectedExperts, gateType)) {
            PrepareDiskWeightsForCuda(loadIndices, tempWeights, gateType);
            std::unordered_set<int> cudaExperts(selectedExperts.begin(), selectedExperts.end());
            DoCudaMergeMOEFromCPU(input, output, index, score, w1, w2, w3,
                                  tempWeights.data(), biass, sharedScale,
                                  true, cudaExperts, true, gateType,
                                  intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode"),
                                  floatParams.count("swigluLimit") ? floatParams.at("swigluLimit") : 0.0f,
                                  intParams.count("activationQuantBlock") ? intParams.at("activationQuantBlock") : 128,
                                  intParams.count("quantizeSharedExpert") && intParams.at("quantizeSharedExpert"));
            releaseOwnedWeights();
            return;
        }
#endif

        DataDict diskDatas = datas;
        diskDatas["weights"] = (Data*)tempWeights.data();
        Data promotedInput, promotedOutput;
        DataType originalOutputType = output.dataType;
        bool promoteInput = tempWeights[2] != nullptr &&
                            (tempWeights[2]->dataType == DataType::BFLOAT16 ||
                             tempWeights[2]->dataType == DataType::FP8_E4M3 ||
                             tempWeights[2]->dataType == DataType::NVFP4) &&
                            input.dataType == DataType::FLOAT16;
        if (promoteInput) {
            ConvertInputToFloat32(input, promotedInput);
            promotedOutput.dataType = DataType::FLOAT32;
            promotedOutput.Resize(output.dims);
            diskDatas["input"] = &promotedInput;
            diskDatas["output"] = &promotedOutput;
        }
        Data sharedExpertOut;
        bool hasSharedExpertOut = false;
        if (tempWeights[0] != nullptr && tempWeights[1] != nullptr &&
            !(intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode"))) {
            Data sharedGateOut, sharedSwigluOut;
            Data &mergeInput = promoteInput ? promotedInput : input;
            LinearSwigluBlock(&mergeInput, tempWeights[0], GetEmptyData(), &sharedGateOut, &sharedSwigluOut);
            Linear(sharedSwigluOut, *tempWeights[1], *GetEmptyData(), sharedExpertOut);
            tempWeights[0] = tempWeights[1] = nullptr;
            hasSharedExpertOut = true;
        }
        CpuMergeMOE::Run(opType, diskDatas, floatParams, intParams);
        if (hasSharedExpertOut) {
            Data &mergeOutput = promoteInput ? promotedOutput : output;
            AddTo(mergeOutput, sharedExpertOut, sharedScale);
        }
        if (promoteInput) {
            ConvertFloat32ToOutput(promotedOutput, output, originalOutputType);
        }

        releaseOwnedWeights();
    }
}

#include "disk-moe-v41-graph.inc"
