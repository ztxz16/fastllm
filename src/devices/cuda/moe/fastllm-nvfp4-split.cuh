#pragma once
#include "devices/cuda/fastllm-nvfp4-split-policy.h"
#include "utils/host_moe_rows.h"

// Included by fastllm-moe-cache.cu. A single device cache serializes the
// captured layers. Replays share one CPU mailbox and one GPU scratch area.
namespace {
struct NVFP4SplitRules {
    int cpuByMiss[kMaxTopK + 1][kMaxTopK + 1];
    int probeCpu, admitCold;
};

struct NVFP4SplitBox {
    alignas(64) unsigned published;
    alignas(64) unsigned ready;
    int table, count;
    int ids[kMaxTopK], routes[kMaxTopK], homes[kMaxTopK];
    alignas(64) NVFP4SplitRules rules;
};

// The scratch rows immediately following this header are accessed as float4.
struct alignas(16) NVFP4SplitStep {
    unsigned long long start;
    int32_t gpuIds[kMaxTopK];
    unsigned cpuMask;
    int misses, admitCold;
};

struct NVFP4SplitSample {
    unsigned long long ns, gpuNs;
    int misses, cpu, waited;
};

using NVFP4Reuse = fastllm::NVFP4Reuse;
struct NVFP4Admission {
    static constexpr bool selective = true;
    const NVFP4Reuse *history;
    int layers;
    NVFP4SplitStep *plan;

    __device__ unsigned long long Rank(int key, unsigned long long age, unsigned long long tick) const {
        if (key < 0) return 0;
        const auto value = NVFP4Reuse::Score(history[key].Recent(NVFP4Reuse::Sweep(tick, layers)));
        return (static_cast<unsigned long long>(value) << 56) | (age & ((1ull << 56) - 1));
    }
    __device__ bool Keep(int key, int victim, unsigned long long tick) const {
        if (victim < 0) return true;
        const auto now = NVFP4Reuse::Sweep(tick, layers);
        const auto prior = history[victim].Recent(now);
        // When even a single CPU miss is slower than refilling the GPU,
        // don't repeatedly stage the same key while untouched slots exist.
        if (!prior && plan && plan->admitCold) return true;
        return NVFP4Reuse::Admit(history[key].Recent(now), prior);
    }
    __device__ void Bypass() const {}
};

__device__ __forceinline__ unsigned long long NVFP4SplitClock() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

// The first warp resolves all routes together. When every GPU route already
// has a slot we can commit its age here, without running a second lookup.
// Invalid/duplicate requests and real refills use the ordinary block LRU.
template<class T, int Threads>
__global__ void PlanNVFP4Split(NVFP4SplitBox *box, NVFP4SplitStep *step,
        NVFP4SplitRules *rules, const T *input, float *hostInput,
        const int32_t *ids, const float *scores, fastllm::cuda::ExpertCacheView cache,
        int table, int experts, int topk, int hidden, NVFP4Reuse *history,
        int layers, const int32_t *homes, int *candidates, int32_t *routeSlots,
        int32_t *missExperts, int32_t *missSlots, int32_t *missCount) {
    static_assert(kMaxTopK <= 32, "routing mask fits in one warp");
    cache.RefreshSpan();
    __shared__ int count, needLRU, routes[kMaxTopK], hostSlots[kMaxTopK];
    __shared__ NVFP4Reuse::Mask recent[kMaxTopK];
    __shared__ unsigned cpuMask;
    const int r = threadIdx.x, base = table * experts;
    int e = -1, slot = -1;
    unsigned long long tick = 0;
    if (r < 32) {
        if (!r) step->start = NVFP4SplitClock();
        tick = *cache.step + 1;
        const bool active = r < topk;
        const uint32_t epoch = history ? NVFP4Reuse::Sweep(tick, layers) : 0;
        if (active) {
            e = ids[r];
            routes[r] = e;
        }
        const bool ok = active && e >= 0 && e < experts;
        if (ok) {
            const int key = base + e;
            slot = cache.keyToSlot[key];
            // Resolve host locations in parallel with the two-way cache
            // lookup. A split should not serialize a PCIe publication on
            // one additional device-memory read per CPU expert.
            if (homes) hostSlots[r] = homes[key];
            if (slot < cache.slotBegin || slot >= cache.slotBegin + cache.slotCount ||
                cache.slotKeys[slot] != key) slot = -1;
            recent[r] = history ? history[key].Recent(epoch) : 0;
        }
        __syncwarp();
        bool bad = active && !ok;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        // All 32 lanes participate. Inactive lanes carry -1, never a valid id.
        const unsigned same = __match_any_sync(0xffffffffu, e);
        bad |= ok && same != (1u << r);
#else
        if (ok) for (int j = 0; j < r; ++j) bad |= routes[j] == e;
#endif
        const bool valid = !__any_sync(0xffffffffu, bad);
        unsigned cold = __ballot_sync(0xffffffffu, ok && slot < 0);
        const int misses = __popc(cold);
        const int reusable = __popc(__ballot_sync(0xffffffffu,
            valid && ok && slot < 0 && recent[r] != 0));
        if (valid && ok && history) history[base + e] = {epoch, recent[r] | 1u};
        if (!r) {
            step->misses = misses;
            int n = 0;
            if (valid && misses) {
                n = min(misses, rules->cpuByMiss[misses][history ? reusable : misses]);
                n = fastllm::NVFP4SplitPolicy::ApplyProbe(rules->probeCpu, misses, n);
            }
            count = n;
            unsigned selected = 0;
            if (n) {
                box->ready = 0;
                box->table = table;
                box->count = n;
                for (int i = 0; i < n; ++i) {
                    int pick = __ffs(cold) - 1;
                    // If all misses go to the CPU, only the final output indices
                    // matter. For a partial batch keep the original tie-break.
                    if (n != misses) for (int j = pick + 1; j < topk; ++j) {
                        if (!(cold & (1u << j))) continue;
                        const auto a = NVFP4Reuse::Score(recent[j]), b = NVFP4Reuse::Score(recent[pick]);
                        if (a < b || (a == b && scores[j] < scores[pick])) pick = j;
                    }
                    cold &= ~(1u << pick);
                    selected |= 1u << pick;
                    box->routes[i] = pick;
                    box->ids[i] = routes[pick];
                    if (homes) box->homes[i] = hostSlots[pick];
                }
            }
            step->cpuMask = cpuMask = selected;
            needLRU = !valid || misses != n;
            if constexpr (Threads != 0) {
                if (needLRU) step->admitCold = rules->admitCold;
                if (!needLRU) {
                    *cache.step = tick;
                    *missCount = 0;
                    if (cache.hitCount) *cache.hitCount += topk - misses;
                }
            }
        }
        __syncwarp();
        if (active) {
            // Publish in router order. Several hot CPU routes from one layer
            // can compete for the same bounded graph-tail transfer budget.
            if (candidates)
                candidates[table * topk + r] = (cpuMask & (1u << r)) && recent[r] ? base + e : -1;
            if (Threads && !needLRU) {
                routeSlots[r] = slot;
                if (slot >= 0) cache.lastUsed[slot] = tick;
            } else {
                step->gpuIds[r] = (cpuMask & (1u << r)) ? -1 : e;
            }
        }
    }
    __syncthreads();
    if (count) {
        for (int j = r; j < hidden; j += blockDim.x)
            hostInput[j] = ActivationTraits<T>::ToFloat(input[j]);
        __threadfence_system();
        __syncthreads();
        if (!r) atomicExch_system(&box->published, 1u);
    }
    if constexpr (Threads != 0) {
        if (needLRU) {
            const NVFP4Admission admission{history, layers, step};
            fastllm::cuda::expert_cache_detail::LruEnsureBlock<Threads, Threads == 128 ? 16 : 0,
                kMaxTopK, NVFP4Admission, Threads == 128 ? 0 : 512>(cache, step->gpuIds, base, experts,
                topk, routeSlots, missExperts, missSlots, missCount, admission);
        }
    }
}

template<class T, bool Vector2048 = false, bool Dependent = false>
__global__ void JoinNVFP4Split(const NVFP4SplitBox *box, const NVFP4SplitStep *step,
        const float *cpu, const float *gpu, const float *scores, T *output,
        int hidden, int topk, NVFP4SplitSample *sample) {
    const unsigned mask = step->cpuMask;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    // Two CTAs poll the mailbox for the 2048-wide top-8 case. Stage the
    // resident rows while the host is computing, but do not touch the
    // mapped results until the system acquire and the block barrier.
    [[maybe_unused]] float4 rows[8];
    [[maybe_unused]] float weights[8];
    if constexpr (Vector2048) {
        static_assert(std::is_same_v<T, float>);
#pragma unroll
        for (int r = 0; r < 8; ++r) weights[r] = scores[r];
#if !defined(USE_ROCM) && CUDART_VERSION >= 12030
        // Mask and scores precede Gate/Up. Only the GPU rows depend on Down.
        if constexpr (Dependent) fastllm::cuda_launch::DependencyWait();
#endif
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (!(mask & (1u << r))) rows[r] = reinterpret_cast<const float4 *>(gpu)[r * 512 + j];
        }
    }
    if (!threadIdx.x) {
        const auto arrival = !blockIdx.x ? NVFP4SplitClock() : 0;
        bool waited = false;
        if (mask) {
            unsigned ready;
            do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ready) : "l"(&box->ready) : "memory");
                if (!ready) {
                    waited = true;
                    __nanosleep(64);
                }
#else
                ready = *reinterpret_cast<const volatile unsigned *>(&box->ready);
                __threadfence_system();
                if (!ready) waited = true;
#endif
            } while (!ready);
        }
        if (!blockIdx.x) {
            const auto completion = NVFP4SplitClock();
            sample->misses = step->misses;
            sample->cpu = __popc(mask);
            sample->waited = waited;
            sample->gpuNs = arrival - step->start;
            sample->ns = completion - step->start;
        }
    }
    // All threads see the same mask. Only mapped reads need to wait for
    // thread zero's acquire. The GPU rows are already in registers.
    if (mask) __syncthreads();
    if constexpr (Vector2048) {
#pragma unroll
        for (int r = 0; r < 8; ++r)
            if (mask & (1u << r)) rows[r] = reinterpret_cast<const float4 *>(cpu)[r * 512 + j];
        // The original top-k order and separate product rounding are required.
        float4 sum = {};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sum.x += __fmul_rn(rows[r].x, weights[r]);
            sum.y += __fmul_rn(rows[r].y, weights[r]);
            sum.z += __fmul_rn(rows[r].z, weights[r]);
            sum.w += __fmul_rn(rows[r].w, weights[r]);
        }
        reinterpret_cast<float4 *>(output)[j] = sum;
        return;
    }
    if (j >= hidden) return;
    float sum = 0.f;
    for (int r = 0; r < topk; ++r) {
        const float *src = mask & (1u << r) ? cpu : gpu;
        sum += __fmul_rn(src[r * hidden + j], scores[r]);
    }
    output[j] = ActivationTraits<T>::FromFloat(sum);
}

// Only the graph tail can touch the cache here. All CPU readers have
// joined, and the next forward pass waits for both graph branches.
// Candidate storage is bounded by the number of routes in one sweep.
constexpr int kNVFP4Promotions = 4;
constexpr int kNVFP4PromotionThreads = 512;
template<int Capacity>
__global__ void PlanNVFP4Promotions(int *candidates, int layers, int topk, const NVFP4Reuse *history,
        fastllm::cuda::ExpertCacheView cache, ExchangeView view, int *keys, int *slots,
        int *count) {
    using namespace fastllm::cuda::expert_cache_detail;
    __shared__ Candidate warps[kNVFP4PromotionThreads / 32];
    const auto tick = *cache.step;
    const auto epoch = NVFP4Reuse::Sweep(tick, layers);
    const NVFP4Admission admission{history, layers, nullptr};
    Candidate donors[Capacity];
#pragma unroll
    for (int i = 0; i < Capacity; ++i) donors[i] = {ULLONG_MAX, INT_MAX};
    int n = 0;
    // Valid routes are unique within a table. After a winner is removed,
    // only its thread can need another lookup (none for <= 512 routes).
    const int routes = layers * topk;
    Candidate in{ULLONG_MAX, INT_MAX};
    bool refresh = true;
    int limit = Capacity;
    for (int round = 0; round < limit; ++round) {
        if (refresh) {
            for (int r = threadIdx.x; r < routes; r += blockDim.x) {
                const int key = candidates[r];
                if (key < 0 || cache.keyToSlot[key] >= 0 || view.homes[key] < 0) continue;
                const auto recent = history[key].Recent(epoch);
                if (recent > 1)
                    in = Earlier(in, Candidate{ULLONG_MAX - NVFP4Reuse::Score(recent), r});
            }
        }
        if constexpr (Capacity > kNVFP4Promotions) {
            // Once recurring CPU routes fall below one per layer, keep the
            // smaller transfer budget so copies stay hidden behind the head.
            if (!round && __syncthreads_count(in.slot != INT_MAX) < layers) limit = kNVFP4Promotions;
        }
        const auto pick = BlockMin<kNVFP4PromotionThreads>(in, warps);
        if (pick.slot == INT_MAX) break;
        const int key = candidates[pick.slot];
        __syncthreads();
        refresh = in.slot == pick.slot && routes > kNVFP4PromotionThreads;
        if (in.slot == pick.slot) in = {ULLONG_MAX, INT_MAX};
        // Only the selected slot changes rank during this pass. The global
        // best slots must be among the best of each thread's stripe.
        if (!round) {
            int zeros = 0;
            for (int base = 0; base < view.exclusive; base += blockDim.x) {
                const int s = base + threadIdx.x;
                Candidate next{ULLONG_MAX, INT_MAX};
                if (s < view.exclusive) {
                    const auto age = cache.lastUsed[s];
                    const int victim = cache.slotKeys[s];
                    if ((!age || tick - age >= (unsigned)layers) && victim >= 0 && view.owners[s] == victim)
                        next = {admission.Rank(victim, age, tick), s};
                }
                const bool zero = next.age == 0;
#pragma unroll
                for (int i = 0; i < Capacity; ++i) {
                    if (next.age < donors[i].age || (next.age == donors[i].age && next.slot < donors[i].slot)) {
                        const auto tmp = donors[i];
                        donors[i] = next;
                        next = tmp;
                    }
                }
                // Zero is the minimum rank and later tiles lose all ties.
                zeros += __syncthreads_count(zero);
                if (zeros >= limit) break;
            }
        }
        const int slot = BlockMin<kNVFP4PromotionThreads>(donors[0], warps).slot;
        if (slot == INT_MAX) break;
        const int old = cache.slotKeys[slot];
        const bool keep = admission.Keep(key, old, tick);
        __syncthreads();
        if (!keep) break;
        if (!threadIdx.x) {
            cache.keyToSlot[old] = -1;
            cache.keyToSlot[key] = slot;
            if (cache.hostKeyToSlot) {
                cache.hostKeyToSlot[old] = -1;
                cache.hostKeyToSlot[key] = slot;
            }
            cache.slotKeys[slot] = key;
            cache.lastUsed[slot] = tick;
            keys[n] = key;
            slots[n] = slot;
        }
        if (donors[0].slot == slot) {
#pragma unroll
            for (int i = 1; i < Capacity; ++i) donors[i - 1] = donors[i];
            donors[Capacity - 1] = {ULLONG_MAX, INT_MAX};
        }
        ++n;
        __syncthreads();
    }
    for (int r = threadIdx.x; r < routes; r += blockDim.x) candidates[r] = -1;
    if (!threadIdx.x) *count = n;
}

struct NVFP4Split {
    OffloadGroup &group;
    DeviceCache &ownerCache;
    fastllm::DataType type;
    int topk, threads, hidden, inter;
    fastllm::cuda::MappedHostBuffer storage;
    NVFP4SplitBox *host = nullptr, *mapped = nullptr;
    NVFP4SplitSample *samples = nullptr, *mappedSamples = nullptr;
    NVFP4SplitStep *step = nullptr;
    NVFP4SplitRules *deviceRules = nullptr;
    NVFP4Reuse *history = nullptr;
    NVFP4Reuse *privateHistory = nullptr;
    int *candidates = nullptr;
    cudaStream_t promotionStream = nullptr;
    cudaEvent_t readersDone = nullptr, promotionsDone = nullptr;
    bool background = false;
    float *input = nullptr, *output = nullptr, *mappedInput = nullptr, *mappedOutput = nullptr;
    float *perExpert = nullptr;
    std::vector<float> intermediate;
    std::atomic<bool> stopping{false}, invalid{false};
    std::thread worker;
    using RowQueue = fastllm::HostMoeRows<kMaxTopK>;
    RowQueue rows;
    RowQueue::Helpers helpers;
    const ExchangeCpuWork *prefillWork = nullptr;
    fastllm::NVFP4SplitPolicy policy;
    std::unique_ptr<std::atomic<uint64_t>[]> workNs;
    std::mutex wakeMutex;
    std::condition_variable wake;
    bool replay = false;

    // Scale host bandwidth for wider records. The compact NVFP4 engine
    // already saturates its small decode projections with eight workers.
    static int DecodeWorkers(const OffloadGroup &g) {
        int desired = 8;
        if (g.exchange && g.layout.weightType != fastllm::NVFP4_BLOCK_16_E4M3) {
            const auto bytes = g.layout.gateBytes + g.layout.downBytes;
            // FP8 expands and scales every K block on the host. Size the
            // team for short decode jobs, bounded by the caller's CPU budget.
            const bool fp8 = g.layout.weightType == fastllm::FP8_E4M3;
            const size_t bytesPerWorker = fp8 ? 64u<<10 :
                g.layout.weightType == fastllm::DATA_GGUF_FORMAT ? 128u<<10 : 256u<<10;
            desired = int(std::clamp<size_t>((bytes + bytesPerWorker-1) / bytesPerWorker, 8, fp8 ? 48 : 32));
        }
        return std::max(1, std::min(desired, fastllm::GetThreads()));
    }

    NVFP4Split(OffloadGroup &g, DeviceCache &c, int routes, fastllm::DataType activation)
        : group(g), ownerCache(c), type(activation), topk(routes),
          threads(DecodeWorkers(g)),
          hidden(g.layout.hidden), inter(g.layout.inter) {}

    ~NVFP4Split() {
        stopping.store(true, std::memory_order_release);
        wake.notify_one();
        if (worker.joinable()) worker.join();
        helpers.Stop();
        if (promotionStream) cudaStreamDestroy(promotionStream);
        if (readersDone) cudaEventDestroy(readersDone);
        if (promotionsDone) cudaEventDestroy(promotionsDone);
        if (candidates) cudaFree(candidates);
        if (step) cudaFree(step);
        if (privateHistory) cudaFree(privateHistory);
    }

    bool UpdateCounts(bool force = false) {
        NVFP4SplitRules next{};
        next.probeCpu = policy.probeCpu;
        next.admitCold = policy.transferUs > 0 && policy.cpuUs >= policy.baseUs + policy.transferUs;
        for (int m = 1; m <= topk; ++m)
            for (int hot = 0; hot <= m; ++hot)
                next.cpuByMiss[m][hot] = policy.CpuCount(m, threads, hot, background);
        if (!force && !std::memcmp(&next, &host->rules, sizeof(next))) return true;
        host->rules = next;
        // Finish synchronizes the preceding replay. Order the infrequent
        // updates before the next replay on the same per-thread stream.
        return cudaMemcpyAsync(deviceRules, &host->rules, sizeof(next), cudaMemcpyHostToDevice,
                               cudaStreamPerThread) == cudaSuccess;
    }

    bool Init() {
        const size_t sampleOffset = sizeof(NVFP4SplitBox);
        const size_t inputOffset = AlignUp(sampleOffset + group.tableKeys.size() * sizeof(NVFP4SplitSample), 64);
        const size_t bytes = inputOffset + sizeof(float) * size_t(hidden) * (1 + topk);
        if (storage.Allocate(bytes) != cudaSuccess || !storage.Device()) return false;
        auto *h = static_cast<uint8_t *>(storage.Host()), *d = static_cast<uint8_t *>(storage.Device());
        std::memset(h, 0, bytes);
        host = new (h) NVFP4SplitBox{};
        workNs.reset(new std::atomic<uint64_t>[group.tableKeys.size()]);
        for (size_t i = 0; i < group.tableKeys.size(); ++i) workNs[i].store(0, std::memory_order_relaxed);
        mapped = reinterpret_cast<NVFP4SplitBox *>(d);
        samples = reinterpret_cast<NVFP4SplitSample *>(h + sampleOffset);
        mappedSamples = reinterpret_cast<NVFP4SplitSample *>(d + sampleOffset);
        input = reinterpret_cast<float *>(h + inputOffset);
        mappedInput = reinterpret_cast<float *>(d + inputOffset);
        output = input + hidden;
        mappedOutput = mappedInput + hidden;
        if (cudaMalloc(&step, sizeof(*step) + sizeof(float) * size_t(topk) * hidden +
                       sizeof(NVFP4SplitRules)) != cudaSuccess) return false;
        perExpert = reinterpret_cast<float *>(step + 1);
        deviceRules = reinterpret_cast<NVFP4SplitRules *>(perExpert + size_t(topk) * hidden);
        if (!UpdateCounts(true)) return false;
        // Scratch consumes existing slots, never a second set of expert
        // matrices. Fall back to ordinary LRU if metadata is unavailable.
        if (group.exchange && group.exchange->history) {
            history = group.exchange->history;
        } else if (ownerCache.pageableSource && ownerCache.slots >= 2 * topk) {
            const size_t bytes = size_t(group.totalRecords) * sizeof(NVFP4Reuse);
            if (cudaMalloc(&privateHistory, bytes) != cudaSuccess ||
                cudaMemsetAsync(privateHistory, 0, bytes, cudaStreamPerThread) != cudaSuccess) {
                cudaGetLastError();
                if (privateHistory) cudaFree(privateHistory);
                privateHistory = nullptr;
            }
            history = privateHistory;
        }
        if (group.exchange && history && topk >= kNVFP4Promotions) {
            const size_t bytes = group.tableKeys.size() * topk * sizeof(int);
            if (cudaStreamCreateWithFlags(&promotionStream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&readersDone, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&promotionsDone, cudaEventDisableTiming) != cudaSuccess ||
                cudaMalloc(&candidates, bytes) != cudaSuccess ||
                cudaMemsetAsync(candidates, 0xff, bytes, cudaStreamPerThread) != cudaSuccess) {
                cudaGetLastError();
                if (candidates) cudaFree(candidates);
                candidates = nullptr;
            }
        }
        intermediate.resize(size_t(topk) * inter);
        helpers.Start(threads - 1, [this](RowQueue::Batch batch) { Project(batch); });
        worker = std::thread([this] { Run(); });
        std::fprintf(stderr, "[Fastllm] %s adaptive graph split enabled: %d CPU workers, "
            "%d layers, %d routes, activation=%d.\n", FormatName(group.layout), threads, int(group.tableKeys.size()), topk, int(type));
        return true;
    }

    // Capture a fork/join alongside work independent of expert storage.
    // Reuse the demand lookup scratch after the last expert has finished.
    void OverlapCacheUpdate(const std::function<void()> &tail) {
        if (!candidates) { tail(); return; }
        auto &c = ownerCache;
        const auto &l = group.layout;
        const auto view = group.exchange->view;
        const fastllm::cuda::ExpertCacheView metadata{
            c.keyToSlot, c.slotKeys, c.lastUsed, c.step, nullptr, nullptr, c.slots, c.mappedKeyToSlot};
        auto main = cudaStreamPerThread;
        auto side = promotionStream;
        // Make the copy runnable at the fork. If the side stream first
        // scans for victims, the vocabulary projection can fill the GPU
        // before the copy is runnable, delaying it until the head drains.
        const int layers = int(group.tableKeys.size());
        auto plan = [&](auto capacity) {
            PlanNVFP4Promotions<decltype(capacity)::value><<<1, kNVFP4PromotionThreads, 0, main>>>(
                candidates, layers, topk, history, metadata, view, c.missExperts, c.missSlots, c.missCount);
        };
        if (topk >= 8 && layers * topk <= kNVFP4PromotionThreads &&
            l.weightType == fastllm::DATA_GGUF_FORMAT && l.gateGgmlType == GGML_TYPE_Q8_0 &&
            l.downGgmlType == GGML_TYPE_Q8_0)
            plan(std::integral_constant<int, 8>{});
        else
            plan(std::integral_constant<int, kNVFP4Promotions>{});
        checkCudaErrors("NVFP4 promotion plan", cudaGetLastError());
        checkCudaErrors("NVFP4 reader fence", cudaEventRecord(readersDone, main));
        checkCudaErrors("NVFP4 exchange fork", cudaStreamWaitEvent(side, readersDone, 0));
        CopyMappedNVFP4Experts<true><<<kMappedBlocks, kMappedThreads, 0, side>>>(
            c.pageableSource->compact.deviceTable, c.records, c.missExperts, c.missSlots, c.missCount,
            c.slotOffsets, l.recordStride, l.downOffset, l.scalesOffset, unsigned(l.gateBytes / 16),
            unsigned(l.downBytes / 16), view, 0, c.pageableSource->compact.blockScales,
            unsigned((l.gateScaleBytes + l.downScaleBytes) / sizeof(float)));
        checkCudaErrors("NVFP4 promotion copy", cudaGetLastError());
        checkCudaErrors("NVFP4 promotion fence", cudaEventRecord(promotionsDone, side));
        try {
            tail();
        } catch (...) {
            cudaStreamWaitEvent(main, promotionsDone, 0);
            throw;
        }
        checkCudaErrors("NVFP4 exchange join", cudaStreamWaitEvent(main, promotionsDone, 0));
        background = true;
    }

    void Project(RowQueue::Batch batch) {
        rows.Drain(batch, [this](int i, bool gate, int first, int last) {
            const auto *p = prefillWork;
            const int expert = p ? p->ids[p->routes[i]] : host->ids[i];
            const size_t key = size_t(p ? p->table : host->table) * group.layout.experts + expert;
            const auto &weight = *group.compactHostWeights[key * 2 + (gate ? 0 : 1)];
            const uint8_t *payload = group.exchange ?
                group.exchange->payloads[size_t(p ? p->homes[expert] : host->homes[i]) * 2 + (gate ? 0 : 1)].get() : nullptr;
            float *mid = intermediate.data() + size_t(i) * inter;
            const float *src = p ? p->vectors + size_t(i)*hidden : input;
            float *dst = p ? p->vectors + size_t(i)*hidden : output + size_t(host->routes[i])*hidden;
            fastllm::HostExchangeDecodeRows(weight, gate ? src : mid,
                gate ? mid : dst, first, last, gate, p ? p->type : type, payload);
        });
    }

    void WakeForReplay() {
        helpers.Wake();
        {
            std::lock_guard<std::mutex> lock(wakeMutex);
            replay = true;
        }
        wake.notify_one();
    }

    void Run() {
        unsigned idle = 0;
        auto active = std::chrono::steady_clock::now();
        while (!stopping.load(std::memory_order_acquire)) {
            if (!fastllm::cuda::LoadHostSignal(&host->published)) {
                if (++idle == 4096) {
                    idle = 0;
                    if (std::chrono::steady_clock::now() - active > std::chrono::milliseconds(100)) {
                        // A GPU publication cannot signal a CPU condition
                        // variable. Keep the bounded poll as a fallback.
                        std::unique_lock<std::mutex> lock(wakeMutex);
                        wake.wait_for(lock, std::chrono::milliseconds(1), [&] {
                            return replay || stopping.load(std::memory_order_acquire) ||
                                   fastllm::cuda::LoadHostSignal(&host->published);
                        });
                        if (replay) active = std::chrono::steady_clock::now();
                        replay = false;
                    } else std::this_thread::yield();
                }
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            bool valid = host->count > 0 && host->count <= topk &&
                         host->table >= 0 && host->table < int(group.tableKeys.size());
            for (int i = 0; valid && i < host->count; ++i)
                valid = host->ids[i] >= 0 && host->ids[i] < group.layout.experts &&
                        host->routes[i] >= 0 && host->routes[i] < topk &&
                        (!group.exchange || (size_t(host->homes[i]) < group.totalRecords &&
                            group.exchange->payloads[size_t(host->homes[i]) * 2] != nullptr));
            if (valid) {
                const auto batch = rows.Reset(host->count, threads, inter, hidden);
                if (threads > 1) helpers.Publish(batch);
                Project(batch);
                rows.Wait();
            } else invalid.store(true, std::memory_order_release);
            active = std::chrono::steady_clock::now();
            if (valid) workNs[host->table].store(
                std::chrono::duration_cast<std::chrono::nanoseconds>(active - start).count(),
                std::memory_order_release);
            fastllm::cuda::StoreHostSignal(&host->published, 0);
            fastllm::cuda::StoreHostSignal(&host->ready, 1);
        }
    }

    // Finish() already waits for the full graph. Both clocks contribute
    // durations only; they never need to share an epoch.
    void Observe() {
        if (invalid.load(std::memory_order_acquire)) throw std::runtime_error("Invalid NVFP4 graph split request");
        bool observed = false;
        for (size_t i = 0; i < group.tableKeys.size(); ++i) {
            auto &s = samples[i];
            if (!s.ns) continue;
            const double cpuUs = s.cpu ? workNs[i].load(std::memory_order_acquire) * .001 : 0;
            policy.Observe(s.misses, s.cpu, cpuUs, s.gpuNs * .001, s.ns * .001, s.waited != 0);
            observed = true;
            // Full-route snapshots include CPU work, unlike LRU query counts.
            const int hits = topk - s.misses;
            for (auto *v : {&ownerCache.cooperativeStats, &ownerCache.phaseStats[int(FastllmMoeRoutePhase::Decode)]}) {
                ++(*v)[0];
                (*v)[1] += topk;
                (*v)[2] += hits;
                (*v)[3] += s.misses;
                (*v)[4] += topk - s.cpu;
                (*v)[5] += s.cpu;
                (*v)[6] += hits;
            }
            s.ns = 0;
        }
        if (!observed) return;
        policy.Finish();
        if (!UpdateCounts()) throw std::runtime_error("NVFP4 graph split policy upload failed");
    }

    template<class T>
    bool Capture(DeviceCache &cache, int table, const fastllm::Data &x, const int32_t *ids,
                 const float *scores, fastllm::Data &gate, fastllm::Data &out) {
        auto stream = cudaStreamPerThread;
        const auto span = cache.layerSlots.empty() ? fastllm::cuda::CacheSlotSpan{0, cache.slots} :
            cache.layerSlots[table];
        const int layers = int(group.tableKeys.size());
        const bool selective = history && cache.MinimumSlots(table) >= 2 * topk;
        const fastllm::cuda::ExpertCacheView metadata{
            cache.keyToSlot, cache.slotKeys, cache.lastUsed, cache.step,
            cache.hitCount, cache.totalMissCount, cache.slots, cache.mappedKeyToSlot, span.begin, span.count,
            cache.LiveSpan(table)};
        auto plan = [&](auto block) {
            constexpr int threads = decltype(block)::value;
            PlanNVFP4Split<T, threads><<<1, threads ? threads : 256, 0, stream>>>(
                mapped, step, deviceRules, static_cast<const T *>(x.cudaData), mappedInput, ids, scores,
                metadata, table, group.layout.experts, topk, hidden, selective ? history : nullptr, layers,
                group.exchange ? group.exchange->view.homes : nullptr, candidates,
                cache.routeSlots, cache.missExperts, cache.missSlots, cache.missCount);
        };
        if (!selective) plan(std::integral_constant<int, 0>{});
        else if (!metadata.liveSlots && span.count <= 128 * 16) plan(std::integral_constant<int, 128>{});
        else plan(std::integral_constant<int, 256>{});
        if (cudaGetLastError() != cudaSuccess) return false;
        if (selective) {
            cache.frequencyResidencyDirty = true;
            ResetEpResidency(cache);
            if (!cache.pageableSource->Copy(table, cache.records, cache.missExperts, cache.missSlots,
                    cache.missCount, cache.slotOffsets, topk, cache.copyLaunch, stream)) return false;
        } else if (!EnsureCachedExperts(&group, &cache, table, step->gpuIds, topk, stream)) return false;
        bool dependentDown = false;
        const auto &layout = group.LayerLayout(table);
        if (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3) {
            if (!LaunchNVFP4Cache<T>(x, gate, out, layout, cache, scores, topk, perExpert,
                                     {}, &dependentDown)) return false;
        } else {
            const auto *backend = FindExpertCacheBackend(layout.weightType);
            if (!backend || !backend->compute(x, gate, out, layout, cache, scores, topk, perExpert)) return false;
        }
        if constexpr (std::is_same_v<T, float>) {
            if (hidden == 2048 && topk == 8 &&
                !((uintptr_t(mappedOutput) | uintptr_t(perExpert) | uintptr_t(out.cudaData)) & 15)) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12030
                if (dependentDown)
                    return fastllm::cuda_launch::Launch<JoinNVFP4Split<float, true, true>>(
                        dim3(2), dim3(256), 0, stream, mapped, step, mappedOutput,
                        perExpert, scores, static_cast<float *>(out.cudaData), hidden, topk, mappedSamples + table);
#endif
                JoinNVFP4Split<float, true><<<2, 256, 0, stream>>>(mapped, step, mappedOutput,
                    perExpert, scores, static_cast<float *>(out.cudaData), hidden, topk, mappedSamples + table);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        JoinNVFP4Split<<<(hidden + 255) / 256, 256, 0, stream>>>(mapped, step, mappedOutput,
            perExpert, scores, static_cast<T *>(out.cudaData), hidden, topk, mappedSamples + table);
        return cudaGetLastError() == cudaSuccess;
    }
};

void ProjectExchangeCpu(DeviceCache &cache, ExpertExchange &exchange, const ExchangeCpuWork &work, int count,
                        int experts, int hidden, int inter, float *mid) {
    if (auto split = cache.nvfp4Split.get()) {
        for (int first = 0; first < count; first += split->topk) {
            const int n = std::min(split->topk, count - first);
            auto w = work;
            w.routes += first;
            w.vectors += size_t(first) * hidden;
            split->prefillWork = &w;
            const auto batch = split->rows.Reset(n, split->threads, inter, hidden);
            if (split->threads > 1) split->helpers.Publish(batch);
            split->Project(batch);
            split->rows.Wait();
            split->prefillWork = nullptr;
        }
        return;
    }
    // A first prompt can precede decode graph setup. Use the requesting
    // thread and the existing compact host kernels without creating a pool.
    for (int j = 0; j < count; ++j) {
        const int e = work.ids[work.routes[j]];
        const size_t wi = 2 * (size_t(work.table) * experts + e), pi = 2 * size_t(work.homes[e]);
        float *v = work.vectors + size_t(j) * hidden;
        fastllm::HostNVFP4DecodeRows(*exchange.tensors[wi], v, mid, 0, inter, true, work.type,
                                     exchange.payloads[pi].get());
        fastllm::HostNVFP4DecodeRows(*exchange.tensors[wi + 1], mid, v, 0, hidden, false, work.type,
                                     exchange.payloads[pi + 1].get());
    }
}
}
