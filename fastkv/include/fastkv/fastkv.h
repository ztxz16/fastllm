#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastkv {

using Bytes = std::vector<uint8_t>;

// The control protocol has explicit byte order and bounds. Never serialize a
// C++ object, native pointer, size_t, or enum representation directly.
class Writer {
  public:
    Bytes bytes;
    void U32(uint32_t v);
    void U64(uint64_t v);
    void String(const std::string &s);
    void Blob(const void *p, size_t n);
    void Ints(const std::vector<int> &v);
};
class Reader {
  public:
    explicit Reader(const Bytes &bytes);
    Reader(const void *data, size_t size);
    uint32_t U32();
    uint64_t U64();
    std::string String(size_t limit = 1 << 20);
    Bytes Blob(size_t limit = 64 << 20);
    std::vector<int> Ints(size_t limit = 1 << 22);
    void End() const;
    size_t Remaining() const { return size - position; }

  private:
    const uint8_t *data;
    size_t size, position = 0;
    const uint8_t *Take(size_t n);
};

enum class MemoryKind : uint32_t { Host = 0, Cuda = 1 };
enum class Transport : uint32_t { Tcp = 0, Rdma = 1, Auto = 2 };
// True only when kernels on every listed GPU can write to every peer's allocations.
bool EnableCudaPeerAccess(const std::vector<int> &devices);

// A Buffer owns (or leases) an allocation; slices retain the same allocation.
// Registration attachments die before the allocation itself. Allocation IDs
// never repeat within a process, even when a device address is recycled.
class Buffer {
  public:
    struct CopyTraffic { uint64_t deviceToHost = 0, hostToDevice = 0; };
    static CopyTraffic Traffic();
    struct Storage;
    Buffer() = default;
    static Buffer Allocate(size_t bytes, int cudaDevice = -1);
    static Buffer Borrow(void *data, size_t bytes, MemoryKind kind, int device, std::shared_ptr<void> owner);
    Buffer Slice(size_t offset, size_t count) const;
    // Retain a logical page reservation without changing allocation identity
    // or its cached memory registrations.
    Buffer WithLease(std::shared_ptr<void> owner) const;
    const void *Data() const;
    void *MutableData() const;
    Buffer ReadOnly() const;
    size_t Size() const { return length; }
    MemoryKind Kind() const;
    int Device() const;
    uint64_t Id() const;
    bool PoolBacked() const { return bool(lease); }
    size_t Offset() const { return offset; }
    void Read(void *host, size_t at, size_t bytes) const;
    void Write(const void *host, size_t at, size_t bytes) const;
    void CopyFrom(const Buffer &source, size_t sourceOffset, size_t targetOffset, size_t bytes) const;
    // Transport staging owns the destination and the producer has finished writing the source.
    void CopyFromReady(const Buffer &source, size_t sourceOffset, size_t targetOffset, size_t bytes) const;
    void MakeRemoteWritesVisible() const;
    bool Preallocated() const;
    bool HostPinned() const;
    bool HasAttachment(const std::string &key) const;
    std::shared_ptr<void>
    Attachment(const std::string &key,
               const std::function<std::shared_ptr<void>(void *, size_t)> &create) const;

  private:
    friend class BufferPool;
    friend class HostCache;
    // Only called on a new, exclusively owned host slab before publishing it.
    void TryPinHost(std::shared_ptr<void> credit, int device);
    size_t AllocationSize() const;
    void MarkPreallocated();
    std::shared_ptr<Storage> storage;
    std::shared_ptr<void> lease;
    size_t offset = 0, length = 0;
    bool readOnly = false;
};

// A lease, including every slice, pins an arena until it is safe to reuse.
// Allocation registrations remain attached while the arena is cached.
class CapacityBusy : public std::runtime_error {
  public: using std::runtime_error::runtime_error;
};
// Optional embedding allocator. Return an owning buffer on the requested
// device; throw CapacityBusy for recoverable pressure, other exceptions for
// permanent failures. Calls and allocation destruction run outside pool locks.
using BufferAllocator = std::function<Buffer(size_t, int)>;
class BufferPool {
  public:
    explicit BufferPool(size_t limit, std::map<int, size_t> deviceLimits = {},
                        BufferAllocator allocator = {});
    ~BufferPool();
    // Before serving, reserve a share of this pool on each device. Its ranges
    // can be independently leased and joined while retaining the physical MR.
    // Set peerAccessible only after verifying GPU peer writes for all devices.
    void Preallocate(const std::vector<int> &devices, bool peerAccessible = false);
    Buffer Acquire(size_t bytes, int device, std::shared_ptr<void> credit = {});
    // Reserve the complete message atomically; no caller holds partial leases
    // while waiting for another message to release capacity.
    std::vector<Buffer> AcquireBatch(const std::vector<std::pair<int, size_t>> &allocations,
                                    std::shared_ptr<void> credit = {});
    // Pack one message into a contiguous arena per device. Returned slices
    // preserve input order, align offsets within the arena, and share its
    // registration identity and lifetime. No model or tensor layout is assumed.
    std::vector<Buffer> AcquirePacked(const std::vector<std::pair<int, size_t>> &allocations,
                                     size_t alignment = 256, std::shared_ptr<void> credit = {});
    // Immutable packing geometry can be reused when capacity is temporarily busy.
    class PackedLayout {
      public:
        explicit PackedLayout(const std::vector<std::pair<int, size_t>> &allocations, size_t alignment = 256);
      private:
        friend class BufferPool;
        struct Slice { size_t arena = 0, offset = 0, bytes = 0; };
        size_t alignment;
        std::vector<std::pair<int, size_t>> arenas;
        std::vector<Slice> slices;
        bool PlaceOnPeers(const std::vector<std::pair<int, size_t>> &space, PackedLayout &out) const;
        std::vector<Buffer> SliceArenas(const std::vector<Buffer> &buffers) const;
    };
    std::vector<Buffer> AcquirePackedLayout(const PackedLayout &layout, std::shared_ptr<void> credit = {});
    // A single producer may write whole tensors into peer-accessible warm arenas.
    // Each returned buffer retains its actual RDMA/NUMA device.
    std::vector<Buffer> AcquirePeerPackedLayout(const PackedLayout &layout);
    void Clear();
    size_t Limit(int device) const;
    // Physical bytes charged for a fresh arena, including allocator rounding.
    static size_t AllocationBytes(size_t payload, size_t limit = SIZE_MAX);
    void CheckCapacity(const std::vector<std::pair<int, size_t>> &allocations) const;
    void WaitForRelease();
  private:
    std::vector<Buffer> AcquireBatchImpl(const std::vector<std::pair<int, size_t>> &allocations,
                                         std::shared_ptr<void> credit, bool warmOnly);
    struct State;
    std::shared_ptr<State> state;
};

struct Message {
    Bytes metadata;
    std::vector<Buffer> buffers;
};

// Per-call receiver-owned placement; immutable request metadata only. The
// service still owns allocation, budgets and transport lifetime.
using ReceivePlacement = std::function<std::vector<int>(const Bytes &, const std::vector<size_t> &)>;

// Optional reply placement into caller-reserved storage. Each outer entry
// corresponds to one wire buffer; its ordered spans must cover exactly that
// buffer. Spans own leases and must be private until the returned future is
// ready. The callback validates metadata, but must not publish live state.
// The reply contains these spans flattened in wire order (not compact tensors).
// Both transports retain the leases through completion or QP teardown.
using ReceiveTarget = std::function<std::vector<std::vector<Buffer>>(
    const Bytes &, const std::vector<size_t> &)>;

// A caller that owns the direct receive destinations can consume just the
// metadata. Transport spans are then released on the I/O worker after staging.
enum class TargetReply { Spans, MetadataOnly };

// Cancellation is cooperative: GPU work finishes its current step, and
// transport buffers remain pinned until I/O has stopped and QPs are retired.
class Cancellation {
  public:
    void Cancel() { cancelled.store(true, std::memory_order_release); }
    bool Cancelled() const { return cancelled.load(std::memory_order_acquire); }
  private:
    std::atomic<bool> cancelled{false};
};

// Independent immutable copy with the same logical buffer boundaries. Small
// buffers share bounded arenas, so RDMA registers allocations, not tensors.
// storageDevice=-2 preserves each source's memory kind/device; -1 means host.
Message Snapshot(const Message &message, int storageDevice = -2, size_t arenaBytes = 64 << 20);

struct Options {
    Transport transport = Transport::Tcp;
    std::vector<std::string> rdmaDevices;
    int rdmaPort = 1;
    int gidIndex = -1;      // discover an IPv4 RoCE-v2 GID, or use an explicit index
    bool rdmaCrossRail = true; // connect N*M QPs across local/remote rails when fabric permits
    bool rdmaSerializePerDevice = false; // opt-in per-GPU receive serialization (trades burst aggregate BW for lower same-GPU TTFT)
    int receiveDevice = -1; // -1: host; otherwise receive into this CUDA device
    // Receiver-owned placement, resolved from bounded logical metadata. The
    // callback never allocates or mutates live model state; an empty result
    // uses receiveDevice. One destination per nonempty wire buffer.
    ReceivePlacement receivePlacement;
    // Physical pool bounds, including idle registered buffers. Omitted devices
    // use maxInflightBytes. Model integration derives these from free memory.
    std::map<int, size_t> deviceBufferBytes;
    BufferAllocator allocateBuffer;
    size_t maxPayloadBytes = size_t(4) << 30;
    size_t maxInflightBytes = size_t(8) << 30;
    size_t maxMetadataBytes = 64 << 20;
    size_t maxBuffers = 4096;
    // Workers per request/reply direction. Separate lanes prevent handshake
    // and reply ACK cycles; model waits consume none of these workers.
    int workers = 4;
    // Server handler + reply admission, independent of transfer threads.
    // Zero preserves the synchronous handler limit (workers).
    int maxActiveRequests = 0;
    int queueDepth = 64;
    int timeoutMs = 1800000;
};

struct Metrics {
    uint64_t tcpBytes = 0, rdmaBytes = 0, calls = 0, failures = 0;
    uint64_t connections = 0, reusedConnections = 0;
    uint64_t clientRequests = 0, activeHandlers = 0;
    uint64_t cancelledRequests = 0, admissionWaits = 0;
};

// A service is embedded in an owning process. Transfer workers do not wait
// for asynchronous handlers. Buffers live through completion or QP teardown.
// No model library, scheduler, or external registry is required.
class Service {
  public:
    using Handler = std::function<Message(const Message &)>;
    using AsyncHandler = std::function<std::future<Message>(Message)>;
    using CancellableHandler =
        std::function<std::future<Message>(Message, std::shared_ptr<Cancellation>)>;
    // Metadata-only queries bypass producer admission, but still use bounded
    // connection/worker queues. Return false for an ordinary request.
    using ControlHandler = std::function<bool(const Message &, Message &)>;
    explicit Service(Options options = {});
    ~Service();
    Service(const Service &) = delete;
    Service &operator=(const Service &) = delete;
    void Start(const std::string &listenAddress, Handler handler);
    // Return a promise-backed future promptly; long computation belongs to
    // the caller's executor. Stop does not wait for an unfulfilled promise.
    void StartAsync(const std::string &listenAddress, AsyncHandler handler);
    void StartAsync(const std::string &listenAddress, CancellableHandler handler,
                    ControlHandler control = {});
    void Stop();
    std::string Address() const;
    Message Call(const std::string &peer, const Message &request);
    std::future<Message> Submit(const std::string &peer, Message request);
    // False means transient admission pressure: request/result are unchanged.
    // lifetime retains caller admission/resources through transfer teardown,
    // even if the caller drops its future. Cancel explicitly before dropping.
    bool TrySubmit(const std::string &peer, Message &request, std::future<Message> &result,
                   std::shared_ptr<Cancellation> cancellation = {}, std::shared_ptr<void> lifetime = {},
                   ReceiveTarget target = {}, ReceivePlacement placement = {});
    // Finish private response storage on the receiving worker, after transport
    // completion and before publishing the result. Exceptions fail this request.
    bool TrySubmit(const std::string &peer, Message &request, std::future<Message> &result,
                   std::shared_ptr<Cancellation> cancellation, std::shared_ptr<void> lifetime,
                   ReceiveTarget target, ReceivePlacement placement, std::function<void()> finishReceive);
    bool TrySubmit(const std::string &peer, Message &request, std::future<Message> &result,
                   std::shared_ptr<Cancellation> cancellation, std::shared_ptr<void> lifetime,
                   ReceiveTarget target, ReceivePlacement placement, std::function<void()> finishReceive,
                   TargetReply reply);
    Metrics Stats() const;
    static bool HasRdma();
    static bool HasCuda();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Logical placement planning is independent of transports. Axes are physical
// elements in an agreed wire representation (packed/quantized components use
// their packed axes). Different representation IDs require an explicit codec.
struct Shard {
    std::string component, representation, owner;
    Buffer buffer;
    std::vector<uint64_t> fullShape, begin, shape;
    uint32_t elementBytes = 1;
    uint64_t replica = 0;
};
struct CopyRegion {
    size_t source, target;
    uint64_t sourceOffset, targetOffset, bytes;
};
std::vector<CopyRegion> PlanCopies(const std::vector<Shard> &sources, const std::vector<Shard> &targets);

// Named credits for either byte budgets or request counts.
class Budget {
  public:
    explicit Budget(size_t capacity, std::string name = "receiver byte budget");
    std::shared_ptr<void> Reserve(size_t bytes);
    size_t Used() const;

  private:
    struct State;
    std::shared_ptr<State> state;
};

// Complete immutable objects only. A returned lease pins both data and its
// budget; replacement/removal cannot invalidate a concurrent reader.
class ObjectStore {
  public:
    explicit ObjectStore(size_t byteLimit, int storageDevice = -1);
    void Put(const std::string &key, Message value);
    std::shared_ptr<const Message> Get(const std::string &key);
    void Remove(const std::string &key);
    size_t BytesUsed() const;

  private:
    struct Entry {
        std::shared_ptr<const Message> value;
        uint64_t access;
    };
    mutable std::mutex mutex;
    Budget budget;
    int storageDevice;
    uint64_t clock = 0;
    std::map<std::string, Entry> objects;
};

// Exact-boundary prefix checkpoints with shared immutable payload pages.
// Hashes only prune candidates; tokens and page bytes are compared before reuse.
// The caller's namespace includes checkpoint, layout and tenant/media identity.
class PrefixCache {
  public:
    struct Hit {
        size_t tokens = 0;
        std::shared_ptr<const Message> state;
    };
    struct Statistics {
        uint64_t lookups = 0, hits = 0, inputTokens = 0, hitTokens = 0;
        uint64_t evictions = 0;
        size_t entries = 0, bytes = 0, logicalBytes = 0;
    };
    // Zero maxEntries uses only the byte budget, including checkpoint metadata.
    // storageDevice=-2 retains independent snapshots on their source devices,
    // without CPU payload hashing or deduplication. The same byte limit applies.
    explicit PrefixCache(size_t byteLimit, size_t maxEntries = 0, int storageDevice = -1);
    ~PrefixCache();
    void Publish(const std::string &nameSpace, const std::vector<int> &tokens, Message state);
    Hit Find(const std::string &nameSpace, const std::vector<int> &tokens, size_t maxTokens);
    // Observe current residency without materializing payloads, pinning entries,
    // refreshing LRU or counting a speculative query as an actual cache hit.
    size_t ProbeTokens(const std::string &nameSpace, const std::vector<int> &tokens) const;
    size_t BytesUsed() const;
    Statistics Stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Model/transport-independent routing of prefill work. Estimates are hints;
// the producer must revalidate cache residency before restoring any state.
class PrefillRouter {
  public:
    struct Estimate {
        bool available = true;
        size_t cachedTokens = 0, pendingTokens = 0;
        double tokensPerSecond = 10000;
        size_t hostCachedTokens = 0;
        double restoreSeconds = 0, pendingRestoreSeconds = 0;
    };
    struct Route {
        size_t peer = 0, uncachedTokens = 0;
        std::shared_ptr<void> lease;
    };
    explicit PrefillRouter(size_t peers);
    // Producers apply their own page size before advertising a host hit.
    static bool PreferHostPrefix(size_t residentTokens, size_t hostTokens, size_t pageTokens,
                                 double tokensPerSecond, double restoreSeconds);
    static size_t SessionPeer(const std::string &key, const std::vector<std::string> &peers);
    Route Reserve(size_t tokens, const std::vector<Estimate> &estimates, size_t preferred = SIZE_MAX,
                  bool pinPreferred = false);
    std::vector<size_t> Pending() const;
  private:
    struct State;
    std::shared_ptr<State> state;
};

// Bounded, convergent placement hints shared by producers and consumers.
// A hint never authorizes reuse of KV; normal token/generation checks still apply.
class SessionDirectory {
  public:
    struct Record { uint64_t version = 0; std::string owner; };
    explicit SessionDirectory(size_t capacity);
    ~SessionDirectory();
    Record Get(const std::string &key) const;
    bool Update(const std::string &key, const Record &record);
    static bool Newer(const Record &a, const Record &b);
    // Replica-local DP ownership. Read-only routing probes never allocate a group.
    int LocalGroup(const std::string &key, int groups, bool assign);
  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace fastkv
