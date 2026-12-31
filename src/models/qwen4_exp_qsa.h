#pragma once
#include "qwen4_exp.h"
namespace fastllm {
    constexpr int Qwen4MaxMtpDrafts = 8;
    constexpr int kQwen4SparsePrefillMinContext = 2048;

    // A short suffix over a compact flat index can use the same sparse
    // reduction in eager and captured verification. Expanding to a dense
    // mask changes both the reduction order and the FP16 rounding points.
    inline bool Qwen4CompactQsaSuffix(int budget, int rows) {
        return budget < kQwen4SparsePrefillMinContext && rows > 1 && rows <= Qwen4MaxMtpDrafts + 1;
    }

    // One outstanding layer per forward. The copy never touches shared
    // FlashInfer scratch while the preceding layers are still computing.
    struct Qwen4KvPrefetch {
#ifdef USE_CUDA
        std::shared_ptr<KvMemCache> owner;
        std::shared_ptr<CudaWorkspace> workspace;
        void *lease = nullptr, *stream = nullptr, *event = nullptr;
        size_t plane = 0;
        int previous = 0, length = 0, page = 0;
        Qwen4KvPrefetch() = default;
        Qwen4KvPrefetch(const Qwen4KvPrefetch &) = delete;
        Qwen4KvPrefetch &operator=(const Qwen4KvPrefetch &) = delete;
        ~Qwen4KvPrefetch();
        void Start(const Data &key, int rows, const std::shared_ptr<CudaWorkspace> &arena);
        void Wait();
#endif
    };
#ifdef USE_CUDA
    int64_t Qwen4KvAvailableBytes(int device);
#endif

    struct Qwen4QsaMirrorCompletion;
    struct Qwen4ExpModel::QsaHostMirrorTransfer {
      private:
        const bool tiered;

      public:
        explicit QsaHostMirrorTransfer(bool tiered = false) : tiered(tiered) {}
#ifdef USE_CUDA
        ~QsaHostMirrorTransfer();
        // Graph outputs stay alive through this scope. Fuse their small host
        // appends into batched mapped writes and one completion per device.
        struct Batch {
            struct Device {
                std::vector<void *> destinations;
                std::vector<const void *> sources;
                std::vector<size_t> sizes;
                std::set<Qwen4QsaMirrorCompletion *> waited;
                std::shared_ptr<Qwen4QsaMirrorCompletion> completion;
            };
            std::map<int, Device> devices;
            std::set<Qwen4QsaMirrorCompletion *> synced;
            ~Batch();
            void Flush();
        };

        void Prepare(const std::vector<float> &rawKeys, const std::vector<float> &positions,
                     int expectedRows, int rowWidth);

        void ReserveForPrefill(int promptRows, int outputLimit, int rowWidth);

        void Materialize(std::vector<float> &rawKeys, std::vector<float> &positions, int rows = -1);
        bool Covers(int rows, int width) const {
            return rows >= 0 && committedRows >= rows && (!rows || headDim == width);
        }

        bool CanReuse(int maxRows) const { return rowCapacity > 0 && rowCapacity <= maxRows; }

        void MarkDeviceSynchronized();

        void Rollback(int rows, Batch *batch = nullptr);

        void Queue(const Data &rawKeys, const Data &positions, int previousRows, int rowCount,
                   int rowWidth, Batch *batch = nullptr);

      private:
        friend struct Qwen4PrefixCacheTestAccess;

        void Synchronize();

        void EnsureCapacity(int requiredRows, int rowWidth);

        void Release();

        float *rawStorage = nullptr;
        float *positionStorage = nullptr;
        float *mappedRaw = nullptr, *mappedPositions = nullptr;
        int rowCapacity = 0;
        int committedRows = 0;
        int headDim = 0;
        int device = -1;
        bool pending = false;
        std::shared_ptr<Qwen4QsaMirrorCompletion> completion;
#endif
    };
} // namespace fastllm
