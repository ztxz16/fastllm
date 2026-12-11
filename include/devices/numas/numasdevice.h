//
// Created by huangyuyang on 10/15/25.
//

#ifndef FASTLLM_NUMASDEVICE_H
#define FASTLLM_NUMASDEVICE_H

#include "device.h"
#include "devices/cpu/cpudevice.h"
#include <functional>
#include <mutex>

namespace fastllm {
    // Placement is independent of expert arithmetic/cache policy. Nested
    // calls and CUDA CPU coordinators select it from the immutable weights.
    class HostMoePlacementScope {
        bool previous;
    public:
        explicit HostMoePlacementScope(bool unbound);
        explicit HostMoePlacementScope(const Data *weight);
        ~HostMoePlacementScope();
        HostMoePlacementScope(const HostMoePlacementScope &) = delete;
        HostMoePlacementScope &operator=(const HostMoePlacementScope &) = delete;
    };
    bool HostMoeIsUnbound();
    bool CanRunHostMoe(const DataDict &datas, const IntDict &params);
    void RegisterUnboundHostMoe(Data *const *weights, int count);
    bool CanImportHostMoe(const Data &source);
    bool TryImportHostMoe(Data &destination, const Data &first, const Data *up, int numaShards);
    bool CanImportHostMoeBlock32(const Data &source);
    // A zero shard count selects unbound CPU placement. A positive count uses NUMA row shards.
    bool TryImportHostMoeBlock32(Data &destination, const Data &first, const Data *up, int numaShards);
    void RegisterHostMoeWeightBatch(const std::vector<std::pair<Data*, std::string>> &weights,
        bool unbound, const std::function<void(size_t)> &onProgress = {});
    int GetNumasMoeShardCount();
    bool PlaceMoeExchangePages(uint8_t *data, size_t bytes, int numaNode = -1);
    std::vector<std::vector<int>> GetNumasExpertWorkerIds();
    // Thread-TP models carry their own device set, independently of the
    // process-wide executor map. Borrow it for one synchronous MoE call.
    class NumasMoeCudaAssistScope {
        const std::vector<int> *previous;
    public:
        explicit NumasMoeCudaAssistScope(const std::vector<int> *devices);
        ~NumasMoeCudaAssistScope();
        NumasMoeCudaAssistScope(const NumasMoeCudaAssistScope &) = delete;
        NumasMoeCudaAssistScope &operator=(const NumasMoeCudaAssistScope &) = delete;
    };
    // A pipeline stage owns private staging while sharing the CPU worker pool.
    // The caller holds cpuLock during preparation/CPU work; GPU completion can
    // continue after the NUMA prefill backend releases that lock.
    class NumasMoePipelineScope {
        int previousWorkspace;
        std::unique_lock<std::mutex> *previousLock;
    public:
        NumasMoePipelineScope(int workspace, std::unique_lock<std::mutex> *cpuLock);
        ~NumasMoePipelineScope();
        NumasMoePipelineScope(const NumasMoePipelineScope &) = delete;
        NumasMoePipelineScope &operator=(const NumasMoePipelineScope &) = delete;
    };
    // Plan local CPU sets for CUDA submission, excluding expert-worker cores
    // and respecting the caller's affinity. Empty sets preserve OS placement.
    std::vector<std::vector<int>> GetNumasCudaWorkerCpuSets(
        const std::vector<int> &devices);
    bool BindNumasWorkerCpuSet(const std::vector<int> &cpus);

    class NumasDevice : BaseDevice {
    public:
        NumasDevice();

        // numa use cpu DDR
        bool Malloc (void **ret, size_t size);
        bool Free(void *ret);

        bool CopyDataToCPU(void *dst, void *src, size_t size);
        bool CopyDataFromCPU(void *dst, void *src, size_t size);
    };

    class NumasLinearOp : CpuLinearOp {
        void Run(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        long long int Ops(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class NumasMergeMOE : CpuMergeMOE {
    public:
        void Run(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class NumasDeepSeekV4WoAOp : public CpuDeepSeekV4WoAOp {
    protected:
        void Run(const std::string &opType, const DataDict &datas,
                 const FloatDict &floatParams,
                 const IntDict &intParams) override;
    };

    class NumasFusedMOE : BaseOperator {
        bool CanRun(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Reshape(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(const std::string &opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // Register a large set of ordinary row-major linear weights in a small
    // number of per-node arenas.  GGUF weights are repacked in place; the
    // other formats supported by MergeMOE reuse RegisterNumas' conversion
    // path before their NUMA shards are consolidated into the arenas.  This
    // is intended for checkpoints that keep every routed expert as an
    // individual tensor: allocating one NUMA mmap per tensor would otherwise
    // exhaust vm.max_map_count.
    void RegisterNumasLinearWeightBatch(const std::vector<Data*> &weights);
    bool IsNumasLinearWeightSupported(const Data *weight);
    bool IsNumasLinearWeightRegistered(const Data *weight);
    // CUDA can borrow expert shards only when NUMA registration pins them.
    bool NumasMoeWeightsArePinned();
    // Bounded arenas for GGUF expert weights, including gate/up row interleave
    // and one CUDA host registration per arena. Other formats use RegisterNumas.
    void RegisterNumasMoeWeightBatch(
        const std::vector<std::pair<Data*, std::string>> &weights,
        const std::function<void(size_t)> &onProgress = {});
    // Retire only arenas owned by the batch path; borrowed NUMA views are ignored.
    void ReleaseNumasMoeWeightArena(Data *weight);

    // Single-token SwiGLU subsets using already registered NUMA shards. Each
    // selected route writes its unweighted FP32 result at route * hidden.
    // The caller owns host input/output and serializes the layer workspace.
    bool CanRunNumasMoeDecodeExperts(Data *const *weights, int weightsBatch);
    void NumasMoeDecodeExperts(const float *input, float *output,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        int topk, int layer, const float *routeScores = nullptr,
        float swigluLimit = 0.0f, int activationQuantBlock = 32);

    // Submit independent GPU work while the single-row gate/up CPU jobs run.
    // The callback must not reuse this layer's MoE workspace or submit work
    // to the shared CPU pool. All expert workers finish before return/throw.
    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        int topk, int layer, const std::function<void()> &submitGpu);
    // Scored BF16 models retain their clamp, route-score and activation boundaries.
    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        int topk, int layer, const std::function<void()> &submitGpu,
        const float *routeScores, float swigluLimit, int activationQuantBlock);
    // CPU preparation and worker wall time, excluding callback-only stalls.
    // Worker completion timestamps retain CPU time that overlaps submitGpu.
    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        int topk, int layer, const std::function<void()> &submitGpu,
        const float *routeScores, float swigluLimit, int activationQuantBlock,
        double *cpuElapsedUs);

    // Borrow canonical disk/RAM GGUF records without NUMA registration or
    // repacking. Reuse whole-layer decode workers; preserve disk V4.1 math.
    bool HostMoeCanonicalV41Decode(const float *input, float *output,
        Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, int topk, float swigluLimit);
    // One routed expert per input row. Group repeated experts without copying
    // their canonical weights or changing the disk backend's arithmetic.
    bool HostMoeCanonicalV41Batch(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const float *scores, float swigluLimit);

    // FP32 verifier subset, returning unweighted [row, route, hidden] values.
    // An expert must have the same CPU/GPU ownership in every input row.
    void NumasMoeDecodeExpertsBatch(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer);

    // Dispatch both projection phases once for all CPU-owned routes, grouping
    // rows that share a registered expert. Output is unweighted and route-major.
    void NumasMoeGroupedExpertsBatch(const float *input, float *output, int rows,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices, int topk, int layer,
        const std::function<void()> *submitGpu = nullptr, double *cpuElapsedUs = nullptr);

    // Same arithmetic and callback contract as the single-row overlap API.
    // GGUF submits GPU work while the first CPU row's workers are active.
    void NumasMoeDecodeExpertsBatchWithOverlap(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu);
    void NumasMoeDecodeExpertsBatchWithOverlap(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu, double *cpuElapsedUs);

    // Native BF16 grouped experts: BF16 gate/up and activation, FP32 down
    // accumulation, then score and BF16 rounding. Whole experts are assigned
    // to one device for all rows; returns weighted per-route FP32 values.
    void NumasMoeBF16Experts(const uint16_t *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu = {});

    // V4.1 verifier: keep all rows for a CPU expert in one grouped GEMM.
    // perRoute returns BF16-rounded FP32 expert outputs at [row, route, hidden];
    // otherwise all routes must be on CPU and output is the usual BF16 sum.
    void NumasMoeVerifyExperts(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute);
    // GLM uses block 128 semantics: GGUF activations retain BF16/Q8 rounding
    // without the V4.1 block-32 FP8 boundary. Keep the original ABI above.
    void NumasMoeVerifyExperts(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock);

    // Decode-compatible GGUF verifier rows reuse the single-row workers;
    // other formats retain grouped CPU weight reuse. The callback has the
    // same worker-pool restrictions as NumasMoeDecodeExpertsWithOverlap.
    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu);

    // Exact GGUF decode rows report CPU time without callback-only stalls.
    // Other grouped formats return zero, leaving their existing estimator intact.
    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu, double *cpuElapsedUs);

    // A prepared weight owner may reuse CanRunNumasMoeDecodeExperts' result
    // until its registered weights or NUMA layout change. Small GGUF batches
    // drive CPU rows independently of GPU submission, which stays on the
    // calling thread. Both branches finish before return, including on error.
    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu, double *cpuElapsedUs,
        bool decodeCompatible);

    // NUMA MoE keeps reusable host/CUDA staging buffers outside the model.
    // Release them explicitly while the CUDA allocator is still alive.
    void ClearNumasMoeRuntimeCache();

    // Capacity of the legacy prepared CUDA staging/TP adapter. The host
    // grouped queue has no corresponding request-row limit.
    constexpr int kNumasMoePrefetchMaxRows = 8;
    constexpr int kNumasMoeGpuPrefillMinRows = 32;

    // Legacy model capability checks include the prepared CUDA adapter's
    // capacity. Do not use these to limit the host grouped GEMM queue.
    bool CanUseNumasMoeExactSmallBatch(int rows);

    // GGUF capability check for that prepared adapter, including its AVX2
    // arithmetic contract. V4's dynamic mailbox has a separate batch path.
    bool CanUseNumasMoeExactGgufBatch(int rows, Data *const *weights, int weightsBatch);

    // Begin copying a contiguous CUDA MoE decode/verification batch to the
    // reusable pinned NUMA staging buffers.  The eventual MergeMOE call
    // consumes the pending copy.  This lets an independent CUDA shared-expert
    // branch run while the routed inputs are transferred, instead of recording
    // the copy dependency after that branch has already completed.
    bool PrefetchNumasMoeDecodeInput(
        const Data &input, const Data &index, const Data &score, int layer);

    class NumasKimiK3RoutedExpertsOp : BaseOperator {
        bool CanRun(const std::string &opType, const DataDict &datas,
                    const FloatDict &floatParams, const IntDict &intParams);
        void Reshape(const std::string &opType, const DataDict &datas,
                     const FloatDict &floatParams, const IntDict &intParams);
        void Run(const std::string &opType, const DataDict &datas,
                 const FloatDict &floatParams, const IntDict &intParams);
    };
}

#endif
