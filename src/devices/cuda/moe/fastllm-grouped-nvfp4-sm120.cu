// Same expert-sorted, swap-AB SM120 grouped GEMM as FlashInfer/SGLang's
// inkling2_grouped_sm120. Keep FastLLM's four FP32 accumulation lanes.
#include "fastllm-grouped-sm120.cuh"
#include "fastllm-nvfp4-routed-sm120.cuh"
#include "flashinfer/gemm/group_gemm_nvfp4_groupwise_sm120.cuh"
#include <cub/block/block_scan.cuh>
#include <limits>

namespace fastllm::cuda::grouped_sm120 {
namespace {
__global__ void prefixGroupedRoutes(int *offset, int experts) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage storage;
    int base = 0;
    for (int first = 0; first < experts; first += 256) {
        int e = first + threadIdx.x;
        int count = e < experts ? offset[e] : 0;
        int prefix, total;
        Scan(storage).ExclusiveSum(count, prefix, total);
        if (e < experts) offset[e] = base + prefix;
        base += total;
        __syncthreads();
    }
    if (!threadIdx.x) offset[experts] = base;
}
}

cudaError_t prefixRouteCounts(int *offsets, int experts, cudaStream_t stream) {
    prefixGroupedRoutes<<<1, 256, 0, stream>>>(offsets, experts);
    return cudaGetLastError();
}
} // namespace fastllm::cuda::grouped_sm120

namespace fastllm::cuda::routed_fp4 {
namespace {
using namespace cute;
using namespace cutlass;
using namespace cutlass::gemm;
using ShapeMNK = GroupProblemShape<Shape<int,int,int>>;
using Tile = Shape<_128,_32,_256>;
using Cluster = Shape<_1,_1,_1>;
using Fp4 = float_e2m1_t;
using Scale = float_ue4m3_t;
using Epilogue = epilogue::collective::CollectiveBuilder<arch::Sm120, arch::OpClassBlockScaledTensorOp,
    Tile, Cluster, epilogue::collective::EpilogueTileAuto, float, float, void, layout::ColumnMajor*, 0,
    float, layout::ColumnMajor*, 4, epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using StandardMainloop = gemm::collective::CollectiveBuilder<arch::Sm120, arch::OpClassBlockScaledTensorOp,
    nv_float4_t<Fp4>, layout::RowMajor*, 32, nv_float4_t<Fp4>, layout::ColumnMajor*, 32, float, Tile, Cluster,
    gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    gemm::collective::KernelScheduleAuto>::CollectiveOp;
struct PackedWeights {
    static constexpr int stripes = size<0>(Tile{}) / 16, tileBands = size<2>(Tile{}) / 64;
    template<class Params, class Coord, class Storage>
    CUTLASS_DEVICE void operator()(const Params &p, const Coord &coord, int e, int kTile, int stage, Storage &smem,
                                   uint64_t *barrier) const {
        const int stripe = e * p.stripesPerExpert + get<0>(coord) * stripes;
        auto *codes = reinterpret_cast<char *>(&smem.smem_A) + stage * stripes * tileBands * 512;
        auto *scales = reinterpret_cast<char *>(smem.smem_SFA.begin()) + stage * stripes * tileBands * 64;
        constexpr auto hint = uint64_t(TMA::CacheHintSm90::EVICT_NORMAL);
        SM90_TMA_LOAD_3D::copy(&p.maps.codes, barrier, hint, codes, 0, kTile * tileBands, stripe);
        SM90_TMA_LOAD_3D::copy(&p.maps.scales, barrier, hint, scales, 0, kTile * tileBands, stripe);
    }
    template<class Params, class Coord, class Mma, class Frag, class ScaleFrag, class KBlock, class Storage>
    CUTLASS_DEVICE void operator()(const Params &, const Coord &, const Mma &mma, Frag &frag,
                                   ScaleFrag &sf, KBlock kb, int, int stage, int tid, Storage &smem) const {
        int lane = tid % 32;
        auto rows = mma.partition_A(make_identity_tensor(select<0,2>(Tile{})));
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < size<1>(frag); ++m) {
            int stripe = get<0>(rows(0,m,kb)) / 16;
            int tile = (stage * stripes + stripe) * tileBands + int(kb);
            // TMA zero-fills the last K tile, including its scale bytes.
            uint4 a = reinterpret_cast<const uint4 *>(&smem.smem_A)[tile * 32 + lane];
            unsigned sc = reinterpret_cast<const unsigned *>(smem.smem_SFA.begin())[tile * 16 + lane / 4 * 2 + (lane & 1)];
            auto reg = recast<unsigned>(frag(_,m,kb));
            reg(0) = a.x; reg(1) = a.y; reg(2) = a.z; reg(3) = a.w;
            auto scales = recast<unsigned>(sf(_,m,kb));
            scales(0) = sc;
        }
    }
};
struct Mainloop : StandardMainloop {
    template<class Base> struct WeightParams : Base {
        GroupedWeightMaps maps;
        int stripesPerExpert;
    };
    using Arguments = WeightParams<StandardMainloop::Arguments>;
    using Params = WeightParams<StandardMainloop::Params>;
    template<class Problem>
    static Params to_underlying_arguments(const Problem &problem, const Arguments &args, void *workspace) {
        return {StandardMainloop::to_underlying_arguments(problem, args, workspace), args.maps, args.stripesPerExpert};
    }
    // CUTLASS uses a mock L coordinate on the TMA producer. The tensor-map
    // update supplies the actual expert selected by the persistent scheduler.
    int currentGroup = 0;
    template<class Inputs, class Problem>
    CUTLASS_DEVICE auto tensors_perform_update(const Inputs &inputs, const Params &params, const Problem &problem, int group) {
        currentGroup = group;
        return StandardMainloop::tensors_perform_update(inputs, params, problem, group);
    }
    template<class... Args> CUTLASS_DEVICE void load(Args&&... args) {
        StandardMainloop::template load<PackedWeights>(static_cast<Args&&>(args)..., currentGroup);
    }
    template<class... Args> CUTLASS_DEVICE void mma(Args&&... args) {
        StandardMainloop::template mma<4, PackedWeights>(static_cast<Args&&>(args)...);
    }
};
using Kernel = kernel::GemmUniversal<ShapeMNK, Mainloop, Epilogue>;
using Gemm = device::GemmUniversalAdapter<Kernel>;
using Metadata = grouped_sm120::Metadata<Gemm>;

constexpr int routePlanThreads = 256;

// A small verify batch fits in one CTA. Keep the histogram in shared memory
// and publish the exclusive expert offsets and each route's rank together.
__global__ void planGroupedRoutes(const int *ids, int *offsets, int *ranks, int experts, int routes) {
    using Scan = cub::BlockScan<int, routePlanThreads>;
    __shared__ int counts[routePlanThreads];
    __shared__ typename Scan::TempStorage scan;
    const int lane = threadIdx.x;
    counts[lane] = 0;
    __syncthreads();
    for (int r = lane; r < routes; r += routePlanThreads)
        if (unsigned(ids[r]) < unsigned(experts)) ranks[r] = atomicAdd(counts + ids[r], 1);
    __syncthreads();
    int start;
    Scan(scan).ExclusiveSum(counts[lane], start);
    if (lane < experts) offsets[lane] = start;
    if (lane == experts - 1) offsets[experts] = start + counts[lane];
}

__global__ void countGroupedRoutes(const int *ids, int *counts, int *rank, int routes, int experts) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < routes && unsigned(ids[r]) < unsigned(experts)) rank[r] = atomicAdd(counts + ids[r], 1);
}
// Each CTA owns a warp of experts. Their offsets can be found independently
// by counting all routes to earlier experts while ranking this tile's routes.
__global__ void planGroupedRouteTiles(const int *ids, int *offsets, int *ranks, int experts, int routes) {
    constexpr int tile = 32;
    using Scan = cub::BlockScan<int, routePlanThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int counts[tile], base;
    const int thread = threadIdx.x, first = blockIdx.x * tile;
    if (thread < tile) counts[thread] = 0;
    __syncthreads();
    int earlier = 0;
    for (int r = thread; r < routes; r += routePlanThreads) {
        const int expert = ids[r];
        if (unsigned(expert) >= unsigned(experts)) continue;
        const int e = expert - first;
        earlier += e < 0;
        if (unsigned(e) < tile) ranks[r] = atomicAdd(counts + e, 1);
    }
    int prefix;
    Scan(scan).InclusiveSum(earlier, prefix);
    if (thread == routePlanThreads - 1) base = prefix;
    __syncthreads();
    if (thread < tile) {
        int cumulative = counts[thread];
        for (int d = 1; d < tile; d *= 2) {
            int previous = __shfl_up_sync(0xffffffffu, cumulative, d);
            if (thread >= d) cumulative += previous;
        }
        if (first + thread < experts) offsets[first + thread] = base + cumulative - counts[thread];
        if (first + thread == experts - 1) offsets[experts] = base + cumulative;
    }
}
__global__ void packGroupedRows(const Block16 *src, const int *ids, const int *offset, const int *rank,
                                GroupedBuffers buffers, int k, int topK) {
    cudaTriggerProgrammaticLaunchCompletion();
    const int r = blockIdx.x, expert = ids[r], groups = k / 16;
    if (expert < 0) return;
    GroupedInputRow dst(buffers, offset[expert], expert, rank[r], groups);
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const auto &x = src[size_t(r / topK) * groups + g];
        dst.codes[g] = make_uint2(x.code[0], x.code[1]);
        dst.scale(g) = x.scale;
    }
}

template<class T, int N> struct alignas(N * sizeof(T)) GroupedChannels { T v[N]; };

template<int Channels, class Out>
__global__ void sumGroupedProjections(const float *sorted, Out *output, const int *ids,
                                      const int *offsets, const int *ranks, const float *weights,
                                      const float *rowScales, int vectors, int topK) {
    const int token = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= vectors) return;
    float sum[Channels]{};
    // Sum in original top-k order, irrespective of the atomic rank within an expert.
    for (int j = 0; j < topK; ++j) {
        const int route = token * topK + j, expert = ids[route];
        if (expert < 0) continue;
        const int row = offsets[expert] + ranks[route];
        const auto dots = reinterpret_cast<const GroupedChannels<float, Channels> *>(sorted)[size_t(row) * vectors + col];
        const float weight = weights[expert], scale = rowScales[route];
#pragma unroll
        for (int c = 0; c < Channels; ++c) sum[c] += scaledGroupedValue(dots.v[c], weight, scale);
    }
    GroupedChannels<Out, Channels> result;
#pragma unroll
    for (int c = 0; c < Channels; ++c) result.v[c] = Out(sum[c]);
    reinterpret_cast<GroupedChannels<Out, Channels> *>(output)[size_t(token) * vectors + col] = result;
}

} // namespace

// One map spans all expert stripes. Keep K as an independent coordinate so
// TMA can zero-fill a partial final tile without crossing into the next stripe.
bool makeGroupedWeightMaps(GroupedWeightMaps &maps, const Weights &weights, int experts, int n, int k) {
    if (experts <= 0 || n <= 0 || k <= 0 || n % 128 || k % 64) return false;
    const cuuint64_t bands = k / 64, stripes = cuuint64_t(n / 16) * experts;
    if (stripes > std::numeric_limits<int>::max()) return false;
    auto encode = [&](CUtensorMap &map, const void *data, unsigned words) {
        const cuuint64_t dims[] = {words, bands, stripes};
        const cuuint64_t strides[] = {words * sizeof(uint32_t), words * sizeof(uint32_t) * bands};
        const cuuint32_t box[] = {words, PackedWeights::tileBands, PackedWeights::stripes}, steps[] = {1, 1, 1};
        return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, const_cast<void *>(data), dims,
                                      strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    };
    return encode(maps.codes, weights.codes, 128) && encode(maps.scales, weights.scales, 16);
}

grouped_sm120::Scratch groupedScratch(int groups, int smCount) {
    return Metadata::scratchSize(groups, smCount);
}

cudaError_t planGroupedRows(const int *ids, int *offsets, int *ranks, int experts, int routes, cudaStream_t stream) {
    if (experts <= routePlanThreads && routes <= 4 * routePlanThreads) {
        planGroupedRoutes<<<1, routePlanThreads, 0, stream>>>(ids, offsets, ranks, experts, routes);
        return cudaGetLastError();
    }
    // Each tile scans all routes. Bound the number scanned per thread before
    // switching to the grid-wide counter for larger batches.
    if (experts <= routePlanThreads && routes <= 16 * routePlanThreads) {
        planGroupedRouteTiles<<<(experts + 31) / 32, routePlanThreads, 0, stream>>>(ids, offsets, ranks, experts, routes);
        return cudaGetLastError();
    }
    auto status = cudaMemsetAsync(offsets, 0, sizeof(int) * experts, stream);
    if (status != cudaSuccess) return status;
    countGroupedRoutes<<<(routes + 255) / 256, 256, 0, stream>>>(ids, offsets, ranks, routes, experts);
    return grouped_sm120::prefixRouteCounts(offsets, experts, stream);
}

cudaError_t packGroupedInput(const Block16 *input, const int *ids, const int *offsets, const int *ranks,
                             const GroupedBuffers &buffers, int routes, int k, int topK, cudaStream_t stream) {
    packGroupedRows<<<routes, 128, 0, stream>>>(input, ids, offsets, ranks, buffers, k, topK);
    return cudaGetLastError();
}

cudaError_t projectGroupedRows(const Weights &weights, const GroupedWeightMaps &maps, int *offsets,
                               const GroupedBuffers &buffers, int n, int k, int groups, int smCount, cudaStream_t stream) {
    Metadata meta(buffers.metadata, groups);
    auto prepare = flashinfer::group_gemm::compute_sm120_cutlass_nvfp4_group_gemm_args<
        true, 16, Mainloop::Sm1xxBlkScaledConfig, Fp4, Fp4, Scale, Scale, float,
        Metadata::Shape, Metadata::StrideA, Metadata::StrideB, Metadata::StrideD, Metadata::LayoutA, Metadata::LayoutB>;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((groups + 127) / 128);
    config.blockDim = dim3(128);
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    auto status = cudaLaunchKernelEx(&config, prepare,
        reinterpret_cast<Fp4 *>(const_cast<uint4 *>(weights.codes)), reinterpret_cast<Fp4 *>(buffers.codes),
        reinterpret_cast<Scale *>(const_cast<uint32_t *>(weights.scales)), reinterpret_cast<Scale *>(buffers.scales),
        buffers.accumulators, offsets, n, k, groups, meta.shape, meta.a, meta.b, meta.sa, meta.sb, meta.d,
        meta.da, meta.db, meta.dd, meta.la, meta.lb);
    if (status != cudaSuccess) return status;
    cutlass::KernelHardwareInfo hardware{};
    hardware.sm_count = smCount;
    typename Gemm::Arguments args{GemmUniversalMode::kGrouped, {groups, meta.shape, nullptr},
        {{meta.a, meta.da, meta.b, meta.db, meta.sa, meta.la, meta.sb, meta.lb}, maps, n / 16}, {{}, nullptr, nullptr, meta.d, meta.dd}, hardware};
    args.epilogue.thread.alpha = 1;
    Gemm gemm;
    CUTLASS_CHECK(gemm.initialize(args, buffers.gemm, stream));
    // The grouped scheduler reads the freshly written shapes and descriptor
    // arrays without a grid-dependency wait. Keep this edge fully ordered.
    CUTLASS_CHECK(gemm.run(stream));
    return cudaGetLastError();
}

template<class Out> cudaError_t sumGroupedRows(const float *sorted, Out *output, const int *ids, const int *offsets, const int *ranks,
                           const float *weightScales, const float *rowScales, int rows, int n, int topK, cudaStream_t stream) {
    if constexpr (std::is_same_v<Out, __nv_bfloat16>) {
        if (n % 4 == 0) {
            sumGroupedProjections<4><<<dim3(rows, (n / 4 + 127) / 128), 128, 0, stream>>>(
                sorted, output, ids, offsets, ranks, weightScales, rowScales, n / 4, topK);
            return cudaGetLastError();
        }
    }
    sumGroupedProjections<1><<<dim3(rows, (n + 255) / 256), 256, 0, stream>>>(
        sorted, output, ids, offsets, ranks, weightScales, rowScales, n, topK);
    return cudaGetLastError();
}
template cudaError_t sumGroupedRows(const float *, float *, const int *, const int *, const int *, const float *,
                                    const float *, int, int, int, cudaStream_t);
template cudaError_t sumGroupedRows(const float *, __nv_bfloat16 *, const int *, const int *, const int *, const float *,
                                    const float *, int, int, int, cudaStream_t);
} // namespace fastllm::cuda::routed_fp4
