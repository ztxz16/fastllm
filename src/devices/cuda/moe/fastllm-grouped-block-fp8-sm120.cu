// Resident E4M3 experts with FP32 scales for 128x128 weight blocks.
// Both projections share the same compact expert order and scratch.
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "fastllm-grouped-sm120.cuh"
#include "cute/tensor.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"
#include <cuda_fp8.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>

namespace fastllm {
namespace {
using namespace cute;
using namespace cutlass;
using namespace cutlass::gemm;
using namespace fastllm::cuda::grouped_sm120;
using Fp8 = float_e4m3_t;
using Tile = Shape<_64, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using Scaling = cutlass::detail::Sm120BlockwiseScaleConfig<1, 128, 128, UMMA::Major::MN, UMMA::Major::K>;
using LayoutA = decltype(Scaling::deduce_layoutSFA());
using LayoutB = decltype(Scaling::deduce_layoutSFB());
using Epilogue = epilogue::collective::CollectiveBuilder<arch::Sm120, arch::OpClassTensorOp, Tile, Cluster,
                                                         epilogue::collective::EpilogueTileAuto, float, float, void,
                                                         layout::RowMajor *, 0, cutlass::half_t, layout::RowMajor *, 8,
                                                         epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using BaseMainloop =
    gemm::collective::CollectiveBuilder<arch::Sm120, arch::OpClassTensorOp, Fp8,
                                        cute::tuple<layout::RowMajor *, LayoutA *>, 16, Fp8,
                                        cute::tuple<layout::ColumnMajor *, LayoutB *>, 16, float, Tile, Cluster,
                                        gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
                                        KernelTmaWarpSpecializedBlockwisePingpongSm120>::CollectiveOp;
// Persistent CTAs may issue loads for the next expert while an earlier
// expert is still in flight. Bind each expert to immutable input tensor maps.
struct Mainloop : BaseMainloop {
    using Maps = cute::tuple<TmaDescriptor *, TmaDescriptor *>;
    template <class Problem> static size_t get_workspace_size(const Problem &problem, const Arguments &, int) {
        return size_t(problem.num_groups) * 2 * sizeof(TmaDescriptor);
    }
    CUTLASS_DEVICE Maps tensormaps_init(const Params &, TensorMapStorage &, int, int) { return {nullptr, nullptr}; }
    template <class Problem>
    CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage &, const Params &params, Maps &maps, const Problem &,
                                                  int group) {
        auto *pair = reinterpret_cast<TmaDescriptor *>(params.tensormaps) + 2 * group;
        maps = Maps(pair, pair + 1);
    }
    CUTLASS_DEVICE void tensormaps_cp_fence_release(TensorMapStorage &, const Maps &) {}
};
using Kernel = kernel::GemmUniversal<GroupProblemShape<Shape<int, int, int>>, Mainloop, Epilogue>;
using Gemm = device::GemmUniversalAdapter<Kernel>;
using Meta = Metadata<Gemm>;

struct Workspace {
    char *base;
    size_t bytes = 0;
    template <class T> T *take(size_t n) {
        auto *p = base ? reinterpret_cast<T *>(base + bytes) : nullptr;
        bytes += (sizeof(T) * n + 255) / 256 * 256;
        return p;
    }
    int *offsets, *ranks, *sortedRows, *orderedRoutes;
    int experts;
    Fp8 *codes;
    float *scales;
    cutlass::half_t *projected;
    void *metadata[2], *gemm[2];
    Workspace(void *ptr, int routes, int experts, int h, int i, Scratch sizes)
        : base(static_cast<char *>(ptr)), experts(experts) {
        offsets = take<int>(experts + 1);
        ranks = take<int>(routes);
        sortedRows = take<int>(routes);
        orderedRoutes = take<int>(routes);
        size_t padded = routes + size_t(4) * experts;
        codes = take<Fp8>(padded * std::max(h, i));
        scales = take<float>(padded * (std::max(h, i) / 128));
        projected = take<cutlass::half_t>(padded * std::max(h, 2 * i));
        for (int p = 0; p < 2; ++p) {
            metadata[p] = take<char>(sizes.metadata);
            gemm[p] = take<char>(sizes.gemm);
        }
    }
};

// Align the start and leading scale dimension for vector loads, independently
// of the distribution of routes. The final output uses original top-k order.
__device__ int firstRow(const int *offsets, int e) {
    return (offsets[e] + 3 * e + 3) & ~3;
}
__device__ int scaleStride(const int *offsets, int e) {
    return (offsets[e + 1] - offsets[e] + 3) & ~3;
}

struct Projection {
    uint8_t **weights;
    float **scales;
    int n, k;
};

// One warp per projection sets up the entire expert, including its immutable
// TMA maps. Empty experts have a valid zero-row problem and get no tiles.
__global__ void prepareExperts(Workspace w, Meta gateMeta, Meta downMeta, Projection gate, Projection down,
                               CUTLASS_GRID_CONSTANT const BaseMainloop::Params gateParams,
                               CUTLASS_GRID_CONSTANT const BaseMainloop::Params downParams) {
    int e = blockIdx.x, p = threadIdx.x / 32, lane = threadIdx.x % 32;
    Projection op = p ? down : gate;
    const auto &params = p ? downParams : gateParams;
    auto &meta = p ? downMeta : gateMeta;
    const int m = w.offsets[e + 1] - w.offsets[e], start = firstRow(w.offsets, e);
    const int n = op.n, k = op.k;
    auto shape = make_shape(m, n, k);
    if (lane == 0) {
        meta.shape[e] = shape;
        meta.a[e] = w.codes + size_t(start) * k;
        meta.b[e] = reinterpret_cast<const Fp8 *>(op.weights[e]);
        meta.d[e] = w.projected + size_t(start) * n;
        meta.sa[e] = w.scales + size_t(start) * (k / 128);
        meta.sb[e] = op.scales[e];
        meta.da[e] = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideA{}, make_shape(m, k, 1));
        meta.db[e] = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideB{}, make_shape(n, k, 1));
        meta.dd[e] = cutlass::make_cute_packed_stride(typename Kernel::InternalStrideD{}, make_shape(m, n, 1));
        meta.la[e] = Scaling::tile_atom_to_shape_SFA(make_shape(scaleStride(w.offsets, e), n, k, 1));
        meta.lb[e] = Scaling::tile_atom_to_shape_SFB(make_shape(m, n, k, 1));
    }
    if (!m)
        return;
    __syncwarp();
    __shared__ BaseMainloop::TensorMapStorage shared[2];
    BaseMainloop builder;
    auto maps = builder.tensormaps_init(params, shared[p], 1, 2 * e);
    builder.tensormaps_perform_update(shared[p], params, maps, append<4>(shape, 1), e);
    __syncwarp();
    builder.tensormaps_cp_fence_release(shared[p], maps);
}

// A warp quantizes one 128-value block. Input blocks are quantized once per
// token and written to each expert in sorted order. Intermediate blocks
// already belong to one expert, and include its route weight in the scale.
__device__ uint32_t packBlock(float4 v, float &scale) {
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int d = 16; d; d /= 2)
        a = fmaxf(a, __shfl_xor_sync(~0u, a, d));
    scale = fmaxf(a, 1e-10f) * (1.f / 448.f);
    float inv = 1.f / scale;
    return __nv_fp8x4_e4m3(make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv)).__x;
}

template <class T> __global__ void packInputs(Workspace w, const T *input, const int *ids, int top, int k) {
    int token = blockIdx.x, lane = threadIdx.x % 32;
    int g = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
    if (g >= k / 128)
        return;
    int col = g * 128 + lane * 4;
    float scale;
    const T *src = input + size_t(token) * k + col;
    float4 values;
    if constexpr (std::is_same_v<T, float>) {
        values = *reinterpret_cast<const float4 *>(src);
    } else {
        const auto *pairs = reinterpret_cast<const half2 *>(src);
        float2 lo = __half22float2(pairs[0]), hi = __half22float2(pairs[1]);
        values = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    uint32_t q = packBlock(values, scale);
    for (int j = 0; j < top; ++j) {
        int route = token * top + j, e = ids[route];
        if (unsigned(e) >= unsigned(w.experts)) {
            if (g == 0 && lane == 0)
                w.sortedRows[route] = -1;
            continue;
        }
        int base = firstRow(w.offsets, e), rank = w.ranks[route];
        if (g == 0 && lane == 0) {
            w.sortedRows[route] = base + rank;
            w.orderedRoutes[w.offsets[e] + rank] = route;
        }
        *reinterpret_cast<uint32_t *>(w.codes + size_t(base + rank) * k + col) = q;
        if (lane == 0)
            w.scales[size_t(base) * (k / 128) + size_t(g) * scaleStride(w.offsets, e) + rank] = scale;
    }
}

__global__ void packActivation(Workspace w, const int *ids, const float *scores, int k) {
    if (blockIdx.x >= w.offsets[w.experts])
        return;
    int route = w.orderedRoutes[blockIdx.x], e = ids[route];
    int base = firstRow(w.offsets, e), rank = w.ranks[route], row = base + rank, lane = threadIdx.x % 32;
    const half *gu = reinterpret_cast<const half *>(w.projected) + size_t(row) * (2 * k);
    for (int g = threadIdx.x / 32; g < k / 128; g += blockDim.x / 32) {
        int col = g * 128 + lane * 4;
        uint2 gate = *reinterpret_cast<const uint2 *>(gu + col);
        uint2 up = *reinterpret_cast<const uint2 *>(gu + k + col);
        float4 v;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __half2float(reinterpret_cast<const half *>(&gate)[j]);
            (&v.x)[j] = (x / (1.f + __expf(-x))) * __half2float(reinterpret_cast<const half *>(&up)[j]);
        }
        float scale;
        *reinterpret_cast<uint32_t *>(w.codes + size_t(row) * k + col) = packBlock(v, scale);
        if (lane == 0)
            w.scales[size_t(base) * (k / 128) + size_t(g) * scaleStride(w.offsets, e) + rank] = scale * scores[route];
    }
}

template <int StaticTop, class T> __global__ void sumRoutes(Workspace w, T *out, int top, int n) {
    int token = blockIdx.x, col = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (col >= n)
        return;
    float acc[8]{};
    const int count = StaticTop ? StaticTop : top;
    for (int j = 0; j < count; ++j) {
        int row = w.sortedRows[token * count + j];
        if (row < 0)
            continue;
        uint4 packed = *reinterpret_cast<const uint4 *>(w.projected + size_t(row) * n + col);
#pragma unroll
        for (int c = 0; c < 8; ++c)
            acc[c] += __half2float(reinterpret_cast<const half *>(&packed)[c]);
    }
    T *dst = out + size_t(token) * n + col;
    if constexpr (std::is_same_v<T, float>) {
        reinterpret_cast<float4 *>(dst)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4 *>(dst)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<half2 *>(dst)[j] = __floats2half2_rn(acc[2 * j], acc[2 * j + 1]);
    }
}

bool initialize(Gemm &gemm, const Workspace &w, int p, int groups, const KernelHardwareInfo &hw, cudaStream_t stream) {
    Meta meta(w.metadata[p], groups);
    Gemm::Arguments args{GemmUniversalMode::kGrouped,
                         {groups, meta.shape, nullptr},
                         {meta.a, meta.da, meta.b, meta.db, meta.sa, meta.la, meta.sb, meta.lb},
                         {{}, nullptr, nullptr, meta.d, meta.dd},
                         hw};
    args.epilogue.thread.alpha = 1.f;
    return gemm.initialize(args, w.gemm[p], stream) == cutlass::Status::kSuccess;
}

void project(Gemm &gemm, cudaStream_t stream) {
    auto status = gemm.run(stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("SM120 grouped block FP8 projection: ") + cutlassGetStatusString(status));
}

bool packedRows(const Data &data) {
    return data.strides.back() == 1 && (data.dims.size() == 1 || data.strides[0] == data.dims[1]);
}

// A capture may reuse only a preallocated buffer of the requested type.
bool prepareBuffer(Data &buffer, const Data &input, DataType type, const std::vector<int> &dims, size_t elements, bool capturing) {
    const size_t bytes = elements * (type == FLOAT16 ? sizeof(half) : sizeof(float));
    const bool resident = buffer.dataType == type && buffer.dataDevice == CUDA && buffer.cudaData;
    if (buffer.isFake)
        return resident && buffer.dims == dims && packedRows(buffer);
    if (!buffer.expansionDims.empty() && (!resident || buffer.dims != dims || !packedRows(buffer)))
        return false;
    if (capturing && (!resident || buffer.expansionSize < elements || buffer.expansionBytes < bytes))
        return false;
    if (!resident && (buffer.expansionSize || buffer.cudaData || buffer.cpuData))
        buffer.FreeSpace();
    buffer.dataDevice = input.dataDevice;
    buffer.dataDeviceIds = input.dataDeviceIds;
    buffer.dataType = type;
    buffer.Resize(dims);
    buffer.Allocate(false);
    return buffer.cudaData && buffer.expansionBytes >= bytes && buffer.expansionSize >= elements;
}
} // namespace

bool RunCudaGroupedBlockFp8Moe(const Data &input, const Data &indices, const Data &scores, Data &scratch, Data &output,
                               Data **weights, int count) {
    int rows = input.dims[0], hidden = input.dims[1], inter = weights[3]->dims[1];
    int top = indices.dims[1], experts = count / 2 - 1;
    if ((input.dataType != FLOAT16 && input.dataType != FLOAT32) || hidden % 128 || inter % 128 ||
        weights[2]->blockM != 128 || weights[2]->blockK != 128 ||
        weights[3]->blockM != 128 || weights[3]->blockK != 128)
        return false;
    if (!packedRows(input) || !packedRows(indices) || !packedRows(scores) ||
        reinterpret_cast<uintptr_t>(input.cudaData) % alignof(float4))
        return false;
    const bool capturing = FastllmCudaGraphIsCapturingFast();
    if (input.dataType == FLOAT16 && capturing) return false;
    CudaIndexedMoeSlots slots{};
    if (!GetCudaVectorizedFp8MoeSlots(weights, count, slots))
        return false;
    KernelHardwareInfo hw{};
    hw.device_id = FastllmCudaGetDevice();
    if (cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, hw.device_id) != cudaSuccess)
        return false;
    auto sizes = Meta::scratchSize(experts, hw.sm_count);
    // Bound the temporary projected rows for long prompts. Only tile the row dimension.
    constexpr size_t scratchBudget = size_t(448) << 20;
    const int64_t maxRoutes = std::numeric_limits<int>::max() - 4LL * experts;
    if (maxRoutes < top)
        return false;
    int chunk = std::min<int64_t>(rows, maxRoutes / top);
    auto workspaceBytes = [&](int tokens) {
        return Workspace(nullptr, tokens * top, experts, hidden, inter, sizes).bytes;
    };
    if (workspaceBytes(chunk) > scratchBudget) {
        // Use the actual aligned layout for both sizing and binding.
        int lo = 0, hi = chunk;
        while (hi - lo > 1) {
            int mid = lo + (hi - lo) / 2;
            if (workspaceBytes(mid) <= scratchBudget)
                lo = mid;
            else
                hi = mid;
        }
        chunk = lo;
    }
    if (!chunk)
        return false;
    // Reserve the required output before lending spare prefill space to scratch.
    // The ordinary MoE fallback can reuse this output if even one row will not fit.
    if (!prepareBuffer(output, input, input.dataType, input.dims, size_t(rows) * hidden, capturing)) return false;
    auto release = [](void *p) { TryFreeCudaWorkspaceAfterStream(p, cudaStreamPerThread); };
    std::unique_ptr<void, decltype(release)> lease(nullptr, release);
    void *storage = nullptr;
    if (input.dataType == FLOAT16) {
        // The eager half path may borrow prefill memory, never grow the serving pool.
        const auto &arena = CurrentPrefillWorkspace();
        while (chunk > 0) {
            size_t bytes = workspaceBytes(chunk);
            storage = TryAllocatePrefillTemporary(hw.device_id, bytes);
            if (!storage && arena && arena->Device() == hw.device_id)
                storage = AllocateCudaWorkspace(arena, bytes, false);
            if (storage) break;
            chunk /= 2;
        }
        if (!storage) return false;
        lease.reset(storage);
    } else {
        const int words = int(workspaceBytes(chunk) / sizeof(float));
        if (!prepareBuffer(scratch, input, FLOAT32, {words}, words, capturing)) return false;
        storage = scratch.cudaData;
    }
    if (reinterpret_cast<uintptr_t>(storage) % alignof(TmaDescriptor) ||
        reinterpret_cast<uintptr_t>(output.cudaData) % alignof(float4))
        return false;
    Workspace w(storage, chunk * top, experts, hidden, inter, sizes);
    auto stream = cudaStreamPerThread;
    Gemm gate, down;
    if (!initialize(gate, w, 0, experts, hw, stream) || !initialize(down, w, 1, experts, hw, stream))
        return false;
    for (int begin = 0; begin < rows;) {
        int m = std::min(chunk, rows - begin), routes = m * top;
        const int *ids = static_cast<const int *>(indices.cudaData) + size_t(begin) * top;
        auto status = cuda::routed_fp4::planGroupedRows(ids, w.offsets, w.ranks, experts, routes, stream);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        prepareExperts<<<experts, 64, 0, stream>>>(w, Meta(w.metadata[0], experts), Meta(w.metadata[1], experts),
                                                   {slots.gate, slots.gateScales, 2 * inter, hidden},
                                                   {slots.down, slots.downScales, hidden, inter},
                                                   gate.params().mainloop, down.params().mainloop);
        const dim3 grid(m, (hidden + 1023) / 1024);
        const size_t offset = size_t(begin) * hidden;
        auto runChunk = [&](const auto *src, auto *dst) {
            packInputs<<<grid, 256, 0, stream>>>(w, src + offset, ids, top, hidden);
            project(gate, stream);
            packActivation<<<routes, 128, 0, stream>>>(
                w, ids, static_cast<const float *>(scores.cudaData) + size_t(begin) * top, inter);
            project(down, stream);
            if (top == 8)
                sumRoutes<8><<<grid, 128, 0, stream>>>(w, dst + offset, top, hidden);
            else
                sumRoutes<0><<<grid, 128, 0, stream>>>(w, dst + offset, top, hidden);
        };
        if (input.dataType == FLOAT16)
            runChunk(static_cast<const half *>(input.cudaData), static_cast<half *>(output.cudaData));
        else
            runChunk(static_cast<const float *>(input.cudaData), static_cast<float *>(output.cudaData));
        begin += m;
    }
    return true;
}
} // namespace fastllm
