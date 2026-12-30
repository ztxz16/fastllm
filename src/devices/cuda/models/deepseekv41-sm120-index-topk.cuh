namespace v41_tile_topk {
// Keep the best 512 per contiguous shard. Packed score/position pairs give a total order across shards.
constexpr int Width = 512, Tile = 1024, Threads = 256;
// Large-capacity verification graphs choose their algorithm from the live
// per-row prefix. Use a separate tile list and radix scratch: adjacent rows
// may be on opposite sides of the cutoff on the same replay.
constexpr int WideThreads = 1024, WideShard = 6144, WideList = 1024;
using Packed = unsigned long long;
template <int Workers = Threads>
__global__ __launch_bounds__(Workers) void SortShards(const V41DecodeIndexDescriptor *rows, int ratio, int blockSize, Packed *lists,
                           int blockShift, int listCap, V41TopKWorkspace radix) {
    const auto &row = rows[blockIdx.y];
    const int first = blockIdx.x * Tile, visible = min(row.count, (row.position + 1) / ratio);
    if constexpr (Workers == WideThreads) {
        if (visible > gridDim.x * Tile) {
            if (blockIdx.x < radix.parts)
                V41TopKSelect<true, 1, Workers>(nullptr, nullptr, 1, 0, 0, blockSize, blockShift, 0, ratio, 0,
                                               listCap, nullptr, rows, radix);
            return;
        }
    }
    // One CTA wins on short rows. Verification updates the visible length inside a captured graph.
    if (visible < 6144) {
        if (blockIdx.x == 0)
            V41TopKSelect<true, 0, Workers>(nullptr, nullptr, 1, 0, 0, blockSize, blockShift, 0, ratio, 0, listCap,
                                            nullptr, rows + blockIdx.y, {});
        return;
    }
    if (first >= visible)
        return;
    using Sort = cub::BlockMergeSort<unsigned, Workers, Tile / Workers, uint16_t>;
    __shared__ typename Sort::TempStorage storage;
    unsigned keys[Tile / Workers];
    uint16_t offsets[Tile / Workers];
#pragma unroll
    for (int i = 0; i < Tile / Workers; ++i) {
        const int index = first + threadIdx.x * (Tile / Workers) + i;
        unsigned key = 0;
        if (index < visible && (!row.useCandidates || row.candidates[index / blockSize])) {
            const unsigned value = V41FloatKey(row.scores[index]);
            if (value > V41FloatKey(-INFINITY))
                key = value;
        }
        keys[i] = key;
        offsets[i] = index - first;
    }
    // Stable order keeps the earliest position on score ties. Merge sort leaves
    // each thread's items contiguous; only the first half of the tile is needed.
    Sort(storage).StableSort(keys, offsets, cuda::std::greater<unsigned>{});
    Packed *out = lists + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * Width;
    const int dest = threadIdx.x * (Tile / Workers);
    if (dest < Width) {
#pragma unroll
        for (int i = 0; i < Tile / Workers; ++i)
            out[dest + i] = keys[i] ? (Packed(keys[i]) << 32) | ~unsigned(first + offsets[i]) : 0;
    }
}
constexpr int MaxShards = 24, MergeThreads = MaxShards * 32;
constexpr int Hot = 128, SampleStep = 16, Samples = Width / SampleStep;
static_assert(Samples == 32 && Tile / 32 == 32 && MaxShards <= 32);
// Keep the common prefix and one endpoint per remaining run in shared memory.
// Padding prevents a bank conflict when a warp fills one column.
struct ScoreDirectory {
    unsigned prefix[Hot][MaxShards + 1], sample[Samples][MaxShards + 1];
};
__device__ __forceinline__ int CountAbove(const ScoreDirectory &dir, const Packed *list, int shard, unsigned limit) {
    int rank = 0;
    if (dir.prefix[Hot - 1][shard] <= limit) {
#pragma unroll
        for (int step = Hot / 2; step; step /= 2)
            if (dir.prefix[rank + step - 1][shard] > limit) rank += step;
    } else {
        int run = 0;
#pragma unroll
        for (int step = Samples / 2; step; step /= 2)
            if (dir.sample[run + step - 1][shard] > limit) run += step;
        rank = run * SampleStep;
#pragma unroll
        for (int step = SampleStep / 2; step; step /= 2)
            if (unsigned(list[rank + step - 1] >> 32) > limit) rank += step;
        rank += unsigned(list[rank] >> 32) > limit;
    }
    return rank;
}
__device__ __forceinline__ int WarpPrefix(int value, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int prev = __shfl_up_sync(0xffffffff, value, step);
        if (lane >= step) value += prev;
    }
    return value;
}
template <bool Wide = false>
__global__ __launch_bounds__(MergeThreads) void MergeShards(const V41DecodeIndexDescriptor *rows, int ratio,
        int stride, const Packed *lists, V41TopKWorkspace radix) {
    const auto &row = rows[blockIdx.x];
    const int visible = min(row.count, (row.position + 1) / ratio);
    if constexpr (Wide) {
        if (visible > stride * Tile) {
            // Level two operates on compact (value, original index) lists.
            V41TopKSelect<true, 2, MergeThreads>(nullptr, nullptr, 1, 0, 0, 1, 0, 0, ratio, 0, 0,
                                                nullptr, rows, radix);
            return;
        }
    }
    if (visible < 6144) return;
    const int parts = (visible + Tile - 1) / Tile, t = threadIdx.x, lane = t % 32, part = t / 32;
    const Packed *base = lists + size_t(blockIdx.x) * stride * Width;
    __shared__ ScoreDirectory dir;
    __shared__ unsigned selected[MaxShards][Tile / 32];
    __shared__ int counts[MaxShards], offsets[MaxShards + 1];
    for (int i = t; i < parts * Hot; i += MergeThreads)
        dir.prefix[i % Hot][i / Hot] = unsigned(base[(i / Hot) * Width + i % Hot] >> 32);
    if (part < parts) {
        dir.sample[lane][part] = unsigned(base[part * Width + (lane + 1) * SampleStep - 1] >> 32);
        selected[part][lane] = 0;
    }
    __syncthreads();
    if (part < parts) {
        const Packed *mine = base + part * Width;
        int lo = 0, hi = row.width;
        // Seed the search near a typical shard's contribution. The exact search covers the entire list.
        int mid = min(hi - 1, 2 * hi / parts);
        while (lo < hi) {
            unsigned key = 0;
            if (!lane) key = mid < Hot ? dir.prefix[mid][part] : unsigned(mine[mid] >> 32);
            key = __shfl_sync(0xffffffff, key, 0);
            int better = 0;
            if (key && lane < parts) {
                // Indices in an earlier shard win every equal-score tie.
                better = lane == part ? mid : CountAbove(dir, base + lane * Width, lane, key - unsigned(lane < part));
            }
#pragma unroll
            for (int step = 16; step; step /= 2) better += __shfl_down_sync(0xffffffff, better, step);
            better = __shfl_sync(0xffffffff, better, 0);
            if (key && better < row.width) lo = mid + 1;
            else hi = mid;
            mid = (lo + hi) / 2;
        }
        if (!lane) counts[part] = lo;
        for (int i = lane; i < lo; i += 32) {
            const int pos = int(~unsigned(mine[i])) % Tile;
            atomicOr(&selected[part][pos / 32], 1u << (pos % 32));
        }
    }
    __syncthreads();
    if (!part) {
        const int end = WarpPrefix(lane < parts ? counts[lane] : 0, lane);
        if (!lane) offsets[0] = 0;
        if (lane < parts) offsets[lane + 1] = end;
    }
    __syncthreads();
    // Shards and their bitmaps are in position order, so no final radix sort is needed.
    if (part < parts) {
        unsigned mask = selected[part][lane];
        const int count = __popc(mask);
        int dest = offsets[part] + WarpPrefix(count, lane) - count;
        while (mask) {
            row.output[dest++] = part * Tile + lane * 32 + __ffs(mask) - 1;
            mask &= mask - 1;
        }
    }
    for (int i = offsets[parts] + t; i < row.width; i += MergeThreads) row.output[i] = -1;
}

} // namespace v41_tile_topk
