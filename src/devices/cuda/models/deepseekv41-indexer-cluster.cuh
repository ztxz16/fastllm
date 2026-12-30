__device__ __forceinline__ unsigned V41ClusterKey(float score) {
    const unsigned bits = __float_as_uint(score);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}
// Radix-select the kth key over a cluster. Each CTA owns a contiguous interval,
// and each warp retains its keys until it emits the surviving indices in position order.
template <int C, int Threads, int Items>
__global__ void __cluster_dims__(C, 1, 1)
    V41ClusterTopK(const V41DecodeIndexDescriptor *rows, int ratio, int blockSize) {
#if __CUDA_ARCH__ >= 900
    constexpr int Warps = Threads / 32;
    auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank(), t = threadIdx.x, lane = t % 32, warp = t / 32;
    const auto &row = rows[blockIdx.x / C];
    const int n = min(row.count, (row.position + 1) / ratio), width = row.width;
    if (!width)
        return;
    const int span = (n + C - 1) / C, waves = (span + Threads - 1) / Threads;
    const int first = rank * span, stop = min(first + span, n);
    unsigned keys[Items];
#pragma unroll
    for (int i = 0; i < Items; i++) {
        const int col = first + (warp * waves + i) * 32 + lane;
        unsigned key = 0;
        if (i < waves && col < stop && (!row.useCandidates || row.candidates[col / blockSize])) {
            key = V41ClusterKey(row.scores[col]);
            if (key <= V41ClusterKey(-INFINITY))
                key = 0;
        }
        keys[i] = key;
    }
    __shared__ unsigned hist[256];
    __shared__ int warps[Warps], equal[Warps], aboveTotal, equalTotal, digit, left;
    __shared__ unsigned pivot;
    if (warp == 0) {
        const int pos = min(n - 1, ((2 * lane + 1) * n) / 64);
        unsigned sample = (n > 0 && (!row.useCandidates || row.candidates[pos / blockSize]))
                              ? V41ClusterKey(row.scores[pos])
                              : 0;
#pragma unroll
        for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
            for (int width = size / 2; width; width /= 2) {
                unsigned peer = __shfl_xor_sync(0xffffffff, sample, width);
                sample = ((lane & size) == 0) == ((lane & width) == 0) ? min(sample, peer) : max(sample, peer);
            }
        }
        int target = 31 - min(31, width * 32 / max(1, n));
        unsigned pick = __shfl_sync(0xffffffff, sample, target);
        if (!lane)
            pivot = min(65280u, unsigned(max(0, int(pick >> 16) - 128)));
    }
    __syncthreads();
    unsigned prefix = 0, mask = 0;
    int need = width;
    for (int pass = -1, shift = 24; shift >= 0; pass++) {
        if (t < 256)
            hist[t] = 0;
        if (!t) {
            digit = -1;
            left = 0;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; i++) {
            unsigned key = keys[i];
            if (key && (key & mask) == prefix) {
                const unsigned bin =
                    pass < 0 ? max(0, min(255, int(key >> 16) - int(pivot))) : ((key >> shift) & 255);
                const unsigned active = __activemask(), peers = __match_any_sync(active, bin);
                if (lane == __ffs(peers) - 1)
                    atomicAdd(hist + bin, __popc(peers));
            }
        }
        cluster.sync();
        // Each bin's count is identical on every CTA after this reduction.
        int count = 0;
        if (t < 256) {
#pragma unroll
            for (int r = 0; r < C; r++)
                count += cluster.map_shared_rank(hist, r)[255 - t];
        }
        int end = count;
#pragma unroll
        for (int j = 1; j < 32; j *= 2) {
            int x = __shfl_up_sync(0xffffffff, end, j);
            if (lane >= j)
                end += x;
        }
        if (lane == 31)
            warps[warp] = end;
        __syncthreads();
        if (t < 256) {
            for (int w = 0; w < warp; w++)
                end += warps[w];
            if (end >= need && end - count < need) {
                digit = 255 - t;
                left = need - (end - count);
                if (end == need)
                    left = 0;
            }
        }
        cluster.sync();
        const int bucket = digit, remainder = left;
        __syncthreads();
        if (bucket < 0)
            break;
        if (pass < 0) {
            if (bucket == 0 || bucket == 255)
                continue;
            prefix = (pivot + bucket) << 16;
            mask = 0xffff0000;
            shift = 8;
        } else {
            prefix |= unsigned(bucket) << shift;
            mask |= 255u << shift;
            shift -= 8;
        }
        if (!remainder || shift < 0)
            break;
        need = remainder;
    }
    int greater = 0, tied = 0;
#pragma unroll
    for (int i = 0; i < Items; i++) {
        greater += __popc(__ballot_sync(0xffffffff, keys[i] > prefix));
        tied += __popc(__ballot_sync(0xffffffff, keys[i] != 0 && keys[i] == prefix));
    }
    if (!lane) {
        warps[warp] = greater;
        equal[warp] = tied;
    }
    __syncthreads();
    if (!t) {
        int a = 0, b = 0;
        for (int w = 0; w < Warps; w++) {
            a += warps[w];
            b += equal[w];
        }
        aboveTotal = a;
        equalTotal = b;
    }
    cluster.sync();
    int allGreater = 0, before = 0, prevEqual = 0;
#pragma unroll
    for (int r = 0; r < C; r++) {
        int a = *cluster.map_shared_rank(&aboveTotal, r), b = *cluster.map_shared_rank(&equalTotal, r);
        allGreater += a;
        if (r < rank) {
            before += a;
            prevEqual += b;
        }
    }
    for (int w = 0; w < warp; w++) {
        before += warps[w];
        prevEqual += equal[w];
    }
    const int quota = max(0, width - allGreater);
    int dest = before + min(quota, prevEqual);
    const unsigned lower = (1u << lane) - 1;
#pragma unroll
    for (int i = 0; i < Items; i++) {
        unsigned same = __ballot_sync(0xffffffff, keys[i] != 0 && keys[i] == prefix);
        bool keep = keys[i] > prefix || ((same & (1u << lane)) && prevEqual + __popc(same & lower) < quota);
        unsigned take = __ballot_sync(0xffffffff, keep);
        if (keep)
            row.output[dest + __popc(take & lower)] = first + (warp * waves + i) * 32 + lane;
        dest += __popc(take);
        prevEqual += __popc(same);
    }
    if (rank == C - 1 && warp == Warps - 1)
        for (int j = dest + lane; j < width; j += 32)
            row.output[j] = -1;
    cluster.sync(); // peers may still be reading this block's shared counters
#endif
}
