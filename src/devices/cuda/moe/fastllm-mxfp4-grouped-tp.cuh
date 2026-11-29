// Local (EP1) expert routing for the SM120 grouped GEMMs in fastllm-mxfp4-ep-generic.cu.
namespace {
// A single token has at most one route per top-k slot. Give each slot its
// own tile and stage its input directly, including when two slots name the same expert.
__global__ void prepareSingleTpRoutes(Buffers b, Shape s) {
    const int slot = blockIdx.x, row = slot * Tile;
    const int id = expert(b, s, slot);
    if (threadIdx.x == 0) {
        const bool valid = unsigned(id) < unsigned(s.localE);
        b.positions[slot] = valid ? row : -1;
        b.layout[row] = valid ? id : 0;
        b.tasks[slot] = make_int2(slot, row);
        if (slot == 0) {
            b.counts[s.localE] = s.k;
            b.layout[-1] = s.k * Tile;
        }
    }
    for (int j = threadIdx.x; j < s.h / 16; j += blockDim.x)
        reinterpret_cast<uint4 *>(b.a + row * s.inputPitch)[j] = reinterpret_cast<const uint4 *>(b.incoming)[j];
    if (threadIdx.x < s.h / 128)
        b.sa[size_t(threadIdx.x) * s.pool + row] = reinterpret_cast<const uint32_t *>(b.incoming + s.h)[threadIdx.x];
}
// One CTA covers all 512 experts and up to 64 * top-k routes. The low
// half of each scan value counts live rows, the high half counts GEMM tiles.
__global__ void planSmallTpRoutes(Buffers b, Shape s, int routes) {
    constexpr int experts = 512, warps = experts / 32;
    __shared__ int counts[experts], warpTotals[warps], bases[experts];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    counts[t] = 0;
    __syncthreads();
    int ids[2], offsets[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int slot = i * experts + t;
        ids[i] = slot < routes ? expert(b, s, slot) : -1;
        offsets[i] = unsigned(ids[i]) < experts ? atomicAdd(&counts[ids[i]], 1) : -1;
    }
    __syncthreads();
    const int live = counts[t], tiles = (live + Tile - 1) / Tile;
    const int packed = (tiles << 16) + live;
    int sum = packed;
    for (int step = 1; step < 32; step *= 2) {
        const int previous = __shfl_up_sync(0xffffffff, sum, step);
        if (lane >= step) sum += previous;
    }
    if (lane == 31) warpTotals[warp] = sum;
    __syncthreads();
    if (!warp) {
        int total = lane < warps ? warpTotals[lane] : 0;
        for (int step = 1; step < warps; step *= 2) {
            const int previous = __shfl_up_sync(0xffffffff, total, step);
            if (lane >= step) total += previous;
        }
        if (lane < warps) warpTotals[lane] = total;
    }
    __syncthreads();
    sum += warp ? warpTotals[warp - 1] : 0;
    bases[t] = sum - packed;
    const int base = (bases[t] >> 16) * Tile;
    for (int j = 0; j < tiles; ++j) b.layout[base + j * Tile] = t;
    if (t == experts - 1) {
        b.layout[-1] = (sum >> 16) * Tile;
        b.counts[experts] = sum & 65535;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = i * experts + t;
        if (slot >= routes) break;
        int row = -1;
        if (offsets[i] >= 0) {
            const int prefix = bases[ids[i]];
            row = (prefix >> 16) * Tile + offsets[i];
            b.tasks[(prefix & 65535) + offsets[i]] = make_int2(slot, row);
        }
        b.positions[slot] = row;
    }
}
__global__ void planTpRows(Buffers b, Shape s, int routes) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= routes || b.positions[slot] < 0) return;
    const int e = expert(b, s, slot);
    const int offset = b.positions[slot];
    const int row = b.bases[e] + offset;
    b.tasks[b.bases[s.localE + e] + offset] = make_int2(slot, row);
    b.positions[slot] = row;
}

__global__ void combineTpRows(const int *positions, const float *scores, const float *products,
                              BF *output, int hidden, int topk) {
    const int token = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0;
    for (int k = 0; k < topk; ++k) {
        const int slot = token * topk + k, row = positions[slot];
        if (row >= 0) sum += float(BF(products[size_t(row) * hidden + col] * scores[slot]));
    }
    output[size_t(token) * hidden + col] = BF(sum);
}
} // namespace

struct FastllmMxfp4GroupedTp {
    Rank rank{};
    Shape shape{};
};

std::shared_ptr<FastllmMxfp4GroupedTp> FastllmCreateMxfp4GroupedTp(int device, int hidden, int intermediate,
                                                                   int experts, int topk) {
    Restore restore;
    check(cudaSetDevice(device));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 12 || prop.minor != 0 || prop.sharedMemPerBlockOptin < Smem<float> ||
        hidden != 2048 || intermediate != 512 || experts != 512 || topk != 10)
        throw std::runtime_error("ERNIE MXFP8 grouped TP requires SM120 and TP4 expert shards");
    check(cudaFuncSetAttribute(gemm<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem<float>));
    auto tp = std::make_shared<FastllmMxfp4GroupedTp>();
    auto &r = tp->rank;
    auto &s = tp->shape;
    constexpr int capacity = 256;
    const int routes = capacity * topk;
    const int pool = (routes + (Tile - 1) * experts + Tile - 1) / Tile * Tile;
    s = {hidden, intermediate, 1, experts, topk, capacity, (hidden + hidden / 32 + 8 * topk + 15) / 16 * 16,
         pool, hidden};
    auto &storage = r.storage;
    storage.device = device;
    r.sms = prop.multiProcessorCount;
    auto &b = r.b;
    b.incoming = storage.allocate<uint8_t>(size_t(capacity) * s.stride);
    b.a = r.downInput = storage.allocate<uint8_t>(size_t(pool) * hidden);
    b.sa = r.downScales = storage.allocate<uint32_t>(size_t(pool) * hidden / 128);
    b.gateUp = storage.allocate<float>(size_t(pool) * std::max(hidden, 2 * intermediate));
    b.returnRows = storage.allocate<cutlass::bfloat16_t *>(pool);
    b.counts = storage.allocate<int>(experts + 1);
    b.bases = storage.allocate<int>(2 * experts);
    b.positions = storage.allocate<int>(routes);
    b.tasks = storage.allocate<int2>(routes);
    b.layout = storage.allocate<int>(pool + 1) + 1;
    return tp;
}

void FastllmBindMxfp4GroupedTp(FastllmMxfp4GroupedTp &tp, int layer, const std::vector<uint64_t> &gateDown) {
    auto &r = tp.rank;
    const auto &s = tp.shape;
    auto &w = r.layers[layer];
    w.storage.device = r.storage.device;
    w.gate = bindProjection(w.storage, r, s, gateDown, 0, 2 * s.i, s.h, nullptr);
    w.down = bindProjection(w.storage, r, s, gateDown, 1, s.h, s.i, nullptr);
    // TP combines FC2 partials in routing order before the caller's all-reduce.
    w.down.d = tensor(r.b.gateUp, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, s.h, s.pool, s.h * 4, 32, Tile,
                      CU_TENSOR_MAP_SWIZZLE_128B);
    check(cudaStreamSynchronize(cudaStreamPerThread));
}

void FastllmRunMxfp4GroupedTp(FastllmMxfp4GroupedTp &tp, int layer, const void *input, const int32_t *ids,
                              const float *scores, void *output, int rows, float gateCap, float upCap) {
    const auto &s = tp.shape;
    auto &r = tp.rank;
    auto &b = r.b;
    const auto &w = r.layers.at(layer);
    const auto stream = cudaStreamPerThread;
    Mail local{};
    local.send = b.incoming;
    // All chunks and layers reuse the same fixed addresses in stream order, including graph replay.
    for (int first = 0; first < rows; first += s.cap) {
        const int count = std::min(rows - first, s.cap), routes = count * s.k;
        const int blocks = (routes + 255) / 256;
        const auto *weights = scores + size_t(first) * s.k;
        publish<<<count, 256, 0, stream>>>(local, s, static_cast<const BF *>(input) + size_t(first) * s.h,
                                          ids + size_t(first) * s.k, weights, count, nullptr);
        if (count == 1) {
            prepareSingleTpRoutes<<<s.k, 128, 0, stream>>>(b, s);
        } else if (count <= 64) {
            planSmallTpRoutes<<<1, 512, 0, stream>>>(b, s, routes);
            gather<<<std::min(routes, 4 * r.sms), 128, 0, stream>>>(b, s);
        } else {
            check(cudaMemsetAsync(b.counts, 0, s.localE * sizeof(int), stream));
            countRoutes<<<blocks, 256, 0, stream>>>(b, s, 0, routes);
            layout<Tile, false><<<s.localE, 32, 0, stream>>>(b, s, nullptr);
            planTpRows<<<blocks, 256, 0, stream>>>(b, s, routes);
            gather<<<4 * r.sms, 128, 0, stream>>>(b, s);
        }
        multiply<float, Tile>(r, w.gate, b.gateUp, 2 * s.i, s.h, stream, r.sms);
        activate<true><<<4 * r.sms, 256, 0, stream>>>(b, s, gateCap, upCap);
        multiply<float, Tile>(r, w.down, b.gateUp, s.h, s.i, stream, r.sms);
        combineTpRows<<<dim3((s.h + 255) / 256, count), 256, 0, stream>>>(b.positions, weights, b.gateUp,
            static_cast<BF *>(output) + size_t(first) * s.h, s.h, s.k);
        check(cudaGetLastError());
    }
}
