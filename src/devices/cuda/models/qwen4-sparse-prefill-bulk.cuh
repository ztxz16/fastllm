// Translate each selected logical token once for both projections. Physical
// page IDs for key and value are independent. An invalid selection stays -1.
__global__ void Qwen4ResolvePages(const int *selected, int *keyRows, int *valueRows,
                                  int count, int length, int width, int pitch, Qwen4CacheAddress address) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = i / pitch, col = i % pitch;
    const int token = col < width ? selected[uint64_t(row) * width + col] : -1;
    int k = -1, v = -1;
    if (unsigned(token) < unsigned(length)) {
        const int page = token / address.pageLen, slot = token % address.pageLen;
        k = address.keyPages[page] * address.pageLen + slot;
        v = address.valuePages[page] * address.pageLen + slot;
    }
    keyRows[i] = k;
    valueRows[i] = v;
}

// Each warp reuses one query tile across several independent sets of keys.
// One lane resolves each selected token before the warp loads its head vector.
template<bool FP8>
__global__ void Qwen4BulkQK(const half *query, const void *key, const int *indices, half *scores, int rows,
                            int queryHeads, int groups, int length, int width, int start, uint64_t keyStride,
                            float scale, Qwen4CacheAddress address) {
#if __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    constexpr int D = 256, panels = 4, pitch = D + 8, warps = 4;
    __shared__ __align__(32) half kv[warps][16][pitch];
    const int local = blockIdx.y, row = local + start, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int headTiles = (groups + 15) / 16, head = blockIdx.z / headTiles;
    const int first = head * groups + blockIdx.z % headTiles * 16;
    const int count = min(16, (head + 1) * groups - first);
    for (int i = threadIdx.x; i < 16 * D / 8; i += blockDim.x) {
        const int h = i / (D / 8), c = i % (D / 8) * 8;
        *reinterpret_cast<uint4 *>(&kv[0][h][c]) =
            h < count ? *reinterpret_cast<const uint4 *>(query + (uint64_t(first + h) * rows + row) * D + c)
                      : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q[D / 16];
#pragma unroll
    for (int d = 0; d < D / 16; ++d)
        wmma::load_matrix_sync(q[d], &kv[0][0][d * 16], pitch);
    __syncthreads();
    for (int panel = 0; panel < panels; ++panel) {
        const int base = ((blockIdx.x * panels + panel) * warps + warp) * 16;
        if (base >= width)
            break;
        const int token =
            lane < 16 && base + lane < width ? indices[uint64_t(row) * width + base + lane] : -1;
        const bool valid = unsigned(token) < unsigned(length);
        const uint64_t offset = valid ? address.Offset(false, head, token, keyStride) : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint64_t loc = __shfl_sync(0xffffffffu, offset, t);
            *reinterpret_cast<uint4 *>(&kv[warp][t][lane * 8]) = (mask & (1u << t))
                ? address.LoadVector8<FP8>(key, loc + lane * 8) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
#pragma unroll
        for (int d = 0; d < D / 16; ++d) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k;
            wmma::load_matrix_sync(k, &kv[warp][0][d * 16], pitch);
            wmma::mma_sync(acc, q[d], k, acc);
        }
        auto *dots = reinterpret_cast<float *>(kv[warp]);
        __syncwarp();
        wmma::store_matrix_sync(dots, acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int h = i / 16, t = i % 16;
            if (h < count && base + t < width)
                scores[(uint64_t(local) * queryHeads + first + h) * width + base + t] =
                    __float2half_rn(mask & (1u << t) ? dots[i] * scale : -10000.f);
        }
        __syncwarp();
    }
#endif
}

// A warp loads four resolved KV rows, eight elements per lane. FP16 can use
// cp.async on Ampere and later. FP8 stays packed until the shared-memory store.
template<int Packed>
struct Qwen4PagedKVTile {
    const void *data;
    int heads, head;
    Qwen4CacheAddress address;
    using Vector = std::conditional_t<Packed == 1, uint2, uint4>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static constexpr bool asyncCopy = Packed == 0;
#else
    static constexpr bool asyncCopy = false;
#endif
    // SM75 preserves the half subnormals used by this scaled E4M3 encoding.
    // Factor its power-of-two correction out of the inner MMA loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    static constexpr bool shifted = Packed == 1;
#else
    static constexpr bool shifted = false;
#endif

    __device__ __forceinline__ uint64_t offset(int physical) const {
        return (uint64_t(physical) * heads + head) * 256 + (threadIdx.x % 32) * 8;
    }

    __device__ __forceinline__ void prefetch(const int *indices, Vector (&regs)[4]) const {
        prefetchRows(indices + (threadIdx.x / 32) * 4, regs);
    }

    __device__ __forceinline__ void prefetchRows(const int *rows, Vector (&regs)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int physical = rows[i];
            if constexpr (Packed == 2) {
                regs[i] = physical < 0 ? make_uint4(0, 0, 0, 0) : address.Fp4Row(data, offset(physical)).Load8(0);
            } else if constexpr (Packed == 1) {
                regs[i] = physical < 0 ? make_uint2(0, 0) : *reinterpret_cast<const uint2 *>(
                    static_cast<const uint8_t *>(data) + offset(physical));
            } else {
                regs[i] = physical < 0 ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4 *>(
                    static_cast<const half *>(data) + offset(physical));
            }
        }
    }

    __device__ __forceinline__ void store(half dst[16][256], const Vector (&regs)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = (threadIdx.x / 32) * 4 + i;
            auto *out = reinterpret_cast<uint4 *>(dst[row]) + ((threadIdx.x % 32) ^ (row & 7));
            if constexpr (Packed == 1) *out = Qwen4Fp8Unpack8<shifted>(regs[i]);
            else *out = regs[i];
        }
    }

    __device__ __forceinline__ void load(const int *indices, half dst[16][256]) const {
        if constexpr (asyncCopy) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = (threadIdx.x / 32) * 4 + i;
                const int physical = indices[row];
                const half *src = static_cast<const half *>(data);
                if (physical >= 0) src += offset(physical);
                const int col = ((threadIdx.x % 32) ^ (row & 7)) * 8;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst[row][col]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                             "r"(addr), "l"(src), "r"(physical >= 0 ? 16 : 0));
            }
            asm volatile("cp.async.commit_group;");
        } else {
            Vector regs[4];
            prefetch(indices, regs);
            store(dst, regs);
        }
    }
};

// Async cp.async + ldmatrix + m16n8k16 QK kernel for D=256 paged QSA prefill.
// Splits D=256 across 4 warps (64 dims/warp => only 16 qFrag regs/thread, ~50 regs total).
// When Compact8 is true (groups <= 8), shrinks reduction scratch to 8 heads; on SM75
// (no cp.async) also uses single-buffered K/red SMEM (10 KB total -> 6 blocks/SM vs 2).
template <bool Compact8 = false, int Packed = 0>
__global__ void Qwen4BulkQKAsync(const half * __restrict__ query,
        const void * __restrict__ key, const int * __restrict__ indices,
        half * __restrict__ scores, int rows, int queryHeads, int groups,
        int width, int start, float scale, Qwen4CacheAddress address, int logicalWidth) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int D = 256;
#if __CUDA_ARCH__ >= 800
    constexpr int kStages = 2;
#else
    constexpr int kStages = Compact8 ? 1 : 2;
#endif
    using Tile = Qwen4PagedKVTile<Packed>;
    const float scoreScale = Tile::shifted ? scale * 256.0f : scale;
    constexpr int kRedHeads = Compact8 ? 8 : 16;
    __shared__ __align__(16) half kSmem[kStages][16][256];
    __shared__ float red[kStages][4][kRedHeads][16];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int pair = 2 * (lane & 3);
    const int local = blockIdx.y;
    const int row = local + start;
    const int headTiles = (groups + 15) / 16;
    const int head = blockIdx.z / headTiles;
    const int first = head * groups + (blockIdx.z % headTiles) * 16;
    const int count = min(16, (head + 1) * groups - first);
    const int blockBase = blockIdx.x * 256;
    if (blockBase >= width) return;

    // 1. Load Q[first..first+count-1, row, 0..255] into kSmem[0].
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = warp * 4 + i;
        const bool validH = (r < count);
        const int dstChunk = lane ^ (r & 7);
        const uint32_t dstAddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&kSmem[0][r][dstChunk * 8]));
        const half *srcQ = validH
            ? (query + (uint64_t(first + r) * rows + row) * D + lane * 8)
            : query;
        const int srcBytes = validH ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dstAddr), "l"(srcQ), "r"(srcBytes));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = warp * 4 + i;
        const int dstChunk = lane ^ (r & 7);
        *reinterpret_cast<uint4 *>(&kSmem[0][r][dstChunk * 8]) = (r < count)
            ? *reinterpret_cast<const uint4 *>(query + (uint64_t(first + r) * rows + row) * D + lane * 8)
            : make_uint4(0, 0, 0, 0);
    }
#endif
    __syncthreads();

    // 2. Each warp loads its 64-dim slice of Q into registers (4 x m16n8k16 A-fragments).
    unsigned qFrag[4][4];
    {
        const int rA = lane & 15;
        const int rSwiz = rA & 7;
        const int cBit = lane >> 4;
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const int kc = warp * 8 + kd * 2;
            const int cA = kc + cBit;
            const uint32_t addrA = static_cast<uint32_t>(
                __cvta_generic_to_shared(&kSmem[0][rA][(cA ^ rSwiz) * 8]));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(qFrag[kd][0]), "=r"(qFrag[kd][1]),
                           "=r"(qFrag[kd][2]), "=r"(qFrag[kd][3])
                         : "r"(addrA));
        }
    }
    __syncthreads();

    const int *rowIndices = indices + uint64_t(local) * width;
    const Tile keys{key, address.heads, head, address};
    keys.load(rowIndices + blockBase, kSmem[0]);
    if constexpr (Tile::asyncCopy) asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    const int rB = (lane & 7) + ((lane >> 4) * 8);
    const int rBSwiz = rB & 7;
    const int cBBit = (lane >> 3) & 1;

    int stage = 0;
    for (int tile = 0; tile < 16; ++tile) {
        const int base = blockBase + tile * 16;
        if (base >= width) break;
        const int nextBase = base + 16;
        const bool hasNext = (tile + 1 < 16) && (nextBase < width);
        typename Tile::Vector kPref[4];
        if (hasNext) {
            if constexpr (Tile::asyncCopy) keys.load(rowIndices + nextBase, kSmem[stage ^ 1]);
            else keys.prefetch(rowIndices + nextBase, kPref);
        }

        float acc0[4] = {};
        float acc1[4] = {};
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            const int kc = warp * 8 + kd * 2;
            const int cB = kc + cBBit;
            const uint32_t addrB = static_cast<uint32_t>(
                __cvta_generic_to_shared(&kSmem[(kStages == 1) ? 0 : stage][rB][(cB ^ rBSwiz) * 8]));
            unsigned b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrB));
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                         : "r"(qFrag[kd][0]), "r"(qFrag[kd][1]),
                           "r"(qFrag[kd][2]), "r"(qFrag[kd][3]), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                         : "r"(qFrag[kd][0]), "r"(qFrag[kd][1]),
                           "r"(qFrag[kd][2]), "r"(qFrag[kd][3]), "r"(b2), "r"(b3));
#else
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                : "r"(qFrag[kd][0]), "r"(qFrag[kd][1]), "r"(b0),
                  "r"(qFrag[kd][2]), "r"(qFrag[kd][3]), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                : "r"(qFrag[kd][0]), "r"(qFrag[kd][1]), "r"(b2),
                  "r"(qFrag[kd][2]), "r"(qFrag[kd][3]), "r"(b3));
#endif
        }

        const int curStage = (kStages == 1) ? 0 : stage;
        red[curStage][warp][g][pair] = acc0[0];
        red[curStage][warp][g][pair + 1] = acc0[1];
        red[curStage][warp][g][8 + pair] = acc1[0];
        red[curStage][warp][g][8 + pair + 1] = acc1[1];
        if constexpr (!Compact8) {
            red[curStage][warp][g + 8][pair] = acc0[2];
            red[curStage][warp][g + 8][pair + 1] = acc0[3];
            red[curStage][warp][g + 8][8 + pair] = acc1[2];
            red[curStage][warp][g + 8][8 + pair + 1] = acc1[3];
        }

        if (hasNext) {
            if constexpr (Tile::asyncCopy) asm volatile("cp.async.wait_group 0;");
            else if constexpr (kStages == 2) keys.store(kSmem[stage ^ 1], kPref);
        }
        __syncthreads();

        // Reduce across 4 warps and write FP16 scores.
        if constexpr (Compact8) {
            const int h = threadIdx.x >> 4;
            const int t = threadIdx.x & 15;
            if (h < count && base + t < width) {
                const int phys = rowIndices[base + t];
                const float dot = (red[curStage][0][h][t] + red[curStage][1][h][t]) +
                                  (red[curStage][2][h][t] + red[curStage][3][h][t]);
                scores[(uint64_t(local) * queryHeads + first + h) * width + base + t] =
                    __float2half_rn(phys >= 0 ? dot * scoreScale : (base + t < logicalWidth ? -10000.f : -INFINITY));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int idx = threadIdx.x + e * 128;
                const int h = idx >> 4;
                const int t = idx & 15;
                if (h < count && base + t < width) {
                    const int phys = rowIndices[base + t];
                    const float dot = (red[curStage][0][h][t] + red[curStage][1][h][t]) +
                                      (red[curStage][2][h][t] + red[curStage][3][h][t]);
                    scores[(uint64_t(local) * queryHeads + first + h) * width + base + t] =
                        __float2half_rn(phys >= 0 ? dot * scoreScale : (base + t < logicalWidth ? -10000.f : -INFINITY));
                }
            }
        }
        if constexpr (kStages == 1) {
            if (hasNext) {
                keys.store(kSmem[0], kPref);
                __syncthreads();
            }
        }
        stage ^= 1;
    }
#endif
}

// Coalesced full-row SMEM + ldmatrix.trans PV kernel for D=256 paged QSA prefill.
template <int Packed = 0>
__global__ void Qwen4PagedPrefillPVCoalesced(const half * __restrict__ prob,
        const void * __restrict__ value, const int * __restrict__ physical,
        half * __restrict__ output, int sequence, int heads, int groups,
        int kvHeads, int width, int start, Qwen4CacheAddress address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int dim = 256;
    using Tile = Qwen4PagedKVTile<Packed>;
    __shared__ __align__(16) half vSmem[2][16][256];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int pair = 2 * (lane & 3);
    const int local = blockIdx.y;
    const int row = start + local;
    const int tiles = (groups + 15) / 16;
    const int kv = blockIdx.z / tiles;
    const int first = kv * groups + (blockIdx.z % tiles) * 16;
    const int activeHeads = min(16, (kv + 1) * groups - first);

    const half *p = prob + (uint64_t(local) * heads + first) * width;
    const int *indices = physical + uint64_t(local) * width;

    float acc[8][4] = {};
    if (width <= 0) return;

    const Tile values{value, kvHeads, kv, address};
    // On Turing issue the page-table load before the dependent FP8 load.
    // Resolved index rows have a pitch rounded up to 16 entries.
    int4 nextIds{};
    if constexpr (Tile::shifted) {
        if (width > 16) nextIds = reinterpret_cast<const int4 *>(indices + 16)[warp];
    }
    values.load(indices, vSmem[0]);
    if constexpr (!Tile::asyncCopy) __syncthreads();
    const int rLd = lane & 15;
    const int rSwiz = rLd & 7;
    const int cBit = lane >> 4;
    int stage = 0;
    for (int k = 0; k < width; k += 16) {
        const int nextK = k + 16;
        typename Tile::Vector vPref[4];
        if constexpr (Tile::asyncCopy) {
            if (nextK < width) {
                values.load(indices + nextK, vSmem[stage ^ 1]);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
        } else if (nextK < width) {
            if constexpr (Tile::shifted) {
                const int ids[] = {nextIds.x, nextIds.y, nextIds.z, nextIds.w};
                values.prefetchRows(ids, vPref);
                if (nextK + 16 < width)
                    nextIds = reinterpret_cast<const int4 *>(indices + nextK + 16)[warp];
            } else {
                values.prefetch(indices + nextK, vPref);
            }
        }

        unsigned a[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = g + (j & 1) * 8;
            if (h < activeHeads)
                a[j] = *reinterpret_cast<const unsigned *>(
                    p + uint64_t(h) * width + k + (j >> 1) * 8 + pair);
        }

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int c0 = warp * 8 + t * 2;
            const int cLd = c0 + cBit;
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&vSmem[stage][rLd][(cLd ^ rSwiz) * 8]));
            unsigned b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[2 * t][0]), "+f"(acc[2 * t][1]),
                           "+f"(acc[2 * t][2]), "+f"(acc[2 * t][3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[2 * t + 1][0]), "+f"(acc[2 * t + 1][1]),
                           "+f"(acc[2 * t + 1][2]), "+f"(acc[2 * t + 1][3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b2), "r"(b3));
#else
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[2 * t][0]), "+f"(acc[2 * t][1]),
                  "+f"(acc[2 * t][2]), "+f"(acc[2 * t][3])
                : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(a[2]), "r"(a[3]), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[2 * t + 1][0]), "+f"(acc[2 * t + 1][1]),
                  "+f"(acc[2 * t + 1][2]), "+f"(acc[2 * t + 1][3])
                : "r"(a[0]), "r"(a[1]), "r"(b2), "r"(a[2]), "r"(a[3]), "r"(b3));
#endif
        }

        if constexpr (Tile::asyncCopy) {
            __syncthreads();
        } else if (nextK < width) {
            values.store(vSmem[stage ^ 1], vPref);
            __syncthreads();
        }
        stage ^= 1;
    }

    const int colBase = warp * 64 + pair;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h = g + j * 8;
        if (h >= activeHeads) continue;
        half *out = output + (uint64_t(first + h) * sequence + row) * dim + colBase;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            if constexpr (Tile::shifted) {
                *reinterpret_cast<half2 *>(out + u * 8) =
                    __floats2half2_rn(acc[u][j * 2] * 256.0f, acc[u][j * 2 + 1] * 256.0f);
            } else {
                *reinterpret_cast<half2 *>(out + u * 8) =
                    __floats2half2_rn(acc[u][j * 2], acc[u][j * 2 + 1]);
            }
        }
    }
#endif
}

__global__ void Qwen4FillArangeKernel(int32_t *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = i;
}
