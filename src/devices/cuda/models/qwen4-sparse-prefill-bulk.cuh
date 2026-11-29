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
template<bool Physical = false>
__global__ void Qwen4BulkQK(const half *query, const half *key, const int *indices, half *scores, int rows,
                            int queryHeads, int groups, int length, int width, int start, uint64_t keyStride,
                            float scale, Qwen4CacheAddress address, int logicalWidth) {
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
            lane < 16 && base + lane < width ? indices[uint64_t(Physical ? local : row) * width + base + lane] : -1;
        const bool valid = Physical ? token >= 0 : unsigned(token) < unsigned(length);
        const uint64_t offset = valid ? (Physical ? (uint64_t(token) * address.heads + head) * D
                                                 : address.Offset(false, head, token, keyStride)) : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint64_t loc = __shfl_sync(0xffffffffu, offset, t);
            *reinterpret_cast<uint4 *>(&kv[warp][t][lane * 8]) =
                (mask & (1u << t)) ? *reinterpret_cast<const uint4 *>(key + loc + lane * 8)
                                   : make_uint4(0, 0, 0, 0);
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
                    __float2half_rn(mask & (1u << t) ? dots[i] * scale : (base + t < logicalWidth ? -10000.f : -INFINITY));
        }
        __syncwarp();
    }
#endif
}

// Compute PV from resolved page rows. Each warp owns 16 heads and a contiguous
// column tile. The 8x8 warp transpose converts coalesced V loads to MMA B registers.
__global__ void Qwen4PagedPrefillPV(const half *prob, const half *value, const int *physical,
        half *output, int sequence, int heads, int groups, int kvHeads, int width, int start) {
#if __CUDA_ARCH__ >= 800
    constexpr int dim = 256, columns = 16;
    const int lane = threadIdx.x & 31, g = lane / 4, pair = 2 * (lane % 4);
    const int col = (blockIdx.x * 4 + threadIdx.x / 32) * columns;
    const int local = blockIdx.y, row = start + local, tiles = (groups + 15) / 16;
    const int kv = blockIdx.z / tiles, first = kv * groups + blockIdx.z % tiles * 16;
    const int activeHeads = min(16, (kv + 1) * groups - first);
    const half *p = prob + (uint64_t(local) * heads + first) * width;
    const int *indices = physical + uint64_t(local) * width;
    float acc[columns / 8][4] = {};
    for (int k = 0; k < width; k += 16) {
        unsigned a[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = g + (j % 2) * 8;
            if (h < activeHeads)
                a[j] = *reinterpret_cast<const unsigned *>(p + uint64_t(h) * width + k + (j / 2) * 8 + pair);
        }
        const int i0 = indices[k + g], i1 = indices[k + g + 8];
        const size_t o0 = (uint64_t(unsigned(i0)) * kvHeads + kv) * dim + col + pair;
        const size_t o1 = (uint64_t(unsigned(i1)) * kvHeads + kv) * dim + col + pair;
#pragma unroll
        for (int t = 0; t < columns / 8; ++t) {
            unsigned b0 = i0 < 0 ? 0 : *reinterpret_cast<const unsigned *>(value + o0 + 8 * t);
            unsigned b1 = i1 < 0 ? 0 : *reinterpret_cast<const unsigned *>(value + o1 + 8 * t);
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b0) : "r"(b0));
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b1) : "r"(b1));
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int h = g + j * 8;
        if (h >= activeHeads) continue;
        half *out = output + (uint64_t(first + h) * sequence + row) * dim + col + pair;
#pragma unroll
        for (int t = 0; t < columns / 8; ++t)
            *reinterpret_cast<half2 *>(out + t * 8) = __floats2half2_rn(acc[t][j * 2], acc[t][j * 2 + 1]);
    }
#endif
}
