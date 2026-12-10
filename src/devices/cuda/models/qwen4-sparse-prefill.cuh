// Indexed FP16 attention. A tile shares one KV head among up to 16 query
// heads. Device KV is read in place; host-backed prefill reads a shared staging
// buffer without changing the selected tokens or FP16 arithmetic boundaries.
template <bool DECODE = false, bool STAGED = false>
__global__ void Qwen4SparseQK(const half *query, const half *key, const int32_t *indices,
                              half *scores, int sequence, int queryHeads, int groups, int length,
                              int dim, int width, int rowStart, uint64_t keyStride, float scale,
                              Qwen4CacheAddress address, const int32_t *decodeMeta = nullptr,
                              const half *staged = nullptr) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char shared[];
    auto *q = reinterpret_cast<half *>(shared);
    const int pitch = dim + 8;
    auto *k = q + 16 * pitch;
    auto *dots = reinterpret_cast<float *>(k + 64 * pitch);
    const int row = DECODE ? 0 : blockIdx.y + rowStart;
    if (decodeMeta) length = decodeMeta[0] + row + 1;
    const int headTiles = (groups + 15) / 16;
    const int kvHead = blockIdx.z / headTiles;
    const int firstHead = kvHead * groups + (blockIdx.z % headTiles) * 16;
    const int heads = min(16, kvHead * groups + groups - firstHead);
    for (int i = threadIdx.x; i < 16 * (dim / 8); i += blockDim.x) {
        const int h = i / (dim / 8), col = (i % (dim / 8)) * 8;
        *reinterpret_cast<uint4 *>(q + h * pitch + col) =
            h < heads ? *reinterpret_cast<const uint4 *>(
                            query + (uint64_t(firstHead + h) * sequence + row) * dim + col)
                      : make_uint4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < 64 * (dim / 8); i += blockDim.x) {
        const int tileRow = i / (dim / 8), col = (i % (dim / 8)) * 8;
        const int selected = blockIdx.x * 64 + tileRow;
        const int token = selected < width ? indices[uint64_t(row) * width + selected] : -1;
        *reinterpret_cast<uint4 *>(k + tileRow * pitch + col) =
            token >= 0 && token < length
                ? address.LoadHalf8<STAGED>(false, STAGED ? staged : key, kvHead, token, keyStride, col)
                : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int col = 0; col < dim; col += 16) {
        wmma::load_matrix_sync(a, q + col, pitch);
        wmma::load_matrix_sync(b, k + warp * 16 * pitch + col, pitch);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(dots + warp * 256, c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int h = i / 16, selected = blockIdx.x * 64 + warp * 16 + i % 16;
        if (h < heads && selected < width) {
            const int token = indices[uint64_t(row) * width + selected];
            scores[(uint64_t(blockIdx.y) * queryHeads + firstHead + h) * width + selected] =
                __float2half_rn(token >= 0 && token < length ? dots[warp * 256 + i] * scale
                                                             : (DECODE && !address.fp8 && !address.fp4Blocks ? 0.0f : -10000.0f));
        }
    }
#endif
}

template <bool DECODE = false, typename Output = half, bool STAGED = false, bool BATCHED_SPLIT = false>
__global__ void Qwen4SparsePV(const half *probabilities, const half *value, const int32_t *indices,
                              Output *output, int sequence, int queryHeads, int groups, int length,
                              int dim, int width, int rowStart, uint64_t valueStride,
                              Qwen4CacheAddress address, const int32_t *decodeMeta = nullptr,
                              const half *staged = nullptr) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ __align__(32) half p[16 * 24], v[16 * 72];
    __shared__ __align__(32) float result[4 * 16 * 16];
    const int splits = (width + 127) / 128;
    const int localRow = BATCHED_SPLIT ? blockIdx.y / splits : blockIdx.y;
    const int row = DECODE ? 0 : localRow + rowStart;
    if (decodeMeta) length = decodeMeta[0] + row + 1;
    const int headTiles = (groups + 15) / 16;
    const int kvHead = blockIdx.z / headTiles;
    const int firstHead = kvHead * groups + (blockIdx.z % headTiles) * 16;
    const int heads = min(16, kvHead * groups + groups - firstHead);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    // Decode splits the selected tokens across CTAs. Prefill has enough query
    // rows to keep the GPU busy and retains its original accumulation order.
    const int begin = BATCHED_SPLIT ? (blockIdx.y % splits) * 128 : DECODE ? blockIdx.y * 128 : 0;
    const int end = (DECODE || BATCHED_SPLIT) ? min(width, begin + 128) : width;
    for (int selected = begin; selected < end; selected += 16) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const int h = i / 16, column = selected + i % 16;
            p[h * 24 + i % 16] =
                h < heads && column < width
                    ? probabilities[(uint64_t(DECODE ? 0 : localRow) * queryHeads + firstHead + h) * width +
                                    column]
                    : half(0);
        }
        for (int i = threadIdx.x; i < 16 * 8; i += blockDim.x) {
            const int column = blockIdx.x * 64 + (i % 8) * 8;
            const int index = selected + i / 8;
            const int token = index < width ? indices[uint64_t(row) * width + index] : -1;
            *reinterpret_cast<uint4 *>(v + (i / 8) * 72 + (i % 8) * 8) =
                column < dim && token >= 0 && token < length
                    ? address.LoadHalf8<STAGED>(true, STAGED ? staged : value, kvHead, token, valueStride, column)
                    : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        wmma::load_matrix_sync(a, p, 24);
        wmma::load_matrix_sync(b, v + warp * 16, 72);
        wmma::mma_sync(c, a, b, c);
        __syncthreads();
    }
    wmma::store_matrix_sync(result + warp * 256, c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int h = i / 16, col = blockIdx.x * 64 + warp * 16 + i % 16;
        if (h < heads && col < dim) {
            const uint64_t offset = (DECODE || BATCHED_SPLIT)
                ? (uint64_t(blockIdx.y) * queryHeads + firstHead + h) * dim + col
                : (uint64_t(firstHead + h) * sequence + row) * dim + col;
            output[offset] = Output(result[warp * 256 + i]);
        }
    }
#endif
}

__global__ void Qwen4SparseDecodeReduce(const float *partials, half *output, int count, int splits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float sum = 0;
        for (int split = 0; split < splits; ++split)
            sum += partials[uint64_t(split) * count + i];
        output[i] = __float2half_rn(sum);
    }
}

// Row chunks only bound physical launch dimensions; output keeps head-major
// model layout and all requests' sequence rows remain independent.
__global__ void Qwen4SparseBatchReduce(const float *partials,half *output,
        int count,int splits,int sequence,int rows,int first,int dim) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
        i<uint64_t(rows)*count;i+=uint64_t(gridDim.x)*blockDim.x) {
        const int row=i/count,element=i%count;
        float sum=0;
        for(int split=0;split<splits;++split)sum+=partials[(uint64_t(row)*splits+split)*count+element];
        const int head=element/dim,column=element%dim;
        output[(uint64_t(head)*sequence+first+row)*dim+column]=__float2half_rn(sum);
    }
}


// Fused SM70 WMMA Flash-Sparse QSA Prefill (D=256, GQA<=16, Bc=32).
// Eliminates scores HBM traffic and FastllmCudaSoftmax while reaching 3 blocks/SM
// (24 warps/SM, 27.3 KB static SMEM) and L2 KV reuse across adjacent query rows.
template <bool FP8 = false>
__global__ __launch_bounds__(256) void Qwen4SparseFlashSm70(
        const half * __restrict__ query, const void * __restrict__ key,
        const void * __restrict__ value, const int32_t * __restrict__ indices,
        half * __restrict__ output, int sequence, int queryHeads, int groups,
        int length, int width, uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address, const int32_t *pagePlanCounts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    if (pagePlanCounts && pagePlanCounts[blockIdx.x / 8] >= 0) return;
    __shared__ __align__(32) half shQ[16][264];
    __shared__ __align__(32) union {
        half kv[32][264];
        float qkPart[4][16][36];
        float pvOut[16][260];
    } shBuf;
    __shared__ __align__(32) half shP[16][40];
    __shared__ float shAlpha[16];
    __shared__ uint64_t shOffK[32];
    __shared__ uint64_t shOffV[32];
    __shared__ int8_t shValid[32];

    const int row = blockIdx.x;
    const int headTiles = (groups + 15) / 16;
    const int kvHead = blockIdx.y / headTiles;
    const int firstHead = kvHead * groups + (blockIdx.y % headTiles) * 16;
    const int activeHeads = min(16, (kvHead + 1) * groups - firstHead);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int myH = tid >> 4;
    const int mySub = tid & 15;
    const int myCol = mySub * 16;

    // Load Q[activeHeads, 256] once for all selected KV tiles.
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i = tid + s * 256;
        const int h = i >> 5, c = (i & 31) << 3;
        *reinterpret_cast<uint4 *>(&shQ[h][c]) =
            h < activeHeads ? *reinterpret_cast<const uint4 *>(query + (uint64_t(firstHead + h) * sequence + row) * 256 + c)
                            : make_uint4(0, 0, 0, 0);
    }

    float accO[16] = {};
    float rowMax = -1.0e38f;
    float rowSum = 0.0f;
    const int32_t *rowIdx = indices + uint64_t(row) * width;
    __syncthreads();

    for (int kBase = 0; kBase < width; kBase += 32) {
        if (tid < 32) {
            const int sel = kBase + tid;
            if (sel >= width) {
                shValid[tid] = -1;
                shOffK[tid] = 0;
                shOffV[tid] = 0;
            } else {
                const int tok = rowIdx[sel];
                if (tok >= 0 && tok < length) {
                    shValid[tid] = 1;
                    shOffK[tid] = address.Offset(false, kvHead, tok, keyStride);
                    shOffV[tid] = address.Offset(true, kvHead, tok, valueStride);
                } else {
                    shValid[tid] = 0;
                    shOffK[tid] = 0;
                    shOffV[tid] = 0;
                }
            }
        }
        __syncthreads();

        // Load K[32, 256] into shared memory.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 5, c = (i & 31) << 3;
            *reinterpret_cast<uint4 *>(&shBuf.kv[r][c]) = shValid[r] == 1
                ? address.LoadVector8<FP8>(key, shOffK[r] + c) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // QK WMMA: 2 warps along N (32 keys) x 4 warps along K (256 dims).
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qc;
            wmma::fill_fragment(qc, 0.0f);
            const int nTile = warp & 1;
            const int kTile = warp >> 1;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int col = kTile * 64 + d * 16;
                wmma::load_matrix_sync(qa, &shQ[0][col], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[nTile * 16][col], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            __syncthreads();
            wmma::store_matrix_sync(&shBuf.qkPart[kTile][0][nTile * 16], qc, 36, wmma::mem_row_major);
        }
        __syncthreads();

        // Online softmax across 32 keys (16 half-warp lanes per query head, 2 keys/lane).
        {
            const int c0 = mySub, c1 = mySub + 16;
            auto getScore = [&](int c) -> float {
                const int8_t v = shValid[c];
                if (v == 1) {
                    const float dot = (shBuf.qkPart[0][myH][c] + shBuf.qkPart[1][myH][c]) +
                                      (shBuf.qkPart[2][myH][c] + shBuf.qkPart[3][myH][c]);
                    return __half2float(__float2half_rn(dot * scale));
                }
                return v == 0 ? -10000.0f : -1.0e38f;
            };
            const float s0 = getScore(c0);
            const float s1 = getScore(c1);
            float tMax = fmaxf(s0, s1);
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) tMax = fmaxf(tMax, __shfl_xor_sync(0xffffffffu, tMax, d));
            const float newMax = fmaxf(rowMax, tMax);
            const float alpha = (rowMax <= -1.0e30f || newMax <= -1.0e30f) ? 0.0f : __expf(rowMax - newMax);
            const float p0 = (shValid[c0] >= 0 && newMax > -1.0e30f) ? __expf(s0 - newMax) : 0.0f;
            const float p1 = (shValid[c1] >= 0 && newMax > -1.0e30f) ? __expf(s1 - newMax) : 0.0f;
            float tSum = p0 + p1;
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) tSum += __shfl_xor_sync(0xffffffffu, tSum, d);
            rowSum = rowSum * alpha + tSum;
            rowMax = newMax;
            if (mySub == 0) shAlpha[myH] = alpha;
            shP[myH][c0] = __float2half_rn(p0);
            shP[myH][c1] = __float2half_rn(p1);
        }
        __syncthreads();

        // Load V[32, 256] into shared memory.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 5, c = (i & 31) << 3;
            *reinterpret_cast<uint4 *>(&shBuf.kv[r][c]) = shValid[r] == 1
                ? address.LoadVector8<FP8>(value, shOffV[r] + c) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // PV WMMA: 8 warps each own 32 columns (2x 16x16 tiles) of D=256.
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oc0, oc1;
            wmma::fill_fragment(oc0, 0.0f);
            wmma::fill_fragment(oc1, 0.0f);
            const int col0 = warp * 32;
#pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                wmma::load_matrix_sync(pa, &shP[0][ks], 40);
                wmma::load_matrix_sync(vb0, &shBuf.kv[ks][col0], 264);
                wmma::load_matrix_sync(vb1, &shBuf.kv[ks][col0 + 16], 264);
                wmma::mma_sync(oc0, pa, vb0, oc0);
                wmma::mma_sync(oc1, pa, vb1, oc1);
            }
            __syncthreads();
            wmma::store_matrix_sync(&shBuf.pvOut[0][col0], oc0, 260, wmma::mem_row_major);
            wmma::store_matrix_sync(&shBuf.pvOut[0][col0 + 16], oc1, 260, wmma::mem_row_major);
        }
        __syncthreads();

        // Rescale and accumulate into register tile accO[16].
        const float a = shAlpha[myH];
        const float4 *pvPtr = reinterpret_cast<const float4 *>(&shBuf.pvOut[myH][myCol]);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float4 pv = pvPtr[v];
            accO[v * 4 + 0] = fmaf(accO[v * 4 + 0], a, pv.x);
            accO[v * 4 + 1] = fmaf(accO[v * 4 + 1], a, pv.y);
            accO[v * 4 + 2] = fmaf(accO[v * 4 + 2], a, pv.z);
            accO[v * 4 + 3] = fmaf(accO[v * 4 + 3], a, pv.w);
        }
        __syncthreads();
    }

    if (myH < activeHeads) {
        const float inv = rowSum > 0.0f ? (1.0f / rowSum) : 0.0f;
        half2 outVec[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            outVec[v] = __floats2half2_rn(accO[v * 2] * inv, accO[v * 2 + 1] * inv);
        }
        half *dst = output + (uint64_t(firstHead + myH) * sequence + row) * 256 + myCol;
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(&outVec[0]);
        *reinterpret_cast<uint4 *>(dst + 8) = *reinterpret_cast<const uint4 *>(&outVec[4]);
    }
#endif
}


// Phase 1 of SM70 multi-query page4 sparse FlashAttention:
// Groups Bq=8 consecutive queries and unions their selected KV tokens into
// compact 4-token page4 entries (pageId + 4x8-bit per-token query mask).
// 100% bit-exact for arbitrary index patterns (including unaligned tail tokens).
__global__ __launch_bounds__(256) void Qwen4SparsePage4PlanSm70(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int numPages, int maxPlanPages,
        int32_t * __restrict__ overflowGroups = nullptr,
        int32_t * __restrict__ overflowCount = nullptr) {
    constexpr int kWindowPages = 16384;
    extern __shared__ uint32_t shMask[];
    __shared__ int shWarpCount[8];
    __shared__ int shWarpOff[8];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) shTotal = 0;
    const int row = g * 8 + warp;
    const int32_t *rowIdx = (row < rows) ? (indices + uint64_t(row) * width) : nullptr;
    const int vec4 = width >> 2;
    const uint32_t fullMask = 0x01010101u << warp;
    const int tail = (vec4 << 2) + lane;

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;

    // Process arbitrary context lengths in fixed 64 KB (16,384-page) windows
    // with 2-barrier bank-conflict-free contiguous-chunk compaction.
    for (int wStart = 0; wStart < numPages; wStart += kWindowPages) {
        const int wLen = min(kWindowPages, numPages - wStart);
        const int wEnd = wStart + wLen;

        const int wVec4 = wLen >> 2;
        uint4 *shMask4 = reinterpret_cast<uint4 *>(shMask);
        for (int i = tid; i < wVec4; i += 256) {
            shMask4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int wTail = (wVec4 << 2) + tid;
        if (wTail < wLen) {
            shMask[wTail] = 0u;
        }
        __syncthreads();

        // Each warp scans 1 query row of the 8-query group.
        bool repeated = false;
        auto addMask = [&](int page, uint32_t mask) {
            if (page >= wStart && page < wEnd) {
                const uint32_t previous = atomicOr(&shMask[page - wStart], mask);
                repeated |= (previous & mask) != 0;
            }
        };
        if (rowIdx != nullptr) {
            for (int j = lane; j < vec4; j += 32) {
                const int b = j << 2;
                const int t0 = rowIdx[b + 0];
                const int t1 = rowIdx[b + 1];
                const int t2 = rowIdx[b + 2];
                const int t3 = rowIdx[b + 3];
                if (t0 >= 0 && (t0 & 3) == 0 && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 && t3 < length) {
                    addMask(t0 >> 2, fullMask);
                } else {
                    if (t0 >= 0 && t0 < length) addMask(t0 >> 2, 1u << ((t0 & 3) * 8 + warp));
                    if (t1 >= 0 && t1 < length) addMask(t1 >> 2, 1u << ((t1 & 3) * 8 + warp));
                    if (t2 >= 0 && t2 < length) addMask(t2 >> 2, 1u << ((t2 & 3) * 8 + warp));
                    if (t3 >= 0 && t3 < length) addMask(t3 >> 2, 1u << ((t3 & 3) * 8 + warp));
                }
            }
            if (tail < width) {
                const int t = rowIdx[tail];
                if (t >= 0 && t < length) {
                    addMask(t >> 2, 1u << ((t & 3) * 8 + warp));
                }
            }
        }
        // A bitmap drops multiplicity. Keep repeated indices in the row-wise path.
        if (__syncthreads_or(repeated)) {
            if (tid == 0) {
                planCounts[g] = -1;
                if (overflowGroups && overflowCount) {
                    const int slot = atomicAdd(overflowCount, 1);
                    overflowGroups[slot] = g;
                }
            }
            return;
        }

        // Odd chunk stride (<= 65) guarantees gcd(chunk, 32) == 1 (zero SMEM bank conflicts)
        // and preserves strictly ascending global page order across threads & windows.
        const int chunk = ((wLen + 255) >> 8) | 1;
        const int cStart = tid * chunk;
        const int cEnd = min(wLen, cStart + chunk);
        uint64_t active0 = 0ULL;
        uint32_t active64 = 0u;
        int myCount = 0;
        for (int i = cStart; i < cEnd; ++i) {
            if (shMask[i] != 0u) {
                const int k = i - cStart;
                if (k < 64) active0 |= (1ULL << k);
                else active64 = 1u;
                ++myCount;
            }
        }

        int val = myCount;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, val, offset);
            if (lane >= offset) val += n;
        }
        if (lane == 31) shWarpCount[warp] = val;
        __syncthreads();
        if (tid == 0) {
            int acc = shTotal;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                shWarpOff[w] = acc;
                acc += shWarpCount[w];
            }
            shTotal = acc;
        }
        __syncthreads();
        if (shTotal > maxPlanPages) {
            if (tid == 0) {
                planCounts[g] = -1;
                if (overflowGroups && overflowCount) {
                    const int slot = atomicAdd(overflowCount, 1);
                    overflowGroups[slot] = g;
                }
            }
            return;
        }
        int dst = shWarpOff[warp] + (val - myCount);
        while (active0) {
            const int off = __ffsll(static_cast<long long>(active0)) - 1;
            active0 &= active0 - 1ULL;
            const int idx = cStart + off;
            outPages[dst] = wStart + idx;
            outMasks[dst] = shMask[idx];
            ++dst;
        }
        if (active64) {
            const int idx = cStart + 64;
            outPages[dst] = wStart + idx;
            outMasks[dst] = shMask[idx];
            ++dst;
        }
        if (wEnd < numPages) {
            __syncthreads();
        }
    }
    if (tid == 0) planCounts[g] = shTotal;
}

// Single-window (numPages <= 16384) deterministic warp-mask-bucketed page4 planner.
// Groups union pages by their 4-bit active-warp bitmask (popcount descending:
// 4-warp -> 3-warp -> 2-warp -> 1-warp) in strictly ascending page order within each bucket,
// maximizing half-tile empty-warp skipping in UnionPage4FullDSm80 without changing math semantics.
__global__ __launch_bounds__(256) void Qwen4SparsePage4PlanBucketSm120(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int numPages, int maxPlanPages,
        int32_t * __restrict__ overflowGroups = nullptr,
        int32_t * __restrict__ overflowCount = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ uint32_t shMask[];
    __shared__ int shWarpBucketCnt[8][16];
    __shared__ int shWarpBucketOff[8][16];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) shTotal = 0;
    const int wVec4 = numPages >> 2;
    uint4 *shMask4 = reinterpret_cast<uint4 *>(shMask);
    for (int i = tid; i < wVec4; i += 256) {
        shMask4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    const int wTail = (wVec4 << 2) + tid;
    if (wTail < numPages) {
        shMask[wTail] = 0u;
    }
    if (lane < 16) {
        shWarpBucketCnt[warp][lane] = 0;
    }
    __syncthreads();

    const int row = g * 8 + warp;
    const int32_t *rowIdx = (row < rows) ? (indices + uint64_t(row) * width) : nullptr;
    const int vec4 = width >> 2;
    const uint32_t fullMask = 0x01010101u << warp;
    const int tail = (vec4 << 2) + lane;

    bool repeated = false;
    auto addMask = [&](int page, uint32_t mask) {
        if (page >= 0 && page < numPages) {
            const uint32_t previous = atomicOr(&shMask[page], mask);
            repeated |= (previous & mask) != 0u;
        }
    };
    if (rowIdx != nullptr) {
        for (int j = lane; j < vec4; j += 32) {
            const int b = j << 2;
            const int t0 = rowIdx[b + 0];
            const int t1 = rowIdx[b + 1];
            const int t2 = rowIdx[b + 2];
            const int t3 = rowIdx[b + 3];
            if (t0 >= 0 && (t0 & 3) == 0 && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 && t3 < length) {
                addMask(t0 >> 2, fullMask);
            } else {
                if (t0 >= 0 && t0 < length) addMask(t0 >> 2, 1u << ((t0 & 3) * 8 + warp));
                if (t1 >= 0 && t1 < length) addMask(t1 >> 2, 1u << ((t1 & 3) * 8 + warp));
                if (t2 >= 0 && t2 < length) addMask(t2 >> 2, 1u << ((t2 & 3) * 8 + warp));
                if (t3 >= 0 && t3 < length) addMask(t3 >> 2, 1u << ((t3 & 3) * 8 + warp));
            }
        }
        if (tail < width) {
            const int t = rowIdx[tail];
            if (t >= 0 && t < length) {
                addMask(t >> 2, 1u << ((t & 3) * 8 + warp));
            }
        }
    }
    if (__syncthreads_or(repeated)) {
        if (tid == 0) {
            planCounts[g] = -1;
            if (overflowGroups && overflowCount) {
                const int slot = atomicAdd(overflowCount, 1);
                overflowGroups[slot] = g;
            }
        }
        return;
    }

    const int wLo = (warp * numPages) >> 3;
    const int wHi = ((warp + 1) * numPages) >> 3;
    for (int base = wLo; base < wHi; base += 32) {
        const int p = base + lane;
        const uint32_t m = (p < wHi) ? shMask[p] : 0u;
        const int wb = (m == 0u) ? 0 : (
            (((m & 0x03030303u) != 0u) ? 1 : 0) |
            (((m & 0x0c0c0c0cu) != 0u) ? 2 : 0) |
            (((m & 0x30303030u) != 0u) ? 4 : 0) |
            (((m & 0xc0c0c0c0u) != 0u) ? 8 : 0));
        const unsigned peers = __match_any_sync(0xffffffffu, wb);
        if (wb != 0) {
            const int rank = __popc(peers & ((1u << lane) - 1u));
            if (rank == 0) {
                shWarpBucketCnt[warp][wb] += __popc(peers);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid == 0) {
        constexpr uint8_t kOrder[15] = {15, 7, 11, 13, 14, 3, 5, 6, 9, 10, 12, 1, 2, 4, 8};
        int acc = 0;
#pragma unroll
        for (int oi = 0; oi < 15; ++oi) {
            const int b = kOrder[oi];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                shWarpBucketOff[w][b] = acc;
                acc += shWarpBucketCnt[w][b];
            }
        }
        shTotal = acc;
    }
    __syncthreads();

    if (shTotal > maxPlanPages) {
        if (tid == 0) {
            planCounts[g] = -1;
            if (overflowGroups && overflowCount) {
                const int slot = atomicAdd(overflowCount, 1);
                overflowGroups[slot] = g;
            }
        }
        return;
    }

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;
    for (int base = wLo; base < wHi; base += 32) {
        const int p = base + lane;
        const uint32_t m = (p < wHi) ? shMask[p] : 0u;
        const int wb = (m == 0u) ? 0 : (
            (((m & 0x03030303u) != 0u) ? 1 : 0) |
            (((m & 0x0c0c0c0cu) != 0u) ? 2 : 0) |
            (((m & 0x30303030u) != 0u) ? 4 : 0) |
            (((m & 0xc0c0c0c0u) != 0u) ? 8 : 0));
        const unsigned peers = __match_any_sync(0xffffffffu, wb);
        int rank = 0;
        int cnt = 0;
        if (wb != 0) {
            rank = __popc(peers & ((1u << lane) - 1u));
            cnt = __popc(peers);
            const int dst = shWarpBucketOff[warp][wb] + rank;
            outPages[dst] = p;
            outMasks[dst] = m;
        }
        __syncwarp();
        if (wb != 0 && rank == 0) {
            shWarpBucketOff[warp][wb] += cnt;
        }
        __syncwarp();
    }
    if (tid == 0) planCounts[g] = shTotal;
#endif
}

// Phase 2 of SM70 multi-query page4 sparse FlashAttention (Bq=8, G=8 -> M=64, Bn=16, D=256).
// Loads each shared page4 KV block ONCE for all 8 queries x 8 Q-heads = 64 Q rows,
// achieving 100% WMMA utilization, in-register accO[8] rescaling, and 2 CTAs/SM (45.0 KB SMEM, <=128 regs).
template <bool FP8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm70(
        const half * __restrict__ query, const void * __restrict__ key,
        const void * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[64][264];    // 33,792 B
    __shared__ __align__(32) union {
        half kv[16][264];                          //  8,448 B
        float qkPart[2][64][20];                   // 10,240 B (stride 20 = bank-free!)
        float outStage[64][32];                    //  8,192 B
    } shBuf;
    __shared__ __align__(32) half shP[64][24];     //  3,072 B
    __shared__ float shAlpha[64];                  //    256 B
    __shared__ float shRowSum[64];                 //    256 B
    __shared__ uint64_t shOffK[16];                //    128 B
    __shared__ uint64_t shOffV[16];                //    128 B
    __shared__ uint8_t shTokMask[16];              //     16 B
    // Total static SMEM: 47,888 B (46.77 KB <= 48 KB -> 2 CTAs/SM on V100 96 KB SMEM!).

    const int g = blockIdx.x;
    const int kvHead = blockIdx.y;
    const int firstHead = kvHead * 8;
    const int qStart = g * 8;
    const int activeQ = min(8, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rTile = warp >> 1;      // 0..3
    const int kHalf = warp & 1;       // 0..1
    const int rBase = rTile * 16;     // 0, 16, 32, 48
    const int cBase = kHalf * 128;    // 0 or 128

    // Empirically verified SM70 16x16x16 FP32 WMMA accumulator element->row mapping:
    // elements {0,1,4,5} -> row r0; elements {2,3,6,7} -> row r0 + 2.
    const int accR0 = rBase + ((lane & 1) + ((lane & 4) << 1) + ((lane & 16) >> 2));
    const int accR1 = accR0 + 2;

    const int kvR0 = tid >> 5;
    const int kvR1 = kvR0 + 8;
    const int kvC = (tid & 31) << 3;
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    // Load Q[64, 256] once into shQ[q*8 + h][col].
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = tid + s * 256;       // 0..2047 (64 rows x 32 uint4s/row)
        const int r = i >> 5;              // 0..63
        const int c = (i & 31) << 3;       // 0, 8, ..., 248
        const int q = r >> 3;              // 0..7
        const int h = r & 7;               // 0..7
        *reinterpret_cast<uint4 *>(&shQ[r][c]) =
            (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
    }

    auto loadTileMeta = [&](int pBase) {
        if (page4Contig) {
            if (tid < 4) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    const uint64_t offK0 = address.Offset(false, kvHead, tok0, keyStride);
                    const uint64_t offV0 = address.Offset(true, kvHead, tok0, valueStride);
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0xffu);
                        shOffK[tid * 4 + si] = offK0 + uint64_t(si) * tokStep;
                        shOffV[tid * 4 + si] = offV0 + uint64_t(si) * tokStep;
                    }
                } else {
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 16) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const uint8_t tm = static_cast<uint8_t>((m4 >> (si * 8)) & 0xffu);
                    shTokMask[tid] = tm;
                    if (tm) {
                        const int tok = myPages[pIdx] * 4 + si;
                        shOffK[tid] = address.Offset(false, kvHead, tok, keyStride);
                        shOffV[tid] = address.Offset(true, kvHead, tok, valueStride);
                    }
                } else {
                    shTokMask[tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) wmma::fill_fragment(accO[j], 0.0f);

    const int myHalfWarp = tid >> 4;   // 0..15 (each owns 4 Q-rows of same query qLocal = myHalfWarp >> 1)
    const int myCol16 = tid & 15;      // 0..15 (1 key col per lane)
    const int myQBit = myHalfWarp >> 1;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scaleLog2 = scale * LOG2E;
    float rowMax[4] = {-1.0e38f, -1.0e38f, -1.0e38f, -1.0e38f};
    float rowSum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = address.LoadVector8<FP8>(key, shOffK[kvR0] + kvC);
        if (shTokMask[kvR1]) kReg1 = address.LoadVector8<FP8>(key, shOffK[kvR1] + kvC);
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 4) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        __syncthreads();

        // QK WMMA: 4 row-tiles x 2 K-halves (each warp does 16x16 over 128 dims = 8 WMMAs).
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qc;
            wmma::fill_fragment(qc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[rBase][cBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[0][cBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            __syncthreads();
            wmma::store_matrix_sync(&shBuf.qkPart[kHalf][rBase][0], qc, 20, wmma::mem_row_major);
        }
        // Issue V global loads BEFORE Softmax so HBM latency overlaps with exp2f Softmax.
        uint4 vReg0 = shTokMask[kvR0] ? address.LoadVector8<FP8>(value, shOffV[kvR0] + kvC) : make_uint4(0, 0, 0, 0);
        uint4 vReg1 = shTokMask[kvR1] ? address.LoadVector8<FP8>(value, shOffV[kvR1] + kvC) : make_uint4(0, 0, 0, 0);
        const uint8_t colMask = shTokMask[myCol16];
        __syncthreads();

        // Online softmax across 16 keys: 4-row ILP exp2f + warp-level inactive-query fast skip.
        const bool active = ((colMask >> myQBit) & 1u) != 0u;
        const uint32_t halfBallot = __ballot_sync(0xffffffffu, active) >> (lane & 16);
        const bool anyAct = (halfBallot & 0xffffu) != 0u;
        const int r0 = myHalfWarp * 4;
        if (!anyAct) {
            if (myCol16 == 0) {
                shAlpha[r0 + 0] = 1.0f; shAlpha[r0 + 1] = 1.0f;
                shAlpha[r0 + 2] = 1.0f; shAlpha[r0 + 3] = 1.0f;
            }
            shP[r0 + 0][myCol16] = __float2half_rn(0.0f);
            shP[r0 + 1][myCol16] = __float2half_rn(0.0f);
            shP[r0 + 2][myCol16] = __float2half_rn(0.0f);
            shP[r0 + 3][myCol16] = __float2half_rn(0.0f);
        } else {
            float s4[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float dot = shBuf.qkPart[0][r0 + rr][myCol16] + shBuf.qkPart[1][r0 + rr][myCol16];
                s4[rr] = active ? (dot * scaleLog2) : -1.0e38f;
            }
            float tMax[4] = {s4[0], s4[1], s4[2], s4[3]};
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tMax[0] = fmaxf(tMax[0], __shfl_xor_sync(0xffffffffu, tMax[0], d));
                tMax[1] = fmaxf(tMax[1], __shfl_xor_sync(0xffffffffu, tMax[1], d));
                tMax[2] = fmaxf(tMax[2], __shfl_xor_sync(0xffffffffu, tMax[2], d));
                tMax[3] = fmaxf(tMax[3], __shfl_xor_sync(0xffffffffu, tMax[3], d));
            }
            float newMax[4], alpha[4], p4[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                newMax[rr] = fmaxf(rowMax[rr], tMax[rr]);
                alpha[rr] = (rowMax[rr] <= -1.0e30f) ? 0.0f : exp2f(rowMax[rr] - newMax[rr]);
                p4[rr] = active ? exp2f(s4[rr] - newMax[rr]) : 0.0f;
            }
            float tSum[4] = {p4[0], p4[1], p4[2], p4[3]};
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tSum[0] += __shfl_xor_sync(0xffffffffu, tSum[0], d);
                tSum[1] += __shfl_xor_sync(0xffffffffu, tSum[1], d);
                tSum[2] += __shfl_xor_sync(0xffffffffu, tSum[2], d);
                tSum[3] += __shfl_xor_sync(0xffffffffu, tSum[3], d);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                rowSum[rr] = rowSum[rr] * alpha[rr] + tSum[rr];
                rowMax[rr] = newMax[rr];
                if (myCol16 == 0) shAlpha[r0 + rr] = alpha[rr];
                shP[r0 + rr][myCol16] = __float2half_rn(p4[rr]);
            }
        }
        const int nextPBase = pBase + 4;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vReg1;
        // Issue NEXT tile K global loads right now to overlap with PV WMMA.
        if (nextPBase < numActivePages) {
            kReg0 = shTokMask[kvR0] ? address.LoadVector8<FP8>(key, shOffK[kvR0] + kvC) : make_uint4(0, 0, 0, 0);
            kReg1 = shTokMask[kvR1] ? address.LoadVector8<FP8>(key, shOffK[kvR1] + kvC) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // Rescale accO[0..7] directly in WMMA accumulator registers + PV WMMA.
        {
            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::load_matrix_sync(pa, &shP[rBase][0], 24);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                accO[j].x[0] *= a0; accO[j].x[1] *= a0; accO[j].x[4] *= a0; accO[j].x[5] *= a0;
                accO[j].x[2] *= a1; accO[j].x[3] *= a1; accO[j].x[6] *= a1; accO[j].x[7] *= a1;
                wmma::load_matrix_sync(vb, &shBuf.kv[0][cBase + j * 16], 264);
                wmma::mma_sync(accO[j], pa, vb, accO[j]);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize accO[0..7] in registers and stage out as vectorized half stores.
    if (myCol16 == 0) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            shRowSum[myHalfWarp * 4 + rr] = rowSum[rr];
        }
    }
    __syncthreads();

    const float inv0 = shRowSum[accR0] > 0.0f ? (1.0f / shRowSum[accR0]) : 0.0f;
    const float inv1 = shRowSum[accR1] > 0.0f ? (1.0f / shRowSum[accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outR = tid >> 2;         // 0..63
    const int outChunk = tid & 3;      // 0..3 -> 8 cols each across 32 staged cols
    const int outQ = outR >> 3;
    const int outH = outR & 7;
    const int stageCol = outChunk * 8;
    const int halfBlock = (outChunk >> 1) * 128 + (outChunk & 1) * 8;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[rBase][kHalf * 16], accO[j], 32, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][stageCol];
            union { half2 h2[4]; uint4 u4; } outPack;
            outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
            outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
            outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
            outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
            half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + halfBlock + j * 16;
            *reinterpret_cast<uint4 *>(dst) = outPack.u4;
        }
        __syncthreads();
    }
#endif
}
