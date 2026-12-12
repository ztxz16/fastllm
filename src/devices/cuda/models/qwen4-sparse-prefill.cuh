// M12C-8: Hardware MUFU.EX2 instruction replacing slow software IEEE exp2f (--ftz=false).
__device__ __forceinline__ float qwen4FastExp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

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
        float scale, Qwen4CacheAddress address, const int32_t *pagePlanCounts,
        int planBq = 8, const half * __restrict__ gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    if (pagePlanCounts && pagePlanCounts[blockIdx.x / planBq] >= 0) return;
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
        if (gate) {
            const uint64_t gOff = (uint64_t(row) * queryHeads + (firstHead + myH)) * 256 + myCol;
            union { uint4 u4; half2 h2[4]; } g0, g1;
            g0.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
            g1.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff + 8));
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float2 gv0 = __half22float2(g0.h2[v]);
                outVec[v] = __floats2half2_rn(
                    (accO[v * 2] * inv) / (1.0f + __expf(-gv0.x)),
                    (accO[v * 2 + 1] * inv) / (1.0f + __expf(-gv0.y)));
                const float2 gv1 = __half22float2(g1.h2[v]);
                outVec[4 + v] = __floats2half2_rn(
                    (accO[8 + v * 2] * inv) / (1.0f + __expf(-gv1.x)),
                    (accO[8 + v * 2 + 1] * inv) / (1.0f + __expf(-gv1.y)));
            }
            *reinterpret_cast<uint4 *>(output + gOff) = *reinterpret_cast<const uint4 *>(&outVec[0]);
            *reinterpret_cast<uint4 *>(output + gOff + 8) = *reinterpret_cast<const uint4 *>(&outVec[4]);
        } else {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                outVec[v] = __floats2half2_rn(accO[v * 2] * inv, accO[v * 2 + 1] * inv);
            }
            half *dst = output + (uint64_t(firstHead + myH) * sequence + row) * 256 + myCol;
            *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(&outVec[0]);
            *reinterpret_cast<uint4 *>(dst + 8) = *reinterpret_cast<const uint4 *>(&outVec[4]);
        }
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
        const uint32_t halfMask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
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
                tMax[0] = fmaxf(tMax[0], __shfl_xor_sync(halfMask, tMax[0], d));
                tMax[1] = fmaxf(tMax[1], __shfl_xor_sync(halfMask, tMax[1], d));
                tMax[2] = fmaxf(tMax[2], __shfl_xor_sync(halfMask, tMax[2], d));
                tMax[3] = fmaxf(tMax[3], __shfl_xor_sync(halfMask, tMax[3], d));
            }
            float newMax[4], alpha[4], p4[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                newMax[rr] = fmaxf(rowMax[rr], tMax[rr]);
                alpha[rr] = (rowMax[rr] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[rr] - newMax[rr]);
                p4[rr] = active ? qwen4FastExp2(s4[rr] - newMax[rr]) : 0.0f;
            }
            float tSum[4] = {p4[0], p4[1], p4[2], p4[3]};
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tSum[0] += __shfl_xor_sync(halfMask, tSum[0], d);
                tSum[1] += __shfl_xor_sync(halfMask, tSum[1], d);
                tSum[2] += __shfl_xor_sync(halfMask, tSum[2], d);
                tSum[3] += __shfl_xor_sync(halfMask, tSum[3], d);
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

// SM75 multi-query page4 sparse FlashAttention for TP4 (Bq=8, G=4 -> M=32, Bn=16, D=256).
// M12B: Upgraded to 130 TFLOP/s FP16 WMMA (QK + PV) + pre-scaled shQ + optional fused sigmoid(gate) epilogue!
// Loads each shared 4-token KV page ONCE for all 8 queries x 4 Q-heads = 32 Q rows (2x less KV BW than Bq=4).
template<bool Fp8 = false>
__global__ __launch_bounds__(128, 2) void Qwen4SparseFlashPage4Sm75G4(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[32][264];    // 16,896 B
    __shared__ __align__(32) union {
        half kv[16][264];                          //  8,448 B
        float outStage[32][32];                    //  4,096 B
    } shBuf;
    __shared__ __align__(32) half shQkPart[2][32][20]; //  2,560 B (M12B: FP16 WMMA!)
    __shared__ __align__(32) half shP[32][24];     //  1,536 B
    __shared__ float shAlpha[32];                  //    128 B
    __shared__ float shRowSum[32];                 //    128 B
    __shared__ uint64_t shOffK[16];                //    128 B
    __shared__ uint64_t shOffV[16];                //    128 B
    __shared__ uint8_t shTokMask[16];              //     16 B

    const int g = blockIdx.x;
    const int subGroups = max(1, queryHeads / (4 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 4;
    const int qStart = g * 8;
    const int activeQ = min(8, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..3
    const int lane = tid & 31;
    const int rTile = warp >> 1;      // 0..1
    const int kHalf = warp & 1;       // 0..1
    const int rBase = rTile * 16;     // 0 or 16
    const int cBase = kHalf * 128;    // 0 or 128

    const int accR0 = rBase + (lane >> 2);
    const int accR1 = accR0 + 8;

    const int kvR0 = tid >> 5;        // 0..3
    const int kvR1 = kvR0 + 4;        // 4..7
    const int kvR2 = kvR0 + 8;        // 8..11
    const int kvR3 = kvR0 + 12;       // 12..15
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    auto loadKV8 = [&](const half *ptr, uint64_t off) -> uint4 {
        if constexpr (Fp8) return Qwen4Fp8Load8(ptr, off);
        else return *reinterpret_cast<const uint4 *>(ptr + off);
    };

    // Load Q[32, 256] once into shQ[q*4 + h][col], pre-scaled by scale so QK FP16 WMMA stays in [-20, 20].
    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = tid + s * 128;       // 0..1023 (32 rows x 32 uint4s/row)
        const int r = i >> 5;              // 0..31
        const int c = (i & 31) << 3;       // 0, 8, ..., 248
        const int q = r >> 2;              // 0..7
        const int h = r & 3;               // 0..3
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 =
            (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[r][c]) = qv.u4;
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

    const int myHalfWarp = tid >> 4;   // 0..7 (each half-warp owns 1 query qLocal = myHalfWarp x 4 heads!)
    const int myCol16 = tid & 15;      // 0..15
    const int myQBit = myHalfWarp;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[4] = {-1.0e38f, -1.0e38f, -1.0e38f, -1.0e38f};
    float rowSum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    uint4 kReg2 = make_uint4(0, 0, 0, 0), kReg3 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = loadKV8(key, shOffK[kvR0] + kvC);
        if (shTokMask[kvR1]) kReg1 = loadKV8(key, shOffK[kvR1] + kvC);
        if (shTokMask[kvR2]) kReg2 = loadKV8(key, shOffK[kvR2] + kvC);
        if (shTokMask[kvR3]) kReg3 = loadKV8(key, shOffK[kvR3] + kvC);
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 4) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = kReg2;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = kReg3;
        __syncthreads();

        // QK WMMA: 2 row-tiles x 2 K-halves (full-rate 130 TFLOP/s FP16 accum!).
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
            wmma::fill_fragment(qc, __float2half(0.0f));
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[rBase][cBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[0][cBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            wmma::store_matrix_sync(&shQkPart[kHalf][rBase][0], qc, 20, wmma::mem_row_major);
        }
        using RawKV = std::conditional_t<Fp8, uint2, uint4>;
        auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
            if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
            else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
        };
        auto unpackKV = [&](RawKV r) -> uint4 {
            if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
            else return r;
        };
        RawKV vRaw0{}, vRaw1{}, vRaw2{}, vRaw3{};
        const uint8_t vm0 = shTokMask[kvR0], vm1 = shTokMask[kvR1], vm2 = shTokMask[kvR2], vm3 = shTokMask[kvR3];
        if (vm0) vRaw0 = loadRawKV(value, shOffV[kvR0] + kvC);
        if (vm1) vRaw1 = loadRawKV(value, shOffV[kvR1] + kvC);
        if (vm2) vRaw2 = loadRawKV(value, shOffV[kvR2] + kvC);
        if (vm3) vRaw3 = loadRawKV(value, shOffV[kvR3] + kvC);
        const uint8_t colMask = shTokMask[myCol16];
        __syncthreads();

        const bool active = ((colMask >> myQBit) & 1u) != 0u;
        const uint32_t halfMask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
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
                const float dot = __half2float(shQkPart[0][r0 + rr][myCol16]) + __half2float(shQkPart[1][r0 + rr][myCol16]);
                s4[rr] = active ? (dot * LOG2E) : -1.0e38f;
            }
            float tMax[4] = {s4[0], s4[1], s4[2], s4[3]};
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tMax[0] = fmaxf(tMax[0], __shfl_xor_sync(halfMask, tMax[0], d));
                tMax[1] = fmaxf(tMax[1], __shfl_xor_sync(halfMask, tMax[1], d));
                tMax[2] = fmaxf(tMax[2], __shfl_xor_sync(halfMask, tMax[2], d));
                tMax[3] = fmaxf(tMax[3], __shfl_xor_sync(halfMask, tMax[3], d));
            }
            float newMax[4], alpha[4], p4[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                newMax[rr] = fmaxf(rowMax[rr], tMax[rr]);
                alpha[rr] = (rowMax[rr] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[rr] - newMax[rr]);
                p4[rr] = active ? qwen4FastExp2(s4[rr] - newMax[rr]) : 0.0f;
            }
            float tSum[4] = {p4[0], p4[1], p4[2], p4[3]};
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tSum[0] += __shfl_xor_sync(halfMask, tSum[0], d);
                tSum[1] += __shfl_xor_sync(halfMask, tSum[1], d);
                tSum[2] += __shfl_xor_sync(halfMask, tSum[2], d);
                tSum[3] += __shfl_xor_sync(halfMask, tSum[3], d);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                rowSum[rr] = rowSum[rr] * alpha[rr] + tSum[rr];
                rowMax[rr] = newMax[rr];
                if (myCol16 == 0) shAlpha[r0 + rr] = alpha[rr];
                shP[r0 + rr][myCol16] = __float2half_rn(p4[rr]);
            }
        }
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = vm2 ? unpackKV(vRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = vm3 ? unpackKV(vRaw3) : make_uint4(0, 0, 0, 0);
        const int nextPBase = pBase + 4;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        RawKV kRaw0{}, kRaw1{}, kRaw2{}, kRaw3{};
        uint8_t km0 = 0, km1 = 0, km2 = 0, km3 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[kvR0]; km1 = shTokMask[kvR1]; km2 = shTokMask[kvR2]; km3 = shTokMask[kvR3];
            if (km0) kRaw0 = loadRawKV(key, shOffK[kvR0] + kvC);
            if (km1) kRaw1 = loadRawKV(key, shOffK[kvR1] + kvC);
            if (km2) kRaw2 = loadRawKV(key, shOffK[kvR2] + kvC);
            if (km3) kRaw3 = loadRawKV(key, shOffK[kvR3] + kvC);
        }

        // PV WMMA: 2 row-tiles x 2 D-halves (full-rate 130 TFLOP/s FP16 tile MMA -> FP32 online accO!).
        {
            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa, &shP[rBase][0], 24);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][cBase + j * 16], 264);
                wmma::mma_sync(pv, pa, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
            kReg2 = km2 ? unpackKV(kRaw2) : make_uint4(0, 0, 0, 0);
            kReg3 = km3 ? unpackKV(kRaw3) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
    }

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

    const int outR = tid >> 2;         // 0..31
    const int outChunk = tid & 3;      // 0..3
    const int outQ = outR >> 2;        // 0..7
    const int outH = outR & 3;         // 0..3
    const int stageCol = outChunk * 8;
    const int halfBlock = (outChunk >> 1) * 128 + (outChunk & 1) * 8;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[rBase][kHalf * 16], accO[j], 32, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][stageCol];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = halfBlock + j * 16;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}


// Phase 1a (ctx <= 30K, numPages <= 7680): Sorted bitmap planner for Bq=4 (128 threads = 4 warps).
__global__ __launch_bounds__(128) void Qwen4SparsePage4PlanBitmapBq4(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int numPages, int maxPlanPages) {
    extern __shared__ uint32_t shMask[];
    __shared__ int shWarpCount[4];
    __shared__ int shWarpOff[4];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < numPages; i += 128) shMask[i] = 0u;
    __syncthreads();

    const int row = g * 4 + warp;
    bool repeated = false;
    auto addMask = [&](int page, uint32_t mask) {
        const uint32_t previous = atomicOr(&shMask[page], mask);
        repeated |= (previous & mask) != 0u;
    };
    if (row < rows) {
        const int32_t *rowIdx = indices + uint64_t(row) * width;
        const int vec4 = width >> 2;
        const uint32_t fullMask = 0x01010101u << warp;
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
        const int tail = (vec4 << 2) + lane;
        if (tail < width) {
            const int t = rowIdx[tail];
            if (t >= 0 && t < length) addMask(t >> 2, 1u << ((t & 3) * 8 + warp));
        }
    }
    if (tid == 0) shTotal = 0;
    if (__syncthreads_or(repeated)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;
    const unsigned lanePrefixMask = (1u << lane) - 1u;
    for (int base = 0; base < numPages; base += 128) {
        const int p = base + tid;
        const uint32_t m = (p < numPages) ? shMask[p] : 0u;
        if (!__syncthreads_or(m != 0u)) continue;
        const unsigned ballot = __ballot_sync(0xffffffffu, m != 0u);
        if (lane == 0) shWarpCount[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = shTotal;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { shWarpOff[w] = acc; acc += shWarpCount[w]; }
            shTotal = acc;
        }
        __syncthreads();
        if (m != 0u) {
            const int dst = shWarpOff[warp] + __popc(ballot & lanePrefixMask);
            if (dst < maxPlanPages) {
                outPages[dst] = p;
                outMasks[dst] = m;
            }
        }
    }
    if (tid == 0) planCounts[g] = (shTotal <= maxPlanPages) ? shTotal : -1;
}

// M12B: In-SMEM Bitonic Sort for (pageId, mask) pairs so KV page loads are 100% sequential at 30K-1M context!
__device__ __forceinline__ void Qwen4BitonicSortPageMasks(
        int32_t *keys, uint32_t *masks, int n, int tid, int threads) {
    if (n <= 1) return;
    int p = 1;
    while (p < n) p <<= 1;
    for (int i = n + tid; i < p; i += threads) {
        keys[i] = 0x7fffffff;
        masks[i] = 0u;
    }
    __syncthreads();
    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += threads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t ki = keys[i];
                    const int32_t kj = keys[ixj];
                    if (asc ? (ki > kj) : (ki < kj)) {
                        keys[i] = kj;
                        keys[ixj] = ki;
                        const uint32_t mi = masks[i];
                        masks[i] = masks[ixj];
                        masks[ixj] = mi;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Phase 1b (ANY context length 30K -> 1M+): O(Bq*K) constant-SMEM hash dedup planner for Bq=4.
// M12C-7 N6: Packs 16-bit page masks (4 queries x 4 tokens) into uint32_t pairs -> 24.6 KiB SMEM = 2 CTAs/SM!
__global__ __launch_bounds__(128, 2) void Qwen4SparsePage4PlanHashBq4(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int maxPlanPages,
        int kvShardHalf = -1, int kvPageLen = 0) {
    constexpr int HT_SIZE = 4096;
    constexpr uint32_t HT_MASK = HT_SIZE - 1;
    __shared__ int32_t shKeys[HT_SIZE];          // 16,384 B
    __shared__ uint32_t shMasks[HT_SIZE >> 1];   //  8,192 B (2x 16-bit masks per uint32_t)
    __shared__ int shWarpCount[4];
    __shared__ int shWarpOff[4];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll 4
    for (int i = tid; i < HT_SIZE; i += 128) {
        shKeys[i] = -1;
    }
    #pragma unroll 4
    for (int i = tid; i < (HT_SIZE >> 1); i += 128) {
        shMasks[i] = 0u;
    }
    __syncthreads();

    const int row = g * 4 + warp;
    bool failed = false;
    const int halfPage = kvPageLen >> 1;
    auto addMask = [&](int page, uint32_t mask16) {
        if (kvShardHalf >= 0 && kvPageLen > 0) {
            const int inPage = (page << 2) % kvPageLen;
            if ((inPage >= halfPage) != (kvShardHalf != 0)) return;
        }
        uint32_t slot = (uint32_t(page) * 2654435761u) & HT_MASK;
        for (int probe = 0; probe < HT_SIZE; ++probe) {
            int32_t cur = shKeys[slot];
            if (cur == page) {
                const uint32_t shifted = mask16 << ((slot & 1u) << 4);
                const uint32_t prev = atomicOr(&shMasks[slot >> 1], shifted);
                if (prev & shifted) failed = true;
                return;
            }
            if (cur == -1) {
                const int32_t old = atomicCAS(&shKeys[slot], -1, page);
                if (old == -1 || old == page) {
                    const uint32_t shifted = mask16 << ((slot & 1u) << 4);
                    const uint32_t prev = atomicOr(&shMasks[slot >> 1], shifted);
                    if (prev & shifted) failed = true;
                    return;
                }
            }
            slot = (slot + 1u) & HT_MASK;
        }
        failed = true;
    };

    if (row < rows) {
        const int32_t *rowIdx = indices + uint64_t(row) * width;
        const int vec4 = width >> 2;
        const uint32_t fullMask16 = 0x1111u << warp;
        for (int j = lane; j < vec4; j += 32) {
            const int b = j << 2;
            const int t0 = rowIdx[b + 0];
            const int t1 = rowIdx[b + 1];
            const int t2 = rowIdx[b + 2];
            const int t3 = rowIdx[b + 3];
            if (t0 >= 0 && (t0 & 3) == 0 && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 && t3 < length) {
                addMask(t0 >> 2, fullMask16);
            } else {
                if (t0 >= 0 && t0 < length) addMask(t0 >> 2, 1u << (((t0 & 3) << 2) + warp));
                if (t1 >= 0 && t1 < length) addMask(t1 >> 2, 1u << (((t1 & 3) << 2) + warp));
                if (t2 >= 0 && t2 < length) addMask(t2 >> 2, 1u << (((t2 & 3) << 2) + warp));
                if (t3 >= 0 && t3 < length) addMask(t3 >> 2, 1u << (((t3 & 3) << 2) + warp));
            }
        }
        const int tail = (vec4 << 2) + lane;
        if (tail < width) {
            const int t = rowIdx[tail];
            if (t >= 0 && t < length) addMask(t >> 2, 1u << (((t & 3) << 2) + warp));
        }
    }
    if (tid == 0) shTotal = 0;
    if (__syncthreads_or(failed)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;
    const unsigned lanePrefixMask = (1u << lane) - 1u;
    for (int base = 0; base < HT_SIZE; base += 128) {
        const int idx = base + tid;
        const int32_t p = shKeys[idx];
        const bool valid = (p >= 0);
        if (!__syncthreads_or(valid)) continue;
        const unsigned ballot = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) shWarpCount[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = shTotal;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { shWarpOff[w] = acc; acc += shWarpCount[w]; }
            shTotal = acc;
        }
        __syncthreads();
        if (valid) {
            const int dst = shWarpOff[warp] + __popc(ballot & lanePrefixMask);
            if (dst < maxPlanPages) {
                const uint32_t m16 = (shMasks[idx >> 1] >> ((idx & 1) << 4)) & 0xffffu;
                outPages[dst] = p;
                outMasks[dst] = (m16 & 0x000fu) | ((m16 & 0x00f0u) << 4) |
                                ((m16 & 0x0f00u) << 8) | ((m16 & 0xf000u) << 12);
            }
        }
    }
    __syncthreads();
    const int total = shTotal;
    if (tid == 0) planCounts[g] = (total <= maxPlanPages) ? total : -1;
}

// Phase 1c (ANY context length 60K -> 1M+): Hash dedup planner for Bq=8 (8 warps = 256 threads, 32 KB SMEM).
__global__ __launch_bounds__(256) void Qwen4SparsePage4PlanHashBq8(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int maxPlanPages) {
    constexpr int HT_SIZE = 4096;
    constexpr uint32_t HT_MASK = HT_SIZE - 1;
    __shared__ int32_t shKeys[HT_SIZE];    // 16,384 B
    __shared__ uint32_t shMasks[HT_SIZE];  // 16,384 B
    __shared__ int shWarpCount[8];
    __shared__ int shWarpOff[8];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;

    #pragma unroll 4
    for (int i = tid; i < HT_SIZE; i += 256) {
        shKeys[i] = -1;
        shMasks[i] = 0u;
    }
    __syncthreads();

    const int row = g * 8 + warp;
    bool failed = false;
    auto addMask = [&](int page, uint32_t mask) {
        uint32_t slot = (uint32_t(page) * 2654435761u) & HT_MASK;
        for (int probe = 0; probe < HT_SIZE; ++probe) {
            int32_t cur = shKeys[slot];
            if (cur == page) {
                const uint32_t prev = atomicOr(&shMasks[slot], mask);
                if (prev & mask) failed = true;
                return;
            }
            if (cur == -1) {
                const int32_t old = atomicCAS(&shKeys[slot], -1, page);
                if (old == -1 || old == page) {
                    const uint32_t prev = atomicOr(&shMasks[slot], mask);
                    if (prev & mask) failed = true;
                    return;
                }
            }
            slot = (slot + 1u) & HT_MASK;
        }
        failed = true;
    };

    if (row < rows) {
        const int32_t *rowIdx = indices + uint64_t(row) * width;
        const int vec4 = width >> 2;
        const uint32_t fullMask = 0x01010101u << warp;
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
        const int tail = (vec4 << 2) + lane;
        if (tail < width) {
            const int t = rowIdx[tail];
            if (t >= 0 && t < length) addMask(t >> 2, 1u << ((t & 3) * 8 + warp));
        }
    }
    if (tid == 0) shTotal = 0;
    if (__syncthreads_or(failed)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;
    const unsigned lanePrefixMask = (1u << lane) - 1u;
    for (int base = 0; base < HT_SIZE; base += 256) {
        const int idx = base + tid;
        const int32_t p = shKeys[idx];
        const bool valid = (p >= 0);
        if (!__syncthreads_or(valid)) continue;
        const unsigned ballot = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) shWarpCount[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = shTotal;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { shWarpOff[w] = acc; acc += shWarpCount[w]; }
            shTotal = acc;
        }
        __syncthreads();
        if (valid) {
            const int dst = shWarpOff[warp] + __popc(ballot & lanePrefixMask);
            if (dst < maxPlanPages) {
                outPages[dst] = p;
                outMasks[dst] = shMasks[idx];
            }
        }
    }
    __syncthreads();
    const int total = shTotal;
    if (tid == 0) planCounts[g] = (total <= maxPlanPages) ? total : -1;
}

// Phase 2 (SM75 Turing, Bq=4, G=4 -> M=16, Bn=16, D=256, 4 warps = 128 threads):
// Static SMEM = 21,712 B <= 21,760 B -> 3 CTAs/SM = 12 warps/SM (37.5% occupancy, +50% over Bq=8),
// halves union blowup vs Bq=8, and halves accO registers (accO[4] vs accO[8])!
template<bool Fp8 = false>
__global__ __launch_bounds__(128, 3) void Qwen4SparseFlashPage4Sm75G4Bq4(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[16][264];        //  8,448 B
    __shared__ __align__(32) union {
        half kv[16][264];                              //  8,448 B
        float outStage[16][64];                        //  4,096 B
    } shBuf;
    __shared__ __align__(32) half shQkPart[4][16][16]; //  2,048 B (M11C-1c: FP16 WMMA!)
    __shared__ __align__(32) half shP[16][16];         //    512 B
    __shared__ float shAlpha[16];                      //     64 B (reused for shRowSum in epilogue)
    __shared__ uint64_t shPageBaseK[4];                //     32 B
    __shared__ uint64_t shPageBaseV[4];                //     32 B
    __shared__ int32_t shTok[16];                      //     64 B
    __shared__ uint8_t shTokMask[16];                  //     16 B

    const int g = blockIdx.x;
    const int subGroups = max(1, queryHeads / (4 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 4;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..3
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    const int kvR0 = tid >> 5;        // 0..3
    const int kvR1 = kvR0 + 4;        // 4..7
    const int kvR2 = kvR0 + 8;        // 8..11
    const int kvR3 = kvR0 + 12;       // 12..15
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
        else return r;
    };
    auto offKFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[r], keyStride);
    };
    auto offVFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[r], valueStride);
    };

    // Load Q[16, 256] once into shQ[q*4 + h][col], pre-scaled by scale so QK FP16 WMMA stays in [-20, 20].
    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = tid + s * 128;      // 0..511
        const int r = i >> 5;             // 0..15
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int q = r >> 2;             // 0..3
        const int h = r & 3;              // 0..3
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase) {
        if (page4Contig) {
            if (tid < 4) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[tid] = address.Offset(true, kvHead, tok0, valueStride);
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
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
                    shTokMask[tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    shTok[tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[tid] = 0;
                    shTok[tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(accO[j], 0.0f);

    const int myQ = warp;                 // 0..3 (1 warp per query!)
    const int hHalf = lane >> 4;          // 0 or 1
    const int myCol16 = lane & 15;        // 0..15
    const int rA = myQ * 4 + hHalf;
    const int rB = rA + 2;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scaleLog2 = scale * LOG2E;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    uint4 kReg2 = make_uint4(0, 0, 0, 0), kReg3 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = unpackKV(loadRawKV(key, offKFor(kvR0) + kvC));
        if (shTokMask[kvR1]) kReg1 = unpackKV(loadRawKV(key, offKFor(kvR1) + kvC));
        if (shTokMask[kvR2]) kReg2 = unpackKV(loadRawKV(key, offKFor(kvR2) + kvC));
        if (shTokMask[kvR3]) kReg3 = unpackKV(loadRawKV(key, offKFor(kvR3) + kvC));
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 4) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = kReg2;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = kReg3;
        __syncthreads();

        // QK WMMA: 4 warps split K=256 into 4x64 (full-rate 130 TFLOP/s SM75 FP16 accum!).
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
            wmma::fill_fragment(qc, __float2half(0.0f));
            const int kBase = warp * 64;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[0][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            wmma::store_matrix_sync(&shQkPart[warp][0][0], qc, 16, wmma::mem_row_major);
        }

        // Overlap raw V loads with Softmax!
        RawKV vRaw0{}, vRaw1{}, vRaw2{}, vRaw3{};
        const uint8_t vm0 = shTokMask[kvR0], vm1 = shTokMask[kvR1], vm2 = shTokMask[kvR2], vm3 = shTokMask[kvR3];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(kvR1) + kvC);
        if (vm2) vRaw2 = loadRawKV(value, offVFor(kvR2) + kvC);
        if (vm3) vRaw3 = loadRawKV(value, offVFor(kvR3) + kvC);
        const uint8_t colMask = shTokMask[myCol16];
        __syncthreads();

        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const uint32_t halfMask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
        const uint32_t halfBallot = __ballot_sync(0xffffffffu, active) >> (lane & 16);
        const bool anyAct = (halfBallot & 0xffffu) != 0u;
        if (!anyAct) {
            if (myCol16 == 0) { shAlpha[rA] = 1.0f; shAlpha[rB] = 1.0f; }
            shP[rA][myCol16] = __float2half_rn(0.0f);
            shP[rB][myCol16] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(shQkPart[0][rA][myCol16]) + __half2float(shQkPart[1][rA][myCol16]) +
                                        __half2float(shQkPart[2][rA][myCol16]) + __half2float(shQkPart[3][rA][myCol16])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(shQkPart[0][rB][myCol16]) + __half2float(shQkPart[1][rB][myCol16]) +
                                        __half2float(shQkPart[2][rB][myCol16]) + __half2float(shQkPart[3][rB][myCol16])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(halfMask, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(halfMask, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(halfMask, tSum0, d);
                tSum1 += __shfl_xor_sync(halfMask, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (myCol16 == 0) { shAlpha[rA] = a0; shAlpha[rB] = a1; }
            shP[rA][myCol16] = __float2half_rn(p0);
            shP[rB][myCol16] = __float2half_rn(p1);
        }

        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = vm2 ? unpackKV(vRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = vm3 ? unpackKV(vRaw3) : make_uint4(0, 0, 0, 0);
        const int nextPBase = pBase + 4;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        RawKV kRaw0{}, kRaw1{}, kRaw2{}, kRaw3{};
        uint8_t km0 = 0, km1 = 0, km2 = 0, km3 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[kvR0]; km1 = shTokMask[kvR1]; km2 = shTokMask[kvR2]; km3 = shTokMask[kvR3];
            if (km0) kRaw0 = loadRawKV(key, offKFor(kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(kvR1) + kvC);
            if (km2) kRaw2 = loadRawKV(key, offKFor(kvR2) + kvC);
            if (km3) kRaw3 = loadRawKV(key, offKFor(kvR3) + kvC);
        }

        // PV WMMA: 4 warps split D=256 into 4x64 (full-rate 130 TFLOP/s FP16 tile MMA -> FP32 online accO!).
        {
            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa, &shP[0][0], 16);
            const int dBase = warp * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
            kReg2 = km2 ? unpackKV(kRaw2) : make_uint4(0, 0, 0, 0);
            kReg3 = km3 ? unpackKV(kRaw3) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
    }

    if (myCol16 == 0) {
        shAlpha[rA] = rowSum[0];
        shAlpha[rB] = rowSum[1];
    }
    __syncthreads();

    const float inv0 = shAlpha[accR0] > 0.0f ? __frcp_rn(shAlpha[accR0]) : 0.0f;
    const float inv1 = shAlpha[accR1] > 0.0f ? __frcp_rn(shAlpha[accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outR = tid >> 3;          // 0..15
    const int outC = tid & 7;           // 0..7
    const int outQ = outR >> 2;         // 0..3
    const int outH = outR & 3;          // 0..3
    const int outW = outC >> 1;         // 0..3
    const int outSub = (outC & 1) * 8;  // 0 or 8

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[0][warp * 16], accO[j], 64, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 64 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}

// Phase 2 (SM75 Turing, Bq=4, G=8 -> 2x(M=16), Bn=16, D=256, 8 warps = 256 threads):
// Shares a single K/V tile load & FP8 unpack across all 8 query heads per KV head (2x fewer HBM K/V reads!).
// Static SMEM = 16,896 (shQ) + 8,448 (shBuf union) + 1,024 (shP) + 128 (shAlpha) + 144 (meta) = 26,640 B <= 32 KiB
// -> 2 CTAs/SM = 16 warps/SM (50% occupancy on SM75 Turing, 0 spills, 100% FP32 accumulation).
template<bool Fp8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm75G8Bq4(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[2][16][264];        // 16,896 B
    __shared__ __align__(32) union {
        half kv[16][264];                                 //  8,448 B
        half qkPart[2][4][16][16];                        //  4,096 B (M11C-1c: FP16 WMMA!)
        float outStage[2][16][64];                        //  8,192 B
    } shBuf;
    __shared__ __align__(32) half shP[2][16][16];         //  1,024 B
    __shared__ float shAlpha[2][16];                      //    128 B
    __shared__ uint64_t shPageBaseK[4];                   //     32 B
    __shared__ uint64_t shPageBaseV[4];                   //     32 B
    __shared__ int32_t shTok[16];                         //     64 B
    __shared__ uint8_t shTokMask[16];                     //     16 B

    const int g = blockIdx.x;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..7
    const int hg = warp >> 2;         // 0..1 (head-group 0: heads 0..3, head-group 1: heads 4..7)
    const int subW = warp & 3;        // 0..3
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    const int kvR0 = tid >> 5;        // 0..7
    const int kvR1 = kvR0 + 8;        // 8..15
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
        else return r;
    };
    auto offKFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[r], keyStride);
    };
    auto offVFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[r], valueStride);
    };

    // Load Q[2][16][256] once into shQ[hg][q*4 + h4][col], pre-scaled by scale for FP16 WMMA.
    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = tid + s * 256;      // 0..1023
        const int row32 = i >> 5;         // 0..31
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int qHg = row32 >> 4;       // 0..1
        const int r = row32 & 15;         // 0..15
        const int q = r >> 2;             // 0..3
        const int h = qHg * 4 + (r & 3);  // 0..7
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[qHg][r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase) {
        if (page4Contig) {
            if (tid < 4) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[tid] = address.Offset(true, kvHead, tok0, valueStride);
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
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
                    shTokMask[tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    shTok[tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[tid] = 0;
                    shTok[tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(accO[j], 0.0f);

    const int myQ = subW;                 // 0..3
    const int hHalf = lane >> 4;          // 0 or 1
    const int myCol16 = lane & 15;        // 0..15
    const int rA = myQ * 4 + hHalf;
    const int rB = rA + 2;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scaleLog2 = scale * LOG2E;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = unpackKV(loadRawKV(key, offKFor(kvR0) + kvC));
        if (shTokMask[kvR1]) kReg1 = unpackKV(loadRawKV(key, offKFor(kvR1) + kvC));
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 4) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        __syncthreads();

        // M12C-5 Knife F: Issue raw V loads BEFORE QK WMMA so V HBM latency overlaps BOTH QK WMMA and Softmax!
        RawKV vRaw0{}, vRaw1{};
        const uint8_t vm0 = shTokMask[kvR0], vm1 = shTokMask[kvR1];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(kvR1) + kvC);
        const uint8_t colMask = shTokMask[myCol16];

        // QK WMMA: 2 head-groups x 4 warps each split K=256 into 4x64 (full-rate 130 TFLOP/s FP16 accum!).
        wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
        wmma::fill_fragment(qc, __float2half(0.0f));
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            const int kBase = subW * 64;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[hg][0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[0][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
        }
        __syncthreads(); // shBuf.kv is now dead; safe to alias shBuf.qkPart

        wmma::store_matrix_sync(&shBuf.qkPart[hg][subW][0][0], qc, 16, wmma::mem_row_major);
        __syncthreads();

        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const uint32_t halfMask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
        const uint32_t halfBallot = __ballot_sync(0xffffffffu, active) >> (lane & 16);
        const bool anyAct = (halfBallot & 0xffffu) != 0u;
        if (!anyAct) {
            if (myCol16 == 0) { shAlpha[hg][rA] = 1.0f; shAlpha[hg][rB] = 1.0f; }
            shP[hg][rA][myCol16] = __float2half_rn(0.0f);
            shP[hg][rB][myCol16] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(shBuf.qkPart[hg][0][rA][myCol16]) + __half2float(shBuf.qkPart[hg][1][rA][myCol16]) +
                                        __half2float(shBuf.qkPart[hg][2][rA][myCol16]) + __half2float(shBuf.qkPart[hg][3][rA][myCol16])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(shBuf.qkPart[hg][0][rB][myCol16]) + __half2float(shBuf.qkPart[hg][1][rB][myCol16]) +
                                        __half2float(shBuf.qkPart[hg][2][rB][myCol16]) + __half2float(shBuf.qkPart[hg][3][rB][myCol16])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(halfMask, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(halfMask, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(halfMask, tSum0, d);
                tSum1 += __shfl_xor_sync(halfMask, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (myCol16 == 0) { shAlpha[hg][rA] = a0; shAlpha[hg][rB] = a1; }
            shP[hg][rA][myCol16] = __float2half_rn(p0);
            shP[hg][rB][myCol16] = __float2half_rn(p1);
        }

        const uint4 vUnp0 = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        const uint4 vUnp1 = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        __syncthreads(); // shBuf.qkPart is now dead; safe to alias shBuf.kv

        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vUnp0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vUnp1;
        const int nextPBase = pBase + 4;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        RawKV kRaw0{}, kRaw1{};
        uint8_t km0 = 0, km1 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[kvR0]; km1 = shTokMask[kvR1];
            if (km0) kRaw0 = loadRawKV(key, offKFor(kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(kvR1) + kvC);
        }

        // PV WMMA: 2 head-groups x 4 warps split D=256 into 4x64 (full-rate 130 TFLOP/s FP16 tile MMA -> FP32 accO!).
        {
            const float a0 = shAlpha[hg][accR0];
            const float a1 = shAlpha[hg][accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa, &shP[hg][0][0], 16);
            const int dBase = subW * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
    }

    if (myCol16 == 0) {
        shAlpha[hg][rA] = rowSum[0];
        shAlpha[hg][rB] = rowSum[1];
    }
    __syncthreads();

    const float inv0 = shAlpha[hg][accR0] > 0.0f ? (1.0f / shAlpha[hg][accR0]) : 0.0f;
    const float inv1 = shAlpha[hg][accR1] > 0.0f ? (1.0f / shAlpha[hg][accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outRow32 = tid >> 3;          // 0..31
    const int outHg = outRow32 >> 4;        // 0..1
    const int outR = outRow32 & 15;         // 0..15
    const int outC = tid & 7;               // 0..7
    const int outQ = outR >> 2;             // 0..3
    const int outH = outHg * 4 + (outR & 3);// 0..7
    const int outW = outC >> 1;             // 0..3
    const int outSub = (outC & 1) * 8;      // 0 or 8

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[hg][0][subW * 16], accO[j], 64, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outHg][outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 64 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}


// M12C-2: SM75 Turing 256-thread (8 warps, 2 CTAs/SM = 16 warps/SM, +33% occupancy)
// Bq=4, G=4, Bn=32 (8 pages/iter -> 2x fewer barriers/softmax/rescales, accO[2] -> 0 spills!),
// with V prefetched BEFORE QK WMMA so V HBM latency overlaps QK WMMA + Softmax!
// Static SMEM = 8448 (shQ) + 16896 (shBuf) + 4096 (shQkPart) + 1024 (shP) + 64 (shAlpha) + 288 (meta) = 30,816 B <= 32 KiB.
template<bool Fp8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm75G4Bq4Bn32(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[16][264];            //  8,448 B
    __shared__ __align__(32) union {
        half kv[32][264];                                  // 16,896 B
        float outStage[16][128];                           //  8,192 B
    } shBuf;
    __shared__ __align__(32) half shQkPart[4][16][32];     //  4,096 B
    __shared__ __align__(32) half shP[16][32];             //  1,024 B
    __shared__ float shAlpha[16];                          //     64 B
    __shared__ uint64_t shPageBaseK[8];                    //     64 B
    __shared__ uint64_t shPageBaseV[8];                    //     64 B
    __shared__ int32_t shTok[32];                          //    128 B
    __shared__ uint8_t shTokMask[32];                      //     32 B

    const int g = blockIdx.x;
    const int subGroups = max(1, queryHeads / (4 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 4;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    const int kvR0 = tid >> 5;        // 0..7
    const int kvR1 = kvR0 + 8;        // 8..15
    const int kvR2 = kvR0 + 16;       // 16..23
    const int kvR3 = kvR0 + 24;       // 24..31
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
        else return r;
    };
    auto offKFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[r], keyStride);
    };
    auto offVFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[r], valueStride);
    };

    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i = tid + s * 256;      // 0..511
        const int r = i >> 5;             // 0..15
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int q = r >> 2;             // 0..3
        const int h = r & 3;              // 0..3
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase) {
        if (page4Contig) {
            if (tid < 8) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[tid] = address.Offset(true, kvHead, tok0, valueStride);
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    }
                } else {
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    shTokMask[tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    shTok[tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[tid] = 0;
                    shTok[tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[2];
    wmma::fill_fragment(accO[0], 0.0f);
    wmma::fill_fragment(accO[1], 0.0f);

    const int qkN = warp & 1;         // 0..1 (cols 0..15 / 16..31)
    const int qkK = warp >> 1;        // 0..3 (K 0..63 / 64..127 / 128..191 / 192..255)
    const int myQ = warp >> 1;        // 0..3 (2 warps per query: heads 0,1 and heads 2,3)
    const int hPair = warp & 1;       // 0..1
    const int rA = myQ * 4 + hPair * 2;
    const int rB = rA + 1;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    uint4 kReg2 = make_uint4(0, 0, 0, 0), kReg3 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = unpackKV(loadRawKV(key, offKFor(kvR0) + kvC));
        if (shTokMask[kvR1]) kReg1 = unpackKV(loadRawKV(key, offKFor(kvR1) + kvC));
        if (shTokMask[kvR2]) kReg2 = unpackKV(loadRawKV(key, offKFor(kvR2) + kvC));
        if (shTokMask[kvR3]) kReg3 = unpackKV(loadRawKV(key, offKFor(kvR3) + kvC));
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = kReg2;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = kReg3;
        __syncthreads();

        // Prefetch raw V BEFORE QK WMMA so V HBM latency overlaps BOTH QK WMMA and Softmax!
        RawKV vRaw0{}, vRaw1{}, vRaw2{}, vRaw3{};
        const uint8_t vm0 = shTokMask[kvR0], vm1 = shTokMask[kvR1], vm2 = shTokMask[kvR2], vm3 = shTokMask[kvR3];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(kvR1) + kvC);
        if (vm2) vRaw2 = loadRawKV(value, offVFor(kvR2) + kvC);
        if (vm3) vRaw3 = loadRawKV(value, offVFor(kvR3) + kvC);
        const uint8_t colMask = shTokMask[lane];

        // QK WMMA: 2 along N (32 keys) x 4 along K (256 dims), full-rate 130 TFLOP/s FP16 accum!
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
            wmma::fill_fragment(qc, __float2half(0.0f));
            const int kBase = qkK * 64;
            const int nOff = qkN * 16;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[nOff][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            wmma::store_matrix_sync(&shQkPart[qkK][0][nOff], qc, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // Online Softmax across 32 keys (1 full warp per 2 query heads -> 32 lanes = 32 keys!)
        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const bool anyAct = (__ballot_sync(0xffffffffu, active) != 0u);
        if (!anyAct) {
            if (lane == 0) { shAlpha[rA] = 1.0f; shAlpha[rB] = 1.0f; }
            shP[rA][lane] = __float2half_rn(0.0f);
            shP[rB][lane] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(shQkPart[0][rA][lane]) + __half2float(shQkPart[1][rA][lane]) +
                                        __half2float(shQkPart[2][rA][lane]) + __half2float(shQkPart[3][rA][lane])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(shQkPart[0][rB][lane]) + __half2float(shQkPart[1][rB][lane]) +
                                        __half2float(shQkPart[2][rB][lane]) + __half2float(shQkPart[3][rB][lane])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(0xffffffffu, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(0xffffffffu, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(0xffffffffu, tSum0, d);
                tSum1 += __shfl_xor_sync(0xffffffffu, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (lane == 0) { shAlpha[rA] = a0; shAlpha[rB] = a1; }
            shP[rA][lane] = __float2half_rn(p0);
            shP[rB][lane] = __float2half_rn(p1);
        }

        // Write unpacked V into shBuf.kv (dead since QK __syncthreads) + load next tile meta!
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = vm2 ? unpackKV(vRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = vm3 ? unpackKV(vRaw3) : make_uint4(0, 0, 0, 0);
        const int nextPBase = pBase + 8;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        // Prefetch next K BEFORE PV WMMA!
        RawKV kRaw0{}, kRaw1{}, kRaw2{}, kRaw3{};
        uint8_t km0 = 0, km1 = 0, km2 = 0, km3 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[kvR0]; km1 = shTokMask[kvR1]; km2 = shTokMask[kvR2]; km3 = shTokMask[kvR3];
            if (km0) kRaw0 = loadRawKV(key, offKFor(kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(kvR1) + kvC);
            if (km2) kRaw2 = loadRawKV(key, offKFor(kvR2) + kvC);
            if (km3) kRaw3 = loadRawKV(key, offKFor(kvR3) + kvC);
        }

        // PV WMMA: 8 warps split D=256 into 8x32 (only 2 tiles/warp -> accO[2], 0 spills!)
        {
            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa0, &shP[0][0], 32);
            wmma::load_matrix_sync(pa1, &shP[0][16], 32);
            const int dBase = warp * 32;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa0, vb, pv);
                wmma::load_matrix_sync(vb, &shBuf.kv[16][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa1, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
            kReg2 = km2 ? unpackKV(kRaw2) : make_uint4(0, 0, 0, 0);
            kReg3 = km3 ? unpackKV(kRaw3) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
    }

    if (lane == 0) {
        shAlpha[rA] = rowSum[0];
        shAlpha[rB] = rowSum[1];
    }
    __syncthreads();

    const float inv0 = shAlpha[accR0] > 0.0f ? __frcp_rn(shAlpha[accR0]) : 0.0f;
    const float inv1 = shAlpha[accR1] > 0.0f ? __frcp_rn(shAlpha[accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outR = tid >> 4;          // 0..15
    const int outC = tid & 15;          // 0..15
    const int outQ = outR >> 2;         // 0..3
    const int outH = outR & 3;          // 0..3
    const int outW = outC >> 1;         // 0..7
    const int outSub = (outC & 1) * 8;  // 0 or 8

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[0][warp * 16], accO[j], 128, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 32 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}

// M14-W1: Parallel 64-thread Merge-Path 2-Way Sorted-Merge Planner for Bq=2 (ZERO atomics, strictly ascending planPages
// for KV L2/DRAM/TLB locality at 64K..1M!) with automatic fail-safe fallback to the exact 2048-slot hash table on unsorted inputs.
__global__ __launch_bounds__(64, 4) void Qwen4SparsePage4PlanHashBq2(
        const int32_t * __restrict__ indices,
        int32_t * __restrict__ planPages,
        uint32_t * __restrict__ planMasks,
        int32_t * __restrict__ planCounts,
        int rows, int width, int length, int maxPlanPages,
        int kvShardHalf = -1, int kvPageLen = 0) {
    constexpr int HT_SIZE = 2048;
    constexpr uint32_t HT_MASK = HT_SIZE - 1;
    constexpr int MAX_ROW_PAGES = 520;
    __shared__ union {
        struct {
            int32_t rowPages[2][MAX_ROW_PAGES];   // 4,160 B
            uint8_t rowMasks[2][MAX_ROW_PAGES];   // 1,040 B
        } sm;
        struct {
            int32_t keys[HT_SIZE];                // 8,192 B
            uint32_t masks[HT_SIZE >> 2];         // 2,048 B
        } ht;
    } sh;
    __shared__ int shWarpCount[2];
    __shared__ int shWarpOff[2];
    __shared__ int shTotal;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const unsigned lanePrefixMask = (1u << lane) - 1u;

    const int row = g * 2 + warp;
    const bool pow2Page = (kvPageLen > 0) && ((kvPageLen & (kvPageLen - 1)) == 0);
    const int pageShiftMask = (kvPageLen >> 2) - 1;
    const int halfBlocks4 = kvPageLen >> 3;
    auto ownsPage = [&](int page) -> bool {
        if (kvShardHalf < 0 || kvPageLen <= 0) return true;
        const int inPageBlk = pow2Page ? (page & pageShiftMask) : (((page << 2) % kvPageLen) >> 2);
        return (inPageBlk >= halfBlocks4) == (kvShardHalf != 0);
    };

    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint32_t *outMasks = planMasks + size_t(g) * maxPlanPages;

    // Fast path: extract strictly ascending aligned 4-token pages per row, then 64-thread parallel Merge-Path union.
    bool fastOk = true;
    int myRowCount = 0;
    if (row < rows && width > 0) {
        const int32_t *rowIdx = indices + uint64_t(row) * width;
        const int numQuads = (width + 3) >> 2;
        const uint8_t fullMask8 = uint8_t(0x55u << warp);
        for (int base = 0; base < numQuads; base += 32) {
            const int j = base + lane;
            bool valid = false;
            int page = -1;
            uint8_t m8 = 0u;
            if (j < numQuads) {
                const int b = j << 2;
                const int t0 = rowIdx[b];
                const int t1 = (b + 1 < width) ? rowIdx[b + 1] : -1;
                const int t2 = (b + 2 < width) ? rowIdx[b + 2] : -1;
                const int t3 = (b + 3 < width) ? rowIdx[b + 3] : -1;
                if (t0 >= 0 && (t0 & 3) == 0 && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 && t3 < length) {
                    page = t0 >> 2;
                    m8 = fullMask8;
                    valid = ownsPage(page);
                } else {
                    const int ts[4] = {t0, t1, t2, t3};
                    int p = -1;
                    uint8_t accMask = 0u;
                    bool quadOk = true;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int tk = ts[k];
                        if (tk >= 0 && tk < length) {
                            const int pk = tk >> 2;
                            if (p < 0) p = pk;
                            else if (pk != p) { quadOk = false; break; }
                            const uint8_t bit = uint8_t(1u << (((tk & 3) << 1) + warp));
                            if (accMask & bit) { quadOk = false; break; }
                            accMask |= bit;
                        } else if (tk >= length) {
                            // Out-of-range positive token: match legacy hash ignore semantics
                        }
                    }
                    if (!quadOk) {
                        fastOk = false;
                    } else if (p >= 0) {
                        page = p;
                        m8 = accMask;
                        valid = ownsPage(page);
                    }
                }
            }
            const unsigned ballot = __ballot_sync(0xffffffffu, valid);
            if (ballot) {
                const int dst = myRowCount + __popc(ballot & lanePrefixMask);
                const int added = __popc(ballot);
                if (myRowCount + added > MAX_ROW_PAGES) {
                    fastOk = false;
                } else if (valid) {
                    sh.sm.rowPages[warp][dst] = page;
                    sh.sm.rowMasks[warp][dst] = m8;
                }
                myRowCount += added;
            }
        }
        for (int i = lane; i < myRowCount - 1; i += 32) {
            if (sh.sm.rowPages[warp][i] >= sh.sm.rowPages[warp][i + 1]) {
                fastOk = false;
            }
        }
    }
    if (lane == 0) shWarpCount[warp] = myRowCount;
    if (!__syncthreads_or(!fastOk)) {
        const int n0 = shWarpCount[0];
        const int n1 = shWarpCount[1];
        const int M = n0 + n1;
        if (M == 0) {
            if (tid == 0) planCounts[g] = 0;
            return;
        }
        const int32_t *A = sh.sm.rowPages[0];
        const int32_t *B = sh.sm.rowPages[1];
        const uint8_t *mA = sh.sm.rowMasks[0];
        const uint8_t *mB = sh.sm.rowMasks[1];
        auto coRank = [&](int d, int &iOut, int &jOut) {
            int lo = max(0, d - n1);
            int hi = min(d, n0);
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const int j = d - mid;
                if (A[mid] <= B[j - 1]) lo = mid + 1;
                else hi = mid;
            }
            iOut = lo;
            jOut = d - lo;
        };
        const int chunk = (M + 63) >> 6;
        const int d0 = min(M, tid * chunk);
        const int d1 = min(M, d0 + chunk);
        int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
        coRank(d0, i0, j0);
        coRank(d1, i1, j1);

        // Pass 1: count unique merged elements in this thread's [d0, d1) slice (0 extra registers).
        int locCnt = 0;
        {
            int i = i0, j = j0;
            while (i < i1 || j < j1) {
                const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
                if (takeA) {
                    ++locCnt;
                    ++i;
                } else {
                    if (!(i > 0 && A[i - 1] == B[j])) ++locCnt;
                    ++j;
                }
            }
        }
        // 64-thread inclusive->exclusive prefix sum of locCnt across 2 warps.
        int scan = locCnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += v;
        }
        if (lane == 31) shWarpOff[warp] = scan;
        __syncthreads();
        const int total = shWarpOff[0] + shWarpOff[1];
        if (total > maxPlanPages) {
            if (tid == 0) planCounts[g] = -1;
            return;
        }
        int outPos = (warp ? shWarpOff[0] : 0) + (scan - locCnt);

        // Pass 2: emit strictly ascending (page, m32) directly to global planPages/planMasks.
        {
            int i = i0, j = j0;
            while (i < i1 || j < j1) {
                const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
                if (takeA) {
                    const int32_t p = A[i];
                    uint32_t m8 = mA[i];
                    if (j < n1 && B[j] == p) m8 |= mB[j];
                    const uint32_t m32 = (m8 & 0x03u) | ((m8 & 0x0cu) << 6) |
                                         ((m8 & 0x30u) << 12) | ((m8 & 0xc0u) << 18);
                    outPages[outPos] = p;
                    outMasks[outPos] = m32;
                    ++outPos;
                    ++i;
                } else {
                    const int32_t p = B[j];
                    if (!(i > 0 && A[i - 1] == p)) {
                        const uint32_t m8 = mB[j];
                        const uint32_t m32 = (m8 & 0x03u) | ((m8 & 0x0cu) << 6) |
                                             ((m8 & 0x30u) << 12) | ((m8 & 0xc0u) << 18);
                        outPages[outPos] = p;
                        outMasks[outPos] = m32;
                        ++outPos;
                    }
                    ++j;
                }
            }
        }
        if (tid == 0) planCounts[g] = total;
        return;
    }

    // Fallback path: exact 2048-slot hash table for arbitrary unsorted/unaligned indices.
    #pragma unroll 4
    for (int i = tid; i < HT_SIZE; i += 64) {
        sh.ht.keys[i] = -1;
    }
    #pragma unroll 4
    for (int i = tid; i < (HT_SIZE >> 2); i += 64) {
        sh.ht.masks[i] = 0u;
    }
    __syncthreads();

    bool failed = false;
    auto addMask = [&](int page, uint32_t mask8) {
        if (!ownsPage(page)) return;
        uint32_t slot = (uint32_t(page) * 2654435761u) & HT_MASK;
        for (int probe = 0; probe < HT_SIZE; ++probe) {
            int32_t cur = sh.ht.keys[slot];
            if (cur == page) {
                const uint32_t shifted = mask8 << ((slot & 3u) << 3);
                const uint32_t prev = atomicOr(&sh.ht.masks[slot >> 2], shifted);
                if (prev & shifted) failed = true;
                return;
            }
            if (cur == -1) {
                const int32_t old = atomicCAS(&sh.ht.keys[slot], -1, page);
                if (old == -1 || old == page) {
                    const uint32_t shifted = mask8 << ((slot & 3u) << 3);
                    const uint32_t prev = atomicOr(&sh.ht.masks[slot >> 2], shifted);
                    if (prev & shifted) failed = true;
                    return;
                }
            }
            slot = (slot + 1u) & HT_MASK;
        }
        failed = true;
    };

    if (row < rows) {
        const int32_t *rowIdx = indices + uint64_t(row) * width;
        const int vec4 = width >> 2;
        const uint32_t fullMask8 = 0x55u << warp;
        for (int j = lane; j < vec4; j += 32) {
            const int b = j << 2;
            const int t0 = rowIdx[b + 0];
            const int t1 = rowIdx[b + 1];
            const int t2 = rowIdx[b + 2];
            const int t3 = rowIdx[b + 3];
            if (t0 >= 0 && (t0 & 3) == 0 && t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 && t3 < length) {
                addMask(t0 >> 2, fullMask8);
            } else {
                if (t0 >= 0 && t0 < length) addMask(t0 >> 2, 1u << (((t0 & 3) << 1) + warp));
                if (t1 >= 0 && t1 < length) addMask(t1 >> 2, 1u << (((t1 & 3) << 1) + warp));
                if (t2 >= 0 && t2 < length) addMask(t2 >> 2, 1u << (((t2 & 3) << 1) + warp));
                if (t3 >= 0 && t3 < length) addMask(t3 >> 2, 1u << (((t3 & 3) << 1) + warp));
            }
        }
        const int tail = (vec4 << 2) + lane;
        if (tail < width) {
            const int t = rowIdx[tail];
            if (t >= 0 && t < length) addMask(t >> 2, 1u << (((t & 3) << 1) + warp));
        }
    }
    if (tid == 0) shTotal = 0;
    if (__syncthreads_or(failed)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    for (int base = 0; base < HT_SIZE; base += 64) {
        const int idx = base + tid;
        const int32_t p = sh.ht.keys[idx];
        const bool valid = (p >= 0);
        if (!__syncthreads_or(valid)) continue;
        const unsigned ballot = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) shWarpCount[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            shWarpOff[0] = shTotal;
            shWarpOff[1] = shTotal + shWarpCount[0];
            shTotal += shWarpCount[0] + shWarpCount[1];
        }
        __syncthreads();
        if (valid) {
            const int dst = shWarpOff[warp] + __popc(ballot & lanePrefixMask);
            if (dst < maxPlanPages) {
                const uint32_t m8 = (sh.ht.masks[idx >> 2] >> ((idx & 3) << 3)) & 0xffu;
                const uint32_t m32 = (m8 & 0x03u) | ((m8 & 0x0cu) << 6) |
                                     ((m8 & 0x30u) << 12) | ((m8 & 0xc0u) << 18);
                outPages[dst] = p;
                outMasks[dst] = m32;
            }
        }
    }
    __syncthreads();
    if (tid == 0) planCounts[g] = (shTotal <= maxPlanPages) ? shTotal : -1;
}

// M13-B: SM75 Turing 256-thread (8 warps, 2 CTAs/SM = 16 warps/SM) for SPLIT=1 (groups==8)!
// Bq=2, G=8 -> M=16 (exact 1 WMMA tile, halves 4-query union bloat at 64K..1M!), Bn=32 (8 pages/iter ->
// 2.67x fewer barriers & softmax/rescales vs G8Bq4 Bn=16!), accO[2] zero register spills, V prefetched before QK WMMA.
// Wave 2b-1b: Zero-bank-conflict stride 40 (shQkPart/shP), double-buffered loadTileMeta (hides 872K page-table misses),
// zero-copy (localQ, peerQ), groupOffset for 4-quarter P2P pipelining.
// Static SMEM = 8448 (shQ) + 16896 (shBuf) + 5120 (shQkPart) + 1280 (shP) + 128 (Alpha/Max) + 576 (DB meta) = 32,448 B <= 32 KiB.
template<bool Fp8 = false, bool Mask8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm75G8Bq2Bn32(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr,
        float2 * __restrict__ lseOut = nullptr,
        const half * __restrict__ peerQuery = nullptr,
        int localHalf = 0,
        int groupOffset = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[16][264];            //  8,448 B
    __shared__ __align__(32) union {
        half kv[32][264];                                  // 16,896 B
        float outStage[16][128];                           //  8,192 B
    } shBuf;
    __shared__ __align__(32) half shQkPart[4][16][40];     //  5,120 B (stride 40: 0 bank conflicts!)
    __shared__ __align__(32) half shP[16][40];             //  1,280 B (stride 40: 0 bank conflicts!)
    __shared__ float shAlpha[16];                          //     64 B
    __shared__ float shRowMax[16];                         //     64 B
    __shared__ uint64_t shPageBaseK[2][8];                 //    128 B (double-buffered)
    __shared__ uint64_t shPageBaseV[2][8];                 //    128 B (double-buffered)
    __shared__ int32_t shTok[2][32];                       //    256 B (double-buffered)
    __shared__ uint8_t shTokMask[2][32];                   //     64 B (double-buffered)

    const int g = groupOffset + blockIdx.x;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 2;
    const int activeQ = min(2, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;
    const uint8_t *myMasks8 = reinterpret_cast<const uint8_t *>(planMasks) + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    const int kvR0 = tid >> 5;        // 0..7
    const int kvR1 = kvR0 + 8;        // 8..15
    const int kvR2 = kvR0 + 16;       // 16..23
    const int kvR3 = kvR0 + 24;       // 24..31
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8PairHi(r.x), Qwen4Fp8Pair(r.y), Qwen4Fp8PairHi(r.y));
        else return r;
    };
    auto offKFor = [&](int m, int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[m][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[m][r], keyStride);
    };
    auto offVFor = [&](int m, int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[m][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[m][r], valueStride);
    };

    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i = tid + s * 256;      // 0..511
        const int r = i >> 5;             // 0..15
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int q = r >> 3;             // 0..1
        const int h = r & 7;              // 0..7
        const half *qSrc = peerQuery ? (((h >> 2) == localHalf) ? query : peerQuery) : query;
        const int qHeadIdx = peerQuery ? (h & 3) : (firstHead + h);
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      qSrc + (uint64_t(qHeadIdx) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase, int mSlot) {
        if (page4Contig) {
            if (tid < 8) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[mSlot][tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[mSlot][tid] = address.Offset(true, kvHead, tok0, valueStride);
                    if constexpr (Mask8) {
                        const uint32_t m8 = myMasks8[pIdx];
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            shTokMask[mSlot][tid * 4 + si] = static_cast<uint8_t>((m8 >> (si * 2)) & 0x03u);
                        }
                    } else {
                        const uint32_t m4 = myMasks[pIdx];
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            shTokMask[mSlot][tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x03u);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[mSlot][tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    if constexpr (Mask8) {
                        const uint32_t m8 = myMasks8[pIdx];
                        shTokMask[mSlot][tid] = static_cast<uint8_t>((m8 >> (si * 2)) & 0x03u);
                    } else {
                        const uint32_t m4 = myMasks[pIdx];
                        shTokMask[mSlot][tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x03u);
                    }
                    shTok[mSlot][tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[mSlot][tid] = 0;
                    shTok[mSlot][tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[2];
    wmma::fill_fragment(accO[0], 0.0f);
    wmma::fill_fragment(accO[1], 0.0f);

    const int qkN = warp & 1;         // 0..1 (cols 0..15 / 16..31)
    const int qkK = warp >> 1;        // 0..3 (K 0..63 / 64..127 / 128..191 / 192..255)
    const int myQ = warp >> 2;        // 0..1 (warps 0..3 = q0 heads 0..7, warps 4..7 = q1 heads 0..7)
    const int rA = warp * 2;
    const int rB = rA + 1;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    int curMeta = 0;
    if (numActivePages > 0) loadTileMeta(0, 0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    uint4 kReg2 = make_uint4(0, 0, 0, 0), kReg3 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[0][kvR0]) kReg0 = unpackKV(loadRawKV(key, offKFor(0, kvR0) + kvC));
        if (shTokMask[0][kvR1]) kReg1 = unpackKV(loadRawKV(key, offKFor(0, kvR1) + kvC));
        if (shTokMask[0][kvR2]) kReg2 = unpackKV(loadRawKV(key, offKFor(0, kvR2) + kvC));
        if (shTokMask[0][kvR3]) kReg3 = unpackKV(loadRawKV(key, offKFor(0, kvR3) + kvC));
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = kReg2;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = kReg3;
        __syncthreads();

        // Prefetch raw V BEFORE QK WMMA so V HBM latency overlaps BOTH QK WMMA and Softmax!
        RawKV vRaw0{}, vRaw1{}, vRaw2{}, vRaw3{};
        const uint8_t vm0 = shTokMask[curMeta][kvR0], vm1 = shTokMask[curMeta][kvR1];
        const uint8_t vm2 = shTokMask[curMeta][kvR2], vm3 = shTokMask[curMeta][kvR3];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(curMeta, kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(curMeta, kvR1) + kvC);
        if (vm2) vRaw2 = loadRawKV(value, offVFor(curMeta, kvR2) + kvC);
        if (vm3) vRaw3 = loadRawKV(value, offVFor(curMeta, kvR3) + kvC);
        const uint8_t colMask = shTokMask[curMeta][lane];

        // Prefetch next tile meta into double-buffered slot BEFORE QK WMMA+Softmax (hides 872K page-table misses!)
        const int nextPBase = pBase + 8;
        const int nextMeta = curMeta ^ 1;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase, nextMeta);

        // QK WMMA: 2 along N (32 keys) x 4 along K (256 dims), full-rate 130 TFLOP/s FP16 accum!
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
            wmma::fill_fragment(qc, __float2half(0.0f));
            const int kBase = qkK * 64;
            const int nOff = qkN * 16;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[nOff][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            wmma::store_matrix_sync(&shQkPart[qkK][0][nOff], qc, 40, wmma::mem_row_major);
        }
        __syncthreads();

        // Online Softmax across 32 keys (1 full warp per 2 query heads -> 32 lanes = 32 keys!)
        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const bool anyAct = (__ballot_sync(0xffffffffu, active) != 0u);
        if (!anyAct) {
            if (lane == 0) { shAlpha[rA] = 1.0f; shAlpha[rB] = 1.0f; }
            shP[rA][lane] = __float2half_rn(0.0f);
            shP[rB][lane] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(shQkPart[0][rA][lane]) + __half2float(shQkPart[1][rA][lane]) +
                                        __half2float(shQkPart[2][rA][lane]) + __half2float(shQkPart[3][rA][lane])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(shQkPart[0][rB][lane]) + __half2float(shQkPart[1][rB][lane]) +
                                        __half2float(shQkPart[2][rB][lane]) + __half2float(shQkPart[3][rB][lane])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(0xffffffffu, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(0xffffffffu, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(0xffffffffu, tSum0, d);
                tSum1 += __shfl_xor_sync(0xffffffffu, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (lane == 0) { shAlpha[rA] = a0; shAlpha[rB] = a1; }
            shP[rA][lane] = __float2half_rn(p0);
            shP[rB][lane] = __float2half_rn(p1);
        }

        // Write unpacked V into shBuf.kv (dead since QK __syncthreads); nextMeta is already loaded!
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvC]) = vm2 ? unpackKV(vRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvC]) = vm3 ? unpackKV(vRaw3) : make_uint4(0, 0, 0, 0);
        __syncthreads();

        // Prefetch next K BEFORE PV WMMA using nextMeta!
        RawKV kRaw0{}, kRaw1{}, kRaw2{}, kRaw3{};
        uint8_t km0 = 0, km1 = 0, km2 = 0, km3 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[nextMeta][kvR0]; km1 = shTokMask[nextMeta][kvR1];
            km2 = shTokMask[nextMeta][kvR2]; km3 = shTokMask[nextMeta][kvR3];
            if (km0) kRaw0 = loadRawKV(key, offKFor(nextMeta, kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(nextMeta, kvR1) + kvC);
            if (km2) kRaw2 = loadRawKV(key, offKFor(nextMeta, kvR2) + kvC);
            if (km3) kRaw3 = loadRawKV(key, offKFor(nextMeta, kvR3) + kvC);
        }

        // PV WMMA: 8 warps split D=256 into 8x32 (only 2 tiles/warp -> accO[2], 0 spills!)
        {
            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa0, &shP[0][0], 40);
            wmma::load_matrix_sync(pa1, &shP[0][16], 40);
            const int dBase = warp * 32;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa0, vb, pv);
                wmma::load_matrix_sync(vb, &shBuf.kv[16][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa1, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
            kReg2 = km2 ? unpackKV(kRaw2) : make_uint4(0, 0, 0, 0);
            kReg3 = km3 ? unpackKV(kRaw3) : make_uint4(0, 0, 0, 0);
        }
        curMeta = nextMeta;
        __syncthreads();
    }

    if (lane == 0) {
        shAlpha[rA] = rowSum[0];
        shAlpha[rB] = rowSum[1];
        if (lseOut) {
            shRowMax[rA] = rowMax[0];
            shRowMax[rB] = rowMax[1];
        }
    }
    __syncthreads();
    if (lseOut && tid < 16) {
        const int q = tid >> 3;
        const int h = tid & 7;
        if (q < activeQ) {
            lseOut[uint64_t(firstHead + h) * sequence + (qStart + q)] = make_float2(shRowMax[tid], shAlpha[tid]);
        }
    }

    const float inv0 = shAlpha[accR0] > 0.0f ? __frcp_rn(shAlpha[accR0]) : 0.0f;
    const float inv1 = shAlpha[accR1] > 0.0f ? __frcp_rn(shAlpha[accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outR = tid >> 4;          // 0..15
    const int outC = tid & 15;          // 0..15
    const int outQ = outR >> 3;         // 0..1
    const int outH = outR & 7;          // 0..7
    const int outW = outC >> 1;         // 0..7
    const int outSub = (outC & 1) * 8;  // 0 or 8

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[0][warp * 16], accO[j], 128, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 32 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}

// M13-I: SM75 Turing 512-thread (16 warps, 1 CTA/SM = 16 warps/SM = 50% occupancy!) for Pair-Split-KV (G=8, Bq=4, Bn=32).
// Fuses two G8Bq2Bn32 tiles side-by-side sharing a SINGLE K/V HBM read & FP8 unpack across 4 queries x 8 heads = 32 rows!
// Halves CTAs (4096 -> 2048) and cuts KV HBM reads ~1.7x with accO[2] (0 register spills) & 35.5 KiB static SMEM <= 48 KiB.
template<bool Fp8 = false>
__global__ __launch_bounds__(512, 1) void Qwen4SparseFlashPage4Sm75G8Bq4Bn32(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr,
        float2 * __restrict__ lseOut = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    __shared__ __align__(32) half shQ[2][16][264];            // 16,896 B (qHalf 0: q=0,1; qHalf 1: q=2,3)
    __shared__ __align__(32) union {
        half kv[32][264];                                     // 16,896 B
        half qkPart[2][4][16][32];                            //  8,192 B (aliases kv)
        float outStage[2][16][128];                           // 16,384 B (aliases kv)
    } shBuf;
    __shared__ __align__(32) half shP[2][16][32];             //  2,048 B
    __shared__ float shAlpha[2][16];                          //    128 B
    __shared__ float shRowMax[2][16];                         //    128 B
    __shared__ uint64_t shPageBaseK[8];                       //     64 B
    __shared__ uint64_t shPageBaseV[8];                       //     64 B
    __shared__ int32_t shTok[32];                             //    128 B
    __shared__ uint8_t shTokMask[32];                         //     32 B

    const int g = blockIdx.x;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..15
    const int qh = warp >> 3;         // 0..1 (0: q=0,1; 1: q=2,3)
    const int subW = warp & 7;        // 0..7
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    // 512 threads load 32x256 (1024 uint4s) -> only 2 loads/thread!
    const int kvR0 = tid >> 5;        // 0..15
    const int kvR1 = kvR0 + 16;       // 16..31
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
        else return r;
    };
    auto offKFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[r], keyStride);
    };
    auto offVFor = [&](int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[r], valueStride);
    };

    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i = tid + s * 512;      // 0..1023
        const int row32 = i >> 5;         // 0..31
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int qHalfIdx = row32 >> 4;  // 0..1
        const int r = row32 & 15;         // 0..15
        const int q = (qHalfIdx << 1) + (r >> 3); // 0..3
        const int h = r & 7;              // 0..7
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[qHalfIdx][r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase) {
        if (page4Contig) {
            if (tid < 8) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[tid] = address.Offset(true, kvHead, tok0, valueStride);
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    }
                } else {
                    #pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    shTokMask[tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x0fu);
                    shTok[tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[tid] = 0;
                    shTok[tid] = 0;
                }
            }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[2];
    wmma::fill_fragment(accO[0], 0.0f);
    wmma::fill_fragment(accO[1], 0.0f);

    const int qkN = subW & 1;         // 0..1 (cols 0..15 / 16..31)
    const int qkK = subW >> 1;        // 0..3 (K 0..63 / 64..127 / 128..191 / 192..255)
    const int myQ = (qh << 1) + (subW >> 2); // 0..3
    const int rA = subW * 2;
    const int rB = rA + 1;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[kvR0]) kReg0 = unpackKV(loadRawKV(key, offKFor(kvR0) + kvC));
        if (shTokMask[kvR1]) kReg1 = unpackKV(loadRawKV(key, offKFor(kvR1) + kvC));
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        __syncthreads();

        // Prefetch raw V BEFORE QK WMMA so V HBM latency overlaps BOTH QK WMMA and Softmax!
        RawKV vRaw0{}, vRaw1{};
        const uint8_t vm0 = shTokMask[kvR0], vm1 = shTokMask[kvR1];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(kvR1) + kvC);
        const uint8_t colMask = shTokMask[lane];

        // QK WMMA: 2 query-halves x 2 along N (32 keys) x 4 along K (256 dims), full-rate FP16 accum!
        wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
        wmma::fill_fragment(qc, __float2half(0.0f));
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            const int kBase = qkK * 64;
            const int nOff = qkN * 16;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &shQ[qh][0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &shBuf.kv[nOff][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
        }
        __syncthreads(); // shBuf.kv is now dead; safe to alias shBuf.qkPart
        wmma::store_matrix_sync(&shBuf.qkPart[qh][qkK][0][qkN * 16], qc, 32, wmma::mem_row_major);
        __syncthreads();

        // Online Softmax across 32 keys (16 warps x 2 rows/warp = all 32 query-head rows in parallel!)
        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const bool anyAct = (__ballot_sync(0xffffffffu, active) != 0u);
        if (!anyAct) {
            if (lane == 0) { shAlpha[qh][rA] = 1.0f; shAlpha[qh][rB] = 1.0f; }
            shP[qh][rA][lane] = __float2half_rn(0.0f);
            shP[qh][rB][lane] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(shBuf.qkPart[qh][0][rA][lane]) + __half2float(shBuf.qkPart[qh][1][rA][lane]) +
                                        __half2float(shBuf.qkPart[qh][2][rA][lane]) + __half2float(shBuf.qkPart[qh][3][rA][lane])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(shBuf.qkPart[qh][0][rB][lane]) + __half2float(shBuf.qkPart[qh][1][rB][lane]) +
                                        __half2float(shBuf.qkPart[qh][2][rB][lane]) + __half2float(shBuf.qkPart[qh][3][rB][lane])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(0xffffffffu, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(0xffffffffu, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(0xffffffffu, tSum0, d);
                tSum1 += __shfl_xor_sync(0xffffffffu, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (lane == 0) { shAlpha[qh][rA] = a0; shAlpha[qh][rB] = a1; }
            shP[qh][rA][lane] = __float2half_rn(p0);
            shP[qh][rB][lane] = __float2half_rn(p1);
        }

        const uint4 vUnp0 = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        const uint4 vUnp1 = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        __syncthreads(); // shBuf.qkPart is now dead; safe to alias shBuf.kv

        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vUnp0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vUnp1;
        const int nextPBase = pBase + 8;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase);
        __syncthreads();

        // Prefetch next K BEFORE PV WMMA!
        RawKV kRaw0{}, kRaw1{};
        uint8_t km0 = 0, km1 = 0;
        if (nextPBase < numActivePages) {
            km0 = shTokMask[kvR0]; km1 = shTokMask[kvR1];
            if (km0) kRaw0 = loadRawKV(key, offKFor(kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(kvR1) + kvC);
        }

        // PV WMMA: 2 query-halves x 8 warps split D=256 into 8x32 (only accO[2] -> 0 spills!)
        {
            const float a0 = shAlpha[qh][accR0];
            const float a1 = shAlpha[qh][accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa0, &shP[qh][0][0], 32);
            wmma::load_matrix_sync(pa1, &shP[qh][0][16], 32);
            const int dBase = subW * 32;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &shBuf.kv[0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa0, vb, pv);
                wmma::load_matrix_sync(vb, &shBuf.kv[16][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa1, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            kReg0 = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            kReg1 = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
    }

    if (lane == 0) {
        shAlpha[qh][rA] = rowSum[0];
        shAlpha[qh][rB] = rowSum[1];
        if (lseOut) {
            shRowMax[qh][rA] = rowMax[0];
            shRowMax[qh][rB] = rowMax[1];
        }
    }
    __syncthreads();
    if (lseOut && tid < 32) {
        const int oQh = tid >> 4;
        const int oR = tid & 15;
        const int q = (oQh << 1) + (oR >> 3);
        const int h = oR & 7;
        if (q < activeQ) {
            lseOut[uint64_t(firstHead + h) * sequence + (qStart + q)] = make_float2(shRowMax[oQh][oR], shAlpha[oQh][oR]);
        }
    }

    const float inv0 = shAlpha[qh][accR0] > 0.0f ? __frcp_rn(shAlpha[qh][accR0]) : 0.0f;
    const float inv1 = shAlpha[qh][accR1] > 0.0f ? __frcp_rn(shAlpha[qh][accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outRow32 = tid >> 4;          // 0..31
    const int outQh = outRow32 >> 4;        // 0..1
    const int outR = outRow32 & 15;         // 0..15
    const int outC = tid & 15;              // 0..15
    const int outQ = (outQh << 1) + (outR >> 3); // 0..3
    const int outH = outR & 7;              // 0..7
    const int outW = outC >> 1;             // 0..7
    const int outSub = (outC & 1) * 8;      // 0 or 8

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&shBuf.outStage[qh][0][subW * 16], accO[j], 128, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outQh][outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 32 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}

// Wave 2b-2: 0-Atomic Direct-from-dQsaSel 2-Way Merge-Path Planner for Bq=2 (64 threads, 5,184 B SMEM -> 8+ CTAs/SM).
// Reads bitonic-sorted dQsaSel [rows, selectedK] directly (eliminating Qwen4QSAExpandIndicesKernel + 64 MiB qsaIndices),
// emits strictly ascending planPages & compact uint8_t planMasks8 (4x smaller than uint32_t) for 2-CTA/SM G8Bq2Bn32!
__global__ __launch_bounds__(64, 8) void Qwen4SparsePage4PlanDirectBq2(
        const int32_t * __restrict__ selectedBlocks,
        int32_t * __restrict__ planPages,
        uint8_t * __restrict__ planMasks8,
        int32_t * __restrict__ planCounts,
        int rows, int selectedK, int keyLength, int queryStart,
        int maxPlanPages, int kvShardHalf, int kvPageLen) {
    constexpr int MAX_ROW_PAGES = 516;
    __shared__ int32_t shRowPages[2][MAX_ROW_PAGES];   // 4,128 B
    __shared__ uint8_t shRowMasks[2][MAX_ROW_PAGES];   // 1,032 B
    __shared__ int shRowCnt[2];
    __shared__ int shWarpOff[2];

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const unsigned lanePrefixMask = (1u << lane) - 1u;

    const bool pow2Page = (kvPageLen > 0) && ((kvPageLen & (kvPageLen - 1)) == 0);
    const int pageShiftMask = (kvPageLen >> 2) - 1;
    const int halfBlocks4 = kvPageLen >> 3;
    auto ownsPage = [&](int page) -> bool {
        if (kvShardHalf < 0 || kvPageLen <= 0) return true;
        const int inPageBlk = pow2Page ? (page & pageShiftMask) : (((page << 2) % kvPageLen) >> 2);
        return (inPageBlk >= halfBlocks4) == (kvShardHalf != 0);
    };

    bool fastOk = (selectedK <= 512);
    int myCnt = 0;
    const int row = g * 2 + warp;
    if (fastOk && row < rows) {
        const int visibleLen = (queryStart >= 0) ? (queryStart + row + 1) : keyLength;
        const int rowBlocks = visibleLen >> 2;
        const int numSel = min(selectedK, rowBlocks);
        const int rem = visibleLen & 3;
        const int32_t *rowSel = selectedBlocks + uint64_t(row) * selectedK;
        for (int base = 0; base < numSel; base += 32) {
            const int j = base + lane;
            int p = -1;
            bool valid = false;
            if (j < numSel) {
                p = __ldg(rowSel + j);
                valid = (p >= 0 && (p * 4 + 3) < keyLength && ownsPage(p));
            }
            const unsigned ballot = __ballot_sync(0xffffffffu, valid);
            if (ballot) {
                const int added = __popc(ballot);
                if (myCnt + added > MAX_ROW_PAGES) {
                    fastOk = false;
                } else if (valid) {
                    const int dst = myCnt + __popc(ballot & lanePrefixMask);
                    shRowPages[warp][dst] = p;
                    shRowMasks[warp][dst] = 0x0Fu;
                }
                myCnt += added;
            }
        }
        if (rem > 0) {
            if (lane == 0) {
                uint8_t tailMask = 0u;
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (t < rem && (rowBlocks * 4 + t) < keyLength) tailMask |= uint8_t(1u << t);
                }
                if (tailMask && ownsPage(rowBlocks)) {
                    if (myCnt < MAX_ROW_PAGES) {
                        shRowPages[warp][myCnt] = rowBlocks;
                        shRowMasks[warp][myCnt] = tailMask;
                        ++myCnt;
                    } else {
                        fastOk = false;
                    }
                }
            }
            myCnt = __shfl_sync(0xffffffffu, myCnt, 0);
        }
        for (int i = lane; i < myCnt - 1; i += 32) {
            if (shRowPages[warp][i] >= shRowPages[warp][i + 1]) fastOk = false;
        }
    }
    if (lane == 0) shRowCnt[warp] = myCnt;
    if (__syncthreads_or(!fastOk)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    const int n0 = shRowCnt[0];
    const int n1 = shRowCnt[1];
    const int M = n0 + n1;
    if (M == 0) {
        if (tid == 0) planCounts[g] = 0;
        return;
    }
    const int32_t *A = shRowPages[0];
    const int32_t *B = shRowPages[1];
    const uint8_t *mA = shRowMasks[0];
    const uint8_t *mB = shRowMasks[1];
    auto coRank = [&](int d, int &iOut, int &jOut) {
        int lo = max(0, d - n1);
        int hi = min(d, n0);
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int j = d - mid;
            if (A[mid] <= B[j - 1]) lo = mid + 1;
            else hi = mid;
        }
        iOut = lo;
        jOut = d - lo;
    };
    const int chunk = (M + 63) >> 6;
    const int d0 = min(M, tid * chunk);
    const int d1 = min(M, d0 + chunk);
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
    coRank(d0, i0, j0);
    coRank(d1, i1, j1);

    int locCnt = 0;
    {
        int i = i0, j = j0;
        while (i < i1 || j < j1) {
            const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (takeA) { ++locCnt; ++i; }
            else { if (!(i > 0 && A[i - 1] == B[j])) ++locCnt; ++j; }
        }
    }
    int scan = locCnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += v;
    }
    if (lane == 31) shWarpOff[warp] = scan;
    __syncthreads();
    const int total = shWarpOff[0] + shWarpOff[1];
    if (total > maxPlanPages) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }
    int outPos = (warp ? shWarpOff[0] : 0) + (scan - locCnt);
    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint8_t *outMasks = planMasks8 + size_t(g) * maxPlanPages;
    auto spread4 = [](uint32_t x) -> uint32_t {
        x = (x | (x << 2)) & 0x33u;
        x = (x | (x << 1)) & 0x55u;
        return x;
    };
    {
        int i = i0, j = j0;
        while (i < i1 || j < j1) {
            const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (takeA) {
                const int32_t p = A[i];
                const uint32_t a4 = mA[i];
                const uint32_t b4 = (j < n1 && B[j] == p) ? mB[j] : 0u;
                outPages[outPos] = p;
                outMasks[outPos] = static_cast<uint8_t>(spread4(a4) | (spread4(b4) << 1));
                ++outPos;
                ++i;
            } else {
                const int32_t p = B[j];
                if (!(i > 0 && A[i - 1] == p)) {
                    outPages[outPos] = p;
                    outMasks[outPos] = static_cast<uint8_t>(spread4(mB[j]) << 1);
                    ++outPos;
                }
                ++j;
            }
        }
    }
    if (tid == 0) planCounts[g] = total;
}

// Wave 3A: 0-Atomic Direct-from-dQsaSel 2-Stage 4-Way Merge-Path Planner for Bq=4 (128 threads, 20,680 B SMEM -> 3 CTAs/SM).
// Reads bitonic-sorted dQsaSel [rows, selectedK] directly, emits strictly ascending planPages & uint16_t planMasks16
// (4 sub-tokens x 4 queries = 16 bits/page: bit (si*4 + q) = query q attends sub-token si) for G8Bq4Bn32DbKv!
__global__ __launch_bounds__(128, 3) void Qwen4SparsePage4PlanDirectBq4(
        const int32_t * __restrict__ selectedBlocks,
        int32_t * __restrict__ planPages,
        uint16_t * __restrict__ planMasks16,
        int32_t * __restrict__ planCounts,
        int rows, int selectedK, int keyLength, int queryStart,
        int maxPlanPages, int kvShardHalf, int kvPageLen) {
    constexpr int MAX_ROW_PAGES = 516;
    constexpr int MAX_PAIR_PAGES = 1032;
    __shared__ int32_t shRowPages[4][MAX_ROW_PAGES];   //  8,256 B
    __shared__ uint8_t shRowMasks[4][MAX_ROW_PAGES];   //  2,064 B
    __shared__ int32_t shPairPages[2][MAX_PAIR_PAGES]; //  8,256 B
    __shared__ uint8_t shPairMasks[2][MAX_PAIR_PAGES]; //  2,064 B
    __shared__ int shRowCnt[4];                        //     16 B
    __shared__ int shPairCnt[2];                       //      8 B
    __shared__ int shWarpOff[4];                       //     16 B

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const unsigned lanePrefixMask = (1u << lane) - 1u;

    const bool pow2Page = (kvPageLen > 0) && ((kvPageLen & (kvPageLen - 1)) == 0);
    const int pageShiftMask = (kvPageLen >> 2) - 1;
    const int halfBlocks4 = kvPageLen >> 3;
    auto ownsPage = [&](int page) -> bool {
        if (kvShardHalf < 0 || kvPageLen <= 0) return true;
        const int inPageBlk = pow2Page ? (page & pageShiftMask) : (((page << 2) % kvPageLen) >> 2);
        return (inPageBlk >= halfBlocks4) == (kvShardHalf != 0);
    };

    bool fastOk = (selectedK <= 512);
    int myCnt = 0;
    const int row = g * 4 + warp;
    if (fastOk && row < rows) {
        const int visibleLen = (queryStart >= 0) ? (queryStart + row + 1) : keyLength;
        const int rowBlocks = visibleLen >> 2;
        const int numSel = min(selectedK, rowBlocks);
        const int rem = visibleLen & 3;
        const int32_t *rowSel = selectedBlocks + uint64_t(row) * selectedK;
        for (int base = 0; base < numSel; base += 32) {
            const int j = base + lane;
            int p = -1;
            bool valid = false;
            if (j < numSel) {
                p = __ldg(rowSel + j);
                valid = (p >= 0 && (p * 4 + 3) < keyLength && ownsPage(p));
            }
            const unsigned ballot = __ballot_sync(0xffffffffu, valid);
            if (ballot) {
                const int added = __popc(ballot);
                if (myCnt + added > MAX_ROW_PAGES) {
                    fastOk = false;
                } else if (valid) {
                    const int dst = myCnt + __popc(ballot & lanePrefixMask);
                    shRowPages[warp][dst] = p;
                    shRowMasks[warp][dst] = 0x0Fu;
                }
                myCnt += added;
            }
        }
        if (rem > 0) {
            if (lane == 0) {
                uint8_t tailMask = 0u;
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (t < rem && (rowBlocks * 4 + t) < keyLength) tailMask |= uint8_t(1u << t);
                }
                if (tailMask && ownsPage(rowBlocks)) {
                    if (myCnt < MAX_ROW_PAGES) {
                        shRowPages[warp][myCnt] = rowBlocks;
                        shRowMasks[warp][myCnt] = tailMask;
                        ++myCnt;
                    } else {
                        fastOk = false;
                    }
                }
            }
            myCnt = __shfl_sync(0xffffffffu, myCnt, 0);
        }
        for (int i = lane; i < myCnt - 1; i += 32) {
            if (shRowPages[warp][i] >= shRowPages[warp][i + 1]) fastOk = false;
        }
    }
    if (lane == 0) shRowCnt[warp] = myCnt;
    if (__syncthreads_or(!fastOk)) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }

    auto spread4 = [](uint32_t x) -> uint32_t {
        x = (x | (x << 2)) & 0x33u;
        x = (x | (x << 1)) & 0x55u;
        return x;
    };
    auto spread2to4 = [](uint32_t x) -> uint32_t {
        x = (x | (x << 4)) & 0x0F0Fu;
        x = (x | (x << 2)) & 0x3333u;
        return x;
    };

    // Stage 2a: Two parallel 64-thread Merge-Paths: (row0,row1)->pair0 and (row2,row3)->pair1
    const int pi = warp >> 1;      // 0..1
    const int pairWarp = warp & 1; // 0..1
    const int pairTid = (pairWarp << 5) | lane; // 0..63
    const int pn0 = shRowCnt[pi * 2 + 0];
    const int pn1 = shRowCnt[pi * 2 + 1];
    const int pM = pn0 + pn1;
    int pI0 = 0, pJ0 = 0, pI1 = 0, pJ1 = 0;
    int pLocCnt = 0;
    const int32_t *pA = shRowPages[pi * 2 + 0];
    const int32_t *pB = shRowPages[pi * 2 + 1];
    const uint8_t *pmA = shRowMasks[pi * 2 + 0];
    const uint8_t *pmB = shRowMasks[pi * 2 + 1];
    if (pM > 0) {
        auto coRankP = [&](int d, int &iOut, int &jOut) {
            int lo = max(0, d - pn1);
            int hi = min(d, pn0);
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const int j = d - mid;
                if (pA[mid] <= pB[j - 1]) lo = mid + 1;
                else hi = mid;
            }
            iOut = lo;
            jOut = d - lo;
        };
        const int pChunk = (pM + 63) >> 6;
        const int pd0 = min(pM, pairTid * pChunk);
        const int pd1 = min(pM, pd0 + pChunk);
        coRankP(pd0, pI0, pJ0);
        coRankP(pd1, pI1, pJ1);
        int i = pI0, j = pJ0;
        while (i < pI1 || j < pJ1) {
            const bool takeA = (i < pI1) && (j == pJ1 || pA[i] <= pB[j]);
            if (takeA) { ++pLocCnt; ++i; }
            else { if (!(i > 0 && pA[i - 1] == pB[j])) ++pLocCnt; ++j; }
        }
    }
    int pScan = pLocCnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, pScan, off);
        if (lane >= off) pScan += v;
    }
    if (lane == 31) shWarpOff[warp] = pScan;
    __syncthreads();

    if (pairTid == 0) {
        shPairCnt[pi] = shWarpOff[pi * 2 + 0] + shWarpOff[pi * 2 + 1];
    }
    if (pM > 0) {
        int outPos = (pairWarp ? shWarpOff[pi * 2 + 0] : 0) + (pScan - pLocCnt);
        int32_t *dstP = shPairPages[pi];
        uint8_t *dstM = shPairMasks[pi];
        int i = pI0, j = pJ0;
        while (i < pI1 || j < pJ1) {
            const bool takeA = (i < pI1) && (j == pJ1 || pA[i] <= pB[j]);
            if (takeA) {
                const int32_t p = pA[i];
                const uint32_t a4 = pmA[i];
                const uint32_t b4 = (j < pn1 && pB[j] == p) ? pmB[j] : 0u;
                dstP[outPos] = p;
                dstM[outPos] = static_cast<uint8_t>(spread4(a4) | (spread4(b4) << 1));
                ++outPos;
                ++i;
            } else {
                const int32_t p = pB[j];
                if (!(i > 0 && pA[i - 1] == p)) {
                    dstP[outPos] = p;
                    dstM[outPos] = static_cast<uint8_t>(spread4(pmB[j]) << 1);
                    ++outPos;
                }
                ++j;
            }
        }
    }
    __syncthreads();

    // Stage 2b: 128-thread Merge-Path of (pair0, pair1) -> global planPages + uint16_t planMasks16
    const int n0 = shPairCnt[0];
    const int n1 = shPairCnt[1];
    const int M = n0 + n1;
    if (M == 0) {
        if (tid == 0) planCounts[g] = 0;
        return;
    }
    const int32_t *A = shPairPages[0];
    const int32_t *B = shPairPages[1];
    const uint8_t *mA = shPairMasks[0];
    const uint8_t *mB = shPairMasks[1];
    auto coRank = [&](int d, int &iOut, int &jOut) {
        int lo = max(0, d - n1);
        int hi = min(d, n0);
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int j = d - mid;
            if (A[mid] <= B[j - 1]) lo = mid + 1;
            else hi = mid;
        }
        iOut = lo;
        jOut = d - lo;
    };
    const int chunk = (M + 127) >> 7;
    const int d0 = min(M, tid * chunk);
    const int d1 = min(M, d0 + chunk);
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
    coRank(d0, i0, j0);
    coRank(d1, i1, j1);

    int locCnt = 0;
    {
        int i = i0, j = j0;
        while (i < i1 || j < j1) {
            const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (takeA) { ++locCnt; ++i; }
            else { if (!(i > 0 && A[i - 1] == B[j])) ++locCnt; ++j; }
        }
    }
    int scan = locCnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += v;
    }
    if (lane == 31) shWarpOff[warp] = scan;
    __syncthreads();

    const int total = shWarpOff[0] + shWarpOff[1] + shWarpOff[2] + shWarpOff[3];
    if (total > maxPlanPages) {
        if (tid == 0) planCounts[g] = -1;
        return;
    }
    const int warpBase = (warp > 0 ? shWarpOff[0] : 0) +
                         (warp > 1 ? shWarpOff[1] : 0) +
                         (warp > 2 ? shWarpOff[2] : 0);
    int outPos = warpBase + (scan - locCnt);
    int32_t *outPages = planPages + size_t(g) * maxPlanPages;
    uint16_t *outMasks = planMasks16 + size_t(g) * maxPlanPages;
    {
        int i = i0, j = j0;
        while (i < i1 || j < j1) {
            const bool takeA = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (takeA) {
                const int32_t p = A[i];
                const uint32_t a8 = mA[i];
                const uint32_t b8 = (j < n1 && B[j] == p) ? mB[j] : 0u;
                outPages[outPos] = p;
                outMasks[outPos] = static_cast<uint16_t>(spread2to4(a8) | (spread2to4(b8) << 2));
                ++outPos;
                ++i;
            } else {
                const int32_t p = B[j];
                if (!(i > 0 && A[i - 1] == p)) {
                    outPages[outPos] = p;
                    outMasks[outPos] = static_cast<uint16_t>(spread2to4(mB[j]) << 2);
                    ++outPos;
                }
                ++j;
            }
        }
    }
    if (tid == 0) planCounts[g] = total;
}

// Wave 3A: SM75 Turing 512-thread (16 warps, 1 CTA/SM, 64,352 B dyn SMEM) Double-Buffered-KV G8Bq4Bn32 kernel.
// Cuts QSA KV HBM reads ~37-40% vs G8Bq2Bn32 (AI 32->64 F/B), 0 bank conflicts (stride-40 shQkPart/shP),
// only 3 __syncthreads()/32-tok tile, DB-meta prefetch, dead-qHalf QK+PV skip, zero-copy (query, peerQuery), Mask16!
struct __align__(32) Sm75G8Bq4DbKvSmem {
    half shQ[2][16][264];            // 16,896 B (qHalf 0: q=0,1; qHalf 1: q=2,3)
    union {
        half kv[2][32][264];         // 33,792 B (kv[0]=K, kv[1]=V: zero K/V aliasing!)
        float outStage[2][16][128];  // 16,384 B (epilogue only)
    } buf;
    half shQkPart[2][4][16][40];     // 10,240 B (stride 40 = 0 bank conflicts, non-aliased!)
    half shP[2][16][40];             //  2,560 B (stride 40 = 0 bank conflicts)
    float shAlpha[2][16];            //    128 B
    float shRowMax[2][16];           //    128 B
    uint64_t shPageBaseK[2][8];      //    128 B (DB meta)
    uint64_t shPageBaseV[2][8];      //    128 B (DB meta)
    int32_t shTok[2][32];            //    256 B (DB meta non-contig fallback)
    uint8_t shTokMask[2][32];        //     64 B (DB meta: 4-bit mask per token)
    uint32_t shQhMask[2];            //      8 B (DB meta: OR of all 32 token masks for dead-qHalf skip)
};

template<bool Fp8 = false>
__global__ __launch_bounds__(512, 1) void Qwen4SparseFlashPage4Sm75G8Bq4Bn32DbKv(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint16_t * __restrict__ planMasks16,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr,
        float2 * __restrict__ lseOut = nullptr,
        const half * __restrict__ peerQuery = nullptr,
        int localHalf = 0,
        int groupOffset = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    extern __shared__ uint8_t rawDynSmem[];
    auto &smem = *reinterpret_cast<Sm75G8Bq4DbKvSmem *>(rawDynSmem);

    const int g = blockIdx.x + groupOffset;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint16_t *myMasks16 = planMasks16 + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..15
    const int qh = warp >> 3;         // 0..1 (0: q=0,1; 1: q=2,3)
    const int subW = warp & 7;        // 0..7
    const int lane = tid & 31;
    const int accR0 = lane >> 2;      // 0..7
    const int accR1 = accR0 + 8;      // 8..15

    // 512 threads load 32x256 (1024 uint4s) -> only 2 loads/thread!
    const int kvR0 = tid >> 5;        // 0..15
    const int kvR1 = kvR0 + 16;       // 16..31
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [&](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8Pair(r.x >> 16), Qwen4Fp8Pair(r.y), Qwen4Fp8Pair(r.y >> 16));
        else return r;
    };
    auto offKFor = [&](int mSlot, int r) -> uint64_t {
        return page4Contig ? (smem.shPageBaseK[mSlot][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, smem.shTok[mSlot][r], keyStride);
    };
    auto offVFor = [&](int mSlot, int r) -> uint64_t {
        return page4Contig ? (smem.shPageBaseV[mSlot][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, smem.shTok[mSlot][r], valueStride);
    };

    const half2 hScale = __float2half2_rn(scale);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i = tid + s * 512;      // 0..1023
        const int row32 = i >> 5;         // 0..31
        const int c = (i & 31) << 3;      // 0, 8, ..., 248
        const int qHalfIdx = row32 >> 4;  // 0..1
        const int r = row32 & 15;         // 0..15
        const int q = (qHalfIdx << 1) + (r >> 3); // 0..3
        const int h = r & 7;              // 0..7
        const half *qSrc = peerQuery ? (((h >> 2) == localHalf) ? query : peerQuery) : query;
        const int qHeadIdx = peerQuery ? (h & 3) : (firstHead + h);
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? *reinterpret_cast<const uint4 *>(
                      qSrc + (uint64_t(qHeadIdx) * sequence + (qStart + q)) * 256 + c)
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&smem.shQ[qHalfIdx][r][c]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase, int mSlot) {
        if (warp == 0) {
            uint32_t orM = 0u;
            if (page4Contig) {
                if (lane < 8) {
                    const int pIdx = pBase + lane;
                    if (pIdx < numActivePages) {
                        const uint32_t m16 = myMasks16[pIdx];
                        const int tok0 = myPages[pIdx] * 4;
                        smem.shPageBaseK[mSlot][lane] = address.Offset(false, kvHead, tok0, keyStride);
                        smem.shPageBaseV[mSlot][lane] = address.Offset(true, kvHead, tok0, valueStride);
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            const uint8_t mb = static_cast<uint8_t>((m16 >> (si * 4)) & 0x0Fu);
                            smem.shTokMask[mSlot][lane * 4 + si] = mb;
                            orM |= mb;
                        }
                    } else {
                        #pragma unroll
                        for (int si = 0; si < 4; ++si) smem.shTokMask[mSlot][lane * 4 + si] = 0;
                    }
                }
                orM |= __shfl_xor_sync(0xffffffffu, orM, 4);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 2);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 1);
            } else {
                const int pi = lane >> 2;
                const int si = lane & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m16 = myMasks16[pIdx];
                    const uint8_t mb = static_cast<uint8_t>((m16 >> (si * 4)) & 0x0Fu);
                    smem.shTokMask[mSlot][lane] = mb;
                    smem.shTok[mSlot][lane] = myPages[pIdx] * 4 + si;
                    orM = mb;
                } else {
                    smem.shTokMask[mSlot][lane] = 0;
                    smem.shTok[mSlot][lane] = 0;
                }
                orM |= __shfl_xor_sync(0xffffffffu, orM, 16);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 8);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 4);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 2);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 1);
            }
            if (lane == 0) smem.shQhMask[mSlot] = orM;
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[2];
    wmma::fill_fragment(accO[0], 0.0f);
    wmma::fill_fragment(accO[1], 0.0f);

    const int qkN = subW & 1;         // 0..1 (cols 0..15 / 16..31)
    const int qkK = subW >> 1;        // 0..3 (K 0..63 / 64..127 / 128..191 / 192..255)
    const int myQ = (qh << 1) + (subW >> 2); // 0..3
    const uint32_t myQhBitMask = qh ? 0x0Cu : 0x03u;
    const int rA = subW * 2;
    const int rB = rA + 1;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};

    int curMeta = 0;
    if (numActivePages > 0) loadTileMeta(0, 0);
    __syncthreads();

    if (numActivePages > 0) {
        const uint8_t km0 = smem.shTokMask[0][kvR0], km1 = smem.shTokMask[0][kvR1];
        *reinterpret_cast<uint4 *>(&smem.buf.kv[0][kvR0][kvC]) =
            km0 ? unpackKV(loadRawKV(key, offKFor(0, kvR0) + kvC)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&smem.buf.kv[0][kvR1][kvC]) =
            km1 ? unpackKV(loadRawKV(key, offKFor(0, kvR1) + kvC)) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        // Step 1: Prefetch V(cur) & nextMeta BEFORE QK WMMA; store QK into non-aliased stride-40 shQkPart & V(cur) into kv[1]
        RawKV vRaw0{}, vRaw1{};
        const uint8_t vm0 = smem.shTokMask[curMeta][kvR0], vm1 = smem.shTokMask[curMeta][kvR1];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(curMeta, kvR0) + kvC);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(curMeta, kvR1) + kvC);
        const uint8_t colMask = smem.shTokMask[curMeta][lane];
        const bool qhHasAct = ((smem.shQhMask[curMeta] & myQhBitMask) != 0u);

        const int nextPBase = pBase + 8;
        const int nextMeta = curMeta ^ 1;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase, nextMeta);

        if (qhHasAct) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> qc;
            wmma::fill_fragment(qc, __float2half(0.0f));
            const int kBase = qkK * 64;
            const int nOff = qkN * 16;
            #pragma unroll
            for (int d = 0; d < 64; d += 16) {
                wmma::load_matrix_sync(qa, &smem.shQ[qh][0][kBase + d], 264);
                wmma::load_matrix_sync(kb, &smem.buf.kv[0][nOff][kBase + d], 264);
                wmma::mma_sync(qc, qa, kb, qc);
            }
            wmma::store_matrix_sync(&smem.shQkPart[qh][qkK][0][nOff], qc, 40, wmma::mem_row_major);
        }

        // Write unpacked V(cur) into buf.kv[1] (dead since previous iter's bottom __syncthreads!)
        *reinterpret_cast<uint4 *>(&smem.buf.kv[1][kvR0][kvC]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&smem.buf.kv[1][kvR1][kvC]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        __syncthreads(); // Sync #1: shQkPart, nextMeta, and buf.kv[1]=V(cur) all ready!

        // Step 2: Prefetch next K BEFORE Softmax so K(next) overlaps BOTH Softmax and PV WMMA!
        RawKV kRaw0{}, kRaw1{};
        uint8_t km0 = 0, km1 = 0;
        if (nextPBase < numActivePages) {
            km0 = smem.shTokMask[nextMeta][kvR0]; km1 = smem.shTokMask[nextMeta][kvR1];
            if (km0) kRaw0 = loadRawKV(key, offKFor(nextMeta, kvR0) + kvC);
            if (km1) kRaw1 = loadRawKV(key, offKFor(nextMeta, kvR1) + kvC);
        }

        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const bool anyAct = (__ballot_sync(0xffffffffu, active) != 0u);
        if (!anyAct) {
            if (lane == 0) { smem.shAlpha[qh][rA] = 1.0f; smem.shAlpha[qh][rB] = 1.0f; }
            smem.shP[qh][rA][lane] = __float2half_rn(0.0f);
            smem.shP[qh][rB][lane] = __float2half_rn(0.0f);
        } else {
            const float s0 = active ? ((__half2float(smem.shQkPart[qh][0][rA][lane]) + __half2float(smem.shQkPart[qh][1][rA][lane]) +
                                        __half2float(smem.shQkPart[qh][2][rA][lane]) + __half2float(smem.shQkPart[qh][3][rA][lane])) * LOG2E) : -1.0e38f;
            const float s1 = active ? ((__half2float(smem.shQkPart[qh][0][rB][lane]) + __half2float(smem.shQkPart[qh][1][rB][lane]) +
                                        __half2float(smem.shQkPart[qh][2][rB][lane]) + __half2float(smem.shQkPart[qh][3][rB][lane])) * LOG2E) : -1.0e38f;
            float tMax0 = s0, tMax1 = s1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tMax0 = fmaxf(tMax0, __shfl_xor_sync(0xffffffffu, tMax0, d));
                tMax1 = fmaxf(tMax1, __shfl_xor_sync(0xffffffffu, tMax1, d));
            }
            const float newMax0 = fmaxf(rowMax[0], tMax0);
            const float newMax1 = fmaxf(rowMax[1], tMax1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - newMax0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - newMax1);
            const float p0 = active ? qwen4FastExp2(s0 - newMax0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(s1 - newMax1) : 0.0f;
            float tSum0 = p0, tSum1 = p1;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tSum0 += __shfl_xor_sync(0xffffffffu, tSum0, d);
                tSum1 += __shfl_xor_sync(0xffffffffu, tSum1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tSum0;
            rowSum[1] = rowSum[1] * a1 + tSum1;
            rowMax[0] = newMax0;
            rowMax[1] = newMax1;
            if (lane == 0) { smem.shAlpha[qh][rA] = a0; smem.shAlpha[qh][rB] = a1; }
            smem.shP[qh][rA][lane] = __float2half_rn(p0);
            smem.shP[qh][rB][lane] = __float2half_rn(p1);
        }
        __syncthreads(); // Sync #2: shP & shAlpha ready for PV WMMA!

        // Step 3: PV WMMA reads buf.kv[1]; simultaneously unpack & store K(next) into buf.kv[0] (dead since Sync #1!)
        if (qhHasAct) {
            const float a0 = smem.shAlpha[qh][accR0];
            const float a1 = smem.shAlpha[qh][accR1];
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> pv;
            wmma::load_matrix_sync(pa0, &smem.shP[qh][0][0], 40);
            wmma::load_matrix_sync(pa1, &smem.shP[qh][0][16], 40);
            const int dBase = subW * 32;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fill_fragment(pv, __float2half(0.0f));
                wmma::load_matrix_sync(vb, &smem.buf.kv[1][0][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa0, vb, pv);
                wmma::load_matrix_sync(vb, &smem.buf.kv[1][16][dBase + j * 16], 264);
                wmma::mma_sync(pv, pa1, vb, pv);
                accO[j].x[0] = fmaf(accO[j].x[0], a0, __half2float(pv.x[0]));
                accO[j].x[1] = fmaf(accO[j].x[1], a0, __half2float(pv.x[1]));
                accO[j].x[4] = fmaf(accO[j].x[4], a0, __half2float(pv.x[4]));
                accO[j].x[5] = fmaf(accO[j].x[5], a0, __half2float(pv.x[5]));
                accO[j].x[2] = fmaf(accO[j].x[2], a1, __half2float(pv.x[2]));
                accO[j].x[3] = fmaf(accO[j].x[3], a1, __half2float(pv.x[3]));
                accO[j].x[6] = fmaf(accO[j].x[6], a1, __half2float(pv.x[6]));
                accO[j].x[7] = fmaf(accO[j].x[7], a1, __half2float(pv.x[7]));
            }
        }
        if (nextPBase < numActivePages) {
            *reinterpret_cast<uint4 *>(&smem.buf.kv[0][kvR0][kvC]) = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&smem.buf.kv[0][kvR1][kvC]) = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
        }
        curMeta = nextMeta;
        __syncthreads(); // Sync #3: buf.kv[0]=K(next) ready & buf.kv[1] released for next iter!
    }

    if (lane == 0) {
        smem.shAlpha[qh][rA] = rowSum[0];
        smem.shAlpha[qh][rB] = rowSum[1];
        if (lseOut) {
            smem.shRowMax[qh][rA] = rowMax[0];
            smem.shRowMax[qh][rB] = rowMax[1];
        }
    }
    __syncthreads();
    if (lseOut && tid < 32) {
        const int oQh = tid >> 4;
        const int oR = tid & 15;
        const int q = (oQh << 1) + (oR >> 3);
        const int h = oR & 7;
        if (q < activeQ) {
            lseOut[uint64_t(firstHead + h) * sequence + (qStart + q)] = make_float2(smem.shRowMax[oQh][oR], smem.shAlpha[oQh][oR]);
        }
    }

    const float inv0 = smem.shAlpha[qh][accR0] > 0.0f ? __frcp_rn(smem.shAlpha[qh][accR0]) : 0.0f;
    const float inv1 = smem.shAlpha[qh][accR1] > 0.0f ? __frcp_rn(smem.shAlpha[qh][accR1]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        accO[j].x[0] *= inv0; accO[j].x[1] *= inv0; accO[j].x[4] *= inv0; accO[j].x[5] *= inv0;
        accO[j].x[2] *= inv1; accO[j].x[3] *= inv1; accO[j].x[6] *= inv1; accO[j].x[7] *= inv1;
    }

    const int outRow32 = tid >> 4;          // 0..31
    const int outQh = outRow32 >> 4;        // 0..1
    const int outR = outRow32 & 15;         // 0..15
    const int outC = tid & 15;              // 0..15
    const int outQ = (outQh << 1) + (outR >> 3); // 0..3
    const int outH = outR & 7;              // 0..7
    const int outW = outC >> 1;             // 0..7
    const int outSub = (outC & 1) * 8;      // 0 or 8

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&smem.buf.outStage[qh][0][subW * 16], accO[j], 128, wmma::mem_row_major);
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &smem.buf.outStage[outQh][outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 32 + j * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}

// M13-E: Exact base-2 LSE merge + optional sigmoid output gate for prefill Pair-Split-KV.
// localO: [8, seq, 256] FP16, localLse: [8, seq] float2{max_log2, sum},
// peerO: [4, seq, 256] FP16, peerLse: [4, seq] float2{max_log2, sum}.
// If gate != nullptr: output is token-major [1, seq, 4*256] FP16 (gated).
// If gate == nullptr: output is head-major  [4, seq, 256]   FP16 (ungated).
// Wave 2b-1b: Warp-uniform LSE merge (1 warp per (h, row), 0 int div/mod, 32x fewer exp2/rcp!) + row slice support.
__global__ void Qwen4PairSplitKvMergeGateKernel(
        const half * __restrict__ localO, const float2 * __restrict__ localLse,
        const half * __restrict__ peerO, const float2 * __restrict__ peerLse,
        const half * __restrict__ gate, half * __restrict__ output,
        int sequence, int localHalf, int rowStart = 0, int sliceRows = -1) {
    const int nRows = (sliceRows > 0) ? sliceRows : sequence;
    const int totalWarps = nRows * 4;
    const int lane = threadIdx.x & 31;
    const int warpsPerBlock = blockDim.x >> 5;
    for (int w = blockIdx.x * warpsPerBlock + (threadIdx.x >> 5); w < totalWarps; w += gridDim.x * warpsPerBlock) {
        const int h = w & 3;
        const int row = rowStart + (w >> 2);
        const int localH = localHalf * 4 + h;
        float wA = 0.0f, wB = 0.0f;
        if (lane == 0) {
            const float2 lA = __ldg(localLse + uint64_t(localH) * sequence + row);
            const float2 lB = __ldg(peerLse + uint64_t(h) * sequence + row);
            const bool hasA = (lA.y > 0.0f && lA.x > -1.0e30f);
            const bool hasB = (lB.y > 0.0f && lB.x > -1.0e30f);
            if (hasA && hasB) {
                const float mx = fmaxf(lA.x, lB.x);
                const float eA = lA.y * qwen4FastExp2(lA.x - mx);
                const float eB = lB.y * qwen4FastExp2(lB.x - mx);
                const float inv = __frcp_rn(eA + eB);
                wA = eA * inv;
                wB = eB * inv;
            } else if (hasA) {
                wA = 1.0f;
            } else if (hasB) {
                wB = 1.0f;
            }
        }
        wA = __shfl_sync(0xffffffffu, wA, 0);
        wB = __shfl_sync(0xffffffffu, wB, 0);
        union { uint4 u4; half2 h2[4]; } vA, vB, vOut;
        vA.u4 = __ldg(reinterpret_cast<const uint4 *>(localO + (uint64_t(localH) * sequence + row) * 256) + lane);
        vB.u4 = __ldg(reinterpret_cast<const uint4 *>(peerO + (uint64_t(h) * sequence + row) * 256) + lane);
        if (gate) {
            const uint64_t tokOff = (uint64_t(row) * 4 + h) * 32 + lane;
            union { uint4 u4; half2 h2[4]; } vG;
            vG.u4 = __ldg(reinterpret_cast<const uint4 *>(gate) + tokOff);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 a = __half22float2(vA.h2[k]);
                const float2 b = __half22float2(vB.h2[k]);
                const float2 g = __half22float2(vG.h2[k]);
                vOut.h2[k] = __floats2half2_rn(
                    fmaf(a.x, wA, b.x * wB) * __frcp_rn(1.0f + __expf(-g.x)),
                    fmaf(a.y, wA, b.y * wB) * __frcp_rn(1.0f + __expf(-g.y)));
            }
            reinterpret_cast<uint4 *>(output)[tokOff] = vOut.u4;
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 a = __half22float2(vA.h2[k]);
                const float2 b = __half22float2(vB.h2[k]);
                vOut.h2[k] = __floats2half2_rn(fmaf(a.x, wA, b.x * wB), fmaf(a.y, wA, b.y * wB));
            }
            reinterpret_cast<uint4 *>(output + (uint64_t(h) * sequence + row) * 256)[lane] = vOut.u4;
        }
    }
}

// M13-E: Merge peer's half-page tokens into dense gathered K/V ([kvHeads, len, 256] FP16) for short/dense prefill.
__global__ void Qwen4PairMergeDenseKVKernel(
        uint4 * __restrict__ localK, uint4 * __restrict__ localV,
        const uint4 * __restrict__ peerK, const uint4 * __restrict__ peerV,
        const int32_t * __restrict__ indices, int kvHeads, int len, int kvShardHalf, int pageLen) {
    const int halfLen = pageLen >> 1;
    const int totalVecs = kvHeads * len * 32;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < totalVecs; idx += gridDim.x * blockDim.x) {
        const int selected = (idx >> 5) % len;
        const int tok = indices ? indices[selected] : selected;
        if (tok >= 0 && ((tok % pageLen) >= halfLen) != (kvShardHalf != 0)) {
            localK[idx] = __ldg(peerK + idx);
            localV[idx] = __ldg(peerV + idx);
        }
    }
}

// Phase 4C-1: 2-CTA/SM PTX ldmatrix + mma.m16n8k8 Bq=4, Bn=32 (KD=128 2-phase, 0 shQkPart, 28.1 KiB static SMEM!).
// Cuts 10-layer QSA KV HBM reads by 31-40%, verified maxAbsErr=0.000140 vs FP64, STACK:0, 287.6 GB/s on T10.
template<bool Fp8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm75G8Bq4Bn32Ptx(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint16_t * __restrict__ planMasks16,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr,
        float2 * __restrict__ lseOut = nullptr,
        const half * __restrict__ peerQuery = nullptr,
        int localHalf = 0,
        int groupOffset = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(32) union {
        half shQ[32][256];       // 16,384 B (XOR-swizzled: col8 ^ (row & 7))
        float outStage[32][128]; // 16,384 B (epilogue only!)
    } qOut;
    __shared__ __align__(32) half shKV[32][128]; // 8,192 B (XOR-swizzled: col8 ^ (row & 7))
    __shared__ __align__(32) half shP[32][40];   // 2,560 B (stride 40: 0 bank conflicts)
    __shared__ float shTmpMax[2][16][4];         //   512 B
    __shared__ float shTmpSum[2][16][4];         //   512 B
    __shared__ uint64_t shPageBaseK[2][8];       //   128 B
    __shared__ uint64_t shPageBaseV[2][8];       //   128 B
    __shared__ int32_t shTok[2][32];             //   256 B
    __shared__ uint8_t shTokMask[2][32];         //    64 B
    __shared__ uint32_t shTileOrMask[2];         //     8 B

    const int g = blockIdx.x + groupOffset;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 4;
    const int activeQ = min(4, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint16_t *myMasks16 = planMasks16 + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1 (0: q=0,1; 1: q=2,3)
    const int wn = warp & 3;     // 0..3
    const int accR0 = lane >> 2; // 0..7
    const int accR1 = accR0 + 8; // 8..15
    const int tid4 = lane & 3;   // 0..3
    const int q0Idx = wm * 2;
    const int q1Idx = wm * 2 + 1;

    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    auto smemU32 = [](const void *p) -> uint32_t {
        return static_cast<uint32_t>(__cvta_generic_to_shared(p));
    };

    // Load Q [32][256] pre-scaled by `scale` into XOR-swizzled qOut.shQ
    const half2 hScale = __float2half2_rn(scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 5;
        const int c8 = idx & 31;
        const int q = r >> 3;
        const int h = r & 7;
        const half *qSrc = peerQuery ? (((h >> 2) == localHalf) ? query : peerQuery) : query;
        const int qHeadIdx = peerQuery ? (h & 3) : (firstHead + h);
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
            ? __ldg(reinterpret_cast<const uint4 *>(
                  qSrc + (uint64_t(qHeadIdx) * sequence + (qStart + q)) * 256 + (c8 << 3)))
            : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        const int sc8 = c8 ^ (r & 7);
        *reinterpret_cast<uint4 *>(&qOut.shQ[r][sc8 << 3]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase, int mSlot) {
        if (warp == 0) {
            uint32_t orM = 0u;
            if (page4Contig) {
                if (lane < 8) {
                    const int pIdx = pBase + lane;
                    if (pIdx < numActivePages) {
                        const uint32_t m16 = myMasks16[pIdx];
                        const int tok0 = myPages[pIdx] * 4;
                        shPageBaseK[mSlot][lane] = address.Offset(false, kvHead, tok0, keyStride);
                        shPageBaseV[mSlot][lane] = address.Offset(true, kvHead, tok0, valueStride);
#pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            const uint8_t mb = static_cast<uint8_t>((m16 >> (si * 4)) & 0x0Fu);
                            shTokMask[mSlot][lane * 4 + si] = mb;
                            orM |= mb;
                        }
                    } else {
                        shPageBaseK[mSlot][lane] = 0ULL;
                        shPageBaseV[mSlot][lane] = 0ULL;
#pragma unroll
                        for (int si = 0; si < 4; ++si) shTokMask[mSlot][lane * 4 + si] = 0;
                    }
                }
                orM |= __shfl_xor_sync(0xffffffffu, orM, 4);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 2);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 1);
            } else {
                const int pi = lane >> 2;
                const int si = lane & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m16 = myMasks16[pIdx];
                    const uint8_t mb = static_cast<uint8_t>((m16 >> (si * 4)) & 0x0Fu);
                    shTokMask[mSlot][lane] = mb;
                    shTok[mSlot][lane] = myPages[pIdx] * 4 + si;
                    orM = mb;
                } else {
                    shTokMask[mSlot][lane] = 0;
                    shTok[mSlot][lane] = 0;
                }
                orM |= __shfl_xor_sync(0xffffffffu, orM, 16);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 8);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 4);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 2);
                orM |= __shfl_xor_sync(0xffffffffu, orM, 1);
            }
            if (lane == 0) shTileOrMask[mSlot] = orM;
        }
    };

    const int kvR0 = tid >> 4;
    const int kvR1 = kvR0 + 16;
    const int kvC8 = tid & 15;
    const int kvSc8_0 = kvC8 ^ (kvR0 & 7);
    const int kvSc8_1 = kvC8 ^ (kvR1 & 7);

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto offKFor = [&](int mSlot, int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[mSlot][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[mSlot][r], keyStride);
    };
    auto offVFor = [&](int mSlot, int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[mSlot][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[mSlot][r], valueStride);
    };
    auto loadRawOne = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto loadHalfKV = [&](bool isV, int mSlot, int dOff, RawKV &raw0, RawKV &raw1, uint8_t &m0, uint8_t &m1) {
        m0 = shTokMask[mSlot][kvR0];
        m1 = shTokMask[mSlot][kvR1];
        const int colOff = dOff + (kvC8 << 3);
        const half *ptr = isV ? value : key;
        if (m0) raw0 = loadRawOne(ptr, (isV ? offVFor(mSlot, kvR0) : offKFor(mSlot, kvR0)) + colOff);
        if (m1) raw1 = loadRawOne(ptr, (isV ? offVFor(mSlot, kvR1) : offKFor(mSlot, kvR1)) + colOff);
    };
    auto unpackOne = [](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8PairHi(r.x), Qwen4Fp8Pair(r.y), Qwen4Fp8PairHi(r.y));
        else return r;
    };
    auto unpackAndStoreKV = [&](RawKV raw0, RawKV raw1, uint8_t m0, uint8_t m1) {
        *reinterpret_cast<uint4 *>(&shKV[kvR0][kvSc8_0 << 3]) = m0 ? unpackOne(raw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shKV[kvR1][kvSc8_1 << 3]) = m1 ? unpackOne(raw1) : make_uint4(0, 0, 0, 0);
    };

    float oAcc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        oAcc[j][0] = 0.0f; oAcc[j][1] = 0.0f; oAcc[j][2] = 0.0f; oAcc[j][3] = 0.0f;
    }
    float rowMax0 = -1.0e38f, rowMax1 = -1.0e38f;
    float rowSum0 = 0.0f, rowSum1 = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint32_t myWmBits = wm ? 0x0Cu : 0x03u;
    const int qrBase = wm * 16 + (lane & 15);
    const int krBase = wn * 8 + (lane & 7);
    const int pRow = wm * 16 + (lane & 15);

    int curMeta = 0;
    if (numActivePages > 0) loadTileMeta(0, 0);
    __syncthreads();

    RawKV kLo0{}, kLo1{};
    uint8_t km0 = 0, km1 = 0;
    if (numActivePages > 0) {
        loadHalfKV(false, 0, 0, kLo0, kLo1, km0, km1);
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        const int nextPBase = pBase + 8;
        const int nextMeta = curMeta ^ 1;
        const uint32_t tileOr = shTileOrMask[curMeta];
        const bool wmActive = ((tileOr & myWmBits) != 0u);

        unpackAndStoreKV(kLo0, kLo1, km0, km1);
        __syncthreads();

        RawKV kHi0{}, kHi1{};
        uint8_t khm0 = 0, khm1 = 0;
        loadHalfKV(false, curMeta, 128, kHi0, kHi1, khm0, khm1);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (wmActive) {
#pragma unroll
            for (int d8 = 0; d8 < 16; d8 += 2) {
                uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                const int qc8 = (d8 + (lane >> 4)) ^ (qrBase & 7);
                const int kc8 = (d8 + ((lane >> 3) & 1)) ^ (krBase & 7);
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3)
                             : "r"(smemU32(&qOut.shQ[qrBase][qc8 << 3])));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(kb0), "=r"(kb1)
                             : "r"(smemU32(&shKV[krBase][kc8 << 3])));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(qa0), "r"(qa1), "r"(kb0), "r"(qa2), "r"(qa3), "r"(kb1));
            }
        }
        __syncthreads();

        unpackAndStoreKV(kHi0, kHi1, khm0, khm1);
        __syncthreads();

        RawKV vLo0{}, vLo1{};
        uint8_t vm0 = 0, vm1 = 0;
        loadHalfKV(true, curMeta, 0, vLo0, vLo1, vm0, vm1);
        if (nextPBase < numActivePages) loadTileMeta(nextPBase, nextMeta);

        if (wmActive) {
#pragma unroll
            for (int d8 = 0; d8 < 16; d8 += 2) {
                uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                const int qc8 = ((16 + d8) + (lane >> 4)) ^ (qrBase & 7);
                const int kc8 = (d8 + ((lane >> 3) & 1)) ^ (krBase & 7);
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3)
                             : "r"(smemU32(&qOut.shQ[qrBase][qc8 << 3])));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(kb0), "=r"(kb1)
                             : "r"(smemU32(&shKV[krBase][kc8 << 3])));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(qa0), "r"(qa1), "r"(kb0), "r"(qa2), "r"(qa3), "r"(kb1));
            }
        }

        const int col0 = wn * 8 + tid4 * 2;
        const uint8_t cm0 = shTokMask[curMeta][col0];
        const uint8_t cm1 = shTokMask[curMeta][col0 + 1];
        const bool act00 = ((cm0 >> q0Idx) & 1u) != 0u;
        const bool act01 = ((cm1 >> q0Idx) & 1u) != 0u;
        const bool act10 = ((cm0 >> q1Idx) & 1u) != 0u;
        const bool act11 = ((cm1 >> q1Idx) & 1u) != 0u;
        s0 = act00 ? (s0 * LOG2E) : -1.0e38f;
        s1 = act01 ? (s1 * LOG2E) : -1.0e38f;
        s2 = act10 ? (s2 * LOG2E) : -1.0e38f;
        s3 = act11 ? (s3 * LOG2E) : -1.0e38f;

        float lm0 = fmaxf(s0, s1);
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 1));
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 2));
        float lm1 = fmaxf(s2, s3);
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 1));
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 2));
        if (tid4 == 0) {
            shTmpMax[wm][accR0][wn] = lm0;
            shTmpMax[wm][accR1][wn] = lm1;
        }
        __syncthreads();

        unpackAndStoreKV(vLo0, vLo1, vm0, vm1);

        const float tm0 = fmaxf(fmaxf(shTmpMax[wm][accR0][0], shTmpMax[wm][accR0][1]),
                                fmaxf(shTmpMax[wm][accR0][2], shTmpMax[wm][accR0][3]));
        const float tm1 = fmaxf(fmaxf(shTmpMax[wm][accR1][0], shTmpMax[wm][accR1][1]),
                                fmaxf(shTmpMax[wm][accR1][2], shTmpMax[wm][accR1][3]));
        float alpha0 = 1.0f, p0 = 0.0f, p1 = 0.0f;
        if (tm0 > -1.0e30f) {
            const float nm0 = fmaxf(rowMax0, tm0);
            alpha0 = (rowMax0 <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax0 - nm0);
            p0 = act00 ? qwen4FastExp2(s0 - nm0) : 0.0f;
            p1 = act01 ? qwen4FastExp2(s1 - nm0) : 0.0f;
            rowMax0 = nm0;
        }
        float alpha1 = 1.0f, p2 = 0.0f, p3 = 0.0f;
        if (tm1 > -1.0e30f) {
            const float nm1 = fmaxf(rowMax1, tm1);
            alpha1 = (rowMax1 <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax1 - nm1);
            p2 = act10 ? qwen4FastExp2(s2 - nm1) : 0.0f;
            p3 = act11 ? qwen4FastExp2(s3 - nm1) : 0.0f;
            rowMax1 = nm1;
        }
        *reinterpret_cast<half2 *>(&shP[wm * 16 + accR0][col0]) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2 *>(&shP[wm * 16 + accR1][col0]) = __floats2half2_rn(p2, p3);

        float ls0 = p0 + p1;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        float ls1 = p2 + p3;
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        if (tid4 == 0) {
            shTmpSum[wm][accR0][wn] = ls0;
            shTmpSum[wm][accR1][wn] = ls1;
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            oAcc[j][0] *= alpha0; oAcc[j][1] *= alpha0;
            oAcc[j][2] *= alpha1; oAcc[j][3] *= alpha1;
        }
        __syncthreads();

        rowSum0 = rowSum0 * alpha0 + (shTmpSum[wm][accR0][0] + shTmpSum[wm][accR0][1] +
                                      shTmpSum[wm][accR0][2] + shTmpSum[wm][accR0][3]);
        rowSum1 = rowSum1 * alpha1 + (shTmpSum[wm][accR1][0] + shTmpSum[wm][accR1][1] +
                                      shTmpSum[wm][accR1][2] + shTmpSum[wm][accR1][3]);

        RawKV vHi0{}, vHi1{};
        uint8_t vhm0 = 0, vhm1 = 0;
        loadHalfKV(true, curMeta, 128, vHi0, vHi1, vhm0, vhm1);

        if (wmActive) {
#pragma unroll
            for (int kb = 0; kb < 32; kb += 16) {
                uint32_t pa0, pa1, pa2, pa3;
                const int pc = kb + (lane >> 4) * 8;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(pa0), "=r"(pa1), "=r"(pa2), "=r"(pa3)
                             : "r"(smemU32(&shP[pRow][pc])));
                {
                    uint32_t vb0, vb1, vb2, vb3;
                    const int vr = kb + (lane & 7);
                    const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(smemU32(&shKV[vr][vc8 << 3])));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[0][0]), "+f"(oAcc[0][1]), "+f"(oAcc[0][2]), "+f"(oAcc[0][3]) : "r"(pa0), "r"(pa1), "r"(vb0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[1][0]), "+f"(oAcc[1][1]), "+f"(oAcc[1][2]), "+f"(oAcc[1][3]) : "r"(pa0), "r"(pa1), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[2][0]), "+f"(oAcc[2][1]), "+f"(oAcc[2][2]), "+f"(oAcc[2][3]) : "r"(pa0), "r"(pa1), "r"(vb2));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[3][0]), "+f"(oAcc[3][1]), "+f"(oAcc[3][2]), "+f"(oAcc[3][3]) : "r"(pa0), "r"(pa1), "r"(vb3));
                }
                {
                    uint32_t vb0, vb1, vb2, vb3;
                    const int vr = kb + 8 + (lane & 7);
                    const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(smemU32(&shKV[vr][vc8 << 3])));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[0][0]), "+f"(oAcc[0][1]), "+f"(oAcc[0][2]), "+f"(oAcc[0][3]) : "r"(pa2), "r"(pa3), "r"(vb0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[1][0]), "+f"(oAcc[1][1]), "+f"(oAcc[1][2]), "+f"(oAcc[1][3]) : "r"(pa2), "r"(pa3), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[2][0]), "+f"(oAcc[2][1]), "+f"(oAcc[2][2]), "+f"(oAcc[2][3]) : "r"(pa2), "r"(pa3), "r"(vb2));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[3][0]), "+f"(oAcc[3][1]), "+f"(oAcc[3][2]), "+f"(oAcc[3][3]) : "r"(pa2), "r"(pa3), "r"(vb3));
                }
            }
        }
        __syncthreads();

        unpackAndStoreKV(vHi0, vHi1, vhm0, vhm1);
        __syncthreads();

        if (nextPBase < numActivePages) {
            loadHalfKV(false, nextMeta, 0, kLo0, kLo1, km0, km1);
        }

        if (wmActive) {
#pragma unroll
            for (int kb = 0; kb < 32; kb += 16) {
                uint32_t pa0, pa1, pa2, pa3;
                const int pc = kb + (lane >> 4) * 8;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(pa0), "=r"(pa1), "=r"(pa2), "=r"(pa3)
                             : "r"(smemU32(&shP[pRow][pc])));
                {
                    uint32_t vb0, vb1, vb2, vb3;
                    const int vr = kb + (lane & 7);
                    const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(smemU32(&shKV[vr][vc8 << 3])));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[4][0]), "+f"(oAcc[4][1]), "+f"(oAcc[4][2]), "+f"(oAcc[4][3]) : "r"(pa0), "r"(pa1), "r"(vb0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[5][0]), "+f"(oAcc[5][1]), "+f"(oAcc[5][2]), "+f"(oAcc[5][3]) : "r"(pa0), "r"(pa1), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[6][0]), "+f"(oAcc[6][1]), "+f"(oAcc[6][2]), "+f"(oAcc[6][3]) : "r"(pa0), "r"(pa1), "r"(vb2));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[7][0]), "+f"(oAcc[7][1]), "+f"(oAcc[7][2]), "+f"(oAcc[7][3]) : "r"(pa0), "r"(pa1), "r"(vb3));
                }
                {
                    uint32_t vb0, vb1, vb2, vb3;
                    const int vr = kb + 8 + (lane & 7);
                    const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(smemU32(&shKV[vr][vc8 << 3])));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[4][0]), "+f"(oAcc[4][1]), "+f"(oAcc[4][2]), "+f"(oAcc[4][3]) : "r"(pa2), "r"(pa3), "r"(vb0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[5][0]), "+f"(oAcc[5][1]), "+f"(oAcc[5][2]), "+f"(oAcc[5][3]) : "r"(pa2), "r"(pa3), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[6][0]), "+f"(oAcc[6][1]), "+f"(oAcc[6][2]), "+f"(oAcc[6][3]) : "r"(pa2), "r"(pa3), "r"(vb2));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                                 : "+f"(oAcc[7][0]), "+f"(oAcc[7][1]), "+f"(oAcc[7][2]), "+f"(oAcc[7][3]) : "r"(pa2), "r"(pa3), "r"(vb3));
                }
            }
        }
        curMeta = nextMeta;
        __syncthreads();
    }

    if (lseOut && wn == 0 && tid4 == 0) {
        const int r0 = wm * 16 + accR0;
        const int r1 = wm * 16 + accR1;
        const int q0 = r0 >> 3, h0 = r0 & 7;
        const int q1 = r1 >> 3, h1 = r1 & 7;
        if (q0 < activeQ) lseOut[uint64_t(firstHead + h0) * sequence + (qStart + q0)] = make_float2(rowMax0, rowSum0);
        if (q1 < activeQ) lseOut[uint64_t(firstHead + h1) * sequence + (qStart + q1)] = make_float2(rowMax1, rowSum1);
    }

    const float inv0 = (rowSum0 > 0.0f) ? __frcp_rn(rowSum0) : 0.0f;
    const float inv1 = (rowSum1 > 0.0f) ? __frcp_rn(rowSum1) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        oAcc[j][0] *= inv0; oAcc[j][1] *= inv0;
        oAcc[j][2] *= inv1; oAcc[j][3] *= inv1;
    }

#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int baseJ = ph * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + tid4 * 2;
            qOut.outStage[wm * 16 + accR0][c + 0] = oAcc[baseJ + j][0];
            qOut.outStage[wm * 16 + accR0][c + 1] = oAcc[baseJ + j][1];
            qOut.outStage[wm * 16 + accR1][c + 0] = oAcc[baseJ + j][2];
            qOut.outStage[wm * 16 + accR1][c + 1] = oAcc[baseJ + j][3];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int q = r >> 3;
            const int h = r & 7;
            if (q < activeQ) {
                const float *src = &qOut.outStage[r][c8 * 8];
                union { half2 h2[4]; uint4 u4; } outPack;
                const int colOff = ph * 128 + c8 * 8;
                if (gate) {
                    const uint64_t gOff = (uint64_t(qStart + q) * queryHeads + (firstHead + h)) * 256 + colOff;
                    union { uint4 u4; half2 h2[4]; } gPack;
                    gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 gv = __half22float2(gPack.h2[k]);
                        outPack.h2[k] = __floats2half2_rn(
                            src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                            src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                    }
                    *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
                } else {
                    outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                    outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                    outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                    outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                    half *dst = output + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + colOff;
                    *reinterpret_cast<uint4 *>(dst) = outPack.u4;
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Phase 4C-1B: Native PTX ldmatrix + mma.m16n8k8 Bq=2, Bn=32 (Full D=256 1-pass, 0-pad XOR-swizzled,
// 2-way FULL FP32 QK, 30.6 KiB <= 32 KiB SMEM -> 2 CTAs/SM, REG:92 STACK:0, verified -11.30ms/+9.27% vs WMMA Bq2!).
template<bool Fp8 = false, bool Mask8 = false>
__global__ __launch_bounds__(256, 2) void Qwen4SparseFlashPage4Sm75G8Bq2Bn32Ptx(
        const half * __restrict__ query, const half * __restrict__ key,
        const half * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        half * __restrict__ output, int sequence, int queryHeads,
        int length, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address,
        const half * __restrict__ gate = nullptr,
        float2 * __restrict__ lseOut = nullptr,
        const half * __restrict__ peerQuery = nullptr,
        int localHalf = 0,
        int groupOffset = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(32) half shQ[16][256];       //  8,192 B (XOR-swizzled: col8 ^ (row & 7))
    __shared__ __align__(32) union {
        half kv[32][256];                             // 16,384 B (XOR-swizzled: col8 ^ (row & 7))
        float outStage[16][128];                      //  8,192 B (epilogue only)
    } shBuf;
    __shared__ __align__(32) float shQk[2][16][32];   //  4,096 B (2-way FULL FP32 QK, 0 bank conflicts!)
    __shared__ __align__(32) half shP[16][40];        //  1,280 B (0 bank conflicts)
    __shared__ float shAlpha[16];                     //     64 B
    __shared__ float shRowMax[16];                    //     64 B
    __shared__ uint64_t shPageBaseK[2][8];            //    128 B
    __shared__ uint64_t shPageBaseV[2][8];            //    128 B
    __shared__ int32_t shTok[2][32];                  //    256 B
    __shared__ uint8_t shTokMask[2][32];              //     64 B -> TOTAL = 30,656 B <= 32 KiB (2 CTAs/SM!)

    const int g = groupOffset + blockIdx.x;
    const int subGroups = max(1, queryHeads / (8 * max(1, address.heads)));
    const int kvHead = blockIdx.y / subGroups;
    const int firstHead = blockIdx.y * 8;
    const int qStart = g * 2;
    const int activeQ = min(2, sequence - qStart);
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;
    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;
    const uint8_t *myMasks8 = reinterpret_cast<const uint8_t *>(planMasks) + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wk = warp >> 2;    // 0..1
    const int wn = warp & 3;     // 0..3
    const int accR0 = lane >> 2; // 0..7
    const int accR1 = accR0 + 8; // 8..15
    const int tid4 = lane & 3;   // 0..3

    const int kvR0 = tid >> 5, kvR1 = kvR0 + 8, kvR2 = kvR0 + 16, kvR3 = kvR0 + 24;
    const int kvC8 = tid & 31;
    const int kvSc0 = kvC8 ^ (kvR0 & 7);
    const int kvSc1 = kvC8 ^ (kvR1 & 7);
    const int kvSc2 = kvC8 ^ (kvR2 & 7);
    const int kvSc3 = kvC8 ^ (kvR3 & 7);

    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint64_t tokStep = (address.pageLen == 0) ? 256ULL : uint64_t(address.heads) * 256ULL;

    auto smemU32 = [](const void *p) -> uint32_t {
        return static_cast<uint32_t>(__cvta_generic_to_shared(p));
    };

    using RawKV = std::conditional_t<Fp8, uint2, uint4>;
    auto loadRawKV = [&](const half *ptr, uint64_t off) -> RawKV {
        if constexpr (Fp8) return __ldg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint8_t *>(ptr) + off));
        else return __ldg(reinterpret_cast<const uint4 *>(ptr + off));
    };
    auto unpackKV = [](RawKV r) -> uint4 {
        if constexpr (Fp8) return make_uint4(Qwen4Fp8Pair(r.x), Qwen4Fp8PairHi(r.x), Qwen4Fp8Pair(r.y), Qwen4Fp8PairHi(r.y));
        else return r;
    };
    auto offKFor = [&](int m, int r) -> uint64_t {
        return page4Contig ? (shPageBaseK[m][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(false, kvHead, shTok[m][r], keyStride);
    };
    auto offVFor = [&](int m, int r) -> uint64_t {
        return page4Contig ? (shPageBaseV[m][r >> 2] + uint64_t(r & 3) * tokStep)
                           : address.Offset(true, kvHead, shTok[m][r], valueStride);
    };

    const half2 hScale = __float2half2_rn(scale);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 5;
        const int c8 = idx & 31;
        const int q = r >> 3;
        const int h = r & 7;
        const half *qSrc = peerQuery ? (((h >> 2) == localHalf) ? query : peerQuery) : query;
        const int qHeadIdx = peerQuery ? (h & 3) : (firstHead + h);
        union { uint4 u4; half2 h2[4]; } qv;
        qv.u4 = (q < activeQ)
                ? __ldg(reinterpret_cast<const uint4 *>(
                      qSrc + (uint64_t(qHeadIdx) * sequence + (qStart + q)) * 256 + (c8 << 3)))
                : make_uint4(0, 0, 0, 0);
        qv.h2[0] = __hmul2(qv.h2[0], hScale);
        qv.h2[1] = __hmul2(qv.h2[1], hScale);
        qv.h2[2] = __hmul2(qv.h2[2], hScale);
        qv.h2[3] = __hmul2(qv.h2[3], hScale);
        *reinterpret_cast<uint4 *>(&shQ[r][(c8 ^ (r & 7)) << 3]) = qv.u4;
    }

    auto loadTileMeta = [&](int pBase, int mSlot) {
        if (page4Contig) {
            if (tid < 8) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const int tok0 = myPages[pIdx] * 4;
                    shPageBaseK[mSlot][tid] = address.Offset(false, kvHead, tok0, keyStride);
                    shPageBaseV[mSlot][tid] = address.Offset(true, kvHead, tok0, valueStride);
                    if constexpr (Mask8) {
                        const uint32_t m8 = myMasks8[pIdx];
#pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            shTokMask[mSlot][tid * 4 + si] = static_cast<uint8_t>((m8 >> (si * 2)) & 0x03u);
                        }
                    } else {
                        const uint32_t m4 = myMasks[pIdx];
#pragma unroll
                        for (int si = 0; si < 4; ++si) {
                            shTokMask[mSlot][tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x03u);
                        }
                    }
                } else {
                    shPageBaseK[mSlot][tid] = 0ULL;
                    shPageBaseV[mSlot][tid] = 0ULL;
#pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[mSlot][tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    if constexpr (Mask8) {
                        const uint32_t m8 = myMasks8[pIdx];
                        shTokMask[mSlot][tid] = static_cast<uint8_t>((m8 >> (si * 2)) & 0x03u);
                    } else {
                        const uint32_t m4 = myMasks[pIdx];
                        shTokMask[mSlot][tid] = static_cast<uint8_t>((m4 >> (si * 8)) & 0x03u);
                    }
                    shTok[mSlot][tid] = myPages[pIdx] * 4 + si;
                } else {
                    shTokMask[mSlot][tid] = 0;
                    shTok[mSlot][tid] = 0;
                }
            }
        }
    };

    float oAcc[4][4] = {};
    const int myQ = warp >> 2;
    const int rA = warp * 2;
    const int rB = rA + 1;
    constexpr float LOG2E = 1.4426950408889634f;
    float rowMax[2] = {-1.0e38f, -1.0e38f};
    float rowSum[2] = {0.0f, 0.0f};
    const int qrBase = lane & 15;
    const int krBase = wn * 8 + (lane & 7);
    const int kvColOff = kvC8 << 3;

    int curMeta = 0;
    if (numActivePages > 0) loadTileMeta(0, 0);
    __syncthreads();

    RawKV kRaw0{}, kRaw1{}, kRaw2{}, kRaw3{};
    uint8_t km0 = 0, km1 = 0, km2 = 0, km3 = 0;
    if (numActivePages > 0) {
        km0 = shTokMask[0][kvR0]; km1 = shTokMask[0][kvR1];
        km2 = shTokMask[0][kvR2]; km3 = shTokMask[0][kvR3];
        if (km0) kRaw0 = loadRawKV(key, offKFor(0, kvR0) + kvColOff);
        if (km1) kRaw1 = loadRawKV(key, offKFor(0, kvR1) + kvColOff);
        if (km2) kRaw2 = loadRawKV(key, offKFor(0, kvR2) + kvColOff);
        if (km3) kRaw3 = loadRawKV(key, offKFor(0, kvR3) + kvColOff);
    }

    for (int pBase = 0; pBase < numActivePages; pBase += 8) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvSc0 << 3]) = km0 ? unpackKV(kRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvSc1 << 3]) = km1 ? unpackKV(kRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvSc2 << 3]) = km2 ? unpackKV(kRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvSc3 << 3]) = km3 ? unpackKV(kRaw3) : make_uint4(0, 0, 0, 0);
        __syncthreads();

        RawKV vRaw0{}, vRaw1{}, vRaw2{}, vRaw3{};
        const uint8_t vm0 = shTokMask[curMeta][kvR0], vm1 = shTokMask[curMeta][kvR1];
        const uint8_t vm2 = shTokMask[curMeta][kvR2], vm3 = shTokMask[curMeta][kvR3];
        if (vm0) vRaw0 = loadRawKV(value, offVFor(curMeta, kvR0) + kvColOff);
        if (vm1) vRaw1 = loadRawKV(value, offVFor(curMeta, kvR1) + kvColOff);
        if (vm2) vRaw2 = loadRawKV(value, offVFor(curMeta, kvR2) + kvColOff);
        if (vm3) vRaw3 = loadRawKV(value, offVFor(curMeta, kvR3) + kvColOff);
        const uint8_t colMask = shTokMask[curMeta][lane];
        const int nextPBase = pBase + 8;
        const int nextMeta = curMeta ^ 1;
        if (nextPBase < numActivePages) loadTileMeta(nextPBase, nextMeta);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int d8Start = wk * 16;
#pragma unroll
        for (int d8 = 0; d8 < 16; d8 += 2) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
            const int qc8 = (d8Start + d8 + (lane >> 4)) ^ (qrBase & 7);
            const int kc8 = (d8Start + d8 + ((lane >> 3) & 1)) ^ (krBase & 7);
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3)
                         : "r"(smemU32(&shQ[qrBase][qc8 << 3])));
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(kb0), "=r"(kb1)
                         : "r"(smemU32(&shBuf.kv[krBase][kc8 << 3])));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(qa0), "r"(qa1), "r"(kb0), "r"(qa2), "r"(qa3), "r"(kb1));
        }
        const int qkC = wn * 8 + tid4 * 2;
        shQk[wk][accR0][qkC + 0] = s0; shQk[wk][accR0][qkC + 1] = s1;
        shQk[wk][accR1][qkC + 0] = s2; shQk[wk][accR1][qkC + 1] = s3;
        __syncthreads();

        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvSc0 << 3]) = vm0 ? unpackKV(vRaw0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvSc1 << 3]) = vm1 ? unpackKV(vRaw1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR2][kvSc2 << 3]) = vm2 ? unpackKV(vRaw2) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR3][kvSc3 << 3]) = vm3 ? unpackKV(vRaw3) : make_uint4(0, 0, 0, 0);

        if (nextPBase < numActivePages) {
            km0 = shTokMask[nextMeta][kvR0]; km1 = shTokMask[nextMeta][kvR1];
            km2 = shTokMask[nextMeta][kvR2]; km3 = shTokMask[nextMeta][kvR3];
            if (km0) kRaw0 = loadRawKV(key, offKFor(nextMeta, kvR0) + kvColOff);
            if (km1) kRaw1 = loadRawKV(key, offKFor(nextMeta, kvR1) + kvColOff);
            if (km2) kRaw2 = loadRawKV(key, offKFor(nextMeta, kvR2) + kvColOff);
            if (km3) kRaw3 = loadRawKV(key, offKFor(nextMeta, kvR3) + kvColOff);
        }

        const bool active = ((colMask >> myQ) & 1u) != 0u;
        const bool anyAct = (__ballot_sync(0xffffffffu, active) != 0u);
        if (!anyAct) {
            if (lane == 0) { shAlpha[rA] = 1.0f; shAlpha[rB] = 1.0f; }
            shP[rA][lane] = __float2half_rn(0.0f);
            shP[rB][lane] = __float2half_rn(0.0f);
        } else {
            const float scA = active ? ((shQk[0][rA][lane] + shQk[1][rA][lane]) * LOG2E) : -1.0e38f;
            const float scB = active ? ((shQk[0][rB][lane] + shQk[1][rB][lane]) * LOG2E) : -1.0e38f;
            float tM0 = scA, tM1 = scB;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tM0 = fmaxf(tM0, __shfl_xor_sync(0xffffffffu, tM0, d));
                tM1 = fmaxf(tM1, __shfl_xor_sync(0xffffffffu, tM1, d));
            }
            const float nM0 = fmaxf(rowMax[0], tM0);
            const float nM1 = fmaxf(rowMax[1], tM1);
            const float a0 = (rowMax[0] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[0] - nM0);
            const float a1 = (rowMax[1] <= -1.0e30f) ? 0.0f : qwen4FastExp2(rowMax[1] - nM1);
            const float p0 = active ? qwen4FastExp2(scA - nM0) : 0.0f;
            const float p1 = active ? qwen4FastExp2(scB - nM1) : 0.0f;
            float tS0 = p0, tS1 = p1;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                tS0 += __shfl_xor_sync(0xffffffffu, tS0, d);
                tS1 += __shfl_xor_sync(0xffffffffu, tS1, d);
            }
            rowSum[0] = rowSum[0] * a0 + tS0;
            rowSum[1] = rowSum[1] * a1 + tS1;
            rowMax[0] = nM0;
            rowMax[1] = nM1;
            if (lane == 0) { shAlpha[rA] = a0; shAlpha[rB] = a1; }
            shP[rA][lane] = __float2half_rn(p0);
            shP[rB][lane] = __float2half_rn(p1);
        }
        __syncthreads();

        const float sc0 = shAlpha[accR0], sc1 = shAlpha[accR1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            oAcc[j][0] *= sc0; oAcc[j][1] *= sc0;
            oAcc[j][2] *= sc1; oAcc[j][3] *= sc1;
        }
#pragma unroll
        for (int kb = 0; kb < 32; kb += 16) {
            uint32_t pa0, pa1, pa2, pa3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(pa0), "=r"(pa1), "=r"(pa2), "=r"(pa3)
                         : "r"(smemU32(&shP[qrBase][kb + (lane >> 4) * 8])));
            {
                uint32_t vb0, vb1, vb2, vb3;
                const int vr = kb + (lane & 7);
                const int vc8 = (warp * 4 + (lane >> 3)) ^ (vr & 7);
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                             : "r"(smemU32(&shBuf.kv[vr][vc8 << 3])));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[0][0]), "+f"(oAcc[0][1]), "+f"(oAcc[0][2]), "+f"(oAcc[0][3]) : "r"(pa0), "r"(pa1), "r"(vb0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[1][0]), "+f"(oAcc[1][1]), "+f"(oAcc[1][2]), "+f"(oAcc[1][3]) : "r"(pa0), "r"(pa1), "r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[2][0]), "+f"(oAcc[2][1]), "+f"(oAcc[2][2]), "+f"(oAcc[2][3]) : "r"(pa0), "r"(pa1), "r"(vb2));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[3][0]), "+f"(oAcc[3][1]), "+f"(oAcc[3][2]), "+f"(oAcc[3][3]) : "r"(pa0), "r"(pa1), "r"(vb3));
            }
            {
                uint32_t vb0, vb1, vb2, vb3;
                const int vr = kb + 8 + (lane & 7);
                const int vc8 = (warp * 4 + (lane >> 3)) ^ (vr & 7);
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                             : "r"(smemU32(&shBuf.kv[vr][vc8 << 3])));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[0][0]), "+f"(oAcc[0][1]), "+f"(oAcc[0][2]), "+f"(oAcc[0][3]) : "r"(pa2), "r"(pa3), "r"(vb0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[1][0]), "+f"(oAcc[1][1]), "+f"(oAcc[1][2]), "+f"(oAcc[1][3]) : "r"(pa2), "r"(pa3), "r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[2][0]), "+f"(oAcc[2][1]), "+f"(oAcc[2][2]), "+f"(oAcc[2][3]) : "r"(pa2), "r"(pa3), "r"(vb2));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(oAcc[3][0]), "+f"(oAcc[3][1]), "+f"(oAcc[3][2]), "+f"(oAcc[3][3]) : "r"(pa2), "r"(pa3), "r"(vb3));
            }
        }
        curMeta = nextMeta;
        __syncthreads();
    }

    if (lane == 0) {
        shAlpha[rA] = rowSum[0];
        shAlpha[rB] = rowSum[1];
        if (lseOut) {
            shRowMax[rA] = rowMax[0];
            shRowMax[rB] = rowMax[1];
        }
    }
    __syncthreads();
    if (lseOut && tid < 16) {
        const int q = tid >> 3;
        const int h = tid & 7;
        if (q < activeQ) {
            lseOut[uint64_t(firstHead + h) * sequence + (qStart + q)] = make_float2(shRowMax[tid], shAlpha[tid]);
        }
    }

    const float inv0 = shAlpha[accR0] > 0.0f ? __frcp_rn(shAlpha[accR0]) : 0.0f;
    const float inv1 = shAlpha[accR1] > 0.0f ? __frcp_rn(shAlpha[accR1]) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        oAcc[j][0] *= inv0; oAcc[j][1] *= inv0;
        oAcc[j][2] *= inv1; oAcc[j][3] *= inv1;
    }

    const int outR = tid >> 4;
    const int outC = tid & 15;
    const int outQ = outR >> 3;
    const int outH = outR & 7;
    const int outW = outC >> 1;
    const int outSub = (outC & 1) * 8;
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int baseJ = ph * 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = warp * 16 + j * 8 + tid4 * 2;
            shBuf.outStage[accR0][c + 0] = oAcc[baseJ + j][0];
            shBuf.outStage[accR0][c + 1] = oAcc[baseJ + j][1];
            shBuf.outStage[accR1][c + 0] = oAcc[baseJ + j][2];
            shBuf.outStage[accR1][c + 1] = oAcc[baseJ + j][3];
        }
        __syncthreads();
        if (outQ < activeQ) {
            const float *src = &shBuf.outStage[outR][outC * 8];
            union { half2 h2[4]; uint4 u4; } outPack;
            const int colOff = outW * 32 + ph * 16 + outSub;
            if (gate) {
                const uint64_t gOff = (uint64_t(qStart + outQ) * queryHeads + (firstHead + outH)) * 256 + colOff;
                union { uint4 u4; half2 h2[4]; } gPack;
                gPack.u4 = __ldg(reinterpret_cast<const uint4 *>(gate + gOff));
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gv = __half22float2(gPack.h2[k]);
                    outPack.h2[k] = __floats2half2_rn(
                        src[k * 2 + 0] / (1.0f + __expf(-gv.x)),
                        src[k * 2 + 1] / (1.0f + __expf(-gv.y)));
                }
                *reinterpret_cast<uint4 *>(output + gOff) = outPack.u4;
            } else {
                outPack.h2[0] = __floats2half2_rn(src[0], src[1]);
                outPack.h2[1] = __floats2half2_rn(src[2], src[3]);
                outPack.h2[2] = __floats2half2_rn(src[4], src[5]);
                outPack.h2[3] = __floats2half2_rn(src[6], src[7]);
                half *dst = output + (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + colOff;
                *reinterpret_cast<uint4 *>(dst) = outPack.u4;
            }
        }
        __syncthreads();
    }
#endif
}
