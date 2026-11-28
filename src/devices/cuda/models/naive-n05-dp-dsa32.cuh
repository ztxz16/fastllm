#pragma once
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM) &&         \
    CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#include "naive-n05-dsa-gather-sm90.cuh"
#include "naive-n05-indexer-ordered-topk.cuh"
namespace {
struct DsaVerifyBatch { FastllmNaiveDSARow rows[128]; };
// Prepare the full-width QKV and the packed cuBLAS index projection together.
// Each live row owns one cache slot, with independent K and V page mappings.
template<bool Fp8KV> __global__ void DsaVerifyPrepare32(const __grid_constant__ DsaVerifyBatch batch, const BF16 *qkv,
                                   const BF16 *projection, bool planar, const float *positions, float theta, BF16 valueScale,
                                   const float *gamma, const float *bias, BF16 *query, BF16 *indexQuery,
                                   float *scales, BF16 *weights) {
#if __CUDA_ARCH__ == 900
    const int row = blockIdx.x, tile = blockIdx.y, t = threadIdx.x;
    const auto &desc = batch.rows[row];
    const int length = *desc.liveKeys;
    query += size_t(row) * 12288;
    if (length <= 0) {
        if (tile < 8) {
            auto *dst = reinterpret_cast<uint4 *>(query) + tile * 8 * 24;
            for (int i = t; i < 8 * 24; i += 64) dst[i] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    if (length > desc.capacity) return;
    qkv += size_t(row) * 13568;
    const BF16 *qRow = projection + size_t(row) * (planar ? 2048 : 2192);
    const BF16 *kRow = planar ? projection + size_t(gridDim.x) * 2048 + row * 128 : qRow + 2048;
    const BF16 *wRow = planar ? projection + size_t(gridDim.x) * 2176 + row * 16 : qRow + 2176;
    const float pos = positions[row];
    if (tile < 9) {
        __shared__ BF16 cosine[32], sine[32];
        LoadPackedRopeAngles(positions, theta, cosine, sine);
        if (tile < 8) {
            for (int i = t; i < 8 * 24; i += 64) {
                const int col = tile * 8 * 24 + i;
                uint4 v = reinterpret_cast<const uint4 *>(qkv)[col];
                RotatePackedQK(v, col, cosine, sine);
                reinterpret_cast<uint4 *>(query)[col] = v;
            }
        } else {
            const auto r = FastllmNaiveResolveDSARow(desc);
            const int kpos = FastllmNaivePhysicalRow(r, length - 1);
            const int vpos = FastllmNaivePhysicalRow(r, length - 1, true);
            using Word = std::conditional_t<Fp8KV, uint2, uint4>;
            auto *kdst = (Word *)r.key + size_t(kpos) * (r.keyStride / 8);
            auto *vdst = (Word *)r.value + size_t(vpos) * (512 / 8);
            for (int i = t; i < 96; i += 64) {
                uint4 v = reinterpret_cast<const uint4 *>(qkv + 12288)[i];
                RotatePackedQK(v, i, cosine, sine);
                if constexpr (Fp8KV) kdst[i] = PackCache8(v);
                else kdst[i] = v;
            }
            uint4 v = reinterpret_cast<const uint4 *>(qkv + 13056)[t];
            ScalePackedV(v, valueScale);
            if constexpr (Fp8KV) vdst[t] = PackCache8(v);
            else vdst[t] = v;
        }
        return;
    }
    __shared__ BF16 rotated[128];
    if (tile == 9) {
        __shared__ BF16 normalized[128];
        NormalizeIndexerKey(kRow, normalized, gamma, bias);
        __syncthreads();
        const auto r = FastllmNaiveResolveDSARow(desc);
        const int physical = FastllmNaivePhysicalRow(r, length - 1);
        auto dst = FastllmNaiveKVWriteRow{const_cast<void *>(r.key), Fp8KV} + size_t(physical) * r.keyStride + 768;
        RopeHeadTo(normalized, dst, pos, 64, theta);
        dst[t + 64] = normalized[t + 64];
        if (t < 16) weights[row * 16 + t] = __float2bfloat16_rn(float(wRow[t]) * .25f);
        return;
    }
    const int head = tile - 10, hrow = row * 16 + head;
    const BF16 *src = qRow + head * 128;
    RopeHeadTo(src, rotated, pos, 64, theta);
    rotated[t + 64] = src[t + 64];
    __syncthreads();
    float mx = fmaxf(fabsf(float(rotated[t])), fabsf(float(rotated[t + 64])));
    for (int delta = 16; delta; delta /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, delta));
    __shared__ float warpMax[2];
    if (t % 32 == 0) warpMax[t / 32] = mx;
    __syncthreads();
    const float scale = fmaxf(1e-4f, fmaxf(warpMax[0], warpMax[1])) / 448.f;
    if (!t) scales[hrow] = scale;
    for (int i = t; i < 128; i += 64) {
        const auto q = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, float(rotated[i]) / scale)));
        if constexpr (Fp8KV)
            reinterpret_cast<uint8_t *>(indexQuery + size_t(row) * 2048)[head * 128 + i] = q.__x;
        else
            indexQuery[hrow * 128 + i] = BF16(float(q));
    }
#endif
}

// A score CTA shares K across its queries. Map the last tile of each request
// back to that request's final query, even if the next request has a different KV.
template<int Queries> struct DsaScoreTiles {
    struct {
        naive_indexer_batch::Row logical[128];
        struct { uint8_t first, last; } tiles[128];
        __device__ const naive_indexer_batch::Row &operator[](int i) const {
            const auto &tile = tiles[i / Queries];
            return logical[min(int(tile.first) + i % Queries, int(tile.last))];
        }
    } rows;
};

template<bool Fp8> void LaunchDsaVerifyScores(const naive_indexer_batch::Batch &index, int rows,
        const std::vector<int> &requests, int capacity, const BF16 *weights) {
    namespace ib = naive_indexer_batch;
    constexpr int queries = Fp8 ? 4 : 2;
    const int keys = (capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys;
    auto launch = [&](const auto &batch, int groups) {
        using Batch = std::decay_t<decltype(batch)>;
        const int blocks = DecodeIndexerScoreBlocks(groups, keys, Fp8 ? 64 : 32);
        if constexpr (Fp8) ib::HopperScoresSharedHead<queries, Batch, true><<<dim3(blocks, groups), 128>>>(weights, batch);
        else ib::HopperScores<false, false, queries, Batch><<<dim3(blocks, groups), 128>>>(weights, batch);
    };
    if (std::all_of(requests.begin(), requests.end(), [](int n) { return n % queries == 0; })) {
        launch(index, rows / queries);
        return;
    }
    DsaScoreTiles<queries> batch{};
    static_assert(sizeof(batch) + 16 <= ib::ArgumentBytes);
    std::copy_n(index.rows, rows, batch.rows.logical);
    int groups = 0, first = 0;
    for (int n : requests) {
        for (int offset = 0; offset < n; offset += queries)
            batch.rows.tiles[groups++] = {uint8_t(first + offset), uint8_t(first + n - 1)};
        first += n;
    }
    launch(batch, groups);
}

struct DsaOutputWriter32 {
    FastllmMxfp8Activation packed;
    __device__ __forceinline__ void zero(BF16 *out, int row, int col) const {
        const uint4 zeros = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(out + size_t(row) * 8192 + col) = zeros;
        if (packed.rows > 16) naive_prefill_mma::StoreSwaBlock32(packed, row, col, zeros);
        else fastllm_mxfp8::StoreZero8(packed, row, col);
    }
    __device__ __forceinline__ void operator()(BF16 *out, int row, int col, uint4 value) const {
        *reinterpret_cast<uint4 *>(out + size_t(row) * 8192 + col) = value;
        if (packed.rows > 16) naive_prefill_mma::StoreSwaBlock32(packed, row, col, value);
        else fastllm_mxfp8::Store8(packed, row, col, value);
    }
};
struct DsaSelectGatherRows {
    static constexpr int Limit = 16;
    FastllmNaiveDSARow rows[Limit];
    naive_indexer_batch::Row index[Limit];
};
// Divide the descending score buckets among the eight GQA head groups.
// A bucket belongs to the group containing its first output rank, so ties
// stay in a single stable sort. Every group writes a disjoint output range.
__device__ __forceinline__ void SelectHeadGroup(const naive_indexer_batch::Row &row) {
    using namespace naive_indexer_ordered_topk;
    constexpr int groups = 8, ranksPerGroup = naive_topk::kTopK / groups;
    constexpr int items = Buckets / Threads;
    static_assert(ranksPerGroup == Threads);
    const int t = threadIdx.x, group = blockIdx.y, n = row.Count(), top = min(n, naive_topk::kTopK);
    if (n <= 0) {
        row.indices[group * ranksPerGroup + t] = -1;
        return;
    }
    extern __shared__ __align__(16) unsigned char bytes[];
    auto *hist = reinterpret_cast<unsigned *>(bytes);
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned lowestBucket, highestBucket, firstRank, pastLastRank, oversizedBucket, maximum;
    if (!t) {
        lowestBucket = Buckets;
        highestBucket = pastLastRank = oversizedBucket = maximum = 0;
        firstRank = naive_topk::kTopK;
    }
    for (int i = t; i < Buckets; i += Threads)
        hist[i] = 0;
    __syncthreads();
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    unsigned largest = 0;
    for (int i = t * 4; i < n; i += Threads * 4) {
        const uint4 v = LoadFour(row.scores, i, n, aligned);
        const unsigned keys[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j < n) {
                atomicAdd(hist + Bucket(keys[j]), 1u);
                largest = max(largest, keys[j]);
            }
    }
    largest = naive_topk::WarpMax(largest);
    if (!(t & 31)) atomicMax(&maximum, largest);
    __syncthreads();
    unsigned counts[items], before[items];
#pragma unroll
    for (int j = 0; j < items; ++j)
        counts[j] = hist[Buckets - 1 - t * items - j];
    Scan(scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < items; ++j)
        if (before[j] < top && counts[j]) {
            if (counts[j] > naive_topk::kTopK - ranksPerGroup) atomicOr(&oversizedBucket, 1u);
            if (before[j] / ranksPerGroup == group) {
                const unsigned bin = Buckets - 1 - t * items - j;
                atomicMin(&lowestBucket, bin);
                atomicMax(&highestBucket, bin);
                atomicMin(&firstRank, before[j]);
                atomicMax(&pastLastRank, before[j] + counts[j]);
            }
        }
    __syncthreads();
    // A whole bucket can extend beyond the end of its assigned rank interval.
    // Use the single-CTA selector when a partition could overflow its stable sort.
    if (oversizedBucket) {
        if (!group) naive_indexer_ordered_topk::OrderedTopKRow(row);
        return;
    }
    const int pad = top + group * Threads + t;
    if (pad < naive_topk::kTopK) row.indices[pad] = -1;
    if (!pastLastRank) return;
    const unsigned low = LowerBound(lowestBucket),
                   high = highestBucket == Buckets - 1 ? maximum : min(maximum, LowerBound(highestBucket + 1) - 1);
    auto &candidates = *reinterpret_cast<Candidates *>(bytes);
    auto &sort = *reinterpret_cast<SortStorage *>(bytes + sizeof(Candidates));
    // Compact in input order to preserve the tie-break on logical position.
    unsigned offset = 0;
    for (int base = 0; base < n; base += Threads * 4) {
        const int i = base + t * 4;
        const uint4 v = LoadFour(row.scores, i, n, aligned);
        const unsigned keys[] = {v.x, v.y, v.z, v.w};
        bool take[4];
        unsigned count = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            take[j] = i + j < n && keys[j] >= low && keys[j] <= high;
            count += take[j];
        }
        unsigned pos, total;
        Scan(scan).ExclusiveSum(count, pos, total);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (take[j]) {
                candidates.keys[offset + pos] = keys[j] - low;
                candidates.positions[offset + pos] = i + j;
                ++pos;
            }
        offset += total;
        __syncthreads();
    }
    const int count = pastLastRank - firstRank, keep = min(unsigned(top), pastLastRank) - firstRank;
    const int bits = max(1, 32 - __clz(high - low));
    WriteSortedRun(candidates, 0, count, keep, bits, sort, row.indices + firstRank);
}

__global__ __launch_bounds__(256) void DsaSelectGather(const __grid_constant__ DsaSelectGatherRows batch,
        const BF16 *query, const float *sink, BF16 *out, DsaOutputWriter32 writer) {
#if __CUDA_ARCH__ == 900
    SelectHeadGroup(batch.index[blockIdx.x]);
    cooperative_groups::this_grid().sync();
    naive_dsa_gather_sm90::GatherRow<8, 128, DsaSelectGatherRows, DsaOutputWriter32, true>(
        batch, query, sink, out, writer);
#endif
}
static int SelectGatherResidentBlocks() {
    static thread_local std::map<int, int> byDevice;
    const int device = FastllmCudaGetDevice();
    auto it = byDevice.find(device);
    if (it != byDevice.end()) return it->second;
    if (FastllmCudaGraphIsCapturingFast()) return 0;
    constexpr auto kernel = DsaSelectGather;
    constexpr size_t bytes = sizeof(naive_dsa_gather_sm90::Storage<8, 128, true>);
    static_assert(bytes >= naive_indexer_ordered_topk::SharedBytes);
    cudaDeviceProp props{};
    int blocks = 0;
    if (BulkKernelSupported(kernel, bytes, 90) && cudaGetDeviceProperties(&props, device) == cudaSuccess &&
        props.cooperativeLaunch && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, bytes) == cudaSuccess)
        return byDevice[device] = blocks * props.multiProcessorCount;
    cudaGetLastError();
    return byDevice[device] = 0;
}
} // namespace
#endif

bool FastllmCudaSm90VerifyDsaBatch(const FastllmNaiveVerifyAttentionInput &x, FastllmMxfp8Activation packed) {
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM) &&         \
    CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    using namespace fastllm;
    namespace ib = naive_indexer_batch;
    namespace sort = naive_indexer_sortpack;
    const int rows = static_cast<int>(x.caches.size());
    static_assert(ib::BatchLimit >= 128);
    const bool fp8 = rows && x.caches[0].key && x.caches[0].key->dataType == FP8_E4M3;
    if (FastllmCudaRuntimeArch() != 90 || !FastllmCudaFlashInferDataTypeSupported(BFLOAT16) || x.sliding ||
        !x.fp8Query || x.fp8IndexerCache || !x.qkv || !x.normed || !x.live || !x.positions || !x.sink ||
        !x.attention || !x.indexQueryWeight || !x.indexKeyWeight || !x.indexWeight || !x.indexNorm ||
        !x.indexBias || x.config.heads != 64 || x.config.kvHeads != 4 || x.config.headDim != 192 ||
        x.config.valueDim != 128 || x.config.rotaryDim != 64 || x.indexHeads != 16 || x.indexDim != 128 ||
        x.topK != 2048 || rows < 1 || rows > 128 || x.requests.empty() || x.requests.size() > size_t(rows) ||
        !std::all_of(x.requests.begin(), x.requests.end(), [](int n) { return n >= 1 && n <= 8; }) ||
        std::accumulate(x.requests.begin(), x.requests.end(), 0) != rows ||
        !packed.Matches(rows, 8192) || x.capacity <= 2048 || x.capacity > 65536 ||
        !x.indices || !x.query || !x.scratch)
        return false;
    auto dense = [&](const Data &d, DataType type, size_t size) {
        if (!d.cudaData || d.dataType != type || d.dataDevice != CUDA || d.dataDeviceIds != x.qkv->dataDeviceIds ||
            d.dims.size() != d.strides.size() || d.Count(0) != size)
            return false;
        size_t stride = 1;
        for (int i = int(d.dims.size()) - 1; i >= 0; --i) {
            if (d.strides[i] != stride) return false;
            stride *= d.dims[i];
        }
        return (uintptr_t(d.cudaData) & 15) == 0;
    };
    if (!dense(*x.qkv, BFLOAT16, rows * 13568) || !dense(*x.live, INT32, rows) ||
        !dense(*x.positions, FLOAT32, rows) || !dense(*x.indexNorm, FLOAT32, 128) ||
        !dense(*x.indexBias, FLOAT32, 128) || (!x.sink->dims.empty() && !dense(*x.sink, FLOAT32, 64)) ||
        !std::isfinite(x.theta) || x.theta <= 0 || !std::isfinite(x.valueScale))
        return false;
    auto cache = [&](const Data *p, int width) {
        if (!p || !p->cudaData || p->dataDevice != CUDA || p->dataDeviceIds != x.qkv->dataDeviceIds ||
            p->dataType != (fp8 ? FP8_E4M3 : BFLOAT16) || p->dims.size() != 3 || p->dims[0] != 1 || p->dims[2] != width)
            return false;
        if (p->isPagedKVCache)
            return p->pagedKVCacheData && p->pagedKVCacheData->cudaData && p->pageLen > 0 &&
                   p->expansionDims.size() == 3 && p->expansionDims[1] >= x.capacity;
        return p->expansionBytes >= size_t(x.capacity) * width * (fp8 ? 1 : sizeof(BF16));
    };
    DsaVerifyBatch batch{};
    ib::Batch index{};
    int owner = 0, first = 0;
    for (int i = 0; i < rows; ++i) {
        if (i == first + x.requests[owner]) { first = i; ++owner; }
        const auto &b = x.caches[i];
        if (!b.cache || b.indexCache || b.indexerContextRank || b.cacheOffset >= 0 || b.verifyOffset >= 0 ||
            !cache(b.key, 896) || !cache(b.value, 512) || b.key->kvCacheFp8Indexer ||
            b.key->isPagedKVCache != b.value->isPagedKVCache ||
            (b.key->isPagedKVCache && b.key->pageLen != b.value->pageLen) ||
            b.cache != x.caches[first].cache)
            return false;
        auto &r = batch.rows[i];
        r.cache = b.cache;
        r.pageLen = b.key->isPagedKVCache ? b.key->pageLen : 0;
        r.liveKeys = (const int *)x.live->cudaData + i;
        r.capacity = x.capacity;
        r.keyStride = 896;
        r.fp8 = fp8;
        r.selectedCount = 2048;
        index.rows[i].key = FastllmNaiveKV(*b.key);
    }
    // Eight-head blocks read the same KV for two adjacent groups. Spend that
    // extra traffic only when the smaller blocks can fill a partial SM wave.
    const int sms = fp8 ? std::max(1, DeviceSMCount()) : 1;
    auto waves = [&](int blocks) { return (blocks + sms - 1) / sms; };
    const bool narrow = fp8 && waves(rows * 8) < 2 * waves(rows * 4);
    const int headsPerBlock = narrow ? 8 : 16;
    auto attentionKernel = naive_dsa_gather_sm90::GatherAttention32<16, 128, DsaVerifyBatch, DsaOutputWriter32>;
    size_t attBytes = sizeof(naive_dsa_gather_sm90::Storage<16, 128>);
    if (fp8) {
        attentionKernel = narrow
            ? naive_dsa_gather_sm90::GatherAttention32<8, 128, DsaVerifyBatch, DsaOutputWriter32, true>
            : naive_dsa_gather_sm90::GatherAttention32<16, 128, DsaVerifyBatch, DsaOutputWriter32, true>;
        attBytes = narrow ? sizeof(naive_dsa_gather_sm90::Storage<8, 128, true>)
                          : sizeof(naive_dsa_gather_sm90::Storage<16, 128, true>);
    }
    auto select = x.capacity <= 4096 ? sort::SelectSort<2048> : sort::SelectSort<4096>;
    const size_t sortBytes = x.capacity <= 4096 ? sort::SortBytes<256, 5, true, false, 2048>()
                                                : sort::SortBytes<256, 5, true, false, 4096>();
    if (!BulkKernelSupported(attentionKernel, attBytes, 90) ||
        (x.capacity <= 16384 && !BulkKernelSupported(select, sortBytes, 90)))
        return false;
    auto &s = *x.scratch;
    bool planar = false;
    if (!FastllmCudaSm90ProjectVerifyIndexer(*x.normed, *x.indexQueryWeight, *x.indexKeyWeight, *x.indexWeight,
                                         s.dsaLayer, planar))
        return false;
    FastllmCudaNaivePrepareVerifyIndexerScratch(rows, x.capacity, true, s);
    Output(s.windowValue, BFLOAT16, {rows, 16});
    Output(*x.query, BFLOAT16, {1, rows, 12288});
    Output(*x.attention, BFLOAT16, {1, rows, 8192});
    Output(*x.indices, INT32, {rows, 2048});
    for (int i = 0; i < rows; ++i) {
        auto &r = index.rows[i];
        int *selected = (int *)x.indices->cudaData + i * 2048;
        batch.rows[i].indices = selected;
        r.indices = selected;
        r.live = batch.rows[i].liveKeys;
        r.cache = batch.rows[i].cache;
        r.query = (BF16 *)s.indexQuery.cudaData + i * 2048;
        r.scale = (float *)s.indexScale.cudaData + i * 16;
        r.scores = (unsigned *)s.indexScores.cudaData + size_t(i) * x.capacity;
        r.workspace = (naive_topk::Workspace *)s.topk.cudaData + i;
        r.sequence = i;
        r.stride = 896;
    }
    auto prepare = fp8 ? DsaVerifyPrepare32<true> : DsaVerifyPrepare32<false>;
    prepare<<<dim3(rows, 26), 64>>>(
        batch, (const BF16 *)x.qkv->cudaData, (const BF16 *)s.dsaLayer.cudaData, planar,
        (const float *)x.positions->cudaData, x.theta, BF16(x.valueScale), (const float *)x.indexNorm->cudaData,
        (const float *)x.indexBias->cudaData, (BF16 *)x.query->cudaData, (BF16 *)s.indexQuery.cudaData,
        (float *)s.indexScale.cudaData, (BF16 *)s.windowValue.cudaData);
    if (fp8) LaunchDsaVerifyScores<true>(index, rows, x.requests, x.capacity, (const BF16 *)s.windowValue.cudaData);
    else LaunchDsaVerifyScores<false>(index, rows, x.requests, x.capacity, (const BF16 *)s.windowValue.cudaData);
    if (fp8 && rows <= DsaSelectGatherRows::Limit && x.capacity <= 16384) {
        const int resident = SelectGatherResidentBlocks();
        if (rows * 8 <= resident) {
            DsaSelectGatherRows tail{};
            std::copy_n(batch.rows, rows, tail.rows);
            std::copy_n(index.rows, rows, tail.index);
            auto *query = static_cast<const BF16 *>(x.query->cudaData);
            auto *sink = x.sink->dims.empty() ? nullptr : static_cast<const float *>(x.sink->cudaData);
            auto *output = static_cast<BF16 *>(x.attention->cudaData);
            DsaOutputWriter32 writer{packed};
            void *args[] = {&tail, &query, &sink, &output, &writer};
            fastllm::AssertInFastLLM(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(DsaSelectGather),
                dim3(rows, 8), 256, args, sizeof(naive_dsa_gather_sm90::Storage<8, 128, true>), cudaStreamPerThread) == cudaSuccess,
                "DSA selection/attention cooperative launch failed.");
            return true;
        }
    }
    if (x.capacity <= 16384)
        select<<<rows, 256, sortBytes>>>(index);
    else
        LaunchBatchDecodeIndexerTopK(index, rows, x.capacity);
    attentionKernel<<<dim3(rows, 64 / headsPerBlock), headsPerBlock * 32, attBytes>>>(
        batch, (const BF16 *)x.query->cudaData, x.sink->dims.empty() ? nullptr : (const float *)x.sink->cudaData,
        (BF16 *)x.attention->cudaData, DsaOutputWriter32{packed});
    CheckLaunch();
    return true;
#else
    return false;
#endif
}
