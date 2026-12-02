#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-indexer-attention.cuh"
#include "naive-n05-indexer.cuh"
#include "naive-n05-dsa-flash-sm90.cuh"
#include <unordered_set>

namespace naive_indexer {
namespace {
using BF = __nv_bfloat16;
constexpr int kQueries = 8, kThreads = 256;
constexpr int kSharedBytes = (128 + 64) * 256 + 128 * 8;

// K-major 128-byte swizzle. Each 64-column slab spans all matrix rows.
__device__ __forceinline__ int offset(int row, int col, int rows) {
    return col / 64 * rows * 64 + row * 64 + ((col % 64) ^ ((row % 8) * 8));
}
__device__ __forceinline__ unsigned long long descriptor(const BF *p) {
    return ((unsigned)__cvta_generic_to_shared(p) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void mma(float (&c)[32], unsigned long long a, unsigned long long b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
                   "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]),
                   "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]),
                   "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
                   "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
                 : "l"(a), "l"(b));
#endif
}
// Fold sixteen heads into the MMA M dimension. Q keeps its original E4M3
// values/scales, K keeps its storage precision, and weighted heads accumulate
// in ascending order. Reuse Q storage for dot products after both groups finish.
__global__ __launch_bounds__(256) void IndexerScores(const BF *q, FastllmNaiveKV k, const float *qscale,
                                                     const BF *weights, float *scores, int rows, int keys,
                                                     int past, int stride) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int Queries = kQueries, Threads = kThreads, M = Queries * 16;
    extern __shared__ __align__(1024) unsigned char buffer[];
    BF *sq = (BF *)buffer, *sk = sq + M * 128;
    float *sc = (float *)(sk + 64 * 128), *w = sc + M;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wg = tid / 128;
    int firstQ = blockIdx.y * Queries, firstK = blockIdx.x * 64;
    if (firstK > past + min(rows - 1, firstQ + Queries - 1)) {
        for (int i = tid; i < Queries * 64; i += Threads) {
            int row = firstQ + i / 64, col = firstK + i % 64;
            if (row < rows && col < keys)
                scores[(size_t)row * keys + col] = -INFINITY;
        }
        return;
    }
    for (int i = tid; i < M * 16; i += Threads) {
        int row = i / 16, d = i % 16 * 8;
        const BF *src = q + ((size_t)min(firstQ + row / 16, rows - 1) * 16 + row % 16) * 128 + d;
        unsigned dst = (unsigned)__cvta_generic_to_shared(sq + offset(row, d, M));
        int valid = firstQ + row / 16 < rows ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid)
                     : "memory");
    }
    for (int i = tid; i < 64 * 16; i += Threads) {
        int row = i / 16, d = i % 16 * 8;
        auto src = k.IndexRow(min(firstK + row, keys - 1), stride) + d;
        if (stride % 8 == 0 && !src.fp8) {
            unsigned dst = (unsigned)__cvta_generic_to_shared(sk + offset(row, d, 64));
            int valid = firstK + row < keys ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src.data), "r"(valid)
                         : "memory");
        } else if (stride % 8 == 0)
            *(uint4 *)(sk + offset(row, d, 64)) = firstK + row < keys ? src.Load8() : make_uint4(0, 0, 0, 0);
        else
            for (int j = 0; j < 8; ++j)
                sk[offset(row, d + j, 64)] = firstK + row < keys ? src[j] : __float2bfloat16(0.f);
    }
    if (tid < M) {
        int row = firstQ + tid / 16, h = tid % 16;
        sc[tid] = row < rows ? qscale[row * 16 + h] : 0.f;
        w[tid] = row < rows ? (float)weights[row * 16 + h] : 0.f;
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float dot[32] = {};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int d = 0; d < 128; d += 16)
        mma(dot, descriptor(sq + offset(wg * 64, d, M)), descriptor(sk + offset(0, d, 64)));
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
    {
        __syncthreads(); // Every warp group must finish reading the swizzled Q storage.
        float *partial = (float *)sq;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int m = warp * 16 + lane / 4 + half * 8, col = n * 8 + (lane % 4) * 2;
                *(float2 *)(partial + m * 64 + (col ^ ((m & 7) * 8))) =
                    make_float2(dot[n * 4 + half * 2], dot[n * 4 + half * 2 + 1]);
            }
        }
        __syncthreads();
        for (int i = tid; i < Queries * 64; i += Threads) {
            int row = i / 64, col = i % 64;
            float total = 0;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                int m = row * 16 + h;
                float scaled = partial[m * 64 + (col ^ ((m & 7) * 8))] * sc[m];
                total += fmaxf(scaled, 0.f) * w[m];
            }
            if (firstQ + row < rows && firstK + col < keys)
                scores[(size_t)(firstQ + row) * keys + firstK + col] =
                    firstK + col <= past + firstQ + row ? total * k.IndexScale(firstK + col, stride) : -INFINITY;
        }
    }
#endif
}
} // namespace

bool Prepare() {
    if (FastllmCudaRuntimeArch() != 90)
        return false;
    static thread_local std::unordered_set<int> initialized;
    int device = FastllmCudaGetDevice();
    if (initialized.count(device))
        return true;
    if (FastllmCudaGraphIsCapturingFast())
        return false;
    if (cudaFuncSetAttribute(IndexerScores, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes) !=
        cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    initialized.insert(device);
    return true;
}

void Launch(const BF *q, FastllmNaiveKV keys, const float *scales, const BF *weights, float *scores,
            int queries, int keyCount, int past, int stride) {
    IndexerScores<<<dim3((past + queries + 63) / 64, (queries + kQueries - 1) / kQueries), kThreads,
                    kSharedBytes>>>(q, keys, scales, weights, scores, queries, keyCount, past, stride);
}
} // namespace naive_indexer

#include "naive-n05-indexer-fp8.cuh"

#include "naive-n05-sm90-replicated-dsa.cuh"

namespace naive_indexer {
namespace {
constexpr int kWgmmaGroupLimit = 90;
struct WgmmaBatch {
    WgmmaGroup groups[kWgmmaGroupLimit];
};
static_assert(sizeof(WgmmaBatch) + 128 <= 32764);

template <int Threads>
__device__ __forceinline__ void LoadWgmmaKeyTile(const FastllmNaiveKV &keyKv, int stride,
                                                 int first, int n, int t,
                                                 unsigned char *dst, float *scaleDst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kKeys = 64, kDim = 128;
    const size_t rowBytes = (size_t)stride * (keyKv.fp8 ? 1 : 2);
    const bool onePage = !keyKv.pages || keyKv.pageLen % kKeys == 0;
    const auto tile = onePage ? keyKv.IndexRow(first, stride) : FastllmNaiveKVRow{};
    const int maxLocal = n - 1 - first;
    for (int i = t; i < kKeys * (kDim / 16); i += Threads) {
        const int key = i / 8, d = (i % 8) * 16;
        const auto base = onePage
            ? FastllmNaiveKVRow((const char *)tile.data + (size_t)min(key, maxLocal) * rowBytes, true)
            : keyKv.IndexRow(min(first + key, n - 1), stride);
        const unsigned smemAddr = (unsigned)__cvta_generic_to_shared(dst + native_fp8::storageOffset(key, d));
        const int valid = (first + key < n) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(smemAddr), "l"((const unsigned char *)base.data + d), "r"(valid) : "memory");
    }
    if (t < kKeys && keyKv.scaledIndexer) {
        const auto base = onePage
            ? FastllmNaiveKVRow((const char *)tile.data + (size_t)min(t, maxLocal) * rowBytes, true)
            : keyKv.IndexRow(min(first + t, n - 1), stride);
        const unsigned smemAddr = (unsigned)__cvta_generic_to_shared(&scaleDst[t]);
        const int valid = (first + t < n) ? 4 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
            :: "r"(smemAddr), "l"((const unsigned char *)base.data + 128), "r"(valid) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int Queries>
__global__ __launch_bounds__(Queries == 8 ? 256 : 128, Queries == 8 ? 3 : 4)
void HopperWgmmaScoresKernel(const __nv_bfloat16 *weights, const __grid_constant__ WgmmaBatch batch) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static_assert(Queries == 4 || Queries == 8);
    constexpr int kKeys = 64, kHeads = 16, kDim = 128;
    constexpr int Threads = (Queries == 8) ? 256 : 128;
    const WgmmaGroup &g = batch.groups[blockIdx.y];
    FastllmNaiveKV keyKv = g.key;
    keyKv.Bind(g.cache);
    const int tileStride = int(gridDim.x) * kKeys;
    const int t = threadIdx.x;
    const int wg = (Queries == 8) ? (t >> 7) : 0;
    __shared__ int sEnds[Queries];
    __shared__ int sMaxEnd;
    if (t < Queries) {
        sEnds[t] = *g.live[t];
    }
    __syncthreads();
    if (t == 0) {
        int m = 0;
#pragma unroll
        for (int q = 0; q < Queries; ++q) m = max(m, sEnds[q]);
        sMaxEnd = m;
    }
    __syncthreads();
    const int n = sMaxEnd;
    int first = int(blockIdx.x) * kKeys;
    if (first >= n) return;
    int myEnds[4];
    unsigned *myScores[4];
#pragma unroll
    for (int ql = 0; ql < 4; ++ql) {
        const int q = wg * 4 + ql;
        myEnds[ql] = sEnds[q];
        myScores[ql] = g.scores[q];
    }
    __shared__ __align__(1024) unsigned char qs[Queries * kHeads * kDim];
    __shared__ __align__(1024) unsigned char buffers[2][kKeys * kDim];
    __shared__ __align__(16) float keyScales[2][kKeys];
    __shared__ __align__(16) float4 sScale4[Queries][4], sWeight4[Queries][4];
    // Vectorized 8-BF16 -> 8-FP8 query packing into 128B-swizzled SMEM (only 8 iters/thread).
    for (int i = t; i < Queries * kHeads * (kDim / 8); i += Threads) {
        const int rowIdx = i >> 4, d = (i & 15) * 8;
        const int q = rowIdx >> 4, h = rowIdx & 15;
        uint2 packed = make_uint2(0u, 0u);
        if (sEnds[q] > 0) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(g.query[q] + h * kDim + d);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
            const unsigned p0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
            const unsigned p1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
            const unsigned p2 = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
            const unsigned p3 = __nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3);
            packed = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
        }
        *reinterpret_cast<uint2 *>(qs + native_fp8::storageOffset(rowIdx, d)) = packed;
    }
    if (t < Queries * 4) {
        const int q = t >> 2, sub = t & 3;
        const bool live = sEnds[q] > 0;
        const float *sc = g.scale[q];
        const __nv_bfloat16 *wt = weights + size_t(g.sequence[q]) * kHeads;
        sScale4[q][sub] = live
            ? make_float4(sc[sub * 2 + 0], sc[sub * 2 + 1], sc[8 + sub * 2 + 0], sc[8 + sub * 2 + 1])
            : make_float4(0.f, 0.f, 0.f, 0.f);
        sWeight4[q][sub] = make_float4(
            (float)wt[sub * 2 + 0], (float)wt[sub * 2 + 1],
            (float)wt[8 + sub * 2 + 0], (float)wt[8 + sub * 2 + 1]);
    }
    const int localT = t & 127;
    const int warp = localT >> 5, lane = localT & 31;
    const int sub = lane & 3;
    const int key0 = warp * 16 + (lane >> 2), key1 = key0 + 8;
    const bool scaled = keyKv.scaledIndexer;
    LoadWgmmaKeyTile<Threads>(keyKv, g.stride, first, n, t, buffers[0], keyScales[0]);
    int stage = 0;
    for (; first < n; first += tileStride, stage ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + tileStride < n)
            LoadWgmmaKeyTile<Threads>(keyKv, g.stride, first + tileStride, n, t,
                                      buffers[stage ^ 1], keyScales[stage ^ 1]);
        float dot[32]{};
        asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int d = 0; d < kDim; d += 32) {
            native_fp8::mmaFp8(
                dot,
                native_fp8::descriptor(buffers[stage] + d),
                native_fp8::descriptor(qs + wg * 64 * kDim + d));
        }
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
        const float ks0 = scaled ? keyScales[stage][key0] : 1.f;
        const float ks1 = scaled ? keyScales[stage][key1] : 1.f;
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
            const int q = wg * 4 + ql;
            const float4 sc = sScale4[q][sub];
            const float4 wt = sWeight4[q][sub];
            float p0 = fmaf(fmaxf(dot[ql * 8 + 0] * sc.x, 0.f), wt.x, 0.f);
            p0 = fmaf(fmaxf(dot[ql * 8 + 1] * sc.y, 0.f), wt.y, p0);
            p0 = fmaf(fmaxf(dot[ql * 8 + 4] * sc.z, 0.f), wt.z, p0);
            p0 = fmaf(fmaxf(dot[ql * 8 + 5] * sc.w, 0.f), wt.w, p0);
            float p1 = fmaf(fmaxf(dot[ql * 8 + 2] * sc.x, 0.f), wt.x, 0.f);
            p1 = fmaf(fmaxf(dot[ql * 8 + 3] * sc.y, 0.f), wt.y, p1);
            p1 = fmaf(fmaxf(dot[ql * 8 + 6] * sc.z, 0.f), wt.z, p1);
            p1 = fmaf(fmaxf(dot[ql * 8 + 7] * sc.w, 0.f), wt.w, p1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
            if (sub == 0 && first + key0 < myEnds[ql])
                myScores[ql][first + key0] = naive_topk::OrderedScoreBits(p0 * ks0);
            else if (sub == 1 && first + key1 < myEnds[ql])
                myScores[ql][first + key1] = naive_topk::OrderedScoreBits(p1 * ks1);
        }
    }
#endif
}
} // namespace

bool LaunchWgmmaScores(const WgmmaGroup *groups, int groupCount, int queries,
                       int scoreBlocks, const __nv_bfloat16 *weights) {
    if (!groups || groupCount <= 0 || (queries != 4 && queries != 8) || scoreBlocks <= 0)
        return false;
    // This translation unit is built exclusively for sm_90a.
    if (FastllmCudaRuntimeArch() != 90) return false;
    for (int start = 0; start < groupCount; start += kWgmmaGroupLimit) {
        const int n = std::min(kWgmmaGroupLimit, groupCount - start);
        WgmmaBatch batch{};
        std::copy_n(groups + start, n, batch.groups);
        const dim3 grid(scoreBlocks, n);
        if (queries == 8)
            HopperWgmmaScoresKernel<8><<<grid, 256, 0, cudaStreamPerThread>>>(weights, batch);
        else
            HopperWgmmaScoresKernel<4><<<grid, 128, 0, cudaStreamPerThread>>>(weights, batch);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}
} // namespace naive_indexer

bool FastllmCudaTrySm90FlashDsaPrefill(const std::vector<FastllmNaivePrefillAttentionItem> &items,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim) {
    using namespace fastllm;
    if (items.empty() || FastllmCudaRuntimeArch() != 90) return false;
    if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0 || (heads / kvHeads) % 16 != 0 ||
        dim != 192 || valueDim != 128) return false;
    const float *sinkPtr = nullptr;
    if (!sink.dims.empty()) {
        if (sink.dataType != FLOAT32 || sink.dataDevice != DataDevice::CUDA || !sink.cudaData ||
            sink.Count(0) < (uint64_t)heads) return false;
        sinkPtr = (const float *)sink.cudaData;
    }
    const DataType kvType = items.front().key ? items.front().key->dataType : DATA_AUTO_NONE;
    if (kvType != FP8_E4M3 && kvType != BFLOAT16) return false;
    for (const auto &item : items) {
        if (!item.query || !item.key || !item.value || !item.indices || !item.output || item.past < 0 ||
            item.packed.completedRows != nullptr) return false;
        const auto &q = *item.query, &k = *item.key, &v = *item.value, &ids = *item.indices;
        if (q.dims.size() != 3 || q.dims[0] != 1 || q.dims[1] <= 0 || q.dims[2] != (int64_t)heads * 192 ||
            k.dims.size() != 3 || k.dims[0] != 1 || k.dims[1] <= 0 || k.dims[2] < (int64_t)kvHeads * 192 ||
            k.dims[2] % 8 != 0 ||
            v.dims.size() != 3 || v.dims[0] != 1 || v.dims[1] != k.dims[1] || v.dims[2] != (int64_t)kvHeads * 128 ||
            q.dataType != BFLOAT16 || k.dataType != kvType || v.dataType != kvType ||
            q.dataDevice != DataDevice::CUDA || k.dataDevice != DataDevice::CUDA || v.dataDevice != DataDevice::CUDA ||
            q.dataDeviceIds != k.dataDeviceIds || q.dataDeviceIds != v.dataDeviceIds ||
            !q.cudaData || !k.cudaData || !v.cudaData ||
            (size_t)q.cudaData % 16 != 0 ||
            ids.dataType != INT32 || ids.dims.size() != 2 || ids.dims[0] != q.dims[1] || ids.dims[1] <= 0 ||
            ids.dataDevice != DataDevice::CUDA || ids.dataDeviceIds != q.dataDeviceIds || !ids.cudaData)
            return false;
        if (q.dataDeviceIds.size() != 1 || q.dataDeviceIds.front() != FastllmCudaGetDevice() ||
            (sinkPtr && sink.dataDeviceIds != q.dataDeviceIds)) return false;
        if ((k.isPagedKVCache && (!k.pagedKVCacheData || k.pageLen <= 0)) ||
            (v.isPagedKVCache && (!v.pagedKVCacheData || v.pageLen <= 0))) return false;
        FastllmNaiveKV kvK(k), kvV(v);
        if (!kvK.base || !kvV.base || kvK.fp4 || kvV.fp4 ||
            (size_t)kvK.base % 16 != 0 || (size_t)kvV.base % 16 != 0) return false;
    }
    const bool fp8 = (kvType == FP8_E4M3);
    naive_dsa_sm90::Batch batch{};
    auto flush = [&]() -> bool {
        if (!batch.count) return true;
        bool ok = naive_dsa_sm90::LaunchFlashPrefill(batch, fp8, sinkPtr, heads, kvHeads);
        batch.count = 0;
        batch.rows = 0;
        return ok;
    };
    for (const auto &item : items) {
        const auto &q = *item.query, &k = *item.key, &v = *item.value, &ids = *item.indices;
        const int rows = q.dims[1];
        auto &out = *item.output;
        out.dataType = BFLOAT16; out.UpdateUnitSize();
        out.Resize({1, rows, heads * 128});
        out.ToDevice(DataDevice::CUDA, q.dataDeviceIds, false);
        out.Allocate(false);
        if (batch.count == naive_dsa_sm90::kMaxBatchEntries) {
            if (!flush()) return false;
        }
        auto &e = batch.entries[batch.count++];
        e.query = (const __nv_bfloat16 *)q.cudaData;
        e.key = FastllmNaiveKV(k);
        e.value = FastllmNaiveKV(v);
        e.indices = (const int *)ids.cudaData;
        e.output = (__nv_bfloat16 *)out.cudaData;
        e.rowOffset = batch.rows;
        e.keys = k.dims[1];
        e.topK = ids.dims[1];
        e.past = item.past;
        e.keyStride = k.dims[2];
        batch.rows += rows;
    }
    return flush();
}
