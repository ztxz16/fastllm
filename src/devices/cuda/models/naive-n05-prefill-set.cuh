#pragma once
#include "naive-n05-topk-common.cuh"
#include <cub/block/block_scan.cuh>
#include <cuda_fp8.h>

namespace naive_indexer_sm100 {
constexpr int PrefillSetCapacity = 6144;

__host__ __device__ constexpr bool FitsPrefillSet(int candidates) {
    return candidates >= naive_topk::kTopK && candidates <= PrefillSetCapacity;
}

__device__ __forceinline__ void WarpBitonicSort2048(unsigned *buf, int t, int lane) {
    constexpr int keep = naive_topk::kTopK;
    auto warp_bitonic_32 = [&](unsigned &v, bool asc) {
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            bool dir = asc ^ ((lane & k) != 0);
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                unsigned o = __shfl_xor_sync(0xffffffff, v, j);
                bool takeMax = ((lane & j) != 0) ^ (!dir);
                v = takeMax ? max(v, o) : min(v, o);
            }
        }
    };
    auto warp_merge_32 = [&](unsigned &v, bool asc) {
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            unsigned o = __shfl_xor_sync(0xffffffff, v, j);
            bool takeMax = ((lane & j) != 0) ^ (!asc);
            v = takeMax ? max(v, o) : min(v, o);
        }
    };
    const int wBase = (t >> 5) * 128;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int blk = (t >> 5) * 4 + b;
        unsigned v = buf[wBase + b * 32 + lane];
        warp_bitonic_32(v, (blk & 1) == 0);
        buf[wBase + b * 32 + lane] = v;
    }
    __syncthreads();
    auto cmp_swap = [&](int p, int k, int j) {
        const int ix = ((p & ~(j - 1)) << 1) | (p & (j - 1));
        const int iy = ix | j;
        const unsigned a = buf[ix], b = buf[iy];
        const bool asc = ((ix & k) == 0);
        if ((a > b) == asc) { buf[ix] = b; buf[iy] = a; }
    };
    for (int k = 64; k <= keep; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            cmp_swap(t, k, j);
            cmp_swap(t + 512, k, j);
            __syncthreads();
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = wBase + b * 32 + lane;
            unsigned v = buf[idx];
            warp_merge_32(v, (idx & k) == 0);
            buf[idx] = v;
        }
        __syncthreads();
    }
}

// Select exact TopK from unordered candidate pairs (supporting warp-buffered
// ring emission and SplitK), breaking score ties by lowest KV position, and
// emit the 2048 selected positions in ascending KV order.
template <bool SortOutput = true>
__global__ __launch_bounds__(512, 3) void SelectPrefillSetUnordered(
        const unsigned long long *__restrict__ packed, const int *__restrict__ counts,
        int *__restrict__ indices, int *__restrict__ retryRows, int *__restrict__ retryCount) {
    constexpr int threads = 512, keep = naive_topk::kTopK, pairsPerThr = PrefillSetCapacity / (threads * 2);
    static_assert(PrefillSetCapacity % (threads * 2) == 0);
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ union {
        unsigned hist[2048];
        unsigned bufA[keep];
    } smem;
    __shared__ unsigned long long tieBuf[512];
    __shared__ unsigned prefix, common, tieCount;
    __shared__ int rank, shift, active;
    __shared__ unsigned warpOffsets[threads / 32];

    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int count = counts[row];
    if (!FitsPrefillSet(count)) {
        if (!t && retryRows && retryCount) retryRows[atomicAdd(retryCount, 1)] = row;
        return;
    }
    packed += size_t(row) * PrefillSetCapacity;
    indices += size_t(row) * keep;

    const unsigned first = unsigned(packed[0] >> 32);
    unsigned bits[pairsPerThr * 2], ids[pairsPerThr * 2];
    unsigned diff = 0;
    const int maxP = (count + 1) >> 1;
    const ulonglong2 *packed2 = reinterpret_cast<const ulonglong2 *>(packed);
    int myPairs = 0;
    #pragma unroll
    for (int k = 0; k < pairsPerThr; ++k) {
        const int p = t + k * threads;
        if (p < maxP) {
            myPairs = k + 1;
            const int j0 = p << 1;
            unsigned long long p0, p1;
            if (j0 + 1 < count) {
                const ulonglong2 v = __ldcs(packed2 + p);
                p0 = v.x; p1 = v.y;
            } else {
                p0 = __ldcs(packed + j0);
                p1 = 0ull;
            }
            const unsigned b0 = unsigned(p0 >> 32), i0 = ~unsigned(p0);
            const unsigned b1 = unsigned(p1 >> 32), i1 = ~unsigned(p1);
            bits[2 * k] = b0;     ids[2 * k] = i0;
            bits[2 * k + 1] = b1; ids[2 * k + 1] = i1;
            diff |= b0 ^ first;
            if (j0 + 1 < count) diff |= b1 ^ first;
        }
    }

    const int warpPairs = (warp * 32 < maxP) ? (((maxP - 1) - warp * 32) / threads + 1) : 0;

    if (!t) { common = 0; active = count; rank = keep; tieCount = 0; }
    __syncthreads();
    for (int d = 16; d; d >>= 1) diff |= __shfl_xor_sync(0xffffffffu, diff, d);
    if (!lane) atomicOr(&common, diff);
    __syncthreads();

    const unsigned commVal = common;
    const int s0 = commVal ? max(0, 21 - __clz(commVal)) : -1;
    const unsigned topMask = (s0 < 0 || s0 + 11 >= 32) ? 0u : (~0u << (s0 + 11));
    const unsigned topPrefix = first & topMask;

    if (s0 >= 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) smem.hist[t + k * threads] = 0u;
        __syncthreads();
        for (int k = 0; k < myPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            atomicAdd(&smem.hist[(bits[2 * k] >> s0) & 2047u], 1u);
            if (j0 + 1 < count) atomicAdd(&smem.hist[(bits[2 * k + 1] >> s0) & 2047u], 1u);
        }
        __syncthreads();
        const int bBase = 2047 - t * 4;
        const int c0 = int(smem.hist[bBase]);
        const int c1 = int(smem.hist[bBase - 1]);
        const int c2 = int(smem.hist[bBase - 2]);
        const int c3 = int(smem.hist[bBase - 3]);
        const int s4 = c0 + c1 + c2 + c3;
        int before4;
        Scan(scan).ExclusiveSum(s4, before4);
        if (before4 < keep && before4 + s4 >= keep) {
            int acc = before4, hitOff = 0, hitCnt = c0;
            if (acc + c0 >= keep) { hitOff = 0; hitCnt = c0; }
            else if (acc + c0 + c1 >= keep) { acc += c0; hitOff = 1; hitCnt = c1; }
            else if (acc + c0 + c1 + c2 >= keep) { acc += c0 + c1; hitOff = 2; hitCnt = c2; }
            else { acc += c0 + c1 + c2; hitOff = 3; hitCnt = c3; }
            prefix = topPrefix | (unsigned(bBase - hitOff) << s0);
            rank = keep - acc;
            active = hitCnt;
        }
        __syncthreads();
    }

    const unsigned winMask = (s0 < 0) ? ~0u : (topMask | (0x7ffu << s0));
    const unsigned winPrefix = (s0 < 0) ? first : prefix;
    const int remRank = (s0 < 0) ? keep : rank;
    const int binActive = (s0 < 0) ? count : active;

    if (binActive == remRank) {
        // The cutoff bin is fully selected, so no finer score bits are needed.
        unsigned total = 0;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const bool t0 = v0 && ((bits[2 * k] & winMask) >= winPrefix);
            const bool t1 = v0 && (j0 + 1 < count) && ((bits[2 * k + 1] & winMask) >= winPrefix);
            total += __popc(__ballot_sync(0xffffffffu, t0)) + __popc(__ballot_sync(0xffffffffu, t1));
        }
        if (!lane) warpOffsets[warp] = total;
        __syncthreads();
        if (t < 32) {
            unsigned n = t < threads / 32 ? warpOffsets[t] : 0u, sum = n;
            #pragma unroll
            for (int d = 1; d < threads / 32; d <<= 1) {
                unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
                if (t >= d) sum += prev;
            }
            if (t < threads / 32) warpOffsets[t] = sum - n;
        }
        __syncthreads();
        unsigned posBase = warpOffsets[warp];
        const unsigned earlier = (1u << lane) - 1u;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const bool t0 = v0 && ((bits[2 * k] & winMask) >= winPrefix);
            const unsigned m0 = __ballot_sync(0xffffffffu, t0);
            if (t0) {
                const int pos = int(posBase) + __popc(m0 & earlier);
                if (pos < keep) smem.bufA[pos] = ids[2 * k];
            }
            posBase += __popc(m0);
            const bool t1 = v0 && (j0 + 1 < count) && ((bits[2 * k + 1] & winMask) >= winPrefix);
            const unsigned m1 = __ballot_sync(0xffffffffu, t1);
            if (t1) {
                const int pos = int(posBase) + __popc(m1 & earlier);
                if (pos < keep) smem.bufA[pos] = ids[2 * k + 1];
            }
            posBase += __popc(m1);
        }
        __syncthreads();
    } else if (binActive <= 512) {
        // Fast path 2: compact <= 512 cutoff-bin elements into tieBuf and resolve exact top remRank directly.
        unsigned total = 0;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const unsigned b0m = v0 ? (bits[2 * k] & winMask) : 0u;
            const bool g0 = v0 && (b0m > winPrefix);
            if (v0 && b0m == winPrefix)
                tieBuf[atomicAdd(&tieCount, 1u)] = (uint64_t(bits[2 * k]) << 32) | uint64_t(~ids[2 * k]);
            const bool v1 = v0 && (j0 + 1 < count);
            const unsigned b1m = v1 ? (bits[2 * k + 1] & winMask) : 0u;
            const bool g1 = v1 && (b1m > winPrefix);
            if (v1 && b1m == winPrefix)
                tieBuf[atomicAdd(&tieCount, 1u)] = (uint64_t(bits[2 * k + 1]) << 32) | uint64_t(~ids[2 * k + 1]);
            total += __popc(__ballot_sync(0xffffffffu, g0)) + __popc(__ballot_sync(0xffffffffu, g1));
        }
        if (!lane) warpOffsets[warp] = total;
        __syncthreads();
        if (t < 32) {
            unsigned n = t < threads / 32 ? warpOffsets[t] : 0u, sum = n;
            #pragma unroll
            for (int d = 1; d < threads / 32; d <<= 1) {
                unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
                if (t >= d) sum += prev;
            }
            if (t < threads / 32) warpOffsets[t] = sum - n;
        }
        __syncthreads();
        unsigned posBase = warpOffsets[warp];
        const unsigned earlier = (1u << lane) - 1u;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const bool g0 = v0 && ((bits[2 * k] & winMask) > winPrefix);
            const unsigned m0 = __ballot_sync(0xffffffffu, g0);
            if (g0) {
                const int pos = int(posBase) + __popc(m0 & earlier);
                if (pos < keep - remRank) smem.bufA[pos] = ids[2 * k];
            }
            posBase += __popc(m0);
            const bool g1 = v0 && (j0 + 1 < count) && ((bits[2 * k + 1] & winMask) > winPrefix);
            const unsigned m1 = __ballot_sync(0xffffffffu, g1);
            if (g1) {
                const int pos = int(posBase) + __popc(m1 & earlier);
                if (pos < keep - remRank) smem.bufA[pos] = ids[2 * k + 1];
            }
            posBase += __popc(m1);
        }
        if (t < binActive) {
            const unsigned long long myVal = tieBuf[t];
            int gt = 0;
            for (int k = 0; k < binActive; ++k) gt += (tieBuf[k] > myVal);
            if (gt < remRank) smem.bufA[(keep - remRank) + gt] = ~unsigned(myVal);
        }
        __syncthreads();
    } else {
        // Rare fallback (> 512 elements in the 11-bit cutoff bin): refine remaining score bits + exact id tie-break.
        if (!t) {
            prefix = winPrefix;
            rank = remRank;
            active = binActive;
            shift = (s0 > 0) ? max(0, s0 - 8) : -1;
        }
        __syncthreads();
        unsigned mask = winMask;
        while (shift >= 0 && active != rank) {
            const int bit = shift, wanted = rank;
            const unsigned previous = prefix;
            if (t < 256) smem.hist[t] = 0u;
            __syncthreads();
            for (int k = 0; k < myPairs; ++k) {
                const int j0 = (t + k * threads) << 1;
                if ((bits[2 * k] & mask) == previous)
                    atomicAdd(&smem.hist[(bits[2 * k] >> bit) & 255u], 1u);
                if (j0 + 1 < count && (bits[2 * k + 1] & mask) == previous)
                    atomicAdd(&smem.hist[(bits[2 * k + 1] >> bit) & 255u], 1u);
            }
            __syncthreads();
            const int bin = 255 - t, n = t < 256 ? int(smem.hist[bin]) : 0;
            int before;
            Scan(scan).ExclusiveSum(n, before);
            if (before < wanted && before + n >= wanted) {
                prefix = previous | (unsigned(bin) << bit);
                rank = wanted - before;
                active = n;
                shift = bit ? max(0, bit - 8) : -1;
            }
            mask |= 255u << bit;
            __syncthreads();
        }
        const unsigned cut = prefix;
        const int ties = rank;
        const bool all = active == ties;
        unsigned idCut = ~0u;
        if (!all) {
            if (!t) { prefix = 0u; rank = ties; }
            __syncthreads();
            unsigned idMask = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const int bit = 24 - pass * 8, wanted = rank;
                const unsigned previous = prefix;
                if (t < 256) smem.hist[t] = 0u;
                __syncthreads();
                for (int k = 0; k < myPairs; ++k) {
                    const int j0 = (t + k * threads) << 1;
                    if (bits[2 * k] == cut && (ids[2 * k] & idMask) == previous)
                        atomicAdd(&smem.hist[(ids[2 * k] >> bit) & 255u], 1u);
                    if (j0 + 1 < count && bits[2 * k + 1] == cut && (ids[2 * k + 1] & idMask) == previous)
                        atomicAdd(&smem.hist[(ids[2 * k + 1] >> bit) & 255u], 1u);
                }
                __syncthreads();
                const int bin = t, n = t < 256 ? int(smem.hist[bin]) : 0;
                int before;
                Scan(scan).ExclusiveSum(n, before);
                if (before < wanted && before + n >= wanted) {
                    prefix = previous | (unsigned(bin) << bit);
                    rank = wanted - before;
                }
                idMask |= 255u << bit;
                __syncthreads();
            }
            idCut = prefix;
        }
        unsigned total = 0;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const bool t0 = v0 && (all ? (bits[2 * k] >= cut) : (bits[2 * k] > cut || (bits[2 * k] == cut && ids[2 * k] <= idCut)));
            const bool t1 = v0 && (j0 + 1 < count) &&
                (all ? (bits[2 * k + 1] >= cut) : (bits[2 * k + 1] > cut || (bits[2 * k + 1] == cut && ids[2 * k + 1] <= idCut)));
            total += __popc(__ballot_sync(0xffffffffu, t0)) + __popc(__ballot_sync(0xffffffffu, t1));
        }
        if (!lane) warpOffsets[warp] = total;
        __syncthreads();
        if (t < 32) {
            unsigned n = t < threads / 32 ? warpOffsets[t] : 0u, sum = n;
            #pragma unroll
            for (int d = 1; d < threads / 32; d <<= 1) {
                unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
                if (t >= d) sum += prev;
            }
            if (t < threads / 32) warpOffsets[t] = sum - n;
        }
        __syncthreads();
        unsigned posBase = warpOffsets[warp];
        const unsigned earlier = (1u << lane) - 1u;
        for (int k = 0; k < warpPairs; ++k) {
            const int j0 = (t + k * threads) << 1;
            const bool v0 = (k < myPairs);
            const bool t0 = v0 && (all ? (bits[2 * k] >= cut) : (bits[2 * k] > cut || (bits[2 * k] == cut && ids[2 * k] <= idCut)));
            const unsigned m0 = __ballot_sync(0xffffffffu, t0);
            if (t0) {
                const int pos = int(posBase) + __popc(m0 & earlier);
                if (pos < keep) smem.bufA[pos] = ids[2 * k];
            }
            posBase += __popc(m0);
            const bool t1 = v0 && (j0 + 1 < count) &&
                (all ? (bits[2 * k + 1] >= cut) : (bits[2 * k + 1] > cut || (bits[2 * k + 1] == cut && ids[2 * k + 1] <= idCut)));
            const unsigned m1 = __ballot_sync(0xffffffffu, t1);
            if (t1) {
                const int pos = int(posBase) + __popc(m1 & earlier);
                if (pos < keep) smem.bufA[pos] = ids[2 * k + 1];
            }
            posBase += __popc(m1);
        }
        __syncthreads();
    }

    if constexpr (SortOutput) {
        WarpBitonicSort2048(smem.bufA, t, lane);
    }
    if ((uintptr_t(indices) & 15) == 0) {
        __stcs(reinterpret_cast<int4 *>(indices) + t, reinterpret_cast<const int4 *>(smem.bufA)[t]);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) indices[t + i * 512] = int(smem.bufA[t + i * 512]);
    }
}

// Zero-sync GPU fallback for any rare row whose sampled candidate count fell
// outside [kTopK, PrefillSetCapacity] (e.g., all-tied weights == 0).
// Returns immediately when *retryCount == 0; requires zero global scratch.
__global__ __launch_bounds__(512, 1) void RetryPrefillRowsSm100(
        const unsigned char *packedQ, const float *queryScales, const __nv_bfloat16 *weights,
        FastllmNaiveKV cache, int stride, int length, int past,
        const int *retryRows, const int *retryCount, int *indices) {
    const int nRetry = *retryCount;
    if (blockIdx.x >= nRetry) return;

    constexpr int threads = 512, keep = naive_topk::kTopK;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ float qF[16][128];
    __shared__ float qFac[16];
    __shared__ unsigned long long buf[4096];
    __shared__ unsigned hist[256], prefix, common;
    __shared__ int rank, shift, active;
    __shared__ unsigned warpOffsets[threads / 32];

    const int t = threadIdx.x, lane = t & 31;

    for (int idx = blockIdx.x; idx < nRetry; idx += gridDim.x) {
        const int row = retryRows[idx];
        const int live = min(length, past + row + 1);

        // Load dequantized FP8 query and head weights for this row
        for (int j = t; j < 16 * 128; j += threads) {
            __nv_fp8_e4m3 e;
            e.__x = packedQ[size_t(row) * 2048 + j];
            qF[j >> 7][j & 127] = float(e);
        }
        if (t < 16) {
            qFac[t] = float(weights[size_t(row) * 16 + t]) * queryScales[size_t(row) * 16 + t];
        }
        __syncthreads();

        for (int chunkStart = 0; chunkStart < live; chunkStart += keep) {
            const int chunkN = min(keep, live - chunkStart);
            const int dstOff = (chunkStart == 0) ? 0 : keep;
            for (int j = t; j < chunkN; j += threads) {
                const int col = chunkStart + j;
                auto src = cache.IndexRow(col, stride);
                const uint4 *k4 = reinterpret_cast<const uint4 *>(src.data);
                float acc[16] = {};
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint4 kv = k4[g];
                    const unsigned words[4] = {kv.x, kv.y, kv.z, kv.w};
                    float kf[16];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            __nv_fp8_e4m3 e;
                            e.__x = (words[w] >> (b * 8)) & 0xffu;
                            kf[w * 4 + b] = float(e);
                        }
                    }
                    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
                        float s = acc[h];
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) s = fmaf(qF[h][g * 16 + u], kf[u], s);
                        acc[h] = s;
                    }
                }
                float sum = 0.f;
                #pragma unroll
                for (int h = 0; h < 16; ++h) sum += fmaxf(acc[h], 0.f) * qFac[h];
                const float ks = cache.scaledIndexer ? cache.IndexScale(col, stride) : 1.f;
                buf[dstOff + j] = naive_topk::TopKOrder(naive_topk::OrderedScoreBits(sum * ks), col);
            }
            __syncthreads();

            if (chunkStart > 0) {
                const int totalN = keep + chunkN;
                const int warpBase = (t / 32) * (32 * 8);
                unsigned bits[8], ids[8], diff = 0;
                const unsigned first = unsigned(buf[0] >> 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int j = warpBase + i * 32 + lane;
                    const auto pair = j < totalN ? buf[j] : 0ull;
                    bits[i] = unsigned(pair >> 32);
                    ids[i] = ~unsigned(pair);
                    if (j < totalN) diff |= bits[i] ^ first;
                }
                if (!t) { common = 0; active = totalN; rank = keep; }
                __syncthreads();
                for (int d = 16; d; d >>= 1) diff |= __shfl_xor_sync(0xffffffff, diff, d);
                if (!lane) atomicOr(&common, diff);
                __syncthreads();
                if (!t) {
                    shift = common ? max(0, 24 - __clz(common)) : -1;
                    prefix = common ? (first & (0xffffff00u << shift)) : first;
                }
                __syncthreads();
                unsigned mask = shift < 0 ? ~0u : (0xffffff00u << shift);
                while (shift >= 0 && active != rank) {
                    const int bit = shift, wanted = rank;
                    const unsigned previous = prefix;
                    if (t < 256) hist[t] = 0;
                    __syncthreads();
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool ok = (warpBase + i * 32 + lane < totalN) && ((bits[i] & mask) == previous);
                        const int bucket = ok ? int((bits[i] >> bit) & 255u) : 256;
                        unsigned peers = __match_any_sync(0xffffffff, bucket);
                        if (bucket < 256 && lane == __ffs(peers) - 1) atomicAdd(&hist[bucket], __popc(peers));
                    }
                    __syncthreads();
                    const int bin = 255 - t, n = t < 256 ? int(hist[bin]) : 0;
                    int before;
                    Scan(scan).ExclusiveSum(n, before);
                    if (before < wanted && before + n >= wanted) {
                        prefix = previous | (unsigned(bin) << bit);
                        rank = wanted - before;
                        active = n;
                        shift = bit ? max(0, bit - 8) : -1;
                    }
                    mask |= 255u << bit;
                    __syncthreads();
                }
                const unsigned cut = prefix;
                const int ties = rank;
                const bool all = active == ties;
                unsigned idCut = ~0u;
                if (!all) {
                    if (!t) { prefix = 0; rank = ties; }
                    __syncthreads();
                    unsigned idMask = 0u;
                    for (int pass = 0; pass < 4; ++pass) {
                        const int bit = 24 - pass * 8, wanted = rank;
                        const unsigned previous = prefix;
                        if (t < 256) hist[t] = 0;
                        __syncthreads();
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const bool ok = (warpBase + i * 32 + lane < totalN) && (bits[i] == cut) && ((ids[i] & idMask) == previous);
                            const int bucket = ok ? int((ids[i] >> bit) & 255u) : 256;
                            unsigned peers = __match_any_sync(0xffffffff, bucket);
                            if (bucket < 256 && lane == __ffs(peers) - 1) atomicAdd(&hist[bucket], __popc(peers));
                        }
                        __syncthreads();
                        const int bin = t, n = t < 256 ? int(hist[bin]) : 0;
                        int before;
                        Scan(scan).ExclusiveSum(n, before);
                        if (before < wanted && before + n >= wanted) {
                            prefix = previous | (unsigned(bin) << bit);
                            rank = wanted - before;
                        }
                        idMask |= 255u << bit;
                        __syncthreads();
                    }
                    idCut = prefix;
                }
                unsigned total = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool valid = warpBase + i * 32 + lane < totalN;
                    const bool take = valid && (all ? (bits[i] >= cut) : (bits[i] > cut || (bits[i] == cut && ids[i] <= idCut)));
                    total += __popc(__ballot_sync(0xffffffff, take));
                }
                if (!lane) warpOffsets[t / 32] = total;
                __syncthreads();
                if (t < 32) {
                    unsigned n = t < threads / 32 ? warpOffsets[t] : 0, sum = n;
                    #pragma unroll
                    for (int d = 1; d < threads / 32; d *= 2) {
                        unsigned prev = __shfl_up_sync(0xffffffff, sum, d);
                        if (t >= d) sum += prev;
                    }
                    if (t < threads / 32) warpOffsets[t] = sum - n;
                }
                __syncthreads();
                unsigned posBase = warpOffsets[t / 32];
                const unsigned earlier = (1u << lane) - 1u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool valid = warpBase + i * 32 + lane < totalN;
                    const bool take = valid && (all ? (bits[i] >= cut) : (bits[i] > cut || (bits[i] == cut && ids[i] <= idCut)));
                    const unsigned m = __ballot_sync(0xffffffff, take);
                    if (take) {
                        const int pos = int(posBase) + __popc(m & earlier);
                        if (pos < keep) buf[pos] = naive_topk::TopKOrder(bits[i], int(ids[i]));
                    }
                    posBase += __popc(m);
                }
                __syncthreads();
            }
        }

        // Sort the winning IDs in the space following the retained pairs.
        unsigned *outIds = reinterpret_cast<unsigned *>(buf + keep);
        #pragma unroll
        for (int i = 0; i < 4; ++i) outIds[t + i * 512] = ~unsigned(buf[t + i * 512]);
        __syncthreads();
        WarpBitonicSort2048(outIds, t, lane);
        int *rowOut = indices + size_t(row) * keep;
        #pragma unroll
        for (int i = 0; i < 4; ++i) rowOut[t + i * 512] = int(outIds[t + i * 512]);
        __syncthreads();
    }
}

} // namespace naive_indexer_sm100
