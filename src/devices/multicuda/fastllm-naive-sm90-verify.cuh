#pragma once

// Included beside the TP8 collective primitives. The grid size is bounded by the
// actual residency on each GPU. No producer spins on an unscheduled block.
namespace hopper_verify {
using BF = __nv_bfloat16;
constexpr int Threads = 512, Heads = 8, QDim = 192, VDim = 128;
constexpr int RowLimit = 32, ShardWidth = 1024;
constexpr int QkvTiles = 1856 / 16;
constexpr int RingValueTile = 32, RingTilesPerRow = VDim / RingValueTile;
struct Args {
    FastllmNaiveDSABatch batch;
    const BF *input;
    const void *qkvWeight, *outWeight;
    const float *qkvScales, *outScales, *pos, *sink, *gamma;
    BF *query, *attn, *projection, *hidden, *normed;
    const float *routerWeight;
    float *probabilities;
    uint8_t *packed;
    float *scales, *scores, *partials;
    CustomArRankData *peers;
    CustomArRankSignals signals;
    TaggedPeerView transport;
    bool stageWeights;
    const BF *iqWeight, *ikWeight, *iwWeight;
    const float *indexNorm, *indexBias;
    BF *indexRaw;
    uint8_t *iqBytes;
    float *iqScale;
    unsigned *indexScores;
    unsigned long long *lists;
    int *selected;
    int rows, rank, stride;
    float theta, valueScale, eps;
};

// A staged QKV warp reads the same K32 group from eight verification rows.
// Keep the counts compact for short batches and put those rows next to each other.
template <bool GroupMajor> __device__ void Pack(const BF *input, int width, const Args &a) {
    const int lane = threadIdx.x % 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.rows * width / 8; i += gridDim.x * blockDim.x) {
        uint4 raw = reinterpret_cast<const uint4 *>(input)[i];
        auto *v = reinterpret_cast<BF *>(&raw);
        float maximum = 1.e-4f;
#pragma unroll
        for (int d = 0; d < 8; ++d)
            maximum = fmaxf(maximum, fabsf(float(v[d])));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1, 4));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2, 4));
        const float scale = __uint_as_float(fastllm_mxfp8::ScaleExponent(maximum) << 23);
        const int srcGroup = i / 4;
        const int dstGroup = GroupMajor ? (srcGroup % (width / 32)) * a.rows + i / (width / 8) : srcGroup;
        if (!lane)
            a.scales[dstGroup] = scale;
        uint2 bytes;
        auto *out = reinterpret_cast<__nv_fp8x2_storage_t *>(&bytes);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            if constexpr (GroupMajor) {
                const float inverse = __frcp_rn(scale);
                out[d] = __nv_cvt_float2_to_fp8x2(make_float2(float(v[d * 2]) * inverse, float(v[d * 2 + 1]) * inverse),
                                                  __NV_SATFINITE, __NV_E4M3);
            } else {
                out[d] = __nv_cvt_float2_to_fp8x2(make_float2(float(v[d * 2]) / scale, float(v[d * 2 + 1]) / scale),
                                                  __NV_SATFINITE, __NV_E4M3);
            }
        }
        reinterpret_cast<uint2 *>(a.packed)[GroupMajor ? dstGroup * 4 + lane : i] = bytes;
    }
}

// One warp owns one K32 output block. Publish its rounded BF16 value and
// native FP8 representation together so the O projection can read it directly.
template <bool Ring = false> __device__ __forceinline__ void StoreOutput(const Args &a, int i, float x) {
    BF rounded = __float2bfloat16_rn(x);
    a.attn[i] = rounded;
    float maximum = fmaxf(1.e-4f, fabsf(float(rounded)));
    for (int d = 16; d; d /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
    const float scale = __uint_as_float(fastllm_mxfp8::ScaleExponent(maximum) << 23);
    const int group = Ring && a.transport.epochs ? (i % 1024 / 32) * a.rows + i / 1024 : i / 32;
    if (threadIdx.x % 32 == 0)
        a.scales[group] = scale;
    if constexpr (Ring)
        a.packed[group * 32 + i % 32] = __nv_fp8_e4m3(float(rounded) * __frcp_rn(scale)).__x;
    else
        a.packed[i] = __nv_fp8_e4m3(float(rounded) / scale).__x;
}
template <bool Front, bool Ring, bool Staged = false>
__device__ void Project(const Args &a, float (&part)[16][128], const uint8_t *stage = nullptr) {
    constexpr int Width = Front ? 4096 : 1024, Tiles = Front ? QkvTiles : 256;
    const int t = threadIdx.x, warp = t / 32, g = t % 32 / 4, lane = t % 4;
    for (int task = blockIdx.x; task < ((a.rows + 7) / 8) * Tiles; task += gridDim.x) {
        const int tile = task % Tiles, first = task / Tiles * 8, row = first + g;
        const int lo = Front ? fastllm_swa_mma::QkvColumn(tile, g) : tile * 16 + g;
        const int hi = Front ? fastllm_swa_mma::QkvColumn(tile, g + 8) : lo + 8;
        float acc[4]{};
#pragma unroll
        for (int step = 0; step < Width / 512; ++step) {
            const int group = warp + step * 16;
            const int k = group * 32 + lane * 8;
            fastllm_mxfp8_projection::WeightFragment w;
            if constexpr (Staged) {
                const int col = k ^ (g * 32);
                const float *ws = reinterpret_cast<const float *>(stage + 65536);
                w = {*reinterpret_cast<const uint2 *>(stage + g * 4096 + col),
                     *reinterpret_cast<const uint2 *>(stage + (g + 8) * 4096 + col), ws[g * 128 + group],
                     ws[(g + 8) * 128 + group]};
            } else {
                w = fastllm_mxfp8_projection::LoadWeights(Front ? a.qkvWeight : a.outWeight,
                                                          Front ? a.qkvScales : a.outScales, Width, lo, hi, k);
            }
            uint2 x{};
            float scale = 0;
            if (row < a.rows) {
                if constexpr (Staged) {
                    const int offset = group * a.rows + row;
                    x = *reinterpret_cast<const uint2 *>(a.packed + offset * 32 + lane * 8);
                    scale = a.scales[offset];
                } else {
                    x = *reinterpret_cast<const uint2 *>(a.packed + row * Width + k);
                    scale = a.scales[row * (Width / 32) + group];
                }
            }
            fastllm_mxfp8_projection::Accumulate(acc, w, x, __shfl_sync(0xffffffff, scale, lane * 8),
                                                 __shfl_sync(0xffffffff, scale, lane * 8 + 4));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            part[warp][(g + i / 2 * 8) * 8 + lane * 2 + i % 2] = acc[i];
        __syncthreads();
        if (t < 128) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w)
                sum += part[w][t];
            part[0][t] = CustomArNormRound(sum);
        }
        __syncthreads();
        if (t < 128 && first + t % 8 < a.rows) {
            const int r = first + t % 8, oc = t / 8;
            const int col = Front ? fastllm_swa_mma::QkvColumn(tile, oc) : tile * 16 + oc;
            float val = part[0][t];
            if constexpr (!Front)
                a.projection[r * 4096 + col] = __float2bfloat16_rn(val);
            else {
                auto desc = FastllmNaiveResolveDSARow(a.batch.rows[r]);
                const int live = *desc.liveKeys;
                if (tile < 36) {
                    const int d = tile % 4 * 8 + oc % 8;
                    const float other = part[0][t ^ 64];
                    float c, s;
                    if constexpr (Ring) {
                        auto angle = reinterpret_cast<const float2 *>(a.scores + 2)[r * 32 + d];
                        c = angle.x;
                        s = angle.y;
                    } else {
                        const float angle = a.pos[r] * powf(a.theta, -2.f * d / 64.f);
                        c = CustomArNormRound(cosf(angle));
                        s = CustomArNormRound(sinf(angle));
                    }
                    val = CustomArNormRound(val * c) + (oc < 8 ? -1.f : 1.f) * CustomArNormRound(other * s);
                }
                if (col < Heads * QDim)
                    a.query[r * Heads * QDim + col] = __float2bfloat16_rn(live > 0 ? val : 0.f);
                else if (live > 0 && live <= desc.capacity) {
                    const bool value = col >= 1728;
                    const int dst =
                        Ring ? 128 + desc.verifyOffset : FastllmNaivePhysicalRow(desc, live - 1, value);
                    FastllmNaiveKVWriteRow p{const_cast<void *>(value ? desc.value : desc.key), desc.fp8};
                    if (value)
                        p[dst * VDim + col - 1728] = __float2bfloat16_rn(val * a.valueScale);
                    else
                        p[dst * desc.keyStride + col - 1536] = __float2bfloat16_rn(val);
                }
            }
        }
        __syncthreads();
    }
}

template <bool Ring> __device__ int Token(const FastllmNaiveDSARow &r, int slot, int live) {
    if constexpr (Ring) {
        const int logical = max(0, live - 128) + slot, prefix = live - r.verifyOffset - 1;
        return logical >= prefix ? 128 + logical - prefix : logical % 128;
    }
    const int token = r.indices ? r.indices[slot] : slot;
    return token >= 0 && token < live ? token : -1;
}

__device__ int SelectedCount(const FastllmNaiveDSARow &r, int live) {
    return live > 0 ? (r.indices ? r.selectedCount : live) : 0;
}

// A warp computes sixteen selected keys against all eight GQA heads. Gather
// and decode each key once. The score and probability interfaces round to BF16.
__device__ void Scores(const Args &a) {
    const int lane = threadIdx.x % 32, g = lane / 4, quad = lane % 4;
    const int tiles = (a.stride + 15) / 16;
    for (int work = blockIdx.x * 16 + threadIdx.x / 32; work < a.rows * tiles; work += gridDim.x * 16) {
        const int row = work / tiles, first = work % tiles * 16;
        auto r = FastllmNaiveResolveDSARow(a.batch.rows[row]);
        const int live = max(0, min(r.capacity, *r.liveKeys)), count = SelectedCount(r, live);
        if (first >= count)
            continue;
        int low = first + g < count ? Token<false>(r, first + g, live) : -1;
        int high = first + 8 + g < count ? Token<false>(r, first + 8 + g, live) : -1;
        FastllmNaiveKV key(r.key, r.keyPages, r.pageLen, r.fp8, false);
        auto kl = key.Row(max(0, low), r.keyStride), kh = key.Row(max(0, high), r.keyStride);
        float acc[4]{};
#pragma unroll
        for (int k = 0; k < QDim; k += 32) {
            int d = k + quad * 8;
            uint4 x = *reinterpret_cast<const uint4 *>(a.query + (row * Heads + g) * QDim + d);
            uint4 l = low < 0 ? make_uint4(0, 0, 0, 0) : (kl + d).Load8();
            uint4 h = high < 0 ? make_uint4(0, 0, 0, 0) : (kh + d).Load8();
            fastllm_swa_mma::Step(acc, l, h, x);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int slot = first + g + j / 2 * 8;
            if (slot < count)
                a.scores[(row * Heads + quad * 2 + j % 2) * a.stride + slot] =
                    (j < 2 ? low : high) < 0 ? -INFINITY
                                             : CustomArNormRound(CustomArNormRound(acc[j]) * rsqrtf(192.f));
        }
    }
}

__device__ void ValueTiles(const Args &a, BF *values, float *probabilities) {
    constexpr int Tile = 64;
    const int parts = (a.stride + Tile - 1) / Tile, t = threadIdx.x;
    for (int task = blockIdx.x; task < a.rows * parts; task += gridDim.x) {
        int row = task / parts, p = task % parts, first = p * Tile;
        auto r = FastllmNaiveResolveDSARow(a.batch.rows[row]);
        int live = max(0, min(r.capacity, *r.liveKeys)), count = SelectedCount(r, live);
        FastllmNaiveKV v(r.value, r.valuePages, r.pageLen, r.fp8, false);
        for (int i = t; i < Tile * 16; i += Threads) {
            int slot = first + i / 16, col = i % 16 * 8;
            int k = slot < count ? Token<false>(r, slot, live) : -1;
            reinterpret_cast<uint4 *>(values)[i] =
                k < 0 ? make_uint4(0, 0, 0, 0) : (v.Row(k, 128) + col).Load8();
        }
        const int h = t / 64, slot = first + t % 64;
        probabilities[t] = slot < count ? a.scores[(row * 8 + h) * a.stride + slot] : 0.f;
        __syncthreads();
        const int head = t / 128, col = t % 128;
        float lo = 0.f, hi = 0.f;
#pragma unroll 8
        for (int i = 0; i < Tile; ++i) {
            float val = float(values[i * 128 + col]);
            lo = fmaf(probabilities[head * Tile + i], val, lo);
            hi = fmaf(probabilities[(head + 4) * Tile + i], val, hi);
        }
        a.partials[(task * Heads + head) * VDim + col] = lo;
        a.partials[(task * Heads + head + 4) * VDim + col] = hi;
        __syncthreads();
    }
}

#include "fastllm-naive-sm90-swa.cuh"

} // namespace hopper_verify
#include "fastllm-naive-sm90-indexer.cuh"
namespace hopper_verify {
// Four 128-thread groups share each CTA. Each group implements the same
// four-row dot and ordered FP32 tree as BatchRouterSigmoid4096Vector.
__device__ void RouteEight(const Args &a, float *scratch) {
    cooperative_groups::this_grid().sync();
    const int group = threadIdx.x / 128, t = threadIdx.x % 128;
    for (int block = blockIdx.x; block < 128; block += gridDim.x) {
        const int task = block * 4 + group, expert = task % 256, first = task / 256 * 4;
        float2 partial[4] = {};
        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            const int c = t * 2 + k * 256;
            const float2 w = *reinterpret_cast<const float2 *>(a.routerWeight + expert * 4096 + c);
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(
                    a.normed + (first + row) * 4096 + c));
                partial[row].x = fmaf(x.x, w.x, partial[row].x);
                partial[row].y = fmaf(x.y, w.y, partial[row].y);
            }
        }
        float *tmp = scratch + group * 32;
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            float sum = partial[row].x + partial[row].y;
            #pragma unroll
            for (int d = 1; d < 16; d *= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
            if (t % 16 == 0) tmp[row * 8 + t / 16] = sum;
        }
        __syncthreads();
        const int row = t / 32, lane = t % 32;
        float sum = lane < 8 ? tmp[row * 8 + lane] : 0.f;
        #pragma unroll
        for (int d = 1; d < 8; d *= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
        if (!lane) a.probabilities[(first + row) * 256 + expert] = 1.0 / (1.0 + expf(-(sum + 0.f)));
        __syncthreads();
    }
}

template <bool Ring, bool WithRouter>
__global__ __launch_bounds__(Threads, Ring ? 2 : 1) void Layer(
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const __grid_constant__
#else
    const
#endif
        Args a) {
    auto grid = cooperative_groups::this_grid();
    __shared__ float part[16][128];
    __shared__ float scratch[256], maximum, denominator;
    if constexpr (Ring)
        if (a.transport.epochs)
            BeginRingReduction(a);
    if constexpr (Ring)
        RingRotary(a);
    __shared__ __align__(16) BF values[Ring ? 128 * 32 : 64 * 128];
    extern __shared__ __align__(16) uint8_t staging[];
    const bool overlap = Ring && a.stageWeights && gridDim.x >= QkvTiles + a.rows * RingTilesPerRow;
    const bool frontStaged = Ring && a.stageWeights;
    if (frontStaged && blockIdx.x < QkvTiles)
        StageQkv(a, staging);
    if (frontStaged)
        Pack<true>(a.input, 4096, a);
    else
        Pack<false>(a.input, 4096, a);
    grid.sync();
    if (overlap && blockIdx.x >= QkvTiles)
        StageRingHistory(a, blockIdx.x - QkvTiles, reinterpret_cast<BF *>(staging), values);
    else if (frontStaged) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        Project<true, Ring, true>(a, part, staging);
    } else
        Project<true, Ring>(a, part);
    if constexpr (Ring) grid.sync();
    else {
        ProjectIndex(a, part);
        grid.sync();
        PrepareIndex(a, &part[0][0]);
        grid.sync();
        ScoreIndex(a);
        grid.sync();
        ExchangeIndex(a);
        grid.sync();
        // The attention score arena is dead until the sorted indices are ready.
        auto *pairs = reinterpret_cast<unsigned long long *>(a.scores);
        MergeIndexPairs<1>(a,a.lists,pairs);
        grid.sync();
        MergeIndexPairs<2>(a,pairs,a.lists);
        grid.sync();
        MergeIndexPairs<4>(a,a.lists,nullptr);
        grid.sync();
    }

    __shared__ float prob[Ring ? Heads * 128 : 512];
    if constexpr (Ring) {
        if (overlap) {
            if (blockIdx.x < QkvTiles)
                PrefetchRingOutput(a);
            else
                RingAttention<true>(a, values, prob, reinterpret_cast<BF *>(staging));
        } else
            RingAttention<false>(a, values, prob);
        grid.sync();
    } else {
        Scores(a);
        grid.sync();
        for (int task = blockIdx.x; task < a.rows * Heads; task += gridDim.x) {
            const auto r = a.batch.rows[task / Heads];
            const int count = SelectedCount(r, max(0, min(r.capacity, *r.liveKeys)));
            float *s = a.scores + task * a.stride;
            naive_dsa_decode::Normalize(s, s, a.sink, task % Heads, count, scratch, maximum, denominator,
                                        threadIdx.x);
            __syncthreads();
        }
        grid.sync();
        ValueTiles(a, values, prob);
        grid.sync();
        const int parts = (a.stride + 63) / 64;
        for (int i = blockIdx.x * Threads + threadIdx.x; i < a.rows * 1024; i += gridDim.x * Threads) {
            float sum = 0;
            for (int p = 0; p < parts; ++p)
                sum += a.partials[(i / 1024 * parts + p) * 1024 + i % 1024];
            StoreOutput(a, i, sum);
        }
        // After ValueTiles joins the grid, no CTA reads DSA scores.
        if (a.transport.epochs)
            BeginRingReduction(a);
        grid.sync();
    }
    if (a.transport.epochs) {
        ProjectAndReduceOutput<Ring>(a, part);
        grid.sync();
        if (blockIdx.x < a.rows) {
            int row = blockIdx.x, t = threadIdx.x;
            auto v = reinterpret_cast<const CustomArNormPacketType *>(a.normed)[row * 512 + t];
            CustomArNormPacket(v, a.hidden + row * 4096, a.gamma, a.normed + row * 4096, a.eps, scratch, t);
        }
        if constexpr (WithRouter) RouteEight(a, &part[0][0]);
        return;
    }
    Project<false, Ring>(a, part);
    // Only the row CTAs need a transport slot. A local grid join publishes
    // projection stores from all CTAs before the per-row inter-GPU handshake.
    __threadfence_system();
    grid.sync();
    if (blockIdx.x < a.rows) {
        const int row = blockIdx.x, t = threadIdx.x;
        CustomArBarrierStart<8>(a.signals, a.signals.signals[a.rank], a.rank);
        auto reduced = CustomArReducePacket<8>(*a.peers, row * 512 + t);
        CustomArNormPacket(reduced, a.hidden + row * 4096, a.gamma, a.normed + row * 4096, a.eps, scratch, t);
        CustomArBarrierFinal<8>(a.signals, a.signals.signals[a.rank], a.rank);
    }
    if constexpr (WithRouter) RouteEight(a, &part[0][0]);
}
} // namespace hopper_verify
