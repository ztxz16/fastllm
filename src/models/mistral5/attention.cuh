#pragma once

#include "kernels.cuh"

namespace fastllm::mistral5 {

// Round in groups of 128 like the FP8 DSA cache, storing the resulting values
// in BF16 for the native dot products. The final CTA handles shortcut routing.
__global__ void SparseCache(Work batch, Layer l) {
    const Work w = batch.row(blockIdx.z);
    if (blockIdx.x == 9) {
        if (l.routerBias) route(w, l.routerBias);
        return;
    }
    if (threadIdx.x >= 128) return;
    __shared__ float partial[4];
    int i = threadIdx.x, group = blockIdx.x;
    BF *p = w.projected + Queries + group * Index;
    float x = float(p[i]);
    if (group == 8) {
        float sum = warpSum(x);
        if (!(i & 31)) partial[i / 32] = sum;
        __syncthreads();
        x -= warpSum((i & 31) < 4 ? partial[i & 31] : 0.f) / Index;
        float var = warpSum(x * x);
        __syncthreads();
        if (!(i & 31)) partial[i / 32] = var;
        __syncthreads();
        var = warpSum((i & 31) < 4 ? partial[i & 31] : 0.f) / Index;
        x = rounded(x * rsqrtf(var + 1.e-6f) * float(l.indexKNorm[i]) + float(l.indexKBias[i]));
    }
    float m = warpMax(fabsf(x));
    __syncthreads();
    if (!(i & 31)) partial[i / 32] = m;
    __syncthreads();
    BF q = fp8(x, scale8(warpMax((i & 31) < 4 ? partial[i & 31] : 0.f)));
    int pos = *w.position + int(blockIdx.z);
    if (group == 8) {
        l.index[pos * Index + i] = q;
    } else if (group < 4) {
        BF *dest = l.kvRow(pos);
        dest[group * Index + i] = l.draft ? BF(x) : q;
    } else {
        p[i] = q;
    }
}

// Radix selection compares unsigned keys. A common positive scale cancels.
__device__ inline unsigned scoreKey(float score) {
    unsigned bits = __float_as_uint(score);
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

__global__ void IndexScores(Work batch, const BF *cache, int first) {
    int token = first + blockIdx.z;
    const Work w = batch.row(token);
    int r = rowId(), pos = *w.position + token;
    if (pos < Top || r > pos) return;
    int lane = threadIdx.x & 31;
    const BF *p = w.projected + QKV;
    // A captured long-context graph must not launch one warp per *reserved*
    // position when only a small portion of the context is live.
    for (; r <= pos; r += gridDim.x * (blockDim.x / 32)) {
        const BF *k = cache + r * Index;
        float total = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float z = 0;
            #pragma unroll
            for (int i = lane; i < Index; i += 32) z += float(p[h * Index + i]) * float(k[i]);
            total += fmaxf(0.f, warpSum(z)) * float(p[5 * Index + h]);
        }
        if (!lane) w.scores[r] = scoreKey(total);
    }
}

// Keep the exact four-term scalar FMA chain and the reference warp tree.
// A subwarp evaluates one key for adjacent queries. Fold the high
// lane bits in registers, then reduce the low bits with shuffles in
// exactly the same order as IndexScores. Tail keys read the final live
// row so every lane of a participating warp reaches the same shuffles.
template <int Tokens, int Pitch = GDP, bool Packed = false>
__global__ void TiledIndex(Work batch, const BF *cache, int first, int count) {
    constexpr int Lanes = 8, Width = 32 / Lanes;
    static_assert(Index == 128);
    int token = blockIdx.x * Tokens;
    int last = min(Tokens, count - token);
    int pos = *batch.position + first + token;
    int key = (blockIdx.y * blockDim.x + threadIdx.x) / Lanes;
    if (pos + last <= Top || (key & ~(Width - 1)) >= pos + last) return;
    int lane = threadIdx.x & (Lanes - 1);
    float q[Tokens][4][Width][4], weight[Tokens][4];
#pragma unroll
    for (int t = 0; t < Tokens; t++) {
        auto p = batch.projected + (first + token + min(t, last - 1)) * Pitch + (Pitch == GDP ? QKV : 0);
#pragma unroll
        for (int h = 0; h < 4; h++) {
#pragma unroll
            for (int u = 0; u < Width; u++) {
#pragma unroll
                for (int i = 0; i < 4; i++) q[t][h][u][i] = float(p[h * Index + i * 32 + lane + u * Lanes]);
            }
            weight[t][h] = float(p[5 * Index + h]);
        }
    }
    for (; (key & ~(Width - 1)) < pos + last; key += gridDim.y * blockDim.x / Lanes) {
        float k[Width][4];
        const BF *src = cache + min(key, pos + last - 1) * Index;
        if constexpr (Packed) {
#pragma unroll
            for (int u = 0; u < Width; u += 2) {
                Vec8 v = *reinterpret_cast<const Vec8 *>(src + lane * Width * 4 + u * 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) k[u + i / 4][i % 4] = float(v.a[i]);
            }
        } else {
#pragma unroll
            for (int u = 0; u < Width; u++) {
#pragma unroll
                for (int i = 0; i < 4; i++) k[u][i] = float(src[i * 32 + lane + u * Lanes]);
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; t++) {
            float total = 0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float sum[Width] = {};
#pragma unroll
                for (int u = 0; u < Width; u++) {
#pragma unroll
                    for (int i = 0; i < 4; i++) sum[u] = fmaf(q[t][h][u][i], k[u][i], sum[u]);
                }
#pragma unroll
                for (int d = Width / 2; d; d /= 2) {
#pragma unroll
                    for (int u = 0; u < d; u++) sum[u] += sum[u + d];
                }
                float value = sum[0];
#pragma unroll
                for (int d = Lanes / 2; d; d /= 2) value += __shfl_xor_sync(0xffffffff, value, d, Lanes);
                total = fmaf(fmaxf(0.f, value), weight[t][h], total);
            }
            if (!lane && t < last && pos + t >= Top && key <= pos + t)
                batch.scores[(token + t) * batch.capacity + key] = scoreKey(total);
        }
    }
}
constexpr int ParallelSelectionMin = 16384;
// Parallel radix passes for decode and long prefill tiles reuse idle
// attention scratch. Each pass writes a
// disjoint block histogram, then one CTA identifies the next cutoff byte.
constexpr int RadixBlocks = 64, RangeKeys = 1024, MaxRanges = 1024;
struct Selection {
    unsigned prefix, needed;
    union {
        int hist[RadixBlocks][256];
        uint2 ranges[MaxRanges];
    };
};
static_assert(sizeof(Selection) <= AttnHeads * Splits * (Head + 2) * sizeof(float));

__global__ void CountDigits(Work w, int shift, int first) {
    int row = first + blockIdx.y;
    int n = *w.position + row + 1;
    if (n <= Top) return;
    auto &work = reinterpret_cast<Selection *>(w.parts)[blockIdx.y];
    unsigned mask = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
    unsigned prefix = shift == 24 ? 0 : work.prefix;
    __shared__ int hist[256];
    int id = threadIdx.x;
    hist[id] = 0;
    __syncthreads();
    int lane = id & 31;
    for (int k = blockIdx.x * 256 + id; k - lane < n; k += RadixBlocks * 256) {
        unsigned key = k < n ? w.scores[blockIdx.y * w.capacity + k] : 0;
        int digit = k < n && (key & mask) == prefix ? int((key >> shift) & 255) : -1;
#if __CUDA_ARCH__ >= 700
        unsigned m = __match_any_sync(0xffffffff, digit);
        if (digit >= 0 && lane == __ffs(m) - 1) atomicAdd(hist + digit, __popc(m));
#else
        if (digit >= 0) atomicAdd(hist + digit, 1);
#endif
    }
    __syncthreads();
    work.hist[blockIdx.x][id] = hist[id];
}

__global__ void ChooseDigit(Work w, int shift, int first) {
    if (*w.position + first + blockIdx.y + 1 <= Top) return;
    auto &work = reinterpret_cast<Selection *>(w.parts)[blockIdx.y];
    int id = threadIdx.x, lane = id & 31, warp = id / 32;
    int target = shift == 24 ? Top : work.needed;
    unsigned prefix = shift == 24 ? 0u : work.prefix;
    __shared__ int sums[8];
    int count = 0;
#pragma unroll 8
    for (int i = 0; i < RadixBlocks; ++i) count += work.hist[i][id];
    int r = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int other = __shfl_down_sync(0xffffffff, r, d);
        if (lane + d < 32) r += other;
    }
    if (!lane) sums[warp] = r;
    __syncthreads();
    for (int i = warp + 1; i < 8; ++i) r += sums[i];
    if (r >= target && r - count < target) {
        work.prefix = prefix | unsigned(id) << shift;
        work.needed = target - (r - count);
    }
}

// One warp processes a contiguous range, first counting the two kinds
// of winners and then emitting in stable order, including ties.
template <bool Emit>
__global__ void ScanWinners(Work w, int first) {
    int row = first + blockIdx.y;
    int n = *w.position + row + 1;
    if (n <= Top) return;
    auto &work = reinterpret_cast<Selection *>(w.parts)[blockIdx.y];
    int lane = threadIdx.x & 31;
    unsigned prefix = work.prefix;
    int needed = work.needed;
    int range = rowId();
    int start = range * RangeKeys;
    if (start >= n) return;
    uint2 offsets{};
    if constexpr (Emit) offsets = work.ranges[range];
    unsigned lower = (1u << lane) - 1;
#pragma unroll 4
    for (int i = start; i < min(n, start + RangeKeys); i += 32) {
        int j = i + lane;
        unsigned key = j < n ? w.scores[blockIdx.y * w.capacity + j] : 0;
        bool gt = key > prefix;
        bool eq = j < n && key == prefix;
        unsigned higher = __ballot_sync(0xffffffff, gt);
        unsigned equal = __ballot_sync(0xffffffff, eq);
        if constexpr (Emit) {
            int skip = offsets.y + __popc(equal & lower);
            if (gt || (eq && skip < needed))
                w.indices[row * Top + offsets.x + __popc(higher & lower) + min(needed, skip)] = j;
        }
        offsets.x += __popc(higher);
        offsets.y += __popc(equal);
    }
    if (!Emit && !lane) work.ranges[range] = offsets;
}

__device__ inline uint2 prefixScan(uint2 a) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned x = __shfl_up_sync(0xffffffff, a.x, d);
        unsigned y = __shfl_up_sync(0xffffffff, a.y, d);
        if (lane >= d) {
            a.x += x;
            a.y += y;
        }
    }
    return a;
}

__global__ void ScanRanges(Work w, int first) {
    if (*w.position + first + blockIdx.y + 1 <= Top) return;
    auto &work = reinterpret_cast<Selection *>(w.parts)[blockIdx.y];
    int id = threadIdx.x, lane = id & 31, warp = id / 32;
    int ranges = (*w.position + first + blockIdx.y) / RangeKeys + 1;
    uint2 x = id < ranges ? work.ranges[id] : uint2{};
    uint2 sum = prefixScan(x);
    __shared__ uint2 offset[32];
    if (lane == 31) offset[warp] = sum;
    __syncthreads();
    if (!warp) {
        uint2 a = lane ? offset[lane - 1] : uint2{};
        __syncwarp();
        offset[lane] = prefixScan(a);
    }
    __syncthreads();
    if (id < ranges) work.ranges[id] = make_uint2(offset[warp].x + sum.x - x.x, offset[warp].y + sum.y - x.y);
}

inline void selectTiles(Work w, int bound, cudaStream_t s, int first = 0, int rows = 1) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        CountDigits<<<dim3(RadixBlocks, rows), 256, 0, s>>>(w, shift, first);
        ChooseDigit<<<dim3(1, rows), 256, 0, s>>>(w, shift, first);
    }
    int blocks = (bound + 8 * RangeKeys - 1) / (8 * RangeKeys);
    ScanWinners<false><<<dim3(blocks, rows), 256, 0, s>>>(w, first);
    ScanRanges<<<dim3(1, rows), MaxRanges, 0, s>>>(w, first);
    ScanWinners<true><<<dim3(blocks, rows), 256, 0, s>>>(w, first);
}

// One radix selection per token, shared by all 16 heads. Resolve ties by
// increasing position and emit the selected rows in deterministic causal order.
__global__ void SelectPositions(Work batch, int first = 0) {
    int token = first + blockIdx.z;
    int n = *batch.position + token + 1;
    if (n <= Top) return;
    __shared__ int hist[256], ends[8], ties[8], remaining;
    __shared__ unsigned prefix;
    const unsigned *scores = batch.scores + (token % ProjectionRows) * batch.capacity;
    int id = threadIdx.x, lane = id & 31, warp = id >> 5;
    if (!id) {
        prefix = 0;
        remaining = Top;
    }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[id] = 0;
        __syncthreads();
        for (int j = id; j < n; j += 256) {
            unsigned key = scores[j];
            if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1);
        }
        __syncthreads();
        int x = hist[id], accum = x;
        for (int d = 1; d < 32; d *= 2) {
            int y = __shfl_down_sync(0xffffffff, accum, d);
            if (lane + d < 32) accum += y;
        }
        if (!lane) ends[warp] = accum;
        __syncthreads();
        for (int j = warp + 1; j < 8; ++j) accum += ends[j];
        int rank = remaining;
        __syncthreads();
        if (accum >= rank && accum - x < rank) {
            prefix |= unsigned(id) << shift;
            remaining = rank - (accum - x);
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    // Count strictly greater scores and cutoff ties together. All threads
    // advance the same two counters locally, avoiding a shared counter update.
    int count = 0, needed = remaining;
    for (int start = 0; start < n && count < Top; start += 256) {
        int j = start + id;
        unsigned key = j < n ? scores[j] : 0;
        bool equal = j < n && key == prefix;
        bool greater = j < n && key > prefix;
        unsigned eq = __ballot_sync(0xffffffff, equal);
        unsigned gt = __ballot_sync(0xffffffff, greater);
        if (!lane) {
            ties[warp] = __popc(eq);
            ends[warp] = __popc(gt);
        }
        __syncthreads();
        unsigned lower = (1u << lane) - 1;
        int beforeEq = __popc(eq & lower), beforeGt = __popc(gt & lower);
        int totalEq = 0, totalGt = 0;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int a = ties[t], b = ends[t];
            totalEq += a;
            totalGt += b;
            if (t < warp) {
                beforeEq += a;
                beforeGt += b;
            }
        }
        if (greater || (equal && beforeEq < needed))
            batch.indices[token * Top + count + beforeGt + min(needed, beforeEq)] = j;
        count += totalGt + min(needed, totalEq);
        needed = max(0, needed - totalEq);
        __syncthreads();
    }
}

// Resolve cold rows once per query for all 16 heads. The full index stays
// on device, so a long-context step reads at most Top rows from host memory.
constexpr int StageRows = 8;
__global__ void StageContiguous(BF *dst, const BF *src, const int *position, int count, int hot) {
    int n = *position + count - hot;
    for (int row = blockIdx.x; row < n; row += gridDim.x) {
        int i = row * (2 * Head / 8) + threadIdx.x;
        reinterpret_cast<Vec8 *>(dst)[i] = reinterpret_cast<const Vec8 *>(src)[i];
    }
}

// Keep only entries that cannot be overwritten even if every ID
// in the next tile is new. One warp claims each miss. The following
// kernel resolves the IDs after all copies finish, so no warp spins.
// The table and its monotonic counter live for one attention call.
__global__ void StageSelected(Work w, Layer l, int first, int count, int slots, int *table) {
    int lane = threadIdx.x & 31;
    int cutoff = table[0];
    for (int i = rowId(); i < count * Top; i += gridDim.x * (blockDim.x / 32)) {
        int slot = -1;
        int pos = w.indices[first * Top + i];
        if (pos < l.hot) continue;
        if (!lane) {
            int *entry = table + 2 + pos - l.hot;
            int old = atomicAdd(entry, 0);
            if (old >= 0 && old <= cutoff && atomicCAS(entry, old, -1) == old) {
                int next = atomicAdd(table + 1, 1) + 1;
                atomicExch(entry, next);
                slot = next % slots;
            }
        }
        slot = __shfl_sync(0xffffffff, slot, 0);
        if (slot >= 0) {
            auto src = reinterpret_cast<const Vec8 *>(l.kvRow(pos));
            auto dst = reinterpret_cast<Vec8 *>(w.stage + size_t(slot) * 2 * Head);
#pragma unroll
            for (int j = lane; j < 2 * Head / 8; j += 32) dst[j] = src[j];
        }
    }
}

__global__ void ResolveSelected(int *ids, int count, int hot, int slots, int *table) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) table[0] = max(0, table[1] + ProjectionRows * Top - slots);
    if (i < count * Top && ids[i] >= hot) ids[i] = hot + table[2 + ids[i] - hot] % slots;
}

// During verification several adjacent queries often select the same key.
// Reuse the dead score buffer as a position -> staging row map. All readers
// run in the next kernel, so the winning block need not signal completion.
__global__ void GatherCold(Work batch, Layer l, int first, unsigned *staged) {
    int row = blockIdx.x, token = first + blockIdx.z;
    int n = *batch.position + token + 1;
    if (row >= n) return;
    int pos = n <= Top ? row : batch.indices[token * Top + row];
    if (pos < l.hot) return;
    int slot = blockIdx.z * Top + row;
    if (staged) {
        __shared__ unsigned old;
        if (!threadIdx.x) old = atomicCAS(staged + pos, 0u, unsigned(slot + 1));
        __syncthreads();
        if (old) return;
    }
    const BF *src = l.cold + (pos - l.hot) * 2 * Head;
    BF *dst = batch.stage + slot * 2 * Head;
    reinterpret_cast<Vec8 *>(dst)[threadIdx.x] = reinterpret_cast<const Vec8 *>(src)[threadIdx.x];
}

__device__ inline const BF *attentionRow(const Work &w, const Layer &l, int n, int j,
                                         const unsigned *staged = nullptr) {
    int pos = n <= Top ? j : w.indices[j];
    if (pos < l.hot || l.cold == w.stage) return l.kvRow(pos);
    unsigned slot = staged ? staged[pos] - 1 : blockIdx.z * Top + j;
    return w.stage + slot * 2 * Head;
}

// A block owns several heads on one query. Keep Q in
// registers and reuse each fetched K and V across the heads. Splitting
// only the heads preserves the scalar reduction and summation order.
template <int HeadsPerWarp>
__global__ void SharedAttention(Work batch, Layer l, int first) {
    constexpr int H = HeadsPerWarp;
    int token = first + blockIdx.z, start = blockIdx.x * Tile;
    Work w = batch.row(token);
    int n = *w.position + token + 1, len = min(n - start, Tile);
    if (len <= 0) return;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int head = blockIdx.y * H;
    __shared__ const BF *rows[Tile];
    __shared__ float scores[H][Tile];
    if (threadIdx.x < len) rows[threadIdx.x] = attentionRow(w, l, n, start + threadIdx.x);
    Vec8 q[H];
#pragma unroll
    for (int h = 0; h < H; ++h) q[h] = reinterpret_cast<const Vec8 *>(w.projected + (head + h) * Head)[lane];
    __syncthreads();
    for (int i = warp; i < len; i += 8) {
        Vec8 k = reinterpret_cast<const Vec8 *>(rows[i])[lane];
        float a[H] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int h = 0; h < H; ++h) a[h] = fmaf(float(k.a[j]), float(q[h].a[j]), a[h]);
        }
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float x = warpSum(a[h]);
            if (!lane) scores[h][i] = x * (1.f / 16.f);
        }
    }
    __syncthreads();
    if (warp < H) {
        float x = lane < len ? scores[warp][lane] : -CUDART_INF_F;
        float y = lane + 32 < len ? scores[warp][lane + 32] : -CUDART_INF_F;
        float m = warpMax(fmaxf(x, y));
        scores[warp][lane] = expf(x - m);
        scores[warp][lane + 32] = expf(y - m);
        if (!lane) w.parts[((head + warp) * Splits + blockIdx.x) * (Head + 2) + Head] = m;
    }
    __syncthreads();
    float v[H] = {};
#pragma unroll 8
    for (int i = 0; i < len; ++i) {
        float x = float(rows[i][Head + threadIdx.x]);
#pragma unroll
        for (int h = 0; h < H; ++h) v[h] = fmaf(scores[h][i], x, v[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h) w.parts[((head + h) * Splits + blockIdx.x) * (Head + 2) + threadIdx.x] = v[h];
    if (!warp && lane < H) {
        float total = 0;
        for (int i = 0; i < len; ++i) total += scores[lane][i];
        w.parts[((head + lane) * Splits + blockIdx.x) * (Head + 2) + Head + 1] = total;
    }
}

__global__ void AttentionTiles(Work batch, Layer l, int first, const unsigned *staged) {
    int token = first + blockIdx.z;
    const Work w = batch.row(token);
    int h = blockIdx.y, start = blockIdx.x * Tile, n = *w.position + token + 1;
    int len = min(n - start, Tile);
    if (len <= 0) return;
    __shared__ float scores[Tile];
    __shared__ const BF *rows[Tile];
    int t = threadIdx.x;
    if (t < len) rows[t] = attentionRow(w, l, n, start + t, staged);
    __syncthreads();
    for (int j = t >> 5; j < len; j += 8) {
        float v = dot<Head>(w.projected + h * Head, rows[j]);
        if (!(t & 31)) scores[j] = v * (1.f / 16.f);
    }
    __syncthreads();
    int lane = t & 31;
    float m = lane < len ? scores[lane] : -CUDART_INF_F;
    if (lane + 32 < len) m = fmaxf(m, scores[lane + 32]);
    m = warpMax(m);
    __syncthreads();
    if (t < len) scores[t] = expf(scores[t] - m);
    __syncthreads();
    float v = 0, total = 0;
    #pragma unroll 8
    for (int j = 0; j < len; ++j) {
        total += scores[j];
        v += scores[j] * float(rows[j][Head + t]);
    }
    float *dest = w.parts + (h * Splits + blockIdx.x) * (Head + 2);
    dest[t] = v;
    if (t == 0) {
        dest[Head] = m;
        dest[Head + 1] = total;
    }
}

// One CTA owns all query heads of a 64-position tile. Reuse each K and
// V vector across the 16 heads. QK uses the BF16 cache with FP32 MMA
// accumulation. Split each FP32 softmax weight into two BF16 terms
// for the V projection. Accumulate both terms and the denominator in FP32.
__global__ void PrefillAttention(Work batch, Layer l, int first) {
#if __CUDA_ARCH__ >= 800
    static_assert(AttnHeads == 16 && Tile == 64 && Head == 256);
    int token = first + blockIdx.z, start = blockIdx.x * Tile;
    int n = *batch.position + token + 1, len = min(n - start, Tile);
    if (len <= 0) return;
    const Work w = batch.row(token);
    __shared__ float scores[AttnHeads][Tile + 4];
    __shared__ BF values[Tile][Head + 8];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, r = lane / 4, sub = lane % 4;
    const BF *kv[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = min(warp * 16 + 8 * i + r, len - 1) + start;
        kv[i] = attentionRow(w, l, n, j);
    }
    float acc[2][4] = {};
    #pragma unroll
    for (int k = sub * 8; k < Head; k += 32) {
        uint4 q0 = *reinterpret_cast<const uint4 *>(w.projected + r * Head + k);
        uint4 q1 = *reinterpret_cast<const uint4 *>(w.projected + (r + 8) * Head + k);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 x = *reinterpret_cast<const uint4 *>(kv[i] + k);
            *reinterpret_cast<uint4 *>(values[warp * 16 + i * 8 + r] + k) =
                *reinterpret_cast<const uint4 *>(kv[i] + Head + k);
            mma16x8(acc[i], make_uint2(q0.x, q0.y), make_uint2(q1.x, q1.y), x.x, x.y);
            mma16x8(acc[i], make_uint2(q0.z, q0.w), make_uint2(q1.z, q1.w), x.z, x.w);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = warp * 16 + i * 8 + sub * 2 + j % 2;
            scores[r + (j / 2) * 8][col] = col < len ? acc[i][j] * (1.f / 16.f) : -CUDART_INF_F;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int h = warp; h < AttnHeads; h += 4) {
        float a = scores[h][lane], b = scores[h][lane + 32];
        float m = warpMax(fmaxf(a, b));
        float p = __expf(a - m), q = __expf(b - m);
        scores[h][lane] = p;
        scores[h][lane + 32] = q;
        float z = warpSum(p + q);
        if (!lane) {
            float *dst = w.parts + (h * Splits + blockIdx.x) * (Head + 2);
            dst[Head] = m;
            dst[Head + 1] = z;
        }
    }
    __syncthreads();
    // Each warp owns 64 output channels for all 16 heads.
    float sum[8][4] = {};
    #pragma unroll
    for (int j = 0; j < Tile; j += 16) {
        uint2 a[2], b[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float *src = scores[r + (i & 1) * 8] + j + sub * 2 + (i / 2) * 8;
            float x = src[0], y = src[1];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                __nv_bfloat162_raw v = __floats2bfloat162_rn(x, y);
                auto &dst = i & 1 ? b[t] : a[t];
                (i < 2 ? dst.x : dst.y) = unsigned(v.x) | (unsigned(v.y) << 16);
                x -= float(__ushort_as_bfloat16(v.x));
                y -= float(__ushort_as_bfloat16(v.y));
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            unsigned ptr = __cvta_generic_to_shared(values[j + lane % 16] +
                                                   warp * 64 + i * 8 + (lane / 16) * 8);
            uint4 v;
            asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(ptr) : "memory");
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                mma16x8(sum[i], a[t], b[t], v.x, v.y);
                mma16x8(sum[i + 1], a[t], b[t], v.z, v.w);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float *dst = w.parts + ((r + h * 8) * Splits + blockIdx.x) * (Head + 2);
            *reinterpret_cast<float2 *>(dst + warp * 64 + i * 8 + sub * 2) =
                make_float2(sum[i][h * 2], sum[i][h * 2 + 1]);
        }
    }
#endif
}

// One warp scores eight index keys against four queries of each of
// four consecutive tokens. Share K reads and skip all fully masked tiles.
__global__ void PrefillIndex(Work batch, const BF *cache, int first, int count) {
#if __CUDA_ARCH__ >= 800
    static_assert(Index == 128);
    int token = first + blockIdx.y * 4;
    int pos = *batch.position + token;
    int key = rowId() * 8;
    int last = min(3, first + count - 1 - token);
    if (pos + last < Top || key > pos + last) return;
    int lane = threadIdx.x % 32, r = lane / 4, sub = lane % 4;
    const BF *q = batch.projected + (token + min(r / 4, last)) * GDP + QKV;
    const BF *q1 = batch.projected + (token + min(r / 4 + 2, last)) * GDP + QKV;
    for (; key <= pos + last; key += gridDim.x * 32) {
        const BF *k = cache + min(key + r, pos + last) * Index;
        float a[4] = {};
        #pragma unroll
        for (int i = sub * 8; i < Index; i += 32) {
            uint4 x = *reinterpret_cast<const uint4 *>(q + (r % 4) * Index + i);
            uint4 y = *reinterpret_cast<const uint4 *>(q1 + (r % 4) * Index + i);
            uint4 z = *reinterpret_cast<const uint4 *>(k + i);
            mma16x8(a, make_uint2(x.x, x.y), make_uint2(y.x, y.y), z.x, z.y);
            mma16x8(a, make_uint2(x.z, x.w), make_uint2(y.z, y.w), z.z, z.w);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = fmaxf(0.f, a[i]) * float((i < 2 ? q : q1)[5 * Index + r % 4]);
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            int t = r / 4 + (i / 2) * 2, id = key + sub * 2 + i % 2;
            if (r % 4 == 0 && t <= last && pos + t >= Top && id <= pos + t)
                batch.row(token + t).scores[id] = scoreKey(v);
        }
    }
#endif
}

__global__ void AttentionMerge(Work batch, int first) {
    int token = first + blockIdx.z;
    const Work w = batch.row(token);
    int h = blockIdx.x, t = threadIdx.x;
    int n = min((*w.position + token) / Tile + 1, Splits);
    const float *p = w.parts + h * Splits * (Head + 2);
    int lane = t & 31;
    float m = warpMax(lane < n ? p[lane * (Head + 2) + Head] : -CUDART_INF_F);
    float sum = 0.f, total = 0.f;
    for (int j = 0; j < n; ++j, p += Head + 2) {
        float f = expf(p[Head] - m);
        sum += f * p[t];
        total += f * p[Head + 1];
    }
    w.mix[h * Head + t] = activation8(rounded(sum / total));
}

} // namespace fastllm::mistral5
