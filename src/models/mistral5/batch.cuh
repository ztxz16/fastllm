#pragma once

#include "dot.cuh"
#include "selection.cuh"
#include <type_traits>

namespace fastllm::mistral5 {

__global__ void SaveToken(int *position, int *tokens, const int *choice, bool advance = false) {
    if (advance) ++*position;
    tokens[*position] = *choice;
}

template<int N, int Dim, bool Activate = false>
__device__ inline void denseDot(const BF *matrix, const unsigned char *packed, int row, int rows,
                                const BF *input, int stride, BF *out, int pitch) {
    if (packed)
        dotRows<N, Dim, Activate, true>(nullptr, input, stride, out + row, pitch, packed, row, rows);
    else
        dotRows<N, Dim, Activate>(matrix + row * Dim, input, stride, out + row, pitch);
}

constexpr int PairedBatch = 8;

// Four rows per warp amortize activation loads on larger batches.
template<int N>
inline constexpr int ProjectionTile = N >= 12 ? 4 : 2;

enum class RowLoad { Auto, Stream, Cached, Packed };

// Adjacent output rows share the BF16 input load and conversion. Keep
// the original eight FMAs per lane, including raw blocks of the packed GDP.
template<int N, int Dim, int Pitch, bool Activate = false, bool GDPWeight = false, int Rows = 2,
         RowLoad Load = RowLoad::Auto, class T>
__device__ __forceinline__ void pairedRows(const BF *matrix, const unsigned char *packed, int row, int rows,
                                          const BF *input, T *out, int stride,
                                          PackedRows head = {}, int skip = 0) {
    float sum[Rows][N] = {};
    int lane = threadIdx.x & 31;
    // Eight consecutive rows share the scale tile. Each K step
    // advances two 128-column tiles of 512 bytes each.
    const unsigned char *scales = nullptr;
    if constexpr (Load == RowLoad::Packed) {
        static_assert(Rows == 8 && Dim % 256 == 0);
        scales = packed + rows * Dim + scaleIndex(row, lane * 8, Dim);
    }
    PackedRows::Row meta[Rows];
    if constexpr (GDPWeight) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) meta[r] = head.rows[row + r];
    }
    #pragma unroll 1
    for (int i = lane * 8; i < Dim; i += 256) {
        float weight[Rows][8];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (GDPWeight) {
                unpackBlock(head, meta[r], i / 256, lane, weight[r]);
                if constexpr (N >= 25) {
                    // Cover the three 128-byte lines with aligned requests.
                    // Fold the fourth group onto the middle line so even
                    // the last prefetch stays inside this 384-byte plane.
                    int next = min(PackedRows::Blocks - 1, i / 256 + 2);
                    int slot = lane < 24 ? lane : lane - 16;
                    auto *ptr = head.data + meta[r].start(next) + 4 * slot;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
                }
            } else if constexpr (Load == RowLoad::Stream || Load == RowLoad::Cached) {
                auto p = reinterpret_cast<const uint4 *>(matrix + (row + r) * Dim + i);
                uint4 q = Load == RowLoad::Cached ? *p : __ldcs(p);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 v = bfPair(reinterpret_cast<const unsigned *>(&q)[j]);
                    weight[r][2 * j] = v.x;
                    weight[r][2 * j + 1] = v.y;
                }
            } else if constexpr (Load == RowLoad::Packed) {
                uint2 q = *reinterpret_cast<const uint2 *>(packed + (row + r) * Dim + i);
                expandRowWeight(q, scales[(i / 256) * 1024 + r * 16], weight[r]);
            } else if (packed)
                rowWeight<Dim, true>(nullptr, packed, row + r, rows, i, weight[r]);
            else
                rowWeight<Dim, false>(matrix + (row + r) * Dim, nullptr, 0, 0, i, weight[r]);
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            Vec8 x = *reinterpret_cast<const Vec8 *>(input + t * Pitch + i);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = float(x.a[j]);
                if constexpr (Rows >= 4) {
                    unsigned u = reinterpret_cast<const unsigned *>(&x)[j / 2];
                    v = __uint_as_float(j % 2 ? u & 0xffff0000u : u << 16);
                }
                #pragma unroll
                for (int r = 0; r < Rows; ++r) sum[r][t] = fmaf(weight[r][j], v, sum[r][t]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; r += 2) {
        float a = scatterSum(sum[r]), b = scatterSum(sum[r + 1]);
        constexpr int step = N > 16 ? 1 : 2;
        if (lane % step == 0 && lane / step < N && lane / step >= skip) {
            if constexpr (std::is_same_v<T, float>) {
                *reinterpret_cast<float2 *>(out + r + stride * (lane / step)) = make_float2(a, b);
            } else {
                BF x = Activate ? clampRelu2(a) : BF(a), y = Activate ? clampRelu2(b) : BF(b);
                *reinterpret_cast<__nv_bfloat162 *>(out + r + stride * (lane / step)) = __nv_bfloat162(x, y);
            }
        }
    }
}

// Two warps cover 16 neighboring outputs. Cycle through request tiles
// before moving on to the next 16 rows so the weights are still hot.
template<int Tiles>
__device__ __forceinline__ int wideRow(int id) { return (id % 2 + id / (2 * Tiles) * 2) * 8; }

template<int Tiles, int N, bool Full = false>
__global__ __launch_bounds__(128) void WideProject(Work w, Layer l, int n) {
    constexpr int Rows = 8;
    static_assert(GDP % (4 * Rows) == 0 && Experts % (4 * Rows) == 0 && Latent % (4 * Rows) == 0);
    int id = rowId();
    int row = wideRow<Tiles>(id);
    int token = id / 2 % Tiles * N;
    // Slide a short last tile back inside the input allocation. Skip its
    // overlapping stores, leaving one writer for every (token, row).
    int skip = Full ? 0 : max(0, token + N - n);
    token -= skip;
    // Four complete request tiles reuse each BF16 line soon enough for L1.
    constexpr auto load = Full && Tiles == 4 ? RowLoad::Cached : RowLoad::Stream;
    if (row < GDP)
        return pairedRows<N, Hidden, Hidden, false, false, Rows, load>(l.project, nullptr, row, GDP,
            w.input + token * Hidden, w.projected + token * GDP + row, GDP, {}, skip);
    row -= GDP;
    const BF *x = w.shortcut + token * 2 * Hidden;
    if (row < Experts)
        pairedRows<N, Hidden, 2 * Hidden, false, false, Rows>(l.gateDown, nullptr, row, Experts + Latent,
            x, w.router + token * Experts + row, Experts, {}, skip);
    else
        pairedRows<N, Hidden, 2 * Hidden, false, false, Rows>(l.gateDown, nullptr, row, Experts + Latent,
            x, w.latent + token * Latent + row - Experts, Latent, {}, skip);
}

// Choose a common tile shape per launch, including partially filled batches.
inline void wideProject(Work w, Layer l, int n, cudaStream_t s) {
    static_assert(WideVerifyRows == 5 * 16 && MaxVerifyRows == 6 * 16);
    const int blocks = (GDP + (l.gateDown ? Experts + Latent : 0)) / 32;
    if (n == 32) WideProject<2, 16, true><<<blocks * 2, 128, 0, s>>>(w, l, n);
    else if (n <= 36) WideProject<3, 12><<<blocks * 3, 128, 0, s>>>(w, l, n);
    else if (n <= 42) WideProject<3, 14><<<blocks * 3, 128, 0, s>>>(w, l, n);
    else if (n == 48) WideProject<3, 16, true><<<blocks * 3, 128, 0, s>>>(w, l, n);
    else if (n < 48) WideProject<3, 16><<<blocks * 3, 128, 0, s>>>(w, l, n);
    else if (n <= 56) WideProject<4, 14><<<blocks * 4, 128, 0, s>>>(w, l, n);
    else if (n == 64) WideProject<4, 16, true><<<blocks * 4, 128, 0, s>>>(w, l, n);
    else if (n < 64) WideProject<4, 16><<<blocks * 4, 128, 0, s>>>(w, l, n);
    else if (n == WideVerifyRows) WideProject<5, 16, true><<<blocks * 5, 128, 0, s>>>(w, l, n);
    else if (n == MaxVerifyRows) WideProject<6, 16, true><<<blocks * 6, 128, 0, s>>>(w, l, n);
    else require(false, "unsupported wide projection shape");
}

template<int N, bool Attention, bool Packed = false, int Rows = ProjectionTile<N>>
__global__ __launch_bounds__(128, (N >= 20 && N <= 24) ? 3 : 1) void PairedProject(Work w, Layer l) {
    int row = Rows * rowId();
    static_assert(GDP % (4 * Rows) == 0 && Sparse % Rows == 0);
    constexpr int rows = Attention ? Sparse : GDP;
    if constexpr (Attention) {
        constexpr int end = QKV + 4 * Index;
        // Sparse has a partial last block.
        if (row >= rows + (l.gateDown ? Experts + Latent : 0)) return;
        if (row < end) {
            auto *x = row < QKV ? w.input : w.indexQ;
            return pairedRows<N, Hidden, Hidden, false, false, Rows>(l.project, nullptr, row, end, x, w.projected + row, GDP);
        }
        if (row < rows)
            return pairedRows<N, Hidden, 2 * Hidden, false, false, Rows>(l.project, nullptr, row, rows, w.shortcut + Hidden,
                                                      w.projected + row, GDP);
    } else if (row < rows) {
        return pairedRows<N, Hidden, Hidden, false, Packed, Rows>(l.project, nullptr, row, rows, w.input,
                                                            w.projected + row, GDP, l.packedProject);
    }
    row -= rows;
    if (row < Experts)
        pairedRows<N, Hidden, 2 * Hidden, false, false, Rows>(l.gateDown, nullptr, row, Experts + Latent,
                                         w.shortcut, w.router + row, Experts);
    else
        pairedRows<N, Hidden, 2 * Hidden, false, false, Rows>(l.gateDown, nullptr, row, Experts + Latent,
                                         w.shortcut, w.latent + row - Experts, Latent);
}

template<int N, int Dim, int Rows = ProjectionTile<N>>
__global__ void PairedFinish(Work w, Layer l) {
    int row = Rows * rowId();
    if (row < Hidden)
        pairedRows<N, Dim, DenseDim, false, false, Rows>(l.down, l.down8, row, Hidden, w.sharedUp, w.update + row, Hidden);
    else {
        row -= Hidden;
        pairedRows<N, Latent, Latent, false, false, Rows>(l.raise, nullptr, row, Hidden, w.latent, w.extra + row, Hidden);
    }
}

// Adjacent warps reuse the same eight output rows across 16-token tiles.
__global__ __launch_bounds__(128, 2) void WideOutput(Work w, Layer l, int tiles) {
    int id = rowId(), row = id / tiles * 8, token = id % tiles * 16;
    pairedRows<16, Heads * V, Queries, false, false, 8, RowLoad::Stream>(l.output, nullptr, row, Hidden,
        w.mix + token * Queries, w.update + token * Hidden + row, Hidden);
}

template<int Dim>
__global__ __launch_bounds__(64, 4) void WideUp(Work w, Layer l, int tiles) {
    int id = rowId(), row = id / tiles * 8, token = id % tiles * 16;
    pairedRows<16, Hidden, Hidden, true, false, 8, RowLoad::Packed>(nullptr, l.up8, row, Dim,
        w.input + token * Hidden, w.sharedUp + token * DenseDim + row, DenseDim);
}

template<int Dim>
__global__ __launch_bounds__(64, 4) void WideFinish(Work w, Layer l, int tiles) {
    int id = rowId(), row = id / tiles * 8, token = id % tiles * 16;
    if (row < Hidden)
        pairedRows<16, Dim, DenseDim, false, false, 8, RowLoad::Packed>(nullptr, l.down8, row, Hidden,
            w.sharedUp + token * DenseDim, w.update + token * Hidden + row, Hidden);
    else {
        row -= Hidden;
        pairedRows<16, Latent, Latent, false, false, 8, RowLoad::Stream>(l.raise, nullptr, row, Hidden,
            w.latent + token * Latent, w.extra + token * Hidden + row, Hidden);
    }
}

template<int N, int Dim, int Rows = ProjectionTile<N>>
__global__ void PairedUp(Work w, Layer l) {
    int row = Rows * rowId();
    pairedRows<N, Hidden, Hidden, true, false, Rows>(l.up, l.up8, row, Dim, w.input, w.sharedUp + row, DenseDim);
}

template<int N, int Dim, int Rows = ProjectionTile<N>>
__global__ void PairedOutput(Work w, Layer l) {
    int row = Rows * rowId();
    pairedRows<N, Dim, Queries, false, false, Rows>(l.output, l.out8, row, Hidden, w.mix, w.update + row, Hidden);
}

// Route from the original shortcut concurrently with the final mixer projection.
// The top-10 rows directly address the packed experts; no token sort or padding.
template<int Dim, int N = 1>
__global__ void OutputAndExperts(Work w, Layer l) {
    int row = rowId();
    if (row < Hidden) {
        if constexpr (Dim == Queries)
            denseDot<N, Dim>(l.output, l.out8, row, Hidden, w.mix, Queries, w.update, Hidden);
        else
            dotRows<N, Dim>(l.output + row * Dim, w.mix, Queries, w.update + row, Hidden);
    } else {
        row -= Hidden;
        int token = row / (Selected * ExpertDim);
        int e = w.routes[row / ExpertDim];
        const auto &rec = l.expert(e);
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + token * Latent, row % ExpertDim);
        if (!(threadIdx.x & 31)) w.expertUp[row] = clampRelu2(x);
    }
}

template<int Dim, int N = 1>
__global__ void SharedAndDown(Work w, Layer l) {
    int row = rowId();
    if (row < Dim) {
        denseDot<N, Hidden, true>(l.up, l.up8, row, Dim, w.input, Hidden, w.sharedUp, DenseDim);
    } else {
        row -= Dim;
        int k = row / Latent;
        const auto &rec = l.expert(w.routes[k]);
        float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + k * ExpertDim, row % Latent);
        if (!(threadIdx.x & 31)) w.expertDown[row] = BF(x);
    }
}

template<int N, bool ShortcutOnly = false>
__global__ void BatchProject(Work w, Layer l, int first = 0) {
    int row = first + rowId();
    int rows = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
    if (row < rows) {
        auto input = w.input;
        int stride = Hidden;
        if (!l.state && row >= QKV) {
            input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
            if (row >= QKV + 4 * Index) stride *= 2;
        }
        if (l.packedProject.data) return packedDot<N>(input, l.packedProject, row, w.projected + row, GDP);
        dotRows<N, Hidden>(l.project + row * Hidden, input, stride, w.projected + row, GDP);
    } else {
        row -= rows;
        const BF *weight = l.gateDown + row * Hidden;
        if (row < Experts)
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.router + row, Experts);
        else
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.latent + row - Experts, Latent);
    }
}

template<int N>
__global__ void BatchVocabulary(Work w, const BF *head, int stride) {
    int row = rowId();
    dotRows<N, Hidden>(head + row * Hidden, w.input, Hidden, w.logits + row, stride);
}

template<int N>
__global__ void PackedVocabulary(Work w, VocabHead head, int stride) {
    int row = rowId();
    packedDot<N>(w.input, head, row, w.logits + row, stride);
}

template<int N>
__global__ void BatchFinish(Work w, Layer l) {
    int row = rowId();
    if (row >= Hidden) {
        row -= Hidden;
        dotRows<N, Latent>(l.raise + row * Latent, w.latent, Latent, w.extra + row, Hidden);
    } else if (l.gateDown) {
        denseDot<N, ExpertDim>(l.down, l.down8, row, Hidden, w.sharedUp, DenseDim, w.update, Hidden);
    } else {
        denseDot<N, DenseDim>(l.down, l.down8, row, Hidden, w.sharedUp, DenseDim, w.update, Hidden);
    }
}

// Adaptive MTP restricts only the proposal. Verification still uses the
// entire target vocabulary, including words absent from this request.
constexpr int Common = 32768, Recent = 4096;
static_assert(DraftCommon >= Common && DraftCommon + Recent <= Vocab && DraftCommon % 4 == 0);
struct Candidates {
    int size;
    int ids[Recent];
};

__global__ void CollectCandidates(const int *tokens, const int *position, Candidates *list, int common = Common,
                                  const __grid_constant__ LaneData data = {}) {
    if (data.rows[0].position) {
        list += blockIdx.x;
        tokens = data.rows[blockIdx.x].tokens;
        position = data.rows[blockIdx.x].position;
    }
    constexpr int Words = (Vocab - Common) / 32;
    __shared__ unsigned seen[Words];
    __shared__ int prefix[16];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr int PerThread = Words / 512;
    static_assert(PerThread * 512 == Words);
    for (int i = t; i < Words; i += 512) seen[i] = 0;
    __syncthreads();
    int end = *position + 1;
    for (int i = max(0, end - Recent) + t; i < end; i += 512) {
        int token = tokens[i];
        if (token < common || token >= Vocab) continue;
        unsigned id = token - Common;
        atomicOr(seen + id / 32, 1u << (id % 32));
    }
    __syncthreads();
    // Enumerate IDs in order so ties keep the lowest original token ID.
    int count = 0;
    for (int j = 0; j < PerThread; ++j) count += __popc(seen[t * PerThread + j]);
    int sum = count;
    for (int d = 1; d < 32; d *= 2) {
        int left = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += left;
    }
    if (lane == 31) prefix[warp] = sum;
    __syncthreads();
    for (int j = 0; j < warp; ++j) sum += prefix[j];
    if (t == 511) list->size = sum;
    int at = sum - count;
    for (int j = 0; j < PerThread; ++j) {
        int i = t * PerThread + j;
        for (unsigned bits = seen[i]; bits; bits &= bits - 1)
            list->ids[at++] = Common + i * 32 + __ffs(bits) - 1;
    }
}

// Sampling needs q in original token order for both the acceptance test
// and the positive residual. Never reuse logits from an earlier proposal.
__global__ void MaskDraft(float *logits) {
    int i = Common + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Vocab) logits[blockIdx.y * Vocab + i] = -CUDART_INF_F;
}

// In a P2P session the common rows are local. Only the distinct recent
// IDs in the upper half of the vocabulary need a peer weight read.
__global__ void RecentVocabulary(Work w, VocabHead head, const Candidates *list, VocabHead peer,
                                  bool sampled = false, int common = Common, HeadBounds bounds = {}) {
    int i = rowId(), j = blockIdx.y;
    if (i >= list[j].size) return;
    int id = list[j].ids[i];
    float *out = w.logits + j * Vocab + (sampled ? id : common + i);
    if ((peer.data || peer.plain) && id >= Vocab / 2) {
        head = peer;
        id -= Vocab / 2;
    }
    if (bounds.delta) headDot<1>(w.input + j * Hidden, bounds, id, out, Vocab);
    else if (head.data) packedDot<1>(w.input + j * Hidden, head, id, out, Vocab);
    else dotRows<1, Hidden>(head.plain + id * Hidden, w.input + j * Hidden, Hidden, out, Vocab);
}

} // namespace fastllm::mistral5
