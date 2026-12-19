#pragma once

#include "kernels.cuh"

namespace fastllm::mistral5 {

__global__ void SaveToken(int *position, int *tokens, const int *choice, bool advance = false) {
    if (advance) ++*position;
    tokens[*position] = *choice;
}

// Reuse each BF16 weight vector across requests or draft verification rows.
// The lane layout, FMA sequence and warp tree match the single-row GEMV.
template<int N, int Dim, class T>
__device__ inline void dotRows(const BF *matrix, const BF *x, int stride, T *out, int pitch) {
    float sum[N] = {};
    int lane = threadIdx.x & 31;
    #pragma unroll 2
    for (int i = lane * 8; i < Dim; i += 256) {
        Vec8 weight = *reinterpret_cast<const Vec8 *>(matrix + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 input = *reinterpret_cast<const Vec8 *>(x + j * stride + i);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sum[j] = fmaf(float(weight.a[k]), float(input.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float s = warpSum(sum[j]);
        if (!lane) out[j * pitch] = T(s);
    }
}

template<int N, bool ShortcutOnly = false>
__global__ void BatchProject(Work w, Layer l) {
    int row = rowId();
    int rows = ShortcutOnly ? 0 : (l.state ? GDP : Sparse);
    if (row < rows) {
        auto input = w.input;
        int stride = Hidden;
        if (!l.state && row >= QKV) {
            input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
            if (row >= QKV + 4 * Index) stride *= 2;
        }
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

// The consolidated BF16 vocabulary has a narrow exponent distribution.
// A warp reads 256 values per iteration. Store the sign and all seven
// mantissa bits, plus the exponent relative to a common base. A single
// outlier makes the entire block raw BF16, including zeros and subnormals.
struct VocabHead {
    static constexpr unsigned MinExponent = 108; // Biased exponents 108..123.
    static constexpr int Blocks = Hidden / 256;
    static_assert(Hidden % 256 == 0 && Blocks <= 32);
    struct Row {
        unsigned raw, offset; // Mask and starting offset in 128-byte units.
        __device__ unsigned start(int block) const {
            return 32 * (offset + 3 * block + __popc(raw & ((1u << block) - 1)));
        }
        // A packed block takes three units, a raw block takes four.
        unsigned place(unsigned units) {
            offset = units;
            for (unsigned mask = raw; mask; mask &= mask - 1) ++units;
            return units + 3 * Blocks;
        }
    };
    const BF *plain = nullptr;
    const Row *rows = nullptr;
    const unsigned *data = nullptr;
};

__global__ void InspectVocab(const unsigned short *input, VocabHead::Row *layout) {
    __shared__ unsigned mask;
    int row = blockIdx.x, t = threadIdx.x;
    if (!t) mask = 0;
    __syncthreads();
    for (int b = 0; b < VocabHead::Blocks; ++b) {
        unsigned e = (input[row * Hidden + b * 256 + t] >> 7) & 255;
        if (e - VocabHead::MinExponent >= 16) atomicOr(&mask, 1u << b);
    }
    __syncthreads();
    if (!t) layout[row] = {mask, 0};
}

__global__ void PackVocab(const unsigned short *input, const VocabHead::Row *layout, unsigned *data) {
    int row = blockIdx.x, block = threadIdx.x / 32, lane = threadIdx.x & 31;
    auto meta = layout[row];
    unsigned *dst = data + meta.start(block);
    const auto *src = input + row * Hidden + block * 256 + lane * 8;
    if (meta.raw & (1u << block)) {
        reinterpret_cast<uint4 *>(dst)[lane] = *reinterpret_cast<const uint4 *>(src);
        return;
    }
    // Two coalesced planes per warp. Each lane packs two groups of four
    // 12-bit codes, with the upper 16 bits of each group in the last plane.
    unsigned v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = ((src[i] & 0x7fff) - (VocabHead::MinExponent << 7)) | ((src[i] & 0x8000) >> 4);
    reinterpret_cast<uint2 *>(dst)[lane] = make_uint2(v[0] | (v[1] << 12) | (v[2] << 24),
                                                     v[4] | (v[5] << 12) | (v[6] << 24));
    dst[64 + lane] = (v[2] >> 8) | (v[3] << 4) | ((v[6] >> 8) << 16) | (v[7] << 20);
}

__device__ inline float vocabValue(unsigned code) {
    unsigned magnitude = (code & 0x7ff) + (VocabHead::MinExponent << 7);
    return __uint_as_float(((code & 0x800) << 20) | (magnitude << 16));
}

template<int N>
__global__ void PackedVocabulary(Work w, const VocabHead::Row *layout, const unsigned *data, int stride) {
    int row = rowId(), lane = threadIdx.x & 31;
    auto meta = layout[row];
    float sum[N] = {};
    #pragma unroll 4
    for (int b = 0; b < VocabHead::Blocks; ++b) {
        const unsigned *src = data + meta.start(b);
        float weight[8];
        if (meta.raw & (1u << b)) {
            Vec8 raw = reinterpret_cast<const Vec8 *>(src)[lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) weight[k] = float(raw.a[k]);
        } else {
            uint2 low = reinterpret_cast<const uint2 *>(src)[lane];
            unsigned high = src[64 + lane];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                unsigned lo = i ? low.y : low.x, hi = high >> (16 * i);
                weight[4 * i] = vocabValue(lo);
                weight[4 * i + 1] = vocabValue(lo >> 12);
                weight[4 * i + 2] = vocabValue((lo >> 24) | (hi << 8));
                weight[4 * i + 3] = vocabValue(hi >> 4);
            }
        }
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 x = reinterpret_cast<const Vec8 *>(w.input + j * Hidden)[b * 32 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[j] = fmaf(weight[k], float(x.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float result = warpSum(sum[j]);
        if (!lane) w.logits[j * stride + row] = result;
    }
}

template<int N>
__global__ void BatchFinish(Work w, Layer l) {
    int row = rowId();
    if (row >= Hidden) {
        row -= Hidden;
        dotRows<N, Latent>(l.raise + row * Latent, w.latent, Latent, w.extra + row, Hidden);
    } else if (l.gateDown) {
        dotRows<N, ExpertDim>(l.down + row * ExpertDim, w.sharedUp, DenseDim, w.update + row, Hidden);
    } else {
        dotRows<N, DenseDim>(l.down + row * DenseDim, w.sharedUp, DenseDim, w.update + row, Hidden);
    }
}

} // namespace fastllm::mistral5
