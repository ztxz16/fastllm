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
