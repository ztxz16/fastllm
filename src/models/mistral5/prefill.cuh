#pragma once

#include "attention.cuh"
#include "grouped.cuh"
#include "cache.cuh"
#include "tensor_parallel.cuh"
#include <cublas_v2.h>

namespace fastllm::mistral5 {

// The time dimension is sequential only for the convolution and the GDP state.
// All independent projections, routing and causal attention process a chunk.
__global__ void Convolve(Work batch, Layer l, int count, BF *saved = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    BF *history = l.history + i * 3;
    float a = float(history[0]), b = float(history[1]), c = float(history[2]);
    const BF *f = l.filter + i * 4;
    for (int j = 0; j < count; ++j) {
        BF &x = batch.projected[j * GDP + i];
        float d = float(x);
        float y = a * float(f[0]) + b * float(f[1]) + c * float(f[2]) + d * float(f[3]);
        x = BF(y * sigmoid(y));
        a = b;
        b = c;
        c = d;
        if (saved) {
            BF *dest = saved + (j * Conv + i) * 3;
            dest[0] = BF(a);
            dest[1] = BF(b);
            dest[2] = BF(c);
        }
    }
    history[0] = BF(a);
    history[1] = BF(b);
    history[2] = BF(c);
}

__global__ void Router(Work w, Layer l) {
    route(w.row(blockIdx.x), l.routerBias);
}

struct Blas {
    cublasHandle_t handle = nullptr;
    ~Blas() { if (handle) cublasDestroy(handle); }

    void init(cudaStream_t s) {
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(handle, s) == CUBLAS_STATUS_SUCCESS, "cannot initialize cuBLAS");
    }

    template<class T>
    void gemm(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride = 0, int outStride = 0) {
        float one = 1, zero = 0;
        const auto type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_16BF;
        // Keep the same cuBLAS shapes and FP32 summation as the 64-row path.
        int lhs = inStride ? inStride : k, dst = outStride ? outStride : rows;
        for (int i = 0; i < n; i += ProjectionRows) {
            auto err = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                    rows, std::min(ProjectionRows, n - i), k, &one,
                                    weight, CUDA_R_16BF, k, src + i * lhs, CUDA_R_16BF, lhs,
                                    &zero, out + i * dst, type, dst,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            require(err == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed " + std::to_string(err));
        }
    }
};

inline void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s) {
    SparseCache<<<dim3(10, 1, n), Experts, 0, s>>>(w, l);
    const bool stage = l.cold && maxPosition > l.hot;
    for (int start = 0; start < n; start += ProjectionRows) {
        int count = std::min(n - start, ProjectionRows);
        if (maxPosition > Top) {
            int blocks = std::min(2048, (maxPosition + 3) / 4);
            IndexScores<<<dim3(blocks, 1, count), 128, 0, s>>>(w, l.index, start);
            SelectPositions<<<dim3(1, 1, count), 256, 0, s>>>(w, start);
        }
        int step = stage ? StageRows : count;
        for (int i = 0; i < count; i += step) {
            int rows = std::min(step, count - i);
            if (stage) GatherCold<<<dim3(Top, 1, rows), 2 * Head / 8, 0, s>>>(w, l, start + i);
            AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head, 0, s>>>(w, l, start + i);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, count), Head, 0, s>>>(w, start);
    }
}

inline void prefillMixer(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s) {
    if (l.gateDown) {
        blas.gemm(n, Experts, Hidden, l.gateDown, w.shortcut, w.router, 2 * Hidden);
        blas.gemm(n, Latent, Hidden, l.gateDown + Experts * Hidden, w.shortcut, w.latent, 2 * Hidden);
    }
    if (l.state) {
        blas.gemm(n, GDP, Hidden, l.project, w.input, w.projected);
        Convolve<<<(Conv + 255) / 256, 256, 0, s>>>(w, l, n);
        if (l.gateDown) Router<<<n, Experts, 0, s>>>(w, l);
        PrepareGDP<<<dim3(Heads, n), 32 * (Steps + 1), 0, s>>>(w, l);
        DeltaProduct<true, false, true><<<dim3(Heads, V / RowsPerBlock), RowsPerBlock * 32, 0, s>>>(w, l, n);
        NormalizeHeads<<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
        blas.gemm(n, Hidden, Heads * V, l.output, w.mix, w.update, Queries);
    } else {
        blas.gemm(n, QKV, Hidden, l.project, w.input, w.projected, Hidden, GDP);
        blas.gemm(n, 4 * Index, Hidden, l.project + QKV * Hidden, w.indexQ,
                  w.projected + QKV, Hidden, GDP);
        blas.gemm(n, Index + 4, Hidden, l.project + (QKV + 4 * Index) * Hidden,
                  w.shortcut + Hidden, w.projected + QKV + 4 * Index, 2 * Hidden, GDP);
        sparseAttention(w, l, n, end, s);
        blas.gemm(n, Hidden, Queries, l.output, w.mix, w.update);
    }
}

inline void prefillFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int active,
                       bool tensor, TensorParallel *tp) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : 12288;
    if (moe) {
        bool hybrid = active < Experts;
        SortRoutes<<<1, Experts, 0, s>>>(w, n * Selected, hybrid ? cache.view.keyToSlot : nullptr);
        int stride = hybrid ? active : n * Selected;
        for (int first = 0; first < n * Selected; first += stride) {
            int rows = std::min(stride, n * Selected - first);
            if (hybrid) cache.ensure(l, w.sorted + first, rows, s);
            int group = tensor ? TensorGroup : Group;
            int jobs = std::min(rows, Experts + (rows - Experts) / group);
            GroupRoutes<<<1, Experts, 0, s>>>(w.sorted + first, rows, w.jobs, w.numJobs, w.order + first, group);
            if (tp) {
                tp->experts<true>(w, l, n, jobs, s);
                continue;
            }
            if (tensor) {
                TensorExpert<true><<<dim3(ExpertDim / 64, jobs), 128, 0, s>>>(w, l);
                TensorExpert<false><<<dim3(Latent / 64, jobs), 128, 0, s>>>(w, l);
                continue;
            }
            GroupedExpert<true><<<dim3(ExpertDim / 4, jobs), 128, 0, s>>>(w, l);
            GroupedExpert<false><<<dim3(Latent / 4, jobs), 128, 0, s>>>(w, l);
        }
    }
    blas.gemm(n, d, Hidden, l.up, w.input, w.sharedUp, Hidden, 12288);
    PrepareDown<true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    blas.gemm(n, Hidden, d, l.down, w.sharedUp, w.update, 12288);
    if (moe) blas.gemm(n, Hidden, Latent, l.raise, w.latent, w.extra);
}
} // namespace fastllm::mistral5
