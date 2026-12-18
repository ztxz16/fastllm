#pragma once

#include "batch.cuh"
#include "attention.cuh"
#include "grouped.cuh"
#include "cache.cuh"
#include "tensor_parallel.cuh"
#include <cublas_v2.h>
#if CUDART_VERSION >= 12080
#include "../../devices/cuda/linear/fastllm-mxfp8-lt.cuh"
#endif

namespace fastllm::mistral5 {

// Batched Decode and MTP verification update history in place.
// Verification stores a rollback point for each draft token.
__global__ void Convolve(Work batch, Layer l, int count, BF *saved = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    BF *history = l.history + i * 3;
    float a = float(history[0]), b = float(history[1]), c = float(history[2]);
    const BF *f = l.filter + i * 4;
    for (int j = 0; j < count; ++j) {
        BF &x = batch.projected[j * GDP + i];
        float d = float(x);
        x = convolve4(f, a, b, c, d);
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

// SM75 has no BF16 cuBLAS GEMM. Reuse the decode dot product, including
// BF16 I/O, FP32 FMA and the same warp reduction. No unpacked weight cache.
template <int N, int Dim, class T>
__global__ void PrefillGemv(int rows, const BF *w, const BF *x, T *out, int lhs, int dst) {
    int row = rowId();
    if (row >= rows) return;
    int start = blockIdx.y * N;
    dotRows<N, Dim>(w + row * Dim, x + start * lhs, lhs, out + start * dst + row, dst);
}

struct Blas {
    MatrixEngine *engine = nullptr;
    bool turing = false;
    cudaStream_t stream = nullptr;

    template <int Dim, class T>
    void project(int n, int rows, const BF *w, const BF *x, T *out, int lhs, int dst) {
        int tile = rows % TileM ? 0 : n / TileN * TileN;
        if (tile) {
            tiled<Dim>(tile, rows, w, x, lhs, out, dst, stream);
            n -= tile;
            x += tile * lhs;
            out += tile * dst;
        }
        int whole = n / 4 * 4;
        int blocks = (rows + 3) / 4;
        if (whole) PrefillGemv<4, Dim><<<dim3(blocks, whole / 4), 128, 0, stream>>>(rows, w, x, out, lhs, dst);
        if (n > whole)
            PrefillGemv<1, Dim>
                <<<dim3(blocks, n - whole), 128, 0, stream>>>(rows, w, x + whole * lhs, out + whole * dst, lhs, dst);
        check(cudaGetLastError());
    }

    cublasHandle_t handle = nullptr;
    cudaStream_t side = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    BF *gdpScratch = nullptr;

    // The BF16 copies are needed by Decode. Allocate optional dense
    // copies only after the full KV and expert pools have been reserved.
#if CUDART_VERSION >= 12080
    fastllm_mxfp8_lt::State lt;
    unsigned char *input8 = nullptr;
    void *workspace = nullptr;
    static constexpr size_t workspaceBytes = 32ull << 20;
#endif
    void prepareDense(Storage &gpu, std::vector<Layer> &layers, int chunk) {
#if CUDART_VERSION >= 12080
        // Use the same matrix list for sizing and packing the contiguous pool.
        auto matrices = [&](auto visit) {
            for (Layer &l : layers) {
                if (!l.state) visit(l.out8, l.output, Hidden, Queries);
                if (l.up) {
                    int d = l.gateDown ? ExpertDim : DenseDim;
                    visit(l.up8, l.up, d, Hidden);
                    visit(l.down8, l.down, Hidden, d);
                }
            }
        };
        size_t bytes = packedBytes(chunk, DenseDim);
        matrices([&](unsigned char *&, const BF *, int rows, int k) { bytes += packedBytes(rows, k); });
        size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        if (free < bytes + workspaceBytes + (1ull << 30) ||
            !fastllm_mxfp8_lt::Supported(cublasLtCreate(&lt.handle))) return;
        workspace = gpu.make<unsigned char>(workspaceBytes);
        input8 = gpu.make<unsigned char>(bytes);
        auto *next = input8 + packedBytes(chunk, DenseDim);
        matrices([&](unsigned char *&dst, const BF *src, int rows, int k) {
            dst = next;
            next += packedBytes(rows, k);
            PackDense<<<(rows * k / 8 + 255) / 256, 256>>>(src, dst, rows, k);
            check(cudaGetLastError());
        });
#endif
    }

    void dense(int n, int rows, int k, BF *weight, BF *src, BF *out, unsigned char *packed, cudaStream_t s) {
#if CUDART_VERSION >= 12080
        // Prefix snapshots are aligned to 64 tokens. Keep that first tile
        // on the same arithmetic path as the rest of an extended prompt.
        if (packed && n >= ProjectionRows) {
            auto *a = packed + rows * k, *b = input8 + n * k;
            cudaStreamCaptureStatus capture;
            check(cudaStreamIsCapturing(s, &capture));
            auto *plan = fastllm_mxfp8_lt::GetPlan(lt, n, rows, k, a, b, capture != cudaStreamCaptureStatusNone);
            if (plan && plan->workspaceBytes <= workspaceBytes) {
                PackDense<<<(n * k / 8 + 255) / 256, 256, 0, s>>>(src, input8, n, k);
                if (fastllm_mxfp8_lt::Run(lt, *plan, packed, input8, out, a, b, workspace, s)) return;
            }
        }
#endif
        gemm(n, rows, k, weight, src, out);
    }

    void overlap(BF *temp) {
        gdpScratch = temp;
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }

    ~Blas() {
        if (side) cudaStreamDestroy(side);
        if (ready) cudaEventDestroy(ready);
        if (done) cudaEventDestroy(done);
        if (handle) cublasDestroy(handle);
    }

    void init(cudaStream_t s) {
        int device, major;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        turing = major == 7;
        stream = s;
        if (turing) return;
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(handle, s) == CUBLAS_STATUS_SUCCESS, "cannot initialize cuBLAS");
    }

    template<class T>
    void gemm(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride = 0, int outStride = 0) {
        float one = 1, zero = 0;
        const auto type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_16BF;
        int lhs = inStride ? inStride : k, dst = outStride ? outStride : rows;
        if (engine && MatrixEngine::eligible(n, rows))
            return engine->run(n, rows, k, weight, src, lhs, out, dst);
        if (turing) {
            switch (k) {
                case Hidden:
                    return project<Hidden>(n, rows, weight, src, out, lhs, dst);
                case 2 * Hidden:
                    return project<2 * Hidden>(n, rows, weight, src, out, lhs, dst);
                case Heads * V:
                    return project<Heads * V>(n, rows, weight, src, out, lhs, dst);
                case Queries:
                    return project<Queries>(n, rows, weight, src, out, lhs, dst);
                case DenseDim:
                    return project<DenseDim>(n, rows, weight, src, out, lhs, dst);
                case Latent:
                    return project<Latent>(n, rows, weight, src, out, lhs, dst);
                default:
                    throw std::runtime_error("Unsupported SM75 K: " + std::to_string(k));
            }
        }
        auto err = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one,
                                weight, CUDA_R_16BF, k, src, CUDA_R_16BF, lhs,
                                &zero, out, type, dst, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        require(err == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed " + std::to_string(err));
    }
};

inline void sparseAttention(Work w, Layer l, int n, int maxPosition, cudaStream_t s, bool prefill = false) {
    SparseCache<<<dim3(10, 1, n), Experts, 0, s>>>(w, l);
    const bool stage = l.cold && maxPosition > l.hot;
    for (int start = 0; start < n; start += ProjectionRows) {
        int count = std::min(n - start, ProjectionRows);
        if (maxPosition > Top) {
            int blocks = std::min(2048, (maxPosition + 3) / 4);
            if (prefill) PrefillIndex<<<dim3((blocks + 7) / 8, (count + 3) / 4), 128, 0, s>>>(w, l.index, start, count);
            else IndexScores<<<dim3(blocks, 1, count), 128, 0, s>>>(w, l.index, start);
            SelectPositions<<<dim3(1, 1, count), 256, 0, s>>>(w, start);
        }
        int step = stage ? StageRows : count;
        for (int i = 0; i < count; i += step) {
            int rows = std::min(step, count - i);
            if (stage) GatherCold<<<dim3(Top, 1, rows), 2 * Head / 8, 0, s>>>(w, l, start + i);
            if (prefill) PrefillAttention<<<dim3(Splits, 1, rows), 128, 0, s>>>(w, l, start + i);
            else AttentionTiles<<<dim3(Splits, AttnHeads, rows), Head, 0, s>>>(w, l, start + i);
        }
        AttentionMerge<<<dim3(AttnHeads, 1, count), Head, 0, s>>>(w, start);
    }
}

inline void tensorExperts(Work w, Layer l, int jobs, cudaStream_t s, bool turing = false) {
    int columns = turing ? TuringColumns : TensorColumns;
    TensorExpert<true><<<dim3(ExpertDim / columns, jobs), 128, 0, s>>>(w, l);
    TensorExpert<false><<<dim3(Latent / columns, jobs), 128, 0, s>>>(w, l);
}

inline void prefillMixer(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s, TensorParallel *tp) {
    if (l.state) {
        if (l.peerKeys) {
            tp->prefillProject(w, l, n, s);
        } else
            blas.gemm(n, GDP, Hidden, l.project, w.input, w.projected);
        if (l.gateDown) Router<<<n, Experts, 0, s>>>(w, l);
        if (l.gateDown && blas.side) {
            // The router reads the pre-mixer shortcut. Experts can run
            // concurrently with GDP once their scratch spaces are disjoint.
            check(cudaEventRecord(blas.ready, s));
            check(cudaStreamWaitEvent(blas.side, blas.ready));
            SortRoutes<<<1, Experts, 0, blas.side>>>(w, n * Selected, nullptr);
            tensorExperts(w, l, maxJobs(n * Selected), blas.side, blas.turing);
            check(cudaEventRecord(blas.done, blas.side));
            w.expertUp = blas.gdpScratch;
        }
        PrepareGDP<<<dim3(Heads, n), 32 * (Steps + 1), 0, s>>>(w, l);
        AdvanceHistory<<<(Conv + 255) / 256, 256, 0, s>>>(w, l, n);
        RecurrentGDP<<<dim3(Heads, V / RowsPerBlock), RowsPerBlock * GdpLanes, 0, s>>>(w, l, n);
        NormalizeHeads<true><<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
        blas.gemm(n, Hidden, Heads * V, l.output, w.mix, w.update, Queries);
    } else {
        blas.gemm(n, QKV, Hidden, l.project, w.input, w.projected, Hidden, GDP);
        blas.gemm(n, 4 * Index, Hidden, l.project + QKV * Hidden, w.indexQ,
                  w.projected + QKV, Hidden, GDP);
        blas.gemm(n, Index + 4, Hidden, l.project + (QKV + 4 * Index) * Hidden,
                  w.shortcut + Hidden, w.projected + QKV + 4 * Index, 2 * Hidden, GDP);
        sparseAttention(w, l, n, end, s, !blas.turing);
        blas.dense(n, Hidden, Queries, l.output, w.mix, w.update, l.out8, s);
    }
}

inline void prefillWithCache(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s, TensorParallel *tp,
                             const Cache &cache) {
    const bool pipeline = l.gateDown && cache.canPipeline(l, n);
    // Split GDP normally includes the shortcut. Project it here instead
    // when we need the routes before the mixer starts.
    if (l.gateDown && (pipeline || !l.peerKeys)) {
        blas.gemm(n, Experts, Hidden, l.gateDown, w.shortcut, w.router, 2 * Hidden);
        blas.gemm(n, Latent, Hidden, l.gateDown + Experts * Hidden, w.shortcut, w.latent, 2 * Hidden);
    }
    if (pipeline) {
        // Once the victims' results are in expertDown, the mixer can
        // borrow expertUp while both ranks fetch the cold shards.
        Router<<<n, Experts, 0, s>>>(w, l);
        cache.pipeline(w, l, n, s, [&]() {
            l.routerBias = nullptr;
            l.gateDown = nullptr;
            prefillMixer(blas, w, l, n, end, s, tp);
        });
    } else
        prefillMixer(blas, w, l, n, end, s, tp);
}

inline void prefillFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int active,
                       TensorParallel *tp) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
    bool early = moe && ((l.state && blas.side) || cache.canPipeline(l, n));
    if (moe && !early) {
        bool hybrid = active < Experts;
        SortRoutes<<<1, Experts, 0, s>>>(w, n * Selected, hybrid ? cache.view.keyToSlot : nullptr);
        int stride = hybrid ? active : n * Selected;
        for (int first = 0; first < n * Selected; first += stride) {
            int rows = std::min(stride, n * Selected - first);
            if (hybrid) {
                cache.ensure(l, w.sorted + first, rows, s);
                GroupRoutes<<<1, Experts, 0, s>>>(w.sorted + first, rows, w.jobs, w.numJobs, first);
            }
            int jobs = maxJobs(rows);
            if (tp)
                tp->experts<true>(w, l, n, jobs, s, false, first == 0);
            else
                tensorExperts(w, l, jobs, s, blas.turing);
        }
    }
    if (l.peerUp) {
        if (moe)
            tp->sharedFFN<ExpertDim>(w, l, n, s);
        else
            tp->sharedFFN<DenseDim>(w, l, n, s);
        return;
    }
    blas.dense(n, d, Hidden, l.up, w.input, w.sharedUp, l.up8, s);
    if (early && blas.side) check(cudaStreamWaitEvent(s, blas.done));
    PrepareDown<true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    blas.dense(n, Hidden, d, l.down, w.sharedUp, w.update, l.down8, s);
    if (moe) blas.gemm(n, Hidden, Latent, l.raise, w.latent, w.extra);
}
} // namespace fastllm::mistral5
