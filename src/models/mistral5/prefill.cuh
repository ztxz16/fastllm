#pragma once

#include "attention.h"
#include "routes.cuh"
#include "cache.cuh"
#ifdef FASTLLM_NANO_SM7X
#include "matrix.h"
#endif
#include "tensor_parallel.cuh"
#include <cublas_v2.h>
#include <map>
#include <tuple>
#if CUDART_VERSION >= 12080
#include "lt.cuh"
#endif

namespace fastllm::mistral5 {

// Batched Decode and MTP verification update history in place.
// Verification stores a rollback point for each draft token.
__global__ void Convolve(Work batch, Layer l, int count, const __grid_constant__ DecodeState lanes, BF *saved) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    int seq = blockIdx.z, first = seq * count;
    if (lanes.plan) {
        first = lanes.plan->offsets[seq];
        count = lanes.plan->size(seq);
    }
    BF *history = lanes.history[seq] + i * 3;
    float a = float(history[0]), b = float(history[1]), c = float(history[2]);
    const BF *f = l.filter + i * 4;
    for (int j = 0; j < count; ++j) {
        BF &x = batch.projected[(first + j) * GDP + i];
        float d = float(x);
        x = convolve4(f, a, b, c, d);
        a = b;
        b = c;
        c = d;
        if (saved && j + 1 < count) {
            BF *dest = saved + ((lanes.snapshot(seq) * lanes.pitch + j) * Conv + i) * 3;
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

// Test the cuBLAS reduction order before enabling a smaller row panel.
// Use signed, varying BF16 inputs so cancellation exposes split-K changes.
static __global__ void ProjectionProbe(BF *input) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = i * 2654435761u;
    x ^= x >> 16;
    input[i] = __ushort_as_bfloat16((x & 0x83ffu) | 0x3c00u);
}

static __global__ void CheckProjection(const BF *a, const BF *b, int *different) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) atomicExch(different, 1);
}

struct Blas {
#ifdef FASTLLM_NANO_SM7X
    MatrixEngine engine;
#endif
    // All GEMM destinations are scratch planes of capacity rows. Only GEMMs
    // may see extra rows. Routing, position updates and KV use the true n.
    // A single expansion buffer serves several FFN matrix shapes.
    int capacity=0, chunk=0;
    cudaStream_t main=nullptr;
    bool compact = false;
    // Replay original per-request shapes at the actual lane addresses.
    // Only plan aligned offsets that can occur in a four-request group.
    bool directBatch = false;
    bool direct(int n, int first) const {
        return directBatch && (n == 1024 || n == 2048 || n == 4096) &&
               first % n == 0 && first < 4 * n && first + n <= capacity;
    }
    int bucket(int n) const {
#ifdef FASTLLM_NANO_SM7X
        return std::min(MatrixEngine::planColumns(n), capacity);
#else
        if(n<=4) return n;
        if(n>32 && n<64) return 63; // Preserve the sub-64 BF16 path.
        int unit=n<=32 ? 8 : n<=128 ? 32 : n<=512 ? 64 : n<=1024 ? 128 : n<=MaxPrefill ? 256 : 1024;
        // On constrained sessions, fewer large GEMM shapes leave space
        // for a full prompt chunk. Only GEMM may touch the extra rows.
        if (compact && n > 256) unit = n <= 512 ? 256 : n <= 1024 ? 512 : n <= 2048 ? 1024 : 2048;
        return std::min((n+unit-1)/unit*unit,capacity);
#endif
    }
    cublasHandle_t handle = nullptr;
    SideStream side, experts;
    BF *gdpScratch = nullptr;
    BF *projectScratch = nullptr;

    // Indexed by the number of input rows after GEMM bucketing.
    // Missing shapes keep the full projection and its reduction order.
    std::map<int, int> projectPanels;

    // One shared BF16 expansion buffer serves short tails, Lt plan
    // misses and compact GDP projections, all on the main stream.
#if CUDART_VERSION >= 12080
    lt::State lt;
    unsigned char *input8 = nullptr;
    void *workspace = nullptr;
    static constexpr size_t workspaceBytes = 32ull << 20;
#endif
    template<class Fn>
    static void denseMatrices(std::vector<Layer> &layers, Fn visit) {
        for (Layer &l : layers) {
            if (!l.state) visit(l.out8, l.output, Hidden, Queries);
            if (l.hasFFN()) {
                int d = l.gateDown ? ExpertDim : DenseDim;
                visit(l.up8, l.up, d, Hidden);
                visit(l.down8, l.down, Hidden, d);
            }
        }
    }

    static size_t denseBytes(int chunk) {
        static_assert(GDP >= DenseDim);
        return packedBytes(chunk, DenseDim) + size_t(GDP) * Hidden * sizeof(BF);
    }

    bool prepareDense(Storage &gpu, int chunk) {
#if CUDART_VERSION >= 12080
        size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        if (free < denseBytes(chunk) + workspaceBytes + (1ull << 30) ||
            !lt::Supported(cublasLtCreate(&lt.handle))) return false;
        workspace = gpu.make<unsigned char>(workspaceBytes);
        input8 = gpu.make<unsigned char>(packedBytes(chunk, DenseDim));
        projectScratch = gpu.make<BF>(size_t(GDP) * Hidden);
        return true;
#else
        return false;
#endif
    }

    void dense(int n, int rows, int k, BF *weight, BF *src, BF *out, unsigned char *packed, cudaStream_t s) {
#if CUDART_VERSION >= 12080
        // Prefix snapshots are aligned to 64 tokens. Keep that first tile
        // on the same arithmetic path as the rest of an extended prompt.
        if (packed && input8 && n >= ProjectionRows && n <= chunk) {
            auto *a = packed + rows * k, *b = input8 + n * k;
            cudaStreamCaptureStatus capture;
            check(cudaStreamIsCapturing(s, &capture));
            auto *plan = lt::GetPlan(lt, n, rows, k, a, b, capture != cudaStreamCaptureStatusNone);
            if (plan && plan->workspaceBytes <= workspaceBytes) {
                PackDense<<<(n * k / 8 + 255) / 256, 256, 0, s>>>(src, input8, n, k);
                if (lt::Run(lt, *plan, packed, input8, out, a, b, workspace, s)) return;
            }
        }
#endif
        if (!weight) {
            require(packed && projectScratch, "missing dense fallback");
            weight = projectScratch;
            ExpandDense<<<rows * k / (8 * 256), 256, 0, s>>>(packed, weight, rows, k, 0, rows);
        }
        multiply(n,rows,k,weight,src,out,0,0);
    }

    // Reuse the start of the expansion buffer. The panel is small
    // enough for GEMM to consume its rows while they are still in L2.
    // Merge a short tail so cuBLAS does not switch to a tiny split-K GEMM.
    void projectRows(PackedRows packed, BF *src, BF *dst, int n, int panel, cudaStream_t s) {
        for (int first = 0; first < GDP;) {
            int rows = GDP - first < panel + panel / 2 ? GDP - first : panel;
            ExpandRows<<<rows, PackedRows::Blocks * 32, 0, s>>>(packed, first, projectScratch);
            gemm(n, rows, Hidden, projectScratch, src, dst + first, Hidden, GDP);
            first += rows;
        }
    }

    void preparePanels(PackedRows packed, Work w) {
        // Check one real GDP matrix on this device before graph capture.
        // Both output buffers and the status word are idle prefill scratch.
        static_assert(Selected * ExpertDim >= GDP && GDP % 32 == 0 && Hidden % 256 == 0);
        // SM12 measurements favor a smaller weight panel as the input
        // grows. Above a single chunk, use larger panels to keep the
        // weight working set in L2 without fragmenting the GEMM.
        constexpr int shapes[][2] = {{128, 6656}, {256, 5120}, {512, 4096}, {768, 2816},
                                     {1024, 2048}, {1280, 1664}, {1536, 1408},
                                     {7168, 6400}, {8192, 6144}, {9216, 6144}, {10240, 5632},
                                     {11264, 6400}, {12288, 6144}, {13312, 5632}, {14336, 9216},
                                     {15360, 5632}, {16384, 6144}};
        for (auto [n, panel] : shapes) {
            if (n > capacity || bucket(n) != n) continue;
            ProjectionProbe<<<n * Hidden / 256, 256, 0, main>>>(w.input);
            ExpandRows<<<GDP, PackedRows::Blocks * 32, 0, main>>>(packed, 0, projectScratch);
            gemm(n, GDP, Hidden, projectScratch, w.input, w.expertUp);
            projectRows(packed, w.input, w.projected, n, panel, main);
            check(cudaMemsetAsync(w.order, 0, sizeof(int), main));
            CheckProjection<<<n * GDP / 256, 256, 0, main>>>(w.expertUp, w.projected, w.order);
            int different;
            check(cudaMemcpyAsync(&different, w.order, sizeof(int), cudaMemcpyDeviceToHost, main));
            check(cudaStreamSynchronize(main));
            if (!different) projectPanels.emplace(n, panel);
        }
    }

    void overlap(BF *temp) {
        gdpScratch = temp;
        side.init();
        if (!temp) experts.init();
    }

    // The extra stream serves either a full-residency GDP projection
    // with its own scratch, or the single-device expert cache.
    bool streamExperts() const { return experts.stream; }

    bool combineSnapshot() const {
#if FASTLLM_NANO_SM7X == 75
        return streamExperts();
#else
        // Address-bound GEMM plans cannot replay at arbitrary tail offsets.
        return false;
#endif
    }

    ~Blas() {
        if (handle) cublasDestroy(handle);
    }

    void init(cudaStream_t s, Storage &gpu) {
        main=s;
#ifdef FASTLLM_NANO_SM7X
        engine.init(gpu, s);
#else
        constexpr size_t bytes = 32ull << 20;
        void *work = gpu.make<unsigned char>(bytes);
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(handle, s) == CUBLAS_STATUS_SUCCESS &&
                cublasSetWorkspace(handle, work, bytes) == CUBLAS_STATUS_SUCCESS, "cannot initialize cuBLAS");
#endif
    }

    template<class T>
    void gemm(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride = 0, int outStride = 0) {
        multiply(n, rows, k, weight, src, out, inStride, outStride);
    }
    template<class T>
    void multiply(int n, int rows, int k, BF *weight, BF *src, T *out, int inStride, int outStride) {
#ifdef FASTLLM_NANO_SM7X
        engine.multiply(n, rows, k, weight, src, out, inStride ? inStride : k, outStride ? outStride : rows);
#else
        float one = 1, zero = 0;
        const auto type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_16BF;
        int lhs = inStride ? inStride : k, dst = outStride ? outStride : rows;
        auto err = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one,
                                weight, CUDA_R_16BF, k, src, CUDA_R_16BF, lhs,
                                &zero, out, type, dst, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        require(err == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");
#endif
    }
};

struct PrefillBatch {
    static constexpr int SmallRows = 128;
#ifdef FASTLLM_NANO_SM7X
    // cuBLAS can change its reduction order even for large GEMMs.
    // Preserve the geometry of each prompt on SM7x.
    static constexpr bool SeparateProjections = true;
#else
    static constexpr bool SeparateProjections = false;
#endif
    struct Span {
        const Layer *layers;
        int *tokens, *position;
        int first, count, skip;
        int end() const { return skip + count; }
        Work view(Work w) const {
            Work row = w.row(first);
            row.tokens = tokens;
            row.position = position;
            // Attention tiles run serially and each starts at scratch row 0.
            row.scores = w.scores;
            row.parts = w.parts;
            return row;
        }
    } spans[4];
    int size = 0;
    bool small = false;
};

// Reuse the prewarmed single-request plans when joining GEMMs
// would change the reduction order. Offsets without their own graph
// reuse the fixed staging addresses regardless of earlier span lengths.
template<class T, class F>
inline void projectSpans(const PrefillBatch &batch, BF *src, int stride, T *out, int pitch,
                         BF *input, T *output, cudaStream_t s, F project, const Blas *plans = nullptr) {
    for (int j = 0; j < batch.size; ++j) {
        const auto &span = batch.spans[j];
        // SM7x graphs bind only the inner GEMM scratch, not these pointers.
        if (PrefillBatch::SeparateProjections || (plans && plans->direct(span.count, span.first))) {
            project(span.count, src + span.first * stride, out + span.first * pitch);
            continue;
        }
        check(cudaMemcpyAsync(input, src + span.first * stride, span.count * stride * sizeof(BF),
                              cudaMemcpyDeviceToDevice, s));
        project(span.count, input, output);
        check(cudaMemcpyAsync(out + span.first * pitch, output, span.count * pitch * sizeof(T),
                              cudaMemcpyDeviceToDevice, s));
    }
}

inline void denseRows(Blas &blas, Work w, int n, int rows, int k, BF *weight, BF *src, BF *out,
                      unsigned char *packed, cudaStream_t s, const PrefillBatch *batch) {
    // Constrained engines have no Lt workspace and reuse the retired expert plane.
    if (!weight && !blas.projectScratch) {
        require(packed, "missing dense weight");
        weight = w.expertUp;
        ExpandDense<<<rows * k / (8 * 256), 256, 0, s>>>(packed, weight, rows, k, 0, rows);
        packed = nullptr;
    }
    auto project = [&](int m, BF *in, BF *dst) { blas.dense(m, rows, k, weight, in, dst, packed, s); };
    // Once the mixer has consumed its projection, the same plane fits
    // the largest dense input and output, including GEMM bucket padding.
    static_assert(GDP >= Hidden + DenseDim && DenseDim >= Queries && DenseDim >= ExpertDim);
    auto *temp = w.projected + blas.capacity * k;
    if (batch) projectSpans(*batch, src, k, out, rows, w.projected, temp, s, project, &blas);
    else project(n, src, out);
}

inline void prefillShortcut(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const PrefillBatch *batch) {
    // A wider FP32 gate GEMM can change the reduction order and flip
    // top-10 routing. Replay each lane's original shape.
    // Both scratch planes are dead until the mixer projection below.
    auto gate = [&](int m, BF *in, float *out) { blas.gemm(m, Experts, Hidden, l.gateDown, in, out, 2 * Hidden); };
    auto down = [&](int m, BF *in, BF *out) {
        blas.gemm(m, Latent, Hidden, l.gateDown + Experts * Hidden, in, out, 2 * Hidden);
    };
    auto *temp = reinterpret_cast<BF *>(w.parts);
    if (batch && PrefillBatch::SeparateProjections) {
        projectSpans(*batch, w.shortcut, 2 * Hidden, w.router, Experts, w.projected, w.parts, s, gate);
        projectSpans(*batch, w.shortcut, 2 * Hidden, w.latent, Latent, w.projected, temp, s, down);
    } else if (batch) {
        // The gate and latent projections share one input. Reuse both
        // the staged rows and the output workspace in stream order.
        for (int j = 0; j < batch->size; ++j) {
            const auto &span = batch->spans[j];
            Work row = span.view(w);
            if (blas.direct(span.count, span.first)) {
                gate(span.count, row.shortcut, row.router);
                down(span.count, row.shortcut, row.latent);
                continue;
            }
            check(cudaMemcpyAsync(w.projected, row.shortcut, span.count * 2 * Hidden * sizeof(BF),
                                  cudaMemcpyDeviceToDevice, s));
            gate(span.count, w.projected, w.parts);
            check(cudaMemcpyAsync(row.router, w.parts, span.count * Experts * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s));
            down(span.count, w.projected, temp);
            check(cudaMemcpyAsync(row.latent, temp, span.count * Latent * sizeof(BF),
                                  cudaMemcpyDeviceToDevice, s));
        }
    } else {
        gate(n, w.shortcut, w.router);
        down(n, w.shortcut, w.latent);
    }
}

// Only the resident SM12 batch path uses wide tiles. Keep the existing
// staged and tensor-parallel kernels for all other expert placements.
inline void prefillExperts(const Blas &blas, Work w, Layer l, int n, int jobs, cudaStream_t s) {
    if (blas.directBatch) runWideExperts(w, l, jobs, s);
    else tensorExperts<true>(w, l, n, jobs, s);
}

inline void prefillMixer(Blas &blas, Work w, Layer l, int n, int end, cudaStream_t s,
                         const PrefillBatch *batch = nullptr, int layer = 0, TensorParallel *tp = nullptr,
                         int reserved = 0) {
    if (l.gateDown) prefillShortcut(blas, w, l, n, s, batch);
    if (l.state) {
        // The shortcut is ready. Group routes while the main stream
        // expands GDP panels, leaving the large GEMM first in the queue.
        const bool sortEarly = l.gateDown && blas.gdpScratch && blas.directBatch && batch && n >= 2048;
        if (sortEarly) {
            blas.side.fork(s, [&](cudaStream_t stream) {
                Router<<<n, Experts, 0, stream>>>(w, l);
                SortRoutes<<<1, Experts, 0, stream>>>(w, n * Selected, nullptr);
            });
        }
        auto input = [&](int m, BF *src, BF *out) {
#if FASTLLM_NANO_SM7X == 75
            if (l.splitGDP()) return tp->prefillProject(src, out, l, m, s);
            if (blas.streamExperts()) {
                // Match the three cuBLAS shapes used by the split projection.
                // Only W2 correction lists use this plane during GDP.
                static_assert(MaxPrefill * DenseDim >= Keys * Hidden + MaxPrefill * Selected * FixStride);
                auto slice = [&](int first, int rows) {
                    BF *weight;
                    if (l.packedProject.data) {
                        weight = w.sharedUp + MaxPrefill * DenseDim - rows * Hidden;
                        ExpandRows<<<rows, PackedRows::Blocks * 32, 0, s>>>(l.packedProject, first, weight);
                    } else weight = l.project + first * Hidden;
                    blas.gemm(m, rows, Hidden, weight, src, out + first, Hidden, GDP);
                };
                slice(0, Q);
                slice(Q, Keys);
                slice(Q + Keys, GDP - Q - Keys);
                return;
            }
#endif
            BF *weight = l.project;
            if (!weight && l.packedProject.data) {
                if (!blas.projectPanels.empty()) {
                    auto it = blas.projectPanels.find(m);
                    if (it != blas.projectPanels.end())
                        return blas.projectRows(l.packedProject, src, out, m, it->second, s);
                }
                weight = blas.projectScratch ? blas.projectScratch : w.sharedUp;
                ExpandRows<<<GDP, PackedRows::Blocks * 32, 0, s>>>(l.packedProject, 0, weight);
            }
            blas.gemm(m, GDP, Hidden, weight, src, out);
        };
        if (batch && PrefillBatch::SeparateProjections)
            projectSpans(*batch, w.input, Hidden, w.projected, GDP, nullptr, static_cast<BF *>(nullptr), s, input);
        else input(n, w.input, w.projected);
        {
            int tile = n;
#if FASTLLM_NANO_SM7X == 75
            if (reserved && size_t(blas.capacity - reserved) * Selected * ExpertDim * sizeof(BF) <
                            size_t(n) * Heads * sizeof(GdpInputs)) {
                // The GEMM weight buffer is dead between input and output
                // projections. Keep all experts in flight while scanning GDP.
                w.expertUp = reinterpret_cast<BF *>(blas.engine.a);
                tile = MatrixEngine::Elements * sizeof(half) / (Heads * sizeof(GdpInputs));
            } else
#endif
                w.expertUp += reserved * Selected * ExpertDim;
            if (l.gateDown && !sortEarly) Router<<<n, Experts, 0, s>>>(w, l);
            if (l.gateDown && blas.gdpScratch) {
                // Keep both expert projections on the routing stream. Their
                // scratch is disjoint from the recurrent scan below.
                blas.side.fork(s, [&](cudaStream_t stream) {
                    if (!sortEarly) SortRoutes<<<1, Experts, 0, stream>>>(w, n * Selected, nullptr);
                    prefillExperts(blas, w, l, n, maxJobs(n * Selected), stream);
                });
                w.expertUp = blas.gdpScratch;
            }
            GdpBatch gdp{};
            int lanes = batch ? batch->size : 1;
            auto prepare = [&](Work part, Layer local, int count) {
                PrepareGDP<<<dim3(Heads, count), 32 * (Steps + 1), 0, s>>>(part, local);
                AdvanceHistory<<<(Conv + 255) / 256, 256, 0, s>>>(part, local, count);
            };
            dim3 grid(Heads, V / RowsPerBlock, lanes);
            if (batch) {
                for (int j = 0; j < lanes; ++j) {
                    const auto &span = batch->spans[j];
                    Layer local = span.layers[layer];
                    Work part = w;
                    part.projected += span.first * GDP;
                    part.expertUp += span.first * Heads * (sizeof(GdpInputs) / sizeof(BF));
                    gdp.spans[j] = {local.state, span.first, span.count};
                    prepare(part, local, span.count);
                }
                if (lanes >= 3 && blas.directBatch) {
                    grid.y /= 2;
                    RecurrentGDP<2, 2><<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
                } else if (lanes == 4) RecurrentGDP<1><<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
                else RecurrentGDP<<<grid, RowsPerBlock * GdpLanes, 0, s>>>(w, l, n, gdp);
            } else {
                for (int i = 0; i < n; i += tile) {
                    Work part = w;
                    part.projected += i * GDP;
                    part.parts += i * Heads * V;
                    int count = std::min(tile, n - i);
                    prepare(part, l, count);
                    RecurrentGDP<<<grid, RowsPerBlock * GdpLanes, 0, s>>>(part, l, count, gdp);
                }
            }
            NormalizeHeads<true><<<dim3(Heads / 4, n), 128, 0, s>>>(w, l.oNorm);
        }
        auto output = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Hidden, Heads * V, l.output, in, out, Queries);
        };
        auto *temp = w.projected + blas.capacity * Queries;
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
            projectSpans(*batch, w.mix, Queries, w.update, Hidden, w.projected, temp, s, output);
        else output(n, w.mix, w.update);
    } else {
        PeerStream *peer = tp && !tp->staged ? tp : nullptr;
        auto qkv = [&](int m, BF *in, BF *out) { blas.gemm(m, QKV, Hidden, l.project, in, out, Hidden, GDP); };
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
            projectSpans(*batch, w.input, Hidden, w.projected, GDP, w.sharedUp, w.expertUp, s, qkv);
        else qkv(n, w.input, w.projected);
        // Short prompts only need the index keys. Longer spans query
        // their own index with the same projections as standalone Prefill.
        constexpr int key = QKV + 4 * Index;
        auto queries = [&](int m, BF *in, BF *out) {
            blas.gemm(m, 4 * Index, Hidden, l.project + QKV * Hidden, in, out + QKV, Hidden, GDP);
        };
        auto keys = [&](int m, BF *in, BF *out) {
            blas.gemm(m, Index + 4, Hidden, l.project + key * Hidden, in + Hidden,
                      out + key, 2 * Hidden, GDP);
        };
        static_assert(DenseDim >= 2 * Hidden && Selected * ExpertDim >= GDP);
        if (batch) {
            for (int j = 0; j < batch->size; ++j) {
                const auto &span = batch->spans[j];
                Work row = span.view(w);
                int last = span.end();
                if (PrefillBatch::SeparateProjections || blas.direct(span.count, span.first)) {
                    if (last > Top) queries(span.count, row.indexQ, row.projected);
                    keys(span.count, row.shortcut, row.projected);
                } else {
                    if (last > Top) {
                        check(cudaMemcpyAsync(w.sharedUp, row.indexQ, span.count * Hidden * sizeof(BF),
                                              cudaMemcpyDeviceToDevice, s));
                        queries(span.count, w.sharedUp, w.expertUp);
                    }
                    check(cudaMemcpyAsync(w.sharedUp, row.shortcut, span.count * 2 * Hidden * sizeof(BF),
                                          cudaMemcpyDeviceToDevice, s));
                    keys(span.count, w.sharedUp, w.expertUp);
                    int begin = last > Top ? QKV : key;
                    check(cudaMemcpy2DAsync(row.projected + begin, GDP * sizeof(BF), w.expertUp + begin, GDP * sizeof(BF),
                                            (Sparse - begin) * sizeof(BF), span.count, cudaMemcpyDeviceToDevice, s));
                }
                Layer local = span.layers[layer];
                local.routerBias = l.routerBias;
                sparseAttention(row, local, span.count, last, s, true, {}, peer);
            }
        } else {
            queries(n, w.indexQ, w.projected);
            keys(n, w.shortcut, w.projected);
            sparseAttention(w, l, n, end, s, true, {}, peer, blas.streamExperts() ? blas.capacity : 0, reserved);
        }
        denseRows(blas, w, n, Hidden, Queries, l.output, w.mix, w.update, l.out8, s, batch);
    }
}

inline void streamedExperts(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int slots,
                            bool concurrent = false) {
    Work up = w;
#if FASTLLM_NANO_SM7X == 75
    // Save the exact packed latent across waves. W2 correction lists and
    // the packed latent fit side by side until the shared FFN starts.
    static_assert(Selected * FixStride + LatentStride <= DenseDim);
    w.corrections = reinterpret_cast<short *>(w.sharedUp);
    static_assert(LatentStride <= Hidden);
    up.corrections = l.state ? reinterpret_cast<short *>(w.indexQ) : w.corrections + n * Selected * FixStride;
    packLatent(up, n, s);
#endif
    int wave = slots / 3;
    Expert *stage = nullptr;
    constexpr int minWave = 12;
    if (cache.hostRow && !cache.view.liveSlots && wave >= minWave && (!concurrent || l.state)) {
        BF *scratch = w.projected;
        size_t space = size_t(blas.capacity) * GDP;
        if (concurrent) {
            size_t used = size_t(n) * (Selected * ExpertDim + Heads * sizeof(GdpInputs) / sizeof(BF));
            space = size_t(blas.capacity) * Selected * ExpertDim;
            if (used <= space) {
                scratch = w.expertUp + used;
                space -= used;
            } else space = 0;
            const size_t scoreSpace = size_t(w.capacity) * ProjectionRows * sizeof(unsigned) / sizeof(BF);
            if (scoreSpace > space) {
                scratch = reinterpret_cast<BF *>(w.scores);
                space = scoreSpace;
            }
        }
        int available = int(space * sizeof(BF) / (2 * ExpertBytes));
        if (available >= minWave) {
            wave = std::min(wave, available);
            stage = reinterpret_cast<Expert *>(scratch + space - 2 * wave * ExpertBytes / sizeof(BF));
        }
    }
    auto compute = [&](int jobs) {
        runExperts(w, l, jobs, s, stage, false, up.corrections);
    };
    int rows = n * Selected;
    if (slots == Experts) {
        SortRoutes<<<1, Experts, 0, s>>>(w, rows, nullptr);
        return compute(maxJobs(rows));
    }
    // Leave room for the wave being consumed, the one being loaded,
    // and at most one wave of protected suffix hits.
    int limit = std::min(Experts, rows);
    SortRoutes<true><<<1, Experts, 0, s>>>(w, rows, cache.view.keyToSlot, cache.view.hitCount,
                                           cache.view.lastUsed, wave, stage ? wave : 0);
    auto load = [&](int first) {
        int offset = stage ? (first / wave % 2) * wave : -1;
        cache.plan(l, w.routes + first, std::min(wave, limit - first), s, offset);
        blas.side.fork(s, [&](cudaStream_t stream) { cache.fillRank(l, dim3(6), false, stream, stage); });
    };
    load(0);
    for (int first = 0; first < limit; first += wave) {
        int count = std::min(wave, limit - first);
        ExpertJobs<<<1, Experts, 0, s>>>(w, first, count);
        blas.side.join(s);
        if (first + wave < limit) load(first + wave);
        compute(maxJobs(rows, count));
    }
}

#if FASTLLM_NANO_SM7X == 75
// Keep the TP projection shapes, pitch, and GEMV tail. Changing the cuBLAS
// reduction geometry before routing can change the selected experts.
inline void localSplitFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const PrefillBatch *batch, int split) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
    // Spread each half over all spans before reusing the expert workspace.
    // Preserve the original GEMM shapes at each split and short tail.
    auto spans = [&](auto project) {
        auto part = [&](Work row, int count) {
            int main = count / TileN * TileN;
            if (main) project(row, main);
            if (main < count) project(row.row(main), count - main);
        };
        if (split) {
            part(w, split);
            part(w.row(split), n - split);
        } else if (batch) {
            for (int j = 0; j < batch->size; ++j) {
                auto &span = batch->spans[j];
                part(span.view(w), span.count);
            }
        } else part(w, n);
    };
    auto weight = [&](BF *src, const unsigned char *packed, int rows, int cols, int j) {
        if (!packed) return src + j * rows / 2 * cols;
        ExpandDense<<<rows * cols / (16 * 256), 256, 0, s>>>(packed, w.expertUp, rows, cols,
                                                              j * rows / 2, rows / 2);
        return w.expertUp;
    };
    for (int j = 0; j < 2; ++j) {
        BF *up = weight(l.up, l.up8, d, Hidden, j);
        spans([&](Work row, int m) {
            blas.gemm(m, d / 2, Hidden, up, row.input, row.sharedUp + j * d / 2, Hidden, DenseDim);
        });
    }
    PrepareDown<true, true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    for (int j = 0; j < 2; ++j) {
        BF *down = weight(l.down, l.down8, Hidden, d, j);
        spans([&](Work row, int m) {
            blas.gemm(m, Hidden / 2, d, down, row.sharedUp, row.update + j * Hidden / 2, DenseDim, Hidden);
        });
    }
    if (moe) spans([&](Work row, int m) { blas.gemm(m, Hidden, Latent, l.raise, row.latent, row.extra); });
}
#endif

inline void prefillFFN(Blas &blas, Work w, Layer l, int n, cudaStream_t s, const Cache &cache, int active,
                       TensorParallel *tp, const PrefillBatch *batch = nullptr, int split = 0, bool routed = false) {
    bool moe = l.gateDown != nullptr;
    int d = moe ? ExpertDim : DenseDim;
    if (blas.streamExperts()) {
        if (routed) blas.experts.join(s);
        else if (moe) streamedExperts(blas, w, l, n, s, cache, active);
#if FASTLLM_NANO_SM7X == 75
        return localSplitFFN(blas, w, l, n, s, batch, split);
#endif
    }
    bool early = moe && l.state && blas.gdpScratch;
    bool pipelined = moe && cache.canPipeline(l, n);
    if (moe && !early && !pipelined && !blas.streamExperts()) {
        bool hybrid = active < Experts;
        int routes = n * Selected;
        SortRoutes<<<1, Experts, 0, s>>>(w, routes, hybrid ? cache.view.keyToSlot : nullptr, cache.view.hitCount);
        int keys = std::min(routes, Experts);
        for (int first = 0; first < keys; first += active) {
            int count = std::min(active, keys - first);
            if (hybrid) {
                cache.ensure(l, w.sorted + first, count, s);
                GroupRoutes<<<1, Experts, 0, s>>>(w.sorted + first, count, w.jobs, w.numJobs);
            }
            int jobs = maxJobs(routes, count);
            if (tp) tp->experts<true>(w, l, n, jobs, s, first == 0);
            else prefillExperts(blas, w, l, n, jobs, s);
        }
    }
#if FASTLLM_NANO_SM7X == 75
    if (l.splitFFN()) {
        auto project = [&](Work row, int count) {
            if (moe) tp->sharedFFN<ExpertDim>(row, l, count, s);
            else tp->sharedFFN<DenseDim>(row, l, count, s);
        };
        if (batch) {
            for (int j = 0; j < batch->size; ++j)
                project(batch->spans[j].view(w), batch->spans[j].count);
        } else project(w, n);
        return;
    }
    // Packed experts borrow sharedUp through the end of W2.
    if (early) blas.side.join(s);
#endif
    denseRows(blas, w, n, d, Hidden, l.up, w.input, w.sharedUp, l.up8, s, batch);
#if FASTLLM_NANO_SM7X != 75
    if (early) blas.side.join(s);
#endif
    PrepareDown<true><<<dim3(d / 256 + int(moe), 1, n), 256, 0, s>>>(w, l.latentNorm);
    denseRows(blas, w, n, Hidden, d, l.down, w.sharedUp, w.update, l.down8, s, batch);
    if (moe) {
        auto raise = [&](int m, BF *in, BF *out) { blas.gemm(m, Hidden, Latent, l.raise, in, out); };
        if (batch && (batch->small || PrefillBatch::SeparateProjections))
            projectSpans(*batch, w.latent, Latent, w.extra, Hidden, w.sharedUp, w.projected, s, raise);
        else raise(n, w.latent, w.extra);
    }
}
} // namespace fastllm::mistral5
