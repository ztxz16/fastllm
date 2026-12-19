#pragma once

#include "batch.cuh"
#include "grouped.cuh"
#include "weights.cuh"
#include "sm75.cuh"
#include <nccl.h>

namespace fastllm::mistral5 {

// Each rank owns a range of output rows per routed matrix. Exchange
// complete BF16 activations between W1 and W2 so no partial dot product
// is rounded or reduced across devices.
template <bool Up, bool Grouped>
__global__ void ShardedExperts(Work w, Shard records, int stride, int first) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        groupedTile<Up>(w, records[job.expert * stride], job, first, Up ? records.up : records.down);
    } else {
        int row = rowId();
        const auto &rec = records[w.routes[i] * stride];
        if constexpr (Up) {
            float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + (i / Selected) * Latent, row);
            if (!(threadIdx.x & 31)) w.expertUp[i * ExpertDim + row + first] = clampRelu2(x);
        } else {
            float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + i * ExpertDim, row);
            if (!(threadIdx.x & 31)) w.expertDown[i * Latent + row + first] = BF(x);
        }
    }
}

template<int Dim, bool Grouped>
__global__ void ExchangeRows(Work w, BF *dst, const BF *src, int first, int count) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        if (blockIdx.z >= job.count) return;
        i = w.order[job.first + blockIdx.z];
    }
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= count) return;
    size_t offset = size_t(i) * Dim + first + col;
    *reinterpret_cast<uint4 *>(dst + offset) = *reinterpret_cast<const uint4 *>(src + offset);
}

inline void checkNccl(ncclResult_t status) {
    if (status != ncclSuccess)
        throw std::runtime_error(std::string("Nano TP NCCL: ") + ncclGetErrorString(status));
}

// A device kernel avoids queueing tiny cross-device copies behind
// outstanding PCIe reads in a captured graph.
template <class T>
__global__ void PullTile(T *dst, const T *src, int count, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[blockIdx.y * count + i] = src[blockIdx.y * stride + i];
}

__global__ void PullRoutes(Work dst, Work src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * Selected) dst.routes[i] = src.routes[i];
    if (i < n * Latent / 8) reinterpret_cast<uint4 *>(dst.latent)[i] = reinterpret_cast<const uint4 *>(src.latent)[i];
}

// Keep entire K rows on the peer. Concatenate Q and the remaining
// projections on the main GPU, scattering results into the normal GDP layout.
template <int N, bool Peer>
__global__ void ProjectGDP(Work w, Layer l) {
    int row = rowId();
    if constexpr (Peer) {
        dotRows<N, Hidden>(l.peerKeys + row * Hidden, w.input, Hidden, w.projected + row, Keys);
    } else if (row < GDP - Keys) {
        int out = row < Q ? row : row + Keys;
        dotRows<N, Hidden>(l.project + row * Hidden, w.input, Hidden, w.projected + out, GDP);
    } else {
        row -= GDP - Keys;
        const auto *weight = l.gateDown + row * Hidden;
        if (row < Experts)
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.router + row, Experts);
        else
            dotRows<N, Hidden>(weight, w.shortcut, 2 * Hidden, w.latent + row - Experts, Latent);
    }
}

__global__ void ReturnKeys(BF *dst, const BF *src) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col < Keys)
        *reinterpret_cast<uint4 *>(dst + blockIdx.y * GDP + Q + col) =
            *reinterpret_cast<const uint4 *>(src + blockIdx.y * Keys + col);
}

// The peer consumes just the input tile. Each warp writes one BF16
// result to its final address, including across the NVLink aperture.
template <int N, int Dim, bool Up, bool Peer>
__global__ void SplitFFN(Work w, Layer l, const BF *input) {
    int r = rowId();
    if constexpr (Up) {
        auto weight = Peer ? l.peerUp : l.up;
        dotRows<N, Hidden>(weight + r * Hidden, input, Hidden, w.sharedUp + (Peer ? Dim / 2 : 0) + r, DenseDim);
    } else if (r < Hidden / 2) {
        auto weight = Peer ? l.peerDown : l.down;
        dotRows<N, Dim>(weight + r * Dim, input, Peer ? Dim : DenseDim, w.update + (Peer ? Hidden / 2 : 0) + r, Hidden);
    } else if constexpr (!Peer) {
        r -= Hidden / 2;
        dotRows<N, Latent>(l.raise + r * Latent, w.latent, Latent, w.extra + r, Hidden);
    }
}

struct TensorParallel {
    // The two communicators are private to this session. Neither rank
    // dereferences memory on the other GPU in NCCL mode.
    ncclComm_t comm[2]{};
    int scratchRows = 0;
    int columns[2] = {TensorColumns, TensorColumns};
    bool nccl = false, splitDense = false;
    BF *send[2]{}, *recv[2]{};
    int *cachePlan = nullptr;
    float *headRows = nullptr;
    int main, peer;
    Storage storage;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    VocabHead head;
    Shard local, pool;
    MatrixEngine ownerGemm, peerGemm;
    struct TransferLane {
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        void init() {
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        }
        void close() {
            if (stream) cudaStreamDestroy(stream);
            if (done) cudaEventDestroy(done);
        }
    } transfers[2];
    Work work{};
    size_t available = 0;

    TensorParallel(int device, int other, int backend) : main(device), peer(other) {
        require(backend >= 0 && backend <= 2, "invalid tensor parallel backend");
        int a = 0, b = 0;
        if (backend != 2) {
            check(cudaDeviceCanAccessPeer(&a, main, peer));
            check(cudaDeviceCanAccessPeer(&b, peer, main));
        }
        require(backend != 1 || (a && b), "P2P requires bidirectional access; use --tp-backend nccl");
        nccl = !(a && b);
    }
    TensorParallel(const TensorParallel &) = delete;
    ~TensorParallel() {
        int previous = main;
        cudaGetDevice(&previous);
        for (auto c : comm) if (c) ncclCommDestroy(c);
        cudaSetDevice(peer);
        transfers[1].close();
        peerGemm.close();
        if (stream) cudaStreamDestroy(stream);
        if (done) cudaEventDestroy(done);
        storage.clear();
        cudaSetDevice(main);
        transfers[0].close();
        ownerGemm.close();
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }

    static void enable(int to) {
        auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status);
    }

    void init(Checkpoint &ckpt, int chunk, size_t budget, Storage &gpu) {
        scratchRows = chunk;
        const size_t plane = size_t(chunk) * Selected * (ExpertDim / 2);
        if (nccl) {
            int ids[] = {main, peer};
            DeviceGuard restore(main);
            checkNccl(ncclCommInitAll(comm, 2, ids));
            check(cudaSetDevice(main));
            send[0] = gpu.make<BF>(plane);
            recv[0] = gpu.make<BF>(plane);
            headRows = gpu.make<float>(4 * (Vocab / 2));
        } else enable(peer);

        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        DeviceGuard guard(peer);
        if (!nccl) enable(main);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, peer));
        require(prop.major * 10 + prop.minor >= 75, "TP peer requires SM75 or newer");
        size_t total;
        check(cudaMemGetInfo(&available, &total));
        if (budget) available = std::min(available, budget);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        head = ckpt.vocabShard(storage, 1, prop);
        if (nccl) {
            send[1] = storage.make<BF>(plane);
            recv[1] = storage.make<BF>(plane);
            work.logits = storage.make<float>(4 * (Vocab / 2));
        }
        work.latent = storage.make<BF>(chunk * Latent);
        // Decode receives route IDs, Prefill receives a permutation.
        // The peer consumes only one of these arrays in each projection.
        work.routes = work.order = storage.make<int>(chunk * Selected);
        work.jobs = storage.make<Job>(maxJobs(chunk * Selected));
        work.numJobs = storage.make<int>(1);
        work.expertUp = storage.make<BF>(chunk * Selected * ExpertDim);
        work.expertDown = storage.make<BF>(chunk * Selected * Latent);

        // The peer gets all GDP key rows and half of each FFN matrix.
        // Preserve the original path on other architectures and small peers.
        cudaDeviceProp owner{};
        check(cudaGetDeviceProperties(&owner, main));
        cudaFuncAttributes kernel{};
        check(cudaFuncGetAttributes(&kernel, TensorExpert<true>));
        require(kernel.ptxVersion >= (prop.major == 7 ? 75 : 80), "incompatible Nano CUDA build on TP peer");
        if (owner.major == 7) columns[0] = TuringColumns;
        if (prop.major == 7) columns[1] = TuringColumns;
        if (!nccl && owner.major == 7 && owner.minor == 5 && prop.major == 7 && prop.minor == 5) {
            size_t denseRows = 0;
            for (char c : ckpt.pattern) {
                if (c == 'M') denseRows += Keys;
                if (c == 'E') denseRows += ExpertDim;
                if (c == '-') denseRows += DenseDim;
            }
            size_t fixed = (denseRows * Hidden + 4 * (Keys + DenseDim)) * sizeof(BF);
            splitDense = available >= storage.bytes + fixed + (size_t(2) << 30);
        }
        if (nccl || splitDense) cachePlan = storage.make<int>(2 * Experts + 1);
        if (splitDense) {
            peerGemm.init(storage, stream);
            // Expert evaluation and dense projections never overlap on
            // the peer. Reload the affected workspace between phases.
            static_assert(size_t(MaxPrefill) * Selected * FixStride <= 2 * MatrixEngine::Elements);
            work.corrections = reinterpret_cast<short *>(peerGemm.a);
            transfers[1].init();
            DeviceGuard ownerDevice(main);
            transfers[0].init();
        }
        work.input = storage.make<BF>(4 * (splitDense ? DenseDim : Hidden));
        if (splitDense) work.projected = storage.make<BF>(4 * Keys);
    }

    // The main GPU also owns the dense layers and the KV pool. Choose
    // the split that fits the most complete slots across both ranks.
    // When capacity ties, keep W1 and W2 load proportional on each GPU.
    // NCCL currently uses fixed-size half-width exchange buffers.
    void balance(size_t mainBytes, size_t peerBytes, int limit) {
        if (!splitDense) return;
        auto capacity = [&](const Shard &a, const Shard &b) {
            return int(std::min({size_t(limit), mainBytes / a.bytes(), peerBytes / b.bytes()}));
        };
        int best = capacity(local, pool), skew = 0;
        if (best == limit) return;
        // Eight BF16 elements per vectorized row exchange.
        for (int up = 8; up < ExpertDim; up += 8) {
            for (int down = 8; down < Latent; down += 8) {
                Shard a{nullptr, up, down}, b{nullptr, ExpertDim - up, Latent - down};
                int fit = capacity(a, b);
                int delta = std::abs(up * Latent - down * ExpertDim);
                if (fit > best || (fit == best && delta < skew)) {
                    local = a;
                    pool = b;
                    best = fit;
                    skew = delta;
                }
            }
        }
    }

    void allocate(size_t records) {
        DeviceGuard guard(peer);
        pool.data = storage.make<unsigned char>(records * pool.bytes());
    }

    // Submit matching sends/receives together from the single host worker.
    // Always close the group, including when one operation fails validation.
    struct Transfer {
        const void *src;
        void *dst;
        size_t bytes;
        int from = 0;
    };
    void exchange(cudaStream_t s, std::initializer_list<Transfer> transfers) {
        checkNccl(ncclGroupStart());
        ncclResult_t error = ncclSuccess;
        for (auto t : transfers) {
            int a = t.from, b = 1 - a;
            auto sent = ncclSend(t.src, t.bytes, ncclUint8, b, comm[a], a ? stream : s);
            auto received = ncclRecv(t.dst, t.bytes, ncclUint8, a, comm[b], b ? stream : s);
            if (sent != ncclSuccess) error = sent;
            if (received != ncclSuccess) error = received;
        }
        auto status = ncclGroupEnd();
        checkNccl(error);
        checkNccl(status);
    }

    void begin(cudaStream_t s) {
        check(cudaEventRecord(ready, s));
        DeviceGuard guard(peer);
        check(cudaStreamWaitEvent(stream, ready));
    }

    void finish(cudaStream_t s) {
        {
            DeviceGuard guard(peer);
            check(cudaEventRecord(done, stream));
        }
        join(s);
    }

    template<class Fn>
    void vocabulary(Work row, VocabHead local, int n, cudaStream_t s, Fn launch) {
        Work part = row;
        part.input = work.input;
        size_t bytes = size_t(n) * Hidden * sizeof(BF);
        if (!nccl) {
            fork(s, [&] {
                part.logits += Vocab / 2;
                copy(part.input, row.input, bytes);
                launch(part, head, stream, Vocab);
            });
            launch(row, local, s, Vocab);
            join(s);
            return;
        }
        begin(s);
        exchange(s, {{row.input, work.input, bytes}});
        {
            DeviceGuard guard(peer);
            part.logits = work.logits;
            launch(part, head, stream, Vocab / 2);
        }
        launch(row, local, s, Vocab);
        constexpr size_t half = Vocab / 2 * sizeof(float);
        exchange(s, {{work.logits, headRows, n * half, 1}});
        check(cudaMemcpy2DAsync(row.logits + Vocab / 2, 2 * half, headRows, half,
                                half, n, cudaMemcpyDeviceToDevice, s));
        finish(s);
    }

    // Event edges join the second stream back into the owner's CUDA graph.
    template<class Fn>
    void fork(cudaStream_t owner, Fn fn) {
        begin(owner);
        DeviceGuard guard(peer);
        fn();
        check(cudaEventRecord(done, stream));
    }

    void join(cudaStream_t owner) { check(cudaStreamWaitEvent(owner, done)); }

    void copy(void *dst, const void *src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // Keep small P2P activation transfers on the same compute stream.
    void inputTile(BF *dst, const BF *src, int width, int stride, int n) {
        dim3 grid((width + 1023) / 1024, n);
        PullTile<<<grid, 128, 0, stream>>>(reinterpret_cast<uint4 *>(dst), reinterpret_cast<const uint4 *>(src),
                                           width / 8, stride / 8);
    }

    // The peer's routed intermediate is dead during the mixer and shared FFN.
    template <int K, int Width>
    void peerTile(int n, const BF *x, int pitch, const BF *matrix, BF *out, int ld) {
        static_assert(K <= Selected * ExpertDim);
        BF *scratch = work.expertUp;
        inputTile(scratch, x, K, pitch, n);
        // Stream the final converted values straight into the peer's
        // disjoint output columns. The owner waits before consuming them.
        peerGemm.project<K>(n, Width, matrix, scratch, K, out, ld);
    }

    void prefillProject(Work w, Layer l, int n, cudaStream_t s) {
        int whole = n / TileN * TileN;
        if (whole) {
            fork(s, [&] { peerTile<Hidden, Keys>(whole, w.input, Hidden, l.peerKeys, w.projected + Q, GDP); });
            ownerGemm.project<Hidden>(whole, Q, l.project, w.input, Hidden, w.projected, GDP);
            ownerGemm.project<Hidden>(whole, GDP - Q - Keys, l.project + Q * Hidden, w.input, Hidden,
                                      w.projected + Q + Keys, GDP);
            if (l.gateDown) {
                ownerGemm.project<Hidden>(whole, Experts, l.gateDown, w.shortcut, 2 * Hidden, w.router, Experts);
                ownerGemm.project<Hidden>(whole, Latent, l.gateDown + Experts * Hidden, w.shortcut, 2 * Hidden,
                                          w.latent, Latent);
            }
            join(s);
        }
        int i = whole;
        for (; i + 4 <= n; i += 4) project<4>(w.row(i), l, s);
        for (; i < n; ++i) project<1>(w.row(i), l, s);
    }

    template <int N>
    void project(Work row, Layer l, cudaStream_t s) {
        fork(s, [&] {
            inputTile(work.input, row.input, Hidden, Hidden, N);
            ProjectGDP<N, true><<<Keys / 4, 128, 0, stream>>>(work, l);
            ReturnKeys<<<dim3((Keys + 1023) / 1024, N), 128, 0, stream>>>(row.projected, work.projected);
        });
        int rows = GDP - Keys + (l.gateDown ? Experts + Latent : 0);
        ProjectGDP<N, false><<<rows / 4, 128, 0, s>>>(row, l);
        join(s);
    }

    template <int N, int Dim, bool Up>
    void ffnTile(Work row, Layer l, cudaStream_t s) {
        constexpr int width = Up ? Hidden : Dim;
        constexpr int rows = (Up ? Dim : Hidden) / 2;
        constexpr int extra = !Up && Dim == ExpertDim ? Hidden : 0;
        auto input = Up ? row.input : row.sharedUp;
        fork(s, [&] {
            inputTile(work.input, input, width, Up ? Hidden : DenseDim, N);
            SplitFFN<N, Dim, Up, true><<<rows / 4, 128, 0, stream>>>(row, l, work.input);
        });
        SplitFFN<N, Dim, Up, false><<<(rows + extra) / 4, 128, 0, s>>>(row, l, input);
        join(s);
    }

    template <int Dim, bool Up>
    void ffn(Work w, Layer l, int n, cudaStream_t s) {
        int j = n / TileN * TileN;
        if (j) {
            constexpr int k = Up ? Hidden : Dim, rows = (Up ? Dim : Hidden) / 2;
            constexpr int pitch = Up ? Hidden : DenseDim, ld = Up ? DenseDim : Hidden;
            BF *x = Up ? w.input : w.sharedUp, *y = Up ? w.sharedUp : w.update;
            fork(s, [&] { peerTile<k, rows>(j, x, pitch, Up ? l.peerUp : l.peerDown, y + rows, ld); });
            ownerGemm.project<k>(j, rows, Up ? l.up : l.down, x, pitch, y, ld);
            if constexpr (!Up && Dim == ExpertDim)
                ownerGemm.project<Latent>(j, Hidden, l.raise, w.latent, Latent, w.extra, Hidden);
            join(s);
        }
        for (; j + 4 <= n; j += 4) ffnTile<4, Dim, Up>(w.row(j), l, s);
        // Reuse each weight row across short verification windows too.
        switch (n - j) {
            case 3: ffnTile<3, Dim, Up>(w.row(j), l, s); break;
            case 2: ffnTile<2, Dim, Up>(w.row(j), l, s); break;
            case 1: ffnTile<1, Dim, Up>(w.row(j), l, s); break;
        }
    }

    template <int Dim>
    void sharedFFN(Work w, Layer l, int n, cudaStream_t s) {
        ffn<Dim, true>(w, l, n, s);
        PrepareDown<true, true><<<dim3(Dim / 256 + int(Dim == ExpertDim), 1, n), 256, 0, s>>>(w, l.latentNorm);
        ffn<Dim, false>(w, l, n, s);
    }

    // Compact strided output halves for NCCL, preserving the BF16 values.
    // A hybrid tile writes a subset of slots. Earlier rows stay intact on
    // both ranks, so the last gather includes every tile of the layer.
    template<bool Up, bool Grouped>
    void ncclProjection(Work w, Layer l, int n, int jobs, cudaStream_t s) {
        constexpr int width = Up ? ExpertDim : Latent;
        constexpr size_t half = width / 2 * sizeof(BF);
        const int rows = n * Selected;
        auto project = [&](int rank, Work r, cudaStream_t target) {
            ShardedExperts<Up, Grouped><<<dim3(width / (Grouped ? 2 * columns[rank] : 8), jobs), 128, 0, target>>>(
                r, rank ? l.peerShard : l.localShard, l.expertStride, rank * (width / 2));
            if (Up || rank) {
                BF *src = Up ? r.expertUp : r.expertDown;
                check(cudaMemcpy2DAsync(send[rank], half, src + rank * (width / 2),
                                        2 * half, half, rows, cudaMemcpyDeviceToDevice, target));
            }
        };
        project(0, w, s);
        {
            DeviceGuard guard(peer);
            project(1, work, stream);
        }
        if constexpr (Up) {
            exchange(s, {{send[0], recv[1], rows * half}, {send[1], recv[0], rows * half, 1}});
            DeviceGuard guard(peer);
            check(cudaMemcpy2DAsync(work.expertUp, 2 * half, recv[1], half,
                                    half, rows, cudaMemcpyDeviceToDevice, stream));
        } else exchange(s, {{send[1], recv[0], rows * half, 1}});
        auto dst = Up ? w.expertUp : w.expertDown;
        check(cudaMemcpy2DAsync(dst + width / 2, 2 * half, recv[0], half,
                                half, rows, cudaMemcpyDeviceToDevice, s));
    }

    template <bool Grouped>
    void experts(Work w, Layer l, int n, int jobs, cudaStream_t s, bool mixer = false, bool firstTile = true) {
        if (nccl) {
            begin(s);
            Transfer inputs{w.latent, work.latent, size_t(n) * Latent * sizeof(BF)};
            if constexpr (Grouped)
                exchange(s, {inputs, {w.numJobs, work.numJobs, sizeof(int)},
                             {w.jobs, work.jobs, jobs * sizeof(Job)},
                             {w.order, work.order, size_t(n) * Selected * sizeof(int)}});
            else exchange(s, {inputs, {w.routes, work.routes, jobs * sizeof(int)}});
            ncclProjection<true, Grouped>(w, l, n, jobs, s);
            ncclProjection<false, Grouped>(w, l, n, jobs, s);
            finish(s);
            return;
        }
        const auto &a = l.localShard, &b = l.peerShard;
        if (Grouped && splitDense) w.corrections = reinterpret_cast<short *>(w.sharedUp);
        auto cols = [&](int n, int rank) { return Grouped ? (n + columns[rank] - 1) / columns[rank] : n / 4; };
        dim3 up(cols(a.up, 0), jobs), down(cols(a.down, 0), jobs);
        dim3 peerUp(cols(b.up, 1), jobs), peerDown(cols(b.down, 1), jobs);
        dim3 exchange((std::max(a.up, b.up) + 1023) / 1024, jobs, Grouped ? TensorGroup : 1);
        dim3 gather(1, jobs, Grouped ? TensorGroup : 1);
        fork(s, [&] {
            if constexpr (Grouped) {
                if (firstTile) {
                    copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                    copy(work.order, w.order, size_t(n) * Selected * sizeof(int));
                }
                copy(work.jobs, w.jobs, jobs * sizeof(Job));
                copy(work.numJobs, w.numJobs, sizeof(int));
            } else if (splitDense) {
                PullRoutes<<<(n * (Latent / 8) + 127) / 128, 128, 0, stream>>>(work, w, n);
            } else {
                copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                copy(work.routes, w.routes, jobs * sizeof(int));
            }
            if (Grouped && splitDense) PackLatent<<<n, Latent / 8, 0, stream>>>(work);
            ShardedExperts<true, Grouped><<<peerUp, 128, 0, stream>>>(work, b, l.expertStride, a.up);
            ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, stream>>>(work, w.expertUp, work.expertUp, a.up, b.up);
        });
        // Once the routing plan is known, neither W1 shard depends on
        // the output projection. Fuse the local shard and run both ranks.
        if (Grouped && splitDense) PackLatent<<<n, Latent / 8, 0, s>>>(w);
        if (mixer) {
            int blocks = (Hidden + Selected * a.up) / 4;
            if (l.state)
                OutputAndExperts<Heads * V, true><<<blocks, 128, 0, s>>>(w, l);
            else
                OutputAndExperts<Queries, true><<<blocks, 128, 0, s>>>(w, l);
        } else
            ShardedExperts<true, Grouped><<<up, 128, 0, s>>>(w, a, l.expertStride, 0);
        ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, s>>>(w, work.expertUp, w.expertUp, 0, a.up);
        join(s);
        fork(s, [&] {
            if (Grouped && splitDense) IndexTiny<<<jobs, 256, 0, stream>>>(work);
            ShardedExperts<false, Grouped><<<peerDown, 128, 0, stream>>>(work, b, l.expertStride, a.down);
            ExchangeRows<Latent, Grouped>
                <<<gather, 128, 0, stream>>>(work, w.expertDown, work.expertDown, a.down, b.down);
        });
        if (Grouped && splitDense) IndexTiny<<<jobs, 256, 0, s>>>(w);
        ShardedExperts<false, Grouped><<<down, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        join(s);
    }
};

} // namespace fastllm::mistral5
