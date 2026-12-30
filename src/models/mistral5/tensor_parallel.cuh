#pragma once

#include "batch.cuh"
#include "routes.cuh"
#include "weights.cuh"
#ifndef _WIN32
#include <nccl.h>
#endif
#include "peer.cuh"
#include <cstdio>
#include <type_traits>
#if FASTLLM_NANO_SM7X == 75
#include "matrix.h"
#endif

namespace fastllm::mistral5 {

// After the victims have finished, the sorted route table is immutable.
// A rank can build its own hit and miss lists without waiting on its peer.
__global__ void EmitJobs(Work w, int phase, Placement placement = {}, bool peer = false) {
    int i = threadIdx.x;
    __shared__ int total;
    if (!i) total = 0;
    __syncthreads();
    int slot = w.sorted[2 * Experts + i] - phase * Experts;
    if ((unsigned)slot < Experts && w.sorted[Experts + i]) {
        int id = placement.total ? placement.locate(slot) : slot;
        if ((id < 0) == peer)
            appendJobs(w.jobs, &total, peer ? ~id : id, w.sorted[i], w.sorted[Experts + i]);
    }
    __syncthreads();
    if (!i) *w.numJobs = total;
}

// Compact prefill jobs on each rank without duplicating the permutation.
__global__ void PlaceJobs(Work w, Placement placement, bool peer, const Job *input, const int *length) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    int count = *length;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        Job job = input[i];
        int id = placement.locate(job.expert);
        if ((id < 0) != peer) continue;
        job.expert = peer ? ~id : id;
        w.jobs[atomicAdd(&total, 1)] = job;
    }
    __syncthreads();
    if (!threadIdx.x) *w.numJobs = total;
}

template<bool Up, bool Peer>
__global__ void LocalExpert(Work w, const Expert *records, Placement placement) {
    int i = blockIdx.y;
    int id = placement.locate(w.routes[i]);
    if ((id < 0) != Peer) return;
    const auto &rec = records[Peer ? ~id : id];
    int row = rowId();
    if constexpr (Up) {
        float x = expertDot<Latent>(rec.w1, rec.s1, w.latent + i / Selected * Latent, row);
        if (!(threadIdx.x & 31)) w.expertUp[i * ExpertDim + row] = clampRelu2(x);
    } else {
        float x = expertDot<ExpertDim>(rec.w2, rec.s2, w.expertUp + i * ExpertDim, row);
        if (!(threadIdx.x & 31)) w.expertDown[i * Latent + row] = BF(x);
    }
}

// Keep up to four byte offsets in one word. Jobs grow from either end of
// the same preallocated array. The high half of numJobs counts misses.
constexpr int DecodeRoutes = 256;
template<bool Peer>
__global__ void DecodeJobs(Work w, Placement placement, int routes, const int *dest = nullptr,
                           const int *missCount = nullptr) {
    __shared__ int slots[DecodeRoutes], misses[DecodeRoutes], total, pending;
    int i = threadIdx.x;
    int count = missCount ? *missCount : 0;
    if (!i) total = pending = 0;
    if (i < routes) slots[i] = w.routes[i];
    if (i < count) misses[i] = dest[i];
    __syncthreads();
    if (i < routes) {
        int slot = slots[i], id = placement.locate(slot);
        if ((id < 0) == Peer) {
            int before = 0;
            for (int j = 0; j < i; ++j) before += slots[j] == slot;
            if (!(before % 4)) {
                unsigned offsets = i;
                int size = 1;
                for (int j = i + 1; j < routes && size < 4; ++j)
                    if (slots[j] == slot) offsets |= unsigned(j) << (8 * size++);
                bool wait = false;
                for (int j = 0; j < count; ++j) wait |= slot == misses[j];
                int job = wait ? routes - 1 - atomicAdd(&pending, 1) : atomicAdd(&total, 1);
                w.jobs[job] = {Peer ? ~id : id, size, int(offsets)};
            }
        }
    }
    __syncthreads();
    if (!i) *w.numJobs = total | (pending << 16);
}

template<bool Up, int N, bool SingleVerify>
__device__ __forceinline__ void decodeRows(Work w, const Expert &rec, Job job) {
    int row = rowId();
    constexpr int D = Up ? Latent : ExpertDim;
    int ids[N];
    const BF *inputs[N];
    float sum[N] = {};
#pragma unroll
    for (int t = 0; t < N; ++t) {
        ids[t] = (unsigned(job.first) >> (t < job.count ? 8 * t : 0)) & 255;
        inputs[t] = Up ? w.latent + ids[t] / Selected * D : w.expertUp + ids[t] * D;
    }
    expertRows<D, N, false, SingleVerify>(Up ? rec.w1 : rec.w2, Up ? rec.s1 : rec.s2, inputs, row, sum);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int t = 0; t < N; ++t) if (t < job.count) {
            if (Up) w.expertUp[ids[t] * ExpertDim + row] = clampRelu2(sum[t]);
            else w.expertDown[ids[t] * Latent + row] = BF(sum[t]);
        }
    }
}

template<bool Up, bool SingleVerify = false>
__global__ void DecodeExperts(Work w, const Expert *records, int back) {
    int count = (unsigned(*w.numJobs) >> (back ? 16 : 0)) & 65535;
    for (int i = blockIdx.y; i < count; i += gridDim.y) {
        Job job = w.jobs[back ? back - 1 - i : i];
        auto &rec = records[job.expert];
        if (job.count == 1) decodeRows<Up, 1, SingleVerify>(w, rec, job);
        else if (job.count == 2) decodeRows<Up, 2, SingleVerify>(w, rec, job);
        else decodeRows<Up, 4, SingleVerify>(w, rec, job);
    }
}

inline void runDecodeJobs(Work w, const Expert *records, int routes, cudaStream_t s, bool pending = false) {
    // A single W1 job already spans 1024 CTAs. Avoid launching the
    // worst-case grid twice per layer, especially for rare misses.
    int jobs = std::min(routes, pending ? 4 : 12);
    int back = pending ? routes : 0;
    DecodeExperts<true><<<dim3(ExpertDim / 4, jobs), 128, 0, s>>>(w, records, back);
    DecodeExperts<false><<<dim3(Latent / 4, jobs), 128, 0, s>>>(w, records, back);
}

template<bool Peer>
inline void decodeExperts(Work w, const Expert *records, Placement placement, int n, cudaStream_t s,
                          bool singleVerify = false) {
    int routes = n * Selected;
    if (n == 1 || routes > DecodeRoutes) {
        LocalExpert<true, Peer><<<dim3(ExpertDim / 4, routes), 128, 0, s>>>(w, records, placement);
        LocalExpert<false, Peer><<<dim3(Latent / 4, routes), 128, 0, s>>>(w, records, placement);
        return;
    }
    DecodeJobs<Peer><<<1, DecodeRoutes, 0, s>>>(w, placement, routes);
    if (singleVerify) {
        // Bound both grids while the mixer is active on the other stream.
        // Even W2 has 192 CTAs per job. Each grid strides over all jobs.
        constexpr int jobs = 6;
        DecodeExperts<true, true><<<dim3(ExpertDim / 4, jobs), 128, 0, s>>>(w, records, 0);
        DecodeExperts<false, true><<<dim3(Latent / 4, jobs), 128, 0, s>>>(w, records, 0);
    } else runDecodeJobs(w, records, routes, s);
}

__global__ void ReturnExperts(Work w, BF *dst) {
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    if (blockIdx.z >= job.count) return;
    int row = w.order[job.first + blockIdx.z];
    int offset = row * Latent + threadIdx.x * 8;
    *reinterpret_cast<uint4 *>(dst + offset) = *reinterpret_cast<const uint4 *>(w.expertDown + offset);
}

// A hybrid tile may contain only part of the prompt. Gather just its
// peer-owned routes, leaving earlier results and local rows untouched.
template<bool Grouped>
__global__ void GatherExperts(Work w, Placement p, const BF *remote) {
    int row = blockIdx.y, id;
    if constexpr (Grouped) {
        if (row >= *w.numJobs) return;
        const auto &job = w.jobs[row];
        if (blockIdx.z >= job.count) return;
        id = job.expert;
        row = w.order[job.first + blockIdx.z];
    } else id = w.routes[row];
    if (p.locate(id) >= 0) return;
    int offset = row * Latent + threadIdx.x * 8;
    *reinterpret_cast<uint4 *>(w.expertDown + offset) = *reinterpret_cast<const uint4 *>(remote + offset);
}

#ifndef _WIN32
inline void checkNccl(ncclResult_t status) {
    if (status != ncclSuccess)
        throw std::runtime_error(std::string("Nano TP NCCL: ") + ncclGetErrorString(status));
}
#endif

__global__ void PullRoutes(Work dst, Work src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * Selected) dst.routes[i] = src.routes[i];
    if (i < n * Latent / 8) reinterpret_cast<uint4 *>(dst.latent)[i] = reinterpret_cast<const uint4 *>(src.latent)[i];
}

#if FASTLLM_NANO_SM7X == 75
// Keep entire K rows on the peer. Concatenate Q and the remaining
// projections on the main GPU, scattering results into the normal GDP layout.
template <int N, bool Peer>
__global__ void ProjectGDP(Work w, Layer l) {
    int row = rowId();
    if constexpr (Peer) {
        if (l.packedKeys.data) return packedDot<N>(w.input, l.packedKeys, row, w.projected + row, Keys);
        dotRows<N, Hidden>(l.peerKeys + row * Hidden, w.input, Hidden, w.projected + row, Keys);
    } else if (row < GDP - Keys) {
        int out = row < Q ? row : row + Keys;
        if (l.packedProject.data) return packedDot<N>(w.input, l.packedProject, row, w.projected + out, GDP);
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
        denseDot<N, Hidden>(Peer ? l.peerUp : l.up, Peer ? l.peerUp8 : l.up8, r, Dim / 2,
                            input, Hidden, w.sharedUp + (Peer ? Dim / 2 : 0), DenseDim);
    } else if (r < Hidden / 2) {
        denseDot<N, Dim>(Peer ? l.peerDown : l.down, Peer ? l.peerDown8 : l.down8, r, Hidden / 2,
                         input, Peer ? Dim : DenseDim, w.update + (Peer ? Hidden / 2 : 0), Hidden);
    } else if constexpr (!Peer) {
        r -= Hidden / 2;
        dotRows<N, Latent>(l.raise + r * Latent, w.latent, Latent, w.extra + r, Hidden);
    }
}
#endif

struct TensorParallel : PeerStream {
    // The two communicators are private to this session. Neither rank
    // dereferences memory on the other GPU in NCCL mode.
#ifndef _WIN32
    ncclComm_t comm[2]{};
#endif
    // Both NCCL and pinned staging use rank-local expert and vocabulary buffers.
    bool staged = false, hostLink = false;
    unsigned char *bridge = nullptr;
    size_t linkBytes = 0;
    BF *send[2]{}, *recv[2]{};
    int *cachePlan = nullptr;
    int main;
    Storage storage;
    VocabHead head{};
    bool overlapDecode = false;
    bool compact = false;
    Job *localJobs = nullptr, *peerJobs = nullptr;
    int *localCount = nullptr, *peerCount = nullptr;
#if FASTLLM_NANO_SM7X == 75
    MatrixEngine peerGemm;
    MatrixEngine *ownerGemm = nullptr;
    BF *ownerScratch = nullptr;
    SideStream relay;
#endif
    SideStream transfers[2], resident[2];
    size_t available = 0;

    TensorParallel(int device, int other, int backend) : PeerStream(other), main(device) {
        require(backend >= 0 && backend <= 2, "invalid tensor parallel backend");
#ifdef _WIN32
        require(backend != 2, "NCCL is unavailable on Windows");
#endif
        if (backend == 2) {
            staged = true;
            return;
        }
        int a = 0, b = 0;
        check(cudaDeviceCanAccessPeer(&a, main, peer));
        check(cudaDeviceCanAccessPeer(&b, peer, main));
        if (a && b && enable(main, peer) && enable(peer, main)) return;
        require(backend != 1, "P2P requires bidirectional access; use --tp-backend auto");
        staged = true;
#ifdef _WIN32
        hostLink = true;
#else
        // NCCL may try the same rejected mapping on a nominally connected pair.
        hostLink = a && b;
#endif
        std::fprintf(stderr, "Nano TP2 transport=%s\n", hostLink ? "pinned host memory" : "NCCL");
    }
    TensorParallel(const TensorParallel &) = delete;
    ~TensorParallel() {
        int previous = main;
        cudaGetDevice(&previous);
#ifndef _WIN32
        for (auto c : comm) if (c) ncclCommDestroy(c);
#endif
        cudaSetDevice(peer);
#if FASTLLM_NANO_SM7X == 75
        relay.close();
        peerGemm.close();
#endif
        resident[1].close();
        transfers[1].close();
        if (stream) cudaStreamDestroy(stream);
        if (done) cudaEventDestroy(done);
        storage.clear();
        cudaSetDevice(main);
        resident[0].close();
        transfers[0].close();
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }

    static bool enable(int from, int to) {
        DeviceGuard guard(from);
        auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaSuccess) return true;
        if (status == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            return true;
        }
        if (status == cudaErrorPeerAccessUnsupported || status == cudaErrorTooManyPeers ||
            status == cudaErrorInvalidDevice || status == cudaErrorNotSupported || status == cudaErrorNotPermitted) {
            cudaGetLastError();
            return false;
        }
        check(status);
        return false;
    }

    void init(Checkpoint &ckpt, size_t budget, Storage &gpu) {
#ifndef _WIN32
        if (staged && !hostLink) {
            int ids[] = {main, peer};
            DeviceGuard restore(main);
            checkNccl(ncclCommInitAll(comm, 2, ids));
            check(cudaSetDevice(main));
        }
#endif
        localCount = gpu.make<int>(1);
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        DeviceGuard guard(peer);
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, peer));
        checkExpertTarget(prop.major * 10 + prop.minor);
        size_t total;
        check(cudaMemGetInfo(&available, &total));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        head = ckpt.vocabShard(storage, 1);
        if (staged) peerCount = storage.make<int>(1);
        work.numJobs = storage.make<int>(1);
#if FASTLLM_NANO_SM7X == 75
        // The peer gets all GDP key rows and half of each FFN matrix.
        // Preserve the original path on other architectures and small peers.
        cudaDeviceProp owner{};
        check(cudaGetDeviceProperties(&owner, main));
        if (!staged && owner.major == 7 && owner.minor == 5 && prop.major == 7 && prop.minor == 5) {
            size_t denseRows = 0;
            for (char c : Pattern) {
                if (c == 'M') denseRows += Keys;
                if (c == 'E') denseRows += ExpertDim;
                if (c == '-') denseRows += DenseDim;
            }
            size_t fixed = (denseRows * Hidden + 16 * Keys + 16 * DenseDim) * sizeof(BF);
            splitDense = (budget ? std::min(available, budget) : available) >= storage.bytes + fixed + (size_t(2) << 30);
        }
#endif
        // A compact miss also writes the victim back. Keep both directions
        // local to each rank, even on P2P with an unsplit dense backbone.
        cachePlan = storage.make<int>(2 * Experts + 1);
#if FASTLLM_NANO_SM7X == 75
        if (splitDense) {
            ckpt.split(storage);
            peerGemm.init(storage, stream);
            relay.init();
            static_assert(size_t(MaxPrefill) * Selected * FixStride <= 2 * MatrixEngine::Elements);
            work.corrections = reinterpret_cast<short *>(peerGemm.a);
        }
#endif
        if (!staged) {
            transfers[1].initTransfer();
            resident[1].init();
            DeviceGuard ownerDevice(main);
            transfers[0].initTransfer();
            resident[0].init();
        }
        // Up to four lanes, each with an initial token and three drafts.
        // Use separate inputs so an outstanding expert tile cannot alias
        // the shared FFN when verifying more than four rows.
        work.input = storage.make<BF>(splitDense ? 16 * DenseDim : 4 * Hidden);
        if (splitDense) work.projected = storage.make<BF>(16 * Keys);
    }

    // Use the same layout for the planner and for the final allocations.
    template<class Alloc>
    void workspace(Alloc &owner, Alloc &other, int chunk) {
        scratchRows = chunk;
        int routes = chunk * Selected;
        size_t plane = std::max(size_t(routes) * Latent, 4 * size_t(Vocab / 2) * sizeof(float) / sizeof(BF));
        if (staged) {
            linkBytes = plane * sizeof(BF);
            if constexpr (std::is_same_v<Alloc, Storage>) {
                if (hostLink) bridge = static_cast<unsigned char *>(owner.host(linkBytes).Host());
            }
            send[0] = owner.template make<BF>(plane);
            recv[0] = owner.template make<BF>(plane);
        }
        localJobs = owner.template make<Job>(maxJobs(routes));
        DeviceGuard guard(peer);
        if (staged) {
            peerJobs = other.template make<Job>(maxJobs(routes));
            send[1] = other.template make<BF>(plane);
            recv[1] = other.template make<BF>(plane);
        }
        work.latent = other.template make<BF>(chunk * Latent);
        // Decode receives route IDs, Prefill receives a permutation.
        work.routes = work.order = other.template make<int>(routes);
        work.jobs = other.template make<Job>(maxJobs(routes));
        work.expertUp = other.template make<BF>((compact && splitDense ? std::max(chunk, 1024) : chunk) * Selected * ExpertDim);
        // The peer produces either expert rows or vocabulary logits.
        // Both can write the return plane directly, including during capture.
        work.expertDown = staged ? send[1] : other.template make<BF>(routes * Latent);
    }

    struct Transfer {
        const void *src;
        void *dst;
        size_t bytes;
    };
    void exchange(cudaStream_t s, std::initializer_list<Transfer> transfers, int from = 0) {
        if (hostLink) {
            // The sender cannot reuse the pinned plane until the receiver has
            // consumed it. Both edges are stream dependencies, also in graphs.
            size_t offset = 0;
            {
                DeviceGuard guard(from ? peer : main);
                for (auto t : transfers) {
                    require(t.bytes <= linkBytes - offset, "TP staging overflow");
                    check(cudaMemcpyAsync(bridge + offset, t.src, t.bytes, cudaMemcpyDeviceToHost,
                                          from ? stream : s));
                    offset += t.bytes;
                }
            }
            if (from) finish(s); else begin(s);
            offset = 0;
            {
                DeviceGuard guard(from ? main : peer);
                for (auto t : transfers) {
                    check(cudaMemcpyAsync(t.dst, bridge + offset, t.bytes, cudaMemcpyHostToDevice,
                                          from ? s : stream));
                    offset += t.bytes;
                }
            }
            if (from) begin(s); else finish(s);
            return;
        }
        direct(s, transfers, from);
    }

    void direct(cudaStream_t s, std::initializer_list<Transfer> transfers, int a) {
#ifdef _WIN32
        throw std::runtime_error("NCCL is unavailable on Windows");
#else
        int b = 1 - a;
        checkNccl(ncclGroupStart());
        ncclResult_t error = ncclSuccess;
        for (auto t : transfers) {
            auto sent = ncclSend(t.src, t.bytes, ncclUint8, b, comm[a], a ? stream : s);
            auto received = ncclRecv(t.dst, t.bytes, ncclUint8, a, comm[b], b ? stream : s);
            if (sent != ncclSuccess) error = sent;
            if (received != ncclSuccess) error = received;
        }
        auto status = ncclGroupEnd();
        checkNccl(error);
        checkNccl(status);
#endif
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
        if (!staged) {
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
            part.logits = reinterpret_cast<float *>(send[1]);
            launch(part, head, stream, Vocab / 2);
        }
        launch(row, local, s, Vocab);
        constexpr size_t half = Vocab / 2 * sizeof(float);
        exchange(s, {{send[1], recv[0], n * half}}, 1);
        check(cudaMemcpy2DAsync(row.logits + Vocab / 2, 2 * half, recv[0], half,
                                half, n, cudaMemcpyDeviceToDevice, s));
        finish(s);
    }

    void copy(void *dst, const void *src, size_t bytes) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }

#if FASTLLM_NANO_SM7X == 75
    // Keep small P2P activation transfers on the same compute stream.
    void inputTile(BF *dst, const BF *src, int width, int stride, int n) {
        dim3 grid((width + 1023) / 1024, n);
        PullTile<<<grid, 128, 0, stream>>>(reinterpret_cast<uint4 *>(dst), reinterpret_cast<const uint4 *>(src),
                                           width / 8, stride / 8);
    }

    // In the mixer and shared FFN the previous routed tile is finished.
    // Peer inputs occupy the front of the same buffer. Keep a full shard
    // behind them, also for short spans and the last tile of a packed batch.
    template<int K, int Width>
    BF *peerScratch(int n) const {
        static_assert(1024 * Selected * ExpertDim >= (1024 + Width) * K);
        return work.expertUp + n * K;
    }

    template <int K, int Width>
    void peerTile(int n, const BF *x, int pitch, const BF *matrix, BF *out, int ld) {
        static_assert(K <= Selected * ExpertDim);
        BF *scratch = work.expertUp;
        inputTile(scratch, x, K, pitch, n);
        // The peer has room for a complete staging tile after the input
        // and expanded weights. Only pay for a transfer stream when a
        // following GEMM can overlap the copy of the previous tile.
        static_assert(2048 * (Selected * ExpertDim - K - Width) >= Width * K);
        if (n < 2048 || (n * Width <= MatrixEngine::Out && n * K <= MatrixEngine::Elements))
            return peerGemm.multiply(n, Width, K, matrix, scratch, out, K, ld);
        BF *stage = peerScratch<K, Width>(n) + Width * K;
        peerGemm.relayTo(n, Width, K, matrix, scratch, stage, out, ld, relay);
    }

    void prefillProject(BF *input, BF *out, Layer l, int n, cudaStream_t s) {
        auto project = [](PackedRows packed, BF *plain, BF *scratch, int rows, cudaStream_t stream) {
            if (!packed.data) return plain;
            ExpandRows<<<rows, PackedRows::Blocks * 32, 0, stream>>>(packed, 0, scratch);
            return scratch;
        };
        static_assert((GDP - Keys) * Hidden <= 1024 * Selected * ExpertDim);
        fork(s, [&] {
            BF *keys = project(l.packedKeys, l.peerKeys, peerScratch<Hidden, Keys>(n), Keys, stream);
            peerTile<Hidden, Keys>(n, input, Hidden, keys, out + Q, GDP);
        });
        auto weight = project(l.packedProject, l.project, ownerScratch, GDP - Keys, s);
        ownerGemm->multiply(n, Q, Hidden, weight, input, out, Hidden, GDP);
        ownerGemm->multiply(n, GDP - Q - Keys, Hidden, weight + Q * Hidden, input,
                            out + Q + Keys, Hidden, GDP);
        join(s);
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
            auto weight = [](BF *plain, const unsigned char *packed, BF *scratch, cudaStream_t stream) {
                if (!packed) return plain;
                ExpandDense<<<rows * k / (8 * 256), 256, 0, stream>>>(packed, scratch, rows, k, 0, rows);
                return scratch;
            };
            fork(s, [&] {
                auto matrix = weight(Up ? l.peerUp : l.peerDown, Up ? l.peerUp8 : l.peerDown8,
                                     peerScratch<k, rows>(j), stream);
                peerTile<k, rows>(j, x, pitch, matrix, y + rows, ld);
            });
            auto matrix = weight(Up ? l.up : l.down, Up ? l.up8 : l.down8, ownerScratch, s);
            ownerGemm->multiply(j, rows, k, matrix, x, y, pitch, ld);
            if constexpr (!Up && Dim == ExpertDim)
                ownerGemm->multiply(j, Hidden, Latent, l.raise, w.latent, w.extra, Latent, Hidden);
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

    template <int Dim, int N>
    void decodeFFN(Work w, Layer l, cudaStream_t s) {
        static_assert(N <= 16);
        ffnTile<N, Dim, true>(w, l, s);
        if (l.placement.total) waitExperts(s);
        PrepareDown<true, true><<<dim3(Dim / 256 + int(Dim == ExpertDim), 1, N), 256, 0, s>>>(w, l.latentNorm);
        ffnTile<N, Dim, false>(w, l, s);
    }

    template <int Dim>
    void sharedFFN(Work w, Layer l, int n, cudaStream_t s) {
        ffn<Dim, true>(w, l, n, s);
        PrepareDown<true, true><<<dim3(Dim / 256 + int(Dim == ExpertDim), 1, n), 256, 0, s>>>(w, l.latentNorm);
        ffn<Dim, false>(w, l, n, s);
    }
#endif

    template<class Fn>
    void onExpertStreams(cudaStream_t owner, Fn run) {
        check(cudaEventRecord(ready, owner));
        for (int d = 0; d < 2; ++d) {
            DeviceGuard guard(d ? peer : main);
            auto &lane = transfers[d];
            check(cudaStreamWaitEvent(lane.stream, ready));
            run(d != 0, lane.stream);
            check(cudaEventRecord(lane.done, lane.stream));
        }
    }

    void waitExperts(cudaStream_t s) const {
        for (const auto &lane : transfers) lane.join(s);
    }

    template<bool Peer, bool Grouped>
    void owned(Work w, Layer l, int n, int jobs, bool first, cudaStream_t s, int phase = 0) {
        const auto *records = Peer ? l.peerRecords : l.records;
        Work row = Peer ? work : w;
        if constexpr (Grouped) {
            if (Peer && first && !staged) {
                copy(row.latent, w.latent, size_t(n) * Latent * sizeof(BF));
                copy(row.order, w.order, size_t(n) * Selected * sizeof(int));
            }
            if (!Peer) {
                row.jobs = localJobs;
                row.numJobs = localCount;
                if (splitDense) row.corrections = reinterpret_cast<short *>(row.sharedUp);
            }
            if (phase) {
                row.sorted = w.sorted;
                EmitJobs<<<1, Experts, 0, s>>>(row, phase, l.placement, Peer);
            } else {
                PlaceJobs<<<1, Experts, 0, s>>>(row, l.placement, Peer, Peer && staged ? peerJobs : w.jobs,
                                              Peer && staged ? peerCount : w.numJobs);
            }
            if (Peer) l.records = l.peerRecords;
            tensorExperts<false>(row, l, n, jobs, s);
            if (Peer && !staged) ReturnExperts<<<dim3(1, jobs, TensorGroup), Latent / 8, 0, s>>>(row, w.expertDown);
        } else {
            if (Peer && !staged) {
                PullRoutes<<<(n * (Latent / 8) + 127) / 128, 128, 0, s>>>(row, w, n);
                row.expertDown = w.expertDown;
            }
            decodeExperts<Peer>(row, records, l.placement, n, s);
        }
    }

    template <bool Grouped>
    void experts(Work w, Layer l, int n, int jobs, cudaStream_t s, bool firstTile = true) {
        if (staged) {
            begin(s);
            Transfer inputs{w.latent, work.latent, size_t(n) * Latent * sizeof(BF)};
            if constexpr (Grouped) {
                Transfer count{w.numJobs, peerCount, sizeof(int)};
                Transfer tiles{w.jobs, peerJobs, jobs * sizeof(Job)};
                if (firstTile)
                    exchange(s, {inputs, count, tiles, {w.order, work.order, size_t(n) * Selected * sizeof(int)}});
                else exchange(s, {count, tiles});
            } else exchange(s, {inputs, {w.routes, work.routes, jobs * sizeof(int)}});
            {
                DeviceGuard guard(peer);
                owned<true, Grouped>(w, l, n, jobs, false, stream);
            }
            owned<false, Grouped>(w, l, n, jobs, false, s);
            exchange(s, {{work.expertDown, recv[0], size_t(n) * Selected * Latent * sizeof(BF)}}, 1);
            finish(s);
            GatherExperts<Grouped><<<dim3(1, jobs, Grouped ? TensorGroup : 1), Latent / 8, 0, s>>>(
                w, l.placement, recv[0]);
            return;
        }
        fork(s, [&] { owned<true, Grouped>(w, l, n, jobs, firstTile, stream); });
        owned<false, Grouped>(w, l, n, jobs, firstTile, s);
        join(s);
    }
};

} // namespace fastllm::mistral5
