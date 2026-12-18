#pragma once

#include "grouped.cuh"
#include "weights.cuh"
#include <nccl.h>

namespace fastllm::mistral5 {

// Both ranks own half the output rows of every routed matrix. Exchange
// complete BF16 activations between W1 and W2 so no partial dot product
// is rounded or reduced across devices.
template<bool Up, bool Grouped>
__global__ void ShardedExperts(Work w, const Shard *records, int stride, int first) {
    int i = blockIdx.y;
    if constexpr (Grouped) {
        if (i >= *w.numJobs) return;
        const auto &job = w.jobs[i];
        groupedTile<Up>(w, records[job.expert * stride], job, first);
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

struct TensorParallel {
    // The two communicators are private to this session. Neither rank
    // dereferences memory on the other GPU in NCCL mode.
    ncclComm_t comm[2]{};
    bool nccl = false;
    BF *send[2]{}, *recv[2]{};
    int *cachePlan = nullptr;
    float *headRows = nullptr;
    int main, peer;
    Storage storage;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    BF *head = nullptr;
    Shard *pool = nullptr;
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
        if (stream) cudaStreamDestroy(stream);
        if (done) cudaEventDestroy(done);
        storage.clear();
        cudaSetDevice(main);
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }

    static void enable(int to) {
        auto status = cudaDeviceEnablePeerAccess(to, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status);
    }

    void init(Checkpoint &ckpt, int chunk, size_t budget, Storage &gpu) {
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
        require(prop.major >= 8, "TP peer requires SM80 or newer");
        size_t total;
        check(cudaMemGetInfo(&available, &total));
        if (budget) available = std::min(available, budget);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        head = ckpt.vocabShard(storage, 1);
        if (nccl) {
            send[1] = storage.make<BF>(plane);
            recv[1] = storage.make<BF>(plane);
            work.logits = storage.make<float>(4 * (Vocab / 2));
            cachePlan = storage.make<int>(2 * Experts + 1);
        }
        work.input = storage.make<BF>(4 * Hidden);
        work.latent = storage.make<BF>(chunk * Latent);
        // Decode receives route IDs, Prefill receives a permutation.
        // The peer consumes only one of these arrays in each projection.
        work.routes = work.order = storage.make<int>(chunk * Selected);
        work.jobs = storage.make<Job>(maxJobs(chunk * Selected));
        work.numJobs = storage.make<int>(1);
        work.expertUp = storage.make<BF>(chunk * Selected * ExpertDim);
        work.expertDown = storage.make<BF>(chunk * Selected * Latent);
    }

    void allocate(size_t records) {
        DeviceGuard guard(peer);
        pool = storage.make<Shard>(records);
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
    void vocabulary(Work row, BF *local, int n, cudaStream_t s, Fn launch) {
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

    // Compact strided output halves for NCCL, preserving the BF16 values.
    // A hybrid tile writes a subset of slots. Earlier rows stay intact on
    // both ranks, so the last gather includes every tile of the layer.
    template<bool Up, bool Grouped>
    void ncclProjection(Work w, Layer l, int n, int jobs, cudaStream_t s) {
        constexpr int width = Up ? ExpertDim : Latent;
        constexpr size_t half = width / 2 * sizeof(BF);
        const int rows = n * Selected;
        auto project = [&](int rank, Work r, cudaStream_t target) {
            ShardedExperts<Up, Grouped><<<dim3(width / (Grouped ? 2 * TensorColumns : 8), jobs), 128, 0, target>>>(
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

    template<bool Grouped>
    void experts(Work w, Layer l, int n, int jobs, cudaStream_t s) {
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
        constexpr int columns = Grouped ? 2 * TensorColumns : 8;
        dim3 up(ExpertDim / columns, jobs), down(Latent / columns, jobs);
        dim3 exchange(ExpertDim / 2 / (128 * 8), jobs, Grouped ? TensorGroup : 1);
        dim3 gather(1, jobs, Grouped ? TensorGroup : 1);
        fork(s, [&] {
            copy(work.latent, w.latent, size_t(n) * Latent * sizeof(BF));
            if constexpr (Grouped) {
                copy(work.order, w.order, size_t(n) * Selected * sizeof(int));
                copy(work.jobs, w.jobs, jobs * sizeof(Job));
                copy(work.numJobs, w.numJobs, sizeof(int));
            } else copy(work.routes, w.routes, jobs * sizeof(int));
            ShardedExperts<true, Grouped><<<up, 128, 0, stream>>>(work, l.peerShard, l.expertStride, ExpertDim / 2);
            ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, stream>>>(
                work, w.expertUp, work.expertUp, ExpertDim / 2, ExpertDim / 2);
        });
        ShardedExperts<true, Grouped><<<up, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        ExchangeRows<ExpertDim, Grouped><<<exchange, 128, 0, s>>>(w, work.expertUp, w.expertUp, 0, ExpertDim / 2);
        join(s);
        fork(s, [&] {
            ShardedExperts<false, Grouped><<<down, 128, 0, stream>>>(work, l.peerShard, l.expertStride, Latent / 2);
            ExchangeRows<Latent, Grouped><<<gather, 128, 0, stream>>>(
                work, w.expertDown, work.expertDown, Latent / 2, Latent / 2);
        });
        ShardedExperts<false, Grouped><<<down, 128, 0, s>>>(w, l.localShard, l.expertStride, 0);
        join(s);
    }
};

} // namespace fastllm::mistral5
