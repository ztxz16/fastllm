#include "parallel/cuda_runtime.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/multicuda/ncclsubmitrendezvous.h"
#include "executor.h"
#include "fastllm-cuda.cuh"
#include <cuda_runtime.h>
#include <nccl.h>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>

namespace fastllm { namespace parallel {
namespace {
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void Check(ncclResult_t status) {
    if (status != ncclSuccess) throw std::runtime_error(ncclGetErrorString(status));
}
ncclDataType_t Type(ScalarType type) {
    switch (type) {
        case ScalarType::Byte: return ncclUint8;
        case ScalarType::Float16: return ncclHalf;
        case ScalarType::BFloat16: return ncclBfloat16;
        case ScalarType::Float32: return ncclFloat32;
        case ScalarType::Int32: return ncclInt32;
    }
    throw std::invalid_argument("unsupported collective dtype");
}
size_t Bytes(size_t count, size_t width) {
    if (width && count > std::numeric_limits<size_t>::max() / width)
        throw std::overflow_error("parallel buffer size overflow");
    return count * width;
}
std::atomic<uint64_t> nextGeneration{1};
std::mutex leaseMutex;
std::set<int> leasedDevices;
thread_local const void *activeRuntime = nullptr;
thread_local int activeRank = -1;

__global__ void CopyRowField(const unsigned char *source, unsigned char *dest,
        const int *indices, int rows, size_t width, size_t sourceStride, size_t destStride) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(rows) * width; i += size_t(gridDim.x) * blockDim.x) {
        const size_t row = i / width, column = i % width;
        dest[row * destStride + column] = source[size_t(indices ? indices[row] : row) * sourceStride + column];
    }
}
// Each warp copies a contiguous piece of one row. Strides are in uint4s.
__global__ void CopyRowFieldAligned(const uint4 *source, uint4 *dest, const int *indices,
        int rows, size_t width, size_t sourceStride, size_t destStride) {
    const size_t first = size_t(blockIdx.x) * 128 + threadIdx.x;
    for (size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y; row < size_t(rows);
         row += size_t(gridDim.y) * blockDim.y) {
        const size_t srcRow = indices ? indices[row] : row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t col = first + i * 32;
            if (col < width)
                dest[row * destStride + col] = source[srcRow * sourceStride + col];
        }
    }
}
void CopyField(const void *source, void *dest, const int *indices, int rows,
               size_t width, size_t sourceStride, size_t destStride) {
    const size_t bytes = Bytes(rows, width);
    if (!bytes) return;
    if (!indices && width == sourceStride && width == destStride) {
        Check(cudaMemcpyAsync(dest, source, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        return;
    }
    if (width >= 256 && width <= size_t(std::numeric_limits<int>::max()) &&
        ((uintptr_t(source) | uintptr_t(dest) | width | sourceStride | destStride) & 15) == 0) {
        const size_t vectors = width / sizeof(uint4);
        dim3 grid((vectors + 127) / 128, std::min<size_t>((size_t(rows) + 3) / 4, 65535));
        CopyRowFieldAligned<<<grid, dim3(32, 4), 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(source), static_cast<uint4 *>(dest), indices, rows,
            vectors, sourceStride / sizeof(uint4), destStride / sizeof(uint4));
        Check(cudaGetLastError());
        return;
    }
    CopyRowField<<<std::min<size_t>((bytes + 255) / 256, 4096), 256, 0, cudaStreamPerThread>>>(
        static_cast<const unsigned char *>(source), static_cast<unsigned char *>(dest),
        indices, rows, width, sourceStride, destStride);
    Check(cudaGetLastError());
}

// Contiguous uint4 fields share one row permutation and one collective record.
// Pass addresses by value so a graph replay depends only on the device row map.
struct RowRecord4 {
    uint4 *field[4];
    int units[4], firstBlock[5], offsets[4], stride;
};

template<bool Pack>
__global__ void TransferRowRecord4(RowRecord4 record, uint4 *buffer, const int *indices, int validRows) {
    const int row = blockIdx.y;
    const int f = (blockIdx.x >= record.firstBlock[1]) + (blockIdx.x >= record.firstBlock[2]) +
                  (blockIdx.x >= record.firstBlock[3]);
    const int column = (int(blockIdx.x) - record.firstBlock[f]) * blockDim.x + threadIdx.x;
    if (column >= record.units[f]) return;
    const size_t fieldIndex = size_t(row) * record.units[f] + column;
    const int packedRow = Pack ? row : indices[row];
    const size_t packedIndex = size_t(packedRow) * record.stride + record.offsets[f] + column;
    if constexpr (Pack) {
        buffer[packedIndex] = row < validRows ? record.field[f][fieldIndex] : make_uint4(0, 0, 0, 0);
    } else {
        record.field[f][fieldIndex] = buffer[packedIndex];
    }
}

template<bool Pack>
bool TransferFourFields(const CudaRowTransfer::Field *fields, size_t count, size_t rowBytes,
                        void *packed, const int *indices, int rows, int validRows) {
    if (count != 4 || rows <= 0 || rows > 65535 || rowBytes > size_t(std::numeric_limits<int>::max()) ||
        (uintptr_t(packed) & 15)) return false;
    RowRecord4 record{};
    for (int f = 0; f < 4; ++f) {
        void *ptr = Pack ? const_cast<void *>(fields[f].local) : fields[f].global;
        if ((fields[f].rowBytes | uintptr_t(ptr)) & 15) return false;
        record.field[f] = static_cast<uint4 *>(ptr);
        record.units[f] = fields[f].rowBytes / sizeof(uint4);
        record.offsets[f] = record.stride;
        record.stride += record.units[f];
        record.firstBlock[f+1] = record.firstBlock[f] + (record.units[f] + 127) / 128;
    }
    if (!record.stride) return false;
    TransferRowRecord4<Pack><<<dim3(record.firstBlock[4], rows), 128, 0, cudaStreamPerThread>>>(
        record, static_cast<uint4 *>(packed), indices, validRows);
    Check(cudaGetLastError());
    return true;
}

void Copy(const void *source, void *dest, const int *indices, int rows, size_t rowBytes) {
    const size_t bytes = Bytes(rows, rowBytes);
    if (!bytes) return;
    if (!source || !dest || !indices || source == dest)
        throw std::invalid_argument("row transfer requires distinct valid buffers");
    CopyField(source, dest, indices, rows, rowBytes, rowBytes, rowBytes);
}
}

void RestoreWeightOnHost(Data &weight) {
    if (!weight.multiDeviceData) return;
    const int axis = weight.tpAxis;
    if (weight.tpRanges.empty() || weight.dims.size() != 2 ||
        (axis != 0 && axis != 1) || weight.IsRepacked || weight.unitSizeDiv != 1 ||
        (weight.dataType != FLOAT32 && weight.dataType != FLOAT16 &&
         weight.dataType != BFLOAT16 && weight.dataType != FP8_E4M3))
        throw std::invalid_argument("unsupported load-time weight layout: " + weight.name);
    const int length = weight.dims[axis];
    std::vector<bool> covered(length, false);
    for (const auto &entry : weight.multiDeviceDatas) {
        const Data *local = entry.second;
        auto ranges = weight.tpRanges.find(entry.first);
        if (!local || local->IsRepacked || local->dataType != weight.dataType ||
            local->dims.size() != 2 || ranges == weight.tpRanges.end() ||
            local->dims[1-axis] != weight.dims[1-axis])
            throw std::invalid_argument("invalid load-time weight shard");
        int localRows = 0;
        for (auto range : ranges->second) {
            if (range.first < 0 || range.second <= range.first || range.second > length)
                throw std::invalid_argument("invalid load-time weight range");
            for (int i = range.first; i < range.second; ++i) {
                if (covered[i]) throw std::invalid_argument("overlapping load-time weight ranges");
                covered[i] = true;
            }
            localRows += range.second-range.first;
        }
        if (localRows != local->dims[axis]) throw std::invalid_argument("weight shard shape mismatch");
    }
    if (std::find(covered.begin(), covered.end(), false) != covered.end())
        throw std::invalid_argument("incomplete load-time weight ranges");
    if (weight.dataType == FP8_E4M3 && (weight.blockK <= 0 || weight.blockM <= 0 ||
        weight.scales.size() != size_t((weight.dims[0] + weight.blockK - 1) / weight.blockK) *
                                ((weight.dims[1] + weight.blockM - 1) / weight.blockM)))
        throw std::invalid_argument("missing original FP8 block scales");
    Data full(weight.dataType, weight.dims);
    full.name = weight.name;
    full.Allocate();
    const size_t unit = weight.unitSize;
    for (const auto &entry : weight.multiDeviceDatas) {
        Data &local = *entry.second;
        local.ToDevice(CPU);
        int offset = 0;
        for (auto range : weight.tpRanges.at(entry.first)) {
            const int width = range.second-range.first;
            if (axis == 0) std::memcpy(full.cpuData + size_t(range.first) * weight.dims[1] * unit,
                local.cpuData + size_t(offset) * local.dims[1] * unit, size_t(width) * weight.dims[1] * unit);
            else for (int row = 0; row < weight.dims[0]; ++row)
                std::memcpy(full.cpuData + (size_t(row) * weight.dims[1] + range.first) * unit,
                    local.cpuData + (size_t(row) * local.dims[1] + offset) * unit, width * unit);
            offset += width;
        }
    }
    for (auto &entry : weight.multiDeviceDatas) delete entry.second;
    weight.multiDeviceDatas.clear(); weight.multiDeviceData = false;
    weight.ClearTensorParallelLayout(); weight.FreeSpace();
    weight.CopyFrom(full);
}

struct CudaRuntime::Impl {
    struct State {
        std::vector<ncclComm_t> comms;
        std::unique_ptr<NcclSubmitRendezvous> rendezvous;
    };
    Topology topology;
    uint64_t generation = nextGeneration.fetch_add(1);
    std::vector<State> groups;
    std::vector<std::unique_ptr<Executor>> executors;
    std::vector<std::thread::id> owners;
    std::vector<cudaEvent_t> handoff, completion;
    std::mutex submitMutex, errorMutex;
    std::exception_ptr firstError;
    std::vector<std::thread> aborts;
    bool lease = false;

    explicit Impl(Topology topology) : topology(std::move(topology)) {
        std::lock_guard<std::mutex> lock(leaseMutex);
        for (int device : this->topology.devices)
            if (leasedDevices.count(device)) throw std::runtime_error("GPU already leased by a parallel runtime");
        for (int device : this->topology.devices) leasedDevices.insert(device);
        lease = true;
    }
    ~Impl() {
        Release([&](int rank, int) {
            for (size_t g = 0; g < groups.size(); ++g) {
                int local = topology.groups[g].Rank(rank);
                if (local >= 0 && local < int(groups[g].comms.size()) && groups[g].comms[local])
                    ncclCommDestroy(groups[g].comms[local]);
            }
            if (rank < int(handoff.size()) && handoff[rank]) cudaEventDestroy(handoff[rank]);
            if (rank < int(completion.size()) && completion[rank]) cudaEventDestroy(completion[rank]);
        });
        for (auto &thread : aborts) thread.join();
        if (lease) {
            std::lock_guard<std::mutex> lock(leaseMutex);
            for (int device : topology.devices) leasedDevices.erase(device);
        }
    }
    void Release(const std::function<void(int,int)> &callback) noexcept {
        // Cleanup is still dispatched after a failed step. Collectives
        // have started aborting; do not submit any new collective. Graphs must
        // be destroyed before this runtime, including on the failure path.
        try {
            if (MultiCudaRunDeviceCallbacksEnqueueOnly(topology.devices, callback))
                MultiCudaSynchronizeDeviceCallbacks(topology.devices);
        } catch (...) {}
    }
    void Fail(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(errorMutex);
        if (firstError) return;
        firstError = error;
        // Preserve the first failure before any potentially blocking teardown.
        try { std::rethrow_exception(error); }
        catch (const std::exception &e) {
            fprintf(stderr, "[Fastllm] parallel GPU rank %d failed: %s\n", activeRank, e.what());
        } catch (...) {
            fprintf(stderr, "[Fastllm] parallel GPU rank %d failed: unknown exception\n", activeRank);
        }
        fflush(stderr);
        for (auto &state : groups) if (state.rendezvous)
            state.rendezvous->Abort("parallel runtime participant failed");
        // Do not destroy handles here: other ranks may be unwinding a call.
    }
    void Run(const std::function<void(int,int)> &callback, bool synchronize = true) {
        if (activeRuntime) throw std::logic_error("nested parallel GPU dispatch");
        std::lock_guard<std::mutex> lock(submitMutex);
        if (firstError) std::rethrow_exception(firstError);
        int callerDevice = 0;
        Check(cudaGetDevice(&callerDevice));
        for (size_t r = 0; r < handoff.size(); ++r) if (handoff[r]) {
            Check(cudaSetDevice(topology.devices[r]));
            Check(cudaEventRecord(handoff[r], cudaStreamPerThread));
        }
        Check(cudaSetDevice(callerDevice));
        bool ok = MultiCudaRunDeviceCallbacksEnqueueOnly(topology.devices, [&](int rank, int device) {
            Executor *previous = (Executor*)GetExecutor();
            try {
                if (owners[rank] == std::thread::id{}) owners[rank] = std::this_thread::get_id();
                if (owners[rank] != std::this_thread::get_id()) throw std::logic_error("GPU worker changed");
                SetCurrentThreadExecutor(executors[rank].get());
                activeRuntime = this; activeRank = rank;
                if (handoff[rank]) Check(cudaStreamWaitEvent(cudaStreamPerThread, handoff[rank], 0));
                // Joining via an event also has to update the local operator
                // capture flag on the owning worker (it is thread-local).
                FastllmCudaGraphIsCapturing();
                callback(rank, device);
                Check(cudaGetLastError());
                if (FastllmCudaGetThreadError()) throw std::runtime_error("parallel local CUDA operator failed");
            } catch (...) { Fail(std::current_exception()); }
            // A local operator may temporarily select a tensor's device.
            // The worker registry records completion on this rank's event.
            try {
                Check(cudaSetDevice(device));
                if (completion[rank]) Check(cudaEventRecord(completion[rank], cudaStreamPerThread));
            } catch (...) { Fail(std::current_exception()); }
            activeRuntime = nullptr; activeRank = -1;
            SetCurrentThreadExecutor(previous);
        });
        if (!ok) throw std::runtime_error("persistent MultiCUDA workers unavailable");
        if (firstError) {
            for (auto &group : groups) for (auto &comm : group.comms) if (comm) {
                // Abort may wait for CUDA graph user-object references. The
                // caller must receive the error before it can destroy those
                // graphs. Start every rank's abort independently, then join
                // at runtime destruction after graph owners have unwound.
                aborts.emplace_back([handle = comm] { ncclCommAbort(handle); });
                comm = nullptr;
            }
            std::rethrow_exception(firstError);
        }
        if (synchronize) {
            if (!MultiCudaSynchronizeDeviceCallbacks(topology.devices))
                throw std::runtime_error("parallel GPU completion failed");
        } else {
            for (size_t r = 0; r < completion.size(); ++r) {
                Check(cudaSetDevice(topology.devices[r]));
                Check(cudaStreamWaitEvent(cudaStreamPerThread, completion[r], 0));
            }
            Check(cudaSetDevice(callerDevice));
        }
    }
    template<class Function>
    void Collective(int id, int rank, size_t count, ScalarType type, uint64_t signature, Function fn) {
        if (activeRuntime != this || activeRank != rank) throw std::logic_error("collective outside owning worker");
        auto &description = topology.groups.at(id);
        int local = description.Rank(rank);
        if (local < 0) throw std::invalid_argument("rank is not in the collective group");
        auto &state = groups.at(id);
        if (description.ranks.size() == 1) { fn(nullptr); return; }
        // NCCL requires every member to agree on eager versus captured
        // submission. Include the actual worker stream state in the existing
        // rendezvous contract; replay then needs no host-side rendezvous.
        cudaStreamCaptureStatus capture;
        Check(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
        if (capture == cudaStreamCaptureStatusInvalidated)
            throw std::runtime_error("parallel collective capture invalidated");
        signature |= uint64_t(capture == cudaStreamCaptureStatusActive) << 63;
        if (!state.rendezvous->Wait(local, NcclSubmitRendezvous::Before, count, int(type), {}, signature))
            throw std::runtime_error(state.rendezvous->Error());
        fn(state.comms.at(local));
        if (!state.rendezvous->Wait(local, NcclSubmitRendezvous::After, count, int(type), {}, signature))
            throw std::runtime_error(state.rendezvous->Error());
    }
};

CudaRuntime::CudaRuntime(Topology topology) : impl(new Impl(std::move(topology))) {
    const int world = impl->topology.Size();
    impl->owners.resize(world);
    impl->handoff.resize(world, nullptr);
    impl->completion.resize(world, nullptr);
    for (int r = 0; r < world; ++r) {
        impl->executors.emplace_back(new Executor(true));
        impl->executors.back()->SetFirstDevice("cuda:" + std::to_string(impl->topology.devices[r]));
    }
    impl->Run([&](int rank, int) {
        Check(cudaEventCreateWithFlags(&impl->handoff[rank], cudaEventDisableTiming));
        Check(cudaEventCreateWithFlags(&impl->completion[rank], cudaEventDisableTiming));
    });
    impl->groups.resize(impl->topology.groups.size());
    for (size_t i = 0; i < impl->groups.size(); ++i) {
        const auto &group = impl->topology.groups[i];
        auto &state = impl->groups[i];
        state.comms.resize(group.ranks.size(), nullptr);
        state.rendezvous.reset(new NcclSubmitRendezvous(group.ranks.size()));
        if (group.ranks.size() == 1) continue;
        ncclUniqueId unique;
        Check(ncclGetUniqueId(&unique));
        impl->Run([&](int rank, int) {
            int local = group.Rank(rank);
            if (local >= 0) Check(ncclCommInitRank(&state.comms[local], group.ranks.size(), unique, local));
        });
    }
}
CudaRuntime::~CudaRuntime() = default;
const Topology& CudaRuntime::Layout() const { return impl->topology; }
uint64_t CudaRuntime::Generation() const { return impl->generation; }
void CudaRuntime::Run(const std::function<void(int,int)> &callback) { impl->Run(callback); }
void CudaRuntime::Enqueue(const std::function<void(int,int)> &callback) { impl->Run(callback, false); }
void CudaRuntime::AllReduce(int group, int rank, void *data, size_t count, ScalarType type) {
    if (count && !data) throw std::invalid_argument("null all-reduce buffer");
    impl->Collective(group, rank, count, type, 1, [&](ncclComm_t comm) {
        if (comm && count) Check(ncclAllReduce(data, data, count, Type(type), ncclSum, comm, cudaStreamPerThread));
    });
}
void CudaRuntime::AllGather(int group, int rank, const void *input, void *output, size_t count, ScalarType type) {
    if (count && (!input || !output)) throw std::invalid_argument("null all-gather buffer");
    impl->Collective(group, rank, count, type, 2, [&](ncclComm_t comm) {
        if (comm && count) Check(ncclAllGather(input, output, count, Type(type), comm, cudaStreamPerThread));
        else if (count && input != output) {
            const size_t unit = type == ScalarType::Byte ? 1 :
                (type == ScalarType::Float32 || type == ScalarType::Int32 ? 4 : 2);
            Check(cudaMemcpyAsync(output, input, Bytes(count, unit), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        }
    });
}
void CudaRuntime::Broadcast(int group, int rank, void *data, size_t count, ScalarType type, int root) {
    if (count && !data) throw std::invalid_argument("null broadcast buffer");
    if (root < 0 || root >= int(impl->topology.groups.at(group).ranks.size()))
        throw std::invalid_argument("invalid broadcast root");
    impl->Collective(group, rank, count, type, 3 + (uint64_t(root) << 32), [&](ncclComm_t comm) {
        if (comm && count) Check(ncclBroadcast(data, data, count, Type(type), root, comm, cudaStreamPerThread));
    });
}
struct CudaRowTransfer::Impl {
    struct Scratch {
        int *select = nullptr, *unpack = nullptr;
        void *send = nullptr, *gather = nullptr;
        size_t capacity = 0, selectCapacity = 0, unpackCapacity = 0;
        int *hostMaps[2]{};
        cudaEvent_t mapsCopied[2]{};
        unsigned nextMap = 0;
        bool mapsPending = false;
    };
    CudaRuntime &runtime;
    RowPartition rows;
    std::vector<Scratch> scratch;
    size_t reserved = 0;
    size_t fixedRows = 0, fixedRowBytes = 0;
    Impl(CudaRuntime &runtime, RowPartition rows)
        : runtime(runtime), rows(std::move(rows)), scratch(runtime.Layout().Size()) {
        if (this->rows.localToGlobal.size() != size_t(runtime.Layout().attentionDP))
            throw std::invalid_argument("row partition does not match topology");
    }
    void Initialize() {
        runtime.Run([&](int rank, int) {
            auto &s = scratch[rank];
            const auto &indices = this->rows.localToGlobal[runtime.Layout().AttentionOwner(rank)];
            if (!indices.empty()) {
                if (s.selectCapacity < indices.size()) {
                    FastllmCudaDirectFree(s.select); s.select = nullptr; s.selectCapacity = 0;
                    Check(FastllmCudaCheckedMalloc((void **)&s.select, indices.size() * sizeof(int), __FILE__, __LINE__));
                    s.selectCapacity = indices.size();
                }
                Check(cudaMemcpyAsync(s.select, indices.data(), indices.size() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
            }
            if (this->rows.Rows()) {
                if (s.unpackCapacity < size_t(this->rows.Rows())) {
                    FastllmCudaDirectFree(s.unpack); s.unpack = nullptr; s.unpackCapacity = 0;
                    Check(FastllmCudaCheckedMalloc((void **)&s.unpack, this->rows.Rows() * sizeof(int), __FILE__, __LINE__));
                    s.unpackCapacity = this->rows.Rows();
                }
                Check(cudaMemcpyAsync(s.unpack, this->rows.globalToPadded.data(), this->rows.Rows() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
            }
            s.mapsPending = false;
        });
    }
    ~Impl() {
        runtime.impl->Release([&](int rank, int) {
            auto &s = scratch[rank];
            FastllmCudaDirectFree(s.select); FastllmCudaDirectFree(s.unpack);
            FastllmCudaDirectFree(s.send); FastllmCudaDirectFree(s.gather);
            for (int i = 0; i < 2; ++i) {
                if (s.mapsCopied[i]) cudaEventDestroy(s.mapsCopied[i]);
                if (s.hostMaps[i]) cudaFreeHost(s.hostMaps[i]);
            }
        });
    }
};
CudaRowTransfer::CudaRowTransfer(CudaRuntime &runtime, RowPartition rows) : impl(new Impl(runtime, std::move(rows))) {
    impl->Initialize();
}
CudaRowTransfer::~CudaRowTransfer() = default;
void CudaRowTransfer::Reset(RowPartition rows) {
    if (rows.localToGlobal.size() != size_t(impl->runtime.Layout().attentionDP))
        throw std::invalid_argument("row partition does not match topology");
    if (impl->fixedRows && size_t(rows.Rows()) > impl->fixedRows)
        throw std::invalid_argument("row partition exceeds fixed transfer capacity");
    if (rows.localToGlobal == impl->rows.localToGlobal &&
        std::none_of(impl->scratch.begin(), impl->scratch.end(),
                     [](const auto &s) { return s.mapsPending; })) return;
    impl->rows = std::move(rows);
    impl->Initialize();
}
void CudaRowTransfer::ResetForReplay(RowPartition rows) {
    if (!impl->fixedRows || size_t(rows.Rows()) > impl->fixedRows ||
        rows.localToGlobal.size() != size_t(impl->runtime.Layout().attentionDP))
        throw std::invalid_argument("invalid fixed replay row partition");
    if (rows.localToGlobal == impl->rows.localToGlobal) return;
    impl->rows = std::move(rows);
    for (auto &s : impl->scratch) s.mapsPending = true;
}
void CudaRowTransfer::PublishReplayRows(int rank) {
    auto &s = impl->scratch.at(rank);
    if (!s.mapsPending) return;
    if (activeRuntime != impl->runtime.impl.get() || activeRank != rank)
        throw std::logic_error("row upload outside owning worker");
    const auto &local = impl->rows.localToGlobal[impl->runtime.Layout().AttentionOwner(rank)];
    const auto &global = impl->rows.globalToPadded;
    const unsigned i = s.nextMap;
    // The maps on device are overwritten in stream order. Keep an in-flight
    // host buffer intact when the next roster is ready before its earlier DMA.
    const auto copied = cudaEventQuery(s.mapsCopied[i]);
    if (copied == cudaErrorNotReady) {
        if (!FastllmCudaUploadHostSnapshot(s.select, local.data(), local.size() * sizeof(int)) ||
            !FastllmCudaUploadHostSnapshot(s.unpack, global.data(), global.size() * sizeof(int)))
            throw std::runtime_error("Cannot submit the next rank row map");
        s.mapsPending = false;
        return;
    }
    Check(copied);
    int *host = s.hostMaps[i];
    if (!local.empty()) {
        std::copy(local.begin(), local.end(), host);
        Check(cudaMemcpyAsync(s.select, host, local.size() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    if (!global.empty()) {
        std::copy(global.begin(), global.end(), host + impl->fixedRows);
        Check(cudaMemcpyAsync(s.unpack, host + impl->fixedRows, global.size() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    Check(cudaEventRecord(s.mapsCopied[i], cudaStreamPerThread));
    s.nextMap ^= 1;
    s.mapsPending = false;
}
void CudaRowTransfer::Reserve(size_t maxRowBytes) {
    if (impl->fixedRows && maxRowBytes > impl->fixedRowBytes)
        throw std::invalid_argument("row width exceeds fixed transfer capacity");
    const size_t capacity = Bytes(impl->rows.PaddedRows(), maxRowBytes);
    if (impl->reserved >= capacity) return;
    impl->runtime.Run([&](int rank, int) {
        auto &s = impl->scratch[rank];
        if (s.capacity >= capacity) return;
        FastllmCudaDirectFree(s.send); FastllmCudaDirectFree(s.gather);
        s.send = s.gather = nullptr; s.capacity = 0;
        Check(FastllmCudaCheckedMalloc((void **)&s.send, Bytes(impl->rows.bucket, maxRowBytes), __FILE__, __LINE__));
        Check(FastllmCudaCheckedMalloc((void **)&s.gather, capacity, __FILE__, __LINE__));
        s.capacity = capacity;
    });
    impl->reserved = capacity;
}
void CudaRowTransfer::ReserveFixed(size_t maxRows, size_t maxRowBytes) {
    if (!maxRows || !maxRowBytes || size_t(impl->rows.Rows()) > maxRows)
        throw std::invalid_argument("invalid fixed transfer capacity");
    if (impl->fixedRows) {
        if (maxRows > impl->fixedRows || maxRowBytes > impl->fixedRowBytes)
            throw std::invalid_argument("cannot grow a fixed row transfer");
        return;
    }
    const size_t sendBytes = Bytes(maxRows, maxRowBytes);
    const size_t capacity = Bytes(sendBytes, impl->runtime.Layout().attentionDP);
    const size_t indexBytes = Bytes(maxRows, sizeof(int));
    impl->runtime.Run([&](int rank, int) {
        auto &s = impl->scratch[rank];
        if (s.capacity < capacity) {
            FastllmCudaDirectFree(s.send); FastllmCudaDirectFree(s.gather);
            s.send = s.gather = nullptr; s.capacity = 0;
            Check(FastllmCudaCheckedMalloc((void **)&s.send, sendBytes, __FILE__, __LINE__)); Check(FastllmCudaCheckedMalloc((void **)&s.gather, capacity, __FILE__, __LINE__));
            s.capacity = capacity;
        }
        for (auto entry : {std::make_pair(&s.select, &s.selectCapacity),
                           std::make_pair(&s.unpack, &s.unpackCapacity)}) {
            if (*entry.second >= maxRows) continue;
            FastllmCudaDirectFree(*entry.first); *entry.first = nullptr; *entry.second = 0;
            Check(FastllmCudaCheckedMalloc((void **)entry.first, indexBytes, __FILE__, __LINE__)); *entry.second = maxRows;
        }
        for (int i = 0; i < 2; ++i) {
            Check(cudaMallocHost((void **)&s.hostMaps[i], Bytes(indexBytes, 2)));
            Check(cudaEventCreateWithFlags(&s.mapsCopied[i], cudaEventDisableTiming));
        }
    });
    impl->reserved = capacity;
    impl->fixedRows = maxRows; impl->fixedRowBytes = maxRowBytes;
    impl->Initialize();
}
const int *CudaRowTransfer::LocalToGlobal(int rank) const {
    return impl->scratch.at(rank).select;
}

void CudaRowTransfer::Select(int rank, const void *global, void *local, size_t rowBytes) {
    if (activeRuntime != impl->runtime.impl.get() || activeRank != rank)
        throw std::logic_error("row select outside owning worker");
    auto &s = impl->scratch.at(rank);
    Copy(global, local, s.select, impl->rows.localToGlobal[impl->runtime.Layout().AttentionOwner(rank)].size(), rowBytes);
}
void CudaRowTransfer::Collect(int rank, const void *local, void *global, size_t rowBytes) {
    const Field field{local, global, rowBytes};
    Collect(rank, &field, 1);
}
void CudaRowTransfer::Collect(int rank, const Field *fields, size_t count) {
    if (activeRuntime != impl->runtime.impl.get() || activeRank != rank)
        throw std::logic_error("row collect outside owning worker");
    if (count && !fields) throw std::invalid_argument("missing row fields");
    const auto &topology = impl->runtime.Layout();
    auto &s = impl->scratch.at(rank);
    const auto &rows = impl->rows;
    const size_t localRows = rows.localToGlobal[topology.AttentionOwner(rank)].size();
    size_t rowBytes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (fields[i].rowBytes > std::numeric_limits<size_t>::max() - rowBytes)
            throw std::overflow_error("row record size overflow");
        rowBytes += fields[i].rowBytes;
        if (fields[i].rowBytes && rows.Rows() &&
            (!fields[i].global || (localRows && !fields[i].local)))
            throw std::invalid_argument("missing row field buffer");
    }
    if (!rows.Rows() || !rowBytes) return;
    const size_t sendBytes = Bytes(rows.bucket, rowBytes), gatherBytes = Bytes(rows.PaddedRows(), rowBytes);
    if (s.capacity < gatherBytes) throw std::logic_error("row transfer scratch not reserved");
    // With all rows on one owner, broadcast its records directly into the padded
    // slot selected by the replayable unpack map. Every leader uses the same root.
    int owner = -1;
    for (int group = 0; group < topology.attentionDP; ++group) {
        if (rows.localToGlobal[group].size() == size_t(rows.Rows())) { owner = group; break; }
    }
    auto *broadcastSlot = static_cast<unsigned char *>(s.gather) + (owner < 0 ? 0 : size_t(owner) * sendBytes);
    const bool tryCustomAllGather = owner < 0 && topology.attentionTP == 1 &&
        topology.attentionDP == topology.Size() && topology.attentionDP > 1 &&
        (rowBytes & 15) == 0 && (sendBytes & 15) == 0 &&
        gatherBytes / 2 <= size_t(std::numeric_limits<int>::max()) &&
        FastllmCudaCustomAllReduceMatches(topology.devices);
    if (topology.AttentionRank(rank) == 0) {
        void *gatherInput = tryCustomAllGather
            ? static_cast<unsigned char *>(s.gather) + size_t(rank) * sendBytes : s.send;
        if (owner < 0 || localRows) {
            void *target = owner >= 0 ? broadcastSlot : gatherInput;
            if (!TransferFourFields<true>(fields, count, rowBytes, target, nullptr, rows.bucket, localRows)) {
                if (localRows < size_t(rows.bucket))
                    Check(cudaMemsetAsync(static_cast<unsigned char *>(target) + localRows * rowBytes, 0,
                        (rows.bucket - localRows) * rowBytes, cudaStreamPerThread));
                size_t offset = 0;
                for (size_t i = 0; i < count; ++i) {
                    CopyField(fields[i].local, static_cast<unsigned char *>(target) + offset, nullptr,
                        localRows, fields[i].rowBytes, fields[i].rowBytes, rowBytes);
                    offset += fields[i].rowBytes;
                }
            }
        }
        if (owner >= 0) {
            impl->runtime.Broadcast(topology.leaders, rank, broadcastSlot, sendBytes, ScalarType::Byte, owner);
        } else if (!tryCustomAllGather ||
                   !FastllmCudaCustomAllGatherRows(s.gather, int(gatherBytes / 2), int(rowBytes / 2),
                       BFLOAT16, topology.devices[rank])) {
            impl->runtime.AllGather(topology.leaders, rank, gatherInput, s.gather, sendBytes, ScalarType::Byte);
        }
    }
    impl->runtime.Broadcast(topology.attention[topology.AttentionOwner(rank)], rank,
        owner < 0 ? s.gather : broadcastSlot, owner < 0 ? gatherBytes : sendBytes, ScalarType::Byte);
    if (TransferFourFields<false>(fields, count, rowBytes, s.gather, s.unpack, rows.Rows(), rows.Rows())) return;
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        CopyField(static_cast<unsigned char *>(s.gather) + offset, fields[i].global, s.unpack,
            rows.Rows(), fields[i].rowBytes, rowBytes, fields[i].rowBytes);
        offset += fields[i].rowBytes;
    }
}

}} // namespace fastllm::parallel
