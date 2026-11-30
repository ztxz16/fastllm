#include "parallel/cuda_runtime.h"
#include "fastllm.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/cudaworkspace.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
using namespace fastllm::parallel;
static void Require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
static void Cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
__global__ void AddValues(float *data, float value) {
    if (threadIdx.x < 5) data[threadIdx.x] += value;
}
static void CheckPeerLogitGather(const std::vector<int> &devices) {
    if (!FastllmCudaPeerAccessInit(devices)) {
        std::cout << "SKIP direct peer gather: P2P unavailable" << std::endl;
        return;
    }
    // Allocate on the loader thread, gather on a separate serving thread.
    // Different pitches and column offsets must preserve every guard byte.
    for (int rows : {1, 8, 64}) for (size_t width : {size_t(37), size_t(32768 * 4)}) {
        const size_t sourcePitch = width + 32, destPitch = width * devices.size() + 64;
        std::vector<unsigned char*> sources(devices.size());
        unsigned char *dest = nullptr;
        std::vector<unsigned char> expected(rows * destPitch, 0xa5);
        for (size_t r = 0; r < devices.size(); ++r) {
            Cuda(cudaSetDevice(devices[r]));
            Cuda(cudaMalloc(&sources[r], rows * sourcePitch));
            std::vector<unsigned char> input(rows * sourcePitch, 0x5a);
            for (int row = 0; row < rows; ++row) for (size_t col = 0; col < width; ++col)
                expected[row * destPitch + 16 + r * width + col] =
                    input[row * sourcePitch + 8 + col] = (r * 19 + row * 7 + col) % 251;
            Cuda(cudaMemcpy(sources[r], input.data(), input.size(), cudaMemcpyHostToDevice));
        }
        Cuda(cudaSetDevice(devices.front()));
        Cuda(cudaMalloc(&dest, expected.size()));
        Cuda(cudaMemset(dest, 0xa5, expected.size()));
        Cuda(cudaDeviceSynchronize());
        std::exception_ptr error;
        std::thread serving([&] {
            try {
                Cuda(cudaSetDevice(devices.front()));
                std::vector<void*> outputs, inputs;
                std::vector<size_t> destPitches(devices.size(), destPitch),
                    sourcePitches(devices.size(), sourcePitch), widths(devices.size(), width),
                    heights(devices.size(), rows);
                for (size_t r = 0; r < devices.size(); ++r) {
                    outputs.push_back(dest + 16 + r * width); inputs.push_back(sources[r] + 8);
                }
                std::vector<unsigned char> actual(expected.size());
                for (int repeat = 0; repeat < 3; ++repeat) {
                    FastllmCudaMemcpy2DDeviceToDeviceBatch(outputs.data(), destPitches.data(),
                        inputs.data(), sourcePitches.data(), widths.data(), heights.data(), devices.size());
                    Cuda(cudaMemcpy(actual.data(), dest, actual.size(), cudaMemcpyDeviceToHost));
                    Require(actual == expected, "peer logits gather corrupted values or guard bytes");
                }
            } catch (...) { error = std::current_exception(); }
        });
        serving.join();
        for (size_t r = 0; r < devices.size(); ++r) {
            Cuda(cudaSetDevice(devices[r])); Cuda(cudaFree(sources[r]));
        }
        Cuda(cudaSetDevice(devices.front())); Cuda(cudaFree(dest));
        if (error) std::rethrow_exception(error);
    }
    std::cout << "PASS cross-thread pitched peer logits gather" << std::endl;
}
static void CheckTransferReservation(const std::vector<int> &devices) {
    constexpr size_t MiB = 1024 * 1024;
    constexpr int maxRows = 65536, width = 64;
    FastllmCudaClearBigBufferAll();
    CudaRuntime runtime(Topology(devices, 8, 8));
    std::vector<std::unique_ptr<fastllm::CudaMemoryReservation>> arenas;
    for (int device : devices)
        arenas.emplace_back(new fastllm::CudaMemoryReservation(device, 64 * MiB));
    std::vector<void *> guards(8);
    runtime.Run([&](int r, int) {
        guards[r] = FastllmCudaDirectMalloc(8 * MiB);
        Cuda(cudaMemsetAsync(guards[r], 0xa5, 8 * MiB, cudaStreamPerThread));
        void *idle = FastllmCudaMalloc(48 * MiB);
        Require(fastllm::IsCudaReservationPointer(guards[r]) && fastllm::IsCudaReservationPointer(idle),
                "pressure fixture escaped the bounded arena");
        Require(FastllmCudaFreeAfterCurrentThreadStream(idle), "cache retirement failed");
    });
    runtime.Run([&](int, int device) {
        void *probe = nullptr;
        // Probe the arena before the public allocator reclaims idle cache.
        Require(fastllm::TryAllocateCudaReservation(device, 32 * MiB, &probe) && !probe,
                "pressure fixture did not exhaust the backing arena");
    });
    {
        // Only 8 MiB is free below the ordinary cache. Both dynamic and fixed
        // transfer growth must reclaim its idle blocks without touching live KV.
        CudaRowTransfer transfer(runtime, RowPartition(8, {}));
        transfer.Reset(RowPartition(8, std::vector<int>(maxRows, 2)));
        transfer.Reserve(width);
        transfer.ReserveFixed(maxRows, width);
        std::vector<unsigned char *> input(8), local(8), output(8);
        std::vector<unsigned char> expected(size_t(maxRows) * width);
        for (size_t i = 0; i < expected.size(); ++i) expected[i] = (i * 31 + 7) % 251;
        runtime.Run([&](int r, int) {
            Cuda(cudaMalloc(&input[r], expected.size()));
            Cuda(cudaMalloc(&local[r], expected.size()));
            Cuda(cudaMalloc(&output[r], expected.size()));
            Cuda(cudaMemcpyAsync(input[r], expected.data(), expected.size(), cudaMemcpyHostToDevice, cudaStreamPerThread));
        });
        for (int n : {1, 9884, maxRows, 32, maxRows}) {
            std::vector<int> owners(n, 2);
            if (n == 9884) std::fill(owners.begin() + 8472, owners.end(), 6);
            transfer.Reset(RowPartition(8, owners));
            transfer.Reserve(width);
            runtime.Run([&](int r, int) {
                transfer.Select(r, input[r], local[r], width);
                transfer.Collect(r, local[r], output[r], width);
            });
            runtime.Run([&](int r, int) {
                std::vector<unsigned char> result(size_t(n) * width), guard(4096);
                Cuda(cudaMemcpy(result.data(), output[r], result.size(), cudaMemcpyDeviceToHost));
                Cuda(cudaMemcpy(guard.data(), guards[r], guard.size(), cudaMemcpyDeviceToHost));
                Require(std::equal(result.begin(), result.end(), expected.begin()), "reserved transfer changed bytes");
                Require(guard == std::vector<unsigned char>(guard.size(), 0xa5), "reclaim damaged live storage");
            });
        }
        bool rejected = false;
        try { transfer.Reset(RowPartition(8, std::vector<int>(maxRows + 1, 0))); }
        catch (const std::invalid_argument &) { rejected = true; }
        Require(rejected, "fixed row capacity overflow accepted");
        rejected = false;
        try { transfer.Reserve(width + 1); }
        catch (const std::invalid_argument &) { rejected = true; }
        Require(rejected, "fixed row width overflow accepted");
        runtime.Run([&](int r, int) {
            Cuda(FastllmCudaCheckedFree(input[r]));
            Cuda(FastllmCudaCheckedFree(local[r]));
            Cuda(FastllmCudaCheckedFree(output[r]));
        });
    }
    runtime.Run([&](int r, int) { FastllmCudaDirectFree(guards[r]); });
    FastllmCudaClearBigBufferAll();
    std::cout << "PASS reserved row transfer, cache reclaim and skewed DP layouts" << std::endl;
}
static void Check1DWeightShards(std::vector<int> devices) {
    // The same staging allocation used to be recycled between consecutive layers.
    // Check after all splits so that reads on other devices cannot mask the race.
    constexpr int layers = 48, width = 64;
    DivisionScheme ranges;
    for (int rank = 0; rank < int(devices.size()); ++rank)
        ranges[devices[rank]] = {{rank * 4, rank * 4 + 4}, {32 + rank * 4, 36 + rank * 4}};
    std::vector<std::unique_ptr<fastllm::Data>> weights;
    for (int layer = 0; layer < layers; ++layer) {
        std::vector<float> values(width);
        for (int i = 0; i < width; ++i) values[i] = float(layer * width + i);
        auto weight = std::make_unique<fastllm::Data>(fastllm::FLOAT32, std::vector<int>{width}, values);
        Require(SplitMultiCudaWeight1D(*weight, devices, ranges), "1D weight split failed");
        weights.push_back(std::move(weight));
    }
    for (int layer = 0; layer < layers; ++layer) for (int device : devices) {
        auto &shard = *weights[layer]->multiDeviceDatas.at(device);
        shard.ToDevice(fastllm::CPU);
        int offset = 0;
        for (auto range : ranges.at(device)) for (int i = range.first; i < range.second; ++i)
            Require(((const float *)shard.cpuData)[offset++] == float(layer * width + i), "1D shard contains another layer's weight");
    }
}
int main() {
    int count = 0;
    Cuda(cudaGetDeviceCount(&count));
    if (count < 8) { std::cout << "SKIP: requires eight CUDA devices\n"; return 77; }
    std::vector<int> devices{6, 2, 7, 0, 5, 1, 4, 3};
    Check1DWeightShards(devices);
    CheckPeerLogitGather(devices);
    CheckTransferReservation(devices);
    for (auto type : {fastllm::FLOAT32, fastllm::FLOAT16, fastllm::BFLOAT16, fastllm::FP8_E4M3})
        for (int axis : {0, 1}) {
            fastllm::Data weight(type, {256, 256}), bias;
            weight.name = "weight-repartition";
            weight.blockK = weight.blockM = 32;
            std::vector<float> scales(64);
            for (int i = 0; i < 64; ++i) scales[i] = (i % 7 + 1) / 16.0f;
            weight.scales = scales;
            weight.Allocate();
            std::vector<unsigned char> expected(weight.GetBytes());
            for (size_t i = 0; i < expected.size(); ++i) expected[i] = (i * 11 + 13) % 251;
            std::memcpy(weight.cpuData, expected.data(), expected.size());
            DivisionScheme ranges;
            for (int r = 0; r < 8; ++r) ranges[devices[r]] = {{r*32, (r+1)*32}};
            Require(SplitMultiCudaWeight(weight, bias, devices, ranges, axis, true, true), "weight split failed");
            if (type == fastllm::FP8_E4M3) for (int r = 0; r < 8; ++r) {
                const auto &local = *weight.multiDeviceDatas.at(devices[r]);
                Require(local.scales.size() == 8, "FP8 shard scale shape");
                for (int i = 0; i < 8; ++i)
                    Require(local.scales[i] == scales[axis == 0 ? r * 8 + i : i * 8 + r],
                            "FP8 scale mapped to the wrong weight block");
            }
            RestoreWeightOnHost(weight);
            Require(!weight.multiDeviceData && weight.dataDevice == fastllm::CPU &&
                weight.name == "weight-repartition" && weight.scales == scales &&
                std::memcmp(weight.cpuData, expected.data(), expected.size()) == 0, "weight reconstruction changed bytes");
        }
    int cases = 0;
    std::map<int, std::thread::id> workers;
    std::map<int, fastllm::Data*> emptyInputs;
    std::mutex workersMutex;
    for (int dp : {1, 2, 4, 8}) {
        CudaRuntime runtime(Topology(devices, dp, 8));
        std::vector<float*> sums(8, nullptr);
        runtime.Run([&](int r, int device) {
            {
                std::lock_guard<std::mutex> lock(workersMutex);
                auto it = workers.emplace(device, std::this_thread::get_id());
                Require(it.first->second == std::this_thread::get_id(), "worker changed across runtimes");
                auto empty = emptyInputs.emplace(device, fastllm::GetEmptyData());
                Require(empty.first->second == fastllm::GetEmptyData(), "worker empty input changed");
                for (const auto &other : emptyInputs)
                    Require(other.first == device || other.second != fastllm::GetEmptyData(),
                            "GPU workers share mutable empty input metadata");
            }
            Cuda(cudaMalloc(&sums[r], 5 * sizeof(float)));
        });
        // Alternate caller/worker producers without a host GPU wait. The
        // final drain must observe every dependency, including event reuse.
        for (int r = 0; r < 8; ++r) {
            Cuda(cudaSetDevice(devices[r]));
            Cuda(cudaMemsetAsync(sums[r], 0, 5 * sizeof(float), cudaStreamPerThread));
        }
        for (int repeat = 0; repeat < 32; ++repeat) {
            runtime.Enqueue([&](int r, int) {
                AddValues<<<1, 32, 0, cudaStreamPerThread>>>(sums[r], r + 1);
                Cuda(cudaGetLastError());
            });
            for (int r = 0; r < 8; ++r) {
                Cuda(cudaSetDevice(devices[r]));
                AddValues<<<1, 32, 0, cudaStreamPerThread>>>(sums[r], 2);
                Cuda(cudaGetLastError());
            }
            runtime.Enqueue([&](int r, int) {
                AddValues<<<1, 32, 0, cudaStreamPerThread>>>(sums[r], 3);
                Cuda(cudaGetLastError());
            });
        }
        runtime.Run([&](int r, int) {
            float values[5];
            Cuda(cudaMemcpyAsync(values, sums[r], sizeof(values), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            for (float value : values) Require(value == 32 * (r + 6), "asynchronous stream handoff lost work");
        });
        // Overlapping groups have independent communicators. Members execute
        // their subsequence of the same total stage order, on one stream.
        for (int repeat = 0; repeat < 3; ++repeat) {
            runtime.Run([&](int r, int) {
                std::vector<float> values(5, r + 1);
                Cuda(cudaMemcpyAsync(sums[r], values.data(), 20, cudaMemcpyHostToDevice, cudaStreamPerThread));
                for (int g = 0; g < int(runtime.Layout().groups.size()); ++g) {
                    auto &group = runtime.Layout().groups[g];
                    if (group.Rank(r) < 0) continue;
                    std::fill(values.begin(), values.end(), r + 1);
                    Cuda(cudaMemcpyAsync(sums[r], values.data(), 20, cudaMemcpyHostToDevice, cudaStreamPerThread));
                    runtime.AllReduce(g, r, sums[r], 5, ScalarType::Float32);
                    Cuda(cudaMemcpyAsync(values.data(), sums[r], 20, cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                    float expected = 0;
                    for (int member : group.ranks) expected += member + 1;
                    for (float value : values) Require(value == expected, "subgroup sum mismatch");
                }
            });
        }
        CudaRowTransfer transfer(runtime, RowPartition(dp, {}));
        const size_t smallFields[] = {13, 0, 7, 17};
        const size_t wideFields[] = {2064, 0, 256, 512};
        const size_t wideBytes = wideFields[0] + wideFields[2] + wideFields[3];
        if (dp >= 4) transfer.ReserveFixed(513, wideBytes);
        for (int n : {0, 1, 2, 7, 8, 9, 32, 33, 128, 129, 513, 2, 0, 9}) for (bool skew : {false, true}) {
            const bool aligned = n == 1 || n == 33 || n == 128;
            const size_t *widths = aligned ? wideFields : smallFields;
            const size_t rowBytes = aligned ? wideBytes : 37;
            std::vector<int> owners(n);
            for (int i = 0; i < n; ++i) owners[i] = skew ? dp - 1 : (i * 7) % dp;
            RowPartition rows(dp, owners);
            transfer.Reset(rows);
            transfer.Reset(rows); // same permutation keeps existing storage
            transfer.Reserve(rowBytes);
            std::vector<unsigned char*> global(8), local(8), collected(8);
            std::vector<unsigned char> input(n * rowBytes);
            for (size_t i = 0; i < input.size(); ++i) input[i] = (i * 31 + 17) % 251;
            runtime.Run([&](int r, int) {
                const size_t bytes = std::max<size_t>(1, input.size());
                Cuda(cudaMalloc(&global[r], bytes)); Cuda(cudaMalloc(&local[r], bytes));
                Cuda(cudaMalloc(&collected[r], bytes));
                if (!input.empty()) Cuda(cudaMemcpyAsync(global[r], input.data(), input.size(), cudaMemcpyHostToDevice, cudaStreamPerThread));
            });
            runtime.Enqueue([&](int r, int) {
                transfer.Select(r, global[r], local[r], rowBytes);
                transfer.Collect(r, local[r], collected[r], rowBytes);
            });
            runtime.Run([&](int r, int) {
                std::vector<unsigned char> result(input.size());
                if (!result.empty()) {
                    Cuda(cudaMemcpyAsync(result.data(), collected[r], result.size(), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                }
                Require(result == input, "single-field row transfer changed bytes");
            });
            auto packed = [&](int r, int) {
                const size_t localRows = rows.localToGlobal[runtime.Layout().AttentionOwner(r)].size();
                CudaRowTransfer::Field fields[4];
                size_t offset = 0;
                for (int i = 0; i < 4; ++i) {
                    auto *source = local[r] + localRows * offset;
                    auto *dest = collected[r] + n * offset;
                    transfer.Select(r, global[r] + n * offset, source, widths[i]);
                    fields[i] = {source, dest, widths[i]};
                    offset += widths[i];
                }
                transfer.Collect(r, fields, 4);
            };
            runtime.Enqueue(packed);
            if (n == 9 || n == 32 || n == 33) {
                runtime.Run([](int, int) {});
                for (int device : devices) {
                    Cuda(cudaSetDevice(device));
                    Require(FastllmCudaGraphBeginCapture(), "parallel graph begin failed");
                }
                runtime.Enqueue([&](int r, int device) {
                    Cuda(cudaMemsetAsync(sums[r], 0, 5 * sizeof(float), cudaStreamPerThread));
                    AddValues<<<1, 32, 0, cudaStreamPerThread>>>(sums[r], r + 1);
                    runtime.AllReduce(runtime.Layout().attention[runtime.Layout().AttentionOwner(r)],
                        r, sums[r], 5, ScalarType::Float32);
                    packed(r, device);
                });
                std::vector<void*> graphs(8, nullptr), execs(8, nullptr);
                for (int r = 0; r < 8; ++r) {
                    Cuda(cudaSetDevice(devices[r]));
                    if (!FastllmCudaGraphEndCapture(&graphs[r])) {
                        std::cerr << "DP" << dp << " rows=" << n << " rank=" << r << " "
                            << FastllmCudaGraphLastError() << std::endl;
                        throw std::runtime_error("parallel graph capture failed");
                    }
                }
                for (int r = 0; r < 8; ++r) {
                    Cuda(cudaSetDevice(devices[r]));
                    Require(FastllmCudaGraphInstantiate(graphs[r], &execs[r]), "parallel graph instantiate failed");
                }
                // Same row counts, new request ordering: graph operands stay
                // fixed while select/unpack maps are uploaded independently.
                std::reverse(owners.begin(), owners.end());
                for (int replay = 0; replay < 3; ++replay) {
                    if (replay) std::reverse(owners.begin(), owners.end());
                    if (dp >= 4) transfer.ResetForReplay(RowPartition(dp, owners));
                    else transfer.Reset(RowPartition(dp, owners));
                    runtime.Enqueue([&](int r, int) {
                        if (dp >= 4) transfer.PublishReplayRows(r);
                        Require(FastllmCudaGraphLaunch(execs[r]), "parallel graph replay failed");
                    });
                }
                const RowPartition finalRows(dp, owners);
                runtime.Run([&](int r, int) {
                    float values[5];
                    const auto &indices = finalRows.localToGlobal[runtime.Layout().AttentionOwner(r)];
                    std::vector<unsigned char> firstField(indices.size() * widths[0]);
                    if (!firstField.empty())
                        Cuda(cudaMemcpyAsync(firstField.data(), local[r], firstField.size(),
                                             cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    Cuda(cudaMemcpyAsync(values, sums[r], sizeof(values), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                    for (size_t slot = 0; slot < indices.size(); ++slot)
                        Require(std::equal(firstField.begin() + slot * widths[0],
                                           firstField.begin() + (slot + 1) * widths[0],
                                           input.begin() + indices[slot] * widths[0]), "stale physical replay slot");
                    float expected = 0;
                    for (int member : runtime.Layout().groups[runtime.Layout().attention[
                            runtime.Layout().AttentionOwner(r)]].ranks) expected += member + 1;
                    for (float value : values) Require(value == expected, "captured subgroup reduction mismatch");
                    FastllmCudaGraphExecDestroy(execs[r]); FastllmCudaGraphDestroy(graphs[r]);
                });
            }
            runtime.Run([&](int r, int) {
                std::vector<unsigned char> result(input.size());
                if (!result.empty()) {
                    Cuda(cudaMemcpyAsync(result.data(), collected[r], result.size(), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                }
                Require(result == input, "DP/TP row transfer corrupted data or duplicated TP rows");
                Cuda(cudaFree(global[r])); Cuda(cudaFree(local[r])); Cuda(cudaFree(collected[r]));
            });
            ++cases;
        }
        runtime.Run([&](int r, int) { Cuda(cudaFree(sums[r])); });
        std::cout << "PASS DP" << dp << " TP" << 8 / dp << std::endl;
    }
    Require(workers.size() == 8, "incorrect worker count");
    bool rejected = false;
    std::vector<void*> buffers(8, nullptr);
    try {
        CudaRuntime runtime(Topology(devices, 4, 8));
        runtime.Run([&](int r, int) { Cuda(cudaMalloc(&buffers[r], 8)); });
        runtime.Enqueue([&](int r, int) {
            // Valid buffers; the count mismatch must be rejected before NCCL.
            runtime.AllReduce(runtime.Layout().world, r, buffers[r], r == 0 ? 2 : 1, ScalarType::Float32);
        });
    } catch (const std::runtime_error&) { rejected = true; }
    for (int r = 0; r < 8; ++r) { Cuda(cudaSetDevice(devices[r])); Cuda(cudaFree(buffers[r])); }
    Require(rejected, "mismatched collective accepted");
    rejected = false;
    try {
        CudaRuntime runtime(Topology(devices, 4, 8));
        runtime.Enqueue([&](int r, int) {
            runtime.AllReduce(runtime.Layout().world, r, nullptr, 1, ScalarType::Float32);
        });
    } catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "null collective buffer accepted");
    std::cout << "PASS " << cases << " GPU row cases, fixed workers, overlapping groups, mismatch rejection" << std::endl;
}
