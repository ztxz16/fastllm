// MiMo EP4/EP8 keeps one full copy of each expert across the participating ranks.
// Attention uses the same TP group. Large inputs are partitioned into disjoint token
// ranges before EP dispatch, then merged in-place into the existing output.
// Batches smaller than the rank count retain replicated dispatch.
#include "devices/cuda/fastllm-mimo-ep8-mega.h"
#include "devices/cuda/fastllm-mimo-ep8-mega-kernel.h"
#if defined(FASTLLM_ENABLE_MIMO_EP8_MEGA) && !defined(_WIN32) && !defined(USE_ROCM)
#include "devices/cuda/fastllm-mxfp4-ep.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-moe-weight-owner.h"
#include <chrono>
#include <fstream>
#include <array>
#include <iterator>
#include "json11.hpp"
#include <condition_variable>
#include <mutex>
struct FastllmCudaMimoEp8BuiltinMega {
    struct Rank {
        bool hopperMxfp4 = false;
        fastllm::Data workspace{fastllm::INT8};
        fastllm::Data workspace2{fastllm::INT8};
        std::vector<std::unique_ptr<fastllm::Data>> scales;
        std::vector<void *> layers;
        void *output = nullptr; // Borrowed during the EP4 prefill exchange.
        void *prefillScratch = nullptr;
        void *prefillReady = nullptr;
        ~Rank() {
            for (void *layer : layers) if (layer) {
                if (hopperMxfp4) fastllm_mxfp4_ep_destroy(layer);
                else fastllm_ep8_mega_moe_destroy(layer);
            }
            if (prefillReady) FastllmCudaEventDestroy(prefillReady);
        }
    };
    int topk = 8, mxfp4PrefillCapacity = 0, lastMoeLayer = -1;
    bool dualWorkspace = false;
    int wideCapacity = -1; // Untried until a large verification bucket is prepared; zero selects chunking.
    std::unique_ptr<void,decltype(&fastllm_ep8_mega_moe_destroy_wide)> wide{nullptr,fastllm_ep8_mega_moe_destroy_wide};
    std::vector<int> devices;
    std::vector<std::unique_ptr<Rank>> ranks;
    // Coordinate matching communication/workspace submissions on all ranks.
    std::mutex outputMutex;
    std::condition_variable outputReady;
    int arrivals = 0;
    uint64_t generation = 0;
    bool exchangeFailed = false;
    void WaitForOutputs() {
        std::unique_lock<std::mutex> lock(outputMutex);
        const uint64_t current = generation;
        if (++arrivals == (int)devices.size()) {
            arrivals = 0;
            ++generation;
            outputReady.notify_all();
        } else if (!outputReady.wait_for(lock, std::chrono::seconds(60),
                [&] { return generation != current || exchangeFailed; })) {
            exchangeFailed = true;
            outputReady.notify_all();
        }
        if (exchangeFailed) throw std::runtime_error("MiMo EP output exchange timed out.");
    }
};
static void PrepareWideVerify(FastllmCudaMimoEp8BuiltinMega &state, int rows) {
    if (rows <= 512 || state.wideCapacity >= 0 || state.devices.size() != 8 || state.ranks.front()->hopperMxfp4) return;
    for (void *layer : state.ranks.front()->layers) {
        if (!layer) continue;
        state.wide.reset(fastllm_ep8_mega_moe_create_wide(layer, state.devices.data(), state.devices.size(), &state.wideCapacity));
        if (state.wideCapacity < 0)
            throw std::runtime_error(std::string("Cannot prepare graph MegaMoE workspace: ") + fastllm_ep8_mega_moe_error());
        break;
    }
}
bool FastllmCudaMimoEp8BuiltinMegaWeights(FastllmCudaMimoEp8BuiltinMega &state, int rank, int layer, const void **out, bool *mxfp4) {
    const auto &local = *state.ranks.at(rank);
    return !local.hopperMxfp4 && fastllm_ep8_mega_moe_weight_view(local.layers.at(layer), out, mxfp4);
}
bool FastllmCudaMimoEp8BuiltinMegaOwnsPackedWeights(int device) {
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(device);
    const bool packed = fastllm_ep8_mega_moe_owns_packed_weights();
    FastllmCudaSetDevice(previous);
    return packed;
}
bool FastllmCudaMimoEp8BuiltinMegaSupported(const std::vector<int> &devices) {
    if (!fastllm_ep8_mega_moe_group_supported(devices.data(), devices.size())) return false;
    int previous = FastllmCudaGetDevice();
    bool ok = true;
    std::string backend;
    for (int device : devices) {
        FastllmCudaSetDevice(device);
        const std::string selected = fastllm_ep8_mega_moe_backend_name();
        if (backend.empty()) backend = selected;
        ok = fastllm_ep8_mega_moe_supported() && selected == backend && ok;
    }
    FastllmCudaSetDevice(previous);
    return ok;
}
size_t FastllmCudaMimoEp8BuiltinPrefillWorkspaceBytes(int rows, int ranks) {
    return fastllm_ep8_mega_moe_prefill_workspace_bytes(rows, ranks);
}
struct Sm90EpPlacement {
    std::array<uint8_t, 256> logicalToPhysical;
    std::array<uint8_t, 256> physicalToLogical;
};

static std::vector<Sm90EpPlacement> ReadSm90EpPlacement(
        const char *path, const std::vector<std::vector<fastllm::Data *>> &layers) {
    std::ifstream input(path);
    fastllm::AssertInFastLLM(input.good(), "Cannot open SM90 expert placement.");
    std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()), error;
    const auto json = json11::Json::parse(contents, error);
    fastllm::AssertInFastLLM(error.empty() && json.is_object(), "Invalid SM90 expert placement JSON.");
    std::vector<Sm90EpPlacement> placement(layers.size());
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        if (layers[layer].empty()) continue;
        const auto &ids = json[std::to_string(layer)].array_items();
        fastllm::AssertInFastLLM(ids.size() == 256, "Expected 256 expert IDs in each routed layer.");
        std::array<bool, 256> seen{};
        for (int logical = 0; logical < 256; ++logical) {
            const double value = ids[logical].number_value();
            fastllm::AssertInFastLLM(ids[logical].is_number() && value >= 0 && value < 256,
                                     "Expert placement ID outside [0, 255].");
            const int physical = static_cast<int>(value);
            fastllm::AssertInFastLLM(value == physical && !seen[physical], "Expert placement must be a permutation.");
            seen[physical] = true;
            placement[layer].logicalToPhysical[logical] = physical;
            placement[layer].physicalToLogical[physical] = logical;
        }
    }
    return placement;
}

std::shared_ptr<FastllmCudaMimoEp8BuiltinMega> FastllmCudaCreateMimoEp8BuiltinMega(
        const std::vector<int> &devices,
        const std::vector<std::vector<std::vector<fastllm::Data *>>> &weights, int topk) {
    using namespace fastllm;
    AssertInFastLLM(FastllmCudaMimoEp8BuiltinMegaSupported(devices) && weights.size() == devices.size(),
                   "MiMo EP MegaMoE requires matching supported SM90 or SM100/103 GPUs.");
    const bool draft = topk == 3;
    const int experts = draft ? 128 : 256;
    AssertInFastLLM(draft || topk == 8, "Unsupported MiMo EP routing top-k.");
    int format = -1;
    // Validate the format across all resident experts before allocating arenas.
    // Dense layers have empty tables; experts on other ranks may be null.
    for (const auto &rank : weights) for (const auto &layer : rank) {
        if (layer.empty()) continue;
        AssertInFastLLM(layer.size() == size_t(2 + 2 * experts), "Invalid MiMo EP expert table.");
        for (size_t i = 2; i < layer.size(); ++i) if (layer[i]) {
            const auto &w = *layer[i];
            const bool fp8 = w.dataType == FP8_E4M3 && w.blockM == 128 && w.blockK == 128;
            const bool mxfp4 = FastllmCudaMimoIsMxfp4Expert(w);
            AssertInFastLLM((fp8 || mxfp4) && (format < 0 || format == (int)mxfp4),
                "MiMo EP requires uniformly FP8 or block-32 UE8M0 MXFP4 experts.");
            format = (int)mxfp4;
        }
    }
    AssertInFastLLM(format >= 0, "MiMo EP has no experts.");
    const bool mxfp4 = format == 1;
    struct RestoreDevice {
        int previous = FastllmCudaGetDevice();
        ~RestoreDevice() { FastllmCudaSetDevice(previous); }
    } restoreDevice;
    FastllmCudaSetDevice(devices.front());
    const bool hopper = FastllmCudaRuntimeArch() == 90;
    const bool hopperMxfp4 = hopper && mxfp4;
    AssertInFastLLM(!draft || hopperMxfp4, "The 128-expert MiMo EP draft requires SM90 MXFP4.");
    const bool ownsPacked = hopperMxfp4 || fastllm_ep8_mega_moe_owns_packed_weights();
    int prefillCapacity = 0;
    size_t bytes;
    if (draft) {
        bytes = fastllm_mxfp4_ep_draft_workspace(devices.size(), &prefillCapacity);
    } else if (hopperMxfp4) {
        bytes = fastllm_mxfp4_ep_workspace_bytes(devices.size());
        prefillCapacity = fastllm_mxfp4_ep_prefill_capacity();
    } else {
        bytes = fastllm_ep8_mega_moe_workspace_bytes(devices.size());
    }
    // Dedicated control storage must survive attention/cuBLAS calls. Sharing
    // the old transient scratch would race remote dispatch writes against a
    // later rank's memset.
    // The Hopper MXFP4 adapter reserves independent decode and prefill arenas before serving.
    const size_t budget = (hopperMxfp4 ? 1280ull : 512ull) * 1024 * 1024;
    AssertInFastLLM(bytes > 0 && bytes <= budget,
                   "MiMo EP symmetric workspace exceeds its memory budget.");
    auto state = std::make_shared<FastllmCudaMimoEp8BuiltinMega>();
    state->devices = devices;
    state->topk = topk;
    state->mxfp4PrefillCapacity = prefillCapacity;
    state->dualWorkspace = mxfp4 && devices.size() == 8 && FastllmCudaRuntimeArch() == 103 &&
                           bytes <= budget / 2;
    std::vector<const void *> peers, peers2;
    for (int r = 0; r < (int)devices.size(); ++r) {
        FastllmCudaSetDevice(devices[r]);
        auto rank = std::make_unique<FastllmCudaMimoEp8BuiltinMega::Rank>();
        rank->hopperMxfp4 = hopperMxfp4;
        // The builtin MegaMoE prefill path borrows scratch from peer ranks.
        if (!hopperMxfp4 && devices.size() > 1) rank->prefillReady = FastllmCudaEventCreate();
        rank->workspace.Resize({(int)bytes});
        rank->workspace.ToDevice(DataDevice::CUDA, {devices[r]}, false);
        rank->workspace.Allocate(false);
        const int initialized = hopperMxfp4
            ? fastllm_mxfp4_ep_init(rank->workspace.cudaData, bytes, devices.data(), r, devices.size())
            : fastllm_ep8_mega_moe_init_workspace(rank->workspace.cudaData, bytes, devices.data(), r, devices.size());
        AssertInFastLLM(initialized, hopperMxfp4 ? fastllm_mxfp4_ep_error() : fastllm_ep8_mega_moe_error());
        peers.push_back(rank->workspace.cudaData);
        if (state->dualWorkspace) {
            rank->workspace2.Resize({(int)bytes});
            rank->workspace2.ToDevice(DataDevice::CUDA, {devices[r]}, false);
            rank->workspace2.Allocate(false);
            const int init2 = fastllm_ep8_mega_moe_init_workspace(rank->workspace2.cudaData, bytes, devices.data(), r, devices.size());
            AssertInFastLLM(init2, fastllm_ep8_mega_moe_error());
            peers2.push_back(rank->workspace2.cudaData);
        }
        state->ranks.push_back(std::move(rank));
    }
    const int localExperts = experts / static_cast<int>(devices.size());
    std::vector<Sm90EpPlacement> placement;
    if (hopperMxfp4 && experts == 256 && topk == 8 && devices.size() == 8) {
        const char *path = std::getenv("FASTLLM_SM90_EP_PLACEMENT");
        if (path && *path) placement = ReadSm90EpPlacement(path, weights.front());
    }
    for (int r = 0; r < (int)devices.size(); ++r) {
        FastllmCudaSetDevice(devices[r]);
        auto &rank = *state->ranks[r];
        size_t released = 0;
        rank.layers.resize(weights[r].size(), nullptr);
        int moeIdx = 0;
        for (size_t l = 0; l < weights[r].size(); ++l) {
            if (weights[r][l].empty()) continue;
            if (r == 0) state->lastMoeLayer = int(l);
            const bool useSecondWs = state->dualWorkspace && ((moeIdx & 1) != 0);
            ++moeIdx;
            std::vector<const void *> gate, down, gs, ds;
            for (int e = r * localExperts; e < (r + 1) * localExperts; ++e) {
                for (int part = 0; part < 2; ++part) {
                    const int src = placement.empty() ? e : placement[l].physicalToLogical[e];
                    const int owner = src / localExperts;
                    Data *w = weights[owner][l][2 + src * 2 + part];
                    const std::vector<int> shape = part ? std::vector<int>{4096, 2048} : std::vector<int>{4096, 4096};
                    AssertInFastLLM(w && w->dims == shape && w->cudaData &&
                        w->dataDeviceIds == std::vector<int>{devices[owner]},
                        "MiMo EP requires complete experts on their assigned device.");
                    (part ? down : gate).push_back(w->cudaData);
                    if (mxfp4) continue;
                    AssertInFastLLM(w->scales.size() == (size_t)shape[0] * shape[1] / (128 * 128),
                        "MiMo EP requires complete 128x128 FP8 scales.");
                    // Native MergeMOE creates scales plus an unused zero-bias
                    // allocation for every TP shard. EP8 needs only the scales.
                    auto scale = std::make_unique<Data>(FLOAT32, std::vector<int>{(int)w->scales.size()}, w->scales);
                    scale->ToDevice(DataDevice::CUDA, {devices[r]}, true);
                    (part ? ds : gs).push_back(scale->cudaData);
                    rank.scales.push_back(std::move(scale));
                }
            }
            if (hopperMxfp4) {
                rank.layers[l] = fastllm_mxfp4_ep_create_shape(gate.data(), down.data(), rank.workspace.cudaData,
                    bytes, peers.data(), r, devices.size(), experts, topk);
            } else if (mxfp4) {
                rank.layers[l] = fastllm_ep8_mega_moe_create_mxfp4(gate.data(), down.data(),
                    useSecondWs ? rank.workspace2.cudaData : rank.workspace.cudaData,
                    bytes, useSecondWs ? peers2.data() : peers.data(), r, l, devices.size());
            } else {
                rank.layers[l] = fastllm_ep8_mega_moe_create(gate.data(), down.data(), gs.data(), ds.data(),
                    rank.workspace.cudaData, bytes, peers.data(), r, l, devices.size());
            }
            AssertInFastLLM(rank.layers[l] != nullptr,
                hopperMxfp4 ? fastllm_mxfp4_ep_error() : fastllm_ep8_mega_moe_error());
            if (!placement.empty())
                AssertInFastLLM(fastllm_mxfp4_ep_set_map(rank.layers[l], placement[l].logicalToPhysical.data()),
                                fastllm_mxfp4_ep_error());
            // create() completes packing before the source layer is retired.
            if (ownsPacked) {
                for (int e = r * localExperts; e < (r + 1) * localExperts; ++e) {
                    const int src = placement.empty() ? e : placement[l].physicalToLogical[e];
                    const int owner = src / localExperts;
                    if (owner != r) FastllmCudaSetDevice(devices[owner]);
                    released += ReleasePackedMoeSource(*weights[owner][l][2 + src * 2], devices.size() == 1);
                    released += ReleasePackedMoeSource(*weights[owner][l][3 + src * 2], devices.size() == 1);
                    if (owner != r) FastllmCudaSetDevice(devices[r]);
                }
                // Local model weights may come from the CUDA allocation pool.
                if (devices.size() == 1) FastllmCudaReleaseIdleCachedBuffers(devices[r]);
                rank.scales.clear();
            }
        }
        fprintf(stderr, "[MegaMoE] gpu=%d original_bytes_released=%zu packed_owner=%d\n",
            devices[r], released, ownsPacked ? 1 : 0);
        printf("MIMO_EP_MEGA ranks=%d gpu=%d experts=%d inter=2048 %s workspace=%zu max_rows=%d Graph-ready backend=builtin\n",
               (int)devices.size(), devices[r], localExperts, mxfp4 ? "MXFP4-W4A8" : "W8A8", bytes * (state->dualWorkspace ? 2 : 1),
               hopperMxfp4 ? fastllm_mxfp4_ep_capacity() : fastllm_ep8_mega_moe_decode_capacity(4096, (int)devices.size()));
    }
    return state;
}
void FastllmCudaMimoEp8BuiltinPrefillReduceScatter(FastllmCudaMimoEp8BuiltinMega &state, int rank,
                                          fastllm::Data &output) {
    using namespace fastllm;
    const int ranks = (int)state.devices.size();
    const uint64_t elements = output.Count(0);
    AssertInFastLLM(rank >= 0 && rank < ranks && elements > 0 && elements % ranks == 0 &&
        elements / ranks <= std::numeric_limits<int>::max() &&
        output.cudaData && output.dataType == BFLOAT16 &&
        output.dataDevice == DataDevice::CUDA &&
        output.dataDeviceIds.size() == 1 && output.dataDeviceIds[0] == state.devices[rank],
        "Invalid MiMo EP prefill ReduceScatter tensor.");
    const int count = (int)(elements / ranks);
    state.WaitForOutputs();
    const bool ok = FastllmNcclReduceScatter(output.cudaData,
        (uint16_t *)output.cudaData + (size_t)rank * count,
        count, output.dataType, state.devices[rank]);
    state.WaitForOutputs();
    AssertInFastLLM(ok, "MiMo EP prefill ReduceScatter failed.");
}
void FastllmCudaMimoEp8BuiltinPrefillAllGather(FastllmCudaMimoEp8BuiltinMega &state, int rank,
                                      fastllm::Data &output) {
    // Gather in place on each worker's compute stream. This eager-only path
    // needs neither zero padding nor another collective arena.
    using namespace fastllm;
    const int ranks = (int)state.devices.size();
    AssertInFastLLM(rank >= 0 && rank < ranks && output.dims.size() == 2 &&
        output.dims[0] > 0 && output.dims[1] > 0 && output.cudaData &&
        output.dataDevice == DataDevice::CUDA &&
        output.dataDeviceIds == std::vector<int>{state.devices[rank]} &&
        (output.dataType == BFLOAT16 || output.dataType == INT32 || output.dataType == FLOAT32),
        "Invalid MiMo EP prefill AllGather tensor.");
    const int total = output.dims[0];
    const size_t rowBytes = (size_t)output.dims[1] * output.unitSize;
    if (total % ranks == 0) {
        // The collective consumes and produces on each worker's compute
        // stream. Rendezvous only for submission, never for GPU completion.
        const int rows = total / ranks;
        state.WaitForOutputs();
        AssertInFastLLM(FastllmNcclAllGather(
            (const uint8_t *)output.cudaData + (size_t)rank * rows * rowBytes,
            output.cudaData, rows * output.dims[1], output.dataType, state.devices[rank]),
            "MiMo EP prefill AllGather failed.");
        state.WaitForOutputs();
        return;
    }
    if (ranks == 8) {
        std::vector<int> counts(ranks);
        for (int peer = 0; peer < ranks; ++peer) {
            const int64_t rows = (int64_t)total * (peer + 1) / ranks - (int64_t)total * peer / ranks;
            AssertInFastLLM(rows * output.dims[1] <= std::numeric_limits<int>::max(),
                "MiMo EP prefill AllGather shard is too large.");
            counts[peer] = rows * output.dims[1];
        }
        AssertInFastLLM(FastllmNcclAllGatherVInplace(output.cudaData, counts,
            output.dataType, state.devices[rank]), "MiMo EP prefill AllGatherV failed.");
        return;
    }
    // Four-rank direct copies retain better large-shard bandwidth on H20.
    state.ranks[rank]->output = output.cudaData;
    FastllmCudaSyncCurrentThreadStream();
    state.WaitForOutputs();
    for (int step = 1; step < ranks; ++step) {
        const int peer = (rank + step) % ranks;
        const size_t first = (int64_t)total * peer / ranks;
        const size_t rows = (int64_t)total * (peer + 1) / ranks - first;
        if (!rows) continue;
        AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(state.devices[rank],
            (uint8_t *)output.cudaData + first * rowBytes, state.devices[peer],
            (const uint8_t *)state.ranks[peer]->output + first * rowBytes,
            rows * rowBytes), "MiMo EP peer output copy failed.");
    }
    FastllmCudaSyncCurrentThreadStream();
    state.WaitForOutputs();
}
static int PrepareMimoEpPrefill(FastllmCudaMimoEp8BuiltinMega &state, int rank, void *handle,
        int total, fastllm::Data *prefillScratch, const fastllm::Data &input,
        const void **prefillPeers) {
    using namespace fastllm;
    int capacity = 0;
    const int ranks = state.devices.size();
    // Eligibility uses the common input shape so every rank participates even
    // when one local buffer is unavailable. Router FP32 input is dead here;
    // its caller releases all peer readers before reusing the arena.
    if (FastllmCudaMimoEp8BuiltinPrefillWorkspaceBytes(total, state.devices.size())) {
        auto &local = *state.ranks[rank];
        local.prefillScratch = nullptr;
        int prefillCapacity = 0;
        if (prefillScratch && !prefillScratch->isFake && prefillScratch->dataType == FLOAT32 &&
            prefillScratch->dataDevice == DataDevice::CUDA &&
            prefillScratch->dataDeviceIds == std::vector<int>{state.devices[rank]} &&
            !prefillScratch->dims.empty() && prefillScratch->dims.back() == 4096 &&
            prefillScratch->cudaData != input.cudaData) {
            prefillCapacity = fastllm_ep8_mega_moe_prepare_prefill(
                handle, prefillScratch->cudaData, prefillScratch->expansionBytes, total);
            AssertInFastLLM(prefillCapacity >= 0, fastllm_ep8_mega_moe_error());
            if (prefillCapacity) local.prefillScratch = prefillScratch->cudaData;
        }
        FastllmCudaEventRecordCurrentThread(local.prefillReady);
        state.WaitForOutputs();
        bool ready = true;
        for (const auto &peer : state.ranks) ready = ready && peer->prefillScratch;
        if (ready) {
            capacity = prefillCapacity;
            for (int r = 0; r < ranks; ++r) {
                const auto &peer = state.ranks[r];
                FastllmCudaCurrentThreadStreamWaitEvent(peer->prefillReady);
                prefillPeers[r] = peer->prefillScratch;
            }
        }
        // Every wait must capture this generation before a fast worker can
        // re-record an event during the next layer's preparation.
        state.WaitForOutputs();
    }
    return capacity;
}
bool FastllmCudaGetMimoEp8BuiltinMegaInputBuffers(FastllmCudaMimoEp8BuiltinMega &state, int rank, int layer,
        int maxRows, bool graphVerify, void **qx, void **sf, void **qi, void **qs, void **combineReady, int *ranks) {
    if (rank < 0 || size_t(rank) >= state.ranks.size() || !state.ranks[rank] || maxRows <= 0) return false;
    const auto &local = *state.ranks[rank];
    if (local.hopperMxfp4 || size_t(layer) >= local.layers.size() || !local.layers[layer]) return false;
    const int nRanks = int(state.devices.size());
    const int capacity = fastllm_ep8_mega_moe_decode_capacity(maxRows * nRanks, nRanks);
    if (capacity <= 0 || maxRows > capacity) return false;
    if (graphVerify && maxRows <= FastllmMegaVerifyRows && !state.dualWorkspace) return false;
    FastllmMimoMegaInputBuffers bufs{};
    if (!fastllm_ep8_mega_moe_input_buffers(local.layers[layer], capacity, &bufs)) return false;
    *qx = bufs.qx; *sf = bufs.sf; *qi = bufs.qi; *qs = bufs.qs;
    *combineReady = bufs.combineReady; *ranks = bufs.ranks;
    return true;
}
void FastllmCudaRunMimoEp8BuiltinMegaLocal(FastllmCudaMimoEp8BuiltinMega &state, int rank, int layer,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, int maxRows, const int *liveKeys, fastllm::Data *prefillScratch,
        bool graphVerify, bool prepacked = false) {
    using namespace fastllm;
    AssertInFastLLM(input.dataType == BFLOAT16 && input.dims.size() == 2 &&
        input.dims[1] == 4096 && input.dims[0] >= 0 && input.dims[0] <= maxRows && maxRows > 0 &&
        maxRows <= std::numeric_limits<int>::max() / (int)state.devices.size(),
        "Invalid local MiMo EP input shape.");
    const int rows = input.dims[0];
    AssertInFastLLM(index.dims == std::vector<int>({rows, state.topk}) && score.dims == index.dims,
        "Invalid local MiMo EP routing shape.");
    output.dataType = BFLOAT16;
    // Empty sources still join the EP barriers. Keep a valid scratch pointer
    // for their zero-row dispatch; no token payload is read or written.
    output.Resize({std::max(1, rows), 4096});
    output.ToDevice(DataDevice::CUDA, {state.devices.at(rank)}, false);
    output.Allocate(false);
    output.Resize(input.dims);
    const auto &local = *state.ranks.at(rank);
    void *handle = local.layers.at(layer);
    AssertInFastLLM(handle != nullptr, "Missing local MiMo EP layer handle.");
    int capacity = local.hopperMxfp4 ? (maxRows > fastllm_mxfp4_ep_capacity()
        ? state.mxfp4PrefillCapacity : fastllm_mxfp4_ep_capacity())
        : fastllm_ep8_mega_moe_decode_capacity(maxRows * state.devices.size(), state.devices.size());
    const bool fusedVerify = !prepacked && graphVerify && maxRows <= FastllmMegaVerifyRows;
    const void *prefillPeers[8]{};
    if (prefillScratch && local.prefillReady) {
        // Use a common maximum, including idle sources and unequal DP loads.
        // Decode/Graph calls never enter these eager workspace rendezvous.
        const int prefillCapacity = PrepareMimoEpPrefill(state, rank, handle,
            maxRows * state.devices.size(), prefillScratch, input, prefillPeers);
        if (prefillCapacity) capacity = prefillCapacity;
    }
    const bool wide = graphVerify && state.wide && maxRows > capacity;
    if (wide) capacity = state.wideCapacity;
    for (int first = 0; first < maxRows; first += capacity) {
        const int start = std::min(first, rows), count = std::max(0, std::min(capacity, rows - start));
        const void *x = rows ? (const uint16_t *)input.cudaData + (size_t)start * 4096 : output.cudaData;
        void *y = (uint16_t *)output.cudaData + (size_t)start * 4096;
        const int32_t *idx = rows ? (const int32_t *)index.cudaData + start * state.topk : (const int32_t *)output.cudaData;
        const float *scores = rows ? (const float *)score.cudaData + start * state.topk : (const float *)output.cudaData;
        const int ok = local.hopperMxfp4
            ? fastllm_mxfp4_ep_run(handle, x, y, idx, scores, count, std::min(capacity, maxRows - first),
                liveKeys ? liveKeys + start : nullptr)
            : wide ? fastllm_ep8_mega_moe_run_wide(handle, state.wide.get(), x, y, idx, scores, count,
                liveKeys ? liveKeys + start : nullptr)
            : prefillPeers[0]
            ? fastllm_ep8_mega_moe_run_prefill(handle, prefillPeers, x, y, idx, scores, count)
            : (fusedVerify ? fastllm_ep8_mega_moe_run_verify
                : (prepacked && first == 0 && maxRows <= capacity)
                    ? ((graphVerify && !wide && !prefillScratch && state.dualWorkspace && layer < state.lastMoeLayer)
                        ? fastllm_ep8_mega_moe_run_batched_prepacked_noclean
                        : fastllm_ep8_mega_moe_run_batched_prepacked)
                    : fastllm_ep8_mega_moe_run_batched)(handle, x, y, idx, scores, count, capacity,
                liveKeys ? liveKeys + start : nullptr);
        if (!ok)
            throw std::runtime_error(std::string("Local MiMo EP launch failed: ") +
                (local.hopperMxfp4 ? fastllm_mxfp4_ep_error() : fastllm_ep8_mega_moe_error()));
    }

    if (prefillPeers[0]) {
        // The next layer overwrites borrowed router scratch and resets EP
        // control data. A fast/empty source must not race slower peer readers.
        FastllmCudaEventRecordCurrentThread(state.ranks[rank]->prefillReady);
        state.WaitForOutputs();
        for (const auto &peer : state.ranks)
            FastllmCudaCurrentThreadStreamWaitEvent(peer->prefillReady);
        state.WaitForOutputs();
    }
}
bool FastllmCudaRunMimoEp8BuiltinMega(FastllmCudaMimoEp8BuiltinMega &state, int rank, int layer,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, bool graphDecode, fastllm::Data *residual,
        const fastllm::Data *normWeight, fastllm::Data *normOutput, float eps,
        fastllm::Data *prefillScratch, const int *liveKeys) {
    using namespace fastllm;
    AssertInFastLLM(input.dataType == BFLOAT16 && input.dims.size() == 2 &&
        input.dims[1] == 4096, "Invalid MiMo EP input shape.");
    const int ranks = (int)state.devices.size();
    const int total = input.dims[0];
    const int begin = (int)((int64_t)total * rank / ranks);
    const int shard = (int)((int64_t)total * (rank + 1) / ranks) - begin;
    const bool localRouting = total >= ranks &&
        index.dims == std::vector<int>({shard, state.topk});
    AssertInFastLLM((localRouting || index.dims == std::vector<int>({total, state.topk})) &&
        score.dims == index.dims, "Invalid MiMo EP routing shape.");
    output.dataType = BFLOAT16;
    output.Resize(input.dims);
    output.ToDevice(DataDevice::CUDA, {state.devices.at(rank)}, false);
    output.Allocate(false);
    const auto &local = *state.ranks.at(rank);
    void *handle = local.layers.at(layer);
    AssertInFastLLM(handle != nullptr, "Missing MiMo EP layer handle.");
    int capacity = local.hopperMxfp4 ? (graphDecode ? fastllm_mxfp4_ep_capacity() : state.mxfp4PrefillCapacity)
        : fastllm_ep8_mega_moe_decode_capacity(total, ranks);
    const void *prefillPeers[8]{};
    if (!graphDecode && local.prefillReady) {
        const int prefillCapacity = PrepareMimoEpPrefill(state, rank, handle,
            total, prefillScratch, input, prefillPeers);
        if (prefillCapacity) capacity = prefillCapacity;
    }
    auto run = [&](int start, int rows, int commonRows) {
        const int routeStart = localRouting ? start - begin : start;
        const void *x = (const uint16_t *)input.cudaData + (size_t)start * 4096;
        void *y = (uint16_t *)output.cudaData + (size_t)start * 4096;
        const int32_t *idx = (const int32_t *)index.cudaData + routeStart * state.topk;
        const float *scores = (const float *)score.cudaData + routeStart * state.topk;
        const int ok = local.hopperMxfp4 ?
            fastllm_mxfp4_ep_run(handle, x, y, idx, scores, rows, commonRows, liveKeys ? liveKeys + start : nullptr) :
            !prefillPeers[0] ?
            fastllm_ep8_mega_moe_run_batched(handle, x, y, idx, scores, rows, capacity, liveKeys ? liveKeys + start : nullptr) :
            fastllm_ep8_mega_moe_run_prefill(handle, prefillPeers, x, y, idx, scores, rows);
        if (!ok)
            throw std::runtime_error(std::string("MiMo EP launch failed: ") +
                (local.hopperMxfp4 ? fastllm_mxfp4_ep_error() : fastllm_ep8_mega_moe_error()));
    };
    const int replicatedCapacity = local.hopperMxfp4 ? fastllm_mxfp4_ep_capacity() : capacity;
    if (total <= replicatedCapacity && !localRouting) {
        run(0, total, total);
        return false;
    }

    // Dispatch each token from one rank, using the selected bounded arena.
    // All ranks execute the same number of rounds, including empty shards.
    const int rounds = (int)(((int64_t)total + ranks * capacity - 1) / (ranks * capacity));
    for (int round = 0; round < rounds; ++round) {
        const int start = round * capacity;
        const int commonRows = std::min(capacity, (total + ranks - 1) / ranks - start);
        run(begin + std::min(start, shard), std::max(0, std::min(capacity, shard - start)), commonRows);
    }
    if (graphDecode) {
        if (localRouting && residual && normWeight && normOutput) {
            AssertInFastLLM(residual->dataType == BFLOAT16 && residual->Count(0) == total * 4096 &&
                normWeight->dataType == FLOAT32 && normWeight->Count(0) == 4096,
                "Invalid MiMo EP residual/RMSNorm shape.");
            normOutput->dataType = BFLOAT16;
            normOutput->Resize(residual->dims);
            normOutput->ToDevice(output.dataDevice, output.dataDeviceIds, false);
            normOutput->Allocate(false);
            if (FastllmCudaCustomAllGatherAddRMSNorm(output.cudaData, residual->cudaData,
                    (const float *)normWeight->cudaData, normOutput->cudaData,
                    total * 4096, 4096, eps, BFLOAT16, state.devices[rank])) return true;
        }
        if (localRouting && total % ranks == 0 && FastllmCudaCustomAllGatherRows(output.cudaData,
                total * 4096, 4096, BFLOAT16, state.devices[rank]))
            return false;
        // Each rank has written its slice in-place. NCCL records the exchange
        // on the same stream, using the persistent bounded MoE workspace.
        if (total % ranks == 0) {
            AssertInFastLLM(FastllmNcclAllGather(
                (const uint16_t *)output.cudaData + (size_t)begin * 4096,
                output.cudaData, shard * 4096, BFLOAT16, state.devices[rank]),
                "MiMo EP decode AllGather failed.");
        } else {
            // Graph-safe fallback for unequal owner slices. All ranks enqueue
            // the same broadcasts; no host rendezvous or temporary tensor.
            for (int peer = 0; peer < ranks; ++peer) {
                const int first = (int64_t)total * peer / ranks;
                const int count = (int64_t)total * (peer + 1) / ranks - first;
                if (count) FastllmNcclBroadcast(
                    (uint16_t *)output.cudaData + (size_t)first * 4096,
                    count * 4096, BFLOAT16, state.devices[peer], state.devices[rank]);
            }
        }
        return false;
    }
    if (localRouting && residual && normWeight && normOutput) {
        // Keep residuals local between consecutive MoE layers. Gather the
        // normalized input needed by the next TP projection, not raw MoE output.
        normOutput->dataType = BFLOAT16;
        normOutput->Resize(residual->dims);
        normOutput->ToDevice(output.dataDevice, output.dataDeviceIds, false);
        normOutput->Allocate(false);
        const size_t offset = (size_t)begin * 4096 * sizeof(uint16_t);
        Data localResidual(BFLOAT16, {shard, 4096}), localOutput, localNorm;
        localResidual.FakeFrom(*residual, offset);
        localOutput.FakeFrom(output, offset);
        localNorm.FakeFrom(*normOutput, offset);
        FastllmCudaNaiveAddDecodeRMSNorm(localResidual, localOutput, *normWeight, eps, localNorm);
        Data gathered(BFLOAT16, {total, 4096});
        gathered.FakeFrom(*normOutput, 0);
        FastllmCudaMimoEp8BuiltinPrefillAllGather(state, rank, gathered);
        return true;
    }
    FastllmCudaMimoEp8BuiltinPrefillAllGather(state, rank, output);
    return false;
}
#else
struct FastllmCudaMimoEp8BuiltinMega {};
bool FastllmCudaMimoEp8BuiltinMegaWeights(FastllmCudaMimoEp8BuiltinMega &, int, int, const void **, bool *) { return false; }
bool FastllmCudaMimoEp8BuiltinMegaOwnsPackedWeights(int) { return false; }
bool FastllmCudaGetMimoEp8BuiltinMegaInputBuffers(FastllmCudaMimoEp8BuiltinMega &, int, int,
    int, bool, void **, void **, void **, void **, void **, int *) { return false; }
void FastllmCudaRunMimoEp8BuiltinMegaLocal(FastllmCudaMimoEp8BuiltinMega &, int, int, const fastllm::Data &,
    const fastllm::Data &, const fastllm::Data &, fastllm::Data &, int, const int *, fastllm::Data *, bool, bool = false) {
    throw std::runtime_error("MiMo EP MegaMoE local rows require the SM90 backend.");
}
void FastllmCudaMimoEp8BuiltinPrefillReduceScatter(FastllmCudaMimoEp8BuiltinMega &, int, fastllm::Data &) {
    throw std::runtime_error("MiMo EP MegaMoE is unavailable.");
}
bool FastllmCudaMimoEp8BuiltinMegaSupported(const std::vector<int> &) { return false; }
size_t FastllmCudaMimoEp8BuiltinPrefillWorkspaceBytes(int, int) { return 0; }
std::shared_ptr<FastllmCudaMimoEp8BuiltinMega> FastllmCudaCreateMimoEp8BuiltinMega(const std::vector<int> &,
    const std::vector<std::vector<std::vector<fastllm::Data *>>> &, int) { return {}; }
void FastllmCudaMimoEp8BuiltinPrefillAllGather(FastllmCudaMimoEp8BuiltinMega &, int, fastllm::Data &) {
    throw std::runtime_error("MiMo EP prefill AllGather requires the SM90 backend.");
}
bool FastllmCudaRunMimoEp8BuiltinMega(FastllmCudaMimoEp8BuiltinMega &, int, int, const fastllm::Data &,
    const fastllm::Data &, const fastllm::Data &, fastllm::Data &, bool, fastllm::Data *,
    const fastllm::Data *, fastllm::Data *, float, fastllm::Data *, const int *) {
    throw std::runtime_error("MiMo EP MegaMoE requires a Linux CUDA build containing the SM90 backend.");
}
#endif
