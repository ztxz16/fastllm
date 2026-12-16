#pragma once

namespace {

struct OrdinaryPrefillWorkspace {
    int device = -1;
    cudaStream_t copyStream = nullptr;
    cudaStream_t d2hStream = nullptr;
    cudaEvent_t inputReady = nullptr;
    cudaEvent_t metaDone = nullptr;
    cudaEvent_t inputDone = nullptr;
    cudaEvent_t startEv = nullptr;
    cudaEvent_t resEndEv = nullptr;
    cudaEvent_t endEv = nullptr;
    cudaEvent_t stageReady[2]{};
    cudaEvent_t computeDone[2]{};

    // A ring of canonical records is shared by two consecutive Volta layers.
    // The slot map is valid for immutable NUMA weights, never for cache slots.
    std::unique_ptr<void, decltype(&FastllmCudaFree)> sm70Staging{nullptr, FastllmCudaFree};
    int stagedTable = -1, stagedEnd = 0, stagedCount = 0;
    std::vector<int> stagedSlots;

    fastllm::cuda::MappedHostBuffer hostBuf;
    size_t hostBytes = 0;

    uint8_t *devStaging = nullptr;
    size_t devStagingBytes = 0;
    float *devGate = nullptr;
    size_t devGateBytes = 0;
    int *devOrder = nullptr;
    size_t devOrderBytes = 0;
    ExchangeTile *devTiles = nullptr;
    size_t devTilesBytes = 0;

    std::vector<std::vector<int>> numaWorkers;
    bool numaWorkersInit = false;

    int cpuSamples = 0;
    int gpuResSamples = 0;
    int gpuStageSamples = 0;
    double cpuUnitUs = 0.12;
    double gpuResUnitUs = 0.08;
    double gpuStageUnitUs = 38.0;
    double cpuOverheadUs = 75.0;

    bool hasPendingTiming = false;
    bool pendingHasRes = false;
    bool pendingHasStage = false;
    double pendingResUnits = 0.0;
    double pendingStageUnits = 0.0;

    bool Init(int dev) {
        if (device >= 0) return true;
        device = dev;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        bool ok =
            cudaStreamCreateWithFlags(&copyStream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaStreamCreateWithFlags(&d2hStream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&inputReady, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&metaDone, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&inputDone, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreate(&startEv) == cudaSuccess &&
            cudaEventCreate(&resEndEv) == cudaSuccess &&
            cudaEventCreate(&endEv) == cudaSuccess &&
            cudaEventCreateWithFlags(&stageReady[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&stageReady[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&computeDone[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&computeDone[1], cudaEventDisableTiming) == cudaSuccess;
        cudaSetDevice(prev);
        if (!ok) {
            cudaGetLastError();
            Destroy();
        }
        return ok;
    }

    void Destroy() {
        if (device < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        if (hasPendingTiming && endEv) {
            cudaEventSynchronize(endEv);
            hasPendingTiming = false;
        }
        cudaStreamSynchronize(cudaStreamPerThread);
        if (copyStream) { cudaStreamSynchronize(copyStream); cudaStreamDestroy(copyStream); copyStream = nullptr; }
        if (d2hStream) { cudaStreamSynchronize(d2hStream); cudaStreamDestroy(d2hStream); d2hStream = nullptr; }
        auto killEv = [](cudaEvent_t &e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
        killEv(inputReady); killEv(metaDone); killEv(inputDone);
        killEv(startEv); killEv(resEndEv); killEv(endEv);
        killEv(stageReady[0]); killEv(stageReady[1]);
        killEv(computeDone[0]); killEv(computeDone[1]);
        if (devStaging) { cudaFree(devStaging); devStaging = nullptr; devStagingBytes = 0; }
        if (devGate) { cudaFree(devGate); devGate = nullptr; devGateBytes = 0; }
        if (devOrder) { cudaFree(devOrder); devOrder = nullptr; devOrderBytes = 0; }
        if (devTiles) { cudaFree(devTiles); devTiles = nullptr; devTilesBytes = 0; }
        sm70Staging.reset();
        hostBuf.Reset();
        hostBytes = 0;
        cudaSetDevice(prev);
        device = -1;
    }

    ~OrdinaryPrefillWorkspace() { Destroy(); }
};

} // namespace

#ifdef USE_NUMAS
static OrdinaryPrefillWorkspace *GetOrdinaryPrefillWorkspace(DeviceCache &cache) {
    if (!cache.ordinaryPrefill) {
        auto ptr = std::make_shared<OrdinaryPrefillWorkspace>();
        if (!ptr->Init(cache.device)) return nullptr;
        cache.ordinaryPrefill = std::move(ptr);
    }
    auto *ws = static_cast<OrdinaryPrefillWorkspace *>(cache.ordinaryPrefill.get());
    return ws->device == cache.device ? ws : nullptr;
}

// NUMA rows contain a float header followed by groups of 8 code bytes
// and one original E4M3 scale byte. Read 32 consecutive groups per warp
// once across PCIe, then separate the two planes in device memory.
static __global__ void Sm70LoadPackedExperts(fastllm::cuda::SharedExpertLayout layout,
        void *const *pointers, const uint8_t *metadata, uint8_t *records,
        const int *sources, const int *slots, int count) {
    __shared__ uint4 tiles[16][19];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    constexpr int gateTiles = 1024 * 4, totalTiles = gateTiles + 2048;
    for (int i = blockIdx.x * 16 + warp; i < count * totalTiles; i += gridDim.x * 16) {
        const int request = i / totalTiles, tile = i % totalTiles;
        const int expert = sources[request], part = tile >= gateTiles;
        const auto &w = layout.weights[part];
        const int physical = part ? tile - gateTiles : tile / 4;
        const int row = part ? physical : (physical / 2 + (physical & 1) * 512);
        const int group = part ? 0 : tile % 4;
        const int shard = physical / w.rowsPerShard;
        const auto *src = static_cast<const uint8_t *>(pointers[(expert * 2 + part) * layout.shards + shard]) +
            (physical % w.rowsPerShard) * w.rowStride + sizeof(float) + group * 288;
        // Each shard starts and ends on a 16-byte boundary.
        const int skew = uintptr_t(src) & 15;
        if (lane < 18 + (skew != 0))
            tiles[warp][lane] = reinterpret_cast<const uint4 *>(src - skew)[lane];
        __syncwarp();
        const auto *p = reinterpret_cast<const uint32_t *>(tiles[warp]) + (skew + lane * 9) / 4;
        const int shift = (lane & 3) * 8;
        const uint2 codes = make_uint2(__funnelshift_r(p[0], p[1], shift), __funnelshift_r(p[1], p[2], shift));
        const uint8_t scale = p[2] >> shift;
        __syncwarp();
        auto *record = records + size_t(slots[request]) * layout.recordBytes;
        auto *dst = record + w.destinationOffset;
        const int block = row * (part ? 32 : 128) + group * 32 + lane;
        reinterpret_cast<uint2 *>(dst)[block] = codes;
        dst[w.rows * w.rowBytes + block] = scale;
        if (!tile && !lane) {
            const auto &span = layout.auxiliary[2];
            *reinterpret_cast<uint4 *>(record + span.destinationOffset) =
                *reinterpret_cast<const uint4 *>(metadata + size_t(expert) * layout.auxiliaryBytes + span.sourceOffset);
        }
    }
}

// Volta consumes selected experts in two grouped GEMMs using one layer of scratch.
static bool RunSm70CachedPrefill(OffloadGroup &group, DeviceCache &cache, int table,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights) {
    const auto &l = group.layout;
    const auto &layout = group.sharedLayout;
    const int n = input.dims[0], top = index.dims[1], experts = l.experts;
    if (n < 512 || n > 16384 || index.dims[0] != n || top != 8 || experts != 256 ||
        l.hidden != 2048 || l.inter != 512 || !layout.shards || !group.deviceHostRecords ||
        !cache.numaPointers || cache.prefillOwnerCount != 1 ||
        fastllm::qwen4::Sm70StrictReduction()) return false;
    FastllmCudaMoePrefillResidents residents;
    if (!FastllmCudaGetMoePrefillResidents(weights, experts, residents)) return false;
    const auto stream = cudaStreamPerThread;
    const int routes = n * top;
    std::vector<int> ids(routes);
    std::vector<float> scores(routes);
    checkCudaErrors("SM70 prefill routes", cudaMemcpyAsync(ids.data(), index.cudaData,
        routes * sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("SM70 prefill scores", cudaMemcpyAsync(scores.data(), score.cudaData,
        routes * sizeof(float), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("SM70 prefill readback", cudaStreamSynchronize(stream));
    std::vector<int> active(experts);
    for (int id : ids) {
        if (unsigned(id) >= unsigned(experts)) return false;
        active[id] = 1;
    }
    auto *ws = GetOrdinaryPrefillWorkspace(cache);
    if (!ws) return false;
    const size_t dataBytes = size_t(experts) * l.recordStride;
    const size_t tableBytes = experts * sizeof(uint8_t *);
    struct Transfer { int ids[256], slots[256], counts[2]; };
    if (!ws->sm70Staging) {
        void *ptr = nullptr;
        if (FastllmCudaTryMalloc(&ptr, dataBytes + tableBytes + sizeof(Transfer)) ==
                FASTLLM_CUDA_TRY_MALLOC_ERROR) throw std::runtime_error("SM70 expert staging failed");
        if (!ptr) return false;
        ws->sm70Staging.reset(ptr);
    }
    auto *base = static_cast<uint8_t *>(ws->sm70Staging.get());
    auto **devRecords = reinterpret_cast<const uint8_t **>(base + dataBytes);
    auto *devList = reinterpret_cast<Transfer *>(base + dataBytes + tableBytes);
    checkCudaErrors("SM70 prefetched experts", cudaStreamWaitEvent(stream, ws->stageReady[0], 0));

    // A layer can be skipped, or an admission can change residency after the
    // prediction. Resolve actual hits first, then fill any remaining misses.
    const bool predicted = ws->stagedTable == table;
    int cursor = predicted ? ws->stagedEnd : 0;
    int used = predicted ? ws->stagedCount : 0;
    ws->stagedTable = -1;
    std::vector<const uint8_t *> records(experts);
    std::unordered_set<int> candidates;
    Transfer transfer{};
    int count = 0;
    auto stage = [&](int e) {
        const int slot = cursor;
        cursor = (cursor + 1) % experts;
        transfer.ids[count] = e;
        transfer.slots[count++] = slot;
        return slot;
    };
    const bool compact = weights[2]->dataType == fastllm::NVFP4_BLOCK_16_E4M3_PACKED &&
        weights[3]->dataType == fastllm::NVFP4_BLOCK_16_E4M3_PACKED &&
        !((layout.weights[0].shardBytes | layout.weights[1].shardBytes | layout.auxiliaryBytes) & 15);
    auto copy = [&](int layer, int pass, cudaStream_t queue) {
        const size_t first = size_t(layer) * experts;
        const int offset = pass ? transfer.counts[0] : 0;
        auto **pointers = cache.numaPointers + first * 2 * layout.shards;
        const auto *metadata = group.deviceHostRecords + first * layout.auxiliaryBytes;
        if (compact) {
            Sm70LoadPackedExperts<<<8, 512, 0, queue>>>(layout, pointers, metadata, base,
                devList->ids + offset, devList->slots + offset, transfer.counts[pass]);
            return cudaGetLastError() == cudaSuccess;
        }
        return fastllm::cuda::CopySharedExpertRecords(layout, pointers, metadata, base,
            devList->ids + offset, devList->slots + offset, devList->counts + pass,
            transfer.counts[pass], cache.copyLaunch, queue);
    };
    for (int e = 0; e < experts; ++e) {
        records[e] = static_cast<const uint8_t *>(residents.weights[2 * e]);
        if (!active[e] || records[e]) continue;
        candidates.insert(e + 1);
        int slot = predicted ? ws->stagedSlots[e] : -1;
        if (slot < 0) slot = stage(e);
        records[e] = base + size_t(slot) * l.recordStride;
    }
    if (count) {
        used += count;
        transfer.counts[0] = count;
        checkCudaErrors("SM70 expert misses", cudaMemcpyAsync(devList, &transfer, sizeof(transfer),
                                                              cudaMemcpyHostToDevice, stream));
        if (!copy(table, 0, stream)) return false;
    }
    checkCudaErrors("SM70 expert table", cudaMemcpyAsync(devRecords, records.data(), tableBytes,
                                                          cudaMemcpyHostToDevice, stream));

    // For long prompts, predict cold experts from the fenced residency mirror.
    // Upload both lists before publishing any cache changes. Only the second
    // transfer reuses slots still needed by this layer's projections.
    const int next = table + 1;
    const bool lookahead = compact && n >= 4096 && next < int(group.tableKeys.size()) &&
        group.expertDevices.empty() && (group.cacheDevices[next] < 0 || group.cacheDevices[next] == cache.device);
    auto prefetch = [&](int pass) {
        if (!transfer.counts[pass]) return;
        checkCudaErrors("SM70 staging released", cudaEventRecord(ws->computeDone[pass], stream));
        checkCudaErrors("SM70 staging acquired", cudaStreamWaitEvent(ws->copyStream, ws->computeDone[pass], 0));
        if (!copy(next, pass, ws->copyStream)) throw std::runtime_error("SM70 prefetch launch failed");
        checkCudaErrors("SM70 staging complete", cudaEventRecord(ws->stageReady[0], ws->copyStream));
    };
    if (lookahead) {
        count = 0;
        ws->stagedSlots.assign(experts, -1);
        for (int e = 0; e < experts; ++e) {
            if (cache.hostKeyToSlot[next * experts + e] < 0) ws->stagedSlots[e] = stage(e);
        }
        transfer.counts[0] = std::min(count, experts - used);
        transfer.counts[1] = count - transfer.counts[0];
        checkCudaErrors("SM70 prefetch lists", cudaMemcpyAsync(devList, &transfer, sizeof(transfer),
                                                               cudaMemcpyHostToDevice, stream));
        prefetch(0);
    }
    output.dataType = input.dataType;
    output.Resize(input.dims);
    output.ToDevice(fastllm::CUDA, input.dataDeviceIds, false);
    output.Allocate(false);
    if (!FastllmCudaSm70HybridPrefill(input, index, score, output, devRecords,
            experts, l.inter, l.downOffset, l.scalesOffset)) {
        checkCudaErrors("SM70 abandon prefetch", cudaStreamWaitEvent(stream, ws->stageReady[0], 0));
        ws->sm70Staging.reset();
        return false;
    }
    // Publish only after both projections have consumed the old residency.
    FastllmCudaMoePrefillPlan plan;
    FastllmCudaPlanMoePrefill(weights, experts, ids.data(), scores.data(), n, top, candidates, plan);
    for (int key : plan.keys) {
        const int e = key % experts;
        checkCudaErrors("SM70 expert cache admission", cudaMemcpyAsync(plan.weights[2 * e],
            records[e], l.recordStride, cudaMemcpyDeviceToDevice, stream));
    }
    FastllmCudaPublishMoePrefill(plan);
    cache.prefillStats[7] += plan.keys.size();
    if (lookahead) {
        prefetch(1);
        ws->stagedCount = count;
        ws->stagedTable = next;
        ws->stagedEnd = cursor;
    } else {
        ws->sm70Staging.reset();
    }
    return true;
}
#endif

static bool RunOrdinaryNVFP4Prefill(OffloadGroup &group, DeviceCache &cache, int table,
                                    const fastllm::Data &input, const fastllm::Data &index,
                                    const fastllm::Data &score, fastllm::Data &output,
                                    fastllm::Data **weights, int weightsBatch,
                                    const std::function<void()> &launchParallel) {
#if defined(USE_NUMAS) && !defined(USE_ROCM)
    if (group.exchange) return false;
    const bool isVerify = routePhase == FastllmMoeRoutePhase::Verify;
    if (routePhase == FastllmMoeRoutePhase::Draft) return false;
    if (input.dims.size() != 2 || index.dims.size() != 2 || score.dims != index.dims) return false;
    const int n = input.dims[0], hidden = input.dims[1], topk = index.dims[1];
    const int minRows = isVerify ? 8 : 10;
    if (n < minRows || topk < 1 || topk > kMaxTopK) return false;
    if (input.dataType != fastllm::FLOAT32 || input.dataDevice != fastllm::CUDA || !input.cudaData) return false;
    if (index.dataType != fastllm::INT32 || index.dataDevice != fastllm::CUDA || !index.cudaData) return false;
    if (score.dataType != fastllm::FLOAT32 || score.dataDevice != fastllm::CUDA || !score.cudaData) return false;
    if (!PackedCacheRows(input) || !PackedCacheRows(index) || !PackedCacheRows(score)) return false;

    const auto &l = group.LayerLayout(table);
    if (l.weightType != fastllm::NVFP4_BLOCK_16_E4M3 || l.hidden != hidden) return false;
    if ((hidden % 64) != 0 || (l.inter % 64) != 0 || l.swigluLimit != 0.0f) return false;
    if (!cache.ready || !cache.records || !cache.hostKeyToSlot || !group.layerLayouts.empty()) return false;
    if (!weights || weightsBatch != (l.experts + 1) * 2 || !weights[2] || !weights[3]) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    if (FastllmCudaRuntimeArch() == 70) {
        if (isVerify || launchParallel || weights[0]) return false;
        return RunSm70CachedPrefill(group, cache, table, input, index, score, output, weights);
    }
    if (weights[2]->dataType != fastllm::NVFP4_BLOCK_16_E4M3_PACKED ||
        weights[3]->dataType != fastllm::NVFP4_BLOCK_16_E4M3_PACKED) return false;
    if (weights[2]->numasData.empty() || weights[3]->numasData.empty()) return false;
    if (weights[2]->numasData.size() != weights[3]->numasData.size()) return false;
    if (weights[0] != nullptr) return false;
    const int numShards = int(weights[2]->numasData.size());
    if ((l.inter % numShards) != 0 || ((l.inter / numShards) & 15) != 0 ||
        (hidden % numShards) != 0 || ((hidden / numShards) & 15) != 0) return false;

    int ccMajor = 0;
    cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, cache.device);
    if (ccMajor < 8) return false;

    const size_t packedGateBytes = weights[2]->GetBytes();
    const size_t packedDownBytes = weights[3]->GetBytes();
    const size_t gShardBytes = packedGateBytes / size_t(numShards);
    const size_t dShardBytes = packedDownBytes / size_t(numShards);
    if (packedGateBytes != gShardBytes * size_t(numShards) ||
        packedDownBytes != dShardBytes * size_t(numShards)) return false;

    auto *workspace = GetOrdinaryPrefillWorkspace(cache);
    if (!workspace) return false;
    auto &ws = *workspace;

    using Clock = std::chrono::steady_clock;
    const int experts = l.experts, inter = l.inter;
    const int routes = n * topk;
    const int base = table * experts;

    auto alignUp = [](size_t v, size_t a) { return (v + a - 1) & ~(a - 1); };
    constexpr int kStageBufs = 2;
    constexpr int kSlotsPerBuf = 4;
    constexpr int kTotalStageSlots = kStageBufs * kSlotsPerBuf;
    const size_t packedDownOffset = alignUp(packedGateBytes, 64);
    const size_t packedRecordStride = alignUp(packedDownOffset + packedDownBytes, 64);
    const size_t needStagingBytes = size_t(kTotalStageSlots) * packedRecordStride;
    constexpr int kMaxGateRoutes = 2048;
    const size_t needGateBytes = size_t(kMaxGateRoutes) * inter * sizeof(float);
    const int capRows = std::max(512, n);
    const int capRoutes = capRows * topk;
    const int maxTiles = capRoutes + experts;
    const size_t needOrderBytes = alignUp(size_t(capRoutes) * sizeof(int), 64);
    const size_t needTilesBytes = alignUp(size_t(maxTiles) * sizeof(ExchangeTile), 64);

    // Ensure workspace reallocations wait for any prior async layer before freeing.
    const size_t metaBytes = alignUp(
        (size_t(experts) * 2 + size_t(capRoutes) * 2) * sizeof(int) +
        size_t(capRoutes) * sizeof(float) +
        size_t(maxTiles) * sizeof(ExchangeTile), 64);
    const size_t ioBytes = alignUp(size_t(capRows) * hidden * sizeof(float), 64);
    const size_t needHostBytes = metaBytes + ioBytes * 2;
    if (ws.hasPendingTiming &&
        (ws.devStagingBytes < needStagingBytes || ws.devGateBytes < needGateBytes ||
         ws.devOrderBytes < needOrderBytes || ws.devTilesBytes < needTilesBytes ||
         ws.hostBytes < needHostBytes)) {
        checkCudaErrors("ord realloc sync", cudaStreamSynchronize(cudaStreamPerThread));
    }

    if (ws.devStagingBytes < needStagingBytes) {
        if (ws.devStaging) cudaFree(ws.devStaging);
        if (cudaMalloc(&ws.devStaging, needStagingBytes) != cudaSuccess) {
            ws.devStaging = nullptr; ws.devStagingBytes = 0; cudaGetLastError(); return false;
        }
        ws.devStagingBytes = needStagingBytes;
    }
    if (ws.devGateBytes < needGateBytes) {
        if (ws.devGate) cudaFree(ws.devGate);
        if (cudaMalloc(&ws.devGate, needGateBytes) != cudaSuccess) {
            ws.devGate = nullptr; ws.devGateBytes = 0; cudaGetLastError(); return false;
        }
        ws.devGateBytes = needGateBytes;
    }
    if (ws.devOrderBytes < needOrderBytes) {
        if (ws.devOrder) cudaFree(ws.devOrder);
        if (cudaMalloc(&ws.devOrder, needOrderBytes) != cudaSuccess) {
            ws.devOrder = nullptr; ws.devOrderBytes = 0; cudaGetLastError(); return false;
        }
        ws.devOrderBytes = needOrderBytes;
    }
    if (ws.devTilesBytes < needTilesBytes) {
        if (ws.devTiles) cudaFree(ws.devTiles);
        if (cudaMalloc(&ws.devTiles, needTilesBytes) != cudaSuccess) {
            ws.devTiles = nullptr; ws.devTilesBytes = 0; cudaGetLastError(); return false;
        }
        ws.devTilesBytes = needTilesBytes;
    }
    if (ws.hostBytes < needHostBytes) {
        if (ws.hostBuf.Allocate(needHostBytes) != cudaSuccess || !ws.hostBuf.Device()) {
            cudaGetLastError();
            return false;
        }
        ws.hostBytes = needHostBytes;
    }

    auto *hBase = static_cast<uint8_t *>(ws.hostBuf.Host());
    auto *dBase = static_cast<uint8_t *>(ws.hostBuf.Device());
    auto aliasDev = [&](const void *p) -> void * {
        return dBase + (static_cast<const uint8_t *>(p) - hBase);
    };
    int *hostResSlots = reinterpret_cast<int *>(hBase);
    int *hostCounts = hostResSlots + experts;
    int *hostIds = hostCounts + experts;
    int *hostOrder = hostIds + capRoutes;
    float *hostScores = reinterpret_cast<float *>(hostOrder + capRoutes);
    auto *hostTiles = reinterpret_cast<ExchangeTile *>(
        hBase + alignUp(size_t(reinterpret_cast<uint8_t *>(hostScores + capRoutes) - hBase), 16));
    float *hostInput = reinterpret_cast<float *>(hBase + metaBytes);
    float *hostOutput = reinterpret_cast<float *>(hBase + metaBytes + ioBytes);

    int *mappedResSlots = static_cast<int *>(aliasDev(hostResSlots));
    float *mappedCpuOut = static_cast<float *>(aliasDev(hostOutput));

    output.dataType = input.dataType;
    output.Resize(input.dims);
    output.ToDevice(fastllm::CUDA, input.dataDeviceIds, false);
    output.Allocate(false);

    cudaStream_t stream = cudaStreamPerThread;
    const auto *inDev = static_cast<const float *>(input.cudaData);
    auto *outDev = static_cast<float *>(output.cudaData);
    const auto *scoresDev = static_cast<const float *>(score.cudaData);

    const bool hostCompute = NVFP4CpuSplitEnabled();

    if (launchParallel) launchParallel();
    checkCudaErrors("ord prefill input ready", cudaEventRecord(ws.inputReady, stream));
    checkCudaErrors("ord prefill zero out", cudaMemsetAsync(outDev, 0, output.GetBytes(), stream));
    checkCudaErrors("ord d2h wait input", cudaStreamWaitEvent(ws.d2hStream, ws.inputReady, 0));
    checkCudaErrors("ord ids D2H", cudaMemcpyAsync(hostIds, index.cudaData, size_t(routes) * sizeof(int),
                                                   cudaMemcpyDeviceToHost, ws.d2hStream));
    checkCudaErrors("ord scores D2H", cudaMemcpyAsync(hostScores, score.cudaData, size_t(routes) * sizeof(float),
                                                      cudaMemcpyDeviceToHost, ws.d2hStream));
    checkCudaErrors("ord meta done", cudaEventRecord(ws.metaDone, ws.d2hStream));
    if (hostCompute) {
        checkCudaErrors("ord input D2H", cudaMemcpyAsync(hostInput, input.cudaData,
                                                         size_t(n) * hidden * sizeof(float),
                                                         cudaMemcpyDeviceToHost, ws.d2hStream));
        checkCudaErrors("ord input done", cudaEventRecord(ws.inputDone, ws.d2hStream));
    }

    checkCudaErrors("ord meta sync", cudaEventSynchronize(ws.metaDone));
    const auto metaDoneWall = Clock::now();

    auto updateEma = [](double &avg, int &samples, double sample) {
        avg = samples == 0 ? sample : 0.7 * avg + 0.3 * sample;
        ++samples;
    };
    float prevResMs = 0.f, prevStageMs = 0.f;
    if (ws.hasPendingTiming) {
        if (ws.pendingHasRes) {
            checkCudaErrors("ord prev res time", cudaEventElapsedTime(&prevResMs, ws.startEv, ws.resEndEv));
            if (prevResMs > 0.f && ws.pendingResUnits > 0.0)
                updateEma(ws.gpuResUnitUs, ws.gpuResSamples, double(prevResMs) * 1000.0 / ws.pendingResUnits);
        }
        if (ws.pendingHasStage) {
            checkCudaErrors("ord prev stage time", cudaEventElapsedTime(&prevStageMs, ws.resEndEv, ws.endEv));
            if (prevStageMs > 0.f && ws.pendingStageUnits > 0.0)
                updateEma(ws.gpuStageUnitUs, ws.gpuStageSamples, double(prevStageMs) * 1000.0 / ws.pendingStageUnits);
        }
        ws.hasPendingTiming = false;
    }

    if (cache.admissionDone && cache.frequencyResidencyDirty) {
        checkCudaErrors("ord prev admission", cudaEventSynchronize(cache.admissionDone));
        cache.frequencyResidencyDirty = false;
    }

    std::fill_n(hostCounts, experts, 0);
    int activeRoutes = 0;
    for (int r = 0; r < routes; ++r) {
        const int e = hostIds[r];
        if (e < 0) continue;
        if (unsigned(e) >= unsigned(experts)) {
            if (hostCompute) cudaEventSynchronize(ws.inputDone);
            throw std::out_of_range("Invalid ordinary NVFP4 prefill expert ID");
        }
        ++hostCounts[e];
        ++activeRoutes;
    }
    if (activeRoutes == 0) {
        if (hostCompute) cudaStreamWaitEvent(stream, ws.inputDone, 0);
        checkCudaErrors("ord zero output empty",
                        cudaMemsetAsync(outDev, 0, size_t(n) * hidden * sizeof(float), stream));
        return true;
    }

    static thread_local std::vector<int> ends, orderByExpert, activeRes, activeCold;
    ends.resize(experts);
    orderByExpert.resize(activeRoutes);
    activeRes.clear();
    activeCold.clear();
    int totalPos = 0, residentRoutes = 0, numResSlots = 0;
    const int32_t *resTable = cache.hostKeyToSlot + base;
    for (int e = 0; e < experts; ++e) {
        ends[e] = totalPos;
        const int c = hostCounts[e];
        if (!c) continue;
        totalPos += c;
        const int slot = resTable[e];
        if (slot >= 0) {
            activeRes.push_back(e);
            hostResSlots[numResSlots++] = slot;
            residentRoutes += c;
        } else {
            activeCold.push_back(e);
        }
    }
    for (int r = 0; r < routes; ++r) {
        const int e = hostIds[r];
        if (e >= 0) orderByExpert[ends[e]++] = r;
    }

    TouchExchangeResidents<<<1, 256, 0, stream>>>(
        mappedResSlots, numResSlots, residentRoutes, activeRoutes, n,
        cache.lastUsed, cache.step, cache.hitCount, cache.totalMissCount);

    std::sort(activeCold.begin(), activeCold.end(), [&](int a, int b) {
        return hostCounts[a] != hostCounts[b] ? hostCounts[a] < hostCounts[b] : a < b;
    });

    const int mCold = int(activeCold.size());
    constexpr double kCpuWeightRows = 10.0;
    constexpr double kGpuResWeightRows = 2.0;
    constexpr double kGpuStageRouteWeight = 0.008;
    int split = 0;
    if (hostCompute && mCold > 0) {
        if (ws.cpuSamples == 0 || (ws.gpuStageSamples == 0 && mCold >= 2)) {
            const int initGpu = std::min(mCold - 1, std::max(6, mCold / 5));
            split = std::max(1, mCold - initGpu);
        } else {
            const double cpuUnit = ws.cpuUnitUs;
            const double resUnit = ws.gpuResSamples > 0 ? ws.gpuResUnitUs : 0.08;
            const double stageUnit = ws.gpuStageSamples > 0 ? ws.gpuStageUnitUs : 38.0;
            const double tRes = resUnit * (double(activeRes.size()) * kGpuResWeightRows + residentRoutes);
            const int totalColdRoutes = activeRoutes - residentRoutes;
            int prefixRoutes = 0;
            double bestMakespan = 1e30;
            int bestSplit = mCold;
            for (int s = 0; s <= mCold; ++s) {
                const int cpuE = s, gpuE = mCold - s;
                const int gpuR = totalColdRoutes - prefixRoutes;
                const double tCpu = cpuE > 0 ? (ws.cpuOverheadUs + cpuUnit * (double(cpuE) * kCpuWeightRows + prefixRoutes)) : 0.0;
                const double tGpu = tRes + (gpuE > 0 ? stageUnit * (double(gpuE) + kGpuStageRouteWeight * gpuR) : 0.0);
                const double mk = std::max(tCpu, tGpu);
                if (mk < bestMakespan) {
                    bestMakespan = mk;
                    bestSplit = s;
                }
                if (s < mCold) prefixRoutes += hostCounts[activeCold[s]];
            }
            split = bestSplit;
            if (split == 0 && mCold >= 1 && (ws.gpuStageSamples % 64) == 63) split = 1;
        }
    }

    struct Wave { int tileBegin, tileCount, orderBase; };
    struct StageItem { int expert, slot; };
    struct StageBatch { int bufIdx; std::vector<StageItem> copies; std::vector<Wave> waves; };
    std::vector<Wave> resWaves;
    int resOrderCount = 0, resTileCount = 0;

    if (!activeRes.empty()) {
        std::sort(activeRes.begin(), activeRes.end(), [&](int a, int b) {
            return hostCounts[a] > hostCounts[b];
        });
        int waveTileBegin = 0, waveOrderBase = 0;
        for (int e : activeRes) {
            const int c = hostCounts[e], srcBegin = ends[e] - c;
            const int resSlot = resTable[e];
            for (int off = 0; off < c; off += kMaxGateRoutes) {
                const int chunk = std::min(kMaxGateRoutes, c - off);
                if (resOrderCount - waveOrderBase + chunk > kMaxGateRoutes && resTileCount > waveTileBegin) {
                    resWaves.push_back({waveTileBegin, resTileCount - waveTileBegin, waveOrderBase});
                    waveTileBegin = resTileCount;
                    waveOrderBase = resOrderCount;
                }
                const int dstBegin = resOrderCount;
                std::memcpy(hostOrder + dstBegin, orderByExpert.data() + srcBegin + off, size_t(chunk) * sizeof(int));
                resOrderCount += chunk;
                for (int t = 0; t < chunk; t += kExchangeTileRows) {
                    hostTiles[resTileCount++] = ExchangeTile{e, resSlot, dstBegin + t, dstBegin + std::min(t + kExchangeTileRows, chunk)};
                }
            }
        }
        if (resTileCount > waveTileBegin)
            resWaves.push_back({waveTileBegin, resTileCount - waveTileBegin, waveOrderBase});
    }

    if (resOrderCount > 0) {
        checkCudaErrors("ord res order H2D", cudaMemcpyAsync(ws.devOrder, hostOrder, size_t(resOrderCount) * sizeof(int),
                                                             cudaMemcpyHostToDevice, stream));
        checkCudaErrors("ord res tiles H2D", cudaMemcpyAsync(ws.devTiles, hostTiles, size_t(resTileCount) * sizeof(ExchangeTile),
                                                             cudaMemcpyHostToDevice, stream));
    }
    checkCudaErrors("ord start ev", cudaEventRecord(ws.startEv, stream));
    for (const auto &w : resWaves) {
        ExchangePrefillGemmTC<float, true, false, false><<<dim3(inter / 32, w.tileCount), 128, 0, stream>>>(
            inDev, ws.devGate, nullptr, nullptr, nullptr, ws.devOrder, ws.devTiles + w.tileBegin, w.orderBase,
            nullptr, base, cache.records, l.recordStride, l.downOffset, l.scalesOffset, topk, hidden, inter);
        ExchangePrefillGemmTC<float, false, false, false><<<dim3(hidden / 64, w.tileCount), 128, 0, stream>>>(
            ws.devGate, nullptr, nullptr, outDev, scoresDev, ws.devOrder, ws.devTiles + w.tileBegin, w.orderBase,
            nullptr, base, cache.records, l.recordStride, l.downOffset, l.scalesOffset, topk, hidden, inter);
    }
    checkCudaErrors("ord res end", cudaEventRecord(ws.resEndEv, stream));

    auto sharedLayout = group.sharedLayout;
    if (sharedLayout.shards) {
        sharedLayout.weights[0].shardBytes = gShardBytes;
        sharedLayout.weights[1].shardBytes = dShardBytes;
    }

    const int numColdGpu = mCold - split;
    int coldGpuRoutes = 0;

    // Submit staged work while the host pool processes its assigned experts.
    auto launchStageAndAdmit = [&]() {
        if (numColdGpu > 0) {
            std::unordered_set<int> selectedGpuSet;
            const int numLayers = std::max(1, int(group.tableKeys.size()));
            const int admitCap = isVerify ? 0 : std::max(16, (cache.LiveCount() / numLayers) + 4);
            const int admitBegin = std::max(split, mCold - admitCap);
            for (int idx = admitBegin; idx < mCold; ++idx) selectedGpuSet.insert(activeCold[idx] + 1);
            FastllmCudaMoePrefillPlan admissionPlan;
            if (!selectedGpuSet.empty()) {
                FastllmCudaPlanMoePrefill(weights, experts, hostIds, hostScores, n, topk, selectedGpuSet, admissionPlan);
            }

            std::vector<StageBatch> stageBatches;
            const int numBatches = (numColdGpu + kSlotsPerBuf - 1) / kSlotsPerBuf;
            stageBatches.reserve(numBatches);
            int gpuOrderCount = resOrderCount, gpuTileCount = resTileCount;
            int curIdx = mCold - 1;
            for (int b = 0; b < numBatches; ++b) {
                StageBatch sb;
                sb.bufIdx = b % kStageBufs;
                int waveTileBegin = gpuTileCount;
                int waveOrderBase = gpuOrderCount;
                for (int s = 0; s < kSlotsPerBuf && curIdx >= split; ++s, --curIdx) {
                    const int e = activeCold[curIdx];
                    const int c = hostCounts[e], srcBegin = ends[e] - c;
                    coldGpuRoutes += c;
                    const int slot = sb.bufIdx * kSlotsPerBuf + s;
                    sb.copies.push_back({e, slot});
                    for (int off = 0; off < c; off += kMaxGateRoutes) {
                        const int chunk = std::min(kMaxGateRoutes, c - off);
                        if (gpuOrderCount - waveOrderBase + chunk > kMaxGateRoutes && gpuTileCount > waveTileBegin) {
                            sb.waves.push_back({waveTileBegin, gpuTileCount - waveTileBegin, waveOrderBase});
                            waveTileBegin = gpuTileCount;
                            waveOrderBase = gpuOrderCount;
                        }
                        const int dstBegin = gpuOrderCount;
                        std::memcpy(hostOrder + dstBegin, orderByExpert.data() + srcBegin + off, size_t(chunk) * sizeof(int));
                        gpuOrderCount += chunk;
                        for (int t = 0; t < chunk; t += kExchangeTileRows) {
                            hostTiles[gpuTileCount++] = ExchangeTile{e, slot, dstBegin + t, dstBegin + std::min(t + kExchangeTileRows, chunk)};
                        }
                    }
                }
                if (gpuTileCount > waveTileBegin)
                    sb.waves.push_back({waveTileBegin, gpuTileCount - waveTileBegin, waveOrderBase});
                stageBatches.push_back(std::move(sb));
            }

            // Upload stage order & tiles on copyStream (overlapped with resWaves, ordered before stageReady[0])
            if (gpuOrderCount > resOrderCount) {
                checkCudaErrors("ord stage order H2D",
                                cudaMemcpyAsync(ws.devOrder + resOrderCount, hostOrder + resOrderCount,
                                                size_t(gpuOrderCount - resOrderCount) * sizeof(int),
                                                cudaMemcpyHostToDevice, ws.copyStream));
                checkCudaErrors("ord stage tiles H2D",
                                cudaMemcpyAsync(ws.devTiles + resTileCount, hostTiles + resTileCount,
                                                size_t(gpuTileCount - resTileCount) * sizeof(ExchangeTile),
                                                cudaMemcpyHostToDevice, ws.copyStream));
            }

            for (int b = 0; b < int(stageBatches.size()); ++b) {
                const auto &sb = stageBatches[b];
                const int buf = sb.bufIdx;
                if (b >= kStageBufs) {
                    checkCudaErrors("ord stage wait reuse",
                                    cudaStreamWaitEvent(ws.copyStream, ws.computeDone[buf], 0));
                }
                for (const auto &cp : sb.copies) {
                    uint8_t *dst = ws.devStaging + size_t(cp.slot) * packedRecordStride;
                    const auto *gW = weights[2 * (cp.expert + 1)];
                    const auto *dW = weights[2 * (cp.expert + 1) + 1];
                    for (int node = 0; node < numShards; ++node) {
                        checkCudaErrors("ord stage gate H2D",
                                        fastllm::cuda::UploadImmutableHostWeight(
                                            dst + size_t(node) * gShardBytes, gW->numasData[node],
                                            gShardBytes, gW->isPinned, ws.copyStream));
                    }
                    for (int node = 0; node < numShards; ++node) {
                        checkCudaErrors("ord stage down H2D",
                                        fastllm::cuda::UploadImmutableHostWeight(
                                            dst + packedDownOffset + size_t(node) * dShardBytes, dW->numasData[node],
                                            dShardBytes, dW->isPinned, ws.copyStream));
                    }
                }
                checkCudaErrors("ord stage ready", cudaEventRecord(ws.stageReady[buf], ws.copyStream));
                checkCudaErrors("ord wait stage", cudaStreamWaitEvent(stream, ws.stageReady[buf], 0));
                for (const auto &w : sb.waves) {
                    ExchangePrefillGemmTC<float, true, false, true><<<dim3(inter / 32, w.tileCount), 128, 0, stream>>>(
                        inDev, ws.devGate, nullptr, nullptr, nullptr, ws.devOrder, ws.devTiles + w.tileBegin, w.orderBase,
                        nullptr, base, ws.devStaging, packedRecordStride, packedDownOffset, 0, topk, hidden, inter);
                    ExchangePrefillGemmTC<float, false, false, true><<<dim3(hidden / 64, w.tileCount), 128, 0, stream>>>(
                        ws.devGate, nullptr, nullptr, outDev, scoresDev, ws.devOrder, ws.devTiles + w.tileBegin, w.orderBase,
                        nullptr, base, ws.devStaging, packedRecordStride, packedDownOffset, 0, topk, hidden, inter);
                }
                if (!admissionPlan.weights.empty() && sharedLayout.shards == numShards) {
                    for (const auto &cp : sb.copies) {
                        void *admitDst = admissionPlan.weights[2 * cp.expert];
                        if (!admitDst) continue;
                        const uint8_t *staged = ws.devStaging + size_t(cp.slot) * packedRecordStride;
                        const uint8_t *aux = nullptr;
                        const size_t auxOff = (size_t(table) * experts + cp.expert) * sharedLayout.auxiliaryBytes;
                        if (sharedLayout.auxiliaryBytes) {
                            if (group.deviceHostRecords) {
                                aux = group.deviceHostRecords + auxOff;
                            } else if (group.hostRecords) {
                                auto &scratch = cache.frequencyUpload;
                                if (scratch.expansionBytes < sharedLayout.auxiliaryBytes) {
                                    scratch.dataType = fastllm::INT8;
                                    scratch.Resize({int(sharedLayout.auxiliaryBytes)});
                                    scratch.ToDevice(fastllm::CUDA, {cache.device}, false);
                                    scratch.Allocate(false);
                                }
                                aux = static_cast<const uint8_t *>(scratch.cudaData);
                                checkCudaErrors("ord admit aux",
                                                group.hostStorage.CopyToDeviceAsync(scratch.cudaData, group.hostRecords + auxOff,
                                                                                    sharedLayout.auxiliaryBytes, stream));
                            }
                        }
                        fastllm::AssertInFastLLM(
                            fastllm::cuda::CopySharedExpertRecord(sharedLayout, nullptr, staged, staged + packedDownOffset,
                                                                  aux, static_cast<uint8_t *>(admitDst), stream),
                            "Ordinary prefill cache admission copy failed.");
                    }
                }
                checkCudaErrors("ord compute done", cudaEventRecord(ws.computeDone[buf], stream));
            }
            if (!admissionPlan.keys.empty()) {
                const size_t admittedCount = admissionPlan.keys.size();
                FastllmCudaPublishMoePrefill(admissionPlan);
                cache.prefillStats[7] += admittedCount;
            }
        }
        checkCudaErrors("ord end ev", cudaEventRecord(ws.endEv, stream));
    };

    int cpuRoutes = 0;
    double cpuElapsedUs = 0.0, cpuOverheadSampleUs = 0.0;
    if (split > 0) {
        static thread_local std::vector<fastllm::HostNVFP4PackedPrefillTask> cpuTasks;
        cpuTasks.clear();
        for (int idx = 0; idx < split; ++idx) {
            const int e = activeCold[idx];
            const int c = hostCounts[e], srcBegin = ends[e] - c;
            const auto *gW = weights[2 * (e + 1)];
            const auto *dW = weights[2 * (e + 1) + 1];
            for (int off = 0; off < c; off += 12) {
                const int cnt = std::min(12, c - off);
                cpuTasks.push_back({
                    gW->numasData.data(), dW->numasData.data(), numShards,
                    orderByExpert.data() + srcBegin + off, cnt, cpuRoutes
                });
                cpuRoutes += cnt;
            }
        }
        if (!ws.numaWorkersInit) {
            ws.numaWorkersInit = true;
            if (!weights[2]->hostMoeUnbound && numShards > 1) {
                ws.numaWorkers = fastllm::GetNumasExpertWorkerIds();
            }
        }
        // Non-blocking try_lock: the first arriving GPU rank starts CPU workers
        // immediately and overlaps launchStageAndAdmit inside whileRunning (zero
        // launch-overhead penalty), while a contending peer rank submits its GPU
        // staged waves + DMA immediately before waiting on the CPU pool so both
        // GPUs execute routed MoE concurrently and cost estimation sees contention.
        checkCudaErrors("ord wait input D2H", cudaEventSynchronize(ws.inputDone));
        const auto cpuT0 = Clock::now();
        cpuOverheadSampleUs = std::chrono::duration<double, std::micro>(cpuT0 - metaDoneWall).count();
        {
            std::unique_lock<std::mutex> cpuPoolLock(HostMoePoolMutex(), std::try_to_lock);
            if (cpuPoolLock.owns_lock()) {
                fastllm::HostNVFP4PackedPrefillGrouped(
                    cpuTasks, cpuRoutes, hostInput, hostScores, hostOutput,
                    n, topk, hidden, inter,
                    (!weights[2]->hostMoeUnbound && numShards > 1) ? ws.numaWorkers : std::vector<std::vector<int>>{},
                    launchStageAndAdmit);
            } else {
                launchStageAndAdmit();
                cpuPoolLock.lock();
                fastllm::HostNVFP4PackedPrefillGrouped(
                    cpuTasks, cpuRoutes, hostInput, hostScores, hostOutput,
                    n, topk, hidden, inter,
                    (!weights[2]->hostMoeUnbound && numShards > 1) ? ws.numaWorkers : std::vector<std::vector<int>>{},
                    {});
            }
        }
        const auto cpuT1 = Clock::now();
        cpuElapsedUs = std::chrono::duration<double, std::micro>(cpuT1 - cpuT0).count();
    } else {
        launchStageAndAdmit();
        if (hostCompute) checkCudaErrors("ord stream wait input D2H", cudaStreamWaitEvent(stream, ws.inputDone, 0));
    }

    if (split > 0) {
        AddExchangeCpuOutput<float><<<dim3((hidden + 255) / 256, n), 256, 0, stream>>>(
            outDev, mappedCpuOut, outDev, hidden, true);
        checkCudaErrors("ord merge CPU", cudaGetLastError());
    }

    if (!isVerify && split > 0 && cpuElapsedUs > 0.0) {
        const double units = double(split) * kCpuWeightRows + cpuRoutes;
        updateEma(ws.cpuUnitUs, ws.cpuSamples, cpuElapsedUs / units);
        ws.cpuOverheadUs = 0.7 * ws.cpuOverheadUs + 0.3 * std::min(cpuOverheadSampleUs, 400.0);
    }
    ws.hasPendingTiming = !isVerify;
    ws.pendingHasRes = !activeRes.empty();
    ws.pendingHasStage = numColdGpu > 0;
    ws.pendingResUnits = double(activeRes.size()) * kGpuResWeightRows + residentRoutes;
    ws.pendingStageUnits = double(numColdGpu) + kGpuStageRouteWeight * coldGpuRoutes;

    return true;
#else
    return false;
#endif
}
