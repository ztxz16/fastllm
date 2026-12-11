#pragma once

// Included in namespace fastllm after the ordinary cache budget helpers.
static int ExchangeLimit() {
    const char *option = std::getenv("FASTLLM_MOE_EXCHANGE");
    if (!option || !*option) return 0;
    if (!std::strcmp(option, "auto")) return INT_MAX;
    char *end = nullptr;
    auto n = std::strtoull(option, &end, 10);
    return *option >= '0' && *option <= '9' && !*end && n <= INT_MAX ? int(n) : 0;
}

static bool ExchangeType(DataType type) {
    return type == NVFP4_BLOCK_16_E4M3 || type == FLOAT16 || type == FP8_E4M3 ||
           type == FP8_E4M3_BLOCK_128 || type == DATA_GGUF_FORMAT;
}

static bool ExchangeMatrix(const Data &w) {
    return ExchangeType(w.dataType) && w.dataDevice == CPU &&
        !w.isFake && !w.isDiskWeight && !w.mapFile && !w.multiDeviceData && !w.cudaData &&
        !w.isPinned && w.numasData.empty() && w.dims.size() == 2 &&
        !w.IsRepacked && (w.dataType != NVFP4_BLOCK_16_E4M3 || (w.blockK == 1 && w.blockM == 16)) &&
        w.dims[0] > 0 && w.dims[1] > 0 &&
        !(w.dims[0] % 128) && !(w.dims[1] % 128) && w.expansionBytes == w.GetBytes();
}

std::shared_ptr<MoeExchangeLoad> BeginMoeExchangeLoad(const std::vector<std::string> &placements,
                                                     int device, int experts, int topk) {
    const int limit = ExchangeLimit();
    if (!limit || !FastllmCudaMoeCacheRequested() || device < 0 || device >= FastllmCudaGetDeviceCount() ||
        experts < 1 || placements.size() > size_t(INT_MAX / experts) || topk < 1 || topk > kMaxTopK)
        return {};
    auto load = std::make_shared<MoeExchangeLoad>();
    load->device = device; load->experts = experts; load->topk = topk; load->limit = limit;
    for (const auto &p : placements) {
        if (p == "cuda" || p == "cuda:" + std::to_string(device)) load->tableIds.push_back(-1);
        else if (p == "cpu") load->tableIds.push_back(load->tables++);
#ifdef USE_NUMAS
        else if (p == "numa" || p.rfind("numa:", 0) == 0) load->tableIds.push_back(load->tables++);
#endif
        else return {};
    }
    return load->tables ? load : nullptr;
}

bool StageMoeExchangeWeight(MoeExchangeLoad &load, int layer, int expert, bool down, Data &w) {
    if (w.dataType != NVFP4_BLOCK_16_E4M3 || load.disabled || layer < 0 || size_t(layer) >= load.tableIds.size() || load.tableIds[layer] < 0 ||
        expert < 0 || expert >= load.experts || !w.cpuData || !ExchangeMatrix(w) ||
        w.scales.size() != (down ? 1 : 2)) return false;
    const size_t bytes = w.GetBytes();
    const size_t unit = down ? bytes : bytes / 2;
    if (!unit || unit % 16 || unit > (SIZE_MAX - 128) / 3) return false;
    if (!load.records) {
        load.disabled = true;
        load.downOffset = unit * 2;
        load.stride = AlignUp(3 * unit + 3 * sizeof(float), 128);
        load.slots = int(RequestedSlots(load.stride, size_t(load.tables) * load.experts,
                                        DeviceCacheBudgetBytes(load.device)));
        if (load.slots < kMaxTopK || !load.plan.Init(load.tables, load.experts, load.slots,
                                                     load.topk, load.limit)) return false;
        load.occupied.resize(2 * load.plan.owners.size());
        load.offsets.reserve(load.occupied.size());
        CudaDeviceScope scope(std::vector<int>{load.device});
        if (cudaMalloc(&load.records, load.stride * load.slots) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        load.disabled = false;
    }
    const int home = load.plan.homes[load.tableIds[layer] * load.experts + expert];
    if (home >= 0 || bytes != (down ? load.downOffset / 2 : load.downOffset)) return false;
    const size_t part = size_t(~home) * 2 + down;
    if (load.occupied[part]) return false;
    const size_t offset = size_t(~home) * load.stride + (down ? load.downOffset : 0);
    CudaDeviceScope scope(std::vector<int>{load.device});
    if (cudaMemcpy(load.records + offset, w.cpuData, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false; // Seed will retry from the still-owned host matrix.
    }
    load.offsets.emplace(&w, offset);
    load.occupied[part] = true;
    delete[] w.cpuData;
    w.cpuData = nullptr;
    return true;
}

void CancelMoeExchangeLoad(MoeExchangeLoad &load) {
    if (!load.records) return;
    CudaDeviceScope scope(std::vector<int>{load.device});
    for (const auto &part : load.offsets) {
        auto *w = part.first;
        if (w->cpuData) continue;
        std::unique_ptr<uint8_t[]> data(new uint8_t[w->GetBytes()]);
        checkCudaErrors("restore streamed expert", cudaMemcpy(data.get(), load.records + part.second,
                         w->GetBytes(), cudaMemcpyDeviceToHost));
        w->cpuData = data.release();
    }
    cudaFree(load.records);
    load.records = nullptr;
    load.offsets.clear();
    load.disabled = true;
}
