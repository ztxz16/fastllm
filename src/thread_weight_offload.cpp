#include "thread_weight_offload.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace fastllm {

ThreadWeightOffload::ThreadWeightOffload(WeightMap &weights, const std::string &config, int device)
    : device(device) {
    const auto error = cudaSetDevice(device);
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
    std::vector<std::string> names;
    for (const auto &item : weights.weight) {
        if (!item.second.dims.empty())
            names.push_back(item.first);
    }
    // unordered_map 和文件读取完成顺序都不能决定预算。层外参数先放，层内按名稳定遍历。
    std::sort(names.begin(), names.end(), [](const auto &a, const auto &b) {
        auto key = [](const std::string &name) {
            return std::make_tuple(WeightOffload::Layer(name), name != "model.embed_tokens.weight", name);
        };
        return key(a) < key(b);
    });

    std::vector<OffloadParameter> parameters;
    for (const auto &name : names) {
        auto &tensor = weights.weight.at(name);
        if (tensor.dataType != FLOAT16 && tensor.dataType != BFLOAT16 && tensor.dataType != FLOAT32)
            throw std::invalid_argument("single-GPU thread weight offload requires floating weights: " + name);
        std::string layout = std::to_string(int(tensor.dataType));
        for (int d : tensor.dims)
            layout += "/" + std::to_string(d);
        for (auto stride : tensor.strides)
            layout += ":" + std::to_string(stride);
        parameters.push_back({name, tensor.GetBytes(), layout});
    }
    store.reset(new WeightOffload(config, parameters, names, 0, cudaStreamPerThread));

    // 先完成所有可能失败的设备搬移。发布视图后，模型销毁前由 store 唯一拥有主机原件。
    for (const auto &param : parameters) {
        auto &tensor = weights.weight.at(param.name);
        if (void *host = store->Host(param.name)) {
            tensor.ToDevice(DataDevice::CPU);
            if (!tensor.cpuData || tensor.isFake)
                throw std::runtime_error("unavailable CPU weight: " + param.name);
            std::memcpy(host, tensor.cpuData, param.bytes);
            tensor.name = param.name;
            tensor.dataDeviceIds = {device};
            views[WeightOffload::Layer(param.name)].push_back(&tensor);
        } else {
            tensor.ToDevice(DataDevice::CUDA, {device}, true);
        }
    }
    store->Start();
    for (auto &layer : views) {
        for (auto *tensor : layer.second) {
            if (!tensor->mapFile)
                delete[] tensor->cpuData;
            tensor->mapFile.reset();
            tensor->cpuData = static_cast<uint8_t *>(store->Host(tensor->name));
            tensor->cpuWeightStore = store.get();
        }
    }
}

ThreadWeightOffload::~ThreadWeightOffload() {
    for (auto &layer : views) {
        for (auto *tensor : layer.second) {
            tensor->cpuWeightStore = nullptr;
            tensor->cpuData = nullptr;
            tensor->cudaData = nullptr;
        }
    }
}

ThreadWeightOffload::Forward::Forward(ThreadWeightOffload *owner, int batch, int tokens) : owner(owner) {
    if (!owner)
        return;
    lock = std::unique_lock<std::mutex>(owner->mutex);
    const auto error = cudaSetDevice(owner->device);
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
    active = true;
    const char *trace = std::getenv("FASTLLM_WEIGHT_OFFLOAD_TRACE");
    if (trace && std::strcmp(trace, "1") == 0)
        std::fprintf(stderr, "[weight-forward] batch=%d tokens=%d\n", batch, tokens);
}

void ThreadWeightOffload::Forward::Finish() {
    if (!active)
        return;
    active = false;
    auto layer = owner->views.find(current);
    if (layer != owner->views.end()) {
        for (auto *tensor : layer->second) {
            tensor->cudaData = nullptr;
            tensor->dataDevice = DataDevice::CPU;
        }
    }
    owner->store->Finish(current);
}

void ThreadWeightOffload::Forward::Enter(int layer) {
    if (!owner)
        return;
    Finish();
    owner->store->Begin(layer);
    current = layer;
    active = true;
}

ThreadWeightOffload::Forward::~Forward() {
    // 正常返回前显式 Finish 并传播错误。这里只在前向已抛异常时回收临时副本。
    if (active) {
        try {
            Finish();
        } catch (...) {
        }
    }
}
} // namespace fastllm
