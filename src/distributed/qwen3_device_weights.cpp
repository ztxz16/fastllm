#include "distributed/qwen3_device_weights.h"
#include "weight_trace.h"

#include <cuda_fp16.h>
#include "distributed/qwen3_limits.h"
#include "json11.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fastllm {
namespace distributed {
namespace {
void CheckCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen3 weights CUDA: ") + cudaGetErrorString(result));
    }
}

/**
 * 按 safetensors 小端字节解码单个浮点数，不进行别名重解释或未对齐读取。
 * @param data 已由调用方验证长度的 F16/BF16/F32 元素。
 * @param dtype 分片读取器验证过的数据类型。
 * @return FP32 数值，后续转换负责拒绝非有限值及 FP16 溢出。
 */
float Decode(const uint8_t *data, const std::string &dtype) {
    uint32_t bits = uint32_t(data[0]) | (uint32_t(data[1]) << 8);
    if (dtype == "F16") {
        uint16_t shortBits = static_cast<uint16_t>(bits);
        __half value;
        memcpy(&value, &shortBits, sizeof(shortBits));
        return __half2float(value);
    }
    if (dtype == "BF16") {
        bits <<= 16;
    } else if (dtype == "F32") {
        bits |= (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
    } else {
        throw std::runtime_error("unsupported Qwen3 source dtype");
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}
} // namespace

Qwen3DeviceWeights::Qwen3DeviceWeights(const Qwen3ShardLoader &loader, cudaStream_t stream,
        uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int pageLen) : stream(stream) {
    if (!stream || !maxTensorBytes || !maxDeviceBytes) {
        throw std::invalid_argument("invalid Qwen3 device loading limits/stream");
    }
    CheckCuda(cudaGetDevice(&device));
    const auto &plan = loader.Plan();
    this->plan = plan;
    if (plan.tensors.empty() || plan.tensors.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("invalid Qwen3 tensor count");
    }

    int readerCount = 1;
    if (const char *config = std::getenv("FASTLLM_WORKER_WEIGHT_OFFLOAD")) {
        std::vector<OffloadParameter> params;
        std::vector<std::string> names = plan.remoteExpertNames;
        for (const auto &t : plan.tensors) {
            std::string layout = "f16";
            for (auto d : t.shape) layout += "/" + std::to_string(d);
            params.push_back({t.name, t.bytes / (t.dtype == "F32" ? 4 : 2) * 2, layout});
            names.push_back(t.name);
        }
        std::string error;
        auto cfg = json11::Json::parse(config, error);
        if (!error.empty()) throw std::invalid_argument("invalid CPU weight offload configuration: " + error);
        if (cfg["readers"].is_number()) readerCount = cfg["readers"].int_value();
        if (readerCount < 1 || readerCount > 32) throw std::invalid_argument("invalid weight reader count");
        if (cfg["mode"].string_value() == "paged") {
            if (plan.worldSize != 1 || plan.model == ShardModel::DenseQwen3)
                throw std::invalid_argument("--enable-paged-experts requires a single-GPU MoE model");
            if (pageLen <= 0) throw std::invalid_argument("invalid KV page length");
            if (plan.modelContext) contextLimit = std::min<uint64_t>(contextLimit, plan.modelContext);
            int requested = cfg["context"].int_value();
            if (requested > 0) contextLimit = std::min(contextLimit, uint32_t(requested));
            int tokens = cfg["tokens"].int_value();
            kvTokens = tokens > 0 ? uint32_t(tokens) : contextLimit;
            contextLimit = std::min(contextLimit, kvTokens);
            uint64_t capacity = kvTokens;
            if (plan.model != ShardModel::Qwen2Moe) {
                kvPages = (capacity + pageLen - 1) / pageLen;
                capacity = uint64_t(kvPages) * pageLen;
            }
            uint64_t kv = 4 * capacity;
            for (auto dim : {plan.kvHeadCount, plan.headDim, plan.layerCount}) {
                if (!dim || kv > UINT64_MAX / dim) throw std::overflow_error("expert paging KV size");
                kv *= dim;
            }
            paging.reset(new PagedExpertWeights(config, params, plan.layerCount, plan.expertCount,
                                                plan.expertsPerToken, kv, stream));
            deviceBytes = paging->DeviceBytes();
        } else {
            offload.reset(new WeightOffload(config, params, names, plan.rank, stream));
            deviceBytes = offload->PoolBytes();
        }
    }

    const uint64_t allocatedPool = deviceBytes;
    if (allocatedPool > maxDeviceBytes) throw std::runtime_error("GPU offload pool exceeds device weight limit");
    // cudaMemGetInfo 已扣除预取及专家槽，只需再容纳其余常驻权重。
    for (const auto &tensor : plan.tensors) {
        const uint64_t width = tensor.dtype == "F32" ? 4 : 2;
        const uint64_t bytes = (tensor.bytes / width) * 2;
        if (tensor.bytes > maxTensorBytes) {
            throw std::runtime_error("Qwen3 source tensor limit: " + tensor.name +
                "; tensor_bytes=" + std::to_string(tensor.bytes) +
                "; limit_bytes=" + std::to_string(maxTensorBytes));
        }
        if ((offload && offload->Host(tensor.name)) || (paging && paging->Contains(tensor.name))) continue;
        if (deviceBytes > maxDeviceBytes || bytes > maxDeviceBytes - deviceBytes || bytes > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error("Qwen3 device weight limit: " + tensor.name +
                "; planned_bytes=" + std::to_string(deviceBytes) +
                "; tensor_bytes=" + std::to_string(bytes) +
                "; limit_bytes=" + std::to_string(maxDeviceBytes));
        }
        deviceBytes += bytes;
    }
    size_t freeBytes = 0, totalBytes = 0;
    CheckCuda(cudaMemGetInfo(&freeBytes, &totalBytes));
    if (deviceBytes - allocatedPool > freeBytes) {
        throw std::runtime_error("Qwen3 device weights exceed free GPU memory: required_bytes=" +
            std::to_string(deviceBytes - allocatedPool) + "; free_bytes=" + std::to_string(freeBytes) +
            "; total_bytes=" + std::to_string(totalBytes));
    }

    // 每个张量有唯一写入者；先固定目标序号，再并发读取和转换各 rank 的分片。
    tensors.resize(plan.tensors.size());
    const auto readOrder = readerCount > 1 && plan.model == ShardModel::DenseQwen3
        ? loader.ParallelReadOrder() : std::vector<size_t>{};
    std::atomic<size_t> next{0};
    std::atomic<bool> stopping{false};
    auto load = [&]() -> uint64_t {
        CheckCuda(cudaSetDevice(device));
        std::vector<__half> converted(512 * 1024);
        uint64_t read = 0;
        while (!stopping.load(std::memory_order_relaxed)) {
            const size_t task = next.fetch_add(1, std::memory_order_relaxed);
            if (task >= plan.tensors.size()) break;
            const size_t index = readOrder.empty() ? task : readOrder[task];
            const auto &tensor = plan.tensors[index];
            try {
                bool paged = paging && paging->Contains(tensor.name);
                if (paged && paging->Restored()) {
                    tensors[index] = {tensor.name, tensor.shape, nullptr, tensor.bytes / (tensor.dtype == "F32" ? 4 : 2) * 2};
                    continue;
                }
                auto source = loader.LoadTensor(tensor.name, maxTensorBytes);
                const size_t width = tensor.dtype == "F32" ? 4 : 2;
                const size_t elements = source.data.size() / width;
                auto &target = tensors[index];
                target = {tensor.name, tensor.shape, nullptr, uint64_t(elements) * 2};
                auto *host = offload ? static_cast<uint8_t*>(offload->Host(target.name)) : nullptr;
                if (!paged && !host) CheckCuda(cudaMalloc(&target.data, static_cast<size_t>(target.bytes)));
                for (size_t begin = 0; begin < elements;) {
                    const size_t count = std::min(converted.size(), elements - begin);
                    for (size_t i = 0; i < count; ++i) {
                        float value = Decode(source.data.data() + (begin + i) * width, tensor.dtype);
                        if (!std::isfinite(value) || std::fabs(value) > 65504.0f) {
                            throw std::runtime_error("nonfinite/out-of-range FP16 value at element " +
                                                     std::to_string(begin + i));
                        }
                        converted[i] = __float2half_rn(value);
                    }
                    if (paged) {
                        paging->Store(target.name, begin*2, converted.data(), count*2);
                    } else if (host) {
                        std::memcpy(host + begin * 2, converted.data(), count * 2);
                    } else {
                        CheckCuda(cudaMemcpyAsync(static_cast<uint8_t*>(target.data) + begin * 2,
                            converted.data(), count * 2, cudaMemcpyHostToDevice, stream));
                        CheckCuda(cudaStreamSynchronize(stream));
                    }
                    begin += count;
                }
                read += source.bytesRead;
            } catch (const std::exception &error) {
                stopping = true;
                throw std::runtime_error("Qwen3 tensor " + tensor.name + ": " + error.what());
            }
        }
        return read;
    };

    try {
        std::vector<std::future<uint64_t>> readers;
        for (int i = 1; i < std::min<size_t>(readerCount, tensors.size()); ++i) {
            readers.emplace_back(std::async(std::launch::async, load));
        }
        sourceBytesRead = load();
        for (auto &reader : readers) sourceBytesRead += reader.get();
        if (offload) offload->Start();
        if (paging) paging->Start();

        // PD 的不同服务可能在不同拓扑上启动。仅对显式点名的张量读回实际存储取证。
        if (const char *selected = std::getenv("FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS")) {
            std::istringstream input(selected);
            // 可选的逐字节验收只消费本 rank 持有的张量，按点名顺序拼接，不含对齐填充。
            const char *directory = std::getenv("FASTLLM_WEIGHT_OFFLOAD_REFERENCE_DIR");
            std::ifstream reference;
            uint64_t compared = 0;
            size_t count = 0;
            if (directory) {
                reference.open(std::string(directory) + "/rank-" + std::to_string(plan.rank) + ".bin",
                               std::ios::binary);
                if (!reference) throw std::runtime_error("cannot open rank weight reference");
            }
            std::string name;
            while (std::getline(input, name, ',')) {
                const auto *tensor = Find(name);
                if (!tensor) continue; // EP 的其他 rank 可能持有该专家。
                uint64_t digest = 14695981039346656037ULL;
                uint32_t index = static_cast<uint32_t>(tensor - tensors.data());
                for (uint64_t offset = 0; offset < tensor->bytes;) {
                    uint32_t bytes = std::min<uint64_t>(1 << 20, tensor->bytes - offset);
                    auto actual = Read(index, offset, bytes);
                    if (directory) {
                        std::vector<uint8_t> expected(bytes);
                        if (!reference.read(reinterpret_cast<char *>(expected.data()), bytes) || actual != expected) {
                            throw std::runtime_error("rank weight reference mismatch: " + name +
                                                     " at chunk offset " + std::to_string(offset));
                        }
                        compared += bytes;
                    }
                    for (auto byte : actual)
                        digest = (digest ^ byte) * 1099511628211ULL;
                    offset += bytes;
                }
                const char *placement = tensor->data ? "gpu" : (paging ? "paged" : "cpu");
                WriteWeightTrace("[weight-check] rank=%d name=%s place=%s bytes=%llu fnv1a=%016llx\n",
                                 plan.rank, name.c_str(), placement, static_cast<unsigned long long>(tensor->bytes),
                                 static_cast<unsigned long long>(digest));
                ++count;
            }
            if (directory) {
                if (reference.peek() != std::ifstream::traits_type::eof() || reference.bad() || !count)
                    throw std::runtime_error("invalid rank weight reference length");
                WriteWeightTrace("[weight-compare] rank=%d bytes=%llu tensors=%zu\n", plan.rank,
                                 static_cast<unsigned long long>(compared), count);
            }
        }
    } catch (...) {
        // 所有读取线程已退出，权重对象构造失败时也须释放已分配的常驻显存。
        for (auto &tensor : tensors) if (tensor.data) cudaFree(tensor.data);
        throw;
    }
}

const void *Qwen3DeviceWeights::ExecutionPointer(const Qwen3DeviceTensor &tensor) const {
    if (tensor.data) return tensor.data;
    return paging ? paging->Device(tensor.name) : offload->Acquire(tensor.name);
}

void Qwen3DeviceWeights::CheckDevice() const {
    int current;
    CheckCuda(cudaGetDevice(&current));
    if (current != device) {
        throw std::runtime_error("Qwen3 weight device migration is not supported");
    }
}

const Qwen3DeviceTensor &Qwen3DeviceWeights::Tensor(uint32_t index) const {
    CheckDevice();
    if (index >= tensors.size()) {
        throw std::runtime_error("Qwen3 tensor index out of range");
    }
    return tensors[index];
}

std::vector<uint8_t> Qwen3DeviceWeights::Read(uint32_t index, uint64_t offset, uint32_t bytes) const {
    const auto &tensor = Tensor(index);
    if (!bytes || bytes > 1024 * 1024 || bytes % 2 || offset % 2 ||
        offset > tensor.bytes || bytes > tensor.bytes - offset) {
        throw std::runtime_error("Qwen3 weight readback out of range");
    }
    std::vector<uint8_t> result(bytes);
    if (paging && paging->Contains(tensor.name)) {
        paging->Read(tensor.name, offset, result.data(), bytes);
        return result;
    }
    if (offload) {
        if (auto *host = static_cast<const uint8_t*>(offload->Host(tensor.name))) {
            std::memcpy(result.data(), host + offset, bytes);
            return result;
        }
    }
    CheckCuda(cudaMemcpyAsync(result.data(), static_cast<const uint8_t*>(tensor.data) + offset,
                              bytes, cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    return result;
}

const Qwen3DeviceTensor *Qwen3DeviceWeights::Find(const std::string &name) const {
    CheckDevice();
    for (const auto &tensor : tensors) {
        if (tensor.name == name) {
            return &tensor;
        }
    }
    return nullptr;
}

void Qwen3DeviceWeights::Clear() {
    CheckDevice();
    CheckCuda(cudaStreamSynchronize(stream));
    for (auto &tensor : tensors) {
        if (tensor.data) CheckCuda(cudaFree(tensor.data));
        tensor.data = nullptr;
    }
    paging.reset();
    offload.reset();
    tensors.clear();
    deviceBytes = sourceBytesRead = 0;
}

} // namespace distributed
} // namespace fastllm
