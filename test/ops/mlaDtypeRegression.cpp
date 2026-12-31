#include "fastllm.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastllm;

namespace {

constexpr int kPageLen = 4;
constexpr int kKvLength = 11;
constexpr int kQueryLength = 6;
constexpr int kHeads = 2;
constexpr int kCkvDimension = 512;
constexpr int kKpeDimension = 64;
constexpr int kCkvLayer = 20001;
constexpr int kKpeLayer = 20002;

std::vector<float> MakeValues(int count, float seed, float scale) {
    std::vector<float> v(count);
    for (int i = 0; i < count; i++) {
        v[i] = std::sin((i + 1) * 0.31f + seed) * scale;
    }
    return v;
}

std::vector<float> ToFloatVector(const Data &data) {
    Data copy;
    copy.CopyFrom(data);
    ToDataType(copy, DataType::FLOAT32);
    copy.ToDevice(DataDevice::CPU);
    return std::vector<float>((float *) copy.cpuData, (float *) copy.cpuData + copy.Count(0));
}

Data MakeTypedTensor(DataType type, const std::vector<int> &dims, const std::vector<float> &values) {
    Data d(FLOAT32, dims, values);
    ToDataType(d, type);
    return d;
}

// 跑一次 CPU MergeMLAPaged：q 与 kv cache 使用给定 dtype，返回输出向量
std::vector<float> RunMla(DataType type, int ckvLayer, int kpeLayer) {
    ClearAllPagedCacheManagers();

    std::vector<float> kpeValues = MakeValues(kKvLength * kKpeDimension, 3.11f, 0.05f);
    std::vector<float> ckvValues = MakeValues(kKvLength * kCkvDimension, 3.47f, 0.05f);
    std::vector<float> qNopeValues = MakeValues(kHeads * kQueryLength * kCkvDimension, 3.83f, 0.05f);
    std::vector<float> qPeValues = MakeValues(kQueryLength * kHeads * kKpeDimension, 4.19f, 0.05f);

    Data kpe = MakeTypedTensor(type, {1, kKvLength, kKpeDimension}, kpeValues);
    Data ckv = MakeTypedTensor(type, {1, kKvLength, kCkvDimension}, ckvValues);
    Data qNope = MakeTypedTensor(type, {kHeads, kQueryLength, kCkvDimension}, qNopeValues);
    Data qPe = MakeTypedTensor(type, {1, kQueryLength, kHeads, kKpeDimension}, qPeValues);

    Data kpeCache, ckvCache;
    auto prepareDescriptor = [](Data &cache, const Data &current) {
        cache.dataType = current.dataType;
        cache.UpdateUnitSize();
        cache.dataDevice = current.dataDevice;
        cache.dataDeviceIds = current.dataDeviceIds;
        cache.isKVCache = true;
    };
    prepareDescriptor(kpeCache, kpe);
    prepareDescriptor(ckvCache, ckv);

    PagedCacheManager *kpeManager = AllocatePagedCacheManager(
        kpeLayer, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE, kpe, kPageLen, 4);
    PagedCacheManager *ckvManager = AllocatePagedCacheManager(
        ckvLayer, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE, ckv, kPageLen, 4);

    AppendPagedCache(*kpeManager, kpeCache, kpe);
    AppendPagedCache(*ckvManager, ckvCache, ckv);

    Data output;
    MergeMLAPaged(qNope, qPe, kpeCache, ckvCache, output, 1.0f / std::sqrt(576.0f));
    output.ToDevice(DataDevice::CPU);
    if (output.dataType != type) {
        throw std::runtime_error("MergeMLAPaged output dtype mismatch");
    }
    return ToFloatVector(output);
}

void CheckCase(DataType type, float atol, const std::string &label) {
    std::vector<float> reference = RunMla(FLOAT32, kCkvLayer, kKpeLayer);
    std::vector<float> actual = RunMla(type, kCkvLayer + 10, kKpeLayer + 10);
    if (actual.size() != reference.size()) {
        throw std::runtime_error(label + ": output size mismatch");
    }
    for (size_t i = 0; i < actual.size(); i++) {
        if (std::fabs(actual[i] - reference[i]) > atol) {
            throw std::runtime_error(label + ": index " + std::to_string(i) + " value " +
                                     std::to_string(actual[i]) + " expected " + std::to_string(reference[i]));
        }
    }
}

} // namespace

int main() {
    try {
        CheckCase(FLOAT16, 0.02f, "MergeMLAPaged fp16");
        CheckCase(BFLOAT16, 0.05f, "MergeMLAPaged bf16");
        ClearAllPagedCacheManagers();
        std::cout << "PASS 2 MergeMLAPaged dtype checks" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
