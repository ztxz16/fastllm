#pragma once

#include "weight_offload.h"

namespace fastllm {

/** 单卡模型的路由专家缓存。CPU 行、GPU 槽以及磁盘文件均按层和逻辑专家编号索引。 */
class PagedExpertWeights {
  public:
    PagedExpertWeights(const std::string &config, const std::vector<OffloadParameter> &parameters, int layers,
                       int experts, int topK, uint64_t kvReserve, void *stream);
    ~PagedExpertWeights();
    bool Contains(const std::string &name) const;
    bool Restored() const;
    /** 初始化分段写入已转换的权重，所有分段完成后调用 Start。 */
    void Store(const std::string &name, size_t offset, const void *src, size_t bytes);
    void Start();
    /** 按当前 GPU 命中优先生成有界分轮顺序，各实际命中专家只出现一次。 */
    std::vector<int> Order(int layer, const std::vector<int> &counts) const;
    size_t Capacity(int layer) const;
    /** 确保 [begin,end) 的专家都在 GPU，并保护本轮仍需读取的槽。 */
    void Prepare(int layer, const std::vector<int> &order, size_t begin, size_t end);
    const void *Device(const std::string &name) const;
    void Read(const std::string &name, size_t offset, void *dst, size_t bytes) const;
    uint64_t DeviceBytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl; // 持有本实例独立的缓存状态及 CUDA 资源。
};

} // namespace fastllm
