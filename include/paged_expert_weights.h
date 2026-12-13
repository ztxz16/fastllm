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
    /**
     * 仅在分页诊断开启时读回即将参与专家计算的路由索引和槽内容。
     * @param layer 当前 MoE 层号。
     * @param expert 本轮逻辑专家号。
     * @param indices 计算流上的 int32 索引，元素为 Token 行号乘 topK 加选择序号。
     * @param count 当前专家的有效索引数。
     * @param topK 每个 Token 选择的专家数。
     * @param gateUp 实际传给专家计算的融合 Gate/Up 设备地址。
     * @param down 实际传给专家计算的 Down 设备地址。
     */
    void TraceUse(int layer, int expert, const int *indices, int count, int topK,
                  const void *gateUp, const void *down) const;
    const void *Device(const std::string &name) const;
    void Read(const std::string &name, size_t offset, void *dst, size_t bytes) const;
    uint64_t DeviceBytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl; // 持有本实例独立的缓存状态及 CUDA 资源。
};

} // namespace fastllm
