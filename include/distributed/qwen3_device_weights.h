#ifndef FASTLLM_DISTRIBUTED_QWEN3_DEVICE_WEIGHTS_H
#define FASTLLM_DISTRIBUTED_QWEN3_DEVICE_WEIGHTS_H

#include "distributed/qwen3_shard_loader.h"
#include <cuda_runtime_api.h>
#include <memory>
#include "distributed/qwen3_limits.h"
#include "weight_offload.h"
#include "paged_expert_weights.h"

namespace fastllm {
namespace distributed {

/** 本地 FP16 张量的名称和形状由模型持有；卸载参数的执行地址按模块取得。 */
struct Qwen3DeviceTensor {
    std::string name;
    std::vector<uint64_t> shape;
    void *data = nullptr; // 当前设备上的 FP16 行主序数据；只由所属权重对象释放。
    uint64_t bytes = 0;
};

/** 一个 worker 的本地权重与卸载状态，执行器在模型生命周期内借用其地址。 */
class Qwen3DeviceWeights {
public:
    /**
     * 将 rank-local 分片转换为 FP16 并上传当前 worker 的设备。
     *
     * 先按模型注册顺序确定常驻位置。每个读取线程持有一个源张量和 1 MiB 转换缓冲，
     * 上传完成后才复用。不接受非有限值或超出
     * FP16 有限范围的值。任意失败使本对象失效，必须终止 worker 回收 CUDA 上下文。
     * @param loader 已验证的本 rank 分片读取器，构造完成后可释放。
     * @param stream worker 的非空 CUDA stream，不取得其所有权。
     * @param pageLen 实际 KV 页长，单卡专家分页据此计算与正式页池相同的容量。
     * @param maxTensorBytes 单个源张量 CPU 分配上限，必须为正。
     * @param maxDeviceBytes FP16 权重总字节上限，必须为正；UINT64_MAX 表示不另设固定配额。
     *                       始终另查本卡空闲显存，不含上下文、KV、分配器开销预算。
     */
    Qwen3DeviceWeights(const Qwen3ShardLoader &loader, cudaStream_t stream,
                      uint64_t maxTensorBytes, uint64_t maxDeviceBytes, int pageLen);
    // 正常退出调用 Clear；异常析构由卸载管理器释放自有原件和固定槽。
    ~Qwen3DeviceWeights() = default;
    Qwen3DeviceWeights(const Qwen3DeviceWeights&) = delete;
    Qwen3DeviceWeights &operator=(const Qwen3DeviceWeights&) = delete;

    /** @return 指定序号的只读 GPU 张量；越界或设备改变抛异常，Clear 后指针失效。 */
    const Qwen3DeviceTensor &Tensor(uint32_t index) const;
    /** @return 按名称取得设备权重；缺失返回 nullptr，设备改变抛异常。 */
    const Qwen3DeviceTensor *Find(const std::string &name) const;
    /** 返回选定后端的执行地址，驻留显存的权重直接复用原指针。 */
    const void *ExecutionPointer(const Qwen3DeviceTensor &tensor) const;
    void BeginLayer(int layer) const { if (offload) offload->Begin(layer); }
    void FinishLayer(int layer) const { if (offload) offload->Finish(layer); }
    uint32_t ContextLimit() const { return contextLimit; }
    int PagedKVPages() const { return kvPages; }
    uint32_t ContinuousKVTokens() const { return kvTokens; }
    bool Offloaded() const { return offload != nullptr || paging != nullptr; }
    PagedExpertWeights *Paging() const { return paging.get(); }
    const Qwen3ShardPlan &Plan() const { return plan; }
    uint32_t TensorCount() const { return static_cast<uint32_t>(tensors.size()); }
    uint64_t DeviceBytes() const { return deviceBytes; }
    uint64_t SourceBytesRead() const { return sourceBytesRead; }

    /**
     * 读取实际常驻位置的 FP16 内容供验收使用。CPU 原件与磁盘专家无需触发 H2D。
     * @param index 张量序号。
     * @param offset 偶数字节偏移。
     * @param bytes 正偶数字节长度，不超过 1 MiB 且不能越界。
     * @return FP16 原始字节；使用同一执行 stream，失败抛异常。
     */
    std::vector<uint8_t> Read(uint32_t index, uint64_t offset, uint32_t bytes) const;

    /** 同步 stream 并释放全部 GPU 权重，可重复调用；失败须终止 worker。 */
    void Clear();

private:
    /** 检查当前设备与构造时一致；拒绝隐式设备迁移。 */
    void CheckDevice() const;
    uint32_t contextLimit = kQwen3MaxContextTokens; // 每个请求最多可访问的 KV token 数。
    uint32_t kvTokens = kQwen3MaxContextTokens;    // 单卡连续 KV 的实际预留 token 数。
    int kvPages = -1; // 正式页池的显式页数。-1 沿用默认计算。
    int device = -1;
    cudaStream_t stream;
    uint64_t deviceBytes = 0, sourceBytesRead = 0;
    std::vector<Qwen3DeviceTensor> tensors;
    Qwen3ShardPlan plan;
    std::unique_ptr<PagedExpertWeights> paging; // 单卡路由专家页表，启动时建立。
    std::unique_ptr<WeightOffload> offload; // 此 worker 独占的 CPU 原件和执行槽。
};

} // namespace distributed
} // namespace fastllm
#endif
