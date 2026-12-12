#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fastllm {

/** 模型初始化后的一份本地参数描述。顺序由模型决定，同一描述只计一次预算。 */
struct OffloadParameter {
    std::string name;   // 最终推理参数的点分全名，含层号或专家号。
    uint64_t bytes;     // 本 rank 计算布局的实际字节数，含内联量化数据。
    std::string layout; // 数据类型、形状及步幅的标识，用于保证槽位兼容。
};

/** 每个模型、设备独占的只读权重存储。主机原件、复制流、事件和固定槽均由本对象持有。 */
class WeightOffload {
  public:
    WeightOffload(const std::string &config, const std::vector<OffloadParameter> &parameters,
                  const std::vector<std::string> &globalNames, int rank, void *computeStream);
    ~WeightOffload();
    WeightOffload(const WeightOffload &) = delete;
    WeightOffload &operator=(const WeightOffload &) = delete;

    /** 初始化时加载器写入的主机地址；未卸载返回空指针。 */
    void *Host(const std::string &name) const;
    /** 冻结 CPU 原件，启动首批预取。 */
    void Start();
    /** 返回算子使用的设备指针。copy 按需建副本，预取等就绪，UVA 返回映射地址。 */
    void *Acquire(const std::string &name);
    /** 本次模块读取已提交；回收临时副本或排队下一份预取。 */
    void Finish(int layer);
    /** 记录显式进入的层，单层诊断也可跳转到非顺序层。 */
    void Begin(int layer);
    uint64_t PoolBytes() const;
    static int Layer(const std::string &name);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl; // 绑定创建时的 CUDA 设备；模型销毁前清理在途工作。
};

} // namespace fastllm
