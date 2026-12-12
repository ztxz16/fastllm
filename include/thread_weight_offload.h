#pragma once

#include "fastllm.h"
#include "weight_offload.h"
#include <mutex>

namespace fastllm {

/** 单 GPU 线程执行器的模型私有权重。Data 只借用主机原件和模块内的设备地址。 */
class ThreadWeightOffload {
  public:
    ThreadWeightOffload(WeightMap &weights, const std::string &config, int device);
    ~ThreadWeightOffload();
    ThreadWeightOffload(const ThreadWeightOffload &) = delete;
    ThreadWeightOffload &operator=(const ThreadWeightOffload &) = delete;

    /** 一次 Eager 批前向独占模块及槽位；所有请求读完当前层后才能切换到下一层。 */
    class Forward {
      public:
        Forward(ThreadWeightOffload *owner, int batch, int tokens);
        ~Forward();
        void Enter(int layer);
        void Finish();

      private:
        ThreadWeightOffload *owner;        // 空指针保留原来的执行路径。
        std::unique_lock<std::mutex> lock; // 活跃批次独享可变设备视图。
        int current = -1;                  // -1 表示嵌入或输出模块。
        bool active = false;               // 进入后置位，最后一次使用提交后清除。
    };

  private:
    std::mutex mutex;                         // 保护同一模型的多次前向。
    int device;                               // CUDA 逻辑设备，创建后固定。
    std::unique_ptr<WeightOffload> store;     // 锁页主机原件和预取池。
    std::map<int, std::vector<Data *>> views; // 每层借用 store 地址的张量，指针由模型持有。
};
} // namespace fastllm
