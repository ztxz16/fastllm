# Qwen4 融合后端扩展指南

适用于使用 `Qwen4ExpModel` 的模型。新 GPU 或权重精度如果沿用原有的算子输入输出、状态格式和通信顺序，优先只改后端分派与实现。一个完整 CUDA Graph 可以包含多个独立算子，进整图并不保证不同批量使用相同的融合核。

## 从哪些入口开始

| 范围 | 后端入口 | 要保持的约定 |
| --- | --- | --- |
| 解码和验证图 | [DecodeFusion](../../include/devices/cuda/qwen4-decode-fusion.h) | 切到目标设备再调用 `Current()`。预热、分配工作区和执行共用同一套能力判断。区分请求数、单请求验证宽度和总行数。 |
| HC 和残差 | `CanFuseDecodeHyperMix`、`TryFusedDecodeHyperMix`、`SelectMoeInput` | 确认下游能够消费输出，再决定是否延迟 O 投影或直接生成专家输入。 |
| GDN 和 QSA | `TryFusedDecodeProjections`、`TryFusedGdnVerify`、`TryProjectQsaWithIndexer`、`PreferIndexedQsaDecode` | 保持递推状态、拒绝回滚点、KV 页号与索引更新的一致性。 |
| PLE 和验证词表头 | `TryFusedPleTail`、`TryShardedPle`、`TryBoundedExactHeadTopK` | 保持历史位置、候选分数和词表分片范围一致。 |
| 纯 GPU 专家 | `PrepareTpExpert`、`TryFusedDecodeMoe`、`TryDecodeExpertsWithShared` | 检查权重布局、路由、共享专家与归约类型。只提供某个投影时仍允许逐段回退。 |
| Prefill | [融合接口](../../include/devices/cuda/qwen4-fusion-backend.h) 和 [分派实现](../../src/devices/cuda/models/qwen4-fusion-backend.cpp) | HC 与 GDN 的 `CanFuse` 先检查能力，`Try` 再检查本次张量。GDN 的 `projectionDone` 表示是否已完成输出投影。 |

SM70、SM75、SM89 和 SM120 共用 [解码融合核](../../src/devices/cuda/models/qwen4-fusion-kernels.cu)。`DecodeFusion::Current()` 根据当前设备和已编译的内核选择可用路径。SM89 和 SM120 的 [常驻 GDN 预填充](../../src/devices/cuda/models/qwen4-resident-gdn.cu) 由 CMake 单独编译。新增专用实现可放在独立编译单元，将编译条件限制在后端和 CMake。

## 纯 GPU 与混推

[批量执行](../../src/models/qwen4_exp_batch.inc) 负责层序、图生命周期和回退。单卡混推验证也调用骨干融合入口。开发新核时需同时检查预打包权重和 `DirectVerifyWeights` 下的原始布局，避免为混推额外常驻一份重排权重。不支持当前布局时返回回退路径。

混推专家由 [BatchGraph](../../src/models/qwen4_exp_batch_graph.inc) 的 `Experts`、`Join` 和 `Seal` 接入 [HybridMoeGraph](../../src/utils/hybrid_moe.cpp)。设备常驻、临时搬运和 CPU 或 NUMA 三部分可能只处理本层路由的一部分。新增 GPU 专家核需要支持相应的路由子集、缓存槽和完成依赖，不能直接把整层交给纯 GPU 融合核。计时与普通回放可使用两个执行句柄，判断是否重抓应核对捕获事件。

## 改动边界与验收

1. 先确认已有张量和状态可以表达新实现。支持新文件编码、改变 KV 或 GDN 状态、增加跨卡同步、改变草稿验收协议时，同时检查加载、分片、图准备和回滚逻辑。
2. 在后端分别检查编译能力和运行条件。给单个算子增加支持时单独开放对应能力，避免连带启用未实现的路径。跨卡操作要求所有参与者对通信顺序达成一致。
3. 让拒绝融合的分支在写入不可重复的状态之前返回。已执行部分计算时，用显式完成标志控制后续步骤。设备执行错误不能当作不支持而重复写入。
4. 分别验证纯 GPU 和限制显存的混推，覆盖短批、宽批、分派边界及变长请求。核对算子误差、接受与拒绝后的状态、图复用、轮时和显存。新增 TP 能力还需要实测多卡。
