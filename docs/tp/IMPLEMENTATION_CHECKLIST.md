# TP 功能实现清单

整理日期：2026-12-03。本文件单独维护 TP 的模块清单、待实现功能、职责边界与验收范围；
[项目 TODO](../../project/TODO.md#tp-checklist) 保留编号和当前状态汇总。
**实现、验证、验收分别判断；当前验收状态只在 TODO 主表维护。**
架构与数据流见 [TP 框架说明](README.md)，测试约定见
[分布式测试说明](../../test/distributed/README.md)。

## 1. 功能模块与实现职责

下表以普通进程 TP、稠密 Qwen3 为主要依据；线程后端单独标注，不扩大为所有模型支持。
“已接入”表示已有正式代码路径，不表示全部配置已通过验收。

| 功能模块 | 当前实现与职责 | 实现语言 / 技术 | 验收与后续事项 |
| --- | --- | --- | --- |
| 执行后端 | 已接入默认线程后端和进程后端，二者资源管理独立；见 [README.md:25](README.md#L25) | Python 配置与会话适配；C++ 常驻线程、协调器与 worker | 按模型、后端分别确认覆盖 |
| Embedding 与归一化 | 当前复制完整权重；进程路径见 [qwen3_shard_loader.cpp:384](../../src/distributed/qwen3_shard_loader.cpp#L384)，线程 Qwen3 见 [qwen3.cpp:2874](../../src/models/qwen3.cpp#L2874) | C++ 加载；CUDA C++ 查表与归一化 | Embedding 词表分片另列 [TP-01](#tp-01) |
| QKV、Attention 与 KV | 按头切分 QKV，本地计算 Attention 并保存对应 KV；见 [README.md:72](README.md#L72) | C++ 分片规划；CUDA C++、cuBLAS | KV 头复制与不均分边界按实际布局验证 |
| O 投影 | 沿输入维切分，局部贡献 AllReduce SUM 后加残差；见 [qwen3_layer.cu:906](../../src/distributed/qwen3_layer.cu#L906) | CUDA C++、cuBLAS、NCCL | 不与 Embedding 合并通信混淆 |
| Gate / Up、SwiGLU、Down | 中间维切分；Down 局部贡献 AllReduce SUM；见 [qwen3_layer.cu:921](../../src/distributed/qwen3_layer.cu#L921) | CUDA C++、cuBLAS、NCCL | 本项描述稠密 MLP，不代表 MoE 专家路径 |
| LM Head 与 logits 合并 | 已按词表切分 LM Head，由协调器拼接 logits；见 [qwen3_shard_loader.cpp:387](../../src/distributed/qwen3_shard_loader.cpp#L387)、[process_group.cpp:472](../../src/distributed/process_group.cpp#L472) | C++ 分片与控制协议；CUDA GEMM | 已有输出投影分片，不等于输入 Embedding 已分片 |
| 跨卡规约 | NCCL；满足条件的双卡可用自定义 AllReduce；见 [process_allreduce.cu:115](../../src/distributed/process_allreduce.cu#L115) | CUDA C++、NCCL、CUDA IPC | 支持条件、消息大小及 Graph 兼容分别确认 |
| Embedding 词表分片 | 待实现：每卡仅持有部分词表，局部查表或填零，再跨卡求和 | C++ 加载与调用组织；CUDA C++ 或 Triton 查表；集体通信 | 功能、正式生成与性能分别见 TP-01～TP-03 |

## 2. 功能改进与验收清单

下表列范围；当前状态统一查看 [TODO 汇总表](../../project/TODO.md#tp-checklist)。

| 编号 | 功能 / 验收对象 | 实施范围 |
| --- | --- | --- |
| [TP-01](#tp-01) | Embedding 词表分片、查表与合并 | 分片加载、全局 ID 转本地行号、非本卡填零、跨卡 SUM；验证张量输出与分片边界 |
| [TP-02](#tp-02) | 分片 Embedding 的正式模型生成与 Graph 兼容 | 接入正式推理入口，对照现有完整词表路径；按后端验证 Eager、Decode Graph 及资源生命周期 |
| [TP-03](#tp-03) | 分片 Embedding 显存与性能 | 比较完整词表基线，分别测显存、查表加通信耗时和端到端表现 |

## 3. 词表分片的功能范围

<a id="tp-01"></a>

### TP-01｜Embedding 词表分片、查表与合并

**需求记录（2026-12-03）**：用户要求将此前讨论的词表分片列为待实现功能。
本次仅记录需求，不修改运行时代码；当前状态见 [TODO](../../project/TODO.md#tp-01)。

**现状**：已核对的 Qwen3 线程与普通进程 TP 路径复制完整 Embedding 表。
普通进程路径的 LM Head 已按词表分片，本项针对输入 Embedding，不重复立项输出投影。

**目标语义**：按词表行划分各 rank 的权重，向量维度保持完整。各 rank 处理相同 Token ID：

- 属于本 rank 的 Token，转换为本地行号并复制完整词向量。
- 不属于本 rank 的 Token，输出全零行；不读取无关权重行。
- 每卡输出形状均为 `[num_tokens, hidden_size]`，通过 AllReduce SUM 合并，
  使每卡得到完整 Embedding。查表 kernel 内不执行跨卡规约。

**职责**：C++ 管理词表区间、加载、布局与通信调用；CUDA C++ 或 Triton 执行查表和填零；
Python 仅负责必要配置与测试编排。是否采用融合 kernel、首批模型与后端、数据类型、
不均分及 padding 规则、共享 Embedding/LM Head 权重的处理方案待设计确认。
扩展词表如纳入支持，需明确其区间与偏移；不因参考 vLLM 就默认已有 LoRA 支持。

**独立验收对象**：分片加载和查表加合并的张量正确性。与完整词表查表对照，覆盖 TP=1、
多卡、区间边界、不均分、某 rank 无命中 Token、非法 ID 与声明支持的数据类型。
记录实际分片和通信路径；仅启动成功不能算通过。完整生成与性能分别归 TP-02、TP-03。

<a id="tp-02"></a>

### TP-02｜正式模型生成与 Graph 兼容

**范围**：接入正式推理入口，对照完整词表路径，验证 Prefill、Decode、Eager、
已有 Decode CUDA Graph、跨请求复用与释放。线程和进程后端分别记录覆盖，
CPU Embedding 路径及权重共享模型需明确兼容或拒绝边界。
模型生成按项目 `exact → top5 → top5_near_tie` 规则记录接受等级。
局部张量通过不替代完整生成；本项不新增 Prefill Graph 支持。
当前状态见 [TODO](../../project/TODO.md#tp-02)。

<a id="tp-03"></a>

### TP-03｜显存与性能对比

**范围**：以相同版本的完整词表复制路径为基线，统一模型、输入、TP 数、数据类型和执行模式。
分别记录各卡权重及峰值显存、局部查表耗时、含 AllReduce 的完整 Embedding 耗时，
以及正式生成的 TTFT、Decode 延迟或吞吐。通信与额外缓冲必须计入相应完整范围。
预期收益是减少每卡 Embedding 权重占用，不预先承诺延迟降低；保留通信导致退化的场景。
遵循项目重复测量与报告规范，功能通过与性能收益分别判断。
当前状态见 [TODO](../../project/TODO.md#tp-03)。
