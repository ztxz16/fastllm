# TP（Tensor Parallel）框架

TP 将一个模型的张量计算分配到多张 GPU。同一请求的每个生成步由所有 rank
共同完成，各卡持有部分权重与本地 KV，在层内通过集体通信合并计算结果。

下图以 **普通进程 TP、稠密 Qwen3、DP=1 / TP=4** 为例，右侧补充默认线程后端的
进程边界。四张卡共同组成一个模型副本。切分规则来自当前分片加载实现，见
[qwen3_shard_loader.cpp:309](../../src/distributed/qwen3_shard_loader.cpp#L309)。

## 框架图

![FastLLM TP 框架：请求控制、四卡分片计算、两次 AllReduce 与 logits 返回](images/tp_framework.svg)

[打开 SVG 原图](images/tp_framework.svg)。SVG 可直接在浏览器打开，也可作为矢量源文件编辑；
放大后文字与连线仍保持清晰，无需 Mermaid 插件或外部图片资源。

- 灰色箭头：请求控制或本地计算推进。
- 黄色横条：所有 rank 参与的 GPU AllReduce SUM。
- 绿色箭头：分片 logits 返回协调器，以及 Token 返回服务的结果路径。
- 虚线框：重复执行的 Transformer 层；最终归一化和词表投影位于全部层之后。

图中省略了残差旁路、Q/K 归一化、RoPE 等细节；箭头表达逻辑依赖，不表示异步重叠。
完整单层实现见 [qwen3_layer.cu:876](../../src/distributed/qwen3_layer.cu#L876)。

## 两种运行后端

| 后端 | 进程与 GPU 的关系 | 调用边界与代码依据 |
| --- | --- | --- |
| `thread`（默认） | 一个进程内由常驻线程驱动多张 GPU；各卡执行本地分片 | 默认配置见 [util.py:515](../../tools/fastllm_pytools/util.py#L515)；线程 Qwen3 的逐卡执行见 [qwen3.cpp:2925](../../src/models/qwen3.cpp#L2925)。 |
| `process`（主图） | Python 服务连接独立 C++ 协调器；协调器管理每张 GPU 对应的 C++ worker 进程 | 工厂分支见 [util.py:653](../../tools/fastllm_pytools/util.py#L653)；会话启动见 [qwen3_process_session.py:186](../../tools/fastllm_pytools/qwen3_process_session.py#L186)；进程组启动见 [process_group.cpp:829](../../src/distributed/process_group.cpp#L829)。 |

两种后端有各自的执行和资源管理流程。主图中的 Unix socket、协调器拼接 logits 和
CPU 采样说明针对进程路径，不能直接套用到线程路径。线程模型与具体算子还可能采用不同
执行策略；本图不将所有模型描述为同一个执行器。

普通进程入口当前允许未量化的 Qwen3 或 Qwen2 MoE，见
[process_tp.py:174](../../tools/fastllm_pytools/process_tp.py#L174)。本图只展开稠密 Qwen3，
MoE 的专家计算不属于图中的稠密 MLP；Attention DP/EP 的另一种分工见
[Attention DP/EP 文档](../attention_dp_ep/README.md)。

## 一次请求如何执行

1. **建立常驻会话。** Python 层解析参数、加载 Tokenizer、启动原生协调器并等待就绪。
   模型权重与 worker 跨请求保留；入口与会话接入见
   [process_tp.py:178](../../tools/fastllm_pytools/process_tp.py#L178)、
   [process_tp.py:203](../../tools/fastllm_pytools/process_tp.py#L203)。
2. **Prefill。** C++ 协调器将同一 Prompt 下发整组。各 rank 从相同 Token 开始，
   逐层计算各自的分片，并建立本地 KV。完整 GPU 提交链见
   [qwen3_layer.cu:1007](../../src/distributed/qwen3_layer.cu#L1007)。
3. **合并词表并采样。** 各 worker 返回自己的词表区间 logits，协调器校验区间连续性与
   数值有效性后拼接完整词表，在 CPU 上采样一个 Token。这里通过控制协议返回分片，
   图中不把它画成 GPU NCCL AllGather。拼接见
   [process_group.cpp:472](../../src/distributed/process_group.cpp#L472)，采样与循环见
   [qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80)。
4. **Decode 与结束。** 若继续生成，所有 rank 收到同一个新 Token，复用各自 KV 计算下一步；
   EOS、长度上限、取消或异常触发相应收尾。生命周期仍由原生生成链管理，见
   [qwen3_generation.cpp:101](../../src/distributed/qwen3_generation.cpp#L101)。

普通进程 TP 的单副本请求串行推进；图中四个 worker 不分别处理四个独立请求。
会话模型的边界见 [process_tp.py:145](../../tools/fastllm_pytools/process_tp.py#L145)。
需要多个完整副本并行处理请求时，可组合普通 DP，见 [DP 框架说明](../dp/README.md)。

## 单层计算与张量切分

采用 `Y = X × Wᵀ` 记法，权重逻辑形状为 `[输出维, 输入维]`。
设隐藏维为 `H`，MLP 中间维为 `I`，词表大小为 `V`。各 rank 的分片宽度由模型布局决定，
图中等宽卡片不要求所有张量都严格均分。

| 模块 | 各 rank 持有 / 计算的部分 | 输出与通信 | 代码依据 |
| --- | --- | --- | --- |
| Embedding、归一化 | Embedding 与归一化权重复制 | 相同 Token 产生相同的完整隐藏状态 | [qwen3_shard_loader.cpp:384](../../src/distributed/qwen3_shard_loader.cpp#L384)、[qwen3_shard_loader.cpp:395](../../src/distributed/qwen3_shard_loader.cpp#L395) |
| QKV 投影 | 沿输出维按 Q/KV 头切分，输入隐藏维 `H` 保持完整 | 产生本地 Q/K/V；随后进行本地头的 Attention | [qwen3_shard_loader.cpp:403](../../src/distributed/qwen3_shard_loader.cpp#L403)、[qwen3_layer.cu:876](../../src/distributed/qwen3_layer.cu#L876) |
| Attention 与 KV | 同一请求的本地 Q 头及对应 KV 头 | KV 留在各自 worker；本地 Attention 不需要汇集全部头的 KV | [qwen3_layer.cu:892](../../src/distributed/qwen3_layer.cu#L892) |
| O 投影 | 沿输入维切分，输出维 `H` 完整 | 先得到 `[T,H]` 局部贡献，AllReduce SUM 后加残差 | [qwen3_shard_loader.cpp:426](../../src/distributed/qwen3_shard_loader.cpp#L426)、[qwen3_layer.cu:906](../../src/distributed/qwen3_layer.cu#L906) |
| Gate / Up、SwiGLU | Gate / Up 按同一中间维区间切分；本地执行 SwiGLU | 中间激活保持分片 | [qwen3_shard_loader.cpp:453](../../src/distributed/qwen3_shard_loader.cpp#L453)、[qwen3_layer.cu:921](../../src/distributed/qwen3_layer.cu#L921) |
| Down 投影 | 沿输入中间维 `I` 切分，输出维 `H` 完整 | 再执行一次 AllReduce SUM，随后加残差 | [qwen3_shard_loader.cpp:465](../../src/distributed/qwen3_shard_loader.cpp#L465)、[qwen3_layer.cu:924](../../src/distributed/qwen3_layer.cu#L924) |
| 最终词表投影 | 权重按词表输出维 `V` 切分 | 各 rank 产生本地词表 logits，由协调器拼接 | [qwen3_shard_loader.cpp:387](../../src/distributed/qwen3_shard_loader.cpp#L387)、[qwen3_layer.cu:1027](../../src/distributed/qwen3_layer.cu#L1027) |

两次规约均合并各卡对同一输出的贡献。以 Down 为例：

```text
各 rank：partial_r[T,H] = activated_r[T,I_r] × down_weight_r[H,I_r]ᵀ
全组求和：output[T,H] = Σ_r partial_r[T,H]
各 rank 得到相同的完整 output，再与本地保留的残差合并。
```

**KV 头不一定均分。** TP 数不超过 KV 头数时，按 KV 头分区并分配对应 Q 头；
TP 数超过 KV 头数时，多个 rank 可以共享同一个 KV 头的副本，并分担其 Q 头。
实际头数约束与分配见 [qwen3_shard_loader.cpp:319](../../src/distributed/qwen3_shard_loader.cpp#L319)。
因此不能简单把每张卡的 KV 大小写成总 KV 的 `1 / TP`。

**切分名称以维度为准。** 通用线程加载代码的 `TP_LINEAR_ROW` 表示切权重第 0 维，
`TP_LINEAR_COLUMN` 表示切权重第 1 维，见
[model.cpp:455](../../src/model.cpp#L455)、[model.cpp:470](../../src/model.cpp#L470)。
本文使用“输入维 / 输出维”说明，避免与其他框架的 Row/Column Parallel 命名混淆。

## 模块职责与实现技术

| 模块 | 实现语言 / 技术 | 职责与调用边界 |
| --- | --- | --- |
| 参数、Tokenizer、服务接口 | Python | 选择后端、校验配置、编码请求并适配文本/流式接口；进入常驻会话后由原生端推进模型生成。[process_tp.py:151](../../tools/fastllm_pytools/process_tp.py#L151) |
| 常驻会话适配 | Python、Unix socket | 启动协调器、传递请求和取消、接收结果；用于复用现有服务入口。[qwen3_process_session.py:186](../../tools/fastllm_pytools/qwen3_process_session.py#L186) |
| 协调器、采样、进程管理 | C++ | 管理 worker 进程组及故障回收，执行 Prefill/Decode 循环、词表拼接与采样。[process_group.cpp:829](../../src/distributed/process_group.cpp#L829)、[qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80) |
| 分片权重规划与加载 | C++ | 根据 rank 规划头、中间维和词表区间，复制必要权重，构造本地分片。[qwen3_shard_loader.cpp:309](../../src/distributed/qwen3_shard_loader.cpp#L309) |
| 模型层计算 | CUDA C++、cuBLAS | 主机侧组织 GPU stream 与张量依赖，CUDA kernel 执行归一化、位置编码、激活与残差，线性层调用 GEMM。[qwen3_layer.cu:876](../../src/distributed/qwen3_layer.cu#L876) |
| 跨卡规约 | CUDA C++ 主机代码调用 NCCL；可选 CUDA IPC 与自定义 CUDA kernel | 在 GPU 执行流中对局部贡献求和。自定义实现仅用于满足条件的双卡；超出消息阈值显式走 NCCL。[process_allreduce.cu:115](../../src/distributed/process_allreduce.cu#L115)、[process_allreduce.cu:180](../../src/distributed/process_allreduce.cu#L180) |
| KV、前缀与 Decode Graph | CUDA C++ 主机代码、CUDA Runtime | 各 worker 管理本地缓存；请求开始可恢复前缀，Decode 可使用固定缓冲区捕获/回放。[qwen3_layer.cu:1310](../../src/distributed/qwen3_layer.cu#L1310)、[qwen3_layer.cu:1372](../../src/distributed/qwen3_layer.cu#L1372) |

图示四卡采用 NCCL，不能套用双卡自定义 AllReduce。当前普通进程 Qwen3 的激活与 KV
配置边界见 [process_tp.py:84](../../tools/fastllm_pytools/process_tp.py#L84)；
支持的 KV 布局为 `auto` / `paged`。完整执行、验收与报告约定见
[分布式测试说明](../../test/distributed/README.md)。

## 文件与维护

功能模块、待实现的 Embedding 词表分片及验收范围见
[TP 功能实现清单](IMPLEMENTATION_CHECKLIST.md)；当前状态见
[项目 TODO](../../project/TODO.md#tp-checklist)。

```text
docs/tp/
├── README.md
├── IMPLEMENTATION_CHECKLIST.md
└── images/
    └── tp_framework.svg
```

图文按 **2026-11-30 当前工作区**静态代码整理，链接行号对应该次快照。
维护时同步更新 SVG、README 和代码定位；SVG 本身就是可编辑源文件。
本文档描述架构与职责，不作为编译、GPU 正确性、批次不变性或性能验收证据。
