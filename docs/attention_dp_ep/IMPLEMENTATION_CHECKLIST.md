# Attention DP/EP 功能实现清单

整理日期：2026-11-29。本文件单独维护 Attention DP/EP 的模块清单、待实现功能、
职责边界与验收范围；[项目 TODO](../../project/TODO.md#attention-dp-ep-checklist) 保留编号和状态汇总。
**实现、验证、验收分别判断；当前验收状态只在 TODO 主表维护，原编号与历史证据继续保留。**
架构与数据流见 [架构说明](README.md)，测试执行约定见
[ATTENTION_EP.md:1](../../test/distributed/ATTENTION_EP.md#L1)。

## 1. 功能模块与实现职责

下表“已接入”描述现有正式代码路径，不表示所有配置已通过验收；“待实现”项目单独列出。

| 功能模块 | 当前实现与职责 | 实现语言 / 技术 | 验收与后续事项 |
| --- | --- | --- | --- |
| 并行拓扑 | 已接入 Attention DP=EP、TP=1 的同组部署；配置边界见 [README.md:25](README.md#L25) | Python 配置校验 | 拓扑与缩小模型覆盖见 [EP-06](../../project/TODO.md#ep-06) |
| 权重分配 | 已接入复制 Attention 等权重、按专家归属分配路由专家；见 [README.md:16](README.md#L16) | C++ 权重加载 | 模型与回归见 [EP-03](../../project/TODO.md#ep-03)、[EP-06](../../project/TODO.md#ep-06) |
| 请求选择副本 | 已接入轮转、前缀匹配和负载评分；见 [qwen_moe_process_session.py:179](../../tools/fastllm_pytools/qwen_moe_process_session.py#L179) | Python 现有会话队列与路由 | `load`、默认策略及实例内接口统一集中跟踪 [RT-01](../../project/TODO.md#rt-01)、[RT-02](../../project/TODO.md#rt-02) |
| 联合轮次与空闲 worker | 已接入整组动作下发，空闲 rank 仍参与 EP；见 [README.md:63](README.md#L63) | Python 会话组织；C++ 协议、worker 与采样 | 生命周期见 [EP-04](../../project/TODO.md#ep-04)；现有 Python 层复用队列、取消与流式接口，新增核心调度优先 C++ |
| 本地 Attention 与 KV | 已接入请求所属 rank 上的 Attention、活动 KV 和前缀快照；见 [README.md:38](README.md#L38)、[README.md:81](README.md#L81) | CUDA C++ 计算与缓存管理 | 前缀一致性 [EP-01](../../project/TODO.md#ep-01)；共用 KV 管理与布局 [KV-01](../../project/TODO.md#kv-01)、[KV-02](../../project/TODO.md#kv-02) |
| 当前 EP 通信 | 已接入全组 AllGather 隐藏状态和路由信息、ReduceScatter 返回专家贡献；见 [qwen3_layer.cu:743](../../src/distributed/qwen3_layer.cu#L743)、[qwen3_layer.cu:819](../../src/distributed/qwen3_layer.cu#L819) | CUDA C++ 调用 NCCL | 当前路径回归见 [EP-03](../../project/TODO.md#ep-03)；按目标 rank 分发另列 [EP-10](#ep-10) |
| 专家计算与有序合并 | 已接入本 rank 专家计算和按专家 ID 顺序合并；见 [README.md:115](README.md#L115)、[qwen_moe_kernels.cuh:234](../../src/distributed/qwen_moe_kernels.cuh#L234) | CUDA C++、cuBLAS；可选 CUTLASS SM70 专家 GEMM | 全链路不变性 [EP-02](../../project/TODO.md#ep-02)；固定 Split-K 评估 [EP-09](../../project/TODO.md#ep-09) |
| Decode CUDA Graph | 已接入联合轮次的捕获、元数据更新与回放；见 [README.md:94](README.md#L94) | C++ 路径选择；CUDA C++ / CUDA Runtime 资源管理 | 原路径生命周期见 [EP-04](../../project/TODO.md#ep-04)；新通信路径兼容见 [EP-11](#ep-11) |
| Prefill CUDA Graph | 待实现：为 Prefill 接入图捕获与回放，具体方案待定 | 拟由 C++ 选择执行路径；CUDA C++ / CUDA Runtime 管理图与缓冲区 | 功能范围见 [EP-15](#ep-15) |
| 混合 Prefill/Decode 轮次的执行模式 | 当前新 Prefill 使整组退回 Eager；与 vLLM / SGLang 的条件化 Graph 协商存在差异 | 当前 C++ 统一选择轮次模式；后续方案待定 | 差异、改进边界及协同验收见 [EP-16](#ep-16) |
| 按专家目标 rank 按需分发 | 待实现：只向所选专家所在 rank 发送输入，返回对应专家贡献 | C++ 协议与资源管理；CUDA C++ 或 Triton 打包/解包 | 通信、Graph、模型生成、性能分别见 [EP-10](#ep-10)～[EP-13](#ep-13) |

## 2. 功能改进与验收清单

每个编号沿用原范围，不把后续功能并入已完成的局部验收。下表列工作内容，
当前实现、验证及验收状态统一查看 [TODO 汇总表](../../project/TODO.md#attention-dp-ep-checklist)。

| 编号 | 功能 / 验收对象 | 实施范围 |
| --- | --- | --- |
| [EP-01](../../project/TODO.md#ep-01) | 前缀缓存输出一致性 | 定位命中/未命中的首个差异，按原范围复验；保留已回退诊断代码的边界。 |
| [EP-02](../../project/TODO.md#ep-02) | 全链路批次不变性 | 先验证已定位的专家 Gate/Up、Down，再逐步检查其余算子及 KV；满足要求的实现继续复用。 |
| [EP-03](../../project/TODO.md#ep-03) | 完整正确性与回归矩阵 | 覆盖输入长度、并发、准入顺序、Eager/Graph 和缓存状态；原 165 项矩阵按每脚本不超过 50 项拆分。 |
| [EP-04](../../project/TODO.md#ep-04) | 服务与生命周期 | 验证正式 HTTP/CLI、流式返回、队列、取消、超时、空闲 rank、缓存清理、worker 故障与资源释放。 |
| [EP-05](../../project/TODO.md#ep-05) | 性能与最终交付 | 在功能通过的版本上比较相同工作量，记录延迟、吞吐、显存、实际执行路径和交付证据。 |
| [EP-06](../../project/TODO.md#ep-06) | HTTP、小模型、TP/DP、HF 回归 | 分别核对各项覆盖和报告，保留独立失败，不用局部生成结果覆盖其他回归。 |
| [EP-07](../../project/TODO.md#ep-07) | 性能与交付材料汇总 | 核对缺失报告与完整测量数值，保留原始样本、运行环境和版本记录。 |
| [EP-08](../../project/TODO.md#ep-08) | Decode 分页容量边界用例 | 按实际页池配置验证容量边界、输出与失败清理；测试修正和服务器 GPU 复验分别判断。 |
| [EP-09](../../project/TODO.md#ep-09) | 固定 Split-K 专家 GEMM 评估 | 先明确固定拆分与归约顺序，验证数值语义和不变性，再测完整开销与性能。 |
| [EP-10](#ep-10) | 按需分发与回收 | 实现目标 rank 打包、同卡输入去重、专家槽位反向回收及空闲 rank 协议；独立验证 Eager 通信。 |
| [EP-11](#ep-11) | 新通信路径的 CUDA Graph | 接入现有捕获/回放，验证动态路由、固定缓冲、跨请求复用及释放。 |
| [EP-12](#ep-12) | 新通信路径的模型生成 | 通过正式推理入口对照现有通信路径，覆盖 Eager/Graph、并发和准入顺序。 |
| [EP-13](#ep-13) | 新通信路径的通信量与性能 | 分别测量有效载荷、控制通信、打包/回收开销和端到端收益；如实记录退化场景。 |
| [EP-14](#ep-14) | Prompt 最多 2048 Token 的硬限制 | 记录当前 Attention DP/EP 路径的 Prompt、上下文与 KV 容量限制；修改方案、目标长度和验收范围待定。 |
| [EP-15](#ep-15) | Prefill CUDA Graph 支持 | 为正式 Prefill 路径增加图捕获与回放；长度适配、捕获范围、回退策略及验收方案待定。 |
| [EP-16](#ep-16) | 混合 Prefill/Decode 轮次的 Graph 协商 | 记录当前整组 Eager 与 vLLM / SGLang 的策略差异；讨论按整组能力选择 Graph 或回退，修改方案待定。 |

请求路由统一与默认 `load` 复用 [RT-01](../../project/TODO.md#rt-01)，
健康副本轮询与排队复用 [RT-02](../../project/TODO.md#rt-02)；
KV 公共管理与布局分别复用 [KV-01](../../project/TODO.md#kv-01)、[KV-02](../../project/TODO.md#kv-02)，不另编重复事项。
PD 跨服务交接的具体配置与验收继续归 [PD 清单](../pd_disaggregation/README.md)。

## 3. 按需分发与回收的功能范围

EP-10～EP-13 分别覆盖通信、Graph、模型生成和性能。具体通信后端在设计阶段选择，
不预设必须接入 DeepEP 或 FlashInfer；现有 AllGather/ReduceScatter 保留作可选基线。

<a id="ep-10"></a>

### EP-10｜MoE 按目标 rank 按需分发与回收（Eager 通信正确性）

汇总与当前状态：[EP-10](../../project/TODO.md#ep-10)。

**需求来源（2026-11-28）**：用户要求把按专家路由按需分发纳入功能实现清单。
当前先算 Top-K，再向全组 AllGather 隐藏状态、专家 ID 和权重，最后 ReduceScatter
返回贡献；代码依据为 [qwen3_layer.cu:736](../../src/distributed/qwen3_layer.cu#L736)、
[qwen3_layer.cu:743](../../src/distributed/qwen3_layer.cu#L743)、
[qwen3_layer.cu:819](../../src/distributed/qwen3_layer.cu#L819)。

**功能范围**：由 Top-K 专家归属确定目标 rank，只向需要该 Token 的 rank 发送隐藏状态
及必要路由信息。同一 Token 选中同一目标 rank 的多个专家时，隐藏状态按目标 rank 去重，
但保留各专家的 ID、权重及输出槽位。本地专家直接使用本地输入；专家结果按来源 rank、
Token 和专家槽位回收。请求、Attention 和 KV 仍留在原 rank。

- 示例：GPU0 上的 Token 只选中 GPU0、GPU2 的专家，则 GPU0 只向 GPU2 发送该 Token
  的远端输入；GPU1、GPU3 不接收这份隐藏状态，但仍可能参与组内计数、同步和其他 Token 的工作。
- Dispatch/Combine 是两段逻辑，不保证仅调用两次通信 API。保留联合轮次和各层通信顺序；
  无本地请求、零发送、零接收的 rank 也须正确推进，不能因跳过必要协议而死锁。
- 回收后保留现有按专家 ID 升序、FP16 逐项累加语义，不能擅自先在目标 rank 上合并多个
  专家而改变舍入顺序；依据 [qwen_moe_kernels.cuh:234](../../src/distributed/qwen_moe_kernels.cuh#L234)。
- 保留现有 AllGather/ReduceScatter 路径作可选基线。明确配置和能力检查，记录实际后端；
  严格验收不得静默回退。通信库和具体协议在设计时选择，不预设 DeepEP/FlashInfer 依赖。

**职责与技术**：C++ 负责通信协议、后端选择与资源生命周期；CUDA C++ 或 Triton 负责
设备端目标计数、打包/解包和槽位恢复；Python 仅用于配置、测试及工具编排。

**独立验收对象**：Eager 下的 GPU 分发/回收正确性。覆盖仅本地、单一远端、多个远端、
同卡多专家、全卡命中、空闲 rank、不同 Token 数及容量边界；验证无丢失、重复或槽位错配，
未命中的 rank 不接收该 Token 的隐藏状态。张量按专属规则记录误差与 WARNING，路由、协议、
形状和资源错误判 FAIL。模型生成、Graph 与性能分别见 EP-12、EP-11、EP-13，不相互代替。

<a id="ep-11"></a>

### EP-11｜按需分发的 CUDA Graph 与缓冲区生命周期

汇总与当前状态：[EP-11](../../project/TODO.md#ep-11)。

**范围**：新通信路径接入已有 Decode 捕获与回放，保留固定地址和资源生命周期约束。
各轮 Top-K 与发送/接收数量变化时，设备元数据、容量和同步仍须正确；说明可支持的模型、
设备与通信库组合，不用 Eager 运行冒充 Graph 回放。

**职责与技术**：C++ 管理通信资源及生命周期，CUDA C++ / CUDA Runtime 管理固定设备缓冲、
元数据更新及 Graph；Python 仅负责配置与验收编排。

**独立验收对象**：首次捕获、连续回放、路由变化、活跃/空闲转换、跨请求复用及退出释放。
记录实际捕获/回放证据，验证无越界、旧数据串轮、提前覆盖或缓冲提前释放；服务器执行通过
后仅确认该兼容范围，完整生成另由 EP-12 判断。

<a id="ep-12"></a>

### EP-12｜按需分发的正式模型生成对照

汇总与当前状态：[EP-12](../../project/TODO.md#ep-12)。

**范围**：从正式推理入口选择新通信后端，与现有 AllGather/ReduceScatter 路径对照。
统一 Prompt Token ID、输出长度、采样、KV/前缀状态及 Eager/Graph 配置；覆盖单请求、
多请求、不同准入顺序和空闲 rank。保存实际后端证据，不能只用孤立通信微基准替代模型验证。

**职责与技术**：C++ / CUDA C++ 正式推理路径执行；Python 测试编排、候选比较与报告。

**独立验收对象**：新旧通信路径的完整模型生成，按 [QA-01](../../project/TODO.md#qa-01) 的
`exact → top5 → top5_near_tie` 逐级接受，保留 WARNING、接受等级和未执行项 SKIP，
不追加 numeric。功能异常或证据缺失不能记通过。前缀一致性和全链路不变性仍分别归 EP-01、
EP-02；候选级接受不证明 Token 完全相同，也不自动关闭这些既有事项。

<a id="ep-13"></a>

### EP-13｜按需分发的通信量与端到端性能对比

汇总与当前状态：[EP-13](../../project/TODO.md#ep-13)。

**范围**：在功能通过的配置上，与现有 AllGather/ReduceScatter 比较。分别记录隐藏状态、
路由元数据、专家贡献及控制通信的字节数，区分有效载荷、padding 和控制开销；无法实测的
传输量明确标为 estimated。计入打包、解包、计数交换、分发与回收开销，再测正式推理整体表现。

**职责与技术**：C++ / CUDA C++ 提供计时和路径证据，Python 负责后台编排与报告汇总。
不因方案使用按需分发就预先承诺加速；Top-K 覆盖所有 rank 时仍可能需要向所有远端发送。

**独立验收对象**：通信量与性能测量结果可复现、可比较。覆盖目标 rank 稀疏、同卡多专家、
全卡命中、单/多请求及不同 Prompt 长度；Eager/Graph 分别报告。统一输入与计时范围，
至少独立 5 轮，记录 Median、P95、CV、吞吐或 TTFT/逐 Token 延迟、显存及实际后端。
加速比为基线耗时 / 新路径耗时，如实保留退化场景；性能提升与功能通过分别判断。
遵守项目每脚本 ≤50 case、后台运行和独立证据目录规则，输出 Markdown、CSV、JSON、XLSX。

## 4. 已知限制与待定修改

<a id="ep-14"></a>

### EP-14｜Prompt 最多 2048 Token 的硬限制

**记录日期：2026-11-29。修改方案待定。** 用户要求先记录当前硬限制，本次仅更新功能清单。
汇总与当前状态见 [TODO](../../project/TODO.md#ep-14)。

**现状与影响**：当前 Attention DP/EP 路径拒绝超过 2048 Token 的 Prompt，无法承接更长的
Prompt；这是现有实现边界，不是 Attention DP/EP 的原理限制，也不能解释成已支持分块
Prefill、只是每块最多 2048 Token。

- C++ worker 解包时拒绝 `count > 2048`，见 [tp_worker.cpp:336](../../tools/src/tp_worker.cpp#L336)。
- Prompt 与上下文上限使用同一个 2048 常量，见 [qwen3_limits.h:8](../../include/distributed/qwen3_limits.h#L8)；
  请求准入同时检查 Prompt 长度与请求容量，见 [qwen3_layer.cu:1447](../../src/distributed/qwen3_layer.cu#L1447)。
- CUDA C++ 的 Attention 概率缓冲与连续 KV 预留也依赖该上限，见
  [qwen3_layer.cu:198](../../src/distributed/qwen3_layer.cu#L198)、
  [qwen3_layer.cu:978](../../src/distributed/qwen3_layer.cu#L978)。仅删除入口检查不能解决这些限制。

**后续边界**：修改方案、目标上下文长度、具体改造范围与验收标准均待讨论确定；
本次不选定实现方案、不修改运行时代码，不表示长 Prompt 支持已实现或通过验证。

<a id="ep-15"></a>

### EP-15｜Prefill CUDA Graph 支持

**需求记录（2026-11-29）**：用户要求将 Prefill CUDA Graph 纳入功能清单，具体实现方案待定。
汇总与当前状态见 [TODO](../../project/TODO.md#ep-15)。

**现状**：当前 Attention DP/EP 仅支持 Decode CUDA Graph。新请求的 Prefill 会关闭该联合
轮次的 Graph，见 [moe_generate.cpp:154](../../tools/src/moe_generate.cpp#L154)；
执行器还会拒绝 Prefill 的 Graph 模式，并要求 Graph 轮次中每个活跃 rank 只处理 1 个 Token，见
[qwen3_layer.cu:1438](../../src/distributed/qwen3_layer.cu#L1438)、
[qwen3_layer.cu:1494](../../src/distributed/qwen3_layer.cu#L1494)。这是当前实现边界。

**功能目标与待定方案**：在正式 Prefill 推理路径接入 CUDA Graph 捕获与回放。
不同 Prompt 长度的适配、完整图或分段图、捕获与缓存策略、固定缓冲区生命周期、
多 rank 协同及不适用时的 Eager 回退均待设计；支持范围与验收标准确定后再拆分验收对象。
核心执行路径与资源管理优先采用 C++ / CUDA C++，Python 仅负责必要的配置、测试与报告。

**范围关系**：[EP-11](#ep-11) 跟踪按需通信接入现有 Decode Graph 的兼容性；本项单独扩展
Prefill Graph。Prompt 长度硬限制仍由 [EP-14](#ep-14) 跟踪，支持 Prefill Graph 不等于解除该限制。
本次仅记录需求，未修改推理实现或执行 GPU 验证。

<a id="ep-16"></a>

### EP-16｜混合 Prefill/Decode 轮次的 Graph 协商差异

**需求记录（2026-11-29）**：用户要求记录与 vLLM / SGLang 的执行策略差异，修改方案待定。
汇总与当前状态见 [TODO](../../project/TODO.md#ep-16)。

**当前行为**：例如 GPU0 开始 Prefill、GPU1～3 继续 Decode，只要任一 rank 出现新请求，
协调器就关闭整轮 Graph，所有 rank 使用 Eager。依据为
[moe_generate.cpp:154](../../tools/src/moe_generate.cpp#L154)；统一模式下发见
[moe_generate.cpp:174](../../tools/src/moe_generate.cpp#L174)。因此新请求准入也会影响其他
rank 的 Decode 执行路径。这是当前实现策略，不是 EP 必须遵守的“有 Prefill 就全组 Eager”规则。

**上游对照（2026-11-29 查阅主分支；受后端、配置与形状限制）**：

| 引擎 | 整组协同与混合轮次行为 | 依据 |
| --- | --- | --- |
| vLLM | 在 Eager、分段 Graph、完整 Graph 中统一取各 rank 模式的最低档；任一 rank 只能 Eager 时全组 Eager。Prefill 支持分段 Graph 等路径，混合轮次不必一律 Eager。 | [dp_utils.py:114](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/dp_utils.py#L114)、[官方 CUDA Graph 模式说明](https://docs.vllm.ai/en/latest/design/cuda_graphs/#cudagraphmodes) |
| SGLang | 汇总各 rank 对 Decode / Prefill Graph 的投票；出现 Prefill 会禁用整组 Decode Graph。在支持的 breakable Prefill Graph 配置下，符合条件的 Decode 可转换为单 Token Extend，让整组回放 Prefill Graph；否则回退。 | [dp_attn.py:333](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler_components/dp_attn.py#L333)、[dp_attn.py:413](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler_components/dp_attn.py#L413)、[dp_attn.py:455](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler_components/dp_attn.py#L455)、[dp_attn.py:934](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler_components/dp_attn.py#L934) |

上述是有条件的能力对照，不表示两者在任意部署下都能使用混合轮次 Graph，也不表示各 rank
可以任意混用执行模式。SGLang 上述 Prefill Graph 路径还会拒绝含无 Token rank 的轮次，见
[prefill_cuda_graph_runner.py:1572](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py#L1572)。

**待讨论改进**：结合 [EP-15](#ep-15) 的 Prefill Graph 能力，评估按整组可执行能力选择
完整图、分段图或 Eager；保持各层 EP 通信顺序、数据形状及缓冲区生命周期一致。
不直接删除现有保护条件；具体模式集合、协商协议、padding 和回退条件待设计。

**职责与验收边界**：拟由 C++ 负责能力汇总与轮次模式选择，CUDA C++ / CUDA Runtime
负责图回放及缓冲区，Python 仅用于配置和验收编排。本项独立验收混合轮次的模式选择与
组内协议一致性：覆盖全 Decode、Prefill 与 Decode 混合、含空闲 rank、形状不受支持和模式
切换，记录各 rank 的实际模式与回退原因，验证通信无错配或死锁。具体支持配置与通过标准
待设计确认；Prefill 图本身归 EP-15，模型生成回归与性能分别归 EP-03、EP-05。
本次仅记录差异，未修改推理实现或执行 GPU 验证。
