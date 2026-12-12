# CPU 权重卸载功能清单

本清单记录 FastLLM 在 CPU 和 GPU 之间放置模型权重的功能需求与验收条件。各项的实现、验证和验收状态统一见[项目待办主表](../../project/TODO.md#load-01)。

| 部分 | 范围 |
| --- | --- |
| [第一部分：初始化时的权重放置与测试用例](INITIALIZATION_AND_TEST_CASES.md) | 已整理命令行、预算与筛选、分组选层、各 rank 的权重归属、单卡专家分页与重启恢复，以及 [PD 两端独立配置与启动校验](INITIALIZATION_AND_TEST_CASES.md#pd-offload) |
| [第二部分：推理时使用 CPU 常驻权重](#runtime) | 读取方式包括预取、UVA 直读和按需复制，覆盖单卡、多卡并行和 PD 分离部署 |

| 编号 | 功能 | 适用场景 |
| --- | --- | --- |
| [LOAD-01](#load-01) | 初始化时多线程读取 safetensors 权重分片 | 单卡启动，部分参数常驻 CPU，其余常驻 GPU |
| [LOAD-02](#load-02) | CPU 权重卸载总开关 | 启动时选择是否启用权重常驻 CPU 的策略 |
| [LOAD-03](#load-03) | 按 vLLM 规则分组选层 | 初始化时，每组选择末尾指定位置上的层 |
| [LOAD-20](#group-prefetch) | 分组卸载的默认预取、步长和触发时机对齐 vLLM | 首批预取在初始化结束时发起，后续由参与卸载的层触发 |
| [LOAD-21](#budget-uva) | 普通卸载显式指定 UVA 后端 | 按预算卸载，可选参数名筛选。UVA 启用失败时启动报错退出 |
| [LOAD-22](#budget-copy) | 普通卸载显式指定 copy 后端 | 在调用当前模块时，将其 CPU 常驻权重复制到 GPU 后计算 |
| [LOAD-23](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) | `--paged-experts-num-resident` 对齐 SGLang | 默认 `auto` 先安排 KV 再确定专家槽位数，手动 K 先固定每层 GPU 专家槽位 |
| [LOAD-24](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-initial-experts) | 分页专家的 GPU 初始权重对齐 SGLang | 每层按专家编号装入前 K 个 |
| [LOAD-25](INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 分页专家的 CPU 总预算 `--paged-experts-host-memory-gb` 对齐 SGLang | 支持显式预算和磁盘模式下自动估算，按层预算计算可驻留的完整专家数 |
| [LOAD-26](#budget-copy-oom) | 普通卸载的 GPU 权重副本分配失败 | `copy` 将显存不足错误返回给本次前向调用 |
| [LOAD-27](#budget-uva-capacity) | 显存放不下整块权重时通过 UVA 计算 | 已映射的 CPU 权重可供算子直接读取，激活、输出和工作区仍需显存 |
| [LOAD-28](#group-prefetch-pool) | 分组预取在初始化时分配固定 GPU 缓冲槽 | 按预取步长建槽，分配失败时报告显存不足并终止启动 |
| [LOAD-29](#group-prefetch-reuse) | 分组预取在推理时复用固定槽位 | 复制流等上一层读完再覆盖，计算流等新权重就绪再读取 |
| [LOAD-30](#paged-gpu-replacement) | 专家分页在 GPU 槽位已满时原址换入 | 保留本轮需要的驻留专家，在可替换槽中按 LRU 选择换入位置 |

<a id="load-01"></a>

## LOAD-01｜初始化时多线程读取权重分片

**功能要求（2026-12-10）**　多个加载线程可并发读取不同的 safetensors 分片文件。CPU 卸载预算决定哪些参数留在主机内存。即使分片读取的完成顺序发生变化，每个参数仍写入预定设备。

例如，CPU 卸载预算为 20 GiB，A（12 GiB）和 B（8 GiB）选定留在 CPU，D 留在 GPU。若 D 的数据先于 B 就绪，此时就可以将 D 载入 GPU，B 就绪后再填入 CPU。

**现有实现**　FastLLM 的 C++ 加载器按张量范围分派任务，每个读取线程处理分给它的张量。跨分片读取的实际并发情况由下面的验收用例确认。[model.cpp:4297](../../src/model.cpp#L4297)、[model.cpp:4958](../../src/model.cpp#L4958)。

**验收条件**

1. 从正式入口单卡加载同一个多分片模型，配置 CPU、GPU 各自保留部分权重。
2. 记录加载线程、分片文件和读取起止时间，确认至少两个线程读取不同分片的时间区间重叠。后台预读把文件页提前读入操作系统缓存，验收观察的是加载线程对分片的读取。
3. 与串行加载结果逐参数核对，确认权重内容和最终所在设备一致。

<a id="load-02"></a>

## LOAD-02｜CPU 权重卸载总开关

2026-12-11 确认采用布尔启动参数 `--enable-cpu-weight-offload`，默认关闭，使用时无需提供参数值。

| 启动参数 | 模型初始化行为 |
| --- | --- |
| 省略总开关及全部卸载选项 | 沿用现有权重加载方式。 |
| 省略总开关，但显式传入任一卸载选项 | 在读取权重前报错并以非零状态退出，包含显式传入 0 的情况。 |
| `--enable-cpu-weight-offload` | 启用卸载策略，将选中的权重保留在 CPU 内存中，供推理复用。 |

总开关只决定是否启用该策略。卸载预算决定放多少，选择规则决定放哪些权重。读取权重文件时临时使用的主机内存由加载器管理。

**验收条件**　通过正式启动入口分别省略和传入该参数，核对前者沿用原有放置方式，后者在初始化结束后将策略选中的权重保留在 CPU。

<a id="load-03"></a>

## LOAD-03｜按 vLLM 规则分组选层

2026-12-11 确认 FastLLM 的分组参数和选层行为对齐 vLLM。沿用 LOAD-02 的总开关，本项验收初始化时选出的层与权重。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--offload-group-size N` | `0` | 每 N 层一组。省略或设为 0 时关闭分组。 |
| `--offload-num-in-group M` | `1` | 每组选择末尾 M 个位置。启用分组时要求 `1 ≤ M ≤ N`。 |

按参与分组的层从 0 编号，层号 `i` 满足 `i % N >= N - M` 时选中。最后一组仍沿用完整组的位置，只选择实际存在的层。默认将选中层的全部已注册参数纳入卸载范围，普通 MLP 层和 MoE 层都按同一规则处理。[vLLM 分组参数说明](https://docs.vllm.ai/en/latest/configuration/engine_args/#--offload-group-size)、[prefetch.py:195](https://github.com/vllm-project/vllm/blob/28197184769bbabedfc1502ec9f0c7b792de83c3/vllm/model_executor/offloader/prefetch.py#L195)、[prefetch.py:210](https://github.com/vllm-project/vllm/blob/28197184769bbabedfc1502ec9f0c7b792de83c3/vllm/model_executor/offloader/prefetch.py#L210)。

**验收示例**　下表假定单卡，总开关已打开，各层均有可卸载参数。

| 模型层数 | N | M | 预期选中层号 |
| --- | --- | --- | --- |
| 12 | 4 | 1（默认） | 3、7、11 |
| 6 | 4 | 1 | 3 |
| 7 | 4 | 2 | 2、3、6 |

同时检查 N 为 0 时分组关闭、N 为 4 且 M 为 5 时启动报错。推理时的默认读取方式和预取步长见 [LOAD-20](#group-prefetch)。

<a id="runtime"></a>

## 第二部分　推理时使用 CPU 常驻权重

**已确认的首期需求**　FastLLM 在推理时支持预取、UVA 直读和按需复制。预取提前将权重复制到显存。UVA 直读由 GPU 在计算时访问映射到其地址空间的主机内存。按需复制在调用当前模块时才将其所需的 CPU 常驻权重复制到显存。该需求适用于单卡、多卡并行（TP、DP、Attention DP/EP）以及 PD 分离部署。

以第一部分记录的各 rank 权重位置和内容为基线，检查推理时实际使用的读取方式。分组卸载的默认行为见 [LOAD-20](#group-prefetch)，普通卸载显式选择的后端见 [UVA 直读](#budget-uva)和[按需复制](#budget-copy)。

<a id="group-prefetch"></a>

### LOAD-20｜分组卸载的默认读取方式与预取步长

开启总开关 `--enable-cpu-weight-offload` 并启用分组卸载后，默认使用预取。可选参数 `--offload-prefetch-step S` 控制沿**实际卸载层序列**提前多少步准备权重，默认值为 1。分组预取启用时，S 必须为正整数。CPU 常驻哪些层仍由分组参数决定。[vLLM 步长默认值，offload.py:66](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/config/offload.py#L66) · [启用时的校验，offload.py:107](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/config/offload.py#L107)

**触发时机与 vLLM 对齐。** 设本 rank 有 K 个实际卸载层。权重和 GPU 缓冲区准备好后，初始化流程发起前 `min(S, K)` 层的预取。每个卸载层在计算前等待自己的权重就绪，在该层的前向调用返回时，按步长发起后续预取。未参与卸载的层不推进预取序列。序列末端按 GPU 缓冲槽的归属为下一轮前向准备权重，复用槽前须等此前读取完成。[实际卸载层，prefetch.py:212](https://github.com/vllm-project/vllm/blob/9514440d4bf4d21cc298be91c129a650a9f0bb80/vllm/model_executor/offloader/prefetch.py#L212) · [首批预取，prefetch.py:390](https://github.com/vllm-project/vllm/blob/9514440d4bf4d21cc298be91c129a650a9f0bb80/vllm/model_executor/offloader/prefetch.py#L390) · [计算前等待和后续预取，prefetch.py:239](https://github.com/vllm-project/vllm/blob/9514440d4bf4d21cc298be91c129a650a9f0bb80/vllm/model_executor/offloader/prefetch.py#L239) · [跨轮选槽，prefetch.py:127](https://github.com/vllm-project/vllm/blob/9514440d4bf4d21cc298be91c129a650a9f0bb80/vllm/model_executor/offloader/prefetch.py#L127)

**验收示例**　12 层模型设置 `--offload-group-size 4 --offload-num-in-group 1`，卸载层依次为 3、7、11。记录连续两轮前向中实际发起复制的时机和目标层，并核对 GPU 读到的权重内容。

| 步长 | 首批预取 | 第 3 层前向返回时 | 跨轮检查 |
| --- | --- | --- | --- |
| 省略或显式设为 1 | 第 3 层 | 发起第 7 层预取 | 第 7 层触发第 11 层，第 11 层触发下一轮第 3 层 |
| 2 | 第 3、7 层 | 发起第 11 层预取 | 第 7 层使用独立的槽；第 11 层用完与第 3 层共用的槽后，触发下一轮第 3 层预取 |

上述配置应有相同的 CPU 常驻权重清单。步长为 0 或负数时，分组预取配置应在加载权重前报错。

### 分组预取的显存分配与复用

<a id="group-prefetch-pool"></a>

**LOAD-28　初始化建槽。** 每个 rank 在本地权重布局确定后、首批预取前建池。按层内参数名、形状、步幅和数据类型区分权重，每种组合分配 `--offload-prefetch-step S` 个 GPU 缓冲槽。若分配器最终报告 OOM，实例启动失败。自动缩短步长、换出其他常驻权重或切换 UVA 继续启动，均判失败。[vLLM 槽位分配，prefetch.py:94](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/prefetch.py#L94) · [步长与池容量，prefetch.py:365](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/prefetch.py#L365)

<a id="group-prefetch-reuse"></a>

**LOAD-29　运行时复用。** 按实际卸载层从 0 开始编号，第 i 个卸载层使用槽 `i % S`。复制流等计算流完成对该槽的最后一次读取，再把下一份 CPU 权重写入原地址。下一层计算等复制完成后再读该槽，跨轮前向同样遵守这两个顺序。[vLLM 写槽前等待，prefetch.py:549](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/prefetch.py#L549) · [计算前等待，prefetch.py:288](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/prefetch.py#L288)

**验收用例。** 单卡 8 层，设置 `--enable-cpu-weight-offload --offload-group-size 4 --offload-num-in-group 1`。第 3、7 层各有一个待预取的 3 GiB 连续权重，两者层内同名、布局相同、内容不同。为激活、KV 和工作区留足空间后，可供预取池分配的显存为 4 GiB。

| 验收对象 | 配置与判据 |
| --- | --- |
| LOAD-28 建槽失败 | 步长 2 需要两个槽，合计 6 GiB。应在初始化建池时报告 OOM，以非零状态退出。用足够容纳两个槽的显存作对照，核对启动成功且确实分配了两个槽。 |
| LOAD-29 同槽复用 | 步长 1 只建一个 3 GiB 槽，应能启动。连续运行两轮前向，核对第 3、7 层使用同一设备地址、复制和读取的先后顺序，以及两轮计算结果。若后续预取再次申请 3 GiB 权重副本，或因提前覆盖读到错误权重，均判失败。 |

<a id="budget-uva"></a>

### LOAD-21｜普通卸载显式指定 UVA 后端

开启总开关后，`--cpu-offload-gb G` 可搭配 `--offload-backend uva`，也可同时用 `--cpu-offload-params` 筛选权重。例如 `--enable-cpu-weight-offload --cpu-offload-gb 20 --cpu-offload-params experts --offload-backend uva` 要求 GPU 通过 UVA 直读本次卸载的专家权重。

显式指定 UVA 后，只有成功启用 UVA 并为所选权重建立 GPU 可读映射，实例才能就绪。如果平台不支持、运行环境禁用 UVA，或初始化时映射失败，程序须报告 `--offload-backend uva` 及具体失败原因，以非零状态退出。自动改用预取或计算前拷贝并继续启动，验收判为失败。

<a id="budget-copy"></a>

### LOAD-22｜普通卸载显式指定 copy 后端

开启总开关后，`--cpu-offload-gb G` 可搭配 `--offload-backend copy`，并可用 `--cpu-offload-params` 筛选权重。进入当前模块时，先将该模块所需的已卸载权重从 CPU 复制到 GPU。GPU 在复制完成后使用显存副本计算，CPU 原件保留供后续调用。

例如设置 `--enable-cpu-weight-offload --cpu-offload-gb 20 --offload-backend copy`，且第 7 层的权重 A 被选中卸载。验收时记录第 7 层的调用、A 的复制及算子实际读取的位置：复制在进入第 7 层时发起，算子从显存读取与 CPU 原件内容一致的 A。20 GiB 是常驻预算，每次复制量由当前模块实际需要的已卸载权重决定。

### 普通卸载在显存不足时的行为

以下两项对齐 vLLM 的推理行为。测试从正式入口运行，确认选定后端和 CPU 权重放置。使用同一个模块，其中权重 A 占 6 GiB，计算所需的激活、输出和工作区合计可放入 4 GiB。先在显存充足时取得对照输出，再将该模块进入前实际还能分配的显存控制在 4 GiB。

| 验收对象 | 预期行为与判据 |
| --- | --- |
| <a id="budget-copy-oom"></a>LOAD-26　`copy` 副本分配失败 | 进入模块时申请 A 的显存副本。分配器最终报告 OOM 时，本次前向返回显存不足错误，当前模块不能继续计算。核对 CPU 原件与其他常驻权重的位置和内容。若卸载器换出其他权重、把 A 拆小重试或改走 UVA，则判失败。显存充足的对照须能复制并算出正确结果。[vLLM 按模块复制，uva.py:137](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/uva.py#L137) |
| <a id="budget-uva-capacity"></a>LOAD-27　UVA 直读 | 映射成功且算子启动资源充足时，GPU 通过映射地址读取 A，每个线程块只访问本次计算所需的数据。核对计算结果，并从地址和分配记录确认没有为 A 创建 6 GiB 的显存副本。将显存进一步限制到工作区分配失败时，须报告显存 OOM。若 CUDA 因单个线程块所需资源超出设备上限而拒绝内核启动，则报告对应的启动错误。显式 UVA 的初始化失败规则见 [LOAD-21](#budget-uva)。[vLLM 权重映射，uva.py:128](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/uva.py#L128) |

<a id="paged-gpu-replacement"></a>

### LOAD-30｜专家分页在 GPU 槽位已满时原址换入

单卡专家分页在初始化时为每个分页层分配 [K 个 GPU 专家槽](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity)。推理时保留本轮路由命中的驻留专家。需要换入专家且槽位已满时，从本轮不用的驻留专家中选最近最少使用者（LRU），等此前读取完成后，把缺失专家的权重从 CPU 直接复制到该槽。复制完成后，专家算子通过更新后的专家编号与槽号映射读取新权重。一个批次命中的不同专家数超过 K 时，每轮最多计算 K 个专家，最后合并同一批次的结果。[SGLang 槽位选择与分轮，residency.py:24](https://github.com/sgl-project/sglang/blob/4472e27a4b2a0d16ac3ac20de92a216a75078258/python/sglang/srt/layers/moe/paged_experts/residency.py#L24) · [原址换入，store.py:137](https://github.com/sgl-project/sglang/blob/4472e27a4b2a0d16ac3ac20de92a216a75078258/python/sglang/srt/layers/moe/paged_experts/store.py#L137)

**验收用例。** 开启 `--enable-cpu-weight-offload --enable-paged-experts --paged-experts-num-resident 2`。CPU 持有 A、B、C、D，权重内容各不相同。GPU 初始化后槽 0 放 A、槽 1 放 B。为激活、输出和工作区留足显存，剩余空间不足以再分配一份完整专家权重。

| 路由输入 | 核对结果 |
| --- | --- |
| 本轮需要 B、C | 仅把 C 写入槽 0，B 留在槽 1。核对两个设备地址、槽内权重、路由映射和实际输出。申请第三个专家副本或仅因槽满而报 OOM 均判失败。 |
| 从初始 A、B 开始，`top_k=1`，连续三步依次选 B、A、D | 换入 D 时，A、B 都可替换，B 更久未用。D 覆盖槽 1，A 保留在槽 0。 |
| 同一批次需要 A、B、C 三个不同专家 | 复用两个槽分轮完成，逐请求输出与专家全部驻留的对照结果一致或通过项目准确性判据。 |

初始化时无法分配所需专家槽按 [LOAD-23](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) 报错。运行时激活、输出或工作区的显存分配失败，按实际失败原因报告。
