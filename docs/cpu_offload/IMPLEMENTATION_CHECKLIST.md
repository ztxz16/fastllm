# CPU 权重卸载功能清单

本清单记录 FastLLM 在 CPU 和 GPU 之间放置模型权重的功能需求与验收条件。各项的实现、验证和验收状态统一见[项目待办主表](../../project/TODO.md#load-01)。

| 部分 | 范围 |
| --- | --- |
| [第一部分：初始化时的权重放置与测试用例](INITIALIZATION_AND_TEST_CASES.md) | 已整理命令行、预算与筛选、分组选层、各 rank 的权重归属、单卡专家分页与重启恢复，以及 [PD 两端独立配置与启动校验](INITIALIZATION_AND_TEST_CASES.md#pd-offload) |
| [第二部分：推理时使用 CPU 常驻权重](#runtime) | 读取方式包括预取、UVA 直读和按需复制，覆盖单卡、多卡并行和 PD 分离部署 |

## 当前代码覆盖范围

普通卸载默认按需 `copy`，显式选择 `uva` 时必须成功建立映射。分组模式使用异步预取。分页模式只在单卡上缓存路由专家，固定 GPU 槽位可原址替换。三种模式共用总开关，每个模型实例独立持有配置、预算和缓存。

| 模块 | 实现语言及职责 | 接入范围 |
| --- | --- | --- |
| 启动参数 | Python 解析显式选项、校验依赖和拓扑，并给本服务的 worker 传配置 | 模型工厂、CLI、独立 P/D 服务 |
| 初始化放置 | C++ 在各 rank 生成最终参数清单，按完整张量选择 CPU/GPU，再并行读取 safetensors | 进程后端的未量化 Qwen3 和 Qwen2 MoE，源 F16/BF16/F32 转 FP16。TP 取本地分片，DP 副本独立装载，EP 取本地专家 |
| 普通及分组前向 | C++ 管理锁页内存、GPU 临时副本和固定槽。CUDA Runtime 的流与事件保护写入、读取及复用。原 CUDA 算子消费执行地址 | 上述进程后端的 Eager 路径，以及单卡稠密 Qwen3 的线程 Eager 前向。线程路径在 HF 参数整理后、warmup 前安装，并按同一批次管理副本 |
| 专家分页 | C++ 管理完整专家行、主机容量估算、文件发布及两级 LRU。CUDA C++ 根据实际路由分轮执行专家 | 单卡 Qwen2 MoE。CPU 缓存部分专家时优先装 GPU 缺失的专家。当前接入的模型使用打分路由，前置哈希路由模型尚待接入 |
| 验证 | Python 通过正式解析器、原生加载检查器及 Eager 会话，核对权重原始字节、实际搬运事件和逐请求基线 | 参数、rank 放置与读取并发、分组、专家换入、磁盘冷启动、重启及过期缓存。显存压力、真实合批、并行及 PD 均待服务器实测 |

进程 worker 需要 Linux CUDA 和构建选项 `BUILD_PROCESS_TP`。单卡稠密 Qwen3 可显式选择 `--tp-backend thread`，或在默认后端指定 `--max_batch` 大于 1 走线程合批。两个后端在各自整理好的推理参数名上应用筛选。选中的模块可以包含融合后的 QKV 或 Gate/Up 权重。只有卸载层或专家实际运行时才产生计算路径证据。

服务器用例覆盖 [命令行](../../test/distributed/run_weight_offload_cli.py)、[初始化放置](../../test/distributed/run_weight_offload_placement.py)、[单卡、TP、EP 的 Eager 推理](../../test/distributed/run_weight_offload.py)、[DP 和 DP×TP 的独立副本](../../test/distributed/run_weight_offload_dp.py)、[P/D 启动配置隔离](../../test/distributed/run_weight_offload_pd.py) 和 [单卡批内权重复用](../../test/distributed/run_weight_offload_batch.py)。进程后端用例的 `--build` 指向服务器已编译的原生程序。批内复用用例的 `--model` 指向本地稠密 Qwen3 checkpoint，并使用已构建的线程推理库。打开 `FASTLLM_WEIGHT_OFFLOAD_TRACE=1` 可记录每个 rank 的参数、地址和字节数，以及分页的路由、补读和换入。各项验收状态见[项目主表](../../project/TODO.md#load-01)。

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
| [LOAD-31](#paged-gpu-hit) | 无磁盘层，GPU 命中免搬运 | 路由命中的驻留专家直接参与计算 |
| [LOAD-32](#paged-waves) | 无磁盘层，命中专家数超过 GPU 槽数 | 分轮执行并合并每个请求的输出 |
| [LOAD-33](#paged-host-hit) | 有磁盘层，CPU 命中免读盘 | 只从 CPU 将缺失专家换入 GPU |
| [LOAD-34](#paged-host-replace) | 有磁盘层，GPU、CPU 双未命中 | 从磁盘按需补读，CPU 缓存满时按 LRU 原址替换 |
| [LOAD-35](#batch-weight-reuse) | 普通 copy 与分组预取在批内共用 GPU 权重副本 | 单卡 Eager，同一 Decode 批次或同一 Prefill 块中的 token 共用一份稠密层权重 |
| [LOAD-36](#weight-transfer-speed) | 讨论如何加速 CPU 权重读取与 GPU 权重卸载 | 分别评估 Prefill 和 Decode 等待权重就绪、释放或复用显存的时间 |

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

### 推理用例的共同判据

本轮只测 **Eager**。成功用例以相同模型、相同并行配置下的全显存 Eager 输出为基线。两组统一输入 Token、输出长度、EOS 与采样配置、KV 类型和前缀缓存状态。测试组开启 `--enable-cpu-weight-offload`，沿用第一部分已核对的各 rank 权重清单。

每个请求按 `exact` → `top5` → `top5_near_tie` 逐级比较。任一级通过即记该请求准确性 `PASS`，记录通过等级，后续等级记 `SKIP`；先前未通过的等级保留 `WARNING`。三级均未通过才判该请求准确性 `FAIL`。成功用例还须取得预期的复制、直读或换入证据，所有请求通过且路径相符才判整项通过。[项目准确性规则，AGENTS.md:179](../../AGENTS.md#L179)

**普通 copy 与分组预取的并行覆盖。** 两种模式分别跑下表五种配置。显存充足时，copy 核对进入模块后的复制，分组预取核对按步长提前搬运和槽位复用。各 rank 上按本地权重大小计量；预期清单为空的 rank 应记录零搬运。

| 配置 | 如何验证成功路径 |
| --- | --- |
| 单卡 | 核对目标模块或预取层、实际复制的权重内容及输出。 |
| TP=4 | 各 rank 复制各自的 TP 分片；用内容可区分的分片核对归属，按完整请求比较输出。 |
| DP=4 | 让每个独立副本至少实际服务一个请求，按请求与副本对应关系核对搬运和输出。 |
| Attention DP=4、EP=4 | 测专家权重时，使用路由覆盖各 EP rank 本地专家的输入，按层号、专家号、所属 rank 核对搬运。 |
| DP=2、TP=2 | 两个 DP 副本各处理请求；每个副本内 TP rank 0 复制 W0、TP rank 1 复制 W1。收齐四个 rank 的证据。 |

**OOM 用例沿用这五种配置。** 多卡时只限制一个确实需要分配显存的 rank，其他 rank 保持充足。copy 应在目标模块分配权重副本时报告 OOM，使依赖该 rank 的请求失败；分组预取应在目标 rank 初始化建池时报告 OOM，使该实例启动失败。记录失败 rank、模块或槽位和失败阶段；同一通信组不得挂死。普通 DP 定向检查目标副本，DP×TP 检查目标副本内的 TP 组。只有超时、其他阶段 OOM 或没有目标 rank 的证据，均判用例失败。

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

**验收用例。** 以单卡 8 层为例，设置 `--enable-cpu-weight-offload --offload-group-size 4 --offload-num-in-group 1`。第 3、7 层各有一个待预取的 3 GiB 连续权重，两者层内同名、布局相同、内容不同。为激活、KV 和工作区留足空间后，可供预取池分配的显存为 4 GiB。并行用例在目标 rank 构造相同的本地容量边界。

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

显存充足时，设置 `--enable-cpu-weight-offload --cpu-offload-gb 20 --offload-backend copy`，令第 7 层的权重 A 被选中卸载。记录该层调用、A 的复制和算子实际读取的位置，确认复制在进入该层时发起，算子从显存读取与 CPU 原件一致的 A，再逐请求比较全显存 Eager 基线。20 GiB 是常驻预算，每次复制量由当前模块实际需要的已卸载权重决定。

<a id="batch-weight-reuse"></a>

### LOAD-35｜同一批 token 共用一份 GPU 权重副本

普通 `copy` 在进入模块时复制权重，分组预取在该层计算前提前复制。两种方式都应让同一批次中使用该稠密层的所有 token 共用这份副本，直到本批最后一次读取完成。

**单卡 Eager 对照。** 两种模式分别从正式入口运行，选定同一个 1 GiB 的 CPU 常驻权重 W。构造每次独立前向都需要重新搬入 W 的条件，例如分组预取用步长 1，让另一层的同布局权重复用同一槽。各组分别按推理用例的共同判据逐请求对照全显存 Eager 输出。

| 场景 | 实际执行方式 | 供这些前向使用的 W 从 CPU 复制到 GPU 的总量 |
| --- | --- | --- |
| Decode，同一组 8 个请求，每个请求执行一步 | 合成 1 个批次 / 分开执行 8 次 | 1 GiB / 8 GiB |
| Prefill，同一段 1024 个输入 token | 1 个块 / 4 个各含 256 个 token 的块 | 1 GiB / 4 GiB |

记录实际层调用、请求或块的归属、W 的复制字节数及 GPU 副本的读取。预取按消费 W 的前向归账，包含提前为本批发起的复制，为下一批准备的复制归入下一批。默认批量前向有逐请求调用模型的路径，因此还须核对 8 个请求实际共用一份 W。若调度日志显示 `batch=8`，实际却逐请求各搬一份，则合批用例失败。[basellm.cpp:1238](../../src/models/basellm.cpp#L1238) · [basellm.cpp:1249](../../src/models/basellm.cpp#L1249)

### 普通卸载在显存不足时的行为

以下两项对齐 vLLM 的推理行为。测试从正式入口运行，确认选定后端和 CPU 权重放置。使用同一个模块，其中权重 A 占 6 GiB，计算所需的激活、输出和工作区合计可放入 4 GiB。先在显存充足时取得对照输出，再将该模块进入前实际还能分配的显存控制在 4 GiB。

| 验收对象 | 预期行为与判据 |
| --- | --- |
| <a id="budget-copy-oom"></a>LOAD-26　`copy` 副本分配失败 | 进入模块时申请 A 的显存副本。分配器最终报告 OOM 时，本次前向返回显存不足错误，当前模块不能继续计算。核对 CPU 原件与其他常驻权重的位置和内容。若卸载器换出其他权重、把 A 拆小重试或改走 UVA，则判失败。显存充足的对照须能复制并算出正确结果。[vLLM 按模块复制，uva.py:137](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/uva.py#L137) |
| <a id="budget-uva-capacity"></a>LOAD-27　UVA 直读 | 映射成功且计算资源充足时，GPU 通过映射地址读取 A。由地址和分配记录确认未创建 6 GiB 权重副本，并逐请求比较全显存 Eager 基线。另一条 UVA 用例验证显式启用失败时按 [LOAD-21](#budget-uva) 报错退出。工作区 OOM 和内核启动资源超限分别按实际原因报告，属于通用推理错误。[vLLM 权重映射，uva.py:128](https://github.com/vllm-project/vllm/blob/c6a0f5563f33f071335ab1956f5b27dbfa4b9102/vllm/model_executor/offloader/uva.py#L128) |

<a id="paged-gpu-replacement"></a>

### 单卡专家分页的五个推理用例

单卡专家分页在初始化时为每个分页层分配 [K 个 GPU 专家槽](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity)。推理时保留本轮路由命中的驻留专家。需要换入专家且槽位已满时，从本轮不用的驻留专家中选最近最少使用者（LRU），等此前读取完成后，把缺失专家的权重从 CPU 直接复制到该槽。复制完成后，专家算子通过更新后的专家编号与槽号映射读取新权重。一个批次命中的不同专家数超过 K 时，每轮最多计算 K 个专家，最后合并同一批次的结果。[SGLang 槽位选择与分轮，residency.py:24](https://github.com/sgl-project/sglang/blob/4472e27a4b2a0d16ac3ac20de92a216a75078258/python/sglang/srt/layers/moe/paged_experts/residency.py#L24) · [原址换入，store.py:137](https://github.com/sgl-project/sglang/blob/4472e27a4b2a0d16ac3ac20de92a216a75078258/python/sglang/srt/layers/moe/paged_experts/store.py#L137)

开启 `--enable-cpu-weight-offload --enable-paged-experts --paged-experts-num-resident 2`。下列用例均通过正式 Eager 入口构造可复现的路由。各专家的权重内容可区分，每个用例分别确认开始时的缓存状态。按**层号、专家号和目标推理步骤**记录磁盘补读和 CPU → GPU 搬运，初始化及预热的搬运单独记录。五个用例均按共同判据对比全显存输出。

**无磁盘层。** CPU 保存 A、B、C、D，GPU 初始槽 0、1 分别装 A、B。为激活、输出和工作区留足显存，剩余空间不足以再放一个完整专家。

| 用例 | 路由与判据 |
| --- | --- |
| <a id="paged-gpu-hit"></a>1. GPU 命中（LOAD-31） | 本轮只选 B。专家算子从槽 1 读取 B，B 的 CPU → GPU 搬运次数为 0。 |
| 2. GPU 满槽换入（LOAD-30） | 本轮选 B、C。B 留在槽 1，只把 C 写入槽 0。核对槽地址、内容和路由映射。申请第三个专家副本或仅因槽满而报 OOM 均判失败。检验 LRU 时，从 A、B 起以 `top_k=1` 依次选 B、A、D；换入 D 时两个旧专家均可替换，应覆盖更久未用的 B。 |
| <a id="paged-waves"></a>3. 命中数超过槽数（LOAD-32） | 同一批次实际选中 A、B、C。核对每轮至多使用两个槽，每个被路由的 Token 与专家组合恰好计算一次，合并后逐请求比较输出。 |

**有磁盘层。** 额外开启 `--paged-experts-enable-disk`，用 `--paged-experts-host-memory-gb` 将测试层的 CPU 缓存限制到两个专家。磁盘保存 A～F 六个专家。这样即使 GPU、CPU 各缓存两个，仍能构造双未命中。

| 用例 | 初始状态、路由与判据 |
| --- | --- |
| <a id="paged-host-hit"></a>4. CPU 命中免读盘（LOAD-33） | GPU 缺 C，CPU 有 C。本轮选 C，核对 C 从现有 CPU 槽复制到 GPU，C 的专家磁盘补读次数为 0。 |
| <a id="paged-host-replace"></a>5. 双未命中且 CPU 缓存已满（LOAD-34） | 目标步骤开始时 GPU、CPU 均缺 E，CPU 两槽为 C、D。用先前的访问顺序确认 C 可替换且比 D 更久未用。本轮只选 E，应从磁盘把 E 读入 C 的原槽，保留 D，再从该槽把 E 复制到 GPU。核对两级槽内内容与搬运顺序。紧接着再次选仍驻留的 E，其磁盘补读和 CPU → GPU 搬运次数都应为 0。 |

初始化时无法分配所需专家槽按 [LOAD-23](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) 报错。运行时激活、输出或工作区的显存分配失败，按实际失败原因报告。

<a id="weight-transfer-speed"></a>

## LOAD-36｜讨论如何加速 CPU 权重读取与 GPU 权重卸载

**讨论目标**　找出推理过程中哪些权重搬运让 GPU 等待，确定哪些传输可以省掉、哪些可以和计算重叠，以及需要付出多少额外显存。

- **从 CPU 读取权重**　稠密层能否通过调整预取步长、合并小块复制或批内复用减少等待？小批量 MoE Decode 每步只用少数专家时，UVA 直读、按需换入和提前预取各在什么条件下更快？预测错误会多搬多少数据？
- **从 GPU 卸载权重**　CPU 或磁盘已有相同权重时，GPU 最后一次读取完成后即可释放副本或复用槽位，省去回传。哪些场景确实需要把权重从 GPU 写回 CPU？若必须回传，能否用锁页内存和异步分块复制，让回传与后续计算重叠？何时可以安全复用原显存？

**比较方法**　固定模型、硬件、卸载权重集合、输入和并发，分别测长 Prefill 与小批量 Decode。结合执行时间线核对双向传输量、计算等待时间和峰值显存，再比较首 token 延迟、每个输出 token 的耗时和吞吐量。UVA 直读产生的跨设备流量单独统计，不能用显式复制次数代替。
