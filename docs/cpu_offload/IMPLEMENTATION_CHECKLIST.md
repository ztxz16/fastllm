# CPU 权重卸载功能清单

本清单记录 FastLLM 在 CPU 和 GPU 之间放置模型权重的功能需求与验收条件。各项的实现、验证和验收状态统一见[项目待办主表](../../project/TODO.md#load-01)。

| 部分 | 范围 |
| --- | --- |
| [第一部分：初始化时的权重放置与测试用例](INITIALIZATION_AND_TEST_CASES.md) | 已整理命令行、预算与筛选、分组选层、各 rank 的权重归属、单卡专家分页与重启恢复，以及 [PD 两端独立配置与启动校验](INITIALIZATION_AND_TEST_CASES.md#pd-offload) |
| [第二部分：推理时使用 CPU 常驻权重](#runtime) | 通用读取方式包括预取和 UVA 直读，覆盖单卡、多卡并行和 PD 分离部署 |

| 编号 | 功能 | 适用场景 |
| --- | --- | --- |
| [LOAD-01](#load-01) | 初始化时多线程读取 safetensors 权重分片 | 单卡启动，部分参数常驻 CPU，其余常驻 GPU |
| [LOAD-02](#load-02) | CPU 权重卸载总开关 | 启动时选择是否启用权重常驻 CPU 的策略 |
| [LOAD-03](#load-03) | 按 vLLM 规则分组选层 | 初始化时，每组选择末尾指定位置上的层 |
| [LOAD-20](#group-prefetch) | 分组卸载默认使用预取，步长对齐 vLLM | 推理时按实际卸载层的顺序提前准备 GPU 权重 |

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

**已确认的首期需求**　FastLLM 在推理时提供两种读取 CPU 常驻权重的方式。预取将即将用到的权重提前复制到显存，供 GPU 计算时读取。UVA 直读由 GPU 在计算时直接访问映射到其地址空间的主机内存。该需求适用于单卡、多卡并行（TP、DP、Attention DP/EP）以及 PD 分离部署。

以第一部分记录的各 rank 权重位置和内容为基线，后续讨论两种读取方式的硬件条件、显式选择方式和推理验证。

<a id="group-prefetch"></a>

### LOAD-20｜分组卸载的默认读取方式与预取步长

开启总开关 `--enable-cpu-weight-offload` 并启用分组卸载后，默认使用预取。可选参数 `--offload-prefetch-step S` 控制沿**实际卸载层序列**提前多少步准备权重，默认值为 1。分组预取启用时，S 必须为正整数。CPU 常驻哪些层仍由分组参数决定。[vLLM 步长默认值，offload.py:66](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/config/offload.py#L66) · [启用时的校验，offload.py:107](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/config/offload.py#L107)

例如，12 层模型设置 `--offload-group-size 4 --offload-num-in-group 1`，卸载层依次为 3、7、11。验收时比较省略步长、显式设为 1 和设为 2 三种配置：前两者都先准备第 3 层，第 3 层计算完后发起第 7 层的预取；步长为 2 时先准备第 3、7 层，第 3 层计算完后发起第 11 层的预取。三种配置的 CPU 常驻权重清单相同。步长为 0 或负数时，分组预取配置应在加载权重前报错。[vLLM 首批预取，prefetch.py:390](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/model_executor/offloader/prefetch.py#L390) · [后续预取，prefetch.py:248](https://github.com/vllm-project/vllm/blob/81444e56e051fa540c533d01841c09a9f826c3c0/vllm/model_executor/offloader/prefetch.py#L248)
