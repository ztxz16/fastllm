# 第一部分　初始化时的权重放置与测试用例

2026-12-11 讨论记录。本部分回答一个问题：**模型初始化结束时，每个 rank 的 CPU 内存里应该有哪些权重？** 下列用例是预期行为，运行与验收状态见[项目待办主表](../../project/TODO.md#load-01)。推理时怎样使用这些权重，见[第二部分讨论入口](IMPLEMENTATION_CHECKLIST.md#runtime)。

## 命令行校验

| 模式 | 参数 | 含义 |
| --- | --- | --- |
| 总开关 | `--enable-cpu-weight-offload` | 默认关闭。省略全部卸载选项时沿用原加载方式 |
| 普通卸载 | `--cpu-offload-gb G`，可选 `--cpu-offload-params`，可显式指定 `--offload-backend uva` 或 `--offload-backend copy` | 每张 GPU 的预算为 G GiB。名称筛选限定候选权重。省略读取后端时采用按需 copy。显式选 UVA 时启用失败须报错退出，选 copy 时在调用模块时复制所需权重。[UVA 启动规则](IMPLEMENTATION_CHECKLIST.md#budget-uva) · [按需复制](IMPLEMENTATION_CHECKLIST.md#budget-copy) |
| 分组卸载 | `--offload-group-size N`、`--offload-num-in-group M`、可选的 `--offload-prefetch-step S` | N、M 决定选层，默认分别为 0、1。启用分组后默认预取，S 默认为 1，按实际卸载层计步。[预取步长与示例](IMPLEMENTATION_CHECKLIST.md#group-prefetch) |
| 专家分页 | `--enable-paged-experts`，可选 `--paged-experts-host-memory-gb G`、`--paged-experts-num-resident` 和 `--paged-experts-enable-disk` | 单卡 MoE 的路由专家分页。三个可选参数都依赖总开关和分页开关。磁盘层开启或关闭时均可指定 [CPU 总预算](#paged-host-budget)。[GPU 槽位数](#paged-gpu-capacity) |

- **缺少总开关**：显式传入任何卸载选项都应报错，包括手写 `--cpu-offload-gb 0`。解析器自动给出的默认值不算显式传参。
- **模式互斥**：开了总开关，普通＋分组、普通＋分页、分组＋分页以及三类混用都应报错。只混入辅助参数也算冲突，例如分页开关加 `--cpu-offload-params experts`。
- **非法配置的预期结果**：在读取权重前以非零状态退出，并指出缺少的开关、冲突项或非法值。以下正向用例都显式开启总开关。

## 单卡普通卸载与分组选层

初始化时按模型参数遍历顺序确定目标设备，再从 checkpoint 填入对应参数。多个加载线程可以并发读取不同的 safetensors 分片。常驻预算只计入选中的权重；读取文件用的临时缓冲和操作系统页缓存单独看。[多线程读取的验收条件](IMPLEMENTATION_CHECKLIST.md#load-01)

<a id="budget"></a>

**普通卸载（LOAD-04）**　在放入下一个符合条件的完整张量前检查累计字节。累计量达到或首次超过预算即停止卸载，其余权重继续加载到 GPU。测试记录候选顺序、实际参数名、各张量大小及逐步累计值。

| 用例 | 输入（GiB） | 预期的 CPU 常驻权重 |
| --- | --- | --- |
| 恰好达到预算 | 预算 20，依次为 8、12、4 | 放 8、12 后停在 20。提前停或继续放 4 均判失败 |
| 最后一个完整张量跨过预算 | 预算 20，依次为 8、8、6、4 | 放前三个后停在 22。停在 16 或再放 4 均判失败 |
| 预算大于全部可卸载权重 | 预算 40，全部候选共 24，主机内存充足 | 全部 24 GiB 放入 CPU，正常启动 |

<a id="filter"></a>

**按名称筛选（LOAD-05）**　先按点分隔的完整参数名片段筛选，再对候选张量执行上述预算规则。例如 `experts` 能匹配 `mlp.experts.0.gate_proj.weight`，不能匹配 `mlp.shared_expert.gate_proj.weight`。

| 用例 | 预期 |
| --- | --- |
| 指定的名字在全模型中没有匹配权重 | 启动报错，指出该名字 |
| 匹配权重充足 | 实际清单应覆盖按遍历顺序和预算选出的匹配项。漏放、混入非匹配项或达到预算后继续放均判失败 |
| 预算 20，匹配的两个专家权重各 6，另有 Attention 权重 8 | CPU 放完两个专家权重后停在 12，正常启动。不能拿 Attention 补足 20 |

**分组卸载（LOAD-03）**　各层从 0 编号，启用分组时要求 `1 ≤ M ≤ N`。层号 `i` 满足 `i % N >= N - M` 时选中，默认卸载该层的全部已注册参数。检查实际参数的层号与内容。[分组选层规则与验收示例](IMPLEMENTATION_CHECKLIST.md#load-03)

| 用例 | 预期 |
| --- | --- |
| 6 层，N=4、M=1 | 只选第 3 层。选第 2 层、多选第 5 层或漏掉第 3 层均判失败 |
| 6 层，N=4、M=2 | 只选第 2、3 层 |
| N=4、M=4 或 M=5 | M=4 合法，组内各层都选。M=5 非法，启动报错 |

## 多卡用例与共同判定

下表的 TP、普通 DP 和 Attention DP/EP 分别跑三类合法配置：只设预算、预算加参数筛选、分组选层。测试独立生成各 rank 的预期清单，并给不同层、专家和分片设置可区分的测试内容。**必须取得所有 rank 的实际结果**，逐项核对参数名、层号、分片或专家编号、最终存储位置和内容。任一 rank 错误或缺失，整项不能通过。

| 场景 | 每个 rank 的预期 |
| --- | --- |
| <a id="tp"></a>TP=4（LOAD-06） | 只按本地分片实际大小累计预算。筛选及选层后，记录的分片和加载的内容都要归属本 rank。A1 与 A2 即使同形、同大小，装反也判失败 |
| <a id="dp"></a>普通 DP=4、TP=1（LOAD-07） | 四个独立副本各自加载，每个副本都对照单卡预期。四个副本选错同一层仍判失败 |
| <a id="attention-ep"></a>Attention DP=4、EP=4（LOAD-08） | 核对复制的 Attention、路由网络及模型具有的共享专家，再核对本 rank 的路由专家。例如每层 12 个专家时，按 ID 取模分给四个 rank，各自持有 0/4/8、1/5/9、2/6/10、3/7/11 |

EP 单独验证 `--cpu-offload-params experts.0`。只有持有 E0 的 rank 卸载匹配权重，其余 rank 卸载 0 字节并正常启动。全模型都找不到指定名字时才报错。

**分组样例**　6 层，N=4、M=1，只有第 3 层被选中。仅计这一层的 8 GiB Attention 和 12 个各 6 GiB 的路由专家，假定 TP 均分，四张卡都在同一主机。

| 配置 | 每个 rank 在 CPU 放什么 | 每 rank / 主机合计 |
| --- | --- | --- |
| TP=4 | 1/4 Attention 和每个专家的 1/4 | 20 / 80 GiB |
| 普通 DP=4 | 完整 Attention 和全部 12 个专家 | 80 / 320 GiB |
| Attention DP=4、EP=4 | 完整 Attention 和本 rank 的 3 个完整专家 | 26 / 104 GiB |
| 普通 DP=2 × TP=2 | 每个副本内各持 1/2 Attention 和每个专家的 1/2 | 40 / 160 GiB |

## 单卡专家分页与磁盘缓存

测试模型用两层 MoE，每层 E0～E3 的内容可区分；按“层号＋专家号”逐个核对。以下“放得下”指各层专家可用的主机内存，测试通过控制模型和可用内存构造边界。

| 验收对象 | 场景与预期 |
| --- | --- |
| <a id="paged-cpu"></a>CPU 专家存储（LOAD-09） | 关闭磁盘，CPU 恰能容纳全部 8 个专家时启动成功，已在 GPU 有副本的专家也保留在 CPU。CPU 少一个专家的容量时启动失败。分页表里只能有路由专家，混入 Attention、普通 MLP 或共享专家即判失败 |
| <a id="paged-single-gpu"></a>单卡限制（LOAD-10） | 分别设置 TP、普通 DP、EP、PP 大于 1，并覆盖多卡 Attention DP/EP，均应在读取权重前报错。开启磁盘层同样适用。恢复合法单卡配置后能正常启动 |
| <a id="paged-disk"></a>磁盘专家存储（LOAD-11） | 开启磁盘层且磁盘空间充足。主机内存不足以保存全部分页专家但能容纳所需缓存时，磁盘保存完整专家，CPU 缓存一部分，启动成功。主机内存充足时，CPU 和磁盘均有完整专家 |
| <a id="cache-restart"></a>重启复用有效缓存（LOAD-12） | 退出后保留缓存，从原路径重启同一模型。验证实际命中已有缓存，逐项核对恢复到 CPU 的权重与首次一致。只比较启动耗时不足以判通过 |
| <a id="cache-stale"></a>旧缓存失效（LOAD-13） | 保留缓存，替换同路径测试模型中专家 E2 的源权重。重新启动后实际装入的 E2 必须是新值；只打印“已重建”而仍加载旧值，判失败 |

<a id="paged-gpu-capacity"></a>

**GPU 专家槽位数（LOAD-23）**　`--paged-experts-num-resident` 控制每个分页 MoE 层在 GPU 上驻留的路由专家数，取值与 SGLang 对齐。

| 取值 | 初始化行为 |
| --- | --- |
| 省略或传 `auto`（默认） | 以路由的 `top_k` 为最小工作集，先安排 KV Cache 容量，再用剩余显存增加各层的专家槽位，直至该层专家全部驻留或达到容量上限。 |
| 正整数 K | K 必须至少为该层的 `top_k`。每层先按 `min(K, 该层路由专家总数)` 固定 GPU 槽位数，再用剩余显存安排 KV Cache。专家槽位或所需 KV 分配失败时启动报错。 |

实际使用磁盘分层的层还受 CPU 专家缓存行数限制。手动指定的有效槽位数超过磁盘层容量时启动报错。[SGLang 容量规则](https://docs.sglang.io/docs/advanced_features/paged_experts#choosing-k) · [按层确定有效 K，method.py:475](https://github.com/sgl-project/sglang/blob/dd93fc66f723949afb5fb2c8b06446f200a14568/python/sglang/srt/layers/moe/paged_experts/method.py#L475) · [磁盘层容量校验，disk_tier.py:209](https://github.com/sgl-project/sglang/blob/dd93fc66f723949afb5fb2c8b06446f200a14568/python/sglang/srt/layers/moe/paged_experts/disk_tier.py#L209)

`auto` 模式复用 FastLLM 的两个现有参数。显式设置 `--tokens T` 时，按 T 个 token 折算总 KV 页数。未指定总量时，默认按一个请求的上下文长度规划 KV；服务端可用 `--max-context-length L`（别名 `--max_context_length`）限制单请求输入和输出合计长度，缺省参考模型上下文。两个参数同时指定时，T 管共享池，L 管单请求。[上下文参数，util.py:585](../../tools/fastllm_pytools/util.py#L585) · [总 token 参数，util.py:535](../../tools/fastllm_pytools/util.py#L535) · [页数换算，basellm.cpp:5249](../../src/models/basellm.cpp#L5249)

**验收示例**　每层有 4 个专家、`top_k=2`。比较省略参数与显式 `auto` 在相同预算下的结果，并覆盖每层能放 2 个和 4 个专家的显存边界。在足够放下全部专家时，手动设 2 仍只建两个槽，设 4 或 5 均驻留全部四个。设 1 低于 `top_k`，应报错；0、负数和非 `auto` 的非整数值也应报错。逐层核对实际槽位数。

<a id="paged-gpu-initial-experts"></a>

**GPU 初始专家（LOAD-24）**　K 确定后，每层按逻辑专家编号装入 `0..K-1`。例如 A、B、C、D 对应编号 0～3，K=2 时槽位 0、1 分别装 A、B，K=4 时四个专家全部驻留 GPU。验收时打乱 checkpoint 中的专家存放顺序，在首次路由前逐层核对槽位、专家编号与权重内容。[SGLang 初始填槽，method.py:335](https://github.com/sgl-project/sglang/blob/dd93fc66f723949afb5fb2c8b06446f200a14568/python/sglang/srt/layers/moe/paged_experts/method.py#L335)

<a id="paged-host-budget"></a>

**CPU 专家缓存总预算（LOAD-25）**　`--paged-experts-host-memory-gb G` 为单卡实例的所有分页层合计设置 G GiB 的 CPU 锁页内存上限，用于存放路由专家权重。初始化时先确定总预算，再按层计算能容纳的完整专家数。[SGLang 参数说明](https://docs.sglang.io/docs/advanced_features/paged_experts#related-parameters)

| CPU 预算 | 关闭磁盘层 | 开启磁盘层 |
| --- | --- | --- |
| 显式设置 G | 全部分页专家必须能在预算内实际驻留 CPU，否则启动失败 | 预算充足时 CPU 保存全部专家。预算不足时，磁盘保留完整专家，CPU 按层分配缓存 |
| 省略 | 尝试把全部分页专家放入 CPU，内存分配失败则启动失败 | 启动时按主机可用内存与容器剩余额度的较小值估算一次。能容纳全部专家就全部驻留；只有需要磁盘分层时，才从可用量中预留 10 GiB，再分配 CPU 专家缓存。无法取得自动估算所需的内存信息时，启动报错并提示显式设置 G |

普通层均分预算，分母取模型隐藏层总数。每个 MoE 层的 CPU 槽位数为 `min(该层路由专家总数, floor(该层预算字节 / 单个专家实际存储字节))`，稠密层不分配专家槽位。模型含前置 token ID 哈希路由层时，若这些层全部专家合计不超过总预算的一半，则先为其保留完整专家，其余隐藏层均分余额。对实际使用磁盘分层的层，CPU 槽位数必须能覆盖该层固定的 GPU 槽位数。[自动预算，disk_tier.py:84](https://github.com/sgl-project/sglang/blob/dd93fc66f723949afb5fb2c8b06446f200a14568/python/sglang/srt/layers/moe/paged_experts/disk_tier.py#L84) · [分层预算，disk_tier.py:171](https://github.com/sgl-project/sglang/blob/dd93fc66f723949afb5fb2c8b06446f200a14568/python/sglang/srt/layers/moe/paged_experts/disk_tier.py#L171)

**验收示例**　单卡，4 个相同的普通 MoE 层，每层 4 个路由专家，每个占 1 GiB，每层 GPU 固定 2 个槽位。显式预算用例保证主机实际可用内存充足，核对各层实际驻留数和总字节数。

| CPU 总预算 | 开启磁盘层 | 关闭磁盘层 |
| --- | --- | --- |
| 16 GiB | 每层 4 个，CPU 合计 16 GiB | 同左，启动成功 |
| 8 GiB | 每层 2 个，CPU 合计 8 GiB，磁盘每层保留 4 个 | 启动失败，完整专家需要 16 GiB |
| 10 GiB | 每层预算 2.5 GiB，只放 2 个完整专家，CPU 合计 8 GiB | 启动失败 |
| 4 GiB | 每层 CPU 只够 1 个，少于固定的 2 个 GPU 槽位，启动失败 | 启动失败 |

自动估算用例省略 G 并开启磁盘层，固定路由 `top_k=1`，保持宿主机内存充足。按估算时刻的容器可用量测试：16 GiB 时每层应放 4 个。14 GiB 时预留 10 GiB 后每层只够 1 个，固定 2 个 GPU 槽位应拒绝启动，改为 1 个应成功。每次均核对实际采用的预算。

**与推理用例的衔接**　启用磁盘层且 CPU 只能缓存部分专家时，先从 GPU 初始驻留范围之后的专家开始，按编号循环填充 CPU 槽。推理时 GPU 槽满会原址换入。启用磁盘层后，CPU 命中则免读盘；GPU、CPU 双未命中时从磁盘读入 CPU 再复制到 GPU。CPU 缓存有空位时优先使用空位，满时在可替换的槽中按 LRU 选择。[GPU 槽位用例](IMPLEMENTATION_CHECKLIST.md#paged-gpu-replacement) · [CPU 命中](IMPLEMENTATION_CHECKLIST.md#paged-host-hit) · [CPU 满槽换入](IMPLEMENTATION_CHECKLIST.md#paged-host-replace)

<a id="pd-offload"></a>

## PD 分离时的权重卸载初始化

P（Prefill）和 D（Decode）分别启动，使用同一份 6 层 MoE 测试模型，层号为 0～5。除表中注明的 D 端 TP=2 外，各端均用单卡。表中“开”表示该端显式传入 `--enable-cpu-weight-offload`，“关”表示该端省略全部卸载参数。分组 4/1 指 `--offload-group-size 4 --offload-num-in-group 1`。分页用例使用 `--enable-paged-experts`，主机内存足以容纳全部路由专家。

| 用例 | P 端配置 | D 端配置 | 初始化预期与判据 |
| --- | --- | --- | --- |
| <a id="pd-prefill-only"></a>LOAD-15　只在 P 开分页 | 开，专家分页 | 关，TP=2 | 两端均就绪。只有 P 建立分页表并在 CPU 保存路由专家，D 的两个 rank 均保持默认权重放置。D 的 TP=2 不影响 P 的单卡校验。 |
| <a id="pd-decode-only"></a>LOAD-16　只在 D 开分组 | 关 | 开，分组 4/1 | 两端均就绪。D 的 CPU 卸载清单仅含第 3 层的已注册参数，P 保持默认放置。 |
| <a id="pd-mixed-modes"></a>LOAD-17　两端采用不同模式 | 开，`--cpu-offload-gb 20 --cpu-offload-params experts` | 开，分组 4/1 | 两端均就绪。预先选定一个落在 P 预算内的第 0 层路由专家权重，再选一个第 3 层 Attention 权重。前者只在 P 卸载，后者只在 D 卸载。跨端使用两种模式合法。 |
| <a id="pd-missing-switch"></a>LOAD-18　D 缺少总开关 | 开，`--cpu-offload-gb 20` | 显式传分组 4/1，省略总开关 | D 在读取权重前以非零状态退出，错误指出 D 缺少总开关，整套 PD 服务不能报告就绪。P 已开总开关也不能使 D 的配置生效。 |
| <a id="pd-paging-topology"></a>LOAD-19　D 开分页但使用 TP=2 | 同 LOAD-15 | 开，专家分页，TP=2 | 沿用 LOAD-15 的模型和拓扑，只在 D 增加总开关和分页开关。D 在读取权重前以非零状态退出，错误指出 D 的 TP=2 违反分页单卡条件，整套 PD 服务不能报告就绪。 |

**取证方式**　成功用例按 `(P/D, rank)` 收齐实际权重清单，逐项对照该端配置独立生成的预期位置和内容。P 的 rank 0 与 D 的 rank 0 分开记录，任一端或 rank 的数据缺失、位置或内容不符，均判失败。两个拒绝用例核对失败端、错误原因、退出码及 PD 就绪状态。

## 补充用例建议

- **改变分片读取完成顺序**，比较串行与多线程加载后的逐 rank 常驻权重清单、内容及累计字节，检查读盘先后会不会改变选中结果。
- **多个名称条件重叠**，例如同时指定 `experts` 和 `experts.0`，检查同一块权重只加载一次、预算只计一次。
- **推理前后比较 CPU 常驻权重**，保留第一部分取得的基线，供第二部分对照普通卸载、分组卸载的参数集合与内容。磁盘分页模式允许 CPU 缓存成员发生变化。
