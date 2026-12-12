# FastLLM CPU 权重卸载实施计划

本计划覆盖 LOAD-01 到 LOAD-35，按依赖顺序分三步验收。先确定初始化后每个 rank 的 CPU 上有哪些权重，再验证推理时 GPU 如何读取，最后验证并行部署和批内复用。以 `sk` 提交 `a09a60f9` 为代码基线。该版本已做本地静态检查，服务器编译和 GPU 验收待执行。逐项状态统一维护在[项目待办主表](../../project/TODO.md#load-01)。

## 一、确定初始化后的权重放置

Python 入口解析显式传入的命令行选项，并将配置传给对应实例的 worker。C++ 加载器先按 rank 确定最终参数、分片和存储位置，再从 safetensors 分片填入权重。首期进程后端覆盖未量化 Qwen3 和 Qwen2 MoE，源权重支持 F16、BF16、F32，执行权重使用 FP16。

| 顺序 | 实施内容 | 验收示例 |
| --- | --- | --- |
| 1. 命令行 | 用 `--enable-cpu-weight-offload` 控制总开关。普通、分组、专家分页三种模式互斥，辅助参数从属于各自模式。 | 全部省略时沿用原加载方式。关闭总开关却显式传 `--cpu-offload-gb 0`、混用两种模式、或设置分组大小 4 且组选 5 层，都应在读取权重前报错。 |
| 2. 普通卸载 | `--cpu-offload-gb G` 为每个 GPU rank 设置 G GiB 预算。可用 `--cpu-offload-params` 按点分隔的完整名称片段筛选。按遍历顺序选完整张量，累计首次达到或超过预算时停止。 | 预算 20 GiB，候选依次为 8、8、6、4 GiB，CPU 应留前三个，共 22 GiB。若匹配项共 12 GiB，则全部放入后正常停止。全模型找不到显式指定的名字时报错。 |
| 3. 分组卸载 | 设置 `--offload-group-size N --offload-num-in-group M`，选中从 0 开始编号且满足 `i % N >= N - M` 的层，卸载选中层在本 rank 的全部已注册参数。稠密层和 MoE 层用同一规则。 | N=4、M=1 时，12 层选 3、7、11，6 层只选 3。逐项核对层号和内容。 |
| 4. 单卡专家分页 | `--enable-paged-experts` 只分页路由专家。`--paged-experts-num-resident` 控制每层 GPU 槽数 K，默认 `auto` 先为 KV 留空间。`--paged-experts-host-memory-gb` 控制所有层合计的 CPU 预算。 | 每层 A～D 四个专家，K=2 时 GPU 初始装 A、B。关闭磁盘层时，CPU 必须放下 A～D。启用 `--paged-experts-enable-disk` 后，磁盘保存全部专家，CPU 预算只够两个时优先缓存 C、D。 |
| 5. 加载并发和恢复 | 对照单线程与多线程读取同一组打乱顺序的分片。磁盘分页分别验证冷启动、同模型重启和源权重更新后重启。 | 记录不同分片实际读取时间，核对两种线程配置的最终权重字节一致。重启时应复用有效缓存，替换同路径源权重后应读到新内容。 |

CPU 自动预算还要覆盖容器可用内存低于宿主机的情况。前置哈希路由层的优先分配仍需接入对应模型，再单独验证 LOAD-25 的这部分行为。[初始化用例与容量边界](INITIALIZATION_AND_TEST_CASES.md)

## 二、验证 GPU 在推理时如何读取

C++ 负责 CPU 权重、设备副本和缓存槽的生命周期，CUDA 流与事件保证读取和覆盖的顺序。CUDA 算子使用实际执行地址。先在单卡 Eager 跑通以下路径，保存权重编号、地址、搬运量和输出。

| 路径 | 成功条件 | 边界用例 |
| --- | --- | --- |
| 普通 `copy`（默认） | 进入模块时把本次所需权重从 CPU 复制到显存。复制完成后 GPU 计算，CPU 原件保留。 | 目标权重 6 GiB，进入模块时只能再分配 4 GiB。应在申请副本时报告 OOM，并能定位模块与 rank。 |
| 普通 `uva` | 显式设置 `--offload-backend uva`。初始化建立 GPU 可读的主机映射，计算时直接读取。 | 沿用 6 GiB 权重和 4 GiB 可用显存，激活及工作区能放下时应算出正确结果，整块权重的显存副本分配量为零。映射失败时启动应报错退出。 |
| 分组预取 | `--offload-prefetch-step S` 默认 1，按实际卸载层计步。初始化预取前 S 个卸载层或全部剩余层。计算前等复制完成，复用槽前等上次读取完成。 | 层 3、7、11，S=2 时先取 3、7，第 3 层前向返回后取 11。连续两轮核对内容与槽地址。两个 3 GiB 槽只有 4 GiB 空间时，应在初始化建池阶段报告 OOM。 |
| 专家分页，无磁盘 | GPU 命中直接计算。缺失时保留本轮需要的驻留专家，从其他槽中按 LRU 选槽，原址换入。 | GPU 有 A、B，本轮用 B、C，应保留 B 并用 C 替换 A。批次命中专家数超过 K 时分轮执行，核对每个 token 的每个选中专家只计算一次。 |
| 专家分页，有磁盘 | GPU 缺失、CPU 命中时只做 CPU → GPU 复制。双未命中时执行磁盘 → CPU → GPU，CPU 缓存满时复用可替换的 LRU 槽。 | 先验证 CPU 命中时目标专家读盘次数为零。再制造双未命中，核对被替换的专家和新权重内容。紧接着重复路由到同一驻留专家，读盘和复制次数都应为零。 |

每个成功用例与同模型、同拓扑的全显存 Eager 基线比较。统一输入 token、输出长度、EOS、采样参数、KV 类型及前缀缓存状态。逐请求执行 `exact → top5 → top5_near_tie`，任一级通过即接受，保留先前的 WARNING，后续等级记 SKIP。三级均未通过、实际读取路径错误或缺少证据，均判失败。[推理用例与共同判据](IMPLEMENTATION_CHECKLIST.md#runtime)

## 三、验证并行部署与批内权重复用

| 场景 | 重点验收内容 |
| --- | --- |
| TP=4 | 每个 rank 只处理自己的分片，按本地字节数计预算。用同形、同大小但内容不同的分片检测错装。 |
| DP=4 和 DP=2 × TP=2 | 每个 DP 副本至少服务一个请求。核对各副本独立加载，混合拓扑还要核对副本内两个 TP rank 的分片归属。 |
| Attention DP=4、EP=4 | 区分各 rank 复制的 Attention 与独占的路由专家。筛选条件只命中某一 rank 的专家时，其他 rank 应报告零卸载，并能正常参与推理。 |
| PD 分离 | 分别验证只在 P 开分页、只在 D 开分组、P 普通卸载而 D 分组、D 缺总开关、D 在 TP=2 时启用分页。按端及 rank 取证，检查报错归属和整套服务的就绪状态。 |
| 单卡批内复用 | 用稠密 Qwen3 的线程 Eager 前向分别验证普通 copy 和分组预取。8 个 Decode 请求合批与逐个执行时，同一权重应分别复制 1 次和 8 次。1024-token Prefill 整块与四个 256-token 块分别复制 1 次和 4 次。按消费权重的前向归账。 |

测试侧独立生成各 rank 的预期清单。并行成功用例必须收齐所有 rank 的位置、内容和读取证据。并行 OOM 用例只对一个会分配显存的 rank 施压，检查失败阶段、受影响的请求或实例，以及通信组能否正常结束。

## 服务器执行顺序与交付

1. 在 Linux CUDA 服务器编译进程后端并启用 `BUILD_PROCESS_TP`，为单卡合批用例准备线程推理库及稠密 Qwen3 checkpoint。
2. 先运行[命令行校验](../../test/distributed/run_weight_offload_cli.py)和[初始化放置](../../test/distributed/run_weight_offload_placement.py)，取得串行与并发加载的逐 rank 清单和权重内容。
3. 再运行[单卡、TP、EP 推理](../../test/distributed/run_weight_offload.py)、[DP 与 DP×TP](../../test/distributed/run_weight_offload_dp.py)、[PD 隔离](../../test/distributed/run_weight_offload_pd.py)和[批内复用](../../test/distributed/run_weight_offload_batch.py)。使用 `FASTLLM_WEIGHT_OFFLOAD_TRACE=1` 取证，再在可控环境单独复现真实显存不足、UVA 不可用和容器内存限额。
4. 每次后台运行记录完整命令、PID 或会话、标准输出、标准错误和退出码。在 `test/distributed/results/` 的独立运行目录保存 Markdown、CSV、JSON、XLSX 报告。按各项实际结果更新[项目待办主表](../../project/TODO.md#load-01)。
