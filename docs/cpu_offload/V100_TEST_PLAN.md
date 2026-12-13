# 4 × V100 16 GB 的 CPU 权重卸载功能测试计划

目标是在 FastLLM 正式 Eager 推理入口上，核实哪些权重留在 CPU、GPU 计算时从哪里读、生成结果是否与同拓扑全显存基线一致。四张卡可覆盖单卡、TP4、DP4、DP2×TP2、Attention DP4/EP4 和同机 PD。单卡专家分页及批内权重复用均在一张 16 GB 卡上验证。以下按 `sk` 的 `0229868e` 整理，运行时另记服务器实际提交。逐项验收见[项目主表 TODO.md:332](../../project/TODO.md#load-01)。

## 模型准备

91 个用例中，23 个只检查命令行参数，56 个由脚本生成小模型，12 个批内复用用例读取真实权重。首轮只需自行准备一份 **Qwen/Qwen3-0.6B 原版未量化 HF checkpoint**，包含配置、tokenizer 和 safetensors。初始化、TP/DP/EP 和 PD 用例会在各自结果目录生成所需模型。进程加载器支持未量化的稠密 `qwen3` 与 `qwen2_moe`，源张量允许 F16、BF16、F32。V100 用 FP16 执行，官方 Qwen3 的 BF16 源权重可以保留。参见[加载器支持的类型 qwen3_shard_loader.cpp:49](../../src/distributed/qwen3_shard_loader.cpp#L49)、[模型与量化校验 qwen3_shard_loader.cpp:230](../../src/distributed/qwen3_shard_loader.cpp#L230)和[实现范围 IMPLEMENTATION_CHECKLIST.md:17](IMPLEMENTATION_CHECKLIST.md#L17)。

| 模型 | 获取方式 | 对应测试及选择理由 |
| --- | --- | --- |
| 小型稠密 Qwen3，8 层，权重内容可区分 | 脚本生成。放置和主推理用例使用带索引的 safetensors 分片 | 检查并发读分片、预算和名称筛选、TP 分片内容及 DP 副本归属。按 4 层一组选最后 1 层时，实际选中 3、7 层，可跨前向核对预取槽地址。[run_weight_offload_placement.py:43](../../test/distributed/run_weight_offload_placement.py#L43) · [run_weight_offload.py:181](../../test/distributed/run_weight_offload.py#L181) |
| 小型 Qwen2 MoE，2 层，每层 6 个路由专家，top-k=1，另有共享专家 | 脚本生成，首层可用固定 token ID 触发指定专家。PD 脚本扩展到 6 层 | 可在一张卡上先取得相同模型的全显存基线，再用两个 GPU 槽测命中、换入、分轮和磁盘补读。EP4 检查各 rank 的专家归属；PD 可区分第 0 层专家和第 3 层 Attention。[qwen_moe_reference.py:13](../../test/distributed/qwen_moe_reference.py#L13) · [run_weight_offload.py:29](../../test/distributed/run_weight_offload.py#L29) · [run_weight_offload_pd.py:148](../../test/distributed/run_weight_offload_pd.py#L148) |
| 真实稠密 Qwen3-0.6B，28 层 | 固定 [模型版本 c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。权重文件约 1.50 GB，含配置和 tokenizer 共需下载约 1.52 GB。aria2c 下载时逐项指定 `out=` 保留原始文件名，按该版本校验权重和 tokenizer 的 SHA-256 以及其余文件的 Git blob ID。显存另留 KV、工作区及加载余量 | 用于 LOAD-35。脚本要求至少 8 层、词表至少 17 项，使用单卡线程后端和 FP16，跟踪第 3 层融合 Gate/Up 权重。按该模型配置估算，此张量为 12 MiB，验收以 trace 的实际字节数为准。[run_weight_offload_batch.py:21](../../test/distributed/run_weight_offload_batch.py#L21) · [Qwen 官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [模型文件](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors) |
| 可选真实 MoE，Qwen/Qwen1.5-MoE-A2.7B-Chat，`model_type=qwen2_moe` | 首轮之后，若要验证真实专家规模，再准备原版 safetensors | 适合四卡 Attention DP4/EP4，先测该拓扑的全显存基线。14.3B 总参数、每 token 激活 2.7B，完整 FP16 权重估算约 28.6 GB，单张 16 GB V100 装不下该基线。单卡分页验收保留小 MoE。[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B-Chat) · [官方配置](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B-Chat/blob/main/config.json) |

## 上机检查

1. 保存 `nvidia-smi -L`、`nvidia-smi topo -m`、逐卡显存占用、驱动和现有任务。确认分配到四张独立物理卡，记录卡号与 UUID。现场检查 P2P、NCCL 和 PD 所用卡对的 CUDA IPC 可达性。单卡的可用显存按该卡实测。
2. V100 的计算能力为 7.0。截图的 Max CUDA 13.0 是驱动能力提示；选能为 `sm_70` 构建的 CUDA 12.x 工具链，例如项目用过的 12.6。记录 `nvcc --version`、`nvcc --list-gpu-code` 及 CMakeCache。服务器构建参数用 `USE_CUDA=ON`、`BUILD_PROCESS_TP=ON`、`CUDA_ARCH=70`。准备同一提交的 worker、TP/MoE 生成器、初始化检测器、PD 扩展和线程 CUDA 推理库。检查线程测试的 Python 环境实际加载了这份库。[NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus/legacy) · [NVIDIA 工具链说明](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) · [NATIVE_MIGRATION.md:146](../pd_disaggregation/NATIVE_MIGRATION.md#L146) · [CMakeLists.txt:813](../../CMakeLists.txt#L813) · [CMakeLists.txt:944](../../CMakeLists.txt#L944)
3. 记录容器的 cgroup 内存上限及当前用量、主机可用内存、`ulimit -l` 和模型/缓存所在盘的可用空间。普通预算按 rank 计，DP4 有四份独立权重。小模型用例里的 20 GiB 只是选取上限，实际锁页量由选中张量决定。UVA 正向用例须在目标卡成功映射锁页主机内存。[INITIALIZATION_AND_TEST_CASES.md:24](INITIALIZATION_AND_TEST_CASES.md#budget) · [weight_offload.cpp:158](../../src/weight_offload.cpp#L158) · [weight_offload.cpp:181](../../src/weight_offload.cpp#L181)

## 现有脚本与执行顺序

下表列出脚本参数；`BUILD` 表示服务器已构建的目录，`MODEL` 表示真实稠密 Qwen3 的本地目录。各次运行独占所选 GPU，顺序执行。按此排程共 91 个 case 实例，分 7 次运行，每次最多 25 个，基线已计入。真实容量故障与补充取证另列在下一节。

| 顺序 | 入口与参数 | GPU / case 数 | 验收时看什么 |
| --- | --- | --- | --- |
| 1. 参数 | [run_weight_offload_cli.py:27](../../test/distributed/run_weight_offload_cli.py#L27) | 无 GPU、无模型 / 23 | 默认关闭、显式 0 缺总开关、三类模式互斥、非法组大小/步长和分页拓扑。记录具体拒绝原因。 |
| 2. 初始化 | [run_weight_offload_placement.py:47](../../test/distributed/run_weight_offload_placement.py#L47)，`--build "$BUILD"`，先 `--devices 0`，再 `--devices 0,1,2,3` | 单卡 / 9；TP4 / 9 | 比对每个 rank 的参数名、分片字节、CPU/GPU 位置。测预算恰好用完、被完整张量跨过和候选耗尽；核对分组尾部、筛选，以及跨分片读取时间是否重叠。 |
| 3. 单卡、TP 和 EP 推理 | [run_weight_offload.py:187](../../test/distributed/run_weight_offload.py#L187)，`--build "$BUILD" --devices 0,1,2,3` | 单卡 + 四卡 / 25 | 一次覆盖单卡及 TP4 稠密基线、copy、UVA、分组步长 1/2；EP4 核对复制权重、本地专家和其余 rank 零匹配。单卡 MoE 另比 GPU 命中零搬运、CPU 命中零补读、双未命中、LRU、超过槽数分轮、重启复用及更换源权重后失效。 |
| 4. DP 推理 | [run_weight_offload_dp.py:38](../../test/distributed/run_weight_offload_dp.py#L38)，四卡可见，`--build "$BUILD"` | DP4、DP2×TP2 / 8 | 两种拓扑各自建立全显存基线，再测 copy、UVA、预取。每副本至少实际服务一个请求；混合拓扑收齐两组各两个 TP rank 的证据。 |
| 5. 单卡批内复用 | [run_weight_offload_batch.py:188](../../test/distributed/run_weight_offload_batch.py#L188)，仅 GPU0 可见，`--model "$MODEL"` | 线程 Eager / 12 | baseline、copy、分组各测 4 种输入。对同一权重 W，8 个 Decode 请求合批与逐个执行应搬 1W / 8W；1024-token Prefill 整块与四个 256-token 块应搬 1W / 4W。按消费 W 的实际前向归账。[搬运计数 run_weight_offload_batch.py:141](../../test/distributed/run_weight_offload_batch.py#L141) |
| 6. PD 启动隔离 | [run_weight_offload_pd.py:159](../../test/distributed/run_weight_offload_pd.py#L159)，`--build "$BUILD" --devices 0,1,2` | P=0，D=1 或 1/2 / 5 | P 单卡分页、D TP2 默认；仅 D 分组；P/D 不同模式；D 缺总开关；D 在 TP2 开分页。核对两端就绪/拒绝、目标 rank 的权重和内容摘要。现有脚本检查两处代表权重；完整 P→D 请求另行取证。[run_weight_offload_pd.py:35](../../test/distributed/run_weight_offload_pd.py#L35) · [run_weight_offload_pd.py:179](../../test/distributed/run_weight_offload_pd.py#L179) |

每次用 `nohup` 或独立 tmux 会话运行，保存顶层 PID、完整命令、stdout、stderr、退出码及子报告。以下是第 1 项的服务器示例，在仓库根目录执行。后续各项可替换阶段名与 `cmd` 参数数组，等上一次结束后再启动。

```bash
stage=offload_cli
run_dir="$PWD/test/distributed/results/$(date -u +%Y%m%dT%H%M%SZ)_${stage}_$(python3 -c 'import secrets; print(secrets.token_hex(4))')"
mkdir -p "$run_dir"
cmd=(python3 test/distributed/run_weight_offload_cli.py --output "$run_dir")
printf '%q ' "${cmd[@]}" > "$run_dir/command.txt"
nohup bash -c 'dir=$1; shift; "$@"; rc=$?; echo "$rc" > "$dir/exit_code"; exit "$rc"' \
  bash "$run_dir" "${cmd[@]}" > "$run_dir/stdout.log" 2> "$run_dir/stderr.log" < /dev/null &
echo "$!" > "$run_dir/pid"
```

## 需要单独安排的验收

| 对象 | 额外的实验条件与判据 |
| --- | --- |
| LOAD-01、14、20～22 初始化和读取细节 | 用真正多分片且 CPU/GPU 各放一部分的 checkpoint 做 1/4 线程对照，逐张量比位置、内容及跨分片读区间。补源 F16/BF16/F32 转 FP16、显式 `--offload-backend copy` 与默认 copy 对照；分组用至少 12 层覆盖 3、7、11 及跨轮预取。PD 成功配置通过正式服务提交同一组 token，保留两端前向读取证据与同拓扑全显存生成基线。[IMPLEMENTATION_CHECKLIST.md:58](IMPLEMENTATION_CHECKLIST.md#load-01) · [IMPLEMENTATION_CHECKLIST.md:137](IMPLEMENTATION_CHECKLIST.md#group-prefetch) · [IMPLEMENTATION_CHECKLIST.md:173](IMPLEMENTATION_CHECKLIST.md#budget-copy) |
| LOAD-21、26～29 真实显存压力与 UVA 拒绝 | 空闲卡先取全显存基线，再只限制一个实际会分配的 rank。普通 copy 在模块分配副本时报 OOM；同一权重以 UVA 运行，须映射成功、整块副本分配为零、输出合格。分组步长 2 在建池时报 OOM，步长 1 用同一地址完成跨层跨轮读取。记录进入阶段前的可分配显存、失败 rank、模块、退出及通信组回收；按清单推广至五种拓扑。显式 UVA 映射失败需独立的可复现条件。[IMPLEMENTATION_CHECKLIST.md:117](IMPLEMENTATION_CHECKLIST.md#L117) · [预取池边界 IMPLEMENTATION_CHECKLIST.md:156](IMPLEMENTATION_CHECKLIST.md#group-prefetch-pool) · [copy/UVA 容量边界 IMPLEMENTATION_CHECKLIST.md:196](IMPLEMENTATION_CHECKLIST.md#L196) |
| LOAD-09～13、23～25、30～34 专家容量与内容 | 单卡按 `top_k` 检查手动 K 下界和默认/显式 auto 的 KV 预留顺序；打乱分片内专家顺序后逐层核对初始编号和内容。控制主机预算为刚好容纳全部专家、少一个专家和部分驻留，记录磁盘开/关结果。另用容器限额低于宿主可用内存验证自动预算。前置哈希路由模型待实现，本轮只验已接入的普通打分路由。[INITIALIZATION_AND_TEST_CASES.md:85](INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) · [INITIALIZATION_AND_TEST_CASES.md:104](INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) · [IMPLEMENTATION_CHECKLIST.md:205](IMPLEMENTATION_CHECKLIST.md#paged-gpu-replacement) |

容量专项可使用独立构造的大张量和受控显存占用。原清单的例子是 6 GiB 副本对 4 GiB 可分配显存，以及两个 3 GiB 预取槽对 4 GiB 空间。先确认权重、激活、KV 与工作区各自的实际大小。缩小张量复现相同关系时，单独记录实测字节和已覆盖的范围。[IMPLEMENTATION_PLAN.md:25](IMPLEMENTATION_PLAN.md#L25)

## 第二轮显存边界

运行 [run_weight_offload_capacity.py:436](../../test/distributed/run_weight_offload_capacity.py#L436)，指定已有构建目录和 `--devices 0,1,2,3`。单卡与 TP4 顺序执行，每种拓扑各 10 项。仅复测预取时追加 `--family pool`，每种拓扑保留全显存基线和 4 个预取用例。无需下载模型，预留约 10 GiB 磁盘空间用于两种拓扑的本轮输入和日志。先确认四卡空闲。保留首轮结果，第二轮独立计数。

| 每种拓扑 | 空闲对照 | 仅逻辑卡 0 受限 | 验收对象 |
| --- | --- | --- | --- |
| 单层模块 | 全显存、显式 copy、UVA | copy、UVA | LOAD-26 在首次副本申请时报 OOM，LOAD-27 从映射地址读取，整块副本申请和 H2D 均为零 |
| 两层预取 | 全显存、双槽、单槽 | 双槽、单槽 | LOAD-28 双槽在建池阶段拒绝，LOAD-29 单槽跨层、跨轮复用并返回正确输出 |

- [Python 夹具 run_weight_offload_capacity.py:45](../../test/distributed/run_weight_offload_capacity.py#L45) 按 TP 数扩大中间维，分块写入固定种子的 FP16 权重。正式入口的[单分片默认上限 process_group.h:168](../../include/distributed/process_group.h#L168) 为 1 GiB。每 rank 的模块副本为 768 MiB，预取槽约 338～344 MiB，模块分配或直读前实测余量须在 512 ± 64 MiB 内。预取池在常驻权重、分页缓存和前向工作区之前分配，建池时保留 608 ± 32 MiB，实测仍须满足单槽可放、双槽不可放。预取选择第 0、1 层各一组，核对每种布局的复制和读取。原始 GiB 规模、其他并行拓扑和设备拒绝 UVA 的场景另验。
- [Python 施压 run_weight_offload_capacity.py:123](../../test/distributed/run_weight_offload_capacity.py#L123) 按同配置空闲对照标定，父进程通过 CUDA Runtime 实际分配显存，在原生进程组退出后释放。使用 [C++ 进程生成入口 tp_generate.cpp:654](../../tools/src/tp_generate.cpp#L654) 执行预填充及两次解码。[C++ 日志 weight_trace.h:22](../../include/weight_trace.h#L22) 在 Linux 下先拼接短记录再一次写入，避免多个 rank 将地址拆开。跟踪开启时记录 [UVA 映射 weight_offload.cpp:186](../../src/weight_offload.cpp#L186)、[槽预算 weight_offload.cpp:214](../../src/weight_offload.cpp#L214)、[建池字节 weight_offload.cpp:229](../../src/weight_offload.cpp#L229)、[模块余量 weight_offload.cpp:268](../../src/weight_offload.cpp#L268)和[分配结果 weight_offload.cpp:279](../../src/weight_offload.cpp#L279)。
- [Python 验收 run_weight_offload_capacity.py:322](../../test/distributed/run_weight_offload_capacity.py#L322) 检查各 rank 的权重位置和摘要、同拓扑生成对照、错误阶段、退出码及 worker 回收。预期 OOM 必须有 rank 0 原生诊断和协调器错误，未产生任何 token。超时、缺少证据、基线失败或未达到目标压力均计 FAIL。

## 第三轮真实稠密模型

本轮使用 [Qwen3-4B 固定版本](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) 的三个原始权重分片、索引、模型配置和 tokenizer。服务器模型目录为 `/home/models/Qwen3-4B/`。按上面的后台运行方式调用 [run_weight_offload_real.py:300](../../test/distributed/run_weight_offload_real.py#L300)，传入 `--build "$BUILD" --output "$run_dir"`。默认单卡、TP4 顺序执行，共 18 个推理用例及 1 个独立的负步长拒绝用例。仅复测一个拓扑时可指定 `--topology tp1` 或 `--topology tp4`，拒绝项不重复计数。

| 每种拓扑 | 数量 | 主要判据 |
| --- | --- | --- |
| 全显存 | 1 | 两条固定中英文请求各生成 8 个 token，验证贪心结果及对应词表证据 |
| 默认 copy、显式 copy、UVA | 3 | 每 rank 按 256 MiB 预算筛选融合 Gate/Up，达到预算后停止。核对串行及并发加载的每个权重摘要、存放位置和前向读取地址。单卡显式 copy 须观测到不同分片读取重叠 |
| 分组预取 | 5 | 每 4 层选末 1 层，分别省略步长、显式设 1 或 2。另外测末 2 层双槽、全 4 层单槽。逐次验证同布局槽地址、预取和消费顺序及跨轮复用 |

[Python 模型检查 run_weight_offload_real.py:43](../../test/distributed/run_weight_offload_real.py#L43) 校验文件及分片索引。[Python 正式会话 run_weight_offload_real.py:217](../../test/distributed/run_weight_offload_real.py#L217) 使用进程后端和 FP16 Eager，沿用正式 C++ 加载、CUDA 计算及 NCCL 通信。共享词嵌入使用同一个源张量，加载器仍为输出头生成本地分片，见 [qwen3_shard_loader.cpp:393](../../src/distributed/qwen3_shard_loader.cpp#L393)。[逐 rank 检查 run_weight_offload_real.py:188](../../test/distributed/run_weight_offload_real.py#L188) 与同拓扑全显存对照核对权重摘要。[生成检查 generation_alignment.py:249](../../test/distributed/generation_alignment.py#L249) 保存每一步原生候选和每请求的三级结论。测试只评估本轮输入的功能一致性。

[C++ 分片读取顺序 qwen3_shard_loader.cpp:509](../../src/distributed/qwen3_shard_loader.cpp#L509) 按每个文件内的任务序号稳定排序，每轮从各分片取至多一项，融合权重按第一片来源归组。[C++ 派发 qwen3_device_weights.cpp:139](../../src/distributed/qwen3_device_weights.cpp#L139) 仅在稠密 Qwen3 多线程加载时使用此顺序，已确定的 CPU/GPU 清单和本地张量下标不变。串行、单文件和 MoE 沿用原顺序。[Python 时间区间核对 run_weight_offload_real.py:86](../../test/distributed/run_weight_offload_real.py#L86) 依据实际读取线程、文件和起止时间判定是否重叠，任务交错本身不能作为重叠证据。

## 第四轮单卡专家分页

使用确定性 Qwen2 MoE FP16 夹具，无需下载模型。单卡正例使用 GPU 0 上的进程 Eager，
关闭 Graph 和前缀缓存。双卡只验证 worker 拒绝。运行前确认 GPU 空闲，保留至少 3 GiB 磁盘。
[Python 测试入口 run_weight_offload_paging.py:531](../../test/distributed/run_weight_offload_paging.py#L531)
接收 `--build`、`--output`，可用 `--family` 独立复测下列组。默认 45 项，计入全显存对照。

| 组别 | 数量 | 主要判据 |
| --- | ---: | --- |
| guards | 15 | 三种非法 K。磁盘关闭、开启时各验 TP、DP、PP、Attention DP、EP 配置拒绝及双卡 worker 读权重前拒绝。PP 只验配置字段。 |
| capacity | 21 | 4 层、每层 4 个专家、top_k=2，反序存储，核对逐层初始槽号、地址和完整行摘要。覆盖默认、auto、手动 K、CPU 预算不足、磁盘逐字节对照、重启及同路径替换 E2。 |
| disk | 2 | 2 层、每层 6 个专家，CPU 和 GPU 各两槽。首层依次选择 C、D、E、E、D，核对 C 原槽被 E 复用，磁盘到 CPU 再到 GPU 的地址、内容与顺序。 |
| pressure | 7 | 单层 4 个专家，top_k=1，单行 384 MiB。空闲校准后父进程占用显存。预留 128 MiB KV 后只能放两槽。核对 B 命中、B/C 换入、A/B/C 分轮和 B/A/D 淘汰顺序。最后一项要求容量不足时明确拒绝。 |

[Python 夹具 run_weight_offload_paging.py:99](../../test/distributed/run_weight_offload_paging.py#L99)
用零尾构建逻辑大小约 1.5 GiB 的稠密权重，正式加载器读取完整矩阵。
[C++ 行摘要 paged_expert_weights.cpp:136](../../src/paged_expert_weights.cpp#L136)
仅在权重跟踪和 `FASTLLM_PAGED_EXPERT_AUDIT=1` 同时开启时读回。
[CUDA C++ 专家计算 qwen3_layer.cu:796](../../src/distributed/qwen3_layer.cu#L796)
提供实际权重指针和路由索引。
[Python 初始检查 run_weight_offload_paging.py:277](../../test/distributed/run_weight_offload_paging.py#L277)
与[逐请求检查 run_weight_offload_paging.py:347](../../test/distributed/run_weight_offload_paging.py#L347)
独立复算行摘要、槽位替换及每个 Token 对应的专家，逐请求与同形状全显存生成比较。
读回包含同步，不计性能。普通四层预算按每行 336 字节缩放，自动预算使用现场可用内存，
未构造 14/16 GiB 容器边界或前置哈希路由。

## 第五轮专家分页容量边界

[Python 入口 run_weight_offload_limits.py:355](../../test/distributed/run_weight_offload_limits.py#L355)
接收 `--build`、`--output` 和可重复的 `--family`。默认 39 项，含独立 CPU 预算验证 19 项和实际模型流程 20 项。
先确认 4 张 GPU 空闲，运行时单卡分页仅使用 GPU 0。测试自行生成稀疏文件，实际执行采用稠密 FP16 矩阵。
模型生成后至少留 17 GiB 给缓存和报告。测试不修改服务器 cgroup。

| 组别 | 数量 | 主要判据 |
| --- | ---: | --- |
| planner | 19 | 4 层各 4 行，逻辑行精确为 1 GiB。8 项显式预算与 11 项自动预算，覆盖 16/14 GiB、各少一字节、10 GiB 预留、主机和父组限额、v1 及信息缺失。 |
| small | 3 | 两层各 4 个专家，全显存对照、恰好 8 行成功、少一行在读权重前拒绝。 |
| vram | 7 | 单层 4 个专家，每行 384 MiB，top_k=2。全显存对照，空闲 4 槽、受限 2 槽和手动 K=2 建槽后 KV 申请失败。 |
| host | 10 | 4 层各 4 个专家，EP4 全显存对照，单卡磁盘开关各测 16/10/8/4 GiB，再读实际容器可用量自动规划。 |

[C++ 容量规划 paged_expert_budget.h:21](../../src/paged_expert_budget.h#L21) 读取主机和容器信息，
[自动预算 paged_expert_budget.h:91](../../src/paged_expert_budget.h#L91) 与[逐层行数 paged_expert_budget.h:118](../../src/paged_expert_budget.h#L118)
由推理进程和[独立预算程序 paged_expert_budget_check.cpp:10](../../test/distributed/paged_expert_budget_check.cpp#L10) 共用。
后者读取 Python 生成的隔离文件快照，不分配权重。推理进程始终读取实际系统路径。
[CUDA C++ 连续 KV 预留 qwen3_layer.cu:1003](../../src/distributed/qwen3_layer.cu#L1003)
失败时报告申请字节数和 CUDA 错误。[Python 检查 run_weight_offload_limits.py:198](../../test/distributed/run_weight_offload_limits.py#L198)
要求两个手动槽已装入正确权重，且可用显存不足以再容纳 384 MiB KV。
[Python 显存校准 run_weight_offload_limits.py:289](../../test/distributed/run_weight_offload_limits.py#L289)
用空闲卡建槽前到专家计算时的显存差减去全部权重与 KV，向上取整到 16 MiB 再加 32 MiB。
实测仍须满足预留 KV 后仅够两槽，计算时也放不下第三槽。手动 K 的 KV 负例仍按独立的 224 MiB 余量执行。

单个路由专家含三个等大的 FP16 矩阵，行长必须是 6 的倍数。实测维度为 5464 × 32752，
每行 1073741568 字节，距 1 GiB 少 256 字节。显式预算仍按完整 GiB 设置。
四层全量权重加运行开销超出单张 16 GB 卡，因此仅该组用同一模型的四卡 EP 全显存输出作跨拓扑对照。
[Python 逐块核对 run_weight_offload_limits.py:144](../../test/distributed/run_weight_offload_limits.py#L144)
对照原始分片的全部专家字节。所有生成使用相同输入和贪心配置，含基线自检，禁用 Graph 和前缀缓存，不计性能。

## 第六轮四卡副本和显存边界

[Python 入口 run_weight_offload_multi.py:407](../../test/distributed/run_weight_offload_multi.py#L407)
在四张空闲卡按 DP4、DP2×TP2、Attention DP4×EP4 各跑 16 项，共 48 项。可重复指定
`--topology dp4|dp2tp2|ep4` 和 `--family placement|module|pool`，每组自带同拓扑同输入的全显存基线。
使用本地生成的 Qwen3 和 Qwen2 MoE FP16 模型，保留历史报告，建议预留 20 GiB 磁盘。
[Python 会话 run_weight_offload_multi.py:152](../../test/distributed/run_weight_offload_multi.py#L152)
按副本逐个发单，普通 DP 经正式模型工厂，Attention DP/EP 使用四卡原生会话。预期 42 项完整生成，
共 140 个请求（包括基线自检），另有 6 项指定分配点的 OOM。只测 Eager，关闭前缀缓存，不计性能。

| 每种拓扑 | 项数 | 验收条件 |
| --- | ---: | --- |
| placement | 6 | 全显存、仅预算、预算加筛选的显式 copy 和 UVA、预取步长 1 和 2。逐 rank 核对 CPU/GPU 位置、内容、字节数和真实读取，检查 EP 本地专家及复制权重。 |
| module | 5 | 全显存、空闲和受限的 copy、UVA。逻辑卡 0 在目标模块前保留 576 ± 64 MiB，整块副本 768 MiB。copy 须在首次申请时返回 CUDA 分配失败，UVA 在每次读取时余量均小于副本，地址固定且无复制。 |
| pool | 5 | 全显存、空闲和受限的双槽、单槽。逻辑卡 0 建池前保留 1056 ± 64 MiB，实测可容纳一槽且放不下两槽。双槽在就绪前拒绝，单槽跨两层和多次前向复用，检查每个布局的地址和事件。 |

[Python 参考 run_weight_offload_multi.py:61](../../test/distributed/run_weight_offload_multi.py#L61)
独立按源张量做分片、专家分配与布局合并。小模型按点名顺序保存本地参考字节。
[C++ 诊断 qwen3_device_weights.cpp:207](../../src/distributed/qwen3_device_weights.cpp#L207)
仅在指定权重且设置参考目录时，分块读取实际存储并逐字节比较。普通推理不读取参考文件。
[Python 核验 run_weight_offload_multi.py:228](../../test/distributed/run_weight_offload_multi.py#L228)
对大模型检查全部张量与同副本同分片的全显存摘要。Python 通过 CUDA Runtime 占用并释放显存，
正式 C++ 进程和 CUDA C++ 前向保持原有加载、调度、通信与同步。负例要求原生故障行、正确阶段、
无生成结果、已知 worker 退出和显存回收。单纯断连、超时或缺少记录均失败。原始大尺寸与 P/D 另验。

## 第七轮 P/D 分离推理

[Python 入口 run_weight_offload_pd_forward.py:494](../../test/distributed/run_weight_offload_pd_forward.py#L494)
使用前 3 张卡的物理 UUID。P 用首卡，D 用第二卡或第二、三卡，各进程保留全部三卡可见。
沿用首轮六层 Qwen2 MoE 小模型，随机参数固定，使用独立的本地词表。无需下载。
按 `--direction pull|push`、`--d-tp 1|2` 或 `--variant` 过滤时保留同组基线。

| 每种交接方向 | 配置 | 项数 |
| --- | --- | ---: |
| P TP1 → D TP1 | 全显存、仅 D 分组、P 筛选专家与 D 分组、仅 P 或仅 D 启用显式 copy、UVA、分组或分页（仅 D 分组计一次） | 10 |
| P TP1 → D TP2 | 全显存、仅 P 专家分页 | 2 |

Pull、Push 共 24 项，每项串行提交两个固定提示，各生成 4 个 Token。保留同方向、同拓扑的全显存基线。
使用进程 Eager、贪心、无 EOS 截断、无前缀缓存、无 KV 回传。仅验功能，不测性能或显存压力。

- [Python 分片参考 run_weight_offload_pd_forward.py:80](../../test/distributed/run_weight_offload_pd_forward.py#L80)
  独立合并 FP16 QKV、Gate/Up，切分所有专家、共享专家和词表，核对每个 rank 的 135 个本地张量。
  [C++ 读回 qwen3_device_weights.cpp:207](../../src/distributed/qwen3_device_weights.cpp#L207)
  从 GPU、CPU 或分页存储逐字节比对。就绪后按请求切分原生日志，核对复制与读取、UVA 映射、预取顺序及分页专家计算前摘要。
- [Python 服务编排 run_weight_offload_pd_forward.py:394](../../test/distributed/run_weight_offload_pd_forward.py#L394)
  启动正式 P、D 与 Router，经认证的 HTTP 接口发单。
  [C++ 配对 pd_pairing.cpp:43](../../src/distributed/pd_pairing.cpp#L43) 记录物理 GPU 和 KV 头范围，
  [CUDA IPC 搬运 pd_cuda.cpp:203](../../src/distributed/pd_cuda.cpp#L203) 由原生程序提交。
  [Python 交接核对 run_weight_offload_pd_forward.py:338](../../test/distributed/run_weight_offload_pd_forward.py#L338)
  检查请求与交接 ID、两端完成和释放、实际搬运增量。该模型仅有一个 KV 头，D 双 rank 时每个 rank 各接收一份。
- [Python 候选采集 run_weight_offload_pd_forward.py:56](../../test/distributed/run_weight_offload_pd_forward.py#L56)
  仅为 D 端本次正式解码附加诊断标记，[C++ 生成 tp_generate.cpp:401](../../tools/src/tp_generate.cpp#L401)
  从同一步实际 logits 导出 Top5。将交接 ID 和前序输入与 HTTP 输出逐步关联后执行三级比较。
  服务异常、未回收、候选或传输证据缺失均失败。

## 第八轮 P/D 显存压力与批内复用

固定种子生成本地 FP16 Qwen3 权重和词表，约占 6.6 GiB 磁盘。两组串行运行，沿用 CUDA 12.6、SM70、Eager。
Python 负责输入、施压、正式入口调用与取证。C++ 和 CUDA C++ 沿用正式权重存储、KV 交接和前向路径。

| 组别 | 组合与数量 | 必查结果 |
| --- | --- | --- |
| 单卡线程 | 4 种输入 × 全显存、copy、单槽预取，共 12 项 | 逐请求比生成。实测目标权重恰好 1 GiB，两个卸载后端各核对 Decode 合批与串行 1、8 GiB，Prefill 整块与分块 1、4 GiB |
| P/D 普通卸载 | Pull、Push 各 9 项 | 每个方向独立全显存基线。P、D 分别在空闲和受限卡运行 copy 与 UVA，目标 768 MiB，受限余量 576 MiB |
| P/D 预取 | Pull、Push 各 9 项 | 每个方向独立全显存基线。P、D 分别在空闲和受限卡运行步长 1、2，每槽 1213219072 字节，受限余量 2112 MiB |

[线程入口 run_weight_offload_batch.py:188](../../test/distributed/run_weight_offload_batch.py#L188)
传入 `--gib --build "$b"`，生成两层独立的 Gate/Up 权重，各为 [131072,4096]。
[搬运核对 run_weight_offload_batch.py:151](../../test/distributed/run_weight_offload_batch.py#L151)
追踪每个前向消费的第 0 层权重，核对预取时第 1 层交替使用同一地址。每项采用相同输入形状的全显存基线。

[P/D 入口 run_weight_offload_pd_capacity.py:251](../../test/distributed/run_weight_offload_pd_capacity.py#L251)
传入 `--build "$b"`，P、D 各 TP1，使用前两张物理卡，按 UUID 指定计算设备。
可按 `--family module|pool`、`--role p|d`、`--direction pull|push` 复测，保留基线和对应空闲卡校准。
[执行 run_weight_offload_pd_capacity.py:53](../../test/distributed/run_weight_offload_pd_capacity.py#L53)
走正式服务和 Router。28 项成功路径各用 4 个输入 Token 生成 4 个 Token，核对两端权重摘要、实际读取和单 KV 头传输。
[失败与回收 run_weight_offload_pd_capacity.py:118](../../test/distributed/run_weight_offload_pd_capacity.py#L118)
要求 4 项 copy 在首次申请完整副本时失败，4 项双槽在初始化建池时失败。超时、只有断连、错误阶段或残余 worker 均失败。
[容量判据 run_weight_offload_pd_capacity.py:188](../../test/distributed/run_weight_offload_pd_capacity.py#L188)
要求首个实测值在校准目标上下 64 MiB 内，UVA 全程放不下完整副本，预取只能容纳一个槽。保留原始 6 GiB 副本和 3 GiB 槽位专项。

第八轮复测保留空 EOS 列表和相同的 1 GiB 权重。C++ 以
[basellm.h:501](../../include/models/basellm.h#L501) 的 -1 表示没有单值 EOS。
[CPU 掩码 basellm.cpp:3882](../../src/models/basellm.cpp#L3882) 和 CUDA C++ 的
[逐行掩码 fastllm-cuda.cu:16811](../../src/devices/cuda/fastllm-cuda.cu#L16811)、
[共享掩码 fastllm-cuda.cu:16851](../../src/devices/cuda/fastllm-cuda.cu#L16851)
只写入当前行的有效词表下标。线程子进程即使返回 0，检测到 CUDA 执行错误也判失败。

P/D 预取组两层各用 768 MiB Gate/Up，给 D 端建池后的 KV 和解码工作区留足空间。
copy 负例要求 HTTP 503、故障服务不健康且占用请求数归零、服务有界退出。
[Python 会话 qwen3_process_session.py:184](../../tools/fastllm_pytools/qwen3_process_session.py#L184)
仅在进程组回收完成后写入标志。[C++ 副本 pd_execution.cpp:24](../../src/distributed/pd_execution.cpp#L24)
同时确认会话失败与进程组回收后关闭准入，在原有租约与身份检查之后清理本地导出和执行记录。
正常会话仍向 worker 发送释放和结束命令。

## 第九轮单卡大张量

运行 [Python 入口 run_weight_offload_gib.py:165](../../test/distributed/run_weight_offload_gib.py#L165)，
指定 `--build` 和 `--output`，仅暴露 GPU 0，关闭 Graph，设置 CUDA 模块提前加载。
使用已有的进程生成和 worker 目标，另构建 [CMakeLists.txt:803](../../CMakeLists.txt#L803) 的独立连续槽检查。
本轮共 19 项，可重复指定 `--family` 复测。两套合成 FP16 权重共约 15.02 GiB，建议预留 17 GiB 磁盘。
连续槽验证最多同时使用 18 GiB 锁页主机内存。无需下载模型。

- **cli，3 项。** [C++ 进程入口 tp_generate.cpp:584](../../tools/src/tp_generate.cpp#L584)
  支持显式指定 `--max-tensor-bytes`，单位为字节。零、负数、超出 uint64 均须在启动 worker 前拒绝。
  未传时保留 1 GiB 默认上限。该参数控制加载器的单张量读取上限，CPU 卸载预算和 GPU 容量检查仍独立生效。
- **module，7 项。** [Python 模型构造 run_weight_offload_gib.py:33](../../test/distributed/run_weight_offload_gib.py#L33)
  生成一层 Qwen3，融合 Gate/Up 形状为 [393216,8192]。默认上限和 6442450943 字节上限均须在读权重前拒绝。
  指定 6442450944 字节后跑全显存基线、空闲与受限的 copy 和 UVA。目标模块进入时保留 4096 ± 64 MiB，
  copy 须在首次整块申请时报 OOM，UVA 须通过映射地址直接生成。核对实际后端、完整摘要、生成结果和回收。
- **pool，5 项。** 正式 Qwen3 生成，两层各自的 FP16 布局合计恰为 3 GiB。全显存基线、空闲双槽与单槽、
  受限双槽与单槽。Python 使用 CUDA Runtime 占用显存，按建池前 4096 ± 32 MiB 校准。
  受限双槽须在建池时拒绝，单槽须在两层之间交替复用并完成预填充和两次解码。
- **slot，4 项。** [C++ 独立检查 weight_slot_check.cpp:48](../../test/distributed/weight_slot_check.cpp#L48)
  按八层、每四层卸载末层调用正式权重存储。第 3、7 层各有连续 3 GiB、内容不同的 FP16 矩阵。
  空闲和受限各测步长 1、2。与整层池相同的容量判据下，三个成功计算的用例分别用 cuBLAS 连跑两轮，
  同流异步读回四份完整权重，逐字节校验 12 GiB。[Python 验收 run_weight_offload_gib.py:97](../../test/distributed/run_weight_offload_gib.py#L97)
  核对地址、顺序、槽数和 FP32 输出。张量差异记录 WARNING，内容覆盖、形状非法、非有限值或缺失证据判 FAIL。
  这一组只证明连续槽存储和矩阵计算，单独计数，不计入模型生成。

## 判定与报告

- PD 通过 [Python 控制客户端 http.py:14](../../tools/fastllm_pytools/pd/http.py#L14) 携带本次服务的凭据访问健康接口。[启动检查 run_weight_offload_pd.py:49](../../test/distributed/run_weight_offload_pd.py#L49) 允许连接尚未建立、超时或 HTTP 503 时重试，认证失败直接报告状态码。先确认 P 就绪，再启动 D。D 端两个负例必须在加载权重前按预期拒绝。
- 开启专家分页时，[C++ worker tp_worker.cpp:185](../../tools/src/tp_worker.cpp#L185) 在加载阶段创建执行器，普通 TP 的 [CUDA 页池 qwen3_layer.cu:1137](../../src/distributed/qwen3_layer.cu#L1137) 可提前预留容量。[Python 会话 qwen3_process_session.py:152](../../tools/fastllm_pytools/qwen3_process_session.py#L152) 区分首次就绪与卸载。[资源检查 tp_graph.py:120](../../tools/fastllm_pytools/tp_graph.py#L120) 要求首次就绪时活动页、缓存页和历史计数均为零，卸载后还要求页池容量为零。
- 单卡线程用例请求完整 logits。[全显存路径 qwen3.cpp:3081](../../src/models/qwen3.cpp#L3081) 调用 [C++ 全词表采样 fastllm.cpp:3612](../../src/fastllm.cpp#L3612)，温度为 0 时直接选取允许范围内的最大值，同分取较小 token ID。[卸载路径 qwen3.cpp:3254](../../src/models/qwen3.cpp#L3254) 走 [C++ 采样块 llmsamplingblock.cpp:935](../../src/blocks/llmsamplingblock.cpp#L935) 的 Top-1 分支。两条路径均用实际返回的 token 参加比较。
- [Python 检查器 run_weight_offload_batch.py:260](../../test/distributed/run_weight_offload_batch.py#L260) 分别记录目标权重搬运量和生成结果。只有通过自身校验的全显存输出才能用作同形状对照。基线无效时仍核对卸载输出和搬运证据，依赖该基线的用例判 FAIL。修复后重跑原 12 项，保留旧报告。
- 正向生成按同模型、同拓扑、同后端的全显存 Eager 对照。固定输入 token、输出长度、EOS、采样、KV 类型、前缀缓存和 Graph 关闭状态。逐请求按 `exact → top5 → top5_near_tie` 比较，保留已失败等级的 WARNING，首次通过后的等级记 SKIP。[IMPLEMENTATION_CHECKLIST.md:111](IMPLEMENTATION_CHECKLIST.md#L111)
- 打开 `FASTLLM_WEIGHT_OFFLOAD_TRACE=1`，保存各 rank 的权重名、字节数、地址、读取/搬运或专家换入事件。所有请求通过、每个预期 rank 证据完整且路径正确，正向 case 才通过。负向 case 须在指定阶段按预期原因拒绝并正常收尾。崩溃、超时、错路由、证据缺失和非预期 OOM 均计 FAIL。
- 每次记录 GPU/驱动、CUDA、编译架构、Git 提交、模型版本或夹具参数、完整命令、预热/迭代/重复次数、原始输出。保留 Markdown、CSV、JSON、XLSX 汇总及退出码。将证据关联到已覆盖的 LOAD 条目；性能比较另立实验。[IMPLEMENTATION_PLAN.md:45](IMPLEMENTATION_PLAN.md#L45) · [run_process_tp.py:36](../../test/distributed/run_process_tp.py#L36)
