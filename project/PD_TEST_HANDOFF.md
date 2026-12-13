# PD 测试跨会话交接

## 2026-12-13 CPU 卸载第八轮

[第八轮记录](TODO.md#load-v100-pd-capacity)沿用第七轮的服务锁和独立端口，先跑单卡线程组，再测 P TP1 → D TP1。
P 与 D 按物理 UUID 互换设备顺序。先启动对照端，再启动被测端。仅在被测端所在卡施压，条件按同模式空闲读数校准。
用户回传 `4dc00bd5` 的 48 项复测通过，退出码 0。保留首跑失败目录和
`test/distributed/results/20261213T034725Z_offload_round8_retry_d24cd811`，无需重复启动。
首跑的 D 端单槽在建池后发生 KV OOM。复测增加单槽大小和可用显存，仍严格限制为只能建一个槽。
第八轮结束时磁盘剩 3.5 GiB，用户随后回传可用 42 GiB。[第九轮单卡大张量](TODO.md#load-v100-gib)结束时剩 27 GiB。
第九轮没有启动 P/D 服务。继续测试前重新确认任务、锁及可用空间。

## 2026-12-13 CPU 卸载第七轮

用户回传服务器 `cd72ef81` 的[第七轮验收记录](TODO.md#load-v100-pd-forward)，24/24 通过，退出码 0。
原始结果位于 `test/distributed/results/20261213T023902Z_offload_round7_3d2feed3`，保留原目录，无需重跑。
正式 CLI 使用动态回环端口和一次性令牌。P 和 D 计算卡分别排首位，均可见前三张物理卡的 UUID。
Pull 从 D 取传输增量，Push 从 P 取。D 双卡各复制一份 KV 头。每个方向按 D 的 TP 规模独立建基线。
P/D 受限显存用例见第八轮记录。历史 PD-V 性能实验保持原状。

## 历史交接

接续更新日期：2026-12-01；下方保留2026-11-28历史交接。供同一项目的新 chat 接续服务器测试，不需要复制历史对话。
**当前验收状态只维护在 [TODO 主表](TODO.md#状态总览)**；本文是操作上下文和有日期的交接快照，不是第二份验收清单。后续接手时先读根目录 AGENTS.md，再查 TODO 主表及当前S10/S11条目。

## 接手后的第一件事

**第13步首项FAIL及可见性续验准备（2026-12-01，用户回传）**：
`test/distributed/results/20261201T060440Z_pd_s13_performance_aaababdf`汇总FAIL，1/6，
`prompt128_output64_concurrency1`报“输出异常、缺失或长度错误”，其余5项未执行。
该断言合并done/error/输出数量，父回溯仅传播失败；原始响应尚未回传，不能仅据汇总认定
实际HTTP错误、具体失败阶段或性能高低。metadata.cleanup_error为空；根退出码、独立cleanup尚未提供。
源码核查确定上一条命令存在配置错误：把服务CUDA_VISIBLE_DEVICES设为GPUS[gpu]单卡，
当前正式IPC拓扑/提交要求源、目标均可见；这与第12步已验的三卡可见、指定计算卡排首位不一致。
代理先前Python检查遗漏了可见设备与IPC要求的组合；该配置错误归测试编排，不是已证明的硬件不互通。
已准备新目录续验命令：先打印保存的PD响应与原回溯；只在原请求0 Token/未完成、HTTP400或
明确不可达错误、无后续取证/计时文件、实际P/D单卡可见以及原任务完整退出/清理时继续；不符则停止取证。
仅恢复GPUS轮转全可见（首卡不变、TP1不变）、补充原始输出错误详情和续验标题，其他语法树完全保持。
无需更新Git/编译，保留原FAIL；使用新目录`*_pd_s13_visibility_resume_????????`及原阶段/PD共享锁，
尚无通过项，仍串行执行原6项，每端5轮。GPU时间线继续待验。
命令及10项Python/AST/文件与进程替身检查PASS：
`test/distributed/results/20261201T061857Z_pd_s13_visibility_static_6715576d/server_command.txt`。
该检查不代表CUDA IPC或模型复验成功；未本地编译/运行GPU，尚未收到服务器续验结果。

**第13步六项性能命令准备（2026-12-01，历史；现已回传上述FAIL）**：用户要求可执行命令。
先按已讨论范围执行128/512/1024输入×并发1/4、固定64输出，共6项，每端预热1批、正式5轮。
P=GPU0、D=GPU2、完整服务=GPU1，TP1/pull/Eager、Prefix/回传关闭，复用第12步已验产物；
不更新Git、不编译。PD占2 GPU、完整服务占1 GPU，倍率仅是部署延迟比，不是同GPU数量加速比。
先在实际并发下逐请求采候选并按三级规则接受，随后移除候选方法包装、关闭请求文件日志；
计时请求逐一核对与本端已验输出序列一致，不把取证请求的耗时当性能。偏离已验序列且缺候选时失败，
不凭其他请求通过放行。SSE逐Token时间戳、每轮原始样本与两端统计保留；GPU重叠仍另待时间线取证。
明文命令及16项Python检查：`test/distributed/results/20261201T055820Z_pd_s13_command_static_52320862`，
检查PASS，仅正式CLI参数及进程/HTTP替身、统计、切换和守卫；未本地编译、运行模型或GPU。
防重复目录`*_pd_s13_performance_????????`，共享锁`.pd_tp2_tp1_pull.lock`；启动前检查S12完成、
清理、PID、源码/产物、GPU空闲与端口。每30秒父进程显示当前阶段，子进程每用例/每轮输出进度；
最终以根exit_code及summary报告为准，运行中不判最终失败或成功。该命令的可见性缺陷见上方最新记录。

**第12步服务器完成报告已回传（2026-12-01，用户执行，非代理运行）**：
`test/distributed/results/20261201T025201Z_pd_s12_router_resume_6105bb0a`报告8/8 PASS、
execution_complete=true，S12-01～08成功输出均按exact接受；已在TODO主表逐项标记验收成功。
TP1/Eager，06与08为push，其余pull；01～06使用故障侧双副本，07/08隔离受影响PD对后重建。
约定八项完成，不重复启动。此前三次启动FAIL和退出码保持历史；本报告不扩大为其他
多rank/Graph/EP、独立双PD组并行可用性、长期压力、性能或GPU重叠验收。
本次未提供根exit_code或独立cleanup文件，不推断其值；以用户回传完整PASS报告登记。
下一步可准备第13步已讨论的6个端到端性能case与另行GPU时间线取证，尚未启动。
开始任何服务器任务前仍须核查已有任务和资源占用。第11步07继续按用户要求停止复验，
01～06/08通过结论保留。本轮仅更新验收记录，未编译、重跑测试或推送。

**第12步第三次回传：Router未就绪（2026-12-01，用户执行；历史）**：
`test/distributed/results/20261201T022913Z_pd_s12_startup_resume_49cdae94`根exit_code=1，
报告S12-01 FAIL、1/8，原因改为`RuntimeError: Router未就绪`。按已归档执行顺序，
本项已越过p0/p1/d0模型服务就绪检查，尚未进入故障注入；02～08未执行。
本次未回传cleanup与Router健康响应，不把前一次清理状态当成本次证明。
源码核查发现确定的测试入参错误：cfg.services经过JSON读取成为列表的列表，直接传入Router；
正式C++探测用(role,url)元组做services成员检查，列表不能匹配，健康响应被丢弃而无法登记。
PD-34构建对应源码也有该检查；正式CLI提供元组列表。仅在新目录恢复tuple(pair)，
保留正式注册/健康校验、就绪等待120、请求/故障时限与原8项断言；另记录实际health响应/异常。
无需更新Git/编译，保留原FAIL，续验前强制检查原cleanup、进程、归档/产物和共享锁。
防重复阶段`*_pd_s12_router_resume_????????`；命令归档
`test/distributed/results/20261201T024529Z_pd_s12_router_command_static_e344a175/server_command.txt`。
13项本地Python检查PASS（实际Router适配边界、JSON成员匹配、就绪拒绝及命令守卫）；
原生dispatch与IO/进程使用替身，未编译或运行C++/GPU，不代表第12步验收；命令交付时服务器续验未启动。
随后用户执行并回传025201Z完整PASS报告，见上方最新记录。

**第12步第二次启动失败及启动等待修正（2026-12-01，用户执行；历史）**：
`test/distributed/results/20261201T020439Z_pd_s12_timeout_fix_9f4ffdee`汇总FAIL、1/8，
仍为S12-01的`服务提前退出：p0; 清理失败`，故障注入未开始，02～08未执行。
随后用户回传`startup_detail_20261201T021736Z_1d5ebd62.log`：P/D/full参数核查通过，
实际两项timeout均60；首次参数冲突已解决。新错误为Qwen3ProcessSession.wait_ready
等待原生ready超过60秒（session response deadline exceeded）。原生stdout/stderr为空，
目前只能确认启动等待超时，不能据此断言模型健康或加载慢的具体原因。
cleanup的error仍为服务退出1触发正常SIGTERM检查，forced/remaining/injections为空；
下次启动仍须检查已有任务、PID、GPU和端口，不沿用旧时刻的空闲判断。
已准备新目录续验：仅在测试服务包装中把原生ready等待设为600秒，调用原正式就绪校验，
成功/异常均恢复运行timeout60；request60、Router120及8项故障/输出/释放断言保持。
每30秒进度增加各服务startup_wait状态与等待秒数。复用已验二进制，不更新Git、不编译；
原FAIL保留，01～08串行，首项FAIL停止。防重复阶段`*_pd_s12_startup_resume_????????`。
11项本地Python检查PASS，含正式ready协议/worker/KV拒绝和就绪后实际_exchange时限恢复；
仅IO/进程替身，未加载原生库/模型、未执行GPU，不是第12步验收。
明文命令归档`test/distributed/results/20261201T022233Z_pd_s12_startup_command_static_7ceabd21/server_command.txt`；
该续验命令已由用户执行，结果见上方022913Z记录。以下首次定位及修正保留为历史。

**第12步首次回传FAIL（2026-12-01，用户执行）**：
`test/distributed/results/20261201T015318Z_pd_s12_core_a6d04c23`报告1/8，S12-01在P服务启动
阶段报`服务提前退出：p0; 清理失败`；尚未进入故障注入，02～08未执行。父supervisor回溯
仅传播首项失败。随后用户回传015723Z诊断：tp-timeout显式60、tp-request-timeout遗漏而
默认120，不满足正式校验，P在加载模型前退出1。cleanup.error是正常退出码检查重复报错；
forced/remaining/injections均为空，已记录PID均不存在，GPU进程查询为空。
修正续验命令只在新目录run.py补`--tp-request-timeout 60`，P/D/full共用此服务参数，
其余故障、输出、释放及120秒Router截止时间保持。无需更新Git、编译或终止旧进程。
原FAIL保留，01～08从头串行（原批次未进入故障测试）；首项FAIL停止后续。
防重复阶段`*_pd_s12_timeout_fix_????????`，同时持有原第12步和PD共享锁；核对原错误、
无注入/残留、源码与产物摘要，并在启动前做正式CLI参数校验。
12项本地Python检查PASS，含旧参数实际拒绝及新P/D/full实际校验；未执行原生/GPU。
明文续验命令：`test/distributed/results/20261201T020117Z_pd_s12_timeout_command_static_2668a705/server_command.txt`。
该续验命令已由用户执行，结果见上方020439Z记录；不能将本地参数检查记为第12步验收成功。

**第12步命令准备记录（2026-12-01，现已收到上述首次结果）**：用户要求给出8项真实故障隔离的完整服务器命令。
先核查`*_pd_s12_core_????????`及共享任务锁，已有目录不重复提交。
命令明文归档与29项Python/AST/进程替身检查报告位于
`test/distributed/results/20261201T014221Z_pd_s12_command_static_75000c36`；本地未编译/运行GPU。
沿用S11-08产物（候选协调器、LRU worker、末层CUDA等待辅助库）与PD-34核心，核对摘要，
无需先更新Git或重新编译；生产代码未修改。只使用GPU0/1/2，TP1/Eager、Prefix/回传关闭。
01～04验worker/服务故障及健康副本请求，05验旧boot消息，06用push验真实重试后旧完成通知，
07/08分别终止pull接收方D/push发送方P的实际拷贝所有者。07/08整对隔离重建，不代表两套
独立PD组的并行可用性；完整范围见TODO。每项独立日志，首项FAIL停止后续，每30秒显示阶段。
收到结果前不标验收成功。已有第11步01～06/08结论保留，07停止复验；本轮不重跑第11步。

**S11-08服务器结果回传（2026-12-01，用户执行，非代理运行）**：
`test/distributed/results/20261201T005941Z_pd_s11_08_inflight_1e39fb24`报告1/1 PASS，
execution_complete=true，输出按exact接受，130输出Token含实际请求及完整服务对照。
按本次TP1/Eager/pull范围，真实末层CUDA拷贝在途期间的P容量竞争、KV/读者保护、
完成释放、等待恢复及输出验证通过；TODO主表S11-08已标记验收成功，不代表性能验收。
结合01～06，约定8项已通过7项；07仍保留FAIL，按用户要求停止诊断/复验。
本次未提供根exit_code，不另行推断其值；不重复启动08，也未启动下一阶段测试。

**此前执行安排（2026-12-01，已收到上述08结果）**：S11-07不再测试，保留FAIL与未验收状态；停止本轮
07诊断/复验，仅执行第11步S11-08。01～06通过结论保留，不把跳过07记为通过。
08以GPU0 P、GPU2 D、TP1/Eager/pull运行：真实末层CUDA拷贝在途时制造P容量竞争，
核对在途KV/读者保护、传输完成和释放、等待请求恢复及逐请求输出三级接受。
复用151305Z目录的已编译候选协调器和LRU worker，仅在服务器编译08专用CUDA等待
辅助库。原压力/在途/输出断言保持；新目录独立归档，不重跑07或覆盖原报告。
命令先核查07退出与cleanup、已有任务及锁；兼容原源码与已审候选/页池报告更新，
原LRU构建清单保持原样，新增执行源码清单记录明确允许的变化，其他变化仍拒绝。
9项本地Python/AST/文件替身检查PASS；未本地编译或执行GPU。明文命令归档：
`test/distributed/results/20261201T004549Z_pd_s11_08_command_static_73ce60c2/server_command.txt`。
防重复阶段`*_pd_s11_08_inflight_????????`；命令交付时尚未启动服务器08任务，现已收到上述结果。
以下为历史，旧“继续定位07”的下一步已被上述用户安排替代。

**S11-07候选修正复验回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T151305Z_pd_s11_vllm_sample_56078c59`已结束，根exit_code=1，
S11-07单项FAIL，原因仍为逐请求输出三级比较未接受。报告登记的新协调器源码摘要
`f568fdf58ee9765a42a7c8e96eaf06ec39c4e94c02f278ad4c1bb3a6883de4e3`与本次修正一致，
二进制摘要`455473e7a57ac232ee6937394dd3709ce68bef17169d5866bb265372db1798ae`。
Git仍为57b7340d是临时源码副本方案的预期记录，不能据此认定未编译或仍执行旧协调器。
父controller/driver的报错传播单项FAIL；不是新的编译失败。当前未收到本轮逐请求
comparison、首分歧候选及cleanup，不能沿用旧第182个Token/near-tie未执行的结论，
也不能断言新分数超过0.1或推理根因。下一步只读提取这些现有文件，不重跑或改阈值。
01～06通过结论保留；08本轮未调度。以下为历史与修正上下文。

**模型续验最终回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T133845Z_pd_s11_lru_cases_resume_61ed437a`已结束，
exit_code=1，执行2/3；S11-06 PASS/exact，48输出Token含对照，按约定P侧压力/LRU/
释放/输出范围验收成功。S11-07在逐请求三级输出比较汇总处FAIL，S11-08未执行；
第11步已确认01～06共6/8通过，不重跑这些项。此前controller心跳是运行中快照，
不能继续当作当前状态。父driver的controller失败是子用例失败的传播，不是新增编译故障。
用户随后回传`s11_07_comparison_diag_20261130T140950Z_83ed9ff8.log`：warm_history
64输出exact PASS；target两侧各640输出，第182个首次分歧（PD=99965，full=108471）。
两侧temperature=0.8/top_k=20/top_p=1/seed=20261130一致，Top5名单及顺序一致，
但两个实际采样Token均不在两侧Top5内；exact/top5 WARNING，near-tie因实际Token
分数缺失为NOT_RUN，整体仍FAIL。cleanup无强杀/残留/错误。不是三项均已完成比较后
不通过，亦不能将Top5名单一致当作已选Token互包含通过；输出分歧原因仍待定位。
当前普通TP两侧都用mt19937_64，不能套用旧Attention与普通TP随机引擎不同的结论。
取证只保存Top5而采样允许Top20是已有命令的覆盖缺口；原FAIL保留。
**用户随后授权完全对齐vLLM并复验本项（2026-11-30）**：C++候选协调器现额外记录
正式采样Token的原始分数，Python比较器构造Top5与实际Token的去重集合。strict双向
互包含，near-tie使用对方完整返回集合的最低logprob，容差仍为已约定的0.1（非vLLM
默认值）；只比较首次分歧，不执行numeric。采样器、压力与抢占重算断言不变。
45项纯Python规则检查通过，含4项直接调用归档的vLLM官方比较函数；另10项命令/
AST/文件替身检查通过，确认仅调度07、原断言保留及防重复启动。未本地编译或运行GPU。
明文服务器命令：`test/distributed/results/20261130T145138Z_pd_s11_vllm_static_c404f15a/server_command.txt`。
命令自带已核查修正，在新结果目录编译CPU候选协调器，复用原LRU worker；服务器
工作区无需更新（原源码摘要检查仍保留）。防重复阶段`*_pd_s11_vllm_sample_????????`。
命令交付时只计划复验S11-07，不自动执行08，当时尚未启动服务器新任务或收到复验结果。
用户随后要求将正式修正推送sk。若合入master并更新服务器，须改用适配新源码的复验命令；
上述临时副本命令校验旧源码摘要，不应在更新后原样执行，也不能删除校验强行放行。
以下为准备与历史记录。

**页池8项通过确认与模型续验（2026-11-30用户回传）**：132543Z目录的
paged_check.exit_code为0，stdout为CPU信息行＋完整多行JSON，8个正式CPU页池用例均PASS，
其中含3个新增LRU用例，各误差字段为0。原解析把末行`}`当JSON，确认是编排解析错误。
已在TODO独立对象KV-01A标记验收成功；不替代S11-06模型复验，第11步仍01～05通过。
本地run_ft_paged_cache.py已改用现有parse_report解析完整对象；7项Python/AST/输出替身
检查PASS，未编译或执行原生/GPU。服务器此次无需更新Git或重编worker。
新命令仅读取并复制原页池PASS证据到新报告，保留来源和摘要，不再运行页池程序；仅续验
S11-06～08，压力/LRU/输出断言不变，08辅助库仍按原用例编译。防重复阶段为
`*_pd_s11_lru_cases_resume_????????`，完整明文命令：
`test/distributed/results/20261130T133352Z_pd_s11_report_static_3d71cbc7/server_command.txt`。
原父报告解析FAIL保留；命令交付时新服务器任务尚未启动，目前尚未收到其结果。
本轮用户要求推送页池解析修复及记录到sk。该命令校验旧源码摘要，使用它续验时无需
先拉取本次更新；若服务器已更新，须核对差异并适配新续验清单，不能覆盖旧证据。
推送不核查服务器实时任务；接续仍须先确认已有任务，避免重复启动。以下为历史。

**页池输出解析失败（2026-11-30用户回传）**：
`test/distributed/results/20261130T132543Z_pd_s11_lru_ready_resume_7cfb0733`exit_code=1。
已越过依赖核查并调用页池程序，随后driver第162行把stdout最后一行当JSON解析而失败。
尚未看到页池子进程退出码和原始输出，不能认定8项通过或LRU失败；S11-06～08未启动。
该末行假设由代理沿用到编排中，已有run_ft_paged_cache.py也采用此假设。下一步只读
提取本次paged_check.exit_code、paged_check.stdout.log、paged_check.stderr.log，先确认
是否已有完整结果或原生异常；不直接重跑、不再新增未经真实证据支持的前置门槛。
原报告保留，01～05通过不变；本轮未编译或执行原生/GPU。以下为历史。

**符号门槛失败与修正（2026-11-30用户回传）**：服务器任务
`test/distributed/results/20261130T131838Z_pd_s11_lru_link_resume_774f22ed`退出码1，仍在准备
阶段失败，8项页池及S11-06～08未运行。失败是代理新增的`nm -g --defined-only`必须匹配
全局`cudaMalloc`断言；该要求没有作为静态链接检查器准入门槛的充分依据，不能将未匹配
解释成CUDA Runtime缺失。此前替身按全局符号假设构造，未证明此门槛必要性。
已移除nm查询和特定全局符号断言，不伪造符号PASS；保留ldd缺库/版本/路径、静态链接
命令及库归档、源码和二进制摘要核查；实际页池回归通过后才运行S11-06～08。
新目录`*_pd_s11_lru_ready_resume_????????`复用125010Z构建，原报告保留，01～05不重跑。
6项本地Python/AST/文件替身检查PASS，确认原测试流程与其他检查不变；未编译或运行
原生/GPU，新服务器任务尚未启动。完整命令：
`test/distributed/results/20261130T132104Z_pd_s11_ready_static_1afb6fa7/server_command.txt`。
无需更新Git或重编worker；08辅助库仍按原用例编译。以下为历史。

**链接误报确认与续验准备（2026-11-30用户回传）**：125010Z目录的
`link_diag_20261130T130739Z_0dc2fcd3.log`证明configure/build_worker均exit0；worker正确
加载CUDA12.6动态Runtime，页池检查器链接`-lcudart_static`，两个ldd均exit0、无not found
或CUDA13库。原命令强制两个产物都出现libcudart.so.12导致误报，不需要重编worker。
已准备新目录`*_pd_s11_lru_link_resume_????????`后台命令，复用原build并保存摘要/来源；
分别核对动态库和检查器静态Runtime链接/已定义符号。随后先执行8项页池回归，再运行
S11-06～08，01～05不重跑，原压力/LRU/输出断言不变。08辅助等待库仍按原用例编译。
9项本地Python/AST/文件替身检查PASS；未编译或执行原生/GPU，服务器新任务尚未启动。
完整明文命令为`test/distributed/results/20261130T131034Z_pd_s11_link_static_2e3f1803/server_command.txt`。
本次只修正运行目录中的编排命令，无需更新Git；原125010Z FAIL保留。以下为定位历史。

**LRU准备失败回传（2026-11-30）**：用户服务器目录
`test/distributed/results/20261130T125010Z_pd_s11_lru_resume_5a2ee2a5`已结束，exit_code=1，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`。driver在编译返回成功及源码核对之后，
检查新产物动态库时失败；尚未运行8项页池回归或S11-06～08，不能认定LRU修复失败或通过。
该断言混合了not found、缺少libcudart.so.12和出现CUDA13库三个条件，汇总未指出产物及
具体条件。worker显式链接CUDA Runtime，检查器经公共核心链接，不能仅凭汇总认定缺库。
下一步只读提取本轮两个ldd日志、链接命令及CMake配置，确认是否实际缺库/版本混用或检查
误报；先保留已编译产物，不重编、不启动服务、不绕过依赖校验。01～05通过结论保留。

**最新续验回传（2026-11-30）**：用户服务器任务
`test/distributed/results/20261130T103902Z_pd_s11_cache_resume_c60d7af4`已结束，总退出码1，
执行2/4；S11-05 PASS/exact，18输出Token含对照，主表已按约定范围验收成功，
01～05不重跑。S11-06在“未证明优先淘汰较冷前缀并保留较新前缀”断言处FAIL，07～08未执行。
用户随后回传`eviction_diag_20261130T121839Z_2e8d49fd.log`：evictions 0→144（所有层
K/V池汇总），旧cache0仍768 Token，新cache1从768缩至384，新cache2为768；
三请求各完成8 Token、活动引用归零、cleanup无强杀/残留/错误，原PID已退出。
确认淘汰顺序不符合既有LRU要求；当前分页代码从可回收列表尾部优先选叶子，与观测一致。
保留原断言与FAIL，06冷对照未执行。用户随后授权执行下一步，已修改正式公共分页LRU：
C++独立使用序号，空闲优先、无引用叶子按LRU，观测不刷新；删除分配时递归淘汰后代回退，
没有安全候选明确失败，GPU同步/引用解除不变。已有原生页池检查新增3项，待服务器执行。
新命令先编译worker和检查器、运行8项CPU页池检查，再复验06并续验07～08；01～05不重跑。
实际进程必须加载新worker，原压力/LRU/输出断言保持。3项本地AST/文件替身检查PASS，
完整明文命令：`test/distributed/results/20261130T123905Z_pd_s11_lru_push_static_f0a2b8bf/server_command.txt`。
命令在编译前核对续验脚本结构，编译与用例进度分别保存。用户本轮要求推送sk，随后按既有
流程合入远端master并更新服务器master；源码摘要检查拒绝旧版本。当前未本地编译或运行
原生/GPU，未启动服务器任务；提交推送不代表服务器验收通过。
实际归档三份脚本摘要见TODO本次定位记录；以下为历史。

**最新结果（2026-11-30）**：用户任务
`test/distributed/results/20261130T101752Z_pd_s11_record_resume_f44be9e1`已结束，退出码1，
S11-05在新增原生日志分类检查处FAIL，06～08未执行。已发现白名单遗漏正常cache查询：
正式evidence调用usage/cache，但旧规则仅允许usage/end。本地替身漏覆盖该取证路径。
独立修正副本已补入只读cache并保存具体拒绝事件，24项本地Python检查PASS，归档
`test/distributed/results/20261130T102802Z_pd_s11_cache_audit_static_1d1a747c`；未编译或执行GPU。
用户已回传`native_audit_20261130T103357Z_abdfdff1.log`：P目标usage228/cache1/end1，
唯一旧拒绝事件为正常cache查询，身份正确、error为空；D无目标原生命令，补入cache后
P/D没有其他异常。cleanup无强杀/残留/错误，确认白名单误报，但05输出对照仍未完成。
最新后台命令仅续验05～08，新阶段`*_pd_s11_cache_resume_????????`，保留01～04与原FAIL。
命令按回传摘要核对三份实际归档，仅修改日志分类与具体失败事件留证；无需Git更新或
重编主程序，08仍按原计划编译辅助库。3项本地命令接入/归档/防重复替身检查PASS；
明文命令：`test/distributed/results/20261130T103631Z_pd_s11_cache_resume_static_445e555f/server_command.txt`。
未本地编译或执行原生/GPU；新服务器任务尚未启动。以下为此前定位和准备历史。

**最新四项续验回传（2026-11-30）**：用户服务器任务
`test/distributed/results/20261130T085528Z_pd_s11_timeout_resume_3ab32da3`已结束，总退出码1，
执行1/4，S11-05因`TypeError: 'NoneType' object is not subscriptable`失败，06～08未执行。
用户随后回传`null_diag_20261130T100801Z_4f7d73a0.log`：run.py第396行在恢复输出后
访问已由正式服务清理的超时记录，返回None而失败。12秒超时证明已保存，占用/恢复
请求分别完成1/8 Token；输出对照尚未执行，不判05通过。cleanup无强杀/残留/错误，
原PID均已退出。已准备新目录`*_pd_s11_record_resume_????????`后台续验05～08，
以保存的超时证明、原生日志、恢复后资源验证已回收记录无迟到执行，保留原输出对照；
不是简单放行None。01～04不重跑，原FAIL保留。21项本地Python/AST/启动器替身检查PASS，
最新明文命令为`test/distributed/results/20261130T101425Z_pd_s11_record_static_3edcdce9/server_command.txt`。
本地未编译或运行原生/GPU；新命令尚未服务器执行。以下保留此前准备与诊断历史。

**最新接续（2026-11-30用户最终回传）**：第11步S11-01候选复验目录
`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`已结束，总退出码0、
execution_complete=true、1/1 PASS，accepted_by=`exact,top5`，1408输出Token含PD及对照。
原257输入/640输出和容量压力保留；用户服务器执行，非代理运行。已在TODO主表按
S11-01约定范围标记验收成功，保留历史FAIL与exact WARNING；不继续等待或重跑该任务。
新协调器位于该目录`native/fastllm_tp_generate`，SHA256为
`02c4b882472b984149ffd851a4c198f3b6fdc488b77a97a06b87de503b9eb459`；
服务器Git为`c699d28ee8b518cb27bed1399fa449ab2bf7ff6e`，仍复用V66 GPU worker。
用户随后要求将S11-02～08七项合成一条服务器命令，已准备`*_pd_s11_remaining_????????`
明文后台续验：校验并复用新产物、串行执行、失败/清理异常即停，S11-03引用S11-01证据，
S11-08沿用末层等待并在服务器编译辅助库。固定seed采样参数保留；候选缺分数不得放行。
先核对已有任务与空闲，避免重复启动；每30秒输出进度，原压力/恢复断言不变。
本地22项纯Python/AST/替身检查PASS，命令归档于
`test/distributed/results/20261130T071615Z_pd_s11_remaining_static_e4c4a9ca/server_command.txt`。
未本地编译或运行GPU；第12步命令准备目标保留。
**七项续验最终回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T072040Z_pd_s11_remaining_ef34bf58`已结束，总退出码1。
S11-02 PASS/exact（130输出Token）、03 PASS/exact,top5（1408）、04 PASS/exact（144），
数量含对照；主表按约定范围验收成功，结合此前01共4/8通过，不重跑这些项。
S11-05在P请求错误文本deadline/timeout断言处FAIL：`没有容量截止时间错误证据`；
06～08未执行，原报告保留。恢复请求与输出比较尚未执行，不能直接放行05。
用户随后回传诊断`test/distributed/results/20261130T081824Z_pd_s11_05_timeout_diag_49c44d3c`：
P需4页、空闲2/16页，等待11.924秒后HTTP503 timed out；P记录容量等待被取消，
目标已释放、无Prefill/输出，cleanup无强杀/残留。已定位为测试只查P的deadline/timeout
文字，漏掉Router超时后取消容量等待路径；仍缺恢复与输出对照，不直接重判05通过。
已准备`*_pd_s11_timeout_resume_????????`新目录后台命令，仅续验05～08；原生截止
或Router超时取消均须联合证明时间、实际压力、身份与释放，不能接受普通取消。
原压力/恢复/生成比较保留，已通过01～04不重跑；复用产物，08按原计划编译辅助库。
本地18项Python/AST检查PASS，明文命令归档于
`test/distributed/results/20261130T082438Z_pd_s11_timeout_static_94b515e3/server_command.txt`。
用户执行该命令在第46行固定文本摘要校验处退出；原归档自校验已通过，尚未创建新目录
或启动任务。撤回该启动版本；本地Python3.10生成的文本摘要不能直接锁定服务器3.12生成脚本。
具体差异尚未回传，不能直接认定只有格式差异。新版保留原归档摘要，再验证完整规范化AST
（只兼容空type_params及格式/注释差异），改用AST唯一节点匹配；实质逻辑差异仍明确停止。
新版22项本地Python/AST检查PASS，完整明文命令归档于
`test/distributed/results/20261130T083316Z_pd_s11_timeout_ast_static_e8b81fc7/server_command.txt`。
用户执行新版仍在启动前第64行退出，run.py实际规范化AST摘要为
`8dffafee55c3161326396eeb3d7965620d65c3362087c2ae7a4cb0be192d32c1`，与本地不符。
该启动版本也撤回；不能再以格式/Python版本差异解释尚未核对的结构差异，更不能
直接把实际摘要填入期望值放行。下一步一次性只读提取服务器原run.py、observe.py、
controller.py及source.json（带行号/摘要），按真实归档Review后再给适配命令。
两次均在创建新运行目录/Popen前停止；05～08未续验，01～04通过结论保持。
**实际原文已回传并核对（2026-11-30）**：完整恢复四个文件且SHA256与用户输出一致，
副本/diff位于`test/distributed/results/20261130T084700Z_pd_s11_received_sources_8f8aaaab`。
run.py唯一AST差异为第392行：服务器直接调用evidence，本地额外赋给未使用的final；
其余差异为格式，observe.py完整AST一致，controller.py逐字一致。此前使用了不同本地副本，
现在已按实收原文审阅并设置实际文件摘要，保留归档自校验与AST唯一节点修改。
用户确认已有续验目录为无；最新命令仍只运行05～08，保留01～04与原FAIL。
21项本地Python/AST/完整启动器替身检查PASS；最新明文命令位于
`test/distributed/results/20261130T085017Z_pd_s11_received_resume_static_c3d175f3/server_command.txt`。
Popen为替身，未本地编译、运行Python3.12或GPU；服务器最新续验尚未启动，第12步尚未启动。
此前07:42:43无汇总是运行中快照，已由本次结果取代；每项串行重载服务耗时大，
不能把旧进度当作当前仍在运行。

**以下为2026-11-30准备及中间观测历史，不能覆盖上述最终回传**：用户服务器已更换为C.63100518；当时接续第10/11步，
下文PD-V62及旧GPU UUID/部署均为历史，不应据此启动服务。第10步原任务
`test/distributed/results/20261130T010410Z_pd_s10_core_220473e1`及两项复验
`test/distributed/results/20261130T022856Z_pd_s10_tail_retest_6b56d371`均已结束；
用户已回传复验退出码0及完整报告，验收对象与证据见[第10步记录](TODO.md#pd-step10-core-plan)。
不重跑原8项或两项复验。[第11步8项核心用例](TODO.md#pd-step11-core-plan)已由用户启动于
`test/distributed/results/20261130T024729Z_pd_s11_core_5fe7f1a0`；用户02:58只读诊断确认
S11-01在warm_history阶段HTTP 503、未进入容量等待，清理正常；S11-02当时仍运行，
03～08尚未创建，不能推断当前整批已结束。命令核查发现观测Backend漏转发正式配对所需topology。
已准备新目录续验命令：补齐转发、将S11-08等待移到前序层排空后的末层；仅暂停旧监护调度，
待当前用例自然结束并清理后结束旧监护，复用已有PASS、只运行未通过/未完成项，失败即停止后续。
用户已回传续验`test/distributed/results/20261130T031354Z_pd_s11_resume_fixed_48cc6760`：
总退出码1，S11-01在输出比较汇总处FAIL（候选证据缺失），完成1/8后停止调度。
用户已回传只读诊断`test/distributed/results/20261130T033631Z_pd_s11_alignment_diag_52199e15`：
D仅余4页而目标需7页，真实等待0.309秒，释放占用后恢复16页并完成640输出；
P/D/full正常卸载、cleanup无强杀/残留。warm_history的64输出exact PASS，target前370输出一致，
第371个PD=151643、full=14880；缺候选证据，整体仍FAIL。旧编排在S11-05自然收尾后已停止，
selection.reuse为空；本轮S11-02～08未执行，控制器与worker均已退出，不重复启动原批次。
下一步只针对target补齐真实PD路径与对照的候选证据；保持257输入/640输出及原压力条件。
当前HTTP拒绝logprobs、原生PD step只回Token，不能用现有普通生成trace替代PD候选证明；
用户随后要求解释失败并继续，已补普通TP内部`trace_top5`及有界候选比较器：
C++从实际PD step/full生成采样后记录Top5与全词表归一化项；Python核对实际输出、
请求/交接身份与自由生成输入，沿用三级接受，未改HTTP接口、采样或KV逻辑。
已准备聊天inline命令：在新结果目录复制并补丁化两份源码，复用V66链接输入与GPU worker，
仅编译新CPU协调器并单独复验S11-01；不改服务器Git/源码或旧产物，保留257/640及原压力断言。
先核对公共锁、已有任务与GPU占用；已有本阶段目录不重启。新阶段目录为`*_pd_s11_top5_????????`，
目前尚未在服务器执行，不得将本地检查记为候选验收通过。原容量证据和FAIL均保留。
本地三批独立后台检查34/14/9项通过，结果目录及范围见TODO；未编译或运行原生/GPU。
候选采集已推送`sk`（`7521e591`，记录提交`2522069b`）。随后完整聊天命令兼容服务器
旧源码或该已审阅版本：逐文件核对摘要，从固定历史Git对象准备原文再补丁化到结果目录；
仅为已核对的新比较器/测试文件更新版本检查，其他运行时检查保留，不自动pull或合并。
最新命令静态检查11项通过，目录`test/distributed/results/20261130T062131Z_pd_s11_top5_command_static_1c00612f`；
该目录为当时本地校验版本；随后聊天给出的编码块与已校验文件不一致，用户执行报
`binascii.Error: Incorrect padding`。这是命令交付错误，发生在创建运行目录/编译/启动前，
不属于PD测试失败；撤回聊天中的编码命令，不补`=`或再次使用该编码块。
最新改为完整明文命令：从固定提交`7521e591a179525fb3a67e260656b8b12f26b8a1`读取两份源码到结果目录，
Git对象不存在时优先aria2下载并核对摘要，不切分支或更新工作区。明文命令15项纯Python检查PASS，
目录`test/distributed/results/20261130T063339Z_pd_s11_top5_plain_static_a27acde0`，
`server_command.txt`保存完整明文命令。服务器尚无复验结果，仍只复验S11-01。
用户随后确认已同步服务器`master`。最新命令改为直接编译当前工作区已核对摘要的
协调器源码，使用当前比较器；不再读取固定Git对象或下载另一份源码。编译产物仍写入
新结果目录，保留旧产物与原压力/输出断言，编译成功后仅运行S11-01。
本地12项纯Python/AST检查PASS，命令归档于
`test/distributed/results/20261130T064712Z_pd_s11_top5_master_static_d7641bbb/server_command.txt`；
未在本地编译或运行原生/GPU，服务器尚无此次编译或复验结果。
最新用户已启动`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`；
06:58:27回传无总exit_code/summary、stderr为空，GPU0/2各约30GiB，GPU2利用率91%。
当前仅有中间快照，须查看原任务进程、编译日志及候选步数进展，不能判为成功或卡死；
不重复启动本阶段，也不启动S11-02～08。历史“尚未启动”表述仅适用于命令准备时。
用户07:01:46～07:01:57采样确认编译/链接0；PD预热64与目标640均已完成，候选数量相符、
D请求已释放且无错误。D观测已停止更新近3分钟，full0尚无候选，监护14663/测试14684仍在；
无总退出码或失败traceback。接下来只读定位生成之后的停机/对照加载或生成阶段，
不能把停止更新的旧D观测直接判死锁，也不能据此判S11-01通过。
用户随后已要求[第12步8项](TODO.md#pd-step12-core-plan)完整命令；准备目标保留，命令尚未完成或启动，
第11步原批次与续验已结束、清理证据已核对；新任务前仍需核对当前占用。第11步旧目录原样保留，S11-08时序修正仅用于新续验目录；仍直接在聊天提供完整命令，
不新增或改写`.sh`，不自动更新服务器Git。本地仅做静态检查，不能将同名路径视为服务器连接。

**历史接续（2026-11-28，逐级接受规则更新后）**：最小复验、普通 TP 完整服务对照及
原生 Logits 诊断均已结束，不重复提交。用户已将生成验收改为 exact → top5 →
top5_near_tie，任一通过即接受，未通过单项 WARNING，不再执行 numeric。
两条原生贪心对照已按 Top5 接受；当前待补齐原采样用例候选证据与独立运行核查，
具体状态及离线重判证据见 TODO 的 PD-V62、PD-E02、QA-02。

最后一次服务器诊断目录为
`test/distributed/results/20261128T124641Z_pd_v62_logits_16089634`。
D/full 已在该轮停止后恢复，后续身份核查使用其中 `deployment.restored.json`、
`restore_d.command.json`、`restore_full.command.json` 及对应 PID；旧 D/full 启动身份
已失效，不能重跑下文旧启动或对照命令。新任务前仍须核对服务器当前任务与服务状态。
后续直接给完整可执行命令，不新增或改写 `.sh`；下面脚本仅归档此前已执行命令。

**历史接续（最小复验结束时；下文旧验收标准和下一步建议均为历史记录）**：目录
`test/distributed/results/20261128T115530Z_pd_v62_replay_191dee94`，退出码 1，
stderr 为空。6 次场景全部 exact FAIL，共 12 次请求中 6 次 exact FAIL、
6 次 PASS；12 次输出均与各自原始 PD actual 完全一致。不要再次执行最小复验
启动命令，也不要把该结果理解为需要等待的后台任务。

- 采样两轮均首差 output 3，分别在 D 副本 1、0，均复现原输出。
- request3 单独执行两轮均首差 output 6，分别在 D 副本 1、0，均复现原输出。
- 并发 4 两轮均只有 request3 失败，首差 output 6，目标副本均为 0；
  request0/1/2 均 exact PASS，路由为 [1,1,0,0]。
- 本次复现无需并发，且两个 D 副本均出现相同结果；不支持“仅并发触发”或
  “仅某一 D 副本异常”的解释。仍未定位普通 TP/Attention 计算、KV 搬运或
  离线基线影响，不能把稳定复现判为数值误差已证实。
- 下一步建议：先核对 GPU1 / 8001 的原普通 TP 完整服务身份、配置与空闲，
  使用原采样和原 request3 的完整请求参数各两轮作诊断对照（4 次请求），
  分别与旧 Attention reference、原 PD actual 比较。该对照不替代正式
  Attention 基线，不修改原 FAIL；新对照命令尚未准备，也未提交请求。
  如需当下 Attention 非 PD 对照或 KV 内容核查，再据结果明确下一步。

**此前只读快照（2026-11-28 用户回传）**：目录
`test/distributed/results/20261128T114741Z_pd_v62_status_text_68a8a9d9` 的输出，
主机名为 `557aa3be03a7`，采集 `errors=[]`。原生成及总流程仍为退出码 1，
当时没有新复验结果。P=20006、D=20007、Router=20008 及对应监护进程
20003/20004/20005 均在进程快照中；原测试/监护 PID 19964/19962、
生成测试/监护 PID 20306/20305 未出现在匹配列表中。结合原退出码，测试已结束；
同一个运行脚本的服务监护进程仍在不代表测试仍在运行。快照只证明进程存在，
未检查服务健康、空闲或启动身份，不能直接据此放行新测试。

两条失败响应已提取：采样为“中国北部”与“中国东北部”，含义不完全相同；
并发 request3 的后半段为 `北京，简称“京` 与 `北京，简称京，`，
可见差异主要是引号/逗号。双方各生成 8 Token，字符长度及
句尾不同不能另外判漏字，也不能据短片段评估完整回答质量。
用户随后询问下一步，曾建议按现行 exact 规则进行三种场景各两轮最小复验，
先做服务身份/健康/空闲核查，不重跑旧切换命令、不进入 PD-V63。
已准备 [最小复验后台启动命令](pd_test_commands/PD-V62_launch_minimal.sh)：
使用独立启动锁、已有复验目录检查及公共 PD 测试锁防止重复提交，复制已存在的
复验脚本到新目录，后台记录 PID、完整命令、日志和退出码。脚本没有停止或启动
模型服务的操作；复验报告保留 Markdown/CSV/JSON/XLSX，原生成元信息另行复制。
命令可直接粘贴到服务器执行，不需要先同步新增的启动包装文件；依赖的复验
Python 脚本已在此前同步的 master 中。该命令现已由用户执行并回传上述结果；
本次代理未连接 GPU 服务器、未代跑测试。

2026-11-28 用户已经回传 **PD-V62 失败结果**：13/15 case PASS；固定种子采样首差索引 3、并发 4 汇总首差索引 6（索引从 0 开始），生成和总退出码均为 1。运行核查在生成门槛处中止，未完成后续验收。前一项 PD-V61 的成功结论保留。

1. 已完成已有证据提取：用户诊断目录 `test/distributed/results/20261128T111230Z_pd_v62_exact_diag_e29698a5`。并发 4 仅 request3 失败；第 7 个输出 reference=2073、actual=46553，D 副本 1；同副本 request0 通过，request1/2 在副本 0 通过。四条记录均 D completed/released、P released、error 为空；pull 的 P completed=false 不单独判错。
2. 采样第 4 个输出 reference=106758、actual=104756。非流式响应未提供请求 ID，不能猜副本。并发失败使用 temperature=0，所以不能把两处都归因为随机采样。
3. 验收口径讨论：用户询问差异是否很大，并提出“语义一样是否还需要 exact”。已收到上述响应文本；并发片段主要是标点差异，采样存在方位描述变化，不能把两处都归为语义相同。按位置比较，采样为 8 个输出中后 5 个不同，并发 request3 为后 2 个不同；不将这些计数解释为独立错误数量或质量分数。没有变更验收口径；最新下一步建议和待执行命令见上文。
4. [最小复验脚本](pd_test_commands/PD-V62_replay_minimal.py) 为三种场景各两轮（6 次场景/12 次请求），现已完成，结果见最上方最新接续。保留现行 exact 结果与原失败证据，不把“语义可能相同”写成验收成功。

本次失败目录：`test/distributed/results/20261128T110052Z_pd_tp1_ep2_pull_5ac24694`；生成目录：`test/distributed/results/20261128T110401Z_pd_generation_d98fff95`。原脚本在生成门槛前保存了 `services.after_generation.json`，本次没有通过后的 `deployment.after.json`，不要误用 PD-V61 的快照代替。

版本核对：原基线报告 Git 为 `6ac3c9101ab45dc8fc8e5ff8c18c6e56dfe01bf3`，失败报告为 `67bcb885b3dc2c2e57a44192fcb78f2d0653cf46`，测试进程加载的 `_pd_core.so` 摘要不同。已 fetch 并逐文件比较这两个提交：功能源码只将证据接口的 usage 查询前移到 cache 之前，其余是测试/文档；模型计算与采样源码未变化。因此版本标签不同不是已定位根因；报告中的扩展摘要也不等于服务器所有模型进程产物的完整版本证明。

新 chat 不应假设自己能直接访问用户 GPU 服务器。此前由代理本地准备/静态检查命令，用户在服务器执行并回传报告。服务器路径即使与本地相同，也不证明是同一台机器。

## 本次交接位置与范围

- 原计划 **第 7 步 = 并行模式组合**；PD-V61 等是独立验收编号，不是“第 61 步”。
- PD-V61：Attention DP2/EP2 → 普通 TP1，push，Eager / Prefix 关闭。用户回传 15/15 actual Token ID exact PASS，生成与总退出码均 0，独立 `ep2_tp1_push_runtime` PASS。完整证据与当前结论见 [PD-V61](TODO.md#pd-v61)。
- 已约定本轮四卡基础方向收尾为 [PD-V62 pull](TODO.md#pd-v62) 和 [PD-V63 push](TODO.md#pd-v63)：普通 TP1 → Attention DP2/EP2，各 15 个生成 case、1 项运行核查。15 个 case 内展开 21 次请求，不要把两种计数混用。
- 这两组之后不自动追加全部 Graph/Prefix 交叉矩阵；扩展配置、规模、策略仍在 TODO 独立待验。本轮收尾不等于第 7 步全量范围或整体交付通过。
- 第 8 步 TP1、Graph/Prefix 关闭的 pull/push 生命周期各 7 个 case 已有用户验收记录。后续按原表范围继续，不能重新编号或将未覆盖范围记为通过。

PD-V61 服务器目录（路径和数据来自用户回传，不是本地执行结果）：

```text
/home/project/vllm_fastllm/test/distributed/results/20261128T105105Z_pd_ep2_tp1_push_be393099
/home/project/vllm_fastllm/test/distributed/results/20261128T105111Z_pd_generation_757c2054
```

该轮 P 两个副本请求数 [10,11]，D/full 各 21 次请求；D Eager Decode +161，full +140；P 推送 504 批、1290338304 字节。服务不变、配对、释放及连续→分页 KV 核查通过。

## 服务器环境与两个部署快照

用户服务器：C.62948395；项目 `/home/project/vllm_fastllm`；Python `/venv/main/bin/python3`；CUDA Toolkit 12.6，GCC 13.3，Python 3.12.16。模型 `/home/models/Qwen1.5-MoE-A2.7B-Chat`，模型类型 qwen2_moe。

2026-11-28 用户回传新机器 **4 × V100-SXM2-32GB，两两 NV2，P2P 读写全部 OK**。旧机器仅 0↔1、2↔3 可达的限制不适用于本次机器；重新安装或换机后仍应以现场为准。

| 物理卡 | 新机器 UUID |
| --- | --- |
| 0 | GPU-0faee1cf-7bfa-5d12-997d-eb1a0f02f325 |
| 1 | GPU-5451d6d1-e24d-7cc3-d557-7f5cc0e73625 |
| 2 | GPU-c1fa1353-8a10-b12f-5937-206aacfc941d |
| 3 | GPU-9fcde866-591c-050f-6330-82250114d9b0 |

**PD-V61 结束时的已确认部署**，不是对当前在线状态的承诺：

| 服务 | 端口 | 物理 GPU | 配置 |
| --- | --- | --- | --- |
| P | 8100 | 0、2 | Attention DP2/EP2，Attention TP1，load，连续 KV |
| D | 8200 | 3 | 普通 TP1，分页 KV，page 128 / tokens 2048 |
| full | 8300 | 1 | 普通 TP1，同 D 配置的在线对照 |
| PD Router | 8000 | 无模型 | push，登记 P 8100、D 8200 |
| reference Router | 8001 | 无模型 | 登记 full 8300 |

上述模型服务 FP16、Eager，Prefix/回传关闭。P 使用原生 MoE 执行器，D/full 使用普通 TP 执行器。

**PD-V62 首次运行已完成切换并进入生成**：P GPU3 普通 TP1；D GPU0、2 Attention DP2/EP2、Attention TP1、load；8000 为 pull。FP16、Eager、Prefix/回传关闭。失败发生在输出 exact 对照；后续现场是否仍存活需查询，不能以历史快照替代实时状态。

切换前检查旧命令、启动身份、空闲与 UUID，并通过正式参数/设备规划；然后停止旧 P、D、8000 Router，等待对应 worker 和端口释放后重启。full GPU1 和 8001 保留，但本轮不向 full 发送生成请求。

## 对照基线与输入

PD-V62/V63 使用已验收的 **Attention DP2/EP2 Eager / Prefix 关闭离线基线（PD-V44）**：

```text
/home/project/vllm_fastllm/test/distributed/results/20261128T033907Z_pd_generation_536f636f/reference.json
```

必须同时保留同目录的 `summary.json`，核对摘要、完整 21 次请求、模型标识和 D 配置；不能用普通 TP1 的在线 full 替代 Attention 对照。归档固定输入为 **6 Token**，应从归档恢复，不能沿用上一混合方向的 25 Token。边界 Prompt 仍覆盖 1、128、511、512、513，另有首 Token、固定种子、并发 2/4 和三轮历史输入。

模型标识：`5be1d21e7fb5013084e38154dc0d6a0ec7a9146cc1dc78ef0c2658e73ee22027`。

## 已给出命令的持久化归档

[PD-V62 启动命令](pd_test_commands/PD-V62_tp1_ep2_pull.sh) 保存首次运行的完整 Shell/Python 内容，用于追溯。**用户已执行并切换服务，不要再次运行此旧启动命令**。[已有证据提取命令](pd_test_commands/PD-V62_collect_exact.sh) 对应已完成的证据提取；状态与响应文本只读提取也已完成，当前接续见本文最上方。命令已做静态检查，没有代理本地编译/GPU 运行结果。

该命令仍依赖服务器历史归档；保存命令不等于已备份服务器结果。依赖包括：

- PD-V61 总目录：退出码、运行核查、`deployment.after.json`、五个服务的 `*.command.json`、`helpers.source.py`。
- PD-V44 生成目录：上述 `reference.json` 和配套报告。
- `test/distributed/results/20261128T074703Z_pd_ep2_prefix_pull_cce92abb/` 下的 `source.helpers.source.py` 与 `source.run.py`，供已有助手抽取查询/停止/启动函数。
- 现有原生产物 `_pd_core.so`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker`，位于 `build-process-tp/`。

依赖丢失时先恢复归档或重新核实现场，不通过删除校验继续执行。不执行旧结果目录的 `command.sh` 来“看看”，它可能再次启动测试或切换服务。

正式生成使用 [launch.py:16](../test/distributed/pd/launch.py#L16) 后台入口；参数定义见 [check_generation.py:89](../test/distributed/pd/check_generation.py#L89)，部署/离线基线核查见 [generation_reference.py:9](../test/distributed/pd/generation_reference.py#L9)。后续引用前重新核对行号。

## 只读恢复进度

重新 SSH 后临时环境变量可能不存在，按目录发现结果。下面命令只查看报告，不发生成请求，不改服务；在用户服务器执行：

```bash
cd /home/project/vllm_fastllm
python3 - <<'PY'
import json
from pathlib import Path

root = Path('test/distributed/results').resolve()
runs = sorted(p for p in root.glob('*_pd_tp1_ep2_pull_*')
              if (p / 'command.sh').is_file())
if not runs:
    raise SystemExit('未找到 PD-V62 运行目录；先核对是否已启动，不要直接重启服务')
run = runs[-1]
print('本次目录：', run)
for name in ('stdout.log', 'stderr.log', 'p.stderr.log', 'd.stderr.log', 'router.stderr.log'):
    path = run / name
    if path.is_file():
        print(f'\n{name}：\n' + '\n'.join(path.read_text(errors='replace').splitlines()[-40:]))
launch = run / 'generation.launch.json'
if launch.is_file():
    try:
        generation = Path(json.loads(launch.read_text())['directory'])
    except (ValueError, KeyError) as error:
        print('生成启动记录尚不完整：', error)
    else:
        print('\n生成目录：', generation)
        for name in ('exit_code', 'summary.md', 'stderr.log'):
            path = generation / name
            if path.is_file():
                print(f'\n生成 {name}：\n{path.read_text(errors="replace")}')
for name in ('exit_code', 'summary.md', 'runtime_check.json'):
    path = run / name
    if path.is_file():
        print(f'\n总流程 {name}：\n{path.read_text(errors="replace")}')
if not (run / 'exit_code').is_file():
    print('\n总流程尚未记录结束，结合 PID 与日志判断状态。')
PY
```

## PD-V63 准备原则与已遇到的坑

PD-V62 验收后，V63 沿用同一 P/D、Attention 离线基线和输入，只将 8000 从 pull 改为 push，不重新加载模型。具体 V63 命令在本次交接时尚未准备，不将 V62 简单字符串替换后直接交付。

- 两层验收：生成 15/15 exact、生成退出码 0，以及独立运行核查 PASS、总退出码 0。`started` 或健康就绪不能代替验收。
- 每轮只统计新增请求和计数增量；双方各 21 次请求，D 两个 Attention 副本均实际执行。保留匹配的请求/交接 ID、配对、副本、UUID、head 范围、分页→连续布局和释放证据。
- pull 实际传输看 **D**，push 看 **P**。pull 不强制源 P 的 `completed`；push 的 D 不要求 `prefill_done`，应核对 `completed`、`released`、无错误。完整服务也不以 KV 交接 `completed` 判定输出成功。
- 已释放的旧记录会自然过期，不能用整个 evidence 字典相等判“服务不变”；比较配置、boot、worker 身份，核查本轮请求完成释放。
- `--tp 3` 表示卡数，不表示物理 GPU3。用 UUID 顺序选择物理卡，再传 `--tp 1`。P 预期可见顺序 [3,0,1,2]，D 为 [0,2,1,3]；保留四卡可见供 IPC 查询，分别校验实际 UUID。
- Attention 组有两个 rank，但每个 Attention 副本视图只有一个 worker，Attention TP=1；不要把 EP 组大小当 TP，也不要要求两个视图各有两个 worker。
- 服务退出和端口释放可能不同步；按监听端口找进程，核对启动时间/命令，等待父进程、worker、端口释放。该 Python 环境没有 `os.pidfd_open`。不要宽泛匹配后批量 kill。
- 无 PyTorch/TensorFlow/Flax 的提示曾是可选框架警告，不能单凭它判失败；但缺 `transformers` 会阻止 Tokenizer/Router 启动。

## 后续维护与交付边界

收到用户结果后，先更新 TODO 主表与原编号详情，注明用户服务器证据来源；保留首次 FAIL 和修正后的结果。再更新本文的接手位置、部署快照、下一步以及命令归档。不要因为换 chat 重跑已验收矩阵。

默认本地只做静态检查，服务器测试后台运行，独立目录、PID/命令/日志/退出码齐全；表格报告需 Markdown/CSV/JSON/XLSX。严格遵守 AGENTS.md，不修改第三方代码，不擅自扩大已约定范围。

Pull 长短 Prompt 接收流程统一是 [PD-33](TODO.md#pd-33) 待讨论的新方案，本次接续不实施它；Attention 前缀缓存全链路一致性也不能由这些 PD exact 结果替代。验收细项通过与整个功能范围通过分开记录。

交接文件与命令归档不代表执行了服务器命令、编译或停止服务。相同工作区的新 chat 可直接读取这些文件；若换成另一份仓库，必须先同步包含这些文件的提交。服务器历史结果通常不会随 Git 同步，需单独保留在服务器。
